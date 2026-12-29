"""Native CUDA-graph trainer, eager PyTorch benchmark and parity check."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def parity(trace, resume=False):
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    n, t, o, a = 128, 4, 48, 16
    with open(trace, "rb") as f:
        count, *offsets = np.fromfile(f, np.int32, 13)

        def read(*shape):
            return torch.from_numpy(
                np.fromfile(f, np.float32, int(np.prod(shape))).reshape(shape)
            ).cuda()

        old, before = read(count), read(count)
        x, r, done, timeout = read(t + 1, n, o), read(t, n), read(t, n), read(t, n)
        actions, logp, values, advantages, returns = (
            read(t, n, a),
            *[read(t, n) for _ in range(4)],
        )
        losses, after = read(3), read(count)
        assert not f.read(1)

    def parameters(flat):
        networks = []
        for j, (rows, cols) in enumerate(
            [(o, 64), (64, 64), (64, 32), (o, 64), (64, 64), (64, 1)]
        ):
            w, b = offsets[2 * j : 2 * j + 2]
            networks.extend(
                [
                    flat[w : w + rows * cols].view(rows, cols).detach(),
                    flat[b : b + cols].detach(),
                ]
            )
        return networks

    def forward(params):
        def mlp(y, w, b, v, c, h, d):
            return (
                torch.nn.functional.elu(torch.nn.functional.elu(y @ w + b) @ v + c) @ h
                + d
            )

        mu = mlp(x[:-1], *params[:6])[..., :a]
        sigma = params[5][a:].clamp(0.05, 2.0)
        normal = torch.distributions.Normal(mu, sigma)
        terms = (
            0.5 * (actions - mu).square() * (1 / sigma.square())
            + sigma.log()
            + 0.9189385332046727
        )
        return (
            -sum(terms.unbind(-1)),
            mlp(x, *params[6:]).squeeze(-1),
            normal.entropy().sum(-1).mean(),
        )

    lp, v, _ = forward(parameters(old))
    adv = torch.empty_like(r)
    tail = 0
    for k in reversed(range(t)):
        nt = 1 - done[k]
        delta = r[k] + 0.99 * timeout[k] * v[k] + 0.99 * nt * v[k + 1] - v[k]
        tail = adv[k] = delta + 0.99 * 0.95 * nt * tail
    ret = adv + v[:-1]
    updated = before.clone()
    params = parameters(updated)
    for p in params:
        p.requires_grad_()
    opt = torch.optim.Adam(params, lr=3e-4)
    if resume:
        for p in params:
            opt.state[p].update(
                step=torch.tensor(5.0),
                exp_avg=torch.zeros_like(p),
                exp_avg_sq=torch.full_like(p, 5e-9),
            )
    current, pred, entropy = forward(params)
    # As in replay, consume the identical stored batch. Rollout parity is
    # checked independently above, including the old policy's log likelihood.
    ratio = (current - logp).exp()
    norm = (advantages - advantages.double().mean().float()) / (
        advantages.double().std().float() + 1e-8
    )
    policy = torch.maximum(-norm * ratio, -norm * ratio.clamp(0.8, 1.2)).mean()
    clipped = values + (pred[:-1] - values).clamp(-0.2, 0.2)
    value = torch.maximum((pred[:-1] - returns) ** 2, (clipped - returns) ** 2).mean()
    (policy + value - 0.01 * entropy).backward()
    for group in (params[:6], params[6:]):
        torch.nn.utils.clip_grad_norm_(group, 1.0)
    opt.step()
    checks = {
        "logp": (logp, lp),
        "values": (values, v[:-1]),
        "advantages": (advantages, adv),
        "returns": (returns, ret),
        "policy": (losses[0], policy),
        "value": (losses[1], value),
        "entropy": (losses[2], entropy),
        "weights": (after, updated),
        "update": (after - before, updated - before),
    }
    errors = {}
    for name, (actual, ref) in checks.items():
        diff = (actual - ref.detach()).double()
        errors[name] = float(
            diff.norm() / ref.detach().double().norm().clamp_min(1e-30)
        )
    print(json.dumps({"relative_l2": errors}))
    if not all(e < 1e-5 for name, e in errors.items() if resume or name != "update"):
        raise AssertionError(errors)
    # A first Adam step is discontinuous near zero gradients. Bound absolute
    # error on every parameter too, including the first step.
    if (after - updated).abs().max() >= 1e-5:
        raise AssertionError("parameter error")
    return errors


def torch_benchmark(build, n, t, iterations, horizon):
    """Stage 0, same CUDA task and shared observations as mmp_ppo."""
    import ctypes as ct

    import torch
    from torch import nn

    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32 = True

    def tensor(*shape, dtype=torch.float32):
        return torch.zeros(*shape, device="cuda", dtype=dtype)

    obs, actions, r = tensor(n, 48), tensor(n, 32), tensor(n)
    done, timeout = tensor(n, dtype=torch.bool), tensor(n, dtype=torch.bool)
    lib = ct.CDLL(str(build.resolve() / "libopenarm_task.so"))
    ptr = ct.c_void_p
    lib.fixture_create.argtypes = [ct.c_int] * 3 + [ptr] * 6
    lib.fixture_create.restype = ptr
    lib.fixture_step.argtypes = [ptr, ptr]
    lib.fixture_destroy.argtypes = [ptr]
    lib.fixture_destroy.restype = None
    stream = torch.cuda.current_stream().cuda_stream
    handle = lib.fixture_create(
        n, horizon, 0, *(x.data_ptr() for x in (obs, actions, r, done, timeout)), stream
    )
    if not handle:
        raise RuntimeError("fixture_create failed")

    def network(out):
        return nn.Sequential(
            nn.Linear(48, 64), nn.ELU(), nn.Linear(64, 64), nn.ELU(), nn.Linear(64, out)
        ).cuda()

    actor, critic = network(16), network(1)
    sigma = nn.Parameter(tensor(16) + 0.7)
    policy = [*actor.parameters(), sigma]
    opt = torch.optim.Adam([*policy, *critic.parameters()], lr=3e-4, fused=True)
    mean, var = tensor(48), tensor(48) + 1

    def distribution(x):
        return torch.distributions.Normal(
            actor(x), sigma.clamp(0.05, 2.0), validate_args=False
        )

    def iteration(k):
        with torch.no_grad():
            data = []

            def norm(x):
                return ((x - mean) / (var.sqrt() + 0.01)).clamp(-10, 10)

            for _ in range(t):
                raw = obs.clone()
                x = norm(raw)
                d = distribution(x)
                a = d.sample()
                actions[:, :16].copy_(a)
                lp = d.log_prob(a).sum(-1)
                v = critic(x).flatten()
                if lib.fixture_step(handle, stream):
                    raise RuntimeError("fixture step failed")
                data.append((raw, x, a, lp, v, r + 0.99 * v * timeout, ~done))
            raw, x, a, lp, v, rew, alive = map(torch.stack, zip(*data))
            adv = torch.empty_like(v)
            tail = 0
            next_v = critic(norm(obs)).flatten()
            for j in reversed(range(t)):
                tail = adv[j] = (
                    rew[j]
                    + alive[j] * 0.99 * next_v
                    - v[j]
                    + alive[j] * (0.99 * 0.95) * tail
                )
                next_v = v[j]
            ret = (v + adv).flatten()
            adv = ((adv - adv.mean()) / (adv.std() + 1e-8)).flatten()
            x, a, lp, v = (
                x.reshape(-1, 48),
                a.reshape(-1, 16),
                lp.flatten(),
                v.flatten(),
            )
            indices = torch.randperm(n * t, device="cuda").chunk(4)
        for _ in range(2):
            for idx in indices:
                batch = x[idx]
                dist = distribution(batch)
                ratio = (dist.log_prob(a[idx]).sum(-1) - lp[idx]).exp()
                g = adv[idx]
                p = torch.maximum(-ratio * g, -ratio.clamp(0.8, 1.2) * g).mean()
                pred = critic(batch).flatten()
                old = v[idx]
                clip = old + (pred - old).clamp(-0.2, 0.2)
                target = ret[idx]
                vl = torch.maximum(
                    (pred - target).square(), (clip - target).square()
                ).mean()
                loss = p + vl - 0.01 * dist.entropy().sum(-1).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(policy, 1.0)
                nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                opt.step()
        with torch.no_grad():
            variance, mu = torch.var_mean(raw, dim=(0, 1), unbiased=False)
            diff = mu - mean
            var.add_((variance - var + diff.square() * (k / (k + 1))) / (k + 1))
            mean.add_(diff / (k + 1))
        return loss

    try:
        iteration(0)
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record()
        for k in range(1, iterations):
            loss = iteration(k)
        end.record()
        end.synchronize()
        if not torch.isfinite(loss):
            raise ValueError("nonfinite loss")
        return {
            "backend": "torch_fixture",
            "precision": "tf32",
            "worlds": n,
            "iterations": iterations,
            "steps_per_s": (iterations - 1) * t * n * 1000 / start.elapsed_time(end),
        }
    finally:
        lib.fixture_destroy(handle)


def native(build, args, stages, save=None, eager=False, trace=None, *, evaluate=None):
    cmd = [
        str(build / "openarm_ppo_graph"),
        "--worlds",
        str(args.worlds),
        "--steps",
        str(args.steps),
        "--horizon",
        str(args.horizon),
        "--precision",
        args.precision,
        "--seed",
        str(args.seed),
    ]
    if args.sim:
        cmd.append("--sim")
    cmd += ["--bucket", str(args.bucket)]
    if evaluate is not None:
        cmd += ["--eval", "--load", str(evaluate)]
    elif args.load:
        cmd += ["--load", str(args.load)]
    if save:
        cmd += ["--save", str(save)]
    if eager:
        cmd.append("--eager")
    if trace:
        cmd += ["--trace", str(trace)]
    for stage in stages:
        cmd += ["--stage", f"{stage.index},{stage.iterations}"]
    return [
        json.loads(row) for row in subprocess.check_output(cmd, text=True).splitlines()
    ]


def checkpoint_sha256(path):
    with path.open("rb") as checkpoint:
        return hashlib.file_digest(checkpoint, "sha256").hexdigest()


def evaluate_checkpoint(build, args, path):
    # Native --eval runs enough rollouts for every initial world to finish.
    digest = checkpoint_sha256(path)
    (row,) = native(build, args, [], evaluate=path)
    if (
        row["mode"] != "eval"
        or row["stage"] != 2
        or sum(m["episodes"] for m in row["buckets"].values()) != args.worlds
        or checkpoint_sha256(path) != digest
    ):
        raise RuntimeError("incomplete or inconsistent final evaluation")
    return {**row, "checkpoint_sha256": digest}


def ablate(build, args):
    from .curriculum import ARMS, schedule

    with tempfile.TemporaryDirectory() as directory:
        prefix = args.save or Path(directory) / "checkpoint"
        for arm in ARMS:
            path = prefix.with_name(prefix.name + "." + arm)
            rows = native(build, args, schedule(arm, args.iterations), path)
            final = evaluate_checkpoint(build, args, path)
            for key in ("width", "adam_step", "norm_count"):
                if final[key] != rows[-1][key]:
                    raise RuntimeError(f"{arm} evaluation changed {key}")
            rows[-1]["checkpoint_sha256"] = final["checkpoint_sha256"]
            for row in [*rows, final]:
                print(json.dumps({"arm": arm, **row}), flush=True)


def equivalence(build, args):
    from .curriculum import Stage

    args.worlds, args.steps, args.horizon, args.precision = 128, 4, 5, "fp32"
    with tempfile.TemporaryDirectory() as directory:
        files = []
        for eager in (True, False):
            p = Path(directory) / str(eager)
            trace = p.with_suffix(".env")
            rows = native(build, args, [Stage(0, 3)], p, eager, trace)
            assert (
                sum(b["episodes"] for b in rows[0]["buckets"].values())
                == 2 * args.worlds
            )
            files.append((p.read_bytes(), trace.read_bytes()))
        (a, x), (b, y) = files
        # Header includes step, LR and norm count. Compare all learner arrays,
        # observations, q, target and rewards, plus exact masks and counters.
        assert (
            a[:32] == b[:32] and x[83 * 4 * args.worlds :] == y[83 * 4 * args.worlds :]
        )

        def check(u, v):
            u, v = np.frombuffer(u, np.float32), np.frombuffer(v, np.float32)
            diff = float(np.max(np.abs(u - v)))
            if not diff < 1e-4:
                raise AssertionError(diff)
            return diff

        return {
            "learner_max_abs": check(a[32:], b[32:]),
            "env_max_abs": check(x[: 83 * 4 * args.worlds], y[: 83 * 4 * args.worlds]),
        }


def main():
    from .curriculum import ARMS, BUCKETS, Stage, schedule

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=["train", "eval", "ablate", "parity", "equivalence", "benchmark"],
    )
    default_build = Path(__file__).resolve().parents[2] / "build/src/rl"
    parser.add_argument("--build", type=Path, default=os.getenv("OPENARM_RL_BUILD") or default_build)
    parser.add_argument("--arm", choices=ARMS, default="curriculum")
    parser.add_argument(
        "--stage",
        type=int,
        choices=range(3),
        help="single stage for training or checkpoint continuation",
    )
    parser.add_argument("--sim", action="store_true", help="Task 2 home-start solver")
    parser.add_argument("--bucket", choices=(*BUCKETS, "mixed"))
    parser.add_argument("--precision", choices=("tf32", "bf16", "fp32"), default="tf32")
    parser.add_argument(
        "--iterations",
        type=int,
        default=21,
        help="total including one eager update per stage",
    )
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--worlds", type=int, default=4096)
    parser.add_argument(
        "--horizon", type=int, help="defaults to 4096 solver ticks or 128 fixture ticks"
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--load", type=Path)
    parser.add_argument("--save", type=Path, help="ablate appends the arm name")
    args = parser.parse_args()
    if args.horizon is None:
        args.horizon = 4096 if args.sim else 128
    if (
        (args.mode != "eval" and args.iterations < 3)
        or args.worlds < 32
        or args.steps < 1
        or args.horizon < 1
        or args.worlds * args.steps % 4
    ):
        parser.error("invalid iterations, horizon or batch size")
    if args.mode == "eval":
        if not args.load or args.save or args.stage not in (None, 2):
            parser.error("eval requires --load and always uses stage 2 without saving")
    elif args.mode != "train" and (args.load or args.stage is not None):
        parser.error("load/stage require train")
    if args.sim and args.bucket not in (None, BUCKETS[0]):
        parser.error("solver supports home only")
    args.bucket = (
        BUCKETS.index(args.bucket)
        if args.bucket in BUCKETS
        else (0 if args.sim else -1)
    )
    build = args.build
    if args.mode == "eval":
        print(json.dumps(evaluate_checkpoint(build, args, args.load)))
    elif args.mode == "ablate":
        ablate(build, args)
    elif args.mode == "parity":
        with tempfile.TemporaryDirectory() as d:
            trace = Path(d) / "probe.bin"
            for resume in (False, True):
                subprocess.run(
                    [
                        build / "ppo_parity_probe",
                        trace,
                        *(["--resume"] if resume else []),
                    ],
                    check=True,
                )
                parity(trace, resume)
    elif args.mode == "equivalence":
        print(json.dumps(equivalence(build, args)))
    elif args.mode == "benchmark":
        if args.sim or args.bucket != -1 or args.seed != 17:
            parser.error("matched benchmark requires mixed fixture, seed 17")
        for precision in ("tf32", "bf16"):
            args.precision = precision
            print(
                json.dumps(native(build, args, [Stage(0, args.iterations)])[0]),
                flush=True,
            )
        print(
            json.dumps(
                torch_benchmark(
                    build, args.worlds, args.steps, args.iterations, args.horizon
                )
            )
        )
    else:
        stages = (
            schedule(args.arm, args.iterations)
            if args.stage is None
            else [Stage(args.stage, args.iterations)]
        )
        rows = native(build, args, stages, args.save)
        if args.save:
            rows[-1]["checkpoint_sha256"] = checkpoint_sha256(args.save)
        for row in rows:
            print(
                json.dumps({"arm": args.arm if args.stage is None else "fixed", **row}),
                flush=True,
            )


if __name__ == "__main__":
    main()
