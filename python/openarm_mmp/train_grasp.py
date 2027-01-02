"""Launch full-bank native GL45 PPO and stream metrics to Weights & Biases."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BANK = ROOT / "configs/reset_bank_init_4096.npz"
DIGEST = "c45323f3f9650e0ed21a9c4d340d1ad8739b640b4e86142fd6f858ce8ccf69a3"


def export_bank(out):
    if hashlib.sha256(BANK.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected reset bank version")
    splits = {"train": [], "val": [], "test": []}
    with np.load(BANK, allow_pickle=False) as data:
        for stage in (0, 1):
            ids = sorted(
                np.flatnonzero(data["substage_id"] == stage).tolist(),
                key=lambda i: hashlib.sha256(f"gl45-v1:17:{i}".encode()).digest(),
            )
            if len(ids) != 2048:
                raise ValueError("Expected 2048 starts per substage")
            splits["train"].extend(ids[:1638])
            splits["val"].extend(ids[1638:1843])
            splits["test"].extend(ids[1843:])
        rows = np.column_stack([
            data[key] for key in ("q", "target", "bottle_pose", "cap_pose", "thread", "substage_id")
        ]).astype("<f4")
        if rows.shape != (4096, 52) or not np.isfinite(rows).all():
            raise ValueError("Invalid reset data")
        for group in ("train", "val"):
            rows[splits[group]].tofile(out / f"{group}.bin")
    (out / "split.json").write_text(json.dumps(splits))
    return splits


def main():
    import wandb

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--project", default="metamorphysics-openarm-ppo-sgs")
    parser.add_argument("--iterations", type=int, default=800)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/src/rl/grasp_ppo")
    args = parser.parse_args()
    if args.iterations < 1 or not args.binary.is_file():
        parser.error("Build grasp_ppo and specify positive iterations")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    splits = export_bank(out)
    config = dict(
        revision=args.revision, bank_sha256=DIGEST, splits={k: len(v) for k, v in splits.items()},
        seed=args.seed, iterations=args.iterations, worlds=4096, rollout=32, horizon=200,
        observation_dim=64, actions=8, hidden=[128, 128], activation="elu", precision="bf16",
        reward="binary 500ms bilateral grasp", smoothness=0.0005, control_hz=100, physics_hz=500,
        stage=2, mode="MIT", optimizer="Adam", learning_rate=1e-4, entropy_coef=0.0001,
        gamma=0.99, gae_lambda=0.95, clip=0.2, epochs=2, minibatches=4,
        initial_arm_std=0.08, initial_jaw_std=0.35, initial_jaw_bias=-0.25,
        arm_increment_rad=0.015, jaw_increment_m=0.001, thread_randomization=0.30,
    )
    (out / "config.json").write_text(json.dumps(config, indent=2))
    cmd = [str(args.binary), str(out), str(args.iterations), str(args.seed)]
    with wandb.init(project=args.project, name=out.name, config=config, mode="online",
                    dir=str(out), save_code=False, tags=["gl45", "binary", "init-4096"]) as run:
        print(run.url, flush=True)
        (out / "wandb_url").write_text(run.url + "\n")
        run.define_metric("iteration")
        run.define_metric("*", step_metric="iteration")
        with (out / "metrics.jsonl").open("w") as log, subprocess.Popen(
            cmd, stdout=subprocess.PIPE, text=True
        ) as proc:
            try:
                last = 0
                for line in proc.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                    metrics = json.loads(line)
                    if not all(math.isfinite(v) for v in metrics.values()):
                        raise FloatingPointError(line)
                    last = metrics["iteration"]
                    run.log(metrics, step=last)
                if proc.wait():
                    raise subprocess.CalledProcessError(proc.returncode, cmd)
                if last != args.iterations:
                    raise RuntimeError(f"Incomplete training at iteration {last}")
            finally:
                if proc.poll() is None:
                    proc.terminate()


if __name__ == "__main__":
    main()
