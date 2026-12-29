"""CPU regressions plus opt-in native CUDA tests using OPENARM_RL_BUILD."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from openarm_mmp.curriculum import ARMS, BUCKETS, schedule


def test_schedule():
    for budget in (3, 7, 90):
        for arm in ARMS:
            stages = schedule(arm, budget)
            assert sum(stage.iterations for stage in stages) == budget
        stages = schedule("curriculum", budget)
        assert [s.index for s in stages] == [0, 1, 2]
        assert [s.width for s in stages] == [64, 96, 128]
        assert [s.substeps for s in stages] == [1, 2, 4]
        assert schedule("fast_only", budget)[0].index == 0
        assert schedule("final_only", budget)[0].index == 2
    assert len(set(BUCKETS)) == 4
    with pytest.raises(ValueError):
        schedule("bad", 7)
    with pytest.raises(ValueError):
        schedule("curriculum", 2)


def test_shadow_return_and_exit():
    torch = pytest.importorskip("torch")
    from openarm_mmp.surrogate import Dynamics, Switcher

    net = Dynamics()
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        net.layers[-1].bias[0] = 0.25
    assert net.export().numel() == 48 * 64 + 64 + 64 * 32 + 32
    n = 6
    switch = Switcher(n, torch.ones(32), window=3)
    state = torch.zeros(n, 32)
    action = torch.zeros(n, 16)
    gap = torch.ones(n, 3) * 2
    extent = torch.ones(n, 3)
    disturbed = torch.zeros(n, dtype=torch.bool)
    exhausted = torch.zeros_like(disturbed)

    def solver(mask, x, u):
        y = x.clone()
        y[:, 0] += 0.25
        y[1, 9] += 1.5  # RMS > .5 in one group, passes if incorrectly pooled
        y[2, 0] += 0.8  # exceeds threshold after two open-loop frames
        return y, exhausted

    def step():
        nonlocal state
        state, mask = switch.step(net, state, action, gap, extent, disturbed, solver)
        return mask.tolist()

    assert all(step()) and all(step())
    exhausted[3] = True
    assert all(step())
    exhausted.zero_()
    assert step() == [False, True, True, True, False, False]
    gap[0] = 1  # touching
    disturbed[4] = True
    gap[5, 2] = float("nan")
    assert all(step())
    assert not switch.neural[[0, 4, 5]].any()
    gap[:] = 2
    disturbed.zero_()
    for _ in range(3):
        assert step()[0]
    assert not step()[0]
    with pytest.raises(ValueError):
        Switcher(n, torch.zeros(32))


def test_masked_solver_nan_rows():
    torch = pytest.importorskip("torch")
    from openarm_mmp.surrogate import Switcher

    switch = Switcher(2, torch.ones(32), window=2)
    state = torch.zeros(2, 32)
    extent = torch.ones(2, 3)
    disturbed = torch.tensor([False, True])

    def solver(mask, x, command):
        actual = torch.full_like(x, float("nan"))
        actual[mask] = x[mask] + 1
        return actual, torch.zeros_like(mask)

    for tick in range(5):
        state, mask = switch.step(
            lambda x, u: x + 1,
            state,
            torch.zeros(2, 16),
            2 * extent,
            extent,
            disturbed,
            solver,
        )
        assert mask.tolist() == [tick < 2, True]
        assert torch.all(state == tick + 1)
        assert torch.all(switch.sums == 0)
        assert torch.isfinite(switch.shadow).all()


@pytest.fixture
def build():
    if not os.getenv("OPENARM_RL_BUILD"):
        pytest.skip("set OPENARM_RL_BUILD for CUDA tests")
    return Path(os.environ["OPENARM_RL_BUILD"]).resolve()


def run(build, *args):
    cmd = [
        "flock",
        "-w",
        "300",
        "/tmp/mmp_gpu_bench.lock",
        sys.executable,
        "-m",
        "openarm_mmp.train_ppo",
        *args,
        "--build",
        build,
        "--worlds",
        "128",
        "--steps",
        "4",
        "--horizon",
        "5",
    ]
    return [
        json.loads(line)
        for line in subprocess.check_output(cmd, text=True).splitlines()
    ]


def test_kernels_and_parity(build):
    subprocess.run([build / "task4_checks"], check=True)
    for row in run(build, "parity"):
        for name in (
            "logp",
            "values",
            "advantages",
            "returns",
            "policy",
            "value",
            "entropy",
            "weights",
        ):
            assert row["relative_l2"][name] < 1e-5
    assert run(build, "equivalence")[0]["learner_max_abs"] < 1e-4


def test_handoff_and_checkpoint(build, tmp_path):
    prefix = tmp_path / "state"
    results = run(
        build, "ablate", "--iterations", "9", "--save", prefix, "--precision", "fp32"
    )
    rows = [r for r in results if r["mode"] == "train"]
    evaluations = [r for r in results if r["mode"] == "eval"]
    assert [r["arm"] for r in evaluations] == list(ARMS)
    assert [r["width"] for r in evaluations] == [128, 64, 128]
    for r in evaluations:
        path = prefix.with_suffix("." + r["arm"])
        assert r["stage"] == 2 and r["graph"] == 1
        assert r["adam_step"] == 72 and r["norm_count"] == 4608
        assert r["checkpoint_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert all(m["episodes"] == m["timeouts"] == 32 for m in r["buckets"].values())
    assert [r["stage"] for r in rows] == [0, 1, 2, 0, 2]
    assert [r["adam_step"] for r in rows] == [24, 48, 72, 72, 72]
    assert [r["norm_count"] for r in rows] == [1536, 3072, 4608, 4608, 4608]
    for r in rows:
        assert list(r["buckets"]) == list(BUCKETS)
        assert all(m["timeouts"] == m["episodes"] > 0 for m in r["buckets"].values())
    path = prefix.with_suffix(".curriculum")
    row = run(
        build,
        "train",
        "--stage",
        "2",
        "--iterations",
        "3",
        "--load",
        path,
        "--bucket",
        "from_home",
        "--precision",
        "fp32",
    )[0]
    assert row["adam_step"] == 96 and row["norm_count"] == 6144
    assert [m["episodes"] for m in row["buckets"].values()] == [256, 0, 0, 0]
    fast = prefix.with_suffix(".fast_only")
    repeat = run(build, "eval", "--load", fast, "--precision", "fp32")[0]
    for key in (
        "width",
        "stage",
        "adam_step",
        "norm_count",
        "checkpoint_sha256",
        "buckets",
    ):
        assert repeat[key] == evaluations[1][key]
    with pytest.raises(subprocess.CalledProcessError):
        run(build, "eval", "--stage", "0", "--load", fast)
    path.write_bytes(path.read_bytes()[:24])
    with pytest.raises(subprocess.CalledProcessError):
        run(build, "eval", "--load", path)
