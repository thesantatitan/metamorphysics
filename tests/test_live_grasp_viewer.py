"""Tests for the live interactive GL45 grasp policy viewer.

Unit tests cover BF16 policy emulation, arm FK, reset catalogs, the static UI
and the HTTP API with a fake engine.  GPU/EGL tests on popdesk verify native
parity against ``grasp_rollout``, live bottle repositioning re-grasp and the
real EGL/FastSim HTTP smoke.
"""

from __future__ import annotations

import hashlib
import http.client
import importlib.util
import json
import math
import os
import random
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from openarm_mmp.webapp.live_grasp_viewer import (
    ACT_DIM,
    CHECKPOINT_MAGIC,
    CHECKPOINT_VERSION,
    DWELL_TICKS,
    FINGER_HI,
    HB,
    HORIZON,
    INIT_PATCH,
    OBS_DIM,
    ROW_BYTES,
    SEAT_OFFSET,
    TABLE_BOUNDS,
    TABLE_Z,
    VIEWS,
    WIDTH,
    CheckpointCatalog,
    GraspPolicy,
    LiveGraspEngine,
    LiveGraspViewerHandler,
    LiveGraspViewerServer,
    LiveGraspViewerSession,
    LiveResetCatalog,
    arm_fk,
    build_parser,
    create_app,
    dumps_strict,
    gripper_pose,
    load_model_joints,
    mmp_actor_layout,
    parse_reset_row,
    parse_substage,
    to_bf16,
    _rot,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BANK = REPO_ROOT / "configs/reset_bank_init_4096.npz"
POPDESK_RUN_DIR = Path.home() / "metamorphysics-mmp/work/ppo-gl45/outputs/gl45-binary-100k-s17"


# ---------------------------------------------------------------------------
# Environment discovery (popdesk GPU/EGL tests)
# ---------------------------------------------------------------------------


def _find_run_dir() -> Path | None:
    candidates = []
    env = os.environ.get("OPENARM_GL45_RUN_DIR")
    if env:
        candidates.append(Path(env).expanduser())
    candidates.append(POPDESK_RUN_DIR)
    for path in candidates:
        if (path / "best.gl45").is_file() and (path / "val.bin").is_file():
            return path
    return None


def _find_sim_lib() -> Path | None:
    candidates = []
    env = os.environ.get("OPENARM_SIM_LIB")
    if env:
        candidates.append(Path(env).expanduser())
    candidates += [
        REPO_ROOT / "build/src/sim/libopenarm_fast_sim.so",
        Path.home() / "metamorphysics-mmp/work/ppo-gl45-viewer/build/src/sim/libopenarm_fast_sim.so",
        Path.home() / "metamorphysics-mmp/integrated/build/src/sim/libopenarm_fast_sim.so",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def _find_rollout_binary() -> Path | None:
    candidates = []
    env = os.environ.get("OPENARM_GRASP_ROLLOUT")
    if env:
        candidates.append(Path(env).expanduser())
    candidates += [
        REPO_ROOT / "build/src/rl/grasp_rollout",
        Path.home() / "metamorphysics-mmp/work/ppo-gl45-viewer/build/src/rl/grasp_rollout",
        Path.home() / "metamorphysics-mmp/integrated/build/src/rl/grasp_rollout",
    ]
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return path
    return None


RUN_DIR = _find_run_dir()
SIM_LIB = _find_sim_lib()
ROLLOUT_BIN = _find_rollout_binary()
HAVE_MODERNGL = importlib.util.find_spec("moderngl") is not None
GPU_READY = RUN_DIR is not None and SIM_LIB is not None


# ---------------------------------------------------------------------------
# Synthetic run directory / fake engine
# ---------------------------------------------------------------------------


def make_checkpoint(path: Path, *, iteration: int = 700, params: int = 64, obs: int = 64,
                    act: int = 8, width: int = 128) -> None:
    header = struct.pack(
        "<7I2fd", CHECKPOINT_MAGIC, CHECKPOINT_VERSION, iteration, obs, act, width, params,
        210000.0, 0.0001, 1234.0,
    )
    payload = struct.pack("<f", 0.0) * (3 * params + 3 * obs)
    path.write_bytes(header + payload)


def make_reset_row(substage: int, bx: float = 0.36, by: float = -0.08) -> bytes:
    values = [0.0] * 52
    values[16] = 0.04
    values[18 + 15] = 0.04
    values[34:41] = [bx, by, TABLE_Z + HB, 0.0, 0.0, 0.0, 1.0]
    values[41:48] = [bx, by, TABLE_Z + HB + SEAT_OFFSET, 0.0, 0.0, 0.0, 1.0]
    values[51] = float(substage)
    raw = struct.pack("<52f", *values)
    assert len(raw) == ROW_BYTES
    return raw


def make_run_dir(root: Path, *, with_val: bool = True) -> Path:
    run_dir = root / "run"
    run_dir.mkdir(parents=True)
    split = {"train": [0, 1, 2, 3], "val": [10, 11, 12, 13], "test": []}
    (run_dir / "split.json").write_text(json.dumps(split))
    (run_dir / "config.json").write_text(
        json.dumps(
            {
                "observation_dim": 64,
                "actions": 8,
                "hidden": [128, 128],
                "horizon": 200,
                "control_hz": 100,
            }
        )
    )
    if with_val:
        rows = [
            make_reset_row(0, 0.32, -0.11),
            make_reset_row(0, 0.40, -0.12),
            make_reset_row(1, 0.34, -0.05),
            make_reset_row(1, 0.38, -0.04),
        ]
        (run_dir / "val.bin").write_bytes(b"".join(rows))
    make_checkpoint(run_dir / "best.gl45", iteration=700)
    make_checkpoint(run_dir / "latest.gl45", iteration=800)
    return run_dir


class FakeEngine:
    """Deterministic stand-in for LiveGraspEngine (no CUDA/EGL)."""

    def __init__(self, run_dir, *, bank_npz=None, checkpoint="best", auto_stop=False,
                 reopen_on_move=True, **kwargs):
        self.run_dir = Path(run_dir).expanduser().resolve()
        self.config = json.loads((self.run_dir / "config.json").read_text())
        self.checkpoint_catalog = CheckpointCatalog(self.run_dir, self.config)
        split_path = self.run_dir / "split.json"
        split_ids = json.loads(split_path.read_text()) if split_path.is_file() else None
        self.reset_catalog = LiveResetCatalog(
            self.run_dir,
            Path(bank_npz) if bank_npz is not None else None,
            split_ids,
        )
        self.checkpoint_kind = checkpoint
        self.checkpoint_info = self.checkpoint_catalog.info(checkpoint, refresh=True)
        self.auto_stop = bool(auto_stop)
        self.reopen_on_move = bool(reopen_on_move)
        self.sim_lib_path = None
        self.state_version = 0
        self.step_count = 0
        self.total_decisions = 0
        self.hold = 0
        self.longest = 0
        self.age = 0
        self.unsafe = False
        self.bilateral = False
        self.success = False
        self.timeout = False
        self.placed = [0.334, -0.039]
        self.bottle = [0.334, -0.039, TABLE_Z + HB]
        self.grip = [0.30, -0.05, TABLE_Z + 0.05]
        self.jaw_travel = 0.04
        self.jaw_target = 0.04
        self.reset_id = None
        self.substage = 0
        self.closed = False
        self.calls: list[tuple[str, object]] = []
        self.reset_random(None)

    def _bottle_dict(self):
        x, y, z = self.bottle
        in_patch = (
            INIT_PATCH["x_min"] <= x <= INIT_PATCH["x_max"]
            and INIT_PATCH["y_min"] <= y <= INIT_PATCH["y_max"]
        )
        return {
            "x": x, "y": y, "z": z,
            "x_mm": x * 1000.0, "y_mm": y * 1000.0, "z_mm": z * 1000.0,
            "tilt_deg": 0.0, "in_patch": in_patch, "ood": not in_patch,
            "pose": [x, y, z, 0.0, 0.0, 0.0, 1.0],
        }

    def status(self):
        hold_ms = self.hold * 2.0
        if self.unsafe:
            label = "Unsafe"
        elif self.hold >= DWELL_TICKS:
            label = "Grasped"
        elif self.hold > 0:
            label = "Pinching"
        else:
            label = "Approaching"
        return {
            "status": label,
            "step": self.step_count,
            "age": self.age,
            "total_decisions": self.total_decisions,
            "time_ms": self.step_count * 10.0,
            "hold_ticks": self.hold,
            "hold_ms": hold_ms,
            "hold_progress": min(1.0, self.hold / float(DWELL_TICKS)),
            "longest_hold_ticks": self.longest,
            "longest_hold_ms": self.longest * 2.0,
            "bilateral": self.bilateral,
            "unsafe": self.unsafe,
            "success": self.success,
            "timeout": self.timeout,
            "bottle": self._bottle_dict(),
            "placed": {
                "x": self.placed[0], "y": self.placed[1],
                "x_mm": self.placed[0] * 1000.0, "y_mm": self.placed[1] * 1000.0,
            },
            "grip": {
                "x": self.grip[0], "y": self.grip[1], "z": self.grip[2],
                "x_mm": self.grip[0] * 1000.0, "y_mm": self.grip[1] * 1000.0,
            },
            "forces": [0.0] * 8,
            "pad_force_n": [0.0, 0.0, 1.5, 1.6],
            "f1_n": 1.5,
            "f2_n": 1.6,
            "penetration_mm": 0.01,
            "peak_depth_mm": 0.02,
            "peak_force_n": 3.0,
            "current_peak_force_n": 2.0,
            "current_depth_mm": 0.01,
            "jaw_travel_mm": self.jaw_travel * 1000.0,
            "jaw_target_mm": self.jaw_target * 1000.0,
            "q16": [0.0] * 16,
            "target16": [0.0] * 16,
            "action": [0.0] * 8,
            "reset_id": self.reset_id,
            "substage": self.substage,
            "substage_name": "approach" if self.substage == 0 else "enveloping",
            "auto_stop": self.auto_stop,
            "reopen_on_move": self.reopen_on_move,
            "checkpoint": {
                "kind": self.checkpoint_kind,
                "iteration": self.checkpoint_info.get("iteration"),
                "sha256_prefix": self.checkpoint_info.get("sha256_prefix"),
                "mtime_ms": self.checkpoint_info.get("mtime_ms"),
            },
            "state_version": self.state_version,
        }

    def step_decision(self):
        self.calls.append(("step", None))
        self.step_count += 1
        self.total_decisions += 1
        self.age = min(HORIZON, self.age + 1)
        self.hold = min(DWELL_TICKS, self.hold + 1)
        self.longest = max(self.longest, self.hold)
        self.success = self.hold >= DWELL_TICKS
        self.state_version += 1
        return {
            "done": self.success,
            "success": self.success,
            "unsafe": self.unsafe,
            "timeout": self.timeout,
            "hold_ticks": self.hold,
            "longest_ticks": self.longest,
            "age": self.age,
        }

    def move_bottle(self, x, y):
        x = float(x)
        y = float(y)
        if not (TABLE_BOUNDS["x_min"] <= x <= TABLE_BOUNDS["x_max"]):
            raise ValueError("x out of bounds")
        if not (TABLE_BOUNDS["y_min"] <= y <= TABLE_BOUNDS["y_max"]):
            raise ValueError("y out of bounds")
        self.calls.append(("move", (x, y)))
        self.placed = [x, y]
        self.bottle = [x, y, TABLE_Z + HB]
        self.hold = 0
        self.longest = 0
        self.age = 0
        self.unsafe = False
        self.success = False
        if self.reopen_on_move:
            self.jaw_target = FINGER_HI
        self.state_version += 1
        return {"x": x, "y": y}

    def open_jaw(self):
        self.calls.append(("jaw", None))
        self.jaw_target = FINGER_HI
        self.hold = 0
        self.longest = 0
        self.success = False
        self.state_version += 1
        return {"jaw_target_mm": self.jaw_target * 1000.0}

    def reset_random(self, substage=None, *, reset_id=None):
        sub = parse_substage(substage, allow_any=True) if substage is not None else None
        chosen_id, row, actual = self.reset_catalog.sample(sub, reset_id=reset_id, rng=random.Random(3))
        parsed = parse_reset_row(row)
        self.reset_id = chosen_id
        self.substage = actual
        self.bottle = [float(parsed["bottle_pose"][0]), float(parsed["bottle_pose"][1]),
                       float(parsed["bottle_pose"][2])]
        self.placed = [self.bottle[0], self.bottle[1]]
        self.hold = 0
        self.longest = 0
        self.age = 0
        self.step_count = 0
        self.unsafe = False
        self.success = False
        self.timeout = False
        self.jaw_target = float(parsed["target"][15])
        self.jaw_travel = float(parsed["q"][16])
        self.calls.append(("reset", chosen_id))
        self.state_version += 1
        return {"reset_id": chosen_id, "substage": actual}

    def switch_checkpoint(self, kind):
        path = self.run_dir / f"{kind}.gl45"
        if not path.is_file():
            raise ValueError(f"{kind} checkpoint is not available at {path}")
        self.checkpoint_kind = kind
        self.checkpoint_info = self.checkpoint_catalog.info(kind, refresh=True)
        self.calls.append(("checkpoint", kind))
        self.state_version += 1
        return dict(self.checkpoint_info)

    def frame_state(self):
        return {
            "q16": [0.0] * 16,
            "bottle_pose": [self.bottle[0], self.bottle[1], self.bottle[2], 0.0, 0.0, 0.0, 1.0],
            "cap_pose": [self.bottle[0], self.bottle[1], self.bottle[2] + SEAT_OFFSET, 0.0, 0.0, 0.0, 1.0],
            "table_z": TABLE_Z,
        }

    def meta(self):
        checkpoints = {
            kind: self.checkpoint_catalog.info(kind, refresh=True) for kind in ("best", "latest")
        }
        return {
            "title": "GL45 Live Grasp Policy",
            "run_dir": str(self.run_dir),
            "config": self.config,
            "checkpoints": checkpoints,
            "latest_metrics": {"available": False},
            "views": list(VIEWS),
            "default_view": "closeup",
            "default_checkpoint": self.checkpoint_kind,
            "speeds": [0.25, 0.5, 1.0],
            "default_speed": 1.0,
            "table": dict(TABLE_BOUNDS),
            "init_patch": dict(INIT_PATCH),
            "nominal_bottle_xy": [0.334, -0.039],
            "table_z": TABLE_Z,
            "bottle_half_height": HB,
            "seat_offset": SEAT_OFFSET,
            "horizon_steps": HORIZON,
            "dwell_ticks": DWELL_TICKS,
            "decision_ms": 10.0,
            "ticks_per_decision": 5,
            "dt": 0.002,
            "reset": self.reset_catalog.counts(),
            "sim_lib": None,
        }

    def close(self):
        self.closed = True


class FakeRenderer:
    def __init__(self):
        self.calls = []
        self.closed = False

    def render(self, frame, view):
        self.calls.append((view, dict(frame)))
        return b"\xff\xd8\xff\xd9fake-jpeg"

    def close(self):
        self.closed = True


def http_request(port: int, method: str, path: str, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        return resp.status, resp.getheader("Content-Type"), resp.read()
    finally:
        conn.close()


def dir_snapshot(root: Path) -> list[tuple[str, int, int, str]]:
    out = []
    for path in sorted(root.rglob("*")):
        if path.is_file():
            stat = path.stat()
            out.append(
                (
                    str(path.relative_to(root)),
                    stat.st_size,
                    stat.st_mtime_ns,
                    hashlib.sha256(path.read_bytes()).hexdigest(),
                )
            )
    return out


# ---------------------------------------------------------------------------
# Unit tests (no GPU/EGL)
# ---------------------------------------------------------------------------


def test_bf16_rounding_and_mmp_layout():
    assert to_bf16(1.0) == 1.0
    # Ties to even: 0x3F808000 rounds down to 1.0, 0x3F818000 rounds up.
    assert to_bf16(1.00390625) == 1.0
    assert to_bf16(1.01171875) == 1.015625
    assert to_bf16(-1.00390625) == -1.0
    rounded = to_bf16(np.array([1.00390625, 1.01171875, -3.1415927], dtype=np.float32))
    bits = rounded.view(np.uint32)
    assert np.all((bits & np.uint32(0xFFFF)) == 0)

    offsets, total = mmp_actor_layout()
    # obs 64 -> 128 -> 128 -> 2*8 (padded to 64-float alignment); critic follows.
    assert offsets[0] == (0, 8192)
    assert offsets[1] == (8320, 24704)
    assert offsets[2] == (24832, 26880)
    assert total == 51968


def test_policy_forward_uses_normalizer_clip_and_elu():
    offsets, total = mmp_actor_layout()
    params = np.zeros(total, dtype=np.float32)
    norm = np.zeros(3 * OBS_DIM, dtype=np.float32)
    norm[OBS_DIM : 2 * OBS_DIM] = 1.0  # var
    norm[2 * OBS_DIM : 3 * OBS_DIM] = 1.0  # std
    # Output bias only: zero weights make hidden activations ELU(0) = 0.
    bias = np.arange(16, dtype=np.float32) * 0.125
    w2, b2 = offsets[2]
    params[b2 : b2 + 16] = bias
    policy = GraspPolicy(params, norm)
    action = policy.act(np.zeros(OBS_DIM, dtype=np.float32))
    np.testing.assert_allclose(action, bias[:ACT_DIM], atol=0.0)
    # Deterministic: identical input gives identical output.
    np.testing.assert_array_equal(action, policy.act(np.zeros(OBS_DIM, dtype=np.float32)))

    # Pass input 0 through one hidden unit and verify the +10 clip + ELU path.
    params = np.zeros(total, dtype=np.float32)
    w0, b0 = offsets[0]
    w1, b1 = offsets[1]
    w2, b2 = offsets[2]
    params[w0 + 0 * WIDTH + 0] = 1.0  # input 0 -> hidden0 unit 0
    params[w1 + 0 * WIDTH + 0] = 1.0  # hidden0 unit 0 -> hidden1 unit 0
    params[w2 + 0 * 16 + 0] = 1.0  # hidden1 unit 0 -> output 0
    policy = GraspPolicy(params, norm)
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    obs[0] = 1000.0  # normalized to 1000, clipped to 10
    out = policy.act(obs)
    assert out[0] == pytest.approx(10.0, rel=1e-2)
    obs[0] = -5.0  # normalized -5, two hidden ELU layers (with BF16 rounding)
    out = policy.act(obs)
    expected = math.expm1(math.expm1(-5.0))
    assert out[0] == pytest.approx(expected, abs=2e-2)

    with pytest.raises(ValueError):
        GraspPolicy(params[:-1], norm)
    bad = norm.copy()
    bad[0] = float("nan")
    with pytest.raises(ValueError):
        GraspPolicy(params, bad)


def test_model_joints_and_python_fk():
    joints = load_model_joints()
    assert len(joints) == 18
    assert joints[16].lower == 0.0 and joints[16].upper == pytest.approx(0.05)
    assert joints[16].velocity == pytest.approx(1.0)
    fk = arm_fk(np.zeros(18, dtype=np.float32), joints)
    assert fk.shape == (18, 7) and np.isfinite(fk).all()
    # Right joint 1 origin is the baked xyz.
    np.testing.assert_allclose(fk[9, :3], joints[9].xyz, atol=1e-5)
    np.testing.assert_allclose(fk[9, 3:], [0.70710678, 0.0, 0.0, 0.70710678], atol=1e-5)
    # Fingers are siblings with opposite prismatic axes: opening separates them.
    separation = float(np.linalg.norm(fk[16, :3] - fk[17, :3]))
    assert separation > 0.005
    fk_open = arm_fk(np.array([0.0] * 16 + [0.05, 0.05], dtype=np.float32), joints)
    open_separation = float(np.linalg.norm(fk_open[16, :3] - fk_open[17, :3]))
    assert open_separation == pytest.approx(separation + 0.1, abs=1e-4)
    mid = (fk[16, :3] + fk[17, :3]) * 0.5
    frame_quat = fk[16, 3:]
    bottle_xyz = mid + _rot(frame_quat, np.array([0.0, 0.0, 0.065], dtype=np.float32))
    bottle = np.array([bottle_xyz[0], bottle_xyz[1], bottle_xyz[2], 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    _inv, rel, up, mid2 = gripper_pose(fk, bottle)
    np.testing.assert_allclose(rel, [0.0, 0.0, 0.0], atol=1e-5)
    assert np.linalg.norm(up) == pytest.approx(1.0, abs=1e-5)
    np.testing.assert_allclose(mid2, mid, atol=1e-6)


def test_static_viewer_asset_is_self_contained_and_has_required_controls():
    html = (
        REPO_ROOT / "python/openarm_mmp/webapp/static/live_grasp_viewer.html"
    ).read_text(encoding="utf-8")
    for token in (
        "Grip close-up",
        "Overview",
        "Right wrist",
        "Overview + 4 Cams",
        'id="play-btn"',
        'id="step10-btn"',
        'id="step50-btn"',
        'id="speed-seg"',
        'id="auto-stop"',
        'id="checkpoint-seg"',
        'id="reopen-jaw"',
        'id="x-slider"',
        'id="y-slider"',
        'id="random-patch-btn"',
        'id="presets"',
        'id="open-jaw-btn"',
        'id="reset-substage"',
        'id="reset-btn"',
        'id="table-pad"',
        'id="status-badge"',
        'id="hold-fill"',
        'id="m-forces"',
        'id="m-bxy"',
        'id="m-bzt"',
        'id="m-pen"',
        'id="m-jaw"',
        'id="action-bars"',
        'id="view-tabs"',
        'id="frame-img"',
        "Re-open jaw on bottle move",
        "Auto-stop on 200-step horizon",
        "Random in-patch",
        "trained init patch",
    ):
        assert token in html, token
    assert "http://" not in html and "https://" not in html
    assert "<script src=" not in html and '<link rel="stylesheet"' not in html


def test_cli_parser_defaults():
    parser = build_parser()
    parsed = parser.parse_args(["--run-dir", "/tmp/run"])
    assert parsed.run_dir == Path("/tmp/run")
    assert parsed.host == "127.0.0.1"
    assert parsed.port == 8792
    assert parsed.bank_npz.name == "reset_bank_init_4096.npz"
    assert parsed.sim_lib is None
    parsed = parser.parse_args(
        ["--run-dir", "/tmp/run", "--sim-lib", "/x/y.so", "--port", "9999", "--host", "0.0.0.0"]
    )
    assert parsed.sim_lib == Path("/x/y.so")
    assert parsed.port == 9999 and parsed.host == "0.0.0.0"
    script = REPO_ROOT / "scripts/live_grasp_viewer.py"
    assert script.is_file()
    text = script.read_text(encoding="utf-8")
    assert "build_parser" in text and "serve" in text


def test_reset_catalog_val_bin_and_bank_npz(tmp_path):
    run_dir = make_run_dir(tmp_path)
    catalog = LiveResetCatalog(run_dir, None, {"val": [10, 11, 12, 13]})
    counts = catalog.counts()
    assert counts["source"].endswith("val.bin")
    assert counts["count"] == 4 and counts["approach"] == 2 and counts["enveloping"] == 2
    rid, row, sub = catalog.sample(0, rng=random.Random(1))
    assert rid in (10, 11) and sub == 0 and len(row) == ROW_BYTES
    rid, row, sub = catalog.sample(1, reset_id=12)
    assert rid == 12 and sub == 1
    with pytest.raises(ValueError):
        catalog.sample(1, reset_id=10)
    with pytest.raises(ValueError):
        catalog.sample(0, reset_id=999)

    # Fall back to the repo reset-bank npz when val.bin is absent.
    run_dir2 = make_run_dir(tmp_path / "npz", with_val=False)
    bank = LiveResetCatalog(run_dir2, DEFAULT_BANK, {"val": [10, 11, 12, 13]})
    bank_counts = bank.counts()
    assert bank_counts["source"] == str(DEFAULT_BANK)
    assert bank_counts["count"] == 4096
    assert bank_counts["approach"] == 2048 and bank_counts["enveloping"] == 2048
    a = bank.sample(0, rng=random.Random(5))
    b = bank.sample(0, rng=random.Random(5))
    assert a[0] == b[0] and a[2] == 0
    with pytest.raises(ValueError):
        LiveResetCatalog(run_dir2, tmp_path / "missing.npz", None)


def test_http_api_with_fake_engine_and_read_only_run_dir(tmp_path):
    run_dir = make_run_dir(tmp_path)
    renderer = FakeRenderer()
    session = LiveGraspViewerSession(
        run_dir, renderer=renderer, engine=FakeEngine(run_dir), playing=False
    )
    server = create_app(run_dir, port=0, session=session)
    before = dir_snapshot(run_dir)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        port = server.server_port
        status, ctype, body = http_request(port, "GET", "/")
        assert status == 200 and "text/html" in ctype
        assert b"GL45 Live Grasp Policy" in body

        status, _, body = http_request(port, "GET", "/api/health")
        assert status == 200 and json.loads(body) == {"ok": True}

        status, _, body = http_request(port, "GET", "/api/meta")
        assert status == 200 and "NaN" not in body.decode()
        meta = json.loads(body)
        assert meta["checkpoints"]["best"]["iteration"] == 700
        assert meta["checkpoints"]["latest"]["iteration"] == 800
        assert meta["default_view"] == "closeup"
        assert meta["table"] == TABLE_BOUNDS and meta["init_patch"] == INIT_PATCH
        assert meta["reset"]["count"] == 4
        assert meta["views"] == list(VIEWS)

        status, _, body = http_request(port, "GET", "/api/status")
        assert status == 200 and "NaN" not in body.decode()
        st = json.loads(body)
        assert st["ok"] is True and st["status"] == "Paused" and st["playing"] is False
        assert st["bottle"]["in_patch"] in (True, False)
        for key in ("hold_ms", "f1_n", "f2_n", "jaw_travel_mm", "jaw_target_mm", "sim_hz", "render_fps"):
            assert key in st

        status, ctype, body = http_request(port, "GET", "/api/frame?view=closeup")
        assert status == 200 and ctype == "image/jpeg"
        assert body == b"\xff\xd8\xff\xd9fake-jpeg"
        assert renderer.calls[-1][0] == "closeup"
        for view in VIEWS:
            status, ctype, body = http_request(port, "GET", f"/api/frame?view={view}")
            assert status == 200 and ctype == "image/jpeg" and body[:2] == b"\xff\xd8"
        status, _, _ = http_request(port, "GET", "/api/frame?view=sideways")
        assert status == 400

        # Step pauses playback and advances by whole 10 ms decisions.
        status, _, body = http_request(
            port, "POST", "/api/step", body=json.dumps({"ms": 10}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        st = json.loads(body)
        assert st["step"] == 1 and st["playing"] is False
        status, _, body = http_request(
            port, "POST", "/api/step", body=json.dumps({"ms": 50}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200 and json.loads(body)["step"] == 6
        for bad_ms in (15, 0, 5000):
            status, _, _ = http_request(
                port, "POST", "/api/step", body=json.dumps({"ms": bad_ms}),
                headers={"Content-Type": "application/json"},
            )
            assert status == 400

        # Live bottle move.
        status, _, body = http_request(
            port, "POST", "/api/bottle", body=json.dumps({"x": 0.35, "y": -0.08}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200 and "NaN" not in body.decode()
        st = json.loads(body)
        assert st["placed"]["x"] == 0.35 and st["placed"]["y"] == -0.08
        assert st["bottle"]["x_mm"] == pytest.approx(350.0)
        assert st["hold_ms"] == 0.0 and st["unsafe"] is False
        assert st["jaw_target_mm"] == pytest.approx(FINGER_HI * 1000.0)
        assert st["bottle"]["in_patch"] is True
        # mm aliases and validation.
        status, _, body = http_request(
            port, "POST", "/api/bottle", body=json.dumps({"x_mm": 460, "y_mm": 40}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        st = json.loads(body)
        assert st["bottle"]["in_patch"] is False and st["bottle"]["ood"] is True
        for bad in ({"x": 0.1, "y": 0.0}, {"x": 0.3, "y": 0.5}, {"x": 0.3}, {}):
            status, _, _ = http_request(
                port, "POST", "/api/bottle", body=json.dumps(bad),
                headers={"Content-Type": "application/json"},
            )
            assert status == 400

        # Reset random approach/enveloping.
        status, _, body = http_request(
            port, "POST", "/api/reset", body=json.dumps({"substage": "enveloping"}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        st = json.loads(body)
        assert st["substage_name"] == "enveloping" and st["reset_id"] in (12, 13)
        status, _, body = http_request(
            port, "POST", "/api/reset", body=json.dumps({"substage": "approach", "reset_id": 11}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200 and json.loads(body)["reset_id"] == 11
        status, _, _ = http_request(
            port, "POST", "/api/reset", body=json.dumps({"substage": "approach", "reset_id": 12}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 400

        # Checkpoint switch.
        status, _, body = http_request(
            port, "POST", "/api/checkpoint", body=json.dumps({"kind": "latest"}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        res = json.loads(body)
        assert res["checkpoint"]["kind"] == "latest" and res["checkpoint"]["iteration"] == 800
        assert res["status"]["checkpoint"]["kind"] == "latest"
        status, _, _ = http_request(
            port, "POST", "/api/checkpoint", body=json.dumps({"kind": "nope"}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 400

        # Play/pause, deterministic advance and settings.
        status, _, body = http_request(
            port, "POST", "/api/play", body=json.dumps({"playing": True}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200 and json.loads(body)["playing"] is True
        status, _, _ = http_request(
            port, "POST", "/api/play", body=json.dumps({}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 400
        before_decisions = session.engine.total_decisions
        session._last_advance = 100.0
        ran = session.advance(now=100.05)  # 50 ms at 1x = 5 decisions
        assert ran == 5
        assert session.engine.total_decisions == before_decisions + 5
        status, _, body = http_request(
            port, "POST", "/api/settings",
            body=json.dumps({"speed": 0.5, "auto_stop": True, "reopen_on_move": False}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200
        st = json.loads(body)
        assert st["speed"] == 0.5 and st["auto_stop"] is True and st["reopen_on_move"] is False
        status, _, _ = http_request(
            port, "POST", "/api/settings", body=json.dumps({"speed": 3.0}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 400

        # Open right jaw.
        status, _, body = http_request(
            port, "POST", "/api/jaw", body=json.dumps({"open": True}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200 and json.loads(body)["jaw_target_mm"] == pytest.approx(50.0)

        # Malformed requests and 404s.
        status, _, _ = http_request(
            port, "POST", "/api/step", body="{bad", headers={"Content-Type": "application/json"}
        )
        assert status == 400
        status, _, _ = http_request(
            port, "POST", "/api/step", body="{}", headers={"Content-Type": "text/plain"}
        )
        assert status == 415
        status, _, _ = http_request(port, "GET", "/api/nope")
        assert status == 404
        status, _, _ = http_request(port, "POST", "/api/nope", body="{}",
                                    headers={"Content-Type": "application/json"})
        assert status == 404
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()

    assert dir_snapshot(run_dir) == before, "viewer must not modify the training run directory"
    assert renderer.closed is True
    assert session.closed is True
    assert session.engine.closed is True


def test_auto_stop_pauses_on_done(tmp_path):
    run_dir = make_run_dir(tmp_path)
    engine = FakeEngine(run_dir, auto_stop=True)
    engine.hold = DWELL_TICKS - 1
    session = LiveGraspViewerSession(
        run_dir, renderer=FakeRenderer(), engine=engine, playing=True
    )
    session._last_advance = 10.0
    ran = session.advance(now=10.2)
    assert ran >= 1
    assert session.playing is False
    session.close()


# ---------------------------------------------------------------------------
# GPU / EGL tests on popdesk
# ---------------------------------------------------------------------------


def _sample_val_rows(run_dir: Path, count: int = 8) -> tuple[list[int], list[bytes]]:
    rows = np.frombuffer((run_dir / "val.bin").read_bytes(), dtype="<f4").reshape(-1, 52)
    approach = np.where(rows[:, 51] == 0)[0][: count // 2]
    enveloping = np.where(rows[:, 51] == 1)[0][: count // 2]
    indices = [int(i) for i in np.concatenate([approach, enveloping])]
    return indices, [rows[i].astype("<f4").tobytes() for i in indices]


@pytest.mark.skipif(not GPU_READY, reason="popdesk GL45 run directory / FastSim library unavailable")
def test_native_parity_with_grasp_rollout(tmp_path):
    assert RUN_DIR is not None and SIM_LIB is not None
    if ROLLOUT_BIN is None:
        pytest.fail("native grasp_rollout binary not found; build it or set OPENARM_GRASP_ROLLOUT")
    indices, row_bytes = _sample_val_rows(RUN_DIR, 8)
    bank = tmp_path / "selected.bin"
    bank.write_bytes(b"".join(row_bytes))
    out = tmp_path / "native.json"
    env = os.environ.copy()
    cuda_lib = "/usr/local/cuda-12.3/lib64"
    if os.path.isdir(cuda_lib):
        env["LD_LIBRARY_PATH"] = cuda_lib + (
            ":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else ""
        )
    proc = subprocess.run(
        [
            str(ROLLOUT_BIN),
            "--bank", str(bank),
            "--checkpoint", str(RUN_DIR / "best.gl45"),
            "--out", str(out),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stderr
    native = json.loads(out.read_text())
    assert native["aggregate"]["episodes"] == 8
    assert native["aggregate"]["successes"] == 8, "native validation rows must all succeed"

    engine = LiveGraspEngine(RUN_DIR, sim_lib=SIM_LIB, reset_to_random=False)
    max_diff = {
        "step1_action": 0.0,
        "first10_action": 0.0,
        "action": 0.0,
        "q16": 0.0,
        "bottle": 0.0,
        "cap": 0.0,
        "forces": 0.0,
        "pad": 0.0,
        "target": 0.0,
    }
    try:
        for row_index, row, native_row in zip(indices, row_bytes, native["rollouts"]):
            engine._load_row(row, reset_id=row_index)
            frames = native_row["frames"]
            frame0 = frames[0]
            st0 = engine.status()
            np.testing.assert_allclose(
                np.asarray(st0["q16"], dtype=np.float64),
                np.asarray(frame0["q16"], dtype=np.float64),
                atol=1e-6,
            )
            np.testing.assert_allclose(
                np.asarray(st0["bottle"]["pose"], dtype=np.float64),
                np.asarray(frame0["bottle_pose"], dtype=np.float64),
                atol=1e-6,
            )
            n_steps = int(native_row["steps"])
            terminal = None
            for step in range(1, n_steps + 1):
                result = engine.step_decision()
                frame = frames[step]
                st = engine.status()
                d_action = float(
                    np.max(np.abs(np.asarray(st["action"]) - np.asarray(frame["action"])))
                )
                if step == 1:
                    max_diff["step1_action"] = max(max_diff["step1_action"], d_action)
                if step <= 10:
                    max_diff["first10_action"] = max(max_diff["first10_action"], d_action)
                max_diff["action"] = max(max_diff["action"], d_action)
                max_diff["q16"] = max(
                    max_diff["q16"],
                    float(np.max(np.abs(np.asarray(st["q16"]) - np.asarray(frame["q16"])))),
                )
                max_diff["bottle"] = max(
                    max_diff["bottle"],
                    float(
                        np.max(
                            np.abs(
                                np.asarray(st["bottle"]["pose"]) - np.asarray(frame["bottle_pose"])
                            )
                        )
                    ),
                )
                max_diff["cap"] = max(
                    max_diff["cap"],
                    float(
                        np.max(
                            np.abs(np.asarray(engine.state["cap_pose"]) - np.asarray(frame["cap_pose"]))
                        )
                    ),
                )
                max_diff["forces"] = max(
                    max_diff["forces"],
                    float(np.max(np.abs(np.asarray(st["forces"]) - np.asarray(frame["forces"])))),
                )
                max_diff["pad"] = max(
                    max_diff["pad"],
                    float(
                        np.max(
                            np.abs(
                                np.asarray(engine.state["step_pad_vectors"])
                                - np.asarray(frame["pad_vectors"])
                            )
                        )
                    ),
                )
                max_diff["target"] = max(
                    max_diff["target"],
                    float(
                        np.max(
                            np.abs(np.asarray(st["target16"]) - np.asarray(frame["target16"]))
                        )
                    ),
                )
                if result["done"] or step == n_steps:
                    terminal = (step, result, frame)
                    break
            assert terminal is not None
            step, result, frame = terminal
            assert step == n_steps, f"row {row_index}: live finished at {step}, native {n_steps}"
            assert result["success"] is True and frame["success"] is True
            assert result["unsafe"] is False and frame["unsafe"] is False
            assert result["hold_ticks"] == int(round(frame["hold_ticks"])), row_index
    finally:
        engine.close()

    # Exact policy parity before any contact chaos; tight closed-loop agreement after.
    assert max_diff["step1_action"] < 1e-5, max_diff
    assert max_diff["first10_action"] < 1e-3, max_diff
    assert max_diff["q16"] < 5e-3, max_diff
    assert max_diff["bottle"] < 2e-3, max_diff
    assert max_diff["cap"] < 2e-3, max_diff
    assert max_diff["forces"] < 2.5, max_diff
    assert max_diff["pad"] < 2.0, max_diff
    assert max_diff["target"] < 5e-3, max_diff
    print("PARITY max diffs vs native grasp_rollout:", max_diff)


@pytest.mark.skipif(not GPU_READY, reason="popdesk GL45 run directory / FastSim library unavailable")
def test_live_bottle_repositioning_and_regrasp():
    assert RUN_DIR is not None and SIM_LIB is not None
    split = json.loads((RUN_DIR / "split.json").read_text())
    approach_id = int(split["val"][0])
    engine = LiveGraspEngine(
        RUN_DIR, sim_lib=SIM_LIB, reset_to_random=False, reopen_on_move=True
    )
    try:
        # 1) Approach -> grasp, then move the grasped bottle and re-grasp it live.
        engine.reset_random("approach", reset_id=approach_id)
        result = None
        for _ in range(HORIZON):
            result = engine.step_decision()
            if result["success"]:
                break
        assert result is not None and result["success"] is True
        assert result["hold_ticks"] >= DWELL_TICKS
        old_xy = (float(engine.state["bottle_pose"][0]), float(engine.state["bottle_pose"][1]))

        target = (0.385, -0.075)
        moved = engine.move_bottle(*target)
        st = engine.status()
        bottle = engine.state["bottle_pose"]
        cap = engine.state["cap_pose"]
        np.testing.assert_allclose(
            bottle, [target[0], target[1], TABLE_Z + HB, 0.0, 0.0, 0.0, 1.0], atol=1e-6
        )
        np.testing.assert_allclose(
            cap, [target[0], target[1], TABLE_Z + HB + SEAT_OFFSET, 0.0, 0.0, 0.0, 1.0], atol=1e-6
        )
        np.testing.assert_allclose(engine.state["bottle_vel"], 0.0, atol=0.0)
        np.testing.assert_allclose(engine.state["cap_vel"], 0.0, atol=0.0)
        np.testing.assert_allclose(engine.state["thread"], 0.0, atol=0.0)
        assert st["hold_ticks"] == 0 and st["hold_ms"] == 0.0
        assert st["unsafe"] is False and st["success"] is False
        assert st["bottle"]["in_patch"] is True
        assert st["placed"]["x"] == pytest.approx(target[0])
        assert st["placed"]["y"] == pytest.approx(target[1])
        assert engine.target16[15] == pytest.approx(FINGER_HI)
        assert np.all(np.isfinite(engine.state["q"]))
        assert "NaN" not in dumps_strict(st) and "Infinity" not in dumps_strict(st)
        assert moved["reopened_jaw"] is True

        regrasp = None
        for step in range(1, 251):
            regrasp = engine.step_decision()
            if regrasp["success"]:
                break
        assert regrasp is not None and regrasp["success"] is True, "policy must re-grasp after move"
        assert regrasp["unsafe"] is False
        st = engine.status()
        assert st["hold_ms"] >= 500.0
        assert st["bottle"]["tilt_deg"] < 10.0
        final_x, final_y = st["bottle"]["x"], st["bottle"]["y"]
        assert math.hypot(final_x - target[0], final_y - target[1]) < 0.015
        assert (final_x, final_y) != old_xy

        # 2) Open right jaw action.
        engine.open_jaw()
        st = engine.status()
        assert st["jaw_target_mm"] == pytest.approx(FINGER_HI * 1000.0)
        assert st["hold_ticks"] == 0

        # 3) Move during an in-progress approach (before the grasp) and re-approach.
        engine.reset_random("approach", reset_id=approach_id)
        for _ in range(5):
            engine.step_decision()
        target2 = (0.38, -0.06)
        engine.move_bottle(*target2)
        st = engine.status()
        assert st["hold_ticks"] == 0 and st["unsafe"] is False
        regrasp2 = None
        for step in range(1, 251):
            regrasp2 = engine.step_decision()
            if regrasp2["success"]:
                break
        assert regrasp2 is not None and regrasp2["success"] is True
        st = engine.status()
        assert st["bottle"]["tilt_deg"] < 10.0
        assert math.hypot(st["bottle"]["x"] - target2[0], st["bottle"]["y"] - target2[1]) < 0.015

        # 4) reopen_on_move OFF leaves the jaw target untouched.
        engine.reopen_on_move = False
        before_target = float(engine.target16[15])
        engine.move_bottle(0.36, -0.09)
        assert float(engine.target16[15]) == before_target
        st = engine.status()
        assert st["reopen_on_move"] is False
    finally:
        engine.close()


@pytest.mark.skipif(
    not (GPU_READY and HAVE_MODERNGL),
    reason="popdesk GL45 run directory, FastSim library or EGL/moderngl unavailable",
)
def test_http_api_and_egl_smoke():
    assert RUN_DIR is not None and SIM_LIB is not None
    session = LiveGraspViewerSession(RUN_DIR, sim_lib=SIM_LIB, playing=False)
    try:
        meta = session.meta()
        assert meta["views"] == list(VIEWS)
        assert "NaN" not in dumps_strict(meta)
        # Deterministic playback clock advance.
        session.playing = True
        session._last_advance = 0.0
        ran = session.advance(now=0.05)
        assert ran == 5
        session.playing = False
        st = session.status()
        assert st["total_decisions"] == 5 and st["step"] == 5
        assert "NaN" not in dumps_strict(st)

        server = LiveGraspViewerServer(("127.0.0.1", 0), LiveGraspViewerHandler, session=session)
        server.timeout = 0.5
        port = server.server_port
        results: dict[str, object] = {}

        def client() -> None:
            try:
                status, ctype, body = http_request(port, "GET", "/")
                assert status == 200 and "text/html" in ctype
                assert b"GL45 Live Grasp Policy" in body

                status, _, body = http_request(port, "GET", "/api/meta")
                assert status == 200 and "NaN" not in body.decode()
                meta_http = json.loads(body)
                assert meta_http["checkpoints"]["best"]["available"] is True
                assert meta_http["reset"]["count"] == 410

                status, _, body = http_request(port, "GET", "/api/status")
                assert status == 200 and "NaN" not in body.decode()
                st_http = json.loads(body)
                assert st_http["ok"] is True and st_http["playing"] is False

                for view in VIEWS:
                    status, ctype, body = http_request(port, "GET", f"/api/frame?view={view}")
                    assert status == 200, (view, status, body[:200])
                    assert ctype == "image/jpeg"
                    assert body[:2] == b"\xff\xd8" and len(body) > 2000, (view, len(body))

                status, _, body = http_request(
                    port, "POST", "/api/step", body=json.dumps({"ms": 10}),
                    headers={"Content-Type": "application/json"},
                )
                assert status == 200 and json.loads(body)["step"] == 6

                status, _, body = http_request(
                    port, "POST", "/api/bottle", body=json.dumps({"x": 0.35, "y": -0.08}),
                    headers={"Content-Type": "application/json"},
                )
                assert status == 200 and "NaN" not in body.decode()
                st_move = json.loads(body)
                assert st_move["placed"]["x"] == 0.35 and st_move["placed"]["y"] == -0.08
                assert st_move["hold_ticks"] == 0 and st_move["unsafe"] is False

                status, _, body = http_request(
                    port, "POST", "/api/reset", body=json.dumps({"substage": "approach"}),
                    headers={"Content-Type": "application/json"},
                )
                assert status == 200 and json.loads(body)["substage_name"] == "approach"

                status, _, body = http_request(
                    port, "POST", "/api/checkpoint", body=json.dumps({"kind": "latest"}),
                    headers={"Content-Type": "application/json"},
                )
                assert status == 200
                assert json.loads(body)["checkpoint"]["kind"] == "latest"

                status, _, body = http_request(
                    port, "POST", "/api/checkpoint", body=json.dumps({"kind": "best"}),
                    headers={"Content-Type": "application/json"},
                )
                assert status == 200 and json.loads(body)["checkpoint"]["kind"] == "best"

                status, _, body = http_request(
                    port, "POST", "/api/play", body=json.dumps({"playing": False}),
                    headers={"Content-Type": "application/json"},
                )
                assert status == 200 and json.loads(body)["playing"] is False

                status, _, body = http_request(port, "GET", "/api/status")
                assert status == 200 and "NaN" not in body.decode()
                results["ok"] = True
            except BaseException as exc:  # pragma: no cover - surfaced below
                import traceback

                traceback.print_exc()
                results["error"] = exc
            finally:
                results["done"] = True

        thread = threading.Thread(target=client, daemon=True)
        thread.start()
        while not results.get("done"):
            server.handle_request()
        thread.join(timeout=10)
        assert "error" not in results, repr(results.get("error"))
        assert results.get("ok") is True
        assert thread.is_alive() is False
        server.server_close()
        assert session.closed is True
        assert session.engine.closed is True
        assert session.renderer.rig is None
        with pytest.raises(RuntimeError):
            session.status()
        session.close()  # idempotent
    finally:
        session.close()
