"""Loopback web UI for running the GL45 grasp policy live on FastSim Stage 2 MIT.

Unlike :mod:`openarm_mmp.webapp.grasp_viewer`, which replays recorded native
``grasp_rollout`` traces, this service keeps one ``FastSim`` world and one
deterministic GL45 policy alive on the single HTTP server thread.  Every policy
decision (100 Hz) applies the BF16 mean action exactly like ``grasp_task.cuh``,
advances 5 x 2 ms Stage 2 MIT ticks, and checks the per-tick bilateral grasp
predicate.  The user can teleport the bottle anywhere on the reachable table
patch while the policy keeps running and watch the arm re-approach and re-grasp.

All GL (``WorkcellRenderer`` EGL), CUDA (``FastSim``) and HTTP work runs on the
single server thread.  The training run directory is read only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import secrets
import signal
import struct
import sys
import time
from collections import OrderedDict, deque
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import parse_qs, urlsplit

import numpy as np

from .grasp_viewer import (
    CHECKPOINT_MAGIC,
    CHECKPOINT_VERSION,
    ROW_BYTES,
    CheckpointCatalog,
    FrameRenderer,
    dumps_strict,
    load_split_ids,
    parse_checkpoint_bytes,
    parse_checkpoint_kind,
    read_latest_metrics,
    to_jsonable,
)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8792
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BANK_NPZ = REPO_ROOT / "configs/reset_bank_init_4096.npz"
DEFAULT_RUN_DIR = Path.home() / "metamorphysics-mmp/work/ppo-gl45/outputs/gl45-binary-100k-s17"
MODEL_HEADER_PATH = REPO_ROOT / "generated/openarm_model.h"
_HTML_PATH = Path(__file__).with_name("static") / "live_grasp_viewer.html"

# Policy / task constants matching src/rl/grasp_task.cuh and mmp_ppo.
OBS_DIM = 64
ACT_DIM = 8
WIDTH = 128
HIDDEN_LAYERS = 2
TICKS_PER_DECISION = 5
DT = 0.002
DECISION_MS = 10.0
HORIZON = 200
DWELL_TICKS = 250
NORM_EPS = 0.01
OBS_CLIP = 10.0
MMP_PAD = 64
SUBSTAGES = ("approach", "enveloping")
SUBSTAGE_LABELS = {"approach": "Approach", "enveloping": "Enveloping"}

# Table / bottle geometry (generated/openarm_model.h and src/sim/rigid.cuh).
TABLE_Z = 0.2979482316023998
HB = 0.050
HC = 0.0125
SEAT_OFFSET = 0.105 - HC - HB  # 0.0425 m
FINGER_HI = 0.05
FINGER_LO = 0.0
NOMINAL_BOTTLE_XY = (0.33403126752039086, -0.039103245327819815)
TABLE_BOUNDS = {"x_min": 0.24, "x_max": 0.48, "y_min": -0.22, "y_max": 0.06}
INIT_PATCH = {"x_min": 0.30, "x_max": 0.42, "y_min": -0.15, "y_max": -0.01}
VIEWS = ("closeup", "overview", "right_wrist", "all")
SPEEDS = (0.25, 0.5, 1.0)
# SPEC 16-actuator order -> 18-DOF mimic order (matches reset_bank.ACTUATOR_TO_Q18).
ACTUATORS = np.array([*range(8), *range(9, 17)], dtype=np.int64)
RIGHT_ARM_Q = np.arange(9, 17, dtype=np.int64)  # q[9:17]: 7 revolute + finger1
PARAM_NAMES = ("breakaway", "running", "seal_angle", "damping", "thread_mu",
               "pad_mu", "table_mu", "cap_mass", "table_z", "gravity")
KP = np.array([80.0] * 7 + [400.0] + [80.0] * 7 + [400.0], dtype=np.float32)
KD = np.array([4.0] * 7 + [5.0] + [4.0] * 7 + [5.0], dtype=np.float32)


# ---------------------------------------------------------------------------
# Small numeric / parsing helpers
# ---------------------------------------------------------------------------


def _require_int(value: Any, name: str, low: int, high: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be an integer") from None
    if not low <= number <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return number


def _require_finite(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _clamp(value: float, low: float, high: float) -> float:
    return low if value < low else (high if value > high else value)


def parse_substage(value: Any, *, allow_any: bool = False) -> int | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        if allow_any:
            return None
        raise ValueError("substage must be approach or enveloping")
    if isinstance(value, bool):
        raise ValueError("substage must be approach or enveloping")
    if isinstance(value, int):
        if value in (0, 1):
            return value
        raise ValueError("substage must be approach (0) or enveloping (1)")
    text = str(value).strip().lower()
    aliases = {
        "approach": 0,
        "pre_grasp_approach": 0,
        "0": 0,
        "enveloping": 1,
        "enveloping_closing": 1,
        "1": 1,
        "any": None,
        "random": None,
    }
    if text not in aliases:
        raise ValueError("substage must be approach, enveloping or any")
    result = aliases[text]
    if result is None and not allow_any:
        raise ValueError("substage must be approach or enveloping")
    return result


def parse_speed(value: Any) -> float:
    speed = _require_finite(value, "speed")
    for allowed in SPEEDS:
        if abs(speed - allowed) < 1e-6:
            return allowed
    raise ValueError(f"speed must be one of {', '.join(str(s) for s in SPEEDS)}")


def parse_bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("true", "1", "yes", "on"):
            return True
        if text in ("false", "0", "no", "off"):
            return False
    raise ValueError(f"{name} must be a boolean")


# ---------------------------------------------------------------------------
# Arm joint table (generated/openarm_model.h) and Python mirror of Arm::fk
# ---------------------------------------------------------------------------

_JOINT_RE = re.compile(
    r"^\s*\{(-?\d+),\s*\{([^}]*)\},\s*\{([^}]*)\},\s*\{([^}]*)\},\s*"
    r"([-+0-9.eE]+),\s*([-+0-9.eE]+),\s*([-+0-9.eE]+),\s*([-+0-9.eE]+),"
)
_SCALAR_RE = r"inline constexpr double {name} = ([-+0-9.eE]+);"


@dataclass(frozen=True)
class JointSpec:
    parent: int
    xyz: np.ndarray
    quat: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float
    velocity: float


def load_model_joints(path: str | Path | None = None) -> tuple[JointSpec, ...]:
    """Parse the 18 baked arm joints from generated/openarm_model.h."""
    header = Path(path) if path is not None else MODEL_HEADER_PATH
    if not header.is_file():
        raise FileNotFoundError(f"model header not found: {header}")
    text = header.read_text(encoding="utf-8")
    start = text.find("arms[18]")
    if start < 0:
        raise ValueError(f"arms[18] table not found in {header}")
    joints: list[JointSpec] = []
    for line in text[start:].splitlines():
        match = _JOINT_RE.match(line)
        if not match:
            continue
        joints.append(
            JointSpec(
                parent=int(match.group(1)),
                xyz=np.asarray([float(v) for v in match.group(2).split(",")], dtype=np.float32),
                quat=np.asarray([float(v) for v in match.group(3).split(",")], dtype=np.float32),
                axis=np.asarray([float(v) for v in match.group(4).split(",")], dtype=np.float32),
                lower=float(match.group(5)),
                upper=float(match.group(6)),
                velocity=float(match.group(8)),
            )
        )
        if len(joints) == 18:
            break
    if len(joints) != 18:
        raise ValueError(f"expected 18 arm joints in {header}, parsed {len(joints)}")
    return tuple(joints)


def load_model_constants(path: str | Path | None = None) -> dict[str, float]:
    header = Path(path) if path is not None else MODEL_HEADER_PATH
    text = header.read_text(encoding="utf-8") if header.is_file() else ""
    out: dict[str, float] = {}
    for name in ("breakaway_torque_Nm", "running_torque_Nm", "seal_release_angle_rad",
                 "damping_Nm_s_per_rad", "thread_friction"):
        match = re.search(_SCALAR_RE.format(name=name), text)
        out[name] = float(match.group(1)) if match else 0.0
    return out


def _f32(value: Any) -> np.float32:
    return np.float32(value)


def _rot(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Quaternion rotate v (xyzw quaternion), mirroring src/sim/spatial.cuh::rot."""
    x, y, z, w = (np.float32(q[0]), np.float32(q[1]), np.float32(q[2]), np.float32(q[3]))
    vx, vy, vz = (np.float32(v[0]), np.float32(v[1]), np.float32(v[2]))
    cx = y * vz - z * vy
    cy = z * vx - x * vz
    cz = x * vy - y * vx
    tx = cx + vx * w
    ty = cy + vy * w
    tz = cz + vz * w
    rx = y * tz - z * ty
    ry = z * tx - x * tz
    rz = x * ty - y * tx
    return np.array([vx + _f32(2.0) * rx, vy + _f32(2.0) * ry, vz + _f32(2.0) * rz], dtype=np.float32)


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Quaternion product a * b (xyzw), mirroring spatial.cuh::operator*."""
    ax, ay, az, aw = (np.float32(a[0]), np.float32(a[1]), np.float32(a[2]), np.float32(a[3]))
    bx, by, bz, bw = (np.float32(b[0]), np.float32(b[1]), np.float32(b[2]), np.float32(b[3]))
    return np.array(
        [
            bx * aw + ax * bw + (ay * bz - az * by),
            by * aw + ay * bw + (az * bx - ax * bz),
            bz * aw + az * bw + (ax * by - ay * bx),
            aw * bw - (ax * bx + ay * by + az * bz),
        ],
        dtype=np.float32,
    )


def _qnorm(q: np.ndarray) -> np.ndarray:
    s = np.float32(1.0) / np.sqrt(
        np.float32(q[0]) * np.float32(q[0]) + np.float32(q[1]) * np.float32(q[1])
        + np.float32(q[2]) * np.float32(q[2]) + np.float32(q[3]) * np.float32(q[3])
    )
    return np.asarray(q, dtype=np.float32) * s


def _turn(axis: np.ndarray, angle: np.float32) -> np.ndarray:
    half = _f32(0.5) * np.float32(angle)
    s = np.sin(half)
    c = np.cos(half)
    return np.array([axis[0] * s, axis[1] * s, axis[2] * s, c], dtype=np.float32)


def arm_fk(q18: np.ndarray, joints: tuple[JointSpec, ...]) -> np.ndarray:
    """Return (18, 7) world poses [pos(3), quat(4)] mirroring Arm::fk/write."""
    q18 = np.asarray(q18, dtype=np.float32)
    out = np.zeros((18, 7), dtype=np.float32)
    identity = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    zero = np.zeros(3, dtype=np.float32)
    for side in (0, 1):
        pos: list[np.ndarray] = [zero] * 9
        rotq: list[np.ndarray] = [identity] * 9
        for i in range(9):
            joint = joints[9 * side + i]
            parent = 6 if i == 8 else i - 1
            base = rotq[parent] if i else identity
            p_parent = pos[parent] if i else zero
            pos[i] = p_parent + _rot(base, joint.xyz)
            origin = _qmul(base, joint.quat)
            axis_world = _rot(origin, joint.axis)
            qi = np.float32(q18[9 * side + (7 if i == 8 else i)])
            if i < 7:
                rotq[i] = _qnorm(_qmul(origin, _turn(joint.axis, qi)))
            else:
                rotq[i] = origin
                pos[i] = pos[i] + axis_world * qi
            k = 9 * side + i
            out[k, :3] = pos[i]
            out[k, 3:] = rotq[i]
    return out


def gripper_pose(fk: np.ndarray, bottle_pose: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mirror grasp_task.cuh::Pose for the right gripper."""
    frame = np.asarray(fk[16], dtype=np.float32)
    inv = np.array([-frame[3], -frame[4], -frame[5], frame[6]], dtype=np.float32)
    mid = (np.asarray(fk[16, :3], dtype=np.float32) + np.asarray(fk[17, :3], dtype=np.float32)) * _f32(0.5)
    rel = _rot(inv, np.asarray(bottle_pose[:3], dtype=np.float32) - mid) - np.array(
        [0.0, 0.0, 0.065], dtype=np.float32
    )
    up = _rot(np.asarray(bottle_pose[3:7], dtype=np.float32), np.array([0.0, 0.0, 1.0], dtype=np.float32))
    return inv, rel, up, mid


# ---------------------------------------------------------------------------
# Deterministic BF16 policy inference (mirrors mmp_ppo actor in eval mode)
# ---------------------------------------------------------------------------


def to_bf16(values: Any) -> np.ndarray:
    """Round float32 values to BF16 (round-to-nearest-even) stored as float32."""
    arr = np.ascontiguousarray(np.asarray(values, dtype=np.float32))
    bits = arr.view(np.uint32)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = bits + np.uint32(0x7FFF) + lsb
    return (rounded & np.uint32(0xFFFF0000)).view(np.float32).copy()


def _padded(count: int, pad: int = MMP_PAD) -> int:
    return (count + pad - 1) // pad * pad


def mmp_actor_layout(obs_dim: int = OBS_DIM, act_dim: int = ACT_DIM, width: int = WIDTH,
                     hidden: int = HIDDEN_LAYERS) -> tuple[list[tuple[int, int]], int]:
    """Offsets (floats) of actor weights/biases in an mmp_ppo parameter vector.

    mmp_ppo pads every weight matrix and bias vector to a multiple of 64 floats
    and stores weights input-major: ``W[in * out + out_idx]``.
    """
    obs_in = (obs_dim + 7) // 8 * 8
    ap = (act_dim + 3) // 4 * 4
    sizes_a = [obs_in] + [width] * hidden + [2 * ap]
    sizes_c = [obs_in] + [width] * hidden + [1]
    offsets: list[tuple[int, int]] = []
    off = 0
    for sizes in (sizes_a, sizes_c):
        for layer in range(len(sizes) - 1):
            w_off = off
            off += _padded(sizes[layer] * sizes[layer + 1])
            b_off = off
            off += _padded(sizes[layer + 1])
            offsets.append((w_off, b_off))
    return offsets, off


def _elu(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    return np.where(arr > _f32(0.0), arr, np.expm1(arr)).astype(np.float32)


class GraspPolicy:
    """One GL45 v1 actor evaluated in deterministic BF16 mean-action mode."""

    def __init__(self, params: np.ndarray, norm: np.ndarray, *, obs_dim: int = OBS_DIM,
                 act_dim: int = ACT_DIM, width: int = WIDTH, hidden: int = HIDDEN_LAYERS):
        if obs_dim != OBS_DIM or act_dim != ACT_DIM or width != WIDTH or hidden != HIDDEN_LAYERS:
            raise ValueError("unsupported GL45 policy architecture")
        params = np.asarray(params, dtype=np.float32)
        norm = np.asarray(norm, dtype=np.float32)
        if norm.size != 3 * obs_dim:
            raise ValueError(f"normalizer must hold {3 * obs_dim} floats, got {norm.size}")
        if not np.isfinite(params).all() or not np.isfinite(norm).all():
            raise ValueError("checkpoint contains non-finite parameters or normalizer")
        offsets, total = mmp_actor_layout(obs_dim, act_dim, width, hidden)
        if params.size != total:
            raise ValueError(f"checkpoint parameter count {params.size} != expected {total}")
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.width = width
        self.hidden = hidden
        self.mean = norm[:obs_dim].astype(np.float32).copy()
        self.var = norm[obs_dim : 2 * obs_dim].astype(np.float32).copy()
        self.std = norm[2 * obs_dim : 3 * obs_dim].astype(np.float32).copy()
        obs_in = (obs_dim + 7) // 8 * 8
        ap = (act_dim + 3) // 4 * 4
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        # Actor layers: 0,1 hidden (bias + ELU, BF16) and 2 output (BF16 GEMM, FP32 bias).
        for layer, (cols, rows) in enumerate(
            ((width, obs_in), (width, width), (2 * ap, width))
        ):
            w_off, b_off = offsets[layer]
            weight = params[w_off : w_off + rows * cols].reshape(rows, cols)
            self.weights.append(to_bf16(weight))
            if layer < hidden:
                bias = params[b_off : b_off + cols]
                self.biases.append(to_bf16(bias))
            else:
                self.biases.append(params[b_off : b_off + cols].astype(np.float32).copy())
        self.out_bias = self.biases[-1]

    def act(self, obs: np.ndarray) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float32)
        if obs.shape != (self.obs_dim,) or not np.isfinite(obs).all():
            raise ValueError(f"observation must be {self.obs_dim} finite floats")
        x = (obs - self.mean) / (self.std + _f32(NORM_EPS))
        x = np.clip(x, -_f32(OBS_CLIP), _f32(OBS_CLIP)).astype(np.float32)
        h = to_bf16(x)
        for layer in range(self.hidden):
            z = h @ self.weights[layer]
            z = z + self.biases[layer]
            h = to_bf16(_elu(z))
        out = h @ self.weights[-1] + self.out_bias
        return np.asarray(out[: self.act_dim], dtype=np.float32).copy()


def load_policy_snapshot(path: str | Path) -> tuple[dict[str, Any], GraspPolicy]:
    """Read one GL45 v1 snapshot (read only) and build its deterministic policy."""
    path = Path(path)
    data = path.read_bytes()
    info = parse_checkpoint_bytes(data, path)
    if info["obs_dim"] != OBS_DIM or info["act_dim"] != ACT_DIM or info["width"] != WIDTH:
        raise ValueError(
            f"checkpoint architecture obs={info['obs_dim']} act={info['act_dim']} "
            f"width={info['width']} does not match GL45 live policy"
        )
    params_count = int(info["params"])
    params = np.frombuffer(data, dtype="<f4", offset=44, count=params_count).copy()
    norm = np.frombuffer(
        data, dtype="<f4", offset=44 + 3 * params_count * 4, count=3 * OBS_DIM
    ).copy()
    policy = GraspPolicy(params, norm)
    return info, policy


# ---------------------------------------------------------------------------
# Reset-row catalog (val.bin, split.json, or reset-bank .npz)
# ---------------------------------------------------------------------------


class LiveResetCatalog:
    """Read-only access to reset rows used for live random resets."""

    def __init__(self, run_dir: Path, bank_npz: Path | None = None, split_ids: dict[str, list[int]] | None = None):
        self.run_dir = Path(run_dir)
        self.bank_npz = Path(bank_npz).expanduser() if bank_npz is not None else None
        if self.bank_npz is not None and not self.bank_npz.is_absolute() and not self.bank_npz.is_file():
            candidate = REPO_ROOT / self.bank_npz
            if candidate.is_file():
                self.bank_npz = candidate
        self.rows: list[bytes] = []
        self.ids: list[int] = []
        self.substages: list[int] = []
        self.source = ""
        self.error: str | None = None
        try:
            self._load(split_ids)
        except Exception as exc:  # pragma: no cover - defensive boundary
            self.error = str(exc)
            raise

    def _load(self, split_ids: dict[str, list[int]] | None) -> None:
        val_path = self.run_dir / "val.bin"
        if val_path.is_file():
            raw = val_path.read_bytes()
            if raw and len(raw) % ROW_BYTES == 0:
                count = len(raw) // ROW_BYTES
                rows = [raw[i * ROW_BYTES : (i + 1) * ROW_BYTES] for i in range(count)]
                subs = [int(round(struct.unpack_from("<f", row, 51 * 4)[0])) for row in rows]
                if all(s in (0, 1) for s in subs):
                    ids = list(range(count))
                    if split_ids is not None and "val" in split_ids and len(split_ids["val"]) == count:
                        ids = [int(v) for v in split_ids["val"]]
                    self.rows = rows
                    self.ids = ids
                    self.substages = subs
                    self.source = "val.bin"
                    return
        if self.bank_npz is not None and self.bank_npz.is_file():
            with np.load(self.bank_npz, allow_pickle=False) as data:
                keys = ("q", "target", "bottle_pose", "cap_pose", "thread", "substage_id")
                missing = [k for k in keys if k not in data.files]
                if missing:
                    raise ValueError(f"reset bank missing keys: {', '.join(missing)}")
                table = np.column_stack([data[k] for k in keys]).astype("<f4")
            if table.ndim != 2 or table.shape[1] != 52:
                raise ValueError(f"reset bank has unexpected shape {table.shape}")
            raw = table.tobytes()
            count = table.shape[0]
            subs = [int(round(float(table[i, 51]))) for i in range(count)]
            keep = [i for i, s in enumerate(subs) if s in (0, 1)]
            if not keep:
                raise ValueError("reset bank has no approach/enveloping rows")
            self.rows = [raw[i * ROW_BYTES : (i + 1) * ROW_BYTES] for i in keep]
            self.ids = keep
            self.substages = [subs[i] for i in keep]
            self.source = str(self.bank_npz)
            return
        raise ValueError(
            f"cannot load reset rows: {val_path} absent and bank npz {self.bank_npz} unavailable"
        )

    def counts(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "count": len(self.rows),
            "approach": sum(1 for s in self.substages if s == 0),
            "enveloping": sum(1 for s in self.substages if s == 1),
        }

    def sample(
        self,
        substage: int | None = None,
        *,
        reset_id: int | None = None,
        rng: random.Random | secrets.SystemRandom | None = None,
    ) -> tuple[int, bytes, int]:
        if reset_id is not None:
            reset_id = _require_int(reset_id, "reset_id", 0, 10_000_000)
            try:
                index = self.ids.index(reset_id)
            except ValueError:
                raise ValueError(f"reset ID {reset_id} is not available in {self.source}") from None
            actual = self.substages[index]
            if substage is not None and actual != substage:
                raise ValueError(
                    f"reset ID {reset_id} is {SUBSTAGES[actual]}, not {SUBSTAGES[substage]}"
                )
            return reset_id, self.rows[index], actual
        candidates = [
            i for i, s in enumerate(self.substages) if substage is None or s == substage
        ]
        if not candidates:
            name = "any" if substage is None else SUBSTAGES[substage]
            raise ValueError(f"no {name} reset rows available in {self.source}")
        picker = rng or secrets.SystemRandom()
        index = picker.choice(candidates)
        return self.ids[index], self.rows[index], self.substages[index]


def parse_reset_row(row: bytes) -> dict[str, np.ndarray | int]:
    if len(row) != ROW_BYTES:
        raise ValueError(f"reset row must be {ROW_BYTES} bytes, got {len(row)}")
    values = np.frombuffer(row, dtype="<f4")
    substage = int(round(float(values[51])))
    if substage not in (0, 1):
        raise ValueError(f"invalid reset substage {values[51]!r}")
    return {
        "q": values[0:18].astype(np.float32).copy(),
        "target": values[18:34].astype(np.float32).copy(),
        "bottle_pose": values[34:41].astype(np.float32).copy(),
        "cap_pose": values[41:48].astype(np.float32).copy(),
        "thread": values[48:51].astype(np.float32).copy(),
        "substage": substage,
    }


# ---------------------------------------------------------------------------
# Live policy engine (FastSim + exact closed-loop policy + episode state)
# ---------------------------------------------------------------------------


@dataclass
class EpisodeState:
    origin: np.ndarray
    prev: np.ndarray
    hold: int = 0
    longest: int = 0
    age: int = 0
    unsafe: bool = False
    bilateral: bool = False
    depth: float = 0.0
    peak_force: float = 0.0
    cost: float = 0.0
    stage: int = 0
    success: bool = False
    timeout: bool = False

    def copy(self) -> "EpisodeState":
        return EpisodeState(
            origin=self.origin.copy(),
            prev=self.prev.copy(),
            hold=self.hold,
            longest=self.longest,
            age=self.age,
            unsafe=self.unsafe,
            bilateral=self.bilateral,
            depth=self.depth,
            peak_force=self.peak_force,
            cost=self.cost,
            stage=self.stage,
            success=self.success,
            timeout=self.timeout,
        )


STATE_FIELDS = (
    "q", "qd", "filtered_qd", "fk", "target", "bottle_pose", "cap_pose",
    "bottle_vel", "cap_vel", "thread", "forces", "diagnostics", "step_pad_vectors",
)
TICK_READ_FIELDS = (
    "q", "qd", "filtered_qd", "fk", "bottle_pose", "cap_pose", "bottle_vel",
    "cap_vel", "thread", "forces", "diagnostics", "step_pad_vectors",
)


class LiveGraspEngine:
    """One FastSim world driven by the exact GL45 grasp policy."""

    def __init__(
        self,
        run_dir: str | Path,
        *,
        bank_npz: str | Path | None = None,
        sim_lib: str | Path | None = None,
        checkpoint: str = "best",
        auto_stop: bool = False,
        reopen_on_move: bool = True,
        joints: tuple[JointSpec, ...] | None = None,
        random_seed: int | None = None,
        reset_to_random: bool = True,
    ):
        self.run_dir = Path(run_dir).expanduser().resolve()
        if not self.run_dir.is_dir():
            raise FileNotFoundError(f"run directory not found: {self.run_dir}")
        self.sim_lib_path = str(sim_lib) if sim_lib is not None else None
        self.config: dict[str, Any] = {}
        config_path = self.run_dir / "config.json"
        if config_path.is_file():
            try:
                loaded = json.loads(config_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self.config = loaded
            except Exception:
                self.config = {}
        self.split_ids: dict[str, list[int]] | None = None
        try:
            self.split_ids = load_split_ids(self.run_dir)
        except Exception:
            self.split_ids = None
        self.checkpoint_catalog = CheckpointCatalog(self.run_dir, self.config)
        self.reset_catalog = LiveResetCatalog(
            self.run_dir,
            Path(bank_npz).expanduser() if bank_npz is not None else None,
            self.split_ids,
        )
        self.joints = joints if joints is not None else load_model_joints()
        self.constants = load_model_constants()
        self.joint_lower = np.asarray([j.lower for j in self.joints], dtype=np.float32)
        self.joint_upper = np.asarray([j.upper for j in self.joints], dtype=np.float32)
        self.joint_velocity = np.asarray([j.velocity for j in self.joints], dtype=np.float32)
        self.params_nominal = np.asarray(
            [
                self.constants["breakaway_torque_Nm"],
                self.constants["running_torque_Nm"],
                self.constants["seal_release_angle_rad"],
                self.constants["damping_Nm_s_per_rad"],
                self.constants["thread_friction"],
                0.8,
                0.8 * math.sqrt(0.7),
                0.012,
                TABLE_Z,
                9.81,
            ],
            dtype=np.float32,
        )
        self.auto_stop = bool(auto_stop)
        self.reopen_on_move = bool(reopen_on_move)
        self.random = random.Random(random_seed) if random_seed is not None else secrets.SystemRandom()
        self._rng = self.random

        from ..fast_sim import MIT, STAGE_2, FastSim

        self._MIT = MIT
        self._STAGE_2 = STAGE_2
        self.sim = FastSim(1, dt=DT, stage=STAGE_2, mode=MIT, lib_path=sim_lib)

        self.closed = False
        self.state_version = 0
        self.policy: GraspPolicy | None = None
        self.checkpoint_kind = "best"
        self.checkpoint_info: dict[str, Any] = {}
        self.switch_checkpoint(checkpoint)

        self.target16 = np.zeros(16, dtype=np.float32)
        self.episode = EpisodeState(origin=np.zeros(3, dtype=np.float32), prev=np.zeros(8, dtype=np.float32))
        self.state: dict[str, np.ndarray] = {}
        self.placed_xy = (float(NOMINAL_BOTTLE_XY[0]), float(NOMINAL_BOTTLE_XY[1]))
        self.reset_id: int | None = None
        self.substage = 0
        self.step_count = 0
        self.total_decisions = 0

        if reset_to_random:
            try:
                self.reset_random(substage=None)
            except Exception:
                self._load_row(self._default_row(), reset_id=None)

    # -- checkpoint ---------------------------------------------------------

    def _validate_config(self, info: dict[str, Any]) -> None:
        cfg = self.config
        expected_obs = cfg.get("observation_dim")
        if expected_obs is not None and int(expected_obs) != info["obs_dim"]:
            raise ValueError(f"checkpoint observation dim {info['obs_dim']} != config {expected_obs}")
        expected_act = cfg.get("actions")
        if expected_act is not None and int(expected_act) != info["act_dim"]:
            raise ValueError(f"checkpoint action dim {info['act_dim']} != config {expected_act}")
        hidden = cfg.get("hidden")
        if isinstance(hidden, (list, tuple)) and hidden and int(hidden[0]) != info["width"]:
            raise ValueError(f"checkpoint width {info['width']} != config {hidden[0]}")

    def switch_checkpoint(self, kind: Any) -> dict[str, Any]:
        self._check_open()
        kind = parse_checkpoint_kind(kind)
        path = self.run_dir / f"{kind}.gl45"
        if not path.is_file():
            raise ValueError(f"{kind} checkpoint is not available at {path}")
        info, policy = load_policy_snapshot(path)
        self._validate_config(info)
        stat = path.stat()
        info = {
            **info,
            "kind": kind,
            "mtime_ms": int(stat.st_mtime * 1000),
            "pinned": False,
        }
        self.policy = policy
        self.checkpoint_kind = kind
        self.checkpoint_info = info
        self.state_version += 1
        return info

    # -- reset / episode ----------------------------------------------------

    def _check_open(self) -> None:
        if self.closed:
            raise RuntimeError("live grasp engine is closed")

    def _default_row(self) -> bytes:
        return self.reset_catalog.sample(None, rng=self._rng)[1]

    def reset_random(
        self,
        substage: Any = None,
        *,
        reset_id: int | None = None,
    ) -> dict[str, Any]:
        self._check_open()
        sub = parse_substage(substage, allow_any=True) if substage is not None else None
        chosen_id, row, actual = self.reset_catalog.sample(sub, reset_id=reset_id, rng=self._rng)
        self._load_row(row, reset_id=chosen_id)
        return {
            "reset_id": chosen_id,
            "substage": actual,
            "substage_name": SUBSTAGES[actual],
        }

    def _load_row(self, row: bytes, *, reset_id: int | None) -> None:
        parsed = parse_reset_row(row)
        q = parsed["q"]
        target = parsed["target"]
        bottle = parsed["bottle_pose"]
        cap = parsed["cap_pose"]
        thread = parsed["thread"]
        substage = int(parsed["substage"])
        zeros = lambda n: np.zeros(n, dtype=np.float32)
        fields = {
            "q": q,
            "qd": zeros(18),
            "filtered_qd": zeros(18),
            "qdd": zeros(18),
            "target": target,
            "target_qd": zeros(16),
            "kp": KP.copy(),
            "kd": KD.copy(),
            "effort": zeros(16),
            "tau": zeros(16),
            "bottle_pose": bottle,
            "cap_pose": cap,
            "bottle_vel": zeros(6),
            "cap_vel": zeros(6),
            "thread": thread,
            "forces": zeros(8),
            "diagnostics": zeros(6),
            "contact_normals": zeros(24),
            "step_pad_vectors": zeros(12),
            "params": self.params_nominal.copy(),
        }
        self.sim.set_state(**fields)
        fk = arm_fk(q, self.joints)
        self.state = {
            "q": q.copy(),
            "qd": zeros(18),
            "filtered_qd": zeros(18),
            "fk": fk,
            "bottle_pose": bottle.copy(),
            "cap_pose": cap.copy(),
            "bottle_vel": zeros(6),
            "cap_vel": zeros(6),
            "thread": thread.copy(),
            "forces": zeros(8),
            "diagnostics": zeros(6),
            "step_pad_vectors": zeros(12),
        }
        self.target16 = target.astype(np.float32).copy()
        self.episode = EpisodeState(
            origin=bottle[:3].astype(np.float32).copy(),
            prev=zeros(8),
            stage=substage,
        )
        self.placed_xy = (float(bottle[0]), float(bottle[1]))
        self.reset_id = reset_id
        self.substage = substage
        self.step_count = 0
        self.state_version += 1

    def move_bottle(self, x: Any, y: Any) -> dict[str, Any]:
        """Teleport the upright bottle and reseat its cap on the table live."""
        self._check_open()
        x = _require_finite(x, "x")
        y = _require_finite(y, "y")
        if not (TABLE_BOUNDS["x_min"] <= x <= TABLE_BOUNDS["x_max"]):
            raise ValueError(
                f"x must be within [{TABLE_BOUNDS['x_min']}, {TABLE_BOUNDS['x_max']}] m"
            )
        if not (TABLE_BOUNDS["y_min"] <= y <= TABLE_BOUNDS["y_max"]):
            raise ValueError(
                f"y must be within [{TABLE_BOUNDS['y_min']}, {TABLE_BOUNDS['y_max']}] m"
            )
        bottle_z = TABLE_Z + HB
        bottle_pose = np.array([x, y, bottle_z, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        cap_pose = np.array([x, y, bottle_z + SEAT_OFFSET, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        zeros6 = np.zeros(6, dtype=np.float32)
        zeros3 = np.zeros(3, dtype=np.float32)
        target = self.target16.copy()
        if self.reopen_on_move:
            target[15] = np.float32(FINGER_HI)
        self.sim.set_state(
            bottle_pose=bottle_pose,
            cap_pose=cap_pose,
            bottle_vel=zeros6,
            cap_vel=zeros6,
            thread=zeros3,
            target=target,
        )
        self.target16 = target
        self.state["bottle_pose"] = bottle_pose
        self.state["cap_pose"] = cap_pose
        self.state["bottle_vel"] = zeros6.copy()
        self.state["cap_vel"] = zeros6.copy()
        self.state["thread"] = zeros3.copy()
        self.state["step_pad_vectors"] = np.zeros(12, dtype=np.float32)
        self.state["diagnostics"] = np.zeros(6, dtype=np.float32)
        self.state["forces"] = np.zeros(8, dtype=np.float32)
        ep = self.episode
        ep.origin = bottle_pose[:3].astype(np.float32).copy()
        ep.hold = 0
        ep.longest = 0
        ep.age = 0
        ep.unsafe = False
        ep.bilateral = False
        ep.depth = 0.0
        ep.peak_force = 0.0
        ep.success = False
        ep.timeout = False
        self.placed_xy = (float(x), float(y))
        self.state_version += 1
        return {
            "x": float(x),
            "y": float(y),
            "bottle_pose": [float(v) for v in bottle_pose],
            "cap_pose": [float(v) for v in cap_pose],
            "reopened_jaw": bool(self.reopen_on_move),
        }

    def open_jaw(self) -> dict[str, Any]:
        self._check_open()
        target = self.target16.copy()
        target[15] = np.float32(FINGER_HI)
        self.sim.set_state(target=target)
        self.target16 = target
        self.episode.hold = 0
        self.episode.longest = 0
        self.episode.success = False
        self.state_version += 1
        return {"jaw_target_mm": float(target[15] * 1000.0)}

    # -- observation / control / measurement (exact grasp_task.cuh mirror) --

    def observe(self) -> np.ndarray:
        st = self.state
        ep = self.episode
        q = st["q"]
        o = np.zeros(OBS_DIM, dtype=np.float32)
        q_r = q[RIGHT_ARM_Q]
        lower = self.joint_lower[RIGHT_ARM_Q]
        upper = self.joint_upper[RIGHT_ARM_Q]
        vel = self.joint_velocity[RIGHT_ARM_Q]
        o[0:8] = _f32(2.0) * (q_r - lower) / (upper - lower) - _f32(1.0)
        o[8:16] = st["qd"][RIGHT_ARM_Q] / vel
        o[16:24] = st["filtered_qd"][RIGHT_ARM_Q] / vel
        scale = np.full(8, np.float32(0.1), dtype=np.float32)
        scale[7] = np.float32(0.01)
        o[24:32] = (self.target16[8:16] - q_r) / scale
        o[32:40] = ep.prev
        inv, rel, up, _mid = gripper_pose(st["fk"], st["bottle_pose"])
        o[40:43] = rel * _f32(10.0)
        o[43:46] = _rot(inv, up)
        o[46:49] = st["bottle_vel"][:3] * _f32(2.0)
        o[49:52] = st["bottle_vel"][3:6] * _f32(0.2)
        o[52:55] = (st["bottle_pose"][:3] - ep.origin) * _f32(20.0)
        o[55:58] = _rot(inv, st["step_pad_vectors"][6:9]) * _f32(0.2)
        o[58:61] = _rot(inv, st["step_pad_vectors"][9:12]) * _f32(0.2)
        o[61] = np.float32(min(ep.hold, DWELL_TICKS) / float(DWELL_TICKS))
        o[62] = np.float32(max(0.0, 1.0 - min(ep.age, HORIZON) / float(HORIZON)))
        o[63] = up[2]
        return o

    def _apply_control(self, action: np.ndarray) -> None:
        ep = self.episode
        q = self.state["q"]
        target = self.target16
        jitter = np.float32(0.0)
        for j in range(8):
            raw = np.float32(action[j])
            if not np.isfinite(raw):
                ep.unsafe = True
            a = np.float32(_clamp(float(raw), -1.0, 1.0))
            delta = np.float32((a - ep.prev[j]) * _f32(0.5))
            jitter = np.float32(jitter + delta * delta)
            ep.prev[j] = a
            t = np.float32(target[8 + j])
            qj = np.float32(q[9 + j])
            limit = np.float32(0.012 if j == 7 else 0.10)
            step = np.float32(0.001 if j == 7 else 0.015)
            t = np.float32(_clamp(float(t + a * step), float(qj - limit), float(qj + limit)))
            lo = float(self.joint_lower[9 + j])
            hi = float(self.joint_upper[9 + j])
            t = np.float32(_clamp(float(t), lo, hi))
            target[8 + j] = t
        reward = np.float32(-0.0005 * float(jitter) / 8.0)
        ep.cost = float(np.float32(ep.cost) - reward)

    def _measure_tick(self) -> None:
        st = self.state
        ep = self.episode
        q = st["q"]
        qd = st["qd"]
        filtered = st["filtered_qd"]
        bottle_pose = st["bottle_pose"]
        cap_pose = st["cap_pose"]
        bottle_vel = st["bottle_vel"]
        cap_vel = st["cap_vel"]
        thread = st["thread"]
        forces = st["forces"]
        diagnostics = st["diagnostics"]
        pad = st["step_pad_vectors"]
        inv, rel, up, _mid = gripper_pose(st["fk"], bottle_pose)
        drift = bottle_pose[:3] - ep.origin
        xy2 = float(drift[0] * drift[0] + drift[1] * drift[1])
        depth = float(diagnostics[0])
        peak = float(diagnostics[1])
        ep.depth = max(ep.depth, depth)
        ep.peak_force = max(ep.peak_force, peak)
        finite = (
            np.isfinite(q).all() and np.isfinite(qd).all() and np.isfinite(filtered).all()
            and np.isfinite(bottle_pose).all() and np.isfinite(cap_pose).all()
            and np.isfinite(bottle_vel).all() and np.isfinite(cap_vel).all()
            and np.isfinite(thread).all() and np.isfinite(diagnostics).all()
            and np.isfinite(forces).all() and np.isfinite(pad).all()
        )
        drift_sq = float(drift[0] * drift[0] + drift[1] * drift[1] + drift[2] * drift[2])
        ep.unsafe = bool(
            ep.unsafe
            or not finite
            or float(thread[2]) != 0.0
            or depth > 0.0015
            or peak > 20.0
            or float(up[2]) <= 0.8660254
            or drift_sq > 0.05 * 0.05
        )
        a = _rot(inv, pad[6:9])
        c = _rot(inv, pad[9:12])
        fa = float(np.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]))
        fc = float(np.sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]))
        lo = min(fa, fc)
        hi = max(fa, fc)
        dot_ac = float(a[0] * c[0] + a[1] * c[1] + a[2] * c[2])
        both = bool(lo >= 0.5 and dot_ac <= -0.8 * fa * fc)
        ep.bilateral = bool(ep.bilateral or both)
        clean = bool(
            forces[5] <= 0.05 and forces[7] <= 0.05
            and all(forces[k] <= 0.05 for k in range(4))
        )
        pinch = bool(
            both and hi <= 10.0 and lo >= 0.4 * hi
            and abs(float(a[1])) >= 0.8 * fa and abs(float(c[1])) >= 0.8 * fc
            and clean
            and 0.025 <= float(q[16]) <= 0.031 and float(q[16]) == float(q[17])
            and -0.005 <= float(rel[0]) <= 0.030 and abs(float(rel[1])) <= 0.004
            and -0.023 <= float(rel[2]) <= 0.008
        )
        stable = bool(
            float(up[2]) >= 0.9961947 and xy2 <= 0.015 * 0.015
            and abs(float(drift[2])) <= 0.005
            and float(bottle_vel[0] * bottle_vel[0] + bottle_vel[1] * bottle_vel[1]
                      + bottle_vel[2] * bottle_vel[2]) <= 0.03 * 0.03
            and float(bottle_vel[3] * bottle_vel[3] + bottle_vel[4] * bottle_vel[4]
                      + bottle_vel[5] * bottle_vel[5]) <= 0.25
        )
        ep.hold = ep.hold + 1 if (not ep.unsafe and pinch and stable) else 0
        ep.longest = max(ep.longest, ep.hold)

    def _read_tick_state(self) -> None:
        raw = self.sim.get_state(list(TICK_READ_FIELDS))
        for key in TICK_READ_FIELDS:
            value = raw[key][0]
            self.state[key] = value.reshape(18, 7).astype(np.float32) if key == "fk" else value.astype(np.float32)

    def step_decision(self) -> dict[str, Any]:
        """Run one 100 Hz decision: observe, act, control, 5 x 2 ms ticks, finish."""
        self._check_open()
        assert self.policy is not None
        obs = self.observe()
        action = self.policy.act(obs)
        self._apply_control(action)
        self.sim.set_state(target=self.target16)
        for _ in range(TICKS_PER_DECISION):
            self.sim.step(steps=1)
            self._read_tick_state()
            self._measure_tick()
        ep = self.episode
        ep.age = min(HORIZON, ep.age + 1)
        ep.success = bool(not ep.unsafe and ep.longest >= DWELL_TICKS)
        ep.timeout = bool(ep.age >= HORIZON and not ep.success and not ep.unsafe)
        self.step_count += 1
        self.total_decisions += 1
        self.state_version += 1
        done = bool(ep.success or ep.timeout or ep.unsafe)
        return {
            "done": done,
            "success": ep.success,
            "unsafe": ep.unsafe,
            "timeout": ep.timeout,
            "hold_ticks": ep.hold,
            "longest_ticks": ep.longest,
            "age": ep.age,
        }

    # -- status / metadata --------------------------------------------------

    def frame_state(self) -> dict[str, Any]:
        st = self.state
        q16 = st["q"][ACTUATORS]
        return {
            "q16": [float(v) for v in q16],
            "bottle_pose": [float(v) for v in st["bottle_pose"]],
            "cap_pose": [float(v) for v in st["cap_pose"]],
            "table_z": float(TABLE_Z),
        }

    def status(self) -> dict[str, Any]:
        self._check_open()
        st = self.state
        ep = self.episode
        bottle = st["bottle_pose"]
        q = st["q"]
        fk = st["fk"]
        mid = (fk[16, :3] + fk[17, :3]) * np.float32(0.5)
        tilt_cos = 1.0 - 2.0 * (float(bottle[3]) ** 2 + float(bottle[4]) ** 2)
        tilt_cos = _clamp(tilt_cos, -1.0, 1.0)
        tilt_deg = math.degrees(math.acos(tilt_cos))
        pad = st["step_pad_vectors"]
        pad_mag = [
            math.sqrt(float(pad[3 * g] ** 2 + pad[3 * g + 1] ** 2 + pad[3 * g + 2] ** 2))
            for g in range(4)
        ]
        bx, by = float(bottle[0]), float(bottle[1])
        in_patch = bool(
            INIT_PATCH["x_min"] <= bx <= INIT_PATCH["x_max"]
            and INIT_PATCH["y_min"] <= by <= INIT_PATCH["y_max"]
        )
        hold_ms = float(ep.hold * 2.0)
        longest_ms = float(ep.longest * 2.0)
        if ep.unsafe:
            label = "Unsafe"
        elif ep.hold >= DWELL_TICKS:
            label = "Grasped"
        elif ep.hold > 0:
            label = "Pinching"
        else:
            label = "Approaching"
        return {
            "status": label,
            "step": int(self.step_count),
            "age": int(ep.age),
            "total_decisions": int(self.total_decisions),
            "time_ms": float(self.step_count * DECISION_MS),
            "hold_ticks": int(ep.hold),
            "hold_ms": hold_ms,
            "hold_progress": float(min(1.0, ep.hold / float(DWELL_TICKS))),
            "longest_hold_ticks": int(ep.longest),
            "longest_hold_ms": longest_ms,
            "bilateral": bool(ep.bilateral),
            "unsafe": bool(ep.unsafe),
            "success": bool(ep.success),
            "timeout": bool(ep.timeout),
            "bottle": {
                "x": bx,
                "y": by,
                "z": float(bottle[2]),
                "x_mm": bx * 1000.0,
                "y_mm": by * 1000.0,
                "z_mm": float(bottle[2] * 1000.0),
                "tilt_deg": float(tilt_deg),
                "in_patch": in_patch,
                "ood": not in_patch,
                "pose": [float(v) for v in bottle],
            },
            "placed": {
                "x": float(self.placed_xy[0]),
                "y": float(self.placed_xy[1]),
                "x_mm": float(self.placed_xy[0] * 1000.0),
                "y_mm": float(self.placed_xy[1] * 1000.0),
            },
            "grip": {
                "x": float(mid[0]),
                "y": float(mid[1]),
                "z": float(mid[2]),
                "x_mm": float(mid[0] * 1000.0),
                "y_mm": float(mid[1] * 1000.0),
            },
            "forces": [float(v) for v in st["forces"]],
            "pad_force_n": pad_mag,
            "f1_n": pad_mag[2],
            "f2_n": pad_mag[3],
            "penetration_mm": float(st["diagnostics"][0] * 1000.0),
            "peak_depth_mm": float(ep.depth * 1000.0),
            "peak_force_n": float(ep.peak_force),
            "current_peak_force_n": float(st["diagnostics"][1]),
            "current_depth_mm": float(st["diagnostics"][0] * 1000.0),
            "jaw_travel_mm": float(q[16] * 1000.0),
            "jaw_target_mm": float(self.target16[15] * 1000.0),
            "q16": [float(v) for v in q[ACTUATORS]],
            "target16": [float(v) for v in self.target16],
            "action": [float(v) for v in ep.prev],
            "reset_id": self.reset_id,
            "substage": int(self.substage),
            "substage_name": SUBSTAGES[self.substage],
            "auto_stop": bool(self.auto_stop),
            "reopen_on_move": bool(self.reopen_on_move),
            "checkpoint": {
                "kind": self.checkpoint_kind,
                "iteration": self.checkpoint_info.get("iteration"),
                "sha256_prefix": self.checkpoint_info.get("sha256_prefix"),
                "mtime_ms": self.checkpoint_info.get("mtime_ms"),
            },
            "state_version": int(self.state_version),
        }

    def meta(self) -> dict[str, Any]:
        self._check_open()
        checkpoints = {}
        for kind in ("best", "latest"):
            info = self.checkpoint_catalog.info(kind, refresh=True)
            checkpoints[kind] = to_jsonable(info)
        return to_jsonable(
            {
                "title": "GL45 Live Grasp Policy",
                "run_dir": str(self.run_dir),
                "config": self.config,
                "checkpoints": checkpoints,
                "latest_metrics": read_latest_metrics(self.run_dir),
                "views": list(VIEWS),
                "default_view": "closeup",
                "default_checkpoint": self.checkpoint_kind,
                "speeds": list(SPEEDS),
                "default_speed": 1.0,
                "table": dict(TABLE_BOUNDS),
                "init_patch": dict(INIT_PATCH),
                "nominal_bottle_xy": list(NOMINAL_BOTTLE_XY),
                "table_z": TABLE_Z,
                "bottle_half_height": HB,
                "seat_offset": SEAT_OFFSET,
                "horizon_steps": HORIZON,
                "dwell_ticks": DWELL_TICKS,
                "decision_ms": DECISION_MS,
                "ticks_per_decision": TICKS_PER_DECISION,
                "dt": DT,
                "reset": self.reset_catalog.counts(),
                "sim_lib": self.sim_lib_path,
            }
        )

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        sim = getattr(self, "sim", None)
        if sim is not None:
            self.sim = None
            sim.close()


# ---------------------------------------------------------------------------
# Live EGL renderer (adds the 5-camera mosaic view)
# ---------------------------------------------------------------------------


class LiveFrameRenderer(FrameRenderer):
    """FrameRenderer that also composes overview + four policy cameras."""

    def render(self, frame: dict[str, Any], view: str) -> bytes:
        if view == "all":
            return self._render_all(frame)
        if view not in ("closeup", "overview", "right_wrist"):
            raise ValueError(f"unknown view {view!r}; expected one of {', '.join(VIEWS)}")
        return super().render(frame, view)

    def _render_all(self, frame: dict[str, Any]) -> bytes:
        self._ensure()
        np = self._np
        q16 = np.asarray(frame["q16"], dtype=np.float64)
        bottle = np.asarray(frame["bottle_pose"], dtype=np.float64)
        cap = np.asarray(frame["cap_pose"], dtype=np.float64)
        for name, array in (("q16", q16), ("bottle_pose", bottle), ("cap_pose", cap)):
            required = 16 if name == "q16" else 7
            if array.ndim != 1 or array.size != required or not np.isfinite(array).all():
                raise ValueError(f"frame {name} contains non-finite or malformed state")
        from ..renderer import OVERVIEW, policy_mosaic

        poses = dict(self.fk(q16))
        static = np.eye(4)
        static[2, 3] = float(frame.get("table_z", self.bundle.table_top_z_m)) - self.bundle.table_top_z_m
        poses["static"] = static
        poses["bottle"] = self._mesh_pose(bottle, glass=True)
        poses["cap"] = self._mesh_pose(cap)
        images = self.rig.render_rgb(poses)
        rgb = np.hstack([images[OVERVIEW], policy_mosaic(images)])
        ok, encoded = self._cv2.imencode(
            ".jpg",
            self._cv2.cvtColor(rgb, self._cv2.COLOR_RGB2BGR),
            [int(self._cv2.IMWRITE_JPEG_QUALITY), 88],
        )
        if not ok:
            raise RuntimeError("JPEG encode failed")
        return encoded.tobytes()


# ---------------------------------------------------------------------------
# FPS meter and viewer session
# ---------------------------------------------------------------------------


class _RateMeter:
    def __init__(self, window_s: float = 1.0):
        self.window_s = float(window_s)
        self.stamps: deque[float] = deque()

    def add(self, count: int, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        for _ in range(max(0, int(count))):
            self.stamps.append(now)
        self._trim(now)

    def _trim(self, now: float) -> None:
        cutoff = now - self.window_s
        while self.stamps and self.stamps[0] < cutoff:
            self.stamps.popleft()

    def rate(self, now: float | None = None) -> float:
        now = time.monotonic() if now is None else now
        self._trim(now)
        return float(len(self.stamps)) / self.window_s


class LiveGraspViewerSession:
    """Playback clock, frame cache and renderer around one LiveGraspEngine."""

    def __init__(
        self,
        run_dir: str | Path,
        *,
        bank_npz: str | Path | None = None,
        sim_lib: str | Path | None = None,
        checkpoint: str = "best",
        renderer: Any | None = None,
        engine: Any | None = None,
        speed: float = 1.0,
        auto_stop: bool = False,
        reopen_on_move: bool = True,
        playing: bool = True,
        frame_cache_size: int = 6,
        **engine_kwargs: Any,
    ):
        self.engine = (
            engine
            if engine is not None
            else LiveGraspEngine(
                run_dir,
                bank_npz=bank_npz,
                sim_lib=sim_lib,
                checkpoint=checkpoint,
                auto_stop=auto_stop,
                reopen_on_move=reopen_on_move,
                **engine_kwargs,
            )
        )
        self.renderer = renderer if renderer is not None else LiveFrameRenderer()
        self.playing = bool(playing)
        self.speed = parse_speed(speed)
        self.frame_cache_size = int(frame_cache_size)
        self.frame_cache: OrderedDict[tuple[int, str], bytes] = OrderedDict()
        self._last_advance = time.monotonic()
        self._debt = 0.0
        self._decision_meter = _RateMeter(1.0)
        self._render_meter = _RateMeter(1.0)
        self._last_render_stamp = time.monotonic()
        self.closed = False

    def _check_open(self) -> None:
        if self.closed:
            raise RuntimeError("live viewer session is closed")

    # -- playback -----------------------------------------------------------

    def _reset_clock(self) -> None:
        self._last_advance = time.monotonic()
        self._debt = 0.0

    def advance(self, now: float | None = None) -> int:
        self._check_open()
        now = time.monotonic() if now is None else now
        if not self.playing:
            self._last_advance = now
            return 0
        dt = max(0.0, min(0.25, now - self._last_advance))
        self._last_advance = now
        self._debt = min(0.15, self._debt + dt * self.speed)
        ran = 0
        while self._debt + 1e-9 >= DECISION_MS / 1000.0 and ran < 30:
            result = self.engine.step_decision()
            self._debt -= DECISION_MS / 1000.0
            ran += 1
            self._decision_meter.add(1, now)
            if getattr(self.engine, "auto_stop", False) and result.get("done"):
                self.playing = False
                break
        return ran

    def play(self, playing: Any) -> dict[str, Any]:
        self._check_open()
        self.playing = parse_bool(playing, "playing")
        self._reset_clock()
        return self.status()

    def step(self, ms: Any = 10, *, pause: bool = True) -> dict[str, Any]:
        self._check_open()
        ms_value = _require_finite(ms, "ms")
        if ms_value < 10 or ms_value > 2000 or abs(ms_value % 10.0) > 1e-6:
            raise ValueError("ms must be a multiple of 10 between 10 and 2000")
        if pause:
            self.playing = False
        count = int(round(ms_value / 10.0))
        for _ in range(count):
            result = self.engine.step_decision()
            if getattr(self.engine, "auto_stop", False) and result.get("done"):
                self.playing = False
                break
        self._reset_clock()
        return self.status()

    def settings(self, body: dict[str, Any]) -> dict[str, Any]:
        self._check_open()
        if "speed" in body:
            self.speed = parse_speed(body["speed"])
            self._reset_clock()
        if "auto_stop" in body:
            self.engine.auto_stop = parse_bool(body["auto_stop"], "auto_stop")
        if "reopen_on_move" in body:
            self.engine.reopen_on_move = parse_bool(body["reopen_on_move"], "reopen_on_move")
        return self.status()

    # -- live state actions -------------------------------------------------

    def move_bottle(self, body: dict[str, Any]) -> dict[str, Any]:
        self._check_open()
        if not isinstance(body, dict):
            raise ValueError("request body must be a JSON object")
        if "x" in body or "y" in body:
            if "x" not in body or "y" not in body:
                raise ValueError("both x and y (metres) are required")
            x, y = body["x"], body["y"]
        elif "x_mm" in body or "y_mm" in body:
            if "x_mm" not in body or "y_mm" not in body:
                raise ValueError("both x_mm and y_mm are required")
            x = _require_finite(body["x_mm"], "x_mm") / 1000.0
            y = _require_finite(body["y_mm"], "y_mm") / 1000.0
        else:
            raise ValueError("x and y (metres) are required")
        self.engine.move_bottle(x, y)
        return self.status()

    def reset(self, body: dict[str, Any]) -> dict[str, Any]:
        self._check_open()
        if not isinstance(body, dict):
            raise ValueError("request body must be a JSON object")
        substage = body.get("substage")
        reset_id = body.get("reset_id")
        if reset_id is not None and reset_id != "":
            reset_id = _require_int(reset_id, "reset_id", 0, 10_000_000)
        else:
            reset_id = None
        self.engine.reset_random(substage, reset_id=reset_id)
        self._reset_clock()
        return self.status()

    def switch_checkpoint(self, body: dict[str, Any]) -> dict[str, Any]:
        self._check_open()
        if not isinstance(body, dict):
            raise ValueError("request body must be a JSON object")
        kind = parse_checkpoint_kind(body.get("kind", "best"))
        info = self.engine.switch_checkpoint(kind)
        return {"checkpoint": to_jsonable(info), "status": self.status()}

    def open_jaw(self, body: dict[str, Any] | None = None) -> dict[str, Any]:
        self._check_open()
        self.engine.open_jaw()
        return self.status()

    # -- rendering / status -------------------------------------------------

    def frame(self, view: str = "closeup") -> bytes:
        self._check_open()
        if view not in VIEWS:
            raise ValueError(f"unknown view {view!r}; expected one of {', '.join(VIEWS)}")
        self.advance()
        key = (int(self.engine.state_version), view)
        if key in self.frame_cache:
            self.frame_cache.move_to_end(key)
            data = self.frame_cache[key]
        else:
            data = self.renderer.render(self.engine.frame_state(), view)
            if not isinstance(data, (bytes, bytearray)):
                raise RuntimeError("renderer did not return encoded image bytes")
            data = bytes(data)
            self.frame_cache[key] = data
            self.frame_cache.move_to_end(key)
            while len(self.frame_cache) > self.frame_cache_size:
                self.frame_cache.popitem(last=False)
        now = time.monotonic()
        self._render_meter.add(1, now)
        self._last_render_stamp = now
        return data

    def status(self) -> dict[str, Any]:
        self._check_open()
        now = time.monotonic()
        base = self.engine.status()
        status_label = base["status"]
        if not self.playing and status_label not in ("Unsafe",):
            status_label = "Paused"
        out = dict(base)
        out.update(
            {
                "ok": True,
                "status": status_label,
                "playing": bool(self.playing),
                "speed": float(self.speed),
                "auto_stop": bool(getattr(self.engine, "auto_stop", False)),
                "reopen_on_move": bool(getattr(self.engine, "reopen_on_move", False)),
                "sim_hz": self._decision_meter.rate(now) * TICKS_PER_DECISION,
                "render_fps": self._render_meter.rate(now),
            }
        )
        return to_jsonable(out)

    def meta(self) -> dict[str, Any]:
        self._check_open()
        meta = self.engine.meta()
        meta["default_speed"] = self.speed
        meta["playing"] = self.playing
        meta["views"] = list(VIEWS)
        return to_jsonable(meta)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            if self.renderer is not None:
                self.renderer.close()
        finally:
            self.frame_cache.clear()
            if self.engine is not None:
                self.engine.close()


# ---------------------------------------------------------------------------
# HTTP server
# ---------------------------------------------------------------------------


def load_html() -> bytes:
    return _HTML_PATH.read_bytes()


class LiveGraspViewerHandler(BaseHTTPRequestHandler):
    timeout = 60

    def log_message(self, *args):  # noqa: D401 - quiet loopback traffic
        pass

    def log_request(self, *args):
        pass

    def _send(self, content_type: str, payload: bytes | str, code: int = 200,
              *, cache_control: str = "no-store") -> None:
        data = payload.encode("utf-8") if isinstance(payload, str) else payload
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", cache_control)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, payload: Any, code: int = 200) -> None:
        self._send("application/json; charset=utf-8", dumps_strict(payload).encode("utf-8"), code)

    def _error(self, message: Any, code: int = 400) -> None:
        self._json({"error": str(message)}, code)

    @staticmethod
    def _query(parsed: Any, key: str, default: str | None = None) -> str | None:
        values = parse_qs(parsed.query).get(key)
        return values[0] if values else default

    def _read_json(self) -> dict[str, Any]:
        if self.headers.get_content_type() != "application/json":
            raise _HTTPError("Content-Type must be application/json", 415)
        length_text = self.headers.get("Content-Length", "0")
        try:
            length = int(length_text)
        except ValueError:
            raise ValueError("invalid Content-Length") from None
        if length == 0:
            return {}
        if not 0 < length <= 65536:
            raise _HTTPError("request body size out of range", 413)
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid JSON body: {exc}") from None
        if not isinstance(body, dict):
            raise ValueError("request body must be a JSON object")
        return body

    def do_GET(self) -> None:
        parsed = urlsplit(self.path)
        path = parsed.path
        session: LiveGraspViewerSession = self.server.session
        try:
            if path in ("/", "/index.html"):
                self._send("text/html; charset=utf-8", self.server.html_bytes)
            elif path == "/api/meta":
                self._json(session.meta())
            elif path == "/api/status":
                self._json(session.status())
            elif path == "/api/health":
                self._json({"ok": True})
            elif path == "/api/frame":
                view = self._query(parsed, "view", "closeup") or "closeup"
                data = session.frame(view)
                self._send("image/jpeg", data)
            else:
                self.send_error(404)
        except _HTTPError as exc:
            self._error(exc.message, exc.code)
        except (ValueError, KeyError, IndexError) as exc:
            self._error(exc, 400)
        except Exception as exc:  # pragma: no cover - defensive server boundary
            self._error(f"{type(exc).__name__}: {exc}", 500)

    def do_POST(self) -> None:
        parsed = urlsplit(self.path)
        path = parsed.path
        session: LiveGraspViewerSession = self.server.session
        try:
            if path not in (
                "/api/step", "/api/bottle", "/api/reset", "/api/checkpoint",
                "/api/play", "/api/settings", "/api/jaw",
            ):
                self.send_error(404)
                return
            body = self._read_json()
            if path == "/api/step":
                self._json(session.step(body.get("ms", 10), pause=bool(body.get("pause", True))))
            elif path == "/api/bottle":
                self._json(session.move_bottle(body))
            elif path == "/api/reset":
                self._json(session.reset(body))
            elif path == "/api/checkpoint":
                self._json(session.switch_checkpoint(body))
            elif path == "/api/play":
                if "playing" not in body:
                    raise ValueError("playing is required")
                self._json(session.play(body["playing"]))
            elif path == "/api/settings":
                self._json(session.settings(body))
            elif path == "/api/jaw":
                self._json(session.open_jaw(body))
        except _HTTPError as exc:
            self._error(exc.message, exc.code)
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            self._error(exc, 400)
        except Exception as exc:  # pragma: no cover - defensive server boundary
            self._error(f"{type(exc).__name__}: {exc}", 500)


class _HTTPError(Exception):
    def __init__(self, message: str, code: int):
        super().__init__(message)
        self.message = message
        self.code = code


class LiveGraspViewerServer(HTTPServer):
    """Single-threaded loopback server owning one live viewer session."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler] = LiveGraspViewerHandler,
        *,
        session: LiveGraspViewerSession,
        html_bytes: bytes | None = None,
    ):
        self.session = session
        self.html_bytes = load_html() if html_bytes is None else html_bytes
        super().__init__(server_address, handler_cls)

    def server_close(self) -> None:
        try:
            super().server_close()
        finally:
            if self.session is not None:
                session = self.session
                self.session = None
                session.close()


def create_app(
    run_dir: str | Path,
    *,
    bank_npz: str | Path | None = None,
    sim_lib: str | Path | None = None,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    session: LiveGraspViewerSession | None = None,
    **session_kwargs: Any,
) -> LiveGraspViewerServer:
    """Create the live session (CUDA/EGL) and bound loopback server on this thread."""
    if session is None:
        session = LiveGraspViewerSession(run_dir, bank_npz=bank_npz, sim_lib=sim_lib, **session_kwargs)
    try:
        return LiveGraspViewerServer((host, port), LiveGraspViewerHandler, session=session)
    except Exception:
        session.close()
        raise


def _raise_keyboard_interrupt(signum, frame):  # pragma: no cover - signal path
    raise KeyboardInterrupt


def serve(
    run_dir: str | Path,
    *,
    bank_npz: str | Path | None = None,
    sim_lib: str | Path | None = None,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    **session_kwargs: Any,
) -> None:
    server = create_app(
        run_dir, bank_npz=bank_npz, sim_lib=sim_lib, host=host, port=port, **session_kwargs
    )
    old_handler = None
    try:
        old_handler = signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)
    except (ValueError, OSError):
        old_handler = None
    print(f"GL45 Live Grasp Viewer running at http://{host}:{server.server_port}", flush=True)
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if old_handler is not None:
            try:
                signal.signal(signal.SIGTERM, old_handler)
            except (ValueError, OSError):
                pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Loopback live viewer for the GL45 grasp PPO policy on FastSim Stage 2 MIT.",
    )
    parser.add_argument("--run-dir", type=Path, required=True, help="Training run directory.")
    parser.add_argument(
        "--bank-npz",
        type=Path,
        default=DEFAULT_BANK_NPZ,
        help=f"Reset-bank .npz used when val.bin is absent (default {DEFAULT_BANK_NPZ}).",
    )
    parser.add_argument(
        "--sim-lib",
        type=Path,
        default=None,
        help="Optional explicit path to libopenarm_fast_sim.so.",
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Bind host (default {DEFAULT_HOST}).")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Port (default {DEFAULT_PORT}).")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    try:
        serve(
            args.run_dir,
            bank_npz=args.bank_npz,
            sim_lib=args.sim_lib,
            host=args.host,
            port=args.port,
        )
    except KeyboardInterrupt:
        pass
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
