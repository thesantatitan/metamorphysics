"""Loopback web viewer for inspecting and comparing OpenArm reset banks.

The module is split into two layers:

* :class:`ComparisonCatalog` loads one or more ``ResetBank`` artifacts, computes
  SHA-256/seed/summary metadata, and serves strict-JSON index/state/nearest-match
  payloads. It has no GPU or EGL dependency and is safe to unit-test anywhere.
* :class:`ResetBankViewerSession` owns the single ``WorkcellRenderer`` (EGL) and
  ``FastSim`` (CUDA) instance, renders states and optional ``+100ms`` Stage 2 MIT
  rollouts, and keeps bounded LRU caches. All GL/CUDA calls run on the single
  ``HTTPServer`` thread that constructs the session.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import signal
from collections import OrderedDict
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import parse_qs, urlsplit

import numpy as np

from ..reset_bank import (
    DEFAULT_KD,
    DEFAULT_KP,
    FAMILIES,
    FINGER_HI,
    FINGER_LO,
    HI_L,
    HI_R,
    INIT_SUBSTAGES,
    LO_L,
    LO_R,
    RELEASE_LIFT_M,
    RELEASE_RAD,
    TABLE_Z,
    UNSCREW_SUBSTAGES,
    ResetBank,
    bottle_tilt_deg,
)

DEFAULT_BANK_PATH = "configs/reset_bank_init_4096.npz"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8787
DEFAULT_RENDER_CACHE_SIZE = 32
DEFAULT_ENCODE_CACHE_SIZE = 128
DEFAULT_ROLLOUT_CACHE_SIZE = 4
DEFAULT_ROLLOUT_TICKS = 50
DEFAULT_ROLLOUT_STRIDE = 5

CAMERA_NAMES: tuple[str, ...] = (
    "all",
    "overview",
    "waist_cam",
    "chest_cam",
    "left_wrist_cam",
    "right_wrist_cam",
)

_HTML_PATH = Path(__file__).with_name("static") / "reset_bank_viewer.html"
_MISSING = object()


# ---------------------------------------------------------------------------
# Bank specification parsing & CLI
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BankSpec:
    """One ``--bank`` argument: a display label and the bank artifact path."""

    label: str
    path: Path


def parse_bank_spec(raw: str) -> BankSpec:
    """Parse ``[LABEL=]PATH`` into a :class:`BankSpec`.

    A bare path derives its label from the file stem.
    """
    text = str(raw).strip()
    if not text:
        raise ValueError("empty --bank specification; expected [LABEL=]PATH")
    if "=" in text:
        label, _, path_text = text.partition("=")
        label = label.strip()
        path_text = path_text.strip()
        if not label or not path_text:
            raise ValueError(f"invalid --bank {raw!r}; expected [LABEL=]PATH")
        return BankSpec(label=label, path=Path(path_text))
    return BankSpec(label=Path(text).stem, path=Path(text))


def parse_bank_args(values: Iterable[str] | None) -> list[BankSpec]:
    """Parse repeatable ``--bank`` values, defaulting to the repo 4,096 init bank."""
    raw = list(values) if values else [DEFAULT_BANK_PATH]
    specs = [parse_bank_spec(v) for v in raw]
    seen: dict[str, int] = {}
    unique: list[BankSpec] = []
    for spec in specs:
        count = seen.get(spec.label, 0) + 1
        seen[spec.label] = count
        label = spec.label if count == 1 else f"{spec.label} ({count})"
        unique.append(BankSpec(label=label, path=spec.path))
    return unique


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Loopback side-by-side viewer for comparing OpenArm reset banks.",
    )
    parser.add_argument(
        "--bank",
        action="append",
        default=None,
        metavar="[LABEL=]PATH",
        help=(
            "Reset bank to load; repeat for side-by-side comparison "
            f"(e.g. --bank GPT=configs/a.npz --bank DeepSeek=/path/b.npz). "
            f"Defaults to {DEFAULT_BANK_PATH}."
        ),
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Bind host (default {DEFAULT_HOST}).")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Bind port (default {DEFAULT_PORT}).")
    parser.add_argument(
        "--sim-lib",
        type=Path,
        default=None,
        help="Optional explicit path to libopenarm_fast_sim.so.",
    )
    return parser


# ---------------------------------------------------------------------------
# Strict JSON helpers (NaN/Inf -> null)
# ---------------------------------------------------------------------------


def to_jsonable(value: Any) -> Any:
    """Recursively convert numpy/Python values into strict-JSON-safe objects.

    Non-finite floats (NaN, +/-Inf) become ``None`` so ``json.dumps(..., allow_nan=False)``
    can never emit invalid JSON tokens.
    """
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        f = float(value)
        return f if math.isfinite(f) else None
    if isinstance(value, Path):
        return str(value)
    return value


def dumps_strict(value: Any) -> str:
    """Serialize to JSON, rejecting NaN/Infinity tokens by construction."""
    return json.dumps(to_jsonable(value), allow_nan=False, separators=(",", ":"), sort_keys=False)


def _num(value: Any, decimals: int | None = None) -> float | None:
    f = float(value)
    if not math.isfinite(f):
        return None
    return round(f, decimals) if decimals is not None else f


def _range_stats(values_mm: np.ndarray, decimals: int = 2) -> dict[str, float | None]:
    if values_mm.size == 0:
        return {"min": None, "max": None}
    return {
        "min": _num(np.min(values_mm), decimals),
        "max": _num(np.max(values_mm), decimals),
    }


def _jaw_stats(values_mm: np.ndarray, decimals: int = 2) -> dict[str, float | None]:
    if values_mm.size == 0:
        return {"min": None, "median": None, "max": None}
    return {
        "min": _num(np.min(values_mm), decimals),
        "median": _num(np.median(values_mm), decimals),
        "max": _num(np.max(values_mm), decimals),
    }


def _fraction(values: np.ndarray) -> float | None:
    if values.size == 0:
        return None
    return _num(np.mean(values.astype(np.float64)), 4)


def _substage_name(family: str, substage_id: int) -> str:
    if family == "init":
        if 0 <= substage_id < len(INIT_SUBSTAGES):
            return INIT_SUBSTAGES[substage_id]
    elif family == "unscrew-progress":
        if 0 <= substage_id < len(UNSCREW_SUBSTAGES):
            return UNSCREW_SUBSTAGES[substage_id]
    elif family == "grasped":
        return "transport"
    return f"substage_{substage_id}"


# ---------------------------------------------------------------------------
# Bank record & comparison catalog (pure numpy/JSON, no GPU/EGL)
# ---------------------------------------------------------------------------


class BankRecord:
    """Loaded reset bank plus precomputed strict-JSON payloads."""

    def __init__(self, bank_id: str, spec: BankSpec, path: Path, sha256: str, bank: ResetBank):
        self.bank_id = bank_id
        self.label = spec.label
        self.path = path
        self.sha256 = sha256
        self.bank = bank
        self.seed = self._extract_seed(bank)
        self.index_payload: bytes = self._build_index().encode("utf-8")
        self.summary_payload: dict[str, Any] = self._build_summary()

    @staticmethod
    def _extract_seed(bank: ResetBank) -> Any:
        meta = bank.metadata if isinstance(bank.metadata, dict) else {}
        cfg = meta.get("config")
        if isinstance(cfg, dict) and cfg.get("seed") is not None:
            return cfg["seed"]
        return meta.get("seed")

    def _build_index(self) -> str:
        b = self.bank
        tilts = bottle_tilt_deg(b.bottle_orientation)
        q16 = b.arm_joint_and_gripper_positions

        def optional(arr: np.ndarray) -> list[float | None]:
            return [None if not math.isfinite(float(v)) else round(float(v), 5) for v in arr]

        payload = {
            "bank": self.bank_id,
            "label": self.label,
            "count": len(b),
            "family_id": b.family_id.tolist(),
            "substage_id": b.substage_id.tolist(),
            "bx": np.round(b.bottle_position[:, 0], 5).tolist(),
            "by": np.round(b.bottle_position[:, 1], 5).tolist(),
            "bz": np.round(b.bottle_position[:, 2], 5).tolist(),
            "tilt": np.round(tilts, 2).tolist(),
            "progress": np.round(b.cap_unscrew_progress, 4).tolist(),
            "s_right": optional(b.traj_s_right),
            "s_left": optional(b.traj_s_left),
            "pen_mm": np.round(b.verify_penetration_m * 1000.0, 4).tolist(),
            "force_n": np.round(b.verify_peak_force_n, 2).tolist(),
            "rjaw_mm": np.round(q16[:, 15] * 1000.0, 2).tolist(),
            "ljaw_mm": np.round(q16[:, 7] * 1000.0, 2).tolist(),
        }
        return dumps_strict(payload)

    def _build_summary(self) -> dict[str, Any]:
        b = self.bank
        n = len(b)
        families = {name: int((b.family_id == fid).sum()) for fid, name in enumerate(FAMILIES)}
        breakdown: list[dict[str, Any]] = []
        for sid, name in enumerate(INIT_SUBSTAGES):
            breakdown.append(
                {
                    "family": "init",
                    "substage": name,
                    "substage_id": sid,
                    "count": int(((b.family_id == 0) & (b.substage_id == sid)).sum()),
                }
            )
        breakdown.append(
            {
                "family": "grasped",
                "substage": "transport",
                "substage_id": 0,
                "count": int((b.family_id == 1).sum()),
            }
        )
        for sid, name in enumerate(UNSCREW_SUBSTAGES):
            breakdown.append(
                {
                    "family": "unscrew-progress",
                    "substage": name,
                    "substage_id": sid,
                    "count": int(((b.family_id == 2) & (b.substage_id == sid)).sum()),
                }
            )

        per_family: dict[str, Any] = {}
        for fid, name in enumerate(FAMILIES):
            mask = b.family_id == fid
            count = int(mask.sum())
            if count == 0:
                per_family[name] = {"count": 0}
                continue
            bp = b.bottle_position[mask].astype(np.float64) * 1000.0
            q16 = b.arm_joint_and_gripper_positions[mask]
            per_family[name] = {
                "count": count,
                "bottle_x_mm": _range_stats(bp[:, 0]),
                "bottle_y_mm": _range_stats(bp[:, 1]),
                "bottle_z_mm": _range_stats(bp[:, 2]),
                "right_jaw_mm": _jaw_stats(q16[:, 15].astype(np.float64) * 1000.0),
                "left_jaw_mm": _jaw_stats(q16[:, 7].astype(np.float64) * 1000.0),
                "right_holding_fraction": _fraction(b.right_holding[mask]),
                "left_holding_fraction": _fraction(b.left_holding[mask]),
                "verify_max_penetration_mm": _num(b.verify_penetration_m[mask].max() * 1000.0, 4),
                "verify_max_peak_force_n": _num(b.verify_peak_force_n[mask].max(), 3),
                "verify_max_tilt_deg": _num(b.verify_tilt_deg[mask].max(), 3),
            }

        summary: dict[str, Any] = {
            "id": self.bank_id,
            "label": self.label,
            "path": str(self.path),
            "sha256": self.sha256,
            "sha256_prefix": self.sha256[:12],
            "seed": self.seed,
            "rows": n,
            "families": families,
            "substage_breakdown": breakdown,
            "bottle_x_mm": _range_stats(b.bottle_position[:, 0].astype(np.float64) * 1000.0),
            "bottle_y_mm": _range_stats(b.bottle_position[:, 1].astype(np.float64) * 1000.0),
            "bottle_z_mm": _range_stats(b.bottle_position[:, 2].astype(np.float64) * 1000.0),
            "right_jaw_mm": _jaw_stats(b.arm_joint_and_gripper_positions[:, 15].astype(np.float64) * 1000.0),
            "left_jaw_mm": _jaw_stats(b.arm_joint_and_gripper_positions[:, 7].astype(np.float64) * 1000.0),
            "right_holding_fraction": _fraction(b.right_holding),
            "left_holding_fraction": _fraction(b.left_holding),
            "verify_right_loaded_fraction": _fraction(b.verify_right_loaded),
            "verify_left_loaded_fraction": _fraction(b.verify_left_loaded),
            "verify_max_penetration_mm": _num(b.verify_penetration_m.max() * 1000.0, 4) if n else None,
            "verify_max_peak_force_n": _num(b.verify_peak_force_n.max(), 3) if n else None,
            "verify_max_tilt_deg": _num(b.verify_tilt_deg.max(), 3) if n else None,
            "unscrew_progress": _range_stats(b.cap_unscrew_progress.astype(np.float64), 4),
            "per_family": per_family,
        }
        return to_jsonable(summary)

    def state_detail(self, idx: int) -> dict[str, Any]:
        b = self.bank
        n = len(b)
        idx = int(idx)
        if not 0 <= idx < n:
            raise IndexError(f"index {idx} out of range for bank {self.bank_id!r} (0..{n - 1})")
        fid = int(b.family_id[idx])
        sid = int(b.substage_id[idx])
        family = FAMILIES[fid] if 0 <= fid < len(FAMILIES) else f"family_{fid}"
        substage = _substage_name(family, sid)
        q16 = b.arm_joint_and_gripper_positions[idx]
        target = b.target[idx]
        pos = b.bottle_position[idx]
        prog = float(b.cap_unscrew_progress[idx])
        sr = float(b.traj_s_right[idx])
        sl = float(b.traj_s_left[idx])
        return to_jsonable(
            {
                "bank": self.bank_id,
                "label": self.label,
                "index": idx,
                "family_id": fid,
                "family": family,
                "substage_id": sid,
                "substage": substage,
                "bottle_position": pos.tolist(),
                "bottle_position_mm": (pos.astype(np.float64) * 1000.0).tolist(),
                "bottle_orientation": b.bottle_orientation[idx].tolist(),
                "bottle_tilt_deg": float(bottle_tilt_deg(b.bottle_orientation[idx])),
                "cap_unscrew_progress": prog,
                "cap_unscrew_turns": prog * (RELEASE_RAD / (2.0 * math.pi)),
                "axial_lift_mm": prog * RELEASE_LIFT_M * 1000.0,
                "arm_joint_and_gripper_positions": q16.tolist(),
                "left_jaw_mm": float(q16[7] * 1000.0),
                "right_jaw_mm": float(q16[15] * 1000.0),
                "left_jaw_target_mm": float(target[7] * 1000.0),
                "right_jaw_target_mm": float(target[15] * 1000.0),
                "traj_s_right": None if not math.isfinite(sr) else sr,
                "traj_s_left": None if not math.isfinite(sl) else sl,
                "left_holding": bool(b.left_holding[idx]),
                "right_holding": bool(b.right_holding[idx]),
                "verify_penetration_mm": float(b.verify_penetration_m[idx] * 1000.0),
                "verify_peak_force_n": float(b.verify_peak_force_n[idx]),
                "verify_tilt_deg": float(b.verify_tilt_deg[idx]),
                "verify_right_loaded": bool(b.verify_right_loaded[idx]),
                "verify_left_loaded": bool(b.verify_left_loaded[idx]),
                "lo_l": [*LO_L.tolist(), FINGER_LO],
                "hi_l": [*HI_L.tolist(), FINGER_HI],
                "lo_r": [*LO_R.tolist(), FINGER_LO],
                "hi_r": [*HI_R.tolist(), FINGER_HI],
            }
        )


class ComparisonCatalog:
    """Loads and exposes one or more reset banks without touching GPU/EGL."""

    def __init__(self, specs: Iterable[BankSpec]):
        spec_list = list(specs)
        if not spec_list:
            raise ValueError("at least one reset bank is required")
        self.records: list[BankRecord] = []
        self._by_id: dict[str, BankRecord] = {}
        self._by_label: dict[str, BankRecord] = {}
        for i, spec in enumerate(spec_list):
            path = spec.path.expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(f"reset bank not found: {path}")
            sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
            bank = ResetBank.load(path)
            record = BankRecord(str(i), spec, path, sha256, bank)
            self.records.append(record)
            self._by_id[record.bank_id] = record
            self._by_label[record.label] = record

    def resolve(self, ref: str | int) -> BankRecord:
        key = str(ref)
        if key in self._by_id:
            return self._by_id[key]
        if key in self._by_label:
            return self._by_label[key]
        raise KeyError(f"unknown bank {ref!r}; available ids: {', '.join(self._by_id)}")

    def meta(self) -> dict[str, Any]:
        compare = len(self.records) >= 2
        return {
            "title": "OpenArm Reset Bank Comparison Viewer",
            "banks": [r.summary_payload for r in self.records],
            "families": list(FAMILIES),
            "init_substages": list(INIT_SUBSTAGES),
            "unscrew_substages": list(UNSCREW_SUBSTAGES),
            "cameras": list(CAMERA_NAMES),
            "default_mode": "compare" if compare else "single",
            "default_left": self.records[0].bank_id,
            "default_right": self.records[1].bank_id if compare else None,
        }

    def index_payload(self, bank_ref: str | int) -> bytes:
        return self.resolve(bank_ref).index_payload

    def summary(self, bank_ref: str | int) -> dict[str, Any]:
        return self.resolve(bank_ref).summary_payload

    def state_detail(self, bank_ref: str | int, idx: int) -> dict[str, Any]:
        return self.resolve(bank_ref).state_detail(idx)

    def nearest_match(
        self,
        bank_a_ref: str | int,
        idx_a: int,
        bank_b_ref: str | int,
        *,
        family: str | None = None,
        substage: str | int | None = None,
    ) -> dict[str, Any]:
        """Find the entry in Bank B closest to Bank A's entry (bottle position).

        When the active filter leaves candidates in the same family/substage, only
        those are considered; otherwise the search falls back to the filtered pool.
        """
        a = self.resolve(bank_a_ref)
        b = self.resolve(bank_b_ref)
        idx_a = int(idx_a)
        if not 0 <= idx_a < len(a.bank):
            raise IndexError(f"index {idx_a} out of range for bank {a.bank_id!r} (0..{len(a.bank) - 1})")

        mask = np.ones(len(b.bank), dtype=bool)
        family_filter = None if family in (None, "", "all") else str(family)
        if family_filter is not None:
            if family_filter not in FAMILIES:
                raise ValueError(f"unknown family {family_filter!r}")
            mask &= b.bank.family_id == FAMILIES.index(family_filter)
        substage_filter: int | None = None
        if substage not in (None, "", "all"):
            try:
                substage_filter = int(substage)
            except (TypeError, ValueError):
                raise ValueError(f"invalid substage {substage!r}") from None
            mask &= b.bank.substage_id == substage_filter

        candidates = np.flatnonzero(mask)
        filter_desc = {
            "family": family_filter or "all",
            "substage": "all" if substage_filter is None else substage_filter,
        }
        if candidates.size == 0:
            return to_jsonable(
                {
                    "found": False,
                    "reason": "no entries in Bank B match the active filter",
                    "bank_a": a.bank_id,
                    "index_a": idx_a,
                    "bank_b": b.bank_id,
                    "filter": filter_desc,
                }
            )

        fid_a = int(a.bank.family_id[idx_a])
        sid_a = int(a.bank.substage_id[idx_a])
        same_sub = candidates[
            (b.bank.family_id[candidates] == fid_a) & (b.bank.substage_id[candidates] == sid_a)
        ]
        pool = same_sub if same_sub.size else candidates
        delta = b.bank.bottle_position[pool].astype(np.float64) - a.bank.bottle_position[idx_a].astype(
            np.float64
        )
        distances_mm = np.linalg.norm(delta, axis=1) * 1000.0
        best_pos = int(np.argmin(distances_mm))
        best = int(pool[best_pos])
        fid_b = int(b.bank.family_id[best])
        sid_b = int(b.bank.substage_id[best])
        family_b = FAMILIES[fid_b] if 0 <= fid_b < len(FAMILIES) else f"family_{fid_b}"
        return to_jsonable(
            {
                "found": True,
                "bank_a": a.bank_id,
                "index_a": idx_a,
                "bank_b": b.bank_id,
                "index_b": best,
                "distance_mm": float(distances_mm[best_pos]),
                "same_family": fid_b == fid_a,
                "same_substage": sid_b == sid_a,
                "family_b": family_b,
                "substage_b": _substage_name(family_b, sid_b),
                "bottle_position_a_mm": (a.bank.bottle_position[idx_a].astype(np.float64) * 1000.0).tolist(),
                "bottle_position_b_mm": (b.bank.bottle_position[best].astype(np.float64) * 1000.0).tolist(),
                "filter": filter_desc,
            }
        )


# ---------------------------------------------------------------------------
# EGL + FastSim rendering session (single-threaded owner)
# ---------------------------------------------------------------------------


class RolloutRun:
    """Cached FastSim +100ms rollout for one ``(bank, index)``."""

    __slots__ = ("bank_id", "index", "frames", "states")

    def __init__(
        self,
        bank_id: str,
        index: int,
        frames: list[dict[str, Any]],
        states: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    ):
        self.bank_id = bank_id
        self.index = index
        self.frames = frames
        self.states = states


class ResetBankViewerSession:
    """Owns the shared renderer and FastSim handle for all loaded banks.

    Construct and use this object only on the HTTP server thread.
    """

    def __init__(
        self,
        specs: Iterable[BankSpec] | None = None,
        *,
        lib_path: str | Path | None = None,
        catalog: ComparisonCatalog | None = None,
        render_cache_size: int = DEFAULT_RENDER_CACHE_SIZE,
        encode_cache_size: int = DEFAULT_ENCODE_CACHE_SIZE,
        rollout_cache_size: int = DEFAULT_ROLLOUT_CACHE_SIZE,
        total_ticks: int = DEFAULT_ROLLOUT_TICKS,
        stride: int = DEFAULT_ROLLOUT_STRIDE,
    ):
        if render_cache_size < 1 or encode_cache_size < 1 or rollout_cache_size < 1:
            raise ValueError("cache sizes must be positive")
        if total_ticks < 1 or stride < 1:
            raise ValueError("rollout ticks and stride must be positive")
        if catalog is None:
            if specs is None:
                raise ValueError("specs or catalog is required")
            catalog = ComparisonCatalog(specs)
        self.catalog = catalog
        self.render_cache_size = int(render_cache_size)
        self.encode_cache_size = int(encode_cache_size)
        self.rollout_cache_size = int(rollout_cache_size)
        self.total_ticks = int(total_ticks)
        self.stride = int(stride)

        # Imported lazily so catalog-only tests do not require moderngl/cv2/CUDA.
        import cv2

        from ..fast_sim import MIT, STAGE_2, FastSim
        from ..renderer import OVERVIEW, WorkcellRenderer, policy_mosaic
        from ..visual_assets import VisualFK, load_asset_bundle
        from .sim_session import ACTUATORS, mesh_pose

        self._cv2 = cv2
        self._OVERVIEW = OVERVIEW
        self._policy_mosaic = policy_mosaic
        self._mesh_pose = mesh_pose
        self._ACTUATORS = ACTUATORS
        self.bundle = load_asset_bundle()
        self.fk = VisualFK(self.bundle.urdf_path)
        self.rig = None
        self.sim = None
        self.closed = False
        self.rig = WorkcellRenderer(self.bundle)
        try:
            self.sim = FastSim(1, dt=0.002, stage=STAGE_2, mode=MIT, lib_path=lib_path)
        except Exception:
            self.rig.close()
            self.rig = None
            self.closed = True
            raise

        self.static = np.eye(4)
        self.static[2, 3] = TABLE_Z - self.bundle.table_top_z_m
        self._state_images: OrderedDict[Any, dict[str, np.ndarray]] = OrderedDict()
        self._rollout_images: OrderedDict[Any, dict[str, np.ndarray]] = OrderedDict()
        self._encode_cache: OrderedDict[Any, bytes] = OrderedDict()
        self._rollouts: OrderedDict[Any, RolloutRun] = OrderedDict()

    # -- cache helpers ------------------------------------------------------

    @staticmethod
    def _cache_get(cache: OrderedDict, key: Any) -> Any:
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        return _MISSING

    @staticmethod
    def _cache_put(cache: OrderedDict, key: Any, value: Any, maxsize: int) -> None:
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > maxsize:
            cache.popitem(last=False)

    def _check_open(self) -> None:
        if self.closed:
            raise RuntimeError("viewer session is closed")

    # -- rendering ----------------------------------------------------------

    def _render_pose_images(
        self, q16: np.ndarray, bottle_pose: np.ndarray, cap_pose: np.ndarray
    ) -> dict[str, np.ndarray]:
        poses = dict(
            self.fk(q16),
            static=self.static,
            bottle=self._mesh_pose(bottle_pose, glass=True),
            cap=self._mesh_pose(cap_pose),
        )
        return self.rig.render_rgb(poses)

    def _encode_view(self, images: dict[str, np.ndarray], cam: str) -> bytes:
        if cam == "all":
            rgb = np.hstack([images[self._OVERVIEW], self._policy_mosaic(images)])
        elif cam in images:
            rgb = images[cam]
        else:
            raise ValueError(f"unknown camera {cam!r}; expected one of {', '.join(CAMERA_NAMES)}")
        ok, data = self._cv2.imencode(
            ".jpg",
            self._cv2.cvtColor(rgb, self._cv2.COLOR_RGB2BGR),
            [int(self._cv2.IMWRITE_JPEG_QUALITY), 88],
        )
        if not ok:
            raise RuntimeError("JPEG encode failed")
        return data.tobytes()

    def render_state(self, bank_ref: str | int, idx: int, cam: str = "all") -> bytes:
        """Render one bank entry to JPEG bytes, with bounded image/encode caches."""
        self._check_open()
        if cam not in CAMERA_NAMES:
            raise ValueError(f"unknown camera {cam!r}; expected one of {', '.join(CAMERA_NAMES)}")
        record = self.catalog.resolve(bank_ref)
        idx = int(idx)
        n = len(record.bank)
        if not 0 <= idx < n:
            raise IndexError(f"index {idx} out of range for bank {record.bank_id!r} (0..{n - 1})")
        encode_key = ("state", record.bank_id, idx, cam)
        hit = self._cache_get(self._encode_cache, encode_key)
        if hit is not _MISSING:
            return hit
        image_key = ("state", record.bank_id, idx)
        images = self._cache_get(self._state_images, image_key)
        if images is _MISSING:
            b = record.bank
            images = self._render_pose_images(
                b.arm_joint_and_gripper_positions[idx], b.bottle_pose[idx], b.cap_pose[idx]
            )
            self._cache_put(self._state_images, image_key, images, self.render_cache_size)
        data = self._encode_view(images, cam)
        self._cache_put(self._encode_cache, encode_key, data, self.encode_cache_size)
        return data

    # -- FastSim Stage 2 MIT rollout ----------------------------------------

    def run_rollout(self, bank_ref: str | int, idx: int) -> dict[str, Any]:
        """Step FastSim Stage 2 MIT for 100 ms holding the entry target."""
        self._check_open()
        record = self.catalog.resolve(bank_ref)
        b = record.bank
        idx = int(idx)
        n = len(b)
        if not 0 <= idx < n:
            raise IndexError(f"index {idx} out of range for bank {record.bank_id!r} (0..{n - 1})")
        key = (record.bank_id, idx)
        run = self._cache_get(self._rollouts, key)
        if run is _MISSING:
            b.apply_to_fast_sim(
                self.sim, np.array([idx], dtype=np.int64), kp=DEFAULT_KP, kd=DEFAULT_KD
            )
            states: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = [
                (
                    b.arm_joint_and_gripper_positions[idx].copy(),
                    b.bottle_pose[idx].copy(),
                    b.cap_pose[idx].copy(),
                )
            ]
            frames: list[dict[str, Any]] = [
                {
                    "t_ms": 0,
                    "tilt_deg": float(bottle_tilt_deg(b.bottle_orientation[idx])),
                    "pen_mm": 0.0,
                    "r_glass": [0.0, 0.0],
                    "l_cap": [0.0, 0.0],
                    "angle_rad": float(b.thread[idx, 0]),
                }
            ]
            for step in range(1, self.total_ticks + 1):
                self.sim.step(steps=1)
                if step % self.stride != 0:
                    continue
                st = self.sim.get_state(
                    ["q", "bottle_pose", "cap_pose", "forces", "diagnostics", "thread"]
                )
                q16 = st["q"][0][self._ACTUATORS].copy()
                bp = st["bottle_pose"][0].copy()
                cp = st["cap_pose"][0].copy()
                f = st["forces"][0]
                d = st["diagnostics"][0]
                states.append((q16, bp, cp))
                frames.append(
                    {
                        "t_ms": step * 2,
                        "tilt_deg": float(bottle_tilt_deg(bp[3:7])),
                        "pen_mm": float(d[0] * 1000.0),
                        "r_glass": [float(f[4]), float(f[6])],
                        "l_cap": [float(f[1]), float(f[3])],
                        "angle_rad": float(st["thread"][0, 0]),
                    }
                )
            run = RolloutRun(record.bank_id, idx, frames, states)
            self._cache_put(self._rollouts, key, run, self.rollout_cache_size)
        return to_jsonable(
            {
                "bank": record.bank_id,
                "label": record.label,
                "index": idx,
                "frames": run.frames,
            }
        )

    def render_rollout_frame(
        self, bank_ref: str | int, idx: int, frame: int, cam: str = "all"
    ) -> bytes:
        """Render one cached rollout frame (``0..N-1``) to JPEG bytes."""
        self._check_open()
        if cam not in CAMERA_NAMES:
            raise ValueError(f"unknown camera {cam!r}; expected one of {', '.join(CAMERA_NAMES)}")
        record = self.catalog.resolve(bank_ref)
        idx = int(idx)
        frame = int(frame)
        run = self._rollouts.get((record.bank_id, idx))
        if run is None:
            raise KeyError(
                f"no rollout cached for bank {record.bank_id!r} index {idx}; POST /api/rollout first"
            )
        if not 0 <= frame < len(run.states):
            raise IndexError(f"rollout frame {frame} out of range (0..{len(run.states) - 1})")
        encode_key = ("rollout", record.bank_id, idx, frame, cam)
        hit = self._cache_get(self._encode_cache, encode_key)
        if hit is not _MISSING:
            return hit
        image_key = ("rollout", record.bank_id, idx, frame)
        images = self._cache_get(self._rollout_images, image_key)
        if images is _MISSING:
            q16, bp, cp = run.states[frame]
            images = self._render_pose_images(q16, bp, cp)
            self._cache_put(self._rollout_images, image_key, images, self.render_cache_size)
        data = self._encode_view(images, cam)
        self._cache_put(self._encode_cache, encode_key, data, self.encode_cache_size)
        return data

    def cache_sizes(self) -> dict[str, int]:
        return {
            "state_images": len(self._state_images),
            "rollout_images": len(self._rollout_images),
            "encode": len(self._encode_cache),
            "rollouts": len(self._rollouts),
        }

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            if self.sim is not None:
                self.sim.close()
        finally:
            self.sim = None
            if self.rig is not None:
                self.rig.close()
                self.rig = None
            self._state_images.clear()
            self._rollout_images.clear()
            self._encode_cache.clear()
            self._rollouts.clear()


# ---------------------------------------------------------------------------
# HTTP server & handler
# ---------------------------------------------------------------------------


def load_html() -> bytes:
    return _HTML_PATH.read_bytes()


class ResetBankViewerHandler(BaseHTTPRequestHandler):
    timeout = 30

    def log_message(self, *args):  # noqa: D401 - quiet frame traffic
        pass

    def log_request(self, *args):
        pass

    def _send(self, content_type: str, payload: bytes | str, code: int = 200) -> None:
        data = payload.encode("utf-8") if isinstance(payload, str) else payload
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, payload: Any, code: int = 200) -> None:
        if isinstance(payload, (bytes, bytearray)):
            data = bytes(payload)
        else:
            data = dumps_strict(payload).encode("utf-8")
        self._send("application/json", data, code)

    def _error(self, message: Any, code: int = 400) -> None:
        self._send("text/plain; charset=utf-8", str(message), code)

    @staticmethod
    def _qs(parsed, key: str, default: str | None = None) -> str | None:
        values = parse_qs(parsed.query).get(key)
        return values[0] if values else default

    def _req(self, parsed, key: str) -> str:
        value = self._qs(parsed, key)
        if value is None or value == "":
            raise ValueError(f"missing required query parameter {key!r}")
        return value

    def do_GET(self) -> None:
        parsed = urlsplit(self.path)
        path = parsed.path
        session: ResetBankViewerSession = self.server.session
        try:
            if path in ("/", "/index.html"):
                self._send("text/html; charset=utf-8", self.server.html_bytes)
            elif path == "/api/meta":
                self._json(session.catalog.meta())
            elif path == "/api/index":
                self._json(session.catalog.index_payload(self._req(parsed, "bank")))
            elif path == "/api/summary":
                self._json(session.catalog.summary(self._req(parsed, "bank")))
            elif path == "/api/state":
                self._json(
                    session.catalog.state_detail(
                        self._req(parsed, "bank"), int(self._req(parsed, "idx"))
                    )
                )
            elif path == "/api/nearest":
                self._json(
                    session.catalog.nearest_match(
                        self._req(parsed, "bank_a"),
                        int(self._req(parsed, "idx")),
                        self._req(parsed, "bank_b"),
                        family=self._qs(parsed, "family"),
                        substage=self._qs(parsed, "substage"),
                    )
                )
            elif path == "/api/render":
                self._send(
                    "image/jpeg",
                    session.render_state(
                        self._req(parsed, "bank"),
                        int(self._req(parsed, "idx")),
                        self._qs(parsed, "cam", "all") or "all",
                    ),
                )
            elif path == "/api/rollout_frame":
                self._send(
                    "image/jpeg",
                    session.render_rollout_frame(
                        self._req(parsed, "bank"),
                        int(self._req(parsed, "idx")),
                        int(self._req(parsed, "frame")),
                        self._qs(parsed, "cam", "all") or "all",
                    ),
                )
            else:
                self.send_error(404)
        except (ValueError, KeyError, IndexError) as exc:
            self._error(exc, 400)
        except Exception as exc:  # pragma: no cover - defensive server boundary
            self._error(f"{type(exc).__name__}: {exc}", 500)

    def do_POST(self) -> None:
        parsed = urlsplit(self.path)
        path = parsed.path
        session: ResetBankViewerSession = self.server.session
        try:
            if path == "/api/rollout":
                self._json(
                    session.run_rollout(
                        self._req(parsed, "bank"), int(self._req(parsed, "idx"))
                    )
                )
            else:
                self.send_error(404)
        except (ValueError, KeyError, IndexError) as exc:
            self._error(exc, 400)
        except Exception as exc:  # pragma: no cover - defensive server boundary
            self._error(f"{type(exc).__name__}: {exc}", 500)


class ResetBankViewerServer(HTTPServer):
    """Single-threaded loopback server that owns one viewer session."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler] = ResetBankViewerHandler,
        *,
        session: ResetBankViewerSession,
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
    specs: Iterable[BankSpec] | None = None,
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    lib_path: str | Path | None = None,
    **session_kwargs: Any,
) -> ResetBankViewerServer:
    """Create the session (EGL/CUDA) and bound loopback server on this thread."""
    session = ResetBankViewerSession(specs, lib_path=lib_path, **session_kwargs)
    try:
        return ResetBankViewerServer((host, port), ResetBankViewerHandler, session=session)
    except Exception:
        session.close()
        raise


def _raise_keyboard_interrupt(signum, frame):  # pragma: no cover - signal path
    raise KeyboardInterrupt


def serve(
    specs: Iterable[BankSpec] | None = None,
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    lib_path: str | Path | None = None,
    **session_kwargs: Any,
) -> None:
    """Run the viewer until interrupted, always closing EGL/FastSim cleanly."""
    server = create_app(specs, host=host, port=port, lib_path=lib_path, **session_kwargs)
    old_handler = None
    try:
        old_handler = signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)
    except (ValueError, OSError):
        old_handler = None
    print(f"Reset Bank Viewer running at http://{host}:{server.server_port}", flush=True)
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
