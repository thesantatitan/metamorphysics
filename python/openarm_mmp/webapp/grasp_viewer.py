"""Loopback web UI for deterministic native GL45 grasp policy rollouts.

The service reads a training run directory without modifying it, pins the
requested ``best.gl45``/``latest.gl45`` snapshot per rollout, invokes the
single-batch native ``grasp_rollout`` binary, and serves an actual EGL replay
using the repository's :class:`WorkcellRenderer`, :class:`VisualFK` and mesh
poses. All GL, CUDA and HTTP work runs on the single server thread.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import secrets
import signal
import struct
import subprocess
import sys
import tempfile
import uuid
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import parse_qs, urlsplit

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8791
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BINARY = REPO_ROOT / "build/src/rl/grasp_rollout"
DEFAULT_BANK_NPZ = REPO_ROOT / "configs/reset_bank_init_4096.npz"
CHECKPOINT_MAGIC = 0x474C3435
CHECKPOINT_VERSION = 1
ROW_FLOATS = 52
ROW_BYTES = ROW_FLOATS * 4
SUBSTAGES = ("approach", "enveloping")
SUBSTAGE_LABELS = {"approach": "Approach", "enveloping": "Enveloping"}
VIEWS = ("closeup", "overview", "right_wrist")
_HTML_PATH = Path(__file__).with_name("static") / "grasp_viewer.html"


# ---------------------------------------------------------------------------
# Strict JSON and request parsing
# ---------------------------------------------------------------------------


def to_jsonable(value: Any) -> Any:
    """Recursively convert values to strict-JSON-safe Python objects."""
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    # numpy scalars/arrays are handled without importing numpy.
    if hasattr(value, "tolist"):
        return to_jsonable(value.tolist())
    if hasattr(value, "item"):
        return to_jsonable(value.item())
    return value


def dumps_strict(value: Any) -> str:
    return json.dumps(to_jsonable(value), allow_nan=False, separators=(",", ":"))


def parse_substage(value: Any) -> int:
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
    }
    if text not in aliases:
        raise ValueError("substage must be approach or enveloping")
    return aliases[text]


def parse_checkpoint_kind(value: Any) -> str:
    text = str(value).strip().lower()
    if text not in ("best", "latest"):
        raise ValueError("checkpoint must be 'best' or 'latest'")
    return text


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


# ---------------------------------------------------------------------------
# Checkpoint inspection and pinning
# ---------------------------------------------------------------------------


def parse_checkpoint_bytes(data: bytes, path: Path | None = None) -> dict[str, Any]:
    """Parse a GL45 v1 snapshot header and validate its exact byte size."""
    if len(data) < 44:
        raise ValueError("checkpoint is shorter than the 44-byte GL45 v1 header")
    magic, version, iteration, obs, act, width, params, lr0, lr1, count = struct.unpack_from(
        "<7I2fd", data, 0
    )
    if magic != CHECKPOINT_MAGIC:
        raise ValueError(f"unsupported checkpoint magic 0x{magic:08x}")
    if version != CHECKPOINT_VERSION:
        raise ValueError(f"unsupported checkpoint version {version}")
    if not (obs > 0 and act > 0 and width > 0 and params > 0):
        raise ValueError("invalid checkpoint dimensions")
    if not all(math.isfinite(float(v)) for v in (lr0, lr1, count)):
        raise ValueError("non-finite optimizer or normalizer metadata")
    expected = 44 + (3 * int(params) + 3 * int(obs)) * 4
    if len(data) != expected:
        raise ValueError(f"checkpoint size {len(data)} does not match header ({expected})")
    digest = hashlib.sha256(data).hexdigest()
    return {
        "available": True,
        "path": str(path) if path is not None else None,
        "magic": int(magic),
        "version": int(version),
        "iteration": int(iteration),
        "obs_dim": int(obs),
        "act_dim": int(act),
        "width": int(width),
        "params": int(params),
        "step_lr": [float(lr0), float(lr1)],
        "normalizer_count": float(count),
        "size": len(data),
        "sha256": digest,
        "sha256_prefix": digest[:12],
    }


class CheckpointCatalog:
    """Read-only view of ``best.gl45`` / ``latest.gl45`` with pinned snapshots."""

    def __init__(self, run_dir: Path, config: dict[str, Any] | None = None):
        self.run_dir = Path(run_dir)
        self.config = config or {}
        self._cache: dict[tuple[str, int, int], dict[str, Any]] = {}

    def path(self, kind: str) -> Path:
        return self.run_dir / f"{parse_checkpoint_kind(kind)}.gl45"

    def _validate_config(self, info: dict[str, Any]) -> None:
        cfg = self.config
        expected_obs = cfg.get("observation_dim")
        if expected_obs is not None and int(expected_obs) != info["obs_dim"]:
            raise ValueError(
                f"checkpoint observation dim {info['obs_dim']} != config {expected_obs}"
            )
        expected_act = cfg.get("actions")
        if expected_act is not None and int(expected_act) != info["act_dim"]:
            raise ValueError(f"checkpoint action dim {info['act_dim']} != config {expected_act}")
        hidden = cfg.get("hidden")
        if isinstance(hidden, (list, tuple)) and hidden:
            if int(hidden[0]) != info["width"]:
                raise ValueError(f"checkpoint width {info['width']} != config {hidden[0]}")

    def info(self, kind: str, *, refresh: bool = False) -> dict[str, Any]:
        kind = parse_checkpoint_kind(kind)
        path = self.path(kind)
        if not path.is_file():
            return {
                "kind": kind,
                "available": False,
                "path": str(path),
                "error": "checkpoint not found",
            }
        try:
            stat = path.stat()
            key = (kind, stat.st_mtime_ns, stat.st_size)
            if not refresh and key in self._cache:
                return dict(self._cache[key])
            data = path.read_bytes()
            info = parse_checkpoint_bytes(data, path)
            self._validate_config(info)
            info.update(
                {
                    "kind": kind,
                    "mtime_ms": int(stat.st_mtime * 1000),
                    "pinned": False,
                }
            )
            self._cache[key] = info
            return dict(info)
        except Exception as exc:  # pragma: no cover - defensive boundary
            return {
                "kind": kind,
                "available": False,
                "path": str(path),
                "error": str(exc),
            }

    def pin(self, kind: str, dest_dir: Path) -> dict[str, Any]:
        """Copy the current snapshot to ``dest_dir`` and return its pinned metadata.

        Copying happens before the native process starts, so a concurrently
        updating training run cannot change the checkpoint used by this rollout.
        """
        kind = parse_checkpoint_kind(kind)
        path = self.path(kind)
        if not path.is_file():
            raise ValueError(f"{kind} checkpoint is not available at {path}")
        data = path.read_bytes()
        info = parse_checkpoint_bytes(data, path)
        self._validate_config(info)
        stat = path.stat()
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        pinned = dest_dir / f"{kind}-iter{info['iteration']}-{info['sha256_prefix']}.gl45"
        if not pinned.is_file() or pinned.read_bytes() != data:
            tmp = pinned.with_suffix(pinned.suffix + f".{uuid.uuid4().hex[:8]}.part")
            tmp.write_bytes(data)
            os.replace(tmp, pinned)
        info.update(
            {
                "kind": kind,
                "mtime_ms": int(stat.st_mtime * 1000),
                "pinned": True,
                "pinned_path": str(pinned),
                "source_path": str(path),
            }
        )
        return info


# ---------------------------------------------------------------------------
# Run metadata and reset-bank rows
# ---------------------------------------------------------------------------


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_split_ids(run_dir: Path) -> dict[str, list[int]]:
    path = run_dir / "split.json"
    if not path.is_file():
        raise FileNotFoundError(f"split manifest not found: {path}")
    raw = read_json(path)
    if not isinstance(raw, dict):
        raise ValueError("split.json must be a JSON object")
    out: dict[str, list[int]] = {}
    for name, values in raw.items():
        if not isinstance(values, list):
            raise ValueError(f"split {name!r} must be a list of reset IDs")
        ids = [int(v) for v in values]
        if len(set(ids)) != len(ids):
            raise ValueError(f"split {name!r} contains duplicate reset IDs")
        out[str(name)] = ids
    return out


def read_latest_metrics(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "metrics.jsonl"
    if not path.is_file():
        return {"available": False, "path": str(path)}
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            handle.seek(max(0, size - 131072))
            tail = handle.read().decode("utf-8", errors="replace")
        parsed: dict[str, Any] | None = None
        validation = None
        for line in reversed([ln for ln in tail.splitlines() if ln.strip()]):
            try:
                candidate = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(candidate, dict):
                continue
            if parsed is None:
                parsed = candidate
            # Validation is logged less frequently than training.
            if "val/balanced_success" in candidate:
                validation = {
                    "iteration": candidate.get("iteration"),
                    "balanced_success": candidate["val/balanced_success"],
                }
                break
        if parsed is None:
            return {"available": False, "path": str(path), "error": "no valid JSONL line"}
        return {
            "available": True,
            "path": str(path),
            "iteration": parsed.get("iteration"),
            "validation": to_jsonable(validation),
            "mtime_ms": int(path.stat().st_mtime * 1000),
            "metrics": to_jsonable(parsed),
        }
    except Exception as exc:  # pragma: no cover - defensive boundary
        return {"available": False, "path": str(path), "error": str(exc)}


class BankCatalog:
    """Map split/reset IDs to exact 208-byte native reset rows.

    ``train.bin`` and ``val.bin`` from ``train_grasp.py`` are already in
    ``split.json`` order. If a split binary is absent (notably ``test.bin``),
    rows are selected from the repository reset-bank ``.npz`` by original ID.
    """

    def __init__(
        self,
        run_dir: Path,
        split_ids: dict[str, list[int]],
        *,
        bank_npz: Path | None = None,
    ):
        self.run_dir = Path(run_dir)
        self.split_ids = {str(k): [int(v) for v in vs] for k, vs in split_ids.items()}
        self.bank_npz = Path(bank_npz) if bank_npz is not None else self._find_npz()
        self._rows: dict[str, list[bytes]] = {}
        self._row_by_id: dict[str, dict[int, bytes]] = {}
        self._substage_by_id: dict[str, dict[int, int]] = {}
        self._errors: dict[str, str] = {}

    def _find_npz(self) -> Path | None:
        candidates = (
            self.run_dir / "bank.npz",
            self.run_dir / "reset_bank.npz",
            self.run_dir.parent / "configs/reset_bank_init_4096.npz",
            Path.cwd() / "configs/reset_bank_init_4096.npz",
            DEFAULT_BANK_NPZ,
        )
        for path in candidates:
            if path.is_file():
                return path
        return None

    def _split_ids(self, split: str) -> list[int]:
        if split not in self.split_ids:
            raise ValueError(
                f"unknown split {split!r}; available: {', '.join(sorted(self.split_ids))}"
            )
        return self.split_ids[split]

    def ensure(self, split: str) -> list[bytes]:
        if split in self._rows:
            return self._rows[split]
        if split in self._errors:
            raise ValueError(self._errors[split])
        try:
            rows = self._load_split(split)
            ids = self._split_ids(split)
            if len(rows) != len(ids):
                raise ValueError(
                    f"split {split!r} has {len(ids)} IDs but loaded {len(rows)} rows"
                )
            by_id: dict[int, bytes] = {}
            substage: dict[int, int] = {}
            for reset_id, row in zip(ids, rows):
                if len(row) != ROW_BYTES:
                    raise ValueError(f"reset {reset_id} has invalid row size {len(row)}")
                value = struct.unpack_from("<f", row, 51 * 4)[0]
                sid = int(round(value))
                if sid not in (0, 1):
                    raise ValueError(f"reset {reset_id} has invalid substage {value!r}")
                by_id[reset_id] = row
                substage[reset_id] = sid
        except Exception as exc:
            self._errors[split] = str(exc)
            raise
        self._rows[split] = rows
        self._row_by_id[split] = by_id
        self._substage_by_id[split] = substage
        return rows

    def _load_split(self, split: str) -> list[bytes]:
        ids = self._split_ids(split)
        count = len(ids)
        split_bin = self.run_dir / f"{split}.bin"
        if split_bin.is_file() and split_bin.stat().st_size == count * ROW_BYTES:
            data = split_bin.read_bytes()
            return [data[i * ROW_BYTES : (i + 1) * ROW_BYTES] for i in range(count)]

        full_bin = self.run_dir / "bank.bin"
        if full_bin.is_file() and full_bin.stat().st_size % ROW_BYTES == 0:
            data = full_bin.read_bytes()
            total = len(data) // ROW_BYTES
            if all(0 <= rid < total for rid in ids):
                return [data[rid * ROW_BYTES : (rid + 1) * ROW_BYTES] for rid in ids]

        if self.bank_npz is not None and self.bank_npz.is_file():
            import numpy as np  # lazy: catalog-only paths and tests need no numpy

            with np.load(self.bank_npz, allow_pickle=False) as data:
                keys = ("q", "target", "bottle_pose", "cap_pose", "thread", "substage_id")
                missing = [k for k in keys if k not in data.files]
                if missing:
                    raise ValueError(f"reset bank missing keys: {', '.join(missing)}")
                rows = np.column_stack([data[k] for k in keys]).astype("<f4")
            if rows.ndim != 2 or rows.shape[1] != ROW_FLOATS:
                raise ValueError(f"reset bank has unexpected shape {rows.shape}")
            total = rows.shape[0]
            if any(rid < 0 or rid >= total for rid in ids):
                raise ValueError(f"reset IDs exceed bank size {total}")
            selected = np.ascontiguousarray(rows[np.asarray(ids, dtype=np.int64)], dtype="<f4")
            raw = selected.tobytes()
            return [raw[i * ROW_BYTES : (i + 1) * ROW_BYTES] for i in range(count)]

        raise ValueError(
            f"cannot load {split!r} reset rows: expected {split_bin.name}, bank.bin, "
            f"or a reset-bank npz ({self.bank_npz})"
        )

    def counts(self, split: str) -> dict[str, Any]:
        try:
            self.ensure(split)
        except Exception as exc:
            return {
                "count": len(self.split_ids.get(split, [])),
                "approach": None,
                "enveloping": None,
                "available": False,
                "error": str(exc),
            }
        substage = self._substage_by_id[split]
        return {
            "count": len(substage),
            "approach": sum(1 for v in substage.values() if v == 0),
            "enveloping": sum(1 for v in substage.values() if v == 1),
            "available": True,
        }

    def ids_for(self, split: str, substage: int) -> list[int]:
        self.ensure(split)
        substage_by_id = self._substage_by_id[split]
        return [rid for rid in self.split_ids[split] if substage_by_id[rid] == substage]

    def select(
        self,
        split: str,
        substage: int,
        *,
        reset_id: int | None = None,
        count: int = 1,
        rng: random.Random | secrets.SystemRandom | None = None,
    ) -> tuple[list[int], list[bytes]]:
        self.ensure(split)
        by_id = self._row_by_id[split]
        substage_by_id = self._substage_by_id[split]
        if reset_id is not None:
            if isinstance(reset_id, bool):
                raise ValueError("reset_id must be an integer")
            try:
                reset_id = int(reset_id)
            except (TypeError, ValueError):
                raise ValueError("reset_id must be an integer") from None
            if reset_id not in by_id:
                raise ValueError(f"reset ID {reset_id} is not in split {split!r}")
            actual = substage_by_id[reset_id]
            if actual != substage:
                raise ValueError(
                    f"reset ID {reset_id} is {SUBSTAGES[actual]}, not {SUBSTAGES[substage]}"
                )
            return [reset_id], [by_id[reset_id]]

        count = _require_int(count, "count", 1, 64)
        candidates = self.ids_for(split, substage)
        if count > len(candidates):
            raise ValueError(
                f"requested {count} rollouts but only {len(candidates)} "
                f"{split}/{SUBSTAGES[substage]} resets exist"
            )
        rng = rng or secrets.SystemRandom()
        chosen = rng.sample(candidates, count)
        return chosen, [by_id[rid] for rid in chosen]


# ---------------------------------------------------------------------------
# Native batch runner and record mapping
# ---------------------------------------------------------------------------


def build_rollout_record(
    batch: dict[str, Any], native_rollout: dict[str, Any], index: int, rollout_id: str
) -> dict[str, Any]:
    """Attach server-side reset/checkpoint metadata to one native rollout."""
    checkpoint = batch["checkpoint"]
    reset_ids = batch["reset_ids"]
    if not isinstance(native_rollout, dict):
        raise RuntimeError("native rollout entry is not an object")
    if index < 0 or index >= len(reset_ids):
        raise RuntimeError("native rollout index is out of range")
    native_substage = native_rollout.get("substage")
    if native_substage is not None and int(native_substage) != int(batch["substage_id"]):
        raise RuntimeError(
            f"native rollout substage {native_substage} != requested {batch['substage_id']}"
        )
    record: dict[str, Any] = {
        "id": rollout_id,
        "batch_id": batch["batch_id"],
        "batch_index": index,
        "reset_id": int(reset_ids[index]),
        "split": batch["split"],
        "substage": batch["substage"],
        "substage_id": int(batch["substage_id"]),
        "checkpoint": {
            "kind": checkpoint.get("kind"),
            "iteration": checkpoint.get("iteration"),
            "sha256": checkpoint.get("sha256"),
            "size": checkpoint.get("size"),
            "mtime_ms": checkpoint.get("mtime_ms"),
            "pinned": True,
        },
        "native_config": batch.get("native", {}).get("run", {}),
    }
    keys = (
        "result",
        "success",
        "unsafe",
        "timeout",
        "done",
        "steps",
        "time_ms",
        "peak_force_n",
        "peak_depth_mm",
        "final_hold_ms",
        "longest_hold_ms",
        "final_hold_progress",
        "final_tilt_deg",
        "bilateral",
        "frame_count",
        "frames",
    )
    for key in keys:
        if key in native_rollout:
            record[key] = native_rollout[key]
    frames = record.get("frames")
    if not isinstance(frames, list) or not frames:
        raise RuntimeError("native rollout did not include replay frames")
    record["frame_count"] = len(frames)
    record["native_index"] = native_rollout.get("index", index)
    return record


def build_batch_summary(
    batch: dict[str, Any], records: list[dict[str, Any]]
) -> dict[str, Any]:
    summary_keys = (
        "id",
        "reset_id",
        "result",
        "success",
        "unsafe",
        "timeout",
        "done",
        "steps",
        "time_ms",
        "peak_force_n",
        "peak_depth_mm",
        "final_hold_ms",
        "longest_hold_ms",
        "final_hold_progress",
        "final_tilt_deg",
        "bilateral",
        "frame_count",
    )
    checkpoint = batch["checkpoint"]
    return to_jsonable(
        {
            "batch_id": batch["batch_id"],
            "checkpoint": {
                "kind": checkpoint.get("kind"),
                "iteration": checkpoint.get("iteration"),
                "sha256": checkpoint.get("sha256"),
                "size": checkpoint.get("size"),
                "mtime_ms": checkpoint.get("mtime_ms"),
                "pinned": True,
            },
            "split": batch["split"],
            "substage": batch["substage"],
            "substage_id": batch["substage_id"],
            "reset_ids": batch["reset_ids"],
            "rollouts": [{k: record.get(k) for k in summary_keys} for record in records],
            "aggregate": batch.get("native", {}).get("aggregate", {}),
        }
    )


class NativeBackend:
    """Invoke ``grasp_rollout`` once per requested batch."""

    def __init__(
        self,
        binary: Path,
        catalog: BankCatalog,
        checkpoints: CheckpointCatalog,
        temp_root: Path,
        *,
        timeout: float = 180.0,
        repo_root: Path = REPO_ROOT,
    ):
        self.binary = Path(binary).expanduser().resolve()
        self.catalog = catalog
        self.checkpoints = checkpoints
        self.temp_root = Path(temp_root)
        self.timeout = float(timeout)
        self.repo_root = Path(repo_root)

    def _check_binary(self) -> None:
        if not self.binary.is_file():
            raise RuntimeError(
                f"grasp_rollout binary not found at {self.binary}; build target grasp_rollout"
            )
        if not os.access(self.binary, os.X_OK):
            raise RuntimeError(f"grasp_rollout binary is not executable: {self.binary}")

    def run(
        self,
        *,
        checkpoint_kind: str,
        split: str,
        substage: int,
        reset_id: int | None = None,
        count: int = 1,
        selection_seed: int | None = None,
    ) -> dict[str, Any]:
        self._check_binary()
        rng = random.Random(selection_seed) if selection_seed is not None else None
        ids, rows = self.catalog.select(
            split,
            substage,
            reset_id=reset_id,
            count=1 if reset_id is not None else count,
            rng=rng,
        )
        batch_id = uuid.uuid4().hex[:12]
        # The in-memory trace is sufficient for every camera and replay. Release
        # checkpoint copies, input rows and native JSON even on failed runs.
        with tempfile.TemporaryDirectory(dir=self.temp_root, prefix=batch_id) as tmp:
            batch_dir = Path(tmp)
            pinned = self.checkpoints.pin(checkpoint_kind, batch_dir)
            native = self._simulate(batch_dir, pinned, rows)
        pinned.pop("pinned_path", None)
        return {
            "batch_id": batch_id,
            "checkpoint": pinned,
            "split": split,
            "substage": SUBSTAGES[substage],
            "substage_id": int(substage),
            "reset_ids": ids,
            "native": native,
        }

    def _simulate(
        self, batch_dir: Path, pinned: dict[str, Any], rows: list[bytes]
    ) -> dict[str, Any]:
        bank_path = batch_dir / "selected.bin"
        bank_path.write_bytes(b"".join(rows))
        result_path = batch_dir / "native.json"
        cmd = [
            str(self.binary),
            "--bank",
            str(bank_path),
            "--checkpoint",
            pinned["pinned_path"],
            "--out",
            str(result_path),
            "--seed",
            "17",
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                cwd=str(self.repo_root) if self.repo_root.is_dir() else None,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(f"cannot execute {self.binary}: {exc}") from exc
        except PermissionError as exc:
            raise RuntimeError(f"cannot execute {self.binary}: {exc}") from exc
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"grasp_rollout timed out after {self.timeout:.0f}s"
            ) from exc
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(
                f"grasp_rollout failed (exit {proc.returncode}): {detail[-2000:]}"
            )
        if not result_path.is_file():
            raise RuntimeError("grasp_rollout exited without writing its result JSON")
        try:
            native = json.loads(result_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RuntimeError(f"grasp_rollout wrote invalid JSON: {exc}") from exc
        if not isinstance(native, dict) or native.get("schema") != "grasp-rollout/v1":
            raise RuntimeError("grasp_rollout output has an unexpected schema")
        native_ckpt = native.get("checkpoint")
        if isinstance(native_ckpt, dict) and native_ckpt.get("iteration") != pinned.get("iteration"):
            raise RuntimeError(
                "grasp_rollout reported a different checkpoint iteration than the pinned snapshot"
            )
        native_rollouts = native.get("rollouts")
        if not isinstance(native_rollouts, list) or len(native_rollouts) != len(rows):
            raise RuntimeError(
                f"grasp_rollout returned {len(native_rollouts) if isinstance(native_rollouts, list) else 'no'} "
                f"rollouts for {len(rows)} resets"
            )
        return native


# ---------------------------------------------------------------------------
# EGL replay renderer
# ---------------------------------------------------------------------------


class FrameRenderer:
    """Lazy owner of the EGL WorkcellRenderer and URDF FK."""

    def __init__(self, asset_root: str | Path | None = None):
        self.asset_root = asset_root
        self._np = None
        self._cv2 = None
        self._Rotation = None
        self._BODY_CENTER_M = 0.034
        self._shared_mesh_pose = None
        self.bundle = None
        self.fk = None
        self.rig = None

    def _ensure(self) -> None:
        if self.rig is not None:
            return
        import cv2
        import numpy as np
        from scipy.spatial.transform import Rotation

        from ..renderer import WorkcellRenderer
        from ..visual_assets import BODY_CENTER_M, VisualFK, load_asset_bundle

        bundle = (
            load_asset_bundle(Path(self.asset_root))
            if self.asset_root is not None
            else load_asset_bundle()
        )
        self._np = np
        self._cv2 = cv2
        self._Rotation = Rotation
        self._BODY_CENTER_M = BODY_CENTER_M
        try:
            from .sim_session import mesh_pose as shared_mesh_pose

            self._shared_mesh_pose = shared_mesh_pose
        except Exception:
            self._shared_mesh_pose = None
        self.bundle = bundle
        self.fk = VisualFK(bundle.urdf_path)
        self.rig = WorkcellRenderer(bundle)

    def _mesh_pose(self, state: Any, *, glass: bool = False) -> Any:
        np = self._np
        if self._shared_mesh_pose is not None:
            return self._shared_mesh_pose(np.asarray(state, dtype=np.float64), glass=glass)
        transform = np.eye(4)
        transform[:3, :3] = self._Rotation.from_quat(state[3:7]).as_matrix()
        transform[:3, 3] = state[:3]
        if glass:
            transform[:3, 3] += (self._BODY_CENTER_M - 0.050) * transform[:3, 2]
        return transform

    def _look_at_optical(
        self, eye: Any, target: Any, down: tuple[float, float, float] = (0, 0, -1)
    ) -> Any:
        np = self._np
        forward = np.asarray(target, dtype=np.float64) - np.asarray(eye, dtype=np.float64)
        forward /= np.linalg.norm(forward)
        down_vec = np.asarray(down, dtype=np.float64)
        x_axis = np.cross(down_vec, forward)
        x_axis /= np.linalg.norm(x_axis)
        y_axis = np.cross(forward, x_axis)
        transform = np.eye(4)
        transform[:3, :3] = np.column_stack([x_axis, y_axis, forward])
        transform[:3, 3] = np.asarray(eye, dtype=np.float64)
        return transform

    def _closeup_pose(self, bottle_pose: Any) -> Any:
        np = self._np
        bottle = np.asarray(bottle_pose, dtype=np.float64)
        center = bottle[:3].copy()
        eye = center + np.array([0.18, -0.14, 0.15], dtype=np.float64)
        target = center + np.array([0.0, 0.0, 0.005], dtype=np.float64)
        return self._look_at_optical(eye, target)

    def render(self, frame: dict[str, Any], view: str) -> bytes:
        if view not in VIEWS:
            raise ValueError(f"unknown view {view!r}; expected one of {', '.join(VIEWS)}")
        self._ensure()
        np = self._np
        q16 = np.asarray(frame["q16"], dtype=np.float64)
        bottle = np.asarray(frame["bottle_pose"], dtype=np.float64)
        cap = np.asarray(frame["cap_pose"], dtype=np.float64)
        for name, array in (("q16", q16), ("bottle_pose", bottle), ("cap_pose", cap)):
            required = 16 if name == "q16" else 7
            if array.ndim != 1 or array.size != required or not np.isfinite(array).all():
                raise ValueError(f"frame {name} contains non-finite or malformed state")
        poses = dict(self.fk(q16))
        static = np.eye(4)
        table_z = float(frame.get("table_z", self.bundle.table_top_z_m))
        static[2, 3] = table_z - self.bundle.table_top_z_m
        poses["static"] = static
        poses["bottle"] = self._mesh_pose(bottle, glass=True)
        poses["cap"] = self._mesh_pose(cap)
        if view == "closeup":
            cam = self._closeup_pose(bottle)
            rgb = self.rig.render(
                poses,
                cameras=["overview"],
                aux=False,
                camera_overrides={"overview": cam},
            )["overview"].rgb
        elif view == "overview":
            rgb = self.rig.render(poses, cameras=["overview"], aux=False)["overview"].rgb
        else:
            rgb = self.rig.render(poses, cameras=["right_wrist_cam"], aux=False)[
                "right_wrist_cam"
            ].rgb
        ok, encoded = self._cv2.imencode(
            ".jpg",
            self._cv2.cvtColor(rgb, self._cv2.COLOR_RGB2BGR),
            [int(self._cv2.IMWRITE_JPEG_QUALITY), 90],
        )
        if not ok:
            raise RuntimeError("JPEG encode failed")
        return encoded.tobytes()

    def close(self) -> None:
        if self.rig is not None:
            self.rig.close()
            self.rig = None


# ---------------------------------------------------------------------------
# Viewer session
# ---------------------------------------------------------------------------


class GraspViewerSession:
    """Single-owner run catalog, rollout cache and replay renderer."""

    def __init__(
        self,
        run_dir: str | Path,
        binary: str | Path | None = None,
        *,
        backend: NativeBackend | Any | None = None,
        renderer: FrameRenderer | Any | None = None,
        bank_npz: str | Path | None = None,
        temp_root: str | Path | None = None,
        max_rollouts: int = 128,
        frame_cache_size: int = 1024,
        native_timeout: float = 180.0,
    ):
        self.run_dir = Path(run_dir).expanduser().resolve()
        if not self.run_dir.is_dir():
            raise FileNotFoundError(f"run directory not found: {self.run_dir}")
        self.binary = (
            Path(binary).expanduser().resolve()
            if binary is not None
            else DEFAULT_BINARY.resolve()
        )
        self._temp: tempfile.TemporaryDirectory[str] | None = None
        if temp_root is None:
            self._temp = tempfile.TemporaryDirectory(prefix="openarm-grasp-viewer-")
            self.temp_root = Path(self._temp.name)
        else:
            self.temp_root = Path(temp_root).expanduser().resolve()
            self.temp_root.mkdir(parents=True, exist_ok=True)
        self.config: dict[str, Any] = {}
        config_path = self.run_dir / "config.json"
        if config_path.is_file():
            try:
                loaded = read_json(config_path)
                if isinstance(loaded, dict):
                    self.config = loaded
            except Exception:
                self.config = {}
        self.split_ids = load_split_ids(self.run_dir)
        self.checkpoints = CheckpointCatalog(self.run_dir, self.config)
        self.catalog = BankCatalog(
            self.run_dir,
            self.split_ids,
            bank_npz=Path(bank_npz) if bank_npz is not None else None,
        )
        self.backend = (
            backend
            if backend is not None
            else NativeBackend(
                self.binary,
                self.catalog,
                self.checkpoints,
                self.temp_root,
                timeout=native_timeout,
            )
        )
        self.renderer = renderer if renderer is not None else FrameRenderer()
        self.max_rollouts = int(max_rollouts)
        self.frame_cache_size = int(frame_cache_size)
        self.rollouts: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self.frame_cache: OrderedDict[tuple[str, int, str], bytes] = OrderedDict()
        self.closed = False

    def _check_open(self) -> None:
        if self.closed:
            raise RuntimeError("viewer session is closed")

    def _checkpoint_info(self, *, refresh: bool = False) -> dict[str, Any]:
        return {
            kind: self.checkpoints.info(kind, refresh=refresh) for kind in ("best", "latest")
        }

    def meta(self) -> dict[str, Any]:
        self._check_open()
        splits = {split: self.catalog.counts(split) for split in self.split_ids}
        return to_jsonable(
            {
                "title": "GL45 Grasp Rollout Viewer",
                "run_dir": str(self.run_dir),
                "binary": str(self.binary),
                "binary_available": self.binary.is_file()
                and os.access(self.binary, os.X_OK),
                "config": self.config,
                "splits": splits,
                "checkpoints": self._checkpoint_info(),
                "latest_metrics": read_latest_metrics(self.run_dir),
                "substages": [
                    {"id": 0, "name": "approach", "label": SUBSTAGE_LABELS["approach"]},
                    {"id": 1, "name": "enveloping", "label": SUBSTAGE_LABELS["enveloping"]},
                ],
                "views": list(VIEWS),
                "default_view": "closeup",
                "default_checkpoint": "best",
            }
        )

    def status(self) -> dict[str, Any]:
        self._check_open()
        return to_jsonable(
            {
                "ok": True,
                "run_dir": str(self.run_dir),
                "binary_available": self.binary.is_file()
                and os.access(self.binary, os.X_OK),
                "checkpoints": self._checkpoint_info(refresh=True),
                "latest_metrics": read_latest_metrics(self.run_dir),
                "rollouts_cached": len(self.rollouts),
                "frames_cached": len(self.frame_cache),
            }
        )

    def ids(self, split: str, substage_value: Any) -> dict[str, Any]:
        self._check_open()
        split = str(split).strip().lower()
        if split not in self.split_ids:
            raise ValueError(
                f"unknown split {split!r}; available: {', '.join(sorted(self.split_ids))}"
            )
        substage = parse_substage(substage_value)
        ids = self.catalog.ids_for(split, substage)
        return {
            "split": split,
            "substage": SUBSTAGES[substage],
            "substage_id": substage,
            "count": len(ids),
            "ids": sorted(ids),
        }

    def run_rollout(self, body: dict[str, Any]) -> dict[str, Any]:
        self._check_open()
        if not isinstance(body, dict):
            raise ValueError("request body must be a JSON object")
        checkpoint_kind = parse_checkpoint_kind(body.get("checkpoint", "best"))
        split = str(body.get("split", "val")).strip().lower()
        if split not in self.split_ids:
            raise ValueError(
                f"unknown split {split!r}; available: {', '.join(sorted(self.split_ids))}"
            )
        substage = parse_substage(body.get("substage", "approach"))
        reset_value = body.get("reset_id")
        reset_id: int | None = None
        if reset_value is not None and reset_value != "":
            reset_id = _require_int(reset_value, "reset_id", 0, 1_000_000)
        if reset_id is not None:
            count = 1
        else:
            count = _require_int(body.get("count", 1), "count", 1, 64)
        selection_seed = body.get("selection_seed")
        if selection_seed is not None and selection_seed != "":
            selection_seed = _require_int(selection_seed, "selection_seed", 0, 2**31 - 1)
        else:
            selection_seed = None

        batch = self.backend.run(
            checkpoint_kind=checkpoint_kind,
            split=split,
            substage=substage,
            reset_id=reset_id,
            count=count,
            selection_seed=selection_seed,
        )
        native = batch.get("native", {})
        native_rollouts = native.get("rollouts", []) if isinstance(native, dict) else []
        if not isinstance(native_rollouts, list) or len(native_rollouts) != len(batch["reset_ids"]):
            raise RuntimeError("native backend returned inconsistent rollout count")
        records: list[dict[str, Any]] = []
        for index, native_rollout in enumerate(native_rollouts):
            rollout_id = uuid.uuid4().hex[:12]
            while rollout_id in self.rollouts:
                rollout_id = uuid.uuid4().hex[:12]
            record = build_rollout_record(batch, native_rollout, index, rollout_id)
            self.rollouts[rollout_id] = record
            while len(self.rollouts) > self.max_rollouts:
                self.rollouts.popitem(last=False)
            records.append(record)
        return build_batch_summary(batch, records)

    def get_rollout(self, rollout_id: str) -> dict[str, Any]:
        self._check_open()
        key = str(rollout_id)
        if key not in self.rollouts:
            raise KeyError(f"unknown rollout {key!r}")
        self.rollouts.move_to_end(key)
        return to_jsonable(self.rollouts[key])

    def render_frame(self, rollout_id: str, frame_index: int, view: str = "closeup") -> bytes:
        self._check_open()
        if view not in VIEWS:
            raise ValueError(f"unknown view {view!r}; expected one of {', '.join(VIEWS)}")
        record = self.rollouts.get(str(rollout_id))
        if record is None:
            raise KeyError(f"unknown rollout {rollout_id!r}")
        frames = record.get("frames", [])
        index = int(frame_index)
        if not 0 <= index < len(frames):
            raise IndexError(f"frame {index} out of range (0..{len(frames) - 1})")
        key = (str(rollout_id), index, view)
        if key in self.frame_cache:
            self.frame_cache.move_to_end(key)
            return self.frame_cache[key]
        data = self.renderer.render(frames[index], view)
        if not isinstance(data, (bytes, bytearray)):
            raise RuntimeError("renderer did not return encoded image bytes")
        payload = bytes(data)
        self.frame_cache[key] = payload
        self.frame_cache.move_to_end(key)
        while len(self.frame_cache) > self.frame_cache_size:
            self.frame_cache.popitem(last=False)
        return payload

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            if self.renderer is not None:
                self.renderer.close()
        finally:
            self.rollouts.clear()
            self.frame_cache.clear()
            if self._temp is not None:
                self._temp.cleanup()
                self._temp = None


# ---------------------------------------------------------------------------
# HTTP server
# ---------------------------------------------------------------------------


def load_html() -> bytes:
    return _HTML_PATH.read_bytes()


class GraspViewerHandler(BaseHTTPRequestHandler):
    timeout = 180

    def log_message(self, *args):  # noqa: D401 - quiet loopback traffic
        pass

    def log_request(self, *args):
        pass

    def _send(
        self,
        content_type: str,
        payload: bytes | str,
        code: int = 200,
        *,
        cache_control: str = "no-store",
    ) -> None:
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

    def do_GET(self) -> None:
        parsed = urlsplit(self.path)
        path = parsed.path
        session: GraspViewerSession = self.server.session
        try:
            if path in ("/", "/index.html"):
                self._send("text/html; charset=utf-8", self.server.html_bytes)
            elif path == "/api/meta":
                self._json(session.meta())
            elif path == "/api/status":
                self._json(session.status())
            elif path == "/api/health":
                self._json({"ok": True})
            elif path == "/api/ids":
                split = self._query(parsed, "split")
                substage = self._query(parsed, "substage")
                if split is None or substage is None:
                    raise ValueError("missing required query parameter split or substage")
                self._json(session.ids(split, substage))
            elif path.startswith("/api/rollout/"):
                rollout_id = path[len("/api/rollout/") :].strip("/")
                if not rollout_id or "/" in rollout_id:
                    raise ValueError("invalid rollout id")
                self._json(session.get_rollout(rollout_id))
            elif path.startswith("/api/frame/"):
                parts = path[len("/api/frame/") :].strip("/").split("/")
                if len(parts) != 2:
                    raise ValueError("expected /api/frame/<rollout_id>/<frame>")
                rollout_id, frame_text = parts
                frame_index = int(frame_text)
                view = self._query(parsed, "view", "closeup") or "closeup"
                data = session.render_frame(rollout_id, frame_index, view)
                self._send(
                    "image/jpeg",
                    data,
                    cache_control="private, max-age=3600",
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
        session: GraspViewerSession = self.server.session
        try:
            if path != "/api/rollout":
                self.send_error(404)
                return
            if self.headers.get_content_type() != "application/json":
                self._error("Content-Type must be application/json", 415)
                return
            length_text = self.headers.get("Content-Length", "0")
            try:
                length = int(length_text)
            except ValueError:
                raise ValueError("invalid Content-Length") from None
            if not 0 < length <= 65536:
                self._error("request body size out of range", 413)
                return
            raw = self.rfile.read(length)
            try:
                body = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"invalid JSON body: {exc}") from None
            self._json(session.run_rollout(body))
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            self._error(exc, 400)
        except Exception as exc:
            self._error(f"{type(exc).__name__}: {exc}", 500)


class GraspViewerServer(HTTPServer):
    """Single-threaded loopback server that owns one viewer session."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler] = GraspViewerHandler,
        *,
        session: GraspViewerSession,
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
    binary: str | Path | None = None,
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    session: GraspViewerSession | None = None,
    **session_kwargs: Any,
) -> GraspViewerServer:
    """Create the viewer session and bound loopback server on this thread."""
    if session is None:
        session = GraspViewerSession(run_dir, binary, **session_kwargs)
    try:
        return GraspViewerServer((host, port), GraspViewerHandler, session=session)
    except Exception:
        session.close()
        raise


def _raise_keyboard_interrupt(signum, frame):  # pragma: no cover - signal path
    raise KeyboardInterrupt


def serve(
    run_dir: str | Path,
    binary: str | Path | None = None,
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    **session_kwargs: Any,
) -> None:
    server = create_app(run_dir, binary, host=host, port=port, **session_kwargs)
    old_handler = None
    try:
        old_handler = signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)
    except (ValueError, OSError):
        old_handler = None
    print(f"GL45 Grasp Rollout Viewer running at http://{host}:{server.server_port}", flush=True)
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
        description="Loopback web UI for deterministic GL45 grasp policy rollouts.",
    )
    parser.add_argument("--run-dir", type=Path, required=True, help="Training run directory.")
    parser.add_argument(
        "--binary",
        type=Path,
        default=DEFAULT_BINARY,
        help=f"Path to the native grasp_rollout binary (default {DEFAULT_BINARY}).",
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Bind host (default {DEFAULT_HOST}).")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Port (default {DEFAULT_PORT}).")
    parser.add_argument(
        "--bank-npz",
        type=Path,
        default=None,
        help="Optional reset-bank .npz used when a split binary (e.g. test.bin) is absent.",
    )
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    try:
        serve(
            args.run_dir,
            args.binary,
            host=args.host,
            port=args.port,
            bank_npz=args.bank_npz,
        )
    except KeyboardInterrupt:
        pass
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
