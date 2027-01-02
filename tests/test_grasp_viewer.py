"""Tests for the GL45 grasp rollout web UI service (no GPU/EGL required)."""

from __future__ import annotations

import hashlib
import http.client
import json
import math
import os
import stat
import struct
import sys
import threading
from pathlib import Path

import pytest

from openarm_mmp.webapp.grasp_viewer import (
    CHECKPOINT_MAGIC,
    ROW_BYTES,
    BankCatalog,
    CheckpointCatalog,
    FrameRenderer,
    GraspViewerSession,
    NativeBackend,
    build_parser,
    build_rollout_record,
    create_app,
    dumps_strict,
    parse_checkpoint_bytes,
    parse_checkpoint_kind,
    parse_substage,
    read_latest_metrics,
    to_jsonable,
)


# ---------------------------------------------------------------------------
# Synthetic run directory / native binary
# ---------------------------------------------------------------------------


def make_checkpoint(
    path: Path,
    *,
    iteration: int = 700,
    obs: int = 64,
    act: int = 8,
    width: int = 128,
    params: int = 64,
    fill: float = 0.0,
) -> bytes:
    header = struct.pack(
        "<7I2fd",
        CHECKPOINT_MAGIC,
        1,
        iteration,
        obs,
        act,
        width,
        params,
        0.0,
        0.0001,
        1234.0,
    )
    payload = struct.pack("<f", fill) * (3 * params + 3 * obs)
    data = header + payload
    path.write_bytes(data)
    return data


def make_row(substage: int, marker: float = 0.0) -> bytes:
    values = [marker] + [0.0] * 50 + [float(substage)]
    assert len(values) == 52
    row = struct.pack("<52f", *values)
    assert len(row) == ROW_BYTES
    return row


def make_run_dir(
    root: Path,
    *,
    split_ids: dict[str, list[int]] | None = None,
    substages: dict[int, int] | None = None,
    with_bins: bool = True,
) -> Path:
    run_dir = root / "run"
    run_dir.mkdir(parents=True)
    split_ids = split_ids or {
        "train": [10, 11, 12, 13],
        "val": [20, 21, 22, 23],
        "test": [30, 31, 32, 33],
    }
    substages = substages or {i: (idx % 2) for split in split_ids.values() for idx, i in enumerate(split)}
    (run_dir / "split.json").write_text(json.dumps(split_ids))
    (run_dir / "config.json").write_text(
        json.dumps(
            {
                "bank_sha256": "synthetic",
                "splits": {k: len(v) for k, v in split_ids.items()},
                "observation_dim": 64,
                "actions": 8,
                "hidden": [128, 128],
                "horizon": 200,
            }
        )
    )
    for split, ids in split_ids.items():
        if with_bins:
            (run_dir / f"{split}.bin").write_bytes(
                b"".join(make_row(substages[i], marker=float(i)) for i in ids)
            )
    (run_dir / "metrics.jsonl").write_text(
        json.dumps({"iteration": 690, "val/balanced_success": 0.1}) + "\n"
        + "not json\n"
        + json.dumps(
            {
                "iteration": 700,
                "train_approach/success_rate": 0.25,
                "train_enveloping/success_rate": 0.5,
                "val/balanced_success": 0.375,
            }
        )
        + "\n"
    )
    make_checkpoint(run_dir / "best.gl45", iteration=700, fill=1.0)
    make_checkpoint(run_dir / "latest.gl45", iteration=800, fill=2.0)
    return run_dir


def write_fake_binary(path: Path) -> Path:
    script = f"""#!{sys.executable}
import argparse, json, struct, sys

p = argparse.ArgumentParser()
p.add_argument("--bank", required=True)
p.add_argument("--checkpoint", required=True)
p.add_argument("--out", required=True)
p.add_argument("--seed", default="17")
p.add_argument("--max-steps", default="200")
a = p.parse_args()

raw = open(a.bank, "rb").read()
rows = len(raw) // 208
ckpt = open(a.checkpoint, "rb").read()
magic, version, iteration, obs, act, width, params, lr0, lr1, count = struct.unpack_from("<7I2fd", ckpt, 0)

def frame(step, *, done=False, success=False, unsafe=False, timeout=False, hold=0, peak=0.0, depth=0.0, tilt=0.0, stage=0):
    return {{
        "step": step,
        "t_ms": step * 10.0,
        "done": done,
        "success": success,
        "unsafe": unsafe,
        "timeout": timeout,
        "bilateral": done and success,
        "hold_ticks": hold,
        "hold_ms": hold * 2.0,
        "longest_hold_ms": hold * 2.0,
        "hold_progress": hold / 250.0,
        "peak_force_n": peak,
        "depth_mm": depth,
        "tilt_deg": tilt,
        "stage": stage,
        "action": [0.0] * 8,
        "q16": [0.0] * 16,
        "target16": [0.0] * 16,
        "bottle_pose": [0.3, -0.05, 0.4, 0.0, 0.0, 0.0, 1.0],
        "cap_pose": [0.3, -0.05, 0.45, 0.0, 0.0, 0.0, 1.0],
        "forces": [0.0] * 8,
        "pad_vectors": [0.0] * 12,
        "pad_force_n": [0.0, 0.0, peak, peak],
        "diagnostics": [0.0] * 6,
        "thread": [0.0, 0.0, 0.0],
        "q18": [0.0] * 18,
        "table_z": 0.297948,
        "current_peak_force_n": peak,
        "current_depth_mm": depth,
    }}

rollouts = []
for i in range(rows):
    substage = int(round(struct.unpack_from("<f", raw, i * 208 + 51 * 4)[0]))
    if i % 2 == 1:
        frames = [
            frame(0, stage=substage),
            frame(5, done=True, unsafe=True, hold=0, peak=21.5, depth=1.9, tilt=26.0, stage=substage),
        ]
        rollouts.append({{
            "index": i,
            "result": "unsafe",
            "success": False,
            "unsafe": True,
            "timeout": False,
            "done": True,
            "steps": 5,
            "time_ms": 50.0,
            "peak_force_n": 21.5,
            "peak_depth_mm": 1.9,
            "final_hold_ms": 0.0,
            "longest_hold_ms": 0.0,
            "final_hold_progress": 0.0,
            "final_tilt_deg": 26.0,
            "bilateral": False,
            "substage": substage,
            "frame_count": 2,
            "frames": frames,
        }})
    else:
        frames = [
            frame(0, stage=substage),
            frame(50, done=True, success=True, hold=250, peak=3.2, depth=0.2, tilt=1.0, stage=substage),
        ]
        rollouts.append({{
            "index": i,
            "result": "success",
            "success": True,
            "unsafe": False,
            "timeout": False,
            "done": True,
            "steps": 50,
            "time_ms": 500.0,
            "peak_force_n": 3.2,
            "peak_depth_mm": 0.2,
            "final_hold_ms": 500.0,
            "longest_hold_ms": 500.0,
            "final_hold_progress": 1.0,
            "final_tilt_deg": 1.0,
            "bilateral": True,
            "substage": substage,
            "frame_count": 2,
            "frames": frames,
        }})

out = {{
    "schema": "grasp-rollout/v1",
    "checkpoint": {{
        "path": a.checkpoint,
        "magic": magic,
        "version": version,
        "iteration": iteration,
        "obs_dim": obs,
        "act_dim": act,
        "width": width,
        "params": params,
        "step_lr": [lr0, lr1],
        "normalizer_count": count,
    }},
    "run": {{
        "bank": a.bank,
        "rows": rows,
        "seed": int(a.seed),
        "max_steps": int(a.max_steps),
        "horizon_steps": 200,
        "horizon_ms": 2000,
        "dt_ms": 2,
        "ticks_per_step": 5,
        "precision": "bf16",
        "deterministic": True,
        "normalizer_frozen": True,
        "action_mode": "mean",
        "stage": 2,
        "mode": "MIT",
    }},
    "rollouts": rollouts,
    "aggregate": {{
        "episodes": rows,
        "successes": sum(1 for i in range(rows) if i % 2 == 0),
        "unsafe": sum(1 for i in range(rows) if i % 2 == 1),
        "timeouts": 0,
        "incomplete": 0,
    }},
}}
open(a.out, "w").write(json.dumps(out))
"""
    path.write_text(script)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


class FakeRenderer:
    def __init__(self):
        self.calls: list[tuple[int, str]] = []
        self.closed = False

    def render(self, frame, view):
        self.calls.append((int(frame.get("step", -1)), view))
        return b"\xff\xd8\xff\xd9fake-jpeg"

    def close(self):
        self.closed = True


def dir_snapshot(root: Path) -> dict[str, tuple[int, int, str]]:
    out = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            data = path.read_bytes()
            out[str(path.relative_to(root))] = (
                len(data),
                path.stat().st_mtime_ns,
                hashlib.sha256(data).hexdigest(),
            )
    return out


def http_request(port: int, method: str, path: str, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        res = conn.getresponse()
        data = res.read()
        return res.status, dict(res.getheaders()), data
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Pure parsing, selection and pinning
# ---------------------------------------------------------------------------


def test_parse_substage_checkpoint_and_strict_json():
    assert parse_substage("approach") == 0
    assert parse_substage("pre_grasp_approach") == 0
    assert parse_substage("enveloping") == 1
    assert parse_substage(1) == 1
    for bad in ("grasp", 2, True, None, "enveloping_closed"):
        with pytest.raises(ValueError):
            parse_substage(bad)
    assert parse_checkpoint_kind("BEST") == "best"
    assert parse_checkpoint_kind("latest") == "latest"
    with pytest.raises(ValueError):
        parse_checkpoint_kind("middle")

    text = dumps_strict({"a": float("nan"), "b": [float("inf"), 1.5], "c": Path("/tmp/x")})
    assert "NaN" not in text and "Infinity" not in text
    assert json.loads(text) == {"a": None, "b": [None, 1.5], "c": "/tmp/x"}
    assert to_jsonable({"x": float("-inf")}) == {"x": None}


def test_checkpoint_header_validation_and_pinning(tmp_path):
    path = tmp_path / "best.gl45"
    data = make_checkpoint(path, iteration=700, params=64, fill=1.0)
    info = parse_checkpoint_bytes(data, path)
    assert info["iteration"] == 700
    assert info["obs_dim"] == 64 and info["act_dim"] == 8 and info["width"] == 128
    assert info["params"] == 64
    assert info["sha256"] == hashlib.sha256(data).hexdigest()

    with pytest.raises(ValueError):
        parse_checkpoint_bytes(b"short")
    bad_magic = bytearray(data)
    bad_magic[0] ^= 0xFF
    with pytest.raises(ValueError, match="magic"):
        parse_checkpoint_bytes(bytes(bad_magic))
    with pytest.raises(ValueError, match="size"):
        parse_checkpoint_bytes(data + b"x")

    run_dir = make_run_dir(tmp_path)
    catalog = CheckpointCatalog(run_dir, json.loads((run_dir / "config.json").read_text()))
    best = catalog.info("best")
    assert best["available"] and best["iteration"] == 700
    latest = catalog.info("latest")
    assert latest["available"] and latest["iteration"] == 800

    pinned_first = catalog.pin("latest", tmp_path / "pins")
    pinned_bytes = Path(pinned_first["pinned_path"]).read_bytes()
    assert pinned_first["pinned"] is True
    assert pinned_first["iteration"] == 800
    assert pinned_bytes == (run_dir / "latest.gl45").read_bytes()

    # Replacing the live checkpoint must not alter an earlier pinned snapshot.
    make_checkpoint(run_dir / "latest.gl45", iteration=999, params=64, fill=3.0)
    pinned_second = catalog.pin("latest", tmp_path / "pins")
    assert pinned_second["iteration"] == 999
    assert Path(pinned_first["pinned_path"]).read_bytes() == pinned_bytes
    assert Path(pinned_second["pinned_path"]).read_bytes() == (run_dir / "latest.gl45").read_bytes()
    assert pinned_second["pinned_path"] != pinned_first["pinned_path"]


def test_bank_catalog_exact_random_and_substage_filter(tmp_path):
    run_dir = make_run_dir(tmp_path)
    split_ids = json.loads((run_dir / "split.json").read_text())
    catalog = BankCatalog(run_dir, split_ids)
    assert catalog.counts("val") == {
        "count": 4,
        "approach": 2,
        "enveloping": 2,
        "available": True,
    }
    assert catalog.ids_for("val", 0) == [20, 22]
    assert catalog.ids_for("val", 1) == [21, 23]

    ids, rows = catalog.select("val", 0, reset_id=20)
    assert ids == [20] and len(rows) == 1 and len(rows[0]) == ROW_BYTES
    with pytest.raises(ValueError, match="enveloping"):
        catalog.select("val", 0, reset_id=21)
    with pytest.raises(ValueError, match="not in split"):
        catalog.select("val", 0, reset_id=10)

    import random

    ids, rows = catalog.select("val", 0, count=2, rng=random.Random(7))
    assert sorted(ids) == [20, 22]
    assert len(rows) == 2
    with pytest.raises(ValueError, match="only 2"):
        catalog.select("val", 0, count=3)
    with pytest.raises(ValueError):
        catalog.select("missing", 0, reset_id=1)


def test_read_latest_metrics_and_build_record_validation(tmp_path):
    run_dir = make_run_dir(tmp_path)
    metrics = read_latest_metrics(run_dir)
    assert metrics["available"] is True
    assert metrics["iteration"] == 700
    assert metrics["metrics"]["val/balanced_success"] == 0.375
    with (run_dir / "metrics.jsonl").open("a") as stream:
        stream.write('\n{"iteration":710}\n')
    latest = read_latest_metrics(run_dir)
    assert latest["iteration"] == 710
    assert latest["validation"] == {"iteration": 700, "balanced_success": 0.375}

    batch = {
        "batch_id": "b1",
        "checkpoint": {"kind": "best", "iteration": 700, "sha256": "abc", "pinned": True},
        "split": "val",
        "substage": "approach",
        "substage_id": 0,
        "reset_ids": [20],
        "native": {"run": {"rows": 1}},
    }
    native = {
        "index": 0,
        "result": "success",
        "substage": 0,
        "frames": [{"step": 0, "t_ms": 0.0}],
    }
    record = build_rollout_record(batch, native, 0, "r1")
    assert record["substage"] == "approach"
    assert record["reset_id"] == 20
    assert record["checkpoint"]["pinned"] is True
    assert record["frame_count"] == 1
    with pytest.raises(RuntimeError, match="substage"):
        build_rollout_record(batch, {**native, "substage": 1}, 0, "r2")
    with pytest.raises(RuntimeError, match="frames"):
        build_rollout_record(batch, {**native, "frames": []}, 0, "r3")


def test_closeup_camera_pose_frames_bottle():
    np = pytest.importorskip("numpy")
    renderer = FrameRenderer()
    renderer._np = np
    bottle = np.array([0.35, -0.08, 0.39, 0.0, 0.0, 0.0, 1.0])
    pose = renderer._closeup_pose(bottle)
    assert pose.shape == (4, 4)
    eye = pose[:3, 3]
    forward = pose[:3, 2]
    target = bottle[:3] + np.array([0.0, 0.0, 0.005])
    expected = (target - eye) / np.linalg.norm(target - eye)
    assert np.allclose(forward, expected, atol=1e-9)
    assert np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-9)
    assert 0.15 < np.linalg.norm(eye - bottle[:3]) < 0.40


def test_frame_renderer_uses_overview_camera_override_for_closeup():
    np = pytest.importorskip("numpy")

    class FakeRotation:
        @staticmethod
        def from_quat(_q):
            class Rotation:
                def as_matrix(self):
                    return np.eye(3)

            return Rotation()

    class FakeFK:
        def __call__(self, q):
            assert len(q) == 16
            return {"world": np.eye(4), "left_link7": np.eye(4)}

    class FakeRig:
        def __init__(self):
            self.calls = []

        def render(self, poses, *, cameras=None, aux=True, camera_overrides=None):
            self.calls.append((list(cameras), dict(camera_overrides or {})))

            class Result:
                rgb = np.zeros((4, 4, 3), dtype=np.uint8)

            return {name: Result() for name in cameras}

        def close(self):
            pass

    class FakeCv2:
        COLOR_RGB2BGR = 0
        IMWRITE_JPEG_QUALITY = 1

        @staticmethod
        def cvtColor(rgb, _code):
            return rgb

        @staticmethod
        def imencode(_ext, _img, _params):
            class Encoded:
                def tobytes(self):
                    return b"jpeg-bytes"

            return True, Encoded()

    renderer = FrameRenderer()
    renderer._np = np
    renderer._cv2 = FakeCv2
    renderer._Rotation = FakeRotation
    renderer.fk = FakeFK()
    renderer.rig = FakeRig()
    renderer.bundle = type("Bundle", (), {"table_top_z_m": 0.335})()
    frame = {
        "q16": [0.0] * 16,
        "bottle_pose": [0.35, -0.08, 0.39, 0.0, 0.0, 0.0, 1.0],
        "cap_pose": [0.35, -0.08, 0.43, 0.0, 0.0, 0.0, 1.0],
        "table_z": 0.297948,
    }
    assert renderer.render(frame, "closeup") == b"jpeg-bytes"
    cameras, overrides = renderer.rig.calls[-1]
    assert cameras == ["overview"]
    assert "overview" in overrides and overrides["overview"].shape == (4, 4)

    assert renderer.render(frame, "overview") == b"jpeg-bytes"
    cameras, overrides = renderer.rig.calls[-1]
    assert cameras == ["overview"] and overrides == {}

    assert renderer.render(frame, "right_wrist") == b"jpeg-bytes"
    cameras, overrides = renderer.rig.calls[-1]
    assert cameras == ["right_wrist_cam"] and overrides == {}


def test_static_viewer_asset_is_self_contained_and_has_required_controls():
    html = Path(__file__).resolve().parents[1].joinpath(
        "python/openarm_mmp/webapp/static/grasp_viewer.html"
    ).read_text(encoding="utf-8")
    for token in (
        "Grip close-up",
        "Overview",
        "Right wrist",
        'id="play-btn"',
        'id="scrubber"',
        'id="force-chart"',
        'id="hold-chart"',
        'id="checkpoint-seg"',
        'id="substage"',
        'id="split"',
        'id="reset-id"',
        'id="count"',
    ):
        assert token in html
    assert "http://" not in html and "https://" not in html
    assert "<script src=" not in html and "<link rel=\"stylesheet\"" not in html


def test_cli_parser_defaults():
    parser = build_parser()
    parsed = parser.parse_args(["--run-dir", "/tmp/run"])
    assert parsed.run_dir == Path("/tmp/run")
    assert parsed.port == 8791
    assert parsed.host == "127.0.0.1"
    assert parsed.binary.name == "grasp_rollout"
    parsed = parser.parse_args(
        ["--run-dir", "/tmp/run", "--binary", "/tmp/grasp_rollout", "--port", "9999"]
    )
    assert parsed.binary == Path("/tmp/grasp_rollout")
    assert parsed.port == 9999


# ---------------------------------------------------------------------------
# HTTP end-to-end with fake native binary + fake renderer
# ---------------------------------------------------------------------------


def test_http_service_end_to_end_and_read_only_run_dir(tmp_path):
    run_dir = make_run_dir(tmp_path)
    binary = write_fake_binary(tmp_path / "fake_grasp_rollout")
    renderer = FakeRenderer()
    session = GraspViewerSession(
        run_dir,
        binary,
        renderer=renderer,
        temp_root=tmp_path / "viewer-temp",
        native_timeout=30,
    )
    server = create_app(run_dir, binary, port=0, session=session)
    before = dir_snapshot(run_dir)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        port = server.server_port

        status, headers, body = http_request(port, "GET", "/")
        assert status == 200
        assert "GL45 Grasp Rollouts" in body.decode("utf-8")
        assert headers["Content-Type"].startswith("text/html")

        status, _, body = http_request(port, "GET", "/api/health")
        assert status == 200 and json.loads(body) == {"ok": True}

        status, _, body = http_request(port, "GET", "/api/meta")
        assert status == 200
        meta = json.loads(body)
        assert meta["binary_available"] is True
        assert meta["checkpoints"]["best"]["iteration"] == 700
        assert meta["checkpoints"]["latest"]["iteration"] == 800
        assert meta["splits"]["val"]["approach"] == 2
        assert meta["splits"]["val"]["enveloping"] == 2
        assert meta["latest_metrics"]["iteration"] == 700
        assert meta["default_view"] == "closeup"

        status, _, body = http_request(port, "GET", "/api/ids?split=val&substage=approach")
        assert status == 200
        ids = json.loads(body)
        assert ids["count"] == 2 and ids["ids"] == [20, 22]

        # Exact reset, pinned checkpoint, actual subprocess invocation.
        request_body = json.dumps(
            {"checkpoint": "best", "split": "val", "substage": "approach", "reset_id": 20}
        )
        status, _, body = http_request(
            port,
            "POST",
            "/api/rollout",
            body=request_body,
            headers={"Content-Type": "application/json"},
        )
        assert status == 200, body
        batch = json.loads(body)
        assert batch["reset_ids"] == [20]
        assert batch["checkpoint"]["kind"] == "best"
        assert batch["checkpoint"]["iteration"] == 700
        assert batch["checkpoint"]["pinned"] is True
        assert batch["substage"] == "approach"
        assert not list((tmp_path / "viewer-temp").iterdir())
        assert len(batch["rollouts"]) == 1
        summary = batch["rollouts"][0]
        assert summary["reset_id"] == 20
        assert summary["result"] == "success"
        assert summary["success"] is True
        rid = summary["id"]

        status, _, body = http_request(port, "GET", f"/api/rollout/{rid}")
        assert status == 200
        record = json.loads(body)
        assert record["reset_id"] == 20
        assert record["result"] == "success"
        assert record["checkpoint"]["iteration"] == 700
        assert record["checkpoint"]["sha256"]
        assert record["frame_count"] == 2
        assert [f["step"] for f in record["frames"]] == [0, 50]
        assert record["frames"][1]["hold_ms"] == 500.0

        status, headers, body = http_request(port, "GET", f"/api/frame/{rid}/1?view=closeup")
        assert status == 200
        assert headers["Content-Type"] == "image/jpeg"
        assert body == b"\xff\xd8\xff\xd9fake-jpeg"
        assert renderer.calls[-1] == (50, "closeup")

        status, headers, body = http_request(port, "GET", f"/api/frame/{rid}/0?view=overview")
        assert status == 200 and headers["Content-Type"] == "image/jpeg"
        assert renderer.calls[-1] == (0, "overview")

        # Random batch of two approach resets, one native invocation.
        request_body = json.dumps(
            {
                "checkpoint": "latest",
                "split": "val",
                "substage": "approach",
                "count": 2,
                "selection_seed": 7,
            }
        )
        status, _, body = http_request(
            port,
            "POST",
            "/api/rollout",
            body=request_body,
            headers={"Content-Type": "application/json"},
        )
        assert status == 200, body
        batch = json.loads(body)
        assert sorted(batch["reset_ids"]) == [20, 22]
        assert batch["checkpoint"]["iteration"] == 800
        assert len(batch["rollouts"]) == 2
        assert {r["reset_id"] for r in batch["rollouts"]} == {20, 22}
        assert {r["result"] for r in batch["rollouts"]} == {"success", "unsafe"}

        # Validation errors.
        bad = json.dumps({"checkpoint": "best", "split": "val", "substage": "approach", "reset_id": 21})
        status, _, body = http_request(
            port,
            "POST",
            "/api/rollout",
            body=bad,
            headers={"Content-Type": "application/json"},
        )
        assert status == 400
        assert "enveloping" in json.loads(body)["error"]

        status, _, body = http_request(
            port,
            "POST",
            "/api/rollout",
            body=json.dumps({"checkpoint": "best", "split": "val", "substage": "approach"}),
            headers={"Content-Type": "text/plain"},
        )
        assert status == 415
        assert "application/json" in json.loads(body)["error"]

        status, _, _ = http_request(
            port,
            "GET",
            f"/api/frame/{rid}/99?view=closeup",
        )
        assert status == 400
        status, _, _ = http_request(
            port,
            "GET",
            f"/api/frame/{rid}/0?view=sideways",
        )
        assert status == 400
        status, _, _ = http_request(port, "GET", "/api/rollout/nope")
        assert status == 400
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()

    after = dir_snapshot(run_dir)
    assert before == after, "viewer must not modify the training run directory"
    assert renderer.closed is True


def test_http_invalid_json_and_missing_checkpoint(tmp_path):
    run_dir = make_run_dir(tmp_path)
    (run_dir / "latest.gl45").unlink()
    binary = write_fake_binary(tmp_path / "fake_grasp_rollout")
    session = GraspViewerSession(
        run_dir, binary, renderer=FakeRenderer(), temp_root=tmp_path / "viewer-temp"
    )
    server = create_app(run_dir, binary, port=0, session=session)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        port = server.server_port
        status, _, body = http_request(port, "GET", "/api/meta")
        meta = json.loads(body)
        assert status == 200
        assert meta["checkpoints"]["best"]["available"] is True
        assert meta["checkpoints"]["latest"]["available"] is False

        status, _, body = http_request(
            port,
            "POST",
            "/api/rollout",
            body="{not-json",
            headers={"Content-Type": "application/json"},
        )
        assert status == 400
        assert "invalid JSON" in json.loads(body)["error"]

        status, _, body = http_request(
            port,
            "POST",
            "/api/rollout",
            body=json.dumps({"checkpoint": "latest", "split": "val", "substage": "approach"}),
            headers={"Content-Type": "application/json"},
        )
        assert status == 400
        assert "latest checkpoint is not available" in json.loads(body)["error"]
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()
