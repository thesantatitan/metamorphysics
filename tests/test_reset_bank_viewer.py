"""Tests for the OpenArm reset bank comparison viewer (catalog, HTTP, EGL, FastSim)."""

from __future__ import annotations

import hashlib
import http.client
import json
import math
import threading
from pathlib import Path

import numpy as np
import pytest

from openarm_mmp.reset_bank import (
    FAMILIES,
    FINGER_HI,
    FINGER_LO,
    HB,
    HI_L,
    HI_R,
    INIT_SUBSTAGES,
    LO_L,
    LO_R,
    TABLE_Z,
    ResetBank,
    engaged_cap_pose,
)
from openarm_mmp.webapp.reset_bank_viewer import (
    CAMERA_NAMES,
    DEFAULT_BANK_PATH,
    DEFAULT_HOST,
    DEFAULT_PORT,
    BankSpec,
    ComparisonCatalog,
    ResetBankViewerHandler,
    ResetBankViewerServer,
    ResetBankViewerSession,
    build_parser,
    dumps_strict,
    parse_bank_args,
    parse_bank_spec,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
POPDESK_BANKS = (
    (
        Path.home() / "metamorphysics-mmp/work/reset_bank_init_4096/configs/reset_bank_init_4096.npz",
        "GPT-6.2-Sol",
        "c45323f3f9650e0ed21a9c4d340d1ad8739b640b4e86142fd6f858ce8ccf69a3",
    ),
    (
        Path.home() / "metamorphysics-mmp/work/reset_bank_init_4096_deepseek/configs/reset_bank_init_4096.npz",
        "DeepSeek-Ultrafast",
        "1e2776c98c19a805b6b3eadc38916fb9a48456fd78f9e7dfe042bbe8a6407959",
    ),
)


# ---------------------------------------------------------------------------
# Synthetic bank helpers
# ---------------------------------------------------------------------------


def make_synthetic_bank(
    path: Path,
    *,
    seed: int,
    init: int = 0,
    grasped: int = 0,
    unscrew: int = 0,
    init_substage_ids: tuple[int, ...] = (0, 1, 2),
    init_xy: list[tuple[float, float]] | None = None,
    x_offset: float = 0.0,
    y_offset: float = 0.0,
) -> Path:
    """Build a small valid-schema ResetBank artifact for catalog/API tests."""
    n = init + grasped + unscrew
    assert n > 0
    family_id = np.array([0] * init + [1] * grasped + [2] * unscrew, dtype=np.int32)
    substage_id = np.zeros(n, dtype=np.int32)
    for k in range(init):
        substage_id[k] = int(init_substage_ids[k % len(init_substage_ids)])
    for k in range(grasped):
        substage_id[init + k] = 0
    for k in range(unscrew):
        substage_id[init + grasped + k] = k % 2

    bottle_position = np.zeros((n, 3), dtype=np.float32)
    bottle_quat = np.zeros((n, 4), dtype=np.float32)
    bottle_quat[:, 3] = 1.0
    progress = np.zeros(n, dtype=np.float32)
    q16 = np.zeros((n, 16), dtype=np.float32)
    q16[:, 7] = 0.05
    q16[:, 15] = 0.036
    target = q16.copy()
    target[:, 7] = 0.045
    target[:, 15] = 0.042
    traj_s_right = np.full(n, np.nan, dtype=np.float32)
    traj_s_left = np.full(n, 0.5, dtype=np.float32)
    left_holding = np.zeros(n, dtype=bool)
    right_holding = np.zeros(n, dtype=bool)
    pen = np.full(n, 1e-5, dtype=np.float32)
    force = np.zeros(n, dtype=np.float32)
    tilt = np.zeros(n, dtype=np.float32)

    for k in range(init):
        x, y = init_xy[k] if init_xy is not None else (0.30 + 0.01 * k, -0.15 + 0.01 * k)
        bottle_position[k] = (x, y, TABLE_Z + HB)
        q16[k, 15] = 0.034 + 0.001 * k
    for k in range(grasped):
        i = init + k
        bottle_position[i] = (0.315 + 0.002 * k + x_offset, 0.005 + y_offset, 0.435)
        ang = math.radians(2.0 + k)
        bottle_quat[i] = (math.sin(ang / 2), 0.0, 0.0, math.cos(ang / 2))
        q16[i, 8] = 0.1 + 0.01 * k
        q16[i, 15] = 0.038
        traj_s_right[i] = 0.25 + 0.2 * k
        right_holding[i] = True
        force[i] = 2.5
        tilt[i] = 3.0
    for k in range(unscrew):
        i = init + grasped + k
        bottle_position[i] = (0.315 + 0.002 * k + x_offset, 0.005 + y_offset, 0.435)
        ang = math.radians(3.0 + k)
        bottle_quat[i] = (math.sin(ang / 2), 0.0, 0.0, math.cos(ang / 2))
        progress[i] = (k + 1) / (unscrew + 1)
        q16[i, 8] = 0.2 + 0.01 * k
        q16[i, 15] = 0.040
        traj_s_right[i] = 0.5 + 0.1 * k
        right_holding[i] = True
        left_holding[i] = (k % 2) == 1
        force[i] = 3.0
        tilt[i] = 4.0
    target[:, 15] = q16[:, 15] + 0.004

    q = np.zeros((n, 18), dtype=np.float32)
    q[:, 0:7] = q16[:, 0:7]
    q[:, 7] = q[:, 8] = q16[:, 7]
    q[:, 9:16] = q16[:, 8:15]
    q[:, 16] = q[:, 17] = q16[:, 15]

    cap_pos = np.zeros((n, 3), dtype=np.float32)
    cap_quat = np.zeros((n, 4), dtype=np.float32)
    thread = np.zeros((n, 3), dtype=np.float32)
    for i in range(n):
        cp, cq, angle = engaged_cap_pose(
            bottle_position[i].astype(np.float64),
            bottle_quat[i].astype(np.float64),
            float(progress[i]),
        )
        cap_pos[i] = cp.astype(np.float32)
        cap_quat[i] = cq.astype(np.float32)
        thread[i, 0] = angle

    arrays = {
        "family_id": family_id,
        "substage_id": substage_id,
        "bottle_pose": np.concatenate([bottle_position, bottle_quat], axis=1),
        "cap_unscrew_progress": progress,
        "q16": q16,
        "q": q,
        "target": target,
        "cap_pose": np.concatenate([cap_pos, cap_quat], axis=1),
        "thread": thread,
        "traj_s_right": traj_s_right,
        "traj_s_left": traj_s_left,
        "left_holding": left_holding,
        "right_holding": right_holding,
        "verify_penetration_m": pen,
        "verify_peak_force_n": force,
        "verify_tilt_deg": tilt,
        "verify_right_loaded": right_holding.copy(),
        "verify_left_loaded": left_holding.copy(),
    }
    metadata = {"schema_version": 1, "config": {"seed": seed}}
    ResetBank.from_arrays(arrays, metadata).save(path)
    return path


# ---------------------------------------------------------------------------
# CLI parsing & strict JSON
# ---------------------------------------------------------------------------


def test_parse_bank_spec_and_cli_parsing():
    spec = parse_bank_spec("GPT-6.2-Sol=configs/reset_bank_init_4096.npz")
    assert spec.label == "GPT-6.2-Sol"
    assert spec.path == Path("configs/reset_bank_init_4096.npz")

    bare = parse_bank_spec("configs/reset_bank.npz")
    assert bare.label == "reset_bank"
    assert bare.path == Path("configs/reset_bank.npz")

    for bad in ("", "   ", "=x.npz", "Label=", "Label=   "):
        with pytest.raises(ValueError):
            parse_bank_spec(bad)

    defaults = parse_bank_args(None)
    assert len(defaults) == 1
    assert defaults[0].path == Path(DEFAULT_BANK_PATH)
    assert defaults[0].label == "reset_bank_init_4096"

    specs = parse_bank_args(["A=a.npz", "A=b.npz", "B=c.npz"])
    assert [s.label for s in specs] == ["A", "A (2)", "B"]
    assert [s.path for s in specs] == [Path("a.npz"), Path("b.npz"), Path("c.npz")]

    parser = build_parser()
    parsed = parser.parse_args(
        [
            "--bank",
            "GPT-6.2-Sol=configs/reset_bank_init_4096.npz",
            "--bank",
            "DeepSeek-Ultrafast=/tmp/other.npz",
            "--port",
            "9123",
            "--host",
            "127.0.0.1",
            "--sim-lib",
            "/tmp/libopenarm_fast_sim.so",
        ]
    )
    assert parsed.port == 9123
    assert parsed.host == "127.0.0.1"
    assert parsed.sim_lib == Path("/tmp/libopenarm_fast_sim.so")
    assert [s.label for s in parse_bank_args(parsed.bank)] == ["GPT-6.2-Sol", "DeepSeek-Ultrafast"]

    empty = parser.parse_args([])
    assert empty.bank is None
    assert empty.port == DEFAULT_PORT == 8787
    assert empty.host == DEFAULT_HOST == "127.0.0.1"
    assert empty.sim_lib is None


def test_strict_json_never_emits_nan():
    payload = {
        "a": float("nan"),
        "b": [float("inf"), float("-inf"), np.float32("nan"), 1.5],
        "c": np.int32(4),
        "d": np.bool_(True),
        "e": {"x": np.float64("inf")},
        "f": np.array([1.0, np.nan], dtype=np.float32),
    }
    text = dumps_strict(payload)
    assert "NaN" not in text
    assert "Infinity" not in text
    parsed = json.loads(text)
    assert parsed["a"] is None
    assert parsed["b"] == [None, None, None, 1.5]
    assert parsed["c"] == 4
    assert parsed["d"] is True
    assert parsed["e"]["x"] is None
    assert parsed["f"] == [1.0, None]


# ---------------------------------------------------------------------------
# Catalog: multi-family, init-only, nearest match
# ---------------------------------------------------------------------------


def test_catalog_multi_family_index_summary_state(tmp_path):
    path = make_synthetic_bank(
        tmp_path / "multi.npz", seed=777, init=6, grasped=4, unscrew=4
    )
    catalog = ComparisonCatalog([BankSpec("Multi", path)])

    index_text = catalog.index_payload("0").decode("utf-8")
    assert "NaN" not in index_text and "Infinity" not in index_text
    index = json.loads(index_text)
    assert index["count"] == 14
    assert index["family_id"] == [0] * 6 + [1] * 4 + [2] * 4
    assert index["substage_id"] == [0, 1, 2, 0, 1, 2] + [0] * 4 + [0, 1, 0, 1]
    assert all(v is None for v in index["s_right"][:6])
    assert all(v is not None for v in index["s_right"][6:])
    assert all(v is not None for v in index["s_left"])
    assert len(index["bx"]) == len(index["by"]) == len(index["bz"]) == 14
    assert len(index["rjaw_mm"]) == len(index["ljaw_mm"]) == 14
    assert len(index["pen_mm"]) == len(index["force_n"]) == len(index["tilt"]) == 14
    assert len(index["progress"]) == 14

    summary = catalog.summary("0")
    assert summary["label"] == "Multi"
    assert summary["rows"] == 14
    assert summary["seed"] == 777
    assert summary["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert summary["sha256_prefix"] == summary["sha256"][:12]
    assert summary["families"] == {"init": 6, "grasped": 4, "unscrew-progress": 4}
    breakdown = {(x["family"], x["substage"]): x["count"] for x in summary["substage_breakdown"]}
    assert breakdown[("init", INIT_SUBSTAGES[0])] == 2
    assert breakdown[("init", INIT_SUBSTAGES[1])] == 2
    assert breakdown[("init", INIT_SUBSTAGES[2])] == 2
    assert breakdown[("grasped", "transport")] == 4
    assert breakdown[("unscrew-progress", "left_near_cap_open")] == 2
    assert breakdown[("unscrew-progress", "left_holding_cap")] == 2
    assert summary["bottle_x_mm"]["min"] is not None
    assert summary["bottle_x_mm"]["min"] <= summary["bottle_x_mm"]["max"]
    jaw = summary["right_jaw_mm"]
    assert jaw["min"] <= jaw["median"] <= jaw["max"]
    assert summary["right_holding_fraction"] == pytest.approx(8 / 14, abs=1e-3)
    assert summary["left_holding_fraction"] == pytest.approx(2 / 14, abs=1e-3)
    assert summary["verify_right_loaded_fraction"] == summary["right_holding_fraction"]
    assert summary["verify_left_loaded_fraction"] == summary["left_holding_fraction"]
    assert summary["verify_max_penetration_mm"] >= 0.0
    assert summary["verify_max_peak_force_n"] == 3.0
    assert summary["verify_max_tilt_deg"] == 4.0
    assert summary["per_family"]["init"]["count"] == 6
    assert summary["per_family"]["grasped"]["count"] == 4
    assert "NaN" not in dumps_strict(summary)

    # Resolve by id and label
    assert catalog.resolve("Multi").bank_id == "0"
    assert catalog.resolve("0").label == "Multi"
    with pytest.raises(KeyError):
        catalog.summary("missing")

    for i in (0, 3, 6, 10, 13):
        detail_text = dumps_strict(catalog.state_detail("Multi", i))
        assert "NaN" not in detail_text and "Infinity" not in detail_text
        detail = json.loads(detail_text)
        assert detail["bank"] == "0"
        assert detail["index"] == i
        assert detail["family"] in FAMILIES
        assert isinstance(detail["substage"], str)
        assert len(detail["arm_joint_and_gripper_positions"]) == 16
        assert len(detail["lo_l"]) == len(detail["hi_l"]) == 8
        assert len(detail["lo_r"]) == len(detail["hi_r"]) == 8
        assert detail["lo_l"][:7] == pytest.approx(LO_L.tolist())
        assert detail["hi_l"][:7] == pytest.approx(HI_L.tolist())
        assert detail["lo_r"][:7] == pytest.approx(LO_R.tolist())
        assert detail["hi_r"][:7] == pytest.approx(HI_R.tolist())
        assert detail["lo_l"][7] == pytest.approx(FINGER_LO)
        assert detail["hi_l"][7] == pytest.approx(FINGER_HI)
        assert detail["right_jaw_target_mm"] == pytest.approx(
            detail["arm_joint_and_gripper_positions"][15] * 1000.0 + 4.0, abs=1e-3
        )
        if i < 6:
            assert detail["traj_s_right"] is None
            assert detail["right_holding"] is False
            assert detail["cap_unscrew_progress"] == 0.0
        elif i < 10:
            assert detail["family"] == "grasped"
            assert detail["substage"] == "transport"
            assert detail["right_holding"] is True
            assert detail["traj_s_right"] is not None
        else:
            assert detail["family"] == "unscrew-progress"
            assert detail["substage"] in ("left_near_cap_open", "left_holding_cap")
            assert detail["cap_unscrew_progress"] > 0.0
            assert detail["axial_lift_mm"] > 0.0

    with pytest.raises(IndexError):
        catalog.state_detail("0", 14)
    with pytest.raises(IndexError):
        catalog.state_detail("0", -1)


def test_catalog_init_only_real_artifact():
    artifact = REPO_ROOT / "configs/reset_bank_init_4096.npz"
    assert artifact.is_file()
    catalog = ComparisonCatalog([BankSpec("GPT-6.2-Sol", artifact)])

    index = json.loads(catalog.index_payload("0"))
    assert index["count"] == 4096
    assert set(index["family_id"]) == {0}
    assert index["s_right"] == [None] * 4096

    summary = catalog.summary("GPT-6.2-Sol")
    assert summary["rows"] == 4096
    assert summary["families"] == {"init": 4096, "grasped": 0, "unscrew-progress": 0}
    breakdown = {(x["family"], x["substage"]): x["count"] for x in summary["substage_breakdown"]}
    assert breakdown[("init", "pre_grasp_approach")] == 2048
    assert breakdown[("init", "enveloping_closing")] == 2048
    assert breakdown[("init", "table_grasped")] == 0
    assert breakdown[("grasped", "transport")] == 0
    assert breakdown[("unscrew-progress", "left_near_cap_open")] == 0
    assert breakdown[("unscrew-progress", "left_holding_cap")] == 0
    assert summary["per_family"]["grasped"] == {"count": 0}
    assert summary["per_family"]["unscrew-progress"] == {"count": 0}
    assert summary["left_holding_fraction"] == 0.0
    assert summary["verify_max_peak_force_n"] == 0.0
    assert summary["seed"] == 20261230
    assert "NaN" not in dumps_strict(summary)

    detail = catalog.state_detail("0", 0)
    assert detail["family"] == "init"
    assert detail["substage"] in INIT_SUBSTAGES
    assert detail["traj_s_right"] is None
    assert "NaN" not in dumps_strict(detail)



def test_catalog_multi_bank_meta(tmp_path):
    p0 = make_synthetic_bank(tmp_path / "a.npz", seed=11, init=3)
    p1 = make_synthetic_bank(tmp_path / "b.npz", seed=22, init=4)
    p2 = make_synthetic_bank(tmp_path / "c.npz", seed=33, init=5)
    catalog = ComparisonCatalog(
        [BankSpec("Alpha", p0), BankSpec("Beta", p1), BankSpec("Gamma", p2)]
    )
    meta = catalog.meta()
    assert meta["default_mode"] == "compare"
    assert meta["default_left"] == "0"
    assert meta["default_right"] == "1"
    assert [b["label"] for b in meta["banks"]] == ["Alpha", "Beta", "Gamma"]
    assert meta["families"] == list(FAMILIES)
    assert meta["cameras"] == list(CAMERA_NAMES)
    assert "NaN" not in dumps_strict(meta)

    single = ComparisonCatalog([BankSpec("Solo", p0)]).meta()
    assert single["default_mode"] == "single"
    assert single["default_right"] is None

    with pytest.raises(FileNotFoundError):
        ComparisonCatalog([BankSpec("Missing", tmp_path / "nope.npz")])
    with pytest.raises(ValueError):
        ComparisonCatalog([])


def test_nearest_match_prefers_substage_and_position(tmp_path):
    bank_a = make_synthetic_bank(
        tmp_path / "a.npz",
        seed=101,
        init=3,
        grasped=1,
        unscrew=1,
        init_xy=[(0.30, -0.10), (0.31, -0.10), (0.32, -0.10)],
        x_offset=0.0,
        y_offset=0.0,
    )
    bank_b = make_synthetic_bank(
        tmp_path / "b.npz",
        seed=202,
        init=3,
        grasped=1,
        unscrew=1,
        init_xy=[(0.301, -0.10), (0.315, -0.10), (0.305, -0.10)],
        x_offset=0.285,
        y_offset=0.495,
    )
    catalog = ComparisonCatalog([BankSpec("A", bank_a), BankSpec("B", bank_b)])

    # Same substage candidates win: A#0 (sid 0, x=0.30) -> B#0 (sid 0, x=0.301) = 1 mm
    res = catalog.nearest_match("0", 0, "1", family="init", substage="all")
    assert res["found"] is True
    assert res["index_b"] == 0
    assert res["same_family"] is True and res["same_substage"] is True
    assert res["distance_mm"] == pytest.approx(1.0, abs=0.05)
    assert res["family_b"] == "init" and res["substage_b"] == "pre_grasp_approach"

    # A#1 (sid 1, x=0.31) -> B#1 (sid 1, x=0.315) = 5 mm
    res = catalog.nearest_match("0", 1, "1", family="init", substage="all")
    assert res["index_b"] == 1
    assert res["distance_mm"] == pytest.approx(5.0, abs=0.05)
    assert res["same_substage"] is True

    # A#2 (sid 2, x=0.32) -> B#2 (sid 2, x=0.305) = 15 mm
    res = catalog.nearest_match("0", 2, "1", family="init", substage="all")
    assert res["index_b"] == 2
    assert res["distance_mm"] == pytest.approx(15.0, abs=0.05)
    assert res["same_substage"] is True

    # Explicit substage filter restricts candidates to that substage id
    res = catalog.nearest_match("0", 1, "1", family="init", substage="1")
    assert res["index_b"] == 1 and res["same_substage"] is True

    # A#4 (unscrew at 0.315,0.005) filtered to init-only B: no same-substage
    # candidate, falls back to nearest bottle position among B's init rows.
    res = catalog.nearest_match("0", 4, "1", family="init", substage="all")
    assert res["found"] is True
    assert res["index_b"] == 1  # (0.315, -0.10) is closest of B's init rows
    assert res["same_substage"] is False
    assert res["same_family"] is False
    expected_mm = math.hypot(105.0, (0.435 - (TABLE_Z + HB)) * 1000.0)
    assert res["distance_mm"] == pytest.approx(expected_mm, abs=0.2)

    # Filter with no candidates reports found=False cleanly
    init_only = make_synthetic_bank(tmp_path / "init_only.npz", seed=303, init=3)
    catalog2 = ComparisonCatalog([BankSpec("A", bank_a), BankSpec("InitOnly", init_only)])
    res = catalog2.nearest_match("0", 0, "1", family="grasped", substage="all")
    assert res["found"] is False
    assert "filter" in res["reason"].lower()
    assert res["bank_b"] == "1" and res["index_a"] == 0
    assert "NaN" not in dumps_strict(res)

    with pytest.raises(IndexError):
        catalog.nearest_match("0", 99, "1")
    with pytest.raises(KeyError):
        catalog.nearest_match("0", 0, "missing")
    with pytest.raises(ValueError):
        catalog.nearest_match("0", 0, "1", family="bogus")
    with pytest.raises(ValueError):
        catalog.nearest_match("0", 0, "1", substage="not-an-int")


# ---------------------------------------------------------------------------
# Real EGL render + FastSim rollout + HTTP smoke on popdesk
# ---------------------------------------------------------------------------


def _real_bank_specs() -> list[BankSpec]:
    if all(path.is_file() for path, _, _ in POPDESK_BANKS):
        specs = []
        for path, label, expected_sha in POPDESK_BANKS:
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            assert actual == expected_sha, f"unexpected SHA-256 for {path}: {actual}"
            specs.append(BankSpec(label=label, path=path))
        return specs
    # Fallback for hosts without the popdesk artifacts: use repo banks.
    return [
        BankSpec("Repo-Init4096", REPO_ROOT / "configs/reset_bank_init_4096.npz"),
        BankSpec("Repo-Multi", REPO_ROOT / "configs/reset_bank.npz"),
    ]


def _http(port: int, method: str, path: str) -> tuple[int, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        conn.request(method, path)
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def test_real_banks_egl_render_rollout_and_http_smoke():
    specs = _real_bank_specs()
    assert len(specs) == 2
    session = ResetBankViewerSession(
        specs,
        render_cache_size=4,
        encode_cache_size=10,
        rollout_cache_size=2,
    )
    try:
        meta = session.catalog.meta()
        assert meta["default_mode"] == "compare"
        assert meta["default_left"] == "0" and meta["default_right"] == "1"
        assert [b["label"] for b in meta["banks"]] == [s.label for s in specs]
        assert "NaN" not in dumps_strict(meta)
        for b in meta["banks"]:
            assert b["sha256_prefix"] == b["sha256"][:12]
            assert b["seed"] is not None
            assert b["rows"] > 0

        for bid in ("0", "1"):
            text = session.catalog.index_payload(bid).decode("utf-8")
            assert "NaN" not in text and "Infinity" not in text
            payload = json.loads(text)
            assert payload["count"] == len(session.catalog.resolve(bid).bank)

        # Rollout frame before running a rollout must fail cleanly
        with pytest.raises(KeyError):
            session.render_rollout_frame("0", 0, 0, "all")

        # Every camera view renders real JPEG bytes for both banks
        for cam in CAMERA_NAMES:
            data = session.render_state("0", 0, cam)
            assert data[:2] == b"\xff\xd8" and len(data) > 2000
        data_b = session.render_state("1", 17, "all")
        assert data_b[:2] == b"\xff\xd8" and len(data_b) > 5000

        # Bounded LRU caches stay within configured limits
        for idx in range(8):
            assert session.render_state("0", idx, "overview")[:2] == b"\xff\xd8"
        sizes = session.cache_sizes()
        assert sizes["state_images"] <= 4
        assert sizes["encode"] <= 10

        # FastSim Stage 2 MIT +100ms rollout on both banks
        res0 = session.run_rollout("0", 7)
        assert res0["index"] == 7
        assert len(res0["frames"]) == 11
        assert [f["t_ms"] for f in res0["frames"]] == list(range(0, 101, 10))
        for frame in res0["frames"]:
            for key in ("tilt_deg", "pen_mm", "angle_rad"):
                assert math.isfinite(frame[key])
            assert all(math.isfinite(v) for v in frame["r_glass"] + frame["l_cap"])
        assert "NaN" not in dumps_strict(res0)

        res1 = session.run_rollout("1", 9)
        assert res1["index"] == 9 and len(res1["frames"]) == 11
        assert session.cache_sizes()["rollouts"] <= 2

        for bid, idx in (("0", 7), ("1", 9)):
            jpg = session.render_rollout_frame(bid, idx, 5, "all")
            assert jpg[:2] == b"\xff\xd8" and len(jpg) > 5000

        near = session.catalog.nearest_match("0", 0, "1", family="all", substage="all")
        assert near["found"] is True
        assert 0 <= near["index_b"] < len(session.catalog.resolve("1").bank)
        assert math.isfinite(near["distance_mm"]) and near["distance_mm"] >= 0.0

        # Single-threaded HTTP server smoke: EGL/FastSim stay on this thread,
        # the client thread issues requests while handle_request() runs here.
        server = ResetBankViewerServer(
            ("127.0.0.1", 0), ResetBankViewerHandler, session=session
        )
        server.timeout = 0.5
        port = server.server_port
        results: dict[str, object] = {}

        def client() -> None:
            try:
                st, html = _http(port, "GET", "/")
                assert st == 200 and b"Reset Bank Comparison Viewer" in html
                st, body = _http(port, "GET", "/api/meta")
                assert st == 200
                meta_http = json.loads(body)
                assert len(meta_http["banks"]) == 2
                st, body = _http(port, "GET", "/api/index?bank=0")
                assert st == 200 and "NaN" not in body.decode()
                assert json.loads(body)["count"] == meta_http["banks"][0]["rows"]
                st, body = _http(port, "GET", "/api/summary?bank=1")
                assert st == 200 and "NaN" not in body.decode()
                assert json.loads(body)["id"] == "1"
                st, body = _http(port, "GET", "/api/state?bank=0&idx=0")
                assert st == 200 and "NaN" not in body.decode()
                assert json.loads(body)["index"] == 0
                st, body = _http(
                    port,
                    "GET",
                    "/api/nearest?bank_a=0&idx=0&bank_b=1&family=all&substage=all",
                )
                assert st == 200 and "NaN" not in body.decode()
                assert json.loads(body)["found"] is True
                st, body = _http(port, "GET", "/api/render?bank=0&idx=0&cam=all")
                assert st == 200 and body[:2] == b"\xff\xd8"
                st, body = _http(port, "POST", "/api/rollout?bank=0&idx=5")
                assert st == 200 and "NaN" not in body.decode()
                assert len(json.loads(body)["frames"]) == 11
                st, body = _http(
                    port,
                    "GET",
                    "/api/rollout_frame?bank=0&idx=5&frame=3&cam=overview",
                )
                assert st == 200 and body[:2] == b"\xff\xd8"
                for bad_path in (
                    "/api/state?bank=99&idx=0",
                    "/api/state?bank=0&idx=999999",
                    "/api/render?bank=0&idx=0&cam=nope",
                    "/api/state?bank=0",
                    "/api/rollout_frame?bank=0&idx=5&frame=99&cam=all",
                ):
                    st, _ = _http(port, "GET", bad_path)
                    assert st == 400, (bad_path, st)
                st, _ = _http(port, "GET", "/api/nope")
                assert st == 404
                st, _ = _http(port, "POST", "/api/nope")
                assert st == 404
                results["ok"] = True
            except BaseException as exc:  # pragma: no cover - surfaced below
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
        assert session.sim is None and session.rig is None
        with pytest.raises(RuntimeError):
            session.render_state("0", 0, "all")
        session.close()  # idempotent
    finally:
        session.close()
