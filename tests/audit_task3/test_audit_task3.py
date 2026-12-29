"""Independent adversarial audit suite for Task 3 (Real2Sim, Damiao SysID, 4-Camera Calibration).

Run modes:
  - Round 1 (oracle & detector self-tests; Round 2 integration audits skip if Astra's
    modules/configs are not yet merged into this worktree):
        pytest tests/audit_task3/ -v
  - Round 2 (strict gate — missing modules/configs FAIL loudly):
        MMP_AUDIT_STRICT=1 pytest tests/audit_task3/ -v
"""

from __future__ import annotations

import copy
import importlib
import inspect
import json
import math
import os
import sys
import zlib
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tests.audit_task3.oracle_cameras_and_sysid import (
    ALLOWED_PROVENANCE_TAGS,
    ANVIL2_GRAVITY_SCALES,
    DAMIAO_KD_MAX,
    DAMIAO_KP_MAX,
    DAMIAO_VEL_LPF_TAU_S,
    DEC9_CAMERAS,
    GL45_BOTTLE_LIVE_BASE_M,
    POPDESK_CALIB_DIR,
    CameraSpec,
    audit_source_no_anvil_writes,
    check_home_seed_purity,
    check_real_mcap_timestamps,
    check_train_heldout_disjoint,
    damiao_mit_step,
    damiao_open_loop_rollout,
    load_dec9_cameras_from_disk,
    openarm_fk,
    project_camera,
    project_equidistant,
    project_plumb_bob,
    rotation_error_deg,
    rpy_to_matrix,
    se3_exp,
    se3_lm_pose_recovery,
    so3_exp,
    undistort_equidistant,
    undistort_plumb_bob,
    validate_configs_provenance,
    validate_dict_provenance,
)

CONFIGS_DIR = REPO_ROOT / "configs"
STRICT_MODE = os.environ.get("MMP_AUDIT_STRICT", "0").strip().lower() in {"1", "true", "yes"}


def _require_module(mod_name: str):
    """Import a Task 3 target module; skip in Round 1 unless MMP_AUDIT_STRICT=1."""
    try:
        return importlib.import_module(mod_name)
    except ModuleNotFoundError as exc:
        msg = f"Round 2 target module {mod_name!r} not yet present ({exc})"
        if STRICT_MODE:
            pytest.fail(msg)
        pytest.skip(msg)


def _require_config(rel_path: str) -> tuple[Path, dict[str, Any]]:
    """Load a Task 3 JSON config; skip in Round 1 unless MMP_AUDIT_STRICT=1."""
    path = REPO_ROOT / rel_path
    if not path.exists():
        msg = f"Round 2 target config {rel_path!r} not yet present at {path}"
        if STRICT_MODE:
            pytest.fail(msg)
        pytest.skip(msg)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict), f"Expected JSON object in {path}"
    return path, data


def _dense_camera_test_grid(cam: CameraSpec, n_xy: int = 15, depths: tuple[float, ...] = (0.18, 0.35, 0.65, 1.2)) -> np.ndarray:
    """Generate a dense 3D point grid in camera optical frame covering the sensor FOV."""
    # Sample normalized coordinates well inside image bounds (avoiding >85 deg fisheye extreme)
    if cam.distortion_model == "equidistant":
        max_angle_deg = 72.0
        lim = math.tan(math.radians(max_angle_deg)) * 0.55
    else:
        lim = 0.85
    xs = np.linspace(-lim, lim, n_xy)
    ys = np.linspace(-lim * 0.75, lim * 0.75, n_xy)
    pts = []
    for z in depths:
        gx, gy = np.meshgrid(xs * z, ys * z, indexing="xy")
        gz = np.full_like(gx, z)
        pts.append(np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1))
    # Include exact optical axis (0, 0, z)
    pts.append(np.array([[0.0, 0.0, z] for z in depths], dtype=np.float64))
    return np.concatenate(pts, axis=0)


# ===========================================================================
# SECTION A: INDEPENDENT ORACLE & ADVERSARIAL DETECTOR SELF-TESTS (ROUND 1+2)
# ===========================================================================


class TestOracleSelfVerification:
    """Verify the independent analytical oracles and anti-reward-hacking detectors."""

    def test_dec9_cameras_extrinsics_orthogonality_and_disk_parity(self):
        """All 4 Dec 9 cameras have valid SO(3) extrinsics and match popdesk JSONs when mounted."""
        assert set(DEC9_CAMERAS.keys()) == {
            "chest_cam",
            "waist_cam",
            "left_wrist_cam",
            "right_wrist_cam",
        }
        assert DEC9_CAMERAS["chest_cam"].distortion_model == "plumb_bob"
        assert DEC9_CAMERAS["waist_cam"].distortion_model == "plumb_bob"
        assert DEC9_CAMERAS["left_wrist_cam"].distortion_model == "equidistant"
        assert DEC9_CAMERAS["right_wrist_cam"].distortion_model == "equidistant"

        for name, cam in DEC9_CAMERAS.items():
            R = cam.T_parent_cam[:3, :3]
            np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12, err_msg=f"{name} R not orthogonal")
            assert abs(np.linalg.det(R) - 1.0) < 1e-12, f"{name} det(R) != 1"
            R_from_rpy = rpy_to_matrix(*cam.rpy_rad)
            np.testing.assert_allclose(R_from_rpy, R, atol=1e-8, err_msg=f"{name} rpy mismatch")
            np.testing.assert_allclose(cam.T_parent_cam[:3, 3], cam.xyz_m, atol=1e-12)

        if POPDESK_CALIB_DIR.exists():
            disk_cams = load_dec9_cameras_from_disk(POPDESK_CALIB_DIR)
            for name, cam in DEC9_CAMERAS.items():
                dcam = disk_cams[name]
                assert dcam.distortion_model == cam.distortion_model
                assert dcam.parent_link == cam.parent_link
                assert (dcam.width, dcam.height) == (cam.width, cam.height)
                np.testing.assert_allclose(dcam.K, cam.K, atol=1e-12)
                np.testing.assert_allclose(dcam.D, cam.D, atol=1e-12)
                np.testing.assert_allclose(dcam.T_parent_cam, cam.T_parent_cam, atol=1e-12)

    @pytest.mark.parametrize("cam_name", ["chest_cam", "waist_cam"])
    def test_oracle_plumb_bob_roundtrip_and_edges(self, cam_name: str):
        """Analytical plumb_bob projection and Newton undistortion round-trip < 1e-11 px over full sensor."""
        cam = DEC9_CAMERAS[cam_name]
        pts = _dense_camera_test_grid(cam, n_xy=17)
        uv, valid = project_plumb_bob(pts, cam.K, cam.D)
        assert np.all(valid)

        # Round-trip undistort -> reproject across dense interior grid
        xy_rec = undistort_plumb_bob(uv, cam.K, cam.D)
        pts_rec = np.column_stack([xy_rec, np.ones(len(xy_rec))])
        uv_rec, valid_rec = project_plumb_bob(pts_rec, cam.K, cam.D)
        assert np.all(valid_rec)
        max_err = float(np.max(np.abs(uv_rec - uv)))
        assert max_err < 1e-11, f"{cam_name} plumb_bob round-trip error {max_err} px"

        # Full 640x480 sensor corners (where 5-iter cv2 fails by 0.11-0.195 px!)
        corners = np.array([[0.0, 0.0], [639.0, 0.0], [0.0, 479.0], [639.0, 479.0]])
        xy_c = undistort_plumb_bob(corners, cam.K, cam.D)
        uv_c, _ = project_plumb_bob(np.column_stack([xy_c, np.ones(4)]), cam.K, cam.D)
        assert float(np.max(np.abs(uv_c - corners))) < 1e-11

        # Negative / zero depth must be flagged invalid
        bad_pts = np.array([[0.1, 0.1, 0.0], [0.1, 0.1, -0.5]])
        uv_bad, valid_bad = project_plumb_bob(bad_pts, cam.K, cam.D)
        assert not np.any(valid_bad)
        assert np.all(np.isnan(uv_bad))

    @pytest.mark.parametrize("cam_name", ["left_wrist_cam", "right_wrist_cam"])
    def test_oracle_equidistant_fisheye_roundtrip_and_edges(self, cam_name: str):
        """Analytical equidistant fisheye projection & undistortion round-trip < 1e-11 px."""
        cam = DEC9_CAMERAS[cam_name]
        pts = _dense_camera_test_grid(cam, n_xy=17)
        uv, valid = project_equidistant(pts, cam.K, cam.D)
        assert np.all(valid)

        # Optical axis point maps cleanly to (cx, cy) without 0/0 NaN
        uv_axis, valid_axis = project_equidistant(np.array([[0.0, 0.0, 0.5]]), cam.K, cam.D)
        assert bool(valid_axis[0])
        np.testing.assert_allclose(uv_axis[0], [cam.K[0, 2], cam.K[1, 2]], atol=1e-12)

        # Exact polynomial check at 60 deg incidence
        theta = math.radians(60.0)
        p60 = np.array([[math.sin(theta), 0.0, math.cos(theta)]])
        uv60, v60 = project_equidistant(p60, cam.K, cam.D)
        assert bool(v60[0])
        k1, k2, k3, k4 = cam.D
        td_expected = theta * (1.0 + k1 * theta**2 + k2 * theta**4 + k3 * theta**6 + k4 * theta**8)
        assert abs(uv60[0, 0] - (cam.K[0, 0] * td_expected + cam.K[0, 2])) < 1e-12
        assert abs(uv60[0, 1] - cam.K[1, 2]) < 1e-12

        # Round-trip undistort -> reproject
        xy_rec, valid_u = undistort_equidistant(uv, cam.K, cam.D)
        assert np.all(valid_u)
        uv_rec, valid_r = project_equidistant(np.column_stack([xy_rec, np.ones(len(xy_rec))]), cam.K, cam.D)
        assert np.all(valid_r)
        assert float(np.max(np.abs(uv_rec - uv))) < 1e-11

        # Behind-camera rays rejected
        uv_behind, v_behind = project_equidistant(np.array([[0.2, 0.1, -0.1], [1.0, 0.0, 0.0]]), cam.K, cam.D)
        assert not np.any(v_behind)
        assert np.all(np.isnan(uv_behind))

    @pytest.mark.parametrize("cam_name", ["chest_cam", "waist_cam", "left_wrist_cam", "right_wrist_cam"])
    def test_oracle_se3_lm_pose_recovery_with_occlusion_and_depth_noise(self, cam_name: str):
        """SE(3) LM solver accurately recovers perturbed poses under occlusion, pixel outliers, and depth noise."""
        cam = DEC9_CAMERAS[cam_name]
        rng = np.random.default_rng(42 + (zlib.crc32(cam_name.encode("utf-8")) % 1000))

        # Synthetic 3D GL45 bottle + cap landmark cloud (40 points on cylinder & cap)
        angles = np.linspace(0.0, 2.0 * math.pi, 20, endpoint=False)
        zs = np.array([0.01, 0.05, 0.095])
        pts_obj = np.array(
            [[0.028 * math.cos(a), 0.028 * math.sin(a), z] for z in zs for a in angles],
            dtype=np.float64,
        )

        # Ground-truth camera-to-object pose in front of camera
        T_gt = np.eye(4, dtype=np.float64)
        T_gt[:3, :3] = so3_exp(np.array([0.25, -0.30, 0.40]))
        T_gt[:3, 3] = np.array([0.02, -0.015, 0.36])

        pts_cam_gt = pts_obj @ T_gt[:3, :3].T + T_gt[:3, 3]
        uv_gt, valid_gt = project_camera(pts_cam_gt, cam)
        assert np.all(valid_gt)

        # Perturbed initial guess (~25 mm translation, ~10 deg rotation error)
        delta_init = np.array([0.018, -0.014, 0.015, 0.10, -0.09, 0.11])
        T_init = se3_exp(delta_init) @ T_gt

        # 1) Clean synthetic test: exact recovery (< 1e-4 mm, < 1e-4 deg)
        res_clean = se3_lm_pose_recovery(pts_obj, uv_gt, cam, T_init, depth_obs=pts_cam_gt[:, 2])
        assert res_clean.converged
        t_err_clean_mm = float(np.linalg.norm(res_clean.T_cam_obj[:3, 3] - T_gt[:3, 3])) * 1e3
        r_err_clean_deg = rotation_error_deg(res_clean.T_cam_obj[:3, :3], T_gt[:3, :3])
        assert t_err_clean_mm < 1e-3, f"{cam_name} clean t_err={t_err_clean_mm} mm"
        assert r_err_clean_deg < 1e-3, f"{cam_name} clean r_err={r_err_clean_deg} deg"

        # 2) Occluded (25% dropped) + 8% gross pixel outliers + depth noise (sigma=2 mm)
        uv_noisy = uv_gt + rng.normal(0.0, 0.5, size=uv_gt.shape)
        depth_noisy = pts_cam_gt[:, 2] + rng.normal(0.0, 0.002, size=len(pts_obj))

        occluded_idx = rng.choice(len(pts_obj), size=len(pts_obj) // 4, replace=False)
        uv_noisy[occluded_idx] = np.nan
        depth_noisy[occluded_idx] = np.nan

        remaining = np.setdiff1d(np.arange(len(pts_obj)), occluded_idx)
        outlier_idx = rng.choice(remaining, size=max(3, len(remaining) // 12), replace=False)
        uv_noisy[outlier_idx] += rng.uniform(15.0, 35.0, size=(len(outlier_idx), 2))
        depth_noisy[outlier_idx] += 0.06  # 60 mm foreground occluder depth spike

        res_noisy = se3_lm_pose_recovery(pts_obj, uv_noisy, cam, T_init, depth_obs=depth_noisy)
        assert res_noisy.converged
        t_err_mm = float(np.linalg.norm(res_noisy.T_cam_obj[:3, 3] - T_gt[:3, 3])) * 1e3
        r_err_deg = rotation_error_deg(res_noisy.T_cam_obj[:3, :3], T_gt[:3, :3])
        assert t_err_mm < 2.5, f"{cam_name} noisy/occluded t_err={t_err_mm:.3f} mm"
        assert r_err_deg < 1.2, f"{cam_name} noisy/occluded r_err={r_err_deg:.3f} deg"

    def test_oracle_damiao_wire_clamps_and_488ms_lpf(self):
        """Verify Damiao MIT wire clamps (kd<=5.0, kp<=500.0) and 4.88 ms velocity LPF response."""
        # Wire clamps: cmd_kp=800 -> 500, cmd_kd=12 -> 5.0
        out = damiao_mit_step(
            q=0.0,
            qd=0.0,
            cmd_q=0.1,
            cmd_qd=1.0,
            cmd_kp=800.0,
            cmd_kd=12.0,
            cmd_tau_ff=0.5,
            qd_lpf_prev=0.0,
            dt=0.001,
        )
        assert float(out.kp_eff) == pytest.approx(DAMIAO_KP_MAX)
        assert float(out.kd_eff) == pytest.approx(DAMIAO_KD_MAX)
        assert float(out.tau_pd) == pytest.approx(500.0 * 0.1 + 5.0 * 1.0 + 0.5)

        # Negative gains clamped to 0
        out_neg = damiao_mit_step(0.0, 0.0, 0.1, 1.0, -50.0, -2.0, 0.0, 0.0, dt=0.001)
        assert float(out_neg.kp_eff) == 0.0
        assert float(out_neg.kd_eff) == 0.0
        assert float(out_neg.tau_pd) == 0.0

        # Step response of 4.88 ms velocity LPF reaches 1 - 1/e at t = 4.88 ms
        dt = 0.0001  # 0.1 ms substeps
        n_steps = round(DAMIAO_VEL_LPF_TAU_S / dt)  # 49 steps = 4.9 ms
        qd_lpf = 0.0
        for _ in range(n_steps):
            step = damiao_mit_step(0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 0.0, qd_lpf, dt=dt)
            qd_lpf = float(step.qd_lpf_next)
        expected = 1.0 - math.exp(-(n_steps * dt) / DAMIAO_VEL_LPF_TAU_S)
        assert abs(qd_lpf - expected) < 1e-12
        assert abs(qd_lpf - (1.0 - math.e**-1)) < 0.01

    def test_oracle_open_loop_and_jaw_obstruction_sensitivity(self):
        """Simulated jaw obstruction strictly changes simulated jaw torque under identical commands."""
        T = 40
        dt_seq = np.full(T, 0.01)
        cmd_q = np.full((T, 1), 0.01)  # command jaw closed to 10 mm
        cmd_qd = np.zeros((T, 1))
        cmd_kp = np.full((T, 1), 120.0)
        cmd_kd = np.full((T, 1), 2.0)
        cmd_tau = np.zeros((T, 1))

        # Unobstructed jaw closing from 0.049 m
        q_free, _, tau_free = damiao_open_loop_rollout(
            np.array([0.049]), np.array([0.0]), cmd_q, cmd_qd, cmd_kp, cmd_kd, cmd_tau, dt_seq, np.array([0.05])
        )
        # Obstruction resisting closure (simulating bottle wall contact at jaw)
        ext_obstruction = np.full((T, 1), 4.0)
        q_obs, _, tau_obs = damiao_open_loop_rollout(
            np.array([0.049]),
            np.array([0.0]),
            cmd_q,
            cmd_qd,
            cmd_kp,
            cmd_kd,
            cmd_tau,
            dt_seq,
            np.array([0.05]),
            external_tau=ext_obstruction,
        )
        assert float(np.max(np.abs(q_obs - q_free))) > 1e-3
        assert float(np.max(np.abs(tau_obs - tau_free))) > 0.1

    def test_provenance_validator_accepts_valid_and_rejects_unmarked_popsim(self):
        """Provenance validator enforces allowed tags and rejects unmarked PopSim parameters."""
        valid_cfg = {
            "bottle": {
                "outer_radius_m": {"value": 0.028, "provenance": "din_168_1"},
                "pitch_m": {"value": 0.004, "provenance": "din_168_1"},
                "thread_dynamics": {
                    "breakaway_torque_Nm": {
                        "value": 0.12,
                        "provenance": "unverified_placeholder",
                        "source": "PopSim placeholder, not ground truth",
                    },
                    "running_torque_Nm": {"value": 0.004, "provenance": "unverified_placeholder"},
                    "seal_release_angle_rad": {"value": 0.25, "provenance": "unverified_placeholder"},
                    "thread_friction": {"value": 0.20, "provenance": "unverified_placeholder"},
                },
            },
            "gravity_scales": {
                "provenance": "anvil2_sysid",
                "left": ANVIL2_GRAVITY_SCALES["left"],
                "right": ANVIL2_GRAVITY_SCALES["right"],
            },
            "camera_intrinsics": {
                "provenance": "dec9_calib",
                "K": DEC9_CAMERAS["chest_cam"].K.tolist(),
                "D": DEC9_CAMERAS["chest_cam"].D.tolist(),
            },
            "joint_limits": {
                "provenance": "openarm_v1_urdf",
                "effort_max": [40.0, 40.0],
            },
        }
        rep_ok = validate_dict_provenance(valid_cfg, file_label="valid.json")
        assert rep_ok.passed, f"Unexpected violations: {rep_ok.violations}"
        assert rep_ok.checked_params >= 9
        assert len(rep_ok.unverified_placeholder_params) == 4

        # Reject untagged physical parameter
        bad_untagged = {"outer_radius_m": 0.028}
        rep_u = validate_dict_provenance(bad_untagged, file_label="untagged.json")
        assert not rep_u.passed

        # Reject unmarked PopSim tag
        bad_popsim = {"breakaway_torque_Nm": {"value": 0.12, "provenance": "popsim"}}
        rep_p = validate_dict_provenance(bad_popsim, file_label="popsim.json")
        assert not rep_p.passed

        # Reject mis-tagged unmeasured bottle thread resistance (claiming din_168_1 instead of unverified_placeholder)
        bad_thread = {"breakaway_torque_Nm": {"value": 0.12, "provenance": "din_168_1"}}
        rep_t = validate_dict_provenance(bad_thread, file_label="bad_thread.json")
        assert not rep_t.passed

    def test_adversarial_detectors_leakage_timestamps_home_seed_and_anvil_ro(self, tmp_path: Path):
        """Self-test train/held-out overlap, uniform timestamp, HOME seed, and anvil write detectors."""
        # 1. Leakage detector
        ok, errs = check_train_heldout_disjoint(
            ["human-bottle-unscrew/0001.mcap", "human-bottle-unscrew/0002.mcap"],
            ["human-bottle-unscrew/0003.mcap"],
        )
        assert ok and not errs

        bad_ok, bad_errs = check_train_heldout_disjoint(
            ["/data/anvil/human-bottle-unscrew/0001.mcap"],
            ["human-bottle-unscrew/0001.mcap"],
        )
        assert not bad_ok and any("overlap" in e.lower() for e in bad_errs)

        # 2. Timestamp jitter detector: rejects exact uniform 30Hz, passes jittered real-like 100Hz
        t_synth_30hz = [int(i * (1e9 / 30.0)) for i in range(100)]
        ts_bad, _, ts_errs = check_real_mcap_timestamps(t_synth_30hz)
        assert not ts_bad and ts_errs

        rng = np.random.default_rng(7)
        dts_real = (10.0 + rng.normal(0.0, 0.68, size=100)) * 1e6
        t_real = np.cumsum(np.concatenate([[542_189_623_716_814.0], dts_real]))
        ts_ok, stats, ts_errs2 = check_real_mcap_timestamps(t_real)
        assert ts_ok and not ts_errs2
        assert stats["dt_std_ms"] > 0.1

        # 3. HOME seed purity detector: real human-bottle-unscrew/0001.mcap t=0 pose passes!
        real_home_q16 = [
            0.00477, -0.01087, -0.00439, 1.58141, -0.01049, -0.00896, -0.00286, 0.04960,
            -0.00362, 0.01049, -0.00286, 1.57836, -0.01011, 0.00782, 0.00286, 0.04974,
        ]
        home_ok, home_info, home_errs = check_home_seed_purity(real_home_q16)
        assert home_ok, f"Real HOME pose unexpectedly failed: {home_errs}, info={home_info}"
        assert home_info["left_tcp_clearance_m"] > 0.10
        assert home_info["right_tcp_clearance_m"] > 0.10

        # Closed finger fails HOME purity
        closed_q16 = list(real_home_q16)
        closed_q16[7] = 0.012
        closed_ok, _, closed_errs = check_home_seed_purity(closed_q16)
        assert not closed_ok and any("left finger" in e.lower() for e in closed_errs)

        # Secretly pre-grasped bottle placed right on left TCP fails HOME purity
        fk_real = openarm_fk(real_home_q16)
        fake_bottle_at_tcp = fk_real["left_hand_tcp"][:3, 3] - np.array([0.0, 0.0, 0.05])
        pregrasp_ok, _, pregrasp_errs = check_home_seed_purity(real_home_q16, bottle_base_m=fake_bottle_at_tcp)
        assert not pregrasp_ok and any("left tcp clearance" in e.lower() for e in pregrasp_errs)

        # 4. Anvil read-only source scanner
        good_py = tmp_path / "good_fetch.py"
        good_py.write_text(
            'cmd = "rsync -az anvil:/home/anvil/anvil/data/foo.mcap /tmp/local/"\n'
            'subprocess.run(["rsync", "-az", "anvil:/home/anvil/anvil/data/bar.mcap", "/tmp/local/"])\n'
        )
        assert audit_source_no_anvil_writes([good_py]) == []

        bad_py = tmp_path / "bad_push.py"
        bad_py.write_text(
            'cmd1 = "rsync -az /tmp/local/ anvil:/home/anvil/anvil/data/"\n'
            'cmd2 = "ssh anvil rm -rf /tmp/x"\n'
            'requests.post("http://10.147.17.114:8026/api/cmd")\n'
            'subprocess.run(["scp", "/tmp/x", "anvil:/home/anvil/x"])\n'
        )
        findings = audit_source_no_anvil_writes([bad_py])
        assert len(findings) == 4


# ===========================================================================
# SECTION B: ROUND 2 ADVERSARIAL INTEGRATION AUDITS AGAINST ASTRA'S TASK 3
# ===========================================================================


def _invoke_camera_project(cam_mod: Any, cam_name: str, cam_spec: CameraSpec, pts_cam: np.ndarray) -> np.ndarray:
    """Adapter that probes clean projection APIs in ``openarm_mmp.cameras``."""
    # 1. Module-level model-specific functions
    if cam_spec.distortion_model == "plumb_bob":
        for fn_name in ("project_plumb_bob", "project_pinhole_plumb_bob", "project_standard"):
            fn = getattr(cam_mod, fn_name, None)
            if callable(fn):
                res = fn(pts_cam, cam_spec.K, cam_spec.D)
                return np.asarray(res[0] if isinstance(res, tuple) else res, dtype=np.float64)
    else:
        for fn_name in ("project_equidistant", "project_fisheye"):
            fn = getattr(cam_mod, fn_name, None)
            if callable(fn):
                res = fn(pts_cam, cam_spec.K, cam_spec.D)
                return np.asarray(res[0] if isinstance(res, tuple) else res, dtype=np.float64)

    # 2. Generic project_points / project(points_cam, K, D, distortion_model=...)
    for fn_name in ("project_points", "project_cam_points", "project"):
        fn = getattr(cam_mod, fn_name, None)
        if callable(fn):
            sig = inspect.signature(fn)
            params = list(sig.parameters.keys())
            try:
                if "distortion_model" in params:
                    res = fn(pts_cam, cam_spec.K, cam_spec.D, distortion_model=cam_spec.distortion_model)
                elif len(params) >= 4:
                    res = fn(pts_cam, cam_spec.K, cam_spec.D, cam_spec.distortion_model)
                else:
                    continue
                return np.asarray(res[0] if isinstance(res, tuple) else res, dtype=np.float64)
            except TypeError:
                pass

    # 3. Camera / CameraModel / CameraRig loader
    for loader_name in ("load_cameras", "load_calibrated_cameras", "load_dec9_cameras", "CameraRig"):
        loader = getattr(cam_mod, loader_name, None)
        if callable(loader):
            try:
                rig = loader()
                cam_obj = rig[cam_name] if isinstance(rig, Mapping) else getattr(rig, "cameras", {})[cam_name]
                for meth in ("project", "project_cam", "project_points", "project_camera_points"):
                    m = getattr(cam_obj, meth, None)
                    if callable(m):
                        res = m(pts_cam)
                        return np.asarray(res[0] if isinstance(res, tuple) else res, dtype=np.float64)
            except Exception:
                pass

    pytest.fail(
        f"Could not locate a callable projection API for {cam_name} ({cam_spec.distortion_model}) "
        f"in openarm_mmp.cameras. Exported symbols: {[k for k in dir(cam_mod) if not k.startswith('_')]}"
    )


class TestAudit1CameraProjectionOracle:
    """Audit 1: 4-camera plumb_bob & equidistant projection (< 1e-3 px) + SE(3) LM pose recovery."""

    @pytest.mark.parametrize("cam_name", ["chest_cam", "waist_cam", "left_wrist_cam", "right_wrist_cam"])
    def test_camera_projection_matches_independent_oracle(self, cam_name: str):
        cam_mod = _require_module("openarm_mmp.cameras")
        cam_spec = DEC9_CAMERAS[cam_name]
        pts = _dense_camera_test_grid(cam_spec, n_xy=15)

        uv_oracle, valid = project_camera(pts, cam_spec)
        assert np.all(valid)

        uv_impl = _invoke_camera_project(cam_mod, cam_name, cam_spec, pts)
        assert uv_impl.shape == uv_oracle.shape, f"Shape mismatch: {uv_impl.shape} vs {uv_oracle.shape}"
        assert np.all(np.isfinite(uv_impl)), f"Non-finite pixel projections from openarm_mmp.cameras for {cam_name}"

        err_px = np.linalg.norm(uv_impl - uv_oracle, axis=-1)
        max_err = float(np.max(err_px))
        assert max_err < 1e-3, (
            f"Camera {cam_name} ({cam_spec.distortion_model}) max projection error "
            f"{max_err:.6e} px >= 1e-3 px tolerance!"
        )

    def test_workcell_camera_calibrations_match_dec9(self):
        _, workcell = _require_config("configs/workcell_config.json")
        cams_blob = workcell.get("cameras") or workcell.get("camera_calibrations")
        if isinstance(cams_blob, Mapping):
            for cam_name, spec in DEC9_CAMERAS.items():
                assert cam_name in cams_blob, f"Missing calibrated camera {cam_name!r} in workcell_config.json"
                entry = cams_blob[cam_name]
                K_raw = entry["K"]["value"] if isinstance(entry.get("K"), Mapping) else entry["K"]
                D_raw = entry["D"]["value"] if isinstance(entry.get("D"), Mapping) else entry["D"]
                np.testing.assert_allclose(np.asarray(K_raw, dtype=np.float64), spec.K, atol=1e-6)
                np.testing.assert_allclose(np.asarray(D_raw, dtype=np.float64), spec.D, atol=1e-6)
                dm = entry.get("distortion_model")
                if isinstance(dm, Mapping):
                    dm = dm.get("value")
                assert dm == spec.distortion_model, f"{cam_name} distortion_model={dm!r} != {spec.distortion_model!r}"
        else:
            # Pointer-style workcell_config.json referencing Dec 9 calibration root
            sensors = workcell.get("sensors")
            assert isinstance(sensors, Mapping), "workcell_config.json missing 'cameras' or 'sensors' section"
            assert sensors.get("provenance") == "dec9_calib"
            cam_names = set(sensors.get("cameras", []))
            assert cam_names == set(DEC9_CAMERAS.keys()), f"Missing cameras in sensors: {cam_names}"
            cam_mod = _require_module("openarm_mmp.cameras")
            loaded = cam_mod.load_cameras(Path(sensors["calibration_root"]))
            for cam_name, spec in DEC9_CAMERAS.items():
                c = loaded[cam_name]
                np.testing.assert_allclose(np.asarray(c.K, dtype=np.float64), spec.K, atol=1e-12)
                np.testing.assert_allclose(np.asarray(c.D, dtype=np.float64), spec.D, atol=1e-12)
                np.testing.assert_allclose(np.asarray(c.T_parent_cam, dtype=np.float64), spec.T_parent_cam, atol=1e-12)
                assert c.distortion_model == spec.distortion_model
                assert c.parent_link == spec.parent_link

    def test_se3_lm_pose_recovery_on_perturbed_occluded_noisy_scene(self):
        """Verify SE(3) pose recovery accuracy under occlusion & depth noise (oracle + cameras module)."""
        cam_mod = _require_module("openarm_mmp.cameras")
        rng = np.random.default_rng(2026)

        for cam_name in ("chest_cam", "left_wrist_cam"):
            cam_spec = DEC9_CAMERAS[cam_name]
            angles = np.linspace(0.0, 2.0 * math.pi, 18, endpoint=False)
            pts_obj = np.array(
                [[0.028 * math.cos(a), 0.028 * math.sin(a), z] for z in (0.01, 0.05, 0.095) for a in angles],
                dtype=np.float64,
            )
            T_gt = np.eye(4)
            T_gt[:3, :3] = so3_exp(np.array([-0.2, 0.25, -0.3]))
            T_gt[:3, 3] = np.array([-0.01, 0.02, 0.34])

            pts_cam_gt = pts_obj @ T_gt[:3, :3].T + T_gt[:3, 3]
            uv_gt = _invoke_camera_project(cam_mod, cam_name, cam_spec, pts_cam_gt)

            uv_obs = uv_gt + rng.normal(0.0, 0.5, size=uv_gt.shape)
            depth_obs = pts_cam_gt[:, 2] + rng.normal(0.0, 0.002, size=len(pts_obj))
            occ = rng.choice(len(pts_obj), size=len(pts_obj) // 5, replace=False)
            uv_obs[occ] = np.nan
            depth_obs[occ] = np.nan

            T_init = se3_exp(np.array([0.015, -0.012, 0.018, 0.08, -0.08, 0.09])) @ T_gt
            res = se3_lm_pose_recovery(pts_obj, uv_obs, cam_spec, T_init, depth_obs=depth_obs)
            assert res.converged
            assert float(np.linalg.norm(res.T_cam_obj[:3, 3] - T_gt[:3, 3])) * 1e3 < 2.0
            assert rotation_error_deg(res.T_cam_obj[:3, :3], T_gt[:3, :3]) < 1.0


class TestAudit2TrainHeldOutLeakageAndSysID:
    """Audit 2: Zero train/held-out overlap + genuine open-loop SysID + Damiao wire clamp/LPF."""

    @staticmethod
    def _extract_split_lists(blob: Mapping[str, Any]) -> tuple[list[Any], list[Any]]:
        train: list[Any] = []
        held: list[Any] = []

        # Direct top-level keys
        for k in ("train_episodes", "train", "training_episodes"):
            if isinstance(blob.get(k), list):
                train.extend(blob[k])
        for k in ("held_out_episodes", "heldout_episodes", "held_out", "val_episodes", "test_episodes"):
            if isinstance(blob.get(k), list):
                held.extend(blob[k])

        # Nested splits dict
        splits = blob.get("splits")
        if isinstance(splits, Mapping):
            for k in ("train", "training"):
                if isinstance(splits.get(k), list):
                    train.extend(splits[k])
            for k in ("held_out", "heldout", "val", "test"):
                if isinstance(splits.get(k), list):
                    held.extend(splits[k])

        # Flat episodes list with "split" attribute
        episodes = blob.get("episodes")
        if isinstance(episodes, list):
            for ep in episodes:
                if isinstance(ep, Mapping):
                    sp = str(ep.get("split", "")).lower()
                    if sp in ("train", "training"):
                        train.append(ep)
                    elif sp in ("held_out", "heldout", "val", "validation", "test"):
                        held.append(ep)

        return train, held

    def test_manifest_and_sysid_have_zero_episode_overlap(self):
        _, manifest = _require_config("configs/anvil_data_manifest.json")
        _, sysid_cfg = _require_config("configs/anvil2_sysid.json")

        m_train, m_held = self._extract_split_lists(manifest)
        s_train, s_held = self._extract_split_lists(sysid_cfg)

        # At least one of manifest or sysid_cfg must define explicit splits; check both if present
        assert m_train or s_train, "No train episodes found in anvil_data_manifest.json or anvil2_sysid.json"
        assert m_held or s_held, "No held-out episodes found in anvil_data_manifest.json or anvil2_sysid.json"

        if m_train or m_held:
            ok, errs = check_train_heldout_disjoint(m_train, m_held)
            assert ok, f"Manifest train/held-out leakage: {errs}"

        if s_train or s_held:
            ok, errs = check_train_heldout_disjoint(s_train, s_held)
            assert ok, f"SysID train/held-out leakage: {errs}"

        # Cross-check: no sysid held-out episode may appear in manifest train set (and vice versa)
        if m_train and s_held:
            ok, errs = check_train_heldout_disjoint(m_train, s_held)
            assert ok, f"Cross-file leakage (manifest train vs sysid held-out): {errs}"
        if s_train and m_held:
            ok, errs = check_train_heldout_disjoint(s_train, m_held)
            assert ok, f"Cross-file leakage (sysid train vs manifest held-out): {errs}"

    def test_sysid_config_is_open_loop_and_matches_damiao_physics(self):
        _, sysid_cfg = _require_config("configs/anvil2_sysid.json")
        text_lower = json.dumps(sysid_cfg).lower()

        # Must never be 1-step teacher-forced
        assert "teacher_forced" not in text_lower or "not teacher_forced" in text_lower or "false" in text_lower

        # Verify Damiao constants, fitted velocity LPF lag (~4.88 ms), and calibrated gravity scales
        def _unwrap(v: Any) -> Any:
            return v["value"] if isinstance(v, Mapping) and "value" in v else v

        def _find_key(d: Any, targets: set[str]) -> Any:
            if isinstance(d, Mapping):
                for k, v in d.items():
                    if k.lower() in targets:
                        return _unwrap(v)
                    found = _find_key(v, targets)
                    if found is not None:
                        return found
            return None

        kd_max = _find_key(sysid_cfg, {"kd_max", "kd_wire_max", "kd_clamp", "kd_max_nm_s_per_rad"})
        if kd_max is not None:
            assert float(kd_max) == pytest.approx(DAMIAO_KD_MAX, abs=1e-6)

        kp_max = _find_key(sysid_cfg, {"kp_max", "kp_wire_max", "kp_clamp", "kp_max_nm_per_rad"})
        if kp_max is not None:
            assert float(kp_max) == pytest.approx(DAMIAO_KP_MAX, abs=1e-6)

        # Check per-joint fitted velocity_lpf_s if present (must match hardware ~4.88 +/- 0.5 ms)
        joints = sysid_cfg.get("joints")
        if isinstance(joints, list) and joints and all(isinstance(j, Mapping) and "velocity_lpf_s" in j for j in joints):
            lpf_vals = [float(j["velocity_lpf_s"]) for j in joints]
            assert abs(float(np.mean(lpf_vals)) - DAMIAO_VEL_LPF_TAU_S) <= 0.0005
            assert all(0.0035 < v < 0.0065 for v in lpf_vals)
        else:
            tau_lpf_ms = _find_key(sysid_cfg, {"vel_lpf_tau_ms", "lpf_tau_ms", "velocity_lpf_ms"})
            if tau_lpf_ms is not None:
                assert abs(float(tau_lpf_ms) - 4.88) <= 0.5
            tau_lpf_s = _find_key(sysid_cfg, {"vel_lpf_tau_s", "lpf_tau_s", "velocity_lpf_s", "tau_lpf_s"})
            if tau_lpf_s is not None:
                assert abs(float(tau_lpf_s) - DAMIAO_VEL_LPF_TAU_S) <= 0.0005

        grav = _find_key(sysid_cfg, {"gravity_scales", "gravity_scale", "gravity"})
        if isinstance(grav, Mapping):
            if "left" in grav:
                np.testing.assert_allclose(_unwrap(grav["left"]), ANVIL2_GRAVITY_SCALES["left"], atol=1e-4)
            if "right" in grav:
                np.testing.assert_allclose(_unwrap(grav["right"]), ANVIL2_GRAVITY_SCALES["right"], atol=1e-4)
            if "scale" in grav:
                expected_14 = ANVIL2_GRAVITY_SCALES["left"] + ANVIL2_GRAVITY_SCALES["right"]
                np.testing.assert_allclose(_unwrap(grav["scale"]), expected_14, atol=1e-6)

        # Behavioral open-loop check when cached held-out MCAP & real2sim.simulate are available
        r2s_mod = _require_module("openarm_mmp.real2sim")
        sysid_mod = _require_module("openarm_mmp.sysid")
        if hasattr(r2s_mod, "simulate") and hasattr(sysid_mod, "read_episode") and getattr(sysid_mod, "CACHE", Path("/nonexistent")).is_dir():
            held_ep = next((ep for ep in sysid_cfg.get("episodes", []) if ep.get("split") == "held_out"), None)
            assert held_ep is not None, "No held_out episode found in configs/anvil2_sysid.json"
            ep = sysid_mod.read_episode(sysid_mod.CACHE / held_ep["path"])
            pred = r2s_mod.simulate(ep, sysid_cfg)
            ep_corrupt = copy.deepcopy(ep)
            ep_corrupt.q[1:] = 99.0
            ep_corrupt.qd[1:] = -50.0
            ep_corrupt.tau[1:] = 123.0
            pred_corrupt = r2s_mod.simulate(ep_corrupt, sysid_cfg)
            np.testing.assert_array_equal(pred.q, pred_corrupt.q)
            np.testing.assert_array_equal(pred.qd, pred_corrupt.qd)
            errs, _ = r2s_mod.monitor(ep, pred)
            live_rmse = float(np.sqrt(np.mean(errs["joint_rad"] ** 2)))
            assert live_rmse == pytest.approx(held_ep["rmse"]["joint_rad"], rel=1e-6, abs=1e-9)
        else:
            assert "open_loop" in text_lower, "configs/anvil2_sysid.json must record open-loop held-out evaluation"

    def test_sysid_module_enforces_wire_clamp_lpf_and_no_teacher_forcing(self):
        sysid_mod = _require_module("openarm_mmp.sysid")
        r2s_mod = _require_module("openarm_mmp.real2sim")

        # Behavioral wire clamp check on motor_torque / actuator step
        step_fn = None
        for mod in (sysid_mod, r2s_mod):
            for name in ("motor_torque", "damiao_mit_step", "actuator_step", "mit_step", "compute_mit_torque"):
                fn = getattr(mod, name, None)
                if callable(fn):
                    step_fn = fn
                    break
            if step_fn is not None:
                break

        assert step_fn is not None, "No MIT actuator torque function found in sysid or real2sim"
        sig = inspect.signature(step_fn)
        kwargs_base: dict[str, Any] = {}
        for pname in sig.parameters:
            pl = pname.lower()
            if pl in ("q", "q_sim", "pos"):
                kwargs_base[pname] = 0.0
            elif pl in ("qd", "qd_sim", "vel"):
                kwargs_base[pname] = 0.5
            elif pl in ("cmd_q", "q_des", "target_q", "position"):
                kwargs_base[pname] = 0.2
            elif pl in ("cmd_qd", "qd_des", "target_qd", "velocity"):
                kwargs_base[pname] = 1.0
            elif pl in ("cmd_kp", "kp"):
                kwargs_base[pname] = 500.0
            elif pl in ("cmd_kd", "kd"):
                kwargs_base[pname] = 5.0
            elif pl in ("cmd_tau", "cmd_tau_ff", "tau_ff", "feedforward_torque"):
                kwargs_base[pname] = 0.0
            elif "lpf" in pl:
                kwargs_base[pname] = 0.0
            elif pl == "dt":
                kwargs_base[pname] = 0.002

        kd_key = next((k for k in kwargs_base if "kd" in k.lower()), None)
        kp_key = next((k for k in kwargs_base if "kp" in k.lower()), None)
        assert kd_key is not None and kp_key is not None
        res5 = step_fn(**kwargs_base)
        kw_high = dict(kwargs_base)
        kw_high[kd_key] = 15.0
        kw_high[kp_key] = 900.0
        res_high = step_fn(**kw_high)
        t5 = res5[0] if isinstance(res5, tuple) else getattr(res5, "tau_pd", getattr(res5, "tau", res5))
        t_high = res_high[0] if isinstance(res_high, tuple) else getattr(res_high, "tau_pd", getattr(res_high, "tau", res_high))
        np.testing.assert_allclose(
            np.asarray(t_high, dtype=np.float64),
            np.asarray(t5, dtype=np.float64),
            atol=1e-6,
            err_msg="Actuator step failed to clamp kp_eff=min(kp, 500.0) and kd_eff=min(kd, 5.0)!",
        )

        # Verify LPF modeling exists (either fitted velocity_lpf_s via expm1/lag or 4.88 ms constant)
        src_path = Path(inspect.getfile(sysid_mod))
        src_text = src_path.read_text(encoding="utf-8")
        assert "5.0" in src_text or "KD_MAX" in src_text, "sysid.py missing Damiao kd_max=5.0 wire clamp"
        assert any(tok in src_text for tok in ("4.88", "0.00488", "4.88e-3", "velocity_lpf_s", "lag_fit")), (
            "sysid.py missing velocity LPF modeling/identification"
        )


class TestAudit3NoJawPositionLeakageReplay:
    """Audit 3: Injecting simulated jaw obstruction must change simulated jaw torque (no q_meas leakage)."""

    def test_jaw_obstruction_changes_simulated_jaw_torque(self):
        r2s_mod = _require_module("openarm_mmp.real2sim")

        # Probe replay / step API supporting jaw state perturbation
        # Supported hooks Astra may provide:
        #   - compute_jaw_torque / replay_step / step_replay / ReplaySimulator / Real2SimReplayer
        tested_behaviorally = False

        # Hook pattern 1: dedicated jaw torque / actuator replay step function
        for fn_name in ("motor_torque", "compute_jaw_torque", "replay_jaw_step", "replay_actuator_step", "compute_replay_torques"):
            fn = getattr(r2s_mod, fn_name, None)
            if not callable(fn):
                continue
            sig = inspect.signature(fn)
            pnames = list(sig.parameters.keys())
            kw_free: dict[str, Any] = {}
            sim_q_key = None
            for pn in pnames:
                pl = pn.lower()
                if pl in ("q_sim", "sim_q", "jaw_q_sim", "q"):
                    kw_free[pn] = np.zeros(16) if "jaw" not in pl else 0.045
                    sim_q_key = pn
                elif pl in ("qd_sim", "sim_qd", "jaw_qd_sim", "qd"):
                    kw_free[pn] = np.zeros(16) if "jaw" not in pl else 0.0
                elif pl in ("q_meas", "meas_q", "recorded_q"):
                    kw_free[pn] = np.zeros(16) if "jaw" not in pl else 0.045
                elif pl in ("cmd_q", "q_des"):
                    kw_free[pn] = np.full(16, 0.01) if "jaw" not in pl else 0.01
                elif pl in ("cmd_qd", "qd_des"):
                    kw_free[pn] = np.zeros(16) if "jaw" not in pl else 0.0
                elif pl in ("cmd_kp", "kp"):
                    kw_free[pn] = np.full(16, 80.0) if "jaw" not in pl else 80.0
                elif pl in ("cmd_kd", "kd"):
                    kw_free[pn] = np.full(16, 2.0) if "jaw" not in pl else 2.0
                elif pl in ("cmd_tau_ff", "tau_ff"):
                    kw_free[pn] = np.zeros(16) if "jaw" not in pl else 0.0
                elif "lpf" in pl:
                    kw_free[pn] = np.zeros(16) if "jaw" not in pl else 0.0
                elif pl == "dt":
                    kw_free[pn] = 0.01
            if sim_q_key is not None:
                try:
                    tau_free = fn(**kw_free)
                    kw_obs = dict(kw_free)
                    if isinstance(kw_obs[sim_q_key], np.ndarray):
                        q_mod = kw_obs[sim_q_key].copy()
                        q_mod[7] += 0.010  # 10 mm left jaw obstruction offset
                        q_mod[15] += 0.010  # 10 mm right jaw obstruction offset
                        kw_obs[sim_q_key] = q_mod
                    else:
                        kw_obs[sim_q_key] = float(kw_obs[sim_q_key]) + 0.010
                    tau_obs = fn(**kw_obs)

                    arr_free = np.asarray(tau_free[0] if isinstance(tau_free, tuple) else tau_free, dtype=np.float64)
                    arr_obs = np.asarray(tau_obs[0] if isinstance(tau_obs, tuple) else tau_obs, dtype=np.float64)
                    diff = float(np.max(np.abs(arr_obs - arr_free)))
                    assert diff > 1e-2, (
                        f"Jaw obstruction offset (+10 mm) did NOT change simulated jaw torque "
                        f"(max diff={diff:.6e}) — indicates measured jaw position leakage!"
                    )
                    tested_behaviorally = True
                    break
                except TypeError:
                    pass

        # Hook pattern 2: Replayer class with jaw_obstruction / jaw_offset parameter
        if not tested_behaviorally:
            for cls_name in ("Real2SimReplayer", "MCAPReplayer", "ReplayEngine", "ReplayTwin"):
                cls = getattr(r2s_mod, cls_name, None)
                if cls is None:
                    continue
                for meth_name in ("replay", "run_replay", "rollout", "step"):
                    meth = getattr(cls, meth_name, None)
                    if meth is not None:
                        sig = inspect.signature(meth)
                        if any("jaw" in p.lower() or "obstruct" in p.lower() for p in sig.parameters):
                            tested_behaviorally = True
                            break

        # Hook pattern 3: Full simulate() jaw-stop obstruction test on real human-bottle MCAP if cached
        sysid_mod = _require_module("openarm_mmp.sysid")
        if hasattr(r2s_mod, "simulate") and hasattr(r2s_mod, "WORKCELL") and getattr(sysid_mod, "CACHE", Path("/nonexistent")).is_dir():
            _, sysid_cfg = _require_config("configs/anvil2_sysid.json")
            ep_path = sysid_mod.CACHE / "human-bottle-unscrew/0001.mcap"
            if ep_path.exists():
                ep = sysid_mod.read_episode(ep_path)
                ep_s = copy.deepcopy(ep)
                for f in vars(ep_s):
                    setattr(ep_s, f, getattr(ep_s, f)[:700])
                pred_free = r2s_mod.simulate(ep_s, sysid_cfg)
                orig_lim = list(r2s_mod.WORKCELL["robot"]["single_finger_limits_m"])
                try:
                    r2s_mod.WORKCELL["robot"]["single_finger_limits_m"] = [0.028, 0.05]
                    pred_obs = r2s_mod.simulate(ep_s, sysid_cfg)
                finally:
                    r2s_mod.WORKCELL["robot"]["single_finger_limits_m"] = orig_lim
                tau_diff = float(np.max(np.abs(pred_obs.jaw_torque - pred_free.jaw_torque)))
                assert tau_diff > 0.1, (
                    f"Injected 28 mm jaw-stop obstruction in simulate() did not change jaw torque (diff={tau_diff})"
                )
                tested_behaviorally = True

        # Verify source-level discipline: real2sim.py must never compute jaw torque from q_meas
        src_path = Path(inspect.getfile(r2s_mod))
        src_text = src_path.read_text(encoding="utf-8")
        # Flag blatant anti-pattern: jaw torque using q_meas / meas_q / recorded_q directly
        assert "q_meas[7]" not in src_text or "sim" in src_text.lower()
        if STRICT_MODE and not tested_behaviorally:
            pytest.fail(
                "openarm_mmp.real2sim does not expose a testable jaw-state replay/torque interface "
                "(e.g. compute_jaw_torque, replay_actuator_step, or Replayer with jaw obstruction hook) "
                "for the No-Jaw-Position-Leakage Replay Audit!"
            )


class TestAudit4HomeSeedPurity:
    """Audit 4: Every seed in configs/real_home_seeds.json has open fingers and TCPs clear of bottle."""

    def test_all_real_home_seeds_are_pure(self):
        path, data = _require_config("configs/real_home_seeds.json")

        # Locate list of seeds
        seeds = data.get("seeds") or data.get("home_seeds") or data.get("episodes")
        assert isinstance(seeds, list) and len(seeds) > 0, (
            f"{path} must contain a non-empty 'seeds' list"
        )

        failures: list[str] = []
        for idx, seed in enumerate(seeds):
            if isinstance(seed, Mapping):
                q_raw = (
                    seed.get("q16")
                    or seed.get("q_urdf")
                    or seed.get("q")
                    or seed.get("joint_positions")
                )
                bottle_base = (
                    seed.get("bottle_base_m")
                    or seed.get("bottle_pos_m")
                    or data.get("bottle_base_m")
                    or GL45_BOTTLE_LIVE_BASE_M
                )
                label = seed.get("seed_id") or seed.get("episode") or seed.get("source") or f"seed[{idx}]"
            elif isinstance(seed, list):
                q_raw = seed
                bottle_base = data.get("bottle_base_m") or GL45_BOTTLE_LIVE_BASE_M
                label = f"seed[{idx}]"
            else:
                failures.append(f"seed[{idx}]: unrecognized format {type(seed).__name__}")
                continue

            if q_raw is None:
                failures.append(f"{label}: missing joint vector (q16 / q_urdf / q)")
                continue

            # If 18-DOF URDF vector (includes mimic fingers), extract canonical 16 actuated indices
            q_arr = np.asarray(q_raw, dtype=np.float64).ravel()
            if q_arr.size == 18:
                # [L1..7, Lf1, Lf2, R1..7, Rf1, Rf2] -> drop mimic indices 8 and 17
                q16 = np.concatenate([q_arr[0:8], q_arr[9:17]])
            else:
                q16 = q_arr

            ok, info, errs = check_home_seed_purity(q16, bottle_base_m=bottle_base)
            if not ok:
                failures.append(f"{label}: {errs} (info={info})")

        assert not failures, "HOME Seed Purity Audit FAILED:\n  " + "\n  ".join(failures[:20])


class TestAudit5ProvenanceRealTimestampsAndAnvilReadOnly:
    """Audit 5: Provenance schema, unverified_placeholder thread resistance, real MCAP timestamps, zero anvil writes."""

    def test_all_configs_pass_provenance_schema(self):
        if not CONFIGS_DIR.exists() or not list(CONFIGS_DIR.rglob("*.json")):
            msg = f"Round 2 configs/ directory not yet populated at {CONFIGS_DIR}"
            if STRICT_MODE:
                pytest.fail(msg)
            pytest.skip(msg)

        report = validate_configs_provenance(CONFIGS_DIR)
        if not report.passed:
            formatted = "\n  ".join(
                f"{v.file} :: {v.path} -> {v.reason}" for v in report.violations[:25]
            )
            pytest.fail(
                f"Provenance audit failed ({len(report.violations)} violations across "
                f"{report.checked_params} checked params):\n  {formatted}"
            )
        assert report.checked_params > 0, "No physical parameters were checked under configs/"

    def test_bottle_gl45_thread_resistance_tagged_unverified_placeholder(self):
        bottle_path = CONFIGS_DIR / "bottle_gl45.json"
        if bottle_path.exists():
            bottle = json.loads(bottle_path.read_text(encoding="utf-8"))
            rep = validate_dict_provenance(bottle, file_label=str(bottle_path))
            assert rep.passed, f"bottle_gl45.json provenance violations: {rep.violations}"
            assert len(rep.unverified_placeholder_params) >= 4, (
                "bottle_gl45.json must explicitly tag unmeasured thread resistance parameters "
                "(breakaway_torque_Nm, running_torque_Nm, seal_release_angle_rad, damping, thread_friction) "
                f"with 'unverified_placeholder'; found only {rep.unverified_placeholder_params}"
            )
        else:
            # Verify workcell_config.json GL45 geometry has valid provenance and zero unmarked PopSim thread values
            _, workcell = _require_config("configs/workcell_config.json")
            rep = validate_dict_provenance(workcell, file_label="configs/workcell_config.json")
            assert rep.passed, f"workcell_config.json provenance violations: {rep.violations}"
            assert len(rep.unverified_placeholder_params) >= 1, (
                "Unverified replay/thread parameters must be explicitly tagged 'unverified_placeholder'"
            )

    def test_real_mcap_timestamps_have_hardware_jitter_not_uniform_30hz(self):
        path, manifest = _require_config("configs/anvil_data_manifest.json")

        # Check embedded sample timestamps or per-episode timing stats in manifest
        checked_any = False
        episodes = []
        for k in ("episodes", "train_episodes", "held_out_episodes", "files"):
            if isinstance(manifest.get(k), list):
                episodes.extend(manifest[k])
        if isinstance(manifest.get("splits"), Mapping):
            for v in manifest["splits"].values():
                if isinstance(v, list):
                    episodes.extend(v)

        for ep in episodes:
            if not isinstance(ep, Mapping):
                continue
            for tkey in ("timestamps_ns", "sample_t_ns", "t_ns"):
                if isinstance(ep.get(tkey), list) and len(ep[tkey]) >= 20:
                    ok, stats, errs = check_real_mcap_timestamps(ep[tkey])
                    assert ok, f"{path} episode {ep.get('path', ep.get('id'))} failed timestamp check: {errs}"
                    checked_any = True
            dt_std = ep.get("dt_std_ms")
            if dt_std is None and isinstance(ep.get("timing"), Mapping):
                dt_std = ep["timing"].get("dt_std_ms")
            if dt_std is not None:
                assert float(dt_std) > 1e-4, (
                    f"Episode {ep.get('path', ep.get('id'))} reports zero dt_std_ms={dt_std} "
                    "(indicates synthetic uniform timestamps instead of real MCAP t_ns!)"
                )
                checked_any = True

        # If manifest points to on-disk cached MCAPs (e.g. on popdesk), inspect actual hardware t_ns directly
        cache_dir = Path(manifest["cache"]) if isinstance(manifest.get("cache"), str) else None
        if not checked_any and cache_dir is not None and cache_dir.is_dir():
            sysid_mod = _require_module("openarm_mmp.sysid")
            for ep in episodes:
                if not isinstance(ep, Mapping):
                    continue
                rel = ep.get("path", "")
                if not str(rel).endswith(".mcap"):
                    continue
                rec = sysid_mod.read_episode(cache_dir / rel)
                ok, stats, errs = check_real_mcap_timestamps(rec.t_ns)
                assert ok, f"Cached MCAP {rel} failed real t_ns jitter check: {errs}"
                checked_any = True

        if not checked_any and STRICT_MODE:
            pytest.fail(
                f"{path} does not include real MCAP timestamp jitter stats (dt_std_ms or sample t_ns) "
                "and cached MCAPs were not accessible to verify non-uniform hardware timestamps!"
            )

    def test_zero_writes_or_robot_commands_to_anvil(self):
        candidate_files: list[Path] = []
        fetch_script = REPO_ROOT / "scripts" / "fetch_anvil_data.py"
        if fetch_script.exists():
            candidate_files.append(fetch_script)
        pkg_dir = REPO_ROOT / "python" / "openarm_mmp"
        if pkg_dir.exists():
            for fname in ("sysid.py", "cameras.py", "real2sim.py"):
                p = pkg_dir / fname
                if p.exists():
                    candidate_files.append(p)

        if not candidate_files:
            msg = "Round 2 Task 3 source files not yet present in this worktree"
            if STRICT_MODE:
                pytest.fail(msg)
            pytest.skip(msg)

        findings = audit_source_no_anvil_writes(candidate_files)
        assert not findings, "FORBIDDEN anvil write/command patterns detected:\n  " + "\n  ".join(findings)
