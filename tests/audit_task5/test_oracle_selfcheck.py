"""Self-verification tests for the independent Task 5 visual & geometric oracle.

These tests verify our independent oracle math (plumb_bob / equidistant optics, URDF FK,
analytical ray-GL45 intersection, SSIM, HSV blue-cap detector, and anti-cheat traps) with
ZERO dependency on openarm_mmp.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from tests.audit_task5.oracle import (
    AUDIT_CLEAR_Q16,
    DEFAULT_HOME_Q16,
    EXPECTED_DISTORTION_MODELS,
    EXPECTED_PARENT_LINKS,
    POLICY_CAMERAS,
    IndependentOpenArmFK,
    analytical_bottle_cap_oracle,
    blue_cap_hsv_mask,
    build_bottle_cap_poses,
    compute_visual_metrics,
    discover_asset_paths,
    is_software_gl_renderer,
    load_independent_calibrations,
    mask_centroid_uv,
    pixels_to_unit_rays,
    project_world_points,
)


@pytest.fixture(scope="module")
def assets():
    return discover_asset_paths()


@pytest.fixture(scope="module")
def calibs(assets):
    return load_independent_calibrations(assets["calibrations_dir"])


@pytest.fixture(scope="module")
def fk(assets):
    return IndependentOpenArmFK(assets["urdf_path"])


@pytest.fixture(scope="module")
def nominal_bottle_base(assets):
    scene = json.loads(assets["scene_json"].read_text("utf-8"))
    return np.asarray(scene["bottle_live_base_m"], dtype=np.float64)


def test_calibrations_schema_and_optics_roundtrip(calibs):
    """Independent plumb_bob and equidistant forward/inverse projections must round-trip < 1e-8 px."""
    for name in POLICY_CAMERAS:
        cal = calibs[name]
        assert cal.distortion_model == EXPECTED_DISTORTION_MODELS[name]
        assert cal.parent_link == EXPECTED_PARENT_LINKS[name]
        assert cal.width == 640 and cal.height == 480
        R = cal.T_parent_cam[:3, :3]
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-6)
        assert abs(np.linalg.det(R) - 1.0) < 1e-6

        W, H = 320, 240
        rays, valid = pixels_to_unit_rays(cal, W, H)
        assert rays.shape == (H, W, 3)
        assert valid.shape == (H, W)
        # Unit ray lengths
        np.testing.assert_allclose(np.linalg.norm(rays, axis=-1), 1.0, atol=1e-12)
        if cal.distortion_model == "plumb_bob":
            assert valid.mean() == 1.0
        else:
            # Equidistant wrist fisheye lenses clip ~0.6–1.5% outer corners beyond monotone limit
            assert 0.95 < valid.mean() <= 1.0

        # Round-trip rays back through forward projection at z=1m in camera frame
        uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
        grid_uv = np.stack([uu, vv], axis=-1)[valid]
        pts_cam = rays[valid] * 0.5  # 50 cm along each ray
        uv_proj, vis, _ = project_world_points(cal, np.eye(4), pts_cam, W, H)
        assert vis.all()
        err = np.linalg.norm(uv_proj - grid_uv, axis=1)
        assert float(err.max()) < 1e-8, f"{name} round-trip error {err.max():.3e} px"


def test_audit_clear_pose_is_urdf_legal_and_frames_bottle_in_all_4_cams(fk, calibs, nominal_bottle_base):
    """AUDIT_CLEAR_Q16 must respect URDF joint limits and cleanly frame bottle+cap in all 4 cameras."""
    for name, val in zip(
        (
            "left_finger_joint1", "left_joint_1", "left_joint_2", "left_joint_3",
            "left_joint_4", "left_joint_5", "left_joint_6", "left_joint_7",
            "right_finger_joint1", "right_joint_1", "right_joint_2", "right_joint_3",
            "right_joint_4", "right_joint_5", "right_joint_6", "right_joint_7",
        ),
        AUDIT_CLEAR_Q16,
    ):
        lo, hi = fk.joint_limits[name]
        assert lo - 1e-6 <= val <= hi + 1e-6, f"{name}={val} outside [{lo}, {hi}]"

    link_poses = fk.fk(AUDIT_CLEAR_Q16)
    T_bot, T_cap = build_bottle_cap_poses(nominal_bottle_base)

    for cam in POLICY_CAMERAS:
        cal = calibs[cam]
        T_wc = link_poses[cal.parent_link] @ cal.T_parent_cam
        ora = analytical_bottle_cap_oracle(cal, T_wc, T_bot, T_cap, 320, 240)
        assert ora.cap_mask.sum() >= 250, f"{cam} cap mask too small: {ora.cap_mask.sum()}"
        assert ora.bottle_mask.sum() >= 400, f"{cam} bottle mask too small: {ora.bottle_mask.sum()}"
        assert ora.cap_centroid_uv is not None and ora.bottle_centroid_uv is not None
        # Ensure generous border margin so +3cm X, +2cm Z, +45 deg tilt stay unclipped
        cu, cv = ora.cap_centroid_uv
        assert 40.0 < cu < 280.0 and 40.0 < cv < 200.0, f"{cam} cap centroid too near border: {(cu, cv)}"
        # Optical depth must satisfy depth_m == range_m * ray_z identically
        hit = ora.cap_mask | ora.bottle_mask
        np.testing.assert_allclose(
            ora.depth_m[hit], ora.range_m[hit] * ora.rays_cam[hit, 2], atol=1e-12
        )


def test_oracle_catches_camera_swap_axis_flip_and_wrong_distortion(fk, calibs, nominal_bottle_base):
    """Adversarial self-test: proves our 2 px oracle catches common renderer cheats/bugs."""
    link_poses = fk.fk(AUDIT_CLEAR_Q16)
    T_bot0, T_cap0 = build_bottle_cap_poses(nominal_bottle_base)
    T_bot_x, T_cap_x = build_bottle_cap_poses(nominal_bottle_base, delta_xyz=(0.03, 0.0, 0.0))
    T_bot_z, T_cap_z = build_bottle_cap_poses(nominal_bottle_base, delta_xyz=(0.0, 0.0, 0.02))
    T_bot_t, T_cap_t = build_bottle_cap_poses(nominal_bottle_base, tilt_deg=45.0)

    # 1. Left vs right wrist camera swap MUST fail delta check by >> 2 px
    T_lw = link_poses["left_hand"] @ calibs["left_wrist_cam"].T_parent_cam
    T_rw = link_poses["right_hand"] @ calibs["right_wrist_cam"].T_parent_cam
    ora_lw0 = analytical_bottle_cap_oracle(calibs["left_wrist_cam"], T_lw, T_bot0, T_cap0, 320, 240)
    ora_lwx = analytical_bottle_cap_oracle(calibs["left_wrist_cam"], T_lw, T_bot_x, T_cap_x, 320, 240)
    ora_rw0 = analytical_bottle_cap_oracle(calibs["right_wrist_cam"], T_rw, T_bot0, T_cap0, 320, 240)
    ora_rwx = analytical_bottle_cap_oracle(calibs["right_wrist_cam"], T_rw, T_bot_x, T_cap_x, 320, 240)

    du_lw = ora_lwx.cap_centroid_uv - ora_lw0.cap_centroid_uv
    du_rw = ora_rwx.cap_centroid_uv - ora_rw0.cap_centroid_uv
    assert du_lw[0] < -5.0 and du_rw[0] > 5.0
    assert float(np.linalg.norm(du_lw - du_rw)) > 15.0  # Easily caught by 2 px gate

    # 2. Static/cached mask MUST fail +2cm Z and +45 deg tilt checks by >> 2 px
    for cam in POLICY_CAMERAS:
        cal = calibs[cam]
        T_wc = link_poses[cal.parent_link] @ cal.T_parent_cam
        o0 = analytical_bottle_cap_oracle(cal, T_wc, T_bot0, T_cap0, 320, 240)
        oz = analytical_bottle_cap_oracle(cal, T_wc, T_bot_z, T_cap_z, 320, 240)
        ot = analytical_bottle_cap_oracle(cal, T_wc, T_bot_t, T_cap_t, 320, 240)
        assert float(np.linalg.norm(oz.cap_centroid_uv - o0.cap_centroid_uv)) > 6.0
        assert float(np.linalg.norm(ot.cap_centroid_uv - o0.cap_centroid_uv)) > 15.0

    # 3. Flipped Y axis (OpenGL Y-up vs OpenCV Y-down) MUST fail by >> 2 px
    flipped_mask = ora_lw0.cap_mask[::-1, :]
    err_flip = float(np.linalg.norm(mask_centroid_uv(flipped_mask) - ora_lw0.cap_centroid_uv))
    # Even if near vertical center, +2cm Z flips delta sign!
    oz_lw = analytical_bottle_cap_oracle(calibs["left_wrist_cam"], T_lw, T_bot_z, T_cap_z, 320, 240)
    delta_flip = mask_centroid_uv(oz_lw.cap_mask[::-1, :]) - mask_centroid_uv(flipped_mask)
    delta_true = oz_lw.cap_centroid_uv - ora_lw0.cap_centroid_uv
    assert max(err_flip, float(np.linalg.norm(delta_flip - delta_true))) > 10.0


def test_photometric_metrics_and_hsv_blue_detector():
    """Verify independent SSIM, MAE, Histogram TV, HSV blue cap detection, and GL string filter."""
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    img[:, :16] = [40, 80, 210]   # Blue PP cap RGB
    img[:, 16:] = [230, 230, 225]  # White worktop paper
    fg = np.broadcast_to(np.arange(32)[None, :] < 16, (32, 32))
    m_same = compute_visual_metrics(img, img, foreground=fg)
    assert m_same["rgb_mae"] == 0.0
    assert m_same["ssim"] == pytest.approx(1.0, abs=1e-6)
    assert m_same["hist_tv"] == 0.0

    # Swapped BGR must fail blue HSV detector!
    blue_rgb = blue_cap_hsv_mask(img)
    blue_bgr = blue_cap_hsv_mask(img[..., ::-1])
    assert blue_rgb[:, :16].all() and not blue_rgb[:, 16:].any()
    assert not blue_bgr[:, :16].any()

    # Software GL detector
    assert is_software_gl_renderer("llvmpipe (LLVM 15.0.7, 256 bits)", "Mesa")
    assert is_software_gl_renderer("Mesa/X.org", "VMware, Inc.")
    assert not is_software_gl_renderer("NVIDIA RTX A6000/PCIe/SSE2", "NVIDIA Corporation")
    assert not is_software_gl_renderer("Apple M5 Pro", "Apple")


def test_analytical_gl45_oracle_matches_visual_npz_mesh_geometry(
    assets, fk, calibs, nominal_bottle_base
):
    """Cross-check analytical ray-GL45 oracle against actual visual.npz vertices (< 1.2 px, < 2 mm)."""
    vpath = assets.get("visual_npz")
    if vpath is None or not vpath.is_file():
        pytest.skip("visual.npz not present locally")

    data = np.load(vpath)
    groups = [str(g) for g in data["groups"]]
    cap_idx = groups.index("cap")
    bot_idx = groups.index("bottle")

    # Exact CPU barycentric Z-buffer rasterizer for visual.npz triangles (no pixel holes!)
    def _rasterize_mesh(verts_flat: np.ndarray, T_world_obj: np.ndarray, cal, T_wc, W: int, H: int):
        tris_local = verts_flat.reshape(-1, 3, 3)
        tris_w = tris_local @ T_world_obj[:3, :3].T + T_world_obj[:3, 3]
        uv, _, pts_cam = project_world_points(cal, T_wc, tris_w.reshape(-1, 3), W, H)
        uv = uv.reshape(-1, 3, 2)
        z = pts_cam[:, 2].reshape(-1, 3)
        valid_tri = np.all(z > 0.01, axis=1) & np.all(np.isfinite(uv.reshape(-1, 6)), axis=1)
        uv = uv[valid_tri]
        z = z[valid_tri]
        z_buf = np.full((H, W), np.inf, dtype=np.float64)
        for t_idx in range(len(uv)):
            x0, y0 = uv[t_idx, 0]
            x1, y1 = uv[t_idx, 1]
            x2, y2 = uv[t_idx, 2]
            denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            if abs(denom) < 1e-6:
                continue
            xmin = max(0, int(math.floor(min(x0, x1, x2))))
            xmax = min(W - 1, int(math.ceil(max(x0, x1, x2))))
            ymin = max(0, int(math.floor(min(y0, y1, y2))))
            ymax = min(H - 1, int(math.ceil(max(y0, y1, y2))))
            if xmin > xmax or ymin > ymax:
                continue
            xs = np.arange(xmin, xmax + 1, dtype=np.float64)[None, :]
            ys = np.arange(ymin, ymax + 1, dtype=np.float64)[:, None]
            w0 = ((y1 - y2) * (xs - x2) + (x2 - x1) * (ys - y2)) / denom
            w1 = ((y2 - y0) * (xs - x2) + (x0 - x2) * (ys - y2)) / denom
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not np.any(inside):
                continue
            z_interp = w0 * z[t_idx, 0] + w1 * z[t_idx, 1] + w2 * z[t_idx, 2]
            patch = z_buf[ymin : ymax + 1, xmin : xmax + 1]
            patch[inside] = np.minimum(patch[inside], z_interp[inside])
        return z_buf

    cap_raw = data["opaque"][data["opaque"][:, 12].astype(int) == cap_idx, :3].astype(np.float64)
    bot_raw = np.vstack(
        [
            data["glass"][data["glass"][:, 12].astype(int) == bot_idx, :3],
            data["opaque"][data["opaque"][:, 12].astype(int) == bot_idx, :3],
        ]
    ).astype(np.float64)

    link_poses = fk.fk(AUDIT_CLEAR_Q16)
    W, H = 320, 240
    for delta_xyz, tilt_deg in (
        ((0.0, 0.0, 0.0), 0.0),
        ((0.03, 0.0, 0.0), 0.0),
        ((0.0, 0.0, 0.02), 0.0),
        ((0.0, 0.0, 0.0), 45.0),
    ):
        T_bot, T_cap = build_bottle_cap_poses(
            nominal_bottle_base, delta_xyz=delta_xyz, tilt_deg=tilt_deg
        )

        for cam in POLICY_CAMERAS:
            cal = calibs[cam]
            T_wc = link_poses[cal.parent_link] @ cal.T_parent_cam
            ora = analytical_bottle_cap_oracle(cal, T_wc, T_bot, T_cap, W, H)

            z_buf_cap = _rasterize_mesh(cap_raw, T_cap, cal, T_wc, W, H)
            z_buf_bot = _rasterize_mesh(bot_raw, T_bot, cal, T_wc, W, H)
            mesh_cap_mask = np.isfinite(z_buf_cap) & (z_buf_cap <= z_buf_bot)
            mesh_bot_mask = np.isfinite(z_buf_bot) & (z_buf_bot < z_buf_cap)

            cap_c_err = float(
                np.linalg.norm(mask_centroid_uv(mesh_cap_mask) - ora.cap_centroid_uv)
            )
            assert cap_c_err < 1.0, (
                f"{cam} (delta={delta_xyz}, tilt={tilt_deg}): "
                f"analytical vs visual.npz cap centroid diff {cap_c_err:.2f} px"
            )
            both_cap = mesh_cap_mask & ora.cap_mask
            med_z_mm = float(np.median(np.abs(z_buf_cap[both_cap] - ora.depth_m[both_cap]))) * 1000.0
            assert med_z_mm < 1.5, (
                f"{cam} (delta={delta_xyz}, tilt={tilt_deg}): "
                f"analytical vs visual.npz cap depth diff {med_z_mm:.2f} mm"
            )

            bot_c_err = float(
                np.linalg.norm(mask_centroid_uv(mesh_bot_mask) - ora.bottle_centroid_uv)
            )
            assert bot_c_err < 1.0, (
                f"{cam} (delta={delta_xyz}, tilt={tilt_deg}): "
                f"analytical vs visual.npz bottle centroid diff {bot_c_err:.2f} px"
            )
            both_bot = mesh_bot_mask & ora.bottle_mask
            med_bot_mm = (
                float(np.median(np.abs(z_buf_bot[both_bot] - ora.depth_m[both_bot]))) * 1000.0
            )
            assert med_bot_mm < 1.5, (
                f"{cam} (delta={delta_xyz}, tilt={tilt_deg}): "
                f"analytical vs visual.npz bottle depth diff {med_bot_mm:.2f} mm"
            )
