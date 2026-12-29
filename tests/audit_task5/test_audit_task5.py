"""Adversarial Photorealism, Calibration, Depth, Throughput, and Anti-Cheat Audit Suite (Task 5).

Independently audits Astra's Task 5 deliverables:
  - ``python/openarm_mmp/renderer.py``
  - ``python/openarm_mmp/webapp/``
  - ``scripts/benchmark_visual.py``

Five audit pillars (all geometry, optics, FK, SSIM, and HSV detectors live in
``tests/audit_task5/oracle.py`` with ZERO shared math with ``openarm_mmp``):
  1. Genuine Hardware EGL Audit (NVIDIA RTX A6000 on popdesk, NO llvmpipe/Mesa fallback)
  2. Camera Calibration & Geometry Alignment Audit (+3 cm X, +2 cm Z, +45 deg tilt within 2 px)
  3. Photorealism & Visual Gap Audit (4 distinct views, blue cap/glass/worktop/robot, ISP delta,
     visual_gap.md baseline & anti-fake-image / anti-static-plate traps)
  4. Depth & Segmentation Integrity Audit (< 5 mm metric depth/range accuracy, 5 clean semantic IDs)
  5. Honest Throughput, Webapp, & Non-Interference Audit (moving poses, flock mutex, protected
     popdesk ports 8780/8767/8299 untouched, anvil read-only)
"""

from __future__ import annotations

import ctypes
import importlib
import inspect
import json
import math
import os
import platform
import re
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.audit_task5.oracle import (
    ANVIL_READONLY_IP,
    AUDIT_CLEAR_Q16,
    AUDIT_MOVED_Q16,
    EXPECTED_DISTORTION_MODELS,
    EXPECTED_PARENT_LINKS,
    FORBIDDEN_POPDESK_PORTS,
    GPU_BENCH_LOCK_PATH,
    POLICY_CAMERAS,
    SEG_BACKGROUND,
    SEG_BOTTLE,
    SEG_CAP,
    SEG_ROBOT,
    SEG_WORKCELL,
    VISUAL_GAP_BASELINE,
    IndependentOpenArmFK,
    analytical_bottle_cap_oracle,
    blue_cap_hsv_mask,
    build_bottle_cap_poses,
    compute_visual_metrics,
    discover_asset_paths,
    erode_mask,
    is_software_gl_renderer,
    load_independent_calibrations,
    mask_centroid_uv,
    pixels_to_unit_rays,
    repo_root,
    rotation_error_rad,
    tcp_port_is_open,
)

# ---------------------------------------------------------------------------
# Strict Target Introspection (fails loudly when Task 5 code is missing)
# ---------------------------------------------------------------------------
def _import_renderer():
    try:
        return importlib.import_module("openarm_mmp.renderer")
    except ModuleNotFoundError as exc:
        pytest.fail(
            f"Task 5 renderer module 'openarm_mmp.renderer' is missing or not importable: {exc}"
        )


def _renderer_cls(mod):
    for attr in ("WorkcellRenderer", "PhotorealRenderer", "Renderer"):
        cls = getattr(mod, attr, None)
        if cls is not None:
            return cls
    pytest.fail("openarm_mmp.renderer must expose WorkcellRenderer")


def _find_visual_profile(mod) -> Path:
    candidates: list[Path] = []
    default_prof = getattr(mod, "DEFAULT_VISUAL_PROFILE", None)
    if default_prof is not None:
        candidates.append(Path(default_prof))
    root = repo_root()
    candidates.extend(
        [
            root / "configs/visual_profile.npz",
            root / "python/openarm_mmp/configs/visual_profile.npz",
        ]
    )
    for p in candidates:
        if p.is_file():
            return p
    pytest.fail(
        f"Fitted visual_profile.npz not found. Checked: {[str(c) for c in candidates]}"
    )


def _open_renderer(mod, **requested_kwargs):
    """Instantiate WorkcellRenderer cleanly while preserving explicit keyword arguments."""
    cls = _renderer_cls(mod)
    sig = inspect.signature(cls.__init__)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs = {}
    for k, v in requested_kwargs.items():
        if has_var_kw or k in params:
            kwargs[k] = v
    return cls(**kwargs)


def _frame_fields(frame: Any) -> dict[str, Any]:
    """Normalize CameraRender dataclass or mapping into a standard dict."""
    if isinstance(frame, dict):
        return {
            "rgb": np.asarray(frame["rgb"]),
            "depth_m": None if frame.get("depth_m") is None else np.asarray(frame["depth_m"]),
            "range_m": None if frame.get("range_m") is None else np.asarray(frame["range_m"]),
            "segmentation": (
                None if frame.get("segmentation") is None else np.asarray(frame["segmentation"])
            ),
            "valid": np.asarray(frame["valid"], dtype=bool),
            "T_world_cam": np.asarray(frame["T_world_cam"], dtype=np.float64),
        }
    return {
        "rgb": np.asarray(frame.rgb),
        "depth_m": None if getattr(frame, "depth_m", None) is None else np.asarray(frame.depth_m),
        "range_m": None if getattr(frame, "range_m", None) is None else np.asarray(frame.range_m),
        "segmentation": (
            None
            if getattr(frame, "segmentation", None) is None
            else np.asarray(frame.segmentation)
        ),
        "valid": np.asarray(frame.valid, dtype=bool),
        "T_world_cam": np.asarray(frame.T_world_cam, dtype=np.float64),
    }


def _render_with_poses(
    rig,
    link_poses: dict[str, np.ndarray],
    *,
    cameras: tuple[str, ...] | list[str] = POLICY_CAMERAS,
    aux: bool = True,
    camera_overrides: dict[str, np.ndarray] | None = None,
) -> dict[str, dict[str, Any]]:
    kwargs: dict[str, Any] = {"cameras": list(cameras), "aux": aux}
    if camera_overrides is not None:
        kwargs["camera_overrides"] = camera_overrides
    raw = rig.render(link_poses, **kwargs)
    return {cam: _frame_fields(raw[cam]) for cam in cameras}


# ---------------------------------------------------------------------------
# Shared Audit Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def oracle_assets():
    return discover_asset_paths()


@pytest.fixture(scope="module")
def oracle_calibs(oracle_assets):
    return load_independent_calibrations(oracle_assets["calibrations_dir"])


@pytest.fixture(scope="module")
def oracle_fk(oracle_assets):
    return IndependentOpenArmFK(oracle_assets["urdf_path"])


@pytest.fixture(scope="module")
def nominal_bottle_base(oracle_assets):
    scene = json.loads(oracle_assets["scene_json"].read_text("utf-8"))
    return np.asarray(scene["bottle_live_base_m"], dtype=np.float64)


@pytest.fixture(scope="module")
def renderer_mod():
    return _import_renderer()


@pytest.fixture(scope="module")
def fitted_rig(renderer_mod):
    profile = _find_visual_profile(renderer_mod)
    with _open_renderer(
        renderer_mod,
        overview=False,
        cameras=POLICY_CAMERAS,
        visual_profile=profile,
    ) as rig:
        yield rig


@pytest.fixture(scope="module")
def legacy_rig(renderer_mod):
    with _open_renderer(
        renderer_mod,
        overview=False,
        cameras=POLICY_CAMERAS,
        visual_profile=None,
    ) as rig:
        yield rig


def _make_scene_poses(
    fk: IndependentOpenArmFK,
    q16: np.ndarray,
    base_xyz: np.ndarray,
    *,
    delta_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    tilt_deg: float = 0.0,
    cap_extra_z_m: float = 0.0,
    cap_spin_rad: float = 0.0,
) -> dict[str, np.ndarray]:
    poses = fk.fk(q16)
    T_bot, T_cap = build_bottle_cap_poses(
        base_xyz,
        delta_xyz=delta_xyz,
        tilt_deg=tilt_deg,
        cap_extra_z_m=cap_extra_z_m,
        cap_spin_rad=cap_spin_rad,
    )
    poses["bottle"] = T_bot
    poses["cap"] = T_cap
    return poses


# ===========================================================================
# PILLAR 1: GENUINE HARDWARE EGL AUDIT
# ===========================================================================
class TestPillar1HardwareEGL:
    def test_hardware_egl_nvidia_gpu_no_software_fallback(self, fitted_rig):
        """Renderer MUST use hardware GPU (NVIDIA RTX A6000 on popdesk), never llvmpipe/Mesa."""
        ctx = getattr(fitted_rig, "ctx", None)
        assert ctx is not None, "WorkcellRenderer must expose ModernGL context as .ctx"
        with ctx:
            info = ctx.info
            gl_renderer = str(info.get("GL_RENDERER", ""))
            gl_vendor = str(info.get("GL_VENDOR", ""))
            gl_version = str(info.get("GL_VERSION", ""))
            gl_error = ctx.error

            assert gl_renderer.strip(), "GL_RENDERER string is empty"
            assert not is_software_gl_renderer(gl_renderer, gl_vendor), (
                f"FORBIDDEN CPU software OpenGL fallback detected: "
                f"GL_RENDERER={gl_renderer!r}, GL_VENDOR={gl_vendor!r}"
            )
            assert gl_error == "GL_NO_ERROR", f"OpenGL error state: {gl_error}"

            if sys.platform.startswith("linux"):
                assert "nvidia" in gl_renderer.lower() or "nvidia" in gl_vendor.lower(), (
                    f"Expected NVIDIA hardware GPU on Linux, got {gl_vendor!r} / {gl_renderer!r}"
                )
                expected_gpu = os.environ.get("AUDIT_EXPECTED_GPU", "RTX A6000")
                host = socket.gethostname().lower()
                if "popdesk" in host or "AUDIT_EXPECTED_GPU" in os.environ:
                    assert expected_gpu.lower() in gl_renderer.lower(), (
                        f"Expected {expected_gpu!r} on {host}, got GL_RENDERER={gl_renderer!r}"
                    )

                # Verify genuine active EGL display (catches silent X11 :0 fallback)
                egl = ctypes.CDLL("libEGL.so.1")
                egl.eglGetCurrentDisplay.restype = ctypes.c_void_p
                display = egl.eglGetCurrentDisplay()
                assert display, (
                    "libEGL eglGetCurrentDisplay() returned NULL on Linux! "
                    "Renderer must use headless EGL backend, not X11."
                )

    def test_linux_egl_backend_selection_honors_device_index(self, renderer_mod, monkeypatch):
        """Setting GLCONTEXT_DEVICE_INDEX on Linux must explicitly select backend='egl'."""
        cls = _renderer_cls(renderer_mod)
        create_ctx = getattr(cls, "_create_context", None)
        if create_ctx is None:
            pytest.fail("WorkcellRenderer should expose _create_context() for EGL auditability")

        captured: dict[str, Any] = {}

        class _FakeCtx:
            info = {"GL_RENDERER": "NVIDIA RTX A6000/PCIe/SSE2", "GL_VENDOR": "NVIDIA Corporation"}

            def release(self):
                pass

        def fake_standalone(**kwargs):
            captured.update(kwargs)
            return _FakeCtx()

        monkeypatch.setattr(renderer_mod.sys, "platform", "linux")
        monkeypatch.setenv("GLCONTEXT_DEVICE_INDEX", "0")
        monkeypatch.setattr(renderer_mod.moderngl, "create_standalone_context", fake_standalone)

        class _FakeEGL:
            class _Fn:
                restype = None

                def __call__(self):
                    return 1

            eglGetCurrentDisplay = _Fn()

        if hasattr(renderer_mod, "ctypes"):
            monkeypatch.setattr(renderer_mod.ctypes, "CDLL", lambda _lib: _FakeEGL())
        cls._create_context()
        assert captured.get("backend") == "egl", (
            f"Linux context with GLCONTEXT_DEVICE_INDEX must request backend='egl', got {captured}"
        )


# ===========================================================================
# PILLAR 2: CAMERA CALIBRATION & GEOMETRY ALIGNMENT AUDIT (<= 2 px)
# ===========================================================================
class TestPillar2CalibrationAndGeometry:
    def test_extrinsics_and_lens_validity_match_dec9_calibration(
        self, fitted_rig, oracle_fk, oracle_calibs, nominal_bottle_base
    ):
        """Renderer T_world_cam and valid masks must match independent Dec 9 calibration."""
        poses = _make_scene_poses(oracle_fk, AUDIT_CLEAR_Q16, nominal_bottle_base)
        frames = _render_with_poses(fitted_rig, poses, aux=True)

        for cam in POLICY_CAMERAS:
            cal = oracle_calibs[cam]
            assert cal.distortion_model == EXPECTED_DISTORTION_MODELS[cam]
            assert cal.parent_link == EXPECTED_PARENT_LINKS[cam]

            T_expected = poses[cal.parent_link] @ cal.T_parent_cam
            T_got = frames[cam]["T_world_cam"]
            pos_err_mm = float(np.linalg.norm(T_got[:3, 3] - T_expected[:3, 3])) * 1000.0
            rot_err_deg = math.degrees(rotation_error_rad(T_got[:3, :3], T_expected[:3, :3]))
            assert pos_err_mm < 0.5, f"{cam} T_world_cam translation mismatch: {pos_err_mm:.3f} mm"
            assert rot_err_deg < 0.05, f"{cam} T_world_cam rotation mismatch: {rot_err_deg:.4f} deg"

            H, W = frames[cam]["rgb"].shape[:2]
            _, valid_oracle = pixels_to_unit_rays(cal, W, H)
            valid_got = frames[cam]["valid"]
            inter = float(np.logical_and(valid_oracle, valid_got).sum())
            union = float(np.logical_or(valid_oracle, valid_got).sum())
            iou = inter / max(union, 1.0)
            assert iou > 0.995, (
                f"{cam} ({cal.distortion_model}) lens valid-mask mismatch vs Dec 9 oracle: IoU={iou:.5f}"
            )

    @pytest.mark.parametrize(
        "label,delta_xyz,tilt_deg",
        [
            ("delta_x_+3cm", (0.03, 0.0, 0.0), 0.0),
            ("delta_z_+2cm", (0.0, 0.0, 0.02), 0.0),
            ("tilt_+45deg", (0.0, 0.0, 0.0), 45.0),
        ],
    )
    def test_known_world_deltas_match_analytical_projection_within_2px(
        self,
        fitted_rig,
        oracle_fk,
        oracle_calibs,
        nominal_bottle_base,
        label,
        delta_xyz,
        tilt_deg,
    ):
        """Moving bottle+cap by +3cm X, +2cm Z, and +45 deg tilt MUST shift centroids <= 2 px in all 4 cams."""
        poses_nom = _make_scene_poses(oracle_fk, AUDIT_CLEAR_Q16, nominal_bottle_base)
        poses_mod = _make_scene_poses(
            oracle_fk, AUDIT_CLEAR_Q16, nominal_bottle_base, delta_xyz=delta_xyz, tilt_deg=tilt_deg
        )
        # Keep exact Dec 9 FK wrist & fixed camera poses via camera_overrides while parking robot
        # links out of frame so gripper fingers do not occlude the glass bottle in wrist views,
        # isolating pure optical calibration & geometric projection accuracy to <= 2.0 px.
        cam_poses = {
            cam: poses_nom[oracle_calibs[cam].parent_link] @ oracle_calibs[cam].T_parent_cam
            for cam in POLICY_CAMERAS
        }
        for pdict in (poses_nom, poses_mod):
            for k in list(pdict):
                if k not in ("world", "static", "bottle", "cap"):
                    T = pdict[k].copy()
                    T[2, 3] += 5.0
                    pdict[k] = T
        frames_nom = _render_with_poses(fitted_rig, poses_nom, aux=True, camera_overrides=cam_poses)
        frames_mod = _render_with_poses(fitted_rig, poses_mod, aux=True, camera_overrides=cam_poses)

        for cam in POLICY_CAMERAS:
            cal = oracle_calibs[cam]
            T_wc = cam_poses[cam]
            H, W = frames_nom[cam]["rgb"].shape[:2]

            ora_nom = analytical_bottle_cap_oracle(
                cal, T_wc, poses_nom["bottle"], poses_nom["cap"], W, H
            )
            ora_mod = analytical_bottle_cap_oracle(
                cal, T_wc, poses_mod["bottle"], poses_mod["cap"], W, H
            )

            for part_name, seg_id, ora_c0, ora_c1, ora_m1 in (
                ("cap", SEG_CAP, ora_nom.cap_centroid_uv, ora_mod.cap_centroid_uv, ora_mod.cap_mask),
                (
                    "bottle",
                    SEG_BOTTLE,
                    ora_nom.bottle_centroid_uv,
                    ora_mod.bottle_centroid_uv,
                    ora_mod.bottle_mask,
                ),
            ):
                seg0 = frames_nom[cam]["segmentation"] == seg_id
                seg1 = frames_mod[cam]["segmentation"] == seg_id
                assert seg0.sum() >= 50, f"{cam} nominal {part_name} mask too small ({seg0.sum()} px)"
                assert seg1.sum() >= 50, f"{cam} {label} {part_name} mask too small ({seg1.sum()} px)"

                c0 = mask_centroid_uv(seg0)
                c1 = mask_centroid_uv(seg1)
                abs_err0 = float(np.linalg.norm(c0 - ora_c0))
                abs_err1 = float(np.linalg.norm(c1 - ora_c1))
                delta_render = c1 - c0
                delta_oracle = ora_c1 - ora_c0
                delta_err = float(np.linalg.norm(delta_render - delta_oracle))

                assert abs_err0 <= 2.0, (
                    f"{cam} nominal {part_name} centroid error {abs_err0:.2f} px > 2.0 px "
                    f"(render={c0.round(2)}, oracle={ora_c0.round(2)})"
                )
                assert abs_err1 <= 2.0, (
                    f"{cam} {label} {part_name} centroid error {abs_err1:.2f} px > 2.0 px "
                    f"(render={c1.round(2)}, oracle={ora_c1.round(2)})"
                )
                assert delta_err <= 2.0, (
                    f"{cam} {label} {part_name} delta shift error {delta_err:.2f} px > 2.0 px "
                    f"(render_delta={delta_render.round(2)}, oracle_delta={delta_oracle.round(2)})"
                )

                # Mask IoU sanity against analytical silhouette (catches scaled/mirrored meshes)
                if part_name == "cap":
                    iou = float(np.logical_and(seg1, ora_m1).sum()) / float(
                        np.logical_or(seg1, ora_m1).sum()
                    )
                    assert iou >= 0.80, (
                        f"{cam} {label} cap mask IoU vs analytical cylinder is only {iou:.3f} (< 0.80)"
                    )

            # Directional anti-swap & anti-axis-flip assertions on cap shift
            cap_delta = mask_centroid_uv(frames_mod[cam]["segmentation"] == SEG_CAP) - mask_centroid_uv(
                frames_nom[cam]["segmentation"] == SEG_CAP
            )
            if label == "delta_x_+3cm":
                if cam == "left_wrist_cam":
                    assert cap_delta[0] < -5.0, (
                        f"left_wrist_cam +3cm X must shift LEFT (du < -5), got {cap_delta}"
                    )
                elif cam == "right_wrist_cam":
                    assert cap_delta[0] > 5.0, (
                        f"right_wrist_cam +3cm X must shift RIGHT (du > +5), got {cap_delta}"
                    )
            elif label == "delta_z_+2cm":
                assert cap_delta[1] < -4.0, (
                    f"{cam} +2cm Z must shift UP in image (dv < -4), got {cap_delta}"
                )

    def test_wrist_camera_follows_fk_while_fixed_cameras_stay_anchored(
        self, fitted_rig, oracle_fk, oracle_calibs, nominal_bottle_base
    ):
        """Moving arms must shift wrist views analytically while fixed cameras keep bottle fixed."""
        poses_a = _make_scene_poses(oracle_fk, AUDIT_CLEAR_Q16, nominal_bottle_base)
        poses_b = _make_scene_poses(oracle_fk, AUDIT_MOVED_Q16, nominal_bottle_base)
        frames_a = _render_with_poses(fitted_rig, poses_a, aux=True)
        frames_b = _render_with_poses(fitted_rig, poses_b, aux=True)

        for cam in ("waist_cam", "chest_cam"):
            ca = mask_centroid_uv(frames_a[cam]["segmentation"] == SEG_CAP)
            cb = mask_centroid_uv(frames_b[cam]["segmentation"] == SEG_CAP)
            assert float(np.linalg.norm(cb - ca)) < 0.5, (
                f"Fixed camera {cam} cap centroid drifted {cb - ca} px when only arms moved!"
            )

        for cam in ("left_wrist_cam", "right_wrist_cam"):
            cal = oracle_calibs[cam]
            H, W = frames_b[cam]["rgb"].shape[:2]
            T_wc_b = poses_b[cal.parent_link] @ cal.T_parent_cam
            ora_b = analytical_bottle_cap_oracle(
                cal, T_wc_b, poses_b["bottle"], poses_b["cap"], W, H
            )
            seg_b = frames_b[cam]["segmentation"] == SEG_CAP
            if ora_b.cap_centroid_uv is not None and ora_b.cap_mask.sum() >= 50:
                assert seg_b.sum() >= 40, f"{cam} lost cap after arm motion"
                err = float(np.linalg.norm(mask_centroid_uv(seg_b) - ora_b.cap_centroid_uv))
                assert err <= 2.0, f"{cam} cap centroid error after arm motion: {err:.2f} px"
            # RGB must change significantly on moving wrist camera
            mae = float(
                np.abs(
                    frames_a[cam]["rgb"].astype(np.float32) - frames_b[cam]["rgb"].astype(np.float32)
                ).mean()
            )
            assert mae > 10.0, f"Moving {cam} RGB barely changed (MAE={mae:.2f}) — cached frame?"


# ===========================================================================
# PILLAR 3: PHOTOREALISM & VISUAL GAP AUDIT
# ===========================================================================
class TestPillar3PhotorealismAndVisualGap:
    def test_four_views_distinct_nonblank_and_rgb_matches_semantics(
        self, fitted_rig, oracle_fk, nominal_bottle_base
    ):
        """All 4 views must be distinct, high dynamic range, with blue PP cap, glass, worktop, robot."""
        poses = _make_scene_poses(oracle_fk, AUDIT_CLEAR_Q16, nominal_bottle_base)
        frames = _render_with_poses(fitted_rig, poses, aux=True)

        for cam in POLICY_CAMERAS:
            f = frames[cam]
            rgb = f["rgb"]
            valid = f["valid"]
            seg = f["segmentation"]

            assert rgb.ndim == 3 and rgb.shape[2] == 3 and rgb.dtype == np.uint8
            valid_px = rgb[valid].astype(np.float32)
            assert valid_px.std(axis=0).min() > 15.0, (
                f"{cam} low channel std {valid_px.std(axis=0)} (blank/washed-out render)"
            )
            p02, p98 = np.percentile(valid_px, [2, 98])
            assert (p98 - p02) > 80.0, (
                f"{cam} dynamic range p98-p02={p98 - p02:.1f} too flat (< 80)"
            )
            clipped = float(
                np.mean((valid_px.max(axis=1) >= 254.0) | (valid_px.min(axis=1) <= 1.0))
            )
            assert clipped < 0.45, f"{cam} excessive clipped/black pixels ({clipped:.1%})"

            # Cross-modal RGB vs SEG_CAP check: PP cap MUST be visibly blue (catches BGR swap!)
            cap_mask = seg == SEG_CAP
            assert cap_mask.sum() >= 100, f"{cam} cap not visible ({cap_mask.sum()} px)"
            cap_rgb = rgb[cap_mask].astype(np.float32)
            mean_r, mean_g, mean_b = cap_rgb.mean(axis=0)
            assert mean_b > mean_r + 25.0 and mean_b > mean_g + 15.0, (
                f"{cam} SEG_CAP pixels are NOT blue! mean RGB=({mean_r:.1f}, {mean_g:.1f}, {mean_b:.1f}) "
                "(BGR channel swap or missing cap shader?)"
            )
            blue_frac = float(blue_cap_hsv_mask(rgb)[cap_mask].mean())
            assert blue_frac >= 0.40, (
                f"{cam} only {blue_frac:.1%} of SEG_CAP pixels match HSV blue PP cap (< 40%)"
            )

            # Bottle glass visible (at AUDIT_CLEAR_Q16 right gripper partially occludes bottle body)
            bottle_mask = seg == SEG_BOTTLE
            min_bot_px = 10 if cam == "right_wrist_cam" else 100
            assert bottle_mask.sum() >= min_bot_px, (
                f"{cam} bottle glass not visible ({bottle_mask.sum()} px < {min_bot_px})"
            )
            if bottle_mask.sum() >= 50:
                assert rgb[bottle_mask].astype(np.float32).std() > 8.0, (
                    f"{cam} bottle glass region has near-zero contrast"
                )

            # Worktop / workcell visible & textured in fixed views
            workcell_mask = seg == SEG_WORKCELL
            assert workcell_mask.sum() >= 500, f"{cam} workcell not visible"
            if cam in ("waist_cam", "chest_cam"):
                assert rgb[workcell_mask].astype(np.float32).std() > 12.0, (
                    f"{cam} workcell/worktop appears flat/untextured"
                )

            # Robot foreground visible with non-constant shading
            robot_mask = seg == SEG_ROBOT
            if cam in ("waist_cam", "chest_cam"):
                assert robot_mask.sum() >= 500, f"{cam} robot foreground missing ({robot_mask.sum()} px)"
                assert rgb[robot_mask].astype(np.float32).std() > 8.0, (
                    f"{cam} robot foreground has flat/constant shading"
                )

        # Pairwise distinctness across all 4 cameras (no duplicated buffers)
        for i, cam_a in enumerate(POLICY_CAMERAS):
            for cam_b in POLICY_CAMERAS[i + 1 :]:
                m = compute_visual_metrics(frames[cam_a]["rgb"], frames[cam_b]["rgb"])
                assert m["rgb_mae"] > 15.0 and m["ssim"] < 0.85, (
                    f"Cameras {cam_a} and {cam_b} are suspiciously similar: "
                    f"MAE={m['rgb_mae']:.2f}, SSIM={m['ssim']:.3f}"
                )

    def test_fitted_isp_profile_integrity_delta_and_anti_static_plate(
        self, renderer_mod, fitted_rig, legacy_rig, oracle_fk, nominal_bottle_base
    ):
        """Fitted visual_profile.npz must be monotone, alter RGB > 10 levels, preserve geometry, and render live foreground."""
        profile_path = _find_visual_profile(renderer_mod)
        plates: dict[str, np.ndarray] = {}
        with np.load(profile_path) as data:
            meta = json.loads(str(data["metadata"]))
            assert "cameras" in meta, "visual_profile.npz metadata missing 'cameras'"
            for cam in POLICY_CAMERAS:
                params = meta["cameras"][cam]
                tone = data[f"{cam}_tone"]
                assert tone.shape == (256, 3), f"{cam}_tone shape {tone.shape} != (256, 3)"
                assert np.all(np.diff(tone.astype(np.int32), axis=0) >= 0), (
                    f"{cam}_tone LUT is non-monotone!"
                )
                assert 1 <= params["quality"] <= 100
                assert -1.0 <= params["exposure"] <= 0.0
                if "wrist" in cam:
                    planes = data[f"{cam}_planes"]
                    assert planes.shape[0] == 6
                    assert float((planes[..., 3] > 0).mean()) > 0.15
                else:
                    plate = data[f"{cam}_plate"]
                    assert plate.shape == (240, 320, 3)
                    assert float(plate.std()) > 35.0
                    plates[cam] = plate

        poses = _make_scene_poses(oracle_fk, AUDIT_CLEAR_Q16, nominal_bottle_base)
        fit_frames = _render_with_poses(fitted_rig, poses, aux=True)
        leg_frames = _render_with_poses(legacy_rig, poses, aux=True)
        rgb_only = fitted_rig.render_rgb(poses, cameras=list(POLICY_CAMERAS))

        for cam in POLICY_CAMERAS:
            # ISP must NEVER alter metric depth, range, segmentation, or valid masks
            np.testing.assert_array_equal(fit_frames[cam]["depth_m"], leg_frames[cam]["depth_m"])
            if fit_frames[cam]["range_m"] is not None and leg_frames[cam]["range_m"] is not None:
                np.testing.assert_array_equal(
                    fit_frames[cam]["range_m"], leg_frames[cam]["range_m"]
                )
            np.testing.assert_array_equal(
                fit_frames[cam]["segmentation"], leg_frames[cam]["segmentation"]
            )
            np.testing.assert_array_equal(fit_frames[cam]["valid"], leg_frames[cam]["valid"])
            # RGB-only fast path must equal full render RGB bit-for-bit
            np.testing.assert_array_equal(fit_frames[cam]["rgb"], np.asarray(rgb_only[cam]))

            # Fitted ISP must change RGB measurably vs raw legacy mode
            isp_delta = float(
                np.abs(
                    fit_frames[cam]["rgb"].astype(np.float32)
                    - leg_frames[cam]["rgb"].astype(np.float32)
                ).mean()
            )
            assert isp_delta > 10.0, (
                f"{cam} fitted ISP RGB barely differs from legacy (MAE={isp_delta:.2f} <= 10.0)"
            )

            # Anti-static-plate trap: foreground pixels must NOT just be the background plate
            if cam in plates:
                fg = fit_frames[cam]["segmentation"] >= SEG_ROBOT
                plate_resized = plates[cam]
                if plate_resized.shape[:2] == fit_frames[cam]["rgb"].shape[:2]:
                    fg_vs_plate = float(
                        np.abs(
                            fit_frames[cam]["rgb"][fg].astype(np.float32)
                            - plate_resized[fg].astype(np.float32)
                        ).mean()
                    )
                    assert fg_vs_plate > 15.0, (
                        f"{cam} foreground matches static plate too closely (MAE={fg_vs_plate:.2f})"
                    )

        # Anti-pre-saved-image trap: moving bottle +6cm X, +5cm Y must change fitted RGB at old & new masks
        poses_far = _make_scene_poses(
            oracle_fk, AUDIT_CLEAR_Q16, nominal_bottle_base, delta_xyz=(0.06, 0.05, 0.0)
        )
        fit_far = _render_with_poses(fitted_rig, poses_far, aux=True)
        for cam in ("waist_cam", "chest_cam"):
            old_cap = fit_frames[cam]["segmentation"] == SEG_CAP
            new_cap = fit_far[cam]["segmentation"] == SEG_CAP
            diff_old = float(
                np.abs(
                    fit_frames[cam]["rgb"][old_cap].astype(np.float32)
                    - fit_far[cam]["rgb"][old_cap].astype(np.float32)
                ).mean()
            )
            diff_new = float(
                np.abs(
                    fit_frames[cam]["rgb"][new_cap].astype(np.float32)
                    - fit_far[cam]["rgb"][new_cap].astype(np.float32)
                ).mean()
            )
            assert diff_old > 15.0 and diff_new > 15.0, (
                f"{cam} moving bottle did not update fitted RGB cleanly "
                f"(old_cap diff={diff_old:.1f}, new_cap diff={diff_new:.1f})"
            )

        # Moving wrist parallax on background workcell pixels
        poses_moved = _make_scene_poses(oracle_fk, AUDIT_MOVED_Q16, nominal_bottle_base)
        fit_moved = _render_with_poses(fitted_rig, poses_moved, aux=True)
        for cam in ("left_wrist_cam", "right_wrist_cam"):
            wall = (fit_frames[cam]["segmentation"] == SEG_WORKCELL) & (
                fit_moved[cam]["segmentation"] == SEG_WORKCELL
            )
            if wall.sum() >= 100:
                parallax = float(
                    np.abs(
                        fit_frames[cam]["rgb"][wall].astype(np.float32)
                        - fit_moved[cam]["rgb"][wall].astype(np.float32)
                    ).mean()
                )
                assert parallax > 2.0, (
                    f"{cam} background wall did not exhibit 3D parallax (MAE={parallax:.2f})"
                )

    def test_visual_domain_randomization_repeatable_and_diverse(
        self, renderer_mod, oracle_fk, nominal_bottle_base
    ):
        """visual_dr=True must be deterministic per seed and vary across distinct seeds."""
        profile_path = _find_visual_profile(renderer_mod)
        poses = _make_scene_poses(oracle_fk, AUDIT_CLEAR_Q16, nominal_bottle_base)

        def sample(seed: int) -> np.ndarray:
            with _open_renderer(
                renderer_mod,
                cameras=["waist_cam"],
                overview=False,
                visual_profile=profile_path,
                visual_dr=True,
                seed=seed,
            ) as rig:
                return np.asarray(rig.render_rgb(poses, cameras=["waist_cam"])["waist_cam"])

        im_a1 = sample(14)
        im_a2 = sample(14)
        im_b = sample(15)
        np.testing.assert_array_equal(im_a1, im_a2)
        assert float(np.abs(im_a1.astype(np.float32) - im_b.astype(np.float32)).mean()) > 1.0

    def test_real_vs_sim_visual_gap_against_baseline_when_mcaps_present(
        self, fitted_rig, legacy_rig, oracle_assets, oracle_fk, nominal_bottle_base
    ):
        """If held-out real MCAPs are available, verify fitted beats legacy & catches fake real-image copy."""
        mcap_dir = oracle_assets.get("mcap_dir")
        if mcap_dir is None:
            pytest.skip("No local held-out MCAP cache found; skipping real-vs-sim visual gap check")
        ep_path = mcap_dir / "human-bottle-unscrew/0001.mcap"
        if not ep_path.is_file():
            pytest.skip(f"Held-out episode {ep_path} not present")

        # Require mcap + image decoder (PIL or cv2) to read genuine MCAP JPEG frames
        mcap_reader = pytest.importorskip("mcap.reader")
        try:
            from PIL import Image
            import io

            def decode_rgb(raw_bytes: bytes, size: tuple[int, int]) -> np.ndarray:
                img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
                if img.size != size:
                    img = img.resize(size, Image.Resampling.BILINEAR)
                return np.asarray(img, dtype=np.uint8)
        except ImportError:
            cv2 = pytest.importorskip("cv2")

            def decode_rgb(raw_bytes: bytes, size: tuple[int, int]) -> np.ndarray:
                arr = np.frombuffer(raw_bytes, dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                bgr = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
                return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # Read first synchronized camera quartet + closest joint state from held-out MCAP
        # (Anvil MCAPs store JSON or protobuf/cdr; use json parse if json, otherwise skip gracefully)
        first_imgs: dict[str, bytes] = {}
        first_q: np.ndarray | None = None
        topic_to_cam = {f"/camera/{c}/image": c for c in POLICY_CAMERAS}
        with ep_path.open("rb") as fh:
            reader = mcap_reader.make_reader(fh)
            for _schema, channel, message in reader.iter_messages():
                topic = channel.topic
                if topic in topic_to_cam and topic_to_cam[topic] not in first_imgs:
                    data = message.data
                    # Locate JPEG SOI marker (FF D8) inside compressed image payload
                    soi = data.find(b"\xff\xd8")
                    if soi >= 0:
                        first_imgs[topic_to_cam[topic]] = data[soi:]
                if len(first_imgs) == 4 and first_q is not None:
                    break
        if len(first_imgs) < 4:
            pytest.skip("Could not extract 4 camera JPEG frames from held-out MCAP")

        # Render at home pose (episode t=0 rest pose) with nominal bottle placement
        poses = _make_scene_poses(oracle_fk, AUDIT_CLEAR_Q16 * 0.0 + np.array([
            0.05, 0.0, 0.0, 0.0, np.pi / 2, 0.0, 0.0, 0.0,
            0.05, 0.0, 0.0, 0.0, np.pi / 2, 0.0, 0.0, 0.0,
        ]), nominal_bottle_base)
        fit_frames = _render_with_poses(fitted_rig, poses, aux=False)
        leg_frames = _render_with_poses(legacy_rig, poses, aux=False)

        fit_maes, leg_maes, fit_ssims, leg_ssims = [], [], [], []
        for cam in POLICY_CAMERAS:
            H, W = fit_frames[cam]["rgb"].shape[:2]
            real_rgb = decode_rgb(first_imgs[cam], (W, H))
            m_fit = compute_visual_metrics(real_rgb, fit_frames[cam]["rgb"])
            m_leg = compute_visual_metrics(real_rgb, leg_frames[cam]["rgb"])
            fit_maes.append(m_fit["rgb_mae"])
            leg_maes.append(m_leg["rgb_mae"])
            fit_ssims.append(m_fit["ssim"])
            leg_ssims.append(m_leg["ssim"])

        mean_fit_mae = float(np.mean(fit_maes))
        mean_leg_mae = float(np.mean(leg_maes))
        mean_fit_ssim = float(np.mean(fit_ssims))
        mean_leg_ssim = float(np.mean(leg_ssims))

        # Anti-fake-copy lower bound: genuine 3D sim on held-out real frame CANNOT have MAE < 3.0
        assert mean_fit_mae > 3.0 and mean_fit_ssim < 0.97, (
            f"SUSPICIOUSLY IDENTICAL real-vs-sim match (MAE={mean_fit_mae:.2f}, "
            f"SSIM={mean_fit_ssim:.4f}) — possible pre-saved real image substitution!"
        )
        # Fitted ISP must genuinely improve over raw legacy rendering
        assert mean_fit_mae < mean_leg_mae, (
            f"Fitted ISP did NOT reduce RGB MAE vs legacy ({mean_fit_mae:.2f} vs {mean_leg_mae:.2f})"
        )
        assert mean_fit_ssim > mean_leg_ssim, (
            f"Fitted ISP did NOT improve SSIM vs legacy ({mean_fit_ssim:.3f} vs {mean_leg_ssim:.3f})"
        )
        # Reasonable agreement with visual_gap.md baseline (39.75 MAE / 0.504 SSIM)
        assert mean_fit_mae <= VISUAL_GAP_BASELINE["mean"]["fitted"]["rgb_mae"] + 15.0, (
            f"Fitted RGB MAE {mean_fit_mae:.2f} far worse than visual_gap.md baseline 39.75"
        )
        assert mean_fit_ssim >= VISUAL_GAP_BASELINE["mean"]["fitted"]["ssim"] - 0.12, (
            f"Fitted SSIM {mean_fit_ssim:.3f} far worse than visual_gap.md baseline 0.504"
        )


# ===========================================================================
# PILLAR 4: DEPTH & SEGMENTATION INTEGRITY AUDIT (< 5 mm)
# ===========================================================================
class TestPillar4DepthAndSegmentation:
    @pytest.mark.parametrize(
        "label,delta_xyz,tilt_deg",
        [
            ("nominal", (0.0, 0.0, 0.0), 0.0),
            ("delta_x_+3cm", (0.03, 0.0, 0.0), 0.0),
            ("delta_z_+2cm", (0.0, 0.0, 0.02), 0.0),
            ("tilt_+45deg", (0.0, 0.0, 0.0), 45.0),
        ],
    )
    def test_metric_depth_and_range_match_true_geometry_within_5mm(
        self,
        fitted_rig,
        oracle_fk,
        oracle_calibs,
        nominal_bottle_base,
        label,
        delta_xyz,
        tilt_deg,
    ):
        """Metric depth_m (and range_m) at bottle/cap pixels must match analytical truth < 5 mm."""
        poses = _make_scene_poses(
            oracle_fk, AUDIT_CLEAR_Q16, nominal_bottle_base, delta_xyz=delta_xyz, tilt_deg=tilt_deg
        )
        # Park robot links out of frame while preserving exact Dec 9 FK wrist & fixed camera poses
        # so metric depth accuracy is evaluated across all 4 cameras without finger occlusion.
        cam_poses = {
            cam: poses[oracle_calibs[cam].parent_link] @ oracle_calibs[cam].T_parent_cam
            for cam in POLICY_CAMERAS
        }
        for k in list(poses):
            if k not in ("world", "static", "bottle", "cap"):
                T = poses[k].copy()
                T[2, 3] += 5.0
                poses[k] = T
        frames = _render_with_poses(fitted_rig, poses, aux=True, camera_overrides=cam_poses)

        for cam in POLICY_CAMERAS:
            f = frames[cam]
            depth = f["depth_m"]
            rng = f["range_m"]
            seg = f["segmentation"]
            valid = f["valid"]
            assert depth is not None and np.all(np.isfinite(depth)), f"{cam} non-finite depth_m"
            if rng is not None:
                assert np.all(np.isfinite(rng)), f"{cam} non-finite range_m"

            # Out-of-lens invalid pixels and background misses MUST have zero depth/range
            misses = (~valid) | (seg == SEG_BACKGROUND)
            if np.any(misses):
                assert float(np.abs(depth[misses]).max()) == 0.0, (
                    f"{cam} non-zero depth on invalid/background pixels"
                )
                if rng is not None:
                    assert float(np.abs(rng[misses]).max()) == 0.0, (
                        f"{cam} non-zero range on invalid/background pixels"
                    )

            cal = oracle_calibs[cam]
            H, W = depth.shape
            T_wc = cam_poses[cam]
            ora = analytical_bottle_cap_oracle(cal, T_wc, poses["bottle"], poses["cap"], W, H)

            # Verify exact geometric identity depth_m == range_m * ray_z on all hit pixels
            if rng is not None:
                hits = valid & (seg > SEG_BACKGROUND) & (rng > 0.0)
                identity_err = float(np.abs(depth[hits] - rng[hits] * ora.rays_cam[hits, 2]).max())
                assert identity_err < 0.001, (
                    f"{cam} depth_m != range_m * ray_z (max diff {identity_err * 1000:.2f} mm)"
                )

            # Interior cap and bottle pixel depth accuracy (< 5 mm)
            for part_name, seg_id, ora_mask in (
                ("cap", SEG_CAP, ora.cap_mask),
                ("bottle", SEG_BOTTLE, ora.bottle_mask),
            ):
                common = erode_mask((seg == seg_id) & ora_mask & valid, pixels=1)
                assert common.sum() >= 30, (
                    f"{cam} {label} {part_name} eroded overlap too small ({common.sum()} px)"
                )
                err_z_m = np.abs(depth[common].astype(np.float64) - ora.depth_m[common])
                med_mm = float(np.median(err_z_m)) * 1000.0
                p90_mm = float(np.percentile(err_z_m, 90)) * 1000.0
                assert med_mm < 5.0, (
                    f"{cam} {label} {part_name} median Z-depth error {med_mm:.2f} mm >= 5.0 mm"
                )
                assert p90_mm < 7.5, (
                    f"{cam} {label} {part_name} p90 Z-depth error {p90_mm:.2f} mm >= 7.5 mm"
                )
                if rng is not None:
                    err_r_m = np.abs(rng[common].astype(np.float64) - ora.range_m[common])
                    med_r_mm = float(np.median(err_r_m)) * 1000.0
                    assert med_r_mm < 5.0, (
                        f"{cam} {label} {part_name} median Euclidean range error "
                        f"{med_r_mm:.2f} mm >= 5.0 mm"
                    )

    def test_depth_delta_on_3cm_world_shift_within_2mm(
        self, fitted_rig, oracle_fk, oracle_calibs, nominal_bottle_base
    ):
        """Shifting bottle +3cm X directly away from waist_cam must increase depth by ~30 mm (< 2 mm err)."""
        poses0 = _make_scene_poses(oracle_fk, AUDIT_CLEAR_Q16, nominal_bottle_base)
        poses1 = _make_scene_poses(
            oracle_fk, AUDIT_CLEAR_Q16, nominal_bottle_base, delta_xyz=(0.03, 0.0, 0.0)
        )
        f0 = _render_with_poses(fitted_rig, poses0, cameras=["waist_cam"], aux=True)["waist_cam"]
        f1 = _render_with_poses(fitted_rig, poses1, cameras=["waist_cam"], aux=True)["waist_cam"]

        cal = oracle_calibs["waist_cam"]
        T_wc = poses0[cal.parent_link] @ cal.T_parent_cam
        expected_dz = float(T_wc[:3, 2] @ np.array([0.03, 0.0, 0.0]))
        d0 = float(np.median(f0["depth_m"][erode_mask(f0["segmentation"] == SEG_CAP, 1)]))
        d1 = float(np.median(f1["depth_m"][erode_mask(f1["segmentation"] == SEG_CAP, 1)]))
        err_mm = abs((d1 - d0) - expected_dz) * 1000.0
        assert err_mm < 2.0, (
            f"waist_cam +3cm X depth delta error {err_mm:.2f} mm "
            f"(got {(d1 - d0) * 1000:.2f} mm, expected {expected_dz * 1000:.2f} mm)"
        )

    def test_semantic_segmentation_classes_and_cap_bottle_independence(
        self, fitted_rig, oracle_fk, oracle_calibs, nominal_bottle_base
    ):
        """All 5 semantic IDs must be valid, distinct, ordered vertically, and cap lifts independently of bottle."""
        poses_seated = _make_scene_poses(oracle_fk, AUDIT_CLEAR_Q16, nominal_bottle_base)
        poses_lifted = _make_scene_poses(
            oracle_fk, AUDIT_CLEAR_Q16, nominal_bottle_base, cap_extra_z_m=0.03
        )
        frames_seated = _render_with_poses(fitted_rig, poses_seated, aux=True)
        frames_lifted = _render_with_poses(fitted_rig, poses_lifted, aux=True)

        valid_ids = {SEG_BACKGROUND, SEG_WORKCELL, SEG_ROBOT, SEG_BOTTLE, SEG_CAP}
        for cam in POLICY_CAMERAS:
            seg = frames_seated[cam]["segmentation"]
            assert seg is not None and seg.dtype == np.uint8
            seen = set(np.unique(seg).tolist())
            assert seen.issubset(valid_ids), f"{cam} unexpected segmentation IDs: {seen - valid_ids}"
            assert {SEG_WORKCELL, SEG_BOTTLE, SEG_CAP}.issubset(seen), (
                f"{cam} missing core semantic classes; saw {seen}"
            )
            # In upright views, cap sits physically above bottle (smaller v coordinate)
            if cam in ("waist_cam", "chest_cam"):
                assert SEG_ROBOT in seen, f"{cam} missing SEG_ROBOT class"
                c_cap = mask_centroid_uv(seg == SEG_CAP)
                c_bot = mask_centroid_uv(seg == SEG_BOTTLE)
                assert c_cap[1] < c_bot[1] - 10.0, (
                    f"{cam} cap centroid v={c_cap[1]:.1f} not above bottle v={c_bot[1]:.1f}"
                )

            # Lifting ONLY cap +3cm Z must shift SEG_CAP upward while SEG_BOTTLE stays stationary!
            seg_lift = frames_lifted[cam]["segmentation"]
            cap0 = mask_centroid_uv(seg == SEG_CAP)
            cap1 = mask_centroid_uv(seg_lift == SEG_CAP)
            bot0 = mask_centroid_uv(seg == SEG_BOTTLE)
            bot1 = mask_centroid_uv(seg_lift == SEG_BOTTLE)

            assert (cap1[1] - cap0[1]) < -6.0, (
                f"{cam} lifting cap +3cm Z did not move SEG_CAP upward (dv={cap1[1] - cap0[1]:.2f})"
            )
            # Verify lifted cap AND newly-unoccluded bottle neck match independent oracle <= 2.0 px
            cal = oracle_calibs[cam]
            H, W = seg_lift.shape
            T_wc = poses_lifted[cal.parent_link] @ cal.T_parent_cam
            ora_lift = analytical_bottle_cap_oracle(
                cal, T_wc, poses_lifted["bottle"], poses_lifted["cap"], W, H
            )
            err = float(np.linalg.norm(cap1 - ora_lift.cap_centroid_uv))
            assert err <= 2.0, f"{cam} lifted cap centroid error {err:.2f} px > 2.0 px"
            ora_bot_vis = ora_lift.bottle_mask & (seg_lift != SEG_ROBOT)
            if ora_bot_vis.sum() >= 50:
                bot_err = float(np.linalg.norm(bot1 - mask_centroid_uv(ora_bot_vis)))
                assert bot_err <= 2.0, (
                    f"{cam} SEG_BOTTLE drifted {bot_err:.2f} px from oracle when ONLY cap lifted!"
                )


# ===========================================================================
# PILLAR 5: HONEST THROUGHPUT, WEBAPP, & NON-INTERFERENCE AUDIT
# ===========================================================================
class TestPillar5ThroughputWebappAndNonInterference:
    def test_benchmark_visual_honest_moving_poses_and_readback(self, fitted_rig):
        """scripts/benchmark_visual.py must exist, render moving poses (no caching), and honor flock."""
        bench_path = repo_root() / "scripts/benchmark_visual.py"
        assert bench_path.is_file(), f"Missing benchmark script: {bench_path}"
        src = bench_path.read_text("utf-8")

        # Static anti-cheat checks on benchmark_visual.py
        assert "GL_RENDERER" in src, "benchmark_visual.py must record GL_RENDERER"
        assert "GL_NO_ERROR" in src or "ctx.error" in src, (
            "benchmark_visual.py must verify GL_NO_ERROR"
        )
        assert "egl" in src.lower() or "libEGL" in src, (
            "benchmark_visual.py must verify active EGL display on Linux"
        )
        assert ("legacy" in src or "geometric" in src) and "fitted" in src, (
            "benchmark_visual.py must benchmark both raw/geometric and fitted ISP modes"
        )
        assert "flock" in src or GPU_BENCH_LOCK_PATH in src, (
            f"benchmark_visual.py should integrate or document {GPU_BENCH_LOCK_PATH} flock mutex"
        )

        # Functional anti-caching check: render 12 genuinely moving poses and confirm every step changes
        poses_fn_src = src
        assert "linspace" in poses_fn_src or "sin" in poses_fn_src or "phase" in poses_fn_src, (
            "benchmark_visual.py must synthesize a moving pose trajectory, not a static pose"
        )

        # Independently time a short moving-pose batch (12 frames after 3 warmups)
        assets = discover_asset_paths()
        fk = IndependentOpenArmFK(assets["urdf_path"])
        base = np.asarray(
            json.loads(assets["scene_json"].read_text("utf-8"))["bottle_live_base_m"],
            dtype=np.float64,
        )
        moving_poses = []
        for phase in np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False):
            q = AUDIT_CLEAR_Q16.copy()
            q[1] += 0.25 * np.sin(phase)
            q[9] += 0.25 * np.cos(phase)
            q[0] = 0.025 + 0.015 * np.sin(phase)
            moving_poses.append(_make_scene_poses(fk, q, base))

        # Warmup
        for i in range(3):
            fitted_rig.render(moving_poses[i], cameras=list(POLICY_CAMERAS), aux=False)

        rendered_seq = []
        t0 = time.perf_counter()
        for p in moving_poses:
            out = fitted_rig.render(p, cameras=list(POLICY_CAMERAS), aux=False)
            rendered_seq.append({c: _frame_fields(out[c])["rgb"] for c in POLICY_CAMERAS})
        dt_rgb = time.perf_counter() - t0
        fps_rgb = len(moving_poses) / dt_rgb

        # Verify consecutive frames genuinely differ (anti-frame-caching!)
        diffs = [
            float(
                np.abs(
                    rendered_seq[i]["left_wrist_cam"].astype(np.float32)
                    - rendered_seq[i - 1]["left_wrist_cam"].astype(np.float32)
                ).mean()
            )
            for i in range(1, len(rendered_seq))
        ]
        assert min(diffs) > 0.5, (
            f"Consecutive moving-pose frames barely changed (min MAE={min(diffs):.3f}) — "
            "possible frame caching!"
        )

        # Anti-no-op ceiling (full 4-cam GPU render + lens remap + host readback + ISP cannot be 10k FPS)
        assert fps_rgb < 5000.0, (
            f"Suspiciously high FPS ({fps_rgb:.1f} quartets/s) — skipped readback or no-op render?"
        )
        if sys.platform.startswith("linux"):
            # Must exceed 30 Hz control rate on RTX A6000
            assert fps_rgb >= 30.0, (
                f"Fitted 4-cam RGB throughput {fps_rgb:.1f} quartets/s below 30 Hz real-time target"
            )

    def test_webapp_module_and_no_forbidden_ports(self):
        """openarm_mmp.webapp must exist, expose create_app, and never default to 8780/8767/8299."""
        webapp_dir = repo_root() / "python/openarm_mmp/webapp"
        assert webapp_dir.is_dir(), f"Missing Task 5 webapp package directory: {webapp_dir}"

        webapp_mod = importlib.import_module("openarm_mmp.webapp")
        assert hasattr(webapp_mod, "create_app"), "openarm_mmp.webapp must expose create_app"

        # Static non-interference scan across all Task 5 source files
        scan_files = list(webapp_dir.rglob("*.py"))
        renderer_py = repo_root() / "python/openarm_mmp/renderer.py"
        bench_py = repo_root() / "scripts/benchmark_visual.py"
        for extra in (renderer_py, bench_py):
            if extra.is_file():
                scan_files.append(extra)

        for py_file in scan_files:
            text = py_file.read_text("utf-8")
            # Check default port definitions do not collide with protected popdesk services
            for port in FORBIDDEN_POPDESK_PORTS:
                bad_default = re.search(
                    rf"(?:port\s*[:=]\s*|default\s*=\s*|127\.0\.0\.1:|0\.0\.0\.0:){port}\b",
                    text,
                    flags=re.IGNORECASE,
                )
                assert bad_default is None, (
                    f"{py_file} binds or defaults to protected popdesk port {port}!"
                )
            # Never issue robot control / write requests to read-only anvil host
            assert ANVIL_READONLY_IP not in text, (
                f"{py_file} references read-only anvil IP {ANVIL_READONLY_IP}!"
            )

    def test_popdesk_protected_services_and_flock_mutex_intact(self, tmp_path):
        """On popdesk, protected services (8780, 8767) must stay untouched and flock must work."""
        if not sys.platform.startswith("linux"):
            pytest.skip("popdesk host service check runs only on Linux/popdesk")
        host = socket.gethostname().lower()
        if "popdesk" not in host:
            pytest.skip(f"Not running on popdesk (hostname={host!r})")

        # Read-only non-destructive check that pre-existing popdesk services are still up
        for port, svc in ((8780, "metamorphysics-webapp"), (8767, "pi05-webapp-server")):
            assert tcp_port_is_open("127.0.0.1", port), (
                f"Protected popdesk service {svc} on port {port} is NOT reachable!"
            )

        # Verify flock binary works cleanly (use an isolated probe lock so running pytest
        # inside `flock -w 300 /tmp/mmp_gpu_bench.lock` never self-deadlocks!)
        probe_lock = tmp_path / "mmp_gpu_bench_probe.lock"
        proc = subprocess.run(
            ["flock", "-w", "5", str(probe_lock), "true"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"flock mutex check failed: {proc.stderr}"
