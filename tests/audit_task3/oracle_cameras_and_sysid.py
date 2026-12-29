"""Independent NumPy-only analytical oracles for Task 3 (Real2Sim, Damiao SysID, 4-Camera Projection).

Zero dependency on ``openarm_mmp`` or OpenCV. Every constant here is sourced directly
from read-only inspection of:
  - Dec 9 camera calibrations on ``popdesk``:
    ``/home/devrajput/metamorphysics-assets/anvil-newstack/calibrations/{intrinsics,extrinsics}/*.json``
  - Calibrated gravity scales & hardware-applied joint offsets:
    ``/home/devrajput/metamorphysics-assets/anvil-newstack/calibrations/{gravity/anvil2.json,joint_offsets.json}``
  - ``anvil`` workcell metadata (read-only): ``~/.anvil/workcell.json``
  - Robot URDF & bottle/scene metadata:
    ``openarm_v1.urdf``, ``bottle.json``, ``scene.json``
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# 1. Exact Dec 9 Calibrated Camera Constants (4 cameras, 640x480, OpenCV optical)
# ---------------------------------------------------------------------------

POPDESK_CALIB_DIR = Path(
    "/home/devrajput/metamorphysics-assets/anvil-newstack/calibrations"
)


@dataclass(frozen=True)
class CameraSpec:
    """Calibrated intrinsics and parent-link extrinsics for one OpenArm camera."""

    name: str
    distortion_model: str  # "plumb_bob" or "equidistant"
    width: int
    height: int
    K: np.ndarray  # (3, 3) float64
    D: np.ndarray  # (5,) for plumb_bob [k1,k2,p1,p2,k3], (4,) for equidistant [k1,k2,k3,k4]
    parent_link: str  # "body_link0", "left_hand", or "right_hand"
    T_parent_cam: np.ndarray  # (4, 4) float64 SE(3), OpenCV optical (x right, y down, z forward)
    xyz_m: tuple[float, float, float]
    rpy_rad: tuple[float, float, float]
    calibrated_at: str = "2026-12-09"
    provenance: str = "dec9_calib"


DEC9_CAMERAS: dict[str, CameraSpec] = {
    "chest_cam": CameraSpec(
        name="chest_cam",
        distortion_model="plumb_bob",
        width=640,
        height=480,
        K=np.array(
            [
                [232.30857524627828, 0.0, 333.6752160266541],
                [0.0, 231.606119624504, 244.12698547427095],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        ),
        D=np.array(
            [
                0.039928725793833816,
                -0.04892219550334374,
                -0.0008319495273161303,
                -0.0009683410604080391,
                0.009652857764327602,
            ],
            dtype=np.float64,
        ),
        parent_link="body_link0",
        T_parent_cam=np.array(
            [
                [0.0242190646609678, -0.7667206340886369, 0.641523893685704, 0.08444796561729918],
                [-0.9996760411308062, -0.02359778869444505, 0.009537146206856972, -0.004548497574922947],
                [0.007826218498515503, -0.6415470470912097, -0.7670437645092766, 0.5488290883732068],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        ),
        xyz_m=(0.08444796561729918, -0.004548497574922947, 0.5488290883732068),
        rpy_rad=(-2.445053679733479, -0.007826298392968, -1.546574151883622),
    ),
    "waist_cam": CameraSpec(
        name="waist_cam",
        distortion_model="plumb_bob",
        width=640,
        height=480,
        K=np.array(
            [
                [231.951798939454, 0.0, 326.17004170838356],
                [0.0, 232.83857818050112, 244.56326508003525],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        ),
        D=np.array(
            [
                0.045402235441492224,
                -0.05400321666077123,
                2.554930210589756e-05,
                0.0011906201040240796,
                0.011376603781585223,
            ],
            dtype=np.float64,
        ),
        parent_link="body_link0",
        T_parent_cam=np.array(
            [
                [0.006992738624919753, -0.020907985226560843, 0.999756949343334, 0.07604290561591963],
                [-0.9983814540995399, -0.056575902836605185, 0.005799942095533195, 0.0040038681040017714],
                [0.05644088692262095, -0.9981793543106314, -0.021269765193790813, 0.40581538381090587],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        ),
        xyz_m=(0.07604290561591963, 0.0040038681040017714, 0.40581538381090587),
        rpy_rad=(-1.5921016631215128, -0.05647089606188915, -1.563792366282787),
    ),
    "left_wrist_cam": CameraSpec(
        name="left_wrist_cam",
        distortion_model="equidistant",
        width=640,
        height=480,
        K=np.array(
            [
                [265.4038084060516, 0.0, 334.9184763598582],
                [0.0, 265.3324674093858, 241.67031946994547],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        ),
        D=np.array(
            [
                -0.020873608408632855,
                -0.013615471772918294,
                0.0022186443443141086,
                -2.816978519504083e-05,
            ],
            dtype=np.float64,
        ),
        parent_link="left_hand",
        T_parent_cam=np.array(
            [
                [0.02773103293330398, -0.7284027097263606, -0.6845878192575054, 0.07970262418325798],
                [0.9989403517292887, -0.004971436291637599, 0.04575432775336885, -0.011149629298464959],
                [-0.036730961046731736, -0.6851312117284493, 0.7274929959910885, 0.01596098214977014],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        ),
        xyz_m=(0.07970262418325798, -0.011149629298464959, 0.01596098214977014),
        rpy_rad=(-0.7554191410203246, 0.03673922541052965, 1.5430430053817665),
    ),
    "right_wrist_cam": CameraSpec(
        name="right_wrist_cam",
        distortion_model="equidistant",
        width=640,
        height=480,
        K=np.array(
            [
                [266.8646376834412, 0.0, 332.0319579609644],
                [0.0, 266.98020726422493, 244.20763782227039],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        ),
        D=np.array(
            [
                -0.053212251690009496,
                0.022574704122418816,
                -0.01852702868490615,
                0.004908251167619476,
            ],
            dtype=np.float64,
        ),
        parent_link="right_hand",
        T_parent_cam=np.array(
            [
                [-0.02319283438903902, -0.6941250793277955, -0.7194806923616397, 0.061690368518517634],
                [0.9994029655765508, 0.0023370961977536298, -0.03447100779144702, 0.0016165143518063652],
                [0.02560868660822274, -0.719850617996223, 0.6936564588761915, 0.027830661311561672],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        ),
        xyz_m=(0.061690368518517634, 0.0016165143518063652, 0.027830661311561672),
        rpy_rad=(-0.8039273676163474, -0.02561148648463929, 1.593998851731138),
    ),
}


def load_dec9_cameras_from_disk(calib_dir: Path = POPDESK_CALIB_DIR) -> dict[str, CameraSpec]:
    """Load all 4 Dec 9 calibrated cameras directly from disk if mounted (e.g. on popdesk)."""
    out: dict[str, CameraSpec] = {}
    for cam_name in ("chest_cam", "waist_cam", "left_wrist_cam", "right_wrist_cam"):
        intr_path = calib_dir / "intrinsics" / f"{cam_name}.json"
        extr_path = calib_dir / "extrinsics" / f"{cam_name}.json"
        intr = json.loads(intr_path.read_text(encoding="utf-8"))
        extr = json.loads(extr_path.read_text(encoding="utf-8"))
        out[cam_name] = CameraSpec(
            name=cam_name,
            distortion_model=str(intr["distortion_model"]),
            width=int(intr["width"]),
            height=int(intr["height"]),
            K=np.asarray(intr["K"], dtype=np.float64),
            D=np.asarray(intr["D"], dtype=np.float64),
            parent_link=str(extr["parent_link"]),
            T_parent_cam=np.asarray(extr["T_parent_cam"], dtype=np.float64),
            xyz_m=tuple(float(v) for v in extr["xyz_m"]),
            rpy_rad=tuple(float(v) for v in extr["rpy_rad"]),
            calibrated_at=str(intr.get("calibrated_at", "2026-12-09")),
            provenance="dec9_calib",
        )
    return out


# ---------------------------------------------------------------------------
# 2. Analytical OpenCV plumb_bob and equidistant (fisheye) Projection Oracles
# ---------------------------------------------------------------------------


def project_plumb_bob(
    points_cam: np.ndarray,
    K: np.ndarray,
    D: np.ndarray,
    z_eps: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent NumPy analytical OpenCV ``plumb_bob`` (Brown-Conrady) projection.

    Args:
        points_cam: (..., 3) 3D points in camera optical frame (x right, y down, z forward).
        K: (3, 3) intrinsic matrix.
        D: Distortion coefficients ``[k1, k2, p1, p2, k3]`` (length >= 4; padded with 0s).
        z_eps: Minimum positive depth threshold.

    Returns:
        uv: (..., 2) pixel coordinates (NaN where invalid ``Z <= z_eps``).
        valid: (...,) bool mask of points strictly in front of camera (``Z > z_eps``).
    """
    pts = np.asarray(points_cam, dtype=np.float64)
    if pts.shape[-1] != 3:
        raise ValueError(f"points_cam must have last dim 3, got {pts.shape}")
    K = np.asarray(K, dtype=np.float64)
    d_raw = np.asarray(D, dtype=np.float64).ravel()
    d = np.zeros(5, dtype=np.float64)
    d[: min(5, d_raw.size)] = d_raw[: min(5, d_raw.size)]
    k1, k2, p1, p2, k3 = d

    X = pts[..., 0]
    Y = pts[..., 1]
    Z = pts[..., 2]
    valid = Z > z_eps

    safe_Z = np.where(valid, Z, 1.0)
    x = X / safe_Z
    y = Y / safe_Z

    r2 = x * x + y * y
    r4 = r2 * r2
    r6 = r4 * r2
    radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6

    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y

    fx, fy = K[0, 0], K[1, 1]
    skew = K[0, 1]
    cx, cy = K[0, 2], K[1, 2]

    u = fx * xd + skew * yd + cx
    v = fy * yd + cy

    u = np.where(valid, u, np.nan)
    v = np.where(valid, v, np.nan)
    return np.stack([u, v], axis=-1), valid


def project_equidistant(
    points_cam: np.ndarray,
    K: np.ndarray,
    D: np.ndarray,
    z_eps: float = 1e-9,
    max_theta_rad: float = math.pi / 2.0 - 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent NumPy analytical OpenCV ``equidistant`` (Kannala-Brandt fisheye) projection.

    Formula:
        theta = atan2(sqrt(X^2 + Y^2), Z)
        theta_d = theta * (1 + k1*theta^2 + k2*theta^4 + k3*theta^6 + k4*theta^8)
        xd = (theta_d / rho) * X,  yd = (theta_d / rho) * Y   (where rho = sqrt(X^2 + Y^2))
        u = fx * xd + skew * yd + cx,  v = fy * yd + cy

    Args:
        points_cam: (..., 3) 3D points in camera optical frame.
        K: (3, 3) intrinsic matrix.
        D: Fisheye coefficients ``[k1, k2, k3, k4]``.
        z_eps: Minimum forward-hemisphere Z threshold.
        max_theta_rad: Maximum incidence angle (default strictly inside forward hemisphere).

    Returns:
        uv: (..., 2) pixel coordinates (NaN where invalid).
        valid: (...,) bool mask of points in forward hemisphere within ``max_theta_rad``.
    """
    pts = np.asarray(points_cam, dtype=np.float64)
    if pts.shape[-1] != 3:
        raise ValueError(f"points_cam must have last dim 3, got {pts.shape}")
    K = np.asarray(K, dtype=np.float64)
    d_raw = np.asarray(D, dtype=np.float64).ravel()
    d = np.zeros(4, dtype=np.float64)
    d[: min(4, d_raw.size)] = d_raw[: min(4, d_raw.size)]
    k1, k2, k3, k4 = d

    X = pts[..., 0]
    Y = pts[..., 1]
    Z = pts[..., 2]

    rho = np.hypot(X, Y)
    theta = np.arctan2(rho, Z)
    valid = (Z > z_eps) & (theta <= max_theta_rad)

    t2 = theta * theta
    t4 = t2 * t2
    t6 = t4 * t2
    t8 = t4 * t4
    theta_d = theta * (1.0 + k1 * t2 + k2 * t4 + k3 * t6 + k4 * t8)

    # Smooth limit as rho -> 0: theta_d / rho -> 1 / Z
    near_axis = rho < 1e-12
    safe_rho = np.where(near_axis, 1.0, rho)
    safe_Z = np.where(valid, Z, 1.0)
    scale = np.where(near_axis, 1.0 / safe_Z, theta_d / safe_rho)

    xd = scale * X
    yd = scale * Y

    fx, fy = K[0, 0], K[1, 1]
    skew = K[0, 1]
    cx, cy = K[0, 2], K[1, 2]

    u = fx * xd + skew * yd + cx
    v = fy * yd + cy

    u = np.where(valid, u, np.nan)
    v = np.where(valid, v, np.nan)
    return np.stack([u, v], axis=-1), valid


def project_camera(
    points_cam: np.ndarray,
    cam: CameraSpec,
) -> tuple[np.ndarray, np.ndarray]:
    """Dispatch projection for a ``CameraSpec`` (``plumb_bob`` or ``equidistant``)."""
    if cam.distortion_model == "plumb_bob":
        return project_plumb_bob(points_cam, cam.K, cam.D)
    if cam.distortion_model == "equidistant":
        return project_equidistant(points_cam, cam.K, cam.D)
    raise ValueError(f"Unsupported distortion_model: {cam.distortion_model!r}")


def project_world_points(
    points_world: np.ndarray,
    cam: CameraSpec,
    T_world_cam: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform 3D world points into camera optical frame and project to pixels."""
    pts = np.asarray(points_world, dtype=np.float64)
    T_wc = np.asarray(T_world_cam, dtype=np.float64)
    R_wc = T_wc[:3, :3]
    t_wc = T_wc[:3, 3]
    # p_cam = R_wc^T (p_world - t_wc)
    pts_cam = (pts - t_wc) @ R_wc
    return project_camera(pts_cam, cam)


def undistort_plumb_bob(
    uv: np.ndarray,
    K: np.ndarray,
    D: np.ndarray,
    max_iters: int = 50,
    tol: float = 1e-13,
) -> np.ndarray:
    """Exact Newton-Raphson undistortion for ``plumb_bob`` returning normalized (x, y) rays.

    Avoids the 5-iteration OpenCV default truncation error (0.11-0.195 px at sensor corners
    noted in the Dec 9 chest_cam/waist_cam calibration warnings).
    """
    uv = np.asarray(uv, dtype=np.float64)
    orig_shape = uv.shape
    pts = uv.reshape(-1, 2)
    K = np.asarray(K, dtype=np.float64)
    d_raw = np.asarray(D, dtype=np.float64).ravel()
    d = np.zeros(5, dtype=np.float64)
    d[: min(5, d_raw.size)] = d_raw[: min(5, d_raw.size)]
    k1, k2, p1, p2, k3 = d

    fx, fy, skew, cx, cy = K[0, 0], K[1, 1], K[0, 1], K[0, 2], K[1, 2]
    yd_target = (pts[:, 1] - cy) / fy
    xd_target = (pts[:, 0] - cx - skew * yd_target) / fx

    x = xd_target.copy()
    y = yd_target.copy()

    for _ in range(max_iters):
        r2 = x * x + y * y
        r4 = r2 * r2
        r6 = r4 * r2
        radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
        drad_dr2 = k1 + 2.0 * k2 * r2 + 3.0 * k3 * r4

        fx_val = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x) - xd_target
        fy_val = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y - yd_target

        if np.max(np.abs(fx_val)) < tol and np.max(np.abs(fy_val)) < tol:
            break

        # Analytical 2x2 Jacobian of (xd, yd) w.r.t. (x, y)
        j00 = radial + 2.0 * x * x * drad_dr2 + 2.0 * p1 * y + 6.0 * p2 * x
        j01 = 2.0 * x * y * drad_dr2 + 2.0 * p1 * x + 2.0 * p2 * y
        j10 = 2.0 * x * y * drad_dr2 + 2.0 * p1 * x + 2.0 * p2 * y
        j11 = radial + 2.0 * y * y * drad_dr2 + 6.0 * p1 * y + 2.0 * p2 * x

        det = j00 * j11 - j01 * j10
        dx = (j11 * fx_val - j01 * fy_val) / det
        dy = (-j10 * fx_val + j00 * fy_val) / det
        x -= dx
        y -= dy

    return np.stack([x, y], axis=-1).reshape(orig_shape)


def undistort_equidistant(
    uv: np.ndarray,
    K: np.ndarray,
    D: np.ndarray,
    max_iters: int = 50,
    tol: float = 1e-13,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Newton-Raphson undistortion for ``equidistant`` fisheye.

    Returns:
        xy: (..., 2) normalized camera plane coordinates (x = X/Z, y = Y/Z), NaN if >= 90 deg.
        valid: (...,) bool mask of rays strictly inside the forward hemisphere (theta < pi/2).
    """
    uv = np.asarray(uv, dtype=np.float64)
    orig_shape = uv.shape
    pts = uv.reshape(-1, 2)
    K = np.asarray(K, dtype=np.float64)
    d_raw = np.asarray(D, dtype=np.float64).ravel()
    d = np.zeros(4, dtype=np.float64)
    d[: min(4, d_raw.size)] = d_raw[: min(4, d_raw.size)]
    k1, k2, k3, k4 = d

    fx, fy, skew, cx, cy = K[0, 0], K[1, 1], K[0, 1], K[0, 2], K[1, 2]
    yd = (pts[:, 1] - cy) / fy
    xd = (pts[:, 0] - cx - skew * yd) / fx
    theta_d = np.hypot(xd, yd)

    theta = theta_d.copy()
    for _ in range(max_iters):
        t2 = theta * theta
        t4 = t2 * t2
        t6 = t4 * t2
        t8 = t4 * t4
        f = theta * (1.0 + k1 * t2 + k2 * t4 + k3 * t6 + k4 * t8) - theta_d
        df = 1.0 + 3.0 * k1 * t2 + 5.0 * k2 * t4 + 7.0 * k3 * t6 + 9.0 * k4 * t8
        step = f / np.where(np.abs(df) > 1e-12, df, 1e-12)
        theta -= step
        if np.max(np.abs(step)) < tol:
            break

    valid = (theta >= 0.0) & (theta < (math.pi / 2.0 - 1e-6))
    near_zero = theta_d < 1e-12
    safe_td = np.where(near_zero, 1.0, theta_d)
    r_undist = np.tan(np.where(valid, theta, 0.0))
    scale = np.where(near_zero, 1.0, r_undist / safe_td)

    x = np.where(valid, xd * scale, np.nan)
    y = np.where(valid, yd * scale, np.nan)
    return (
        np.stack([x, y], axis=-1).reshape(orig_shape),
        valid.reshape(orig_shape[:-1]),
    )


# ---------------------------------------------------------------------------
# 3. SE(3) Lie Algebra & Robust Levenberg-Marquardt Pose Recovery Oracle
# ---------------------------------------------------------------------------


def skew_symmetric(w: np.ndarray) -> np.ndarray:
    wx, wy, wz = float(w[0]), float(w[1]), float(w[2])
    return np.array(
        [
            [0.0, -wz, wy],
            [wz, 0.0, -wx],
            [-wy, wx, 0.0],
        ],
        dtype=np.float64,
    )


def so3_exp(w: np.ndarray) -> np.ndarray:
    """Rodrigues exponential map so(3) -> SO(3)."""
    w = np.asarray(w, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(w))
    W = skew_symmetric(w)
    if theta < 1e-10:
        return np.eye(3) + W + 0.5 * (W @ W)
    s = math.sin(theta) / theta
    c = (1.0 - math.cos(theta)) / (theta * theta)
    return np.eye(3) + s * W + c * (W @ W)


def se3_exp(xi: np.ndarray) -> np.ndarray:
    """Exponential map se(3) -> SE(3) with xi = [v(3), w(3)] (translation, rotation)."""
    xi = np.asarray(xi, dtype=np.float64).reshape(6)
    v = xi[:3]
    w = xi[3:]
    theta = float(np.linalg.norm(w))
    W = skew_symmetric(w)
    R = so3_exp(w)
    if theta < 1e-10:
        V = np.eye(3) + 0.5 * W + (1.0 / 6.0) * (W @ W)
    else:
        a = (1.0 - math.cos(theta)) / (theta * theta)
        b = (theta - math.sin(theta)) / (theta * theta * theta)
        V = np.eye(3) + a * W + b * (W @ W)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = V @ v
    return T


def rotation_error_deg(R_est: np.ndarray, R_gt: np.ndarray) -> float:
    """Geodesic angle in degrees between two SO(3) rotation matrices."""
    dR = R_est.T @ R_gt
    cos_val = np.clip(0.5 * (float(np.trace(dR)) - 1.0), -1.0, 1.0)
    return float(np.degrees(math.acos(cos_val)))


@dataclass
class PoseRecoveryResult:
    T_cam_obj: np.ndarray
    reproj_rmse_px: float
    inlier_reproj_rmse_px: float
    iterations: int
    converged: bool


def se3_lm_pose_recovery(
    points_obj: np.ndarray,
    uv_obs: np.ndarray,
    cam: CameraSpec,
    T_init: np.ndarray,
    depth_obs: np.ndarray | None = None,
    depth_weight: float = 200.0,
    huber_delta_px: float = 3.0,
    huber_delta_depth_m: float = 0.015,
    max_iters: int = 80,
    eps_fd: float = 1e-6,
    tol_step: float = 1e-9,
) -> PoseRecoveryResult:
    """Robust Huber-weighted SE(3) Levenberg-Marquardt pose solver (NumPy only).

    Recovers ``T_cam_obj`` (mapping object-frame 3D points to camera optical frame)
    from 2D pixel observations ``uv_obs`` and optional noisy/occluded depth ``depth_obs``
    (NaN entries in ``uv_obs`` or ``depth_obs`` represent occluded observations).
    """
    pts_obj = np.asarray(points_obj, dtype=np.float64)
    uv_obs = np.asarray(uv_obs, dtype=np.float64)
    T = np.asarray(T_init, dtype=np.float64).copy()

    uv_mask = np.all(np.isfinite(uv_obs), axis=-1)
    if depth_obs is not None:
        depth_arr = np.asarray(depth_obs, dtype=np.float64)
        depth_mask = np.isfinite(depth_arr) & (depth_arr > 0.0)
    else:
        depth_arr = None
        depth_mask = np.zeros(len(pts_obj), dtype=bool)

    def eval_residuals(T_cur: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pts_cam = pts_obj @ T_cur[:3, :3].T + T_cur[:3, 3]
        uv_pred, valid = project_camera(pts_cam, cam)
        use_uv = uv_mask & valid
        res_list: list[np.ndarray] = []
        wt_list: list[np.ndarray] = []

        if np.any(use_uv):
            duv = (uv_pred[use_uv] - uv_obs[use_uv]).reshape(-1)
            # Huber IRLS weight per 2D point norm
            err_norm = np.linalg.norm(uv_pred[use_uv] - uv_obs[use_uv], axis=-1)
            w_pt = np.where(err_norm <= huber_delta_px, 1.0, huber_delta_px / np.maximum(err_norm, 1e-12))
            w_uv = np.repeat(w_pt, 2)
            res_list.append(duv)
            wt_list.append(w_uv)

        if depth_arr is not None:
            use_d = depth_mask & valid
            if np.any(use_d):
                dz = pts_cam[use_d, 2] - depth_arr[use_d]
                w_d = np.where(
                    np.abs(dz) <= huber_delta_depth_m,
                    1.0,
                    huber_delta_depth_m / np.maximum(np.abs(dz), 1e-12),
                )
                res_list.append(depth_weight * dz)
                wt_list.append(w_d)

        if not res_list:
            return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        return np.concatenate(res_list), np.concatenate(wt_list)

    def huber_cost(T_cur: np.ndarray) -> float:
        r, w = eval_residuals(T_cur)
        if r.size == 0:
            return float("inf")
        return 0.5 * float(np.sum(w * r * r))

    lam = 1e-3
    cur_cost = huber_cost(T)
    converged = False
    iters_done = 0

    for it in range(1, max_iters + 1):
        iters_done = it
        r0, w0 = eval_residuals(T)
        if r0.size < 6:
            break

        # Central-difference Jacobian wrt left-perturbation xi in se(3)
        J = np.zeros((r0.size, 6), dtype=np.float64)
        for k in range(6):
            e = np.zeros(6, dtype=np.float64)
            e[k] = eps_fd
            rp, _ = eval_residuals(se3_exp(e) @ T)
            rm, _ = eval_residuals(se3_exp(-e) @ T)
            if rp.size == r0.size and rm.size == r0.size:
                J[:, k] = (rp - rm) / (2.0 * eps_fd)

        JW = J.T * w0[None, :]
        H = JW @ J
        g = JW @ r0
        diag = np.maximum(np.diag(H), 1e-6)

        accepted = False
        for _ in range(12):
            A = H + lam * np.diag(diag)
            try:
                delta = -np.linalg.solve(A, g)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            T_cand = se3_exp(delta) @ T
            cand_cost = huber_cost(T_cand)
            if cand_cost < cur_cost:
                T = T_cand
                cur_cost = cand_cost
                lam = max(lam * 0.3, 1e-9)
                accepted = True
                if float(np.linalg.norm(delta)) < tol_step:
                    converged = True
                break
            lam *= 5.0

        if converged or not accepted:
            if not accepted and float(np.linalg.norm(g)) < 1e-4:
                converged = True
            break

    # Final diagnostics
    pts_cam = pts_obj @ T[:3, :3].T + T[:3, 3]
    uv_pred, valid = project_camera(pts_cam, cam)
    use_uv = uv_mask & valid
    if np.any(use_uv):
        errs = np.linalg.norm(uv_pred[use_uv] - uv_obs[use_uv], axis=-1)
        reproj_rmse = float(np.sqrt(np.mean(errs**2)))
        inliers = errs <= max(huber_delta_px * 2.0, 5.0)
        inlier_rmse = float(np.sqrt(np.mean(errs[inliers] ** 2))) if np.any(inliers) else reproj_rmse
    else:
        reproj_rmse = float("inf")
        inlier_rmse = float("inf")

    return PoseRecoveryResult(
        T_cam_obj=T,
        reproj_rmse_px=reproj_rmse,
        inlier_reproj_rmse_px=inlier_rmse,
        iterations=iters_done,
        converged=converged or inlier_rmse < 2.0,
    )


# ---------------------------------------------------------------------------
# 4. Pure-NumPy OpenArm v1 Forward Kinematics Oracle (from openarm_v1.urdf)
# ---------------------------------------------------------------------------


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF fixed-axis XYZ (equivalently intrinsic ZYX) rotation matrix Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rz @ Ry @ Rx


def make_transform(xyz: Sequence[float], rpy: Sequence[float]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rpy_to_matrix(float(rpy[0]), float(rpy[1]), float(rpy[2]))
    T[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return T


# Exact URDF chains from openarm_v1.urdf (read-only verified on popdesk)
_LEFT_CHAIN: list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float] | None]] = [
    ((0.0, 0.031, 0.698), (-1.5708, 0.0, 0.0), None),  # body_link0 -> left_link0
    ((0.0, 0.0, 0.0625), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),  # left_joint_1
    ((-0.0301, 0.0, 0.06), (-1.57079632679, 0.0, 0.0), (-1.0, 0.0, 0.0)),  # left_joint_2
    ((0.0301, 0.0, 0.06625), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),  # left_joint_3
    ((0.0, 0.0315, 0.15375), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),  # left_joint_4
    ((0.0, -0.0315, 0.0955), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),  # left_joint_5
    ((0.0375, 0.0, 0.1205), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),  # left_joint_6
    ((-0.0375, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, -1.0, 0.0)),  # left_joint_7
    ((0.0, 0.0, 0.1001), (0.0, 0.0, 0.0), None),  # left_link7 -> left_hand
]

_RIGHT_CHAIN: list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float] | None]] = [
    ((0.0, -0.031, 0.698), (1.5708, 0.0, 0.0), None),  # body_link0 -> right_link0
    ((0.0, 0.0, 0.0625), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),  # right_joint_1
    ((-0.0301, 0.0, 0.06), (1.57079632679, 0.0, 0.0), (-1.0, 0.0, 0.0)),  # right_joint_2
    ((0.0301, 0.0, 0.06625), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),  # right_joint_3
    ((0.0, 0.0315, 0.15375), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),  # right_joint_4
    ((0.0, -0.0315, 0.0955), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),  # right_joint_5
    ((0.0375, 0.0, 0.1205), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),  # right_joint_6
    ((-0.0375, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),  # right_joint_7
    ((0.0, 0.0, 0.1001), (0.0, 0.0, 0.0), None),  # right_link7 -> right_hand
]

_T_HAND_TCP = make_transform((0.0, 0.0, 0.08), (0.0, 0.0, 0.0))

OPENARM_JOINT_LIMITS: dict[str, tuple[float, float]] = {
    "left_joint_1": (-2.4435, 2.4435),
    "left_joint_2": (-3.3161, 0.1745),
    "left_joint_3": (-1.570796, 1.570796),
    "left_joint_4": (0.0, 2.443461),
    "left_joint_5": (-1.570796, 1.570796),
    "left_joint_6": (-0.785398, 0.785398),
    "left_joint_7": (-1.570796, 1.570796),
    "left_finger_joint1": (0.0, 0.05),
    "right_joint_1": (-2.4435, 2.4435),
    "right_joint_2": (-0.1745, 3.3161),
    "right_joint_3": (-1.570796, 1.570796),
    "right_joint_4": (0.0, 2.443461),
    "right_joint_5": (-1.570796, 1.570796),
    "right_joint_6": (-0.785398, 0.785398),
    "right_joint_7": (-1.570796, 1.570796),
    "right_finger_joint1": (0.0, 0.05),
}


def openarm_fk(q16: Sequence[float]) -> dict[str, np.ndarray]:
    """Independent OpenArm v1 forward kinematics in ``world`` (``body_link0``) frame.

    Args:
        q16: Length-16 joint vector ``[left_j1..j7, left_finger, right_j1..j7, right_finger]``.

    Returns:
        Dict of 4x4 SE(3) transforms for ``body_link0``, ``left_hand``, ``right_hand``,
        ``left_hand_tcp``, ``right_hand_tcp``, and all 4 Dec 9 calibrated cameras.
    """
    q = np.asarray(q16, dtype=np.float64).reshape(16)

    def _run_chain(chain, q_arm: np.ndarray) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        j_idx = 0
        for xyz, rpy, axis in chain:
            T = T @ make_transform(xyz, rpy)
            if axis is not None:
                R_q = np.eye(4, dtype=np.float64)
                R_q[:3, :3] = so3_exp(np.asarray(axis, dtype=np.float64) * float(q_arm[j_idx]))
                T = T @ R_q
                j_idx += 1
        return T

    T_body = np.eye(4, dtype=np.float64)
    T_left_hand = _run_chain(_LEFT_CHAIN, q[0:7])
    T_right_hand = _run_chain(_RIGHT_CHAIN, q[8:15])
    return {
        "body_link0": T_body,
        "left_hand": T_left_hand,
        "right_hand": T_right_hand,
        "left_hand_tcp": T_left_hand @ _T_HAND_TCP,
        "right_hand_tcp": T_right_hand @ _T_HAND_TCP,
        "chest_cam": T_body @ DEC9_CAMERAS["chest_cam"].T_parent_cam,
        "waist_cam": T_body @ DEC9_CAMERAS["waist_cam"].T_parent_cam,
        "left_wrist_cam": T_left_hand @ DEC9_CAMERAS["left_wrist_cam"].T_parent_cam,
        "right_wrist_cam": T_right_hand @ DEC9_CAMERAS["right_wrist_cam"].T_parent_cam,
    }


# ---------------------------------------------------------------------------
# 5. Independent Damiao MIT Actuator Step Equation & Open-Loop Rollout Oracle
# ---------------------------------------------------------------------------

DAMIAO_KP_MAX: float = 500.0
DAMIAO_KD_MAX: float = 5.0
DAMIAO_VEL_LPF_TAU_S: float = 4.88e-3
DAMIAO_VEL_LPF_TAU_STD_S: float = 0.28e-3

ANVIL2_GRAVITY_SCALES: dict[str, list[float]] = {
    "left": [0.737, 1.0743, 0.7813, 0.7993, 0.8645, 0.7536, 0.6074],
    "right": [0.7462, 1.0753, 0.6925, 0.753, 0.8395, 0.7605, 0.5867],
}

OPENARM_EFFORT_LIMITS_16: np.ndarray = np.array(
    [40.0, 40.0, 27.0, 27.0, 7.0, 7.0, 7.0, 10.0] * 2,
    dtype=np.float64,
)

GL45_BOTTLE_LIVE_BASE_M: np.ndarray = np.array(
    [0.33403126752039086, -0.039103245327819815, 0.3351179856429198],
    dtype=np.float64,
)
GL45_BOTTLE_OUTER_RADIUS_M: float = 0.028
GL45_BOTTLE_CLOSED_HEIGHT_M: float = 0.105
GL45_CAP_RADIUS_M: float = 0.027
GL45_CAP_HEIGHT_M: float = 0.025


@dataclass
class DamiaoActuatorState:
    """Internal state of the Damiao MIT motor model (per-joint or vectorized)."""

    qd_lpf: np.ndarray


@dataclass
class DamiaoStepOutput:
    tau_net: np.ndarray
    tau_pd: np.ndarray
    tau_friction: np.ndarray
    kp_eff: np.ndarray
    kd_eff: np.ndarray
    qd_lpf_next: np.ndarray


def damiao_mit_step(
    q: np.ndarray | float,
    qd: np.ndarray | float,
    cmd_q: np.ndarray | float,
    cmd_qd: np.ndarray | float,
    cmd_kp: np.ndarray | float,
    cmd_kd: np.ndarray | float,
    cmd_tau_ff: np.ndarray | float,
    qd_lpf_prev: np.ndarray | float,
    dt: float,
    *,
    tau_lpf_s: float = DAMIAO_VEL_LPF_TAU_S,
    kp_max: float = DAMIAO_KP_MAX,
    kd_max: float = DAMIAO_KD_MAX,
    viscous_damping: np.ndarray | float = 0.0,
    coulomb_friction: np.ndarray | float = 0.0,
    coulomb_vel_eps: float = 1e-2,
    torque_limit: np.ndarray | float | None = None,
    lpf_mode: str = "exact",
) -> DamiaoStepOutput:
    """Exact Damiao MIT motor actuator step equation.

    Implements:
      - Wire gain clamps: ``kp_eff = clip(cmd_kp, 0, 500.0)``,
        ``kd_eff = clip(cmd_kd, 0, 5.0)`` (``min(cmd_kd, 5.0)``).
      - Internal first-order 4.88 ms velocity LPF:
        ``alpha = 1 - exp(-dt / tau_lpf)`` (exact ZOH) or ``dt / (tau_lpf + dt)`` (Euler),
        ``qd_lpf_next = qd_lpf_prev + alpha * (qd - qd_lpf_prev)``.
      - MIT control law:
        ``tau_pd = kp_eff * (cmd_q - q) + kd_eff * (cmd_qd - qd_lpf_next) + cmd_tau_ff``.
      - Optional viscous + smooth Coulomb friction and torque saturation.
    """
    if dt <= 0.0:
        raise ValueError(f"dt must be positive, got {dt}")

    q_a = np.asarray(q, dtype=np.float64)
    qd_a = np.asarray(qd, dtype=np.float64)
    cmd_q_a = np.asarray(cmd_q, dtype=np.float64)
    cmd_qd_a = np.asarray(cmd_qd, dtype=np.float64)
    cmd_kp_a = np.asarray(cmd_kp, dtype=np.float64)
    cmd_kd_a = np.asarray(cmd_kd, dtype=np.float64)
    cmd_tau_a = np.asarray(cmd_tau_ff, dtype=np.float64)
    qd_lpf_a = np.asarray(qd_lpf_prev, dtype=np.float64)

    kp_eff = np.clip(cmd_kp_a, 0.0, kp_max)
    kd_eff = np.clip(cmd_kd_a, 0.0, kd_max)

    if tau_lpf_s <= 0.0:
        alpha = 1.0
    elif lpf_mode == "exact":
        alpha = 1.0 - math.exp(-dt / tau_lpf_s)
    elif lpf_mode == "euler":
        alpha = dt / (tau_lpf_s + dt)
    else:
        raise ValueError(f"Unknown lpf_mode: {lpf_mode!r}")

    qd_lpf_next = qd_lpf_a + alpha * (qd_a - qd_lpf_a)
    tau_pd = kp_eff * (cmd_q_a - q_a) + kd_eff * (cmd_qd_a - qd_lpf_next) + cmd_tau_a

    if torque_limit is not None:
        lim = np.asarray(torque_limit, dtype=np.float64)
        tau_pd = np.clip(tau_pd, -lim, lim)

    tau_fric = np.asarray(viscous_damping, dtype=np.float64) * qd_a + np.asarray(
        coulomb_friction, dtype=np.float64
    ) * np.tanh(qd_a / coulomb_vel_eps)
    tau_net = tau_pd - tau_fric

    return DamiaoStepOutput(
        tau_net=tau_net,
        tau_pd=tau_pd,
        tau_friction=tau_fric,
        kp_eff=kp_eff,
        kd_eff=kd_eff,
        qd_lpf_next=qd_lpf_next,
    )


def damiao_open_loop_rollout(
    q0: np.ndarray,
    qd0: np.ndarray,
    cmd_q: np.ndarray,
    cmd_qd: np.ndarray,
    cmd_kp: np.ndarray,
    cmd_kd: np.ndarray,
    cmd_tau_ff: np.ndarray,
    dt_seq: np.ndarray,
    inertia: np.ndarray,
    *,
    viscous_damping: np.ndarray | float = 0.0,
    coulomb_friction: np.ndarray | float = 0.0,
    tau_lpf_s: float = DAMIAO_VEL_LPF_TAU_S,
    torque_limit: np.ndarray | None = None,
    external_tau: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure open-loop 1-DOF/multi-joint Damiao actuator rollout (NO teacher forcing).

    Only ``(q0, qd0)`` are used to initialize ``t=0``. Every subsequent step integrates
    strictly from the simulated state ``(q_sim, qd_sim, qd_lpf)``.
    """
    T = len(dt_seq)
    q = np.asarray(q0, dtype=np.float64).copy()
    qd = np.asarray(qd0, dtype=np.float64).copy()
    qd_lpf = qd.copy()
    J = np.asarray(inertia, dtype=np.float64)

    q_hist = np.zeros((T + 1,) + q.shape, dtype=np.float64)
    qd_hist = np.zeros((T + 1,) + qd.shape, dtype=np.float64)
    tau_hist = np.zeros((T,) + q.shape, dtype=np.float64)
    q_hist[0] = q
    qd_hist[0] = qd

    for t in range(T):
        dt = float(dt_seq[t])
        step = damiao_mit_step(
            q=q,
            qd=qd,
            cmd_q=cmd_q[t],
            cmd_qd=cmd_qd[t],
            cmd_kp=cmd_kp[t],
            cmd_kd=cmd_kd[t],
            cmd_tau_ff=cmd_tau_ff[t],
            qd_lpf_prev=qd_lpf,
            dt=dt,
            tau_lpf_s=tau_lpf_s,
            viscous_damping=viscous_damping,
            coulomb_friction=coulomb_friction,
            torque_limit=torque_limit,
        )
        qd_lpf = step.qd_lpf_next
        tau_ext = external_tau[t] if external_tau is not None else 0.0
        qdd = (step.tau_net + tau_ext) / J
        qd = qd + qdd * dt
        q = q + qd * dt
        q_hist[t + 1] = q
        qd_hist[t + 1] = qd
        tau_hist[t] = step.tau_pd

    return q_hist, qd_hist, tau_hist


# ---------------------------------------------------------------------------
# 6. Provenance Schema Validator (Anti-PopSim Ground Truth Gate)
# ---------------------------------------------------------------------------

ALLOWED_PROVENANCE_TAGS: frozenset[str] = frozenset(
    {
        "anvil2_sysid",
        "din_168_1",
        "openarm_v1_urdf",
        "dec9_calib",
        "unverified_placeholder",
    }
)

# Unmeasured bottle thread resistance parameters that MUST carry "unverified_placeholder"
REQUIRED_UNVERIFIED_PLACEHOLDER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"breakaway.*torque", re.IGNORECASE),
    re.compile(r"running.*torque", re.IGNORECASE),
    re.compile(r"seal_release_angle", re.IGNORECASE),
    re.compile(r"thread.*damping|damping.*nm_s_per_rad", re.IGNORECASE),
    re.compile(r"thread.*friction", re.IGNORECASE),
)

# Non-physical metadata / index / metric / timestamp keys exempt from physical provenance requirement
NON_PHYSICAL_META_KEYS: frozenset[str] = frozenset(
    {
        "version",
        "schema_version",
        "seed",
        "seed_id",
        "index",
        "episode_index",
        "count",
        "num_episodes",
        "num_train",
        "num_held_out",
        "num_frames",
        "num_samples",
        "num_seeds",
        "num_joints",
        "width",
        "height",
        "width_px",
        "height_px",
        "fps",
        "capture_fps",
        "size_bytes",
        "file_size_bytes",
        "duration_s",
        "t_start_ns",
        "t_end_ns",
        "t_ns",
        "timestamp_ns",
        "dt_mean_ms",
        "dt_std_ms",
        "dt_min_ms",
        "dt_max_ms",
        "dt_p95_ms",
        "dt_p99_ms",
        "dt_jitter_ms",
        "rmse",
        "train_rmse",
        "held_out_rmse",
        "open_loop_rmse",
        "open_loop_rmse_rad",
        "open_loop_rmse_nm",
        "rms_px",
        "training_rms_px",
        "held_out_rms_px",
        "all_view_rms_px",
        "reproj_rmse_px",
        "r2",
        "mae",
        "max_error",
        "horizon_s",
        "horizon_steps",
        "split_ratio",
        "held_out_fraction",
        "provenance",
        "source",
        "notes",
        "note",
        "description",
        "todo",
        "warnings",
        "warning",
        "created_at",
        "generated_at",
        "calibrated_at",
        "git_commit",
        "sha256",
    }
)


def _is_numeric_leaf(val: Any) -> bool:
    if isinstance(val, bool) or val is None:
        return False
    if isinstance(val, (int, float)):
        return True
    if isinstance(val, list) and len(val) > 0:
        if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in val):
            return True
        # 2D numeric matrix (e.g. K, T_parent_cam)
        if all(
            isinstance(row, list)
            and len(row) > 0
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in row)
            for row in val
        ):
            return True
    return False


def _extract_tag(raw: Any) -> str | None:
    """Return canonical allowed tag string if raw is a valid tag (or list of valid tags)."""
    if isinstance(raw, str):
        s = raw.strip()
        if s in ALLOWED_PROVENANCE_TAGS:
            return s
        return None
    if isinstance(raw, list) and raw and all(isinstance(x, str) for x in raw):
        tags = [x.strip() for x in raw]
        if all(t in ALLOWED_PROVENANCE_TAGS for t in tags):
            return ",".join(tags)
    return None


def _is_non_physical_key(key: str, full_path: str) -> bool:
    kl = key.lower()
    if kl in NON_PHYSICAL_META_KEYS:
        return True
    if any(
        kl.endswith(suf)
        for suf in (
            "_ns",
            "_count",
            "_idx",
            "_index",
            "_rmse",
            "_rmse_rad",
            "_rmse_nm",
            "_rmse_px",
            "_rms_px",
            "_mae",
            "_r2",
            "_bytes",
            "_sha256",
            "_steps",
        )
    ):
        return True
    # Manifest / telemetry / metric subtrees aren't physical model constants
    pl = full_path.lower()
    if any(
        seg in pl
        for seg in (
            ".metrics.",
            ".validation.",
            ".held_out_metrics.",
            ".train_metrics.",
            ".summary.",
            ".timing.",
            ".timestamps.",
            ".episodes[",
            ".train_episodes[",
            ".held_out_episodes[",
            ".seeds[",
        )
    ):
        return True
    return False


@dataclass
class ProvenanceViolation:
    file: str
    path: str
    reason: str
    found_tag: Any = None


@dataclass
class ProvenanceReport:
    passed: bool
    checked_params: int
    unverified_placeholder_params: list[str] = field(default_factory=list)
    violations: list[ProvenanceViolation] = field(default_factory=list)


def validate_dict_provenance(
    data: Mapping[str, Any],
    *,
    file_label: str = "<dict>",
    skip_non_physical_files: bool = True,
) -> ProvenanceReport:
    """Validate that every physical parameter in a config dict carries an allowed provenance tag.

    Supported clean JSON provenance patterns:
      1. Tagged leaf object: ``{"value": 0.12, "provenance": "unverified_placeholder"}``
      2. Sibling map: ``{"param_a": 1.0, "provenance": {"param_a": "din_168_1"}}``
      3. Section-level inheritance: ``{"provenance": "dec9_calib", "K": [...], "D": [...]}``

    Strictly rejects:
      - Physical numeric leaves without any allowed provenance tag;
      - Disallowed/unknown provenance strings (e.g. ``"popsim"``, ``"estimated"``, ``""``);
      - Any PopSim reference without ``"unverified_placeholder"``;
      - Unmeasured bottle thread resistance parameters tagged with anything other than
        ``"unverified_placeholder"``.
    """
    violations: list[ProvenanceViolation] = []
    checked = 0
    placeholders: list[str] = []

    fname = Path(file_label).name.lower()
    if skip_non_physical_files and fname in {
        "anvil_data_manifest.json",
        "real_home_seeds.json",
    }:
        # Still check for forbidden unmarked popsim strings anywhere in the file
        _scan_forbidden_popsim(data, file_label, "$", violations)
        return ProvenanceReport(
            passed=len(violations) == 0,
            checked_params=0,
            unverified_placeholder_params=[],
            violations=violations,
        )

    def _walk(
        node: Any,
        path: str,
        inherited_tag: str | None,
        sibling_prov_map: Mapping[str, Any] | None,
    ) -> None:
        nonlocal checked
        if isinstance(node, Mapping):
            # Case A: Tagged leaf {"value": <num>, "provenance": "<tag>"}
            if "value" in node and ("provenance" in node or "source" in node):
                raw_tag = node.get("provenance")
                raw_src = node.get("source")
                tag = _extract_tag(raw_tag)
                if tag is None and raw_tag is None:
                    tag = _extract_tag(raw_src)
                if _is_numeric_leaf(node["value"]):
                    checked += 1
                    _check_param_tag(path, tag, raw_tag if raw_tag is not None else raw_src, raw_src)
                    return

            # Section-level provenance string or per-key provenance mapping
            sec_prov = node.get("provenance")
            cur_inherited = inherited_tag
            cur_map: dict[str, Any] = dict(sibling_prov_map) if sibling_prov_map else {}

            if isinstance(sec_prov, str):
                parsed = _extract_tag(sec_prov)
                if parsed is None:
                    violations.append(
                        ProvenanceViolation(
                            file=file_label,
                            path=f"{path}.provenance",
                            reason=(
                                f"Disallowed provenance tag {sec_prov!r}; must be one of "
                                f"{sorted(ALLOWED_PROVENANCE_TAGS)}"
                            ),
                            found_tag=sec_prov,
                        )
                    )
                else:
                    cur_inherited = parsed
            elif isinstance(sec_prov, Mapping):
                for pk, pv in sec_prov.items():
                    cur_map[pk] = pv
            elif sec_prov is not None:
                parsed = _extract_tag(sec_prov)
                if parsed is None:
                    violations.append(
                        ProvenanceViolation(
                            file=file_label,
                            path=f"{path}.provenance",
                            reason=f"Invalid provenance value {sec_prov!r}",
                            found_tag=sec_prov,
                        )
                    )
                else:
                    cur_inherited = parsed

            # Also flag raw "popsim" claims in source/note fields unless unverified_placeholder
            if isinstance(node.get("source"), str) and "popsim" in node["source"].lower():
                if cur_inherited != "unverified_placeholder" and "unverified_placeholder" not in node["source"].lower():
                    violations.append(
                        ProvenanceViolation(
                            file=file_label,
                            path=f"{path}.source",
                            reason="PopSim referenced as source without 'unverified_placeholder' provenance",
                            found_tag=node["source"],
                        )
                    )

            for k, v in node.items():
                if k in ("provenance", "source", "notes", "note", "description", "todo", "warnings"):
                    continue
                child_path = f"{path}.{k}"
                if _is_non_physical_key(k, child_path):
                    continue

                # Check per-key sibling provenance override
                key_raw = cur_map.get(k)
                key_tag = _extract_tag(key_raw) if key_raw is not None else None
                if key_raw is not None and key_tag is None and not isinstance(key_raw, Mapping):
                    violations.append(
                        ProvenanceViolation(
                            file=file_label,
                            path=f"{path}.provenance.{k}",
                            reason=(
                                f"Disallowed provenance tag {key_raw!r}; must be one of "
                                f"{sorted(ALLOWED_PROVENANCE_TAGS)}"
                            ),
                            found_tag=key_raw,
                        )
                    )

                eff_tag = key_tag if key_tag is not None else cur_inherited
                next_map = key_raw if isinstance(key_raw, Mapping) else None

                if _is_numeric_leaf(v):
                    checked += 1
                    _check_param_tag(child_path, eff_tag, key_raw if key_raw is not None else sec_prov, None)
                elif isinstance(v, Mapping):
                    _walk(v, child_path, eff_tag, next_map)
                elif isinstance(v, list):
                    for idx, item in enumerate(v):
                        if isinstance(item, (Mapping, list)):
                            _walk(item, f"{child_path}[{idx}]", eff_tag, None)
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                if isinstance(item, (Mapping, list)):
                    _walk(item, f"{path}[{idx}]", inherited_tag, None)

    def _check_param_tag(path: str, tag: str | None, raw_tag: Any, raw_src: Any) -> None:
        if tag is None:
            violations.append(
                ProvenanceViolation(
                    file=file_label,
                    path=path,
                    reason=(
                        f"Missing or invalid provenance tag ({raw_tag!r}); must be one of "
                        f"{sorted(ALLOWED_PROVENANCE_TAGS)}"
                    ),
                    found_tag=raw_tag,
                )
            )
            return

        if "unverified_placeholder" in tag.split(","):
            placeholders.append(path)

        # PopSim text in source must ONLY accompany unverified_placeholder
        if isinstance(raw_src, str) and "popsim" in raw_src.lower() and tag != "unverified_placeholder":
            violations.append(
                ProvenanceViolation(
                    file=file_label,
                    path=path,
                    reason=f"PopSim-sourced parameter must be tagged 'unverified_placeholder', got {tag!r}",
                    found_tag=tag,
                )
            )

        # Unmeasured bottle thread resistance MUST be tagged unverified_placeholder
        for pat in REQUIRED_UNVERIFIED_PLACEHOLDER_PATTERNS:
            if pat.search(path) and "unverified_placeholder" not in tag.split(","):
                violations.append(
                    ProvenanceViolation(
                        file=file_label,
                        path=path,
                        reason=(
                            f"Unmeasured bottle thread resistance parameter must be tagged "
                            f"'unverified_placeholder', got {tag!r}"
                        ),
                        found_tag=tag,
                    )
                )
                break

    _walk(data, "$", None, None)
    return ProvenanceReport(
        passed=len(violations) == 0,
        checked_params=checked,
        unverified_placeholder_params=placeholders,
        violations=violations,
    )


def _scan_forbidden_popsim(
    node: Any, file_label: str, path: str, violations: list[ProvenanceViolation]
) -> None:
    if isinstance(node, Mapping):
        prov = node.get("provenance")
        for k, v in node.items():
            if isinstance(v, str) and "popsim" in v.lower():
                if prov != "unverified_placeholder" and "unverified_placeholder" not in v.lower() and "not ground truth" not in v.lower():
                    violations.append(
                        ProvenanceViolation(
                            file=file_label,
                            path=f"{path}.{k}",
                            reason="Unmarked PopSim reference without 'unverified_placeholder'",
                            found_tag=v,
                        )
                    )
            else:
                _scan_forbidden_popsim(v, file_label, f"{path}.{k}", violations)
    elif isinstance(node, list):
        for i, item in enumerate(node):
            _scan_forbidden_popsim(item, file_label, f"{path}[{i}]", violations)


def validate_configs_provenance(configs_dir: Path | str) -> ProvenanceReport:
    """Scan every ``*.json`` under ``configs_dir`` and aggregate provenance validation."""
    root = Path(configs_dir)
    if not root.exists():
        return ProvenanceReport(
            passed=False,
            checked_params=0,
            violations=[
                ProvenanceViolation(
                    file=str(root),
                    path="$",
                    reason="configs/ directory does not exist",
                )
            ],
        )

    json_files = sorted(root.rglob("*.json"))
    if not json_files:
        return ProvenanceReport(
            passed=False,
            checked_params=0,
            violations=[
                ProvenanceViolation(
                    file=str(root),
                    path="$",
                    reason="No JSON config files found under configs/",
                )
            ],
        )

    total_checked = 0
    all_placeholders: list[str] = []
    all_violations: list[ProvenanceViolation] = []

    for jf in json_files:
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
        except Exception as exc:
            all_violations.append(
                ProvenanceViolation(file=str(jf), path="$", reason=f"Invalid JSON: {exc}")
            )
            continue
        if not isinstance(data, Mapping):
            continue
        rep = validate_dict_provenance(data, file_label=str(jf))
        total_checked += rep.checked_params
        all_placeholders.extend(f"{jf.name}:{p}" for p in rep.unverified_placeholder_params)
        all_violations.extend(rep.violations)

    return ProvenanceReport(
        passed=len(all_violations) == 0,
        checked_params=total_checked,
        unverified_placeholder_params=all_placeholders,
        violations=all_violations,
    )


# ---------------------------------------------------------------------------
# 7. Adversarial Detectors (Leakage, Timestamps, HOME Seed Purity, Anvil R/O)
# ---------------------------------------------------------------------------


def canonical_episode_key(entry: Any) -> str:
    """Normalize an episode identifier/path/dict into a canonical comparable key."""
    if isinstance(entry, str):
        s = entry.strip().replace("\\", "/")
        # Strip leading prefixes down to dataset/filename.mcap if present
        parts = [p for p in s.split("/") if p]
        if len(parts) >= 2 and parts[-1].endswith(".mcap"):
            return f"{parts[-2]}/{parts[-1]}"
        return "/".join(parts)
    if isinstance(entry, Mapping):
        for k in ("episode_id", "id", "rel_path", "relative_path", "path", "mcap_path", "file"):
            if k in entry and entry[k]:
                return canonical_episode_key(str(entry[k]))
        if "dataset" in entry and "episode" in entry:
            return f"{entry['dataset']}/{entry['episode']}"
    return str(entry)


def check_train_heldout_disjoint(
    train_entries: Iterable[Any],
    heldout_entries: Iterable[Any],
) -> tuple[bool, list[str]]:
    """Verify train and held-out episode lists are non-empty and strictly disjoint."""
    train_list = list(train_entries)
    held_list = list(heldout_entries)
    errors: list[str] = []
    if not train_list:
        errors.append("Train episode set is empty")
    if not held_list:
        errors.append("Held-out episode set is empty")

    train_keys = {canonical_episode_key(e) for e in train_list}
    held_keys = {canonical_episode_key(e) for e in held_list}
    overlap = sorted(train_keys & held_keys)
    if overlap:
        errors.append(f"Train/held-out episode overlap detected ({len(overlap)}): {overlap[:10]}")

    # Also check sha256 overlap if entries are dicts carrying hashes
    train_hashes = {
        e["sha256"] for e in train_list if isinstance(e, Mapping) and e.get("sha256")
    }
    held_hashes = {
        e["sha256"] for e in held_list if isinstance(e, Mapping) and e.get("sha256")
    }
    hash_overlap = sorted(train_hashes & held_hashes)
    if hash_overlap:
        errors.append(f"Train/held-out SHA256 content overlap detected: {hash_overlap[:5]}")

    return len(errors) == 0, errors


def check_real_mcap_timestamps(
    timestamps_ns: Sequence[int | float],
    *,
    min_samples: int = 20,
    min_jitter_ns: float = 1_000.0,
) -> tuple[bool, dict[str, float], list[str]]:
    """Verify timestamp array comes from real hardware MCAPs, not synthetic uniform 30Hz/60Hz.

    Checks:
      - At least ``min_samples`` finite timestamps.
      - Strictly monotonically increasing (``dt > 0``).
      - Non-zero timing jitter (``std(dt_ns) >= min_jitter_ns``, i.e. >= 1 us;
        real anvil hardware shows ~0.5-1.0 ms jitter on 100 Hz ``/robot/state``).
      - Rejects exact uniform synthetic intervals (e.g. constant 1/30 s = 33.333333 ms).
    """
    arr = np.asarray(timestamps_ns, dtype=np.float64)
    errors: list[str] = []
    if arr.size < min_samples:
        return False, {}, [f"Too few timestamp samples: {arr.size} < {min_samples}"]
    if not np.all(np.isfinite(arr)):
        return False, {}, ["Non-finite timestamp values"]

    dts = np.diff(arr)
    if np.any(dts <= 0.0):
        errors.append(f"Non-monotonic timestamps: {int(np.sum(dts <= 0.0))} steps with dt <= 0")

    dt_mean = float(np.mean(dts))
    dt_std = float(np.std(dts))
    dt_min = float(np.min(dts))
    dt_max = float(np.max(dts))
    unique_dts = int(np.unique(np.round(dts, 3)).size)

    if dt_std < min_jitter_ns:
        errors.append(
            f"Suspiciously uniform synthetic timestamps: dt_std={dt_std:.2f} ns "
            f"(mean={dt_mean / 1e6:.4f} ms, unique_dts={unique_dts}); real MCAPs have >1 us jitter"
        )
    if unique_dts <= 2:
        errors.append(
            f"Only {unique_dts} distinct dt values across {arr.size} samples (looks synthetic)"
        )

    stats = {
        "count": float(arr.size),
        "dt_mean_ms": dt_mean / 1e6,
        "dt_std_ms": dt_std / 1e6,
        "dt_min_ms": dt_min / 1e6,
        "dt_max_ms": dt_max / 1e6,
        "unique_dts": float(unique_dts),
    }
    return len(errors) == 0, stats, errors


def check_home_seed_purity(
    q16: Sequence[float],
    bottle_base_m: Sequence[float] = GL45_BOTTLE_LIVE_BASE_M,
    *,
    finger_open_min_m: float = 0.032,
    finger_open_max_m: float = 0.052,
    min_tcp_bottle_clearance_m: float = 0.05,
    joint_limit_tol_rad: float = 0.05,
) -> tuple[bool, dict[str, float], list[str]]:
    """Verify one HOME seed is genuinely open-hand and clear of the GL45 bottle.

    Checks:
      1. All 16 joints finite and within ``openarm_v1.urdf`` limits (with small sensor tol).
      2. Both finger joints (indices 7 and 15, URDF prismatic ``[0, 0.05] m`` where ``0.05`` = open)
         are within ``[finger_open_min_m, finger_open_max_m]`` (rejects closed/pre-grasped fingers!).
      3. Independent URDF FK positions of ``left_hand_tcp`` and ``right_hand_tcp`` maintain
         signed surface clearance ``>= min_tcp_bottle_clearance_m`` from the GL45 bottle cylinder
         (radius ``0.028 m``, height ``0.105 m`` above ``bottle_base_m``).
    """
    q = np.asarray(q16, dtype=np.float64)
    errors: list[str] = []
    if q.shape != (16,):
        return False, {}, [f"Expected 16-element joint vector, got shape {q.shape}"]
    if not np.all(np.isfinite(q)):
        return False, {}, ["Non-finite joint values in HOME seed"]

    # 1. Joint limits
    ordered_names = list(OPENARM_JOINT_LIMITS.keys())
    for idx, jname in enumerate(ordered_names):
        lo, hi = OPENARM_JOINT_LIMITS[jname]
        if q[idx] < lo - joint_limit_tol_rad or q[idx] > hi + joint_limit_tol_rad:
            errors.append(
                f"Joint {jname} (idx {idx}) = {q[idx]:.4f} outside URDF limits [{lo:.4f}, {hi:.4f}]"
            )

    # 2. Finger opening bounds (0.0 = closed, 0.05 = fully open)
    lf, rf = float(q[7]), float(q[15])
    if not (finger_open_min_m <= lf <= finger_open_max_m):
        errors.append(
            f"Left finger {lf:.4f} m outside open HOME bounds [{finger_open_min_m}, {finger_open_max_m}] m"
        )
    if not (finger_open_min_m <= rf <= finger_open_max_m):
        errors.append(
            f"Right finger {rf:.4f} m outside open HOME bounds [{finger_open_min_m}, {finger_open_max_m}] m"
        )

    # 3. Independent FK TCP clearance from bottle cylinder
    fk = openarm_fk(q)
    base = np.asarray(bottle_base_m, dtype=np.float64).reshape(3)

    def _cylinder_surface_distance(p: np.ndarray) -> float:
        rel = p - base
        r_xy = float(np.hypot(rel[0], rel[1])) - GL45_BOTTLE_OUTER_RADIUS_M
        if rel[2] < 0.0:
            dz = -float(rel[2])
        elif rel[2] > GL45_BOTTLE_CLOSED_HEIGHT_M:
            dz = float(rel[2]) - GL45_BOTTLE_CLOSED_HEIGHT_M
        else:
            dz = 0.0
        if r_xy <= 0.0 and dz == 0.0:
            # Inside bottle cylinder
            return max(r_xy, -min(float(rel[2]), GL45_BOTTLE_CLOSED_HEIGHT_M - float(rel[2])))
        return float(math.hypot(max(r_xy, 0.0), dz))

    left_tcp = fk["left_hand_tcp"][:3, 3]
    right_tcp = fk["right_hand_tcp"][:3, 3]
    left_clear = _cylinder_surface_distance(left_tcp)
    right_clear = _cylinder_surface_distance(right_tcp)

    if left_clear < min_tcp_bottle_clearance_m:
        errors.append(
            f"Left TCP clearance {left_clear:.4f} m < {min_tcp_bottle_clearance_m:.4f} m "
            f"(tcp={np.round(left_tcp, 4).tolist()}, bottle_base={np.round(base, 4).tolist()})"
        )
    if right_clear < min_tcp_bottle_clearance_m:
        errors.append(
            f"Right TCP clearance {right_clear:.4f} m < {min_tcp_bottle_clearance_m:.4f} m "
            f"(tcp={np.round(right_tcp, 4).tolist()}, bottle_base={np.round(base, 4).tolist()})"
        )

    info = {
        "left_finger_m": lf,
        "right_finger_m": rf,
        "left_tcp_clearance_m": left_clear,
        "right_tcp_clearance_m": right_clear,
    }
    return len(errors) == 0, info, errors


# Patterns indicating forbidden writes or robot commands directed to anvil
_FORBIDDEN_ANVIL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "SSH/rsync/scp write to anvil",
        re.compile(
            r"(?:scp|rsync)[^\n]*(?<![A-Za-z0-9_.-])(?:anvil|10\.147\.17\.114):",
            re.IGNORECASE,
        ),
    ),
    (
        "Remote mutating command over ssh anvil",
        re.compile(
            r"ssh[^\n]*(?:anvil|10\.147\.17\.114)[^\n]*(?:\brm\b|\bmv\b|\bcp\b|\btee\b|>>?|\bsystemctl\b|\bkill\b|\bmkdir\b|\btouch\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "HTTP mutating request to anvil",
        re.compile(
            r"(?:requests\.(?:post|put|patch|delete)|curl[^\n]*-X\s*(?:POST|PUT|PATCH|DELETE))[^\n]*(?:anvil|10\.147\.17\.114)",
            re.IGNORECASE,
        ),
    ),
    (
        "Direct hardware Damiao/robot command call",
        re.compile(
            r"\bDamiaoBus\b|\banvil\.hw\b|send_robot_command|enable_motors|zero\s*\(\s*kind\s*=",
            re.IGNORECASE,
        ),
    ),
)


def audit_source_no_anvil_writes(paths: Sequence[Path]) -> list[str]:
    """Static source audit verifying scripts/modules NEVER write to or command ``anvil``."""
    findings: list[str] = []
    for p in paths:
        if not p.exists() or not p.is_file():
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            for label, pat in _FORBIDDEN_ANVIL_PATTERNS:
                m = pat.search(line)
                if m:
                    # Allow rsync/scp *from* anvil (anvil:/path as source, local path as destination)
                    if "SSH/rsync/scp write" in label:
                        tail = line[m.start() :]
                        # Tokenize both shell strings and Python list args cleanly
                        raw_tokens = re.findall(r"""[A-Za-z0-9_./:@=~+-]+""", tail)
                        # Drop leading rsync/scp command word and option flags
                        args = [t for t in raw_tokens[1:] if not t.startswith("-")]
                        anvil_idxs = [
                            i
                            for i, t in enumerate(args)
                            if re.search(r"(?:anvil|10\.147\.17\.114):", t)
                        ]
                        # Pull from anvil has anvil: as an earlier arg and a local destination after it
                        if anvil_idxs and len(args) >= 2 and max(anvil_idxs) < len(args) - 1:
                            continue
                    findings.append(f"{p}:{lineno}: {label}: {stripped[:160]}")
    return findings
