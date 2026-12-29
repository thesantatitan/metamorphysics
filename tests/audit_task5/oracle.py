"""Independent geometric, optical, photometric, and anti-cheat oracle for Task 5 visual audits.

All forward kinematics, plumb_bob / equidistant fisheye projections, ray-cylinder / GL45
analytic intersections, HSV blue-cap detection, and SSIM / MAE / Histogram TV metrics are
implemented here purely in NumPy + SciPy + Python stdlib with ZERO imports from
``openarm_mmp`` so the auditor cannot share a bug or shortcut with the renderer under test.
"""

from __future__ import annotations

import json
import math
import os
import socket
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter

# ---------------------------------------------------------------------------
# Canonical Constants & Baselines (SPEC.md + Dec 9 calibration + visual_gap.md)
# ---------------------------------------------------------------------------
POLICY_CAMERAS: tuple[str, ...] = (
    "waist_cam",
    "chest_cam",
    "left_wrist_cam",
    "right_wrist_cam",
)

EXPECTED_DISTORTION_MODELS: dict[str, str] = {
    "waist_cam": "plumb_bob",
    "chest_cam": "plumb_bob",
    "left_wrist_cam": "equidistant",
    "right_wrist_cam": "equidistant",
}

EXPECTED_PARENT_LINKS: dict[str, str] = {
    "waist_cam": "body_link0",
    "chest_cam": "body_link0",
    "left_wrist_cam": "left_hand",
    "right_wrist_cam": "right_hand",
}

# Canonical segmentation IDs
SEG_BACKGROUND = 0
SEG_WORKCELL = 1
SEG_ROBOT = 2
SEG_BOTTLE = 3
SEG_CAP = 4

# Canonical 16-DoF ordering: [L_jaw_m, L_j1..7, R_jaw_m, R_j1..7]
CANONICAL_DOFS: tuple[str, ...] = (
    "left_finger_joint1",
    "left_joint_1",
    "left_joint_2",
    "left_joint_3",
    "left_joint_4",
    "left_joint_5",
    "left_joint_6",
    "left_joint_7",
    "right_finger_joint1",
    "right_joint_1",
    "right_joint_2",
    "right_joint_3",
    "right_joint_4",
    "right_joint_5",
    "right_joint_6",
    "right_joint_7",
)

# Measured rest pose (elbows at 90 deg, jaws open)
DEFAULT_HOME_Q16 = np.array(
    [
        0.05, 0.0, 0.0, 0.0, math.pi / 2, 0.0, 0.0, 0.0,
        0.05, 0.0, 0.0, 0.0, math.pi / 2, 0.0, 0.0, 0.0,
    ],
    dtype=np.float64,
)

# Unobstructed URDF-legal pose framing the GL45 bottle & cap with >= 69 px border
# margin in all four calibrated cameras (waist, chest, left wrist, right wrist).
AUDIT_CLEAR_Q16 = np.array(
    [
        0.04,  0.40, -0.25, 0.00, 1.70, 0.0, -0.50, -0.60,
        0.04, -0.40,  0.25, 0.30, 1.70, 0.0,  0.50,  0.60,
    ],
    dtype=np.float64,
)

# Secondary moving pose (valid URDF limits) for parallax & responsiveness checks
AUDIT_MOVED_Q16 = np.array(
    [
        0.025,  0.20, -0.15,  0.15, 1.50, 0.10, -0.30, -0.40,
        0.025, -0.20,  0.15,  0.15, 1.50, -0.10, 0.30,  0.40,
    ],
    dtype=np.float64,
)

# DIN 168-1 GL45 100 mL Bottle & PP Cap geometry (SPEC.md & bottle.json)
BODY_CENTER_M = 0.034      # bottle link origin height above glass base
CAP_CENTER_M = 0.0925      # seated cap center height above glass base
BOTTLE_OUTER_RADIUS_M = 0.028
BOTTLE_GLASS_HEIGHT_M = 0.100
BOTTLE_LOWER_Z_RANGE_M = (-0.034, 0.031)    # lower cylindrical glass body in bottle frame
BOTTLE_SHOULDER_Z_RANGE_M = (0.031, 0.044)  # tapered shoulder frustum in bottle frame
BOTTLE_NECK_Z_RANGE_M = (0.044, 0.066)      # neck cylinder in bottle frame
BOTTLE_NECK_RADIUS_M = 0.0225  # DIN 168-1 GL45 neck major radius (45.0 mm / 2)
CAP_OUTER_RADIUS_M = 0.027
CAP_MEAN_FLUTED_RADIUS_M = 0.02655          # 0.9 mm peak-to-trough flutes on 27.0 mm crest
CAP_HEIGHT_M = 0.025
CAP_HALF_HEIGHT_M = 0.0125

# Baseline metrics from docs/visual_gap.md (734 held-out quartets)
VISUAL_GAP_BASELINE: dict[str, dict[str, dict[str, float]]] = {
    "waist_cam": {
        "legacy": {"rgb_mae": 59.17, "gray_mae": 59.83, "ssim": 0.425, "hist_tv": 0.670},
        "fitted": {"rgb_mae": 29.90, "gray_mae": 29.91, "ssim": 0.580, "hist_tv": 0.163},
    },
    "chest_cam": {
        "legacy": {"rgb_mae": 49.08, "gray_mae": 49.33, "ssim": 0.384, "hist_tv": 0.533},
        "fitted": {"rgb_mae": 28.38, "gray_mae": 28.35, "ssim": 0.523, "hist_tv": 0.179},
    },
    "left_wrist_cam": {
        "legacy": {"rgb_mae": 61.15, "gray_mae": 61.07, "ssim": 0.410, "hist_tv": 0.661},
        "fitted": {"rgb_mae": 40.37, "gray_mae": 40.09, "ssim": 0.486, "hist_tv": 0.263},
    },
    "right_wrist_cam": {
        "legacy": {"rgb_mae": 76.17, "gray_mae": 75.73, "ssim": 0.349, "hist_tv": 0.642},
        "fitted": {"rgb_mae": 60.36, "gray_mae": 60.37, "ssim": 0.426, "hist_tv": 0.459},
    },
    "mean": {
        "legacy": {"rgb_mae": 61.39, "gray_mae": 61.49, "ssim": 0.392, "hist_tv": 0.627},
        "fitted": {"rgb_mae": 39.75, "gray_mae": 39.68, "ssim": 0.504, "hist_tv": 0.266},
    },
}

# Protected popdesk services & read-only anvil host (SPEC.md)
FORBIDDEN_POPDESK_PORTS: tuple[int, ...] = (8780, 8767, 8299)
ANVIL_READONLY_IP = "10.147.17.114"
GPU_BENCH_LOCK_PATH = "/tmp/mmp_gpu_bench.lock"

SOFTWARE_GL_TOKENS: tuple[str, ...] = (
    "llvmpipe",
    "softpipe",
    "swrast",
    "mesa",
    "swiftshader",
    "lavapipe",
    "virgl",
    "svga3d",
    "microsoft basic render",
)


# ---------------------------------------------------------------------------
# Read-Only Asset Discovery (works on popdesk and local Mac dev/backup paths)
# ---------------------------------------------------------------------------
def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _first_existing(candidates: list[Path], label: str) -> Path:
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Could not locate {label}. Checked: {[str(p) for p in candidates]}"
    )


def discover_asset_paths() -> dict[str, Path]:
    """Locate canonical read-only assets independently of openarm_mmp."""
    home = Path.home()
    env_sim = os.environ.get("METAMORPHYSICS_SIM_WORKFLOWS_ROOT")
    env_anvil = os.environ.get("METAMORPHYSICS_ANVIL_NEWSTACK_ROOT")

    sim_candidates: list[Path] = []
    if env_sim:
        sim_candidates.append(Path(env_sim))
    sim_candidates.extend(
        [
            home / "metamorphysics-assets/sim-workflows-testing",
            Path("/home/devrajput/metamorphysics-assets/sim-workflows-testing"),
            Path("/Users/devrajput/Documents/metamorphysics-backup-old/metamorphysics-assets/sim-workflows-testing"),
            Path("/Users/devrajput/Documents/sim-workflows-testing"),
        ]
    )

    anvil_candidates: list[Path] = []
    if env_anvil:
        anvil_candidates.append(Path(env_anvil))
    anvil_candidates.extend(
        [
            home / "metamorphysics-assets/anvil-newstack",
            Path("/home/devrajput/metamorphysics-assets/anvil-newstack"),
            Path("/Users/devrajput/Documents/metamorphysics-backup-old/metamorphysics-assets/anvil-newstack"),
            Path("/Users/devrajput/Documents/anvil-newstack"),
        ]
    )

    sim_root = _first_existing(sim_candidates, "sim-workflows-testing assets")
    anvil_root = _first_existing(anvil_candidates, "anvil-newstack calibrations")

    out: dict[str, Path] = {
        "sim_root": sim_root,
        "anvil_root": anvil_root,
        "calibrations_dir": anvil_root / "calibrations",
        "urdf_path": sim_root / "assets/robot/openarm_v1.urdf",
        "scene_json": sim_root / ".artifacts/photoreal-sim-env/scene.json",
        "bottle_json": sim_root / "config/bottle.json",
        "worktop_png": sim_root / ".artifacts/photoreal-sim-env/worktop.png",
    }

    visual_npz_candidates = [
        sim_root / ".artifacts/dec8-replay-dec9-calibration/visual.npz",
        sim_root / ".artifacts/policy-rollouts/visual.npz",
    ]
    for p in visual_npz_candidates:
        if p.is_file():
            out["visual_npz"] = p
            break

    mcap_candidates = [
        Path(os.environ["AUDIT_MCAP_DIR"]) if "AUDIT_MCAP_DIR" in os.environ else Path("/nonexistent"),
        home / "metamorphysics-mmp/data/anvil",
        Path("/home/devrajput/metamorphysics-mmp/data/anvil"),
    ]
    for p in mcap_candidates:
        if p.is_dir():
            out["mcap_dir"] = p
            break

    return out


# ---------------------------------------------------------------------------
# Independent Rigid-Body Math & URDF Forward Kinematics
# ---------------------------------------------------------------------------
def rot_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Intrinsic ZYX / extrinsic XYZ Euler rotation matrix matching URDF rpy."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def rodrigues(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Exact 3x3 rotation matrix around unit axis by angle_rad."""
    ax = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(ax))
    if norm < 1e-12 or abs(angle_rad) < 1e-15:
        return np.eye(3, dtype=np.float64)
    x, y, z = ax / norm
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    C = 1.0 - c
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ],
        dtype=np.float64,
    )


def make_transform(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def invert_se3(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    t = T[:3, 3]
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = R.T
    inv[:3, 3] = -R.T @ t
    return inv


def rotation_error_rad(R_a: np.ndarray, R_b: np.ndarray) -> float:
    """Geodesic angle (radians) between two SO(3) rotation matrices."""
    trace = float(np.trace(R_a.T @ R_b))
    cos_theta = max(-1.0, min(1.0, 0.5 * (trace - 1.0)))
    return math.acos(cos_theta)


@dataclass(frozen=True)
class _UrdfJoint:
    name: str
    kind: str
    parent: str
    child: str
    origin: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float
    mimic: str | None


class IndependentOpenArmFK:
    """Pure-NumPy URDF forward kinematics independent of openarm_mmp."""

    def __init__(self, urdf_path: Path):
        self.urdf_path = Path(urdf_path)
        root = ET.parse(self.urdf_path).getroot()
        link_names = {el.get("name") for el in root.findall("link")}
        raw_joints: list[_UrdfJoint] = []
        for el in root.findall("joint"):
            origin_el = el.find("origin")
            if origin_el is not None:
                xyz = np.fromstring(origin_el.get("xyz", "0 0 0"), sep=" ", dtype=np.float64)
                rpy = np.fromstring(origin_el.get("rpy", "0 0 0"), sep=" ", dtype=np.float64)
                origin = make_transform(rot_rpy(*rpy), xyz)
            else:
                origin = np.eye(4, dtype=np.float64)
            axis_el = el.find("axis")
            axis = (
                np.fromstring(axis_el.get("xyz"), sep=" ", dtype=np.float64)
                if axis_el is not None
                else np.array([1.0, 0.0, 0.0], dtype=np.float64)
            )
            axis_n = float(np.linalg.norm(axis))
            if axis_n > 1e-12:
                axis = axis / axis_n
            lim_el = el.find("limit")
            mim_el = el.find("mimic")
            raw_joints.append(
                _UrdfJoint(
                    name=str(el.get("name")),
                    kind=str(el.get("type")),
                    parent=str(el.find("parent").get("link")),
                    child=str(el.find("child").get("link")),
                    origin=origin,
                    axis=axis,
                    lower=float(lim_el.get("lower", 0.0)) if lim_el is not None else 0.0,
                    upper=float(lim_el.get("upper", 0.0)) if lim_el is not None else 0.0,
                    mimic=mim_el.get("joint") if mim_el is not None else None,
                )
            )
        children = {j.child for j in raw_joints}
        roots = [n for n in link_names if n not in children]
        if len(roots) != 1:
            raise ValueError(f"Expected 1 URDF root link, found {roots}")
        self.root = str(roots[0])
        ordered: list[_UrdfJoint] = []
        known = {self.root}
        pending = list(raw_joints)
        while pending:
            progressed = False
            for j in pending[:]:
                if j.parent in known:
                    ordered.append(j)
                    known.add(j.child)
                    pending.remove(j)
                    progressed = True
            if not progressed:
                raise ValueError(f"Disconnected URDF joints: {[j.name for j in pending]}")
        self.joints = tuple(ordered)
        self._dof_index = {name: i for i, name in enumerate(CANONICAL_DOFS)}
        self.joint_limits = {j.name: (j.lower, j.upper) for j in self.joints}

    def fk(self, q16: np.ndarray | None = None) -> dict[str, np.ndarray]:
        q = np.zeros(16, dtype=np.float64) if q16 is None else np.asarray(q16, dtype=np.float64)
        if q.shape != (16,):
            raise ValueError(f"Expected q16 shape (16,), got {q.shape}")
        poses: dict[str, np.ndarray] = {self.root: np.eye(4, dtype=np.float64)}
        for j in self.joints:
            T = j.origin.copy()
            key = j.mimic if j.mimic is not None else j.name
            idx = self._dof_index.get(key)
            if idx is not None:
                val = float(q[idx])
                if j.kind == "prismatic":
                    T[:3, 3] = T[:3, 3] + T[:3, :3] @ (val * j.axis)
                elif j.kind in ("revolute", "continuous"):
                    T[:3, :3] = T[:3, :3] @ rodrigues(j.axis, val)
            poses[j.child] = poses[j.parent] @ T
        return poses


def build_bottle_cap_poses(
    base_xyz: np.ndarray,
    *,
    delta_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    tilt_deg: float = 0.0,
    tilt_axis: tuple[float, float, float] = (1.0, 0.0, 0.0),
    cap_extra_z_m: float = 0.0,
    cap_spin_rad: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build rigid world transforms (T_world_bottle, T_world_cap) with known world deltas.

    Tilt rotates the entire bottle+cap assembly rigidly about the shifted bottle base
    ``p_base = base_xyz + delta_xyz`` so the cap stays physically seated on the neck
    unless ``cap_extra_z_m`` explicitly lifts it.
    """
    p_base = np.asarray(base_xyz, dtype=np.float64) + np.asarray(delta_xyz, dtype=np.float64)
    R_tilt = rodrigues(np.asarray(tilt_axis, dtype=np.float64), math.radians(tilt_deg))
    R_cap = R_tilt @ rodrigues(np.array([0.0, 0.0, 1.0]), cap_spin_rad)

    p_bottle = p_base + R_tilt @ np.array([0.0, 0.0, BODY_CENTER_M], dtype=np.float64)
    p_cap = p_base + R_tilt @ np.array([0.0, 0.0, CAP_CENTER_M + cap_extra_z_m], dtype=np.float64)
    return make_transform(R_tilt, p_bottle), make_transform(R_cap, p_cap)


# ---------------------------------------------------------------------------
# Independent Camera Calibration Loader & Plumb-Bob / Equidistant Optics
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class IndependentCameraCalib:
    name: str
    parent_link: str
    T_parent_cam: np.ndarray      # (4, 4) optical frame: +x right, +y down, +z forward
    K: np.ndarray                 # (3, 3) at native (width, height)
    D: np.ndarray                 # (5,) for plumb_bob, (4,) for equidistant
    distortion_model: str         # "plumb_bob" | "equidistant"
    width: int
    height: int

    def scaled_K(self, width: int, height: int) -> np.ndarray:
        sx = width / float(self.width)
        sy = height / float(self.height)
        K_out = self.K.copy()
        K_out[0, 0] *= sx
        K_out[1, 1] *= sy
        K_out[0, 2] = (K_out[0, 2] + 0.5) * sx - 0.5
        K_out[1, 2] = (K_out[1, 2] + 0.5) * sy - 0.5
        return K_out


def load_independent_calibrations(calibrations_dir: Path) -> dict[str, IndependentCameraCalib]:
    """Load Dec 9 canonical intrinsics & extrinsics JSONs independently."""
    calibs: dict[str, IndependentCameraCalib] = {}
    for name in POLICY_CAMERAS:
        intr = json.loads((calibrations_dir / "intrinsics" / f"{name}.json").read_text("utf-8"))
        extr = json.loads((calibrations_dir / "extrinsics" / f"{name}.json").read_text("utf-8"))
        w, h = intr.get("image_size", [intr["width"], intr["height"]])
        calibs[name] = IndependentCameraCalib(
            name=name,
            parent_link=str(extr["parent_link"]),
            T_parent_cam=np.asarray(extr["T_parent_cam"], dtype=np.float64),
            K=np.asarray(intr["K"], dtype=np.float64),
            D=np.asarray(intr["D"], dtype=np.float64),
            distortion_model=str(intr["distortion_model"]),
            width=int(w),
            height=int(h),
        )
    return calibs


def _plumb_bob_distort(x: np.ndarray, y: np.ndarray, D: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    k1, k2, p1, p2, k3 = (list(D) + [0.0] * 5)[:5]
    r2 = x * x + y * y
    r4 = r2 * r2
    r6 = r4 * r2
    rad = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
    xd = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    return xd, yd


def _fisheye_monotone_limit(D: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    theta = np.linspace(0.0, math.pi, 16001)
    k1, k2, k3, k4 = (list(D) + [0.0] * 4)[:4]
    t2 = theta * theta
    theta_d = theta * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
    rev = np.flatnonzero(np.diff(theta_d) <= 0.0)
    end = int(rev[0]) + 1 if len(rev) else len(theta_d)
    return theta[:end], theta_d[:end]


def project_world_points(
    calib: IndependentCameraCalib,
    T_world_cam: np.ndarray,
    points_world: np.ndarray,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Analytically project 3D world points (N, 3) -> (uv (N,2), visible (N,), pts_cam (N,3))."""
    pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
    R = T_world_cam[:3, :3]
    t = T_world_cam[:3, 3]
    pts_cam = (pts - t) @ R  # R^T (p - t)
    K = calib.scaled_K(width, height)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    uv = np.full((len(pts), 2), np.nan, dtype=np.float64)
    front = pts_cam[:, 2] > 1e-6

    if calib.distortion_model == "plumb_bob":
        ok = front.copy()
        if np.any(front):
            x = pts_cam[front, 0] / pts_cam[front, 2]
            y = pts_cam[front, 1] / pts_cam[front, 2]
            xd, yd = _plumb_bob_distort(x, y, calib.D)
            uv[front, 0] = fx * xd + cx
            uv[front, 1] = fy * yd + cy
            k1, k2, _p1, _p2, k3 = (list(calib.D) + [0.0] * 5)[:5]
            r2 = x * x + y * y
            deriv = 1.0 + 3.0 * k1 * r2 + 5.0 * k2 * r2**2 + 7.0 * k3 * r2**3
            ok_front = deriv > 0.0
            ok[front] = ok_front
    elif calib.distortion_model == "equidistant":
        theta_tab, _ = _fisheye_monotone_limit(calib.D)
        theta_max = float(theta_tab[-1])
        r = np.hypot(pts_cam[:, 0], pts_cam[:, 1])
        theta = np.arctan2(r, pts_cam[:, 2])
        ok = (theta <= theta_max) & (np.linalg.norm(pts_cam, axis=1) > 1e-6)
        if np.any(ok):
            th = theta[ok]
            k1, k2, k3, k4 = (list(calib.D) + [0.0] * 4)[:4]
            t2 = th * th
            theta_d = th * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
            rr = r[ok]
            scale = np.where(rr > 1e-12, theta_d / np.maximum(rr, 1e-12), 1.0)
            xd = pts_cam[ok, 0] * scale
            yd = pts_cam[ok, 1] * scale
            uv[ok, 0] = fx * xd + cx
            uv[ok, 1] = fy * yd + cy
    else:
        raise ValueError(f"Unsupported distortion model: {calib.distortion_model!r}")

    inside = (
        (uv[:, 0] >= -0.5)
        & (uv[:, 0] <= width - 0.5)
        & (uv[:, 1] >= -0.5)
        & (uv[:, 1] <= height - 0.5)
    )
    visible = ok & np.nan_to_num(inside, nan=0.0).astype(bool)
    return uv, visible, pts_cam


def pixels_to_unit_rays(
    calib: IndependentCameraCalib, width: int, height: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact per-pixel unit rays (H, W, 3) and validity mask (H, W) in optical frame."""
    K = calib.scaled_K(width, height)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    xd_target = (uu - cx) / fx
    yd_target = (vv - cy) / fy

    if calib.distortion_model == "plumb_bob":
        k1, k2, p1, p2, k3 = (list(calib.D) + [0.0] * 5)[:5]
        x = xd_target.copy()
        y = yd_target.copy()
        # Exact Newton-Raphson inversion of Brown-Conrady distortion
        for _ in range(25):
            r2 = x * x + y * y
            r4 = r2 * r2
            r6 = r4 * r2
            rad = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
            drad_dr2 = k1 + 2.0 * k2 * r2 + 3.0 * k3 * r4
            fx_val = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x) - xd_target
            fy_val = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y - yd_target
            j11 = rad + 2.0 * x * x * drad_dr2 + 2.0 * p1 * y + 6.0 * p2 * x
            j12 = 2.0 * x * y * drad_dr2 + 2.0 * p1 * x + 2.0 * p2 * y
            j21 = j12
            j22 = rad + 2.0 * y * y * drad_dr2 + 6.0 * p1 * y + 2.0 * p2 * x
            det = j11 * j22 - j12 * j21
            safe_det = np.where(np.abs(det) > 1e-12, det, 1.0)
            dx = (j22 * fx_val - j12 * fy_val) / safe_det
            dy = (-j21 * fx_val + j11 * fy_val) / safe_det
            x -= dx
            y -= dy
            if float(np.max(np.abs(dx) + np.abs(dy))) < 1e-13:
                break
        xd_chk, yd_chk = _plumb_bob_distort(x, y, calib.D)
        err_px = np.hypot((xd_chk - xd_target) * fx, (yd_chk - yd_target) * fy)
        valid = err_px < 0.25
        rays = np.stack([x, y, np.ones_like(x)], axis=-1)
        rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
        return rays, valid

    if calib.distortion_model == "equidistant":
        theta_tab, theta_d_tab = _fisheye_monotone_limit(calib.D)
        radius = np.hypot(xd_target, yd_target)
        valid = radius <= float(theta_d_tab[-1])
        theta = np.interp(np.minimum(radius, float(theta_d_tab[-1])), theta_d_tab, theta_tab)
        # 5-step Newton polish on 1D theta_d(theta) = radius for machine precision
        k1, k2, k3, k4 = (list(calib.D) + [0.0] * 4)[:4]
        for _ in range(5):
            t2 = theta * theta
            f = theta * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)))) - np.minimum(
                radius, float(theta_d_tab[-1])
            )
            df = 1.0 + t2 * (3.0 * k1 + t2 * (5.0 * k2 + t2 * (7.0 * k3 + t2 * 9.0 * k4)))
            theta = np.clip(theta - f / np.maximum(df, 1e-9), 0.0, float(theta_tab[-1]))
        scale = np.where(radius > 1e-12, np.sin(theta) / np.maximum(radius, 1e-12), 1.0)
        rays = np.stack([xd_target * scale, yd_target * scale, np.cos(theta)], axis=-1)
        rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
        return rays, valid

    raise ValueError(f"Unsupported distortion model: {calib.distortion_model!r}")


# ---------------------------------------------------------------------------
# Independent Analytical Ray-Surface Intersection Oracle for GL45 Bottle & Cap
# ---------------------------------------------------------------------------
def _ray_cylinder_hit(
    origin: np.ndarray,
    direction: np.ndarray,
    radius: float,
    z_min: float,
    z_max: float,
    cap_bottom: bool = True,
    cap_top: bool = True,
) -> np.ndarray:
    """Nearest positive ray parameter t >= 1e-4 hitting closed cylinder; inf if miss."""
    ox, oy, oz = origin[0], origin[1], origin[2]
    dx, dy, dz = direction[..., 0], direction[..., 1], direction[..., 2]
    t_best = np.full(dx.shape, np.inf, dtype=np.float64)

    # Lateral wall: (ox + t dx)^2 + (oy + t dy)^2 = R^2
    a = dx * dx + dy * dy
    b = 2.0 * (ox * dx + oy * dy)
    c = ox * ox + oy * oy - radius * radius
    disc = b * b - 4.0 * a * c
    hit_lat = (disc >= 0.0) & (a > 1e-12)
    sqrt_disc = np.sqrt(np.maximum(disc, 0.0))
    safe_2a = np.where(hit_lat, 2.0 * a, 1.0)
    for sign in (-1.0, 1.0):
        t = (-b + sign * sqrt_disc) / safe_2a
        z = oz + t * dz
        ok = hit_lat & (t > 1e-4) & (z >= z_min) & (z <= z_max)
        t_best = np.where(ok & (t < t_best), t, t_best)

    # Flat end-caps
    for enabled, z_plane in ((cap_bottom, z_min), (cap_top, z_max)):
        if not enabled:
            continue
        non_par = np.abs(dz) > 1e-12
        t = np.where(non_par, (z_plane - oz) / np.where(non_par, dz, 1.0), np.inf)
        x = ox + t * dx
        y = oy + t * dy
        ok = non_par & (t > 1e-4) & (x * x + y * y <= radius * radius)
        t_best = np.where(ok & (t < t_best), t, t_best)

    return t_best


def _ray_frustum_hit(
    origin: np.ndarray,
    direction: np.ndarray,
    r0: float,
    z0: float,
    r1: float,
    z1: float,
) -> np.ndarray:
    """Nearest positive ray hit against a linear-radius cone frustum between z0 and z1."""
    ox, oy, oz = origin[0], origin[1], origin[2]
    dx, dy, dz = direction[..., 0], direction[..., 1], direction[..., 2]
    slope = (r1 - r0) / (z1 - z0)
    r_at_o = r0 + slope * (oz - z0)
    dr_dt = slope * dz

    a = dx * dx + dy * dy - dr_dt * dr_dt
    b = 2.0 * (ox * dx + oy * dy - r_at_o * dr_dt)
    c = ox * ox + oy * oy - r_at_o * r_at_o
    disc = b * b - 4.0 * a * c
    hit = (disc >= 0.0) & (np.abs(a) > 1e-12)
    sqrt_disc = np.sqrt(np.maximum(disc, 0.0))
    safe_2a = np.where(hit, 2.0 * a, 1.0)
    t_best = np.full(dx.shape, np.inf, dtype=np.float64)
    for sign in (-1.0, 1.0):
        t = (-b + sign * sqrt_disc) / safe_2a
        z = oz + t * dz
        ok = hit & (t > 1e-4) & (z >= z0) & (z <= z1)
        t_best = np.where(ok & (t < t_best), t, t_best)
    return t_best


@dataclass(frozen=True)
class AnalyticalOracleRender:
    width: int
    height: int
    rays_cam: np.ndarray          # (H, W, 3)
    valid: np.ndarray             # (H, W) bool
    cap_mask: np.ndarray          # (H, W) bool
    bottle_mask: np.ndarray       # (H, W) bool
    range_m: np.ndarray           # (H, W) float64 Euclidean ray hit distance (0 on miss)
    depth_m: np.ndarray           # (H, W) float64 optical-axis Z distance (0 on miss)
    cap_centroid_uv: np.ndarray | None
    bottle_centroid_uv: np.ndarray | None
    cap_origin_uv: np.ndarray
    bottle_origin_uv: np.ndarray


def analytical_bottle_cap_oracle(
    calib: IndependentCameraCalib,
    T_world_cam: np.ndarray,
    T_world_bottle: np.ndarray,
    T_world_cap: np.ndarray,
    width: int,
    height: int,
    *,
    cap_radius_m: float = CAP_MEAN_FLUTED_RADIUS_M,
) -> AnalyticalOracleRender:
    """Exact ray-traced analytical mask, centroid, depth_m, and range_m for bottle + cap."""
    rays_cam, valid = pixels_to_unit_rays(calib, width, height)
    R_wc = T_world_cam[:3, :3]
    t_wc = T_world_cam[:3, 3]
    # World ray directions: (H, W, 3)
    rays_world = rays_cam @ R_wc.T

    # Transform camera origin & rays into cap local frame
    inv_cap = invert_se3(T_world_cap)
    orig_cap = inv_cap[:3, :3] @ t_wc + inv_cap[:3, 3]
    dir_cap = rays_world @ inv_cap[:3, :3].T
    t_cap = _ray_cylinder_hit(
        orig_cap, dir_cap, cap_radius_m, -CAP_HALF_HEIGHT_M, CAP_HALF_HEIGHT_M
    )

    # Transform camera origin & rays into bottle local frame (lower body + shoulder + neck)
    inv_bot = invert_se3(T_world_bottle)
    orig_bot = inv_bot[:3, :3] @ t_wc + inv_bot[:3, 3]
    dir_bot = rays_world @ inv_bot[:3, :3].T
    t_lower = _ray_cylinder_hit(
        orig_bot,
        dir_bot,
        BOTTLE_OUTER_RADIUS_M,
        BOTTLE_LOWER_Z_RANGE_M[0],
        BOTTLE_LOWER_Z_RANGE_M[1],
        cap_bottom=True,
        cap_top=False,
    )
    t_shoulder = _ray_frustum_hit(
        orig_bot,
        dir_bot,
        BOTTLE_OUTER_RADIUS_M,
        BOTTLE_SHOULDER_Z_RANGE_M[0],
        BOTTLE_NECK_RADIUS_M,
        BOTTLE_SHOULDER_Z_RANGE_M[1],
    )
    t_neck = _ray_cylinder_hit(
        orig_bot,
        dir_bot,
        BOTTLE_NECK_RADIUS_M,
        BOTTLE_NECK_Z_RANGE_M[0],
        BOTTLE_NECK_Z_RANGE_M[1],
        cap_bottom=False,
        cap_top=True,
    )
    t_bot = np.minimum(np.minimum(t_lower, t_shoulder), t_neck)

    # Z-buffer occlusion between cap and bottle
    t_cap = np.where(valid, t_cap, np.inf)
    t_bot = np.where(valid, t_bot, np.inf)
    cap_mask = np.isfinite(t_cap) & (t_cap <= t_bot)
    bottle_mask = np.isfinite(t_bot) & (t_bot < t_cap)

    t_hit = np.where(cap_mask, t_cap, np.where(bottle_mask, t_bot, 0.0))
    depth_m = t_hit * rays_cam[..., 2]

    def _centroid(mask: np.ndarray) -> np.ndarray | None:
        if not np.any(mask):
            return None
        ys, xs = np.nonzero(mask)
        return np.array([float(xs.mean()), float(ys.mean())], dtype=np.float64)

    orig_uv, _, _ = project_world_points(
        calib,
        T_world_cam,
        np.vstack([T_world_cap[:3, 3], T_world_bottle[:3, 3]]),
        width,
        height,
    )

    return AnalyticalOracleRender(
        width=width,
        height=height,
        rays_cam=rays_cam,
        valid=valid,
        cap_mask=cap_mask,
        bottle_mask=bottle_mask,
        range_m=t_hit,
        depth_m=depth_m,
        cap_centroid_uv=_centroid(cap_mask),
        bottle_centroid_uv=_centroid(bottle_mask),
        cap_origin_uv=orig_uv[0],
        bottle_origin_uv=orig_uv[1],
    )


def mask_centroid_uv(mask: np.ndarray) -> np.ndarray:
    """Compute (u, v) = (x_mean, y_mean) centroid of a 2D boolean mask."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        raise ValueError("Cannot compute centroid of empty mask")
    return np.array([float(xs.mean()), float(ys.mean())], dtype=np.float64)


def erode_mask(mask: np.ndarray, pixels: int = 1) -> np.ndarray:
    """Erode a boolean mask to drop boundary anti-aliasing / silhouette edge pixels."""
    if pixels <= 0 or not np.any(mask):
        return mask.astype(bool)
    eroded = binary_erosion(mask, iterations=pixels)
    return eroded if np.any(eroded) else mask.astype(bool)


# ---------------------------------------------------------------------------
# Independent Photometric & Visual Gap Metrics (Pure NumPy + SciPy)
# ---------------------------------------------------------------------------
def rgb_to_gray_f32(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb, dtype=np.float32)
    return 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]


def compute_ssim_map(a_rgb: np.ndarray, b_rgb: np.ndarray) -> np.ndarray:
    """Luma SSIM map matching visual_gap.md (11x11 Gaussian sigma=1.5, L=255)."""
    a = rgb_to_gray_f32(a_rgb).astype(np.float64)
    b = rgb_to_gray_f32(b_rgb).astype(np.float64)
    truncate = 5.0 / 1.5  # radius 5 -> 11x11 kernel

    def blur(x: np.ndarray) -> np.ndarray:
        return gaussian_filter(x, sigma=1.5, truncate=truncate, mode="reflect")

    mu_x, mu_y = blur(a), blur(b)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sig_x2 = blur(a * a) - mu_x2
    sig_y2 = blur(b * b) - mu_y2
    sig_xy = blur(a * b) - mu_xy
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    return ((2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)) / (
        (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2)
    )


def compute_visual_metrics(
    img_a: np.ndarray, img_b: np.ndarray, foreground: np.ndarray | None = None
) -> dict[str, float | None]:
    """Compute RGB MAE, Gray MAE, SSIM, 32-bin Histogram TV, and optional fg/bg splits."""
    a = np.asarray(img_a, dtype=np.float64)
    b = np.asarray(img_b, dtype=np.float64)
    mae_map = np.abs(a - b).mean(axis=-1)
    gray_a = rgb_to_gray_f32(img_a).astype(np.float64)
    gray_b = rgb_to_gray_f32(img_b).astype(np.float64)
    ssim = compute_ssim_map(img_a, img_b)

    def _hist32(im: np.ndarray) -> np.ndarray:
        bins = np.linspace(0.0, 256.0, 33)
        hists = [np.histogram(im[..., c], bins=bins)[0] for c in range(3)]
        return np.stack(hists).astype(np.float64) / float(im.shape[0] * im.shape[1])

    hist_tv = float(np.abs(_hist32(a) - _hist32(b)).sum() / 6.0)
    out: dict[str, float | None] = {
        "rgb_mae": float(mae_map.mean()),
        "gray_mae": float(np.abs(gray_a - gray_b).mean()),
        "ssim": float(ssim.mean()),
        "hist_tv": hist_tv,
    }
    if foreground is not None:
        fg = np.asarray(foreground, dtype=bool)
        bg = ~fg
        out["foreground_mae"] = float(mae_map[fg].mean()) if np.any(fg) else None
        out["foreground_ssim"] = float(ssim[fg].mean()) if np.any(fg) else None
        out["background_mae"] = float(mae_map[bg].mean()) if np.any(bg) else None
        out["background_ssim"] = float(ssim[bg].mean()) if np.any(bg) else None
    return out


def rgb_to_hsv_opencv(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB (H, W, 3) to OpenCV-scale HSV: H in [0,179], S,V in [0,255]."""
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    nz = delta > 1e-7
    mask_r = nz & (cmax == r)
    mask_g = nz & (cmax == g) & (~mask_r)
    mask_b = nz & (~mask_r) & (~mask_g)
    h[mask_r] = (60.0 * (((g[mask_r] - b[mask_r]) / delta[mask_r]) % 6.0))
    h[mask_g] = (60.0 * (((b[mask_g] - r[mask_g]) / delta[mask_g]) + 2.0))
    h[mask_b] = (60.0 * (((r[mask_b] - g[mask_b]) / delta[mask_b]) + 4.0))

    s = np.where(cmax > 1e-7, delta / np.maximum(cmax, 1e-7), 0.0)
    v = cmax
    hsv = np.stack([h / 2.0, s * 255.0, v * 255.0], axis=-1)
    return np.clip(np.rint(hsv), 0, 255).astype(np.uint8)


def blue_cap_hsv_mask(
    rgb: np.ndarray,
    lower: tuple[int, int, int] = (90, 60, 35),
    upper: tuple[int, int, int] = (135, 255, 255),
) -> np.ndarray:
    """Independent HSV blue polypropylene cap mask from RGB pixels."""
    hsv = rgb_to_hsv_opencv(rgb)
    return (
        (hsv[..., 0] >= lower[0]) & (hsv[..., 0] <= upper[0])
        & (hsv[..., 1] >= lower[1]) & (hsv[..., 1] <= upper[1])
        & (hsv[..., 2] >= lower[2]) & (hsv[..., 2] <= upper[2])
    )


# ---------------------------------------------------------------------------
# Non-Interference & Hardware Helpers
# ---------------------------------------------------------------------------
def is_software_gl_renderer(renderer_str: str, vendor_str: str = "") -> bool:
    combined = f"{renderer_str} {vendor_str}".lower()
    return any(tok in combined for tok in SOFTWARE_GL_TOKENS)


def tcp_port_is_open(host: str, port: int, timeout_s: float = 0.5) -> bool:
    """Read-only non-destructive TCP connect check (immediately closes socket)."""
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False
