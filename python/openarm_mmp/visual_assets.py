"""Dec 9 calibration, visual mesh frames, and URDF FK for pose-only sources."""

from __future__ import annotations

import json
import math
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
POLICY_CAMERAS = ("waist_cam", "chest_cam", "left_wrist_cam", "right_wrist_cam")
# visual.npz mesh origins (metres above seated base), independent of dynamic COMs.
BODY_CENTER_M = 0.034
CAP_CENTER_M = 0.0925
# Inspection posture from the recovered renderer, SPEC actuator order, jaws in m.
HOME = np.tile([0.0, 0.0, 0.0, math.pi / 2, 0.0, 0.0, 0.0, 0.05], 2)


@dataclass(frozen=True)
class CameraCalibration:
    name: str
    parent_link: str
    T_parent_cam: np.ndarray  # (4, 4) float64
    K: np.ndarray  # (3, 3) float64 at native resolution
    D: np.ndarray  # distortion coefficients
    distortion_model: str  # "plumb_bob" or "equidistant"
    width: int
    height: int

    def scaled_K(self, width: int, height: int) -> np.ndarray:
        """Scale intrinsic matrix K from native calibration resolution to (width, height)."""
        sx = width / float(self.width)
        sy = height / float(self.height)
        K_out = self.K.copy()
        K_out[0, 0] *= sx
        K_out[1, 1] *= sy
        K_out[0, 2] = (K_out[0, 2] + 0.5) * sx - 0.5
        K_out[1, 2] = (K_out[1, 2] + 0.5) * sy - 0.5
        return K_out


def load_camera_calibrations(calibrations_dir: Path) -> dict[str, CameraCalibration]:
    """Load canonical Dec 9 (106bbab) intrinsics and extrinsics for all four robot cameras."""
    cams: dict[str, CameraCalibration] = {}
    for name in POLICY_CAMERAS:
        intr_path = calibrations_dir / "intrinsics" / f"{name}.json"
        extr_path = calibrations_dir / "extrinsics" / f"{name}.json"
        intr = json.loads(intr_path.read_text(encoding="utf-8"))
        extr = json.loads(extr_path.read_text(encoding="utf-8"))
        w, h = intr.get("image_size", [intr["width"], intr["height"]])
        cams[name] = CameraCalibration(
            name=name,
            parent_link=str(extr["parent_link"]),
            T_parent_cam=np.asarray(extr["T_parent_cam"], dtype=np.float64),
            K=np.asarray(intr["K"], dtype=np.float64),
            D=np.asarray(intr["D"], dtype=np.float64),
            distortion_model=str(intr.get("distortion_model", "plumb_bob")),
            width=int(w),
            height=int(h),
        )
    return cams


def _fisheye_theta_table(D: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Monotone branch of the equidistant polynomial ``theta_d(theta)``."""
    theta = np.linspace(0.0, math.pi, 16001)
    theta_d = theta * np.polynomial.polynomial.polyval(theta**2, np.r_[1.0, np.asarray(D)[:4]])
    reversals = np.flatnonzero(np.diff(theta_d) <= 0)
    end = int(reversals[0]) + 1 if len(reversals) else len(theta_d)
    return theta[:end], theta_d[:end]


def pixels_to_rays(
    calibration: CameraCalibration, uv: np.ndarray, width: int, height: int
) -> tuple[np.ndarray, np.ndarray]:
    """Unit rays (N, 3) in the optical frame for pixel coordinates (N, 2) at ``width x height``."""
    K = calibration.scaled_K(width, height)
    pts = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    if calibration.distortion_model == "plumb_bob":
        # OpenCV 5 folded the iterative overload into undistortPoints.
        undistort = getattr(cv2, "undistortPointsIter", cv2.undistortPoints)
        xy = undistort(
            pts.reshape(-1, 1, 2),
            K,
            calibration.D,
            R=None,
            P=None,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 70, 1e-11),
        ).reshape(-1, 2)
        rays = np.column_stack([xy, np.ones(len(xy))])
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        # Validity: the iterative inverse must reproduce the pixel (rejects non-monotone corners).
        back, _ = cv2.projectPoints(
            (rays / rays[:, 2:3]).reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, calibration.D
        )
        valid = np.linalg.norm(back.reshape(-1, 2) - pts, axis=1) < 0.25
        return rays, valid
    if calibration.distortion_model != "equidistant":
        raise ValueError(f"unsupported distortion model {calibration.distortion_model!r}")
    normalized = (pts - K[:2, 2]) / np.array([K[0, 0], K[1, 1]])
    radius = np.linalg.norm(normalized, axis=1)
    theta, theta_d = _fisheye_theta_table(calibration.D)
    angle = np.interp(radius, theta_d, theta)
    scale = np.sin(angle) / np.maximum(radius, 1e-12)
    rays = np.column_stack([normalized * scale[:, None], np.cos(angle)])
    return rays, radius <= theta_d[-1]


def pixel_rays(
    calibration: CameraCalibration, width: int, height: int
) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel unit rays (H, W, 3) and the valid-pixel mask (H, W) of a calibrated camera."""
    grid = np.stack(np.meshgrid(np.arange(width), np.arange(height)), axis=-1).astype(np.float64)
    rays, valid = pixels_to_rays(calibration, grid.reshape(-1, 2), width, height)
    return rays.reshape(height, width, 3), valid.reshape(height, width)


@dataclass(frozen=True)
class AssetBundle:
    urdf_path: Path
    worktop_texture_path: Path
    visual_npz_path: Path
    bottle_nominal_base_m: np.ndarray
    cameras: dict[str, CameraCalibration]

    @property
    def table_top_z_m(self):
        return self.bottle_nominal_base_m[2]


def load_asset_bundle(root: Path | None = None) -> AssetBundle:
    root = Path(root or os.getenv("OPENARM_ASSETS", Path.home() / "metamorphysics-assets"))
    sim = root / "sim-workflows-testing"
    scene = sim / ".artifacts/photoreal-sim-env"
    metadata = json.loads((scene / "scene.json").read_text())
    return AssetBundle(
        sim / "assets/robot/openarm_v1.urdf",
        scene / "worktop.png",
        sim / ".artifacts/dec8-replay-dec9-calibration/visual.npz",
        np.asarray(metadata["bottle_live_base_m"]),
        load_camera_calibrations(root / "anvil-newstack/calibrations"),
    )


def seated_poses(base):
    """T_world_mesh for the upright bottle and seated cap at a world-space base."""
    bottle, cap = np.eye(4), np.eye(4)
    bottle[:3, 3] = np.asarray(base) + [0, 0, BODY_CENTER_M]
    cap[:3, 3] = np.asarray(base) + [0, 0, CAP_CENTER_M]
    return bottle, cap


class VisualFK:
    """Compute world-from-link matrices from SPEC q16 when only joints are provided."""

    def __init__(self, urdf_path):
        dofs = [
            name
            for side in ("left", "right")
            for name in (*(f"{side}_joint_{i}" for i in range(1, 8)), f"{side}_finger_joint1")
        ]
        self.joints = []
        tree = ET.parse(urdf_path)
        known = {"world"}
        joints = list(tree.iter("joint"))
        while joints:
            ready = [j for j in joints if j.find("parent").get("link") in known]
            if not ready:
                raise ValueError("Disconnected OpenArm v1 URDF")
            for joint in ready:
                parent = joint.find("parent").get("link")
                child = joint.find("child").get("link")
                origin = joint.find("origin")
                T = np.eye(4)
                if origin is not None:
                    T[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                    x, y, z = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
                    T[:3, :3] = (
                        cv2.Rodrigues(np.array([0.0, 0.0, z]))[0]
                        @ cv2.Rodrigues(np.array([0.0, y, 0.0]))[0]
                        @ cv2.Rodrigues(np.array([x, 0.0, 0.0]))[0]
                    )
                mode = joint.get("type")
                axis = col = None
                if mode != "fixed":
                    mimic = joint.find("mimic")
                    col = dofs.index(joint.get("name") if mimic is None else mimic.get("joint"))
                    axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
                    axis /= np.linalg.norm(axis)
                self.joints.append((parent, child, T, mode, axis, col))
                known.add(child)
                joints.remove(joint)

    def __call__(self, q=HOME):
        q = np.asarray(q, dtype=float)
        if q.shape != (16,) or not np.isfinite(q).all():
            raise ValueError("Expected 16 finite joint positions in SPEC order")
        poses = {"world": np.eye(4)}
        for parent, child, origin, mode, axis, col in self.joints:
            T = poses[parent] @ origin
            if mode == "prismatic":
                T[:3, 3] += T[:3, :3] @ (axis * q[col])
            elif mode == "revolute":
                T[:3, :3] = T[:3, :3] @ cv2.Rodrigues(axis * q[col])[0]
            poses[child] = T
        return poses
