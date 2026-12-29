"""Dec 9 optics, GL45 ray intersection, silhouette/depth alignment and view selection.

T_a_b maps points in b into a. Optical axes are right, down, forward.
Depth is optical Z in metres. Pixels outside the forward hemisphere are NaN.
"""

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .sysid import CALIB, CONFIG

GEOMETRY = json.loads((CONFIG / "workcell_config.json").read_text())["geometry"]
CAP_Z = GEOMETRY["closed_height_m"] - GEOMETRY["cap_height_m"]
BODY = (GEOMETRY["glass_radius_m"], 0.0, CAP_Z)
CAP = (GEOMETRY["cap_radius_m"], CAP_Z, GEOMETRY["closed_height_m"])
BOTTLE = (BODY, CAP)


def transform(T, points):
    return np.asarray(points) @ T[:3, :3].T + T[:3, 3]


@dataclass
class Camera:
    name: str
    K: np.ndarray
    D: np.ndarray
    distortion_model: str
    width: int
    height: int
    parent_link: str
    T_parent_cam: np.ndarray

    def world_pose(self, T_world_parent):
        return T_world_parent @ self.T_parent_cam

    def project(self, xyz):
        p = np.asarray(xyz, float)
        x, y, z = np.moveaxis(p, -1, 0)
        valid = z > 0
        a = x / np.where(valid, z, 1)
        b = y / np.where(valid, z, 1)
        rr = a * a + b * b
        if self.distortion_model == "plumb_bob":
            k1, k2, p1, p2, k3 = self.D
            d = 1 + rr * (k1 + rr * (k2 + k3 * rr))
            u = a * d + 2 * p1 * a * b + p2 * (rr + 2 * a * a)
            v = b * d + 2 * p2 * a * b + p1 * (rr + 2 * b * b)
        elif self.distortion_model == "equidistant":
            r = np.sqrt(rr)
            theta = np.arctan(r)
            d = self._theta_distort(theta) / np.where(r > 0, r, 1)
            u, v = a * d, b * d
        else:
            raise ValueError(self.distortion_model)
        px = np.stack(
            (self.K[0, 0] * u + self.K[0, 2], self.K[1, 1] * v + self.K[1, 2]), axis=-1
        )
        return np.where(valid[..., None], px, np.nan)

    def _theta_distort(self, t):
        a, b, c, d = self.D
        s = t * t
        return t * (1 + s * (a + s * (b + s * (c + s * d))))

    def unproject(self, pixels, depth=1.0):
        uv = np.asarray(pixels, float)
        if self.distortion_model == "plumb_bob":
            undistort = getattr(cv2, "undistortPointsIter", cv2.undistortPoints)
            xy = undistort(
                uv.reshape(-1, 1, 2),
                self.K,
                self.D,
                R=None,
                P=None,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-13),
            ).reshape(uv.shape)
        elif self.distortion_model == "equidistant":
            xy = (uv - self.K[:2, 2]) / self.K[[0, 1], [0, 1]]
            r = np.linalg.norm(xy, axis=-1)
            t = r.copy()
            a, b, c, d = self.D
            for _ in range(10):
                s = t * t
                deriv = 1 + s * (3 * a + s * (5 * b + s * (7 * c + 9 * d * s)))
                t = t - (self._theta_distort(t) - r) / deriv
            valid = (r < self._theta_distort(np.pi / 2)) & (t >= 0) & (t < np.pi / 2)
            xy = (
                xy
                * np.where(valid, np.tan(t) / np.where(r > 0, r, 1), np.nan)[..., None]
            )
        else:
            raise ValueError(self.distortion_model)
        rays = np.concatenate((xy, np.ones_like(xy[..., :1])), axis=-1)
        return (
            np.where(np.isfinite(xy).all(axis=-1, keepdims=True), rays, np.nan)
            * np.asarray(depth)[..., None]
        )

    @cached_property
    def rays(self):
        y, x = np.indices((self.height, self.width))
        return self.unproject(np.stack((x, y), axis=-1))

    def render(self, T_cam_object, parts=BOTTLE, stride=1):
        """Analytic finite-cylinder intersections. Batch or single 4x4, 0 background."""
        poses = np.asarray(T_cam_object, float)
        grid = self.rays[::stride, ::stride]
        rays = grid.reshape(-1, 3)
        batch = poses.reshape(-1, 4, 4)
        out = np.empty((len(batch), len(rays)))
        for i in range(0, len(batch), 8):
            group = batch[i : i + 8]
            R = group[:, :3, :3]
            origin = -np.einsum("bi,bij->bj", group[:, :3, 3], R)
            for k in range(0, len(rays), 32768):
                dirs = rays[k : k + 32768] @ R
                z = np.full(dirs.shape[:2], np.inf)
                for part in parts:
                    z = np.minimum(z, _intersect(origin, dirs, *part))
                out[i : i + len(group), k : k + dirs.shape[1]] = np.where(
                    np.isfinite(z), z, 0.0
                )
        depth = out.reshape((*poses.shape[:-2], *grid.shape[:2]))
        return depth, depth > 0


def load_cameras(root=CALIB):
    cameras = {}
    for p in sorted((Path(root) / "intrinsics").glob("*_cam.json")):
        info = json.loads(p.read_text())
        ext = json.loads((Path(root) / "extrinsics" / p.name).read_text())
        cameras[p.stem] = Camera(
            p.stem,
            np.array(info["K"]),
            np.array(info["D"]).ravel(),
            info["distortion_model"],
            info["width"],
            info["height"],
            ext["parent_link"],
            np.asarray(ext["T_parent_cam"]),
        )
    return cameras


def _intersect(origin, dirs, radius, bottom, top):
    x, y, z = origin.T[:, :, None]
    u, v, w = np.moveaxis(dirs, -1, 0)
    a = u * u + v * v
    b = x * u + y * v
    disc = b * b - a * (x * x + y * y - radius**2)
    root = np.sqrt(np.maximum(0, disc))
    depth = np.full_like(a, np.inf)
    with np.errstate(invalid="ignore", divide="ignore"):
        for d in ((-b - root) / a, (-b + root) / a):
            h = z + w * d
            ok = (disc >= 0) & (d > 0) & (h >= bottom) & (h <= top)
            depth = np.where(ok & (d < depth), d, depth)
        for h in (bottom, top):
            d = (h - z) / w
            ok = (d > 0) & ((x + d * u) ** 2 + (y + d * v) ** 2 <= radius**2)
            depth = np.where(ok & (d < depth), d, depth)
    return depth


def rings(parts):
    t = np.arange(96) * (2 * np.pi / 96)
    return np.concatenate(
        [
            np.stack((r * np.cos(t), r * np.sin(t), np.full_like(t, z)), axis=-1)
            for r, lo, hi in parts
            for z in (lo, hi)
        ]
    )


def support(uv):
    """Silhouette support distances in 64 image directions (subpixel and fixed size)."""
    t = np.arange(64) * (2 * np.pi / 64)
    return (uv @ np.stack((np.cos(t), np.sin(t)))).max(axis=0)


def increment(T, x):
    out = T.copy()
    out[:3, :3] = Rotation.from_rotvec(x[3:]).as_matrix() @ T[:3, :3]
    out[:3, 3] += x[:3]
    return out


def align_pose(camera, initial, mask, depth=None, parts=BOTTLE):
    """LM on SE(3) with a local rotation vector. Axial yaw is a gauge freedom."""
    uv = np.argwhere(mask)[:, ::-1]
    if not len(uv):
        raise ValueError("empty silhouette")
    # The convex hull of pixel centers systematically underestimates the size
    # of a rasterized silhouette. Match its area to the count of covered pixels.
    hull = cv2.convexHull(uv.astype(np.float32)).reshape(-1, 2)
    area = cv2.contourArea(hull)
    if area <= 0:
        raise ValueError("degenerate silhouette")
    center = uv.mean(axis=0)
    target = support(center + (hull - center) * np.sqrt(len(uv) / area))
    cloud = rings(parts)
    points = None
    if depth is not None:
        valid = mask & np.isfinite(depth) & (depth > 0)
        pixels = np.argwhere(valid)[:: max(1, int(valid.sum()) // 256)]
        if len(pixels):
            points = camera.unproject(pixels[:, ::-1], depth[tuple(pixels.T)])
            points = points[np.isfinite(points).all(axis=1)]
    initial = np.asarray(initial, float)

    def residual(x):
        T = increment(initial, x)
        model = camera.project(transform(T, cloud))
        err = support(np.nan_to_num(model)) - target
        if points is not None:
            obj = transform(np.linalg.inv(T), points)
            radius = np.linalg.norm(obj[:, :2], axis=1)
            distances = []
            for r, lo, hi in parts:
                radial = radius - r
                axial = np.maximum(obj[:, 2] - hi, lo - obj[:, 2])
                distances.append(
                    np.hypot(np.maximum(0, radial), np.maximum(0, axial))
                    + np.minimum(0, np.maximum(radial, axial))
                )
            err = np.r_[err, np.min(distances, axis=0) / 0.002]
        return np.r_[err, x[3:] @ initial[:3, 2]]

    fit = least_squares(residual, np.zeros(6), method="lm", max_nfev=120)
    return increment(initial, fit.x), fit


def score_views(camera, poses, parts=BOTTLE, occluder_depth=None):
    """Score visibility and the 5 observable pose directions per candidate."""
    cloud = rings(parts)
    scores = []
    for T in np.asarray(poses, float).reshape(-1, 4, 4):
        p = transform(T, cloud)
        uv = camera.project(p)
        visible = ((uv >= 0) & (uv < [camera.width, camera.height])).all(axis=1)
        if occluder_depth is not None:
            x, y = uv[visible].astype(int).T
            z = occluder_depth[y, x]
            visible[visible] = (z <= 0) | (z >= p[visible, 2])
        fraction = float(visible.mean())
        condition = 0.0
        if visible.sum() >= 6:
            base = support(uv[visible])
            # Scale derivatives to 1 mm and 1 degree before taking singular values.
            delta = np.diag([0.001] * 3 + [np.pi / 180] * 3)
            jac = np.stack(
                [
                    (
                        support(
                            camera.project(transform(increment(T, h), cloud[visible]))
                        )
                        - base
                    )
                    for h in delta
                ],
                axis=1,
            )
            if np.isfinite(jac).all():
                sv = np.linalg.svd(jac, compute_uv=False)
                condition = float(sv[4] / max(sv[0], 1e-12))
        scores.append(
            {
                "visibility": fraction,
                "conditioning": condition,
                "score": fraction * condition,
            }
        )
    return scores
