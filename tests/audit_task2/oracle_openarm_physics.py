"""Independent, uncontaminated physics oracle for OpenArm v1 + DIN 168-1 GL45 bottle.

Built strictly from first principles (pure Python + NumPy, Featherstone's *Rigid Body
Dynamics Algorithms* 2008) directly from:
  - ``openarm_v1.urdf`` (kinematics, inertials, joint limits, dynamics, mimic tags)
  - ``bottle.json`` (DIN 168-1:1998-04 Table 1 geometry + tagged placeholder thread dynamics)
  - ``anvil2.json`` (calibrated per-joint gravity scales)

This module intentionally shares ZERO code with ``src/sim/``, ``generated/``, Bullet 4,
or Pinocchio so that it serves as an uncontaminated verification oracle for Round 1 & 2.
"""

from __future__ import annotations

import json
import math
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Canonical asset paths & joint orderings
# ---------------------------------------------------------------------------

DEFAULT_URDF_PATHS = (
    "/home/devrajput/metamorphysics-assets/sim-workflows-testing/assets/robot/openarm_v1.urdf",
)
DEFAULT_BOTTLE_JSON_PATHS = (
    "/home/devrajput/metamorphysics-assets/sim-workflows-testing/config/bottle.json",
)
DEFAULT_ANVIL2_JSON_PATHS = (
    "/home/devrajput/metamorphysics-assets/anvil-newstack/calibrations/gravity/anvil2.json",
)

# Canonical 18-DOF state ordering: Left 7+2 then Right 7+2
LEFT_MOVABLE_JOINTS: Tuple[str, ...] = (
    "left_joint_1",
    "left_joint_2",
    "left_joint_3",
    "left_joint_4",
    "left_joint_5",
    "left_joint_6",
    "left_joint_7",
    "left_finger_joint1",
    "left_finger_joint2",
)
RIGHT_MOVABLE_JOINTS: Tuple[str, ...] = (
    "right_joint_1",
    "right_joint_2",
    "right_joint_3",
    "right_joint_4",
    "right_joint_5",
    "right_joint_6",
    "right_joint_7",
    "right_finger_joint1",
    "right_finger_joint2",
)
MOVABLE_JOINT_ORDER_18: Tuple[str, ...] = LEFT_MOVABLE_JOINTS + RIGHT_MOVABLE_JOINTS

LEFT_ACTUATED_JOINTS: Tuple[str, ...] = LEFT_MOVABLE_JOINTS[:8]
RIGHT_ACTUATED_JOINTS: Tuple[str, ...] = RIGHT_MOVABLE_JOINTS[:8]
ACTUATED_JOINT_ORDER_16: Tuple[str, ...] = LEFT_ACTUATED_JOINTS + RIGHT_ACTUATED_JOINTS

MOVABLE_LINK_ORDER_18: Tuple[str, ...] = (
    "left_link1",
    "left_link2",
    "left_link3",
    "left_link4",
    "left_link5",
    "left_link6",
    "left_link7",
    "left_right_finger",
    "left_left_finger",
    "right_link1",
    "right_link2",
    "right_link3",
    "right_link4",
    "right_link5",
    "right_link6",
    "right_link7",
    "right_right_finger",
    "right_left_finger",
)

# Calibrated table top height from scene.json (dec9_calib)
DEFAULT_TABLE_Z_M: float = 0.2979482316023998

# Damiao hardware constants (SPEC.md / anvil2_sysid)
DAMIAO_KP_MAX: float = 500.0
DAMIAO_KD_MAX: float = 5.0
DAMIAO_LPF_TAU_S: float = 0.00488  # 4.88 +/- 0.28 ms

# Calibrated gravity scales fallback (exact values from anvil2.json)
ANVIL2_GRAVITY_SCALES_FALLBACK: Dict[str, Tuple[float, ...]] = {
    "left": (0.737, 1.0743, 0.7813, 0.7993, 0.8645, 0.7536, 0.6074),
    "right": (0.7462, 1.0753, 0.6925, 0.753, 0.8395, 0.7605, 0.5867),
}


def resolve_asset_path(
    explicit: Optional[str | Path],
    env_var: str,
    defaults: Sequence[str],
) -> Path:
    """Resolve an asset file path from explicit arg, env var, or canonical defaults."""
    candidates: List[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    env_val = os.environ.get(env_var)
    if env_val:
        candidates.append(Path(env_val))
    for d in defaults:
        candidates.append(Path(d))
    for path in candidates:
        if path.is_file():
            return path
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Could not locate asset (env {env_var}); searched: {searched}")


# ---------------------------------------------------------------------------
# SO(3) / SE(3) & Spatial Vector Algebra (Featherstone 2008)
# ---------------------------------------------------------------------------


def skew(v: np.ndarray) -> np.ndarray:
    """Return 3x3 skew-symmetric cross-product matrix [v]_x."""
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [
            [0.0, -z, y],
            [z, 0.0, -x],
            [-y, x, 0.0],
        ],
        dtype=np.float64,
    )


def rpy_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF fixed-axis X-Y-Z (intrinsic Z-Y-X) rotation matrix Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def axis_angle_to_rot(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues rotation formula for rotation by ``angle`` rad about unit ``axis``."""
    a = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(a))
    if norm < 1e-15 or abs(angle) < 1e-15:
        return np.eye(3, dtype=np.float64)
    u = a / norm
    K = skew(u)
    return np.eye(3, dtype=np.float64) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def rot_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to unit quaternion [qx, qy, qz, qw] (qw >= 0)."""
    R = np.asarray(R, dtype=np.float64)
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n > 0.0:
        q /= n
    if q[3] < 0.0:
        q = -q
    return q


def quat_xyzw_to_rot(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [qx, qy, qz, qw] to 3x3 rotation matrix."""
    q = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n < 1e-15:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = q / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rot_geodesic_error(R1: np.ndarray, R2: np.ndarray) -> float:
    """Geodesic rotation error in radians between two 3x3 rotation matrices."""
    dR = R1.T @ R2
    c = 0.5 * (float(np.trace(dR)) - 1.0)
    return float(math.acos(max(-1.0, min(1.0, c))))


def quat_geodesic_error(q1_xyzw: np.ndarray, q2_xyzw: np.ndarray) -> float:
    """Geodesic rotation error in radians between two [x,y,z,w] quaternions."""
    a = np.asarray(q1_xyzw, dtype=np.float64)
    b = np.asarray(q2_xyzw, dtype=np.float64)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-15 or nb < 1e-15:
        return float("nan")
    dot = abs(float(np.dot(a / na, b / nb)))
    return float(2.0 * math.acos(max(-1.0, min(1.0, dot))))


def make_se3(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Build 4x4 homogeneous transform matrix from (R, p)."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def spatial_transform_motion(R_AB: np.ndarray, p_AB: np.ndarray) -> np.ndarray:
    """Spatial motion transform ^A X_B mapping motion vector [w; v] from frame B to frame A.

    Given T_AB = (R_AB, p_AB) where p_AB is the origin of B expressed in A:
        ^A w   = R_AB ^B w
        ^A v_A = R_AB ^B v_B + p_AB x (R_AB ^B w)
    """
    X = np.zeros((6, 6), dtype=np.float64)
    X[:3, :3] = R_AB
    X[3:, :3] = skew(p_AB) @ R_AB
    X[3:, 3:] = R_AB
    return X


def spatial_transform_motion_inv(R_AB: np.ndarray, p_AB: np.ndarray) -> np.ndarray:
    """Inverse spatial motion transform ^B X_A = (^A X_B)^{-1}."""
    RT = R_AB.T
    X = np.zeros((6, 6), dtype=np.float64)
    X[:3, :3] = RT
    X[3:, :3] = -RT @ skew(p_AB)
    X[3:, 3:] = RT
    return X


def spatial_transform_force(R_AB: np.ndarray, p_AB: np.ndarray) -> np.ndarray:
    """Spatial force transform ^A X_B^* = (^B X_A)^T mapping wrench [n; f] from B to A."""
    return spatial_transform_motion_inv(R_AB, p_AB).T


def spatial_cross_motion(v: np.ndarray) -> np.ndarray:
    """Spatial motion cross-product operator v x."""
    w_x = skew(v[:3])
    v_x = skew(v[3:])
    M = np.zeros((6, 6), dtype=np.float64)
    M[:3, :3] = w_x
    M[3:, :3] = v_x
    M[3:, 3:] = w_x
    return M


def spatial_cross_force(v: np.ndarray) -> np.ndarray:
    """Spatial force cross-product operator v x* = -(v x)^T."""
    return -spatial_cross_motion(v).T


def spatial_inertia_matrix(mass: float, com: np.ndarray, inertia_com: np.ndarray) -> np.ndarray:
    """6x6 rigid-body spatial inertia matrix expressed at frame origin O.

    I_O = [[ I_C - m [c]_x [c]_x,   m [c]_x ],
           [ -m [c]_x,              m I_3   ]]
    """
    m = float(mass)
    c = np.asarray(com, dtype=np.float64)
    I_C = np.asarray(inertia_com, dtype=np.float64)
    cx = skew(c)
    I_sp = np.zeros((6, 6), dtype=np.float64)
    I_sp[:3, :3] = I_C - m * (cx @ cx)
    I_sp[:3, 3:] = m * cx
    I_sp[3:, :3] = -m * cx
    I_sp[3:, 3:] = m * np.eye(3, dtype=np.float64)
    return I_sp


# ---------------------------------------------------------------------------
# Independent URDF Parser
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LinkSpec:
    name: str
    index: int
    mass: float
    com: np.ndarray  # (3,) in link frame
    inertial_rpy: np.ndarray  # (3,)
    inertia_com: np.ndarray  # (3, 3) expressed in link frame about CoM

    def spatial_inertia(self) -> np.ndarray:
        return spatial_inertia_matrix(self.mass, self.com, self.inertia_com)


@dataclass(frozen=True)
class JointSpec:
    name: str
    index: int
    joint_type: str  # "fixed", "revolute", "prismatic", "continuous"
    parent: str
    child: str
    xyz: np.ndarray  # (3,)
    rpy: np.ndarray  # (3,)
    axis: np.ndarray  # (3,) unit vector
    lower: float
    upper: float
    effort: float
    velocity: float
    damping: float
    friction: float
    mimic_joint: Optional[str] = None
    mimic_multiplier: float = 1.0
    mimic_offset: float = 0.0

    @property
    def is_movable(self) -> bool:
        return self.joint_type in ("revolute", "prismatic", "continuous")

    def origin_transform(self) -> np.ndarray:
        return make_se3(rpy_to_rot(*self.rpy), self.xyz)

    def motion_transform(self, q: float) -> np.ndarray:
        if self.joint_type == "fixed":
            return np.eye(4, dtype=np.float64)
        if self.joint_type in ("revolute", "continuous"):
            return make_se3(axis_angle_to_rot(self.axis, q), np.zeros(3, dtype=np.float64))
        if self.joint_type == "prismatic":
            return make_se3(np.eye(3, dtype=np.float64), float(q) * self.axis)
        raise ValueError(f"Unsupported URDF joint type: {self.joint_type}")

    def transform(self, q: float = 0.0) -> np.ndarray:
        return self.origin_transform() @ self.motion_transform(q)

    def motion_subspace(self) -> np.ndarray:
        """6D spatial motion subspace S_i in child link frame."""
        S = np.zeros(6, dtype=np.float64)
        if self.joint_type in ("revolute", "continuous"):
            S[:3] = self.axis
        elif self.joint_type == "prismatic":
            S[3:] = self.axis
        else:
            raise ValueError(f"Fixed joint {self.name} has no motion subspace")
        return S


def _parse_vec3(text: Optional[str], default: Tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
    if not text:
        return np.array(default, dtype=np.float64)
    vals = [float(x) for x in text.strip().split()]
    if len(vals) != 3:
        raise ValueError(f"Expected 3 floats, got {text!r}")
    return np.array(vals, dtype=np.float64)


class URDFModel:
    """Pure Python/NumPy URDF kinematic & inertial model."""

    def __init__(self, urdf_path: str | Path):
        self.urdf_path = Path(urdf_path)
        tree = ET.parse(self.urdf_path)
        root = tree.getroot()
        if root.tag != "robot":
            raise ValueError(f"Expected <robot> root tag, got <{root.tag}>")
        self.robot_name: str = root.attrib.get("name", "")

        self.links: List[LinkSpec] = []
        self.link_by_name: Dict[str, LinkSpec] = {}
        for idx, elem in enumerate(root.findall("link")):
            lname = elem.attrib["name"]
            inert = elem.find("inertial")
            if inert is not None:
                mass = float(inert.find("mass").attrib["value"])
                orig = inert.find("origin")
                com = _parse_vec3(orig.attrib.get("xyz") if orig is not None else None)
                irpy = _parse_vec3(orig.attrib.get("rpy") if orig is not None else None)
                i_el = inert.find("inertia").attrib
                I_local = np.array(
                    [
                        [float(i_el["ixx"]), float(i_el["ixy"]), float(i_el["ixz"])],
                        [float(i_el["ixy"]), float(i_el["iyy"]), float(i_el["iyz"])],
                        [float(i_el["ixz"]), float(i_el["iyz"]), float(i_el["izz"])],
                    ],
                    dtype=np.float64,
                )
                R_inert = rpy_to_rot(*irpy)
                I_com = R_inert @ I_local @ R_inert.T
            else:
                mass = 0.0
                com = np.zeros(3, dtype=np.float64)
                irpy = np.zeros(3, dtype=np.float64)
                I_com = np.zeros((3, 3), dtype=np.float64)
            spec = LinkSpec(
                name=lname,
                index=idx,
                mass=mass,
                com=com,
                inertial_rpy=irpy,
                inertia_com=I_com,
            )
            self.links.append(spec)
            self.link_by_name[lname] = spec

        self.joints: List[JointSpec] = []
        self.joint_by_name: Dict[str, JointSpec] = {}
        self.parent_joint_of_link: Dict[str, JointSpec] = {}
        self.child_joints_of_link: Dict[str, List[JointSpec]] = {l.name: [] for l in self.links}

        for idx, elem in enumerate(root.findall("joint")):
            jname = elem.attrib["name"]
            jtype = elem.attrib["type"]
            parent = elem.find("parent").attrib["link"]
            child = elem.find("child").attrib["link"]
            orig = elem.find("origin")
            xyz = _parse_vec3(orig.attrib.get("xyz") if orig is not None else None)
            rpy = _parse_vec3(orig.attrib.get("rpy") if orig is not None else None)
            ax_el = elem.find("axis")
            axis = _parse_vec3(ax_el.attrib.get("xyz") if ax_el is not None else None, (1.0, 0.0, 0.0))
            anorm = float(np.linalg.norm(axis))
            if anorm > 1e-12:
                axis = axis / anorm

            lim = elem.find("limit")
            lower = float(lim.attrib.get("lower", "0.0")) if lim is not None else 0.0
            upper = float(lim.attrib.get("upper", "0.0")) if lim is not None else 0.0
            effort = float(lim.attrib.get("effort", "0.0")) if lim is not None else 0.0
            velocity = float(lim.attrib.get("velocity", "0.0")) if lim is not None else 0.0

            dyn = elem.find("dynamics")
            damping = float(dyn.attrib.get("damping", "0.0")) if dyn is not None else 0.0
            friction = float(dyn.attrib.get("friction", "0.0")) if dyn is not None else 0.0

            mim = elem.find("mimic")
            mimic_joint = mim.attrib.get("joint") if mim is not None else None
            mimic_mult = float(mim.attrib.get("multiplier", "1.0")) if mim is not None else 1.0
            mimic_off = float(mim.attrib.get("offset", "0.0")) if mim is not None else 0.0

            jspec = JointSpec(
                name=jname,
                index=idx,
                joint_type=jtype,
                parent=parent,
                child=child,
                xyz=xyz,
                rpy=rpy,
                axis=axis,
                lower=lower,
                upper=upper,
                effort=effort,
                velocity=velocity,
                damping=damping,
                friction=friction,
                mimic_joint=mimic_joint,
                mimic_multiplier=mimic_mult,
                mimic_offset=mimic_off,
            )
            self.joints.append(jspec)
            self.joint_by_name[jname] = jspec
            self.parent_joint_of_link[child] = jspec
            self.child_joints_of_link[parent].append(jspec)

        roots = [l.name for l in self.links if l.name not in self.parent_joint_of_link]
        if len(roots) != 1:
            raise ValueError(f"Expected 1 root link, found {roots}")
        self.root_link: str = roots[0]

        # Build topological order of links
        self.topo_links: List[str] = []
        queue = [self.root_link]
        while queue:
            cur = queue.pop(0)
            self.topo_links.append(cur)
            for j in self.child_joints_of_link[cur]:
                queue.append(j.child)

    def forward_kinematics(self, q_map: Mapping[str, float]) -> Dict[str, np.ndarray]:
        """Compute exact 4x4 SE(3) world transforms for all links in topological order."""
        transforms: Dict[str, np.ndarray] = {self.root_link: np.eye(4, dtype=np.float64)}
        for lname in self.topo_links[1:]:
            j = self.parent_joint_of_link[lname]
            q_val = 0.0
            if j.is_movable:
                if j.name in q_map:
                    q_val = float(q_map[j.name])
                elif j.mimic_joint is not None and j.mimic_joint in q_map:
                    q_val = j.mimic_multiplier * float(q_map[j.mimic_joint]) + j.mimic_offset
            transforms[lname] = transforms[j.parent] @ j.transform(q_val)
        return transforms


# ---------------------------------------------------------------------------
# Independent 9-DOF Branching Tree Dynamics (CRBA + RNEA + M^{-1} J^T)
# ---------------------------------------------------------------------------


@dataclass
class _MovableBodyNode:
    idx: int  # 0..8
    joint: JointSpec
    link: LinkSpec
    parent_idx: int  # -1 for root movable body of the arm
    T_parent_to_joint: np.ndarray  # fixed transform from parent movable link (or world) to joint frame
    lumped_spatial_inertia: np.ndarray  # 6x6 spatial inertia including all fixed child links
    fixed_descendants: Dict[str, np.ndarray]  # link_name -> fixed 4x4 transform from this body link


class ArmDynamicsOracle:
    """Independent CRBA/RNEA/Jacobian/Impulse dynamics engine for one 9-DOF OpenArm arm.

    Models the exact branching tree:
        link1 -> link2 -> link3 -> link4 -> link5 -> link6 -> (link7 + hand) -> {right_finger, left_finger}
    where ``hand`` (0.7 kg) and all fixed descendants (cameras, TCP) are rigidly lumped
    onto ``link7`` using exact spatial inertia congruence.
    """

    def __init__(self, urdf: URDFModel, side: str):
        if side not in ("left", "right"):
            raise ValueError(f"side must be 'left' or 'right', got {side!r}")
        self.urdf = urdf
        self.side = side
        self.joint_names: Tuple[str, ...] = LEFT_MOVABLE_JOINTS if side == "left" else RIGHT_MOVABLE_JOINTS
        self.n_dof: int = len(self.joint_names)
        assert self.n_dof == 9

        # Mimic projection matrix G (9x8): maps [j1..j7, f1] -> [j1..j7, f1, m*f1]
        f2_spec = urdf.joint_by_name[self.joint_names[8]]
        self.mimic_multiplier: float = f2_spec.mimic_multiplier
        self.mimic_offset: float = f2_spec.mimic_offset
        G = np.zeros((9, 8), dtype=np.float64)
        for i in range(8):
            G[i, i] = 1.0
        G[8, 7] = self.mimic_multiplier
        self.mimic_G: np.ndarray = G
        # Bilateral constraint row A dq = 0: dq_f2 - m * dq_f1 = 0
        A = np.zeros((1, 9), dtype=np.float64)
        A[0, 7] = -self.mimic_multiplier
        A[0, 8] = 1.0
        self.mimic_A: np.ndarray = A

        self.nodes: List[_MovableBodyNode] = []
        self.link_to_node_and_T: Dict[str, Tuple[int, np.ndarray]] = {}
        self._build_tree()

    def _build_tree(self) -> None:
        movable_set = set(self.joint_names)
        joint_to_idx = {name: i for i, name in enumerate(self.joint_names)}
        child_link_to_idx = {
            self.urdf.joint_by_name[name].child: i for i, name in enumerate(self.joint_names)
        }

        for idx, jname in enumerate(self.joint_names):
            j = self.urdf.joint_by_name[jname]
            link = self.urdf.link_by_name[j.child]

            # Walk upward through fixed joints until we hit either another movable link in this arm or world
            T_chain = j.origin_transform()
            cur_parent_link = j.parent
            parent_idx = -1
            while True:
                if cur_parent_link in child_link_to_idx:
                    parent_idx = child_link_to_idx[cur_parent_link]
                    break
                if cur_parent_link not in self.urdf.parent_joint_of_link:
                    # Reached world root
                    parent_idx = -1
                    break
                pj = self.urdf.parent_joint_of_link[cur_parent_link]
                if pj.is_movable:
                    raise RuntimeError(f"Unexpected movable ancestor {pj.name} outside {self.side} arm")
                T_chain = pj.origin_transform() @ T_chain
                cur_parent_link = pj.parent

            # BFS through fixed child joints of `link` to lump fixed masses (e.g., left_hand = 0.7 kg!)
            I_lumped = link.spatial_inertia().copy()
            fixed_desc: Dict[str, np.ndarray] = {link.name: np.eye(4, dtype=np.float64)}
            queue: List[Tuple[str, np.ndarray]] = [(link.name, np.eye(4, dtype=np.float64))]
            while queue:
                cname, T_body_c = queue.pop(0)
                for cj in self.urdf.child_joints_of_link[cname]:
                    if cj.is_movable:
                        assert cj.name in movable_set, f"Unexpected movable child {cj.name}"
                        continue
                    T_body_child = T_body_c @ cj.origin_transform()
                    child_link = self.urdf.link_by_name[cj.child]
                    fixed_desc[child_link.name] = T_body_child
                    if child_link.mass > 0.0:
                        R_bc = T_body_child[:3, :3]
                        p_bc = T_body_child[:3, 3]
                        X_c_b = spatial_transform_motion_inv(R_bc, p_bc)
                        X_b_c_star = X_c_b.T
                        I_lumped = I_lumped + X_b_c_star @ child_link.spatial_inertia() @ X_c_b
                    queue.append((child_link.name, T_body_child))

            node = _MovableBodyNode(
                idx=idx,
                joint=j,
                link=link,
                parent_idx=parent_idx,
                T_parent_to_joint=T_chain,
                lumped_spatial_inertia=I_lumped,
                fixed_descendants=fixed_desc,
            )
            self.nodes.append(node)
            for desc_name, T_rel in fixed_desc.items():
                self.link_to_node_and_T[desc_name] = (idx, T_rel)

        # Verify expected branching topology: [-1, 0, 1, 2, 3, 4, 5, 6, 6]
        expected_parents = [-1, 0, 1, 2, 3, 4, 5, 6, 6]
        actual_parents = [n.parent_idx for n in self.nodes]
        if actual_parents != expected_parents:
            raise RuntimeError(
                f"Unexpected {self.side} arm topology: {actual_parents} != {expected_parents}"
            )

    def _step_transforms(self, q9: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
        """Compute per-body local transforms T_{parent, i}, spatial motion X_{i, parent}, and world T_{W, i}."""
        q9 = np.asarray(q9, dtype=np.float64)
        T_local: List[np.ndarray] = []
        X_i_p: List[np.ndarray] = []  # ^i X_{lambda(i)} (or ^i X_W when root)
        T_world: List[np.ndarray] = []

        for node in self.nodes:
            T_p_i = node.T_parent_to_joint @ node.joint.motion_transform(float(q9[node.idx]))
            T_local.append(T_p_i)
            X_i_p.append(spatial_transform_motion_inv(T_p_i[:3, :3], T_p_i[:3, 3]))
            if node.parent_idx < 0:
                T_world.append(T_p_i)
            else:
                T_world.append(T_world[node.parent_idx] @ T_p_i)
        return T_local, X_i_p, T_world

    def crba_mass_matrix(self, q9: np.ndarray) -> np.ndarray:
        """Composite Rigid Body Algorithm (Featherstone Table 6.2) -> 9x9 symmetric PD mass matrix M(q)."""
        _, X_i_p, _ = self._step_transforms(q9)
        n = self.n_dof
        Ic = [node.lumped_spatial_inertia.copy() for node in self.nodes]

        # Backward composite inertia accumulation
        for i in range(n - 1, -1, -1):
            p = self.nodes[i].parent_idx
            if p >= 0:
                X = X_i_p[i]  # ^i X_p
                Ic[p] = Ic[p] + X.T @ Ic[i] @ X

        M = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            Si = self.nodes[i].joint.motion_subspace()
            F = Ic[i] @ Si
            M[i, i] = float(Si @ F)
            j = i
            while self.nodes[j].parent_idx >= 0:
                F = X_i_p[j].T @ F  # ^{lambda(j)} X_j^* F
                j = self.nodes[j].parent_idx
                Sj = self.nodes[j].joint.motion_subspace()
                val = float(F @ Sj)
                M[i, j] = val
                M[j, i] = val
        return M

    def rnea_inverse_dynamics(
        self,
        q9: np.ndarray,
        qd9: np.ndarray,
        qdd9: np.ndarray,
        gravity: np.ndarray = np.array([0.0, 0.0, -9.81]),
        f_ext_body: Optional[Mapping[int, np.ndarray]] = None,
    ) -> np.ndarray:
        """Recursive Newton-Euler Algorithm (Featherstone Table 5.1) -> generalized forces tau(9,)."""
        q9 = np.asarray(q9, dtype=np.float64)
        qd9 = np.asarray(qd9, dtype=np.float64)
        qdd9 = np.asarray(qdd9, dtype=np.float64)
        g_vec = np.asarray(gravity, dtype=np.float64)
        _, X_i_p, _ = self._step_transforms(q9)

        n = self.n_dof
        v: List[np.ndarray] = [np.zeros(6, dtype=np.float64) for _ in range(n)]
        a: List[np.ndarray] = [np.zeros(6, dtype=np.float64) for _ in range(n)]
        f: List[np.ndarray] = [np.zeros(6, dtype=np.float64) for _ in range(n)]

        # Base spatial acceleration = -g_world (standard RNEA gravity trick)
        a_base = np.zeros(6, dtype=np.float64)
        a_base[3:] = -g_vec

        # Forward pass
        for i, node in enumerate(self.nodes):
            Si = node.joint.motion_subspace()
            vJ = Si * qd9[i]
            p = node.parent_idx
            if p < 0:
                v[i] = vJ
                a[i] = X_i_p[i] @ a_base + Si * qdd9[i] + spatial_cross_motion(v[i]) @ vJ
            else:
                v[i] = X_i_p[i] @ v[p] + vJ
                a[i] = X_i_p[i] @ a[p] + Si * qdd9[i] + spatial_cross_motion(v[i]) @ vJ
            Ii = node.lumped_spatial_inertia
            fi = Ii @ a[i] + spatial_cross_force(v[i]) @ (Ii @ v[i])
            if f_ext_body is not None and i in f_ext_body:
                fi = fi - np.asarray(f_ext_body[i], dtype=np.float64)
            f[i] = fi

        # Backward pass
        tau = np.zeros(n, dtype=np.float64)
        for i in range(n - 1, -1, -1):
            Si = self.nodes[i].joint.motion_subspace()
            tau[i] = float(Si @ f[i])
            p = self.nodes[i].parent_idx
            if p >= 0:
                f[p] = f[p] + X_i_p[i].T @ f[i]
        return tau

    def gravity_torque(
        self,
        q9: np.ndarray,
        gravity: np.ndarray = np.array([0.0, 0.0, -9.81]),
        gravity_scales: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        """Pure gravitational generalized torque g(q), optionally scaled by anvil2.json."""
        g_tau = self.rnea_inverse_dynamics(
            q9,
            np.zeros(9, dtype=np.float64),
            np.zeros(9, dtype=np.float64),
            gravity=gravity,
        )
        if gravity_scales is not None:
            scales = np.ones(9, dtype=np.float64)
            s_arr = np.asarray(gravity_scales, dtype=np.float64)
            scales[: len(s_arr)] = s_arr
            g_tau = g_tau * scales
        return g_tau

    def coriolis_torque(self, q9: np.ndarray, qd9: np.ndarray) -> np.ndarray:
        """Pure Coriolis/centrifugal generalized torque c(q, qd)."""
        return self.rnea_inverse_dynamics(
            q9,
            qd9,
            np.zeros(9, dtype=np.float64),
            gravity=np.zeros(3, dtype=np.float64),
        )

    def coriolis_and_gravity(
        self,
        q9: np.ndarray,
        qd9: np.ndarray,
        gravity: np.ndarray = np.array([0.0, 0.0, -9.81]),
        gravity_scales: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        """Bias force C(q, qd) = c(q, qd) + S_grav * g(q)."""
        if gravity_scales is None:
            return self.rnea_inverse_dynamics(q9, qd9, np.zeros(9, dtype=np.float64), gravity=gravity)
        return self.coriolis_torque(q9, qd9) + self.gravity_torque(q9, gravity=gravity, gravity_scales=gravity_scales)

    def forward_dynamics(
        self,
        q9: np.ndarray,
        qd9: np.ndarray,
        tau9: np.ndarray,
        gravity: np.ndarray = np.array([0.0, 0.0, -9.81]),
        gravity_scales: Optional[Sequence[float]] = None,
        include_urdf_damping: bool = False,
        include_urdf_friction: bool = False,
        mimic_coupled: bool = False,
    ) -> np.ndarray:
        """Exact forward dynamics qdd = M(q)^{-1} (tau_eff - C(q, qd)).

        If ``mimic_coupled=True``, enforces exact bilateral mimic constraint
        qdd_f2 = m * qdd_f1 via reduced coordinates G (G^T M G)^{-1} G^T.
        """
        q9 = np.asarray(q9, dtype=np.float64)
        qd9 = np.asarray(qd9, dtype=np.float64)
        tau_eff = np.asarray(tau9, dtype=np.float64).copy()

        if include_urdf_damping:
            for i, node in enumerate(self.nodes):
                tau_eff[i] -= node.joint.damping * qd9[i]
        if include_urdf_friction:
            for i, node in enumerate(self.nodes):
                if abs(qd9[i]) > 1e-9:
                    tau_eff[i] -= node.joint.friction * math.copysign(1.0, qd9[i])

        M = self.crba_mass_matrix(q9)
        C = self.coriolis_and_gravity(q9, qd9, gravity=gravity, gravity_scales=gravity_scales)
        rhs = tau_eff - C

        if not mimic_coupled:
            return np.linalg.solve(M, rhs)

        G = self.mimic_G
        M8 = G.T @ M @ G
        qdd8 = np.linalg.solve(M8, G.T @ rhs)
        return G @ qdd8

    def link_jacobian(
        self,
        q9: np.ndarray,
        link_name: str,
        point_world: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Exact 6x9 world-frame geometric Jacobian [J_ang; J_lin] for ``link_name`` at ``point_world``."""
        if link_name not in self.link_to_node_and_T:
            raise KeyError(f"Link {link_name!r} does not belong to {self.side} arm")
        node_idx, T_body_link = self._link_node(link_name)
        _, _, T_world = self._step_transforms(q9)
        T_w_link = T_world[node_idx] @ T_body_link
        p_w = T_w_link[:3, 3] if point_world is None else np.asarray(point_world, dtype=np.float64)

        J_ang = np.zeros((3, self.n_dof), dtype=np.float64)
        J_lin = np.zeros((3, self.n_dof), dtype=np.float64)

        cur = node_idx
        while cur >= 0:
            node = self.nodes[cur]
            T_w_cur = T_world[cur]
            u_w = T_w_cur[:3, :3] @ node.joint.axis
            o_w = T_w_cur[:3, 3]
            if node.joint.joint_type in ("revolute", "continuous"):
                J_ang[:, cur] = u_w
                J_lin[:, cur] = np.cross(u_w, p_w - o_w)
            elif node.joint.joint_type == "prismatic":
                J_lin[:, cur] = u_w
            cur = node.parent_idx
        return J_ang, J_lin

    def _link_node(self, link_name: str) -> Tuple[int, np.ndarray]:
        return self.link_to_node_and_T[link_name]

    def contact_impulse_response(
        self,
        q9: np.ndarray,
        link_name: str,
        point_world: np.ndarray,
        impulse_world_3d: np.ndarray,
        mimic_coupled: bool = False,
    ) -> Dict[str, np.ndarray]:
        """Exact contact-impulse velocity delta dq = M_eff^{-1} J_lin^T lambda.

        Returns a dict containing:
          - ``delta_qd``: (9,) joint velocity jump
          - ``delta_v_point``: (3,) linear velocity jump at contact point
          - ``delassus``: (3, 3) effective inverse mass J_lin M_eff^{-1} J_lin^T
          - ``J_lin``: (3, 9) linear contact Jacobian
          - ``M``: (9, 9) CRBA mass matrix
        """
        lam = np.asarray(impulse_world_3d, dtype=np.float64)
        _, J_lin = self.link_jacobian(q9, link_name, point_world=point_world)
        M = self.crba_mass_matrix(q9)
        p_gen = J_lin.T @ lam

        if not mimic_coupled:
            Minv = np.linalg.inv(M)
            delta_qd = Minv @ p_gen
            delassus = J_lin @ Minv @ J_lin.T
        else:
            G = self.mimic_G
            M8_inv = np.linalg.inv(G.T @ M @ G)
            Minv_eff = G @ M8_inv @ G.T
            delta_qd = Minv_eff @ p_gen
            delassus = J_lin @ Minv_eff @ J_lin.T

        return {
            "delta_qd": delta_qd,
            "delta_v_point": J_lin @ delta_qd,
            "delassus": delassus,
            "J_lin": J_lin,
            "M": M,
        }

    def kinetic_energy(self, q9: np.ndarray, qd9: np.ndarray) -> float:
        """Direct kinetic energy T(q, qd) = 0.5 * sum_i v_i^T I_i v_i (independent of CRBA)."""
        q9 = np.asarray(q9, dtype=np.float64)
        qd9 = np.asarray(qd9, dtype=np.float64)
        _, X_i_p, _ = self._step_transforms(q9)
        v: List[np.ndarray] = [np.zeros(6, dtype=np.float64) for _ in range(self.n_dof)]
        T = 0.0
        for i, node in enumerate(self.nodes):
            vJ = node.joint.motion_subspace() * qd9[i]
            p = node.parent_idx
            v[i] = vJ if p < 0 else (X_i_p[i] @ v[p] + vJ)
            T += 0.5 * float(v[i] @ node.lumped_spatial_inertia @ v[i])
        return T

    def potential_energy(
        self,
        q9: np.ndarray,
        gravity: np.ndarray = np.array([0.0, 0.0, -9.81]),
    ) -> float:
        """Direct gravitational potential energy U(q) = -sum_links m_l g^T p_com_l(q)."""
        g_vec = np.asarray(gravity, dtype=np.float64)
        _, _, T_world = self._step_transforms(q9)
        U = 0.0
        for node in self.nodes:
            T_w_body = T_world[node.idx]
            for desc_name, T_rel in node.fixed_descendants.items():
                lspec = self.urdf.link_by_name[desc_name]
                if lspec.mass <= 0.0:
                    continue
                T_w_desc = T_w_body @ T_rel
                p_com_w = T_w_desc[:3, :3] @ lspec.com + T_w_desc[:3, 3]
                U -= lspec.mass * float(np.dot(g_vec, p_com_w))
        return U

    def euler_lagrange_residual(
        self,
        q9: np.ndarray,
        qd9: np.ndarray,
        qdd9: np.ndarray,
        gravity: np.ndarray = np.array([0.0, 0.0, -9.81]),
        eps: float = 1e-4,
    ) -> float:
        """Independent numerical Euler-Lagrange verification of CRBA + RNEA.

        Computes tau_EL = d/dt(dL/dqd) - dL/dq by central finite differences of L = T - U
        (using only FK-based kinetic/potential energy, completely independent of CRBA/RNEA).
        Default eps=1e-4 balances O(eps^2) truncation vs O(u/eps^2) nested-FD roundoff in float64.
        Returns max_i |tau_EL[i] - tau_RNEA[i]|.
        """
        q9 = np.asarray(q9, dtype=np.float64)
        qd9 = np.asarray(qd9, dtype=np.float64)
        qdd9 = np.asarray(qdd9, dtype=np.float64)

        def lagrangian(q: np.ndarray, qd: np.ndarray) -> float:
            return self.kinetic_energy(q, qd) - self.potential_energy(q, gravity=gravity)

        def dL_dqd(q: np.ndarray, qd: np.ndarray) -> np.ndarray:
            out = np.zeros(self.n_dof, dtype=np.float64)
            for k in range(self.n_dof):
                e = np.zeros(self.n_dof, dtype=np.float64)
                e[k] = eps
                out[k] = (lagrangian(q, qd + e) - lagrangian(q, qd - e)) / (2.0 * eps)
            return out

        # dL/dq via central difference
        dL_dq = np.zeros(self.n_dof, dtype=np.float64)
        for k in range(self.n_dof):
            e = np.zeros(self.n_dof, dtype=np.float64)
            e[k] = eps
            dL_dq[k] = (lagrangian(q9 + e, qd9) - lagrangian(q9 - e, qd9)) / (2.0 * eps)

        # d/dt(dL/dqd) along trajectory q(t) = q9 + t*qd9, qd(t) = qd9 + t*qdd9
        dt = eps
        p_plus = dL_dqd(q9 + dt * qd9, qd9 + dt * qdd9)
        p_minus = dL_dqd(q9 - dt * qd9, qd9 - dt * qdd9)
        dp_dt = (p_plus - p_minus) / (2.0 * dt)

        tau_el = dp_dt - dL_dq
        tau_rnea = self.rnea_inverse_dynamics(q9, qd9, qdd9, gravity=gravity)
        return float(np.max(np.abs(tau_el - tau_rnea)))


# ---------------------------------------------------------------------------
# Full Bimanual OpenArm v1 Oracle Wrapper
# ---------------------------------------------------------------------------


class OpenArmOracle:
    """Complete independent bimanual OpenArm v1 kinematic & dynamic oracle."""

    def __init__(
        self,
        urdf_path: Optional[str | Path] = None,
        anvil2_path: Optional[str | Path] = None,
    ):
        resolved_urdf = resolve_asset_path(urdf_path, "OPENARM_URDF_PATH", DEFAULT_URDF_PATHS)
        self.urdf = URDFModel(resolved_urdf)
        self.left = ArmDynamicsOracle(self.urdf, "left")
        self.right = ArmDynamicsOracle(self.urdf, "right")

        try:
            resolved_anvil2 = resolve_asset_path(
                anvil2_path, "ANVIL2_JSON_PATH", DEFAULT_ANVIL2_JSON_PATHS
            )
            with open(resolved_anvil2, "r", encoding="utf-8") as f:
                grav = json.load(f)
            self.gravity_scales: Dict[str, np.ndarray] = {
                "left": np.array(grav["left"], dtype=np.float64),
                "right": np.array(grav["right"], dtype=np.float64),
            }
            self.gravity_scales_provenance = f"anvil2_sysid:{resolved_anvil2}"
        except FileNotFoundError:
            self.gravity_scales = {
                "left": np.array(ANVIL2_GRAVITY_SCALES_FALLBACK["left"], dtype=np.float64),
                "right": np.array(ANVIL2_GRAVITY_SCALES_FALLBACK["right"], dtype=np.float64),
            }
            self.gravity_scales_provenance = "anvil2_sysid:embedded_fallback"

    def joint_limits_18(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return (lower, upper) arrays of shape (18,) in canonical 18-DOF order."""
        lo = np.array([self.urdf.joint_by_name[n].lower for n in MOVABLE_JOINT_ORDER_18], dtype=np.float64)
        hi = np.array([self.urdf.joint_by_name[n].upper for n in MOVABLE_JOINT_ORDER_18], dtype=np.float64)
        return lo, hi

    def effort_limits_16(self) -> np.ndarray:
        """Return (16,) effort limits in canonical 16-DOF actuator order."""
        return np.array([self.urdf.joint_by_name[n].effort for n in ACTUATED_JOINT_ORDER_16], dtype=np.float64)

    def expand_q16_to_q18(self, q16: np.ndarray) -> np.ndarray:
        """Expand 16 actuated joints (L7+1, R7+1) to 18 movable joints (L7+2, R7+2) via URDF mimic."""
        q16 = np.asarray(q16, dtype=np.float64)
        q18 = np.zeros(18, dtype=np.float64)
        q18[0:8] = q16[0:8]
        q18[8] = self.left.mimic_multiplier * q16[7] + self.left.mimic_offset
        q18[9:17] = q16[8:16]
        q18[17] = self.right.mimic_multiplier * q16[15] + self.right.mimic_offset
        return q18

    def sample_random_q18(
        self,
        rng: np.random.Generator,
        n: int = 1,
        enforce_mimic: bool = True,
        margin_frac: float = 0.05,
    ) -> np.ndarray:
        """Sample valid joint configurations within URDF joint limits."""
        lo, hi = self.joint_limits_18()
        span = hi - lo
        q = rng.uniform(lo + margin_frac * span, hi - margin_frac * span, size=(n, 18))
        if enforce_mimic:
            q[:, 8] = self.left.mimic_multiplier * q[:, 7] + self.left.mimic_offset
            q[:, 17] = self.right.mimic_multiplier * q[:, 16] + self.right.mimic_offset
        return q

    def forward_kinematics_all30(self, q18: np.ndarray) -> Dict[str, np.ndarray]:
        """Compute exact 4x4 SE(3) transforms for all 30 URDF links."""
        q18 = np.asarray(q18, dtype=np.float64)
        if q18.shape == (16,):
            q18 = self.expand_q16_to_q18(q18)
        q_map = {name: float(q18[i]) for i, name in enumerate(MOVABLE_JOINT_ORDER_18)}
        return self.urdf.forward_kinematics(q_map)

    def forward_kinematics_poses_18(self, q18: np.ndarray) -> np.ndarray:
        """Compute (18, 7) poses [x, y, z, qx, qy, qz, qw] for the 18 movable child links."""
        tf_all = self.forward_kinematics_all30(q18)
        out = np.zeros((18, 7), dtype=np.float64)
        for i, lname in enumerate(MOVABLE_LINK_ORDER_18):
            T = tf_all[lname]
            out[i, :3] = T[:3, 3]
            out[i, 3:] = rot_to_quat_xyzw(T[:3, :3])
        return out

    def forward_kinematics_poses_all30(self, q18: np.ndarray) -> Dict[str, np.ndarray]:
        """Compute dict of link_name -> (7,) [x, y, z, qx, qy, qz, qw] for all 30 URDF links."""
        tf_all = self.forward_kinematics_all30(q18)
        return {
            lname: np.concatenate([T[:3, 3], rot_to_quat_xyzw(T[:3, :3])])
            for lname, T in tf_all.items()
        }

    def forward_dynamics_18(
        self,
        q18: np.ndarray,
        qd18: np.ndarray,
        tau18: np.ndarray,
        gravity: np.ndarray = np.array([0.0, 0.0, -9.81]),
        use_anvil2_gravity_scales: bool = False,
        include_urdf_damping: bool = False,
        include_urdf_friction: bool = False,
        mimic_coupled: bool = False,
    ) -> np.ndarray:
        """Compute exact 18-DOF free forward dynamics qdd for both arms."""
        q18 = np.asarray(q18, dtype=np.float64)
        qd18 = np.asarray(qd18, dtype=np.float64)
        tau18 = np.asarray(tau18, dtype=np.float64)
        ls = self.gravity_scales["left"] if use_anvil2_gravity_scales else None
        rs = self.gravity_scales["right"] if use_anvil2_gravity_scales else None
        qdd_l = self.left.forward_dynamics(
            q18[:9],
            qd18[:9],
            tau18[:9],
            gravity=gravity,
            gravity_scales=ls,
            include_urdf_damping=include_urdf_damping,
            include_urdf_friction=include_urdf_friction,
            mimic_coupled=mimic_coupled,
        )
        qdd_r = self.right.forward_dynamics(
            q18[9:],
            qd18[9:],
            tau18[9:],
            gravity=gravity,
            gravity_scales=rs,
            include_urdf_damping=include_urdf_damping,
            include_urdf_friction=include_urdf_friction,
            mimic_coupled=mimic_coupled,
        )
        return np.concatenate([qdd_l, qdd_r])


# ---------------------------------------------------------------------------
# Analytical Rigid-Body, DIN 168-1 GL45 Thread & Damiao Actuator Benchmarks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BallisticFreeFallBenchmark:
    """Exact closed-form ballistic trajectory in uniform gravity."""

    g: float = 9.81

    def position(self, p0: np.ndarray, v0: np.ndarray, t: float) -> np.ndarray:
        p0 = np.asarray(p0, dtype=np.float64)
        v0 = np.asarray(v0, dtype=np.float64)
        return p0 + v0 * t + np.array([0.0, 0.0, -0.5 * self.g * t * t], dtype=np.float64)

    def velocity(self, v0: np.ndarray, t: float) -> np.ndarray:
        v0 = np.asarray(v0, dtype=np.float64)
        return v0 + np.array([0.0, 0.0, -self.g * t], dtype=np.float64)

    def impact_time(self, z0: float, vz0: float, z_floor: float) -> float:
        """Exact time t >= 0 when z(t) == z_floor (assuming z0 >= z_floor)."""
        disc = vz0 * vz0 + 2.0 * self.g * (z0 - z_floor)
        if disc < 0.0:
            raise ValueError("Trajectory never reaches z_floor")
        return (vz0 + math.sqrt(disc)) / self.g


@dataclass(frozen=True)
class CoulombSlidingBenchmark:
    """Exact Coulomb dry friction sliding threshold and kinematics on flat surface."""

    mass_kg: float
    mu: float
    g: float = 9.81

    @property
    def static_threshold_N(self) -> float:
        return self.mu * self.mass_kg * self.g

    def acceleration(self, applied_force_N: float) -> float:
        f_abs = abs(applied_force_N)
        if f_abs <= self.static_threshold_N:
            return 0.0
        return math.copysign((f_abs - self.static_threshold_N) / self.mass_kg, applied_force_N)

    def displacement(self, applied_force_N: float, t: float) -> float:
        return 0.5 * self.acceleration(applied_force_N) * t * t


@dataclass(frozen=True)
class CylinderTippingBenchmark:
    """Exact rigid cylinder tipping vs. sliding phase boundary under horizontal push."""

    mass_kg: float
    radius_m: float
    height_m: float
    com_height_m: float
    g: float = 9.81

    def tipping_force_N(self, push_height_m: float) -> float:
        """Minimum horizontal force at height h_p to overcome restoring gravitational moment."""
        if push_height_m <= 0.0:
            return float("inf")
        return self.mass_kg * self.g * self.radius_m / push_height_m

    def min_friction_for_tipping(self, push_height_m: float) -> float:
        """Minimum static friction mu so cylinder tips before sliding: mu > R / h_p."""
        if push_height_m <= 0.0:
            return float("inf")
        return self.radius_m / push_height_m

    @property
    def critical_tilt_rad(self) -> float:
        """Tilt angle beyond which CoM passes outside support base: atan(R / h_com)."""
        return math.atan2(self.radius_m, self.com_height_m)

    def solid_cylinder_inertia_com(self) -> np.ndarray:
        """Diagonal principal inertia (Ixx, Iyy, Izz) of uniform solid cylinder about CoM."""
        m, r, h = self.mass_kg, self.radius_m, self.height_m
        i_xy = m * (3.0 * r * r + h * h) / 12.0
        i_z = 0.5 * m * r * r
        return np.array([i_xy, i_xy, i_z], dtype=np.float64)

    def impulse_to_tip_Ns(self, push_height_m: float) -> float:
        """Minimum horizontal impulse at height h_p (pivot-constrained) to reach critical tilt.

        Energy barrier to lift CoM from h_com to sqrt(R^2 + h_com^2):
            Delta U = m g (sqrt(R^2 + h_com^2) - h_com)
        Moment of inertia about bottom rim pivot:
            I_pivot = I_xx + m (R^2 + h_com^2)
        Angular impulse about pivot = J_imp * h_p = I_pivot * omega_0,
        with 0.5 * I_pivot * omega_0^2 = Delta U.
        """
        r, hc = self.radius_m, self.com_height_m
        d = math.hypot(r, hc)
        delta_u = self.mass_kg * self.g * (d - hc)
        i_xx = float(self.solid_cylinder_inertia_com()[0])
        i_pivot = i_xx + self.mass_kg * (r * r + hc * hc)
        omega_min = math.sqrt(2.0 * delta_u / i_pivot)
        return i_pivot * omega_min / push_height_m


@dataclass
class GL45ThreadOracle:
    """DIN 168-1:1998-04 Table 1 GL45 bottle & cap thread physics oracle."""

    outer_radius_m: float = 0.028  # din_168_1 / dwk
    glass_height_m: float = 0.100
    cap_radius_m: float = 0.027
    cap_height_m: float = 0.025
    closed_height_m: float = 0.105
    total_mass_kg: float = 0.115
    pitch_m: float = 0.004  # din_168_1
    starts: int = 1
    neck_turns: float = 3.0  # user count, real bottle 2026-12-08
    neck_major_diameter_m: float = 0.045
    neck_minor_diameter_m: float = 0.0423
    cap_major_diameter_m: float = 0.04515
    cap_minor_diameter_m: float = 0.04245
    seated_band_start_m: float = 0.085
    # Explicitly tagged unverified_placeholder (from bottle.json)
    breakaway_torque_Nm: float = 0.12
    running_torque_Nm: float = 0.004
    seal_release_angle_rad: float = 0.25
    damping_Nm_s_per_rad: float = 0.002
    thread_friction: float = 0.20
    provenance: Dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_bottle_json(cls, path: Optional[str | Path] = None) -> "GL45ThreadOracle":
        resolved = resolve_asset_path(path, "BOTTLE_JSON_PATH", DEFAULT_BOTTLE_JSON_PATHS)
        with open(resolved, "r", encoding="utf-8") as f:
            data = json.load(f)
        th = data["thread"]
        td = data["thread_dynamics"]
        tc = data["thread_model"]["contact"]
        return cls(
            outer_radius_m=float(data["outer_radius_m"]),
            glass_height_m=float(data["glass_height_m"]),
            cap_radius_m=float(data["cap_radius_m"]),
            cap_height_m=float(data["cap_height_m"]),
            closed_height_m=float(data["closed_height_m"]),
            total_mass_kg=float(data["mass_kg"]),
            pitch_m=float(th["pitch_m"]),
            starts=int(th["starts"]),
            neck_turns=float(th["neck_turns"]),
            neck_major_diameter_m=float(th["neck_major_diameter_m"]),
            neck_minor_diameter_m=float(th["neck_minor_diameter_m"]),
            cap_major_diameter_m=float(th["cap_major_diameter_m"]),
            cap_minor_diameter_m=float(th["cap_minor_diameter_m"]),
            seated_band_start_m=float(th["seated_band_start_m"]),
            breakaway_torque_Nm=float(td["breakaway_torque_Nm"]["value"]),
            running_torque_Nm=float(td["running_torque_Nm"]["value"]),
            seal_release_angle_rad=float(td["seal_release_angle_rad"]["value"]),
            damping_Nm_s_per_rad=float(td["damping_Nm_s_per_rad"]["value"]),
            thread_friction=float(tc["friction"]["value"]),
            provenance={
                "geometry": f"din_168_1:{resolved}",
                "breakaway_torque_Nm": "unverified_placeholder",
                "running_torque_Nm": "unverified_placeholder",
                "seal_release_angle_rad": "unverified_placeholder",
                "damping_Nm_s_per_rad": "unverified_placeholder",
                "thread_friction": "unverified_placeholder",
            },
        )

    @property
    def lead_m_per_rad(self) -> float:
        """Helical lift per radian: (starts * pitch) / (2 * pi)."""
        return (self.starts * self.pitch_m) / (2.0 * math.pi)

    @property
    def release_angle_rad(self) -> float:
        """Total unscrew angle required to clear all engaged turns: 2*pi*neck_turns."""
        return 2.0 * math.pi * self.neck_turns

    @property
    def release_lift_m(self) -> float:
        """Total axial lift at release: starts * pitch * neck_turns (12 mm for GL45)."""
        return self.starts * self.pitch_m * self.neck_turns

    @property
    def pitch_diameter_m(self) -> float:
        return 0.5 * (self.neck_major_diameter_m + self.neck_minor_diameter_m)

    @property
    def lead_angle_rad(self) -> float:
        """Helix lead angle lambda = atan(lead / (pi * d2))."""
        return math.atan2(self.starts * self.pitch_m, math.pi * self.pitch_diameter_m)

    @property
    def self_locking_friction_threshold(self) -> float:
        """Minimum thread friction mu >= tan(lambda) for axial pull self-locking."""
        return math.tan(self.lead_angle_rad)

    def axial_lift_from_angle(self, theta_rad: float) -> float:
        """Exact DIN 168-1 helical relation Delta z = (p / 2pi) * theta."""
        return self.lead_m_per_rad * float(theta_rad)

    def angle_from_axial_lift(self, delta_z_m: float) -> float:
        return float(delta_z_m) / self.lead_m_per_rad

    def is_detached(self, theta_rad: float) -> bool:
        return float(theta_rad) >= self.release_angle_rad

    def dry_resistance_torque(self, theta_rad: float) -> float:
        """Seal breakaway + running dry friction torque magnitude as function of angle."""
        theta = max(0.0, float(theta_rad))
        if theta >= self.release_angle_rad:
            return 0.0
        if self.seal_release_angle_rad <= 0.0:
            return self.running_torque_Nm
        blend = max(0.0, 1.0 - theta / self.seal_release_angle_rad)
        return self.running_torque_Nm + (self.breakaway_torque_Nm - self.running_torque_Nm) * blend

    def net_unscrew_torque(self, applied_torque_Nm: float, theta_rad: float, omega_rad_s: float) -> float:
        """Net angular torque after dry resistance + viscous damping (0 if stiction holds)."""
        if self.is_detached(theta_rad):
            return float(applied_torque_Nm)
        tau_dry = self.dry_resistance_torque(theta_rad)
        if abs(omega_rad_s) < 1e-9:
            if abs(applied_torque_Nm) <= tau_dry:
                return 0.0
            return applied_torque_Nm - math.copysign(tau_dry, applied_torque_Nm)
        return (
            applied_torque_Nm
            - math.copysign(tau_dry, omega_rad_s)
            - self.damping_Nm_s_per_rad * omega_rad_s
        )


@dataclass(frozen=True)
class DamiaoActuatorOracle:
    """Damiao MIT mode wire clamp & 4.88 ms first-order velocity LPF oracle."""

    kp_max: float = DAMIAO_KP_MAX
    kd_max: float = DAMIAO_KD_MAX
    lpf_tau_s: float = DAMIAO_LPF_TAU_S

    def clamp_gains(self, kp: np.ndarray | float, kd: np.ndarray | float) -> Tuple[np.ndarray, np.ndarray]:
        kp_eff = np.clip(np.asarray(kp, dtype=np.float64), 0.0, self.kp_max)
        kd_eff = np.clip(np.asarray(kd, dtype=np.float64), 0.0, self.kd_max)
        return kp_eff, kd_eff

    def lpf_alpha_exact(self, dt: float) -> float:
        """Exact zero-order-hold discrete exponential smoothing alpha = 1 - exp(-dt / tau)."""
        return 1.0 - math.exp(-float(dt) / self.lpf_tau_s)

    def lpf_alpha_euler(self, dt: float) -> float:
        """First-order backward-Euler discrete smoothing alpha = dt / (tau + dt)."""
        return float(dt) / (self.lpf_tau_s + float(dt))

    def step_lpf(
        self,
        qd_filt_prev: np.ndarray | float,
        qd_raw: np.ndarray | float,
        dt: float,
        exact: bool = True,
    ) -> np.ndarray:
        alpha = self.lpf_alpha_exact(dt) if exact else self.lpf_alpha_euler(dt)
        prev = np.asarray(qd_filt_prev, dtype=np.float64)
        raw = np.asarray(qd_raw, dtype=np.float64)
        return (1.0 - alpha) * prev + alpha * raw

    def lpf_step_response(self, qd_step: float, t: float) -> float:
        """Continuous-time step response of 4.88 ms first-order LPF."""
        return float(qd_step) * (1.0 - math.exp(-float(t) / self.lpf_tau_s))

    def mit_torque(
        self,
        q: np.ndarray,
        qd_filt: np.ndarray,
        q_des: np.ndarray,
        qd_des: np.ndarray,
        kp: np.ndarray,
        kd: np.ndarray,
        tau_ff: Optional[np.ndarray] = None,
        effort_limit: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute Damiao MIT wire-clamped motor torque."""
        kp_eff, kd_eff = self.clamp_gains(kp, kd)
        tau = kp_eff * (np.asarray(q_des, dtype=np.float64) - np.asarray(q, dtype=np.float64)) + kd_eff * (
            np.asarray(qd_des, dtype=np.float64) - np.asarray(qd_filt, dtype=np.float64)
        )
        if tau_ff is not None:
            tau = tau + np.asarray(tau_ff, dtype=np.float64)
        if effort_limit is not None:
            lim = np.asarray(effort_limit, dtype=np.float64)
            tau = np.clip(tau, -lim, lim)
        return tau
