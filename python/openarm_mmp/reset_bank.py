"""Reset bank generator, physics validator, and loader for OpenArm v1 + GL45 bottle.

Constructs three reset families over the four core state variables:
  - bottle_position (N, 3): glass COM [x, y, z] in world meters
  - bottle_orientation (N, 4): unit quaternion [qx, qy, qz, qw] (xyzw)
  - cap_unscrew_progress (N,): engaged progress in [0, 1) (0 = seated, 1 = 6*pi rad / 12 mm lift)
  - arm_joint_and_gripper_positions (N, 16): SPEC actuator order [left 7+jaw, right 7+jaw]

Families:
  0. "init":
     - bottle_position: uniformly sampled over a reachable patch of the table
     - bottle_orientation: strictly vertical [0, 0, 0, 1]
     - cap_unscrew_progress: 0
     - arm_joint_and_gripper_positions: left arm homed, right arm near the bottle
       across different stages of grasping (pre-grasp approach, enveloping/closing,
       and grasped on the table).
  1. "grasped":
     - bottle_position & bottle_orientation: sampled inside the right gripper
     - cap_unscrew_progress: 0
     - arm_joint_and_gripper_positions: left and right arms sampled independently
       along a smooth transport trajectory from table/home to the unscrew pose in
       front of the torso, with joint perturbations; right gripper holds the bottle.
  2. "unscrew-progress":
     - bottle_position & bottle_orientation: sampled inside the right gripper
       using the same in-gripper distribution as "grasped"
     - cap_unscrew_progress: uniformly sampled in [0, 1)
     - arm_joint_and_gripper_positions: right arm holding with small perturbations
       near the unscrew position; left arm with small perturbations near the cap,
       either holding the cap (~50%) or open/hovering near the cap (~50%).

Every accepted entry is verified from its exact zero-velocity saved state in batched
FastSim Stage 2 MIT physics to guarantee finite states, low penetration, bounded
pad forces, expected loaded grasps, and zero unintended collisions.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from .fast_sim import MIT, STAGE_2, FastSim
from .sysid import load_model

# ---------------------------------------------------------------------------
# Canonical OpenArm v1 + DIN 168-1 GL45 constants (matching generated/openarm_model.h)
# ---------------------------------------------------------------------------

FAMILIES: tuple[str, ...] = ("init", "grasped", "unscrew-progress")
INIT_SUBSTAGES: tuple[str, ...] = ("pre_grasp_approach", "enveloping_closing", "table_grasped")
UNSCREW_SUBSTAGES: tuple[str, ...] = ("left_near_cap_open", "left_holding_cap")

# openarm_v1_urdf joint limits (7 revolute joints per arm)
LO_L = np.array([-2.4435, -3.3161, -1.570796, 0.0, -1.570796, -0.785398, -1.570796], dtype=np.float64)
HI_L = np.array([2.4435, 0.1745, 1.570796, 2.443461, 1.570796, 0.785398, 1.570796], dtype=np.float64)
LO_R = np.array([-2.4435, -0.1745, -1.570796, 0.0, -1.570796, -0.785398, -1.570796], dtype=np.float64)
HI_R = np.array([2.4435, 3.3161, 1.570796, 2.443461, 1.570796, 0.785398, 1.570796], dtype=np.float64)
FINGER_LO = 0.0
FINGER_HI = 0.05

HOME_ARM = np.array([0.0, 0.0, 0.0, math.pi / 2.0, 0.0, 0.0, 0.0], dtype=np.float64)
HOME_FINGER = 0.05

# GL45 100 mL bottle + thread geometry (din_168_1 + dec9_calib)
GLASS_R = 0.028
GLASS_H = 0.100
HB = GLASS_H * 0.5  # 0.050 m
CAP_R = 0.027
CAP_H = 0.025
HC = CAP_H * 0.5  # 0.0125 m
CLOSED_H = 0.105
SEAT_OFFSET = CLOSED_H - HC - HB  # 0.0425 m
SHOULDER_LOCAL_Z = SEAT_OFFSET - HC - 0.002  # 0.028 m above glass COM
PITCH_M = 0.004
NECK_TURNS = 3.0
RELEASE_RAD = 2.0 * math.pi * NECK_TURNS  # 6*pi rad
LEAD = PITCH_M / (2.0 * math.pi)
RELEASE_LIFT_M = PITCH_M * NECK_TURNS  # 0.012 m

TABLE_Z = 0.2979482316023998
TABLE_CENTER_XY = np.array([0.3726151735201132, -0.05760848444410134], dtype=np.float64)
TABLE_SIZE_XY = np.array([0.38283042189573063, 0.6202533900186193], dtype=np.float64)
TABLE_YAW = 0.0873873705317159
BOTTLE_LIVE_BASE_XY = np.array([0.33403126752039086, -0.039103245327819815], dtype=np.float64)

# Stage 2 FastSim pad contact geometry (src/sim/contacts.cuh):
# pad inner face half-gap = q_finger + 0.006 - 0.00015 - 0.00615 = q_finger - 0.0003
STAGE2_PAD_OFFSET = 0.0003
GLASS_TOUCH_FINGER = GLASS_R + STAGE2_PAD_OFFSET  # 0.0283 m
CAP_TOUCH_FINGER = CAP_R + STAGE2_PAD_OFFSET  # 0.0273 m

# Default MIT controller gains matching sim_backend.cuh / openarm_kernel.cu
DEFAULT_KP = np.array([80.0] * 7 + [400.0] + [80.0] * 7 + [400.0], dtype=np.float32)
DEFAULT_KD = np.array([4.0] * 7 + [5.0] + [4.0] * 7 + [5.0], dtype=np.float32)

# Indices converting between SPEC 16-actuator order and 18-DOF mimic order
ACTUATOR_TO_Q18 = np.array([0, 1, 2, 3, 4, 5, 6, 7, 7, 8, 9, 10, 11, 12, 13, 14, 15, 15], dtype=np.int64)
Q18_TO_ACTUATOR = np.array([0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16], dtype=np.int64)

# Nominal arm IK seeds grounded in human-bottle-unscrew 0001..0004.mcap
SEED_R_TABLE = np.array([0.25, 0.16, -0.25, 0.95, 0.05, 0.20, 0.45], dtype=np.float64)
SEED_R_UNSCREW = np.array([0.30, 0.40, -0.62, 1.15, 0.25, 0.55, 0.35], dtype=np.float64)
SEED_L_UNSCREW = np.array([0.08, -0.24, 0.22, 1.70, -0.35, -0.45, 0.08], dtype=np.float64)

PROVENANCE = {
    "robot_kinematics_limits": "openarm_v1_urdf",
    "table_and_nominal_bottle_xy": "dec9_calib",
    "bottle_and_thread_geometry": "din_168_1",
    "home_posture": "anvil2_sysid",
    "trajectory_and_sampling_bounds": "unverified_placeholder",
}


@dataclass(frozen=True)
class ResetBankConfig:
    """Sampling distributions and physics validation gates for the reset bank."""

    init_count: int = 1024
    grasped_count: int = 1024
    unscrew_count: int = 1024
    seed: int = 20261230

    # init: small table patch (contains dec9_calib bottle_live_base_m and right-arm reach)
    table_x_min: float = 0.30
    table_x_max: float = 0.42
    table_y_min: float = -0.15
    table_y_max: float = -0.01

    # Canonical unscrew pose in front of torso (aligned with human-bottle-unscrew 0001..0004)
    unscrew_bottle_pos: tuple[float, float, float] = (0.315, 0.005, 0.435)
    nominal_right_grasp_z_local: float = -0.010  # 40 mm above glass base, 38 mm below shoulder

    # In-gripper bottle sampling (shared by grasped & unscrew-progress)
    # Depth is bottle center relative to right_hand_tcp (z_finger = 65 mm) along hand +Z:
    # negative values seat the bottle deeply inside the parallel jaws toward the palm (z_finger = 44..63 mm).
    in_gripper_axial_min: float = -0.012  # relative to nominal_right_grasp_z_local
    in_gripper_axial_max: float = 0.012
    in_gripper_depth_min: float = -0.021  # deeply seated inside jaws (z_finger = 44 mm)
    in_gripper_depth_max: float = -0.002  # near distal third of jaws (z_finger = 63 mm)
    in_gripper_pitch_deg: float = 6.0  # +/- around pinch axis Y (in-jaw tilt)
    in_gripper_roll_deg: float = 2.0  # +/- around forward axis Z
    left_cap_depth_min: float = -0.018  # cap seated inside left jaws (z_finger = 47 mm)
    left_cap_depth_max: float = -0.002  # cap near distal third of left jaws (z_finger = 63 mm)

    # grasped: joint-space perturbations around transport trajectory
    grasped_right_joint_noise_rad: tuple[float, ...] = (0.06, 0.05, 0.06, 0.06, 0.05, 0.04, 0.05)
    grasped_left_joint_noise_rad: tuple[float, ...] = (0.10, 0.08, 0.10, 0.10, 0.08, 0.06, 0.08)

    # unscrew-progress: small perturbations near unscrew pose & cap
    unscrew_right_pos_noise_m: tuple[float, float, float] = (0.022, 0.025, 0.022)
    unscrew_right_yaw_noise_deg: float = 12.0
    unscrew_right_tilt_noise_deg: float = 6.0
    unscrew_progress_min: float = 0.0
    unscrew_progress_max: float = 0.995
    unscrew_left_holding_prob: float = 0.50

    # Gripper closing target offset for holding grasps (Stage 2 MIT, kp=400 -> ~2.4 N/pad)
    hold_squeeze_offset_m: float = 0.006

    # Physics settling & validation (FastSim Stage 2 MIT at dt=0.002s, matching RL)
    dt: float = 0.002
    settle_ticks: int = 12
    verify_ticks: int = 20
    max_penetration_m: float = 0.0015
    max_peak_force_n: float = 20.0
    max_tilt_deg: float = 25.0
    max_init_tilt_deg: float = 1.5
    min_load_force_n: float = 0.5
    min_arm_clearance_m: float = 0.032
    min_table_clearance_m: float = 0.004

    # Balance the init quota across these substages in canonical order.
    init_substages: tuple[str, ...] = INIT_SUBSTAGES

    def __post_init__(self) -> None:
        selected = set(self.init_substages)
        if not selected or len(selected) != len(self.init_substages) or selected.difference(INIT_SUBSTAGES):
            raise ValueError(f"init_substages must be a nonempty selection of distinct names from {INIT_SUBSTAGES}")

    def family_counts(self) -> dict[str, int]:
        return {
            "init": self.init_count,
            "grasped": self.grasped_count,
            "unscrew-progress": self.unscrew_count,
        }


# ---------------------------------------------------------------------------
# Geometry & kinematics helpers
# ---------------------------------------------------------------------------


def hand_rotation(approach_dir: np.ndarray, up_dir: np.ndarray | None = None) -> np.ndarray:
    """Orthonormal hand TCP frame: +Z along finger forward, +X along bottle-up, +Y = Z x X."""
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64) if up_dir is None else np.asarray(up_dir, dtype=np.float64)
    z = np.asarray(approach_dir, dtype=np.float64)
    z = z / np.linalg.norm(z)
    x = up - np.dot(up, z) * z
    x_norm = np.linalg.norm(x)
    if x_norm < 1e-8:
        raise ValueError("approach_dir is collinear with up_dir")
    x = x / x_norm
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def engaged_cap_pose(
    bottle_pos: np.ndarray, bottle_quat: np.ndarray, progress: float
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute exact engaged GL45 cap pose matching src/sim/rigid.cuh Screw::align."""
    angle = float(progress) * RELEASE_RAD
    rb = Rotation.from_quat(bottle_quat)
    bz = rb.as_matrix()[:, 2]
    cap_pos = np.asarray(bottle_pos, dtype=np.float64) + bz * (SEAT_OFFSET + LEAD * angle)
    rc = rb * Rotation.from_rotvec(np.array([0.0, 0.0, angle], dtype=np.float64))
    cap_quat = rc.as_quat()
    cap_quat = cap_quat / np.linalg.norm(cap_quat)
    if cap_quat[3] < 0.0:
        cap_quat = -cap_quat
    return cap_pos, cap_quat, angle


def bottle_tilt_deg(bottle_quat: np.ndarray) -> np.ndarray:
    """Tilt of bottle +Z axis from world +Z in degrees (matching sim_backend.cuh)."""
    q = np.asarray(bottle_quat, dtype=np.float64)
    cos_tilt = 1.0 - 2.0 * (q[..., 0] ** 2 + q[..., 1] ** 2)
    return np.degrees(np.arccos(np.clip(cos_tilt, -1.0, 1.0)))


def bottle_lowest_rim_z(bottle_pos: np.ndarray, bottle_quat: np.ndarray) -> float:
    """Lowest point on the glass base rim in world Z."""
    rb = Rotation.from_quat(bottle_quat)
    bz = rb.as_matrix()[:, 2]
    sin_tilt = math.sqrt(max(0.0, 1.0 - min(1.0, float(bz[2]) ** 2)))
    return float(bottle_pos[2]) - HB * abs(float(bz[2])) - GLASS_R * sin_tilt


def q16_to_q18(q16: np.ndarray) -> np.ndarray:
    return np.asarray(q16)[..., ACTUATOR_TO_Q18]


def q18_to_q16(q18: np.ndarray) -> np.ndarray:
    return np.asarray(q18)[..., Q18_TO_ACTUATOR]


def sample_bottle_in_right_gripper(
    tcp_pos: np.ndarray,
    tcp_rot: np.ndarray,
    rng: np.random.Generator,
    cfg: ResetBankConfig,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Sample bottle COM, orientation, and touching right-jaw width inside the right gripper.

    In the right hand TCP frame:
      +X points upward along the bottle axis
      +/-Y is the opposing finger closing axis
      +Z points forward along the fingers
    """
    # Where the TCP sits along the glass body axis (below +0.028 m shoulder, above base)
    grasp_z_local = cfg.nominal_right_grasp_z_local + rng.uniform(
        cfg.in_gripper_axial_min, cfg.in_gripper_axial_max
    )
    # Negative depth_offset places the bottle center deeper inside the gripper toward the palm
    depth_offset = rng.uniform(cfg.in_gripper_depth_min, cfg.in_gripper_depth_max)

    # In-gripper orientation perturbations:
    # - pitch around local Y (in-jaw tilt; preserves cylinder pinch width)
    # - small roll around local Z (across-jaw tilt; increases required jaw opening slightly)
    # - full uniform axial spin around bottle symmetry axis
    pitch = math.radians(rng.uniform(-cfg.in_gripper_pitch_deg, cfg.in_gripper_pitch_deg))
    roll = math.radians(rng.uniform(-cfg.in_gripper_roll_deg, cfg.in_gripper_roll_deg))
    spin = rng.uniform(-math.pi, math.pi)

    # Nominal bottle frame in hand TCP coordinates: bottle +Z = hand +X, bottle +X = hand +Z, bottle +Y = -hand +Y
    r_tcp_to_bottle_nom = np.array(
        [
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    r_pert = (
        Rotation.from_euler("y", pitch).as_matrix()
        @ Rotation.from_euler("z", roll).as_matrix()
    )
    r_world_bottle = tcp_rot @ r_pert @ r_tcp_to_bottle_nom @ Rotation.from_euler("z", spin).as_matrix()
    b_rot = Rotation.from_matrix(r_world_bottle)
    bottle_quat = b_rot.as_quat()
    if bottle_quat[3] < 0.0:
        bottle_quat = -bottle_quat

    bottle_z = r_world_bottle[:, 2]
    # Place bottle so that the point grasp_z_local along bottle_z coincides with tcp + depth_offset * tcp_z
    bottle_pos = tcp_pos + depth_offset * tcp_rot[:, 2] - grasp_z_local * bottle_z

    # Exact Stage 2 non-penetrating touching finger width accounting for depth chord & small roll
    dz_past_pad = max(0.0, -0.011 - depth_offset)
    r_chord = math.sqrt(max(1e-6, GLASS_R**2 - dz_past_pad**2))
    half_width = r_chord / math.cos(abs(roll)) + 0.011 * math.sin(abs(roll))
    init_rf = float(np.clip(half_width + STAGE2_PAD_OFFSET, FINGER_LO + 0.005, FINGER_HI))
    return bottle_pos, bottle_quat, init_rf


# ---------------------------------------------------------------------------
# Fast analytic-Jacobian MuJoCo IK & clearance checker
# ---------------------------------------------------------------------------


class OpenArmIK:
    """Analytic-Jacobian DLS IK solver and link-clearance checker for OpenArm v1."""

    LEFT_DISTAL_LINKS = (
        "left_link5",
        "left_link6",
        "left_link7",
        "left_hand",
        "left_right_finger",
        "left_left_finger",
        "left_hand_tcp",
    )
    RIGHT_DISTAL_LINKS = (
        "right_link5",
        "right_link6",
        "right_link7",
        "right_hand",
        "right_right_finger",
        "right_left_finger",
        "right_hand_tcp",
    )

    def __init__(self, model: mj.MjModel | None = None):
        self.model = load_model() if model is None else model
        self.data = mj.MjData(self.model)
        self._jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        self._tcp_id = {
            "left": mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "left_hand_tcp"),
            "right": mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "right_hand_tcp"),
        }
        self._finger_ids = {
            "left": (
                mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "left_right_finger"),
                mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "left_left_finger"),
            ),
            "right": (
                mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "right_right_finger"),
                mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "right_left_finger"),
            ),
        }
        self._left_ids = [mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, n) for n in self.LEFT_DISTAL_LINKS]
        self._right_ids = [mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, n) for n in self.RIGHT_DISTAL_LINKS]

    def tcp_pose(self, side: str, q7: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sl = slice(0, 7) if side == "left" else slice(9, 16)
        self.data.qpos[:] = 0.0
        self.data.qpos[sl] = q7
        mj.mj_kinematics(self.model, self.data)
        bid = self._tcp_id[side]
        return self.data.xpos[bid].copy(), self.data.xmat[bid].reshape(3, 3).copy()

    def solve(
        self,
        side: str,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        q_init: np.ndarray,
        *,
        max_iters: int = 45,
        lam: float = 0.02,
        pos_w: float = 4.0,
        null_gain: float = 0.02,
        margin: float = 0.002,
    ) -> tuple[np.ndarray, float, float]:
        """Solve 6D TCP IK via damped least squares with nullspace bias toward q_init."""
        lo, hi = (LO_L, HI_L) if side == "left" else (LO_R, HI_R)
        sl = slice(0, 7) if side == "left" else slice(9, 16)
        bid = self._tcp_id[side]
        q_lo, q_hi = lo + margin, hi - margin
        q = np.clip(np.asarray(q_init, dtype=np.float64).copy(), q_lo, q_hi)
        q_pref = np.clip(np.asarray(q_init, dtype=np.float64), q_lo, q_hi)
        eye6 = (lam**2) * np.eye(6)
        self.data.qpos[:] = 0.0
        for _ in range(max_iters):
            self.data.qpos[sl] = q
            mj.mj_kinematics(self.model, self.data)
            mj.mj_comPos(self.model, self.data)
            p = self.data.xpos[bid]
            R = self.data.xmat[bid].reshape(3, 3)
            ep = target_pos - p
            er = Rotation.from_matrix(target_rot @ R.T).as_rotvec()
            if np.linalg.norm(ep) < 2e-5 and np.linalg.norm(er) < 3e-4:
                break
            mj.mj_jac(self.model, self.data, self._jacp, self._jacr, p, bid)
            J = np.vstack([pos_w * self._jacp[:, sl], self._jacr[:, sl]])
            err = np.concatenate([pos_w * ep, er])
            A = J @ J.T + eye6
            dq = J.T @ np.linalg.solve(A, err)
            if null_gain > 0.0:
                dq_n = q_pref - q
                dq += null_gain * (dq_n - J.T @ np.linalg.solve(A, J @ dq_n))
            step_norm = np.linalg.norm(dq)
            if step_norm > 0.4:
                dq *= 0.4 / step_norm
            q = np.clip(q + dq, q_lo, q_hi)
        self.data.qpos[sl] = q
        mj.mj_kinematics(self.model, self.data)
        pos_err = float(np.linalg.norm(target_pos - self.data.xpos[bid]))
        rot_err = float(
            np.degrees(Rotation.from_matrix(target_rot @ self.data.xmat[bid].reshape(3, 3).T).magnitude())
        )
        return q, pos_err, rot_err

    def pad_points(self, side: str, q18: np.ndarray) -> np.ndarray:
        """Return (2, 5, 3) world positions of the 5 Stage 2 distal pad sample points per finger."""
        self.data.qpos[:] = q18
        mj.mj_kinematics(self.model, self.data)
        fids = self._finger_ids[side]
        offsets = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.0066, 0.0, 0.0],
                [-0.0066, 0.0, 0.0],
                [0.0, 0.0, 0.016],
                [0.0, 0.0, -0.011],
            ],
            dtype=np.float64,
        )
        out = np.empty((2, 5, 3), dtype=np.float64)
        for idx, fid in enumerate(fids):
            pos = self.data.xpos[fid]
            R = self.data.xmat[fid].reshape(3, 3)
            inward = 0.00015 if idx == 0 else -0.00015
            center = pos + R @ np.array([0.0, inward, 0.065])
            out[idx] = center[None, :] + (offsets @ R.T)
        return out

    def check_clearances(
        self,
        q18: np.ndarray,
        bottle_pos: np.ndarray,
        bottle_quat: np.ndarray,
        cap_pos: np.ndarray,
        *,
        left_near_object_ok: bool,
        right_near_object_ok: bool,
        cfg: ResetBankConfig,
    ) -> bool:
        """Fast geometric checks for table clearance, inter-arm clearance, and unintended contact."""
        self.data.qpos[:] = q18
        mj.mj_kinematics(self.model, self.data)

        # 1. Table clearance for all distal links and finger pad samples
        l_pts = np.array([self.data.xpos[i] for i in self._left_ids])
        r_pts = np.array([self.data.xpos[i] for i in self._right_ids])
        if l_pts[:, 2].min() < TABLE_Z + 0.015 or r_pts[:, 2].min() < TABLE_Z + 0.015:
            return False

        l_pads = self.pad_points("left", q18).reshape(-1, 3)
        r_pads = self.pad_points("right", q18).reshape(-1, 3)
        if l_pads[:, 2].min() < TABLE_Z + 0.00615 + cfg.min_table_clearance_m:
            return False
        if r_pads[:, 2].min() < TABLE_Z + 0.00615 + cfg.min_table_clearance_m:
            return False

        # 2. Inter-arm clearance (links & pads)
        link_dists = np.linalg.norm(l_pts[:, None, :] - r_pts[None, :, :], axis=-1)
        if float(link_dists.min()) < cfg.min_arm_clearance_m:
            return False
        pad_dists = np.linalg.norm(l_pads[:, None, :] - r_pads[None, :, :], axis=-1)
        if float(pad_dists.min()) < 0.022:
            return False

        # 3. Check unintended pad-to-bottle/cap overlap for non-holding hands
        rb = Rotation.from_quat(bottle_quat)
        bz = rb.as_matrix()[:, 2]

        def min_dist_to_assembly(pts: np.ndarray) -> float:
            # Glass cylinder + cap cylinder signed distance minus pad radius
            rel_b = pts - bottle_pos[None, :]
            ax_b = rel_b @ bz
            rad_b = np.linalg.norm(rel_b - ax_b[:, None] * bz[None, :], axis=-1)
            d_glass = np.maximum(rad_b - GLASS_R, np.abs(ax_b) - HB)
            rel_c = pts - cap_pos[None, :]
            ax_c = rel_c @ bz
            rad_c = np.linalg.norm(rel_c - ax_c[:, None] * bz[None, :], axis=-1)
            d_cap = np.maximum(rad_c - CAP_R, np.abs(ax_c) - HC)
            return float(np.minimum(d_glass, d_cap).min()) - 0.00615

        if not left_near_object_ok:
            if min_dist_to_assembly(l_pads) < 0.003:
                return False
            # Also keep left palm/hand origin clear of bottle+cap
            l_hand = self.data.xpos[self._left_ids[3]]
            if min_dist_to_assembly(l_hand[None, :]) < 0.020:
                return False
        else:
            # Even when left is holding cap, left pads must not touch glass body below shoulder
            rel_b = l_pads - bottle_pos[None, :]
            ax_b = rel_b @ bz
            rad_b = np.linalg.norm(rel_b - ax_b[:, None] * bz[None, :], axis=-1)
            d_glass_body = np.maximum(rad_b - GLASS_R, np.maximum(-HB - ax_b, ax_b - SHOULDER_LOCAL_Z))
            if float(d_glass_body.min()) - 0.00615 < 0.002:
                return False

        if not right_near_object_ok:
            if min_dist_to_assembly(r_pads) < 0.0025:
                return False
            r_hand = self.data.xpos[self._right_ids[3]]
            if min_dist_to_assembly(r_hand[None, :]) < 0.020:
                return False
        else:
            # Right pads must stay below glass shoulder and clear of cap
            rel_c = r_pads - cap_pos[None, :]
            ax_c = rel_c @ bz
            rad_c = np.linalg.norm(rel_c - ax_c[:, None] * bz[None, :], axis=-1)
            d_cap = np.maximum(rad_c - CAP_R, np.abs(ax_c) - HC)
            if float(d_cap.min()) - 0.00615 < 0.002:
                return False

        return True


# ---------------------------------------------------------------------------
# Canonical bimanual transport trajectory (table/home -> torso unscrew pose)
# ---------------------------------------------------------------------------


class TransportTrajectory:
    """Smooth joint-space spline transporting the gripped bottle to the unscrew pose."""

    def __init__(self, ik: OpenArmIK, cfg: ResetBankConfig):
        self.cfg = cfg
        u_pos = np.asarray(cfg.unscrew_bottle_pos, dtype=np.float64)
        mid_depth = 0.5 * (cfg.in_gripper_depth_min + cfg.in_gripper_depth_max)
        u_r_approach = np.array([0.52, 0.85, -0.05], dtype=np.float64)
        u_r_approach_unit = u_r_approach / np.linalg.norm(u_r_approach)
        # Shift nominal TCP forward by -mid_depth so the bottle sits at u_pos when cradled inside the jaws
        u_r_tcp = u_pos + np.array([0.0, 0.0, cfg.nominal_right_grasp_z_local]) - mid_depth * u_r_approach_unit
        u_cap = u_pos + np.array([0.0, 0.0, SEAT_OFFSET])

        # Right-arm transport: table pickup lift -> home-height -> approach torso -> unscrew pose
        r_s = np.array([0.0, 0.35, 0.70, 1.0], dtype=np.float64)
        r_targets = [
            (np.array([0.365, -0.090, TABLE_Z + 0.060]), np.array([0.92, 0.38, -0.05])),
            (np.array([0.365, -0.105, 0.435]), np.array([0.82, 0.56, -0.05])),
            (np.array([0.340, -0.050, 0.440]), np.array([0.66, 0.75, -0.05])),
            (u_r_tcp, u_r_approach),
        ]
        r_qs = []
        q_seed = SEED_R_TABLE.copy()
        for pos, approach in r_targets:
            q, pe, re = ik.solve("right", pos, hand_rotation(approach), q_seed, margin=0.05)
            if pe > 0.002 or re > 1.0:
                q, pe, re = ik.solve("right", pos, hand_rotation(approach), SEED_R_UNSCREW, margin=0.05)
            if pe > 0.002 or re > 1.0:
                raise RuntimeError(f"Failed right transport waypoint IK: err=({pe:.4f}m, {re:.2f}deg)")
            r_qs.append(q)
            q_seed = q
        self.r_waypoints = np.asarray(r_qs, dtype=np.float64)
        self.r_spline = CubicSpline(r_s, self.r_waypoints, axis=0, bc_type="clamped")

        # Left-arm transport: HOME -> mid-approach -> cap ready pose near torso
        l_s = np.array([0.0, 0.50, 1.0], dtype=np.float64)
        l_approach_unscrew = np.array([0.70, -0.71, 0.0])
        l_approach_unit = l_approach_unscrew / np.linalg.norm(l_approach_unscrew)
        l_ready_pos = u_cap - 0.032 * l_approach_unit + np.array([0.0, 0.0, 0.010])
        l_qs = [HOME_ARM.copy()]
        q_seed = HOME_ARM.copy()
        for pos, approach in [
            (np.array([0.355, 0.095, 0.490]), np.array([0.85, -0.52, 0.0])),
            (l_ready_pos, l_approach_unscrew),
        ]:
            q, pe, re = ik.solve("left", pos, hand_rotation(approach), q_seed, margin=0.05)
            if pe > 0.002 or re > 1.0:
                q, pe, re = ik.solve("left", pos, hand_rotation(approach), SEED_L_UNSCREW, margin=0.05)
            if pe > 0.002 or re > 1.0:
                raise RuntimeError(f"Failed left transport waypoint IK: err=({pe:.4f}m, {re:.2f}deg)")
            l_qs.append(q)
            q_seed = q
        self.l_waypoints = np.asarray(l_qs, dtype=np.float64)
        self.l_spline = CubicSpline(l_s, self.l_waypoints, axis=0, bc_type="clamped")

        self.q_right_unscrew = self.r_waypoints[-1].copy()
        self.q_left_ready = self.l_waypoints[-1].copy()

    def right_q(self, s: float) -> np.ndarray:
        return np.clip(self.r_spline(float(s)), LO_R + 0.005, HI_R - 0.005)

    def left_q(self, s: float) -> np.ndarray:
        return np.clip(self.l_spline(float(s)), LO_L + 0.005, HI_L - 0.005)


# ---------------------------------------------------------------------------
# Candidate generators for each reset family
# ---------------------------------------------------------------------------


def _make_candidate(
    *,
    family_id: int,
    substage_id: int,
    q16: np.ndarray,
    target16: np.ndarray,
    bottle_pos: np.ndarray,
    bottle_quat: np.ndarray,
    progress: float,
    traj_s_right: float,
    traj_s_left: float,
    left_holding: bool,
    right_holding: bool,
) -> dict[str, Any]:
    cap_pos, cap_quat, angle = engaged_cap_pose(bottle_pos, bottle_quat, progress)
    return {
        "family_id": int(family_id),
        "substage_id": int(substage_id),
        "q16": np.asarray(q16, dtype=np.float32),
        "target16": np.asarray(target16, dtype=np.float32),
        "bottle_pos": np.asarray(bottle_pos, dtype=np.float32),
        "bottle_quat": np.asarray(bottle_quat, dtype=np.float32),
        "cap_pos": np.asarray(cap_pos, dtype=np.float32),
        "cap_quat": np.asarray(cap_quat, dtype=np.float32),
        "progress": float(progress),
        "angle": float(angle),
        "traj_s_right": float(traj_s_right),
        "traj_s_left": float(traj_s_left),
        "left_holding": bool(left_holding),
        "right_holding": bool(right_holding),
    }


def _sample_init_candidate(
    ik: OpenArmIK, rng: np.random.Generator, cfg: ResetBankConfig, substage_id: int
) -> dict[str, Any] | None:
    """Sample one `init` candidate: vertical bottle on table, left homed, right near bottle."""
    bx = rng.uniform(cfg.table_x_min, cfg.table_x_max)
    by = rng.uniform(cfg.table_y_min, cfg.table_y_max)
    bottle_pos = np.array([bx, by, TABLE_Z + HB], dtype=np.float64)
    bottle_quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    cap_pos, _, _ = engaged_cap_pose(bottle_pos, bottle_quat, 0.0)

    # Nominal right-arm approach angle pointing from right/front toward bottle
    base_yaw = rng.uniform(-0.25, 0.55)
    if substage_id == 0:
        pitch = rng.uniform(-0.10, 0.04)
        up_tilt = rng.uniform(-0.08, 0.08)
    elif substage_id == 1:
        pitch = rng.uniform(-0.07, 0.02)
        up_tilt = rng.uniform(-0.03, 0.03)
    else:
        pitch = rng.uniform(-0.03, 0.02)
        up_tilt = 0.0
    approach = np.array(
        [math.cos(base_yaw) * math.cos(pitch), math.sin(base_yaw) * math.cos(pitch), math.sin(pitch)],
        dtype=np.float64,
    )
    up_dir = np.array([math.sin(up_tilt) * math.sin(base_yaw), -math.sin(up_tilt) * math.cos(base_yaw), math.cos(up_tilt)])
    r_rot = hand_rotation(approach, up_dir)

    grasp_center = np.array([bx, by, TABLE_Z + HB + cfg.nominal_right_grasp_z_local], dtype=np.float64)

    if substage_id == 0:
        # Pre-grasp approach in a small section around the bottle
        backoff = rng.uniform(0.035, 0.105)
        lateral = rng.uniform(-0.055, 0.055)
        dz = rng.uniform(-0.006, 0.065)
        r_pos = grasp_center - backoff * r_rot[:, 2] + lateral * r_rot[:, 1] + np.array([0.0, 0.0, dz])
        r_pos[2] = max(r_pos[2], TABLE_Z + 0.034)
        rf = float(rng.uniform(0.040, FINGER_HI))
        rf_target = rf
        right_holding = False
    elif substage_id == 1:
        # Enveloping / closing around the bottle body (straddling from shallow to deep inside open jaws)
        backoff = rng.uniform(-0.020, 0.018)
        lateral = rng.uniform(-0.006, 0.006)
        dz = rng.uniform(-0.008, 0.014)
        r_pos = grasp_center - backoff * r_rot[:, 2] + lateral * r_rot[:, 1] + np.array([0.0, 0.0, dz])
        r_pos[2] = max(r_pos[2], TABLE_Z + 0.034)
        rf = float(rng.uniform(0.034, 0.047))
        rf_target = rf
        right_holding = False
    else:
        # Grasped on the table, seated inside the right jaws (matching grasped depth distribution)
        depth_offset = rng.uniform(cfg.in_gripper_depth_min, cfg.in_gripper_depth_max)
        dz = rng.uniform(-0.008, 0.012)
        # Push TCP forward by -depth_offset so the bottle center sits deeper inside the gripper
        r_pos = grasp_center - depth_offset * r_rot[:, 2] + np.array([0.0, 0.0, dz])
        r_pos[2] = max(r_pos[2], TABLE_Z + 0.034)
        dz_past_pad = max(0.0, -0.011 - depth_offset)
        r_chord = math.sqrt(max(1e-6, GLASS_R**2 - dz_past_pad**2))
        rf = float(np.clip(r_chord + STAGE2_PAD_OFFSET, FINGER_LO + 0.005, FINGER_HI))
        rf_target = max(FINGER_LO, rf - cfg.hold_squeeze_offset_m)
        right_holding = True

    q_r, pe, re = ik.solve("right", r_pos, r_rot, SEED_R_TABLE)
    if pe > 0.001 or re > 0.5:
        return None

    q16 = np.concatenate([HOME_ARM, [HOME_FINGER], q_r, [rf]])
    target16 = np.concatenate([HOME_ARM, [HOME_FINGER], q_r, [rf_target]])
    q18 = q16_to_q18(q16)

    if not ik.check_clearances(
        q18,
        bottle_pos,
        bottle_quat,
        cap_pos,
        left_near_object_ok=False,
        right_near_object_ok=right_holding,
        cfg=cfg,
    ):
        return None

    return _make_candidate(
        family_id=0,
        substage_id=substage_id,
        q16=q16,
        target16=target16,
        bottle_pos=bottle_pos,
        bottle_quat=bottle_quat,
        progress=0.0,
        traj_s_right=math.nan,
        traj_s_left=0.0,
        left_holding=False,
        right_holding=right_holding,
    )


def _sample_grasped_candidate(
    ik: OpenArmIK, traj: TransportTrajectory, rng: np.random.Generator, cfg: ResetBankConfig
) -> dict[str, Any] | None:
    """Sample one `grasped` candidate along the bimanual transport trajectory with perturbations."""
    s_r = float(rng.uniform(0.0, 1.0))
    s_l = float(rng.uniform(0.0, 1.0))

    noise_r = np.asarray(cfg.grasped_right_joint_noise_rad, dtype=np.float64)
    noise_l = np.asarray(cfg.grasped_left_joint_noise_rad, dtype=np.float64)

    q_r = np.clip(traj.right_q(s_r) + rng.uniform(-noise_r, noise_r), LO_R + 0.005, HI_R - 0.005)
    q_l = np.clip(traj.left_q(s_l) + rng.uniform(-noise_l, noise_l), LO_L + 0.005, HI_L - 0.005)
    lf = float(rng.uniform(0.036, FINGER_HI))

    r_tcp_pos, r_tcp_rot = ik.tcp_pose("right", q_r)
    bottle_pos, bottle_quat, rf = sample_bottle_in_right_gripper(r_tcp_pos, r_tcp_rot, rng, cfg)

    # Keep bottle upright within tilt budget and clear of table
    if float(bottle_tilt_deg(bottle_quat)) > cfg.max_tilt_deg - 3.0:
        return None
    if bottle_lowest_rim_z(bottle_pos, bottle_quat) < TABLE_Z + 0.003:
        return None

    cap_pos, _, _ = engaged_cap_pose(bottle_pos, bottle_quat, 0.0)
    rf_target = max(FINGER_LO, rf - cfg.hold_squeeze_offset_m)
    q16 = np.concatenate([q_l, [lf], q_r, [rf]])
    target16 = np.concatenate([q_l, [lf], q_r, [rf_target]])
    q18 = q16_to_q18(q16)

    if not ik.check_clearances(
        q18,
        bottle_pos,
        bottle_quat,
        cap_pos,
        left_near_object_ok=False,
        right_near_object_ok=True,
        cfg=cfg,
    ):
        return None

    return _make_candidate(
        family_id=1,
        substage_id=0,
        q16=q16,
        target16=target16,
        bottle_pos=bottle_pos,
        bottle_quat=bottle_quat,
        progress=0.0,
        traj_s_right=s_r,
        traj_s_left=s_l,
        left_holding=False,
        right_holding=True,
    )


def _sample_unscrew_candidate(
    ik: OpenArmIK,
    traj: TransportTrajectory,
    rng: np.random.Generator,
    cfg: ResetBankConfig,
    left_holding: bool,
) -> dict[str, Any] | None:
    """Sample one `unscrew-progress` candidate near the torso unscrew pose."""
    u_pos = np.asarray(cfg.unscrew_bottle_pos, dtype=np.float64)
    pos_noise = np.asarray(cfg.unscrew_right_pos_noise_m, dtype=np.float64)
    mid_depth = 0.5 * (cfg.in_gripper_depth_min + cfg.in_gripper_depth_max)

    # Small perturbation to right-hand unscrew orientation
    base_r_yaw = math.atan2(0.85, 0.52)
    r_yaw = base_r_yaw + math.radians(rng.uniform(-cfg.unscrew_right_yaw_noise_deg, cfg.unscrew_right_yaw_noise_deg))
    r_pitch = math.radians(rng.uniform(-cfg.unscrew_right_tilt_noise_deg, cfg.unscrew_right_tilt_noise_deg)) - 0.05
    r_approach = np.array(
        [math.cos(r_yaw) * math.cos(r_pitch), math.sin(r_yaw) * math.cos(r_pitch), math.sin(r_pitch)],
        dtype=np.float64,
    )
    r_roll = math.radians(rng.uniform(-cfg.unscrew_right_tilt_noise_deg, cfg.unscrew_right_tilt_noise_deg))
    r_up = np.array([math.sin(r_roll) * math.sin(r_yaw), -math.sin(r_roll) * math.cos(r_yaw), math.cos(r_roll)])
    r_rot_target = hand_rotation(r_approach, r_up)
    r_tcp_target = (
        u_pos
        + np.array([0.0, 0.0, cfg.nominal_right_grasp_z_local])
        - mid_depth * r_rot_target[:, 2]
        + rng.uniform(-pos_noise, pos_noise)
    )

    q_r, r_pe, r_re = ik.solve("right", r_tcp_target, r_rot_target, traj.q_right_unscrew)
    if r_pe > 0.001 or r_re > 0.5:
        return None

    r_tcp_pos, r_tcp_rot = ik.tcp_pose("right", q_r)
    bottle_pos, bottle_quat, rf = sample_bottle_in_right_gripper(r_tcp_pos, r_tcp_rot, rng, cfg)
    if float(bottle_tilt_deg(bottle_quat)) > cfg.max_tilt_deg - 3.0:
        return None
    if bottle_lowest_rim_z(bottle_pos, bottle_quat) < TABLE_Z + 0.020:
        return None

    progress = float(rng.uniform(cfg.unscrew_progress_min, cfg.unscrew_progress_max))
    cap_pos, cap_quat, _ = engaged_cap_pose(bottle_pos, bottle_quat, progress)
    bottle_z = Rotation.from_quat(bottle_quat).as_matrix()[:, 2]

    # Left hand near cap: approach roughly along [0.70, -0.71, 0] with yaw variation for turning strokes
    base_l_yaw = math.atan2(-0.71, 0.70)
    if left_holding:
        l_yaw = base_l_yaw + math.radians(rng.uniform(-22.0, 22.0))
        l_pitch = math.radians(rng.uniform(-4.0, 4.0))
        l_approach = np.array(
            [math.cos(l_yaw) * math.cos(l_pitch), math.sin(l_yaw) * math.cos(l_pitch), math.sin(l_pitch)],
            dtype=np.float64,
        )
        # Align left +X closely with actual cap axis (bottle_z) for clean symmetric pad grip
        l_rot_target = hand_rotation(l_approach, bottle_z)
        axial_off = rng.uniform(-0.0025, 0.0025)
        depth_l = rng.uniform(cfg.left_cap_depth_min, cfg.left_cap_depth_max)
        l_tcp_target = cap_pos + axial_off * bottle_z - depth_l * l_rot_target[:, 2]
        dz_past_pad = max(0.0, -0.011 - depth_l)
        r_chord = math.sqrt(max(1e-6, CAP_R**2 - dz_past_pad**2))
        lf = float(np.clip(r_chord + STAGE2_PAD_OFFSET, FINGER_LO + 0.005, FINGER_HI))
        lf_target = max(FINGER_LO, lf - cfg.hold_squeeze_offset_m)
    else:
        l_yaw = base_l_yaw + math.radians(rng.uniform(-28.0, 28.0))
        l_pitch = math.radians(rng.uniform(-8.0, 8.0))
        l_approach = np.array(
            [math.cos(l_yaw) * math.cos(l_pitch), math.sin(l_yaw) * math.cos(l_pitch), math.sin(l_pitch)],
            dtype=np.float64,
        )
        l_rot_target = hand_rotation(l_approach, bottle_z)
        # Either hovering around/above the cap or straddling the cap with open fingers (re-grasp phase)
        if rng.random() < 0.5:
            backoff = rng.uniform(-0.005, 0.020)
            lateral = rng.uniform(-0.006, 0.006)
            dz = rng.uniform(-0.003, 0.015)
            lf = float(rng.uniform(0.036, FINGER_HI))
        else:
            backoff = rng.uniform(0.015, 0.045)
            lateral = rng.uniform(-0.025, 0.025)
            dz = rng.uniform(-0.005, 0.030)
            lf = float(rng.uniform(0.034, FINGER_HI))
        l_tcp_target = cap_pos - backoff * l_rot_target[:, 2] + lateral * l_rot_target[:, 1] + dz * bottle_z
        lf_target = lf

    q_l, l_pe, l_re = ik.solve("left", l_tcp_target, l_rot_target, traj.q_left_ready)
    if l_pe > 0.001 or l_re > 0.5:
        q_l, l_pe, l_re = ik.solve("left", l_tcp_target, l_rot_target, SEED_L_UNSCREW)
    if l_pe > 0.001 or l_re > 0.5:
        return None

    rf_target = max(FINGER_LO, rf - cfg.hold_squeeze_offset_m)
    q16 = np.concatenate([q_l, [lf], q_r, [rf]])
    target16 = np.concatenate([q_l, [lf_target], q_r, [rf_target]])
    q18 = q16_to_q18(q16)

    if not ik.check_clearances(
        q18,
        bottle_pos,
        bottle_quat,
        cap_pos,
        left_near_object_ok=left_holding,
        right_near_object_ok=True,
        cfg=cfg,
    ):
        return None

    return _make_candidate(
        family_id=2,
        substage_id=1 if left_holding else 0,
        q16=q16,
        target16=target16,
        bottle_pos=bottle_pos,
        bottle_quat=bottle_quat,
        progress=progress,
        traj_s_right=1.0,
        traj_s_left=1.0,
        left_holding=left_holding,
        right_holding=True,
    )


# ---------------------------------------------------------------------------
# Batched GPU FastSim Stage 2 MIT settling & validation
# ---------------------------------------------------------------------------


def _pack_candidates(candidates: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    n = len(candidates)
    q16 = np.stack([c["q16"] for c in candidates], axis=0).astype(np.float32)
    target16 = np.stack([c["target16"] for c in candidates], axis=0).astype(np.float32)
    bottle_pos = np.stack([c["bottle_pos"] for c in candidates], axis=0).astype(np.float32)
    bottle_quat = np.stack([c["bottle_quat"] for c in candidates], axis=0).astype(np.float32)
    cap_pos = np.stack([c["cap_pos"] for c in candidates], axis=0).astype(np.float32)
    cap_quat = np.stack([c["cap_quat"] for c in candidates], axis=0).astype(np.float32)
    progress = np.array([c["progress"] for c in candidates], dtype=np.float32)
    thread = np.zeros((n, 3), dtype=np.float32)
    thread[:, 0] = np.array([c["angle"] for c in candidates], dtype=np.float32)
    return {
        "family_id": np.array([c["family_id"] for c in candidates], dtype=np.int32),
        "substage_id": np.array([c["substage_id"] for c in candidates], dtype=np.int32),
        "q16": q16,
        "q": q16_to_q18(q16).astype(np.float32),
        "target": target16,
        "bottle_pose": np.concatenate([bottle_pos, bottle_quat], axis=1).astype(np.float32),
        "cap_pose": np.concatenate([cap_pos, cap_quat], axis=1).astype(np.float32),
        "thread": thread,
        "cap_unscrew_progress": progress,
        "traj_s_right": np.array([c["traj_s_right"] for c in candidates], dtype=np.float32),
        "traj_s_left": np.array([c["traj_s_left"] for c in candidates], dtype=np.float32),
        "left_holding": np.array([c["left_holding"] for c in candidates], dtype=bool),
        "right_holding": np.array([c["right_holding"] for c in candidates], dtype=bool),
    }


def validate_and_settle_batch(
    candidates: list[dict[str, Any]],
    cfg: ResetBankConfig,
    *,
    lib_path: str | Path | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Settle holding contacts in FastSim Stage 2 MIT, then verify the exact saved zero-velocity state."""
    if not candidates:
        raise ValueError("empty candidate list")
    batch = _pack_candidates(candidates)
    n = len(candidates)
    zeros18 = np.zeros((n, 18), dtype=np.float32)
    zeros6 = np.zeros((n, 6), dtype=np.float32)

    with FastSim(n, dt=cfg.dt, stage=STAGE_2, mode=MIT, lib_path=lib_path) as sim:
        # Phase 1: brief settle for holding grasps (grasped & unscrew-progress)
        # For `init`, keep exact vertical table pose & arm posture without modifying geometry.
        sim.set_state(
            q=batch["q"],
            qd=zeros18,
            filtered_qd=zeros18,
            target=batch["target"],
            kp=DEFAULT_KP,
            kd=DEFAULT_KD,
            bottle_pose=batch["bottle_pose"],
            cap_pose=batch["cap_pose"],
            bottle_vel=zeros6,
            cap_vel=zeros6,
            thread=batch["thread"],
        )
        if cfg.settle_ticks > 0:
            sim.step(steps=cfg.settle_ticks)
            settled = sim.get_state(["q", "bottle_pose", "cap_pose", "thread"])
            non_init = batch["family_id"] != 0
            # Adopt settled joint & bottle poses for non-init states so contacts start seated on tick 1
            for idx in np.flatnonzero(non_init):
                bp = settled["bottle_pose"][idx].astype(np.float64)
                bq = bp[3:7]
                bq_norm = np.linalg.norm(bq)
                if not np.isfinite(bp).all() or bq_norm < 1e-6:
                    continue
                bq = bq / bq_norm
                if bq[3] < 0.0:
                    bq = -bq
                # Re-align cap pose analytically to the original sampled progress
                prog = float(batch["cap_unscrew_progress"][idx])
                cp, cq, angle = engaged_cap_pose(bp[:3], bq, prog)
                sq = settled["q"][idx].astype(np.float32)
                sq[8] = sq[7]
                sq[17] = sq[16]
                batch["q"][idx] = sq
                batch["q16"][idx] = q18_to_q16(sq)
                # Keep arm PD targets aligned with settled arm joints, keep holding finger squeeze
                new_target = batch["q16"][idx].copy()
                if batch["right_holding"][idx]:
                    new_target[15] = max(FINGER_LO, float(new_target[15]) - cfg.hold_squeeze_offset_m)
                if batch["left_holding"][idx]:
                    new_target[7] = max(FINGER_LO, float(new_target[7]) - cfg.hold_squeeze_offset_m)
                batch["target"][idx] = new_target
                batch["bottle_pose"][idx] = np.concatenate([bp[:3], bq]).astype(np.float32)
                batch["cap_pose"][idx] = np.concatenate([cp, cq]).astype(np.float32)
                batch["thread"][idx] = np.array([angle, 0.0, 0.0], dtype=np.float32)

        # Phase 2: reload the EXACT saved zero-velocity state and verify stability over verify_ticks
        sim.set_state(
            q=batch["q"],
            qd=zeros18,
            filtered_qd=zeros18,
            target=batch["target"],
            kp=DEFAULT_KP,
            kd=DEFAULT_KD,
            bottle_pose=batch["bottle_pose"],
            cap_pose=batch["cap_pose"],
            bottle_vel=zeros6,
            cap_vel=zeros6,
            thread=batch["thread"],
        )

        max_pen = np.zeros(n, dtype=np.float32)
        max_force = np.zeros(n, dtype=np.float32)
        max_tilt = np.zeros(n, dtype=np.float32)
        ever_detached = np.zeros(n, dtype=bool)
        ever_nonfinite = np.zeros(n, dtype=bool)
        right_loaded_all = np.ones(n, dtype=bool)
        left_loaded_all = np.ones(n, dtype=bool)
        right_unwanted_contact = np.zeros(n, dtype=bool)
        left_unwanted_contact = np.zeros(n, dtype=bool)
        right_touched_cap = np.zeros(n, dtype=bool)
        left_touched_glass = np.zeros(n, dtype=bool)

        for tick in range(cfg.verify_ticks):
            sim.step(steps=1)
            st = sim.get_state(["bottle_pose", "cap_pose", "forces", "diagnostics", "thread", "q"])
            bp = st["bottle_pose"]
            cp = st["cap_pose"]
            f = st["forces"]
            d = st["diagnostics"]
            th = st["thread"]
            q_now = st["q"]

            finite = (
                np.isfinite(bp).all(axis=1)
                & np.isfinite(cp).all(axis=1)
                & np.isfinite(f).all(axis=1)
                & np.isfinite(d).all(axis=1)
                & np.isfinite(q_now).all(axis=1)
            )
            ever_nonfinite |= ~finite
            max_pen = np.maximum(max_pen, np.where(finite, d[:, 0], np.inf))
            max_force = np.maximum(max_force, np.where(finite, np.maximum(d[:, 1], f.max(axis=1)), np.inf))
            tilt = bottle_tilt_deg(bp[:, 3:7]).astype(np.float32)
            max_tilt = np.maximum(max_tilt, np.where(finite, tilt, 180.0))
            ever_detached |= th[:, 2] > 0.5

            # Force layout (src/sim/contacts.cuh):
            #   left:  f[0]=f0_glass, f[1]=f0_cap, f[2]=f1_glass, f[3]=f1_cap
            #   right: f[4]=f0_glass, f[5]=f0_cap, f[6]=f1_glass, f[7]=f1_cap
            r_loaded = (f[:, 4] >= cfg.min_load_force_n) & (f[:, 6] >= cfg.min_load_force_n)
            l_loaded = (f[:, 1] >= cfg.min_load_force_n) & (f[:, 3] >= cfg.min_load_force_n)
            right_loaded_all &= r_loaded
            left_loaded_all &= l_loaded

            right_touched_cap |= (f[:, 5] > 0.05) | (f[:, 7] > 0.05)
            left_touched_glass |= (f[:, 0] > 0.05) | (f[:, 2] > 0.05)
            right_unwanted_contact |= (f[:, 4:8].max(axis=1) > 0.05)
            left_unwanted_contact |= (f[:, 0:4].max(axis=1) > 0.05)

            # Check initial bottle drift isn't dropping out of hand on final tick
            if tick == cfg.verify_ticks - 1:
                final_r_loaded = r_loaded
                final_l_loaded = l_loaded
                final_drift = np.linalg.norm(bp[:, :3] - batch["bottle_pose"][:, :3], axis=1)

    is_init = batch["family_id"] == 0
    tilt_limit = np.where(is_init, cfg.max_init_tilt_deg, cfg.max_tilt_deg)
    rh = batch["right_holding"]
    lh = batch["left_holding"]

    # Check table clearance of final saved bottle pose for non-init states
    saved_rim_z = np.array(
        [bottle_lowest_rim_z(batch["bottle_pose"][i, :3], batch["bottle_pose"][i, 3:7]) for i in range(n)],
        dtype=np.float32,
    )
    table_ok = is_init | (saved_rim_z >= TABLE_Z - 0.0005)

    valid = (
        ~ever_nonfinite
        & ~ever_detached
        & table_ok
        & (max_pen <= cfg.max_penetration_m)
        & (max_force <= cfg.max_peak_force_n)
        & (max_tilt <= tilt_limit)
        & (final_drift <= 0.020)
        # Right hand expectations
        & np.where(rh, right_loaded_all & final_r_loaded & ~right_touched_cap, ~right_unwanted_contact)
        # Left hand expectations
        & np.where(lh, left_loaded_all & final_l_loaded & ~left_touched_glass, ~left_unwanted_contact)
    )

    batch["verify_penetration_m"] = max_pen.astype(np.float32)
    batch["verify_peak_force_n"] = max_force.astype(np.float32)
    batch["verify_tilt_deg"] = max_tilt.astype(np.float32)
    batch["verify_right_loaded"] = (right_loaded_all & final_r_loaded).astype(bool)
    batch["verify_left_loaded"] = (left_loaded_all & final_l_loaded).astype(bool)
    return batch, valid


# ---------------------------------------------------------------------------
# ResetBank container (save / load / sample / apply to FastSim)
# ---------------------------------------------------------------------------


@dataclass
class ResetBank:
    """Validated collection of reset states spanning init, grasped, and unscrew-progress."""

    # Identifiers
    family_id: np.ndarray  # (N,) int32 -> index into FAMILIES
    substage_id: np.ndarray  # (N,) int32

    # Four core reset variables
    bottle_position: np.ndarray  # (N, 3) float32
    bottle_orientation: np.ndarray  # (N, 4) float32 xyzw
    cap_unscrew_progress: np.ndarray  # (N,) float32 in [0, 1)
    arm_joint_and_gripper_positions: np.ndarray  # (N, 16) float32

    # Ready-to-load simulator state
    q: np.ndarray  # (N, 18) float32
    target: np.ndarray  # (N, 16) float32
    bottle_pose: np.ndarray  # (N, 7) float32
    cap_pose: np.ndarray  # (N, 7) float32
    thread: np.ndarray  # (N, 3) float32

    # Sampling & validation metadata per entry
    traj_s_right: np.ndarray  # (N,) float32
    traj_s_left: np.ndarray  # (N,) float32
    left_holding: np.ndarray  # (N,) bool
    right_holding: np.ndarray  # (N,) bool
    verify_penetration_m: np.ndarray  # (N,) float32
    verify_peak_force_n: np.ndarray  # (N,) float32
    verify_tilt_deg: np.ndarray  # (N,) float32
    verify_right_loaded: np.ndarray  # (N,) bool
    verify_left_loaded: np.ndarray  # (N,) bool

    metadata: dict[str, Any]

    def __len__(self) -> int:
        return int(self.family_id.shape[0])

    @classmethod
    def from_arrays(cls, arrays: dict[str, np.ndarray], metadata: dict[str, Any]) -> ResetBank:
        return cls(
            family_id=arrays["family_id"].astype(np.int32),
            substage_id=arrays["substage_id"].astype(np.int32),
            bottle_position=arrays["bottle_pose"][:, :3].astype(np.float32),
            bottle_orientation=arrays["bottle_pose"][:, 3:7].astype(np.float32),
            cap_unscrew_progress=arrays["cap_unscrew_progress"].astype(np.float32),
            arm_joint_and_gripper_positions=arrays["q16"].astype(np.float32),
            q=arrays["q"].astype(np.float32),
            target=arrays["target"].astype(np.float32),
            bottle_pose=arrays["bottle_pose"].astype(np.float32),
            cap_pose=arrays["cap_pose"].astype(np.float32),
            thread=arrays["thread"].astype(np.float32),
            traj_s_right=arrays["traj_s_right"].astype(np.float32),
            traj_s_left=arrays["traj_s_left"].astype(np.float32),
            left_holding=arrays["left_holding"].astype(bool),
            right_holding=arrays["right_holding"].astype(bool),
            verify_penetration_m=arrays["verify_penetration_m"].astype(np.float32),
            verify_peak_force_n=arrays["verify_peak_force_n"].astype(np.float32),
            verify_tilt_deg=arrays["verify_tilt_deg"].astype(np.float32),
            verify_right_loaded=arrays["verify_right_loaded"].astype(bool),
            verify_left_loaded=arrays["verify_left_loaded"].astype(bool),
            metadata=metadata,
        )

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            family_names=np.array(FAMILIES),
            family_id=self.family_id,
            substage_id=self.substage_id,
            bottle_position=self.bottle_position,
            bottle_orientation=self.bottle_orientation,
            cap_unscrew_progress=self.cap_unscrew_progress,
            arm_joint_and_gripper_positions=self.arm_joint_and_gripper_positions,
            q=self.q,
            target=self.target,
            bottle_pose=self.bottle_pose,
            cap_pose=self.cap_pose,
            thread=self.thread,
            traj_s_right=self.traj_s_right,
            traj_s_left=self.traj_s_left,
            left_holding=self.left_holding,
            right_holding=self.right_holding,
            verify_penetration_m=self.verify_penetration_m,
            verify_peak_force_n=self.verify_peak_force_n,
            verify_tilt_deg=self.verify_tilt_deg,
            verify_right_loaded=self.verify_right_loaded,
            verify_left_loaded=self.verify_left_loaded,
            metadata_json=np.array(json.dumps(self.metadata, allow_nan=False)),
        )
        return out

    @classmethod
    def load(cls, path: str | Path) -> ResetBank:
        with np.load(Path(path), allow_pickle=False) as d:
            metadata = json.loads(str(d["metadata_json"]))
            return cls(
                family_id=d["family_id"].astype(np.int32),
                substage_id=d["substage_id"].astype(np.int32),
                bottle_position=d["bottle_position"].astype(np.float32),
                bottle_orientation=d["bottle_orientation"].astype(np.float32),
                cap_unscrew_progress=d["cap_unscrew_progress"].astype(np.float32),
                arm_joint_and_gripper_positions=d["arm_joint_and_gripper_positions"].astype(np.float32),
                q=d["q"].astype(np.float32),
                target=d["target"].astype(np.float32),
                bottle_pose=d["bottle_pose"].astype(np.float32),
                cap_pose=d["cap_pose"].astype(np.float32),
                thread=d["thread"].astype(np.float32),
                traj_s_right=d["traj_s_right"].astype(np.float32),
                traj_s_left=d["traj_s_left"].astype(np.float32),
                left_holding=d["left_holding"].astype(bool),
                right_holding=d["right_holding"].astype(bool),
                verify_penetration_m=d["verify_penetration_m"].astype(np.float32),
                verify_peak_force_n=d["verify_peak_force_n"].astype(np.float32),
                verify_tilt_deg=d["verify_tilt_deg"].astype(np.float32),
                verify_right_loaded=d["verify_right_loaded"].astype(bool),
                verify_left_loaded=d["verify_left_loaded"].astype(bool),
                metadata=metadata,
            )

    def family_indices(self, family: str | int) -> np.ndarray:
        fid = FAMILIES.index(family) if isinstance(family, str) else int(family)
        return np.flatnonzero(self.family_id == fid)

    def sample_indices(
        self,
        n: int,
        *,
        families: tuple[str, ...] | list[str] | None = None,
        weights: list[float] | np.ndarray | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Draw n indices from the selected reset families (uniform or weighted by family)."""
        rng = np.random.default_rng() if rng is None else rng
        fams = FAMILIES if families is None else tuple(families)
        pools = [self.family_indices(f) for f in fams]
        if any(len(p) == 0 for p in pools):
            raise ValueError("requested family has zero entries in reset bank")
        if weights is None:
            p_fam = np.full(len(pools), 1.0 / len(pools), dtype=np.float64)
        else:
            p_fam = np.asarray(weights, dtype=np.float64)
            p_fam = p_fam / p_fam.sum()
        chosen_fam = rng.choice(len(pools), size=n, p=p_fam)
        out = np.empty(n, dtype=np.int64)
        for k, pool in enumerate(pools):
            mask = chosen_fam == k
            count = int(mask.sum())
            if count:
                out[mask] = rng.choice(pool, size=count, replace=True)
        return out

    def apply_to_fast_sim(
        self,
        sim: FastSim,
        indices: np.ndarray,
        *,
        kp: np.ndarray | None = None,
        kd: np.ndarray | None = None,
    ) -> None:
        """Load selected reset bank entries into a FastSim batch with zero velocities."""
        idx = np.asarray(indices, dtype=np.int64)
        if idx.shape != (sim.num_envs,):
            raise ValueError(f"expected {sim.num_envs} indices, got {idx.shape}")
        n = sim.num_envs
        sim.set_state(
            q=self.q[idx],
            qd=np.zeros((n, 18), dtype=np.float32),
            filtered_qd=np.zeros((n, 18), dtype=np.float32),
            target=self.target[idx],
            target_qd=np.zeros((n, 16), dtype=np.float32),
            effort=np.zeros((n, 16), dtype=np.float32),
            kp=DEFAULT_KP if kp is None else kp,
            kd=DEFAULT_KD if kd is None else kd,
            bottle_pose=self.bottle_pose[idx],
            cap_pose=self.cap_pose[idx],
            bottle_vel=np.zeros((n, 6), dtype=np.float32),
            cap_vel=np.zeros((n, 6), dtype=np.float32),
            thread=self.thread[idx],
        )

    def summary(self) -> dict[str, Any]:
        """Compute concise per-family coverage and physics-validation statistics."""
        out: dict[str, Any] = {"total": len(self), "families": {}}
        for fid, name in enumerate(FAMILIES):
            mask = self.family_id == fid
            count = int(mask.sum())
            if count == 0:
                out["families"][name] = {"count": 0}
                continue
            bp = self.bottle_position[mask]
            tilt = bottle_tilt_deg(self.bottle_orientation[mask])
            prog = self.cap_unscrew_progress[mask]
            q16 = self.arm_joint_and_gripper_positions[mask]
            fam_info: dict[str, Any] = {
                "count": count,
                "bottle_pos_min_m": bp.min(axis=0).round(5).tolist(),
                "bottle_pos_max_m": bp.max(axis=0).round(5).tolist(),
                "bottle_tilt_deg_min_max": [float(tilt.min()), float(tilt.max())],
                "cap_unscrew_progress_min_max": [float(prog.min()), float(prog.max())],
                "left_finger_mm_min_max": [float(q16[:, 7].min() * 1000), float(q16[:, 7].max() * 1000)],
                "right_finger_mm_min_max": [float(q16[:, 15].min() * 1000), float(q16[:, 15].max() * 1000)],
                "right_holding_fraction": float(self.right_holding[mask].mean()),
                "left_holding_fraction": float(self.left_holding[mask].mean()),
                "verify_right_loaded_fraction": float(self.verify_right_loaded[mask].mean()),
                "verify_left_loaded_fraction": float(self.verify_left_loaded[mask].mean()),
                "verify_max_penetration_mm": float(self.verify_penetration_m[mask].max() * 1000),
                "verify_max_peak_force_n": float(self.verify_peak_force_n[mask].max()),
                "verify_max_tilt_deg": float(self.verify_tilt_deg[mask].max()),
            }
            if name == "init":
                subs = self.substage_id[mask]
                fam_info["substages"] = {
                    sub_name: int((subs == sid).sum()) for sid, sub_name in enumerate(INIT_SUBSTAGES)
                }
            elif name == "grasped":
                fam_info["traj_s_right_min_max"] = [
                    float(self.traj_s_right[mask].min()),
                    float(self.traj_s_right[mask].max()),
                ]
                fam_info["traj_s_left_min_max"] = [
                    float(self.traj_s_left[mask].min()),
                    float(self.traj_s_left[mask].max()),
                ]
            elif name == "unscrew-progress":
                subs = self.substage_id[mask]
                fam_info["substages"] = {
                    sub_name: int((subs == sid).sum()) for sid, sub_name in enumerate(UNSCREW_SUBSTAGES)
                }
            out["families"][name] = fam_info
        return out


# ---------------------------------------------------------------------------
# End-to-end builder
# ---------------------------------------------------------------------------


def build_reset_bank(
    cfg: ResetBankConfig | None = None,
    *,
    lib_path: str | Path | None = None,
    verbose: bool = True,
) -> ResetBank:
    """Generate and physics-validate the configured reset families and init substages."""
    cfg = ResetBankConfig() if cfg is None else cfg
    rng = np.random.default_rng(cfg.seed)
    ik = OpenArmIK()
    traj = TransportTrajectory(ik, cfg)

    attempts_by_family: dict[str, int] = {f: 0 for f in FAMILIES}
    phys_tested_by_family: dict[str, int] = {f: 0 for f in FAMILIES}

    def collect_family(name: str, target_count: int) -> dict[str, np.ndarray]:
        if target_count <= 0:
            return {}
        if name == "init":
            selected_ids = [sid for sid, substage in enumerate(INIT_SUBSTAGES) if substage in cfg.init_substages]
            quota, extra = divmod(target_count, len(selected_ids))
            sub_quotas = [0] * len(INIT_SUBSTAGES)
            for rank, sid in enumerate(selected_ids):
                sub_quotas[sid] = quota + int(rank < extra)
        elif name == "unscrew-progress":
            hold_n = int(round(target_count * cfg.unscrew_left_holding_prob))
            sub_quotas = [target_count - hold_n, hold_n]
        else:
            sub_quotas = [target_count]

        sub_chunks: list[list[dict[str, np.ndarray]]] = [[] for _ in sub_quotas]
        sub_totals = [0 for _ in sub_quotas]
        max_rounds = 40
        for round_idx in range(max_rounds):
            rem_list = [q - t for q, t in zip(sub_quotas, sub_totals)]
            if sum(rem_list) <= 0:
                break
            cands: list[dict[str, Any]] = []
            for sid, rem in enumerate(rem_list):
                if rem <= 0:
                    continue
                want = max(rem + 16, int(math.ceil(rem * 1.35)))
                max_tries = want * 20
                got = 0
                tries = 0
                while got < want and tries < max_tries:
                    tries += 1
                    attempts_by_family[name] += 1
                    if name == "init":
                        cand = _sample_init_candidate(ik, rng, cfg, sid)
                    elif name == "grasped":
                        cand = _sample_grasped_candidate(ik, traj, rng, cfg)
                    else:
                        cand = _sample_unscrew_candidate(ik, traj, rng, cfg, bool(sid == 1))
                    if cand is not None:
                        cands.append(cand)
                        got += 1
            if not cands:
                raise RuntimeError(f"No geometric candidates produced for family {name!r}")
            phys_tested_by_family[name] += len(cands)
            batch, valid_mask = validate_and_settle_batch(cands, cfg, lib_path=lib_path)
            good_idx = np.flatnonzero(valid_mask)
            for sid in range(len(sub_quotas)):
                rem = sub_quotas[sid] - sub_totals[sid]
                if rem <= 0:
                    continue
                sub_good = good_idx[batch["substage_id"][good_idx] == sid]
                if len(sub_good) > 0:
                    take = sub_good[:rem]
                    sub_chunks[sid].append({k: v[take] for k, v in batch.items()})
                    sub_totals[sid] += len(take)
            if verbose:
                print(
                    f"[{name}] round {round_idx + 1}: {len(good_idx)}/{len(cands)} passed physics "
                    f"(total {sum(sub_totals)}/{target_count}, substages={sub_totals})",
                    flush=True,
                )
        if sum(sub_totals) < target_count:
            raise RuntimeError(
                f"Only validated {sum(sub_totals)}/{target_count} states for family {name!r} (substages={sub_totals})"
            )
        all_chunks = [chunk for chunks in sub_chunks for chunk in chunks]
        keys = list(all_chunks[0].keys())
        merged_fam = {k: np.concatenate([chunk[k] for chunk in all_chunks], axis=0) for k in keys}
        # Deterministic shuffle within family so substages are interleaved cleanly
        perm = rng.permutation(target_count)
        return {k: v[perm] for k, v in merged_fam.items()}

    family_arrays: list[dict[str, np.ndarray]] = []
    for name, count in cfg.family_counts().items():
        if count > 0:
            family_arrays.append(collect_family(name, count))

    if not family_arrays:
        raise ValueError("Total reset bank count must be positive")

    keys = list(family_arrays[0].keys())
    merged = {k: np.concatenate([fa[k] for fa in family_arrays], axis=0) for k in keys}

    metadata = {
        "schema_version": 1,
        "families": list(FAMILIES),
        "init_substages": list(INIT_SUBSTAGES),
        "unscrew_substages": list(UNSCREW_SUBSTAGES),
        "provenance": PROVENANCE,
        "config": asdict(cfg),
        "generation_stats": {
            "geometric_attempts": attempts_by_family,
            "physics_candidates_tested": phys_tested_by_family,
            "right_transport_waypoints": traj.r_waypoints.round(6).tolist(),
            "left_transport_waypoints": traj.l_waypoints.round(6).tolist(),
        },
    }
    return ResetBank.from_arrays(merged, metadata)
