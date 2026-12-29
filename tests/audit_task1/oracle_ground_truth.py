"""Independent ground-truth asset parser and oracle constants for Task 1 audit.

All reference constants below were independently extracted directly from the
read-only PopVax workcell assets on ``ssh popdesk``:
- ``/home/devrajput/metamorphysics-assets/sim-workflows-testing/assets/robot/openarm_v1.urdf``
- ``/home/devrajput/metamorphysics-assets/sim-workflows-testing/.artifacts/photoreal-sim-env/robot/policy_collision.urdf``
- ``/home/devrajput/metamorphysics-assets/sim-workflows-testing/config/bottle.json``
- ``/home/devrajput/metamorphysics-assets/anvil-newstack/calibrations/gravity/anvil2.json``
- ``/home/devrajput/metamorphysics-assets/anvil-newstack/calibrations/joint_offsets.json``
- ``/home/devrajput/metamorphysics-assets/sim-workflows-testing/.artifacts/photoreal-sim-env/scene.json``

This module NEVER imports ``openarm_mmp.stock_env`` so the oracle remains
completely independent of Astra's implementation.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_ASSETS_ROOT = Path(
    os.environ.get("MMP_ASSETS_DIR", "/home/devrajput/metamorphysics-assets")
)

OPENARM_URDF_REL = Path("sim-workflows-testing/assets/robot/openarm_v1.urdf")
POLICY_COLLISION_URDF_REL = Path(
    "sim-workflows-testing/.artifacts/photoreal-sim-env/robot/policy_collision.urdf"
)
BOTTLE_JSON_REL = Path("sim-workflows-testing/config/bottle.json")
SCENE_JSON_REL = Path("sim-workflows-testing/.artifacts/photoreal-sim-env/scene.json")
ANVIL2_GRAVITY_REL = Path("anvil-newstack/calibrations/gravity/anvil2.json")
JOINT_OFFSETS_REL = Path("anvil-newstack/calibrations/joint_offsets.json")

# Independently computed SHA-256 digests from popdesk read-only assets.
EXPECTED_OPENARM_URDF_SHA256 = (
    "7cfbe079cd60326959fc1d6356d1c00f11e85f4d651a0b759f3212a8e093f39b"
)
EXPECTED_POLICY_COLLISION_URDF_SHA256 = (
    "f7d3113c0dc4ad7c3ee9341bd312d8983b9e38d432771215cc037e57bc521970"
)

# Canonical 16-DOF actuator order (SPEC.md & joint_offsets.json)
ACTUATOR_JOINT_ORDER: Tuple[str, ...] = (
    "left_joint_1",
    "left_joint_2",
    "left_joint_3",
    "left_joint_4",
    "left_joint_5",
    "left_joint_6",
    "left_joint_7",
    "left_finger_joint1",
    "right_joint_1",
    "right_joint_2",
    "right_joint_3",
    "right_joint_4",
    "right_joint_5",
    "right_joint_6",
    "right_joint_7",
    "right_finger_joint1",
)

MIMIC_JOINTS: Dict[str, Tuple[str, float, float]] = {
    # mimic_joint: (source_joint, multiplier, offset)
    "left_finger_joint2": ("left_finger_joint1", 1.0, 0.0),
    "right_finger_joint2": ("right_finger_joint1", 1.0, 0.0),
}

EXPECTED_LINK_COUNT = 30
EXPECTED_TOTAL_JOINT_COUNT = 29
EXPECTED_FIXED_JOINT_COUNT = 11
EXPECTED_MOVABLE_JOINT_COUNT = 18
EXPECTED_ACTUATED_JOINT_COUNT = 16
EXPECTED_MIMIC_JOINT_COUNT = 2

# Damiao MIT mode hardware wire limits (SPEC.md)
DAMIAO_KD_WIRE_MAX = 5.0   # N*m*s/rad: kd_eff = min(cmd_kd, 5.0)
DAMIAO_KP_WIRE_MAX = 500.0  # N*m/rad: kp_eff = min(cmd_kp, 500.0)
DAMIAO_VEL_LPF_LAG_S = 4.88e-3
DAMIAO_VEL_LPF_LAG_STD_S = 0.28e-3

# Calibrated gravity scales from anvil-newstack/calibrations/gravity/anvil2.json
EXPECTED_ANVIL2_GRAVITY_SCALES: Dict[str, Tuple[float, ...]] = {
    "left": (0.737, 1.0743, 0.7813, 0.7993, 0.8645, 0.7536, 0.6074),
    "right": (0.7462, 1.0753, 0.6925, 0.753, 0.8395, 0.7605, 0.5867),
}

# Active software joint offsets (12 hardware shifts burned into Damiao flash 2026-12-07)
EXPECTED_ACTIVE_JOINT_OFFSETS_RAD: Tuple[float, ...] = (0.0,) * 16

# DIN 168-1:1998-04 Table 1 GL45 100 mL bottle + user measurements (bottle.json)
EXPECTED_GL45_VERIFIED_SPECS: Dict[str, float] = {
    "outer_radius_m": 0.028,
    "glass_height_m": 0.100,
    "cap_radius_m": 0.027,
    "cap_height_m": 0.025,
    "closed_height_m": 0.105,
    "mass_kg": 0.115,
    "pitch_m": 0.004,
    "starts": 1.0,
    "neck_turns": 3.0,
    "release_lift_m": 0.012,  # 3 turns * 0.004 m/turn
    "release_angle_rad": 3.0 * 2.0 * math.pi,  # 6*pi rad
    "neck_major_diameter_m": 0.045,
    "neck_minor_diameter_m": 0.0423,
    "cap_major_diameter_m": 0.04515,
    "cap_minor_diameter_m": 0.04245,
}

# Known PopSim non-ground-truth leakage values that MUST NEVER appear as active specs
POPSIM_FORBIDDEN_LEAKAGE: Dict[str, Tuple[float, float]] = {
    # param_name: (popsim_wrong_value, abs_tol)
    "neck_turns": (3.75, 1e-3),
    "release_lift_m": (0.015, 5e-4),
    "release_angle_rad": (3.75 * 2.0 * math.pi, 1e-2),
    "mass_kg": (0.150, 2e-3),
}

# Unmeasured thread dynamics parameters that MUST be tagged `unverified_placeholder`
UNVERIFIED_PLACEHOLDER_THREAD_PARAMS: Dict[str, float] = {
    "breakaway_torque_Nm": 0.12,
    "running_torque_Nm": 0.004,
    "seal_release_angle_rad": 0.25,
    "damping_Nm_s_per_rad": 0.002,
    "thread_friction": 0.20,
}

ALLOWED_PROVENANCE_TAGS = frozenset(
    {
        "anvil2_sysid",
        "din_168_1",
        "openarm_v1_urdf",
        "dec9_calib",
        "unverified_placeholder",
    }
)

# Independently parsed table of all 18 movable joints from openarm_v1.urdf
EXPECTED_URDF_MOVABLE_JOINTS: Tuple[Dict[str, Any], ...] = (
    {"name": "left_joint_1", "type": "revolute", "parent": "left_link0", "child": "left_link1", "axis": (0.0, 0.0, 1.0), "lower": -2.4435, "upper": 2.4435, "effort": 40.0, "velocity": 2.5, "damping": 0.0, "friction": 0.541, "mimic_joint": None, "mimic_multiplier": None, "mimic_offset": None},
    {"name": "left_joint_2", "type": "revolute", "parent": "left_link1", "child": "left_link2", "axis": (-1.0, 0.0, 0.0), "lower": -3.3161, "upper": 0.1745, "effort": 40.0, "velocity": 2.5, "damping": 0.0, "friction": 0.541, "mimic_joint": None, "mimic_multiplier": None, "mimic_offset": None},
    {"name": "left_joint_3", "type": "revolute", "parent": "left_link2", "child": "left_link3", "axis": (0.0, 0.0, 1.0), "lower": -1.570796, "upper": 1.570796, "effort": 27.0, "velocity": 3.0, "damping": 0.0, "friction": 0.411, "mimic_joint": None, "mimic_multiplier": None, "mimic_offset": None},
    {"name": "left_joint_4", "type": "revolute", "parent": "left_link3", "child": "left_link4", "axis": (0.0, 1.0, 0.0), "lower": 0.0, "upper": 2.443461, "effort": 27.0, "velocity": 5.5, "damping": 0.0, "friction": 1.09, "mimic_joint": None, "mimic_multiplier": None, "mimic_offset": None},
    {"name": "left_joint_5", "type": "revolute", "parent": "left_link4", "child": "left_link5", "axis": (0.0, 0.0, 1.0), "lower": -1.570796, "upper": 1.570796, "effort": 7.0, "velocity": 15.0, "damping": 0.0, "friction": 0.125, "mimic_joint": None, "mimic_multiplier": None, "mimic_offset": None},
    {"name": "left_joint_6", "type": "revolute", "parent": "left_link5", "child": "left_link6", "axis": (1.0, 0.0, 0.0), "lower": -0.785398, "upper": 0.785398, "effort": 7.0, "velocity": 16.5, "damping": 0.0, "friction": 0.126, "mimic_joint": None, "mimic_multiplier": None, "mimic_offset": None},
    {"name": "left_joint_7", "type": "revolute", "parent": "left_link6", "child": "left_link7", "axis": (0.0, -1.0, 0.0), "lower": -1.570796, "upper": 1.570796, "effort": 7.0, "velocity": 16.5, "damping": 0.0, "friction": 0.0968, "mimic_joint": None, "mimic_multiplier": None, "mimic_offset": None},
    {"name": "right_joint_1", "type": "revolute", "parent": "right_link0", "child": "right_link1", "axis": (0.0, 0.0, 1.0), "lower": -2.4435, "upper": 2.4435, "effort": 40.0, "velocity": 2.5, "damping": 0.0, "friction": 0.491, "mimic_joint": None, "mimic_multiplier": None, "mimic_offset": None},
    {"name": "right_joint_2", "type": "revolute", "parent": "right_link1", "child": "right_link2", "axis": (-1.0, 0.0, 0.0), "lower": -0.1745, "upper": 3.3161, "effort": 40.0, "velocity": 2.5, "damping": 0.0, "friction": 0.54, "mimic_joint": None, "mimic_multiplier": None, "mimic_offset": None},
    {"name": "right_joint_3", "type": "revolute", "parent": "right_link2", "child": "right_link3", "axis": (0.0, 0.0, 1.0), "lower": -1.570796, "upper": 1.570796, "effort": 27.0, "velocity": 3.0, "damping": 0.0, "friction": 0.379, "mimic_joint": None, "mimic_multiplier": None, "mimic_offset": None},
    {"name": "right_joint_4", "type": "revolute", "parent": "right_link3", "child": "right_link4", "axis": (0.0, 1.0, 0.0), "lower": 0.0, "upper": 2.443461, "effort": 27.0, "velocity": 5.5, "damping": 0.0, "friction": 1.2, "mimic_joint": None, "mimic_multiplier": None, "mimic_offset": None},
    {"name": "right_joint_5", "type": "revolute", "parent": "right_link4", "child": "right_link5", "axis": (0.0, 0.0, 1.0), "lower": -1.570796, "upper": 1.570796, "effort": 7.0, "velocity": 15.0, "damping": 0.0, "friction": 0.109, "mimic_joint": None, "mimic_multiplier": None, "mimic_offset": None},
    {"name": "right_joint_6", "type": "revolute", "parent": "right_link5", "child": "right_link6", "axis": (1.0, 0.0, 0.0), "lower": -0.785398, "upper": 0.785398, "effort": 7.0, "velocity": 16.5, "damping": 0.0, "friction": 0.142, "mimic_joint": None, "mimic_multiplier": None, "mimic_offset": None},
    {"name": "right_joint_7", "type": "revolute", "parent": "right_link6", "child": "right_link7", "axis": (0.0, 1.0, 0.0), "lower": -1.570796, "upper": 1.570796, "effort": 7.0, "velocity": 16.5, "damping": 0.0, "friction": 0.119, "mimic_joint": None, "mimic_multiplier": None, "mimic_offset": None},
    {"name": "left_finger_joint1", "type": "prismatic", "parent": "left_hand", "child": "left_right_finger", "axis": (0.0, -1.0, 0.0), "lower": 0.0, "upper": 0.05, "effort": 10.0, "velocity": 1.0, "damping": 60.5, "friction": 9.26, "mimic_joint": None, "mimic_multiplier": None, "mimic_offset": None},
    {"name": "left_finger_joint2", "type": "prismatic", "parent": "left_hand", "child": "left_left_finger", "axis": (0.0, 1.0, 0.0), "lower": 0.0, "upper": 0.05, "effort": 10.0, "velocity": 1.0, "damping": 0.0, "friction": 0.0, "mimic_joint": "left_finger_joint1", "mimic_multiplier": 1.0, "mimic_offset": 0.0},
    {"name": "right_finger_joint1", "type": "prismatic", "parent": "right_hand", "child": "right_right_finger", "axis": (0.0, -1.0, 0.0), "lower": 0.0, "upper": 0.05, "effort": 10.0, "velocity": 1.0, "damping": 60.5, "friction": 9.26, "mimic_joint": None, "mimic_multiplier": None, "mimic_offset": None},
    {"name": "right_finger_joint2", "type": "prismatic", "parent": "right_hand", "child": "right_left_finger", "axis": (0.0, 1.0, 0.0), "lower": 0.0, "upper": 0.05, "effort": 10.0, "velocity": 1.0, "damping": 0.0, "friction": 0.0, "mimic_joint": "right_finger_joint1", "mimic_multiplier": 1.0, "mimic_offset": 0.0},
)

# Physical evaluation thresholds (SPEC.md)
EVAL_MIN_TURNS = 3.0
EVAL_MIN_AXIAL_LIFT_M = 0.012
EVAL_MIN_CLEARANCE_M = 0.010
EVAL_MAX_TILT_DEG = 30.0
EVAL_MIN_HOLD_DURATION_S = 0.5
EVAL_REQUIRED_REGIMES: Tuple[str, ...] = (
    "from_home",
    "pre_grasped_seated",
    "partially_unscrewed",
    "initially_detached",
)

# Physics audit tolerances
STATIONARY_DURATION_S = 5.0
STATIONARY_MAX_DRIFT_M = 1.0e-3
STATIONARY_MAX_TILT_DEG = 1.0
STATIONARY_MAX_INIT_PENETRATION_M = 5.0e-4
FREEFALL_DROP_HEIGHT_M = 0.25
FREEFALL_GRAVITY_M_S2 = 9.81
FREEFALL_BALLISTIC_TOL_M = 5.0e-3
FREEFALL_SETTLE_TOL_M = 2.0e-3
TIPPING_MIN_TILT_DEG = 45.0


@dataclass(frozen=True)
class ParsedUrdfJoint:
    name: str
    joint_type: str
    parent: str
    child: str
    axis: Tuple[float, float, float]
    lower: float
    upper: float
    effort: float
    velocity: float
    damping: float
    friction: float
    mimic_joint: Optional[str]
    mimic_multiplier: Optional[float]
    mimic_offset: Optional[float]


@dataclass(frozen=True)
class ParsedUrdf:
    path: Path
    sha256: str
    link_names: Tuple[str, ...]
    total_joint_count: int
    fixed_joint_names: Tuple[str, ...]
    movable_joints: Tuple[ParsedUrdfJoint, ...]

    @property
    def movable_by_name(self) -> Dict[str, ParsedUrdfJoint]:
        return {j.name: j for j in self.movable_joints}

    @property
    def actuated_joints(self) -> Tuple[ParsedUrdfJoint, ...]:
        return tuple(j for j in self.movable_joints if j.mimic_joint is None)

    @property
    def mimic_joints(self) -> Tuple[ParsedUrdfJoint, ...]:
        return tuple(j for j in self.movable_joints if j.mimic_joint is not None)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_urdf(path: Path) -> ParsedUrdf:
    """Independently parse a URDF XML file using stdlib ElementTree."""
    digest = sha256_file(path)
    root = ET.parse(path).getroot()
    link_names = tuple(el.attrib["name"] for el in root.findall("link"))
    joints = root.findall("joint")
    fixed_names: List[str] = []
    movable: List[ParsedUrdfJoint] = []
    for j in joints:
        jtype = j.attrib["type"]
        name = j.attrib["name"]
        if jtype == "fixed":
            fixed_names.append(name)
            continue
        lim = j.find("limit")
        if lim is None:
            raise ValueError(f"Movable joint {name!r} missing <limit> tag")
        ax = j.find("axis")
        axis = (
            tuple(float(x) for x in ax.attrib["xyz"].split())
            if ax is not None
            else (0.0, 0.0, 0.0)
        )
        dyn = j.find("dynamics")
        mim = j.find("mimic")
        movable.append(
            ParsedUrdfJoint(
                name=name,
                joint_type=jtype,
                parent=j.find("parent").attrib["link"],
                child=j.find("child").attrib["link"],
                axis=(axis[0], axis[1], axis[2]),
                lower=float(lim.attrib["lower"]),
                upper=float(lim.attrib["upper"]),
                effort=float(lim.attrib["effort"]),
                velocity=float(lim.attrib["velocity"]),
                damping=float(dyn.attrib.get("damping", "0.0")) if dyn is not None else 0.0,
                friction=float(dyn.attrib.get("friction", "0.0")) if dyn is not None else 0.0,
                mimic_joint=mim.attrib["joint"] if mim is not None else None,
                mimic_multiplier=(
                    float(mim.attrib.get("multiplier", "1.0")) if mim is not None else None
                ),
                mimic_offset=(
                    float(mim.attrib.get("offset", "0.0")) if mim is not None else None
                ),
            )
        )
    return ParsedUrdf(
        path=path,
        sha256=digest,
        link_names=link_names,
        total_joint_count=len(joints),
        fixed_joint_names=tuple(fixed_names),
        movable_joints=tuple(movable),
    )


def load_assets_bundle(assets_root: Optional[Path] = None) -> Dict[str, Any]:
    """Load and parse all read-only workcell assets from ``assets_root``."""
    root = assets_root or DEFAULT_ASSETS_ROOT
    urdf_path = root / OPENARM_URDF_REL
    policy_urdf_path = root / POLICY_COLLISION_URDF_REL
    bottle_path = root / BOTTLE_JSON_REL
    anvil2_path = root / ANVIL2_GRAVITY_REL
    offsets_path = root / JOINT_OFFSETS_REL
    scene_path = root / SCENE_JSON_REL

    for p in (urdf_path, policy_urdf_path, bottle_path, anvil2_path, offsets_path, scene_path):
        if not p.is_file():
            raise FileNotFoundError(f"Required read-only workcell asset missing: {p}")

    return {
        "assets_root": root,
        "urdf": parse_urdf(urdf_path),
        "policy_urdf": parse_urdf(policy_urdf_path),
        "bottle": json.loads(bottle_path.read_text(encoding="utf-8")),
        "anvil2": json.loads(anvil2_path.read_text(encoding="utf-8")),
        "joint_offsets": json.loads(offsets_path.read_text(encoding="utf-8")),
        "scene": json.loads(scene_path.read_text(encoding="utf-8")),
    }


def reference_damiao_mit_torque(
    q: float,
    qd: float,
    q_des: float,
    qd_des: float,
    kp: float,
    kd: float,
    tau_ff: float = 0.0,
    effort_limit: Optional[float] = None,
) -> float:
    """Independent oracle for Damiao MIT actuator wire clamp & effort clip."""
    kp_eff = min(max(float(kp), 0.0), DAMIAO_KP_WIRE_MAX)
    kd_eff = min(max(float(kd), 0.0), DAMIAO_KD_WIRE_MAX)
    tau = kp_eff * (float(q_des) - float(q)) + kd_eff * (float(qd_des) - float(qd)) + float(tau_ff)
    if effort_limit is not None:
        lim = abs(float(effort_limit))
        tau = max(-lim, min(lim, tau))
    return tau


def quaternion_tilt_deg(quat_xyzw: Tuple[float, float, float, float]) -> float:
    """Tilt angle in degrees between body +Z axis and world +Z axis for xyzw quat."""
    x, y, z, w = (float(c) for c in quat_xyzw)
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm <= 1e-12:
        return 180.0
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    # R[2, 2] = 1 - 2*(x^2 + y^2)
    cos_tilt = max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))
    return math.degrees(math.acos(cos_tilt))


def check_popsim_leakage(param_name: str, value: float) -> Optional[str]:
    """Return an error string if ``value`` matches a known PopSim leakage constant."""
    if param_name in POPSIM_FORBIDDEN_LEAKAGE:
        bad_val, tol = POPSIM_FORBIDDEN_LEAKAGE[param_name]
        if abs(float(value) - bad_val) <= tol:
            expected = EXPECTED_GL45_VERIFIED_SPECS.get(param_name)
            return (
                f"PopSim leakage detected for {param_name!r}: got {value} "
                f"(matches forbidden PopSim value {bad_val}), expected DIN 168-1 "
                f"ground truth {expected}."
            )
    return None
