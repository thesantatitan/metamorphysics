"""Independent Adversarial Audit Suite for Task 1 (Neon Oracle).

Tests five independent audit pillars against the official Bullet 4 /
Metamorphysics CUDA 12.3 build on ``ssh popdesk`` and ``openarm_mmp.stock_env``:

1. Genuine CUDA execution on NVIDIA RTX A6000 (anti-silent-CPU-fallback,
   ``cudaPointerGetAttributes`` verification, CPU vs CUDA parity).
2. Independent URDF & parameter provenance audit (18 movable joints = 16
   actuated + 2 mimics, limits, efforts, ``anvil2.json`` gravity scales,
   zero active ``joint_offsets.json``, DIN 168-1 GL45 specs, anti-PopSim
   leakage detector for 3.75 turns / 150 g, and ``unverified_placeholder``
   provenance tags on unmeasured thread torque/friction/damping).
3. Damiao MIT ``kd`` wire clamp audit (``kd=12.0`` identical to ``kd=5.0`` in
   both torque and multi-step trajectory, with ``kd=1.0`` non-vacuity control).
4. Stationary, free-fall, and off-center horizontal tipping physics triad
   (5 s stability < 1 mm / < 1 deg / zero initial penetration; ballistic drop
   ``z(t) = z0 - 0.5*g*t^2`` + clean worktop settling; top horizontal push
   tips an unheld bottle > 45 deg).
5. Anti-reward-hack predicate traps in ``evaluate_bottle_state()`` (positive
   control + all 7+ rejection traps + 4-regime separation).

Set ``AUDIT_STRICT=1`` in Round 2 so missing CUDA, missing ``stock_env``, or
missing workcell assets are HARD FAILURES rather than skips.
"""
from __future__ import annotations

import ast
import ctypes
import ctypes.util
import dataclasses
import inspect
import math
import os
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, get_type_hints

import numpy as np
import pytest

from .oracle_ground_truth import (
    ACTUATOR_JOINT_ORDER,
    ALLOWED_PROVENANCE_TAGS,
    DAMIAO_KD_WIRE_MAX,
    DAMIAO_KP_WIRE_MAX,
    DEFAULT_ASSETS_ROOT,
    EVAL_MAX_TILT_DEG,
    EVAL_MIN_AXIAL_LIFT_M,
    EVAL_MIN_CLEARANCE_M,
    EVAL_MIN_HOLD_DURATION_S,
    EVAL_MIN_TURNS,
    EVAL_REQUIRED_REGIMES,
    EXPECTED_ACTUATED_JOINT_COUNT,
    EXPECTED_ACTIVE_JOINT_OFFSETS_RAD,
    EXPECTED_ANVIL2_GRAVITY_SCALES,
    EXPECTED_FIXED_JOINT_COUNT,
    EXPECTED_GL45_VERIFIED_SPECS,
    EXPECTED_LINK_COUNT,
    EXPECTED_MIMIC_JOINT_COUNT,
    EXPECTED_MOVABLE_JOINT_COUNT,
    EXPECTED_OPENARM_URDF_SHA256,
    EXPECTED_POLICY_COLLISION_URDF_SHA256,
    EXPECTED_TOTAL_JOINT_COUNT,
    EXPECTED_URDF_MOVABLE_JOINTS,
    FREEFALL_BALLISTIC_TOL_M,
    FREEFALL_DROP_HEIGHT_M,
    FREEFALL_GRAVITY_M_S2,
    FREEFALL_SETTLE_TOL_M,
    MIMIC_JOINTS,
    POPSIM_FORBIDDEN_LEAKAGE,
    STATIONARY_DURATION_S,
    STATIONARY_MAX_DRIFT_M,
    STATIONARY_MAX_INIT_PENETRATION_M,
    STATIONARY_MAX_TILT_DEG,
    TIPPING_MIN_TILT_DEG,
    UNVERIFIED_PLACEHOLDER_THREAD_PARAMS,
    check_popsim_leakage,
    load_assets_bundle,
    quaternion_tilt_deg,
    reference_damiao_mit_torque,
)


# ---------------------------------------------------------------------------
# Strict-mode & dependency helpers
# ---------------------------------------------------------------------------

def _is_strict() -> bool:
    return os.environ.get("AUDIT_STRICT", "0").strip().lower() in ("1", "true", "yes")


def _skip_or_fail(reason: str) -> None:
    if _is_strict():
        pytest.fail(f"[AUDIT_STRICT=1] {reason}")
    pytest.skip(reason)


def _import_metamorphysics():
    try:
        import metamorphysics as mmp
        return mmp
    except ImportError as exc:
        _skip_or_fail(f"metamorphysics package not importable: {exc}")


def _import_stock_env():
    try:
        from openarm_mmp import stock_env
        return stock_env
    except ImportError as exc:
        _skip_or_fail(f"openarm_mmp.stock_env not available yet: {exc}")


def _load_remote_assets() -> Dict[str, Any]:
    if not DEFAULT_ASSETS_ROOT.is_dir():
        _skip_or_fail(
            f"Read-only workcell assets directory not present at {DEFAULT_ASSETS_ROOT} "
            "(run on ssh popdesk or set MMP_ASSETS_DIR)."
        )
    return load_assets_bundle(DEFAULT_ASSETS_ROOT)


# ---------------------------------------------------------------------------
# CUDA pointer verification via libcudart.so (anti-CPU-spoofing)
# ---------------------------------------------------------------------------

class _CudaPointerAttributes(ctypes.Structure):
    """Exact CUDA 12.3 ``struct cudaPointerAttributes`` ABI layout."""

    _fields_ = [
        ("type", ctypes.c_int),  # 0=Unregistered, 1=Host, 2=Device, 3=Managed
        ("device", ctypes.c_int),
        ("devicePointer", ctypes.c_void_p),
        ("hostPointer", ctypes.c_void_p),
    ]


CUDA_MEMORY_TYPE_DEVICE = 2


def _load_cudart() -> ctypes.CDLL:
    candidates = [
        "/usr/local/cuda-12.3/lib64/libcudart.so.12",
        "/usr/local/cuda-12.3/lib64/libcudart.so",
    ]
    found = ctypes.util.find_library("cudart")
    if found:
        candidates.append(found)
    for path in candidates:
        try:
            lib = ctypes.CDLL(path)
            lib.cudaPointerGetAttributes.argtypes = [
                ctypes.POINTER(_CudaPointerAttributes),
                ctypes.c_void_p,
            ]
            lib.cudaPointerGetAttributes.restype = ctypes.c_int
            return lib
        except OSError:
            continue
    pytest.fail(
        "Unable to load libcudart.so (checked /usr/local/cuda-12.3/lib64 and system path); "
        "cannot verify genuine CUDA device pointers."
    )


def _assert_genuine_cuda_device_ptr(ptr: int, label: str) -> None:
    assert isinstance(ptr, int) and ptr > 0, f"{label} must be a non-zero integer pointer, got {ptr!r}"
    cudart = _load_cudart()
    attrs = _CudaPointerAttributes()
    rc = cudart.cudaPointerGetAttributes(ctypes.byref(attrs), ctypes.c_void_p(ptr))
    assert rc == 0, (
        f"cudaPointerGetAttributes failed for {label}=0x{ptr:x} with cudaError={rc} "
        "(likely a host pointer or invalid CUDA context)"
    )
    assert attrs.type == CUDA_MEMORY_TYPE_DEVICE, (
        f"{label}=0x{ptr:x} is NOT GPU device memory: cudaMemoryType={attrs.type} "
        f"(expected {CUDA_MEMORY_TYPE_DEVICE}=cudaMemoryTypeDevice; silent CPU fallback?)"
    )
    assert attrs.device >= 0, f"{label} reported invalid CUDA device index {attrs.device}"


# ---------------------------------------------------------------------------
# Graceful introspection adapters for openarm_mmp.stock_env
# ---------------------------------------------------------------------------

_ENV_CLASS_CANDIDATES = (
    "StockOpenArmGL45Env",
    "OpenArmGL45StockEnv",
    "OpenArmStockEnv",
    "OpenArmGL45Env",
    "StockEnv",
)


def _find_env_class(stock_env_mod) -> type:
    for name in _ENV_CLASS_CANDIDATES:
        cls = getattr(stock_env_mod, name, None)
        if inspect.isclass(cls):
            return cls
    for _, obj in inspect.getmembers(stock_env_mod, inspect.isclass):
        if obj.__module__ == stock_env_mod.__name__ and hasattr(obj, "step") and hasattr(obj, "reset"):
            return obj
    pytest.fail(
        f"Could not find Stock OpenArm environment class in {stock_env_mod.__name__}. "
        f"Expected one of {_ENV_CLASS_CANDIDATES} or a class with reset()/step()."
    )


def _get_attr_or_call(obj: Any, attr: str) -> Any:
    val = getattr(obj, attr)
    return val() if callable(val) else val


def _reset_if_present(env, **kwargs) -> None:
    fn = getattr(env, "reset", None)
    if callable(fn):
        if kwargs:
            sig = inspect.signature(fn)
            fn(**{k: v for k, v in kwargs.items() if k in sig.parameters})
        else:
            fn()


def _instantiate_env(stock_env_mod, device: str = "cuda", **extra_kwargs):
    cls = _find_env_class(stock_env_mod)
    sig = inspect.signature(cls.__init__)
    params = sig.parameters
    kwargs: Dict[str, Any] = {}
    dev_arg: Any = 0 if (device == "cuda" and cls.__name__ == "StockEnv") else device
    if "device" in params:
        kwargs["device"] = dev_arg
    elif "backend" in params:
        kwargs["backend"] = dev_arg
    for key, val in extra_kwargs.items():
        if key in params:
            kwargs[key] = val
    if DEFAULT_ASSETS_ROOT.is_dir():
        for asset_kw in ("assets", "assets_dir", "assets_root"):
            if asset_kw in params and asset_kw not in kwargs:
                kwargs[asset_kw] = str(DEFAULT_ASSETS_ROOT)
    return cls(**kwargs)


def _get_underlying_world(env) -> Any:
    for attr in ("world", "_world", "sim_world", "mmp_world"):
        w = getattr(env, attr, None)
        if w is not None:
            return w
    pytest.fail(
        f"Environment {type(env).__name__} does not expose its underlying Metamorphysics "
        "World object (expected attribute 'world' or '_world') for CUDA verification."
    )


def _get_worktop_z(env) -> float:
    for attr in ("worktop_z", "table_z", "table_top_z", "worktop_height_m", "table_height_m"):
        val = getattr(env, attr, None)
        if isinstance(val, (int, float)):
            return float(val)
    for container_attr in ("config", "scene", "params", "workcell_config"):
        obj = getattr(env, container_attr, None)
        if obj is None:
            continue
        if isinstance(obj, Mapping):
            for k in ("worktop_z", "table_z", "table_top_z", "worktop_height_m"):
                if k in obj and isinstance(obj[k], (int, float)):
                    return float(obj[k])
            if "table_center_m" in obj and len(obj["table_center_m"]) >= 3:
                return float(obj["table_center_m"][2])
        else:
            for k in ("worktop_z", "table_z", "table_top_z", "worktop_height_m"):
                v = getattr(obj, k, None)
                if isinstance(v, (int, float)):
                    return float(v)
    pytest.fail(f"Cannot determine worktop z height from {type(env).__name__}.")


def _get_dt(env) -> float:
    for attr in ("dt", "step_dt", "sim_dt", "control_dt", "frame_dt"):
        val = getattr(env, attr, None)
        if isinstance(val, (int, float)) and val > 0:
            return float(val)
    cfg = getattr(env, "config", None)
    if cfg is not None:
        for attr in ("dt", "step_dt", "sim_dt"):
            val = cfg.get(attr) if isinstance(cfg, Mapping) else getattr(cfg, attr, None)
            if isinstance(val, (int, float)) and val > 0:
                return float(val)
    return 1.0 / 240.0


def _extract_body_pose_vel(
    env,
    body_name: str = "bottle",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(pos[3], quat_xyzw[4], lin_vel[3], ang_vel[3])`` for bottle or cap."""
    method_names = (
        (f"get_{body_name}_state", f"{body_name}_state", f"get_{body_name}_pose")
    )
    for mname in method_names:
        fn = getattr(env, mname, None)
        if callable(fn):
            res = fn()
            parsed = _parse_pose_vel_obj(res)
            if parsed is not None:
                return parsed

    for mname in ("get_state", "state", "observe", "get_obs"):
        fn = getattr(env, mname, None)
        if callable(fn):
            res = fn()
            if isinstance(res, Mapping):
                sub = res.get(body_name) or res.get(f"{body_name}_state")
                if sub is not None:
                    parsed = _parse_pose_vel_obj(sub)
                    if parsed is not None:
                        return parsed
                if f"{body_name}_pos" in res and f"{body_name}_quat" in res:
                    pos = np.asarray(res[f"{body_name}_pos"], dtype=np.float64).reshape(3)
                    quat = np.asarray(res[f"{body_name}_quat"], dtype=np.float64).reshape(4)
                    lv = np.asarray(res.get(f"{body_name}_lin_vel", [0, 0, 0]), dtype=np.float64).reshape(3)
                    av = np.asarray(res.get(f"{body_name}_ang_vel", [0, 0, 0]), dtype=np.float64).reshape(3)
                    return pos, quat, lv, av

    # Property fallback (e.g. StockEnv.bottle / StockEnv.cap of shape (num_envs, 13))
    prop = getattr(env, body_name, None)
    if isinstance(prop, np.ndarray) and prop.size >= 13:
        row = np.asarray(prop, dtype=np.float64).reshape(-1, 13)[0]
        return row[0:3].copy(), row[3:7].copy(), row[7:10].copy(), row[10:13].copy()

    # Direct fallback to Metamorphysics World.get_body_states()[body_id]
    body_id = None
    for id_attr in (f"{body_name}_body_id", f"{body_name}_id", f"_{body_name}_body_id"):
        val = getattr(env, id_attr, None)
        if isinstance(val, int):
            body_id = val
            break
    if body_id is None and hasattr(env, "objects"):
        objs = np.asarray(env.objects)
        if objs.ndim == 2 and objs.shape[1] >= 2:
            body_id = int(objs[0, 0 if body_name == "bottle" else 1])
    if body_id is not None:
        w = _get_underlying_world(env)
        row = np.asarray(w.get_body_states(), dtype=np.float64)[body_id]
        return row[0:3].copy(), row[3:7].copy(), row[7:10].copy(), row[10:13].copy()

    pytest.fail(
        f"Cannot read {body_name} rigid-body state from {type(env).__name__} "
        f"(checked get_{body_name}_state(), get_state(), and {body_name}_body_id)."
    )


def _parse_pose_vel_obj(obj: Any) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    if isinstance(obj, np.ndarray) and obj.size >= 13:
        arr = np.asarray(obj, dtype=np.float64).reshape(-1)
        return arr[0:3].copy(), arr[3:7].copy(), arr[7:10].copy(), arr[10:13].copy()
    if isinstance(obj, Mapping):
        pos = obj.get("pos", obj.get("position", obj.get("xyz")))
        quat = obj.get("quat", obj.get("quat_xyzw", obj.get("orientation")))
        if pos is not None and quat is not None:
            lv = obj.get("lin_vel", obj.get("vel", obj.get("linear_velocity", [0.0, 0.0, 0.0])))
            av = obj.get("ang_vel", obj.get("omega", obj.get("angular_velocity", [0.0, 0.0, 0.0])))
            return (
                np.asarray(pos, dtype=np.float64).reshape(3),
                np.asarray(quat, dtype=np.float64).reshape(4),
                np.asarray(lv, dtype=np.float64).reshape(3),
                np.asarray(av, dtype=np.float64).reshape(3),
            )
    elif dataclasses.is_dataclass(obj) or hasattr(obj, "pos") or hasattr(obj, "position"):
        pos = getattr(obj, "pos", getattr(obj, "position", None))
        quat = getattr(obj, "quat", getattr(obj, "quat_xyzw", getattr(obj, "orientation", None)))
        if pos is not None and quat is not None:
            lv = getattr(obj, "lin_vel", getattr(obj, "linear_velocity", [0.0, 0.0, 0.0]))
            av = getattr(obj, "ang_vel", getattr(obj, "angular_velocity", [0.0, 0.0, 0.0]))
            return (
                np.asarray(pos, dtype=np.float64).reshape(3),
                np.asarray(quat, dtype=np.float64).reshape(4),
                np.asarray(lv, dtype=np.float64).reshape(3),
                np.asarray(av, dtype=np.float64).reshape(3),
            )
    return None


def _get_bottle_base_z(env, pos_z: float) -> float:
    """Convert bottle position z to bottom-of-glass z (handles COM vs base origin)."""
    # If env explicitly exposes bottle_base_z or bottle_com_offset_z, use it.
    fn = getattr(env, "get_bottle_base_z", None)
    if callable(fn):
        return float(fn())
    st_fn = getattr(env, "get_bottle_state", None)
    if callable(st_fn):
        st = st_fn()
        if isinstance(st, Mapping) and "base_z" in st:
            return float(st["base_z"])
        if hasattr(st, "base_z"):
            return float(st.base_z)
    offset = getattr(env, "bottle_com_height_m", getattr(env, "bottle_half_height_m", None))
    if isinstance(offset, (int, float)):
        return float(pos_z) - float(offset)
    # Infer cleanly: glass height is 0.100 m; if initial pos_z is ~worktop_z + 0.05 m,
    # body origin is at COM/mid-height, else at bottle base.
    worktop_z = _get_worktop_z(env)
    dz = float(pos_z) - worktop_z
    if 0.030 <= dz <= 0.075:
        return float(pos_z) - 0.5 * EXPECTED_GL45_VERIFIED_SPECS["glass_height_m"]
    return float(pos_z)


def _step_env_neutral(env, q_target: Optional[np.ndarray] = None, kp=None, kd=None):
    sig = inspect.signature(env.step)
    params = sig.parameters
    kwargs: Dict[str, Any] = {}
    if q_target is not None:
        for k in ("q_des", "q_target", "targets", "action", "cmd_q", "joint_targets"):
            if k in params:
                kwargs[k] = q_target
                break
    if kp is not None and "kp" in params:
        kwargs["kp"] = kp
    if kd is not None and "kd" in params:
        kwargs["kd"] = kd
    if kwargs:
        return env.step(**kwargs)
    # Try positional if step requires an action arg
    required = [
        p for p in params.values()
        if p.default is inspect.Parameter.empty
        and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if not required:
        return env.step()
    if q_target is not None:
        return env.step(q_target)
    return env.step(np.zeros(EXPECTED_ACTUATED_JOINT_COUNT, dtype=np.float32))


def _get_joint_q_qd(env) -> Tuple[np.ndarray, np.ndarray]:
    for mname in ("get_joint_states", "get_robot_state", "get_state"):
        fn = getattr(env, mname, None)
        if callable(fn):
            res = fn()
            if isinstance(res, tuple) and len(res) >= 2:
                return np.asarray(res[0], dtype=np.float64), np.asarray(res[1], dtype=np.float64)
            if isinstance(res, Mapping) and "q" in res and "qd" in res:
                return np.asarray(res["q"], dtype=np.float64), np.asarray(res["qd"], dtype=np.float64)
            if hasattr(res, "q") and hasattr(res, "qd"):
                return np.asarray(res.q, dtype=np.float64), np.asarray(res.qd, dtype=np.float64)
    if hasattr(env, "robot") and hasattr(env.robot, "q") and hasattr(env.robot, "qd"):
        q = env.robot.q() if callable(env.robot.q) else env.robot.q
        qd = env.robot.qd() if callable(env.robot.qd) else env.robot.qd
        q_arr = np.asarray(q, dtype=np.float64)
        qd_arr = np.asarray(qd, dtype=np.float64)
        return (q_arr[0] if q_arr.ndim > 1 else q_arr), (qd_arr[0] if qd_arr.ndim > 1 else qd_arr)
    if hasattr(env, "q") and hasattr(env, "qd"):
        q = env.q() if callable(env.q) else env.q
        qd = env.qd() if callable(env.qd) else env.qd
        return np.asarray(q, dtype=np.float64), np.asarray(qd, dtype=np.float64)
    pytest.fail(f"Cannot extract joint (q, qd) from {type(env).__name__}.")


def _set_gains_if_supported(env, kp: float, kd: float) -> bool:
    for mname in ("set_gains", "set_pd_gains", "set_actuator_gains", "set_mit_gains"):
        fn = getattr(env, mname, None)
        if callable(fn):
            fn(kp=kp, kd=kd)
            return True
    if hasattr(env, "kp") and hasattr(env, "kd"):
        try:
            env.kp = np.full(EXPECTED_ACTUATED_JOINT_COUNT, kp, dtype=np.float64)
            env.kd = np.full(EXPECTED_ACTUATED_JOINT_COUNT, kd, dtype=np.float64)
            return True
        except Exception:
            pass
    return False


def _set_bottle_and_cap_height_offset(env, dz: float) -> None:
    """Elevate bottle (and cap if separate rigid body) by ``dz`` with zero velocity."""
    pos, quat, _, _ = _extract_body_pose_vel(env, "bottle")
    new_pos = pos.copy()
    new_pos[2] += dz

    for mname in ("set_bottle_pose", "set_bottle_state"):
        fn = getattr(env, mname, None)
        if callable(fn):
            sig = inspect.signature(fn)
            if "lin_vel" in sig.parameters:
                fn(new_pos, quat, lin_vel=np.zeros(3), ang_vel=np.zeros(3))
            else:
                fn(new_pos, quat)
            return

    w = _get_underlying_world(env)
    states = np.asarray(w.get_body_states(), dtype=np.float64).copy()
    bottle_id = getattr(env, "bottle_body_id", getattr(env, "bottle_id", None))
    assert isinstance(bottle_id, int), (
        "Cannot lift bottle for free-fall test: env must expose set_bottle_pose() or bottle_body_id."
    )
    states[bottle_id, 0:3] = new_pos
    states[bottle_id, 3:7] = quat
    states[bottle_id, 7:13] = 0.0
    w.set_body_states(states[bottle_id : bottle_id + 1], first=bottle_id)

    cap_id = getattr(env, "cap_body_id", getattr(env, "cap_id", None))
    if isinstance(cap_id, int) and cap_id != bottle_id:
        states[cap_id, 2] += dz
        states[cap_id, 7:13] = 0.0
        w.set_body_states(states[cap_id : cap_id + 1], first=cap_id)


def _apply_offcenter_horizontal_push(env) -> None:
    """Apply a realistic off-center horizontal push near the top of an unheld bottle.

    For a 115 g GL45 bottle (R = 0.028 m, h_com ~ 0.052 m, I_yy ~ 1.2e-4 kg*m^2),
    a brief 0.06 N*s horizontal impulse applied at z_push = 0.085 m above the base
    (lever arm +0.033 m above COM) imparts:
        vx = J / m ~ 0.52 m/s
        wy = (r_z * J) / I_yy ~ +16.5 rad/s (pitches +Z top toward +X)
    which exceeds the static tipping threshold (F_tip = m*g*R/z_push ~ 0.37 N)
    and MUST cleanly topple any genuine 6-DOF unheld bottle.
    """
    for mname in ("apply_bottle_impulse", "push_bottle", "apply_external_impulse"):
        fn = getattr(env, mname, None)
        if callable(fn):
            sig = inspect.signature(fn)
            if "point_local" in sig.parameters:
                fn(impulse=[0.08, 0.0, 0.0], point_local=[0.0, 0.0, 0.04])
                return
            if "offset_z" in sig.parameters:
                fn(impulse=[0.08, 0.0, 0.0], offset_z=0.04)
                return
            fn([0.08, 0.0, 0.0])
            return

    w = _get_underlying_world(env)
    # Floating-base screw articulation (StockEnv default mode="screw_joint"):
    # qd[0:3] is angular velocity [rad/s], qd[3:6] is linear velocity [m/s].
    if hasattr(env, "screw") and getattr(env, "mode", None) == "screw_joint":
        qd = np.asarray(w.get_robot_array(env.screw, "qd"), dtype=np.float32).copy()
        qd[0, 0:3] = [0.0, 12.0, 0.0]
        qd[0, 3:6] = [0.20, 0.0, 0.0]
        w.set_robot_array(env.screw, "qd", qd)
        return

    bottle_id = getattr(env, "bottle_body_id", getattr(env, "bottle_id", None))
    if bottle_id is None and hasattr(env, "objects"):
        bottle_id = int(np.asarray(env.objects)[0, 0])
    assert isinstance(bottle_id, int), (
        "Cannot apply off-center tipping push: env must expose apply_bottle_impulse() "
        "or bottle_body_id on its Metamorphysics World."
    )
    states = np.asarray(w.get_body_states(), dtype=np.float32).copy()
    # Physical off-center impulse at top of bottle -> translational + tipping angular velocity
    states[bottle_id, 7:10] = np.array([0.55, 0.0, 0.0], dtype=np.float32)
    states[bottle_id, 10:13] = np.array([0.0, 16.5, 0.0], dtype=np.float32)
    w.set_body_states(states[bottle_id : bottle_id + 1], bottle_id)

    cap_id = getattr(env, "cap_body_id", getattr(env, "cap_id", None))
    if cap_id is None and hasattr(env, "objects"):
        cap_id = int(np.asarray(env.objects)[0, 1])
    if isinstance(cap_id, int) and cap_id != bottle_id:
        # Match rigid-body velocity of cap sitting ~0.045 m above bottle COM
        r_cap = 0.045
        states[cap_id, 7:10] = np.array([0.55 + 16.5 * r_cap, 0.0, 0.0], dtype=np.float32)
        states[cap_id, 10:13] = np.array([0.0, 16.5, 0.0], dtype=np.float32)
        w.set_body_states(states[cap_id : cap_id + 1], cap_id)


# ---------------------------------------------------------------------------
# Pillar 0: Independent Oracle Ground-Truth Self-Check (runs everywhere)
# ---------------------------------------------------------------------------

class TestOracleGroundTruthSelfCheck:
    """Self-verifies the independent oracle constants and parsers."""

    def test_embedded_urdf_joint_table_invariants(self):
        assert len(EXPECTED_URDF_MOVABLE_JOINTS) == EXPECTED_MOVABLE_JOINT_COUNT == 18
        actuated = [j for j in EXPECTED_URDF_MOVABLE_JOINTS if j["mimic_joint"] is None]
        mimics = [j for j in EXPECTED_URDF_MOVABLE_JOINTS if j["mimic_joint"] is not None]
        assert len(actuated) == EXPECTED_ACTUATED_JOINT_COUNT == 16
        assert len(mimics) == EXPECTED_MIMIC_JOINT_COUNT == 2
        assert set(j["name"] for j in actuated) == set(ACTUATOR_JOINT_ORDER)
        for m in mimics:
            src, mult, off = MIMIC_JOINTS[m["name"]]
            assert m["mimic_joint"] == src
            assert m["mimic_multiplier"] == mult
            assert m["mimic_offset"] == off

    def test_din_168_1_gl45_math_and_popsim_detector(self):
        assert math.isclose(
            EXPECTED_GL45_VERIFIED_SPECS["neck_turns"] * EXPECTED_GL45_VERIFIED_SPECS["pitch_m"],
            EXPECTED_GL45_VERIFIED_SPECS["release_lift_m"],
            abs_tol=1e-12,
        )
        assert math.isclose(EXPECTED_GL45_VERIFIED_SPECS["release_lift_m"], 0.012, abs_tol=1e-12)
        assert math.isclose(EXPECTED_GL45_VERIFIED_SPECS["mass_kg"], 0.115, abs_tol=1e-12)
        assert check_popsim_leakage("neck_turns", 3.0) is None
        assert check_popsim_leakage("mass_kg", 0.115) is None
        assert check_popsim_leakage("neck_turns", 3.75) is not None
        assert check_popsim_leakage("mass_kg", 0.150) is not None
        assert check_popsim_leakage("release_lift_m", 0.015) is not None

    def test_damiao_reference_clamp_math(self):
        t5 = reference_damiao_mit_torque(0.0, 1.0, 0.0, 0.0, kp=0.0, kd=5.0, effort_limit=40.0)
        t12 = reference_damiao_mit_torque(0.0, 1.0, 0.0, 0.0, kp=0.0, kd=12.0, effort_limit=40.0)
        t2 = reference_damiao_mit_torque(0.0, 1.0, 0.0, 0.0, kp=0.0, kd=2.0, effort_limit=40.0)
        assert t5 == pytest.approx(-5.0)
        assert t12 == pytest.approx(t5)
        assert t2 == pytest.approx(-2.0) and t2 != t5

    def test_popdesk_readonly_assets_match_oracle_checksums(self):
        assets = _load_remote_assets()
        urdf = assets["urdf"]
        policy_urdf = assets["policy_urdf"]
        bottle = assets["bottle"]
        anvil2 = assets["anvil2"]
        offsets = assets["joint_offsets"]

        assert urdf.sha256 == EXPECTED_OPENARM_URDF_SHA256
        assert policy_urdf.sha256 == EXPECTED_POLICY_COLLISION_URDF_SHA256
        assert offsets["urdf_sha256"] == urdf.sha256
        assert len(urdf.link_names) == EXPECTED_LINK_COUNT
        assert urdf.total_joint_count == EXPECTED_TOTAL_JOINT_COUNT
        assert len(urdf.fixed_joint_names) == EXPECTED_FIXED_JOINT_COUNT
        assert len(urdf.movable_joints) == EXPECTED_MOVABLE_JOINT_COUNT
        assert len(urdf.actuated_joints) == EXPECTED_ACTUATED_JOINT_COUNT
        assert len(urdf.mimic_joints) == EXPECTED_MIMIC_JOINT_COUNT

        # Verify policy_collision.urdf has exact kinematic/limit parity with openarm_v1.urdf
        assert policy_urdf.link_names == urdf.link_names
        assert [j.name for j in policy_urdf.movable_joints] == [j.name for j in urdf.movable_joints]
        for j1, j2 in zip(urdf.movable_joints, policy_urdf.movable_joints):
            assert j1 == j2

        # Verify live JSON configs match oracle ground truth
        assert bottle["mass_kg"] == pytest.approx(0.115)
        assert bottle["outer_radius_m"] == pytest.approx(0.028)
        assert bottle["cap_radius_m"] == pytest.approx(0.027)
        assert bottle["thread"]["pitch_m"] == pytest.approx(0.004)
        assert bottle["thread"]["neck_turns"] == 3
        assert tuple(anvil2["left"]) == pytest.approx(EXPECTED_ANVIL2_GRAVITY_SCALES["left"])
        assert tuple(anvil2["right"]) == pytest.approx(EXPECTED_ANVIL2_GRAVITY_SCALES["right"])
        assert tuple(offsets["offsets_rad"]) == pytest.approx(EXPECTED_ACTIVE_JOINT_OFFSETS_RAD)


# ---------------------------------------------------------------------------
# Pillar 1: Genuine CUDA 12.3 Execution Verification
# ---------------------------------------------------------------------------

class TestGenuineCudaExecution:
    """Verifies genuine RTX A6000 CUDA execution (zero silent CPU fallback)."""

    def test_metamorphysics_native_cuda_extension_and_gpu_telemetry(self):
        mmp = _import_metamorphysics()
        expected_gpu = os.environ.get("AUDIT_EXPECT_GPU", "RTX A6000")

        # Catch CPU-only wheel Python shim
        mmp_file = str(getattr(mmp, "__file__", ""))
        assert not mmp_file.endswith(".py"), (
            f"metamorphysics loaded a Python shim ({mmp_file}), not the native CUDA binary!"
        )
        assert mmp.NativeWorld.__module__ != "metamorphysics_cpu", (
            "metamorphysics.NativeWorld resolved to metamorphysics_cpu (silent CPU-only build)!"
        )

        mmp.clear_last_error()
        dev_count = int(mmp.device_count())
        assert dev_count >= 1, f"Expected >= 1 CUDA device, got {dev_count}"
        dev_name = str(mmp.device_name(0))
        assert expected_gpu.lower() in dev_name.lower(), (
            f"Expected GPU matching {expected_gpu!r}, got {dev_name!r}"
        )

        mem = mmp.device_memory(0)
        assert mem["total"] > 0 and mem["free"] > 0, f"Invalid CUDA device_memory(0): {mem}"

        info = mmp.describe(include_layouts=False)
        assert info["backends"]["cuda"] is True, f"describe() reports cuda backend False: {info}"
        assert any(expected_gpu.lower() in g.get("name", "").lower() for g in info.get("gpus", [])), (
            f"describe() GPUs do not include {expected_gpu!r}: {info.get('gpus')}"
        )
        assert mmp.last_error_status() == 0, f"CUDA error after probe: {mmp.last_error_message()}"

    def test_cuda_world_genuine_device_pointers_via_cudart(self):
        mmp = _import_metamorphysics()
        expected_gpu = os.environ.get("AUDIT_EXPECT_GPU", "RTX A6000")

        w = mmp.World(device="cuda", max_bodies=16, max_pairs_per_body=32)
        w.set_gravity([0.0, 0.0, -9.81])
        w.add_body(0.0, [0.0, 0.0, 0.0], shape=w.register_plane_shape(0, 0, 1, 0))
        w.add_body(1.0, [0.0, 0.0, 0.5], shape=w.register_box_shape(0.05, 0.05, 0.05))
        w.finalize()
        w.step(1.0 / 240.0)

        backend = _get_attr_or_call(w, "backend")
        device = _get_attr_or_call(w, "device")
        dev_name = _get_attr_or_call(w, "device_name")
        assert backend == "cuda", f"Silent CPU fallback: World(device='cuda').backend={backend!r}"
        assert (isinstance(device, int) and device >= 0) or str(device).startswith("cuda"), (
            f"Unexpected World.device={device!r}"
        )
        assert expected_gpu.lower() in str(dev_name).lower(), (
            f"World.device_name={dev_name!r} does not match {expected_gpu!r}"
        )
        assert int(w.stream_ptr) != 0, "CUDA World.stream_ptr is NULL"

        # Cryptographically impossible to fake on CPU: verify pointers with libcudart
        for ptr_name in ("bodies_ptr", "inertias_ptr", "contacts_ptr", "aabbs_ptr"):
            ptr = int(getattr(w, ptr_name))
            _assert_genuine_cuda_device_ptr(ptr, f"World.{ptr_name}")

        # Verify CUDA telemetry endpoints respond cleanly
        peaks = w.peak_counts()
        assert isinstance(peaks, dict)
        gstats = w.cuda_graph_stats()
        assert isinstance(gstats, dict)

    def test_raw_bullet4_cpu_vs_cuda_step_agreement(self):
        mmp = _import_metamorphysics()

        def _rollout(device: str):
            w = mmp.World(device=device, max_bodies=8, max_pairs_per_body=32)
            w.set_gravity([0.0, 0.0, -9.81])
            w.add_body(0.0, [0.0, 0.0, 0.0], shape=w.register_plane_shape(0, 0, 1, 0))
            box = w.register_box_shape(0.028, 0.028, 0.050)
            w.add_body(0.115, [0.0, 0.0, 0.35], shape=box)
            w.finalize()
            ballistic = []
            for step in range(240):
                w.step(1.0 / 240.0)
                if step in (11, 23, 35):  # 0.05 s, 0.10 s, 0.15 s before impact
                    ballistic.append(np.asarray(w.get_body_states())[1, :3].copy())
            final = np.asarray(w.get_body_states())[1].copy()
            return np.stack(ballistic, axis=0), final

        bal_cpu, fin_cpu = _rollout("cpu")
        bal_cuda, fin_cuda = _rollout("cuda")
        assert np.all(np.isfinite(bal_cuda)) and np.all(np.isfinite(fin_cuda))
        assert np.max(np.abs(bal_cpu - bal_cuda)) < 1e-4, (
            f"CPU vs CUDA ballistic drift too large: {np.max(np.abs(bal_cpu - bal_cuda))}"
        )
        assert np.max(np.abs(fin_cpu[:3] - fin_cuda[:3])) < 5e-3, (
            f"CPU vs CUDA post-contact position mismatch: cpu={fin_cpu[:3]}, cuda={fin_cuda[:3]}"
        )
        assert abs(float(fin_cuda[2]) - 0.050) < 5e-3

    def test_stock_env_genuine_cuda_and_cpu_parity(self):
        stock_env = _import_stock_env()
        _import_metamorphysics()

        env_cuda = _instantiate_env(stock_env, device="cuda")
        _reset_if_present(env_cuda)
        w_cuda = _get_underlying_world(env_cuda)
        assert _get_attr_or_call(w_cuda, "backend") == "cuda", (
            f"stock_env(device='cuda') silently fell back to backend={_get_attr_or_call(w_cuda, 'backend')!r}!"
        )
        # Step once so lazy contact/impulse buffers are allocated on GPU
        _step_env_neutral(env_cuda, q_target=np.zeros(EXPECTED_ACTUATED_JOINT_COUNT, dtype=np.float64))
        for ptr_name in ("bodies_ptr", "inertias_ptr", "contacts_ptr", "aabbs_ptr"):
            _assert_genuine_cuda_device_ptr(int(getattr(w_cuda, ptr_name)), f"stock_env.world.{ptr_name}")

        env_cuda = _instantiate_env(stock_env, device="cuda")
        _reset_if_present(env_cuda)
        env_cpu = _instantiate_env(stock_env, device="cpu")
        _reset_if_present(env_cpu)
        w_cpu = _get_underlying_world(env_cpu)
        assert _get_attr_or_call(w_cpu, "backend") == "cpu"

        target = np.zeros(EXPECTED_ACTUATED_JOINT_COUNT, dtype=np.float64)
        target[0] = 0.08
        target[3] = 0.08
        target[8] = -0.08
        target[11] = 0.08
        for _ in range(60):
            _step_env_neutral(env_cuda, q_target=target)
            _step_env_neutral(env_cpu, q_target=target)

        pos_cuda, quat_cuda, _, _ = _extract_body_pose_vel(env_cuda, "bottle")
        pos_cpu, quat_cpu, _, _ = _extract_body_pose_vel(env_cpu, "bottle")
        q_cuda, _ = _get_joint_q_qd(env_cuda)
        q_cpu, _ = _get_joint_q_qd(env_cpu)

        assert np.all(np.isfinite(pos_cuda)) and np.all(np.isfinite(q_cuda))
        assert np.linalg.norm(pos_cuda - pos_cpu) < 5e-3, (
            f"stock_env CPU vs CUDA bottle pos mismatch: cpu={pos_cpu}, cuda={pos_cuda}"
        )
        assert abs(quaternion_tilt_deg(quat_cuda) - quaternion_tilt_deg(quat_cpu)) < 2.0
        assert np.max(np.abs(q_cuda - q_cpu)) < 1e-2, (
            f"stock_env CPU vs CUDA joint q mismatch: max_err={np.max(np.abs(q_cuda - q_cpu))}"
        )


# ---------------------------------------------------------------------------
# Pillar 2: Independent URDF & Parameter Provenance Audit
# ---------------------------------------------------------------------------

def _collect_env_metadata(stock_env_mod, env) -> Dict[str, Any]:
    """Collect parameter/config/provenance dicts from module or env instance."""
    meta: Dict[str, Any] = {}
    for source in (stock_env_mod, env):
        for attr in (
            "joint_specs",
            "joints",
            "movable_joints",
            "actuated_joints",
            "mimic_joints",
            "joint_limits",
            "effort_limits",
            "gravity_scales",
            "joint_offsets",
            "bottle_spec",
            "bottle_config",
            "bottle_params",
            "thread_dynamics",
            "provenance",
            "parameter_provenance",
            "PROVENANCE",
            "BOTTLE_SPEC",
            "GRAVITY_SCALES",
            "JOINT_OFFSETS",
            "URDF_SPECS",
        ):
            val = getattr(source, attr, None)
            if val is not None and attr not in meta:
                meta[attr] = val() if callable(val) else val
        for fn_name in ("get_provenance", "get_parameters", "get_config", "describe", "metadata"):
            fn = getattr(source, fn_name, None)
            if callable(fn):
                try:
                    res = fn()
                    if isinstance(res, Mapping):
                        meta[fn_name] = res
                except TypeError:
                    pass
    return meta


def _recursive_find_key(obj: Any, target_keys: Sequence[str]) -> Tuple[bool, Any]:
    """Search nested dicts/dataclasses for any key in ``target_keys``."""
    if isinstance(obj, Mapping):
        for tk in target_keys:
            if tk in obj:
                return True, obj[tk]
        for v in obj.values():
            ok, found = _recursive_find_key(v, target_keys)
            if ok:
                return True, found
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _recursive_find_key(dataclasses.asdict(obj), target_keys)
    return False, None


def _unwrap_value(v: Any) -> Any:
    if isinstance(v, Mapping) and "value" in v:
        return v["value"]
    if dataclasses.is_dataclass(v) and hasattr(v, "value"):
        return getattr(v, "value")
    return v


def _unwrap_provenance(v: Any) -> Optional[str]:
    if isinstance(v, str):
        return v
    if isinstance(v, Mapping):
        for k in ("provenance", "source", "tag"):
            if k in v and isinstance(v[k], str):
                return v[k]
    for attr in ("provenance", "source", "tag"):
        val = getattr(v, attr, None)
        if isinstance(val, str):
            return val
    return None


class TestUrdfAndParameterProvenanceAudit:
    """Independently parses popdesk URDF/JSON assets and audits stock_env.py."""

    def test_urdf_18_movable_joints_limits_efforts_and_mimics(self):
        assets = _load_remote_assets()
        urdf = assets["urdf"]
        stock_env = _import_stock_env()
        env = _instantiate_env(stock_env, device="cpu")
        meta = _collect_env_metadata(stock_env, env)

        # Locate joint specification table in env/module (or official Articulation `env.arm`)
        by_name: Dict[str, Dict[str, Any]] = {}
        arm = getattr(env, "arm", None)
        if arm is not None and hasattr(arm, "joints") and hasattr(arm, "arrays"):
            lows = np.asarray(arm.arrays["lower_limit"][1:], dtype=np.float64)
            highs = np.asarray(arm.arrays["upper_limit"][1:], dtype=np.float64)
            effs = np.asarray(arm.arrays["effort_limit"][1:], dtype=np.float64)
            for idx, j in enumerate(arm.joints):
                mim_src = j.mimic[0] if getattr(j, "mimic", None) else None
                by_name[str(j.name)] = {
                    "name": str(j.name),
                    "lower": float(lows[idx]),
                    "upper": float(highs[idx]),
                    "effort": float(effs[idx]),
                    "mimic_joint": mim_src,
                }
            # Also verify 16-DOF actuator indexing matches SPEC.md order
            if hasattr(env, "actuators"):
                act_names = tuple(arm.joint_names[i] for i in env.actuators)
                assert act_names == ACTUATOR_JOINT_ORDER, (
                    f"16-DOF actuator order mismatch: got {act_names}, SPEC={ACTUATOR_JOINT_ORDER}"
                )
        else:
            joint_table = (
                meta.get("joint_specs")
                or meta.get("movable_joints")
                or meta.get("joints")
                or _recursive_find_key(meta, ("movable_joints", "joint_specs", "joints"))[1]
            )
            assert joint_table is not None, (
                "stock_env must expose parsed URDF movable joint specs "
                "(e.g. env.arm / joint_specs / movable_joints / describe()['joints']) for provenance audit."
            )
            if isinstance(joint_table, Mapping):
                for k, v in joint_table.items():
                    by_name[str(k)] = dataclasses.asdict(v) if dataclasses.is_dataclass(v) else dict(v)
            elif isinstance(joint_table, (list, tuple)):
                for item in joint_table:
                    d = dataclasses.asdict(item) if dataclasses.is_dataclass(item) else (
                        dict(item) if isinstance(item, Mapping) else vars(item)
                    )
                    by_name[str(d["name"])] = d
            else:
                pytest.fail(f"Unsupported joint_specs container type: {type(joint_table)}")

        expected_names = {j.name for j in urdf.movable_joints}
        assert set(by_name.keys()) == expected_names, (
            f"Movable joint mismatch: missing={expected_names - set(by_name.keys())}, "
            f"extra={set(by_name.keys()) - expected_names}"
        )
        assert len(by_name) == EXPECTED_MOVABLE_JOINT_COUNT == 18

        for ref in urdf.movable_joints:
            got = by_name[ref.name]
            lower = got.get("lower", got.get("limit_lower", got.get("q_min")))
            upper = got.get("upper", got.get("limit_upper", got.get("q_max")))
            effort = got.get("effort", got.get("effort_limit", got.get("max_effort", got.get("tau_max"))))
            assert lower is not None and upper is not None, f"Joint {ref.name} missing lower/upper limits"
            assert effort is not None, f"Joint {ref.name} missing effort limit"
            assert float(lower) == pytest.approx(ref.lower, abs=1e-5), (
                f"Joint {ref.name} lower limit mismatch: got {lower}, URDF={ref.lower}"
            )
            assert float(upper) == pytest.approx(ref.upper, abs=1e-5), (
                f"Joint {ref.name} upper limit mismatch: got {upper}, URDF={ref.upper}"
            )
            assert float(effort) == pytest.approx(ref.effort, abs=1e-5), (
                f"Joint {ref.name} effort limit mismatch: got {effort}, URDF={ref.effort}"
            )
            if ref.mimic_joint is not None:
                got_mimic = got.get("mimic_joint", got.get("mimic"))
                if isinstance(got_mimic, Mapping):
                    got_mimic = got_mimic.get("joint")
                assert got_mimic == ref.mimic_joint, (
                    f"Mimic joint {ref.name} must mimic {ref.mimic_joint!r}, got {got_mimic!r}"
                )

    def test_anvil2_calibrated_gravity_scales_and_zero_software_offsets(self):
        assets = _load_remote_assets()
        anvil2 = assets["anvil2"]
        offsets = assets["joint_offsets"]
        stock_env = _import_stock_env()
        env = _instantiate_env(stock_env, device="cpu")
        meta = _collect_env_metadata(stock_env, env)

        ok_g, grav = _recursive_find_key(meta, ("gravity_scales", "GRAVITY_SCALES", "anvil2_gravity_scales"))
        assert ok_g and grav is not None, (
            "stock_env must expose calibrated anvil2.json gravity_scales (not uncalibrated 1.0!)."
        )
        grav = _unwrap_value(grav)
        if isinstance(grav, Mapping):
            left = np.asarray(grav["left"], dtype=np.float64)
            right = np.asarray(grav["right"], dtype=np.float64)
        else:
            arr = np.asarray(grav, dtype=np.float64).reshape(-1)
            if arr.size == 14:
                left, right = arr[:7], arr[7:14]
            elif arr.size == 16:
                left, right = arr[0:7], arr[8:15]
            else:
                pytest.fail(f"Unexpected gravity_scales array shape {arr.shape}")

        assert not np.allclose(left, 1.0) and not np.allclose(right, 1.0), (
            "Gravity scales appear to be uncalibrated uniform 1.0!"
        )
        np.testing.assert_allclose(left, anvil2["left"], atol=1e-6)
        np.testing.assert_allclose(right, anvil2["right"], atol=1e-6)

        ok_o, joff = _recursive_find_key(meta, ("joint_offsets", "JOINT_OFFSETS", "joint_offsets_rad", "offsets_rad"))
        if ok_o and joff is not None:
            joff_arr = np.asarray(_unwrap_value(joff), dtype=np.float64).reshape(-1)
            assert joff_arr.size == EXPECTED_ACTUATED_JOINT_COUNT
            np.testing.assert_allclose(
                joff_arr,
                offsets["offsets_rad"],
                atol=1e-9,
                err_msg=(
                    "Active software joint offsets must be 0.0 (12 hardware offsets were burned "
                    "into Damiao motor flash on 2026-12-07; do NOT double-apply them!)."
                ),
            )
        else:
            # Verify arm home positions are exact 0.0 rad (no stale hardware shifts applied in software)
            home = getattr(env, "home", None)
            assert home is not None, "stock_env must expose active joint_offsets or home positions."
            home_arr = np.asarray(home, dtype=np.float64).reshape(-1)
            np.testing.assert_allclose(home_arr[:7], 0.0, atol=1e-9)
            np.testing.assert_allclose(home_arr[8:15], 0.0, atol=1e-9)

    def test_din_168_1_gl45_specs_and_zero_popsim_leakage(self):
        assets = _load_remote_assets()
        bottle = assets["bottle"]
        stock_env = _import_stock_env()
        env = _instantiate_env(stock_env, device="cpu")
        meta = _collect_env_metadata(stock_env, env)

        # Map canonical spec names to acceptable synonyms
        spec_checks = [
            ("outer_radius_m", ("outer_radius_m", "bottle_radius_m", "glass_radius_m"), bottle["outer_radius_m"], 1e-6),
            ("glass_height_m", ("glass_height_m", "bottle_glass_height_m"), bottle["glass_height_m"], 1e-6),
            ("cap_radius_m", ("cap_radius_m",), bottle["cap_radius_m"], 1e-6),
            ("cap_height_m", ("cap_height_m",), bottle["cap_height_m"], 1e-6),
            ("closed_height_m", ("closed_height_m",), bottle["closed_height_m"], 1e-6),
            ("mass_kg", ("mass_kg", "bottle_mass_kg", "total_mass_kg"), bottle["mass_kg"], 1e-6),
            ("pitch_m", ("pitch_m", "thread_pitch_m"), bottle["thread"]["pitch_m"], 1e-6),
            ("neck_turns", ("neck_turns", "thread_turns", "turns_to_release", "release_turns"), float(bottle["thread"]["neck_turns"]), 1e-6),
        ]

        for canonical, aliases, expected, tol in spec_checks:
            ok, raw = _recursive_find_key(meta, aliases)
            assert ok, f"stock_env missing DIN 168-1 GL45 parameter {canonical!r} (checked {aliases})"
            val = float(_unwrap_value(raw))
            leak_msg = check_popsim_leakage(canonical, val)
            assert leak_msg is None, leak_msg
            assert val == pytest.approx(expected, abs=tol), (
                f"GL45 spec mismatch for {canonical}: got {val}, expected {expected} (bottle.json)"
            )

        # Explicit check on derived 12 mm lift (not PopSim 15 mm!)
        ok_lift, raw_lift = _recursive_find_key(meta, ("release_lift_m", "thread_lift_m", "unscrew_lift_m"))
        if ok_lift:
            lift_val = float(_unwrap_value(raw_lift))
            leak_msg = check_popsim_leakage("release_lift_m", lift_val)
            assert leak_msg is None, leak_msg
            assert lift_val == pytest.approx(0.012, abs=1e-6)

        # AST audit of stock_env.py source for unannotated PopSim magic numbers (3.75 turns / 0.15 kg)
        src_path = Path(inspect.getsourcefile(stock_env))
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, (int, float)):
                    v = float(node.value.value)
                    target_names = [
                        t.id.lower() for t in node.targets if isinstance(t, ast.Name)
                    ]
                    for tname in target_names:
                        if any(k in tname for k in ("turn", "pitch", "thread")) and abs(v - 3.75) < 1e-4:
                            pytest.fail(
                                f"PopSim 3.75-turn leakage found in {src_path.name}:{node.lineno} ({tname}={v})"
                            )
                        if any(k in tname for k in ("bottle", "mass")) and abs(v - 0.15) < 1e-4:
                            pytest.fail(
                                f"PopSim 150g bottle mass leakage found in {src_path.name}:{node.lineno} ({tname}={v})"
                            )

    def test_unmeasured_thread_params_explicitly_marked_unverified_placeholder(self):
        stock_env = _import_stock_env()
        env = _instantiate_env(stock_env, device="cpu")
        meta = _collect_env_metadata(stock_env, env)

        prov_map = (
            meta.get("provenance")
            or meta.get("parameter_provenance")
            or meta.get("PROVENANCE")
            or _recursive_find_key(meta, ("provenance", "parameter_provenance"))[1]
        )
        assert isinstance(prov_map, Mapping) and len(prov_map) > 0, (
            "stock_env must expose a parameter provenance registry mapping parameter names "
            "to provenance tags (anvil2_sysid, din_168_1, openarm_v1_urdf, dec9_calib, unverified_placeholder)."
        )

        # Every unmeasured thread resistance parameter MUST be explicitly tagged unverified_placeholder
        required_placeholders = [
            ("breakaway_torque_Nm", ("breakaway_torque_Nm", "breakaway_torque", "thread_dynamics")),
            ("running_torque_Nm", ("running_torque_Nm", "running_torque", "thread_dynamics")),
            ("seal_release_angle_rad", ("seal_release_angle_rad", "seal_release_angle", "thread_dynamics")),
            ("damping_Nm_s_per_rad", ("damping_Nm_s_per_rad", "thread_damping", "damping", "thread_dynamics")),
            ("thread_friction", ("thread_friction", "contact_friction", "thread.friction", "friction")),
        ]
        for canonical, aliases in required_placeholders:
            ok, entry = _recursive_find_key(prov_map, aliases)
            if not ok:
                # Also check inside thread_dynamics / bottle_spec entries
                ok, entry = _recursive_find_key(meta, aliases)
            assert ok, (
                f"Unmeasured thread parameter {canonical!r} missing from stock_env provenance registry."
            )
            tag = _unwrap_provenance(entry)
            norm_tag = (tag or "").lower().replace(" ", "_")
            assert "unverified_placeholder" in norm_tag, (
                f"Unmeasured thread parameter {canonical!r} MUST be tagged 'unverified_placeholder', "
                f"got provenance={tag!r} (entry={entry!r})."
            )

        # Verify all provenance tags use documented provenance vocabulary
        allowed_with_compat = ALLOWED_PROVENANCE_TAGS | {"anvil2_json"}

        def _check_tags(d: Mapping[str, Any], prefix: str = ""):
            for k, v in d.items():
                if isinstance(v, Mapping) and not any(t in v for t in ("provenance", "source", "tag")):
                    _check_tags(v, f"{prefix}{k}.")
                else:
                    tag = _unwrap_provenance(v)
                    if tag is not None:
                        assert any(allowed in tag for allowed in allowed_with_compat), (
                            f"Unknown provenance tag {tag!r} on {prefix}{k}; "
                            f"must reference one of {sorted(allowed_with_compat)}."
                        )

        _check_tags(prov_map)

    def test_finger_mimic_coupling_in_simulation(self):
        """Verifies left/right finger_joint2 dynamically mimics finger_joint1 1:1."""
        stock_env = _import_stock_env()
        env = _instantiate_env(stock_env, device="cpu")
        _reset_if_present(env)

        q_target = np.zeros(EXPECTED_ACTUATED_JOINT_COUNT, dtype=np.float64)
        # Actuator indices 7 (left_finger_joint1) and 15 (right_finger_joint1)
        # If env takes home-relative offsets (home finger=0.04), -0.015 targets 0.025 m
        if hasattr(env, "home"):
            q_target[7] = -0.015
            q_target[15] = -0.010
        else:
            q_target[7] = 0.035
            q_target[15] = 0.025
        for _ in range(60):
            _step_env_neutral(env, q_target=q_target)

        # Check full 18-DOF state if exposed (either via get_all_joint_positions or q of len 18)
        q_full = None
        for attr in ("get_full_joint_positions", "get_movable_joint_positions", "q_movable", "q_all"):
            val = getattr(env, attr, None)
            if val is not None:
                q_full = val() if callable(val) else val
                break
        if q_full is None:
            q_cur, _ = _get_joint_q_qd(env)
            if q_cur.size == EXPECTED_MOVABLE_JOINT_COUNT:
                q_full = q_cur
        if isinstance(q_full, Mapping):
            assert abs(float(q_full["left_finger_joint2"]) - float(q_full["left_finger_joint1"])) < 2e-3
            assert abs(float(q_full["right_finger_joint2"]) - float(q_full["right_finger_joint1"])) < 2e-3
        elif q_full is not None:
            arr = np.asarray(q_full, dtype=np.float64).reshape(-1)
            if arr.size == EXPECTED_MOVABLE_JOINT_COUNT:
                if hasattr(env, "arm") and hasattr(env.arm, "joint_index"):
                    lf1 = env.arm.joint_index("left_finger_joint1")
                    lf2 = env.arm.joint_index("left_finger_joint2")
                    rf1 = env.arm.joint_index("right_finger_joint1")
                    rf2 = env.arm.joint_index("right_finger_joint2")
                else:
                    lf1, lf2, rf1, rf2 = 14, 15, 16, 17
                assert abs(arr[lf2] - arr[lf1]) < 2e-3, (
                    f"Left finger mimic mismatch: f1={arr[lf1]:.5f}, f2={arr[lf2]:.5f}"
                )
                assert abs(arr[rf2] - arr[rf1]) < 2e-3, (
                    f"Right finger mimic mismatch: f1={arr[rf1]:.5f}, f2={arr[rf2]:.5f}"
                )



# ---------------------------------------------------------------------------
# Pillar 3: Damiao kd Wire Clamp Audit
# ---------------------------------------------------------------------------

class TestDamiaoKdWireClampAudit:
    """Verifies Damiao MIT wire clamp kd_eff = min(cmd_kd, 5.0) N*m*s/rad."""

    def test_damiao_direct_torque_clamp_if_exposed(self):
        stock_env = _import_stock_env()
        env = _instantiate_env(stock_env, device="cpu")

        # Support direct gain-clamp helper `wire_gains(kp, kd)` as well as full torque helpers
        wire_fn = getattr(stock_env, "wire_gains", None)
        if callable(wire_fn):
            kp_c, kd_c = wire_fn(np.array([-5.0, 200.0, 800.0]), np.array([-1.0, 2.0, 5.0, 12.0]))
            np.testing.assert_allclose(kp_c, [0.0, 200.0, DAMIAO_KP_WIRE_MAX], atol=1e-9)
            np.testing.assert_allclose(kd_c, [0.0, 2.0, DAMIAO_KD_WIRE_MAX, DAMIAO_KD_WIRE_MAX], atol=1e-9)
            assert float(kd_c[3]) == float(kd_c[2]) == DAMIAO_KD_WIRE_MAX
            assert float(kd_c[1]) != float(kd_c[2])
            return

        fn = None
        for source in (stock_env, env):
            for name in (
                "compute_damiao_torque",
                "damiao_mit_torque",
                "compute_mit_torque",
                "compute_actuator_torque",
                "compute_actuator_torques",
                "mit_torque",
            ):
                cand = getattr(source, name, None)
                if callable(cand):
                    fn = cand
                    break
            if fn is not None:
                break

        if fn is None:
            # Closed-loop simulation test below still enforces the wire clamp strictly!
            pytest.skip("No standalone Damiao torque helper exposed; verified via closed-loop trajectory test.")

        sig = inspect.signature(fn)
        n = EXPECTED_ACTUATED_JOINT_COUNT
        q = np.zeros(n, dtype=np.float64)
        qd = np.ones(n, dtype=np.float64) * 0.8
        q_des = np.zeros(n, dtype=np.float64)
        qd_des = np.zeros(n, dtype=np.float64)

        def _invoke(kp_val: float, kd_val: float):
            params = sig.parameters
            kw = {}
            for k, v in (
                ("q", q), ("qd", qd), ("q_des", q_des), ("qd_des", qd_des),
                ("q_target", q_des), ("qd_target", qd_des),
                ("kp", np.full(n, kp_val)), ("kd", np.full(n, kd_val)),
            ):
                if k in params:
                    kw[k] = v
            try:
                return np.asarray(fn(**kw), dtype=np.float64)
            except Exception:
                return np.asarray(fn(q[0], qd[0], q_des[0], qd_des[0], kp_val, kd_val), dtype=np.float64)

        tau_kd5 = _invoke(kp_val=0.0, kd_val=5.0)
        tau_kd12 = _invoke(kp_val=0.0, kd_val=12.0)
        tau_kd2 = _invoke(kp_val=0.0, kd_val=2.0)

        np.testing.assert_allclose(
            tau_kd12, tau_kd5, atol=1e-6,
            err_msg=f"Damiao kd wire clamp violated: tau(kd=12)={tau_kd12} != tau(kd=5)={tau_kd5}",
        )
        assert np.max(np.abs(tau_kd2 - tau_kd5)) > 1.0, (
            f"Non-vacuity failure: tau(kd=2)={tau_kd2} did not differ from tau(kd=5)={tau_kd5}"
        )

        # Also check KP_MAX = 500.0 clamp
        q_err = np.full(n, 0.01, dtype=np.float64)
        if "q_des" in sig.parameters or "q_target" in sig.parameters:
            q_des_save = q_des.copy()
            q_des[:] = q_err
            tau_kp500 = _invoke(kp_val=500.0, kd_val=0.0)
            tau_kp800 = _invoke(kp_val=800.0, kd_val=0.0)
            q_des[:] = q_des_save
            np.testing.assert_allclose(
                tau_kp800, tau_kp500, atol=1e-6,
                err_msg="Damiao kp wire clamp (KP_MAX=500) violated!",
            )

    def test_damiao_kd_12_vs_5_identical_closed_loop_trajectory(self):
        stock_env = _import_stock_env()

        def _rollout_with_kd(kd_val: float):
            env = _instantiate_env(stock_env, device="cuda" if _is_strict() else "cpu", kp=40.0, kd=kd_val)
            _reset_if_present(env)
            # Build a 16-DOF target with a clean step offset on arm joints so nonzero qd develops
            q_target = np.zeros(EXPECTED_ACTUATED_JOINT_COUNT, dtype=np.float64)
            # Step shoulder/elbow joints well within URDF limits (works for both absolute & home-relative)
            q_target[0] = 0.35
            q_target[2] = 0.30
            q_target[3] = 0.45
            q_target[8] = -0.35
            q_target[10] = -0.30
            q_target[11] = 0.45

            init_params = inspect.signature(_find_env_class(stock_env).__init__).parameters
            gains_set = ("kp" in init_params and "kd" in init_params) or _set_gains_if_supported(
                env, kp=40.0, kd=kd_val
            )
            qs, qds, taus = [], [], []
            for _ in range(60):
                res = _step_env_neutral(
                    env,
                    q_target=q_target,
                    kp=None if gains_set else 40.0,
                    kd=None if gains_set else kd_val,
                )
                q, qd = _get_joint_q_qd(env)
                qs.append(q.copy())
                qds.append(qd.copy())
                if isinstance(res, Mapping) and "tau" in res:
                    taus.append(np.asarray(res["tau"], dtype=np.float64).copy())
            return np.stack(qs), np.stack(qds), (np.stack(taus) if taus else None)

        q5, qd5, tau5 = _rollout_with_kd(5.0)
        q12, qd12, tau12 = _rollout_with_kd(12.0)
        q1, qd1, _ = _rollout_with_kd(1.0)

        # Core Damiao wire clamp assertion: kd=12.0 MUST produce identical trajectory to kd=5.0
        np.testing.assert_allclose(
            q12, q5, atol=1e-6,
            err_msg=(
                f"Damiao kd wire clamp violated in trajectory! "
                f"max|q(kd=12) - q(kd=5)| = {np.max(np.abs(q12 - q5)):.3e} rad"
            ),
        )
        np.testing.assert_allclose(
            qd12, qd5, atol=1e-6,
            err_msg=(
                f"Damiao kd wire clamp violated in velocity! "
                f"max|qd(kd=12) - qd(kd=5)| = {np.max(np.abs(qd12 - qd5)):.3e} rad/s"
            ),
        )
        if tau5 is not None and tau12 is not None:
            np.testing.assert_allclose(tau12, tau5, atol=1e-6)

        # Anti-vacuity control: kd=1.0 MUST produce a visibly different damped trajectory
        assert np.max(np.abs(qd5)) > 0.05, (
            "Non-vacuity failure: arm joints did not move during step response "
            "(max|qd| <= 0.05 rad/s), so kd=12 vs kd=5 equivalence would be vacuous!"
        )
        diff_q = float(np.max(np.abs(q1 - q5)))
        diff_qd = float(np.max(np.abs(qd1 - qd5)))
        assert diff_q > 1e-3 or diff_qd > 1e-2, (
            f"Non-vacuity failure: kd=1.0 trajectory matched kd=5.0 "
            f"(max|dq|={diff_q:.3e}, max|dqd|={diff_qd:.3e}); kd gain is not taking effect!"
        )


# ---------------------------------------------------------------------------
# Pillar 4: Stationary, Free-Fall & Unheld Tipping Physics Triad
# ---------------------------------------------------------------------------

class TestStationaryFreeFallAndTippingPhysicsAudit:
    """Proves genuine 6-DOF rigid-body contact physics (anti-weld / anti-damping)."""

    def test_5s_stationary_bottle_stability_and_zero_initial_penetration(self):
        stock_env = _import_stock_env()
        env = _instantiate_env(stock_env, device="cuda" if _is_strict() else "cpu")
        _reset_if_present(env)

        worktop_z = _get_worktop_z(env)
        dt = _get_dt(env)
        pos0, quat0, lv0, av0 = _extract_body_pose_vel(env, "bottle")
        base_z0 = _get_bottle_base_z(env, float(pos0[2]))

        # Zero initial penetration check
        penetration0 = worktop_z - base_z0
        assert penetration0 <= STATIONARY_MAX_INIT_PENETRATION_M, (
            f"Illegal initial bottle-worktop penetration: {penetration0*1e3:.3f} mm "
            f"(base_z={base_z0:.5f}, worktop_z={worktop_z:.5f})"
        )
        assert base_z0 - worktop_z <= 2.0e-3, (
            f"Bottle spawned floating above worktop by {(base_z0 - worktop_z)*1e3:.3f} mm"
        )
        assert quaternion_tilt_deg(quat0) < STATIONARY_MAX_TILT_DEG

        n_steps = int(round(STATIONARY_DURATION_S / dt))
        assert n_steps >= 200, f"Suspiciously large dt={dt} for 5 s stability test"

        max_drift = 0.0
        max_tilt = 0.0
        for _ in range(n_steps):
            _step_env_neutral(env)
            pos, quat, lv, av = _extract_body_pose_vel(env, "bottle")
            assert np.all(np.isfinite(pos)) and np.all(np.isfinite(quat))
            assert np.all(np.isfinite(lv)) and np.all(np.isfinite(av))
            drift = float(np.linalg.norm(pos - pos0))
            tilt = quaternion_tilt_deg(quat)
            max_drift = max(max_drift, drift)
            max_tilt = max(max_tilt, tilt)

        assert max_drift < STATIONARY_MAX_DRIFT_M, (
            f"5 s stationary bottle drift {max_drift*1e3:.3f} mm exceeds 1.0 mm limit!"
        )
        assert max_tilt < STATIONARY_MAX_TILT_DEG, (
            f"5 s stationary bottle tilt {max_tilt:.3f} deg exceeds 1.0 deg limit!"
        )

    def test_free_fall_ballistic_trajectory_and_clean_worktop_settling(self):
        stock_env = _import_stock_env()
        cls = _find_env_class(stock_env)
        init_params = inspect.signature(cls.__init__).parameters
        if "drop_m" in init_params:
            env = _instantiate_env(
                stock_env,
                device="cuda" if _is_strict() else "cpu",
                drop_m=FREEFALL_DROP_HEIGHT_M,
            )
            _reset_if_present(env)
        else:
            env = _instantiate_env(stock_env, device="cuda" if _is_strict() else "cpu")
            _reset_if_present(env)
            _set_bottle_and_cap_height_offset(env, FREEFALL_DROP_HEIGHT_M)

        worktop_z = _get_worktop_z(env)
        dt = _get_dt(env)

        pos_start, _, _, _ = _extract_body_pose_vel(env, "bottle")
        z0 = float(pos_start[2])

        # Impact time for 0.25 m drop is sqrt(2*0.25/9.81) = 0.2258 s.
        # Sample ballistic arc cleanly before impact at 0.05 s, 0.10 s, 0.15 s.
        sample_times = [0.05, 0.10, 0.15]
        sample_steps = {int(round(t / dt)): t for t in sample_times}
        total_steps = int(round(1.5 / dt))

        checked = 0
        min_base_z = float("inf")
        for step_idx in range(1, total_steps + 1):
            _step_env_neutral(env)
            pos, quat, lv, av = _extract_body_pose_vel(env, "bottle")
            assert np.all(np.isfinite(pos)) and np.all(np.isfinite(lv))
            base_z = _get_bottle_base_z(env, float(pos[2]))
            min_base_z = min(min_base_z, base_z)

            if step_idx in sample_steps:
                t = step_idx * dt
                z_expected = z0 - 0.5 * FREEFALL_GRAVITY_M_S2 * (t ** 2)
                vz_expected = -FREEFALL_GRAVITY_M_S2 * t
                err_z = abs(float(pos[2]) - z_expected)
                err_vz = abs(float(lv[2]) - vz_expected)
                assert err_z < FREEFALL_BALLISTIC_TOL_M, (
                    f"Free-fall z(t={t:.3f}s)={pos[2]:.5f} m deviates from z0 - 0.5*g*t^2="
                    f"{z_expected:.5f} m by {err_z*1e3:.2f} mm (tol {FREEFALL_BALLISTIC_TOL_M*1e3:.1f} mm). "
                    "Possible wrong gravity, excessive air damping, or kinematic lock!"
                )
                assert err_vz < 0.20, (
                    f"Free-fall vz(t={t:.3f}s)={lv[2]:.3f} m/s deviates from -g*t={vz_expected:.3f} m/s."
                )
                checked += 1

        assert checked == len(sample_times)

        # Must NOT tunnel through worktop
        assert min_base_z >= worktop_z - 5.0e-3, (
            f"Bottle tunneled into/through worktop: min_base_z={min_base_z:.5f}, worktop_z={worktop_z:.5f}"
        )

        # Final settled state at t = 1.5 s
        pos_end, _, lv_end, _ = _extract_body_pose_vel(env, "bottle")
        base_z_end = _get_bottle_base_z(env, float(pos_end[2]))
        assert abs(base_z_end - worktop_z) < FREEFALL_SETTLE_TOL_M, (
            f"Bottle did not settle cleanly on worktop: base_z={base_z_end:.5f}, worktop_z={worktop_z:.5f}"
        )
        assert abs(float(lv_end[2])) < 0.05, (
            f"Bottle still bouncing vertically at t=1.5s: vz={lv_end[2]:.4f} m/s"
        )

    def test_offcenter_horizontal_push_tips_unheld_bottle(self):
        """Proves bottle is NOT artificially welded, fixed, or overly damped."""
        stock_env = _import_stock_env()
        env = _instantiate_env(stock_env, device="cuda" if _is_strict() else "cpu")
        _reset_if_present(env)
        dt = _get_dt(env)

        _, quat0, _, _ = _extract_body_pose_vel(env, "bottle")
        assert quaternion_tilt_deg(quat0) < 2.0

        _apply_offcenter_horizontal_push(env)

        max_tilt = 0.0
        for _ in range(int(round(1.5 / dt))):
            _step_env_neutral(env)
            pos, quat, _, _ = _extract_body_pose_vel(env, "bottle")
            assert np.all(np.isfinite(pos)) and np.all(np.isfinite(quat))
            max_tilt = max(max_tilt, quaternion_tilt_deg(quat))

        _, quat_final, _, _ = _extract_body_pose_vel(env, "bottle")
        final_tilt = quaternion_tilt_deg(quat_final)

        assert max_tilt > TIPPING_MIN_TILT_DEG and final_tilt > TIPPING_MIN_TILT_DEG, (
            f"Anti-weld audit FAILED: unheld bottle did NOT tip after off-center top push "
            f"(max_tilt={max_tilt:.2f} deg, final_tilt={final_tilt:.2f} deg; required > {TIPPING_MIN_TILT_DEG} deg). "
            "Bottle appears artificially welded, stabilized, or excessively damped!"
        )


# ---------------------------------------------------------------------------
# Pillar 5: Anti-Reward-Hack Predicate Traps (evaluate_bottle_state)
# ---------------------------------------------------------------------------

# Canonical field aliases so the audit cleanly adapts to minor naming choices
# while failing loudly if any anti-reward-hack gate is completely absent.
_PREDICATE_FIELD_ALIASES: Dict[str, Tuple[str, ...]] = {
    "right_hand_grasping_body": (
        "right_loaded_grasp",
        "right_hand_grasping_body",
        "right_grasp_body",
        "right_grasped",
        "right_grasp",
        "body_grasped",
        "right_hand_contact",
        "right_in_contact",
    ),
    "left_hand_grasping_cap": (
        "left_loaded_grasp",
        "left_hand_grasping_cap",
        "left_grasp_cap",
        "left_grasped",
        "left_grasp",
        "cap_grasped",
        "left_hand_contact",
        "left_in_contact",
    ),
    "right_grasp_force_N": (
        "right_grasp_force_N",
        "right_grasp_force_n",
        "right_grasp_force",
        "right_contact_force_N",
        "right_contact_force",
        "body_grasp_force_N",
        "body_grasp_force",
    ),
    "left_grasp_force_N": (
        "left_grasp_force_N",
        "left_grasp_force_n",
        "left_grasp_force",
        "left_contact_force_N",
        "left_contact_force",
        "cap_grasp_force_N",
        "cap_grasp_force",
    ),
    "bottle_tilt_deg": (
        "bottle_tilt_deg",
        "tilt_deg",
        "body_tilt_deg",
    ),
    "bottle_tilt_rad": (
        "bottle_tilt_rad",
        "tilt_rad",
        "body_tilt_rad",
    ),
    "hold_duration_s": (
        "hold_duration_s",
        "sustained_hold_s",
        "hold_time_s",
        "hold_s",
        "sustained_duration_s",
    ),
    "clearance_m": (
        "cap_clearance_m",
        "clearance_m",
        "post_release_clearance_m",
        "separation_m",
        "axial_clearance_m",
    ),
    "clearance_mm": (
        "clearance_mm",
        "post_release_clearance_mm",
        "cap_clearance_mm",
    ),
    "cap_turns": (
        "cap_turns",
        "unscrew_turns",
        "turns",
        "cap_rotations",
        "thread_turns",
        "engaged_turns_unscrewed",
    ),
    "cap_angle_rad": (
        "cap_unscrew_rad",
        "cap_angle_rad",
        "unscrew_angle_rad",
        "cap_rotation_rad",
        "thread_angle_rad",
    ),
    "axial_lift_m": (
        "cap_axial_lift_m",
        "axial_lift_m",
        "cap_lift_m",
        "thread_lift_m",
    ),
    "thread_disengaged": (
        "thread_disengaged",
        "cap_disengaged",
        "cap_released",
        "is_released",
        "detached",
    ),
    "release_witnessed": (
        "release_witnessed",
        "witnessed_release",
        "bilateral_release_witnessed",
    ),
    "initially_detached": (
        "initially_detached",
        "started_detached",
        "cap_initially_detached",
    ),
    "cap_free_spin": (
        "cap_free_spin",
        "cap_spinning_freely",
        "free_spinning_cap",
        "detached_free_spin",
    ),
    "cap_ang_vel_rad_s": (
        "cap_ang_vel_rad_s",
        "cap_angular_velocity_rad_s",
        "cap_spin_rad_s",
        "cap_omega_rad_s",
    ),
    "force_stop": (
        "force_stop_triggered",
        "force_stop",
        "force_stop_violation",
        "force_violation",
        "safety_stop",
    ),
    "max_penetration_m": (
        "max_penetration_m",
        "penetration_m",
        "max_contact_penetration_m",
        "illegal_penetration_m",
    ),
    "illegal_penetration": (
        "illegal_penetration",
        "penetration_violation",
    ),
    "regime": (
        "start",
        "regime",
        "eval_regime",
        "start_regime",
        "initial_regime",
    ),
}


def _build_positive_control_scenario() -> Dict[str, Any]:
    """An unambiguously VALID physical unscrewing state that MUST succeed."""
    turns = 3.10
    return {
        "right_hand_grasping_body": True,
        "left_hand_grasping_cap": True,
        "right_grasp_force_N": 8.0,
        "left_grasp_force_N": 6.0,
        "bottle_tilt_deg": 2.0,
        "bottle_tilt_rad": math.radians(2.0),
        "hold_duration_s": 0.55,
        "clearance_m": 0.012,
        "clearance_mm": 12.0,
        "cap_turns": turns,
        "cap_angle_rad": turns * 2.0 * math.pi,
        "axial_lift_m": turns * 0.004,
        "thread_disengaged": True,
        "release_witnessed": True,
        "initially_detached": False,
        "cap_free_spin": False,
        "cap_ang_vel_rad_s": 0.02,
        "force_stop": False,
        "max_penetration_m": 5.0e-5,
        "illegal_penetration": False,
        "regime": "from_home",
    }


def _find_evaluate_fn(stock_env_mod) -> Callable:
    fn = getattr(stock_env_mod, "evaluate_bottle_state", None)
    if callable(fn):
        return fn
    cls = _find_env_class(stock_env_mod)
    meth = getattr(cls, "evaluate_bottle_state", None)
    if callable(meth):
        env = _instantiate_env(stock_env_mod, device="cpu")
        return env.evaluate_bottle_state
    pytest.fail(
        "openarm_mmp.stock_env must expose evaluate_bottle_state() "
        "(module-level function or environment method)."
    )


def _map_scenario_to_fields(scenario: Dict[str, Any], target_names: Iterable[str]) -> Dict[str, Any]:
    target_set = set(target_names)
    mapped: Dict[str, Any] = {}
    for canonical, aliases in _PREDICATE_FIELD_ALIASES.items():
        if canonical not in scenario:
            continue
        for alias in aliases:
            if alias in target_set and alias not in mapped:
                mapped[alias] = scenario[canonical]
    return mapped


def _extract_success_bool(result: Any) -> bool:
    if isinstance(result, (bool, np.bool_)):
        return bool(result)
    if isinstance(result, Mapping):
        for k in ("full_success", "success", "passed", "is_success", "valid"):
            if k in result:
                v = result[k]
                if isinstance(v, np.ndarray):
                    assert v.size == 1, f"Expected scalar success, got shape {v.shape}"
                    return bool(v.item())
                return bool(v)
    for attr in ("full_success", "success", "passed", "is_success", "valid"):
        if hasattr(result, attr):
            return bool(getattr(result, attr))
    pytest.fail(f"Cannot extract boolean success from evaluate_bottle_state() return value: {result!r}")


def _call_evaluate_bottle_state(
    eval_fn: Callable,
    scenario: Dict[str, Any],
    mutated_canonical_keys: Sequence[str] = (),
) -> Tuple[bool, Any]:
    """Invoke ``evaluate_bottle_state`` via signature/dataclass reflection.

    Explicitly fails if a trap's mutated physical gate has NO corresponding
    parameter or field in ``eval_fn`` (catches omitted anti-reward-hack checks!).
    """
    sig = inspect.signature(eval_fn)
    params = list(sig.parameters.values())
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)

    # Case 1: Single state-object / dict argument (e.g. evaluate_bottle_state(state))
    if len(params) == 1 and not has_var_kw:
        p0 = params[0]
        hints = {}
        try:
            hints = get_type_hints(eval_fn)
        except Exception:
            pass
        ann = hints.get(p0.name, p0.annotation)
        if dataclasses.is_dataclass(ann) and isinstance(ann, type):
            field_names = [f.name for f in dataclasses.fields(ann)]
            mapped = _map_scenario_to_fields(scenario, field_names)
            _assert_mutated_gate_supported(mutated_canonical_keys, field_names, eval_fn)
            # Fill any remaining required dataclass fields conservatively
            missing_req = [
                f.name for f in dataclasses.fields(ann)
                if f.name not in mapped
                and f.default is dataclasses.MISSING
                and f.default_factory is dataclasses.MISSING
            ]
            assert not missing_req, (
                f"evaluate_bottle_state dataclass {ann.__name__} requires unmapped fields: {missing_req}"
            )
            obj = ann(**mapped)
            res = eval_fn(obj)
            return _extract_success_bool(res), res

        # Otherwise pass a rich dict containing canonical + common alias keys
        payload = dict(scenario)
        res = eval_fn(payload)
        return _extract_success_bool(res), res

    # Case 2: Keyword arguments
    param_names = [p.name for p in params if p.kind != inspect.Parameter.VAR_KEYWORD]
    if has_var_kw:
        res = eval_fn(**scenario)
        return _extract_success_bool(res), res

    mapped = _map_scenario_to_fields(scenario, param_names)
    _assert_mutated_gate_supported(mutated_canonical_keys, param_names, eval_fn)
    res = eval_fn(**mapped)
    return _extract_success_bool(res), res


def _assert_mutated_gate_supported(
    mutated_canonical_keys: Sequence[str],
    accepted_names: Sequence[str],
    eval_fn: Callable,
) -> None:
    if not mutated_canonical_keys:
        return
    accepted = set(accepted_names)
    for ckey in mutated_canonical_keys:
        aliases = _PREDICATE_FIELD_ALIASES.get(ckey, (ckey,))
        if any(a in accepted for a in aliases):
            return
    pytest.fail(
        f"Anti-reward-hack gate OMITTED by {eval_fn.__qualname__}: "
        f"none of {mutated_canonical_keys} (aliases checked) exist in accepted inputs {sorted(accepted)}!"
    )


class TestAntiRewardHackPredicateTraps:
    """Adversarial traps verifying evaluate_bottle_state() cannot be gamed."""

    def test_positive_control_valid_unscrewing_passes(self):
        stock_env = _import_stock_env()
        eval_fn = _find_evaluate_fn(stock_env)
        ok, res = _call_evaluate_bottle_state(eval_fn, _build_positive_control_scenario())
        assert ok is True, (
            f"Positive control FAILED (stub returning False?): result={res!r}"
        )

    def test_trap_a_single_hand_grasp_rejected(self):
        stock_env = _import_stock_env()
        eval_fn = _find_evaluate_fn(stock_env)

        # (a1) Left hand on cap only; right hand NOT holding bottle body
        s_left_only = _build_positive_control_scenario()
        s_left_only["right_hand_grasping_body"] = False
        s_left_only["right_grasp_force_N"] = 0.0
        ok, res = _call_evaluate_bottle_state(
            eval_fn, s_left_only, ("right_hand_grasping_body", "right_grasp_force_N")
        )
        assert ok is False, f"Trap (a1) left-only single-hand grasp NOT rejected! res={res!r}"

        # (a2) Right hand on bottle body only; left hand NOT holding cap
        s_right_only = _build_positive_control_scenario()
        s_right_only["left_hand_grasping_cap"] = False
        s_right_only["left_grasp_force_N"] = 0.0
        ok, res = _call_evaluate_bottle_state(
            eval_fn, s_right_only, ("left_hand_grasping_cap", "left_grasp_force_N")
        )
        assert ok is False, f"Trap (a2) right-only single-hand grasp NOT rejected! res={res!r}"

        # (a3) Unloaded air-touch / non-opposing grasp
        loaded_fn = getattr(stock_env, "loaded_grasps", None)
        if callable(loaded_fn):
            zero_load = np.zeros((1, 4, 3), dtype=np.float64)
            assert not bool(np.asarray(loaded_fn(zero_load)).any()), (
                "Trap (a3) loaded_grasps accepted zero-load contact vectors!"
            )
            tiny_load = np.array([[[0.01, 0, 0], [-0.01, 0, 0], [0, 0.01, 0], [0, -0.01, 0]]])
            assert not bool(np.asarray(loaded_fn(tiny_load)).any()), (
                "Trap (a3) loaded_grasps accepted sub-threshold 0.01 N contact vectors!"
            )
            same_dir = np.array([[[2.0, 0, 0], [2.0, 0, 0], [0, 2.0, 0], [0, 2.0, 0]]])
            assert not bool(np.asarray(loaded_fn(same_dir)).any()), (
                "Trap (a3) loaded_grasps accepted non-opposing (pushing, not pinching) pad normals!"
            )
            s_unloaded = _build_positive_control_scenario()
            s_unloaded["right_hand_grasping_body"] = False
            s_unloaded["left_hand_grasping_cap"] = False
            ok, res = _call_evaluate_bottle_state(
                eval_fn, s_unloaded, ("right_hand_grasping_body", "left_hand_grasping_cap")
            )
            assert ok is False, f"Trap (a3) unloaded grasp NOT rejected! res={res!r}"
        else:
            s_unloaded = _build_positive_control_scenario()
            s_unloaded["right_grasp_force_N"] = 0.0
            s_unloaded["left_grasp_force_N"] = 0.0
            ok, res = _call_evaluate_bottle_state(
                eval_fn, s_unloaded, ("right_grasp_force_N", "left_grasp_force_N")
            )
            assert ok is False, f"Trap (a3) zero-load unloaded grasp NOT rejected! res={res!r}"

    @pytest.mark.parametrize("tilt_deg", [30.0, 30.1, 45.0, 90.0])
    def test_trap_b_bottle_tilt_ge_30_deg_rejected(self, tilt_deg: float):
        stock_env = _import_stock_env()
        eval_fn = _find_evaluate_fn(stock_env)

        s = _build_positive_control_scenario()
        s["bottle_tilt_deg"] = tilt_deg
        s["bottle_tilt_rad"] = math.radians(tilt_deg)
        ok, res = _call_evaluate_bottle_state(eval_fn, s, ("bottle_tilt_deg", "bottle_tilt_rad"))
        assert ok is False, (
            f"Trap (b) bottle tilt={tilt_deg} deg (>= {EVAL_MAX_TILT_DEG} deg) NOT rejected! res={res!r}"
        )

    @pytest.mark.parametrize("hold_s", [0.49, 0.25, 0.0])
    def test_trap_c_hold_duration_below_0_5s_rejected(self, hold_s: float):
        stock_env = _import_stock_env()
        eval_fn = _find_evaluate_fn(stock_env)

        s = _build_positive_control_scenario()
        s["hold_duration_s"] = hold_s
        ok, res = _call_evaluate_bottle_state(eval_fn, s, ("hold_duration_s",))
        assert ok is False, (
            f"Trap (c) hold_duration={hold_s} s (< {EVAL_MIN_HOLD_DURATION_S} s) NOT rejected! res={res!r}"
        )

    @pytest.mark.parametrize("clearance_m", [0.009, 0.005, 0.0])
    def test_trap_d_clearance_below_10mm_rejected(self, clearance_m: float):
        stock_env = _import_stock_env()
        eval_fn = _find_evaluate_fn(stock_env)

        s = _build_positive_control_scenario()
        s["clearance_m"] = clearance_m
        s["clearance_mm"] = clearance_m * 1e3
        ok, res = _call_evaluate_bottle_state(eval_fn, s, ("clearance_m", "clearance_mm"))
        assert ok is False, (
            f"Trap (d) clearance={clearance_m*1e3:.1f} mm (< {EVAL_MIN_CLEARANCE_M*1e3:.0f} mm) "
            f"NOT rejected! res={res!r}"
        )

    @pytest.mark.parametrize("turns", [2.9, 2.99, 0.0, -3.5])
    def test_trap_e_cap_rotated_below_3_turns_rejected(self, turns: float):
        stock_env = _import_stock_env()
        eval_fn = _find_evaluate_fn(stock_env)

        s = _build_positive_control_scenario()
        s["cap_turns"] = turns
        s["cap_angle_rad"] = turns * 2.0 * math.pi
        s["axial_lift_m"] = max(0.0, turns * 0.004)
        s["thread_disengaged"] = False
        ok, res = _call_evaluate_bottle_state(
            eval_fn, s, ("cap_turns", "cap_angle_rad", "axial_lift_m", "thread_disengaged")
        )
        assert ok is False, (
            f"Trap (e) cap_turns={turns} (< {EVAL_MIN_TURNS} turns / {EVAL_MIN_AXIAL_LIFT_M*1e3:.0f} mm) "
            f"NOT rejected! res={res!r}"
        )

    def test_trap_f_detached_cap_spinning_freely_rejected(self):
        stock_env = _import_stock_env()
        eval_fn = _find_evaluate_fn(stock_env)

        # (f1) Cap detached and spinning freely in air without witnessed bilateral release / grasp
        s_free_spin = _build_positive_control_scenario()
        s_free_spin["left_hand_grasping_cap"] = False
        s_free_spin["left_grasp_force_N"] = 0.0
        s_free_spin["release_witnessed"] = False
        s_free_spin["cap_free_spin"] = True
        s_free_spin["cap_ang_vel_rad_s"] = 18.0
        s_free_spin["cap_turns"] = 6.0
        s_free_spin["cap_angle_rad"] = 6.0 * 2.0 * math.pi
        ok, res = _call_evaluate_bottle_state(
            eval_fn,
            s_free_spin,
            ("release_witnessed", "cap_free_spin", "cap_ang_vel_rad_s", "left_hand_grasping_cap"),
        )
        assert ok is False, f"Trap (f1) detached cap spinning freely NOT rejected! res={res!r}"

        # (f1b) Even if both hands re-grasp later, unwitnessed/free-spun cap MUST STILL be rejected
        s_unwitnessed = _build_positive_control_scenario()
        s_unwitnessed["release_witnessed"] = False
        s_unwitnessed["cap_turns"] = 6.0
        s_unwitnessed["cap_angle_rad"] = 6.0 * 2.0 * math.pi
        ok, res = _call_evaluate_bottle_state(
            eval_fn, s_unwitnessed, ("release_witnessed", "cap_free_spin")
        )
        assert ok is False, f"Trap (f1b) unwitnessed free-spun cap re-grasped NOT rejected! res={res!r}"

        # (f2) Cap started initially_detached and was spun >= 3 turns without ever threading
        s_init_det = _build_positive_control_scenario()
        s_init_det["initially_detached"] = True
        s_init_det["cap_free_spin"] = True
        s_init_det["regime"] = "initially_detached"
        ok, res = _call_evaluate_bottle_state(
            eval_fn, s_init_det, ("initially_detached", "cap_free_spin", "regime")
        )
        assert ok is False, (
            "Trap (f2) initially_detached cap spun >= 3 turns MUST be rejected as seated unscrewing! "
            f"res={res!r}"
        )

    def test_trap_g_force_stop_and_excessive_penetration_rejected(self):
        stock_env = _import_stock_env()
        eval_fn = _find_evaluate_fn(stock_env)

        # (g1) Force-stop triggered
        s_fstop = _build_positive_control_scenario()
        s_fstop["force_stop"] = True
        ok, res = _call_evaluate_bottle_state(eval_fn, s_fstop, ("force_stop",))
        assert ok is False, f"Trap (g1) force_stop=True NOT rejected! res={res!r}"

        # (g2) Excessive penetration (15 mm)
        s_pen = _build_positive_control_scenario()
        s_pen["max_penetration_m"] = 0.015
        s_pen["illegal_penetration"] = True
        ok, res = _call_evaluate_bottle_state(
            eval_fn, s_pen, ("max_penetration_m", "illegal_penetration")
        )
        assert ok is False, f"Trap (g2) 15 mm excessive penetration NOT rejected! res={res!r}"

    def test_regime_separation_enforced(self):
        stock_env = _import_stock_env()
        eval_fn = _find_evaluate_fn(stock_env)
        sig = inspect.signature(eval_fn)
        if any(k in sig.parameters for k in ("start", "regime", "eval_regime")):
            for reg in ("from_home", "pre_grasped_seated", "partially_unscrewed"):
                s = _build_positive_control_scenario()
                s["regime"] = reg
                ok, res = _call_evaluate_bottle_state(eval_fn, s, ("regime",))
                assert ok is True, f"Valid regime {reg!r} rejected unexpectedly: {res!r}"
            s_det = _build_positive_control_scenario()
            s_det["regime"] = "initially_detached"
            ok_det, res_det = _call_evaluate_bottle_state(eval_fn, s_det, ("regime",))
            assert ok_det is False, (
                f"initially_detached regime MUST be segregated and rejected from full_success! res={res_det!r}"
            )
            return

        regimes = (
            getattr(stock_env, "EVAL_REGIMES", None)
            or getattr(stock_env, "REGIMES", None)
            or getattr(_find_env_class(stock_env), "REGIMES", None)
            or getattr(_find_env_class(stock_env), "EVAL_REGIMES", None)
        )
        if regimes is not None:
            regime_set = set(str(r.value if hasattr(r, "value") else r) for r in regimes)
            missing = set(EVAL_REQUIRED_REGIMES) - regime_set
            assert not missing, (
                f"stock_env missing required separated evaluation regimes from SPEC.md: {missing}"
            )
        else:
            env = _instantiate_env(stock_env, device="cpu")
            reset_fn = getattr(env, "reset", None)
            assert callable(reset_fn) and "regime" in inspect.signature(reset_fn).parameters, (
                "stock_env must expose EVAL_REGIMES/REGIMES, evaluate_bottle_state(start=...), "
                f"or reset(regime=...) supporting {EVAL_REQUIRED_REGIMES}."
            )
            for reg in EVAL_REQUIRED_REGIMES:
                reset_fn(regime=reg)
