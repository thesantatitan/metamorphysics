"""Offline, free-space bimanual twin. Measured states after reset are scoring only."""

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import mujoco as mj
import numpy as np

from .sysid import (
    ARMS,
    CACHE,
    CONFIG,
    JAW_SCALE,
    JAWS,
    KD_MAX,
    KP_MAX,
    MJ_ARMS,
    MJ_JAWS,
    SIDES,
    check_manifest,
    excitation,
    fit,
    load_model,
    read_episode,
    urdf_q,
)

WORKCELL = json.loads((CONFIG / "workcell_config.json").read_text())
DEFAULTS = WORKCELL["replay"]


def motor_torque(q_sim, qd_sim, q_des, qd_des, kp, kd, tau_ff):
    """Damiao MIT in motor coordinates for both arms and both jaws."""
    return (
        np.clip(kp, 0, KP_MAX) * (q_des - q_sim)
        + np.clip(kd, 0, KD_MAX) * (qd_des - qd_sim)
        + tau_ff
    )


@dataclass
class Prediction:
    q: np.ndarray
    qd: np.ndarray
    tcp: np.ndarray
    jaw_torque: np.ndarray


def tcp_points(data):
    return np.stack([data.body(f"{s}_hand_tcp").xpos for s in SIDES])


def simulate(e, params, model=None):
    """ZOH commands on [t_i,t_i+1), exact endpoint, no resetting at segment boundaries."""
    model = load_model() if model is None else model
    joints = params["joints"]
    scale = np.asarray(params["gravity"]["scale"])
    model.dof_armature[MJ_ARMS] = [j["armature_kg_m2"] for j in joints]
    model.dof_frictionloss[MJ_ARMS] = [j["coulomb_nm"] for j in joints]
    model.dof_damping[MJ_ARMS] = [j["viscous_nm_s_rad"] for j in joints]
    lags = np.array([j["velocity_lpf_s"] for j in joints])
    data = mj.MjData(model)
    x, v = e.q[0].copy(), e.qd[0].copy()
    data.qpos[:] = urdf_q(x)
    data.qvel[:] = urdf_q(v)
    geom = WORKCELL["robot"]
    lo, hi = sorted(np.asarray(geom["single_finger_limits_m"]) / JAW_SCALE)
    inertia = DEFAULTS["jaw_rotor_kg_m2"]
    drag = geom["finger_damping_ns_m"] * JAW_SCALE**2
    dry = geom["finger_friction_n"] * abs(JAW_SCALE)
    q, qd = np.empty_like(e.q), np.empty_like(e.qd)
    tcp = np.empty((len(q), 2, 3))
    torque = np.empty((len(q), 2))
    for i in range(len(q)):
        mj.mj_kinematics(model, data)
        tcp[i] = tcp_points(data)
        q[i], qd[i] = x, v
        command = e.q_des[i], e.qd_des[i], e.kp[i], e.kd[i], e.tau_ff[i]
        u = motor_torque(x, v, *command)
        torque[i] = u[JAWS]
        if i == len(q) - 1:
            break
        dt = (e.t_ns[i + 1] - e.t_ns[i]) * 1e-9
        n = int(np.ceil(dt / DEFAULTS["max_step_s"]))
        h = model.opt.timestep = dt / n
        alpha = -np.expm1(-h / lags)
        for step in range(n):
            if step:
                u = motor_torque(x, v, *command)
            # Logged feedforward already includes gravity in wire units.
            data.qfrc_applied[MJ_ARMS] = u[ARMS] / scale
            mj.mj_step(model, data)
            x[ARMS] = data.qpos[MJ_ARMS]
            v[ARMS] += alpha * (data.qvel[MJ_ARMS] - v[ARMS])
            # Reduced jaw motor with proximal Coulomb friction and hard stops.
            momentum = inertia * v[JAWS] + h * u[JAWS]
            speed = (
                np.sign(momentum)
                * np.maximum(abs(momentum) - h * dry, 0)
                / (inertia + h * drag)
            )
            pos = x[JAWS] + h * speed
            v[JAWS] = np.where((pos < lo) | (pos > hi), 0, speed)
            x[JAWS] = np.clip(pos, lo, hi)
            data.qpos[MJ_JAWS] = np.repeat(JAW_SCALE * x[JAWS], 2)
            data.qvel[MJ_JAWS] = np.repeat(JAW_SCALE * v[JAWS], 2)
    if not np.isfinite(q).all() or data.warning.number.any():
        raise FloatingPointError("unstable replay")
    return Prediction(q, qd, tcp, torque)


def home_seed(e, path):
    """Accept only a stationary prefix centered on measured open-hand HOME."""
    t = (e.t_ns - e.t_ns[0]) * 1e-9
    end = np.searchsorted(t, DEFAULTS["home_window_s"])
    if end >= len(t) or end < 2:
        return None
    s = slice(0, end + 1)
    home = np.tile(WORKCELL["drive"]["home_arm_rad"], 2)
    for poses in (e.q[s], e.q_des[s]):
        if (
            np.max(abs(poses[:, ARMS] - home)) > DEFAULTS["home_max_joint_error_rad"]
            or np.min(poses[:, JAWS] * JAW_SCALE) < DEFAULTS["home_min_finger_m"]
        ):
            return None
    # Reject overshoot instead of manufacturing a reset by clipping telemetry.
    if (
        np.max(e.q[s][:, JAWS] * JAW_SCALE)
        > WORKCELL["robot"]["single_finger_limits_m"][1]
    ):
        return None
    if np.max(abs(e.qd[s])) > DEFAULTS["home_max_speed_rad_s"]:
        return None
    q = e.q[0].copy()
    q[JAWS] *= JAW_SCALE
    return {
        "path": path,
        "t_ns": int(e.t_ns[0]),
        "verified_through_ns": int(e.t_ns[end]),
        "type": "from_home",
        "q": q.tolist(),
        "provenance": "anvil2_sysid",
    }


def monitor(e, pred, thresholds=DEFAULTS):
    """Compare exact synchronous samples. Return signed residuals and contiguous events."""
    model = load_model()
    data = mj.MjData(model)
    reference = np.empty_like(pred.tcp)
    for i, q in enumerate(urdf_q(e.q)):
        data.qpos[:] = q
        mj.mj_kinematics(model, data)
        reference[i] = tcp_points(data)
    dq = pred.q - e.q
    residuals = {
        "joint_rad": dq[:, ARMS],
        "velocity_rad_s": (pred.qd - e.qd)[:, ARMS],
        "finger_m": dq[:, JAWS] * JAW_SCALE,
        "tcp_m": np.linalg.norm(pred.tcp - reference, axis=-1),
    }
    events = []
    for name, values in residuals.items():
        key = "divergence_" + name
        if key not in thresholds:
            continue
        peak = np.max(abs(values), axis=1)
        edges = np.diff(np.r_[False, peak > thresholds[key], False].astype(int))
        for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            events.append(
                {
                    "signal": name,
                    "start_ns": int(e.t_ns[a]),
                    "last_ns": int(e.t_ns[b - 1]),
                    "peak": float(peak[a:b].max()),
                }
            )
    return residuals, sorted(events, key=lambda event: event["start_ns"])


def evaluate(job):
    item, params = job
    name = item["path"]
    e = read_episode(CACHE / name)
    errors, events = monitor(e, simulate(e, params))
    j = excitation(name)
    if j is not None:
        errors.update(
            excited_rad=errors["joint_rad"][:, j],
            excited_rad_s=errors["velocity_rad_s"][:, j],
        )
    row = {
        "path": name,
        "split": item["split"],
        "samples": len(e.q),
        "event_count": len(events),
        "first_event": events[0] if events else None,
        "rmse": {key: float(np.sqrt(np.mean(x * x))) for key, x in errors.items()},
    }
    seed = home_seed(e, name) if item["split"] in ("bottle", "teleop") else None
    return row, seed


def aggregate(rows):
    result = {}
    for split in sorted({r["split"] for r in rows}):
        subset = [r for r in rows if r["split"] == split]
        summary = {
            "samples": sum(r["samples"] for r in subset),
            "episodes": len(subset),
        }
        for key in sorted(set().union(*(r["rmse"] for r in subset))):
            pairs = [(r["samples"], r["rmse"][key]) for r in subset if key in r["rmse"]]
            # Preserve the manifest's episode-order FP64 accumulation on Python
            # 3.12+, where builtin sum() switched to compensated summation.
            squared = 0.0
            for n, x in pairs:
                squared += n * x * x
            summary[key] = float(np.sqrt(squared / sum(n for n, _ in pairs)))
        result[split] = summary
    return result


def main():
    files = json.loads((CONFIG / "anvil_data_manifest.json").read_text())["files"]
    check_manifest(files)
    params = fit(files)
    with ProcessPoolExecutor(max_workers=6) as pool:
        results = list(
            pool.map(evaluate, [(f, params) for f in files if f["split"] != "metadata"])
        )
    params["episodes"] = [r for r, _ in results]
    params["rmse"] = aggregate(params["episodes"])
    seeds = {
        "provenance": "anvil2_sysid",
        "order": WORKCELL["robot"]["joint_order"],
        "units": "rad for arm, m for single finger",
        "seeds": [s for _, s in results if s],
    }
    for name, obj in [("anvil2_sysid", params), ("real_home_seeds", seeds)]:
        (CONFIG / f"{name}.json").write_text(
            json.dumps(obj, indent=2, allow_nan=False) + "\n"
        )
    print(json.dumps(params["rmse"], indent=2))


if __name__ == "__main__":
    main()
