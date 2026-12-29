"""Offline, timestamped Damiao MIT replay in the Stage 2 CUDA solver."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .fast_sim import MIT, STAGE_2, FastSim
from .real2sim import Prediction, monitor, motor_torque, tcp_points
from .sysid import (
    ARMS, CACHE, JAWS, JAW_SCALE, MJ_ARMS, MJ_JAWS, load_model, read_episode, urdf_q,
)

DEFAULT_RECORDING = CACHE / "human-bottle-unscrew/0001.mcap"


def simulate(episode):
    """Reset once. Each interval uses only the command at its left endpoint."""
    e = episode
    initial = urdf_q(e.q[0])
    velocity = urdf_q(e.qd[0])
    q = np.empty_like(e.q)
    qd = np.empty_like(e.qd)
    tcp = np.empty((len(q), 2, 3))
    model = load_model()
    data = mj.MjData(model)
    with FastSim(1, mode=MIT, stage=STAGE_2) as sim:
        sim.set_state(q=initial, qd=velocity, filtered_qd=velocity)
        for i in range(len(q)):
            state = sim.get_state(["q", "filtered_qd"])
            for out, key in ((q, "q"), (qd, "filtered_qd")):
                row = state[key][0]
                out[i, ARMS] = row[MJ_ARMS]
                out[i, JAWS] = row[MJ_JAWS[::2]] / JAW_SCALE
            # Use the same URDF FK on both sides of the TCP comparison.
            data.qpos[:] = state["q"][0]
            mj.mj_kinematics(model, data)
            tcp[i] = tcp_points(data)
            if i + 1 < len(q):
                sim.set_state(target=e.q_des[i], target_qd=e.qd_des[i],
                              kp=e.kp[i], kd=e.kd[i], effort=e.tau_ff[i])
                sim.replay_interval((e.t_ns[i + 1] - e.t_ns[i]) * 1e-9, JAW_SCALE)
    if not all(np.isfinite(a).all() for a in (q, qd, tcp)):
        raise FloatingPointError("nonfinite FastSim replay")
    # Diagnostic wire torque at sample boundaries, before URDF effort limits.
    jaw = motor_torque(q, qd, e.q_des, e.qd_des, e.kp, e.kd, e.tau_ff)[:, JAWS]
    return Prediction(q, qd, tcp, jaw)


def report(episode, prediction):
    errors, events = monitor(episode, prediction)
    return {
        "samples": len(episode.q),
        "duration_s": float(episode.t_ns[-1] - episode.t_ns[0]) * 1e-9,
        "events": len(events),
        "rmse": {k: float(np.sqrt(np.mean(x * x))) for k, x in errors.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, nargs="?", default=DEFAULT_RECORDING)
    path = parser.parse_args().recording
    episode = read_episode(path)
    print(json.dumps({"path": str(path), **report(episode, simulate(episode))}, allow_nan=False))
