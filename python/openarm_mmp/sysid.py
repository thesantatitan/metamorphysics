"""Anvil v2 telemetry and train-only Damiao identification. Raw states use motor rad."""

import hashlib
import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import mujoco as mj
import numpy as np
from mcap.reader import make_reader
from mcap_protobuf.decoder import DecoderFactory
from numba import njit
from scipy.optimize import differential_evolution, least_squares
from scipy.signal import savgol_filter

ASSETS = Path("/home/devrajput/metamorphysics-assets")
URDF = ASSETS / "sim-workflows-testing/assets/robot/openarm_v1.urdf"
CALIB = ASSETS / "anvil-newstack/calibrations"
CACHE = Path("/home/devrajput/metamorphysics-mmp/data/anvil")
CONFIG = Path(__file__).resolve().parents[2] / "configs"
ARMS = np.r_[0:7, 8:15]
JAWS = np.array([7, 15])
MJ_ARMS = np.r_[0:7, 9:16]
MJ_JAWS = np.array([7, 8, 16, 17])
KP_MAX, KD_MAX = 500.0, 5.0
JAW_SCALE = -0.017494894507811398  # verified against synchronous /robot/joint_states
SIDES = ("left", "right")
NAMES = [f"{side}_joint_{i}" for side in SIDES for i in range(1, 8)]


@dataclass
class Episode:
    t_ns: np.ndarray
    tick: np.ndarray
    log_ns: np.ndarray
    q: np.ndarray
    qd: np.ndarray
    tau: np.ndarray
    q_des: np.ndarray
    qd_des: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    tau_ff: np.ndarray


def read_episode(path):
    """Exact state-command join. Don't synthesize missing timestamps or commands."""
    states, commands = {}, {}
    with Path(path).open("rb") as f:
        reader = make_reader(f, decoder_factories=[DecoderFactory()])
        for _, c, m, d in reader.iter_decoded_messages(
            topics=["/robot/state", "/robot/command"]
        ):
            table = states if c.topic == "/robot/state" else commands
            if d.t_ns in table or m.publish_time != m.log_time:
                raise ValueError(f"duplicate or inconsistent timestamp at {d.t_ns}")
            table[d.t_ns] = m.log_time, d
    if not states or states.keys() != commands.keys():
        raise ValueError("unpaired robot samples")
    ts = np.array(sorted(states), dtype=np.int64)
    tick, log, values, inputs = [], [], [], []
    for t in ts:
        stamp, s = states[t]
        other, u = commands[t]
        if stamp != other or s.tick != u.tick:
            raise ValueError(f"tick mismatch at {t}")
        tick.append(s.tick)
        log.append(stamp)
        values.append((s.q, s.qd, s.tau))
        inputs.append(
            [
                (j.position, j.velocity, j.kp, j.kd, j.feedforward_torque)
                for j in u.joints
            ]
        )
    x = np.asarray(values, float)
    a = np.asarray(inputs, float)
    if (
        x.shape != (len(ts), 3, 16)
        or a.shape != (len(ts), 16, 5)
        or not np.isfinite(x).all()
        or not np.isfinite(a).all()
        or np.any(np.diff(tick) <= 0)
    ):
        raise ValueError(f"invalid trajectory {path}")
    return Episode(
        ts, np.array(tick), np.array(log), *x.transpose(1, 0, 2), *a.transpose(2, 0, 1)
    )


def load_model(path=URDF):
    """Use URDF inertias, axes and frames. No contacts or imported drive losses."""
    root = ET.parse(path).getroot()
    for link in root.findall("link"):
        for node in link.findall("visual") + link.findall("collision"):
            link.remove(node)
    for joint in root.findall("joint"):
        for node in joint.findall("dynamics"):
            joint.remove(node)
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    if [model.joint(i).name for i in MJ_ARMS] != NAMES or model.nq != 18:
        raise ValueError("unexpected URDF order")
    return model


def urdf_q(q):
    x = np.empty((*q.shape[:-1], 18))
    x[..., MJ_ARMS] = q[..., ARMS]
    x[..., MJ_JAWS] = np.repeat(q[..., JAWS] * JAW_SCALE, 2, axis=-1)
    return x


def gravity_scales(calib=CALIB):
    scales = json.loads((calib / "gravity/anvil2.json").read_text())
    return np.concatenate([scales[side] for side in SIDES])


def check_manifest(files, cache=CACHE):
    hashes = set()
    intervals = []
    for item in files:
        name = item["path"]
        if item["split"] == "train" and not name.startswith("actuator-sysid-"):
            raise ValueError("training limited to actuator recordings")
        with (cache / name).open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest in hashes or digest != item["sha256"]:
            raise ValueError(f"duplicate or changed recording {name}")
        hashes.add(digest)
        if name.endswith(".mcap"):
            start, end = item["start_log_ns"], item["end_log_ns"]
            if any(start <= b and end >= a for a, b in intervals):
                raise ValueError(f"overlapping recordings at {name}")
            intervals.append((start, end))


def excitation(path):
    """Map per-joint experiment names into the 14-column arm layout."""
    name = Path(path).parent.name
    if not name.startswith("actuator-sysid-") or name.endswith("stationary"):
        return None
    side, j = name.split("-")[-2:]
    return 7 * SIDES.index(side) + int(j[1:]) - 1


def lag_fit(t, q, v):
    # v_true = v_filtered + lag * dv_filtered/dt. Integrate over 3 samples
    # to suppress position quantization.
    area = np.r_[0, np.cumsum(np.diff(t) * (v[1:] + v[:-1]) / 2)]
    dx = (q - area)[3:] - (q - area)[:-3]
    dv = v[3:] - v[:-3]
    use = np.abs(dv) > 0.04
    return np.c_[dv[use], dx[use]]


def feature_rows(model, episode, j, lag, scale):
    """Subtract full URDF RNE torque before fitting extra rotor and friction terms."""
    t = (episode.t_ns - episode.t_ns[0]) * 1e-9
    q = urdf_q(episode.q)
    v = urdf_q(episode.qd)
    # Local polynomial smoothing after interpolation cancels 8/12 ms sample jitter.
    grid = np.linspace(t[0], t[-1], len(t))

    def smooth(x):
        samples = np.stack([np.interp(grid, t, col) for col in x.T], axis=1)
        return savgol_filter(samples, 7, 3, axis=0)

    q = smooth(q)
    v = smooth(v)
    v[:, MJ_ARMS] += np.gradient(v[:, MJ_ARMS], grid, axis=0) * lag
    a = np.gradient(v, grid, axis=0)
    tau = smooth(episode.tau)[..., ARMS[j]] / scale
    k = MJ_ARMS[j]
    data = mj.MjData(model)
    torque = np.empty(model.nv)
    rows = []
    for i in np.flatnonzero(np.abs(v[:, k]) > 0.025):
        if i < 5 or i >= len(t) - 5:
            continue
        data.qpos[:] = q[i]
        data.qvel[:] = v[i]
        mj.mj_fwdPosition(model, data)
        mj.mj_fwdVelocity(model, data)
        data.qacc[:] = a[i]
        mj.mj_rne(model, data, 1, torque)
        rows.append([np.sign(v[i, k]), v[i, k], a[i, k], tau[i] - torque[k]])
    return np.asarray(rows).reshape(-1, 4)


def drive_data(model, episode, j, scale):
    """Train-only scalar approximation, with neighbors locked at each measured pose."""
    k = ARMS[j]
    axis = MJ_ARMS[j]
    d = mj.MjData(model)
    basis = np.eye(18)[axis].copy()
    mass = np.empty(18)
    loads = []
    for q in urdf_q(episode.q):
        d.qpos[:] = q
        mj.mj_fwdPosition(model, d)
        mj.mj_fwdVelocity(model, d)
        mj.mj_mulM(model, d, mass, basis)
        loads.append((mass[axis], d.qfrc_bias[axis]))
    return np.column_stack(
        (
            np.diff(episode.t_ns, prepend=episode.t_ns[0]) * 1e-9,
            episode.q[:, k],
            episode.qd[:, k],
            episode.q_des[:, k],
            episode.qd_des[:, k],
            np.clip(episode.kp[:, k], 0, KP_MAX) / scale,
            np.clip(episode.kd[:, k], 0, KD_MAX) / scale,
            episode.tau_ff[:, k] / scale,
            loads,
        )
    )


@njit(cache=True)
def drive_loss(x, rows, lag):
    dry, visc, rotor = x
    q = v = vf = loss = 0.0
    for i in range(len(rows)):
        dt, target, vel = rows[i, :3]
        if dt == 0:
            q = target
            v = vf = vel
            continue
        desired, speed, kp, kd, ff, mass, g = rows[i - 1, 3:]
        n = int(np.ceil(dt / 0.002))
        h = dt / n
        alpha = -np.expm1(-h / lag)
        for _ in range(n):
            u = kp * (desired - q) + kd * (speed - vf) + ff - g
            momentum = (mass + rotor) * v + h * u
            v = (
                np.sign(momentum)
                * max(0.0, abs(momentum) - h * dry)
                / (mass + rotor + h * visc)
            )
            q += h * v
            vf += alpha * (v - vf)
        loss += ((q - target) / 0.01) ** 2 + ((vf - vel) / 0.1) ** 2
    return loss / len(rows)


def fit(files, cache=CACHE, calib=CALIB, urdf=URDF):
    if any(json.loads((calib / "joint_offsets.json").read_text())["offsets_rad"]):
        raise ValueError("expected post-flash zero software offsets")
    model = load_model(urdf)
    scales = gravity_scales(calib)
    groups = [[] for _ in ARMS]
    quiet = []
    for item in files:
        if item["split"] != "train":
            continue
        name = item["path"]
        if not name.startswith("actuator-sysid-"):
            raise ValueError("non-SysID training input")
        e = read_episode(cache / name)
        j = excitation(name)
        if j is None:
            quiet.append(e.qd[:, ARMS])
        else:
            groups[j].append(e)
    joints = []
    for j, episodes in enumerate(groups):
        k = ARMS[j]
        lag_rows = np.vstack(
            [
                lag_fit((e.t_ns - e.t_ns[0]) * 1e-9, e.q[:, k], e.qd[:, k])
                for e in episodes
            ]
        )
        lag = np.linalg.lstsq(lag_rows[:, :1], lag_rows[:, 1], rcond=None)[0][0]
        if not 0.001 < lag < 0.015:
            raise ValueError("invalid measured LPF lag")
        rows = np.vstack([feature_rows(model, e, j, lag, scales[j]) for e in episodes])
        X, y = rows[:, :3], rows[:, 3]
        if np.linalg.matrix_rank(X) < 3:
            raise ValueError(f"insufficient excitation for {NAMES[j]}")
        # Constant intercept absorbs local static gravity/bias error, not applied globally.
        result = least_squares(
            lambda x, X=X, y=y: X @ x[:3] + x[3] - y,
            [0.1, 0.05, 0.01, 0],
            bounds=([0, 0, 0, -np.inf], np.inf),
            loss="soft_l1",
            f_scale=0.12,
        )
        drive = np.vstack([drive_data(model, e, j, scales[j]) for e in episodes])
        # The inverse fit alone can pin poorly observable rotor inertia to zero.
        # Seed a bounded forward search with it, using the actual clamped commands.
        bounds = [(0, 3), (0, 6), (0, 0.25)]
        init = np.clip(result.x[:3], 0, [b for _, b in bounds])
        refined = differential_evolution(
            drive_loss,
            bounds,
            args=(drive, lag),
            x0=init,
            seed=j,
            popsize=6,
            maxiter=24,
            polish=False,
        )
        dry, visc, inertia = refined.x
        bias = result.x[3]
        joints.append(
            {
                "name": NAMES[j],
                "provenance": "anvil2_sysid",
                "samples": len(y),
                "coulomb_nm": dry,
                "viscous_nm_s_rad": visc,
                "armature_kg_m2": inertia,
                "velocity_lpf_s": lag,
                "lag_samples": len(lag_rows),
                "inverse_local_bias_nm": bias,
                "inverse_estimate": result.x[:3].tolist(),
            }
        )
    return {
        "provenance": "anvil2_sysid",
        "joints": joints,
        "train": [i["path"] for i in files if i["split"] == "train"],
        "stationary_qd_std_rad_s": np.std(np.vstack(quiet), axis=0).tolist(),
        "gravity": {"provenance": "dec9_calib", "scale": scales.tolist()},
        "wire": {"provenance": "anvil2_sysid", "kp_max": KP_MAX, "kd_max": KD_MAX},
    }
