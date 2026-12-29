"""Scripted Stock CUDA vs FastSim trajectories. Run under the SPEC GPU lock.

Record the actual clipped controls (including gravity feedforward) once. Each
FastSim rollout consumes only the initial conditions and that command tape.
No object motion, joint feedback or release event is replayed from Stock.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from .fast_sim import FastSim, IMPLICIT_PD
from .stock_env import LEAD, StockEnv, loaded_grasps

DT = .002
DURATION = dict(drop=.6, slide=.6, tip=.6, squeeze=.6, twist=13.6, twist_light=13.6)
GRASP_CASES = ("squeeze", "twist", "twist_light")
JAWS = [7, 16]
ARMS = [*range(7), *range(9, 16)]
# openarm_v1_urdf IK at dec9_calib bottle xy. Left local +Z down, yaw
# -1.4 rad, finger midpoint 77 mm along +Z at 100 mm + commanded lift.
# J7 at its limit makes J6 the vertical twist axis. Right approaches from
# -X, pitch .05, 65 mm pad midpoint 33 mm above the table. Trajectory,
# gains and external impulse choices are unverified_placeholder probes.
LEFT = CubicSpline(
    [0, .006, .012, .024, .036, .040],
    [
        [-1.05161529, .14885624, 1.09432404, .81376590, -.82976074, -.56599690],
        [-1.08427677, .13318825, 1.14425603, .83184425, -.89318983, -.54216880],
        [-1.11599601, .11972228, 1.18801697, .84861913, -.95055435, -.52110930],
        [-1.17729282, .09782915, 1.26194197, .87850200, -1.05213877, -.48559766],
        [-1.23647933, .08102361, 1.32292697, .90381057, -1.14147345, -.45713183],
        [-1.25584801, .07632492, 1.34111571, .91128250, -1.16926844, -.44896428],
    ],
)
RIGHT = [.17624360, .00394742, -.91595604, .74296139, .76680321, -.56288873, .83572612]
APPROACH = np.r_[LEFT(0), 1.570796, .034, .034, RIGHT, .034, .034].astype('f')


def commands(case, env, q):
    t = np.arange(round(DURATION[case] / DT)) * DT
    target = np.tile(q[env.actuators], (len(t), 1))
    if case not in GRASP_CASES:
        return target

    def ramp(x, a, b):
        return np.clip((x - a) / (b - a), 0., 1.)

    # Offset static sag from the per-motor gravity scales at the initial pose.
    scale = env.gravity_scales
    bias = env._gravity_torques()[0] * (1 / np.where(scale, scale, 1) - 1) / env.kp
    close = ramp(t, 0, .12)
    # Repeat the whole motion with less compression to probe sensitivity.
    left_travel, right_travel = (.023, .027) if case == 'twist_light' else (.026, .031)
    target[:, 15] = .034 - right_travel * close
    if case.startswith('twist'):
        # 18 drive strokes. Open before returning, close before driving.
        # Keep the last grasp closed throughout the lift and hold.
        cycle, u = np.divmod(np.clip(t - .2, 0, 17 * .7 + .29), .7)
        stroke = ramp(u, 0, .25)
        lift = np.minimum((cycle + stroke) * 1.08 * LEAD, .012) + .026 * ramp(t, 12.4, 12.95)
        target[:, :6] = LEFT(lift)
        target[:, 5] += 1.1 * (stroke - ramp(u, .37, .56))
        close = close - ramp(u, .29, .35) + ramp(u, .59, .66)
    target[:, 7] = .034 - left_travel * close
    return target + bias


def record(case):
    env = StockEnv(1, mode='screw_joint', dt=DT, kp=500., kd=5., drop_m=.08 if case == 'drop' else 0.)
    w = env.world
    if w.backend != 'cuda':
        raise RuntimeError('Loaded reference requires Stock Bullet 4 CUDA')
    q = APPROACH if case in GRASP_CASES else env.robot.get('q')[0]
    env.robot.set('q', q[None])
    # Equivalent instantaneous lateral pushes. Stock floating qd is angular
    # then linear. FastSim expects world twists at each separate COM.
    vx, wy = {'slide': (.40, 0.), 'tip': (.62, 16.)}.get(case, (0., 0.))
    v = np.array([vx, 0., 0., 0., wy, 0.], 'f')
    w.set_robot_array(env.screw, 'qd', np.r_[v[3:], v[:3], 0., 0.][None].astype('f'))
    env.coupling.sync()
    env._states = w.get_body_states()
    cap_v = v.copy()
    cap_v[0] += wy * env.seated_offset
    np.testing.assert_array_equal(env.robot.get('q')[0], q)
    start = dict(q=q, qd=env.robot.get('qd')[0], thread=np.zeros(3, 'f'),
                 bottle_pose=env.bottle[0, :7], cap_pose=env.cap[0, :7],
                 bottle_vel=v, cap_vel=cap_v)
    result = {f'initial_{k}': a.copy() for k, a in start.items()}
    result['table_z'] = env.table_z
    frames = []
    for target in commands(case, env, q):
        info = env.step(target - env.home)
        frames.append(dict(control=env._control[0, env.actuators].copy(), q=env.robot.get('q')[0],
                           bottle=env.bottle[0, :7], cap=env.cap[0, :7], angle=env.angle[0],
                           released=env.released[0], vectors=env.pad_vectors[0],
                           penetration=env.penetration[0], stop=env.force_stop[0],
                           valid=env._valid[0], witness=env.witness[0], success=info['full_success'][0]))
    result.update({k: np.stack([row[k] for row in frames]) for k in frames[0]})
    return result


def replay(stock, lib_path=None):
    frames = []
    with FastSim(1, dt=DT, stage=2, mode=IMPLICIT_PD, lib_path=lib_path) as sim:
        if 'step_pad_vectors' not in sim.widths:
            raise ValueError('Build the instrumented library for frame-average force comparison')
        params = sim.get_state(['params'])['params'][0]
        np.testing.assert_allclose(params[7:], [.012, stock['table_z'], 9.81], rtol=1e-6)
        sim.set_state(**{k.removeprefix('initial_'): stock[k] for k in stock if k.startswith('initial_')})
        for target, kp, kd, effort in stock['control'].transpose(0, 2, 1):
            sim.set_state(target=target, kp=kp, kd=kd, effort=effort)
            sim.step()
            d = sim.get_state(['q', 'bottle_pose', 'cap_pose', 'thread', 'step_pad_vectors', 'diagnostics'])
            # Right/body then left/cap, both engines averaged over the frame.
            vectors = d['step_pad_vectors'].reshape(4, 3)[[2, 3, 0, 1]]
            frames.append(dict(q=d['q'][0], bottle=d['bottle_pose'][0], cap=d['cap_pose'][0],
                               angle=d['thread'][0, 0], released=d['thread'][0, 2] > .5,
                               vectors=vectors, penetration=d['diagnostics'][0, 0],
                               peak_force=d['diagnostics'][0, 1]))
    return {k: np.stack([row[k] for row in frames]) for k in frames[0]}


def first(mask):
    hits = np.flatnonzero(mask)
    return int(hits[0] + 1) * DT if hits.size else None


def longest(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return float(np.diff(edges)[::2].max(initial=0)) * DT


def measure(trace, stock):
    if not all(np.isfinite(a).all() for a in trace.values()):
        raise ValueError('Nonfinite trajectory')
    bottle, cap = (trace[k].astype(float) for k in ('bottle', 'cap'))
    rb, rc = (Rotation.from_quat(a[:, 3:]) for a in (bottle, cap))
    axis = rb.as_matrix()[:, :, 2]
    tilt = np.degrees(np.arccos(np.clip(axis[:, 2], -1, 1)))
    # din_168_1 envelope with the same seated COM offset as Stock.
    lift = rb.inv().apply(cap[:, :3] - bottle[:, :3])[:, 2] - .0425
    cosine = np.clip((rb.inv() * rc).as_matrix()[:, 2, 2], -1, 1)
    clearance = lift - .0075 - .0125 * np.abs(cosine) - .027 * np.sqrt(1 - cosine**2)
    loaded = loaded_grasps(trace['vectors']).all(1)
    released = trace['released']
    # Signed lowest glass base rim height for the upright drop.
    gap = bottle[:, 2] - stock['table_z'] - .05 * axis[:, 2] - .028 * np.linalg.norm(axis[:, :2], axis=1)
    base = bottle[:, :2] - .05 * axis[:, :2] - stock['initial_bottle_pose'][:2]
    force = np.linalg.norm(trace['vectors'], axis=2)
    return dict(tilt=tilt, lift=lift, clearance=clearance, loaded=loaded, released=released,
                gap=gap, base=base, force=force, rb=rb, rc=rc)


def summary(case, trace, stock):
    m = measure(trace, stock)
    loaded, released = m['loaded'], m['released']
    out = dict(peak_tilt_deg=m['tilt'].max(), peak_overlap_mm=trace['penetration'].max() * 1000)
    if case == 'drop':
        gap = m['gap']
        impact = np.flatnonzero(gap < .0001)
        z = trace['bottle'][:, 2].astype(float) - stock['table_z'] - .05
        out.update(impact_s=first(gap < .0001), rim_depth_mm=max(0., -gap.min()) * 1000,
                   rebound_mm=None if not impact.size else z[impact[0] + 1:].max(initial=0) * 1000,
                   rest_z_mm=trace['bottle'][-50:, 2].mean() * 1000)
    if case in ('tip', 'slide'):
        out.update(tip30_s=first(m['tilt'] >= 30), base_dx_mm=m['base'][-1, 0] * 1000,
                   com_dx_mm=(trace['bottle'][-1, 0] - stock['initial_bottle_pose'][0]) * 1000)
    if case in GRASP_CASES:
        out.update(first_bilateral_s=first(loaded), bilateral_fraction=loaded.mean(),
                   final_jaws_mm=(trace['q'][-1, JAWS] * 1000).tolist(),
                   final_100ms_mean_pad_n=m['force'][-50:].mean(0).tolist(),
                   max_glass_drift_mm=1000 * np.linalg.norm(
                       trace['bottle'][:, :3] - stock['initial_bottle_pose'][:3], axis=1).max())
    if case.startswith('twist'):
        crossing = np.flatnonzero(released)
        out.update(release_s=first(released), release_loaded=bool(crossing.size and loaded[crossing[0]]),
                   release_lift_mm=float(m['lift'][crossing[0]] * 1000) if crossing.size else None,
                   angle_rad=trace['angle'][-1], final_lift_mm=m['lift'][-1] * 1000,
                   final_clearance_mm=m['clearance'][-1] * 1000,
                   loaded_clear_s=longest(loaded & released & (m['clearance'] >= .010) & (m['tilt'] < 30)))
        if 'valid' in trace:
            out.update(valid=bool(trace['valid'][-1]), witnessed=bool(trace['witness'][-1]),
                       force_stop=bool(trace['stop'][-1]), success=bool(trace['success'].any()))
    return out


def errors(stock, fast):
    """Aligned post-step samples. Count events separately, never time-warp."""
    a, b = measure(stock, stock), measure(fast, stock)

    def rms(x):
        return np.sqrt(np.mean(np.square(x.astype(float))))

    def distance(x):
        return rms(np.linalg.norm(x, axis=-1)) * 1000

    dq = fast['q'] - stock['q']
    return dict(arm_rad=rms(dq[:, ARMS]), jaw_mm=1000 * rms(dq[:, JAWS]),
                glass_mm=distance(fast['bottle'][:, :3] - stock['bottle'][:, :3]),
                cap_mm=distance(fast['cap'][:, :3] - stock['cap'][:, :3]),
                glass_deg=np.degrees(rms((a['rb'].inv() * b['rb']).magnitude())),
                cap_deg=np.degrees(rms((a['rc'].inv() * b['rc']).magnitude())),
                tilt_deg=rms(b['tilt'] - a['tilt']), base_mm=distance(b['base'] - a['base']),
                angle_rad=rms(fast['angle'] - stock['angle']), lift_mm=rms(b['lift'] - a['lift']) * 1000,
                pad_n=rms(b['force'] - a['force']), bilateral_disagreement=np.mean(b['loaded'] != a['loaded']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-lib', type=Path, help='also replay with an instrumented baseline library')
    parser.add_argument('--output', type=Path, required=True, help='directory for traces and metrics')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result = {}
    for case in DURATION:
        stock = record(case)
        np.savez_compressed(args.output / f'{case}-stock.npz', **stock)
        result[case] = {'stock': summary(case, stock, stock)}
        for name, lib in [('before', args.baseline_lib), ('fast', None)]:
            if name == 'before' and lib is None:
                continue
            fast = replay(stock, lib)
            np.savez_compressed(args.output / f'{case}-{name}.npz', **fast)
            result[case][name] = dict(summary(case, fast, stock), rmse=errors(stock, fast))
    report = json.dumps(result, indent=2, allow_nan=False, default=float)
    (args.output / 'metrics.json').write_text(report + '\n')
    print(report)


if __name__ == '__main__':
    main()
