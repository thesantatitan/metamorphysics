#!/usr/bin/env python3
"""Record the initial state and one state after each action, in SI units."""

import argparse
from pathlib import Path

import numpy as np
from openarm_mmp.stock_env import StockEnv

DEFAULT = Path.home() / "metamorphysics-mmp/work/task1/stock_parity_ref.npz"


def trace(device=0, steps=240, seed=168):
    rng = np.random.default_rng(seed)
    data = {"seed": seed, "scenarios": ["hold", "drop", "trajectory"]}
    for name in data["scenarios"]:
        env = StockEnv(device=device, drop_m=0.10 if name == "drop" else 0.0)
        action = np.zeros((steps, 16), np.float32)
        if name == "trajectory":
            phase = np.arange(1, steps + 1)[:, None] * env.dt * rng.uniform(0.5, 1.25, 16)
            action[:] = 0.08 * np.sin(2 * np.pi * phase) * np.minimum(1.0, phase * 5)
            action[:, [3, 11]] = np.abs(action[:, [3, 11]])
            action[:, [7, 15]] = -0.012 * np.sin(np.pi * phase[:, [7, 15]]) ** 2
        data.update(
            dt=env.dt,
            substeps=env.coupling.substeps,
            joint_names=env.arm.joint_names,
            actuator_indices=env.actuators,
            home=env.home,
            table_z=env.table_z,
            backend=env.world.backend,
            device=env.world.device_name,
            cap_mass=env.cap_mass,
            gravity_scales=env.gravity_scales,
            kp=env.kp,
            kd=env.kd,
        )
        data[name + "_action"] = action
        data[name + "_target"] = np.clip(action + env.home, env.lower, env.upper)
        samples = []
        for k in range(steps + 1):
            if k:
                env.step(action[k - 1])
            info = env.evaluate_bottle_state()
            samples.append(
                dict(
                    q=env.robot.q[0],
                    qd=env.robot.qd[0],
                    bottle=env.bottle[0],
                    cap=env.cap[0],
                    gravity_torque=env._control[0, env.actuators, 3].copy(),
                    **{key: value[0] for key, value in info.items() if key != "start"},
                )
            )
        for key in samples[0]:
            data[name + "_" + key] = np.stack([s[key] for s in samples])
        print(name, "final bottle xyz", env.bottle[0, :3], "peak overlap", env.penetration[0])
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **trace("cpu" if args.cpu else 0))
    print(args.output)
