"""GPU checks for the actual shared library. CUDA is optional for source-only CI."""
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from openarm_mmp.fast_sim import FastSim, MIT

ROOT = Path(__file__).resolve().parents[1]
LIB = Path(os.getenv("OPENARM_SIM_LIB", ROOT / "build/src/sim/libopenarm_fast_sim.so"))
gpu = pytest.mark.skipif(not LIB.is_file(), reason="build openarm_fast_sim to run GPU tests")
GRASP = np.array([-.16908555, .14898148, .9412634, .9052523, -.55323075, .78539795, -.655421,
                  .02495, .02495, .17786443, .00190609, -.91266, .72698244, .76154577,
                  -.54659147, .89112084, .02595, .02595], np.float32)


def test_baked_model(tmp_path):
    source = ROOT / "generated/openarm_model.h"
    header = source.read_text()
    assert header.count('"revolute"') == 14 and header.count('"prismatic"') == 4
    assert "Joint arms[18]" in header and "Link links[30]" in header
    if Path("/home/devrajput/metamorphysics-assets").is_dir():
        out = tmp_path / "model.h"
        subprocess.run([sys.executable, ROOT / "scripts/bake_openarm_header.py", "--output", out],
                       check=True)
        assert out.read_bytes() == source.read_bytes()


@gpu
def test_parity():
    subprocess.run([LIB.parent / "parity_openarm"], check=True)


@gpu
def test_device_lifetime_and_repeat():
    with FastSim(67) as sim:
        ptr = sim.device_ptrs()
        assert len(set(ptr.values())) == len(ptr) and all(ptr.values())
        s = sim.get_state()
        sim.step(steps=7)
        one = sim.get_state()
        sim.set_state(s)
        sim.step(steps=7)
        for k, a in sim.get_state().items():
            assert a.tobytes() == one[k].tobytes()
        sim.reset()
        sim.set_stage(0)
        sim.step()
        assert ptr == sim.device_ptrs()
        with pytest.raises(ValueError):
            sim.set_state(q=np.zeros(16))
        with pytest.raises(ValueError):
            sim.set_stage(3)
    with pytest.raises(RuntimeError):
        sim.step()


@gpu
@pytest.mark.parametrize("stage", range(3))
def test_loads_and_mimic(stage):
    with FastSim(2, stage=stage) as sim:
        s = sim.get_state()
        s["q"][:] = GRASP
        s["target"][:] = np.delete(GRASP, [8, 17])
        s["target"][:, [7, 15]] -= .01
        s["bottle_pose"][1, 0] += .1
        sim.set_state(s)
        sim.step(steps=10)
        d = sim.get_state()
        assert (d["forces"][0, [1, 3, 4, 6]] > .1).all()
        assert (d["forces"][0, [0, 2, 5, 7]] == 0).all()
        assert (d["forces"][1] == 0).all()
        normals = d["contact_normals"][0].reshape(8, 3)
        for a, b in [(1, 3), (4, 6)]:
            assert normals[a] @ normals[b] < -.9
        for k in ["q", "qd", "qdd"]:
            np.testing.assert_array_equal(d[k][:, [7, 16]], d[k][:, [8, 17]])
        assert (d["q"][0, [7, 16]] > d["q"][1, [7, 16]]).all()


@gpu
def test_table_rest_tip_fall_and_projection():
    with FastSim(4) as sim:
        s = sim.get_state()
        s["bottle_vel"][1, 4] = 70
        s["bottle_pose"][2, 0] += 1
        s["bottle_pose"][3, 2] -= .003
        sim.set_state(s)
        sim.step()
        d = sim.get_state()
        assert d["diagnostics"][3, 0] > .0029
        assert d["bottle_pose"][3, 2] >= s["bottle_pose"][0, 2] - .00003
        sim.step(steps=199)
        d = sim.get_state()
        np.testing.assert_allclose(d["bottle_pose"][0, :3], s["bottle_pose"][0, :3], atol=.0001)
        assert .95 < d["diagnostics"][0, 2] < 1.3
        assert abs(d["bottle_pose"][1, 4]) > .5
        assert d["bottle_pose"][2, 2] < .16


@gpu
def test_screw_resistance_release_and_free_flight():
    with FastSim(5) as sim:
        s = sim.get_state()
        s["params"][:, -2:] = [-2, 0]
        s["params"][:3, :5] = 0
        s["thread"][:3, 0] = [6*np.pi-.01, 6*np.pi-.003, 1]
        s["cap_vel"][:, 5] = [5, 5, 10, 3, 3]
        s["params"][4, :5] = 0
        sim.set_state(s)
        sim.step()
        d = sim.get_state()
        assert d["thread"][:, 2].tolist() == [0, 1, 0, 0, 0]
        assert d["thread"][3, 0] == 0 < d["thread"][4, 0]
        np.testing.assert_allclose(d["diagnostics"][1, 4], .012, atol=3e-6)
        np.testing.assert_allclose(d["thread"][1, 0], 6*np.pi, atol=2e-6)
        d["cap_vel"][1, :3] = [0, 0, .4]
        sim.set_state(cap_vel=d["cap_vel"])
        sim.step(steps=60)
        d = sim.get_state()
        assert d["thread"][0, 2] == 1 and d["diagnostics"][1, 5] > .01
        assert d["thread"][2, 2] == 0
        np.testing.assert_allclose(d["diagnostics"][2, 4], .004*d["thread"][2, 0]/(2*np.pi), atol=1e-6)
        assert d["bottle_vel"][2, 5] > 0  # reaction to helical coupling


@gpu
def test_mit_wire_limits_velocity_lag_and_simulated_jaw():
    with FastSim(2, mode=MIT) as sim:
        s = sim.get_state()
        s["params"][:, -1] = 0
        s["q"][:, 7:9] = [[.03, .03], [.02, .02]]
        s["target"][:, 7] = .025
        s["kp"][:] = 1000
        s["kd"][:] = 50
        s["kp"][1] = 500
        s["kd"][1] = 5
        s["target"][:, 0] = 1
        s["qd"][:, 2] = 1
        sim.set_state(s)
        sim.step()
        d = sim.get_state()
        assert np.all(d["tau"][:, 0] == 40)
        assert d["tau"][0, 7] < 0 < d["tau"][1, 7]
        assert np.all((d["filtered_qd"][:, 2] > .1) & (d["filtered_qd"][:, 2] < .3))
        np.testing.assert_array_equal(d["tau"][0, 8:], d["tau"][1, 8:])


@gpu
def test_implicit_jaw_acceleration():
    with FastSim(1, stage=0) as sim:
        s = sim.get_state()
        s["params"][:, -1] = 0
        s["target"][0, 7] = .035
        sim.set_state(s)
        sim.step()
        d = sim.get_state()
        # Symmetric prismatic pair at rest, one implicit actuator.
        expected = -2 / (2*.03602545343277134 + .001*8 + .001**2*400)
        assert np.isclose(d["qdd"][0, 7], expected, rtol=1e-4)


@gpu
@pytest.mark.skipif(not os.getenv("OPENARM_STOCK_PARITY"), reason="opt in with the upstream Bullet venv")
def test_stock_bullet_short_horizon():
    """Compare in free fall before table impact. Requires the separate stock implementation."""
    try:
        from openarm_mmp.stock_env import StockEnv
    except ImportError:
        from stock_env import StockEnv  # sibling Task 1 checkout on PYTHONPATH

    stock = StockEnv(2, dt=.001, drop_m=.02)
    with FastSim(2, mode=MIT, stage=0) as sim:
        d = sim.get_state()
        d["q"][1] = [.1, -.3, .24, .21, -.3, .21, .17, .04, .04,
                     -.12, .32, -.25, .22, .18, -.28, .16, .04, .04]
        stock.robot.set("q", d["q"])
        stock.coupling.sync()
        stock._states = stock.world.get_body_states()
        d["bottle_pose"][:] = stock.bottle[:, :7]
        d["target"][:] = d["q"][:, stock.actuators]
        d["kp"][:] = 80
        d["kd"][:] = 5
        sim.set_state(d)
        # A single substep at rest isolates feedforward gravity from PD and filtering.
        sim.step()
        gravity = np.max(np.abs(stock._gravity_torques() - sim.get_state(["tau"])["tau"]))
        assert gravity < 1e-5
        sim.set_state(d)
        sim.set_stage(2)
        peak = np.zeros(3)
        for _ in range(20):
            stock.step(d["target"] - stock.home)
            sim.step()
            z = sim.get_state(["q", "bottle_pose", "cap_pose"])
            errors = [np.max(np.abs(stock.robot.get("q") - z["q"])),
                      np.max(np.abs(stock.bottle[:, :3] - z["bottle_pose"][:, :3])),
                      np.max(np.abs(stock.cap[:, :3] - z["cap_pose"][:, :3]))]
            peak = np.maximum(peak, errors)
        print("Stock peak gravity, q, bottle xyz, cap xyz", gravity, *peak)
        assert np.all(peak < [1e-3, 1e-5, 1e-5])


@gpu
def test_all_three_turns_and_reverse_seat():
    # A free-floating pair, no friction or gravity, with equal and opposite
    # initial spin cases. No scripted angle update or pose injection.
    with FastSim(2) as sim:
        d = sim.get_state()
        d["params"][:, -2:] = [-1, 0]
        d["params"][:, :5] = 0
        d["cap_vel"][:, 5] = [24, -24]
        sim.set_state(d)
        sim.step(steps=750)
        d = sim.get_state()
        assert 17.9 < d["thread"][0, 0] < 18.1 and not d["thread"][0, 2]
        assert d["thread"][1, 0] == 0
        assert .011 < d["diagnostics"][0, 4] < .012
        sim.step(steps=50)
        d = sim.get_state()
        assert d["thread"][0, 2] == 1 and d["thread"][1, 2] == 0
        assert .012 < d["diagnostics"][0, 4] < .013
        assert d["diagnostics"][0, 5] < 0  # still overlaps the neck axially
        assert d["cap_vel"][0, 5] > 23
