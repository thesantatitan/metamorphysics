"""Run with PYTHONPATH=python and the upstream venv on popdesk."""

import ctypes
import os
import time

import numpy as np
import pytest
from openarm_mmp.stock_env import (
    ASSETS,
    LEAD,
    RELEASE_RAD,
    SLOP_M,
    StockEnv,
    evaluate_bottle_state,
    loaded_grasps,
    wire_gains,
)

ZERO = np.zeros(16)


@pytest.fixture(scope="module")
def engine():
    if not ASSETS.exists():
        pytest.skip("integration tests require the read-only workcell on popdesk")
    import metamorphysics as mmp

    mmp.set_cpu_options(threads=4)
    return mmp


def test_limits():
    np.testing.assert_equal(wire_gains([0, 250, 600], [1, 5, 9]), ([0, 250, 500], [1, 5, 5]))
    with pytest.raises(ValueError):
        wire_gains(1.0, np.nan)


def test_bilateral_opposition():
    vectors = np.array([[1.0, 0, 0], [-1.0, 0, 0], [0, 1.0, 0], [0, -1.0, 0]])
    np.testing.assert_equal(loaded_grasps(vectors), [[True, True]])
    vectors[1] *= 0.01
    vectors[3] *= -1
    np.testing.assert_equal(loaded_grasps(vectors), [[False, False]])


def score(**changes):
    args = {
        "right_loaded_grasp": True,
        "left_loaded_grasp": True,
        "cap_unscrew_rad": RELEASE_RAD,
        "cap_axial_lift_m": 0.030,
        "cap_clearance_m": 0.010,
        "bottle_tilt_deg": 29.99,
        "hold_duration_s": 0.5,
        "max_penetration_m": 0.0,
        "force_stop_triggered": False,
        "release_witnessed": True,
    }
    return evaluate_bottle_state(**(args | changes))


@pytest.mark.parametrize(
    "changes",
    [
        {"left_loaded_grasp": False},
        {"right_loaded_grasp": False},
        {"cap_unscrew_rad": RELEASE_RAD - 1e-5},
        {"cap_unscrew_rad": -RELEASE_RAD},
        {"cap_axial_lift_m": 0.01199},
        {"cap_clearance_m": 0.00999},
        {"bottle_tilt_deg": 30.0},
        {"hold_duration_s": 0.49999},
        {"max_penetration_m": SLOP_M + 1e-7},
        {"force_stop_triggered": True},
        {"cap_unscrew_rad": 123.0, "release_witnessed": False},
        {"start": "initially_detached"},
        {"cap_unscrew_rad": np.inf},
        {"bottle_tilt_deg": np.nan},
    ],
)
def test_all_gates_required(changes):
    assert score()["full_success"]
    assert not score(**changes)["full_success"]


def test_detachment_is_not_clearance():
    outcome = score(cap_axial_lift_m=0.012, cap_clearance_m=-0.008)
    assert outcome["cap_detached"] and not outcome["full_success"]


@pytest.mark.parametrize("device", [0, "cpu"])
def test_stationary_five_seconds(engine, device):
    e = StockEnv(num_envs=2, device=device)
    w = e.world
    if device == 0:
        assert w.backend == "cuda" and "RTX A6000" in w.device_name and w.device == 0
    else:
        assert w.backend == "cpu"
    xyz = e.bottle[:, :3].copy()
    gap = xyz[:, 2].astype(float) - 0.05 - e.table_z
    assert np.all((gap >= 0.0) & (gap < 2e-6))
    peak = np.zeros(3)
    for _ in range(round(5 / e.dt)):
        info = e.step(ZERO)
        diff = np.abs(e.bottle[:, :3] - xyz)
        peak = np.maximum(
            peak, (np.linalg.norm(diff[:, :2], axis=1).max(), diff[:, 2].max(), info["bottle_tilt_deg"].max())
        )
        assert not info["force_stop_triggered"].any()
        assert not info["full_success"].any()
        assert not e.loaded.any()
    print(w.backend, "peak xy drift, dz, tilt and overlap", peak, e.penetration.max())
    assert np.all(peak < [1e-4, 1e-4, 0.1])
    assert 0 < e.penetration.max() <= SLOP_M
    assert not e.released.any()
    assert w.articulation_stats()["manifolds_without_room"] == 0


def test_joint_control_and_independent_worlds(engine):
    e = StockEnv(num_envs=2, kp=550, kd=8)
    assert e.hull_count == 1075
    assert e.arm.num_joints == 18 and len(e.actuators) == 16
    assert e.arm.mimics == [(f"{s}_finger_joint2", f"{s}_finger_joint1", 1.0, 0.0) for s in ("left", "right")]
    np.testing.assert_allclose(
        e.gravity_scales,
        [
            0.737,
            1.0743,
            0.7813,
            0.7993,
            0.8645,
            0.7536,
            0.6074,
            0.0,
            0.7462,
            1.0753,
            0.6925,
            0.753,
            0.8395,
            0.7605,
            0.5867,
            0.0,
        ],
    )
    target = np.zeros((2, 16))
    target[1, [0, 7, 15]] = [0.1, -0.015, 0.1]
    for _ in range(100):
        e.step(target)
    control = e.robot.get("control").reshape(2, 18, 4)
    assert np.all(control[:, e.actuators, 1:3] == [500, 5])
    assert np.all(control[:, [8, 17], 1:] == 0)
    assert control[1, 16, 0] == np.float32(0.05)
    assert abs(control[1, 0, 3]) > 0.1
    q = e.robot.q
    assert abs(q[0, 0]) < 0.001 and q[1, 0] > 0.04
    assert np.all(q[:, e.actuators] >= e.lower - 1e-4)
    assert np.all(q[:, e.actuators] <= e.upper + 1e-4)
    np.testing.assert_allclose(q[:, [8, 17]], q[:, [7, 16]], atol=2e-5)
    np.testing.assert_allclose(q[1, [7, 16]], [0.025, 0.05], atol=1e-4)


def test_free_fall_and_latched_stop(engine):
    e = StockEnv(drop_m=0.10, force_limit_n=10.0)
    initial = e.bottle[0, 2]
    for _ in range(24):
        e.step(ZERO)
    assert initial - e.bottle[0, 2] == pytest.approx(0.04905, abs=0.001)
    assert e.bottle[0, 9] == pytest.approx(-0.981, abs=0.005)
    assert not e.force_stop.any()
    for _ in range(96):
        e.step(ZERO)
    assert e.force_stop.all()
    assert e.bottle[0, 2] == pytest.approx(e.table_z + 0.05, abs=1e-4)
    assert e.penetration.max() < SLOP_M


@pytest.mark.parametrize("device", ["cpu", 0])
def test_convex_thread_dat(engine, device):
    e = StockEnv(num_envs=2, mode="sdf_dcd", device=device)
    assert e.world.get_dat()["active"]
    for _ in range(20):
        info = e.step(ZERO)
    assert e.world.num_contacts > 2
    assert not info["full_success"].any()
    assert e.penetration.max() < SLOP_M
    assert not any(e.world.dropped_counts().values())
    np.testing.assert_allclose(e.bottle[:, 2], e.table_z + 0.05, atol=1e-4)


def test_native_screw_under_external_torque(engine):
    # Isolate the native screw with a test torque, bypassing the actuator
    # wrapper. No bilateral contacts means this is never a task success.
    e = StockEnv()
    w = e.world
    control = np.zeros((1, 2, 4), "f")
    control[0, 0, 3] = 0.1
    w.set_robot_array(e.screw, "control", control)
    for _ in range(120):
        e.coupling.step()
        e._states = w.get_body_states()
        e._contacts()
        e._advance_thread()
        state = e.evaluate_bottle_state()
        assert abs(state["cap_axial_lift_m"][0] - e.angle[0] * LEAD) < 5e-5
        if e.released[0]:
            break
    assert e.released[0] and e.angle[0] >= RELEASE_RAD
    assert state["cap_detached"][0] and not state["release_witnessed"][0]
    assert not state["full_success"][0]


def test_native_finger_loads_are_object_specific(engine):
    # Contact probe only. Suspend three objects at the home pad centres
    # without gravity, then let the PD servos close on them. The left hand
    # gripping glass in world 2 must not count as gripping the cap.
    e = StockEnv(num_envs=3, kp=400.0)
    w = e.world
    w.set_gravity([0.0, 0.0, 0.0])
    q = w.get_robot_array(e.screw, "q")
    q[:, :3] = [[0, -0.153498, 0.078], [0, 0.153498, 0.078 - e.seated_offset], [0, 0.153498, 0.078]]
    q[[0, 2], 3:7] = [0.0, np.sqrt(0.5), 0.0, np.sqrt(0.5)]
    w.set_robot_array(e.screw, "q", q)
    e.coupling.sync()
    action = ZERO.copy()
    action[[7, 15]] = -0.024
    for _ in range(15):
        info = e.step(action)
    np.testing.assert_equal(e.loaded, [[True, False], [False, True], [False, False]])
    assert not info["full_success"].any()
    assert e.penetration.max() > SLOP_M


def test_consecutive_hold_counter(engine):
    # Unit-test the timer with a synthetic, already-qualified observation.
    e = StockEnv()
    e.witness[:] = e.released[:] = True
    e.angle[:] = RELEASE_RAD
    e._states[e.objects[:, 1], 2] += 0.031
    e.loaded[:] = True
    for _ in range(119):
        assert not e._update_hold()["full_success"][0]
    e.loaded[0, 1] = False
    assert e._update_hold()["hold_duration_s"][0] == 0.0
    e.loaded[:] = True
    for _ in range(119):
        assert not e._update_hold()["full_success"][0]
    assert e._update_hold()["full_success"][0]


def test_free_spin_after_unloaded_release(engine):
    e = StockEnv(num_envs=2)
    w = e.world
    # Deliberately teleport one assembly through release. The geometry
    # becomes free but neither this jump nor later spin earns any credit.
    q = w.get_robot_array(e.screw, "q")
    q[0, 7] = RELEASE_RAD + 0.04
    q[0, 8] = q[0, 7] * LEAD
    w.set_robot_array(e.screw, "q", q)
    e.coupling.sync()
    e.step(ZERO)
    np.testing.assert_equal(e.released, [True, False])
    np.testing.assert_equal(e.objects[0], e.free[0])
    np.testing.assert_equal(e.objects[1], e.attached[1, ::2])
    angle = e.angle.copy()
    cap = e.cap[:1].copy()
    cap[0, 2] += 0.20
    cap[0, 12] = 200.0
    w.set_body_states(cap, int(e.free[0, 1]))
    for _ in range(30):
        info = e.step(ZERO)
    assert info["cap_clearance_m"][0] > 0.01
    assert e.angle[0] == angle[0] and not e.witness.any()
    assert not info["full_success"].any()


@pytest.mark.skipif(os.getenv("MMP_BENCH") != "1", reason="enable only under the popdesk GPU benchmark lock")
@pytest.mark.parametrize("n", [1, 32])
def test_throughput(engine, n):
    # flock -w 300 /tmp/mmp_gpu_bench.lock env MMP_BENCH=1 python -m pytest ...
    e = StockEnv(num_envs=n)
    assert e.world.backend == "cuda"
    action = np.zeros((n, 16))
    for _ in range(20):
        e.step(action)
    runtime = ctypes.CDLL("/usr/local/cuda-12.3/lib64/libcudart.so.12")
    stream = ctypes.c_void_p(e.world.stream_ptr)
    start, end = ctypes.c_void_p(), ctypes.c_void_p()
    for ev in (start, end):
        assert runtime.cudaEventCreate(ctypes.byref(ev)) == 0
    try:
        e.world.synchronize()
        assert runtime.cudaEventRecord(start, stream) == 0
        t0 = time.perf_counter()
        for _ in range(240):
            e.step(action)
        assert runtime.cudaEventRecord(end, stream) == 0
        assert runtime.cudaEventSynchronize(end) == 0
        wall = time.perf_counter() - t0
        ms = ctypes.c_float()
        assert runtime.cudaEventElapsedTime(ctypes.byref(ms), start, end) == 0
        assert ms.value > 0 and np.isfinite(e.robot.q).all()
        print(
            f"{n} worlds, 240 frames, {ms.value:.3f} ms, {wall:.6f} s wall, "
            f"{n * 240000 / ms.value:.2f} env steps/s, wall {n * 240 / wall:.2f}"
        )
    finally:
        for ev in (start, end):
            assert runtime.cudaEventDestroy(ev) == 0
