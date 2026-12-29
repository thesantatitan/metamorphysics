"""Hardware integration on popdesk. Run under the GPU lock via run_integrated_verify.sh."""

import hashlib
import json
import os
import select
import signal
import socket
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    os.getenv("OPENARM_INTEGRATED") != "1", reason="requires locked popdesk integration run"
)


def test_stock_runtime_calibration_and_gains(tmp_path):
    from openarm_mmp.stock_env import ASSETS, StockEnv

    env = StockEnv()
    env.kp, env.kd = np.full(16, 800.), 12.
    env.step(np.zeros(16))
    np.testing.assert_equal(env._control[0, env.actuators, 1], 500.)
    np.testing.assert_equal(env._control[0, env.actuators, 2], 5.)
    env.kd = np.nan
    with pytest.raises(ValueError, match="finite"):
        env.step(np.zeros(16))

    (tmp_path / "sim-workflows-testing").symlink_to(ASSETS / "sim-workflows-testing")
    path = tmp_path / "anvil-newstack/calibrations/joint_offsets.json"
    path.parent.mkdir(parents=True)
    calibration = json.loads((ASSETS / path.relative_to(tmp_path)).read_text())
    calibration["offsets_rad"][7] = 1e-9
    path.write_text(json.dumps(calibration))
    with pytest.raises(ValueError, match="zero software joint offsets"):
        StockEnv(assets=tmp_path)


def test_gl45_consistency():
    from openarm_mmp.fast_sim import FastSim
    from openarm_mmp.stock_env import ASSETS, RELEASE_M, RELEASE_RAD

    cfg = json.loads((ROOT / "configs/bottle_gl45.json").read_text())
    stock = json.loads((ASSETS / "sim-workflows-testing/config/bottle.json").read_text())
    for key, value in cfg["geometry"].items():
        if isinstance(value, (int, float)):
            assert value == stock[key]
    thread = cfg["thread"]
    for key in ("starts", "pitch_m", "neck_turns", "neck_major_diameter_m",
                "neck_minor_diameter_m", "cap_major_diameter_m", "cap_minor_diameter_m"):
        assert thread[key] == stock["thread"][key]
    assert thread["turn_count_source"] == "user_measurement_20261208"
    assert thread["release_lift_m"] == RELEASE_M == thread["pitch_m"] * thread["neck_turns"]
    assert thread["release_angle_rad"] == RELEASE_RAD
    dynamics = cfg["thread_dynamics"]
    assert dynamics["provenance"] == "unverified_placeholder"
    keys = ("breakaway_torque_Nm", "running_torque_Nm", "seal_release_angle_rad", "damping_Nm_s_per_rad")
    values = [dynamics[k] for k in keys] + [dynamics["thread_friction"]]
    assert values == [stock["thread_dynamics"][k]["value"] for k in keys] + [
        stock["thread_model"]["contact"]["friction"]["value"]
    ]
    with FastSim(1) as sim:
        np.testing.assert_allclose(sim.get_state(["params"])["params"][0, :5], values)


@pytest.mark.parametrize("backend", ["fast", "stock"])
def test_live_quartet(backend, monkeypatch, tmp_path):
    from openarm_mmp.renderer import SEG_BOTTLE, SEG_CAP, WorkcellRenderer
    from openarm_mmp.visual_assets import HOME, POLICY_CAMERAS, load_asset_bundle, pixel_rays
    from openarm_mmp.webapp.sim_session import Physics

    monkeypatch.chdir(tmp_path)
    bundle = load_asset_bundle()
    physics = Physics(backend, bundle)
    try:
        if backend == "fast":
            assert physics.engine.stage == 2 and physics.engine.device_ptrs()["q"]
        else:
            assert physics.engine.world.backend == "cuda"
        initial = physics.poses()
        target = HOME.copy()
        # Roll the left wrist to see past the finger occluding the glass at HOME.
        target[6], target[8] = .45, .1
        for _ in range(4):
            physics.advance(target)
        poses = physics.poses()
        assert not np.allclose(initial["left_link7"], poses["left_link7"])
        # The two mesh origins are 34 and 92.5 mm above the same seated base.
        relative = np.linalg.inv(poses["bottle"]) @ poses["cap"]
        np.testing.assert_allclose(relative[:3, 3], [0, 0, .0585], atol=.0002)
        with WorkcellRenderer(bundle, overview=False) as rig:
            assert "NVIDIA RTX A6000" in rig.ctx.info["GL_RENDERER"]
            frames = rig.render(poses)
            assert tuple(frames) == POLICY_CAMERAS
            for name, frame in frames.items():
                assert frame.rgb.shape == (240, 320, 3) and frame.rgb.std() > 20
                assert np.isfinite(frame.depth_m).all()
                rays, _ = pixel_rays(bundle.cameras[name], 320, 240)
                for part, label, radius, low, high in (
                    ("bottle", SEG_BOTTLE, .028, -.034, .066),
                    ("cap", SEG_CAP, .027, -.0125, .0125),
                ):
                    mask = frame.segmentation == label
                    assert mask.sum() > 20, (backend, name, part)
                    # Back-project the depth pixels into each live object's local frame.
                    local = np.linalg.inv(poses[part]) @ frame.T_world_cam
                    points = rays[mask] * (frame.depth_m[mask] / rays[mask, 2])[:, None]
                    xyz = points @ local[:3, :3].T + local[:3, 3]
                    assert np.linalg.norm(xyz[:, :2], axis=1).max() < radius + .002
                    assert xyz[:, 2].min() > low - .002 and xyz[:, 2].max() < high + .002
                colors = frame.rgb[frame.cap_mask].astype(int)
                assert (colors[:, 2] > colors[:, 0] + 15).mean() > .8
    finally:
        physics.close()


def test_wire_replay_torque():
    from openarm_mmp.fast_sim import MIT, STAGE_2, FastSim
    from openarm_mmp.sysid import ARMS, JAWS, JAW_SCALE, gravity_scales

    # A short interval isolates the first feedback sample from subsequent motion.
    # Both worlds receive identical motor commands but start with different jaws.
    with FastSim(2, mode=MIT, stage=STAGE_2) as sim:
        q = sim.get_state(["q"])["q"]
        q[:, [3, 12]] = np.pi / 2
        q[1, [7, 8, 16, 17]] = .03
        target, kp = np.full(16, .001), np.full(16, 800.)
        target[[3, 11]] += np.pi / 2
        target[JAWS], kp[JAWS] = .04 / JAW_SCALE, .1
        sim.set_state(q=q, target=target, kp=kp, kd=np.full(16, 12.),
                      target_qd=np.full(16, .01), effort=np.full(16, .02))
        sim.replay_interval(1e-7, JAW_SCALE)
        state = sim.get_state(["tau", "forces"])
        assert not state["forces"].any()
        torque = state["tau"]
        # No additional simulated gravity feedforward. Gains saturate on the wire.
        expected = (500 * .001 + 5 * .01 + .02) / gravity_scales()
        for row in torque:
            np.testing.assert_allclose(row[ARMS], expected, atol=1e-4)
        jaw = (.1 * (.04 - q[:, [7, 16]]) / JAW_SCALE + .07) / JAW_SCALE
        np.testing.assert_allclose(torque[:, JAWS], jaw, atol=1e-4)


def test_open_loop_mcap():
    from openarm_mmp.fast_replay import DEFAULT_RECORDING, read_episode, report, simulate

    episode = read_episode(DEFAULT_RECORDING)
    prediction = simulate(episode)
    metrics = report(episode, prediction)
    print("Stage 2 MIT", json.dumps(metrics, allow_nan=False))
    assert metrics["samples"] == 3589 and np.ptp(prediction.q[:, 3]) > .01
    assert all(np.isfinite(v) and v > 0 for v in metrics["rmse"].values())
    # Poison every feedback channel after reset. Even the jaw torque must be unchanged.
    poisoned = replace(episode, q=episode.q.copy(), qd=episode.qd.copy(), tau=episode.tau.copy())
    poisoned.q[1:] = poisoned.qd[1:] = poisoned.tau[:] = np.nan
    other = simulate(poisoned)
    for key in ("q", "qd", "tcp", "jaw_torque"):
        np.testing.assert_array_equal(getattr(prediction, key), getattr(other, key))


def test_graph_train_eval(tmp_path):
    checkpoint = tmp_path / "stage0.chk"

    def run(mode, *args):
        cmd = [sys.executable, "-m", "openarm_mmp.train_ppo", mode, "--sim", "--worlds",
               "64", "--steps", "4", "--horizon", "64", *args]
        row = json.loads(subprocess.check_output(cmd, cwd=tmp_path, timeout=90, text=True))
        assert row["mode"] == mode and row["graph"] == 1 and row["backend"] == "openarm"
        assert row["checkpoint_sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        return row

    train = run("train", "--stage", "0", "--iterations", "3", "--save", checkpoint)
    assert train["stage"] == 0 and train["adam_step"] > 0
    evaluations = [run("eval", "--load", checkpoint) for _ in range(2)]
    for row in evaluations:
        assert row["stage"] == 2 and row["buckets"]["from_home"]["episodes"] == 64
        for field in ("width", "adam_step", "norm_count", "checkpoint_sha256"):
            assert row[field] == train[field]
    assert evaluations[0]["buckets"] == evaluations[1]["buckets"]
    print("Stage 2 repeat eval", json.dumps(evaluations[0]))


def test_viewer_loopback(tmp_path):
    url = "http://127.0.0.1:8789"

    def request(path, body=None):
        payload = None if body is None else json.dumps(body).encode()
        req = Request(url + path, payload, {"Content-Type": "application/json"})
        with urlopen(req, timeout=30) as response:
            return response.read()

    process = subprocess.Popen(
        [sys.executable, "-m", "openarm_mmp.webapp.server", "--backend", "stock", "--port", "8789"],
        stdout=subprocess.PIPE, text=True, cwd=tmp_path,
    )
    try:
        assert select.select([process.stdout], [], [], 30)[0]
        assert process.stdout.readline().strip() == url
        for backend in ("stock", "fast"):
            if backend == "fast":
                request("/backend", {"backend": backend})
            before = request("/frame")
            after = request("/step", {"arm": 8, "jaw": 35})
            assert after.startswith(b"\xff\xd8") and before != after
            status = json.loads(request("/status"))
            assert status["backend"] == backend and status["tick"] == 1
            assert "RTX A6000" in status["renderer"]
    finally:
        process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            raise
    assert process.returncode == 0
    with socket.socket() as sock:
        assert sock.connect_ex(("127.0.0.1", 8789)) != 0
