"""CPU checks. Real integration tests use the read-only cache and calibration assets."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("mcap_protobuf")
pytest.importorskip("mujoco")
pytest.importorskip("numba")

from mcap.reader import make_reader
from mcap_protobuf.decoder import DecoderFactory
from openarm_mmp import cameras
from openarm_mmp import real2sim as twin
from openarm_mmp import sysid as sid
from scipy.spatial.transform import Rotation

FILES = json.loads((sid.CONFIG / "anvil_data_manifest.json").read_text())["files"]
PARAMS = json.loads((sid.CONFIG / "anvil2_sysid.json").read_text())
SEEDS = json.loads((sid.CONFIG / "real_home_seeds.json").read_text())["seeds"]
real = pytest.mark.skipif(
    not (sid.CACHE.is_dir() and sid.URDF.exists()), reason="popdesk integration"
)
calibrated = pytest.mark.skipif(
    not sid.CALIB.is_dir(), reason="Dec 9 calibration files required"
)


def test_split_and_provenance():
    train = {i["path"] for i in FILES if i["split"] == "train"}
    assert train == set(PARAMS["train"])
    assert len(train) == 27 and all(p.startswith("actuator-sysid-") for p in train)
    assert len({i["sha256"] for i in FILES}) == len(FILES)
    assert {sid.excitation(p) for p in train} == set(range(14)) | {None}
    assert len(PARAMS["episodes"]) == 39
    assert twin.aggregate(PARAMS["episodes"]) == PARAMS["rmse"]
    assert all(j["provenance"] == "anvil2_sysid" for j in PARAMS["joints"])
    assert all(0.004 < j["velocity_lpf_s"] < 0.006 for j in PARAMS["joints"])
    assert all(
        g["provenance"]
        in {
            "anvil2_sysid",
            "dec9_calib",
            "openarm_v1_urdf",
            "din_168_1",
            "unverified_placeholder",
        }
        for g in twin.WORKCELL.values()
    )


def test_wire_clamp_and_motor_feedback():
    np.testing.assert_allclose(
        twin.motor_torque(2.0, 1.0, 3.0, 4.0, 700.0, 12.0, -0.1), 514.9
    )
    np.testing.assert_allclose(
        twin.motor_torque(2.0, 1.0, 3.0, 4.0, 0.1, 0.05, -0.1), 0.15
    )


@real
def test_cache_and_clocks():
    sid.check_manifest(FILES)
    path = sid.CACHE / "actuator-sysid-stationary/0001.mcap"
    e = sid.read_episode(path)
    assert len(e.q) == 203 and e.q.shape == e.kd.shape == (203, 16)
    assert e.t_ns[0] == 542189623716814 and e.log_ns[0] == 1796648207470374674
    assert np.ptp(np.diff(e.t_ns)) > 2_000_000
    assert e.kd.max() == 12 and np.allclose(e.q_des[:, 3], np.pi / 2)
    with path.open("rb") as f:
        reader = make_reader(f, decoder_factories=[DecoderFactory()])
        actual = np.array(
            [
                [d.joints[k].position for k in (14, 15, 16, 17)]
                for _, _, _, d in reader.iter_decoded_messages(
                    topics=["/robot/joint_states"]
                )
            ]
        )
    np.testing.assert_allclose(sid.urdf_q(e.q)[:, sid.MJ_JAWS], actual, atol=1e-12)
    np.testing.assert_allclose(sid.gravity_scales(), PARAMS["gravity"]["scale"])


@real
def test_fit_skips_validation_files(monkeypatch):
    paths = []

    def watch(path):
        paths.append(path)
        raise RuntimeError("first access")

    monkeypatch.setattr(sid, "read_episode", watch)
    with pytest.raises(RuntimeError, match="first access"):
        sid.fit(sorted(FILES, key=lambda i: i["split"] == "train"))
    assert paths == [sid.CACHE / PARAMS["train"][0]]


@real
def test_no_sensor_leakage_and_divergence():
    e = sid.read_episode(sid.CACHE / "human-bottle-unscrew/0001.mcap")
    for field, value in vars(e).items():
        setattr(e, field, value[:560])
    pred = twin.simulate(e, PARAMS)
    assert np.ptp(pred.q[:, 15]) > 1.0
    expected = twin.motor_torque(
        pred.q, pred.qd, e.q_des, e.qd_des, e.kp, e.kd, e.tau_ff
    )
    np.testing.assert_allclose(pred.jaw_torque, expected[:, sid.JAWS], atol=1e-12)
    corrupted = copy.deepcopy(e)
    for key in ("q", "qd", "tau"):
        getattr(corrupted, key)[1:] += 0.75
    corrupted.log_ns[1:] += 1_000_000
    after = twin.simulate(corrupted, PARAMS)
    for key in vars(pred):
        np.testing.assert_array_equal(getattr(pred, key), getattr(after, key))
    errors, events = twin.monitor(e, pred)
    assert events[0]["signal"] == "finger_m"
    assert events[0]["start_ns"] in e.t_ns
    assert np.max(abs(errors["finger_m"])) > 0.02
    assert twin.home_seed(e, "sample") is not None
    for key in ("q_des", "q"):
        closed = copy.deepcopy(e)
        getattr(closed, key)[1, 7] = -1.25
        assert twin.home_seed(closed, "sample") is None


@real
def test_all_seeds_are_prefixes():
    assert len(SEEDS) == 6
    rejected = "human-bottle-unscrew/0003.mcap"
    assert twin.home_seed(sid.read_episode(sid.CACHE / rejected), rejected) is None
    for seed in SEEDS:
        e = sid.read_episode(sid.CACHE / seed["path"])
        assert twin.home_seed(e, seed["path"]) == seed
        assert seed["type"] == "from_home" and seed["t_ns"] == e.t_ns[0]
        assert min(np.array(seed["q"])[sid.JAWS]) > 0.045
        assert max(np.array(seed["q"])[sid.JAWS]) <= 0.05
        assert seed["verified_through_ns"] - seed["t_ns"] >= 100_000_000


@real
def test_held_out_forward_replay():
    item = next(i for i in FILES if i["split"] == "held_out")
    original = next(row for row in PARAMS["episodes"] if row["path"] == item["path"])
    result, _ = twin.evaluate((item, PARAMS))
    assert result["rmse"] == pytest.approx(original["rmse"], rel=1e-6, abs=1e-9)


@calibrated
def test_opencv_oracle_and_fk():
    model = sid.load_model()
    data = sid.mj.MjData(model)
    sid.mj.mj_kinematics(model, data)
    points = np.random.default_rng(42).uniform(-0.8, 0.8, (250, 3))
    points[:, 2] += 1.5
    cams = cameras.load_cameras()
    assert len(cams) == 4
    for name, cam in cams.items():
        project = (
            cv2.fisheye.projectPoints
            if cam.distortion_model == "equidistant"
            else cv2.projectPoints
        )
        pixels, _ = project(points[:, None, :], np.zeros(3), np.zeros(3), cam.K, cam.D)
        np.testing.assert_allclose(cam.project(points), pixels[:, 0], atol=1e-9, rtol=0)
        np.testing.assert_allclose(
            cam.unproject(pixels[:, 0], points[:, 2]), points, atol=1e-9
        )
        assert np.isnan(cam.project([0, 0, -1])).all()
        np.testing.assert_allclose(cam.project([0, 0, 1]), cam.K[:2, 2])
        T = np.eye(4)
        body = data.body(cam.parent_link)
        T[:3, :3] = body.xmat.reshape(3, 3)
        T[:3, 3] = body.xpos
        ext = json.loads((sid.CALIB / "extrinsics" / f"{name}.json").read_text())
        reference = ext["T_world_cam"] or ext["T_world_cam_at_corrected_q_zero"]
        np.testing.assert_allclose(cam.world_pose(T), reference, atol=1e-5)


@calibrated
def test_depth_lm_and_view_selection():
    for cam in cameras.load_cameras().values():
        T = np.eye(4)
        T[2, 3] = 0.42
        other = T.copy()
        other[2, 3] = -0.42
        d, mask = cam.render([T, other])
        assert not mask[1].any()
        x, y = np.rint(cam.K[:2, 2]).astype(int)
        assert d[0, y, x] == pytest.approx(0.42)
        cap, _ = cam.render(T, parts=(cameras.CAP,))
        assert cap[y, x] == pytest.approx(0.50)
        T[:3, 3] = [0.03, 0.02, 0.42]
        T[:3, :3] = Rotation.from_rotvec([0.21, 0.8, 0.1]).as_matrix()
        d, mask = cam.render(T)
        initial = cameras.increment(T, np.array([0.006, -0.004, 0.015, 0.07, -0.04, 0]))
        for data in [d, None]:
            result, fit = cameras.align_pose(cam, initial, mask, data)
            assert fit.success
            assert np.linalg.norm(result[:3, 3] - T[:3, 3]) < 0.005
            assert result[:3, 2] @ T[:3, 2] > 0.995
        good, bad = cameras.score_views(cam, [T, other])
        assert good["score"] > bad["score"] == 0
        assert (
            cameras.score_views(cam, T, occluder_depth=np.full_like(d, 0.1))[0]["score"]
            == 0
        )


@real
def test_decoded_camera_evidence(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from verify_task3_cameras import validate

    evidence = validate()
    for name, row in evidence["views"].items():
        assert abs(row["skew_ns"]) < 5_000_000
        assert row["fk_pixels"] > 1000 and row["finger_edge_median_px"] < 8
        assert row["cap_iou"] > 0.2
        if "wrist" not in name:
            assert row["bottle_iou"] > 0.6
