"""Unit and physics-validation tests for the OpenArm v1 + GL45 reset bank."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from openarm_mmp.fast_sim import MIT, STAGE_2, FastSim
from openarm_mmp.reset_bank import (
    DEFAULT_KD,
    DEFAULT_KP,
    FAMILIES,
    FINGER_HI,
    FINGER_LO,
    HB,
    HI_L,
    HI_R,
    HOME_ARM,
    HOME_FINGER,
    INIT_SUBSTAGES,
    LEAD,
    LO_L,
    LO_R,
    RELEASE_RAD,
    SEAT_OFFSET,
    TABLE_Z,
    ResetBank,
    ResetBankConfig,
    bottle_tilt_deg,
    build_reset_bank,
)


@pytest.fixture(scope="module")
def bank() -> ResetBank:
    cfg = ResetBankConfig(init_count=48, grasped_count=48, unscrew_count=48, seed=12345)
    return build_reset_bank(cfg, verbose=False)


def test_schema_finiteness_and_joint_limits(bank: ResetBank):
    n = len(bank)
    assert n == 144
    assert set(np.unique(bank.family_id).tolist()) == {0, 1, 2}
    assert bank.bottle_position.shape == (n, 3)
    assert bank.bottle_orientation.shape == (n, 4)
    assert bank.cap_unscrew_progress.shape == (n,)
    assert bank.arm_joint_and_gripper_positions.shape == (n, 16)
    assert bank.q.shape == (n, 18)
    assert bank.target.shape == (n, 16)
    assert bank.bottle_pose.shape == (n, 7)
    assert bank.cap_pose.shape == (n, 7)
    assert bank.thread.shape == (n, 3)

    for arr in (
        bank.bottle_position,
        bank.bottle_orientation,
        bank.cap_unscrew_progress,
        bank.arm_joint_and_gripper_positions,
        bank.q,
        bank.target,
        bank.bottle_pose,
        bank.cap_pose,
        bank.thread,
    ):
        assert np.isfinite(arr).all()

    # Unit quaternions & mimic finger equality
    np.testing.assert_allclose(np.linalg.norm(bank.bottle_orientation, axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(bank.cap_pose[:, 3:7], axis=1), 1.0, atol=1e-5)
    np.testing.assert_array_equal(bank.q[:, 7], bank.q[:, 8])
    np.testing.assert_array_equal(bank.q[:, 16], bank.q[:, 17])

    # URDF joint limits
    q16 = bank.arm_joint_and_gripper_positions
    assert (q16[:, 0:7] >= LO_L - 1e-5).all() and (q16[:, 0:7] <= HI_L + 1e-5).all()
    assert (q16[:, 8:15] >= LO_R - 1e-5).all() and (q16[:, 8:15] <= HI_R + 1e-5).all()
    assert (q16[:, [7, 15]] >= FINGER_LO - 1e-6).all() and (q16[:, [7, 15]] <= FINGER_HI + 1e-6).all()

    # Exact engaged screw kinematics for every entry
    angles = bank.cap_unscrew_progress * RELEASE_RAD
    np.testing.assert_allclose(bank.thread[:, 0], angles, atol=1e-4)
    np.testing.assert_array_equal(bank.thread[:, 2], 0.0)
    rb = Rotation.from_quat(bank.bottle_orientation)
    bz = rb.as_matrix()[:, :, 2]
    expected_cap_pos = bank.bottle_position + bz * (SEAT_OFFSET + LEAD * angles)[:, None]
    np.testing.assert_allclose(bank.cap_pose[:, :3], expected_cap_pos, atol=1e-4)


def test_init_family_contract(bank: ResetBank):
    idx = bank.family_indices("init")
    assert len(idx) == 48
    bp = bank.bottle_position[idx]
    bq = bank.bottle_orientation[idx]
    prog = bank.cap_unscrew_progress[idx]
    q16 = bank.arm_joint_and_gripper_positions[idx]

    # Bottle uniformly distributed over table patch and resting on table
    assert bp[:, 0].min() >= 0.30 - 1e-4 and bp[:, 0].max() <= 0.42 + 1e-4
    assert bp[:, 1].min() >= -0.15 - 1e-4 and bp[:, 1].max() <= -0.01 + 1e-4
    assert bp[:, 0].max() - bp[:, 0].min() > 0.08
    assert bp[:, 1].max() - bp[:, 1].min() > 0.09
    np.testing.assert_allclose(bp[:, 2], TABLE_Z + HB, atol=1e-5)

    # Vertical orientation & zero unscrew progress
    np.testing.assert_allclose(bottle_tilt_deg(bq), 0.0, atol=1e-5)
    np.testing.assert_array_equal(prog, 0.0)

    # Left arm is homed
    np.testing.assert_allclose(q16[:, :7], np.broadcast_to(HOME_ARM, (len(idx), 7)), atol=1e-5)
    np.testing.assert_allclose(q16[:, 7], HOME_FINGER, atol=1e-5)

    # Right arm covers all three grasping substages (balanced)
    subs = bank.substage_id[idx]
    for sid in range(len(INIT_SUBSTAGES)):
        assert int((subs == sid).sum()) == 16
    assert (bank.right_holding[idx] == (subs == 2)).all()
    assert not bank.left_holding[idx].any()


def test_grasped_family_contract(bank: ResetBank):
    idx = bank.family_indices("grasped")
    assert len(idx) == 48
    prog = bank.cap_unscrew_progress[idx]
    sr = bank.traj_s_right[idx]
    sl = bank.traj_s_left[idx]
    tilt = bottle_tilt_deg(bank.bottle_orientation[idx])

    np.testing.assert_array_equal(prog, 0.0)
    assert bank.right_holding[idx].all()
    assert not bank.left_holding[idx].any()
    assert bank.verify_right_loaded[idx].all()
    assert not bank.verify_left_loaded[idx].any()

    # Both arms span the transport trajectory independently
    assert sr.min() < 0.15 and sr.max() > 0.85
    assert sl.min() < 0.15 and sl.max() > 0.85
    assert np.abs(sr - sl).mean() > 0.15
    # Bottle orientation varies inside gripper while remaining upright (< 25 deg)
    assert tilt.max() > 3.0 and tilt.max() < 25.0

    # Verify bottles sit inside the right gripper jaws (deep toward palm, not only at tips)
    from openarm_mmp.reset_bank import OpenArmIK

    ik = OpenArmIK()
    depths = []
    for i in idx:
        tcp_pos, tcp_rot = ik.tcp_pose("right", bank.arm_joint_and_gripper_positions[i, 8:15])
        depths.append(float(np.dot(bank.bottle_position[i] - tcp_pos, tcp_rot[:, 2])))
    depths = np.asarray(depths)
    assert depths.min() < -0.015, f"expected deep in-gripper grasps, got min depth {depths.min():.4f}m"
    assert depths.mean() < -0.008, f"expected centered-in-jaw grasps, got mean depth {depths.mean():.4f}m"


def test_unscrew_progress_family_contract(bank: ResetBank):
    idx = bank.family_indices("unscrew-progress")
    assert len(idx) == 48
    prog = bank.cap_unscrew_progress[idx]
    lh = bank.left_holding[idx]
    rh = bank.right_holding[idx]

    # Cap unscrew progress spans [0, 1)
    assert prog.min() >= 0.0 and prog.max() < 1.0
    assert prog.min() < 0.12 and prog.max() > 0.88

    # Right arm always holding; left arm balanced holding vs not holding
    assert rh.all()
    assert int(lh.sum()) == 24
    assert int((~lh).sum()) == 24
    assert bank.verify_right_loaded[idx].all()
    assert (bank.verify_left_loaded[idx] == lh).all()


def test_fastsim_reload_and_persistence_roundtrip(bank: ResetBank, tmp_path):
    save_path = tmp_path / "bank.npz"
    bank.save(save_path)
    loaded = ResetBank.load(save_path)
    assert len(loaded) == len(bank)
    np.testing.assert_array_equal(loaded.family_id, bank.family_id)
    np.testing.assert_array_equal(loaded.q, bank.q)
    np.testing.assert_array_equal(loaded.bottle_pose, bank.bottle_pose)
    np.testing.assert_array_equal(loaded.cap_pose, bank.cap_pose)
    np.testing.assert_array_equal(loaded.cap_unscrew_progress, bank.cap_unscrew_progress)

    # Apply sampled states to FastSim Stage 2 MIT and verify clean multi-step rollout
    rng = np.random.default_rng(7)
    idx = loaded.sample_indices(64, rng=rng)
    with FastSim(64, dt=0.002, stage=STAGE_2, mode=MIT) as sim:
        loaded.apply_to_fast_sim(sim, idx, kp=DEFAULT_KP, kd=DEFAULT_KD)
        for _ in range(15):
            sim.step(steps=1)
            st = sim.get_state(["bottle_pose", "forces", "diagnostics", "thread"])
            assert np.isfinite(st["bottle_pose"]).all()
            assert float(st["diagnostics"][:, 0].max()) <= 0.002
            assert float(st["diagnostics"][:, 1].max()) <= 25.0
            assert (st["thread"][:, 2] < 0.5).all()
        f = st["forces"]
        r_loaded = (f[:, 4] >= 0.5) & (f[:, 6] >= 0.5)
        l_loaded = (f[:, 1] >= 0.5) & (f[:, 3] >= 0.5)
        assert (r_loaded == loaded.right_holding[idx]).all()
        assert (l_loaded == loaded.left_holding[idx]).all()


def test_saved_reset_bank_artifact():
    from pathlib import Path

    artifact = Path(__file__).resolve().parents[1] / "configs/reset_bank.npz"
    if not artifact.is_file():
        pytest.skip("configs/reset_bank.npz not generated")
    saved = ResetBank.load(artifact)
    assert len(saved) == 3072
    for fam in FAMILIES:
        assert len(saved.family_indices(fam)) == 1024
    assert float(saved.verify_penetration_m.max()) <= 0.0015
    assert float(saved.verify_peak_force_n.max()) <= 20.0
    assert (saved.verify_right_loaded == saved.right_holding).all()
    assert (saved.verify_left_loaded == saved.left_holding).all()
