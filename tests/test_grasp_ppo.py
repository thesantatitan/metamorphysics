"""The native learner consumes a fixed layout. Never mix evaluation rows into PPO."""

import json

import numpy as np

from openarm_mmp.train_grasp import BANK, export_bank


def test_grasp_split_and_native_layout(tmp_path):
    split = export_bank(tmp_path)
    assert split == json.loads((tmp_path / "split.json").read_text())
    assert sorted(sum(split.values(), [])) == list(range(4096))
    with np.load(BANK, allow_pickle=False) as bank:
        for name, n in (("train", 1638), ("val", 205), ("test", 205)):
            ids = split[name]
            np.testing.assert_array_equal(np.bincount(bank["substage_id"][ids]), [n, n])
            assert not bank["right_holding"][ids].any()
            assert not bank["verify_right_loaded"][ids].any()
            if name == "test":
                assert not (tmp_path / "test.bin").exists()
                continue
            rows = np.fromfile(tmp_path / f"{name}.bin", dtype="<f4").reshape(2 * n, 52)
            for key, start, end in (
                ("q", 0, 18), ("target", 18, 34), ("bottle_pose", 34, 41),
                ("cap_pose", 41, 48), ("thread", 48, 51),
            ):
                np.testing.assert_array_equal(rows[:, start:end], bank[key][ids])
            np.testing.assert_array_equal(rows[:, 51], bank["substage_id"][ids])
