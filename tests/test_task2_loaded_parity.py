"""Run with OPENARM_STOCK_PARITY=1 under the SPEC GPU lock on popdesk."""
import os

import numpy as np
import pytest

from openarm_mmp.loaded_parity import DT, DURATION, errors, measure, record, replay, summary
from openarm_mmp.stock_env import LEAD, RELEASE_M, RELEASE_RAD

pytestmark = pytest.mark.skipif(
    os.getenv("OPENARM_STOCK_PARITY") != "1", reason="requires Stock Bullet 4 CUDA and FastSim"
)


def compare(case):
    stock = record(case)
    fast = replay(stock)
    assert len(stock["control"]) == len(fast["q"]) == round(DURATION[case] / DT)
    np.testing.assert_array_equal(stock["control"][:, :, 1], 500)
    np.testing.assert_array_equal(stock["control"][:, :, 2], 5)
    np.testing.assert_array_equal(stock["control"][:, [7, 15], 3], 0)
    assert stock["valid"].all()
    err = errors(stock, fast)
    assert err["arm_rad"] < .001
    return stock, fast, err


def test_impact_and_settling():
    stock, fast, err = compare("drop")
    for trace in (stock, fast):
        out = summary("drop", trace, stock)
        assert .124 <= out["impact_s"] <= .132
        assert out["rim_depth_mm"] < .05
        assert out["rebound_mm"] < .15
        assert out["peak_tilt_deg"] < .3
        assert abs(out["rest_z_mm"] - (stock["table_z"] + .05) * 1000) < .02
    assert err["glass_mm"] < .08 and err["tilt_deg"] < .07


@pytest.mark.parametrize("case", ["slide", "tip"])
def test_lateral_impulse(case):
    stock, fast, err = compare(case)
    a, b = (summary(case, trace, stock) for trace in (stock, fast))
    if case == "slide":
        for m in (a, b):
            assert m["tip30_s"] is None and 4 < m["peak_tilt_deg"] < 12
            assert 3 < m["base_dx_mm"] < 8
        assert err["base_mm"] < 1 and err["tilt_deg"] < 3
    else:
        assert abs(a["tip30_s"] - b["tip30_s"]) <= 2 * DT
        assert min(a["peak_tilt_deg"], b["peak_tilt_deg"]) > 85
        assert err["glass_mm"] < 3 and err["tilt_deg"] < 1


def test_bilateral_approach_and_squeeze():
    stock, fast, err = compare("squeeze")
    for trace in (stock, fast):
        m = measure(trace, stock)
        assert not m["loaded"][:10].any()
        assert m["loaded"][-250:].all()
        steady = m["force"][-50:].mean(0)
        assert np.all((steady > 3) & (steady < 6))
        assert not m["released"].any()
    assert err["jaw_mm"] < .15 and err["pad_n"] < .6
    assert err["glass_mm"] < .15 and err["cap_mm"] < .2
    assert err["bilateral_disagreement"] < .01


@pytest.mark.parametrize("case", ["twist", "twist_light"])
def test_loaded_three_turn_release_and_hold(case):
    stock, fast, err = compare(case)
    assert stock["witness"][-1]
    for trace in (stock, fast):
        m = measure(trace, stock)
        out = summary(case, trace, stock)
        assert out["release_loaded"] and out["loaded_clear_s"] >= .5
        assert abs(out["release_lift_mm"] - 12) < .1
        assert m["clearance"][-250:].min() >= .010
        assert m["loaded"][-250:].all()
        crossing = int(np.flatnonzero(trace["released"])[0])
        assert trace["released"][crossing:].all()
        theta = trace["angle"][:crossing]
        assert abs(theta[0]) < .001
        # Stock's axial follower can trail the spin joint by one tick.
        # Check the first simultaneous crossing of both DIN thresholds.
        past = (trace["angle"] >= RELEASE_RAD) & (m["lift"] >= RELEASE_M)
        assert np.flatnonzero(past)[0] == crossing
        assert np.max(np.abs(np.diff(trace["angle"][:crossing + 1]))) < .04
        assert np.max(np.abs(m["lift"][:crossing] - LEAD * theta)) < .0001
        # Verify loaded rotation during each turn, independent of final pose.
        delta = np.diff(theta, prepend=theta[0])
        for turn in range(3):
            driving = (theta >= 2 * np.pi * turn) & (theta < 2 * np.pi * (turn + 1))
            assert delta[driving & m["loaded"][:crossing]].sum() > 5.8
    assert abs(stock["released"].sum() - fast["released"].sum()) * DT < .02
    assert err["jaw_mm"] < .2 and err["pad_n"] < .55
    assert err["angle_rad"] < .035 and err["lift_mm"] < .12
    assert err["glass_mm"] < .35 and err["cap_mm"] < .45
    assert err["tilt_deg"] < .3 and err["bilateral_disagreement"] < .01
    # Include intermittent contact, the release transition and the free cap.
    for key, repeated in replay(stock).items():
        assert fast[key].tobytes() == repeated.tobytes(), key
