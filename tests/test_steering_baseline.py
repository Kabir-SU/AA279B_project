"""Baseline for the open-loop Edelbaum controller, and the target to beat.

`lowthrust.control.edelbaum_open_loop` replays a planned beta profile and cannot react
to what the spacecraft does. Under J2, drag and eclipse the orbit therefore
walks away from the plan, and the eccentricity it picks up is never recovered.
These tests pin that behaviour so a feedback law can be measured against it
rather than against memory.

The characterization test is *expected to fail* once steering improves. That
is the point: it forces the improvement to be acknowledged rather than
absorbed. Update the numbers deliberately when it does.
"""

import numpy as np
import pytest
from astro import cart_to_coe
from constants import DAY_TO_SEC, MU_EARTH, R_EARTH
from scenarios.gps_deployment import build
from sim import Simulator

SAMPLE_DAYS = (1.0, 3.0, 5.0)

# Measured 2026-12-01 on the open-loop controller, satellite w0_0 of the
# GPS Walker 24/6/1 deployment: 300 km equatorial injection, 1 N at Isp
# 3000 s, J2 + drag + cylindrical eclipse. Target orbit is 20200 km at 55 deg.
BASELINE = {
    1.0: {"altitude": 466.0, "e": 0.0118, "inc": 0.25},
    3.0: {"altitude": 828.5, "e": 0.0359, "inc": 0.79},
    5.0: {"altitude": 1244.2, "e": 0.0552, "inc": 1.37},
}

# Apa's Assumption 1. The averaged planner has no eccentricity state, so a
# run that leaves this band is outside the model its plan was built with.
ECCENTRICITY_LIMIT = 0.05


@pytest.fixture(scope="module")
def flown():
    """Elements at SAMPLE_DAYS from one propagation of the planned schedule."""
    satellites, _, _ = build(mode="one")
    simulator = Simulator(
        satellites, perturbations=("J2", "drag"), rtol=1e-8, atol=1e-10
    )
    marks = np.array(SAMPLE_DAYS) * DAY_TO_SEC
    _, states = simulator.propagate((0.0, marks[-1]), t_eval=marks, max_step=180)
    out = {}
    for k, day in enumerate(SAMPLE_DAYS):
        a, e, inc, *_ = cart_to_coe(states[0, :3, k], states[0, 3:6, k], MU_EARTH)
        out[day] = {"altitude": a - R_EARTH, "e": e, "inc": np.rad2deg(inc)}
    return out


@pytest.mark.parametrize("day", SAMPLE_DAYS)
def test_open_loop_matches_its_recorded_baseline(flown, day):
    """Characterization: fails when steering changes, by design."""
    got, want = flown[day], BASELINE[day]
    assert got["altitude"] == pytest.approx(want["altitude"], abs=5.0)
    assert got["e"] == pytest.approx(want["e"], abs=2e-3)
    assert got["inc"] == pytest.approx(want["inc"], abs=0.05)


def test_eccentricity_grows_monotonically_under_open_loop(flown):
    """The failure mode in one line: nothing ever brings e back down."""
    history = [flown[day]["e"] for day in SAMPLE_DAYS]
    assert history == sorted(history)
    assert history[-1] > 4.0 * history[0]


def test_inclination_barely_moves_in_the_first_days(flown):
    """1.4 deg of 55 after five days: the transfer is altitude-first."""
    assert flown[SAMPLE_DAYS[-1]]["inc"] < 2.0


@pytest.mark.xfail(
    reason="Open-loop Edelbaum cannot hold eccentricity; closing the loop is "
    "the work this branch exists for. Flips to XPASS when it lands.",
    strict=False,
)
def test_target_eccentricity_stays_inside_apas_assumption(flown):
    """Definition of done for the steering work."""
    worst = max(flown[day]["e"] for day in SAMPLE_DAYS)
    assert worst <= ECCENTRICITY_LIMIT
