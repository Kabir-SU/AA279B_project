"""Stage mass model: payload, propellant and inert mass must close.

The defect these guard against is counting burnout mass as delivered payload.
Burnout includes the tanks, engine and structure that carried the propellant,
and at the mass ratios a chemical transfer to MEO needs, that inert mass is
several times the payload.
"""

import numpy as np
import pytest
from burns import propellant_for
from constants import G0
from sizing import (
    INERT_FRACTION,
    max_stage_delta_v,
    payload_for_wet_mass,
    stage_for_payload,
)


def test_masses_sum_to_the_vehicle():
    stage = payload_for_wet_mass(1630.0, 4.0, 320.0)
    assert stage.wet == pytest.approx(1630.0, rel=1e-12)
    assert stage.payload + stage.propellant + stage.inert == pytest.approx(
        stage.wet, rel=1e-12
    )
    assert stage.burnout == pytest.approx(stage.payload + stage.inert, rel=1e-12)


def test_propellant_obeys_the_rocket_equation():
    wet, dv, isp = 1630.0, 4.0, 320.0
    stage = payload_for_wet_mass(wet, dv, isp)
    assert stage.propellant == pytest.approx(propellant_for(dv, wet, isp), rel=1e-12)
    # Tsiolkovsky relates wet mass to the mass still flying at cutoff, which
    # here is burnout plus nothing else, so wet/(wet - propellant) is exp(dv/c).
    assert wet / (wet - stage.propellant) == pytest.approx(
        np.exp(dv * 1000.0 / (isp * G0)), rel=1e-12
    )


def test_mass_ratio_is_wet_over_burnout():
    stage = payload_for_wet_mass(1630.0, 4.0, 320.0)
    assert stage.mass_ratio == pytest.approx(stage.wet / stage.burnout, rel=1e-12)


def test_inert_mass_is_the_stated_fraction_of_propellant():
    stage = payload_for_wet_mass(1630.0, 4.5, 320.0)
    assert stage.inert == pytest.approx(INERT_FRACTION * stage.propellant, rel=1e-12)


def test_payload_is_well_under_burnout_at_transfer_mass_ratios():
    """The whole point: burnout overstates what is delivered."""
    stage = payload_for_wet_mass(1630.0, 4.0, 320.0)
    assert stage.payload < stage.burnout
    assert stage.burnout / stage.payload > 1.4


def test_sizing_and_capacity_are_inverse():
    payload, dv, isp = 450.0, 4.2, 320.0
    sized = stage_for_payload(payload, dv, isp)
    back = payload_for_wet_mass(sized.wet, dv, isp)
    assert back.payload == pytest.approx(payload, rel=1e-9)
    assert back.propellant == pytest.approx(sized.propellant, rel=1e-9)
    assert back.inert == pytest.approx(sized.inert, rel=1e-9)


def test_payload_falls_to_zero_at_the_single_stage_ceiling():
    isp = 320.0
    ceiling = max_stage_delta_v(isp)
    assert payload_for_wet_mass(1000.0, ceiling, isp).payload == pytest.approx(
        0.0, abs=1e-9
    )
    assert payload_for_wet_mass(1000.0, 0.99 * ceiling, isp).feasible
    assert not payload_for_wet_mass(1000.0, 1.01 * ceiling, isp).feasible


def test_ceiling_matches_the_closed_form():
    isp, f = 320.0, INERT_FRACTION
    expected = isp * G0 * np.log(1.0 + 1.0 / f) / 1000.0
    assert max_stage_delta_v(isp, f) == pytest.approx(expected, rel=1e-12)


def test_sizing_refuses_a_transfer_past_the_ceiling():
    isp = 320.0
    with pytest.raises(ValueError, match="cannot fly"):
        stage_for_payload(500.0, 1.05 * max_stage_delta_v(isp), isp)


def test_a_better_stage_delivers_more():
    light = payload_for_wet_mass(1630.0, 4.0, 320.0, inert_fraction=0.08)
    heavy = payload_for_wet_mass(1630.0, 4.0, 320.0, inert_fraction=0.18)
    assert light.payload > heavy.payload


def test_the_gps_scenarios_deliver_far_less_than_their_wet_mass():
    """Regression on the numbers the findings doc now quotes."""
    # gps_impulsive: a nominally 500 kg spacecraft.
    assert payload_for_wet_mass(500.0, 5.1394, 320.0).payload == pytest.approx(
        49.0, abs=1.0
    )
    # impulsive_pareto's Cape case (findings 6.6), the 60 day worst satellite.
    assert payload_for_wet_mass(1630.0, 4.035, 320.0).payload == pytest.approx(
        309.0, abs=2.0
    )
    # The 1 day deadline cannot be flown at all.
    assert not payload_for_wet_mass(1630.0, 7.188, 320.0).feasible


def test_a_real_gps_iif_payload_needs_a_far_larger_vehicle():
    stage = stage_for_payload(1630.0, 4.004, 320.0)
    assert stage.wet / 1000.0 == pytest.approx(8.5, abs=0.3)  # tonnes


def test_edelbaum_plan_charges_propellant_for_drag():
    """Without drag the plan's propellant is the rocket equation on its
    delta-v; with drag it is more, because the thruster also cancels drag
    for the whole of the longer burn."""
    from constants import LEO_RHO_0, LEO_SCALE_HEIGHT, R_EARTH
    from lowthrust.planner import algorithm_1

    def propellant(rho_0):
        dv, _, _, plan = algorithm_1(
            0.0, R_EARTH + 200.0, R_EARTH + 400.0, 0.9, 0.9, 0.0, 500.0,
            3000.0, 1.0, rho_0, LEO_SCALE_HEIGHT, 2.2, 5e-6, 200,
            lambda *args: 1.0, return_details=True,
        )
        return dv, 500.0 - plan["m"][-1]

    dv, vacuum = propellant(0.0)
    assert vacuum == pytest.approx(500.0 * -np.expm1(-dv * 1000.0 / (3000.0 * G0)), rel=1e-9)
    dv_drag, with_drag = propellant(LEO_RHO_0)
    assert dv_drag == pytest.approx(dv)  # drag is charged in mass, not delta-v
    assert with_drag > vacuum * 1.005
