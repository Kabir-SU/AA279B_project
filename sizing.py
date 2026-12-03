"""Vehicle sizing at a fixed delivered payload, for both propulsion branches.

Chemical and electric stages live together because the branch comparison
needs both on identical terms: the same payload, delivered through each
branch's own delta-v, with the inert mass that branch's hardware really
carries. Keeping them in one place is what keeps that accounting honest.

Masses are kg, delta-v km/s, specific impulse s, thrust N, power W.
"""

from dataclasses import dataclass

import numpy as np
from constants import G0

# Inert mass of a chemical stage as a fraction of the propellant it carries:
# tanks, structure, engine, pressurant and residuals. Representative of a
# storable bipropellant apogee stage, where 0.10-0.15 is the usual band. This
# is an engineering assumption, not a result from `papers/`, and it is the
# single number the payload accounting is most sensitive to.
INERT_FRACTION = 0.12


@dataclass
class ChemicalStage:
    """Mass breakdown of one chemical stage delivering a payload through a burn.

    The distinction this exists to enforce: the mass left over after a
    transfer is *not* the delivered spacecraft. Propellant needs tanks, an
    engine and structure, and all of that arrives at the target orbit as
    inert mass. Reporting burnout mass as if it were payload overstates what
    a deployment actually delivers, by more the harder the transfer is --
    which is exactly the regime a deployment trade explores.

    payload : what reaches the target orbit and is not stage hardware [kg].
    propellant : expended [kg].
    inert : stage hardware, `INERT_FRACTION` of propellant [kg].
    """

    payload: float
    propellant: float
    inert: float
    delta_v: float
    isp: float

    @property
    def wet(self) -> float:
        """Mass at ignition [kg]."""
        return self.payload + self.propellant + self.inert

    @property
    def burnout(self) -> float:
        """Mass after the burn [kg]: payload plus the stage that delivered it."""
        return self.payload + self.inert

    @property
    def mass_ratio(self) -> float:
        return self.wet / self.burnout

    @property
    def feasible(self) -> bool:
        return self.payload > 0.0

    def summary(self) -> str:
        return (
            f"{self.wet:.0f} kg wet = {self.payload:.0f} kg payload + "
            f"{self.propellant:.0f} kg propellant + {self.inert:.0f} kg inert "
            f"(ratio {self.mass_ratio:.2f})"
        )


def max_stage_delta_v(isp: float, inert_fraction: float = INERT_FRACTION) -> float:
    """Delta-v at which a stage of this quality delivers zero payload [km/s].

    The whole vehicle is then propellant and the tankage to hold it. Beyond
    this a single stage cannot fly the transfer at any size, so it is the
    ceiling a staging decision has to be measured against.
    """
    if not inert_fraction > 0.0:
        raise ValueError("inert_fraction must be positive.")
    return float(isp * G0 * np.log1p(1.0 / inert_fraction) / 1000.0)


def stage_for_payload(
    payload: float,
    dv: float,
    isp: float,
    inert_fraction: float = INERT_FRACTION,
) -> ChemicalStage:
    """Size the stage that delivers `payload` [kg] through `dv` [km/s]."""
    ratio = float(np.exp(dv * 1000.0 / (isp * G0)))
    share = (1.0 + inert_fraction) / ratio - inert_fraction
    if share <= 0.0:
        raise ValueError(
            f"A single stage at Isp {isp:.0f} s with inert fraction "
            f"{inert_fraction:.2f} cannot fly {dv * 1000:.0f} m/s at any size; "
            f"the ceiling is {max_stage_delta_v(isp, inert_fraction) * 1000:.0f} m/s. "
            "Stage the transfer or raise the specific impulse."
        )
    wet = payload / share
    propellant = wet * (1.0 - 1.0 / ratio)
    return ChemicalStage(payload, propellant, inert_fraction * propellant, dv, isp)


def payload_for_wet_mass(
    wet: float,
    dv: float,
    isp: float,
    inert_fraction: float = INERT_FRACTION,
) -> ChemicalStage:
    """Payload [kg] a vehicle of mass `wet` delivers through `dv` [km/s].

    The payload comes back negative when the transfer cannot be flown at this
    vehicle size, which is informative in a sweep; check `ChemicalStage.feasible`.
    """
    ratio = float(np.exp(dv * 1000.0 / (isp * G0)))
    propellant = wet * (1.0 - 1.0 / ratio)
    inert = inert_fraction * propellant
    return ChemicalStage(wet - propellant - inert, propellant, inert, dv, isp)


# Electric-propulsion inert mass. Unlike a chemical stage, whose hardware
# scales with the propellant it holds, an electric stage is dominated by the
# power chain -- solar array, PMAD, PPU and thruster -- which scales with
# *power*, and therefore with thrust and Isp, not with tank size. A high Isp
# does not buy free payload: it raises the power needed per newton.
#
# 20 kg/kW is a whole-chain figure for solar electric propulsion; the usual
# band is 10-30 and the choice matters, so every number below scales with
# it directly. It has no source in `papers/` and needs the same citation
# INERT_FRACTION does.
ELECTRIC_SPECIFIC_MASS = 20.0     # kg per kW of input power
XENON_TANK_FRACTION = 0.12        # tankage as a fraction of propellant


@dataclass
class ElectricStage:
    """Mass breakdown of an electric stage delivering a payload through a burn.

    Mirrors `ChemicalStage`, and exists for the same reason: burnout mass is not
    payload. The difference is where the inert mass comes from. A chemical
    stage's hardware is a fraction of its propellant; an electric stage's is
    mostly the power chain, which scales with thrust and Isp.

    That makes the penalty depend on how the vehicle is specified. At a
    *fixed thrust* -- this class -- the power mass is a flat overhead, so it
    hurts small vehicles most: the 500 kg / 1 N GPS vehicle in
    `gps_deployment` carries 453 kg of power system and delivers negative
    payload. Size the thrust from a *deadline* instead, as
    `scenarios.branch_comparison` does, and thrust scales with vehicle mass,
    so the overhead scales too and the penalty becomes size-independent.
    """

    payload: float
    propellant: float
    power_mass: float
    tank_mass: float
    delta_v: float
    isp: float
    power_w: float

    @property
    def inert(self) -> float:
        return self.power_mass + self.tank_mass

    @property
    def wet(self) -> float:
        return self.payload + self.propellant + self.inert

    @property
    def feasible(self) -> bool:
        return self.payload > 0.0


def jet_power(thrust: float, isp: float, efficiency: float = 0.65) -> float:
    """Input power [W] for `thrust` [N] at `isp` [s]: P = F*g0*Isp/(2*eta)."""
    return float(thrust * G0 * isp / (2.0 * efficiency))


def electric_payload_for_wet_mass(
    wet: float,
    dv: float,
    isp: float,
    thrust: float,
    efficiency: float = 0.65,
    specific_mass: float = ELECTRIC_SPECIFIC_MASS,
    tank_fraction: float = XENON_TANK_FRACTION,
) -> ElectricStage:
    """Payload [kg] an electric vehicle of mass `wet` delivers through `dv`.

    Negative payload means the power system and propellant exceed the
    vehicle, which is informative in a sweep; check `feasible`.
    """
    power_w = jet_power(thrust, isp, efficiency)
    propellant = wet * (1.0 - float(np.exp(-dv * 1000.0 / (isp * G0))))
    power_mass = specific_mass * power_w / 1000.0
    tank_mass = tank_fraction * propellant
    return ElectricStage(
        wet - propellant - power_mass - tank_mass,
        propellant, power_mass, tank_mass, dv, isp, power_w,
    )


def electric_stage_for_payload(
    payload: float,
    dv: float,
    isp: float,
    thrust: float,
    efficiency: float = 0.65,
    specific_mass: float = ELECTRIC_SPECIFIC_MASS,
    tank_fraction: float = XENON_TANK_FRACTION,
) -> ElectricStage:
    """Size the electric vehicle delivering `payload` [kg] through `dv`.

    Closed form: with r = exp(-dv/(g0*Isp)) the propellant and tankage are
    both proportional to wet mass while the power chain is not, so

        wet = (payload + power_mass) / (r - tank_fraction*(1 - r)).

    The denominator vanishes at the same delta-v ceiling a chemical stage
    has; past it no vehicle size closes, whatever the power system weighs.
    """
    power_w = jet_power(thrust, isp, efficiency)
    power_mass = specific_mass * power_w / 1000.0
    r = float(np.exp(-dv * 1000.0 / (isp * G0)))
    denom = r - tank_fraction * (1.0 - r)
    if denom <= 0.0:
        return ElectricStage(payload, float("inf"), power_mass, float("inf"),
                             dv, isp, power_w)
    wet = (payload + power_mass) / denom
    propellant = wet * (1.0 - r)
    return ElectricStage(payload, propellant, power_mass,
                         tank_fraction * propellant, dv, isp, power_w)
