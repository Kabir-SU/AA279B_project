"""Shared low-thrust transfer from a launch site to a dawn-dusk SSO.

`cape_canaveral_sso` and `vandenberg_sso` were 89% identical and had already
drifted apart once: Vandenberg had silently lost the launch-node iteration,
the 120 km decay guard and the sampling constant that Cape carried. Both are
now thin wrappers over this module, so a correction lands in one place.

Only four things genuinely differ between sites: where you launch from, the
inclination the launch achieves, the heading that achieves it, and the output
sampling. Everything else -- the dawn-dusk targeting, the launch-time
iteration, the propagation and the reporting -- is common.
"""

from dataclasses import dataclass

import numpy as np
from astro import cart_to_coe, coe_to_cart, j2_reference, wrap_to_pi
from constants import (
    DAY_TO_SEC,
    G0,
    J2,
    JD_J2000,
    LEO_RHO_0,
    LEO_SCALE_HEIGHT,
    MU_EARTH,
    R_EARTH,
)
from control import edelbaum_open_loop
from planner import algorithm_1, make_w_ecl
from plots import finish_plots, plot_target_constellation, summary
from sim import Satellite, Simulator, Thruster
from sun import sun_direction_eci

SUN_RATE = 2 * np.pi / (365.2422 * DAY_TO_SEC)  # mean, for the SSO definition
# Mission epoch. The March equinox keeps t = 0 at the equinox the old
# idealised model implied, so the dawn-dusk geometry is unchanged.
EPOCH_JD = JD_J2000 + 79.0

INJECTION_ALT = 300.0
TARGET_A = R_EARTH + 600
TARGET_I = np.arccos(
    -SUN_RATE / (1.5 * J2 * np.sqrt(MU_EARTH / TARGET_A**3) * (R_EARTH / TARGET_A) ** 2)
)
MASS_0, DRY_MASS, THRUST_N, ISP = 500.0, 250.0, 1.0, 3000.0
AREA_M2, CD = 5.0, 2.2
DECAY_ALT = 120.0  # stop here; the open-loop law grows e until perigee hits it


@dataclass(frozen=True)
class LaunchSite:
    """A site and the orbit its launch azimuth produces.

    heading is measured clockwise from north. It is given rather than derived
    because the derivation is ambiguous: a polar orbit is reachable due north
    or due south, and the two put the line of nodes 180 degrees apart.

    nsteps differs between the existing scenarios for no reason anyone
    recorded. It is kept per-site so this refactor changes no output;
    unifying it is a separate decision.
    """

    name: str
    label: str
    latitude: float
    longitude: float
    inclination: float
    heading: float
    nsteps: int


CAPE_CANAVERAL = LaunchSite(
    name="cape_canaveral_sso",
    label="Cape Canaveral",
    latitude=np.deg2rad(28.392),
    longitude=np.deg2rad(-80.607),
    inclination=np.deg2rad(51.6),  # ISS orbital inclination
    # Northeast circular velocity into an ISS-inclination orbit.
    heading=np.arcsin(np.cos(np.deg2rad(51.6)) / np.cos(np.deg2rad(28.392))),
    nsteps=5000,
)

VANDENBERG = LaunchSite(
    name="vandenberg_sso",
    label="Vandenberg",
    latitude=np.deg2rad(34.742),
    longitude=np.deg2rad(-120.572),
    inclination=np.pi / 2,
    heading=np.pi,  # due south gives a 90-degree polar insertion orbit
    nsteps=2000,
)


def sun_vector(t):
    """Sun direction at mission time t, from the low-precision ephemeris.

    SUN_RATE above is the *mean* rate, which is what defines a
    sun-synchronous inclination and what the dawn-dusk target node tracks.
    Only the ephemeris lives here.
    """
    return sun_direction_eci(EPOCH_JD + t / DAY_TO_SEC)


def build(site, eclipses=True):
    """Spacecraft, plan and launch geometry for one site."""
    up = np.array(
        [
            np.cos(site.latitude) * np.cos(site.longitude),
            np.cos(site.latitude) * np.sin(site.longitude),
            np.sin(site.latitude),
        ]
    )
    east = np.array([-np.sin(site.longitude), np.cos(site.longitude), 0])
    north = np.cross(up, east)
    radius = R_EARTH + INJECTION_ALT
    r = radius * up
    v = np.sqrt(MU_EARTH / radius) * (
        np.cos(site.heading) * north + np.sin(site.heading) * east
    )
    node = cart_to_coe(r, v, MU_EARTH)[3]

    sunlight = make_w_ecl(sun_vector) if eclipses else lambda *args: 1.0
    initial_node = np.pi / 2
    # Choose the launch time so the plane is dawn-dusk when the transfer
    # ends, not when it starts: the orbit's own nodal drift runs from near
    # zero at injection to the sun-synchronous rate at the target.
    for _ in range(6):
        dv, duration, dn, profile = algorithm_1(
            0, radius, TARGET_A, site.inclination, TARGET_I, initial_node,
            MASS_0, ISP, THRUST_N, LEO_RHO_0, LEO_SCALE_HEIGHT, CD,
            AREA_M2 * 1e-6, 300, sunlight, return_details=True,
        )
        corrected = np.pi / 2 + SUN_RATE * duration - dn
        if abs(wrap_to_pi(corrected - initial_node)) < 1e-8:
            break
        initial_node = corrected

    # Rotate the site into the chosen inertial orientation at insertion.
    angle = profile["Omega"][0] - node
    rotation = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0],
            [np.sin(angle), np.cos(angle), 0],
            [0, 0, 1],
        ]
    )
    r, v = rotation @ r, rotation @ v

    sat = Satellite(
        r, v, mass=MASS_0, area=AREA_M2, cd=CD,
        name=f"{site.label} to SSO",
        thruster=Thruster(THRUST_N, ISP), dry_mass=DRY_MASS,
        thrust_command=edelbaum_open_loop(
            profile, eclipses=eclipses, sun_direction=sun_vector,
            duration=duration,
        ),
    )
    return sat, profile, dv, duration


def run(site, show=True, eclipses=True):
    """Fly one site's transfer and write its figures."""
    sat, _profile, dv, duration = build(site, eclipses)
    fuel = MASS_0 * (-np.expm1(-dv * 1000 / (ISP * G0)))
    print(
        f"Initial orbit: {INJECTION_ALT:.0f} km above {site.label}, "
        f"i={np.rad2deg(site.inclination):.3f} deg"
    )
    print(f"Target: 600 km dawn-dusk SSO, i={np.rad2deg(TARGET_I):.3f} deg")
    print(
        f"Inertial velocity heading: {np.rad2deg(site.heading):.2f} deg "
        "clockwise from north"
    )
    print(
        f"Planner: {duration / DAY_TO_SEC:.3f} days, {dv * 1000:.2f} m/s, "
        f"{fuel:.3f} kg propellant"
    )

    sim = Simulator([sat], perturbations=("J2", "drag"), rtol=1e-9, atol=1e-11)
    times, states = sim.propagate(
        (0, duration), t_eval=np.linspace(0, duration, site.nsteps),
        max_step=120, min_altitude=DECAY_ALT,
    )
    if times[-1] < duration:
        print(
            f"Stopped at {DECAY_ALT:.0f} km altitude after "
            f"{times[-1] / DAY_TO_SEC:.3f} days; SSO not reached."
        )

    final = cart_to_coe(states[0, :3, -1], states[0, 3:6, -1], MU_EARTH)
    target_node = np.pi / 2 + SUN_RATE * times[-1]
    target = (TARGET_A, 0, TARGET_I, target_node, 0, 0)
    # No along-track slot requirement: mark the nearest phase on the circle.
    p, _ = coe_to_cart(target, MU_EARTH)
    q, _ = coe_to_cart((*target[:5], np.pi / 2), MU_EARTH)
    phase = np.arctan2(states[0, :3, -1] @ q, states[0, :3, -1] @ p)
    target_position, _ = coe_to_cart((*target[:5], phase), MU_EARTH)

    name = site.name + ("" if eclipses else "_no_eclipse")
    summary(
        times, states, [sat], name=name, show=False, plot_endpoints=True,
        target_elements=np.array(
            [j2_reference((TARGET_A, 0, TARGET_I, np.pi / 2, 0, 0), times)]
        ),
    )
    plot_target_constellation(
        states[:, :3, -1], [target_position], [target], name=name,
        title="600 km dawn-dusk SSO target and final osculating orbit",
        final_velocities=states[:, 3:6, -1],
    )
    print(
        f"Propagated: a-R_E={final[0] - R_EARTH:.2f} km, e={final[1]:.5f}, "
        f"i={np.rad2deg(final[2]):.3f} deg"
    )
    print(
        f"RAAN error={np.rad2deg(wrap_to_pi(final[3] - target_node)):.3f} deg, "
        f"fuel={MASS_0 - states[0, 6, -1]:.3f} kg"
    )
    finish_plots(show)
    return times, states
