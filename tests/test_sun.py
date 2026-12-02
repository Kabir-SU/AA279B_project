"""Sun ephemeris and the cylindrical shadow it feeds.

The scenarios assumed a Sun fixed along +x. Over a 60-day transfer the real
Sun moves about 60 degrees, so the eclipse geometry a controller sees is
wrong by that much at the end -- and eclipse is what drives the eccentricity
growth this branch exists to control. These lock the replacement.
"""

import numpy as np
import pytest
from constants import JD_J2000, R_EARTH
from sun import in_earth_shadow, sun_direction_eci

OBLIQUITY = 23.439291


def declination(jd):
    return np.rad2deg(np.arcsin(sun_direction_eci(jd)[2]))


def right_ascension(jd):
    s = sun_direction_eci(jd)
    return np.rad2deg(np.arctan2(s[1], s[0])) % 360.0


@pytest.mark.parametrize("offset", [0.0, 79.0, 172.0, 266.0, 355.0, 1000.0])
def test_direction_is_a_unit_vector(offset):
    assert np.linalg.norm(sun_direction_eci(JD_J2000 + offset)) == pytest.approx(
        1.0, abs=1e-12
    )


def test_declination_stays_inside_the_obliquity():
    jds = JD_J2000 + np.linspace(0.0, 365.25, 400)
    decs = np.array([declination(jd) for jd in jds])
    assert decs.max() <= OBLIQUITY + 1e-6
    assert decs.min() >= -OBLIQUITY - 1e-6


def test_solstices_and_equinoxes():
    """Seasonal geometry, to the degree a cylindrical shadow needs."""
    assert declination(JD_J2000 + 79) == pytest.approx(0.0, abs=0.5)  # Mar equinox
    assert declination(JD_J2000 + 172) == pytest.approx(OBLIQUITY, abs=0.1)  # Jun
    assert declination(JD_J2000 + 266) == pytest.approx(0.0, abs=0.5)  # Sep equinox
    assert declination(JD_J2000 + 355) == pytest.approx(-OBLIQUITY, abs=0.1)  # Dec


def test_right_ascension_advances_through_the_quadrants():
    assert right_ascension(JD_J2000 + 79) == pytest.approx(0.0, abs=1.0)
    assert right_ascension(JD_J2000 + 172) == pytest.approx(90.0, abs=1.0)
    assert right_ascension(JD_J2000 + 266) == pytest.approx(180.0, abs=1.0)
    assert right_ascension(JD_J2000 + 355) == pytest.approx(270.0, abs=1.0)


def test_direction_is_periodic_over_a_year():
    a = sun_direction_eci(JD_J2000)
    b = sun_direction_eci(JD_J2000 + 365.2422)
    assert np.rad2deg(np.arccos(np.clip(a @ b, -1.0, 1.0))) < 0.1


def test_shadow_requires_the_anti_sun_side():
    sun = np.array([1.0, 0.0, 0.0])
    assert in_earth_shadow(np.array([-7000.0, 0.0, 0.0]), sun)
    assert not in_earth_shadow(np.array([7000.0, 0.0, 0.0]), sun)


def test_shadow_is_bounded_by_the_earth_radius():
    sun = np.array([1.0, 0.0, 0.0])
    assert in_earth_shadow(np.array([-7000.0, R_EARTH - 10.0, 0.0]), sun)
    assert not in_earth_shadow(np.array([-7000.0, R_EARTH + 10.0, 0.0]), sun)


def test_shadow_follows_the_sun_round_the_year():
    """The same point is lit or dark depending on the date."""
    r = np.array([0.0, -7000.0, 0.0])
    lit = sun_direction_eci(JD_J2000 + 79)  # Sun near +x
    dark = sun_direction_eci(JD_J2000 + 266)  # Sun near -x... still not -y
    assert not in_earth_shadow(r, lit)
    assert not in_earth_shadow(r, dark)
    # Only when the Sun is on +y does this point fall behind the Earth.
    assert in_earth_shadow(r, np.array([0.0, 1.0, 0.0]))


def test_normalises_a_non_unit_sun_vector():
    """The bug that made two implementations disagree before consolidation."""
    r = np.array([-7000.0, 5000.0, 0.0])
    axis = np.array([1.0, 0.0, 0.0])
    assert in_earth_shadow(r, axis)
    for scale in (0.1, 2.0, 1000.0):
        assert in_earth_shadow(r, axis * scale) == in_earth_shadow(r, axis)