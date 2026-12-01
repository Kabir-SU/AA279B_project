"""LEO → LEO constellation deployment: minimum-time low-thrust transfer.

Runs the orbital-averaging NLP optimizer with the cylindrical Earth-shadow
eclipse model, then validates the resulting steering law in the full ECI sim
(J2 + thrust_fn, shadow-gated). Saves plots under scenarios/plots/leo_to_geo/.

    python -m scenarios.leo_to_geo
"""

import numpy as np

from constants import DAY_TO_SEC, JD_J2000, R_EARTH
from scenarios._lowthrust_plots import run_and_plot


NAME = "leo_to_geo"

# LEO → LEO constellation-deployment scenario. 350 km × 15° → 750 km × 0°.
INITIAL  = (R_EARTH + 500.0, 1e-4, 1e-4,             0.0, 0.0)
TARGET = (R_EARTH + 1000.0, 1e-4, np.deg2rad(15.0), 0.0, 0.0)

MASS_0 = 1200.0
THRUST_PARAMS = (20e3, 0.65, 3300.0)      # 20 kW, η=0.65, I_sp=3300 s

ECLIPSE = True
DEPARTURE_DATE_JD = JD_J2000              # 2000-01-01 12:00 TT


def run(show=True):
    return run_and_plot(
        NAME, INITIAL, TARGET, MASS_0, THRUST_PARAMS,
        n_nodes=5,
        t_f_bounds=(10 * DAY_TO_SEC, 230 * DAY_TO_SEC),
        t_f_guess=100 * DAY_TO_SEC,
        eclipse=ECLIPSE,
        departure_date=DEPARTURE_DATE_JD,
        title_root="LEO → LEO deployment transfer",
        maxiter=400,                  # inclination-raising near-equatorial
        show=show,                    # cases need more SQP room
    )


if __name__ == "__main__":
    run()
