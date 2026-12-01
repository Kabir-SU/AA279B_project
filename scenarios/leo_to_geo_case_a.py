"""Kluever ch. 5 Case A reproduction: minimum-time LEO → GEO low-thrust
transfer with cylindrical Earth-shadow eclipse model.

Paper Table 5.1 (control-parameterization): t_f = 199.0 d, Δv = 5.675 km/s,
m_f/m_0 = 0.8392.

    python -m scenarios.leo_to_geo_case_a
"""

import numpy as np

from constants import DAY_TO_SEC, JD_J2000, R_EARTH
from scenarios._lowthrust_plots import run_and_plot


NAME = "leo_to_geo_case_a"

# Paper Case A inputs (p. 125)
INITIAL = (R_EARTH + 549.0, 1e-4, np.deg2rad(28.5), 0.0, 0.0)
TARGET  = (42164.0,         1e-4, 1e-4,             0.0, 0.0)
MASS_0 = 1200.0
THRUST_PARAMS = (20e3, 0.65, 3300.0)      # 20 kW Hall, η=0.65, I_sp=3300 s

ECLIPSE = True
DEPARTURE_DATE_JD = JD_J2000              # paper uses 2000-01-01


def run(show=True):
    return run_and_plot(
        NAME, INITIAL, TARGET, MASS_0, THRUST_PARAMS,
        n_nodes=5,
        t_f_bounds=(30 * DAY_TO_SEC, 180 * DAY_TO_SEC),
        t_f_guess=120 * DAY_TO_SEC,
        eclipse=ECLIPSE,
        departure_date=DEPARTURE_DATE_JD,
        title_root="LEO → GEO (paper Case A, with eclipse)",
        maxiter=800,
        show=show,
    )


if __name__ == "__main__":
    run()
