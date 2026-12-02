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
# 10 kW, not the 20 kW this file originally carried under the same "paper
# inputs" comment. At 20 kW the NLP does not converge at all and the final
# orbit is nonsense (a = 6627 km, i.e. re-entry); at 10 kW it reproduces the
# paper. The mass ratio is the giveaway: m_f/m_0 follows Δv, which the orbit
# change fixes, so 20 kW gave ~0.83 while halving t_f.
THRUST_PARAMS = (10e3, 0.65, 3300.0)      # 10 kW Hall, η=0.65, I_sp=3300 s

ECLIPSE = True
DEPARTURE_DATE_JD = JD_J2000              # paper uses 2000-01-01


def run(show=True):
    return run_and_plot(
        NAME, INITIAL, TARGET, MASS_0, THRUST_PARAMS,
        n_nodes=5,
        # The upper bound must exceed the answer. This file originally
        # capped it at 180 d for a transfer the paper puts at 199 d, so the
        # bound excluded the solution: SLSQP pinned t_f at exactly 180.0,
        # hit the iteration limit, and left e slightly negative, which
        # astro.solve_kepler rejects outright.
        t_f_bounds=(30 * DAY_TO_SEC, 300 * DAY_TO_SEC),
        t_f_guess=150 * DAY_TO_SEC,
        eclipse=ECLIPSE,
        departure_date=DEPARTURE_DATE_JD,
        title_root="LEO → GEO (paper Case A, with eclipse)",
        maxiter=800,
        show=show,
    )


if __name__ == "__main__":
    run()
