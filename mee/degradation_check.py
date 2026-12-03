"""Sanity checks of mee/degradation against published numbers: python -m mee.degradation_check"""

import numpy as np
from constants import R_EARTH, DAY_TO_SEC, MU_EARTH
from mee import degradation as dg, mee, geo, constellation as C
mil = 25.4e-4 * 2.2
def circ_orbit_year(alt, inc_deg, days=365.25, n_t=73, n_orb=48):
    a = R_EARTH + alt
    x = np.array(mee.coe_to_mee(a, 0.0, np.deg2rad(inc_deg), 0.0, 0.0, 0.0)[:5])
    tk = np.linspace(0, days * DAY_TO_SEC, n_t, endpoint=False)
    n = np.sqrt(MU_EARTH / a ** 3)
    Yk = np.zeros((n_t, 8)); Yk[:, :5] = x; Yk[:, 5] = n * tk * 0.987   # incommensurate phases
    xyz = dg.positions(Yk, tk, n_orb).reshape(-1, 3)
    fp = dg.aep8(3, dg.P_GRID, xyz).mean(0) * days * DAY_TO_SEC
    fe = dg.aep8(2, dg.E_GRID, xyz).mean(0) * days * DAY_TO_SEC
    return fp, fe
# 1) SPENVIS/SAVANT example: 5093 km, 57 deg circular, 1 yr, 12 mil glass (both sides 12 mil here)
fp, fe = circ_orbit_year(5093.0, 57.0)
Wp12 = dg._response(dg.P_GRID, dg.range_p, dg.energy_p, dg.niel_p, (12 * mil, 12 * mil))
We12 = dg._response(dg.E_GRID, dg.range_e, dg.energy_e,
                    lambda E: dg.niel_e(E) * (dg.niel_e(E) / dg._NE1) ** (dg.N_EXP - 1), (12 * mil, 12 * mil))
print(f"5093 km/57 deg, 1 yr, 12 mil: Dd protons {fp @ Wp12:.2e} MeV/g (SAVANT 3.3e10, MULASSIS 3.8e10); "
      f"electrons (n=1.8, no Rep) {fe @ We12:.2e} (SAVANT 6.0e8, MULASSIS 5.4e8)")
# 2) GEO 1 yr and 15 yr with the production 6 mil / 30 mil shielding
fp, fe = circ_orbit_year(35786.0, 0.0)
D1 = fp @ dg.W_P + fe @ dg.W_E
print(f"GEO 1 yr: Dd {D1:.2e} MeV/g (protons {fp @ dg.W_P:.1e}, electrons*Rep {fe @ dg.W_E:.1e}); "
      f"P/P0 1 yr {dg.remaining_power(D1):.3f}, 15 yr {dg.remaining_power(15 * D1):.3f}")
fp, fe = circ_orbit_year(20182.0, 55.0)
D1 = fp @ dg.W_P + fe @ dg.W_E
print(f"GPS 1 yr: Dd {D1:.2e}; P/P0 1 yr {dg.remaining_power(D1):.3f}, 12 yr {dg.remaining_power(12 * D1):.3f}")
