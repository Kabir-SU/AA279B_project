"""Zonal-mean displacement-damage-dose rate table for the optimizer.

    python -m mee.ddd_table          # (re)build mee/ddd_table.npz (needs SpacePy)

Inside the orbit-averaged dynamics the DDD rate must be a smooth function of
position along the orbit. It is tabulated here once from the post-hoc model
(mee/degradation.py: AE8MAX + AP8MIN, 6 mil cover + 30 mil substrate, NRL D_d
with the 3J constants and the electron calibration) as a function of altitude
and geographic latitude, averaged over longitude (Earth rotation averages
longitude over many orbits, and that captures the South Atlantic Anomaly in
a zonal mean). Rates are interpolated bilinearly in (log10 alt, lat) on
log10(rate); the table file means the optimizer does not need SpacePy.
"""

from pathlib import Path
import numpy as np

PATH = Path(__file__).parent / "ddd_table.npz"
ALT = np.logspace(np.log10(200.0), np.log10(70000.0), 72)          # km
LAT = np.arange(-70.0, 70.01, 5.0)                                  # deg
FLOOR = -30.0                                                       # log10 floor [MeV/g/s]


def build(n_lon=36):
    from mee import degradation as dg
    from constants import R_EARTH
    lon = np.deg2rad(np.arange(n_lon) * 360.0 / n_lon)
    A, La, Lo = np.meshgrid(ALT, np.deg2rad(LAT), lon, indexing="ij")
    r = (R_EARTH + A) / R_EARTH
    xyz = np.stack([r * np.cos(La) * np.cos(Lo), r * np.cos(La) * np.sin(Lo), r * np.sin(La)], -1).reshape(-1, 3)
    rate = dg.aep8(3, dg.P_GRID, xyz) @ dg.W_P + dg.aep8(2, dg.E_GRID, xyz) @ dg.W_E   # MeV/g/s
    rate = rate.reshape(A.shape).mean(-1)
    np.savez(PATH, alt=ALT, lat=LAT, log_rate=np.log10(np.maximum(rate, 10 ** FLOOR)))
    return rate


_T = None


def table():
    global _T
    if _T is None:
        d = np.load(PATH)
        _T = (np.log10(d["alt"]), d["lat"], d["log_rate"])
    return _T


def rate(alt_km, lat_deg, xp=np):
    """DDD rate [MeV/g/s] at altitude [km] and geographic latitude [deg].
    xp = numpy or jax.numpy (same code path, bilinear in log10 rate)."""
    la, lt, lr = table()
    x = (xp.log10(xp.clip(alt_km, 10 ** la[0], 10 ** la[-1])) - la[0]) / (la[1] - la[0])
    y = (xp.clip(lat_deg, lt[0], lt[-1]) - lt[0]) / (lt[1] - lt[0])
    i = xp.clip(xp.floor(x).astype(int), 0, la.size - 2)
    j = xp.clip(xp.floor(y).astype(int), 0, lt.size - 2)
    fx, fy = x - i, y - j
    lr = xp.asarray(lr)
    v = ((1 - fx) * (1 - fy) * lr[i, j] + fx * (1 - fy) * lr[i + 1, j]
         + (1 - fx) * fy * lr[i, j + 1] + fx * fy * lr[i + 1, j + 1])
    return 10.0 ** v


if __name__ == "__main__":
    r = build()
    print(f"wrote {PATH}: {r.shape}, max {r.max():.2e} MeV/g/s at alt "
          f"{ALT[np.unravel_index(r.argmax(), r.shape)[0]]:.0f} km, lat "
          f"{LAT[np.unravel_index(r.argmax(), r.shape)[1]]:.0f} deg")
