"""Thrust execution noise on Vandenberg -> SSO: open-loop against Ruggiero feedback.

Run: python -m scenarios.thrust_noise [--seeds N] [--workers W] [--no-show]

Each run flies the `_sso.VANDENBERG` transfer with the applied thrust
corrupted by `lowthrust.control.with_thrust_noise` (throttle and pointing
error). Both laws fly the same seeds, so a seed is the same thruster
misbehaving under either law. Vandenberg is used because both laws arrive
without noise (see the site's comment in `_sso.py`), so any difference here
comes from the noise.

Arrival elements are means over two revolutions of coast after the horizon,
not a single osculating sample: J2 short-period motion at 600 km is ~10 km
in a, which is larger than the errors being measured.
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from astro import cart_to_coe, wrap_to_pi
from constants import DAY_TO_SEC, MU_EARTH
from lowthrust.control import with_thrust_noise
from scenarios._sso import (
    DECAY_ALT,
    MASS_0,
    SUN_RATE,
    TARGET_A,
    TARGET_I,
    VANDENBERG,
    build,
)
from sim import Simulator

PLOTS = Path(__file__).parent / "plots" / "thrust_noise"
LAWS = ("open-loop", "ruggiero")
# (name, throttle 1-sigma, pointing 1-sigma per axis [deg])
LEVELS = (("none", 0.0, 0.0), ("nominal", 0.02, 1.0), ("stressed", 0.05, 3.0))
PERIOD = 2.0 * np.pi * np.sqrt(TARGET_A**3 / MU_EARTH)
METRICS = ("alt_err_km", "e", "inc_err_deg", "raan_err_deg", "fuel_kg")
SAMPLES_PER_REV = 24


def fly(law, level, seed):
    """One transfer; returns (arrival metrics, NaN if it decayed; rev-mean history)."""
    _, magnitude_sigma, pointing_deg = next(lv for lv in LEVELS if lv[0] == level)
    sat, _profile, _dv, duration = build(VANDENBERG, eclipses=True, control=law)
    if level != "none":
        sat.thrust_command = with_thrust_noise(
            sat.thrust_command, seed, magnitude_sigma=magnitude_sigma,
            pointing_sigma=np.deg2rad(pointing_deg),
        )
    # Same horizons as `_sso.run`, plus two revolutions to average over.
    horizon = 1.7 * duration if law == "ruggiero" else duration
    end = horizon + 2.0 * PERIOD
    t_eval = np.arange(0.0, end + 1.0, PERIOD / SAMPLES_PER_REV)
    sim = Simulator([sat], perturbations=("J2", "drag"), rtol=1e-9, atol=1e-11)
    times, states = sim.propagate(
        (0, t_eval[-1]), t_eval=t_eval, max_step=120, min_altitude=DECAY_ALT,
    )
    history = rev_means(times, states[0])
    if times[-1] < t_eval[-1]:
        return {key: np.nan for key in METRICS}, history

    # The last two revolutions are the coast after the horizon.
    final = {key: np.mean(values[-2:]) for key, values in history.items()}
    return {
        "alt_err_km": final["alt_err_km"],
        "e": np.linalg.norm(np.mean(history["e_vec"][-2:], axis=0)),
        "inc_err_deg": final["inc_err_deg"],
        "raan_err_deg": final["raan_err_deg"],
        "fuel_kg": MASS_0 - states[0, 6, -1],
    }, history


def rev_means(times, state):
    """Element errors averaged over each revolution of a uniformly sampled run.

    Per-revolution means rather than osculating samples: J2 short-period
    motion at 600 km is ~10 km in a and ~1e-3 in e, which would bury the
    signal. The eccentricity vector is averaged rather than |e|, since the
    short-period part of the vector cancels over a revolution and its
    magnitude does not.
    """
    n = times.size // SAMPLES_PER_REV * SAMPLES_PER_REV
    t, r, v = times[:n], state[:3, :n], state[3:6, :n]
    elements = np.array([cart_to_coe(r[:, k], v[:, k], MU_EARTH) for k in range(n)])
    rn, v2, rv = np.linalg.norm(r, axis=0), np.sum(v * v, axis=0), np.sum(r * v, axis=0)
    e_vec = (((v2 - MU_EARTH / rn) * r - rv * v) / MU_EARTH).T
    target_node = np.pi / 2 + SUN_RATE * t

    def per_rev(x):
        return x.reshape(n // SAMPLES_PER_REV, SAMPLES_PER_REV, *x.shape[1:]).mean(axis=1)

    e_mean = per_rev(e_vec)
    return {
        "t_day": per_rev(t) / DAY_TO_SEC,
        "alt_err_km": per_rev(elements[:, 0]) - TARGET_A,
        "e": np.linalg.norm(e_mean, axis=1),
        "e_vec": e_mean,
        "inc_err_deg": np.rad2deg(per_rev(elements[:, 2]) - TARGET_I),
        "raan_err_deg": np.rad2deg(per_rev(wrap_to_pi(elements[:, 3] - target_node))),
        "fuel_kg": MASS_0 - per_rev(state[6, :n]),
    }


def _job(args):
    return args, fly(*args)


def run(seeds=24, workers=None, show=True):
    jobs = [(law, "none", 0) for law in LAWS] + [
        (law, level, seed)
        for level, _, _ in LEVELS[1:]
        for law in LAWS
        for seed in range(seeds)
    ]
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    print(f"{len(jobs)} transfers on {workers} workers...", flush=True)
    results, histories = {}, {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for (law, level, _seed), (metrics, history) in pool.map(_job, jobs):
            results.setdefault((law, level), []).append(metrics)
            histories.setdefault((law, level), []).append(history)

    table = {
        key: {m: np.array([r[m] for r in runs]) for m in METRICS}
        for key, runs in results.items()
    }
    PLOTS.mkdir(parents=True, exist_ok=True)
    np.savez(
        PLOTS / "results.npz",
        **{f"{law}|{level}|{m}": values[m]
           for (law, level), values in table.items() for m in METRICS},
    )

    print("\nArrival, two-revolution means after the horizon; target 600 km, "
          f"i={np.rad2deg(TARGET_I):.3f} deg, e=0, dawn-dusk node.")
    print("Each cell: mean / std / worst |value| over seeds.  decayed = runs "
          f"that hit {DECAY_ALT:.0f} km.")
    header = f"{'law':>10} {'noise':>9} {'decayed':>7}" + "".join(
        f"{m:>26}" for m in METRICS
    )
    print(header)
    for level, *_ in LEVELS:
        for law in LAWS:
            values = table[(law, level)]
            ok = ~np.isnan(values["fuel_kg"])
            cells = "".join(
                f"{np.mean(values[m][ok]):>+9.4g}/{np.std(values[m][ok]):>7.3g}"
                f"/{np.max(np.abs(values[m][ok])):>8.3g}"
                if ok.any() else f"{'-':>26}"
                for m in METRICS
            )
            print(f"{law:>10} {level:>9} {np.sum(~ok):>7d}{cells}")
    print("\nnoise levels: " + ", ".join(
        f"{n} = {s:.0%} throttle, {p:.0f} deg pointing (1-sigma)"
        for n, s, p in LEVELS[1:]
    ) + "; draws held 300 s.")
    print("Interpretation: docs/low_thrust_constellation_research.md, "
          "'Thrust execution noise'.")

    plot(table, show=False)
    plot_elements(histories, show)
    return table, histories


def plot(table, show=True):
    import matplotlib.pyplot as plt
    from plots import finish_plots

    colors = {"open-loop": "#c2410c", "ruggiero": "#1d4ed8"}
    panels = (
        ("alt_err_km", "mean altitude error [km]"),
        ("e", "mean eccentricity"),
        ("inc_err_deg", "mean inclination error [deg]"),
        ("fuel_kg", "propellant [kg]"),
    )
    levels = [lv[0] for lv in LEVELS]
    fig, axes = plt.subplots(1, len(panels), figsize=(15, 4.2))
    for ax, (metric, label) in zip(axes, panels):
        for k, law in enumerate(LAWS):
            for j, level in enumerate(levels):
                y = table[(law, level)][metric]
                y = y[~np.isnan(y)]
                x = j + (k - 0.5) * 0.28 + np.linspace(-0.08, 0.08, y.size)
                ax.scatter(x, y, s=12, color=colors[law], alpha=0.75,
                           label=law if j == 0 else None, linewidths=0)
        ax.set_xticks(range(len(levels)), levels)
        ax.set_xlabel("thrust noise")
        ax.set_title(label, fontsize=10)
        ax.grid(alpha=0.3)
    axes[1].set_yscale("log")
    axes[0].legend(frameon=False)
    fig.suptitle("Vandenberg -> SSO under thrust execution noise, "
                 "same seeds for both laws")
    fig.tight_layout()
    fig.savefig(PLOTS / "arrival_dispersion.png", dpi=150)
    print(f"[plots] saved to {PLOTS}/")
    finish_plots(show)


def plot_elements(histories, show=True):
    """Per-revolution mean elements against time, one panel column per noise level."""
    import matplotlib.pyplot as plt
    from plots import finish_plots

    colors = {"open-loop": "#c2410c", "ruggiero": "#1d4ed8"}
    rows = (
        ("alt_err_km", "mean altitude [km]", 600.0),
        ("e", "mean eccentricity", 0.0),
        ("inc_err_deg", "inclination - target [deg]", 0.0),
        ("raan_err_deg", "RAAN - dawn-dusk [deg]", 0.0),
        ("fuel_kg", "propellant used [kg]", 0.0),
    )
    fig, axes = plt.subplots(len(rows), len(LEVELS), figsize=(14, 13),
                             sharex=True, sharey="row")
    for j, (level, sigma, point) in enumerate(LEVELS):
        for law in LAWS:
            for k, h in enumerate(histories[(law, level)]):
                for i, (key, _, offset) in enumerate(rows):
                    axes[i, j].plot(
                        h["t_day"], h[key] + offset, color=colors[law],
                        lw=0.7, alpha=0.9 if level == "none" else 0.35,
                        label=law if (i, k) == (0, 0) else None,
                    )
        title = "no noise" if level == "none" else (
            f"{level}: {sigma:.0%} throttle, {point:.0f} deg pointing"
        )
        axes[0, j].set_title(title, fontsize=10)
        axes[-1, j].set_xlabel("time [days]")
    for i, (key, label, _) in enumerate(rows):
        axes[i, 0].set_ylabel(label)
        for ax in axes[i]:
            ax.grid(alpha=0.3)
            if key == "e":
                ax.set_yscale("log")
            elif key == "alt_err_km":
                ax.axhline(600.0, color="0.4", lw=0.8, ls="--")
            elif key != "fuel_kg":
                ax.axhline(0.0, color="0.4", lw=0.8, ls="--")
    axes[0, 0].legend(frameon=False, loc="lower right")
    fig.suptitle("Vandenberg -> SSO, per-revolution mean elements; "
                 "one line per seed, same seeds for both laws")
    fig.tight_layout()
    fig.savefig(PLOTS / "elements.png", dpi=150)
    print(f"[plots] saved to {PLOTS}/")
    finish_plots(show)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=24)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    run(seeds=args.seeds, workers=args.workers, show=not args.no_show)
