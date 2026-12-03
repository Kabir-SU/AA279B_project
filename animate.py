"""Animations of the propagated runs, in the style of mee/animate.py.

    python animate.py                         # all four
    python animate.py gps_steering --frames 60 --no-gif   # quick test

One MP4 (and GIF) per animation in scenarios/plots/animations/:
  left  : 3D view of each satellite's current osculating orbit, and its
          position where the run saved full states
  right : three time histories, drawn up to the current frame

Positions are shown only for runs that saved full ECI states
(propagation.npz). The Cape and phasing animations come from cached
orbital elements, which fix each orbit but not where the satellite is on
it, so those show orbits only rather than invent a position.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astro import cart_to_coe, rot_perifocal_to_eci
from constants import DAY_TO_SEC, MU_EARTH, R_EARTH
from matplotlib import animation

REPO = Path(__file__).parent
PLOTS = REPO / "scenarios" / "plots"
OUT = PLOTS / "animations"
GREY, CARDINAL = "#53565a", "#8c1515"
NU = np.linspace(0.0, 2.0 * np.pi, 160)


def from_states(path, t_scale=DAY_TO_SEC):
    """Elements, positions and mass from a saved propagation.npz."""
    z = np.load(path)
    t, s = z["times"], z["states"]
    out = []
    for i in range(s.shape[0]):
        el = np.array([cart_to_coe(s[i, :3, k], s[i, 3:6, k], MU_EARTH) for k in range(t.size)])
        out.append({"t": t / t_scale, "a": el[:, 0], "e": el[:, 1], "inc": el[:, 2],
                    "raan": el[:, 3], "argp": el[:, 4], "pos": s[i, :3].T,
                    "used": s[i, 6, 0] - s[i, 6]})
    return out


def sample(sat, tf):
    """Each series at the frame times: the last saved sample at or before each."""
    k = np.clip(np.searchsorted(sat["t"], tf, side="right") - 1, 0, sat["t"].size - 1)
    return {key: (v[k] if isinstance(v, np.ndarray) and v.shape[0] == sat["t"].size else v)
            for key, v in sat.items()} | {"ended": tf > sat["t"][-1]}


def ring(a, e, inc, raan, argp):
    p = a * (1.0 - e * e)
    r = p / (1.0 + e * np.cos(NU))
    pqw = np.stack([r * np.cos(NU), r * np.sin(NU), np.zeros_like(r)], axis=1)
    return pqw @ rot_perifocal_to_eci(inc, raan, argp).T


def render(spec, out_path, n_frames=300, fps=20, gif=True, dpi=144):
    sats, colours, labels = spec["sats"], spec["colours"], spec["labels"]
    t_end = max(s["t"][-1] for s in sats)
    tf = np.linspace(0.0, t_end, n_frames)
    S = [sample(s, tf) for s in sats]

    fig = plt.figure(figsize=(13.3, 7.5), dpi=100)
    gs = fig.add_gridspec(3, 2, width_ratios=[1.15, 1.0], left=0.01, right=0.97, top=0.91,
                          bottom=0.08, wspace=0.12, hspace=0.42)
    ax3 = fig.add_subplot(gs[:, 0], projection="3d")
    panels = [fig.add_subplot(gs[j, 1]) for j in range(3)]

    u, v = np.mgrid[0:2 * np.pi:40j, 0:np.pi:20j]
    ax3.plot_surface(R_EARTH * np.cos(u) * np.sin(v), R_EARTH * np.sin(u) * np.sin(v),
                     R_EARTH * np.cos(v), color="#7fa7d9", alpha=0.6, linewidth=0)
    lim = spec["lim"]
    ax3.set_xlim(-lim, lim); ax3.set_ylim(-lim, lim); ax3.set_zlim(-lim, lim)
    ax3.set_box_aspect((1, 1, 1), zoom=1.3); ax3.set_axis_off()
    # Fixed reference orbits (e.g. the final target), drawn once and left alone.
    for label, elements in spec.get("static_rings", []):
        r = ring(*elements)
        ax3.plot(r[:, 0], r[:, 1], r[:, 2], color="gray", lw=0.8, ls=":", label=label)
    styles = spec.get("styles", ["-"] * len(sats))
    rings = [ax3.plot([], [], [], color=c, lw=0.9, alpha=0.85, ls=ls)[0]
             for c, ls in zip(colours, styles)]
    # Only runs that saved real positions get a dot; a plan has none.
    with_pos = [i for i, s in enumerate(sats) if "pos" in s]
    dots = ax3.scatter(np.zeros(len(with_pos)), np.zeros(len(with_pos)), np.zeros(len(with_pos)),
                       c=[colours[i] for i in with_pos], s=22, depthshade=False,
                       edgecolors="k", linewidths=0.3) if with_pos else None

    lines, nows = [], []
    for j, (ax, (key, ylabel, title, ref)) in enumerate(zip(panels, spec["panels"])):
        vals = np.concatenate([s[key] for s in S])
        lo, hi = float(np.nanmin(vals)), float(np.nanmax(vals))
        pad = 0.06 * (hi - lo or 1.0)
        ax.set_xlim(0, t_end); ax.set_ylim(lo - pad, hi + pad); ax.grid(alpha=0.3)
        ax.set_ylabel(ylabel, fontsize=9); ax.set_title(title, fontsize=10)
        ax.tick_params(labelsize=8, labelbottom=(j == 2))
        if ref is not None:
            ax.axhline(ref, color="gray", ls=":", lw=0.8)
        lines.append([ax.plot([], [], color=c, lw=1.0, ls=ls)[0]
                      for c, ls in zip(colours, styles)])
        nows.append(ax.axvline(0, color="k", lw=0.6))
    panels[2].set_xlabel(spec["time_label"], fontsize=9)
    if labels:
        for lab, c, ls in zip(labels, colours, styles):
            panels[0].plot([], [], color=c, ls=ls, label=lab)
        panels[0].legend(fontsize=8, loc="lower right", ncol=1 if len(labels) <= 3 else 3)
    title = fig.suptitle("", fontsize=12)

    def frame(n):
        for i, s in enumerate(S):
            r = ring(s["a"][n], s["e"][n], s["inc"][n], s["raan"][n], s["argp"][n])
            rings[i].set_data_3d(r[:, 0], r[:, 1], r[:, 2])
            rings[i].set_alpha(0.35 if s["ended"][n] else 0.85)
            for j, (key, *_rest) in enumerate(spec["panels"]):
                lines[j][i].set_data(tf[:n + 1], s[key][:n + 1])
        if dots is not None:
            p = np.array([S[i]["pos"][n] for i in with_pos])
            dots._offsets3d = (p[:, 0], p[:, 1], p[:, 2])
        for now in nows:
            now.set_xdata([tf[n]])
        ax3.view_init(elev=spec.get("elev", 22), azim=-60 + 40 * n / max(1, n_frames - 1))
        # Two runs are alternatives for the same satellite, so a sum means
        # nothing there; a constellation's total is the number that matters.
        if spec.get("alternatives", len(S) <= 2) and labels:
            used = "  ".join(f"{lab.split()[0].rstrip(':,')} {s['used'][n]:4.0f} kg"
                             for lab, s in zip(labels, S) if np.any(s["used"]))
        else:
            used = f"{sum(s['used'][n] for s in S):5.0f} kg"
        title.set_text(f"{spec['title']}  |  {spec['time_word']} {tf[n]:6.1f}  |  "
                       f"propellant {used}")
        return rings

    # 13.3 x 7.5 in at 144 dpi is 1915 x 1080, the size of the MEE animations,
    # so the two sit side by side on a slide without one looking soft. The GIF
    # keeps every frame and the full frame rate for the same reason; that
    # makes it large, and the MP4 is the better file to embed where it works.
    seq = list(range(n_frames)) + [n_frames - 1] * int(1.5 * fps)
    anim = animation.FuncAnimation(fig, frame, frames=seq, blit=False)
    anim.save(out_path, dpi=dpi, writer=animation.FFMpegWriter(
        fps=fps, bitrate=8000, extra_args=["-pix_fmt", "yuv420p"]))
    if gif:
        animation.FuncAnimation(fig, frame, frames=seq, blit=False).save(
            out_path.with_suffix(".gif"), writer=animation.PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)


def alt_e_i(ref_alt=None, ref_inc=None, e_title="eccentricity"):
    return [("alt", "semimajor-axis altitude [km]", "altitude", ref_alt),
            ("e", "e", e_title, None),
            ("inc_deg", "inclination [deg]", "inclination", ref_inc)]


def add_derived(sats):
    for s in sats:
        s["alt"] = s["a"] - R_EARTH
        s["inc_deg"] = np.rad2deg(s["inc"])
    return sats


def spec_gps_steering():
    """Same 55 deg GPS raise from an equatorial parking orbit, two laws."""
    open_loop = from_states(PLOTS / "gps_deployment_one" / "propagation.npz")[0]
    feedback = from_states(PLOTS / "gps_deployment_one_ruggiero_sat4" / "propagation.npz")[0]
    sats = add_derived([open_loop, feedback])
    return {"sats": sats, "colours": [GREY, CARDINAL],
            "labels": ["Edelbaum open loop", "Ruggiero feedback"],
            "panels": alt_e_i(20200.0, 55.0, "eccentricity: open loop grows it, feedback removes it"),
            "lim": 33000, "time_label": "t [days]", "time_word": "day",
            "title": "GPS raise from 300 km equatorial: Edelbaum vs Ruggiero"}


def spec_cape():
    """Cape Canaveral to a 600 km dawn-dusk SSO, from the cached elements."""
    d = json.loads((REPO / "visualization-pages" / "data" / "cape.json").read_text())
    col = {c: i for i, c in enumerate(d["cols"])}
    sats = []
    for control in ("open-loop", "ruggiero"):
        rows = np.array(next(r for r in d["runs"] if r["control"] == control)["rows"])
        sats.append({"t": rows[:, col["t_d"]], "a": rows[:, col["alt_km"]] + R_EARTH,
                     "e": rows[:, col["e"]], "inc": np.deg2rad(rows[:, col["inc_deg"]]),
                     "raan": np.deg2rad(rows[:, col["raan_deg"]]),
                     "argp": np.deg2rad(rows[:, col["argp_deg"]]),
                     "used": rows[:, col["fuel_kg"]], "perigee": rows[:, col["perigee_km"]]})
    sats = add_derived(sats)
    panels = [("alt", "semimajor-axis altitude [km]", "altitude", d["target"]["alt"]),
              ("e", "e", "eccentricity", None),
              ("perigee", "perigee altitude [km]", "perigee (open loop stops at the 120 km guard)",
               d["target"]["guard"])]
    return {"sats": sats, "colours": [GREY, CARDINAL],
            "labels": ["Edelbaum open loop", "Ruggiero feedback"], "panels": panels,
            "lim": 11500, "time_label": "t [days]", "time_word": "day",
            "title": "Cape Canaveral → 600 km SSO, 46° plane change"}


def spec_phasing():
    """Six satellites spread 300 deg in RAAN by differential J2 drift."""
    d = json.loads((REPO / "visualization-pages" / "data" / "phasing.json").read_text())
    col = {c: i for i, c in enumerate(d["cols"])}
    inc = np.deg2rad(d["case"]["inc_deg"])
    sats = []
    for r in d["runs"]:
        rows = np.array(r["rows"])
        n = rows.shape[0]
        sats.append({"t": rows[:, col["t_d"]], "a": rows[:, col["a_km"]], "e": np.zeros(n),
                     "inc": np.full(n, inc), "raan": np.deg2rad(rows[:, col["raan_rel_deg"]]),
                     "argp": np.zeros(n), "d_raan": rows[:, col["raan_rel_deg"]],
                     "used": d["case"]["mass_0"] - rows[:, col["m_kg"]]})
    sats = add_derived(sats)
    for s in sats:
        s["prop"] = s["used"]
    panels = [("alt", "semimajor-axis altitude [km]", "altitude trapezoids", d["case"]["a_park"] - R_EARTH),
              ("d_raan", "ΔΩ from satellite 0 [deg]", "RAAN spread: opens, then locks", None),
              ("prop", "propellant [kg]", "propellant per satellite", None)]
    colours = [plt.cm.viridis(x) for x in np.linspace(0.0, 0.9, len(sats))]
    return {"sats": sats, "colours": colours,
            "labels": [f"sat {r['sat']} → {r['target_deg']:.0f}°" for r in d["runs"]],
            "panels": panels, "lim": 9000, "time_label": "t [days]", "time_word": "day",
            "title": "RAAN phasing by J2 drift (frame turns with satellite 0's node)", "elev": 28}


def spec_leo_geo():
    """Kluever Case A, LEO to GEO: the ECI flight against its averaged plan."""
    z = np.load(PLOTS / "leo_to_geo_case_a" / "propagation.npz")
    flown = from_states(PLOTS / "leo_to_geo_case_a" / "propagation.npz")[0]
    # The averaged solution has only ~40 nodes, so densify it for smooth panels.
    # Its eccentricity can go negative (apsides swapped in the classical
    # formulation): draw |e| with the perigee turned through 180 deg.
    ta, el = z["avg_times"] / DAY_TO_SEC, z["avg_elements"]
    tp = np.linspace(ta[0], ta[-1], 400)
    raw = {k: np.interp(tp, ta, np.unwrap(el[:, j]) if k in ("raan", "argp") else el[:, j])
           for j, k in enumerate(("a", "e", "inc", "raan", "argp", "m"))}
    flip = raw["e"] < 0
    plan = {"t": tp, "a": raw["a"], "e": np.abs(raw["e"]), "inc": raw["inc"],
            "raan": raw["raan"], "argp": raw["argp"] + np.pi * flip,
            "used": el[0, 5] - raw["m"]}
    sats = add_derived([flown, plan])
    return {"sats": sats, "colours": [CARDINAL, GREY], "styles": ["-", "--"],
            "labels": ["flown in full ECI", "averaged plan"],
            "panels": alt_e_i(42164.0 - R_EARTH, 0.0,
                              "eccentricity: the plan returns to zero, the flight does not"),
            "lim": 44000, "time_label": "t [days]", "time_word": "day",
            "title": "LEO → GEO (Kluever Case A): flight vs averaged plan"}


def spec_impulsive():
    """24 Hohmann transfers to the GPS Walker shell, from the recorded run."""
    sats = add_derived(from_states(PLOTS / "gps_impulsive_full_hohmann" / "propagation.npz",
                                   t_scale=3600.0))
    colours = [plt.cm.viridis(x) for x in np.linspace(0.0, 0.9, 6) for _ in range(4)]
    return {"sats": sats, "colours": colours, "labels": None,
            "panels": alt_e_i(20200.0, 55.0, "eccentricity: each transfer ellipse"),
            "lim": 30000, "time_label": "t [hours]", "time_word": "hour",
            "title": "Impulsive GPS deployment: 24 Hohmann transfers"}


def spec_constellation():
    """The 24/6/1 shell on the MEE GPS scenario, each satellite raised by Ruggiero."""
    sats = add_derived(from_states(PLOTS / "gps_mee_ruggiero_constellation" / "propagation.npz"))
    ref = np.unwrap(sats[0]["raan"])
    for s in sats:
        # Unwrapped, so a plane that waits regresses smoothly to its offset
        # (-300 deg for plane 1 ... -60 deg for plane 5, i.e. +60 j mod 360).
        s["d_raan"] = np.rad2deg(np.unwrap(s["raan"]) - ref)
    colours = [plt.cm.viridis(x) for x in np.linspace(0.0, 0.9, 6) for _ in range(4)]
    panels = [("alt", "semimajor-axis altitude [km]", "altitude: each plane departs after its wait",
               20182.0),
              ("d_raan", "RAAN offset from slot (0,0) [deg]",
               "planes spread while waiting in LEO, then lock at GPS", None),
              ("e", "e", "eccentricity", None)]
    return {"sats": sats, "colours": colours, "labels": None, "panels": panels,
            "lim": 30000, "time_label": "t [days]", "time_word": "day",
            "title": "GPS Walker 24/6/1 raised by Ruggiero feedback"}


GEO_DIR = PLOTS / "geo_mee_compare"


def spec_geo_impulsive():
    """LEO to GEO on the MEE setup, flown as a two-burn Hohmann transfer."""
    sats = add_derived(from_states(GEO_DIR / "impulsive.npz", t_scale=3600.0))
    return {"sats": sats, "colours": [CARDINAL], "labels": None,
            "panels": alt_e_i(42166.26 - R_EARTH, 0.0, "eccentricity: the transfer ellipse"),
            "lim": 44000, "time_label": "t [hours]", "time_word": "hour",
            "title": "LEO → GEO, impulsive: two burns, 5.3 hours"}


def spec_geo_steering():
    """LEO to GEO on the MEE setup: Edelbaum open loop against Ruggiero feedback."""
    sats = add_derived([from_states(GEO_DIR / "edelbaum.npz")[0],
                        from_states(GEO_DIR / "ruggiero.npz")[0]])
    return {"sats": sats, "colours": [GREY, CARDINAL],
            "labels": ["Edelbaum open loop", "Ruggiero feedback"],
            "panels": alt_e_i(42166.26 - R_EARTH, 0.0), "lim": 44000,
            "time_label": "t [days]", "time_word": "day",
            "title": "LEO → GEO: Edelbaum open loop vs Ruggiero feedback"}


def spec_geo_compare():
    """MEE LEO->GEO: the planned orbit over time, Edelbaum flown, Ruggiero flown."""
    from scenarios.geo_mee_compare import edelbaum_plan

    _dv, _dur, _dn, prof = edelbaum_plan()
    n = prof["t"].size
    plan = {"t": prof["t"] / DAY_TO_SEC, "a": prof["a"], "e": np.zeros(n), "inc": prof["i"],
            "raan": np.unwrap(prof["Omega"]), "argp": np.zeros(n),
            "used": prof["m"][0] - prof["m"]}
    sats = add_derived([plan, from_states(GEO_DIR / "edelbaum.npz")[0],
                        from_states(GEO_DIR / "ruggiero.npz")[0]])
    a_geo = 42166.26
    return {"sats": sats, "colours": ["#007c92", GREY, CARDINAL], "styles": ["--", "-", "-"],
            "labels": ["target: planned orbit", "Edelbaum, flown open loop",
                       "Ruggiero, flown with feedback"],
            "static_rings": [("final target: GEO", (a_geo, 0.0, 0.0, 0.0, 0.0))],
            "panels": alt_e_i(a_geo - R_EARTH, 0.0,
                              "eccentricity: planned 0, open loop drifts, feedback holds"),
            "lim": 44000, "time_label": "t [days]", "time_word": "day", "alternatives": True,
            "title": "MEE LEO → GEO: target vs Edelbaum vs Ruggiero"}


def spec_gps_compare():
    """MEE GPS slot (0,0), one satellite: the target orbit over time, Edelbaum, Ruggiero."""
    from lowthrust.phasing import j2_omega_dot
    from mee import constellation as C
    from scenarios.gps_mee_ruggiero import PAIR_DIR, edelbaum_plan

    _dv, t_arr, _dn, prof = edelbaum_plan()
    edel = from_states(PAIR_DIR / "edelbaum.npz")[0]
    rugg = from_states(PAIR_DIR / "ruggiero.npz")[0]
    t_end = max(edel["t"][-1], rugg["t"][-1])
    # Slot (0,0)'s orbit: GPS radius at 55 deg, its node regressing at the GPS
    # J2 rate. Anchored to the plane the planned transfer arrives in, which is
    # how the MEE reference trajectory defines slot (0,0).
    tt = np.linspace(0.0, t_end, 400)
    rate = j2_omega_dot(C.A_GPS, 0.0, C.INC)
    target = {"t": tt, "a": np.full(tt.size, C.A_GPS), "e": np.zeros(tt.size),
              "inc": np.full(tt.size, C.INC),
              "raan": prof["Omega"][-1] + rate * (tt * DAY_TO_SEC - t_arr),
              "argp": np.zeros(tt.size), "used": np.zeros(tt.size)}
    sats = add_derived([target, edel, rugg])
    for s in sats:
        s["raan_deg"] = np.rad2deg(np.unwrap(s["raan"]))
    panels = [("alt", "semimajor-axis altitude [km]", "altitude", C.A_GPS - R_EARTH),
              ("e", "e", "eccentricity: target 0, open loop drifts, feedback holds", None),
              ("raan_deg", "RAAN [deg]", "node: the target plane regresses under J2", None)]
    return {"sats": sats, "colours": ["#007c92", GREY, CARDINAL], "styles": ["--", "-", "-"],
            "labels": ["target: slot orbit", "Edelbaum, flown open loop",
                       "Ruggiero, flown with feedback"],
            "panels": panels, "lim": 30000, "time_label": "t [days]", "time_word": "day",
            "alternatives": True, "title": "GPS raise, one satellite: target vs Edelbaum vs Ruggiero"}


SPECS = {"gps_compare": spec_gps_compare, "geo_compare": spec_geo_compare, "geo_steering": spec_geo_steering, "geo_impulsive": spec_geo_impulsive,
         "leo_geo": spec_leo_geo, "constellation": spec_constellation, "gps_steering": spec_gps_steering, "cape_sso": spec_cape,
         "raan_phasing": spec_phasing, "gps_impulsive": spec_impulsive}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help=f"any of {', '.join(SPECS)}; default all")
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--no-gif", action="store_true")
    ap.add_argument("--dpi", type=int, default=144, help="144 gives 1915x1080")
    a = ap.parse_args()
    unknown = set(a.names) - set(SPECS)
    if unknown:
        ap.error(f"unknown animation(s) {', '.join(sorted(unknown))}; choose from {', '.join(SPECS)}")
    OUT.mkdir(parents=True, exist_ok=True)
    for name in a.names or list(SPECS):
        path = OUT / f"{name}.mp4"
        render(SPECS[name](), path, n_frames=a.frames, gif=not a.no_gif, dpi=a.dpi)
        sizes = ", ".join(f"{p.suffix[1:]} {p.stat().st_size / 1e6:.1f} MB"
                          for p in (path, path.with_suffix(".gif")) if p.exists())
        print(f"  wrote {path.relative_to(REPO)}  ({sizes})")


if __name__ == "__main__":
    main()
