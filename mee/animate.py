"""Animations of a whole deployment: GPS Walker (24 sats) or SBAS GEO (10 sats).

    python -m mee.animate --tag drag                    # GPS: fuel, knee, dose
    python -m mee.animate --tag geo_gto                 # GEO from GTO (needs plots_geo knees)
    python -m mee.animate --tag drag --cases knee --frames 30   # quick test

One MP4 per case in mee/plots/<tag>/anim_<case>.mp4:
  left  : 3D view of every satellite's current (mean) orbit and position
  right : altitude vs time over the Badavi dose-rate band (GPS: mean altitude;
          GEO: perigee and apogee altitude, since GTO has e ~ 0.73), the
          orbit-averaged thrust profile, and accumulated dose per satellite.
"knee" = lowest-dose epsilon point within +2 kg of that slot's min-fuel.

GPS frames are one GPS orbital period apart (~12 h) in the inertial frame,
so satellites in their MEO slots appear to stand still (stroboscopic
sampling); plane drift is real J2 nodal regression (the camera azimuth also
turns slowly). GEO frames are one sidereal day apart in the Earth-fixed frame
(rotated by GMST): Earth rotation cancels between frames, a satellite on
station sits over its marker, and transfer orbits move only by J2 + thrust. Positions come from
mean (orbit-averaged) elements, not osculating ones.
"""

import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation

from constants import MU_EARTH, R_EARTH, DAY_TO_SEC, OMEGA_EARTH
from mee import mee, constellation as C, environment as env, geo
from mee.plots import ROOT, PLANE_COLORS, load_all, ok, timeline

KNEE_KG = 2.0
LABELS = {"fuel": "min-fuel", "knee": f"knee (min-fuel + {KNEE_KG:.0f} kg)", "dose": "min-dose"}


def knee_of(R, tag):
    """Lowest-dose solution within KNEE_KG of the min-fuel one (fuel + eps*)."""
    fuel = R.get(f"{tag}_fuel")
    pts = [s for s in [fuel] + [R.get(f"{tag}_eps{i}") for i in range(32)] if ok(s)]
    return min((s for s in pts if s["fuel"] <= fuel["fuel"] + KNEE_KG), key=lambda s: s["dose"])


def pick(R, tag, case):
    if case == "knee":
        return R.get(f"{tag}_knee") or knee_of(R, tag)
    return R.get(f"{tag}_{case}")


def scenario(tag, R, case):
    """Per-satellite solutions, colors, legend, and display options."""
    if tag.startswith("geo"):
        sols = [pick(R, n, case) for n, *_ in geo.SATS]
        cols = [geo.SYSTEM_COLORS[sys] for _, sys, _, _ in geo.SATS]
        inj = "GTO 250 × 35 786 km, 27°" if "gto" in tag else "LEO 500 km, 28.5°"
        return dict(sols=sols, cols=cols, legend=geo.SYSTEM_COLORS, earth_fixed=True,
                    title=f"10 SBAS GEOs from {inj}", lim=65000, band="rp_ra", elev=35,
                    alt_top=100000, ref_alts=(geo.A_GEO - R_EARTH,), fps=12,
                    frame_dt=2 * np.pi / OMEGA_EARTH)       # one sidereal day: no Earth-rotation strobe
    sols, cols = [], []
    for j in range(C.P_PLANES):
        for k in range(4):
            sols.append(pick(R, f"p{j}k{k}", case))
            cols.append(PLANE_COLORS[j])
    return dict(sols=sols, cols=cols, legend={f"plane {j}": PLANE_COLORS[j] for j in range(C.P_PLANES)},
                earth_fixed=False, title="24 sats, 500 km / 55° → GPS Walker 24/6/1", lim=27000, elev=22,
                band="mean", alt_top=30000, ref_alts=(C.A_GPS - R_EARTH, C.PARK_ALT), fps=20,
                frame_dt=2 * np.pi * np.sqrt(C.A_GPS ** 3 / MU_EARTH))  # one GPS period


def histories(sols, tf):
    """(n_sats, n_frames, 8) mean states and (n_sats, n_frames) orbit-averaged
    thrust [N] (throttle x sunlit fraction x thrust; 0 while waiting/coasting)."""
    Ys, Ts = [], []
    for s in sols:
        t, Y = timeline(s)
        t, idx = np.unique(t, return_index=True)
        Y = Y[idx]
        Ys.append(np.stack([np.interp(tf, t, Y[:, c]) for c in range(8)], -1))
        on = (tf >= s["t_arc"][0]) & (tf <= s["t_arc"][-1])
        Ts.append(np.where(on, np.interp(tf, s["t_arc"], s["duty"]), 0.0) * s["thrust_N"])
    return np.array(Ys), np.array(Ts)


def _rot_z(r, ang):
    c, s = np.cos(ang), np.sin(ang)
    return np.stack([c * r[..., 0] - s * r[..., 1], s * r[..., 0] + c * r[..., 1], r[..., 2]], -1)


def render(tag, R, case, out_path, n_frames=None, fps=None):
    S = scenario(tag, R, case)
    fps = fps or S["fps"]
    sols, cols = S["sols"], np.array(S["cols"], dtype=object)
    t_ops = float(sols[0]["t_end"])
    tf = np.append(np.arange(0.0, t_ops, S["frame_dt"]), t_ops)
    Y, Th = histories(sols, tf)
    if n_frames:                                            # subsample, keep the T_ops frame
        sel = np.unique(np.append(np.arange(0, tf.size, max(1, tf.size // n_frames)), tf.size - 1))
        tf, Y, Th = tf[sel], Y[:, sel], Th[:, sel]
    td = tf / DAY_TO_SEC
    n_sat = len(sols)
    e = np.hypot(Y[..., 1], Y[..., 2])
    a_ = Y[..., 0] / (1 - e * e)
    if S["band"] == "rp_ra":
        alts = [a_ * (1 - e) - R_EARTH, a_ * (1 + e) - R_EARTH]     # perigee, apogee
    else:
        alts = [a_ - R_EARTH]
    spin = -geo.gmst(C.JD0 + tf / DAY_TO_SEC) if S["earth_fixed"] else np.zeros_like(tf)

    fig = plt.figure(figsize=(13.3, 7.5), dpi=100)
    gs = fig.add_gridspec(3, 2, width_ratios=[1.15, 1.0], height_ratios=[1.25, 0.9, 0.9],
                          left=0.01, right=0.97, top=0.91, bottom=0.07, wspace=0.12, hspace=0.42)
    ax3 = fig.add_subplot(gs[:, 0], projection="3d")
    axa, axt, axd = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[2, 1])

    # 3D: Earth, rings, satellites (+ GEO station markers)
    u, v = np.mgrid[0:2 * np.pi:40j, 0:np.pi:20j]
    ax3.plot_surface(R_EARTH * np.cos(u) * np.sin(v), R_EARTH * np.sin(u) * np.sin(v),
                     R_EARTH * np.cos(v), color="#7fa7d9", alpha=0.6, linewidth=0, zorder=0)
    lim = S["lim"]
    ax3.set_xlim(-lim, lim); ax3.set_ylim(-lim, lim); ax3.set_zlim(-lim, lim)
    ax3.set_box_aspect((1, 1, 1), zoom=1.3); ax3.set_axis_off()
    if S["earth_fixed"]:
        lon0 = np.deg2rad(np.linspace(0, 360, 13))          # 30 deg meridians on the globe
        for lo in lon0:
            th = np.linspace(-np.pi / 2, np.pi / 2, 30)
            ax3.plot(R_EARTH * np.cos(th) * np.cos(lo), R_EARTH * np.cos(th) * np.sin(lo),
                     R_EARTH * np.sin(th), color="w", lw=0.3, alpha=0.6)
        for name, sys, _, lon in geo.SATS:                   # station markers on the GEO ring
            lo = np.deg2rad(lon)
            ax3.scatter([geo.A_GEO * np.cos(lo)], [geo.A_GEO * np.sin(lo)], [0], s=60,
                        facecolors="none", edgecolors=geo.SYSTEM_COLORS[sys], linewidths=1.0)
        ring = np.linspace(0, 2 * np.pi, 200)
        ax3.plot(geo.A_GEO * np.cos(ring), geo.A_GEO * np.sin(ring), 0 * ring, color="gray", lw=0.4, ls=":")
    Lr = np.linspace(0, 2 * np.pi, 160)
    rings = [ax3.plot([], [], [], color=cols[i], lw=0.7, alpha=0.8)[0] for i in range(n_sat)]
    dots = ax3.scatter(np.zeros(n_sat), np.zeros(n_sat), np.zeros(n_sat),
                       c=list(cols), s=18, depthshade=False, edgecolors="k", linewidths=0.3)

    # altitude over the dose-rate band
    ag = np.logspace(np.log10(200), np.log10(S["alt_top"]), 300)
    rate = env.dose_rate(ag, "5gcm2") * DAY_TO_SEC
    band = axa.pcolormesh([0, td[-1]], ag, np.log10(rate)[:-1, None], cmap="OrRd",
                          alpha=0.55, shading="flat", vmin=-3, vmax=2)
    cb = fig.colorbar(band, ax=axa, pad=0.01, fraction=0.04)
    cb.set_label("log10 dose rate [rad/day]", fontsize=8); cb.ax.tick_params(labelsize=7)
    axa.set_yscale("log"); axa.set_ylim(200, S["alt_top"]); axa.set_xlim(0, td[-1])
    axa.tick_params(labelbottom=False)
    if S["band"] == "rp_ra":
        axa.set_ylabel("perigee / apogee altitude [km]")
        axa.set_title("perigee (solid) and apogee (thin) over the Badavi dose-rate band", fontsize=10)
    else:
        axa.set_ylabel("mean altitude [km]")
        axa.set_title("mean altitude over the Badavi dose-rate band (5 g/cm² Al)", fontsize=10)
    for h in S["ref_alts"]:
        axa.axhline(h, color="gray", ls=":", lw=0.8)
    a_lines = [[axa.plot([], [], color=cols[i], lw=0.9 if m == 0 else 0.5)[0] for m in range(len(alts))]
               for i in range(n_sat)]
    a_now = axa.axvline(0, color="k", lw=0.6)

    T_max = float(sols[0]["thrust_N"])
    axt.set_xlim(0, td[-1]); axt.set_ylim(-0.03 * T_max, 1.08 * T_max); axt.grid(alpha=0.3)
    axt.set_ylabel("orbit-avg thrust [N]")
    axt.set_title("thrust profile (coasting + eclipse, orbit-averaged)", fontsize=10)
    axt.tick_params(labelbottom=False)
    t_lines = [axt.plot([], [], color=cols[i], lw=0.8, alpha=0.85)[0] for i in range(n_sat)]
    t_now = axt.axvline(0, color="k", lw=0.6)

    D = Y[..., 7]
    axd.set_xlim(0, td[-1]); axd.set_ylim(0, 1.05 * D.max())
    axd.set_xlabel("t [days]"); axd.set_ylabel("accumulated dose [rad(Si)]"); axd.grid(alpha=0.3)
    d_lines = [axd.plot([], [], color=cols[i], lw=0.9)[0] for i in range(n_sat)]
    d_now = axd.axvline(0, color="k", lw=0.6)
    for lab, c in S["legend"].items():
        axd.plot([], [], color=c, label=lab)
    axd.legend(ncol=3, fontsize=8, loc="lower right")

    title = fig.suptitle("", fontsize=12)
    fuel_tot = (Y[:, 0, 6] - Y[:, -1, 6]).sum()

    def frame(n):
        x = Y[:, n]
        for i in range(n_sat):
            r, _ = mee.mee_to_rv(*[np.full_like(Lr, c) for c in x[i, :5]], Lr)
            r = _rot_z(r, spin[n])
            rings[i].set_data_3d(r[:, 0], r[:, 1], r[:, 2])
            for m, al in enumerate(alts):
                a_lines[i][m].set_data(td[:n + 1], al[i, :n + 1])
            d_lines[i].set_data(td[:n + 1], D[i, :n + 1])
            t_lines[i].set_data(td[:n + 1], Th[i, :n + 1])
        L = mee.mean_to_true_longitude(x[:, 1], x[:, 2], x[:, 5])
        rs, _ = mee.mee_to_rv(x[:, 0], x[:, 1], x[:, 2], x[:, 3], x[:, 4], L)
        rs = _rot_z(rs, spin[n])
        dots._offsets3d = (rs[:, 0], rs[:, 1], rs[:, 2])
        a_now.set_xdata([td[n]]); d_now.set_xdata([td[n]]); t_now.set_xdata([td[n]])
        ax3.view_init(elev=S["elev"], azim=-60 + 40 * n / max(1, td.size - 1))
        used = (Y[:, 0, 6] - x[:, 6]).sum()
        title.set_text(f"{LABELS[case]}: {S['title']}  |  "
                       f"day {td[n]:5.1f}  |  propellant {used:5.0f} / {fuel_tot:.0f} kg  |  "
                       f"mean dose {D[:, n].mean():4.0f} rad")
        return [ln for row in a_lines for ln in row] + rings + d_lines + t_lines + [dots]

    hold = int(1.5 * fps)                                   # hold the final frame
    seq = list(range(td.size)) + [td.size - 1] * hold
    anim = animation.FuncAnimation(fig, frame, frames=seq, blit=False)
    anim.save(out_path, writer=animation.FFMpegWriter(fps=fps, bitrate=2400,
                                                      extra_args=["-pix_fmt", "yuv420p"]))
    plt.close(fig)
    return td.size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="drag")
    ap.add_argument("--cases", nargs="*", default=["fuel", "knee", "dose"])
    ap.add_argument("--frames", type=int, default=None, help="subsample to ~N frames (testing)")
    ap.add_argument("--fps", type=int, default=None, help="default: 20 GPS, 12 GEO")
    a = ap.parse_args()
    R = load_all(ROOT / "results" / a.tag)
    out = ROOT / "plots" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    for case in a.cases:
        path = out / (f"anim_{case}.mp4" if not a.frames else f"anim_{case}_test.mp4")
        n = render(a.tag, R, case, path, n_frames=a.frames, fps=a.fps)
        print(f"wrote {path} ({n} frames)")


if __name__ == "__main__":
    main()
