"""Animations of all 24 satellites raising from the shared parking orbit.

    python -m mee.animate --tag drag                    # fuel, knee, dose
    python -m mee.animate --tag drag --cases knee --frames 30   # quick test

One MP4 per case in mee/plots/<tag>/anim_<case>.mp4:
  left  : 3D view of every satellite's current (mean) orbit and position
  right : mean altitude vs time over the Badavi dose-rate band, and
          accumulated dose per satellite.
"knee" = lowest-dose epsilon point within +2 kg of that slot's min-fuel.

Frames are one GPS orbital period apart (~12 h), so satellites in their MEO
slots appear to stand still (stroboscopic sampling); in LEO they jump around
their orbits. Positions come from mean elements (orbit-averaged), not
osculating ones.
"""

import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation

from constants import MU_EARTH, R_EARTH, DAY_TO_SEC
from mee import mee, constellation as C, environment as env
from mee.plots import ROOT, PLANE_COLORS, load_all, ok, timeline

KNEE_KG = 2.0
LABELS = {"fuel": "min-fuel", "knee": f"knee (min-fuel + {KNEE_KG:.0f} kg)", "dose": "min-dose"}


def pick(R, j, k, case):
    tag = f"p{j}k{k}"
    fuel = R.get(f"{tag}_fuel")
    if case == "fuel":
        return fuel
    if case == "dose":
        return R.get(f"{tag}_dose")
    pts = [s for s in [fuel] + [R.get(f"{tag}_eps{i}") for i in range(8)] if ok(s)]
    return min((s for s in pts if s["fuel"] <= fuel["fuel"] + KNEE_KG), key=lambda s: s["dose"])


def mean_to_true_longitude(f, g, ell):
    e = np.hypot(f, g)
    lp = np.arctan2(g, f)
    M = ell - lp
    E = M.copy()
    for _ in range(8):
        E -= (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
    nu = 2.0 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    return nu + lp


def histories(R, case, tf):
    """(24, n_frames, 8) mean states at frame times, plus per-sat plane index and names."""
    Ys, planes, names = [], [], []
    for j in range(C.P_PLANES):
        for k in range(4):
            s = pick(R, j, k, case)
            t, Y = timeline(s)
            t, idx = np.unique(t, return_index=True)
            Y = Y[idx]
            Ys.append(np.stack([np.interp(tf, t, Y[:, c]) for c in range(8)], -1))
            planes.append(j)
            names.append(s["name"])
    return np.array(Ys), np.array(planes), names


def render(R, case, out_path, n_frames=None, fps=20):
    t_ops = float(R["p0k0_fuel"]["t_end"])
    P_gps = 2 * np.pi * np.sqrt(C.A_GPS ** 3 / MU_EARTH)
    tf = np.append(np.arange(0.0, t_ops, P_gps), t_ops)
    Y, planes, names = histories(R, case, tf)
    if n_frames:                                            # subsample, keep the T_ops frame
        sel = np.unique(np.append(np.arange(0, tf.size, max(1, tf.size // n_frames)), tf.size - 1))
        tf, Y = tf[sel], Y[:, sel]
    td = tf / DAY_TO_SEC
    e = np.hypot(Y[..., 1], Y[..., 2])
    alt = Y[..., 0] / (1 - e * e) - R_EARTH                    # mean altitude
    cols = PLANE_COLORS[planes]

    fig = plt.figure(figsize=(13.3, 7.5), dpi=100)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.0], left=0.01, right=0.97,
                          top=0.90, bottom=0.08, wspace=0.12, hspace=0.32)
    ax3 = fig.add_subplot(gs[:, 0], projection="3d")
    axa, axd = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])

    # 3D: Earth, rings, satellites
    u, v = np.mgrid[0:2 * np.pi:40j, 0:np.pi:20j]
    ax3.plot_surface(R_EARTH * np.cos(u) * np.sin(v), R_EARTH * np.sin(u) * np.sin(v),
                     R_EARTH * np.cos(v), color="#7fa7d9", alpha=0.6, linewidth=0, zorder=0)
    lim = 27000
    ax3.set_xlim(-lim, lim); ax3.set_ylim(-lim, lim); ax3.set_zlim(-lim, lim)
    ax3.set_box_aspect((1, 1, 1), zoom=1.3); ax3.set_axis_off()
    Lr = np.linspace(0, 2 * np.pi, 120)
    rings = [ax3.plot([], [], [], color=cols[i], lw=0.7, alpha=0.8)[0] for i in range(len(planes))]
    dots = ax3.scatter(np.zeros(len(planes)), np.zeros(len(planes)), np.zeros(len(planes)),
                       c=cols, s=18, depthshade=False, edgecolors="k", linewidths=0.3)

    # altitude over the dose-rate band
    ag = np.logspace(np.log10(200), np.log10(30000), 300)
    rate = env.dose_rate(ag, "5gcm2") * DAY_TO_SEC
    band = axa.pcolormesh([0, td[-1]], ag, np.log10(rate)[:-1, None], cmap="OrRd",
                          alpha=0.55, shading="flat", vmin=-3, vmax=2)
    cb = fig.colorbar(band, ax=axa, pad=0.01, fraction=0.04)
    cb.set_label("log10 dose rate [rad/day]", fontsize=8); cb.ax.tick_params(labelsize=7)
    axa.set_yscale("log"); axa.set_ylim(200, 30000); axa.set_xlim(0, td[-1])
    axa.set_ylabel("mean altitude [km]")
    axa.set_title("mean altitude over the Badavi dose-rate band (5 g/cm² Al)", fontsize=10)
    axa.axhline(C.A_GPS - R_EARTH, color="gray", ls=":", lw=0.8)
    axa.axhline(C.PARK_ALT, color="gray", ls=":", lw=0.8)
    a_lines = [axa.plot([], [], color=cols[i], lw=0.9)[0] for i in range(len(planes))]
    a_now = axa.axvline(0, color="k", lw=0.6)

    D = Y[..., 7]
    axd.set_xlim(0, td[-1]); axd.set_ylim(0, 1.05 * D.max())
    axd.set_xlabel("t [days]"); axd.set_ylabel("accumulated dose [rad(Si)]"); axd.grid(alpha=0.3)
    d_lines = [axd.plot([], [], color=cols[i], lw=0.9)[0] for i in range(len(planes))]
    d_now = axd.axvline(0, color="k", lw=0.6)
    for j in range(C.P_PLANES):
        axd.plot([], [], color=PLANE_COLORS[j], label=f"plane {j}")
    axd.legend(ncol=3, fontsize=8, loc="lower right")

    title = fig.suptitle("", fontsize=12)
    fuel_tot = (Y[:, 0, 6] - Y[:, -1, 6]).sum()

    def frame(n):
        x = Y[:, n]
        for i in range(len(planes)):
            r, _ = mee.mee_to_rv(*[np.full_like(Lr, c) for c in x[i, :5]], Lr)
            rings[i].set_data_3d(r[:, 0], r[:, 1], r[:, 2])
            a_lines[i].set_data(td[:n + 1], alt[i, :n + 1])
            d_lines[i].set_data(td[:n + 1], D[i, :n + 1])
        L = mean_to_true_longitude(x[:, 1], x[:, 2], x[:, 5])
        rs, _ = mee.mee_to_rv(x[:, 0], x[:, 1], x[:, 2], x[:, 3], x[:, 4], L)
        dots._offsets3d = (rs[:, 0], rs[:, 1], rs[:, 2])
        a_now.set_xdata([td[n]]); d_now.set_xdata([td[n]])
        ax3.view_init(elev=22, azim=-60 + 40 * n / max(1, td.size - 1))
        used = (Y[:, 0, 6] - x[:, 6]).sum()
        title.set_text(f"{LABELS[case]}: 24 sats, 500 km / 55° → GPS Walker 24/6/1  |  "
                       f"day {td[n]:5.1f}  |  propellant {used:5.0f} / {fuel_tot:.0f} kg  |  "
                       f"mean dose {D[:, n].mean():4.0f} rad")
        return rings + a_lines + d_lines + [dots]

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
    ap.add_argument("--fps", type=int, default=20)
    a = ap.parse_args()
    R = load_all(ROOT / "results" / a.tag)
    out = ROOT / "plots" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    for case in a.cases:
        path = out / (f"anim_{case}.mp4" if not a.frames else f"anim_{case}_test.mp4")
        n = render(R, case, path, n_frames=a.frames, fps=a.fps)
        print(f"wrote {path} ({n} frames)")


if __name__ == "__main__":
    main()
