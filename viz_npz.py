#!/usr/bin/env python
"""Quick-look plots for the .npz files written by ucast_mini.py (works for `synth` and `prepare`).

Needs only numpy + matplotlib (no torch).

  python viz_npz.py synth.npz --channel 0 --out synth_overview.png
"""
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path")
    p.add_argument("--channel", type=int, default=0)
    p.add_argument("--lat", type=float, default=45.0, help="latitude (deg) for the Hovmoller and time series")
    p.add_argument("--lon", type=float, default=0.0, help="longitude (deg) for the time series")
    p.add_argument("--t0", type=int, default=0, help="first frame to show")
    p.add_argument("--ntime", type=int, default=120, help="number of frames in the time plots")
    p.add_argument("--out", default="overview.png")
    a = p.parse_args()

    d = np.load(a.path)
    x, lats, lons, hours = d["x"], d["lats"], d["lons"], d["hours"]
    T, C, H, W = x.shape
    c = a.channel
    ilat = int(np.abs(lats - a.lat).argmin())
    ilon = int(np.abs(lons - a.lon).argmin())
    t1 = min(T, a.t0 + a.ntime)
    days = (hours[a.t0:t1] - hours[a.t0]) / 24.0

    fig = plt.figure(figsize=(14, 8.5), constrained_layout=True)
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.1])

    # Row 1: maps at four times, same colour scale
    frames = [a.t0, a.t0 + 1, a.t0 + 2, a.t0 + 10]
    vmax = np.abs(x[frames, c]).max()
    for k, f in enumerate(frames):
        ax = fig.add_subplot(gs[0, k])
        im = ax.pcolormesh(lons, lats, x[f, c], cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="auto")
        ax.set_title(f"channel {c}, frame {f}  (+{(hours[f] - hours[a.t0]) / 24:.1f} d)", fontsize=10)
        ax.set_xlabel("longitude (deg)")
        if k == 0:
            ax.set_ylabel("latitude (deg)")
    fig.colorbar(im, ax=fig.axes[:4], shrink=0.8, label="value")

    # Row 2 left: Hovmoller (longitude vs time) at fixed latitude
    ax = fig.add_subplot(gs[1, :2])
    hov = x[a.t0:t1, c, ilat, :]
    im2 = ax.pcolormesh(lons, days, hov, cmap="RdBu_r", shading="auto")
    ax.set_title(f"Hovmoller at lat {lats[ilat]:.1f} deg (stripes slanting = waves travelling in longitude)", fontsize=10)
    ax.set_xlabel("longitude (deg)")
    ax.set_ylabel("time (days)")
    fig.colorbar(im2, ax=ax, shrink=0.8)

    # Row 2 right: time series at one grid point, all channels
    ax = fig.add_subplot(gs[1, 2:])
    for ch in range(C):
        ax.plot(days, x[a.t0:t1, ch, ilat, ilon], label=f"channel {ch}", lw=1.2)
    ax.set_title(f"time series at lat {lats[ilat]:.1f}, lon {lons[ilon]:.1f}", fontsize=10)
    ax.set_xlabel("time (days)")
    ax.set_ylabel("value")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.suptitle(f"{a.path}: x shape {x.shape} (time, channel, lat, lon)", fontsize=12)
    fig.savefig(a.out, dpi=130)
    print("saved", a.out)


if __name__ == "__main__":
    main()