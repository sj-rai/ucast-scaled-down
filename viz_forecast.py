#!/usr/bin/env python
"""Compare an ensemble forecast from a trained ucast_mini checkpoint with the truth.

Run from the folder that contains ucast_mini.py (needs torch + matplotlib):

  python viz_forecast.py --data era5.npz --ckpt s2.pt --channel 2 --leads 1 4 --out fc.png

Rows: for each lead, truth | ensemble mean | error (mean - truth) | spread (std across members).
Then: four individual members at the last lead, and a time series at one grid point.
Plots are in physical units (the network's normalization is undone).
"""
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def make_figure(truth, preds, pers, lats, lons, leads, w, title, lat0, lon0, out):
    """truth (L,H,W); preds (M,L,H,W); pers (H,W); w (H,1) latitude weights with mean 1."""
    M, L = preds.shape[:2]
    wm = lambda z: float((w * z).mean())
    mean = preds.mean(0)
    spread = preds.std(0, ddof=1) if M > 1 else np.zeros_like(mean)
    err = mean - truth
    shown = [l - 1 for l in leads]

    lo, hi = min(truth.min(), mean.min()), max(truth.max(), mean.max())
    signed = truth.min() < 0 < truth.max()
    if signed:
        v = max(abs(lo), abs(hi))
        vmin, vmax, cmap = -v, v, "RdBu_r"
    else:
        vmin, vmax, cmap = lo, hi, "viridis"
    e = max(float(np.percentile(np.abs(err[shown]), 99)), 1e-12)

    nrow = len(leads) + 2
    fig = plt.figure(figsize=(15, 3.4 * nrow), constrained_layout=True)
    gs = fig.add_gridspec(nrow, 4)

    def pm(ax, z, vmin, vmax, cmap, ttl):
        im = ax.pcolormesh(lons, lats, z, vmin=vmin, vmax=vmax, cmap=cmap, shading="auto")
        ax.set_title(ttl, fontsize=9)
        ax.set_xlabel("longitude (deg)", fontsize=8)
        ax.set_ylabel("latitude (deg)", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    for r, l in enumerate(leads):
        k = l - 1
        rmse = np.sqrt(wm(err[k] ** 2))
        prm = np.sqrt(wm((pers - truth[k]) ** 2))
        sp = np.sqrt(wm(spread[k] ** 2))
        ssr = np.sqrt((M + 1) / M) * sp / rmse
        pm(fig.add_subplot(gs[r, 0]), truth[k], vmin, vmax, cmap, f"Truth, +{12 * l} h")
        pm(fig.add_subplot(gs[r, 1]), mean[k], vmin, vmax, cmap, f"Ensemble mean ({M} members)")
        pm(fig.add_subplot(gs[r, 2]), err[k], -e, e, "RdBu_r",
           f"Mean - truth\nRMSE {rmse:.3g}  (persistence {prm:.3g})")
        pm(fig.add_subplot(gs[r, 3]), spread[k], 0, e, "magma",
           f"Spread (std over members)\nSSR {ssr:.2f}  (1 = calibrated)")

    kl = leads[-1] - 1
    for m in range(min(4, M)):
        pm(fig.add_subplot(gs[len(leads), m]), preds[m, kl], vmin, vmax, cmap,
           f"Member {m + 1}, +{12 * leads[-1]} h")

    ax = fig.add_subplot(gs[len(leads) + 1, :])
    iy, ix = int(np.abs(lats - lat0).argmin()), int(np.abs(lons - lon0).argmin())
    hours = 12 * np.arange(1, L + 1)
    for m in range(M):
        ax.plot(hours, preds[m, :, iy, ix], lw=0.8, alpha=0.5, color="tab:blue")
    ax.plot(hours, mean[:, iy, ix], lw=2.2, color="tab:blue", label="ensemble mean (thin lines = members)")
    ax.plot(hours, truth[:, iy, ix], "k-o", ms=4, label="truth")
    ax.axhline(pers[iy, ix], ls="--", color="gray", label="persistence (current state)")
    ax.set_title(f"Time series at lat {lats[iy]:.1f}, lon {lons[ix]:.1f}", fontsize=10)
    ax.set_xlabel("lead time (hours)")
    ax.set_xticks(hours)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.suptitle(title, fontsize=12)
    fig.savefig(out, dpi=130)
    print("saved", out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--channel", type=int, default=0)
    p.add_argument("--leads", type=int, nargs="+", default=[1, 4], help="forecast steps (12 h each) to show")
    p.add_argument("--members", type=int, default=8)
    p.add_argument("--start", type=int, default=None, help="current frame index within the test split (default: middle)")
    p.add_argument("--lat", type=float, default=45.0)
    p.add_argument("--lon", type=float, default=0.0)
    p.add_argument("--levels", type=int, nargs="+", default=[500, 850], help="pressure levels used in prepare (for names)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="forecast_vs_truth.png")
    a = p.parse_args()

    import torch
    from ucast_mini_3 import ATM, SFC, load_data, build, make_ctx, enable_dropout
    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.ckpt, map_location="cpu")
    D = load_data(a.data, ck["stats"])
    raw = np.load(a.data)
    n_tr, n_va, T = D["splits"]
    x, C, ch, M, L = D["x"], D["x"].shape[1], a.channel, a.members, max(a.leads)
    if M < 2:
        raise SystemExit("--members must be at least 2")
    model = build(ck["cfg"], C, ck["dstd"], dev)
    model.load_state_dict(ck["model"])
    enable_dropout(model)  # MC Dropout: dropout stays on at inference

    i = n_va + (T - n_va - L - 2) // 2 if a.start is None else n_va + a.start
    if not (n_va <= i <= T - L - 2):
        raise SystemExit(f"--start out of range; valid: 0 to {T - L - 2 - n_va}")

    prev = x[i].to(dev).expand(M, -1, -1, -1)
    cur = x[i + 1].to(dev).expand(M, -1, -1, -1)
    preds = []
    with torch.no_grad():
        for k in range(L):
            ctx = make_ctx(D["static"], D["ang"][i + 1 + k], D["lon"]).to(dev).expand(M, -1, -1, -1)
            nxt = model(torch.cat([prev, cur, ctx], 1), cur)
            preds.append(nxt[:, ch].cpu())
            prev, cur = cur, nxt
    preds = torch.stack(preds, 1).numpy()           # (M, L, H, W), normalized
    truth = x[i + 2: i + 2 + L, ch].numpy()         # (L, H, W)
    pers = x[i + 1, ch].numpy()                     # (H, W)

    mu, sd = D["stats"]["mean"][0, ch, 0, 0].item(), D["stats"]["std"][0, ch, 0, 0].item()
    preds, truth, pers = preds * sd + mu, truth * sd + mu, pers * sd + mu

    names = [f"{v} {l} hPa" for v in ATM for l in a.levels] + list(SFC)
    name = names[ch] if ch < len(names) else f"channel {ch}"
    when = str(np.datetime64(int(raw["hours"][i + 1]), "h"))
    title = f"{name}: forecast from {when} UTC, {M} members, up to +{12 * L} h (test split)"
    make_figure(truth, preds, pers, raw["lats"], raw["lons"], a.leads, D["w"][0, 0].numpy(),
                title, a.lat, a.lon, a.out)


if __name__ == "__main__":
    main()