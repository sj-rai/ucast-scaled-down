#!/usr/bin/env python
"""Scaled-down U-Cast-style recipe: MAE pre-training -> fair-CRPS fine-tuning with MC Dropout.

Unofficial re-implementation of the recipe described in arXiv:2604.09041 (NOT the authors' code).
Meant for small local experiments: fewer channels, smaller grid, narrower U-Net.

Usage:
  python ucast_mini.py synth --out synth.npz                       # toy data, for smoke tests
  python ucast_mini.py prepare --zarr <WB2 ERA5 zarr> --out era5.npz --start 2000 --end 2015
  python ucast_mini.py train --data era5.npz --stage 1 --out s1.pt --epochs 30
  python ucast_mini.py train --data era5.npz --stage 2 --init s1.pt --out s2.pt --epochs 3 --lr 1e-4
  python ucast_mini.py eval  --data era5.npz --ckpt s2.pt --members 10 --leads 8
"""
import argparse
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ------------------------------------------------------------------ data
ATM = ["geopotential", "temperature", "u_component_of_wind", "v_component_of_wind", "specific_humidity"]
SFC = ["2m_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind", "mean_sea_level_pressure"]


def prepare(zarr, out, start, end, levels, workers=16):
    """Download a small subset of WeatherBench 2 ERA5 (12-hourly) into one .npz file.
    Reads in parallel, fetches all levels of a variable in one go, caches each variable on disk
    (so an interrupted run resumes), and prints progress. Needs: pip install xarray zarr gcsfs dask.
    Variable names follow WB2 conventions; edit ATM/SFC above if your zarr differs."""
    import os
    import time
    import dask
    import xarray as xr
    dask.config.set(scheduler="threads", num_workers=workers)
    ds = xr.open_zarr(zarr, chunks={}, storage_options={"token": "anon"})
    ds = ds.sel(time=slice(start, end))
    ds = ds.isel(time=np.where(ds.time.dt.hour.isin([0, 12]))[0])
    print(f"{ds.sizes['time']} frames, grid {ds.sizes['latitude']}x{ds.sizes['longitude']}; "
          f"stored chunks of {ATM[0]}: {ds[ATM[0]].encoding.get('chunks')}", flush=True)
    cache = f"{out}.cache_{start}_{end}_" + "-".join(map(str, levels))
    os.makedirs(cache, exist_ok=True)
    arrs, t0 = [], time.time()
    for v in ATM + SFC:
        f = f"{cache}/{v}.npy"
        if os.path.exists(f):
            arr, note = np.load(f), "cached"
        else:
            da = ds[v].sel(level=levels) if v in ATM else ds[v]
            dims = ("time", "level", "latitude", "longitude") if v in ATM else ("time", "latitude", "longitude")
            arr = da.transpose(*dims).values.astype("float32")
            np.save(f"{cache}/{v}.tmp.npy", arr)
            os.replace(f"{cache}/{v}.tmp.npy", f)
            note = "downloaded"
        arrs.append(arr if arr.ndim == 4 else arr[:, None])
        print(f"{v}: {note}, shape {arr.shape}, {time.time() - t0:.0f}s elapsed", flush=True)
    x = np.concatenate(arrs, 1)
    try:
        static = np.stack([ds[n].transpose("latitude", "longitude").values
                           for n in ("geopotential_at_surface", "land_sea_mask")]).astype("float32")
    except (KeyError, ValueError) as e:
        print("WARNING: static fields unavailable, using zeros:", repr(e))
        static = np.zeros((2,) + x.shape[-2:], "float32")
    hours = ds.time.values.astype("datetime64[h]").astype("int64")
    np.savez(out, x=x, hours=hours, static=static, lats=ds.latitude.values, lons=ds.longitude.values)
    print("saved", out, x.shape)


def synth(out, T=1500, C=3, H=16, W=32):
    """Toy 'weather': eastward-travelling waves plus noise, just to test the pipeline."""
    rng = np.random.default_rng(0)
    lats, lons = np.linspace(-90, 90, H), np.linspace(0, 360, W, endpoint=False)
    lon, lat, t = np.deg2rad(lons)[None], np.deg2rad(lats)[:, None], np.arange(T)
    x = np.zeros((T, C, H, W), np.float32)
    for c in range(C):
        for k in (1, 2, 3):
            phi, om = rng.uniform(0, 2 * np.pi), rng.uniform(-0.3, 0.3)
            x[:, c] += np.sin(k * lon[None] - om * t[:, None, None] + phi) * np.cos(lat)[None] / k
    x += 0.05 * rng.standard_normal(x.shape).astype(np.float32)
    np.savez(out, x=x, hours=np.arange(T) * 12, static=np.zeros((2, H, W), np.float32), lats=lats, lons=lons)
    print("saved", out, x.shape)


def clock_angles(hours):
    h = np.asarray(hours, dtype=np.float64)
    tod = 2 * np.pi * (h % 24) / 24
    yp = 2 * np.pi * ((h / 24) % 365.2425) / 365.2425
    return torch.tensor(np.stack([tod, yp], 1), dtype=torch.float32)


def make_ctx(static, ang, lon):
    """static (S,H,W) + 4 clock channels: local time of day (sin/cos, shifted by longitude), year progress."""
    H, W = static.shape[-2:]
    tod = (ang[0] + lon)[None, :].expand(H, W)
    yp = ang[1].expand(H, W)
    clk = torch.stack([tod.sin(), tod.cos(), yp.sin(), yp.cos()], 0)
    return torch.cat([static, clk], 0)


def load_data(path, stats=None):
    d = np.load(path)
    x = torch.tensor(d["x"])
    T = len(x)
    n_tr, n_va = int(0.8 * T), int(0.9 * T)  # chronological split
    st = torch.tensor(d["static"])
    if st.shape[-2:] != x.shape[-2:] and st.transpose(-1, -2).shape[-2:] == x.shape[-2:]:
        st = st.transpose(-1, -2).contiguous()  # files from an older prepare() stored static as (lon, lat)
    if stats is None:
        stats = dict(mean=x[:n_tr].mean((0, 2, 3), keepdim=True), std=x[:n_tr].std((0, 2, 3), keepdim=True),
                     smean=st.mean((1, 2), keepdim=True), sstd=st.std((1, 2), keepdim=True) + 1e-6)
    lats = torch.tensor(d["lats"], dtype=torch.float32)
    w = torch.cos(torch.deg2rad(lats))
    return dict(x=(x - stats["mean"]) / stats["std"], static=(st - stats["smean"]) / stats["sstd"],
                ang=clock_angles(d["hours"]), lon=torch.deg2rad(torch.tensor(d["lons"], dtype=torch.float32)),
                w=(w / w.mean()).view(1, 1, -1, 1), splits=(n_tr, n_va, T), stats=stats)


class Windows(torch.utils.data.Dataset):
    """Sample i: inputs = states i, i+1 (+ static + clock), target = state i+2 (12 h steps)."""

    def __init__(self, D, lo, hi):
        self.D, self.lo, self.n = D, lo, hi - lo - 2

    def __len__(self):
        return self.n

    def __getitem__(self, k):
        D, i = self.D, self.lo + k
        a, b, y = D["x"][i], D["x"][i + 1], D["x"][i + 2]
        return torch.cat([a, b, make_ctx(D["static"], D["ang"][i + 1], D["lon"])], 0), b, y


# ------------------------------------------------------------------ model
class CircConv(nn.Module):
    """3x3 conv, circular padding in longitude, replicate padding in latitude."""

    def __init__(self, cin, cout, k=3):
        super().__init__()
        self.p, self.conv = k // 2, nn.Conv2d(cin, cout, k)

    def forward(self, x):
        x = F.pad(x, (self.p, self.p, 0, 0), mode="circular")
        return self.conv(F.pad(x, (0, 0, self.p, self.p), mode="replicate"))


class ResBlock(nn.Module):
    def __init__(self, cin, cout, p):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, cin), CircConv(cin, cout)
        self.n2, self.c2, self.drop = nn.GroupNorm(8, cout), CircConv(cout, cout), nn.Dropout(p)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = self.c1(F.silu(self.n1(x)))
        return self.c2(self.drop(F.silu(self.n2(h)))) + self.skip(x)


class Attn(nn.Module):
    def __init__(self, c, heads=4):
        super().__init__()
        self.n, self.a = nn.GroupNorm(8, c), nn.MultiheadAttention(c, heads, batch_first=True)

    def forward(self, x):
        B, C, H, W = x.shape
        t = self.n(x).flatten(2).transpose(1, 2)
        return x + self.a(t, t, t)[0].transpose(1, 2).reshape(B, C, H, W)


class UNet(nn.Module):
    def __init__(self, cin, cout, base=64, mults=(1, 2, 3, 4), p=0.1):
        super().__init__()
        chs = [base * m for m in mults]
        self.inc = CircConv(cin, base)
        self.down_blocks, self.downs, c = nn.ModuleList(), nn.ModuleList(), base
        for ch in chs:
            self.down_blocks.append(nn.Sequential(ResBlock(c, ch, p), ResBlock(ch, ch, p)))
            self.downs.append(nn.Conv2d(ch, ch, 3, stride=2, padding=1))
            c = ch
        self.mid = nn.Sequential(ResBlock(c, c, p), Attn(c), ResBlock(c, c, p))
        self.up_blocks = nn.ModuleList()
        for ch in reversed(chs):
            self.up_blocks.append(nn.Sequential(ResBlock(c + ch, ch, p), ResBlock(ch, ch, p)))
            c = ch
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), CircConv(c, cout))

    def forward(self, x):
        h, skips = self.inc(x), []
        for blk, down in zip(self.down_blocks, self.downs):
            h = blk(h)
            skips.append(h)
            h = down(h)
        h = self.mid(h)
        for blk in self.up_blocks:
            s = skips.pop()
            h = F.interpolate(h, size=s.shape[-2:], mode="bilinear", align_corners=False)
            h = blk(torch.cat([h, s], 1))
        return self.out(h)


class Forecaster(nn.Module):
    """Predicts the residual w.r.t. the last input state: x_{t+1} = x_t + dstd * net(inputs)."""

    def __init__(self, C, base, mults, p, dstd, n_ctx=6):
        super().__init__()
        self.net = UNet(2 * C + n_ctx, C, base, mults, p)
        self.register_buffer("dstd", dstd.view(1, -1, 1, 1))

    def forward(self, inp, x_curr):
        return x_curr + self.dstd * self.net(inp)


def enable_dropout(model):
    """MC Dropout: everything in eval mode except the Dropout layers."""
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()


# ------------------------------------------------------------------ losses / eval
def fair_crps(preds, y, w):
    """Area-weighted fair CRPS from M ensemble members (list of tensors), computed per grid cell."""
    M = len(preds)
    skill = sum((p - y).abs() for p in preds) / M
    spread = sum((preds[i] - preds[j]).abs() for i in range(M) for j in range(M) if i != j) / (M * (M - 1))
    return (w * (skill - 0.5 * spread)).mean()


@torch.no_grad()
def eval_rollout(model, D, lo, hi, members=8, leads=8, n_init=32, dev="cpu"):
    """Autoregressive MC-Dropout ensemble. Returns (3, leads): CRPS, ensemble-mean RMSE, spread-skill ratio
    in normalized units, averaged over n_init start times."""
    enable_dropout(model)
    x, w = D["x"], D["w"].to(dev)
    acc, idx = torch.zeros(3, leads), np.linspace(lo, hi - leads - 2, n_init).astype(int)
    for i in idx:
        a = x[i].to(dev).expand(members, -1, -1, -1)
        b = x[i + 1].to(dev).expand(members, -1, -1, -1)
        for k in range(leads):
            ctx = make_ctx(D["static"], D["ang"][i + 1 + k], D["lon"]).to(dev).expand(members, -1, -1, -1)
            nxt, y = model(torch.cat([a, b, ctx], 1), b), x[i + 2 + k].to(dev)
            skill = (nxt - y).abs().mean(0)
            spread = (nxt[:, None] - nxt[None]).abs().sum((0, 1)) / (members * (members - 1))
            crps = (w[0] * (skill - 0.5 * spread)).mean()
            rmse = (w[0] * (nxt.mean(0) - y) ** 2).mean().sqrt()
            sprd = (w[0] * nxt.var(0)).mean().sqrt()
            acc[:, k] += torch.stack([crps, rmse, math.sqrt((members + 1) / members) * sprd / rmse]).cpu()
            a, b = b, nxt
    return acc / len(idx)


# ------------------------------------------------------------------ train / eval entry points
def build(ck_or_args, C, dstd, dev):
    c = ck_or_args
    return Forecaster(C, c["base"], tuple(c["mults"]), c["dropout"], dstd).to(dev)


def run_train(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.init, map_location="cpu") if a.init else None
    if a.stage == 2 and ck is None:
        raise SystemExit("stage 2 needs --init <stage-1 checkpoint>")
    cfg = ck["cfg"] if ck else vars(a)
    D = load_data(a.data, ck["stats"] if ck else None)
    n_tr, n_va, _ = D["splits"]
    C = D["x"].shape[1]
    dstd = ck["dstd"] if ck else (D["x"][1:n_tr] - D["x"][:n_tr - 1]).std((0, 2, 3))
    model = build(cfg, C, dstd, dev)
    if ck:
        model.load_state_dict(ck["model"])
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M  device: {dev}  "
          f"train/val/test frames: {n_tr}/{n_va - n_tr}/{D['splits'][2] - n_va}")
    dl = torch.utils.data.DataLoader(Windows(D, 0, n_tr), batch_size=a.bs, shuffle=True, drop_last=True)
    vdl = torch.utils.data.DataLoader(Windows(D, n_tr, n_va), batch_size=a.bs)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    total = a.epochs * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s / total, 1.0))))
    w = D["w"].to(dev)
    for ep in range(a.epochs):
        model.train()  # dropout ON in both stages
        tot = 0.0
        for inp, b, y in dl:
            inp, b, y = inp.to(dev), b.to(dev), y.to(dev)
            if a.stage == 1:
                loss = (w * (model(inp, b) - y).abs()).mean()
            else:  # M dropout masks on the SAME batch -> fair CRPS
                loss = fair_crps([model(inp, b) for _ in range(a.members)], y, w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
        msg = f"stage {a.stage} epoch {ep + 1}/{a.epochs}  train {tot / len(dl):.4f}"
        if a.stage == 1:
            model.eval()
            with torch.no_grad():
                v = np.mean([(w * (model(i.to(dev), b_.to(dev)) - y_.to(dev)).abs()).mean().item() for i, b_, y_ in vdl])
            msg += f"  val MAE {v:.4f}"
        else:
            r = eval_rollout(model, D, n_tr, n_va, members=8, leads=1, n_init=16, dev=dev)
            msg += f"  val CRPS(12h) {r[0, 0]:.4f}  SSR {r[2, 0]:.2f}"
        print(msg, flush=True)
    torch.save(dict(model=model.state_dict(), stats=D["stats"], dstd=dstd, cfg=cfg), a.out)
    print("saved", a.out)


def run_eval(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.ckpt, map_location="cpu")
    D = load_data(a.data, ck["stats"])
    n_tr, n_va, T = D["splits"]
    model = build(ck["cfg"], D["x"].shape[1], ck["dstd"], dev)
    model.load_state_dict(ck["model"])
    r = eval_rollout(model, D, n_va, T, members=a.members, leads=a.leads, n_init=a.n_init, dev=dev)
    print("lead(h)   CRPS    RMSE(ens-mean)   SSR   [normalized units, test split]")
    for k in range(a.leads):
        print(f"{12 * (k + 1):6d}  {r[0, k]:.4f}  {r[1, k]:.4f}          {r[2, k]:.2f}")


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("synth")
    s.add_argument("--out", default="synth.npz")
    s = sp.add_parser("prepare")
    s.add_argument("--zarr", required=True)
    s.add_argument("--out", default="era5.npz")
    s.add_argument("--start", default="2000")
    s.add_argument("--end", default="2015")
    s.add_argument("--levels", type=int, nargs="+", default=[500, 850])
    s.add_argument("--workers", type=int, default=16)
    s = sp.add_parser("train")
    s.add_argument("--data", required=True)
    s.add_argument("--stage", type=int, choices=[1, 2], required=True)
    s.add_argument("--init")
    s.add_argument("--out", required=True)
    s.add_argument("--epochs", type=int, default=20)
    s.add_argument("--bs", type=int, default=16)
    s.add_argument("--lr", type=float, default=3e-4)
    s.add_argument("--wd", type=float, default=0.01)
    s.add_argument("--warmup", type=int, default=200)
    s.add_argument("--base", type=int, default=64)
    s.add_argument("--mults", type=int, nargs="+", default=[1, 2, 3, 4])
    s.add_argument("--dropout", type=float, default=0.1)
    s.add_argument("--members", type=int, default=2)
    s = sp.add_parser("eval")
    s.add_argument("--data", required=True)
    s.add_argument("--ckpt", required=True)
    s.add_argument("--members", type=int, default=8)
    s.add_argument("--leads", type=int, default=8)
    s.add_argument("--n-init", dest="n_init", type=int, default=32)
    a = p.parse_args()
    if a.cmd == "synth":
        synth(a.out)
    elif a.cmd == "prepare":
        prepare(a.zarr, a.out, a.start, a.end, a.levels, a.workers)
    elif a.cmd == "train":
        run_train(a)
    else:
        run_eval(a)


if __name__ == "__main__":
    main()
