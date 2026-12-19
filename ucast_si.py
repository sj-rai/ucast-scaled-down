#!/usr/bin/env python
"""Stochastic-interpolant (SI) arm for the ucast_mini comparison, plus a unified evaluation.

Keep this file in the same folder as ucast_mini.py. Workflow:

  # 1. Shared Stage 1 and the CRPS arm (as before)
  python ucast_mini.py train --data era5.npz --stage 1 --out s1.pt --epochs 30
  python ucast_mini.py train --data era5.npz --stage 2 --init s1.pt --out s2.pt --epochs 3 --lr 1e-4

  # 2. SI arm, warm-started from the SAME Stage 1 checkpoint (2x epochs = equal training compute)
  python ucast_si.py train-si --data era5.npz --init s1.pt --out si.pt --epochs 6

  # 3. Compare both under identical evaluation, sweeping the number of SI integration steps K
  python ucast_si.py compare --data era5.npz --crps-ckpt s2.pt --si-ckpt si.pt --k-list 1 2 4 8 16

The SI used here is the simplest member of the family: Gaussian start, straight-line interpolant,
no extra noise term (a.k.a. flow matching), sampled with an ODE. It works in the space of the
normalized residual x_{t+1} - x_t, the same space the CRPS arm predicts. Unofficial, untested code.
"""
import argparse
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ucast_mini_3 import Attn, CircConv, Windows, build, enable_dropout, load_data, make_ctx


# ------------------------------------------------------------------ model
def time_embed(s, dim):
    """Sinusoidal embedding of interpolation time s in [0,1]; s: (B,) -> (B, dim)."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=s.device) / half)
    ang = 1000.0 * s[:, None] * freqs[None]
    return torch.cat([ang.sin(), ang.cos()], 1)


class TResBlock(nn.Module):
    """ResBlock with time conditioning. Layer names match ucast_mini.ResBlock (so Stage 1 weights load);
    the new projection `t` is zero-initialised so a warm-started net initially ignores time."""

    def __init__(self, cin, cout, p, edim):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, cin), CircConv(cin, cout)
        self.n2, self.c2, self.drop = nn.GroupNorm(8, cout), CircConv(cout, cout), nn.Dropout(p)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
        self.t = nn.Linear(edim, cout)
        nn.init.zeros_(self.t.weight)
        nn.init.zeros_(self.t.bias)

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.t(e)[:, :, None, None]
        return self.c2(self.drop(F.silu(self.n2(h)))) + self.skip(x)


class TUNet(nn.Module):
    """Same layout and parameter names as ucast_mini.UNet, plus time conditioning."""

    def __init__(self, cin, cout, base=64, mults=(1, 2, 3, 4), p=0.1):
        super().__init__()
        chs, self.base, edim = [base * m for m in mults], base, 4 * base
        self.emb = nn.Sequential(nn.Linear(base, edim), nn.SiLU(), nn.Linear(edim, edim))
        self.inc = CircConv(cin, base)
        self.down_blocks, self.downs, c = nn.ModuleList(), nn.ModuleList(), base
        for ch in chs:
            self.down_blocks.append(nn.ModuleList([TResBlock(c, ch, p, edim), TResBlock(ch, ch, p, edim)]))
            self.downs.append(nn.Conv2d(ch, ch, 3, stride=2, padding=1))
            c = ch
        self.mid = nn.ModuleList([TResBlock(c, c, p, edim), Attn(c), TResBlock(c, c, p, edim)])
        self.up_blocks = nn.ModuleList()
        for ch in reversed(chs):
            self.up_blocks.append(nn.ModuleList([TResBlock(c + ch, ch, p, edim), TResBlock(ch, ch, p, edim)]))
            c = ch
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), CircConv(c, cout))

    def forward(self, x, s):
        e = self.emb(time_embed(s, self.base))
        h, skips = self.inc(x), []
        for blk, down in zip(self.down_blocks, self.downs):
            h = blk[1](blk[0](h, e), e)
            skips.append(h)
            h = down(h)
        h = self.mid[2](self.mid[1](self.mid[0](h, e)), e)
        for blk in self.up_blocks:
            sk = skips.pop()
            h = F.interpolate(h, size=sk.shape[-2:], mode="bilinear", align_corners=False)
            h = blk[1](blk[0](torch.cat([h, sk], 1), e), e)
        return self.out(h)


class SIForecaster(nn.Module):
    """velocity(inp, xs, s): drift b(s, x_s | context) in normalized-residual space.
    Input channels: [x_{t-1}, x_t, static+clock] (2C+6, same order as Stage 1) + interpolant x_s (C)."""

    def __init__(self, C, base, mults, p, dstd, n_ctx=6):
        super().__init__()
        self.net = TUNet(3 * C + n_ctx, C, base, mults, p)
        self.register_buffer("dstd", dstd.view(1, -1, 1, 1))

    def velocity(self, inp, xs, s):
        return self.net(torch.cat([inp, xs], 1), s)


def build_si(cfg, C, dstd, dev):
    return SIForecaster(C, cfg["base"], tuple(cfg["mults"]), cfg["dropout"], dstd).to(dev)


def warm_start(model, sd_old):
    """Copy every Stage 1 tensor whose name and shape match; widen the first conv with zeros."""
    sd, copied, skipped = model.state_dict(), 0, 0
    for k, v in sd_old.items():
        if k not in sd:
            skipped += 1
        elif sd[k].shape == v.shape:
            sd[k] = v.clone()
            copied += 1
        elif k == "net.inc.conv.weight" and sd[k].shape[0] == v.shape[0] and sd[k].shape[1] > v.shape[1]:
            new = torch.zeros_like(sd[k])
            new[:, :v.shape[1]] = v
            sd[k] = new
            copied += 1
        else:
            skipped += 1
    model.load_state_dict(sd)
    print(f"warm start: copied {copied} tensors from Stage 1, skipped {skipped}")


# ------------------------------------------------------------------ SI loss and sampler
def si_loss(model, inp, x_curr, y, w, sigma0):
    """Regress the velocity of the straight path z -> x1, where x1 is the normalized residual."""
    x1 = (y - x_curr) / model.dstd
    z = sigma0 * torch.randn_like(x1)
    s = torch.rand(x1.shape[0], device=x1.device)
    sb = s.view(-1, 1, 1, 1)
    xs = (1 - sb) * z + sb * x1
    v = model.velocity(inp, xs, s)
    return (w * (v - (x1 - z)) ** 2).mean()


@torch.no_grad()
def si_sample(model, inp, x_curr, K, sigma0=1.0, method="euler"):
    """Integrate dx/ds = b(s, x) from s=0 (noise) to s=1 in K steps; returns the predicted next state.
    Network calls: K for Euler, 2K-1 for Heun."""
    x = sigma0 * torch.randn(x_curr.shape, device=x_curr.device)
    ds = 1.0 / K
    s = torch.zeros(x_curr.shape[0], device=x_curr.device)
    for k in range(K):
        v1 = model.velocity(inp, x, s)
        xe = x + ds * v1
        if method == "heun" and k < K - 1:
            v2 = model.velocity(inp, xe, s + ds)
            xe = x + 0.5 * ds * (v1 + v2)
        x, s = xe, s + ds
    return x_curr + model.dstd * x


# ------------------------------------------------------------------ unified evaluation
def high_k_ratio(pred, y):
    """Zonal power of members / zonal power of truth at wavenumbers >= W/4 (1 = same sharpness)."""
    k0 = y.shape[-1] // 4
    pp = torch.fft.rfft(pred, dim=-1).abs().pow(2)[..., k0:].mean()
    pt = torch.fft.rfft(y, dim=-1).abs().pow(2)[..., k0:].mean()
    return pp / pt


@torch.no_grad()
def rollout_eval(step, D, lo, hi, members, leads, n_init, dev):
    """step(inp, x_curr) -> next state for every member. Returns (4, leads): CRPS, ensemble-mean RMSE,
    spread-skill ratio, high-wavenumber power ratio (normalized units, averaged over n_init start times)."""
    x, w = D["x"], D["w"].to(dev)
    idx = np.linspace(lo, hi - leads - 2, n_init).astype(int)
    acc = torch.zeros(4, leads)
    for i in idx:
        a = x[i].to(dev).expand(members, -1, -1, -1)
        b = x[i + 1].to(dev).expand(members, -1, -1, -1)
        for k in range(leads):
            ctx = make_ctx(D["static"], D["ang"][i + 1 + k], D["lon"]).to(dev).expand(members, -1, -1, -1)
            nxt = step(torch.cat([a, b, ctx], 1), b)
            y = x[i + 2 + k].to(dev)
            skill = (nxt - y).abs().mean(0)
            spread = (nxt[:, None] - nxt[None]).abs().sum((0, 1)) / (members * (members - 1))
            crps = (w[0] * (skill - 0.5 * spread)).mean()
            rmse = (w[0] * (nxt.mean(0) - y) ** 2).mean().sqrt()
            sprd = (w[0] * nxt.var(0)).mean().sqrt()
            ssr = math.sqrt((members + 1) / members) * sprd / rmse
            acc[:, k] += torch.stack([crps, rmse, ssr, high_k_ratio(nxt, y)]).cpu()
            a, b = b, nxt
    return acc / len(idx)


def timed(fn):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t = time.perf_counter()
    out = fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return out, time.perf_counter() - t


# ------------------------------------------------------------------ entry points
def run_train_si(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    ck = torch.load(a.init, map_location="cpu")
    D = load_data(a.data, ck["stats"])
    n_tr, n_va, _ = D["splits"]
    C = D["x"].shape[1]
    cfg = dict(ck["cfg"])
    if a.dropout is not None:
        cfg["dropout"] = a.dropout
    cfg["sigma0"] = a.sigma0
    model = build_si(cfg, C, ck["dstd"], dev)
    if not a.cold:
        warm_start(model, ck["model"])
    print(f"SI params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M  device: {dev}  "
          f"sigma0 {a.sigma0}  dropout {cfg['dropout']}")
    dl = torch.utils.data.DataLoader(Windows(D, 0, n_tr), batch_size=a.bs, shuffle=True, drop_last=True)
    vdl = torch.utils.data.DataLoader(Windows(D, n_tr, n_va), batch_size=a.bs)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    total = a.epochs * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s / total, 1.0))))
    w = D["w"].to(dev)
    for ep in range(a.epochs):
        model.train()
        tot = 0.0
        for inp, b, y in dl:
            inp, b, y = inp.to(dev), b.to(dev), y.to(dev)
            loss = si_loss(model, inp, b, y, w, a.sigma0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
        model.eval()
        with torch.no_grad():
            v = np.mean([si_loss(model, i.to(dev), b_.to(dev), y_.to(dev), w, a.sigma0).item() for i, b_, y_ in vdl])
        msg = f"SI epoch {ep + 1}/{a.epochs}  train flow loss {tot / len(dl):.4f}  val flow loss {v:.4f}"
        if (ep + 1) % a.eval_every == 0 or ep + 1 == a.epochs:
            step = lambda inp, cur: si_sample(model, inp, cur, a.eval_k, a.sigma0)
            r = rollout_eval(step, D, n_tr, n_va, 8, 1, 16, dev)
            msg += f"  | val CRPS(12h, K={a.eval_k}) {r[0, 0]:.4f}  SSR {r[2, 0]:.2f}"
        print(msg, flush=True)
    torch.save(dict(model=model.state_dict(), stats=ck["stats"], dstd=ck["dstd"], cfg=cfg), a.out)
    print("saved", a.out)


def run_compare(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ckc, cks = torch.load(a.crps_ckpt, map_location="cpu"), torch.load(a.si_ckpt, map_location="cpu")
    for k in ("mean", "std"):
        if not torch.allclose(ckc["stats"][k], cks["stats"][k]):
            raise SystemExit("the two checkpoints use different normalization statistics")
    D = load_data(a.data, ckc["stats"])
    n_tr, n_va, T = D["splits"]
    C = D["x"].shape[1]
    mc = build(ckc["cfg"], C, ckc["dstd"], dev)
    mc.load_state_dict(ckc["model"])
    enable_dropout(mc)  # CRPS arm: dropout is its randomness
    ms = build_si(cks["cfg"], C, cks["dstd"], dev)
    ms.load_state_dict(cks["model"])
    ms.eval()  # SI arm: dropout off, randomness comes from the start noise
    sigma0 = cks["cfg"].get("sigma0", 1.0)
    L, N = a.leads, a.n_init
    print(f"params: CRPS arm {sum(p.numel() for p in mc.parameters()) / 1e6:.2f}M, "
          f"SI arm {sum(p.numel() for p in ms.parameters()) / 1e6:.2f}M  |  {a.members} members, "
          f"{N} start times, {L} steps, test split, normalized units")
    rows = []

    def run(name, nfe, step):
        torch.manual_seed(a.seed)
        r, secs = timed(lambda: rollout_eval(step, D, n_va, T, a.members, L, N, dev))
        print(f"\n{name}   network calls/step: {nfe}   {secs / N:.2f} s per start time")
        print("  lead(h)    CRPS    RMSE    SSR   high-k power")
        for k in range(L):
            print(f"  {12 * (k + 1):6d}  {r[0, k]:.4f}  {r[1, k]:.4f}  {r[2, k]:.2f}   {r[3, k]:.2f}")
        rows.append((name, nfe, secs / N, r[:, -1]))

    run("CRPS (dropout ensemble)", 1, lambda inp, cur: mc(inp, cur))
    for K in a.k_list:
        nfe = K if a.method == "euler" else 2 * K - 1
        run(f"SI K={K} ({a.method})", nfe,
            lambda inp, cur, K=K: si_sample(ms, inp, cur, K, sigma0, a.method))
    print(f"\nSUMMARY at +{12 * L} h   (SSR: 1 = calibrated; high-k: 1 = realistic fine detail)")
    print(f"{'method':28s} calls/step  s/start    CRPS    RMSE    SSR  high-k")
    for name, nfe, secs, r in rows:
        print(f"{name:28s} {nfe:10d}  {secs:7.2f}  {r[0]:.4f}  {r[1]:.4f}  {r[2]:.2f}  {r[3]:.2f}")


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("train-si")
    s.add_argument("--data", required=True)
    s.add_argument("--init", required=True, help="Stage 1 checkpoint from ucast_mini.py")
    s.add_argument("--out", required=True)
    s.add_argument("--epochs", type=int, default=6)
    s.add_argument("--bs", type=int, default=16)
    s.add_argument("--lr", type=float, default=2e-4)
    s.add_argument("--wd", type=float, default=0.01)
    s.add_argument("--warmup", type=int, default=200)
    s.add_argument("--sigma0", type=float, default=1.0, help="std of the Gaussian start (normalized residual units)")
    s.add_argument("--dropout", type=float, default=None, help="override Stage 1 dropout (used only as regularizer)")
    s.add_argument("--cold", action="store_true", help="do not copy Stage 1 weights")
    s.add_argument("--eval-every", dest="eval_every", type=int, default=3)
    s.add_argument("--eval-k", dest="eval_k", type=int, default=8)
    s.add_argument("--seed", type=int, default=0)
    s = sp.add_parser("compare")
    s.add_argument("--data", required=True)
    s.add_argument("--crps-ckpt", dest="crps_ckpt", required=True)
    s.add_argument("--si-ckpt", dest="si_ckpt", required=True)
    s.add_argument("--members", type=int, default=8)
    s.add_argument("--leads", type=int, default=4)
    s.add_argument("--n-init", dest="n_init", type=int, default=32)
    s.add_argument("--k-list", dest="k_list", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    s.add_argument("--method", choices=["euler", "heun"], default="euler")
    s.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    run_train_si(a) if a.cmd == "train-si" else run_compare(a)


if __name__ == "__main__":
    main()