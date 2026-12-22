"""Train crux's star corrector / sharpener (deconvolution network).

Truths are painted: a master with its stars taken out (as in `starless.py`),
and real stars put on it that have been made round, by averaging each one
over rotations about its centre. Stars as a telescope gives them won't do:
even in the middle of a good master they are a little elongated, and a
network that learns from those stops correcting early.

Each input is a truth blurred by a random aberration kernel (elongation, a
coma tail, both, light spread three ways, or none), cut off at full scale, with real stack noise
(half-stack differences from the bundles) and the stars' own shot noise.
The network learns to give back the truth: stars corrected, noise removed.

Inputs: [asinh image, FWHM / 4, sharpen]. With sharpen = 0 kernels are
aberrations only (shape corrected, size kept); with sharpen = 1 they also
carry symmetric blur, so the network also tightens stars.

Never uses any other program's output (see README).

    python deconv.py --masters <train>/masters --bundles <train> --denoiser <r9>/model.pt \
        --corrector <d5>/model.pt --remover <s14>/model.pt --init <d5>/model.pt --out <run>
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import bundles as B
from model import FWHM_SCALE, Ema, UNet, parameters
from starless import Maker, Stars, load_backgrounds, load_net, real_bright_bank
from train import finite

K = B.K
KS = 25  # kernel side


# ------------------------------------------------------------- round stars


def centres(c: torch.Tensor, width: torch.Tensor) -> torch.Tensor:
    """Star centres [n, (y, x)] off the middle of stamps [n, s, s], by
    repeated Gaussian-weighted means `width` (σ, px) wide."""
    r = c.shape[-1] // 2
    q = torch.arange(-r, r + 1, device=c.device, dtype=torch.float32)
    at = torch.zeros(len(c), 2, device=c.device)
    v = c.clamp(min=0)
    for _ in range(20):
        wy = torch.exp(-0.5 * ((q[None] - at[:, :1]) / width[:, None]) ** 2)
        wx = torch.exp(-0.5 * ((q[None] - at[:, 1:]) / width[:, None]) ** 2)
        w = v * wy[:, :, None] * wx[:, None, :]
        s = w.sum((1, 2)).clamp(min=1e-12)
        mean = torch.stack([(w.sum(2) * q).sum(1) / s, (w.sum(1) * q).sum(1) / s], 1)
        # Twice the step: the weight pulls each mean half way back.
        at = (at + 2 * (mean - at)).clamp(-3, 3)
    return at


def rounded(c: torch.Tensor, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Stamps [n, s, s] made round: the core averaged over 16 rotations about
    its centre, and further out over 4, which keeps the four arms of
    diffraction spikes. Each lands a random fraction of a pixel off the
    middle, as stars do. Also says which are usable: a stamp darker than its
    background somewhere (a neighbour spoilt it), or one that lost much of
    its light with its neighbours, would teach dark rings."""
    n, s = c.shape[0], c.shape[-1]
    r = s // 2
    peak = c[:, r - 1 : r + 2, r - 1 : r + 2].amax((1, 2))
    # Radius of the disc above half maximum: wide for clipped stars.
    yy, xx = torch.meshgrid(torch.arange(-r, r + 1, device=c.device), torch.arange(-r, r + 1, device=c.device), indexing="ij")
    near = torch.hypot(yy.float(), xx.float()) <= r / 2
    half = ((c > 0.5 * peak[:, None, None]) & near).sum((1, 2)).clamp(min=2).div(math.pi).sqrt()
    at = centres(c, half.clamp(min=1.0))
    off = torch.rand(n, 2, device=c.device, generator=gen) - 0.5
    py, px = yy[None] - off[:, 0, None, None], xx[None] - off[:, 1, None, None]
    turned = []
    for k in range(16):
        t = k * math.pi / 8
        gy = (at[:, 0, None, None] + py * math.cos(t) - px * math.sin(t)) / r
        gx = (at[:, 1, None, None] + py * math.sin(t) + px * math.cos(t)) / r
        v = F.grid_sample(c[:, None], torch.stack([gx, gy], -1), mode="bicubic", align_corners=True)[:, 0]
        turned.append(v)
    # A neighbour is there in only a few of the rotations: leave out the
    # brightest ones at each pixel.
    wide = torch.stack(turned[::4]).sort(0)[0][:2].mean(0)
    core = torch.stack(turned).sort(0)[0][3:11].mean(0)
    u = ((torch.hypot(py, px) / half[:, None, None] - 2.5) / 1.5).clamp(0, 1)
    u = u * u * (3 - 2 * u)
    out = core * (1 - u) + wide * u
    light = lambda v: (v.clamp(min=0) * near).sum((1, 2))
    ok = (out.amin((1, 2)) > -0.01 * peak) & (light(out) > 0.75 * light(c))
    return out.clamp(min=0), ok


# ---------------------------------------------------------------- kernels


def kernels(stars: list[float], sharpen: list[bool], rng: random.Random, device) -> tuple[torch.Tensor, list[float]]:
    """A random PSF error for each star FWHM (px): elongation, a coma tail,
    both, light spread three ways (pinched or tilted optics), or none, peak at the centre; with `sharpen`, also a symmetric
    blur. Sizes go with the star's: in fixed pixels, small stars only ever
    saw extreme errors and mild ones weren't corrected. Returns the
    kernels [n, KS, KS] and the blurred stars' FWHM: the geometric mean of
    the two axes, as crux gives it."""
    over = 3  # points per pixel and axis
    parts, fwhm = [], []
    for star, tighten in zip(stars, sharpen):
        z = star / 5.5  # sizes below are for a 5.5 px star
        kind = rng.random()
        round_ = kind < 0.15
        elong = not round_ and kind < 0.75 and (kind < 0.45 or rng.random() < 0.5)
        th = rng.uniform(0, math.pi)
        sm = rng.uniform(0.4, 3.6) if elong else 0.02 if round_ else 0.35
        sn = 0.02 if round_ else 0.35
        # Everything is a sum of Gaussians: (light, direction, distance along
        # it, variances along and across).
        g = [(1.0, th, 0.0, sm**2, sn**2)]
        if not round_ and rng.random() < 0.3:
            # Three arms about 120° apart, each its own length and strength.
            sc = rng.uniform(0.35, 0.8)
            g = [(rng.uniform(0.2, 1.0), 0.0, 0.0, sc**2, sc**2)]
            reach = rng.uniform(0.8, 4.0)
            for i in range(3):
                t = reach * rng.uniform(0.3, 1.0)
                g.append((rng.uniform(0.2, 1.0), th + 2 * math.pi / 3 * i + rng.gauss(0, 0.3), t, (0.5 * t) ** 2 + 0.1, rng.uniform(0.35, 1.0) ** 2))
        elif not round_ and kind >= 0.45:
            L, fan, light = rng.uniform(0.8, 4.5), rng.uniform(0.0, 0.35), rng.uniform(0.3, 1.2)
            ts = np.linspace(0.5, 3 * L, 24)
            wt = np.exp(-ts / L)
            g += [(light * w, th, t, 0.25, (0.45 + fan * t) ** 2) for w, t in zip(wt / wt.sum(), ts)]
        g = np.array(g + [(0.0, 0.0, 0.0, 1.0, 1.0)] * (25 - len(g)))
        blur = rng.uniform(0.8, 2.4) ** 2 if tighten else 0.0
        g[:, 2] *= z
        g[:, 3:] = (g[:, 3:] + blur) * z**2
        parts.append(g)
        w = g[:, 0] / g[:, 0].sum()
        way = np.stack([np.sin(g[:, 1]), np.cos(g[:, 1])], 1)
        side = np.stack([way[:, 1], -way[:, 0]], 1)
        at = way * g[:, 2:3]
        at = at - w @ at
        cov = np.einsum("i,ij,ik->jk", w, at, at) + np.einsum("i,ij,ik->jk", w * g[:, 3], way, way) + np.einsum("i,ij,ik->jk", w * g[:, 4], side, side)
        fwhm.append(2.3548 * float(np.linalg.det(cov + np.eye(2) * (star / 2.3548) ** 2)) ** 0.25)
    g = torch.tensor(np.stack(parts), device=device, dtype=torch.float32)[..., None, None]
    q = (torch.arange(KS * over, device=device) - (KS * over - 1) / 2) / over
    yy, xx = torch.meshgrid(q, q, indexing="ij")
    c, s = torch.cos(g[:, :, 1]), torch.sin(g[:, :, 1])
    u, v = xx * c + yy * s, yy * c - xx * s
    # No narrower than the points are apart.
    vu, vv = g[:, :, 3].clamp(min=0.02), g[:, :, 4].clamp(min=0.02)
    k = (g[:, :, 0] / (vu * vv).sqrt() * torch.exp(-0.5 * ((u - g[:, :, 2]) ** 2 / vu + v**2 / vv))).sum(1)
    k = F.avg_pool2d(k[:, None], over)[:, 0]
    return k / k.sum((1, 2), keepdim=True), fwhm


# ------------------------------------------------------------------- data


class Pairs(Maker):
    """Training batches, made on the GPU."""

    @torch.no_grad()
    def __call__(self, n: int, rng: random.Random, gen):
        a, C = self.a, self.a.crop
        big = C + KS - 1
        r = KS // 2
        scenes, sig, sky, full, fws, ctl = [], [], [], [], [], []
        while len(scenes) < n:
            g, f, st, bg, use, top, fw = self.scene(big, rng, gen)
            if fw / f < a.min_fwhm:
                continue
            if rng.random() < a.p_faint:
                # Most real stars are near the noise: without plenty of them
                # the network takes faint stars for noise.
                c = st.shape[0]
                st = st + self.stars.paint(c, int(rng.uniform(20, 300) * (c / 128) ** 2), g.sigma, 0.5, 12.0, a.over, gen, fw)[0]
            scenes.append(self.fit(torch.stack([bg + st, st, use.float()]), f, big, rng))
            sig.append(g.sigma * rng.uniform(0.3, 1.5) / f)
            sky.append(g.sky)
            full.append(top)
            fws.append(fw / f)
            ctl.append(rng.random() < 0.5)
        t = torch.stack(scenes)
        dev = t.device
        ks, fws = kernels(fws, ctl, rng, dev)
        # crux tells the network one FWHM for the whole picture.
        fws = [v * rng.uniform(0.88, 1.08) for v in fws]
        sig, sky, full, fws, ctl = (torch.tensor(v, device=dev, dtype=torch.float32)[:, None, None, None] for v in (sig, sky, full, fws, ctl))
        ks = ks[:, None].repeat_interleave(2, 0)
        # Light and its star part, blurred alike.
        b = F.conv2d(t[:, :2].reshape(1, 2 * n, big, big), ks, groups=2 * n).view(n, 2, C, C)
        noise = lambda: torch.stack([self.noise(rng) for _ in range(n)])[:, None]
        half = torch.exp(torch.tensor([rng.uniform(math.log(15), math.log(150)) for _ in range(n)], device=dev))[:, None, None, None]
        shot = noise() * (b[:, 1:].clamp(min=0) / (half * sig)).sqrt()
        x = torch.minimum(b[:, :1] + (noise() + shot) * sig, full)
        y = torch.minimum(t[:, :1, r:-r, r:-r], full)
        # A place counts when nothing left over from the master's own stars
        # can blur into it.
        u = -F.max_pool2d(-(t[:, 2:] > 0.99).float(), 5, 1, 2)[..., r:-r, r:-r]
        xi, yt = (torch.asinh((v - sky) / (K * sig)) for v in (x, y))
        return torch.cat([xi, (fws / FWHM_SCALE).expand_as(xi), ctl.expand_as(xi)], 1), yt, u


def losses(o: torch.Tensor, y: torch.Tensor, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(mean difference, light lost or gained) where `u` counts. The light:
    8 × 8 block means in linear units (noise σ: v / σ = 3 sinh(x)), compared
    relative to the signal there, so stars neither gain nor lose flux."""
    o = o.float()
    l1 = ((o - y).abs() * u).sum() / u.sum().clamp(min=1)
    lo, lt = (F.avg_pool2d(3.0 * torch.sinh(v.clamp(-12, 12)) * u, 8) for v in (o, y))
    return l1, ((lo - lt).abs() / (lt.abs() + 3.0)).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masters", type=Path, required=True)
    ap.add_argument("--fwhm", type=Path, help="JSON table of each master's FWHM as crux measures it (default: fwhm.json beside the masters folder)")
    ap.add_argument("--bundles", type=Path, nargs="+", required=True)
    ap.add_argument("--exclude", nargs="*", default=["NGC 6188", "QHY9"], help="bundles held out")
    ap.add_argument("--denoiser", type=Path, required=True)
    ap.add_argument("--corrector", type=Path, required=True, help="the star corrector used on the masters before their stars are taken out")
    ap.add_argument("--remover", type=Path, required=True, help="the star remover that makes the backgrounds")
    ap.add_argument("--init", type=Path, help="start from this checkpoint (fine-tune)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--iters", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--flux-weight", type=float, default=0.2)
    ap.add_argument("--min-fwhm", type=float, default=1.9, help="smallest round star, px")
    ap.add_argument("--min-used", type=float, default=0.75, help="use only backgrounds with at least this share free of stars")
    ap.add_argument("--real-radius", type=int, default=96, help="real bright star cutout radius, px")
    ap.add_argument("--p-real", type=float, default=0.3, help="share of patches with real bright stars")
    ap.add_argument("--saturate", type=float, default=0.4, help="share of those where they are up to 8 times brighter and clipped")
    ap.add_argument("--p-nebula", type=float, default=0.3, help="share of patches with small nebulae and clusters, which aren't round and must stay so")
    ap.add_argument("--p-faint", type=float, default=0.7, help="share of patches that also get many stars near the noise")
    ap.add_argument("--faint", type=float, default=2.0, help="faintest painted star's peak, noise σ")
    ap.add_argument("--over", type=float, default=3.0, help="brighten a star stamp to at most this many times its own signal to noise")
    ap.add_argument("--one-size", action=argparse.BooleanOptionalAction, default=True, help="one star size per patch")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    denoiser, corrector, remover = (load_net(p, device) for p in (args.denoiser, args.corrector, args.remover))
    tag = "+".join(p.parent.name for p in (args.denoiser, args.corrector, args.remover))
    bgs, clean = load_backgrounds(args.masters, denoiser, corrector, remover, args.out.parent / f"backgrounds_{tag}", device, args.fwhm or args.masters.parent / "fwhm.json")
    cuts, source = real_bright_bank(clean, args.exclude, radius=args.real_radius)
    del clean
    bright_fwhm = [next(g.fwhm for g in bgs if g.name == s) for s in source]
    bgs = [g for g in bgs if float(g.use.float().mean()) >= args.min_used]
    stars = Stars(args.bundles, args.exclude, denoiser, device)
    stamps, ok = (torch.cat(v) for v in zip(*(rounded(c, gen) for c in stars.stamps.split(1024))))
    stars.stamps, stars.fwhm, stars.snr = stamps[ok], stars.fwhm[ok], stars.snr[ok]
    bright, ok = (torch.cat(v) for v in zip(*(rounded(c, gen) for c in torch.from_numpy(cuts).to(device).split(64))))
    bright, bright_fwhm = bright[ok], [f for f, k in zip(bright_fwhm, ok.tolist()) if k]
    bank = torch.from_numpy(np.stack(B.noise_bank(args.bundles, args.exclude))).to(device)
    print(f"{len(bgs)} backgrounds, {len(stars)} star stamps, {len(bright)} real bright stars, {len(bank)} noise patches", flush=True)
    make = Pairs(bgs, stars, bright, bright_fwhm, bank, denoiser, args)
    # The same validation batches for every seed.
    vgen = torch.Generator(device=device).manual_seed(999)
    vrng = random.Random(999)
    val = [make(args.batch, vrng, vgen) for _ in range(16)]
    net = UNet(base=args.base, depth=args.depth, inputs=3).to(device)
    if args.init:
        net.load_state_dict(torch.load(args.init, map_location=device)["model"])
        print(f"starting from {args.init}", flush=True)
    ema = Ema(net)
    print(f"U-Net depth {args.depth}, {parameters(net) / 1e6:.2f} M parameters", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.iters, pct_start=0.05)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    args.out.mkdir(parents=True, exist_ok=True)

    def validate(f):
        with torch.no_grad():
            v = [losses(f(x), y, u) for x, y, u in val]
        return "{:.4f} light {:.4f}".format(*(sum(k[i].item() for k in v) / len(v) for i in (0, 1)))

    print(f"     0  val {validate(ema.net)} (input as is: {validate(lambda x: x[:, :1])})", flush=True)
    t0, run = time.time(), 0.0
    for it in range(1, args.iters + 1):
        x, y, u = make(args.batch, rng, gen)
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            o = net(x)
        l1, light = losses(o, y, u)
        loss = l1 + args.flux_weight * light
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        ema.update(net)
        if it % 50 == 0:
            run = 0.9 * run + 0.1 * loss.item() if run else loss.item()
        if it % 1000 == 0 or it == args.iters:
            print(f"{it:6d}  loss {run:.4f}  val {validate(ema.net)}  {time.time() - t0:.0f} s", flush=True)
            torch.save({"model": ema.net.state_dict(), "base": args.base, "depth": args.depth, "inputs": 3, "iter": it}, args.out / "model.pt")
    net = ema.net.cpu().eval()
    x = torch.zeros(1, 3, 64, 64)
    torch.onnx.export(net, x, args.out / "sharpen.onnx", input_names=["input"], output_names=["output"],
                      dynamic_axes={"input": {2: "h", 3: "w"}, "output": {2: "h", 3: "w"}}, opset_version=17, dynamo=False)
    meta = {"format": "crux-sharpen", "version": 1, "k": K, "fwhm_scale": FWHM_SCALE, "multiple": 2**args.depth * 2,
            "inputs": ["asinh((v - sky) / (k * noise))", "fwhm / fwhm_scale", "sharpen (0 = correct only, 1 = also tighten)"],
            "backgrounds": [g.name for g in bgs], "parameters": parameters(net),
            **{k: v for k, v in vars(args).items() if isinstance(v, (int, float))}}
    (args.out / "sharpen.json").write_text(json.dumps(finite(meta), indent=1, allow_nan=False), encoding="utf-8")
    print("exported", args.out / "sharpen.onnx", flush=True)


if __name__ == "__main__":
    main()
