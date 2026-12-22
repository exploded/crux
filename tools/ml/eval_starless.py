"""Compare star removers on whole masters, fed the way crux feeds them:
star-corrected, 80% denoised, 512 px tiles overlapping by 96 px. crux's own
outputs only. All figures in the original master's noise σ.

- left: small sources still there at the original's star places, out of how
  many the original has (nebula knots count too: compare runs, not with 0)
- bright: those still over 20σ (whole stars left behind, or bright knots)
- faint: the same down to what shows once denoised (2.5× the noise left)
- dark: thousand pixels at star places darker than their surroundings
- specks: single dark pixels (3 px mean − pixel > 3× the noise left) away
  from the picture's own
- glow, hole: mean within 40 px of the 20 brightest stars less the ring
  outside, worst glow and deepest hole; arms: diffraction spikes left
- kept: with --nebulae, the light of known small nebulae that is left, as a
  share of what the first run leaves (median, worst, how many under 70%).
  The other figures don't notice a nebula taken for a star
- away: spread of (starless − input) more than 6 px from any star

    python eval_starless.py --denoiser <r9>/model.pt --corrector <d5>/model.pt \
        --runs <s4> <s7> --masters a.fits b.fits [--fwhm fwhm.json] [--png <dir>]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import bundles as B
from starcheck import mtf, png
from starless import load_net, noise_t, run_net


def gauss(v: torch.Tensor, s: float) -> torch.Tensor:
    r = int(np.ceil(3 * s))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=v.device) / s) ** 2)
    k = k / k.sum()
    x = F.pad(v[None, None], (r, r, r, r), mode="reflect")
    return F.conv2d(F.conv2d(x, k.view(1, 1, 1, -1)), k.view(1, 1, -1, 1))[0, 0]


def small(v: torch.Tensor) -> torch.Tensor:
    return gauss(v, 1.2) - gauss(v, 4.0)


def grow(m: torch.Tensor, r: int) -> torch.Tensor:
    return F.max_pool2d(m.float()[None, None], 2 * r + 1, 1, r)[0, 0] > 0


def peaks(bp: torch.Tensor, t: float) -> torch.Tensor:
    return (bp == F.max_pool2d(bp[None, None], 7, 1, 3)[0, 0]) & (bp > t)


def brightest(a: torch.Tensor, sky: float, s: float, n: int = 20, R: int = 110) -> list[tuple[int, int]]:
    m = (a == F.max_pool2d(a[None, None], 15, 1, 7)[0, 0]) & (a > sky + 200 * s)
    ys, xs = (v.cpu().numpy() for v in m.nonzero(as_tuple=True))
    # By light within 10 px: saturated stars all have the same peak.
    val = F.avg_pool2d(a[None, None], 21, 1, 10)[0, 0][m].cpu().numpy()
    out: list[tuple[int, int]] = []
    for i in np.argsort(-val):
        y, x = int(ys[i]), int(xs[i])
        if R <= y < a.shape[0] - R and R <= x < a.shape[1] - R and all(abs(y - p) >= 2 * R or abs(x - q) >= 2 * R for p, q in out):
            out.append((y, x))
            if len(out) == n:
                break
    return out


_y, _x = np.mgrid[-110:111, -110:111]
_r = np.hypot(_y, _x)
_arm = (_r >= 30) & (_r <= 110)
_ang = (((np.arctan2(_y, _x) + np.pi) / (2 * np.pi) * 72).astype(int) % 72)[_arm]


def residue(sl: torch.Tensor, pts, s: float) -> tuple[np.ndarray, np.ndarray]:
    g, arms = [], []
    for y, x in pts:
        c = sl[y - 110 : y + 111, x - 110 : x + 111].cpu().numpy()
        g.append((c[(_r >= 3) & (_r < 40)].mean() - np.median(c[(_r >= 40) & (_r <= 70)])) / s)
        prof = np.bincount(_ang, c[_arm].astype(np.float64), 72) / np.bincount(_ang, minlength=72)
        arms.append((np.sort(prof)[-4:].mean() - np.median(prof)) / s)
    return np.array(g or [0.0]), np.array(arms or [0.0])


def light(v: torch.Tensor, y: int, x: int) -> float:
    """Light within 25 px of (y, x) over the median of the ring outside."""
    c = v[max(0, y - 50) : y + 51, max(0, x - 50) : x + 51].cpu().numpy()
    yy, xx = np.ogrid[: c.shape[0], : c.shape[1]]
    q = np.hypot(yy - min(y, 50), xx - min(x, 50))
    return float((c[q <= 25] - np.median(c[(q > 38) & (q <= 50)])).mean())


def stretched(crops: list[np.ndarray], ref: np.ndarray) -> np.ndarray:
    """Crops side by side, with one stretch taken from `ref`."""
    med = float(np.median(ref))
    sig = 1.4826 * float(np.median(np.abs(ref - med)))
    c0 = max(0.0, med - 2.8 * sig)
    m = float(mtf(np.array((med - c0) / (1 - c0)), 0.25))
    gap = np.full((crops[0].shape[0], 8), 40, np.uint8)
    row = []
    for v in crops:
        row += [(np.clip(mtf(np.clip((v - c0) / (1 - c0), 0, 1), m), 0, 1) * 255).round().astype(np.uint8), gap]
    return np.concatenate(row[:-1], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--denoiser", type=Path, required=True)
    ap.add_argument("--corrector", type=Path, required=True)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--masters", type=Path, nargs="+", required=True)
    ap.add_argument("--fwhm", type=Path, help="JSON table (default: fwhm.json in the folder above the first master's)")
    ap.add_argument("--nebulae", type=Path, help="JSON: file stem → [[row, column], …] of small nebulae, in the middle 90%% of the master")
    ap.add_argument("--passes", type=int, default=1, help="run each star remover this many times over")
    ap.add_argument("--side", type=int, default=0, help="use only the central square of this many px")
    ap.add_argument("--png", type=Path, help="write crops here: input, then each run (centre, and the brightest star)")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    D, S = load_net(args.denoiser, dev), load_net(args.corrector, dev)
    nets = {r.name: load_net(r / "model.pt", dev) for r in args.runs}
    known = json.loads((args.fwhm or args.masters[0].parent.parent / "fwhm.json").read_text(encoding="utf-8"))
    nebulae = json.loads(args.nebulae.read_text(encoding="utf-8")) if args.nebulae else {}
    total: dict[str, list[float]] = {k: [] for k in nets}
    for f in args.masters:
        a = B.read_fits_cube(f)[1][0]
        h, w = a.shape
        y0, x0 = (h // 20, w // 20) if not args.side else (max(0, (h - args.side) // 2), max(0, (w - args.side) // 2))
        a = torch.from_numpy(np.ascontiguousarray(a[y0 : h - y0, x0 : w - x0])).to(dev)
        fw = float(known[f.stem])
        sky, s0 = float(a[::7, ::7].median()), float(noise_t(a[None])[0])
        d = run_net(D, a, sky, s0, fw)
        e = a - 0.8 * (a - d) + (run_net(S, a, sky, s0, fw, 0.0) - d)
        s1 = float(noise_t(e[None])[0])
        bp = small(a)
        star = grow(bp > 2.5 * s0, 3)
        away = ~grow(bp > 2.5 * s0, 6)
        spots = lambda v: v - F.avg_pool2d(v[None, None], 3, 1, 1)[0, 0] < -3 * s1
        vis = grow(small(e) > 2.5 * s1, 3)
        pts = brightest(a, sky, s0)
        n = int((peaks(bp, 2.5 * s0) & star).sum())
        print(f"{f.stem}: FWHM {fw:.2f}, {n} sources ({int((peaks(small(e), 2.5 * s1) & vis).sum())} faint too), noise after enhance ×{s1 / s0:.2f}, {len(pts)} bright stars", flush=True)
        outs = []
        for name, net in nets.items():
            sl = run_net(net, e, sky, s1, fw, tile=512, ov=96)
            for _ in range(args.passes - 1):
                sl = run_net(net, sl, sky, float(noise_t(sl[None])[0]), fw, tile=512, ov=96)
            b = small(sl)
            g, arms = residue(sl, pts, s0)
            left, dark = int((peaks(b, 2.5 * s0) & star).sum()), int(((b < -1.5 * s0) & star).sum())
            print(f"  {name:22s} left {left:6d}  bright {int((peaks(b, 20 * s0) & star).sum()):5d}  faint {int((peaks(b, 2.5 * s1) & vis).sum()):6d}  dark {dark / 1000:7.1f}k  specks {int((spots(sl) & ~grow(spots(e), 1)).sum()):5d}  glow median {np.median(g):+6.2f} worst {g.max():+7.2f} hole {g.min():+7.2f}  arms {np.median(arms):5.2f}  away {float((sl - e)[away].std()) / s0:.3f}", flush=True)
            outs.append(sl)
            at = nebulae.get(f.stem, []) if not args.side else []
            if at:
                kept = np.array([light(sl, y, x) / light(outs[0], y, x) for y, x in at])
                total[name] += kept.tolist()
                print(f"  {'':22s} kept {np.median(kept):.2f} worst {kept.min():.2f} under 70% {(kept < 0.7).sum()} of {len(kept)}", flush=True)
        if args.png:
            args.png.mkdir(parents=True, exist_ok=True)
            H, W = a.shape
            spots = {"centre": (H // 2, W // 2)}
            if pts:
                spots["bright"] = pts[0]
            for k, (y, x) in spots.items():
                y, x = min(max(y - 250, 0), H - 500), min(max(x - 250, 0), W - 500)
                crops = [v[y : y + 500, x : x + 500].cpu().numpy() for v in [e, *outs]]
                png(args.png / f"{f.stem}_{k}.png", np.ascontiguousarray(stretched(crops, crops[-1])))
    for name, kept in total.items():
        if kept:
            print(f"small nebulae, {name:22s} kept {np.median(kept):.2f} worst {min(kept):.2f} under 70% {sum(k < 0.7 for k in kept)} of {len(kept)}")


if __name__ == "__main__":
    main()
