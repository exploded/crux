"""How much of faint stars' light a star corrector keeps. A grid of stars,
slightly elongated and of the picture's own size, is added to a real
master; the light that comes out more than without them, over the light put
in, is printed by peak brightness. A corrector that takes faint stars for
noise scores well on everything else.

    python faint_kept.py --runs <d5> <d10> --masters a.fits b.fits [--fwhm fwhm.json]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import bundles as B
from starless import load_net, noise_t, run_net

PEAKS = (2, 3, 5, 10, 30)  # noise σ
R, SIDE = 14, 2000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--masters", type=Path, nargs="+", required=True)
    ap.add_argument("--fwhm", type=Path, help="JSON table (default: fwhm.json in the folder above the first master's)")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nets = {r.name: load_net(r / "model.pt", dev) for r in args.runs}
    known = json.loads((args.fwhm or args.masters[0].parent.parent / "fwhm.json").read_text(encoding="utf-8"))
    print("light kept of added stars with peaks of " + ", ".join(map(str, PEAKS)) + "σ")
    for f in args.masters:
        a = B.read_fits_cube(f)[1][0]
        y, x = (max(0, (n - SIDE) // 2) for n in a.shape)
        a = torch.from_numpy(np.ascontiguousarray(a[y : y + SIDE, x : x + SIDE])).to(dev)
        fw = float(known[f.stem])
        sky, sigma = float(a[::7, ::7].median()), float(noise_t(a[None])[0])
        gen = torch.Generator(device=dev).manual_seed(5)
        dots = torch.zeros_like(a)
        at = torch.cartesian_prod(*(torch.arange(20, n - 20, 40, device=dev) for n in a.shape))
        at = at + torch.randint(-8, 9, at.shape, device=dev, generator=gen)
        dots[at[:, 0], at[:, 1]] = 1.0
        q = torch.arange(-R, R + 1, device=dev).float()
        yy, xx = torch.meshgrid(q, q, indexing="ij")
        u, v = xx * math.cos(0.6) + yy * math.sin(0.6), yy * math.cos(0.6) - xx * math.sin(0.6)
        s = fw / 2.3548
        star = torch.exp(-0.5 * ((u / (1.1 * s)) ** 2 + (v * 1.1 / s) ** 2))
        added = F.conv2d(dots[None, None], star.flip(0, 1)[None, None], padding=R)[0, 0]
        near = added > 0.02
        print(f"  {f.stem}")
        for name, net in nets.items():
            before = run_net(net, a, sky, sigma, fw, 0.0)
            kept = []
            for p in PEAKS:
                d = run_net(net, a + added * p * sigma, sky, sigma, fw, 0.0) - before
                kept.append(float(d[near].sum() / (added[near].sum() * p * sigma)))
            print(f"    {name:12s} " + " ".join(f"{k:.2f}" for k in kept), flush=True)


if __name__ == "__main__":
    main()
