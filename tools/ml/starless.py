"""Train crux's star remover.

Backgrounds are crux's own masters with the stars already taken out by an
earlier star remover (`--teacher`), run on the denoised, star-corrected
master, where it leaves far fewer stars than on a noisy one and than crux's
classic fill does. Each training input is a background patch with real
stars painted on (star cutouts from the bundles' PSF samples, and whole
bright stars cut from the masters) plus real stack noise; the target is the
same background with the same noise. So the network removes stars and
leaves the noise alone, as crux's natural star colours need.

In crux the network sees masters that are already denoised, so a share of
the patches (`--p-enhanced`) go through the denoiser too, input and target
alike. Places where the original master has anything star-shaped don't
count towards the loss: the teacher still leaves faint stars and the arms
of bright ones there, and they would be taught as sky.

Inputs: [asinh image, FWHM / 4]. Never uses any other program's output.

    python starless.py --masters <train>/masters --bundles <train> --denoiser <r9>/model.pt \
        --corrector <d5>/model.pt --teacher <s4>/model.pt --init <s4>/model.pt --out <run>
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import bundles as B
from bundles import crux_fwhm, noise_bank
from model import FWHM_SCALE, Ema, UNet, parameters
from train import finite

K = B.K


def load_net(path: Path, device) -> UNet:
    ck = torch.load(path, map_location=device)
    net = UNet(base=ck.get("base", 32), depth=ck.get("depth", 3), inputs=ck.get("inputs", 2)).to(device).eval()
    net.load_state_dict(ck["model"])
    return net


@torch.no_grad()
def run_net(net: UNet, img: torch.Tensor, sky: float, sigma: float, fwhm: float, *controls: float, tile: int = 1024, ov: int = 96) -> torch.Tensor:
    """A network over a whole image [h, w], in blended tiles, stored values
    in and out, as crux does it (`render/net.rs`)."""
    h, w = img.shape
    acc, ws = torch.zeros_like(img), torch.zeros_like(img)
    ramp = 0.5 - 0.5 * torch.cos(math.pi * (torch.arange(ov, device=img.device) + 0.5) / ov)

    def starts(n):
        return [0] if n <= tile else [k for k in range(0, n - tile, tile - 2 * ov)] + [n - tile]

    def weight(n, at, size):
        v = torch.ones(size, device=img.device)
        if at:
            v[:ov] = ramp
        if at + size < n:
            v[-ov:] = ramp.flip(0)
        return v

    for y in starts(h):
        for x in starts(w):
            t = img[y : y + tile, x : x + tile]
            th, tw = t.shape
            v = torch.asinh((t - sky) / (K * sigma))[None, None]
            v = F.pad(v, (0, -tw % 32, 0, -th % 32), mode="reflect")
            chans = [v] + [torch.full_like(v, c) for c in (fwhm / FWHM_SCALE, *controls)]
            o = sky + K * sigma * torch.sinh(net(torch.cat(chans, 1))[0, 0, :th, :tw])
            wt = weight(h, y, th)[:, None] * weight(w, x, tw)[None]
            acc[y : y + th, x : x + tw] += o * wt
            ws[y : y + th, x : x + tw] += wt
    return acc / ws


def noise_t(img: torch.Tensor) -> torch.Tensor:
    """`bundles.noise_of` for a batch [n, h, w] on the GPU."""
    k = torch.tensor([1, 4, 6, 4, 1.0], device=img.device) / 16
    x = img[:, None]
    s = F.conv2d(F.conv2d(x, k.view(1, 1, 1, 5)), k.view(1, 1, 5, 1))
    d = (x[..., 2:-2, 2:-2] - s).flatten(1)[:, ::3]
    m = d.median(1, keepdim=True)[0]
    return 1.4826 * (d - m).abs().median(1)[0] / 0.8907


def star_places(d: torch.Tensor, sky: float, sigma: float, fwhm: float) -> torch.Tensor:
    """Where a denoised master [h, w] has stars: around every peak that looks
    like the star profile (correlation ≥ 0.8 with a Gaussian of that FWHM
    within 1.2 FWHM; nebula knots are broader or ragged), wider around
    bright ones for their halos and diffraction spikes."""
    r = max(2, int(math.ceil(1.2 * fwhm)))
    yy, xx = torch.meshgrid(torch.arange(-r, r + 1, device=d.device), torch.arange(-r, r + 1, device=d.device), indexing="ij")
    q = (yy**2 + xx**2).float()
    disc = (q <= (1.2 * fwhm) ** 2).float()
    g = torch.exp(-0.5 * q / (fwhm / 2.3548) ** 2) * disc
    n = disc.sum()
    g = (g - g.sum() / n) * disc
    g = g / (g**2).sum().sqrt()
    x = ((d - sky) / sigma)[None, None]
    fit = F.conv2d(x, g[None, None], padding=r)  # the star's amplitude × |profile|
    mean = F.conv2d(x, disc[None, None] / n, padding=r)
    var = (F.conv2d(x * x, disc[None, None] / n, padding=r) - mean**2).clamp(min=1e-6) * n
    like = (fit / var.sqrt() > 0.8) & (fit * float(g.max()) > 0.3) & (fit == F.max_pool2d(fit, 3, 1, 1))
    # Bright stars, saturated ones too: far above what lies 2.5 or 5 FWHM
    # away in at least seven of eight directions. Bright nebula isn't.
    alone = torch.zeros_like(like)
    for reach in (2.5, 5.0):
        at = [(round(reach * fwhm * math.sin(t * math.pi / 4)), round(reach * fwhm * math.cos(t * math.pi / 4))) for t in range(8)]
        around = torch.stack([torch.roll(x, o, (2, 3)) for o in at]).topk(2, 0)[0][1]
        alone |= around < 0.3 * x
    out = torch.zeros_like(x[0, 0], dtype=torch.bool)
    for above, reach in ((None, 1.3), (300.0, 5.0), (3000.0, 16.0)):
        m = like if above is None else alone & (x > above)
        k = int(round(reach * fwhm))
        # A square window, in two passes.
        m = F.max_pool2d(F.max_pool2d(m.float(), (2 * k + 1, 1), 1, (k, 0)), (1, 2 * k + 1), 1, (0, k))
        out |= m[0, 0] > 0
    return out


# ------------------------------------------------------------ backgrounds


class Background:
    def __init__(self, name, img, use, sky, sigma, fwhm):
        self.name, self.img, self.use, self.sky, self.sigma, self.fwhm = name, img, use, sky, sigma, fwhm


def load_backgrounds(folder: Path, denoiser: UNet, corrector: UNet, teacher: UNet, cache: Path, device, table: Path) -> tuple[list[Background], list[tuple[str, np.ndarray, float, float]]]:
    """(backgrounds, denoised masters for `real_bright_bank`). Each is made
    once and kept in `cache`."""
    cache.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(folder).glob("*.fits"))
    known = crux_fwhm(table, [f.stem for f in files])
    bgs, clean = [], []
    for f in files:
        c = cache / (f.stem + ".npz")
        if not (c.is_file() and c.stat().st_mtime > f.stat().st_mtime):
            t0 = time.time()
            a = B.read_fits_cube(f)[1][0]
            h, w = a.shape
            y0, x0 = h // 20, w // 20  # registration edges
            a = torch.from_numpy(np.ascontiguousarray(a[y0 : h - y0, x0 : w - x0])).to(device)
            sky = float(a[::7, ::7].median())
            sigma = float(noise_t(a[None, :2048, :2048])[0])
            fw = known[f.stem]
            d = run_net(denoiser, a, sky, sigma, fw)
            s = run_net(corrector, a, sky, sigma, fw, 0.0)
            # As crux's Sharpen and denoise step at 80%, then the rest of
            # the noise taken out of the starless result.
            e = a - 0.8 * (a - d) + (s - d)
            sl = run_net(teacher, e, sky, float(noise_t(e[None, :2048, :2048])[0]), fw)
            sl = run_net(denoiser, sl, sky, sigma, fw)
            use = ~star_places(d, sky, sigma, fw) & (a > 0)
            np.savez(c, img=sl.cpu().numpy(), use=use.cpu().numpy(), clean=d.cpu().numpy(), sky=sky, sigma=sigma)
            print(f"  {f.stem}: {a.shape[1]}×{a.shape[0]}, noise {sigma:.2e}, FWHM {fw:.2f}, {100 * float(use.float().mean()):.0f}% used ({time.time() - t0:.0f} s)", flush=True)
        z = np.load(c)
        sky, sigma = float(z["sky"]), float(z["sigma"])
        bgs.append(Background(f.stem, torch.from_numpy(z["img"]).to(device), torch.from_numpy(z["use"]).to(device), sky, sigma, known[f.stem]))
        clean.append((f.stem, z["clean"], sky, sigma))
    return bgs, clean


# ------------------------------------------------------------------ stars


class Stars:
    """Star stamps on the GPU, faintest first: background and noise taken
    off, edges faded to nothing, peak 1, all padded to one size."""

    SIZE = 63

    def __init__(self, roots: list[Path], exclude: list[str], denoiser: UNet, device):
        r = self.SIZE // 2
        stamps, fw, snr = [], [], []
        dropped = 0
        for root in roots:
            for man in sorted(Path(root).rglob("manifest.json")):
                if any(e.lower() in man.parent.name.lower() for e in exclude):
                    continue
                for s in json.loads(man.read_text(encoding="utf-8"))["sets"]:
                    psf = s.get("psf")
                    if not psf:
                        continue
                    sigma = float(s["pairs"][0]["a"]["noise"])
                    cube = torch.from_numpy(B.read_fits_cube(man.parent / psf["file"])[1]).to(device)
                    n = cube.shape[-1]
                    bg = torch.tensor([st["background"] for st in psf["stars"]], device=device, dtype=torch.float32)
                    fwhm = torch.tensor([st["fwhm"] for st in psf["stars"]], device=device, dtype=torch.float32)
                    v = torch.asinh((cube - bg[:, None, None]) / (K * sigma))[:, None]
                    v = F.pad(v, (0, -n % 16, 0, -n % 16), mode="reflect")
                    with torch.no_grad():
                        out = torch.cat([denoiser(torch.cat([c, (g / FWHM_SCALE)[:, None, None, None].expand_as(c)], 1)) for c, g in zip(v.split(64), fwhm.split(64))])
                    c = K * sigma * torch.sinh(out[:, 0, :n, :n])
                    k = n // 2
                    yy, xx = torch.meshgrid(torch.arange(-k, k + 1, device=device), torch.arange(-k, k + 1, device=device), indexing="ij")
                    rr = torch.hypot(yy.float(), xx.float())
                    ring = (rr > k - 3) & (rr <= k)
                    c = c - c[:, ring].median(1)[0][:, None, None]
                    peak = c[:, k - 1 : k + 2, k - 1 : k + 2].amax((1, 2))
                    # Another star or nebula in the wings: too much light far out.
                    far = c.clamp(min=0)[:, rr > 0.75 * k].sum(1) / c.clamp(min=0).sum((1, 2))
                    ok = (peak > 20 * sigma) & (far < 0.25)
                    dropped += int((~ok).sum())
                    fade = 0.5 + 0.5 * torch.cos(math.pi * ((rr - 0.65 * k) / (0.35 * k)).clamp(0, 1))
                    c = c * fade / peak[:, None, None]
                    stamps.append(F.pad(c, (r - k, r - k, r - k, r - k))[ok])
                    fw.append(fwhm[ok])
                    snr.append(peak[ok] / sigma)
        order = torch.argsort(torch.cat(snr))
        self.stamps, self.fwhm, self.snr = torch.cat(stamps)[order], torch.cat(fw)[order], torch.cat(snr)[order]
        self.dropped = dropped

    def __len__(self):
        return len(self.snr)

    def paint(self, side: int, count: int, sigma: float, low: float, top: float, over: float, gen, size: float | None = None) -> tuple[torch.Tensor, float | None]:
        """A `side`² canvas of `count` stars, peaks log-uniform from `low`
        to `top` σ. A stamp is never brightened to more than `over` times its
        own signal to noise, so its leftover noise stays small. With `size`,
        only stars of about that FWHM, as in any one picture."""
        dev = self.stamps.device
        r = self.SIZE // 2
        band = torch.arange(len(self), device=dev)
        if size is not None:
            # Within 12%, or the 200 nearest; `band` stays faintest first.
            off = (self.fwhm / size).log().abs()
            m = off < 0.12
            band = m.nonzero()[:, 0] if int(m.sum()) >= 200 else off.topk(200, largest=False)[1].sort()[0]
        snr, n = self.snr[band], len(band)
        canvas = torch.zeros((side + 2 * r) ** 2, device=dev)
        if count == 0:
            return torch.zeros(side, side, device=dev), None
        u = lambda: torch.rand(count, device=dev, generator=gen)
        peak = torch.exp(math.log(low) + u() * math.log(top / low))
        lo = torch.searchsorted(snr, peak / over).clamp(max=n - 1)
        pick = band[(lo + (u() * (n - lo)).long()).clamp(max=n - 1)]
        cy, cx = (u() * side).long(), (u() * side).long()  # centres, unpadded
        turn = torch.randint(0, 8, (count,), device=dev, generator=gen)
        off = torch.arange(self.SIZE, device=dev)
        cell = (off[:, None] * (side + 2 * r) + off[None]).flatten()
        for t in range(8):
            sel = (turn == t).nonzero()[:, 0]
            for part in sel.split(2048):
                st = torch.rot90(self.stamps[pick[part]], t % 4, (1, 2))
                st = st.flip(2) if t >= 4 else st
                at = (cy[part] * (side + 2 * r) + cx[part])[:, None] + cell[None]
                canvas.index_add_(0, at.flatten(), (st * (peak[part] * sigma)[:, None, None]).flatten())
        c = canvas.view(side + 2 * r, side + 2 * r)[r : r + side, r : r + side]
        return c, float(self.fwhm[pick].median())


def real_bright_bank(clean: list[tuple[str, np.ndarray, float, float]], exclude: list[str], radius: int = 64, min_peak: float = 300.0, per_master: int = 40, floor: float = 1.5) -> tuple[np.ndarray, list[str]]:
    """Real bright stars (sky removed, edges tapered to 0) from the denoised
    masters. A star qualifies when its peak is ≥ `min_peak` noise σ above
    the sky and the ring at 0.85–1 of `radius` is flat: its eight sectors'
    medians agree within 1.5σ after a plane is removed, so no nebula comes
    along. Light under `floor` σ of the original noise is cut away (soft
    threshold). Returns the cutouts and the master each came from."""
    out, source = [], []
    r = radius
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1].astype(np.float32)
    rr = np.sqrt(yy * yy + xx * xx)
    ring = (rr >= 0.85 * r) & (rr <= r)
    sector = ((np.arctan2(yy, xx) + math.pi) / (2 * math.pi) * 8).astype(int) % 8
    taper = np.clip((r - rr) / (0.25 * r), 0, 1)
    taper = (0.5 - 0.5 * np.cos(math.pi * taper)).astype(np.float32)
    A = np.stack([np.ones(ring.sum()), xx[ring], yy[ring]], 1)

    def cut_from(master):
        name, img, sky, sigma = master
        out = []
        h, w = img.shape
        # Local maxima (7 × 7) far above the sky, brightest first.
        mx = F.max_pool2d(torch.from_numpy(img)[None, None], 7, 1, 3)[0, 0].numpy()
        ys, xs = np.nonzero((img == mx) & (img > sky + min_peak * sigma))
        taken: list[tuple[int, int]] = []
        for i in np.argsort(-img[ys, xs]):
            y, x = int(ys[i]), int(xs[i])
            if y < r or x < r or y >= h - r or x >= w - r or any(abs(y - ty) <= r and abs(x - tx) <= r for ty, tx in taken):
                continue
            cut = img[y - r : y + r + 1, x - r : x + r + 1]
            v = cut[ring].astype(np.float64)
            keep = np.ones(len(v), bool)
            for _ in range(3):
                coef, *_ = np.linalg.lstsq(A[keep], v[keep], rcond=None)
                res = v - A @ coef
                s_ = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep]))) + 1e-12
                keep = np.abs(res) < 3 * s_
            med = [np.median(res[(sector[ring] == k) & keep]) for k in range(8) if ((sector[ring] == k) & keep).any()]
            if len(med) < 8 or max(med) - min(med) > 1.5 * sigma or math.hypot(coef[1], coef[2]) * 2 * r > 3 * sigma:
                continue
            plane = (coef[0] + coef[1] * xx + coef[2] * yy).astype(np.float32)
            if cut[r, r] - plane[r, r] < min_peak * sigma:
                continue
            out.append((np.maximum(cut - plane - floor * sigma, 0) * taper).astype(np.float32))
            taken.append((y, x))
            if len(taken) >= per_master:
                break
        return name, out

    todo = [m for m in clean if not any(e.lower() in m[0].lower() for e in exclude)]
    with ThreadPoolExecutor(8) as pool:
        for name, cuts in pool.map(cut_from, todo):
            print(f"  {name}: {len(cuts)} bright stars", flush=True)
            out += cuts
            source += [name] * len(cuts)
    return np.stack(out), source


# --------------------------------------------------------- compact nebulae


def blur(v: torch.Tensor, s: float) -> torch.Tensor:
    r = max(1, int(math.ceil(3 * s)))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=v.device) / s) ** 2)
    k = k / k.sum()
    v = F.pad(v[None, None], (r, r, r, r), mode="replicate")
    return F.conv2d(F.conv2d(v, k.view(1, 1, 1, -1)), k.view(1, 1, -1, 1))[0, 0]


def compact_nebula(side: int, fwhm: float, rng: random.Random, gen, device) -> torch.Tensor:
    """One small bright object that isn't a star, peak about 1, on a `side`²
    canvas: a ragged cloud, a shell or a soft cluster, 3 FWHM to 60 px in
    radius (a smaller one can't be told from a clipped star). It goes into input and target alike; without these the network
    takes everything small and bright for a star."""
    n = lambda *s: torch.randn(*s, device=device, generator=gen)
    R = math.exp(rng.uniform(math.log(3.0 * fwhm), math.log(max(60.0, 5.0 * fwhm))))
    cy, cx = rng.uniform(0, side), rng.uniform(0, side)
    yy, xx = torch.meshgrid(torch.arange(side, device=device) - cy, torch.arange(side, device=device) - cx, indexing="ij")
    a, q = rng.uniform(0, math.pi), rng.uniform(0.55, 1.0)
    u, v = xx * math.cos(a) + yy * math.sin(a), (yy * math.cos(a) - xx * math.sin(a)) / q
    rr = torch.hypot(u, v) / R
    kind = rng.random()
    if kind < 0.25:
        # A cluster or galaxy: soft all the way in, no star-sharp core.
        out = (1 + (rr / 0.6) ** 2) ** -rng.uniform(1.2, 3.0)
    else:
        th = torch.atan2(v, u)
        edge = 1 + sum(rng.uniform(0, 0.25) / k**0.5 * torch.cos(k * th + rng.uniform(0, 6.3)) for k in range(1, 6))
        out = torch.sigmoid((edge - rr) / math.exp(rng.uniform(math.log(0.04), math.log(0.35))))
        if kind < 0.5:
            out = out * (rng.uniform(0.1, 0.7) + (rr / edge).clamp(0, 1) ** rng.uniform(1.5, 5.0))
        # Clumps and filaments at several scales.
        tex = torch.zeros_like(out)
        for scale in (1.0, 0.5, 0.25, 0.12):
            m = max(3, int(side / max(scale * R, fwhm)) + 2)
            f = F.interpolate(n(1, 1, m, m), size=(side, side), mode="bicubic", align_corners=False)[0, 0]
            tex += scale**0.6 * (f if rng.random() < 0.6 else 1 - 2 * f.abs())
        out = out * torch.exp(rng.uniform(0.1, 0.7) * tex)
    out = blur(out, fwhm / 2.3548)
    return out / out.max().clamp(min=1e-6)


# ------------------------------------------------------------------ batches


class Maker:
    """Training batches, made on the GPU."""

    def __init__(self, bgs, stars, bright, bright_fwhm, bank, denoiser, args):
        self.bgs, self.stars, self.bright, self.bank, self.denoiser, self.a = bgs, stars, bright, bank, denoiser, args
        # For each cutout, those of about its size: one picture has one.
        w = np.log(np.array(bright_fwhm)) if len(bright) else np.zeros(0)
        self.bright_fwhm, self.alike = bright_fwhm, [np.nonzero(np.abs(w - v) < 0.12)[0] for v in w]

    def noise(self, rng: random.Random) -> torch.Tensor:
        """Real stack noise, σ = 1."""
        nz = torch.rot90(self.bank[rng.randrange(len(self.bank))], rng.randrange(4))
        return (nz.flip(1) if rng.random() < 0.5 else nz)[: self.a.crop, : self.a.crop]

    def scene(self, C: int, rng: random.Random, gen):
        """One star field for a `C`² patch, `f` times larger so that it can be
        shrunk: (master, f, stars, background, where the background counts,
        full scale, star FWHM)."""
        a = self.a
        g = rng.choice(self.bgs)
        f = rng.uniform(1.0, 2.2) if rng.random() < 0.6 else 1.0
        c = int(math.ceil(C * f)) + 1
        h, w = g.img.shape
        y, x = rng.randrange(h - c), rng.randrange(w - c)
        bg, use = g.img[y : y + c, x : x + c], g.use[y : y + c, x : x + c]
        # Stars per 128² px of the master, from sparse to crowded.
        count = int(rng.choice([rng.uniform(2, 15), rng.uniform(15, 60), rng.uniform(60, 160)]) * (c / 128) ** 2)
        size = math.exp(rng.uniform(math.log(2.4), math.log(8.0))) if a.one_size else None
        real = rng.randrange(len(self.bright)) if len(self.bright) and rng.random() < a.p_real else None
        if real is not None and a.one_size:
            size = self.bright_fwhm[real]
        st, fw = self.stars.paint(c, count, g.sigma, a.faint, 3000.0, a.over, gen, size)
        if rng.random() < a.p_nebula:
            bg = bg.clone()
            for _ in range(rng.randint(1, 3)):
                peak = g.sigma * math.exp(rng.uniform(math.log(5), math.log(3000)))
                bg += min(peak, 0.6) * compact_nebula(c, fw or g.fwhm, rng, gen, bg.device)
        full = 1.0
        if real is not None:
            # Some far brighter than any in the bank and cut off low, as
            # under a bright sky: wide flat discs with a halo.
            clipped = rng.random() < a.saturate
            if clipped:
                level = math.exp(rng.uniform(math.log(400), math.log(10000)))
                full = min(1.0, g.sky + g.sigma * level)
                # And the ones just bright enough to clip.
                st = st + self.stars.paint(c, rng.randint(1, 12), g.sigma, level, 8 * level, 15.0, gen, size)[0]
            for _ in range(rng.randint(1, 4)):
                s = torch.rot90(self.bright[int(rng.choice(self.alike[real]))], rng.randrange(4))
                s = s.flip(1) if rng.random() < 0.5 else s
                m = s.shape[0]
                cy, cx = rng.randrange(c) - m // 2, rng.randrange(c) - m // 2
                ya, xa, yb, xb = max(0, cy), max(0, cx), min(c, cy + m), min(c, cx + m)
                st[ya:yb, xa:xb] += (math.exp(rng.uniform(0, math.log(8))) if clipped else rng.uniform(0.3, 1.2)) * s[ya - cy : yb - cy, xa - cx : xb - cx]
        return g, f, st, bg, use, full, fw or g.fwhm

    @staticmethod
    def fit(t: torch.Tensor, f: float, C: int, rng: random.Random) -> torch.Tensor:
        """Planes [k, c, c] shrunk by `f` to `C`², turned and flipped at random."""
        t = F.adaptive_avg_pool2d(t[None], (C, C)) if f > 1.0 else t[None, :, :C, :C]
        t = t.flip(-1) if rng.random() < 0.5 else t
        return torch.rot90(t, rng.randrange(4), (-2, -1))[0]

    @torch.no_grad()
    def __call__(self, n: int, rng: random.Random, gen):
        a, C = self.a, self.a.crop
        xs, ys, us, sig, sky, fws = [], [], [], [], [], []
        for _ in range(n):
            g, f, st, bg, use, full, fw = self.scene(C, rng, gen)
            t = self.fit(torch.stack([torch.minimum(bg + st, bg.clamp(min=full)), bg, use.float()]), f, C, rng)
            s = g.sigma * rng.uniform(0.3, 1.5) / f
            nz = self.noise(rng) * s
            extra = 0.0
            if a.shot > 0 and rng.random() < a.shot:
                # The stars' own shot noise, which the starless picture
                # doesn't have: their light doubles the noise variance at
                # 15–150σ (background noise per frame, in electrons, times
                # the root of the number of frames).
                half = math.exp(rng.uniform(math.log(15), math.log(150)))
                extra = self.noise(rng) * s * ((t[0] - t[1]).clamp(min=0) / (half * s)).sqrt()
            xs.append(t[0] + nz + extra)
            ys.append(t[1] + nz)
            us.append(t[2] > 0.99)
            sig.append(s)
            sky.append(g.sky)
            fws.append(fw / f)
        x, y, u = torch.stack(xs), torch.stack(ys), torch.stack(us)
        sig, sky, fws = (torch.tensor(v, device=x.device, dtype=torch.float32)[:, None, None] for v in (sig, sky, fws))
        # Some as crux feeds them: already denoised, and told the noise left.
        k = sum(rng.random() < a.p_enhanced for _ in range(n))
        if k:
            amount = torch.tensor([rng.uniform(0.6, 1.0) for _ in range(k)], device=x.device)[:, None, None]
            both = torch.cat([x[:k], y[:k]])
            s2, b2, f2 = (v[:k].repeat(2, 1, 1) for v in (sig, sky, fws))
            v = torch.asinh((both - b2) / (K * s2))[:, None]
            with torch.autocast("cuda", enabled=x.is_cuda):
                o = self.denoiser(torch.cat([v, (f2 / FWHM_SCALE)[:, None].expand_as(v)], 1))[:, 0]
            d = b2 + K * s2 * torch.sinh(o.float())
            both = both - amount.repeat(2, 1, 1) * (both - d)
            x, y = torch.cat([both[:k], x[k:]]), torch.cat([both[k:], y[k:]])
            left = noise_t(both[k:])[:, None, None]
            sig = torch.cat([torch.minimum(torch.maximum(left, 0.08 * sig[:k]), sig[:k]), sig[k:]])
        xi, yt = (torch.asinh((v - sky) / (K * sig))[:, None] for v in (x, y))
        return torch.cat([xi, (fws / FWHM_SCALE)[:, None].expand_as(xi)], 1), yt, u[:, None]


def masked_l1(o: torch.Tensor, y: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    return ((o.float() - y).abs() * u).sum() / u.sum().clamp(min=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masters", type=Path, required=True)
    ap.add_argument("--fwhm", type=Path, help="JSON table of each master's FWHM as crux measures it (default: fwhm.json beside the masters folder)")
    ap.add_argument("--bundles", type=Path, nargs="+", required=True)
    ap.add_argument("--exclude", nargs="*", default=["NGC 6188", "QHY9"], help="bundles held out")
    ap.add_argument("--denoiser", type=Path, required=True)
    ap.add_argument("--corrector", type=Path, required=True)
    ap.add_argument("--teacher", type=Path, required=True, help="the star remover that makes the backgrounds")
    ap.add_argument("--init", type=Path, help="start from this checkpoint (fine-tune)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--iters", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--p-real", type=float, default=0.4, help="share of patches with real bright stars")
    ap.add_argument("--real-radius", type=int, default=64, help="real bright star cutout radius, px")
    ap.add_argument("--min-used", type=float, default=0.0, help="use only backgrounds with at least this share free of stars: in crowded fields blended faint stars escape `star_places`")
    ap.add_argument("--shot", type=float, default=0.9, help="share of patches whose stars carry their own shot noise")
    ap.add_argument("--one-size", action=argparse.BooleanOptionalAction, default=True, help="one star size per patch")
    ap.add_argument("--faint", type=float, default=1.0, help="faintest painted star's peak, noise σ (1σ shows once denoised)")
    ap.add_argument("--saturate", type=float, default=0.4, help="share of the patches with real bright stars where they are up to 8 times brighter and clipped")
    ap.add_argument("--p-nebula", type=float, default=0.4, help="share of patches with small nebulae and clusters that must stay")
    ap.add_argument("--p-enhanced", type=float, default=0.5, help="share of patches denoised first, as crux feeds them")
    ap.add_argument("--over", type=float, default=3.0, help="brighten a star stamp to at most this many times its own signal to noise")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    denoiser, corrector, teacher = (load_net(p, device) for p in (args.denoiser, args.corrector, args.teacher))
    print("backgrounds:", flush=True)
    tag = "+".join(p.parent.name for p in (args.denoiser, args.corrector, args.teacher))
    bgs, clean = load_backgrounds(args.masters, denoiser, corrector, teacher, args.out.parent / f"backgrounds_{tag}", device, args.fwhm or args.masters.parent / "fwhm.json")
    print("real bright stars:", flush=True)
    bright, bright_fwhm = [], []
    if args.p_real > 0:
        cuts, source = real_bright_bank(clean, args.exclude, radius=args.real_radius)
        bright = torch.from_numpy(cuts).to(device)
        bright_fwhm = [next(g.fwhm for g in bgs if g.name == s) for s in source]
        del cuts
    del clean
    if args.min_used > 0:
        bgs = [g for g in bgs if float(g.use.float().mean()) >= args.min_used]
        print(f"{len(bgs)} backgrounds at least {100 * args.min_used:.0f}% free of stars: " + ", ".join(g.name for g in bgs), flush=True)
    stars = Stars(args.bundles, args.exclude, denoiser, device)
    bank = torch.from_numpy(np.stack(noise_bank(args.bundles, args.exclude))).to(device)
    print(f"{len(bgs)} backgrounds, {len(stars)} star stamps ({stars.dropped} dropped), {len(bright)} real bright stars, {len(bank)} noise patches", flush=True)
    make = Maker(bgs, stars, bright, bright_fwhm, bank, denoiser, args)
    # The same validation batches for every seed.
    vgen = torch.Generator(device=device).manual_seed(999)
    vrng = random.Random(999)
    val = [make(args.batch, vrng, vgen) for _ in range(12)]
    net = UNet(base=args.base, depth=args.depth, inputs=2).to(device)
    if args.init:
        net.load_state_dict(torch.load(args.init, map_location=device)["model"])
        print(f"starting from {args.init}", flush=True)
    ema = Ema(net)
    print(f"U-Net depth {args.depth}, {parameters(net) / 1e6:.2f} M parameters", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.iters, pct_start=0.05)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    args.out.mkdir(parents=True, exist_ok=True)

    def validate():
        with torch.no_grad():
            return sum(masked_l1(ema.net(x), y, u).item() for x, y, u in val) / len(val)

    print(f"     0  val {validate():.4f} (input as is: {sum(masked_l1(x[:, :1], y, u).item() for x, y, u in val) / len(val):.4f})", flush=True)
    t0, run = time.time(), 0.0
    for it in range(1, args.iters + 1):
        x, y, u = make(args.batch, rng, gen)
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            o = net(x)
        loss = masked_l1(o, y, u)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        ema.update(net)
        if it % 50 == 0:
            run = 0.9 * run + 0.1 * loss.item() if run else loss.item()
        if it % 1000 == 0 or it == args.iters:
            print(f"{it:6d}  loss {run:.4f}  val {validate():.4f}  {time.time() - t0:.0f} s", flush=True)
            torch.save({"model": ema.net.state_dict(), "base": args.base, "depth": args.depth, "inputs": 2, "iter": it}, args.out / "model.pt")
    net = ema.net.cpu().eval()
    x = torch.zeros(1, 2, 64, 64)
    torch.onnx.export(net, x, args.out / "starless.onnx", input_names=["input"], output_names=["output"],
                      dynamic_axes={"input": {2: "h", 3: "w"}, "output": {2: "h", 3: "w"}}, opset_version=17, dynamo=False)
    meta = {"format": "crux-starless", "version": 1, "k": K, "fwhm_scale": FWHM_SCALE, "multiple": 2 ** args.depth * 2,
            "inputs": ["asinh((v - sky) / (k * noise))", "fwhm / fwhm_scale"],
            "backgrounds": [g.name for g in bgs], "parameters": parameters(net),
            **{k: v for k, v in vars(args).items() if isinstance(v, (int, float))}}
    (args.out / "starless.json").write_text(json.dumps(finite(meta), indent=1, allow_nan=False), encoding="utf-8")
    print("exported", args.out / "starless.onnx", flush=True)


if __name__ == "__main__":
    main()
