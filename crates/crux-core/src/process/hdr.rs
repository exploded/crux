//! Short exposures of a field whose brightest parts are burnt out in the
//! long ones (M 42's core: 5× full scale in 300 s subs, unclipped in 10 s).
//!
//! The short subs are stacked on their own (in one stack with the long ones,
//! rejection throws the few short values out exactly where they matter).
//! Their master is then scaled onto the long one and takes its place where
//! the long subs are clipped, and nowhere else: everywhere else the long
//! subs have far less noise.
//!
//! - **Scale:** `long = (short − s0) / ratio + l0`, the ratio measured on
//!   the nebula itself, in brightness bands up to the clip level. It must
//!   be the same in every band: subs through passing cloud, or a mismatch
//!   in calibration, show as a ratio that changes with brightness, and then
//!   nothing is merged.
//! - **Where:** clipped areas of at least [`MIN_AREA`] pixels, feathered
//!   outwards. Single clipped stars are left alone: the two sets rarely
//!   have the same seeing, so a swapped core would sit in a ring.
//! - **Headroom:** the result is brighter than full scale, so the whole
//!   master is divided to fit it under 1 (`combine::Report::headroom`).

use crate::image::Image;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Subs at most this fraction of the main exposure are short.
pub const SHORT_RATIO: f64 = 0.25;
/// Smallest clipped area worth replacing, pixels.
pub const MIN_AREA: usize = 3000;
/// Long pixels this close to a clipped area are replaced in full (the
/// resampling kernel's reach and a little more), then faded out over
/// [`FEATHER`].
const MARGIN: f32 = 6.0;
const FEATHER: f32 = 16.0;
/// The ratio may differ this much between brightness bands, and scatter
/// this much within the bright ones.
const MAX_DRIFT: f64 = 0.05;
const MAX_SCATTER: f64 = 0.10;
/// Blocks of this many pixels are compared.
const BLOCK: usize = 4;
/// This many of the brightest pixels may stay clipped: the cores of the
/// few brightest stars, clipped even in the short subs. Making room for
/// them would push the sky towards zero.
const SPARE: usize = 500;
/// Where the brightest merged pixels go.
const TOP: f32 = 0.98;

/// What became of one short exposure.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ShortReport {
    /// Seconds per sub.
    pub exptime: f64,
    pub frames: usize,
    /// The subs' file names (for the exposure summary).
    pub names: Vec<String>,
    /// Their own master.
    pub out: PathBuf,
    pub merged: bool,
    /// Why they weren't merged.
    pub why: String,
    /// Short ÷ long signal, and its largest drift between brightness bands.
    pub ratio: f64,
    pub drift: f64,
    /// Pixels replaced (weight over one half).
    pub pixels: usize,
}

impl ShortReport {
    /// One plain line: "10 s × 8 fill the burnt-out core (74,144 pixels)".
    pub fn line(&self) -> String {
        let what = format!("{} × {}", crate::group::fmt_exp(self.exptime), self.frames);
        if self.merged {
            format!("{what} replace the burnt-out part ({} pixels)", thousands(self.pixels))
        } else {
            format!("{what} not used: {}", self.why)
        }
    }
}

fn thousands(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// For each (key, exposure) light: its short exposure's shared value, or
/// None when it belongs to its key's main stack. The main exposure is the
/// one with the most time in total.
pub fn tiers(lights: &[(String, f64)]) -> Vec<Option<f64>> {
    let mut out = vec![None; lights.len()];
    let mut keys: Vec<&String> = lights.iter().map(|l| &l.0).collect();
    keys.sort();
    keys.dedup();
    for key in keys {
        let ids: Vec<usize> = (0..lights.len()).filter(|&i| &lights[i].0 == key && lights[i].1 > 0.0).collect();
        let shared = crate::group::exposure_clusters(ids.iter().map(|&i| lights[i].1).collect(), 0.005);
        let of = |e: f64| shared.iter().find(|s| s.0 == e).map_or(e, |s| s.1);
        let mut time: Vec<(f64, f64)> = Vec::new();
        for &i in &ids {
            let e = of(lights[i].1);
            match time.iter_mut().find(|t| t.0 == e) {
                Some(t) => t.1 += lights[i].1,
                None => time.push((e, lights[i].1)),
            }
        }
        let Some(main) = time.iter().max_by(|a, b| a.1.total_cmp(&b.1).then(a.0.total_cmp(&b.0))).map(|t| t.0) else { continue };
        for &i in &ids {
            let e = of(lights[i].1);
            if e <= main * SHORT_RATIO {
                out[i] = Some(e);
            }
        }
    }
    out
}

/// The large areas of a mask: connected groups (looked at in 4 px blocks,
/// so a few unclipped pixels don't split one) with at least `min` marked
/// pixels. None when there are none.
pub fn large_areas(mask: &[bool], w: usize, h: usize, min: usize) -> Option<Vec<bool>> {
    let (bw, bh) = (w.div_ceil(BLOCK), h.div_ceil(BLOCK));
    let mut count = vec![0u32; bw * bh];
    for y in 0..h {
        for (x, m) in mask[y * w..(y + 1) * w].iter().enumerate() {
            count[y / BLOCK * bw + x / BLOCK] += *m as u32;
        }
    }
    let mut keep = vec![false; bw * bh];
    let mut seen = vec![false; bw * bh];
    let mut stack = Vec::new();
    for s in 0..bw * bh {
        if seen[s] || count[s] == 0 {
            continue;
        }
        seen[s] = true;
        stack.push(s);
        let (mut all, mut n) = (Vec::new(), 0usize);
        while let Some(b) = stack.pop() {
            all.push(b);
            n += count[b] as usize;
            let (x, y) = (b % bw, b / bw);
            for yy in y.saturating_sub(1)..(y + 2).min(bh) {
                for xx in x.saturating_sub(1)..(x + 2).min(bw) {
                    let k = yy * bw + xx;
                    if !seen[k] && count[k] > 0 {
                        seen[k] = true;
                        stack.push(k);
                    }
                }
            }
        }
        if n >= min {
            all.into_iter().for_each(|b| keep[b] = true);
        }
    }
    keep.iter().any(|k| *k).then(|| (0..w * h).map(|i| mask[i] && keep[i / w / BLOCK * bw + i % w / BLOCK]).collect())
}

/// 1 in and just around the marked pixels, fading to 0 outside.
pub fn soft_mask(mask: &[bool], w: usize, h: usize) -> Vec<f32> {
    const D: f32 = std::f32::consts::SQRT_2;
    let reach = MARGIN + FEATHER;
    let mut d: Vec<f32> = mask.iter().map(|m| if *m { 0.0 } else { reach }).collect();
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let mut v = d[i];
            if x > 0 {
                v = v.min(d[i - 1] + 1.0);
            }
            if y > 0 {
                v = v.min(d[i - w] + 1.0);
                if x > 0 {
                    v = v.min(d[i - w - 1] + D);
                }
                if x + 1 < w {
                    v = v.min(d[i - w + 1] + D);
                }
            }
            d[i] = v;
        }
    }
    for y in (0..h).rev() {
        for x in (0..w).rev() {
            let i = y * w + x;
            let mut v = d[i];
            if x + 1 < w {
                v = v.min(d[i + 1] + 1.0);
            }
            if y + 1 < h {
                v = v.min(d[i + w] + 1.0);
                if x + 1 < w {
                    v = v.min(d[i + w + 1] + D);
                }
                if x > 0 {
                    v = v.min(d[i + w - 1] + D);
                }
            }
            d[i] = v;
        }
    }
    d.iter_mut().for_each(|v| {
        let t = ((reach - *v) / FEATHER).clamp(0.0, 1.0);
        *v = t * t * (3.0 - 2.0 * t);
    });
    d
}

/// How the short master maps onto the long one.
#[derive(Debug, Clone, Copy)]
pub struct Fit {
    pub ratio: f64,
    pub drift: f64,
    pub short0: f64,
    pub long0: f64,
}

/// Compare the two masters where the long one isn't clipped. `clip` is the
/// long master's level from which its frames may be clipped. The error says
/// in plain words why they can't be merged.
pub fn fit(long: &Image, short: &Image, clipped: &[bool], clip: f64) -> Result<Fit, String> {
    let (w, h) = (long.width, long.height);
    let (bw, bh) = (w / BLOCK, h / BLOCK);
    // Blocks clear of anything clipped, as (long, short).
    let dirty: Vec<bool> = (0..bw * bh)
        .map(|b| {
            let (bx, by) = (b % bw * BLOCK, b / bw * BLOCK);
            (by..by + BLOCK).any(|y| clipped[y * w + bx..y * w + bx + BLOCK].iter().any(|c| *c))
        })
        .collect();
    let mut pts: Vec<(f64, f64)> = Vec::new();
    for by in 0..bh {
        for bx in 0..bw {
            let near = (by.saturating_sub(2)..(by + 3).min(bh)).any(|y| (bx.saturating_sub(2)..(bx + 3).min(bw)).any(|x| dirty[y * bw + x]));
            if near {
                continue;
            }
            let (mut a, mut b, mut ok) = (0f64, 0f64, true);
            for y in by * BLOCK..(by + 1) * BLOCK {
                for x in bx * BLOCK..(bx + 1) * BLOCK {
                    let (l, s) = (long.data[y * w + x], short.data[y * w + x]);
                    ok &= l > 0.0 && s > 0.0;
                    a += l as f64;
                    b += s as f64;
                }
            }
            if ok {
                let n = (BLOCK * BLOCK) as f64;
                pts.push((a / n, b / n));
            }
        }
    }
    if pts.len() < 500 {
        return Err("they hardly overlap the long subs".into());
    }
    let long0 = crate::stats::median_f64(&pts.iter().map(|p| p.0).collect::<Vec<_>>()).unwrap_or(0.0);
    let short0 = crate::stats::median_f64(&pts.iter().map(|p| p.1).collect::<Vec<_>>()).unwrap_or(0.0);
    let range = clip - long0;
    // Bands of a factor of two below the clip level; the ratio at the clip
    // level (the top two) is what the join needs.
    let band = |lo: f64, hi: f64| -> Option<(f64, f64)> {
        let r: Vec<f64> = pts.iter().filter(|p| p.0 - long0 >= lo * range && p.0 - long0 < hi * range).map(|p| (p.1 - short0) / (p.0 - long0)).collect();
        if r.len() < 50 {
            return None;
        }
        let m = crate::stats::median_f64(&r)?;
        let dev = crate::stats::median_f64(&r.iter().map(|v| (v - m).abs()).collect::<Vec<_>>())?;
        Some((m, 1.4826 * dev))
    };
    let Some((ratio, scatter)) = band(0.25, 1.0).filter(|b| b.0 > 0.0) else {
        return Err("too little bright nebula around the burnt-out part to match them on".into());
    };
    let drift = [(0.0625, 0.125), (0.125, 0.25), (0.25, 0.5), (0.5, 1.0)].iter().filter_map(|&(a, b)| band(a, b)).map(|(m, _)| (m / ratio - 1.0).abs()).fold(0.0, f64::max);
    if drift > MAX_DRIFT || scatter > MAX_SCATTER * ratio {
        return Err(format!("they don't match the long subs (the ratio changes by {:.0}%, scatter {:.0}%): probably cloud", drift * 100.0, scatter / ratio * 100.0));
    }
    Ok(Fit { ratio, drift, short0, long0 })
}

/// Put the short master in the long one's burnt-out areas. `clipped` marks
/// the long master's clipped pixels; with a further, shorter exposure to
/// come it's updated to those still clipped. `short_clipped` marks the
/// short master's. Nothing changes on an error.
pub fn merge(long: &mut Image, clipped: &mut [bool], clip: f64, short: &Image, short_clipped: &[bool]) -> Result<(Fit, usize), String> {
    let (w, h) = (long.width, long.height);
    if (short.width, short.height) != (w, h) {
        return Err("a different size".into());
    }
    let Some(area) = large_areas(clipped, w, h, MIN_AREA) else {
        return Err("the long subs aren't burnt out anywhere but in single stars".into());
    };
    let f = fit(long, short, clipped, clip)?;
    let weight = soft_mask(&area, w, h);
    let mut n = 0;
    for i in 0..w * h {
        let (k, s) = (weight[i], short.data[i]);
        if k <= 0.0 || s <= 0.0 || long.data[i] <= 0.0 {
            continue;
        }
        let v = (s as f64 - f.short0) / f.ratio + f.long0;
        long.data[i] += k * (v as f32 - long.data[i]);
        if k > 0.5 {
            n += 1;
        }
        if area[i] {
            clipped[i] = short_clipped[i];
        }
    }
    Ok((f, n))
}

/// Divide so that all but the [`SPARE`] brightest pixels fit under 1 (never
/// multiplies). Returns the divisor.
pub fn make_room(data: &mut [f32]) -> f64 {
    let mut over: Vec<f32> = data.iter().copied().filter(|v| *v > TOP).collect();
    let div = if over.len() <= SPARE { 1.0 } else { *over.select_nth_unstable_by(SPARE, |a, b| b.total_cmp(a)).1 / TOP };
    data.iter_mut().for_each(|v| {
        if *v > 0.0 {
            *v = (*v / div).clamp(super::combine::MIN_DATA, 1.0);
        }
    });
    div as f64
}

/// The long master's level at which the short subs clip.
pub fn next_clip(f: &Fit, short_clip: f64) -> f64 {
    (short_clip - f.short0) / f.ratio + f.long0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::Rng;

    const W: usize = 400;
    const H: usize = 300;

    /// A nebula five times brighter than full scale, in long units.
    fn truth(x: usize, y: usize) -> f64 {
        let d2 = (x as f64 - 200.0).powi(2) + (y as f64 - 150.0).powi(2);
        0.005 + 5.0 * (-d2 / (2.0 * 40.0f64.powi(2))).exp() * (1.0 + 0.05 * ((x + y) as f64 / 9.0).sin())
    }

    /// A long master (clipped), its mask, and a short one 1/30 as bright
    /// whose ratio follows `ratio(signal)`.
    fn pair(ratio: impl Fn(f64) -> f64) -> (Image, Vec<bool>, Image) {
        let mut rng = Rng::new(3);
        let (mut long, mut short, mut mask) = (Image::new(W, H), Image::new(W, H), vec![false; W * H]);
        for i in 0..W * H {
            let t = truth(i % W, i / W);
            let l = t + 0.0003 * rng.gauss();
            long.data[i] = l.min(1.0) as f32;
            mask[i] = l >= 0.75;
            short.data[i] = (0.001 + t * ratio(t) / 30.0 + 0.00005 * rng.gauss()) as f32;
        }
        (long, mask, short)
    }

    #[test]
    fn a_burnt_out_core_is_recovered() {
        let (mut long, mut mask, short) = pair(|_| 1.0);
        let before = long.clone();
        let (f, n) = merge(&mut long, &mut mask, 0.75, &short, &vec![false; W * H]).unwrap();
        assert!((f.ratio * 30.0 - 1.0).abs() < 0.01 && n > MIN_AREA, "{f:?} {n}");
        assert!(!mask.iter().any(|m| *m), "nothing left clipped");
        for i in 0..W * H {
            let t = truth(i % W, i / W);
            if t > 0.3 {
                assert!((long.data[i] as f64 / t - 1.0).abs() < 0.03, "{} for {t}", long.data[i]);
            } else if t < 0.1 {
                assert_eq!(long.data[i], before.data[i], "the sky keeps the long subs");
            }
        }
        // Then it fits under 1, scaled as a whole.
        let sky = long.data[0];
        let d = make_room(&mut long.data);
        assert!(d > 4.5 && d < 5.5, "{d}");
        assert!(long.data.iter().all(|v| *v > 0.0 && *v <= 1.0));
        assert!((long.data[0] * d as f32 / sky - 1.0).abs() < 1e-4);
    }

    #[test]
    fn a_short_stack_that_disagrees_is_refused() {
        // Cloud: the ratio falls as the nebula brightens.
        let (mut long, mut mask, short) = pair(|t| 1.0 - 0.5 * t.min(1.0));
        let before = long.clone();
        let e = merge(&mut long, &mut mask, 0.75, &short, &vec![false; W * H]).unwrap_err();
        assert!(e.contains("don't match"), "{e}");
        assert_eq!(long.data, before.data);
    }

    #[test]
    fn single_clipped_stars_are_left_alone() {
        let (mut long, _, short) = pair(|_| 1.0);
        let mut mask: Vec<bool> = (0..W * H).map(|i| (i % W) % 100 < 20 && (i / W) % 100 < 20).collect();
        assert!(merge(&mut long, &mut mask, 0.75, &short, &vec![false; W * H]).is_err());
    }

    #[test]
    fn short_exposures_are_told_by_total_time() {
        let l = |f: &str, e: f64, n: usize| vec![(f.to_string(), e); n];
        // Ten-second subs beside 300 s ones; another filter's 60 s subs are
        // its main exposure; 240 s beside 300 s stacks together.
        let v = [l("H", 300.0, 7), l("H", 10.0, 10), l("L", 60.0, 5), l("O", 300.0, 4), l("O", 240.0, 4), l("O", 30.0, 3), l("O", 2.0, 3)].concat();
        let t = tiers(&v);
        assert!(t[..7].iter().all(Option::is_none) && t[7..17].iter().all(|e| *e == Some(10.0)) && t[17..30].iter().all(Option::is_none));
        assert!(t[30..33].iter().all(|e| *e == Some(30.0)) && t[33..].iter().all(|e| *e == Some(2.0)));
    }
}
