//! Plate solving a finished picture (the rendered XISF, or a JPEG), and the
//! FITS WCS text that carries the result to other software: a web gallery's
//! admin page, PixInsight, anything that reads `.wcs` cards.
//!
//! A stretched picture has no header to hint the solve, so the hint comes from
//! the masters it was made from (or the caller), and the scale is searched
//! around it: header focal lengths are often a few per cent out.

use crate::catalog::Catalog;
use crate::image::Image;
use crate::solve::{self, Hint, Solution};
use anyhow::{Context, Result};
use std::path::Path;

/// Read a picture as mono: JPEG through the `image` crate, anything else
/// through `read_image`. Row 0 is the top row either way, the same order the
/// render writes, so a solution applies to the JPEG and the XISF alike.
pub fn read_picture(path: &Path) -> Result<Image> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    if ext == "jpg" || ext == "jpeg" {
        let rgb = image::ImageReader::open(path)
            .with_context(|| format!("open {}", path.display()))?
            .with_guessed_format()?
            .decode()
            .with_context(|| format!("decode {}", path.display()))?
            .into_rgb8();
        let (w, h) = (rgb.width() as usize, rgb.height() as usize);
        let data = rgb.pixels().map(|p| (p[0] as f32 + p[1] as f32 + p[2] as f32) / (3.0 * 255.0)).collect();
        let mut img = Image::from_data(w, h, data);
        img.adu_scale = 255.0;
        return Ok(img);
    }
    crate::read_image(path)
}

/// A position hint from a master's header: RA/DEC (or OBJCTRA/OBJCTDEC) and
/// the pixel scale from the optics, or, for a mosaic master, which has
/// neither, its own WCS (CRVAL, CD).
pub fn hint_from_file(path: &Path) -> Option<Hint> {
    let meta = crate::meta::read_meta(path).ok()?;
    if let Some(h) = Hint::from_meta(&meta) {
        return Some(h);
    }
    let h = &meta.header;
    let (ra, dec) = (h.f64("CRVAL1")?, h.f64("CRVAL2")?);
    let (a, b, c, d) = (h.f64("CD1_1")?, h.f64("CD1_2").unwrap_or(0.0), h.f64("CD2_1").unwrap_or(0.0), h.f64("CD2_2")?);
    let scale = (a * d - b * c).abs().sqrt() * 3600.0;
    (scale > 0.0).then_some(Hint { ra, dec, scale, radius: 1.0, target: None })
}

/// Scale factors tried around a hint's scale, nearest first. The solver
/// accepts quads within ±8 % of the expected size, so 5 % steps leave no gap.
const NEAR_FACTORS: [f64; 7] = [1.0, 0.95, 1.05, 0.90, 1.10, 0.85, 1.15];

/// How to search the pixel scale.
#[derive(Debug, Clone, Copy)]
pub enum Scales {
    /// Around the hint's scale, ±15 %.
    Near,
    /// Every scale between these, arcseconds per pixel, for a picture with
    /// no known scale (slow: each step is a full solve attempt).
    Range(f64, f64),
}

/// Fewest matched stars for a picture's solution to be believed. A finished
/// picture has thousands of stars and true solutions match hundreds (295 to
/// 2,617 over nine of a gallery's pictures); the false ones a tangled
/// nebula can produce match about twenty, at the same scale and a plausible
/// rms. A wrong solve is worse than none: it labels the picture with
/// confidence.
pub const MIN_MATCHED: usize = 50;

/// Solve a picture. `hint.scale` is the scale of the picture as given, which
/// for a full-resolution render is the masters' scale; a picture that may have
/// been resized wants `Scales::Range`. `None` when nothing matched at least
/// `MIN_MATCHED` stars.
pub fn solve_picture(cat: &Catalog, img: &Image, hint: &Hint, scales: Scales) -> Result<Option<Solution>> {
    let det = {
        let bg = crate::background::Background::estimate(img, 64);
        // An 8-bit stretched picture clips star cores; that's no reason to
        // set them aside here, so nothing counts as saturated.
        crate::stars::detect(img, &bg, &crate::stars::DetectParams { max_measure: 4000, saturation: f32::INFINITY, ..Default::default() })
    };
    let (w, h) = (img.width as f64, img.height as f64);
    let candidates: Vec<f64> = match scales {
        Scales::Near => NEAR_FACTORS.iter().map(|f| hint.scale * f).collect(),
        Scales::Range(lo, hi) => {
            let mut v = Vec::new();
            let mut s = lo.max(0.05);
            while s <= hi {
                v.push(s);
                s *= 1.05;
            }
            v
        }
    };
    for scale in candidates {
        let try_hint = Hint { scale, ..hint.clone() };
        match solve::solve(cat, &det.stars, w, h, &try_hint)? {
            Some(sol) if sol.matched >= MIN_MATCHED => return Ok(Some(sol)),
            _ => {}
        }
    }
    Ok(None)
}

/// Solve a picture crux rendered, hinted by the masters it was made from:
/// around their scale first (a full-size render keeps it), then from 0.4 to
/// 4 times it. Returns the solution and the picture's size.
pub fn solve_render(picture: &Path, masters: &[&Path], cat: &Catalog) -> Result<(Solution, usize, usize)> {
    let hint = masters
        .iter()
        .find_map(|m| hint_from_file(m))
        .context("none of the masters has a position and pixel scale in its header to start the solve")?;
    let img = read_picture(picture)?;
    let sol = match solve_picture(cat, &img, &hint, Scales::Near)? {
        Some(s) => s,
        None => solve_picture(cat, &img, &hint, Scales::Range(hint.scale * 0.4, hint.scale * 4.0))?
            .with_context(|| format!("no confident plate solve (at least {MIN_MATCHED} stars matched)"))?,
    };
    Ok((sol, img.width, img.height))
}

/// The solution as standard FITS WCS cards for the picture as it's displayed.
///
/// FITS counts pixels from 1 with y running up from the bottom row; crux's
/// rows run down from the top (`Image`: row 0 is the first stored, the top of
/// a JPEG). So y is flipped here: CRPIX2 counts from the bottom and the CD
/// matrix's second column changes sign. (The mosaic masters' cards don't flip,
/// because there the first stored row *is* FITS row 1.) `name` goes in the
/// title line, for the reader's benefit only.
pub fn wcs_block(sol: &Solution, width: usize, height: usize, name: &str) -> String {
    let c = &sol.cd;
    let cards: [(&str, String, &str); 13] = [
        ("NAXIS1", width.to_string(), "picture width, pixels"),
        ("NAXIS2", height.to_string(), "picture height, pixels"),
        ("CTYPE1", "'RA---TAN'".into(), ""),
        ("CTYPE2", "'DEC--TAN'".into(), ""),
        ("CRVAL1", format!("{:.9}", sol.ra), "RA at CRPIX, degrees"),
        ("CRVAL2", format!("{:.9}", sol.dec), "Dec at CRPIX, degrees"),
        ("CRPIX1", format!("{:.3}", sol.cx + 1.0), ""),
        ("CRPIX2", format!("{:.3}", height as f64 - sol.cy), "FITS rows count up from the bottom"),
        ("CD1_1", format!("{:.12E}", c[0]), ""),
        ("CD1_2", format!("{:.12E}", -c[1]), ""),
        ("CD2_1", format!("{:.12E}", c[2]), ""),
        ("CD2_2", format!("{:.12E}", -c[3]), ""),
        ("STARS", sol.matched.to_string(), "stars matched"),
    ];
    let mut out = format!("CRUX-SOLVE 1 / {name}\n");
    for (k, v, comment) in cards {
        let mut line = format!("{k:<8}= {v:>20}");
        if !comment.is_empty() {
            line.push_str(" / ");
            line.push_str(comment);
        }
        out.push_str(&line);
        out.push('\n');
    }
    out.push_str(&format!("{:<8}= {:>20.2} / arcseconds\n", "RMS", sol.rms));
    out
}

/// One line for people: centre, scale, rotation, stars. "Mirrored" is as the
/// picture is seen: `Solution::mirrored` is in FITS terms (y up), and a
/// picture's rows run down, so a normal picture has it set.
pub fn describe(sol: &Solution) -> String {
    // Rounded once, in the last unit shown, so 59.96 s carries into the minute.
    let tenths = (sol.ra.rem_euclid(360.0) / 15.0 * 36000.0).round() as u64 % (24 * 36000);
    let (rh, rm, rs) = (tenths / 36000, tenths / 600 % 60, (tenths % 600) as f64 / 10.0);
    let secs = (sol.dec.abs() * 3600.0).round() as u64;
    let (dd, dm, ds) = (secs / 3600, secs / 60 % 60, secs % 60);
    let sign = if sol.dec < 0.0 { '−' } else { '+' };
    format!(
        "RA {rh:02}h{rm:02}m{rs:04.1}s  Dec {sign}{dd:02}°{dm:02}′{ds:02}″  {:.3}″/px  rotation {:.1}°{}  {} stars, rms {:.2}″",
        sol.scale,
        sol.rotation,
        if sol.mirrored { "" } else { " mirrored" },
        sol.matched,
        sol.rms
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cards(block: &str) -> std::collections::HashMap<String, f64> {
        block
            .lines()
            .filter_map(|l| {
                let (k, rest) = l.split_once('=')?;
                let v = rest.split('/').next()?.trim().trim_matches('\'');
                Some((k.trim().to_string(), v.parse::<f64>().ok()?))
            })
            .collect()
    }

    /// The block, read as plain FITS (y up from the bottom row), must put
    /// every pixel where the solution does.
    #[test]
    fn wcs_block_is_fits_for_the_displayed_picture() {
        let (w, h) = (3000usize, 2000usize);
        let s = 1.5 / 3600.0;
        let (sn, cs) = 0.3f64.sin_cos();
        let sol = Solution {
            ra: 83.8,
            dec: -5.4,
            scale: 1.5,
            rotation: 0.0,
            mirrored: false,
            cd: [-s * cs, s * sn, s * sn, s * cs],
            cx: w as f64 / 2.0,
            cy: h as f64 / 2.0,
            matched: 100,
            rms: 0.4,
            offset_arcmin: None,
            target_offset_arcmin: None,
            version: solve::SOLVE_VERSION,
        };
        let k = cards(&wcs_block(&sol, w, h, "test.jpg"));
        assert_eq!(k["NAXIS1"], 3000.0);
        for (x, y) in [(0.0, 0.0), (2999.0, 0.0), (0.0, 1999.0), (1234.0, 567.0)] {
            // FITS pixel of crux pixel (x, y): 1-based, y from the bottom.
            let (fx, fy) = (x + 1.0, h as f64 - y);
            let (dx, dy) = (fx - k["CRPIX1"], fy - k["CRPIX2"]);
            let xi = k["CD1_1"] * dx + k["CD1_2"] * dy;
            let eta = k["CD2_1"] * dx + k["CD2_2"] * dy;
            let fits = crate::catalog::deproject(k["CRVAL1"], k["CRVAL2"], xi, eta);
            let crux = sol.pixel_to_sky(x, y);
            let sep = crate::catalog::separation(fits.0, fits.1, crux.0, crux.1) * 3600.0;
            assert!(sep < 0.01, "pixel ({x}, {y}) is {sep}″ off");
        }
    }

    #[test]
    fn describe_reads_like_coordinates() {
        let mut sol = Solution { ra: 83.822083, dec: -5.391111, scale: 1.6, rotation: 12.34, mirrored: true, cd: [0.0; 4], cx: 0.0, cy: 0.0, matched: 9, rms: 0.5, offset_arcmin: None, target_offset_arcmin: None, version: 1 };
        let s = describe(&sol);
        assert!(s.starts_with("RA 05h35m17.3s  Dec −05°23′28″"), "{s}");
        assert!(!s.contains("mirrored"), "{s}");
        sol.dec = -47.483333; // 28′ 59.9988″: rounds up to 29′, not to "28′60″"
        assert!(describe(&sol).contains("Dec −47°29′00″"), "{}", describe(&sol));
        sol.mirrored = false;
        assert!(describe(&sol).contains("12.3° mirrored"));
    }
}
