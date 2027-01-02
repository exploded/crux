//! Short exposures beside long ones: a nebula five times brighter than full
//! scale in the long subs, from raw frames to the integrated master.

use crux_core::cache::Cache;
use crux_core::header::Header;
use crux_core::process::job;
use crux_core::synth::{render, Params};
use crux_core::{fits, pipeline, Config};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

const W: usize = 900;
const H: usize = 600;

struct Tmp(PathBuf);
impl Drop for Tmp {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).ok();
    }
}

/// The nebula in a 300 s sub, in units of full scale.
fn nebula(x: usize, y: usize) -> f64 {
    let d2 = (x as f64 - 300.0).powi(2) + (y as f64 - 300.0).powi(2);
    5.0 * (-d2 / (2.0 * 45.0f64.powi(2))).exp()
}

/// One sub of `secs` seconds, the same sky scaled by its exposure. `haze`
/// dims the nebula but not the stars: what a short stack must not do.
fn sub(dir: &Path, n: usize, secs: f64, haze: f64) {
    let k = secs / 300.0;
    let base = Params::default();
    let p = Params { width: W, height: H, n_stars: 350, transparency: k, sky_adu: base.sky_adu * k, noise_adu: base.noise_adu * (0.3 + 0.7 * k), noise_seed: 50 + n as u64, ..base };
    let (mut img, _) = render(&p);
    for (i, v) in img.data.iter_mut().enumerate() {
        let t = nebula(i % W, i / W);
        *v = (*v as f64 + k * t * (1.0 - haze * t.min(1.0))).min(1.0) as f32;
    }
    let mut h = Header::default();
    let time = format!("2026-11-20T22:{n:02}:00");
    for (key, v) in [("IMAGETYP", "LIGHT".to_string()), ("EXPTIME", format!("{secs:.1}")), ("FILTER", "H".into()), ("GAIN", "100".into()), ("OFFSET", "50".into()), ("OBJECT", "Test Field".into()), ("DATE-LOC", time)] {
        h.push(key, v, "");
    }
    let path = dir.join(format!("LIGHT/2026-11-20_22-{n:02}-00_H_-10.00_{secs:.2}s_{n:04}.fits"));
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    fits::write_image(&path, &img, 16, &h).unwrap();
}

fn process(name: &str, haze: f64, shorts: bool) -> (Tmp, job::Plan, crux_core::process::combine::Report) {
    let t = Tmp(std::env::temp_dir().join(format!("crux-short-{name}-{}", std::process::id())));
    let d = t.0.join("data/Test");
    // Short subs first, and sharper in no way: only their length keeps them
    // from being the reference.
    for n in 0..5 {
        sub(&d, n, 10.0, haze);
    }
    for n in 5..10 {
        sub(&d, n, 300.0, 0.0);
    }
    let mut cfg = Config::default();
    cfg.library.use_folder(&t.0.join("library")); // never the real one
    cfg.library.search = vec![t.0.join("data")];
    cfg.process.workspace = t.0.join("work");
    cfg.process.short_exposures = shorts;
    let tr = pipeline::run(&d, &cfg, &mut Cache::disabled(), true, &|_, _, _| {});
    let plan = job::plan(&tr, &d, None, &job::Settings::from_config(&cfg), None, None).unwrap();
    let rep = job::run(&plan, &|_| {}, &AtomicBool::new(false)).unwrap();
    assert_eq!((rep.failed, rep.integration_failed), (0, 0));
    let r = job::load_integrations(&plan.out).into_values().next().unwrap();
    (t, plan, r)
}

#[test]
fn short_subs_fill_the_burnt_out_core() {
    let (_t, plan, r) = process("merge", 0.0, true);
    let st = &plan.stacks[0];
    assert_eq!((plan.stacks.len(), st.lights.len(), st.shorts.len(), st.shorts[0].lights.len()), (1, 5, 1, 5));
    let f = &plan.fields[st.field];
    assert!(f.reference_path.to_string_lossy().contains("300.00s"), "{}", f.reference_path.display());
    assert_eq!(f.lights[st.lights[st.reference]].exptime, 300.0);
    assert!(r.frames.iter().all(|f| f.exptime == 300.0));
    assert!(r.merged(), "{:?}", r.shorts);
    assert!((r.shorts[0].ratio * 30.0 - 1.0).abs() < 0.03, "{:?}", r.shorts);
    assert!(r.shorts[0].out.is_file());
    // The core's shape, from the master in the long subs' units.
    let m = crux_core::read_image(&r.out).unwrap();
    let at = |x: usize, y: usize| m.get(x, y) as f64 * r.headroom;
    let sky = at(700, 100);
    for (x, y) in [(300, 300), (320, 300), (300, 340), (360, 300), (300, 220)] {
        let (got, want) = (at(x, y) - sky, nebula(x, y));
        assert!((got / want - 1.0).abs() < 0.03, "{got} for {want} at {x},{y}");
    }
    assert!(m.data.iter().all(|v| *v <= 1.0));
    // Nothing to do a second time.
    let p = job::pending(&plan);
    assert_eq!((p.lights, p.stacks), (0, 0));
}

#[test]
fn short_subs_that_disagree_are_left_out_and_say_why() {
    let (_t, _, r) = process("haze", 0.5, true);
    assert!(!r.merged() && r.headroom == 1.0);
    assert!(r.shorts[0].line().contains("not used: "), "{}", r.shorts[0].line());
}

#[test]
fn switched_off_the_short_subs_stay_out() {
    let (_t, plan, r) = process("off", 0.0, false);
    assert!(plan.stacks[0].shorts.is_empty() && r.shorts.is_empty());
    assert!(plan.fields[0].lights.iter().all(|l| l.exptime == 300.0));
}
