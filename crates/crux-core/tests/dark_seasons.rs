//! Darks are picked by date as well as by exposure: lights a year apart in
//! one folder each get the dark of their own season.

use crux_core::cache::Cache;
use crux_core::decisions::{offset_key_of, Decisions};
use crux_core::fingerprint;
use crux_core::group::{self, season_of, seasons, Grouping};
use crux_core::header::Header;
use crux_core::process::job;
use crux_core::{fits, scan, Config, FrameType, Image};
use chrono::NaiveDate;
use std::path::{Path, PathBuf};

const W: usize = 200;
const H: usize = 150;

struct Tmp(PathBuf);
impl Drop for Tmp {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).ok();
    }
}

fn tmp(name: &str) -> Tmp {
    Tmp(std::env::temp_dir().join(format!("crux-seasons-{name}-{}", std::process::id())))
}

/// No library but the scratch folder's: never read the real one.
fn config(d: &Path) -> Config {
    let mut cfg = Config::default();
    cfg.library.use_folder(&d.join("library"));
    cfg.library.search = vec![d.join("data")];
    cfg.process.workspace = d.join("work");
    cfg
}

fn day(s: &str) -> NaiveDate {
    s.parse().unwrap()
}

/// A noisy frame with `hot` one-pixel spikes; the first ones are shared.
fn frame(dir: &Path, rel: &str, kind: &str, loc: &str, seed: u64, hot: usize) {
    let p = dir.join(rel);
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    let mut rng = crux_core::synth::Rng::new(seed);
    let mut d: Vec<f32> = (0..W * H).map(|_| (500.0 + 5.0 * rng.gauss() as f32) / 65535.0).collect();
    for k in 0..hot {
        d[1000 + k * 47] += 900.0 / 65535.0;
    }
    let mut img = Image::from_data(W, H, d);
    img.adu_scale = 65535.0;
    let mut h = Header::default();
    for (k, v) in [("IMAGETYP", kind), ("EXPTIME", "300.0"), ("GAIN", "100"), ("OFFSET", "50"), ("XBINNING", "1"), ("SET-TEMP", "-10.0"), ("CCD-TEMP", "-10.0"), ("DATE-LOC", loc)] {
        h.push(k, v, "");
    }
    if kind == "LIGHT" {
        h.push("FILTER", "H", "");
        // A panel per season: starless lights can't register to each other,
        // but each panel's reference still needs its calibration.
        h.push("OBJECT", if loc.starts_with("2026-01") { "M 42 Panel 1" } else { "M 42 Panel 2" }, "");
    }
    fits::write_image(&p, &img, 16, &h).unwrap();
}

/// The sensor had 150 hot pixels in January and 500 by September.
const JAN: usize = 150;
const SEP: usize = 500;

fn lights(dir: &Path) {
    for k in 0..3 {
        frame(dir, &format!("LIGHT/2026-01-24_22-0{k}-00_H_-10.00_300.00s_000{k}.fits"), "LIGHT", &format!("2026-01-24T22:0{k}:00"), 10 + k, JAN);
        frame(dir, &format!("LIGHT/2026-12-28_22-0{k}-00_H_-10.00_300.00s_000{k}.fits"), "LIGHT", &format!("2026-12-28T22:0{k}:00"), 20 + k, SEP);
    }
}

fn darks(dir: &Path, n: u64, date: &str, hot: usize) {
    for k in 0..n {
        frame(dir, &format!("DARK/DARK_{date}_20-0{k}-00_-10.00_300.00s_000{k}.fits"), "DARK", &format!("{date}T20:0{k}:00"), 100 + k + hot as u64, hot);
    }
}

fn grouped(dir: &Path, cfg: &Config) -> (Vec<scan::Frame>, Grouping) {
    let r = scan::scan(dir, cfg, &mut Cache::disabled(), &|_, _| {});
    assert!(r.errors.is_empty(), "{:?}", r.errors);
    let g = group::build(&r.frames, cfg);
    (r.frames, g)
}

/// The dark each night's lights are matched to, and whether it's far away.
fn dark_for(g: &Grouping, night: &str) -> (Option<String>, bool) {
    let c = g.light_calibration.iter().find(|c| g.groups[c.group].night == Some(day(night))).unwrap();
    (c.darks.first().map(|&d| g.groups[d].night.unwrap().to_string()), c.dark_far)
}

#[test]
fn nights_split_into_seasons() {
    let s = seasons(vec![day("2026-12-28"), day("2026-01-26"), day("2026-01-24"), day("2026-05-24"), day("2026-05-25")], 120);
    // 24 May is exactly 120 days after 24 January; the 25th starts a season.
    assert_eq!(s, vec![(day("2026-01-24"), day("2026-05-24")), (day("2026-05-25"), day("2026-05-25")), (day("2026-12-28"), day("2026-12-28"))]);
    assert_eq!(season_of(&s, Some(day("2026-02-10"))), Some(s[0]));
    assert_eq!(season_of(&s, Some(day("2026-08-01"))), None);
    assert_eq!(season_of(&s, None), None);
    assert!(seasons(Vec::new(), 120).is_empty());
}

#[test]
fn each_season_gets_its_nearest_dark() {
    let t = tmp("nearest");
    let d = t.0.join("data/M 42");
    lights(&d);
    // More September darks, so counting frames alone would always pick them.
    darks(&d, 2, "2026-01-19", JAN);
    darks(&d, 5, "2026-09-29", SEP);
    let cfg = config(&t.0);
    let (_, g) = grouped(&d, &cfg);
    let sets: Vec<_> = g.by_kind(FrameType::Dark).collect();
    assert_eq!(sets.len(), 2, "one set per season: {:?}", sets.iter().map(|s| &s.label).collect::<Vec<_>>());
    assert_ne!(sets[0].label, sets[1].label, "the label names the master crux builds");
    assert_eq!(dark_for(&g, "2026-01-24"), (Some("2026-01-19".into()), false));
    assert_eq!(dark_for(&g, "2026-12-28"), (Some("2026-09-29".into()), false));
    assert_eq!(g.light_seasons.len(), 2);
}

#[test]
fn one_season_is_unchanged() {
    let t = tmp("same");
    let d = t.0.join("data/M 42");
    frame(&d, "LIGHT/a.fits", "LIGHT", "2026-11-09T22:00:00", 1, JAN);
    // Two evenings of darks stay one set, with the usual label.
    darks(&d, 2, "2026-09-29", JAN);
    darks(&d, 2, "2026-09-30", JAN);
    let (_, g) = grouped(&d, &config(&t.0));
    let sets: Vec<_> = g.by_kind(FrameType::Dark).collect();
    assert_eq!(sets.len(), 1);
    assert_eq!(sets[0].members.len(), 4);
    assert!(sets[0].label.ends_with("-10 °C"), "{}", sets[0].label);
    assert!(!g.light_calibration[0].dark_far);
}

/// A folder with January's dark only, and September's in the folder beside
/// it (the combined M 42): the December lights must not get January's.
#[test]
fn a_far_dark_gives_way_to_the_library() {
    let t = tmp("library");
    let d = t.0.join("data/M 42");
    lights(&d);
    darks(&d, 3, "2026-01-19", JAN);
    let beside = t.0.join("data/DARK");
    darks(&beside, 3, "2026-09-29", SEP);
    let cfg = config(&t.0);

    // Starless synthetic lights are graded reject; `good` says otherwise.
    let triage = |good: bool| {
        let mut t = crux_core::pipeline::run(&d, &cfg, &mut Cache::disabled(), true, &|_, _, _| {});
        for r in t.reports.iter_mut().filter(|_| good) {
            r.grade = crux_core::grade::Grade::Good;
        }
        t
    };
    let tr = triage(true);
    let g = &tr.grouping;
    assert_eq!(dark_for(g, "2026-01-24"), (Some("2026-01-19".into()), false));
    assert_eq!(dark_for(g, "2026-12-28"), (Some("2026-01-19".into()), true), "the folder's own, flagged as far");
    assert!(g.needs_library_offsets());

    let others = fingerprint::other_folders(&d, &cfg, &[]);
    let build = |t: &_| fingerprint::build(t, &d, &others, &Cache::disabled(), &|_, _| {});
    // Without good lights there are no hot pixels to compare: by date alone.
    for (fp, compared) in [(build(&triage(false)), false), (build(&tr), true)] {
        let fams: Vec<_> = fp.families.iter().filter(|f| f.kind == FrameType::Light).collect();
        assert_eq!(fams.len(), 2, "{:?}", fams.iter().map(|f| &f.label).collect::<Vec<_>>());
        let used = |f: &fingerprint::Family| fp.candidates[f.current_dark.unwrap()].date.unwrap();
        assert_eq!((used(fams[0]), fams[0].replaced_dark), (day("2026-01-19"), None), "{:#?}", fams[0].darks);
        assert_eq!(used(fams[1]), day("2026-09-29"), "{:#?}", fams[1].darks);
        assert!(fams[1].replaced_dark.is_some());
        assert!(fams.iter().all(|f| f.darks[0].hot.is_some() == compared));
    }
    let fp = build(&tr);
    let fams: Vec<_> = fp.families.iter().filter(|f| f.kind == FrameType::Light).collect();

    // The processing plan follows, per night.
    let settings = job::Settings::from_config(&cfg);
    let mut pinned = Decisions::default();
    let dark_of = |dec: &Decisions, night: &str| -> String {
        let p = job::plan(&tr, &d, Some(dec), &settings, None, Some(&fp)).unwrap();
        let c = p.cals.iter().find(|c| c.night == Some(day(night))).unwrap_or_else(|| panic!("no setup for {night}"));
        match c.dark.as_ref().expect("a dark") {
            job::Source::File { path } => path.display().to_string(),
            job::Source::Build { files, .. } => files[0].display().to_string(),
        }
    };
    assert!(dark_of(&pinned, "2026-01-24").contains("2026-01-19"));
    assert!(dark_of(&pinned, "2026-12-28").contains("2026-09-29"));

    // Your pick is for one season only, and clearing it goes back.
    let own = d.join("DARK/DARK_2026-01-19_20-00-00_-10.00_300.00s_0000.fits");
    pinned.set_family_offset(&d, "dark", fams[1], Some(&own));
    assert!(pinned.family_offset(&d, "dark", fams[1]).is_some());
    assert!(pinned.family_offset(&d, "dark", fams[0]).is_none());
    assert!(dark_of(&pinned, "2026-12-28").contains("2026-01-19"));
    pinned.set_family_offset(&d, "dark", fams[1], None);
    assert!(pinned.offsets.is_empty());
}

#[test]
fn picks_belong_to_a_season() {
    let root = Path::new("data");
    let base = offset_key_of(root, "dark", Some(300.0), 1, W as u32, H as u32);
    let (jan, dec) = ((day("2026-01-24"), day("2026-01-26")), (day("2026-12-25"), day("2026-12-28")));
    let mut d = Decisions::default();
    // Saved before seasons: serves both.
    d.offsets.insert(base.clone(), "old".into());
    assert_eq!(d.offset_pick(&base, Some(jan)).unwrap().1, "old");
    // Dated 28 December, before an earlier night joined the season.
    d.offsets.insert(format!("{base}|2026-12-28"), "new".into());
    assert_eq!(d.offset_pick(&base, Some(dec)).unwrap().1, "new");
    assert_eq!(d.offset_pick(&base, Some(jan)).unwrap().1, "old");
    assert_eq!(d.offset_pick(&base, None).unwrap().1, "old");
}
