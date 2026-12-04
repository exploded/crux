//! Recording harness, for the tutorial videos: `CRUX_GUI_RECORD=<script.json>`
//! (with `CRUX_GUI_SHOT`, whose loading and waiting it reuses) replays a script
//! of pointer and key events on the real UI and saves every frame as a PNG,
//! plus `cursor.json` (where the pointer was, pressed or not, hand or arrow).
//!
//! Time is virtual: each frame is 1/fps seconds later than the last whatever
//! the recording speed, so egui's animations come out the same every run.
//! Background work (previews, networks) runs on real time; `wait_ready` holds
//! until it's done and marks those frames so the edit can cut them.
//!
//! Widgets are found by their label: the Image stage's sliders, buttons,
//! chips, step tabs and preset tiles call `note` as they're laid out, and a
//! step targets the first one whose label matches (exactly, else containing).
//!
//! Script:
//! ```json
//! { "fps": 30, "out": "rec/stars", "steps": [
//!   {"click": "9. Stars"}, {"wait_ready": true}, {"hold": 1.0},
//!   {"drag": "Star size", "via": [1.2, 0.1], "to": 0.35, "secs": 2.0},
//!   {"move": "Starless"}, {"key": "Space"}, {"mark": "starless"} ] }
//! ```

use eframe::egui::{self, Event, Key, Modifiers, PointerButton, Pos2, Rect};
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::path::PathBuf;
use std::sync::mpsc::{sync_channel, SyncSender};
use std::sync::{Arc, Mutex, OnceLock};

/// True when this run records.
pub fn active() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("CRUX_GUI_RECORD").is_some())
}

#[derive(Clone, Debug)]
struct Target {
    label: String,
    rect: Rect,
    /// The part of the screen the widget can show in (its scroll area's view).
    clip: Rect,
    /// Sliders: the rail's geometry rect, its value range and current value.
    slider: Option<(Rect, f64, f64, f64)>,
}

impl Target {
    /// Wholly on screen, so it can be pointed at.
    fn shown(&self) -> bool {
        self.clip.contains_rect(self.rect)
    }
}

thread_local! {
    static TARGETS: RefCell<Vec<Target>> = const { RefCell::new(Vec::new()) };
}

/// A clickable widget laid out this frame.
pub fn note(ui: &egui::Ui, label: &str, rect: Rect) {
    if active() {
        TARGETS.with(|t| t.borrow_mut().push(Target { label: label.to_string(), rect, clip: ui.clip_rect(), slider: None }));
    }
}

/// A horizontal slider: `rail` is the rect egui's slider geometry uses
/// (handles travel within it, inset by height / 2.5); values in `lo..=hi`.
pub fn note_slider(ui: &egui::Ui, label: &str, whole: Rect, rail: Rect, lo: f64, hi: f64, value: f64) {
    if active() {
        TARGETS.with(|t| t.borrow_mut().push(Target { label: label.to_string(), rect: whole, clip: ui.clip_rect(), slider: Some((rail, lo, hi, value)) }));
    }
}

/// The first widget with this label (exactly, else containing it), on
/// screen if any is.
fn find<'a>(ts: &'a [Target], label: &str) -> Option<&'a Target> {
    let l = label.to_lowercase();
    let exact = |t: &&Target| t.label.to_lowercase() == l;
    let part = |t: &&Target| t.label.to_lowercase().contains(&l);
    ts.iter().filter(exact).find(|t| t.shown()).or_else(|| ts.iter().find(exact)).or_else(|| ts.iter().filter(part).find(|t| t.shown())).or_else(|| ts.iter().find(part))
}

/// Where a slider's handle sits for `v` (egui's `position_from_value`, linear).
fn slider_x(rail: Rect, lo: f64, hi: f64, v: f64) -> f32 {
    let r = rail.height() / 2.5;
    let (a, b) = (rail.left() + r, rail.right() - r);
    let t = if hi > lo { ((v - lo) / (hi - lo)).clamp(0.0, 1.0) as f32 } else { 0.0 };
    a + (b - a) * t
}

#[derive(Deserialize, Default, Clone, Debug)]
#[serde(default)]
pub struct Step {
    #[serde(rename = "move")]
    pub move_to: Option<String>,
    pub click: Option<String>,
    pub drag: Option<String>,
    pub to: Option<f64>,
    /// Values a drag passes through before `to`, pausing at each with the
    /// button held (`secs` is per leg), so a sweep shows both extremes.
    pub via: Vec<f64>,
    /// How long a drag pauses at each `via` value (seconds, default 0.7).
    pub pause: Option<f64>,
    /// A point instead of a label, in points: `{"move": "", "at": [640, 360]}`.
    pub at: Option<[f32; 2]>,
    pub secs: Option<f64>,
    pub key: Option<String>,
    pub opt: Option<String>,
    pub hold: Option<f64>,
    /// Scroll the content under the pointer down by this many points (negative: up).
    pub scroll: Option<f32>,
    pub wait_ready: Option<bool>,
    pub mark: Option<String>,
    /// Save the labels a script can name to labels-<name>.txt (for writing scripts).
    pub dump: Option<String>,
}

#[derive(Deserialize, Clone, Debug)]
pub struct Script {
    #[serde(default = "fps30")]
    pub fps: f64,
    pub out: PathBuf,
    pub steps: Vec<Step>,
}
fn fps30() -> f64 {
    30.0
}

#[derive(Serialize)]
struct CursorLog {
    fps: f64,
    pixels_per_point: f32,
    /// Per recorded frame: x, y (points), pressed, hand cursor, waiting.
    frames: Vec<(f32, f32, bool, bool, bool)>,
    marks: Vec<(String, usize)>,
}

/// What the current step is doing.
enum Phase {
    /// Not started (the step's targets are resolved on its first frame).
    Start,
    /// Moving the pointer from `a` to `b` over `n` frames; then `then`.
    Move { a: Pos2, b: Pos2, k: usize, n: usize, then: Then },
    /// Holding for `n` more frames.
    Hold { n: usize },
    /// Waiting for background work.
    Wait,
    /// Scrolling `per` points a frame for `n` more frames; `again`: then
    /// let the scrolling settle and start the same step afresh.
    Scroll { per: f32, n: usize, again: bool },
    /// Waiting `n` frames, then the same step afresh.
    Settle { n: usize },
}

#[derive(Clone, Copy)]
enum Then {
    Done,
    Click,
    /// Press here, then drag to `x` over `n` frames.
    Drag { x: f32, n: usize },
    Release,
    /// At a drag's stop: pause, then go on to the next one (or release).
    Stop,
    /// Drag on to `x` over `n` frames.
    Leg { x: f32, n: usize },
    /// Scroll by `d` points (to bring the target into view).
    Scroll { d: f32 },
}

pub struct Recorder {
    script: Script,
    step: usize,
    phase: Phase,
    /// Frames since the app started (the virtual clock).
    tick: u64,
    /// Recording started (the harness finished loading).
    pub started: bool,
    pub finished: bool,
    pos: Pos2,
    down: bool,
    frame: usize,
    log: CursorLog,
    waiting: bool,
    tx: Option<SyncSender<(usize, Arc<egui::ColorImage>)>>,
    writers: Vec<std::thread::JoinHandle<()>>,
    /// An `opt` step for the app to apply this frame.
    pub opt: Option<String>,
    wait_frames: usize,
    /// A step found nothing: list the labels again.
    missed: bool,
    /// Scrolls made to bring this step's target into view.
    scrolls: usize,
    /// A drag's remaining stops (x in points), the frames per leg and the
    /// pause at each stop.
    stops: std::collections::VecDeque<f32>,
    leg: usize,
    pause: usize,
    /// Frames left after the last step, so the last screenshots arrive
    /// (each callback holds the writers' queue open until it runs).
    drain: usize,
}

impl Recorder {
    pub fn from_env() -> Option<Recorder> {
        let path = std::env::var_os("CRUX_GUI_RECORD")?;
        let text = match std::fs::read_to_string(&path) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("record: can't read {}: {e}", PathBuf::from(&path).display());
                return None;
            }
        };
        let script: Script = match serde_json::from_str(&text) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("record: bad script: {e}");
                return None;
            }
        };
        if let Err(e) = std::fs::create_dir_all(&script.out) {
            eprintln!("record: can't create {}: {e}", script.out.display());
            return None;
        }
        Some(Recorder {
            log: CursorLog { fps: script.fps, pixels_per_point: 1.0, frames: Vec::new(), marks: Vec::new() },
            script,
            step: 0,
            phase: Phase::Start,
            tick: 0,
            started: false,
            finished: false,
            stops: Default::default(),
            leg: 0,
            pause: 0,
            pos: Pos2::new(640.0, 360.0),
            down: false,
            frame: 0,
            waiting: false,
            tx: None,
            writers: Vec::new(),
            opt: None,
            wait_frames: 0,
            missed: false,
            scrolls: 0,
            drain: 10,
        })
    }

    fn frames(&self, secs: f64) -> usize {
        ((secs * self.script.fps).round() as usize).max(1)
    }

    /// Start recording: frame writers on their own threads (PNG encoding
    /// would hold up the UI thread; the bounded queue holds it back if
    /// the disk can't keep up).
    pub fn start(&mut self, ctx: &egui::Context) {
        self.started = true;
        self.log.pixels_per_point = ctx.pixels_per_point();
        let (tx, rx) = sync_channel::<(usize, Arc<egui::ColorImage>)>(8);
        let rx = Arc::new(Mutex::new(rx));
        for _ in 0..4 {
            let rx = rx.clone();
            let out = self.script.out.clone();
            self.writers.push(std::thread::spawn(move || loop {
                let job = rx.lock().unwrap().recv();
                let Ok((n, img)) = job else { break };
                let [w, h] = img.size;
                let mut buf = Vec::with_capacity(w * h * 3);
                for p in &img.pixels {
                    buf.extend_from_slice(&p.to_array()[..3]);
                }
                let path = out.join(format!("{n:06}.png"));
                let file = match std::fs::File::create(&path) {
                    Ok(f) => std::io::BufWriter::new(f),
                    Err(e) => {
                        eprintln!("record: {}: {e}", path.display());
                        continue;
                    }
                };
                use image::ImageEncoder;
                let enc = image::codecs::png::PngEncoder::new_with_quality(file, image::codecs::png::CompressionType::Fast, image::codecs::png::FilterType::Sub);
                if let Err(e) = enc.write_image(&buf, w as u32, h as u32, image::ExtendedColorType::Rgb8) {
                    eprintln!("record: {}: {e}", path.display());
                }
            }));
        }
        self.tx = Some(tx);
    }

    /// Before egui sees the frame's input: set the virtual clock, drop the
    /// real mouse and keyboard, and add the script's events.
    pub fn hook(&mut self, raw: &mut egui::RawInput, ready: bool) {
        let dt = 1.0 / self.script.fps;
        self.tick += 1;
        raw.time = Some(self.tick as f64 * dt);
        raw.predicted_dt = dt as f32;
        raw.events.retain(|e| {
            !matches!(
                e,
                Event::PointerMoved(_) | Event::MouseMoved(_) | Event::PointerButton { .. } | Event::PointerGone | Event::MouseWheel { .. } | Event::Key { .. } | Event::Text(_) | Event::Touch { .. } | Event::Zoom(_)
            )
        });
        let targets = TARGETS.with(|t| std::mem::take(&mut *t.borrow_mut()));
        if !self.started || self.finished {
            return;
        }
        // What a script can name, on the first frame and whenever a step
        // finds nothing (labels.txt beside the frames).
        if self.frame == 0 || self.missed {
            self.missed = false;
            let list: String = targets.iter().map(|t| format!("{}{}\n", t.label, if t.slider.is_some() { "  [slider]" } else { "" })).collect();
            let _ = std::fs::write(self.script.out.join(format!("labels-{:06}.txt", self.frame)), list);
        }
        self.waiting = false;
        let mut ev = Vec::new();
        // One step may finish and the next begin within a frame, but never
        // more than a few (a step that resolves to nothing moves on at once).
        for _ in 0..8 {
            if self.step >= self.script.steps.len() {
                self.finished = true;
                break;
            }
            if self.advance(&targets, ready, &mut ev) {
                break;
            }
        }
        ev.insert(0, Event::PointerMoved(self.pos));
        raw.events.extend(ev);
    }

    /// Runs the current step for this frame; true when the frame is used up.
    fn advance(&mut self, ts: &[Target], ready: bool, ev: &mut Vec<Event>) -> bool {
        let st = self.script.steps[self.step].clone();
        let next = |r: &mut Recorder| {
            r.step += 1;
            r.phase = Phase::Start;
            r.scrolls = 0;
        };
        match &mut self.phase {
            Phase::Start => {
                if let Some(d) = &st.dump {
                    let list: String = ts.iter().map(|t| format!("{}{}{}\n", t.label, if t.slider.is_some() { "  [slider]" } else { "" }, if t.shown() { "" } else { "  (off screen)" })).collect();
                    let _ = std::fs::write(self.script.out.join(format!("labels-{d}.txt")), list);
                    next(self);
                    return false;
                }
                if let Some(m) = &st.mark {
                    self.log.marks.push((m.clone(), self.frame));
                    next(self);
                    return false;
                }
                if let Some(o) = &st.opt {
                    self.opt = Some(o.clone());
                    next(self);
                    return true;
                }
                if let Some(s) = st.hold {
                    self.phase = Phase::Hold { n: self.frames(s) };
                    return false;
                }
                if let Some(d) = st.scroll {
                    let n = self.frames(st.secs.unwrap_or(0.8));
                    self.phase = Phase::Scroll { per: d / n as f32, n, again: false };
                    return false;
                }
                if st.wait_ready == Some(true) {
                    self.phase = Phase::Wait;
                    return false;
                }
                if let Some(k) = &st.key {
                    let title: String = k.chars().take(1).flat_map(char::to_uppercase).chain(k.chars().skip(1)).collect();
                    if let Some(key) = Key::from_name(k).or_else(|| Key::from_name(&title)) {
                        for pressed in [true, false] {
                            ev.push(Event::Key { key, physical_key: None, pressed, repeat: false, modifiers: Modifiers::NONE });
                        }
                    } else {
                        eprintln!("record: unknown key {k}");
                    }
                    next(self);
                    return true;
                }
                let label = st.move_to.as_ref().or(st.click.as_ref()).or(st.drag.as_ref());
                let t = label.filter(|l| !l.is_empty()).and_then(|l| find(ts, l));
                let secs = st.secs.unwrap_or(0.6);
                // Out of view: point inside its scroll area and scroll until it shows.
                if let (Some(t), None) = (t, st.at) {
                    if !t.shown() && self.scrolls < 4 {
                        self.scrolls += 1;
                        let d = t.rect.center().y - t.clip.center().y;
                        // A vertical scroll area clips only vertically (egui keeps
                        // the parent's width), so stay in the target's column.
                        let p = Pos2::new(t.rect.center().x.clamp(t.clip.left() + 4.0, t.clip.right() - 4.0), t.clip.center().y);
                        self.phase = Phase::Move { a: self.pos, b: p, k: 0, n: self.frames(0.4), then: Then::Scroll { d } };
                        return false;
                    }
                }
                if let Some(l) = st.drag.as_ref() {
                    let Some((rail, lo, hi, v)) = t.and_then(|t| t.slider) else {
                        self.missed = true;
                        eprintln!("record: no slider \"{l}\" on screen (step {})", self.step + 1);
                        next(self);
                        return false;
                    };
                    let b = Pos2::new(slider_x(rail, lo, hi, v), rail.center().y);
                    let mut xs: std::collections::VecDeque<f32> = st.via.iter().chain(std::iter::once(&st.to.unwrap_or(v))).map(|&w| slider_x(rail, lo, hi, w)).collect();
                    let x = xs.pop_front().unwrap();
                    self.stops = xs;
                    self.leg = self.frames(secs);
                    self.pause = self.frames(st.pause.unwrap_or(0.7));
                    let dist = self.pos.distance(b);
                    self.phase = Phase::Move { a: self.pos, b, k: 0, n: if dist < 1.0 { 1 } else { self.frames(0.5) }, then: Then::Drag { x, n: self.frames(secs) } };
                    return false;
                }
                let b = match (t, st.at) {
                    (_, Some([x, y])) => Pos2::new(x, y),
                    (Some(t), _) => t.slider.map(|(r, lo, hi, v)| Pos2::new(slider_x(r, lo, hi, v), r.center().y)).unwrap_or(t.rect.center()),
                    (None, None) => {
                        self.missed = true;
                        eprintln!("record: nothing called \"{}\" on screen (step {})", label.cloned().unwrap_or_default(), self.step + 1);
                        next(self);
                        return false;
                    }
                };
                let then = if st.click.is_some() { Then::Click } else { Then::Done };
                self.phase = Phase::Move { a: self.pos, b, k: 0, n: self.frames(secs), then };
                false
            }
            Phase::Move { a, b, k, n, then } => {
                *k += 1;
                let t = (*k as f32 / *n as f32).min(1.0);
                let e = t * t * (3.0 - 2.0 * t);
                self.pos = *a + (*b - *a) * e;
                if *k < *n {
                    return true;
                }
                match *then {
                    Then::Done => next(self),
                    Then::Click => {
                        ev.push(Event::PointerButton { pos: self.pos, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
                        self.down = true;
                        self.phase = Phase::Move { a: self.pos, b: self.pos, k: 0, n: 2, then: Then::Release };
                    }
                    Then::Drag { x, n } => {
                        ev.push(Event::PointerButton { pos: self.pos, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
                        self.down = true;
                        let b = Pos2::new(x, self.pos.y);
                        self.phase = Phase::Move { a: self.pos, b, k: 0, n, then: Then::Stop };
                    }
                    Then::Stop => {
                        self.phase = match self.stops.pop_front() {
                            Some(x) => Phase::Move { a: self.pos, b: self.pos, k: 0, n: self.pause.max(1), then: Then::Leg { x, n: self.leg } },
                            None => Phase::Move { a: self.pos, b: self.pos, k: 0, n: 1, then: Then::Release },
                        };
                    }
                    Then::Leg { x, n } => {
                        let b = Pos2::new(x, self.pos.y);
                        self.phase = Phase::Move { a: self.pos, b, k: 0, n, then: Then::Stop };
                    }
                    Then::Release => {
                        ev.push(Event::PointerButton { pos: self.pos, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
                        self.down = false;
                        self.phase = Phase::Hold { n: self.frames(0.25) };
                    }
                    Then::Scroll { d } => {
                        let n = self.frames(0.6);
                        self.phase = Phase::Scroll { per: d / n as f32, n, again: true };
                    }
                }
                true
            }
            Phase::Hold { n } => {
                if *n == 0 {
                    next(self);
                    return false;
                }
                *n -= 1;
                true
            }
            Phase::Scroll { per, n, again } => {
                if *n == 0 {
                    if *again {
                        self.phase = Phase::Settle { n: self.frames(0.3) };
                    } else {
                        next(self);
                    }
                    return false;
                }
                *n -= 1;
                ev.push(Event::MouseWheel { unit: egui::MouseWheelUnit::Point, delta: egui::vec2(0.0, -*per), phase: egui::TouchPhase::Move, source: egui::MouseWheelSource::Unknown, modifiers: Modifiers::NONE });
                true
            }
            Phase::Settle { n } => {
                if *n == 0 {
                    self.phase = Phase::Start;
                    return false;
                }
                *n -= 1;
                true
            }
            Phase::Wait => {
                // At least a few frames, so a click's work has started.
                self.wait_frames += 1;
                if ready && self.wait_frames > 3 {
                    self.wait_frames = 0;
                    self.phase = Phase::Hold { n: 3 };
                } else {
                    self.waiting = true;
                }
                true
            }
        }
    }

    /// After the frame is laid out: ask for its picture and log the pointer.
    /// True once the recording is saved and the app can close.
    pub fn capture(&mut self, ctx: &egui::Context) -> bool {
        if !self.started {
            return false;
        }
        ctx.request_repaint();
        if self.finished {
            if self.drain == 0 {
                if self.tx.is_some() {
                    self.finish();
                }
                return true;
            }
            self.drain -= 1;
            return false;
        }
        let hand = ctx.output(|o| o.cursor_icon == egui::CursorIcon::PointingHand);
        self.log.frames.push((self.pos.x, self.pos.y, self.down, hand, self.waiting));
        let n = self.frame;
        self.frame += 1;
        if let Some(tx) = self.tx.clone() {
            let cb = egui::ScreenshotCallback::new(move |img: Arc<egui::ColorImage>| {
                let _ = tx.send((n, img));
            });
            ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(cb));
        }
        false
    }

    /// Wait for the frames to be written and save the pointer log.
    fn finish(&mut self) {
        self.tx = None;
        for w in self.writers.drain(..) {
            let _ = w.join();
        }
        let path = self.script.out.join("cursor.json");
        match serde_json::to_vec(&self.log) {
            Ok(b) => {
                if let Err(e) = crux_core::paths::write_atomic(&path, &b) {
                    eprintln!("record: {}: {e}", path.display());
                }
            }
            Err(e) => eprintln!("record: {e}"),
        }
        eprintln!("record: {} frames in {}", self.frame, self.script.out.display());
    }
}
