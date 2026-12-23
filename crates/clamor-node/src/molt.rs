//! Molt-tune: the swarm tunes itself while nobody uses it.
//!
//! A running model split across devices is measured as it runs now, then tried with small
//! changes: a few layers moved from its slowest device to a neighbour, or a slow processor
//! stage with one compute thread fewer (more threads than fast cores often makes words slower and
//! uneven). A change is kept only if it is at least `MIN_GAIN` faster, measured twice, AND gives
//! the same answers. "Same answers" is checked fairly: replies written freely drift apart after a
//! near-tie (a split elsewhere rounds the numbers passed between devices elsewhere, which flips
//! close calls, and every later word follows), so both layouts instead predict each next word of
//! the same reference replies (the old layout's, on fixed prompts), and at least `SAME_SHARE` of
//! those predictions must agree. Rounding flips a few near-ties; a broken change disagrees
//! everywhere. Kept changes are learned per model (used again when the model starts on the same
//! devices), logged in plain words, and can be undone.
//!
//! Molt works through a small job queue (`Jobs`): one job at a time, run only when the swarm has
//! been idle (or when an admin asks), so outside jobs can be added later without a second runner.
//! It never goes past a device's own limits (memory and processor shares, battery and "Help the
//! swarm" choices: the planner and devices still check those), and never touches a device whose
//! owner switched "Let Molt tune this device" off.

use crate::coordinator::Shared;
use crate::pipeline::{self, Pipeline, PipelineRequest, StageSpec};
use anyhow::{anyhow, bail, Result};
use clamor_proto::NodeId;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// A change is kept only if it makes words at least this much faster.
pub const MIN_GAIN: f64 = 1.05;
/// Same answers: at least this share of next-word predictions on the reference replies agree.
pub const SAME_SHARE: f64 = 0.95;
/// Predict every this-many-th word of the reference replies.
const CHECK_EVERY: usize = 2;
/// Words written per prompt when measuring.
const MEASURE_WORDS: u32 = 48;
/// Changes tried per run at most (each restarts the model once).
const TRIALS: usize = 4;
/// Idle this long before Molt runs on its own.
const IDLE_SECS: u64 = 600;
/// And at most this often per model.
const EVERY_SECS: u64 = 6 * 3600;
/// A model that does not start within this long counts as a failed try.
const START_SECS: u64 = 900;

fn env_u64(name: &str) -> Option<u64> {
    std::env::var(name).ok().and_then(|v| v.parse().ok())
}

fn unix_now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

// ---------------------------------------------------------------- what Molt learned

/// One stage of a learned layout: which device, which layers, on which of its GPUs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LearnedStage {
    pub node: String,
    pub layers: [u32; 2],
    #[serde(default)]
    pub device: Option<String>,
}

/// What Molt learned for one model: a split of its devices, and thread counts per device.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Learned {
    #[serde(default)]
    pub stages: Vec<LearnedStage>,
    #[serde(default)]
    pub threads: BTreeMap<String, u32>,
}

impl Learned {
    /// The learned split, if the planner chose the same devices in the same order (on the same
    /// GPUs) and it covers the model's layers; None otherwise (use the planner's).
    pub fn layout_for(&self, planned: &[(NodeId, u32, u32)], devices: &HashMap<NodeId, String>, n_layer: u32) -> Option<Vec<(NodeId, u32, u32)>> {
        if self.stages.len() != planned.len() || self.stages.is_empty() {
            return None;
        }
        let mut at = 0;
        for (l, (n, _, _)) in self.stages.iter().zip(planned) {
            if l.node != n.0 || l.device != devices.get(n).cloned() || l.layers[0] != at || l.layers[1] < l.layers[0] {
                return None;
            }
            at = l.layers[1];
        }
        (at == n_layer).then(|| self.stages.iter().map(|l| (NodeId(l.node.clone()), l.layers[0], l.layers[1])).collect())
    }

    fn of(p: &Pipeline) -> Learned {
        Learned {
            stages: p.stages.iter().map(|s| LearnedStage { node: s.node.0.clone(), layers: [s.layer_start, s.layer_end], device: s.device.clone() }).collect(),
            threads: p.threads.iter().map(|(n, t)| (n.clone(), *t)).collect(),
        }
    }

    fn specs(&self) -> Vec<StageSpec> {
        self.stages.iter().map(|s| StageSpec { node: s.node.clone(), layers: s.layers, device: s.device.clone() }).collect()
    }
}

/// One change Molt kept, in plain words, with what it replaced (to undo it).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Change {
    pub id: u64,
    pub model: String,
    pub when: u64,
    /// "Moved 4 layers from Spectre to bazzite".
    pub what: String,
    /// Words per second before and after.
    pub before_speed: f64,
    pub after_speed: f64,
    pub before: Learned,
    pub after: Learned,
    #[serde(default)]
    pub undone: bool,
}

/// One thing tried in a run.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Trial {
    pub what: String,
    /// Words per second (None: it did not run).
    pub speed: Option<f64>,
    /// "kept", "slower", "different words", "did not start: …".
    pub outcome: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RunReport {
    pub when: u64,
    pub model: String,
    pub speed: Option<f64>,
    pub tried: Vec<Trial>,
    /// Why it stopped early, or what it found (plain words).
    pub note: Option<String>,
}

/// When Molt may run on its own.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Window {
    /// Whenever nobody has used the swarm for a while.
    #[default]
    Idle,
    /// Only at night (01:00-06:00 on the admin's clock), and idle.
    Night,
}

fn yes() -> bool {
    true
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Settings {
    #[serde(default = "yes")]
    pub on: bool,
    #[serde(default)]
    pub window: Window,
    /// The admin's clock: minutes east of UTC (from their browser), for `Window::Night`.
    #[serde(default)]
    pub tz_offset_min: i32,
    /// Devices whose owners switched "Let Molt tune this device" off (node ids).
    #[serde(default)]
    pub skip_devices: BTreeSet<String>,
}

impl Default for Settings {
    fn default() -> Self {
        Settings { on: true, window: Window::Idle, tz_offset_min: 0, skip_devices: BTreeSet::new() }
    }
}

impl Settings {
    fn in_window(&self, now_unix: u64) -> bool {
        match self.window {
            Window::Idle => true,
            Window::Night => {
                let local = now_unix as i64 + self.tz_offset_min as i64 * 60;
                let hour = local.rem_euclid(86400) / 3600;
                (1..6).contains(&hour)
            }
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Store {
    #[serde(default)]
    pub settings: Settings,
    #[serde(default)]
    pub learned: BTreeMap<String, Learned>,
    /// Newest last.
    #[serde(default)]
    pub log: Vec<Change>,
    #[serde(default)]
    pub last_run: Option<RunReport>,
    /// When each model was last tuned (unix).
    #[serde(default)]
    pub tuned_at: BTreeMap<String, u64>,
    #[serde(default)]
    pub next_id: u64,
}

/// Molt's state on the coordinator: the store (saved), and what it is doing now.
#[derive(Default)]
pub struct Molt {
    path: PathBuf,
    pub store: Store,
    /// "Trying 4 more layers on bazzite…" while a run goes on.
    pub doing: Option<String>,
    pub jobs: Jobs,
}

const KEEP_LOG: usize = 200;

impl Molt {
    pub fn load(config_dir: &Path, swarm_id: &str) -> Molt {
        let path = config_dir.join("swarms").join(format!("molt-{swarm_id}.json"));
        let store = std::fs::read(&path).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
        Molt { path, store, doing: None, jobs: Jobs::default() }
    }

    pub fn save(&self) {
        if self.path.as_os_str().is_empty() {
            return;
        }
        if let Some(d) = self.path.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        let tmp = self.path.with_extension("json.tmp");
        if let Ok(b) = serde_json::to_vec_pretty(&self.store) {
            if std::fs::write(&tmp, b).is_ok() {
                let _ = std::fs::rename(&tmp, &self.path);
            }
        }
    }

    pub fn learned(&self, model: &str) -> Option<Learned> {
        self.store.learned.get(model).cloned()
    }

    fn keep(&mut self, model: &str, what: String, before: Learned, after: Learned, before_speed: f64, after_speed: f64) {
        self.store.next_id += 1;
        let id = self.store.next_id;
        self.store.log.push(Change { id, model: model.into(), when: unix_now(), what, before_speed, after_speed, before, after: after.clone(), undone: false });
        if self.store.log.len() > KEEP_LOG {
            let n = self.store.log.len() - KEEP_LOG;
            self.store.log.drain(..n);
        }
        self.store.learned.insert(model.into(), after);
        self.save();
    }

    /// Undo a change: the model goes back to how it was before it (later changes to the same
    /// model go too, as they built on it). Returns the model and what it should run as now.
    pub fn undo(&mut self, id: u64) -> Result<(String, Learned)> {
        let i = self.store.log.iter().position(|c| c.id == id).ok_or_else(|| anyhow!("no such change"))?;
        if self.store.log[i].undone {
            bail!("already undone");
        }
        let model = self.store.log[i].model.clone();
        let before = self.store.log[i].before.clone();
        for c in self.store.log[i..].iter_mut().filter(|c| c.model == model) {
            c.undone = true;
        }
        if before.stages.is_empty() && before.threads.is_empty() {
            self.store.learned.remove(&model);
        } else {
            self.store.learned.insert(model.clone(), before.clone());
        }
        self.save();
        Ok((model, before))
    }

    /// Undo everything: every model as the planner lays it out.
    pub fn undo_all(&mut self) -> Vec<String> {
        for c in self.store.log.iter_mut() {
            c.undone = true;
        }
        let models: Vec<String> = std::mem::take(&mut self.store.learned).into_keys().collect();
        self.save();
        models
    }
}

// ---------------------------------------------------------------- jobs

/// Kinds of work the runner does. Molt's own today; outside jobs (benchmarks, checks) later.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum JobKind {
    /// Tune a running model (None: each split model in turn).
    Tune { model: Option<String> },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobState {
    Queued,
    Running,
    Done,
    Failed,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Job {
    pub id: u64,
    #[serde(flatten)]
    pub kind: JobKind,
    /// Someone asked (runs when no request is being answered); else Molt queued it (runs only
    /// after the swarm has been idle a while).
    pub asked: bool,
    pub state: JobState,
    pub created: u64,
    pub finished: Option<u64>,
    pub summary: Option<String>,
}

#[derive(Default)]
pub struct Jobs {
    pub queue: VecDeque<Job>,
    pub recent: VecDeque<Job>,
    next_id: u64,
}

impl Jobs {
    pub fn add(&mut self, kind: JobKind, asked: bool) -> u64 {
        self.next_id += 1;
        let id = self.next_id;
        self.queue.push_back(Job { id, kind, asked, state: JobState::Queued, created: unix_now(), finished: None, summary: None });
        id
    }

    fn finish(&mut self, mut job: Job, ok: bool, summary: String) {
        job.state = if ok { JobState::Done } else { JobState::Failed };
        job.finished = Some(unix_now());
        job.summary = Some(summary);
        self.recent.push_front(job);
        self.recent.truncate(20);
    }
}

// ---------------------------------------------------------------- the runner

/// Someone is using the swarm: a request is being answered or a private ring is open.
fn busy(sw: &crate::coordinator::Swarm) -> bool {
    !sw.generating.is_empty() || sw.pipelines.iter().any(|p| p.head.as_ref().is_some_and(|h| h.active() > 0) || !p.rings.is_empty())
}

/// Models Molt can tune: running, ready, laid out over several devices (or with a processor
/// stage whose threads it can try), not copied, no private rings, writing text.
fn tunable(sw: &crate::coordinator::Swarm, p: &Pipeline) -> bool {
    p.group == p.epoch
        && p.ready()
        && p.failure().is_none()
        && !p.embedding
        && p.rings.is_empty()
        && p.head.is_some()
        && !sw.pipelines.iter().any(|c| c.group == p.group && c.epoch != p.epoch)
        && p.stages.iter().filter(|s| s.layer_end > s.layer_start).count() >= 2
}

pub async fn run(shared: Shared) {
    let tick = Duration::from_millis(env_u64("CLAMOR_TEST_MOLT_TICK_MS").unwrap_or(5000));
    let idle_for = Duration::from_secs(env_u64("CLAMOR_TEST_MOLT_IDLE_SECS").unwrap_or(IDLE_SECS));
    let mut last_busy = Instant::now();
    loop {
        tokio::time::sleep(tick).await;
        let job = {
            let mut sw = shared.lock().unwrap();
            if busy(&sw) {
                last_busy = Instant::now();
            }
            let idle = !busy(&sw);
            let settings = sw.molt.store.settings.clone();
            // On its own: idle long enough, in its window, a model not tuned lately.
            if settings.on && sw.molt.jobs.queue.is_empty() && last_busy.elapsed() >= idle_for && settings.in_window(unix_now()) {
                let now = unix_now();
                let due = sw.models().into_iter().filter(|p| tunable(&sw, p)).map(|p| p.model.clone()).find(|m| sw.molt.store.tuned_at.get(m).is_none_or(|t| now.saturating_sub(*t) >= EVERY_SECS));
                if let Some(m) = due {
                    sw.molt.jobs.add(JobKind::Tune { model: Some(m) }, false);
                }
            }
            let ready = sw.molt.jobs.queue.front().is_some_and(|j| idle && (j.asked || last_busy.elapsed() >= idle_for));
            if ready {
                let mut j = sw.molt.jobs.queue.pop_front().unwrap();
                j.state = JobState::Running;
                Some(j)
            } else {
                None
            }
        };
        let Some(job) = job else { continue };
        let result = match &job.kind {
            JobKind::Tune { model } => tune_all(&shared, model.clone()).await,
        };
        let mut sw = shared.lock().unwrap();
        sw.molt.doing = None;
        match result {
            Ok(s) => sw.molt.jobs.finish(job, true, s),
            Err(e) => sw.molt.jobs.finish(job, false, format!("{e:#}")),
        }
        last_busy = Instant::now().checked_sub(idle_for).unwrap_or_else(Instant::now);
    }
}

async fn tune_all(shared: &Shared, model: Option<String>) -> Result<String> {
    let models: Vec<String> = {
        let sw = shared.lock().unwrap();
        sw.models().into_iter().filter(|p| tunable(&sw, p)).map(|p| p.model.clone()).filter(|m| model.as_ref().is_none_or(|x| x == m)).collect()
    };
    if models.is_empty() {
        let note = "No model to tune: Molt tunes models split across several devices, while they run.".to_string();
        let mut sw = shared.lock().unwrap();
        sw.molt.store.last_run = Some(RunReport { when: unix_now(), model: model.unwrap_or_default(), note: Some(note.clone()), ..Default::default() });
        sw.molt.save();
        return Ok(note);
    }
    let mut out = Vec::new();
    for m in models {
        out.push(tune(shared, &m).await?);
    }
    Ok(out.join(" "))
}

fn name(sw: &crate::coordinator::Swarm, id: &str) -> String {
    sw.auth.profile.device_names.get(id).cloned().unwrap_or_else(|| id.to_string())
}

fn set_doing(shared: &Shared, s: String) {
    shared.lock().unwrap().molt.doing = Some(s);
}

/// One model: measure, try changes, keep the faster ones. Leaves the model running.
async fn tune(shared: &Shared, model: &str) -> Result<String> {
    let mut report = RunReport { when: unix_now(), model: model.into(), ..Default::default() };
    let (mut epoch, original) = {
        let sw = shared.lock().unwrap();
        let p = sw.models().into_iter().find(|p| p.model == model && tunable(&sw, p)).ok_or_else(|| anyhow!("{model} is not running"))?;
        (p.epoch, p.request.clone().ok_or_else(|| anyhow!("{model} was not started by the coordinator"))?)
    };
    set_doing(shared, format!("Measuring {}…", crate::models::display_name(model)));
    let mut best = measure(shared, epoch).await?;
    // The reference: the starting layout's replies, and its own predictions of their words.
    let reference = best.texts.clone();
    let base_checks = check(shared, epoch, &reference).await?;
    // Its speed measured again, now warm: every try is measured after its own check, and a
    // freshly started model is slower at first (that once made a try look faster than it was).
    best.speed = measure(shared, epoch).await?.speed;
    report.speed = Some(best.speed);
    let mut current = Learned::of(shared.lock().unwrap().pipelines.iter().find(|p| p.epoch == epoch).unwrap());
    let started_as = current.clone();
    let mut tried: BTreeSet<String> = BTreeSet::new();
    let mut kept = 0;
    let trials = env_u64("CLAMOR_TEST_MOLT_TRIALS").map(|v| v as usize).unwrap_or(TRIALS);
    while report.tried.len() < trials {
        // Each device's time per word arrives with its next heartbeat: wait for it, so the
        // slowest device is known before choosing what to try.
        timings(shared, epoch).await;
        let next = {
            let sw = shared.lock().unwrap();
            let p = sw.pipelines.iter().find(|p| p.epoch == epoch).ok_or_else(|| anyhow!("{model} stopped"))?;
            candidates(&sw, p).into_iter().find(|c| !tried.contains(&key(&c.learned)))
        };
        let Some(c) = next else { break };
        tried.insert(key(&c.learned));
        if busy(&shared.lock().unwrap()) {
            report.note = Some("Stopped early: someone started using the swarm.".into());
            break;
        }
        set_doing(shared, format!("Trying: {}…", c.what));
        let req = trial_request(&original, &c.learned);
        let outcome = match restart(shared, epoch, model, req).await {
            Err(e) => {
                report.tried.push(Trial { what: c.what.clone(), speed: None, outcome: format!("did not start: {e:#}") });
                None
            }
            Ok(e) => {
                epoch = e;
                let checked = match check(shared, epoch, &reference).await {
                    Ok(c) => Ok(agreement(&base_checks, &c)),
                    Err(e) => Err(e),
                };
                match checked {
                    Err(e) => {
                        report.tried.push(Trial { what: c.what.clone(), speed: None, outcome: format!("did not run: {e:#}") });
                        None
                    }
                    Ok(same) if same < SAME_SHARE => {
                        report.tried.push(Trial { what: c.what.clone(), speed: None, outcome: format!("different answers ({:.0}% the same)", same * 100.0) });
                        None
                    }
                    Ok(_) => match measure(shared, epoch).await {
                    Err(e) => {
                        report.tried.push(Trial { what: c.what.clone(), speed: None, outcome: format!("did not run: {e:#}") });
                        None
                    }
                    Ok(m) if m.speed < best.speed * MIN_GAIN => {
                        report.tried.push(Trial { what: c.what.clone(), speed: Some(m.speed), outcome: "not faster".into() });
                        None
                    }
                    Ok(m) => {
                        // Faster once: measure again, so luck does not count.
                        match measure(shared, epoch).await {
                            Ok(m2) if m2.speed >= best.speed * MIN_GAIN => {
                                let speed = m.speed.min(m2.speed);
                                report.tried.push(Trial { what: c.what.clone(), speed: Some(speed), outcome: "kept".into() });
                                Some(Measure { speed, texts: m.texts })
                            }
                            Ok(m2) => {
                                report.tried.push(Trial { what: c.what.clone(), speed: Some(m2.speed), outcome: "not faster the second time".into() });
                                None
                            }
                            Err(e) => {
                                report.tried.push(Trial { what: c.what.clone(), speed: None, outcome: format!("did not run: {e:#}") });
                                None
                            }
                        }
                    }
                    },
                }
            }
        };
        match outcome {
            Some(m) => {
                let mut sw = shared.lock().unwrap();
                let before = current.clone();
                current = c.learned.clone();
                sw.molt.keep(model, c.what.clone(), before, current.clone(), best.speed, m.speed);
                best = m;
                kept += 1;
                // Started again later (by hand or after a failure), it starts like this.
                if let Some(p) = sw.pipelines.iter_mut().find(|p| p.epoch == epoch) {
                    p.request = Some(kept_request(&original, &current));
                    p.tuned = true;
                }
            }
            None => {
                // Back to the best so far.
                set_doing(shared, format!("Putting {} back…", crate::models::display_name(model)));
                match restart(shared, epoch, model, kept_request(&original, &current)).await {
                    Ok(e) => {
                        epoch = e;
                        let mut sw = shared.lock().unwrap();
                        if let Some(p) = sw.pipelines.iter_mut().find(|p| p.epoch == epoch) {
                            p.tuned = current != started_as || p.tuned;
                        }
                    }
                    Err(e) => {
                        report.note = Some(format!("Could not put the model back: {e:#}"));
                        break;
                    }
                }
            }
        }
    }
    let summary = match kept {
        0 if report.tried.is_empty() => format!("{}: nothing to try.", crate::models::display_name(model)),
        0 => format!("{}: tried {} changes; none was faster.", crate::models::display_name(model), report.tried.len()),
        n => format!("{}: kept {n} change{}, {:.1} → {:.1} words/s.", crate::models::display_name(model), if n == 1 { "" } else { "s" }, report.speed.unwrap_or(0.0), best.speed),
    };
    if report.note.is_none() {
        report.note = Some(summary.clone());
    }
    let mut sw = shared.lock().unwrap();
    sw.molt.store.tuned_at.insert(model.into(), unix_now());
    sw.molt.store.last_run = Some(report);
    sw.molt.save();
    Ok(summary)
}

fn key(l: &Learned) -> String {
    serde_json::to_string(l).unwrap_or_default()
}

/// A try: exactly this layout and these threads, nothing else learned.
fn trial_request(original: &PipelineRequest, l: &Learned) -> PipelineRequest {
    let mut r = original.clone();
    r.stages = Some(l.specs());
    r.threads = l.threads.iter().map(|(k, v)| (k.clone(), *v)).collect();
    r.plain = true;
    r.add = true;
    r.group = None;
    r.exclude.clear();
    r
}

/// How the model starts from now on: a model laid out by hand keeps its new split; one the
/// planner laid out gets what Molt learned (applied while the planner picks the same devices).
fn kept_request(original: &PipelineRequest, l: &Learned) -> PipelineRequest {
    let mut r = original.clone();
    if r.stages.is_some() {
        r.stages = Some(l.specs());
        r.threads = l.threads.iter().map(|(k, v)| (k.clone(), *v)).collect();
    } else {
        r.threads.clear();
    }
    r.plain = false;
    r.add = true;
    r.group = None;
    r
}

/// Stop a model and start it again with `req`; wait until it is ready. Returns its new epoch.
pub async fn restart(shared: &Shared, epoch: u32, model: &str, req: PipelineRequest) -> Result<u32> {
    {
        let mut sw = shared.lock().unwrap();
        let (gone, keep): (Vec<_>, Vec<_>) = std::mem::take(&mut sw.pipelines).into_iter().partition(|p| p.epoch == epoch || p.group == epoch);
        sw.pipelines = keep;
        sw.copy_groups.remove(&epoch);
        for p in gone {
            pipeline::release(&mut sw, p);
        }
    }
    tokio::time::sleep(Duration::from_millis(500)).await;
    pipeline::start(shared, req).await?;
    let new = {
        let sw = shared.lock().unwrap();
        sw.pipelines.iter().filter(|p| p.model == model).map(|p| p.epoch).max().ok_or_else(|| anyhow!("{model} did not start"))?
    };
    let t0 = Instant::now();
    loop {
        {
            let sw = shared.lock().unwrap();
            let p = sw.pipelines.iter().find(|p| p.epoch == new).ok_or_else(|| anyhow!("{model} stopped while starting"))?;
            if let Some(f) = p.failure() {
                bail!("{f}");
            }
            if p.ready() {
                return Ok(new);
            }
        }
        if t0.elapsed() > Duration::from_secs(START_SECS) {
            bail!("not ready after {} minutes", START_SECS / 60);
        }
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
}

/// Put a model back as `l` says (an undo), if it is running and differs.
pub async fn apply(shared: &Shared, model: &str, l: &Learned) -> Result<bool> {
    let (epoch, req) = {
        let sw = shared.lock().unwrap();
        let Some(p) = sw.models().into_iter().find(|p| p.model == model && p.group == p.epoch) else { return Ok(false) };
        let Some(req) = p.request.clone() else { return Ok(false) };
        let now = Learned::of(p);
        let differs = if l.stages.is_empty() { p.tuned } else { now.stages != l.stages || now.threads != l.threads };
        if !differs {
            return Ok(false);
        }
        (p.epoch, req)
    };
    let mut r = req.clone();
    if l.stages.is_empty() {
        // Nothing learned: as the planner lays it out (or as it was laid out by hand at first).
        r.threads.clear();
        r.plain = req.stages.is_none();
    } else {
        r = kept_request(&req, l);
    }
    r.add = true;
    r.group = None;
    let e = restart(shared, epoch, model, r).await?;
    let mut sw = shared.lock().unwrap();
    if let Some(p) = sw.pipelines.iter_mut().find(|p| p.epoch == e) {
        p.tuned = !l.stages.is_empty() || !l.threads.is_empty();
        if let Some(rq) = p.request.as_mut() {
            rq.plain = false;
        }
    }
    Ok(true)
}

/// Wait (up to ~15 s) until every stage of the model has reported its time per word.
async fn timings(shared: &Shared, epoch: u32) {
    for _ in 0..50 {
        {
            let sw = shared.lock().unwrap();
            let Some(p) = sw.pipelines.iter().find(|p| p.epoch == epoch) else { return };
            let known = p.stages.iter().enumerate().filter(|(_, s)| s.layer_end > s.layer_start).all(|(i, s)| if i == 0 { p.local_stats.as_ref().and_then(|st| st.decode_ms()).is_some() } else { s.ms.is_some() });
            if known {
                return;
            }
        }
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
}

pub struct Measure {
    /// Words per second while writing (after the first word).
    pub speed: f64,
    /// Each prompt followed by the reply written for it, and where the reply starts.
    pub texts: Vec<(Vec<u32>, usize)>,
}

/// The share of predictions that agree (1.0 when there are none to compare: nothing to tell).
fn agreement(a: &[u32], b: &[u32]) -> f64 {
    if a.is_empty() || a.len() != b.len() {
        return if a.len() == b.len() { 1.0 } else { 0.0 };
    }
    a.iter().zip(b).filter(|(x, y)| x == y).count() as f64 / a.len() as f64
}

/// Predict the next word at every `CHECK_EVERY`-th place of each reference reply (all at once:
/// the head queues what does not fit in the ring).
async fn check(shared: &Shared, epoch: u32, texts: &[(Vec<u32>, usize)]) -> Result<Vec<u32>> {
    let (head, settings) = {
        let sw = shared.lock().unwrap();
        let p = sw.pipelines.iter().find(|p| p.epoch == epoch).ok_or_else(|| anyhow!("the model stopped"))?;
        (p.head.clone().ok_or_else(|| anyhow!("not ready"))?, p.request_settings)
    };
    let greedy = settings.then(clamor_engine_ggml::Sampling::default);
    let mut set = tokio::task::JoinSet::new();
    let mut n = 0;
    for (text, start) in texts {
        for i in (*start..text.len()).step_by(CHECK_EVERY) {
            let (head, prefix, slot) = (head.clone(), text[..i].to_vec(), n);
            n += 1;
            set.spawn(async move { (slot, crate::generate::run_with(head, prefix, 1, None, greedy, None, |_| {}).await) });
        }
    }
    let mut out = vec![0u32; n];
    while let Some(r) = set.join_next().await {
        let (slot, r) = r?;
        if let Some(e) = r.error {
            bail!("{e}");
        }
        out[slot] = r.tokens.first().copied().unwrap_or(u32::MAX);
    }
    Ok(out)
}

const PROMPTS: [&str; 2] = ["Write two sentences about the sea.", "List three uses for a paperclip."];

/// Measure a running model: a short warm-up, then each prompt, greedy.
async fn measure(shared: &Shared, epoch: u32) -> Result<Measure> {
    let (head, tok, settings, n_ctx) = {
        let sw = shared.lock().unwrap();
        let p = sw.pipelines.iter().find(|p| p.epoch == epoch).ok_or_else(|| anyhow!("the model stopped"))?;
        (p.head.clone().ok_or_else(|| anyhow!("not ready"))?, p.tokenizer.clone(), p.request_settings, p.n_ctx)
    };
    // Same words only means something when the words are chosen the same way every time.
    let greedy = settings.then(clamor_engine_ggml::Sampling::default);
    let prompts: Vec<Vec<u32>> = match &tok {
        Some(t) => PROMPTS
            .iter()
            .map(|q| clamor_engine_ggml::encode_chat(t, &[clamor_engine_ggml::ChatMessage { role: "user".into(), content: q.to_string(), ..Default::default() }]))
            .collect::<std::result::Result<_, _>>()
            .map_err(|e| anyhow!("{e}"))?,
        None => vec![vec![1, 2, 3, 4], vec![5, 6, 7, 8]],
    };
    let words = env_u64("CLAMOR_TEST_MOLT_WORDS").map(|v| v as u32).unwrap_or(MEASURE_WORDS);
    let room = |p: &Vec<u32>| n_ctx.saturating_sub(p.len() as u32).min(words);
    let _ = crate::generate::run_with(head.clone(), prompts[0].clone(), room(&prompts[0]).min(16), None, greedy, tok.clone(), |_| {}).await;
    let (mut n, mut secs, mut out) = (0.0, 0.0, Vec::new());
    for p in &prompts {
        let r = crate::generate::run_with(head.clone(), p.clone(), room(p), None, greedy, tok.clone(), |_| {}).await;
        if let Some(e) = r.error {
            bail!("{e}");
        }
        if let Some(rate) = r.decode_tok_s.filter(|v| *v > 0.0 && r.tokens.len() > 1) {
            let k = (r.tokens.len() - 1) as f64;
            n += k;
            secs += k / rate;
        }
        out.push(([p.clone(), r.tokens].concat(), p.len()));
    }
    if secs <= 0.0 {
        bail!("the model wrote too little to measure");
    }
    {
        let sw = shared.lock().unwrap();
        let layout: Vec<String> = sw.pipelines.iter().find(|p| p.epoch == epoch).map(|p| p.stages.iter().map(|s| format!("{}:{}..{}", s.node, s.layer_start, s.layer_end)).collect()).unwrap_or_default();
        println!("molt: epoch {epoch} [{}] {:.1} words/s", layout.join(" "), n / secs);
    }
    Ok(Measure { speed: n / secs, texts: out })
}

// ---------------------------------------------------------------- what to try

pub struct Candidate {
    pub what: String,
    pub learned: Learned,
}

/// Changes worth trying, most promising first: layers moved off the slowest device (whose part
/// takes the longest per word) to a neighbour, then one thread fewer on a slow processor stage.
fn candidates(sw: &crate::coordinator::Swarm, p: &Pipeline) -> Vec<Candidate> {
    let skip = &sw.molt.store.settings.skip_devices;
    let base = Learned::of(p);
    let n = p.stages.len();
    // Time per word of each stage's part (ms), when known.
    let ms: Vec<Option<f64>> = p.stages.iter().enumerate().map(|(i, s)| if i == 0 { p.local_stats.as_ref().and_then(|st| st.decode_ms()) } else { s.ms }.map(f64::from)).collect();
    let mut order: Vec<usize> = (0..n).filter(|i| p.stages[*i].layer_end > p.stages[*i].layer_start).collect();
    order.sort_by(|a, b| ms[*b].unwrap_or(0.0).total_cmp(&ms[*a].unwrap_or(0.0)));
    let step = (p.n_layer / 8).max(1);
    let steps: Vec<u32> = if step > 1 { vec![step, (step / 2).max(1)] } else { vec![1] };
    let mut out = Vec::new();
    for &slow in &order {
        let s = &p.stages[slow];
        if skip.contains(&s.node.0) {
            continue;
        }
        // Neighbours in layer order (stages are in layer order); the faster one first.
        let mut nbrs: Vec<usize> = [slow.checked_sub(1), (slow + 1 < n).then_some(slow + 1)].into_iter().flatten().filter(|j| !skip.contains(&p.stages[*j].node.0)).collect();
        nbrs.sort_by(|a, b| ms[*a].unwrap_or(0.0).total_cmp(&ms[*b].unwrap_or(0.0)));
        for &to in &nbrs {
            for &k in &steps {
                let (have, _) = (s.layer_end - s.layer_start, ());
                if have <= k {
                    continue;
                }
                let mut l = base.clone();
                if to < slow {
                    // The slow stage's first k layers go to the stage before it.
                    l.stages[to].layers[1] += k;
                    l.stages[slow].layers[0] += k;
                } else {
                    l.stages[slow].layers[1] -= k;
                    l.stages[to].layers[0] -= k;
                }
                // Gemma 4's shared caches: those layers stay with the last stage.
                if l.stages[n - 1].layers[0] > p.tail_block {
                    continue;
                }
                let what = format!("Moved {k} layer{} from {} to {}", if k == 1 { "" } else { "s" }, name(sw, &s.node.0), name(sw, &p.stages[to].node.0));
                out.push(Candidate { what, learned: l });
            }
        }
        // A processor stage: one thread fewer (never more than the owner's share).
        if s.device.is_none() {
            if let Some(e) = sw.nodes.get(&s.node) {
                let understands = s.node == sw.coordinator || e.build.as_ref().is_some_and(|b| b.features.iter().any(|f| f == "threads"));
                let now = p.threads.get(&s.node.0).copied().unwrap_or_else(|| crate::neighbour::threads_for(&e.report.policy, 0, e.report.info.perf_cores.unwrap_or(e.report.info.cpu_threads.max(1)) as usize) as u32);
                if understands && now >= 2 {
                    let mut l = base.clone();
                    l.threads.insert(s.node.0.clone(), now - 1);
                    out.push(Candidate { what: format!("{}: {} instead of {now}", name(sw, &s.node.0), if now - 1 == 1 { "1 thread".to_string() } else { format!("{} threads", now - 1) }), learned: l });
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn st(node: &str, a: u32, b: u32, d: Option<&str>) -> LearnedStage {
        LearnedStage { node: node.into(), layers: [a, b], device: d.map(Into::into) }
    }

    #[test]
    fn a_learned_layout_applies_only_to_the_same_devices() {
        let l = Learned { stages: vec![st("c", 0, 0, None), st("a", 0, 5, Some("Vulkan0")), st("b", 5, 8, None)], threads: Default::default() };
        let planned = vec![(NodeId("c".into()), 0, 0), (NodeId("a".into()), 0, 4), (NodeId("b".into()), 4, 8)];
        let mut gpus = HashMap::new();
        gpus.insert(NodeId("a".into()), "Vulkan0".to_string());
        assert_eq!(l.layout_for(&planned, &gpus, 8).unwrap()[1], (NodeId("a".into()), 0, 5));
        // Another GPU, other devices, another order, another model size: the planner's.
        assert!(l.layout_for(&planned, &HashMap::new(), 8).is_none());
        let other = vec![(NodeId("c".into()), 0, 0), (NodeId("b".into()), 0, 4), (NodeId("a".into()), 4, 8)];
        assert!(l.layout_for(&other, &gpus, 8).is_none());
        assert!(l.layout_for(&planned, &gpus, 12).is_none());
    }

    #[test]
    fn agreement_counts_matching_predictions() {
        let a: Vec<u32> = (0..40).collect();
        let mut b = a.clone();
        b[30] = 99; // one near-tie flipped by rounding: still the same answers
        assert!(agreement(&a, &b) >= SAME_SHARE);
        for x in b.iter_mut().take(10) {
            *x = 7; // a broken change: many differ
        }
        assert!(agreement(&a, &b) < SAME_SHARE);
        assert_eq!(agreement(&[1, 2], &[1]), 0.0);
        assert_eq!(agreement(&[], &[]), 1.0);
    }

    #[test]
    fn undo_goes_back_to_before_and_drops_later_changes() {
        let mut m = Molt::default();
        let l0 = Learned::default();
        let l1 = Learned { stages: vec![st("a", 0, 3, None), st("b", 3, 4, None)], threads: Default::default() };
        let mut l2 = l1.clone();
        l2.threads.insert("b".into(), 3);
        m.keep("m.gguf", "one".into(), l0.clone(), l1.clone(), 1.0, 2.0);
        m.keep("m.gguf", "two".into(), l1.clone(), l2.clone(), 2.0, 2.5);
        m.keep("n.gguf", "other".into(), l0.clone(), l1.clone(), 1.0, 2.0);
        assert_eq!(m.learned("m.gguf"), Some(l2));
        let (model, now) = m.undo(1).unwrap();
        assert_eq!((model.as_str(), now), ("m.gguf", l0));
        assert_eq!(m.learned("m.gguf"), None, "back to the planner's");
        assert!(m.store.log[1].undone, "the later change built on it");
        assert!(!m.store.log[2].undone, "another model's change stays");
        assert!(m.undo(2).is_err());
        assert_eq!(m.undo_all(), vec!["n.gguf".to_string()]);
    }

    #[test]
    fn night_window_follows_the_admins_clock() {
        let s = Settings { window: Window::Night, tz_offset_min: -300, ..Default::default() };
        // 07:00 UTC = 02:00 at UTC-5.
        assert!(s.in_window(7 * 3600));
        assert!(!s.in_window(12 * 3600));
        assert!(Settings::default().in_window(12 * 3600));
    }
}

// ---------------------------------------------------------------- the dashboard's API

use crate::access::Caller;
use crate::people::Role;
use axum::extract::{Json, State};
use axum::http::StatusCode;
use axum::Extension;
use serde_json::{json, Value};

type ApiResult = std::result::Result<Json<Value>, (StatusCode, String)>;

/// What Molt did and is doing: settings, the log (newest first), each running model's speed-up,
/// the last run and the job queue.
pub async fn status(State(shared): State<Shared>, Extension(caller): Extension<Caller>) -> Json<Value> {
    let sw = shared.lock().unwrap();
    let m = &sw.molt;
    let log: Vec<Value> = m.store.log.iter().rev().map(|c| json!({ "id": c.id, "model": c.model, "display": crate::models::display_name(&c.model), "when": c.when, "what": c.what, "before_speed": c.before_speed, "after_speed": c.after_speed, "undone": c.undone,
        // Undoing it also undoes these later changes to the same model.
        "later": m.store.log.iter().filter(|x| x.model == c.model && x.id > c.id && !x.undone).count() })).collect();
    // Per running model: from the first kept change's speed to the latest's.
    let models: Vec<Value> = sw.models().into_iter().filter(|p| p.group == p.epoch).map(|p| {
        let live: Vec<&Change> = m.store.log.iter().filter(|c| c.model == p.model && !c.undone).collect();
        json!({ "model": p.model, "display": crate::models::display_name(&p.model), "tuned": p.tuned, "changes": live.len(),
            "from": live.first().map(|c| c.before_speed), "to": live.last().map(|c| c.after_speed) })
    }).collect();
    // The caller's own devices (each owner decides for theirs).
    let mine: Vec<Value> = sw.nodes.iter().filter(|(id, e)| crate::portal::device_person(&sw, id, e).as_deref() == Some(caller.person.as_str())).map(|(id, _)| json!({ "id": id, "on": !m.store.settings.skip_devices.contains(&id.0) })).collect();
    Json(json!({
        "on": m.store.settings.on, "window": m.store.settings.window, "skip_devices": m.store.settings.skip_devices,
        "doing": m.doing, "log": log, "models": models, "last_run": m.store.last_run, "devices": mine,
        "queue": m.jobs.queue, "recent": m.jobs.recent, "min_gain": MIN_GAIN,
        "can_change": caller.role >= Role::Admin,
    }))
}

#[derive(Deserialize)]
pub struct SettingsReq {
    on: Option<bool>,
    window: Option<Window>,
    tz_offset_min: Option<i32>,
}

pub async fn set_settings(State(shared): State<Shared>, Json(r): Json<SettingsReq>) -> ApiResult {
    let mut sw = shared.lock().unwrap();
    let s = &mut sw.molt.store.settings;
    if let Some(on) = r.on {
        s.on = on;
    }
    if let Some(w) = r.window {
        s.window = w;
    }
    if let Some(tz) = r.tz_offset_min {
        s.tz_offset_min = tz.clamp(-14 * 60, 14 * 60);
    }
    if !sw.molt.store.settings.on {
        // Switched off: what was waiting does not run.
        sw.molt.jobs.queue.retain(|j| j.asked);
    }
    sw.molt.save();
    Ok(Json(json!({ "ok": true })))
}

#[derive(Deserialize, Default)]
pub struct RunReq {
    model: Option<String>,
}

/// "Run now": tune at once (as soon as no request is being answered), even when switched off.
pub async fn run_now(State(shared): State<Shared>, body: axum::body::Bytes) -> ApiResult {
    let r: RunReq = if body.is_empty() { RunReq::default() } else { serde_json::from_slice(&body).map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))? };
    let mut sw = shared.lock().unwrap();
    if sw.molt.jobs.queue.iter().any(|j| j.asked) || sw.molt.doing.is_some() {
        return Err((StatusCode::CONFLICT, "Molt is already on it".into()));
    }
    let id = sw.molt.jobs.add(JobKind::Tune { model: r.model }, true);
    Ok(Json(json!({ "job": id })))
}

#[derive(Deserialize)]
pub struct UndoReq {
    id: Option<u64>,
    #[serde(default)]
    all: bool,
}

/// Undo one change (and later ones to the same model) or all of them. A running model goes back
/// at once: it reloads.
pub async fn undo(State(shared): State<Shared>, Json(r): Json<UndoReq>) -> ApiResult {
    if shared.lock().unwrap().molt.doing.is_some() {
        return Err((StatusCode::CONFLICT, "Molt is trying something right now: undo when it has finished".into()));
    }
    let back: Vec<(String, Learned)> = {
        let mut sw = shared.lock().unwrap();
        if r.all {
            sw.molt.undo_all().into_iter().map(|m| (m, Learned::default())).collect()
        } else {
            let id = r.id.ok_or((StatusCode::BAD_REQUEST, "which change?".into()))?;
            vec![sw.molt.undo(id).map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?]
        }
    };
    let mut reloading = Vec::new();
    {
        let sw = shared.lock().unwrap();
        for (m, _) in &back {
            if sw.models().iter().any(|p| &p.model == m) {
                reloading.push(m.clone());
            }
        }
    }
    let s = shared.clone();
    tokio::spawn(async move {
        for (m, l) in back {
            s.lock().unwrap().molt.doing = Some(format!("Putting {} back…", crate::models::display_name(&m)));
            if let Err(e) = apply(&s, &m, &l).await {
                println!("molt: putting {m} back: {e:#}");
            }
            s.lock().unwrap().molt.doing = None;
        }
    });
    Ok(Json(json!({ "ok": true, "reloading": reloading })))
}

#[derive(Deserialize)]
pub struct DeviceReq {
    id: String,
    on: bool,
}

/// "Let Molt tune this device": its owner's (or an admin's) choice.
pub async fn set_device(State(shared): State<Shared>, Extension(caller): Extension<Caller>, Json(r): Json<DeviceReq>) -> ApiResult {
    let mut sw = shared.lock().unwrap();
    let id = NodeId(r.id.clone());
    if caller.role < Role::Admin {
        let entry = sw.nodes.get(&id).ok_or((StatusCode::NOT_FOUND, format!("unknown device {}", r.id)))?;
        if crate::portal::device_person(&sw, &id, entry).as_deref() != Some(caller.person.as_str()) {
            return Err((StatusCode::FORBIDDEN, "only the device's owner (or an admin) can change that".into()));
        }
    }
    if r.on {
        sw.molt.store.settings.skip_devices.remove(&r.id);
    } else {
        sw.molt.store.settings.skip_devices.insert(r.id);
    }
    sw.molt.save();
    Ok(Json(json!({ "ok": true })))
}
