//! Ring pipeline stages.
//!
//! ```text
//!   head (stage 0) --acts--> mid --acts--> ... --acts--> tail
//!      ^                                                   |
//!      +------------------------- token -------------------+
//! ```
//!
//! The head embeds tokens and owns the request table; the tail samples the next token and sends
//! it straight back to the head. Each stage listens for its upstream and connects to its
//! downstream, so any start order works. With a single stage there is no network at all.

use crate::frame::{Acts, Frame, Kind, FLAG_EOS};
use crate::link::{Link, LinkParams};
use anyhow::{anyhow, bail, Result};
use std::collections::{HashMap, HashSet, VecDeque};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::net::TcpListener;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Solo,
    Head,
    Mid,
    Tail,
}

pub fn role_of(index: u32, count: u32) -> Role {
    match (index, count) {
        (_, 1) => Role::Solo,
        (0, _) => Role::Head,
        (i, n) if i + 1 == n => Role::Tail,
        _ => Role::Mid,
    }
}

pub struct StageConfig {
    pub stage_index: u32,
    pub stage_count: u32,
    /// Bumped by the coordinator on every re-plan. Frames from another epoch are dropped.
    pub epoch: u32,
    pub session: u64,
    /// Next stage in the ring (the head, for the tail). `None` only for a single stage.
    pub downstream: Option<SocketAddr>,
    /// Data frames buffered per link.
    pub window: u32,
    pub connect_timeout: Duration,
    /// The head fails a request that makes no progress for this long (a stage froze, or a
    /// link half-died). Generous: a slow device can take minutes over a long prompt.
    pub stall_timeout: Duration,
    /// Encrypt both links (pinned neighbour certificates). None: plain TCP (tests only).
    pub tls: Option<Arc<crate::link::LinkTls>>,
}

/// Default for `StageConfig::stall_timeout`.
pub const DEFAULT_STALL_TIMEOUT: Duration = Duration::from_secs(300);

/// Rows that take the place of the head's word embeddings at positions `at..` (a picture's image
/// words: the image encoder's output). They stay on the head's device; the other stages learn
/// only where they are, from the request's settings.
#[derive(Debug, Clone)]
pub struct InputRows {
    pub at: u32,
    pub rows: Vec<f32>,
}

pub enum StageInput<'a> {
    Tokens(&'a [u32]),
    Acts(Acts),
}

pub enum StageOutput {
    Acts(Acts),
    Token { id: u32, eos: bool },
    /// An embedding model's tail: the text's vector (the request ends with it).
    Vector(Vec<f32>),
}

/// The inference engine behind a stage. Called from a blocking-safe context, one call at a time.
pub trait StageExecutor: Send + 'static {
    /// Run this stage's layers. `pos` is the position of the first token in the input.
    fn forward(&mut self, request: u64, pos: u32, input: StageInput<'_>) -> Result<StageOutput>;
    /// Free per-request state (KV cache). Must tolerate unknown ids.
    fn release(&mut self, request: u64);
    /// A request's settings, sent by the head ahead of its first data (opaque to the ring; the
    /// tail's executor reads them: how it picks words). Stages that do not sample ignore them.
    fn set_params(&mut self, _request: u64, _params: &[u8]) {}
    /// The head's rows for a request (pictures), before its first data. Stages that cannot take
    /// them say so, and the request fails.
    fn set_inputs(&mut self, _request: u64, _rows: Vec<InputRows>) -> Result<()> {
        bail!("this model cannot take pictures")
    }
    /// Speculative decoding, on the tail: run a batch (the last word, then the draft's
    /// `guesses`) and return the words this model keeps: the guesses it agrees with, then its
    /// own (with whether it is an end token). Stages that cannot, say so.
    fn forward_verify(&mut self, _request: u64, _pos: u32, _input: StageInput<'_>, _guesses: &[u32]) -> Result<Vec<(u32, bool)>> {
        bail!("this stage cannot check a draft's guesses")
    }
}

/// Speculative decoding, at the head: a small model of the same family that guesses the next
/// words cheaply. One trip round the ring then checks them all.
pub trait Drafter: Send + 'static {
    /// Up to `n` guesses for what follows `tokens` (the request's prompt and words so far).
    fn guess(&mut self, request: u64, tokens: &[u32], n: usize) -> Vec<u32>;
    /// Forget a finished request.
    fn release(&mut self, request: u64);
}

/// A drafter for the head, and how many words it guesses per trip.
pub struct DraftConfig {
    pub drafter: Box<dyn Drafter>,
    pub guesses: usize,
    /// The context size: no batch may reach past it.
    pub n_ctx: u32,
    /// Guess only while it is measured faster (`Pacer`); false guesses every step (tests).
    pub paced: bool,
}

#[derive(Default)]
pub struct StageStats {
    pub frames_in: AtomicU64,
    pub frames_out: AtomicU64,
    pub bytes_in: AtomicU64,
    pub bytes_out: AtomicU64,
    pub compute_ns: AtomicU64,
    pub dropped_stale: AtomicU64,
    /// Both ring links are up (a one-stage ring has none: linked from the start).
    pub linked: std::sync::atomic::AtomicBool,
    /// Wakes `wait_linked`.
    pub linked_notify: tokio::sync::Notify,
    /// Why the last try to reach the downstream stage failed (while it is not linked yet).
    pub link_error: std::sync::Mutex<Option<String>>,
    /// Recent time to compute one word (a one-token step), averaged (ns).
    pub decode_ns: AtomicU64,
    /// At the head: recent time for one word to go round the ring, sent to token back (ns).
    pub round_ns: AtomicU64,
    /// Speculative decoding, at the head: guesses sent round the ring, and how many were kept.
    pub guessed: AtomicU64,
    pub kept: AtomicU64,
    /// Recent time per word written (ns): with the draft's guesses, and without.
    pub word_ns_drafting: AtomicU64,
    pub word_ns_plain: AtomicU64,
    /// Guessing is in use now (on, and measured faster here).
    pub drafting_now: std::sync::atomic::AtomicBool,
    /// The largest |value| this stage has sent to the next one (f32 bits; infinite if it sent
    /// something that was not a number). How close a model comes to f16's limit, in Diagnostics.
    pub sent_max: std::sync::atomic::AtomicU32,
}

/// A moving average: each new sample counts 1/8.
fn average_in(cell: &AtomicU64, sample: u64) {
    let old = cell.load(Relaxed);
    cell.store(if old == 0 { sample } else { (old * 7 + sample) / 8 }, Relaxed);
}

impl StageStats {
    /// Recent milliseconds this stage spends on one word (None before it has made one).
    pub fn decode_ms(&self) -> Option<f32> {
        Some(self.decode_ns.load(Relaxed)).filter(|n| *n > 0).map(|n| n as f32 / 1e6)
    }

    /// At the head: recent milliseconds for one word to go round the ring.
    pub fn round_ms(&self) -> Option<f32> {
        Some(self.round_ns.load(Relaxed)).filter(|n| *n > 0).map(|n| n as f32 / 1e6)
    }

    /// The largest |value| sent to the next stage so far (None before any).
    pub fn sent_max(&self) -> Option<f32> {
        Some(f32::from_bits(self.sent_max.load(Relaxed))).filter(|v| *v > 0.0)
    }

    fn note_sent(&self, a: &Acts) {
        let v = crate::codec::largest_value(a.dtype, &a.data, a.scale);
        // Non-negative floats order like their bits.
        self.sent_max.fetch_max(v.to_bits(), Relaxed);
    }

    pub fn is_linked(&self) -> bool {
        self.linked.load(Relaxed)
    }

    /// Wait until both links are up.
    pub async fn wait_linked(&self) {
        loop {
            let n = self.linked_notify.notified();
            if self.is_linked() {
                return;
            }
            n.await;
        }
    }

    fn set_linked(&self) {
        self.linked.store(true, Relaxed);
        *self.link_error.lock().unwrap() = None;
        self.linked_notify.notify_waiters();
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DoneReason {
    MaxTokens,
    Eos,
    Cancelled,
    Failed(String),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    Token { id: u32, pos: u32 },
    /// An embedding model's vector for the text; `Done(Eos)` follows.
    Vector(Vec<f32>),
    Done(DoneReason),
}

enum HeadCmd {
    Submit { req: u64, prompt: Vec<u32>, max_new: u32, params: Option<bytes::Bytes>, rows: Vec<InputRows>, out: mpsc::UnboundedSender<Event>, busy: Busy },
    Cancel(u64),
    /// Speculative decoding on or off (the drafter stays loaded).
    Drafting(bool),
}

#[derive(Clone)]
pub struct HeadHandle {
    cmd: mpsc::UnboundedSender<HeadCmd>,
    next_req: Arc<AtomicU64>,
    /// Requests submitted and not finished (waiting or being written): how busy this ring is.
    active: Arc<std::sync::atomic::AtomicU32>,
}

/// One request counted in `HeadHandle::active` until it is dropped: it travels with the request
/// (submitted, waiting, running), so every way a request ends counts it out.
struct Busy(Arc<std::sync::atomic::AtomicU32>);
impl Busy {
    fn new(n: &Arc<std::sync::atomic::AtomicU32>) -> Busy {
        n.fetch_add(1, Relaxed);
        Busy(n.clone())
    }
}
impl Drop for Busy {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Relaxed);
    }
}

impl HeadHandle {
    /// Start generating. Events stream on the returned channel and end with `Event::Done`.
    pub fn submit(&self, prompt: Vec<u32>, max_new: u32) -> (u64, mpsc::UnboundedReceiver<Event>) {
        self.submit_with(prompt, max_new, None)
    }

    /// `submit`, with settings for the tail (see `StageExecutor::set_params`). Only for rings
    /// whose stages all understand them.
    pub fn submit_with(&self, prompt: Vec<u32>, max_new: u32, params: Option<bytes::Bytes>) -> (u64, mpsc::UnboundedReceiver<Event>) {
        self.submit_full(prompt, max_new, params, Vec::new())
    }

    /// `submit_with`, and rows for the head (pictures; see `StageExecutor::set_inputs`). Their
    /// places must also be in `params`, for the other stages.
    pub fn submit_full(&self, prompt: Vec<u32>, max_new: u32, params: Option<bytes::Bytes>, rows: Vec<InputRows>) -> (u64, mpsc::UnboundedReceiver<Event>) {
        let req = self.next_req.fetch_add(1, Relaxed);
        let (tx, rx) = mpsc::unbounded_channel();
        let busy = Busy::new(&self.active);
        if let Err(e) = self.cmd.send(HeadCmd::Submit { req, prompt, max_new, params, rows, out: tx, busy }) {
            if let HeadCmd::Submit { out, .. } = e.0 {
                let _ = out.send(Event::Done(DoneReason::Failed("pipeline stopped".into())));
            }
        }
        (req, rx)
    }

    /// Requests submitted and not yet finished.
    pub fn active(&self) -> u32 {
        self.active.load(Relaxed)
    }

    /// Turn speculative decoding on or off for the next steps (when the ring has a drafter).
    pub fn set_drafting(&self, on: bool) {
        let _ = self.cmd.send(HeadCmd::Drafting(on));
    }

    pub fn cancel(&self, req: u64) {
        let _ = self.cmd.send(HeadCmd::Cancel(req));
    }
}

pub struct StageHandle {
    pub role: Role,
    pub head: Option<HeadHandle>,
    pub stats: Arc<StageStats>,
    pub task: JoinHandle<Result<()>>,
}

impl StageHandle {
    pub fn stop(&self) {
        self.task.abort();
    }
}

/// Start a stage. Returns immediately; the links come up in the background.
pub fn run_stage<E: StageExecutor>(cfg: StageConfig, listener: TcpListener, exec: E) -> StageHandle {
    run_stage_with(cfg, listener, exec, None)
}

/// `run_stage`, with a drafter at the head (speculative decoding; every stage of the ring must
/// understand Draft and Tokens frames).
pub fn run_stage_with<E: StageExecutor>(cfg: StageConfig, listener: TcpListener, exec: E, draft: Option<DraftConfig>) -> StageHandle {
    let role = role_of(cfg.stage_index, cfg.stage_count);
    let stats = Arc::new(StageStats::default());
    let (head, cmd_rx) = match role {
        Role::Head | Role::Solo => {
            let (tx, rx) = mpsc::unbounded_channel();
            (Some(HeadHandle { cmd: tx, next_req: Arc::new(AtomicU64::new(1)), active: Default::default() }), Some(rx))
        }
        _ => (None, None),
    };
    let task = tokio::spawn(stage_main(cfg, listener, exec, role, stats.clone(), cmd_rx, draft));
    StageHandle { role, head, stats, task }
}

async fn stage_main<E: StageExecutor>(cfg: StageConfig, listener: TcpListener, exec: E, role: Role, stats: Arc<StageStats>, cmd_rx: Option<mpsc::UnboundedReceiver<HeadCmd>>, draft: Option<DraftConfig>) -> Result<()> {
    let (up, down) = if role == Role::Solo {
        stats.set_linked();
        (None, None)
    } else {
        let params = LinkParams { epoch: cfg.epoch, session: cfg.session, stage: cfg.stage_index, window: cfg.window };
        let addr = cfg.downstream.ok_or_else(|| anyhow!("stage {} has no downstream address", cfg.stage_index))?;
        // Accept and connect concurrently: every stage does both, so a sequential order would deadlock.
        let tls = cfg.tls.as_deref();
        // The downstream stage may still be downloading or loading its layers: keep trying (in
        // short rounds, noting why each failed) until `connect_timeout`.
        let connect = async {
            let deadline = Instant::now() + cfg.connect_timeout;
            loop {
                let round = deadline.saturating_duration_since(Instant::now()).min(Duration::from_secs(2));
                match Link::connect(addr, params, round, tls).await {
                    Ok(l) => return Ok(l),
                    Err(e) if Instant::now() >= deadline => return Err(e),
                    Err(e) => *stats.link_error.lock().unwrap() = Some(e.to_string()),
                }
            }
        };
        let (up, down) = tokio::try_join!(Link::accept(&listener, params, tls), connect)?;
        stats.set_linked();
        (Some(up), Some(down))
    };
    match role {
        Role::Solo | Role::Head => head_loop(cfg, exec, up, down, cmd_rx.expect("head has a command channel"), stats, draft).await,
        Role::Mid | Role::Tail => worker_loop(cfg, exec, role, up.expect("worker has upstream"), down.expect("worker has downstream"), stats).await,
    }
}

struct ReqState {
    generated: u32,
    max_new: u32,
    out: mpsc::UnboundedSender<Event>,
    /// Last time this request moved forward (sent on, or a token back).
    progress: Instant,
    /// When its latest one-word step left the head (to time the trip round the ring).
    step_sent: Option<Instant>,
    /// Its prompt and words so far (kept only when drafting: the drafter guesses from them).
    tokens: Vec<u32>,
    /// Guesses in its batch going round now.
    guessing: u32,
    _busy: Busy,
}

struct Pending {
    req: u64,
    prompt: Vec<u32>,
    max_new: u32,
    params: Option<bytes::Bytes>,
    rows: Vec<InputRows>,
    out: mpsc::UnboundedSender<Event>,
    busy: Busy,
}

/// Every active request has exactly one frame in flight (activations going round, or a token
/// coming back). Capping active requests at the link window therefore guarantees no link ever
/// needs more credit than it has, so the ring cannot deadlock with the head blocked sending
/// while the tail is blocked sending to the head. Extra requests wait here.
struct Head<E> {
    cfg: StageConfig,
    exec: E,
    down: Option<Link>,
    reqs: HashMap<u64, ReqState>,
    pending: VecDeque<Pending>,
    max_active: usize,
    stats: Arc<StageStats>,
    /// Solo mode (one stage): the next decode steps, taken one at a time by the head's loop, so
    /// commands are heard between tokens.
    solo_next: VecDeque<(u64, u32, Vec<u32>)>,
    /// Speculative decoding: guesses each one-word step (while `drafting`, and while it is
    /// measured faster: `Pacer`).
    draft: Option<DraftConfig>,
    drafting: bool,
    pacer: Pacer,
}

/// Guessing helps only when a trip round the ring costs more than the draft's guesses (slow
/// links, a much smaller draft); on one device with a draft a quarter of the model's size it made
/// replies slower. So the head measures time per word both ways, tries the other way briefly now
/// and then, and guesses only while that is faster.
struct Pacer {
    /// Steps taken in the current mode, and the mode.
    steps: u32,
    guessing: bool,
    /// Steps per trial of the other mode, and between trials.
    trial: u32,
    every: u32,
    /// In a trial of the mode that lost last time.
    trying: bool,
    /// Steps between trials of guessing while it keeps losing: doubles after each losing trial
    /// (up to MAX_WAIT), back to `every` once it wins. A trial that loses costs real time (on
    /// one swarm, 8 guessing steps cost 1.6 s), so retrying every 64 steps forever made a model
    /// where guessing never pays about 20% slower.
    wait: u32,
}

const MAX_WAIT: u32 = 4096;

impl Pacer {
    fn new() -> Pacer {
        // Start the plain way (it never costs more); try guessing after 16 steps, for 8.
        Pacer { steps: 48, guessing: false, trial: 8, every: 64, trying: false, wait: 64 }
    }

    /// Whether this step guesses. `stats` hold the recent time per word each way.
    fn guess_now(&mut self, stats: &StageStats) -> bool {
        self.steps += 1;
        let limit = if self.trying {
            self.trial
        } else if self.guessing {
            // Trying plain now and then is cheap: no back-off needed.
            self.every
        } else {
            self.wait
        };
        if self.steps > limit {
            self.steps = 1;
            if self.trying {
                // A trial ended: keep whichever way is faster per word (guessing must win by 5%).
                let (d, p) = (stats.word_ns_drafting.load(Relaxed), stats.word_ns_plain.load(Relaxed));
                let tried_guessing = self.guessing;
                self.guessing = match (d, p) {
                    (0, _) => true,
                    (_, 0) => false,
                    (d, p) => d * 100 < p * 95,
                };
                self.trying = false;
                if self.guessing {
                    self.wait = self.every;
                } else if tried_guessing {
                    // It lost again: wait twice as long before the next try.
                    self.wait = (self.wait * 2).min(MAX_WAIT);
                }
            } else {
                // Time to try the other way again (things change: links, load).
                self.guessing = !self.guessing;
                self.trying = true;
            }
        }
        self.guessing
    }
}

impl<E: StageExecutor> Head<E> {
    /// Run the head's layers for `tokens` and push the result downstream. In solo mode the
    /// output is a token; its decode step is queued (solo_next) rather than run here, so the
    /// head's loop hears commands between tokens. Running them all here kept Stop (and other
    /// requests) waiting until the whole reply was written.
    async fn forward(&mut self, req: u64, pos: u32, tokens: Vec<u32>) -> Result<()> {
        let one_word = tokens.len() == 1;
        // The step's time per word includes making the guesses.
        let started = Instant::now();
        // Speculative decoding: the draft's guesses go round with this word.
        let guesses = if one_word { self.guesses_for(req, pos) } else { Vec::new() };
        if let Some(st) = self.reqs.get_mut(&req) {
            st.progress = Instant::now();
            st.step_sent = one_word.then_some(started);
            st.guessing = guesses.len() as u32;
        }
        if !guesses.is_empty() {
            let mut batch = tokens;
            batch.extend(&guesses);
            if self.down.is_none() {
                // One stage: check them here.
                let t0 = Instant::now();
                let res = tokio::task::block_in_place(|| self.exec.forward_verify(req, pos, StageInput::Tokens(&batch), &guesses));
                self.stats.compute_ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
                match res {
                    Ok(kept) => {
                        if let Some(next) = self.on_tokens(req, pos + 1, &kept) {
                            self.solo_next.push_back((req, next.0, next.1));
                        }
                    }
                    Err(e) => self.fail(req, format!("stage {}: {e:#}", self.cfg.stage_index)),
                }
                return Ok(());
            }
            // The guesses travel ahead of the batch (frames on a link stay in order).
            self.down.as_ref().expect("checked").send_ctrl(Frame::draft(self.cfg.epoch, req, pos, &guesses));
            return self.run_batch(req, pos, batch, false).await;
        }
        self.run_batch(req, pos, tokens, one_word).await
    }

    /// Up to the drafter's number of guesses for `req`'s next step at `pos`: never more than
    /// the words it still may write, or than the context holds.
    fn guesses_for(&mut self, req: u64, pos: u32) -> Vec<u32> {
        if self.draft.is_none() || !self.drafting {
            self.stats.drafting_now.store(false, Relaxed);
            return Vec::new();
        }
        let paced = self.draft.as_ref().is_some_and(|d| d.paced);
        let use_it = !paced || self.pacer.guess_now(&self.stats);
        self.stats.drafting_now.store(use_it, Relaxed);
        if !use_it {
            return Vec::new();
        }
        let Some(d) = self.draft.as_mut() else { return Vec::new() };
        let Some(st) = self.reqs.get(&req) else { return Vec::new() };
        let left = st.max_new.saturating_sub(st.generated).saturating_sub(1) as usize;
        let room = d.n_ctx.saturating_sub(pos + 1) as usize;
        let n = d.guesses.min(left).min(room);
        if n == 0 || st.tokens.is_empty() {
            return Vec::new();
        }
        let tokens = &st.tokens;
        let mut g = tokio::task::block_in_place(|| d.drafter.guess(req, tokens, n));
        g.truncate(n);
        g
    }

    /// Several words at once (a checked batch: the kept guesses, then the tail's own word), the
    /// first at `pos`; returns the next step, as `on_token` does.
    fn on_tokens(&mut self, req: u64, pos: u32, words: &[(u32, bool)]) -> Option<(u32, Vec<u32>)> {
        if let Some(t) = self.reqs.get(&req).and_then(|st| st.step_sent) {
            average_in(&self.stats.word_ns_drafting, t.elapsed().as_nanos() as u64 / words.len().max(1) as u64);
        }
        if let Some(st) = self.reqs.get(&req) {
            let guessed = st.guessing as u64;
            self.stats.guessed.fetch_add(guessed, Relaxed);
            self.stats.kept.fetch_add((words.len() as u64).saturating_sub(1).min(guessed), Relaxed);
        }
        let mut next = None;
        for (i, (id, eos)) in words.iter().enumerate() {
            next = Some(self.on_token(req, pos + i as u32, *id, *eos)?);
        }
        next
    }

    async fn run_batch(&mut self, req: u64, pos: u32, tokens: Vec<u32>, one_word: bool) -> Result<()> {
        let mut next = Some((pos, tokens));
        if let Some((pos, toks)) = next.take() {
            let t0 = Instant::now();
            let res = tokio::task::block_in_place(|| self.exec.forward(req, pos, StageInput::Tokens(&toks)));
            let took = t0.elapsed().as_nanos() as u64;
            self.stats.compute_ns.fetch_add(took, Relaxed);
            if one_word {
                average_in(&self.stats.decode_ns, took);
            }
            // An engine error fails this request only; the ring keeps serving the others.
            let out = match res {
                Ok(o) => o,
                Err(e) => {
                    self.fail(req, format!("stage {}: {e:#}", self.cfg.stage_index));
                    return Ok(());
                }
            };
            match out {
                StageOutput::Acts(a) => {
                    self.stats.note_sent(&a);
                    let f = Frame::acts(self.cfg.epoch, req, pos, &a);
                    self.stats.frames_out.fetch_add(1, Relaxed);
                    self.stats.bytes_out.fetch_add(f.payload.len() as u64, Relaxed);
                    self.down.as_ref().ok_or_else(|| anyhow!("head has no downstream"))?.send_data(f).await?;
                }
                StageOutput::Token { id, eos } => {
                    let token_pos = pos + toks.len() as u32;
                    next = self.on_token(req, token_pos, id, eos);
                    if let Some((p, t)) = next.take() {
                        self.solo_next.push_back((req, p, t));
                    }
                }
                StageOutput::Vector(v) => self.on_vector(req, v),
            }
        }
        Ok(())
    }

    /// Record a generated token; returns the next decode step if the request continues.
    fn on_token(&mut self, req: u64, pos: u32, id: u32, eos: bool) -> Option<(u32, Vec<u32>)> {
        let st = self.reqs.get_mut(&req)?; // cancelled or finished: ignore late tokens
        if let Some(t) = st.step_sent.take() {
            average_in(&self.stats.round_ns, t.elapsed().as_nanos() as u64);
            // A one-word step without guesses: time per word the plain way (a guessed step is
            // timed in on_tokens, per word it gave).
            if st.guessing == 0 && self.draft.is_some() {
                average_in(&self.stats.word_ns_plain, t.elapsed().as_nanos() as u64);
            }
        }
        if !st.tokens.is_empty() {
            st.tokens.push(id);
        }
        st.generated += 1;
        st.progress = Instant::now();
        let _ = st.out.send(Event::Token { id, pos });
        let reason = if eos {
            Some(DoneReason::Eos)
        } else if st.generated >= st.max_new {
            Some(DoneReason::MaxTokens)
        } else {
            None
        };
        match reason {
            Some(r) => {
                let _ = st.out.send(Event::Done(r));
                self.finish(req);
                None
            }
            None => Some((pos, vec![id])),
        }
    }

    /// An embedding model's answer: the vector, and the request is done.
    fn on_vector(&mut self, req: u64, v: Vec<f32>) {
        if let Some(st) = self.reqs.get(&req) {
            let _ = st.out.send(Event::Vector(v));
            let _ = st.out.send(Event::Done(DoneReason::Eos));
            self.finish(req);
        }
    }

    /// End a request with `Failed(why)` and free it on every stage.
    fn fail(&mut self, req: u64, why: String) {
        if let Some(st) = self.reqs.get(&req) {
            let _ = st.out.send(Event::Done(DoneReason::Failed(why)));
        }
        self.finish(req);
    }

    /// Drop a request everywhere: local state, then a cancel that ripples down the ring.
    fn finish(&mut self, req: u64) {
        self.reqs.remove(&req);
        self.exec.release(req);
        if let Some(d) = self.draft.as_mut() {
            d.drafter.release(req);
        }
        if let Some(d) = &self.down {
            d.send_ctrl(Frame::ctrl(Kind::Cancel, self.cfg.epoch, req, 0));
        }
    }

    /// Start queued requests while there is room in the ring.
    async fn drain_pending(&mut self) -> Result<()> {
        while self.reqs.len() < self.max_active {
            let Some(p) = self.pending.pop_front() else { break };
            self.reqs.insert(p.req, ReqState { generated: 0, max_new: p.max_new, out: p.out, progress: Instant::now(), step_sent: None, tokens: if self.draft.is_some() { p.prompt.clone() } else { Vec::new() }, guessing: 0, _busy: p.busy });
            // Settings first: this stage keeps them (it may be the tail too), and they go down
            // the ring ahead of the request's first data (frames on a link stay in order).
            if let Some(params) = p.params {
                self.exec.set_params(p.req, &params);
                if let Some(d) = &self.down {
                    d.send_ctrl(Frame::params(self.cfg.epoch, p.req, params));
                }
            }
            if !p.rows.is_empty() {
                if let Err(e) = self.exec.set_inputs(p.req, p.rows) {
                    self.fail(p.req, format!("{e:#}"));
                    continue;
                }
            }
            self.forward(p.req, 0, p.prompt).await?;
        }
        Ok(())
    }

    fn fail_all(&mut self, why: &str) {
        for (_, st) in self.reqs.drain() {
            let _ = st.out.send(Event::Done(DoneReason::Failed(why.to_string())));
        }
        for p in self.pending.drain(..) {
            let _ = p.out.send(Event::Done(DoneReason::Failed(why.to_string())));
        }
    }
}

async fn recv_opt(l: &mut Option<Link>) -> Option<Frame> {
    match l {
        Some(l) => l.recv().await,
        None => std::future::pending().await,
    }
}

async fn head_loop<E: StageExecutor>(cfg: StageConfig, exec: E, mut up: Option<Link>, down: Option<Link>, mut cmd_rx: mpsc::UnboundedReceiver<HeadCmd>, stats: Arc<StageStats>, draft: Option<DraftConfig>) -> Result<()> {
    let max_active = (cfg.window as usize).max(1);
    let mut head = Head { cfg, exec, down, reqs: HashMap::new(), pending: VecDeque::new(), max_active, stats, solo_next: VecDeque::new(), draft, drafting: true, pacer: Pacer::new() };
    let mut watchdog = tokio::time::interval(Duration::from_secs(1).min(head.cfg.stall_timeout));
    let result: Result<()> = async {
        loop {
            tokio::select! {
                // Solo mode: one decode step, then back to listening (requests take turns).
                _ = std::future::ready(()), if !head.solo_next.is_empty() => {
                    if let Some((req, pos, toks)) = head.solo_next.pop_front() {
                        if head.reqs.contains_key(&req) {
                            head.forward(req, pos, toks).await?;
                        }
                    }
                    head.drain_pending().await?;
                }
                _ = watchdog.tick() => {
                    let limit = head.cfg.stall_timeout;
                    let stalled: Vec<u64> = head.reqs.iter().filter(|(_, st)| st.progress.elapsed() > limit).map(|(r, _)| *r).collect();
                    for r in stalled {
                        head.fail(r, format!("no progress for {} s: a stage may have stalled", limit.as_secs()));
                    }
                    head.drain_pending().await?;
                }
                cmd = cmd_rx.recv() => match cmd {
                    None => return Ok(()),
                    Some(HeadCmd::Submit { req, prompt, max_new, params, rows, out, busy }) => {
                        if prompt.is_empty() {
                            let _ = out.send(Event::Done(DoneReason::Failed("empty prompt".into())));
                        } else if max_new == 0 {
                            let _ = out.send(Event::Done(DoneReason::MaxTokens));
                        } else {
                            head.pending.push_back(Pending { req, prompt, max_new, params, rows, out, busy });
                            head.drain_pending().await?;
                        }
                    }
                    Some(HeadCmd::Drafting(on)) => head.drafting = on,
                    Some(HeadCmd::Cancel(req)) => {
                        if let Some(st) = head.reqs.get(&req) {
                            let _ = st.out.send(Event::Done(DoneReason::Cancelled));
                            head.finish(req);
                        } else if let Some(i) = head.pending.iter().position(|p| p.req == req) {
                            if let Some(p) = head.pending.remove(i) {
                                let _ = p.out.send(Event::Done(DoneReason::Cancelled));
                            }
                        }
                        head.drain_pending().await?;
                    }
                },
                frame = recv_opt(&mut up) => {
                    let Some(f) = frame else { bail!("ring broken: tail link closed") };
                    head.stats.frames_in.fetch_add(1, Relaxed);
                    if f.header.epoch != head.cfg.epoch {
                        head.stats.dropped_stale.fetch_add(1, Relaxed);
                        continue;
                    }
                    if f.is_failure() {
                        // A downstream stage's engine failed this request.
                        if head.reqs.contains_key(&f.header.request) {
                            head.fail(f.header.request, f.failure_message());
                        }
                        head.drain_pending().await?;
                    } else if f.header.kind == Kind::Token {
                        let eos = f.header.flags & FLAG_EOS != 0;
                        if let Some((pos, toks)) = head.on_token(f.header.request, f.header.pos, f.header.aux, eos) {
                            head.forward(f.header.request, pos, toks).await?;
                        }
                        head.drain_pending().await?;
                    } else if f.header.kind == Kind::Vector {
                        head.on_vector(f.header.request, f.floats());
                        head.drain_pending().await?;
                    } else if f.header.kind == Kind::Tokens {
                        // A checked batch: several words (the last may be an end token).
                        let ids = f.ids();
                        let eos = f.header.flags & FLAG_EOS != 0;
                        let words: Vec<(u32, bool)> = ids.iter().enumerate().map(|(i, id)| (*id, eos && i + 1 == ids.len())).collect();
                        if let Some((pos, toks)) = head.on_tokens(f.header.request, f.header.pos, &words) {
                            head.forward(f.header.request, pos, toks).await?;
                        }
                        head.drain_pending().await?;
                    }
                }
            }
        }
    }
    .await;
    if let Err(e) = &result {
        head.fail_all(&e.to_string());
    }
    result
}

async fn worker_loop<E: StageExecutor>(cfg: StageConfig, mut exec: E, role: Role, mut up: Link, down: Link, stats: Arc<StageStats>) -> Result<()> {
    // Requests cancelled or failed here; late activations for them must not resurrect their KV cache.
    let mut released: HashSet<u64> = HashSet::new();
    // Speculative decoding, at the tail: the guesses for a request's next batch.
    let mut drafts: HashMap<u64, Vec<u32>> = HashMap::new();
    fn release<E: StageExecutor>(exec: &mut E, released: &mut HashSet<u64>, req: u64) {
        exec.release(req);
        if released.len() > 65_536 {
            released.clear();
        }
        released.insert(req);
    }
    while let Some(f) = up.recv().await {
        stats.frames_in.fetch_add(1, Relaxed);
        stats.bytes_in.fetch_add(f.payload.len() as u64, Relaxed);
        if f.header.epoch != cfg.epoch {
            stats.dropped_stale.fetch_add(1, Relaxed);
            continue;
        }
        let req = f.header.request;
        match f.header.kind {
            Kind::Activations => {
                if released.contains(&req) {
                    continue;
                }
                let (pos, n_tokens) = (f.header.pos, f.header.n_tokens);
                let acts = f.into_acts();
                let t0 = Instant::now();
                // A batch with guesses (the tail checks them): several words back.
                if let Some(guesses) = drafts.remove(&req).filter(|g| g.len() + 1 == n_tokens as usize) {
                    let res = tokio::task::block_in_place(|| exec.forward_verify(req, pos, StageInput::Acts(acts), &guesses));
                    stats.compute_ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
                    let frame = match res {
                        Ok(words) => {
                            let ids: Vec<u32> = words.iter().map(|w| w.0).collect();
                            Frame::tokens(cfg.epoch, req, pos + 1, &ids, words.last().is_some_and(|w| w.1))
                        }
                        Err(e) => {
                            release(&mut exec, &mut released, req);
                            Frame::failed(cfg.epoch, req, pos, &format!("stage {}: {e:#}", cfg.stage_index))
                        }
                    };
                    stats.frames_out.fetch_add(1, Relaxed);
                    down.send_data(frame).await?;
                    continue;
                }
                let res = tokio::task::block_in_place(|| exec.forward(req, pos, StageInput::Acts(acts)));
                let took = t0.elapsed().as_nanos() as u64;
                stats.compute_ns.fetch_add(took, Relaxed);
                if n_tokens == 1 {
                    average_in(&stats.decode_ns, took);
                }
                let frame = match res {
                    Ok(StageOutput::Acts(a)) => {
                        stats.note_sent(&a);
                        Frame::acts(cfg.epoch, req, pos, &a)
                    }
                    Ok(StageOutput::Token { id, eos }) => Frame::token(cfg.epoch, req, pos + n_tokens, id, eos),
                    Ok(StageOutput::Vector(v)) => Frame::vector(cfg.epoch, req, &v),
                    // Fail this request only: free it here and tell the head, via the rest of the ring.
                    Err(e) => {
                        release(&mut exec, &mut released, req);
                        Frame::failed(cfg.epoch, req, pos, &format!("stage {}: {e:#}", cfg.stage_index))
                    }
                };
                stats.frames_out.fetch_add(1, Relaxed);
                stats.bytes_out.fetch_add(frame.payload.len() as u64, Relaxed);
                down.send_data(frame).await?;
            }
            // An upstream stage failed this request: free it and pass the news on toward the head.
            Kind::Token if f.is_failure() => {
                release(&mut exec, &mut released, req);
                down.send_data(f).await?;
            }
            Kind::Cancel => {
                drafts.remove(&req);
                release(&mut exec, &mut released, req);
                if role == Role::Mid {
                    down.send_ctrl(Frame::ctrl(Kind::Cancel, cfg.epoch, req, 0));
                }
            }
            // The guesses for a request's next batch: kept by the tail, passed on by the middle.
            Kind::Draft => {
                if role == Role::Tail {
                    drafts.insert(req, f.ids());
                } else {
                    down.send_ctrl(f);
                }
            }
            // A request's settings: kept here (the tail uses them) and passed on.
            Kind::Params => {
                exec.set_params(req, &f.payload);
                if role == Role::Mid {
                    down.send_ctrl(Frame::params(cfg.epoch, req, f.payload.clone()));
                }
            }
            _ => {}
        }
    }
    bail!("upstream link closed")
}

#[cfg(test)]
mod pacer_tests {
    use super::*;

    /// Plain at first; then a short trial of guessing; the faster way is kept, and the other is
    /// tried again later (links and load change).
    #[test]
    fn guessing_is_kept_only_while_faster() {
        let stats = StageStats::default();
        let mut p = Pacer::new();
        let mut run = |n: usize, p: &mut Pacer| (0..n).map(|_| p.guess_now(&stats)).collect::<Vec<bool>>();
        assert!(run(16, &mut p).iter().all(|g| !g), "plain at first");
        assert!(run(8, &mut p).iter().all(|g| *g), "then a trial of guessing");
        // Guessing was slower per word: back to plain until the next trial, which now comes
        // twice as late (128 steps).
        stats.word_ns_drafting.store(30, Relaxed);
        stats.word_ns_plain.store(20, Relaxed);
        let next = run(128, &mut p);
        assert!(next.iter().all(|g| !g), "slower: not kept");
        // The next trial (of guessing again), now faster: kept.
        let trial = run(8, &mut p);
        assert!(trial.iter().all(|g| *g), "{trial:?}");
        stats.word_ns_drafting.store(10, Relaxed);
        assert!(run(64, &mut p).iter().all(|g| *g), "faster: kept");
    }

    /// While guessing keeps losing, its trials come ever further apart (64, 128, 256 ... up to
    /// MAX_WAIT steps), so a model where it never pays costs almost nothing; once it wins again,
    /// trials are frequent again.
    #[test]
    fn losing_trials_come_ever_further_apart() {
        let stats = StageStats::default();
        stats.word_ns_drafting.store(30, Relaxed);
        stats.word_ns_plain.store(20, Relaxed);
        let mut p = Pacer::new();
        let steps = 20_000;
        let trace: Vec<bool> = (0..steps).map(|_| p.guess_now(&stats)).collect();
        let guessing = trace.iter().filter(|g| **g).count();
        // Trials of 8 steps after 16, 64, 128, 256, 512, 1024, 2048, then every 4096.
        assert!(guessing <= 8 * 12, "{guessing} guessing steps in {steps}");
        // The gaps between trials grow.
        let starts: Vec<usize> = (1..steps).filter(|&i| trace[i] && !trace[i - 1]).collect();
        let gaps: Vec<usize> = starts.windows(2).map(|w| w[1] - w[0]).collect();
        assert!(gaps.windows(2).all(|w| w[1] >= w[0]), "{gaps:?}");
        assert!(*gaps.last().unwrap() >= MAX_WAIT as usize, "{gaps:?}");
        // Guessing wins again: back to frequent trials and keeping it.
        stats.word_ns_drafting.store(10, Relaxed);
        let more: Vec<bool> = (0..2 * MAX_WAIT as usize + 100).map(|_| p.guess_now(&stats)).collect();
        // Mostly guessing now (plain is still tried for 8 steps in every 72).
        let tail = more.iter().rev().take(144).filter(|g| **g).count();
        assert!(tail >= 128, "kept once faster: {tail} of 144");
        assert_eq!(p.wait, p.every, "back-off reset");
    }
}
