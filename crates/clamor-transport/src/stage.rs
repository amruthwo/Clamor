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

pub enum StageInput<'a> {
    Tokens(&'a [u32]),
    Acts(Acts),
}

pub enum StageOutput {
    Acts(Acts),
    Token { id: u32, eos: bool },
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

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    Token { id: u32, pos: u32 },
    Done(DoneReason),
}

enum HeadCmd {
    Submit { req: u64, prompt: Vec<u32>, max_new: u32, params: Option<bytes::Bytes>, out: mpsc::UnboundedSender<Event>, busy: Busy },
    Cancel(u64),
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
        let req = self.next_req.fetch_add(1, Relaxed);
        let (tx, rx) = mpsc::unbounded_channel();
        let busy = Busy::new(&self.active);
        if let Err(e) = self.cmd.send(HeadCmd::Submit { req, prompt, max_new, params, out: tx, busy }) {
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
    let role = role_of(cfg.stage_index, cfg.stage_count);
    let stats = Arc::new(StageStats::default());
    let (head, cmd_rx) = match role {
        Role::Head | Role::Solo => {
            let (tx, rx) = mpsc::unbounded_channel();
            (Some(HeadHandle { cmd: tx, next_req: Arc::new(AtomicU64::new(1)), active: Default::default() }), Some(rx))
        }
        _ => (None, None),
    };
    let task = tokio::spawn(stage_main(cfg, listener, exec, role, stats.clone(), cmd_rx));
    StageHandle { role, head, stats, task }
}

async fn stage_main<E: StageExecutor>(cfg: StageConfig, listener: TcpListener, exec: E, role: Role, stats: Arc<StageStats>, cmd_rx: Option<mpsc::UnboundedReceiver<HeadCmd>>) -> Result<()> {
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
        Role::Solo | Role::Head => head_loop(cfg, exec, up, down, cmd_rx.expect("head has a command channel"), stats).await,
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
    _busy: Busy,
}

struct Pending {
    req: u64,
    prompt: Vec<u32>,
    max_new: u32,
    params: Option<bytes::Bytes>,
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
}

impl<E: StageExecutor> Head<E> {
    /// Run the head's layers for `tokens` and push the result downstream. In solo mode the
    /// output is a token; its decode step is queued (solo_next) rather than run here, so the
    /// head's loop hears commands between tokens. Running them all here kept Stop (and other
    /// requests) waiting until the whole reply was written.
    async fn forward(&mut self, req: u64, pos: u32, tokens: Vec<u32>) -> Result<()> {
        let one_word = tokens.len() == 1;
        if let Some(st) = self.reqs.get_mut(&req) {
            st.progress = Instant::now();
            st.step_sent = one_word.then(Instant::now);
        }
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
            }
        }
        Ok(())
    }

    /// Record a generated token; returns the next decode step if the request continues.
    fn on_token(&mut self, req: u64, pos: u32, id: u32, eos: bool) -> Option<(u32, Vec<u32>)> {
        let st = self.reqs.get_mut(&req)?; // cancelled or finished: ignore late tokens
        if let Some(t) = st.step_sent.take() {
            average_in(&self.stats.round_ns, t.elapsed().as_nanos() as u64);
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
        if let Some(d) = &self.down {
            d.send_ctrl(Frame::ctrl(Kind::Cancel, self.cfg.epoch, req, 0));
        }
    }

    /// Start queued requests while there is room in the ring.
    async fn drain_pending(&mut self) -> Result<()> {
        while self.reqs.len() < self.max_active {
            let Some(p) = self.pending.pop_front() else { break };
            self.reqs.insert(p.req, ReqState { generated: 0, max_new: p.max_new, out: p.out, progress: Instant::now(), step_sent: None, _busy: p.busy });
            // Settings first: this stage keeps them (it may be the tail too), and they go down
            // the ring ahead of the request's first data (frames on a link stay in order).
            if let Some(params) = p.params {
                self.exec.set_params(p.req, &params);
                if let Some(d) = &self.down {
                    d.send_ctrl(Frame::params(self.cfg.epoch, p.req, params));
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

async fn head_loop<E: StageExecutor>(cfg: StageConfig, exec: E, mut up: Option<Link>, down: Option<Link>, mut cmd_rx: mpsc::UnboundedReceiver<HeadCmd>, stats: Arc<StageStats>) -> Result<()> {
    let max_active = (cfg.window as usize).max(1);
    let mut head = Head { cfg, exec, down, reqs: HashMap::new(), pending: VecDeque::new(), max_active, stats, solo_next: VecDeque::new() };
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
                    Some(HeadCmd::Submit { req, prompt, max_new, params, out, busy }) => {
                        if prompt.is_empty() {
                            let _ = out.send(Event::Done(DoneReason::Failed("empty prompt".into())));
                        } else if max_new == 0 {
                            let _ = out.send(Event::Done(DoneReason::MaxTokens));
                        } else {
                            head.pending.push_back(Pending { req, prompt, max_new, params, out, busy });
                            head.drain_pending().await?;
                        }
                    }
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
                let res = tokio::task::block_in_place(|| exec.forward(req, pos, StageInput::Acts(acts)));
                let took = t0.elapsed().as_nanos() as u64;
                stats.compute_ns.fetch_add(took, Relaxed);
                if n_tokens == 1 {
                    average_in(&stats.decode_ns, took);
                }
                let frame = match res {
                    Ok(StageOutput::Acts(a)) => Frame::acts(cfg.epoch, req, pos, &a),
                    Ok(StageOutput::Token { id, eos }) => Frame::token(cfg.epoch, req, pos + n_tokens, id, eos),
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
                release(&mut exec, &mut released, req);
                if role == Role::Mid {
                    down.send_ctrl(Frame::ctrl(Kind::Cancel, cfg.epoch, req, 0));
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
