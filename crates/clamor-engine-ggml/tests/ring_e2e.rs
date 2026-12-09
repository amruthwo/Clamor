//! A real model (the tiny random Llama) running on the ring transport: GgmlExecutor stages on
//! loopback TCP, driven through the head exactly as a node would drive them.
//!
//! Two kinds of check:
//! * against the numpy reference's greedy generation (tools/ref_forward.py --generate), and
//! * bit-for-bit against the same executors called in-process with no network ("direct"),
//!   which isolates the transport: any difference is the ring's fault, not the engine's.
//!
//! Needs python3 with numpy + gguf (skips without, unless CLAMOR_REQUIRE_PY=1).
use clamor_engine_ggml::*;
use clamor_transport::frame::{Acts, DType};
use clamor_transport::stage::{DoneReason, Event, HeadHandle, StageConfig, StageExecutor, StageHandle, StageInput, StageOutput};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;
use tokio::net::TcpListener;
use tokio::sync::mpsc::UnboundedReceiver;

const PROMPT: [u32; 6] = [1, 5, 9, 23, 42, 7];
const N_GEN: u32 = 16;

struct Fixture {
    model: String,
    /// Numpy greedy continuation of PROMPT.
    greedy: Vec<u32>,
}

fn fixture() -> Option<&'static Fixture> {
    static F: OnceLock<Option<Fixture>> = OnceLock::new();
    F.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!("clamor-ring-e2e-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let model = dir.join("tiny.gguf").display().to_string();
        let tools = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools");
        let py = |args: Vec<String>| std::process::Command::new("python3").args(&args).output().map(|o| o.status.success()).unwrap_or(false);
        let ok = py(vec![format!("{tools}/gen_tiny_llama.py"), model.clone(), "--layers".into(), "4".into()])
            && py(vec![
                format!("{tools}/ref_forward.py"),
                model.clone(),
                dir.join("ref.npz").display().to_string(),
                "--tokens".into(),
                PROMPT.map(|t| t.to_string()).join(","),
                "--generate".into(),
                N_GEN.to_string(),
                "--raw".into(),
                dir.display().to_string(),
            ]);
        if !ok {
            if std::env::var("CLAMOR_REQUIRE_PY").as_deref() == Ok("1") {
                panic!("python3 with numpy+gguf is required (CLAMOR_REQUIRE_PY=1)");
            }
            eprintln!("skipping: python3 with numpy+gguf not available");
            return None;
        }
        let greedy = std::fs::read_to_string(dir.join("generated.txt")).unwrap().split(',').map(|t| t.parse().unwrap()).collect();
        Some(Fixture { model, greedy })
    })
    .as_ref()
}

fn cpu() -> usize {
    list_devices().iter().find(|d| d.kind == DeviceKind::Cpu).expect("a CPU device").index
}

fn opts(wire: DType, n_ctx: u32) -> ExecutorOptions {
    ExecutorOptions { stage: StageOptions { device: cpu(), n_ctx, n_threads: 2, ..Default::default() }, wire, sampling: Sampling::default(), eos: Some(vec![]) }
}

fn executors(f: &Fixture, bounds: &[u32], o: &ExecutorOptions) -> Vec<GgmlExecutor> {
    bounds.windows(2).map(|w| GgmlExecutor::load(&f.model, w[0]..w[1], o.clone()).unwrap()).collect()
}

struct Ring {
    stages: Vec<StageHandle>,
    live: Vec<Arc<AtomicUsize>>,
}
impl Ring {
    fn head(&self) -> &HeadHandle {
        self.stages[0].head.as_ref().unwrap()
    }
    /// Wait until no stage holds a KV cache (cancels ripple asynchronously).
    async fn assert_all_released(&self) {
        for _ in 0..200 {
            if self.live.iter().all(|l| l.load(Ordering::Relaxed) == 0) {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let live: Vec<usize> = self.live.iter().map(|l| l.load(Ordering::Relaxed)).collect();
        panic!("KV caches still held per stage: {live:?}");
    }
}
impl Drop for Ring {
    fn drop(&mut self) {
        for s in &self.stages {
            s.stop();
        }
    }
}

/// Any of the executor kinds, so one ring can mix them.
enum AnyExec {
    Plain(GgmlExecutor),
    Shared(SharedExecutor),
    Part(PartExecutor),
}
impl StageExecutor for AnyExec {
    fn forward(&mut self, request: u64, pos: u32, input: StageInput<'_>) -> anyhow::Result<StageOutput> {
        match self {
            AnyExec::Plain(e) => e.forward(request, pos, input),
            AnyExec::Shared(e) => e.forward(request, pos, input),
            AnyExec::Part(e) => e.forward(request, pos, input),
        }
    }
    fn release(&mut self, request: u64) {
        match self {
            AnyExec::Plain(e) => e.release(request),
            AnyExec::Shared(e) => e.release(request),
            AnyExec::Part(e) => e.release(request),
        }
    }
    fn set_params(&mut self, request: u64, params: &[u8]) {
        match self {
            AnyExec::Plain(e) => e.set_params(request, params),
            AnyExec::Shared(e) => e.set_params(request, params),
            AnyExec::Part(e) => e.set_params(request, params),
        }
    }
    fn set_inputs(&mut self, request: u64, rows: Vec<clamor_transport::stage::InputRows>) -> anyhow::Result<()> {
        match self {
            AnyExec::Plain(e) => e.set_inputs(request, rows),
            AnyExec::Shared(e) => e.set_inputs(request, rows),
            AnyExec::Part(e) => e.set_inputs(request, rows),
        }
    }
    fn forward_verify(&mut self, request: u64, pos: u32, input: StageInput<'_>, guesses: &[u32]) -> anyhow::Result<Vec<(u32, bool)>> {
        match self {
            AnyExec::Plain(e) => e.forward_verify(request, pos, input, guesses),
            AnyExec::Shared(e) => e.forward_verify(request, pos, input, guesses),
            AnyExec::Part(e) => e.forward_verify(request, pos, input, guesses),
        }
    }
}

async fn spawn_ring(execs: Vec<GgmlExecutor>, window: u32) -> Ring {
    spawn_drafted_ring(execs, window, None).await
}

/// A ring whose head has a drafter (speculative decoding).
async fn spawn_drafted_ring(execs: Vec<GgmlExecutor>, window: u32, draft: Option<clamor_transport::stage::DraftConfig>) -> Ring {
    let live = execs.iter().map(|e| e.live_requests()).collect();
    spawn_any_ring_with(execs.into_iter().map(AnyExec::Plain).collect(), live, window, draft).await
}

async fn spawn_any_ring(execs: Vec<AnyExec>, live: Vec<Arc<AtomicUsize>>, window: u32) -> Ring {
    spawn_any_ring_with(execs, live, window, None).await
}

async fn spawn_any_ring_with(execs: Vec<AnyExec>, live: Vec<Arc<AtomicUsize>>, window: u32, mut draft: Option<clamor_transport::stage::DraftConfig>) -> Ring {
    let n = execs.len();
    let mut listeners = Vec::new();
    let mut addrs = Vec::new();
    for _ in 0..n {
        let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
        addrs.push(l.local_addr().unwrap());
        listeners.push(l);
    }
    let stages = execs
        .into_iter()
        .zip(listeners)
        .enumerate()
        .map(|(i, (exec, l))| {
            let cfg = StageConfig {
                stage_index: i as u32,
                stage_count: n as u32,
                epoch: 1,
                session: 42,
                downstream: if n == 1 { None } else { Some(addrs[(i + 1) % n]) },
                window,
                connect_timeout: Duration::from_secs(5),
                stall_timeout: clamor_transport::stage::DEFAULT_STALL_TIMEOUT,
                tls: None,
            };
            clamor_transport::stage::run_stage_with(cfg, l, exec, if i == 0 { draft.take() } else { None })
        })
        .collect();
    Ring { stages, live }
}

async fn collect(mut rx: UnboundedReceiver<Event>) -> (Vec<u32>, DoneReason) {
    let mut toks = Vec::new();
    loop {
        match tokio::time::timeout(Duration::from_secs(60), rx.recv()).await.expect("timed out waiting for the ring") {
            Some(Event::Token { id, .. }) => toks.push(id),
            Some(Event::Done(r)) => return (toks, r),
            Some(Event::Vector(_)) => panic!("a vector from a text model"),
            None => panic!("event channel closed without Done"),
        }
    }
}

/// The same executors, called in-process in ring order with no network: what the ring must
/// reproduce bit for bit.
fn direct(execs: &mut [GgmlExecutor], req: u64, prompt: &[u32], max_new: u32) -> Vec<u32> {
    let mut out = Vec::new();
    let (mut pos, mut toks) = (0u32, prompt.to_vec());
    while out.len() < max_new as usize {
        let mut acts: Option<Acts> = None;
        let mut token = None;
        for e in execs.iter_mut() {
            let input = match acts.take() {
                None => StageInput::Tokens(&toks),
                Some(a) => StageInput::Acts(a),
            };
            match e.forward(req, pos, input).unwrap() {
                StageOutput::Acts(a) => acts = Some(a),
                StageOutput::Token { id, .. } => token = Some(id),
                StageOutput::Vector(_) => unreachable!("a text model"),
            }
        }
        let id = token.expect("the last stage samples");
        out.push(id);
        pos += toks.len() as u32;
        toks = vec![id];
    }
    for e in execs.iter_mut() {
        e.release(req);
    }
    out
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn solo_ring_matches_numpy_greedy() {
    let Some(f) = fixture() else { return };
    let ring = spawn_ring(executors(f, &[0, 4], &opts(DType::F16, 64)), 4).await;
    let (_, rx) = ring.head().submit(PROMPT.to_vec(), N_GEN);
    assert_eq!(collect(rx).await, (f.greedy.clone(), DoneReason::MaxTokens));
    ring.assert_all_released().await;
}

/// A private chat's ring shares the middle of a normal ring: ring A is head 0..1 -> a stage
/// that loaded 1..4 (A's tail); ring B is the asker's head 0..1 -> that same loaded stage
/// running only 1..3 -> the asker's tail 3..4. Both rings run at once and both generate the
/// numpy greedy tokens; the shared stage's KV caches are separate per ring.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn a_private_ring_shares_the_middle_of_another_ring() {
    let Some(f) = fixture() else { return };
    let o = opts(DType::F16, 64);
    let shared = SharedExecutor::new(GgmlExecutor::load(&f.model, 1..4, o.clone()).unwrap());
    let a_head = GgmlExecutor::load(&f.model, 0..1, o.clone()).unwrap();
    let b_head = GgmlExecutor::load(&f.model, 0..1, o.clone()).unwrap();
    let b_tail = GgmlExecutor::load(&f.model, 3..4, o.clone()).unwrap();
    let a_live = vec![a_head.live_requests(), shared.live_requests()];
    let b_live = vec![b_head.live_requests(), shared.live_requests(), b_tail.live_requests()];
    let ring_a = spawn_any_ring(vec![AnyExec::Plain(a_head), AnyExec::Shared(shared.clone())], a_live, 4).await;
    let ring_b = spawn_any_ring(vec![AnyExec::Plain(b_head), AnyExec::Part(shared.part(1..3, 1)), AnyExec::Plain(b_tail)], b_live, 4).await;
    // Same request ids in both rings, at the same time.
    let (ia, ra) = ring_a.head().submit(PROMPT.to_vec(), N_GEN);
    let (ib, rb) = ring_b.head().submit(PROMPT.to_vec(), N_GEN);
    assert_eq!(ia, ib, "both heads count from 1: the shared stage must keep them apart");
    let (got_a, got_b) = tokio::join!(collect(ra), collect(rb));
    assert_eq!(got_a, (f.greedy.clone(), DoneReason::MaxTokens), "the normal ring");
    assert_eq!(got_b, (f.greedy.clone(), DoneReason::MaxTokens), "the private ring");
    ring_a.assert_all_released().await;
    ring_b.assert_all_released().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn split_rings_match_numpy_greedy() {
    let Some(f) = fixture() else { return };
    // f16 activations between stages add ~1e-3 rounding. That is far below this model's
    // smallest top-1/top-2 logit gap over the generation, so greedy text must not change.
    for bounds in [vec![0u32, 2, 4], vec![0, 1, 3, 4], vec![0, 1, 2, 3, 4]] {
        let ring = spawn_ring(executors(f, &bounds, &opts(DType::F16, 64)), 4).await;
        let (_, rx) = ring.head().submit(PROMPT.to_vec(), N_GEN);
        assert_eq!(collect(rx).await, (f.greedy.clone(), DoneReason::MaxTokens), "bounds {bounds:?}");
        ring.assert_all_released().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn ring_is_bit_exact_with_direct_calls_f16_and_i8() {
    let Some(f) = fixture() else { return };
    let bounds = [0u32, 1, 3, 4];
    for wire in [DType::F16, DType::I8] {
        let want = direct(&mut executors(f, &bounds, &opts(wire, 64)), 1, &PROMPT, 24);
        let ring = spawn_ring(executors(f, &bounds, &opts(wire, 64)), 4).await;
        let (_, rx) = ring.head().submit(PROMPT.to_vec(), 24);
        assert_eq!(collect(rx).await, (want, DoneReason::MaxTokens), "{wire:?}");
        ring.assert_all_released().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn concurrent_requests_stay_independent() {
    let Some(f) = fixture() else { return };
    let bounds = [0u32, 2, 4];
    let prompts: Vec<Vec<u32>> = (0..10u32).map(|i| (0..1 + i % 4).map(|k| (i * 13 + k * 7) % 128).collect()).collect();
    let mut solo = executors(f, &bounds, &opts(DType::F16, 64));
    let want: Vec<Vec<u32>> = prompts.iter().map(|p| direct(&mut solo, 99, p, 12)).collect();
    // Window 4 with 10 requests: the head queues the rest and admits them as slots free.
    let ring = spawn_ring(executors(f, &bounds, &opts(DType::F16, 64)), 4).await;
    let runs: Vec<_> = prompts.iter().map(|p| ring.head().submit(p.clone(), 12)).collect();
    for (i, (_, rx)) in runs.into_iter().enumerate() {
        assert_eq!(collect(rx).await, (want[i].clone(), DoneReason::MaxTokens), "request {i}");
    }
    ring.assert_all_released().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn cancel_frees_every_stage() {
    let Some(f) = fixture() else { return };
    let ring = spawn_ring(executors(f, &[0, 1, 3, 4], &opts(DType::F16, 4096)), 4).await;
    let (req, mut rx) = ring.head().submit(PROMPT.to_vec(), 3000);
    for _ in 0..3 {
        assert!(matches!(rx.recv().await, Some(Event::Token { .. })));
    }
    ring.head().cancel(req);
    let (_, reason) = collect(rx).await;
    assert_eq!(reason, DoneReason::Cancelled);
    ring.assert_all_released().await;
}

/// One stage (the whole model on one device): Stop takes effect between tokens. The head used to
/// write the whole reply in one go there, hearing the cancel only afterwards (the chat's Stop
/// button did nothing). Two requests also take turns rather than one waiting for the other.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn cancel_works_on_a_one_stage_ring() {
    let Some(f) = fixture() else { return };
    let ring = spawn_ring(executors(f, &[0, 4], &opts(DType::F16, 4096)), 4).await;
    let (req, mut rx) = ring.head().submit(PROMPT.to_vec(), 3000);
    for _ in 0..3 {
        assert!(matches!(rx.recv().await, Some(Event::Token { .. })));
    }
    ring.head().cancel(req);
    let (toks, reason) = collect(rx).await;
    // Cancelled, not run to the 3000-token limit (what the bug did). How many tokens came first
    // depends on how fast this test sends the cancel: the tiny model writes hundreds while a
    // busy machine (the whole suite in parallel) gets round to it.
    assert_eq!(reason, DoneReason::Cancelled);
    assert!(toks.len() < 3000, "stopped before the limit, after {} tokens", toks.len());
    // Two at once: they take turns, so the second's first token comes after only a few of the
    // first's (it used to wait for all 400).
    let (_, mut a) = ring.head().submit(PROMPT.to_vec(), 400);
    let (_, mut b) = ring.head().submit(vec![3, 4], 400);
    let first_b = tokio::time::timeout(std::time::Duration::from_secs(30), b.recv()).await.expect("b got a token");
    assert!(matches!(first_b, Some(Event::Token { .. })));
    let mut a_so_far = 0;
    while let Ok(e) = a.try_recv() {
        assert!(matches!(e, Event::Token { .. }), "a finished before b started");
        a_so_far += 1;
    }
    // The bug made b wait for all 400 of a's. How many come first otherwise depends on how fast
    // the engine is next to this test's own turn on a busy machine (53 on Windows CI once its
    // builds stopped running ggml's debug asserts), so the bound only needs to tell the two apart.
    assert!(a_so_far < 200, "a wrote {a_so_far} tokens before b's first");
    let _ = (collect(a).await, collect(b).await);
    ring.assert_all_released().await;
}

/// A request that outgrows its KV cache fails on its own; the ring keeps serving.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn context_overflow_fails_only_that_request() {
    let Some(f) = fixture() else { return };
    let bounds = [0u32, 2, 4];
    let ring = spawn_ring(executors(f, &bounds, &opts(DType::F16, 12)), 4).await;
    // 6 prompt tokens + 20 more needs 26 cells; there are 12.
    let (_, rx) = ring.head().submit(PROMPT.to_vec(), 20);
    let (toks, reason) = collect(rx).await;
    match reason {
        DoneReason::Failed(msg) => assert!(msg.contains("context full"), "{msg}"),
        r => panic!("expected Failed, got {r:?}"),
    }
    // Cells 0..12 hold the prompt plus 6 decode steps, each of which yields a token: 7 tokens.
    assert_eq!(toks, f.greedy[..7].to_vec());
    let (_, rx) = ring.head().submit(vec![3, 4], 5);
    let want = direct(&mut executors(f, &bounds, &opts(DType::F16, 12)), 1, &[3, 4], 5);
    assert_eq!(collect(rx).await, (want, DoneReason::MaxTokens), "ring must survive");
    ring.assert_all_released().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn eos_stops_generation() {
    let Some(f) = fixture() else { return };
    let eos = f.greedy[2];
    let first = f.greedy.iter().position(|&t| t == eos).unwrap();
    let mut o = opts(DType::F16, 64);
    o.eos = Some(vec![eos]);
    let ring = spawn_ring(executors(f, &[0, 2, 4], &o), 4).await;
    let (_, rx) = ring.head().submit(PROMPT.to_vec(), N_GEN);
    assert_eq!(collect(rx).await, (f.greedy[..=first].to_vec(), DoneReason::Eos));
    ring.assert_all_released().await;
}

/// A request's own settings travel the ring to the tail: sampled exactly as a ring set up with
/// them would sample; a request without settings on the same ring stays with the ring's own
/// (greedy); a presence penalty keeps tokens from repeating.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn requests_carry_their_own_settings() {
    let Some(f) = fixture() else { return };
    let bounds = [0u32, 1, 3, 4];
    let ring = spawn_ring(executors(f, &bounds, &opts(DType::F16, 64)), 4).await;
    let hot = Sampling { temperature: 1.5, seed: 11, ..Default::default() };
    let (req, rx) = ring.head().submit_with(PROMPT.to_vec(), N_GEN as u32, Some(hot.to_params()));
    let (toks, _) = collect(rx).await;
    let mut o = opts(DType::F16, 64);
    o.sampling = hot;
    assert_eq!(toks, direct(&mut executors(f, &bounds, &o), req, &PROMPT, N_GEN), "as a ring set up with these settings");
    assert_ne!(toks, f.greedy);
    let (_, rx) = ring.head().submit(PROMPT.to_vec(), N_GEN as u32);
    assert_eq!(collect(rx).await.0, f.greedy, "no settings: the ring's own (greedy)");
    let (_, rx) = ring.head().submit_with(PROMPT.to_vec(), 24, Some(Sampling { presence_penalty: 1000.0, ..Default::default() }.to_params()));
    let toks = collect(rx).await.0;
    let distinct: std::collections::HashSet<_> = toks.iter().collect();
    assert_eq!(distinct.len(), toks.len(), "a strong presence penalty: no token twice: {toks:?}");
    ring.assert_all_released().await;
}

#[test]
fn sampling_is_seeded_and_top_k_1_is_greedy() {
    let Some(f) = fixture() else { return };
    let bounds = [0u32, 4];
    let with = |s: Sampling| {
        let mut o = opts(DType::F16, 64);
        o.sampling = s;
        direct(&mut executors(f, &bounds, &o), 5, &PROMPT, N_GEN)
    };
    let hot = Sampling { temperature: 1.5, top_k: 0, seed: 11, ..Default::default() };
    let a = with(hot);
    assert_eq!(a, with(hot), "same seed, same tokens");
    assert_ne!(a, f.greedy, "temperature 1.5 should wander from greedy on a random model");
    assert_ne!(a, with(Sampling { seed: 12, ..hot }), "different seed, different tokens");
    assert_eq!(with(Sampling { temperature: 1.5, top_k: 1, seed: 3, ..Default::default() }), f.greedy, "top-k 1 is greedy");
}

#[test]
fn last_token_logits_match_full_logits() {
    let Some(f) = fixture() else { return };
    let o = StageOptions { device: cpu(), n_ctx: 32, ..Default::default() };
    let mut a = LlamaStage::load(&f.model, 0..4, o.clone()).unwrap();
    let mut b = LlamaStage::load(&f.model, 0..4, o).unwrap();
    let (LlamaOutput::Logits(all), LlamaOutput::Logits(last)) = (
        a.forward_logits(1, 0, LlamaInput::Tokens(&PROMPT), Logits::All).unwrap(),
        b.forward_logits(1, 0, LlamaInput::Tokens(&PROMPT), Logits::Last).unwrap(),
    ) else {
        panic!("tail returns logits")
    };
    let v = a.hparams().n_vocab as usize;
    assert_eq!(last.len(), v);
    let max_err = all[all.len() - v..].iter().zip(&last).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max);
    assert!(max_err < 1e-5, "{max_err}");
}

#[test]
fn executor_rejects_malformed_activations() {
    let Some(f) = fixture() else { return };
    let mut tail = GgmlExecutor::load(&f.model, 2..4, opts(DType::F16, 64)).unwrap();
    let short = Acts { dtype: DType::F16, scale: 1.0, n_tokens: 2, data: vec![0u8; 64 * 2].into() }; // one token's worth
    assert!(tail.forward(1, 0, StageInput::Acts(short)).is_err());
    let untyped = Acts { dtype: DType::None, scale: 1.0, n_tokens: 1, data: vec![0u8; 64 * 2].into() };
    assert!(tail.forward(1, 0, StageInput::Acts(untyped)).is_err());
    assert!(GgmlExecutor::load(&f.model, 0..4, ExecutorOptions { wire: DType::None, ..opts(DType::F16, 64) }).is_err());
}

/// Hidden states that are not numbers (an overflow upstream) made the tail pick an invisible
/// token every step until the context filled: the chat looked frozen. Now the request fails
/// with a plain message, and the stage keeps serving other requests.
#[test]
fn broken_numbers_fail_the_request_instead_of_writing_nothing() {
    let Some(f) = fixture() else { return };
    let mut tail = GgmlExecutor::load(&f.model, 2..4, opts(DType::F16, 64)).unwrap();
    let nan = clamor_engine_ggml::encode_acts(&vec![f32::NAN; PROMPT.len() * 64], PROMPT.len() as u32, DType::F16);
    let Err(e) = tail.forward(1, 0, StageInput::Acts(nan)) else { panic!("NaN scores must fail the request") };
    let e = e.to_string();
    assert!(e.starts_with(clamor_engine_ggml::NON_FINITE), "{e}");
    tail.release(1);
    let mut head = GgmlExecutor::load(&f.model, 0..2, opts(DType::F16, 64)).unwrap();
    let StageOutput::Acts(a) = head.forward(2, 0, StageInput::Tokens(&PROMPT)).unwrap() else { panic!("head sends activations") };
    assert!(matches!(tail.forward(2, 0, StageInput::Acts(a)).unwrap(), StageOutput::Token { .. }), "a healthy request still works");
}

#[test]
fn wire_encoding_is_what_was_asked_for() {
    let Some(f) = fixture() else { return };
    for (wire, bytes_per_value) in [(DType::F16, 2usize), (DType::I8, 1)] {
        let mut head = GgmlExecutor::load(&f.model, 0..2, opts(wire, 64)).unwrap();
        let StageOutput::Acts(a) = head.forward(1, 0, StageInput::Tokens(&PROMPT)).unwrap() else { panic!("head sends activations") };
        assert_eq!(a.dtype, wire);
        assert_eq!(a.n_tokens, PROMPT.len() as u32);
        assert_eq!(a.data.len(), PROMPT.len() * 64 * bytes_per_value, "{wire:?}");
        if wire == DType::I8 {
            assert!(a.scale > 0.0 && a.scale != 1.0, "int8 carries a real scale: {}", a.scale);
        }
    }
}

/// One-at-a-time decoding with a whole-model executor: the first token from the prompt, then one
/// per step.
fn one_at_a_time(ex: &mut GgmlExecutor, req: u64, n: usize) -> Vec<u32> {
    let next = |ex: &mut GgmlExecutor, pos: u32, toks: &[u32]| match ex.forward(req, pos, StageInput::Tokens(toks)).unwrap() {
        StageOutput::Token { id, .. } => id,
        _ => panic!("a whole model gives tokens"),
    };
    let mut out = vec![next(ex, 0, &PROMPT)];
    while out.len() < n {
        let pos = (PROMPT.len() + out.len() - 1) as u32;
        let t = next(ex, pos, &[*out.last().unwrap()]);
        out.push(t);
    }
    out
}

/// Speculative decoding, the engine's part: the tail checks a draft's guesses in one batch and
/// keeps those it would have picked; a later batch rewinds past the ones it dropped. Whatever
/// the guesses, the reply is exactly one-at-a-time decoding's (greedy: numpy's), word for word.
#[test]
fn checking_guesses_gives_the_same_reply() {
    let Some(f) = fixture() else { return };
    let o = opts(DType::F16, 64);
    let mut ex = GgmlExecutor::load(&f.model, 0..4, o).unwrap();
    let want = one_at_a_time(&mut ex, 1, 13);
    assert_eq!(want, f.greedy[..13], "one at a time is numpy's greedy");
    let s = |i: usize| want[i];
    let first = match ex.forward(2, 0, StageInput::Tokens(&PROMPT)).unwrap() {
        StageOutput::Token { id, .. } => id,
        _ => unreachable!(),
    };
    let mut got = vec![first];
    let p = PROMPT.len() as u32;
    // Every guess right: all kept, plus this model's next word.
    let r = ex.forward_verify(2, p, StageInput::Tokens(&[s(0), s(1), s(2), s(3), s(4)]), &[s(1), s(2), s(3), s(4)]).unwrap();
    assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), [s(1), s(2), s(3), s(4), s(5)]);
    got.extend(r.iter().map(|x| x.0));
    // A wrong guess in the middle: kept up to it, then this model's own word.
    let wrong = (s(7) + 1) % 128;
    let r = ex.forward_verify(2, p + 5, StageInput::Tokens(&[s(5), s(6), wrong, s(8)]), &[s(6), wrong, s(8)]).unwrap();
    assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), [s(6), s(7)]);
    got.extend(r.iter().map(|x| x.0));
    // The next batch starts before the guesses it dropped: the cache rewinds.
    let r = ex.forward_verify(2, p + 7, StageInput::Tokens(&[s(7), s(8), s(9)]), &[s(8), s(9)]).unwrap();
    got.extend(r.iter().map(|x| x.0));
    assert_eq!(got, want[..got.len()], "the same reply");
    assert_eq!(got.len(), 11);
}

/// The same with real sampling (temperature, top-k, a presence penalty and a seed): each word is
/// drawn once, in order, so checking guesses draws exactly what one-at-a-time decoding draws.
#[test]
fn checking_guesses_keeps_sampled_replies_too() {
    let Some(f) = fixture() else { return };
    // Two executors (each request's random numbers depend on its id): one decodes one word at a
    // time, the other checks guesses, for the same request.
    let params = Sampling { temperature: 0.9, top_k: 40, top_p: 0.95, presence_penalty: 1.0, seed: 7, ..Default::default() }.to_params();
    let mut one = GgmlExecutor::load(&f.model, 0..4, opts(DType::F16, 64)).unwrap();
    one.set_params(2, &params);
    let want = one_at_a_time(&mut one, 2, 14);
    let mut ex = GgmlExecutor::load(&f.model, 0..4, opts(DType::F16, 64)).unwrap();
    ex.set_params(2, &params);
    let first = match ex.forward(2, 0, StageInput::Tokens(&PROMPT)).unwrap() {
        StageOutput::Token { id, .. } => id,
        _ => unreachable!(),
    };
    assert_eq!(first, want[0]);
    let mut got = vec![first];
    // Guesses: right ones, and every third one wrong.
    let mut k = 0;
    while got.len() < 14 {
        let pos = (PROMPT.len() + got.len() - 1) as u32;
        let guesses: Vec<u32> = (0..3).map(|i| { k += 1; let j = got.len() + i; if k % 3 == 0 { (want.get(j).copied().unwrap_or(0) + 1) % 128 } else { *want.get(j).unwrap_or(&0) } }).collect();
        let mut batch = vec![*got.last().unwrap()];
        batch.extend(&guesses);
        let r = ex.forward_verify(2, pos, StageInput::Tokens(&batch), &guesses).unwrap();
        got.extend(r.iter().map(|x| x.0));
    }
    got.truncate(14);
    assert_eq!(got, want, "a sampled reply is the same with or without guesses");
}

/// Split in two, as on a ring: the first half runs the batch and passes its activations on (and
/// rewinds when a batch starts before guesses that were dropped), the second checks the guesses.
#[test]
fn checking_guesses_works_split_across_stages() {
    let Some(f) = fixture() else { return };
    let want = &f.greedy;
    let mut a = GgmlExecutor::load(&f.model, 0..2, opts(DType::F16, 64)).unwrap();
    let mut b = GgmlExecutor::load(&f.model, 2..4, opts(DType::F16, 64)).unwrap();
    let mut step = |pos: u32, toks: &[u32], guesses: &[u32]| -> Vec<u32> {
        let acts = match a.forward(1, pos, StageInput::Tokens(toks)).unwrap() {
            StageOutput::Acts(x) => x,
            _ => unreachable!(),
        };
        if guesses.is_empty() && toks.len() > 1 {
            // The prompt: an ordinary step.
            return match b.forward(1, pos, StageInput::Acts(acts)).unwrap() {
                StageOutput::Token { id, .. } => vec![id],
                _ => unreachable!(),
            };
        }
        b.forward_verify(1, pos, StageInput::Acts(acts), guesses).unwrap().into_iter().map(|x| x.0).collect()
    };
    let mut got = step(0, &PROMPT, &[]);
    let p = PROMPT.len() as u32;
    let wrong = (want[3] + 1) % 128;
    got.extend(step(p, &[want[0], want[1], wrong, want[3]], &[want[1], wrong, want[3]]));
    assert_eq!(got.len(), 3, "kept one guess, then its own: {got:?}");
    // Starts at want[2]'s position, before the dropped guesses: both halves rewind.
    got.extend(step(p + 2, &[want[2], want[3], want[4], want[5]], &[want[3], want[4], want[5]]));
    assert_eq!(got, want[..got.len()], "the same as numpy's greedy");
    assert_eq!(got.len(), 7);
}

/// A drafter from a whole copy of `model` (the same model: every guess right; another: mostly
/// wrong), guessing `n` words per trip.
fn drafter(model: &str, n: usize) -> clamor_transport::stage::DraftConfig {
    let ex = GgmlExecutor::load(model, 0..4, opts(DType::F16, 64)).unwrap();
    clamor_transport::stage::DraftConfig { drafter: Box::new(ModelDrafter::new(ex)), guesses: n, n_ctx: 64, paced: false }
}

/// A different tiny model (another seed): its guesses are mostly wrong.
/// Made once per run: tests run in parallel, and one used to read the file while another was
/// still writing it ("reading weights: failed to fill whole buffer"). Written under another
/// name, then renamed, so it is never seen half-written.
fn other_model() -> String {
    static PATH: OnceLock<String> = OnceLock::new();
    PATH.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!("clamor-ring-e2e-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (path, part) = (dir.join("other.gguf"), dir.join("other.gguf.part"));
        let tools = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools");
        let ok = std::process::Command::new("python3").args([format!("{tools}/gen_tiny_llama.py"), part.display().to_string(), "--layers".into(), "4".into(), "--seed".into(), "99".into()]).output().is_ok_and(|o| o.status.success());
        assert!(ok, "another tiny model");
        std::fs::rename(&part, &path).unwrap();
        path.display().to_string()
    })
    .clone()
}

/// Speculative decoding on real rings (one, two and three stages): the reply is numpy's greedy
/// reply word for word, whether the drafter's guesses are all right (the same model) or mostly
/// wrong (another model); right guesses are kept, wrong ones dropped.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn speculative_rings_write_the_same_reply() {
    let Some(f) = fixture() else { return };
    let other = other_model();
    for bounds in [vec![0u32, 4], vec![0, 2, 4], vec![0, 1, 3, 4]] {
        for (label, draft_model) in [("same model", f.model.clone()), ("another model", other.clone())] {
            let execs = bounds.windows(2).map(|w| GgmlExecutor::load(&f.model, w[0]..w[1], opts(DType::F16, 64)).unwrap()).collect();
            let ring = spawn_drafted_ring(execs, 4, Some(drafter(&draft_model, 4))).await;
            let (_, rx) = ring.head().submit(PROMPT.to_vec(), N_GEN);
            let (toks, reason) = collect(rx).await;
            assert_eq!(reason, DoneReason::MaxTokens, "{bounds:?} {label}");
            assert_eq!(toks, f.greedy[..N_GEN as usize], "{bounds:?} {label}: the same reply");
            let st = &ring.stages[0].stats;
            let (guessed, kept) = (st.guessed.load(Ordering::Relaxed), st.kept.load(Ordering::Relaxed));
            assert!(guessed > 0, "{bounds:?} {label}: it guessed");
            if label == "same model" {
                assert_eq!(kept, guessed, "{bounds:?}: every right guess kept");
            } else {
                assert!(kept < guessed, "{bounds:?}: wrong guesses dropped ({kept} of {guessed} kept)");
            }
            drop(ring);
        }
    }
}

/// With sampling (temperature, top-p, a presence penalty, a seed) the reply with guesses is the
/// reply without, word for word; and several requests at once each get theirs.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn speculative_rings_keep_sampled_and_concurrent_replies() {
    let Some(f) = fixture() else { return };
    let other = other_model();
    let sampling = Sampling { temperature: 0.8, top_p: 0.9, top_k: 30, presence_penalty: 0.8, seed: 11, ..Default::default() };
    let load = || [0u32, 2, 4].windows(2).map(|w| GgmlExecutor::load(&f.model, w[0]..w[1], opts(DType::F16, 64)).unwrap()).collect::<Vec<_>>();
    let plain = spawn_ring(load(), 4).await;
    let (_, rx) = plain.head().submit_with(PROMPT.to_vec(), N_GEN, Some(sampling.to_params()));
    let (want, _) = collect(rx).await;
    drop(plain);
    let drafted = spawn_drafted_ring(load(), 4, Some(drafter(&other, 3))).await;
    let (_, rx) = drafted.head().submit_with(PROMPT.to_vec(), N_GEN, Some(sampling.to_params()));
    let (got, _) = collect(rx).await;
    assert_eq!(got, want, "a sampled reply is the same with guesses");
    // Four greedy requests at once, each its own reply.
    let runs: Vec<_> = (0..4).map(|_| drafted.head().submit(PROMPT.to_vec(), N_GEN)).collect();
    for (_, rx) in runs {
        let (toks, _) = collect(rx).await;
        assert_eq!(toks, f.greedy[..N_GEN as usize]);
    }
    drop(drafted);
}

/// Embedding models over real rings: the tail sends the text's vector back to the head (a
/// Vector frame), the request ends, and every stage frees it. Same vector as numpy, whole or
/// split (f16 on the wire between stages).
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn rings_return_an_embedding_models_vector() {
    if fixture().is_none() {
        return;
    }
    const TEXT: [u32; 9] = [1, 5, 9, 23, 42, 7, 3, 8, 11];
    let tools = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools");
    let dir = std::env::temp_dir().join(format!("clamor-ring-embed-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let model = dir.join("m.gguf").display().to_string();
    let py = |args: &[String]| assert!(std::process::Command::new("python3").args(args).status().unwrap().success());
    py(&[format!("{tools}/gen_tiny_llama.py"), model.clone(), "--layers".into(), "8".into(), "--arch".into(), "gemma3".into(), "--embed".into()]);
    py(&[format!("{tools}/ref_forward.py"), model.clone(), dir.join("r.npz").display().to_string(), "--tokens".into(), TEXT.map(|t| t.to_string()).join(","), "--raw".into(), dir.display().to_string()]);
    let want: Vec<f32> = std::fs::read(dir.join("logits.f32")).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    for bounds in [&[0u32, 8][..], &[0, 3, 8], &[0, 2, 5, 8]] {
        let o = opts(DType::F16, 32);
        let execs: Vec<GgmlExecutor> = bounds.windows(2).map(|w| GgmlExecutor::load(&model, w[0]..w[1], o.clone()).unwrap()).collect();
        let ring = spawn_ring(execs, 4).await;
        // Two texts at once: each gets its own vector.
        let (_, mut rx) = ring.head().submit(TEXT.to_vec(), 1);
        let (_, mut rx2) = ring.head().submit(TEXT[..4].to_vec(), 1);
        for (rx, whole) in [(&mut rx, true), (&mut rx2, false)] {
            let Some(Event::Vector(v)) = tokio::time::timeout(Duration::from_secs(60), rx.recv()).await.expect("timed out") else { panic!("{bounds:?}: expected a vector") };
            assert_eq!(v.len(), want.len());
            let len = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((len - 1.0).abs() < 1e-3, "{bounds:?}: length {len}");
            if whole {
                let err = v.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                assert!(err < 2e-3, "{bounds:?}: err {err}");
            }
            assert_eq!(tokio::time::timeout(Duration::from_secs(60), rx.recv()).await.expect("timed out"), Some(Event::Done(DoneReason::Eos)), "{bounds:?}");
        }
        ring.assert_all_released().await;
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Pictures over real rings: the head keeps the picture's rows, the other stages get its place
/// from the request's settings; 1-3 stages write what the whole model writes in-process.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn rings_carry_pictures() {
    rings_carry_pictures_of("gemma3").await;
}

/// Qwen3-VL: the other stages also need the picture's grid (its words' RoPE positions); the head
/// holds the deepstack layers.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn rings_carry_qwen_pictures() {
    rings_carry_pictures_of("qwen3vl").await;
}

/// Gemma 4 (picture words both ways on sliding layers, so the other stages need the place) and
/// Qwen3.5 (grids through recurrent layers).
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn rings_carry_gemma4_and_qwen35_pictures() {
    rings_carry_pictures_of("gemma4").await;
    rings_carry_pictures_of("qwen35").await;
}

async fn rings_carry_pictures_of(arch: &str) {
    if fixture().is_none() {
        return;
    }
    let qwen = arch == "qwen3vl" || arch == "qwen35";
    let layers: u32 = if arch == "gemma4" { 6 } else { 4 };
    let tools = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools");
    let dir = std::env::temp_dir().join(format!("clamor-ring-vision-{arch}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = |f: &str| dir.join(f).display().to_string();
    let py = |args: &[String]| assert!(std::process::Command::new("python3").args(args).status().unwrap().success());
    py(&[format!("{tools}/gen_tiny_llama.py"), p("m.gguf"), "--layers".into(), layers.to_string(), "--arch".into(), arch.into()]);
    let proj = if qwen { "qwen3vl" } else { arch };
    let mut gen_v = vec![format!("{tools}/gen_tiny_vision.py"), p("v.gguf"), "--out-dim".into(), "64".into(), "--proj".into(), proj.into()];
    if arch == "qwen35" {
        gen_v.push("--no-deepstack".into());
    }
    py(&gen_v);
    let mut enc = VisionEncoder::load(&p("v.gguf"), cpu(), 0).unwrap();
    enc.hp.max_words = enc.hp.max_words.min(16);
    // Scaled up: the tiny model's own words (Gemma scales them by sqrt(width)) would drown it.
    let (w, h) = if arch == "gemma3" { (8, 8) } else { (70, 40) };
    let rows: Vec<f32> = enc.encode(&Rgb { width: w, height: h, data: (0..w * h * 3).map(|i| (i * 53 % 256) as u8).collect() }).unwrap().iter().map(|v| v * 20.0).collect();
    let (nx, ny) = enc.hp.grid(w, h);
    let n_pic = nx * ny;
    assert_eq!(rows.len(), (n_pic * enc.hp.row_width()) as usize);
    let mut prompt: Vec<u32> = vec![1, 5];
    prompt.extend(std::iter::repeat_n(3u32, n_pic as usize));
    prompt.extend([9, 23]);
    let (at, n_new) = (2u32, 8usize);

    // In-process, the whole model, greedy.
    let mut whole = LlamaStage::load(&p("m.gguf"), 0..layers, StageOptions { device: cpu(), n_ctx: 64, ..Default::default() }).unwrap();
    let greedy = |s: &mut LlamaStage, req: u64| {
        let (mut out, mut input, mut pos) = (Vec::new(), prompt.clone(), 0u32);
        for _ in 0..n_new {
            let LlamaOutput::Logits(l) = s.forward_logits(req, pos, LlamaInput::Tokens(&input), Logits::Last).unwrap() else { panic!() };
            pos += input.len() as u32;
            let next = l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
            out.push(next);
            input = vec![next];
        }
        out
    };
    whole.set_grids(1, vec![(at, nx, ny)]);
    whole.set_pictures(1, vec![PictureRows { at, rows: rows.clone() }]).unwrap();
    let want = greedy(&mut whole, 1);
    assert_ne!(want, greedy(&mut whole, 2), "the picture made no difference");

    let place = if qwen { serde_json::json!([at, at + n_pic, nx, ny]) } else { serde_json::json!([at, at + n_pic]) };
    let splits_for: Vec<Vec<u32>> = match arch {
        // Qwen3-VL's head holds the two deepstack layers.
        "qwen3vl" => vec![vec![0, 4], vec![0, 2, 4], vec![0, 2, 3, 4]],
        // Gemma 4's last 4 layers read earlier caches: they stay together.
        "gemma4" => vec![vec![0, 6], vec![0, 2, 6], vec![0, 1, 2, 6]],
        _ => vec![vec![0, 4], vec![0, 2, 4], vec![0, 1, 3, 4]],
    };
    let params = bytes::Bytes::from(serde_json::to_vec(&serde_json::json!({ "pictures": [place] })).unwrap());
    for bounds in &splits_for {
        let o = opts(DType::F16, 64);
        let execs: Vec<GgmlExecutor> = bounds.windows(2).map(|w| GgmlExecutor::load(&p("m.gguf"), w[0]..w[1], o.clone()).unwrap()).collect();
        let ring = spawn_ring(execs, 4).await;
        let rows_in = vec![clamor_transport::stage::InputRows { at, rows: rows.clone() }];
        let (_, rx) = ring.head().submit_full(prompt.clone(), n_new as u32, Some(params.clone()), rows_in);
        let (got, why) = collect(rx).await;
        assert_eq!(why, DoneReason::MaxTokens, "{bounds:?}");
        assert_eq!(got, want, "{bounds:?}");
        ring.assert_all_released().await;
    }
    let _ = std::fs::remove_dir_all(&dir);
}
