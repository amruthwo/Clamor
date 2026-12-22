//! The layer-range Llama graph against the numpy reference (tools/ref_forward.py).
//!
//! Needs python3 with numpy + gguf. Without them the tests skip, unless
//! CLAMOR_REQUIRE_PY=1 (set in CI), in which case they fail.
use clamor_engine_ggml::*;
use std::path::PathBuf;
use std::sync::OnceLock;

const TOKENS: [u32; 6] = [1, 5, 9, 23, 42, 7];
const N_LAYER: u32 = 4;
const E: usize = 64;
const V: usize = 128;

struct Fixture {
    model: String,
    /// [layer][token * E]
    hidden: Vec<Vec<f32>>,
    /// [token * V]
    logits: Vec<f32>,
}

fn read_f32(p: PathBuf) -> Vec<f32> {
    std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display())).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn fixture() -> Option<&'static Fixture> {
    static F: OnceLock<Option<Fixture>> = OnceLock::new();
    F.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!("clamor-llama-ref-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let model = dir.join("tiny.gguf");
        let tools = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools");
        let toks = TOKENS.map(|t| t.to_string()).join(",");
        let run = |args: Vec<String>| {
            std::process::Command::new("python3").args(&args).output().map(|o| {
                if !o.status.success() {
                    eprintln!("{}", String::from_utf8_lossy(&o.stderr));
                }
                o.status.success()
            })
        };
        let ok = run(vec![format!("{tools}/gen_tiny_llama.py"), model.display().to_string(), "--layers".into(), N_LAYER.to_string()]).unwrap_or(false)
            && run(vec![
                format!("{tools}/ref_forward.py"),
                model.display().to_string(),
                dir.join("ref.npz").display().to_string(),
                "--tokens".into(),
                toks,
                "--raw".into(),
                dir.display().to_string(),
            ])
            .unwrap_or(false);
        if !ok {
            if std::env::var("CLAMOR_REQUIRE_PY").as_deref() == Ok("1") {
                panic!("python3 with numpy+gguf is required (CLAMOR_REQUIRE_PY=1)");
            }
            eprintln!("skipping: python3 with numpy+gguf not available");
            return None;
        }
        let flat = read_f32(dir.join("hidden.f32"));
        let per = TOKENS.len() * E;
        assert_eq!(flat.len(), per * N_LAYER as usize);
        let hidden = flat.chunks_exact(per).map(|c| c.to_vec()).collect();
        let logits = read_f32(dir.join("logits.f32"));
        assert_eq!(logits.len(), TOKENS.len() * V);
        Some(Fixture { model: model.display().to_string(), hidden, logits })
    })
    .as_ref()
}

/// Max error scaled so large logits are not held to a tighter relative bound than small ones.
fn max_err(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "length mismatch");
    got.iter().zip(want).map(|(g, w)| (g - w).abs() / w.abs().max(1.0)).fold(0.0, f32::max)
}

fn tol(d: &DeviceInfo) -> f32 {
    // GPUs may accumulate in reduced precision.
    if d.kind == DeviceKind::Cpu {
        1e-4
    } else {
        2e-2
    }
}

/// Device order depends on which backends are compiled in (with Vulkan, CPU is not index 0).
fn cpu() -> usize {
    list_devices().iter().find(|d| d.kind == DeviceKind::Cpu).expect("a CPU device").index
}

/// Devices that can run the Llama graph. A device that reports `Unsupported` (e.g. the
/// paravirtual GPU on hosted macOS runners, which lacks simdgroup reduction) is skipped with a
/// note; any other error fails the test. The CPU must always be supported.
fn usable_devices(f: &Fixture) -> Vec<DeviceInfo> {
    list_devices()
        .into_iter()
        .filter(|d| {
            let mut s = stage(f, 0..N_LAYER, d.index);
            match s.forward(0, 0, LlamaInput::Tokens(&TOKENS[..1])) {
                Ok(_) => true,
                Err(Error::Unsupported { device, op }) if d.kind != DeviceKind::Cpu => {
                    eprintln!("NOTE: skipping {device}: does not support {op}");
                    false
                }
                Err(e) => panic!("{}: {e}", d.name),
            }
        })
        .collect()
}

fn stage(f: &Fixture, layers: std::ops::Range<u32>, device: usize) -> LlamaStage {
    LlamaStage::load(&f.model, layers, StageOptions { device, n_ctx: 32, ..Default::default() }).unwrap()
}

fn hidden(o: LlamaOutput) -> Vec<f32> {
    match o {
        LlamaOutput::Hidden(h) => h,
        LlamaOutput::Logits(_) | LlamaOutput::Embedding(_) => panic!("expected hidden states, got logits"),
    }
}
fn logits(o: LlamaOutput) -> Vec<f32> {
    match o {
        LlamaOutput::Logits(l) => l,
        LlamaOutput::Hidden(_) | LlamaOutput::Embedding(_) => panic!("expected logits, got hidden states"),
    }
}

fn rows<'a>(x: &'a [f32], width: usize, r: std::ops::Range<usize>) -> &'a [f32] {
    &x[r.start * width..r.end * width]
}

#[test]
fn hparams_from_gguf() {
    let Some(f) = fixture() else { return };
    let s = stage(f, 0..N_LAYER, cpu());
    let hp = s.hparams();
    assert_eq!((hp.n_layer, hp.n_embd, hp.n_head, hp.n_head_kv, hp.n_ff, hp.n_vocab), (4, 64, 4, 2, 128, 128));
    assert!(s.is_head() && s.is_tail());
}

/// A 16-bit KV cache (half the memory; what Clamor runs with): close to the f32 reference at
/// every position (decoding token by token, and through a two-stage split), and the same most
/// likely token everywhere.
#[test]
fn a_16_bit_kv_cache_stays_close() {
    let Some(f) = fixture() else { return };
    let o = || StageOptions { device: cpu(), n_ctx: 32, kv_type: KvType::F16, ..Default::default() };
    let argmax = |l: &[f32]| l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    let mut full = LlamaStage::load(&f.model, 0..N_LAYER, o()).unwrap();
    let mut a = LlamaStage::load(&f.model, 0..2, o()).unwrap();
    let mut b = LlamaStage::load(&f.model, 2..N_LAYER, o()).unwrap();
    let v = f.logits.len() / TOKENS.len();
    let mut worst = 0f32;
    for p in 0..TOKENS.len() {
        let want = rows(&f.logits, v, p..p + 1);
        let got = logits(full.forward(1, p as u32, LlamaInput::Tokens(&TOKENS[p..p + 1])).unwrap());
        let h = hidden(a.forward(1, p as u32, LlamaInput::Tokens(&TOKENS[p..p + 1])).unwrap());
        let split = logits(b.forward(1, p as u32, LlamaInput::Hidden(&h)).unwrap());
        worst = worst.max(max_err(&got, want)).max(max_err(&split, want));
        assert_eq!(argmax(&got), argmax(want), "position {p}: a different most likely token");
        assert_eq!(argmax(&split), argmax(want), "position {p}, split");
    }
    eprintln!("16-bit KV: worst relative logit error {worst:.2e}");
    assert!(worst < 2e-2, "logits drift {worst}");
}

/// CPU_DEVICE reaches the CPU without listing devices (which starts every GPU backend; Metal's
/// start hung stages on a hosted Mac's virtual GPU), and computes the same as the listed CPU.
#[test]
fn the_direct_cpu_route_matches_the_reference() {
    let Some(f) = fixture() else { return };
    let mut s = stage(f, 0..N_LAYER, clamor_engine_ggml::CPU_DEVICE);
    let err = max_err(&logits(s.forward(1, 0, LlamaInput::Tokens(&TOKENS)).unwrap()), &f.logits);
    assert!(err < 1e-4, "logits err {err}");
}

/// warm_up runs a full-size batch through the stage and forgets it: no request is kept, and the
/// first real request (head and non-head stages) still matches the reference.
#[test]
fn warming_up_leaves_nothing_behind() {
    let Some(f) = fixture() else { return };
    for d in usable_devices(f) {
        let mut s = stage(f, 0..N_LAYER, d.index);
        s.warm_up().unwrap();
        assert_eq!(s.live_requests(), 0);
        assert!(max_err(&logits(s.forward(1, 0, LlamaInput::Tokens(&TOKENS)).unwrap()), &f.logits) < tol(&d), "{}", d.name);
        let mut a = stage(f, 0..2, d.index);
        let mut b = stage(f, 2..N_LAYER, d.index);
        a.warm_up().unwrap();
        b.warm_up().unwrap();
        let h = hidden(a.forward(1, 0, LlamaInput::Tokens(&TOKENS)).unwrap());
        assert!(max_err(&logits(b.forward(1, 0, LlamaInput::Hidden(&h)).unwrap()), &f.logits) < tol(&d), "{}: split", d.name);
    }
}

#[test]
fn full_model_matches_reference_per_layer() {
    let Some(f) = fixture() else { return };
    for d in usable_devices(f) {
        let mut s = stage(f, 0..N_LAYER, d.index);
        let (out, traced) = s.forward_traced(1, 0, LlamaInput::Tokens(&TOKENS)).unwrap();
        assert_eq!(traced.len(), N_LAYER as usize);
        for (l, h) in traced.iter().enumerate() {
            let err = max_err(h, &f.hidden[l]);
            assert!(err < tol(&d), "{}: layer {l} err {err}", d.name);
        }
        let err = max_err(&logits(out), &f.logits);
        eprintln!("{}: per-layer max err {:?}, logits {err:.2e}", d.name, traced.iter().enumerate().map(|(l, h)| format!("{:.1e}", max_err(h, &f.hidden[l]))).collect::<Vec<_>>());
        assert!(err < tol(&d), "{}: logits err {err}", d.name);
    }
}

#[test]
fn split_equals_full() {
    let Some(f) = fixture() else { return };
    for d in usable_devices(f) {
        let mut full = stage(f, 0..N_LAYER, d.index);
        let want = logits(full.forward(1, 0, LlamaInput::Tokens(&TOKENS)).unwrap());

        let mut a = stage(f, 0..2, d.index);
        let mut b = stage(f, 2..N_LAYER, d.index);
        assert!(a.is_head() && !a.is_tail() && !b.is_head() && b.is_tail());
        let mid = hidden(a.forward(1, 0, LlamaInput::Tokens(&TOKENS)).unwrap());
        assert!(max_err(&mid, &f.hidden[1]) < tol(&d), "{}: stage-a boundary", d.name);
        let got = logits(b.forward(1, 0, LlamaInput::Hidden(&mid)).unwrap());
        let err = max_err(&got, &want);
        assert!(err < tol(&d), "{}: split vs full err {err}", d.name);

        // Three stages, including a middle one that neither embeds nor samples.
        let mut s0 = stage(f, 0..1, d.index);
        let mut s1 = stage(f, 1..3, d.index);
        let mut s2 = stage(f, 3..N_LAYER, d.index);
        assert!(!s1.is_head() && !s1.is_tail());
        let h0 = hidden(s0.forward(1, 0, LlamaInput::Tokens(&TOKENS)).unwrap());
        let h1 = hidden(s1.forward(1, 0, LlamaInput::Hidden(&h0)).unwrap());
        let got = logits(s2.forward(1, 0, LlamaInput::Hidden(&h1)).unwrap());
        assert!(max_err(&got, &f.logits) < tol(&d), "{}: 3-stage", d.name);
    }
}

/// Private chats: the asker's device runs the ends (head 0..1 and tail 3..4) and a stage that
/// has loaded the middle of the model (here all of it, as a normal ring's full stage would)
/// runs only layers 1..3 for that ring. Same logits as the full model, prefill and decode, while
/// the same loaded stage keeps serving its own ring's requests in between.
#[test]
fn a_loaded_stage_can_run_part_of_its_layers_for_another_ring() {
    let Some(f) = fixture() else { return };
    for d in usable_devices(f) {
        let mut shared = stage(f, 0..N_LAYER, d.index); // the normal ring's stage, all layers
        let mut head = stage(f, 0..1, d.index); // the asker's device
        let mut tail = stage(f, 3..N_LAYER, d.index);
        // A request of the normal ring, interleaved below; ids must not clash with the part's.
        let own = shared.forward(1, 0, LlamaInput::Tokens(&TOKENS[..2])).unwrap();
        assert!(matches!(own, LlamaOutput::Logits(_)), "the shared stage still ends its own ring");
        let private = 1u64 << 48 | 1;
        // Prefill three tokens, then decode the rest one at a time.
        let h = hidden(head.forward(1, 0, LlamaInput::Tokens(&TOKENS[..3])).unwrap());
        let m = shared.forward_part(private, 0, &h, 1..3).unwrap();
        assert_eq!(m.len(), h.len(), "hidden states in, hidden states out");
        let got = logits(tail.forward(1, 0, LlamaInput::Hidden(&m)).unwrap());
        assert!(max_err(&got, rows(&f.logits, V, 0..3)) < tol(&d), "{}: part prefill", d.name);
        for p in 3..TOKENS.len() {
            // The normal ring moves on too.
            if p == 3 {
                let own = logits(shared.forward(1, 2, LlamaInput::Tokens(&TOKENS[2..3])).unwrap());
                assert!(max_err(&own, rows(&f.logits, V, 2..3)) < tol(&d), "{}: own ring unaffected", d.name);
            }
            let h = hidden(head.forward(1, p as u32, LlamaInput::Tokens(&TOKENS[p..p + 1])).unwrap());
            let m = shared.forward_part(private, p as u32, &h, 1..3).unwrap();
            let got = logits(tail.forward(1, p as u32, LlamaInput::Hidden(&m)).unwrap());
            let err = max_err(&got, rows(&f.logits, V, p..p + 1));
            assert!(err < tol(&d), "{}: part decode pos {p} err {err}", d.name);
        }
        assert!(shared.forward_part(9, 0, &h, 3..5).is_err(), "outside the stage's layers");
        assert!(shared.forward_part(9, 0, &h, 2..2).is_err(), "empty");
        shared.release(private);
        assert_eq!(shared.n_past(private), 0);
    }
}

/// Prefill part of the prompt, then decode one token at a time through the KV cache: every
/// step must match the reference's full-prompt row for that position.
#[test]
fn kv_cache_decode_matches_prefill() {
    let Some(f) = fixture() else { return };
    for d in usable_devices(f) {
        // Single stage.
        let mut s = stage(f, 0..N_LAYER, d.index);
        let got = logits(s.forward(7, 0, LlamaInput::Tokens(&TOKENS[..3])).unwrap());
        assert!(max_err(&got, rows(&f.logits, V, 0..3)) < tol(&d));
        for p in 3..TOKENS.len() {
            let got = logits(s.forward(7, p as u32, LlamaInput::Tokens(&TOKENS[p..p + 1])).unwrap());
            let err = max_err(&got, rows(&f.logits, V, p..p + 1));
            assert!(err < tol(&d), "{}: decode pos {p} err {err}", d.name);
        }
        assert_eq!(s.n_past(7), TOKENS.len() as u32);

        // Split, decoding one token at a time from the start.
        let mut a = stage(f, 0..2, d.index);
        let mut b = stage(f, 2..N_LAYER, d.index);
        for p in 0..TOKENS.len() {
            let h = hidden(a.forward(7, p as u32, LlamaInput::Tokens(&TOKENS[p..p + 1])).unwrap());
            let got = logits(b.forward(7, p as u32, LlamaInput::Hidden(&h)).unwrap());
            let err = max_err(&got, rows(&f.logits, V, p..p + 1));
            assert!(err < tol(&d), "{}: split decode pos {p} err {err}", d.name);
        }
    }
}

#[test]
fn requests_have_independent_caches() {
    let Some(f) = fixture() else { return };
    let mut s = stage(f, 0..N_LAYER, cpu());
    // Interleave two requests; a different prefix in request 2 must not leak into request 1.
    s.forward(2, 0, LlamaInput::Tokens(&[99, 98, 97])).unwrap();
    s.forward(1, 0, LlamaInput::Tokens(&TOKENS[..2])).unwrap();
    s.forward(2, 3, LlamaInput::Tokens(&[96])).unwrap();
    for p in 2..TOKENS.len() {
        let got = logits(s.forward(1, p as u32, LlamaInput::Tokens(&TOKENS[p..p + 1])).unwrap());
        assert!(max_err(&got, rows(&f.logits, V, p..p + 1)) < 1e-4, "pos {p}");
    }
}

#[test]
fn release_frees_and_allows_restart() {
    let Some(f) = fixture() else { return };
    let mut s = stage(f, 0..N_LAYER, cpu());
    s.forward(5, 0, LlamaInput::Tokens(&[3, 4, 5])).unwrap();
    assert_eq!(s.n_past(5), 3);
    s.release(5);
    s.release(5); // unknown ids are fine
    s.release(12345);
    assert_eq!(s.n_past(5), 0);
    let got = logits(s.forward(5, 0, LlamaInput::Tokens(&TOKENS)).unwrap());
    assert!(max_err(&got, &f.logits) < 1e-4);
}

#[test]
fn rejects_bad_inputs() {
    let Some(f) = fixture() else { return };
    let opts = || StageOptions { device: cpu(), n_ctx: 8, ..Default::default() };
    assert!(LlamaStage::load(&f.model, 2..2, opts()).is_err(), "empty range past the start");
    assert!(LlamaStage::load(&f.model, 0..5, opts()).is_err(), "past last layer");

    let mut head = LlamaStage::load(&f.model, 0..2, opts()).unwrap();
    let mut tail = LlamaStage::load(&f.model, 2..4, opts()).unwrap();
    assert!(head.forward(1, 0, LlamaInput::Hidden(&[0.0; E])).is_err(), "head takes tokens");
    assert!(tail.forward(1, 0, LlamaInput::Tokens(&[1])).is_err(), "tail takes hidden");
    assert!(tail.forward(1, 0, LlamaInput::Hidden(&[0.0; E - 1])).is_err(), "ragged hidden");
    assert!(head.forward(1, 0, LlamaInput::Tokens(&[])).is_err(), "empty batch");
    assert!(head.forward(1, 0, LlamaInput::Tokens(&[V as u32])).is_err(), "token out of vocab");
    assert!(head.forward(1, 1, LlamaInput::Tokens(&[1])).is_err(), "position gap");
    head.forward(1, 0, LlamaInput::Tokens(&[1, 2, 3, 4, 5, 6])).unwrap();
    // An earlier position rewinds (speculative decoding drops guesses): 3 kept, then one more.
    head.forward(1, 3, LlamaInput::Tokens(&[1])).unwrap();
    assert_eq!(head.n_past(1), 4, "rewound to 3, then one token");
    assert!(head.forward(1, 4, LlamaInput::Tokens(&[1, 2, 3, 4, 5])).is_err(), "context overflow");
    head.forward(1, 4, LlamaInput::Tokens(&[1, 2, 3, 4])).unwrap(); // exactly fills n_ctx = 8
}

/// The CPU keeps quantized weights in ggml's repacked layout (about 2x faster prompts on ARM with
/// dot-product instructions, and for Q4 types on AVX2). It must give the same answer as the plain
/// layout: the same words, logits equal up to the order sums are added in. On 64-bit ARM built with
/// dot-product instructions the Q8_0 weights must actually be repacked.
#[test]
fn repacked_weights_answer_like_plain_ones() {
    if fixture().is_none() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("clamor-llama-repack-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let model = dir.join("q8.gguf").display().to_string();
    let tools = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools");
    assert!(std::process::Command::new("python3").args([&format!("{tools}/gen_tiny_llama.py"), &model, "--layers", "4", "--q8"]).status().unwrap().success());
    let run = |repack: bool| {
        let mut s = LlamaStage::load(&model, 0..4, StageOptions { device: cpu(), n_ctx: 32, repack, ..Default::default() }).unwrap();
        // A prompt, then a word at a time (the two kernel shapes: many rows, and one).
        let mut out = logits(s.forward(1, 0, LlamaInput::Tokens(&TOKENS)).unwrap());
        out.extend(logits(s.forward(1, TOKENS.len() as u32, LlamaInput::Tokens(&[7])).unwrap()));
        (s.repacked_weights(), out)
    };
    let ((n, fast), (n_plain, plain)) = (run(true), run(false));
    assert_eq!(n_plain, 0);
    // Q8_0 repacking on ARM needs a build with dot-product instructions (CLAMOR_GGML_CPU).
    if cfg!(target_arch = "aarch64") && unsafe { clamor_engine_ggml::sys::ggml_cpu_has_dotprod() } != 0 {
        assert!(n > 0, "no weights were repacked");
        eprintln!("{n} weights repacked");
    }
    let scale = plain.iter().fold(1f32, |m, v| m.max(v.abs()));
    assert!(max_err(&fast, &plain) / scale < 1e-3, "{n} repacked weights: relative err {}", max_err(&fast, &plain) / scale);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Regression: lm_head tied to token_embd (no output.weight). The tail must load token_embd
/// even when it is not the head, and a single stage must not load it twice.
#[test]
fn tied_embeddings() {
    if fixture().is_none() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("clamor-llama-tied-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let model = dir.join("tied.gguf").display().to_string();
    let tools = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools");
    let py = |args: &[&str]| assert!(std::process::Command::new("python3").args(args).status().unwrap().success());
    py(&[&format!("{tools}/gen_tiny_llama.py"), &model, "--layers", "4", "--tied"]);
    let raw = dir.display().to_string();
    let npz = dir.join("ref.npz").display().to_string();
    let toks = TOKENS.map(|t| t.to_string()).join(",");
    py(&[&format!("{tools}/ref_forward.py"), &model, &npz, "--tokens", &toks, "--raw", &raw]);
    let want = read_f32(dir.join("logits.f32"));
    assert!(GgufFile::open(&model).unwrap().tensor_ne("output.weight").is_none());

    let opts = || StageOptions { device: cpu(), n_ctx: 32, ..Default::default() };
    let mut full = LlamaStage::load(&model, 0..4, opts()).unwrap();
    assert!(max_err(&logits(full.forward(1, 0, LlamaInput::Tokens(&TOKENS)).unwrap()), &want) < 1e-4);
    let mut a = LlamaStage::load(&model, 0..2, opts()).unwrap();
    let mut b = LlamaStage::load(&model, 2..4, opts()).unwrap();
    let h = hidden(a.forward(1, 0, LlamaInput::Tokens(&TOKENS)).unwrap());
    assert!(max_err(&logits(b.forward(1, 0, LlamaInput::Hidden(&h)).unwrap()), &want) < 1e-4);
}

/// An embedding-only head (layers 0..0) feeds a stage that holds every layer but does not
/// embed (`embed: Some(false)`): together they must equal the reference. This is the layout the
/// coordinator uses when it hosts the head without holding layers.
#[test]
fn embedding_only_head_composes() {
    let Some(f) = fixture() else { return };
    let o = |embed| StageOptions { device: cpu(), n_ctx: 32, embed, ..Default::default() };
    let mut head = LlamaStage::load(&f.model, 0..0, o(None)).unwrap();
    assert!(head.is_head() && !head.is_tail());
    let mut rest = LlamaStage::load(&f.model, 0..N_LAYER, o(Some(false))).unwrap();
    assert!(!rest.is_head() && rest.is_tail());

    let h = hidden(head.forward(1, 0, LlamaInput::Tokens(&TOKENS)).unwrap());
    assert_eq!(h.len(), TOKENS.len() * E);
    let (out, traced) = rest.forward_traced(1, 0, LlamaInput::Hidden(&h)).unwrap();
    for (l, t) in traced.iter().enumerate() {
        assert!(max_err(t, &f.hidden[l]) < 1e-4, "layer {l}");
    }
    assert!(max_err(&logits(out), &f.logits) < 1e-4);

    // The head tracks positions with no KV cache: no gaps, and an earlier position rewinds.
    assert_eq!(head.n_past(1), TOKENS.len() as u32);
    assert!(head.forward(1, TOKENS.len() as u32 + 1, LlamaInput::Tokens(&[3])).is_err(), "position gap");
    head.forward(1, 0, LlamaInput::Tokens(&[3])).unwrap();
    assert_eq!(head.n_past(1), 1, "rewound");
    head.release(1);
    assert_eq!(head.live_requests(), 0);

    // Roles that cannot work are refused.
    assert!(LlamaStage::load(&f.model, 0..0, o(Some(false))).is_err(), "no layers and no embedding");
    assert!(LlamaStage::load(&f.model, 2..4, o(Some(true))).is_err(), "embedding needs layer 0");
}

/// Qwen2 (q/k/v biases, NEOX RoPE) and Llama 3 (rope_freqs scaling), alone and together, Qwen3
/// (q/k norms) and Qwen3 MoE (a router picking 2 of 8 experts per token):
/// every layer, a two-stage split, and token-by-token decode through the KV cache must all
/// match the numpy reference.
#[test]
fn architecture_variants_match_reference() {
    if fixture().is_none() {
        return;
    }
    let tools = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools");
    let toks = TOKENS.map(|t| t.to_string()).join(",");
    // qwen3: per-head q/k norm, and a head size (24) that is not embedding / heads (64 / 4).
    for (label, extra) in [("qwen2", vec!["--arch", "qwen2"]), ("llama3 rope_freqs", vec!["--rope-freqs"]), ("qwen2 + rope_freqs", vec!["--arch", "qwen2", "--rope-freqs"]), ("qwen3", vec!["--arch", "qwen3"]), ("qwen3moe", vec!["--arch", "qwen3moe"]), ("smollm3", vec!["--arch", "smollm3"]), ("granite", vec!["--arch", "granite"]), ("phi3", vec!["--arch", "phi3", "--tied"]), ("gpt-oss", vec!["--arch", "gpt-oss"]), ("hunyuan-dense", vec!["--arch", "hunyuan-dense"]), ("lfm2", vec!["--arch", "lfm2"]), ("lfm2moe", vec!["--arch", "lfm2moe"])] {
        let dir = std::env::temp_dir().join(format!("clamor-arch-{}-{}", std::process::id(), label.replace([' ', '+'], "_")));
        std::fs::create_dir_all(&dir).unwrap();
        let model = dir.join("m.gguf").display().to_string();
        let mut gen_args = vec![format!("{tools}/gen_tiny_llama.py"), model.clone(), "--layers".into(), N_LAYER.to_string()];
        gen_args.extend(extra.iter().map(|s| s.to_string()));
        let py = |args: &[String]| assert!(std::process::Command::new("python3").args(args).status().unwrap().success());
        py(&gen_args);
        py(&[format!("{tools}/ref_forward.py"), model.clone(), dir.join("r.npz").display().to_string(), "--tokens".into(), toks.clone(), "--raw".into(), dir.display().to_string()]);
        let ref_hidden = read_f32(dir.join("hidden.f32"));
        let want = read_f32(dir.join("logits.f32"));
        let per = TOKENS.len() * E;
        let o = || StageOptions { device: cpu(), n_ctx: 32, ..Default::default() };

        let mut full = LlamaStage::load(&model, 0..N_LAYER, o()).unwrap();
        assert_eq!(full.hparams().rope_neox, label.starts_with("qwen") || label == "phi3" || label == "gpt-oss" || label == "gemma3" || label == "hunyuan-dense" || label.starts_with("lfm2"), "{label}");
        if label == "smollm3" {
            assert!(full.hparams().skips_rope(3) && !full.hparams().skips_rope(2));
        }
        if label.starts_with("qwen3") {
            assert_eq!(full.hparams().head_dim(), 24, "the stated head size");
        }
        if label == "qwen3moe" {
            assert_eq!(full.hparams().moe, Some(MoeHparams { experts: 8, used: 2, ff: 32, shared_ff: 0 }));
        }
        let (out, traced) = full.forward_traced(1, 0, LlamaInput::Tokens(&TOKENS)).unwrap();
        for (l, h) in traced.iter().enumerate() {
            let err = max_err(h, &ref_hidden[l * per..(l + 1) * per]);
            assert!(err < 1e-4, "{label}: layer {l} err {err}");
        }
        assert!(max_err(&logits(out), &want) < 1e-4, "{label}: logits");

        // Split: the second stage needs the biases and rope_freqs too.
        let mut a = LlamaStage::load(&model, 0..2, o()).unwrap();
        let mut b = LlamaStage::load(&model, 2..N_LAYER, o()).unwrap();
        let h = hidden(a.forward(1, 0, LlamaInput::Tokens(&TOKENS)).unwrap());
        assert!(max_err(&logits(b.forward(1, 0, LlamaInput::Hidden(&h)).unwrap()), &want) < 1e-4, "{label}: split");

        // Decode one token at a time: positions must reach RoPE correctly.
        let mut s = LlamaStage::load(&model, 0..N_LAYER, o()).unwrap();
        for p in 0..TOKENS.len() {
            let got = logits(s.forward(9, p as u32, LlamaInput::Tokens(&TOKENS[p..p + 1])).unwrap());
            assert!(max_err(&got, rows(&want, V, p..p + 1)) < 1e-4, "{label}: decode pos {p}");
        }
    }
}

/// Prompts longer than `prefill_chunk` go through in chunks (bounding working memory); the
/// result must match the reference, through a split, and decoding must carry on from it.
#[test]
fn long_prompts_are_processed_in_chunks() {
    let Some(f) = fixture() else { return };
    let o = |embed: Option<bool>| StageOptions { device: cpu(), n_ctx: 32, embed, prefill_chunk: 2, ..Default::default() };
    // One stage, all logits and last-only.
    let mut s = LlamaStage::load(&f.model, 0..N_LAYER, o(None)).unwrap();
    assert!(max_err(&logits(s.forward_logits(1, 0, LlamaInput::Tokens(&TOKENS), Logits::All).unwrap()), &f.logits) < 1e-4);
    let mut s2 = LlamaStage::load(&f.model, 0..N_LAYER, o(None)).unwrap();
    let last = logits(s2.forward_logits(1, 0, LlamaInput::Tokens(&TOKENS), Logits::Last).unwrap());
    assert!(max_err(&last, rows(&f.logits, V, TOKENS.len() - 1..TOKENS.len())) < 1e-4);
    assert_eq!(s2.n_past(1), TOKENS.len() as u32, "every chunk landed in the KV cache");
    // A split: the hidden states of every chunk are passed on.
    let mut a = LlamaStage::load(&f.model, 0..2, o(None)).unwrap();
    let mut b = LlamaStage::load(&f.model, 2..N_LAYER, o(None)).unwrap();
    let h = hidden(a.forward(1, 0, LlamaInput::Tokens(&TOKENS)).unwrap());
    assert_eq!(h.len(), TOKENS.len() * E);
    assert!(max_err(&logits(b.forward(1, 0, LlamaInput::Hidden(&h)).unwrap()), &f.logits) < 1e-4, "split + chunks");
    // Decode continues from a chunked prefill exactly as from a single pass.
    let mut one = stage(f, 0..N_LAYER, cpu());
    one.forward(2, 0, LlamaInput::Tokens(&TOKENS[..5])).unwrap();
    let want = logits(one.forward(2, 5, LlamaInput::Tokens(&TOKENS[5..])).unwrap());
    let mut ch = LlamaStage::load(&f.model, 0..N_LAYER, o(None)).unwrap();
    ch.forward(2, 0, LlamaInput::Tokens(&TOKENS[..5])).unwrap();
    let got = logits(ch.forward(2, 5, LlamaInput::Tokens(&TOKENS[5..])).unwrap());
    assert!(max_err(&got, &want) < 1e-5);
}

/// Qwen3.5 (qwen35): gated delta net layers with a recurrent state, and gated attention with
/// partial RoPE every fourth layer. Every layer, splits inside and between both kinds of layer,
/// word-by-word decoding (the state carried from step to step), prompts fed in pieces, and
/// separate requests must all match the numpy reference; the MTP block at the end of the file is
/// not run; going back to an earlier position is refused, starting over is not.
#[test]
fn qwen35_matches_reference() {
    if fixture().is_none() {
        return;
    }
    qwen35_check("qwen35", false);
}

/// The same with the input projections stored as separate tensors (as the 4B and larger files).
#[test]
fn qwen35_with_separate_projections_matches_reference() {
    if fixture().is_none() {
        return;
    }
    qwen35_check("qwen35", true);
}

/// Qwen3.6-35B-A3B's architecture (qwen35moe): the same layers with a mixture of experts (2 of
/// 8 per token) and a shared expert as the feed-forward block.
#[test]
fn qwen35moe_matches_reference() {
    if fixture().is_none() {
        return;
    }
    qwen35_check("qwen35moe", true);
}

fn qwen35_check(arch: &str, separate: bool) {
    let tools = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools");
    let toks = TOKENS.map(|t| t.to_string()).join(",");
    let dir = std::env::temp_dir().join(format!("clamor-{arch}-{}-{separate}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let model = dir.join("m.gguf").display().to_string();
    let layers = 8u32;
    let py = |args: &[String]| assert!(std::process::Command::new("python3").args(args).status().unwrap().success());
    let mut gen = vec![format!("{tools}/gen_tiny_llama.py"), model.clone(), "--layers".into(), layers.to_string(), "--arch".into(), arch.into()];
    if separate {
        gen.push("--separate".into());
    }
    py(&gen);
    py(&[format!("{tools}/ref_forward.py"), model.clone(), dir.join("r.npz").display().to_string(), "--tokens".into(), toks, "--raw".into(), dir.display().to_string()]);
    let ref_hidden = read_f32(dir.join("hidden.f32"));
    let want = read_f32(dir.join("logits.f32"));
    let per = TOKENS.len() * E;
    let o = || StageOptions { device: cpu(), n_ctx: 32, ..Default::default() };

    let mut full = LlamaStage::load(&model, 0..layers, o()).unwrap();
    // Warming up must leave the recurrent states empty for the first real request.
    full.warm_up().unwrap();
    let hp = full.hparams().clone();
    assert_eq!(hp.n_layer, layers, "the MTP block is not one of the model's layers");
    assert!(hp.is_recurrent(0) && !hp.is_recurrent(3) && hp.is_recurrent(4) && !hp.is_recurrent(7));
    assert!(!full.can_rewind());
    let (out, traced) = full.forward_traced(1, 0, LlamaInput::Tokens(&TOKENS)).unwrap();
    assert_eq!(traced.len(), layers as usize);
    for (l, h) in traced.iter().enumerate() {
        // f32 rounding grows with the values (|hidden| reaches ~9 with experts): relative.
        let want = &ref_hidden[l * per..(l + 1) * per];
        let scale = want.iter().fold(1f32, |m, v| m.max(v.abs()));
        let err = max_err(h, want) / scale;
        assert!(err < 2e-5, "layer {l} relative err {err}");
    }
    assert!(max_err(&logits(out), &want) < 1e-4, "logits");

    // Splits: inside a run of delta nets (2), just after attention (4), three stages.
    for cuts in [vec![0, 2, layers], vec![0, 4, layers], vec![0, 3, 6, layers]] {
        let mut x: Option<Vec<f32>> = None;
        let mut out: Option<Vec<f32>> = None;
        for w in cuts.windows(2) {
            let mut s = LlamaStage::load(&model, w[0]..w[1], o()).unwrap();
            let r = match &x {
                None => s.forward(1, 0, LlamaInput::Tokens(&TOKENS)).unwrap(),
                Some(h) => s.forward(1, 0, LlamaInput::Hidden(h)).unwrap(),
            };
            match r {
                LlamaOutput::Hidden(h) => x = Some(h),
                LlamaOutput::Logits(l) | LlamaOutput::Embedding(l) => out = Some(l),
            }
        }
        assert!(max_err(&out.unwrap(), &want) < 1e-4, "split {cuts:?}");
    }

    // Word by word: the convolution and recurrent states carry over between steps.
    let mut s = LlamaStage::load(&model, 0..layers, o()).unwrap();
    for p in 0..TOKENS.len() {
        let got = logits(s.forward(9, p as u32, LlamaInput::Tokens(&TOKENS[p..p + 1])).unwrap());
        assert!(max_err(&got, rows(&want, V, p..p + 1)) < 1e-4, "decode pos {p}");
    }
    // Another request starts from an empty state, unaffected by request 9.
    let got = logits(s.forward(10, 0, LlamaInput::Tokens(&TOKENS)).unwrap());
    assert!(max_err(&got, &want) < 1e-4, "a second request");
    // Going back is refused (the state holds every word); starting over from 0 works.
    assert!(s.forward(9, 2, LlamaInput::Tokens(&TOKENS[2..3])).is_err(), "no rewinding a recurrent state");
    let got = logits(s.forward(9, 0, LlamaInput::Tokens(&TOKENS)).unwrap());
    assert!(max_err(&got, &want) < 1e-4, "starting over");

    // A prompt fed two words at a time.
    let mut c = LlamaStage::load(&model, 0..layers, StageOptions { prefill_chunk: 2, ..o() }).unwrap();
    assert!(max_err(&logits(c.forward(1, 0, LlamaInput::Tokens(&TOKENS)).unwrap()), &want) < 1e-4, "chunked prefill");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A model may state its head size: Qwen3.8-27B has 24 heads of 256 in a 5120-wide model (5120
/// does not divide by 24). Its tensors must still be listed; only the KV heads must divide evenly.
#[test]
fn stated_head_sizes_need_not_divide_the_width() {
    let hp = LlamaHparams { n_layer: 4, n_embd: 5120, n_head: 24, n_head_kv: 4, n_ff: 17408, n_vocab: 1000, n_ctx_train: 4096, n_rot: 64, rms_eps: 1e-6, rope_freq_base: 1e7, arch: "qwen3".into(), head_dim: 256, rope_neox: true, ssm: None, moe: None, scales: Scales::default(), per_layer: Default::default(), embed: None };
    assert!(stage_tensors_with(|_| true, &hp, 0..4, true).is_ok());
    let uneven = LlamaHparams { n_head_kv: 5, ..hp };
    assert!(stage_tensors_with(|_| true, &uneven, 0..4, true).is_err(), "24 heads cannot share 5 KV heads");
}

/// Gemma's tolerance. ggml's CPU GELU reads a half-precision table: a value a hair from a rounding
/// boundary can land one table step off when sums are added in another order (x86 vs ARM, chunked
/// vs whole prompt), which moves these tiny models' outputs past 1e-4 (seen on x86 CI). Real mistakes are ~1e-1.
const GELU_TOL: f32 = 1e-3;

/// Gemma 3: embeddings scaled by sqrt(width), norms after attention and after the feed-forward
/// block, GELU, five of every six layers sliding (with their own RoPE base, unscaled; the others
/// scaled linearly), soft-capped logits. 8 layers so both kinds run; every layer, a split
/// between them, and word-by-word decoding past the window must match the reference.
#[test]
fn gemma3_matches_reference() {
    if fixture().is_none() {
        return;
    }
    let tools = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools");
    let dir = std::env::temp_dir().join(format!("clamor-gemma3-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let model = dir.join("m.gguf").display().to_string();
    let py = |args: &[String]| assert!(std::process::Command::new("python3").args(args).status().unwrap().success());
    py(&[format!("{tools}/gen_tiny_llama.py"), model.clone(), "--layers".into(), "8".into(), "--arch".into(), "gemma3".into(), "--tied".into()]);
    py(&[format!("{tools}/ref_forward.py"), model.clone(), dir.join("r.npz").display().to_string(), "--tokens".into(), TOKENS.map(|t| t.to_string()).join(","), "--raw".into(), dir.display().to_string()]);
    let ref_hidden = read_f32(dir.join("hidden.f32"));
    let want = read_f32(dir.join("logits.f32"));
    let per = TOKENS.len() * E;
    let o = || StageOptions { device: cpu(), n_ctx: 32, ..Default::default() };
    let mut full = LlamaStage::load(&model, 0..8, o()).unwrap();
    let hp = full.hparams().clone();
    assert!(hp.sliding(0) && hp.sliding(4) && !hp.sliding(5) && hp.sliding(6));
    let (out, traced) = full.forward_traced(1, 0, LlamaInput::Tokens(&TOKENS)).unwrap();
    for (l, h) in traced.iter().enumerate() {
        let w = &ref_hidden[l * per..(l + 1) * per];
        let scale = w.iter().fold(1f32, |m, v| m.max(v.abs()));
        let err = max_err(h, w) / scale;
        // See GELU_TOL.
        assert!(err < GELU_TOL, "layer {l} relative err {err}");
    }
    let rel = |got: &[f32], want: &[f32]| max_err(got, want) / want.iter().fold(1f32, |m, v| m.max(v.abs()));
    { let e = rel(&logits(out), &want); assert!(e < GELU_TOL, "logits (soft-capped, up to 30): relative err {e}"); }
    let mut a = LlamaStage::load(&model, 0..5, o()).unwrap();
    let mut b = LlamaStage::load(&model, 5..8, o()).unwrap();
    let h = hidden(a.forward(1, 0, LlamaInput::Tokens(&TOKENS)).unwrap());
    { let e = rel(&logits(b.forward(1, 0, LlamaInput::Hidden(&h)).unwrap()), &want); assert!(e < GELU_TOL, "split 0..5 | 5..8: relative err {e}"); }
    let mut s = LlamaStage::load(&model, 0..8, o()).unwrap();
    for p in 0..TOKENS.len() {
        let got = logits(s.forward(9, p as u32, LlamaInput::Tokens(&TOKENS[p..p + 1])).unwrap());
        { let e = rel(&got, rows(&want, V, p..p + 1)); assert!(e < GELU_TOL, "decode pos {p}: relative err {e}"); }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Gemma 4, shaped like E2B/E4B: layers of two kinds (sliding with small heads, full with large
/// ones and frequency factors), v normed without a weight, unscaled scores, a per-layer embedding
/// computed by the head and passed along with the hidden state, and the last two layers reading
/// earlier layers' caches (so those must share a stage with them).
#[test]
fn gemma4_matches_reference() {
    gemma4_check(false);
}

/// Gemma 4, shaped like the 26B-A4B: experts beside the dense block (fused gate/up, scaled
/// router input, per-expert output scales), KV heads per layer, full layers without v.
#[test]
fn gemma4_moe_matches_reference() {
    gemma4_check(true);
}

fn gemma4_check(moe: bool) {
    if fixture().is_none() {
        return;
    }
    let tools = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools");
    let dir = std::env::temp_dir().join(format!("clamor-gemma4-{}-{moe}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let model = dir.join("m.gguf").display().to_string();
    let py = |args: &[String]| assert!(std::process::Command::new("python3").args(args).status().unwrap().success());
    let mut gen = vec![format!("{tools}/gen_tiny_llama.py"), model.clone(), "--layers".into(), "6".into(), "--arch".into(), "gemma4".into()];
    if moe {
        gen.push("--moe".into());
    }
    py(&gen);
    py(&[format!("{tools}/ref_forward.py"), model.clone(), dir.join("r.npz").display().to_string(), "--tokens".into(), TOKENS.map(|t| t.to_string()).join(","), "--raw".into(), dir.display().to_string()]);
    let ref_hidden = read_f32(dir.join("hidden.f32"));
    let want = read_f32(dir.join("logits.f32"));
    let per = TOKENS.len() * E;
    let o = || StageOptions { device: cpu(), n_ctx: 32, ..Default::default() };
    let rel = |got: &[f32], want: &[f32]| max_err(got, want) / want.iter().fold(1f32, |m, v| m.max(v.abs()));

    let mut full = LlamaStage::load(&model, 0..6, o()).unwrap();
    full.warm_up().unwrap();
    let hp = full.hparams().clone();
    assert!(hp.sliding(0) && hp.sliding(1) && !hp.sliding(2) && !hp.sliding(5));
    assert_eq!((hp.layer_head_dim(0), hp.layer_head_dim(2), hp.layer_n_rot(0), hp.layer_n_rot(2)), (16, 32, 16, 32));
    if moe {
        assert_eq!((hp.layer_kv_heads(0), hp.layer_kv_heads(2), hp.tail_block_start(), hp.hidden_width()), (2, 1, 6, 64));
    } else {
        assert_eq!((hp.kv_source(3), hp.kv_source(4), hp.kv_source(5), hp.tail_block_start()), (3, 3, 2, 2));
        assert_eq!(hp.hidden_width(), 64 + 8 * 6, "the per-layer embeddings travel with the hidden state");
    }
    let (out, traced) = full.forward_traced(1, 0, LlamaInput::Tokens(&TOKENS)).unwrap();
    assert_eq!(traced.len(), 6);
    for (l, h) in traced.iter().enumerate() {
        // See GELU_TOL.
        let err = rel(h, &ref_hidden[l * per..(l + 1) * per]);
        assert!(err < GELU_TOL, "layer {l} relative err {err}");
    }
    { let e = rel(&logits(out), &want); assert!(e < GELU_TOL, "logits: relative err {e}"); }

    // Splits (with the per-layer embeddings passed along), including an embedding-only head as
    // the coordinator runs it.
    let cuts: Vec<Vec<u32>> = if moe { vec![vec![0, 3, 6], vec![0, 1, 4, 6]] } else { vec![vec![0, 2, 6], vec![0, 1, 2, 6]] };
    for c in cuts {
        let mut x: Option<Vec<f32>> = None;
        let mut out = None;
        for w in c.windows(2) {
            let mut s = LlamaStage::load(&model, w[0]..w[1], o()).unwrap();
            match match &x {
                None => s.forward(1, 0, LlamaInput::Tokens(&TOKENS)).unwrap(),
                Some(h) => s.forward(1, 0, LlamaInput::Hidden(h)).unwrap(),
            } {
                LlamaOutput::Hidden(h) => x = Some(h),
                LlamaOutput::Logits(l) | LlamaOutput::Embedding(l) => out = Some(l),
            }
        }
        { let e = rel(&out.unwrap(), &want); assert!(e < GELU_TOL, "split {c:?}: relative err {e}"); }
    }
    let mut head = LlamaStage::load(&model, 0..0, StageOptions { embed: Some(true), ..o() }).unwrap();
    let h = hidden(head.forward(1, 0, LlamaInput::Tokens(&TOKENS)).unwrap());
    assert_eq!(h.len(), TOKENS.len() * hp.hidden_width() as usize);
    let mut rest = LlamaStage::load(&model, 0..6, StageOptions { embed: Some(false), ..o() }).unwrap();
    { let e = rel(&logits(rest.forward(1, 0, LlamaInput::Hidden(&h)).unwrap()), &want); assert!(e < GELU_TOL, "embedding-only head: relative err {e}"); }
    if !moe {
        // Layers 4 and 5 read layers 3 and 2's caches: a stage without those is refused.
        let err = LlamaStage::load(&model, 3..6, o()).err().expect("layer 5 needs layer 2").to_string();
        assert!(err.contains("must stay on one device"), "{err}");
    }

    // Word by word, and a prompt fed two words at a time.
    let mut s = LlamaStage::load(&model, 0..6, o()).unwrap();
    for p in 0..TOKENS.len() {
        let got = logits(s.forward(9, p as u32, LlamaInput::Tokens(&TOKENS[p..p + 1])).unwrap());
        { let e = rel(&got, rows(&want, V, p..p + 1)); assert!(e < GELU_TOL, "decode pos {p}: relative err {e}"); }
    }
    let mut c = LlamaStage::load(&model, 0..6, StageOptions { prefill_chunk: 2, ..o() }).unwrap();
    { let e = rel(&logits(c.forward(1, 0, LlamaInput::Tokens(&TOKENS)).unwrap()), &want); assert!(e < GELU_TOL, "chunked prefill: relative err {e}"); }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Qwen4 (qwen4exp): four parallel residual streams mixed before every block (no layer norms),
/// Qwen3.5's delta nets (with a sigmoid output gate) and gated attention, experts + a shared
/// expert, and an n-gram hash embedding at layer 1 whose table rows the head reads from the file
/// and passes on with the hidden state. The prompt has an end-of-text word (2), which cuts the
/// n-grams. Checked: every layer, splits (one right before the n-gram layer), an embedding-only
/// head, word by word, chunks, and the table stored as Q8_0.
#[test]
fn qwen4_matches_reference() {
    for q8 in [false, true] {
        qwen4_check(q8);
    }
}

fn qwen4_check(q8: bool) {
    if fixture().is_none() {
        return;
    }
    const TOKS: [u32; 11] = [1, 5, 9, 23, 2, 42, 7, 9, 23, 11, 3];
    let tools = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools");
    let dir = std::env::temp_dir().join(format!("clamor-qwen4-{}-{q8}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let model = dir.join("m.gguf").display().to_string();
    let py = |args: &[String]| assert!(std::process::Command::new("python3").args(args).status().unwrap().success());
    let mut gen = vec![format!("{tools}/gen_tiny_llama.py"), model.clone(), "--layers".into(), "4".into(), "--arch".into(), "qwen4exp".into()];
    if q8 {
        gen.push("--q8".into());
    }
    py(&gen);
    py(&[format!("{tools}/ref_forward.py"), model.clone(), dir.join("r.npz").display().to_string(), "--tokens".into(), TOKS.map(|t| t.to_string()).join(","), "--raw".into(), dir.display().to_string()]);
    let ref_hidden = read_f32(dir.join("hidden.f32"));
    let want = read_f32(dir.join("logits.f32"));
    let o = || StageOptions { device: cpu(), n_ctx: 32, ..Default::default() };
    let rel = |got: &[f32], want: &[f32]| max_err(got, want) / want.iter().fold(1f32, |m, v| m.max(v.abs()));

    let mut full = LlamaStage::load(&model, 0..4, o()).unwrap();
    let hp = full.hparams().clone();
    assert_eq!((hp.stream_width(), hp.hidden_width()), (256, 256 + 4 * 32), "4 streams of 64, then the n-gram rows");
    assert!(hp.is_recurrent(0) && !hp.is_recurrent(3) && !full.can_rewind());
    let per = TOKS.len() * hp.stream_width() as usize;
    let (out, traced) = full.forward_traced(1, 0, LlamaInput::Tokens(&TOKS)).unwrap();
    for (l, h) in traced.iter().enumerate() {
        let err = rel(h, &ref_hidden[l * per..(l + 1) * per]);
        assert!(err < 1e-4, "q8 {q8}: layer {l} relative err {err}");
    }
    let v = hp.n_vocab as usize;
    assert!(rel(&logits(out), &want) < 1e-4, "q8 {q8}: logits");

    for c in [vec![0u32, 1, 4], vec![0, 2, 4], vec![0, 1, 3, 4]] {
        let mut x: Option<Vec<f32>> = None;
        let mut out = None;
        for w in c.windows(2) {
            let mut s = LlamaStage::load(&model, w[0]..w[1], o()).unwrap();
            match match &x {
                None => s.forward(1, 0, LlamaInput::Tokens(&TOKS)).unwrap(),
                Some(h) => s.forward(1, 0, LlamaInput::Hidden(h)).unwrap(),
            } {
                LlamaOutput::Hidden(h) => x = Some(h),
                LlamaOutput::Logits(l) | LlamaOutput::Embedding(l) => out = Some(l),
            }
        }
        assert!(rel(&out.unwrap(), &want) < 1e-4, "q8 {q8}: split {c:?}");
    }
    let mut head = LlamaStage::load(&model, 0..0, StageOptions { embed: Some(true), ..o() }).unwrap();
    let h = hidden(head.forward(1, 0, LlamaInput::Tokens(&TOKS)).unwrap());
    assert_eq!(h.len(), TOKS.len() * hp.hidden_width() as usize);
    let mut rest = LlamaStage::load(&model, 0..4, StageOptions { embed: Some(false), ..o() }).unwrap();
    assert!(rel(&logits(rest.forward(1, 0, LlamaInput::Hidden(&h)).unwrap()), &want) < 1e-4, "q8 {q8}: embedding-only head");

    // Word by word (the n-grams and the convolution carry over), and in chunks of 2 and 3.
    let mut s = LlamaStage::load(&model, 0..4, o()).unwrap();
    for p in 0..TOKS.len() {
        let got = logits(s.forward(9, p as u32, LlamaInput::Tokens(&TOKS[p..p + 1])).unwrap());
        assert!(rel(&got, rows(&want, v, p..p + 1)) < 1e-4, "q8 {q8}: decode pos {p}");
    }
    for chunk in [2, 3] {
        let mut c = LlamaStage::load(&model, 0..4, StageOptions { prefill_chunk: chunk, ..o() }).unwrap();
        assert!(rel(&logits(c.forward(1, 0, LlamaInput::Tokens(&TOKS)).unwrap()), &want) < 1e-4, "q8 {q8}: chunks of {chunk}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Embedding models: Qwen3-Embedding (causal, last token) and EmbeddingGemma (attention both
/// ways, its sliding windows reaching half their width each side; mean pooling; two projections
/// after pooling). The vector matches numpy per layer and at the end, whole and split, and every
/// way of asking the tail gives the vector (it has no words).
#[test]
fn embedding_models_match_reference() {
    if fixture().is_none() {
        return;
    }
    // Longer than Gemma's tiny window (3), so the window both ways matters.
    const TEXT: [u32; 9] = [1, 5, 9, 23, 42, 7, 3, 8, 11];
    let tools = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools");
    for (arch, layers, pooling) in [("qwen3", 4u32, Pooling::Last), ("gemma3", 8, Pooling::Mean)] {
        let dir = std::env::temp_dir().join(format!("clamor-embed-{arch}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let model = dir.join("m.gguf").display().to_string();
        let py = |args: &[String]| assert!(std::process::Command::new("python3").args(args).status().unwrap().success());
        py(&[format!("{tools}/gen_tiny_llama.py"), model.clone(), "--layers".into(), layers.to_string(), "--arch".into(), arch.into(), "--embed".into()]);
        py(&[format!("{tools}/ref_forward.py"), model.clone(), dir.join("r.npz").display().to_string(), "--tokens".into(), TEXT.map(|t| t.to_string()).join(","), "--raw".into(), dir.display().to_string()]);
        let ref_hidden = read_f32(dir.join("hidden.f32"));
        let want = read_f32(dir.join("logits.f32"));
        assert_eq!(want.len(), E);
        let o = || StageOptions { device: cpu(), n_ctx: 32, ..Default::default() };
        let mut full = LlamaStage::load(&model, 0..layers, o()).unwrap();
        let hp = full.hparams().clone();
        assert_eq!(hp.embed, Some(EmbedHparams { pooling, bidirectional: arch == "gemma3" }), "{arch}");
        let vector = |o: LlamaOutput| match o {
            LlamaOutput::Embedding(v) => v,
            _ => panic!("{arch}: expected the text's vector"),
        };
        let rel = |got: &[f32], want: &[f32]| max_err(got, want) / want.iter().fold(1f32, |m, v| m.max(v.abs()));
        let per = TEXT.len() * E;
        let (out, traced) = full.forward_traced(1, 0, LlamaInput::Tokens(&TEXT)).unwrap();
        for (l, h) in traced.iter().enumerate() {
            let e = rel(h, &ref_hidden[l * per..(l + 1) * per]);
            assert!(e < GELU_TOL, "{arch} layer {l}: relative err {e}");
        }
        let v = vector(out);
        let len = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((len - 1.0).abs() < 1e-4, "{arch}: length {len}");
        assert!(max_err(&v, &want) < GELU_TOL, "{arch}: vector err {}", max_err(&v, &want));
        // The tail answers with the vector however it is asked; a text starts at position 0.
        let v2 = vector(full.forward_logits(2, 0, LlamaInput::Tokens(&TEXT), Logits::Last).unwrap());
        assert!(max_err(&v2, &want) < GELU_TOL, "{arch}: asked for logits");
        assert!(full.forward(3, 4, LlamaInput::Tokens(&TEXT)).is_err(), "{arch}: a text in the middle");
        // Split across two devices: the hidden states travel, the tail pools.
        let cut = layers / 2 + 1;
        let mut a = LlamaStage::load(&model, 0..cut, o()).unwrap();
        let mut b = LlamaStage::load(&model, cut..layers, o()).unwrap();
        let h = hidden(a.forward(1, 0, LlamaInput::Tokens(&TEXT)).unwrap());
        let v3 = vector(b.forward(1, 0, LlamaInput::Hidden(&h)).unwrap());
        assert!(max_err(&v3, &want) < GELU_TOL, "{arch}: split at {cut}: err {}", max_err(&v3, &want));
        // Texts longer than a prefill chunk are still taken whole.
        let mut small = LlamaStage::load(&model, 0..layers, StageOptions { prefill_chunk: 4, ..o() }).unwrap();
        let v4 = vector(small.forward(1, 0, LlamaInput::Tokens(&TEXT)).unwrap());
        assert!(max_err(&v4, &want) < GELU_TOL, "{arch}: with small chunks");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Regression: a traced pass after a plain one on the same stage (and the other way round) read
/// the allocator's old plan: wrong hidden states, or a crash.
#[test]
fn traced_and_plain_passes_can_alternate() {
    let Some(f) = fixture() else { return };
    let mut s = stage(f, 0..N_LAYER, cpu());
    for round in 0..2u64 {
        let _ = s.forward(50 + round, 0, LlamaInput::Tokens(&TOKENS)).unwrap();
        let (out, traced) = s.forward_traced(60 + round, 0, LlamaInput::Tokens(&TOKENS)).unwrap();
        for (l, h) in traced.iter().enumerate() {
            assert!(max_err(h, &f.hidden[l]) < 1e-4, "round {round} layer {l}: err {}", max_err(h, &f.hidden[l]));
        }
        assert!(max_err(&logits(out), &f.logits) < 1e-4, "round {round} logits");
        let again = logits(s.forward(70 + round, 0, LlamaInput::Tokens(&TOKENS)).unwrap());
        assert!(max_err(&again, &f.logits) < 1e-4, "round {round}: plain after traced");
    }
}

/// Pictures: the image encoder against tools/ref_vision.py, then a Gemma 3 model with a picture
/// in its prompt against tools/ref_forward.py: whole, split across two devices (the second knows
/// only where the picture is), and in prefill chunks smaller than the picture.
#[test]
fn pictures_match_reference() {
    if fixture().is_none() {
        return;
    }
    let tools = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools");
    let dir = std::env::temp_dir().join(format!("clamor-vision-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = |f: &str| dir.join(f).display().to_string();
    let py = |args: &[String]| assert!(std::process::Command::new("python3").args(args).status().unwrap().success());
    py(&[format!("{tools}/gen_tiny_vision.py"), p("v.gguf"), "--out-dim".into(), E.to_string()]);
    py(&[format!("{tools}/gen_tiny_llama.py"), p("m.gguf"), "--layers".into(), "4".into(), "--arch".into(), "gemma3".into()]);

    // The encoder, on pixels as Clamor prepares them.
    let mut enc = VisionEncoder::load(&p("v.gguf"), cpu(), 0).unwrap();
    assert_eq!((enc.hp.n_tokens, enc.hp.out_dim), (16, E as u32));
    let img = Rgb { width: 30, height: 20, data: (0..30 * 20 * 3).map(|i| (i * 37 % 251) as u8).collect() };
    let px = enc.pixels(&img);
    let raw = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    std::fs::write(p("px.f32"), raw(&px)).unwrap();
    py(&[format!("{tools}/ref_vision.py"), p("v.gguf"), p("px.f32"), p("rows.f32")]);
    let want_rows = read_f32(dir.join("rows.f32"));
    let rows = enc.encode(&img).unwrap();
    let scale = want_rows.iter().fold(0f32, |m, v| m.max(v.abs()));
    let err = rows.iter().zip(&want_rows).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) / scale;
    // Attention keeps K and V in f16 (flash attention).
    assert!(err < 5e-3, "encoder: relative err {err}");

    // The model with the picture at positions 2..18 (16 image words) among words.
    let mut toks: Vec<u32> = vec![1, 5];
    toks.extend(std::iter::repeat_n(3u32, 16));
    toks.extend([9, 23, 42, 7]);
    let at = 2u32;
    std::fs::write(p("pic.f32"), raw(&rows)).unwrap();
    let ts = toks.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",");
    py(&[format!("{tools}/ref_forward.py"), p("m.gguf"), p("r.npz"), "--tokens".into(), ts, "--raw".into(), dir.display().to_string(), "--pictures".into(), p("pic.f32"), "--picture-at".into(), at.to_string()]);
    let want = read_f32(dir.join("logits.f32"));
    let o = || StageOptions { device: cpu(), n_ctx: 32, ..Default::default() };
    let pic = || vec![PictureRows { at, rows: rows.clone() }];
    let check = |got: &[f32], what: &str| {
        let e = max_err(got, &want);
        assert!(e < GELU_TOL, "{what}: err {e}");
    };
    let mut whole = LlamaStage::load(&p("m.gguf"), 0..4, o()).unwrap();
    whole.set_pictures(1, pic()).unwrap();
    check(&logits(whole.forward(1, 0, LlamaInput::Tokens(&toks)).unwrap()), "whole");
    // Without the picture the answer differs (the test would notice it missing).
    let plain = logits(whole.forward(2, 0, LlamaInput::Tokens(&toks)).unwrap());
    assert!(max_err(&plain, &want) > 1e-2, "the picture made no difference");

    // Split: the head puts the picture in; the second device needs only its place.
    let mut a = LlamaStage::load(&p("m.gguf"), 0..2, o()).unwrap();
    let mut b = LlamaStage::load(&p("m.gguf"), 2..4, o()).unwrap();
    a.set_pictures(1, pic()).unwrap();
    b.set_spans(1, vec![at..at + 16]);
    let h = hidden(a.forward(1, 0, LlamaInput::Tokens(&toks)).unwrap());
    check(&logits(b.forward(1, 0, LlamaInput::Hidden(&h)).unwrap()), "split");
    // Without its place, the second device's attention is wrong.
    let wrong = logits(b.forward(2, 0, LlamaInput::Hidden(&h)).unwrap());
    assert!(max_err(&wrong, &want) > 1e-3, "the picture's place made no difference");

    // Prefill chunks of 4: a chunk stops before the picture, the next holds all of it.
    let mut small = LlamaStage::load(&p("m.gguf"), 0..4, StageOptions { prefill_chunk: 4, ..o() }).unwrap();
    small.set_pictures(1, pic()).unwrap();
    check(&logits(small.forward(1, 0, LlamaInput::Tokens(&toks)).unwrap()), "chunks of 4");
    // A word after the prompt (incremental decode) sees the picture in the cache.
    let mut seq = toks.clone();
    seq.push(11);
    let ts = seq.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",");
    py(&[format!("{tools}/ref_forward.py"), p("m.gguf"), p("r2.npz"), "--tokens".into(), ts, "--raw".into(), dir.join("next").display().to_string(), "--pictures".into(), p("pic.f32"), "--picture-at".into(), at.to_string()]);
    let next = read_f32(dir.join("next/logits.f32"));
    let got = logits(small.forward(1, toks.len() as u32, LlamaInput::Tokens(&[11])).unwrap());
    let e = max_err(&got, &next[toks.len() * V..]);
    assert!(e < GELU_TOL, "next word: err {e}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn qwen3vl_pictures_match_reference() {
    if fixture().is_none() {
        return;
    }
    let tools = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools");
    let dir = std::env::temp_dir().join(format!("clamor-qwen-vision-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = |f: &str| dir.join(f).display().to_string();
    let py = |args: &[String]| assert!(std::process::Command::new("python3").args(args).status().unwrap().success());
    py(&[format!("{tools}/gen_tiny_vision.py"), p("v.gguf"), "--proj".into(), "qwen3vl".into(), "--out-dim".into(), E.to_string()]);
    py(&[format!("{tools}/gen_tiny_llama.py"), p("m.gguf"), "--layers".into(), "4".into(), "--arch".into(), "qwen3vl".into()]);

    // The encoder: a 50 x 30 picture keeps its shape, grown to the fewest words allowed (8): 64 x
    // 48 pixels, 8 x 6 patches (the learned positions stretched from 8 x 8), 4 x 3 image words.
    let mut enc = VisionEncoder::load(&p("v.gguf"), cpu(), 0).unwrap();
    assert_eq!((enc.hp.row_width(), enc.hp.deepstack.clone()), (3 * E as u32, vec![0, 2]));
    let img = Rgb { width: 50, height: 30, data: (0..50 * 30 * 3).map(|i| (i * 37 % 251) as u8).collect() };
    assert_eq!((enc.hp.input_size(50, 30), enc.hp.grid(50, 30)), ((64, 48), (4, 3)));
    // A 4K photo: shrunk to at most 1024 words, keeping its shape (as Hugging Face's smart_resize).
    assert_eq!((enc.hp.input_size(3840, 2160), enc.hp.words(3840, 2160)), ((672, 384), 1008));
    let (px, w, h) = enc.pixels_sized(&img);
    let raw = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    std::fs::write(p("px.f32"), raw(&px)).unwrap();
    py(&[format!("{tools}/ref_vision.py"), p("v.gguf"), p("px.f32"), p("rows.f32"), w.to_string(), h.to_string()]);
    let want_rows = read_f32(dir.join("rows.f32"));
    let rows = enc.encode(&img).unwrap();
    assert_eq!(rows.len(), want_rows.len());
    let scale = want_rows.iter().fold(0f32, |m, v| m.max(v.abs()));
    let err = rows.iter().zip(&want_rows).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) / scale;
    // Attention keeps K and V in f16 (flash attention); ggml's CPU GELU reads an f16 table.
    assert!(err < 5e-3, "encoder: relative err {err}");

    // The model with the picture at positions 2..14 (12 image words) among words: text after
    // it goes on from position 2 + 4 (its longer side), not 14.
    let (at, grid) = (2u32, (4u32, 3u32));
    let mut toks: Vec<u32> = vec![1, 5];
    toks.extend(std::iter::repeat_n(3u32, 12));
    toks.extend([9, 23, 42, 7]);
    std::fs::write(p("pic.f32"), raw(&rows)).unwrap();
    let reference = |toks: &[u32], out: &str| {
        let ts = toks.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",");
        py(&[format!("{tools}/ref_forward.py"), p("m.gguf"), p("r.npz"), "--tokens".into(), ts, "--raw".into(), p(out), "--pictures".into(), p("pic.f32"), "--picture-at".into(), at.to_string(), "--grid".into(), format!("{},{}", grid.0, grid.1)]);
        read_f32(dir.join(out).join("logits.f32"))
    };
    let want = reference(&toks, "first");
    let o = || StageOptions { device: cpu(), n_ctx: 32, ..Default::default() };
    let pic = || vec![PictureRows { at, rows: rows.clone() }];
    let grids = || vec![(at, grid.0, grid.1)];
    let check = |got: &[f32], what: &str| {
        let e = max_err(got, &want);
        assert!(e < GELU_TOL, "{what}: err {e}");
    };
    let mut whole = LlamaStage::load(&p("m.gguf"), 0..4, o()).unwrap();
    whole.set_grids(1, grids());
    whole.set_pictures(1, pic()).unwrap();
    check(&logits(whole.forward(1, 0, LlamaInput::Tokens(&toks)).unwrap()), "whole");
    // Without the grid (plain positions) the answer differs.
    whole.set_pictures(2, pic()).unwrap();
    let plain = logits(whole.forward(2, 0, LlamaInput::Tokens(&toks)).unwrap());
    assert!(max_err(&plain, &want) > 1e-3, "the grid made no difference");

    // Split: the head (holding the deepstack layers) puts the picture in; the second device
    // needs only the grid.
    let mut a = LlamaStage::load(&p("m.gguf"), 0..2, o()).unwrap();
    let mut b = LlamaStage::load(&p("m.gguf"), 2..4, o()).unwrap();
    a.set_grids(1, grids());
    a.set_pictures(1, pic()).unwrap();
    b.set_grids(1, grids());
    let h = hidden(a.forward(1, 0, LlamaInput::Tokens(&toks)).unwrap());
    check(&logits(b.forward(1, 0, LlamaInput::Hidden(&h)).unwrap()), "split");
    // A head without all the deepstack layers can't take pictures.
    let mut short = LlamaStage::load(&p("m.gguf"), 0..1, o()).unwrap();
    assert!(short.set_pictures(1, pic()).is_err());

    // Prefill chunks of 4, then a word after the prompt: its position follows the picture's grid.
    let mut small = LlamaStage::load(&p("m.gguf"), 0..4, StageOptions { prefill_chunk: 4, ..o() }).unwrap();
    small.set_grids(1, grids());
    small.set_pictures(1, pic()).unwrap();
    check(&logits(small.forward(1, 0, LlamaInput::Tokens(&toks)).unwrap()), "chunks of 4");
    let mut seq = toks.clone();
    seq.push(11);
    let next = reference(&seq, "next");
    let got = logits(small.forward(1, toks.len() as u32, LlamaInput::Tokens(&[11])).unwrap());
    let e = max_err(&got, &next[toks.len() * V..]);
    assert!(e < GELU_TOL, "next word: err {e}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Gemma 4 pictures: its own encoder; a picture's places read padding from the per-layer table;
/// in this tiny model (width 64, like the 12B and up) a picture's words see each other both ways
/// on sliding layers, within the window.
#[test]
fn gemma4_pictures_match_reference() {
    pictures_check("gemma4", "gemma4", 6, 2);
}

/// Qwen3.5 pictures: Qwen3-VL's encoder without deepstack rows, multi-axis RoPE in a model with
/// recurrent layers.
#[test]
fn qwen35_pictures_match_reference() {
    pictures_check("qwen35", "qwen3vl-plain", 4, 2);
}

/// A tiny model `arch` with `layers` layers and encoder `proj`: the encoder against numpy, then
/// the model with a picture (whole, split at `cut`, in prefill chunks, the next word).
fn pictures_check(arch: &str, proj: &str, layers: u32, cut: u32) {
    if fixture().is_none() {
        return;
    }
    let tools = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools");
    let dir = std::env::temp_dir().join(format!("clamor-pictures-{arch}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = |f: &str| dir.join(f).display().to_string();
    let py = |args: &[String]| assert!(std::process::Command::new("python3").args(args).status().unwrap().success());
    let mut gen_v = vec![format!("{tools}/gen_tiny_vision.py"), p("v.gguf"), "--out-dim".into(), E.to_string(), "--proj".into(), proj.trim_end_matches("-plain").into()];
    if proj.ends_with("-plain") {
        gen_v.push("--no-deepstack".into());
    }
    py(&gen_v);
    py(&[format!("{tools}/gen_tiny_llama.py"), p("m.gguf"), "--layers".into(), layers.to_string(), "--arch".into(), arch.into()]);

    let mut enc = VisionEncoder::load(&p("v.gguf"), cpu(), 0).unwrap();
    assert_eq!(enc.hp.row_width(), E as u32);
    // A small budget keeps the tiny model's prompt short (Gemma 4's own is 280 words).
    enc.hp.max_words = 12;
    let img = Rgb { width: 50, height: 30, data: (0..50 * 30 * 3).map(|i| (i * 37 % 251) as u8).collect() };
    let (px, w, h) = enc.pixels_sized(&img);
    let (nx, ny) = enc.hp.grid(50, 30);
    assert!(nx * ny <= 12 && nx > ny, "{nx} x {ny}");
    let raw = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    std::fs::write(p("px.f32"), raw(&px)).unwrap();
    py(&[format!("{tools}/ref_vision.py"), p("v.gguf"), p("px.f32"), p("rows.f32"), w.to_string(), h.to_string()]);
    let want_rows = read_f32(dir.join("rows.f32"));
    let rows = enc.encode(&img).unwrap();
    assert_eq!(rows.len(), want_rows.len());
    let scale = want_rows.iter().fold(0f32, |m, v| m.max(v.abs()));
    let err = rows.iter().zip(&want_rows).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) / scale;
    assert!(err < 5e-3, "encoder: relative err {err}");

    let (at, n_pic) = (2u32, nx * ny);
    let mut toks: Vec<u32> = vec![1, 5];
    toks.extend(std::iter::repeat_n(3u32, n_pic as usize));
    toks.extend([9, 23, 42, 7]);
    std::fs::write(p("pic.f32"), raw(&rows)).unwrap();
    let reference = |toks: &[u32], out: &str| {
        let ts = toks.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",");
        py(&[format!("{tools}/ref_forward.py"), p("m.gguf"), p("r.npz"), "--tokens".into(), ts, "--raw".into(), p(out), "--pictures".into(), p("pic.f32"), "--picture-at".into(), at.to_string(), "--grid".into(), format!("{nx},{ny}")]);
        read_f32(dir.join(out).join("logits.f32"))
    };
    let want = reference(&toks, "first");
    let o = || StageOptions { device: cpu(), n_ctx: 32, ..Default::default() };
    let pic = || vec![PictureRows { at, rows: rows.clone() }];
    let rel = |got: &[f32], want: &[f32]| max_err(got, want) / want.iter().fold(1f32, |m, v| m.max(v.abs()));
    let check = |got: &[f32], what: &str| {
        let e = rel(got, &want);
        assert!(e < GELU_TOL, "{what}: relative err {e}");
    };
    let mut whole = LlamaStage::load(&p("m.gguf"), 0..layers, o()).unwrap();
    whole.set_grids(1, vec![(at, nx, ny)]);
    whole.set_pictures(1, pic()).unwrap();
    check(&logits(whole.forward(1, 0, LlamaInput::Tokens(&toks)).unwrap()), "whole");
    let plain = logits(whole.forward(2, 0, LlamaInput::Tokens(&toks)).unwrap());
    assert!(rel(&plain, &want) > 1e-2, "the picture made no difference");

    // Split: the second device gets the picture's place and grid.
    let mut a = LlamaStage::load(&p("m.gguf"), 0..cut, o()).unwrap();
    let mut b = LlamaStage::load(&p("m.gguf"), cut..layers, o()).unwrap();
    a.set_grids(1, vec![(at, nx, ny)]);
    a.set_pictures(1, pic()).unwrap();
    b.set_grids(1, vec![(at, nx, ny)]);
    b.set_spans(1, vec![at..at + n_pic]);
    let h = hidden(a.forward(1, 0, LlamaInput::Tokens(&toks)).unwrap());
    check(&logits(b.forward(1, 0, LlamaInput::Hidden(&h)).unwrap()), "split");

    let mut small = LlamaStage::load(&p("m.gguf"), 0..layers, StageOptions { prefill_chunk: 4, ..o() }).unwrap();
    small.set_grids(1, vec![(at, nx, ny)]);
    small.set_pictures(1, pic()).unwrap();
    check(&logits(small.forward(1, 0, LlamaInput::Tokens(&toks)).unwrap()), "chunks of 4");
    let mut seq = toks.clone();
    seq.push(11);
    let next = reference(&seq, "next");
    let got = logits(small.forward(1, toks.len() as u32, LlamaInput::Tokens(&[11])).unwrap());
    let e = rel(&got, &next[toks.len() * V..]);
    assert!(e < GELU_TOL, "next word: relative err {e}");
    let _ = std::fs::remove_dir_all(&dir);
}
