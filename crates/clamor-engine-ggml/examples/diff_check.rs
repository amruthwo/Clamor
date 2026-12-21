//! Differential check of a real model: does it answer the same when Clamor runs it the ways it
//! can (split across devices, hidden states sent as f16 or int8, prompts fed in chunks, a 16-bit
//! KV cache) as when it runs whole, on one device, in f32? Catches what tiny random test models
//! cannot: real weights' value ranges (Gemma 3 4B's hidden states reach 246888 mid-model, past
//! f16's 65504, which once made split Gemma write nothing), window edges, cut-point mistakes.
//!
//!     cargo run --release -p clamor-engine-ggml --example diff_check -- MODEL.gguf [--quick] [--steps N] [--json OUT.json] [--device N]
//!
//! For each prompt (short, a few turns, a long one past sliding windows): the reference run
//! records every layer's largest |value| and greedy-decodes `steps` words. Each variant then feeds
//! the same prompt and, word by word, the reference's words (teacher forcing, so one near-tie does
//! not derail the rest), and its logits are compared:
//!  - non-finite logits, or a different top word where the reference's top two are not close: FAIL;
//!  - relative L2 logit error over a ceiling for the variant's precision: FAIL;
//!  - the reference itself writing a run of invisible (control) tokens: FAIL.
//! Exit status 1 on any FAIL. `tools/diff_models.py` runs it over a list of real models.
use clamor_engine_ggml::*;
use clamor_transport::frame::DType;
use std::fmt::Write as _;

const F16_MAX: f32 = 65504.0;

struct Variant {
    name: String,
    /// Stage boundaries, e.g. [0, 12, 26] (two stages); [0, L] is one stage.
    cuts: Vec<u32>,
    wire: DType,
    prefill_chunk: u32,
    kv: KvType,
    /// Largest relative logit error accepted.
    ceiling: f32,
    /// A way Clamor runs models by default (a difference fails), or an opt-in one (a warning:
    /// int8 between devices is only used when asked for).
    required: bool,
}

struct Reference {
    prompt: Vec<u32>,
    /// Per step (0 = after the prompt): the logits, and the word chosen.
    logits: Vec<Vec<f32>>,
    words: Vec<u32>,
    /// Per layer: the largest |value| written.
    layer_max: Vec<f32>,
}

fn opts(device: usize, n_ctx: u32, chunk: u32, kv: KvType, embed: Option<bool>) -> StageOptions {
    StageOptions { device, n_ctx, prefill_chunk: chunk, kv_type: kv, embed, ..Default::default() }
}

fn last_logits(o: LlamaOutput, vocab: usize) -> Vec<f32> {
    match o {
        LlamaOutput::Logits(l) => l[l.len() - vocab..].to_vec(),
        LlamaOutput::Hidden(_) | LlamaOutput::Embedding(_) => panic!("expected logits"),
    }
}

fn argmax(x: &[f32]) -> u32 {
    x.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap()
}

/// The gap between the two largest values.
fn top2_gap(x: &[f32]) -> f32 {
    let (mut a, mut b) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &v in x {
        if v > a {
            b = a;
            a = v;
        } else if v > b {
            b = v;
        }
    }
    a - b
}

fn reference(path: &str, hp: &LlamaHparams, tok: &Tokenizer, prompt: Vec<u32>, steps: usize, device: usize) -> Reference {
    let vocab = tok.vocab_size();
    let n_ctx = (prompt.len() + steps + 8) as u32;
    let mut s = LlamaStage::load(path, 0..hp.n_layer, opts(device, n_ctx, 1 << 20, KvType::F32, None)).expect("load reference");
    let mut layer_max = vec![0f32; hp.n_layer as usize];
    let (mut logits, mut words) = (Vec::new(), Vec::new());
    let (mut input, mut pos) = (prompt.clone(), 0u32);
    for _ in 0..steps {
        let (out, traced) = s.forward_traced_with(1, pos, LlamaInput::Tokens(&input), Logits::Last).expect("reference forward");
        for (l, h) in traced.iter().enumerate() {
            layer_max[l] = layer_max[l].max(h.iter().fold(0f32, |m, v| if v.is_finite() { m.max(v.abs()) } else { f32::INFINITY }));
        }
        let lg = last_logits(out, vocab);
        let w = argmax(&lg);
        pos += input.len() as u32;
        logits.push(lg);
        words.push(w);
        input = vec![w];
    }
    Reference { prompt, logits, words, layer_max }
}

/// Runs `v` on `r`'s prompt and words; returns (worst relative error, unexplained top-word
/// differences, near-tie differences, largest |value| sent between stages, notes).
fn run_variant(path: &str, hp: &LlamaHparams, vocab: usize, r: &Reference, v: &Variant, ceiling: f32, device: usize) -> std::result::Result<(f32, usize, usize, f32, Vec<String>), String> {
    let n_ctx = (r.prompt.len() + r.words.len() + 8) as u32;
    let width = hp.hidden_width();
    let mut stages = Vec::new();
    for (i, w) in v.cuts.windows(2).enumerate() {
        let s = LlamaStage::load(path, w[0]..w[1], opts(device, n_ctx, v.prefill_chunk, v.kv, Some(i == 0))).map_err(|e| e.to_string())?;
        stages.push(s);
    }
    let (mut worst, mut wrong, mut ties, mut sent_max, mut notes) = (0f32, 0usize, 0usize, 0f32, Vec::new());
    let (mut input, mut pos) = (r.prompt.clone(), 0u32);
    for step in 0..r.words.len() {
        let mut out = stages[0].forward_logits(1, pos, LlamaInput::Tokens(&input), Logits::Last).map_err(|e| e.to_string())?;
        for s in stages.iter_mut().skip(1) {
            let LlamaOutput::Hidden(h) = out else { return Err("a middle stage returned logits".into()) };
            sent_max = sent_max.max(h.iter().fold(0f32, |m, x| if x.is_finite() { m.max(x.abs()) } else { f32::INFINITY }));
            // Exactly what a device sends and the next one reads.
            let acts = encode_acts(&h, input.len() as u32, v.wire);
            let h2 = decode_acts(&acts, width).map_err(|e| e.to_string())?;
            out = s.forward_logits(1, pos, LlamaInput::Hidden(&h2), Logits::Last).map_err(|e| e.to_string())?;
        }
        let got = last_logits(out, vocab);
        let want = &r.logits[step];
        if got.iter().any(|x| !x.is_finite()) {
            notes.push(format!("step {step}: non-finite logits"));
            return Ok((f32::INFINITY, wrong + 1, ties, sent_max, notes));
        }
        // Largest single difference (for the near-tie rule), and the relative L2 error over all
        // logits (the error figure: a quantized model's single logits move a lot with tiny input
        // changes, ~9% for Gemma 3 1B behind an f16 embedding, while its words do not).
        let diff = got.iter().zip(want).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        let num: f64 = got.iter().zip(want).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
        let den: f64 = want.iter().map(|b| (*b as f64).powi(2)).sum::<f64>().max(1e-12);
        let rel = (num / den).sqrt() as f32;
        worst = worst.max(rel);
        if argmax(&got) != r.words[step] {
            // A near tie in the reference, within this variant's error: not a bug. Only while
            // the error itself is acceptable: an error of 100% makes every word a "near tie".
            if rel <= ceiling && top2_gap(want) <= 2.0 * diff {
                ties += 1;
            } else {
                wrong += 1;
                notes.push(format!("step {step}: top word {} instead of {} (reference gap {:.3}, error {:.3})", argmax(&got), r.words[step], top2_gap(want), diff));
            }
        }
        pos += input.len() as u32;
        input = vec![r.words[step]];
    }
    Ok((worst, wrong, ties, sent_max, notes))
}

/// The prompts: a short question, a few turns, and a long text (past sliding windows of 512
/// and 1024, and the 512-word prefill chunk) with a question about it.
fn prompts(tok: &Tokenizer, quick: bool) -> Vec<(&'static str, Vec<u32>)> {
    let enc = |m: &[(&str, &str)]| {
        let msgs: Vec<ChatMessage> = m.iter().map(|(r, c)| ChatMessage::new(r, c)).collect();
        encode_chat_opts(tok, &msgs, &ChatOptions { tools: None, enable_thinking: template_can_skip_thinking(tok).then_some(false), ..Default::default() }).expect("chat template")
    };
    let short = enc(&[("user", "What is the capital of France? Answer in one sentence.")]);
    let turns = enc(&[
        ("user", "I have 3 apples and buy 5 more. How many do I have?"),
        ("assistant", "You have 8 apples."),
        ("user", "I give away half of them and then eat one. How many are left? Explain briefly."),
    ]);
    let target = if quick { 700 } else { 1300 };
    let (colours, things, places) = (["red", "blue", "green", "amber", "violet", "grey", "golden"], ["lantern", "ferry", "kettle", "bicycle", "violin", "compass", "teapot", "kite"], ["harbour", "library", "orchard", "station", "market", "lighthouse"]);
    let mut text = String::new();
    let mut n = 0;
    let long = loop {
        for _ in 0..20 {
            let _ = write!(text, "Item {n}: the {} {} was left near the {} at {}:{:02}. ", colours[n % 7], things[(n * 3) % 8], places[(n * 5) % 6], 6 + n % 12, (n * 7) % 60);
            n += 1;
        }
        let q = format!("{text}\n\nWhich items mention a violin near the lighthouse? List their numbers.");
        let p = enc(&[("user", q.as_str())]);
        if p.len() >= target {
            break p;
        }
    };
    vec![("short", short), ("turns", turns), ("long", long)]
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("usage: diff_check MODEL.gguf [--quick] [--steps N] [--json OUT] [--device N]").clone();
    let flag = |n: &str| args.iter().position(|a| a == n).and_then(|i| args.get(i + 1)).cloned();
    let quick = args.iter().any(|a| a == "--quick");
    let steps: usize = flag("--steps").and_then(|s| s.parse().ok()).unwrap_or(if quick { 8 } else { 16 });
    let device: usize = flag("--device").and_then(|s| s.parse().ok()).unwrap_or(CPU_DEVICE);
    let g = GgufFile::open(&path).expect("open");
    let tok = Tokenizer::from_gguf(&g).expect("tokenizer");
    let ends = end_tokens(&g);
    let hp = LlamaHparams::from_gguf(&g).expect("hyperparameters");
    let vocab = tok.vocab_size();
    let l = hp.n_layer;
    let name = std::path::Path::new(&path).file_name().unwrap().to_string_lossy().to_string();
    println!("{name}: {} layers, {} wide (hidden state {})", l, hp.n_embd, hp.hidden_width());

    let mut refs = Vec::new();
    let mut failures = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    let mut layer_max = vec![0f32; l as usize];
    for (label, p) in prompts(&tok, quick) {
        let t0 = std::time::Instant::now();
        let r = reference(&path, &hp, &tok, p, steps, device);
        for (a, b) in layer_max.iter_mut().zip(&r.layer_max) {
            *a = a.max(*b);
        }
        // A run of 8 invisible words before the reply ends: the model (or Clamor) is broken,
        // whatever the variants say. After the end word the app stops, and what the model writes
        // there is no reply (Gemma 4 goes on with control words after "Paris.<turn|>").
        let reply = r.words.iter().position(|w| ends.contains(w)).map_or(&r.words[..], |i| &r.words[..i]);
        let longest = reply.split(|&w| !tok.is_control(w)).map(|s| s.len()).max().unwrap_or(0);
        if longest >= 8 || r.logits.iter().flatten().any(|x| !x.is_finite()) {
            failures.push(format!("reference, {label}: {longest} invisible words in a row or non-finite logits"));
        }
        println!("  reference {label}: {} prompt words, {:.1} s: {:?}", r.prompt.len(), t0.elapsed().as_secs_f64(), tok.decode(&r.words, true).chars().take(80).collect::<String>());
        refs.push((label, r));
    }

    // Range: every layer's largest value against what f16 can carry.
    let (peak_layer, peak) = layer_max.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, v)| (i as u32, *v)).unwrap();
    println!("  largest value: {peak:.0} after layer {peak_layer} ({})", if peak > F16_MAX { "past f16: sent scaled" } else if peak > F16_MAX / 2.0 { "near f16's limit" } else { "fits f16" });
    if !peak.is_finite() {
        failures.push(format!("reference: non-finite values after layer {peak_layer}"));
    }

    // Cut points: a spread, the layer with the largest values, the embedding-only head the
    // coordinator runs (0), and the last layer.
    // Only where Clamor may cut: Gemma 4's layers that share a cache stay on one device, so cuts
    // spread over the layers before that block (and its start).
    let lim = hp.tail_block_start().min(l - 1);
    let mut singles: Vec<u32> = vec![0, (peak_layer + 1).min(lim), lim / 4, lim / 2, 3 * lim / 4, lim];
    if quick {
        singles = vec![0, (peak_layer + 1).min(lim), lim / 2];
    }
    singles.retain(|&c| c <= lim);
    singles.sort();
    singles.dedup();
    let mut variants = Vec::new();
    // Cut 0 comes first: the embedding sent as f16 is the smallest change Clamor makes, and how
    // much it moves the logits is this model's noise floor. Quantized models amplify tiny input
    // changes (their matmuls round activations to 8 bits: ~10% relative L2 for Gemma 3 1B, with
    // the same words), so the other variants are judged against that floor, not a fixed number;
    // real bugs give non-finite logits, wrong words, or errors near 100%.
    for &c in &singles {
        variants.push(Variant { name: format!("cut {c} f16"), cuts: vec![0, c, l], wire: DType::F16, prefill_chunk: 0, kv: KvType::F32, ceiling: if c == 0 { 0.5 } else { 0.1 }, required: true });
    }
    let worst_cut = (peak_layer + 1).min(lim);
    variants.push(Variant { name: format!("cut {worst_cut} int8"), cuts: vec![0, worst_cut, l], wire: DType::I8, prefill_chunk: 0, kv: KvType::F32, ceiling: 0.5, required: false });
    if lim >= 3 {
        variants.push(Variant { name: format!("3 stages {}|{} f16", lim / 3, 2 * lim / 3), cuts: vec![0, lim / 3, 2 * lim / 3, l], wire: DType::F16, prefill_chunk: 0, kv: KvType::F32, ceiling: 0.1, required: true });
    }
    variants.push(Variant { name: "chunks of 37".into(), cuts: vec![0, l], wire: DType::F16, prefill_chunk: 37, kv: KvType::F32, ceiling: 0.1, required: true });
    variants.push(Variant { name: "16-bit KV cache".into(), cuts: vec![0, l], wire: DType::F16, prefill_chunk: 0, kv: KvType::F16, ceiling: 0.1, required: true });

    let mut rows = Vec::new();
    let mut noise: Option<f32> = None;
    for (vi, v) in variants.iter().enumerate() {
        // Required variants: at most 4x the noise floor (and never less than 2%).
        let ceiling = match noise {
            Some(n) if v.required => (4.0 * n).max(0.02),
            _ => v.ceiling,
        };
        let mut floor = 0f32;
        for (label, r) in &refs {
            let t0 = std::time::Instant::now();
            let res = run_variant(&path, &hp, vocab, r, v, ceiling, device);
            let secs = t0.elapsed().as_secs_f64();
            match res {
                // A cut the engine refuses (Gemma 4's shared-cache tail, Qwen4's table): Clamor
                // never makes that layout, so not a failure.
                Err(e) if e.contains("must stay on one device") => {
                    println!("  {:<22} {label:<6} skipped: {e}", v.name);
                    rows.push(serde_json::json!({ "variant": v.name, "prompt": label, "skipped": e }));
                }
                Err(e) => {
                    println!("  {:<22} {label:<6} FAIL: {e}", v.name);
                    failures.push(format!("{} {label}: {e}", v.name));
                    rows.push(serde_json::json!({ "variant": v.name, "prompt": label, "error": e }));
                }
                Ok((err, wrong, ties, sent, notes)) => {
                    floor = floor.max(err);
                    let bad = wrong > 0 || !(err <= ceiling);
                    let verdict = if !bad { "ok  " } else if v.required { "FAIL" } else { "warn" };
                    println!("  {:<22} {label:<6} {verdict} rel L2 {err:.1e} (max {:.0e}), top word {}/{} (+{ties} near ties){}, {secs:.1} s", v.name, ceiling, r.words.len() - wrong - ties, r.words.len(), if v.cuts.len() > 2 { format!(", sent up to {sent:.0}") } else { String::new() });
                    for n in &notes {
                        println!("      {n}");
                    }
                    let line = format!("{} {label}: rel err {err:.2e}, {wrong} wrong top words", v.name);
                    if bad && v.required {
                        failures.push(line);
                    } else if bad {
                        warnings.push(line);
                    }
                    rows.push(serde_json::json!({ "variant": v.name, "prompt": label, "rel_err": if err.is_finite() { err } else { -1.0 }, "wrong": wrong, "ties": ties, "sent_max": if sent.is_finite() { sent } else { -1.0 }, "ok": !bad, "required": v.required, "ceiling": ceiling, "secs": secs }));
                }
            }
        }
        if vi == 0 {
            noise = Some(floor);
            println!("  noise floor (embedding sent as f16): rel L2 {floor:.1e}");
        }
    }
    if let Some(out) = flag("--json") {
        let j = serde_json::json!({ "model": name, "layers": l, "peak": peak, "peak_layer": peak_layer, "noise_floor": noise, "layer_max": layer_max, "rows": rows, "failures": failures, "warnings": warnings });
        std::fs::write(out, serde_json::to_string_pretty(&j).unwrap()).expect("write json");
    }
    for w in &warnings {
        println!("  warning (opt-in only): {w}");
    }
    if failures.is_empty() {
        println!("{name}: all variants agree");
    } else {
        println!("{name}: {} FAILED", failures.len());
        for f in &failures {
            println!("  - {f}");
        }
        std::process::exit(1);
    }
}
