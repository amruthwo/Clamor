//! `GgmlExecutor`: a `LlamaStage` behind the ring transport's `StageExecutor` trait.
//!
//! * Head: token ids in. Every other stage: activations in, decoded from the wire dtype.
//! * Non-tail stages: hidden states out, encoded as f16 (default) or int8.
//! * Tail: samples the next token from the last position's logits and flags end-of-sequence.
//!
//! One KV cache per request id lives inside the `LlamaStage`; `release` frees it.
use crate::gguf::GgufFile;
use crate::llama::{LlamaInput, LlamaOutput, LlamaStage, Logits, StageOptions};
use anyhow::{anyhow, bail, Result};
use bytes::Bytes;
use clamor_transport::codec;
use clamor_transport::frame::{Acts, DType};
use clamor_transport::stage::{InputRows, StageExecutor, StageInput, StageOutput};
use std::collections::HashMap;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// Start of the error a request fails with when the model's scores are not numbers.
pub const NON_FINITE: &str = "the model's numbers broke down";

/// Hidden states as a stage sends them to the next device: f16 (scaled past its range) or int8.
/// Public so tests (and the differential checker, examples/diff_check.rs) use exactly the wire.
pub fn encode_acts(h: &[f32], n_tokens: u32, wire: DType) -> Acts {
    let (dtype, scale, data) = match wire {
        DType::I8 => {
            let (q, s) = codec::quantize_i8(h);
            (DType::I8, s, q)
        }
        _ => {
            let (b, s) = codec::f32_to_f16_scaled(h);
            (DType::F16, s, b)
        }
    };
    Acts { dtype, scale, n_tokens, data: Bytes::from(data) }
}

/// The receiving side of `encode_acts`; `width` is the model's hidden width per token.
pub fn decode_acts(a: &Acts, width: u32) -> Result<Vec<f32>> {
    let h = match a.dtype {
        DType::F16 => codec::f16_to_f32_scaled(&a.data, a.scale),
        DType::I8 => codec::dequantize_i8(&a.data, a.scale),
        DType::None => bail!("activations without a dtype"),
    };
    let want = a.n_tokens as usize * width as usize;
    if h.len() != want {
        bail!("activation frame has {} values, expected {} ({} tokens x {} wide)", h.len(), want, a.n_tokens, width);
    }
    // Values that are not numbers (an overflow on the device before): refuse them here, failing
    // this request, rather than compute on them (garbage, or an abort inside ggml).
    if let Some(bad) = h.iter().find(|v| !v.is_finite()) {
        bail!("{NON_FINITE}: the previous device sent {bad} (a number overflowed there)");
    }
    Ok(h)
}

/// How the tail picks the next token. `temperature == 0` is greedy (argmax).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Sampling {
    pub temperature: f32,
    /// Keep only the k most likely tokens before sampling. 0 means no limit.
    pub top_k: u32,
    /// Base seed; each request's generator is seeded from this and its id, so runs repeat.
    pub seed: u64,
    /// Keep the most likely tokens whose probabilities add up to this (nucleus). 0 or 1: all.
    pub top_p: f32,
    /// Subtracted from a token's score once it has been written (OpenAI's presence penalty):
    /// fewer repeats, e.g. a thinking model going round in circles.
    pub presence_penalty: f32,
    /// Subtracted once per time a token has been written (OpenAI's frequency penalty).
    pub frequency_penalty: f32,
}
impl Default for Sampling {
    fn default() -> Self {
        Self { temperature: 0.0, top_k: 0, seed: 0, top_p: 0.0, presence_penalty: 0.0, frequency_penalty: 0.0 }
    }
}

impl Sampling {
    /// As a ring's request settings (`HeadHandle::submit_with`).
    pub fn to_params(&self) -> bytes::Bytes {
        serde_json::to_vec(self).unwrap_or_default().into()
    }
    pub fn from_params(b: &[u8]) -> Option<Sampling> {
        serde_json::from_slice(b).ok()
    }
    fn penalised(&self) -> bool {
        self.presence_penalty != 0.0 || self.frequency_penalty != 0.0
    }
}

#[derive(Debug, Clone)]
pub struct ExecutorOptions {
    pub stage: StageOptions,
    /// Encoding for activations this stage sends: `F16` (default) or `I8` (a quarter of f32
    /// traffic, lossy: validate before using).
    pub wire: DType,
    pub sampling: Sampling,
    /// End-of-sequence token ids. `None` reads them from the GGUF tokenizer metadata.
    pub eos: Option<Vec<u32>>,
}
impl Default for ExecutorOptions {
    fn default() -> Self {
        Self { stage: StageOptions::default(), wire: DType::F16, sampling: Sampling::default(), eos: None }
    }
}

pub struct GgmlExecutor {
    stage: LlamaStage,
    wire: DType,
    sampling: Sampling,
    eos: Vec<u32>,
    rng: HashMap<u64, u64>,
    live: Arc<AtomicUsize>,
    /// Requests' own settings (sent ahead of their data); the stage's otherwise.
    per_request: HashMap<u64, Sampling>,
    /// For penalties: how often each token has been written in a request.
    written: HashMap<u64, HashMap<u32, u32>>,
}

impl GgmlExecutor {
    /// See `LlamaStage::warm_up`.
    pub fn warm_up(&mut self) -> Result<()> {
        Ok(self.stage.warm_up()?)
    }

    /// Load layers `layers` of the GGUF model at `path`.
    pub fn load(path: &str, layers: Range<u32>, opts: ExecutorOptions) -> Result<Self> {
        if !matches!(opts.wire, DType::F16 | DType::I8) {
            bail!("wire dtype must be F16 or I8, not {:?}", opts.wire);
        }
        let eos = match opts.eos {
            Some(e) => e,
            None => {
                let g = GgufFile::open(path)?;
                let mut ids: Vec<u32> = ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"].iter().filter_map(|k| g.get_u32(k)).collect();
                // Ends of a turn the file may not declare: Llama 3.1+ ends a tool call with
                // <|eom_id|> (which its GGUF does not name), so without it the model wrote the
                // call again and again until the reply ran out. Recognised by their text, as
                // llama.cpp does.
                if let Some(tokens) = g.get_arr_str("tokenizer.ggml.tokens") {
                    // gpt-oss (harmony): <|end|> closes one channel's message (the thinking), not
                    // the reply; <|call|> ends a tool call.
                    let harmony = tokens.iter().any(|t| t == "<|channel|>");
                    for (i, t) in tokens.iter().enumerate() {
                        let ends = match t.as_str() {
                            "<|end|>" => !harmony,
                            "<|call|>" => harmony,
                            "<|eom_id|>" | "<|eot_id|>" | "<|im_end|>" | "<end_of_turn>" | "<|endoftext|>" | "<|end_of_text|>" | "<turn|>" => true,
                            _ => false,
                        };
                        if ends && !ids.contains(&(i as u32)) {
                            ids.push(i as u32);
                        }
                    }
                }
                ids
            }
        };
        let stage = LlamaStage::load(path, layers, opts.stage)?;
        Ok(Self { stage, wire: opts.wire, sampling: opts.sampling, eos, rng: HashMap::new(), live: Arc::new(AtomicUsize::new(0)), per_request: HashMap::new(), written: HashMap::new() })
    }

    pub fn stage(&self) -> &LlamaStage {
        &self.stage
    }
    pub fn eos(&self) -> &[u32] {
        &self.eos
    }
    /// Live count of requests holding a KV cache here. Stays readable after the executor has
    /// been moved into a running stage (for tests and monitoring).
    pub fn live_requests(&self) -> Arc<AtomicUsize> {
        self.live.clone()
    }

    fn update_live(&self) {
        self.live.store(self.stage.live_requests(), Ordering::Relaxed);
    }

    /// Run only `layers` (within this stage's) on incoming activations, for another ring whose
    /// ends run elsewhere (a private chat): activations in, activations out.
    pub fn forward_part(&mut self, request: u64, pos: u32, acts: &Acts, layers: Range<u32>) -> Result<Acts> {
        let h = self.decode(acts)?;
        let out = self.stage.forward_part(request, pos, &h, layers).map_err(|e| anyhow!(e));
        self.update_live();
        Ok(self.encode(&out?, acts.n_tokens))
    }

    fn encode(&self, h: &[f32], n_tokens: u32) -> Acts {
        encode_acts(h, n_tokens, self.wire)
    }

    fn decode(&self, a: &Acts) -> Result<Vec<f32>> {
        decode_acts(a, self.stage.hparams().hidden_width())
    }

    /// The tail's half of speculative decoding. `input` is the last token's activations and then
    /// the draft model's guesses (`drafts`, one fewer than the batch); this model picks its own
    /// token at each position in turn, keeping going while it picks what the draft guessed, and
    /// stops at the first difference (or an end token). Returns the tokens it picked: the guesses
    /// it agreed with, then its own. Each pick uses this request's sampling, penalties and random
    /// numbers exactly as one-at-a-time decoding would, so the reply is the same either way; and
    /// a following batch at an earlier position rewinds the caches past the guesses it dropped.
    pub fn verify_batch(&mut self, request: u64, pos: u32, input: StageInput<'_>, drafts: &[u32]) -> Result<Vec<(u32, bool)>> {
        let res = match input {
            StageInput::Tokens(t) => self.stage.forward_logits(request, pos, LlamaInput::Tokens(t), Logits::All),
            StageInput::Acts(a) => {
                let h = self.decode(&a)?;
                self.stage.forward_logits(request, pos, LlamaInput::Hidden(&h), Logits::All)
            }
        };
        self.update_live();
        let LlamaOutput::Logits(l) = res.map_err(|e| anyhow!(e))? else { bail!("only the last stage checks a draft's guesses") };
        let vocab = self.stage.hparams().n_vocab as usize;
        let n = l.len() / vocab;
        if n != drafts.len() + 1 {
            bail!("a batch of {n} for {} guesses", drafts.len());
        }
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let id = self.sample(request, &l[i * vocab..(i + 1) * vocab])?;
            let eos = self.eos.contains(&id);
            out.push((id, eos));
            if eos || drafts.get(i).is_some_and(|d| *d != id) {
                break;
            }
        }
        Ok(out)
    }

    fn sample(&mut self, request: u64, logits: &[f32]) -> Result<u32> {
        // Scores that are not numbers (a value overflowed somewhere in the model or between
        // devices) used to pick token 0 or the first NaN, often an invisible one, again and
        // again until the context filled: a chat that looked frozen. Fail the request instead.
        if let Some(bad) = logits.iter().find(|v| !v.is_finite()) {
            bail!("{NON_FINITE}: the model's scores for the next word were {bad} (a number overflowed in the model or between devices)");
        }
        let s = self.per_request.get(&request).copied().unwrap_or(self.sampling);
        let id = self.pick(request, logits, s);
        if s.penalised() {
            *self.written.entry(request).or_default().entry(id).or_default() += 1;
        }
        Ok(id)
    }

    fn pick(&mut self, request: u64, logits: &[f32], s: Sampling) -> u32 {
        // Penalties: tokens already written score lower.
        let penalised;
        let logits = match self.written.get(&request).filter(|_| s.penalised()) {
            Some(seen) => {
                let mut l = logits.to_vec();
                for (&t, &n) in seen {
                    if let Some(v) = l.get_mut(t as usize) {
                        *v -= s.presence_penalty + s.frequency_penalty * n as f32;
                    }
                }
                penalised = l;
                &penalised[..]
            }
            None => logits,
        };
        let argmax = || logits.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0 as u32;
        if s.temperature <= 0.0 {
            return argmax();
        }
        let mut idx: Vec<usize> = (0..logits.len()).collect();
        if s.top_k > 0 && (s.top_k as usize) < idx.len() {
            idx.select_nth_unstable_by(s.top_k as usize - 1, |&a, &b| logits[b].total_cmp(&logits[a]));
            idx.truncate(s.top_k as usize);
        }
        let max = idx.iter().map(|&i| logits[i]).fold(f32::NEG_INFINITY, f32::max);
        let mut w: Vec<f64> = idx.iter().map(|&i| (((logits[i] - max) / s.temperature) as f64).exp()).collect();
        // Nucleus: the most likely tokens up to top_p of the probability.
        if s.top_p > 0.0 && s.top_p < 1.0 {
            let mut order: Vec<usize> = (0..idx.len()).collect();
            order.sort_by(|&a, &b| w[b].total_cmp(&w[a]));
            let sum: f64 = w.iter().sum();
            let (mut acc, mut keep) = (0.0, 0);
            for &k in &order {
                acc += w[k] / sum;
                keep += 1;
                if acc >= s.top_p as f64 {
                    break;
                }
            }
            let kept: Vec<usize> = order[..keep].to_vec();
            idx = kept.iter().map(|&k| idx[k]).collect();
            w = kept.iter().map(|&k| w[k]).collect();
        }
        let total: f64 = w.iter().sum();
        let state = self.rng.entry(request).or_insert_with(|| splitmix(s.seed ^ request.wrapping_mul(0x9E37_79B9_7F4A_7C15)) | 1);
        *state = xorshift(*state);
        let mut r = (*state >> 11) as f64 / (1u64 << 53) as f64 * total;
        for (k, &wk) in w.iter().enumerate() {
            r -= wk;
            if r <= 0.0 {
                return idx[k] as u32;
            }
        }
        idx[idx.len() - 1] as u32
    }
}

fn splitmix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}
fn xorshift(mut x: u64) -> u64 {
    x ^= x << 13;
    x ^= x >> 7;
    x ^ (x << 17)
}

impl StageExecutor for GgmlExecutor {
    fn forward(&mut self, request: u64, pos: u32, input: StageInput<'_>) -> Result<StageOutput> {
        // (An embedding model's tail answers with the text's vector instead.)
        let want = Logits::Last;
        let res = match input {
            StageInput::Tokens(t) => self.stage.forward_logits(request, pos, LlamaInput::Tokens(t), want),
            StageInput::Acts(a) => {
                let h = self.decode(&a)?;
                self.stage.forward_logits(request, pos, LlamaInput::Hidden(&h), want)
            }
        };
        self.update_live();
        match res.map_err(|e| anyhow!(e))? {
            LlamaOutput::Hidden(h) => {
                let n = (h.len() / self.stage.hparams().hidden_width() as usize) as u32;
                Ok(StageOutput::Acts(self.encode(&h, n)))
            }
            LlamaOutput::Logits(l) => {
                let id = self.sample(request, &l)?;
                Ok(StageOutput::Token { id, eos: self.eos.contains(&id) })
            }
            LlamaOutput::Embedding(v) => {
                if let Some(bad) = v.iter().find(|x| !x.is_finite()) {
                    bail!("{NON_FINITE}: the vector holds {bad}");
                }
                Ok(StageOutput::Vector(v))
            }
        }
    }

    fn forward_verify(&mut self, request: u64, pos: u32, input: StageInput<'_>, guesses: &[u32]) -> Result<Vec<(u32, bool)>> {
        self.verify_batch(request, pos, input, guesses)
    }

    fn release(&mut self, request: u64) {
        self.stage.release(request);
        self.rng.remove(&request);
        self.per_request.remove(&request);
        self.written.remove(&request);
        self.update_live();
    }

    fn set_params(&mut self, request: u64, params: &[u8]) {
        // How words are picked (when the settings say), and where pictures are.
        let Ok(serde_json::Value::Object(o)) = serde_json::from_slice::<serde_json::Value>(params) else { return };
        if o.keys().any(|k| SAMPLING_KEYS.contains(&k.as_str())) {
            if let Some(s) = Sampling::from_params(params) {
                self.per_request.insert(request, s);
            }
        }
        let spans = picture_spans(&o);
        if !spans.is_empty() {
            self.stage.set_spans(request, spans);
            self.stage.set_grids(request, picture_grids(&o));
        }
    }

    fn set_inputs(&mut self, request: u64, rows: Vec<InputRows>) -> Result<()> {
        let pictures = rows.into_iter().map(|r| crate::llama::PictureRows { at: r.at, rows: r.rows }).collect();
        self.stage.set_pictures(request, pictures).map_err(|e| anyhow!("{e}"))
    }
}

/// The settings that are `Sampling`'s (a request's settings may hold only other things).
const SAMPLING_KEYS: [&str; 6] = ["temperature", "top_k", "seed", "top_p", "presence_penalty", "frequency_penalty"];

/// Where a request's pictures are, from its settings: `"pictures": [[start, end], ...]` (Qwen3-VL:
/// `[start, end, columns, rows]`).
pub fn picture_spans(o: &serde_json::Map<String, serde_json::Value>) -> Vec<Range<u32>> {
    o.get("pictures").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|p| Some(p.get(0)?.as_u64()? as u32..p.get(1)?.as_u64()? as u32)).filter(|r| r.start < r.end).collect()).unwrap_or_default()
}

/// The pictures' grids of image words (first position, columns, rows), for the ones that state
/// one whose size matches their span.
pub fn picture_grids(o: &serde_json::Map<String, serde_json::Value>) -> Vec<(u32, u32, u32)> {
    let num = |p: &serde_json::Value, i: usize| p.get(i).and_then(|v| v.as_u64()).and_then(|v| u32::try_from(v).ok());
    o.get("pictures")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|p| Some((num(p, 0)?, num(p, 1)?, num(p, 2)?, num(p, 3)?)))
                .filter(|&(s, e, nx, ny)| nx > 0 && ny > 0 && e > s && (nx as u64 * ny as u64) == (e - s) as u64)
                .map(|(s, _, nx, ny)| (s, nx, ny))
                .collect()
        })
        .unwrap_or_default()
}

/// One loaded stage used by several rings at once: its own ring (this, as a `StageExecutor`), and
/// the middle of other rings through [`SharedExecutor::part`]. The weights are loaded once; each
/// request has its own KV cache.
#[derive(Clone)]
pub struct SharedExecutor(Arc<std::sync::Mutex<GgmlExecutor>>);

/// Request ids of other rings are tagged into their own range, so they never share a KV cache
/// with this stage's own ring (whose head counts up from 1).
const RING_TAG_SHIFT: u32 = 48;

impl SharedExecutor {
    pub fn new(e: GgmlExecutor) -> Self {
        SharedExecutor(Arc::new(std::sync::Mutex::new(e)))
    }

    /// A view that runs `layers` for ring number `ring` (1 and up).
    pub fn part(&self, layers: Range<u32>, ring: u16) -> PartExecutor {
        assert!(ring > 0, "ring 0 is the stage's own");
        PartExecutor { inner: self.0.clone(), layers, tag: (ring as u64) << RING_TAG_SHIFT }
    }

    pub fn live_requests(&self) -> Arc<AtomicUsize> {
        self.0.lock().unwrap().live_requests()
    }
}

impl StageExecutor for SharedExecutor {
    fn forward(&mut self, request: u64, pos: u32, input: StageInput<'_>) -> Result<StageOutput> {
        self.0.lock().unwrap().forward(request, pos, input)
    }
    fn release(&mut self, request: u64) {
        self.0.lock().unwrap().release(request)
    }
    fn set_params(&mut self, request: u64, params: &[u8]) {
        self.0.lock().unwrap().set_params(request, params)
    }
    fn set_inputs(&mut self, request: u64, rows: Vec<InputRows>) -> Result<()> {
        self.0.lock().unwrap().set_inputs(request, rows)
    }
    fn forward_verify(&mut self, request: u64, pos: u32, input: StageInput<'_>, guesses: &[u32]) -> Result<Vec<(u32, bool)>> {
        self.0.lock().unwrap().verify_batch(request, pos, input, guesses)
    }
}

/// Part of a shared stage, in the middle of another ring.
pub struct PartExecutor {
    inner: Arc<std::sync::Mutex<GgmlExecutor>>,
    layers: Range<u32>,
    tag: u64,
}

impl PartExecutor {
    fn id(&self, request: u64) -> Result<u64> {
        if request >> RING_TAG_SHIFT != 0 {
            bail!("request id {request} is too large for a shared stage");
        }
        Ok(self.tag | request)
    }
}

impl StageExecutor for PartExecutor {
    fn forward(&mut self, request: u64, pos: u32, input: StageInput<'_>) -> Result<StageOutput> {
        let StageInput::Acts(a) = input else {
            bail!("the middle of a ring takes activations, not tokens");
        };
        let id = self.id(request)?;
        Ok(StageOutput::Acts(self.inner.lock().unwrap().forward_part(id, pos, &a, self.layers.clone())?))
    }
    fn release(&mut self, request: u64) {
        if let Ok(id) = self.id(request) {
            self.inner.lock().unwrap().release(id);
        }
    }
    // Only where pictures are matters in the middle of a ring.
    fn set_params(&mut self, request: u64, params: &[u8]) {
        if let (Ok(id), Ok(serde_json::Value::Object(o))) = (self.id(request), serde_json::from_slice::<serde_json::Value>(params)) {
            let spans = picture_spans(&o);
            if !spans.is_empty() {
                let mut inner = self.inner.lock().unwrap();
                inner.stage.set_spans(id, spans);
                inner.stage.set_grids(id, picture_grids(&o));
            }
        }
    }
}

/// Speculative decoding's guesser: a whole small model (the same family as the big one, so the
/// same words) that guesses the next words greedily. It keeps each request's words so far in its
/// own cache, and rewinds past its last guesses when it is asked again.
pub struct ModelDrafter {
    ex: GgmlExecutor,
    /// Per request: how many of its words are in this model's cache for sure (guesses after them
    /// may be wrong).
    known: HashMap<u64, usize>,
}

impl ModelDrafter {
    /// `ex` runs the whole draft model (its sampling is ignored: guesses are greedy).
    pub fn new(mut ex: GgmlExecutor) -> Self {
        ex.sampling = Sampling::default();
        ModelDrafter { ex, known: HashMap::new() }
    }
}

impl clamor_transport::stage::Drafter for ModelDrafter {
    fn guess(&mut self, request: u64, tokens: &[u32], n: usize) -> Vec<u32> {
        let have = self.known.get(&request).copied().unwrap_or(0).min(tokens.len().saturating_sub(1));
        let mut out = Vec::with_capacity(n);
        // The words it has not seen yet (from where it is sure), then one guess at a time.
        let step = |ex: &mut GgmlExecutor, pos: usize, toks: &[u32]| match ex.forward(request, pos as u32, StageInput::Tokens(toks)) {
            Ok(StageOutput::Token { id, .. }) => Some(id),
            _ => None,
        };
        let Some(first) = step(&mut self.ex, have, &tokens[have..]) else { return out };
        self.known.insert(request, tokens.len());
        out.push(first);
        while out.len() < n {
            let pos = tokens.len() + out.len() - 1;
            let Some(t) = step(&mut self.ex, pos, &[*out.last().unwrap()]) else { break };
            out.push(t);
        }
        out
    }

    fn release(&mut self, request: u64) {
        self.known.remove(&request);
        self.ex.release(request);
    }
}
