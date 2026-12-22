//! Coordinator side of the big-model lane: turn a layout into `ShardAssign`s, host stage 0
//! locally (so the API can submit prompts to the head), and track every stage until it is
//! ready, fails, or is released.

use std::time::Duration;
use crate::coordinator::Shared;
use crate::stage::{self, Assignment};
use anyhow::{anyhow, bail, Result};
use anyhow::Context;
use clamor_engine_ggml::{GgufFile, LlamaHparams, Tokenizer};
use std::collections::HashMap;
use std::sync::Arc;
use clamor_muster::plan;
use clamor_proto::*;
use clamor_transport::stage::HeadHandle;
use serde::{Deserialize, Serialize};
use tokio::task::AbortHandle;

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case", tag = "state", content = "detail")]
pub enum StageStatus {
    Loading,
    /// Downloading its layer slice from a node that has the model.
    Fetching { done_bytes: u64, total_bytes: u64 },
    /// Loaded; waiting for its ring links (a neighbour may still be downloading or loading).
    Connecting { load_ms: u64 },
    Ready { load_ms: u64 },
    Failed(String),
}

#[derive(Clone, Debug, Serialize)]
pub struct PipeStage {
    pub node: NodeId,
    pub layer_start: u32,
    pub layer_end: u32,
    /// `host:port` other stages use to reach this one.
    pub addr: String,
    pub status: StageStatus,
    /// Memory planned for this stage (0 when limits were ignored).
    pub need_bytes: u64,
    /// The GPU it runs on (engine device name); None: the CPU.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device: Option<String>,
    /// Its recent time per word (reported by its device).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ms: Option<f32>,
    /// The largest |value| it has sent to the next stage (reported by its device).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sent_max: Option<f32>,
}

#[derive(Serialize)]
pub struct Pipeline {
    pub model: String,
    pub epoch: u32,
    pub n_ctx: u32,
    pub n_layer: u32,
    /// The first layer that must run on the same device as the last (Gemma 4's shared caches);
    /// `n_layer` when any split works.
    pub tail_block: u32,
    /// The first stage reads a word table from the model file (Qwen4): it must run where the file is.
    pub table_on_disk: bool,
    /// An embedding model: turns texts into vectors (/v1/embeddings, finding the parts of long
    /// documents that matter); it cannot write, so chats never use it.
    pub embedding: bool,
    pub act_dtype: ActDType,
    pub stages: Vec<PipeStage>,
    /// What to blame: the first *cause* (a device left, a stage failed to load), else the first
    /// knock-on failure (a running stage stopped, usually because a neighbour's link closed).
    /// Time order alone is not enough: a vanished device's data links close at the same moment
    /// as its control connection, so its neighbours' "link closed" can arrive first.
    pub first_failure: Option<String>,
    #[serde(skip)]
    pub failure_is_cause: bool,
    /// Text in and out (`/api/chat`). `None` if the model's tokenizer is not supported yet;
    /// token ids still work through `/api/generate`.
    #[serde(skip)]
    pub tokenizer: Option<Arc<Tokenizer>>,
    /// Stage 0's link state (here on the coordinator).
    #[serde(skip)]
    pub local_stats: Option<Arc<clamor_transport::stage::StageStats>>,
    /// Why there is no tokenizer, if there isn't one.
    pub tokenizer_note: Option<String>,
    #[serde(skip)]
    pub head: Option<HeadHandle>,
    #[serde(skip)]
    pub local: Option<AbortHandle>,
    /// The coordinator's own loaded stage (stage 0), for private rings' middles.
    #[serde(skip)]
    pub local_exec: Option<crate::stage::ComputeThread>,
    /// Private rings running on this pipeline (see `open_private`).
    #[serde(skip)]
    pub rings: Vec<PrivateRing>,
    /// The model file's id (`ModelInfo::id`), so private rings fetch the same file.
    #[serde(skip)]
    pub model_id: Option<String>,
    /// The model as the planner sees it (to ask "what if a device left").
    #[serde(skip)]
    pub spec: Option<plan::ModelSpec>,
    /// Every stage's device understands a request's own settings (Kind::Params frames); else
    /// requests use the pipeline's (older devices would reject the frame and break the ring).
    pub request_settings: bool,
    /// The image encoder it sees pictures with (a file on the coordinator, which runs the start
    /// of the model), when every stage's device understands pictures; None: it cannot see.
    #[serde(skip)]
    pub encoder: Option<std::path::PathBuf>,
    /// The model it is a copy of (that model's epoch; its own for the first): copies share the
    /// requests for it.
    pub group: u32,
    /// How fast it should answer one request, relative to other copies: the slowest stage's
    /// memory bandwidth over the bytes it reads per token (0: unknown).
    #[serde(skip)]
    pub speed_hint: f64,
    /// The file the coordinator's own stage loaded (kept when its stored parts are cleared).
    #[serde(skip)]
    pub local_path: Option<std::path::PathBuf>,
    /// How it was started (to start it again without a device that failed it).
    #[serde(skip)]
    pub request: Option<PipelineRequest>,
    /// The device its failure is blamed on, and why (plain words).
    #[serde(skip)]
    pub blamed: Option<(NodeId, String)>,
    /// Said to people with its status: "Started again without S24: it stopped answering…".
    pub note: Option<String>,
    /// Speculative decoding: the draft model the coordinator's head guesses with, and whether it
    /// is on (it can be switched off and on while the model runs).
    pub draft_model: Option<String>,
    pub drafting: bool,
    /// A start without the blamed device was tried: done once.
    #[serde(skip)]
    pub retried: bool,
    /// Started with what Molt learned for it (a layout or thread counts it measured faster).
    pub tuned: bool,
    /// Compute threads asked of each device (Molt), by node id.
    #[serde(skip)]
    pub threads: HashMap<String, u32>,
    /// Its stages were told to stop (it failed): done once.
    #[serde(skip)]
    pub stages_stopped: bool,
}

impl Pipeline {
    /// Ready, not failed, and no device of it paused: it can take a request now.
    pub fn can_take(&self, sw: &crate::coordinator::Swarm) -> bool {
        self.ready() && self.failure().is_none() && self.paused_stage(sw).is_none()
    }

    /// A stage whose device is paused (on battery, its owner busy or pausing it), so the model
    /// takes no new requests; running ones finish. Not the coordinator's embedding-only start
    /// (no layers): every request enters there, and passing words in and out is light, so a
    /// paused coordinator still answers (pausing it stopped the whole swarm before).
    pub fn paused_stage<'a>(&'a self, sw: &'a crate::coordinator::Swarm) -> Option<(&'a PipeStage, &'a str)> {
        self.stages.iter().find_map(|s| {
            let why = sw.nodes.get(&s.node)?.paused.as_deref()?;
            (!(s.node == sw.coordinator && s.layer_end == s.layer_start)).then_some((s, why))
        })
    }

    /// The model runs on one device (one stage holds every layer): it can be copied.
    pub fn on_one_device(&self) -> bool {
        self.stages.iter().any(|s| s.layer_start == 0 && s.layer_end == self.n_layer)
    }
}

/// A private chat's ring: its ends on the asker's device, its middle on this pipeline's stages.
pub struct PrivateRing {
    pub ring: u32,
    pub asker: NodeId,
    /// Devices running a middle stage (the coordinator's own is `local`).
    pub members: Vec<NodeId>,
    pub local: Option<AbortHandle>,
    /// The asker is away from home: its two links go through the coordinator (see `RingRelay`).
    pub away: Option<RingRelay>,
}

/// A private ring whose asker is away from home (Buoy). It can't reach the middle's devices, and
/// they can't reach it, so the coordinator passes the two links along: the asker's head dials the
/// first middle stage through it (`head_to`), and the last middle stage dials the coordinator, which
/// hands each connection to the asker (`tails`). Both links stay encrypted end to end (TLS pinned
/// to the asker's certificate): the coordinator only passes bytes it cannot read.
pub struct RingRelay {
    /// The asker's swarm key: only its own Buoy connection may use the relay.
    pub key: [u8; 32],
    pub head_to: String,
    pub tails: Arc<tokio::sync::Mutex<tokio::sync::mpsc::Receiver<tokio::net::TcpStream>>>,
    pub listener: AbortHandle,
}

/// The asker of a private ring, when it is away from home: its key and TLS certificate.
pub struct AwayAsker {
    pub key: [u8; 32],
    pub tls_fp: String,
}

impl Pipeline {
    pub fn ready(&self) -> bool {
        self.head.is_some() && self.stages.iter().all(|s| matches!(s.status, StageStatus::Ready { .. }))
    }
    pub fn failure(&self) -> Option<String> {
        self.first_failure.clone()
    }
    pub fn mark_progress(&mut self, epoch: u32, stage_index: u32, node: Option<&NodeId>, done_bytes: u64, total_bytes: u64) {
        if epoch != self.epoch {
            return;
        }
        if let Some(s) = self.stages.get_mut(stage_index as usize) {
            if node.is_none_or(|n| *n == s.node) && matches!(s.status, StageStatus::Loading | StageStatus::Fetching { .. }) {
                s.status = StageStatus::Fetching { done_bytes, total_bytes };
            }
        }
    }

    pub fn mark_ready(&mut self, epoch: u32, stage_index: u32, node: Option<&NodeId>, load_ms: u64) {
        self.set(epoch, stage_index, node, StageStatus::Ready { load_ms }, false);
    }

    pub fn mark_connecting(&mut self, epoch: u32, stage_index: u32, node: Option<&NodeId>, load_ms: u64) {
        let Some(s) = self.stages.get(stage_index as usize) else { return };
        // Never back from Ready (a late or repeated message).
        if !matches!(s.status, StageStatus::Ready { .. }) {
            self.set(epoch, stage_index, node, StageStatus::Connecting { load_ms }, false);
        }
    }

    /// Every stage has loaded (connecting or ready): only the links are missing.
    pub fn all_loaded(&self) -> bool {
        self.stages.iter().all(|s| matches!(s.status, StageStatus::Connecting { .. } | StageStatus::Ready { .. }))
    }

    /// `cause`: the device left or the stage could not load. Otherwise a running stage stopped.
    pub fn mark_failed(&mut self, epoch: u32, stage_index: u32, node: Option<&NodeId>, error: String, cause: bool) {
        self.set(epoch, stage_index, node, StageStatus::Failed(error), cause);
    }

    fn set(&mut self, epoch: u32, stage_index: u32, node: Option<&NodeId>, status: StageStatus, cause: bool) {
        if epoch != self.epoch {
            return;
        }
        let Some(s) = self.stages.get_mut(stage_index as usize) else { return };
        if node.is_some_and(|n| *n != s.node) {
            return;
        }
        if let StageStatus::Failed(e) = &status {
            if self.first_failure.is_none() || (cause && !self.failure_is_cause) {
                self.first_failure = Some(format!("stage {stage_index} ({}): {e}", s.node));
                self.failure_is_cause = cause;
                self.blamed = Some((s.node.clone(), e.clone()));
            }
        }
        // A failure is final for this epoch; a later cause still updates what we blame (above).
        if !matches!(s.status, StageStatus::Failed(_)) {
            s.status = status;
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct StageSpec {
    pub node: String,
    /// `[start, end)` layer range.
    pub layers: [u32; 2],
    /// The GPU to run it on (an engine device name from the node's benchmark); None: its CPU.
    #[serde(default)]
    pub device: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct PipelineRequest {
    /// Model file name, present in every participating node's models directory.
    pub model: String,
    pub ctx: Option<u32>,
    pub act_dtype: Option<ActDType>,
    /// Explicit layout. Omitted: the planner chooses from mustered devices.
    pub stages: Option<Vec<StageSpec>>,
    #[serde(default)]
    pub sampling: SamplingParams,
    /// Skip the memory check (for experiments: the device may swap and become unresponsive).
    #[serde(default)]
    pub ignore_limits: bool,
    /// Run it alongside the models already running (each device within its memory budget),
    /// instead of replacing them.
    #[serde(default)]
    pub add: bool,
    /// A copy of the running model started as this epoch (requests go to whichever copy will
    /// answer soonest). Implies `add`.
    #[serde(default)]
    pub group: Option<u32>,
    /// How many copies at most (counting the first) when the model fits one device; None: one
    /// on every device with room. 1: no copies.
    #[serde(default)]
    pub copies: Option<u32>,
    /// Devices the planner must leave out (a start again after one of them failed it).
    #[serde(default)]
    pub exclude: Vec<String>,
    /// Speculative decoding with a small model of the same family on the coordinator (when it
    /// has one): on unless false.
    #[serde(default)]
    pub draft: Option<bool>,
    /// How many times it was started again after a failure.
    #[serde(default)]
    pub attempt: u32,
    /// Compute threads per device (by node id), within each owner's processor share; devices
    /// left out choose for themselves. Molt's tries set it; what Molt learned fills it otherwise.
    #[serde(default)]
    pub threads: HashMap<String, u32>,
    /// Leave out what Molt learned for this model (its baseline and its tries).
    #[serde(default)]
    pub plain: bool,
}

/// Whether a model can go back to an earlier position (a KV cache can; a recurrent state cannot).
pub fn can_rewind(hp: &LlamaHparams) -> bool {
    !hp.has_recurrent_state()
}

/// A draft model for `target` (speculative decoding): a model file in `dir` with exactly its
/// words, at most 1/`at_most` of its size (quick enough to be worth it); the smallest.
pub fn find_draft(dir: &std::path::Path, target: &str, target_size: u64, tok: &Tokenizer, at_most: u64) -> Option<(std::path::PathBuf, String)> {
    let mut best: Option<(u64, std::path::PathBuf, String)> = None;
    for m in crate::share::scan(dir) {
        if m.name == target || m.size == 0 || m.size * at_most > target_size || best.as_ref().is_some_and(|b| b.0 <= m.size) {
            continue;
        }
        let Ok(path) = stage::resolve_model(dir, &m.name) else { continue };
        let Ok(g) = GgufFile::open(&path.display().to_string()) else { continue };
        // The draft goes back over its own wrong guesses too.
        if !LlamaHparams::from_gguf(&g).is_ok_and(|h| can_rewind(&h)) {
            continue;
        }
        if Tokenizer::from_gguf(&g).is_ok_and(|t| t.same_words(tok)) {
            best = Some((m.size, path, m.name));
        }
    }
    best.map(|(_, p, n)| (p, n))
}

/// Ports stages listen on: data_port + 0..PIPELINE_PORTS, each used by one stage of one running
/// model at a time, swarm-wide (simple, and right when several "devices" share one machine, as in
/// tests). Private rings use the ports above (`ring_port`).
pub const PIPELINE_PORTS: u16 = 32;

/// What other running models already take on `node` and are not yet in its measured free
/// memory (stages still downloading or loading), and on each GPU (all of it: GPU free memory is
/// measured once, at the muster).
fn pending_use(pipelines: &[Pipeline], node: &NodeId) -> (u64, HashMap<String, u64>) {
    let mut ram = 0;
    let mut gpu: HashMap<String, u64> = HashMap::new();
    for s in pipelines.iter().filter(|p| p.failure().is_none()).flat_map(|p| &p.stages).filter(|s| &s.node == node) {
        match &s.device {
            Some(d) => *gpu.entry(d.clone()).or_default() += s.need_bytes,
            None if matches!(s.status, StageStatus::Loading | StageStatus::Fetching { .. }) => ram += s.need_bytes,
            None => {}
        }
    }
    (ram, gpu)
}

/// Whether `node` can run a stage of one more model: devices without "multislot" (0.9.1 and
/// older) hold one stage at most.
pub(crate) fn has_room_for_another(sw: &crate::coordinator::Swarm, node: &NodeId) -> bool {
    let busy = sw.pipelines.iter().filter(|p| p.failure().is_none()).any(|p| p.stages.iter().any(|s| &s.node == node));
    !busy || *node == sw.coordinator || sw.nodes.get(node).and_then(|e| e.build.as_ref()).is_some_and(|b| b.features.iter().any(|f| f == "multislot"))
}

/// A data port no running model's stage uses (nor `taken_now`, this model's stages so far).
fn free_port(pipelines: &[Pipeline], data_port: u16, taken_now: &[u16]) -> Result<u16> {
    // A failed model's stages were stopped: their ports are free again.
    let used: Vec<u16> = pipelines.iter().filter(|p| p.failure().is_none()).flat_map(|p| &p.stages).filter_map(|s| s.addr.rsplit(':').next()?.parse().ok()).chain(taken_now.iter().copied()).collect();
    (data_port..data_port + PIPELINE_PORTS).find(|p| !used.contains(p)).ok_or_else(|| anyhow!("too many models are running: stop one first"))
}

/// Fixed working memory per stage, besides weights, KV caches and attention scratch.
const STAGE_OVERHEAD: u64 = 256 << 20;

/// Memory plan for one stage.
#[derive(Clone, Copy, Debug)]
pub struct StageMemory {
    pub weights: u64,
    /// KV cache for one request at full context.
    pub kv_per_request: u64,
    /// Scratch for one prefill chunk plus fixed overhead.
    pub working: u64,
}

impl StageMemory {
    pub fn need(&self, requests: u32) -> u64 {
        self.weights + self.working + self.kv_per_request * requests as u64
    }
}

/// What a stage holding `layers` needs. Uses the engine's own tensor selection, so the estimate
/// covers exactly what the loader will load.
pub fn stage_memory(sizes: &HashMap<String, u64>, hp: &LlamaHparams, layers: std::ops::Range<u32>, embed: bool, n_ctx: u32) -> Result<StageMemory> {
    let names = clamor_engine_ggml::stage_tensors_with(|n| sizes.contains_key(n), hp, layers.clone(), embed).map_err(|e| anyhow!("{e}"))?;
    let weights = names.iter().map(|n| sizes[n]).sum();
    let n_layers = (layers.end - layers.start) as u64;
    // K and V per attention layer per position, at the cache's 16 bits (stage.rs: KvType::F16),
    // plus the fixed-size state of any recurrent (delta net) layers.
    let kv_per_request = hp.kv_bytes_per_pos(layers.clone(), clamor_engine_ggml::KvType::F16.bytes()) * n_ctx as u64 + hp.recurrent_bytes(layers.clone());
    // Attention scores and softmax for one prefill chunk against the full context (embedding
    // models take a whole text at once).
    let chunk = if hp.embed.is_some() { n_ctx } else { clamor_engine_ggml::DEFAULT_PREFILL_CHUNK.min(n_ctx) } as u64;
    let scratch = if n_layers > 0 { 2 * chunk * n_ctx as u64 * hp.n_head as u64 * 4 } else { 0 };
    Ok(StageMemory { weights, kv_per_request, working: STAGE_OVERHEAD + scratch })
}

/// Most conversations a pipeline reserves memory for at once.
pub const MAX_PARALLEL: u32 = 4;

/// Memory a stage leaves unused in its budget: free memory moves a little between planning and
/// loading, and a plan that needs every last byte is refused by the device's own check.
pub fn headroom(budget: u64) -> u64 {
    (budget / 10).max(256 << 20)
}

/// Most requests every stage can hold at once within its node's budget, less headroom (at most
/// MAX_PARALLEL), or the index of the stage that cannot fit even one and why.
pub fn fit_requests(stages: &[(NodeId, StageMemory, u64)]) -> std::result::Result<u32, (usize, String)> {
    let mut best = MAX_PARALLEL;
    for (i, (node, m, budget)) in stages.iter().enumerate() {
        let room = budget.saturating_sub(headroom(*budget));
        let fixed = m.weights + m.working;
        let fits = if m.kv_per_request == 0 { u32::MAX as u64 } else { room.saturating_sub(fixed) / m.kv_per_request };
        if fixed > room || fits == 0 {
            return Err((i, format!(
                "stage {i} on {node} needs {:.1} GB ({:.1} GB of weights, {:.2} GB of context per request) but may use {:.1} GB: give it fewer layers, use a smaller context (ctx), or raise its RAM share",
                m.need(1) as f64 / 1e9,
                m.weights as f64 / 1e9,
                m.kv_per_request as f64 / 1e9,
                room as f64 / 1e9
            )));
        }
        best = best.min(fits.min(MAX_PARALLEL as u64) as u32);
    }
    Ok(best)
}

/// Planner input for a real GGUF: size from the actual tensor bytes, KV width from the heads.
fn model_spec(name: &str, file_size: u64, hp: &LlamaHparams) -> plan::ModelSpec {
    // The file size (from the holder's inventory): the coordinator may only have a
    // metadata-only slice, which has no tensors to add up.
    let bytes = file_size;
    plan::ModelSpec {
        name: name.to_string(),
        params_b: bytes as f64 / 1e9,
        bits_per_weight: 8.0,
        n_layers: hp.n_layer,
        // What travels between stages (Gemma 4 E2B/E4B add every layer's per-layer embedding).
        hidden_dim: hp.hidden_width(),
        // KV width per attention layer (heads may be wider than n_embd / n_head), counting only
        // the layers that have a KV cache. The factor 2 is margin (the planner assumes f16; the
        // engine's cache was once f32).
        kv_ratio: 2.0 * hp.kv_bytes_per_pos(0..hp.n_layer, 2) as f64 / (4.0 * hp.n_layer.max(1) as f64 * hp.hidden_width() as f64),
        active: active_share(hp),
        tail_layers: hp.n_layer - hp.tail_block_start(),
        head_layers: 0,
    }
}

/// Share of the weights one token reads: for a mixture of experts, all but the experts it does
/// not run (counted from the model's sizes: attention, router, experts, embedding and lm_head).
pub fn active_share(hp: &LlamaHparams) -> f64 {
    let Some(m) = hp.moe else { return 1.0 };
    let (e, layers) = (hp.n_embd as f64, hp.n_layer as f64);
    let attention = e * (hp.head_dim * hp.n_head) as f64 * 2.0 + e * hp.kv_dim() as f64 * 2.0;
    let experts = 3.0 * e * m.ff as f64 * m.experts as f64;
    let embeddings = 2.0 * hp.n_vocab as f64 * e;
    // The shared expert (Qwen3.5 MoE), or Gemma 4's dense block beside the experts, runs for
    // every token.
    let shared = 3.0 * e * if hp.arch == "gemma4" { hp.n_ff } else { m.shared_ff } as f64;
    let total = layers * (attention + experts + shared + e * m.experts as f64) + embeddings;
    let skipped = layers * 3.0 * e * m.ff as f64 * (m.experts - m.used) as f64;
    ((total - skipped) / total).clamp(0.01, 1.0)
}

/// The nodes holding `name`. If the coordinator has it, its copy defines the model; otherwise the
/// first holder's does. Nodes with a different file under the same name are not holders.
fn holders(shared: &Shared, name: &str) -> Result<(ModelInfo, Vec<NodeId>)> {
    holders_in(&shared.lock().unwrap(), name)
}

/// `holders`, with the swarm already locked.
fn holders_in(sw: &crate::coordinator::Swarm, name: &str) -> Result<(ModelInfo, Vec<NodeId>)> {
    let reachable = |id: &NodeId, e: &crate::coordinator::NodeEntry| *id == sw.coordinator || e.tx.is_some();
    let has = |e: &crate::coordinator::NodeEntry| e.models.iter().find(|m| m.name == name).cloned();
    let chosen = sw.nodes.get(&sw.coordinator).and_then(has).or_else(|| sw.nodes.iter().filter(|(id, e)| reachable(id, e)).find_map(|(_, e)| has(e)));
    let Some(info) = chosen else {
        bail!("no device in the swarm has {name}: put it in one device's --models folder");
    };
    let holders = sw.nodes.iter().filter(|(id, e)| reachable(id, e) && e.models.iter().any(|m| m.name == name && m.id == info.id)).map(|(id, _)| id.clone()).collect();
    Ok((info, holders))
}

/// `http://host:port` at which `fetcher` can reach `holder`'s model sharing.
pub(crate) fn share_url(sw: &crate::coordinator::Swarm, holder: &NodeId, fetcher: &NodeId) -> Option<String> {
    let (ip, port) = if *holder == sw.coordinator {
        // How the fetcher reaches the coordinator (it is on the fetcher's control connection).
        let ip = if *fetcher == sw.coordinator { std::net::IpAddr::from([127, 0, 0, 1]) } else { sw.nodes.get(fetcher)?.coord_ip? };
        (ip, sw.share_port?)
    } else {
        let e = sw.nodes.get(holder)?;
        (e.peer_ip?, e.share_port?)
    };
    Some(format!("http://{ip}:{port}"))
}

/// Validate a layout and make the coordinator stage 0 (embedding-only if the layout leaves it out).
pub fn normalize(layout: Vec<(NodeId, u32, u32)>, coordinator: &NodeId, n_layer: u32) -> Result<Vec<(NodeId, u32, u32)>> {
    let mut l = layout;
    if l.is_empty() {
        bail!("empty layout");
    }
    if l[0].0 != *coordinator {
        l.insert(0, (coordinator.clone(), 0, 0));
    }
    let mut next = 0;
    for (i, (node, a, b)) in l.iter().enumerate() {
        if i > 0 && node == coordinator {
            bail!("the coordinator must be stage 0 (it hosts the request table)");
        }
        if l[..i].iter().any(|(n, _, _)| n == node) {
            bail!("{node} appears twice; each device runs one stage");
        }
        if *a != next {
            bail!("stage {i} ({node}) starts at layer {a}, expected {next}: ranges must be contiguous");
        }
        if b < a || (b == a && i > 0) {
            bail!("stage {i} ({node}) has an empty range {a}..{b}");
        }
        next = *b;
    }
    if next != n_layer {
        bail!("layout covers layers 0..{next}, but the model has {n_layer}");
    }
    Ok(l)
}

/// Build and launch a pipeline. Replaces (and releases) any existing one.
pub async fn start(shared: &Shared, req: PipelineRequest) -> Result<()> {
    stage::validate_model_name(&req.model)?;
    // A copy of a running model joins it; either way the others keep running.
    let add = req.add || req.group.is_some();
    let original = req.clone();
    let (engine, data_port, coordinator) = {
        let sw = shared.lock().unwrap();
        (sw.engine.clone(), sw.data_port, sw.coordinator.clone())
    };
    // Which file is "the model", and who has it.
    let (info, holders) = holders(shared, &req.model)?;
    // Shape, tokenizer and chat template: from the coordinator's own copy, or a metadata-only
    // slice (a few MB) from a node that has the model.
    let meta_path = if holders.contains(&coordinator) {
        stage::resolve_model(&engine.models_dir, &req.model)?
    } else {
        let src = {
            let sw = shared.lock().unwrap();
            share_url(&sw, &holders[0], &coordinator).ok_or_else(|| anyhow!("cannot reach {} for {}", holders[0], req.model))?
        };
        let dest = crate::share::cached_slice_path(&engine.cache_dir, &info.id, &req.model, 0..0, false);
        let (name, id, key, d) = (req.model.clone(), info.id.clone(), engine.share_key.clone(), dest.clone());
        tokio::task::spawn_blocking(move || crate::share::fetch_slice(&src, &name, &id, 0..0, false, key.as_ref(), &d, &std::sync::atomic::AtomicBool::new(false), |_, _| {}))
            .await?
            .with_context(|| format!("fetching {}'s metadata from {}", req.model, holders[0]))?;
        crate::cache::used(&engine.cache_dir, &dest, engine.swarm_id.as_deref());
        crate::cache::enforce_cap(&engine.cache_dir, engine.cache_max, &dest);
        dest
    };
    // The header is a C handle (not Send), so it lives only in this block, never across an await.
    let (hp, tokenizer, tokenizer_note) = {
        let g = GgufFile::open(&meta_path.display().to_string()).map_err(|e| anyhow!("{e}"))?;
        let hp = LlamaHparams::from_gguf(&g).map_err(|e| anyhow!("{e}"))?;
        match Tokenizer::from_gguf(&g) {
            Ok(t) => (hp, Some(Arc::new(t)), None),
            Err(e) => (hp, None, Some(e.to_string())),
        }
    };
    // Thinking models (a "</think>" token) get a longer default context: their thinking alone
    // often runs past 1,000 tokens before the answer starts.
    let thinks = tokenizer.as_ref().is_some_and(|t| t.token_id("</think>").is_some());
    let n_ctx = req.ctx.unwrap_or(if thinks { 4096 } else { 2048 }).clamp(16, hp.n_ctx_train.max(16));

    // Tensor sizes, to size every stage exactly (skipped when limits are ignored).
    let sizes: Option<HashMap<String, u64>> = if req.ignore_limits {
        None
    } else {
        let table = if holders.contains(&coordinator) {
            let p = meta_path.clone();
            tokio::task::spawn_blocking(move || crate::share::tensor_table(&p)).await??
        } else {
            let src = {
                let sw = shared.lock().unwrap();
                share_url(&sw, &holders[0], &coordinator).ok_or_else(|| anyhow!("cannot reach {}", holders[0]))?
            };
            let (name, key) = (req.model.clone(), engine.share_key.clone());
            tokio::task::spawn_blocking(move || crate::share::fetch_tensor_table(&src, &name, key.as_ref())).await??
        };
        Some(table.into_iter().collect())
    };
    // Qwen4's n-gram table stays on disk (the first stage reads a few rows per word from the
    // model file), so it takes no device's memory, and the coordinator must have the file.
    let off_disk = if hp.per_layer.ngram.is_some() {
        if !holders.contains(&coordinator) {
            bail!("{} reads its word table from the model file on the coordinator: download the model to the coordinator first", req.model);
        }
        sizes.as_ref().and_then(|s| s.get("per_layer_token_embd.weight").copied()).unwrap_or(0)
    } else {
        0
    };

    // Pictures: the model's image encoder on the coordinator (which runs the start of the model)
    // takes its memory too, when there is room; without room the model runs, not seeing.
    let encoder_file = if hp.embed.is_none() { crate::pictures::encoder_for(&shared.lock().unwrap().engine.models_dir, &req.model, &hp) } else { None };
    let encoder_bytes = encoder_file.as_ref().and_then(|f| std::fs::metadata(f).ok()).map(|m| m.len() + crate::pictures::WORKING_BYTES).unwrap_or(0);
    let mut with_encoder = encoder_file.is_some();

    // The planner's view of the devices (when it chooses the layout). If a stage it planned turns
    // out not to fit when sized exactly, that device is planned with less and the planner tries
    // again, rather than failing the start.
    let mut planner_nodes: Option<Vec<plan::PlanNode>> = None;
    let mut replans = 0;
    // The GPU each planned stage runs on (by node); a node absent here runs on its CPU.
    let mut devices: HashMap<NodeId, String>;
    // What Molt learned for this model: used when the planner picks the same devices.
    let learned = if req.stages.is_none() && !req.plain { shared.lock().unwrap().molt.learned(&req.model) } else { None };
    let mut use_learned = learned.as_ref().is_some_and(|l| !l.stages.is_empty());
    let mut tuned = false;
    let (layout, max_requests, needs) = loop {
        let layout: Vec<(NodeId, u32, u32)> = match &req.stages {
            Some(specs) => {
                devices = specs.iter().filter_map(|s| s.device.clone().map(|d| (NodeId(s.node.clone()), d))).collect();
                specs.iter().map(|s| (NodeId(s.node.clone()), s.layers[0], s.layers[1])).collect()
            }
            None => {
                if planner_nodes.is_none() {
                    let sw = shared.lock().unwrap();
                    let reports: Vec<NodeReport> = sw
                        .nodes
                        .values()
                        .filter(|e| matches!(e.state, NodeState::Ready | NodeState::Busy) && e.paused.is_none())
                        .filter(|e| !req.exclude.iter().any(|x| *x == e.report.info.id.0))
                        .map(|e| e.planning_report())
                        .collect();
                    let mut nodes = plan::plan_nodes(&reports, Some(&sw.coordinator));
                    if add {
                        // Alongside the running models: devices that can hold no more stages
                        // are left out, and memory already promised to other models is taken off.
                        nodes.retain(|n| has_room_for_another(&sw, &n.id));
                        for n in nodes.iter_mut() {
                            let (ram, gpu) = pending_use(&sw.pipelines, &n.id);
                            let taken = match &n.accel_device {
                                Some(d) => gpu.get(d).copied().unwrap_or(0),
                                None => ram,
                            };
                            n.mem_budget_bytes = (n.mem_budget_bytes - taken as f64).max(0.0);
                        }
                    }
                    planner_nodes = Some(nodes);
                }
                let mut spec = model_spec(&req.model, info.size.saturating_sub(off_disk), &hp);
                // Qwen3-VL: pictures' deepstack rows join the first layers, on the coordinator.
                if with_encoder {
                    spec.head_layers = hp.scales.deepstack;
                }
                let p = plan::plan_model_with(&spec, n_ctx, planner_nodes.as_ref().unwrap(), plan::Topology::Ring);
                if !p.feasible {
                    bail!("the planner found no layout that fits: {}", p.notes.join("; "));
                }
                devices = p.stages.iter().filter_map(|s| s.device.clone().map(|d| (s.node.clone(), d))).collect();
                let planned: Vec<(NodeId, u32, u32)> = p.stages.iter().map(|s| (s.node.clone(), s.layer_start, s.layer_end)).collect();
                let planned = normalize(planned, &coordinator, hp.n_layer)?;
                // Molt measured another split of the same devices faster: use it.
                match learned.as_ref().filter(|_| use_learned).and_then(|l| l.layout_for(&planned, &devices, hp.n_layer)) {
                    Some(l) => {
                        tuned = true;
                        l
                    }
                    None => {
                        tuned = false;
                        planned
                    }
                }
            }
        };
        let layout = normalize(layout, &coordinator, hp.n_layer)?;
        if with_encoder && layout[0].2 < hp.scales.deepstack {
            println!("{}: the coordinator runs fewer than the first {} layers: it will not see pictures", req.model, hp.scales.deepstack);
            with_encoder = false;
        }
        let Some(sizes) = &sizes else {
            let n = layout.len();
            break (layout, 8, vec![None; n]);
        };
        // Memory: size every stage, then allow as many simultaneous requests as all of them fit.
        let plans: Vec<(NodeId, StageMemory, u64)> = {
            let sw = shared.lock().unwrap();
            let mut v = Vec::new();
            for (i, (node, a, b)) in layout.iter().enumerate() {
                let mut m = stage_memory(sizes, &hp, *a..*b, i == 0, n_ctx)?;
                if i == 0 && with_encoder {
                    m.working += encoder_bytes;
                }
                let e = sw.nodes.get(node).ok_or_else(|| anyhow!("unknown node {node}"))?;
                // Replacing: the running models' stages here give their memory back. Adding:
                // what other models still load here is not free.
                let here: u64 = sw.pipelines.iter().flat_map(|p| &p.stages).filter(|s| &s.node == node && s.device.is_none()).map(|s| s.need_bytes).sum();
                let (pending, pending_gpu) = pending_use(&sw.pipelines, node);
                let available = if add { e.report.info.ram_available_bytes.saturating_sub(pending) } else { e.report.info.ram_available_bytes + here };
                // A stage on a dedicated GPU lives in the GPU's own memory.
                let gpu = devices.get(node).and_then(|_| e.report.bench.as_ref()?.accel.clone()).filter(|a| !a.unified);
                let budget = match gpu {
                    Some(a) => {
                        let taken = if add { devices.get(node).and_then(|d| pending_gpu.get(d)).copied().unwrap_or(0) } else { 0 };
                        plan::ram_budget(e.report.policy.max_ram_fraction, a.mem_free_bytes.saturating_sub(taken), a.mem_total_bytes)
                    }
                    None => crate::neighbour::ram_budget(&e.report.policy, available, e.report.info.ram_total_bytes),
                };
                v.push((node.clone(), m, budget));
            }
            v
        };
        match fit_requests(&plans) {
            Ok(r) => break (layout, r, plans.iter().map(|(_, m, _)| Some(m.need(r))).collect()),
            // What Molt learned no longer fits (less memory free now): the planner's layout.
            Err((_, why)) if tuned => {
                println!("{}: the layout Molt learned does not fit now ({why}): using the planner's", req.model);
                use_learned = false;
                tuned = false;
            }
            Err((0, why)) if with_encoder => {
                println!("{}: no room for its image encoder on the coordinator ({why}): it will not see pictures", req.model);
                with_encoder = false;
            }
            Err((i, why)) => {
                let Some(nodes) = planner_nodes.as_mut().filter(|_| replans < 4) else { bail!(why) };
                let (node, m, budget) = &plans[i];
                let over = (m.need(1) + headroom(*budget)).saturating_sub(*budget) as f64;
                let device = devices.get(node).cloned();
                let Some(n) = nodes.iter_mut().find(|n| &n.id == node && n.accel_device == device) else { bail!(why) };
                println!("replanning: {why}");
                n.mem_budget_bytes = (n.mem_budget_bytes - over - n.mem_budget_bytes * 0.05).max(0.0);
                replans += 1;
            }
        }
    };
    let n = layout.len() as u32;

    // Speculative decoding: a small model of the same family in the coordinator's folder. Split
    // across devices, each trip round the ring is dear (the network), so a draft up to a third of
    // the model's size can pay; on one device only a much smaller one can (measured: a quarter
    // made replies slower).
    let on_devices = {
        let mut d: Vec<&NodeId> = layout.iter().filter(|(_, a, b)| b > a).map(|(n, _, _)| n).collect();
        d.dedup();
        d.len()
    };
    // Not for models with a recurrent state (Qwen3.5): checking guesses means going back over the
    // ones that were wrong, which their state cannot do (yet).
    let draft: Option<(std::path::PathBuf, String)> = match (&tokenizer, req.draft, req.group) {
        (Some(tok), None | Some(true), None) if can_rewind(&hp) => {
            let (dir, tok, name, size) = (engine.models_dir.clone(), tok.clone(), req.model.clone(), info.size);
            let at_most = if on_devices > 1 { 3 } else { 10 };
            tokio::task::spawn_blocking(move || find_draft(&dir, &name, size, &tok, at_most)).await.unwrap_or(None)
        }
        _ => None,
    };

    // Resolve how stages reach each other, and claim the epoch, under one lock.
    let (epoch, assigns, senders) = {
        let mut sw = shared.lock().unwrap();
        let mut hosts = Vec::new();
        let mut fps = Vec::new();
        let mut senders = Vec::new();
        for (i, (node, _, _)) in layout.iter().enumerate() {
            if i == 0 {
                // Stage 0 is reached by the last stage, at the address it reaches the coordinator on.
                let host = match layout.last() {
                    Some((last, _, _)) if n > 1 => sw.nodes.get(last).and_then(|e| e.coord_ip).ok_or_else(|| anyhow!("{last} is not connected"))?,
                    _ => std::net::IpAddr::from([127, 0, 0, 1]),
                };
                hosts.push(host);
                fps.push(sw.tls.fingerprint_hex());
                senders.push(None);
                continue;
            }
            let e = sw.nodes.get(node).ok_or_else(|| anyhow!("unknown node {node}"))?;
            let tx = e.tx.clone().ok_or_else(|| anyhow!("{node} is not connected"))?;
            if matches!(e.state, NodeState::Draining | NodeState::Away) || matches!(e.report.policy.participation, Participation::Paused | Participation::Draining) {
                bail!("{node} is not available (state {:?}, policy {:?})", e.state, e.report.policy.participation);
            }
            if let Some(why) = &e.paused {
                bail!("{node} is not taking work right now: {why}");
            }
            hosts.push(e.peer_ip.ok_or_else(|| anyhow!("{node} has no address"))?);
            fps.push(e.tls_fp.clone().ok_or_else(|| anyhow!("{node} runs a Clamor without encryption: update it"))?);
            senders.push(Some(tx));
        }
        // Each stage listens on a port free on its own device (other models may run there too).
        let others: &[Pipeline] = if add { &sw.pipelines } else { &[] };
        let mut ports: Vec<u16> = Vec::new();
        for (node, _, _) in layout.iter() {
            if add && !has_room_for_another(&sw, node) {
                bail!("{node} runs a Clamor that holds one model at a time and is busy: update it, or stop the other model");
            }
            ports.push(free_port(others, data_port, &ports)?);
        }
        let addr = |i: usize| format!("{}:{}", hosts[i], ports[i]);
        let fp_of = |i: usize| fps[i].clone();
        let epoch = sw.next_epoch;
        sw.next_epoch += 1;
        let session = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1);
        let act_dtype = req.act_dtype.unwrap_or(ActDType::F16);
        // Thread counts: asked for, else what Molt learned (only with its layout's devices).
        let mut threads: HashMap<String, u32> = req.threads.clone();
        if threads.is_empty() && !req.plain && req.stages.is_none() {
            if let Some(l) = learned.as_ref() {
                threads = l.threads.iter().filter(|(n, _)| layout.iter().any(|(x, a, b)| &x.0 == *n && b > a)).map(|(n, t)| (n.clone(), *t)).collect();
                tuned |= !threads.is_empty();
            }
        }
        let assigns: Vec<Assignment> = layout
            .iter()
            .enumerate()
            .map(|(i, (node, a, b))| Assignment {
                model: req.model.clone(),
                epoch,
                session,
                stage_index: i as u32,
                stage_count: n,
                layer_start: *a,
                layer_end: *b,
                listen_port: ports[i],
                downstream: addr((i + 1) % n as usize),
                act_dtype,
                n_ctx,
                embed: i == 0,
                sampling: req.sampling,
                // A node without the model fetches its slice, preferably from the coordinator.
                source: if holders.contains(node) {
                    None
                } else {
                    let from = if holders.contains(&coordinator) { &coordinator } else { &holders[0] };
                    share_url(&sw, from, node)
                },
                model_id: Some(info.id.clone()),
                max_requests: Some(max_requests),
                need_bytes: needs[i],
                upstream_tls: Some(fp_of((i + n as usize - 1) % n as usize)),
                downstream_tls: Some(fp_of((i + 1) % n as usize)),
                device: devices.get(node).cloned(),
                policy: sw.nodes.get(node).map(|e| e.report.policy).unwrap_or_else(|| Policy::default_for(DeviceClass::Desktop)),
                // The coordinator's head guesses with the draft model (every stage understands it).
                draft: if i == 0 && layout.iter().all(|(n, _, _)| *n == sw.coordinator || sw.nodes.get(n).and_then(|e| e.build.as_ref()).is_some_and(|b| b.features.iter().any(|f| f == "specdec"))) { draft.as_ref().map(|d| d.0.clone()) } else { None },
                threads: threads.get(&node.0).copied(),
            })
            .collect();
        if let Some((i, (node, _, _))) = layout.iter().enumerate().find(|(i, (node, _, _))| !holders.contains(node) && assigns[*i].source.is_none()) {
            bail!("stage {i} ({node}) has no copy of {} and no holder it can reach", req.model);
        }
        if !add {
            for old in std::mem::take(&mut sw.pipelines) {
                release(&mut sw, old);
            }
        }
        // Relative speed: the slowest stage's bandwidth over what it reads per token.
        let speed_hint = layout
            .iter()
            .enumerate()
            .filter(|(_, (_, a, b))| b > a)
            .filter_map(|(i, (node, _, _))| {
                let bench = sw.nodes.get(node)?.report.bench.as_ref()?;
                let bw = if devices.contains_key(node) { bench.accel_mem_bw_gbps.unwrap_or(bench.mem_bw_gbps) } else { bench.mem_bw_gbps };
                let bytes = needs[i].unwrap_or(0).max(1) as f64;
                Some(bw * 1e9 / bytes)
            })
            .fold(f64::INFINITY, f64::min);
        let speed_hint = if speed_hint.is_finite() { speed_hint } else { 0.0 };
        let group = req.group.unwrap_or(epoch);
        let has = |feature: &str| layout.iter().all(|(n, _, _)| *n == sw.coordinator || sw.nodes.get(n).is_some_and(|e| e.build.as_ref().is_some_and(|b| b.features.iter().any(|f| f == feature))));
        let request_settings = has("params");
        // Pictures: the coordinator runs the start of the model, so the encoder must be there.
        // Qwen3-VL's pictures also need every stage to place their words by row and column.
        let grids = !hp.scales.mrope.iter().any(|x| *x > 0) || has("grids");
        let encoder = encoder_file.filter(|_| with_encoder && request_settings && has("pictures") && grids);
        sw.pipelines.push(Pipeline {
            model: req.model.clone(),
            epoch,
            n_ctx,
            n_layer: hp.n_layer,
            tail_block: hp.tail_block_start(),
            table_on_disk: hp.per_layer.ngram.is_some(),
            embedding: hp.embed.is_some(),
            act_dtype,
            first_failure: None,
            failure_is_cause: false,
            tokenizer,
            tokenizer_note,
            local_stats: None,
            stages: layout.iter().enumerate().map(|(i, (node, a, b))| PipeStage { node: node.clone(), layer_start: *a, layer_end: *b, addr: addr(i), status: StageStatus::Loading, need_bytes: needs[i].unwrap_or(0), device: devices.get(node).cloned(), ms: None, sent_max: None }).collect(),
            head: None,
            local: None,
            local_exec: None,
            rings: Vec::new(),
            model_id: Some(info.id.clone()),
            spec: Some(model_spec(&req.model, info.size.saturating_sub(off_disk), &hp)),
            request_settings,
            encoder,
            group,
            speed_hint,
            stages_stopped: false,
            local_path: None,
            request: Some(original),
            blamed: None,
            note: None,
            retried: false,
            draft_model: None,
            drafting: false,
            tuned,
            threads: threads.clone(),
        });
        if assigns[0].draft.is_some() {
            if let Some(p) = sw.pipelines.last_mut() {
                p.draft_model = draft.as_ref().map(|d| d.1.clone());
            }
        }
        // A new model that fits one device: copies on the others with room follow (copies.rs).
        if req.group.is_none() && req.copies != Some(1) && sw.pipelines.last().is_some_and(|p| p.on_one_device()) {
            sw.copy_groups.insert(epoch, crate::copies::CopyGroup { model: req.model.clone(), n_ctx, n_layer: hp.n_layer, act_dtype, sampling: req.sampling, max: req.copies });
        }
        (epoch, assigns, senders)
    };

    for (a, tx) in assigns.iter().zip(&senders) {
        if let Some(tx) = tx {
            let _ = tx.send(Message::ShardAssign {
                model: a.model.clone(),
                epoch: a.epoch,
                session: a.session,
                stage_index: a.stage_index,
                stage_count: a.stage_count,
                layer_start: a.layer_start,
                layer_end: a.layer_end,
                listen_port: a.listen_port,
                downstream: a.downstream.clone(),
                act_dtype: a.act_dtype,
                n_ctx: a.n_ctx,
                embed: a.embed,
                sampling: a.sampling,
                source: a.source.clone(),
                model_id: a.model_id.clone(),
                max_requests: a.max_requests,
                need_bytes: a.need_bytes,
                device: a.device.clone(),
                keep_others: true,
                upstream_tls: a.upstream_tls.clone(),
                downstream_tls: a.downstream_tls.clone(),
                threads: a.threads,
            });
        }
    }

    // Once every stage has loaded, the ring has RING_CONNECT_GRACE to link up; otherwise a device
    // cannot reach the next one (a firewall, usually), and saying so beats waiting forever.
    tokio::spawn(watch_links(shared.clone(), epoch));

    // Stage 0 runs here.
    let local = assigns[0].clone();
    let shared2 = shared.clone();
    tokio::spawn(async move {
        let progress = {
            let shared = shared2.clone();
            move |done, total| {
                if let Some(p) = shared.lock().unwrap().pipeline_at(epoch) {
                    p.mark_progress(epoch, 0, None, done, total);
                }
            }
        };
        match stage::start(&engine, &local, progress).await {
            Ok(s) => {
                {
                    let mut sw = shared2.lock().unwrap();
                    match sw.pipeline_at(epoch) {
                        Some(p) => {
                            p.head = s.head;
                            p.local = Some(s.abort.clone());
                            p.local_exec = Some(s.exec.clone());
                            p.local_stats = Some(s.stats.clone());
                            p.local_path = Some(s.path.clone());
                            p.drafting = s.drafting;
                            if !s.drafting {
                                p.draft_model = None;
                            }
                            p.mark_connecting(epoch, 0, None, s.load_ms);
                        }
                        _ => {
                            s.abort.abort(); // superseded while loading
                            return;
                        }
                    }
                }
                // Ready once its links are up (the others may still be downloading).
                let (stats, shared3, load_ms) = (s.stats.clone(), shared2.clone(), s.load_ms);
                let linked = tokio::spawn(async move {
                    stats.wait_linked().await;
                    if let Some(p) = shared3.lock().unwrap().pipeline_at(epoch) {
                        p.mark_ready(epoch, 0, None, load_ms);
                    }
                });
                let finished = s.task.await;
                linked.abort();
                let why = match finished {
                    Ok(Ok(())) => "stopped".to_string(),
                    Ok(Err(e)) => format!("{e:#}"),
                    Err(e) if e.is_cancelled() => return, // released
                    Err(e) => e.to_string(),
                };
                if let Some(p) = shared2.lock().unwrap().pipeline_at(epoch) {
                    p.mark_failed(epoch, 0, None, why, false);
                }
            }
            Err(e) => {
                if let Some(p) = shared2.lock().unwrap().pipeline_at(epoch) {
                    p.mark_failed(epoch, 0, None, format!("{e:#}"), true);
                }
            }
        }
    });
    Ok(())
}

/// How long a pipeline whose stages have all loaded may take to link up.
pub const RING_CONNECT_GRACE: Duration = Duration::from_secs(120);

fn ring_connect_grace() -> Duration {
    std::env::var("CLAMOR_TEST_RING_GRACE_SECS").ok().and_then(|v| v.parse().ok()).map(Duration::from_secs).unwrap_or(RING_CONNECT_GRACE)
}

/// Fail the pipeline when every stage has loaded but the ring has not linked within the grace:
/// the first stage still connecting is blamed, with the next device's name and address.
async fn watch_links(shared: Shared, epoch: u32) {
    let grace = ring_connect_grace();
    let mut loaded_since: Option<std::time::Instant> = None;
    loop {
        tokio::time::sleep(Duration::from_millis(500)).await;
        let mut sw = shared.lock().unwrap();
        let Some(p) = sw.pipeline_at(epoch) else { return };
        if p.failure().is_some() || p.ready() {
            return;
        }
        if !p.all_loaded() {
            loaded_since = None; // still downloading or loading: no clock yet
            continue;
        }
        let since = *loaded_since.get_or_insert_with(std::time::Instant::now);
        if since.elapsed() < grace {
            continue;
        }
        let n = p.stages.len();
        let Some(i) = p.stages.iter().position(|s| matches!(s.status, StageStatus::Connecting { .. })) else { return };
        let next = &p.stages[(i + 1) % n];
        let why = if i == 0 { p.local_stats.as_ref().and_then(|st| st.link_error.lock().unwrap().clone()) } else { None };
        let secs = grace.as_secs();
        let msg = format!(
            "could not connect to {} ({}) within {secs} s of every device being ready{}. Check that a firewall on {} lets Clamor in (TCP ports 7430 and up), then start the model again",
            next.node,
            next.addr,
            why.map(|w| format!(": {w}")).unwrap_or_default(),
            next.node
        );
        p.mark_failed(epoch, i as u32, None, msg, true);
        return;
    }
}

/// Stop a pipeline: tell members to drop their stages and stop the local head.
pub fn release(sw: &mut crate::coordinator::Swarm, mut p: Pipeline) {
    stop_stages(sw, &mut p);
}

/// Stop every stage of `p` (here and on the members, which also ends their downloads), keeping
/// the record (a failed model still shows what went wrong).
fn stop_stages(sw: &mut crate::coordinator::Swarm, p: &mut Pipeline) {
    // Its image encoder's memory, unless another running model uses the same one.
    if let Some(enc) = &p.encoder {
        if !sw.pipelines.iter().any(|o| o.epoch != p.epoch && o.encoder.as_ref() == Some(enc)) {
            crate::pictures::unload();
        }
    }
    // Private rings live on this pipeline's stages: they end with it.
    for r in std::mem::take(&mut p.rings) {
        end_ring(sw, r, Some("the swarm's model changed: open your private chat again"));
    }
    if let Some(a) = &p.local {
        a.abort();
    }
    for s in p.stages.iter().skip(1) {
        if let Some(tx) = sw.nodes.get(&s.node).and_then(|e| e.tx.as_ref()) {
            let _ = tx.send(Message::ShardRelease { model: p.model.clone(), epoch: p.epoch });
        }
    }
    p.stages_stopped = true;
}

/// Failed models stop their other stages: a device still downloading its part for a model that
/// cannot run any more stops (it went on before, filling the disk for nothing).
pub fn stop_failed(sw: &mut crate::coordinator::Swarm) {
    let mut i = 0;
    while i < sw.pipelines.len() {
        if sw.pipelines[i].failure().is_some() && !sw.pipelines[i].stages_stopped {
            let mut p = sw.pipelines.remove(i);
            println!("{} failed: stopping its other stages", p.model);
            stop_stages(sw, &mut p);
            sw.pipelines.insert(i, p);
        }
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(s: &str) -> NodeId {
        NodeId(s.into())
    }

    fn hp() -> LlamaHparams {
        LlamaHparams { n_layer: 4, n_embd: 64, n_head: 4, n_head_kv: 2, n_ff: 128, n_vocab: 128, n_ctx_train: 64, n_rot: 16, rms_eps: 1e-5, rope_freq_base: 1e4, arch: "llama".into(), rope_neox: false, head_dim: 16, ssm: None, moe: None, scales: clamor_engine_ggml::Scales::default(), per_layer: Default::default(), embed: None }
    }

    fn sizes() -> HashMap<String, u64> {
        let mut s = HashMap::new();
        s.insert("token_embd.weight".into(), 1000);
        s.insert("output_norm.weight".into(), 10);
        s.insert("output.weight".into(), 900);
        for l in 0..4 {
            for t in ["attn_norm", "attn_q", "attn_k", "attn_v", "attn_output", "ffn_norm", "ffn_gate", "ffn_up", "ffn_down"] {
                s.insert(format!("blk.{l}.{t}.weight"), 100);
            }
        }
        s
    }

    #[test]
    fn an_embedding_model_needs_room_for_a_whole_text() {
        let mut h = hp();
        let chat = stage_memory(&sizes(), &h, 0..4, true, 2048).unwrap();
        h.embed = Some(clamor_engine_ggml::EmbedHparams { pooling: clamor_engine_ggml::Pooling::Last, bidirectional: false });
        let embed = stage_memory(&sizes(), &h, 0..4, true, 2048).unwrap();
        assert_eq!(embed.working - chat.working, 2 * (2048 - 512) * 2048 * 4 * 4, "scores for 2048 tokens at once, not 512");
    }

    #[test]
    fn stage_memory_counts_exactly_the_stage_tensors() {
        let h = hp();
        let head = stage_memory(&sizes(), &h, 0..0, true, 64).unwrap();
        assert_eq!((head.weights, head.kv_per_request), (1000, 0), "embedding only, no KV");
        let mid = stage_memory(&sizes(), &h, 0..2, false, 64).unwrap();
        assert_eq!(mid.weights, 2 * 9 * 100);
        assert_eq!(mid.kv_per_request, 2 * 2 * 32 * 64 * 2, "K+V, 2 layers, kv_dim 32, 64 positions, 16-bit");
        let tail = stage_memory(&sizes(), &h, 2..4, false, 64).unwrap();
        assert_eq!(tail.weights, 2 * 9 * 100 + 10 + 900, "plus output norm and lm_head");
        assert!(mid.need(2) > mid.need(1));
    }

    /// Qwen3.5: only attention layers (every fourth) keep a KV cache that grows with the
    /// context; delta net layers keep a small fixed state.
    #[test]
    fn recurrent_layers_need_no_kv_cache() {
        let mut h = hp();
        h.arch = "qwen35".into();
        h.ssm = Some(clamor_engine_ggml::SsmHparams { conv_kernel: 4, state: 16, key_heads: 2, value_heads: 4, interval: 4 });
        let mut s = sizes();
        for l in 0..4 {
            for t in ["attn_qkv_gate", "ssm_beta_alpha", "ssm_conv1d", "ssm_norm", "ssm_out", "post_attention_norm"] {
                s.insert(format!("blk.{l}.{t}.weight"), 100);
            }
            s.insert(format!("blk.{l}.ssm_dt.bias"), 1);
            s.insert(format!("blk.{l}.ssm_a"), 1);
        }
        let m = stage_memory(&s, &h, 0..4, false, 64).unwrap();
        let state = 4 * (3 * (2 * 32 + 64) + 16 * 16 * 4);
        assert_eq!(m.kv_per_request, 2 * 32 * 64 * 2 + 3 * state, "one attention layer's K+V, three delta net states");
    }

    /// A mixture of experts reads only the experts it runs: Qwen3-30B-A3B's sizes give about a
    /// tenth of its weights per token (its name says 3B of 30B active).
    #[test]
    fn a_mixture_of_experts_reads_a_fraction_of_its_weights() {
        let mut h = hp();
        assert_eq!(active_share(&h), 1.0, "dense");
        h = LlamaHparams { n_layer: 48, n_embd: 2048, n_head: 32, n_head_kv: 4, head_dim: 128, n_vocab: 151936, moe: Some(clamor_engine_ggml::MoeHparams { experts: 128, used: 8, ff: 768, shared_ff: 0 }), ..h };
        let a = active_share(&h);
        assert!((0.08..0.13).contains(&a), "{a}");
        // Qwen3.6-35B-A3B: 8 of 256 experts plus a shared one; about 3B of 35B.
        h = LlamaHparams { n_layer: 40, n_embd: 2048, n_head: 16, n_head_kv: 2, head_dim: 256, n_vocab: 248320, moe: Some(clamor_engine_ggml::MoeHparams { experts: 256, used: 8, ff: 512, shared_ff: 512 }), ..h };
        let a = active_share(&h);
        assert!((0.06..0.12).contains(&a), "{a}");
    }

    /// Speculative decoding needs both models to go back over wrong guesses: a model with a
    /// recurrent state (Qwen3.5) is never chosen as a draft, though its words match, while a
    /// small model with a KV cache is.
    #[test]
    fn drafts_must_be_able_to_go_back() {
        let dir = std::env::temp_dir().join(format!("clamor-draft-rewind-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let tools = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools");
        let make = |name: &str, extra: &[&str]| {
            let mut args = vec![format!("{tools}/gen_tiny_llama.py"), dir.join(name).display().to_string(), "--bytes-vocab".into()];
            args.extend(extra.iter().map(|s| s.to_string()));
            std::process::Command::new("python3").args(&args).output().is_ok_and(|o| o.status.success())
        };
        if !make("big.gguf", &["--layers", "40"]) || !make("q35.gguf", &["--arch", "qwen35", "--layers", "1"]) {
            assert!(std::env::var("CLAMOR_REQUIRE_PY").as_deref() != Ok("1"), "python3 with numpy+gguf is required");
            return;
        }
        let g = GgufFile::open(&dir.join("big.gguf").display().to_string()).unwrap();
        let (tok, size) = (Tokenizer::from_gguf(&g).unwrap(), std::fs::metadata(dir.join("big.gguf")).unwrap().len());
        assert!(can_rewind(&LlamaHparams::from_gguf(&g).unwrap()));
        let q = GgufFile::open(&dir.join("q35.gguf").display().to_string()).unwrap();
        assert!(!can_rewind(&LlamaHparams::from_gguf(&q).unwrap()));
        assert_eq!(find_draft(&dir, "big.gguf", size, &tok, 3), None, "the qwen35 model cannot be a draft");
        assert!(make("small.gguf", &["--layers", "1"]));
        assert_eq!(find_draft(&dir, "big.gguf", size, &tok, 3).map(|d| d.1), Some("small.gguf".to_string()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn requests_are_capped_to_what_every_stage_fits() {
        const G: u64 = 1 << 30;
        let m = StageMemory { weights: 4 * G, kv_per_request: G, working: 0 };
        let st = |b| (id("a"), m, b);
        assert_eq!(fit_requests(&[st(8 * G)]), Ok(3), "room for 3 KV caches in 8 GB less 10% headroom");
        assert_eq!(fit_requests(&[st(1000 * G)]), Ok(MAX_PARALLEL), "never more than MAX_PARALLEL");
        assert_eq!(fit_requests(&[st(1000 * G), st(7 * G)]), Ok(2), "the tightest stage decides");
        let (i, e) = fit_requests(&[st(1000 * G), st(5 * G + G / 4)]).unwrap_err();
        assert_eq!(i, 1, "names the stage");
        assert!(e.contains("stage 1 on a") && e.contains("may use"), "{e}");
        assert!(fit_requests(&[st(3 * G)]).is_err(), "weights alone do not fit");
    }

    /// Regression (user report, 2026-11-28): a plan that needed every byte of a device's budget
    /// was refused by the device's own check moments later. Every stage now keeps headroom.
    #[test]
    fn a_plan_never_needs_the_whole_budget() {
        const G: u64 = 1 << 30;
        for budget in [2 * G, 7 * G, 30 * G] {
            for kv in [G / 8, G] {
                let m = StageMemory { weights: G, kv_per_request: kv, working: 256 << 20 };
                if let Ok(r) = fit_requests(&[(id("a"), m, budget)]) {
                    assert!(m.need(r) + headroom(budget) <= budget, "budget {budget}, kv {kv}: {r} requests leave no headroom");
                }
            }
        }
        // The planner fills less than the device's budget, leaving room for working memory.
        assert!(plan::planning_budget(4 * G) < (4 * G) as f64 * 0.95 - (256u64 << 20) as f64);
        assert_eq!(plan::planning_budget(100 << 20), 0.0, "a nearly full device gets no layers");
    }

    #[test]
    fn coordinator_becomes_an_embedding_only_head_when_left_out() {
        let l = normalize(vec![(id("a"), 0, 2), (id("b"), 2, 4)], &id("c"), 4).unwrap();
        assert_eq!(l, vec![(id("c"), 0, 0), (id("a"), 0, 2), (id("b"), 2, 4)]);
        let l = normalize(vec![(id("c"), 0, 1), (id("a"), 1, 4)], &id("c"), 4).unwrap();
        assert_eq!(l, vec![(id("c"), 0, 1), (id("a"), 1, 4)]);
        assert_eq!(normalize(vec![(id("c"), 0, 4)], &id("c"), 4).unwrap().len(), 1);
    }

    /// Regression: the status blamed whichever stage failed first. When member b left, its
    /// neighbours' links closed at the same moment, and their "link closed" (a knock-on effect)
    /// could arrive before the coordinator saw b's control connection drop.
    #[test]
    fn failure_blames_the_cause_not_the_knock_on_effects() {
        let st = |n: &str| PipeStage { node: id(n), layer_start: 0, layer_end: 0, addr: String::new(), status: StageStatus::Loading, need_bytes: 0, device: None, ms: None, sent_max: None };
        let mut p = Pipeline { model: "m".into(), epoch: 2, n_ctx: 8, n_layer: 4, tail_block: 4, table_on_disk: false, embedding: false, act_dtype: ActDType::F16, stages: vec![st("c"), st("a"), st("b")], first_failure: None, failure_is_cause: false, tokenizer: None, local_stats: None, tokenizer_note: None, head: None, local: None, local_exec: None, rings: Vec::new(), model_id: None, spec: None, request_settings: false, encoder: None, group: 2, speed_hint: 0.0, stages_stopped: false, local_path: None, request: None, blamed: None, note: None, retried: false, draft_model: None, drafting: false, tuned: false, threads: Default::default() };
        p.mark_failed(2, 0, None, "ring broken: tail link closed".into(), false);
        p.mark_failed(2, 1, Some(&id("a")), "upstream link closed".into(), false);
        assert_eq!(p.failure().as_deref(), Some("stage 0 (c): ring broken: tail link closed"), "only knock-on effects so far: the first");
        p.mark_failed(2, 2, Some(&id("b")), "connection lost".into(), true);
        assert_eq!(p.failure().as_deref(), Some("stage 2 (b): connection lost"), "the cause wins");
        p.mark_failed(2, 1, Some(&id("a")), "later cause".into(), true);
        assert_eq!(p.failure().as_deref(), Some("stage 2 (b): connection lost"), "the first cause stays");
        // Stale epochs and the wrong node are ignored; failures are final.
        p.mark_failed(1, 0, None, "old".into(), true);
        p.mark_failed(2, 0, Some(&id("x")), "wrong node".into(), true);
        p.mark_ready(2, 2, Some(&id("b")), 1);
        assert!(matches!(p.stages[2].status, StageStatus::Failed(_)));
        assert_eq!(p.failure().as_deref(), Some("stage 2 (b): connection lost"));
        assert!(!p.ready());
    }

    #[test]
    fn bad_layouts_are_refused() {
        let c = id("c");
        for (l, why) in [
            (vec![(id("a"), 0, 2), (id("b"), 3, 4)], "gap"),
            (vec![(id("a"), 0, 3), (id("b"), 2, 4)], "overlap"),
            (vec![(id("a"), 0, 2)], "short"),
            (vec![(id("a"), 0, 2), (id("a"), 2, 4)], "duplicate"),
            (vec![(id("a"), 0, 2), (id("c"), 2, 4)], "coordinator not first"),
            (vec![(id("a"), 0, 2), (id("b"), 2, 2), (id("d"), 2, 4)], "empty middle"),
            (vec![], "empty"),
        ] {
            assert!(normalize(l, &c, 4).is_err(), "{why}");
        }
    }
}



// ---------------------------------------------------------------- private rings

/// Ports of private ring `ring`: stage `i` listens on `base + i`.
fn ring_port(data_port: u16, ring: u32, i: u32) -> u16 {
    data_port + 32 + ((ring % 32) as u16) * 8 + i as u16
}

/// Layers each end of a private ring keeps on the asker's device: an eighth of the model, at
/// least one. More layers make the middle's numbers harder to turn back into text.
pub fn private_layers(n_layer: u32) -> u32 {
    (n_layer / 8).max(1)
}

/// Tell everyone in a private ring to stop it; tell the asker why, if there is a reason.
pub fn end_ring(sw: &mut crate::coordinator::Swarm, r: PrivateRing, why: Option<&str>) {
    if let Some(a) = r.local {
        a.abort();
    }
    if let Some(relay) = &r.away {
        relay.listener.abort();
    }
    for m in &r.members {
        if let Some(tx) = sw.nodes.get(m).and_then(|e| e.tx.as_ref()) {
            let _ = tx.send(Message::RingLeave { ring: r.ring });
        }
    }
    if let (Some(why), Some(tx)) = (why, sw.nodes.get(&r.asker).and_then(|e| e.tx.as_ref())) {
        let _ = tx.send(Message::PrivateFailed { ring: Some(r.ring), message: why.into() });
    }
}

/// The asker's private ring ends (it closed it, or left the swarm).
pub fn close_private(sw: &mut crate::coordinator::Swarm, asker: &NodeId) {
    let mut rings = Vec::new();
    for p in sw.pipelines.iter_mut() {
        let (gone, keep): (Vec<_>, Vec<_>) = std::mem::take(&mut p.rings).into_iter().partition(|r| &r.asker == asker);
        p.rings = keep;
        rings.extend(gone);
    }
    for r in rings {
        end_ring(sw, r, None);
    }
}

/// The private rings of a device away from home end when its Buoy connection does (their links
/// went through it).
pub fn close_away(sw: &mut crate::coordinator::Swarm, key: &[u8; 32]) {
    let mut rings = Vec::new();
    for p in sw.pipelines.iter_mut() {
        let (gone, keep): (Vec<_>, Vec<_>) = std::mem::take(&mut p.rings).into_iter().partition(|r| r.away.as_ref().is_some_and(|a| a.key == *key));
        p.rings = keep;
        rings.extend(gone);
    }
    for r in rings {
        end_ring(sw, r, None);
    }
}

/// Set up a private ring for `asker` on the running pipeline: its device runs the first and
/// last `private_layers` layers (with the embedding and the output), and the pipeline's stages
/// run what lies between, each the part of its own layers that falls there, without loading
/// anything again. The text never leaves the asker's device.
pub fn open_private(shared: &Shared, engine: &crate::stage::EngineConfig, asker: &NodeId) -> Result<()> {
    open_private_for(shared, engine, asker, None).map(|_| ())
}

/// `open_private`, also for an asker away from home (`away`): it gets its assignment back (there is
/// no control connection to send it on) and its links go through the coordinator.
pub fn open_private_for(shared: &Shared, engine: &crate::stage::EngineConfig, asker: &NodeId, away: Option<AwayAsker>) -> Result<Message> {
    let mut sw = shared.lock().unwrap();
    if *asker == sw.coordinator {
        bail!("chats on the coordinator's own computer already stay on it");
    }
    close_private(&mut sw, asker);
    let ring = {
        sw.next_ring += 1;
        sw.next_ring
    };
    let coordinator = sw.coordinator.clone();
    let data_port = sw.data_port;
    let p = sw.pipeline().ok_or_else(|| anyhow!("no model is running"))?;
    if !p.ready() || p.failure().is_some() {
        bail!("the model is not ready");
    }
    if p.table_on_disk {
        bail!("private chats do not work with {} yet: its word table (11 GB or more) would have to be on your device", p.model);
    }
    let (n_layer, epoch, n_ctx, act_dtype, model) = (p.n_layer, p.epoch, p.n_ctx, p.act_dtype, p.model.clone());
    let k = private_layers(n_layer);
    // The asker's end also keeps any layers that must stay with the last one (Gemma 4).
    let tail_start = (n_layer - k).min(p.tail_block);
    if tail_start < k + 1 {
        bail!("this model is too small to split for a private chat");
    }
    let middle = k..tail_start;
    // The pipeline's stages that hold part of the middle, in order, with the part they run.
    let parts: Vec<(NodeId, std::ops::Range<u32>, String)> = p
        .stages
        .iter()
        .filter_map(|s| {
            let r = s.layer_start.max(middle.start)..s.layer_end.min(middle.end);
            (!r.is_empty()).then(|| (s.node.clone(), r, s.addr.rsplit_once(':').map(|(h, _)| h.to_string()).unwrap_or_default()))
        })
        .collect();
    if parts.is_empty() || parts.len() > 6 {
        bail!("the running model's layout does not allow a private chat");
    }
    let local_exec = p.local_exec.clone();
    let model_id = p.model_id.clone();
    let a = sw.nodes.get(asker);
    let (a_tx, a_fp, a_host, a_coord_host) = match &away {
        // Away: nothing to reach it at; the coordinator stands in for it (see `RingRelay`).
        Some(w) => (None, w.tls_fp.clone(), String::new(), Some("127.0.0.1".to_string())),
        None => {
            let a = a.ok_or_else(|| anyhow!("unknown device"))?;
            (
                Some(a.tx.clone().ok_or_else(|| anyhow!("{asker} is not connected"))?),
                a.tls_fp.clone().ok_or_else(|| anyhow!("{asker} runs a Clamor without encryption"))?,
                a.peer_ip.ok_or_else(|| anyhow!("{asker} has no address"))?.to_string(),
                a.coord_ip.map(|i| i.to_string()),
            )
        }
    };
    let holds = a.is_some_and(|a| a.models.iter().any(|m| m.name == model));
    let fp_of = |n: &NodeId| -> Result<String> {
        if *n == coordinator {
            Ok(sw.tls.fingerprint_hex())
        } else {
            sw.nodes.get(n).and_then(|e| e.tls_fp.clone()).ok_or_else(|| anyhow!("{n} has no certificate"))
        }
    };
    let stage_count = parts.len() as u32 + 2;
    let session = u64::from_le_bytes(crate::auth::random_bytes::<8>());
    // Ring order: asker head (0) -> parts (1..=m) -> asker tail (m+1) -> asker head.
    let last_mid = parts[parts.len() - 1].0.clone();
    // Away, the last middle stage dials the coordinator (at the address it knows it by).
    let tail_host = if away.is_none() {
        a_host.clone()
    } else if last_mid == coordinator {
        "127.0.0.1".to_string()
    } else {
        sw.nodes.get(&last_mid).and_then(|e| e.coord_ip).ok_or_else(|| anyhow!("{last_mid} has no address for the coordinator"))?.to_string()
    };
    let host_of = |i: u32| -> String {
        if i == 0 {
            return a_host.clone();
        }
        if i == stage_count - 1 {
            return tail_host.clone();
        }
        let (n, _, h) = &parts[i as usize - 1];
        // The coordinator's own stage: reached at the address the asker uses for it.
        if *n == coordinator { a_coord_host.clone().unwrap_or_else(|| h.clone()) } else { h.clone() }
    };
    let addr_of = |i: u32| format!("{}:{}", host_of(i), ring_port(data_port, ring, i));
    let source = if holds {
        None
    } else {
        let holders = holders_in(&sw, &model).map(|h| h.1).unwrap_or_default();
        let from = if holders.contains(&coordinator) { Some(coordinator.clone()) } else { holders.first().cloned() };
        match from.and_then(|f| share_url(&sw, &f, asker)) {
            Some(u) => Some(u),
            None => bail!("no device can send {asker} its part of {model}"),
        }
    };
    let mut members = Vec::new();
    let mut local_part = None;
    for (i, (n, layers, _)) in parts.iter().enumerate() {
        let i = i as u32 + 1;
        let up = if i == 1 { a_fp.clone() } else { fp_of(&parts[i as usize - 2].0)? };
        let down = if i as usize == parts.len() { a_fp.clone() } else { fp_of(&parts[i as usize].0)? };
        let join = crate::stage::RingPart { ring, epoch, session, stage_index: i, stage_count, layers: layers.clone(), listen_port: ring_port(data_port, ring, i), downstream: addr_of(i + 1), upstream_tls: up, downstream_tls: down };
        if *n == coordinator {
            let exec = local_exec.clone().ok_or_else(|| anyhow!("the coordinator's stage is not running"))?;
            let engine = engine.clone();
            local_part = Some(
                tokio::spawn(async move {
                    match crate::stage::start_part(&engine, &exec, join).await {
                        Ok(h) => {
                            let _ = h.task.await;
                        }
                        Err(e) => eprintln!("private ring {ring}: {e:#}"),
                    }
                })
                .abort_handle(),
            );
        } else {
            let tx = sw.nodes.get(n).and_then(|e| e.tx.clone()).ok_or_else(|| anyhow!("{n} is not connected"))?;
            let _ = tx.send(Message::RingJoin {
                ring,
                epoch,
                session,
                stage_index: i,
                stage_count,
                layers: [join.layers.start, join.layers.end],
                listen_port: join.listen_port,
                downstream: join.downstream,
                upstream_tls: join.upstream_tls,
                downstream_tls: join.downstream_tls,
            });
            members.push(n.clone());
        }
    }
    let last_mid = &last_mid;
    let assign = Message::PrivateAssign {
        ring,
        model,
        model_id,
        source,
        epoch,
        session,
        n_ctx,
        act_dtype,
        sampling: SamplingParams::default(),
        stage_count,
        head_layers: [0, k],
        tail_layers: [tail_start, n_layer],
        head_port: ring_port(data_port, ring, 0),
        tail_port: ring_port(data_port, ring, stage_count - 1),
        head_downstream: addr_of(1),
        head_downstream_tls: fp_of(&parts[0].0)?,
        tail_upstream_tls: fp_of(last_mid)?,
    };
    if let Some(tx) = &a_tx {
        let _ = tx.send(assign.clone());
    }
    // Away: listen where the last middle stage dials the asker's tail, and pass each connection on.
    let relay = match &away {
        None => None,
        Some(w) => {
            let l = std::net::TcpListener::bind(("0.0.0.0", ring_port(data_port, ring, stage_count - 1))).map_err(|e| anyhow!("cannot listen for the private ring: {e}"))?;
            l.set_nonblocking(true)?;
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            let listener = tokio::spawn(async move {
                let Ok(l) = tokio::net::TcpListener::from_std(l) else { return };
                while let Ok((s, _)) = l.accept().await {
                    let _ = s.set_nodelay(true);
                    if tx.send(s).await.is_err() {
                        return;
                    }
                }
            })
            .abort_handle();
            Some(RingRelay { key: w.key, head_to: addr_of(1), tails: Arc::new(tokio::sync::Mutex::new(rx)), listener })
        }
    };
    println!("private ring {ring} for {asker}: its device runs layers 0..{k} and {tail_start}..{n_layer}; {} device(s) run the middle", parts.len());
    if let Some(p) = sw.pipeline_mut() {
        p.rings.push(PrivateRing { ring, asker: asker.clone(), members, local: local_part, away: relay });
    } else if let Some(r) = relay {
        r.listener.abort();
    }
    Ok(assign)
}
