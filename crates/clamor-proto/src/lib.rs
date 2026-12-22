//! Clamor wire protocol (v2).
//!
//! Every message is a JSON object with a `"type"` tag, sent as a length-prefixed frame
//! (4-byte big-endian length, then the UTF-8 JSON body). JSON keeps v1 debuggable with
//! `nc` and `jq`. Bulk tensor traffic never uses this channel: it goes over the
//! data-plane connections negotiated by `ShardAssign`, so the control plane stays small.

use serde::{Deserialize, Serialize};
use std::fmt;
use std::io::{self, Read, Write};

/// v2: `ShardAssign` gained `n_ctx`, `embed` and `sampling`; added `ShardFailed`.
/// v3: joining by passphrase (SPAKE2) and device keys: `AuthChallenge`, `AuthProve`,
/// `Welcome.auth`, `Approved`; the plain join token is gone.
/// v4: settings per swarm: the device sends its owner's settings for this swarm after Welcome
/// (`OwnerPolicy`), no longer in `Hello`.
/// v5: encrypted connections: the control connection is TLS (the join handshake signs the TLS
/// exporter), and data links are TLS with certificates pinned by fingerprint (`Hello.tls_fp`,
/// `ShardAssign.upstream_tls/downstream_tls`).
/// v6: private chats (`PrivateOpen/Close/Assign/Failed`, `RingJoin/Leave`).
pub const PROTOCOL_VERSION: u16 = 6;
/// Model sharing: every node serves layer slices of the models it holds on this HTTP port.
pub const DEFAULT_SHARE_PORT: u16 = 7423;
/// First data-plane port: stage `i` listens on `DEFAULT_DATA_PORT + i`.
pub const DEFAULT_DATA_PORT: u16 = 7430;
/// Control plane (node <-> coordinator).
pub const DEFAULT_PORT: u16 = 7420;
/// Web portal and JSON API served by the coordinator.
pub const DEFAULT_PORTAL_PORT: u16 = 7421;
/// Raw network benchmark server (see `clamor-muster`).
pub const DEFAULT_BENCH_PORT: u16 = 7422;
pub const MAX_FRAME_BYTES: u32 = 4 * 1024 * 1024;

// ---------------------------------------------------------------- identity

#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct NodeId(pub String);

impl fmt::Display for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceClass {
    Desktop,
    Laptop,
    Server,
    Phone,
    Tablet,
    Sbc,
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Os {
    Linux,
    Macos,
    Windows,
    Android,
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AccelBackend {
    Cuda,
    Rocm,
    Metal,
    Vulkan,
    Npu,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Accelerator {
    pub name: String,
    pub backend: AccelBackend,
    pub mem_bytes: u64,
    /// True when the accelerator shares system RAM (Apple Silicon, most SoCs).
    pub unified: bool,
}

/// A stage's recent time per word.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StageTime {
    pub epoch: u32,
    pub stage_index: u32,
    pub ms: f32,
    /// The largest |value| it has sent to the next stage (0.9.10 and later; f16 carries up to
    /// 65504 without scaling).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sent_max: Option<f32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PowerState {
    pub on_battery: bool,
    pub battery_pct: Option<u8>,
}

/// Static description of a device, sent in `Hello`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NodeInfo {
    pub id: NodeId,
    pub hostname: String,
    pub os: Os,
    pub arch: String,
    pub class: DeviceClass,
    pub cpu_model: String,
    pub cpu_cores_physical: u32,
    pub cpu_threads: u32,
    pub ram_total_bytes: u64,
    pub ram_available_bytes: u64,
    pub accelerators: Vec<Accelerator>,
    pub disk_free_bytes: u64,
    pub power: Option<PowerState>,
    pub clamor_version: String,
    /// Performance cores (what Clamor's thread count is based on). Older nodes do not say.
    #[serde(default)]
    pub perf_cores: Option<u32>,
}

// ---------------------------------------------------------------- policy

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Participation {
    /// Accept any work that fits the limits below.
    Full,
    /// Work only while the device looks idle (no foreground load).
    IdleOnly,
    /// Stay in the swarm but take no new work.
    Paused,
    /// Finishing current work, then leaving. Set by the coordinator on `Drain`.
    Draining,
}

/// What the device owner allows Clamor to use. Enforced by the node, trusted by the scheduler.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Policy {
    pub participation: Participation,
    pub max_ram_fraction: f32,
    pub max_cpu_fraction: f32,
    pub require_plugged_in: bool,
    /// Run Clamor's work at low CPU priority so the owner's apps always go first.
    #[serde(default = "yes")]
    pub low_priority: bool,
}

fn yes() -> bool {
    true
}

impl Policy {
    /// Conservative defaults for a device class: phones and laptops only work on mains power.
    pub fn default_for(class: DeviceClass) -> Self {
        let portable = matches!(class, DeviceClass::Phone | DeviceClass::Tablet | DeviceClass::Laptop);
        Policy {
            participation: if portable { Participation::IdleOnly } else { Participation::Full },
            max_ram_fraction: if portable { 0.5 } else { 0.7 },
            max_cpu_fraction: if portable { 0.5 } else { 0.8 },
            require_plugged_in: portable,
            low_priority: true,
        }
    }
}

// ---------------------------------------------------------------- measurements

/// Results of the on-device micro-benchmarks (`clamor-muster`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BenchReport {
    pub cpu_gflops_1t: f64,
    pub cpu_gflops_mt: f64,
    /// Aggregate sequential read bandwidth across all threads. Token generation is
    /// memory-bound, so this is the number that predicts decode speed.
    pub mem_bw_gbps: f64,
    pub disk_read_mbps: Option<f64>,
    pub disk_write_mbps: Option<f64>,
    /// The GPU's memory bandwidth and compute, measured through the engine (see `accel`).
    pub accel_mem_bw_gbps: Option<f64>,
    pub accel_tflops: Option<f64>,
    pub took_ms: u64,
    pub measured_at_unix: u64,
    /// "release" or "debug": debug numbers are far too low to plan with.
    pub build: String,
    /// The GPU those numbers are for, as this node's engine sees it. None: no usable GPU in this
    /// build (or `--device cpu`), or a node too old to measure one.
    #[serde(default)]
    pub accel: Option<AccelBench>,
}

/// A GPU a node measured and can run a stage on.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AccelBench {
    /// The engine's device name ("Vulkan0", "CUDA0", "Metal"): what a ShardAssign names.
    pub device: String,
    /// What people call it ("NVIDIA GeForce GTX 1050 Ti").
    pub name: String,
    pub mem_total_bytes: u64,
    /// Free when measured.
    pub mem_free_bytes: u64,
    /// Shares system memory (integrated graphics, Apple silicon): its budget is the RAM budget.
    pub unified: bool,
}

/// Network quality between a node and the coordinator.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LinkStat {
    pub rtt_ms_p50: f64,
    pub rtt_ms_p95: f64,
    pub up_mbps: Option<f64>,
    pub down_mbps: Option<f64>,
    pub samples: u32,
}

/// Everything the muster knows about one device. Also the on-disk roster file format.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NodeReport {
    pub info: NodeInfo,
    pub policy: Policy,
    pub bench: Option<BenchReport>,
    pub link: Option<LinkStat>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeState {
    Joining,
    Benchmarking,
    Ready,
    Busy,
    Draining,
    /// Heartbeats stopped; kept in the roster so it can rejoin without re-benchmarking.
    Away,
}

// ---------------------------------------------------------------- tasks

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskKind {
    Embed,
    Summarize,
    Transcribe,
    Ocr,
    /// Generic LLM call on a model small enough for one node.
    Infer,
    /// A tool invocation requested by an agent (OpenClaw, Hermes, ...).
    ToolCall,
    Custom(String),
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Requirements {
    pub min_ram_bytes: u64,
    pub needs_accelerator: bool,
    pub min_mem_bw_gbps: f64,
    pub needs_plugged_in: bool,
    /// Restrict to these operating systems (empty = any).
    pub os: Vec<Os>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Task {
    pub id: String,
    pub kind: TaskKind,
    pub requirements: Requirements,
    pub priority: u8,
    pub deadline_unix: Option<u64>,
    /// Kind-specific input. Large blobs travel out of band (content-addressed store).
    pub payload: serde_json::Value,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskState {
    Queued,
    Assigned,
    Running,
    Done,
    Failed,
    Retrying,
    Cancelled,
}

// ---------------------------------------------------------------- messages

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActDType {
    F16,
    /// Per-frame symmetric int8: a quarter of the f32 traffic, small accuracy cost.
    I8,
}

/// What a node's binary is: reported on join, shown in the dashboard, matched by the updater.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BuildInfo {
    /// Clamor version, e.g. "0.4.0".
    pub version: String,
    /// Rust target triple, e.g. "x86_64-unknown-linux-gnu".
    pub target: String,
    /// GPU backends compiled in: "cpu", "vulkan", "metal", "cuda", ...
    pub variant: String,
    /// CPU instruction-set level, e.g. "x86-64-v3".
    pub cpu: String,
    /// Git commit (12 hex digits) or "unknown".
    pub commit: String,
    /// What this build can do beyond its protocol version, so the coordinator only sends a
    /// message a device understands (e.g. "handover"). Older builds send none.
    #[serde(default)]
    pub features: Vec<String>,
}

/// The coordinator's side of the join handshake, sent in Welcome.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WelcomeAuth {
    pub signature: String,
    #[serde(default)]
    pub confirm: Option<String>,
    /// Keys of every device approved in this swarm (who may fetch model slices).
    pub approved_keys: Vec<String>,
    /// The encrypted dashboard (HTTPS port, certificate fingerprint), for the device's local
    /// dashboard proxy.
    #[serde(default)]
    pub portal_tls_port: Option<u16>,
    #[serde(default)]
    pub portal_tls_fp: Option<String>,
    /// How to reach the coordinator away from home (Buoy), when it is on; None: off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub buoy: Option<BuoyHint>,
}

/// How a device reaches its coordinator away from home (Buoy): the coordinator's Buoy endpoint
/// is its swarm key (already pinned by every device), found through `relay` (the relay server
/// it is connected to, if any) or directly at one of `addrs`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BuoyHint {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relay: Option<String>,
    #[serde(default)]
    pub addrs: Vec<String>,
}

/// A model file a node holds and can share.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelInfo {
    /// File name in the node's models directory.
    pub name: String,
    /// File size in bytes.
    pub size: u64,
    /// SHA-256 of the GGUF header plus the file size: tells two copies of the same model apart
    /// from two different files with the same name, without hashing gigabytes.
    pub id: String,
}

/// How the tail stage picks tokens. `temperature == 0` is greedy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SamplingParams {
    pub temperature: f32,
    /// Keep only the k most likely tokens. 0 means no limit.
    pub top_k: u32,
    pub seed: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Message {
    // --- join handshake ---
    Hello {
        proto: u16,
        info: NodeInfo,
        /// Port where this node runs the raw network-benchmark server.
        bench_port: u16,
        /// Optional so older nodes still parse.
        #[serde(default)]
        build: Option<BuildInfo>,
        /// The device's challenge to the coordinator (a fresh random value).
        #[serde(default)]
        auth_nonce: Option<String>,
        /// The device joins with a one-time code from "Add device", not the passphrase.
        #[serde(default)]
        invite: bool,
        /// SHA-256 of this node's TLS certificate (hex): its neighbours pin it on data links.
        #[serde(default)]
        tls_fp: Option<String>,
        /// On a first join: the name of the person joining (shown in the dashboard).
        #[serde(default)]
        person_name: Option<String>,
        /// Asking to join without a secret: an admin approves it in the dashboard after
        /// comparing the check code both screens show.
        #[serde(default)]
        ask: bool,
        /// Models this node holds.
        #[serde(default)]
        models: Vec<ModelInfo>,
        /// Port serving layer slices of those models (see `DEFAULT_SHARE_PORT`).
        #[serde(default)]
        share_port: Option<u16>,
    },
    /// The node's models changed (a file was added or removed).
    Inventory {
        models: Vec<ModelInfo>,
    },
    /// The coordinator's challenge, right after Hello.
    AuthChallenge {
        swarm_id: String,
        swarm_name: String,
        /// The coordinator's key in this swarm (hex).
        coordinator_key: String,
        nonce: String,
        /// SPAKE2 message (used on a first join).
        spake: String,
    },
    /// The device's answer: its key in this swarm and a signature over the exchange; on a
    /// first join also its SPAKE2 message and key confirmation.
    AuthProve {
        device_key: String,
        signature: String,
        #[serde(default)]
        spake: Option<String>,
        #[serde(default)]
        confirm: Option<String>,
    },
    Welcome {
        swarm: String,
        coordinator: NodeId,
        heartbeat_secs: u32,
        /// The coordinator's proof, and the device keys approved in this swarm.
        #[serde(default)]
        auth: Option<WelcomeAuth>,
    },
    /// The approved device keys changed (a device joined or was removed).
    Approved {
        keys: Vec<String>,
    },
    Reject {
        reason: String,
    },

    // --- liveness and link measurement ---
    Heartbeat {
        cpu_load: f32,
        ram_available_bytes: u64,
        power: Option<PowerState>,
        running_tasks: u32,
        /// A newer release this node could update to.
        #[serde(default)]
        update_available: Option<String>,
        /// Why this node is not taking new work right now (on battery, owner busy, paused by
        /// the owner), if it isn't. Work already running finishes.
        #[serde(default)]
        paused: Option<String>,
        /// Something about a settings change the owner should know (e.g. it needs a restart).
        #[serde(default)]
        note: Option<String>,
        /// Disk space its downloaded model parts take (older nodes leave it out).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_bytes: Option<u64>,
        /// A GPU that crashed Clamor while loading a model: plan this node on its CPU.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        gpu_failed: Option<String>,
        /// How long its stages take per word lately (for "where the time goes").
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        stage_ms: Vec<StageTime>,
    },
    Ping {
        seq: u64,
        sent_unix_ms: u64,
    },
    Pong {
        seq: u64,
        sent_unix_ms: u64,
    },

    // --- muster ---
    BenchRequest {
        quick: bool,
    },
    BenchResult {
        report: BenchReport,
    },
    SetPolicy {
        policy: Policy,
    },
    /// Device -> coordinator, right after Welcome: the owner's settings for this swarm (flags and
    /// what the device remembers), which win over what the coordinator holds; None if the owner
    /// set nothing. The coordinator answers with `SetPolicy` (the settings in force).
    OwnerPolicy {
        policy: Option<Policy>,
    },

    // --- leaving and rejoining ---
    /// Coordinator asks the node to finish up; node replies `Drained` when idle.
    Drain {
        grace_secs: u32,
    },
    Drained,
    /// Node-initiated departure (the user needs the machine back).
    Leave,
    /// Coordinator -> node: delete the model parts it has downloaded, except those in use. Only
    /// sent to nodes with the "cacheclear" feature (older ones would not know it).
    ClearCache,

    // --- task lane ---
    TaskAssign {
        task: Task,
    },
    TaskUpdate {
        task_id: String,
        state: TaskState,
        progress: Option<f32>,
        message: Option<String>,
    },
    TaskResult {
        task_id: String,
        ok: bool,
        output: serde_json::Value,
    },

    // --- big-model pipeline lane (activations travel on the data plane, see clamor-transport) ---
    /// Give a node its place in the ring. A new `epoch` supersedes every earlier assignment.
    ShardAssign {
        /// Model file name in the node's models directory (a bare file name, never a path).
        model: String,
        epoch: u32,
        session: u64,
        stage_index: u32,
        stage_count: u32,
        layer_start: u32,
        layer_end: u32,
        /// Port this stage listens on for its upstream neighbour.
        listen_port: u16,
        /// `host:port` of the next stage (the head, for the last stage).
        downstream: String,
        /// Encoding for activations leaving this stage.
        act_dtype: ActDType,
        /// KV cache length per request.
        n_ctx: u32,
        /// This stage owns the token embedding (stage 0). Usually it also holds layer 0, but an
        /// embedding-only head has `layer_start == layer_end == 0`.
        embed: bool,
        /// Used by the last stage.
        sampling: SamplingParams,
        /// Where to fetch this stage's slice when the node does not hold the model:
        /// `http://host:port` of a node that does. `None`: load the local file.
        #[serde(default)]
        source: Option<String>,
        /// The model's `ModelInfo::id`, so a node never mixes up two files with one name.
        #[serde(default)]
        model_id: Option<String>,
        /// TLS certificate fingerprints (hex) of the upstream and downstream neighbours: the
        /// data links accept only them.
        #[serde(default)]
        upstream_tls: Option<String>,
        #[serde(default)]
        downstream_tls: Option<String>,
        /// Most requests in flight at once, sized so every stage's KV caches fit in memory.
        #[serde(default)]
        max_requests: Option<u32>,
        /// Memory this stage is expected to use (weights + KV caches + working buffers). The
        /// node refuses the stage if that would exceed what it may use.
        #[serde(default)]
        need_bytes: Option<u64>,
        /// Run the stage on this GPU (an engine device name from the node's AccelBench). None:
        /// the CPU. Older nodes ignore it and use the CPU.
        #[serde(default)]
        device: Option<String>,
        /// Keep the stages of other running models (a coordinator that runs several at once).
        /// Older coordinators leave it out: a new assignment replaces whatever ran before.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        keep_others: bool,
        /// Compute threads for this stage (Molt found fewer can be faster). The node never uses
        /// more than its owner's processor share. None: the node's own choice.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        threads: Option<u32>,
    },
    /// Download progress of a stage's slice.
    ShardProgress {
        epoch: u32,
        stage_index: u32,
        done_bytes: u64,
        total_bytes: u64,
    },
    ShardReady {
        model: String,
        epoch: u32,
        stage_index: u32,
        load_ms: u64,
        /// Sent twice by devices with the "ringwait" feature: once loaded (false), then once its
        /// ring links are up (true). Older devices send it once, when loaded.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        linked: bool,
    },
    /// A stage could not load, or stopped. That epoch's pipeline cannot run any more.
    ShardFailed {
        model: String,
        epoch: u32,
        stage_index: u32,
        error: String,
        /// The stage had been running and then stopped. Usually a knock-on effect (a neighbour's
        /// link closed), so the coordinator prefers to blame a failure that is not.
        stopped: bool,
    },
    ShardRelease {
        model: String,
        epoch: u32,
    },

    /// Coordinator -> devices with feature "buoy": how to reach it away from home changed
    /// (switched on or off, another relay). None: Buoy is off.
    Buoy { hint: Option<BuoyHint> },

    // --- private chats: a ring whose ends run on the asker's device ---
    /// Device -> coordinator: set up a private ring for this device (on the running pipeline).
    PrivateOpen,
    /// Device -> coordinator: it no longer needs its private ring.
    PrivateClose,
    /// Coordinator -> the asking device: run the two ends of private ring `ring`. Stage 0 (the
    /// head: embedding and the first layers) and stage `stage_count - 1` (the last layers and
    /// the output) both run on this device; the swarm's devices run the stages in between.
    PrivateAssign {
        ring: u32,
        model: String,
        #[serde(default)]
        model_id: Option<String>,
        /// Where to fetch the two slices (None: the device holds the model).
        #[serde(default)]
        source: Option<String>,
        epoch: u32,
        session: u64,
        n_ctx: u32,
        act_dtype: ActDType,
        sampling: SamplingParams,
        stage_count: u32,
        head_layers: [u32; 2],
        tail_layers: [u32; 2],
        head_port: u16,
        tail_port: u16,
        /// The first middle stage (`host:port`) and its certificate.
        head_downstream: String,
        head_downstream_tls: String,
        /// The last middle stage's certificate (the tail's upstream).
        tail_upstream_tls: String,
    },
    /// Coordinator -> the asking device: its private ring cannot run (or stopped), and why.
    PrivateFailed {
        ring: Option<u32>,
        message: String,
    },
    /// Coordinator -> a device running a pipeline stage: also run `layers` of that stage as
    /// stage `stage_index` of private ring `ring`.
    RingJoin {
        ring: u32,
        epoch: u32,
        session: u64,
        stage_index: u32,
        stage_count: u32,
        layers: [u32; 2],
        listen_port: u16,
        downstream: String,
        upstream_tls: String,
        downstream_tls: String,
    },
    /// Coordinator -> a device: leave private ring `ring`.
    RingLeave {
        ring: u32,
    },
    /// Coordinator -> device: delete this model file (if its id matches) and the cached slices of
    /// it. Sent only to devices of Clamor 0.7.0 or later. The device sends a new `Inventory`.
    DeleteModel {
        name: String,
        model_id: String,
    },
    /// Coordinator -> device (feature "handover"): copy the whole model file `name` from the
    /// device whose model sharing is at `source` (it is leaving, with the swarm's only copy).
    FetchModel {
        name: String,
        model_id: String,
        source: String,
    },
    /// Device -> coordinator: how a `FetchModel` copy is going; `finished` once the file is in
    /// place and checked, or `error`.
    FetchProgress {
        model_id: String,
        done: u64,
        total: u64,
        finished: bool,
        error: Option<String>,
    },
}

// ---------------------------------------------------------------- framing

pub fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Serialize a message into a complete frame (header + body).
pub fn encode(msg: &Message) -> io::Result<Vec<u8>> {
    let body = serde_json::to_vec(msg).map_err(io::Error::other)?;
    if body.len() > MAX_FRAME_BYTES as usize {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "frame too large"));
    }
    let mut out = Vec::with_capacity(4 + body.len());
    out.extend_from_slice(&(body.len() as u32).to_be_bytes());
    out.extend_from_slice(&body);
    Ok(out)
}

/// Validate a 4-byte header and return the body length.
pub fn frame_len(header: [u8; 4]) -> io::Result<usize> {
    let n = u32::from_be_bytes(header);
    if n > MAX_FRAME_BYTES {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "frame exceeds MAX_FRAME_BYTES"));
    }
    Ok(n as usize)
}

pub fn decode(body: &[u8]) -> io::Result<Message> {
    serde_json::from_slice(body).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

pub fn write_frame<W: Write>(w: &mut W, msg: &Message) -> io::Result<()> {
    w.write_all(&encode(msg)?)?;
    w.flush()
}

pub fn read_frame<R: Read>(r: &mut R) -> io::Result<Message> {
    let mut header = [0u8; 4];
    r.read_exact(&mut header)?;
    let mut body = vec![0u8; frame_len(header)?];
    r.read_exact(&mut body)?;
    decode(&body)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_info() -> NodeInfo {
        NodeInfo {
            id: NodeId("test-node".into()),
            hostname: "test".into(),
            os: Os::Linux,
            arch: "x86_64".into(),
            class: DeviceClass::Desktop,
            cpu_model: "cpu".into(),
            cpu_cores_physical: 8,
            cpu_threads: 16,
            ram_total_bytes: 32 << 30,
            ram_available_bytes: 24 << 30,
            accelerators: vec![],
            disk_free_bytes: 500 << 30,
            power: None,
            clamor_version: "0.1.0".into(),
            perf_cores: Some(4),
        }
    }

    #[test]
    fn hello_roundtrip() {
        let msg = Message::Hello { proto: PROTOCOL_VERSION, info: sample_info(), bench_port: 7422, build: None, auth_nonce: None, invite: false, tls_fp: None, person_name: None, ask: false, models: vec![ModelInfo { name: "m.gguf".into(), size: 9, id: "ab".into() }], share_port: Some(7423) };
        let mut buf = Vec::new();
        write_frame(&mut buf, &msg).unwrap();
        let back = read_frame(&mut buf.as_slice()).unwrap();
        assert_eq!(msg, back);
    }

    #[test]
    fn unit_variants_roundtrip() {
        for msg in [Message::Drained, Message::Leave] {
            let mut buf = Vec::new();
            write_frame(&mut buf, &msg).unwrap();
            assert_eq!(read_frame(&mut buf.as_slice()).unwrap(), msg);
        }
    }

    #[test]
    fn task_payload_roundtrip() {
        let task = Task {
            id: "t1".into(),
            kind: TaskKind::Custom("thumbnail".into()),
            requirements: Requirements { os: vec![Os::Android], ..Default::default() },
            priority: 5,
            deadline_unix: None,
            payload: serde_json::json!({"blob": "sha256:abc", "w": 256}),
        };
        let msg = Message::TaskAssign { task };
        let mut buf = Vec::new();
        write_frame(&mut buf, &msg).unwrap();
        assert_eq!(read_frame(&mut buf.as_slice()).unwrap(), msg);
    }

    /// Nodes from before build/update reporting send Hello and Heartbeat without those fields.
    #[test]
    fn older_hello_and_heartbeat_still_parse() {
        let hb = r#"{"type":"heartbeat","cpu_load":0.5,"ram_available_bytes":1,"power":null,"running_tasks":0}"#;
        assert!(matches!(decode(hb.as_bytes()).unwrap(), Message::Heartbeat { update_available: None, .. }));
        let mut hello = serde_json::to_value(Message::Hello { proto: PROTOCOL_VERSION, info: sample_info(), bench_port: 1, build: None, auth_nonce: None, invite: false, tls_fp: None, person_name: None, ask: false, models: vec![], share_port: None }).unwrap();
        for k in ["build", "models", "share_port", "auth_nonce"] {
            hello.as_object_mut().unwrap().remove(k);
        }
        assert!(matches!(decode(hello.to_string().as_bytes()).unwrap(), Message::Hello { build: None, .. }));
    }

    #[test]
    fn shard_assign_roundtrip() {
        let msg = Message::ShardAssign {
            model: "70b-q4".into(),
            epoch: 3,
            session: 99,
            stage_index: 1,
            stage_count: 3,
            layer_start: 27,
            layer_end: 54,
            listen_port: 7430,
            downstream: "192.168.1.12:7430".into(),
            act_dtype: ActDType::I8,
            n_ctx: 4096,
            embed: false,
            sampling: SamplingParams { temperature: 0.7, top_k: 40, seed: 5 },
            source: Some("http://192.168.1.20:7423".into()),
            model_id: Some("ab12".into()),
            upstream_tls: None,
            downstream_tls: Some("ff".repeat(32)),
            max_requests: Some(4),
            need_bytes: Some(1 << 30),
            device: Some("Vulkan0".into()),
            keep_others: true,
            threads: Some(3),
        };
        let mut buf = Vec::new();
        write_frame(&mut buf, &msg).unwrap();
        assert_eq!(read_frame(&mut buf.as_slice()).unwrap(), msg);
        let msg = Message::ShardFailed { model: "tiny.gguf".into(), epoch: 3, stage_index: 1, error: "out of memory".into(), stopped: false };
        let mut buf = Vec::new();
        write_frame(&mut buf, &msg).unwrap();
        assert_eq!(read_frame(&mut buf.as_slice()).unwrap(), msg);
    }

    #[test]
    fn oversized_header_rejected() {
        let header = (MAX_FRAME_BYTES + 1).to_be_bytes();
        assert!(frame_len(header).is_err());
    }

    /// Policies stored or sent by nodes from before the priority setting still parse, as low.
    #[test]
    fn policies_without_a_priority_default_to_low() {
        let p: Policy = serde_json::from_str(r#"{"participation":"full","max_ram_fraction":0.5,"max_cpu_fraction":0.5,"require_plugged_in":false}"#).unwrap();
        assert!(p.low_priority);
    }

    #[test]
    fn portable_devices_default_to_plugged_in_only() {
        let p = Policy::default_for(DeviceClass::Phone);
        assert!(p.require_plugged_in);
        assert_eq!(p.participation, Participation::IdleOnly);
        assert_eq!(Policy::default_for(DeviceClass::Desktop).participation, Participation::Full);
    }
}
