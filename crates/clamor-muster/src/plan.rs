//! Group planning: given what the muster measured, which models can this swarm run, how
//! should the layers be split, and how fast should it be?
//!
//! The model is deliberately simple and conservative:
//!  * Decode (token generation) is memory-bandwidth bound: each stage must read its weights
//!    once per token, so stage time = stage_bytes / (mem_bw * MEM_EFFICIENCY).
//!  * Stages run in sequence for a single request, so per-token time is the SUM of stage times
//!    plus one network round trip per remote stage (hub-and-spoke through the coordinator,
//!    which is how llama.cpp's RPC backend moves activations).
//!  * Prefill is compute-bound and uses measured CPU GFLOP/s.
//! The efficiency constants are assumptions to be calibrated against real `llama-bench` runs.

use clamor_proto::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const MEM_EFFICIENCY: f64 = 0.7;
pub const COMPUTE_EFFICIENCY: f64 = 0.5;
const RUNTIME_OVERHEAD: f64 = 1.03;
const DEFAULT_RTT_MS: f64 = 5.0;
const DEFAULT_LINK_MBPS: f64 = 100.0;
/// Stand-in for "no network" on the coordinator itself.
const LOCAL_LINK_MBPS: f64 = 1e9;
const MAX_SUBSET_NODES: usize = 12;
/// A sampled token returning from the tail to the head.
const TOKEN_BYTES: f64 = 4.0;

/// How stages exchange data.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Topology {
    /// Stage i sends straight to stage i+1; the tail returns the token to the head.
    /// One one-way hop per stage per token. This is what `clamor-transport` implements.
    #[default]
    Ring,
    /// Every stage talks to the coordinator (llama.cpp RPC style): a full round trip per
    /// remote stage per token.
    Hub,
}

impl Topology {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "ring" => Some(Topology::Ring),
            "hub" => Some(Topology::Hub),
            _ => None,
        }
    }
}

/// Seconds of network time charged to stage `i` per decoded token.
///
/// Ring hops use `max(rtt_a, rtt_b) / 2` and the slower of the two links, because the muster
/// only measures each device against the coordinator, not every pair.
fn hop_seconds(topo: Topology, stages: &[(&PlanNode, u32)], i: usize, act_bytes: f64) -> f64 {
    let n = stages.len();
    let a = stages[i].0;
    match topo {
        Topology::Hub => {
            if a.is_coordinator {
                0.0
            } else {
                a.rtt_ms / 1000.0 + act_bytes * 8.0 / (a.link_mbps * 1e6)
            }
        }
        Topology::Ring => {
            if n == 1 {
                return 0.0;
            }
            let b = stages[(i + 1) % n].0;
            let bytes = if i + 1 == n { TOKEN_BYTES } else { act_bytes };
            a.rtt_ms.max(b.rtt_ms) / 2000.0 + bytes * 8.0 / (a.link_mbps.min(b.link_mbps) * 1e6)
        }
    }
}

// ---------------------------------------------------------------- models

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Quant {
    Q4,
    Q6,
    Q8,
    F16,
}

impl Quant {
    pub fn bits(self) -> f64 {
        match self {
            Quant::Q4 => 4.8,
            Quant::Q6 => 6.6,
            Quant::Q8 => 8.5,
            Quant::F16 => 16.0,
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "q4" => Some(Quant::Q4),
            "q6" => Some(Quant::Q6),
            "q8" => Some(Quant::Q8),
            "f16" => Some(Quant::F16),
            _ => None,
        }
    }
}

/// Architecture-level description of a dense transformer. Enough to size memory and traffic.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelSpec {
    pub name: String,
    pub params_b: f64,
    pub bits_per_weight: f64,
    pub n_layers: u32,
    pub hidden_dim: u32,
    /// KV-cache width relative to `hidden_dim` (grouped-query attention makes this small).
    pub kv_ratio: f64,
    /// Share of the weights one token reads: 1 for dense models; less for a mixture of experts,
    /// where each token runs only a few experts (what makes them fast for their size).
    #[serde(default = "all_weights")]
    pub active: f64,
    /// Layers at the end that must share the last stage (Gemma 4's last layers read earlier
    /// layers' caches, so those go with them); 0 when any split works.
    #[serde(default)]
    pub tail_layers: u32,
    /// Layers at the start the coordinator should run itself when it has room (Qwen3-VL: the
    /// layers a picture's deepstack rows join, which only the device with the picture has);
    /// 0 for none. Unlike `tail_layers` a preference: a layout without it still works.
    #[serde(default)]
    pub head_layers: u32,
}

fn all_weights() -> f64 {
    1.0
}

impl ModelSpec {
    pub fn weight_bytes(&self) -> f64 {
        self.params_b * 1e9 * self.bits_per_weight / 8.0
    }
    pub fn kv_bytes(&self, ctx: u32) -> f64 {
        2.0 * self.n_layers as f64 * ctx as f64 * self.hidden_dim as f64 * self.kv_ratio * 2.0
    }
    pub fn per_layer_weight_bytes(&self) -> f64 {
        self.weight_bytes() / self.n_layers as f64
    }
    /// Bytes one token reads from a layer's weights (decode speed is bound by this).
    pub fn per_layer_read_bytes(&self) -> f64 {
        self.per_layer_weight_bytes() * self.active.clamp(0.01, 1.0)
    }
    /// Weights plus KV cache plus runtime overhead, per layer.
    pub fn per_layer_total_bytes(&self, ctx: u32) -> f64 {
        (self.weight_bytes() + self.kv_bytes(ctx)) / self.n_layers as f64 * RUNTIME_OVERHEAD
    }
    pub fn activation_bytes(&self) -> f64 {
        self.hidden_dim as f64 * 2.0
    }
    pub fn total_bytes(&self, ctx: u32) -> f64 {
        self.per_layer_total_bytes(ctx) * self.n_layers as f64
    }
}

/// Generic dense size classes. Dimensions are typical for each class, not tied to one release;
/// pass a custom `ModelSpec` for an exact model.
pub fn catalog(q: Quant) -> Vec<ModelSpec> {
    const CLASSES: [(&str, f64, u32, u32); 7] = [
        ("3B", 3.0, 28, 3072),
        ("8B", 8.0, 32, 4096),
        ("14B", 14.0, 40, 5120),
        ("32B", 32.0, 64, 5120),
        ("70B", 70.0, 80, 8192),
        ("123B", 123.0, 88, 12288),
        ("405B", 405.0, 126, 16384),
    ];
    CLASSES
        .iter()
        .map(|&(name, params_b, n_layers, hidden_dim)| ModelSpec {
            name: format!("{name}-{q:?}").to_lowercase(),
            params_b,
            bits_per_weight: q.bits(),
            n_layers,
            hidden_dim,
            kv_ratio: 0.125,
            active: 1.0,
            tail_layers: 0,
            head_layers: 0,
        })
        .collect()
}

// ---------------------------------------------------------------- nodes

/// Memory always left free on a device, on top of its owner's RAM share.
pub const RAM_MARGIN: u64 = 512 << 20;

/// What a device may give the swarm right now: its owner's share of all its memory, but never
/// more than what is free (less a margin). The planner and the device's own check before loading
/// use this same rule, so a plan the planner makes is one the device accepts.
pub fn ram_budget(max_ram_fraction: f32, ram_available: u64, ram_total: u64) -> u64 {
    let share = (ram_total as f64 * max_ram_fraction.clamp(0.0, 1.0) as f64) as u64;
    share.min(ram_available.saturating_sub(RAM_MARGIN))
}

/// What the planner fills with layers: a device's budget less room for its stage's working
/// memory (scratch, fixed overhead) and some to spare, so a plan never needs every last byte.
pub fn planning_budget(budget: u64) -> f64 {
    (budget as f64 * 0.9 - (384u64 << 20) as f64).max(0.0)
}

/// A device reduced to what the planner needs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlanNode {
    pub id: NodeId,
    pub mem_budget_bytes: f64,
    pub mem_bw_gbps: f64,
    pub gflops: f64,
    pub rtt_ms: f64,
    pub link_mbps: f64,
    pub is_coordinator: bool,
    pub link_measured: bool,
    pub uses_accelerator: bool,
    /// The GPU (engine device name) this option runs on; None: the CPU.
    #[serde(default)]
    pub accel_device: Option<String>,
}

/// Turn muster reports into planner inputs. Devices that are paused, draining, or have not
/// been benchmarked are left out. Accelerators are used only once their bandwidth is measured.
///
/// A device with a measured GPU appears twice: once on its GPU (sized by the GPU's own memory,
/// or by RAM for integrated graphics) and once on its CPU. The planner uses at most one of the
/// two, whichever makes the faster plan: a small fast GPU never makes a model that the CPU's
/// larger memory could hold unplannable.
pub fn plan_nodes(reports: &[NodeReport], coordinator: Option<&NodeId>) -> Vec<PlanNode> {
    reports
        .iter()
        .flat_map(|r| {
            let Some(bench) = r.bench.as_ref() else { return Vec::new() };
            if matches!(r.policy.participation, Participation::Paused | Participation::Draining) {
                return Vec::new();
            }
            let ram = ram_budget(r.policy.max_ram_fraction, r.info.ram_available_bytes, r.info.ram_total_bytes);
            let mut options = vec![(ram, bench.mem_bw_gbps, bench.cpu_gflops_mt, None)];
            if let (Some(a), Some(bw)) = (&bench.accel, bench.accel_mem_bw_gbps) {
                let gpu = ram_budget(r.policy.max_ram_fraction, a.mem_free_bytes, a.mem_total_bytes);
                // An integrated GPU shares the system's memory, but its driver lets it use only
                // part of it (Linux's amdgpu: the GTT limit, about half the RAM; Apple: its
                // working-set limit). Given the whole RAM budget, a Radeon 780M got 19.4 GB of a
                // model while its driver allowed 15: "Not enough memory for command submission",
                // device lost, and the node died. So the smaller of the two (RAM's when the GPU
                // reports no size).
                let mem = if !a.unified { gpu } else if a.mem_total_bytes == 0 { ram } else { ram.min(gpu) };
                options.push((mem, bw, bench.accel_tflops.map(|t| t * 1000.0).unwrap_or(bench.cpu_gflops_mt), Some(a.device.clone())));
            }
            let is_coord = coordinator.map(|c| c == &r.info.id).unwrap_or(false);
            let (rtt, mbps, measured) = if is_coord { (0.0, LOCAL_LINK_MBPS, true) } else { match &r.link {
                Some(l) => {
                    let m = match (l.up_mbps, l.down_mbps) {
                        (Some(u), Some(d)) => u.min(d),
                        (Some(x), None) | (None, Some(x)) => x,
                        (None, None) => DEFAULT_LINK_MBPS,
                    };
                    (l.rtt_ms_p50, m, true)
                }
                None => (DEFAULT_RTT_MS, DEFAULT_LINK_MBPS, false),
            } };
            options
                .into_iter()
                .map(|(base_mem, bw, gflops, accel_device)| PlanNode {
                    id: r.info.id.clone(),
                    mem_budget_bytes: planning_budget(base_mem),
                    mem_bw_gbps: bw,
                    gflops,
                    rtt_ms: if is_coord { 0.0 } else { rtt },
                    link_mbps: mbps,
                    is_coordinator: is_coord,
                    link_measured: measured || is_coord,
                    uses_accelerator: accel_device.is_some(),
                    accel_device,
                })
                .collect()
        })
        .collect()
}

// ---------------------------------------------------------------- group summary

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct GroupSummary {
    pub devices: u32,
    pub benchmarked: u32,
    pub cpu_threads: u32,
    pub ram_total_bytes: u64,
    pub ram_available_bytes: u64,
    pub mem_bw_sum_gbps: f64,
    pub gflops_sum: f64,
    pub by_class: BTreeMap<String, u32>,
    /// Devices whose numbers cannot be trusted for planning (and why).
    pub warnings: Vec<String>,
}

/// `coordinator`: the device the others' links are measured against (it has no link of its own).
pub fn summarize(reports: &[NodeReport], coordinator: Option<&NodeId>) -> GroupSummary {
    let mut g = GroupSummary::default();
    for r in reports {
        g.devices += 1;
        g.cpu_threads += r.info.cpu_threads;
        g.ram_total_bytes += r.info.ram_total_bytes;
        g.ram_available_bytes += r.info.ram_available_bytes;
        *g.by_class.entry(format!("{:?}", r.info.class).to_lowercase()).or_default() += 1;
        match &r.bench {
            Some(b) => {
                g.benchmarked += 1;
                g.mem_bw_sum_gbps += b.mem_bw_gbps;
                g.gflops_sum += b.cpu_gflops_mt;
                if b.build == "debug" {
                    g.warnings.push(format!("{}: benchmark came from a debug build; rerun with --release", r.info.id));
                }
            }
            None => g.warnings.push(format!("{}: not benchmarked yet", r.info.id)),
        }
        if r.link.is_none() && r.bench.is_some() && coordinator != Some(&r.info.id) {
            g.warnings.push(format!("{}: no link measurement, assuming {DEFAULT_RTT_MS} ms / {DEFAULT_LINK_MBPS} Mbit/s", r.info.id));
        }
        // A GPU Clamor does not measure or use yet is not a problem to warn about: the device's
        // card in the dashboard names it ("not used yet").
    }
    g
}

// ---------------------------------------------------------------- planning

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Stage {
    pub node: NodeId,
    pub layer_start: u32,
    pub layer_end: u32,
    pub weight_bytes: f64,
    pub est_ms_per_token: f64,
    /// The GPU this stage runs on; None: the CPU.
    #[serde(default)]
    pub device: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Plan {
    pub model: String,
    pub topology: Topology,
    pub params_b: f64,
    pub need_bytes: f64,
    pub feasible: bool,
    pub stages: Vec<Stage>,
    pub decode_tok_s: f64,
    pub prefill_tok_s: f64,
    pub bottleneck: String,
    pub notes: Vec<String>,
}

struct Evaluated<'a> {
    stages: Vec<(&'a PlanNode, u32)>,
    decode_s: f64,
}

fn evaluate<'a>(model: &ModelSpec, ctx: u32, subset: &[&'a PlanNode], topo: Topology) -> Option<Evaluated<'a>> {
    let per_layer = model.per_layer_total_bytes(ctx);
    let caps: Vec<u32> = subset
        .iter()
        .map(|n| ((n.mem_budget_bytes / per_layer).floor() as u32).min(model.n_layers))
        .collect();
    if caps.iter().map(|&c| c as u64).sum::<u64>() < model.n_layers as u64 {
        return None;
    }

    // Single-stream decode time is additive across stages, so filling the fastest memory first
    // is optimal for a given subset.
    let mut order: Vec<usize> = (0..subset.len()).collect();
    order.sort_by(|&a, &b| subset[b].mem_bw_gbps.partial_cmp(&subset[a].mem_bw_gbps).unwrap_or(std::cmp::Ordering::Equal));
    let mut left = model.n_layers;
    let mut stages: Vec<(&PlanNode, u32)> = Vec::new();
    for i in order {
        if left == 0 {
            break;
        }
        let take = caps[i].min(left);
        if take > 0 {
            stages.push((subset[i], take));
            left -= take;
        }
    }
    // Coordinator hosts the first layers, remote stages follow fastest-first.
    stages.sort_by_key(|(n, _)| !n.is_coordinator);
    // Layers that must stay together at the end: the last stage takes them from the stages
    // before it (nearest first), if it has room; otherwise this subset does not work.
    if model.tail_layers > 0 && stages.len() > 1 {
        let last = stages.len() - 1;
        let cap = ((stages[last].0.mem_budget_bytes / per_layer).floor() as u32).min(model.n_layers);
        if cap < model.tail_layers.min(model.n_layers) {
            return None;
        }
        let mut need = model.tail_layers.saturating_sub(stages[last].1);
        for i in (0..last).rev() {
            let t = need.min(stages[i].1);
            stages[i].1 -= t;
            stages[last].1 += t;
            need -= t;
        }
        stages.retain(|(_, l)| *l > 0);
    }
    // Layers the coordinator should run itself: it takes them from the stages after it (nearest
    // first; the last stage keeps its tail block), joining the layout if it has room.
    if model.head_layers > 0 && !stages.first().is_some_and(|(n, l)| n.is_coordinator && *l >= model.head_layers) {
        if let Some(i) = subset.iter().position(|n| n.is_coordinator) {
            let want = model.head_layers.min(caps[i]);
            if !stages.first().is_some_and(|(n, _)| n.is_coordinator) && want > 0 && stages.len() < subset.len() {
                stages.insert(0, (subset[i], 0));
            }
            if stages.len() > 1 && stages[0].0.is_coordinator {
                let mut need = want.saturating_sub(stages[0].1);
                let last = stages.len() - 1;
                for j in 1..stages.len() {
                    let keep = if j == last { model.tail_layers } else { 0 };
                    let t = need.min(stages[j].1.saturating_sub(keep));
                    stages[j].1 -= t;
                    stages[0].1 += t;
                    need -= t;
                }
                stages.retain(|(_, l)| *l > 0);
            }
        }
    }

    let act = model.activation_bytes();
    let decode_s: f64 = stages
        .iter()
        .enumerate()
        .map(|(i, (n, layers))| {
            let read = *layers as f64 * model.per_layer_read_bytes() / (n.mem_bw_gbps * 1e9 * MEM_EFFICIENCY);
            read + hop_seconds(topo, &stages, i, act)
        })
        .sum();
    Some(Evaluated { stages, decode_s })
}

pub fn plan_model(model: &ModelSpec, ctx: u32, nodes: &[PlanNode]) -> Plan {
    plan_model_with(model, ctx, nodes, Topology::default())
}

pub fn plan_model_with(model: &ModelSpec, ctx: u32, nodes: &[PlanNode], topo: Topology) -> Plan {
    let need = model.total_bytes(ctx);
    let mut notes = Vec::new();
    let mut cand: Vec<&PlanNode> = nodes.iter().collect();
    if cand.len() > MAX_SUBSET_NODES {
        cand.sort_by(|a, b| b.mem_bw_gbps.partial_cmp(&a.mem_bw_gbps).unwrap_or(std::cmp::Ordering::Equal));
        cand.truncate(MAX_SUBSET_NODES);
        notes.push(format!("{} devices: searched the {MAX_SUBSET_NODES} with the fastest memory", nodes.len()));
    }

    let mut best: Option<Evaluated> = None;
    for mask in 1u32..(1u32 << cand.len()) {
        let subset: Vec<&PlanNode> = cand.iter().enumerate().filter(|(i, _)| mask & (1 << i) != 0).map(|(_, n)| *n).collect();
        // A device's GPU and CPU options are alternatives: never both in one plan.
        if subset.iter().enumerate().any(|(i, n)| subset[..i].iter().any(|m| m.id == n.id)) {
            continue;
        }
        if let Some(ev) = evaluate(model, ctx, &subset, topo) {
            // With `head_layers`, layouts where the coordinator runs them come first.
            let head_ok = |e: &Evaluated| model.head_layers == 0 || e.stages.first().is_some_and(|(n, l)| n.is_coordinator && *l >= model.head_layers.min(model.n_layers));
            let better = match &best {
                None => true,
                Some(b) if head_ok(&ev) != head_ok(b) => head_ok(&ev),
                Some(b) => ev.decode_s < b.decode_s - 1e-12 || (ev.decode_s <= b.decode_s + 1e-12 && ev.stages.len() < b.stages.len()),
            };
            if better {
                best = Some(ev);
            }
        }
    }

    let Some(ev) = best else {
        let have: f64 = nodes.iter().map(|n| n.mem_budget_bytes).sum();
        notes.push(format!("needs {:.1} GiB but the group offers {:.1} GiB", need / GIB, have / GIB));
        return Plan {
            model: model.name.clone(),
            topology: topo,
            params_b: model.params_b,
            need_bytes: need,
            feasible: false,
            stages: vec![],
            decode_tok_s: 0.0,
            prefill_tok_s: 0.0,
            bottleneck: "memory".into(),
            notes,
        };
    };

    let act = model.activation_bytes();
    let mut layer = 0u32;
    let mut stages = Vec::new();
    let (mut read_total, mut hop_total) = (0.0, 0.0);
    let mut worst: (f64, String) = (0.0, String::new());
    let mut prefill_s = 0.0;
    for (i, (n, layers)) in ev.stages.iter().enumerate() {
        let weight = *layers as f64 * model.per_layer_weight_bytes();
        let read = *layers as f64 * model.per_layer_read_bytes() / (n.mem_bw_gbps * 1e9 * MEM_EFFICIENCY);
        let hop = hop_seconds(topo, &ev.stages, i, act);
        read_total += read;
        hop_total += hop;
        if read + hop > worst.0 {
            worst = (read + hop, n.id.to_string());
        }
        prefill_s += (*layers as f64 / model.n_layers as f64) * 2.0 * model.params_b * 1e9 / (n.gflops.max(0.001) * 1e9 * COMPUTE_EFFICIENCY);
        stages.push(Stage {
            node: n.id.clone(),
            layer_start: layer,
            layer_end: layer + layers,
            weight_bytes: weight,
            est_ms_per_token: (read + hop) * 1000.0,
            device: n.accel_device.clone(),
        });
        layer += layers;
    }
    if topo == Topology::Ring && ev.stages.len() > 1 {
        notes.push("ring hops estimated from each device's link to the coordinator (pairwise links not measured yet)".into());
    }
    if ev.stages.iter().any(|(n, _)| !n.link_measured) {
        notes.push("some links were not measured; using pessimistic defaults".into());
    }
    let bottleneck = if hop_total > read_total { "network".to_string() } else { format!("memory bandwidth of {}", worst.1) };
    Plan {
        model: model.name.clone(),
        topology: topo,
        params_b: model.params_b,
        need_bytes: need,
        feasible: true,
        stages,
        decode_tok_s: 1.0 / ev.decode_s,
        prefill_tok_s: 1.0 / prefill_s,
        bottleneck,
        notes,
    }
}

const GIB: f64 = (1u64 << 30) as f64;

/// Plan every model in `models`; return the plans and the index of the largest model that is
/// feasible and meets `min_decode_tok_s`.
pub fn recommend(models: &[ModelSpec], ctx: u32, nodes: &[PlanNode], min_decode_tok_s: f64) -> (Vec<Plan>, Option<usize>) {
    recommend_with(models, ctx, nodes, min_decode_tok_s, Topology::default())
}

pub fn recommend_with(models: &[ModelSpec], ctx: u32, nodes: &[PlanNode], min_decode_tok_s: f64, topo: Topology) -> (Vec<Plan>, Option<usize>) {
    let plans: Vec<Plan> = models.iter().map(|m| plan_model_with(m, ctx, nodes, topo)).collect();
    let pick = plans
        .iter()
        .enumerate()
        .filter(|(_, p)| p.feasible && p.decode_tok_s >= min_decode_tok_s)
        .max_by(|(_, a), (_, b)| a.params_b.partial_cmp(&b.params_b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i);
    (plans, pick)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The coordinator has no link to itself: no "no link measurement" warning for it, but still
    /// for a member whose link was not measured.
    #[test]
    fn the_coordinator_needs_no_link_measurement() {
        let bench = BenchReport { cpu_gflops_1t: 10.0, cpu_gflops_mt: 40.0, mem_bw_gbps: 40.0, disk_read_mbps: None, disk_write_mbps: None, accel_mem_bw_gbps: None, accel_tflops: None, took_ms: 1, measured_at_unix: 0, build: "release".into(), accel: None };
        let report = |id: &str| {
            let mut info = crate::probe::probe_node(NodeId(id.into()));
            info.accelerators.clear();
            NodeReport { policy: Policy::default_for(info.class), info, bench: Some(bench.clone()), link: None }
        };
        let g = summarize(&[report("laptop"), report("phone")], Some(&NodeId("laptop".into())));
        assert_eq!(g.warnings.len(), 1, "{:?}", g.warnings);
        assert!(g.warnings[0].starts_with("phone: no link measurement"), "{:?}", g.warnings);
    }

    /// A GPU Clamor does not use yet is no warning (it was a permanent "accelerator not
    /// benchmarked yet" on the user's Windows laptop, which nothing could clear).
    #[test]
    fn an_unused_gpu_is_not_a_warning() {
        let bench = BenchReport { cpu_gflops_1t: 10.0, cpu_gflops_mt: 40.0, mem_bw_gbps: 40.0, disk_read_mbps: None, disk_write_mbps: None, accel_mem_bw_gbps: None, accel_tflops: None, took_ms: 1, measured_at_unix: 0, build: "release".into(), accel: None };
        let mut info = crate::probe::probe_node(NodeId("spectre".into()));
        info.accelerators = vec![Accelerator { name: "NVIDIA GeForce GTX 1050 Ti".into(), backend: AccelBackend::Cuda, mem_bytes: 4 << 30, unified: false }];
        let r = NodeReport { policy: Policy::default_for(info.class), info, bench: Some(bench), link: None };
        let g = summarize(&[r], Some(&NodeId("spectre".into())));
        assert!(g.warnings.is_empty(), "{:?}", g.warnings);
    }

    fn node(id: &str, mem_gib: f64, bw: f64, rtt: f64, mbps: f64, coord: bool) -> PlanNode {
        PlanNode {
            id: NodeId(id.into()),
            mem_budget_bytes: mem_gib * GIB,
            mem_bw_gbps: bw,
            gflops: 200.0,
            rtt_ms: if coord { 0.0 } else { rtt },
            link_mbps: mbps,
            is_coordinator: coord,
            link_measured: true,
            uses_accelerator: false,
            accel_device: None,
        }
    }

    fn model(name: &str) -> ModelSpec {
        catalog(Quant::Q4).into_iter().find(|m| m.name.starts_with(name)).unwrap()
    }

    /// A device with a GPU is two alternatives: its GPU (fast, small memory) and its CPU (slower,
    /// more memory). The planner uses one of them, whichever makes the faster plan; a model too
    /// big for the GPU still runs, on the CPU.
    #[test]
    fn a_gpu_is_used_when_it_helps_and_never_with_its_own_cpu() {
        let mut gpu = node("spectre", 3.5, 110.0, 0.0, 1000.0, true);
        gpu.uses_accelerator = true;
        gpu.accel_device = Some("Vulkan0".into());
        let nodes = vec![gpu, node("spectre", 12.0, 30.0, 0.0, 1000.0, true)];
        let p = plan_model(&model("3b"), 2048, &nodes);
        assert!(p.feasible, "{:?}", p.notes);
        assert_eq!((p.stages.len(), p.stages[0].device.as_deref()), (1, Some("Vulkan0")), "3B fits the GPU");
        let p = plan_model(&model("14b"), 2048, &nodes);
        assert!(p.feasible, "{:?}", p.notes);
        assert_eq!((p.stages.len(), p.stages[0].device.as_deref()), (1, None), "14B is too big for 3.5 GB: the CPU alone");
    }

    /// Gemma 4 E2B/E4B: the last layers read earlier layers' caches, so a split must keep them
    /// (and those layers) on the last device. Fastest-first filling would give the fast coordinator
    /// most layers; the last stage takes back what it must hold.
    #[test]
    fn layers_that_must_stay_together_go_to_the_last_stage() {
        let mut m = model("14b");
        let nodes = vec![node("coord", 6.0, 100.0, 0.0, 1000.0, true), node("member", 12.0, 30.0, 1.0, 1000.0, false)];
        let free = plan_model(&m, 2048, &nodes);
        assert!(free.feasible && free.stages.len() == 2, "{:?}", free.notes);
        m.tail_layers = m.n_layers * 3 / 4;
        let p = plan_model(&m, 2048, &nodes);
        assert!(p.feasible, "{:?}", p.notes);
        let last = p.stages.last().unwrap();
        assert!(last.layer_end - last.layer_start >= m.tail_layers, "{:?}", p.stages);
        assert_eq!(p.stages.iter().map(|s| s.layer_end - s.layer_start).sum::<u32>(), m.n_layers);
        // A last device too small for the block: never split that way.
        let small = vec![node("coord", 12.0, 100.0, 0.0, 1000.0, true), node("member", 2.0, 30.0, 1.0, 1000.0, false)];
        let p = plan_model(&m, 2048, &small);
        assert!(!p.feasible || p.stages.len() == 1 || p.stages.last().unwrap().layer_end - p.stages.last().unwrap().layer_start >= m.tail_layers, "{:?}", p.stages);
    }

    /// Qwen3-VL with pictures: the coordinator (which has the pictures) runs the first layers
    /// even when a faster device could hold them, joining the layout if needed.
    #[test]
    fn the_coordinator_keeps_the_first_layers_when_asked() {
        let mut m = model("14b");
        let nodes = vec![node("coord", 6.0, 20.0, 0.0, 1000.0, true), node("member", 12.0, 100.0, 1.0, 1000.0, false)];
        m.head_layers = 3;
        let p = plan_model(&m, 2048, &nodes);
        assert!(p.feasible, "{:?}", p.notes);
        let first = &p.stages[0];
        assert!(first.node.0 == "coord" && first.layer_start == 0 && first.layer_end >= 3, "{:?}", p.stages);
        assert_eq!(p.stages.iter().map(|s| s.layer_end - s.layer_start).sum::<u32>(), m.n_layers);
        // No room on the coordinator: the layout stands without it.
        let tiny = vec![node("coord", 0.01, 20.0, 0.0, 1000.0, true), node("member", 12.0, 100.0, 1.0, 1000.0, false)];
        let p = plan_model(&m, 2048, &tiny);
        assert!(p.feasible && p.stages.iter().all(|s| s.node.0 != "coord" || s.layer_end > s.layer_start), "{:?}", p.stages);
    }

    /// plan_nodes offers a measured GPU as its own option, sized by the GPU's memory (dedicated),
    /// or for an integrated one by RAM but never more than its driver allows; a device without one
    /// is offered once.
    #[test]
    fn measured_gpus_become_planner_options() {
        let accel = |unified| AccelBench { device: "Vulkan0".into(), name: "GPU".into(), mem_total_bytes: 4 << 30, mem_free_bytes: 4 << 30, unified };
        let big_igpu = AccelBench { device: "Vulkan0".into(), name: "iGPU".into(), mem_total_bytes: 64 << 30, mem_free_bytes: 64 << 30, unified: true };
        let unknown_igpu = AccelBench { device: "Vulkan0".into(), name: "iGPU".into(), mem_total_bytes: 0, mem_free_bytes: 0, unified: true };
        let report = |id: &str, a: Option<AccelBench>| {
            let mut info = crate::probe::probe_node(NodeId(id.into()));
            info.ram_total_bytes = 16 << 30;
            info.ram_available_bytes = 12 << 30;
            let bench = BenchReport { cpu_gflops_1t: 10.0, cpu_gflops_mt: 40.0, mem_bw_gbps: 30.0, disk_read_mbps: None, disk_write_mbps: None, accel_mem_bw_gbps: a.as_ref().map(|_| 110.0), accel_tflops: a.as_ref().map(|_| 2.0), took_ms: 1, measured_at_unix: 0, build: "release".into(), accel: a };
            let mut policy = Policy::default_for(info.class);
            policy.participation = Participation::Full;
            policy.max_ram_fraction = 0.9;
            NodeReport { policy, info, bench: Some(bench), link: None }
        };
        let nodes = plan_nodes(&[report("plain", None), report("dgpu", Some(accel(false))), report("igpu", Some(accel(true))), report("big", Some(big_igpu)), report("unknown", Some(unknown_igpu))], None);
        let of = |id: &str| nodes.iter().filter(|n| n.id.0 == id).collect::<Vec<_>>();
        assert_eq!(of("plain").len(), 1);
        let d = of("dgpu");
        assert_eq!(d.len(), 2);
        let (g, c) = (d.iter().find(|n| n.accel_device.is_some()).unwrap(), d.iter().find(|n| n.accel_device.is_none()).unwrap());
        assert_eq!(g.mem_bw_gbps, 110.0);
        assert!(g.mem_budget_bytes < c.mem_budget_bytes && g.mem_budget_bytes < (4u64 << 30) as f64, "dedicated: the GPU's 4 GB, not RAM");
        let i = of("igpu");
        let (g, c) = (i.iter().find(|n| n.accel_device.is_some()).unwrap(), i.iter().find(|n| n.accel_device.is_none()).unwrap());
        assert!(g.mem_budget_bytes < c.mem_budget_bytes && g.mem_budget_bytes < (4u64 << 30) as f64, "integrated: no more than its driver allows (4 GB), though RAM has 12");
        let b = of("big");
        assert_eq!(b[0].mem_budget_bytes, b[1].mem_budget_bytes, "a driver allowing more than RAM: the RAM budget");
        let u = of("unknown");
        assert_eq!(u[0].mem_budget_bytes, u[1].mem_budget_bytes, "no size reported: the RAM budget");
    }

    #[test]
    fn small_model_stays_on_one_node() {
        let nodes = vec![node("a", 24.0, 60.0, 0.0, 1000.0, true), node("b", 24.0, 60.0, 1.0, 1000.0, false)];
        let p = plan_model(&model("8b"), 8192, &nodes);
        assert!(p.feasible);
        assert_eq!(p.stages.len(), 1);
    }

    #[test]
    fn big_model_needs_the_swarm() {
        // 70B at Q4 is ~42 GB of weights: no single 32 GB budget holds it, two do.
        let nodes = vec![node("a", 32.0, 60.0, 0.0, 1000.0, true), node("b", 32.0, 60.0, 1.0, 1000.0, false)];
        let m = model("70b");
        let p = plan_model(&m, 4096, &nodes);
        assert!(p.feasible);
        assert_eq!(p.stages.len(), 2);
        let layers: u32 = p.stages.iter().map(|s| s.layer_end - s.layer_start).sum();
        assert_eq!(layers, m.n_layers);
        assert_eq!(p.stages[0].layer_start, 0);
        assert_eq!(p.stages[1].layer_start, p.stages[0].layer_end);
    }

    #[test]
    fn infeasible_reports_the_shortfall() {
        let nodes = vec![node("a", 8.0, 40.0, 0.0, 1000.0, true)];
        let p = plan_model(&model("70b"), 4096, &nodes);
        assert!(!p.feasible);
        assert!(p.notes.iter().any(|n| n.contains("needs")));
    }

    #[test]
    fn slow_network_is_the_bottleneck() {
        // Very fast memory (GPU-class) makes the weight reads cheap, so a slow link dominates.
        let nodes = vec![node("a", 32.0, 2000.0, 0.0, 1000.0, true), node("b", 32.0, 2000.0, 40.0, 20.0, false)];
        let p = plan_model(&model("70b"), 4096, &nodes);
        assert!(p.feasible);
        assert_eq!(p.bottleneck, "network");
    }

    #[test]
    fn more_bandwidth_means_faster_decode() {
        let slow = vec![node("a", 64.0, 30.0, 0.0, 1000.0, true)];
        let fast = vec![node("a", 64.0, 90.0, 0.0, 1000.0, true)];
        let m = model("32b");
        assert!(plan_model(&m, 4096, &fast).decode_tok_s > plan_model(&m, 4096, &slow).decode_tok_s);
    }

    #[test]
    fn recommend_picks_largest_that_meets_target() {
        let nodes = vec![node("a", 32.0, 60.0, 0.0, 1000.0, true), node("b", 32.0, 60.0, 1.0, 1000.0, false)];
        let models = catalog(Quant::Q4);
        let (plans, pick) = recommend(&models, 4096, &nodes, 1.0);
        let pick = pick.expect("something should fit");
        assert!(plans[pick].feasible);
        assert!(plans[pick].decode_tok_s >= 1.0);
        // Nothing larger that also qualifies.
        assert!(plans.iter().all(|p| !(p.feasible && p.decode_tok_s >= 1.0 && p.params_b > plans[pick].params_b)));
    }

    #[test]
    fn ring_beats_hub_when_the_network_matters() {
        // 70B needs all three 16 GiB budgets. The ring pays 3 one-way hops, the hub 4.
        let nodes = vec![
            node("a", 16.0, 2000.0, 0.0, 1000.0, true),
            node("b", 16.0, 2000.0, 4.0, 1000.0, false),
            node("c", 16.0, 2000.0, 4.0, 1000.0, false),
        ];
        let m = model("70b");
        let ring = plan_model_with(&m, 4096, &nodes, Topology::Ring);
        let hub = plan_model_with(&m, 4096, &nodes, Topology::Hub);
        assert!(ring.feasible && hub.feasible);
        assert_eq!(ring.stages.len(), 3);
        assert!(ring.decode_tok_s > hub.decode_tok_s, "ring {} hub {}", ring.decode_tok_s, hub.decode_tok_s);
    }

    #[test]
    fn single_stage_has_no_network_cost_in_either_topology() {
        let nodes = vec![node("a", 64.0, 80.0, 0.0, 1000.0, true)];
        let m = model("14b");
        let ring = plan_model_with(&m, 4096, &nodes, Topology::Ring);
        let hub = plan_model_with(&m, 4096, &nodes, Topology::Hub);
        assert!((ring.decode_tok_s - hub.decode_tok_s).abs() < 1e-9);
    }

    #[test]
    fn ring_plans_say_how_hops_were_estimated() {
        let nodes = vec![node("a", 32.0, 60.0, 0.0, 1000.0, true), node("b", 32.0, 60.0, 1.0, 1000.0, false)];
        let p = plan_model(&model("70b"), 4096, &nodes);
        assert!(p.notes.iter().any(|n| n.contains("pairwise")));
    }

    #[test]
    fn kv_cache_grows_with_context() {
        let m = model("8b");
        assert!(m.kv_bytes(32768) > m.kv_bytes(4096) * 7.9);
    }
}
