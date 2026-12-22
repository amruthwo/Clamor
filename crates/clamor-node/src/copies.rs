//! Copies of a model: when a model fits one device, the other devices with room run a copy of
//! it too, and each request goes to the copy that will answer it soonest (`pick`). Copies come
//! and go with the devices: this keeps adding one at a time while there is room, and drops a copy
//! that failed (its device left, say) without failing the model. The same round stops the
//! stages of any failed model (`pipeline::stop_failed`).
use crate::coordinator::{Shared, Swarm};
use crate::pipeline::{self, Pipeline, PipelineRequest, StageSpec};
use clamor_proto::{ActDType, NodeId, NodeState, Participation, SamplingParams};
use std::time::{Duration, Instant};

/// How often copies are looked after.
const EVERY: Duration = Duration::from_secs(10);
/// After a copy could not start on a device (or was stopped by hand), leave that device alone.
pub const BACKOFF: Duration = Duration::from_secs(600);

/// A model being copied: what a copy of it is started with.
#[derive(Clone, Debug)]
pub struct CopyGroup {
    pub model: String,
    pub n_ctx: u32,
    pub n_layer: u32,
    pub act_dtype: ActDType,
    pub sampling: SamplingParams,
    /// Copies at most, counting the first (None: as many as fit).
    pub max: Option<u32>,
}

/// The copy of `group` to send a request to: among those that can take one now, the one with
/// the best expected speed for it (its speed over the requests it already has, plus this one).
/// The fastest copy wins until it is busy enough that a slower idle one would answer sooner.
pub fn pick<'a>(sw: &'a Swarm, group: u32) -> Option<&'a Pipeline> {
    sw.pipelines
        .iter()
        .filter(|p| p.group == group && p.can_take(sw))
        .map(|p| {
            let busy = p.head.as_ref().map(|h| h.active()).unwrap_or(0) as f64;
            let speed = if p.speed_hint > 0.0 { p.speed_hint } else { 1.0 };
            (p, speed / (busy + 1.0))
        })
        // Equal: the older copy (the first one started).
        .max_by(|(a, x), (b, y)| x.total_cmp(y).then(b.epoch.cmp(&a.epoch)))
        .map(|(p, _)| p)
}

pub async fn manage(shared: Shared) {
    // Test hook: look after copies more often.
    let every = std::env::var("CLAMOR_TEST_COPIES_EVERY_MS").ok().and_then(|v| v.parse().ok()).map(Duration::from_millis).unwrap_or(EVERY);
    loop {
        tokio::time::sleep(every).await;
        // A model that failed because of one device: start it again without that device.
        let retry = choose_retry(&mut shared.lock().unwrap());
        if let Some((old, req, note)) = retry {
            println!("{note}");
            let r = pipeline::start(&shared, req).await;
            let mut sw = shared.lock().unwrap();
            match r {
                Ok(()) => {
                    // The new one replaces the failed one (and any copies it had).
                    let (gone, keep): (Vec<_>, Vec<_>) = std::mem::take(&mut sw.pipelines).into_iter().partition(|p| p.group == old);
                    sw.pipelines = keep;
                    sw.copy_groups.remove(&old);
                    for p in gone {
                        pipeline::release(&mut sw, p);
                    }
                    if let Some(p) = sw.pipelines.last_mut() {
                        p.note = Some(note);
                    }
                }
                Err(e) => {
                    println!("could not start it again: {e:#}");
                    if let Some(p) = sw.pipelines.iter_mut().find(|p| p.epoch == old) {
                        p.note = Some(format!("Tried to start it again without that device, but: {e:#}"));
                    }
                }
            }
            continue;
        }
        let todo = tidy_and_choose(&mut shared.lock().unwrap());
        if let Some((group, node, req)) = todo {
            let model = req.model.clone();
            println!("starting a copy of {model} on {node}");
            if let Err(e) = pipeline::start(&shared, req).await {
                println!("no copy of {model} on {node}: {e:#}");
            }
            let _ = group;
        }
    }
}

/// Starts again at most this many times in a row.
const MAX_RETRIES: u32 = 2;

/// A failed model to start again: one the planner laid out, failed by a device (it left, stopped
/// answering, could not load) other than the coordinator. Without that device, and once.
fn choose_retry(sw: &mut Swarm) -> Option<(u32, PipelineRequest, String)> {
    let coordinator = sw.coordinator.clone();
    let names = sw.auth.profile.device_names.clone();
    // Groups with a copy still answering: the copies carry on (tidy drops the failed one).
    let healthy: Vec<u32> = sw.pipelines.iter().filter(|p| p.failure().is_none()).map(|p| p.group).collect();
    let p = sw.pipelines.iter_mut().find(|p| {
        !healthy.contains(&p.group) &&
        p.group == p.epoch
            && p.failure().is_some()
            && p.failure_is_cause
            && !p.retried
            && p.request.as_ref().is_some_and(|r| r.stages.is_none() && r.attempt < MAX_RETRIES)
            && p.blamed.as_ref().is_some_and(|(n, _)| *n != coordinator)
    })?;
    p.retried = true;
    let (node, why) = p.blamed.clone()?;
    let mut req = p.request.clone()?;
    req.exclude.push(node.0.clone());
    req.attempt += 1;
    req.add = true;
    req.group = None;
    let name = names.get(&node.0).cloned().unwrap_or_else(|| node.0.clone());
    Some((p.epoch, req, format!("Started again without {name}: {why}")))
}

/// Drop failed copies (while another copy runs) and models no longer running; then choose the
/// next copy to start, if any: one at a time, on the fastest device with room.
fn tidy_and_choose(sw: &mut Swarm) -> Option<(u32, NodeId, PipelineRequest)> {
    pipeline::stop_failed(sw);
    let groups: Vec<u32> = sw.copy_groups.keys().copied().collect();
    for g in &groups {
        let healthy = sw.pipelines.iter().any(|p| p.group == *g && p.failure().is_none());
        if !sw.pipelines.iter().any(|p| p.group == *g) {
            sw.copy_groups.remove(g);
            continue;
        }
        if healthy {
            let (failed, keep): (Vec<_>, Vec<_>) = std::mem::take(&mut sw.pipelines).into_iter().partition(|p| p.group == *g && p.failure().is_some());
            sw.pipelines = keep;
            for p in failed {
                println!("dropping a copy of {} that stopped: {}", p.model, p.failure().unwrap_or_default());
                pipeline::release(sw, p);
            }
        }
    }
    let now = Instant::now();
    sw.copy_backoff.retain(|_, t| now.duration_since(*t) < BACKOFF);
    for g in groups {
        let Some(cg) = sw.copy_groups.get(&g).cloned() else { continue };
        let members: Vec<&Pipeline> = sw.pipelines.iter().filter(|p| p.group == g).collect();
        // One at a time: not while a copy is still starting (or the model is not running yet).
        if members.iter().any(|p| !p.ready() && p.failure().is_none()) || !members.iter().any(|p| p.ready()) {
            continue;
        }
        if cg.max.is_some_and(|m| members.len() as u32 >= m) {
            continue;
        }
        // Devices already running a whole copy.
        let busy: Vec<NodeId> = members.iter().flat_map(|p| &p.stages).filter(|s| s.layer_end > s.layer_start).map(|s| s.node.clone()).collect();
        let mut candidates: Vec<(NodeId, f64)> = sw
            .nodes
            .iter()
            .filter(|(id, e)| {
                matches!(e.state, NodeState::Ready | NodeState::Busy)
                    && e.paused.is_none()
                    && !matches!(e.report.policy.participation, Participation::Paused | Participation::Draining)
                    && (e.tx.is_some() || **id == sw.coordinator)
                    && e.report.bench.is_some()
                    && !busy.contains(id)
                    && !sw.copy_backoff.contains_key(&(g, (*id).clone()))
                    && pipeline::has_room_for_another(sw, id)
            })
            .map(|(id, e)| {
                let b = e.report.bench.as_ref().unwrap();
                (id.clone(), b.accel_mem_bw_gbps.unwrap_or(0.0).max(b.mem_bw_gbps))
            })
            .collect();
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
        let Some((node, _)) = candidates.into_iter().next() else { continue };
        // Tried now: if it does not fit, not again for a while (a success is a copy, busy above).
        sw.copy_backoff.insert((g, node.clone()), now);
        let req = PipelineRequest {
            model: cg.model.clone(),
            ctx: Some(cg.n_ctx),
            act_dtype: Some(cg.act_dtype),
            stages: Some(vec![StageSpec { node: node.0.clone(), layers: [0, cg.n_layer], device: None }]),
            sampling: cg.sampling,
            ignore_limits: false,
            add: true,
            group: Some(g),
            copies: None,
            exclude: Vec::new(),
            attempt: 0,
            draft: Some(false),
            threads: Default::default(),
            plain: false,
        };
        return Some((g, node, req));
    }
    None
}
