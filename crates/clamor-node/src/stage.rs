//! Running one pipeline stage on this machine: shared by members (on `ShardAssign`) and by the
//! coordinator, which always hosts stage 0 so it owns the request table behind the API.

use anyhow::{anyhow, bail, Context, Result};
use clamor_engine_ggml::{list_devices, DeviceKind, ExecutorOptions, GgmlExecutor, Sampling, StageOptions};
use clamor_proto::{ActDType, SamplingParams};
use clamor_transport::frame::DType;
use clamor_transport::frame::Acts;
use clamor_transport::stage::{run_stage, HeadHandle, StageConfig, StageExecutor, StageInput, StageOutput};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use tokio::net::{lookup_host, TcpListener};
use tokio::task::{AbortHandle, JoinHandle};

/// Where models live and which compute device stages run on.
#[derive(Clone, Debug)]
pub struct EngineConfig {
    pub models_dir: PathBuf,
    /// `cpu`, a ggml device name such as `Vulkan0`, or a device index.
    pub device: String,
    /// CPU threads per stage; 0 picks the performance cores.
    pub threads: usize,
    /// Where layer slices fetched from other nodes are kept.
    pub cache_dir: PathBuf,
    /// Signs requests for slices from other devices (this device's key in the swarm; set once
    /// it has joined).
    pub share_key: Option<ed25519_dalek::SigningKey>,
    /// The swarm this device works for (slices in the cache are recorded against it).
    pub swarm_id: Option<String>,
    /// Size cap of the slice cache, bytes.
    pub cache_max: u64,
    /// This process's TLS certificate, for encrypted data links.
    pub tls: Option<std::sync::Arc<clamor_transport::tls::Identity>>,
}

impl EngineConfig {
    /// `--device auto` (the default): the CPU, or the GPU the swarm's plan names for a stage.
    pub fn is_auto(&self) -> bool {
        self.device.trim().eq_ignore_ascii_case("auto")
    }

    /// `--device cpu`: never a GPU (not even measured).
    pub fn cpu_only(&self) -> bool {
        self.device.trim().eq_ignore_ascii_case("cpu")
    }

    /// Check `--device` at startup. `cpu` needs no check, and skipping it matters: enumerating
    /// devices initialises every GPU backend, and Metal compiles its shaders on first use
    /// (21 s on a CI Mac), which would delay the coordinator's portal for nothing.
    pub fn validate(&self) -> Result<()> {
        if self.cpu_only() || self.is_auto() {
            return Ok(());
        }
        self.device_index().map(|_| ())
    }

    pub fn device_index(&self) -> Result<usize> {
        let d = self.device.trim();
        // The CPU without starting any GPU backend (see CPU_DEVICE).
        if d.eq_ignore_ascii_case("cpu") || d.eq_ignore_ascii_case("auto") {
            return Ok(clamor_engine_ggml::CPU_DEVICE);
        }
        let devs = list_devices();
        let found = if d.eq_ignore_ascii_case("cpu") || d.eq_ignore_ascii_case("auto") {
            devs.iter().find(|x| x.kind == DeviceKind::Cpu)
        } else if let Ok(i) = d.parse::<usize>() {
            devs.iter().find(|x| x.index == i)
        } else {
            devs.iter().find(|x| x.name.eq_ignore_ascii_case(d))
        };
        let names: Vec<String> = devs.iter().map(|x| format!("{} ({})", x.name, x.index)).collect();
        found.map(|x| x.index).ok_or_else(|| anyhow!("no device {d:?}; this build has: {}", names.join(", ")))
    }
}

/// A model is named by its bare file name inside the models directory. Anything that could
/// point elsewhere (separators, `..`, absolute paths) is refused, so a coordinator cannot make a
/// member open arbitrary files.
/// Model names are bare `.gguf` file names, never paths.
pub fn validate_model_name(name: &str) -> Result<()> {
    let ok = !name.is_empty()
        && name != "."
        && name != ".."
        && !name.contains(['/', '\\', '\0'])
        && !name.starts_with('.')
        && name.ends_with(".gguf");
    if !ok {
        bail!("model must be a plain .gguf file name, got {name:?}");
    }
    Ok(())
}

pub fn resolve_model(dir: &Path, name: &str) -> Result<PathBuf> {
    validate_model_name(name)?;
    let p = dir.join(name);
    if !p.is_file() {
        bail!("model {name} not found in {}", dir.display());
    }
    Ok(p)
}

/// Everything a stage needs; built from `ShardAssign` (members) or the pipeline plan (coordinator).
#[derive(Clone, Debug)]
pub struct Assignment {
    pub model: String,
    pub epoch: u32,
    pub session: u64,
    pub stage_index: u32,
    pub stage_count: u32,
    pub layer_start: u32,
    pub layer_end: u32,
    pub listen_port: u16,
    pub downstream: String,
    pub act_dtype: ActDType,
    pub n_ctx: u32,
    pub embed: bool,
    pub sampling: SamplingParams,
    /// Fetch this stage's slice from here (`http://host:port`) instead of a local file.
    pub source: Option<String>,
    pub model_id: Option<String>,
    /// Most requests in flight at once (sized by the coordinator to fit memory).
    pub max_requests: Option<u32>,
    /// Expected memory use; refused if it does not fit this device's budget.
    pub need_bytes: Option<u64>,
    /// Neighbours' TLS certificate fingerprints (hex).
    pub upstream_tls: Option<String>,
    pub downstream_tls: Option<String>,
    /// The GPU the plan puts this stage on (an engine device name); None: the CPU.
    pub device: Option<String>,
    /// This device's policy (RAM and CPU shares). Not sent: each node knows its own.
    pub policy: clamor_proto::Policy,
    /// Speculative decoding (the coordinator's head stage only): a small model of the same
    /// family that guesses words ahead, loaded next to this stage.
    pub draft: Option<std::path::PathBuf>,
    /// Compute threads asked for by the coordinator (Molt), within the owner's share.
    pub threads: Option<u32>,
}

pub struct Started {
    /// Present on stage 0.
    pub head: Option<HeadHandle>,
    /// The loaded engine, which other rings (private chats) can use part of.
    pub exec: ComputeThread,
    pub abort: AbortHandle,
    /// Ends when the stage stops; `Err` says why.
    pub task: JoinHandle<Result<()>>,
    pub load_ms: u64,
    /// The file its layers were loaded from (kept when the device clears its stored parts).
    pub path: std::path::PathBuf,
    /// Its head guesses words with a draft model (speculative decoding).
    pub drafting: bool,
    /// Whether its ring links are up, and why the last try to reach the next stage failed.
    pub stats: std::sync::Arc<clamor_transport::stage::StageStats>,
}

/// Load this stage's layers, bind its data port and join the ring. Returns once loaded; the
/// links to the neighbours come up in the background as they start too.
pub async fn start(cfg: &EngineConfig, a: &Assignment, progress: impl FnMut(u64, u64) + Send + 'static) -> Result<Started> {
    // The GPU the plan chose, if this node leaves the choice to the plan (`--device auto`) and
    // that GPU has room for the stage in its own memory; otherwise the CPU (and RAM) below.
    let mut gpu: Option<(usize, String)> = None;
    if let (true, Some(want)) = (cfg.is_auto(), a.device.clone()) {
        let found = tokio::task::spawn_blocking(move || list_devices().into_iter().find(|d| d.name.eq_ignore_ascii_case(&want))).await?;
        match found {
            None => println!("the plan names GPU {:?}, which this build does not have: using the CPU", a.device.as_deref().unwrap_or("")),
            // Integrated graphics share system RAM: the RAM check below applies.
            Some(d) if crate::gpu::is_unified(&d) => gpu = Some((d.index, d.description)),
            Some(d) => {
                let budget = clamor_muster::plan::ram_budget(a.policy.max_ram_fraction, d.memory_free, d.memory_total);
                match a.need_bytes {
                    Some(need) if need > budget => println!(
                        "{} has {:.1} GB free for this stage, which needs {:.1} GB: using the CPU",
                        d.description,
                        budget as f64 / 1e9,
                        need as f64 / 1e9
                    ),
                    _ => gpu = Some((d.index, d.description)),
                }
            }
        }
    }
    let on_dedicated_gpu = gpu.is_some() && a.device.is_some() && {
        let want = a.device.clone().unwrap_or_default();
        tokio::task::spawn_blocking(move || list_devices().into_iter().any(|d| d.name.eq_ignore_ascii_case(&want) && !crate::gpu::is_unified(&d))).await?
    };
    // Check memory before downloading or loading anything: swapping would freeze the machine.
    // (A stage on a dedicated GPU was checked against the GPU's memory above.)
    if let Some(need) = a.need_bytes.filter(|_| !on_dedicated_gpu) {
        let load = tokio::task::spawn_blocking(|| clamor_muster::probe::LoadSampler::new().sample_load()).await?;
        let budget = crate::neighbour::ram_budget(&a.policy, load.ram_available, load.ram_total);
        if need > budget {
            bail!(
                "not enough memory: this stage needs {:.1} GB, and this device may use {:.1} GB right now ({}% of its {:.1} GB, keeping {} MB free)",
                need as f64 / 1e9,
                budget as f64 / 1e9,
                (a.policy.max_ram_fraction * 100.0).round(),
                load.ram_total as f64 / 1e9,
                crate::neighbour::RAM_MARGIN >> 20
            );
        }
    }
    let path = match (&a.source, &a.model_id) {
        // No local copy: fetch just this stage's slice (or reuse it from the cache).
        (Some(src), Some(id)) => {
            validate_model_name(&a.model)?;
            let layers = a.layer_start..a.layer_end;
            // A stored slice holding these layers (from another layout) will do: no download.
            if let Some(have) = crate::share::covering_slice(&cfg.cache_dir, id, &a.model, layers.clone(), a.embed) {
                println!("  using layers {}..{} from {}", layers.start, layers.end, have.display());
                crate::cache::used(&cfg.cache_dir, &have, cfg.swarm_id.as_deref());
                have
            } else {
                let dest = crate::share::cached_slice_path(&cfg.cache_dir, id, &a.model, layers.clone(), a.embed);
                // Stops the download when this stage is released (the model stopped or failed):
                // the download runs on its own thread, which aborting this task does not end.
                let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
                let _stop_on_drop = StopOnDrop(stop.clone());
                let (src, id2, name, l, embed, key, d) = (src.clone(), id.clone(), a.model.clone(), layers.clone(), a.embed, cfg.share_key.clone(), dest.clone());
                tokio::task::spawn_blocking(move || crate::share::fetch_slice(&src, &name, &id2, l, embed, key.as_ref(), &d, &stop, progress))
                    .await?
                    .with_context(|| format!("fetching layers {}..{} of {} from {}", a.layer_start, a.layer_end, a.model, a.source.as_deref().unwrap_or("")))?;
                crate::cache::used(&cfg.cache_dir, &dest, cfg.swarm_id.as_deref());
                // Smaller slices this one contains are not needed any more.
                for old in crate::share::covered_slices(&cfg.cache_dir, id, &a.model, layers, a.embed) {
                    if crate::cache::forget(&cfg.cache_dir, &old) {
                        println!("  removed {} (this slice holds its layers)", old.display());
                    }
                }
                crate::cache::enforce_cap(&cfg.cache_dir, cfg.cache_max, &dest);
                dest
            }
        }
        _ => resolve_model(&cfg.models_dir, &a.model)?,
    };
    let loaded_from = path.clone();
    let mut opts = ExecutorOptions {
        stage: StageOptions {
            device: 0,
            n_ctx: a.n_ctx,
            n_threads: stage_threads(&a.policy, cfg.threads, a.threads),
            embed: Some(a.embed),
            // Half the memory of f32, so long contexts fit (within ~0.1% of exact; same tokens).
            kv_type: clamor_engine_ggml::KvType::F16,
            ..Default::default()
        },
        wire: match a.act_dtype {
            ActDType::F16 => DType::F16,
            ActDType::I8 => DType::I8,
        },
        sampling: Sampling { temperature: a.sampling.temperature, top_k: a.sampling.top_k, seed: a.sampling.seed, ..Default::default() },
        eos: None,
    };
    let (layers, p) = (a.layer_start..a.layer_end, path.display().to_string());
    // Test hook: a slow download or load (a phone fetching gigabytes over Wi-Fi).
    if let Some(secs) = std::env::var("CLAMOR_TEST_LOAD_DELAY_SECS").ok().and_then(|v| v.parse::<u64>().ok()) {
        tokio::time::sleep(Duration::from_secs(secs)).await;
    }
    let t0 = Instant::now();
    let cfg2 = cfg.clone();
    // Looking up the device starts every compiled-in GPU backend, which can be slow (Metal
    // compiles its shaders on first use). Keep it on the blocking pool, next to the load.
    let low = a.policy.low_priority;
    opts.stage.low_priority = low;
    let (need, policy) = (a.need_bytes, a.policy.clone());
    let draft_device = gpu.as_ref().map(|g| g.0);
    let draft_threads = opts.stage.n_threads;
    let exec = ComputeThread::spawn(low, move || -> Result<GgmlExecutor> {
        // On the plan's GPU when it has room; if loading there fails (a driver that cannot run
        // one of the model's operations, say), on the CPU instead of failing the model.
        if let Some((index, name)) = &gpu {
            let mut o = opts.clone();
            o.stage.device = *index;
            // A driver that crashes takes Clamor with it: the marker stays, and this device stops
            // offering that GPU (see crashed_gpu) until the muster is run again.
            let marker = gpu_marker(&cfg2.cache_dir);
            let _ = std::fs::create_dir_all(&cfg2.cache_dir);
            let _ = std::fs::write(&marker, name);
            // Loaded, then one full-size batch through it (warm_up): a GPU without room for the
            // stage's working memory fails (or crashes) now, under the marker, not on the first
            // request.
            let loaded = GgmlExecutor::load(&p, layers.clone(), o).and_then(|mut e| e.warm_up().map(|_| e));
            let _ = std::fs::remove_file(&marker);
            match loaded {
                Ok(e) => {
                    println!("running layers {}..{} on {name}", layers.start, layers.end);
                    return Ok(e);
                }
                Err(e) => println!("could not run on {name} ({e}): using the CPU"),
            }
            // Checked against the GPU's memory only so far: the CPU needs room in RAM.
            if let (true, Some(need)) = (on_dedicated_gpu, need) {
                let load = clamor_muster::probe::LoadSampler::new().sample_load();
                let budget = crate::neighbour::ram_budget(&policy, load.ram_available, load.ram_total);
                if need > budget {
                    bail!("the GPU could not run this stage, and the CPU has {:.1} GB for it but it needs {:.1} GB", budget as f64 / 1e9, need as f64 / 1e9);
                }
            }
        }
        opts.stage.device = cfg2.device_index()?;
        Ok(GgmlExecutor::load(&p, layers, opts)?)
    })
    .await
    .with_context(|| format!("loading layers {}..{} of {}", a.layer_start, a.layer_end, a.model))?;
    let mut exec = exec;
    // Test hook: a slow device (so Molt has something to find), this long per layer per word.
    if let Some(ms) = std::env::var("CLAMOR_TEST_SLOW_MS_PER_LAYER").ok().and_then(|v| v.parse::<u64>().ok()) {
        exec.slow = Some(Duration::from_millis(ms * (a.layer_end - a.layer_start) as u64));
    }
    let load_ms = t0.elapsed().as_millis() as u64;

    // Test hook: listen somewhere else, so the previous stage cannot reach this one (a firewall).
    let port = a.listen_port + std::env::var("CLAMOR_TEST_LISTEN_OFFSET").ok().and_then(|v| v.parse::<u16>().ok()).unwrap_or(0);
    let listener = bind_data_port(port).await?;
    let downstream = if a.stage_count == 1 {
        None
    } else {
        Some(lookup_host(&a.downstream).await?.next().ok_or_else(|| anyhow!("cannot resolve {}", a.downstream))?)
    };
    let stage_cfg = StageConfig {
        stage_index: a.stage_index,
        stage_count: a.stage_count,
        epoch: a.epoch,
        session: a.session,
        downstream,
        window: a.max_requests.unwrap_or(8).clamp(1, 64),
        // Neighbours may still be downloading and loading their layers, which can take a long
        // time on a slow network: keep trying. Stopping the model ends the wait, and the
        // coordinator gives up (RING_CONNECT_GRACE) once every stage has loaded.
        connect_timeout: RING_CONNECT_PATIENCE,
        stall_timeout: clamor_transport::stage::DEFAULT_STALL_TIMEOUT,
        tls: link_tls(cfg, a)?,
    };
    // The head's guesser, when the coordinator chose one: on the same device as this stage.
    let draft = match a.draft.clone().filter(|_| a.stage_index == 0) {
        Some(path) => {
            let (cfgd, n_ctx) = (cfg.clone(), a.n_ctx);
            let loaded = tokio::task::spawn_blocking(move || -> Result<clamor_engine_ggml::ModelDrafter> {
                let p = path.display().to_string();
                let n_layer = clamor_engine_ggml::LlamaHparams::from_gguf(&clamor_engine_ggml::GgufFile::open(&p).map_err(|e| anyhow!("{e}"))?).map_err(|e| anyhow!("{e}"))?.n_layer;
                let device = match draft_device {
                    Some(i) => i,
                    None => cfgd.device_index()?,
                };
                let o = ExecutorOptions { stage: StageOptions { device, n_ctx, n_threads: draft_threads, embed: Some(true), kv_type: clamor_engine_ggml::KvType::F16, ..Default::default() }, wire: DType::F16, sampling: Sampling::default(), eos: None };
                Ok(clamor_engine_ggml::ModelDrafter::new(GgmlExecutor::load(&p, 0..n_layer, o)?))
            })
            .await;
            match loaded {
                Ok(Ok(d)) => Some(clamor_transport::stage::DraftConfig { drafter: Box::new(d), guesses: DRAFT_GUESSES, n_ctx: a.n_ctx, paced: true }),
                Ok(Err(e)) => {
                    println!("no draft model: {e:#}");
                    None
                }
                Err(e) => {
                    println!("no draft model: {e}");
                    None
                }
            }
        }
        None => None,
    };
    let drafting = draft.is_some();
    let h = clamor_transport::stage::run_stage_with(stage_cfg, listener, exec.clone(), draft);
    Ok(Started { head: h.head, exec, abort: h.task.abort_handle(), task: h.task, load_ms, stats: h.stats, path: loaded_from, drafting })
}

/// Words a draft model guesses per trip round the ring.
pub const DRAFT_GUESSES: usize = 4;

/// How long a private chat's ring waits for its devices to reach each other (the asker's device
/// may be downloading its two ends of the model; there is no coordinator watchdog for it).
pub const PRIVATE_CONNECT_PATIENCE: Duration = Duration::from_secs(30 * 60);

/// How long a loaded stage keeps trying to reach the next one.
pub const RING_CONNECT_PATIENCE: Duration = Duration::from_secs(12 * 3600);

/// Written while layers load onto a GPU and removed after: still there later means the GPU's
/// driver crashed Clamor while loading (the Spectre's GTX 1050 Ti looked like it did).
pub fn gpu_marker(cache_dir: &std::path::Path) -> std::path::PathBuf {
    cache_dir.join("gpu-loading.txt")
}

/// The GPU that crashed Clamor while loading a model, if one did: not offered for planning
/// until the muster runs again (`forgive_gpu`), say after a driver update.
pub fn crashed_gpu(cache_dir: &std::path::Path) -> Option<String> {
    std::fs::read_to_string(gpu_marker(cache_dir)).ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

/// Try the GPU again (the muster is run by hand).
pub fn forgive_gpu(cache_dir: &std::path::Path) {
    let _ = std::fs::remove_file(gpu_marker(cache_dir));
}

/// Sets the flag when dropped: a stopped stage's download ends too.
struct StopOnDrop(std::sync::Arc<std::sync::atomic::AtomicBool>);
impl Drop for StopOnDrop {
    fn drop(&mut self) {
        self.0.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

/// A stage's engine on its own thread, named `clamor-compute`. Loading and every forward pass
/// run there, so only this thread (and ggml's workers, which it creates) runs at low priority;
/// the async runtime that sends heartbeats and serves the API stays at normal priority. A new
/// thread per stage also means a priority change applies from the next pipeline, on every OS.
/// Dropping it (the stage stopped) ends the thread, which frees the model.
#[derive(Clone)]
pub struct ComputeThread {
    jobs: std::sync::mpsc::Sender<Job>,
    /// Test hook (CLAMOR_TEST_SLOW_MS_PER_LAYER): a slow device, this long per word.
    slow: Option<Duration>,
}

/// Listen on a stage's data port. A stage of this device's that just stopped (the model was
/// started again, say by Molt or after a failure) may still hold the port for a moment: wait for
/// it rather than failing the new start.
pub async fn bind_data_port(port: u16) -> Result<TcpListener> {
    let mut tries = 0;
    loop {
        match TcpListener::bind(("0.0.0.0", port)).await {
            Ok(l) => return Ok(l),
            Err(e) if e.kind() == std::io::ErrorKind::AddrInUse && tries < 40 => {
                tries += 1;
                tokio::time::sleep(Duration::from_millis(250)).await;
            }
            Err(e) => return Err(anyhow::Error::new(e).context(format!("binding data port {port}"))),
        }
    }
}

/// A stage's compute threads: what the coordinator asked for (Molt), never more than the owner's
/// processor share allows; else the share.
pub fn stage_threads(policy: &clamor_proto::Policy, explicit: usize, asked: Option<u32>) -> usize {
    let most = crate::neighbour::threads_for(policy, explicit, clamor_engine_ggml::default_threads());
    asked.map(|t| (t as usize).clamp(1, most)).unwrap_or(most)
}

enum Job {
    Forward { request: u64, pos: u32, input: OwnedInput, reply: std::sync::mpsc::SyncSender<Result<StageOutput>> },
    Part { request: u64, pos: u32, acts: Acts, layers: std::ops::Range<u32>, reply: std::sync::mpsc::SyncSender<Result<Acts>> },
    Release(u64),
    Params(u64, Vec<u8>),
    Inputs(u64, Vec<clamor_transport::stage::InputRows>, std::sync::mpsc::SyncSender<Result<()>>),
    Verify { request: u64, pos: u32, input: OwnedInput, guesses: Vec<u32>, reply: std::sync::mpsc::SyncSender<Result<Vec<(u32, bool)>>> },
}

/// An engine that can also run part of its layers for another ring.
pub trait PartRunner: StageExecutor {
    fn forward_part(&mut self, request: u64, pos: u32, acts: &Acts, layers: std::ops::Range<u32>) -> Result<Acts>;
}

impl PartRunner for GgmlExecutor {
    fn forward_part(&mut self, request: u64, pos: u32, acts: &Acts, layers: std::ops::Range<u32>) -> Result<Acts> {
        GgmlExecutor::forward_part(self, request, pos, acts, layers)
    }
}

enum OwnedInput {
    Tokens(Vec<u32>),
    Acts(Acts),
}

impl ComputeThread {
    pub async fn spawn<E: PartRunner>(low_priority: bool, load: impl FnOnce() -> Result<E> + Send + 'static) -> Result<Self> {
        let (jobs, rx) = std::sync::mpsc::channel::<Job>();
        let (loaded_tx, loaded_rx) = tokio::sync::oneshot::channel::<Result<()>>();
        std::thread::Builder::new()
            .name("clamor-compute".into())
            .spawn(move || {
                if low_priority {
                    if let Err(e) = crate::neighbour::lower_this_thread() {
                        eprintln!("{e} (computing at normal priority)");
                    }
                }
                let mut exec = match load() {
                    Ok(e) => {
                        let _ = loaded_tx.send(Ok(()));
                        e
                    }
                    Err(e) => {
                        let _ = loaded_tx.send(Err(e));
                        return;
                    }
                };
                while let Ok(job) = rx.recv() {
                    match job {
                        Job::Forward { request, pos, input, reply } => {
                            let input = match &input {
                                OwnedInput::Tokens(t) => StageInput::Tokens(t),
                                OwnedInput::Acts(a) => StageInput::Acts(a.clone()),
                            };
                            let _ = reply.send(exec.forward(request, pos, input));
                        }
                        Job::Part { request, pos, acts, layers, reply } => {
                            let _ = reply.send(exec.forward_part(request, pos, &acts, layers));
                        }
                        Job::Release(r) => exec.release(r),
                        Job::Params(r, p) => exec.set_params(r, &p),
                        Job::Inputs(r, rows, reply) => {
                            let _ = reply.send(exec.set_inputs(r, rows));
                        }
                        Job::Verify { request, pos, input, guesses, reply } => {
                            let input = match &input {
                                OwnedInput::Tokens(t) => StageInput::Tokens(t),
                                OwnedInput::Acts(a) => StageInput::Acts(a.clone()),
                            };
                            let _ = reply.send(exec.forward_verify(request, pos, input, &guesses));
                        }
                    }
                }
            })?;
        loaded_rx.await.map_err(|_| anyhow!("the compute thread stopped while loading"))??;
        Ok(Self { jobs, slow: None })
    }
}

impl StageExecutor for ComputeThread {
    fn forward(&mut self, request: u64, pos: u32, input: StageInput<'_>) -> Result<StageOutput> {
        let input = match input {
            StageInput::Tokens(t) => OwnedInput::Tokens(t.to_vec()),
            StageInput::Acts(a) => OwnedInput::Acts(a),
        };
        if let Some(d) = self.slow {
            std::thread::sleep(d);
        }
        let (reply, answer) = std::sync::mpsc::sync_channel(1);
        self.jobs.send(Job::Forward { request, pos, input, reply }).map_err(|_| anyhow!("the compute thread has stopped"))?;
        answer.recv().map_err(|_| anyhow!("the compute thread has stopped"))?
    }

    fn release(&mut self, request: u64) {
        let _ = self.jobs.send(Job::Release(request));
    }
    fn set_params(&mut self, request: u64, params: &[u8]) {
        let _ = self.jobs.send(Job::Params(request, params.to_vec()));
    }
    fn set_inputs(&mut self, request: u64, rows: Vec<clamor_transport::stage::InputRows>) -> Result<()> {
        let (reply, answer) = std::sync::mpsc::sync_channel(1);
        self.jobs.send(Job::Inputs(request, rows, reply)).map_err(|_| anyhow!("the compute thread has stopped"))?;
        answer.recv().map_err(|_| anyhow!("the compute thread has stopped"))?
    }
    fn forward_verify(&mut self, request: u64, pos: u32, input: StageInput<'_>, guesses: &[u32]) -> Result<Vec<(u32, bool)>> {
        let input = match input {
            StageInput::Tokens(t) => OwnedInput::Tokens(t.to_vec()),
            StageInput::Acts(a) => OwnedInput::Acts(a),
        };
        let (reply, answer) = std::sync::mpsc::sync_channel(1);
        self.jobs.send(Job::Verify { request, pos, input, guesses: guesses.to_vec(), reply }).map_err(|_| anyhow!("the compute thread has stopped"))?;
        answer.recv().map_err(|_| anyhow!("the compute thread has stopped"))?
    }
}

/// Part of a running stage's layers, in the middle of another ring (a private chat). Request ids
/// of that ring are tagged so they never share a KV cache with the stage's own ring.
pub struct PartView {
    exec: ComputeThread,
    layers: std::ops::Range<u32>,
    tag: u64,
}

const RING_TAG_SHIFT: u32 = 48;

impl PartView {
    fn id(&self, request: u64) -> Result<u64> {
        if request >> RING_TAG_SHIFT != 0 {
            bail!("request id {request} is too large for a shared stage");
        }
        Ok(self.tag | request)
    }
}

impl StageExecutor for PartView {
    fn forward(&mut self, request: u64, pos: u32, input: StageInput<'_>) -> Result<StageOutput> {
        let StageInput::Acts(acts) = input else {
            bail!("the middle of a ring takes activations, not tokens");
        };
        let request = self.id(request)?;
        let (reply, answer) = std::sync::mpsc::sync_channel(1);
        self.exec.jobs.send(Job::Part { request, pos, acts, layers: self.layers.clone(), reply }).map_err(|_| anyhow!("the compute thread has stopped"))?;
        Ok(StageOutput::Acts(answer.recv().map_err(|_| anyhow!("the compute thread has stopped"))??))
    }
    fn release(&mut self, request: u64) {
        if let Ok(id) = self.id(request) {
            let _ = self.exec.jobs.send(Job::Release(id));
        }
    }
    // Where pictures are (the middle needs it for attention).
    fn set_params(&mut self, request: u64, params: &[u8]) {
        if let Ok(id) = self.id(request) {
            let _ = self.exec.jobs.send(Job::Params(id, params.to_vec()));
        }
    }
}

/// One stage of a private ring that runs part of an already loaded stage.
pub struct RingPart {
    pub ring: u32,
    pub epoch: u32,
    pub session: u64,
    pub stage_index: u32,
    pub stage_count: u32,
    pub layers: std::ops::Range<u32>,
    pub listen_port: u16,
    pub downstream: String,
    pub upstream_tls: String,
    pub downstream_tls: String,
}

/// Join a private ring with part of the stage `exec` already holds.
pub async fn start_part(cfg: &EngineConfig, exec: &ComputeThread, r: RingPart) -> Result<clamor_transport::stage::StageHandle> {
    use clamor_transport::tls::parse_fingerprint;
    let id = cfg.tls.clone().ok_or_else(|| anyhow!("no TLS certificate"))?;
    let tls = clamor_transport::link::LinkTls { identity: id, upstream: parse_fingerprint(&r.upstream_tls)?, downstream: parse_fingerprint(&r.downstream_tls)? };
    let listener = bind_data_port(r.listen_port).await?;
    let downstream = lookup_host(&r.downstream).await?.next().ok_or_else(|| anyhow!("cannot resolve {}", r.downstream))?;
    let cfg = StageConfig {
        stage_index: r.stage_index,
        stage_count: r.stage_count,
        epoch: r.epoch,
        session: r.session,
        downstream: Some(downstream),
        window: 4,
        // The asker's device may still be downloading its ends of the model.
        connect_timeout: PRIVATE_CONNECT_PATIENCE,
        stall_timeout: clamor_transport::stage::DEFAULT_STALL_TIMEOUT,
        tls: Some(std::sync::Arc::new(tls)),
    };
    let view = PartView { exec: exec.clone(), layers: r.layers, tag: (r.ring as u64) << RING_TAG_SHIFT };
    Ok(run_stage(cfg, listener, view))
}

#[cfg(test)]
mod tests {
    /// Regression (S24, 2.7 GB over Wi-Fi): a loaded stage used to stop trying to reach its
    /// neighbour after 5 minutes. A download of a big model's part can take far longer; the
    /// coordinator's own clock (after every stage has loaded) is what ends a hopeless wait.
    /// A GPU load that never finished (the driver took Clamor down) leaves the marker: that GPU
    /// is reported and not planned, until the muster is run by hand.
    #[test]
    fn a_gpu_that_crashed_is_remembered_until_the_muster() {
        let dir = std::env::temp_dir().join(format!("clamor-gpu-marker-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(crashed_gpu(&dir), None);
        std::fs::write(gpu_marker(&dir), "NVIDIA GeForce GTX 1050 Ti\n").unwrap();
        assert_eq!(crashed_gpu(&dir).as_deref(), Some("NVIDIA GeForce GTX 1050 Ti"));
        forgive_gpu(&dir);
        assert_eq!(crashed_gpu(&dir), None);
        assert!(crate::cache::size(&dir) == 0, "the marker is not a stored part");
    }

    #[test]
    fn stages_wait_for_slow_neighbours_for_hours() {
        assert!(super::RING_CONNECT_PATIENCE >= std::time::Duration::from_secs(6 * 3600));
        assert!(crate::pipeline::RING_CONNECT_GRACE <= std::time::Duration::from_secs(300));
    }

    use super::*;

    #[test]
    fn model_names_cannot_escape_the_models_dir() {
        let dir = std::env::temp_dir().join(format!("clamor-models-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("ok.gguf"), b"x").unwrap();
        assert!(resolve_model(&dir, "ok.gguf").is_ok());
        for bad in ["", ".", "..", "../ok.gguf", "/etc/passwd", "sub/ok.gguf", "..\\ok.gguf", ".hidden.gguf", "ok.txt", "a\0b.gguf"] {
            assert!(resolve_model(&dir, bad).is_err(), "{bad:?} should be refused");
        }
        assert!(resolve_model(&dir, "missing.gguf").is_err());
    }
}

/// TLS for a stage's links. Every multi-stage pipeline is encrypted: a stage without its
/// neighbours' fingerprints (or a certificate of its own) refuses to start.
fn link_tls(cfg: &EngineConfig, a: &Assignment) -> Result<Option<std::sync::Arc<clamor_transport::link::LinkTls>>> {
    if a.stage_count == 1 {
        return Ok(None);
    }
    let (Some(id), Some(up), Some(down)) = (&cfg.tls, &a.upstream_tls, &a.downstream_tls) else {
        bail!("this pipeline's links would not be encrypted (a device runs an older Clamor?)");
    };
    use clamor_transport::tls::parse_fingerprint;
    Ok(Some(std::sync::Arc::new(clamor_transport::link::LinkTls { identity: id.clone(), upstream: parse_fingerprint(up)?, downstream: parse_fingerprint(down)? })))
}

#[cfg(test)]
mod port_tests {
    /// A stage that just stopped may hold its data port a moment longer: the next stage on that
    /// port waits for it (a restart failed with "Address already in use" on CI before).
    #[tokio::test]
    async fn a_data_port_still_held_by_a_stopping_stage_is_waited_for() {
        let old = std::net::TcpListener::bind(("0.0.0.0", 0)).unwrap();
        let port = old.local_addr().unwrap().port();
        let freed = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(700));
            drop(old);
        });
        let l = super::bind_data_port(port).await.expect("bound once the old stage let go");
        assert_eq!(l.local_addr().unwrap().port(), port);
        freed.join().unwrap();
    }
}
