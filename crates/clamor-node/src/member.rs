//! Member node: joins a coordinator, runs benchmarks on request, heartbeats, and leaves
//! gracefully on `Drain` or Ctrl-C. Reconnects with backoff if the connection drops.

use crate::stage::{self, Assignment, EngineConfig};
use crate::{share, update};
use crate::wire::{read_msg, write_msg};
use anyhow::{bail, Result};
use clamor_muster::{bench, net, probe};
use clamor_proto::*;
use std::net::TcpListener;
use std::time::Duration;
use tokio::net::TcpStream;
use tokio::sync::mpsc::{unbounded_channel, UnboundedSender};
use tokio::task::AbortHandle;
use tokio::time::{interval, sleep, timeout};

/// Progress of this node's pipeline stage, reported back into the session loop.
enum StageEvent {
    Loaded { model: String, epoch: u32, stage_index: u32, load_ms: u64, abort: AbortHandle, exec: stage::ComputeThread, path: std::path::PathBuf, stats: std::sync::Arc<clamor_transport::stage::StageStats> },
    /// Its ring links are up.
    Linked { model: String, epoch: u32, stage_index: u32, load_ms: u64 },
    Failed { model: String, epoch: u32, stage_index: u32, error: String, stopped: bool },
    /// Fetching the stage's slice from another node.
    Progress { epoch: u32, stage_index: u32, done: u64, total: u64 },
}

/// This node's (at most one) pipeline stage. Dropping it stops the stage.
#[derive(Default)]
struct Slot {
    epoch: Option<u32>,
    loading: Option<AbortHandle>,
    running: Option<AbortHandle>,
    /// The running stage's engine, which private rings run part of.
    exec: Option<stage::ComputeThread>,
    /// Private rings this stage helps run (their middle), by ring id.
    rings: std::collections::HashMap<u32, AbortHandle>,
    /// The file the running stage loaded (not deleted when the stored parts are cleared).
    path: Option<std::path::PathBuf>,
    /// Its stage index and timings (time per word, for the coordinator).
    timing: Option<(u32, std::sync::Arc<clamor_transport::stage::StageStats>)>,
}
/// Tell the phone app what this device is doing (CLAMOR_BUSY_FILE, set by the Android app):
/// "<starting 0/1> <running 0/1>", over every model it helps with. It keeps Wi-Fi at full speed
/// while either is 1, and the phone awake while a part is starting (downloading or loading), so a
/// download with the screen off is not slowed by Wi-Fi power saving.
fn tell_device(slots: &std::collections::HashMap<u32, Slot>) {
    if let Some(f) = std::env::var_os("CLAMOR_BUSY_FILE") {
        let starting = slots.values().any(|s| s.loading.is_some());
        let running = slots.values().any(|s| s.running.is_some());
        let _ = std::fs::write(f, format!("{} {}\n", u8::from(starting), u8::from(running)));
    }
}

impl Slot {
    fn stop(&mut self) {
        for h in [self.loading.take(), self.running.take()].into_iter().flatten().chain(self.rings.drain().map(|(_, h)| h)) {
            h.abort();
        }
        self.exec = None;
        self.epoch = None;
    }
}
impl Drop for Slot {
    fn drop(&mut self) {
        self.stop();
    }
}

fn spawn_stage(engine: EngineConfig, a: Assignment, tx: UnboundedSender<StageEvent>) -> AbortHandle {
    tokio::spawn(async move {
        let (model, epoch, stage_index) = (a.model.clone(), a.epoch, a.stage_index);
        let ptx = tx.clone();
        let progress = move |done, total| {
            let _ = ptx.send(StageEvent::Progress { epoch, stage_index, done, total });
        };
        match stage::start(&engine, &a, progress).await {
            Ok(s) => {
                let _ = tx.send(StageEvent::Loaded { model: model.clone(), epoch, stage_index, load_ms: s.load_ms, abort: s.abort.clone(), exec: s.exec.clone(), path: s.path.clone(), stats: s.stats.clone() });
                let (ltx, stats, load_ms) = (tx.clone(), s.stats.clone(), s.load_ms);
                let lmodel = model.clone();
                let linked = tokio::spawn(async move {
                    stats.wait_linked().await;
                    let _ = ltx.send(StageEvent::Linked { model: lmodel, epoch, stage_index, load_ms });
                });
                let finished = s.task.await;
                linked.abort();
                let error = match finished {
                    Ok(Ok(())) => "stage stopped".to_string(),
                    Ok(Err(e)) => format!("{e:#}"),
                    Err(e) if e.is_cancelled() => return, // released on purpose
                    Err(e) => e.to_string(),
                };
                let _ = tx.send(StageEvent::Failed { model, epoch, stage_index, error, stopped: true });
            }
            Err(e) => {
                let _ = tx.send(StageEvent::Failed { model, epoch, stage_index, error: format!("{e:#}"), stopped: false });
            }
        }
    })
    .abort_handle()
}

enum Exit {
    Drained,
    Interrupted,
    Rejected(String),
    /// Left the swarm to install an update.
    Update,
}

/// How this device proves itself: its master secret (for per-swarm keys) and, on a first join,
/// the swarm's passphrase.
pub struct Credentials {
    pub device: crate::auth::Device,
    pub passphrase: Option<String>,
    /// A one-time code from "Add device" (instead of the passphrase).
    pub code: Option<String>,
    /// Your name, on a first join (`--name`).
    pub person_name: Option<String>,
    /// Where to serve the swarm's dashboard on this device (normally 127.0.0.1:7421).
    pub dashboard: Option<String>,
    /// Ask to join without a secret: an admin approves it (`--ask`).
    pub ask: bool,
    pub config_dir: std::path::PathBuf,
}

/// Retries reach the coordinator at least this often: on coming home, the device notices within
/// seconds (an attempt costs one connection, plus a 2 s look on the local network).
pub const MAX_RETRY_SECS: u64 = 10;
/// How long one attempt to reach the coordinator may take to connect.
pub const CONNECT_SECS: u64 = 3;
static HOME_NUDGE: tokio::sync::Notify = tokio::sync::Notify::const_new();

/// The device's network changed (or the person asked to try now): try the coordinator at once.
pub fn network_changed() {
    HOME_NUDGE.notify_one();
}

/// `rediscover`: when the coordinator cannot be reached, look for the same swarm on the local
/// network (it may have a new address).
#[allow(clippy::too_many_arguments)]
pub async fn join(mut addr: String, creds: Credentials, id: Option<String>, mut engine: EngineConfig, updates: update::Policy, overrides: crate::neighbour::Overrides, rediscover: bool) -> Result<()> {
    // This process's TLS certificate: neighbours pin it on data links.
    engine.tls = Some(clamor_transport::tls::Identity::generate()?);
    let update_flag: update::UpdateFlag = Default::default();
    if updates.check || updates.auto {
        update::spawn_checker(update_flag.clone());
    }
    // Network-benchmark server the coordinator measures this device against.
    let listener = TcpListener::bind(("0.0.0.0", DEFAULT_BENCH_PORT)).or_else(|_| TcpListener::bind("0.0.0.0:0"))?;
    let bench_port = listener.local_addr()?.port();
    std::thread::spawn(move || {
        let _ = net::serve(listener);
    });
    // Serve our models to the rest of the swarm (layer slices), to the swarm's devices only.
    let allowed: share::AllowedKeys = Default::default();
    // The swarm's dashboard on this device, signed as this device (see dashproxy.rs), and the
    // private chats it keeps here (private.rs).
    let dash: crate::dashproxy::Shared = Default::default();
    let private = crate::private::new(creds.config_dir.clone());
    if let Some(bind) = &creds.dashboard {
        if crate::dashproxy::serve(bind, dash.clone(), private.clone()).await? {
            println!("the swarm's dashboard is at http://{bind}/ on this device");
            // Its private chats on the person's other devices too (sync.rs).
            tokio::spawn(crate::sync::run(dash.clone(), private.clone()));
        } else {
            println!("{bind} is taken: not serving the swarm's dashboard on this device");
        }
    }
    let share_port = share::serve(DEFAULT_SHARE_PORT, engine.models_dir.clone(), allowed.clone()).await?;

    let id = NodeId(id.unwrap_or_else(|| probe::default_node_id().0));
    let mut backoff = 2u64;
    let mut swarm_id: Option<String> = None;
    // Away from home, the dashboard on this device works over Buoy from the start (if the swarm
    // has it on), without waiting to reach the coordinator on the local network.
    if let Some((t, sid)) = remembered_target(&creds, &addr) {
        if t.away.is_some() {
            println!("the swarm's dashboard on this device also works away from home (Buoy)");
            // Private chats too: its conversations, and how it loads its ends.
            let id2 = NodeId(String::new());
            let class = tokio::task::spawn_blocking(move || probe::probe_node(id2).class).await?;
            let mut p = private.lock().unwrap();
            p.swarm(&sid);
            p.engine = Some((engine.clone(), overrides.for_swarm(&sid, class).unwrap_or_else(|| Policy::default_for(class))));
        }
        *dash.write().unwrap() = Some(t);
    }
    loop {
        let outcome = session(&addr, &creds, &allowed, &dash, &private, &mut swarm_id, &id, bench_port, share_port, &mut backoff, &engine, &update_flag, updates.auto, overrides).await;
        // No longer connected on the local network: the dashboard goes over Buoy (if on).
        if let Some(t) = dash.write().unwrap().as_mut() {
            t.home = false;
        }
        match outcome {
            Ok(Exit::Update) => {
                // Returns only if the update failed; then carry on with this version.
                if let Err(e) = update::update_and_restart().await {
                    eprintln!("update failed, staying on this version: {e:#}");
                }
                *update_flag.lock().unwrap() = None;
            }
            Ok(Exit::Drained) => {
                println!("drained: left the swarm. Run `clamor-node join` to rejoin.");
                return Ok(());
            }
            Ok(Exit::Interrupted) => {
                println!("left the swarm.");
                return Ok(());
            }
            Ok(Exit::Rejected(reason)) => {
                // A coordinator on a newer protocol: catch up and rejoin.
                if updates.auto && reason.contains("protocol") {
                    println!("trying an update to match the coordinator");
                    if let Err(e) = update::update_and_restart().await {
                        eprintln!("update failed: {e:#}");
                    }
                }
                // An error, not exit(): inside an app this must not end the whole app.
                anyhow::bail!("coordinator rejected us: {reason}");
            }
            Err(e) => {
                eprintln!("disconnected: {e}; retrying in {backoff}s");
                if let (true, Some(sid)) = (rediscover, swarm_id.clone()) {
                    let found = tokio::task::spawn_blocking(move || {
                        let found = crate::discovery::browse(Duration::from_secs(2)).unwrap_or_default();
                        found.into_iter().find(|f| f.swarm_id == sid).and_then(|f| f.reachable())
                    })
                    .await
                    .ok()
                    .flatten();
                    if let Some(a) = found.map(|a| a.to_string()).filter(|a| *a != addr) {
                        println!("the swarm is now at {a}");
                        addr = a;
                    }
                }
            }
        }
        // Or at once when the network changes (Android tells us) or the person asks.
        tokio::select! {
            _ = sleep(Duration::from_secs(backoff)) => {}
            _ = HOME_NUDGE.notified() => backoff = 1,
        }
        backoff = (backoff * 2).min(MAX_RETRY_SECS);
    }
}

#[allow(clippy::too_many_arguments)]
async fn session(addr: &str, creds: &Credentials, allowed: &share::AllowedKeys, dash: &crate::dashproxy::Shared, private: &crate::private::Shared, swarm_id: &mut Option<String>, id: &NodeId, bench_port: u16, share_port: u16, backoff: &mut u64, engine: &EngineConfig, update_flag: &update::UpdateFlag, auto_update: bool, overrides: crate::neighbour::Overrides) -> Result<Exit> {
    let scan = |dir: std::path::PathBuf| async move { tokio::task::spawn_blocking(move || share::scan(&dir)).await.unwrap_or_default() };
    let mut models = scan(engine.models_dir.clone()).await;
    let id2 = id.clone();
    let mut info = tokio::task::spawn_blocking(move || probe::probe_node(id2)).await?;
    info.perf_cores = Some(clamor_engine_ggml::default_threads() as u32);
    let class = info.class;

    // A short limit: away from home a connection to the home address can hang for minutes
    // (until the system gives up), and coming home should be noticed within seconds.
    let stream = timeout(Duration::from_secs(CONNECT_SECS), TcpStream::connect(addr)).await.map_err(|_| anyhow::anyhow!("no answer from {addr} in {CONNECT_SECS} s"))??;
    stream.set_nodelay(true)?;
    // Encrypted. Any certificate is accepted here: the join handshake below signs this TLS
    // session's exporter, which is what proves who is on the other end.
    let connector = tokio_rustls::TlsConnector::from(clamor_transport::tls::client_config(None, None)?);
    let tls = timeout(Duration::from_secs(10), connector.connect(clamor_transport::tls::server_name(), stream)).await??;
    let binding = clamor_transport::tls::exporter_client(tls.get_ref().1)?;
    let (mut rd, mut wr) = tokio::io::split(tls);
    let nonce_m = hex::encode(crate::auth::random_bytes::<16>());
    // A one-time code is good for the first join only; reconnects use this device's key.
    let code = creds.code.as_deref().filter(|_| swarm_id.is_none());
    let asking = creds.ask && swarm_id.is_none() && code.is_none() && creds.passphrase.is_none();
    write_msg(&mut wr, &Message::Hello { proto: PROTOCOL_VERSION, info, bench_port, build: Some(crate::build_info::current()), auth_nonce: Some(nonce_m.clone()), invite: code.is_some(), person_name: creds.person_name.clone(), ask: asking, tls_fp: engine.tls.as_ref().map(|t| t.fingerprint_hex()), models: models.clone(), share_port: Some(share_port) }).await?;

    // The coordinator's challenge: prove we are approved (or know the passphrase), and check
    // that it is the coordinator we joined before (or knows the passphrase).
    let ch = match timeout(Duration::from_secs(10), read_msg(&mut rd)).await?? {
        Message::AuthChallenge { swarm_id, swarm_name, coordinator_key, nonce, spake } => crate::auth::Challenge { swarm_id, swarm_name, coordinator_key, nonce, spake },
        Message::Reject { reason } => return Ok(Exit::Rejected(reason)),
        other => bail!("unexpected reply to hello: {other:?}"),
    };
    let profile = crate::auth::MemberProfile::load(&creds.config_dir, &ch.swarm_id);
    let key = creds.device.swarm_key(&ch.swarm_id);
    let (hs, proof) = match crate::auth::MemberHandshake::answer(&binding, &ch, &nonce_m, &key, profile.as_ref().map(|p| p.coordinator_key.as_str()), code.or(creds.passphrase.as_deref()), asking) {
        Ok(v) => v,
        Err(e) => {
            let _ = write_msg(&mut wr, &Message::Leave).await;
            return Ok(Exit::Rejected(format!("{e:#}")));
        }
    };
    if asking && profile.is_none() {
        let code = crate::auth::check_code(&binding, &ch.coordinator_key, &proof.device_key);
        println!("asking to join swarm '{}'. Check code: {code}", ch.swarm_name);
        println!("an admin approves this in the swarm's dashboard; make sure it shows the same code.");
    }
    write_msg(&mut wr, &Message::AuthProve { device_key: proof.device_key, signature: proof.signature, spake: proof.spake, confirm: proof.confirm }).await?;

    // Asking to join can take a while: someone has to approve it.
    let wait = if asking { crate::coordinator::ASK_SECS + 30 } else { 30 };
    let heartbeat_secs = match timeout(Duration::from_secs(wait), read_msg(&mut rd)).await?? {
        Message::Welcome { swarm, coordinator, heartbeat_secs, auth } => {
            let Some(auth) = auth else { bail!("the coordinator did not prove who it is") };
            if let Err(e) = hs.finish(&crate::auth::CoordinatorProof { signature: auth.signature, confirm: auth.confirm }) {
                return Ok(Exit::Rejected(format!("{e:#}")));
            }
            set_allowed(allowed, &auth.approved_keys, &ch.coordinator_key);
            if let (Some(port), Some(fp)) = (auth.portal_tls_port, auth.portal_tls_fp.as_deref().and_then(|f| clamor_transport::tls::parse_fingerprint(f).ok())) {
                let host = addr.rsplit_once(':').map(|(h, _)| h).unwrap_or(addr).trim_matches(['[', ']']).to_string();
                let mut d = dash.write().unwrap();
                // Keep the way home over Buoy (and its connection) if it has not changed.
                let away = d.as_ref().filter(|t| t.key.verifying_key() == key.verifying_key()).and_then(|t| t.away.clone()).filter(|a| Some(a.hint()) == auth.buoy.as_ref());
                let away = away.or_else(|| away_from(&key, &ch.coordinator_key, auth.buoy.clone()));
                *d = Some(crate::dashproxy::Target { host, port, fingerprint: fp, key: key.clone(), home: true, away });
            }
            *swarm_id = Some(ch.swarm_id.clone());
            // Remember the swarm: its coordinator's key, and where it was reached.
            let mut p = profile.unwrap_or_else(|| crate::auth::MemberProfile { swarm_id: ch.swarm_id.clone(), name: ch.swarm_name.clone(), coordinator_key: String::new(), addresses: Vec::new(), last_joined_unix: 0, portal_tls_port: None, portal_tls_fp: None, buoy: None });
            let first = p.coordinator_key.is_empty();
            p.name = ch.swarm_name.clone();
            p.coordinator_key = ch.coordinator_key.clone();
            p.addresses.retain(|a| a != addr);
            p.addresses.insert(0, addr.to_string());
            p.addresses.truncate(8);
            p.last_joined_unix = unix_now();
            p.portal_tls_port = auth.portal_tls_port;
            p.portal_tls_fp = auth.portal_tls_fp.clone();
            p.buoy = auth.buoy.clone();
            if let Err(e) = p.save(&creds.config_dir) {
                eprintln!("could not remember this swarm: {e:#}");
            }
            println!("joined swarm '{swarm}' (coordinator {coordinator}){}", if first { "; remembered, so next time `clamor-node join` is enough" } else { "" });
            *backoff = 2;
            heartbeat_secs
        }
        Message::Reject { reason } => return Ok(Exit::Rejected(reason)),
        other => bail!("unexpected reply to auth: {other:?}"),
    };
    // Fetch slices from other devices as ourselves.
    let mut engine = engine.clone();
    engine.share_key = Some(key);
    engine.swarm_id = Some(ch.swarm_id.clone());
    let engine = &engine;

    // Reader runs in its own task so the select loop below never cancels a half-read frame.
    let (mtx, mut mrx) = unbounded_channel();
    tokio::spawn(async move {
        loop {
            let m = read_msg(&mut rd).await;
            let failed = m.is_err();
            if mtx.send(m).is_err() || failed {
                break;
            }
        }
    });

    // The device's own dashboard asks for private rings through this.
    let (ctl_tx, mut ctl_rx) = unbounded_channel::<Message>();
    {
        let mut p = private.lock().unwrap();
        p.control = Some(ctl_tx);
        p.swarm(&ch.swarm_id);
    }
    let mut hb = interval(Duration::from_secs(heartbeat_secs.max(1) as u64));
    // Notice models added to or removed from --models.
    let mut rescan = interval(crate::coordinator::RESCAN);
    let mut cache_bytes: Option<u64> = None;
    rescan.tick().await;
    let mut sampler = probe::LoadSampler::new();
    // Until the coordinator sends this device's stored policy (right after Welcome).
    // This swarm's settings, as the owner wants them; the coordinator answers with SetPolicy.
    let sid = ch.swarm_id.clone();
    let owner_policy = overrides.for_swarm(&sid, class);
    write_msg(&mut wr, &Message::OwnerPolicy { policy: owner_policy }).await?;
    let mut policy = owner_policy.unwrap_or_else(|| Policy::default_for(class));
    // Private chats away from home load this device's ends with these.
    private.lock().unwrap().engine = Some((engine.clone(), policy));
    let mut pause = crate::neighbour::PauseState::default();
    let mut paused_reason: Option<String> = None;
    // Something the owner should know about the last settings change (e.g. needs a restart).
    let settings_note: Option<String> = None;
    let (stx, mut srx) = unbounded_channel::<StageEvent>();
    let (btx, mut brx) = unbounded_channel::<BenchReport>();
    // One slot per running model this device helps with, by epoch.
    let mut slots: std::collections::HashMap<u32, Slot> = std::collections::HashMap::new();

    let joined_at = std::time::Instant::now();
    loop {
        tokio::select! {
            _ = rescan.tick() => {
                let cd = engine.cache_dir.clone();
                cache_bytes = tokio::task::spawn_blocking(move || crate::cache::size(&cd)).await.ok();
                let now = scan(engine.models_dir.clone()).await;
                if now != models {
                    models = now;
                    write_msg(&mut wr, &Message::Inventory { models: models.clone() }).await?;
                }
            }
            Some(report) = brx.recv() => {
                write_msg(&mut wr, &Message::BenchResult { report }).await?;
            }
            Some(ev) = srx.recv() => match ev {
                StageEvent::Progress { epoch, stage_index, done, total } => {
                    if slots.contains_key(&epoch) {
                        write_msg(&mut wr, &Message::ShardProgress { epoch, stage_index, done_bytes: done, total_bytes: total }).await?;
                    }
                }
                StageEvent::Loaded { model, epoch, stage_index, load_ms, abort, exec, path, stats } => {
                    if let Some(slot) = slots.get_mut(&epoch) {
                        println!("stage {stage_index} of {model} ready (epoch {epoch}, loaded in {load_ms} ms)");
                        slot.loading = None;
                        slot.running = Some(abort);
                        slot.exec = Some(exec);
                        slot.path = Some(path);
                        slot.timing = Some((stage_index, stats));
                        tell_device(&slots);
                        write_msg(&mut wr, &Message::ShardReady { model, epoch, stage_index, load_ms, linked: false }).await?;
                    } else {
                        abort.abort(); // superseded or released while loading
                    }
                }
                StageEvent::Linked { model, epoch, stage_index, load_ms } => {
                    if slots.contains_key(&epoch) {
                        println!("stage {stage_index} of {model} connected to its neighbours");
                        write_msg(&mut wr, &Message::ShardReady { model, epoch, stage_index, load_ms, linked: true }).await?;
                    }
                }
                StageEvent::Failed { model, epoch, stage_index, error, stopped } => {
                    if slots.remove(&epoch).is_some() {
                        tell_device(&slots);
                        eprintln!("stage {stage_index} of {model} failed: {error}");
                        write_msg(&mut wr, &Message::ShardFailed { model, epoch, stage_index, error, stopped }).await?;
                    }
                }
            },
            _ = hb.tick() => {
                let load = sampler.sample_load();
                let power = probe::read_power();
                let now = pause.update(&policy, &load, power.as_ref());
                if now != paused_reason {
                    match &now {
                        Some(why) => println!("not taking new work: {why}"),
                        None => println!("taking work again"),
                    }
                    paused_reason = now.clone();
                }
                let (cpu, ram) = (load.total, load.ram_available);
                let update_available = update_flag.lock().unwrap().clone();
                // Update only between pipelines, never under a running stage.
                if auto_update && update_available.is_some() && slots.is_empty() {
                    println!("leaving the swarm to install clamor {}", update_available.unwrap_or_default());
                    let _ = write_msg(&mut wr, &Message::Leave).await;
                    return Ok(Exit::Update);
                }
                // Test hook: fall silent for a while after joining, as a phone with its screen off
                // can (Wi-Fi power saving), then carry on.
                if let Some(gap) = std::env::var("CLAMOR_TEST_HEARTBEAT_GAP_SECS").ok().and_then(|s| s.parse::<u64>().ok()) {
                    let since = joined_at.elapsed().as_secs();
                    if (5..5 + gap).contains(&since) {
                        continue;
                    }
                }
                write_msg(&mut wr, &Message::Heartbeat { cpu_load: cpu, ram_available_bytes: ram, power, running_tasks: 0, update_available, paused: now, note: settings_note.clone(), cache_bytes, gpu_failed: crate::stage::crashed_gpu(&engine.cache_dir), stage_ms: slots.iter().filter_map(|(e, s)| { let (i, st) = s.timing.as_ref()?; Some(StageTime { epoch: *e, stage_index: *i, ms: st.decode_ms()?, sent_max: st.sent_max().map(|v| v.min(f32::MAX)) }) }).collect() }).await?;
            }
            Some(m) = ctl_rx.recv() => {
                write_msg(&mut wr, &m).await?;
            }
            _ = crate::stop_requested() => {
                let _ = write_msg(&mut wr, &Message::Leave).await;
                return Ok(Exit::Interrupted);
            }
            m = mrx.recv() => {
                let msg = match m {
                    None => bail!("connection closed"),
                    Some(Err(e)) => return Err(e.into()),
                    Some(Ok(msg)) => msg,
                };
                match msg {
                    Message::BenchRequest { quick } => {
                        // Off this loop: the standard benchmark takes about a minute, and
                        // heartbeats must keep going meanwhile (the coordinator gives up on a
                        // device after 30 s of silence).
                        println!("benchmarking at the coordinator's request...");
                        let (_, ram) = sampler.sample();
                        let opts = if quick { bench::BenchOptions::quick() } else { bench::BenchOptions::standard() };
                        let btx = btx.clone();
                        let device = engine.device.clone();
                        let cache_dir = engine.cache_dir.clone();
                        tokio::task::spawn_blocking(move || {
                            // Test hook: make the benchmark outlast the heartbeat timeout.
                            if let Some(s) = std::env::var("CLAMOR_TEST_BENCH_DELAY_SECS").ok().and_then(|s| s.parse().ok()) {
                                std::thread::sleep(Duration::from_secs(s));
                            }
                            let mut r = bench::run(&opts, ram);
                            // The GPU too (skipped by the quick benchmark tests use), given another
                            // chance if it crashed Clamor before (a driver update, say).
                            if !quick {
                                crate::stage::forgive_gpu(&cache_dir);
                                crate::gpu::measure_into(&mut r, &device);
                            }
                            let _ = btx.send(r);
                        });
                    }
                    Message::SetPolicy { policy: p } => {
                        println!("settings updated: {}", describe_policy(&p));
                        crate::neighbour::save_settings(&sid, &p);
                        policy = p;
                        private.lock().unwrap().engine = Some((engine.clone(), policy));
                    }
                    Message::Approved { keys } => set_allowed(allowed, &keys, &ch.coordinator_key),
                    Message::Ping { seq, sent_unix_ms } => {
                        write_msg(&mut wr, &Message::Pong { seq, sent_unix_ms }).await?;
                    }
                    Message::ShardAssign { model, epoch, session, stage_index, stage_count, layer_start, layer_end, listen_port, downstream, act_dtype, n_ctx, embed, sampling, source, model_id, max_requests, need_bytes, upstream_tls, downstream_tls, device, keep_others, threads } => {
                        println!("assigned stage {stage_index}/{stage_count}: layers {layer_start}..{layer_end} of {model} (epoch {epoch})");
                        if !keep_others {
                            slots.clear(); // an older coordinator: a new model replaces the old
                        }
                        slots.remove(&epoch); // assigned again: start afresh
                        if let Some(src) = &source {
                            println!("  fetching the slice from {src}");
                        }
                        let a = Assignment { model, epoch, session, stage_index, stage_count, layer_start, layer_end, listen_port, downstream, act_dtype, n_ctx, embed, sampling, source, model_id, max_requests, need_bytes, upstream_tls, downstream_tls, device, policy, draft: None, threads };
                        let slot = slots.entry(epoch).or_default();
                        slot.epoch = Some(epoch);
                        slot.loading = Some(spawn_stage(engine.clone(), a, stx.clone()));
                        tell_device(&slots);
                    }
                    Message::RingJoin { ring, epoch, session, stage_index, stage_count, layers, listen_port, downstream, upstream_tls, downstream_tls } => {
                        // Part of the stage this device already runs, in the middle of someone's
                        // private ring: no loading.
                        match slots.get_mut(&epoch).and_then(|s| s.exec.clone().map(|e| (s, e))) {
                            Some((slot, exec)) => {
                                let part = stage::RingPart { ring, epoch, session, stage_index, stage_count, layers: layers[0]..layers[1], listen_port, downstream, upstream_tls, downstream_tls };
                                let engine = engine.clone();
                                let h = tokio::spawn(async move {
                                    match stage::start_part(&engine, &exec, part).await {
                                        Ok(h) => {
                                            let _ = h.task.await;
                                        }
                                        Err(e) => eprintln!("private ring {ring}: {e:#}"),
                                    }
                                });
                                println!("helping run a private chat (ring {ring}, layers {}..{})", layers[0], layers[1]);
                                if let Some(old) = slot.rings.insert(ring, h.abort_handle()) {
                                    old.abort();
                                }
                            }
                            _ => eprintln!("asked to join private ring {ring}, but this device runs no stage of epoch {epoch}"),
                        }
                    }
                    Message::RingLeave { ring } => {
                        for slot in slots.values_mut() {
                            if let Some(h) = slot.rings.remove(&ring) {
                                h.abort();
                            }
                        }
                    }
                    Message::FetchModel { name, model_id, source } => {
                        // Another device is leaving with the swarm's only copy: take it over.
                        println!("copying {name} from a device that is leaving");
                        let (dir, key, ctl) = (engine.models_dir.clone(), engine.share_key.clone(), private.lock().unwrap().control.clone());
                        tokio::task::spawn_blocking(move || {
                            let send = |m: Message| {
                                if let Some(c) = &ctl {
                                    let _ = c.send(m);
                                }
                            };
                            let r = crate::share::fetch_file(&source, &name, &model_id, key.as_ref(), &dir, |done, total| send(Message::FetchProgress { model_id: model_id.clone(), done, total, finished: false, error: None }));
                            match &r {
                                Ok(()) => println!("{name} is now on this device"),
                                Err(e) => eprintln!("could not copy {name}: {e:#}"),
                            }
                            send(Message::FetchProgress { model_id: model_id.clone(), done: 0, total: 0, finished: r.is_ok(), error: r.err().map(|e| format!("{e:#}")) });
                            send(Message::Inventory { models: crate::share::scan(&dir) });
                        });
                    }
                    Message::DeleteModel { name, model_id } => {
                        let (dir, cache) = (engine.models_dir.clone(), engine.cache_dir.clone());
                        let r = tokio::task::spawn_blocking(move || crate::models::delete_local(&dir, &cache, &name, &model_id).map(|b| (name, b))).await;
                        match r {
                            Ok(Ok((name, freed))) => println!("deleted {name} from this device ({:.1} GB freed)", freed as f64 / 1e9),
                            Ok(Err(e)) => eprintln!("could not delete the model: {e:#}"),
                            Err(e) => eprintln!("could not delete the model: {e}"),
                        }
                        models = scan(engine.models_dir.clone()).await;
                        write_msg(&mut wr, &Message::Inventory { models: models.clone() }).await?;
                    }
                    Message::PrivateAssign { ring, model, model_id, source, epoch, session, n_ctx, act_dtype, sampling, stage_count, head_layers, tail_layers, head_port, tail_port, head_downstream, head_downstream_tls, tail_upstream_tls } => {
                        println!("setting up private chats: loading this device's ends of {model}");
                        {
                            let mut p = private.lock().unwrap();
                            p.stop();
                            p.ring = Some(ring);
                            p.state = crate::private::State::Starting;
                        }
                        let ends = crate::private::Ends { ring, model, model_id, source, epoch, session, n_ctx, act_dtype, sampling, stage_count, head_layers, tail_layers, head_port, tail_port, head_downstream, head_downstream_tls, tail_upstream_tls };
                        crate::private::start_ends(engine.clone(), policy, ends, private.clone());
                    }
                    Message::PrivateFailed { ring, message } => {
                        let mut p = private.lock().unwrap();
                        if ring.is_none() || p.ring == ring {
                            p.stop();
                            p.state = crate::private::State::Failed(message);
                        }
                    }
                    Message::ClearCache => {
                        let keep: Vec<std::path::PathBuf> = slots.values().filter_map(|s| s.path.clone()).collect();
                        let cd = engine.cache_dir.clone();
                        let (n, bytes) = tokio::task::spawn_blocking(move || crate::cache::clear(&cd, &keep)).await.unwrap_or_default();
                        println!("cleared {n} stored model part(s), {:.1} GB", bytes as f64 / 1e9);
                        let cd = engine.cache_dir.clone();
                        cache_bytes = tokio::task::spawn_blocking(move || crate::cache::size(&cd)).await.ok();
                    }
                    Message::ShardRelease { model, epoch } => {
                        // Exactly that model (dropping a slot stops it): others may run here too.
                        if slots.remove(&epoch).is_some() {
                            println!("released {model} (epoch {epoch})");
                            tell_device(&slots);
                        }
                    }
                    Message::Drain { grace_secs } => {
                        slots.clear();
                        tell_device(&slots);
                        println!("drain requested (grace {grace_secs}s); no work in flight, leaving");
                        // Leave even if the coordinator already closed the connection (a
                        // removed device's acknowledgement can arrive after it is gone).
                        let _ = write_msg(&mut wr, &Message::Drained).await;
                        return Ok(Exit::Drained);
                    }
                    Message::Buoy { hint } => {
                        // How to reach home away from home changed (or Buoy was switched on or off).
                        if let Some(mut p) = swarm_id.as_deref().and_then(|s| crate::auth::MemberProfile::load(&creds.config_dir, s)) {
                            let key = creds.device.swarm_key(&p.swarm_id);
                            if let Some(t) = dash.write().unwrap().as_mut() {
                                t.away = away_from(&key, &p.coordinator_key, hint.clone());
                            }
                            println!("{}", if hint.is_some() { "this device can use the swarm away from home (Buoy)" } else { "Buoy (away from home) is off" });
                            p.buoy = hint;
                            let _ = p.save(&creds.config_dir);
                        }
                    }
                    Message::TaskAssign { task } => {
                        let output = serde_json::json!({ "error": "task execution is not implemented in v0.1" });
                        write_msg(&mut wr, &Message::TaskResult { task_id: task.id, ok: false, output }).await?;
                    }
                    other => eprintln!("ignoring {other:?} (policy {:?})", policy.participation),
                }
            }
        }
    }
}

/// The way home over Buoy, from what the coordinator said (None: Buoy is off).
fn away_from(key: &ed25519_dalek::SigningKey, coordinator_key: &str, hint: Option<BuoyHint>) -> Option<std::sync::Arc<crate::buoy::Away>> {
    hint.and_then(|h| crate::buoy::Away::new(key.clone(), coordinator_key, h).ok()).map(std::sync::Arc::new)
}

/// The dashboard proxy's target from the remembered swarm (the one last reached at `addr`, else
/// the most recent), before the coordinator is reached: not at home, Buoy if it was on.
fn remembered_target(creds: &Credentials, addr: &str) -> Option<(crate::dashproxy::Target, String)> {
    let all = crate::auth::MemberProfile::all(&creds.config_dir);
    let p = all.iter().find(|p| p.addresses.iter().any(|a| a == addr)).or_else(|| all.iter().max_by_key(|p| p.last_joined_unix))?;
    let fp = clamor_transport::tls::parse_fingerprint(p.portal_tls_fp.as_deref()?).ok()?;
    let host = p.addresses.first()?.rsplit_once(':').map(|(h, _)| h.trim_matches(['[', ']']).to_string())?;
    let key = creds.device.swarm_key(&p.swarm_id);
    let away = away_from(&key, &p.coordinator_key, p.buoy.clone());
    Some((crate::dashproxy::Target { host, port: p.portal_tls_port?, fingerprint: fp, key, home: false, away }, p.swarm_id.clone()))
}

/// Devices this node's share server answers: the swarm's approved devices and its coordinator.
fn set_allowed(allowed: &share::AllowedKeys, keys: &[String], coordinator_key: &str) {
    let mut a = allowed.write().unwrap();
    a.clear();
    a.extend(keys.iter().cloned());
    a.insert(coordinator_key.to_string());
}

fn describe_policy(p: &Policy) -> String {
    format!(
        "{:?}, {} battery, RAM {:.0}%, CPU {:.0}%, {} priority",
        p.participation,
        if p.require_plugged_in { "not on" } else { "also on" },
        p.max_ram_fraction * 100.0,
        p.max_cpu_fraction * 100.0,
        if p.low_priority { "low" } else { "normal" }
    )
}
