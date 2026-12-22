//! Private chats, on the asker's device.
//!
//! The device runs both ends of the model (the embedding and the first layers, the last layers
//! and the output) as stages 0 and `n - 1` of a private ring; the swarm's devices run the
//! layers in between with the stages they already have loaded (`RingJoin`). Words go in and
//! come out only here: the other devices, the coordinator included, see numbers in the middle
//! of the model. The conversations are kept on this device too, served by its own dashboard
//! (`dashproxy.rs`), never sent to the coordinator as text (sync.rs gives the person's other
//! devices a copy sealed with a key only those devices hold).
//!
//! Away from home (Buoy), the device can't reach the middle's devices (nor they it): its two
//! links go through the coordinator over Buoy (`open_away`), still TLS between this device and
//! those stages, so the coordinator passes along bytes it cannot read. Slower: every word crosses
//! the internet twice.
//!
//! What it does not hide: that you chatted, when, and roughly how long the messages were. And
//! the middle layers' numbers could, with deliberate effort, be turned back into approximate
//! text; more layers on this device make that harder.
use crate::chats::Chats;
use crate::generate::Generation;
use crate::stage::{self, Assignment, EngineConfig};
use anyhow::{anyhow, Result};
use clamor_engine_ggml::{GgufFile, Tokenizer};
use clamor_proto::*;
use clamor_transport::stage::HeadHandle;
use serde::Serialize;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc::UnboundedSender;
use tokio::task::AbortHandle;

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum State {
    /// Not asked for.
    Off,
    /// Asked; the ring is being set up (this device loads its ends).
    Starting,
    Ready,
    Failed(String),
}

pub struct Private {
    pub state: State,
    pub ring: Option<u32>,
    pub head: Option<HeadHandle>,
    pub tokenizer: Option<Arc<Tokenizer>>,
    pub n_ctx: u32,
    /// Layers this device runs: (head end, tail start, total).
    pub layers: Option<(u32, u32, u32)>,
    /// This device's two stages (and their loading task).
    pub stages: Vec<AbortHandle>,
    /// Conversations kept on this device (None until the swarm is known).
    pub chats: Option<Chats>,
    pub generating: HashMap<String, Generation>,
    /// To the coordinator, while connected.
    pub control: Option<UnboundedSender<Message>>,
    /// How this device loads its ends, and its settings (from the last time it was home).
    pub engine: Option<(EngineConfig, Policy)>,
    pub config_dir: std::path::PathBuf,
    /// The swarm the conversations belong to.
    pub swarm_id: Option<String>,
    /// Private chats on this person's other devices (sync.rs): what it last heard.
    pub sync_view: crate::sync::View,
}

pub type Shared = Arc<Mutex<Private>>;

/// The owner of every conversation kept on this device.
pub const ME: &str = "me";

pub fn new(config_dir: std::path::PathBuf) -> Shared {
    Arc::new(Mutex::new(Private { state: State::Off, ring: None, head: None, tokenizer: None, n_ctx: 0, layers: None, stages: Vec::new(), chats: None, generating: HashMap::new(), control: None, engine: None, config_dir, swarm_id: None, sync_view: Default::default() }))
}

impl Private {
    /// Connected to the coordinator on the local network (at home).
    pub fn at_home(&self) -> bool {
        self.control.as_ref().is_some_and(|c| !c.is_closed())
    }

    /// Stop this device's ends of the ring.
    pub fn stop(&mut self) {
        for h in self.stages.drain(..) {
            h.abort();
        }
        self.head = None;
        self.ring = None;
        self.layers = None;
    }

    /// Joined (or rejoined) swarm `swarm_id`: its private conversations.
    pub fn swarm(&mut self, swarm_id: &str) {
        self.chats = Some(Chats::load(&self.config_dir.join("private"), swarm_id));
        self.swarm_id = Some(swarm_id.to_string());
    }
}

impl Ends {
    pub fn from_message(m: Message) -> Option<Ends> {
        let Message::PrivateAssign { ring, model, model_id, source, epoch, session, n_ctx, act_dtype, sampling, stage_count, head_layers, tail_layers, head_port, tail_port, head_downstream, head_downstream_tls, tail_upstream_tls } = m else { return None };
        Some(Ends { ring, model, model_id, source, epoch, session, n_ctx, act_dtype, sampling, stage_count, head_layers, tail_layers, head_port, tail_port, head_downstream, head_downstream_tls, tail_upstream_tls })
    }
}

/// Private chats away from home: ask the coordinator over Buoy, then run this device's ends with
/// their two links going through it (see the module notes). Fails in plain words.
pub async fn open_away(away: Arc<crate::buoy::Away>, private: Shared) -> Result<()> {
    let (engine, policy) = private.lock().unwrap().engine.clone().ok_or_else(|| anyhow!("this device has not been home since it started: private chats need that once"))?;
    let fp = engine.tls.as_ref().ok_or_else(|| anyhow!("no TLS certificate"))?.fingerprint_hex();
    let (status, body) = away.request("POST", "/api/buoy/private", Some(&serde_json::json!({ "tls_fp": fp }))).await?;
    if status != 200 {
        anyhow::bail!("{}", String::from_utf8_lossy(&body).trim());
    }
    let m: Message = serde_json::from_slice(&body).map_err(|e| anyhow!("bad answer from home: {e}"))?;
    let mut e = Ends::from_message(m).ok_or_else(|| anyhow!("bad answer from home"))?;
    // Its part of the model must already be here: downloads come from devices at home.
    if let (Some(_), Some(id)) = (&e.source, &e.model_id) {
        let has = |layers: [u32; 2], embed: bool| crate::share::covering_slice(&engine.cache_dir, id, &e.model, layers[0]..layers[1], embed).is_some();
        if !(has(e.head_layers, true) && has(e.tail_layers, false)) {
            let _ = away.request("POST", "/api/buoy/private/close", None).await;
            anyhow::bail!("this device does not have its part of {} yet: open a private chat once at home, and it is kept for next time", e.model);
        }
    }
    let ring = e.ring;
    // The head dials the first middle stage: through a local door that opens a link home.
    let door = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    e.head_downstream = door.local_addr()?.to_string();
    let a = away.clone();
    let head = tokio::spawn(async move {
        while let Ok((mut tcp, _)) = door.accept().await {
            let a = a.clone();
            tokio::spawn(async move {
                match a.link(&format!("/api/buoy/ring/{ring}/head"), std::time::Duration::from_secs(30)).await {
                    Ok((first, mut link)) => {
                        use tokio::io::AsyncWriteExt;
                        let _ = tcp.set_nodelay(true);
                        if tcp.write_all(&first).await.is_ok() {
                            let _ = tokio::io::copy_bidirectional(&mut tcp, &mut link).await;
                        }
                    }
                    Err(err) => eprintln!("private ring {ring}: {err:#}"),
                }
            });
        }
    })
    .abort_handle();
    // The last middle stage dials this device's tail: the coordinator hands each connection over.
    // Nothing else reaches the tail, so it listens on any free port here (the swarm's port is
    // the coordinator's, which listens for that stage).
    e.tail_port = std::net::TcpListener::bind("127.0.0.1:0")?.local_addr()?.port();
    let (a, tail_port) = (away.clone(), e.tail_port);
    let tail = tokio::spawn(async move {
        loop {
            match a.link(&format!("/api/buoy/ring/{ring}/tail"), std::time::Duration::from_secs(660)).await {
                Ok((first, mut link)) => {
                    tokio::spawn(async move {
                        use tokio::io::AsyncWriteExt;
                        // The tail may still be loading: wait for it to listen.
                        for _ in 0..600 {
                            if let Ok(mut tcp) = tokio::net::TcpStream::connect(("127.0.0.1", tail_port)).await {
                                let _ = tcp.set_nodelay(true);
                                if tcp.write_all(&first).await.is_ok() {
                                    let _ = tokio::io::copy_bidirectional(&mut tcp, &mut link).await;
                                }
                                return;
                            }
                            tokio::time::sleep(std::time::Duration::from_millis(500)).await;
                        }
                    });
                }
                // The ring has ended (or this device may not use it): stop asking.
                Err(err) if err.downcast_ref::<crate::buoy::LinkRefused>().is_some_and(|r| r.status == 404 || r.status == 401 || r.status == 403) => return,
                Err(_) => tokio::time::sleep(std::time::Duration::from_secs(2)).await,
            }
        }
    })
    .abort_handle();
    {
        let mut p = private.lock().unwrap();
        p.stop();
        p.ring = Some(ring);
        p.state = State::Starting;
        p.stages.extend([head, tail]);
    }
    println!("setting up private chats away from home: loading this device's ends of {}", e.model);
    start_ends(engine, policy, e, private);
    Ok(())
}

/// The two ends of a private ring, as the coordinator described them.
pub struct Ends {
    pub ring: u32,
    pub model: String,
    pub model_id: Option<String>,
    pub source: Option<String>,
    pub epoch: u32,
    pub session: u64,
    pub n_ctx: u32,
    pub act_dtype: ActDType,
    pub sampling: SamplingParams,
    pub stage_count: u32,
    pub head_layers: [u32; 2],
    pub tail_layers: [u32; 2],
    pub head_port: u16,
    pub tail_port: u16,
    pub head_downstream: String,
    pub head_downstream_tls: String,
    pub tail_upstream_tls: String,
}

/// Load and start this device's two stages; when they are up, the private ring is ready (its
/// links finish connecting in the background as the middle joins).
pub fn start_ends(engine: EngineConfig, policy: Policy, e: Ends, private: Shared) {
    let p2 = private.clone();
    let task = tokio::spawn(async move {
        let r = load_ends(&engine, policy, &e).await;
        let mut p = p2.lock().unwrap();
        if p.ring != Some(e.ring) {
            return; // superseded
        }
        match r {
            Ok((head, tok, stages)) => {
                p.head = Some(head);
                p.tokenizer = Some(tok);
                p.n_ctx = e.n_ctx;
                p.layers = Some((e.head_layers[1], e.tail_layers[0], e.tail_layers[1]));
                p.stages.extend(stages);
                p.state = State::Ready;
                println!("private chats ready: this device runs layers 0..{} and {}..{}", e.head_layers[1], e.tail_layers[0], e.tail_layers[1]);
            }
            Err(err) => {
                eprintln!("private chats: {err:#}");
                p.state = State::Failed(format!("{err:#}"));
            }
        }
    });
    let mut p = private.lock().unwrap();
    p.stages.push(task.abort_handle());
}

async fn load_ends(engine: &EngineConfig, policy: Policy, e: &Ends) -> Result<(HeadHandle, Arc<Tokenizer>, Vec<AbortHandle>)> {
    let me = engine.tls.as_ref().ok_or_else(|| anyhow!("no TLS certificate"))?.fingerprint_hex();
    let base = |stage_index: u32, layers: [u32; 2], listen_port: u16, downstream: String, embed: bool, up: String, down: String| Assignment {
        model: e.model.clone(),
        epoch: e.epoch,
        session: e.session,
        stage_index,
        stage_count: e.stage_count,
        layer_start: layers[0],
        layer_end: layers[1],
        listen_port,
        downstream,
        act_dtype: e.act_dtype,
        n_ctx: e.n_ctx,
        embed,
        sampling: e.sampling,
        source: e.source.clone(),
        model_id: e.model_id.clone(),
        max_requests: Some(4),
        need_bytes: None,
        upstream_tls: Some(up),
        downstream_tls: Some(down),
        // Private ends run on the asker's CPU.
        device: None,
        threads: None,
        policy,
        draft: None,
    };
    // Head: its upstream is this device's own tail. Tail: its downstream is this device's head.
    let head = base(0, e.head_layers, e.head_port, e.head_downstream.clone(), true, me.clone(), e.head_downstream_tls.clone());
    let tail = base(e.stage_count - 1, e.tail_layers, e.tail_port, format!("127.0.0.1:{}", e.head_port), false, e.tail_upstream_tls.clone(), me);
    let (h, t) = tokio::try_join!(stage::start(engine, &head, |_, _| {}), stage::start(engine, &tail, |_, _| {}))?;
    let head_handle = h.head.ok_or_else(|| anyhow!("the head stage has no head"))?;
    // The tokenizer comes with the head's slice (or this device's own copy of the model).
    let path = match (&e.source, &e.model_id) {
        (Some(_), Some(id)) => crate::share::cached_slice_path(&engine.cache_dir, id, &e.model, e.head_layers[0]..e.head_layers[1], true),
        _ => stage::resolve_model(&engine.models_dir, &e.model)?,
    };
    let tok = tokio::task::spawn_blocking(move || -> Result<Tokenizer> {
        let g = GgufFile::open(&path.display().to_string()).map_err(|e| anyhow!("{e}"))?;
        Tokenizer::from_gguf(&g).map_err(|e| anyhow!("this model's tokenizer is not supported yet: {e}"))
    })
    .await??;
    Ok((head_handle, Arc::new(tok), vec![h.abort, t.abort]))
}
