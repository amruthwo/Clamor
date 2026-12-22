//! Web portal and JSON API served by the coordinator. Any device on the network can open it
//! in a browser, so a phone or tablet needs no app to monitor and steer the swarm.

use crate::coordinator::{NodeEntry, Shared};
use crate::pipeline::{self, PipelineRequest};
use clamor_transport::stage::HeadHandle;
use clamor_engine_ggml::{encode_chat, ChatMessage, Tokenizer};
use std::sync::Arc;
use std::time::Duration;
use axum::extract::{Path, Query, State};
use axum::http::StatusCode;
use axum::response::Html;
use axum::routing::{get, post};
use axum::{Extension, Json, Router};
use crate::access::Caller;
use crate::people::Role;
use clamor_muster::{bench, plan, probe};
use clamor_proto::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

type ApiResult = Result<Json<Value>, (StatusCode, String)>;

/// Serve the dashboard on `bind` (plain HTTP) and on `tls_bind` (HTTPS with the coordinator's
/// certificate; any free port if that one is taken). Members' apps use the HTTPS one.
/// The dashboard's plain-HTTP port (for showing tools where the API is).
static PORTAL_PORT: std::sync::OnceLock<u16> = std::sync::OnceLock::new();

pub async fn serve(bind: String, tls_bind: String, shared: Shared) -> anyhow::Result<()> {
    let _ = PORTAL_PORT.set(bind.rsplit(':').next().and_then(|p| p.parse().ok()).unwrap_or(7421));
    let app = Router::new()
        .route("/", get(index))
        .route("/icon.svg", get(icon))
        // Home-screen icons and the web app manifest (Add to Home Screen, on iPhones and others).
        .route("/apple-touch-icon.png", get(|| async { png(include_bytes!("../../../assets/png/clamor-apple-touch-180.png")) }))
        .route("/icon-192.png", get(|| async { png(include_bytes!("../../../assets/png/clamor-icon-192.png")) }))
        .route("/icon-512.png", get(|| async { png(include_bytes!("../../../assets/png/clamor-icon-512.png")) }))
        .route("/manifest.webmanifest", get(manifest))
        .route("/api/roster", get(roster))
        .route("/api/plan", get(plan_handler))
        .route("/api/catalog", get(catalog_handler))
        .route("/api/hub", get(hub_handler))
        .route("/api/models/download", post(download_model))
        .route("/api/models/cancel", post(cancel_download))
        .route("/api/models/delete", post(delete_model))
        .route("/api/muster", post(muster))
        .route("/api/nodes/{id}/drain", post(drain))
        .route("/api/nodes/{id}/remove", post(remove))
        .route("/api/me/leave", post(leave))
        .route("/api/handovers", get(handovers))
        .route("/api/swarm/map", get(swarm_map))
        // Text out of attached documents (files up to 20 MB: above the default 2 MB body limit).
        .route("/api/extract", post(crate::extract::handler).layer(axum::extract::DefaultBodyLimit::max(crate::extract::MAX_FILE + (1 << 20))))
        .route("/api/nodes/{id}/impact", get(device_impact))
        .route("/api/invite", post(invite))
        .route("/api/connect", get(connect_info))
        .route("/api/nodes/{id}/policy", post(set_policy))
        .route("/api/nodes/{id}/cache/clear", post(clear_cache))
        .route("/api/nodes/{id}/name", post(set_device_name))
        .route("/api/pipeline", get(pipeline_status).post(pipeline_start).delete(pipeline_stop))
        .route("/api/pipeline/draft", post(set_drafting))
        .route("/api/molt", get(crate::molt::status))
        .route("/api/molt/settings", post(crate::molt::set_settings))
        .route("/api/molt/run", post(crate::molt::run_now))
        .route("/api/molt/undo", post(crate::molt::undo))
        .route("/api/molt/device", post(crate::molt::set_device))
        .route("/api/generate", post(generate))
        .route("/api/chat", post(chat))
        .route("/v1/models", get(crate::openai::models))
        .route("/v1/chat/completions", post(crate::openai::chat_completions).layer(axum::extract::DefaultBodyLimit::max(crate::openai::MAX_REQUEST)))
        .route("/v1/completions", post(crate::openai::completions))
        .route("/v1/embeddings", post(crate::openai::embeddings))
        .route("/api/me/keys", get(list_keys).post(new_key))
        .route("/api/me/keys/{id}", axum::routing::delete(delete_key))
        .route("/api/me", get(me))
        .route("/api/me/pin", post(set_pin))
        .route("/api/logout", post(logout))
        .route("/api/login/start", post(login_start))
        .route("/api/login/poll", get(login_poll))
        .route("/api/login/pin", post(login_pin))
        .route("/api/login/pending", get(login_pending))
        .route("/api/login/approve", post(login_approve))
        .route("/api/login/decline", post(login_decline))
        .route("/api/people", get(people))
        .route("/api/people/{id}/role", post(person_role))
        .route("/api/people/{id}/remove", post(person_remove))
        .route("/api/nodes/{id}/person", post(node_person))
        .route("/api/joins", get(joins))
        .route("/api/overview", get(overview))
        .route("/api/chats", get(list_chats).post(new_chat))
        .route("/api/chats/{id}", get(get_chat).delete(delete_chat))
        .route("/api/chats/{id}/messages", post(send_chat))
        .route("/api/chats/{id}/stop", post(stop_chat))
        .route("/api/chats/{id}/topic", post(new_topic))
        .route("/api/chats/{id}/model", post(set_chat_model))
        .route("/api/chats/{id}/title", post(rename_chat))
        .route("/api/docsearch/read", post(read_document))
        .route("/api/pictures", post(upload_picture).layer(axum::extract::DefaultBodyLimit::max(crate::pictures::MAX_BYTES + (1 << 20))))
        .route("/api/pictures/{id}", get(get_picture))
        .route("/api/pictures/{id}/read", post(crate::scans::read_page))
        .route("/api/chats/group/clear", post(clear_group))
        .route("/api/me/prefs", post(set_prefs))
        .route("/api/update/check", post(update_check))
        .route("/api/chats/{id}/approve", post(approve_tool))
        .route("/api/mcp", get(list_mcp).post(add_mcp))
        .route("/api/mcp/{id}", axum::routing::delete(remove_mcp))
        .route("/api/mcp/{id}/refresh", post(refresh_mcp))
        .route("/api/joins/{id}/{decision}", post(decide_join))
        .route("/api/buoy", get(crate::buoy::api_status).post(crate::buoy::api_set))
        .route("/api/buoy/devices/{key}", post(crate::buoy::api_device))
        .route("/api/buoy/check", post(crate::buoy::api_check))
        .route("/api/sync/hello", post(sync_hello))
        .route("/api/sync/box", post(sync_box))
        .route("/api/sync/log", get(sync_log).post(sync_push).layer(axum::extract::DefaultBodyLimit::max(crate::sync::MAX_REQUEST)))
        .route("/api/sync/compact", post(sync_compact).layer(axum::extract::DefaultBodyLimit::max(crate::sync::MAX_REQUEST)))
        .route("/api/buoy/private", post(crate::buoy::api_private_open))
        .route("/api/buoy/private/close", post(crate::buoy::api_private_close))
        .route("/api/buoy/ring/{ring}/{end}", post(crate::buoy::api_ring_link))
        .layer(axum::middleware::from_fn_with_state(shared.clone(), crate::access::layer))
        .with_state(shared.clone());

    // HTTPS, with the coordinator's own certificate.
    let tls_listener = match tokio::net::TcpListener::bind(&tls_bind).await {
        Ok(l) => l,
        Err(_) => tokio::net::TcpListener::bind((tls_bind.rsplit_once(':').map(|(h, _)| h).unwrap_or("0.0.0.0"), 0)).await?,
    };
    let tls_port = tls_listener.local_addr()?.port();
    let server_cfg = {
        let mut sw = shared.lock().unwrap();
        sw.portal_tls_port = Some(tls_port);
        clamor_transport::tls::server_config(&sw.tls, None)?
    };
    let tls_app = app.clone().layer(axum::Extension(crate::access::Via::Tls));
    tokio::spawn(async move {
        let l = TlsListener { tcp: tls_listener, acceptor: tokio_rustls::TlsAcceptor::from(server_cfg) };
        if let Err(e) = axum::serve(l, tls_app.into_make_service_with_connect_info::<TlsPeer>()).await {
            eprintln!("encrypted dashboard stopped: {e}");
        }
    });

    // Away from home (Buoy): the same routes, for approved devices, over iroh.
    let buoy_port = shared.lock().unwrap().buoy.port;
    tokio::spawn(crate::buoy::run_home(shared.clone(), app.clone(), buoy_port));
    // Pictures left over (API requests, attachments never sent, old messages dropped): hourly.
    let s2 = shared.clone();
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(crate::pictures::UNUSED_GRACE);
        loop {
            tick.tick().await;
            tidy_pictures(&s2.lock().unwrap(), Default::default());
        }
    });

    let listener = tokio::net::TcpListener::bind(&bind).await?;
    println!("web portal on http://{bind}/ (encrypted: https, port {tls_port})");
    axum::serve(listener, app.layer(axum::Extension(crate::access::Via::Plain)).into_make_service_with_connect_info::<std::net::SocketAddr>()).await?;
    Ok(())
}

/// The client's address on the HTTPS dashboard (axum's own covers only plain TCP listeners).
#[derive(Clone, Copy, Debug)]
pub struct TlsPeer(pub std::net::SocketAddr);

impl axum::extract::connect_info::Connected<axum::serve::IncomingStream<'_, TlsListener>> for TlsPeer {
    fn connect_info(s: axum::serve::IncomingStream<'_, TlsListener>) -> Self {
        TlsPeer(*s.remote_addr())
    }
}

/// The dashboard's HTTPS listener: TCP accept, then TLS. A client that never finishes the TLS
/// handshake is dropped after 10 s without holding up the others for longer.
pub struct TlsListener {
    tcp: tokio::net::TcpListener,
    acceptor: tokio_rustls::TlsAcceptor,
}

impl axum::serve::Listener for TlsListener {
    type Io = tokio_rustls::server::TlsStream<tokio::net::TcpStream>;
    type Addr = std::net::SocketAddr;
    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        loop {
            let Ok((s, addr)) = self.tcp.accept().await else {
                tokio::time::sleep(Duration::from_millis(50)).await;
                continue;
            };
            if let Ok(Ok(t)) = tokio::time::timeout(Duration::from_secs(10), self.acceptor.accept(s)).await {
                return (t, addr);
            }
        }
    }
    fn local_addr(&self) -> std::io::Result<Self::Addr> {
        self.tcp.local_addr()
    }
}

/// The dashboard, with its icons (Material Symbols, shipped inside Clamor: no network needed).
async fn index() -> Html<&'static str> {
    static PAGE: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| include_str!("portal.html").replacen("<!--ICONS-->", include_str!("icons.svg"), 1));
    Html(PAGE.as_str())
}

/// The Clamor icon (header and browser tab).
fn png(bytes: &'static [u8]) -> impl axum::response::IntoResponse {
    ([(axum::http::header::CONTENT_TYPE, "image/png"), (axum::http::header::CACHE_CONTROL, "max-age=86400")], bytes)
}

/// The web app manifest: name, icons and an app-like window when added to a home screen.
async fn manifest(State(shared): State<Shared>) -> impl axum::response::IntoResponse {
    let name = shared.lock().unwrap().name.clone();
    let body = json!({
        "name": format!("Clamor · {name}"),
        "short_name": "Clamor",
        "start_url": "/",
        "display": "standalone",
        "background_color": "#111318",
        "theme_color": "#111318",
        "icons": [
            { "src": "/icon-192.png", "sizes": "192x192", "type": "image/png" },
            { "src": "/icon-512.png", "sizes": "512x512", "type": "image/png" },
            { "src": "/apple-touch-icon.png", "sizes": "180x180", "type": "image/png", "purpose": "maskable" },
        ],
    });
    ([(axum::http::header::CONTENT_TYPE, "application/manifest+json")], body.to_string())
}

async fn icon() -> impl axum::response::IntoResponse {
    ([(axum::http::header::CONTENT_TYPE, "image/svg+xml"), (axum::http::header::CACHE_CONTROL, "max-age=86400")], include_str!("../../../assets/clamor-icon.svg"))
}

#[derive(Serialize)]
struct RosterRow {
    id: String,
    state: NodeState,
    is_coordinator: bool,
    last_seen_unix: u64,
    cpu_load: Option<f32>,
    running_tasks: u32,
    note: Option<String>,
    build: Option<BuildInfo>,
    update_available: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    gpu_failed: Option<String>,
    models: Vec<ModelInfo>,
    share_port: Option<u16>,
    paused: Option<String>,
    settings_note: Option<String>,
    report: NodeReport,
    /// The person the device belongs to (id, name).
    person: Option<(String, String)>,
    /// The name someone gave it (shown instead of the id).
    label: Option<String>,
    /// When it was first approved into the swarm (none for the coordinator).
    joined_unix: Option<u64>,
    /// Using the swarm away from home right now (Buoy): "direct" or "relayed".
    #[serde(skip_serializing_if = "Option::is_none")]
    buoy: Option<&'static str>,
}

fn row(entry: &NodeEntry, id: &NodeId, coordinator: &NodeId, sw: &crate::coordinator::Swarm) -> RosterRow {
    let person = device_person(sw, id, entry).and_then(|p| sw.auth.profile.person(&p)).map(|p| (p.id.clone(), p.name.clone()));
    RosterRow {
        id: id.to_string(),
        state: entry.state,
        is_coordinator: id == coordinator,
        last_seen_unix: entry.last_seen,
        cpu_load: entry.cpu_load,
        running_tasks: entry.running_tasks,
        note: entry.note.clone(),
        build: entry.build.clone(),
        update_available: entry.update_available.clone(),
        cache_bytes: entry.cache_bytes,
        gpu_failed: entry.gpu_failed.clone(),
        models: entry.models.clone(),
        share_port: entry.share_port,
        paused: entry.paused.clone(),
        settings_note: entry.settings_note.clone(),
        report: entry.report.clone(),
        person,
        label: sw.auth.profile.device_names.get(&id.0).cloned(),
        joined_unix: entry.key.as_deref().and_then(|k| sw.auth.profile.approved.iter().find(|d| d.key == k)).map(|d| d.approved_unix),
        buoy: entry.key.as_deref().and_then(|k| sw.buoy.status.visitors.iter().find(|v| v.key == k)).map(|v| v.path),
    }
}

/// The person a device belongs to: the owner for the coordinator itself, else by its key.
pub(crate) fn device_person(sw: &crate::coordinator::Swarm, id: &NodeId, entry: &NodeEntry) -> Option<String> {
    if *id == sw.coordinator {
        return sw.auth.profile.people.iter().find(|p| p.role == crate::people::Role::Owner).map(|p| p.id.clone());
    }
    entry.key.as_deref().and_then(|k| sw.auth.profile.approved.iter().find(|d| d.key == k)).map(|d| d.person.clone())
}

async fn roster(State(shared): State<Shared>) -> Json<Value> {
    let sw = shared.lock().unwrap();
    let rows: Vec<RosterRow> = sw.nodes.iter().map(|(id, e)| row(e, id, &sw.coordinator, &sw)).collect();
    Json(json!({ "swarm": sw.name, "coordinator": sw.coordinator, "now": unix_now(), "nodes": rows }))
}

#[derive(Deserialize)]
struct PlanQuery {
    quant: Option<String>,
    ctx: Option<u32>,
    target: Option<f64>,
    topology: Option<String>,
}

#[derive(Deserialize)]
struct CatalogQuery {
    quant: Option<String>,
    ctx: Option<u32>,
}

/// The model picker: every model in Clamor's catalog, whether Clamor runs it, how it would run
/// on this swarm right now (fits? how fast? over how many devices?), whether the swarm already
/// has it, and downloads under way.
async fn catalog_handler(State(shared): State<Shared>, Query(q): Query<CatalogQuery>) -> Json<Value> {
    let quant = q.quant.unwrap_or_else(|| "q8".into());
    let ctx = q.ctx.unwrap_or(8192).clamp(512, 1 << 20);
    let view = CatalogView::of(&shared);
    let models: Vec<Value> = crate::models::catalog().iter().map(|m| view.entry(m, &quant, ctx)).collect();
    Json(json!({ "quant": quant, "ctx": ctx, "models": models }))
}

/// What the picker needs to describe a model on this swarm: its devices (for plans), the model
/// files they hold, and downloads under way.
struct CatalogView {
    nodes: Vec<plan::PlanNode>,
    files: Vec<(String, String)>,
    downloads: Vec<crate::models::Progress>,
}

impl CatalogView {
    fn of(shared: &Shared) -> CatalogView {
        let (reports, coordinator, files) = {
            let sw = shared.lock().unwrap();
            let reports: Vec<NodeReport> = sw.nodes.values().filter(|e| matches!(e.state, NodeState::Ready | NodeState::Busy)).map(|e| e.planning_report()).collect();
            let files: Vec<(String, String)> = sw.nodes.iter().flat_map(|(id, e)| e.models.iter().map(move |m| (m.name.clone(), id.0.clone()))).collect();
            (reports, sw.coordinator.clone(), files)
        };
        CatalogView { nodes: plan::plan_nodes(&reports, Some(&coordinator)), files, downloads: crate::models::downloads() }
    }

    /// A model as the picker shows it: whether Clamor runs it, how it would run here, who has it.
    fn entry(&self, m: &crate::models::CatalogModel, quant: &str, ctx: u32) -> Value {
        let f = m.file(quant);
        let p = plan::plan_model_with(&m.spec(f), ctx, &self.nodes, plan::Topology::Ring);
        let have: Vec<Value> = m.files.iter().filter_map(|cf| {
            let on: Vec<&String> = self.files.iter().filter(|(n, _)| *n == cf.file).map(|(_, id)| id).collect();
            (!on.is_empty()).then(|| json!({ "file": cf.file, "quant": cf.quant, "on": on }))
        }).collect();
        let why = m.support().err();
        json!({
            "id": m.id, "name": m.name, "maker": m.maker, "license": m.license, "about": m.about, "repo": m.repo,
            "arch": m.arch, "params_b": m.params_b, "context": m.context, "caps": m.caps,
            "runs": why.is_none(), "why": why,
            // Clamor can show it pictures (its image encoder comes with it, of a kind Clamor runs).
            "sees": m.encoder.is_some() && crate::pictures::family_sees(&m.arch),
            "file": f, "quants": m.files.iter().map(|f| &f.quant).collect::<Vec<_>>(),
            "fit": { "feasible": p.feasible, "decode_tok_s": p.decode_tok_s, "prefill_tok_s": p.prefill_tok_s, "devices": p.stages.len(), "need_bytes": p.need_bytes, "notes": p.notes },
            "have": have,
            "download": self.downloads.iter().find(|d| d.model == m.id),
        })
    }
}

#[derive(Deserialize)]
struct HubQuery {
    #[serde(default)]
    q: String,
    #[serde(default)]
    all: bool,
    quant: Option<String>,
    ctx: Option<u32>,
}

/// Browse Hugging Face (admins; the coordinator asks it): trending GGUF models, a search, or one
/// repository by name or link. Models Clamor can run come with the same details as the catalog
/// (fit, speed) once their header is read; until then `"state": "checking"` (ask again).
async fn hub_handler(State(shared): State<Shared>, Query(q): Query<HubQuery>) -> ApiResult {
    let quant = q.quant.unwrap_or_else(|| "q8".into());
    let ctx = q.ctx.unwrap_or(8192).clamp(512, 1 << 20);
    let (query, all) = (q.q.clone(), q.all);
    let found = tokio::task::spawn_blocking(move || crate::hub::browse(&query, all))
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map_err(|e| (StatusCode::BAD_GATEWAY, format!("Hugging Face did not answer: {e:#}")))?;
    let view = CatalogView::of(&shared);
    let mut checking = false;
    let models: Vec<Value> = found
        .iter()
        .map(|l| {
            let base = json!({ "repo": l.repo, "author": l.author, "downloads": l.downloads, "likes": l.likes, "updated": l.updated, "task": l.task, "well_known": l.well_known });
            let mut v = if !l.runs {
                json!({ "state": "unsupported", "id": format!("hf:{}", l.repo), "name": l.repo.rsplit('/').next().unwrap_or(&l.repo).trim_end_matches("-GGUF"), "maker": l.author, "arch": l.arch, "params_b": l.params_b, "context": l.context, "runs": false, "why": l.why })
            } else {
                match crate::hub::details(&l.repo) {
                    crate::hub::Detail::Ready(m) => {
                        let mut e = view.entry(&m, &quant, ctx);
                        e["state"] = json!("ready");
                        e
                    }
                    crate::hub::Detail::Checking => {
                        checking = true;
                        json!({ "state": "checking", "id": format!("hf:{}", l.repo), "name": l.repo.rsplit('/').next().unwrap_or(&l.repo).trim_end_matches("-GGUF"), "maker": l.author, "arch": l.arch, "params_b": l.params_b, "runs": true })
                    }
                    crate::hub::Detail::Failed(e) => json!({ "state": "failed", "id": format!("hf:{}", l.repo), "name": l.repo.rsplit('/').next().unwrap_or(&l.repo).trim_end_matches("-GGUF"), "maker": l.author, "arch": l.arch, "params_b": l.params_b, "runs": false, "why": e }),
                }
            };
            if let (Some(o), Some(b)) = (v.as_object_mut(), base.as_object()) {
                for (k, x) in b {
                    o.insert(k.clone(), x.clone());
                }
            }
            v
        })
        .collect();
    Ok(Json(json!({ "quant": quant, "ctx": ctx, "models": models, "checking": checking })))
}

#[derive(Deserialize)]
struct DownloadReq {
    id: String,
    quant: Option<String>,
}

/// Download a catalog model to the coordinator (admins). The other devices fetch the layers they
/// run from it, as for any model.
async fn download_model(State(shared): State<Shared>, Json(req): Json<DownloadReq>) -> ApiResult {
    let m = match crate::models::find(&req.id) {
        Some(m) => m.clone(),
        // From Hugging Face: its details must have been read (browsing does that).
        None if req.id.starts_with("hf:") => crate::hub::model(&req.id).ok_or((StatusCode::CONFLICT, "still checking that model: try again in a moment".to_string()))?,
        None => return Err((StatusCode::NOT_FOUND, format!("no model {:?} in the catalog", req.id))),
    };
    let m = &m;
    if let Err(why) = m.support() {
        return Err((StatusCode::BAD_REQUEST, format!("Clamor cannot run {} yet: {why}", m.name)));
    }
    let (dir, coordinator) = {
        let sw = shared.lock().unwrap();
        (sw.engine.models_dir.clone(), sw.coordinator.clone())
    };
    let (dir2, shared2) = (dir.clone(), shared.clone());
    let quant = req.quant.unwrap_or_else(|| "q8".into());
    let f = crate::models::start(m, &quant, &dir, move || {
        // The coordinator now has it: tell the swarm (and the dashboard).
        let found = crate::share::scan(&dir2);
        if let Some(e) = shared2.lock().unwrap().nodes.get_mut(&coordinator) {
            e.models = found;
        }
    })
    .map_err(|e| (StatusCode::CONFLICT, format!("{e:#}")))?;
    Ok(Json(json!({ "ok": true, "file": f.file, "size": f.size })))
}

#[derive(Deserialize)]
struct DeleteReq {
    /// The model's id (`ModelInfo::id`).
    id: String,
    /// One device, or every device that has it.
    device: Option<String>,
}

/// Delete a model from one device or from all of them (admins): the file and the cached slices
/// of it. Not while it is running. Devices older than 0.7.0 cannot be asked, and are listed.
async fn delete_model(State(shared): State<Shared>, Json(req): Json<DeleteReq>) -> ApiResult {
    let (local, deleted, skipped, name) = {
        let sw = shared.lock().unwrap();
        let running = sw.pipeline().is_some_and(|p| p.model_id.as_deref() == Some(req.id.as_str()) || sw.nodes.values().any(|e| e.models.iter().any(|m| m.id == req.id && m.name == p.model)));
        if running {
            return Err((StatusCode::CONFLICT, "that model is running: stop it first".into()));
        }
        let holders: Vec<(NodeId, String)> = sw.nodes.iter().filter_map(|(id, e)| e.models.iter().find(|m| m.id == req.id).map(|m| (id.clone(), m.name.clone()))).filter(|(id, _)| req.device.as_deref().is_none_or(|d| d == id.0)).collect();
        if holders.is_empty() {
            return Err((StatusCode::NOT_FOUND, "no device has that model".into()));
        }
        let name = holders[0].1.clone();
        // One device: that one. Everywhere: every device, so the cached slices other devices
        // fetched of it go too (that is where much of the space is).
        let targets: Vec<(NodeId, String)> = match &req.device {
            Some(_) => holders,
            None => sw.nodes.keys().map(|id| (id.clone(), name.clone())).collect(),
        };
        let (mut local, mut deleted, mut skipped) = (None, Vec::new(), Vec::new());
        for (id, file) in targets {
            if id == sw.coordinator {
                local = Some(file);
                deleted.push(id.0.clone());
                continue;
            }
            let e = &sw.nodes[&id];
            let new_enough = e.build.as_ref().is_some_and(|b| !crate::update::is_newer("0.7.0", &b.version));
            match (&e.tx, new_enough) {
                (Some(tx), true) => {
                    let _ = tx.send(Message::DeleteModel { name: file, model_id: req.id.clone() });
                    deleted.push(id.0.clone());
                }
                (None, _) if e.models.iter().any(|m| m.id == req.id) => skipped.push(json!({ "device": id.0, "why": "offline" })),
                (Some(_), false) if e.models.iter().any(|m| m.id == req.id) => skipped.push(json!({ "device": id.0, "why": "needs Clamor 0.7.0 or later" })),
                _ => {}
            }
        }
        (local, deleted, skipped, name)
    };
    if let Some(file) = local {
        let (dir, cache, coordinator) = {
            let sw = shared.lock().unwrap();
            (sw.engine.models_dir.clone(), sw.engine.cache_dir.clone(), sw.coordinator.clone())
        };
        let id = req.id.clone();
        let (dir2, freed) = tokio::task::spawn_blocking(move || crate::models::delete_local(&dir, &cache, &file, &id).map(|b| (dir, b)))
            .await
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")))?;
        println!("deleted {name} from this device ({:.1} GB freed)", freed as f64 / 1e9);
        let found = tokio::task::spawn_blocking(move || crate::share::scan(&dir2)).await.unwrap_or_default();
        if let Some(e) = shared.lock().unwrap().nodes.get_mut(&coordinator) {
            e.models = found;
        }
    }
    Ok(Json(json!({ "name": name, "deleted_on": deleted, "skipped": skipped })))
}

#[derive(Deserialize)]
struct CancelReq {
    file: String,
}

async fn cancel_download(Json(req): Json<CancelReq>) -> ApiResult {
    if crate::models::cancel(&req.file) {
        Ok(Json(json!({ "ok": true })))
    } else {
        Err((StatusCode::NOT_FOUND, format!("{} is not downloading", req.file)))
    }
}

/// Plan over the devices that are in the swarm right now and fully mustered.
async fn plan_handler(State(shared): State<Shared>, Query(q): Query<PlanQuery>) -> ApiResult {
    let quant = plan::Quant::parse(q.quant.as_deref().unwrap_or("q4")).ok_or((StatusCode::BAD_REQUEST, "quant must be q4, q6, q8 or f16".to_string()))?;
    let ctx = q.ctx.unwrap_or(8192).clamp(512, 1 << 20);
    let target = q.target.unwrap_or(2.0);
    let topo = plan::Topology::parse(q.topology.as_deref().unwrap_or("ring")).ok_or((StatusCode::BAD_REQUEST, "topology must be ring or hub".to_string()))?;

    let (reports, coordinator) = {
        let sw = shared.lock().unwrap();
        let reports: Vec<NodeReport> = sw
            .nodes
            .values()
            .filter(|e| matches!(e.state, NodeState::Ready | NodeState::Busy))
            .map(|e| e.planning_report())
            .collect();
        (reports, sw.coordinator.clone())
    };
    let nodes = plan::plan_nodes(&reports, Some(&coordinator));
    let (plans, pick) = plan::recommend_with(&plan::catalog(quant), ctx, &nodes, target, topo);
    Ok(Json(json!({
        "summary": plan::summarize(&reports, Some(&coordinator)),
        "plans": plans,
        "recommended": pick,
        "ctx": ctx,
        "target_tok_s": target,
        "assumptions": { "mem_efficiency": plan::MEM_EFFICIENCY, "compute_efficiency": plan::COMPUTE_EFFICIENCY },
    })))
}

/// Re-run the benchmarks and link measurements on every connected device, coordinator included.
async fn muster(State(shared): State<Shared>) -> ApiResult {
    let mut requested = 0;
    let gpu: Option<String>;
    let cache_dir: std::path::PathBuf;
    let coordinator = {
        let mut sw = shared.lock().unwrap();
        let coord = sw.coordinator.clone();
        let quick_bench = sw.quick_bench;
        gpu = (!quick_bench).then(|| sw.engine.device.clone());
        cache_dir = sw.engine.cache_dir.clone();
        for (id, e) in sw.nodes.iter_mut() {
            if let Some(tx) = &e.tx {
                if tx.send(Message::BenchRequest { quick: quick_bench }).is_ok() {
                    e.state = NodeState::Benchmarking;
                    requested += 1;
                }
            } else if *id == coord {
                e.state = NodeState::Benchmarking;
                requested += 1;
            }
        }
        coord
    };

    let shared2 = shared.clone();
    tokio::task::spawn_blocking(move || {
        let ram = probe::probe_node(coordinator.clone()).ram_available_bytes;
        let mut report = bench::run(&bench::BenchOptions::standard(), ram);
        if let Some(d) = &gpu {
            // Run by hand: a GPU that crashed Clamor before gets another chance.
            crate::stage::forgive_gpu(&cache_dir);
            crate::gpu::measure_into(&mut report, d);
        }
        let mut sw = shared2.lock().unwrap();
        if let Some(e) = sw.nodes.get_mut(&coordinator) {
            e.report.bench = Some(report);
            e.state = NodeState::Ready;
        }
    });
    Ok(Json(json!({ "requested": requested })))
}

async fn drain(State(shared): State<Shared>, Path(id): Path<String>) -> ApiResult {
    let id = NodeId(id);
    let mut sw = shared.lock().unwrap();
    if id == sw.coordinator {
        return Err((StatusCode::BAD_REQUEST, "the coordinator cannot drain itself".into()));
    }
    let entry = sw.nodes.get_mut(&id).ok_or((StatusCode::NOT_FOUND, format!("unknown node {id}")))?;
    let tx = entry.tx.as_ref().ok_or((StatusCode::CONFLICT, format!("{id} is not connected")))?;
    tx.send(Message::Drain { grace_secs: 30 }).map_err(|_| (StatusCode::CONFLICT, "node connection closed".to_string()))?;
    entry.state = NodeState::Draining;
    entry.report.policy.participation = Participation::Draining;
    Ok(Json(json!({ "draining": id })))
}

#[derive(Deserialize, Default)]
struct InviteReq {
    /// "device": another device of the caller ("Add my device"); "person": someone new (admins).
    #[serde(default)]
    kind: Option<String>,
}

/// A one-time code for adding a device: one of the caller's own ("Add my device", anyone), or
/// a new person's (admins).
async fn invite(State(shared): State<Shared>, Extension(caller): Extension<Caller>, body: axum::body::Bytes) -> ApiResult {
    // An empty body (`clamor-node invite`) means a new person.
    let req: InviteReq = if body.iter().all(u8::is_ascii_whitespace) { InviteReq::default() } else { serde_json::from_slice(&body).map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))? };
    let kind = req.kind.unwrap_or_else(|| "person".into());
    let person = match kind.as_str() {
        "device" => Some(caller.person.clone()),
        "person" if caller.role >= Role::Admin => None,
        "person" => return Err((StatusCode::FORBIDDEN, "only an admin can invite a new person; you can add your own devices".into())),
        _ => return Err((StatusCode::BAD_REQUEST, "kind is device or person".into())),
    };
    let mut sw = shared.lock().unwrap();
    let mut inv = crate::coordinator::Invite::new();
    inv.person = person;
    let code = inv.code.clone();
    sw.invite = Some(inv);
    let hint = if sw.join_hint.is_empty() { String::new() } else { format!("{} ", sw.join_hint) };
    println!("one-time code made for adding a device (valid {} minutes)", crate::coordinator::INVITE_SECS / 60);
    let link = join_link(&sw.name, &sw.auth.profile.swarm_id, &sw.join_hint, &code);
    Ok(Json(json!({ "code": code, "expires_in": crate::coordinator::INVITE_SECS, "swarm": sw.name, "command": format!("clamor-node join {hint}--code {code}"), "link": link, "qr_svg": qr_svg(&link) })))
}

/// What a QR code from "Add device" holds: the swarm, where its coordinator is, and the one-time
/// code (the code proves both sides to each other, as when it is typed).
pub fn join_link(swarm: &str, swarm_id: &str, addr: &str, code: &str) -> String {
    let enc = |s: &str| s.bytes().map(|b| if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b':') { (b as char).to_string() } else { format!("%{b:02X}") }).collect::<String>();
    format!("clamor://join?swarm={}&id={}&addr={}&code={}", enc(swarm), enc(swarm_id), enc(addr), enc(code))
}

/// Where to open this swarm's dashboard from another device on the network (a phone's browser):
/// the coordinator's address, the plain and encrypted links, and a QR code of the plain one.
async fn connect_info(State(shared): State<Shared>) -> Json<Value> {
    let sw = shared.lock().unwrap();
    let host = sw.join_hint.rsplit_once(':').map(|(h, _)| h.to_string()).unwrap_or_else(|| sw.join_hint.clone());
    let host = (!host.is_empty() && !host.starts_with('<') && host != "0.0.0.0" && host != "127.0.0.1").then_some(host);
    let port = PORTAL_PORT.get().copied().unwrap_or(7421);
    let plain = host.as_ref().map(|h| format!("http://{h}:{port}/"));
    let secure = host.as_ref().zip(sw.portal_tls_port).map(|(h, p)| format!("https://{h}:{p}/"));
    Json(json!({ "address": host, "url": plain, "secure_url": secure, "qr_svg": plain.as_deref().and_then(qr_svg), "swarm": sw.name }))
}

/// A QR code of `text`, as an SVG (black on white, with the quiet zone scanners need).
fn qr_svg(text: &str) -> Option<String> {
    use qrcode::render::svg;
    let code = qrcode::QrCode::with_error_correction_level(text.as_bytes(), qrcode::EcLevel::M).ok()?;
    Some(code.render::<svg::Color>().min_dimensions(220, 220).dark_color(svg::Color("#000000")).light_color(svg::Color("#ffffff")).quiet_zone(true).build())
}

/// Remove a device from the swarm: withdraw its approval (it needs the passphrase to join
/// again), let it finish its work and leave, and drop it from the roster.
#[derive(Deserialize, Default)]
struct LeaveReq {
    /// Leave at once, even if that loses the swarm's only copy of a model.
    #[serde(default)]
    now: bool,
}

fn leave_req(body: &axum::body::Bytes) -> Result<LeaveReq, (StatusCode, String)> {
    if body.iter().all(u8::is_ascii_whitespace) {
        return Ok(LeaveReq::default());
    }
    serde_json::from_slice(body).map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))
}

/// Remove `id`, unless it holds the swarm's only copy of a model: then copy those elsewhere
/// first (202, and it leaves once they are in place), or, if no device has room, say which
/// would be lost (409) unless `now`.
fn remove_or_hand_over(shared: &Shared, sw: &mut crate::coordinator::Swarm, id: NodeId, drain_after: Duration, now: bool) -> Result<axum::response::Response, (StatusCode, String)> {
    use axum::response::IntoResponse;
    if !now && id != sw.coordinator && sw.nodes.contains_key(&id) {
        match crate::handover::plan(sw, &id) {
            Ok(copies) if !copies.is_empty() => {
                let started = crate::handover::start(shared, sw, &id, copies, drain_after);
                return Ok((StatusCode::ACCEPTED, Json(json!({ "handover": started, "leaving": id }))).into_response());
            }
            Ok(_) => {}
            Err(lost) => {
                return Ok((StatusCode::CONFLICT, Json(json!({ "error": "no device has room for the swarm's only copy of these models", "models": lost }))).into_response());
            }
        }
    }
    remove_device(sw, id, drain_after).map(IntoResponse::into_response)
}

async fn remove(State(shared): State<Shared>, Path(id): Path<String>, body: axum::body::Bytes) -> Result<axum::response::Response, (StatusCode, String)> {
    let req = leave_req(&body)?;
    let mut sw = shared.lock().unwrap();
    remove_or_hand_over(&shared, &mut sw, NodeId(id), Duration::ZERO, req.now)
}

/// Models being copied off leaving devices, newest first.
/// Where everything is: each device's part of the running model, the model files it keeps (and
/// which it alone has), and everything being copied right now (parts of the running model,
/// handovers, downloads), with progress.
async fn swarm_map(State(shared): State<Shared>) -> Json<Value> {
    let mut sw = shared.lock().unwrap();
    // Each running model (copies folded into it): how it is split or copied. The dashboard shows
    // one at a time, with the models' names to switch between them.
    let model_json = |sw: &crate::coordinator::Swarm, p: &pipeline::Pipeline| {
        json!({
            "name": p.model, "display": crate::models::display_name(&p.model), "n_layer": p.n_layer, "ready": p.ready(), "failure": p.failure(),
            "stages": p.stages.iter().map(|s| json!({ "node": s.node, "layers": [s.layer_start, s.layer_end], "status": s.status, "need_bytes": s.need_bytes, "device": s.device })).collect::<Vec<_>>(),
            "busy": p.head.as_ref().map(|h| h.active()).unwrap_or(0),
            // Where the time goes, per word lately: each device's part, and the whole trip round
            // the ring (the rest of it is the network).
            "timing": json!({
                "round_ms": p.local_stats.as_ref().and_then(|s| s.round_ms()),
                "stages": p.stages.iter().enumerate().map(|(i, s)| json!({
                    "node": s.node,
                    "ms": if i == 0 { p.local_stats.as_ref().and_then(|st| st.decode_ms()) } else { s.ms },
                    // How close the model comes to f16's limit between devices (0.9.9 scales past it).
                    "sent_max": if i == 0 { p.local_stats.as_ref().and_then(|st| st.sent_max()).map(|v| v.min(f32::MAX)) } else { s.sent_max },
                })).collect::<Vec<_>>(),
            }),
            // Devices running a whole copy of it (they answer requests too).
            "copies": sw.pipelines.iter().filter(|c| c.group == p.group && c.epoch != p.epoch).flat_map(|c| {
                let busy = c.head.as_ref().map(|h| h.active()).unwrap_or(0);
                let state = if c.failure().is_some() { "failed" } else if c.ready() { "ready" } else { "loading" };
                c.stages.iter().filter(|s| s.layer_end > s.layer_start).map(move |s| json!({ "node": s.node, "device": s.device, "busy": busy, "state": state, "need_bytes": s.need_bytes }))
            }).collect::<Vec<_>>(),
        })
    };
    let models: Vec<Value> = sw.models().into_iter().map(|p| model_json(&sw, p)).collect();
    // `model`: the first (dashboards before 0.9.10 read only that).
    let model = models.first().cloned();
    let devices: Vec<Value> = sw
        .nodes
        .iter()
        .map(|(id, e)| {
            let alone: Vec<String> = crate::handover::only_copies(&sw, id).into_iter().map(|m| m.id).collect();
            json!({
                "id": id,
                "online": e.tx.is_some() || *id == sw.coordinator,
                "budget_bytes": crate::neighbour::ram_budget(&e.report.policy, e.report.info.ram_available_bytes, e.report.info.ram_total_bytes),
                "models": e.models.iter().map(|m| json!({ "name": m.name, "display": crate::models::display_name(&m.name), "size": m.size, "only_copy": alone.contains(&m.id) })).collect::<Vec<_>>(),
            })
        })
        .collect();
    let mut transfers: Vec<Value> = Vec::new();
    for p in &sw.pipelines {
        for s in &p.stages {
            if let pipeline::StageStatus::Fetching { done_bytes, total_bytes } = s.status {
                transfers.push(json!({ "kind": "part", "key": format!("part:{}:{}", p.epoch, s.node), "to": s.node, "what": p.model, "layers": [s.layer_start, s.layer_end], "done": done_bytes, "total": total_bytes }));
            }
        }
    }
    for h in sw.handovers.iter().filter(|h| h.state == "copying") {
        transfers.push(json!({ "kind": "handover", "key": format!("handover:{}:{}:{}", h.from, h.to, h.name), "from": h.from, "to": h.to, "what": h.name, "done": h.done, "total": h.size }));
    }
    for d in crate::models::downloads().into_iter().filter(|d| d.state == "downloading" || d.state == "verifying") {
        transfers.push(json!({ "kind": "download", "key": format!("download:{}", d.file), "to": sw.coordinator, "what": d.file, "done": d.done, "total": d.total, "state": d.state }));
    }
    // How fast each is going (bytes per second), and the seconds left at that speed.
    for t in transfers.iter_mut() {
        let (done, total) = (t["done"].as_u64().unwrap_or(0), t["total"].as_u64().unwrap_or(0));
        if let Some(r) = sw.rates.sample(t["key"].as_str().unwrap_or(""), done).filter(|r| *r > 0.0) {
            t["bytes_per_s"] = json!(r.round());
            t["secs_left"] = json!((total.saturating_sub(done) as f64 / r).round());
        }
    }
    Json(json!({ "model": model, "models": models, "devices": devices, "transfers": transfers }))
}

/// What the swarm would lose without a device: the models only it holds, its part of the running
/// model, and whether the planner could still place the model on the others (and how fast).
#[derive(Deserialize)]
struct ImpactQuery {
    /// Which running model to ask about (the swarm map's selected one); default the first.
    model: Option<String>,
}

async fn device_impact(State(shared): State<Shared>, Path(id): Path<String>, Query(q): Query<ImpactQuery>) -> ApiResult {
    let sw = shared.lock().unwrap();
    let id = NodeId(id);
    let e = sw.nodes.get(&id).ok_or((StatusCode::NOT_FOUND, format!("unknown device {id}")))?;
    let only: Vec<Value> = crate::handover::only_copies(&sw, &id).into_iter().map(|m| json!({ "name": m.name, "size": m.size })).collect();
    let budget = crate::neighbour::ram_budget(&e.report.policy, e.report.info.ram_available_bytes, e.report.info.ram_total_bytes);
    let mut model = Value::Null;
    let running = sw.models();
    if let Some(p) = q.model.as_deref().and_then(|n| running.iter().find(|p| p.model == n)).or(running.first()).copied() {
        let stage = p.stages.iter().find(|s| s.node == id).map(|s| json!({ "layers": [s.layer_start, s.layer_end], "of": p.n_layer, "need_bytes": s.need_bytes }));
        let reports = |skip: Option<&NodeId>| -> Vec<NodeReport> {
            sw.nodes.iter().filter(|(n, x)| Some(*n) != skip && (x.tx.is_some() || **n == sw.coordinator) && x.paused.is_none()).map(|(_, x)| x.planning_report()).collect()
        };
        let plan_with = |skip| p.spec.as_ref().map(|spec| plan::plan_model_with(spec, p.n_ctx, &plan::plan_nodes(&reports(skip), Some(&sw.coordinator)), plan::Topology::Ring));
        let (now, without) = (plan_with(None), plan_with(Some(&id)));
        model = json!({
            "name": p.model,
            "stage": stage,
            "fits_without": without.as_ref().map(|w| w.feasible),
            "tok_s_now": now.as_ref().filter(|n| n.feasible).map(|n| n.decode_tok_s),
            "tok_s_without": without.as_ref().filter(|w| w.feasible).map(|w| w.decode_tok_s),
            "devices_without": without.as_ref().filter(|w| w.feasible).map(|w| w.stages.len()),
        });
    }
    Ok(Json(json!({ "id": id, "is_coordinator": id == sw.coordinator, "online": e.tx.is_some() || id == sw.coordinator, "only_copies": only, "budget_bytes": budget, "model": model })))
}

async fn handovers(State(shared): State<Shared>) -> Json<Value> {
    let sw = shared.lock().unwrap();
    Json(json!({ "handovers": sw.handovers.iter().rev().collect::<Vec<_>>() }))
}

/// A device leaving the swarm for good, from its own app (the request is signed with its key):
/// as if an admin removed it. It finishes its work and leaves; its key is no longer approved.
async fn leave(State(shared): State<Shared>, Extension(caller): Extension<Caller>, body: axum::body::Bytes) -> Result<axum::response::Response, (StatusCode, String)> {
    let req = leave_req(&body)?;
    let mut sw = shared.lock().unwrap();
    let id = match (&caller.device, caller.how) {
        (Some(d), "device") => NodeId(d.clone()),
        _ => return Err((StatusCode::BAD_REQUEST, "only a device's own app can make it leave (the coordinator stops or deletes the swarm instead)".into())),
    };
    println!("{id} is leaving the swarm");
    // This request came through the leaving device's own dashboard: answer it before telling
    // the device to go, or it can shut down before the answer gets back through it.
    remove_or_hand_over(&shared, &mut sw, id, Duration::from_millis(1500), req.now)
}

/// Remove a device; it is told to drain (finish its work and leave) after `drain_after`.
pub(crate) fn remove_device(sw: &mut crate::coordinator::Swarm, id: NodeId, drain_after: Duration) -> ApiResult {
    if id == sw.coordinator {
        return Err((StatusCode::BAD_REQUEST, "the coordinator cannot remove itself".into()));
    }
    let entry = sw.nodes.get(&id).ok_or((StatusCode::NOT_FOUND, format!("unknown node {id}")))?;
    let (key, tx) = (entry.key.clone(), entry.tx.clone());
    // An old entry of a device that is in the swarm under another name shares its key: forget
    // the entry, but keep the key approved.
    let shared_key = key.as_deref().is_some_and(|k| sw.nodes.iter().any(|(other, e)| *other != id && e.key.as_deref() == Some(k)));
    let revoked = !shared_key && key.as_deref().is_some_and(|k| sw.auth.revoke(k));
    if let Some(tx) = tx {
        if drain_after.is_zero() {
            let _ = tx.send(Message::Drain { grace_secs: 30 });
        } else {
            tokio::spawn(async move {
                tokio::time::sleep(drain_after).await;
                let _ = tx.send(Message::Drain { grace_secs: 30 });
            });
        }
    }
    sw.node_lost(&id, "removed from the swarm");
    sw.nodes.remove(&id);
    if sw.auth.profile.device_names.remove(&id.0).is_some() {
        sw.auth.save();
    }
    sw.broadcast_approved();
    println!("{id} removed from the swarm{}", if revoked { "; its key is no longer approved" } else { "" });
    Ok(Json(json!({ "removed": id, "revoked": revoked })))
}

/// Change a device's settings. Pausing, battery and priority take effect within a heartbeat;
/// RAM and CPU shares apply from the next pipeline.
#[derive(Deserialize)]
struct NameReq {
    name: String,
}

/// Give a device a name to show (its owner, or an admin). An empty name goes back to the id.
async fn set_device_name(State(shared): State<Shared>, Extension(caller): Extension<Caller>, Path(id): Path<String>, Json(req): Json<NameReq>) -> ApiResult {
    let name: String = req.name.trim().chars().filter(|c| !c.is_control()).collect();
    if name.chars().count() > 40 {
        return Err((StatusCode::BAD_REQUEST, "a device name is at most 40 characters".into()));
    }
    let id = NodeId(id);
    let mut sw = shared.lock().unwrap();
    let entry = sw.nodes.get(&id).ok_or((StatusCode::NOT_FOUND, format!("unknown device {id}")))?;
    if caller.role < Role::Admin && device_person(&sw, &id, entry).as_deref() != Some(caller.person.as_str()) {
        return Err((StatusCode::FORBIDDEN, "only the device's owner (or an admin) can rename it".into()));
    }
    let names = &mut sw.auth.profile.device_names;
    if name.is_empty() || name == id.0 {
        names.remove(&id.0);
    } else {
        names.insert(id.0.clone(), name.clone());
    }
    sw.auth.save();
    Ok(Json(json!({ "ok": true, "name": if name.is_empty() { id.0.clone() } else { name } })))
}

/// Delete the model parts a device has downloaded (not the ones its running stages use): its
/// owner or an admin. They download again when a model needs them.
async fn clear_cache(State(shared): State<Shared>, Extension(caller): Extension<Caller>, Path(id): Path<String>) -> ApiResult {
    let id = NodeId(id);
    let (keep, cache_dir) = {
        let sw = shared.lock().unwrap();
        let entry = sw.nodes.get(&id).ok_or((StatusCode::NOT_FOUND, format!("unknown node {id}")))?;
        if caller.role < Role::Admin && device_person(&sw, &id, entry).as_deref() != Some(caller.person.as_str()) {
            return Err((StatusCode::FORBIDDEN, "only the device's owner (or an admin) can clear its stored parts".into()));
        }
        if id != sw.coordinator {
            if !entry.build.as_ref().is_some_and(|b| b.features.iter().any(|f| f == "cacheclear")) {
                return Err((StatusCode::CONFLICT, format!("{id} runs an older Clamor: update it first")));
            }
            let tx = entry.tx.clone().ok_or((StatusCode::CONFLICT, format!("{id} is offline")))?;
            let _ = tx.send(Message::ClearCache);
            return Ok(Json(json!({ "ok": true, "sent": true })));
        }
        (sw.pipelines.iter().filter_map(|p| p.local_path.clone()).collect::<Vec<_>>(), sw.engine.cache_dir.clone())
    };
    let (n, bytes) = tokio::task::spawn_blocking(move || {
        let r = crate::cache::clear(&cache_dir, &keep);
        (r, crate::cache::size(&cache_dir))
    })
    .await
    .map(|(r, left)| {
        if let Some(e) = shared.lock().unwrap().nodes.get_mut(&id) {
            e.cache_bytes = Some(left);
        }
        r
    })
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(json!({ "ok": true, "files": n, "bytes": bytes })))
}

async fn set_policy(State(shared): State<Shared>, Extension(caller): Extension<Caller>, Path(id): Path<String>, Json(policy): Json<Policy>) -> ApiResult {
    crate::neighbour::validate(&policy).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    let id = NodeId(id);
    let mut sw = shared.lock().unwrap();
    // A device's settings are its owner's to change (or an admin's).
    if caller.role < Role::Admin {
        let entry = sw.nodes.get(&id).ok_or((StatusCode::NOT_FOUND, format!("unknown node {id}")))?;
        if device_person(&sw, &id, entry).as_deref() != Some(caller.person.as_str()) {
            return Err((StatusCode::FORBIDDEN, "only the device's owner (or an admin) can change its settings".into()));
        }
    }
    let is_coordinator = id == sw.coordinator;
    let swarm_id = sw.auth.profile.swarm_id.clone();
    let entry = sw.nodes.get_mut(&id).ok_or((StatusCode::NOT_FOUND, format!("unknown node {id}")))?;
    entry.report.policy = policy;
    if is_coordinator {
        // This device: remember here (pausing is picked up by monitor_self; priority and shares
        // apply to the next pipeline).
        crate::neighbour::save_settings(&swarm_id, &policy);
        return Ok(Json(json!({ "ok": true, "note": entry.settings_note })));
    }
    if let Some(tx) = &entry.tx {
        let _ = tx.send(Message::SetPolicy { policy });
    }
    // A remote device reports any note with its next heartbeat; the stored one is stale.
    Ok(Json(json!({ "ok": true, "note": null })))
}

fn pipeline_json(p: &pipeline::Pipeline) -> Value {
    json!({ "pipeline": p, "ready": p.ready(), "failure": p.failure() })
}

/// The first running model (as before), and every running model in "pipelines".
async fn pipeline_status(State(shared): State<Shared>) -> Json<Value> {
    let sw = shared.lock().unwrap();
    let mut v = sw.pipeline().map(pipeline_json).unwrap_or(json!({ "pipeline": null, "ready": false }));
    v["pipelines"] = json!(sw.pipelines.iter().map(pipeline_json).collect::<Vec<_>>());
    Json(v)
}

/// Speculative decoding on or off for the running model (`{"on": false}`), while it runs.
async fn set_drafting(State(shared): State<Shared>, Json(req): Json<Value>) -> ApiResult {
    let on = req["on"].as_bool().ok_or((StatusCode::BAD_REQUEST, "on is true or false".to_string()))?;
    let mut sw = shared.lock().unwrap();
    let p = sw.pipeline_mut().ok_or((StatusCode::NOT_FOUND, "no model is running".to_string()))?;
    if p.draft_model.is_none() {
        return Err((StatusCode::CONFLICT, "this model has no draft model (none of the same family on the coordinator)".into()));
    }
    if let Some(h) = &p.head {
        h.set_drafting(on);
    }
    p.drafting = on;
    Ok(Json(json!({ "ok": true, "on": on })))
}

/// Set up a pipeline: `{"model": "x.gguf", "stages": [{"node": "a", "layers": [0, 16]}, ...]}`.
/// Without `stages`, the planner picks a layout from mustered devices. Returns at once; poll
/// GET /api/pipeline until `ready` (or `failure`).
async fn pipeline_start(State(shared): State<Shared>, Json(req): Json<PipelineRequest>) -> ApiResult {
    pipeline::start(&shared, req).await.map_err(|e| (StatusCode::BAD_REQUEST, format!("{e:#}")))?;
    let sw = shared.lock().unwrap();
    // The one just started (the newest).
    Ok(Json(sw.pipelines.last().map(pipeline_json).unwrap_or(Value::Null)))
}

#[derive(Deserialize)]
struct StopQuery {
    /// Stop only this running model; without it, every one.
    epoch: Option<u32>,
}

async fn pipeline_stop(State(shared): State<Shared>, Query(q): Query<StopQuery>) -> Json<Value> {
    let mut sw = shared.lock().unwrap();
    let gone: Vec<pipeline::Pipeline> = match q.epoch {
        Some(e) => {
            // A model's first stops it with all its copies; a copy stops on its own, and its
            // device is left alone for a while (else a new copy would start there).
            let (gone, keep): (Vec<_>, Vec<_>) = std::mem::take(&mut sw.pipelines).into_iter().partition(|p| p.epoch == e || p.group == e);
            sw.pipelines = keep;
            for p in gone.iter().filter(|p| p.group != p.epoch) {
                for s in p.stages.iter().filter(|s| s.layer_end > s.layer_start) {
                    sw.copy_backoff.insert((p.group, s.node.clone()), std::time::Instant::now());
                }
            }
            sw.copy_groups.remove(&e);
            gone
        }
        None => {
            sw.copy_groups.clear();
            std::mem::take(&mut sw.pipelines)
        }
    };
    let epochs: Vec<u32> = gone.iter().map(|p| p.epoch).collect();
    for p in gone {
        pipeline::release(&mut sw, p);
    }
    Json(json!({ "released_epoch": epochs.first(), "released": epochs }))
}

#[derive(Deserialize)]
struct GenerateRequest {
    /// Prompt token ids (a text interface arrives with the tokenizer).
    tokens: Vec<u32>,
    max_new: Option<u32>,
}

/// Cancels the request in the ring if the HTTP client goes away mid-generation.

/// The running pipeline's head, its epoch, context length and tokenizer, if it can take requests.
/// What a model that is not ready yet is doing, in plain words: who is downloading their part
/// (and how far along), or loading it.
fn loading_message(sw: &crate::coordinator::Swarm, p: &crate::pipeline::Pipeline) -> String {
    use crate::pipeline::StageStatus;
    let name = |id: &NodeId| sw.auth.profile.device_names.get(&id.0).cloned().unwrap_or_else(|| id.0.clone());
    let model = p.model.trim_end_matches(".gguf");
    let mut parts: Vec<String> = Vec::new();
    for s in &p.stages {
        match &s.status {
            StageStatus::Fetching { done_bytes, total_bytes } if *total_bytes > 0 => parts.push(format!(
                "{} is downloading its part ({}%, {:.1} of {:.1} GB{})",
                name(&s.node),
                done_bytes * 100 / total_bytes,
                *done_bytes as f64 / 1e9,
                *total_bytes as f64 / 1e9,
                sw.rates.rate(&format!("part:{}:{}", p.epoch, s.node)).filter(|r| *r > 0.0).map(|r| format!(", {}", crate::rates::describe(r, total_bytes - done_bytes))).unwrap_or_default()
            )),
            StageStatus::Fetching { .. } => parts.push(format!("{} is downloading its part", name(&s.node))),
            StageStatus::Loading => parts.push(format!("{} is loading its part", name(&s.node))),
            StageStatus::Connecting { .. } => parts.push(format!("{} is connecting to the others", name(&s.node))),
            _ => {}
        }
    }
    if parts.is_empty() {
        format!("{model} is still starting; try again in a moment")
    } else {
        format!("{model} is still starting: {}. Try again when it is ready (Models shows its progress).", parts.join("; "))
    }
}

pub(crate) fn ready_pipeline(shared: &Shared) -> Result<(HeadHandle, u32, u32, Option<Arc<Tokenizer>>), (StatusCode, String)> {
    ready_pipeline_for(shared, None)
}

/// `ready_pipeline` for the model `want` names (a chat's choice, an app's "model"); the first
/// running model that writes when it names none that runs.
pub(crate) fn ready_pipeline_for(shared: &Shared, want: Option<&str>) -> Result<(HeadHandle, u32, u32, Option<Arc<Tokenizer>>), (StatusCode, String)> {
    ready_kind(shared, want, false)
}

/// The same for an embedding model (/v1/embeddings, document search): the one `want` names, else
/// the first running one.
pub(crate) fn ready_embedder_for(shared: &Shared, want: Option<&str>) -> Result<(HeadHandle, u32, u32, Option<Arc<Tokenizer>>), (StatusCode, String)> {
    ready_kind(shared, want, true)
}

fn ready_kind(shared: &Shared, want: Option<&str>, embedding: bool) -> Result<(HeadHandle, u32, u32, Option<Arc<Tokenizer>>), (StatusCode, String)> {
    let sw = shared.lock().unwrap();
    let named = want.and_then(|w| sw.model_named(w));
    if let Some(p) = named.filter(|p| p.embedding != embedding) {
        let name = crate::models::display_name(&p.model);
        let why = if embedding { format!("{name} writes text; it does not make embeddings: start an embedding model (Models, Embedding)") } else { format!("{name} is an embedding model: it turns text into numbers for search and cannot write. Pick a chat model.") };
        return Err((StatusCode::BAD_REQUEST, why));
    }
    let p = named
        .or_else(|| sw.models().into_iter().find(|p| p.embedding == embedding))
        .ok_or_else(|| (StatusCode::SERVICE_UNAVAILABLE, if embedding { "no embedding model is running: start one (Models, Embedding)".to_string() } else { "no pipeline: POST /api/pipeline first".to_string() }))?;
    // The copy of the model that will answer soonest (the model itself when it has no copies).
    if let Some(c) = crate::copies::pick(&sw, p.group) {
        return Ok((c.head.clone().unwrap(), c.epoch, c.n_ctx, c.tokenizer.clone()));
    }
    if let Some(f) = p.failure() {
        return Err((StatusCode::SERVICE_UNAVAILABLE, format!("pipeline failed: {f}")));
    }
    if !p.ready() {
        return Err((StatusCode::SERVICE_UNAVAILABLE, loading_message(&sw, p)));
    }
    // A paused device (on battery, owner busy) takes no new requests; running ones finish.
    if let Some((s, why)) = p.paused_stage(&sw) {
        return Err((StatusCode::SERVICE_UNAVAILABLE, format!("paused: {} is not taking work right now ({why})", s.node)));
    }
    Ok((p.head.clone().unwrap(), p.epoch, p.n_ctx, p.tokenizer.clone()))
}




async fn generate(State(shared): State<Shared>, Json(g): Json<GenerateRequest>) -> ApiResult {
    let (head, epoch, _, _) = ready_pipeline(&shared)?;
    let r = crate::generate::run(head, g.tokens, g.max_new.unwrap_or(64).min(1 << 16), None).await;
    Ok(Json(json!({ "tokens": r.tokens, "done": r.done, "error": r.error, "epoch": epoch, "ms": r.ms, "first_token_ms": r.first_token_ms, "decode_tok_s": r.decode_tok_s })))
}

#[derive(Deserialize)]
struct ChatRequest {
    messages: Vec<ChatMessage>,
    max_new: Option<u32>,
}

/// `{"messages": [{"role": "user", "content": "Hi"}]}` -> the assistant's reply as text, using
/// the model's own chat template and tokenizer.
async fn chat(State(shared): State<Shared>, Json(c): Json<ChatRequest>) -> ApiResult {
    let (head, epoch, n_ctx, tok) = ready_pipeline(&shared)?;
    let tok = tok.ok_or((StatusCode::NOT_IMPLEMENTED, "this model's tokenizer is not supported yet; use /api/generate with token ids".to_string()))?;
    if c.messages.is_empty() {
        return Err((StatusCode::BAD_REQUEST, "messages is empty".into()));
    }
    let prompt = encode_chat(&tok, &c.messages).map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
    let room = n_ctx.saturating_sub(prompt.len() as u32);
    if room == 0 {
        return Err((StatusCode::BAD_REQUEST, format!("the conversation is {} tokens; the context holds {n_ctx}", prompt.len())));
    }
    let r = crate::generate::run(head, prompt.clone(), c.max_new.unwrap_or(512).min(room), Some(tok.clone())).await;
    let text = tok.decode(&r.tokens, true);
    Ok(Json(json!({
        "message": { "role": "assistant", "content": text },
        "done": r.done, "error": r.error, "epoch": epoch,
        "prompt_tokens": prompt.len(), "completion_tokens": r.tokens.len(),
        "ms": r.ms, "first_token_ms": r.first_token_ms, "decode_tok_s": r.decode_tok_s,
    })))
}

// ---------------------------------------------------------------- signing in, and people

fn person_json(sw: &crate::coordinator::Swarm, p: &crate::people::Person) -> Value {
    let devices: Vec<String> = sw.auth.profile.approved.iter().filter(|d| d.person == p.id).map(|d| d.name.clone()).collect();
    let devices = if p.role == Role::Owner { std::iter::once(sw.coordinator.0.clone()).chain(devices).collect() } else { devices };
    json!({ "id": p.id, "name": p.name, "role": p.role, "has_pin": p.pin.is_some(), "devices": devices })
}

async fn me(State(shared): State<Shared>, Extension(caller): Extension<Caller>) -> Json<Value> {
    let sw = shared.lock().unwrap();
    let pending = if caller.how != "session" || true { sw.auth.signins.iter().filter(|s| s.approved_by.is_none() && !s.declined && s.created_unix + crate::people::SIGNIN_SECS > unix_now()).count() } else { 0 };
    let has_pin = sw.auth.profile.person(&caller.person).is_some_and(|p| p.pin.is_some());
    let reply_style = sw.auth.profile.person(&caller.person).and_then(|p| p.reply_style.clone()).unwrap_or_else(|| "stream".into());
    Json(json!({ "id": caller.person, "name": caller.name, "role": caller.role, "how": caller.how, "device": caller.device, "has_pin": has_pin, "pending_signins": pending, "swarm": sw.name, "reply_style": reply_style, "online": sw.auth.profile.person(&caller.person).is_some_and(|p| p.online),
        "mcp": sw.auth.profile.person(&caller.person).map(|p| p.mcp.clone()).unwrap_or_default(),
        "last_model": sw.auth.profile.person(&caller.person).and_then(|p| p.last_model.clone()),
        "answer_style": sw.auth.profile.person(&caller.person).and_then(|p| p.answer_style.clone()).unwrap_or_else(|| "balanced".into()),
        "thinking": sw.auth.profile.person(&caller.person).and_then(|p| p.thinking).unwrap_or(true),
        "effort": sw.auth.profile.person(&caller.person).and_then(|p| p.effort.clone()),
        // Where tools on the network reach the OpenAI-compatible API (with an API key).
        "api_url": format!("http://{}:{}/v1", sw.join_hint.split(':').next().filter(|h| !h.is_empty()).unwrap_or("<coordinator>"), PORTAL_PORT.get().copied().unwrap_or(7421)) }))
}

/// The caller's API keys (names and hints only; a key is shown once, when made).
async fn list_keys(State(shared): State<Shared>, Extension(caller): Extension<Caller>) -> Json<Value> {
    let sw = shared.lock().unwrap();
    let keys: Vec<Value> = sw.auth.profile.person(&caller.person).map(|p| p.api_keys.iter().map(|k| json!({ "id": k.id, "name": k.name, "hint": k.hint, "created_unix": k.created_unix })).collect()).unwrap_or_default();
    Json(json!({ "keys": keys }))
}

#[derive(Deserialize)]
struct NewKeyReq {
    #[serde(default)]
    name: String,
}

async fn new_key(State(shared): State<Shared>, Extension(caller): Extension<Caller>, Json(req): Json<NewKeyReq>) -> ApiResult {
    if caller.how == "api" {
        return Err((StatusCode::FORBIDDEN, "API keys cannot make API keys".into()));
    }
    let mut sw = shared.lock().unwrap();
    let p = sw.auth.profile.people.iter_mut().find(|p| p.id == caller.person).ok_or((StatusCode::NOT_FOUND, "no such person".into()))?;
    if p.api_keys.len() >= 20 {
        return Err((StatusCode::BAD_REQUEST, "at most 20 API keys per person: delete one first".into()));
    }
    let name = if req.name.trim().is_empty() { "API key".to_string() } else { req.name.trim().to_string() };
    let (key, rec) = crate::people::new_api_key(&name);
    let id = rec.id.clone();
    p.api_keys.push(rec);
    sw.auth.save();
    Ok(Json(json!({ "id": id, "name": name, "key": key })))
}

async fn delete_key(State(shared): State<Shared>, Extension(caller): Extension<Caller>, Path(id): Path<String>) -> ApiResult {
    let mut sw = shared.lock().unwrap();
    let p = sw.auth.profile.people.iter_mut().find(|p| p.id == caller.person).ok_or((StatusCode::NOT_FOUND, "no such person".into()))?;
    let before = p.api_keys.len();
    p.api_keys.retain(|k| k.id != id);
    if p.api_keys.len() == before {
        return Err((StatusCode::NOT_FOUND, "no such key".into()));
    }
    sw.auth.save();
    Ok(Json(json!({ "ok": true })))
}

#[derive(Deserialize)]
struct PinReq {
    pin: String,
}

async fn set_pin(State(shared): State<Shared>, Extension(caller): Extension<Caller>, Json(req): Json<PinReq>) -> ApiResult {
    crate::people::valid_pin(&req.pin).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    let hashed = tokio::task::spawn_blocking(move || crate::people::hash_pin(&req.pin)).await.map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let mut sw = shared.lock().unwrap();
    let auth = &mut sw.auth;
    let p = auth.profile.people.iter_mut().find(|p| p.id == caller.person).ok_or((StatusCode::NOT_FOUND, "no such person".to_string()))?;
    p.pin = Some(hashed);
    auth.save();
    Ok(Json(json!({ "ok": true })))
}

fn cookie_header(token: &str, via: crate::access::Via) -> String {
    let secure = if via == crate::access::Via::Tls { "; Secure" } else { "" };
    format!("{}={token}; Path=/; HttpOnly; SameSite=Strict; Max-Age={}{secure}", crate::access::SESSION_COOKIE, crate::people::SESSION_DAYS * 86_400)
}

async fn logout(State(shared): State<Shared>, headers: axum::http::HeaderMap) -> axum::response::Response {
    use axum::response::IntoResponse;
    if let Some(t) = crate::access::session_token(&headers) {
        let mut sw = shared.lock().unwrap();
        let (dir, id) = (sw.auth.config_dir.clone(), sw.auth.profile.swarm_id.clone());
        sw.auth.sessions.end(&t, &dir, &id);
    }
    ([(axum::http::header::SET_COOKIE, format!("{}=; Path=/; Max-Age=0", crate::access::SESSION_COOKIE))], Json(json!({ "ok": true }))).into_response()
}

/// A browser asks to sign in: it gets a code to show, which someone signed in approves.
#[derive(Deserialize, Default)]
struct StartReq {
    /// The browser's previous request (a reload): withdrawn, so it does not linger on others' screens.
    #[serde(default)]
    replaces: Option<String>,
}

async fn login_start(State(shared): State<Shared>, Extension(peer): Extension<std::net::SocketAddr>, body: axum::body::Bytes) -> Json<Value> {
    let req: StartReq = serde_json::from_slice(&body).unwrap_or_default();
    let mut sw = shared.lock().unwrap();
    let now = unix_now();
    sw.auth.signins.retain(|s| s.created_unix + crate::people::SIGNIN_SECS > now && Some(&s.id) != req.replaces.as_ref());
    sw.auth.signins.truncate(20);
    let s = crate::people::PendingSignIn { id: hex::encode(crate::auth::random_bytes::<16>()), code: crate::people::six_digits(), created_unix: now, approved_by: None, from: peer.ip().to_string(), declined: false };
    let out = json!({ "id": s.id, "code": s.code, "expires_in": crate::people::SIGNIN_SECS });
    sw.auth.signins.push(s);
    Json(out)
}

#[derive(Deserialize)]
struct PollQuery {
    id: String,
}

/// The browser waits for approval; once approved it gets its session cookie (once).
async fn login_poll(State(shared): State<Shared>, Extension(via): Extension<crate::access::Via>, Query(q): Query<PollQuery>) -> axum::response::Response {
    use axum::response::IntoResponse;
    let mut sw = shared.lock().unwrap();
    let now = unix_now();
    let Some(i) = sw.auth.signins.iter().position(|s| s.id == q.id && s.created_unix + crate::people::SIGNIN_SECS > now) else {
        return (StatusCode::GONE, "this sign-in code has expired: start again").into_response();
    };
    if sw.auth.signins[i].declined {
        sw.auth.signins.remove(i);
        return (StatusCode::FORBIDDEN, "this sign-in was rejected on another device").into_response();
    }
    let Some(person) = sw.auth.signins[i].approved_by.clone() else {
        return Json(json!({ "approved": false })).into_response();
    };
    sw.auth.signins.remove(i);
    let (dir, sid) = (sw.auth.config_dir.clone(), sw.auth.profile.swarm_id.clone());
    let token = sw.auth.sessions.create(&person, now, &dir, &sid);
    ([(axum::http::header::SET_COOKIE, cookie_header(&token, via))], Json(json!({ "approved": true }))).into_response()
}

#[derive(Deserialize)]
struct PinLogin {
    name: String,
    pin: String,
    /// This browser's pending code request: withdrawn once the PIN signs it in.
    #[serde(default)]
    signin: Option<String>,
}

async fn login_pin(State(shared): State<Shared>, Extension(via): Extension<crate::access::Via>, Json(req): Json<PinLogin>) -> axum::response::Response {
    use axum::response::IntoResponse;
    let now = unix_now();
    let found = {
        let sw = shared.lock().unwrap();
        sw.auth.profile.people.iter().find(|p| p.name.eq_ignore_ascii_case(req.name.trim())).map(|p| (p.id.clone(), p.pin.clone(), sw.auth.pins.locked(&p.id, now)))
    };
    let Some((person, Some(stored), locked)) = found else {
        return (StatusCode::UNAUTHORIZED, "no one by that name has a PIN: sign in with a code instead").into_response();
    };
    if locked {
        return (StatusCode::TOO_MANY_REQUESTS, "too many wrong PINs: wait 15 minutes, or sign in with a code").into_response();
    }
    let pin = req.pin.clone();
    let ok = tokio::task::spawn_blocking(move || crate::people::check_pin(&stored, &pin)).await.unwrap_or(false);
    let mut sw = shared.lock().unwrap();
    if !ok {
        sw.auth.pins.failed(&person, now);
        return (StatusCode::UNAUTHORIZED, "wrong PIN").into_response();
    }
    sw.auth.pins.succeeded(&person);
    let (dir, sid) = (sw.auth.config_dir.clone(), sw.auth.profile.swarm_id.clone());
    if let Some(id) = &req.signin {
        sw.auth.signins.retain(|s| &s.id != id);
    }
    let token = sw.auth.sessions.create(&person, now, &dir, &sid);
    ([(axum::http::header::SET_COOKIE, cookie_header(&token, via))], Json(json!({ "ok": true }))).into_response()
}

/// Sign-in codes waiting for approval (for the "Approve sign-in" prompt).
async fn login_pending(State(shared): State<Shared>) -> Json<Value> {
    let sw = shared.lock().unwrap();
    let now = unix_now();
    // Name the device the browser is on when it is one of the swarm's (same address), or this
    // computer: "on Living room PC" says more than an IP address.
    let list: Vec<Value> = sw
        .auth
        .signins
        .iter()
        .filter(|s| s.approved_by.is_none() && !s.declined && s.created_unix + crate::people::SIGNIN_SECS > now)
        .map(|s| {
            let ip: Option<std::net::IpAddr> = s.from.parse().ok();
            let local = ip.is_some_and(|ip| ip.is_loopback() || sw.nodes.values().any(|n| n.coord_ip == Some(ip)));
            let device = ip.and_then(|ip| sw.nodes.iter().find(|(_, n)| n.peer_ip == Some(ip)).map(|(id, _)| id.0.clone()));
            json!({ "id": s.id, "code": s.code, "from": s.from, "device": device, "local": local, "age_secs": now - s.created_unix })
        })
        .collect();
    Json(json!({ "pending": list }))
}

#[derive(Deserialize)]
struct ApproveReq {
    /// The code the browser shows (what the person compares).
    code: String,
}

/// Approve a browser's sign-in: it signs in as the person approving.
async fn login_approve(State(shared): State<Shared>, Extension(caller): Extension<Caller>, Json(req): Json<ApproveReq>) -> ApiResult {
    let mut sw = shared.lock().unwrap();
    let now = unix_now();
    let want: String = req.code.chars().filter(|c| c.is_ascii_digit()).collect();
    let s = sw
        .auth
        .signins
        .iter_mut()
        .find(|s| s.approved_by.is_none() && !s.declined && s.created_unix + crate::people::SIGNIN_SECS > now && s.code.chars().filter(|c| c.is_ascii_digit()).collect::<String>() == want)
        .ok_or((StatusCode::NOT_FOUND, "no browser is waiting with that code".to_string()))?;
    s.approved_by = Some(caller.person.clone());
    println!("{} approved a sign-in from {}", caller.name, s.from);
    Ok(Json(json!({ "ok": true })))
}

/// "Not me": turn a browser's sign-in down. Anyone signed in can (it only ever stops a sign-in).
async fn login_decline(State(shared): State<Shared>, Extension(caller): Extension<Caller>, Json(req): Json<ApproveReq>) -> ApiResult {
    let mut sw = shared.lock().unwrap();
    let want: String = req.code.chars().filter(|c| c.is_ascii_digit()).collect();
    let s = sw
        .auth
        .signins
        .iter_mut()
        .find(|s| s.approved_by.is_none() && !s.declined && s.code.chars().filter(|c| c.is_ascii_digit()).collect::<String>() == want)
        .ok_or((StatusCode::NOT_FOUND, "no browser is waiting with that code".to_string()))?;
    s.declined = true;
    println!("{} turned down a sign-in from {}", caller.name, s.from);
    Ok(Json(json!({ "ok": true })))
}

async fn people(State(shared): State<Shared>) -> Json<Value> {
    let sw = shared.lock().unwrap();
    let list: Vec<Value> = sw.auth.profile.people.iter().map(|p| person_json(&sw, p)).collect();
    Json(json!({ "people": list }))
}

#[derive(Deserialize)]
struct RoleReq {
    role: Role,
}

/// The owner makes someone an admin, or a member again. There is one owner.
async fn person_role(State(shared): State<Shared>, Path(id): Path<String>, Json(req): Json<RoleReq>) -> ApiResult {
    if req.role == Role::Owner {
        return Err((StatusCode::BAD_REQUEST, "a swarm has one owner: whoever runs its coordinator".into()));
    }
    let mut sw = shared.lock().unwrap();
    let p = sw.auth.profile.people.iter_mut().find(|p| p.id == id).ok_or((StatusCode::NOT_FOUND, "no such person".to_string()))?;
    if p.role == Role::Owner {
        return Err((StatusCode::BAD_REQUEST, "the owner's role cannot change".into()));
    }
    p.role = req.role;
    let name = p.name.clone();
    sw.auth.save();
    println!("{name} is now {:?}", req.role);
    Ok(Json(json!({ "ok": true })))
}

/// Remove a person: all their devices lose their approval and leave; their sessions end.
async fn person_remove(State(shared): State<Shared>, Extension(caller): Extension<Caller>, Path(id): Path<String>) -> ApiResult {
    let mut sw = shared.lock().unwrap();
    let target = sw.auth.profile.person(&id).cloned().ok_or((StatusCode::NOT_FOUND, "no such person".to_string()))?;
    if target.role == Role::Owner {
        return Err((StatusCode::BAD_REQUEST, "the owner cannot be removed".into()));
    }
    if target.role == Role::Admin && caller.role < Role::Owner {
        return Err((StatusCode::FORBIDDEN, "only the owner can remove an admin".into()));
    }
    let keys = sw.auth.remove_person(&id);
    let gone = sw.chats.pictures_of_person(&id);
    sw.chats.remove_person(&id);
    crate::sync::forget_person(&sw.auth.config_dir, &sw.auth.profile.swarm_id, &id);
    tidy_pictures(&sw, gone);
    let gone: Vec<NodeId> = sw.nodes.iter().filter(|(_, e)| e.key.as_ref().is_some_and(|k| keys.contains(k))).map(|(n, _)| n.clone()).collect();
    for n in &gone {
        if let Some(tx) = sw.nodes.get(n).and_then(|e| e.tx.clone()) {
            let _ = tx.send(Message::Drain { grace_secs: 30 });
        }
        sw.node_lost(n, "its owner was removed from the swarm");
        sw.nodes.remove(n);
    }
    sw.broadcast_approved();
    println!("{} removed from the swarm ({} device(s))", target.name, keys.len());
    Ok(Json(json!({ "removed": id, "devices": gone })))
}

#[derive(Deserialize)]
struct NodePersonReq {
    person: String,
}

/// Move a device to another person (e.g. it joined with the passphrase as a "new person").
async fn node_person(State(shared): State<Shared>, Path(id): Path<String>, Json(req): Json<NodePersonReq>) -> ApiResult {
    let mut sw = shared.lock().unwrap();
    if sw.auth.profile.person(&req.person).is_none() {
        return Err((StatusCode::NOT_FOUND, "no such person".into()));
    }
    let key = sw.nodes.get(&NodeId(id.clone())).and_then(|e| e.key.clone()).ok_or((StatusCode::BAD_REQUEST, "only a member device can be moved".to_string()))?;
    let auth = &mut sw.auth;
    let d = auth.profile.approved.iter_mut().find(|d| d.key == key).ok_or((StatusCode::NOT_FOUND, "device not approved".to_string()))?;
    let old = std::mem::replace(&mut d.person, req.person.clone());
    // A person left with no devices (and no PIN) disappears.
    if !auth.profile.approved.iter().any(|d| d.person == old) && auth.profile.person(&old).is_some_and(|p| p.role == Role::Member && p.pin.is_none()) {
        auth.profile.people.retain(|p| p.id != old);
    }
    auth.save();
    Ok(Json(json!({ "ok": true })))
}

/// Devices asking to join (admins approve them after comparing the check code).
async fn joins(State(shared): State<Shared>) -> Json<Value> {
    let sw = shared.lock().unwrap();
    let now = unix_now();
    let list: Vec<&crate::coordinator::PendingJoin> = sw.joins.iter().filter(|j| j.decision.is_none() && j.created_unix + crate::coordinator::ASK_SECS > now).collect();
    Json(json!({ "joins": list }))
}

async fn decide_join(State(shared): State<Shared>, Extension(caller): Extension<Caller>, Path((id, decision)): Path<(String, String)>) -> ApiResult {
    let yes = match decision.as_str() {
        "approve" => true,
        "decline" => false,
        _ => return Err((StatusCode::NOT_FOUND, "approve or decline".into())),
    };
    let mut sw = shared.lock().unwrap();
    let j = sw.joins.iter_mut().find(|j| j.id == id && j.decision.is_none()).ok_or((StatusCode::NOT_FOUND, "no such request (it may have timed out)".to_string()))?;
    j.decision = Some(yes);
    println!("{} {} {}'s request to join", caller.name, if yes { "approved" } else { "declined" }, j.device);
    Ok(Json(json!({ "ok": true })))
}

// ---------------------------------------------------------------- conversations

async fn list_chats(State(shared): State<Shared>, Extension(caller): Extension<Caller>) -> Json<Value> {
    let sw = shared.lock().unwrap();
    let g = sw.chats.get(crate::chats::GROUP);
    Json(json!({ "conversations": sw.chats.list(&caller.person), "group": { "id": crate::chats::GROUP, "updated": g.map(|c| c.updated), "count": g.map(|c| c.messages.len()) } }))
}

async fn new_chat(State(shared): State<Shared>, Extension(caller): Extension<Caller>) -> Json<Value> {
    let id = shared.lock().unwrap().chats.create(&caller.person, unix_now());
    Json(json!({ "id": id }))
}

fn open_chat(sw: &crate::coordinator::Swarm, id: &str, caller: &Caller) -> Result<crate::chats::Conversation, (StatusCode, String)> {
    if !sw.chats.can_open(id, &caller.person) {
        return Err((StatusCode::NOT_FOUND, "no such conversation".into()));
    }
    Ok(sw.chats.get(id).cloned().expect("checked"))
}

async fn get_chat(State(shared): State<Shared>, Extension(caller): Extension<Caller>, Path(id): Path<String>) -> ApiResult {
    let sw = shared.lock().unwrap();
    let mut v = serde_json::to_value(open_chat(&sw, &id, &caller)?).unwrap();
    // A reply being written right now (e.g. the page was reloaded, or someone else asked).
    if let Some(g) = sw.generating.get(&id) {
        v["live"] = json!({ "text": g.progress.borrow().text, "status": g.progress.borrow().status, "approval": g.progress.borrow().approval, "asker": g.asker });
    }
    Ok(Json(v))
}

async fn delete_chat(State(shared): State<Shared>, Extension(caller): Extension<Caller>, Path(id): Path<String>) -> ApiResult {
    let mut sw = shared.lock().unwrap();
    let c = open_chat(&sw, &id, &caller)?;
    if c.owner.is_none() {
        return Err((StatusCode::BAD_REQUEST, "the group conversation cannot be deleted".into()));
    }
    let gone = sw.chats.pictures_of(&id);
    sw.chats.delete(&id);
    tidy_pictures(&sw, gone);
    Ok(Json(json!({ "ok": true })))
}

/// Pictures go with the last conversation using them (`gone`: those just deleted or cleared;
/// others no conversation uses after `pictures::UNUSED_GRACE`).
fn tidy_pictures(sw: &crate::coordinator::Swarm, gone: std::collections::HashSet<String>) {
    let (dir, in_use) = (sw.auth.config_dir.clone(), sw.chats.pictures_in_use());
    tokio::task::spawn_blocking(move || {
        let n = crate::pictures::sweep(&dir, &in_use, &gone, crate::pictures::UNUSED_GRACE);
        if n > 0 {
            println!("removed {n} picture(s) no chat uses any more");
        }
    });
}

#[derive(Deserialize)]
struct SendReq {
    content: String,
    /// Pictures sent first (POST /api/pictures).
    #[serde(default)]
    pictures: Vec<crate::pictures::PictureRef>,
}

/// Most pictures in one message.
const MAX_PICTURES: usize = 8;

/// POST /api/pictures?name=<file name>, the picture's bytes as the body: keep it (shrunk to
/// pictures::MAX_SIDE), for a message to refer to.
async fn upload_picture(State(shared): State<Shared>, Query(q): Query<std::collections::HashMap<String, String>>, body: axum::body::Bytes) -> ApiResult {
    let dir = shared.lock().unwrap().auth.config_dir.clone();
    let name = q.get("name").cloned().unwrap_or_default();
    let p = tokio::task::spawn_blocking(move || crate::pictures::save(&dir, &body, &name)).await.map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?.map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    Ok(Json(json!(p)))
}

/// GET /api/pictures/<id>: a picture kept with a chat.
async fn get_picture(State(shared): State<Shared>, Path(id): Path<String>) -> axum::response::Response {
    use axum::response::IntoResponse;
    let dir = shared.lock().unwrap().auth.config_dir.clone();
    match crate::pictures::load(&dir, &id) {
        Some((bytes, mime)) => ([(axum::http::header::CONTENT_TYPE, mime), (axum::http::header::CACHE_CONTROL, "private, max-age=31536000, immutable")], bytes).into_response(),
        None => (StatusCode::NOT_FOUND, "no such picture").into_response(),
    }
}




/// Add a message to a conversation; the model's reply comes back as it is written, one JSON
/// object per line (see `generate::progress_body`). The reply is written (and saved) even if
/// the asker goes away; POST .../stop ends it early.
async fn send_chat(State(shared): State<Shared>, Extension(caller): Extension<Caller>, Path(id): Path<String>, Json(req): Json<SendReq>) -> Result<axum::response::Response, (StatusCode, String)> {
    use crate::generate::{progress_body, Generation, Progress};
    let content = req.content.trim().to_string();
    if content.is_empty() && req.pictures.is_empty() {
        return Err((StatusCode::BAD_REQUEST, "say something".into()));
    }
    if req.pictures.len() > MAX_PICTURES {
        return Err((StatusCode::BAD_REQUEST, format!("up to {MAX_PICTURES} pictures in a message")));
    }
    let dir = shared.lock().unwrap().auth.config_dir.clone();
    if let Some(p) = req.pictures.iter().find(|p| crate::pictures::load(&dir, &p.id).is_none()) {
        return Err((StatusCode::BAD_REQUEST, format!("picture {} was not uploaded", p.id)));
    }
    let pictures = req.pictures;
    let (tx, rx) = tokio::sync::watch::channel(Progress::default());
    let stop = Arc::new(tokio::sync::Notify::new());
    let approval: crate::generate::Approval = Default::default();
    let conv = {
        let mut sw = shared.lock().unwrap();
        open_chat(&sw, &id, &caller)?;
        if sw.generating.contains_key(&id) {
            return Err((StatusCode::CONFLICT, "the model is still answering the last message".into()));
        }
        sw.chats.append(&id, crate::chats::ChatMsg { role: "user".into(), content, by: Some(caller.name.clone()), at: unix_now(), tok_s: None, error: None, stopped: false, pictures, ..Default::default() });
        // Answering from now on (reading long documents first can take a while): Stop works,
        // and a second message waits.
        sw.generating.insert(id.clone(), Generation { asker: caller.person.clone(), stop: stop.clone(), progress: rx.clone(), approval: approval.clone() });
        sw.chats.get(&id).cloned().expect("exists")
    };
    // The reply is prepared and written in its own task: the progress stream starts at once.
    tokio::spawn(answer(shared, id, caller, conv, tx, stop, approval));
    Ok(progress_body(rx))
}

/// Prepare and write the reply to the last message of `conv` (send_chat).
async fn answer(shared: Shared, id: String, caller: Caller, conv: crate::chats::Conversation, tx: tokio::sync::watch::Sender<crate::generate::Progress>, stop: Arc<tokio::sync::Notify>, approval: crate::generate::Approval) {
    use crate::generate::{chat_prompt_opts, chat_sampling, failed, spawn_reply, spawn_reply_online, Progress};
    // The conversation's model, else the one this person used last, else the first running.
    // Auto: the one that suits this question (router.rs).
    let mut want = conv.model.clone().or_else(|| shared.lock().unwrap().auth.profile.person(&caller.person).and_then(|p| p.last_model.clone()));
    if want.as_deref().is_some_and(crate::router::is_auto) {
        let last = conv.messages.iter().rev().find(|m| m.role == "user");
        let question = last.map(|m| m.content.clone()).unwrap_or_default();
        let sw = shared.lock().unwrap();
        // A question with a picture goes to a model that can see it.
        let seeing = last.is_some_and(|m| !m.pictures.is_empty()).then(|| sw.text_models().into_iter().find(|p| p.encoder.is_some() && p.ready()).map(|p| p.model.clone())).flatten();
        want = seeing.or_else(|| crate::router::choose(&sw, &question, crate::chats::model_messages(&conv).len()));
    }
    // Documents too long for the model: keep the parts that match the question (when an
    // embedding model is running; docsearch.rs).
    let mut read = None;
    let conv = match ready_pipeline_for(&shared, want.as_deref()) {
        Ok((_, _, n_ctx, Some(tok))) => {
            let opts = think_for(&shared, &caller.person, &tok).opts(None);
            let tx2 = tx.clone();
            let progress = move |s: String| {
                tx2.send_replace(Progress { status: Some(s), ..Default::default() });
            };
            match crate::docsearch::fit_documents(&shared, &tok, &conv, &opts, crate::generate::prompt_budget(n_ctx), &progress, &stop).await {
                crate::docsearch::Fitted::Shorter(shorter, note) => {
                    read = Some(note);
                    shorter
                }
                crate::docsearch::Fitted::Same => conv,
                crate::docsearch::Fitted::Stopped => {
                    let msg = crate::chats::ChatMsg { role: "assistant".into(), at: unix_now(), stopped: true, ..Default::default() };
                    let mut sw = shared.lock().unwrap();
                    sw.chats.append(&id, msg.clone());
                    sw.generating.remove(&id);
                    let _ = tx.send(Progress { done: Some(msg), ..Default::default() });
                    return;
                }
            }
        }
        _ => conv,
    };
    let mut chosen_epoch = 0;
    let setup = ready_pipeline_for(&shared, want.as_deref()).map_err(|(_, e)| e).and_then(|(head, epoch, n_ctx, tok)| {
        chosen_epoch = epoch;
        let tok = tok.ok_or_else(|| "this model's tokenizer is not supported yet".to_string())?;
        let prompt = chat_prompt_opts(&tok, &conv, n_ctx, &think_for(&shared, &caller.person, &tok))?;
        Ok((head, tok, n_ctx, prompt))
    });
    match setup {
        Err(e) => {
            let msg = failed(e);
            let mut sw = shared.lock().unwrap();
            sw.chats.append(&id, msg.clone());
            sw.generating.remove(&id);
            let _ = tx.send(Progress { done: Some(msg), ..Default::default() });
        }
        Ok((head, tok, n_ctx, prompt)) => {
            // This person's settings: thinking on or off, and how words are picked (only when every
            // device in the ring takes a request's own settings).
            let think = think_for(&shared, &caller.person, &tok);
            let sampling = {
                let mut sw = shared.lock().unwrap();
                let style = sw.auth.profile.person(&caller.person).and_then(|p| p.answer_style.clone()).unwrap_or_else(|| "balanced".into());
                sw.pipeline_at(chosen_epoch).filter(|p| p.request_settings).map(|p| chat_sampling(&p.model, &style, think.on != Some(false)))
            };
            let (online, servers, manager) = {
                let sw = shared.lock().unwrap();
                // Tools (web search, the asker's MCP servers): their choice, with a model that can
                // call tools.
                let can = clamor_engine_ggml::template_supports_tools(&tok);
                let person = sw.auth.profile.person(&caller.person);
                let online = can && person.is_some_and(|p| p.online);
                let servers = if can { person.map(|p| p.mcp.clone()).unwrap_or_default() } else { Vec::new() };
                (online, servers, sw.mcp.clone())
            };
            let (mcp, mcp_names) = if servers.is_empty() {
                Default::default()
            } else {
                let _ = tx.send(Progress { status: Some("Getting tools ready\u{2026}".into()), ..Default::default() });
                crate::generate::mcp_tools(&manager, &servers).await
            };
            let rt = crate::generate::ReplyTools { online, mcp, mcp_names, manager: Some(manager), approval };
            let online = rt.online || !rt.mcp.is_empty();
            let (shared2, id2) = (shared.clone(), id.clone());
            let answered_by = shared.lock().unwrap().pipeline_at(chosen_epoch).map(|p| p.model.clone());
            let finish = move |msg: &mut crate::chats::ChatMsg| {
                msg.model = answered_by;
                msg.read = read;
                let mut sw = shared2.lock().unwrap();
                if let Some(s) = msg.tok_s {
                    sw.speeds.push_back((msg.at, s));
                    while sw.speeds.len() > 30 {
                        sw.speeds.pop_front();
                    }
                }
                sw.chats.append(&id2, msg.clone());
                sw.generating.remove(&id2);
            };
            // Pictures: the model looks at them first (the coordinator runs the start of the
            // model and its image encoder), then answers without tools.
            let seeing = crate::pictures::Eyes::of(&shared, chosen_epoch);
            let with_pictures = seeing.as_ref().and_then(|eyes| {
                let words = |p: &crate::pictures::PictureRef| eyes.words(p);
                let (msgs, pics) = crate::chats::model_messages_with(&conv, Some(&words));
                if pics.iter().all(|p| p.is_empty()) {
                    return None;
                }
                Some((eyes.clone(), crate::generate::fit_prompt_seeing(&tok, msgs, pics, &think.opts(None), n_ctx)))
            });
            match with_pictures {
                Some((_, Err(e))) => fail_reply(&shared, &id, &tx, e),
                Some((eyes, Ok((prompt, placed)))) => {
                    let n = placed.len();
                    let _ = tx.send(Progress { status: Some(if n == 1 { "Looking at the picture\u{2026}".into() } else { format!("Looking at the {n} pictures\u{2026}") }), ..Default::default() });
                    let refs: Vec<crate::pictures::PictureRef> = placed.iter().map(|(_, p)| p.clone()).collect();
                    let encoded = tokio::select! {
                        r = eyes.encode(&refs) => Some(r),
                        _ = stop.notified() => None,
                    };
                    match encoded {
                        None => {
                            let msg = crate::chats::ChatMsg { role: "assistant".into(), at: unix_now(), stopped: true, ..Default::default() };
                            let mut sw = shared.lock().unwrap();
                            sw.chats.append(&id, msg.clone());
                            sw.generating.remove(&id);
                            let _ = tx.send(Progress { done: Some(msg), ..Default::default() });
                        }
                        Some(Err(e)) => fail_reply(&shared, &id, &tx, e),
                        Some(Ok(rows)) => {
                            let grids = placed.iter().map(|(_, p)| eyes.grid(p)).collect();
                            let seen = crate::generate::Seen { at: placed.into_iter().map(|(r, _)| r).collect(), rows, grids };
                            spawn_reply(head, tok, n_ctx, prompt, seen, conv, stop, sampling, tx, finish);
                        }
                    }
                }
                None if online => spawn_reply_online(head, tok, n_ctx, conv, stop, rt, sampling, think, tx, finish),
                None => spawn_reply(head, tok, n_ctx, prompt, Default::default(), conv, stop, sampling, tx, finish),
            }
        }
    }
}

/// End a reply that could not be written, with why.
fn fail_reply(shared: &Shared, id: &str, tx: &tokio::sync::watch::Sender<crate::generate::Progress>, why: String) {
    let msg = crate::generate::failed(why);
    let mut sw = shared.lock().unwrap();
    sw.chats.append(id, msg.clone());
    sw.generating.remove(id);
    let _ = tx.send(crate::generate::Progress { done: Some(msg), ..Default::default() });
}

/// A document was just attached (`{"text": ...}`, as the message will hold it): start reading it
/// with the embedding model, so a question about it is answered sooner (docsearch.rs).
async fn read_document(State(shared): State<Shared>, Json(req): Json<Value>) -> ApiResult {
    let text = req["text"].as_str().unwrap_or_default().to_string();
    Ok(Json(json!({ "pieces": crate::docsearch::read_ahead(&shared, text) })))
}

/// Choose the model a conversation talks to (`{"model": "Qwen3-4B..."}`, or null for the default):
/// anyone who can open it. It is also this person's choice for new chats.
/// `{"title": "Dune books"}`: rename one of your own chats (the group keeps its name).
async fn rename_chat(State(shared): State<Shared>, Extension(caller): Extension<Caller>, Path(id): Path<String>, Json(req): Json<Value>) -> ApiResult {
    let mut sw = shared.lock().unwrap();
    let c = open_chat(&sw, &id, &caller)?;
    if c.owner.is_none() {
        return Err((StatusCode::BAD_REQUEST, "the group chat keeps its name".into()));
    }
    let title = sw.chats.rename(&id, req["title"].as_str().unwrap_or("")).ok_or((StatusCode::BAD_REQUEST, "give it a name".to_string()))?;
    Ok(Json(json!({ "ok": true, "title": title })))
}

async fn set_chat_model(State(shared): State<Shared>, Extension(caller): Extension<Caller>, Path(id): Path<String>, Json(req): Json<Value>) -> ApiResult {
    let mut sw = shared.lock().unwrap();
    open_chat(&sw, &id, &caller)?;
    let model = match req["model"].as_str() {
        // Auto: the model that suits each question (router.rs).
        Some(name) if crate::router::is_auto(name) => Some(crate::router::AUTO.to_string()),
        Some(name) => {
            let p = sw.model_named(name).ok_or((StatusCode::NOT_FOUND, format!("no running model called {name}")))?;
            if p.embedding {
                return Err((StatusCode::BAD_REQUEST, format!("{} is an embedding model: it cannot chat", crate::models::display_name(&p.model))));
            }
            Some(p.model.clone())
        }
        None => None,
    };
    sw.chats.set_model(&id, model.clone());
    if let Some(p) = sw.auth.profile.people.iter_mut().find(|p| p.id == caller.person) {
        p.last_model = model.clone();
    }
    sw.auth.save();
    Ok(Json(json!({ "ok": true, "model": model })))
}

/// Start a new topic: a line in the conversation after which the model starts fresh. Anyone who
/// can open the conversation may (not while a reply is being written).
async fn new_topic(State(shared): State<Shared>, Extension(caller): Extension<Caller>, Path(id): Path<String>) -> ApiResult {
    let mut sw = shared.lock().unwrap();
    open_chat(&sw, &id, &caller)?;
    if sw.generating.contains_key(&id) {
        return Err((StatusCode::CONFLICT, "the model is still answering: stop it or wait".into()));
    }
    let last_is_topic = sw.chats.get(&id).and_then(|c| c.messages.last()).is_some_and(|m| m.role == crate::chats::TOPIC);
    if !last_is_topic {
        sw.chats.append(&id, crate::chats::ChatMsg { role: crate::chats::TOPIC.into(), by: Some(caller.name.clone()), at: unix_now(), ..Default::default() });
    }
    Ok(Json(json!({ "ok": true })))
}

/// Clear the group conversation for everyone (admins).
async fn clear_group(State(shared): State<Shared>, Extension(caller): Extension<Caller>) -> ApiResult {
    if caller.role < Role::Admin {
        return Err((StatusCode::FORBIDDEN, "only an admin can clear the group chat".into()));
    }
    let mut sw = shared.lock().unwrap();
    if sw.generating.contains_key(crate::chats::GROUP) {
        return Err((StatusCode::CONFLICT, "the model is still answering: stop it or wait".into()));
    }
    let gone = sw.chats.pictures_of(crate::chats::GROUP);
    sw.chats.clear(crate::chats::GROUP);
    tidy_pictures(&sw, gone);
    println!("{} cleared the group chat", caller.name);
    Ok(Json(json!({ "ok": true })))
}

/// A person's thinking switch, for models whose template can switch thinking: Some(on), said
/// explicitly (templates differ in their default: Qwen3 thinks unless told not to, Qwen3.5 only
/// when told to). None for templates without the switch. With their reasoning effort, for
/// models that take one.
fn think_for(shared: &Shared, person: &str, tok: &Tokenizer) -> crate::generate::Think {
    let sw = shared.lock().unwrap();
    let p = sw.auth.profile.person(person);
    crate::generate::Think::for_model(tok, p.and_then(|p| p.thinking) != Some(false), p.and_then(|p| p.effort.as_deref()))
}

/// Stop the reply being written in a conversation (what is written so far is kept).
async fn stop_chat(State(shared): State<Shared>, Extension(caller): Extension<Caller>, Path(id): Path<String>) -> ApiResult {
    let sw = shared.lock().unwrap();
    open_chat(&sw, &id, &caller)?;
    let g = sw.generating.get(&id).ok_or((StatusCode::NOT_FOUND, "nothing is being written".to_string()))?;
    if g.asker != caller.person && caller.role < Role::Admin {
        return Err((StatusCode::FORBIDDEN, "only whoever asked (or an admin) can stop this reply".into()));
    }
    g.stop.notify_one();
    Ok(Json(json!({ "ok": true })))
}

#[derive(Deserialize)]
struct PrefsReq {
    #[serde(default)]
    reply_style: Option<String>,
    /// Online mode (web search while answering).
    #[serde(default)]
    online: Option<bool>,
    /// The tool servers this person's chats may use.
    #[serde(default)]
    mcp: Option<Vec<String>>,
    #[serde(default)]
    answer_style: Option<String>,
    #[serde(default)]
    thinking: Option<bool>,
    /// "low", "medium" or "high"; "" goes back to the model's default.
    #[serde(default)]
    effort: Option<String>,
}

/// The caller's own preferences (each one only when given).
async fn set_prefs(State(shared): State<Shared>, Extension(caller): Extension<Caller>, Json(req): Json<PrefsReq>) -> ApiResult {
    if req.reply_style.as_deref().is_some_and(|s| !matches!(s, "stream" | "whole")) {
        return Err((StatusCode::BAD_REQUEST, "reply_style is stream or whole".into()));
    }
    if req.answer_style.as_deref().is_some_and(|s| !matches!(s, "precise" | "balanced" | "creative")) {
        return Err((StatusCode::BAD_REQUEST, "answer_style is precise, balanced or creative".into()));
    }
    if req.effort.as_deref().is_some_and(|e| !e.is_empty() && !clamor_engine_ggml::EFFORTS.contains(&e)) {
        return Err((StatusCode::BAD_REQUEST, "effort is low, medium or high".into()));
    }
    let mut sw = shared.lock().unwrap();
    if let Some(ids) = &req.mcp {
        let m = sw.mcp.lock().unwrap();
        if let Some(bad) = ids.iter().find(|i| m.config(i).is_none()) {
            return Err((StatusCode::BAD_REQUEST, format!("no tool server called {bad}")));
        }
    }
    let auth = &mut sw.auth;
    let p = auth.profile.people.iter_mut().find(|p| p.id == caller.person).ok_or((StatusCode::NOT_FOUND, "no such person".to_string()))?;
    if let Some(s) = req.reply_style {
        p.reply_style = Some(s);
    }
    if let Some(o) = req.online {
        p.online = o;
    }
    if let Some(ids) = req.mcp {
        p.mcp = ids;
    }
    if let Some(s) = req.answer_style {
        p.answer_style = Some(s);
    }
    if let Some(t) = req.thinking {
        p.thinking = Some(t);
    }
    if let Some(e) = req.effort {
        p.effort = (!e.is_empty()).then_some(e);
    }
    auth.save();
    Ok(Json(json!({ "ok": true })))
}

// ---------------------------------------------------------------- updates

/// The last "is there a newer Clamor?" answer, and when: GitHub allows few unsigned requests an
/// hour, so a burst of taps asks it once.
static UPDATE_CHECKED: std::sync::Mutex<Option<(std::time::Instant, Value)>> = std::sync::Mutex::new(None);

/// Check for a newer Clamor now (a tap on the version in Settings, in a browser). Answers
/// `{"current", "latest", "available"}`; the coordinator's own entry shows it too.
async fn update_check(State(shared): State<Shared>) -> ApiResult {
    if let Some((at, v)) = UPDATE_CHECKED.lock().unwrap().clone() {
        if at.elapsed() < Duration::from_secs(60) {
            return Ok(Json(v));
        }
    }
    let me = crate::build_info::current();
    let current = me.version.clone();
    let checked = tokio::task::spawn_blocking(move || crate::update::check(&crate::update::Source::github(), &me))
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map_err(|e| (StatusCode::BAD_GATEWAY, format!("could not reach GitHub to check: {e:#}")))?;
    let (latest, available) = match checked {
        crate::update::Check::Available(av) => (Some(av.version), true),
        crate::update::Check::UpToDate { latest } | crate::update::Check::NoMatchingBuild { latest } => (Some(latest), false),
        crate::update::Check::NoReleases => (None, false),
    };
    {
        let mut sw = shared.lock().unwrap();
        let me = sw.coordinator.clone();
        if let Some(e) = sw.nodes.get_mut(&me) {
            e.update_available = if available { latest.clone() } else { None };
        }
    }
    let v = json!({ "current": current, "latest": latest, "available": available });
    *UPDATE_CHECKED.lock().unwrap() = Some((std::time::Instant::now(), v.clone()));
    Ok(Json(v))
}

// ---------------------------------------------------------------- tool servers (MCP)

/// Allow or Deny a tool call the model wants to make in the caller's reply.
async fn approve_tool(State(shared): State<Shared>, Extension(caller): Extension<Caller>, Path(id): Path<String>, Json(req): Json<Value>) -> ApiResult {
    let sw = shared.lock().unwrap();
    let g = sw.generating.get(&id).ok_or((StatusCode::NOT_FOUND, "nothing is being written".to_string()))?;
    if g.asker != caller.person {
        return Err((StatusCode::FORBIDDEN, "only whoever asked can allow this".into()));
    }
    let call = req["call"].as_str().unwrap_or("");
    let mut slot = g.approval.lock().unwrap();
    match slot.take() {
        Some((want, tx)) if want == call => {
            let _ = tx.send(req["allow"].as_bool().unwrap_or(false));
            Ok(Json(json!({ "ok": true })))
        }
        other => {
            *slot = other;
            Err((StatusCode::CONFLICT, "that tool call is no longer waiting".into()))
        }
    }
}

/// The swarm's tool servers. Everyone sees names, kinds and tools; admins also see how each is
/// reached (program or address; never header values or environment values, which may hold keys).
async fn list_mcp(State(shared): State<Shared>, Extension(caller): Extension<Caller>) -> Json<Value> {
    let m = shared.lock().unwrap().mcp.clone();
    let m = m.lock().unwrap();
    let admin = caller.role >= Role::Admin;
    let servers: Vec<Value> = m
        .servers
        .iter()
        .map(|s| {
            let conn = m.connected(&s.id);
            let tools: Vec<Value> = conn.as_ref().map(|c| c.tools().iter().map(|t| json!({ "name": t.tool, "description": t.description, "read_only": t.read_only })).collect()).unwrap_or_default();
            let mut v = json!({ "id": s.id, "name": s.name, "connected": conn.is_some(), "error": m.errors.get(&s.id), "tools": tools });
            match &s.kind {
                crate::mcp::Kind::Command { program, args, env } => {
                    v["kind"] = json!("command");
                    if admin {
                        v["program"] = json!(program);
                        v["args"] = json!(args);
                        v["env"] = json!(env.iter().map(|(k, _)| k).collect::<Vec<_>>());
                    }
                }
                crate::mcp::Kind::Http { url, headers } => {
                    v["kind"] = json!("http");
                    if admin {
                        v["url"] = json!(url);
                        v["headers"] = json!(headers.iter().map(|(k, _)| k).collect::<Vec<_>>());
                    }
                }
            }
            v
        })
        .collect();
    Json(json!({ "servers": servers }))
}

#[derive(Deserialize)]
struct AddMcp {
    name: String,
    #[serde(default)]
    program: Option<String>,
    #[serde(default)]
    args: Vec<String>,
    #[serde(default)]
    env: Vec<(String, String)>,
    #[serde(default)]
    url: Option<String>,
    #[serde(default)]
    headers: Vec<(String, String)>,
}

/// Add a tool server (admins). A program runs on the coordinator, so only its owner may add one.
/// Clamor connects straight away and answers with its tools (or why it could not).
async fn add_mcp(State(shared): State<Shared>, Extension(caller): Extension<Caller>, Json(req): Json<AddMcp>) -> ApiResult {
    let kind = match (req.program.filter(|p| !p.trim().is_empty()), req.url.filter(|u| !u.trim().is_empty())) {
        (Some(_), Some(_)) => return Err((StatusCode::BAD_REQUEST, "give a program or an address, not both".into())),
        (Some(program), None) => {
            if caller.role < Role::Owner {
                return Err((StatusCode::FORBIDDEN, "a program runs on the coordinator: only the swarm's owner can add one".into()));
            }
            crate::mcp::Kind::Command { program: program.trim().into(), args: req.args, env: req.env }
        }
        (None, Some(url)) => {
            let url = url.trim().to_string();
            if !(url.starts_with("http://") || url.starts_with("https://")) {
                return Err((StatusCode::BAD_REQUEST, "the address starts with http:// or https://".into()));
            }
            crate::mcp::Kind::Http { url, headers: req.headers }
        }
        (None, None) => return Err((StatusCode::BAD_REQUEST, "give a program to run or a web address".into())),
    };
    let id = crate::mcp::id_from(&req.name);
    let cfg = crate::mcp::ServerConfig { id: id.clone(), name: req.name.trim().into(), kind };
    let manager = shared.lock().unwrap().mcp.clone();
    manager.lock().unwrap().add(cfg).map_err(|e| (StatusCode::CONFLICT, e))?;
    match crate::mcp::conn(&manager, &id).await {
        Ok(c) => Ok(Json(json!({ "id": id, "tools": c.tools().iter().map(|t| &t.tool).collect::<Vec<_>>() }))),
        Err(e) => Ok(Json(json!({ "id": id, "error": e }))),
    }
}

/// Remove a tool server (admins); people's chats stop using it.
async fn remove_mcp(State(shared): State<Shared>, Path(id): Path<String>) -> ApiResult {
    let mut sw = shared.lock().unwrap();
    if !sw.mcp.lock().unwrap().remove(&id) {
        return Err((StatusCode::NOT_FOUND, "no such tool server".into()));
    }
    for p in sw.auth.profile.people.iter_mut() {
        p.mcp.retain(|s| s != &id);
    }
    sw.auth.save();
    Ok(Json(json!({ "ok": true })))
}

/// Reconnect to a tool server (admins): after it was changed or restarted.
async fn refresh_mcp(State(shared): State<Shared>, Path(id): Path<String>) -> ApiResult {
    let manager = shared.lock().unwrap().mcp.clone();
    if manager.lock().unwrap().config(&id).is_none() {
        return Err((StatusCode::NOT_FOUND, "no such tool server".into()));
    }
    manager.lock().unwrap().failed(&id, String::new());
    manager.lock().unwrap().errors.remove(&id);
    match crate::mcp::conn(&manager, &id).await {
        Ok(c) => Ok(Json(json!({ "tools": c.tools().iter().map(|t| &t.tool).collect::<Vec<_>>() }))),
        Err(e) => Ok(Json(json!({ "error": e }))),
    }
}

// ---------------------------------------------------------------- the home screen at a glance

/// Everything the Home widgets show, in one call.
async fn overview(State(shared): State<Shared>, Extension(caller): Extension<Caller>) -> Json<Value> {
    let sw = shared.lock().unwrap();
    let online = |e: &NodeEntry| e.state != NodeState::Away;
    let total = sw.nodes.len();
    let up = sw.nodes.values().filter(|e| online(e)).count();
    let paused = sw.nodes.values().filter(|e| online(e) && e.paused.is_some()).count();
    // People with at least one device here.
    let mut here: Vec<String> = Vec::new();
    let mut mine = Vec::new();
    let mut pooled: u64 = 0;
    for (id, e) in &sw.nodes {
        let person = device_person(&sw, id, e);
        if online(e) {
            if let Some(p) = person.as_deref().and_then(|p| sw.auth.profile.person(p)) {
                if !here.contains(&p.name) {
                    here.push(p.name.clone());
                }
            }
            if e.paused.is_none() {
                pooled += crate::neighbour::ram_budget(&e.report.policy, e.report.info.ram_available_bytes, e.report.info.ram_total_bytes);
            }
        }
        if person.as_deref() == Some(caller.person.as_str()) {
            let in_model = sw.pipelines.iter().any(|p| p.stages.iter().any(|s| &s.node == id && s.layer_end > s.layer_start));
            mine.push(json!({ "id": id, "state": e.state, "paused": e.paused, "in_model": in_model, "policy": e.report.policy }));
        }
    }
    // The home screen's model: the first that writes (an embedding model only when no other runs).
    let model = sw.text_models().first().copied().or_else(|| sw.pipeline()).map(|p| {
        let state = if p.failure().is_some() { "failed" } else if p.ready() { "ready" } else { "loading" };
        // What the person's answer settings can do with this model.
        let tok = p.tokenizer.as_deref();
        json!({ "name": p.model, "display": crate::models::display_name(&p.model), "state": state, "failure": p.failure(), "devices": p.stages.iter().map(|s| s.node.0.clone()).collect::<Vec<_>>(), "need_bytes": p.stages.iter().map(|s| s.need_bytes).sum::<u64>(),
            "can_skip_thinking": tok.is_some_and(clamor_engine_ggml::template_can_skip_thinking),
            "thinks": tok.is_some_and(|t| t.chat_template.as_deref().is_some_and(|c| c.contains("<think>") || c.contains("reasoning_effort"))),
            "has_effort": tok.is_some_and(|t| clamor_engine_ggml::template_efforts(t).is_some()),
            "uses_tools": tok.is_some_and(clamor_engine_ggml::template_supports_tools),
            "sees": p.encoder.is_some(),
            "embedding": p.embedding,
            "request_settings": p.request_settings,
            // Devices running a copy of it (each answers its own requests), and how many requests
            // each copy has now.
            "copies": sw.pipelines.iter().filter(|c| c.group == p.group && c.epoch != p.epoch).map(|c| json!({
                "devices": c.stages.iter().filter(|s| s.layer_end > s.layer_start).map(|s| s.node.0.clone()).collect::<Vec<_>>(),
                "state": if c.failure().is_some() { "failed" } else if c.ready() { "ready" } else { "loading" },
                "busy": c.head.as_ref().map(|h| h.active()).unwrap_or(0),
            })).collect::<Vec<_>>(),
            "busy": p.head.as_ref().map(|h| h.active()).unwrap_or(0),
            "note": p.note,
            // Speculative decoding: the draft model, whether it is on, and how its guesses fare.
            "draft": p.draft_model.as_ref().map(|d| json!({
                "model": d,
                "on": p.drafting,
                "guessed": p.local_stats.as_ref().map(|s| s.guessed.load(std::sync::atomic::Ordering::Relaxed)).unwrap_or(0),
                "kept": p.local_stats.as_ref().map(|s| s.kept.load(std::sync::atomic::Ordering::Relaxed)).unwrap_or(0),
            })) })
    });
    // Any running model that failed needs attention (not only the first).
    let failed = sw.models().into_iter().find(|p| p.failure().is_some()).map(|p| json!({ "name": p.model, "display": crate::models::display_name(&p.model), "failure": p.failure() }));
    // Memory every running model takes, copies included (the Swarm screen's bar).
    let used: u64 = sw.pipelines.iter().filter(|p| p.failure().is_none()).flat_map(|p| p.stages.iter()).map(|s| s.need_bytes).sum();
    let status = match &failed {
        Some(_) => "problem",
        _ if up == 0 => "problem",
        _ if paused > 0 || up < total => "partly",
        _ => "good",
    };
    Json(json!({
        "swarm": sw.name,
        "health": { "status": status, "online": up, "total": total, "paused": paused, "failed": failed },
        "people": { "here": here, "total": sw.auth.profile.people.len() },
        "model": model,
        // Every running model, for the chat's model picker (copies counted, not listed).
        "models": sw.models().iter().map(|p| json!({
            "name": p.model,
            "display": crate::models::display_name(&p.model),
            "epoch": p.epoch,
            "state": if p.failure().is_some() { "failed" } else if p.ready() { "ready" } else { "loading" },
            "failure": p.failure(),
            // What a person's answer settings can do with it (the chat's model, not only the first).
            "can_skip_thinking": p.tokenizer.as_deref().is_some_and(clamor_engine_ggml::template_can_skip_thinking),
            "thinks": p.tokenizer.as_deref().is_some_and(|t| t.chat_template.as_deref().is_some_and(|c| c.contains("<think>") || c.contains("reasoning_effort"))),
            "has_effort": p.tokenizer.as_deref().is_some_and(|t| clamor_engine_ggml::template_efforts(t).is_some()),
            "uses_tools": p.tokenizer.as_deref().is_some_and(clamor_engine_ggml::template_supports_tools),
            // Can look at pictures (its image encoder is on the coordinator).
            "sees": p.encoder.is_some(),
            // Makes vectors for search, cannot write: not offered for chats.
            "embedding": p.embedding,
            "request_settings": p.request_settings,
            "devices": p.stages.iter().filter(|s| s.layer_end > s.layer_start).map(|s| s.node.0.clone()).collect::<Vec<_>>(),
            // Memory it uses (the chat header's memory widget reads it from here).
            "need_bytes": p.stages.iter().map(|s| s.need_bytes).sum::<u64>(),
            "copies": sw.pipelines.iter().filter(|c| c.group == p.group && c.epoch != p.epoch && c.ready()).count(),
        })).collect::<Vec<_>>(),
        "speeds": sw.speeds.iter().map(|(_, s)| s).collect::<Vec<_>>(),
        "memory": { "pooled_bytes": pooled, "used_bytes": used },
        "mine": mine,
    }))
}

#[cfg(test)]
mod tests {
    /// Inline handlers written in single quotes (`onclick='…'`) end at the first `'` inside
    /// them: Approve did nothing for weeks because its message said "you're". Every such
    /// handler in the dashboard and the app must close all its brackets and double quotes.
    #[test]
    fn inline_handlers_are_whole() {
        let app = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../apps/desktop/ui/index.html")).unwrap();
        for (page, html) in [("portal.html", include_str!("portal.html")), ("app", app.as_str())] {
            let mut rest = html;
            let mut seen = 0;
            while let Some(i) = rest.find("onclick='") {
                rest = &rest[i + 9..];
                // The handler as the browser gets it: `${…}` parts are filled in before (their
                // own quotes never reach the attribute), so skip them; the first ' outside ends it.
                let (mut body, mut end, mut depth) = (String::new(), None, 0usize);
                let b = rest.as_bytes();
                let mut k = 0;
                while k < b.len() {
                    if depth == 0 && b[k] == b'$' && b.get(k + 1) == Some(&b'{') {
                        depth = 1;
                        k += 2;
                        body.push('X');
                        continue;
                    }
                    if depth > 0 {
                        match b[k] {
                            b'{' => depth += 1,
                            b'}' => depth -= 1,
                            _ => {}
                        }
                    } else if b[k] == b'\'' {
                        end = Some(k);
                        break;
                    } else {
                        body.push(b[k] as char);
                    }
                    k += 1;
                }
                let end = end.expect("an unclosed onclick");
                let count = |c: char| body.chars().filter(|x| *x == c).count();
                assert!(
                    count('(') == count(')') && count('{') == count('}') && count('[') == count(']') && count('"') % 2 == 0,
                    "{page}: onclick='{body}' is cut short (a ' inside it?)"
                );
                rest = &rest[end + 1..];
                seen += 1;
            }
            assert!(seen > 0 || page == "app", "{page}: found the handlers");
        }
    }

    /// Every icon the dashboard and the app use (`#i-NAME`, also built in JavaScript as
    /// `ic('NAME')`) is in the icon sprite that ships with them; a missing one shows as a blank.
    #[test]
    fn every_icon_used_is_shipped() {
        let sprite = include_str!("icons.svg");
        let app_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../apps/desktop/ui");
        let app_sprite = std::fs::read_to_string(app_dir.join("icons.svg")).unwrap();
        assert_eq!(sprite, app_sprite, "apps/desktop/ui/icons.svg differs: run tools/gen-icons.py");
        let pages = [("portal.html", include_str!("portal.html").to_string()), ("app", std::fs::read_to_string(app_dir.join("index.html")).unwrap())];
        let names = |re_start: &str, page: &str| -> Vec<String> {
            page.match_indices(re_start).map(|(i, _)| page[i + re_start.len()..].chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-').collect::<String>()).filter(|n| !n.is_empty()).collect()
        };
        let mut checked = 0;
        for (which, page) in &pages {
            for n in names("#i-", page).into_iter().chain(names("ic('", page)) {
                assert!(sprite.contains(&format!("id=\"i-{n}\"")), "{which} uses icon {n:?}, which is not in icons.svg (add it to tools/gen-icons.py)");
                checked += 1;
            }
        }
        assert!(checked > 40, "found only {checked} icon uses: has the markup changed?");
    }

    #[test]
    fn join_links_carry_the_swarm_and_code() {
        let l = super::join_link("Bea & Cal's home", "1a7e71cf", "192.168.1.40", "482-913");
        assert_eq!(l, "clamor://join?swarm=Bea%20%26%20Cal%27s%20home&id=1a7e71cf&addr=192.168.1.40&code=482-913");
        let svg = super::qr_svg(&l).unwrap();
        assert!(svg.starts_with("<?xml") || svg.contains("<svg"), "{}", &svg[..60]);
    }

    /// The dashboard is served with its icons inlined (no network: swarms run offline on a LAN).
    #[tokio::test]
    async fn the_page_carries_its_icons() {
        let page = super::index().await.0;
        assert!(!page.contains("<!--ICONS-->"));
        assert!(page.contains("<symbol id=\"i-crab-fill\""));
    }
}

// ---------------------------------------------------------------- private chats on a person's devices

/// Only a device's own app syncs (it signs with its key); the pieces are sealed, the coordinator
/// only keeps them (sync.rs).
fn sync_asker(caller: &Caller) -> Result<crate::sync::Asker, (StatusCode, String)> {
    match &caller.key {
        Some(key) => Ok(crate::sync::Asker { person: caller.person.clone(), key: key.clone() }),
        None => Err((StatusCode::FORBIDDEN, "private chats sync between a person's own devices (their apps), not browsers".into())),
    }
}

fn sync_place(shared: &Shared) -> (std::path::PathBuf, String) {
    let sw = shared.lock().unwrap();
    (sw.auth.config_dir.clone(), sw.auth.profile.swarm_id.clone())
}

async fn sync_hello(State(shared): State<Shared>, Extension(caller): Extension<Caller>, Json(req): Json<crate::sync::HelloReq>) -> ApiResult {
    let who = sync_asker(&caller)?;
    let (dir, id, approved, names) = {
        let sw = shared.lock().unwrap();
        (sw.auth.config_dir.clone(), sw.auth.profile.swarm_id.clone(), sw.auth.profile.approved.clone(), sw.auth.profile.device_names.clone())
    };
    tokio::task::spawn_blocking(move || crate::sync::hello(&dir, &id, &approved, &names, &who, req)).await.unwrap().map(Json).map_err(|e| (StatusCode::BAD_REQUEST, format!("{e:#}")))
}

async fn sync_box(State(shared): State<Shared>, Extension(caller): Extension<Caller>, Json(req): Json<crate::sync::BoxReq>) -> ApiResult {
    let who = sync_asker(&caller)?;
    let (dir, id) = sync_place(&shared);
    tokio::task::spawn_blocking(move || crate::sync::put_box(&dir, &id, &who, req)).await.unwrap().map(|_| Json(json!({ "ok": true }))).map_err(|e| (StatusCode::BAD_REQUEST, format!("{e:#}")))
}

#[derive(Deserialize)]
struct AfterQ {
    #[serde(default)]
    after: u64,
}

async fn sync_log(State(shared): State<Shared>, Extension(caller): Extension<Caller>, Query(q): Query<AfterQ>) -> ApiResult {
    let who = sync_asker(&caller)?;
    let (dir, id) = sync_place(&shared);
    Ok(Json(tokio::task::spawn_blocking(move || crate::sync::log_after(&dir, &id, &who, q.after)).await.unwrap()))
}

async fn sync_push(State(shared): State<Shared>, Extension(caller): Extension<Caller>, Json(req): Json<crate::sync::PushReq>) -> ApiResult {
    let who = sync_asker(&caller)?;
    let (dir, id) = sync_place(&shared);
    tokio::task::spawn_blocking(move || crate::sync::push(&dir, &id, &who, req)).await.unwrap().map(|head| Json(json!({ "head": head }))).map_err(|e| (StatusCode::BAD_REQUEST, format!("{e:#}")))
}

async fn sync_compact(State(shared): State<Shared>, Extension(caller): Extension<Caller>, Json(req): Json<crate::sync::CompactReq>) -> ApiResult {
    let who = sync_asker(&caller)?;
    let (dir, id) = sync_place(&shared);
    tokio::task::spawn_blocking(move || crate::sync::compact(&dir, &id, &who, req)).await.unwrap().map(|_| Json(json!({ "ok": true }))).map_err(|e| (StatusCode::CONFLICT, format!("{e:#}")))
}
