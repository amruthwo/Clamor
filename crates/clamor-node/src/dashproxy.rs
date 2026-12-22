//! The swarm's dashboard, on a member device: `http://127.0.0.1:7421/` forwards to the
//! coordinator's encrypted dashboard, signing every request with this device's key. So the app
//! (or a browser) on a member device needs no sign-in: it acts as the device's person.
//!
//! Only this machine can use it (it listens on 127.0.0.1), and the connection to the
//! coordinator is TLS with the certificate pinned (learned in the authenticated join).
//!
//! Away from home (no connection to the coordinator on the local network), requests go over
//! Buoy instead (buoy.rs), when the owner has switched it on: the same signed request, on a QUIC
//! stream to the coordinator's key.
use anyhow::Result;
use axum::body::{to_bytes, Body};
use axum::extract::{Request, State};
use axum::http::{HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use std::sync::{Arc, RwLock};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

/// Where to forward to (None until the device has joined).
#[derive(Clone)]
pub struct Target {
    pub host: String,
    pub port: u16,
    pub fingerprint: clamor_transport::tls::Fingerprint,
    pub key: ed25519_dalek::SigningKey,
    /// Connected to the coordinator on the local network right now (the device is at home).
    pub home: bool,
    /// The way home over Buoy, when the coordinator has it on.
    pub away: Option<Arc<crate::buoy::Away>>,
}

pub type Shared = Arc<RwLock<Option<Target>>>;

/// As the coordinator's largest (API requests with pictures).
const MAX_BODY: usize = crate::openai::MAX_REQUEST;

/// Listen on `bind` (normally 127.0.0.1:7421). Returns false if the port is taken (e.g. the
/// coordinator runs on this machine too, and its own dashboard is there).
pub async fn serve(bind: &str, target: Shared, private: crate::private::Shared) -> Result<bool> {
    let Ok(listener) = tokio::net::TcpListener::bind(bind).await else {
        return Ok(false);
    };
    use axum::routing::{get, post};
    // Private chats are answered here, on this device: never forwarded.
    let local = axum::Router::new()
        .route("/api/private/status", get(private_status))
        .route("/api/private/open", post(private_open))
        .route("/api/private/close", post(private_close))
        .route("/api/private/sync", get(sync_status).post(sync_set))
        .route("/api/private/sync/link", post(sync_link))
        .route("/api/private/chats", get(private_list).post(private_new))
        .route("/api/private/chats/{id}", get(private_get).delete(private_delete))
        .route("/api/private/chats/{id}/messages", post(private_send))
        .route("/api/private/chats/{id}/stop", post(private_stop))
        .route("/api/private/chats/{id}/title", post(private_rename))
        // Documents are read here too, on this device: a file attached in the app never leaves it.
        .route("/api/extract", post(crate::extract::handler).layer(axum::extract::DefaultBodyLimit::max(crate::extract::MAX_FILE + (1 << 20))))
        .with_state(private)
        .layer(axum::Extension(target.clone()));
    let here = axum::Router::new().route("/api/here", get(here)).route("/api/here/check", post(check_away)).route("/api/here/retry", post(retry_home)).with_state(target.clone());
    let app = axum::Router::new().fallback(forward).with_state(target).merge(local).merge(here);
    tokio::spawn(async move {
        if let Err(e) = axum::serve(listener, app).await {
            eprintln!("dashboard proxy stopped: {e}");
        }
    });
    Ok(true)
}

/// POST /api/here/retry: try the home network now instead of at the next retry, and say within a
/// few seconds whether this device is back home.
async fn retry_home(State(target): State<Shared>) -> axum::Json<serde_json::Value> {
    let home = || target.read().unwrap().as_ref().map(|t| t.home);
    if home() == Some(true) {
        return axum::Json(serde_json::json!({ "where": "home" }));
    }
    crate::member::network_changed();
    let until = std::time::Instant::now() + std::time::Duration::from_secs(RETRY_WAIT_SECS);
    while std::time::Instant::now() < until {
        tokio::time::sleep(std::time::Duration::from_millis(250)).await;
        if home() == Some(true) {
            return axum::Json(serde_json::json!({ "where": "home" }));
        }
    }
    axum::Json(serde_json::json!({ "where": "away", "message": "Home network not found: still using Buoy. Clamor keeps looking every few seconds." }))
}

/// How long "Try home network now" waits for the coordinator: a connection attempt (3 s), the
/// encrypted handshake and the welcome, with room to spare.
const RETRY_WAIT_SECS: u64 = 12;

/// GET /api/here (answered on this device): at home, away (over Buoy, and how), or cut off.
async fn here(State(target): State<Shared>) -> axum::Json<serde_json::Value> {
    let t = target.read().unwrap().clone();
    let Some(t) = t else { return axum::Json(serde_json::json!({ "where": "unknown" })) };
    if t.home {
        return axum::Json(serde_json::json!({ "where": "home", "buoy": t.away.is_some() }));
    }
    let path = match &t.away {
        Some(a) => a.path().await,
        None => None,
    };
    axum::Json(serde_json::json!({ "where": "away", "buoy": t.away.is_some(), "path": path }))
}

async fn forward(State(target): State<Shared>, req: Request) -> Response {
    let Some(t) = target.read().unwrap().clone() else {
        return (StatusCode::SERVICE_UNAVAILABLE, "not connected to the swarm yet").into_response();
    };
    let method = req.method().clone();
    let path_q = req.uri().path_and_query().map(|p| p.as_str().to_string()).unwrap_or_else(|| "/".into());
    let content_type = req.headers().get(axum::http::header::CONTENT_TYPE).cloned();
    let body = match to_bytes(req.into_body(), MAX_BODY).await {
        Ok(b) => b,
        Err(e) => return (StatusCode::BAD_REQUEST, format!("{e}")).into_response(),
    };
    let r = Outgoing { method: method.as_str(), path_q: &path_q, content_type: content_type.as_ref().and_then(|v| v.to_str().ok()), body: &body };
    // At home: the local network. Away (or if that fails): Buoy, when it is on.
    let lan = if t.home || t.away.is_none() { Some(send_lan(&t, &r).await) } else { None };
    let result = match (lan, &t.away) {
        (Some(Ok(resp)), _) => Ok(resp),
        (Some(Err(e)), None) => Err(e),
        (_, Some(away)) => match away.open().await {
            Ok(io) => match exchange(io, &t, &r).await {
                Ok(resp) => Ok(resp),
                Err(e) => Err(away.explain(e).await),
            },
            Err(e) => Err(away.explain(e).await),
        },
        (None, None) => unreachable!(),
    };
    match result {
        Ok(r) => r,
        Err(e) if t.away.is_none() && !t.home => (StatusCode::BAD_GATEWAY, format!("cannot reach the swarm: this device is away from home, and the swarm's owner has not switched Buoy on ({e:#})")).into_response(),
        Err(e) => (StatusCode::BAD_GATEWAY, format!("cannot reach the coordinator's dashboard: {e:#}")).into_response(),
    }
}

/// A request from this device itself to the coordinator's API (signed as this device), the way
/// the dashboard's go: on the local network at home, else over Buoy. Returns status and body.
pub async fn call(target: &Shared, method: &str, path_q: &str, body: Vec<u8>) -> Result<(u16, Vec<u8>)> {
    let t = target.read().unwrap().clone().ok_or_else(|| anyhow::anyhow!("not connected to the swarm yet"))?;
    let r = Outgoing { method, path_q, content_type: Some("application/json"), body: &body };
    let lan = if t.home || t.away.is_none() { Some(send_lan(&t, &r).await) } else { None };
    let resp = match (lan, &t.away) {
        (Some(Ok(resp)), _) => resp,
        (Some(Err(e)), None) => return Err(e),
        (_, Some(away)) => exchange(away.open().await?, &t, &r).await?,
        (None, None) => unreachable!(),
    };
    let status = resp.status().as_u16();
    let bytes = to_bytes(resp.into_body(), 64 << 20).await?;
    Ok((status, bytes.to_vec()))
}

/// A request to pass on.
struct Outgoing<'a> {
    method: &'a str,
    path_q: &'a str,
    content_type: Option<&'a str>,
    body: &'a [u8],
}

/// Over the local network: TLS to the coordinator's encrypted dashboard, certificate pinned.
async fn send_lan(t: &Target, r: &Outgoing<'_>) -> Result<Response> {
    let tcp = tokio::time::timeout(Duration::from_secs(10), tokio::net::TcpStream::connect((t.host.as_str(), t.port))).await??;
    let cfg = clamor_transport::tls::client_config(None, Some(t.fingerprint))?;
    let tls = tokio_rustls::TlsConnector::from(cfg).connect(clamor_transport::tls::server_name(), tcp).await?;
    exchange(tls, t, r).await
}

/// One request over its own HTTP/1.0 connection (no chunked encoding to undo).
/// POST /api/here/check: can this device reach home the way it would from away (through the
/// relay only)? For checking at home, before leaving. Answered by the coordinator, as this device.
async fn check_away(State(target): State<Shared>) -> axum::Json<serde_json::Value> {
    let Some(away) = target.read().unwrap().as_ref().and_then(|t| t.away.clone()) else {
        return axum::Json(serde_json::json!({ "ok": false, "message": "Buoy is off: the swarm's owner can switch it on (Coordinator, Buoy)" }));
    };
    let check = away.relay_only();
    let t0 = std::time::Instant::now();
    let r = check.request("GET", "/api/me", None).await;
    let ms = t0.elapsed().as_millis() as u64;
    check.close().await;
    axum::Json(match r {
        Ok((200, _)) => serde_json::json!({ "ok": true, "ms": ms, "message": if away.hint().relay.is_some() { "This device can reach home from anywhere, through the relay" } else { "This device can reach home directly (no relay)" } }),
        Ok((status, body)) => serde_json::json!({ "ok": false, "ms": ms, "message": format!("{} ({status})", String::from_utf8_lossy(&body).trim()) }),
        Err(e) => serde_json::json!({ "ok": false, "ms": ms, "message": match &away.hint().relay { Some(u) => format!("Not through the relay ({u}): {e:#}"), None => format!("{e:#}") } }),
    })
}

async fn exchange<S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send + 'static>(mut tls: S, t: &Target, r: &Outgoing<'_>) -> Result<Response> {
    let (method, path_q, body) = (r.method, r.path_q, r.body);
    let auth = crate::auth::sign_share_request(&t.key, &format!("{method} {path_q}"));
    let mut head = format!("{method} {path_q} HTTP/1.0\r\nHost: clamor\r\n{}: {auth}\r\nContent-Length: {}\r\n", crate::auth::SHARE_AUTH_HEADER, body.len());
    if let Some(ct) = r.content_type {
        head.push_str(&format!("Content-Type: {ct}\r\n"));
    }
    head.push_str("\r\n");
    tls.write_all(head.as_bytes()).await?;
    tls.write_all(body).await?;
    tls.flush().await?;

    // Read the status line and headers, then pass the body on as it arrives (a chat reply is
    // streamed while the model writes it).
    let mut raw = Vec::new();
    let mut buf = vec![0u8; 16 << 10];
    let split = loop {
        if let Some(i) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
            break i;
        }
        let n = tokio::time::timeout(Duration::from_secs(900), tls.read(&mut buf)).await??;
        if n == 0 {
            anyhow::bail!("the coordinator closed the connection");
        }
        raw.extend_from_slice(&buf[..n]);
        if raw.len() > 64 << 10 {
            anyhow::bail!("bad response");
        }
    };
    let head = String::from_utf8_lossy(&raw[..split]).to_string();
    let first = raw[split + 4..].to_vec();
    let mut lines = head.lines();
    let status: u16 = lines.next().and_then(|l| l.split(' ').nth(1)).and_then(|c| c.parse().ok()).ok_or_else(|| anyhow::anyhow!("bad status line"))?;
    let (btx, brx) = tokio::sync::mpsc::channel::<Result<bytes::Bytes, std::io::Error>>(16);
    tokio::spawn(async move {
        if !first.is_empty() && btx.send(Ok(first.into())).await.is_err() {
            return;
        }
        loop {
            // Generous: a chat reply can take minutes.
            match tokio::time::timeout(Duration::from_secs(900), tls.read(&mut buf)).await {
                Ok(Ok(0)) | Err(_) => return,
                Ok(Ok(n)) => {
                    if btx.send(Ok(bytes::Bytes::copy_from_slice(&buf[..n]))).await.is_err() {
                        return;
                    }
                }
                Ok(Err(e)) => {
                    let _ = btx.send(Err(e)).await;
                    return;
                }
            }
        }
    });
    let mut resp = Response::new(Body::from_stream(tokio_stream::wrappers::ReceiverStream::new(brx)));
    *resp.status_mut() = StatusCode::from_u16(status)?;
    for l in lines {
        if let Some((k, v)) = l.split_once(':') {
            // Cookies belong to the coordinator's own dashboard, not to this proxy.
            // A known length passes on (otherwise the body goes out chunked, as it arrives).
            if k.eq_ignore_ascii_case("content-type") || k.eq_ignore_ascii_case("cache-control") || k.eq_ignore_ascii_case("content-length") {
                if let (Ok(name), Ok(v)) = (axum::http::HeaderName::from_bytes(k.trim().as_bytes()), HeaderValue::from_str(v.trim())) {
                    resp.headers_mut().insert(name, v);
                }
            }
        }
    }
    Ok(resp)
}

// ---------------------------------------------------------------- private chats, on this device

/// GET /api/private/sync: this device's private chats on the person's other devices.
async fn sync_status(State(p): P) -> axum::Json<serde_json::Value> {
    let p = p.lock().unwrap();
    let on = match (&p.swarm_id, p.config_dir.as_path()) {
        (Some(id), dir) => crate::sync::DeviceState::load(dir, id).on,
        _ => true,
    };
    let mut v = serde_json::to_value(&p.sync_view).unwrap();
    v["on"] = on.into();
    if v["state"] == "" {
        v["state"] = "starting".into();
    }
    axum::Json(v)
}

#[derive(serde::Deserialize)]
struct SyncSet {
    on: bool,
}

/// POST /api/private/sync {on}: sync this device's private chats with the person's others, or not.
async fn sync_set(State(p): P, axum::Json(req): axum::Json<SyncSet>) -> Result<axum::Json<serde_json::Value>, ApiError> {
    let mut p = p.lock().unwrap();
    let id = p.swarm_id.clone().ok_or((StatusCode::SERVICE_UNAVAILABLE, "not connected to the swarm yet".to_string()))?;
    crate::sync::DeviceState::update(&p.config_dir, &id, |st| st.on = req.on);
    if !req.on {
        p.sync_view = crate::sync::View { state: "off", ..Default::default() };
    }
    crate::sync::nudge();
    Ok(axum::Json(serde_json::json!({ "ok": true })))
}

#[derive(serde::Deserialize)]
struct SyncLink {
    ed: String,
    #[serde(default = "yes")]
    link: bool,
}

fn yes() -> bool {
    true
}

/// POST /api/private/sync/link {ed, link}: the person checked that both devices show the same
/// code (link), or unlinks a device. Keys go only between linked devices.
async fn sync_link(State(p): P, axum::Json(req): axum::Json<SyncLink>) -> Result<axum::Json<serde_json::Value>, ApiError> {
    let p = p.lock().unwrap();
    let id = p.swarm_id.clone().ok_or((StatusCode::SERVICE_UNAVAILABLE, "not connected to the swarm yet".to_string()))?;
    if !p.sync_view.devices.iter().any(|d| d.ed == req.ed) {
        return Err((StatusCode::NOT_FOUND, "not one of your devices that sync private chats".into()));
    }
    crate::sync::DeviceState::update(&p.config_dir, &id, |st| {
        st.linked.retain(|l| *l != req.ed);
        st.boxed.remove(&req.ed);
        if req.link {
            st.linked.push(req.ed);
        }
    });
    crate::sync::nudge();
    Ok(axum::Json(serde_json::json!({ "ok": true })))
}

type ApiError = (StatusCode, String);
type P = State<crate::private::Shared>;

async fn private_status(State(p): P) -> axum::Json<serde_json::Value> {
    let p = p.lock().unwrap();
    let (state, message) = match &p.state {
        crate::private::State::Failed(m) => ("failed", Some(m.clone())),
        s => (match s { crate::private::State::Off => "off", crate::private::State::Starting => "starting", _ => "ready" }, None),
    };
    axum::Json(serde_json::json!({ "available": true, "state": state, "message": message, "ring": p.ring, "layers_here": p.layers }))
}

async fn private_open(State(shared): P, axum::Extension(target): axum::Extension<Shared>) -> Result<axum::Json<serde_json::Value>, ApiError> {
    let mut p = shared.lock().unwrap();
    if matches!(p.state, crate::private::State::Ready | crate::private::State::Starting) {
        return Ok(axum::Json(serde_json::json!({ "ok": true })));
    }
    // Away from home: over Buoy, through the coordinator (slower).
    if !p.at_home() {
        let away = target.read().unwrap().as_ref().and_then(|t| t.away.clone()).ok_or((StatusCode::SERVICE_UNAVAILABLE, "not connected to the swarm".to_string()))?;
        p.state = crate::private::State::Starting;
        drop(p);
        tokio::spawn(async move {
            if let Err(e) = crate::private::open_away(away, shared.clone()).await {
                eprintln!("private chats away from home: {e:#}");
                let mut p = shared.lock().unwrap();
                p.stop();
                p.state = crate::private::State::Failed(format!("{e:#}"));
            }
        });
        return Ok(axum::Json(serde_json::json!({ "ok": true, "away": true })));
    }
    let ctl = p.control.clone().ok_or((StatusCode::SERVICE_UNAVAILABLE, "not connected to the swarm".to_string()))?;
    ctl.send(clamor_proto::Message::PrivateOpen).map_err(|_| (StatusCode::SERVICE_UNAVAILABLE, "not connected to the swarm".to_string()))?;
    p.state = crate::private::State::Starting;
    Ok(axum::Json(serde_json::json!({ "ok": true })))
}

async fn private_close(State(p): P, axum::Extension(target): axum::Extension<Shared>) -> axum::Json<serde_json::Value> {
    let mut p = p.lock().unwrap();
    if p.at_home() {
        if let Some(ctl) = &p.control {
            let _ = ctl.send(clamor_proto::Message::PrivateClose);
        }
    } else if let Some(away) = target.read().unwrap().as_ref().and_then(|t| t.away.clone()) {
        tokio::spawn(async move {
            let _ = away.request("POST", "/api/buoy/private/close", None).await;
        });
    }
    p.stop();
    p.state = crate::private::State::Off;
    axum::Json(serde_json::json!({ "ok": true }))
}

fn chats_of(p: &crate::private::Private) -> Result<&crate::chats::Chats, ApiError> {
    p.chats.as_ref().ok_or((StatusCode::SERVICE_UNAVAILABLE, "not connected to the swarm yet".to_string()))
}

async fn private_list(State(p): P) -> Result<axum::Json<serde_json::Value>, ApiError> {
    let p = p.lock().unwrap();
    Ok(axum::Json(serde_json::json!({ "conversations": chats_of(&p)?.list(crate::private::ME) })))
}

async fn private_new(State(p): P) -> Result<axum::Json<serde_json::Value>, ApiError> {
    let mut p = p.lock().unwrap();
    let c = p.chats.as_mut().ok_or((StatusCode::SERVICE_UNAVAILABLE, "not connected to the swarm yet".to_string()))?;
    let id = c.create(crate::private::ME, clamor_proto::unix_now());
    crate::sync::nudge();
    Ok(axum::Json(serde_json::json!({ "id": id })))
}

fn open(p: &crate::private::Private, id: &str) -> Result<crate::chats::Conversation, ApiError> {
    let c = chats_of(p)?;
    if !c.can_open(id, crate::private::ME) || id == crate::chats::GROUP {
        return Err((StatusCode::NOT_FOUND, "no such conversation".into()));
    }
    Ok(c.get(id).cloned().expect("checked"))
}

async fn private_get(State(p): P, axum::extract::Path(id): axum::extract::Path<String>) -> Result<axum::Json<serde_json::Value>, ApiError> {
    let p = p.lock().unwrap();
    let mut v = serde_json::to_value(open(&p, &id)?).unwrap();
    if let Some(g) = p.generating.get(&id) {
        v["live"] = serde_json::json!({ "text": g.progress.borrow().text });
    }
    Ok(axum::Json(v))
}

async fn private_delete(State(p): P, axum::extract::Path(id): axum::extract::Path<String>) -> Result<axum::Json<serde_json::Value>, ApiError> {
    let mut p = p.lock().unwrap();
    open(&p, &id)?;
    p.chats.as_mut().unwrap().delete(&id);
    crate::sync::nudge();
    Ok(axum::Json(serde_json::json!({ "ok": true })))
}

/// Rename a private chat (it goes to the person's linked devices like any change).
async fn private_rename(State(p): P, axum::extract::Path(id): axum::extract::Path<String>, axum::Json(req): axum::Json<serde_json::Value>) -> Result<axum::Json<serde_json::Value>, ApiError> {
    let mut p = p.lock().unwrap();
    open(&p, &id)?;
    let title = p.chats.as_mut().unwrap().rename(&id, req["title"].as_str().unwrap_or("")).ok_or((StatusCode::BAD_REQUEST, "give it a name".to_string()))?;
    crate::sync::nudge();
    Ok(axum::Json(serde_json::json!({ "ok": true, "title": title })))
}

#[derive(serde::Deserialize)]
struct SendReq {
    content: String,
}

/// Like the swarm's chats (see portal.rs), but the reply is written by this device's private
/// ring and the conversation stays on this device.
async fn private_send(State(p): P, axum::extract::Path(id): axum::extract::Path<String>, axum::Json(req): axum::Json<SendReq>) -> Result<Response, ApiError> {
    use crate::generate::{chat_prompt, failed, progress_body, spawn_reply, Generation, Progress};
    let content = req.content.trim().to_string();
    if content.is_empty() {
        return Err((StatusCode::BAD_REQUEST, "say something".into()));
    }
    let shared = p.clone();
    let (conv, ring) = {
        let mut p = p.lock().unwrap();
        open(&p, &id)?;
        if p.generating.contains_key(&id) {
            return Err((StatusCode::CONFLICT, "the model is still answering the last message".into()));
        }
        let chats = p.chats.as_mut().unwrap();
        chats.append(&id, crate::chats::ChatMsg { role: "user".into(), content, by: None, at: clamor_proto::unix_now(), tok_s: None, error: None, stopped: false, ..Default::default() });
        let conv = chats.get(&id).cloned().expect("exists");
        let ring = match (&p.state, &p.head, &p.tokenizer) {
            (crate::private::State::Ready, Some(h), Some(t)) => Ok((h.clone(), t.clone(), p.n_ctx)),
            (crate::private::State::Starting, ..) => Err("private chats are still starting".to_string()),
            (crate::private::State::Failed(m), ..) => Err(m.clone()),
            _ => Err("private chats are off: turn them on first".to_string()),
        };
        (conv, ring)
    };
    let (tx, rx) = tokio::sync::watch::channel(Progress::default());
    let stop = Arc::new(tokio::sync::Notify::new());
    match ring.and_then(|(head, tok, n_ctx)| chat_prompt(&tok, &conv, n_ctx).map(|pr| (head, tok, n_ctx, pr))) {
        Err(e) => {
            let msg = failed(e);
            if let Some(c) = shared.lock().unwrap().chats.as_mut() {
                c.append(&id, msg.clone());
                crate::sync::nudge();
            }
            let _ = tx.send(Progress { done: Some(msg), ..Default::default() });
        }
        Ok((head, tok, n_ctx, prompt)) => {
            shared.lock().unwrap().generating.insert(id.clone(), Generation { asker: crate::private::ME.into(), stop: stop.clone(), progress: rx.clone(), approval: Default::default() });
            let (s2, id2) = (shared.clone(), id.clone());
            // Private rings keep the pipeline's settings (their middles may be older devices).
            spawn_reply(head, tok, n_ctx, prompt, Default::default(), conv, stop, None, tx, move |msg| {
                let mut p = s2.lock().unwrap();
                if let Some(c) = p.chats.as_mut() {
                    c.append(&id2, msg.clone());
                }
                p.generating.remove(&id2);
            });
        }
    }
    Ok(progress_body(rx))
}

async fn private_stop(State(p): P, axum::extract::Path(id): axum::extract::Path<String>) -> Result<axum::Json<serde_json::Value>, ApiError> {
    let p = p.lock().unwrap();
    let g = p.generating.get(&id).ok_or((StatusCode::NOT_FOUND, "nothing is being written".to_string()))?;
    g.stop.notify_one();
    Ok(axum::Json(serde_json::json!({ "ok": true })))
}
