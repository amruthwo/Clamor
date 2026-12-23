//! Buoy: using the swarm away from home.
//!
//! A device that joined at home (and is allowed away from home) reaches the coordinator's
//! dashboard and API from anywhere, over iroh: QUIC connections dialed by public key, with hole
//! punching and, when that fails, a relay that passes encrypted packets along without being able
//! to read them. Away-from-home devices are clients only: they never run parts of the model
//! (private chats aside, later).
//!
//! - Identities are the swarm's own keys: the coordinator's Buoy endpoint is its swarm key, which
//!   every device pinned when it joined, and a device's is its swarm key, which the coordinator
//!   approved. Right after the QUIC handshake the coordinator closes any connection from a key it
//!   has not approved (or has kept at home), before Clamor reads a byte from it.
//! - Over a connection, each request is one bidirectional stream carrying a plain HTTP/1.0
//!   request, signed with the device's key as on the encrypted dashboard. The coordinator serves
//!   it with the dashboard's own routes, marked [`crate::access::Via::Buoy`]: only a signature by
//!   the connection's own key counts (never the "coordinator machine itself" rule).
//! - No UPnP (iroh's portmapper is not built in) and no address lookup service: a device learns
//!   how to reach home (relay and addresses, [`BuoyHint`]) while it is at home, and when they change.
use anyhow::{anyhow, Context, Result};
use clamor_proto::BuoyHint;
use iroh::endpoint::{presets, AfterHandshakeOutcome, Connection, EndpointHooks};
use iroh::{Endpoint, EndpointAddr, PublicKey, RelayMode, RelayUrl, SecretKey};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::Duration;

pub const ALPN: &[u8] = b"clamor/buoy/1";
/// The coordinator's UDP port (fixed, so it can be forwarded on a router for direct connections).
pub const DEFAULT_PORT: u16 = 7425;

/// The owner's choice (kept in the swarm's profile on the coordinator).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Settings {
    #[serde(default)]
    pub on: bool,
    #[serde(default)]
    pub relay: Relay,
}

/// Which relay passes traffic along when devices can't connect directly.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Relay {
    /// iroh's free public relays, run by n0. The one closest to home when Buoy was switched on
    /// is kept (`url`), so devices away from home know where to find the coordinator.
    Public {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        url: Option<String>,
    },
    /// A relay of your own (iroh-relay, on a machine with a public address and a certificate).
    Own { url: String },
    /// No relay: direct connections only.
    None,
}

impl Default for Relay {
    fn default() -> Self {
        Relay::Public { url: None }
    }
}

impl Relay {
    fn url(&self) -> Option<&str> {
        match self {
            Relay::Public { url } => url.as_deref(),
            Relay::Own { url } => Some(url),
            Relay::None => None,
        }
    }
}

/// A relay address as typed by a person: an https URL.
pub fn parse_relay(url: &str) -> Result<RelayUrl> {
    let u: RelayUrl = url.trim().parse().map_err(|e| anyhow!("not a relay address: {e}"))?;
    if !matches!(u.scheme(), "https" | "http") {
        anyhow::bail!("a relay address starts with https://");
    }
    Ok(u)
}

fn relay_mode(url: Option<&str>) -> Result<RelayMode> {
    Ok(match url {
        Some(u) => RelayMode::Custom(parse_relay(u)?.into()),
        None => RelayMode::Disabled,
    })
}

fn secret(key: &ed25519_dalek::SigningKey) -> SecretKey {
    SecretKey::from_bytes(&key.to_bytes())
}

/// Which keys may connect: approved devices that are allowed away from home.
pub type Gate = Arc<dyn Fn(&[u8; 32]) -> bool + Send + Sync>;

#[derive(Clone)]
struct GateHook(Gate);

impl std::fmt::Debug for GateHook {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("GateHook")
    }
}

impl EndpointHooks for GateHook {
    async fn after_handshake<'a>(&'a self, conn: &'a Connection) -> AfterHandshakeOutcome {
        if conn.alpn() == ALPN && (self.0)(conn.remote_id().as_bytes()) {
            AfterHandshakeOutcome::accept()
        } else {
            AfterHandshakeOutcome::Reject { error_code: 403u32.into(), reason: b"not a device of this swarm".to_vec() }
        }
    }
}

/// The coordinator's Buoy endpoint: accepts approved devices on UDP `port`.
pub async fn bind_home(key: &ed25519_dalek::SigningKey, port: u16, relay: RelayMode, gate: Gate) -> Result<Endpoint> {
    let build = |v6: bool| -> Result<iroh::endpoint::Builder> {
        let mut b = Endpoint::builder(presets::Minimal).secret_key(secret(key)).alpns(vec![ALPN.to_vec()]).relay_mode(relay.clone()).hooks(GateHook(gate.clone())).clear_ip_transports().bind_addr(format!("0.0.0.0:{port}").as_str()).map_err(|e| anyhow!("{e}"))?;
        if v6 {
            b = b.bind_addr(format!("[::]:{port}").as_str()).map_err(|e| anyhow!("{e}"))?;
        }
        Ok(b)
    };
    match build(true)?.bind().await {
        Ok(ep) => Ok(ep),
        // No IPv6 on this machine.
        Err(_) => build(false)?.bind().await.with_context(|| format!("opening Buoy's UDP port {port}")),
    }
}

/// How devices reach this endpoint: its relay and direct addresses.
/// What devices are told: the chosen relay (where they look for home, also while the coordinator
/// can't reach it: once it can, they meet there), and this endpoint's direct addresses.
pub fn hint_of(ep: &Endpoint, relay: Option<&str>) -> BuoyHint {
    let mut addrs: Vec<String> = ep.addr().ip_addrs().map(|s| s.to_string()).collect();
    addrs.sort();
    BuoyHint { relay: relay.and_then(|u| parse_relay(u).ok()).map(|u| u.to_string()), addrs }
}

/// A warning for the dashboard when the coordinator isn't connected to its relay.
fn relay_warning(ep: &Endpoint, relay: Option<&str>) -> Option<String> {
    let url = relay?;
    ep.addr().relay_urls().next().is_none().then(|| format!("Can't reach the relay ({url}) right now, so devices away from home can only connect directly. Clamor keeps trying."))
}

/// The closest of iroh's public relays: bind once with all of them and see which one the
/// endpoint picks as its home.
pub async fn closest_public_relay(key: &ed25519_dalek::SigningKey) -> Result<String> {
    let ep = Endpoint::builder(presets::Minimal).secret_key(secret(key)).relay_mode(RelayMode::Default).bind().await?;
    let found = tokio::time::timeout(Duration::from_secs(20), ep.online()).await;
    let url = ep.addr().relay_urls().next().map(|u| u.to_string());
    ep.close().await;
    match (found, url) {
        (Ok(()), Some(u)) => Ok(u),
        _ => anyhow::bail!("could not reach iroh's public relays (is this machine online?)"),
    }
}

/// A connection the coordinator closed because this device may not come in from away.
fn turned_away(conn: &Connection) -> Option<anyhow::Error> {
    match conn.close_reason()? {
        iroh::endpoint::ConnectionError::ApplicationClosed(c) if c.error_code == 403u32.into() => Some(anyhow!("the swarm does not let this device in from away from home (it may have been removed, or kept at home)")),
        _ => None,
    }
}

/// Whether a connection is going straight between the two devices or through the relay.
pub fn path_of(conn: &Connection) -> &'static str {
    match conn.paths().iter().find(|p| p.is_selected()) {
        Some(p) if p.is_relay() => "relayed",
        Some(_) => "direct",
        None => "connecting",
    }
}

// ------------------------------------------------------------------------- device side

/// A device's way home: dials the coordinator over Buoy when needed, and keeps the connection.
pub struct Away {
    key: ed25519_dalek::SigningKey,
    coordinator: PublicKey,
    hint: BuoyHint,
    conn: tokio::sync::Mutex<Option<(Endpoint, Connection)>>,
}

impl Away {
    pub fn new(key: ed25519_dalek::SigningKey, coordinator_key: &str, hint: BuoyHint) -> Result<Self> {
        let bytes: [u8; 32] = hex::decode(coordinator_key)?.try_into().map_err(|_| anyhow!("bad coordinator key"))?;
        Ok(Away { key, coordinator: PublicKey::from_bytes(&bytes)?, hint, conn: Default::default() })
    }

    pub fn hint(&self) -> &BuoyHint {
        &self.hint
    }

    async fn connection(&self) -> Result<Connection> {
        let mut c = self.conn.lock().await;
        if let Some((_, conn)) = c.as_ref() {
            if conn.close_reason().is_none() {
                return Ok(conn.clone());
            }
        }
        if let Some((ep, _)) = c.take() {
            ep.close().await;
        }
        let ep = Endpoint::builder(presets::Minimal).secret_key(secret(&self.key)).relay_mode(relay_mode(self.hint.relay.as_deref())?).bind().await?;
        let mut addr = EndpointAddr::new(self.coordinator);
        if let Some(u) = &self.hint.relay {
            addr = addr.with_relay_url(parse_relay(u)?);
        }
        for a in self.hint.addrs.iter().filter_map(|a| a.parse().ok()) {
            addr = addr.with_ip_addr(a);
        }
        let conn = match tokio::time::timeout(Duration::from_secs(20), ep.connect(addr, ALPN)).await {
            Ok(Ok(conn)) => conn,
            Ok(Err(e)) => {
                ep.close().await;
                return Err(anyhow!("cannot reach home over Buoy: {e}"));
            }
            Err(_) => {
                ep.close().await;
                anyhow::bail!("cannot reach home over Buoy (no answer in 20 s)");
            }
        };
        *c = Some((ep, conn.clone()));
        Ok(conn)
    }

    /// A new stream to the coordinator, for one request.
    pub async fn open(&self) -> Result<tokio::io::Join<iroh::endpoint::RecvStream, iroh::endpoint::SendStream>> {
        let conn = self.connection().await?;
        if let Ok((send, recv)) = conn.open_bi().await {
            return Ok(tokio::io::join(recv, send));
        }
        // The connection died since it was checked (or was turned away): once more, on a new one.
        let conn = self.connection().await?;
        match conn.open_bi().await {
            Ok((send, recv)) => Ok(tokio::io::join(recv, send)),
            Err(e) => Err(turned_away(&conn).unwrap_or_else(|| anyhow!("lost the connection home: {e}"))),
        }
    }

    /// A failed request, explained: the coordinator turned this device away, or `e` as it was.
    pub async fn explain(&self, e: anyhow::Error) -> anyhow::Error {
        let c = self.conn.lock().await;
        c.as_ref().and_then(|(_, conn)| turned_away(conn)).unwrap_or(e)
    }

    /// One request home; the whole response (status and body). For small requests made by this
    /// device itself (not the dashboard's, which `dashproxy` streams).
    pub async fn request(&self, method: &str, path: &str, body: Option<&serde_json::Value>) -> Result<(u16, Vec<u8>)> {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let body = body.map(|b| b.to_string()).unwrap_or_default();
        let mut s = self.open().await?;
        let auth = crate::auth::sign_share_request(&self.key, &format!("{method} {path}"));
        let head = format!("{method} {path} HTTP/1.0\r\nHost: clamor\r\n{}: {auth}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n", crate::auth::SHARE_AUTH_HEADER, body.len());
        // A refusal can arrive while the request is still being written: explain that too.
        let sent: std::io::Result<()> = async {
            s.write_all(head.as_bytes()).await?;
            s.write_all(body.as_bytes()).await?;
            s.flush().await
        }
        .await;
        if let Err(e) = sent {
            return Err(self.explain(e.into()).await);
        }
        let mut raw = Vec::new();
        match tokio::time::timeout(Duration::from_secs(120), s.read_to_end(&mut raw)).await {
            Ok(Ok(_)) => {}
            Ok(Err(e)) => return Err(self.explain(e.into()).await),
            Err(_) => anyhow::bail!("no answer from home in 2 minutes"),
        }
        let split = raw.windows(4).position(|w| w == b"\r\n\r\n").ok_or_else(|| anyhow!("bad response from home"))?;
        let status = String::from_utf8_lossy(&raw[..split]).lines().next().and_then(|l| l.split(' ').nth(1)).and_then(|c| c.parse().ok()).ok_or_else(|| anyhow!("bad status line"))?;
        Ok((status, raw[split + 4..].to_vec()))
    }

    /// A raw two-way link home for `path` (an HTTP upgrade), once the coordinator has the other
    /// end: what the coordinator sent after its answer, and the stream. Waits up to `wait`.
    pub async fn link(&self, path: &str, wait: Duration) -> Result<(Vec<u8>, tokio::io::Join<iroh::endpoint::RecvStream, iroh::endpoint::SendStream>)> {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut s = self.open().await?;
        let auth = crate::auth::sign_share_request(&self.key, &format!("POST {path}"));
        let head = format!("POST {path} HTTP/1.1\r\nHost: clamor\r\nConnection: Upgrade\r\nUpgrade: clamor-link\r\n{}: {auth}\r\nContent-Length: 0\r\n\r\n", crate::auth::SHARE_AUTH_HEADER);
        s.write_all(head.as_bytes()).await?;
        s.flush().await?;
        let mut raw = Vec::new();
        let mut buf = [0u8; 4096];
        let split = loop {
            if let Some(i) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                break i;
            }
            let n = tokio::time::timeout(wait, s.read(&mut buf)).await.map_err(|_| anyhow!("timed out"))??;
            if n == 0 {
                return Err(self.explain(anyhow!("the connection home closed")).await);
            }
            raw.extend_from_slice(&buf[..n]);
            if raw.len() > 64 << 10 {
                anyhow::bail!("bad response from home");
            }
        };
        let head = String::from_utf8_lossy(&raw[..split]).to_string();
        let status: u16 = head.lines().next().and_then(|l| l.split(' ').nth(1)).and_then(|c| c.parse().ok()).ok_or_else(|| anyhow!("bad status line"))?;
        if status != 101 {
            // The refusal's text (HTTP/1.1 keeps the stream open: read just its length).
            let len = head.lines().find_map(|l| l.split_once(':').filter(|(k, _)| k.eq_ignore_ascii_case("content-length")).and_then(|(_, v)| v.trim().parse::<usize>().ok())).unwrap_or(0).min(64 << 10);
            let mut rest = raw[split + 4..].to_vec();
            while rest.len() < len {
                match tokio::time::timeout(Duration::from_secs(5), s.read(&mut buf)).await {
                    Ok(Ok(n)) if n > 0 => rest.extend_from_slice(&buf[..n]),
                    _ => break,
                }
            }
            return Err(LinkRefused { status, message: String::from_utf8_lossy(&rest).trim().to_string() }.into());
        }
        Ok((raw[split + 4..].to_vec(), s))
    }

    /// The same way home, through the relay only (as from a network that allows no direct
    /// connection): for checking, at home, that the relay path works. Direct addresses only when
    /// there is no relay.
    pub fn relay_only(&self) -> Away {
        let hint = BuoyHint { relay: self.hint.relay.clone(), addrs: if self.hint.relay.is_some() { Vec::new() } else { self.hint.addrs.clone() } };
        Away { key: self.key.clone(), coordinator: self.coordinator, hint, conn: Default::default() }
    }

    /// Close the connection (a checking `Away` when done).
    pub async fn close(&self) {
        if let Some((ep, _)) = self.conn.lock().await.take() {
            ep.close().await;
        }
    }

    /// "direct", "relayed", or None when not connected.
    pub async fn path(&self) -> Option<&'static str> {
        let c = self.conn.lock().await;
        c.as_ref().filter(|(_, conn)| conn.close_reason().is_none()).map(|(_, conn)| path_of(conn))
    }
}

/// The coordinator answered a link request with something other than "go ahead".
#[derive(Debug)]
pub struct LinkRefused {
    pub status: u16,
    pub message: String,
}

impl std::fmt::Display for LinkRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} ({})", self.message, self.status)
    }
}

impl std::error::Error for LinkRefused {}

// ------------------------------------------------------------------- coordinator side

/// What the dashboard shows about Buoy.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Status {
    /// "off", "starting", "on" or "failed".
    pub state: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hint: Option<BuoyHint>,
    pub port: u16,
    /// Devices connected from away, by key: when, and how (direct or relayed).
    pub visitors: Vec<Visitor>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Visitor {
    pub key: String,
    pub since: u64,
    pub path: &'static str,
}

/// The coordinator's side, kept in the swarm state.
#[derive(Default)]
pub struct Home {
    /// The UDP port (`--buoy-port`).
    pub port: u16,
    pub status: Status,
    /// Woken when the settings change (or the devices allowed away change).
    pub changed: Arc<tokio::sync::Notify>,
    /// Open connections from away, by device key (for the status and to close a removed device's).
    pub conns: std::collections::HashMap<String, (u64, Connection)>,
}

/// Whether a device key may use Buoy: approved, and not kept at home.
pub fn allowed(profile: &crate::auth::CoordinatorProfile, key: &[u8; 32]) -> bool {
    let k = hex::encode(key);
    profile.approved.iter().any(|d| d.key == k && !d.stay_home)
}

/// Run Buoy on the coordinator for as long as the process lives, following the settings.
pub async fn run_home(shared: crate::coordinator::Shared, app: axum::Router, port: u16) {
    loop {
        let (settings, key, changed) = {
            let sw = shared.lock().unwrap();
            (sw.auth.profile.buoy.clone(), sw.auth.key.clone(), sw.buoy.changed.clone())
        };
        if !settings.on {
            set_state(&shared, "off", None, None, port);
            changed.notified().await;
            continue;
        }
        set_state(&shared, "starting", None, None, port);
        // The public relays: find the closest once, and keep it.
        if let Relay::Public { url: None } = &settings.relay {
            match closest_public_relay(&key).await {
                Ok(url) => {
                    let mut sw = shared.lock().unwrap();
                    if sw.auth.profile.buoy == settings {
                        sw.auth.profile.buoy.relay = Relay::Public { url: Some(url) };
                        sw.auth.save();
                    }
                }
                Err(e) => {
                    set_state(&shared, "failed", Some(format!("{e:#}")), None, port);
                    // Try again in a minute, or when the settings change.
                    let _ = tokio::time::timeout(Duration::from_secs(60), changed.notified()).await;
                }
            }
            continue;
        }
        let gate: Gate = {
            let s = shared.clone();
            Arc::new(move |k: &[u8; 32]| allowed(&s.lock().unwrap().auth.profile, k))
        };
        let ep = match relay_mode(settings.relay.url()) {
            Ok(mode) => bind_home(&key, port, mode, gate).await,
            Err(e) => Err(e),
        };
        let ep = match ep {
            Ok(ep) => ep,
            Err(e) => {
                set_state(&shared, "failed", Some(format!("{e:#}")), None, port);
                let _ = tokio::time::timeout(Duration::from_secs(60), changed.notified()).await;
                continue;
            }
        };
        if settings.relay.url().is_some() {
            // Wait (briefly) to be connected to the relay, so the hint carries it.
            let _ = tokio::time::timeout(Duration::from_secs(10), ep.online()).await;
        }
        let relay = settings.relay.url().map(str::to_string);
        let mut hint = hint_of(&ep, relay.as_deref());
        let mut warning = relay_warning(&ep, relay.as_deref());
        set_state(&shared, "on", warning.clone(), Some(hint.clone()), port);
        tell_devices(&shared, Some(hint.clone()));
        let mut tick = tokio::time::interval(Duration::from_secs(30));
        loop {
            tokio::select! {
                _ = changed.notified() => {
                    let still = shared.lock().unwrap().auth.profile.buoy == settings;
                    if !still {
                        break;
                    }
                    // The devices allowed away changed: close connections of keys no longer allowed.
                    close_disallowed(&shared);
                }
                _ = tick.tick() => {
                    let (now, warn) = (hint_of(&ep, relay.as_deref()), relay_warning(&ep, relay.as_deref()));
                    if now != hint || warn != warning {
                        let tell = now != hint;
                        (hint, warning) = (now, warn);
                        set_state(&shared, "on", warning.clone(), Some(hint.clone()), port);
                        if tell {
                            tell_devices(&shared, Some(hint.clone()));
                        }
                    }
                    refresh_visitors(&shared);
                }
                incoming = ep.accept() => {
                    let Some(incoming) = incoming else { break };
                    let (shared, app) = (shared.clone(), app.clone());
                    tokio::spawn(async move {
                        if let Ok(Ok(conn)) = tokio::time::timeout(Duration::from_secs(30), async { incoming.accept()?.await }).await {
                            serve_connection(shared, app, conn).await;
                        }
                    });
                }
            }
        }
        ep.close().await;
        shared.lock().unwrap().buoy.conns.clear();
        let on = shared.lock().unwrap().auth.profile.buoy.on;
        if !on {
            tell_devices(&shared, None);
        }
    }
}

fn set_state(shared: &crate::coordinator::Shared, state: &'static str, message: Option<String>, hint: Option<BuoyHint>, port: u16) {
    let mut sw = shared.lock().unwrap();
    let visitors = std::mem::take(&mut sw.buoy.status.visitors);
    sw.buoy.status = Status { state, message, hint, port, visitors };
}

fn refresh_visitors(shared: &crate::coordinator::Shared) {
    let mut sw = shared.lock().unwrap();
    sw.buoy.conns.retain(|_, (_, c)| c.close_reason().is_none());
    let mut v: Vec<Visitor> = sw.buoy.conns.iter().map(|(k, (since, c))| Visitor { key: k.clone(), since: *since, path: path_of(c) }).collect();
    v.sort_by(|a, b| a.key.cmp(&b.key));
    sw.buoy.status.visitors = v;
}

fn close_disallowed(shared: &crate::coordinator::Shared) {
    let mut sw = shared.lock().unwrap();
    let sw = &mut *sw;
    sw.buoy.conns.retain(|k, (_, c)| {
        let ok = hex::decode(k).ok().and_then(|b| <[u8; 32]>::try_from(b).ok()).is_some_and(|b| allowed(&sw.auth.profile, &b));
        if !ok {
            c.close(403u32.into(), b"no longer allowed away from home");
        }
        ok
    });
}

/// Tell connected devices (those that understand it) how to reach home now.
pub fn tell_devices(shared: &crate::coordinator::Shared, hint: Option<BuoyHint>) {
    let mut sw = shared.lock().unwrap();
    let mut told_keys = Vec::new();
    for e in sw.nodes.values() {
        if e.build.as_ref().is_some_and(|b| b.features.iter().any(|f| f == "buoy")) {
            if let Some(tx) = &e.tx {
                if tx.send(clamor_proto::Message::Buoy { hint: hint.clone() }).is_ok() {
                    told_keys.extend(e.key.clone());
                }
            }
        }
    }
    if let Some(h) = &hint {
        for k in told_keys {
            told(&mut sw.auth, &k, h);
        }
    }
}

/// How a hint's relay is remembered per device: its address, or "none" (direct only).
pub fn relay_label(hint: &BuoyHint) -> String {
    hint.relay.clone().unwrap_or_else(|| "none".into())
}

/// Device `key` was told `hint`: it knows the way home (until the relay changes).
pub fn told(auth: &mut crate::coordinator::SwarmAuth, key: &str, hint: &BuoyHint) {
    let label = relay_label(hint);
    if let Some(d) = auth.profile.approved.iter_mut().find(|d| d.key == key) {
        if d.buoy_relay.as_deref() != Some(label.as_str()) {
            d.buoy_relay = Some(label);
            auth.save();
        }
    }
}

/// One device's connection: each stream is one HTTP request to the dashboard's routes.
async fn serve_connection(shared: crate::coordinator::Shared, app: axum::Router, conn: Connection) {
    let key = *conn.remote_id().as_bytes();
    let key_hex = hex::encode(key);
    shared.lock().unwrap().buoy.conns.insert(key_hex.clone(), (clamor_proto::unix_now(), conn.clone()));
    refresh_visitors(&shared);
    let app = app.layer(axum::Extension(crate::access::Via::Buoy(key)));
    loop {
        let Ok((send, recv)) = conn.accept_bi().await else { break };
        let app = app.clone();
        tokio::spawn(async move {
            let io = hyper_util::rt::TokioIo::new(tokio::io::join(recv, send));
            let svc = hyper_util::service::TowerToHyperService::new(app);
            // Upgrades: a private ring's links (see `api_ring_link`).
            let _ = hyper::server::conn::http1::Builder::new().serve_connection(io, svc).with_upgrades().await;
        });
    }
    let mut sw = shared.lock().unwrap();
    if sw.buoy.conns.get(&key_hex).is_some_and(|(_, c)| c.stable_id() == conn.stable_id()) {
        sw.buoy.conns.remove(&key_hex);
        // Its private ring's links went through this connection.
        crate::pipeline::close_away(&mut sw, &key);
    }
    drop(sw);
    refresh_visitors(&shared);
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    /// A swarm with two approved devices (two people), Buoy on with no relay (direct only, on a
    /// free port), and a route behind the dashboard's own access check that says who asked.
    async fn home(dir: &std::path::Path) -> (crate::coordinator::Shared, ed25519_dalek::SigningKey, ed25519_dalek::SigningKey) {
        use crate::people::{Person, Role};
        let mut profile = crate::auth::CoordinatorProfile::load_or_create(dir, "t", Some("tiny-test-words")).unwrap();
        let key = crate::auth::Device::load_or_create(dir).unwrap().swarm_key(&profile.swarm_id);
        let (a, b) = (ed25519_dalek::SigningKey::from_bytes(&[7; 32]), ed25519_dalek::SigningKey::from_bytes(&[8; 32]));
        for (k, who) in [(&a, "pa"), (&b, "pb")] {
            profile.people.push(Person { id: who.into(), name: who.into(), role: Role::Member, pin: None, created_unix: 0, reply_style: None, answer_style: None, thinking: None, effort: None, last_model: None, mcp: Vec::new(), online: false, api_keys: Vec::new() });
            profile.approved.push(crate::auth::ApprovedDevice { key: crate::auth::key_hex(&k.verifying_key()), name: who.into(), approved_unix: 0, person: who.into(), stay_home: false, buoy_relay: None });
        }
        profile.buoy = Settings { on: true, relay: Relay::None };
        let engine = crate::stage::EngineConfig { models_dir: dir.join("models"), device: "cpu".into(), threads: 1, cache_dir: dir.join("cache"), share_key: None, swarm_id: None, cache_max: 0, tls: None };
        let auth = crate::coordinator::SwarmAuth::new(profile, key, dir.to_path_buf());
        let shared: crate::coordinator::Shared = Arc::new(std::sync::Mutex::new(crate::coordinator::Swarm::new("t".into(), auth, clamor_proto::NodeId("coord".into()), engine, 0, true, None)));
        let who = |axum::Extension(c): axum::Extension<crate::access::Caller>| async move { c.person };
        let app = axum::Router::new()
            .route("/who", axum::routing::get(who))
            .route("/api/buoy/private", axum::routing::post(api_private_open))
            .route("/api/buoy/ring/{ring}/{end}", axum::routing::post(api_ring_link))
            .layer(axum::middleware::from_fn_with_state(shared.clone(), crate::access::layer)).with_state(shared.clone());
        tokio::spawn(run_home(shared.clone(), app, 0));
        for _ in 0..100 {
            if shared.lock().unwrap().buoy.status.state == "on" {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        (shared, a, b)
    }

    fn away(shared: &crate::coordinator::Shared, key: &ed25519_dalek::SigningKey) -> Away {
        let sw = shared.lock().unwrap();
        let hint = sw.buoy.status.hint.clone().expect("Buoy is on");
        Away::new(key.clone(), &crate::auth::key_hex(&sw.auth.key.verifying_key()), hint).unwrap()
    }

    /// One request over Buoy, signed by `signer` (or not): the status and body.
    async fn ask(a: &Away, signer: Option<&ed25519_dalek::SigningKey>) -> anyhow::Result<(u16, String)> {
        let mut io = a.open().await?;
        let auth = signer.map(|k| format!("{}: {}\r\n", crate::auth::SHARE_AUTH_HEADER, crate::auth::sign_share_request(k, "GET /who"))).unwrap_or_default();
        io.write_all(format!("GET /who HTTP/1.0\r\nHost: clamor\r\n{auth}\r\n").as_bytes()).await?;
        let mut out = Vec::new();
        tokio::time::timeout(Duration::from_secs(10), io.read_to_end(&mut out)).await??;
        let text = String::from_utf8_lossy(&out).to_string();
        let status = text.split(' ').nth(1).and_then(|c| c.parse().ok()).unwrap_or(0);
        Ok((status, text.split("\r\n\r\n").nth(1).unwrap_or_default().to_string()))
    }

    /// Private chats away from home: the links of a ring are only for that ring's own device (here
    /// there is none), and asking for a ring says plainly why there can't be one.
    #[tokio::test]
    async fn private_ring_links_are_only_for_their_own_ring() {
        let dir = std::env::temp_dir().join(format!("clamor-buoy-ring-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (shared, a, _) = home(&dir).await;
        let from_a = away(&shared, &a);
        let e = from_a.link("/api/buoy/ring/7/tail", Duration::from_secs(10)).await.unwrap_err();
        assert_eq!(e.downcast_ref::<LinkRefused>().map(|r| r.status), Some(404), "{e:#}");
        let e = from_a.link("/api/buoy/ring/7/elsewhere", Duration::from_secs(10)).await.unwrap_err();
        assert_eq!(e.downcast_ref::<LinkRefused>().map(|r| r.status), Some(404), "{e:#}");
        let (status, body) = from_a.request("POST", "/api/buoy/private", Some(&serde_json::json!({ "tls_fp": "ab".repeat(32) }))).await.unwrap();
        assert_eq!((status, String::from_utf8_lossy(&body).contains("no model is running")), (409, true), "{}", String::from_utf8_lossy(&body));
        let (status, _) = from_a.request("POST", "/api/buoy/private", Some(&serde_json::json!({ "tls_fp": "not a fingerprint" }))).await.unwrap();
        assert_eq!(status, 400);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn only_approved_devices_get_in_and_only_as_themselves() {
        let dir = std::env::temp_dir().join(format!("clamor-buoy-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (shared, a, b) = home(&dir).await;
        let from_a = away(&shared, &a);
        assert_eq!(ask(&from_a, Some(&a)).await.unwrap(), (200, "pa".to_string()), "an approved device, signed");
        assert_eq!(from_a.path().await, Some("direct"));
        // Unsigned: refused, though everything here is on this machine (never "the coordinator
        // machine itself", who would be the owner).
        assert_eq!(ask(&from_a, None).await.unwrap().0, 401);
        // Signed by another approved device, over a's connection: refused.
        assert_eq!(ask(&from_a, Some(&b)).await.unwrap().0, 401);
        // A key the swarm never approved does not get a connection at all.
        let stranger = ed25519_dalek::SigningKey::from_bytes(&[9; 32]);
        assert!(ask(&away(&shared, &stranger), Some(&stranger)).await.is_err(), "unknown keys are turned away");
        assert_eq!(shared.lock().unwrap().buoy.status.visitors.len(), 1, "a is connected from away");

        // Kept at home: its open connection is closed, and a new one refused.
        {
            let mut sw = shared.lock().unwrap();
            let k = crate::auth::key_hex(&a.verifying_key());
            sw.auth.profile.approved.iter_mut().find(|d| d.key == k).unwrap().stay_home = true;
            sw.buoy.changed.notify_one();
        }
        tokio::time::sleep(Duration::from_millis(300)).await;
        let e = ask(&from_a, Some(&a)).await.unwrap_err();
        tokio::time::sleep(Duration::from_millis(100)).await;
        let e = from_a.explain(e).await.to_string();
        assert!(e.contains("does not let this device in"), "kept at home, told so: {e}");
        let from_b = away(&shared, &b);
        assert_eq!(ask(&from_b, Some(&b)).await.unwrap(), (200, "pb".to_string()), "others still can");

        // Buoy switched off: nobody gets in.
        shared.lock().unwrap().auth.profile.buoy.on = false;
        shared.lock().unwrap().buoy.changed.notify_one();
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert_eq!(shared.lock().unwrap().buoy.status.state, "off");
        let port: std::net::SocketAddr = from_b.hint().addrs[0].parse().unwrap();
        assert!(std::net::UdpSocket::bind(("0.0.0.0", port.port())).is_ok(), "nothing listens on Buoy's port");
        assert_eq!(from_b.path().await, None, "the open connection was closed");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn relay_addresses_are_checked() {
        assert!(parse_relay("https://relay.example.com").is_ok());
        assert!(parse_relay("ftp://relay.example.com").is_err());
        assert!(parse_relay("not a url").is_err());
        assert!(matches!(relay_mode(None).unwrap(), RelayMode::Disabled));
    }

    #[test]
    fn settings_default_to_off_with_the_public_relays() {
        let s: Settings = serde_json::from_str("{}").unwrap();
        assert_eq!(s, Settings { on: false, relay: Relay::Public { url: None } });
        let own: Settings = serde_json::from_str(r#"{"on":true,"relay":{"kind":"own","url":"https://r.example"}}"#).unwrap();
        assert_eq!(own.relay.url(), Some("https://r.example"));
        assert_eq!(serde_json::from_str::<Relay>(r#"{"kind":"none"}"#).unwrap(), Relay::None);
    }
}

// ------------------------------------------------------------------------- dashboard API

type ApiResult = Result<axum::Json<serde_json::Value>, (axum::http::StatusCode, String)>;

/// GET /api/buoy: the settings, the state, and every approved device (allowed away or not,
/// connected from away now).
pub async fn api_status(axum::extract::State(shared): axum::extract::State<crate::coordinator::Shared>) -> axum::Json<serde_json::Value> {
    refresh_visitors(&shared);
    let sw = shared.lock().unwrap();
    let p = &sw.auth.profile;
    let devices: Vec<serde_json::Value> = p
        .approved
        .iter()
        .map(|d| {
            let away = sw.buoy.status.visitors.iter().find(|v| v.key == d.key);
            let person = p.person(&d.person).map(|x| x.name.clone());
            let knows = sw.buoy.status.hint.as_ref().is_some_and(|h| d.buoy_relay.as_deref() == Some(relay_label(h).as_str()));
            serde_json::json!({ "key": d.key, "name": p.device_names.get(&d.name).cloned().unwrap_or_else(|| d.name.clone()), "person": person, "allowed": !d.stay_home, "knows_way": knows, "away": away.map(|v| serde_json::json!({ "since": v.since, "path": v.path })) })
        })
        .collect();
    serde_json::json!({ "settings": p.buoy, "status": sw.buoy.status, "devices": devices }).into()
}

#[derive(Deserialize)]
pub struct SetReq {
    pub on: bool,
    #[serde(default)]
    pub relay: Option<Relay>,
}

/// POST /api/buoy {on, relay?} (the owner): switch Buoy on or off, or choose its relay.
pub async fn api_set(axum::extract::State(shared): axum::extract::State<crate::coordinator::Shared>, axum::Json(req): axum::Json<SetReq>) -> ApiResult {
    let bad = |m: String| (axum::http::StatusCode::BAD_REQUEST, m);
    let mut sw = shared.lock().unwrap();
    let mut s = sw.auth.profile.buoy.clone();
    s.on = req.on;
    if let Some(r) = req.relay {
        s.relay = match r {
            Relay::Own { url } => {
                parse_relay(&url).map_err(|e| bad(format!("{e:#}")))?;
                Relay::Own { url: url.trim().to_string() }
            }
            // Keep the public relay already picked, unless asked to pick again (url: null).
            Relay::Public { url: None } if matches!(s.relay, Relay::Public { .. }) => s.relay.clone(),
            other => other,
        };
    }
    if s != sw.auth.profile.buoy {
        sw.auth.profile.buoy = s;
        sw.auth.save();
        sw.buoy.changed.notify_one();
    }
    Ok(serde_json::json!({ "ok": true, "settings": sw.auth.profile.buoy }).into())
}

#[derive(Deserialize)]
pub struct DeviceReq {
    pub allowed: bool,
}

/// POST /api/buoy/devices/<key> {allowed} (admins): let a device use the swarm away from home, or not.
pub async fn api_device(axum::extract::State(shared): axum::extract::State<crate::coordinator::Shared>, axum::extract::Path(key): axum::extract::Path<String>, axum::Json(req): axum::Json<DeviceReq>) -> ApiResult {
    let mut sw = shared.lock().unwrap();
    let d = sw.auth.profile.approved.iter_mut().find(|d| d.key == key).ok_or((axum::http::StatusCode::NOT_FOUND, "no such device".to_string()))?;
    d.stay_home = !req.allowed;
    sw.auth.save();
    sw.buoy.changed.notify_one();
    Ok(serde_json::json!({ "ok": true }).into())
}

// ------------------------------------------------------------ private chats away from home

#[derive(Deserialize)]
pub struct PrivateReq {
    /// The asker's TLS certificate: the middle's devices pin it for the ring's links.
    tls_fp: String,
}

type Caller = axum::Extension<crate::access::Caller>;
type ViaExt = Option<axum::Extension<crate::access::Via>>;

/// The asking device's key, when the request came over Buoy, and its id.
fn away_device(caller: &crate::access::Caller, via: &ViaExt) -> Result<([u8; 32], clamor_proto::NodeId), (axum::http::StatusCode, String)> {
    let Some(axum::Extension(crate::access::Via::Buoy(key))) = via else {
        return Err((axum::http::StatusCode::BAD_REQUEST, "only for devices away from home".into()));
    };
    let device = caller.device.clone().ok_or((axum::http::StatusCode::BAD_REQUEST, "only for devices".to_string()))?;
    Ok((*key, clamor_proto::NodeId(device)))
}

/// POST /api/buoy/private: a private ring for a device away from home. Its assignment comes back
/// in the answer (the `PrivateAssign` message a device at home gets on its control connection).
pub async fn api_private_open(axum::extract::State(shared): axum::extract::State<crate::coordinator::Shared>, axum::Extension(caller): Caller, via: ViaExt, axum::Json(req): axum::Json<PrivateReq>) -> Result<axum::Json<serde_json::Value>, (axum::http::StatusCode, String)> {
    let (key, device) = away_device(&caller, &via)?;
    if clamor_transport::tls::parse_fingerprint(&req.tls_fp).is_err() {
        return Err((axum::http::StatusCode::BAD_REQUEST, "bad certificate fingerprint".into()));
    }
    let engine = shared.lock().unwrap().engine.clone();
    let m = crate::pipeline::open_private_for(&shared, &engine, &device, Some(crate::pipeline::AwayAsker { key, tls_fp: req.tls_fp })).map_err(|e| (axum::http::StatusCode::CONFLICT, format!("{e:#}")))?;
    Ok(axum::Json(serde_json::to_value(m).unwrap_or_default()))
}

/// POST /api/buoy/private/close
pub async fn api_private_close(axum::extract::State(shared): axum::extract::State<crate::coordinator::Shared>, axum::Extension(caller): Caller, via: ViaExt) -> Result<axum::Json<serde_json::Value>, (axum::http::StatusCode, String)> {
    let (key, _) = away_device(&caller, &via)?;
    crate::pipeline::close_away(&mut shared.lock().unwrap(), &key);
    Ok(axum::Json(serde_json::json!({ "ok": true })))
}

/// POST /api/buoy/ring/{ring}/{end} (an upgrade): one of a private ring's two links, passed
/// along by the coordinator. "head": the asker's head to the first middle stage (dialled now).
/// "tail": the last middle stage to the asker's tail (the next connection it makes, up to 10
/// minutes). The bytes are TLS between the asker and that stage: the coordinator can't read them.
pub async fn api_ring_link(axum::extract::State(shared): axum::extract::State<crate::coordinator::Shared>, axum::Extension(caller): Caller, via: ViaExt, axum::extract::Path((ring, end)): axum::extract::Path<(u32, String)>, mut req: axum::extract::Request) -> axum::response::Response {
    use axum::response::IntoResponse;
    let (key, _) = match away_device(&caller, &via) {
        Ok(k) => k,
        Err(e) => return e.into_response(),
    };
    let Some(on_upgrade) = req.extensions_mut().remove::<hyper::upgrade::OnUpgrade>() else {
        return (axum::http::StatusCode::BAD_REQUEST, "expected an upgrade").into_response();
    };
    let found = {
        let sw = shared.lock().unwrap();
        sw.pipelines.iter().flat_map(|p| p.rings.iter()).find(|r| r.ring == ring).and_then(|r| r.away.as_ref()).filter(|a| a.key == key).map(|a| (a.head_to.clone(), a.tails.clone()))
    };
    let Some((head_to, tails)) = found else {
        return (axum::http::StatusCode::NOT_FOUND, "no such private ring").into_response();
    };
    let tcp = match end.as_str() {
        "head" => match tokio::time::timeout(Duration::from_secs(10), tokio::net::TcpStream::connect(&head_to)).await {
            Ok(Ok(t)) => t,
            Ok(Err(e)) => return (axum::http::StatusCode::BAD_GATEWAY, format!("cannot reach the first part of the ring: {e}")).into_response(),
            Err(_) => return (axum::http::StatusCode::GATEWAY_TIMEOUT, "cannot reach the first part of the ring".to_string()).into_response(),
        },
        "tail" => {
            let mut rx = tails.lock().await;
            match tokio::time::timeout(Duration::from_secs(600), rx.recv()).await {
                Ok(Some(t)) => t,
                Ok(None) => return (axum::http::StatusCode::NOT_FOUND, "the private ring has ended").into_response(),
                Err(_) => return (axum::http::StatusCode::GATEWAY_TIMEOUT, "no connection yet").into_response(),
            }
        }
        _ => return (axum::http::StatusCode::NOT_FOUND, "no such link").into_response(),
    };
    let _ = tcp.set_nodelay(true);
    tokio::spawn(async move {
        let Ok(up) = on_upgrade.await else { return };
        let mut up = hyper_util::rt::TokioIo::new(up);
        let mut tcp = tcp;
        let _ = tokio::io::copy_bidirectional(&mut up, &mut tcp).await;
    });
    axum::response::Response::builder()
        .status(axum::http::StatusCode::SWITCHING_PROTOCOLS)
        .header(axum::http::header::CONNECTION, "upgrade")
        .header(axum::http::header::UPGRADE, "clamor-link")
        .body(axum::body::Body::empty())
        .unwrap()
}

// ------------------------------------------------------------------------------- checking

/// POST /api/buoy/check (admins): can a device away from home reach the coordinator? Dials it
/// the way such a device would: through the relay only (or directly to its addresses when there
/// is no relay), with a throwaway key, so being turned away proves the way works. It can't prove
/// a direct path from outside the house: that depends on the network a device is on.
pub async fn api_check(axum::extract::State(shared): axum::extract::State<crate::coordinator::Shared>) -> axum::Json<serde_json::Value> {
    let (hint, coordinator) = {
        let sw = shared.lock().unwrap();
        (sw.buoy.status.hint.clone().filter(|_| sw.auth.profile.buoy.on), sw.auth.key.verifying_key())
    };
    let Some(hint) = hint else {
        return serde_json::json!({ "ok": false, "message": "Buoy is not on" }).into();
    };
    let t0 = std::time::Instant::now();
    let r = check_reach(&hint, &coordinator).await;
    let ms = t0.elapsed().as_millis() as u64;
    match r {
        Ok(()) => serde_json::json!({ "ok": true, "ms": ms, "message": if hint.relay.is_some() { "Devices away from home can reach home through the relay" } else { "Reached home directly (from this network)" } }),
        Err(e) => serde_json::json!({ "ok": false, "ms": ms, "message": match &hint.relay { Some(u) => format!("Not through the relay ({u}): {e:#}"), None => format!("{e:#}") } }),
    }
    .into()
}

async fn check_reach(hint: &BuoyHint, coordinator: &ed25519_dalek::VerifyingKey) -> Result<()> {
    let stranger = ed25519_dalek::SigningKey::from_bytes(&crate::auth::random_bytes::<32>());
    let away = Away::new(stranger, &crate::auth::key_hex(coordinator), hint.clone())?.relay_only();
    let r = async {
        let conn = away.connection().await?;
        // The coordinator turns a stranger away right after the handshake: that answer is the proof.
        let _ = tokio::time::timeout(Duration::from_secs(10), conn.closed()).await;
        match turned_away(&conn) {
            Some(_) => Ok(()),
            None if conn.close_reason().is_none() => Ok(()),
            None => Err(anyhow!("the connection closed without an answer")),
        }
    }
    .await;
    away.close().await;
    match r {
        Err(e) if e.to_string().contains("does not let this device in") => Ok(()),
        r => r,
    }
}
