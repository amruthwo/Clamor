//! MCP (Model Context Protocol) client: tools from MCP servers for the model to use in chats.
//!
//! The swarm's admins add servers on the coordinator: a program it starts (spoken to over its
//! standard input and output; only the owner may add these, as they run on that computer) or a web
//! address (MCP's streamable HTTP). Clamor connects when a tool is first needed, lists the tools
//! and calls them; each person chooses which servers their chats may use.
//!
//! The protocol subset used: initialize, notifications/initialized, tools/list (with paging),
//! tools/call, and answering a server's ping. JSON-RPC 2.0; one message per line over stdio.
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::{oneshot, Mutex};

/// The protocol version Clamor speaks (servers answer with theirs; both are accepted).
const PROTOCOL: &str = "2025-06-18";
/// How long a request may take (a tool call can be slow: a web fetch, a build).
const TIMEOUT: Duration = Duration::from_secs(120);
/// Most text a tool result gives the model.
pub const MAX_RESULT: usize = 16 << 10;

/// A server the swarm's admins added.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ServerConfig {
    /// Short, unique, used in tool names ("files" -> files__read_file).
    pub id: String,
    pub name: String,
    #[serde(flatten)]
    pub kind: Kind,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Kind {
    /// A program on the coordinator.
    Command {
        program: String,
        #[serde(default)]
        args: Vec<String>,
        #[serde(default)]
        env: Vec<(String, String)>,
    },
    /// A server at a web address.
    Http {
        url: String,
        #[serde(default)]
        headers: Vec<(String, String)>,
    },
}

/// A tool a server offers, as Clamor shows it to the model and to people.
#[derive(Clone, Debug, Serialize)]
pub struct ToolInfo {
    pub server: String,
    /// The name the model calls: "<server id>__<tool>".
    pub name: String,
    pub tool: String,
    pub description: String,
    pub input_schema: Value,
    /// The server says it changes nothing: runs without asking.
    pub read_only: bool,
}

impl ToolInfo {
    /// The tool in OpenAI's shape, for the model's chat template.
    pub fn openai(&self) -> Value {
        json!({ "type": "function", "function": { "name": self.name, "description": self.description, "parameters": self.input_schema } })
    }
}

/// A valid tool name for models: letters, digits, '_' and '-', at most 64 characters.
pub fn tool_name(server: &str, tool: &str) -> String {
    let clean = |s: &str| s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '_' }).collect::<String>();
    let mut n = format!("{}__{}", clean(server), clean(tool));
    n.truncate(64);
    n
}

/// A server id from a name: lowercase letters, digits and '-'.
pub fn id_from(name: &str) -> String {
    let id: String = name.to_lowercase().chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '-' }).collect();
    let id = id.trim_matches('-').to_string();
    let mut out = String::new();
    for c in id.chars() {
        if !(c == '-' && out.ends_with('-')) {
            out.push(c);
        }
    }
    out.chars().take(24).collect::<String>().trim_end_matches('-').to_string()
}

// ---------------------------------------------------------------- one connection

enum Transport {
    Stdio {
        stdin: Arc<Mutex<tokio::process::ChildStdin>>,
        pending: Arc<std::sync::Mutex<HashMap<u64, oneshot::Sender<Value>>>>,
        _child: Mutex<tokio::process::Child>,
    },
    Http {
        url: String,
        headers: Vec<(String, String)>,
        session: std::sync::Mutex<Option<String>>,
    },
}

pub struct Conn {
    transport: Transport,
    next: AtomicU64,
    tools: Vec<ToolInfo>,
}

impl Conn {
    /// Start (or reach) the server, introduce Clamor, and list its tools.
    pub async fn open(cfg: &ServerConfig) -> Result<Conn, String> {
        let transport = match &cfg.kind {
            Kind::Command { program, args, env } => {
                let mut cmd = tokio::process::Command::new(program);
                cmd.args(args).envs(env.iter().cloned()).stdin(std::process::Stdio::piped()).stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::null()).kill_on_drop(true);
                let mut child = cmd.spawn().map_err(|e| format!("could not start {program}: {e}"))?;
                let stdin = Arc::new(Mutex::new(child.stdin.take().ok_or("no stdin")?));
                let stdout = child.stdout.take().ok_or("no stdout")?;
                let pending: Arc<std::sync::Mutex<HashMap<u64, oneshot::Sender<Value>>>> = Default::default();
                // Replies go to whoever waits for them; the server's own requests are answered
                // (ping) or declined; notifications are ignored.
                let (p2, w2) = (pending.clone(), stdin.clone());
                tokio::spawn(async move {
                    let mut lines = BufReader::new(stdout).lines();
                    while let Ok(Some(line)) = lines.next_line().await {
                        let Ok(msg) = serde_json::from_str::<Value>(&line) else { continue };
                        match (msg.get("id").and_then(Value::as_u64), msg.get("method").and_then(Value::as_str)) {
                            (Some(id), None) => {
                                if let Some(tx) = p2.lock().unwrap().remove(&id) {
                                    let _ = tx.send(msg);
                                }
                            }
                            (_, Some(method)) if msg.get("id").is_some() => {
                                let answer = if method == "ping" {
                                    json!({ "jsonrpc": "2.0", "id": msg["id"], "result": {} })
                                } else {
                                    json!({ "jsonrpc": "2.0", "id": msg["id"], "error": { "code": -32601, "message": "not supported by Clamor" } })
                                };
                                let _ = write_line(&w2, &answer).await;
                            }
                            _ => {}
                        }
                    }
                    // The server stopped: whoever waits gets nothing.
                    p2.lock().unwrap().clear();
                });
                Transport::Stdio { stdin, pending, _child: Mutex::new(child) }
            }
            Kind::Http { url, headers } => Transport::Http { url: url.clone(), headers: headers.clone(), session: std::sync::Mutex::new(None) },
        };
        Self::start(Conn { transport, next: AtomicU64::new(1), tools: Vec::new() }, cfg).await
    }

    async fn start(mut conn: Conn, cfg: &ServerConfig) -> Result<Conn, String> {
        conn.request("initialize", json!({ "protocolVersion": PROTOCOL, "capabilities": {}, "clientInfo": { "name": "Clamor", "version": env!("CARGO_PKG_VERSION") } })).await?;
        conn.notify("notifications/initialized", json!({})).await?;
        let mut tools = Vec::new();
        let mut cursor: Option<String> = None;
        for _ in 0..20 {
            let r = conn.request("tools/list", match &cursor { Some(c) => json!({ "cursor": c }), None => json!({}) }).await?;
            for t in r["tools"].as_array().into_iter().flatten() {
                let Some(name) = t["name"].as_str() else { continue };
                let ann = &t["annotations"];
                tools.push(ToolInfo {
                    server: cfg.id.clone(),
                    name: tool_name(&cfg.id, name),
                    tool: name.to_string(),
                    description: t["description"].as_str().unwrap_or("").to_string(),
                    input_schema: t.get("inputSchema").cloned().unwrap_or(json!({ "type": "object", "properties": {} })),
                    read_only: ann["readOnlyHint"].as_bool().unwrap_or(false) && !ann["destructiveHint"].as_bool().unwrap_or(false),
                });
            }
            cursor = r["nextCursor"].as_str().map(str::to_string);
            if cursor.is_none() {
                break;
            }
        }
        conn.tools = tools;
        Ok(conn)
    }

    pub fn tools(&self) -> &[ToolInfo] {
        &self.tools
    }

    /// Call a tool; its result as text for the model (and whether the server called it an error).
    pub async fn call(&self, tool: &str, arguments: Value) -> Result<(String, bool), String> {
        let args = if arguments.is_object() { arguments } else { json!({}) };
        let r = self.request("tools/call", json!({ "name": tool, "arguments": args })).await?;
        let is_error = r["isError"].as_bool().unwrap_or(false);
        let mut text = String::new();
        for c in r["content"].as_array().into_iter().flatten() {
            let piece = match c["type"].as_str() {
                Some("text") => c["text"].as_str().unwrap_or("").to_string(),
                Some("image") => "[an image]".to_string(),
                Some("audio") => "[audio]".to_string(),
                Some("resource") => c["resource"]["text"].as_str().map(str::to_string).unwrap_or_else(|| format!("[{}]", c["resource"]["uri"].as_str().unwrap_or("a resource"))),
                Some("resource_link") => format!("[{}]", c["uri"].as_str().unwrap_or("a link")),
                _ => String::new(),
            };
            if !piece.is_empty() {
                if !text.is_empty() {
                    text.push('\n');
                }
                text.push_str(&piece);
            }
        }
        if let Some(s) = r.get("structuredContent").filter(|_| text.is_empty()) {
            text = s.to_string();
        }
        if text.len() > MAX_RESULT {
            let mut end = MAX_RESULT;
            while !text.is_char_boundary(end) {
                end -= 1;
            }
            text.truncate(end);
            text.push_str("\n[... cut: the result was longer]");
        }
        Ok((text, is_error))
    }

    async fn notify(&self, method: &str, params: Value) -> Result<(), String> {
        let msg = json!({ "jsonrpc": "2.0", "method": method, "params": params });
        match &self.transport {
            Transport::Stdio { stdin, .. } => write_line(stdin, &msg).await,
            Transport::Http { .. } => self.http(msg, false).await.map(|_| ()),
        }
    }

    async fn request(&self, method: &str, params: Value) -> Result<Value, String> {
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        let msg = json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params });
        let reply = match &self.transport {
            Transport::Stdio { stdin, pending, .. } => {
                let (tx, rx) = oneshot::channel();
                pending.lock().unwrap().insert(id, tx);
                write_line(stdin, &msg).await?;
                match tokio::time::timeout(TIMEOUT, rx).await {
                    Ok(Ok(v)) => v,
                    Ok(Err(_)) => return Err("the tool server stopped".into()),
                    Err(_) => {
                        pending.lock().unwrap().remove(&id);
                        return Err(format!("the tool server did not answer {method} in {} s", TIMEOUT.as_secs()));
                    }
                }
            }
            Transport::Http { .. } => self.http(msg, true).await?.ok_or("no answer")?,
        };
        if let Some(e) = reply.get("error") {
            return Err(e["message"].as_str().unwrap_or("the tool server reported an error").to_string());
        }
        Ok(reply.get("result").cloned().unwrap_or(Value::Null))
    }

    /// One message over MCP's streamable HTTP: a POST; the answer comes as JSON or as a stream of
    /// server-sent events (the one with our id is the answer). The session id the server gives on
    /// initialize goes with every later message.
    async fn http(&self, msg: Value, want_answer: bool) -> Result<Option<Value>, String> {
        let Transport::Http { url, headers, session } = &self.transport else { unreachable!() };
        let (url, headers, sid) = (url.clone(), headers.clone(), session.lock().unwrap().clone());
        let id = msg.get("id").cloned();
        let initializing = msg["method"] == "initialize";
        let res = tokio::task::spawn_blocking(move || -> Result<(Option<Value>, Option<String>), String> {
            let agent = ureq::Agent::config_builder().timeout_global(Some(TIMEOUT)).http_status_as_error(false).build().new_agent();
            let mut req = agent.post(&url).header("Content-Type", "application/json").header("Accept", "application/json, text/event-stream");
            for (k, v) in &headers {
                req = req.header(k.as_str(), v.as_str());
            }
            if let Some(s) = &sid {
                req = req.header("Mcp-Session-Id", s.as_str());
            }
            if !initializing {
                req = req.header("MCP-Protocol-Version", PROTOCOL);
            }
            let mut resp = req.send(msg.to_string().as_bytes()).map_err(|e| format!("could not reach the tool server: {e}"))?;
            let status = resp.status().as_u16();
            let new_sid = resp.headers().get("mcp-session-id").and_then(|v| v.to_str().ok()).map(str::to_string);
            if status == 202 || status == 204 {
                return Ok((None, new_sid));
            }
            if status >= 400 {
                let body = resp.body_mut().read_to_string().unwrap_or_default();
                return Err(format!("the tool server answered {status}: {}", body.chars().take(200).collect::<String>()));
            }
            let sse = resp.headers().get("content-type").and_then(|v| v.to_str().ok()).is_some_and(|c| c.starts_with("text/event-stream"));
            let mut body = resp.into_body();
            let reader = std::io::BufReader::new(body.as_reader());
            if !sse {
                let v: Value = serde_json::from_reader(reader).map_err(|e| format!("the tool server's answer is not JSON: {e}"))?;
                return Ok((Some(v), new_sid));
            }
            let mut data = String::new();
            for line in std::io::BufRead::lines(reader) {
                let line = line.map_err(|e| e.to_string())?;
                if let Some(d) = line.strip_prefix("data:") {
                    data.push_str(d.trim_start());
                } else if line.is_empty() && !data.is_empty() {
                    let v = serde_json::from_str::<Value>(&data).ok();
                    if let Some(v) = v.filter(|v| id.is_some() && v.get("id") == id.as_ref() && v.get("method").is_none()) {
                        return Ok((Some(v), new_sid));
                    }
                    data.clear();
                }
            }
            Ok((None, new_sid))
        })
        .await
        .map_err(|e| e.to_string())??;
        if let Some(s) = res.1 {
            *session.lock().unwrap() = Some(s);
        }
        if want_answer && res.0.is_none() {
            return Err("the tool server sent no answer".into());
        }
        Ok(res.0)
    }
}

async fn write_line(stdin: &Mutex<tokio::process::ChildStdin>, msg: &Value) -> Result<(), String> {
    let mut line = msg.to_string();
    line.push('\n');
    let mut w = stdin.lock().await;
    w.write_all(line.as_bytes()).await.map_err(|e| format!("the tool server stopped: {e}"))?;
    w.flush().await.map_err(|e| e.to_string())
}

// ---------------------------------------------------------------- all servers

/// The swarm's servers (kept on the coordinator) and their live connections.
pub struct Manager {
    path: PathBuf,
    pub servers: Vec<ServerConfig>,
    conns: HashMap<String, Arc<Conn>>,
    /// Why a server could not be reached, last time.
    pub errors: HashMap<String, String>,
}

impl Manager {
    pub fn load(config_dir: &std::path::Path, swarm_id: &str) -> Manager {
        let path = config_dir.join("swarms").join(format!("mcp-{swarm_id}.json"));
        let servers = std::fs::read_to_string(&path).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default();
        Manager { path, servers, conns: HashMap::new(), errors: HashMap::new() }
    }

    fn save(&self) {
        if let Some(dir) = self.path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let _ = std::fs::write(&self.path, serde_json::to_string_pretty(&self.servers).unwrap_or_default());
    }

    pub fn add(&mut self, cfg: ServerConfig) -> Result<(), String> {
        if cfg.id.is_empty() {
            return Err("give the server a name".into());
        }
        if self.servers.iter().any(|s| s.id == cfg.id) {
            return Err(format!("there is already a server called {}", cfg.id));
        }
        self.servers.push(cfg);
        self.save();
        Ok(())
    }

    pub fn remove(&mut self, id: &str) -> bool {
        let before = self.servers.len();
        self.servers.retain(|s| s.id != id);
        self.conns.remove(id);
        self.errors.remove(id);
        self.save();
        before != self.servers.len()
    }

    pub fn connected(&self, id: &str) -> Option<Arc<Conn>> {
        self.conns.get(id).cloned()
    }

    pub fn put(&mut self, id: &str, conn: Arc<Conn>) {
        self.errors.remove(id);
        self.conns.insert(id.to_string(), conn);
    }

    pub fn failed(&mut self, id: &str, why: String) {
        self.conns.remove(id);
        self.errors.insert(id.to_string(), why);
    }

    /// A tool's server id and its own name.
    pub fn split_name(t: &ToolInfo) -> (String, String) {
        (t.server.clone(), t.tool.clone())
    }

    pub fn config(&self, id: &str) -> Option<ServerConfig> {
        self.servers.iter().find(|s| s.id == id).cloned()
    }
}

/// A server's connection, opening it if needed (outside any lock: starting a program or reaching
/// a web address takes time).
pub async fn conn(mgr: &std::sync::Mutex<Manager>, id: &str) -> Result<Arc<Conn>, String> {
    let cfg = {
        let m = mgr.lock().unwrap();
        if let Some(c) = m.connected(id) {
            return Ok(c);
        }
        m.config(id).ok_or_else(|| format!("no tool server called {id}"))?
    };
    match Conn::open(&cfg).await {
        Ok(c) => {
            let c = Arc::new(c);
            mgr.lock().unwrap().put(id, c.clone());
            Ok(c)
        }
        Err(e) => {
            mgr.lock().unwrap().failed(id, e.clone());
            Err(e)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        assert_eq!(tool_name("files", "read.file"), "files__read_file");
        assert!(tool_name("x", &"y".repeat(100)).len() <= 64);
        assert_eq!(id_from("My GitHub  Tools!"), "my-github-tools");
    }

    /// A program over stdio: tools from both pages, read-only told apart, its ping answered,
    /// tools called, a server error and a missing tool reported.
    #[tokio::test]
    async fn a_program_server() {
        if std::process::Command::new("python3").arg("--version").output().is_err() {
            return;
        }
        let script = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/fake_mcp.py");
        let cfg = ServerConfig { id: "fake".into(), name: "Fake".into(), kind: Kind::Command { program: "python3".into(), args: vec![script.into()], env: vec![] } };
        let c = Conn::open(&cfg).await.unwrap();
        let names: Vec<&str> = c.tools().iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, ["fake__add", "fake__write_note"], "both pages");
        assert!(c.tools()[0].read_only && !c.tools()[1].read_only);
        assert_eq!(c.call("add", json!({ "a": 2, "b": 3 })).await.unwrap(), ("5".to_string(), false));
        assert_eq!(c.call("write.note", json!({ "text": "hi" })).await.unwrap().0, "saved (1 notes)");
        assert_eq!(c.call("nope", json!({})).await.unwrap(), ("no such tool".to_string(), true));
    }

    /// Streamable HTTP: the session id from initialize goes with later requests; an answer may
    /// come as server-sent events.
    #[tokio::test]
    async fn a_web_server() {
        use axum::http::HeaderMap;
        async fn handle(headers: HeaderMap, axum::Json(msg): axum::Json<Value>) -> axum::response::Response {
            use axum::response::IntoResponse;
            let id = msg["id"].clone();
            match msg["method"].as_str().unwrap_or("") {
                "initialize" => ([("mcp-session-id", "s-123")], axum::Json(json!({ "jsonrpc": "2.0", "id": id, "result": { "protocolVersion": PROTOCOL, "capabilities": {} } }))).into_response(),
                _ if headers.get("mcp-session-id").and_then(|v| v.to_str().ok()) != Some("s-123") => (axum::http::StatusCode::BAD_REQUEST, "no session").into_response(),
                "notifications/initialized" => axum::http::StatusCode::ACCEPTED.into_response(),
                "tools/list" => {
                    let body = format!(": hello\n\ndata: {}\n\ndata: {}\n\n", json!({ "jsonrpc": "2.0", "method": "notifications/message", "params": {} }), json!({ "jsonrpc": "2.0", "id": id, "result": { "tools": [{ "name": "time", "description": "The time.", "inputSchema": { "type": "object" } }] } }));
                    ([("content-type", "text/event-stream")], body).into_response()
                }
                "tools/call" => axum::Json(json!({ "jsonrpc": "2.0", "id": id, "result": { "content": [{ "type": "text", "text": "12:00" }] } })).into_response(),
                _ => axum::http::StatusCode::NOT_FOUND.into_response(),
            }
        }
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, axum::Router::new().route("/mcp", axum::routing::post(handle))).await.unwrap() });
        let cfg = ServerConfig { id: "web".into(), name: "Web".into(), kind: Kind::Http { url: format!("http://{addr}/mcp"), headers: vec![] } };
        let c = Conn::open(&cfg).await.unwrap();
        assert_eq!(c.tools().iter().map(|t| t.name.as_str()).collect::<Vec<_>>(), ["web__time"]);
        assert_eq!(c.call("time", json!({})).await.unwrap().0, "12:00");
    }
}
