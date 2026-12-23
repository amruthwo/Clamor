//! End to end with real processes: a coordinator and two members on localhost, a pipeline set up
//! through the HTTP API, and generation compared with the numpy reference.
//!
//! Needs python3 with numpy + gguf (skips without, unless CLAMOR_REQUIRE_PY=1).
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const PROMPT: [u32; 6] = [1, 5, 9, 23, 42, 7];
const N_GEN: usize = 16;

fn python_fixture(dir: &Path) -> Option<Vec<u32>> {
    let tools = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools");
    let model = dir.join("tiny.gguf");
    let py = |args: Vec<String>| Command::new("python3").args(&args).output().map(|o| o.status.success()).unwrap_or(false);
    // A huge declared context (16M tokens) lets a test request a pipeline that cannot fit in
    // memory; the other tests ask for 64 tokens.
    let ok = py(vec![format!("{tools}/gen_tiny_llama.py"), model.display().to_string(), "--layers".into(), "4".into(), "--bytes-vocab".into(), "--ctx".into(), "16777216".into()])
        && py(vec![
            format!("{tools}/ref_forward.py"),
            model.display().to_string(),
            dir.join("ref.npz").display().to_string(),
            "--tokens".into(),
            PROMPT.map(|t| t.to_string()).join(","),
            "--generate".into(),
            N_GEN.to_string(),
            "--raw".into(),
            dir.join("ref").display().to_string(),
        ]);
    if !ok {
        if std::env::var("CLAMOR_REQUIRE_PY").as_deref() == Ok("1") {
            panic!("python3 with numpy+gguf is required (CLAMOR_REQUIRE_PY=1)");
        }
        eprintln!("skipping: python3 with numpy+gguf not available");
        return None;
    }
    Some(std::fs::read_to_string(dir.join("ref/generated.txt")).unwrap().split(',').map(|t| t.parse().unwrap()).collect())
}

/// A free port for a listener, outside the OS's ephemeral range (see `free_port_run`: ports
/// from that range get reused as the source ports of other tests' outgoing connections, which
/// once made a coordinator's dashboard unreachable mid-test on CI).
fn free_port() -> u16 {
    free_port_run(1)
}

/// A run of `n` consecutive free ports (data ports for the stages). Chosen from 20000-32000,
/// below every OS's ephemeral range: ports from that range get reused for the test processes'
/// own outgoing connections (seen on macOS and Windows CI). Tests in this binary run in
/// parallel, so ranges handed out here are remembered (start and length: a run of 64 for
/// private rings is mostly unbound until used) and never given out twice.
fn free_port_run(n: u16) -> u16 {
    static TAKEN: std::sync::Mutex<Vec<(u16, u16)>> = std::sync::Mutex::new(Vec::new());
    let mut seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().subsec_nanos() as u64 ^ (std::process::id() as u64) << 20;
    for _ in 0..500 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let base = 20_000 + (seed % 12_000) as u16;
        let mut taken = TAKEN.lock().unwrap();
        if taken.iter().any(|&t| overlaps(t, (base, n))) {
            continue;
        }
        if (0..n).all(|i| TcpListener::bind(("0.0.0.0", base + i)).is_ok()) {
            taken.push((base, n));
            return base;
        }
    }
    panic!("no free port run");
}

/// Whether port runs (start, length) share a port.
fn overlaps(a: (u16, u16), b: (u16, u16)) -> bool {
    a.0 < b.0 + b.1 && b.0 < a.0 + a.1
}

#[test]
fn port_runs_given_out_never_overlap() {
    // Before: only a run's start was remembered and compared with the new run's length, so a
    // single port could land inside an earlier run of 64 (a flaky "Address already in use").
    assert!(overlaps((21600, 64), (21636, 1)));
    assert!(overlaps((21636, 1), (21600, 64)));
    assert!(!overlaps((21600, 64), (21664, 4)));
    assert!(!overlaps((21664, 4), (21600, 64)));
    let runs: Vec<(u16, u16)> = (0..40).map(|i| { let n = if i % 3 == 0 { 64 } else { 1 + i % 4 }; (free_port_run(n), n) }).collect();
    for (i, a) in runs.iter().enumerate() {
        for b in &runs[i + 1..] {
            assert!(!overlaps(*a, *b), "{a:?} and {b:?}");
        }
    }
}

struct Proc(Child, &'static str, PathBuf);
impl Drop for Proc {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
        // A failing test shows what every process it started was doing.
        if std::thread::panicking() {
            let log = self.log();
            let tail: Vec<&str> = log.lines().rev().take(40).collect();
            eprintln!("--- {} (last lines) ---\n{}", self.1, tail.into_iter().rev().collect::<Vec<_>>().join("\n"));
        }
    }
}
impl Proc {
    fn log(&self) -> String {
        std::fs::read_to_string(&self.2).unwrap_or_default()
    }
}

/// The settings a device saved for the (only) swarm it is in.
fn swarm_settings(config_dir: &Path) -> Option<String> {
    let e = std::fs::read_dir(config_dir.join("swarms")).ok()?.flatten().find(|e| e.file_name().to_string_lossy().starts_with("settings-"))?;
    std::fs::read_to_string(e.path()).ok()
}

/// A per-process settings folder, so test nodes never touch the real ~/.config/clamor.
fn cfg_dir(dir: &Path, name: &str) -> String {
    dir.join(format!("{name}-config")).display().to_string()
}

fn spawn(dir: &Path, name: &'static str, args: &[&str]) -> Proc {
    spawn_env(dir, name, args, &[])
}

fn spawn_env(dir: &Path, name: &'static str, args: &[&str], env: &[(&str, &str)]) -> Proc {
    let log = dir.join(format!("{name}.log"));
    let f = std::fs::File::create(&log).unwrap();
    let child = Command::new(env!("CARGO_BIN_EXE_clamor-node")).args(args).envs(env.iter().copied()).stdout(Stdio::from(f.try_clone().unwrap())).stderr(Stdio::from(f)).spawn().unwrap();
    Proc(child, name, log)
}

/// Minimal HTTP/1.1 client: returns (status, JSON body or {"text": body}).
fn http(port: u16, method: &str, path: &str, body: Option<Value>) -> (u16, Value) {
    let (status, payload) = http_raw(port, method, path, body);
    (status, serde_json::from_str(&payload).unwrap_or_else(|_| json!({ "text": payload })))
}

/// `http`, returning the body as text (chunked encoding undone).
fn http_raw(port: u16, method: &str, path: &str, body: Option<Value>) -> (u16, String) {
    let body = body.map(|b| b.to_string()).unwrap_or_default();
    // A refused connection is retried for a few seconds: under the full suite's load a dashboard
    // can be briefly busy (this failed now and then with "connection refused"); a dashboard that
    // is really gone still fails the test.
    let mut tries = 0;
    let mut s = loop {
        match TcpStream::connect(("127.0.0.1", port)) {
            Ok(s) => break s,
            Err(e) if tries < 30 => {
                tries += 1;
                let _ = e;
                std::thread::sleep(Duration::from_millis(100));
            }
            Err(e) => panic!("cannot reach 127.0.0.1:{port}: {e}"),
        }
    };
    s.set_read_timeout(Some(Duration::from_secs(120))).unwrap();
    write!(s, "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
    let mut out = String::new();
    s.read_to_string(&mut out).unwrap();
    let status: u16 = out.split(' ').nth(1).and_then(|c| c.parse().ok()).unwrap_or(0);
    let (head, payload) = out.split_once("\r\n\r\n").unwrap_or((&out, ""));
    let payload = if head.to_ascii_lowercase().contains("transfer-encoding: chunked") { dechunk(payload) } else { payload.to_string() };
    (status, payload)
}

/// Undo HTTP/1.1 chunked transfer encoding (a streamed reply through a member's proxy).
fn dechunk(mut s: &str) -> String {
    let mut out = String::new();
    while let Some((size, rest)) = s.split_once("\r\n") {
        let n = usize::from_str_radix(size.trim(), 16).unwrap_or(0);
        if n == 0 {
            break;
        }
        out.push_str(&rest[..n.min(rest.len())]);
        s = rest.get(n + 2..).unwrap_or("");
    }
    out
}

/// Timeouts are generous: hosted CI runners (macOS especially) run these tests in parallel with
/// others that compile GPU shaders, and a coordinator once took over 30 s to open its portal.
/// HTTP with an optional cookie; returns (status, Set-Cookie value if any, JSON body).
fn http_c(port: u16, method: &str, path: &str, body: Option<Value>, cookie: Option<&str>) -> (u16, Option<String>, Value) {
    let body = body.map(|b| b.to_string()).unwrap_or_default();
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(120))).unwrap();
    let cookie = cookie.map(|c| format!("Cookie: {c}\r\n")).unwrap_or_default();
    write!(s, "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{cookie}Connection: close\r\n\r\n{body}", body.len()).unwrap();
    let mut out = String::new();
    s.read_to_string(&mut out).unwrap();
    let status: u16 = out.split(' ').nth(1).and_then(|c| c.parse().ok()).unwrap_or(0);
    let (head, payload) = out.split_once("\r\n\r\n").unwrap_or((&out, ""));
    let set_cookie = head.lines().find_map(|l| l.strip_prefix("set-cookie: ").or_else(|| l.strip_prefix("Set-Cookie: "))).and_then(|v| v.split(';').next()).map(str::to_string);
    (status, set_cookie, serde_json::from_str(payload).unwrap_or_else(|_| json!({ "text": payload })))
}

/// Send a chat message; the reply streams back one JSON object per line. Returns (status,
/// the progress lines, the finished message).
fn chat_send(port: u16, chat: &str, content: &str) -> (u16, Vec<Value>, Value) {
    let (st, text) = http_raw(port, "POST", &format!("/api/chats/{chat}/messages"), Some(json!({ "content": content })));
    let lines: Vec<Value> = text.lines().filter(|l| !l.trim().is_empty()).map(|l| serde_json::from_str(l).unwrap_or_else(|_| panic!("not JSON: {l}"))).collect();
    let done = lines.last().map(|l| l["done"].clone()).unwrap_or(Value::Null);
    (st, lines, done)
}

fn wait_for(what: &str, timeout: Duration, procs: &[&Proc], mut f: impl FnMut() -> bool) {
    let t0 = Instant::now();
    while t0.elapsed() < timeout {
        if f() {
            return;
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    let logs: Vec<String> = procs.iter().map(|p| format!("--- {} ---\n{}", p.1, p.log())).collect();
    panic!("timed out waiting for {what}\n{}", logs.join("\n"));
}

#[test]
fn coordinator_and_two_members_generate_through_the_api() {
    let dir = std::env::temp_dir().join(format!("clamor-node-e2e-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let Some(greedy) = python_fixture(&dir) else { return };
    let models = dir.display().to_string();
    let (ctrl, portal, data) = (free_port(), free_port(), free_port_run(6));
    let (ctrl_s, portal_s, data_s) = (format!("127.0.0.1:{ctrl}"), format!("127.0.0.1:{portal}"), data.to_string());

    let coord = spawn(&dir, "coordinator", &["coordinator", "--swarm", "t", "--passphrase", "tiny-test-words", "--id", "coord", "--bind", &ctrl_s, "--portal", &portal_s, "--models", &models, "--data-port", &data_s, "--quick-bench", "--no-update-check", "--config-dir", &cfg_dir(&dir, "coordinator"), "--participation", "full", "--allow-battery", "--priority", "normal"]);
    wait_for("the portal", Duration::from_secs(120), &[&coord], || TcpStream::connect(("127.0.0.1", portal)).is_ok());
    let a = spawn(&dir, "member-a", &["join", &ctrl_s, "--passphrase", "tiny-test-words", "--id", "a", "--models", &models, "--no-update-check", "--config-dir", &cfg_dir(&dir, "member-a"), "--participation", "full", "--allow-battery", "--priority", "normal"]);
    let b = spawn(&dir, "member-b", &["join", &ctrl_s, "--passphrase", "tiny-test-words", "--id", "b", "--models", &models, "--no-update-check", "--config-dir", &cfg_dir(&dir, "member-b"), "--participation", "full", "--allow-battery", "--priority", "normal"]);
    let all = [&coord, &a, &b];
    wait_for("members to finish the muster", Duration::from_secs(120), &all, || {
        let (_, r) = http(portal, "GET", "/api/roster", None);
        ["a", "b"].iter().all(|id| r["nodes"].as_array().is_some_and(|ns| ns.iter().any(|n| n["id"] == *id && n["state"] == "ready")))
    });

    let start = |stages: Value| {
        let (st, r) = http(portal, "POST", "/api/pipeline", Some(json!({ "model": "tiny.gguf", "ctx": 64, "stages": stages })));
        assert_eq!(st, 200, "{r}");
        // Generous: the first GPU-backend start in a new binary can compile shaders (macOS Metal
        // took 21 s on a CI runner) even when the stages run on the CPU.
        wait_for("the pipeline", Duration::from_secs(180), &all, || {
            let (_, r) = http(portal, "GET", "/api/pipeline", None);
            assert!(r["failure"].is_null(), "pipeline failed: {r}");
            r["ready"] == true
        });
        let (_, r) = http(portal, "GET", "/api/pipeline", None);
        r
    };
    let generate = || {
        let (st, r) = http(portal, "POST", "/api/generate", Some(json!({ "tokens": PROMPT, "max_new": N_GEN })));
        assert_eq!(st, 200, "{r}");
        assert_eq!(r["done"], "max_tokens", "{r}");
        r["tokens"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect::<Vec<u32>>()
    };

    // 1. Members hold every layer; the coordinator is an embedding-only head.
    let p = start(json!([{ "node": "a", "layers": [0, 2] }, { "node": "b", "layers": [2, 4] }]));
    let stages = p["pipeline"]["stages"].as_array().unwrap();
    assert_eq!(stages.len(), 3, "{p}");
    assert_eq!((stages[0]["node"].as_str(), stages[0]["layer_end"].as_u64()), (Some("coord"), Some(0)));
    assert_eq!(generate(), greedy, "embedding-only head + 2 members");

    // Text chat: the reply must equal rendering + tokenizing the conversation ourselves, generating
    // from those ids, and decoding. (The model is random, so the text itself is gibberish.)
    let messages = json!([{ "role": "system", "content": "Be brief." }, { "role": "user", "content": "Héllo 😀" }]);
    let (st, chat) = http(portal, "POST", "/api/chat", Some(json!({ "messages": messages, "max_new": 12 })));
    assert_eq!(st, 200, "{chat}");
    let tok = clamor_engine_ggml::Tokenizer::from_gguf(&clamor_engine_ggml::GgufFile::open(dir.join("tiny.gguf").to_str().unwrap()).unwrap()).unwrap();
    let msgs: Vec<clamor_engine_ggml::ChatMessage> = serde_json::from_value(messages).unwrap();
    let prompt = clamor_engine_ggml::encode_chat(&tok, &msgs).unwrap();
    assert_eq!(chat["prompt_tokens"].as_u64(), Some(prompt.len() as u64), "{chat}");
    let (_, generated) = http(portal, "POST", "/api/generate", Some(json!({ "tokens": prompt, "max_new": 12 })));
    let ids: Vec<u32> = generated["tokens"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect();
    assert_eq!(chat["message"]["content"].as_str(), Some(tok.decode(&ids, true).as_str()), "{chat}\n{generated}");
    assert_eq!(chat["done"], generated["done"]);
    // /v1/completions: a raw prompt, no chat template (code completion uses it). Fill-in-the-middle
    // needs a model with FIM tokens: this one has none, and says so.
    let (st, r) = http(portal, "POST", "/v1/completions", Some(json!({ "prompt": "Hello", "max_tokens": 5 })));
    assert_eq!(st, 200, "{r}");
    assert_eq!((r["object"].as_str(), r["usage"]["completion_tokens"].as_u64(), r["choices"][0]["finish_reason"].as_str()), (Some("text_completion"), Some(5), Some("length")), "{r}");
    let (st, r) = http(portal, "POST", "/v1/completions", Some(json!({ "prompt": "def f():", "suffix": "\nprint(f())", "max_tokens": 5 })));
    assert_eq!((st, r["error"]["code"].as_str()), (400, Some("fim_unsupported")), "{r}");
    let (st, r) = http(portal, "POST", "/api/chat", Some(json!({ "messages": [] })));
    assert_eq!(st, 400, "empty conversation: {r}");

    // 2. A new pipeline replaces the old one (new epoch); the coordinator holds layer 0 itself.
    let p2 = start(json!([{ "node": "coord", "layers": [0, 1] }, { "node": "a", "layers": [1, 3] }, { "node": "b", "layers": [3, 4] }]));
    assert!(p2["pipeline"]["epoch"].as_u64() > p["pipeline"]["epoch"].as_u64());
    assert_eq!(generate(), greedy, "coordinator with layers + 2 members");

    // Conversations: the group gets the message and the model's reply; the Home overview
    // shows the model running and the reply's speed.
    let (st, lines, done) = chat_send(portal, "group", "Hello");
    assert_eq!(st, 200, "{lines:?}");
    assert_eq!(done["role"], "assistant", "{lines:?}");
    assert!(done["error"].is_null() && done["tok_s"].as_f64().is_some_and(|t| t > 0.0), "{done}");
    // The reply arrives as it is written: progress lines (with the text so far) before the end.
    let n = done.get("content").and_then(|c| c.as_str()).map(|c| c.len()).unwrap_or(0);
    if n > 0 {
        assert!(lines.len() >= 2 && lines[..lines.len() - 1].iter().all(|l| l["done"].is_null() && l["text"].is_string()), "{lines:?}");
    }
    let (_, g) = http(portal, "GET", "/api/chats/group", None);
    let msgs = g["messages"].as_array().unwrap();
    assert_eq!((msgs.len(), msgs[0]["role"].as_str(), msgs[0]["content"].as_str()), (2, Some("user"), Some("Hello")), "{g}");
    let (_, o) = http(portal, "GET", "/api/overview", None);
    assert_eq!((o["model"]["state"].as_str(), o["health"]["online"].as_u64(), o["health"]["status"].as_str()), (Some("ready"), Some(3), Some("good")), "{o}");
    assert_eq!(o["speeds"].as_array().map(|s| s.len()), Some(1), "{o}");
    // What the person's answer settings can do with the running model (the Models tab card): the
    // test model has no chat template, so no thinking switch, no tools; every device takes settings.
    assert_eq!((o["model"]["can_skip_thinking"].as_bool(), o["model"]["thinks"].as_bool(), o["model"]["uses_tools"].as_bool(), o["model"]["request_settings"].as_bool()), (Some(false), Some(false), Some(false), Some(true)), "{o}");
    // Where the time goes: the trip round the ring per word, and each member's part (reported
    // in its heartbeats).
    wait_for("the members' times per word", Duration::from_secs(30), &all, || {
        let (_, map) = http(portal, "GET", "/api/swarm/map", None);
        let t = &map["model"]["timing"];
        t["round_ms"].as_f64().is_some_and(|r| r > 0.0) && t["stages"].as_array().is_some_and(|s| s.iter().filter(|s| s["node"] != "coord").all(|s| s["ms"].as_f64().is_some_and(|m| m > 0.0)))
    });
    // Where things are: each device's part of the model, and what the swarm loses without one.
    let (_, map) = http(portal, "GET", "/api/swarm/map", None);
    let stages = map["model"]["stages"].as_array().unwrap();
    assert_eq!(stages.len(), 3, "{map}");
    assert!(map["devices"].as_array().unwrap().iter().any(|d| d["id"] == "a" && d["online"] == true), "{map}");
    let (st, imp) = http(portal, "GET", "/api/nodes/a/impact", None);
    assert_eq!(st, 200, "{imp}");
    assert_eq!(imp["model"]["stage"]["of"], 4, "{imp}");
    assert!(imp["model"]["fits_without"].is_boolean() && imp["only_copies"].is_array(), "{imp}");
    assert_eq!(http(portal, "GET", "/api/nodes/ghost/impact", None).0, 404);
    assert_eq!(http(portal, "POST", "/api/chats/group/messages", Some(json!({ "content": "  " }))).0, 400);

    // Several models at once: another copy runs alongside (add), a holding a stage of each.
    let epoch_main = p2["pipeline"]["epoch"].as_u64().unwrap();
    let (st, r) = http(portal, "POST", "/api/pipeline", Some(json!({ "model": "tiny.gguf", "ctx": 64, "add": true, "stages": [{ "node": "coord", "layers": [0, 2] }, { "node": "a", "layers": [2, 4] }] })));
    assert_eq!(st, 200, "{r}");
    let epoch_added = r["pipeline"]["epoch"].as_u64().unwrap();
    wait_for("both models", Duration::from_secs(120), &all, || {
        let (_, r) = http(portal, "GET", "/api/pipeline", None);
        let ps = r["pipelines"].as_array().cloned().unwrap_or_default();
        assert!(ps.iter().all(|p| p["failure"].is_null()), "{r}");
        ps.len() == 2 && ps.iter().all(|p| p["ready"] == true)
    });
    let (_, r) = http(portal, "GET", "/api/pipeline", None);
    let ports: std::collections::HashSet<&str> = r["pipelines"].as_array().unwrap().iter().flat_map(|p| p["pipeline"]["stages"].as_array().unwrap()).map(|s| s["addr"].as_str().unwrap().rsplit(':').next().unwrap()).collect();
    assert_eq!(ports.len(), 5, "every stage of both models has its own port: {r}");
    assert_eq!(r["pipeline"]["epoch"].as_u64(), Some(epoch_main), "the first is still the main one");
    assert_eq!(generate(), greedy, "the first model, with another running alongside");
    // Stopping one leaves the other: a's stage of the added model survives the release.
    let (st, r) = http(portal, "DELETE", &format!("/api/pipeline?epoch={epoch_main}"), None);
    assert_eq!((st, &r["released"]), (200, &json!([epoch_main])), "{r}");
    let (_, r) = http(portal, "GET", "/api/pipeline", None);
    assert_eq!((r["pipelines"].as_array().map(|p| p.len()), r["pipeline"]["epoch"].as_u64(), r["ready"].as_bool()), (Some(1), Some(epoch_added), Some(true)), "{r}");
    assert_eq!(generate(), greedy, "the added model on its own");
    // Back to one model for the rest of the test (a start without "add" replaces every model).
    let p2 = start(json!([{ "node": "coord", "layers": [0, 1] }, { "node": "a", "layers": [1, 3] }, { "node": "b", "layers": [3, 4] }]));
    let (_, r) = http(portal, "GET", "/api/pipeline", None);
    assert_eq!(r["pipelines"].as_array().map(|p| p.len()), Some(1), "{r}");
    let _ = p2;

    // Limits: a at the smallest RAM share (5%), asked for a 16M-token context (~8 GB of KV cache
    // per request for its two layers): refused up front with the numbers, not loaded until the
    // machine swaps.
    let policy = |id: &str, p: Value| {
        let (st, r) = http(portal, "POST", &format!("/api/nodes/{id}/policy"), Some(p));
        assert_eq!(st, 200, "{r}");
    };
    let full = json!({ "participation": "full", "max_ram_fraction": 0.7, "max_cpu_fraction": 0.8, "require_plugged_in": false });
    policy("a", json!({ "participation": "full", "max_ram_fraction": 0.05, "max_cpu_fraction": 0.8, "require_plugged_in": false }));
    let (st, r) = http(portal, "POST", "/api/pipeline", Some(json!({ "model": "tiny.gguf", "ctx": 16777216, "stages": [{ "node": "a", "layers": [0, 2] }, { "node": "b", "layers": [2, 4] }] })));
    assert_eq!(st, 400, "{r}");
    let msg = r["text"].as_str().unwrap_or("");
    assert!(msg.contains("on a") && msg.contains("may use"), "explains which device and why: {msg}");
    policy("a", full.clone());
    // The refused request left the running pipeline alone.
    assert_eq!(generate(), greedy, "still serving after a refused pipeline");

    // Pausing: a paused device takes no new requests (within one heartbeat), then resumes.
    policy("a", json!({ "participation": "paused", "max_ram_fraction": 0.7, "max_cpu_fraction": 0.8, "require_plugged_in": false }));
    wait_for("a's pause to reach the coordinator", Duration::from_secs(20), &all, || {
        let (st, r) = http(portal, "POST", "/api/generate", Some(json!({ "tokens": PROMPT, "max_new": 2 })));
        st == 503 && r["text"].as_str().unwrap_or("").contains("paused")
    });
    policy("a", full.clone());
    wait_for("a to resume", Duration::from_secs(20), &all, || http(portal, "POST", "/api/generate", Some(json!({ "tokens": PROMPT, "max_new": 2 }))).0 == 200);

    // Settings: nonsense is refused; a device remembers what it was given (its own folder).
    let (st, r) = http(portal, "POST", "/api/nodes/a/policy", Some(json!({ "participation": "full", "max_ram_fraction": 1.5, "max_cpu_fraction": 0.5, "require_plugged_in": false })));
    assert_eq!(st, 400, "{r}");
    let saved: Value = serde_json::from_str(&swarm_settings(&dir.join("member-a-config")).expect("a saved its settings")).unwrap();
    assert_eq!(saved["participation"], "full", "{saved}");
    // Priority is just another setting now (it applies from the next pipeline, on every OS).
    policy("a", json!({ "participation": "full", "max_ram_fraction": 0.7, "max_cpu_fraction": 0.8, "require_plugged_in": false, "low_priority": false }));
    wait_for("a to save normal priority", Duration::from_secs(20), &all, || {
        swarm_settings(&dir.join("member-a-config")).is_some_and(|s| s.contains("\"low_priority\": false"))
    });
    policy("a", full);

    // 3. Requests that cannot work are refused up front.
    for (bad, why) in [
        (json!({ "model": "../tiny.gguf" }), "path in model name"),
        (json!({ "model": "missing.gguf" }), "missing model"),
        (json!({ "model": "tiny.gguf", "stages": [{ "node": "a", "layers": [0, 3] }] }), "short layout"),
        (json!({ "model": "tiny.gguf", "stages": [{ "node": "ghost", "layers": [0, 4] }] }), "unknown node"),
    ] {
        let (st, r) = http(portal, "POST", "/api/pipeline", Some(bad));
        assert_eq!(st, 400, "{why}: {r}");
    }
    // ...and the running pipeline survives a refused request.
    assert_eq!(generate(), greedy, "pipeline still serves after refused requests");

    // 4. Losing a member fails the pipeline visibly instead of hanging requests.
    drop(b);
    let mut last = Value::Null;
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_secs(30) {
        let (_, r) = http(portal, "GET", "/api/pipeline", None);
        last = r;
        if last["failure"].as_str().is_some_and(|f| f.contains("(b)")) {
            break;
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    assert!(last["failure"].as_str().is_some_and(|f| f.contains("(b)")), "pipeline should blame member b: {last}\n{}", coord.log());
    let (st, r) = http(portal, "POST", "/api/generate", Some(json!({ "tokens": PROMPT, "max_new": 4 })));
    assert_eq!(st, 503, "{r}");

    let (st, r) = http(portal, "DELETE", "/api/pipeline", None);
    assert_eq!(st, 200, "{r}");
    assert!(r["released_epoch"].is_u64(), "{r}");
    let (_, r) = http(portal, "GET", "/api/pipeline", None);
    assert!(r["pipeline"].is_null(), "{r}");
    drop(a);
}

/// One copy of the model, on member b only. The coordinator (head) and member a fetch just
/// their layer slices from b, cache them, and the pipeline answers exactly as before.
#[test]
fn a_model_on_one_device_is_shared_with_the_others() {
    let dir = std::env::temp_dir().join(format!("clamor-node-share-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let Some(greedy) = python_fixture(&dir) else { return };
    let d = |n: &str| {
        let p = dir.join(n);
        std::fs::create_dir_all(&p).unwrap();
        p.display().to_string()
    };
    let (coord_models, a_models, b_models) = (d("coord-models"), d("a-models"), d("b-models"));
    let (coord_cache, a_cache, b_cache) = (d("coord-cache"), d("a-cache"), d("b-cache"));
    std::fs::rename(dir.join("tiny.gguf"), Path::new(&b_models).join("tiny.gguf")).unwrap();

    let (ctrl, portal, data) = (free_port(), free_port(), free_port_run(3));
    let (ctrl_s, portal_s, data_s) = (format!("127.0.0.1:{ctrl}"), format!("127.0.0.1:{portal}"), data.to_string());
    let coord = spawn_env(&dir, "coordinator", &["coordinator", "--passphrase", "tiny-test-words", "--id", "coord", "--bind", &ctrl_s, "--portal", &portal_s, "--models", &coord_models, "--cache-dir", &coord_cache, "--data-port", &data_s, "--quick-bench", "--no-update-check", "--config-dir", &cfg_dir(&dir, "coordinator"), "--participation", "full", "--allow-battery", "--priority", "normal"], PIECES);
    wait_for("the portal", Duration::from_secs(120), &[&coord], || TcpStream::connect(("127.0.0.1", portal)).is_ok());
    let a = spawn_env(&dir, "member-a", &["join", &ctrl_s, "--passphrase", "tiny-test-words", "--id", "a", "--models", &a_models, "--cache-dir", &a_cache, "--no-update-check", "--config-dir", &cfg_dir(&dir, "member-a"), "--participation", "full", "--allow-battery", "--priority", "normal"], PIECES);
    let b = spawn_env(&dir, "member-b", &["join", &ctrl_s, "--passphrase", "tiny-test-words", "--id", "b", "--models", &b_models, "--cache-dir", &b_cache, "--no-update-check", "--config-dir", &cfg_dir(&dir, "member-b"), "--participation", "full", "--allow-battery", "--priority", "normal"], HOLDER);
    let all = [&coord, &a, &b];
    let mut b_share = 0;
    wait_for("members to finish the muster", Duration::from_secs(120), &all, || {
        let (_, r) = http(portal, "GET", "/api/roster", None);
        let nodes = r["nodes"].as_array().cloned().unwrap_or_default();
        if let Some(bn) = nodes.iter().find(|n| n["id"] == "b") {
            b_share = bn["share_port"].as_u64().unwrap_or(0) as u16;
        }
        ["a", "b"].iter().all(|id| nodes.iter().any(|n| n["id"] == *id && n["state"] == "ready"))
    });
    let (_, r) = http(portal, "GET", "/api/roster", None);
    let holds = |id: &str| r["nodes"].as_array().unwrap().iter().find(|n| n["id"] == id).unwrap()["models"].as_array().unwrap().len();
    assert_eq!((holds("coord"), holds("a"), holds("b")), (0, 0, 1), "only b has the model: {r}");

    // b's model server answers only signed requests from the swarm's devices.
    let (st, _) = http(b_share, "GET", "/models", None);
    assert_eq!(st, 401, "model sharing must require a device of the swarm");

    // Nobody has this one.
    let (st, r) = http(portal, "POST", "/api/pipeline", Some(json!({ "model": "nope.gguf" })));
    assert_eq!(st, 400, "{r}");
    assert!(r["text"].as_str().unwrap_or("").contains("no device"), "{r}");

    let start_with = |a_layers: [u32; 2]| {
        let (st, r) = http(portal, "POST", "/api/pipeline", Some(json!({ "model": "tiny.gguf", "ctx": 64, "stages": [{ "node": "a", "layers": a_layers }, { "node": "b", "layers": [a_layers[1], 4] }] })));
        assert_eq!(st, 200, "{r}");
        wait_for("the pipeline", Duration::from_secs(180), &all, || {
            let (_, r) = http(portal, "GET", "/api/pipeline", None);
            assert!(r["failure"].is_null(), "pipeline failed: {r}");
            r["ready"] == true
        });
    };
    let start = || start_with([0, 2]);
    start();
    let (st, r) = http(portal, "POST", "/api/generate", Some(json!({ "tokens": PROMPT, "max_new": N_GEN })));
    assert_eq!(st, 200, "{r}");
    let tokens: Vec<u32> = r["tokens"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect();
    assert_eq!(tokens, greedy, "shared slices must compute exactly what the full file does");
    let (st, r) = http(portal, "POST", "/api/chat", Some(json!({ "messages": [{ "role": "user", "content": "Hi" }], "max_new": 4 })));
    assert_eq!(st, 200, "chat works from the fetched metadata: {r}");

    // The slices landed in the caches: a has layers 0..2, the coordinator its embedding slice
    // and the metadata; b, which holds the file, cached nothing.
    let files = |p: &str| -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(p).unwrap().flatten().filter(|d| d.path().is_dir()).flat_map(|d| std::fs::read_dir(d.path()).unwrap().flatten().map(|f| f.file_name().to_string_lossy().into_owned())).collect();
        v.sort();
        v
    };
    assert_eq!(files(&a_cache), vec!["tiny.layers-0-2.gguf"]);
    assert_eq!(files(&coord_cache), vec!["tiny.layers-0-0-embed.gguf", "tiny.layers-0-0.gguf"]);
    assert!(files(&b_cache).is_empty(), "b used its own file");
    // The cache index records which swarm each slice was fetched for (for `leave --purge`).
    let index: Value = serde_json::from_str(&std::fs::read_to_string(Path::new(&a_cache).join("index.json")).unwrap()).unwrap();
    let swarms = index.as_object().unwrap().values().next().unwrap()["swarms"].clone();
    assert_eq!(swarms.as_array().map(|a| a.len()), Some(1), "{index}");

    // A second pipeline with the same layout loads from the cache: no new download.
    let a_slice = std::fs::read_dir(&a_cache).unwrap().flatten().find(|d| d.path().is_dir()).unwrap().path().join("tiny.layers-0-2.gguf");
    let before = std::fs::metadata(&a_slice).unwrap().modified().unwrap();
    std::thread::sleep(Duration::from_millis(1100));
    start();
    assert_eq!(std::fs::metadata(&a_slice).unwrap().modified().unwrap(), before, "cached slice reused");

    // Another layout whose layers a already holds (0..1 of its 0..2): loaded from that slice, no
    // download; one needing more (0..3) downloads once, and the 0..2 slice it contains goes.
    start_with([0, 1]);
    assert_eq!(files(&a_cache), vec!["tiny.layers-0-2.gguf"], "0..1 came from the 0..2 slice");
    let (st, r) = http(portal, "POST", "/api/generate", Some(json!({ "tokens": PROMPT, "max_new": N_GEN })));
    assert_eq!((st, r["tokens"].as_array().map(|t| t.len())), (200, Some(N_GEN as usize)), "{r}");
    start_with([0, 3]);
    assert_eq!(files(&a_cache), vec!["tiny.layers-0-3.gguf"], "the bigger slice replaced the smaller");
    // Each device reports what its parts take; clearing them keeps the one a running stage uses.
    wait_for("a to report its stored parts", Duration::from_secs(30), &all, || {
        let (_, r) = http(portal, "GET", "/api/roster", None);
        r["nodes"].as_array().unwrap().iter().any(|n| n["id"] == "a" && n["cache_bytes"].as_u64().is_some_and(|b| b > 0))
    });
    let (st, r) = http(portal, "POST", "/api/nodes/a/cache/clear", None);
    assert_eq!((st, r["sent"].as_bool()), (200, Some(true)), "{r}");
    std::thread::sleep(Duration::from_secs(2));
    assert_eq!(files(&a_cache), vec!["tiny.layers-0-3.gguf"], "in use: kept");
    // A model file copied into a device's folder by hand shows up in the swarm, and goes when
    // it is deleted (the coordinator's own folder here).
    std::fs::copy(Path::new(&b_models).join("tiny.gguf"), Path::new(&coord_models).join("copied.gguf")).unwrap();
    let coord_has = |name: &str| {
        let (_, r) = http(portal, "GET", "/api/roster", None);
        r["nodes"].as_array().unwrap().iter().any(|n| n["id"] == "coord" && n["models"].as_array().is_some_and(|m| m.iter().any(|f| f["name"] == name)))
    };
    wait_for("the copied file to show up", Duration::from_secs(30), &all, || coord_has("copied.gguf"));
    std::fs::remove_file(Path::new(&coord_models).join("copied.gguf")).unwrap();
    wait_for("the deleted file to go", Duration::from_secs(30), &all, || !coord_has("copied.gguf"));
    start();

    // Deleting the model: not while it runs; then everywhere: b's file, and the slices a and
    // the coordinator cached of it.
    let (_, r) = http(portal, "GET", "/api/roster", None);
    let id = r["nodes"].as_array().unwrap().iter().find(|n| n["id"] == "b").unwrap()["models"][0]["id"].as_str().unwrap().to_string();
    assert_eq!(http(portal, "POST", "/api/models/delete", Some(json!({ "id": id }))).0, 409, "running");
    assert_eq!(http(portal, "DELETE", "/api/pipeline", None).0, 200);
    let (st, r) = http(portal, "POST", "/api/models/delete", Some(json!({ "id": id })));
    assert_eq!(st, 200, "{r}");
    assert!(r["deleted_on"].as_array().unwrap().iter().any(|d| d == "b"), "{r}");
    wait_for("the model to be deleted everywhere", Duration::from_secs(20), &all, || !Path::new(&b_models).join("tiny.gguf").exists() && files(&a_cache).is_empty() && files(&coord_cache).is_empty());
    wait_for("b to report it", Duration::from_secs(20), &all, || {
        let (_, r) = http(portal, "GET", "/api/roster", None);
        r["nodes"].as_array().unwrap().iter().all(|n| n["models"].as_array().is_none_or(|m| m.is_empty()))
    });
    assert_eq!(http(portal, "POST", "/api/models/delete", Some(json!({ "id": id }))).0, 404, "gone");
    drop((a, b));
}

/// Regression: priority used to be lowered for the whole process, so on a loaded machine the
/// threads sending heartbeats starved and the coordinator timed the device out (seen on CI).
/// Now only the compute threads run at low priority.
#[cfg(target_os = "linux")]
#[test]
fn only_compute_threads_run_at_low_priority() {
    let dir = std::env::temp_dir().join(format!("clamor-node-prio-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    if python_fixture(&dir).is_none() {
        return;
    }
    let models = dir.display().to_string();
    let (ctrl, portal, data) = (free_port(), free_port(), free_port_run(1));
    let (ctrl_s, portal_s, data_s) = (format!("127.0.0.1:{ctrl}"), format!("127.0.0.1:{portal}"), data.to_string());
    // Default priority (low), unlike the other tests.
    let coord = spawn(&dir, "coordinator", &["coordinator", "--id", "c", "--bind", &ctrl_s, "--portal", &portal_s, "--models", &models, "--data-port", &data_s, "--quick-bench", "--no-update-check", "--config-dir", &cfg_dir(&dir, "coordinator"), "--participation", "full", "--allow-battery"]);
    wait_for("the portal", Duration::from_secs(120), &[&coord], || TcpStream::connect(("127.0.0.1", portal)).is_ok());
    let (st, r) = http(portal, "POST", "/api/pipeline", Some(json!({ "model": "tiny.gguf", "ctx": 64, "stages": [{ "node": "c", "layers": [0, 4] }] })));
    assert_eq!(st, 200, "{r}");
    wait_for("the pipeline", Duration::from_secs(180), &[&coord], || http(portal, "GET", "/api/pipeline", None).1["ready"] == true);
    let (st, r) = http(portal, "POST", "/api/generate", Some(json!({ "tokens": PROMPT, "max_new": 4 })));
    assert_eq!(st, 200, "{r}");

    // (thread name, nice) for every thread of the coordinator.
    // Threads come and go (tokio's blocking pool): skip one that exits while we look.
    let threads: Vec<(String, i64)> = std::fs::read_dir(format!("/proc/{}/task", coord.0.id()))
        .unwrap()
        .flatten()
        .filter_map(|t| {
            let name = std::fs::read_to_string(t.path().join("comm")).ok()?.trim().to_string();
            let stat = std::fs::read_to_string(t.path().join("stat")).ok()?;
            // Fields after the ")" that closes the name; nice is field 19 overall.
            let after = &stat[stat.rfind(')').unwrap() + 2..];
            let nice = after.split(' ').nth(16)?.parse().ok()?;
            Some((name, nice))
        })
        .collect();
    let compute: Vec<i64> = threads.iter().filter(|(n, _)| n == "clamor-compute").map(|t| t.1).collect();
    let runtime: Vec<i64> = threads.iter().filter(|(n, _)| n.starts_with("tokio")).map(|t| t.1).collect();
    assert!(!compute.is_empty() && compute.iter().all(|&n| n == 10), "compute threads at low priority: {threads:?}");
    assert!(!runtime.is_empty() && runtime.iter().all(|&n| n == 0), "heartbeats and networking at normal priority: {threads:?}");
}

/// Waits for a process to exit; returns whether it succeeded.
fn exits(p: &mut Proc, timeout: Duration) -> bool {
    let t0 = Instant::now();
    while t0.elapsed() < timeout {
        if let Some(st) = p.0.try_wait().unwrap() {
            return st.success();
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    panic!("{} did not exit\n{}", p.1, p.log());
}

/// Joining by passphrase: a wrong one is refused, the right one approves the device, and from
/// then on `clamor-node join` alone rejoins (the device is known by its key), also after the
/// coordinator restarts. A different coordinator at the same address is not trusted without
/// the passphrase.
#[test]
fn devices_join_by_passphrase_and_rejoin_by_key() {
    let dir = std::env::temp_dir().join(format!("clamor-node-join-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("models")).unwrap();
    let models = dir.join("models").display().to_string();
    let (ctrl, portal, data) = (free_port(), free_port(), free_port_run(1));
    let (ctrl_s, portal_s, data_s) = (format!("127.0.0.1:{ctrl}"), format!("127.0.0.1:{portal}"), data.to_string());
    let (coord_cfg, member_cfg) = (cfg_dir(&dir, "coordinator"), cfg_dir(&dir, "member"));
    let coordinator = |name: &'static str, cfg: &str| {
        let c = spawn(&dir, name, &["coordinator", "--swarm", "home", "--id", "coord", "--bind", &ctrl_s, "--portal", &portal_s, "--models", &models, "--data-port", &data_s, "--quick-bench", "--no-update-check", "--config-dir", cfg, "--participation", "full", "--allow-battery"]);
        wait_for("the portal", Duration::from_secs(120), &[&c], || TcpStream::connect(("127.0.0.1", portal)).is_ok());
        c
    };
    let member = |name: &'static str, extra: &[&str]| {
        let mut args = vec!["join"];
        args.extend_from_slice(extra);
        args.extend_from_slice(&["--id", "m", "--models", &models, "--no-update-check", "--config-dir", &member_cfg, "--participation", "full", "--allow-battery"]);
        spawn(&dir, name, &args)
    };
    // The new process must say it joined: right after the previous member process is killed, the
    // roster can still show it as ready for a moment.
    let joined = |procs: &[&Proc]| {
        wait_for("the member to join", Duration::from_secs(60), procs, || {
            let (_, r) = http(portal, "GET", "/api/roster", None);
            procs.last().unwrap().log().contains("joined swarm") && r["nodes"].as_array().is_some_and(|ns| ns.iter().any(|n| n["id"] == "m" && n["state"] == "ready"))
        })
    };

    // A new swarm gets five random words.
    let coord = coordinator("coordinator", &coord_cfg);
    wait_for("the passphrase", Duration::from_secs(10), &[&coord], || coord.log().contains("passphrase: "));
    let log = coord.log();
    let pass = log.split("passphrase: ").nth(1).unwrap().lines().next().unwrap().trim().to_string();
    assert_eq!(pass.split('-').count(), 5, "{pass}");
    assert!(!std::fs::read_dir(format!("{coord_cfg}/swarms")).unwrap().next().is_none());

    // The control connection is TLS only: a plaintext hello gets no plaintext answer.
    {
        let mut raw = TcpStream::connect(("127.0.0.1", ctrl)).unwrap();
        raw.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let hello = br#"{"type":"hello","proto":5}"#;
        raw.write_all(&(hello.len() as u32).to_be_bytes()).unwrap();
        raw.write_all(hello).unwrap();
        let mut got = Vec::new();
        let _ = raw.read_to_end(&mut got);
        assert!(!String::from_utf8_lossy(&got).contains("reject"), "plaintext answer: {got:?}");
    }

    // First join: no passphrase, or a wrong one, is refused.
    let mut m = member("member-nopass", &[&ctrl_s]);
    assert!(!exits(&mut m, Duration::from_secs(30)));
    assert!(m.log().contains("passphrase"), "{}", m.log());
    let mut m = member("member-wrong", &[&ctrl_s, "--passphrase", "not-the-right-words"]);
    assert!(!exits(&mut m, Duration::from_secs(30)));
    assert!(m.log().contains("wrong passphrase"), "{}", m.log());
    assert!(coord.log().contains("wrong passphrase"));

    // The right one (case and separators do not matter).
    let spaced = pass.replace('-', " ").to_uppercase();
    let m = member("member-first", &[&ctrl_s, "--passphrase", &spaced]);
    joined(&[&coord, &m]);
    assert!(coord.log().contains("approved"), "{}", coord.log());
    drop(m);

    // Rejoin with nothing but `join`: the address is remembered, the key is approved.
    let mut m = member("member-rejoin", &[]);
    joined(&[&coord, &m]);
    assert!(m.log().contains("rejoining swarm 'home'"), "{}", m.log());

    // Removed in the dashboard: it leaves, and its key is no longer enough to come back.
    let (st, r) = http(portal, "POST", "/api/nodes/m/remove", None);
    assert_eq!((st, r["revoked"].as_bool()), (200, Some(true)), "{r}");
    assert!(exits(&mut m, Duration::from_secs(30)), "a removed device leaves gracefully\n{}", m.log());
    let mut m = member("member-removed", &[]);
    assert!(!exits(&mut m, Duration::from_secs(30)));
    assert!(m.log().contains("not approved"), "{}", m.log());
    let m = member("member-readded", &["--passphrase", &pass]);
    joined(&[&coord, &m]);
    // Settings given in the dashboard are remembered by the device, for this swarm.
    let (st, r) = http(portal, "POST", "/api/nodes/m/policy", Some(json!({ "participation": "full", "max_ram_fraction": 0.3, "max_cpu_fraction": 0.5, "require_plugged_in": false })));
    assert_eq!(st, 200, "{r}");
    let member_dir = dir.join("member-config");
    wait_for("m to save its settings", Duration::from_secs(20), &[&coord, &m], || swarm_settings(&member_dir).is_some_and(|s| s.contains("0.3")));
    drop(m);

    // The coordinator restarts: same swarm, same passphrase, same approvals.
    drop(coord);
    let coord = coordinator("coordinator-again", &coord_cfg);
    assert!(coord.log().contains(&pass) && coord.log().contains("1 device(s) approved"), "{}", coord.log());
    let m = member("member-after-restart", &[]);
    joined(&[&coord, &m]);
    // The restarted coordinator knew nothing of m's settings: the device brought them.
    wait_for("m's settings to reach the coordinator", Duration::from_secs(20), &[&coord, &m], || {
        let (_, r) = http(portal, "GET", "/api/roster", None);
        r["nodes"].as_array().is_some_and(|ns| ns.iter().any(|n| n["id"] == "m" && n["report"]["policy"]["max_ram_fraction"].as_f64().is_some_and(|f| (f - 0.3).abs() < 1e-6)))
    });
    // The same device back under another name (a phone that used to report "localhost"): its
    // old, offline entry goes, its name carries over, and it stays approved.
    assert_eq!(http(portal, "POST", "/api/nodes/m/name", Some(json!({ "name": "Bea's phone" }))).0, 200);
    drop(m);
    let state_of = |id: &str| http(portal, "GET", "/api/roster", None).1["nodes"].as_array().unwrap().iter().find(|n| n["id"] == id).map(|n| (n["state"].as_str().unwrap_or("").to_string(), n["label"].clone()));
    wait_for("m to be away", Duration::from_secs(30), &[&coord], || state_of("m").is_some_and(|(s, _)| s == "away"));
    let m2 = spawn(&dir, "member-renamed", &["join", "--id", "m2", "--models", &models, "--no-update-check", "--config-dir", &member_cfg, "--participation", "full", "--allow-battery"]);
    wait_for("m2 to join", Duration::from_secs(60), &[&coord, &m2], || state_of("m2").is_some_and(|(s, _)| s == "ready"));
    assert!(state_of("m").is_none(), "the old entry is gone");
    assert_eq!(state_of("m2").unwrap().1, "Bea's phone", "its name carried over");
    drop(m2);
    drop(coord);

    // Someone else's coordinator at the same address, even with the same swarm name: the device
    // does not know it, so it will not join without that swarm's passphrase.
    let other = coordinator("coordinator-other", &cfg_dir(&dir, "other"));
    let mut m = member("member-other", &[]);
    assert!(!exits(&mut m, Duration::from_secs(30)));
    assert!(m.log().contains("passphrase"), "{}", m.log());
    drop(other);

    // `swarms` lists what the member remembers.
    let out = Command::new(env!("CARGO_BIN_EXE_clamor-node")).args(["swarms", "--config-dir", &member_cfg]).output().unwrap();
    let out = String::from_utf8_lossy(&out.stdout);
    assert!(out.contains("joined 'home'") && out.contains(&ctrl_s), "{out}");

    // `leave` forgets it: joining again needs the passphrase.
    let st = Command::new(env!("CARGO_BIN_EXE_clamor-node")).args(["leave", "home", "--purge", "--config-dir", &member_cfg, "--cache-dir", &dir.join("cache").display().to_string()]).status().unwrap();
    assert!(st.success());
    let out = Command::new(env!("CARGO_BIN_EXE_clamor-node")).args(["swarms", "--config-dir", &member_cfg]).output().unwrap();
    assert!(!String::from_utf8_lossy(&out.stdout).contains("joined 'home'"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// `clamor-node join` without an address finds the coordinator on the local network (mDNS),
/// for a first join (by `--swarm` name) and a rejoin (by the remembered swarm id). Required on
/// Linux; elsewhere it is skipped if the test machine's network blocks multicast.
#[test]
fn devices_find_the_swarm_on_the_local_network() {
    let dir = std::env::temp_dir().join(format!("clamor-node-mdns-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("models")).unwrap();
    let models = dir.join("models").display().to_string();
    let (ctrl, portal, data) = (free_port(), free_port(), free_port_run(1));
    let (ctrl_s, portal_s, data_s) = (format!("0.0.0.0:{ctrl}"), format!("127.0.0.1:{portal}"), data.to_string());
    let swarm = format!("e2e-{}", std::process::id());
    let coord = spawn(&dir, "coordinator", &["coordinator", "--swarm", &swarm, "--passphrase", "find-me-on-the-lan", "--id", "coord", "--bind", &ctrl_s, "--portal", &portal_s, "--models", &models, "--data-port", &data_s, "--quick-bench", "--no-update-check", "--config-dir", &cfg_dir(&dir, "coordinator"), "--participation", "full", "--allow-battery"]);
    wait_for("the portal", Duration::from_secs(120), &[&coord], || TcpStream::connect(("127.0.0.1", portal)).is_ok());
    wait_for("the coordinator to advertise the swarm", Duration::from_secs(10), &[&coord], || coord.log().contains("advertising"));
    let member_cfg = cfg_dir(&dir, "member");
    let member = |name: &'static str, extra: &[&str]| {
        let mut args = vec!["join"];
        args.extend_from_slice(extra);
        args.extend_from_slice(&["--id", "m", "--models", &models, "--no-update-check", "--config-dir", &member_cfg, "--participation", "full", "--allow-battery"]);
        spawn(&dir, name, &args)
    };
    // The new process must say it joined: right after the previous member process is killed, the
    // roster can still show it as ready for a moment.
    let joined = |procs: &[&Proc]| {
        wait_for("the member to join", Duration::from_secs(60), procs, || {
            let (_, r) = http(portal, "GET", "/api/roster", None);
            procs.last().unwrap().log().contains("joined swarm") && r["nodes"].as_array().is_some_and(|ns| ns.iter().any(|n| n["id"] == "m" && n["state"] == "ready"))
        })
    };
    let mut m = member("member-first", &["--swarm", &swarm, "--passphrase", "find-me-on-the-lan"]);
    std::thread::sleep(Duration::from_secs(6));
    if !m.log().contains("found swarm") {
        if cfg!(target_os = "linux") {
            panic!("discovery failed on Linux:\n{}", m.log());
        }
        eprintln!("skipping: multicast discovery does not work on this machine\n{}", m.log());
        let _ = m.0.kill();
        return;
    }
    joined(&[&coord, &m]);
    drop(m);
    let m = member("member-rejoin", &[]);
    joined(&[&coord, &m]);
    assert!(m.log().contains(&format!("found swarm '{swarm}'")), "{}", m.log());
    let _ = std::fs::remove_dir_all(&dir);
}

/// "Add device": a one-time code lets one device in, once; wrong codes are refused and, after a
/// few, cancel it; the device then rejoins by its key. Codes come only from the coordinator
/// itself (the test's requests come from localhost).
#[test]
fn devices_join_with_a_one_time_code() {
    let dir = std::env::temp_dir().join(format!("clamor-node-code-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("models")).unwrap();
    let models = dir.join("models").display().to_string();
    let (ctrl, portal, data) = (free_port(), free_port(), free_port_run(1));
    let (ctrl_s, portal_s, data_s) = (format!("127.0.0.1:{ctrl}"), format!("127.0.0.1:{portal}"), data.to_string());
    let coord = spawn(&dir, "coordinator", &["coordinator", "--swarm", "codes", "--id", "coord", "--bind", &ctrl_s, "--portal", &portal_s, "--models", &models, "--data-port", &data_s, "--quick-bench", "--no-update-check", "--config-dir", &cfg_dir(&dir, "coordinator"), "--participation", "full", "--allow-battery"]);
    wait_for("the portal", Duration::from_secs(120), &[&coord], || TcpStream::connect(("127.0.0.1", portal)).is_ok());
    let member = |name: &'static str, id: &str, extra: &[&str]| {
        let mut args = vec!["join", &ctrl_s, "--id", id, "--models", &models, "--no-update-check", "--participation", "full", "--allow-battery"];
        args.extend_from_slice(extra);
        let cfg = cfg_dir(&dir, id);
        args.extend_from_slice(&["--config-dir", &cfg]);
        spawn(&dir, name, &args)
    };
    let joined = |id: &str, procs: &[&Proc]| {
        wait_for("the member to join", Duration::from_secs(60), procs, || {
            if !procs.last().unwrap().log().contains("joined swarm") {
                return false; // the roster may still show a just-killed process as ready
            }
            let (_, r) = http(portal, "GET", "/api/roster", None);
            r["nodes"].as_array().is_some_and(|ns| ns.iter().any(|n| n["id"] == id && n["state"] == "ready"))
        })
    };

    let (st, inv) = http(portal, "POST", "/api/invite", None);
    assert_eq!(st, 200, "{inv}");
    let code = inv["code"].as_str().unwrap().to_string();
    assert!(inv["command"].as_str().unwrap().ends_with(&format!("--code {code}")), "{inv}");
    let mut m = member("wrong-code", "x", &["--code", "000-000"]);
    assert!(!exits(&mut m, Duration::from_secs(30)));
    if code != "000-000" {
        assert!(m.log().contains("wrong code"), "{}", m.log());
    }
    let first = member("right-code", "first", &["--code", &code.replace('-', " ")]);
    joined("first", &[&coord, &first]);
    // Used up.
    let mut m = member("used-code", "second", &["--code", &code]);
    assert!(!exits(&mut m, Duration::from_secs(30)));
    assert!(m.log().contains("already used"), "{}", m.log());
    // Rejoins by key, without a code.
    drop(first);
    let again = member("rejoin", "first", &[]);
    joined("first", &[&coord, &again]);

    // Three wrong tries cancel a code.
    let (_, inv) = http(portal, "POST", "/api/invite", None);
    let code = inv["code"].as_str().unwrap().to_string();
    let wrong = if code == "111-111" { "222-222" } else { "111-111" };
    for _ in 0..3 {
        let mut m = member("wrong-again", "y", &["--code", wrong]);
        assert!(!exits(&mut m, Duration::from_secs(30)));
    }
    let mut m = member("too-late", "third", &["--code", &code]);
    assert!(!exits(&mut m, Duration::from_secs(30)));
    assert!(m.log().contains("already used"), "{}", m.log());
    drop(again);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Regression (seen on the macOS CI runner): the member ran its benchmark inside its message
/// loop, so it sent no heartbeats meanwhile and the coordinator timed it out after 30 s. The
/// standard benchmark takes about a minute on real devices.
#[test]
fn a_long_benchmark_does_not_stop_heartbeats() {
    let dir = std::env::temp_dir().join(format!("clamor-node-bench-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("models")).unwrap();
    let models = dir.join("models").display().to_string();
    let (ctrl, portal, data) = (free_port(), free_port(), free_port_run(1));
    let (ctrl_s, portal_s, data_s) = (format!("127.0.0.1:{ctrl}"), format!("127.0.0.1:{portal}"), data.to_string());
    let coord = spawn(&dir, "coordinator", &["coordinator", "--passphrase", "slow-bench", "--id", "coord", "--bind", &ctrl_s, "--portal", &portal_s, "--models", &models, "--data-port", &data_s, "--quick-bench", "--no-update-check", "--config-dir", &cfg_dir(&dir, "coordinator"), "--participation", "full", "--allow-battery"]);
    wait_for("the portal", Duration::from_secs(120), &[&coord], || TcpStream::connect(("127.0.0.1", portal)).is_ok());
    let log = dir.join("member.log");
    let f = std::fs::File::create(&log).unwrap();
    let child = Command::new(env!("CARGO_BIN_EXE_clamor-node"))
        .args(["join", &ctrl_s, "--passphrase", "slow-bench", "--id", "m", "--models", &models, "--no-update-check", "--config-dir", &cfg_dir(&dir, "member"), "--participation", "full", "--allow-battery"])
        .env("CLAMOR_TEST_BENCH_DELAY_SECS", "40")
        .stdout(Stdio::from(f.try_clone().unwrap()))
        .stderr(Stdio::from(f))
        .spawn()
        .unwrap();
    let m = Proc(child, "member", log);
    wait_for("the member to finish a 40 s benchmark", Duration::from_secs(150), &[&coord, &m], || {
        let (_, r) = http(portal, "GET", "/api/roster", None);
        r["nodes"].as_array().is_some_and(|ns| ns.iter().any(|n| n["id"] == "m" && n["state"] == "ready"))
    });
    assert!(!coord.log().contains("heartbeat timeout"), "{}", coord.log());
    let _ = std::fs::remove_dir_all(&dir);
}

/// A device that falls silent long enough to be marked away (a phone whose Wi-Fi sleeps with the
/// screen off), then speaks again, is back as ready by itself. It stayed "away" for good before,
/// while still connected and sending heartbeats (seen on a Galaxy S24).
#[test]
fn a_device_that_went_quiet_comes_back() {
    let dir = std::env::temp_dir().join(format!("clamor-node-quiet-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("models")).unwrap();
    let models = dir.join("models").display().to_string();
    let (ctrl, portal, data) = (free_port(), free_port(), free_port_run(1));
    let (ctrl_s, portal_s, data_s) = (format!("127.0.0.1:{ctrl}"), format!("127.0.0.1:{portal}"), data.to_string());
    let coord = spawn(&dir, "coordinator", &["coordinator", "--passphrase", "quiet-test", "--id", "coord", "--bind", &ctrl_s, "--portal", &portal_s, "--models", &models, "--data-port", &data_s, "--quick-bench", "--no-update-check", "--config-dir", &cfg_dir(&dir, "coordinator"), "--participation", "full", "--allow-battery"]);
    wait_for("the portal", Duration::from_secs(120), &[&coord], || TcpStream::connect(("127.0.0.1", portal)).is_ok());
    let log = dir.join("member.log");
    let f = std::fs::File::create(&log).unwrap();
    let child = Command::new(env!("CARGO_BIN_EXE_clamor-node"))
        .args(["join", &ctrl_s, "--passphrase", "quiet-test", "--id", "m", "--models", &models, "--no-update-check", "--config-dir", &cfg_dir(&dir, "member"), "--participation", "full", "--allow-battery"])
        .env("CLAMOR_TEST_HEARTBEAT_GAP_SECS", "40")
        .stdout(Stdio::from(f.try_clone().unwrap()))
        .stderr(Stdio::from(f))
        .spawn()
        .unwrap();
    let m = Proc(child, "member", log);
    let state = || http(portal, "GET", "/api/roster", None).1["nodes"].as_array().and_then(|ns| ns.iter().find(|n| n["id"] == "m").map(|n| n["state"].as_str().unwrap_or("").to_string()));
    wait_for("the member to go quiet and be marked away", Duration::from_secs(90), &[&coord, &m], || state().as_deref() == Some("away"));
    wait_for("the member to be back", Duration::from_secs(90), &[&coord, &m], || state().as_deref() == Some("ready"));
    assert!(coord.log().contains("asking it to rejoin"), "{}", coord.log());
    let _ = std::fs::remove_dir_all(&dir);
}

/// People, roles and signing in. A member's app reaches the dashboard through its device's
/// local proxy (signed as the device, over TLS): it is that person, with that person's rights.
/// A browser signs in with a code approved by a signed-in person, or a PIN. The owner appoints
/// admins and removes people. Without any of this, the dashboard says "sign in".
#[test]
fn people_roles_and_signing_in() {
    let dir = std::env::temp_dir().join(format!("clamor-node-people-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("models")).unwrap();
    let models = dir.join("models").display().to_string();
    let (ctrl, portal, tls_port, data, dash) = (free_port(), free_port(), free_port(), free_port_run(1), free_port());
    let (ctrl_s, portal_s, tls_s, data_s, dash_s) = (format!("127.0.0.1:{ctrl}"), format!("127.0.0.1:{portal}"), format!("127.0.0.1:{tls_port}"), data.to_string(), format!("127.0.0.1:{dash}"));
    let coord = spawn(&dir, "coordinator", &["coordinator", "--swarm", "home", "--passphrase", "people-test", "--id", "coord", "--bind", &ctrl_s, "--portal", &portal_s, "--portal-tls", &tls_s, "--models", &models, "--data-port", &data_s, "--quick-bench", "--no-update-check", "--config-dir", &cfg_dir(&dir, "coordinator"), "--participation", "full", "--allow-battery"]);
    wait_for("the portal", Duration::from_secs(120), &[&coord], || TcpStream::connect(("127.0.0.1", portal)).is_ok());
    let mut m = spawn(&dir, "member", &["join", &ctrl_s, "--passphrase", "people-test", "--name", "Bea", "--dashboard", &dash_s, "--id", "m", "--models", &models, "--no-update-check", "--config-dir", &cfg_dir(&dir, "member"), "--participation", "full", "--allow-battery"]);
    wait_for("the member to join", Duration::from_secs(60), &[&coord, &m], || {
        let (_, r) = http(portal, "GET", "/api/roster", None);
        r["nodes"].as_array().is_some_and(|ns| ns.iter().any(|n| n["id"] == "m" && n["state"] == "ready"))
    });

    // The member's own dashboard: it is Bea, a member.
    let (st, me) = http(dash, "GET", "/api/me", None);
    assert_eq!((st, me["name"].as_str(), me["role"].as_str(), me["how"].as_str()), (200, Some("Bea"), Some("member"), Some("device")), "{me}");
    let bea = me["id"].as_str().unwrap().to_string();
    let (st, _) = http(dash, "GET", "/api/roster", None);
    assert_eq!(st, 200, "members see the swarm");
    let (st, r) = http(dash, "POST", "/api/muster", None);
    assert_eq!(st, 403, "members cannot run the muster: {r}");
    let own = json!({ "participation": "full", "max_ram_fraction": 0.4, "max_cpu_fraction": 0.5, "require_plugged_in": false });
    assert_eq!(http(dash, "POST", "/api/nodes/m/policy", Some(own.clone())).0, 200, "their own device's settings");
    assert_eq!(http(dash, "POST", "/api/nodes/coord/policy", Some(own)).0, 403, "not someone else's");
    // /api/me says which device is asking (the app's own device), for "This device".
    assert_eq!(me["device"], "m", "{me}");
    // Renaming: Bea names her own device, not someone else's; the id stays, the roster shows the name.
    let (st, r) = http(dash, "POST", "/api/nodes/m/name", Some(json!({ "name": "  Bea's laptop " })));
    assert_eq!((st, r["name"].as_str()), (200, Some("Bea's laptop")), "{r}");
    assert_eq!(http(dash, "POST", "/api/nodes/coord/name", Some(json!({ "name": "mine now" }))).0, 403, "not someone else's");
    assert_eq!(http(dash, "POST", "/api/nodes/m/name", Some(json!({ "name": "x".repeat(41) }))).0, 400, "too long");
    let label = |dash| http(dash, "GET", "/api/roster", None).1["nodes"].as_array().unwrap().iter().find(|n| n["id"] == "m").unwrap()["label"].clone();
    assert_eq!(label(dash), "Bea's laptop");
    assert_eq!(http(dash, "POST", "/api/nodes/m/name", Some(json!({ "name": "" }))).0, 200, "empty: back to the id");
    assert!(label(dash).is_null());
    assert_eq!(http(dash, "POST", "/api/invite", Some(json!({ "kind": "person" }))).0, 403, "members cannot invite people");
    let (st, inv) = http(dash, "POST", "/api/invite", Some(json!({ "kind": "device" })));
    assert_eq!(st, 200, "but can add their own devices: {inv}");

    // Bea's own conversation is hers alone; without a model, the reply says why.
    let (_, c) = http(dash, "POST", "/api/chats", None);
    let chat = c["id"].as_str().unwrap().to_string();
    let (st, _, done) = chat_send(dash, &chat, "Hello?");
    assert_eq!(st, 200, "{done}");
    assert!(done["error"].as_str().is_some_and(|e| e.contains("pipeline")), "{done}");
    assert_eq!(http(dash, "POST", &format!("/api/chats/{chat}/stop"), None).0, 404, "nothing is being written");

    // Preferences: replies "as they're written" by default; Bea chooses "all at once".
    assert_eq!(http(dash, "GET", "/api/me", None).1["reply_style"], "stream");
    assert_eq!(http(dash, "POST", "/api/me/prefs", Some(json!({ "reply_style": "sideways" }))).0, 400);
    assert_eq!(http(dash, "POST", "/api/me/prefs", Some(json!({ "reply_style": "whole" }))).0, 200);
    assert_eq!(http(dash, "GET", "/api/me", None).1["reply_style"], "whole");
    assert_eq!(http(portal, "GET", "/api/me", None).1["reply_style"], "stream", "a preference is per person");

    // Tool servers (MCP): only the owner may add a program (it runs on the coordinator), a member
    // nothing; members see the tools but not how the server is reached, and choose their own.
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/fake_mcp.py");
    let server = json!({ "name": "Fake tools", "program": "python3", "args": [script], "env": [["TOKEN", "secret"]] });
    assert_eq!(http(dash, "POST", "/api/mcp", Some(server.clone())).0, 403, "members cannot add tool servers");
    assert_eq!(http(portal, "POST", "/api/mcp", Some(json!({ "name": "x", "url": "ftp://x" }))).0, 400);
    let (st, r) = http(portal, "POST", "/api/mcp", Some(server.clone()));
    assert_eq!((st, r["id"].as_str()), (200, Some("fake-tools")), "{r}");
    if Command::new("python3").arg("--version").output().is_ok() {
        assert_eq!(r["tools"], json!(["add", "write.note"]), "{r}");
    }
    assert_eq!(http(portal, "POST", "/api/mcp", Some(server)).0, 409, "names are unique");
    let (_, l) = http(dash, "GET", "/api/mcp", None);
    let s0 = &l["servers"][0];
    assert_eq!((s0["id"].as_str(), s0["kind"].as_str()), (Some("fake-tools"), Some("command")), "{l}");
    assert!(s0.get("program").is_none() && s0.get("env").is_none(), "members do not see how it is reached: {l}");
    let (_, l) = http(portal, "GET", "/api/mcp", None);
    assert_eq!((l["servers"][0]["program"].as_str(), &l["servers"][0]["env"]), (Some("python3"), &json!(["TOKEN"])), "admins see names, never values: {l}");
    assert_eq!(http(dash, "GET", "/api/me", None).1["mcp"], json!([]), "none chosen by default");
    assert_eq!(http(dash, "POST", "/api/me/prefs", Some(json!({ "mcp": ["nope"] }))).0, 400);
    assert_eq!(http(dash, "POST", "/api/me/prefs", Some(json!({ "mcp": ["fake-tools"] }))).0, 200);
    assert_eq!(http(dash, "GET", "/api/me", None).1["mcp"], json!(["fake-tools"]));
    assert_eq!(http(dash, "POST", &format!("/api/chats/{chat}/approve"), Some(json!({ "call": "x", "allow": true }))).0, 404, "nothing waits");
    assert_eq!(http(dash, "DELETE", "/api/mcp/fake-tools", None).0, 403);
    assert_eq!(http(portal, "DELETE", "/api/mcp/fake-tools", None).0, 200);
    assert_eq!(http(dash, "GET", "/api/me", None).1["mcp"], json!([]), "a removed server leaves people's choices");

    let (_, list) = http(dash, "GET", "/api/chats", None);
    assert_eq!(list["conversations"][0]["title"], "Hello?", "{list}");
    assert_eq!(http(portal, "GET", &format!("/api/chats/{chat}"), None).0, 404, "not even the owner opens someone's personal chat");
    assert_eq!(http(portal, "DELETE", &format!("/api/chats/{chat}"), None).0, 404);
    assert_eq!(http(dash, "GET", "/api/chats/group", None).0, 200, "the group is everyone's");
    // Renaming (from the chat list's menu): only your own chats; the group keeps its name.
    let (st, r) = http(dash, "POST", &format!("/api/chats/{chat}/title"), Some(json!({ "title": "  Greetings  " })));
    assert_eq!((st, r["title"].clone()), (200, json!("Greetings")), "{r}");
    assert_eq!(http(dash, "GET", "/api/chats", None).1["conversations"][0]["title"], "Greetings");
    assert_eq!(http(portal, "POST", &format!("/api/chats/{chat}/title"), Some(json!({ "title": "Mine now" }))).0, 404, "not someone else's chat");
    assert_eq!(http(dash, "POST", &format!("/api/chats/{chat}/title"), Some(json!({ "title": " " }))).0, 400, "no empty names");
    assert_eq!(http(dash, "POST", "/api/chats/group/title", Some(json!({ "title": "Ours" }))).0, 400);
    // Deleting: Bea deletes her own chat; the group chat cannot be deleted.
    let (_, c2) = http(dash, "POST", "/api/chats", None);
    let chat2 = c2["id"].as_str().unwrap().to_string();
    assert_eq!(http(dash, "DELETE", &format!("/api/chats/{chat2}"), None).0, 200);
    assert_eq!(http(dash, "GET", &format!("/api/chats/{chat2}"), None).0, 404, "gone");
    assert_eq!(http(dash, "DELETE", "/api/chats/group", None).0, 400);
    // Documents: a Word file's text, read by the member's own device (its dashboard proxy) and by
    // the coordinator; files Clamor cannot read are refused with a reason.
    let docx = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/trip.docx")).unwrap();
    for (port, who) in [(dash, "member device"), (portal, "coordinator")] {
        let (st, body) = http_bytes(port, "/api/extract?name=trip.docx", &docx);
        assert_eq!(st, 200, "{who}: {body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert!(v["text"].as_str().unwrap().contains("Friday | Café Mõtte, Tallinn"), "{who}: {v}");
    }
    let (st, why) = http_bytes(dash, "/api/extract?name=photo.jpg", b"\xff\xd8");
    assert_eq!(st, 400, "{why}");
    // A new topic (anyone), clearing the group chat (admins only).
    assert_eq!(http(dash, "POST", "/api/chats/group/topic", None).0, 200);
    let group = http(dash, "GET", "/api/chats/group", None).1;
    assert_eq!(group["messages"].as_array().unwrap().last().unwrap()["role"], "topic", "{group}");
    assert_eq!(http(dash, "POST", "/api/chats/group/clear", None).0, 403, "a member cannot clear the group chat");
    assert_eq!(http(portal, "POST", "/api/chats/group/clear", None).0, 200, "the owner can");
    assert!(http(dash, "GET", "/api/chats/group", None).1["messages"].as_array().unwrap().is_empty());

    // The owner (the coordinator machine) sees both, and makes Bea an admin.
    let (_, ppl) = http(portal, "GET", "/api/people", None);
    let roles: Vec<(String, String)> = ppl["people"].as_array().unwrap().iter().map(|p| (p["name"].as_str().unwrap().to_string(), p["role"].as_str().unwrap().to_string())).collect();
    assert!(roles.contains(&("Bea".into(), "member".into())) && roles.iter().any(|r| r.1 == "owner"), "{ppl}");
    assert_eq!(http(dash, "POST", &format!("/api/people/{bea}/role"), Some(json!({ "role": "admin" }))).0, 403, "only the owner appoints admins");
    assert_eq!(http(portal, "POST", &format!("/api/people/{bea}/role"), Some(json!({ "role": "admin" }))).0, 200);
    assert_eq!(http(dash, "POST", "/api/muster", None).0, 200, "admins can run the muster");

    // A browser signs in with a code that Bea approves.
    let (_, _, start) = http_c(portal, "POST", "/api/login/start", None, None);
    let (id, code) = (start["id"].as_str().unwrap().to_string(), start["code"].as_str().unwrap().to_string());
    let (_, _, waiting) = http_c(portal, "GET", &format!("/api/login/poll?id={id}"), None, None);
    assert_eq!(waiting["approved"], false);
    assert_eq!(http(dash, "POST", "/api/login/approve", Some(json!({ "code": "000-000" }))).0, 404, "a code nobody shows");
    assert_eq!(http(dash, "POST", "/api/login/approve", Some(json!({ "code": code }))).0, 200);
    let (_, cookie, ok) = http_c(portal, "GET", &format!("/api/login/poll?id={id}"), None, None);
    assert_eq!(ok["approved"], true);
    let cookie = cookie.expect("a session cookie");
    let (_, _, me) = http_c(portal, "GET", "/api/me", None, Some(&cookie));
    assert_eq!((me["name"].as_str(), me["how"].as_str()), (Some("Bea"), Some("session")), "{me}");
    assert_eq!(http_c(portal, "GET", &format!("/api/login/poll?id={id}"), None, None).0, 410, "the code works once");
    // "Not me": a turned-down browser is told so, and the code can no longer be approved.
    let (_, _, start) = http_c(portal, "POST", "/api/login/start", None, None);
    let (id, code) = (start["id"].as_str().unwrap().to_string(), start["code"].as_str().unwrap().to_string());
    let (_, pend) = http(dash, "GET", "/api/login/pending", None);
    let entry = pend["pending"].as_array().unwrap().iter().find(|p| p["code"] == code.as_str()).cloned().expect("listed");
    assert_eq!(entry["local"], true, "a browser on the coordinator is 'this computer': {entry}");
    assert_eq!(http(dash, "POST", "/api/login/decline", Some(json!({ "code": code }))).0, 200);
    assert_eq!(http(dash, "POST", "/api/login/approve", Some(json!({ "code": code }))).0, 404, "turned down for good");
    assert!(http(dash, "GET", "/api/login/pending", None).1["pending"].as_array().unwrap().iter().all(|p| p["code"] != code.as_str()));
    assert_eq!(http_c(portal, "GET", &format!("/api/login/poll?id={id}"), None, None).0, 403, "the browser is told");

    // PIN: Bea sets one, signs in with it; wrong PINs lock it.
    assert_eq!(http(dash, "POST", "/api/me/pin", Some(json!({ "pin": "12" }))).0, 400);
    assert_eq!(http(dash, "POST", "/api/me/pin", Some(json!({ "pin": "4821" }))).0, 200);
    // A browser that reloads replaces its own request (the old code leaves others' screens), and
    // signing in with the PIN withdraws the request (no prompt left behind).
    let pending_codes = || http(dash, "GET", "/api/login/pending", None).1["pending"].as_array().unwrap().iter().map(|p| p["code"].as_str().unwrap().to_string()).collect::<Vec<_>>();
    let (_, _, first) = http_c(portal, "POST", "/api/login/start", None, None);
    let (_, _, second) = http_c(portal, "POST", "/api/login/start", Some(json!({ "replaces": first["id"] })), None);
    let codes = pending_codes();
    assert!(!codes.contains(&first["code"].as_str().unwrap().to_string()) && codes.contains(&second["code"].as_str().unwrap().to_string()), "{codes:?}");
    let (st, pin_cookie, _) = http_c(portal, "POST", "/api/login/pin", Some(json!({ "name": "bea", "pin": "4821", "signin": second["id"] })), None);
    assert_eq!((st, pin_cookie.is_some()), (200, true));
    assert!(!pending_codes().contains(&second["code"].as_str().unwrap().to_string()), "the PIN sign-in withdrew the request");
    let connect = http(portal, "GET", "/api/connect", None).1;
    // This coordinator listens on 127.0.0.1 only: no address another device could open.
    assert!(connect["url"].is_null() && connect["swarm"] == "home", "{connect}");
    for _ in 0..5 {
        assert_eq!(http_c(portal, "POST", "/api/login/pin", Some(json!({ "name": "Bea", "pin": "0000" })), None).0, 401);
    }
    assert_eq!(http_c(portal, "POST", "/api/login/pin", Some(json!({ "name": "Bea", "pin": "4821" })), None).0, 429, "locked after 5 wrong PINs");

    // The owner removes Bea: her device leaves, her sessions end.
    assert_eq!(http(portal, "POST", &format!("/api/people/{bea}/remove"), None).0, 200);
    assert!(exits(&mut m, Duration::from_secs(30)), "the removed person's device leaves\n{}", m.log());
    let (_, _, me) = http_c(portal, "GET", "/api/me", None, Some(&cookie));
    assert_ne!(me["name"].as_str(), Some("Bea"), "her session ended: {me}");
    let (_, ppl) = http(portal, "GET", "/api/people", None);
    assert!(!ppl.to_string().contains("Bea"), "{ppl}");
    drop(coord);

    // From anywhere but the coordinator machine, nobody signed in gets nothing but the page.
    let (ctrl2, portal2, tls2, data2) = (free_port(), free_port(), free_port(), free_port_run(1));
    let log = dir.join("anon.log");
    let f = std::fs::File::create(&log).unwrap();
    let child = Command::new(env!("CARGO_BIN_EXE_clamor-node"))
        .args(["coordinator", "--passphrase", "x-y-z", "--bind", &format!("127.0.0.1:{ctrl2}"), "--portal", &format!("127.0.0.1:{portal2}"), "--portal-tls", &format!("127.0.0.1:{tls2}"), "--models", &models, "--data-port", &data2.to_string(), "--quick-bench", "--no-update-check", "--config-dir", &cfg_dir(&dir, "anon")])
        .env("CLAMOR_TEST_NO_LOOPBACK_OWNER", "1")
        .stdout(Stdio::from(f.try_clone().unwrap()))
        .stderr(Stdio::from(f))
        .spawn()
        .unwrap();
    let anon = Proc(child, "anon", log);
    wait_for("the portal", Duration::from_secs(120), &[&anon], || TcpStream::connect(("127.0.0.1", portal2)).is_ok());
    assert_eq!(http(portal2, "GET", "/", None).0, 200);
    for (method, path) in [("GET", "/api/roster"), ("POST", "/api/chat"), ("POST", "/api/invite"), ("GET", "/api/people")] {
        assert_eq!(http(portal2, method, path, None).0, 401, "{method} {path}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Asking to join: no code or passphrase. The device shows a check code; an admin sees the same
/// code in the dashboard and approves (or declines). Approved, it is a member like any other.
#[test]
fn asking_to_join_waits_for_an_admin() {
    let dir = std::env::temp_dir().join(format!("clamor-node-ask-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("models")).unwrap();
    let models = dir.join("models").display().to_string();
    let (ctrl, portal, tls_port, data) = (free_port(), free_port(), free_port(), free_port_run(1));
    let (ctrl_s, portal_s, tls_s, data_s) = (format!("127.0.0.1:{ctrl}"), format!("127.0.0.1:{portal}"), format!("127.0.0.1:{tls_port}"), data.to_string());
    let coord = spawn(&dir, "coordinator", &["coordinator", "--swarm", "home", "--passphrase", "ask-test", "--id", "coord", "--bind", &ctrl_s, "--portal", &portal_s, "--portal-tls", &tls_s, "--models", &models, "--data-port", &data_s, "--quick-bench", "--no-update-check", "--config-dir", &cfg_dir(&dir, "coordinator"), "--participation", "full", "--allow-battery"]);
    wait_for("the portal", Duration::from_secs(120), &[&coord], || TcpStream::connect(("127.0.0.1", portal)).is_ok());
    let cfg = cfg_dir(&dir, "member");
    let ask = |name: &'static str| spawn(&dir, name, &["join", &ctrl_s, "--ask", "--name", "Cal", "--dashboard", "off", "--id", "cal", "--models", &models, "--no-update-check", "--config-dir", &cfg, "--participation", "full", "--allow-battery"]);
    let pending = |m: &Proc| -> (String, String) {
        let mut found = (String::new(), String::new());
        // As long as the other joins: a fresh binary on the hosted Mac runners can take well over
        // 30 s to start (main CI timed out here with the device not yet printing anything).
        wait_for("the request to join", Duration::from_secs(90), &[&coord, m], || {
            let (_, r) = http(portal, "GET", "/api/joins", None);
            match r["joins"].as_array().and_then(|j| j.first()) {
                Some(j) => {
                    found = (j["id"].as_str().unwrap().to_string(), j["code"].as_str().unwrap().to_string());
                    true
                }
                None => false,
            }
        });
        found
    };
    let shown = |m: &Proc| m.log().split("Check code: ").nth(1).map(|s| s.lines().next().unwrap().trim().to_string());

    // Declined: the device is told, and leaves.
    let mut m = ask("ask-declined");
    let (id, code) = pending(&m);
    assert_eq!(shown(&m).as_deref(), Some(code.as_str()), "both screens show the same check code\n{}", m.log());
    assert_eq!(http(portal, "POST", &format!("/api/joins/{id}/decline"), None).0, 200);
    assert!(!exits(&mut m, Duration::from_secs(30)));
    assert!(m.log().contains("declined"), "{}", m.log());

    // Approved: it joins as Cal, a member.
    let m = ask("ask-approved");
    let (id, code) = pending(&m);
    assert_eq!(shown(&m).as_deref(), Some(code.as_str()));
    assert_eq!(http(portal, "POST", &format!("/api/joins/{id}/approve"), None).0, 200);
    wait_for("Cal to join", Duration::from_secs(60), &[&coord, &m], || {
        let (_, r) = http(portal, "GET", "/api/roster", None);
        m.log().contains("joined swarm") && r["nodes"].as_array().is_some_and(|ns| ns.iter().any(|n| n["id"] == "cal" && n["state"] == "ready"))
    });
    let (_, ppl) = http(portal, "GET", "/api/people", None);
    assert!(ppl["people"].as_array().unwrap().iter().any(|p| p["name"] == "Cal" && p["role"] == "member"), "{ppl}");
    drop(m);
    // And rejoins by its key, without asking again.
    let m = spawn(&dir, "rejoin", &["join", &ctrl_s, "--dashboard", "off", "--id", "cal", "--models", &models, "--no-update-check", "--config-dir", &cfg, "--participation", "full", "--allow-battery"]);
    wait_for("Cal to rejoin", Duration::from_secs(60), &[&coord, &m], || m.log().contains("joined swarm"));
    assert!(!m.log().contains("Check code"), "{}", m.log());
    let _ = std::fs::remove_dir_all(&dir);
}

/// Private chats: a member's device runs both ends of the model (its own private ring) and the
/// swarm's running stages run the middle without loading anything again. The conversation is
/// served and kept by the device itself: the coordinator never sees the text.
#[test]
fn private_chats_stay_on_the_device() {
    let dir = std::env::temp_dir().join(format!("clamor-node-private-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    if python_fixture(&dir).is_none() {
        return;
    }
    let models = dir.display().to_string();
    let empty = dir.join("empty");
    std::fs::create_dir_all(&empty).unwrap();
    let (ctrl, portal, tls_port, data, dash) = (free_port(), free_port(), free_port(), free_port_run(64), free_port());
    let (ctrl_s, portal_s, tls_s, data_s, dash_s) = (format!("127.0.0.1:{ctrl}"), format!("127.0.0.1:{portal}"), format!("127.0.0.1:{tls_port}"), data.to_string(), format!("127.0.0.1:{dash}"));
    let coord_cfg = cfg_dir(&dir, "coordinator");
    let coord = spawn(&dir, "coordinator", &["coordinator", "--swarm", "home", "--passphrase", "private-test", "--id", "coord", "--bind", &ctrl_s, "--portal", &portal_s, "--portal-tls", &tls_s, "--models", &models, "--data-port", &data_s, "--quick-bench", "--no-update-check", "--config-dir", &coord_cfg, "--participation", "full", "--allow-battery"]);
    wait_for("the portal", Duration::from_secs(120), &[&coord], || TcpStream::connect(("127.0.0.1", portal)).is_ok());
    // The member holds no copy of the model: it fetches its slices, ends included.
    let m = spawn(&dir, "member", &["join", &ctrl_s, "--passphrase", "private-test", "--name", "Bea", "--dashboard", &dash_s, "--id", "a", "--models", &empty.display().to_string(), "--cache-dir", &dir.join("cache").display().to_string(), "--no-update-check", "--config-dir", &cfg_dir(&dir, "member"), "--participation", "full", "--allow-battery"]);
    let all = [&coord, &m];
    wait_for("the member", Duration::from_secs(60), &all, || {
        let (_, r) = http(portal, "GET", "/api/roster", None);
        r["nodes"].as_array().is_some_and(|ns| ns.iter().any(|n| n["id"] == "a" && n["state"] == "ready"))
    });
    // Without a model there is nothing to run a private ring on.
    let (st, r) = http(dash, "GET", "/api/private/status", None);
    assert_eq!((st, r["state"].as_str()), (200, Some("off")), "{r}");
    let (st, r) = http(portal, "POST", "/api/pipeline", Some(json!({ "model": "tiny.gguf", "ctx": 64, "stages": [{ "node": "coord", "layers": [0, 2] }, { "node": "a", "layers": [2, 4] }] })));
    assert_eq!(st, 200, "{r}");
    wait_for("the pipeline", Duration::from_secs(180), &all, || http(portal, "GET", "/api/pipeline", None).1["ready"] == true);

    // Turn private chats on: the device runs layers 0..1 and 3..4, the swarm 1..3.
    assert_eq!(http(dash, "POST", "/api/private/open", None).0, 200);
    wait_for("private chats", Duration::from_secs(120), &all, || {
        let (_, r) = http(dash, "GET", "/api/private/status", None);
        assert_ne!(r["state"], "failed", "{r}");
        r["state"] == "ready"
    });
    let (_, r) = http(dash, "GET", "/api/private/status", None);
    assert_eq!(r["layers_here"], json!([1, 3, 4]), "{r}");
    let (_, c) = http(dash, "POST", "/api/private/chats", None);
    let id = c["id"].as_str().unwrap().to_string();
    let secret = "zebra-umbrella-quartz";
    let (st, text) = http_raw(dash, "POST", &format!("/api/private/chats/{id}/messages"), Some(json!({ "content": secret })));
    assert_eq!(st, 200, "{text}");
    let done: Value = serde_json::from_str(text.lines().last().unwrap()).unwrap();
    assert!(done["done"]["error"].is_null() && done["done"]["tok_s"].as_f64().is_some_and(|t| t > 0.0), "{done}");
    let (_, conv) = http(dash, "GET", &format!("/api/private/chats/{id}"), None);
    assert_eq!(conv["messages"].as_array().map(|m| m.len()), Some(2), "{conv}");
    // The coordinator never had the text: not in its files, not in its log, not in its chats.
    let leaked = walk(Path::new(&coord_cfg)).into_iter().filter(|p| std::fs::read(p).is_ok_and(|b| String::from_utf8_lossy(&b).contains(secret))).collect::<Vec<_>>();
    assert!(leaked.is_empty(), "the coordinator stored the private text: {leaked:?}");
    assert!(!coord.log().contains(secret));
    assert_eq!(http(portal, "GET", &format!("/api/chats/{id}"), None).0, 404);
    // ... and the device has it.
    assert!(walk(&dir.join("member-config")).iter().any(|p| std::fs::read(p).is_ok_and(|b| String::from_utf8_lossy(&b).contains(secret))));
    // The normal chat goes on alongside.
    let (st, _, done) = chat_send(portal, "group", "Hello");
    assert!(st == 200 && done["error"].is_null(), "{done}");

    // Off again.
    assert_eq!(http(dash, "POST", "/api/private/close", None).0, 200);
    assert_eq!(http(dash, "GET", "/api/private/status", None).1["state"], "off");
    let (st, text) = http_raw(dash, "POST", &format!("/api/private/chats/{id}/messages"), Some(json!({ "content": "again?" })));
    assert_eq!(st, 200);
    assert!(text.contains("off"), "a private chat needs its ring: {text}");
    // Deleting a private chat removes it from this device.
    assert_eq!(http(dash, "DELETE", &format!("/api/private/chats/{id}"), None).0, 200);
    assert_eq!(http(dash, "GET", &format!("/api/private/chats/{id}"), None).0, 404);
    assert!(http(dash, "GET", "/api/private/chats", None).1["conversations"].as_array().unwrap().iter().all(|c| c["id"] != id.as_str()));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Every file under `dir`.
fn walk(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let p = e.path();
        if p.is_dir() {
            out.extend(walk(&p));
        } else {
            out.push(p);
        }
    }
    out
}

/// "Leave this swarm" in a device's app: the device asks for itself (signed with its key), the
/// coordinator removes it, it exits gracefully, and its old key no longer gets it back in. The
/// coordinator cannot "leave" its own swarm (it stops or deletes it instead).
#[test]
fn a_device_leaves_from_its_own_app() {
    let dir = std::env::temp_dir().join(format!("clamor-node-leave-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("models")).unwrap();
    let models = dir.join("models").display().to_string();
    let (ctrl, portal, tls, dash, data) = (free_port(), free_port(), free_port(), free_port(), free_port_run(1));
    let (ctrl_s, dash_s) = (format!("127.0.0.1:{ctrl}"), format!("127.0.0.1:{dash}"));
    let coord = spawn(&dir, "coordinator", &["coordinator", "--passphrase", "leave-test", "--id", "coord", "--bind", &ctrl_s, "--portal", &format!("127.0.0.1:{portal}"), "--portal-tls", &format!("127.0.0.1:{tls}"), "--models", &models, "--data-port", &data.to_string(), "--quick-bench", "--no-update-check", "--config-dir", &cfg_dir(&dir, "coordinator"), "--participation", "full", "--allow-battery"]);
    wait_for("the portal", Duration::from_secs(120), &[&coord], || TcpStream::connect(("127.0.0.1", portal)).is_ok());
    let member_cfg = cfg_dir(&dir, "member");
    let member = |name: &'static str, extra: &[&str]| {
        let mut args = vec!["join", ctrl_s.as_str()];
        args.extend_from_slice(extra);
        args.extend_from_slice(&["--name", "Bea", "--dashboard", &dash_s, "--id", "m", "--models", &models, "--no-update-check", "--config-dir", &member_cfg, "--participation", "full", "--allow-battery"]);
        spawn(&dir, name, &args)
    };
    let mut m = member("member", &["--passphrase", "leave-test"]);
    let in_roster = |id: &str| http(portal, "GET", "/api/roster", None).1["nodes"].as_array().unwrap().iter().any(|n| n["id"] == id);
    wait_for("m to join", Duration::from_secs(60), &[&coord, &m], || in_roster("m") && TcpStream::connect(("127.0.0.1", dash)).is_ok() && http(dash, "GET", "/api/me", None).0 == 200);
    assert_eq!(http(portal, "POST", "/api/me/leave", None).0, 400, "the coordinator does not leave its own swarm");
    let (st, r) = http(dash, "POST", "/api/me/leave", None);
    assert_eq!((st, r["revoked"].as_bool()), (200, Some(true)), "{r}");
    assert!(exits(&mut m, Duration::from_secs(30)), "the device leaves gracefully\n{}", m.log());
    assert!(!in_roster("m"));
    let mut again = member("member-again", &[]);
    assert!(!exits(&mut again, Duration::from_secs(20)));
    assert!(again.log().contains("not approved"), "{}", again.log());
    let _ = std::fs::remove_dir_all(&dir);
}

/// POST raw bytes (a file), returning status and body text.
fn http_bytes(port: u16, path: &str, body: &[u8]) -> (u16, String) {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
    write!(s, "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len()).unwrap();
    s.write_all(body).unwrap();
    let mut out = Vec::new();
    s.read_to_end(&mut out).unwrap();
    let out = String::from_utf8_lossy(&out).into_owned();
    let status: u16 = out.split(' ').nth(1).and_then(|c| c.parse().ok()).unwrap_or(0);
    (status, out.split_once("\r\n\r\n").map(|(_, p)| p.to_string()).unwrap_or_default())
}

/// `http`, with an `Authorization: Bearer` key.
fn http_key(port: u16, method: &str, path: &str, key: &str, body: Option<Value>) -> (u16, Value) {
    let body = body.map(|b| b.to_string()).unwrap_or_default();
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(120))).unwrap();
    write!(s, "{method} {path} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
    let mut out = String::new();
    s.read_to_string(&mut out).unwrap();
    let status: u16 = out.split(' ').nth(1).and_then(|c| c.parse().ok()).unwrap_or(0);
    let payload = out.split_once("\r\n\r\n").map(|(_, p)| p.to_string()).unwrap_or_default();
    (status, serde_json::from_str(&payload).unwrap_or_else(|_| json!({ "text": payload })))
}

/// The OpenAI-compatible API: a person makes an API key (on their device's dashboard); the key
/// works for /v1 from anywhere, and for nothing else; no key, or a revoked one, gets OpenAI's
/// error. (No model runs here: chat completions say so, in OpenAI's shape.)
#[test]
fn the_openai_api_needs_a_key() {
    let dir = std::env::temp_dir().join(format!("clamor-node-openai-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("models")).unwrap();
    let models = dir.join("models").display().to_string();
    let (ctrl, portal, tls, dash, data) = (free_port(), free_port(), free_port(), free_port(), free_port_run(1));
    let ctrl_s = format!("127.0.0.1:{ctrl}");
    // Not the coordinator machine's owner: requests to the portal need a key or a sign-in.
    let coord = spawn_env(&dir, "coordinator", &["coordinator", "--passphrase", "api-key-words", "--id", "coord", "--bind", &ctrl_s, "--portal", &format!("127.0.0.1:{portal}"), "--portal-tls", &format!("127.0.0.1:{tls}"), "--models", &models, "--data-port", &data.to_string(), "--quick-bench", "--no-update-check", "--config-dir", &cfg_dir(&dir, "coordinator"), "--participation", "full", "--allow-battery"], &[("CLAMOR_TEST_NO_LOOPBACK_OWNER", "1")]);
    wait_for("the portal", Duration::from_secs(120), &[&coord], || TcpStream::connect(("127.0.0.1", portal)).is_ok());
    let m = spawn(&dir, "member", &["join", &ctrl_s, "--passphrase", "api-key-words", "--name", "Bea", "--dashboard", &format!("127.0.0.1:{dash}"), "--id", "m", "--models", &models, "--no-update-check", "--config-dir", &cfg_dir(&dir, "member"), "--participation", "full", "--allow-battery"]);
    wait_for("Bea's dashboard", Duration::from_secs(60), &[&coord, &m], || TcpStream::connect(("127.0.0.1", dash)).is_ok() && http(dash, "GET", "/api/me", None).0 == 200);

    // Bea makes a key on her device; it is shown once, and listed by name and hint only.
    let (st, k) = http(dash, "POST", "/api/me/keys", Some(json!({ "name": "my editor" })));
    assert_eq!(st, 200, "{k}");
    let key = k["key"].as_str().unwrap().to_string();
    assert!(key.starts_with("clm_") && key.len() > 60);
    let (_, list) = http(dash, "GET", "/api/me/keys", None);
    assert_eq!(list["keys"][0]["name"], "my editor");
    assert!(!list.to_string().contains(&key), "the key itself is never listed");

    // The key works for /v1 on the coordinator, and for nothing else.
    let (st, r) = http_key(portal, "GET", "/v1/models", &key, None);
    assert_eq!((st, r["object"].as_str()), (200, Some("list")), "{r}");
    let (st, r) = http_key(portal, "POST", "/v1/chat/completions", &key, Some(json!({ "messages": [{ "role": "user", "content": "hi" }] })));
    assert_eq!((st, r["error"]["code"].as_str()), (503, Some("model_not_ready")), "{r}");
    assert_eq!(http_key(portal, "GET", "/api/roster", &key, None).0, 401, "an API key is not a sign-in");
    assert_eq!(http_key(portal, "POST", "/api/me/keys", &key, Some(json!({}))).0, 401);
    // No key, or a wrong one: OpenAI's error.
    let (st, r) = http(portal, "GET", "/v1/models", None);
    assert_eq!((st, r["error"]["type"].as_str()), (401, Some("authentication_error")), "{r}");
    assert_eq!(http_key(portal, "GET", "/v1/models", "clm_wrong", None).0, 401);
    // Revoked: no longer works.
    let id = k["id"].as_str().unwrap();
    assert_eq!(http(dash, "DELETE", &format!("/api/me/keys/{id}"), None).0, 200);
    assert_eq!(http_key(portal, "GET", "/v1/models", &key, None).0, 401, "revoked");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Model handover: a device holding the swarm's only copy of a model is removed. The model is
/// copied to the coordinator first (checked to be the same model), and only then does the device
/// leave. Removing it again is not needed: it goes by itself once the copy is in place.
#[test]
fn a_leaving_device_hands_over_its_only_copy() {
    let dir = std::env::temp_dir().join(format!("clamor-node-handover-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let Some(_) = python_fixture(&dir) else { return };
    let d = |n: &str| {
        let p = dir.join(n);
        std::fs::create_dir_all(&p).unwrap();
        p.display().to_string()
    };
    let (coord_models, b_models) = (d("coord-models"), d("b-models"));
    std::fs::rename(dir.join("tiny.gguf"), Path::new(&b_models).join("tiny.gguf")).unwrap();
    let original = std::fs::read(Path::new(&b_models).join("tiny.gguf")).unwrap();
    let (ctrl, portal, data) = (free_port(), free_port(), free_port_run(1));
    let ctrl_s = format!("127.0.0.1:{ctrl}");
    // The coordinator's disk is full: the copy has to go to another device.
    let coord = spawn_env(&dir, "coordinator", &["coordinator", "--passphrase", "hand-over-words", "--id", "coord", "--bind", &ctrl_s, "--portal", &format!("127.0.0.1:{portal}"), "--models", &coord_models, "--cache-dir", &d("coord-cache"), "--data-port", &data.to_string(), "--quick-bench", "--no-update-check", "--config-dir", &cfg_dir(&dir, "coordinator"), "--participation", "full", "--allow-battery"], &[("CLAMOR_TEST_DISK_FREE", "0")]);
    wait_for("the portal", Duration::from_secs(120), &[&coord], || TcpStream::connect(("127.0.0.1", portal)).is_ok());
    let mut b = spawn(&dir, "member-b", &["join", &ctrl_s, "--passphrase", "hand-over-words", "--id", "b", "--models", &b_models, "--cache-dir", &d("b-cache"), "--no-update-check", "--config-dir", &cfg_dir(&dir, "member-b"), "--participation", "full", "--allow-battery"]);
    let roster = || http(portal, "GET", "/api/roster", None).1;
    wait_for("b with its model", Duration::from_secs(60), &[&coord, &b], || roster()["nodes"].as_array().unwrap().iter().any(|n| n["id"] == "b" && n["state"] == "ready" && n["models"].as_array().is_some_and(|m| !m.is_empty())));

    // Nobody has room: removing b would lose the model, so it is refused unless "now".
    let (st, r) = http(portal, "POST", "/api/nodes/b/remove", None);
    assert_eq!((st, r["models"][0].as_str()), (409, Some("tiny.gguf")), "{r}");

    // a joins, with room: the copy goes to a (a member is asked to fetch it).
    let a_models = d("a-models");
    let a = spawn(&dir, "member-a", &["join", &ctrl_s, "--passphrase", "hand-over-words", "--id", "a", "--models", &a_models, "--cache-dir", &d("a-cache"), "--no-update-check", "--config-dir", &cfg_dir(&dir, "member-a"), "--participation", "full", "--allow-battery"]);
    wait_for("a", Duration::from_secs(60), &[&coord, &a], || roster()["nodes"].as_array().unwrap().iter().any(|n| n["id"] == "a" && n["state"] == "ready"));
    let (st, r) = http(portal, "POST", "/api/nodes/b/remove", None);
    assert_eq!(st, 202, "b has the only copy: it is handed over first: {r}");
    assert_eq!(r["handover"][0]["to"], "a", "{r}");
    assert!(exits(&mut b, Duration::from_secs(60)), "b leaves once the copy is in place\n{}\n{}\n{}", coord.log(), a.log(), b.log());
    assert_eq!(std::fs::read(Path::new(&a_models).join("tiny.gguf")).unwrap(), original, "a has the same model");
    assert!(!Path::new(&coord_models).join("tiny.gguf").exists());
    assert!(!roster()["nodes"].as_array().unwrap().iter().any(|n| n["id"] == "b"));
    let (_, h) = http(portal, "GET", "/api/handovers", None);
    assert_eq!(h["handovers"][0]["state"], "done", "{h}");
    wait_for("a to list it", Duration::from_secs(20), &[&coord, &a], || roster()["nodes"].as_array().unwrap().iter().any(|n| n["id"] == "a" && n["models"].as_array().is_some_and(|m| m.iter().any(|x| x["name"] == "tiny.gguf"))));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Downloads in odd-sized pieces over several connections (real pieces are 32 MB: bigger than a
/// whole test model).
/// Each piece also waits a moment, so a download outlasts the holder's signature window (see
/// HOLDER): every piece must carry its own fresh signature.
const PIECES: &[(&str, &str)] = &[("CLAMOR_TEST_PIECE_BYTES", "4099"), ("CLAMOR_TEST_PIECE_DELAY_MS", "400")];
/// The device holding the model accepts a signed request for 2 s only (5 minutes for real).
const HOLDER: &[(&str, &str)] = &[("CLAMOR_TEST_SHARE_WINDOW_SECS", "2")];

/// A coordinator and one member for the ring-linking tests, the member started with `member_env`.
/// Returns the processes and the portal port, once the member has finished the muster.
fn ring_pair(tag: &str, member_env: &[(&str, &str)]) -> Option<(PathBuf, Proc, Proc, u16)> {
    let dir = std::env::temp_dir().join(format!("clamor-node-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    python_fixture(&dir)?;
    let models = dir.display().to_string();
    let (ctrl, portal, data) = (free_port(), free_port(), free_port_run(2));
    let (ctrl_s, portal_s, data_s) = (format!("127.0.0.1:{ctrl}"), format!("127.0.0.1:{portal}"), data.to_string());
    // The ring gets 3 s to link once both stages have loaded (instead of 2 minutes).
    let coord = spawn_env(&dir, "coordinator", &["coordinator", "--swarm", "t", "--passphrase", "tiny-test-words", "--id", "coord", "--bind", &ctrl_s, "--portal", &portal_s, "--models", &models, "--data-port", &data_s, "--quick-bench", "--no-update-check", "--config-dir", &cfg_dir(&dir, "coordinator"), "--participation", "full", "--allow-battery"], &[("CLAMOR_TEST_RING_GRACE_SECS", "3")]);
    wait_for("the portal", Duration::from_secs(120), &[&coord], || TcpStream::connect(("127.0.0.1", portal)).is_ok());
    let m = spawn_env(&dir, "member", &["join", &ctrl_s, "--passphrase", "tiny-test-words", "--id", "m", "--models", &models, "--no-update-check", "--config-dir", &cfg_dir(&dir, "member"), "--participation", "full", "--allow-battery"], member_env);
    wait_for("the member's muster", Duration::from_secs(120), &[&coord, &m], || {
        let (_, r) = http(portal, "GET", "/api/roster", None);
        r["nodes"].as_array().is_some_and(|ns| ns.iter().any(|n| n["id"] == "m" && n["state"] == "ready"))
    });
    Some((dir, coord, m, portal))
}

/// Regression: a member that takes long to download and load its part (the S24 fetching 2.7 GB of
/// Qwen3-4B over Wi-Fi) made stage 0 give up connecting after 5 minutes ("Connection refused (os
/// error 111)"). Now the stages wait while a neighbour loads; the coordinator's clock (here 3 s)
/// starts only once every stage has loaded. The member loads 8 s late: longer than that grace.
#[test]
fn a_slow_neighbour_does_not_fail_the_ring() {
    let Some((_dir, coord, m, portal)) = ring_pair("slow", &[("CLAMOR_TEST_LOAD_DELAY_SECS", "8")]) else { return };
    let (st, r) = http(portal, "POST", "/api/pipeline", Some(json!({ "model": "tiny.gguf", "ctx": 64, "stages": [{ "node": "coord", "layers": [0, 2] }, { "node": "m", "layers": [2, 4] }] })));
    assert_eq!(st, 200, "{r}");
    // Stage 0 loads at once and waits for its neighbour, connecting.
    wait_for("stage 0 to wait for its neighbour", Duration::from_secs(60), &[&coord, &m], || {
        let (_, r) = http(portal, "GET", "/api/pipeline", None);
        assert!(r["failure"].is_null(), "{r}");
        r["pipeline"]["stages"][0]["status"]["state"] == "connecting"
    });
    let (st, r) = http(portal, "POST", "/api/generate", Some(json!({ "tokens": PROMPT, "max_new": 2 })));
    assert_ne!(st, 200, "not ready while a stage is still loading: {r}");
    wait_for("the ring", Duration::from_secs(120), &[&coord, &m], || {
        let (_, r) = http(portal, "GET", "/api/pipeline", None);
        assert!(r["failure"].is_null(), "a slow neighbour failed the ring: {r}");
        r["ready"] == true
    });
    let (st, r) = http(portal, "POST", "/api/generate", Some(json!({ "tokens": PROMPT, "max_new": 2 })));
    assert_eq!((st, r["done"].as_str()), (200, Some("max_tokens")), "{r}");
}

/// A device the previous stage cannot reach (a firewall; here it listens on another port) fails
/// the pipeline soon after every stage has loaded, naming the device and the likely cause, instead
/// of waiting for ever.
#[test]
fn an_unreachable_device_is_named() {
    let Some((_dir, coord, m, portal)) = ring_pair("unreachable", &[("CLAMOR_TEST_LISTEN_OFFSET", "700")]) else { return };
    let (st, r) = http(portal, "POST", "/api/pipeline", Some(json!({ "model": "tiny.gguf", "ctx": 64, "stages": [{ "node": "coord", "layers": [0, 2] }, { "node": "m", "layers": [2, 4] }] })));
    assert_eq!(st, 200, "{r}");
    let mut failure = String::new();
    wait_for("the pipeline to give up", Duration::from_secs(90), &[&coord, &m], || {
        let (_, r) = http(portal, "GET", "/api/pipeline", None);
        assert_ne!(r["ready"], true, "{r}");
        failure = r["failure"].as_str().unwrap_or("").to_string();
        !failure.is_empty()
    });
    assert!(failure.contains("stage 0 (coord)") && failure.contains("could not connect to m") && failure.contains("firewall") && failure.contains("refused"), "{failure}");
}

/// Copies: a model that fits one device gets a copy on every other device with room; requests
/// spread over them (every copy computes numpy's greedy tokens); a device leaving drops its copy
/// and the model goes on; stopping the model stops every copy.
#[test]
fn copies_share_the_work() {
    let dir = std::env::temp_dir().join(format!("clamor-node-copies-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let Some(greedy) = python_fixture(&dir) else { return };
    let models = dir.display().to_string();
    let (ctrl, portal, data) = (free_port(), free_port(), free_port_run(8));
    let (ctrl_s, portal_s, data_s) = (format!("127.0.0.1:{ctrl}"), format!("127.0.0.1:{portal}"), data.to_string());
    let coord = spawn_env(&dir, "coordinator", &["coordinator", "--swarm", "t", "--passphrase", "tiny-test-words", "--id", "coord", "--bind", &ctrl_s, "--portal", &portal_s, "--models", &models, "--data-port", &data_s, "--quick-bench", "--no-update-check", "--config-dir", &cfg_dir(&dir, "coordinator"), "--participation", "full", "--allow-battery"], &[("CLAMOR_TEST_COPIES_EVERY_MS", "300")]);
    wait_for("the portal", Duration::from_secs(120), &[&coord], || TcpStream::connect(("127.0.0.1", portal)).is_ok());
    let member = |id: &'static str| spawn(&dir, id, &["join", &ctrl_s, "--passphrase", "tiny-test-words", "--id", id, "--models", &models, "--no-update-check", "--config-dir", &cfg_dir(&dir, id), "--participation", "full", "--allow-battery"]);
    let a = member("a");
    let mut b = member("b");
    wait_for("the members' muster", Duration::from_secs(120), &[&coord, &a, &b], || {
        let (_, r) = http(portal, "GET", "/api/roster", None);
        ["a", "b"].iter().all(|id| r["nodes"].as_array().is_some_and(|ns| ns.iter().any(|n| n["id"] == *id && n["state"] == "ready")))
    });
    // The model on the coordinator alone: it fits one device.
    let (st, r) = http(portal, "POST", "/api/pipeline", Some(json!({ "model": "tiny.gguf", "ctx": 64, "stages": [{ "node": "coord", "layers": [0, 4] }] })));
    assert_eq!(st, 200, "{r}");
    let first = r["pipeline"]["epoch"].as_u64().unwrap();
    wait_for("copies on a and b", Duration::from_secs(120), &[&coord, &a, &b], || {
        let (_, o) = http(portal, "GET", "/api/overview", None);
        let copies = o["model"]["copies"].as_array().cloned().unwrap_or_default();
        let on: Vec<&str> = copies.iter().filter(|c| c["state"] == "ready").flat_map(|c| c["devices"].as_array().unwrap().iter().map(|d| d.as_str().unwrap())).collect();
        on.contains(&"a") && on.contains(&"b")
    });
    let (_, r) = http(portal, "GET", "/api/pipeline", None);
    assert_eq!(r["pipeline"]["epoch"].as_u64(), Some(first), "the first is still the model: {r}");
    // The Swarm tab shows them: a whole copy on each member.
    let (_, map) = http(portal, "GET", "/api/swarm/map", None);
    let mut on: Vec<&str> = map["model"]["copies"].as_array().unwrap().iter().map(|c| c["node"].as_str().unwrap()).collect();
    on.sort();
    assert_eq!(on, ["a", "b"], "{map}");
    assert!(r["pipelines"].as_array().unwrap().iter().all(|p| p["pipeline"]["group"].as_u64() == Some(first)), "{r}");
    // Six requests at once: every answer is right, and they did not all go to one copy.
    let answers: Vec<Vec<u32>> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..6)
            .map(|_| {
                sc.spawn(|| {
                    let (st, r) = http(portal, "POST", "/api/generate", Some(json!({ "tokens": PROMPT, "max_new": N_GEN })));
                    assert_eq!(st, 200, "{r}");
                    (r["tokens"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect::<Vec<u32>>(), r["epoch"].as_u64())
                })
            })
            .collect();
        let got: Vec<_> = hs.into_iter().map(|h| h.join().unwrap()).collect();
        let epochs: std::collections::HashSet<_> = got.iter().map(|(_, e)| *e).collect();
        assert!(epochs.len() >= 2, "requests spread over the copies: {epochs:?}");
        got.into_iter().map(|(t, _)| t).collect()
    });
    assert!(answers.iter().all(|t| *t == greedy), "every copy computes the same tokens");
    // b leaves: its copy is dropped, the model goes on.
    let _ = b.0.kill();
    let _ = b.0.wait();
    wait_for("b's copy to go", Duration::from_secs(90), &[&coord, &a], || {
        let (_, o) = http(portal, "GET", "/api/overview", None);
        let copies = o["model"]["copies"].as_array().cloned().unwrap_or_default();
        !copies.iter().any(|c| c["devices"].as_array().unwrap().iter().any(|d| d == "b"))
    });
    let (st, r) = http(portal, "POST", "/api/generate", Some(json!({ "tokens": PROMPT, "max_new": N_GEN })));
    assert_eq!(st, 200, "{r}");
    // Stopping the model (its first) stops every copy.
    let (st, r) = http(portal, "DELETE", &format!("/api/pipeline?epoch={first}"), None);
    assert_eq!(st, 200, "{r}");
    std::thread::sleep(Duration::from_secs(2));
    let (_, r) = http(portal, "GET", "/api/pipeline", None);
    assert_eq!(r["pipelines"].as_array().map(|p| p.len()), Some(0), "no copy comes back: {r}");
}

/// A model stopped while a device downloads its part: the download stops too (it went on before,
/// filling the disk for a model that no longer ran), and its unfinished file goes.
#[test]
fn stopping_a_model_stops_its_downloads() {
    let dir = std::env::temp_dir().join(format!("clamor-node-stopdl-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("m-models")).unwrap();
    if python_fixture(&dir).is_none() {
        return;
    }
    let (models, m_models, m_cache) = (dir.display().to_string(), dir.join("m-models").display().to_string(), dir.join("m-cache"));
    let (ctrl, portal, data) = (free_port(), free_port(), free_port_run(2));
    let (ctrl_s, portal_s, data_s) = (format!("127.0.0.1:{ctrl}"), format!("127.0.0.1:{portal}"), data.to_string());
    let coord = spawn(&dir, "coordinator", &["coordinator", "--swarm", "t", "--passphrase", "tiny-test-words", "--id", "coord", "--bind", &ctrl_s, "--portal", &portal_s, "--models", &models, "--cache-dir", &dir.join("c-cache").display().to_string(), "--data-port", &data_s, "--quick-bench", "--no-update-check", "--config-dir", &cfg_dir(&dir, "coordinator"), "--participation", "full", "--allow-battery"]);
    wait_for("the portal", Duration::from_secs(120), &[&coord], || TcpStream::connect(("127.0.0.1", portal)).is_ok());
    // A slow download: tiny pieces, each after a pause.
    let m = spawn_env(&dir, "member", &["join", &ctrl_s, "--passphrase", "tiny-test-words", "--id", "m", "--models", &m_models, "--cache-dir", &m_cache.display().to_string(), "--no-update-check", "--config-dir", &cfg_dir(&dir, "member"), "--participation", "full", "--allow-battery"], &[("CLAMOR_TEST_PIECE_BYTES", "1024"), ("CLAMOR_TEST_PIECE_DELAY_MS", "300")]);
    wait_for("the member's muster", Duration::from_secs(120), &[&coord, &m], || {
        let (_, r) = http(portal, "GET", "/api/roster", None);
        r["nodes"].as_array().is_some_and(|ns| ns.iter().any(|n| n["id"] == "m" && n["state"] == "ready"))
    });
    let (st, r) = http(portal, "POST", "/api/pipeline", Some(json!({ "model": "tiny.gguf", "ctx": 64, "stages": [{ "node": "coord", "layers": [0, 2] }, { "node": "m", "layers": [2, 4] }] })));
    assert_eq!(st, 200, "{r}");
    wait_for("m to be downloading", Duration::from_secs(60), &[&coord, &m], || {
        let (_, r) = http(portal, "GET", "/api/pipeline", None);
        r["pipeline"]["stages"][1]["status"]["state"] == "fetching"
    });
    assert_eq!(http(portal, "DELETE", "/api/pipeline", None).0, 200);
    let stored = |ext: &str| -> Vec<String> {
        walk(&m_cache).into_iter().map(|p| p.file_name().unwrap().to_string_lossy().into_owned()).filter(|f| f.ends_with(ext)).collect()
    };
    wait_for("the unfinished file to go", Duration::from_secs(30), &[&coord, &m], || stored(".part").is_empty());
    std::thread::sleep(Duration::from_secs(5));
    assert!(stored(".gguf").is_empty() && stored(".part").is_empty(), "the download stopped: {:?}", walk(&m_cache));
}

/// A model the planner laid out, failed by a device (here it disappears while loading its part):
/// started again without that device, saying so, and it answers right.
#[test]
fn a_failed_start_tries_again_without_that_device() {
    let dir = std::env::temp_dir().join(format!("clamor-node-retry-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let Some(greedy) = python_fixture(&dir) else { return };
    let models = dir.display().to_string();
    let (ctrl, portal, data) = (free_port(), free_port(), free_port_run(8));
    let (ctrl_s, portal_s, data_s) = (format!("127.0.0.1:{ctrl}"), format!("127.0.0.1:{portal}"), data.to_string());
    let coord = spawn_env(&dir, "coordinator", &["coordinator", "--swarm", "t", "--passphrase", "tiny-test-words", "--id", "coord", "--bind", &ctrl_s, "--portal", &portal_s, "--models", &models, "--cache-dir", &dir.join("c-cache").display().to_string(), "--data-port", &data_s, "--quick-bench", "--no-update-check", "--config-dir", &cfg_dir(&dir, "coordinator"), "--participation", "full", "--allow-battery"], &[("CLAMOR_TEST_COPIES_EVERY_MS", "300")]);
    wait_for("the portal", Duration::from_secs(120), &[&coord], || TcpStream::connect(("127.0.0.1", portal)).is_ok());
    // Both members load slowly, so one can be stopped while it loads.
    let member = |id: &'static str| spawn_env(&dir, id, &["join", &ctrl_s, "--passphrase", "tiny-test-words", "--id", id, "--models", &models, "--cache-dir", &dir.join(format!("{id}-cache")).display().to_string(), "--no-update-check", "--config-dir", &cfg_dir(&dir, id), "--participation", "full", "--allow-battery"], &[("CLAMOR_TEST_LOAD_DELAY_SECS", "6")]);
    let mut members = vec![("a", member("a")), ("b", member("b"))];
    wait_for("the members' muster", Duration::from_secs(120), &[&coord], || {
        let (_, r) = http(portal, "GET", "/api/roster", None);
        ["a", "b"].iter().all(|id| r["nodes"].as_array().is_some_and(|ns| ns.iter().any(|n| n["id"] == *id && n["state"] == "ready")))
    });
    // The coordinator takes no layers itself, so the planner puts the model on a member.
    let paused = json!({ "participation": "paused", "max_ram_fraction": 0.5, "max_cpu_fraction": 0.5, "require_plugged_in": false });
    assert_eq!(http(portal, "POST", "/api/nodes/coord/policy", Some(paused)).0, 200);
    let (st, r) = http(portal, "POST", "/api/pipeline", Some(json!({ "model": "tiny.gguf", "ctx": 64 })));
    assert_eq!(st, 200, "{r}");
    let chosen = r["pipeline"]["stages"].as_array().unwrap().iter().find(|s| s["layers"] != json!([0, 0]) && s["layer_end"].as_u64() > s["layer_start"].as_u64()).map(|s| s["node"].as_str().unwrap().to_string()).unwrap_or_else(|| panic!("a member runs the layers: {r}"));
    let other = if chosen == "a" { "b" } else { "a" };
    // It disappears while loading.
    let i = members.iter().position(|(id, _)| *id == chosen).unwrap();
    let (_, mut p) = members.remove(i);
    let _ = p.0.kill();
    let _ = p.0.wait();
    let rest: Vec<&Proc> = members.iter().map(|(_, p)| p).collect();
    let mut all = vec![&coord];
    all.extend(rest);
    wait_for("the model to start again on the other member", Duration::from_secs(120), &all, || {
        let (_, r) = http(portal, "GET", "/api/pipeline", None);
        r["ready"] == true && r["pipeline"]["stages"].as_array().unwrap().iter().any(|s| s["node"] == other && s["layer_end"].as_u64() > s["layer_start"].as_u64())
    });
    let (_, r) = http(portal, "GET", "/api/pipeline", None);
    let note = r["pipeline"]["note"].as_str().unwrap_or("").to_string();
    assert!(note.starts_with(&format!("Started again without {chosen}: {chosen} disconnected while loading its part")), "{note}");
    assert_eq!(r["pipelines"].as_array().map(|p| p.len()), Some(1), "the failed one is gone: {r}");
    // The coordinator is still paused (it runs no layers), and the model answers: requests enter
    // through it, and pausing it used to stop the whole swarm.
    let (_, roster) = http(portal, "GET", "/api/roster", None);
    assert!(roster["nodes"].as_array().unwrap().iter().any(|n| n["id"] == "coord" && !n["paused"].is_null()), "{roster}");
    let (st, r) = http(portal, "POST", "/api/generate", Some(json!({ "tokens": PROMPT, "max_new": N_GEN })));
    assert_eq!(st, 200, "a paused coordinator still answers: {r}");
    assert_eq!(r["tokens"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect::<Vec<u32>>(), greedy);
}

/// Several models at once: each chat talks to the model chosen for it (remembered as the
/// person's choice), apps pick one by name, and a chat really goes to its model (not quietly to
/// another when that one fails).
#[test]
fn chats_and_apps_pick_their_model() {
    let dir = std::env::temp_dir().join(format!("clamor-node-pick-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    if python_fixture(&dir).is_none() {
        return;
    }
    std::fs::copy(dir.join("tiny.gguf"), dir.join("other.gguf")).unwrap();
    let models = dir.display().to_string();
    let (ctrl, portal, data) = (free_port(), free_port(), free_port_run(8));
    let (ctrl_s, portal_s, data_s) = (format!("127.0.0.1:{ctrl}"), format!("127.0.0.1:{portal}"), data.to_string());
    let coord = spawn(&dir, "coordinator", &["coordinator", "--swarm", "t", "--passphrase", "tiny-test-words", "--id", "coord", "--bind", &ctrl_s, "--portal", &portal_s, "--models", &models, "--cache-dir", &dir.join("c-cache").display().to_string(), "--data-port", &data_s, "--quick-bench", "--no-update-check", "--config-dir", &cfg_dir(&dir, "coordinator"), "--participation", "full", "--allow-battery"]);
    wait_for("the portal", Duration::from_secs(120), &[&coord], || TcpStream::connect(("127.0.0.1", portal)).is_ok());
    let mut a = spawn(&dir, "a", &["join", &ctrl_s, "--passphrase", "tiny-test-words", "--id", "a", "--models", &models, "--cache-dir", &dir.join("a-cache").display().to_string(), "--no-update-check", "--config-dir", &cfg_dir(&dir, "a"), "--participation", "full", "--allow-battery"]);
    wait_for("a's muster", Duration::from_secs(120), &[&coord, &a], || {
        let (_, r) = http(portal, "GET", "/api/roster", None);
        r["nodes"].as_array().is_some_and(|ns| ns.iter().any(|n| n["id"] == "a" && n["state"] == "ready"))
    });
    let start = |body: Value| {
        let (st, r) = http(portal, "POST", "/api/pipeline", Some(body));
        assert_eq!(st, 200, "{r}");
    };
    start(json!({ "model": "tiny.gguf", "ctx": 64, "copies": 1, "stages": [{ "node": "coord", "layers": [0, 4] }] }));
    start(json!({ "model": "other.gguf", "ctx": 64, "copies": 1, "add": true, "stages": [{ "node": "a", "layers": [0, 4] }] }));
    wait_for("both models", Duration::from_secs(120), &[&coord, &a], || {
        let (_, o) = http(portal, "GET", "/api/overview", None);
        o["models"].as_array().is_some_and(|m| m.len() == 2 && m.iter().all(|x| x["state"] == "ready"))
    });
    // Each running model says how much memory it uses: the chat header's widget showed "NaN"
    // when the list left it out.
    let (_, o) = http(portal, "GET", "/api/overview", None);
    assert!(o["models"].as_array().unwrap().iter().all(|m| m["need_bytes"].as_u64().is_some_and(|b| b > 0)), "{o}");
    // The Swarm screen's memory bar counts every running model (it counted the first only), and
    // each model has a name for people and says what it can do (the chat's model, not the first).
    let sum: u64 = o["models"].as_array().unwrap().iter().map(|m| m["need_bytes"].as_u64().unwrap()).sum();
    assert_eq!(o["memory"]["used_bytes"].as_u64(), Some(sum), "{o}");
    assert!(o["models"].as_array().unwrap().iter().all(|m| m["display"].is_string() && m["uses_tools"].is_boolean() && m["can_skip_thinking"].is_boolean()), "{o}");
    // The swarm map describes each running model (it showed only the first): which device runs
    // which, and "if a leaves" answers for the model asked about.
    let (_, map) = http(portal, "GET", "/api/swarm/map", None);
    let on: Vec<(String, String)> = map["models"].as_array().unwrap().iter().map(|m| (m["name"].as_str().unwrap().to_string(), m["stages"].as_array().unwrap().iter().filter(|s| s["layers"][1].as_u64() > s["layers"][0].as_u64()).map(|s| s["node"].as_str().unwrap().to_string()).collect::<Vec<_>>().join(","))).collect();
    assert!(on.contains(&("tiny.gguf".into(), "coord".into())) && on.contains(&("other.gguf".into(), "a".into())), "{map}");
    assert_eq!(map["model"], map["models"][0], "older dashboards read `model`");
    let (_, imp) = http(portal, "GET", "/api/nodes/a/impact?model=other.gguf", None);
    assert_eq!((imp["model"]["name"].as_str(), imp["model"]["stage"]["layers"][1].as_u64()), (Some("other.gguf"), Some(4)), "{imp}");
    let (_, imp) = http(portal, "GET", "/api/nodes/a/impact?model=tiny.gguf", None);
    assert!(imp["model"]["name"] == "tiny.gguf" && imp["model"]["stage"].is_null(), "a is not part of tiny: {imp}");
    // Apps: both listed; "model" picks one (an unknown name: the first).
    let (_, m) = http(portal, "GET", "/v1/models", None);
    let mut ids: Vec<&str> = m["data"].as_array().unwrap().iter().map(|x| x["id"].as_str().unwrap()).collect();
    ids.sort();
    assert_eq!(ids, ["other", "tiny"], "{m}");
    for (asked, got) in [("other", "other"), ("OTHER.gguf", "other"), ("gpt-4", "tiny")] {
        let (st, r) = http(portal, "POST", "/v1/completions", Some(json!({ "model": asked, "prompt": "Hi", "max_tokens": 2 })));
        assert_eq!((st, r["model"].as_str()), (200, Some(got)), "{asked}: {r}");
    }
    // The group chat talks to "other"; that is also this person's choice now.
    assert_eq!(http(portal, "POST", "/api/chats/group/model", Some(json!({ "model": "nope" }))).0, 404);
    let (st, r) = http(portal, "POST", "/api/chats/group/model", Some(json!({ "model": "other" })));
    assert_eq!((st, r["model"].as_str()), (200, Some("other.gguf")), "{r}");
    assert_eq!(http(portal, "GET", "/api/chats/group", None).1["model"], "other.gguf");
    assert_eq!(http(portal, "GET", "/api/me", None).1["last_model"], "other.gguf");
    let (st, _, done) = chat_send(portal, "group", "Hello");
    assert!(st == 200 && done["error"].is_null(), "{done}");
    // Its model fails (a leaves): the chat says so instead of answering from tiny.
    let _ = a.0.kill();
    let _ = a.0.wait();
    wait_for("other to fail", Duration::from_secs(60), &[&coord], || {
        let (_, o) = http(portal, "GET", "/api/overview", None);
        o["models"].as_array().is_some_and(|m| m.iter().any(|x| x["name"] == "other.gguf" && x["state"] == "failed"))
    });
    // Health notices it, though it is not the first model.
    let (_, o) = http(portal, "GET", "/api/overview", None);
    assert_eq!((o["health"]["status"].as_str(), o["health"]["failed"]["name"].as_str()), (Some("problem"), Some("other.gguf")), "{o}");
    let (_, _, done) = chat_send(portal, "group", "Still there?");
    assert!(done["error"].as_str().is_some_and(|e| e.contains("failed")), "the chat's own model answers (or says why): {done}");
    // Back to tiny: it answers.
    assert_eq!(http(portal, "POST", "/api/chats/group/model", Some(json!({ "model": "tiny" }))).0, 200);
    let (st, _, done) = chat_send(portal, "group", "And now?");
    assert!(st == 200 && done["error"].is_null(), "{done}");
}

/// Auto: with a small model and a bigger one running, a quick question goes to the faster
/// (small) one and a demanding one to the more capable (bigger); the reply says which; apps
/// get the same with "model": "auto".
#[test]
fn auto_sends_each_question_to_the_model_that_suits_it() {
    let dir = std::env::temp_dir().join(format!("clamor-node-auto-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    if python_fixture(&dir).is_none() {
        return;
    }
    // A bigger model: three times the layers (more parameters, slower per word).
    let tools = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools");
    // Kept elsewhere and linked into the models folder (as other apps' models often are): its
    // size must be the file's, not the link's, or Auto would think it the smallest.
    std::fs::create_dir_all(dir.join("elsewhere")).unwrap();
    let ok = Command::new("python3").args([format!("{tools}/gen_tiny_llama.py"), dir.join("elsewhere/big.gguf").display().to_string(), "--layers".into(), "12".into(), "--bytes-vocab".into(), "--ctx".into(), "4096".into()]).output().is_ok_and(|o| o.status.success());
    assert!(ok, "big model");
    #[cfg(unix)]
    std::os::unix::fs::symlink(dir.join("elsewhere/big.gguf"), dir.join("big.gguf")).unwrap();
    #[cfg(not(unix))]
    std::fs::copy(dir.join("elsewhere/big.gguf"), dir.join("big.gguf")).unwrap();
    let models = dir.display().to_string();
    let (ctrl, portal, data) = (free_port(), free_port(), free_port_run(4));
    let (ctrl_s, portal_s, data_s) = (format!("127.0.0.1:{ctrl}"), format!("127.0.0.1:{portal}"), data.to_string());
    let coord = spawn(&dir, "coordinator", &["coordinator", "--swarm", "t", "--passphrase", "tiny-test-words", "--id", "coord", "--bind", &ctrl_s, "--portal", &portal_s, "--models", &models, "--cache-dir", &dir.join("c-cache").display().to_string(), "--data-port", &data_s, "--quick-bench", "--no-update-check", "--config-dir", &cfg_dir(&dir, "coordinator"), "--participation", "full", "--allow-battery"]);
    wait_for("the portal", Duration::from_secs(120), &[&coord], || TcpStream::connect(("127.0.0.1", portal)).is_ok());
    for (m, add) in [("tiny.gguf", false), ("big.gguf", true)] {
        let (st, r) = http(portal, "POST", "/api/pipeline", Some(json!({ "model": m, "ctx": 256, "add": add, "copies": 1, "stages": [{ "node": "coord", "layers": [0, if m == "big.gguf" { 12 } else { 4 }] }] })));
        assert_eq!(st, 200, "{r}");
    }
    wait_for("both models", Duration::from_secs(120), &[&coord], || {
        let (_, o) = http(portal, "GET", "/api/overview", None);
        o["models"].as_array().is_some_and(|m| m.len() == 2 && m.iter().all(|x| x["state"] == "ready"))
    });
    let (st, r) = http(portal, "POST", "/api/chats/group/model", Some(json!({ "model": "Auto" })));
    assert_eq!((st, r["model"].as_str()), (200, Some("auto")), "{r}");
    let (_, _, done) = chat_send(portal, "group", "hi there");
    assert_eq!(done["model"], "tiny.gguf", "a quick one: the faster model: {done}");
    let (_, _, done) = chat_send(portal, "group", "Explain why the sky is blue, step by step");
    assert_eq!(done["model"], "big.gguf", "a demanding one: the more capable model: {done}");
    for (q, want) in [("hello", "tiny"), ("Write a Python function that sorts a list", "big")] {
        let (st, r) = http(portal, "POST", "/v1/chat/completions", Some(json!({ "model": "auto", "max_tokens": 2, "messages": [{ "role": "user", "content": q }] })));
        assert_eq!((st, r["model"].as_str()), (200, Some(want)), "{q}: {r}");
    }
}

/// Reasoning effort reaches the template in its own words (here Qwen4's: xhigh, high, low, off),
/// from the API's `reasoning_effort` and from a person's choice; never together with thinking off
/// (Qwen4's template refuses that). The template writes the effort into the prompt, so the
/// prompt's length (one token per byte) shows which word it got.
#[test]
fn reasoning_effort_reaches_the_template() {
    let dir = std::env::temp_dir().join(format!("clamor-node-effort-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let tools = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools");
    let template = dir.join("template.jinja");
    std::fs::write(&template, "{%- set reasoning_effort = reasoning_effort | default(none) -%}\
        {%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}{{ raise_exception('bad effort') }}{%- endif -%}\
        {%- if enable_thinking is defined and enable_thinking is false and reasoning_effort is not none -%}{{ raise_exception('conflicting thinking settings') }}{%- endif -%}\
        [{{ reasoning_effort or '' }}]{% for m in messages %}{{ m.content }}{% endfor %}").unwrap();
    let ok = Command::new("python3").args([format!("{tools}/gen_tiny_llama.py"), dir.join("think.gguf").display().to_string(), "--layers".into(), "2".into(), "--bytes-vocab".into(), "--ctx".into(), "4096".into(), "--template".into(), template.display().to_string()]).output().is_ok_and(|o| o.status.success());
    if !ok {
        assert_ne!(std::env::var("CLAMOR_REQUIRE_PY").as_deref(), Ok("1"), "python3 with numpy+gguf is required (CLAMOR_REQUIRE_PY=1)");
        return;
    }
    let models = dir.display().to_string();
    let (ctrl, portal, data) = (free_port(), free_port(), free_port_run(4));
    let (ctrl_s, portal_s, data_s) = (format!("127.0.0.1:{ctrl}"), format!("127.0.0.1:{portal}"), data.to_string());
    let coord = spawn(&dir, "coordinator", &["coordinator", "--swarm", "t", "--passphrase", "tiny-test-words", "--id", "coord", "--bind", &ctrl_s, "--portal", &portal_s, "--models", &models, "--data-port", &data_s, "--quick-bench", "--no-update-check", "--config-dir", &cfg_dir(&dir, "coordinator"), "--participation", "full", "--allow-battery"]);
    wait_for("the portal", Duration::from_secs(120), &[&coord], || TcpStream::connect(("127.0.0.1", portal)).is_ok());
    let (st, r) = http(portal, "POST", "/api/pipeline", Some(json!({ "model": "think.gguf", "ctx": 256, "copies": 1, "stages": [{ "node": "coord", "layers": [0, 2] }] })));
    assert_eq!(st, 200, "{r}");
    wait_for("the model", Duration::from_secs(120), &[&coord], || http(portal, "GET", "/api/overview", None).1["model"]["state"] == "ready");
    let (_, o) = http(portal, "GET", "/api/overview", None);
    assert_eq!((o["model"]["has_effort"].as_bool(), o["model"]["thinks"].as_bool()), (Some(true), Some(true)), "{o}");
    // "[" + effort + "]" + "hi": the prompt's length says which word the template got.
    let prompt_len = |effort: Option<&str>| {
        let mut body = json!({ "model": "think.gguf", "max_tokens": 1, "messages": [{ "role": "user", "content": "hi" }] });
        if let Some(e) = effort {
            body["reasoning_effort"] = json!(e);
        }
        let (st, r) = http(portal, "POST", "/v1/chat/completions", Some(body));
        (st == 200).then(|| r["usage"]["prompt_tokens"].as_u64().unwrap() as usize - "[]hi".len())
    };
    assert_eq!(prompt_len(None), Some(0), "unset: the template's default");
    assert_eq!(prompt_len(Some("low")), Some("low".len()));
    assert_eq!(prompt_len(Some("medium")), Some("high".len()), "Qwen4 has no medium: its high is the middle");
    assert_eq!(prompt_len(Some("high")), Some("xhigh".len()));
    assert_eq!(prompt_len(Some("xhigh")), Some("xhigh".len()), "the model's own word");
    assert_eq!(prompt_len(Some("none")), Some(0), "none: thinking off, no effort");
    assert_eq!(prompt_len(Some("sideways")), None, "refused");
    // A person's choice, for their chats; with thinking off, no effort (or the template refuses).
    assert_eq!(http(portal, "POST", "/api/me/prefs", Some(json!({ "effort": "sideways" }))).0, 400);
    for prefs in [json!({ "effort": "low" }), json!({ "effort": "high", "thinking": false }), json!({ "effort": "", "thinking": true })] {
        assert_eq!(http(portal, "POST", "/api/me/prefs", Some(prefs.clone())).0, 200);
        let (st, _, done) = chat_send(portal, "group", "hi");
        assert_eq!(st, 200);
        assert!(done["error"].is_null(), "{prefs}: {done}");
    }
    assert_eq!(http(portal, "GET", "/api/me", None).1["effort"], Value::Null, "\"\" goes back to the model's default");
    http(portal, "POST", "/api/me/prefs", Some(json!({ "effort": "medium" })));
    assert_eq!(http(portal, "GET", "/api/me", None).1["effort"], "medium");
}

/// Qwen3.5 (gated delta nets + gated attention) split between the coordinator and a member: the
/// ring writes numpy's greedy reply word for word, every time (each request starts from an empty
/// recurrent state), and planner-chosen layouts work too.
#[test]
fn a_qwen35_model_runs_split_across_devices() {
    let dir = std::env::temp_dir().join(format!("clamor-node-qwen35-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let tools = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools");
    let model = dir.join("q35.gguf").display().to_string();
    let py = |args: Vec<String>| Command::new("python3").args(&args).output().map(|o| o.status.success()).unwrap_or(false);
    let ok = py(vec![format!("{tools}/gen_tiny_llama.py"), model.clone(), "--layers".into(), "8".into(), "--arch".into(), "qwen35".into(), "--bytes-vocab".into(), "--ctx".into(), "4096".into()])
        && py(vec![format!("{tools}/ref_forward.py"), model.clone(), dir.join("ref.npz").display().to_string(), "--tokens".into(), PROMPT.map(|t| t.to_string()).join(","), "--generate".into(), N_GEN.to_string(), "--raw".into(), dir.join("ref").display().to_string()]);
    if !ok {
        assert!(std::env::var("CLAMOR_REQUIRE_PY").as_deref() != Ok("1"), "python3 with numpy+gguf is required");
        return;
    }
    let greedy: Vec<u32> = std::fs::read_to_string(dir.join("ref/generated.txt")).unwrap().split(',').map(|t| t.parse().unwrap()).collect();
    let models = dir.display().to_string();
    let (ctrl, portal, data) = (free_port(), free_port(), free_port_run(4));
    let (ctrl_s, portal_s, data_s) = (format!("127.0.0.1:{ctrl}"), format!("127.0.0.1:{portal}"), data.to_string());
    let coord = spawn(&dir, "coordinator", &["coordinator", "--swarm", "t", "--passphrase", "tiny-test-words", "--id", "coord", "--bind", &ctrl_s, "--portal", &portal_s, "--models", &models, "--data-port", &data_s, "--quick-bench", "--no-update-check", "--config-dir", &cfg_dir(&dir, "coordinator"), "--participation", "full", "--allow-battery"]);
    wait_for("the portal", Duration::from_secs(120), &[&coord], || TcpStream::connect(("127.0.0.1", portal)).is_ok());
    let a = spawn(&dir, "a", &["join", &ctrl_s, "--passphrase", "tiny-test-words", "--id", "a", "--models", &models, "--no-update-check", "--config-dir", &cfg_dir(&dir, "a"), "--participation", "full", "--allow-battery"]);
    let all = [&coord, &a];
    wait_for("a's muster", Duration::from_secs(120), &all, || {
        let (_, r) = http(portal, "GET", "/api/roster", None);
        r["nodes"].as_array().is_some_and(|ns| ns.iter().any(|n| n["id"] == "a" && n["state"] == "ready"))
    });
    let start = |body: Value| {
        let (st, r) = http(portal, "POST", "/api/pipeline", Some(body));
        assert_eq!(st, 200, "{r}");
        wait_for("the model", Duration::from_secs(180), &all, || {
            let (_, r) = http(portal, "GET", "/api/pipeline", None);
            assert!(r["failure"].is_null(), "pipeline failed: {r}");
            r["ready"] == true
        });
    };
    let generate = || {
        let (st, r) = http(portal, "POST", "/api/generate", Some(json!({ "tokens": PROMPT, "max_new": N_GEN })));
        assert_eq!(st, 200, "{r}");
        r["tokens"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect::<Vec<u32>>()
    };
    // Split just before an attention layer (3) and after it: delta nets on both devices.
    start(json!({ "model": "q35.gguf", "ctx": 64, "stages": [{ "node": "coord", "layers": [0, 3] }, { "node": "a", "layers": [3, 8] }] }));
    assert_eq!(generate(), greedy, "split 0..3 | 3..8");
    assert_eq!(generate(), greedy, "a second request starts from an empty state");
    // The planner's own layout (it must count the model's 8 layers, not the MTP block).
    start(json!({ "model": "q35.gguf", "ctx": 256 }));
    let (_, p) = http(portal, "GET", "/api/pipeline", None);
    assert_eq!(p["pipeline"]["n_layer"], 8, "{p}");
    assert_eq!(generate(), greedy, "planned layout");
}

/// Gemma 4 shaped like E2B: the head computes every layer's per-layer embedding and they travel
/// with the hidden state across the network; the last layers read earlier layers' caches, so the
/// planner keeps those together. Split by hand and as planned, the ring writes numpy's greedy reply.
/// (Seed 6: every greedy choice wins by at least 0.35, so the activations' 16-bit rounding on the
/// network cannot flip one; the default seed has a 0.02 call.)
#[test]
fn a_gemma4_model_runs_split_across_devices() {
    let dir = std::env::temp_dir().join(format!("clamor-node-gemma4-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let tools = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools");
    let model = dir.join("g4.gguf").display().to_string();
    let py = |args: Vec<String>| Command::new("python3").args(&args).output().map(|o| o.status.success()).unwrap_or(false);
    let ok = py(vec![format!("{tools}/gen_tiny_llama.py"), model.clone(), "--layers".into(), "6".into(), "--arch".into(), "gemma4".into(), "--bytes-vocab".into(), "--ctx".into(), "4096".into(), "--seed".into(), "6".into()])
        && py(vec![format!("{tools}/ref_forward.py"), model.clone(), dir.join("ref.npz").display().to_string(), "--tokens".into(), PROMPT.map(|t| t.to_string()).join(","), "--generate".into(), N_GEN.to_string(), "--raw".into(), dir.join("ref").display().to_string()]);
    if !ok {
        assert!(std::env::var("CLAMOR_REQUIRE_PY").as_deref() != Ok("1"), "python3 with numpy+gguf is required");
        return;
    }
    let greedy: Vec<u32> = std::fs::read_to_string(dir.join("ref/generated.txt")).unwrap().split(',').map(|t| t.parse().unwrap()).collect();
    let models = dir.display().to_string();
    let (ctrl, portal, data) = (free_port(), free_port(), free_port_run(4));
    let (ctrl_s, portal_s, data_s) = (format!("127.0.0.1:{ctrl}"), format!("127.0.0.1:{portal}"), data.to_string());
    let coord = spawn(&dir, "coordinator", &["coordinator", "--swarm", "t", "--passphrase", "tiny-test-words", "--id", "coord", "--bind", &ctrl_s, "--portal", &portal_s, "--models", &models, "--data-port", &data_s, "--quick-bench", "--no-update-check", "--config-dir", &cfg_dir(&dir, "coordinator"), "--participation", "full", "--allow-battery"]);
    wait_for("the portal", Duration::from_secs(120), &[&coord], || TcpStream::connect(("127.0.0.1", portal)).is_ok());
    let a = spawn(&dir, "a", &["join", &ctrl_s, "--passphrase", "tiny-test-words", "--id", "a", "--models", &models, "--no-update-check", "--config-dir", &cfg_dir(&dir, "a"), "--participation", "full", "--allow-battery"]);
    let all = [&coord, &a];
    wait_for("a's muster", Duration::from_secs(120), &all, || {
        let (_, r) = http(portal, "GET", "/api/roster", None);
        r["nodes"].as_array().is_some_and(|ns| ns.iter().any(|n| n["id"] == "a" && n["state"] == "ready"))
    });
    let start = |body: Value| {
        let (st, r) = http(portal, "POST", "/api/pipeline", Some(body));
        assert_eq!(st, 200, "{r}");
        wait_for("the model", Duration::from_secs(180), &all, || {
            let (_, r) = http(portal, "GET", "/api/pipeline", None);
            assert!(r["failure"].is_null(), "pipeline failed: {r}");
            r["ready"] == true
        });
    };
    let generate = || {
        let (st, r) = http(portal, "POST", "/api/generate", Some(json!({ "tokens": PROMPT, "max_new": N_GEN })));
        assert_eq!(st, 200, "{r}");
        r["tokens"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect::<Vec<u32>>()
    };
    // The member holds layers 2..6: the two that read other layers' caches and those layers.
    start(json!({ "model": "g4.gguf", "ctx": 64, "stages": [{ "node": "coord", "layers": [0, 2] }, { "node": "a", "layers": [2, 6] }] }));
    assert_eq!(generate(), greedy, "split 0..2 | 2..6");
    // The planner's layout (here an embedding-only head: the per-layer embeddings cross the network).
    start(json!({ "model": "g4.gguf", "ctx": 256 }));
    let (_, p) = http(portal, "GET", "/api/pipeline", None);
    assert_eq!(generate(), greedy, "planned layout {}", p["pipeline"]["stages"]);
}

/// Qwen4 (qwen4exp): four parallel streams cross the network, and the coordinator reads the n-gram
/// table rows from its model file and sends them on to the member that runs the n-gram layer.
/// Split by hand (the n-gram layer first on the member) and as planned, the ring writes numpy's
/// greedy reply. (Seed 3: every greedy choice wins by at least 0.4, so the activations' 16-bit
/// rounding on the network cannot flip one.)
#[test]
fn a_qwen4_model_runs_split_across_devices() {
    let dir = std::env::temp_dir().join(format!("clamor-node-qwen4-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let tools = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools");
    let model = dir.join("q4.gguf").display().to_string();
    let py = |args: Vec<String>| Command::new("python3").args(&args).output().map(|o| o.status.success()).unwrap_or(false);
    let ok = py(vec![format!("{tools}/gen_tiny_llama.py"), model.clone(), "--layers".into(), "4".into(), "--arch".into(), "qwen4exp".into(), "--bytes-vocab".into(), "--ctx".into(), "4096".into(), "--seed".into(), "3".into()])
        && py(vec![format!("{tools}/ref_forward.py"), model.clone(), dir.join("ref.npz").display().to_string(), "--tokens".into(), PROMPT.map(|t| t.to_string()).join(","), "--generate".into(), N_GEN.to_string(), "--raw".into(), dir.join("ref").display().to_string()]);
    if !ok {
        assert!(std::env::var("CLAMOR_REQUIRE_PY").as_deref() != Ok("1"), "python3 with numpy+gguf is required");
        return;
    }
    let greedy: Vec<u32> = std::fs::read_to_string(dir.join("ref/generated.txt")).unwrap().split(',').map(|t| t.parse().unwrap()).collect();
    let models = dir.display().to_string();
    let (ctrl, portal, data) = (free_port(), free_port(), free_port_run(4));
    let (ctrl_s, portal_s, data_s) = (format!("127.0.0.1:{ctrl}"), format!("127.0.0.1:{portal}"), data.to_string());
    let coord = spawn(&dir, "coordinator", &["coordinator", "--swarm", "t", "--passphrase", "tiny-test-words", "--id", "coord", "--bind", &ctrl_s, "--portal", &portal_s, "--models", &models, "--data-port", &data_s, "--quick-bench", "--no-update-check", "--config-dir", &cfg_dir(&dir, "coordinator"), "--participation", "full", "--allow-battery"]);
    wait_for("the portal", Duration::from_secs(120), &[&coord], || TcpStream::connect(("127.0.0.1", portal)).is_ok());
    let a = spawn(&dir, "a", &["join", &ctrl_s, "--passphrase", "tiny-test-words", "--id", "a", "--models", &models, "--no-update-check", "--config-dir", &cfg_dir(&dir, "a"), "--participation", "full", "--allow-battery"]);
    let all = [&coord, &a];
    wait_for("a's muster", Duration::from_secs(120), &all, || {
        let (_, r) = http(portal, "GET", "/api/roster", None);
        r["nodes"].as_array().is_some_and(|ns| ns.iter().any(|n| n["id"] == "a" && n["state"] == "ready"))
    });
    let start = |body: Value| {
        let (st, r) = http(portal, "POST", "/api/pipeline", Some(body));
        assert_eq!(st, 200, "{r}");
        wait_for("the model", Duration::from_secs(180), &all, || {
            let (_, r) = http(portal, "GET", "/api/pipeline", None);
            assert!(r["failure"].is_null(), "pipeline failed: {r}");
            r["ready"] == true
        });
    };
    let generate = || {
        let (st, r) = http(portal, "POST", "/api/generate", Some(json!({ "tokens": PROMPT, "max_new": N_GEN })));
        assert_eq!(st, 200, "{r}");
        r["tokens"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect::<Vec<u32>>()
    };
    // The member holds layers 1..4: the n-gram layer gets its table rows over the network.
    start(json!({ "model": "q4.gguf", "ctx": 64, "stages": [{ "node": "coord", "layers": [0, 1] }, { "node": "a", "layers": [1, 4] }] }));
    assert_eq!(generate(), greedy, "split 0..1 | 1..4");
    // The planner's layout.
    start(json!({ "model": "q4.gguf", "ctx": 256 }));
    let (_, p) = http(portal, "GET", "/api/pipeline", None);
    assert_eq!(generate(), greedy, "planned layout {}", p["pipeline"]["stages"]);
}

/// A mixture-of-experts model (qwen3moe) split between the coordinator and a member: every
/// layer's experts stay with its stage, and the ring writes numpy's greedy reply word for word.
#[test]
fn a_mixture_of_experts_model_runs_split_across_devices() {
    let dir = std::env::temp_dir().join(format!("clamor-node-moe-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let tools = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools");
    let model = dir.join("moe.gguf").display().to_string();
    let py = |args: Vec<String>| Command::new("python3").args(&args).output().map(|o| o.status.success()).unwrap_or(false);
    let ok = py(vec![format!("{tools}/gen_tiny_llama.py"), model.clone(), "--layers".into(), "4".into(), "--arch".into(), "qwen3moe".into(), "--bytes-vocab".into(), "--ctx".into(), "4096".into()])
        && py(vec![format!("{tools}/ref_forward.py"), model.clone(), dir.join("ref.npz").display().to_string(), "--tokens".into(), PROMPT.map(|t| t.to_string()).join(","), "--generate".into(), N_GEN.to_string(), "--raw".into(), dir.join("ref").display().to_string()]);
    if !ok {
        assert!(std::env::var("CLAMOR_REQUIRE_PY").as_deref() != Ok("1"), "python3 with numpy+gguf is required");
        return;
    }
    let greedy: Vec<u32> = std::fs::read_to_string(dir.join("ref/generated.txt")).unwrap().split(',').map(|t| t.parse().unwrap()).collect();
    let models = dir.display().to_string();
    let (ctrl, portal, data) = (free_port(), free_port(), free_port_run(4));
    let (ctrl_s, portal_s, data_s) = (format!("127.0.0.1:{ctrl}"), format!("127.0.0.1:{portal}"), data.to_string());
    let coord = spawn(&dir, "coordinator", &["coordinator", "--swarm", "t", "--passphrase", "tiny-test-words", "--id", "coord", "--bind", &ctrl_s, "--portal", &portal_s, "--models", &models, "--data-port", &data_s, "--quick-bench", "--no-update-check", "--config-dir", &cfg_dir(&dir, "coordinator"), "--participation", "full", "--allow-battery"]);
    wait_for("the portal", Duration::from_secs(120), &[&coord], || TcpStream::connect(("127.0.0.1", portal)).is_ok());
    let a = spawn(&dir, "a", &["join", &ctrl_s, "--passphrase", "tiny-test-words", "--id", "a", "--models", &models, "--no-update-check", "--config-dir", &cfg_dir(&dir, "a"), "--participation", "full", "--allow-battery"]);
    let all = [&coord, &a];
    wait_for("a's muster", Duration::from_secs(120), &all, || {
        let (_, r) = http(portal, "GET", "/api/roster", None);
        r["nodes"].as_array().is_some_and(|ns| ns.iter().any(|n| n["id"] == "a" && n["state"] == "ready"))
    });
    let (st, r) = http(portal, "POST", "/api/pipeline", Some(json!({ "model": "moe.gguf", "ctx": 64, "stages": [{ "node": "coord", "layers": [0, 2] }, { "node": "a", "layers": [2, 4] }] })));
    assert_eq!(st, 200, "{r}");
    wait_for("the model", Duration::from_secs(180), &all, || {
        let (_, r) = http(portal, "GET", "/api/pipeline", None);
        assert!(r["failure"].is_null(), "pipeline failed: {r}");
        r["ready"] == true
    });
    let (st, r) = http(portal, "POST", "/api/generate", Some(json!({ "tokens": PROMPT, "max_new": N_GEN })));
    assert_eq!(st, 200, "{r}");
    let got: Vec<u32> = r["tokens"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect();
    assert_eq!(got, greedy, "split 0..2 | 2..4");
}

/// Speculative decoding in a swarm: starting a model split across two devices, the coordinator
/// finds a small model with the same words in its folder and its head guesses with it; the
/// member at the end of the ring checks the guesses; the reply is the same with it on or off
/// (these test models compute exactly), and its guesses are counted.
#[test]
fn a_draft_model_speeds_up_a_split_model() {
    let dir = std::env::temp_dir().join(format!("clamor-node-draft-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    if python_fixture(&dir).is_none() {
        return;
    }
    let tools = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools");
    let make = |name: &str, layers: &str| {
        let ok = Command::new("python3").args([format!("{tools}/gen_tiny_llama.py"), dir.join(name).display().to_string(), "--layers".into(), layers.into(), "--bytes-vocab".into(), "--ctx".into(), "4096".into()]).output().is_ok_and(|o| o.status.success());
        assert!(ok, "{name}");
    };
    make("big.gguf", "12");
    make("draft.gguf", "1");
    let models = dir.display().to_string();
    let (ctrl, portal, data) = (free_port(), free_port(), free_port_run(4));
    let (ctrl_s, portal_s, data_s) = (format!("127.0.0.1:{ctrl}"), format!("127.0.0.1:{portal}"), data.to_string());
    let coord = spawn(&dir, "coordinator", &["coordinator", "--swarm", "t", "--passphrase", "tiny-test-words", "--id", "coord", "--bind", &ctrl_s, "--portal", &portal_s, "--models", &models, "--cache-dir", &dir.join("c-cache").display().to_string(), "--data-port", &data_s, "--quick-bench", "--no-update-check", "--config-dir", &cfg_dir(&dir, "coordinator"), "--participation", "full", "--allow-battery"]);
    wait_for("the portal", Duration::from_secs(120), &[&coord], || TcpStream::connect(("127.0.0.1", portal)).is_ok());
    let a = spawn(&dir, "a", &["join", &ctrl_s, "--passphrase", "tiny-test-words", "--id", "a", "--models", &models, "--cache-dir", &dir.join("a-cache").display().to_string(), "--no-update-check", "--config-dir", &cfg_dir(&dir, "a"), "--participation", "full", "--allow-battery"]);
    wait_for("a's muster", Duration::from_secs(120), &[&coord, &a], || {
        let (_, r) = http(portal, "GET", "/api/roster", None);
        r["nodes"].as_array().is_some_and(|ns| ns.iter().any(|n| n["id"] == "a" && n["state"] == "ready"))
    });
    let (st, r) = http(portal, "POST", "/api/pipeline", Some(json!({ "model": "big.gguf", "ctx": 256, "copies": 1, "stages": [{ "node": "coord", "layers": [0, 6] }, { "node": "a", "layers": [6, 12] }] })));
    assert_eq!(st, 200, "{r}");
    assert_eq!(r["pipeline"]["draft_model"], "draft.gguf", "the small model with the same words: {r}");
    wait_for("the model", Duration::from_secs(120), &[&coord, &a], || http(portal, "GET", "/api/pipeline", None).1["ready"] == true);
    let reply = || {
        let (st, r) = http(portal, "POST", "/api/generate", Some(json!({ "tokens": PROMPT, "max_new": 60 })));
        assert_eq!(st, 200, "{r}");
        r["tokens"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap()).collect::<Vec<u64>>()
    };
    let with_draft = reply();
    let (_, o) = http(portal, "GET", "/api/overview", None);
    assert!(o["model"]["draft"]["guessed"].as_u64().is_some_and(|g| g > 0), "it guessed: {o}");
    assert_eq!(http(portal, "POST", "/api/pipeline/draft", Some(json!({ "on": false }))).0, 200);
    assert_eq!(reply(), with_draft, "the same reply without the draft");
}

/// An embedding model (EmbeddingGemma's shape: attention both ways, mean pooling, start and end
/// tokens) split across two devices answers /v1/embeddings with numpy's vectors, shortens them
/// when asked, and is never used for chat.
#[test]
fn an_embedding_model_answers_v1_embeddings() {
    let dir = std::env::temp_dir().join(format!("clamor-node-embed-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let tools = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools");
    let model = dir.join("emb.gguf").display().to_string();
    let texts = ["hello world", "a cat sat on the mat"];
    // Byte vocabulary: byte b is token b; 256 starts a text and 258 ends it.
    let ids = |t: &str| std::iter::once(256u32).chain(t.bytes().map(u32::from)).chain(std::iter::once(258)).collect::<Vec<u32>>();
    let py = |args: Vec<String>| Command::new("python3").args(&args).output().map(|o| o.status.success()).unwrap_or(false);
    let mut ok = py(vec![format!("{tools}/gen_tiny_llama.py"), model.clone(), "--layers".into(), "8".into(), "--arch".into(), "gemma3".into(), "--embed".into(), "--bytes-vocab".into(), "--ctx".into(), "64".into()]);
    for (i, t) in texts.iter().enumerate() {
        ok = ok && py(vec![format!("{tools}/ref_forward.py"), model.clone(), dir.join(format!("r{i}.npz")).display().to_string(), "--tokens".into(), ids(t).iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","), "--raw".into(), dir.join(format!("ref{i}")).display().to_string()]);
    }
    if !ok {
        assert!(std::env::var("CLAMOR_REQUIRE_PY").as_deref() != Ok("1"), "python3 with numpy+gguf is required");
        return;
    }
    let want: Vec<Vec<f32>> = (0..texts.len()).map(|i| std::fs::read(dir.join(format!("ref{i}/logits.f32"))).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()).collect();
    let models = dir.display().to_string();
    let (ctrl, portal, data) = (free_port(), free_port(), free_port_run(4));
    let (ctrl_s, portal_s, data_s) = (format!("127.0.0.1:{ctrl}"), format!("127.0.0.1:{portal}"), data.to_string());
    let coord = spawn(&dir, "coordinator", &["coordinator", "--swarm", "t", "--passphrase", "tiny-test-words", "--id", "coord", "--bind", &ctrl_s, "--portal", &portal_s, "--models", &models, "--data-port", &data_s, "--quick-bench", "--no-update-check", "--config-dir", &cfg_dir(&dir, "coordinator"), "--participation", "full", "--allow-battery"]);
    wait_for("the portal", Duration::from_secs(120), &[&coord], || TcpStream::connect(("127.0.0.1", portal)).is_ok());
    let a = spawn(&dir, "a", &["join", &ctrl_s, "--passphrase", "tiny-test-words", "--id", "a", "--models", &models, "--no-update-check", "--config-dir", &cfg_dir(&dir, "a"), "--participation", "full", "--allow-battery"]);
    let all = [&coord, &a];
    wait_for("a's muster", Duration::from_secs(120), &all, || {
        let (_, r) = http(portal, "GET", "/api/roster", None);
        r["nodes"].as_array().is_some_and(|ns| ns.iter().any(|n| n["id"] == "a" && n["state"] == "ready"))
    });
    // Nothing runs yet: a clear answer, not a hang.
    let (st, r) = http(portal, "POST", "/v1/embeddings", Some(json!({ "input": "x" })));
    assert_eq!(st, 503, "{r}");
    let (st, r) = http(portal, "POST", "/api/pipeline", Some(json!({ "model": "emb.gguf", "ctx": 64, "stages": [{ "node": "coord", "layers": [0, 3] }, { "node": "a", "layers": [3, 8] }] })));
    assert_eq!(st, 200, "{r}");
    wait_for("the model", Duration::from_secs(180), &all, || {
        let (_, r) = http(portal, "GET", "/api/pipeline", None);
        assert!(r["failure"].is_null(), "pipeline failed: {r}");
        r["ready"] == true
    });
    let (st, r) = http(portal, "POST", "/v1/embeddings", Some(json!({ "model": "emb", "input": texts })));
    assert_eq!(st, 200, "{r}");
    assert_eq!(r["model"], "emb");
    assert_eq!(r["usage"]["prompt_tokens"], texts.iter().map(|t| ids(t).len()).sum::<usize>(), "start and end tokens counted");
    for (i, w) in want.iter().enumerate() {
        assert_eq!(r["data"][i]["index"], i);
        let got: Vec<f32> = r["data"][i]["embedding"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect();
        let err = got.iter().zip(w).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(got.len() == w.len() && err < 2e-3, "text {i}: err {err}");
    }
    // Shorter vectors, still length 1; base64 is 4 bytes per number.
    let (_, r) = http(portal, "POST", "/v1/embeddings", Some(json!({ "input": "hello world", "dimensions": 16 })));
    let short: Vec<f64> = r["data"][0]["embedding"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
    assert_eq!(short.len(), 16);
    assert!((short.iter().map(|x| x * x).sum::<f64>() - 1.0).abs() < 1e-4);
    let (_, r) = http(portal, "POST", "/v1/embeddings", Some(json!({ "input": ["hello world"], "encoding_format": "base64" })));
    assert_eq!(r["data"][0]["embedding"].as_str().unwrap().len(), (64 * 4usize).div_ceil(3) * 4);
    // Token ids from another model's tokenizer are refused with a hint.
    let (st, r) = http(portal, "POST", "/v1/embeddings", Some(json!({ "input": [[1, 2, 3]] })));
    assert_eq!(st, 400, "{r}");
    // It cannot write: chats are refused, not answered with garbage.
    let (st, r) = http(portal, "POST", "/v1/chat/completions", Some(json!({ "model": "emb", "messages": [{ "role": "user", "content": "hi" }] })));
    assert_eq!(st, 400, "{r}");
    assert!(r["error"]["message"].as_str().unwrap().contains("embedding model"), "{r}");
    let (_, o) = http(portal, "GET", "/api/overview", None);
    assert_eq!(o["models"][0]["embedding"], true, "{o}");
    let (st, r) = http(portal, "POST", "/api/chats/group/model", Some(json!({ "model": "emb" })));
    assert_eq!(st, 400, "a chat cannot pick it: {r}");
}

/// A document far longer than the chat model's context: alone it cannot be answered; with an
/// embedding model running beside it, the parts that match the question are kept, the reply is
/// written, and it says what was read.
#[test]
fn long_documents_are_searched_with_an_embedding_model() {
    let dir = std::env::temp_dir().join(format!("clamor-node-docsearch-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let tools = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools");
    let template = dir.join("template.jinja");
    std::fs::write(&template, "{% for m in messages %}{{ m.content }}{% endfor %}").unwrap();
    let py = |args: Vec<String>| Command::new("python3").args(&args).output().map(|o| o.status.success()).unwrap_or(false);
    let ok = py(vec![format!("{tools}/gen_tiny_llama.py"), dir.join("chat.gguf").display().to_string(), "--layers".into(), "2".into(), "--bytes-vocab".into(), "--ctx".into(), "4096".into(), "--template".into(), template.display().to_string()])
        && py(vec![format!("{tools}/gen_tiny_llama.py"), dir.join("emb.gguf").display().to_string(), "--layers".into(), "2".into(), "--arch".into(), "gemma3".into(), "--embed".into(), "--bytes-vocab".into(), "--ctx".into(), "4096".into()]);
    if !ok {
        assert_ne!(std::env::var("CLAMOR_REQUIRE_PY").as_deref(), Ok("1"), "python3 with numpy+gguf is required (CLAMOR_REQUIRE_PY=1)");
        return;
    }
    let models = dir.display().to_string();
    let (ctrl, portal, data) = (free_port(), free_port(), free_port_run(8));
    let (ctrl_s, portal_s, data_s) = (format!("127.0.0.1:{ctrl}"), format!("127.0.0.1:{portal}"), data.to_string());
    let coord = spawn(&dir, "coordinator", &["coordinator", "--swarm", "t", "--passphrase", "tiny-test-words", "--id", "coord", "--bind", &ctrl_s, "--portal", &portal_s, "--models", &models, "--data-port", &data_s, "--quick-bench", "--no-update-check", "--config-dir", &cfg_dir(&dir, "coordinator"), "--participation", "full", "--allow-battery"]);
    wait_for("the portal", Duration::from_secs(120), &[&coord], || TcpStream::connect(("127.0.0.1", portal)).is_ok());
    wait_for("the coordinator's muster", Duration::from_secs(120), &[&coord], || {
        let (_, r) = http(portal, "GET", "/api/roster", None);
        r["nodes"].as_array().is_some_and(|ns| ns.iter().any(|n| n["id"] == "coord" && n["state"] == "ready"))
    });
    let start = |body: Value| {
        let (st, r) = http(portal, "POST", "/api/pipeline", Some(body));
        assert_eq!(st, 200, "{r}");
        wait_for("the models", Duration::from_secs(180), &[&coord], || {
            let (_, o) = http(portal, "GET", "/api/overview", None);
            o["models"].as_array().is_some_and(|ms| !ms.is_empty() && ms.iter().all(|m| m["state"] == "ready"))
        });
    };
    start(json!({ "model": "chat.gguf", "ctx": 4096 }));
    // About 9000 bytes (one token each): more than twice the chat model's room for a prompt.
    let doc: String = (0..150).map(|i| format!("Line {i}: the quick brown fox jumps over the lazy dog.\n")).collect();
    let message = format!("Which line mentions line 42?\n\n--- file: notes.txt ---\n{}\n--- end of notes.txt ---", doc.trim_end());
    let (_, c) = http(portal, "POST", "/api/chats", None);
    let chat = c["id"].as_str().unwrap().to_string();
    let (st, _, done) = chat_send(portal, &chat, &message);
    assert_eq!(st, 200);
    assert!(done["error"].as_str().is_some_and(|e| e.contains("longer than")), "without an embedding model it cannot fit: {done}");
    start(json!({ "model": "emb.gguf", "ctx": 2048, "add": true }));
    let (_, c) = http(portal, "POST", "/api/chats", None);
    let chat = c["id"].as_str().unwrap().to_string();
    let (st, lines, done) = chat_send(portal, &chat, &message);
    assert_eq!(st, 200, "{lines:?}");
    assert!(done["error"].is_null(), "{done}");
    let read = done["read"].as_str().unwrap_or_else(|| panic!("no note of what was read: {done}"));
    assert!(read.starts_with("Read ") && read.ends_with(" parts of notes.txt"), "{read}");
    // While reading, the reply says so (the stream starts before the document is read).
    assert!(lines.iter().any(|l| l["status"].as_str().is_some_and(|s| s.starts_with("Reading notes.txt: "))), "{lines:?}");
    // Read ahead when attached: a second document starts being read before any question.
    let other: String = (0..120).map(|i| format!("Entry {i}: a different text about birds and boats.\n")).collect();
    let (st, r) = http(portal, "POST", "/api/docsearch/read", Some(json!({ "text": other.trim_end() })));
    assert_eq!(st, 200, "{r}");
    assert!(r["pieces"].as_u64().is_some_and(|n| n > 1), "{r}");
    let (_, r) = http(portal, "POST", "/api/docsearch/read", Some(json!({ "text": "short" })));
    assert_eq!(r["pieces"], 0, "short documents fit whole: {r}");
    let (_, c) = http(portal, "POST", "/api/chats", None);
    let chat2 = c["id"].as_str().unwrap().to_string();
    let (_, _, done2) = chat_send(portal, &chat2, &format!("Boats?\n\n--- file: birds.txt ---\n{}\n--- end of birds.txt ---", other.trim_end()));
    assert!(done2["error"].is_null() && done2["read"].as_str().is_some_and(|r| r.ends_with("parts of birds.txt")), "{done2}");
    // The conversation keeps the whole document (only the model's prompt was shortened).
    let (_, g) = http(portal, "GET", &format!("/api/chats/{chat}"), None);
    assert_eq!(g["messages"][0]["content"].as_str(), Some(message.as_str()));
    assert_eq!(g["messages"][1]["read"].as_str(), Some(read));
}

/// HTTP with a raw body (a picture), returning the raw reply body.
fn http_binary(port: u16, method: &str, path: &str, body: &[u8]) -> (u16, Vec<u8>) {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(120))).unwrap();
    write!(s, "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len()).unwrap();
    s.write_all(body).unwrap();
    let mut out = Vec::new();
    s.read_to_end(&mut out).unwrap();
    let at = out.windows(4).position(|w| w == b"\r\n\r\n").map(|i| i + 4).unwrap_or(out.len());
    let status = String::from_utf8_lossy(&out[..at]).split(' ').nth(1).and_then(|c| c.parse().ok()).unwrap_or(0);
    (status, out[at..].to_vec())
}

/// A small PNG: a pattern from `seed`.
fn png(seed: u32) -> Vec<u8> {
    let img = image::RgbImage::from_fn(40, 30, |x, y| image::Rgb([((x * 7 + seed * 31) % 256) as u8, ((y * 11 + seed * 17) % 256) as u8, ((x * y + seed) % 256) as u8]));
    let mut out = std::io::Cursor::new(Vec::new());
    img.write_to(&mut out, image::ImageFormat::Png).unwrap();
    out.into_inner()
}

/// Pictures across the network: a tiny Gemma 3 and its image encoder (an "mmproj" file next to
/// it on the coordinator), split over the coordinator and a member. (Six layers: the sixth is
/// the first that does not slide, so the reply can see the picture at all.) A question with a picture,
/// through the API (data: URL), gets numpy's greedy reply for the same prompt with the picture's
/// image words in place, which only holds if the member also lets the picture's words see each
/// other both ways; through a chat (uploaded first) it is answered and kept with the message. Without the encoder the model does not see,
/// and says so. A kept picture of a scanned page is read once and kept.
#[test]
fn pictures_reach_a_split_model() {
    let dir = std::env::temp_dir().join(format!("clamor-node-pictures-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let tools = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools");
    let model = dir.join("g3.gguf").display().to_string();
    let encoder = dir.join("mmproj-g3.gguf");
    let template = dir.join("template.jinja");
    std::fs::write(&template, "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}<|im_start|>assistant\n").unwrap();
    let py = |args: Vec<String>| Command::new("python3").args(&args).output().map(|o| o.status.success()).unwrap_or(false);
    let ok = py(vec![format!("{tools}/gen_tiny_llama.py"), model.clone(), "--layers".into(), "6".into(), "--arch".into(), "gemma3".into(), "--bytes-vocab".into(), "--image-tokens".into(), "--ctx".into(), "4096".into(), "--template".into(), template.display().to_string()])
        && py(vec![format!("{tools}/gen_tiny_vision.py"), encoder.display().to_string(), "--out-dim".into(), "64".into(), "--scale".into(), "8".into()]);
    if !ok {
        assert!(std::env::var("CLAMOR_REQUIRE_PY").as_deref() != Ok("1"), "python3 with numpy+gguf is required");
        return;
    }
    let question = "what is it?";
    let picture = png(1);
    // The reference: the prompt as Clamor lays it out, the picture as the encoder sees it, then
    // numpy's greedy reply.
    let reference = |picture: &[u8], name: &str| -> Vec<u32> {
        use clamor_engine_ggml::*;
        let g = GgufFile::open_with_meta(&model).unwrap();
        let tok = Tokenizer::from_gguf(&g).unwrap();
        let mut enc = VisionEncoder::load(encoder.to_str().unwrap(), CPU_DEVICE, 0).unwrap();
        let rows = enc.encode(&Rgb::decode(picture).unwrap()).unwrap();
        let msgs = [ChatMessage { role: "user".into(), content: question.into(), pictures: vec![enc.hp.n_tokens], ..Default::default() }];
        let (prompt, at) = encode_chat_layout(&tok, &msgs, &ChatOptions::default()).unwrap();
        assert_eq!(at.len(), 1);
        let raw: Vec<u8> = rows.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(dir.join(format!("{name}.f32")), raw).unwrap();
        let out = dir.join(name);
        assert!(py(vec![format!("{tools}/ref_forward.py"), model.clone(), dir.join(format!("{name}.npz")).display().to_string(), "--tokens".into(), prompt.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","), "--generate".into(), "8".into(), "--raw".into(), out.display().to_string(), "--pictures".into(), dir.join(format!("{name}.f32")).display().to_string(), "--picture-at".into(), at[0].start.to_string()]));
        std::fs::read_to_string(out.join("generated.txt")).unwrap().split(',').map(|t| t.parse().unwrap()).collect()
    };
    let want = reference(&picture, "one");
    // Another picture that leads to a different reply (a tiny random model's reply leans on the
    // picture only a little: some pictures change no greedy choice).
    let (other_seed, other) = (2..12).map(|k| (k, reference(&png(k), &format!("p{k}")))).find(|(_, r)| *r != want).expect("some picture changes the reply");

    let models = dir.display().to_string();
    let (ctrl, portal, data) = (free_port(), free_port(), free_port_run(4));
    let (ctrl_s, portal_s, data_s) = (format!("127.0.0.1:{ctrl}"), format!("127.0.0.1:{portal}"), data.to_string());
    let coord = spawn(&dir, "coordinator", &["coordinator", "--swarm", "t", "--passphrase", "tiny-test-words", "--id", "coord", "--bind", &ctrl_s, "--portal", &portal_s, "--models", &models, "--data-port", &data_s, "--quick-bench", "--no-update-check", "--config-dir", &cfg_dir(&dir, "coordinator"), "--participation", "full", "--allow-battery"]);
    wait_for("the portal", Duration::from_secs(120), &[&coord], || TcpStream::connect(("127.0.0.1", portal)).is_ok());
    let a = spawn(&dir, "a", &["join", &ctrl_s, "--passphrase", "tiny-test-words", "--id", "a", "--models", &models, "--no-update-check", "--config-dir", &cfg_dir(&dir, "a"), "--participation", "full", "--allow-battery"]);
    let all = [&coord, &a];
    wait_for("a's muster", Duration::from_secs(120), &all, || {
        let (_, r) = http(portal, "GET", "/api/roster", None);
        r["nodes"].as_array().is_some_and(|ns| ns.iter().any(|n| n["id"] == "a" && n["state"] == "ready"))
    });
    let start = |ctx: u32| {
        let (st, r) = http(portal, "POST", "/api/pipeline", Some(json!({ "model": "g3.gguf", "ctx": ctx, "stages": [{ "node": "coord", "layers": [0, 3] }, { "node": "a", "layers": [3, 6] }] })));
        assert_eq!(st, 200, "{r}");
        wait_for("the model", Duration::from_secs(180), &all, || {
            let (_, r) = http(portal, "GET", "/api/pipeline", None);
            assert!(r["failure"].is_null(), "pipeline failed: {r}");
            r["ready"] == true
        });
    };
    start(256);
    let (_, o) = http(portal, "GET", "/api/overview", None);
    assert_eq!(o["models"][0]["sees"], true, "{}", o["models"]);

    // The API: the picture as a data: URL; greedy (temperature 0).
    use base64::Engine;
    let ask = |picture: &[u8]| {
        let url = format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(picture));
        http(portal, "POST", "/v1/chat/completions", Some(json!({ "model": "g3.gguf", "max_tokens": 8, "temperature": 0, "messages": [{ "role": "user", "content": [{ "type": "text", "text": question }, { "type": "image_url", "image_url": { "url": url } }] }] })))
    };
    let text_of = |ids: &[u32]| {
        let g = clamor_engine_ggml::GgufFile::open_with_meta(&model).unwrap();
        clamor_engine_ggml::Tokenizer::from_gguf(&g).unwrap().decode_reply(ids)
    };
    let (st, r) = ask(&picture);
    assert_eq!(st, 200, "{r}");
    assert_eq!(r["choices"][0]["message"]["content"].as_str().unwrap(), text_of(&want), "API reply with the picture");
    let (_, r) = ask(&png(other_seed));
    assert_eq!(r["choices"][0]["message"]["content"].as_str().unwrap(), text_of(&other), "API reply with another picture");
    // Web addresses are not fetched.
    let (st, r) = http(portal, "POST", "/v1/chat/completions", Some(json!({ "messages": [{ "role": "user", "content": [{ "type": "image_url", "image_url": { "url": "http://127.0.0.1/x.png" } }] }] })));
    assert_eq!(st, 400, "{r}");

    // A chat: upload, then a message that refers to it; the picture is kept with the message.
    let (st, body) = http_binary(portal, "POST", "/api/pictures?name=one.png", &picture);
    assert_eq!(st, 200, "{}", String::from_utf8_lossy(&body));
    let pic: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!((pic["width"].as_u64(), pic["height"].as_u64()), (Some(40), Some(30)));
    let (st, back) = http_binary(portal, "GET", &format!("/api/pictures/{}", pic["id"].as_str().unwrap()), b"");
    assert_eq!((st, back.as_slice()), (200, picture.as_slice()), "kept as sent (small enough)");
    // Chats pick words with the person's answer style: "precise" picks the likeliest word, so the
    // reply is the same every run (with "balanced" the tiny model sometimes picked "end" first and
    // the reply was empty: a flaky failure on CI).
    assert_eq!(http(portal, "POST", "/api/me/prefs", Some(json!({ "answer_style": "precise" }))).0, 200);
    let (_, c) = http(portal, "POST", "/api/chats", None);
    let chat = c["id"].as_str().unwrap().to_string();
    let (st, text) = http_raw(portal, "POST", &format!("/api/chats/{chat}/messages"), Some(json!({ "content": question, "pictures": [pic] })));
    assert_eq!(st, 200, "{text}");
    let lines: Vec<Value> = text.lines().filter(|l| !l.trim().is_empty()).map(|l| serde_json::from_str(l).unwrap()).collect();
    assert!(lines.iter().any(|l| l["status"] == "Looking at the picture\u{2026}"), "{text}");
    let done = &lines.last().unwrap()["done"];
    assert!(done["error"].is_null(), "{done}");
    assert!(!done["content"].as_str().unwrap_or_default().is_empty(), "{done}");
    let (_, conv) = http(portal, "GET", &format!("/api/chats/{chat}"), None);
    assert_eq!(conv["messages"][0]["pictures"][0]["id"], pic["id"]);
    assert_eq!(http(portal, "POST", &format!("/api/chats/{chat}/messages"), Some(json!({ "content": "x", "pictures": [{ "id": "0".repeat(64), "width": 1, "height": 1 }] }))).0, 400, "a picture never uploaded");

    // A scanned page (a kept picture) read by the model: written out once, then kept. (The page
    // prompt does not fit 256 words of context with this model's one-byte words.)
    start(1024);
    let page = format!("/api/pictures/{}/read", pic["id"].as_str().unwrap());
    let (st, first) = http(portal, "POST", &page, Some(json!({ "model": "g3.gguf" })));
    assert_eq!(st, 200, "{first}");
    assert_eq!((first["model"].as_str(), first["cached"].as_bool()), (Some("g3.gguf"), Some(false)), "{first}");
    let (st, again) = http(portal, "POST", &page, Some(json!({})));
    assert_eq!(st, 200, "{again}");
    assert_eq!(again["cached"], true, "read once: {again}");
    assert_eq!(again["text"], first["text"]);
    assert_eq!(http(portal, "POST", &format!("/api/pictures/{}/read", "0".repeat(64)), Some(json!({}))).0, 404, "a picture never uploaded");

    // Without its encoder the model does not see, and a picture is refused in plain words.
    std::fs::remove_file(&encoder).unwrap();
    start(256);
    let (_, o) = http(portal, "GET", "/api/overview", None);
    assert_eq!(o["models"][0]["sees"], false);
    let (st, r) = ask(&picture);
    assert_eq!(st, 400, "{r}");
    assert!(r["error"]["message"].as_str().unwrap_or_default().contains("cannot see pictures"), "{r}");
    // Nor can it read scanned pages (none is read yet with no model that sees).
    let other_page = { let (_, b) = http_binary(portal, "POST", "/api/pictures?name=two.png", &png(other_seed)); serde_json::from_slice::<Value>(&b).unwrap() };
    let (st, r) = http_raw(portal, "POST", &format!("/api/pictures/{}/read", other_page["id"].as_str().unwrap()), Some(json!({})));
    assert_eq!(st, 409, "{r}");
    assert!(r.contains("start one that can"), "{r}");

    // Deleting the chat deletes its picture (and the page text read from it): no other chat uses it.
    let pic_url = format!("/api/pictures/{}", pic["id"].as_str().unwrap());
    assert_eq!(http(portal, "DELETE", &format!("/api/chats/{chat}"), None).0, 200);
    wait_for("the picture to go", Duration::from_secs(10), &[&coord], || http_binary(portal, "GET", &pic_url, b"").0 == 404);
    let left: Vec<_> = std::fs::read_dir(Path::new(&cfg_dir(&dir, "coordinator")).join("pictures")).unwrap().flatten().map(|e| e.file_name().to_string_lossy().to_string()).filter(|n| n.starts_with(pic["id"].as_str().unwrap())).collect();
    assert!(left.is_empty(), "left behind: {left:?}");
    // A picture attached but not sent yet (no chat) stays.
    assert_eq!(http_binary(portal, "GET", &format!("/api/pictures/{}", other_page["id"].as_str().unwrap()), b"").0, 200);
}

/// Qwen3-VL pictures across the network: the member needs each picture's grid (its words' RoPE
/// positions by row and column) from the request's settings, and the coordinator must run the
/// layers the picture's deepstack rows join. The API's greedy reply matches numpy's; with the
/// coordinator running only one layer (fewer than the two deepstack layers) the model does not see.
#[test]
fn qwen_pictures_reach_a_split_model() {
    let dir = std::env::temp_dir().join(format!("clamor-node-qwen-pictures-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let tools = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools");
    let model = dir.join("q3vl.gguf").display().to_string();
    let encoder = dir.join("mmproj-q3vl.gguf");
    let template = dir.join("template.jinja");
    std::fs::write(&template, "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}<|im_start|>assistant\n").unwrap();
    let py = |args: Vec<String>| Command::new("python3").args(&args).output().map(|o| o.status.success()).unwrap_or(false);
    let ok = py(vec![format!("{tools}/gen_tiny_llama.py"), model.clone(), "--layers".into(), "4".into(), "--arch".into(), "qwen3vl".into(), "--bytes-vocab".into(), "--image-tokens".into(), "--ctx".into(), "4096".into(), "--template".into(), template.display().to_string()])
        && py(vec![format!("{tools}/gen_tiny_vision.py"), encoder.display().to_string(), "--proj".into(), "qwen3vl".into(), "--out-dim".into(), "64".into(), "--scale".into(), "8".into()]);
    if !ok {
        assert!(std::env::var("CLAMOR_REQUIRE_PY").as_deref() != Ok("1"), "python3 with numpy+gguf is required");
        return;
    }
    let question = "what is it?";
    let reference = |picture: &[u8], name: &str| -> Vec<u32> {
        use clamor_engine_ggml::*;
        let g = GgufFile::open_with_meta(&model).unwrap();
        let tok = Tokenizer::from_gguf(&g).unwrap();
        let mut enc = VisionEncoder::load(encoder.to_str().unwrap(), CPU_DEVICE, 0).unwrap();
        let img = Rgb::decode(picture).unwrap();
        let rows = enc.encode(&img).unwrap();
        let (nx, ny) = enc.hp.grid(img.width, img.height);
        let msgs = [ChatMessage { role: "user".into(), content: question.into(), pictures: vec![nx * ny], ..Default::default() }];
        let (prompt, at) = encode_chat_layout(&tok, &msgs, &ChatOptions::default()).unwrap();
        let raw: Vec<u8> = rows.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(dir.join(format!("{name}.f32")), raw).unwrap();
        let out = dir.join(name);
        assert!(py(vec![format!("{tools}/ref_forward.py"), model.clone(), dir.join(format!("{name}.npz")).display().to_string(), "--tokens".into(), prompt.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","), "--generate".into(), "8".into(), "--raw".into(), out.display().to_string(), "--pictures".into(), dir.join(format!("{name}.f32")).display().to_string(), "--picture-at".into(), at[0].start.to_string(), "--grid".into(), format!("{nx},{ny}")]));
        std::fs::read_to_string(out.join("generated.txt")).unwrap().split(',').map(|t| t.parse().unwrap()).collect()
    };
    let picture = png(1);
    let want = reference(&picture, "one");

    let models = dir.display().to_string();
    let (ctrl, portal, data) = (free_port(), free_port(), free_port_run(4));
    let (ctrl_s, portal_s, data_s) = (format!("127.0.0.1:{ctrl}"), format!("127.0.0.1:{portal}"), data.to_string());
    let coord = spawn(&dir, "coordinator", &["coordinator", "--swarm", "t", "--passphrase", "tiny-test-words", "--id", "coord", "--bind", &ctrl_s, "--portal", &portal_s, "--models", &models, "--data-port", &data_s, "--quick-bench", "--no-update-check", "--config-dir", &cfg_dir(&dir, "coordinator"), "--participation", "full", "--allow-battery"]);
    wait_for("the portal", Duration::from_secs(120), &[&coord], || TcpStream::connect(("127.0.0.1", portal)).is_ok());
    let a = spawn(&dir, "a", &["join", &ctrl_s, "--passphrase", "tiny-test-words", "--id", "a", "--models", &models, "--no-update-check", "--config-dir", &cfg_dir(&dir, "a"), "--participation", "full", "--allow-battery"]);
    let all = [&coord, &a];
    wait_for("a's muster", Duration::from_secs(120), &all, || {
        let (_, r) = http(portal, "GET", "/api/roster", None);
        r["nodes"].as_array().is_some_and(|ns| ns.iter().any(|n| n["id"] == "a" && n["state"] == "ready"))
    });
    let start = |head: u32| {
        let (st, r) = http(portal, "POST", "/api/pipeline", Some(json!({ "model": "q3vl.gguf", "ctx": 256, "stages": [{ "node": "coord", "layers": [0, head] }, { "node": "a", "layers": [head, 4] }] })));
        assert_eq!(st, 200, "{r}");
        wait_for("the model", Duration::from_secs(180), &all, || {
            let (_, r) = http(portal, "GET", "/api/pipeline", None);
            assert!(r["failure"].is_null(), "pipeline failed: {r}");
            r["ready"] == true
        });
        let (_, o) = http(portal, "GET", "/api/overview", None);
        o["models"][0]["sees"] == true
    };
    assert!(start(2), "the coordinator holds both deepstack layers");

    use base64::Engine;
    let ask = |picture: &[u8]| {
        let url = format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(picture));
        http(portal, "POST", "/v1/chat/completions", Some(json!({ "model": "q3vl.gguf", "max_tokens": 8, "temperature": 0, "messages": [{ "role": "user", "content": [{ "image_url": { "url": url }, "type": "image_url" }, { "type": "text", "text": question }] }] })))
    };
    let g = clamor_engine_ggml::GgufFile::open_with_meta(&model).unwrap();
    let tok = clamor_engine_ggml::Tokenizer::from_gguf(&g).unwrap();
    let (st, r) = ask(&picture);
    assert_eq!(st, 200, "{r}");
    assert_eq!(r["choices"][0]["message"]["content"].as_str().unwrap(), tok.decode_reply(&want), "API reply with the picture");

    // The coordinator runs one layer: the picture's second deepstack rows would have nowhere to go.
    assert!(!start(1), "a coordinator without the deepstack layers must not take pictures");
    let (st, r) = ask(&picture);
    assert_eq!(st, 400, "{r}");
}

/// Gemma 4 pictures through the swarm: the coordinator finds its encoder (gemma4v) in the models
/// folder, the prompt gets Gemma 4's marks, the picture's words see each other both ways on the
/// member's sliding layers. The API's greedy reply matches numpy's.
#[test]
fn gemma4_pictures_reach_a_split_model() {
    let dir = std::env::temp_dir().join(format!("clamor-node-gemma4-pictures-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let tools = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools");
    let model = dir.join("g4.gguf").display().to_string();
    let encoder = dir.join("mmproj-g4.gguf");
    let template = dir.join("template.jinja");
    std::fs::write(&template, "{% for m in messages %}<|turn>{{ m.role }}\n{{ m.content }}<turn|>\n{% endfor %}<|turn>model\n").unwrap();
    let py = |args: Vec<String>| Command::new("python3").args(&args).output().map(|o| o.status.success()).unwrap_or(false);
    let ok = py(vec![format!("{tools}/gen_tiny_llama.py"), model.clone(), "--layers".into(), "6".into(), "--arch".into(), "gemma4".into(), "--bytes-vocab".into(), "--image-tokens".into(), "--ctx".into(), "4096".into(), "--template".into(), template.display().to_string()])
        && py(vec![format!("{tools}/gen_tiny_vision.py"), encoder.display().to_string(), "--proj".into(), "gemma4".into(), "--out-dim".into(), "64".into(), "--scale".into(), "8".into()]);
    if !ok {
        assert!(std::env::var("CLAMOR_REQUIRE_PY").as_deref() != Ok("1"), "python3 with numpy+gguf is required");
        return;
    }
    let question = "what is it?";
    let picture = png(1);
    let want: Vec<u32> = {
        use clamor_engine_ggml::*;
        let g = GgufFile::open_with_meta(&model).unwrap();
        let tok = Tokenizer::from_gguf(&g).unwrap();
        let mut enc = VisionEncoder::load(encoder.to_str().unwrap(), CPU_DEVICE, 0).unwrap();
        let img = Rgb::decode(&picture).unwrap();
        let rows = enc.encode(&img).unwrap();
        let (nx, ny) = enc.hp.grid(img.width, img.height);
        let msgs = [ChatMessage { role: "user".into(), content: question.into(), pictures: vec![nx * ny], ..Default::default() }];
        let (prompt, at) = encode_chat_layout(&tok, &msgs, &ChatOptions::default()).unwrap();
        assert_eq!(prompt[at[0].start as usize - 1], tok.token_id("<|image>").unwrap(), "Gemma 4's marks");
        assert_eq!(prompt[at[0].end as usize], tok.token_id("<image|>").unwrap());
        let raw: Vec<u8> = rows.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(dir.join("one.f32"), raw).unwrap();
        let out = dir.join("one");
        assert!(py(vec![format!("{tools}/ref_forward.py"), model.clone(), dir.join("one.npz").display().to_string(), "--tokens".into(), prompt.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","), "--generate".into(), "8".into(), "--raw".into(), out.display().to_string(), "--pictures".into(), dir.join("one.f32").display().to_string(), "--picture-at".into(), at[0].start.to_string()]));
        std::fs::read_to_string(out.join("generated.txt")).unwrap().split(',').map(|t| t.parse().unwrap()).collect()
    };

    let models = dir.display().to_string();
    let (ctrl, portal, data) = (free_port(), free_port(), free_port_run(4));
    let (ctrl_s, portal_s, data_s) = (format!("127.0.0.1:{ctrl}"), format!("127.0.0.1:{portal}"), data.to_string());
    let coord = spawn(&dir, "coordinator", &["coordinator", "--swarm", "t", "--passphrase", "tiny-test-words", "--id", "coord", "--bind", &ctrl_s, "--portal", &portal_s, "--models", &models, "--data-port", &data_s, "--quick-bench", "--no-update-check", "--config-dir", &cfg_dir(&dir, "coordinator"), "--participation", "full", "--allow-battery"]);
    wait_for("the portal", Duration::from_secs(120), &[&coord], || TcpStream::connect(("127.0.0.1", portal)).is_ok());
    let a = spawn(&dir, "a", &["join", &ctrl_s, "--passphrase", "tiny-test-words", "--id", "a", "--models", &models, "--no-update-check", "--config-dir", &cfg_dir(&dir, "a"), "--participation", "full", "--allow-battery"]);
    let all = [&coord, &a];
    wait_for("a's muster", Duration::from_secs(120), &all, || {
        let (_, r) = http(portal, "GET", "/api/roster", None);
        r["nodes"].as_array().is_some_and(|ns| ns.iter().any(|n| n["id"] == "a" && n["state"] == "ready"))
    });
    // The last layers read earlier layers' caches: they stay on the member.
    let (st, r) = http(portal, "POST", "/api/pipeline", Some(json!({ "model": "g4.gguf", "ctx": 512, "stages": [{ "node": "coord", "layers": [0, 1] }, { "node": "a", "layers": [1, 6] }] })));
    assert_eq!(st, 200, "{r}");
    wait_for("the model", Duration::from_secs(180), &all, || {
        let (_, r) = http(portal, "GET", "/api/pipeline", None);
        assert!(r["failure"].is_null(), "pipeline failed: {r}");
        r["ready"] == true
    });
    let (_, o) = http(portal, "GET", "/api/overview", None);
    assert_eq!(o["models"][0]["sees"], true, "{o}");

    use base64::Engine;
    let url = format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(&picture));
    let (st, r) = http(portal, "POST", "/v1/chat/completions", Some(json!({ "model": "g4.gguf", "max_tokens": 8, "temperature": 0, "messages": [{ "role": "user", "content": [{ "image_url": { "url": url }, "type": "image_url" }, { "type": "text", "text": question }] }] })));
    assert_eq!(st, 200, "{r}");
    let g = clamor_engine_ggml::GgufFile::open_with_meta(&model).unwrap();
    let tok = clamor_engine_ggml::Tokenizer::from_gguf(&g).unwrap();
    assert_eq!(r["choices"][0]["message"]["content"].as_str().unwrap(), tok.decode_reply(&want), "API reply with the picture");

    // A phone-photo-sized picture (over the 2 MB servers allow by default) is taken.
    let mut seed = 12345u32;
    let noisy = image::RgbImage::from_fn(1100, 900, |_, _| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        image::Rgb([(seed >> 24) as u8, (seed >> 16) as u8, (seed >> 8) as u8])
    });
    let mut big = std::io::Cursor::new(Vec::new());
    noisy.write_to(&mut big, image::ImageFormat::Png).unwrap();
    let big = big.into_inner();
    assert!(big.len() > 2 << 20, "{} bytes", big.len());
    let url = format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(&big));
    let (st, r) = http(portal, "POST", "/v1/chat/completions", Some(json!({ "model": "g4.gguf", "max_tokens": 2, "temperature": 0, "messages": [{ "role": "user", "content": [{ "image_url": { "url": url }, "type": "image_url" }, { "type": "text", "text": question }] }] })));
    assert_eq!(st, 200, "{r}");
}

/// Away from home (Buoy): a member that joined at home and was told Buoy is on keeps its
/// dashboard working after it can no longer reach the coordinator on the local network (here: a
/// dead address), over a direct Buoy connection (no relay in tests), as itself. Kept at home by
/// an admin, it is refused in plain words.
#[test]
fn the_dashboard_works_away_from_home_over_buoy() {
    let dir = std::env::temp_dir().join(format!("clamor-node-buoy-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let models = dir.display().to_string();
    let (ctrl, portal, tls, buoy, data, dash, dead) = (free_port(), free_port(), free_port(), free_port(), free_port_run(4), free_port(), free_port());
    let (ctrl_s, portal_s, tls_s, buoy_s, data_s, dash_s) = (format!("127.0.0.1:{ctrl}"), format!("127.0.0.1:{portal}"), format!("127.0.0.1:{tls}"), buoy.to_string(), data.to_string(), format!("127.0.0.1:{dash}"));
    let coord = spawn(&dir, "coordinator", &["coordinator", "--swarm", "t", "--passphrase", "tiny-test-words", "--id", "coord", "--bind", &ctrl_s, "--portal", &portal_s, "--portal-tls", &tls_s, "--buoy-port", &buoy_s, "--models", &models, "--data-port", &data_s, "--quick-bench", "--no-update-check", "--config-dir", &cfg_dir(&dir, "coordinator"), "--participation", "full", "--allow-battery"]);
    wait_for("the portal", Duration::from_secs(120), &[&coord], || TcpStream::connect(("127.0.0.1", portal)).is_ok());
    let member = |addr: &str| spawn(&dir, "m", &["join", addr, "--passphrase", "tiny-test-words", "--id", "m", "--dashboard", &dash_s, "--models", &models, "--no-update-check", "--no-mdns", "--config-dir", &cfg_dir(&dir, "m"), "--participation", "full", "--allow-battery"]);
    let m = member(&ctrl_s);
    wait_for("m joins", Duration::from_secs(120), &[&coord, &m], || {
        let (_, r) = http(portal, "GET", "/api/roster", None);
        r["nodes"].as_array().is_some_and(|ns| ns.iter().any(|n| n["id"] == "m" && n["state"] == "ready"))
    });
    let (_, here) = http(dash, "GET", "/api/here", None);
    assert_eq!((here["where"].as_str(), here["buoy"].as_bool()), (Some("home"), Some(false)), "{here}");

    // The owner (the coordinator machine) switches Buoy on; the member is told at once.
    let (st, r) = http(portal, "POST", "/api/buoy", Some(json!({ "on": true, "relay": { "kind": "none" } })));
    assert_eq!(st, 200, "{r}");
    wait_for("the member hears Buoy is on", Duration::from_secs(30), &[&coord, &m], || http(dash, "GET", "/api/here", None).1["buoy"] == true);
    // It knows the way home now, and both checks (the coordinator's, and the device's own, through
    // the way it would use from outside) reach home.
    let (_, b) = http(portal, "GET", "/api/buoy", None);
    assert_eq!(b["devices"][0]["knows_way"], true, "{b}");
    let (_, c) = http(portal, "POST", "/api/buoy/check", None);
    assert_eq!(c["ok"], true, "{c}");
    let (_, c) = http(dash, "POST", "/api/here/check", None);
    assert_eq!(c["ok"], true, "{c}");

    // Away from home: the coordinator's address no longer answers.
    drop(m);
    let m = member(&format!("127.0.0.1:{dead}"));
    wait_for("the dashboard over Buoy", Duration::from_secs(60), &[&coord, &m], || http(dash, "GET", "/api/me", None).0 == 200);
    let (_, me) = http(dash, "GET", "/api/me", None);
    assert_eq!((me["how"].as_str(), me["device"].as_str()), (Some("device"), Some("m")), "as itself: {me}");
    let (_, here) = http(dash, "GET", "/api/here", None);
    assert_eq!((here["where"].as_str(), here["path"].as_str()), (Some("away"), Some("direct")), "{here}");
    let (_, b) = http(portal, "GET", "/api/buoy", None);
    assert_eq!(b["status"]["visitors"].as_array().map(|v| v.len()), Some(1), "{b}");

    // Kept at home by an admin: refused, and told why.
    let key = b["devices"][0]["key"].as_str().unwrap().to_string();
    let (st, r) = http(portal, "POST", &format!("/api/buoy/devices/{key}"), Some(json!({ "allowed": false })));
    assert_eq!(st, 200, "{r}");
    wait_for("m is turned away", Duration::from_secs(30), &[&coord, &m], || http_raw(dash, "GET", "/api/me", None).1.contains("does not let this device in"));
    let (_, c) = http(dash, "POST", "/api/here/check", None);
    assert_eq!(c["ok"], false, "kept at home: {c}");
    assert!(c["message"].as_str().unwrap_or_default().contains("does not let this device in"), "{c}");
    drop(m);
    drop(coord);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Private chats away from home (Buoy): the asker can't reach the middle's devices, so its two
/// ring links go through the coordinator, still TLS between the asker and those stages. Here the
/// middle runs on the coordinator (1..2, dialled by the asker's head through it) and on member b
/// (2..3, which dials the coordinator to reach the asker's tail). The text stays on the asker.
#[test]
fn private_chats_work_away_from_home_over_buoy() {
    let dir = std::env::temp_dir().join(format!("clamor-node-private-away-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    if python_fixture(&dir).is_none() {
        return;
    }
    let models = dir.display().to_string();
    let empty = dir.join("empty");
    std::fs::create_dir_all(&empty).unwrap();
    let (ctrl, portal, tls, buoy, data, dash, dead) = (free_port(), free_port(), free_port(), free_port(), free_port_run(64), free_port(), free_port());
    let (ctrl_s, portal_s, tls_s, buoy_s, data_s, dash_s) = (format!("127.0.0.1:{ctrl}"), format!("127.0.0.1:{portal}"), format!("127.0.0.1:{tls}"), buoy.to_string(), data.to_string(), format!("127.0.0.1:{dash}"));
    let coord_cfg = cfg_dir(&dir, "coordinator");
    let coord = spawn(&dir, "coordinator", &["coordinator", "--swarm", "home", "--passphrase", "private-test", "--id", "coord", "--bind", &ctrl_s, "--portal", &portal_s, "--portal-tls", &tls_s, "--buoy-port", &buoy_s, "--models", &models, "--data-port", &data_s, "--quick-bench", "--no-update-check", "--config-dir", &coord_cfg, "--participation", "full", "--allow-battery"]);
    wait_for("the portal", Duration::from_secs(120), &[&coord], || TcpStream::connect(("127.0.0.1", portal)).is_ok());
    let b = spawn(&dir, "b", &["join", &ctrl_s, "--passphrase", "private-test", "--name", "Bo", "--dashboard", "off", "--id", "b", "--models", &empty.display().to_string(), "--cache-dir", &dir.join("cache-b").display().to_string(), "--no-update-check", "--no-mdns", "--config-dir", &cfg_dir(&dir, "b"), "--participation", "full", "--allow-battery"]);
    let asker = |addr: &str| spawn(&dir, "a", &["join", addr, "--passphrase", "private-test", "--name", "Ada", "--dashboard", &dash_s, "--id", "a", "--models", &empty.display().to_string(), "--cache-dir", &dir.join("cache-a").display().to_string(), "--no-update-check", "--no-mdns", "--config-dir", &cfg_dir(&dir, "a"), "--participation", "full", "--allow-battery"]);
    let a = asker(&ctrl_s);
    wait_for("the members", Duration::from_secs(60), &[&coord, &a, &b], || {
        let (_, r) = http(portal, "GET", "/api/roster", None);
        ["a", "b"].iter().all(|id| r["nodes"].as_array().is_some_and(|ns| ns.iter().any(|n| n["id"] == *id && n["state"] == "ready")))
    });
    let (st, r) = http(portal, "POST", "/api/pipeline", Some(json!({ "model": "tiny.gguf", "ctx": 64, "stages": [{ "node": "coord", "layers": [0, 2] }, { "node": "b", "layers": [2, 4] }] })));
    assert_eq!(st, 200, "{r}");
    wait_for("the pipeline", Duration::from_secs(180), &[&coord, &a, &b], || http(portal, "GET", "/api/pipeline", None).1["ready"] == true);
    assert_eq!(http(portal, "POST", "/api/buoy", Some(json!({ "on": true, "relay": { "kind": "none" } }))).0, 200);
    wait_for("Buoy on", Duration::from_secs(30), &[&coord, &a], || http(dash, "GET", "/api/here", None).1["buoy"] == true);

    // Once at home: the device fetches its two ends (kept for next time).
    let ready = |a: &Proc| {
        assert_eq!(http(dash, "POST", "/api/private/open", None).0, 200);
        wait_for("private chats", Duration::from_secs(120), &[&coord, a, &b], || {
            let (_, r) = http(dash, "GET", "/api/private/status", None);
            assert_ne!(r["state"], "failed", "{r}");
            r["state"] == "ready"
        });
    };
    ready(&a);
    assert_eq!(http(dash, "POST", "/api/private/close", None).0, 200);

    // Away from home.
    drop(a);
    let a = asker(&format!("127.0.0.1:{dead}"));
    wait_for("the dashboard over Buoy", Duration::from_secs(60), &[&coord, &a], || http(dash, "GET", "/api/me", None).0 == 200);
    assert_eq!(http(dash, "GET", "/api/here", None).1["where"], "away");
    ready(&a);
    let (_, r) = http(dash, "GET", "/api/private/status", None);
    assert_eq!(r["layers_here"], json!([1, 3, 4]), "{r}");
    let (_, c) = http(dash, "POST", "/api/private/chats", None);
    let id = c["id"].as_str().unwrap().to_string();
    let secret = "walrus-lantern-pebble";
    let (st, text) = http_raw(dash, "POST", &format!("/api/private/chats/{id}/messages"), Some(json!({ "content": secret })));
    assert_eq!(st, 200, "{text}");
    let done: Value = serde_json::from_str(text.lines().last().unwrap()).unwrap();
    assert!(done["done"]["error"].is_null() && done["done"]["tok_s"].as_f64().is_some_and(|t| t > 0.0), "{done}");
    // The coordinator passed the links along but never had the text.
    let leaked = walk(Path::new(&coord_cfg)).into_iter().filter(|p| std::fs::read(p).is_ok_and(|b| String::from_utf8_lossy(&b).contains(secret))).collect::<Vec<_>>();
    assert!(leaked.is_empty(), "the coordinator stored the private text: {leaked:?}");
    assert!(!coord.log().contains(secret) && !b.log().contains(secret));
    assert_eq!(http(dash, "POST", "/api/private/close", None).0, 200);
    drop(a);
    drop(b);
    drop(coord);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The way to the coordinator's control port, as a device's network sees it: at home it gets
/// through; away, nothing answers there (connections are refused, and open ones end).
struct HomeNetwork {
    home: std::sync::Arc<std::sync::atomic::AtomicBool>,
    open: std::sync::Arc<std::sync::Mutex<Vec<TcpStream>>>,
    /// Attempts to reach home while away.
    knocks: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl HomeNetwork {
    fn new(listen: u16, to: u16) -> Self {
        let home = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
        let open = std::sync::Arc::new(std::sync::Mutex::new(Vec::<TcpStream>::new()));
        let l = std::net::TcpListener::bind(("127.0.0.1", listen)).unwrap();
        let knocks = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (h, o, k) = (home.clone(), open.clone(), knocks.clone());
        std::thread::spawn(move || {
            for c in l.incoming() {
                let Ok(c) = c else { continue };
                if !h.load(std::sync::atomic::Ordering::SeqCst) {
                    k.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    continue; // dropped: closed at once
                }
                let Ok(up) = TcpStream::connect(("127.0.0.1", to)) else { continue };
                o.lock().unwrap().extend([c.try_clone().unwrap(), up.try_clone().unwrap()]);
                let (mut c2, mut up2) = (c.try_clone().unwrap(), up.try_clone().unwrap());
                let (mut c, mut up) = (c, up);
                std::thread::spawn(move || { let _ = std::io::copy(&mut c, &mut up); let _ = up.shutdown(std::net::Shutdown::Both); });
                std::thread::spawn(move || { let _ = std::io::copy(&mut up2, &mut c2); let _ = c2.shutdown(std::net::Shutdown::Both); });
            }
        });
        HomeNetwork { home, open, knocks }
    }
    fn leave(&self) {
        self.home.store(false, std::sync::atomic::Ordering::SeqCst);
        for s in self.open.lock().unwrap().drain(..) {
            let _ = s.shutdown(std::net::Shutdown::Both);
        }
    }
    fn come_back(&self) {
        self.home.store(true, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Coming home is noticed within seconds, not minutes: while away, a device tries the home
/// network at least every 10 s (each attempt limited to a few seconds), and "Try home network
/// now" (POST /api/here/retry) tries at once. Before, retries backed off to 30 s, and one attempt
/// made away from home could hang for about two minutes.
#[test]
fn coming_home_is_noticed_within_seconds() {
    let dir = std::env::temp_dir().join(format!("clamor-node-home-again-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let models = dir.display().to_string();
    let (ctrl, portal, tls, buoy, data, dash, lan) = (free_port(), free_port(), free_port(), free_port(), free_port_run(4), free_port(), free_port());
    let (ctrl_s, portal_s, tls_s, buoy_s, data_s, dash_s) = (format!("127.0.0.1:{ctrl}"), format!("127.0.0.1:{portal}"), format!("127.0.0.1:{tls}"), buoy.to_string(), data.to_string(), format!("127.0.0.1:{dash}"));
    let coord = spawn(&dir, "coordinator", &["coordinator", "--swarm", "t", "--passphrase", "tiny-test-words", "--id", "coord", "--bind", &ctrl_s, "--portal", &portal_s, "--portal-tls", &tls_s, "--buoy-port", &buoy_s, "--models", &models, "--data-port", &data_s, "--quick-bench", "--no-update-check", "--config-dir", &cfg_dir(&dir, "coordinator"), "--participation", "full", "--allow-battery"]);
    wait_for("the portal", Duration::from_secs(120), &[&coord], || TcpStream::connect(("127.0.0.1", portal)).is_ok());
    let net = HomeNetwork::new(lan, ctrl);
    let lan_s = format!("127.0.0.1:{lan}");
    let m = spawn(&dir, "m", &["join", &lan_s, "--passphrase", "tiny-test-words", "--id", "m", "--dashboard", &dash_s, "--models", &models, "--no-update-check", "--no-mdns", "--config-dir", &cfg_dir(&dir, "m"), "--participation", "full", "--allow-battery"]);
    wait_for("m joins", Duration::from_secs(120), &[&coord, &m], || http(portal, "GET", "/api/roster", None).1["nodes"].as_array().is_some_and(|ns| ns.iter().any(|n| n["id"] == "m" && n["state"] == "ready")));
    let (st, r) = http(portal, "POST", "/api/buoy", Some(json!({ "on": true, "relay": { "kind": "none" } })));
    assert_eq!(st, 200, "{r}");
    wait_for("the member hears Buoy is on", Duration::from_secs(30), &[&coord, &m], || http(dash, "GET", "/api/here", None).1["buoy"] == true);
    let at = |w: &str| http(dash, "GET", "/api/here", None).1["where"] == w;

    // Away for long enough that the old retries would have backed off to their longest (30 s);
    // then it still tries home at least every 10 s.
    net.leave();
    wait_for("m notices it is away", Duration::from_secs(90), &[&coord, &m], || at("away"));
    // The device list says it is using the swarm over Buoy (not just "away"), once it has used it.
    let _ = http(dash, "GET", "/api/me", None);
    let buoy_of_m = || http(portal, "GET", "/api/roster", None).1["nodes"].as_array().and_then(|ns| ns.iter().find(|n| n["id"] == "m").map(|n| n["buoy"].clone()));
    wait_for("the roster shows m on Buoy", Duration::from_secs(30), &[&coord, &m], || buoy_of_m() == Some(json!("direct")));
    std::thread::sleep(Duration::from_secs(45));
    let before = net.knocks.load(std::sync::atomic::Ordering::SeqCst);
    std::thread::sleep(Duration::from_secs(35));
    let knocks = net.knocks.load(std::sync::atomic::Ordering::SeqCst) - before;
    assert!(knocks >= 3, "tried home only {knocks} times in 35 s");
    assert!(at("away"));

    // Home again: noticed by itself within one retry (10 s) plus the handshake.
    net.come_back();
    let back = Instant::now();
    wait_for("m notices it is home", Duration::from_secs(25), &[&coord, &m], || at("home"));
    eprintln!("home again after {:.1} s", back.elapsed().as_secs_f64());

    // Away and home again, asking at once: home within the request.
    net.leave();
    wait_for("m notices it is away again", Duration::from_secs(90), &[&coord, &m], || at("away"));
    let (_, r) = http(dash, "POST", "/api/here/retry", None);
    assert_eq!(r["where"], "away", "still away: {r}");
    assert!(r["message"].as_str().unwrap_or_default().contains("still using Buoy"), "{r}");
    net.come_back();
    let (_, r) = http(dash, "POST", "/api/here/retry", None);
    assert_eq!(r["where"], "home", "{r}");
    drop(m);
    drop(coord);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Private chats on a person's other device: Bea's second device (added with "Add one of my
/// devices") gets her private chats once both devices are linked by hand (same code on both),
/// not before; the coordinator only ever holds them encrypted; a chat deleted on one goes on the
/// other.
#[test]
fn private_chats_follow_a_person_to_their_linked_devices() {
    let dir = std::env::temp_dir().join(format!("clamor-node-private-sync-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    if python_fixture(&dir).is_none() {
        return;
    }
    let models = dir.display().to_string();
    let empty = dir.join("empty");
    std::fs::create_dir_all(&empty).unwrap();
    let (ctrl, portal, tls_port, data, da, db) = (free_port(), free_port(), free_port(), free_port_run(64), free_port(), free_port());
    let (ctrl_s, portal_s, tls_s, data_s, da_s, db_s) = (format!("127.0.0.1:{ctrl}"), format!("127.0.0.1:{portal}"), format!("127.0.0.1:{tls_port}"), data.to_string(), format!("127.0.0.1:{da}"), format!("127.0.0.1:{db}"));
    let coord_cfg = cfg_dir(&dir, "coordinator");
    let coord = spawn(&dir, "coordinator", &["coordinator", "--swarm", "home", "--passphrase", "sync-test", "--id", "coord", "--bind", &ctrl_s, "--portal", &portal_s, "--portal-tls", &tls_s, "--models", &models, "--data-port", &data_s, "--quick-bench", "--no-update-check", "--config-dir", &coord_cfg, "--participation", "full", "--allow-battery"]);
    wait_for("the portal", Duration::from_secs(120), &[&coord], || TcpStream::connect(("127.0.0.1", portal)).is_ok());
    let a = spawn(&dir, "a", &["join", &ctrl_s, "--passphrase", "sync-test", "--name", "Bea", "--dashboard", &da_s, "--id", "a", "--models", &empty.display().to_string(), "--cache-dir", &dir.join("cache-a").display().to_string(), "--no-update-check", "--no-mdns", "--config-dir", &cfg_dir(&dir, "a"), "--participation", "full", "--allow-battery"]);
    let ready = |id: &str| http(portal, "GET", "/api/roster", None).1["nodes"].as_array().is_some_and(|ns| ns.iter().any(|n| n["id"] == id && n["state"] == "ready"));
    wait_for("a", Duration::from_secs(90), &[&coord, &a], || ready("a"));
    // Bea adds her second device from the first one.
    wait_for("a's dashboard", Duration::from_secs(30), &[&coord, &a], || http(da, "GET", "/api/me", None).0 == 200);
    let (st, inv) = http(da, "POST", "/api/invite", Some(json!({ "kind": "device" })));
    assert_eq!(st, 200, "{inv}");
    let code = inv["code"].as_str().unwrap().replace('-', " ");
    let b = spawn(&dir, "b", &["join", &ctrl_s, "--code", &code, "--dashboard", &db_s, "--id", "b", "--models", &empty.display().to_string(), "--cache-dir", &dir.join("cache-b").display().to_string(), "--no-update-check", "--no-mdns", "--config-dir", &cfg_dir(&dir, "b"), "--participation", "full", "--allow-battery"]);
    let all = [&coord, &a, &b];
    wait_for("b", Duration::from_secs(90), &all, || ready("b"));
    let sync = |port: u16| http(port, "GET", "/api/private/sync", None).1;
    // Each sees the other; a made the chat key (first), b waits for a link.
    wait_for("both devices see each other", Duration::from_secs(60), &all, || sync(da)["devices"].as_array().is_some_and(|d| d.len() == 1) && sync(db)["devices"].as_array().is_some_and(|d| d.len() == 1));
    let (sa, sb) = (sync(da), sync(db));
    assert_eq!(sa["on"], true, "on by default: {sa}");
    assert_eq!(sa["state"], "synced", "{sa}");
    assert_eq!(sb["state"], "waiting", "{sb}");
    assert_eq!(sa["devices"][0]["code"], sb["devices"][0]["code"], "both show the same code");
    let (a_ed, b_ed) = (sb["devices"][0]["ed"].as_str().unwrap().to_string(), sa["devices"][0]["ed"].as_str().unwrap().to_string());

    // A private chat on a.
    let (st, r) = http(portal, "POST", "/api/pipeline", Some(json!({ "model": "tiny.gguf", "ctx": 64, "stages": [{ "node": "coord", "layers": [0, 2] }, { "node": "a", "layers": [2, 4] }] })));
    assert_eq!(st, 200, "{r}");
    wait_for("the pipeline", Duration::from_secs(180), &all, || http(portal, "GET", "/api/pipeline", None).1["ready"] == true);
    assert_eq!(http(da, "POST", "/api/private/open", None).0, 200);
    wait_for("private chats", Duration::from_secs(120), &all, || {
        let (_, r) = http(da, "GET", "/api/private/status", None);
        assert_ne!(r["state"], "failed", "{r}");
        r["state"] == "ready"
    });
    let (_, c) = http(da, "POST", "/api/private/chats", None);
    let id = c["id"].as_str().unwrap().to_string();
    let secret = "walrus-lantern-pebble";
    let (st, text) = http_raw(da, "POST", &format!("/api/private/chats/{id}/messages"), Some(json!({ "content": secret })));
    assert_eq!(st, 200, "{text}");
    let b_has = || http(db, "GET", "/api/private/chats", None).1["conversations"].as_array().is_some_and(|cs| cs.iter().any(|c| c["id"] == id.as_str() && c["count"] == 2));

    // Linked on one side only: nothing yet.
    assert_eq!(http(da, "POST", "/api/private/sync/link", Some(json!({ "ed": b_ed }))).0, 200);
    std::thread::sleep(Duration::from_secs(25));
    assert!(!b_has(), "b hasn't linked a: it takes no key from it");
    assert_eq!(sync(db)["state"], "waiting");
    // Both sides: b gets the chat.
    assert_eq!(http(db, "POST", "/api/private/sync/link", Some(json!({ "ed": a_ed }))).0, 200);
    wait_for("the chat on b", Duration::from_secs(60), &all, b_has);
    let (_, conv) = http(db, "GET", &format!("/api/private/chats/{id}"), None);
    assert_eq!(conv["messages"][0]["content"], secret, "{conv}");
    assert_eq!(conv["title"], secret);
    assert_eq!(sync(db)["devices"][0]["has_key"], true);

    // The coordinator holds it only sealed: not in its files, not in its log.
    let leaked = walk(Path::new(&coord_cfg)).into_iter().filter(|p| std::fs::read(p).is_ok_and(|b| String::from_utf8_lossy(&b).contains(secret))).collect::<Vec<_>>();
    assert!(leaked.is_empty(), "the coordinator stored the private text: {leaked:?}");
    assert!(!coord.log().contains(secret));
    assert!(walk(Path::new(&coord_cfg)).iter().any(|p| p.to_string_lossy().contains("sync-")), "it does keep the sealed pieces");

    // Renamed on a (from the chat list's menu): the new name reaches b.
    let (st, r) = http(da, "POST", &format!("/api/private/chats/{id}/title"), Some(json!({ "title": "Trip ideas" })));
    assert_eq!(st, 200, "{r}");
    wait_for("the new name on b", Duration::from_secs(60), &all, || http(db, "GET", &format!("/api/private/chats/{id}"), None).1["title"] == "Trip ideas");

    // Deleted on b: gone on a too.
    assert_eq!(http(db, "DELETE", &format!("/api/private/chats/{id}"), None).0, 200);
    wait_for("the chat gone on a", Duration::from_secs(60), &all, || http(da, "GET", &format!("/api/private/chats/{id}"), None).0 == 404);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Molt: with one device slow (a test hook makes b's layers take 100 ms each per word), Molt moves
/// a layer off b, keeps it only because it is faster AND writes the same words, logs it in plain
/// words; Undo puts the model back as it was. Answers match numpy's greedy all along.
#[test]
fn molt_moves_layers_off_a_slow_device_and_undo_puts_them_back() {
    let dir = std::env::temp_dir().join(format!("clamor-node-molt-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let Some(greedy) = python_fixture(&dir) else { return };
    let models = dir.display().to_string();
    let (ctrl, portal, data) = (free_port(), free_port(), free_port_run(16));
    let (ctrl_s, portal_s, data_s) = (format!("127.0.0.1:{ctrl}"), format!("127.0.0.1:{portal}"), data.to_string());
    // Molt only runs when asked here (idle for a day first), looks often and measures briefly.
    let molt_env: &[(&str, &str)] = &[("CLAMOR_TEST_MOLT_TICK_MS", "300"), ("CLAMOR_TEST_MOLT_IDLE_SECS", "86400"), ("CLAMOR_TEST_MOLT_WORDS", "16"), ("CLAMOR_TEST_MOLT_TRIALS", "2")];
    let coord = spawn_env(&dir, "coordinator", &["coordinator", "--passphrase", "tiny-test-words", "--id", "coord", "--bind", &ctrl_s, "--portal", &portal_s, "--models", &models, "--data-port", &data_s, "--quick-bench", "--no-update-check", "--config-dir", &cfg_dir(&dir, "coordinator"), "--participation", "full", "--allow-battery", "--priority", "normal"], molt_env);
    wait_for("the portal", Duration::from_secs(120), &[&coord], || TcpStream::connect(("127.0.0.1", portal)).is_ok());
    let a = spawn(&dir, "member-a", &["join", &ctrl_s, "--passphrase", "tiny-test-words", "--id", "a", "--models", &models, "--no-update-check", "--config-dir", &cfg_dir(&dir, "member-a"), "--participation", "full", "--allow-battery", "--priority", "normal"]);
    let b = spawn_env(&dir, "member-b", &["join", &ctrl_s, "--passphrase", "tiny-test-words", "--id", "b", "--models", &models, "--no-update-check", "--config-dir", &cfg_dir(&dir, "member-b"), "--participation", "full", "--allow-battery", "--priority", "normal"], &[("CLAMOR_TEST_SLOW_MS_PER_LAYER", "100")]);
    let all = [&coord, &a, &b];
    wait_for("members to finish the muster", Duration::from_secs(120), &all, || {
        let (_, r) = http(portal, "GET", "/api/roster", None);
        let nodes = r["nodes"].as_array().cloned().unwrap_or_default();
        ["a", "b"].iter().all(|id| nodes.iter().any(|n| n["id"] == *id && n["state"] == "ready"))
    });
    let (st, r) = http(portal, "POST", "/api/pipeline", Some(json!({ "model": "tiny.gguf", "ctx": 64, "stages": [{ "node": "a", "layers": [0, 2] }, { "node": "b", "layers": [2, 4] }] })));
    assert_eq!(st, 200, "{r}");
    let wait_ready = |what: &str| {
        wait_for(what, Duration::from_secs(180), &all, || {
            let (_, r) = http(portal, "GET", "/api/pipeline", None);
            assert!(r["failure"].is_null(), "pipeline failed: {r}");
            r["ready"] == true
        })
    };
    wait_ready("the pipeline");
    let answer = || {
        let (st, r) = http(portal, "POST", "/api/generate", Some(json!({ "tokens": PROMPT, "max_new": N_GEN })));
        assert_eq!(st, 200, "{r}");
        r["tokens"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect::<Vec<u32>>()
    };
    assert_eq!(answer(), greedy);
    let layout = || {
        let (_, r) = http(portal, "GET", "/api/pipeline", None);
        r["pipeline"]["stages"].as_array().unwrap().iter().filter(|s| s["layer_end"].as_u64() > s["layer_start"].as_u64()).map(|s| (s["node"].as_str().unwrap().to_string(), s["layer_start"].as_u64().unwrap(), s["layer_end"].as_u64().unwrap())).collect::<Vec<_>>()
    };
    let before = layout();
    assert_eq!(before, vec![("a".to_string(), 0, 2), ("b".to_string(), 2, 4)]);

    let (st, r) = http(portal, "POST", "/api/molt/run", None);
    assert_eq!(st, 200, "{r}");
    let mut molt = Value::Null;
    wait_for("Molt to finish", Duration::from_secs(400), &all, || {
        let (_, r) = http(portal, "GET", "/api/molt", None);
        molt = r.clone();
        r["doing"].is_null() && r["queue"].as_array().is_some_and(|q| q.is_empty()) && r["recent"].as_array().is_some_and(|j| !j.is_empty())
    });
    let log = molt["log"].as_array().unwrap();
    assert!(!log.is_empty(), "Molt kept nothing: {molt}");
    let first = log.last().unwrap();
    assert_eq!(first["what"], "Moved 1 layer from b to a", "{molt}");
    assert!(first["after_speed"].as_f64().unwrap() >= first["before_speed"].as_f64().unwrap() * 1.05, "{molt}");
    assert_eq!(first["undone"], false);
    let tries = molt["last_run"]["tried"].as_array().unwrap();
    assert_eq!(tries[0]["outcome"], "kept", "{molt}");
    wait_ready("the tuned pipeline");
    let tuned = layout();
    // Molt may keep more changes after the first (another layer that measured faster), so only
    // the point of the test is checked: the slow device b ends with fewer layers than its 2.
    let on_b = tuned.iter().filter(|(n, _, _)| n == "b").map(|(_, s, e)| e - s).sum::<u64>();
    assert!(on_b < 2, "a layer moved off the slow device: {tuned:?}");
    assert_eq!(http(portal, "GET", "/api/pipeline", None).1["pipeline"]["tuned"], true, "the model shows it was tuned");
    assert_eq!(answer(), greedy, "a tuned model writes the same words");

    // Undo: back to the layout it had, the change marked undone.
    let id = first["id"].as_u64().unwrap();
    let (st, r) = http(portal, "POST", "/api/molt/undo", Some(json!({ "id": id })));
    assert_eq!(st, 200, "{r}");
    assert_eq!(r["reloading"], json!(["tiny.gguf"]), "{r}");
    wait_for("the model to go back", Duration::from_secs(240), &all, || {
        let (_, m) = http(portal, "GET", "/api/molt", None);
        let (_, p) = http(portal, "GET", "/api/pipeline", None);
        m["doing"].is_null() && p["ready"] == true && layout() == before
    });
    let (_, m) = http(portal, "GET", "/api/molt", None);
    assert!(m["log"].as_array().unwrap().iter().all(|c| c["undone"] == true), "{m}");
    assert_eq!(answer(), greedy);
}
