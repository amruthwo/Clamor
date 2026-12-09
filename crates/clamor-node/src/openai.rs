//! An OpenAI-compatible API on the dashboard's ports (/v1), so tools made for OpenAI's API can
//! use the swarm: coding assistants, chat front ends, agent frameworks. Point them at
//! `http(s)://<coordinator>:7421/v1` (or, on a member device, its own `http://127.0.0.1:7421/v1`)
//! with an API key from Settings -> API keys.
//!
//! Supported: `GET /v1/models`, `POST /v1/chat/completions` (streaming or not; `max_tokens`,
//! `stop`, `stream_options.include_usage`). The swarm runs one model, so every request goes to
//! it whatever `model` says; sampling (temperature and so on) is the running model's.
//!
//! Tool calls: `tools` (functions) are described to the model by its own chat template; its
//! calls come back as `tool_calls` with `finish_reason: "tool_calls"`, streamed or not, and the
//! results go back as `role: "tool"` messages. `tool_choice: "none"` offers no tools. A model
//! whose template has no tool support answers 400 rather than ignoring the tools.
use crate::coordinator::Shared;
use axum::body::Body;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use clamor_engine_ggml::tools::{self as tool_parse, ToolCall};
use clamor_engine_ggml::{template_supports_tools, ChatMessage};
use clamor_proto::unix_now;
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::Arc;

/// The largest chat request: room for two pictures of the largest size kept, base64 in data:
/// URLs (a phone photo is often 3-5 MB, over the 2 MB servers allow by default).
pub const MAX_REQUEST: usize = 2 * (crate::pictures::MAX_BYTES * 4 / 3) + (1 << 20);

/// An error in OpenAI's shape.
pub fn error(status: StatusCode, message: &str, code: &str) -> Response {
    let kind = match status.as_u16() {
        401 => "authentication_error",
        403 => "permission_error",
        429 | 503 => "server_error",
        400..=499 => "invalid_request_error",
        _ => "server_error",
    };
    (status, Json(json!({ "error": { "message": message, "type": kind, "code": code } }))).into_response()
}

/// The name the API gives the model a request runs on: the one it asked for when that runs,
/// else the first running model.
fn model_name(shared: &Shared, asked: Option<&str>) -> Option<String> {
    let sw = shared.lock().unwrap();
    asked.and_then(|a| sw.model_named(a)).or_else(|| sw.pipeline()).map(|p| p.model.trim_end_matches(".gguf").to_string())
}

/// Every running model (apps pick one with "model").
pub async fn models(State(shared): State<Shared>) -> Json<Value> {
    let names: Vec<String> = shared.lock().unwrap().models().iter().map(|p| p.model.trim_end_matches(".gguf").to_string()).collect();
    let data: Vec<Value> = names.into_iter().map(|id| json!({ "id": id, "object": "model", "created": unix_now(), "owned_by": "clamor" })).collect();
    Json(json!({ "object": "list", "data": data }))
}

#[derive(Deserialize)]
pub struct ChatRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<Message>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    max_tokens: Option<u32>,
    #[serde(default)]
    max_completion_tokens: Option<u32>,
    #[serde(default)]
    stop: Option<Stop>,
    #[serde(default)]
    n: Option<u32>,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(flatten)]
    sampling: SamplingFields,
    /// Template switches, as other OpenAI-compatible servers take them: {"enable_thinking": false}.
    #[serde(default)]
    chat_template_kwargs: Option<Value>,
    /// OpenAI's reasoning effort, for models that take one (gpt-oss, Qwen3.8, Qwen4).
    #[serde(default)]
    reasoning_effort: Option<String>,
}

/// A request's reasoning effort in the template's words: OpenAI's low/medium/high mapped as in
/// the Answers card (Qwen4's "high" is its middle one), other values of its own as they are ("xhigh"), "minimal" as low; "none" or "off" switch thinking off (for
/// templates that can). Models without efforts ignore it. Err: a value the model can't take.
fn effort_of(tok: &clamor_engine_ggml::Tokenizer, want: Option<&str>) -> Result<(Option<String>, Option<bool>), String> {
    let Some(want) = want.map(str::trim).filter(|w| !w.is_empty()) else { return Ok((None, None)) };
    if matches!(want, "none" | "off") {
        return Ok((None, clamor_engine_ggml::template_can_skip_thinking(tok).then_some(false)));
    }
    let Some(levels) = clamor_engine_ggml::template_efforts(tok) else { return Ok((None, None)) };
    // OpenAI's words mean what Clamor's Less/Normal/More mean; others are the model's own.
    if !clamor_engine_ggml::EFFORTS.contains(&want) && levels.iter().any(|l| l == want) {
        return Ok((Some(want.to_string()), None));
    }
    let want = if want == "minimal" { "low" } else { want };
    match clamor_engine_ggml::effort_value(&levels, want) {
        Some(v) => Ok((Some(v), None)),
        None => Err(format!("reasoning_effort {want:?}: this model takes {}", levels.join(", "))),
    }
}

/// OpenAI's word-picking fields (and `top_k`, which many servers also take).
#[derive(Deserialize, Default)]
struct SamplingFields {
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<u32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
}

/// A request's own settings: the model family's recommended ones with whatever the request set
/// on top. None when it set nothing (the pipeline's settings), or when a device in the ring is
/// too old to take a request's settings.
fn sampling_of(shared: &Shared, asked: Option<&str>, f: &SamplingFields, thinking: bool) -> Option<clamor_engine_ggml::Sampling> {
    if f.temperature.is_none() && f.top_p.is_none() && f.top_k.is_none() && f.seed.is_none() && f.presence_penalty.is_none() && f.frequency_penalty.is_none() {
        return None;
    }
    let model = {
        let sw = shared.lock().unwrap();
        asked.and_then(|a| sw.model_named(a)).or_else(|| sw.pipeline()).filter(|p| p.request_settings).map(|p| p.model.clone())?
    };
    let mut s = crate::generate::chat_sampling(&model, "balanced", thinking);
    if let Some(t) = f.temperature {
        s.temperature = t.clamp(0.0, 2.0);
    }
    if let Some(p) = f.top_p {
        s.top_p = p.clamp(0.0, 1.0);
    }
    if let Some(k) = f.top_k {
        s.top_k = k;
    }
    if let Some(seed) = f.seed {
        s.seed = seed;
    }
    if let Some(p) = f.presence_penalty {
        s.presence_penalty = p.clamp(-2.0, 2.0);
    }
    if let Some(p) = f.frequency_penalty {
        s.frequency_penalty = p.clamp(-2.0, 2.0);
    }
    Some(s)
}

#[derive(Deserialize)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Stop {
    One(String),
    Many(Vec<String>),
}

#[derive(Deserialize)]
struct Message {
    role: String,
    #[serde(default)]
    content: Option<Value>,
    /// An assistant message's calls (OpenAI's shape: arguments as a JSON string).
    #[serde(default)]
    tool_calls: Option<Vec<Value>>,
    /// A tool result: which call it answers, and the tool.
    #[serde(default)]
    tool_call_id: Option<String>,
    #[serde(default)]
    name: Option<String>,
}

/// A message as the model's template takes it. OpenAI sends call arguments as a JSON string;
/// templates print them as an object (Hugging Face's shape).
fn chat_message(m: &Message, names: &std::collections::HashMap<String, String>) -> ChatMessage {
    let tool_calls = m.tool_calls.as_ref().map(|calls| {
        calls
            .iter()
            .map(|c| {
                let mut c = c.clone();
                if let Some(f) = c.get_mut("function") {
                    if let Some(Value::String(a)) = f.get("arguments") {
                        let parsed = serde_json::from_str::<Value>(a).unwrap_or_else(|_| Value::String(a.clone()));
                        f["arguments"] = parsed;
                    }
                }
                c
            })
            .collect()
    });
    // A tool result's name: given, or the name of the call it answers.
    let name = m.name.clone().or_else(|| m.tool_call_id.as_ref().and_then(|id| names.get(id).cloned()));
    ChatMessage { role: role_of(&m.role).into(), content: text_of(&m.content), tool_calls, tool_call_id: m.tool_call_id.clone(), name: if m.role == "tool" { name } else { None }, tools: None, pictures: Vec::new() }
}

/// Calls as OpenAI returns them: ids, and arguments as a JSON string.
fn openai_calls(calls: &[ToolCall]) -> Value {
    Value::from(
        calls
            .iter()
            .enumerate()
            .map(|(i, c)| {
                json!({
                    "index": i,
                    "id": format!("call_{}", hex::encode(crate::auth::random_bytes::<12>())),
                    "type": "function",
                    "function": { "name": c.name, "arguments": c.arguments.to_string() },
                })
            })
            .collect::<Vec<_>>(),
    )
}

/// A message's text: a string, or the text parts of a list of parts.
fn text_of(v: &Option<Value>) -> String {
    match v {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts.iter().filter_map(|p| p.get("text").and_then(Value::as_str)).collect::<Vec<_>>().join("\n"),
        _ => String::new(),
    }
}

/// A message's pictures: `image_url` parts with `data:` URLs (the coordinator does not fetch
/// web addresses for callers), as their bytes.
fn pictures_of(v: &Option<Value>) -> Result<Vec<Vec<u8>>, String> {
    use base64::Engine;
    let Some(Value::Array(parts)) = v else { return Ok(Vec::new()) };
    let mut out = Vec::new();
    for p in parts.iter().filter(|p| p.get("type").and_then(Value::as_str) == Some("image_url")) {
        let url = p.pointer("/image_url/url").or_else(|| p.get("image_url")).and_then(Value::as_str).unwrap_or_default();
        let Some(data) = url.strip_prefix("data:").and_then(|d| d.split_once(";base64,")).map(|(_, b)| b) else {
            return Err("pictures must be sent as data: URLs (base64); Clamor does not fetch web addresses".into());
        };
        let bytes = base64::engine::general_purpose::STANDARD.decode(data.trim()).map_err(|e| format!("a picture's data: URL is not valid base64: {e}"))?;
        if bytes.len() > crate::pictures::MAX_BYTES {
            return Err(format!("a picture is larger than {} MB", crate::pictures::MAX_BYTES >> 20));
        }
        out.push(bytes);
    }
    Ok(out)
}

/// The pictures of a request (`raw`: each message's), kept, counted into the messages, and laid
/// out in the prompt; then encoded. Err: a message for the caller.
async fn see(eyes: Option<crate::pictures::Eyes>, raw: Vec<Vec<Vec<u8>>>, tok: &clamor_engine_ggml::Tokenizer, msgs: &mut [ChatMessage], opts: &clamor_engine_ggml::ChatOptions, model: &str, n_ctx: u32) -> Result<(Vec<u32>, crate::generate::Seen), String> {
    let Some(eyes) = eyes else {
        return Err(format!("the running model ({model}) cannot see pictures: start one that can (Models: Find a model, Vision), with its image encoder"));
    };
    let mut refs = Vec::new();
    for (m, pics) in msgs.iter_mut().zip(raw) {
        for bytes in pics {
            let e = eyes.clone();
            let r = tokio::task::spawn_blocking(move || e.keep(&bytes, "picture")).await.map_err(|e| e.to_string())??;
            m.pictures.push(eyes.words(&r));
            refs.push(r);
        }
    }
    if refs.len() > 16 {
        return Err("up to 16 pictures in a request".into());
    }
    let (prompt, at) = clamor_engine_ggml::encode_chat_layout(tok, msgs, opts).map_err(|e| e.to_string())?;
    if prompt.len() as u32 >= n_ctx {
        return Err(format!("the messages and pictures are {} tokens; the context holds {n_ctx}", prompt.len()));
    }
    let rows = eyes.encode(&refs).await?;
    let grids = refs.iter().map(|r| eyes.grid(r)).collect();
    Ok((prompt, crate::generate::Seen { at, rows, grids }))
}

/// OpenAI's roles in the model's chat template: "developer" is a system prompt; "tool" (and
/// the older "function") is a tool's result.
fn role_of(r: &str) -> &'static str {
    match r {
        "system" | "developer" => "system",
        "assistant" => "assistant",
        "tool" | "function" => "tool",
        _ => "user",
    }
}

/// Where the reply stops: at the first stop string, if any.
fn cut(text: &str, stops: &[String]) -> Option<usize> {
    stops.iter().filter(|s| !s.is_empty()).filter_map(|s| text.find(s.as_str())).min()
}

/// How much of `text` is safe to send while more may follow: not a trailing part that could
/// still become a stop string, nor an unfinished character.
fn safe_len(text: &str, stops: &[String]) -> usize {
    let hold = stops.iter().map(|s| s.len().saturating_sub(1)).max().unwrap_or(0);
    let mut end = text.len().saturating_sub(hold);
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    let t = &text[..end];
    t.strip_suffix('\u{FFFD}').map(str::len).unwrap_or(end)
}

pub async fn chat_completions(State(shared): State<Shared>, body: axum::body::Bytes) -> Response {
    let mut req: ChatRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => return error(StatusCode::BAD_REQUEST, &format!("invalid request: {e}"), "invalid_request"),
    };
    if req.n.unwrap_or(1) != 1 {
        return error(StatusCode::BAD_REQUEST, "only n = 1 is supported", "unsupported");
    }
    if req.messages.is_empty() {
        return error(StatusCode::BAD_REQUEST, "messages is empty", "invalid_request");
    }
    // "auto": the running model that suits the last question (router.rs).
    if req.model.as_deref().is_some_and(crate::router::is_auto) {
        let question = req.messages.iter().rev().find(|m| m.role == "user").map(|m| text_of(&m.content)).unwrap_or_default();
        let history = req.messages.len();
        req.model = crate::router::choose(&shared.lock().unwrap(), &question, history).or(req.model);
    }
    let raw_pictures = match req.messages.iter().map(|m| pictures_of(&m.content)).collect::<Result<Vec<_>, _>>() {
        Ok(p) => p,
        Err(e) => return error(StatusCode::BAD_REQUEST, &e, "invalid_request"),
    };
    let has_pictures = raw_pictures.iter().any(|p| !p.is_empty());
    let (head, epoch, n_ctx, tok) = match crate::portal::ready_pipeline_for(&shared, req.model.as_deref()) {
        Ok(x) => x,
        Err((s, m)) => return error(s, &format!("{m} (start a model in Clamor: Models)"), "model_not_ready"),
    };
    let Some(tok) = tok else { return error(StatusCode::NOT_IMPLEMENTED, "this model's tokenizer is not supported yet", "unsupported") };
    let model = model_name(&shared, req.model.as_deref()).or(req.model.clone()).unwrap_or_default();
    // Tools, unless the caller said "none".
    let tools: Option<Value> = req.tools.clone().filter(|t| !t.is_empty() && req.tool_choice.as_ref().and_then(Value::as_str) != Some("none")).map(Value::from);
    let uses_tools = tools.is_some() || req.messages.iter().any(|m| m.role == "tool" || m.tool_calls.is_some());
    if uses_tools && !template_supports_tools(&tok) {
        return error(StatusCode::BAD_REQUEST, &format!("the running model ({model}) does not support tool calls: start one that does, such as Qwen3 or Llama 3.2"), "tools_unsupported");
    }
    let mut call_names = std::collections::HashMap::new();
    for m in &req.messages {
        for c in m.tool_calls.iter().flatten() {
            if let (Some(id), Some(name)) = (c.get("id").and_then(Value::as_str), c.pointer("/function/name").and_then(Value::as_str)) {
                call_names.insert(id.to_string(), name.to_string());
            }
        }
    }
    let mut msgs: Vec<ChatMessage> = req.messages.iter().map(|m| chat_message(m, &call_names)).collect();
    // Thinking on or off, for templates that can (chat_template_kwargs.enable_thinking).
    let enable_thinking = req.chat_template_kwargs.as_ref().and_then(|k| k.get("enable_thinking")).and_then(Value::as_bool).filter(|_| clamor_engine_ggml::template_can_skip_thinking(&tok));
    // How hard it thinks (reasoning_effort, or chat_template_kwargs.reasoning_effort).
    let want = req.reasoning_effort.as_deref().or_else(|| req.chat_template_kwargs.as_ref().and_then(|k| k.get("reasoning_effort")).and_then(Value::as_str));
    let (reasoning_effort, off) = match effort_of(&tok, want) {
        Ok(e) => e,
        Err(e) => return error(StatusCode::BAD_REQUEST, &e, "invalid_request"),
    };
    let enable_thinking = off.or(enable_thinking);
    let sampling = sampling_of(&shared, req.model.as_deref(), &req.sampling, enable_thinking != Some(false));
    let opts = clamor_engine_ggml::ChatOptions { tools: tools.clone(), enable_thinking, reasoning_effort };
    let (prompt, seen) = if has_pictures {
        match see(crate::pictures::Eyes::of(&shared, epoch), raw_pictures, &tok, &mut msgs, &opts, &model, n_ctx).await {
            Ok(x) => x,
            Err(e) => return error(StatusCode::BAD_REQUEST, &e, "invalid_request"),
        }
    } else {
        match clamor_engine_ggml::encode_chat_opts(&tok, &msgs, &opts) {
            Ok(p) => (p, Default::default()),
            Err(e) => return error(StatusCode::BAD_REQUEST, &e.to_string(), "invalid_request"),
        }
    };
    let room = n_ctx.saturating_sub(prompt.len() as u32);
    if room == 0 {
        return error(StatusCode::BAD_REQUEST, &format!("the messages are {} tokens; the context holds {n_ctx}", prompt.len()), "context_length_exceeded");
    }
    let max_new = req.max_completion_tokens.or(req.max_tokens).unwrap_or(room).clamp(1, room);
    let stops: Vec<String> = match req.stop {
        Some(Stop::One(s)) => vec![s],
        Some(Stop::Many(v)) => v.into_iter().take(4).collect(),
        None => Vec::new(),
    };
    let id = format!("chatcmpl-{}", hex::encode(crate::auth::random_bytes::<12>()));
    let created = unix_now();
    let prompt_tokens = prompt.len();
    let stop = Arc::new(tokio::sync::Notify::new());

    if !req.stream {
        let (tok2, stops2, stop2) = (tok.clone(), stops.clone(), stop.clone());
        let r = crate::generate::run_seeing(head, prompt, seen, max_new, Some(stop.clone()), sampling, Some(tok.clone()), move |t| {
            if !stops2.is_empty() && cut(&tok2.decode_reply(t), &stops2).is_some() {
                stop2.notify_one();
            }
        })
        .await;
        if let Some(e) = r.error {
            return error(StatusCode::INTERNAL_SERVER_ERROR, &e, "generation_failed");
        }
        let mut text = tok.decode_reply(&r.tokens);
        let hit = cut(&text, &stops);
        if let Some(at) = hit {
            text.truncate(at);
        }
        let mut finish = if r.done == "max_tokens" && hit.is_none() { "length" } else { "stop" };
        let mut message = json!({ "role": "assistant", "content": text });
        if tools.is_some() {
            let parsed = tool_parse::parse_with(&text, tools.as_ref());
            if !parsed.calls.is_empty() {
                let content = if parsed.content.is_empty() { Value::Null } else { Value::String(parsed.content) };
                message = json!({ "role": "assistant", "content": content, "tool_calls": openai_calls(&parsed.calls) });
                finish = "tool_calls";
            }
        }
        return Json(json!({
            "id": id, "object": "chat.completion", "created": created, "model": model,
            "choices": [{ "index": 0, "message": message, "finish_reason": finish }],
            "usage": { "prompt_tokens": prompt_tokens, "completion_tokens": r.tokens.len(), "total_tokens": prompt_tokens + r.tokens.len() },
        }))
        .into_response();
    }

    // Streaming: server-sent events, one chunk per piece of text, then [DONE].
    let include_usage = req.stream_options.is_some_and(|o| o.include_usage);
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Result<String, std::io::Error>>();
    let chunk = {
        let (id, model) = (id.clone(), model.clone());
        move |delta: Value, finish: Option<&str>| format!("data: {}\n\n", json!({ "id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [{ "index": 0, "delta": delta, "finish_reason": finish }] }))
    };
    let _ = tx.send(Ok(chunk(json!({ "role": "assistant", "content": "" }), None)));
    tokio::spawn(async move {
        let sent = Arc::new(std::sync::Mutex::new(0usize));
        let (tok2, stops2, stop2, tx2, sent2, chunk2) = (tok.clone(), stops.clone(), stop.clone(), tx.clone(), sent.clone(), chunk.clone());
        let with_tools = tools.is_some();
        let r = crate::generate::run_seeing(head, prompt, seen, max_new, Some(stop.clone()), sampling, Some(tok.clone()), move |t| {
            let text = tok2.decode_reply(t);
            let mut end = match cut(&text, &stops2) {
                Some(at) => {
                    stop2.notify_one();
                    at
                }
                None => safe_len(&text, &stops2),
            };
            // A tool call is sent whole at the end, never as text.
            if with_tools {
                end = end.min(tool_parse::text_len_before_calls(&text));
            }
            let mut s = sent2.lock().unwrap();
            if end > *s {
                let _ = tx2.send(Ok(chunk2(json!({ "content": &text[*s..end] }), None)));
                *s = end;
            }
        })
        .await;
        if let Some(e) = r.error {
            let _ = tx.send(Ok(format!("data: {}\n\n", json!({ "error": { "message": e, "type": "server_error", "code": "generation_failed" } }))));
        } else {
            // What was held back (it did not become a stop string, or was a tool call).
            let mut text = tok.decode_reply(&r.tokens);
            let hit = cut(&text, &stops);
            if let Some(at) = hit {
                text.truncate(at);
            }
            let s = *sent.lock().unwrap();
            let parsed = if tools.is_some() { tool_parse::parse_with(&text, tools.as_ref()) } else { Default::default() };
            // With calls, the text is the reply minus the calls (what was sent is its start).
            let rest = if parsed.calls.is_empty() { &text[s.min(text.len())..] } else { parsed.content.get(s..).unwrap_or("") };
            if !rest.is_empty() {
                let _ = tx.send(Ok(chunk(json!({ "content": rest }), None)));
            }
            let mut finish = if r.done == "max_tokens" && hit.is_none() { "length" } else { "stop" };
            if !parsed.calls.is_empty() {
                let _ = tx.send(Ok(chunk(json!({ "tool_calls": openai_calls(&parsed.calls) }), None)));
                finish = "tool_calls";
            }
            let _ = tx.send(Ok(chunk(json!({}), Some(finish))));
            if include_usage {
                let _ = tx.send(Ok(format!("data: {}\n\n", json!({ "id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [], "usage": { "prompt_tokens": prompt_tokens, "completion_tokens": r.tokens.len(), "total_tokens": prompt_tokens + r.tokens.len() } }))));
            }
        }
        let _ = tx.send(Ok("data: [DONE]\n\n".into()));
    });
    Response::builder()
        .header("content-type", "text/event-stream")
        .header("cache-control", "no-cache")
        .body(Body::from_stream(tokio_stream::wrappers::UnboundedReceiverStream::new(rx)))
        .unwrap()
}

// ---------------------------------------------------------------- /v1/completions

#[derive(Deserialize)]
pub struct CompletionRequest {
    #[serde(default)]
    model: Option<String>,
    /// Text the model continues (a string, or a list holding one).
    prompt: Value,
    /// Fill in the middle: text that comes after the gap (code completion).
    #[serde(default)]
    suffix: Option<String>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    max_tokens: Option<u32>,
    #[serde(default)]
    stop: Option<Stop>,
    #[serde(default)]
    n: Option<u32>,
    #[serde(default)]
    echo: bool,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(flatten)]
    sampling: SamplingFields,
}

/// The prompt as the model gets it. With a suffix: the model's fill-in-the-middle form, from
/// its own special tokens (Qwen2.5-Coder and Qwen3: <|fim_prefix|>...; StarCoder-style:
/// <fim_prefix>...; CodeLlama: <PRE> <SUF> <MID>), or None if the model has none.
pub fn fim_prompt(tok: &clamor_engine_ggml::Tokenizer, prefix: &str, suffix: &str) -> Option<String> {
    for (p, s, m) in [("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"), ("<fim_prefix>", "<fim_suffix>", "<fim_middle>"), ("<PRE>", "<SUF>", "<MID>")] {
        if tok.token_id(p).is_some() && tok.token_id(s).is_some() && tok.token_id(m).is_some() {
            return Some(if p == "<PRE>" { format!("{p} {prefix} {s}{suffix} {m}") } else { format!("{p}{prefix}{s}{suffix}{m}") });
        }
    }
    None
}

/// OpenAI's (legacy) completions API: a raw prompt, no chat template. Code completion in editors
/// (Continue's autocomplete, and others) uses it, with `suffix` for fill-in-the-middle or with
/// the model's FIM tokens already in the prompt.
pub async fn completions(State(shared): State<Shared>, body: axum::body::Bytes) -> Response {
    let mut req: CompletionRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => return error(StatusCode::BAD_REQUEST, &format!("invalid request: {e}"), "invalid_request"),
    };
    if req.n.unwrap_or(1) != 1 {
        return error(StatusCode::BAD_REQUEST, "only n = 1 is supported", "unsupported");
    }
    let prompt_text = match &req.prompt {
        Value::String(s) => s.clone(),
        Value::Array(a) if a.len() == 1 && a[0].is_string() => a[0].as_str().unwrap_or_default().to_string(),
        _ => return error(StatusCode::BAD_REQUEST, "prompt must be a string (or a list of one string)", "invalid_request"),
    };
    if req.model.as_deref().is_some_and(crate::router::is_auto) {
        req.model = crate::router::choose(&shared.lock().unwrap(), &prompt_text, 0).or(req.model);
    }
    let (head, _epoch, n_ctx, tok) = match crate::portal::ready_pipeline_for(&shared, req.model.as_deref()) {
        Ok(x) => x,
        Err((s, m)) => return error(s, &format!("{m} (start a model in Clamor: Models)"), "model_not_ready"),
    };
    let Some(tok) = tok else { return error(StatusCode::NOT_IMPLEMENTED, "this model's tokenizer is not supported yet", "unsupported") };
    let model = model_name(&shared, req.model.as_deref()).or(req.model.clone()).unwrap_or_default();
    let text = match req.suffix.as_deref().filter(|s| !s.is_empty()) {
        Some(suffix) => match fim_prompt(&tok, &prompt_text, suffix) {
            Some(t) => t,
            None => return error(StatusCode::BAD_REQUEST, &format!("the running model ({model}) cannot fill in the middle: use a coding model such as Qwen2.5-Coder"), "fim_unsupported"),
        },
        None => prompt_text.clone(),
    };
    // The caller's own text: its special tokens (FIM markers an editor wrote) count as such.
    let mut prompt = tok.encode(&text, true);
    if tok.add_bos {
        if let Some(b) = tok.bos.filter(|b| prompt.first() != Some(b)) {
            prompt.insert(0, b);
        }
    }
    let room = n_ctx.saturating_sub(prompt.len() as u32);
    if room == 0 || prompt.is_empty() {
        return error(StatusCode::BAD_REQUEST, &format!("the prompt is {} tokens; the context holds {n_ctx}", prompt.len()), "context_length_exceeded");
    }
    let max_new = req.max_tokens.unwrap_or(256).clamp(1, room);
    let sampling = sampling_of(&shared, req.model.as_deref(), &req.sampling, false);
    let stops: Vec<String> = match req.stop {
        Some(Stop::One(s)) => vec![s],
        Some(Stop::Many(v)) => v.into_iter().take(4).collect(),
        None => Vec::new(),
    };
    let echo = if req.echo { prompt_text } else { String::new() };
    let id = format!("cmpl-{}", hex::encode(crate::auth::random_bytes::<12>()));
    let created = unix_now();
    let prompt_tokens = prompt.len();
    let stop = Arc::new(tokio::sync::Notify::new());
    if !req.stream {
        let (tok2, stops2, stop2) = (tok.clone(), stops.clone(), stop.clone());
        let r = crate::generate::run_with(head, prompt, max_new, Some(stop.clone()), sampling, Some(tok.clone()), move |t| {
            if !stops2.is_empty() && cut(&tok2.decode(t, true), &stops2).is_some() {
                stop2.notify_one();
            }
        })
        .await;
        if let Some(e) = r.error {
            return error(StatusCode::INTERNAL_SERVER_ERROR, &e, "generation_failed");
        }
        let mut out = tok.decode(&r.tokens, true);
        let hit = cut(&out, &stops);
        if let Some(at) = hit {
            out.truncate(at);
        }
        let finish = if r.done == "max_tokens" && hit.is_none() { "length" } else { "stop" };
        return Json(json!({
            "id": id, "object": "text_completion", "created": created, "model": model,
            "choices": [{ "index": 0, "text": format!("{echo}{out}"), "logprobs": null, "finish_reason": finish }],
            "usage": { "prompt_tokens": prompt_tokens, "completion_tokens": r.tokens.len(), "total_tokens": prompt_tokens + r.tokens.len() },
        }))
        .into_response();
    }
    let include_usage = req.stream_options.is_some_and(|o| o.include_usage);
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Result<String, std::io::Error>>();
    let chunk = {
        let (id, model) = (id.clone(), model.clone());
        move |text: &str, finish: Option<&str>| format!("data: {}\n\n", json!({ "id": id, "object": "text_completion", "created": created, "model": model, "choices": [{ "index": 0, "text": text, "logprobs": null, "finish_reason": finish }] }))
    };
    if !echo.is_empty() {
        let _ = tx.send(Ok(chunk(&echo, None)));
    }
    tokio::spawn(async move {
        let sent = Arc::new(std::sync::Mutex::new(0usize));
        let (tok2, stops2, stop2, tx2, sent2, chunk2) = (tok.clone(), stops.clone(), stop.clone(), tx.clone(), sent.clone(), chunk.clone());
        let r = crate::generate::run_with(head, prompt, max_new, Some(stop.clone()), sampling, Some(tok.clone()), move |t| {
            let text = tok2.decode(t, true);
            let end = match cut(&text, &stops2) {
                Some(at) => {
                    stop2.notify_one();
                    at
                }
                None => safe_len(&text, &stops2),
            };
            let mut s = sent2.lock().unwrap();
            if end > *s {
                let _ = tx2.send(Ok(chunk2(&text[*s..end], None)));
                *s = end;
            }
        })
        .await;
        if let Some(e) = r.error {
            let _ = tx.send(Ok(format!("data: {}\n\n", json!({ "error": { "message": e, "type": "server_error", "code": "generation_failed" } }))));
        } else {
            let text = tok.decode(&r.tokens, true);
            let hit = cut(&text, &stops);
            let end = hit.unwrap_or(text.len());
            let s = *sent.lock().unwrap();
            if end > s {
                let _ = tx.send(Ok(chunk(&text[s..end], None)));
            }
            let finish = if r.done == "max_tokens" && hit.is_none() { "length" } else { "stop" };
            let _ = tx.send(Ok(chunk("", Some(finish))));
            if include_usage {
                let _ = tx.send(Ok(format!("data: {}\n\n", json!({ "id": id, "object": "text_completion", "created": created, "model": model, "choices": [], "usage": { "prompt_tokens": prompt_tokens, "completion_tokens": r.tokens.len(), "total_tokens": prompt_tokens + r.tokens.len() } }))));
            }
        }
        let _ = tx.send(Ok("data: [DONE]\n\n".into()));
    });
    Response::builder()
        .header("content-type", "text/event-stream")
        .header("cache-control", "no-cache")
        .body(Body::from_stream(tokio_stream::wrappers::UnboundedReceiverStream::new(rx)))
        .unwrap()
}

#[derive(Deserialize)]
pub struct EmbeddingRequest {
    #[serde(default)]
    model: Option<String>,
    input: Value,
    #[serde(default)]
    encoding_format: Option<String>,
    /// Shorter vectors (the first N numbers, scaled to length 1).
    #[serde(default)]
    dimensions: Option<usize>,
}

/// The texts of an embeddings request: one string or a list of them.
fn embedding_texts(input: &Value) -> Result<Vec<String>, String> {
    let token_ids = "send the text itself, not token ids: they are another model's numbers (LangChain: OpenAIEmbeddings(check_embedding_ctx_length=False))";
    match input {
        Value::String(s) => Ok(vec![s.clone()]),
        Value::Array(a) if a.iter().all(|v| v.is_string()) && !a.is_empty() => Ok(a.iter().map(|v| v.as_str().unwrap_or_default().to_string()).collect()),
        Value::Array(a) if a.iter().any(|v| v.is_number() || v.is_array()) => Err(token_ids.into()),
        _ => Err("input must be a string or a list of strings".into()),
    }
}

/// OpenAI's embeddings: `{"model": "...", "input": "text" | ["text", ...]}` -> one unit-length
/// vector per text, from a running embedding model (Qwen3-Embedding, EmbeddingGemma).
pub async fn embeddings(State(shared): State<Shared>, body: axum::body::Bytes) -> Response {
    let req: EmbeddingRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => return error(StatusCode::BAD_REQUEST, &format!("invalid request: {e}"), "invalid_request"),
    };
    let texts = match embedding_texts(&req.input) {
        Ok(t) => t,
        Err(m) => return error(StatusCode::BAD_REQUEST, &m, "invalid_request"),
    };
    let base64 = match req.encoding_format.as_deref() {
        None | Some("float") => false,
        Some("base64") => true,
        Some(other) => return error(StatusCode::BAD_REQUEST, &format!("encoding_format {other:?}: use float or base64"), "invalid_request"),
    };
    if req.dimensions == Some(0) {
        return error(StatusCode::BAD_REQUEST, "dimensions must be at least 1", "invalid_request");
    }
    let out = match crate::embeddings::embed(&shared, req.model.as_deref(), &texts).await {
        Ok(o) => o,
        Err((s, m)) => return error(s, &m, if s == StatusCode::SERVICE_UNAVAILABLE { "model_not_ready" } else { "embedding_failed" }),
    };
    let data: Vec<Value> = out
        .vectors
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let v = match req.dimensions {
                Some(d) => crate::embeddings::shorten(v, d),
                None => v.clone(),
            };
            let embedding = if base64 {
                use base64::Engine;
                json!(base64::engine::general_purpose::STANDARD.encode(v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()))
            } else {
                json!(v)
            };
            json!({ "object": "embedding", "index": i, "embedding": embedding })
        })
        .collect();
    Json(json!({ "object": "list", "data": data, "model": out.model, "usage": { "prompt_tokens": out.tokens, "total_tokens": out.tokens } })).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedding_inputs() {
        assert_eq!(embedding_texts(&json!("hi")).unwrap(), vec!["hi"]);
        assert_eq!(embedding_texts(&json!(["a", "b"])).unwrap(), vec!["a", "b"]);
        assert!(embedding_texts(&json!([1, 2, 3])).unwrap_err().contains("token ids"));
        assert!(embedding_texts(&json!([[1, 2]])).unwrap_err().contains("token ids"));
        assert!(embedding_texts(&json!([])).is_err());
        assert!(embedding_texts(&json!(5)).is_err());
    }

    #[test]
    fn stop_strings_and_held_back_text() {
        let stops = vec!["\nUser:".to_string()];
        assert_eq!(cut("Hello\nUser: hi", &stops), Some(5));
        assert_eq!(cut("Hello", &stops), None);
        // "Hello\nUs" could still become "\nUser:": hold back the last 5 bytes.
        assert_eq!(safe_len("Hello\nUs", &stops), 3);
        assert_eq!(safe_len("Hello", &[]), 5);
        assert_eq!(safe_len("café", &[]), "café".len());
        assert_eq!(safe_len("ab\u{FFFD}", &[]), 2, "an unfinished character waits");
    }

    /// OpenAI's call arguments (a JSON string) become an object for the template; a tool result
    /// gets the name of the call it answers.
    #[test]
    fn tool_messages_take_the_templates_shape() {
        let call: Message = serde_json::from_value(json!({ "role": "assistant", "content": null, "tool_calls": [{ "id": "c1", "type": "function", "function": { "name": "get_weather", "arguments": "{\"city\": \"Paris\"}" } }] })).unwrap();
        let names = std::collections::HashMap::from([("c1".to_string(), "get_weather".to_string())]);
        let m = chat_message(&call, &names);
        assert_eq!(m.tool_calls.unwrap()[0]["function"]["arguments"], json!({ "city": "Paris" }));
        let result: Message = serde_json::from_value(json!({ "role": "tool", "tool_call_id": "c1", "content": "21 C" })).unwrap();
        let m = chat_message(&result, &names);
        assert_eq!((m.role.as_str(), m.name.as_deref(), m.content.as_str()), ("tool", Some("get_weather"), "21 C"));
        let calls = openai_calls(&[ToolCall { name: "f".into(), arguments: json!({ "a": 1 }) }]);
        assert_eq!(calls[0]["function"]["arguments"], "{\"a\":1}", "arguments go back as a JSON string");
        assert!(calls[0]["id"].as_str().unwrap().starts_with("call_"));
    }

    #[test]
    fn message_content_and_roles() {
        assert_eq!(text_of(&Some(json!("hi"))), "hi");
        assert_eq!(text_of(&Some(json!([{ "type": "text", "text": "a" }, { "type": "image_url", "image_url": {} }, { "type": "text", "text": "b" }]))), "a\nb");
    }

    #[test]
    fn pictures_come_as_data_urls_only() {
        let ok = Some(json!([{ "type": "text", "text": "what is it?" }, { "type": "image_url", "image_url": { "url": "data:image/png;base64,aGVsbG8=" } }]));
        assert_eq!(pictures_of(&ok).unwrap(), vec![b"hello".to_vec()]);
        assert!(pictures_of(&Some(json!("just text"))).unwrap().is_empty());
        // The coordinator never fetches a web address for a caller.
        let web = Some(json!([{ "type": "image_url", "image_url": { "url": "http://192.168.1.1/admin.png" } }]));
        assert!(pictures_of(&web).unwrap_err().contains("data: URLs"));
        let bad = Some(json!([{ "type": "image_url", "image_url": { "url": "data:image/png;base64,@@@" } }]));
        assert!(pictures_of(&bad).is_err());
        assert_eq!(text_of(&None), "");
        assert_eq!((role_of("developer"), role_of("tool"), role_of("assistant"), role_of("user")), ("system", "tool", "assistant", "user"));
    }
}
