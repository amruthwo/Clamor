//! Writing a model's reply to a conversation, shared by the coordinator's dashboard (group and
//! personal chats) and a device's own dashboard (private chats, whose ends run on the device).
use clamor_engine_ggml::tools as tool_parse;
use clamor_engine_ggml::{encode_chat_opts, ChatMessage, ChatOptions, Sampling, Tokenizer};
use clamor_transport::stage::{DoneReason, Event, HeadHandle};
use serde::Serialize;
use std::sync::Arc;
use std::time::{Duration, Instant};

pub(crate) struct CancelOnDrop {
    head: HeadHandle,
    req: u64,
    done: bool,
}
impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if !self.done {
            self.head.cancel(self.req);
        }
    }
}

pub struct Run {
    pub tokens: Vec<u32>,
    pub done: &'static str,
    pub error: Option<String>,
    pub ms: u64,
    pub first_token_ms: Option<u64>,
    pub decode_tok_s: Option<f64>,
}

/// Submit a prompt to the head and collect the reply.
pub async fn run(head: HeadHandle, prompt: Vec<u32>, max_new: u32) -> Run {
    run_with(head, prompt, max_new, None, None, |_| {}).await
}

/// `run`, calling `on_token` with the tokens so far after each one, and stopping early (the
/// head cancels the request; what was written is kept) when `stop` is notified.
/// `sampling`: this request's own settings (only for pipelines whose devices all take them:
/// `Pipeline::request_settings`); None uses the pipeline's.
pub async fn run_with(head: HeadHandle, prompt: Vec<u32>, max_new: u32, stop: Option<Arc<tokio::sync::Notify>>, sampling: Option<clamor_engine_ggml::Sampling>, mut on_token: impl FnMut(&[u32])) -> Run {
    let t0 = Instant::now();
    let (req, mut rx) = head.submit_with(prompt, max_new, sampling.map(|s| s.to_params()));
    let mut guard = CancelOnDrop { head: head.clone(), req, done: false };
    let mut tokens = Vec::new();
    let mut first_ms = None;
    let mut stopping = false;
    let reason = loop {
        let stop_now = async {
            match (&stop, stopping) {
                (Some(s), false) => s.notified().await,
                _ => std::future::pending().await,
            }
        };
        tokio::select! {
            _ = stop_now => {
                stopping = true;
                head.cancel(req);
            }
            ev = tokio::time::timeout(Duration::from_secs(600), rx.recv()) => match ev {
                Err(_) => break DoneReason::Failed("timed out after 600 s without a token".into()),
                Ok(None) => break DoneReason::Failed("pipeline stopped".into()),
                Ok(Some(Event::Token { id, .. })) => {
                    first_ms.get_or_insert(t0.elapsed().as_millis() as u64);
                    tokens.push(id);
                    on_token(&tokens);
                }
                Ok(Some(Event::Done(r))) => break r,
            }
        }
    };
    guard.done = !matches!(reason, DoneReason::Failed(_));
    let ms = t0.elapsed().as_millis() as u64;
    let (done, error) = match reason {
        DoneReason::MaxTokens => ("max_tokens", None),
        DoneReason::Eos => ("eos", None),
        DoneReason::Cancelled => ("cancelled", None),
        DoneReason::Failed(e) => ("failed", Some(e)),
    };
    // Decode rate excludes the first token, which includes the whole prompt (prefill).
    let decode_tok_s = match (first_ms, tokens.len()) {
        (Some(f), n) if n > 1 && ms > f => Some((n - 1) as f64 / ((ms - f) as f64 / 1000.0)),
        _ => None,
    };
    Run { tokens, done, error, ms, first_token_ms: first_ms, decode_tok_s }
}

/// A reply being written: what it says so far, and the finished message at the end.
#[derive(Clone, Default, Serialize)]
pub struct Progress {
    pub text: String,
    pub tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub done: Option<crate::chats::ChatMsg>,
    /// What the reply is doing besides writing ("Searching the web for ...").
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    /// Online mode: the pages found so far.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub sources: Vec<crate::online::Source>,
}

/// A conversation the model is answering right now.
pub struct Generation {
    /// Who asked (they, or an admin, may stop it).
    pub asker: String,
    pub stop: Arc<tokio::sync::Notify>,
    pub progress: tokio::sync::watch::Receiver<Progress>,
}

/// Context kept free for the reply when old messages are dropped to fit.
pub const REPLY_ROOM: u32 = 2048;

/// Build the prompt for a conversation: the whole conversation, the oldest messages dropped
/// until it fits with room for a reply (and as a last resort the group's system note).
pub fn chat_prompt(tok: &Tokenizer, conv: &crate::chats::Conversation, n_ctx: u32) -> Result<Vec<u32>, String> {
    chat_prompt_opts(tok, conv, n_ctx, None)
}

/// `chat_prompt`, with thinking switched on or off (models whose template can).
pub fn chat_prompt_opts(tok: &Tokenizer, conv: &crate::chats::Conversation, n_ctx: u32, thinking: Option<bool>) -> Result<Vec<u32>, String> {
    fit_prompt(tok, crate::chats::model_messages(conv), &ChatOptions { tools: None, enable_thinking: thinking }, n_ctx)
}

/// How a person's chats pick words: the model family's recommended settings ("balanced"), or
/// steadier ("precise") or freer ("creative"). Thinking models get a presence penalty and
/// never pure greedy picking, which makes them think in circles (Qwen's own advice).
pub fn chat_sampling(model: &str, style: &str, thinking: bool) -> Sampling {
    let m = model.to_ascii_lowercase();
    let thinks = (m.contains("qwen3") && thinking) || m.contains("deepseek-r1") || m.contains("qwq");
    let mut s = if m.contains("qwen3") {
        if thinking {
            Sampling { temperature: 0.6, top_p: 0.95, top_k: 20, presence_penalty: 1.0, ..Default::default() }
        } else {
            Sampling { temperature: 0.7, top_p: 0.8, top_k: 20, presence_penalty: 1.0, ..Default::default() }
        }
    } else if thinks {
        Sampling { temperature: 0.6, top_p: 0.95, presence_penalty: 0.5, ..Default::default() }
    } else {
        Sampling { temperature: 0.7, top_p: 0.9, ..Default::default() }
    };
    match style {
        "precise" => s.temperature = if thinks { 0.3 } else { 0.0 },
        "creative" => {
            s.temperature = 1.0;
            s.top_p = 0.95;
        }
        _ => {}
    }
    s.seed = u64::from_le_bytes(crate::auth::random_bytes::<8>());
    s
}

/// `msgs` as a prompt (with `opts`: tools, thinking), the oldest messages dropped until it fits
/// with room for a reply.
pub fn fit_prompt(tok: &Tokenizer, mut msgs: Vec<ChatMessage>, opts: &ChatOptions, n_ctx: u32) -> Result<Vec<u32>, String> {
    let mut keep_system = usize::from(msgs.first().is_some_and(|m| m.role == "system"));
    // Keep room for the reply: thinking models write hundreds of words before they answer.
    let budget = n_ctx.saturating_sub(REPLY_ROOM.min(n_ctx / 2)) as usize;
    let prompt = loop {
        match encode_chat_opts(tok, &msgs, opts) {
            Ok(p) if p.len() <= budget => break p,
            Ok(_) if msgs.len() > keep_system + 1 => {
                msgs.remove(keep_system);
            }
            Ok(_) if keep_system == 1 => {
                msgs.remove(0);
                keep_system = 0;
            }
            Ok(p) => break p,
            Err(e) => return Err(e.to_string()),
        }
    };
    if prompt.len() as u32 >= n_ctx {
        return Err(format!("that message alone is longer than the model's context ({n_ctx} tokens)"));
    }
    Ok(prompt)
}

/// Write the reply to `conv` (whose prompt is `prompt`) in its own task: progress goes to `tx`
/// as it is written, `finish` gets the finished message (to save), then `tx` gets it too.
#[allow(clippy::too_many_arguments)]
pub fn spawn_reply(
    head: HeadHandle,
    tok: Arc<Tokenizer>,
    n_ctx: u32,
    prompt: Vec<u32>,
    conv: crate::chats::Conversation,
    stop: Arc<tokio::sync::Notify>,
    sampling: Option<Sampling>,
    tx: tokio::sync::watch::Sender<Progress>,
    finish: impl FnOnce(&crate::chats::ChatMsg) + Send + 'static,
) {
    tokio::spawn(async move {
        let room = n_ctx - prompt.len() as u32;
        let (tx2, tok2, conv2) = (tx.clone(), tok.clone(), conv.clone());
        // All the room the context has left: a fixed cap (it was 1024) stopped thinking models
        // before they had finished thinking, so they never answered.
        let r = run_with(head, prompt, room, Some(stop), sampling, move |tokens| {
            let text = crate::chats::tidy_reply(&conv2, &tok2.decode(tokens, true));
            tx2.send_replace(Progress { text, tokens: tokens.len() as u32, ..Default::default() });
        })
        .await;
        let text = crate::chats::tidy_reply(&conv, &tok.decode(&r.tokens, true));
        let at = clamor_proto::unix_now();
        let msg = match &r.error {
            Some(e) => crate::chats::ChatMsg { role: "assistant".into(), content: text, by: None, at, tok_s: None, error: Some(e.clone()), stopped: false, ..Default::default() },
            None => crate::chats::ChatMsg { role: "assistant".into(), content: text, by: None, at, tok_s: r.decode_tok_s.map(|s| s as f32), error: None, stopped: r.done == "cancelled", ..Default::default() },
        };
        finish(&msg);
        tx.send_replace(Progress { text: msg.content.clone(), tokens: r.tokens.len() as u32, done: Some(msg), ..Default::default() });
    });
}

/// `spawn_reply` in online mode: the model may call web_search (up to MAX_SEARCHES times);
/// each search's results go back to it as a tool result, and it carries on. The finished
/// message carries the sources. While searching, `Progress.status` says what for.
#[allow(clippy::too_many_arguments)]
pub fn spawn_reply_online(
    head: HeadHandle,
    tok: Arc<Tokenizer>,
    n_ctx: u32,
    conv: crate::chats::Conversation,
    stop: Arc<tokio::sync::Notify>,
    sampling: Option<Sampling>,
    thinking: Option<bool>,
    tx: tokio::sync::watch::Sender<Progress>,
    finish: impl FnOnce(&crate::chats::ChatMsg) + Send + 'static,
) {
    use crate::online::{self, Source};
    tokio::spawn(async move {
        let tools = online::tools();
        let mut msgs = crate::chats::model_messages(&conv);
        match msgs.first_mut() {
            Some(m) if m.role == "system" => m.content = format!("{}\n\n{}", m.content, online::system_note()),
            _ => msgs.insert(0, ChatMessage::new("system", &online::system_note())),
        }
        let mut sources: Vec<Source> = Vec::new();
        let mut searches = 0;
        let mut total_tokens = 0u32;
        let msg = loop {
            let prompt = match fit_prompt(&tok, msgs.clone(), &ChatOptions { tools: Some(tools.clone()), enable_thinking: thinking }, n_ctx) {
                Ok(p) => p,
                Err(e) => break failed(e),
            };
            let room = n_ctx.saturating_sub(prompt.len() as u32).max(1);
            let (tx2, tok2, conv2, srcs) = (tx.clone(), tok.clone(), conv.clone(), sources.clone());
            let r = run_with(head.clone(), prompt, room, Some(stop.clone()), sampling, move |tokens| {
                let text = tok2.decode(tokens, true);
                // A tool call is never shown as text.
                let visible = &text[..tool_parse::text_len_before_calls(&text)];
                tx2.send_replace(Progress { text: crate::chats::tidy_reply(&conv2, visible), tokens: tokens.len() as u32, sources: srcs.clone(), ..Default::default() });
            })
            .await;
            total_tokens += r.tokens.len() as u32;
            let text = tok.decode(&r.tokens, true);
            let parsed = tool_parse::parse(&text);
            let calls: Vec<_> = parsed.calls.into_iter().filter(|c| c.name == "web_search").collect();
            let at = clamor_proto::unix_now();
            if let Some(e) = r.error {
                break crate::chats::ChatMsg { role: "assistant".into(), content: crate::chats::tidy_reply(&conv, &parsed.content), at, error: Some(e), sources, ..Default::default() };
            }
            if calls.is_empty() || r.done == "cancelled" || searches >= online::MAX_SEARCHES {
                let content = if calls.is_empty() { text } else { parsed.content };
                break crate::chats::ChatMsg { role: "assistant".into(), content: crate::chats::tidy_reply(&conv, &content), at, tok_s: r.decode_tok_s.map(|s| s as f32), stopped: r.done == "cancelled", sources, ..Default::default() };
            }
            // The model asked to search: run the searches, hand it the results, and go on.
            let calls: Vec<_> = calls.into_iter().take(online::MAX_SEARCHES - searches).collect();
            let ids: Vec<String> = (0..calls.len()).map(|i| format!("call_{}", searches + i + 1)).collect();
            msgs.push(ChatMessage {
                role: "assistant".into(),
                content: parsed.content.clone(),
                tool_calls: Some(calls.iter().zip(&ids).map(|(c, id)| serde_json::json!({ "type": "function", "id": id, "function": { "name": c.name, "arguments": c.arguments } })).collect()),
                ..Default::default()
            });
            for (c, id) in calls.iter().zip(&ids) {
                let query = c.arguments.get("query").and_then(|q| q.as_str()).unwrap_or("").trim().to_string();
                tx.send_replace(Progress { status: Some(format!("Searching the web for \u{201c}{query}\u{201d}\u{2026}")), tokens: total_tokens, sources: sources.clone(), ..Default::default() });
                let q = query.clone();
                let found = tokio::task::spawn_blocking(move || if q.is_empty() { Err("no query given".to_string()) } else { online::search(&q) }).await.unwrap_or_else(|e| Err(e.to_string()));
                let result = match found {
                    Ok(hits) => {
                        let first = sources.len() + 1;
                        let t = online::results_text(&query, &hits, first);
                        sources.extend(hits);
                        t
                    }
                    Err(e) => format!("The search failed: {e}"),
                };
                msgs.push(ChatMessage { role: "tool".into(), content: result, tool_call_id: Some(id.clone()), name: Some("web_search".into()), ..Default::default() });
                searches += 1;
            }
        };
        finish(&msg);
        tx.send_replace(Progress { text: msg.content.clone(), tokens: total_tokens, done: Some(msg), ..Default::default() });
    });
}

/// A reply that could not even start: the finished message says why.
pub fn failed(reason: String) -> crate::chats::ChatMsg {
    crate::chats::ChatMsg { role: "assistant".into(), content: String::new(), by: None, at: clamor_proto::unix_now(), tok_s: None, error: Some(reason), stopped: false, ..Default::default() }
}

/// The asker's response: one JSON object per line, `{"text", "tokens"}` while the reply is
/// written, then `{"done": message}`. The reply goes on (and is saved) if the asker leaves.
pub fn progress_body(mut rx: tokio::sync::watch::Receiver<Progress>) -> axum::response::Response {
    use axum::response::IntoResponse;
    let (btx, brx) = tokio::sync::mpsc::channel::<Result<bytes::Bytes, std::convert::Infallible>>(16);
    tokio::spawn(async move {
        loop {
            let p = rx.borrow_and_update().clone();
            let finished = p.done.is_some();
            let mut line = serde_json::to_vec(&p).unwrap();
            line.push(b'\n');
            if (!p.text.is_empty() || p.status.is_some() || finished) && btx.send(Ok(line.into())).await.is_err() {
                return;
            }
            if finished || rx.changed().await.is_err() {
                return;
            }
        }
    });
    let body = axum::body::Body::from_stream(tokio_stream::wrappers::ReceiverStream::new(brx));
    ([(axum::http::header::CONTENT_TYPE, "application/x-ndjson"), (axum::http::header::CACHE_CONTROL, "no-cache")], body).into_response()
}
