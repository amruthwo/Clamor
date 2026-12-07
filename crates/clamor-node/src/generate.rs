//! Writing a model's reply to a conversation, shared by the coordinator's dashboard (group and
//! personal chats) and a device's own dashboard (private chats, whose ends run on the device).
use clamor_engine_ggml::tools as tool_parse;
use clamor_engine_ggml::{ChatMessage, ChatOptions, Sampling, Tokenizer};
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

/// Invisible (control) tokens in a row after which a reply is stopped as broken. Real replies
/// write a few at most (a tool call's markers, the end of a turn); a model whose numbers broke
/// down wrote `<pad>` until the context filled (Gemma 3 split in 0.9.8): a chat that looked frozen.
pub const INVISIBLE_RUN: usize = 32;

/// How many invisible tokens in a row the reply ends with after `id`.
fn next_invisible_run(tok: Option<&Tokenizer>, run: usize, id: u32) -> usize {
    if tok.is_some_and(|t| t.is_control(id)) {
        run + 1
    } else {
        0
    }
}

/// Submit a prompt to the head and collect the reply.
pub async fn run(head: HeadHandle, prompt: Vec<u32>, max_new: u32, tok: Option<Arc<Tokenizer>>) -> Run {
    run_with(head, prompt, max_new, None, None, tok, |_| {}).await
}

/// `run`, calling `on_token` with the tokens so far after each one, and stopping early (the
/// head cancels the request; what was written is kept) when `stop` is notified.
/// `sampling`: this request's own settings (only for pipelines whose devices all take them:
/// `Pipeline::request_settings`); None uses the pipeline's. `tok`: the model's tokenizer, to stop
/// a reply that writes `INVISIBLE_RUN` invisible tokens in a row (None: token-id requests).
#[allow(clippy::too_many_arguments)]
pub async fn run_with(head: HeadHandle, prompt: Vec<u32>, max_new: u32, stop: Option<Arc<tokio::sync::Notify>>, sampling: Option<clamor_engine_ggml::Sampling>, tok: Option<Arc<Tokenizer>>, on_token: impl FnMut(&[u32])) -> Run {
    run_seeing(head, prompt, Seen::default(), max_new, stop, sampling, tok, on_token).await
}

/// `run_with`, with pictures in the prompt.
#[allow(clippy::too_many_arguments)]
pub async fn run_seeing(head: HeadHandle, prompt: Vec<u32>, seen: Seen, max_new: u32, stop: Option<Arc<tokio::sync::Notify>>, sampling: Option<clamor_engine_ggml::Sampling>, tok: Option<Arc<Tokenizer>>, mut on_token: impl FnMut(&[u32])) -> Run {
    let t0 = Instant::now();
    let (req, mut rx) = head.submit_full(prompt, max_new, seen.params(sampling), seen.inputs());
    let mut guard = CancelOnDrop { head: head.clone(), req, done: false };
    let mut tokens = Vec::new();
    let mut first_ms = None;
    let mut stopping = false;
    let mut invisible = 0usize;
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
                    invisible = next_invisible_run(tok.as_deref(), invisible, id);
                    if invisible >= INVISIBLE_RUN {
                        head.cancel(req);
                        tokens.truncate(tokens.len() - invisible);
                        break DoneReason::Failed(format!("the model wrote {INVISIBLE_RUN} invisible tokens in a row and was stopped (its numbers may have broken down)"));
                    }
                }
                Ok(Some(Event::Done(r))) => break r,
                Ok(Some(Event::Vector(_))) => break DoneReason::Failed("this is an embedding model: it makes vectors, not text".into()),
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
    /// A tool the model wants to use that changes something: waiting for Allow or Deny.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub approval: Option<serde_json::Value>,
}

/// A conversation the model is answering right now.
pub struct Generation {
    /// Who asked (they, or an admin, may stop it).
    pub asker: String,
    pub stop: Arc<tokio::sync::Notify>,
    pub progress: tokio::sync::watch::Receiver<Progress>,
    /// A tool call waiting for the asker's Allow or Deny: its id, and where to send the answer.
    pub approval: Approval,
}

pub type Approval = Arc<std::sync::Mutex<Option<(String, tokio::sync::oneshot::Sender<bool>)>>>;

/// Context kept free for the reply when old messages are dropped to fit.
pub const REPLY_ROOM: u32 = 2048;

/// Build the prompt for a conversation: the whole conversation, the oldest messages dropped
/// until it fits with room for a reply (and as a last resort the group's system note).
pub fn chat_prompt(tok: &Tokenizer, conv: &crate::chats::Conversation, n_ctx: u32) -> Result<Vec<u32>, String> {
    chat_prompt_opts(tok, conv, n_ctx, &Think::default())
}

/// How the model thinks for one reply: thinking on or off (templates that can switch it) and
/// how hard (templates that take a reasoning effort, in their own words).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Think {
    pub on: Option<bool>,
    pub effort: Option<String>,
}

impl Think {
    /// A person's choices, kept to what this model's template takes.
    pub fn for_model(tok: &Tokenizer, on: bool, effort: Option<&str>) -> Think {
        let effort = effort.and_then(|e| clamor_engine_ggml::template_efforts(tok).and_then(|l| clamor_engine_ggml::effort_value(&l, e)));
        Think { on: clamor_engine_ggml::template_can_skip_thinking(tok).then_some(on), effort }
    }
    pub fn opts(&self, tools: Option<serde_json::Value>) -> ChatOptions {
        ChatOptions { tools, enable_thinking: self.on, reasoning_effort: self.effort.clone() }
    }
}

/// `chat_prompt`, with thinking switched on or off and its effort (models whose template can).
pub fn chat_prompt_opts(tok: &Tokenizer, conv: &crate::chats::Conversation, n_ctx: u32, think: &Think) -> Result<Vec<u32>, String> {
    fit_prompt(tok, crate::chats::model_messages(conv), &think.opts(None), n_ctx)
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

/// The longest prompt for a context of `n_ctx`: the rest is room for the reply.
pub fn prompt_budget(n_ctx: u32) -> usize {
    n_ctx.saturating_sub(REPLY_ROOM.min(n_ctx / 2)) as usize
}

/// `msgs` as a prompt (with `opts`: tools, thinking), the oldest messages dropped until it fits
/// with room for a reply.
pub fn fit_prompt(tok: &Tokenizer, msgs: Vec<ChatMessage>, opts: &ChatOptions, n_ctx: u32) -> Result<Vec<u32>, String> {
    let n = msgs.len();
    fit_prompt_seeing(tok, msgs, vec![Vec::new(); n], opts, n_ctx).map(|(p, _)| p)
}

/// `fit_prompt` for messages with pictures (`pics`: each message's, in order): the prompt, and
/// the pictures that fit with where their image words are.
pub fn fit_prompt_seeing(tok: &Tokenizer, mut msgs: Vec<ChatMessage>, mut pics: Vec<Vec<crate::pictures::PictureRef>>, opts: &ChatOptions, n_ctx: u32) -> Result<(Vec<u32>, Vec<(std::ops::Range<u32>, crate::pictures::PictureRef)>), String> {
    let mut keep_system = usize::from(msgs.first().is_some_and(|m| m.role == "system"));
    // Keep room for the reply: thinking models write hundreds of words before they answer.
    let budget = prompt_budget(n_ctx);
    let drop = |msgs: &mut Vec<ChatMessage>, pics: &mut Vec<Vec<crate::pictures::PictureRef>>, i: usize| {
        msgs.remove(i);
        pics.remove(i);
    };
    let (prompt, spans) = loop {
        match clamor_engine_ggml::encode_chat_layout(tok, &msgs, opts) {
            Ok((p, s)) if p.len() <= budget => break (p, s),
            Ok(_) if msgs.len() > keep_system + 1 => {
                drop(&mut msgs, &mut pics, keep_system);
                // A conversation starts with the person, never with a reply to a question no
                // longer there (strict templates such as Gemma 3's refuse that).
                while msgs.len() > keep_system + 1 && msgs[keep_system].role != "user" {
                    drop(&mut msgs, &mut pics, keep_system);
                }
            }
            Ok(_) if keep_system == 1 => {
                drop(&mut msgs, &mut pics, 0);
                keep_system = 0;
            }
            Ok((p, s)) => break (p, s),
            Err(e) => return Err(e.to_string()),
        }
    };
    if prompt.len() as u32 >= n_ctx {
        return Err(format!("that message alone is longer than the model's context ({n_ctx} tokens)"));
    }
    // The pictures in the prompt are those of the messages kept, in order (joining turns keeps
    // their order too).
    let kept: Vec<crate::pictures::PictureRef> = pics.into_iter().flatten().collect();
    if kept.len() != spans.len() {
        return Err("the pictures did not fit the chat template".into());
    }
    Ok((prompt, spans.into_iter().zip(kept).collect()))
}

/// A request's pictures: where their image words go, and the words (the encoder's rows).
#[derive(Clone, Default)]
pub struct Seen {
    pub at: Vec<std::ops::Range<u32>>,
    pub rows: Vec<Arc<Vec<f32>>>,
    /// Each picture's grid of image words (columns, rows), when the model needs it (Qwen3-VL).
    pub grids: Vec<Option<(u32, u32)>>,
}

impl Seen {
    /// The request's settings with the pictures' places added (every stage reads them).
    fn params(&self, sampling: Option<Sampling>) -> Option<bytes::Bytes> {
        if self.at.is_empty() {
            return sampling.map(|s| s.to_params());
        }
        let mut v = sampling.map(|s| serde_json::to_value(s).unwrap_or_default()).unwrap_or_else(|| serde_json::json!({}));
        let place = |(i, r): (usize, &std::ops::Range<u32>)| match self.grids.get(i).copied().flatten() {
            Some((nx, ny)) => serde_json::json!([r.start, r.end, nx, ny]),
            None => serde_json::json!([r.start, r.end]),
        };
        v["pictures"] = serde_json::json!(self.at.iter().enumerate().map(place).collect::<Vec<_>>());
        Some(serde_json::to_vec(&v).unwrap_or_default().into())
    }
    fn inputs(&self) -> Vec<clamor_transport::stage::InputRows> {
        self.at.iter().zip(&self.rows).map(|(r, rows)| clamor_transport::stage::InputRows { at: r.start, rows: rows.as_ref().clone() }).collect()
    }
}

/// Write the reply to `conv` (whose prompt is `prompt`) in its own task: progress goes to `tx`
/// as it is written, `finish` gets the finished message (to save), then `tx` gets it too.
#[allow(clippy::too_many_arguments)]
pub fn spawn_reply(
    head: HeadHandle,
    tok: Arc<Tokenizer>,
    n_ctx: u32,
    prompt: Vec<u32>,
    seen: Seen,
    conv: crate::chats::Conversation,
    stop: Arc<tokio::sync::Notify>,
    sampling: Option<Sampling>,
    tx: tokio::sync::watch::Sender<Progress>,
    finish: impl FnOnce(&mut crate::chats::ChatMsg) + Send + 'static,
) {
    tokio::spawn(async move {
        let room = n_ctx - prompt.len() as u32;
        let opened = prompt_opens_thinking(&tok, &prompt);
        let (tx2, tok2, conv2) = (tx.clone(), tok.clone(), conv.clone());
        // All the room the context has left: a fixed cap (it was 1024) stopped thinking models
        // before they had finished thinking, so they never answered.
        let r = run_seeing(head, prompt, seen, room, Some(stop), sampling, Some(tok.clone()), move |tokens| {
            let text = crate::chats::tidy_reply(&conv2, &with_opening(opened, tok2.decode_reply(tokens)));
            tx2.send_replace(Progress { text, tokens: tokens.len() as u32, ..Default::default() });
        })
        .await;
        let text = crate::chats::tidy_reply(&conv, &with_opening(opened, tok.decode_reply(&r.tokens)));
        let at = clamor_proto::unix_now();
        let mut msg = match &r.error {
            Some(e) => crate::chats::ChatMsg { role: "assistant".into(), content: text, by: None, at, tok_s: None, error: Some(e.clone()), stopped: false, ..Default::default() },
            None => crate::chats::ChatMsg { role: "assistant".into(), content: text, by: None, at, tok_s: r.decode_tok_s.map(|s| s as f32), error: None, stopped: r.done == "cancelled", ..Default::default() },
        };
        finish(&mut msg);
        tx.send_replace(Progress { text: msg.content.clone(), tokens: r.tokens.len() as u32, done: Some(msg), ..Default::default() });
    });
}

/// Tools a reply may use: web search (online mode) and the tools of the person's MCP servers.
pub struct ReplyTools {
    pub online: bool,
    /// The MCP servers' tools, and the manager that calls them.
    pub mcp: Vec<crate::mcp::ToolInfo>,
    pub mcp_names: std::collections::HashMap<String, String>,
    pub manager: Option<Arc<std::sync::Mutex<crate::mcp::Manager>>>,
    /// Where an Allow or Deny for a tool that changes something arrives.
    pub approval: Approval,
}

/// Tool rounds one reply may take (each round: the model writes, its calls run).
pub const MAX_TOOL_ROUNDS: usize = 8;
/// How long a tool call waits for the asker's Allow or Deny.
const APPROVAL_WAIT: std::time::Duration = std::time::Duration::from_secs(300);

/// What the model is told about the servers' tools.
const MCP_NOTE: &str = "You can use the tools you are given to act for the person or look things up. Call a tool only when it helps with what they asked; tell them what you did and what came back.";

/// The tools of the servers a person turned on, connecting to each as needed (a server that
/// cannot be reached is left out). Returns the tools and the servers' names by id.
pub async fn mcp_tools(manager: &std::sync::Mutex<crate::mcp::Manager>, ids: &[String]) -> (Vec<crate::mcp::ToolInfo>, std::collections::HashMap<String, String>) {
    let mut tools = Vec::new();
    let mut names = std::collections::HashMap::new();
    for id in ids {
        let Some(cfg) = manager.lock().unwrap().config(id) else { continue };
        match crate::mcp::conn(manager, id).await {
            Ok(c) => {
                tools.extend(c.tools().iter().cloned());
                names.insert(id.clone(), cfg.name);
            }
            Err(e) => eprintln!("tool server {id} not reachable: {e}"),
        }
    }
    (tools, names)
}

/// `spawn_reply` with tools: the model may call web_search (online mode, up to MAX_SEARCHES
/// times) and the person's MCP tools; each result goes back to it and it carries on. A tool that
/// may change something waits for the asker's Allow (`Progress.approval`). The finished message
/// carries the sources. While a tool runs, `Progress.status` says what it does.
#[allow(clippy::too_many_arguments)]
pub fn spawn_reply_online(
    head: HeadHandle,
    tok: Arc<Tokenizer>,
    n_ctx: u32,
    conv: crate::chats::Conversation,
    stop: Arc<tokio::sync::Notify>,
    rt: ReplyTools,
    sampling: Option<Sampling>,
    think: Think,
    tx: tokio::sync::watch::Sender<Progress>,
    finish: impl FnOnce(&mut crate::chats::ChatMsg) + Send + 'static,
) {
    use crate::online::{self, Source};
    tokio::spawn(async move {
        let mut list: Vec<serde_json::Value> = if rt.online { online::tools().as_array().cloned().unwrap_or_default() } else { Vec::new() };
        list.extend(rt.mcp.iter().map(|t| t.openai()));
        let tools = serde_json::Value::Array(list);
        let mut note = String::new();
        if rt.online {
            note.push_str(&online::system_note());
        }
        if !rt.mcp.is_empty() {
            if !note.is_empty() {
                note.push_str("\n\n");
            }
            note.push_str(MCP_NOTE);
        }
        let mut msgs = crate::chats::model_messages(&conv);
        match msgs.first_mut() {
            Some(m) if m.role == "system" => m.content = format!("{}\n\n{}", m.content, note),
            _ => msgs.insert(0, ChatMessage::new("system", &note)),
        }
        let mut sources: Vec<Source> = Vec::new();
        let mut used: Vec<crate::chats::ToolUse> = Vec::new();
        let mut searches = 0;
        let mut rounds = 0;
        let mut total_tokens = 0u32;
        let mut msg = loop {
            let prompt = match fit_prompt(&tok, msgs.clone(), &think.opts(Some(tools.clone())), n_ctx) {
                Ok(p) => p,
                Err(e) => break failed(e),
            };
            let room = n_ctx.saturating_sub(prompt.len() as u32).max(1);
            let opened = prompt_opens_thinking(&tok, &prompt);
            let (tx2, tok2, conv2, srcs) = (tx.clone(), tok.clone(), conv.clone(), sources.clone());
            let prompt_again = prompt.clone();
            let (tx3, tok3, conv3, srcs3) = (tx.clone(), tok.clone(), conv.clone(), sources.clone());
            let mut r = run_with(head.clone(), prompt, room, Some(stop.clone()), sampling, Some(tok.clone()), move |tokens| {
                let text = with_opening(opened, tok2.decode_reply(tokens));
                // A tool call is never shown as text.
                let visible = &text[..tool_parse::text_len_before_calls(&text)];
                tx2.send_replace(Progress { text: crate::chats::tidy_reply(&conv2, visible), tokens: tokens.len() as u32, sources: srcs.clone(), ..Default::default() });
            })
            .await;
            total_tokens += r.tokens.len() as u32;
            let mut text = with_opening(opened, tok.decode_reply(&r.tokens));
            // Small thinking models sometimes end their turn halfway through thinking (seen after a
            // tool result): close the thinking for them and let them write the answer.
            if r.done == "eos" && r.error.is_none() && unfinished_thinking(&text) {
                let close = "\n</think>\n\n";
                let mut again = prompt_again;
                again.extend_from_slice(&r.tokens);
                again.extend(tok.encode(close, true));
                let room = n_ctx.saturating_sub(again.len() as u32);
                if room > 16 {
                    let before = format!("{text}{close}");
                    let b2 = before.clone();
                    let more = run_with(head.clone(), again, room, Some(stop.clone()), sampling, Some(tok.clone()), move |tokens| {
                        let t = format!("{b2}{}", tok3.decode_reply(tokens));
                        let visible = &t[..tool_parse::text_len_before_calls(&t)];
                        tx3.send_replace(Progress { text: crate::chats::tidy_reply(&conv3, visible), tokens: tokens.len() as u32, sources: srcs3.clone(), ..Default::default() });
                    })
                    .await;
                    total_tokens += more.tokens.len() as u32;
                    text = format!("{before}{}", tok.decode(&more.tokens, true));
                    r = more;
                }
            }
            let parsed = tool_parse::parse_with(&text, Some(&tools));
            // Every call gets an answer: small models sometimes drop the server prefix (resolved when
            // unambiguous) or make a name up (told which tools there are).
            let calls: Vec<_> = if rt.online || !rt.mcp.is_empty() { parsed.calls } else { Vec::new() };
            let at = clamor_proto::unix_now();
            if let Some(e) = r.error {
                break crate::chats::ChatMsg { role: "assistant".into(), content: crate::chats::tidy_reply(&conv, &parsed.content), at, error: Some(e), sources, tools: used, ..Default::default() };
            }
            rounds += 1;
            if calls.is_empty() || r.done == "cancelled" || rounds > MAX_TOOL_ROUNDS {
                let content = if calls.is_empty() { text } else { parsed.content };
                break crate::chats::ChatMsg { role: "assistant".into(), content: crate::chats::tidy_reply(&conv, &content), at, tok_s: r.decode_tok_s.map(|s| s as f32), stopped: r.done == "cancelled", sources, tools: used, ..Default::default() };
            }
            // The model asked for tools: run them, hand it the results, and go on.
            // At least 9 letters and digits: Mistral's template refuses shorter ids ("call_1_1").
            let ids: Vec<String> = (0..calls.len()).map(|i| tool_call_id(rounds, i)).collect();
            msgs.push(ChatMessage {
                role: "assistant".into(),
                content: parsed.content.clone(),
                tool_calls: Some(calls.iter().zip(&ids).map(|(c, id)| serde_json::json!({ "type": "function", "id": id, "function": { "name": c.name, "arguments": c.arguments } })).collect()),
                ..Default::default()
            });
            for (c, id) in calls.iter().zip(&ids) {
                if c.name != "web_search" || !rt.online {
                    let Some(t) = find_tool(&rt.mcp, &c.name) else {
                        let mut names: Vec<&str> = rt.mcp.iter().map(|t| t.name.as_str()).collect();
                        if rt.online {
                            names.push("web_search");
                        }
                        let result = format!("There is no tool called {}. The tools are: {}.", c.name, names.join(", "));
                        msgs.push(ChatMessage { role: "tool".into(), content: result, tool_call_id: Some(id.clone()), name: Some(c.name.clone()), ..Default::default() });
                        continue;
                    };
                    let server = rt.mcp_names.get(&t.server).cloned().unwrap_or_else(|| t.server.clone());
                    let mut outcome = "ran";
                    let result = if !t.read_only && !ask_approval(&rt.approval, &tx, &stop, id, &server, t, &c.arguments, total_tokens, &sources).await {
                        outcome = "denied";
                        "DENIED: the person did not allow this. Nothing was done. Tell them it was not done; do not try again.".to_string()
                    } else {
                        tx.send_replace(Progress { status: Some(format!("Using {server}: {}\u{2026}", t.tool)), tokens: total_tokens, sources: sources.clone(), ..Default::default() });
                        match (rt.manager.as_ref(), crate::mcp::Manager::split_name(t)) {
                            (Some(m), (sid, tool)) => match crate::mcp::conn(m, &sid).await {
                                Ok(conn) => match conn.call(&tool, c.arguments.clone()).await {
                                    Ok((text, false)) => text,
                                    Ok((text, true)) => {
                                        outcome = "failed";
                                        format!("The tool reported an error: {text}")
                                    }
                                    Err(e) => {
                                        outcome = "failed";
                                        m.lock().unwrap().failed(&sid, e.clone());
                                        format!("The tool could not be used: {e}")
                                    }
                                },
                                Err(e) => {
                                    outcome = "failed";
                                    format!("The tool could not be used: {e}")
                                }
                            },
                            (None, _) => {
                                outcome = "failed";
                                "Tools are not available here.".to_string()
                            }
                        }
                    };
                    used.push(crate::chats::ToolUse { server: server.clone(), tool: t.tool.clone(), outcome: outcome.into() });
                    msgs.push(ChatMessage { role: "tool".into(), content: result, tool_call_id: Some(id.clone()), name: Some(c.name.clone()), ..Default::default() });
                    continue;
                }
                if searches >= online::MAX_SEARCHES {
                    msgs.push(ChatMessage { role: "tool".into(), content: "No more searches for this answer: answer from what you found.".into(), tool_call_id: Some(id.clone()), name: Some("web_search".into()), ..Default::default() });
                    continue;
                }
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
        finish(&mut msg);
        tx.send_replace(Progress { text: msg.content.clone(), tokens: total_tokens, done: Some(msg), ..Default::default() });
    });
}

/// The reply opened a thinking block and never closed it.
/// The id of the `i`-th tool call in a reply's `round`: 9 letters and digits ("call01001"), which
/// every chat template accepts (Mistral's needs at least 9 characters).
pub fn tool_call_id(round: usize, i: usize) -> String {
    format!("call{:02}{:03}", round % 100, (i + 1) % 1000)
}

/// The prompt ends by opening a thinking block (R1 distills always; Qwen3.5 with thinking on), so
/// the reply holds only the closing "</think>".
pub fn prompt_opens_thinking(tok: &Tokenizer, prompt: &[u32]) -> bool {
    // The last few tokens: one for "<think>" in real vocabularies, several in a byte-level one.
    tok.decode(&prompt[prompt.len().saturating_sub(16)..], true).trim_end().ends_with("<think>")
}

/// Put the opening back, so the chat screen, the history and the checks below all see a normal
/// thinking block (shown folded while it is written, not as the answer).
fn with_opening(opened: bool, text: String) -> String {
    if opened && !text.trim_start().starts_with("<think>") {
        format!("<think>\n{text}")
    } else {
        text
    }
}

fn unfinished_thinking(text: &str) -> bool {
    text.trim_start().starts_with("<think>") && !text.contains("</think>")
}

/// The tool a call names: its full name, or (when only one server has it) its own name.
fn find_tool<'a>(tools: &'a [crate::mcp::ToolInfo], name: &str) -> Option<&'a crate::mcp::ToolInfo> {
    if let Some(t) = tools.iter().find(|t| t.name == name) {
        return Some(t);
    }
    let mut short = tools.iter().filter(|t| t.tool == name || crate::mcp::tool_name("", &t.tool).trim_start_matches('_') == name);
    match (short.next(), short.next()) {
        (Some(t), None) => Some(t),
        _ => None,
    }
}

/// Ask the asker to Allow or Deny a tool call that may change something; false when they deny it,
/// stop the reply, or do not answer in time.
#[allow(clippy::too_many_arguments)]
async fn ask_approval(
    slot: &Approval,
    tx: &tokio::sync::watch::Sender<Progress>,
    stop: &tokio::sync::Notify,
    id: &str,
    server: &str,
    t: &crate::mcp::ToolInfo,
    args: &serde_json::Value,
    tokens: u32,
    sources: &[crate::online::Source],
) -> bool {
    let (atx, arx) = tokio::sync::oneshot::channel();
    *slot.lock().unwrap() = Some((id.to_string(), atx));
    let ask = serde_json::json!({ "id": id, "server": server, "tool": t.tool, "description": t.description, "arguments": args });
    tx.send_replace(Progress { status: Some(format!("Waiting for you to allow {server}: {}", t.tool)), approval: Some(ask), tokens, sources: sources.to_vec(), ..Default::default() });
    let allowed = tokio::select! {
        r = arx => r.unwrap_or(false),
        _ = stop.notified() => {
            // Stopping while asked: deny, and let the reply's own run see the stop.
            stop.notify_one();
            false
        }
        _ = tokio::time::sleep(APPROVAL_WAIT) => false,
    };
    slot.lock().unwrap().take();
    allowed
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

#[cfg(test)]
mod tool_tests {
    use super::*;
    fn t(server: &str, tool: &str) -> crate::mcp::ToolInfo {
        crate::mcp::ToolInfo { server: server.into(), name: crate::mcp::tool_name(server, tool), tool: tool.into(), description: String::new(), input_schema: serde_json::json!({}), read_only: true }
    }

    /// Small models drop the server prefix: the short name works while only one server has it.
    #[test]
    fn tools_are_found_by_full_or_short_name() {
        let tools = [t("kitchen", "add_item"), t("files", "read.file"), t("notes", "add_item")];
        assert_eq!(find_tool(&tools, "kitchen__add_item").unwrap().server, "kitchen");
        assert_eq!(find_tool(&tools, "read.file").unwrap().server, "files");
        assert_eq!(find_tool(&tools, "read_file").unwrap().server, "files");
        assert!(find_tool(&tools, "add_item").is_none(), "two servers have it");
        assert!(find_tool(&tools, "nope").is_none());
    }

    /// Trimming a long chat to fit the context removed the oldest messages one by one, and could
    /// leave a reply first, which strict templates (Gemma 3) refuse.
    #[test]
    fn a_trimmed_chat_starts_with_the_person() {
        let strict = "{%- if messages[0]['role'] == 'system' -%}{%- set loop_messages = messages[1:] -%}{%- else -%}{%- set loop_messages = messages -%}{%- endif -%}{%- for message in loop_messages -%}{%- if (message['role'] == 'user') != (loop.index0 % 2 == 0) -%}{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}{%- endif -%}<{{ message['role'] }}>{{ message['content'] }}{%- endfor -%}";
        let bytes: Vec<String> = (0u8..=255).map(|b| if b.is_ascii_graphic() { (b as char).to_string() } else { format!("<0x{b:02X}>") }).collect();
        let mut tok = Tokenizer::from_parts(bytes, &[], vec![1; 256], "gpt2").unwrap();
        tok.chat_template = Some(strict.into());
        let m = |r: &str, c: &str| ChatMessage::new(r, c);
        let msgs = vec![m("system", "S"), m("user", &"q".repeat(40)), m("assistant", "a1"), m("user", "q2"), m("assistant", "a2"), m("user", "q3")];
        // Room for the system message and the last three, not the first question: without the
        // fix the prompt began with the reply "a1".
        let p = fit_prompt(&tok, msgs, &ChatOptions::default(), 2 * 40).expect("fits");
        assert_eq!(tok.decode(&p, false), "<user>q2<assistant>a2<user>q3");
    }

    /// Gemma 3 split in 0.9.8 wrote `<pad>` (a control token) until the context filled.
    #[test]
    fn runs_of_invisible_tokens_are_counted() {
        let mut words: Vec<String> = (0u8..=255).map(|b| if b.is_ascii_graphic() { (b as char).to_string() } else { format!("<0x{b:02X}>") }).collect();
        words.push("<pad>".into());
        let mut types = vec![1; 256];
        types.push(3); // control
        let tok = Tokenizer::from_parts(words, &[], types, "gpt2").unwrap();
        let mut run = 0;
        for _ in 0..INVISIBLE_RUN {
            run = next_invisible_run(Some(&tok), run, 256);
        }
        assert_eq!(run, INVISIBLE_RUN);
        assert_eq!(next_invisible_run(Some(&tok), run, b'a' as u32), 0, "a visible word ends the run");
        assert_eq!(next_invisible_run(None, 5, 256), 0, "token-id requests are not checked");
    }

    #[test]
    fn unfinished_thinking_is_noticed() {
        assert!(unfinished_thinking("<think>\nOkay, the user"));
        assert!(!unfinished_thinking("<think>\nhm\n</think>\n\nDone."));
        // Whether a prompt opened the thinking, on a byte-level vocabulary ("<think>" is 7 tokens).
        let bytes: Vec<String> = (0u8..=255).map(|b| if b.is_ascii_graphic() { (b as char).to_string() } else { format!("<0x{b:02X}>") }).collect();
        let tok = Tokenizer::from_parts(bytes, &[], vec![1; 256], "gpt2").unwrap();
        assert!(prompt_opens_thinking(&tok, &tok.encode("assistant\n<think>\n", false)));
        assert!(!prompt_opens_thinking(&tok, &tok.encode("assistant\n<think>\n\n</think>\n\n", false)), "thinking switched off");
        assert!(!prompt_opens_thinking(&tok, &tok.encode("assistant\n", false)));
        // A prompt that opened the thinking: the reply gets its opening back, once.
        assert_eq!(with_opening(true, "hm\n</think>\n\nDone.".into()), "<think>\nhm\n</think>\n\nDone.");
        assert!(unfinished_thinking(&with_opening(true, "still thinking".into())));
        assert_eq!(with_opening(true, "<think>x</think>y".into()), "<think>x</think>y");
        assert_eq!(with_opening(false, "plain".into()), "plain");
        // Tool call ids every template accepts (Mistral's: at least 9 characters).
        for (r, i) in [(1, 0), (8, 2), (99, 999)] {
            let id = tool_call_id(r, i);
            assert!(id.len() >= 9 && id.chars().all(|c| c.is_ascii_alphanumeric()), "{id}");
        }
        assert_ne!(tool_call_id(1, 0), tool_call_id(1, 1));
        assert!(!unfinished_thinking("Plain answer."));
    }
}
