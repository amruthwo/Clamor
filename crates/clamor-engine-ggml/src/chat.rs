//! Chat prompts: render a model's own chat template (Jinja, from the GGUF) and tokenize it.
//!
//! Rendering matches Hugging Face's `apply_chat_template` environment: `trim_blocks` and
//! `lstrip_blocks` on, Python string methods available, `raise_exception` and
//! `strftime_now` provided. Models without a template get ChatML.
//!
//! Safety: a rendered prompt is tokenized with control tokens recognised, since the template
//! writes them. Message text must not be: if any message contains text that looks like a
//! control token (say a user types `<|im_end|>`), those messages are tokenized as plain text
//! and spliced in, so the text cannot forge a turn boundary.
use std::ops::Range;
use crate::tokenizer::Tokenizer;
use crate::{Error, Result};
use minijinja::{Environment, ErrorKind, Value};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ChatMessage {
    /// `system`, `user`, `assistant` or `tool` (a tool's result).
    pub role: String,
    pub content: String,
    /// The tools an assistant message called, in Hugging Face's shape:
    /// `{"type": "function", "id": ..., "function": {"name": ..., "arguments": {...}}}`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<serde_json::Value>>,
    /// A tool result's call id, and the tool's name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// The tools offered, as JSON text on the system message, for templates that read them there
    /// (Phi-4-mini); set by `encode_chat_opts`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<String>,
    /// Pictures in this message, ahead of its text: how many image words each takes (the image
    /// encoder's output rows). Their places are given by `encode_chat_layout`.
    #[serde(skip)]
    pub pictures: Vec<u32>,
}

/// How a model marks a picture in its prompt (from its vocabulary).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PictureMarks {
    /// Gemma 3: "\n\n<start_of_image>" words "<end_of_image>\n\n".
    Gemma3 { start: u32, end: u32, pad: u32 },
    /// Qwen3-VL: "<|vision_start|>" words "<|vision_end|>", as its template writes a picture
    /// (before the message's text).
    Qwen { start: u32, end: u32, pad: u32 },
    /// Gemma 4: "<|image>" words "<image|>".
    Gemma4 { start: u32, end: u32, pad: u32 },
}

impl PictureMarks {
    pub fn of(tok: &Tokenizer) -> Option<PictureMarks> {
        if let (Some(start), Some(end)) = (tok.token_id("<start_of_image>"), tok.token_id("<end_of_image>")) {
            let pad = tok.token_id("<image_soft_token>").unwrap_or(0);
            return Some(PictureMarks::Gemma3 { start, end, pad });
        }
        if let (Some(start), Some(end), Some(pad)) = (tok.token_id("<|vision_start|>"), tok.token_id("<|vision_end|>"), tok.token_id("<|image_pad|>")) {
            return Some(PictureMarks::Qwen { start, end, pad });
        }
        if let (Some(start), Some(end), Some(pad)) = (tok.token_id("<|image>"), tok.token_id("<image|>"), tok.token_id("<|image|>")) {
            return Some(PictureMarks::Gemma4 { start, end, pad });
        }
        None
    }

    /// A picture of `n` image words: its tokens, and where in them the words go.
    fn tokens(self, tok: &Tokenizer, n: u32) -> (Vec<u32>, Range<usize>) {
        match self {
            PictureMarks::Gemma3 { start, end, pad } => {
                let nl = tok.encode("\n\n", false);
                let mut t = nl.clone();
                t.push(start);
                let at = t.len();
                t.extend(std::iter::repeat_n(pad, n as usize));
                t.push(end);
                t.extend(nl);
                (t, at..at + n as usize)
            }
            PictureMarks::Qwen { start, end, pad } | PictureMarks::Gemma4 { start, end, pad } => {
                let mut t = vec![start];
                t.extend(std::iter::repeat_n(pad, n as usize));
                t.push(end);
                (t, 1..1 + n as usize)
            }
        }
    }
}

impl ChatMessage {
    pub fn new(role: &str, content: &str) -> Self {
        Self { role: role.into(), content: content.into(), ..Default::default() }
    }
}

/// Used when a model has no template of its own.
pub const CHATML: &str = "{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}";

/// Today's date via a tiny subset of `strftime`, for templates that print it (Llama 3.x). Local
/// time, like Hugging Face's (Python's) `strftime_now`: in the evening west of Greenwich the UTC
/// date is already tomorrow.
fn strftime_now(fmt: String) -> String {
    let now = chrono::Local::now();
    strftime_at(fmt, now.timestamp() + i64::from(now.offset().local_minus_utc()))
}

/// `strftime_now` for `secs` seconds since 1970-01-01 in local time.
fn strftime_at(fmt: String, secs: i64) -> String {
    let days = secs.div_euclid(86_400);
    // Civil date from days since 1970-01-01 (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    const MONTHS: [&str; 12] = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
    let month = MONTHS[(m - 1) as usize];
    let mut out = String::new();
    let mut chars = fmt.chars();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('d') => out.push_str(&format!("{d:02}")),
            Some('m') => out.push_str(&format!("{m:02}")),
            Some('Y') => out.push_str(&y.to_string()),
            Some('y') => out.push_str(&format!("{:02}", y % 100)),
            Some('B') => out.push_str(month),
            Some('b') => out.push_str(&month[..3]),
            Some('%') => out.push('%'),
            Some(o) => {
                out.push('%');
                out.push(o);
            }
            None => out.push('%'),
        }
    }
    out
}

/// `tojson` as Hugging Face's templates get it: Python's `json.dumps` (", " and ": " separators,
/// keys in order, non-ASCII kept, nothing HTML-escaped; `indent` optional). Templates print tool
/// definitions with it, and the model was trained on exactly that spacing.
fn py_json(v: &Value, indent: Option<usize>, level: usize, out: &mut String) {
    use minijinja::value::ValueKind;
    let pad = |out: &mut String, level: usize| {
        if let Some(n) = indent {
            out.push('\n');
            out.push_str(&" ".repeat(n * level));
        }
    };
    match v.kind() {
        ValueKind::Undefined | ValueKind::None => out.push_str("null"),
        ValueKind::Bool => out.push_str(if v.is_true() { "true" } else { "false" }),
        ValueKind::Number => match (i64::try_from(v.clone()), f64::try_from(v.clone())) {
            (Ok(i), _) => out.push_str(&i.to_string()),
            (_, Ok(f)) if f.is_finite() && f.fract() == 0.0 && f.abs() < 1e16 => out.push_str(&format!("{f:.1}")),
            (_, Ok(f)) => out.push_str(&f.to_string()),
            _ => out.push_str(&v.to_string()),
        },
        ValueKind::String => out.push_str(&serde_json::to_string(v.as_str().unwrap_or_default()).unwrap_or_default()),
        ValueKind::Seq | ValueKind::Iterable => {
            let items: Vec<Value> = v.try_iter().map(|i| i.collect()).unwrap_or_default();
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(if indent.is_some() { "," } else { ", " });
                }
                pad(out, level + 1);
                py_json(item, indent, level + 1, out);
            }
            if !items.is_empty() {
                pad(out, level);
            }
            out.push(']');
        }
        ValueKind::Map => {
            let keys: Vec<Value> = v.try_iter().map(|i| i.collect()).unwrap_or_default();
            out.push('{');
            for (i, k) in keys.iter().enumerate() {
                if i > 0 {
                    out.push_str(if indent.is_some() { "," } else { ", " });
                }
                pad(out, level + 1);
                let key = k.as_str().map(str::to_string).unwrap_or_else(|| k.to_string());
                out.push_str(&serde_json::to_string(&key).unwrap_or_default());
                out.push_str(": ");
                py_json(&v.get_item(k).unwrap_or_default(), indent, level + 1, out);
            }
            if !keys.is_empty() {
                pad(out, level);
            }
            out.push('}');
        }
        _ => out.push_str(&serde_json::to_string(&v.to_string()).unwrap_or_default()),
    }
}

fn tojson(v: Value, kwargs: minijinja::value::Kwargs) -> std::result::Result<Value, minijinja::Error> {
    let indent: Option<usize> = kwargs.get("indent")?;
    let mut out = String::new();
    py_json(&v, indent, 0, &mut out);
    Ok(Value::from_safe_string(out))
}

fn environment() -> Environment<'static> {
    let mut env = Environment::new();
    env.add_filter("tojson", tojson);
    env.set_syntax(minijinja::syntax::SyntaxConfig::builder().trim_blocks(true).lstrip_blocks(true).build().expect("valid syntax config"));
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_function("raise_exception", |msg: String| -> std::result::Result<Value, minijinja::Error> { Err(minijinja::Error::new(ErrorKind::InvalidOperation, msg)) });
    env.add_function("strftime_now", strftime_now);
    // Python's: none (and undefined) are not iterable. minijinja's says they are, so
    // `tools is iterable and tools|length > 0` (Qwen3-Coder) took the length of none and failed.
    env.add_test("iterable", |v: Value| matches!(v.kind(), minijinja::value::ValueKind::String | minijinja::value::ValueKind::Bytes | minijinja::value::ValueKind::Seq | minijinja::value::ValueKind::Map | minijinja::value::ValueKind::Iterable));
    env
}

/// Render `template` (or ChatML) for `messages`, ending with the assistant's turn opening.
pub fn render(template: Option<&str>, messages: &[ChatMessage], bos: &str, eos: &str) -> Result<String> {
    render_with_tools(template, messages, None, bos, eos)
}

/// `render`, offering the model `tools` (OpenAI's shape: `[{"type": "function", "function":
/// {"name", "description", "parameters"}}]`) the way its own template describes them.
pub fn render_with_tools(template: Option<&str>, messages: &[ChatMessage], tools: Option<&serde_json::Value>, bos: &str, eos: &str) -> Result<String> {
    render_opts(template, messages, &ChatOptions { tools: tools.cloned(), ..Default::default() }, bos, eos)
}

/// What a prompt offers besides its messages.
#[derive(Clone, Debug, Default)]
pub struct ChatOptions {
    /// Tools the model may call (OpenAI's shape).
    pub tools: Option<serde_json::Value>,
    /// `enable_thinking` for templates that switch thinking on and off (Qwen3: false skips it).
    /// None leaves it to the template (thinking, for those that can).
    pub enable_thinking: Option<bool>,
    /// `reasoning_effort` (gpt-oss, Qwen3.8, Qwen4): one of the template's own values (see
    /// `effort_value`). None leaves it to the template.
    pub reasoning_effort: Option<String>,
}

/// How hard the model thinks, as people choose it.
pub const EFFORTS: [&str; 3] = ["low", "medium", "high"];

/// The reasoning efforts the model's template takes (its own words), if it takes any: those it
/// checks for (`reasoning_effort not in ('xhigh', 'medium', 'low')`), else gpt-oss's three.
pub fn template_efforts(tok: &Tokenizer) -> Option<Vec<String>> {
    efforts_in(tok.chat_template.as_deref()?)
}

fn efforts_in(t: &str) -> Option<Vec<String>> {
    let t = Some(t).filter(|t| t.contains("reasoning_effort"))?;
    let listed = t.find("reasoning_effort not in (").map(|i| {
        let rest = &t[i + "reasoning_effort not in (".len()..];
        let list = &rest[..rest.find(')').unwrap_or(0)];
        list.split(',').map(|v| v.trim().trim_matches(|c| c == '\'' || c == '"').to_string()).filter(|v| !v.is_empty() && v != "off").collect::<Vec<_>>()
    });
    Some(listed.filter(|l| !l.is_empty()).unwrap_or_else(|| EFFORTS.iter().map(|e| e.to_string()).collect()))
}

/// A person's choice (low, medium or high) in the template's words: Qwen calls its most
/// "xhigh", and Qwen4 has no "medium" (its "high", the default, is the middle one there).
pub fn effort_value(levels: &[String], want: &str) -> Option<String> {
    let has = |v: &str| levels.iter().any(|l| l == v);
    let v = match want {
        "low" => "low",
        "medium" if has("medium") => "medium",
        "medium" => "high",
        "high" if has("xhigh") => "xhigh",
        "high" => "high",
        _ => return None,
    };
    has(v).then(|| v.to_string())
}

/// Whether the model's template can switch thinking off (Qwen3 can; R1 distills always think).
pub fn template_can_skip_thinking(tok: &Tokenizer) -> bool {
    tok.chat_template.as_deref().is_some_and(|t| t.contains("enable_thinking"))
}

/// Hugging Face's `{% generation %}...{% endgeneration %}` (transformers' AssistantTracker: it
/// marks the assistant's text for training masks and renders its body unchanged), which minijinja
/// does not know. Rewritten as an `if true` block with the same whitespace control, so the output
/// is exactly what Hugging Face renders. (Qwen3.6's template uses it.)
fn without_generation_tags(template: &str) -> std::borrow::Cow<'_, str> {
    use std::sync::LazyLock;
    static OPEN: LazyLock<fancy_regex::Regex> = LazyLock::new(|| fancy_regex::Regex::new(r"\{%(-?)\s*generation\s*(-?)%\}").unwrap());
    static CLOSE: LazyLock<fancy_regex::Regex> = LazyLock::new(|| fancy_regex::Regex::new(r"\{%(-?)\s*endgeneration\s*(-?)%\}").unwrap());
    if !template.contains("generation") {
        return std::borrow::Cow::Borrowed(template);
    }
    let t = OPEN.replace_all(template, "{%${1} if true ${2}%}");
    std::borrow::Cow::Owned(CLOSE.replace_all(&t, "{%${1} endif ${2}%}").into_owned())
}

pub fn render_opts(template: Option<&str>, messages: &[ChatMessage], opts: &ChatOptions, bos: &str, eos: &str) -> Result<String> {
    render_for_model(template, messages, opts, bos, eos, false)
}

/// `render_opts`; `for_model`: also what some templates need beyond Hugging Face's arguments
/// (SmolLM3 reads its tools from `xml_tools`, which apps pass by hand; given only `tools`, it
/// never saw them).
fn render_for_model(template: Option<&str>, messages: &[ChatMessage], opts: &ChatOptions, bos: &str, eos: &str, for_model: bool) -> Result<String> {
    let env = environment();
    let template = template.map(without_generation_tags);
    let template = template.as_deref();
    let base = minijinja::context! {
        messages => Value::from(minijinja::value::Serde(messages)),
        tools => opts.tools.as_ref().map(|t| Value::from(minijinja::value::Serde(t))),
        add_generation_prompt => true,
        bos_token => bos,
        eos_token => eos,
    };
    // Only when set: templates test whether it is defined, as Hugging Face leaves it otherwise.
    let ctx = match opts.enable_thinking {
        Some(on) => minijinja::context! { enable_thinking => on, ..base },
        None => base,
    };
    let ctx = match opts.tools.as_ref().filter(|_| for_model && template.is_some_and(|t| t.contains("xml_tools"))) {
        Some(t) => minijinja::context! { xml_tools => Value::from(minijinja::value::Serde(t)), ..ctx },
        None => ctx,
    };
    // Templates refuse an effort with thinking off (Qwen4: "conflicting thinking settings").
    let ctx = match opts.reasoning_effort.as_deref().filter(|_| opts.enable_thinking != Some(false)) {
        Some(e) => minijinja::context! { reasoning_effort => e, ..ctx },
        None => ctx,
    };
    env.render_str(template.unwrap_or(CHATML), ctx).map_err(|e| Error::Ggml(format!("chat template: {e:#}")))
}

/// The prompt's token ids, ready to send to the head stage.
pub fn encode_chat(tok: &Tokenizer, messages: &[ChatMessage]) -> Result<Vec<u32>> {
    encode_chat_with_tools(tok, messages, None)
}

/// Whether the model's chat template can describe tools to it (Qwen2.5/3, Llama 3.1+ and
/// others do; a template without them would drop the tools silently).
pub fn template_supports_tools(tok: &Tokenizer) -> bool {
    tok.chat_template.as_deref().is_some_and(|t| t.contains("tools"))
}

/// `encode_chat`, offering the model `tools`.
pub fn encode_chat_with_tools(tok: &Tokenizer, messages: &[ChatMessage], tools: Option<&serde_json::Value>) -> Result<Vec<u32>> {
    encode_chat_opts(tok, messages, &ChatOptions { tools: tools.cloned(), enable_thinking: None, ..Default::default() })
}

/// `encode_chat` with options (tools, thinking on or off).
/// Two messages from the same side in a row (user, user or assistant, assistant), joined into
/// one, separated by a blank line. They happen in Clamor (a reply that failed is left out, so the
/// question before it and the next one meet; in a group chat two people write before the model
/// answers), and strict templates (Gemma 3, Mistral) refuse them outright: "Conversation roles
/// must alternate user/assistant/user/assistant/...". Messages carrying tool calls, tool results
/// and system messages are left as they are.
pub fn taking_turns(messages: &[ChatMessage]) -> Vec<ChatMessage> {
    let mut out: Vec<ChatMessage> = Vec::with_capacity(messages.len());
    for m in messages {
        let joinable = |a: &ChatMessage| matches!(a.role.as_str(), "user" | "assistant") && a.tool_calls.is_none();
        match out.last_mut() {
            Some(last) if last.role == m.role && joinable(last) && joinable(m) => {
                if !last.content.is_empty() && !m.content.is_empty() {
                    last.content.push_str("\n\n");
                }
                last.content.push_str(&m.content);
                // Pictures stay in order, ahead of the joined text.
                last.pictures.extend_from_slice(&m.pictures);
            }
            _ => out.push(m.clone()),
        }
    }
    out
}

pub fn encode_chat_opts(tok: &Tokenizer, messages: &[ChatMessage], opts: &ChatOptions) -> Result<Vec<u32>> {
    encode_chat_layout(tok, messages, opts).map(|(t, _)| t)
}

/// `encode_chat_opts`, and where the messages' pictures are: one range of positions per
/// picture, in order, for the image encoder's rows.
pub fn encode_chat_layout(tok: &Tokenizer, messages: &[ChatMessage], opts: &ChatOptions) -> Result<(Vec<u32>, Vec<Range<u32>>)> {
    let marks = PictureMarks::of(tok);
    if marks.is_none() && messages.iter().any(|m| !m.pictures.is_empty()) {
        return Err(Error::Ggml("this model cannot see pictures".into()));
    }
    let mut messages = taking_turns(messages);
    // Templates that read the tools from the system message (Phi-4-mini: `'tools' in message`).
    if let Some(list) = opts.tools.as_ref().and_then(|t| t.as_array()).filter(|_| tok.chat_template.as_deref().is_some_and(|t| t.contains("'tools' in message"))) {
        let functions: Vec<&serde_json::Value> = list.iter().map(|t| t.get("function").unwrap_or(t)).collect();
        let text = serde_json::to_string(&functions).unwrap_or_default();
        match messages.iter_mut().find(|m| m.role == "system") {
            Some(m) => m.tools = Some(text),
            // Microsoft's own words: without a system line, Phi-4-mini described calls instead of making them.
            None => messages.insert(0, ChatMessage { role: "system".into(), content: "You are a helpful assistant with some tools.".into(), tools: Some(text), ..Default::default() }),
        }
    }
    let messages = &messages[..];
    let tools = opts.tools.as_ref();
    let name = |id: Option<u32>| id.map(|i| tok.decode(&[i], false)).unwrap_or_default();
    let (bos, eos) = (name(tok.bos), name(tok.eos));
    let template = tok.chat_template.as_deref();
    let forged_text = |s: &str| tok.encode(s, true) != tok.encode(s, false);
    // Tool definitions and call arguments are printed by the template as they are: text in them
    // that looks like a control token is refused (messages' own text is made safe below).
    if tools.is_some_and(|t| forged_text(&t.to_string())) || messages.iter().any(|m| m.tool_calls.as_ref().is_some_and(|c| forged_text(&serde_json::Value::from(c.clone()).to_string()))) {
        return Err(Error::Ggml("a tool definition or tool call contains a control token".into()));
    }
    // Calls the template leaves out (LFM2's, Phi-4-mini's and SmolLM3's render no `tool_calls`):
    // written after the message's text in the model's own form, as template text (its markers
    // are real control tokens). Left out, the model sees results of calls it never made.
    let calls_text = |m: &ChatMessage| -> String {
        let Some(c) = m.tool_calls.as_ref().filter(|c| !c.is_empty() && !template.is_some_and(|t| t.contains("tool_calls"))) else { return String::new() };
        let calls = crate::tools::calls_of(c);
        let json = |c: &crate::tools::ToolCall| serde_json::json!({ "name": c.name, "arguments": c.arguments });
        if tok.token_id("<|tool_call_start|>").is_some() {
            crate::tools::lfm2_call_text(c)
        } else if tok.token_id("<|tool_call|>").is_some() {
            format!("<|tool_call|>{}<|/tool_call|>", serde_json::Value::from(calls.iter().map(json).collect::<Vec<_>>()))
        } else {
            calls.iter().map(|c| format!("<tool_call>\n{}\n</tool_call>", json(c))).collect::<Vec<_>>().join("\n")
        }
    };
    let forged = |m: &ChatMessage| forged_text(&m.content);
    // Pictures are spliced in like message texts (below).
    if !messages.iter().any(forged) && messages.iter().all(|m| m.pictures.is_empty()) {
        let with_calls: Vec<ChatMessage> = messages.iter().map(|m| ChatMessage { content: format!("{}{}", m.content, calls_text(m)), ..m.clone() }).collect();
        return Ok((tok.encode(&render_for_model(template, &with_calls, opts, &bos, &eos, true)?, true), Vec::new()));
    }
    // Render with sentinels in place of the message texts, then tokenize the template parts
    // with control tokens and the message texts without.
    let sentinel = |i: usize| format!("\u{E000}clamor-message-{i}\u{E001}");
    let masked: Vec<ChatMessage> = messages.iter().enumerate().map(|(i, m)| ChatMessage { content: format!("{}{}", sentinel(i), calls_text(m)), ..m.clone() }).collect();
    let mut rest = render_for_model(template, &masked, opts, &bos, &eos, true)?;
    let mut out = Vec::new();
    let mut spans = Vec::new();
    for (i, m) in messages.iter().enumerate() {
        let s = sentinel(i);
        let Some(at) = rest.find(&s) else {
            return Err(Error::Ggml("chat template dropped or altered a message; cannot tokenize it safely".into()));
        };
        out.extend(tok.encode(&rest[..at], true));
        for &n in &m.pictures {
            let (t, words) = marks.expect("checked above").tokens(tok, n);
            let base = out.len();
            out.extend(t);
            spans.push((base + words.start) as u32..(base + words.end) as u32);
        }
        out.extend(tok.encode(&m.content, false));
        rest = rest[at + s.len()..].to_string();
    }
    out.extend(tok.encode(&rest, true));
    Ok((out, spans))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reasoning_effort_in_each_templates_words() {
        let qwen38 = "{%- set r = reasoning_effort|default('xhigh') %}{%- if r not in ('xhigh', 'medium', 'low') %}{%- endif %}{%- if reasoning_effort not in ('xhigh', 'medium', 'low') %}x{% endif %}";
        let qwen4 = "{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}{%- endif -%}";
        let gpt_oss = "{%- if reasoning_effort is not defined %}{%- set reasoning_effort = \"medium\" %}{%- endif %}Reasoning: {{ reasoning_effort }}";
        let pick = |t: &str| EFFORTS.map(|e| effort_value(&efforts_in(t).unwrap(), e).unwrap());
        assert_eq!(pick(qwen38), ["low", "medium", "xhigh"]);
        assert_eq!(pick(qwen4), ["low", "high", "xhigh"]);
        assert_eq!(pick(gpt_oss), ["low", "medium", "high"]);
        assert!(efforts_in("{{ messages }}").is_none());
        let m = [ChatMessage { role: "user".into(), content: "hi".into(), ..Default::default() }];
        let t = "{{ reasoning_effort | default('unset') }}";
        let with = |on, e: Option<&str>| render_opts(Some(t), &m, &ChatOptions { enable_thinking: on, reasoning_effort: e.map(Into::into), ..Default::default() }, "", "").unwrap();
        assert_eq!(with(None, Some("low")), "low");
        assert_eq!(with(Some(false), Some("low")), "unset", "no effort when thinking is off");
        assert_eq!(with(None, None), "unset");
    }

    /// enable_thinking reaches templates only when set (Qwen3's switch); unset, it is undefined
    /// as in Hugging Face's rendering.
    #[test]
    fn thinking_can_be_switched_off() {
        let t = "{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% endif %}{% if enable_thinking is defined %}defined{% else %}undefined{% endif %}";
        let m = [ChatMessage::new("user", "Hi")];
        assert_eq!(render_opts(Some(t), &m, &ChatOptions { enable_thinking: Some(false), ..Default::default() }, "", "").unwrap(), "<think>\n\n</think>\n\ndefined");
        assert_eq!(render_opts(Some(t), &m, &ChatOptions::default(), "", "").unwrap(), "undefined");
    }

    #[test]
    fn chatml_fallback() {
        let s = render(None, &[ChatMessage::new("user", "Hi")], "", "").unwrap();
        assert_eq!(s, "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n");
    }

    /// What templates leave out reaches the model in its own form: calls in the conversation
    /// (LFM2, Phi-4-mini and SmolLM3 render no `tool_calls`, so the model saw results of calls it
    /// never made), Phi-4-mini's tools on the system message, SmolLM3's as `xml_tools`.
    #[test]
    fn what_templates_leave_out_is_written_for_the_model() {
        let tok_with = |extra: &[&str], template: &str| {
            // GPT-2's byte alphabet (printable bytes as themselves, the rest from U+0100 on).
            let mut n = 0;
            let mut tokens: Vec<String> = (0u32..=255).map(|b| if (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b) { char::from_u32(b).unwrap().to_string() } else { n += 1; char::from_u32(255 + n).unwrap().to_string() }).collect();
            tokens.extend(extra.iter().map(|t| t.to_string()));
            let types = [vec![1; 256], vec![3; extra.len()]].concat();
            let mut tok = Tokenizer::from_parts(tokens, &[], types, "gpt2").unwrap();
            tok.chat_template = Some(template.into());
            tok
        };
        let tools = serde_json::json!([{ "type": "function", "function": { "name": "get_weather", "parameters": { "type": "object", "properties": { "city": { "type": "string" } } } } }]);
        let call = ChatMessage { tool_calls: Some(vec![serde_json::json!({ "type": "function", "id": "call00001", "function": { "name": "get_weather", "arguments": "{\"city\": \"Paris\"}" } })]), ..ChatMessage::new("assistant", "") };
        let msgs = [ChatMessage::new("user", "Weather?"), call, ChatMessage { tool_call_id: Some("call00001".into()), ..ChatMessage::new("tool", "18 C") }];
        let prompt = |tok: &Tokenizer| tok.decode(&encode_chat_opts(tok, &msgs, &ChatOptions { tools: Some(tools.clone()), ..Default::default() }).unwrap(), false);
        // SmolLM3-like: Hermes blocks, and the tools as xml_tools.
        let smol = tok_with(&[], "{% if xml_tools %}[{{ xml_tools | length }} tools]{% endif %}{% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}");
        assert_eq!(prompt(&smol), "[1 tools]<user>Weather?<assistant><tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}\n</tool_call><tool>18 C");
        assert!(!render_opts(smol.chat_template.as_deref(), &msgs, &ChatOptions { tools: Some(tools.clone()), ..Default::default() }, "", "").unwrap().contains("tools]"), "render_opts stays as Hugging Face renders");
        // Phi-4-mini (its template): tools on a system message, calls between its markers.
        let phi = tok_with(&["<|tool_call|>", "<|/tool_call|>"], "{% for message in messages %}{% if message['role'] == 'system' and 'tools' in message and message['tools'] is not none %}{{ '<|' + message['role'] + '|>' + message['content'] + '<|tool|>' + message['tools'] + '<|/tool|>' + '<|end|>' }}{% else %}{{ '<|' + message['role'] + '|>' + message['content'] + '<|end|>' }}{% endif %}{% endfor %}{% if add_generation_prompt %}{{ '<|assistant|>' }}{% endif %}");
        assert_eq!(prompt(&phi), "<|system|>You are a helpful assistant with some tools.<|tool|>[{\"name\":\"get_weather\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}}]<|/tool|><|end|><|user|>Weather?<|end|><|assistant|><|tool_call|>[{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}]<|/tool_call|><|end|><|tool|>18 C<|end|><|assistant|>");
        // LFM2: Python calls.
        let lfm = tok_with(&["<|tool_call_start|>", "<|tool_call_end|>"], "{% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}{{ tools | length }}");
        assert_eq!(prompt(&lfm), "<user>Weather?<assistant><|tool_call_start|>[get_weather(city=\"Paris\")]<|tool_call_end|><tool>18 C1");
        // A template that renders calls itself gets nothing extra.
        let own = tok_with(&[], "{% for m in messages %}<{{ m.role }}>{{ m.content }}{% if m.tool_calls %}(calls){% endif %}{% endfor %}");
        assert_eq!(prompt(&own), "<user>Weather?<assistant>(calls)<tool>18 C");
    }

    /// Gemma 3's check (its template, lines 1-19, trimmed to what matters here).
    pub const STRICT: &str = "{%- if messages[0]['role'] == 'system' -%}{%- set loop_messages = messages[1:] -%}{%- else -%}{%- set loop_messages = messages -%}{%- endif -%}{%- for message in loop_messages -%}{%- if (message['role'] == 'user') != (loop.index0 % 2 == 0) -%}{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}{%- endif -%}<{{ message['role'] }}>{{ message['content'] }}{%- endfor -%}";

    /// A failed reply is left out of what the model sees, so two questions meet; strict templates
    /// refused that, and every later message in the chat failed the same way.
    #[test]
    fn messages_from_the_same_side_are_joined() {
        let bytes: Vec<String> = (0u8..=255).map(|b| if b.is_ascii_graphic() { (b as char).to_string() } else { format!("<0x{b:02X}>") }).collect();
        let mut tok = Tokenizer::from_parts(bytes, &[], vec![1; 256], "gpt2").unwrap();
        tok.chat_template = Some(STRICT.into());
        let m = |r: &str, c: &str| ChatMessage::new(r, c);
        let msgs = [m("system", "Be brief."), m("user", "Hi"), m("assistant", "Hello!"), m("user", "First?"), m("user", "Second?")];
        assert!(render(Some(STRICT), &msgs, "", "").unwrap_err().to_string().contains("must alternate"), "the template is strict");
        encode_chat_opts(&tok, &msgs, &ChatOptions::default()).expect("joined, then rendered");
        assert_eq!(render(Some(STRICT), &taking_turns(&msgs), "", "").unwrap(), "<user>Hi<assistant>Hello!<user>First?\n\nSecond?");
        // Group chat: two people before the reply; two replies in a row; empty ones add no gap.
        let joined = taking_turns(&[m("user", "Ann: a"), m("user", "Bo: b"), m("assistant", "x"), m("assistant", ""), m("assistant", "y")]);
        assert_eq!(joined, vec![m("user", "Ann: a\n\nBo: b"), m("assistant", "x\n\ny")]);
        // Tool calls and results stay as they are.
        let call = ChatMessage { tool_calls: Some(vec![serde_json::json!({})]), ..m("assistant", "") };
        let turns = [m("user", "q"), call.clone(), m("tool", "r1"), m("tool", "r2"), m("assistant", "a")];
        assert_eq!(taking_turns(&turns), turns.to_vec());
    }

    #[test]
    fn template_errors_are_reported() {
        let t = "{{ raise_exception('roles must alternate') }}";
        let e = render(Some(t), &[], "", "").unwrap_err().to_string();
        assert!(e.contains("roles must alternate"), "{e}");
    }

    #[test]
    fn strftime_formats_known_dates() {
        // 2026-11-16 00:30 local.
        assert_eq!(strftime_at("%d %b %Y".into(), 1_794_789_000), "16 Nov 2026");
        assert_eq!(strftime_at("%Y-%m-%d".into(), 951_782_400), "2000-02-29");
    }

    #[test]
    fn strftime_formats_a_plausible_date() {
        let s = strftime_now("%d %b %Y".into());
        let parts: Vec<&str> = s.split(' ').collect();
        assert_eq!(parts.len(), 3, "{s}");
        assert!(parts[2].parse::<i32>().unwrap() >= 2024, "{s}");
        assert_eq!(strftime_now("100%%".into()), "100%");
    }
}

/// gpt-oss writes its reply in "harmony" channels: `<|channel|>analysis<|message|>` (its
/// thinking), then `<|end|><|start|>assistant<|channel|>final<|message|>` (the answer). As the
/// rest of Clamor expects: the thinking between `<think>` and `</think>`, then the answer.
/// Unfinished thinking stays open (`<think>` without `</think>`), as while it is written. Text
/// without channels is returned as it is.
pub fn harmony_to_think(raw: &str) -> String {
    if !raw.contains("<|channel|>") {
        return raw.to_string();
    }
    let (mut think, mut answer, mut thinking_open) = (String::new(), String::new(), false);
    let pieces: Vec<&str> = raw.split("<|channel|>").collect();
    for (k, part) in pieces.iter().enumerate().skip(1) {
        let (header, rest) = part.split_once("<|message|>").unwrap_or((part, ""));
        let channel = header.split_whitespace().next().unwrap_or("");
        let (content, closed) = match rest.find("<|end|>").or_else(|| rest.find("<|return|>")).or_else(|| rest.find("<|call|>")) {
            Some(i) => (&rest[..i], true),
            None => (rest.split("<|start|>").next().unwrap_or(rest), false),
        };
        // A tool call: a message to `functions.NAME`, named in the channel header
        // ("commentary to=functions.get_weather <|constrain|>json") or before it
        // ("<|start|>assistant to=functions.get_weather<|channel|>commentary json").
        let before = pieces[k - 1].rsplit("<|start|>").next().unwrap_or("");
        let before = if k == 1 || pieces[k - 1].contains("<|start|>") { before } else { "" };
        let recipient = [header, before].into_iter().find_map(|h| {
            let r = &h[h.find("to=functions.")? + "to=functions.".len()..];
            let n = r.find(|c: char| c.is_whitespace() || c == '<').unwrap_or(r.len());
            (n > 0).then(|| &r[..n])
        });
        if let Some(name) = recipient {
            thinking_open = false;
            match serde_json::from_str::<serde_json::Value>(content.trim()) {
                Ok(args) if closed => answer.push_str(&crate::tools::call_block(name, &args)),
                // Still being written: held back while streaming (and read if it ends here).
                Ok(args) => answer.push_str(&format!("<tool_call>{}", serde_json::json!({ "name": name, "arguments": args }))),
                Err(_) if !closed => answer.push_str("<tool_call>"),
                Err(_) => answer.push_str(content),
            }
            continue;
        }
        if channel == "analysis" {
            think.push_str(content);
            thinking_open = !closed;
        } else {
            answer.push_str(content);
            thinking_open = false;
        }
    }
    match (think.is_empty(), thinking_open) {
        (true, _) => answer,
        (false, true) => format!("<think>\n{}", think.trim()),
        (false, false) => format!("<think>\n{}\n</think>\n\n{}", think.trim(), answer.trim_start()),
    }
}

/// Gemma 4 thinks in a channel: `<|channel>thought\n...<channel|>` before its answer. Shown as
/// Clamor's `<think>` block (still open while the channel is).
pub fn gemma4_to_think(raw: &str) -> String {
    let Some((before, rest)) = raw.split_once("<|channel>") else { return raw.to_string() };
    let rest = rest.strip_prefix("thought").unwrap_or(rest).trim_start_matches('\n');
    match rest.split_once("<channel|>") {
        Some((think, answer)) => format!("{before}<think>\n{}\n</think>\n\n{}", think.trim(), answer.trim_start()),
        None => format!("{before}<think>\n{}", rest.trim_end()),
    }
}

/// A Gemma 4 reply as Clamor shows it: thinking as a `<think>` block, calls as `<tool_call>`
/// blocks. After a call it starts the tool's response itself (generation stops there): that
/// marker is not its text (left in, it went back into the chat and the next answer came out empty).
pub fn gemma4_reply(raw: &str) -> String {
    let raw = raw.split("<|tool_response>").next().unwrap_or("");
    crate::tools::gemma4_calls(&gemma4_to_think(raw))
}

/// Hunyuan writes `<answer>\n...\n</answer>` (after its thinking, if any): keep what is inside.
pub fn strip_answer_tags(raw: &str) -> String {
    raw.replace("<answer>\n", "").replace("\n</answer>", "").replace("<answer>", "").replace("</answer>", "")
}

#[cfg(test)]
mod harmony_tests {
    use super::{gemma4_to_think, harmony_to_think, strip_answer_tags};

    /// gpt-oss calls a tool with a message to `functions.NAME` (recipient before or in the
    /// channel header); it becomes a canonical call block after its thinking.
    #[test]
    fn harmony_tool_calls_become_blocks() {
        use crate::tools::{parse, text_len_before_calls};
        for raw in [
            "<|channel|>analysis<|message|>Need weather.<|end|><|start|>assistant<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{\"city\":\"Paris\"}<|call|>",
            "<|channel|>analysis<|message|>Need weather.<|end|><|start|>assistant to=functions.get_weather<|channel|>commentary json<|message|>{\"city\":\"Paris\"}<|call|>",
            "<|channel|>analysis<|message|>Need weather.<|end|><|start|>assistant to=functions.get_weather<|channel|>commentary json<|message|>{\"city\":\"Paris\"}",
        ] {
            let r = parse(&harmony_to_think(raw));
            assert_eq!(r.calls.len(), 1, "{raw}");
            assert_eq!((r.calls[0].name.as_str(), &r.calls[0].arguments), ("get_weather", &serde_json::json!({ "city": "Paris" })));
            assert_eq!(r.content, "<think>\nNeed weather.\n</think>");
        }
        // Being written: the thinking shows, the call is held back.
        let t = harmony_to_think("<|channel|>analysis<|message|>Need weather.<|end|><|start|>assistant<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{\"ci");
        assert_eq!(&t[..text_len_before_calls(&t)], "<think>\nNeed weather.\n</think>\n\n");
        // A final answer is not a call.
        assert!(parse(&harmony_to_think("<|channel|>final<|message|>It is 18 C.<|return|>")).calls.is_empty());
    }

    #[test]
    fn gemma4_call_ends_before_the_tool_response() {
        let r = crate::tools::parse(&super::gemma4_reply("<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|><|tool_response>"));
        assert_eq!(r.calls.len(), 1);
        assert_eq!(r.content, "", "the response marker is not text");
    }

    #[test]
    fn hunyuan_answer_tags_are_hidden() {
        assert_eq!(strip_answer_tags("<think>\nHmm.\n</think>\n<answer>\nParis.\n</answer>"), "<think>\nHmm.\n</think>\nParis.");
        assert_eq!(strip_answer_tags("<answer>\nPar"), "Par", "while it is still writing");
    }

    #[test]
    fn gemma4_thinking_becomes_a_think_block() {
        assert_eq!(gemma4_to_think("<|channel>thought\n91 = 7 x 13.<channel|>No, 91 is not prime."), "<think>\n91 = 7 x 13.\n</think>\n\nNo, 91 is not prime.");
        assert_eq!(gemma4_to_think("<|channel>thought\nStill going"), "<think>\nStill going", "unfinished: open");
        assert_eq!(gemma4_to_think("Just the answer"), "Just the answer");
    }

    #[test]
    fn channels_become_thinking_and_an_answer() {
        let done = "<|channel|>analysis<|message|>User asks 2+2. Easy.<|end|><|start|>assistant<|channel|>final<|message|>4";
        assert_eq!(harmony_to_think(done), "<think>\nUser asks 2+2. Easy.\n</think>\n\n4");
        assert_eq!(harmony_to_think("<|channel|>analysis<|message|>Still thinking"), "<think>\nStill thinking", "unfinished: open");
        assert_eq!(harmony_to_think("<|channel|>final<|message|>Just the answer"), "Just the answer");
        assert_eq!(harmony_to_think("plain text"), "plain text");
        // Between the two messages: thinking closed, answer not started yet.
        assert_eq!(harmony_to_think("<|channel|>analysis<|message|>Done.<|end|><|start|>assistant"), "<think>\nDone.\n</think>\n\n");
    }
}
