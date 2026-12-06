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
    render_opts(template, messages, &ChatOptions { tools: tools.cloned(), enable_thinking: None }, bos, eos)
}

/// What a prompt offers besides its messages.
#[derive(Clone, Debug, Default)]
pub struct ChatOptions {
    /// Tools the model may call (OpenAI's shape).
    pub tools: Option<serde_json::Value>,
    /// `enable_thinking` for templates that switch thinking on and off (Qwen3: false skips it).
    /// None leaves it to the template (thinking, for those that can).
    pub enable_thinking: Option<bool>,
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
    encode_chat_opts(tok, messages, &ChatOptions { tools: tools.cloned(), enable_thinking: None })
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
            }
            _ => out.push(m.clone()),
        }
    }
    out
}

pub fn encode_chat_opts(tok: &Tokenizer, messages: &[ChatMessage], opts: &ChatOptions) -> Result<Vec<u32>> {
    let messages = &taking_turns(messages)[..];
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
    let forged = |m: &ChatMessage| forged_text(&m.content);
    if !messages.iter().any(forged) {
        return Ok(tok.encode(&render_opts(template, messages, opts, &bos, &eos)?, true));
    }
    // Render with sentinels in place of the message texts, then tokenize the template parts
    // with control tokens and the message texts without.
    let sentinel = |i: usize| format!("\u{E000}clamor-message-{i}\u{E001}");
    let masked: Vec<ChatMessage> = messages.iter().enumerate().map(|(i, m)| ChatMessage { content: sentinel(i), ..m.clone() }).collect();
    let mut rest = render_opts(template, &masked, opts, &bos, &eos)?;
    let mut out = Vec::new();
    for (i, m) in messages.iter().enumerate() {
        let s = sentinel(i);
        let Some(at) = rest.find(&s) else {
            return Err(Error::Ggml("chat template dropped or altered a message; cannot tokenize it safely".into()));
        };
        out.extend(tok.encode(&rest[..at], true));
        out.extend(tok.encode(&m.content, false));
        rest = rest[at + s.len()..].to_string();
    }
    out.extend(tok.encode(&rest, true));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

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
    for part in raw.split("<|channel|>").skip(1) {
        let (channel, rest) = part.split_once("<|message|>").unwrap_or((part, ""));
        let channel = channel.split_whitespace().next().unwrap_or("");
        let (content, closed) = match rest.find("<|end|>").or_else(|| rest.find("<|return|>")).or_else(|| rest.find("<|call|>")) {
            Some(i) => (&rest[..i], true),
            None => (rest.split("<|start|>").next().unwrap_or(rest), false),
        };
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

/// Hunyuan writes `<answer>\n...\n</answer>` (after its thinking, if any): keep what is inside.
pub fn strip_answer_tags(raw: &str) -> String {
    raw.replace("<answer>\n", "").replace("\n</answer>", "").replace("<answer>", "").replace("</answer>", "")
}

#[cfg(test)]
mod harmony_tests {
    use super::{gemma4_to_think, harmony_to_think, strip_answer_tags};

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
