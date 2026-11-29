//! Tool calls in a model's reply. Models write them as text, each family its own way:
//!
//! - Qwen2.5, Qwen3 and other Hermes-style templates: `<tool_call>{"name": ..., "arguments":
//!   {...}}</tool_call>`, one block per call, possibly after some text or a `<think>` block.
//! - Llama 3.1+: the whole reply is a JSON object `{"name": ..., "parameters": {...}}`
//!   (sometimes after `<|python_tag|>`), or several separated by `;`.
//!
//! What is not a well-formed call stays text: a model that only talks about JSON is not calling.
use serde_json::Value;

/// One tool call: the function's name and its arguments (a JSON object).
#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    pub name: String,
    pub arguments: Value,
}

/// A reply split into its text and its tool calls.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct ParsedReply {
    /// The reply without the tool calls (any thinking included, as the model wrote it).
    pub content: String,
    pub calls: Vec<ToolCall>,
}

const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";

/// A call object: `name` and `arguments` (or Llama's `parameters`); arguments written as a JSON
/// string are decoded.
fn call_of(v: &Value) -> Option<ToolCall> {
    // OpenAI's own shape ({"function": {"name", "arguments"}}) is accepted too, and small Llama
    // models write {"type": "function", "function": "name", "parameters": {...}}.
    if let Some(f) = v.get("function").filter(|f| f.is_object()) {
        return call_of(f);
    }
    let name = v.get("name").or_else(|| v.get("function"))?.as_str()?.trim();
    if name.is_empty() {
        return None;
    }
    let args = v.get("arguments").or_else(|| v.get("parameters")).cloned().unwrap_or(Value::Object(Default::default()));
    let args = match args {
        Value::String(s) => serde_json::from_str(&s).unwrap_or(Value::String(s)),
        a => a,
    };
    Some(ToolCall { name: name.to_string(), arguments: args })
}

/// Where the answer starts: after a `<think>...</think>` block, if the reply opens with one.
fn after_thinking(text: &str) -> usize {
    if text.trim_start().starts_with("<think>") {
        if let Some(i) = text.find("</think>") {
            return i + "</think>".len();
        }
        return text.len(); // still thinking: no answer, no calls
    }
    0
}

pub fn parse(text: &str) -> ParsedReply {
    let start = after_thinking(text);
    let (head, body) = text.split_at(start);

    // Hermes style: <tool_call> blocks anywhere in the answer.
    if body.contains(OPEN) {
        let mut calls = Vec::new();
        let mut content = head.to_string();
        let mut rest = body;
        while let Some(i) = rest.find(OPEN) {
            let inner_start = i + OPEN.len();
            let close = rest[inner_start..].find(CLOSE);
            // The reply may end inside the block (no closing tag).
            let inner_end = close.map_or(rest.len(), |j| inner_start + j);
            let block_end = close.map_or(rest.len(), |_| inner_end + CLOSE.len());
            match serde_json::from_str::<Value>(rest[inner_start..inner_end].trim()).ok().as_ref().and_then(call_of) {
                Some(c) => {
                    content.push_str(&rest[..i]);
                    calls.push(c);
                }
                // Not a call after all: keep the block as text.
                None => content.push_str(&rest[..block_end]),
            }
            let after = &rest[block_end..];
            rest = after;
        }
        content.push_str(rest);
        if !calls.is_empty() {
            return ParsedReply { content: content.trim().to_string(), calls };
        }
        return ParsedReply { content: text.to_string(), calls };
    }

    // Llama style: the whole answer is one or more JSON call objects.
    let answer = body.trim().trim_start_matches("<|python_tag|>").trim();
    if answer.starts_with('{') {
        let mut calls = Vec::new();
        let mut rest = answer;
        let ok = loop {
            rest = rest.trim_start();
            if rest.is_empty() {
                break true;
            }
            let mut it = serde_json::Deserializer::from_str(rest).into_iter::<Value>();
            let Some(c) = it.next().and_then(Result::ok).as_ref().and_then(call_of) else { break false };
            calls.push(c);
            rest = rest[it.byte_offset()..].trim_start();
            // Calls follow one another, separated by ';' or nothing; anything else is prose.
            if let Some(r) = rest.strip_prefix(';') {
                rest = r;
            } else if !rest.is_empty() && !rest.starts_with('{') {
                break false;
            }
        };
        if ok && !calls.is_empty() {
            return ParsedReply { content: head.trim().to_string(), calls };
        }
    }
    ParsedReply { content: text.to_string(), calls: Vec::new() }
}

/// While a reply streams: how much of `text` can be shown as plain text, because no tool call
/// could start in it. Holds back from a `<tool_call>` (or the first part of one), and all of an
/// answer that opens like a Llama-style JSON call until the reply is done.
pub fn text_len_before_calls(text: &str) -> usize {
    let start = after_thinking(text);
    if start == text.len() && text.trim_start().starts_with("<think>") {
        return text.len(); // thinking: shown as it comes
    }
    let body = &text[start..];
    let b = body.trim_start();
    if b.starts_with('{') || b.starts_with("<|python_tag|>") || (!b.is_empty() && "<|python_tag|>".starts_with(b)) {
        return start;
    }
    if let Some(i) = body.find(OPEN) {
        return start + i;
    }
    // A trailing piece that could still become "<tool_call>".
    for n in (1..OPEN.len()).rev() {
        if body.ends_with(&OPEN[..n]) {
            return text.len() - n;
        }
    }
    text.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn hermes_calls() {
        let r = parse("<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>");
        assert_eq!(r.calls, vec![ToolCall { name: "get_weather".into(), arguments: json!({ "city": "Paris" }) }]);
        assert_eq!(r.content, "");
        // Two calls, text before, thinking first.
        let r = parse("<think>\nNeed both.\n</think>\n\nChecking.\n<tool_call>\n{\"name\": \"a\", \"arguments\": {}}\n</tool_call>\n<tool_call>\n{\"name\": \"b\", \"arguments\": \"{\\\"x\\\": 1}\"}\n</tool_call>");
        assert_eq!(r.calls.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(), ["a", "b"]);
        assert_eq!(r.calls[1].arguments, json!({ "x": 1 }), "arguments given as a JSON string are decoded");
        assert!(r.content.starts_with("<think>") && r.content.ends_with("Checking."), "{:?}", r.content);
        // The reply ended inside the block (no closing tag).
        assert_eq!(parse("<tool_call>\n{\"name\": \"a\", \"arguments\": {\"q\": 1}}").calls.len(), 1);
    }

    #[test]
    fn llama_calls() {
        let r = parse("{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}}");
        assert_eq!(r.calls, vec![ToolCall { name: "get_weather".into(), arguments: json!({ "city": "Paris" }) }]);
        let r = parse("<|python_tag|>{\"name\": \"a\", \"parameters\": {}}; {\"name\": \"b\", \"parameters\": {\"n\": 2}}");
        assert_eq!(r.calls.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(), ["a", "b"]);
        // How Llama 3.2 1B writes it (seen live).
        let r = parse("{\"type\": \"function\", \"function\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}}");
        assert_eq!(r.calls, vec![ToolCall { name: "get_weather".into(), arguments: json!({ "city": "Paris" }) }]);
        // OpenAI's shape.
        assert_eq!(parse("{\"type\": \"function\", \"function\": {\"name\": \"f\", \"arguments\": {}}}").calls[0].name, "f");
    }

    #[test]
    fn text_is_not_a_call() {
        for t in ["Sure! Here's JSON: {\"a\": 1}", "{\"not\": \"a call\"}", "<tool_call>not json</tool_call> hmm", "Plain answer.", "{\"name\": \"a\"} and then some words"] {
            let r = parse(t);
            assert!(r.calls.is_empty(), "{t}");
            assert_eq!(r.content, t);
        }
        assert!(parse("<think>\nI could call {\"name\": \"x\"}").calls.is_empty(), "unfinished thinking has no calls");
    }

    #[test]
    fn streaming_holds_back_calls() {
        assert_eq!(text_len_before_calls("Let me check. <tool_call>\n{\"na"), "Let me check. ".len());
        assert_eq!(text_len_before_calls("Let me check. <tool_"), "Let me check. ".len(), "a partial tag waits");
        assert_eq!(text_len_before_calls("Hello there"), "Hello there".len());
        assert_eq!(text_len_before_calls("{\"name\": "), 0, "a Llama-style call is held whole");
        assert_eq!(text_len_before_calls("<think>\nhmm"), "<think>\nhmm".len(), "thinking streams");
        let t = "<think>\nok\n</think>\n\n<tool_call>";
        assert_eq!(text_len_before_calls(t), t.len() - OPEN.len());
    }
}
