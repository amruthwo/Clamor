//! Tool calls in a model's reply. Models write them as text, each family its own way:
//!
//! - Qwen2.5, Qwen3 and other Hermes-style templates: `<tool_call>{"name": ..., "arguments":
//!   {...}}</tool_call>`, one block per call, possibly after some text or a `<think>` block.
//! - Llama 3.1+: the whole reply is a JSON object `{"name": ..., "parameters": {...}}`
//!   (sometimes after `<|python_tag|>`), or several separated by `;`.
//! - Qwen3.5/3.6/3.8, Qwen3-Coder and Qwen4: `<tool_call>` holding XML,
//!   `<function=NAME><parameter=P>value</parameter></function>` (values typed by the tool's schema).
//! - gpt-oss (harmony), Gemma 4 and LFM2 write their own forms; `Tokenizer::decode_reply` rewrites
//!   those into `<tool_call>{json}</tool_call>` (see `gemma4_calls`, `lfm2_calls`, and
//!   `chat::harmony_to_think`), so everything after decoding sees one form.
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

/// A canonical call block, as `decode_reply` writes the other families' calls.
pub fn call_block(name: &str, arguments: &Value) -> String {
    format!("{OPEN}{}{CLOSE}", serde_json::json!({ "name": name, "arguments": arguments }))
}

/// The JSON type a tool's schema gives a parameter ("string", "integer", ...), if it says.
fn param_type<'a>(tools: Option<&'a Value>, function: &str, param: &str) -> Option<&'a str> {
    tools?.as_array()?.iter().find_map(|t| {
        let f = t.get("function").unwrap_or(t);
        (f.get("name")?.as_str()? == function).then(|| f.get("parameters")?.get("properties")?.get(param)?.get("type")?.as_str()).flatten()
    })
}

/// Qwen's XML form inside a `<tool_call>` block: `<function=NAME>` and `<parameter=P>value
/// </parameter>` pairs. Values are text; one the schema types as something else than a string
/// is read as JSON when it parses ("3" -> 3, "true" -> true, "[1, 2]" -> [1, 2]); "02139" for a
/// string parameter stays "02139".
fn xml_call(inner: &str, tools: Option<&Value>) -> Option<ToolCall> {
    let rest = &inner[inner.find("<function=")? + "<function=".len()..];
    let end = rest.find('>')?;
    let name = rest[..end].trim().to_string();
    if name.is_empty() {
        return None;
    }
    let mut body = &rest[end + 1..];
    body = body.split("</function>").next().unwrap_or(body);
    let mut args = serde_json::Map::new();
    while let Some(i) = body.find("<parameter=") {
        let after = &body[i + "<parameter=".len()..];
        let Some(e) = after.find('>') else { break };
        let key = after[..e].trim().to_string();
        let v_all = &after[e + 1..];
        let (raw, next) = match v_all.find("</parameter>") {
            Some(j) => (&v_all[..j], &v_all[j + "</parameter>".len()..]),
            None => (v_all.split("<parameter=").next().unwrap_or(v_all), v_all.get(v_all.find("<parameter=").unwrap_or(v_all.len())..).unwrap_or("")),
        };
        // One newline on each side belongs to the format, not the value.
        let raw = raw.strip_prefix('\n').unwrap_or(raw);
        let raw = raw.strip_suffix('\n').unwrap_or(raw);
        let value = match param_type(tools, &name, &key) {
            Some("string") => Value::String(raw.to_string()),
            _ => serde_json::from_str(raw.trim()).unwrap_or_else(|_| Value::String(raw.to_string())),
        };
        args.insert(key, value);
        body = next;
    }
    Some(ToolCall { name, arguments: Value::Object(args) })
}

/// Hunyuan's call: the name on its own line, then the arguments as a fenced JSON block.
fn fenced_call(inner: &str) -> Option<ToolCall> {
    let (name, rest) = inner.split_once('\n')?;
    let name = name.trim();
    let body = rest.trim().strip_prefix("```json").or_else(|| rest.trim().strip_prefix("```"))?;
    let body = body.trim_end().strip_suffix("```").unwrap_or(body);
    let args: Value = serde_json::from_str(body.trim()).ok()?;
    (!name.is_empty() && !name.contains(char::is_whitespace) && args.is_object()).then(|| ToolCall { name: name.to_string(), arguments: args })
}

/// Calls in Hugging Face's or OpenAI's shape (`{"function": {"name", "arguments"}}`), read.
pub fn calls_of(values: &[Value]) -> Vec<ToolCall> {
    values.iter().filter_map(call_of).collect()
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
    parse_with(text, None)
}

/// `parse`, with the tools offered (their schemas type the values of Qwen's XML calls).
pub fn parse_with(text: &str, tools: Option<&Value>) -> ParsedReply {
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
            let inner = rest[inner_start..inner_end].trim();
            let call = if inner.starts_with("<function=") { xml_call(inner, tools) } else { serde_json::from_str::<Value>(inner).ok().as_ref().and_then(call_of).or_else(|| fenced_call(inner)) };
            match call {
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
            // Hunyuan wraps its calls in <tool_calls>.
            let content = content.replace("<tool_calls>", "").replace("</tool_calls>", "");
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

/// A small reader for the argument syntaxes below (Gemma 4's and Python's).
struct Reader<'a> {
    s: &'a str,
}

impl<'a> Reader<'a> {
    fn ws(&mut self) {
        self.s = self.s.trim_start();
    }
    fn eat(&mut self, t: &str) -> bool {
        self.ws();
        match self.s.strip_prefix(t) {
            Some(r) => {
                self.s = r;
                true
            }
            None => false,
        }
    }
    /// A bare word: a key, a function's name, a literal (letters, digits, `_ . - +`).
    fn word(&mut self) -> &'a str {
        self.ws();
        let n = self.s.find(|c: char| !(c.is_alphanumeric() || "_.-+".contains(c))).unwrap_or(self.s.len());
        let (w, r) = self.s.split_at(n);
        self.s = r;
        w
    }
    /// Text up to `end` (consumed); backslash escapes as in JSON and Python.
    fn quoted(&mut self, end: &str) -> Option<String> {
        let mut out = String::new();
        let mut it = self.s.char_indices();
        while let Some((i, c)) = it.next() {
            if self.s[i..].starts_with(end) {
                self.s = &self.s[i + end.len()..];
                return Some(out);
            }
            if c == '\\' && end.len() == 1 {
                match it.next().map(|(_, e)| e) {
                    Some('n') => out.push('\n'),
                    Some('t') => out.push('\t'),
                    Some(e) => out.push(e),
                    None => return None,
                }
            } else {
                out.push(c);
            }
        }
        None
    }
    /// A literal word: JSON's and Python's (true/True, null/None, numbers); else text.
    fn literal(w: &str) -> Value {
        match w {
            "true" | "True" => Value::Bool(true),
            "false" | "False" => Value::Bool(false),
            "null" | "None" => Value::Null,
            _ => serde_json::from_str::<serde_json::Number>(w).map(Value::Number).unwrap_or_else(|_| Value::String(w.to_string())),
        }
    }
    /// A value: string, number, literal, `[...]` or `{...}`. `gemma`: strings are `<|"|>...<|"|>`
    /// and object keys are bare; otherwise Python (quotes ' or ", keys quoted).
    fn value(&mut self, gemma: bool) -> Option<Value> {
        self.ws();
        if gemma && self.eat("<|\"|>") {
            return self.quoted("<|\"|>").map(Value::String);
        }
        for q in ["\"", "'"] {
            if self.eat(q) {
                return self.quoted(q).map(Value::String);
            }
        }
        if self.eat("[") {
            let mut items = Vec::new();
            while !self.eat("]") {
                items.push(self.value(gemma)?);
                if !self.eat(",") && !self.s.trim_start().starts_with(']') {
                    return None;
                }
            }
            return Some(Value::Array(items));
        }
        if self.eat("{") {
            let mut map = serde_json::Map::new();
            while !self.eat("}") {
                let key = match self.value(gemma)? {
                    Value::String(k) => k,
                    k => k.to_string(),
                };
                if !self.eat(":") {
                    return None;
                }
                map.insert(key, self.value(gemma)?);
                if !self.eat(",") && !self.s.trim_start().starts_with('}') {
                    return None;
                }
            }
            return Some(Value::Object(map));
        }
        let w = self.word();
        (!w.is_empty()).then(|| Self::literal(w))
    }
}

/// Rewrites calls whose syntax `parse` does not read: each closed one becomes a canonical
/// block; one still being written becomes an open `<tool_call>` (with the call once it reads
/// whole), so streaming holds it back. `one` reads the calls between `open` and `close`.
fn rewrite_calls(text: &str, open: &str, close: &str, one: impl Fn(&str) -> Option<Vec<ToolCall>>) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some(i) = rest.find(open) {
        out.push_str(&rest[..i]);
        let after = &rest[i + open.len()..];
        match after.find(close) {
            Some(j) => {
                match one(&after[..j]) {
                    Some(calls) => calls.iter().for_each(|c| out.push_str(&call_block(&c.name, &c.arguments))),
                    // Not a call after all: keep it as text.
                    None => out.push_str(&rest[i..i + open.len() + j + close.len()]),
                }
                rest = &after[j + close.len()..];
            }
            None => {
                // Still being written (or the reply ended inside it).
                out.push_str(OPEN);
                if let Some(calls) = one(after) {
                    let body: Vec<String> = calls.iter().map(|c| serde_json::json!({ "name": c.name, "arguments": c.arguments }).to_string()).collect();
                    out.push_str(&body.join(&format!("{CLOSE}{OPEN}")));
                }
                return out;
            }
        }
    }
    out.push_str(rest);
    out
}

/// Gemma 4: `<|tool_call>call:NAME{key:<|"|>text<|"|>,n:3}<tool_call|>`.
pub fn gemma4_calls(text: &str) -> String {
    rewrite_calls(text, "<|tool_call>", "<tool_call|>", |inner| {
        let mut r = Reader { s: inner.trim().strip_prefix("call:")? };
        let name = r.word().to_string();
        let args = r.value(true)?;
        (!name.is_empty() && args.is_object() && r.s.trim().is_empty()).then(|| vec![ToolCall { name, arguments: args }])
    })
}

/// LFM2: `<|tool_call_start|>[get_weather(city="Paris"), other(n=2)]<|tool_call_end|>`, Python.
pub fn lfm2_calls(text: &str) -> String {
    rewrite_calls(text, "<|tool_call_start|>", "<|tool_call_end|>", |inner| {
        let mut r = Reader { s: inner.trim() };
        let bracketed = r.eat("[");
        let mut calls = Vec::new();
        loop {
            let name = r.word().to_string();
            if name.is_empty() || !r.eat("(") {
                return None;
            }
            let mut args = serde_json::Map::new();
            while !r.eat(")") {
                let key = r.word().to_string();
                if key.is_empty() || !r.eat("=") {
                    return None;
                }
                args.insert(key, r.value(false)?);
                if !r.eat(",") && !r.s.trim_start().starts_with(')') {
                    return None;
                }
            }
            calls.push(ToolCall { name, arguments: Value::Object(args) });
            if !r.eat(",") {
                break;
            }
        }
        if bracketed && !r.eat("]") {
            return None;
        }
        r.s.trim().is_empty().then_some(calls)
    })
}

/// Phi-4-mini: `<|tool_call|>[{"name": ..., "arguments": {...}}]<|/tool_call|>` (a list or one).
pub fn phi_calls(text: &str) -> String {
    rewrite_calls(text, "<|tool_call|>", "<|/tool_call|>", |inner| {
        let v: Value = serde_json::from_str(inner.trim()).ok()?;
        let items = match v {
            Value::Array(a) => a,
            one => vec![one],
        };
        let calls: Option<Vec<ToolCall>> = items.iter().map(call_of).collect();
        calls.filter(|c| !c.is_empty())
    })
}

/// Mistral Small 3.2 and Devstral: `[TOOL_CALLS]NAME[CALL_ID]id[ARGS]{json}` for each call (the id
/// optional); older ones `[TOOL_CALLS][{"name": ..., "arguments": {...}}]`. Calls run to the end of
/// the reply (there is no closing marker).
pub fn mistral_calls(text: &str) -> String {
    const MARK: &str = "[TOOL_CALLS]";
    let Some(first) = text.find(MARK) else { return text.to_string() };
    let mut out = text[..first].to_string();
    let mut calls = Vec::new();
    let mut rest = &text[first..];
    // Ok(calls) when all of it reads; Err(true) when it may still be being written.
    let read = loop {
        rest = rest.trim_start();
        if rest.is_empty() {
            break Ok(());
        }
        let Some(r) = rest.strip_prefix(MARK) else { break Err(false) };
        let r = r.trim_start();
        if r.starts_with('[') || r.starts_with('{') {
            let mut it = serde_json::Deserializer::from_str(r).into_iter::<Value>();
            match it.next() {
                Some(Ok(v)) => {
                    let items = if let Value::Array(a) = v { a } else { vec![v] };
                    match items.iter().map(call_of).collect::<Option<Vec<_>>>() {
                        Some(c) => calls.extend(c),
                        None => break Err(false),
                    }
                    rest = &r[it.byte_offset()..];
                    continue;
                }
                Some(Err(e)) => break Err(e.is_eof()),
                None => break Err(true),
            }
        }
        let Some(a) = r.find("[ARGS]") else { break Err(!r.contains('[') || "[ARGS]".starts_with(&r[r.rfind('[').unwrap_or(0)..])) };
        let name = r[..a].split("[CALL_ID]").next().unwrap_or("").trim();
        let args = &r[a + "[ARGS]".len()..];
        let mut it = serde_json::Deserializer::from_str(args).into_iter::<Value>();
        match it.next() {
            Some(Ok(v)) if !name.is_empty() => {
                calls.push(ToolCall { name: name.to_string(), arguments: v });
                rest = &args[it.byte_offset()..];
            }
            Some(Err(e)) if e.is_eof() => break Err(true),
            None => break Err(true),
            _ => break Err(false),
        }
    };
    match read {
        Ok(()) => calls.iter().for_each(|c| out.push_str(&call_block(&c.name, &c.arguments))),
        // Still being written: held back while streaming.
        Err(true) => out.push_str(OPEN),
        // Not calls after all: the text as it was.
        Err(false) => out.push_str(&text[first..]),
    }
    out
}

/// LFM2's own form of calls, for the conversation so far (its template leaves `tool_calls` out).
pub fn lfm2_call_text(calls: &[Value]) -> String {
    fn py(v: &Value) -> String {
        match v {
            Value::Null => "None".into(),
            Value::Bool(b) => (if *b { "True" } else { "False" }).into(),
            Value::Number(n) => n.to_string(),
            Value::String(s) => serde_json::to_string(s).unwrap_or_default(),
            Value::Array(a) => format!("[{}]", a.iter().map(py).collect::<Vec<_>>().join(", ")),
            Value::Object(o) => format!("{{{}}}", o.iter().map(|(k, v)| format!("{}: {}", serde_json::to_string(k).unwrap_or_default(), py(v))).collect::<Vec<_>>().join(", ")),
        }
    }
    let one = |c: &Value| {
        let f = c.get("function").unwrap_or(c);
        let name = f.get("name").and_then(Value::as_str).unwrap_or("");
        let args = match f.get("arguments") {
            Some(Value::String(s)) => serde_json::from_str(s).unwrap_or(Value::Null),
            Some(a) => a.clone(),
            None => Value::Null,
        };
        let args = args.as_object().map(|o| o.iter().map(|(k, v)| format!("{k}={}", py(v))).collect::<Vec<_>>().join(", ")).unwrap_or_default();
        format!("{name}({args})")
    };
    format!("<|tool_call_start|>[{}]<|tool_call_end|>", calls.iter().map(one).collect::<Vec<_>>().join(", "))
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

    /// Qwen3.5/3.6/3.8, Qwen3-Coder, Qwen4 (as their templates show the format).
    #[test]
    fn qwen_xml_calls() {
        let tools = json!([{ "type": "function", "function": { "name": "get_weather", "parameters": { "type": "object", "properties": { "city": { "type": "string" }, "zip": { "type": "string" }, "days": { "type": "integer" }, "units": { "type": "object" } } } } }]);
        let t = "<think>\n\n</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=zip>\n02139\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=units>\n{\"temp\": \"c\"}\n</parameter>\n</function>\n</tool_call>";
        let r = parse_with(t, Some(&tools));
        assert_eq!(r.calls, vec![ToolCall { name: "get_weather".into(), arguments: json!({ "city": "Paris", "zip": "02139", "days": 3, "units": { "temp": "c" } }) }]);
        assert_eq!(r.content, "<think>\n\n</think>");
        // Values over several lines; no schema: JSON where it parses.
        let r = parse("<tool_call>\n<function=write>\n<parameter=text>\nline one\nline two\n</parameter>\n<parameter=n>\n2\n</parameter>\n</function>\n</tool_call>");
        assert_eq!(r.calls[0].arguments, json!({ "text": "line one\nline two", "n": 2 }));
        // The reply ended before the closing tags.
        assert_eq!(parse("<tool_call>\n<function=a>\n<parameter=q>\nhi").calls[0].arguments, json!({ "q": "hi" }));
        assert_eq!(text_len_before_calls("Checking.\n<tool_call>\n<function=get_"), "Checking.\n".len());
    }

    /// Gemma 4, as its template writes a call.
    #[test]
    fn gemma4_calls_become_blocks() {
        let t = gemma4_calls("Let me look.<|tool_call>call:get_weather{city:<|\"|>Paris, France<|\"|>,days:3,opts:{metric:true},tags:[<|\"|>a<|\"|>,2]}<tool_call|>");
        let r = parse(&t);
        assert_eq!(r.calls, vec![ToolCall { name: "get_weather".into(), arguments: json!({ "city": "Paris, France", "days": 3, "opts": { "metric": true }, "tags": ["a", 2] }) }]);
        assert_eq!(r.content, "Let me look.");
        // While it is being written: held back.
        let t = gemma4_calls("Let me look.<|tool_call>call:get_weather{city:<|\"|>Par");
        assert_eq!(text_len_before_calls(&t), "Let me look.".len());
        // Not a call: stays text.
        let t = "<|tool_call>nonsense<tool_call|>";
        assert_eq!(gemma4_calls(t), t);
    }

    /// LFM2: Python calls between its control tokens; and back again for the conversation.
    #[test]
    fn lfm2_calls_become_blocks_and_back() {
        let t = lfm2_calls("<|tool_call_start|>[get_weather(city=\"Paris\", days=3, metric=True), note(text='it\\'s \"fine\"', tags=[\"a\", None])]<|tool_call_end|>Checking.");
        let r = parse(&t);
        assert_eq!(r.calls, vec![
            ToolCall { name: "get_weather".into(), arguments: json!({ "city": "Paris", "days": 3, "metric": true }) },
            ToolCall { name: "note".into(), arguments: json!({ "text": "it's \"fine\"", "tags": ["a", null] }) },
        ]);
        assert_eq!(r.content, "Checking.");
        assert_eq!(text_len_before_calls(&lfm2_calls("<|tool_call_start|>[get_wea")), 0, "held back while written");
        // A call with no arguments, and without the list brackets.
        assert_eq!(parse(&lfm2_calls("<|tool_call_start|>now()<|tool_call_end|>")).calls[0].name, "now");
        let back = lfm2_call_text(&[json!({ "type": "function", "id": "x", "function": { "name": "get_weather", "arguments": { "city": "Paris", "metric": true, "n": null } } })]);
        assert_eq!(back, "<|tool_call_start|>[get_weather(city=\"Paris\", metric=True, n=None)]<|tool_call_end|>");
        assert_eq!(parse(&lfm2_calls(&back)).calls[0].arguments, json!({ "city": "Paris", "metric": true, "n": null }), "round trip");
    }

    /// Mistral Small 3.2 / Devstral (as their templates write calls), and the older list form.
    #[test]
    fn mistral_calls_become_blocks() {
        let r = parse(&mistral_calls("[TOOL_CALLS]get_weather[CALL_ID]call0000001[ARGS]{\"city\": \"Paris\"}[TOOL_CALLS]now[ARGS]{}"));
        assert_eq!(r.calls, vec![ToolCall { name: "get_weather".into(), arguments: json!({ "city": "Paris" }) }, ToolCall { name: "now".into(), arguments: json!({}) }]);
        assert_eq!(r.content, "");
        let r = parse(&mistral_calls("Let me check.[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}"));
        assert_eq!((r.calls.len(), r.content.as_str()), (1, "Let me check."));
        assert_eq!(parse(&mistral_calls("[TOOL_CALLS][{\"name\": \"a\", \"arguments\": {\"n\": 1}}]")).calls[0].arguments, json!({ "n": 1 }));
        // Being written: held back.
        for partial in ["Ok.[TOOL_CALLS]get_wea", "Ok.[TOOL_CALLS]get_weather[AR", "Ok.[TOOL_CALLS]get_weather[ARGS]{\"ci"] {
            assert_eq!(text_len_before_calls(&mistral_calls(partial)), "Ok.".len(), "{partial}");
        }
        // Not a call: the text as it was.
        assert_eq!(mistral_calls("[TOOL_CALLS] [ARGS] nonsense"), "[TOOL_CALLS] [ARGS] nonsense");
    }

    #[test]
    fn phi_and_hunyuan_calls() {
        let r = parse(&phi_calls("<|tool_call|>[{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}]<|/tool_call|>"));
        assert_eq!(r.calls, vec![ToolCall { name: "get_weather".into(), arguments: json!({ "city": "Paris" }) }]);
        assert_eq!(text_len_before_calls(&phi_calls("Sure.<|tool_call|>[{\"na")), "Sure.".len());
        // Hunyuan (its template's form).
        let r = parse("<tool_calls><tool_call>get_weather\n```json\n{\"city\": \"Paris\"}\n```</tool_call></tool_calls>");
        assert_eq!(r.calls, vec![ToolCall { name: "get_weather".into(), arguments: json!({ "city": "Paris" }) }]);
        assert_eq!(r.content, "");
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
