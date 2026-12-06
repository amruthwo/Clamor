//! Check a real model the way Clamor would use it, from its GGUF header alone (no weights): the
//! architecture and tokenizer are supported, the hyperparameters load, every tensor a stage holding
//! all layers needs is listed, text tokenizes and decodes back, and the chat template renders plain,
//! with tools, and with thinking on and off. `tools/check_models.py` fetches the headers.
//!
//!     cargo run --release -p clamor-engine-ggml --example check_model -- HEADER.gguf [NAME]
//!
//! Prints one line per model ("ok ..." or "FAIL ...") and exits 1 on a failure.
use clamor_engine_ggml::*;

fn check(path: &str) -> std::result::Result<String, String> {
    let g = GgufFile::open(path).map_err(|e| format!("open: {e}"))?;
    let arch = g.get_str("general.architecture").unwrap_or_default();
    let pre = g.get_str("tokenizer.ggml.pre").unwrap_or_else(|| "gpt2".into());
    supports_model(&arch, &pre)?;
    let hp = LlamaHparams::from_gguf(&g).map_err(|e| format!("hyperparameters: {e}"))?;
    // Every tensor the loader would ask for exists (names and per-layer kinds).
    let names = stage_tensors(&g, &hp, 0..hp.n_layer, true).map_err(|e| format!("tensors: {e}"))?;
    if let Some(missing) = names.iter().find(|n| g.tensor_ne(n).is_none()) {
        return Err(format!("missing tensor {missing}"));
    }
    let tok = Tokenizer::from_gguf(&g).map_err(|e| format!("tokenizer: {e}"))?;
    let text = "Hello, world! Ünïcödé, 12345, code: fn main() {}";
    let ids = tok.encode(text, false);
    if tok.decode(&ids, false) != text {
        return Err(format!("tokenizer round trip: {:?}", tok.decode(&ids, false)));
    }
    // Embedding models never chat: their text gets the start and end tokens the file asks for
    // (Qwen3-Embedding pools the end token).
    if let Some(e) = hp.embed {
        let ids = tok.encode_text(text);
        if tok.add_eos && ids.last().copied() != tok.eos {
            return Err("an embedding text must end with the end token".into());
        }
        return Ok(format!("{arch}/{pre}, {} layers, embedding ({:?} pooling{}), {} tensors", hp.n_layer, e.pooling, if e.bidirectional { ", both ways" } else { "" }, names.len()));
    }
    // The chat template: plain, with tools (when it takes them), thinking on and off (when it
    // switches), and a tool call with its result.
    let msgs = vec![ChatMessage::new("system", "Be brief."), ChatMessage::new("user", "What is 2+2?")];
    encode_chat_opts(&tok, &msgs, &ChatOptions::default()).map_err(|e| format!("template: {e}"))?;
    let mut notes = Vec::new();
    if template_supports_tools(&tok) {
        let tools = serde_json::json!([{ "type": "function", "function": { "name": "get_weather", "description": "Weather in a city", "parameters": { "type": "object", "properties": { "city": { "type": "string" } }, "required": ["city"] } } }]);
        let mut call = ChatMessage::new("assistant", "");
        call.tool_calls = Some(vec![serde_json::json!({ "type": "function", "id": "call01001", "function": { "name": "get_weather", "arguments": { "city": "Paris" } } })]);
        let mut result = ChatMessage::new("tool", "{\"temp\": 21}");
        result.tool_call_id = Some("call01001".into());
        result.name = Some("get_weather".into());
        let with_call = vec![msgs[0].clone(), msgs[1].clone(), call, result];
        let opts = ChatOptions { tools: Some(tools), ..Default::default() };
        encode_chat_opts(&tok, &msgs, &opts).map_err(|e| format!("template with tools: {e}"))?;
        encode_chat_opts(&tok, &with_call, &opts).map_err(|e| format!("template with a tool call: {e}"))?;
        notes.push("tools");
    }
    if template_can_skip_thinking(&tok) {
        for on in [true, false] {
            encode_chat_opts(&tok, &msgs, &ChatOptions { enable_thinking: Some(on), ..Default::default() }).map_err(|e| format!("template, thinking {on}: {e}"))?;
        }
        notes.push("thinking switch");
    }
    let kind = match (hp.moe, hp.ssm) {
        (Some(m), _) if hp.ssm.is_some() => format!("hybrid MoE {}/{}", m.used, m.experts),
        // LFM2 MoE: short-conv layers instead of an SSM block.
        (Some(m), None) if hp.has_recurrent_state() => format!("hybrid MoE {}/{}", m.used, m.experts),
        (Some(m), None) => format!("MoE {}/{}", m.used, m.experts),
        (None, Some(_)) => "hybrid".into(),
        _ if hp.has_recurrent_state() => "hybrid".into(),
        _ => "dense".into(),
    };
    Ok(format!("{arch}/{pre}, {} layers, {kind}, {} tensors{}", hp.n_layer, names.len(), if notes.is_empty() { String::new() } else { format!(", {}", notes.join(", ")) }))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("usage: check_model HEADER.gguf [NAME]");
    let name = args.get(2).cloned().unwrap_or_else(|| path.clone());
    match check(path) {
        Ok(s) => println!("ok   {name}: {s}"),
        Err(e) => {
            println!("FAIL {name}: {e}");
            std::process::exit(1);
        }
    }
}
