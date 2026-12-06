//! Chat templates rendered in Rust (minijinja) against Python jinja2 configured like Hugging
//! Face's apply_chat_template (tools/chat_ref.py), on each supported family's real template.
//!
//! Needs python3 with jinja2 + huggingface_hub and network access (skips without, unless
//! CLAMOR_REQUIRE_HF=1, set in CI).
use clamor_engine_ggml::*;
use serde_json::Value;

const REPOS: &[&str] = &["HuggingFaceTB/SmolLM2-360M-Instruct", "Qwen/Qwen2.5-0.5B-Instruct", "unsloth/Llama-3.2-1B-Instruct", "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "Qwen/Qwen3-0.6B", "Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.6-35B-A3B", "unsloth/Mistral-Small-3.2-24B-Instruct-2506", "microsoft/phi-4", "HuggingFaceTB/SmolLM3-3B", "Qwen/Qwen3-Coder-30B-A3B-Instruct", "ibm-granite/granite-4.2-8b", "microsoft/Phi-4-mini-instruct", "openai/gpt-oss-20b", "unsloth/gemma-3-4b-it", "Qwen/Qwen3-VL-2B-Instruct", "google/gemma-4-E2B-it", "tencent/Hy-MT2-7B", "tencent/Hunyuan-1.8B-Instruct", "LiquidAI/LFM2.5-1.2B-Instruct", "LiquidAI/LFM2.5-8B-A1B", "Qwen/Qwen4-35B-A3B/tokenizer-compat"];

fn conversations() -> Vec<Vec<ChatMessage>> {
    let m = ChatMessage::new;
    vec![
        vec![m("user", "Hi there!")],
        vec![m("system", "You are terse."), m("user", "What is 2+2?")],
        vec![m("user", "Name a colour."), m("assistant", "Blue."), m("user", "Another?")],
        vec![m("system", "  Leading and trailing spaces  \n"), m("user", "\n  Héllo 😀 中文\t\n")],
        vec![m("user", "Code:\n```rust\nfn main() {}\n```\nExplain it.")],
    ]
}

/// Tools offered to the model, and a whole round: the call, its result, the next turn.
fn tool_conversations() -> Vec<(Vec<ChatMessage>, Value)> {
    let tools = serde_json::json!([{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "The current weather in a city. Café-safe: ünïcode.",
            "parameters": { "type": "object", "properties": { "city": { "type": "string", "description": "City name" }, "unit": { "type": "string", "enum": ["c", "f"] } }, "required": ["city"] }
        }
    }]);
    let m = ChatMessage::new;
    let call = ChatMessage {
        role: "assistant".into(),
        content: String::new(),
        tool_calls: Some(vec![serde_json::json!({ "type": "function", "id": "call01001", "function": { "name": "get_weather", "arguments": { "city": "Paris", "unit": "c" } } })]),
        ..Default::default()
    };
    let result = ChatMessage { role: "tool".into(), content: "{\"temp\": 21}".into(), tool_call_id: Some("call01001".into()), name: Some("get_weather".into()), ..Default::default() };
    vec![
        (vec![m("user", "What's the weather in Paris?")], tools.clone()),
        (vec![m("system", "Be brief."), m("user", "Weather in Paris?"), call, result, m("user", "And tomorrow?")], tools),
    ]
}

/// Repositories whose templates take tools.
const TOOL_REPOS: &[&str] = &["Qwen/Qwen2.5-0.5B-Instruct", "unsloth/Llama-3.2-1B-Instruct", "Qwen/Qwen3-0.6B", "Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.6-35B-A3B", "unsloth/Mistral-Small-3.2-24B-Instruct-2506", "microsoft/phi-4", "HuggingFaceTB/SmolLM3-3B", "Qwen/Qwen3-Coder-30B-A3B-Instruct", "ibm-granite/granite-4.2-8b", "microsoft/Phi-4-mini-instruct", "openai/gpt-oss-20b"];

fn reference(repo: &str) -> Option<Value> {
    reference_for(repo, &serde_json::to_value(conversations()).unwrap(), "convs")
}

fn reference_for(repo: &str, convs_json: &Value, label: &str) -> Option<Value> {
    let dir = std::env::temp_dir().join(format!("clamor-chat-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let convs = dir.join(format!("{label}.json"));
    std::fs::write(&convs, serde_json::to_string(convs_json).unwrap()).unwrap();
    let out = dir.join(format!("{}-{label}.json", repo.replace('/', "_")));
    let tool = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools/chat_ref.py");
    let ok = std::process::Command::new("python3")
        .args([tool, repo, convs.to_str().unwrap(), out.to_str().unwrap()])
        .output()
        .map(|o| {
            if !o.status.success() {
                eprintln!("{}", String::from_utf8_lossy(&o.stderr));
            }
            o.status.success()
        })
        .unwrap_or(false);
    if !ok {
        if std::env::var("CLAMOR_REQUIRE_HF").as_deref() == Ok("1") {
            panic!("tools/chat_ref.py failed for {repo} (CLAMOR_REQUIRE_HF=1)");
        }
        eprintln!("skipping {repo}: python3 + jinja2 + huggingface_hub + network needed");
        return None;
    }
    Some(serde_json::from_str(&std::fs::read_to_string(out).unwrap()).unwrap())
}

#[test]
fn templates_render_like_hugging_face() {
    for repo in REPOS {
        let Some(r) = reference(repo) else { continue };
        let template = r["template"].as_str().unwrap();
        let (bos, eos) = (r["bos_token"].as_str().unwrap(), r["eos_token"].as_str().unwrap());
        for (i, (conv, want)) in conversations().iter().zip(r["rendered"].as_array().unwrap()).enumerate() {
            let got = render_chat(Some(template), conv, bos, eos).unwrap_or_else(|e| panic!("{repo} #{i}: {e}"));
            assert_eq!(got, want.as_str().unwrap(), "{repo}, conversation {i}");
        }
    }
}

/// Tool definitions, a tool call and its result render exactly as Hugging Face renders them
/// (spacing of the JSON included: the model was trained on it).
#[test]
fn tool_prompts_render_like_hugging_face() {
    let convs = tool_conversations();
    let json: Vec<Value> = convs.iter().map(|(m, t)| serde_json::json!({ "messages": m, "tools": t })).collect();
    for repo in TOOL_REPOS {
        let Some(r) = reference_for(repo, &Value::from(json.clone()), "tools") else { continue };
        let template = r["template"].as_str().unwrap();
        let (bos, eos) = (r["bos_token"].as_str().unwrap(), r["eos_token"].as_str().unwrap());
        for (i, ((msgs, tools), want)) in convs.iter().zip(r["rendered"].as_array().unwrap()).enumerate() {
            let got = render_with_tools(Some(template), msgs, Some(tools), bos, eos).unwrap_or_else(|e| panic!("{repo} #{i}: {e}"));
            assert_eq!(got, want.as_str().unwrap(), "{repo}, tool conversation {i}");
        }
    }
}
