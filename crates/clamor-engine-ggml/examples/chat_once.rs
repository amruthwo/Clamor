//! Ask a model one question, on this machine, with nothing but the engine: load every layer,
//! render the chat template, greedy-decode, print the answer. For trying a newly supported model
//! when a whole Clamor node (and its memory headroom) is more than the machine has free.
//!
//!     cargo run --release -p clamor-engine-ggml --example chat_once -- MODEL.gguf "question" [max_words] [--think]
use clamor_engine_ggml::*;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (path, question) = (&args[1], &args[2]);
    let max: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(100);
    let think = args.iter().any(|a| a == "--think");
    let g = GgufFile::open(path).expect("open");
    let tok = Tokenizer::from_gguf(&g).expect("tokenizer");
    let hp = LlamaHparams::from_gguf(&g).expect("hyperparameters");
    let opts = ChatOptions { tools: None, enable_thinking: template_can_skip_thinking(&tok).then_some(think), ..Default::default() };
    let prompt = encode_chat_opts(&tok, &[ChatMessage::new("user", question)], &opts).expect("chat template");
    let n_ctx = (prompt.len() + max + 8) as u32;
    let so = StageOptions { device: CPU_DEVICE, n_ctx, kv_type: KvType::F16, ..Default::default() };
    let t0 = std::time::Instant::now();
    let mut s = LlamaStage::load(path, 0..hp.n_layer, so).expect("load");
    let loaded = t0.elapsed();
    // The ends of a turn, as the engine stops (GgmlExecutor: also by name, as files often leave
    // them out, such as Gemma's <end_of_turn>).
    let mut eos: Vec<u32> = [tok.eos, tok.eot].into_iter().flatten().collect();
    for name in ["<|eom_id|>", "<|eot_id|>", "<|im_end|>", "<end_of_turn>", "<|endoftext|>", "<|end_of_text|>", "<|return|>", "<turn|>"] {
        eos.extend(tok.token_id(name));
    }
    let mut out = Vec::new();
    let t1 = std::time::Instant::now();
    let mut input = prompt.clone();
    let mut pos = 0u32;
    for _ in 0..max {
        let logits = match s.forward_logits(1, pos, LlamaInput::Tokens(&input), Logits::Last).expect("forward") {
            LlamaOutput::Logits(l) => l,
            LlamaOutput::Hidden(_) | LlamaOutput::Embedding(_) => unreachable!(),
        };
        pos += input.len() as u32;
        let next = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap();
        if eos.contains(&next) {
            break;
        }
        out.push(next);
        input = vec![next];
    }
    let secs = t1.elapsed().as_secs_f64();
    println!("{}", tok.decode_reply(&out).trim());
    eprintln!("({} prompt words, {} written in {secs:.1} s, loaded in {:.1} s)", prompt.len(), out.len(), loaded.as_secs_f64());
}
