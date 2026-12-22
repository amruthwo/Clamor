//! How fast this machine runs a model with the engine alone: reading a prompt (prefill) and
//! writing (decode), on one device. For comparing builds and settings (CLAMOR_NO_REPACK=1 turns
//! off the CPU's repacked weights).
//!
//!     cargo run --release -p clamor-engine-ggml --example speed -- MODEL.gguf [prompt_words] [written] [device index]
use clamor_engine_ggml::*;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = &args[1];
    let n_prompt: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(512);
    let n_gen: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(32);
    let device: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(CPU_DEVICE);
    let g = GgufFile::open(path).expect("open");
    let hp = LlamaHparams::from_gguf(&g).expect("hyperparameters");
    let tok = Tokenizer::from_gguf(&g).expect("tokenizer");
    // Ordinary text, repeated to the length asked for.
    let text = "The quick brown fox jumps over the lazy dog while the farmer counts his sheep near the river. ".repeat(n_prompt / 10 + 1);
    let mut prompt = tok.encode(&text, false);
    prompt.truncate(n_prompt);
    let so = StageOptions { device, n_ctx: (prompt.len() + n_gen + 8) as u32, kv_type: KvType::F16, ..Default::default() };
    let t0 = std::time::Instant::now();
    let mut s = LlamaStage::load(path, 0..hp.n_layer, so).expect("load");
    let loaded = t0.elapsed().as_secs_f64();
    let step = |s: &mut LlamaStage, pos: u32, input: &[u32]| match s.forward_logits(1, pos, LlamaInput::Tokens(input), Logits::Last).expect("forward") {
        LlamaOutput::Logits(l) => l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap(),
        _ => unreachable!(),
    };
    let t1 = std::time::Instant::now();
    let mut next = step(&mut s, 0, &prompt);
    let prefill = t1.elapsed().as_secs_f64();
    let t2 = std::time::Instant::now();
    for i in 0..n_gen {
        next = step(&mut s, (prompt.len() + i) as u32, &[next]);
    }
    let decode = t2.elapsed().as_secs_f64();
    println!("prompt {} words in {:.2} s = {:.0} words/s; wrote {n_gen} in {:.2} s = {:.1} words/s (loaded in {loaded:.1} s)", prompt.len(), prefill, prompt.len() as f64 / prefill, decode, n_gen as f64 / decode);
}
