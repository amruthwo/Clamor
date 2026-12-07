//! Ask a vision model one question about a picture, with nothing but the engine: encode the
//! picture, put its image words in the prompt, greedy-decode, print the answer.
//!
//!     cargo run --release -p clamor-engine-ggml --example see_once -- MODEL.gguf MMPROJ.gguf PICTURE "question" [max_words]
//!
//! CLAMOR_DEVICE=<index> runs the image encoder on that ggml device (a GPU); the model runs on the CPU.
use clamor_engine_ggml::*;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (path, mmproj, picture, question) = (&args[1], &args[2], &args[3], &args[4]);
    let max: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(100);
    let g = GgufFile::open(path).expect("open");
    let tok = Tokenizer::from_gguf(&g).expect("tokenizer");
    let hp = LlamaHparams::from_gguf(&g).expect("hyperparameters");
    let device = std::env::var("CLAMOR_DEVICE").ok().and_then(|d| d.parse().ok()).unwrap_or(CPU_DEVICE);
    let mut enc = VisionEncoder::load(mmproj, device, 0).expect("image encoder");
    let img = Rgb::decode(&std::fs::read(picture).expect("picture")).expect("decode");
    let t = std::time::Instant::now();
    let rows = enc.encode(&img).expect("encode");
    let n_words = (rows.len() / enc.hp.row_width() as usize) as u32;
    eprintln!("picture: {n_words} image words in {:.1} s", t.elapsed().as_secs_f64());
    let msg = ChatMessage { pictures: vec![n_words], ..ChatMessage::new("user", question) };
    let (prompt, spans) = encode_chat_layout(&tok, &[msg], &ChatOptions::default()).expect("chat template");
    let n_ctx = (prompt.len() + max + 8) as u32;
    let so = StageOptions { device: CPU_DEVICE, n_ctx, kv_type: KvType::F16, ..Default::default() };
    let mut s = LlamaStage::load(path, 0..hp.n_layer, so).expect("load");
    if hp.scales.mrope.iter().any(|x| *x > 0) {
        let (nx, ny) = enc.hp.grid(img.width, img.height);
        s.set_grids(1, vec![(spans[0].start, nx, ny)]);
    }
    s.set_pictures(1, vec![PictureRows { at: spans[0].start, rows }]).expect("pictures");
    let mut eos: Vec<u32> = [tok.eos, tok.eot].into_iter().flatten().collect();
    for name in ["<|im_end|>", "<end_of_turn>", "<|endoftext|>", "<turn|>"] {
        eos.extend(tok.token_id(name));
    }
    let mut out = Vec::new();
    let t1 = std::time::Instant::now();
    let mut input = prompt.clone();
    let mut pos = 0u32;
    for _ in 0..max {
        let logits = match s.forward_logits(1, pos, LlamaInput::Tokens(&input), Logits::Last).expect("forward") {
            LlamaOutput::Logits(l) => l,
            _ => unreachable!(),
        };
        pos += input.len() as u32;
        let next = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap();
        if eos.contains(&next) {
            break;
        }
        out.push(next);
        input = vec![next];
    }
    println!("{}", tok.decode_reply(&out).trim());
    eprintln!("({} prompt words, {} written in {:.1} s)", prompt.len(), out.len(), t1.elapsed().as_secs_f64());
}
