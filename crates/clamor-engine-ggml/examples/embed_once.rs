//! Embed texts with an embedding model, on this machine, with nothing but the engine, and print
//! each vector's first numbers and the texts' similarities. For checking a newly supported
//! embedding model against another implementation (llama.cpp's llama-embedding, for one).
//!
//!     cargo run --release -p clamor-engine-ggml --example embed_once -- MODEL.gguf "text" ["text" ...] [--json]
use clamor_engine_ggml::*;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = &args[1];
    let json = args.iter().any(|a| a == "--json");
    let texts: Vec<&String> = args[2..].iter().filter(|a| *a != "--json").collect();
    let g = GgufFile::open(path).expect("open");
    let tok = Tokenizer::from_gguf(&g).expect("tokenizer");
    let hp = LlamaHparams::from_gguf(&g).expect("hyperparameters");
    assert!(hp.embed.is_some(), "not an embedding model (no pooling_type)");
    let ids: Vec<Vec<u32>> = texts.iter().map(|t| tok.encode_text(t)).collect();
    let n_ctx = ids.iter().map(|i| i.len()).max().unwrap_or(1) as u32;
    let mut s = LlamaStage::load(path, 0..hp.n_layer, StageOptions { device: CPU_DEVICE, n_ctx, ..Default::default() }).expect("load");
    let mut vs = Vec::new();
    for (i, t) in ids.iter().enumerate() {
        let t0 = std::time::Instant::now();
        let LlamaOutput::Embedding(v) = s.forward(i as u64, 0, LlamaInput::Tokens(t)).expect("forward") else { panic!("no vector") };
        if json {
            println!("{}", serde_json::to_string(&v).unwrap());
        } else {
            eprintln!("{:?}: {} tokens {:?}, {} numbers in {:.0} ms: {:?}", texts[i], t.len(), t, v.len(), t0.elapsed().as_secs_f64() * 1e3, &v[..6]);
        }
        vs.push(v);
    }
    if !json {
        for i in 0..vs.len() {
            for j in i + 1..vs.len() {
                eprintln!("similarity {i}-{j}: {:.4}", vs[i].iter().zip(&vs[j]).map(|(a, b)| a * b).sum::<f32>());
            }
        }
    }
}
