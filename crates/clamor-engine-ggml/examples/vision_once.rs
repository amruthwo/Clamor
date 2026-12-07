//! Encode one picture with an image encoder (mmproj file).
//!
//!     cargo run --release -p clamor-engine-ggml --example vision_once -- MMPROJ.gguf PICTURE [OUT_PREFIX]
//!
//! Prints the number of image words and the time; with OUT_PREFIX writes OUT_PREFIX.pixels.f32
//! (the encoder's input) and OUT_PREFIX.rows.f32 (its output), for tools/ref_vision.py.
use clamor_engine_ggml::{Rgb, VisionEncoder, CPU_DEVICE};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        anyhow::bail!("usage: vision_once MMPROJ.gguf PICTURE [OUT_PREFIX]");
    }
    // CLAMOR_DEVICE=<index> runs it on that ggml device (a GPU); default the CPU.
    let device = std::env::var("CLAMOR_DEVICE").ok().and_then(|d| d.parse().ok()).unwrap_or(CPU_DEVICE);
    let mut enc = VisionEncoder::load(&args[1], device, 0)?;
    let img = Rgb::decode(&std::fs::read(&args[2])?)?;
    let (px, w, h) = enc.pixels_sized(&img);
    let t = std::time::Instant::now();
    let rows = enc.encode_pixels_sized(&px, w, h)?;
    let n = rows.len() / enc.hp.row_width() as usize;
    println!("{}x{} picture ({w}x{h}) -> {n} image words of {} in {} ms ({} MB working memory)", img.width, img.height, enc.hp.out_dim, t.elapsed().as_millis(), enc.working_bytes() >> 20);
    if let Some(prefix) = args.get(3) {
        let raw = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        std::fs::write(format!("{prefix}.pixels.f32"), raw(&px))?;
        std::fs::write(format!("{prefix}.rows.f32"), raw(&rows))?;
    }
    Ok(())
}
