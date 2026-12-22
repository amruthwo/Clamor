//! Image encoders ("mmproj" files): a picture in, rows the size of the language model's word
//! embeddings out (one row per image word), which the head puts in the prompt where the picture
//! is (`LlamaStage::set_pictures`).
//!
//! Gemma 3: a SigLIP vision transformer (896x896 pictures, 14x14 patches), its 64x64 patches
//! averaged 4x4 into 256 image words, RMS-normed and projected to the model's width.
//!
//! Qwen3-VL: pictures keep their shape (resized to a multiple of 32 pixels each way, at most
//! `max_words` image words), 16x16 patches with 2-D RoPE and learned positions (interpolated to
//! the picture's grid), each 2x2 square of patches merged into one image word. Three of its
//! layers ("deepstack") also give rows, which the language model adds to its first layers'
//! outputs: each image word's row is its embedding, then those (`row_width`). Qwen3.5/3.6 use the
//! same encoder without deepstack layers.
//!
//! Gemma 4: pictures keep their shape (at most `max_words` image words, each side a multiple
//! of 48 pixels), 16x16 patches with learned row and column positions and 2-D RoPE, RMS-normed
//! blocks with clamped linear layers, each 3x3 square of patches averaged into one image word.

use crate::{gguf::GgufFile, sys, Error, Result};
use std::collections::HashMap;
use std::ffi::CString;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::ptr::null_mut;

type T = *mut sys::ggml_tensor;

/// A decoded picture: 8-bit RGB, row-major.
#[derive(Debug, Clone)]
pub struct Rgb {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl Rgb {
    /// Decode a PNG, JPEG or WebP file.
    pub fn decode(bytes: &[u8]) -> Result<Rgb> {
        let img = image::load_from_memory(bytes).map_err(|e| Error::Ggml(format!("cannot read the picture: {e}")))?;
        let rgb = img.to_rgb8();
        Ok(Rgb { width: rgb.width(), height: rgb.height(), data: rgb.into_raw() })
    }

    /// Resized to exactly `w` x `h` (bilinear, as Gemma 3's processor).
    pub fn resized(&self, w: u32, h: u32) -> Rgb {
        self.resized_with(w, h, image::imageops::FilterType::Triangle)
    }

    fn resized_with(&self, w: u32, h: u32, filter: image::imageops::FilterType) -> Rgb {
        if (w, h) == (self.width, self.height) {
            return self.clone();
        }
        let src = image::RgbImage::from_raw(self.width, self.height, self.data.clone()).expect("whole picture");
        let out = image::imageops::resize(&src, w, h, filter);
        Rgb { width: w, height: h, data: out.into_raw() }
    }
}

/// Which encoder a file holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Projector {
    Gemma3,
    Qwen3VL,
    Gemma4,
}

/// The encoder's sizes, from the file.
#[derive(Debug, Clone)]
pub struct VisionHparams {
    pub projector: Projector,
    pub image_size: u32,
    pub patch_size: u32,
    pub n_embd: u32,
    pub n_head: u32,
    pub n_layer: u32,
    pub eps: f32,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    /// The language model's width (the rows this encoder gives).
    pub out_dim: u32,
    /// Image words per picture (Gemma 3; Qwen3-VL's depend on the picture: `grid`).
    pub n_tokens: u32,
    /// Qwen3-VL: patches merged into one image word, per side (2).
    pub merge: u32,
    /// Qwen3-VL: the layers whose outputs also become rows for the language model's first layers.
    pub deepstack: Vec<u32>,
    /// Qwen3-VL: most image words per picture (bigger pictures are shrunk to fit).
    pub max_words: u32,
}

/// Qwen3-VL pictures: at most this many image words (about 1024 x 1024 pixels).
pub const QWEN_MAX_WORDS: u32 = 1024;
/// Gemma 4 pictures: at most this many image words (its processor's default, "max_soft_tokens").
pub const GEMMA4_MAX_WORDS: u32 = 280;

impl VisionHparams {
    pub fn from_gguf(g: &GgufFile) -> Result<Self> {
        let arch = g.get_str("general.architecture").unwrap_or_default();
        if arch != "clip" {
            return Err(Error::Gguf(format!("not an image encoder (architecture {arch:?})")));
        }
        // Files with sound and pictures (Gemma 4) name each side's type.
        let proj = g.get_str("clip.vision.projector_type").or_else(|| g.get_str("clip.projector_type")).unwrap_or_default();
        let projector = match proj.as_str() {
            "gemma3" => Projector::Gemma3,
            "qwen3vl_merger" => Projector::Qwen3VL,
            "gemma4v" => Projector::Gemma4,
            other => return Err(Error::Gguf(format!("image encoder type {other:?} is not supported yet"))),
        };
        let u = |k: &str| g.get_u32(&format!("clip.vision.{k}")).ok_or_else(|| Error::Gguf(format!("image encoder without clip.vision.{k}")));
        let three = |k: &str, d: f32| {
            let v = g.get_arr_f32(&format!("clip.vision.{k}")).unwrap_or_default();
            if v.len() == 3 { [v[0], v[1], v[2]] } else { [d; 3] }
        };
        Ok(VisionHparams {
            projector,
            image_size: u("image_size")?,
            patch_size: u("patch_size")?,
            n_embd: u("embedding_length")?,
            n_head: u("attention.head_count")?,
            n_layer: u("block_count")?,
            eps: g.get_f32("clip.vision.attention.layer_norm_epsilon").unwrap_or(1e-6),
            mean: three("image_mean", 0.5),
            std: three("image_std", 0.5),
            out_dim: u("projection_dim")?,
            // Gemma 3: 256 image words (64x64 patches pooled 4x4), unless the file says how much
            // to pool.
            n_tokens: match (projector, g.get_u32("clip.vision.projector.scale_factor")) {
                (Projector::Qwen3VL | Projector::Gemma4, _) => 0,
                (_, Some(k)) if k > 0 => (u("image_size")? / u("patch_size")? / k).pow(2),
                _ => 256,
            },
            merge: match projector {
                Projector::Qwen3VL => g.get_u32("clip.vision.spatial_merge_size").unwrap_or(2),
                // Gemma 4 averages 3x3 squares of patches.
                Projector::Gemma4 => g.get_u32("clip.vision.projector.scale_factor").filter(|k| *k > 0).unwrap_or(3),
                Projector::Gemma3 => 1,
            },
            deepstack: g.get_arr_bool("clip.vision.is_deepstack_layers").map(|v| v.iter().enumerate().filter(|(_, d)| **d).map(|(i, _)| i as u32).collect()).unwrap_or_default(),
            max_words: if projector == Projector::Gemma4 { GEMMA4_MAX_WORDS } else { QWEN_MAX_WORDS },
        })
    }

    /// Width of each image word's row: the language model's embedding, then one more per
    /// deepstack layer.
    pub fn row_width(&self) -> u32 {
        self.out_dim * (1 + self.deepstack.len() as u32)
    }

    /// The size (pixels) a `w` x `h` picture is resized to: Gemma 3's square; Qwen3-VL keeps
    /// the shape, each side a multiple of patch x merge (32), between 8 and `max_words` words
    /// (as Hugging Face's `smart_resize`, rounding half to even).
    pub fn input_size(&self, w: u32, h: u32) -> (u32, u32) {
        match self.projector {
            Projector::Gemma3 => (self.image_size, self.image_size),
            Projector::Qwen3VL => {
                let f = (self.patch_size * self.merge) as f64;
                let area = f * f;
                let (min_px, max_px) = (8.0 * area, self.max_words as f64 * area);
                let (wd, hd) = (w.max(1) as f64, h.max(1) as f64);
                let mut wb = (wd / f).round_ties_even() * f;
                let mut hb = (hd / f).round_ties_even() * f;
                if wb * hb > max_px {
                    let beta = (wd * hd / max_px).sqrt();
                    wb = (wd / beta / f).floor() * f;
                    hb = (hd / beta / f).floor() * f;
                } else if wb * hb < min_px {
                    let beta = (min_px / (wd * hd)).sqrt();
                    wb = (wd * beta / f).ceil() * f;
                    hb = (hd * beta / f).ceil() * f;
                }
                (wb.max(f) as u32, hb.max(f) as u32)
            }
            // As Hugging Face's get_aspect_ratio_preserving_size: the largest size with at most
            // max_words x merge^2 patches, each side a multiple of patch x merge.
            Projector::Gemma4 => {
                let (p, m) = (self.patch_size as f64, self.merge as f64);
                let side = p * m;
                let target = self.max_words as f64 * m * m * p * p;
                let (wd, hd) = (w.max(1) as f64, h.max(1) as f64);
                let k = (target / (wd * hd)).sqrt();
                let (mut tw, mut th) = ((k * wd / side).floor() * side, (k * hd / side).floor() * side);
                let longest = (self.max_words as f64).floor() * side;
                if th == 0.0 && tw == 0.0 {
                    (tw, th) = (side, side);
                } else if th == 0.0 {
                    th = side;
                    tw = ((wd / hd).floor() * side).min(longest).max(side);
                } else if tw == 0.0 {
                    tw = side;
                    th = ((hd / wd).floor() * side).min(longest).max(side);
                }
                (tw as u32, th as u32)
            }
        }
    }

    /// A `w` x `h` picture's image words as a grid (columns, rows).
    pub fn grid(&self, w: u32, h: u32) -> (u32, u32) {
        match self.projector {
            Projector::Gemma3 => {
                let side = (self.n_tokens as f64).sqrt() as u32;
                (side, side)
            }
            Projector::Qwen3VL | Projector::Gemma4 => {
                let (iw, ih) = self.input_size(w, h);
                let k = self.patch_size * self.merge;
                (iw / k, ih / k)
            }
        }
    }

    /// Image words of a `w` x `h` picture.
    pub fn words(&self, w: u32, h: u32) -> u32 {
        let (c, r) = self.grid(w, h);
        c * r
    }

    /// Patches per side.
    fn side(&self) -> u32 {
        self.image_size / self.patch_size
    }
}

/// A Gemma 4 block: RMS norms (weights only), q/k normed per head, norms after attention and
/// the feed-forward block, a gated GELU; every linear layer clamps its input and output
/// (`clamp`: input min, max, output min, max, for q, k, v, o, gate, up, down).
struct G4Block {
    ln1: T,
    ln2: T,
    q_norm: T,
    k_norm: T,
    post_attn: T,
    post_ffn: T,
    lin: [T; 7],
    clamp: [[f32; 4]; 7],
}

struct Block {
    ln1: [T; 2],
    ln2: [T; 2],
    /// Separate q, k, v (Gemma 3), or one matrix giving all three (Qwen3-VL: `qkv`).
    q: [T; 2],
    k: [T; 2],
    v: [T; 2],
    qkv: Option<[T; 2]>,
    o: [T; 2],
    up: [T; 2],
    down: [T; 2],
    /// Qwen3-VL: this layer's output also goes, merged 2x2, through its own norm and two-layer
    /// MLP to the language model (a deepstack layer).
    deepstack: Option<[[T; 2]; 3]>,
}

/// A loaded image encoder on one device.
pub struct VisionEncoder {
    pub hp: VisionHparams,
    backend: sys::ggml_backend_t,
    w_ctx: *mut sys::ggml_context,
    w_buf: sys::ggml_backend_buffer_t,
    galloc: sys::ggml_gallocr_t,
    patch: [T; 2],
    /// Qwen3-VL: the second frame's patch weights (a still picture is both frames).
    patch1: T,
    pos: T,
    post_ln: [T; 2],
    soft_norm: T,
    proj: T,
    /// Qwen3-VL: the merger's two layers (after merging 2x2 patches).
    merger: [[T; 2]; 2],
    blocks: Vec<Block>,
    /// Gemma 4's blocks; its x and y position tables; standardization after pooling (bias,
    /// scale), when the file has it.
    g4: Vec<G4Block>,
    pos_xy: [T; 2],
    std: Option<[T; 2]>,
}

// The ggml handles are only used from one thread at a time (callers hold it behind a lock).
unsafe impl Send for VisionEncoder {}

impl Drop for VisionEncoder {
    fn drop(&mut self) {
        unsafe {
            sys::ggml_gallocr_free(self.galloc);
            sys::ggml_backend_buffer_free(self.w_buf);
            sys::ggml_free(self.w_ctx);
            sys::ggml_backend_free(self.backend);
        }
    }
}

fn cname(s: &str) -> CString {
    CString::new(s).expect("tensor names have no NUL")
}

impl VisionEncoder {
    /// Load the encoder in `path` on ggml device `device` (`crate::CPU_DEVICE` for the CPU), with
    /// `n_threads` CPU threads (0: the performance cores).
    pub fn load(path: &str, device: usize, n_threads: usize) -> Result<Self> {
        crate::quiet_logs();
        let g = GgufFile::open_with_meta(path)?;
        let hp = VisionHparams::from_gguf(&g)?;
        let names: Vec<String> = g.tensors().into_iter().map(|t| t.name).filter(|n| (n.starts_with("v.") || n.starts_with("mm.")) && !n.starts_with("mm.a.")).collect();
        unsafe {
            let dev = if device == crate::CPU_DEVICE { sys::ggml_backend_reg_dev_get(sys::ggml_backend_cpu_reg(), 0) } else { sys::ggml_backend_dev_get(device) };
            if dev.is_null() {
                return Err(Error::NoDevice(device.to_string()));
            }
            let backend = sys::ggml_backend_dev_init(dev, std::ptr::null());
            if backend.is_null() {
                return Err(Error::Ggml("backend init failed".into()));
            }
            if sys::ggml_backend_is_cpu(backend) {
                let n = if n_threads == 0 { crate::cpu::default_threads() } else { n_threads };
                sys::ggml_backend_cpu_set_n_threads(backend, n as i32);
            }
            // (+ room for views: Gemma 4's two position tables.)
            let w_ctx = sys::ggml_init(sys::ggml_init_params { mem_size: sys::ggml_tensor_overhead() * (names.len() + 4), mem_buffer: null_mut(), no_alloc: true });
            let mut by_name: HashMap<String, T> = HashMap::new();
            let mut sources = Vec::new();
            for n in &names {
                let meta = g.meta_tensor(n).ok_or_else(|| Error::Gguf(format!("missing tensor {n}")))?;
                let t = sys::ggml_dup_tensor(w_ctx, meta);
                sys::ggml_set_name(t, cname(n).as_ptr());
                sources.push((t, g.tensor_file_offset(n).unwrap()));
                by_name.insert(n.clone(), t);
            }
            let w_buf = sys::ggml_backend_alloc_ctx_tensors(w_ctx, backend);
            let galloc = sys::ggml_gallocr_new(sys::ggml_backend_get_default_buffer_type(backend));
            // From here on the encoder owns everything (Drop frees it on an early return).
            let mut enc = VisionEncoder { hp: hp.clone(), backend, w_ctx, w_buf, galloc, patch: [null_mut(); 2], patch1: null_mut(), pos: null_mut(), post_ln: [null_mut(); 2], soft_norm: null_mut(), proj: null_mut(), merger: [[null_mut(); 2]; 2], blocks: Vec::new(), g4: Vec::new(), pos_xy: [null_mut(); 2], std: None };
            if w_buf.is_null() {
                return Err(Error::Ggml("cannot allocate the image encoder on the device".into()));
            }
            let mut f = File::open(path).map_err(|e| Error::Gguf(format!("{path}: {e}")))?;
            let mut scratch = Vec::new();
            for (t, off) in sources {
                let nbytes = sys::ggml_nbytes(t);
                scratch.resize(nbytes, 0u8);
                f.seek(SeekFrom::Start(off)).and_then(|_| f.read_exact(&mut scratch)).map_err(|e| Error::Gguf(format!("reading the image encoder: {e}")))?;
                sys::ggml_backend_tensor_set(t, scratch.as_ptr().cast(), 0, nbytes);
            }
            let get = |n: &str| by_name.get(n).copied().ok_or_else(|| Error::Gguf(format!("image encoder without {n}")));
            let wb = |n: &str| -> Result<[T; 2]> { Ok([get(&format!("{n}.weight"))?, get(&format!("{n}.bias"))?]) };
            if hp.projector == Projector::Gemma4 {
                // A one-value tensor's value, read from the file (the clamps' limits).
                let mut scalar = |n: &str, d: f32| -> Result<f32> {
                    let Some(off) = g.tensor_file_offset(n) else { return Ok(d) };
                    let mut b = [0u8; 4];
                    f.seek(SeekFrom::Start(off)).and_then(|_| f.read_exact(&mut b)).map_err(|e| Error::Gguf(format!("reading {n}: {e}")))?;
                    Ok(f32::from_le_bytes(b))
                };
                enc.patch = [get("v.patch_embd.weight")?, null_mut()];
                let pos = get("v.position_embd.weight")?;
                let (rows, nb1, nb2) = ((*pos).ne[1], (*pos).nb[1], (*pos).nb[2]);
                // [width, positions, 2]: the column table, then the row table.
                enc.pos_xy = [sys::ggml_view_2d(w_ctx, pos, (*pos).ne[0], rows, nb1, 0), sys::ggml_view_2d(w_ctx, pos, (*pos).ne[0], rows, nb1, nb2)];
                enc.proj = get("mm.input_projection.weight")?;
                enc.std = match (get("v.std_bias"), get("v.std_scale")) {
                    (Ok(b), Ok(s)) => Some([b, s]),
                    _ => None,
                };
                for l in 0..hp.n_layer {
                    let p = |s: &str| format!("v.blk.{l}.{s}");
                    let names = ["attn_q", "attn_k", "attn_v", "attn_out", "ffn_gate", "ffn_up", "ffn_down"];
                    let mut lin = [null_mut(); 7];
                    let mut clamp = [[0f32; 4]; 7];
                    for (i, n) in names.iter().enumerate() {
                        lin[i] = get(&p(&format!("{n}.weight")))?;
                        let lim = |k: &str, d: f32, sc: &mut dyn FnMut(&str, f32) -> Result<f32>| sc(&p(&format!("{n}.{k}")), d);
                        clamp[i] = [lim("input_min", f32::MIN, &mut scalar)?, lim("input_max", f32::MAX, &mut scalar)?, lim("output_min", f32::MIN, &mut scalar)?, lim("output_max", f32::MAX, &mut scalar)?];
                    }
                    let w = |n: &str| get(&p(&format!("{n}.weight")));
                    enc.g4.push(G4Block { ln1: w("ln1")?, ln2: w("ln2")?, q_norm: w("attn_q_norm")?, k_norm: w("attn_k_norm")?, post_attn: w("attn_post_norm")?, post_ffn: w("ffn_post_norm")?, lin, clamp });
                }
                return Ok(enc);
            }
            enc.patch = wb("v.patch_embd")?;
            enc.pos = get("v.position_embd.weight")?;
            enc.post_ln = wb("v.post_ln")?;
            let qwen = hp.projector == Projector::Qwen3VL;
            if qwen {
                enc.patch1 = get("v.patch_embd.weight.1")?;
                enc.merger = [wb("mm.0")?, wb("mm.2")?];
            } else {
                enc.soft_norm = get("mm.soft_emb_norm.weight")?;
                enc.proj = get("mm.input_projection.weight")?;
            }
            let none = [null_mut(); 2];
            for l in 0..hp.n_layer {
                let p = |s: &str| format!("v.blk.{l}.{s}");
                let (mut up, mut down) = (wb(&p("ffn_up"))?, wb(&p("ffn_down"))?);
                // Some conversions swapped the names: "down" is the one that takes the width.
                if (*down[0]).ne[0] == hp.n_embd as i64 && (*up[0]).ne[0] != hp.n_embd as i64 {
                    std::mem::swap(&mut up, &mut down);
                }
                let (q, k, v, qkv) = if qwen { (none, none, none, Some(wb(&p("attn_qkv"))?)) } else { (wb(&p("attn_q"))?, wb(&p("attn_k"))?, wb(&p("attn_v"))?, None) };
                let deepstack = if hp.deepstack.contains(&l) {
                    let d = |s: &str| format!("v.deepstack.{l}.{s}");
                    Some([wb(&d("norm"))?, wb(&d("fc1"))?, wb(&d("fc2"))?])
                } else {
                    None
                };
                enc.blocks.push(Block { ln1: wb(&p("ln1"))?, ln2: wb(&p("ln2"))?, q, k, v, qkv, o: wb(&p("attn_out"))?, up, down, deepstack });
            }
            Ok(enc)
        }
    }

    /// The picture as the encoder's input: resized to its size, scaled to 0..1, normalized per
    /// channel; channel-planar (`[3][h][w]`).
    pub fn pixels(&self, img: &Rgb) -> Vec<f32> {
        self.pixels_sized(img).0
    }

    /// `pixels`, with the size they are for (`VisionHparams::input_size`).
    pub fn pixels_sized(&self, img: &Rgb) -> (Vec<f32>, u32, u32) {
        let (w, h) = self.hp.input_size(img.width, img.height);
        // Qwen3-VL's processor resizes bicubic; Gemma 3's bilinear.
        let filter = if self.hp.projector == Projector::Gemma3 { image::imageops::FilterType::Triangle } else { image::imageops::FilterType::CatmullRom };
        let r = img.resized_with(w, h, filter);
        let n = (w * h) as usize;
        let mut out = vec![0f32; 3 * n];
        for (i, px) in r.data.chunks(3).enumerate() {
            for c in 0..3 {
                out[c * n + i] = (px[c] as f32 / 255.0 - self.hp.mean[c]) / self.hp.std[c];
            }
        }
        (out, w, h)
    }

    /// Encode a picture: one row of `VisionHparams::row_width` f32 per image word (`grid`).
    pub fn encode(&mut self, img: &Rgb) -> Result<Vec<f32>> {
        let (px, w, h) = self.pixels_sized(img);
        self.encode_pixels_sized(&px, w, h)
    }

    /// Bytes of working memory its last picture took (0 before the first).
    pub fn working_bytes(&self) -> u64 {
        unsafe { sys::ggml_gallocr_get_buffer_size(self.galloc, 0) as u64 }
    }

    /// Encode pixels already prepared (`pixels`): for tests against a reference.
    pub fn encode_pixels(&mut self, px: &[f32]) -> Result<Vec<f32>> {
        let s = self.hp.image_size;
        self.encode_pixels_sized(px, s, s)
    }

    /// Encode pixels already prepared (`pixels_sized`) for a `w` x `h` input.
    pub fn encode_pixels_sized(&mut self, px: &[f32], w: u32, h: u32) -> Result<Vec<f32>> {
        if px.len() != 3 * (w * h) as usize {
            return Err(Error::Ggml(format!("{} pixel values, expected 3 x {w} x {h}", px.len())));
        }
        match self.hp.projector {
            Projector::Gemma3 if (w, h) == (self.hp.image_size, self.hp.image_size) => self.encode_gemma3(px),
            Projector::Gemma3 => Err(Error::Ggml(format!("Gemma 3's encoder takes {0} x {0} pixels", self.hp.image_size))),
            Projector::Qwen3VL => self.encode_qwen3vl(px, w, h),
            Projector::Gemma4 => self.encode_gemma4(px, w, h),
        }
    }

    fn encode_gemma3(&mut self, px: &[f32]) -> Result<Vec<f32>> {
        let hp = self.hp.clone();
        let s = hp.image_size as i64;
        let (e, nh) = (hp.n_embd as i64, hp.n_head as i64);
        let dh = e / nh;
        let side = hp.side() as i64;
        let np = side * side;
        let graph_size = 64 * hp.n_layer as usize + 64;
        unsafe {
            let ctx = sys::ggml_init(sys::ggml_init_params {
                mem_size: sys::ggml_tensor_overhead() * graph_size + sys::ggml_graph_overhead_custom(graph_size, false),
                mem_buffer: null_mut(),
                no_alloc: true,
            });
            struct Ctx(*mut sys::ggml_context);
            impl Drop for Ctx {
                fn drop(&mut self) {
                    unsafe { sys::ggml_free(self.0) }
                }
            }
            let _guard = Ctx(ctx);
            let gf = sys::ggml_new_graph_custom(ctx, graph_size, false);
            let norm = |x: T, w: [T; 2]| sys::ggml_add(ctx, sys::ggml_mul(ctx, sys::ggml_norm(ctx, x, hp.eps), w[0]), w[1]);

            // Sums in f32: GPUs with fast f16 otherwise add up in f16, and the error grows layer
            // by layer (14% after 27 layers on an M1 GPU under Vulkan).
            let mm = |w: T, x: T| {
                let r = sys::ggml_mul_mat(ctx, w, x);
                sys::ggml_prec_set_acc(r, sys::ggml_prec::GGML_PREC_F32);
                r
            };
            let lin = |x: T, w: [T; 2]| sys::ggml_add(ctx, mm(w[0], x), w[1]);
            let raw = sys::ggml_new_tensor_4d(ctx, sys::ggml_type::GGML_TYPE_F32, s, s, 3, 1);
            sys::ggml_set_input(raw);
            // Patches: a 14x14 convolution with stride 14, as im2col and a matmul with f32 sums
            // (ggml_conv_2d's own matmul adds up in f16 on some GPUs) -> [e, np].
            let ps = hp.patch_size as i32;
            let cols = sys::ggml_im2col(ctx, self.patch[0], raw, ps, ps, 0, 0, 1, 1, true, sys::ggml_type::GGML_TYPE_F32);
            let kw = (*self.patch[0]).ne[0] * (*self.patch[0]).ne[1] * (*self.patch[0]).ne[2];
            let cols = sys::ggml_reshape_2d(ctx, cols, kw, np);
            let mut x = mm(sys::ggml_reshape_2d(ctx, self.patch[0], kw, e), cols);
            x = sys::ggml_add(ctx, x, self.patch[1]);
            x = sys::ggml_add(ctx, x, self.pos);
            let scale = 1.0 / (dh as f32).sqrt();
            for b in &self.blocks {
                let h = norm(x, b.ln1);
                let q = sys::ggml_reshape_3d(ctx, lin(h, b.q), dh, nh, np);
                let k = sys::ggml_reshape_3d(ctx, lin(h, b.k), dh, nh, np);
                let v = sys::ggml_reshape_3d(ctx, lin(h, b.v), dh, nh, np);
                // Every patch sees every patch. Flash attention keeps memory to the batch (the
                // plain path would hold np x np scores per head: 1 GB here).
                let q = sys::ggml_permute(ctx, q, 0, 2, 1, 3);
                let k = sys::ggml_cast(ctx, sys::ggml_permute(ctx, k, 0, 2, 1, 3), sys::ggml_type::GGML_TYPE_F16);
                let v = sys::ggml_cast(ctx, sys::ggml_permute(ctx, v, 0, 2, 1, 3), sys::ggml_type::GGML_TYPE_F16);
                let a = sys::ggml_flash_attn_ext(ctx, q, k, v, null_mut(), scale, 0.0, 0.0);
                sys::ggml_prec_set_acc(a, sys::ggml_prec::GGML_PREC_F32);
                let a = sys::ggml_reshape_2d(ctx, a, e, np);
                x = sys::ggml_add(ctx, x, lin(a, b.o));
                let h = norm(x, b.ln2);
                let h = lin(sys::ggml_gelu(ctx, lin(h, b.up)), b.down);
                x = sys::ggml_add(ctx, x, h);
            }
            x = norm(x, self.post_ln);
            // Average the patches in k x k squares: [e, np] -> [side, side, e] -> pool -> [e, n].
            let k = (side as f64 / (hp.n_tokens as f64).sqrt()).round() as i32;
            let t = sys::ggml_cont(ctx, sys::ggml_transpose(ctx, x));
            let t = sys::ggml_reshape_4d(ctx, t, side, side, e, 1);
            let t = sys::ggml_pool_2d(ctx, t, sys::ggml_op_pool_GGML_OP_POOL_AVG, k, k, k, k, 0.0, 0.0);
            let n_out = (*t).ne[0] * (*t).ne[1];
            let t = sys::ggml_reshape_2d(ctx, t, n_out, e);
            let mut y = sys::ggml_cont(ctx, sys::ggml_transpose(ctx, t));
            y = sys::ggml_mul(ctx, sys::ggml_rms_norm(ctx, y, hp.eps), self.soft_norm);
            // The projection is stored [width, out]: transposed for the matmul.
            let pw = sys::ggml_cont(ctx, sys::ggml_transpose(ctx, self.proj));
            let out = mm(pw, y);
            sys::ggml_set_output(out);
            sys::ggml_build_forward_expand(gf, out);

            for i in 0..sys::ggml_graph_n_nodes(gf) {
                let node = sys::ggml_graph_node(gf, i);
                if !sys::ggml_backend_supports_op(self.backend, node) {
                    let device = crate::cstr(sys::ggml_backend_name(self.backend));
                    return Err(Error::Unsupported { device, op: crate::cstr(sys::ggml_op_desc(node)) });
                }
            }
            if !sys::ggml_gallocr_alloc_graph(self.galloc, gf) {
                return Err(Error::Ggml("cannot allocate the image encoder's graph".into()));
            }
            sys::ggml_backend_tensor_set(raw, px.as_ptr().cast(), 0, px.len() * 4);
            let st = sys::ggml_backend_graph_compute(self.backend, gf);
            if !matches!(st, sys::ggml_status::GGML_STATUS_SUCCESS) {
                return Err(Error::Ggml(format!("image encoder failed: {st:?}")));
            }
            let mut v = vec![0f32; sys::ggml_nbytes(out) / 4];
            sys::ggml_backend_tensor_get(out, v.as_mut_ptr().cast(), 0, v.len() * 4);
            if (*out).ne[0] != hp.out_dim as i64 {
                return Err(Error::Ggml(format!("image encoder gives rows of {}, expected {}", (*out).ne[0], hp.out_dim)));
            }
            Ok(v)
        }
    }

    fn encode_qwen3vl(&mut self, px: &[f32], w: u32, h: u32) -> Result<Vec<f32>> {
        let hp = self.hp.clone();
        let (ps, mg) = (hp.patch_size as i64, hp.merge as i64);
        if mg != 2 || w as i64 % (ps * mg) != 0 || h as i64 % (ps * mg) != 0 {
            return Err(Error::Ggml(format!("Qwen3-VL's encoder takes sides that are multiples of {} pixels (merging {mg} x {mg})", ps * mg)));
        }
        let (e, nh) = (hp.n_embd as i64, hp.n_head as i64);
        let dh = e / nh;
        let (pw, ph) = (w as i64 / ps, h as i64 / ps);
        let np = pw * ph;
        let graph_size = 96 * hp.n_layer as usize + 128;
        unsafe {
            let ctx = sys::ggml_init(sys::ggml_init_params {
                mem_size: sys::ggml_tensor_overhead() * graph_size + sys::ggml_graph_overhead_custom(graph_size, false),
                mem_buffer: null_mut(),
                no_alloc: true,
            });
            struct Ctx(*mut sys::ggml_context);
            impl Drop for Ctx {
                fn drop(&mut self) {
                    unsafe { sys::ggml_free(self.0) }
                }
            }
            let _guard = Ctx(ctx);
            let gf = sys::ggml_new_graph_custom(ctx, graph_size, false);
            let norm = |x: T, w: [T; 2]| sys::ggml_add(ctx, sys::ggml_mul(ctx, sys::ggml_norm(ctx, x, hp.eps), w[0]), w[1]);
            // Sums in f32 (see encode_gemma3).
            let mm = |w: T, x: T| {
                let r = sys::ggml_mul_mat(ctx, w, x);
                sys::ggml_prec_set_acc(r, sys::ggml_prec::GGML_PREC_F32);
                r
            };
            let lin = |x: T, w: [T; 2]| sys::ggml_add(ctx, mm(w[0], x), w[1]);
            // Patches in row order [e, pw * ph] -> each 2x2 square's four patches together, the
            // squares in row order (as the image words come out).
            let squares = |t: T, width: i64| {
                let t = sys::ggml_reshape_4d(ctx, t, width * 2, pw / 2, ph, 1);
                let t = sys::ggml_reshape_4d(ctx, t, width * 2, pw / 2, 2, ph / 2);
                let t = sys::ggml_permute(ctx, t, 0, 2, 1, 3);
                sys::ggml_cont_2d(ctx, t, width, np)
            };
            let raw = sys::ggml_new_tensor_4d(ctx, sys::ggml_type::GGML_TYPE_F32, w as i64, h as i64, 3, 1);
            sys::ggml_set_input(raw);
            let pos_ids = sys::ggml_new_tensor_1d(ctx, sys::ggml_type::GGML_TYPE_I32, 4 * np);
            sys::ggml_set_input(pos_ids);
            // A still picture is both frames of a two-frame patch: the two kernels' sum.
            let cols = sys::ggml_im2col(ctx, self.patch[0], raw, ps as i32, ps as i32, 0, 0, 1, 1, true, sys::ggml_type::GGML_TYPE_F32);
            let kw = (*self.patch[0]).ne[0] * (*self.patch[0]).ne[1] * (*self.patch[0]).ne[2];
            let cols = sys::ggml_reshape_2d(ctx, cols, kw, np);
            let mut x = sys::ggml_add(ctx, mm(sys::ggml_reshape_2d(ctx, self.patch[0], kw, e), cols), mm(sys::ggml_reshape_2d(ctx, self.patch1, kw, e), cols));
            x = squares(x, e);
            x = sys::ggml_add(ctx, x, self.patch[1]);
            // Learned positions for the model's square grid, stretched (bilinear, corners
            // aligned) to this picture's.
            let side = ((*self.pos).ne[1] as f64).sqrt() as i64;
            let pos = if (pw, ph) == (side, side) {
                self.pos
            } else {
                let t = sys::ggml_reshape_3d(ctx, self.pos, e, side, side);
                let t = sys::ggml_permute(ctx, t, 2, 0, 1, 3);
                let mode = sys::ggml_scale_mode_GGML_SCALE_MODE_BILINEAR | sys::ggml_scale_flag_GGML_SCALE_FLAG_ALIGN_CORNERS;
                let t = sys::ggml_interpolate(ctx, t, pw, ph, e, 1, mode);
                let t = sys::ggml_permute(ctx, t, 1, 2, 0, 3);
                sys::ggml_cont_2d(ctx, t, e, np)
            };
            x = sys::ggml_add(ctx, x, squares(pos, e));
            let scale = 1.0 / (dh as f32).sqrt();
            let sections = [(dh / 4) as i32; 4];
            let mut deep: Vec<T> = Vec::new();
            for b in &self.blocks {
                let hd = norm(x, b.ln1);
                let qkv = lin(hd, b.qkv.expect("Qwen3-VL blocks have qkv"));
                let part = |i: usize| sys::ggml_view_3d(ctx, qkv, dh, nh, np, dh as usize * 4, (*qkv).nb[1], i * e as usize * 4);
                // 2-D RoPE: the first half of each head's pairs turn with the patch's row, the
                // second half with its column.
                let rope = |t: T| sys::ggml_rope_multi(ctx, t, pos_ids, null_mut(), (dh / 2) as i32, sections.clone().as_mut_ptr(), sys::GGML_ROPE_TYPE_VISION as i32, 32768, 10000.0, 1.0, 0.0, 1.0, 32.0, 1.0);
                let (q, k, v) = (rope(part(0)), rope(part(1)), part(2));
                let q = sys::ggml_permute(ctx, q, 0, 2, 1, 3);
                let k = sys::ggml_cast(ctx, sys::ggml_permute(ctx, k, 0, 2, 1, 3), sys::ggml_type::GGML_TYPE_F16);
                let v = sys::ggml_cast(ctx, sys::ggml_permute(ctx, v, 0, 2, 1, 3), sys::ggml_type::GGML_TYPE_F16);
                let a = sys::ggml_flash_attn_ext(ctx, q, k, v, null_mut(), scale, 0.0, 0.0);
                sys::ggml_prec_set_acc(a, sys::ggml_prec::GGML_PREC_F32);
                let a = sys::ggml_reshape_2d(ctx, a, e, np);
                x = sys::ggml_add(ctx, x, lin(a, b.o));
                let hd = norm(x, b.ln2);
                x = sys::ggml_add(ctx, x, lin(sys::ggml_gelu(ctx, lin(hd, b.up)), b.down));
                if let Some([n, f1, f2]) = b.deepstack {
                    let f = norm(sys::ggml_reshape_2d(ctx, x, e * 4, np / 4), n);
                    deep.push(lin(sys::ggml_gelu_erf(ctx, lin(f, f1)), f2));
                }
            }
            let y = sys::ggml_reshape_2d(ctx, norm(x, self.post_ln), e * 4, np / 4);
            // The mergers' GELU is the exact one (Hugging Face's nn.GELU); the blocks' the tanh form.
            let mut out = lin(sys::ggml_gelu_erf(ctx, lin(y, self.merger[0])), self.merger[1]);
            for d in deep {
                out = sys::ggml_concat(ctx, out, d, 0);
            }
            sys::ggml_set_output(out);
            sys::ggml_build_forward_expand(gf, out);
            self.run(gf, out, &[(raw, px.as_ptr().cast(), px.len() * 4)], &[(pos_ids, Self::qwen_positions(pw, ph))], hp.row_width())
        }
    }

    /// Patch positions (row, column, row, column), in the order `squares` gives the patches.
    fn qwen_positions(pw: i64, ph: i64) -> Vec<i32> {
        let np = (pw * ph) as usize;
        let mut p = vec![0i32; 4 * np];
        let mut i = 0;
        for ty in 0..ph / 2 {
            for tx in 0..pw / 2 {
                for dy in 0..2 {
                    for dx in 0..2 {
                        let (y, x) = ((ty * 2 + dy) as i32, (tx * 2 + dx) as i32);
                        p[i] = y;
                        p[np + i] = x;
                        p[2 * np + i] = y;
                        p[3 * np + i] = x;
                        i += 1;
                    }
                }
            }
        }
        p
    }

    /// Check, allocate and compute a graph; set its inputs (f32 bytes, then i32 values); return
    /// `out` as rows of `width`.
    unsafe fn run(&mut self, gf: *mut sys::ggml_cgraph, out: T, f32_in: &[(T, *const std::ffi::c_void, usize)], i32_in: &[(T, Vec<i32>)], width: u32) -> Result<Vec<f32>> {
        for i in 0..sys::ggml_graph_n_nodes(gf) {
            let node = sys::ggml_graph_node(gf, i);
            if !sys::ggml_backend_supports_op(self.backend, node) {
                let device = crate::cstr(sys::ggml_backend_name(self.backend));
                return Err(Error::Unsupported { device, op: crate::cstr(sys::ggml_op_desc(node)) });
            }
        }
        // Pictures of different sizes make graphs of different shapes: plan each one afresh.
        if !sys::ggml_gallocr_reserve(self.galloc, gf) || !sys::ggml_gallocr_alloc_graph(self.galloc, gf) {
            return Err(Error::Ggml("cannot allocate the image encoder's graph".into()));
        }
        for (t, data, len) in f32_in {
            sys::ggml_backend_tensor_set(*t, *data, 0, *len);
        }
        for (t, v) in i32_in {
            sys::ggml_backend_tensor_set(*t, v.as_ptr().cast(), 0, v.len() * 4);
        }
        let st = sys::ggml_backend_graph_compute(self.backend, gf);
        if !matches!(st, sys::ggml_status::GGML_STATUS_SUCCESS) {
            return Err(Error::Ggml(format!("image encoder failed: {st:?}")));
        }
        if (*out).ne[0] != width as i64 {
            return Err(Error::Ggml(format!("image encoder gives rows of {}, expected {width}", (*out).ne[0])));
        }
        let mut v = vec![0f32; sys::ggml_nbytes(out) / 4];
        sys::ggml_backend_tensor_get(out, v.as_mut_ptr().cast(), 0, v.len() * 4);
        Ok(v)
    }

    fn encode_gemma4(&mut self, px: &[f32], w: u32, h: u32) -> Result<Vec<f32>> {
        let hp = self.hp.clone();
        let (ps, k) = (hp.patch_size as i64, hp.merge as i64);
        if w as i64 % (ps * k) != 0 || h as i64 % (ps * k) != 0 {
            return Err(Error::Ggml(format!("Gemma 4's encoder takes sides that are multiples of {} pixels", ps * k)));
        }
        let (e, nh) = (hp.n_embd as i64, hp.n_head as i64);
        let dh = e / nh;
        let (pw, ph) = (w as i64 / ps, h as i64 / ps);
        let np = pw * ph;
        let graph_size = 128 * hp.n_layer as usize + 128;
        unsafe {
            let ctx = sys::ggml_init(sys::ggml_init_params {
                mem_size: sys::ggml_tensor_overhead() * graph_size + sys::ggml_graph_overhead_custom(graph_size, false),
                mem_buffer: null_mut(),
                no_alloc: true,
            });
            struct Ctx(*mut sys::ggml_context);
            impl Drop for Ctx {
                fn drop(&mut self) {
                    unsafe { sys::ggml_free(self.0) }
                }
            }
            let _guard = Ctx(ctx);
            let gf = sys::ggml_new_graph_custom(ctx, graph_size, false);
            let rms = |x: T, w: T| sys::ggml_mul(ctx, sys::ggml_rms_norm(ctx, x, hp.eps), w);
            // Sums in f32 (see encode_gemma3).
            let mm = |w: T, x: T| {
                let r = sys::ggml_mul_mat(ctx, w, x);
                sys::ggml_prec_set_acc(r, sys::ggml_prec::GGML_PREC_F32);
                r
            };
            // A clamped linear layer (only where the file gives limits).
            let lin = |b: &G4Block, i: usize, x: T| {
                let [a, z, c, d] = b.clamp[i];
                let x = if a > f32::MIN || z < f32::MAX { sys::ggml_clamp(ctx, x, a, z) } else { x };
                let y = mm(b.lin[i], x);
                if c > f32::MIN || d < f32::MAX { sys::ggml_clamp(ctx, y, c, d) } else { y }
            };
            let raw = sys::ggml_new_tensor_4d(ctx, sys::ggml_type::GGML_TYPE_F32, w as i64, h as i64, 3, 1);
            sys::ggml_set_input(raw);
            let pos_x = sys::ggml_new_tensor_1d(ctx, sys::ggml_type::GGML_TYPE_I32, np);
            sys::ggml_set_input(pos_x);
            let pos_y = sys::ggml_new_tensor_1d(ctx, sys::ggml_type::GGML_TYPE_I32, np);
            sys::ggml_set_input(pos_y);
            // Pixels from 0..1 to -1..1, then the patches (no bias) and both position tables.
            let raw2 = sys::ggml_scale_bias(ctx, raw, 2.0, -1.0);
            let cols = sys::ggml_im2col(ctx, self.patch[0], raw2, ps as i32, ps as i32, 0, 0, 1, 1, true, sys::ggml_type::GGML_TYPE_F32);
            let kw = (*self.patch[0]).ne[0] * (*self.patch[0]).ne[1] * (*self.patch[0]).ne[2];
            let mut x = mm(sys::ggml_reshape_2d(ctx, self.patch[0], kw, e), sys::ggml_reshape_2d(ctx, cols, kw, np));
            x = sys::ggml_add(ctx, x, sys::ggml_get_rows(ctx, self.pos_xy[0], pos_x));
            x = sys::ggml_add(ctx, x, sys::ggml_get_rows(ctx, self.pos_xy[1], pos_y));
            // 2-D RoPE (base 100): the first half of each head turns with the column, the second
            // with the row, each half's pairs NEOX-style.
            let rope = |t: T| {
                let t = sys::ggml_rope_ext(ctx, t, pos_x, null_mut(), (dh / 2) as i32, sys::GGML_ROPE_TYPE_NEOX as i32, 0, 100.0, 1.0, 0.0, 1.0, 0.0, 0.0);
                let t = sys::ggml_rope_ext(ctx, t, pos_y, null_mut(), (dh / 2) as i32, sys::GGML_ROPE_TYPE_NEOX as i32, 0, 100.0, 1.0, 0.0, 1.0, 0.0, 0.0);
                sys::ggml_rope_set_offset(t, (dh / 2) as i32)
            };
            for b in &self.g4 {
                let hd = rms(x, b.ln1);
                let q = rope(rms(sys::ggml_reshape_3d(ctx, lin(b, 0, hd), dh, nh, np), b.q_norm));
                let kk = rope(rms(sys::ggml_reshape_3d(ctx, lin(b, 1, hd), dh, nh, np), b.k_norm));
                let v = sys::ggml_rms_norm(ctx, sys::ggml_reshape_3d(ctx, lin(b, 2, hd), dh, nh, np), hp.eps);
                let q = sys::ggml_permute(ctx, q, 0, 2, 1, 3);
                let kk = sys::ggml_cast(ctx, sys::ggml_permute(ctx, kk, 0, 2, 1, 3), sys::ggml_type::GGML_TYPE_F16);
                let v = sys::ggml_cast(ctx, sys::ggml_permute(ctx, v, 0, 2, 1, 3), sys::ggml_type::GGML_TYPE_F16);
                // q and k are normed: no 1/sqrt(head size).
                let a = sys::ggml_flash_attn_ext(ctx, q, kk, v, null_mut(), 1.0, 0.0, 0.0);
                sys::ggml_prec_set_acc(a, sys::ggml_prec::GGML_PREC_F32);
                let a = sys::ggml_reshape_2d(ctx, a, e, np);
                x = sys::ggml_add(ctx, x, rms(lin(b, 3, a), b.post_attn));
                let hd = rms(x, b.ln2);
                let f = lin(b, 6, sys::ggml_geglu_split(ctx, lin(b, 4, hd), lin(b, 5, hd)));
                x = sys::ggml_add(ctx, x, rms(f, b.post_ffn));
            }
            // Average k x k squares of patches: [e, np] -> [pw, ph, e] -> pool -> [e, n], then
            // scale by sqrt(width) (and standardize, when the file says how).
            let t = sys::ggml_cont(ctx, sys::ggml_transpose(ctx, x));
            let t = sys::ggml_reshape_4d(ctx, t, pw, ph, e, 1);
            let t = sys::ggml_pool_2d(ctx, t, sys::ggml_op_pool_GGML_OP_POOL_AVG, k as i32, k as i32, k as i32, k as i32, 0.0, 0.0);
            let n_out = (*t).ne[0] * (*t).ne[1];
            let mut y = sys::ggml_cont(ctx, sys::ggml_transpose(ctx, sys::ggml_reshape_2d(ctx, t, n_out, e)));
            y = sys::ggml_scale(ctx, y, (e as f32).sqrt());
            if let Some([sb, ss]) = self.std {
                y = sys::ggml_mul(ctx, sys::ggml_sub(ctx, y, sb), ss);
            }
            let out = mm(self.proj, sys::ggml_rms_norm(ctx, y, hp.eps));
            sys::ggml_set_output(out);
            sys::ggml_build_forward_expand(gf, out);
            let (xs, ys): (Vec<i32>, Vec<i32>) = (0..np).map(|i| ((i % pw) as i32, (i / pw) as i32)).unzip();
            self.run(gf, out, &[(raw, px.as_ptr().cast(), px.len() * 4)], &[(pos_x, xs), (pos_y, ys)], hp.row_width())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Gemma 4's picture sizes as Hugging Face's get_aspect_ratio_preserving_size gives them
    /// (patch 16, 3x3 pooling, 280 image words).
    #[test]
    fn gemma4_sizes_match_hugging_face() {
        let hp = VisionHparams { projector: Projector::Gemma4, image_size: 224, patch_size: 16, n_embd: 768, n_head: 12, n_layer: 16, eps: 1e-6, mean: [0.0; 3], std: [1.0; 3], out_dim: 1536, n_tokens: 0, merge: 3, deepstack: Vec::new(), max_words: GEMMA4_MAX_WORDS };
        let cases = [((1536, 1024), (960, 624)), ((1024, 1536), (624, 960)), ((4000, 3000), (912, 672)), ((40, 30), (912, 672)), ((2000, 10), (11328, 48)), ((10, 2000), (48, 11328)), ((896, 896), (768, 768))];
        for ((w, h), want) in cases {
            assert_eq!(hp.input_size(w, h), want, "{w} x {h}");
            let (nx, ny) = hp.grid(w, h);
            assert_eq!((nx, ny), (want.0 / 48, want.1 / 48));
            assert!(nx * ny <= GEMMA4_MAX_WORDS);
        }
    }
}
