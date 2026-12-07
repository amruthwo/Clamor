//! Image encoders ("mmproj" files): a picture in, rows the size of the language model's word
//! embeddings out (one row per image word), which the head puts in the prompt where the picture
//! is (`LlamaStage::set_pictures`).
//!
//! Gemma 3: a SigLIP vision transformer (896x896 pictures, 14x14 patches), its 64x64 patches
//! averaged 4x4 into 256 image words, RMS-normed and projected to the model's width.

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

    /// Resized to exactly `w` x `h` (bilinear, as the models' own processors).
    pub fn resized(&self, w: u32, h: u32) -> Rgb {
        if (w, h) == (self.width, self.height) {
            return self.clone();
        }
        let src = image::RgbImage::from_raw(self.width, self.height, self.data.clone()).expect("whole picture");
        let out = image::imageops::resize(&src, w, h, image::imageops::FilterType::Triangle);
        Rgb { width: w, height: h, data: out.into_raw() }
    }
}

/// Which encoder a file holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Projector {
    Gemma3,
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
    /// Image words per picture.
    pub n_tokens: u32,
}

impl VisionHparams {
    pub fn from_gguf(g: &GgufFile) -> Result<Self> {
        let arch = g.get_str("general.architecture").unwrap_or_default();
        if arch != "clip" {
            return Err(Error::Gguf(format!("not an image encoder (architecture {arch:?})")));
        }
        let proj = g.get_str("clip.projector_type").unwrap_or_default();
        let projector = match proj.as_str() {
            "gemma3" => Projector::Gemma3,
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
            n_tokens: match g.get_u32("clip.vision.projector.scale_factor") {
                Some(k) if k > 0 => (u("image_size")? / u("patch_size")? / k).pow(2),
                _ => 256,
            },
        })
    }

    /// Patches per side.
    fn side(&self) -> u32 {
        self.image_size / self.patch_size
    }
}

struct Block {
    ln1: [T; 2],
    ln2: [T; 2],
    q: [T; 2],
    k: [T; 2],
    v: [T; 2],
    o: [T; 2],
    up: [T; 2],
    down: [T; 2],
}

/// A loaded image encoder on one device.
pub struct VisionEncoder {
    pub hp: VisionHparams,
    backend: sys::ggml_backend_t,
    w_ctx: *mut sys::ggml_context,
    w_buf: sys::ggml_backend_buffer_t,
    galloc: sys::ggml_gallocr_t,
    patch: [T; 2],
    pos: T,
    post_ln: [T; 2],
    soft_norm: T,
    proj: T,
    blocks: Vec<Block>,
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
        let g = GgufFile::open_with_meta(path)?;
        let hp = VisionHparams::from_gguf(&g)?;
        let names: Vec<String> = g.tensors().into_iter().map(|t| t.name).filter(|n| n.starts_with("v.") || n.starts_with("mm.")).collect();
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
            let w_ctx = sys::ggml_init(sys::ggml_init_params { mem_size: sys::ggml_tensor_overhead() * (names.len() + 1), mem_buffer: null_mut(), no_alloc: true });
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
            let mut enc = VisionEncoder { hp: hp.clone(), backend, w_ctx, w_buf, galloc, patch: [null_mut(); 2], pos: null_mut(), post_ln: [null_mut(); 2], soft_norm: null_mut(), proj: null_mut(), blocks: Vec::new() };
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
            enc.patch = wb("v.patch_embd")?;
            enc.pos = get("v.position_embd.weight")?;
            enc.post_ln = wb("v.post_ln")?;
            enc.soft_norm = get("mm.soft_emb_norm.weight")?;
            enc.proj = get("mm.input_projection.weight")?;
            for l in 0..hp.n_layer {
                let p = |s: &str| format!("v.blk.{l}.{s}");
                let (mut up, mut down) = (wb(&p("ffn_up"))?, wb(&p("ffn_down"))?);
                // Some conversions swapped the names: "down" is the one that takes the width.
                if (*down[0]).ne[0] == hp.n_embd as i64 && (*up[0]).ne[0] != hp.n_embd as i64 {
                    std::mem::swap(&mut up, &mut down);
                }
                enc.blocks.push(Block { ln1: wb(&p("ln1"))?, ln2: wb(&p("ln2"))?, q: wb(&p("attn_q"))?, k: wb(&p("attn_k"))?, v: wb(&p("attn_v"))?, o: wb(&p("attn_out"))?, up, down });
            }
            Ok(enc)
        }
    }

    /// The picture as the encoder's input: resized to its size, scaled to 0..1, normalized per
    /// channel; channel-planar (`[3][h][w]`).
    pub fn pixels(&self, img: &Rgb) -> Vec<f32> {
        let s = self.hp.image_size;
        let r = img.resized(s, s);
        let n = (s * s) as usize;
        let mut out = vec![0f32; 3 * n];
        for (i, px) in r.data.chunks(3).enumerate() {
            for c in 0..3 {
                out[c * n + i] = (px[c] as f32 / 255.0 - self.hp.mean[c]) / self.hp.std[c];
            }
        }
        out
    }

    /// Encode a picture: `n_tokens * out_dim` f32, one row per image word.
    pub fn encode(&mut self, img: &Rgb) -> Result<Vec<f32>> {
        let px = self.pixels(img);
        self.encode_pixels(&px)
    }

    /// Encode pixels already prepared (`pixels`): for tests against a reference.
    /// Bytes of working memory its last picture took (0 before the first).
    pub fn working_bytes(&self) -> u64 {
        unsafe { sys::ggml_gallocr_get_buffer_size(self.galloc, 0) as u64 }
    }

    pub fn encode_pixels(&mut self, px: &[f32]) -> Result<Vec<f32>> {
        let hp = self.hp.clone();
        let s = hp.image_size as i64;
        if px.len() as i64 != 3 * s * s {
            return Err(Error::Ggml(format!("{} pixel values, expected 3 x {s} x {s}", px.len())));
        }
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
}
