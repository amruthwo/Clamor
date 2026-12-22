//! A Llama pipeline stage: layers `[a, b)` of a GGUF model on one ggml device.
//!
//! The stage that holds layer 0 is the head: it owns the token embedding and takes token ids.
//! The stage that holds the last layer is the tail: it owns the output norm and lm_head and
//! returns logits. Every other stage takes and returns hidden states `[n_tokens, n_embd]`.
//! A stage holding every layer is both.
//!
//! Only the weights for the stage's own layers are read from the file. Each request id gets
//! its own KV cache (allocated on first use, freed by `release`).
//!
//! Conventions are ggml's: weights are `[out, in]` row-major (ggml `ne = [in, out]`), and RoPE
//! rotates adjacent pairs (`GGML_ROPE_TYPE_NORMAL`). `tools/ref_forward.py` is the reference.
//!
//! Architectures: `llama` (Llama 1-3, SmolLM, ...) and `qwen2` (Qwen2/2.5), which adds q/k/v
//! biases and rotates the two halves of each head (NEOX RoPE). Llama 3's RoPE scaling comes as a
//! `rope_freqs.weight` tensor of per-frequency divisors, which ggml's rope takes directly.
//! `qwen3` adds per-head RMS norms on q and k.
//!
//! `qwen35` (Qwen3.5/3.8) is a hybrid: three of every four layers are gated delta nets, which keep
//! a fixed-size recurrent state per request (a short convolution's last inputs, and one
//! `[state x state]` matrix per value head) instead of a growing KV cache; every fourth layer is
//! attention whose output is gated by a sigmoid of a second q projection, with RoPE on part of
//! each head. The files append MTP (draft) blocks after the model's own, which are not run. A
//! recurrent state cannot be wound back, so these models refuse an earlier position (other than 0).
//!
//! `qwen3moe` (Qwen3-30B-A3B, Qwen3-Coder-30B-A3B) is Qwen3 with a mixture-of-experts feed-forward
//! block: a router scores every expert per token, the top few run (each a SwiGLU block of its own),
//! and their outputs are added up weighted by the router's (renormalized) probabilities. All of a
//! layer's experts live in its stage, so splitting by layers works as for dense models.
use crate::{gguf::GgufFile, sys, Error, Result};
use std::collections::HashMap;
use std::ffi::CString;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::ops::Range;
use std::ptr::null_mut;

type T = *mut sys::ggml_tensor;

#[derive(Debug, Clone, PartialEq)]
pub struct LlamaHparams {
    pub n_layer: u32,
    pub n_embd: u32,
    pub n_head: u32,
    pub n_head_kv: u32,
    pub n_ff: u32,
    pub n_vocab: u32,
    pub n_ctx_train: u32,
    pub n_rot: u32,
    pub rms_eps: f32,
    pub rope_freq_base: f32,
    /// `general.architecture`: "llama", "qwen2" or "qwen3".
    pub arch: String,
    /// Size of one attention head: stated by Qwen3 (`attention.key_length`), else n_embd / n_head.
    pub head_dim: u32,
    /// Rotate the two halves of each head (NEOX) rather than adjacent pairs.
    pub rope_neox: bool,
    /// Mixture of experts (None for dense feed-forward blocks).
    pub moe: Option<MoeHparams>,
    /// Granite's multipliers: attention's score scale (instead of 1/sqrt(head size)), the
    /// embedding's, each block's output before it is added back, and the logits' divisor.
    pub scales: Scales,
    /// Qwen3.5: the gated delta net layers' sizes (None for attention-only models).
    pub ssm: Option<SsmHparams>,
    /// Gemma 4: what differs from layer to layer (default: every layer alike).
    pub per_layer: PerLayer,
    /// Embedding models (the file states a pooling type): the tail returns one vector per text.
    pub embed: Option<EmbedHparams>,
}

/// How an embedding model turns a text into one vector.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmbedHparams {
    pub pooling: Pooling,
    /// Attention sees the whole text, both ways (EmbeddingGemma); its sliding windows reach
    /// half their width each side. Such a model only embeds: it cannot write.
    pub bidirectional: bool,
}

/// `pooling_type` as llama.cpp writes it: 1 mean of all tokens, 2 the first token, 3 the last.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pooling {
    Mean,
    First,
    Last,
}

/// Gemma 4's layers are not all alike: sliding-window layers have smaller heads (and rotate fewer
/// dimensions) than full-attention ones, head counts vary, the last layers keep no KV cache of
/// their own, and the small models (E2B, E4B) add a per-layer embedding to every layer.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PerLayer {
    /// KV heads of each layer (empty: `n_head_kv` for all).
    pub kv_heads: Vec<u32>,
    /// Which layers slide (empty: `Scales::swa_pattern` decides).
    pub sliding: Vec<bool>,
    /// Sliding layers' head size and rotated dimensions (0: the same as the others).
    pub head_dim_swa: u32,
    pub n_rot_swa: u32,
    /// Layers from this one on keep no cache: each reads the cache of the last earlier layer of
    /// its kind (sliding or full). 0: every layer keeps its own.
    pub kv_shared_from: u32,
    /// Width of each layer's per-layer embedding (0: none). The head computes them for every
    /// layer and they travel with the hidden state (see `LlamaHparams::hidden_width`).
    pub ple_dim: u32,
    /// LFM2: the short convolution's length (0: none). Layers without KV heads are short
    /// convolutions (gated by the input, over the last few tokens) instead of attention.
    pub short_conv: u32,
    /// LFM2 MoE: the first layers have a dense feed-forward block, the rest experts.
    pub dense_lead: u32,
    /// Qwen4: parallel residual streams ("hyper-connections"; 0: one ordinary stream), mixed
    /// before every block by learned gates of this rank, and the block's output added back to
    /// each with its own weight. They replace the layer norms.
    pub hc: u32,
    pub hc_rank: u32,
    /// Qwen4: an n-gram hash embedding added at one layer (None: none).
    pub ngram: Option<Ngram>,
}

/// Qwen4's n-gram embedding: for each word, the last `size` words (cut at end-of-text) are hashed
/// into rows of one huge table (`per_layer_token_embd`, 11-41 GB). Only `heads()` rows per word are
/// read, so the table stays on disk: the head reads them and they travel with the hidden state
/// to the stage of layer `layer`, which mixes them in with a dilated convolution.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Ngram {
    pub layer: u32,
    /// Words in the longest n-gram (2-grams up to this), and table rows per n-gram.
    pub size: u32,
    pub per_gram: u32,
    pub conv_kernel: u32,
    pub eos: u32,
    /// Values per table row.
    pub dim: u32,
    pub mults: Vec<u64>,
    pub offsets: Vec<u64>,
    pub vocabs: Vec<u64>,
}

impl Ngram {
    pub fn heads(&self) -> u32 {
        (self.size - 1) * self.per_gram
    }
    /// Values per word that travel to the n-gram layer.
    pub fn width(&self) -> u32 {
        self.heads() * self.dim
    }
    /// The convolution looks this many words back.
    pub fn history(&self) -> u32 {
        (self.conv_kernel - 1) * self.size
    }
    /// The table rows of word `tok`, whose earlier words are `prev` (newest first). An
    /// end-of-text word, or the start, cuts the context (as llama.cpp and the reference do).
    pub fn rows(&self, tok: u32, prev: &[u32]) -> Vec<u64> {
        let n = self.size as usize;
        let mut ctx = vec![tok as u64; n];
        let mut cut = false;
        for s in 1..n {
            let t = if cut { None } else { prev.get(s - 1).copied() };
            cut = cut || t.is_none() || t == Some(self.eos);
            ctx[s] = if cut { self.eos as u64 } else { t.unwrap() as u64 };
        }
        let mut rows = Vec::with_capacity(self.heads() as usize);
        for g in 2..=n {
            let mut mixed = ctx[0].wrapping_mul(self.mults[0]);
            for j in 1..g {
                mixed ^= ctx[j].wrapping_mul(self.mults[j]);
            }
            for k in 0..self.per_gram as usize {
                let h = (g - 2) * self.per_gram as usize + k;
                rows.push(mixed % self.vocabs[h] + self.offsets[h]);
            }
        }
        rows
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Scales {
    pub attention: Option<f32>,
    pub embedding: f32,
    pub residual: f32,
    pub logit: f32,
    /// LongRoPE (Phi-3/4-mini): RoPE's magnitude factor (`rope.scaling.attn_factor`), and the
    /// context the short frequency factors are for (longer contexts use the long ones).
    pub rope_attn: f32,
    pub rope_orig_ctx: u32,
    /// YaRN (gpt-oss): the context scaling factor over `rope_orig_ctx`; 0 for none.
    pub yarn_factor: f32,
    /// Sliding-window attention: layer `l` with `l % swa_pattern < swa_pattern - 1` sees only
    /// the last `swa_window` positions (gpt-oss: pattern 2, even layers; Gemma 3: pattern 6, five
    /// of six); 0 for none. Those layers use RoPE base `rope_base_swa` without scaling; the
    /// others the model's base, frequencies scaled by `rope_scale` (Gemma 3: linear 1/8).
    pub swa_window: u32,
    pub swa_pattern: u32,
    pub rope_base_swa: f32,
    pub rope_scale: f32,
    /// Gemma: final logits soft-capped as cap * tanh(logits / cap); 0 for none.
    pub final_softcap: f32,
    /// Qwen3-VL: interleaved multi-axis RoPE (time, height, width, extra), frequencies per axis
    /// (`rope.dimension_sections`); all zero for plain RoPE. Text has the same position on every
    /// axis (plain RoPE); a picture's words have their row and column.
    pub mrope: [i32; 4],
    /// Qwen3-VL: the image encoder's extra ("deepstack") rows a picture's words add to the
    /// output of the first `deepstack` layers.
    pub deepstack: u32,
}

impl Default for Scales {
    fn default() -> Self {
        Scales { attention: None, embedding: 1.0, residual: 1.0, logit: 1.0, rope_attn: 1.0, rope_orig_ctx: 0, yarn_factor: 0.0, swa_window: 0, swa_pattern: 2, rope_base_swa: 10000.0, rope_scale: 1.0, final_softcap: 0.0, mrope: [0; 4], deepstack: 0 }
    }
}

/// A mixture-of-experts feed-forward block's sizes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoeHparams {
    pub experts: u32,
    /// Experts each token runs.
    pub used: u32,
    /// Width of one expert's feed-forward block.
    pub ff: u32,
    /// Width of the shared expert every token runs as well (Qwen3.5 MoE), 0 for none.
    pub shared_ff: u32,
}

/// Sizes of Qwen3.5's gated delta net layers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SsmHparams {
    /// Tokens the convolution looks at (its state keeps one fewer).
    pub conv_kernel: u32,
    /// Size of each key and value head (the state is `state x state` per value head).
    pub state: u32,
    /// Key heads, and value heads (each key head serves value heads `j` with `j % key_heads`).
    pub key_heads: u32,
    pub value_heads: u32,
    /// Every `interval`-th layer (counting from 1) is attention; the others are delta nets.
    pub interval: u32,
}

impl SsmHparams {
    pub fn key_dim(&self) -> u32 {
        self.state * self.key_heads
    }
    pub fn value_dim(&self) -> u32 {
        self.state * self.value_heads
    }
    /// Channels of the convolution: q, k and v.
    pub fn conv_dim(&self) -> u32 {
        2 * self.key_dim() + self.value_dim()
    }
    /// Bytes of one request's state in one delta net layer (f32).
    pub fn state_bytes(&self) -> u64 {
        4 * ((self.conv_kernel - 1) as u64 * self.conv_dim() as u64 + (self.state * self.state * self.value_heads) as u64)
    }
}

impl LlamaHparams {
    pub fn from_gguf(g: &GgufFile) -> Result<Self> {
        let file_arch = g.get_str("general.architecture").unwrap_or_default();
        // EmbeddingGemma: Gemma 3's layers, attending both ways, for embeddings.
        let arch = if file_arch == "gemma-embedding" { "gemma3".to_string() } else { file_arch.clone() };
        // llama.cpp converts Llama's q/k weights to rotate adjacent pairs; Qwen2 keeps halves.
        let rope_neox = match arch.as_str() {
            // SmolLM3: Llama with no RoPE on every 4th layer.
            "llama" | "smollm3" | "granite" => false,
            // Qwen3-VL (text): Qwen3 (and Qwen3 MoE) layers; its multi-axis RoPE equals plain RoPE
            // when every axis carries the same text position.
            "qwen2" | "qwen3" | "qwen35" | "qwen3moe" | "qwen35moe" | "phi3" | "gpt-oss" | "gemma3" | "gemma4" | "qwen3vl" | "qwen3vlmoe" | "hunyuan-dense" | "lfm2" | "lfm2moe" | "qwen4exp" => true,
            _ => return Err(Error::Gguf(format!("unsupported architecture {arch:?} (supported: {})", crate::ARCHITECTURES.join(", ")))),
        };
        let key = |k: &str| format!("{file_arch}.{k}");
        let req = |k: &str| g.get_u32(&key(k)).ok_or_else(|| Error::Gguf(format!("missing {}", key(k))));
        let n_embd = req("embedding_length")?;
        let n_head = req("attention.head_count")?;
        // Not every converter writes vocab_size (Qwen2 GGUFs omit it), and a slice may hold
        // neither the embedding nor lm_head, so fall back through what is there.
        let n_vocab = g
            .get_u32(&key("vocab_size"))
            .or_else(|| g.tensor_ne("token_embd.weight").map(|ne| ne[1] as u32))
            .or_else(|| g.tensor_ne("output.weight").map(|ne| ne[1] as u32))
            .or_else(|| g.get_arr_str("tokenizer.ggml.tokens").map(|t| t.len() as u32))
            .ok_or_else(|| Error::Gguf("no vocab size".into()))?;
        let moe = match (g.get_u32(&key("expert_count")), g.get_u32(&key("expert_used_count"))) {
            (Some(experts), Some(used)) if experts > 0 => {
                if used == 0 || used > experts {
                    return Err(Error::Gguf(format!("{used} of {experts} experts per token?")));
                }
                Some(MoeHparams { experts, used, ff: g.get_u32(&key("expert_feed_forward_length")).unwrap_or(0), shared_ff: g.get_u32(&key("expert_shared_feed_forward_length")).unwrap_or(0) })
            }
            _ => None,
        };
        let ssm = if arch == "qwen35" || arch == "qwen35moe" || arch == "qwen4exp" {
            Some(SsmHparams {
                conv_kernel: req("ssm.conv_kernel")?,
                state: req("ssm.state_size")?,
                key_heads: req("ssm.group_count")?,
                value_heads: req("ssm.time_step_rank")?,
                interval: g.get_u32(&key("full_attention_interval")).unwrap_or(4).max(1),
            })
        } else {
            None
        };
        if let Some(s) = ssm {
            if s.conv_kernel < 2 || s.state == 0 || s.key_heads == 0 || s.value_heads % s.key_heads != 0 {
                return Err(Error::Gguf(format!("unusual delta net sizes {s:?}")));
            }
        }
        // Qwen3.5 files count their MTP (draft) blocks in block_count; they come last.
        let n_layer = req("block_count")?.saturating_sub(g.get_u32(&key("nextn_predict_layers")).unwrap_or(0));
        let scales = Scales {
            attention: g.get_f32(&key("attention.scale")).filter(|s| *s > 0.0),
            embedding: g.get_f32(&key("embedding_scale")).filter(|s| *s > 0.0).unwrap_or(1.0),
            residual: g.get_f32(&key("residual_scale")).filter(|s| *s > 0.0).unwrap_or(1.0),
            logit: g.get_f32(&key("logit_scale")).filter(|s| *s > 0.0).unwrap_or(1.0),
            rope_attn: g.get_f32(&key("rope.scaling.attn_factor")).filter(|s| *s > 0.0).unwrap_or(1.0),
            rope_orig_ctx: g.get_u32(&key("rope.scaling.original_context_length")).unwrap_or(0),
            yarn_factor: if g.get_str(&key("rope.scaling.type")).as_deref() == Some("yarn") { g.get_f32(&key("rope.scaling.factor")).unwrap_or(0.0) } else { 0.0 },
            // Phi-3 states a window it never reaches (262144); gpt-oss and Gemma 3 alternate.
            swa_window: if arch == "gpt-oss" || arch == "gemma3" || arch == "gemma4" { g.get_u32(&key("attention.sliding_window")).unwrap_or(0) } else { 0 },
            swa_pattern: if arch == "gemma3" { 6 } else { 2 },
            // gpt-oss: one base for all; Gemma 3: 10000 for sliding layers (llama.cpp's default).
            rope_base_swa: if arch == "gpt-oss" { g.get_f32(&key("rope.freq_base")).unwrap_or(10000.0) } else { g.get_f32(&key("rope.freq_base_swa")).unwrap_or(10000.0) },
            rope_scale: if g.get_str(&key("rope.scaling.type")).as_deref() == Some("linear") { 1.0 / g.get_f32(&key("rope.scaling.factor")).filter(|f| *f > 0.0).unwrap_or(1.0) } else { 1.0 },
            final_softcap: g.get_f32(&key("final_logit_softcapping")).unwrap_or(0.0),
            mrope: match g.get_arr_i32(&key("rope.dimension_sections")) {
                Some(v) if matches!(arch.as_str(), "qwen3vl" | "qwen3vlmoe" | "qwen35" | "qwen35moe") && v.len() == 4 && v.iter().any(|x| *x > 0) => [v[0], v[1], v[2], v[3]],
                _ => [0; 4],
            },
            deepstack: if arch == "qwen3vl" || arch == "qwen3vlmoe" { g.get_u32(&key("n_deepstack_layers")).unwrap_or(0) } else { 0 },
        };
        let mut scales = scales;
        if arch == "gemma4" {
            // Gemma 4: embeddings scaled by sqrt(width); no scaling of the attention scores
            // (q and k are RMS-normed per head instead).
            scales.embedding = (n_embd as f32).sqrt();
            scales.attention = Some(1.0);
        }
        // Gemma 4 states per-layer values as arrays: head counts, widths, which layers slide.
        let kv_arr = g.get_arr_u32(&key("attention.head_count_kv")).unwrap_or_default();
        let ff_arr = g.get_arr_u32(&key("feed_forward_length")).unwrap_or_default();
        let per_layer = PerLayer {
            kv_heads: kv_arr.clone(),
            sliding: g.get_arr_bool(&key("attention.sliding_window_pattern")).unwrap_or_default(),
            head_dim_swa: g.get_u32(&key("attention.key_length_swa")).unwrap_or(0),
            n_rot_swa: g.get_u32(&key("rope.dimension_count_swa")).unwrap_or(0),
            kv_shared_from: match g.get_u32(&key("attention.shared_kv_layers")).unwrap_or(0) {
                0 => 0,
                k => req("block_count")?.checked_sub(k).filter(|&f| f >= 2).ok_or_else(|| Error::Gguf(format!("{k} shared KV layers?")))?,
            },
            ple_dim: if arch == "gemma4" { g.get_u32(&key("embedding_length_per_layer_input")).unwrap_or(0) } else { 0 },
            short_conv: g.get_u32(&key("shortconv.l_cache")).unwrap_or(0),
            dense_lead: g.get_u32(&key("leading_dense_block_count")).unwrap_or(0),
            hc: g.get_u32(&key("hyper_connection.count")).unwrap_or(0),
            hc_rank: g.get_u32(&key("hyper_connection.low_rank")).unwrap_or(0),
            ngram: match g.get_arr_u32(&key("ple.layers")) {
                Some(ls) if !ls.is_empty() => {
                    if ls.len() != 1 {
                        return Err(Error::Gguf(format!("n-gram embeddings at {} layers (one is supported)", ls.len())));
                    }
                    let arr = |k: &str| g.get_arr_u64(&key(k)).ok_or_else(|| Error::Gguf(format!("missing {k}")));
                    let ng = Ngram {
                        layer: ls[0],
                        size: req("ple.ngram_size")?,
                        per_gram: req("ple.heads_per_ngram")?,
                        conv_kernel: req("ple.conv_kernel")?,
                        eos: req("ple.eos_token_id")?,
                        dim: req("embedding_length_per_layer_input")?,
                        mults: arr("ple.layer_multipliers")?,
                        offsets: arr("ple.head_offsets")?,
                        vocabs: arr("ple.head_vocab_sizes")?,
                    };
                    if ng.size < 2 || ng.per_gram == 0 || ng.conv_kernel == 0 || ng.dim == 0 || ng.mults.len() < ng.size as usize || ng.offsets.len() < ng.heads() as usize || ng.vocabs.len() < ng.heads() as usize || ng.vocabs.iter().take(ng.heads() as usize).any(|&v| v == 0) {
                        return Err(Error::Gguf("unusual n-gram embedding settings".into()));
                    }
                    Some(ng)
                }
                _ => None,
            },
        };
        if per_layer.hc == 1 || (per_layer.hc > 1 && per_layer.hc_rank == 0) {
            return Err(Error::Gguf(format!("{} parallel streams of rank {}?", per_layer.hc, per_layer.hc_rank)));
        }
        if per_layer.short_conv == 1 {
            return Err(Error::Gguf("a short convolution of length 1?".into()));
        }
        if arch == "gemma3" {
            // Gemma scales the embeddings by sqrt(width); its 27B (62 layers) scales queries by
            // 1/sqrt(width / heads) rather than 1/sqrt(head size).
            scales.embedding = (n_embd as f32).sqrt();
            if req("block_count")? == 62 {
                scales.attention = Some(1.0 / ((n_embd / n_head) as f32).sqrt());
            }
        }
        Ok(Self {
            n_layer,
            ssm,
            moe,
            scales,
            n_embd,
            n_head,
            n_head_kv: g.get_u32(&key("attention.head_count_kv")).or(kv_arr.iter().copied().max()).unwrap_or(n_head),
            // Models whose every layer is a mixture of experts (Qwen3.6) state only the experts'
            // width; Gemma 4 E2B/E4B one per layer (the widest counts).
            n_ff: match (g.get_u32(&key("feed_forward_length")).or(ff_arr.iter().copied().max()), moe) {
                (Some(ff), _) => ff,
                (None, Some(m)) => m.ff,
                (None, None) => return Err(Error::Gguf(format!("missing {}", key("feed_forward_length")))),
            },
            n_vocab,
            n_ctx_train: req("context_length")?,
            n_rot: g.get_u32(&key("rope.dimension_count")).unwrap_or(g.get_u32(&key("attention.key_length")).unwrap_or(n_embd / n_head)),
            head_dim: g.get_u32(&key("attention.key_length")).unwrap_or(n_embd / n_head),
            rms_eps: g.get_f32(&key("attention.layer_norm_rms_epsilon")).unwrap_or(1e-5),
            // Hunyuan's NTK-aware "alpha": the base grows by alpha^(d / (d - 2)).
            rope_freq_base: {
                let base = g.get_f32(&key("rope.freq_base")).unwrap_or(10000.0);
                let d = g.get_u32(&key("attention.key_length")).unwrap_or(n_embd / n_head) as f32;
                match g.get_f32(&key("rope.scaling.alpha")).filter(|a| *a > 0.0 && d > 2.0) {
                    Some(alpha) => base * alpha.powf(d / (d - 2.0)),
                    None => base,
                }
            },
            rope_neox,
            arch,
            per_layer,
            embed: match g.get_u32(&key("pooling_type")) {
                Some(p @ 1..=3) => Some(EmbedHparams {
                    pooling: [Pooling::Mean, Pooling::First, Pooling::Last][p as usize - 1],
                    bidirectional: file_arch == "gemma-embedding",
                }),
                _ => None,
            },
        })
    }
    /// How a picture's words attend to each other.
    pub fn picture_attention(&self) -> PictureAttention {
        match self.arch.as_str() {
            "gemma3" => PictureAttention::BothWays,
            // As llama.cpp: Gemma 4 E2B and E4B (widths 1536 and 2560) keep text's order; the
            // bigger ones ("use_bidirectional_attention": "vision") see both ways on their
            // sliding-window layers.
            "gemma4" if self.n_embd != 1536 && self.n_embd != 2560 => PictureAttention::BothWaysSliding,
            _ => PictureAttention::Causal,
        }
    }
    /// Width of a picture's rows from the image encoder: the word's embedding, then one more
    /// embedding per deepstack layer (Qwen3-VL).
    pub fn picture_row_width(&self) -> u32 {
        self.n_embd * (1 + self.scales.deepstack)
    }
    /// Layer `l`'s head size (Gemma 4: smaller on sliding layers).
    pub fn layer_head_dim(&self, l: u32) -> u32 {
        if self.per_layer.head_dim_swa > 0 && self.sliding(l) { self.per_layer.head_dim_swa } else { self.head_dim }
    }
    /// Dimensions of each head that layer `l` rotates.
    pub fn layer_n_rot(&self, l: u32) -> u32 {
        if self.per_layer.n_rot_swa > 0 && self.sliding(l) { self.per_layer.n_rot_swa } else { self.n_rot }
    }
    pub fn layer_kv_heads(&self, l: u32) -> u32 {
        self.per_layer.kv_heads.get(l as usize).copied().unwrap_or(self.n_head_kv)
    }
    /// Width of layer `l`'s K (or V) row.
    pub fn layer_kv_dim(&self, l: u32) -> u32 {
        self.layer_head_dim(l) * self.layer_kv_heads(l)
    }
    /// The layer whose KV cache layer `l` reads: itself, or (Gemma 4's last layers) the last
    /// layer of the same kind before `kv_shared_from`.
    pub fn kv_source(&self, l: u32) -> u32 {
        let from = self.per_layer.kv_shared_from;
        if from == 0 || l < from {
            return l;
        }
        (0..from).rev().find(|&s| self.sliding(s) == self.sliding(l)).unwrap_or(l)
    }
    /// Layer `l` keeps a KV cache of its own.
    pub fn has_own_kv(&self, l: u32) -> bool {
        !self.is_recurrent(l) && self.kv_source(l) == l
    }
    /// The first layer that must be on the same stage as the last one: layers that read another
    /// layer's cache need that layer with them (`n_layer` when any split works).
    pub fn tail_block_start(&self) -> u32 {
        (self.per_layer.kv_shared_from..self.n_layer).filter(|_| self.per_layer.kv_shared_from > 0).map(|l| self.kv_source(l)).min().unwrap_or(self.n_layer)
    }
    /// KV cache bytes per token position (K and V) for `layers`, at `elem` bytes per value.
    pub fn kv_bytes_per_pos(&self, layers: Range<u32>, elem: u64) -> u64 {
        layers.filter(|&l| self.has_own_kv(l)).map(|l| 2 * self.layer_kv_dim(l) as u64 * elem).sum()
    }
    /// Values per token passed between stages: the hidden state, then (Gemma 4 E2B/E4B) every
    /// layer's per-layer embedding.
    pub fn hidden_width(&self) -> u32 {
        self.stream_width() + self.per_layer.ple_dim * self.n_layer + self.per_layer.ngram.as_ref().map_or(0, |n| n.width())
    }
    /// The hidden state proper: `hc` streams of `n_embd` (Qwen4), or one.
    pub fn stream_width(&self) -> u32 {
        self.n_embd * self.per_layer.hc.max(1)
    }
    pub fn head_dim(&self) -> u32 {
        self.head_dim
    }
    /// Layer `l` is a gated delta net (Qwen3.5), not attention.
    pub fn is_recurrent(&self, l: u32) -> bool {
        self.ssm.is_some_and(|s| (l + 1) % s.interval != 0) || (self.per_layer.short_conv > 0 && self.layer_kv_heads(l) == 0)
    }
    /// Some layers keep a recurrent state (it holds every token so far: no going back).
    pub fn has_recurrent_state(&self) -> bool {
        (0..self.n_layer).any(|l| self.is_recurrent(l))
    }
    /// Layer `l` runs experts (not before LFM2 MoE's leading dense layers).
    pub fn layer_moe(&self, l: u32) -> Option<MoeHparams> {
        self.moe.filter(|_| l >= self.per_layer.dense_lead)
    }
    /// The final norm's tensor (LFM2 calls it token_embd_norm).
    pub fn output_norm_name(&self) -> &'static str {
        if self.per_layer.short_conv > 0 {
            "token_embd_norm.weight"
        } else if self.per_layer.hc > 0 {
            // Qwen4: the last stream mixer's norm (there is no separate output norm).
            "output_hc_norm.weight"
        } else {
            "output_norm.weight"
        }
    }
    /// SmolLM3 leaves out RoPE on every 4th layer (positions come from the other layers).
    pub fn skips_rope(&self, l: u32) -> bool {
        self.arch == "smollm3" && (l + 1) % 4 == 0
    }
    /// Layer `l` sees only the last `swa_window` positions (see `Scales::swa_pattern`).
    pub fn sliding(&self, l: u32) -> bool {
        if let Some(&s) = self.per_layer.sliding.get(l as usize) {
            return self.scales.swa_window > 0 && s;
        }
        let p = self.scales.swa_pattern.max(1);
        self.scales.swa_window > 0 && l % p < p - 1
    }
    /// How many of `layers` are attention layers (with a KV cache).
    pub fn attention_layers(&self, layers: Range<u32>) -> u32 {
        layers.filter(|&l| !self.is_recurrent(l)).count() as u32
    }
    /// Bytes of one request's recurrent state in `layers` (their delta net layers).
    pub fn recurrent_bytes(&self, layers: Range<u32>) -> u64 {
        let recurrent = layers.len() as u64 - self.attention_layers(layers.clone()) as u64;
        // Qwen4's n-gram convolution keeps its last inputs (every stream).
        let ngram = match &self.per_layer.ngram {
            Some(ng) if layers.contains(&ng.layer) => ng.history() as u64 * self.stream_width() as u64 * 4,
            _ => 0,
        };
        ngram + match self.ssm {
            Some(s) => recurrent * s.state_bytes(),
            // LFM2: the short convolution's last inputs, f32.
            None => recurrent * self.per_layer.short_conv.saturating_sub(1) as u64 * self.n_embd as u64 * 4,
        }
    }
    /// The per-head q/k norms come after RoPE, not before (Hunyuan).
    pub fn norms_after_rope(&self) -> bool {
        self.arch == "hunyuan-dense"
    }
    /// Attention's q projection also gives a sigmoid gate for its output (Qwen3.5).
    pub fn gated_attention(&self) -> bool {
        self.arch == "qwen35" || self.arch == "qwen35moe" || self.arch == "qwen4exp"
    }
    /// The norm before the feed-forward block: Qwen3.5 calls it post_attention_norm.
    fn ffn_norm_name(&self) -> &'static str {
        if self.arch == "qwen35" || self.arch == "qwen35moe" || self.arch == "gpt-oss" {
            "post_attention_norm"
        } else {
            "ffn_norm"
        }
    }
    /// Width of one layer's K (or V) row: all KV heads for one position (the widest layer's,
    /// when they differ).
    pub fn kv_dim(&self) -> u32 {
        (0..self.n_layer).map(|l| self.layer_kv_dim(l)).max().unwrap_or(self.head_dim() * self.n_head_kv)
    }
}

#[derive(Debug, Clone)]
pub struct StageOptions {
    /// ggml device index (see `list_devices`). Order depends on the compiled-in backends:
    /// GPUs come first, so index 0 is the CPU only in a CPU-only build.
    pub device: usize,
    /// KV cache length per request. 0 means the model's training context.
    pub n_ctx: u32,
    /// CPU threads (CPU device only). 0 means `default_threads()`: the performance cores.
    pub n_threads: usize,
    /// Whether this stage owns the token embedding and takes token ids. `None`: it does if it
    /// holds layer 0. Set `Some(false)` for a stage holding `0..k` behind an embedding-only head.
    pub embed: Option<bool>,
    /// Longest batch computed in one pass; longer prompts are fed in chunks of this size.
    /// Attention's scratch buffer grows with batch x context x heads, so this bounds memory.
    /// 0 means `DEFAULT_PREFILL_CHUNK`.
    pub prefill_chunk: u32,
    /// Run the CPU worker threads at low scheduling priority (Windows; on Linux and macOS the
    /// caller lowers its own thread and the workers inherit it).
    pub low_priority: bool,
    /// How the KV cache stores keys and values: F16 halves its memory (what Clamor runs with,
    /// so long contexts fit); F32 is exact (the reference tests).
    pub kv_type: KvType,
    /// On the CPU, keep quantized matmul weights in ggml's repacked layout where this CPU has
    /// kernels for it (about 2x faster prompt reading). Off: the plain layout (for comparisons;
    /// `CLAMOR_NO_REPACK=1` turns it off everywhere).
    pub repack: bool,
}

/// The KV cache's element type.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvType {
    #[default]
    F32,
    F16,
}

impl KvType {
    pub fn bytes(self) -> u64 {
        match self {
            KvType::F32 => 4,
            KvType::F16 => 2,
        }
    }
    fn ggml(self) -> sys::ggml_type {
        match self {
            KvType::F32 => sys::ggml_type::GGML_TYPE_F32,
            KvType::F16 => sys::ggml_type::GGML_TYPE_F16,
        }
    }
}

/// See `StageOptions::prefill_chunk`.
pub const DEFAULT_PREFILL_CHUNK: u32 = 512;
impl Default for StageOptions {
    fn default() -> Self {
        Self { device: 0, n_ctx: 0, n_threads: 0, embed: None, prefill_chunk: 0, low_priority: false, kv_type: KvType::F32, repack: true }
    }
}

/// A picture's place in a request: the image encoder's output rows (`n * n_embd` f32, one row per
/// image word) replace the token embeddings at positions `at..at + n` (head only).
#[derive(Debug, Clone)]
pub struct PictureRows {
    pub at: u32,
    pub rows: Vec<f32>,
}

/// What a stage knows about a request's prompt beyond its words: where pictures are (each one's
/// words attend to each other both ways), and on the head, the pictures' rows.
#[derive(Debug, Clone, Default)]
struct Layout {
    spans: Vec<Range<u32>>,
    pictures: Vec<PictureRows>,
    /// Qwen3-VL: each picture's first position and its grid of image words (columns, rows).
    grids: Vec<(u32, u32, u32)>,
}

/// How a picture's words attend to each other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PictureAttention {
    /// Only earlier words, as text (Qwen3-VL, Qwen3.5, Gemma 4 E2B/E4B).
    Causal,
    /// The whole picture, on every layer, also past a sliding window (Gemma 3).
    BothWays,
    /// The whole picture on sliding-window layers, within the window; full layers keep text's
    /// order (Gemma 4 12B and up).
    BothWaysSliding,
}

/// The RoPE positions (time, height, width, extra) of the word in cache cell `i`. Text
/// after a picture goes on from the picture's start plus its longer side (Qwen3-VL), not
/// plus its number of words; a picture's words share its start in time and add their row
/// and column. The extra axis takes the time position (as Hugging Face's interleaved
/// M-RoPE, which uses time for the frequencies ggml gives the extra axis).
fn rope_pos(grids: &[(u32, u32, u32)], i: u32) -> [i32; 4] {
    let mut shift = 0i64;
    for &(start, nx, ny) in grids {
        let len = nx * ny;
        if i >= start + len {
            shift += len as i64 - nx.max(ny) as i64;
        } else if i >= start {
            let k = i - start;
            let p0 = start as i64 - shift;
            return [p0, p0 + (k / nx) as i64, p0 + (k % nx) as i64, p0].map(|x| x as i32);
        }
    }
    [(i as i64 - shift) as i32; 4]
}

pub enum LlamaInput<'a> {
    /// Head only.
    Tokens(&'a [u32]),
    /// Non-head stages: `n_tokens * n_embd` f32, token-major.
    Hidden(&'a [f32]),
}

/// Which tokens the tail computes logits for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Logits {
    /// Every token in the batch: `n_tokens * n_vocab`.
    All,
    /// Only the batch's last token: `n_vocab`. All that sampling needs, and it skips the
    /// lm_head matmul for the rest of a prompt.
    Last,
    /// Embedding models: the text's vector (pooled, projected, length 1). The whole text must
    /// come in one call, from position 0.
    Embed,
}

#[derive(Debug, Clone)]
pub enum LlamaOutput {
    /// Non-tail stages: `n_tokens * n_embd` f32, token-major.
    Hidden(Vec<f32>),
    /// Tail only: `n_tokens * n_vocab` f32, token-major.
    Logits(Vec<f32>),
    /// Tail of an embedding model, `Logits::Embed`: the text's vector.
    Embedding(Vec<f32>),
}

/// An input projection stored fused (one matrix, outputs one after the other) or as two.
#[derive(Clone, Copy)]
enum Proj {
    Fused(T),
    Pair(T, T),
}

/// A gated delta net layer's weights (Qwen3.5).
struct DeltaW {
    /// q, k, v (the convolution's input), then the output gate z.
    qkvz: Proj,
    /// beta, then alpha (per value head).
    beta_alpha: Proj,
    conv: T,
    dt_bias: T,
    /// -exp(A_log), per value head.
    a: T,
    norm: T,
    out: T,
}

/// A mixture-of-experts block's weights: the router `[experts, n_embd]` and every expert's
/// matrices stacked (`[experts, out, in]`).
struct MoeW {
    router: T,
    gate: T,
    up: T,
    down: T,
    /// The shared expert: its gate `[n_embd]` (one value per token, through a sigmoid) and its
    /// SwiGLU matrices.
    shared: Option<[T; 4]>,
    /// gpt-oss: biases on the router and on each expert's matrices.
    router_b: Option<T>,
    gate_b: Option<T>,
    up_b: Option<T>,
    down_b: Option<T>,
    /// Gemma 4: gate and up stacked in one matrix per expert (gate first; gate/up are null), the
    /// router's input scale `[n_embd]`, each expert's output scale `[experts]`, and the norms
    /// before the experts and after the dense and expert blocks.
    gate_up: Option<T>,
    router_scale: Option<T>,
    expert_scale: Option<T>,
    norms: Option<[T; 3]>,
    /// LFM2 MoE: experts are chosen by sigmoid(logit) + this bias, weighted by the sigmoids.
    sel_bias: Option<T>,
}

struct LayerW {
    /// Some: a gated delta net layer, and the attention weights below are unused (null).
    delta: Option<DeltaW>,
    /// Some: the feed-forward block is a mixture of experts (w_gate, w_up, w_down are null).
    moe: Option<MoeW>,
    /// q, k and v in one matrix (Phi-3/4-mini); wq/wk/wv are null then.
    wqkv: Option<T>,
    /// gpt-oss: attention's output bias, and a learned "sink" logit per head (a share of
    /// attention that goes nowhere).
    bo: Option<T>,
    sinks: Option<T>,
    /// Gemma 3: norms on attention's output and on the feed-forward's output, before each is
    /// added back.
    post_attn_norm: Option<T>,
    post_ffw_norm: Option<T>,
    attn_norm: T,
    wq: T,
    wk: T,
    wv: T,
    wo: T,
    ffn_norm: T,
    w_gate: T,
    w_up: T,
    w_down: T,
    /// q/k/v biases (Qwen2).
    bq: Option<T>,
    bk: Option<T>,
    bv: Option<T>,
    /// Per-head RMS-norm weights on q and k, before RoPE (Qwen3).
    q_norm: Option<T>,
    k_norm: Option<T>,
    /// Gemma 4 E2B/E4B: the per-layer embedding's gate `[ple, n_embd]`, projection back
    /// `[n_embd, ple]` and norm; and the scale on the layer's whole output.
    ple: Option<[T; 3]>,
    out_scale: Option<T>,
    /// LFM2's short convolution: input projection (to b, c, x), kernel `[length, n_embd]`,
    /// output projection. The attention weights are null then.
    short: Option<[T; 3]>,
    /// Qwen4: the stream mixers before the token mixer and before the feed-forward block (each:
    /// norm `[n_embd * hc]`, down + inject `[hc_dim, rank + hc]`, up `[rank, hc_dim]`); attn_norm and
    /// ffn_norm are null then.
    hc: Option<[[T; 3]; 2]>,
    /// Qwen4's n-gram block: key, value, key norm, query norm, conv norm, conv kernel.
    ngram: Option<[T; 6]>,
}

/// Where Qwen4's n-gram table is in the model file: the head reads only the rows it needs.
struct NgramTable {
    file: std::fs::File,
    offset: u64,
    row_bytes: u64,
    rows: u64,
    ty: sys::ggml_type,
}

fn read_at(f: &std::fs::File, buf: &mut [u8], off: u64) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        std::os::unix::fs::FileExt::read_exact_at(f, buf, off)
    }
    #[cfg(windows)]
    {
        let mut done = 0;
        while done < buf.len() {
            let k = std::os::windows::fs::FileExt::seek_read(f, &mut buf[done..], off + done as u64)?;
            if k == 0 {
                return Err(std::io::ErrorKind::UnexpectedEof.into());
            }
            done += k;
        }
        Ok(())
    }
}

struct KvCache {
    ctx: *mut sys::ggml_context,
    buf: sys::ggml_backend_buffer_t,
    /// Per local layer: `[kv_dim, n_ctx]` (null for delta net layers).
    k: Vec<T>,
    v: Vec<T>,
    /// Per local delta net layer (null for attention layers): the convolution's last inputs
    /// `[conv_kernel - 1, conv_dim]`, and the recurrent state `[state, state, value_heads]`.
    conv: Vec<T>,
    ssm: Vec<T>,
    /// Qwen4: the n-gram convolution's last inputs `[history, hc_dim]` (null without that layer),
    /// and (head) the last words, for the next words' n-grams.
    ple_conv: T,
    recent: Vec<u32>,
    n_past: u32,
}
impl Drop for KvCache {
    fn drop(&mut self) {
        unsafe {
            sys::ggml_backend_buffer_free(self.buf);
            sys::ggml_free(self.ctx);
        }
    }
}

pub struct LlamaStage {
    hp: LlamaHparams,
    layers: Range<u32>,
    embed: bool,
    n_ctx: u32,
    kv_type: KvType,
    prefill_chunk: u32,
    backend: sys::ggml_backend_t,
    galloc: sys::ggml_gallocr_t,
    /// The allocator's plan was made for a traced graph. ggml reuses a plan while the node
    /// count matches, but a traced graph keeps every layer's output and orders its nodes
    /// differently: switching kinds needs a new plan (reusing it gave wrong values or a crash).
    /// The kind of graph the allocator was last reserved for: (traced, with picture rows).
    galloc_shape: (bool, bool),
    layouts: HashMap<u64, Layout>,
    /// CPU worker threads, created once with the stage (null for GPU backends).
    threadpool: *mut sys::ggml_threadpool,
    w_ctx: *mut sys::ggml_context,
    w_buf: sys::ggml_backend_buffer_t,
    /// On the CPU: the quantized matmul weights, kept in ggml's "repack" layout (see
    /// `repack_buft`); null when none are.
    rp_ctx: *mut sys::ggml_context,
    rp_buf: sys::ggml_backend_buffer_t,
    n_repacked: usize,
    tok_embd: Option<T>,
    blocks: Vec<LayerW>,
    out_norm: Option<T>,
    output: Option<T>,
    /// Embedding models: projections after pooling (EmbeddingGemma's dense_2, dense_3).
    dense: Vec<T>,
    /// Llama 3 RoPE frequency divisors, if the model has them.
    rope_freqs: Option<T>,
    /// Qwen4 tail: the last stream mixer's down and up matrices (its norm is `out_norm`).
    out_hc: Option<[T; 2]>,
    /// Qwen4 head: the n-gram table on disk.
    ngram: Option<NgramTable>,
    /// Gemma 4 E2B/E4B head: the per-layer embedding table `[ple * n_layer, n_vocab]`, the
    /// projection from the embedding `[ple * n_layer, n_embd]`, and its norm `[ple]`.
    ple: Option<[T; 3]>,
    caches: HashMap<u64, KvCache>,
}

// The raw pointers are owned by this struct and only touched through &mut self.
unsafe impl Send for LlamaStage {}

impl Drop for LlamaStage {
    fn drop(&mut self) {
        self.caches.clear();
        unsafe {
            sys::ggml_gallocr_free(self.galloc);
            sys::ggml_backend_buffer_free(self.w_buf);
            sys::ggml_free(self.w_ctx);
            if !self.rp_buf.is_null() {
                sys::ggml_backend_buffer_free(self.rp_buf);
            }
            if !self.rp_ctx.is_null() {
                sys::ggml_free(self.rp_ctx);
            }
            sys::ggml_backend_free(self.backend);
            if !self.threadpool.is_null() {
                sys::ggml_threadpool_free(self.threadpool);
            }
        }
    }
}

/// The CPU's "repack" buffer type, if this CPU has one: ggml stores quantized weights placed in it
/// interleaved for its fastest matrix kernels (several times faster prompt reading on ARM with
/// dot-product/int8 matmul instructions and on AVX2). Weights placed there can't be read back.
unsafe fn repack_buft(dev: sys::ggml_backend_dev_t) -> Option<sys::ggml_backend_buffer_type_t> {
    if std::env::var_os("CLAMOR_NO_REPACK").is_some() {
        return None;
    }
    let name = cname("ggml_backend_dev_get_extra_bufts");
    let f = sys::ggml_backend_reg_get_proc_address(sys::ggml_backend_dev_backend_reg(dev), name.as_ptr());
    if f.is_null() {
        return None;
    }
    let f: sys::ggml_backend_dev_get_extra_bufts_t = std::mem::transmute(f);
    let mut p = f?(dev);
    while !p.is_null() && !(*p).is_null() {
        if std::ffi::CStr::from_ptr(sys::ggml_backend_buft_name(*p)).to_bytes() == b"CPU_REPACK" {
            return Some(*p);
        }
        p = p.add(1);
    }
    None
}

/// Whether weight `w` goes in the repack buffer: a quantized matrix (2-D, or 3-D experts) used
/// only as a matmul's weights (not the word tables, which are looked up by row) whose type and
/// shape the repack kernels take on this CPU. Asked the way ggml decides: a matmul with `w` in a
/// (zero-size) repack buffer, offered to the device.
unsafe fn goes_in_repack(dev: sys::ggml_backend_dev_t, buft: sys::ggml_backend_buffer_type_t, name: &str, w: T) -> bool {
    if matches!(name, "token_embd.weight" | "per_layer_token_embd.weight") || !sys::ggml_is_quantized((*w).type_.clone()) {
        return false;
    }
    let dims = sys::ggml_n_dims(w);
    if dims != 2 && !(dims == 3 && name.contains("_exps.")) {
        return false;
    }
    let ctx = sys::ggml_init(sys::ggml_init_params { mem_size: sys::ggml_tensor_overhead() * 8, mem_buffer: null_mut(), no_alloc: true });
    let op = if dims == 2 {
        let x = sys::ggml_new_tensor_2d(ctx, sys::ggml_type::GGML_TYPE_F32, (*w).ne[0], 1);
        sys::ggml_mul_mat(ctx, w, x)
    } else {
        let x = sys::ggml_new_tensor_3d(ctx, sys::ggml_type::GGML_TYPE_F32, (*w).ne[0], 2, 1);
        let ids = sys::ggml_new_tensor_2d(ctx, sys::ggml_type::GGML_TYPE_I32, 2, 1);
        sys::ggml_mul_mat_id(ctx, w, x, ids)
    };
    let dummy = sys::ggml_backend_buft_alloc_buffer(buft, 0);
    let saved = (*w).buffer;
    (*w).buffer = dummy;
    let ok = !dummy.is_null() && sys::ggml_backend_dev_supports_op(dev, op);
    (*w).buffer = saved;
    if !dummy.is_null() {
        sys::ggml_backend_buffer_free(dummy);
    }
    sys::ggml_free(ctx);
    ok
}

fn cname(s: &str) -> CString {
    CString::new(s).expect("tensor names have no NUL")
}

/// Write the GGUF slice a stage needs: all of `src`'s metadata, but only the tensors for layers
/// `layers` (see [`stage_tensors`]). A stage loads it exactly like the full file. With
/// `layers = 0..0, embed = false` it is metadata only: hyperparameters, tokenizer, chat template.
pub fn plan_stage_slice(src: &GgufFile, layers: Range<u32>, embed: bool) -> Result<crate::gguf::SlicePlan> {
    let hp = LlamaHparams::from_gguf(src)?;
    let names = if layers == (0..0) && !embed { Vec::new() } else { stage_tensors(src, &hp, layers, embed)? };
    // Record the vocabulary size explicitly: a middle slice has neither embedding nor lm_head.
    let key = format!("{}.vocab_size", hp.arch);
    src.plan_slice(&names, &[(key.as_str(), hp.n_vocab)])
}

/// A layer's feed-forward tensors: dense, or a mixture of experts (plus its shared expert).
fn ffn_names(hp: &LlamaHparams) -> &'static [&'static str] {
    match hp.moe {
        Some(m) if m.shared_ff > 0 => &["ffn_gate_inp", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_inp_shexp", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"],
        Some(_) => &["ffn_gate_inp", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"],
        None => &["ffn_gate", "ffn_up", "ffn_down"],
    }
}

/// The tensors a stage needs: layers `layers`, plus the embedding if it embeds, the output norm
/// and lm_head if it holds the last layer, and RoPE frequency factors if it holds any layer.
/// Shared by the loader and by slice building (`write_stage_slice`), so they always agree.
pub fn stage_tensors(g: &GgufFile, hp: &LlamaHparams, layers: Range<u32>, embed: bool) -> Result<Vec<String>> {
    stage_tensors_with(|n| g.tensor_ne(n).is_some(), hp, layers, embed)
}

/// `stage_tensors` against any tensor list (`has` says whether a tensor exists), e.g. a size
/// table fetched from another node, so memory estimates use exactly the loader's selection.
pub fn stage_tensors_with(has: impl Fn(&str) -> bool, hp: &LlamaHparams, layers: Range<u32>, embed: bool) -> Result<Vec<String>> {
    // An empty range is allowed only at the start: an embedding-only head (0..0), so the
    // coordinator can own the request table without holding any layers.
    let embed_only = layers == (0..0) && embed;
    if (layers.start >= layers.end && !embed_only) || layers.end > hp.n_layer {
        return Err(Error::Ggml(format!("bad layer range {layers:?} for a {}-layer model", hp.n_layer)));
    }
    if embed && layers.start != 0 {
        return Err(Error::Ggml(format!("a stage starting at layer {} cannot embed tokens", layers.start)));
    }
    // Heads share the KV heads evenly. (The width need not divide by the head count: Qwen3 and
    // Qwen3.8 state their head size, 24 heads of 256 in a 5120-wide model.)
    if hp.n_head == 0 || hp.n_head_kv == 0 || hp.head_dim == 0 || (0..hp.n_layer).any(|l| !hp.is_recurrent(l) && (hp.layer_kv_heads(l) == 0 || hp.n_head % hp.layer_kv_heads(l) != 0)) {
        return Err(Error::Gguf("head counts do not divide evenly".into()));
    }
    // Gemma 4: a layer that reads another layer's KV cache needs that layer on its stage.
    if let Some(l) = layers.clone().find(|&l| !layers.contains(&hp.kv_source(l))) {
        return Err(Error::Ggml(format!("layer {l} reads layer {}'s cache: layers {}..{} must stay on one device", hp.kv_source(l), hp.tail_block_start(), hp.n_layer)));
    }
    let is_tail = layers.end == hp.n_layer && !embed_only;
    let mut names: Vec<String> = Vec::new();
    if embed {
        names.push("token_embd.weight".into());
        // Gemma 4 E2B/E4B: the head computes every layer's per-layer embedding.
        if hp.per_layer.ple_dim > 0 {
            for n in ["per_layer_token_embd.weight", "per_layer_model_proj.weight", "per_layer_proj_norm.weight"] {
                names.push(n.into());
            }
        }
    }
    for l in layers.clone() {
        if hp.arch == "gemma4" {
            let mut opt = |s: &str| {
                let n = format!("blk.{l}.{s}");
                if has(&n) {
                    names.push(n);
                }
            };
            // Layers reading another's cache have no k (or v); full layers of the 26B and 31B
            // have no v (v is k's projection).
            for s in ["attn_k.weight", "attn_v.weight", "attn_k_norm.weight", "layer_output_scale.weight", "inp_gate.weight", "proj.weight", "post_norm.weight"] {
                opt(s);
            }
            if hp.moe.is_some() {
                let fused = has(&format!("blk.{l}.ffn_gate_up_exps.weight"));
                for s in ["ffn_gate_inp.weight", "ffn_gate_inp.scale", "ffn_down_exps.weight", "ffn_down_exps.scale", "pre_ffw_norm_2.weight", "post_ffw_norm_1.weight", "post_ffw_norm_2.weight"] {
                    names.push(format!("blk.{l}.{s}"));
                }
                for s in if fused { &["ffn_gate_up_exps"][..] } else { &["ffn_gate_exps", "ffn_up_exps"][..] } {
                    names.push(format!("blk.{l}.{s}.weight"));
                }
            }
            for s in ["attn_norm", "attn_q", "attn_q_norm", "attn_output", "post_attention_norm", "ffn_norm", "ffn_gate", "ffn_up", "ffn_down", "post_ffw_norm"] {
                names.push(format!("blk.{l}.{s}.weight"));
            }
            continue;
        }
        if hp.per_layer.hc > 0 {
            // Qwen4: stream mixers before the token mixer and the experts (no norms), a gated
            // delta net or gated attention, the n-gram block at its layer, experts + shared expert.
            let mut s: Vec<&str> = vec!["hc_attn_norm.weight", "hc_attn_down_inject.weight", "hc_attn_up.weight", "hc_ffn_norm.weight", "hc_ffn_down_inject.weight", "hc_ffn_up.weight"];
            if hp.is_recurrent(l) {
                s.extend(["attn_qkv_gate.weight", "ssm_beta_alpha.weight", "ssm_conv1d.weight", "ssm_dt.bias", "ssm_a", "ssm_norm.weight", "ssm_out.weight"]);
            } else {
                s.extend(["attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_q_norm.weight", "attn_k_norm.weight"]);
            }
            if hp.per_layer.ngram.as_ref().is_some_and(|n| n.layer == l) {
                s.extend(["ple_key.weight", "ple_value.weight", "ple_norm_key.weight", "ple_norm_query.weight", "ple_norm_conv.weight", "ple_conv1d.weight"]);
            }
            if hp.layer_moe(l).is_some_and(|m| m.shared_ff > 0) {
                s.extend(["ffn_gate_inp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight", "ffn_gate_inp_shexp.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"]);
            } else if hp.layer_moe(l).is_some() {
                s.extend(["ffn_gate_inp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"]);
            } else {
                s.extend(["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"]);
            }
            names.extend(s.iter().map(|s| format!("blk.{l}.{s}")));
            continue;
        }
        if hp.per_layer.short_conv > 0 {
            // LFM2: a short convolution or attention, then a dense block or experts.
            let mix: &[&str] = if hp.is_recurrent(l) { &["shortconv.conv", "shortconv.in_proj", "shortconv.out_proj"] } else { &["attn_q", "attn_k", "attn_v", "attn_output", "attn_q_norm", "attn_k_norm"] };
            let ffn: &[&str] = if hp.layer_moe(l).is_some() { &["ffn_gate_inp", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"] } else { &["ffn_gate", "ffn_up", "ffn_down"] };
            for s in ["attn_norm", "ffn_norm"].iter().chain(mix).chain(ffn) {
                names.push(format!("blk.{l}.{s}.weight"));
            }
            if hp.layer_moe(l).is_some() {
                names.push(format!("blk.{l}.exp_probs_b.bias"));
            }
            continue;
        }
        if hp.is_recurrent(l) {
            // Converters write the input projections fused or separate (larger files: separate).
            let qkv: &[&str] = if has(&format!("blk.{l}.attn_qkv_gate.weight")) { &["attn_qkv_gate"] } else { &["attn_qkv", "attn_gate"] };
            let ba: &[&str] = if has(&format!("blk.{l}.ssm_beta_alpha.weight")) { &["ssm_beta_alpha"] } else { &["ssm_beta", "ssm_alpha"] };
            for s in ["attn_norm"].iter().chain(qkv).chain(ba).chain(&["ssm_conv1d", "ssm_norm", "ssm_out", "post_attention_norm"]).chain(ffn_names(hp)) {
                names.push(format!("blk.{l}.{s}.weight"));
            }
            names.push(format!("blk.{l}.ssm_dt.bias"));
            names.push(format!("blk.{l}.ssm_a"));
            continue;
        }
        // Phi-3/4-mini store q, k, v as one matrix, and the feed-forward's gate and up as one
        // (ffn_up holds both, gate first).
        let attn: &[&str] = if has(&format!("blk.{l}.attn_qkv.weight")) { &["attn_qkv"] } else { &["attn_q", "attn_k", "attn_v"] };
        let ffn = if hp.moe.is_none() && !has(&format!("blk.{l}.ffn_gate.weight")) && has(&format!("blk.{l}.ffn_up.weight")) { &["ffn_up", "ffn_down"][..] } else { ffn_names(hp) };
        for s in ["attn_norm"].iter().chain(attn).chain(&["attn_output", hp.ffn_norm_name()]).chain(ffn) {
            names.push(format!("blk.{l}.{s}.weight"));
        }
        if hp.arch == "gemma3" {
            for s in ["post_attention_norm", "post_ffw_norm"] {
                names.push(format!("blk.{l}.{s}.weight"));
            }
        }
        for s in ["attn_sinks.weight", "attn_output.bias", "ffn_gate_inp.bias", "ffn_gate_exps.bias", "ffn_up_exps.bias", "ffn_down_exps.bias"] {
            let n = format!("blk.{l}.{s}");
            if has(&n) {
                names.push(n);
            }
        }
        for s in ["attn_q", "attn_k", "attn_v"] {
            let b = format!("blk.{l}.{s}.bias");
            if has(&b) {
                names.push(b);
            }
        }
        for s in ["attn_q_norm", "attn_k_norm"] {
            let n = format!("blk.{l}.{s}.weight");
            if has(&n) {
                names.push(n);
            }
        }
    }
    // Every stage with layers applies RoPE, so each needs the (global) frequency divisors.
    for f in ["rope_factors_short.weight", "rope_factors_long.weight"] {
        if !layers.is_empty() && has(f) {
            names.push(f.into());
        }
    }
    if !layers.is_empty() && has("rope_freqs.weight") {
        names.push("rope_freqs.weight".into());
    }
    if is_tail {
        names.push(hp.output_norm_name().into());
        if hp.per_layer.hc > 0 {
            names.push("output_hc_down.weight".into());
            names.push("output_hc_up.weight".into());
        }
        if hp.embed.is_some() {
            // Embedding models: no lm_head; EmbeddingGemma's two projections after pooling.
            for d in ["dense_2.weight", "dense_3.weight"] {
                if has(d) {
                    names.push(d.into());
                }
            }
            return Ok(names);
        }
        // Some models tie lm_head to the embedding and omit output.weight.
        let lm_head = if has("output.weight") { "output.weight" } else { "token_embd.weight" };
        if !names.iter().any(|n| n == lm_head) {
            names.push(lm_head.into());
        }
    }
    Ok(names)
}

impl LlamaStage {
    /// Load layers `layers` of the GGUF model at `path` onto `opts.device`.
    pub fn load(path: &str, layers: Range<u32>, opts: StageOptions) -> Result<Self> {
        let g = GgufFile::open_with_meta(path)?;
        let hp = LlamaHparams::from_gguf(&g)?;
        let is_head = opts.embed.unwrap_or(layers.start == 0);
        let names = stage_tensors(&g, &hp, layers.clone(), is_head)?;
        let n_ctx = if opts.n_ctx == 0 { hp.n_ctx_train } else { opts.n_ctx };
        let is_tail = layers.end == hp.n_layer && !(layers == (0..0) && is_head);

        unsafe {
            crate::quiet_logs();
            // CPU_DEVICE reaches the CPU directly: listing devices starts every compiled-in GPU
            // backend, and Metal's start on a hosted Mac's virtual GPU sometimes hangs.
            let dev = if opts.device == crate::CPU_DEVICE { sys::ggml_backend_reg_dev_get(sys::ggml_backend_cpu_reg(), 0) } else { sys::ggml_backend_dev_get(opts.device) };
            if dev.is_null() {
                return Err(Error::NoDevice(opts.device.to_string()));
            }
            let backend = sys::ggml_backend_dev_init(dev, std::ptr::null());
            if backend.is_null() {
                return Err(Error::Ggml("backend init failed".into()));
            }
            let mut threadpool = null_mut();
            if sys::ggml_backend_is_cpu(backend) {
                let n = if opts.n_threads == 0 { crate::cpu::default_threads() } else { opts.n_threads };
                sys::ggml_backend_cpu_set_n_threads(backend, n as i32);
                // A persistent pool: created here, by the loading thread, so on Linux and macOS
                // the workers inherit its priority; `prio` covers Windows, where they do not.
                let mut params = sys::ggml_threadpool_params_default(n as i32);
                if opts.low_priority {
                    params.prio = sys::ggml_sched_priority_GGML_SCHED_PRIO_LOW;
                }
                threadpool = sys::ggml_threadpool_new(&mut params);
                if !threadpool.is_null() {
                    sys::ggml_backend_cpu_set_threadpool(backend, threadpool);
                }
            }
            // From here on, `stage` owns everything, so an early return frees it.
            let mut stage = LlamaStage {
                hp: hp.clone(),
                layers: layers.clone(),
                embed: is_head,
                n_ctx,
                kv_type: opts.kv_type,
                prefill_chunk: if opts.prefill_chunk == 0 { DEFAULT_PREFILL_CHUNK } else { opts.prefill_chunk },
                backend,
                galloc: sys::ggml_gallocr_new(sys::ggml_backend_get_default_buffer_type(backend)),
                galloc_shape: (false, false),
                layouts: HashMap::new(),
                threadpool,
                w_ctx: sys::ggml_init(sys::ggml_init_params {
                    mem_size: sys::ggml_tensor_overhead() * (names.len() + 1),
                    mem_buffer: null_mut(),
                    no_alloc: true,
                }),
                w_buf: null_mut(),
                rp_ctx: null_mut(),
                rp_buf: null_mut(),
                n_repacked: 0,
                tok_embd: None,
                blocks: Vec::new(),
                out_norm: None,
                output: None,
                dense: Vec::new(),
                rope_freqs: None,
                out_hc: None,
                ngram: None,
                ple: None,
                caches: HashMap::new(),
            };

            let mut sources: Vec<(T, u64)> = Vec::new();
            let mut by_name: HashMap<String, T> = HashMap::new();
            let repack = if opts.repack && sys::ggml_backend_is_cpu(backend) { repack_buft(dev) } else { None };
            if repack.is_some() {
                stage.rp_ctx = sys::ggml_init(sys::ggml_init_params { mem_size: sys::ggml_tensor_overhead() * (names.len() + 1), mem_buffer: null_mut(), no_alloc: true });
            }
            let mut n_repacked = 0;
            for n in &names {
                let meta = g.meta_tensor(n).ok_or_else(|| Error::Gguf(format!("missing tensor {n}")))?;
                let rp = repack.is_some_and(|b| goes_in_repack(dev, b, n, meta));
                n_repacked += rp as usize;
                let t = sys::ggml_dup_tensor(if rp { stage.rp_ctx } else { stage.w_ctx }, meta);
                let c = cname(n);
                sys::ggml_set_name(t, c.as_ptr());
                sources.push((t, g.tensor_file_offset(n).unwrap()));
                by_name.insert(n.clone(), t);
            }
            stage.w_buf = sys::ggml_backend_alloc_ctx_tensors(stage.w_ctx, backend);
            if stage.w_buf.is_null() {
                return Err(Error::Ggml("cannot allocate weights on device".into()));
            }
            stage.n_repacked = n_repacked;
            if let (Some(b), true) = (repack, n_repacked > 0) {
                stage.rp_buf = sys::ggml_backend_alloc_ctx_tensors_from_buft(stage.rp_ctx, b);
                if stage.rp_buf.is_null() {
                    return Err(Error::Ggml("cannot allocate weights on device".into()));
                }
            }

            let mut f = File::open(path).map_err(|e| Error::Gguf(format!("{path}: {e}")))?;
            let mut scratch = Vec::new();
            for (t, off) in sources {
                let nbytes = sys::ggml_nbytes(t);
                scratch.resize(nbytes, 0u8);
                f.seek(SeekFrom::Start(off)).and_then(|_| f.read_exact(&mut scratch)).map_err(|e| Error::Gguf(format!("reading weights: {e}")))?;
                sys::ggml_backend_tensor_set(t, scratch.as_ptr().cast(), 0, nbytes);
            }

            let get = |n: String| by_name[&n];
            if is_head {
                stage.tok_embd = Some(get("token_embd.weight".into()));
                if hp.per_layer.ple_dim > 0 {
                    stage.ple = Some([get("per_layer_token_embd.weight".into()), get("per_layer_model_proj.weight".into()), get("per_layer_proj_norm.weight".into())]);
                }
                if let Some(ng) = &hp.per_layer.ngram {
                    // Not loaded: read row by row from the file as words arrive.
                    let name = "per_layer_token_embd.weight";
                    let missing = || Error::Gguf("this file has no n-gram table (per_layer_token_embd): the first device needs the whole model file".into());
                    let (offset, ty, ne) = (g.tensor_file_offset(name).ok_or_else(missing)?, g.tensor_type(name).ok_or_else(missing)?, g.tensor_ne(name).ok_or_else(missing)?);
                    if ne[0] != ng.dim as i64 {
                        return Err(Error::Gguf(format!("n-gram table rows of {} values, expected {}", ne[0], ng.dim)));
                    }
                    let file = std::fs::File::open(path).map_err(|e| Error::Gguf(format!("{path}: {e}")))?;
                    stage.ngram = Some(NgramTable { file, offset, row_bytes: sys::ggml_row_size(ty.clone(), ng.dim as i64) as u64, rows: ne[1] as u64, ty });
                }
            }
            for l in layers.clone() {
                let w = |s: &str| get(format!("blk.{l}.{s}.weight"));
                let b = |s: &str| by_name.get(&format!("blk.{l}.{s}.bias")).copied();
                let opt = |n: String| by_name.get(&n).copied();
                let gate_up = opt(format!("blk.{l}.ffn_gate_up_exps.weight"));
                let gemma4 = hp.arch == "gemma4";
                let moe = hp.layer_moe(l).map(|m| MoeW {
                    router: w("ffn_gate_inp"),
                    gate: if gate_up.is_some() { null_mut() } else { w("ffn_gate_exps") },
                    up: if gate_up.is_some() { null_mut() } else { w("ffn_up_exps") },
                    down: w("ffn_down_exps"),
                    gate_up,
                    router_scale: opt(format!("blk.{l}.ffn_gate_inp.scale")),
                    expert_scale: opt(format!("blk.{l}.ffn_down_exps.scale")),
                    norms: gemma4.then(|| [w("pre_ffw_norm_2"), w("post_ffw_norm_1"), w("post_ffw_norm_2")]),
                    shared: (m.shared_ff > 0).then(|| [w("ffn_gate_inp_shexp"), w("ffn_gate_shexp"), w("ffn_up_shexp"), w("ffn_down_shexp")]),
                    router_b: b("ffn_gate_inp"),
                    gate_b: b("ffn_gate_exps"),
                    up_b: b("ffn_up_exps"),
                    down_b: b("ffn_down_exps"),
                    sel_bias: b("exp_probs_b"),
                });
                // Gemma 4's expert layers also run a dense block.
                let dense = |s: &str| if moe.is_some() && !gemma4 { null_mut() } else { by_name.get(&format!("blk.{l}.{s}.weight")).copied().unwrap_or(null_mut()) };
                if hp.per_layer.hc > 0 {
                    let opt_w = |s: &str| opt(format!("blk.{l}.{s}.weight")).unwrap_or(null_mut());
                    stage.blocks.push(LayerW {
                        delta: hp.is_recurrent(l).then(|| DeltaW {
                            qkvz: Proj::Fused(w("attn_qkv_gate")),
                            beta_alpha: Proj::Fused(w("ssm_beta_alpha")),
                            conv: w("ssm_conv1d"),
                            dt_bias: get(format!("blk.{l}.ssm_dt.bias")),
                            a: get(format!("blk.{l}.ssm_a")),
                            norm: w("ssm_norm"),
                            out: w("ssm_out"),
                        }),
                        attn_norm: null_mut(),
                        wqkv: None,
                        bo: None,
                        sinks: None,
                        post_attn_norm: None,
                        post_ffw_norm: None,
                        wq: opt_w("attn_q"),
                        wk: opt_w("attn_k"),
                        wv: opt_w("attn_v"),
                        wo: opt_w("attn_output"),
                        ffn_norm: null_mut(),
                        w_gate: dense("ffn_gate"),
                        w_up: dense("ffn_up"),
                        w_down: dense("ffn_down"),
                        bq: None,
                        bk: None,
                        bv: None,
                        q_norm: opt(format!("blk.{l}.attn_q_norm.weight")),
                        k_norm: opt(format!("blk.{l}.attn_k_norm.weight")),
                        ple: None,
                        out_scale: None,
                        short: None,
                        hc: Some([[w("hc_attn_norm"), w("hc_attn_down_inject"), w("hc_attn_up")], [w("hc_ffn_norm"), w("hc_ffn_down_inject"), w("hc_ffn_up")]]),
                        ngram: hp.per_layer.ngram.as_ref().filter(|n| n.layer == l).map(|_| [w("ple_key"), w("ple_value"), w("ple_norm_key"), w("ple_norm_query"), w("ple_norm_conv"), w("ple_conv1d")]),
                        moe,
                    });
                    continue;
                }
                if hp.is_recurrent(l) && hp.ssm.is_some() {
                    stage.blocks.push(LayerW {
                        delta: Some(DeltaW {
                            qkvz: match by_name.get(&format!("blk.{l}.attn_qkv_gate.weight")) {
                                Some(&t) => Proj::Fused(t),
                                None => Proj::Pair(w("attn_qkv"), w("attn_gate")),
                            },
                            beta_alpha: match by_name.get(&format!("blk.{l}.ssm_beta_alpha.weight")) {
                                Some(&t) => Proj::Fused(t),
                                None => Proj::Pair(w("ssm_beta"), w("ssm_alpha")),
                            },
                            conv: w("ssm_conv1d"),
                            dt_bias: get(format!("blk.{l}.ssm_dt.bias")),
                            a: get(format!("blk.{l}.ssm_a")),
                            norm: w("ssm_norm"),
                            out: w("ssm_out"),
                        }),
                        attn_norm: w("attn_norm"),
                        wqkv: None,
                        bo: None,
                        sinks: None,
                        post_attn_norm: None,
                        post_ffw_norm: None,
                        wq: null_mut(),
                        wk: null_mut(),
                        wv: null_mut(),
                        wo: null_mut(),
                        ffn_norm: w("post_attention_norm"),
                        w_gate: dense("ffn_gate"),
                        w_up: dense("ffn_up"),
                        w_down: dense("ffn_down"),
                        bq: None,
                        bk: None,
                        bv: None,
                        q_norm: None,
                        k_norm: None,
                        ple: None,
                        out_scale: None,
                        short: None,
                        hc: None,
                        ngram: None,
                        moe,
                    });
                    continue;
                }
                stage.blocks.push(LayerW {
                    delta: None,
                    attn_norm: w("attn_norm"),
                    wqkv: by_name.get(&format!("blk.{l}.attn_qkv.weight")).copied(),
                    bo: by_name.get(&format!("blk.{l}.attn_output.bias")).copied(),
                    sinks: by_name.get(&format!("blk.{l}.attn_sinks.weight")).copied(),
                    post_attn_norm: if hp.arch == "gemma3" || gemma4 { by_name.get(&format!("blk.{l}.post_attention_norm.weight")).copied() } else { None },
                    post_ffw_norm: by_name.get(&format!("blk.{l}.post_ffw_norm.weight")).copied(),
                    wq: by_name.get(&format!("blk.{l}.attn_q.weight")).copied().unwrap_or(null_mut()),
                    wk: by_name.get(&format!("blk.{l}.attn_k.weight")).copied().unwrap_or(null_mut()),
                    wv: by_name.get(&format!("blk.{l}.attn_v.weight")).copied().unwrap_or(null_mut()),
                    wo: opt(format!("blk.{l}.attn_output.weight")).unwrap_or(null_mut()),
                    ffn_norm: w(hp.ffn_norm_name()),
                    w_gate: dense("ffn_gate"),
                    w_up: dense("ffn_up"),
                    w_down: dense("ffn_down"),
                    bq: b("attn_q"),
                    bk: b("attn_k"),
                    bv: b("attn_v"),
                    q_norm: by_name.get(&format!("blk.{l}.attn_q_norm.weight")).copied(),
                    k_norm: by_name.get(&format!("blk.{l}.attn_k_norm.weight")).copied(),
                    ple: match (opt(format!("blk.{l}.inp_gate.weight")), opt(format!("blk.{l}.proj.weight")), opt(format!("blk.{l}.post_norm.weight"))) {
                        (Some(g), Some(p), Some(n)) => Some([g, p, n]),
                        _ => None,
                    },
                    out_scale: opt(format!("blk.{l}.layer_output_scale.weight")),
                    short: (hp.per_layer.short_conv > 0 && hp.is_recurrent(l)).then(|| [w("shortconv.in_proj"), w("shortconv.conv"), w("shortconv.out_proj")]),
                    hc: None,
                    ngram: None,
                    moe,
                });
            }
            // LongRoPE: the short factors up to the original context, the long ones beyond it.
            let long = hp.scales.rope_orig_ctx > 0 && n_ctx > hp.scales.rope_orig_ctx;
            stage.rope_freqs = by_name
                .get("rope_freqs.weight")
                .or_else(|| by_name.get(if long { "rope_factors_long.weight" } else { "rope_factors_short.weight" }))
                .copied();
            if is_tail {
                stage.out_norm = Some(get(hp.output_norm_name().into()));
                if hp.per_layer.hc > 0 {
                    stage.out_hc = Some([get("output_hc_down.weight".into()), get("output_hc_up.weight".into())]);
                }
                if hp.embed.is_some() {
                    stage.dense = ["dense_2.weight", "dense_3.weight"].iter().filter_map(|d| by_name.get(*d).copied()).collect();
                } else {
                    // Lazily: a tail-only stage has output.weight and never loads token_embd.
                    stage.output = Some(by_name.get("output.weight").copied().unwrap_or_else(|| get("token_embd.weight".into())));
                }
            }
            Ok(stage)
        }
    }

    pub fn hparams(&self) -> &LlamaHparams {
        &self.hp
    }
    pub fn layers(&self) -> Range<u32> {
        self.layers.clone()
    }
    /// Owns the token embedding: takes token ids instead of hidden states.
    pub fn is_head(&self) -> bool {
        self.embed
    }
    pub fn is_tail(&self) -> bool {
        self.layers.end == self.hp.n_layer
    }
    pub fn n_ctx(&self) -> u32 {
        self.n_ctx
    }
    /// Requests that currently hold a KV cache.
    pub fn live_requests(&self) -> usize {
        self.caches.len()
    }
    /// Tokens already in `request`'s KV cache (0 if unknown).
    pub fn n_past(&self, request: u64) -> u32 {
        self.caches.get(&request).map_or(0, |c| c.n_past)
    }

    /// Forget `request`'s cached tokens from position `to` on (a following batch at `to`
    /// overwrites them). Nothing to do when fewer are cached.
    pub fn rewind(&mut self, request: u64, to: u32) {
        if let Some(c) = self.caches.get_mut(&request) {
            c.n_past = c.n_past.min(to);
        }
    }

    /// Run one batch of the largest size this stage computes in one pass (zeros) through its
    /// layers, then forget it: a GPU that cannot hold the stage's working memory fails here,
    /// while the model loads, rather than on the first real request. (A Radeon 780M given more
    /// than its driver allowed loaded fine and lost the device on the first request.)
    pub fn warm_up(&mut self) -> Result<()> {
        if self.blocks.is_empty() {
            return Ok(());
        }
        let n = self.prefill_chunk.min(self.n_ctx).max(1) as usize;
        let id = u64::MAX;
        let r = if self.embed {
            self.run(id, 0, LlamaInput::Tokens(&vec![0u32; n]), Logits::Last, false, None)
        } else {
            self.run(id, 0, LlamaInput::Hidden(&vec![0f32; n * self.hp.hidden_width() as usize]), Logits::Last, false, None)
        };
        self.release(id);
        r.map(|_| ())
    }

    /// Whether `rewind` can go back to any position. Not with recurrent (delta net) layers: their
    /// state holds every token so far, and only a restart from 0 is possible.
    /// How many weights are kept in the CPU's repacked layout (0 on GPUs, f32 models, or CPUs
    /// without repack kernels).
    pub fn repacked_weights(&self) -> usize {
        self.n_repacked
    }

    pub fn can_rewind(&self) -> bool {
        !self.hp.has_recurrent_state()
    }

    /// Free `request`'s KV cache. Unknown ids are ignored.
    pub fn release(&mut self, request: u64) {
        self.caches.remove(&request);
        self.layouts.remove(&request);
    }

    /// Where a request's pictures are (positions): each picture's words see each other both
    /// ways, and no prompt chunk splits one. Every stage needs this before the request's data.
    pub fn set_spans(&mut self, request: u64, spans: Vec<Range<u32>>) {
        self.layouts.entry(request).or_default().spans = spans;
    }

    /// Qwen3-VL: each picture's first position and grid of image words (columns, rows), for
    /// their RoPE positions. Every stage needs this before the request's data.
    pub fn set_grids(&mut self, request: u64, mut grids: Vec<(u32, u32, u32)>) {
        grids.sort();
        self.layouts.entry(request).or_default().grids = grids;
    }

    /// The head's pictures for a request (the image encoder's rows). Their positions become
    /// spans too.
    pub fn set_pictures(&mut self, request: u64, pictures: Vec<PictureRows>) -> Result<()> {
        let e = self.hp.picture_row_width() as usize;
        for p in &pictures {
            if p.rows.is_empty() || p.rows.len() % e != 0 {
                return Err(Error::Ggml(format!("a picture's rows ({} values) are not whole rows of {e}", p.rows.len())));
            }
        }
        let ds = self.hp.scales.deepstack;
        if ds > 0 && !pictures.is_empty() && self.layers.end < ds {
            return Err(Error::Ggml(format!("pictures need the model's first {ds} layers on the device that starts it (this one runs {:?})", self.layers)));
        }
        let l = self.layouts.entry(request).or_default();
        for p in &pictures {
            let span = p.at..p.at + (p.rows.len() / e) as u32;
            if !l.spans.contains(&span) {
                l.spans.push(span);
            }
        }
        l.pictures = pictures;
        Ok(())
    }

    /// Chunk ends for a prompt of `n` words from `pos`: at most `chunk` each, except that no
    /// picture is cut (a chunk grows to hold a picture that starts it).
    fn chunk_ends(&self, request: u64, pos: u32, n: usize, chunk: usize) -> Vec<usize> {
        let spans = self.layouts.get(&request).map(|l| l.spans.clone()).unwrap_or_default();
        let mut ends = Vec::new();
        let mut start = 0usize;
        while start < n {
            let mut end = (start + chunk).min(n);
            for s in &spans {
                let (a, b) = (s.start as usize, s.end as usize);
                let p = pos as usize;
                // A picture across the cut: cut before it, or, if it starts this chunk, after it.
                if a < p + end && p + end < b {
                    end = if a > p + start { a - p } else { (b - p).min(n) };
                }
            }
            ends.push(end);
            start = end;
        }
        ends
    }

    /// Run this stage's layers on a batch of tokens starting at position `pos`.
    /// `pos` must not be past the number of tokens already processed for `request`; an earlier
    /// one rewinds to it (see `rewind`).
    pub fn forward(&mut self, request: u64, pos: u32, input: LlamaInput<'_>) -> Result<LlamaOutput> {
        self.run(request, pos, input, Logits::All, false, None).map(|(o, _)| o)
    }

    /// `forward`, choosing which tokens get logits (only matters on the tail).
    pub fn forward_logits(&mut self, request: u64, pos: u32, input: LlamaInput<'_>, logits: Logits) -> Result<LlamaOutput> {
        self.run(request, pos, input, logits, false, None).map(|(o, _)| o)
    }

    /// Run only `layers` (a sub-range of this stage's layers) on hidden states, and return hidden
    /// states: no embedding and no output head, whatever this stage is. Lets one loaded stage
    /// serve the middle of another ring (a private chat, whose ends run on the asker's device),
    /// with the same per-request KV caches (use request ids that cannot clash with the stage's
    /// own ring).
    pub fn forward_part(&mut self, request: u64, pos: u32, hidden: &[f32], layers: Range<u32>) -> Result<Vec<f32>> {
        if layers.is_empty() || layers.start < self.layers.start || layers.end > self.layers.end {
            return Err(Error::Ggml(format!("layers {layers:?} are not within this stage's {:?}", self.layers)));
        }
        match self.run(request, pos, LlamaInput::Hidden(hidden), Logits::All, false, Some(layers))?.0 {
            LlamaOutput::Hidden(h) => Ok(h),
            LlamaOutput::Logits(_) | LlamaOutput::Embedding(_) => unreachable!("a part never produces logits"),
        }
    }

    /// Like `forward`, but also returns the hidden state after every local layer
    /// (each `n_tokens * n_embd`). For tests and debugging.
    pub fn forward_traced(&mut self, request: u64, pos: u32, input: LlamaInput<'_>) -> Result<(LlamaOutput, Vec<Vec<f32>>)> {
        self.run(request, pos, input, Logits::All, true, None)
    }

    /// `forward_traced` with a choice of logits (`Logits::Last` for long prompts with big
    /// vocabularies; used by the differential checker, examples/diff_check.rs).
    pub fn forward_traced_with(&mut self, request: u64, pos: u32, input: LlamaInput<'_>, logits: Logits) -> Result<(LlamaOutput, Vec<Vec<f32>>)> {
        self.run(request, pos, input, logits, true, None)
    }

    fn kv_for(&mut self, request: u64) -> Result<&mut KvCache> {
        if !self.caches.contains_key(&request) {
            let n = self.blocks.len();
            if n == 0 {
                // Embedding-only head: nothing to cache, but track the position.
                self.caches.insert(request, KvCache { ctx: null_mut(), buf: null_mut(), k: Vec::new(), v: Vec::new(), conv: Vec::new(), ssm: Vec::new(), ple_conv: null_mut(), recent: Vec::new(), n_past: 0 });
                return Ok(self.caches.get_mut(&request).unwrap());
            }
            unsafe {
                let ctx = sys::ggml_init(sys::ggml_init_params { mem_size: sys::ggml_tensor_overhead() * (2 * n + 1), mem_buffer: null_mut(), no_alloc: true });
                let ple_conv = match &self.hp.per_layer.ngram {
                    Some(ng) if self.layers.contains(&ng.layer) => sys::ggml_new_tensor_2d(ctx, sys::ggml_type::GGML_TYPE_F32, ng.history() as i64, self.hp.stream_width() as i64),
                    _ => null_mut(),
                };
                let (mut k, mut v, mut conv, mut ssm) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
                for (li, b) in self.blocks.iter().enumerate() {
                    let l = self.layers.start + li as u32;
                    match (&b.delta, self.hp.ssm) {
                        (Some(_), Some(s)) => {
                            k.push(null_mut());
                            v.push(null_mut());
                            conv.push(sys::ggml_new_tensor_2d(ctx, sys::ggml_type::GGML_TYPE_F32, (s.conv_kernel - 1) as i64, s.conv_dim() as i64));
                            ssm.push(sys::ggml_new_tensor_4d(ctx, sys::ggml_type::GGML_TYPE_F32, s.state as i64, s.state as i64, s.value_heads as i64, 1));
                        }
                        // LFM2's short convolution keeps its last inputs.
                        _ if b.short.is_some() => {
                            k.push(null_mut());
                            v.push(null_mut());
                            conv.push(sys::ggml_new_tensor_2d(ctx, sys::ggml_type::GGML_TYPE_F32, (self.hp.per_layer.short_conv - 1) as i64, self.hp.n_embd as i64));
                            ssm.push(null_mut());
                        }
                        // Gemma 4's last layers read an earlier layer's cache.
                        _ if !self.hp.has_own_kv(l) => {
                            k.push(null_mut());
                            v.push(null_mut());
                            conv.push(null_mut());
                            ssm.push(null_mut());
                        }
                        _ => {
                            k.push(sys::ggml_new_tensor_2d(ctx, self.kv_type.ggml(), self.hp.layer_kv_dim(l) as i64, self.n_ctx as i64));
                            v.push(sys::ggml_new_tensor_2d(ctx, self.kv_type.ggml(), self.hp.layer_kv_dim(l) as i64, self.n_ctx as i64));
                            conv.push(null_mut());
                            ssm.push(null_mut());
                        }
                    }
                }
                let buf = sys::ggml_backend_alloc_ctx_tensors(ctx, self.backend);
                if buf.is_null() {
                    sys::ggml_free(ctx);
                    return Err(Error::Ggml("cannot allocate KV cache".into()));
                }
                // Unwritten cells are masked out, but NaN garbage times a zero weight is still NaN.
                // Recurrent states start from zero.
                sys::ggml_backend_buffer_clear(buf, 0);
                self.caches.insert(request, KvCache { ctx, buf, k, v, conv, ssm, ple_conv, recent: Vec::new(), n_past: 0 });
            }
        }
        Ok(self.caches.get_mut(&request).unwrap())
    }

    /// Split long batches into `prefill_chunk`-sized passes (each extends the KV cache), so the
    /// working memory stays bounded however long the prompt is.
    fn run(&mut self, request: u64, pos: u32, input: LlamaInput<'_>, logits: Logits, trace: bool, part: Option<Range<u32>>) -> Result<(LlamaOutput, Vec<Vec<f32>>)> {
        let tail = part.is_none() && self.is_tail();
        let e = self.hp.hidden_width() as usize;
        let n = match &input {
            LlamaInput::Tokens(t) => t.len(),
            LlamaInput::Hidden(h) => h.len() / e.max(1),
        };
        let chunk = self.prefill_chunk as usize;
        // An embedding model's tail has no words to give, only the text's vector; it takes the
        // text whole (pooling, and attention both ways, need all of it), from position 0.
        let logits = if tail && self.hp.embed.is_some() { Logits::Embed } else { logits };
        if logits == Logits::Embed && !tail {
            return Err(Error::Ggml(if self.hp.embed.is_none() { "not an embedding model".into() } else { "only the last stage makes the vector".into() }));
        }
        if self.hp.embed.is_some() && pos != 0 {
            return Err(Error::Ggml("an embedding model takes each text whole, from position 0".into()));
        }
        if trace || n <= chunk || self.hp.embed.is_some() {
            return self.run_batch(request, pos, input, logits, trace, part);
        }
        let (mut hidden, mut all_logits, mut last) = (Vec::new(), Vec::new(), None);
        let mut start = 0;
        for end in self.chunk_ends(request, pos, n, chunk) {
            let part_in = match &input {
                LlamaInput::Tokens(t) => LlamaInput::Tokens(&t[start..end]),
                LlamaInput::Hidden(h) => LlamaInput::Hidden(&h[start * e..end * e]),
            };
            // Only the final chunk's last row matters for Logits::Last.
            let want = if logits == Logits::Last && end < n { Logits::Last } else { logits };
            match self.run_batch(request, pos + start as u32, part_in, want, false, part.clone())?.0 {
                LlamaOutput::Hidden(h) => hidden.extend_from_slice(&h),
                LlamaOutput::Logits(l) if logits == Logits::All => all_logits.extend_from_slice(&l),
                LlamaOutput::Logits(l) => last = Some(l),
                LlamaOutput::Embedding(_) => unreachable!("embedding models are not chunked"),
            }
            start = end;
        }
        let out = if tail {
            LlamaOutput::Logits(if logits == Logits::All { all_logits } else { last.unwrap_or_default() })
        } else {
            LlamaOutput::Hidden(hidden)
        };
        Ok((out, Vec::new()))
    }

    fn run_batch(&mut self, request: u64, pos: u32, input: LlamaInput<'_>, logits: Logits, trace: bool, part: Option<Range<u32>>) -> Result<(LlamaOutput, Vec<Vec<f32>>)> {
        let hp = self.hp.clone();
        // A part takes and gives hidden states, whatever this stage's own role.
        let (head, tail) = if part.is_some() { (false, false) } else { (self.is_head(), self.is_tail()) };
        let first = self.layers.start;
        let runs = |li: usize| part.as_ref().is_none_or(|p| p.contains(&(first + li as u32)));
        let (e, nh) = (hp.n_embd as i64, hp.n_head as i64);
        let (pd, wdt) = (hp.per_layer.ple_dim as i64, hp.hidden_width() as i64);
        let n = match &input {
            LlamaInput::Tokens(t) => {
                if !head {
                    return Err(Error::Ggml(format!("stage {:?} is not the head; it takes hidden states, not tokens", self.layers)));
                }
                if let Some(&bad) = t.iter().find(|&&x| x >= hp.n_vocab) {
                    return Err(Error::Ggml(format!("token {bad} out of vocab ({})", hp.n_vocab)));
                }
                t.len()
            }
            LlamaInput::Hidden(h) => {
                if head {
                    return Err(Error::Ggml("the head stage takes tokens, not hidden states".into()));
                }
                let wdt = hp.hidden_width() as usize;
                if h.len() % wdt != 0 {
                    return Err(Error::Ggml(format!("hidden length {} is not a multiple of the hidden width {wdt}", h.len())));
                }
                h.len() / wdt
            }
        } as u32;
        if n == 0 {
            return Err(Error::Ggml("empty batch".into()));
        }
        let n_ctx = self.n_ctx;
        let past = self.n_past(request);
        if pos < past {
            if !self.can_rewind() {
                if pos != 0 {
                    return Err(Error::Ggml(format!("request {request}: this model cannot go back to position {pos} (it keeps a running state, not a cache of every word)")));
                }
                // Starting over: the recurrent states go back to zero.
                self.release(request);
            } else {
                // Back to an earlier position (speculative decoding: guesses the model did not
                // keep). Reads only reach pos + n, and the batch overwrites the cells it needs.
                self.rewind(request, pos);
            }
        } else if pos != past {
            return Err(Error::Ggml(format!("request {request}: got position {pos}, but {past} tokens are cached")));
        }
        if pos + n > n_ctx {
            return Err(Error::Ggml(format!("request {request}: context full ({} > {n_ctx})", pos + n)));
        }
        let n_kv = (pos + n) as i64;
        let (kc, vc, conv_st, ssm_st, ple_conv) = {
            let kv = self.kv_for(request)?;
            (kv.k.clone(), kv.v.clone(), kv.conv.clone(), kv.ssm.clone(), kv.ple_conv)
        };
        // Qwen4 head: the n-gram table rows of every word, read from the file (raw, in the
        // table's own type: the graph converts them).
        let ngram_raw = match (&input, &self.ngram, &self.hp.per_layer.ngram) {
            (LlamaInput::Tokens(t), Some(tab), Some(ng)) => {
                let mut recent = self.caches[&request].recent.clone();
                let mut raw = vec![0u8; t.len() * ng.heads() as usize * tab.row_bytes as usize];
                let mut at = 0usize;
                for &tok in t.iter() {
                    let prev: Vec<u32> = recent.iter().rev().copied().collect();
                    for row in ng.rows(tok, &prev) {
                        if row >= tab.rows {
                            return Err(Error::Ggml(format!("n-gram row {row} is past the table's {} rows", tab.rows)));
                        }
                        let len = tab.row_bytes as usize;
                        read_at(&tab.file, &mut raw[at..at + len], tab.offset + row * tab.row_bytes).map_err(|e| Error::Ggml(format!("reading the n-gram table: {e}")))?;
                        at += len;
                    }
                    recent.push(tok);
                    if recent.len() >= ng.size as usize {
                        recent.remove(0);
                    }
                }
                self.caches.get_mut(&request).unwrap().recent = recent;
                Some(raw)
            }
            _ => None,
        };

        // Pictures in this batch (head): which rows keep their word's embedding (1) and which
        // take a picture's row instead (0, the row in `pic`).
        let (rw, ds) = (self.hp.picture_row_width() as usize, self.hp.scales.deepstack as usize);
        let pictures = match (&input, self.layouts.get(&request)) {
            (LlamaInput::Tokens(_), Some(l)) if l.pictures.iter().any(|p| p.at < pos + n && p.at + (p.rows.len() / rw) as u32 > pos) => {
                let (eu, n) = (e as usize, n as usize);
                // `pic`: the words' rows, then each deepstack layer's rows ([1 + ds][n][e]).
                let (mut keep, mut pic) = (vec![1f32; n], vec![0f32; (1 + ds) * n * eu]);
                for p in &l.pictures {
                    for (k, row) in p.rows.chunks(rw).enumerate() {
                        let at = p.at as usize + k;
                        if at >= pos as usize && at < pos as usize + n {
                            let i = at - pos as usize;
                            keep[i] = 0.0;
                            for d in 0..=ds {
                                pic[(d * n + i) * eu..(d * n + i + 1) * eu].copy_from_slice(&row[d * eu..(d + 1) * eu]);
                            }
                        }
                    }
                }
                Some((keep, pic))
            }
            _ => None,
        };
        let spans: Vec<Range<u32>> = self.layouts.get(&request).map(|l| l.spans.clone()).unwrap_or_default();

        // Qwen4's stream mixers and n-gram block add many small nodes per layer.
        let graph_size = if self.hp.per_layer.hc > 0 { 384 } else { 128 } * self.blocks.len() + 128;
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
            let n64 = n as i64;

            let input_t = |ty: sys::ggml_type, ne0: i64, ne1: i64| {
                let t = sys::ggml_new_tensor_2d(ctx, ty, ne0, ne1);
                sys::ggml_set_input(t);
                t
            };
            // `ple`: every layer's per-layer embedding [pd * n_layer, n] (Gemma 4 E2B/E4B), which
            // the head computes and later stages receive after the hidden state.
            let hc_n = hp.per_layer.hc as i64;
            let sw = hp.stream_width() as i64;
            let mut ngram_in: Option<(T, T)> = None;
            let mut pic_in: Option<(T, T)> = None;
            let (in_x, mut x, ple) = match &input {
                LlamaInput::Tokens(_) => {
                    let ids = input_t(sys::ggml_type::GGML_TYPE_I32, n64, 1);
                    let x = sys::ggml_get_rows(ctx, self.tok_embd.unwrap(), ids);
                    let x = if hp.scales.embedding != 1.0 { sys::ggml_scale(ctx, x, hp.scales.embedding) } else { x };
                    // Pictures: their rows replace the words' (not scaled: they are already in
                    // the model's embedding space).
                    let x = if pictures.is_some() {
                        let keep = input_t(sys::ggml_type::GGML_TYPE_F32, 1, n64);
                        let pic = input_t(sys::ggml_type::GGML_TYPE_F32, e, n64 * (1 + ds as i64));
                        pic_in = Some((keep, pic));
                        let rows = sys::ggml_view_2d(ctx, pic, e, n64, (*pic).nb[1], 0);
                        sys::ggml_add(ctx, sys::ggml_mul(ctx, x, keep), rows)
                    } else {
                        x
                    };
                    let ple = match self.ple {
                        Some([table, proj, norm]) => {
                            let nl = hp.n_layer as i64;
                            // The table's rows, scaled by sqrt(pd / 2), plus the embedding projected
                            // to every layer, RMS-normed per layer (eps grows by n_embd: the norm
                            // of the projection scaled by 1/sqrt(n_embd)) and scaled by 1/sqrt(2).
                            let t = sys::ggml_scale(ctx, sys::ggml_get_rows(ctx, table, ids), (pd as f32 / 2.0).sqrt());
                            let p = sys::ggml_rms_norm(ctx, sys::ggml_reshape_3d(ctx, sys::ggml_mul_mat(ctx, proj, x), pd, nl, n64), hp.rms_eps * e as f32);
                            let p = sys::ggml_scale(ctx, sys::ggml_mul(ctx, p, norm), std::f32::consts::FRAC_1_SQRT_2);
                            Some(sys::ggml_add(ctx, sys::ggml_reshape_2d(ctx, p, pd * nl, n64), t))
                        }
                        None => None,
                    };
                    // Qwen4: every stream starts as the embedding; the n-gram rows, converted.
                    let x = if hc_n > 0 { sys::ggml_reshape_2d(ctx, sys::ggml_repeat_4d(ctx, sys::ggml_reshape_3d(ctx, x, e, 1, n64), e, hc_n, n64, 1), sw, n64) } else { x };
                    let ple = match (&self.ngram, &hp.per_layer.ngram) {
                        (Some(tab), Some(ng)) => {
                            let heads = ng.heads() as i64;
                            let raw = input_t(tab.ty.clone(), ng.dim as i64, heads * n64);
                            let ids = input_t(sys::ggml_type::GGML_TYPE_I32, heads * n64, 1);
                            ngram_in = Some((raw, ids));
                            Some(sys::ggml_reshape_2d(ctx, sys::ggml_get_rows(ctx, raw, ids), ng.dim as i64 * heads, n64))
                        }
                        _ => ple,
                    };
                    (ids, x, ple)
                }
                LlamaInput::Hidden(_) => {
                    let h = input_t(sys::ggml_type::GGML_TYPE_F32, wdt, n64);
                    if wdt > sw {
                        let x = sys::ggml_cont(ctx, sys::ggml_view_2d(ctx, h, sw, n64, (*h).nb[1], 0));
                        (h, x, Some(sys::ggml_view_2d(ctx, h, wdt - sw, n64, (*h).nb[1], sw as usize * 4)))
                    } else {
                        (h, h, None)
                    }
                }
            };
            // Positions: one per word, or four (time, height, width, extra) with multi-axis RoPE.
            let mrope = hp.scales.mrope.iter().any(|x| *x > 0);
            let in_pos = input_t(sys::ggml_type::GGML_TYPE_I32, if mrope { 4 * n64 } else { n64 }, 1);
            let in_rows = input_t(sys::ggml_type::GGML_TYPE_I64, n64, 1);
            let in_mask = input_t(sys::ggml_type::GGML_TYPE_F32, n_kv, n64);
            // gpt-oss: the sliding-window layers' mask (only made when such a layer runs).
            let in_mask_swa = if hp.scales.swa_window > 0 { input_t(sys::ggml_type::GGML_TYPE_F32, n_kv, n64) } else { null_mut() };
            let (mut any_sliding, mut any_full) = (false, false);
            let residual = |t: T| if hp.scales.residual != 1.0 { sys::ggml_scale(ctx, t, hp.scales.residual) } else { t };
            let rope_mode = if hp.rope_neox { sys::GGML_ROPE_TYPE_NEOX } else { sys::GGML_ROPE_TYPE_NORMAL } as i32;
            let freqs = self.rope_freqs.unwrap_or(null_mut());
            let rope = |t: T, sliding: bool, n_rot: i32| {
                // Gemma 4's frequency factors are for its full-attention layers only.
                let freqs = if sliding && hp.arch == "gemma4" { null_mut() } else { freqs };
                // YaRN (gpt-oss): frequencies scaled by 1/factor with extrapolation, as llama.cpp
                // passes it (ggml applies YaRN's magnitude factor itself).
                let (scale, ext, orig) = if hp.scales.yarn_factor > 1.0 { (1.0 / hp.scales.yarn_factor, 1.0, hp.scales.rope_orig_ctx as i32) } else { (1.0, 0.0, hp.n_ctx_train as i32) };
                // Sliding-window layers: their own base, no linear scaling (Gemma 3).
                let (base, scale) = if sliding && hp.scales.yarn_factor <= 1.0 { (hp.scales.rope_base_swa, scale) } else if hp.scales.yarn_factor <= 1.0 { (hp.rope_freq_base, hp.scales.rope_scale) } else { (hp.rope_freq_base, scale) };
                let r = if mrope {
                    let mut sections = hp.scales.mrope;
                    sys::ggml_rope_multi(ctx, t, in_pos, freqs, n_rot, sections.as_mut_ptr(), sys::GGML_ROPE_TYPE_IMROPE as i32, orig, base, scale, ext, hp.scales.rope_attn, 32.0, 1.0)
                } else {
                    sys::ggml_rope_ext(ctx, t, in_pos, freqs, n_rot, rope_mode, orig, base, scale, ext, hp.scales.rope_attn, 32.0, 1.0)
                };
                // gpt-oss's own config says "truncate": false (YaRN's correction bounds are not
                // rounded); ggml rounds them by default (and llama.cpp leaves it so).
                if hp.scales.yarn_factor > 1.0 && hp.arch == "gpt-oss" {
                    sys::ggml_rope_set_truncate(r, false)
                } else {
                    r
                }
            };

            let mut traced = Vec::new();
            // Positions and the mask are graph inputs only when an attention layer runs.
            let mut any_attention = false;
            // Each layer's whole K and V cache after this batch's write (for layers that read it).
            let mut kv_written: Vec<Option<(T, T)>> = vec![None; self.blocks.len()];
            // Qwen4's stream mixer on `x` [hc_dim, nt]: each stream RMS-normed (the norm's weight
            // per stream), a low-rank sigmoid gate on every value, the mean of the streams; and
            // (`inject`) each stream's weight for adding the block's output back.
            let hc_mix = |x: T, [norm, down, up]: [T; 3], inject: bool, nt: i64| -> (T, Option<T>) {
                let xn = sys::ggml_mul(ctx, sys::ggml_rms_norm(ctx, sys::ggml_reshape_3d(ctx, x, e, hc_n, nt), hp.rms_eps), sys::ggml_reshape_2d(ctx, norm, e, hc_n));
                let xn = sys::ggml_reshape_2d(ctx, xn, sw, nt);
                let li = sys::ggml_scale(ctx, sys::ggml_mul_mat(ctx, down, xn), 1.0 / hc_n as f32);
                let rank = (*up).ne[0];
                let lo = sys::ggml_silu(ctx, sys::ggml_cont(ctx, sys::ggml_view_2d(ctx, li, rank, nt, (*li).nb[1], 0)));
                let inj = inject.then(|| sys::ggml_cont(ctx, sys::ggml_view_2d(ctx, li, hc_n, nt, (*li).nb[1], rank as usize * 4)));
                let gated = sys::ggml_reshape_3d(ctx, sys::ggml_mul(ctx, xn, sys::ggml_sigmoid(ctx, sys::ggml_mul_mat(ctx, up, lo))), e, hc_n, nt);
                let mut mixed = sys::ggml_cont(ctx, sys::ggml_view_2d(ctx, gated, e, nt, (*gated).nb[2], 0));
                for c in 1..hc_n {
                    mixed = sys::ggml_add(ctx, mixed, sys::ggml_view_2d(ctx, gated, e, nt, (*gated).nb[2], c as usize * (*gated).nb[1]));
                }
                (sys::ggml_scale(ctx, mixed, 1.0 / hc_n as f32), inj)
            };
            // Each stream += the block's output [e, n] x 2 sigmoid(its weight).
            let hc_add = |res: T, block: T, inj: T| -> T {
                let wgt = sys::ggml_reshape_3d(ctx, sys::ggml_scale(ctx, sys::ggml_sigmoid(ctx, inj), 2.0), 1, hc_n, n64);
                let b = sys::ggml_repeat_4d(ctx, sys::ggml_reshape_3d(ctx, sys::ggml_cont(ctx, block), e, 1, n64), e, hc_n, n64, 1);
                sys::ggml_reshape_2d(ctx, sys::ggml_add(ctx, sys::ggml_reshape_3d(ctx, res, e, hc_n, n64), sys::ggml_mul(ctx, b, wgt)), sw, n64)
            };
            for (li, w) in self.blocks.iter().enumerate() {
                if !runs(li) {
                    continue;
                }
                let l = first + li as u32;
                let (hd, nkv) = (hp.layer_head_dim(l) as i64, hp.layer_kv_heads(l) as i64);
                let kq_scale = hp.scales.attention.unwrap_or(1.0 / (hd as f32).sqrt());
                any_attention |= w.delta.is_none() && w.short.is_none();
                if let (Some([kw, vw, nk, nq, nc, cw]), Some(emb), Some(ng)) = (w.ngram, ple, &hp.per_layer.ngram) {
                    // Qwen4's n-gram block: the rows as a key (per stream) and a value; a gate per
                    // stream from key . query (signed square root, sigmoid); the gated value, plus
                    // a dilated causal convolution of it (normed), added to every stream.
                    let emb = sys::ggml_cont(ctx, emb);
                    let gn = |t: T, g: T| sys::ggml_mul(ctx, sys::ggml_rms_norm(ctx, sys::ggml_reshape_3d(ctx, t, e, hc_n, n64), hp.rms_eps), sys::ggml_reshape_2d(ctx, g, e, hc_n));
                    let key = gn(sys::ggml_mul_mat(ctx, kw, emb), nk);
                    let value = sys::ggml_mul_mat(ctx, vw, emb);
                    let s = sys::ggml_scale(ctx, sys::ggml_sum_rows(ctx, sys::ggml_mul(ctx, key, gn(x, nq))), 1.0 / (e as f32).sqrt()); // [1, hc, n]
                    let mag = sys::ggml_sqrt(ctx, sys::ggml_clamp(ctx, sys::ggml_abs(ctx, s), 1e-6, f32::INFINITY));
                    let gate = sys::ggml_sigmoid(ctx, sys::ggml_mul(ctx, sys::ggml_sgn(ctx, s), mag));
                    let gated = sys::ggml_mul(ctx, sys::ggml_repeat_4d(ctx, sys::ggml_reshape_3d(ctx, value, e, 1, n64), e, hc_n, n64, 1), gate); // [e, hc, n]
                    let normed = sys::ggml_reshape_2d(ctx, gn(gated, nc), sw, n64);
                    // out[c, t] = sum_k w[k, c] x[c, t - (K-1-k) size], over the stored inputs then this batch's.
                    let hist = ng.history() as i64;
                    let conv_in = sys::ggml_concat(ctx, ple_conv, sys::ggml_cont(ctx, sys::ggml_transpose(ctx, normed)), 0); // [hist + n, sw]
                    let keep = sys::ggml_view_2d(ctx, conv_in, hist, sw, (*conv_in).nb[1], n as usize * 4);
                    sys::ggml_build_forward_expand(gf, sys::ggml_cpy(ctx, keep, ple_conv));
                    let wf = sys::ggml_cast(ctx, sys::ggml_reshape_2d(ctx, cw, ng.conv_kernel as i64, sw), sys::ggml_type::GGML_TYPE_F32);
                    let mut conv: T = null_mut();
                    for k in 0..ng.conv_kernel as i64 {
                        let xs = sys::ggml_cont(ctx, sys::ggml_view_2d(ctx, conv_in, n64, sw, (*conv_in).nb[1], (k * ng.size as i64) as usize * 4));
                        let term = sys::ggml_mul(ctx, xs, sys::ggml_view_2d(ctx, wf, 1, sw, (*wf).nb[1], k as usize * 4));
                        conv = if conv.is_null() { term } else { sys::ggml_add(ctx, conv, term) };
                    }
                    let conv = sys::ggml_silu(ctx, sys::ggml_cont(ctx, sys::ggml_transpose(ctx, conv))); // [sw, n]
                    x = sys::ggml_add(ctx, x, sys::ggml_add(ctx, sys::ggml_reshape_2d(ctx, gated, sw, n64), conv));
                }
                let (h, inject_attn) = match w.hc {
                    Some([attn, _]) => hc_mix(x, attn, true, n64),
                    None => (sys::ggml_mul(ctx, sys::ggml_rms_norm(ctx, x, hp.rms_eps), w.attn_norm), None),
                };
                if let Some([inp, kernel, outp]) = w.short {
                    // LFM2's short convolution: b, c, x = in_proj(h); y = c * conv(b * x) over the
                    // last few tokens (the stored ones, then this batch's), projected back.
                    let f = 4usize;
                    let kc1 = (hp.per_layer.short_conv - 1) as i64;
                    let bcx = sys::ggml_mul_mat(ctx, inp, h); // [3e, n]
                    let part = |i: usize| sys::ggml_cont(ctx, sys::ggml_view_2d(ctx, bcx, e, n64, (*bcx).nb[1], i * e as usize * f));
                    let bx = sys::ggml_mul(ctx, part(0), part(2));
                    let conv_in = sys::ggml_concat(ctx, conv_st[li], sys::ggml_cont(ctx, sys::ggml_transpose(ctx, bx)), 0); // [kc1 + n, e]
                    let keep = sys::ggml_view_2d(ctx, conv_in, kc1, e, (*conv_in).nb[1], n as usize * f);
                    sys::ggml_build_forward_expand(gf, sys::ggml_cpy(ctx, keep, conv_st[li]));
                    let conv = sys::ggml_ssm_conv(ctx, sys::ggml_reshape_3d(ctx, conv_in, kc1 + n64, e, 1), kernel); // [e, n, 1]
                    let y = sys::ggml_mul(ctx, part(1), sys::ggml_reshape_2d(ctx, conv, e, n64));
                    x = sys::ggml_add(ctx, x, sys::ggml_mul_mat(ctx, outp, y));
                } else if let (Some(d), Some(s)) = (&w.delta, hp.ssm) {
                    // Gated delta net (Qwen3.5); see tools/ref_forward.py's delta_net.
                    let f = 4usize;
                    let (st, ng, nv, kc1) = (s.state as i64, s.key_heads as i64, s.value_heads as i64, (s.conv_kernel - 1) as i64);
                    let (kd, vd, c) = (s.key_dim() as i64, s.value_dim() as i64, s.conv_dim() as i64);
                    // q, k, v for the convolution ([c, n]), and the output gate z ([st, nv, n]).
                    let (mixed, z) = match d.qkvz {
                        Proj::Fused(wt) => {
                            let qkvz = sys::ggml_mul_mat(ctx, wt, h); // [2kd + 2vd, n]
                            (sys::ggml_view_2d(ctx, qkvz, c, n64, (*qkvz).nb[1], 0), sys::ggml_cont(ctx, sys::ggml_view_3d(ctx, qkvz, st, nv, n64, st as usize * f, (*qkvz).nb[1], c as usize * f)))
                        }
                        Proj::Pair(wqkv, wz) => (sys::ggml_mul_mat(ctx, wqkv, h), sys::ggml_reshape_3d(ctx, sys::ggml_mul_mat(ctx, wz, h), st, nv, n64)),
                    };
                    // Causal convolution over the last kernel inputs: the stored ones, then this
                    // batch's (time along dim 0). Keep the last kernel - 1 for the next batch.
                    let conv_in = sys::ggml_concat(ctx, conv_st[li], sys::ggml_cont(ctx, sys::ggml_transpose(ctx, mixed)), 0); // [kc1 + n, c]
                    let keep = sys::ggml_view_2d(ctx, conv_in, kc1, c, (*conv_in).nb[1], n as usize * f);
                    sys::ggml_build_forward_expand(gf, sys::ggml_cpy(ctx, keep, conv_st[li]));
                    let conv = sys::ggml_silu(ctx, sys::ggml_ssm_conv(ctx, sys::ggml_reshape_3d(ctx, conv_in, kc1 + n64, c, 1), d.conv)); // [c, n, 1]
                    let part = |heads: i64, off: i64| sys::ggml_cont(ctx, sys::ggml_view_4d(ctx, conv, st, heads, n64, 1, st as usize * f, c as usize * f, (c * n64) as usize * f, off as usize * f));
                    let q = sys::ggml_l2_norm(ctx, part(ng, 0), hp.rms_eps);
                    let k = sys::ggml_l2_norm(ctx, part(ng, kd), hp.rms_eps);
                    let v = part(nv, 2 * kd);
                    let (beta, alpha) = match d.beta_alpha {
                        Proj::Fused(wt) => {
                            let ba = sys::ggml_mul_mat(ctx, wt, h); // [2nv, n]
                            (sys::ggml_cont(ctx, sys::ggml_view_2d(ctx, ba, nv, n64, (*ba).nb[1], 0)), sys::ggml_cont(ctx, sys::ggml_view_2d(ctx, ba, nv, n64, (*ba).nb[1], nv as usize * f)))
                        }
                        Proj::Pair(wb, wa) => (sys::ggml_mul_mat(ctx, wb, h), sys::ggml_mul_mat(ctx, wa, h)),
                    };
                    let beta = sys::ggml_sigmoid(ctx, beta);
                    let decay = sys::ggml_mul(ctx, sys::ggml_softplus(ctx, sys::ggml_add(ctx, alpha, d.dt_bias)), d.a);
                    let r = sys::ggml_gated_delta_net(
                        ctx,
                        q,
                        k,
                        v,
                        sys::ggml_reshape_4d(ctx, decay, 1, nv, n64, 1),
                        sys::ggml_reshape_4d(ctx, beta, 1, nv, n64, 1),
                        ssm_st[li],
                        1,
                    );
                    // The output: [st, nv, n], then the new state.
                    let out = sys::ggml_view_3d(ctx, r, st, nv, n64, st as usize * f, (st * nv) as usize * f, 0);
                    let new_state = sys::ggml_view_4d(ctx, r, st, st, nv, 1, st as usize * f, (st * st) as usize * f, (st * st * nv) as usize * f, (st * nv * n64) as usize * f);
                    sys::ggml_build_forward_expand(gf, sys::ggml_cpy(ctx, new_state, ssm_st[li]));
                    // Norm each head, gate with SiLU(z), project back.
                    // (Qwen4: a sigmoid gate instead.)
                    let zg = if hp.arch == "qwen4exp" { sys::ggml_sigmoid(ctx, z) } else { sys::ggml_silu(ctx, z) };
                    let o = sys::ggml_mul(ctx, sys::ggml_mul(ctx, sys::ggml_rms_norm(ctx, sys::ggml_cont(ctx, out), hp.rms_eps), d.norm), zg);
                    let o = sys::ggml_mul_mat(ctx, d.out, sys::ggml_reshape_2d(ctx, o, vd, n64));
                    x = match inject_attn {
                        Some(inj) => hc_add(x, o, inj),
                        None => sys::ggml_add(ctx, x, o),
                    };
                } else {
                // Attention.
                let proj = |wt: T, bias: Option<T>| {
                    let y = sys::ggml_mul_mat(ctx, wt, h);
                    match bias {
                        Some(b) => sys::ggml_add(ctx, y, b),
                        None => y,
                    }
                };
                // Qwen3: an RMS norm over each head of q and k, before RoPE.
                let head_norm = |t: T, g: Option<T>| match g {
                    Some(g) => sys::ggml_mul(ctx, sys::ggml_rms_norm(ctx, t, hp.rms_eps), g),
                    None => t,
                };
                let mut fused: Option<(T, T)> = None;
                // Qwen3.5: q and an output gate interleaved per head, [q_h, gate_h] for each head h.
                let (q, gate) = if hp.gated_attention() {
                    let qg = proj(w.wq, w.bq);
                    let q = sys::ggml_view_3d(ctx, qg, hd, nh, n64, 2 * hd as usize * 4, (*qg).nb[1], 0);
                    let g = sys::ggml_cont(ctx, sys::ggml_view_3d(ctx, qg, hd, nh, n64, 2 * hd as usize * 4, (*qg).nb[1], hd as usize * 4));
                    (q, Some(sys::ggml_reshape_2d(ctx, g, hd * nh, n64)))
                } else if let Some(wqkv) = w.wqkv {
                    // q, k, v in one matrix: [hd*nh + 2*hd*nkv, n].
                    let qkv = sys::ggml_mul_mat(ctx, wqkv, h);
                    let part = |rows: i64, off: i64| sys::ggml_cont(ctx, sys::ggml_view_2d(ctx, qkv, rows, n64, (*qkv).nb[1], off as usize * 4));
                    fused = Some((part(hd * nkv, hd * nh), part(hd * nkv, hd * nh + hd * nkv)));
                    (sys::ggml_reshape_3d(ctx, part(hd * nh, 0), hd, nh, n64), None)
                } else {
                    (sys::ggml_reshape_3d(ctx, proj(w.wq, w.bq), hd, nh, n64), None)
                };
                let no_rope = hp.skips_rope(l);
                let sliding = hp.sliding(l);
                let n_rot = hp.layer_n_rot(l) as i32;
                let rope_or_not = |t: T| if no_rope { t } else { rope(t, sliding, n_rot) };
                let after = hp.norms_after_rope();
                let q = if after { head_norm(rope_or_not(q), w.q_norm) } else { rope_or_not(head_norm(q, w.q_norm)) };
                let src = hp.kv_source(l);
                let (k_all, v_all) = if src != l {
                    // Gemma 4: this layer reads an earlier layer's cache (on this stage, which
                    // stage_tensors ensures, and written earlier in this graph).
                    kv_written[(src - first) as usize].ok_or_else(|| Error::Ggml(format!("layer {l} needs layer {src}, which did not run")))?
                } else {
                    let (k_flat, v) = match fused {
                        Some(kv) => kv,
                        // Gemma 4's full layers in the larger models: v is k's projection.
                        None if w.wv.is_null() => {
                            let k = proj(w.wk, w.bk);
                            (k, k)
                        }
                        None => (proj(w.wk, w.bk), proj(w.wv, w.bv)),
                    };
                    let k = sys::ggml_reshape_3d(ctx, k_flat, hd, nkv, n64);
                    let k = if after { head_norm(rope_or_not(k), w.k_norm) } else { rope_or_not(head_norm(k, w.k_norm)) };
                    // Gemma 4 RMS-normalizes each value head (without a weight).
                    let v = if hp.arch == "gemma4" { sys::ggml_reshape_2d(ctx, sys::ggml_rms_norm(ctx, sys::ggml_reshape_3d(ctx, v, hd, nkv, n64), hp.rms_eps), hd * nkv, n64) } else { v };
                    // Write this batch's K/V into rows [pos, pos+n) of the cache. set_rows returns a
                    // view of the whole cache that depends on the write, so reads are ordered after it.
                    let kv = (sys::ggml_set_rows(ctx, kc[li], sys::ggml_reshape_2d(ctx, k, hd * nkv, n64), in_rows), sys::ggml_set_rows(ctx, vc[li], v, in_rows));
                    kv_written[li] = Some(kv);
                    kv
                };
                let es = self.kv_type.bytes() as usize;
                let row = (hd * nkv) as usize * es;
                // K: [hd, nkv, n_kv] -> [hd, n_kv, nkv]
                let kk = sys::ggml_permute(ctx, sys::ggml_view_3d(ctx, k_all, hd, nkv, n_kv, hd as usize * es, row, 0), 0, 2, 1, 3);
                // Q: [hd, nh, n] -> [hd, n, nh]
                let qq = sys::ggml_permute(ctx, q, 0, 2, 1, 3);
                // scores [n_kv, n, nh]; mul_mat broadcasts kv heads over query heads (GQA).
                any_sliding |= sliding;
                any_full |= !sliding;
                let kq = sys::ggml_soft_max_ext(ctx, sys::ggml_mul_mat(ctx, kk, qq), if sliding { in_mask_swa } else { in_mask }, kq_scale, 0.0);
                if let Some(s) = w.sinks {
                    sys::ggml_soft_max_add_sinks(kq, s);
                }
                // V: [hd, nkv, n_kv] -> [n_kv, hd, nkv]
                let vv = sys::ggml_cont(ctx, sys::ggml_permute(ctx, sys::ggml_view_3d(ctx, v_all, hd, nkv, n_kv, hd as usize * es, row, 0), 1, 2, 0, 3));
                // [hd, n, nh] -> [hd, nh, n] -> [e, n]
                let att = sys::ggml_mul_mat(ctx, vv, kq);
                // [hd * nh, n]: not always the embedding width (Qwen3 states its head size).
                let att = sys::ggml_reshape_2d(ctx, sys::ggml_cont(ctx, sys::ggml_permute(ctx, att, 0, 2, 1, 3)), hd * nh, n64);
                let att = match gate {
                    Some(g) => sys::ggml_mul(ctx, att, sys::ggml_sigmoid(ctx, g)),
                    None => att,
                };
                let o = sys::ggml_mul_mat(ctx, w.wo, att);
                let o = match w.bo {
                    Some(b) => sys::ggml_add(ctx, o, b),
                    None => o,
                };
                let o = match w.post_attn_norm {
                    Some(g) => sys::ggml_mul(ctx, sys::ggml_rms_norm(ctx, o, hp.rms_eps), g),
                    None => o,
                };
                x = match inject_attn {
                    Some(inj) => hc_add(x, o, inj),
                    None => sys::ggml_add(ctx, x, residual(o)),
                };
                }

                // Feed-forward (SwiGLU), or a mixture of SwiGLU experts.
                let (h, inject_ffn) = match w.hc {
                    Some([_, ffn]) => hc_mix(x, ffn, true, n64),
                    None => (sys::ggml_mul(ctx, sys::ggml_rms_norm(ctx, x, hp.rms_eps), w.ffn_norm), None),
                };
                let norm = |t: T, g: T| sys::ggml_mul(ctx, sys::ggml_rms_norm(ctx, t, hp.rms_eps), g);
                if hp.arch == "gemma4" {
                    // A dense GELU block, plus (26B) a mixture of GELU experts beside it.
                    let mut f = sys::ggml_mul_mat(ctx, w.w_down, sys::ggml_geglu_split(ctx, sys::ggml_mul_mat(ctx, w.w_gate, h), sys::ggml_mul_mat(ctx, w.w_up, h)));
                    if let (Some(m), Some(mh), Some([pre2, post1, post2])) = (&w.moe, hp.moe, w.moe.as_ref().and_then(|m| m.norms)) {
                        let (ne, used) = (mh.experts as i64, mh.used as i64);
                        f = norm(f, post1);
                        // The router reads the block's input RMS-normed, scaled by 1/sqrt(n_embd)
                        // and a learned scale; softmax, the top `used`, renormalized, then each
                        // chosen expert's own scale.
                        let mut r_in = sys::ggml_scale(ctx, sys::ggml_rms_norm(ctx, x, hp.rms_eps), 1.0 / (e as f32).sqrt());
                        if let Some(sc) = m.router_scale {
                            r_in = sys::ggml_mul(ctx, r_in, sc);
                        }
                        let probs = sys::ggml_soft_max(ctx, sys::ggml_mul_mat(ctx, m.router, r_in));
                        let chosen = sys::ggml_argsort_top_k(ctx, probs, used as i32);
                        let wt = sys::ggml_reshape_2d(ctx, sys::ggml_get_rows(ctx, sys::ggml_reshape_3d(ctx, probs, 1, ne, n64), chosen), used, n64);
                        let mut wts = sys::ggml_reshape_3d(ctx, sys::ggml_div(ctx, wt, sys::ggml_sum_rows(ctx, wt)), 1, used, n64);
                        if let Some(sc) = m.expert_scale {
                            // The same table for every token: look up all chosen ids at once.
                            let ids = sys::ggml_reshape_1d(ctx, sys::ggml_cont(ctx, chosen), used * n64);
                            wts = sys::ggml_mul(ctx, wts, sys::ggml_reshape_3d(ctx, sys::ggml_get_rows(ctx, sys::ggml_reshape_2d(ctx, sc, 1, ne), ids), 1, used, n64));
                        }
                        let h3 = sys::ggml_reshape_3d(ctx, norm(x, pre2), e, 1, n64);
                        let (gate, up) = match m.gate_up {
                            Some(gu) => {
                                let t = sys::ggml_mul_mat_id(ctx, gu, h3, chosen); // [2ff, used, n]
                                let ff = (*t).ne[0] / 2;
                                (sys::ggml_view_3d(ctx, t, ff, used, n64, (*t).nb[1], (*t).nb[2], 0), sys::ggml_view_3d(ctx, t, ff, used, n64, (*t).nb[1], (*t).nb[2], ff as usize * (*t).nb[0]))
                            }
                            None => (sys::ggml_mul_mat_id(ctx, m.gate, h3, chosen), sys::ggml_mul_mat_id(ctx, m.up, h3, chosen)),
                        };
                        let down = sys::ggml_mul(ctx, sys::ggml_mul_mat_id(ctx, m.down, sys::ggml_geglu_split(ctx, gate, up), chosen), wts);
                        let mut sum = sys::ggml_view_2d(ctx, down, e, n64, (*down).nb[2], 0);
                        for i in 1..used {
                            sum = sys::ggml_add(ctx, sum, sys::ggml_view_2d(ctx, down, e, n64, (*down).nb[2], i as usize * (*down).nb[1]));
                        }
                        f = sys::ggml_add(ctx, f, norm(sum, post2));
                    }
                    x = sys::ggml_add(ctx, x, norm(f, w.post_ffw_norm.unwrap()));
                    // The per-layer embedding (E2B/E4B): a GELU gate from the hidden state times
                    // this layer's slice, projected back, normed and added.
                    if let (Some([gate, back, pn]), Some(ple)) = (w.ple, ple) {
                        let mine = sys::ggml_view_2d(ctx, ple, pd, n64, (*ple).nb[1], (l as i64 * pd) as usize * 4);
                        let g = sys::ggml_mul(ctx, sys::ggml_gelu(ctx, sys::ggml_mul_mat(ctx, gate, x)), mine);
                        x = sys::ggml_add(ctx, x, norm(sys::ggml_mul_mat(ctx, back, g), pn));
                    }
                    if let Some(sc) = w.out_scale {
                        x = sys::ggml_mul(ctx, x, sc);
                    }
                } else if let (Some(m), Some(mh)) = (&w.moe, hp.moe) {
                    let (ne, used) = (mh.experts as i64, mh.used as i64);
                    // The router's probabilities [experts, n], the top `used` per token, and their
                    // weights renormalized to sum to one.
                    let oai = hp.arch == "gpt-oss";
                    let logits = sys::ggml_mul_mat(ctx, m.router, h);
                    let logits = match m.router_b {
                        Some(b) => sys::ggml_add(ctx, logits, b),
                        None => logits,
                    };
                    let wts = if oai {
                        // gpt-oss: the top `used` by logit, weighted by a softmax over just those.
                        let chosen = sys::ggml_argsort_top_k(ctx, logits, used as i32);
                        let w = sys::ggml_get_rows(ctx, sys::ggml_reshape_3d(ctx, logits, 1, ne, n64), chosen);
                        (chosen, sys::ggml_reshape_3d(ctx, sys::ggml_soft_max(ctx, sys::ggml_reshape_2d(ctx, w, used, n64)), 1, used, n64))
                    } else if let Some(sb) = m.sel_bias {
                        // LFM2 MoE: sigmoids; the top `used` by sigmoid + bias, weighted by their
                        // sigmoids renormalized to sum to one.
                        let probs = sys::ggml_sigmoid(ctx, logits);
                        let chosen = sys::ggml_argsort_top_k(ctx, sys::ggml_add(ctx, probs, sb), used as i32);
                        let w = sys::ggml_reshape_2d(ctx, sys::ggml_get_rows(ctx, sys::ggml_reshape_3d(ctx, probs, 1, ne, n64), chosen), used, n64);
                        (chosen, sys::ggml_reshape_3d(ctx, sys::ggml_div(ctx, w, sys::ggml_sum_rows(ctx, w)), 1, used, n64))
                    } else {
                        // The router's probabilities, the top `used`, renormalized to sum to one.
                        let probs = sys::ggml_soft_max(ctx, logits);
                        let chosen = sys::ggml_argsort_top_k(ctx, probs, used as i32); // [used, n] i32
                        let w = sys::ggml_get_rows(ctx, sys::ggml_reshape_3d(ctx, probs, 1, ne, n64), chosen); // [1, used, n]
                        let w2 = sys::ggml_reshape_2d(ctx, w, used, n64);
                        (chosen, sys::ggml_reshape_3d(ctx, sys::ggml_div(ctx, w2, sys::ggml_sum_rows(ctx, w2)), 1, used, n64))
                    };
                    let (chosen, wts) = wts;
                    // Each token through its own experts: [ff, used, n], then down to [e, used, n].
                    let h3 = sys::ggml_reshape_3d(ctx, h, e, 1, n64);
                    let biased = |t: T, b: Option<T>| match b {
                        Some(b) => sys::ggml_add_id(ctx, t, b, chosen),
                        None => t,
                    };
                    let gate = biased(sys::ggml_mul_mat_id(ctx, m.gate, h3, chosen), m.gate_b);
                    let up = biased(sys::ggml_mul_mat_id(ctx, m.up, h3, chosen), m.up_b);
                    // gpt-oss's clamped SwiGLU (alpha 1.702, limit 7).
                    let act = if oai { sys::ggml_swiglu_oai(ctx, gate, up, 1.702, 7.0) } else { sys::ggml_swiglu_split(ctx, gate, up) };
                    let down = sys::ggml_mul(ctx, biased(sys::ggml_mul_mat_id(ctx, m.down, act, chosen), m.down_b), wts);
                    // Add up the experts' outputs.
                    let mut sum = sys::ggml_view_2d(ctx, down, e, n64, (*down).nb[2], 0);
                    for i in 1..used {
                        sum = sys::ggml_add(ctx, sum, sys::ggml_view_2d(ctx, down, e, n64, (*down).nb[2], i as usize * (*down).nb[1]));
                    }
                    // The shared expert, which every token runs, scaled by sigmoid(its gate).
                    if let Some([gi, g, u, d]) = m.shared {
                        let ff = sys::ggml_swiglu_split(ctx, sys::ggml_mul_mat(ctx, g, h), sys::ggml_mul_mat(ctx, u, h));
                        let gate = sys::ggml_sigmoid(ctx, sys::ggml_mul_mat(ctx, gi, h)); // [1, n]
                        sum = sys::ggml_add(ctx, sum, sys::ggml_mul(ctx, sys::ggml_mul_mat(ctx, d, ff), gate));
                    }
                    x = match inject_ffn {
                        Some(inj) => hc_add(x, sum, inj),
                        None => sys::ggml_add(ctx, x, residual(sum)),
                    };
                } else {
                    // Gate and up in one matrix (Phi-3/4-mini): SwiGLU over its two halves.
                    let ff = if w.w_gate.is_null() {
                        sys::ggml_swiglu(ctx, sys::ggml_mul_mat(ctx, w.w_up, h))
                    } else if hp.arch == "gemma3" {
                        // Gemma: GELU (tanh approximation) on the gate.
                        sys::ggml_geglu_split(ctx, sys::ggml_mul_mat(ctx, w.w_gate, h), sys::ggml_mul_mat(ctx, w.w_up, h))
                    } else {
                        sys::ggml_swiglu_split(ctx, sys::ggml_mul_mat(ctx, w.w_gate, h), sys::ggml_mul_mat(ctx, w.w_up, h))
                    };
                    let f = sys::ggml_mul_mat(ctx, w.w_down, ff);
                    let f = match w.post_ffw_norm {
                        Some(g) => sys::ggml_mul(ctx, sys::ggml_rms_norm(ctx, f, hp.rms_eps), g),
                        None => f,
                    };
                    x = match inject_ffn {
                        Some(inj) => hc_add(x, f, inj),
                        None => sys::ggml_add(ctx, x, residual(f)),
                    };
                }
                // Qwen3-VL: the picture's deepstack rows join the first layers' outputs (zero
                // rows for words).
                if let Some((_, pic)) = pic_in {
                    if (l as usize) < ds {
                        x = sys::ggml_add(ctx, x, sys::ggml_view_2d(ctx, pic, e, n64, (*pic).nb[1], (l as usize + 1) * n as usize * (*pic).nb[1]));
                    }
                }
                if trace {
                    sys::ggml_set_output(x);
                    sys::ggml_build_forward_expand(gf, x);
                    traced.push(x);
                }
            }
            let out = if tail && logits == Logits::Embed {
                // The text's vector: the output-normed states pooled (mean, first or last token),
                // EmbeddingGemma's projections, then scaled to length 1.
                let pooling = hp.embed.map(|e| e.pooling).unwrap_or(Pooling::Last);
                let e = (*x).ne[0];
                let rows = match pooling {
                    Pooling::Last if n > 1 => sys::ggml_view_2d(ctx, x, e, 1, (*x).nb[1], (n as usize - 1) * (*x).nb[1]),
                    Pooling::First if n > 1 => sys::ggml_view_2d(ctx, x, e, 1, (*x).nb[1], 0),
                    _ => x,
                };
                let h = match self.out_hc {
                    Some([down, up]) => hc_mix(rows, [self.out_norm.unwrap(), down, up], false, (*rows).ne[1]).0,
                    None => sys::ggml_mul(ctx, sys::ggml_rms_norm(ctx, rows, hp.rms_eps), self.out_norm.unwrap()),
                };
                // ggml_mean averages along a row: tokens first, then average.
                let mut v = if pooling == Pooling::Mean && n > 1 {
                    sys::ggml_reshape_2d(ctx, sys::ggml_mean(ctx, sys::ggml_cont(ctx, sys::ggml_transpose(ctx, h))), e, 1)
                } else {
                    sys::ggml_reshape_2d(ctx, sys::ggml_cont(ctx, h), e, 1)
                };
                for &w in &self.dense {
                    v = sys::ggml_mul_mat(ctx, w, v);
                }
                sys::ggml_l2_norm(ctx, v, 1e-12)
            } else if tail {
                if logits == Logits::Last && n > 1 {
                    // Just the last token's row (x is contiguous [e, n]).
                    x = sys::ggml_view_2d(ctx, x, (*x).ne[0], 1, (*x).nb[1], (n as usize - 1) * (*x).nb[1]);
                }
                let h = match self.out_hc {
                    // Qwen4: the last stream mixer is the output norm.
                    Some([down, up]) => hc_mix(x, [self.out_norm.unwrap(), down, up], false, (*x).ne[1]).0,
                    None => sys::ggml_mul(ctx, sys::ggml_rms_norm(ctx, x, hp.rms_eps), self.out_norm.unwrap()),
                };
                let l = sys::ggml_mul_mat(ctx, self.output.unwrap(), h);
                let l = if hp.scales.logit != 1.0 { sys::ggml_scale(ctx, l, 1.0 / hp.scales.logit) } else { l };
                // Gemma: cap * tanh(logits / cap).
                let cap = hp.scales.final_softcap;
                if cap > 0.0 {
                    sys::ggml_scale(ctx, sys::ggml_tanh(ctx, sys::ggml_scale(ctx, l, 1.0 / cap)), cap)
                } else {
                    l
                }
            } else {
                match ple {
                    // Pass every layer's per-layer embedding on with the hidden state.
                    Some(p) => sys::ggml_concat(ctx, x, sys::ggml_cont(ctx, p), 0),
                    None => x,
                }
            };
            sys::ggml_set_output(out);
            sys::ggml_build_forward_expand(gf, out);

            // Fail clearly instead of letting the backend log an error and return garbage.
            for i in 0..sys::ggml_graph_n_nodes(gf) {
                let node = sys::ggml_graph_node(gf, i);
                if !sys::ggml_backend_supports_op(self.backend, node) {
                    let device = crate::cstr(sys::ggml_backend_name(self.backend));
                    return Err(Error::Unsupported { device, op: crate::cstr(sys::ggml_op_desc(node)) });
                }
            }
            // A different kind of graph can have the same number of nodes as the last one: the
            // allocator would reuse a plan that does not fit it.
            let shape = (trace, pic_in.is_some());
            if shape != self.galloc_shape {
                if !sys::ggml_gallocr_reserve(self.galloc, gf) {
                    return Err(Error::Ggml("cannot allocate compute graph".into()));
                }
                self.galloc_shape = shape;
            }
            if !sys::ggml_gallocr_alloc_graph(self.galloc, gf) {
                return Err(Error::Ggml("cannot allocate compute graph".into()));
            }

            match &input {
                LlamaInput::Tokens(t) => {
                    // A picture's places read word 0 (Gemma's padding): its embedding is replaced by
                    // the picture's, and Gemma 4's per-layer table gives padding's row there.
                    let mut ids: Vec<i32> = t.iter().map(|&x| x as i32).collect();
                    if let Some((keep, _)) = &pictures {
                        for (id, k) in ids.iter_mut().zip(keep) {
                            if *k == 0.0 {
                                *id = 0;
                            }
                        }
                    }
                    sys::ggml_backend_tensor_set(in_x, ids.as_ptr().cast(), 0, ids.len() * 4);
                    if let (Some((raw_t, ids_t)), Some(raw)) = (ngram_in, &ngram_raw) {
                        sys::ggml_backend_tensor_set(raw_t, raw.as_ptr().cast(), 0, raw.len());
                        let rid: Vec<i32> = (0..(*ids_t).ne[0] as i32).collect();
                        sys::ggml_backend_tensor_set(ids_t, rid.as_ptr().cast(), 0, rid.len() * 4);
                    }
                }
                LlamaInput::Hidden(h) => sys::ggml_backend_tensor_set(in_x, h.as_ptr().cast(), 0, h.len() * 4),
            }
            if let (Some((keep_t, pic_t)), Some((keep, pic))) = (pic_in, &pictures) {
                sys::ggml_backend_tensor_set(keep_t, keep.as_ptr().cast(), 0, keep.len() * 4);
                sys::ggml_backend_tensor_set(pic_t, pic.as_ptr().cast(), 0, pic.len() * 4);
            }
            // Without attention layers these inputs are not in the graph and have no memory.
            if any_attention {
                // Multi-axis RoPE: all times, then all heights, widths, extras.
                let positions: Vec<i32> = if mrope {
                    let grids = self.layouts.get(&request).map(|l| l.grids.clone()).unwrap_or_default();
                    let at: Vec<[i32; 4]> = (pos..pos + n).map(|p| rope_pos(&grids, p)).collect();
                    (0..4).flat_map(|a| at.iter().map(move |p| p[a])).collect()
                } else {
                    (pos..pos + n).map(|p| p as i32).collect()
                };
                sys::ggml_backend_tensor_set(in_pos, positions.as_ptr().cast(), 0, positions.len() * 4);
                let rows: Vec<i64> = (pos..pos + n).map(|p| p as i64).collect();
                sys::ggml_backend_tensor_set(in_rows, rows.as_ptr().cast(), 0, rows.len() * 8);
                // Causal mask: token i (absolute position pos+i) sees cache cells 0..=pos+i.
                // Attending both ways (EmbeddingGemma, whole text at 0): every written cell.
                let both_ways = hp.embed.is_some_and(|e| e.bidirectional);
                let mut mask = vec![0f32; (n_kv * n64) as usize];
                for i in 0..n as usize {
                    let first_hidden = if both_ways { (pos + n) as usize } else { pos as usize + i + 1 };
                    for j in first_hidden..n_kv as usize {
                        mask[i * n_kv as usize + j] = f32::NEG_INFINITY;
                    }
                }
                // A picture's words see the whole picture, also past a sliding window (as Hugging
                // Face's Gemma 3). Chunks never split a picture, so all of it is in this batch.
                // `window`: only cells less than this far behind (Gemma 4's sliding layers).
                let see_pictures = |mask: &mut [f32], window: Option<u32>| {
                    for sp in &spans {
                        for i in 0..n as usize {
                            let p = pos + i as u32;
                            if sp.contains(&p) {
                                for j in sp.start..sp.end.min(n_kv as u32) {
                                    if window.is_none_or(|w| j + w > p) {
                                        mask[i * n_kv as usize + j as usize] = 0.0;
                                    }
                                }
                            }
                        }
                    }
                };
                let pa = hp.picture_attention();
                if pa == PictureAttention::BothWays {
                    see_pictures(&mut mask, None);
                }
                // Each mask is a graph input only when a layer that uses it runs (a stage of only
                // sliding-window layers has no full mask).
                if any_full {
                    sys::ggml_backend_tensor_set(in_mask, mask.as_ptr().cast(), 0, mask.len() * 4);
                }
                if any_sliding {
                    // Also hidden: positions `swa_window` or more behind (both ways: more than
                    // half the window away on either side).
                    let wnd = hp.scales.swa_window as usize;
                    for i in 0..n as usize {
                        let p = pos as usize + i;
                        for j in 0..n_kv as usize {
                            let far = if both_ways { p.abs_diff(j) > wnd / 2 } else { j + wnd < p + 1 };
                            if far {
                                mask[i * n_kv as usize + j] = f32::NEG_INFINITY;
                            }
                        }
                    }
                    match pa {
                        PictureAttention::BothWays => see_pictures(&mut mask, None),
                        PictureAttention::BothWaysSliding => see_pictures(&mut mask, Some(wnd as u32)),
                        PictureAttention::Causal => {}
                    }
                    sys::ggml_backend_tensor_set(in_mask_swa, mask.as_ptr().cast(), 0, mask.len() * 4);
                }
            }

            let st = sys::ggml_backend_graph_compute(self.backend, gf);
            if !matches!(st, sys::ggml_status::GGML_STATUS_SUCCESS) {
                return Err(Error::Ggml(format!("graph compute failed: {st:?}")));
            }

            let read = |t: T| {
                let mut v = vec![0f32; sys::ggml_nbytes(t) / 4];
                sys::ggml_backend_tensor_get(t, v.as_mut_ptr().cast(), 0, v.len() * 4);
                v
            };
            let result = read(out);
            let traced: Vec<Vec<f32>> = traced.into_iter().map(read).collect();
            self.caches.get_mut(&request).unwrap().n_past = pos + n;
            let out = if !tail {
                LlamaOutput::Hidden(result)
            } else if logits == Logits::Embed {
                LlamaOutput::Embedding(result)
            } else {
                LlamaOutput::Logits(result)
            };
            Ok((out, traced))
        }
    }
}
