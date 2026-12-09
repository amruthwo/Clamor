#!/usr/bin/env python3
"""Write a tiny random-weight Llama-architecture GGUF (f32) for engine tests.

Usage: gen_tiny_llama.py OUT.gguf [--layers 4] [--seed 0] [--tied] [--bytes-vocab] [--arch qwen2|qwen3|qwen35] [--rope-freqs]
--arch qwen35 (Qwen3.5/3.8): three of every four layers are gated delta nets (a short convolution and
a fixed-size recurrent state instead of attention); every fourth is attention with a sigmoid output
gate, Q/K norms and RoPE on part of each head. One extra MTP (draft) block is appended, as in the real
files, and must not be run.
--tied omits output.weight, so lm_head reuses token_embd.weight (as many small models do).
Weights are in ggml convention (RoPE on adjacent pairs), so ref_forward.py and the
Rust graph must agree on exactly this definition.
"""
import argparse
import numpy as np
import gguf

p = argparse.ArgumentParser()
p.add_argument("out")
p.add_argument("--layers", type=int, default=4)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--tied", action="store_true", help="omit output.weight (lm_head tied to token_embd)")
p.add_argument("--arch", choices=["llama", "qwen2", "qwen3", "qwen35", "qwen3moe", "qwen35moe", "smollm3", "granite", "phi3", "gpt-oss", "gemma3", "gemma4", "hunyuan-dense", "lfm2", "lfm2moe", "qwen4exp", "qwen3vl"], default="llama",
               help="qwen2: q/k/v biases and NEOX RoPE (as Qwen2/2.5); qwen3: per-head RMS norm on q and k, "
                    "NEOX RoPE, and a head size that is not embedding / heads (as Qwen3)")
p.add_argument("--moe", action="store_true", help="gemma4: the 26B-A4B's shape (experts beside the dense block, fused gate/up, head counts per layer, full layers without v) instead of E2B's (per-layer embeddings, shared KV caches)")
p.add_argument("--separate", action="store_true", help="qwen35: write attn_qkv + attn_gate and ssm_beta + ssm_alpha (as the 4B and larger files) instead of the fused attn_qkv_gate and ssm_beta_alpha")
p.add_argument("--rope-freqs", action="store_true", help="add a rope_freqs.weight tensor (Llama 3 RoPE scaling)")
p.add_argument("--ctx", type=int, default=64, help="context_length to declare (the weights do not depend on it)")
p.add_argument("--alignment", type=int, default=0, help="GGUF data alignment (default: the format's 32)")
p.add_argument("--q8", action="store_true", help="store the 2-D weights as Q8_0 (as most real GGUFs are quantized)")
p.add_argument("--bytes-vocab", action="store_true",
               help="add a byte-level BPE tokenizer: the 256 byte tokens + ChatML specials, no merges (vocab 259)")
p.add_argument("--embed", action="store_true", help="an embedding model: qwen3 -> last-token pooling (as Qwen3-Embedding), gemma3 -> gemma-embedding (EmbeddingGemma: both ways, mean pooling, dense_2/dense_3); no output.weight")
p.add_argument("--image-tokens", action="store_true",
               help="with --bytes-vocab: also the picture tokens (vocab 262): Gemma 3's <start_of_image>, <end_of_image>, <image_soft_token>; qwen3vl's and qwen35's <|vision_start|>, <|vision_end|>, <|image_pad|>; gemma4's <|image>, <image|>, <|image|>")
p.add_argument("--template", help="a file holding a chat template to store as tokenizer.chat_template")
a = p.parse_args()
assert not a.embed or a.arch in ("qwen3", "gemma3"), "--embed is for qwen3 or gemma3"
ARCH = "gemma-embedding" if a.embed and a.arch == "gemma3" else a.arch

def add_template(wr):
    if a.template:
        wr.add_chat_template(open(a.template).read())

E, H, HKV, FF, V, CTX = 64, 4, 2, 128, 128, a.ctx
if a.bytes_vocab:
    V = 262 if a.image_tokens else 259
HD = E // H
if a.arch in ("qwen3", "qwen3moe", "qwen3vl", "gemma3", "hunyuan-dense"):
    HD = 24  # q is H * HD = 96 wide while the embedding is 64: the head size is stated, not derived
# qwen35: attention heads of 32 with 8 rotated dims; delta nets with 2 key heads and 4 value heads of
# 16 (each key head serves value heads h with h % 2 == its index), convolution over 4 tokens.
Q35 = a.arch in ("qwen35", "qwen35moe")
ROT = HD
if Q35:
    HD, ROT = 32, 8
    SS, NG, NV, KCONV = 16, 2, 4, 4
    KD, VD = SS * NG, SS * NV
INTERVAL = 4
if a.arch == "phi3":
    ROT = 12  # Phi-4-mini rotates 3/4 of each head
# qwen3moe (Qwen3-30B-A3B, Qwen3-Coder-30B-A3B): Qwen3's attention; the feed-forward block is 8
# experts of width 32, of which a router picks 2 per token.
NEXP, NUSED, FFE = 8, 2, 32
rng = np.random.default_rng(a.seed)

def w(*shape, scale=None):
    scale = scale or (1.0 / np.sqrt(shape[-1]))
    return (rng.standard_normal(shape) * scale).astype(np.float32)

def add_bytes_vocab(wr):
    """A byte-level BPE tokenizer: GPT-2's byte alphabet, in byte order, then the ChatML control
    tokens (vocab 259), no merges."""
    printable = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    enc, n = {}, 0
    for b in range(256):
        if b in printable:
            enc[b] = chr(b)
        else:
            n += 1
            enc[b] = chr(255 + n)
    tokens = [enc[b] for b in range(256)] + ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    if a.image_tokens:
        tokens += {"qwen3vl": ["<|vision_start|>", "<|vision_end|>", "<|image_pad|>"], "qwen35": ["<|vision_start|>", "<|vision_end|>", "<|image_pad|>"],
                   "gemma4": ["<|image>", "<image|>", "<|image|>"]}.get(a.arch, ["<start_of_image>", "<end_of_image>", "<image_soft_token>"])
    wr.add_tokenizer_model("gpt2")
    wr.add_tokenizer_pre("gpt2")
    wr.add_token_list(tokens)
    wr.add_token_types([1] * 256 + [3] * (len(tokens) - 256))
    wr.add_token_merges([])
    wr.add_bos_token_id(256)
    wr.add_eos_token_id(258)

def gemma4(a):
    """Gemma 4. Layers slide in a pattern (here 2 of every 3, window 3) with heads of 16, all
    rotated with base 10000; full layers have heads of 32 with base 1e6 and frequency factors
    (half the pairs barely turn: Gemma 4's "proportional" RoPE). q, k and v are RMS-normed per
    head (v without a weight), scores are not scaled, every block's output is normed before it is
    added, and each layer's output is scaled. Default (E2B/E4B): the last 2 layers read the caches
    of the last earlier layer of their kind; a per-layer embedding (8 wide) is added to every
    layer; widths differ per layer. --moe (26B-A4B): 8 experts (2 used) beside the dense block,
    KV heads per layer, and full layers without v (v is k's projection)."""
    L, E, H, V, PD, HS, HF = a.layers, 64, 4, (262 if a.image_tokens else 259) if a.bytes_vocab else 128, 8, 16, 32
    sliding = [i % 3 < 2 for i in range(L)]
    kvh = [2 if s else 1 for s in sliding] if a.moe else [2] * L
    ff = [96] * L if a.moe else [128 if i < L // 2 else 192 for i in range(L)]
    wr = gguf.GGUFWriter(a.out, "gemma4")
    wr.add_name("clamor-tiny-gemma4")
    P = "gemma4."
    wr.add_context_length(a.ctx)
    wr.add_embedding_length(E)
    wr.add_block_count(L)
    wr.add_array(P + "feed_forward_length", ff)
    wr.add_head_count(H)
    wr.add_array(P + "attention.head_count_kv", kvh)
    wr.add_layer_norm_rms_eps(1e-6)
    wr.add_rope_freq_base(1e6)
    wr.add_float32(P + "rope.freq_base_swa", 10000.0)
    wr.add_key_length(HF)
    wr.add_value_length(HF)
    wr.add_uint32(P + "attention.key_length_swa", HS)
    wr.add_uint32(P + "attention.value_length_swa", HS)
    wr.add_rope_dimension_count(HF)
    wr.add_uint32(P + "rope.dimension_count_swa", HS)
    wr.add_uint32(P + "attention.sliding_window", 3)
    wr.add_array(P + "attention.sliding_window_pattern", sliding)
    wr.add_float32(P + "final_logit_softcapping", 30.0)
    wr.add_uint32(P + "attention.shared_kv_layers", 0 if a.moe else 2)
    wr.add_uint32(P + "embedding_length_per_layer_input", 0 if a.moe else PD)
    if a.moe:
        wr.add_uint32(P + "expert_count", 8)
        wr.add_uint32(P + "expert_used_count", 2)
        wr.add_uint32(P + "expert_feed_forward_length", 32)
    wr.add_vocab_size(V)
    if a.bytes_vocab:
        add_bytes_vocab(wr)
    norm = lambda n: (1 + 0.1 * rng.standard_normal(n)).astype(np.float32)
    wr.add_tensor("token_embd.weight", w(V, E, scale=0.5))
    if not a.moe:
        wr.add_tensor("per_layer_token_embd.weight", w(V, PD * L, scale=0.5))
        wr.add_tensor("per_layer_model_proj.weight", w(PD * L, E))
        wr.add_tensor("per_layer_proj_norm.weight", norm(PD))
    shared_from = L if a.moe else L - 2
    for i in range(L):
        hd = HS if sliding[i] else HF
        b = f"blk.{i}."
        wr.add_tensor(b + "attn_norm.weight", norm(E))
        wr.add_tensor(b + "attn_q.weight", w(H * hd, E))
        wr.add_tensor(b + "attn_q_norm.weight", norm(hd))
        if i < shared_from:
            wr.add_tensor(b + "attn_k.weight", w(kvh[i] * hd, E))
            wr.add_tensor(b + "attn_k_norm.weight", norm(hd))
            if not (a.moe and not sliding[i]):
                wr.add_tensor(b + "attn_v.weight", w(kvh[i] * hd, E))
        wr.add_tensor(b + "attn_output.weight", w(E, H * hd))
        wr.add_tensor(b + "post_attention_norm.weight", norm(E))
        wr.add_tensor(b + "ffn_norm.weight", norm(E))
        wr.add_tensor(b + "ffn_gate.weight", w(ff[i], E))
        wr.add_tensor(b + "ffn_up.weight", w(ff[i], E))
        wr.add_tensor(b + "ffn_down.weight", w(E, ff[i]))
        wr.add_tensor(b + "post_ffw_norm.weight", norm(E))
        wr.add_tensor(b + "layer_output_scale.weight", np.array([0.6 + 0.1 * i], dtype=np.float32))
        if a.moe:
            wr.add_tensor(b + "ffn_gate_inp.weight", w(8, E, scale=1.0))
            wr.add_tensor(b + "ffn_gate_inp.scale", norm(E))
            wr.add_tensor(b + "ffn_gate_up_exps.weight", w(8, 64, E))
            wr.add_tensor(b + "ffn_down_exps.weight", w(8, E, 32))
            wr.add_tensor(b + "ffn_down_exps.scale", norm(8))
            for n in ("pre_ffw_norm_2", "post_ffw_norm_1", "post_ffw_norm_2"):
                wr.add_tensor(b + n + ".weight", norm(E))
        else:
            wr.add_tensor(b + "inp_gate.weight", w(PD, E))
            wr.add_tensor(b + "proj.weight", w(E, PD))
            wr.add_tensor(b + "post_norm.weight", norm(E))
    # Full layers' frequency factors: the low half of the pairs turn very slowly.
    wr.add_tensor("rope_freqs.weight", np.array([1.0] * (HF // 4) + [1e4] * (HF // 4), dtype=np.float32))
    wr.add_tensor("output_norm.weight", norm(E))
    add_template(wr)
    wr.write_header_to_file()
    wr.write_kv_data_to_file()
    wr.write_tensors_to_file()
    wr.close()
    print(f"wrote {a.out}")

def lfm2(a):
    """LFM2 (LiquidAI): short convolutions where a layer has no KV heads, attention (q/k norms,
    NEOX RoPE) elsewhere; lfm2moe: dense blocks first, then experts chosen by sigmoid + bias.
    Final norm named token_embd_norm; lm_head tied, as the real files."""
    wr = gguf.GGUFWriter(a.out, a.arch)
    hd = E // H
    kv = [0, 0, HKV, 0, HKV, 0][: a.layers] + [0] * max(0, a.layers - 6)
    ones = lambda n: (1 + 0.1 * rng.standard_normal(n)).astype(np.float32)
    wr.add_name("clamor-tiny-lfm2")
    wr.add_context_length(CTX)
    wr.add_embedding_length(E)
    wr.add_block_count(a.layers)
    wr.add_feed_forward_length(FF)
    wr.add_head_count(H)
    wr.add_head_count_kv(kv)
    wr.add_layer_norm_rms_eps(1e-5)
    wr.add_rope_freq_base(10000.0)
    wr.add_uint32(f"{a.arch}.shortconv.l_cache", 3)
    moe = a.arch == "lfm2moe"
    if moe:
        wr.add_uint32("lfm2moe.expert_count", NEXP)
        wr.add_uint32("lfm2moe.expert_used_count", NUSED)
        wr.add_uint32("lfm2moe.expert_feed_forward_length", FFE)
        wr.add_uint32("lfm2moe.leading_dense_block_count", 2)
        wr.add_uint32("lfm2moe.expert_gating_func", 2)
    wr.add_vocab_size(V)
    if a.bytes_vocab:
        add_bytes_vocab(wr)
    wr.add_tensor("token_embd.weight", w(V, E, scale=0.5))
    for i in range(a.layers):
        wr.add_tensor(f"blk.{i}.attn_norm.weight", ones(E))
        if kv[i] == 0:
            wr.add_tensor(f"blk.{i}.shortconv.in_proj.weight", w(3 * E, E))
            wr.add_tensor(f"blk.{i}.shortconv.conv.weight", w(E, 3, scale=0.8))
            wr.add_tensor(f"blk.{i}.shortconv.out_proj.weight", w(E, E))
        else:
            wr.add_tensor(f"blk.{i}.attn_q.weight", w(H * hd, E))
            wr.add_tensor(f"blk.{i}.attn_k.weight", w(kv[i] * hd, E))
            wr.add_tensor(f"blk.{i}.attn_v.weight", w(kv[i] * hd, E))
            wr.add_tensor(f"blk.{i}.attn_output.weight", w(E, H * hd))
            wr.add_tensor(f"blk.{i}.attn_q_norm.weight", (1 + 0.2 * rng.standard_normal(hd)).astype(np.float32))
            wr.add_tensor(f"blk.{i}.attn_k_norm.weight", (1 + 0.2 * rng.standard_normal(hd)).astype(np.float32))
        wr.add_tensor(f"blk.{i}.ffn_norm.weight", ones(E))
        if moe and i >= 2:
            wr.add_tensor(f"blk.{i}.ffn_gate_inp.weight", w(NEXP, E, scale=1.0))
            wr.add_tensor(f"blk.{i}.exp_probs_b.bias", (0.5 * rng.standard_normal(NEXP)).astype(np.float32))
            wr.add_tensor(f"blk.{i}.ffn_gate_exps.weight", w(NEXP, FFE, E))
            wr.add_tensor(f"blk.{i}.ffn_up_exps.weight", w(NEXP, FFE, E))
            wr.add_tensor(f"blk.{i}.ffn_down_exps.weight", w(NEXP, E, FFE))
        else:
            wr.add_tensor(f"blk.{i}.ffn_gate.weight", w(FF, E))
            wr.add_tensor(f"blk.{i}.ffn_up.weight", w(FF, E))
            wr.add_tensor(f"blk.{i}.ffn_down.weight", w(E, FF))
    wr.add_tensor("token_embd_norm.weight", ones(E))
    add_template(wr)
    wr.write_header_to_file()
    wr.write_kv_data_to_file()
    wr.write_tensors_to_file()
    wr.close()
    print(f"wrote {a.out}")

def qwen4(a):
    """Qwen4 (qwen4exp), small: 4 parallel residual streams mixed by rank-8 gates (no layer
    norms), Qwen3.5's delta nets (sigmoid output gate) and gated attention (every 4th layer),
    experts + a shared expert, and an n-gram hash embedding at layer 1 (2- and 3-grams, 2 table rows
    each, of 32 values; a dilated convolution). --q8 stores the n-gram table as Q8_0."""
    wr = gguf.GGUFWriter(a.out, "qwen4exp")
    HC, RANK, HD4, ROT4 = 4, 8, 32, 8
    SW = HC * E
    SS4, NG4, NV4, KC4 = 16, 2, 4, 4
    KD4, VD4 = SS4 * NG4, SS4 * NV4
    NGRAM, PER, PDIM, PKERN, EOS = 3, 2, 32, 4, 2
    vocabs = [97, 89, 83, 79]
    offsets = [0, 97, 186, 269]
    mults = [23703573157769, 20109073645365, 8052911324071]
    ones = lambda n: (1 + 0.1 * rng.standard_normal(n)).astype(np.float32)
    U64 = gguf.GGUFValueType.UINT64
    wr.add_name("clamor-tiny-qwen4")
    wr.add_context_length(CTX)
    wr.add_embedding_length(E)
    wr.add_block_count(a.layers)
    wr.add_head_count(H)
    wr.add_head_count_kv(HKV)
    wr.add_key_length(HD4)
    wr.add_value_length(HD4)
    wr.add_layer_norm_rms_eps(1e-6)
    wr.add_rope_dimension_count(ROT4)
    wr.add_rope_freq_base(10000.0)
    # As real files have them (llama.cpp requires them): interleaved-MRoPE sections (for text all
    # positions are equal, so plain NEOX RoPE), and the sparse-attention indexer's sizes (its
    # tensors are left out, as Clamor does not run it; attention is exact up to 2048 positions).
    wr.add_array("qwen4exp.rope.dimension_sections", [2, 1, 1, 0])
    for k, v in (("head_count", 1), ("key_length", 16), ("top_k", 64)):
        wr.add_uint32(f"qwen4exp.attention.indexer.{k}", v)
    wr.add_uint32("qwen4exp.expert_count", NEXP)
    wr.add_uint32("qwen4exp.expert_used_count", NUSED)
    wr.add_uint32("qwen4exp.expert_feed_forward_length", FFE)
    wr.add_uint32("qwen4exp.expert_shared_feed_forward_length", FFE)
    for k, v in (("ssm.conv_kernel", KC4), ("ssm.state_size", SS4), ("ssm.group_count", NG4), ("ssm.time_step_rank", NV4), ("ssm.inner_size", VD4), ("full_attention_interval", 4),
                 ("hyper_connection.count", HC), ("hyper_connection.low_rank", RANK), ("ple.ngram_size", NGRAM), ("ple.heads_per_ngram", PER), ("ple.conv_kernel", PKERN), ("ple.eos_token_id", EOS), ("embedding_length_per_layer_input", PDIM)):
        wr.add_uint32(f"qwen4exp.{k}", v)
    wr.add_array("qwen4exp.ple.layers", [1])
    wr.add_key_value("qwen4exp.ple.layer_multipliers", mults, gguf.GGUFValueType.ARRAY, sub_type=U64)
    wr.add_key_value("qwen4exp.ple.head_offsets", offsets, gguf.GGUFValueType.ARRAY, sub_type=U64)
    wr.add_key_value("qwen4exp.ple.head_vocab_sizes", vocabs, gguf.GGUFValueType.ARRAY, sub_type=U64)
    wr.add_vocab_size(V)
    if a.bytes_vocab:
        add_bytes_vocab(wr)
    def put(name, x):
        if a.q8 and name == "per_layer_token_embd.weight":
            wr.add_tensor(name, gguf.quants.quantize(x, gguf.GGMLQuantizationType.Q8_0), raw_dtype=gguf.GGMLQuantizationType.Q8_0)
        else:
            wr.add_tensor(name, x)
    put("token_embd.weight", w(V, E, scale=0.5))
    put("per_layer_token_embd.weight", w(sum(vocabs) + 3, PDIM, scale=1.0))
    for i in range(a.layers):
        for m in ("attn", "ffn"):
            put(f"blk.{i}.hc_{m}_norm.weight", ones(SW))
            put(f"blk.{i}.hc_{m}_down_inject.weight", w(RANK + HC, SW, scale=2.0 / np.sqrt(SW)))
            put(f"blk.{i}.hc_{m}_up.weight", w(SW, RANK, scale=1.0))
        if (i + 1) % 4 != 0:
            put(f"blk.{i}.attn_qkv_gate.weight", w(2 * KD4 + 2 * VD4, E))
            put(f"blk.{i}.ssm_beta_alpha.weight", w(2 * NV4, E))
            put(f"blk.{i}.ssm_conv1d.weight", w(2 * KD4 + VD4, KC4, scale=0.5))
            put(f"blk.{i}.ssm_dt.bias", (0.5 * rng.standard_normal(NV4)).astype(np.float32))
            put(f"blk.{i}.ssm_a", (-np.exp(0.3 * rng.standard_normal(NV4))).astype(np.float32))
            put(f"blk.{i}.ssm_norm.weight", ones(SS4))
            put(f"blk.{i}.ssm_out.weight", w(E, VD4))
        else:
            put(f"blk.{i}.attn_q.weight", w(2 * H * HD4, E))
            put(f"blk.{i}.attn_k.weight", w(HKV * HD4, E))
            put(f"blk.{i}.attn_v.weight", w(HKV * HD4, E))
            put(f"blk.{i}.attn_output.weight", w(E, H * HD4))
            put(f"blk.{i}.attn_q_norm.weight", (1 + 0.2 * rng.standard_normal(HD4)).astype(np.float32))
            put(f"blk.{i}.attn_k_norm.weight", (1 + 0.2 * rng.standard_normal(HD4)).astype(np.float32))
        if i == 1:
            put(f"blk.{i}.ple_key.weight", w(SW, PER * (NGRAM - 1) * PDIM))
            put(f"blk.{i}.ple_value.weight", w(E, PER * (NGRAM - 1) * PDIM))
            for nm in ("key", "query", "conv"):
                put(f"blk.{i}.ple_norm_{nm}.weight", ones(SW))
            put(f"blk.{i}.ple_conv1d.weight", w(SW, PKERN, scale=0.6).astype(np.float16))
        put(f"blk.{i}.ffn_gate_inp.weight", w(NEXP, E, scale=1.0))
        put(f"blk.{i}.ffn_gate_exps.weight", w(NEXP, FFE, E))
        put(f"blk.{i}.ffn_up_exps.weight", w(NEXP, FFE, E))
        put(f"blk.{i}.ffn_down_exps.weight", w(NEXP, E, FFE))
        put(f"blk.{i}.ffn_gate_inp_shexp.weight", w(E))
        put(f"blk.{i}.ffn_gate_shexp.weight", w(FFE, E))
        put(f"blk.{i}.ffn_up_shexp.weight", w(FFE, E))
        put(f"blk.{i}.ffn_down_shexp.weight", w(E, FFE))
    put("output_hc_norm.weight", ones(SW))
    put("output_hc_down.weight", w(RANK, SW, scale=2.0 / np.sqrt(SW)))
    put("output_hc_up.weight", w(SW, RANK, scale=1.0))
    # Large logits: the streams' mean is small, and near-ties would make greedy text depend on
    # the 16-bit rounding of activations on the network (the e2e test compares greedy text).
    put("output.weight", w(V, E, scale=3.0))
    add_template(wr)
    wr.write_header_to_file()
    wr.write_kv_data_to_file()
    wr.write_tensors_to_file()
    wr.close()
    print(f"wrote {a.out}")

if a.arch == "qwen4exp":
    qwen4(a)
    raise SystemExit
if a.arch in ("lfm2", "lfm2moe"):
    lfm2(a)
    raise SystemExit
if a.arch == "gemma4":
    gemma4(a)
    raise SystemExit
wr = gguf.GGUFWriter(a.out, ARCH)
if a.alignment:
    wr.add_custom_alignment(a.alignment)
_add = wr.add_tensor
def add_tensor(name, x):
    """2-D weights optionally as Q8_0 (34 bytes per 32 values, so sizes need padding)."""
    if a.q8 and x.ndim == 2 and x.shape[-1] % 32 == 0:
        q = gguf.quants.quantize(x, gguf.GGMLQuantizationType.Q8_0)
        _add(name, q, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    else:
        _add(name, x)
wr.add_tensor = add_tensor
wr.add_name("clamor-tiny-llama")
wr.add_context_length(CTX)
wr.add_embedding_length(E)
wr.add_block_count(a.layers + (1 if Q35 else 0))
if a.arch != "qwen35moe":  # as the real Qwen3.6 files: experts only, no dense width
    wr.add_feed_forward_length(FF)
wr.add_head_count(H)
wr.add_head_count_kv(HKV)
wr.add_layer_norm_rms_eps(1e-5)
wr.add_rope_dimension_count(ROT)
if Q35:
    wr.add_key_length(HD)
    wr.add_value_length(HD)
    wr.add_uint32(f"{a.arch}.ssm.conv_kernel", KCONV)
    wr.add_uint32(f"{a.arch}.ssm.state_size", SS)
    wr.add_uint32(f"{a.arch}.ssm.group_count", NG)
    wr.add_uint32(f"{a.arch}.ssm.time_step_rank", NV)
    wr.add_uint32(f"{a.arch}.ssm.inner_size", VD)
    wr.add_uint32(f"{a.arch}.full_attention_interval", INTERVAL)
    # Multi-axis RoPE as Qwen3.5's [11, 11, 10]: the 4 rotated pairs over time, height, width
    # (text has the same position on each, so this changes nothing without pictures).
    wr.add_array(f"{a.arch}.rope.dimension_sections", [2, 1, 1, 0])
    wr.add_uint32(f"{a.arch}.nextn_predict_layers", 1)
if a.arch == "gpt-oss":
    # YaRN over 4096 tokens (factor 32), and a sliding window of 3 on even layers (the real one
    # is 128: 3 lets a 6-word prompt reach past it).
    wr.add_string("gpt-oss.rope.scaling.type", "yarn")
    wr.add_float32("gpt-oss.rope.scaling.factor", 32.0)
    wr.add_uint32("gpt-oss.rope.scaling.original_context_length", 4096)
    wr.add_uint32("gpt-oss.attention.sliding_window", 3)
    wr.add_key_length(HD)
    wr.add_value_length(HD)
if a.arch == "phi3":
    # LongRoPE: short factors up to 4096 tokens (the tests stay below), long ones beyond.
    wr.add_float32("phi3.rope.scaling.attn_factor", 1.19)
    wr.add_uint32("phi3.rope.scaling.original_context_length", 4096)
if a.arch == "hunyuan-dense":
    # Hunyuan's NTK "alpha" (the base becomes 10000 * 3^(24/22)).
    wr.add_float32("hunyuan-dense.rope.scaling.alpha", 3.0)
if a.arch == "granite":
    # Granite's multipliers, at values that change the result (the real 4.2-8B: attention 1/128, others 1).
    wr.add_float32("granite.attention.scale", 0.05)
    wr.add_float32("granite.embedding_scale", 1.7)
    wr.add_float32("granite.residual_scale", 0.6)
    wr.add_float32("granite.logit_scale", 2.5)
if a.arch in ("qwen3moe", "qwen35moe", "gpt-oss"):
    wr.add_uint32(f"{a.arch}.expert_count", NEXP)
    wr.add_uint32(f"{a.arch}.expert_used_count", NUSED)
    wr.add_uint32(f"{a.arch}.expert_feed_forward_length", FFE)
if a.arch == "qwen35moe":
    # Qwen3.6-35B-A3B also has a shared expert every token runs, scaled by sigmoid(its gate).
    wr.add_uint32("qwen35moe.expert_shared_feed_forward_length", FFE)
if a.arch in ("qwen3", "qwen3moe", "qwen3vl", "gemma3", "hunyuan-dense"):
    wr.add_key_length(HD)
    wr.add_value_length(HD)
wr.add_rope_freq_base(1e6 if a.arch == "gemma3" else 10000.0)
if a.arch == "qwen3vl":
    # Qwen3-VL: 12 rotated pairs, interleaved over time, height and width (4 each); the picture
    # rows' two deepstack parts join the first two layers' outputs.
    wr.add_array("qwen3vl.rope.dimension_sections", [4, 4, 4, 0])
    wr.add_uint32("qwen3vl.n_deepstack_layers", 2)
if a.arch == "gemma3":
    # Five of every six layers slide (window 3 here; 1024 in the 4B), with RoPE base 10000; the
    # others use the base above, scaled linearly by 1/8. Final logits soft-capped at 30.
    wr.add_uint32(f"{ARCH}.attention.sliding_window", 3)
    if not a.embed:  # EmbeddingGemma has neither
        wr.add_string("gemma3.rope.scaling.type", "linear")
        wr.add_float32("gemma3.rope.scaling.factor", 8.0)
        wr.add_float32("gemma3.final_logit_softcapping", 30.0)
if a.embed:
    # llama.cpp's pooling_type: 1 mean, 3 last token.
    wr.add_uint32(f"{ARCH}.pooling_type", 1 if a.arch == "gemma3" else 3)
if a.arch != "qwen35moe":  # the real Qwen3.6 files leave it out too
    wr.add_vocab_size(V)
if a.bytes_vocab:
    add_bytes_vocab(wr)
    if a.embed:
        # As the real files: an end token after each text (EmbeddingGemma: a start token too).
        wr.add_add_bos_token(a.arch == "gemma3")
        wr.add_add_eos_token(True)

wr.add_tensor("token_embd.weight", w(V, E, scale=0.5))
def qwen35_block(i, attention):
    norm = lambda n: (1 + 0.1 * rng.standard_normal(n)).astype(np.float32)
    wr.add_tensor(f"blk.{i}.attn_norm.weight", norm(E))
    if attention:
        # q and its output gate interleaved per head: [q_h (HD), gate_h (HD)] for each head h.
        wr.add_tensor(f"blk.{i}.attn_q.weight", w(H * HD * 2, E))
        wr.add_tensor(f"blk.{i}.attn_k.weight", w(HKV * HD, E))
        wr.add_tensor(f"blk.{i}.attn_v.weight", w(HKV * HD, E))
        wr.add_tensor(f"blk.{i}.attn_q_norm.weight", (1 + 0.2 * rng.standard_normal(HD)).astype(np.float32))
        wr.add_tensor(f"blk.{i}.attn_k_norm.weight", (1 + 0.2 * rng.standard_normal(HD)).astype(np.float32))
        wr.add_tensor(f"blk.{i}.attn_output.weight", w(E, H * HD))
    else:
        # Rows: q (KD), k (KD), v (VD), then the output gate z (VD).
        qkvz = w(2 * KD + 2 * VD, E)
        # Rows: beta (NV), then alpha (NV).
        ba = w(2 * NV, E)
        if a.separate:
            wr.add_tensor(f"blk.{i}.attn_qkv.weight", np.ascontiguousarray(qkvz[: 2 * KD + VD]))
            wr.add_tensor(f"blk.{i}.attn_gate.weight", np.ascontiguousarray(qkvz[2 * KD + VD :]))
            wr.add_tensor(f"blk.{i}.ssm_beta.weight", np.ascontiguousarray(ba[:NV]))
            wr.add_tensor(f"blk.{i}.ssm_alpha.weight", np.ascontiguousarray(ba[NV:]))
        else:
            wr.add_tensor(f"blk.{i}.attn_qkv_gate.weight", qkvz)
            wr.add_tensor(f"blk.{i}.ssm_beta_alpha.weight", ba)
        wr.add_tensor(f"blk.{i}.ssm_conv1d.weight", w(2 * KD + VD, KCONV, scale=0.5))
        wr.add_tensor(f"blk.{i}.ssm_dt.bias", (0.5 * rng.standard_normal(NV)).astype(np.float32))
        # -exp(A_log): negative, so the state decays.
        wr.add_tensor(f"blk.{i}.ssm_a", (-np.exp(0.5 * rng.standard_normal(NV))).astype(np.float32))
        wr.add_tensor(f"blk.{i}.ssm_norm.weight", norm(SS))
        wr.add_tensor(f"blk.{i}.ssm_out.weight", w(E, VD))
    wr.add_tensor(f"blk.{i}.post_attention_norm.weight", norm(E))
    if a.arch == "qwen35moe":
        wr.add_tensor(f"blk.{i}.ffn_gate_inp.weight", w(NEXP, E, scale=1.0))
        wr.add_tensor(f"blk.{i}.ffn_gate_exps.weight", w(NEXP, FFE, E))
        wr.add_tensor(f"blk.{i}.ffn_up_exps.weight", w(NEXP, FFE, E))
        wr.add_tensor(f"blk.{i}.ffn_down_exps.weight", w(NEXP, E, FFE))
        wr.add_tensor(f"blk.{i}.ffn_gate_inp_shexp.weight", (0.5 * rng.standard_normal(E)).astype(np.float32))
        wr.add_tensor(f"blk.{i}.ffn_gate_shexp.weight", w(FFE, E))
        wr.add_tensor(f"blk.{i}.ffn_up_shexp.weight", w(FFE, E))
        wr.add_tensor(f"blk.{i}.ffn_down_shexp.weight", w(E, FFE))
        return
    wr.add_tensor(f"blk.{i}.ffn_gate.weight", w(FF, E))
    wr.add_tensor(f"blk.{i}.ffn_up.weight", w(FF, E))
    wr.add_tensor(f"blk.{i}.ffn_down.weight", w(E, FF))

for i in range(a.layers if Q35 else 0):
    qwen35_block(i, (i + 1) % INTERVAL == 0)
if Q35:
    # The MTP draft block (not part of the model's forward pass).
    qwen35_block(a.layers, True)
    wr.add_tensor(f"blk.{a.layers}.nextn.eh_proj.weight", w(E, 2 * E))
    wr.add_tensor(f"blk.{a.layers}.nextn.enorm.weight", np.ones(E, dtype=np.float32))
    wr.add_tensor(f"blk.{a.layers}.nextn.hnorm.weight", np.ones(E, dtype=np.float32))
for i in range(a.layers if a.arch == "phi3" else 0):
    # Phi-3/4-mini: q, k, v in one matrix; the feed-forward's gate and up in one (gate first).
    wr.add_tensor(f"blk.{i}.attn_norm.weight", (1 + 0.1 * rng.standard_normal(E)).astype(np.float32))
    wr.add_tensor(f"blk.{i}.attn_qkv.weight", w(H * HD + 2 * HKV * HD, E))
    wr.add_tensor(f"blk.{i}.attn_output.weight", w(E, H * HD))
    wr.add_tensor(f"blk.{i}.ffn_norm.weight", (1 + 0.1 * rng.standard_normal(E)).astype(np.float32))
    wr.add_tensor(f"blk.{i}.ffn_up.weight", w(2 * FF, E))
    wr.add_tensor(f"blk.{i}.ffn_down.weight", w(E, FF))
if a.arch == "phi3":
    wr.add_tensor("rope_factors_short.weight", np.linspace(1.0, 1.5, ROT // 2).astype(np.float32))
    wr.add_tensor("rope_factors_long.weight", np.linspace(1.0, 20.0, ROT // 2).astype(np.float32))
for i in range(0 if Q35 or a.arch == "phi3" else a.layers):
    wr.add_tensor(f"blk.{i}.attn_norm.weight", (1 + 0.1 * rng.standard_normal(E)).astype(np.float32))
    wr.add_tensor(f"blk.{i}.attn_q.weight", w(H * HD, E))
    wr.add_tensor(f"blk.{i}.attn_k.weight", w(HKV * HD, E))
    wr.add_tensor(f"blk.{i}.attn_v.weight", w(HKV * HD, E))
    if a.arch in ("qwen2", "gpt-oss"):
        for nm, rows in (("attn_q", H * HD), ("attn_k", HKV * HD), ("attn_v", HKV * HD)):
            wr.add_tensor(f"blk.{i}.{nm}.bias", (0.5 * rng.standard_normal(rows)).astype(np.float32))
    if a.arch in ("qwen3", "qwen3moe", "qwen3vl", "gemma3", "hunyuan-dense"):
        wr.add_tensor(f"blk.{i}.attn_q_norm.weight", (1 + 0.2 * rng.standard_normal(HD)).astype(np.float32))
        wr.add_tensor(f"blk.{i}.attn_k_norm.weight", (1 + 0.2 * rng.standard_normal(HD)).astype(np.float32))
    wr.add_tensor(f"blk.{i}.attn_output.weight", w(E, H * HD))
    if a.arch == "gpt-oss":
        # An output bias, a "sink" logit per head, and a mixture of experts with biases everywhere.
        wr.add_tensor(f"blk.{i}.attn_output.bias", (0.3 * rng.standard_normal(E)).astype(np.float32))
        wr.add_tensor(f"blk.{i}.attn_sinks.weight", rng.standard_normal(H).astype(np.float32))
        wr.add_tensor(f"blk.{i}.post_attention_norm.weight", (1 + 0.1 * rng.standard_normal(E)).astype(np.float32))
        wr.add_tensor(f"blk.{i}.ffn_gate_inp.weight", w(NEXP, E, scale=1.0))
        wr.add_tensor(f"blk.{i}.ffn_gate_inp.bias", (0.5 * rng.standard_normal(NEXP)).astype(np.float32))
        for nm, out, inn in (("ffn_gate_exps", FFE, E), ("ffn_up_exps", FFE, E), ("ffn_down_exps", E, FFE)):
            wr.add_tensor(f"blk.{i}.{nm}.weight", w(NEXP, out, inn, scale=3.0 / np.sqrt(inn)))
            wr.add_tensor(f"blk.{i}.{nm}.bias", (0.5 * rng.standard_normal((NEXP, out))).astype(np.float32))
        continue
    wr.add_tensor(f"blk.{i}.ffn_norm.weight", (1 + 0.1 * rng.standard_normal(E)).astype(np.float32))
    if a.arch == "gemma3":
        wr.add_tensor(f"blk.{i}.post_attention_norm.weight", (1 + 0.1 * rng.standard_normal(E)).astype(np.float32))
        wr.add_tensor(f"blk.{i}.post_ffw_norm.weight", (1 + 0.1 * rng.standard_normal(E)).astype(np.float32))
    if a.arch == "qwen3moe":
        # The router [experts, E], and every expert's matrices stacked: [experts, out, in].
        wr.add_tensor(f"blk.{i}.ffn_gate_inp.weight", w(NEXP, E, scale=1.0))
        wr.add_tensor(f"blk.{i}.ffn_gate_exps.weight", w(NEXP, FFE, E))
        wr.add_tensor(f"blk.{i}.ffn_up_exps.weight", w(NEXP, FFE, E))
        wr.add_tensor(f"blk.{i}.ffn_down_exps.weight", w(NEXP, E, FFE))
        continue
    wr.add_tensor(f"blk.{i}.ffn_gate.weight", w(FF, E))
    wr.add_tensor(f"blk.{i}.ffn_up.weight", w(FF, E))
    wr.add_tensor(f"blk.{i}.ffn_down.weight", w(E, FF))
if a.rope_freqs:
    # Llama 3 style: low frequencies slowed down, high ones untouched.
    wr.add_tensor("rope_freqs.weight", np.linspace(1.0, 8.0, HD // 2).astype(np.float32))
wr.add_tensor("output_norm.weight", (1 + 0.1 * rng.standard_normal(E)).astype(np.float32))
if a.embed and a.arch == "gemma3":
    # EmbeddingGemma: after pooling, up to 4x the width and back.
    wr.add_tensor("dense_2.weight", w(4 * E, E))
    wr.add_tensor("dense_3.weight", w(E, 4 * E))
elif not a.tied and not a.embed:
    wr.add_tensor("output.weight", w(V, E))

add_template(wr)
wr.write_header_to_file()
wr.write_kv_data_to_file()
wr.write_tensors_to_file()
wr.close()
print(f"wrote {a.out}")
