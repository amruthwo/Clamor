#!/usr/bin/env python3
"""Numpy reference forward pass for a gen_tiny_llama.py model.

Saves the hidden state after every layer and the final logits so the Rust engine can
check (a) full-model equality and (b) that running layers [0,k) then [k,n) on two
"stages" gives the same result as one pass.

Usage: ref_forward.py MODEL.gguf OUT.npz --tokens 1,5,9,23 [--raw DIR]

--generate N appends N greedy tokens (argmax, full recompute each step).
--raw also writes DIR/generated.txt (comma-separated), DIR/hidden.f32 ([layers, tokens, n_embd]) and DIR/logits.f32
([tokens, n_vocab]) as little-endian f32, for tests that cannot read .npz.
"""
import argparse
import numpy as np
import gguf

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("out")
p.add_argument("--tokens", default="1,5,9,23,42,7")
p.add_argument("--raw", help="also write raw little-endian f32 files to this directory")
p.add_argument("--pictures", help="raw f32 file: a picture's image words (rows of n_embd), which replace the token embeddings at --picture-at")
p.add_argument("--picture-at", type=int, default=0, help="the picture's first position; its words also see each other both ways (Gemma 3)")
p.add_argument("--grid", help="Qwen3-VL: the picture's image words as NX,NY (columns, rows), for their RoPE positions")
p.add_argument("--generate", type=int, default=0, help="also generate this many tokens greedily (written to generated.txt with --raw)")
a = p.parse_args()
toks = [int(t) for t in a.tokens.split(",")]

r = gguf.GGUFReader(a.model)
def tensor_f32(t):
    """Any GGUF tensor as f32 numpy, shaped [out, in] (quantized types dequantized by the gguf package)."""
    if t.tensor_type in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
        x = np.array(t.data, dtype=np.float32)
    else:
        x = gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float32)
    return x.reshape(tuple(reversed(t.shape.tolist())))
class Weights(dict):
    """Tensors as f32, dequantized when first used and only the last few kept: a real model's
    weights as f32 can be larger than the memory there is (the forward pass goes layer by layer)."""
    def __init__(self, tensors, keep=40):
        super().__init__()
        self.src = {t.name: t for t in tensors}
        self.order, self.keep = [], keep
    def __contains__(self, k):
        return k in self.src
    def __getitem__(self, k):
        if not dict.__contains__(self, k):
            dict.__setitem__(self, k, tensor_f32(self.src[k]))
            self.order.append(k)
            if len(self.order) > self.keep:
                dict.__delitem__(self, self.order.pop(0))
        return dict.__getitem__(self, k)
    def get(self, k, d=None):
        return self[k] if k in self.src else d
T = Weights(r.tensors)
def kv(k):
    f = r.fields[k]
    return f.contents()
file_arch = str(kv("general.architecture"))
# EmbeddingGemma: Gemma 3's layers attending both ways, for embeddings.
arch = "gemma3" if file_arch == "gemma-embedding" else file_arch
assert arch in ("llama", "qwen2", "qwen3", "qwen35", "qwen3moe", "qwen35moe", "smollm3", "granite", "phi3", "gpt-oss", "gemma3", "gemma4", "hunyuan-dense", "lfm2", "lfm2moe", "qwen4exp", "qwen3vl", "qwen3vlmoe"), f"unsupported architecture {arch}"
P = file_arch + "."
def kv_or(k, d):
    return kv(k) if k in r.fields else d
# Qwen3.5 files append MTP (draft) blocks after the model's own: they are not run.
n_layer = int(kv(P + "block_count")) - int(kv_or(P + "nextn_predict_layers", 0)); E = int(kv(P + "embedding_length"))
H = int(kv(P + "attention.head_count")); HKV = kv(P + "attention.head_count_kv")
HKV_L = [int(h) for h in HKV] if isinstance(HKV, list) else [int(HKV)] * n_layer  # Gemma 4: per layer
HKV = max(HKV_L)
eps = float(kv(P + "attention.layer_norm_rms_epsilon")); base = float(kv(P + "rope.freq_base"))
if (P + "rope.scaling.alpha") in r.fields:  # Hunyuan's NTK alpha: base * alpha^(d / (d - 2))
    _d = int(kv_or(P + "attention.key_length", int(kv(P + "embedding_length")) // int(kv(P + "attention.head_count"))))
    base = base * float(kv(P + "rope.scaling.alpha")) ** (_d / (_d - 2))
# Qwen3 states its head size (key_length); otherwise it is embedding / heads.
HD = int(kv(P + "attention.key_length")) if (P + "attention.key_length") in r.fields else E // H
# Qwen2/3 rotate the two halves of each head (NEOX); llama.cpp's converter permutes Llama's q/k
# weights so Llama rotates adjacent pairs (NORM).
NEOX = arch in ("qwen3vl", "qwen3vlmoe", "qwen2", "qwen3", "qwen35", "qwen3moe", "qwen35moe", "phi3", "gpt-oss", "gemma3", "gemma4", "hunyuan-dense", "lfm2", "lfm2moe", "qwen4exp")
LFM2 = arch in ("lfm2", "lfm2moe")
Q35 = arch in ("qwen35", "qwen35moe", "qwen4exp")
# Dimensions of each head that RoPE rotates (Qwen3.5: the first quarter; the rest pass through).
ROT = int(kv_or(P + "rope.dimension_count", HD))
# Llama 3 RoPE scaling: frequency i is divided by rope_freqs[i].
def tensor_named(n):
    return next((np.array(t.data, dtype=np.float64) for t in r.tensors if t.name == n), None)
# LongRoPE (Phi-3/4-mini): the short factors (the tests stay within the original context), and the
# magnitude factor on cos/sin.
FF = next((f for f in (tensor_named("rope_freqs.weight"), tensor_named("rope_factors_short.weight")) if f is not None), np.ones(ROT // 2))
ROPE_ATTN = float(kv_or(P + "rope.scaling.attn_factor", 1.0))
# YaRN (gpt-oss), as ggml computes it (rope_yarn in ggml-cpu/ops.cpp), with the correction bounds
# not rounded (gpt-oss's config: "truncate": false).
YARN = float(kv_or(P + "rope.scaling.factor", 0)) if str(kv_or(P + "rope.scaling.type", "")) == "yarn" else 0.0
YARN_ORIG = int(kv_or(P + "rope.scaling.original_context_length", 0))
SWA = int(kv_or(P + "attention.sliding_window", 0)) if arch in ("gpt-oss", "gemma3", "gemma4") else 0
SWA_PATTERN = 6 if arch == "gemma3" else 2
SWA_LAYERS = kv_or(P + "attention.sliding_window_pattern", None)  # Gemma 4: stated per layer
def sliding(l):
    if SWA_LAYERS is not None:
        return SWA > 0 and bool(SWA_LAYERS[l])
    return SWA > 0 and l % SWA_PATTERN < SWA_PATTERN - 1
# Gemma 3: sliding layers use RoPE base 10000 unscaled; the others the model's base, scaled
# linearly; the logits are soft-capped.
BASE_SWA = float(kv_or(P + "rope.freq_base_swa", base if arch == "gpt-oss" else 10000.0))
LINEAR = 1.0 / float(kv_or(P + "rope.scaling.factor", 1.0)) if str(kv_or(P + "rope.scaling.type", "")) == "linear" else 1.0
SOFTCAP = float(kv_or(P + "final_logit_softcapping", 0.0))

# Granite's multipliers (1 when absent).
ATT_SCALE = float(kv(P + "attention.scale")) if (P + "attention.scale") in r.fields else None
EMB_SCALE = float(kv(P + "embedding_scale")) if (P + "embedding_scale") in r.fields else 1.0
RES_SCALE = float(kv(P + "residual_scale")) if (P + "residual_scale") in r.fields else 1.0
LOGIT_SCALE = float(kv(P + "logit_scale")) if (P + "logit_scale") in r.fields else 1.0
if arch == "gemma3":
    EMB_SCALE = np.sqrt(E)  # Gemma scales the embeddings by sqrt(width)

# Embedding models: pooling (1 mean, 2 first token, 3 last token); EmbeddingGemma attends both ways.
POOL = int(kv_or(P + "pooling_type", 0))
BIDIR = file_arch == "gemma-embedding"

# Qwen3-VL: interleaved multi-axis RoPE (time, height, width; sections per axis) and the image
# encoder's "deepstack" rows added to the first layers' outputs at the picture's words.
MROPE = [int(v) for v in kv_or(P + "rope.dimension_sections", [])] if arch in ("qwen3vl", "qwen3vlmoe", "qwen35", "qwen35moe") else []
MROPE = MROPE if any(MROPE) else []
DS = int(kv_or(P + "n_deepstack_layers", 0)) if arch in ("qwen3vl", "qwen3vlmoe") else 0
def mrope_positions(n):
    """[n, 3] (time, height, width) as Hugging Face's get_rope_index: text goes on from the
    picture's start plus its longer side; the picture's words keep its start in time."""
    out, shift = np.zeros((n, 3)), 0
    nx, ny = (int(v) for v in a.grid.split(",")) if a.grid else (0, 0)
    for i in range(n):
        if a.grid and a.picture_at <= i < a.picture_at + nx * ny:
            k = i - a.picture_at
            out[i] = [a.picture_at, a.picture_at + k // nx, a.picture_at + k % nx]
        else:
            if a.grid and i >= a.picture_at + nx * ny:
                shift = nx * ny - max(nx, ny)
            out[i] = i - shift
    return out
def mrope_axis():
    """Each rotated pair's axis: Hugging Face's interleaving (height at 1, 4, 7.., width at 2,
    5, 8.., each for its section's length; time elsewhere)."""
    ax = np.zeros(ROT // 2, dtype=int)
    for d, off in ((1, 1), (2, 2)):
        ax[off : MROPE[d] * 3 : 3] = d
    return ax

def rms(x, g): return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * g
def rope(x, pos, b=None, scale=1.0, R=None, ff=None):  # x: [T, heads, HD]; rotates the first R (ROT) dims
    R = R or ROT
    ff = FF if ff is None else ff
    i = np.arange(R // 2)
    if pos.ndim == 2:  # multi-axis positions [T, 3]: each pair turns with its axis
        pos_i = pos[:, mrope_axis()]
        ang = pos_i * scale * (b or base) ** (-2.0 * i / R) / ff
    else:
        ang = pos[:, None] * scale * (b or base) ** (-2.0 * i / R) / ff
    mscale = ROPE_ATTN
    if YARN > 1:
        corr = lambda n_rot: R * np.log(YARN_ORIG / (n_rot * 2 * np.pi)) / (2 * np.log(base))
        lo, hi = max(0.0, corr(32.0)), min(R - 1.0, corr(1.0))
        ramp = 1 - np.clip((i - lo) / max(0.001, hi - lo), 0, 1)  # i = i0 / 2
        ang = (ang / YARN) * (1 - ramp) + ang * ramp
        mscale = mscale * (1 + 0.1 * np.log(YARN))
    c, s = np.cos(ang)[:, None, :] * mscale, np.sin(ang)[:, None, :] * mscale
    out = x.copy()
    if NEOX:  # pairs (i, i + R/2)
        x0, x1 = x[..., : R // 2], x[..., R // 2 : R]
        out[..., : R // 2] = x0 * c - x1 * s
        out[..., R // 2 : R] = x0 * s + x1 * c
    else:  # adjacent pairs (2i, 2i+1)
        x0, x1 = x[..., 0::2], x[..., 1::2]
        out[..., 0::2] = x0 * c - x1 * s
        out[..., 1::2] = x0 * s + x1 * c
    return out
def bias(l, name):
    return T.get(f"blk.{l}.{name}.bias", 0.0)
def silu(x): return x / (1 + np.exp(-x))
def sigmoid(x): return 1 / (1 + np.exp(-x))

def ffn(l, h):
    """The feed-forward block: SwiGLU, or (MoE) the router's top experts, weighted."""
    g = lambda s: T[f"blk.{l}.{s}.weight"]
    if arch == "gpt-oss":
        # Biased router; the top `used` by logit, weighted by a softmax over those; biased
        # experts with the clamped SwiGLU (alpha 1.702, limit 7).
        used = int(kv(P + "expert_used_count"))
        logits = h @ g("ffn_gate_inp").T + T[f"blk.{l}.ffn_gate_inp.bias"]
        out = np.zeros_like(h)
        for t in range(h.shape[0]):
            top = np.argsort(-logits[t])[:used]
            wts = np.exp(logits[t, top] - logits[t, top].max()); wts /= wts.sum()
            for e, wt in zip(top, wts):
                gate = g("ffn_gate_exps")[e] @ h[t] + T[f"blk.{l}.ffn_gate_exps.bias"][e]
                up = g("ffn_up_exps")[e] @ h[t] + T[f"blk.{l}.ffn_up_exps.bias"][e]
                x = np.minimum(gate, 7.0); y = np.clip(up, -7.0, 7.0)
                act = x / (1 + np.exp(-1.702 * x)) * (y + 1)
                out[t] += wt * (g("ffn_down_exps")[e] @ act + T[f"blk.{l}.ffn_down_exps.bias"][e])
        return out
    if f"blk.{l}.ffn_gate_inp.weight" not in T:
        if arch == "gemma3":  # GELU (tanh approximation) on the gate
            gt = h @ g("ffn_gate").T
            # As ggml's CPU computes it: the input rounded to half precision, the result read
            # from a half-precision table (exact outside [-10, 10]).
            x16 = gt.astype(np.float16).astype(np.float64)
            gelu = (0.5 * x16 * (1 + np.tanh(np.sqrt(2 / np.pi) * (x16 + 0.044715 * x16 ** 3)))).astype(np.float16).astype(np.float64)
            gelu = np.where(gt <= -10, 0.0, np.where(gt >= 10, gt, gelu))
            return (gelu * (h @ g("ffn_up").T)) @ g("ffn_down").T
        if f"blk.{l}.ffn_gate.weight" not in T:  # Phi-3: gate and up in one matrix, gate first
            gu = h @ g("ffn_up").T
            half = gu.shape[1] // 2
            return (silu(gu[:, :half]) * gu[:, half:]) @ g("ffn_down").T
        return (silu(h @ g("ffn_gate").T) * (h @ g("ffn_up").T)) @ g("ffn_down").T
    used = int(kv(P + "expert_used_count"))
    logits = h @ g("ffn_gate_inp").T  # [n, experts]
    p = np.exp(logits - logits.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
    sel = p
    if f"blk.{l}.exp_probs_b.bias" in T:  # LFM2 MoE: sigmoids, chosen by sigmoid + bias
        p = sigmoid(logits); sel = p + T[f"blk.{l}.exp_probs_b.bias"]
    out = np.zeros_like(h)
    for t in range(h.shape[0]):
        top = np.argsort(-sel[t])[:used]
        wts = p[t, top] / p[t, top].sum()  # Qwen3 MoE renormalizes the chosen experts' weights
        for e, wt in zip(top, wts):
            gate, up, down = g("ffn_gate_exps")[e], g("ffn_up_exps")[e], g("ffn_down_exps")[e]
            out[t] += wt * ((silu(gate @ h[t]) * (up @ h[t])) @ down.T)
    if f"blk.{l}.ffn_gate_inp_shexp.weight" in T:
        # The shared expert, every token, scaled by sigmoid(its gate).
        shared = (silu(h @ g("ffn_gate_shexp").T) * (h @ g("ffn_up_shexp").T)) @ g("ffn_down_shexp").T
        out += shared * sigmoid(h @ g("ffn_gate_inp_shexp"))[:, None]
    return out
def softplus(x): return np.log1p(np.exp(x))

# Qwen3.5 (qwen35). Every `interval`-th layer is attention; the others are gated delta nets.
if Q35:
    interval = int(kv_or(P + "full_attention_interval", 4))
    SS = int(kv(P + "ssm.state_size")); NG = int(kv(P + "ssm.group_count")); NV = int(kv(P + "ssm.time_step_rank"))
    KCONV = int(kv(P + "ssm.conv_kernel")); KD, VD = SS * NG, SS * NV
def is_recurrent(l):
    return (Q35 and (l + 1) % interval != 0) or (LFM2 and HKV_L[l] == 0)

def short_conv(l, h):
    """LFM2's short convolution on h [n, E] from zeros: b, c, x = in_proj(h); c * conv(b * x)."""
    g = lambda s: T[f"blk.{l}.shortconv.{s}.weight"]
    bcx = h @ g("in_proj").T
    b, c, xx = bcx[:, :E], bcx[:, E:2 * E], bcx[:, 2 * E:]
    w = g("conv")  # [E, K]
    K = w.shape[1]
    padded = np.concatenate([np.zeros((K - 1, E)), b * xx])
    conv = np.stack([(padded[t : t + K] * w.T).sum(0) for t in range(h.shape[0])])
    return (c * conv) @ g("out_proj").T

def l2norm(x):  # ggml_l2_norm: x / max(|x|, eps)
    return x / np.maximum(np.sqrt((x * x).sum(-1, keepdims=True)), eps)

def delta_net(l, h):
    """A gated delta net layer (Qwen3.5) on h [n, E], from an empty state. As transformers'
    torch_recurrent_gated_delta_rule, with GGUF's layout: value head j uses key head j % NG."""
    g = lambda s: T[f"blk.{l}.{s}.weight"]
    n = h.shape[0]
    # Fused (attn_qkv_gate, ssm_beta_alpha) or separate (attn_qkv + attn_gate, ssm_beta + ssm_alpha).
    if f"blk.{l}.attn_qkv_gate.weight" in T:
        qkvz = h @ g("attn_qkv_gate").T
    else:
        qkvz = np.concatenate([h @ g("attn_qkv").T, h @ g("attn_gate").T], axis=1)
    mixed, z = qkvz[:, : 2 * KD + VD], qkvz[:, 2 * KD + VD :]
    if f"blk.{l}.ssm_beta_alpha.weight" in T:
        ba = h @ g("ssm_beta_alpha").T
    else:
        ba = np.concatenate([h @ g("ssm_beta").T, h @ g("ssm_alpha").T], axis=1)
    beta, alpha = sigmoid(ba[:, :NV]), ba[:, NV:]
    decay = softplus(alpha + T[f"blk.{l}.ssm_dt.bias"]) * T[f"blk.{l}.ssm_a"]  # [n, NV], <= 0
    # Causal depthwise convolution over the last KCONV inputs (zeros before the start), then SiLU.
    w = g("ssm_conv1d")  # [channels, KCONV]
    padded = np.concatenate([np.zeros((KCONV - 1, mixed.shape[1]), np.float32), mixed])
    conv = silu(np.stack([(padded[t : t + KCONV] * w.T).sum(0) for t in range(n)]))
    q = l2norm(conv[:, :KD].reshape(n, NG, SS))
    k = l2norm(conv[:, KD : 2 * KD].reshape(n, NG, SS))
    v = conv[:, 2 * KD :].reshape(n, NV, SS)
    out = np.zeros((n, NV, SS), np.float32)
    for j in range(NV):
        S = np.zeros((SS, SS))  # S[i][jj]: key dim i, value dim jj
        kh = j % NG
        for t in range(n):
            S = S * np.exp(decay[t, j])
            delta = (v[t, j] - k[t, kh] @ S) * beta[t, j]
            S = S + np.outer(k[t, kh], delta)
            out[t, j] = (q[t, kh] @ S) / np.sqrt(SS)
    # Norm each head, gate it with SiLU(z), project out.
    zg = sigmoid if arch == "qwen4exp" else silu  # Qwen4: a sigmoid output gate
    o = rms(out, T[f"blk.{l}.ssm_norm.weight"]) * zg(z.reshape(n, NV, SS))
    return o.reshape(n, VD) @ g("ssm_out").T

def forward(toks):
    """Full forward pass (no cache). Returns per-layer hidden states and logits for every token."""
    n = len(toks); pos = mrope_positions(n) if MROPE else np.arange(n)
    x = T["token_embd.weight"][toks] * EMB_SCALE
    span = None
    if a.pictures:  # the picture's rows, unscaled (already in the model's embedding space)
        rows = np.fromfile(a.pictures, dtype="<f4").reshape(-1, x.shape[1] * (1 + DS))
        span = (a.picture_at, a.picture_at + len(rows))
        x = x.copy()
        x[span[0]:span[1]] = rows[:, : x.shape[1]]
    hidden = []
    mask = np.triu(np.full((n, n), -np.inf, dtype=np.float32), 1)
    if BIDIR:
        mask = np.zeros((n, n), dtype=np.float32)
    for l in range(n_layer):
        g = lambda s: T[f"blk.{l}.{s}.weight"]
        h = rms(x, g("attn_norm"))
        if LFM2 and is_recurrent(l):
            x = x + short_conv(l, h)
            x = x + ffn(l, rms(x, g("ffn_norm")))
            hidden.append(x.copy())
            continue
        if is_recurrent(l):
            x = x + delta_net(l, h)
            h = rms(x, g("post_attention_norm"))
            x = x + ffn(l, h)
            hidden.append(x.copy())
            continue
        gate = None
        if Q35:  # q and an output gate, interleaved per head
            qg = (h @ g("attn_q").T).reshape(n, H, 2 * HD)
            q, gate = qg[..., :HD], qg[..., HD:].reshape(n, H * HD)
        elif f"blk.{l}.attn_qkv.weight" in T:  # Phi-3: q, k, v in one matrix
            qkv = h @ g("attn_qkv").T
            q = qkv[:, : H * HD].reshape(n, H, HD)
        else:
            q = (h @ g("attn_q").T + bias(l, "attn_q")).reshape(n, H, HD)
        if f"blk.{l}.attn_qkv.weight" in T:
            k = qkv[:, H * HD : H * HD + HKV * HD].reshape(n, HKV, HD)
        else:
            k = (h @ g("attn_k").T + bias(l, "attn_k")).reshape(n, HKV, HD)
        if f"blk.{l}.attn_q_norm.weight" in T and arch != "hunyuan-dense":  # Qwen3: RMS norm over each head, before RoPE
            q, k = rms(q, g("attn_q_norm")), rms(k, g("attn_k_norm"))
        if not (arch == "smollm3" and (l + 1) % 4 == 0):  # SmolLM3: no RoPE on every 4th layer
            if arch == "gemma3":
                b, sc_ = (BASE_SWA, 1.0) if sliding(l) else (base, LINEAR)
                q, k = rope(q, pos, b, sc_), rope(k, pos, b, sc_)
            else:
                q, k = rope(q, pos), rope(k, pos)
        if arch == "hunyuan-dense":  # Hunyuan: the head norms after RoPE
            q, k = rms(q, g("attn_q_norm")), rms(k, g("attn_k_norm"))
        if f"blk.{l}.attn_qkv.weight" in T:
            v = qkv[:, H * HD + HKV * HD :].reshape(n, HKV, HD)
        else:
            v = (h @ g("attn_v").T + bias(l, "attn_v")).reshape(n, HKV, HD)
        rep = H // HKV
        k = np.repeat(k, rep, axis=1); v = np.repeat(v, rep, axis=1)
        m = mask
        if sliding(l) and BIDIR:  # both ways: at most half the window away on either side
            m = mask + np.where(np.abs(np.arange(n)[:, None] - np.arange(n)[None, :]) > SWA // 2, -np.inf, 0).astype(np.float32)
        elif sliding(l):  # sliding-window layers see only the last SWA positions
            m = mask + np.where(np.arange(n)[:, None] - np.arange(n)[None, :] >= SWA, -np.inf, 0).astype(np.float32)
        if span and arch == "gemma3":  # a picture's words see the whole picture (also past the window, as Hugging Face's Gemma 3)
            m = m.copy()
            m[span[0]:span[1], span[0]:span[1]] = 0
        sc = np.einsum("qhd,khd->hqk", q, k) * (ATT_SCALE if ATT_SCALE else 1 / np.sqrt(HD)) + m
        if f"blk.{l}.attn_sinks.weight" in T:
            # A sink logit per head joins the softmax, then is dropped.
            sink = T[f"blk.{l}.attn_sinks.weight"][:, None, None] * np.ones((1, n, 1))
            full = np.concatenate([sc, sink], axis=-1)
            full = np.exp(full - full.max(-1, keepdims=True)); full /= full.sum(-1, keepdims=True)
            sc = full[..., :-1]
            att = np.einsum("hqk,khd->qhd", sc, v).reshape(n, H * HD)
            if gate is not None:
                att = att * sigmoid(gate)
            x = x + (att @ g("attn_output").T + T.get(f"blk.{l}.attn_output.bias", 0.0)) * RES_SCALE
            h = rms(x, g("post_attention_norm"))
            x = x + ffn(l, h) * RES_SCALE
            hidden.append(x.copy())
            continue
        sc = np.exp(sc - sc.max(-1, keepdims=True)); sc /= sc.sum(-1, keepdims=True)
        att = np.einsum("hqk,khd->qhd", sc, v).reshape(n, H * HD)
        if gate is not None:
            att = att * sigmoid(gate)
        o = att @ g("attn_output").T
        if arch == "gemma3":
            o = rms(o, g("post_attention_norm"))
        x = x + o * RES_SCALE
        h = rms(x, g("post_attention_norm" if Q35 else "ffn_norm"))
        f = ffn(l, h)
        if arch == "gemma3":
            f = rms(f, g("post_ffw_norm"))
        x = x + f * RES_SCALE
        if span and l < DS:  # Qwen3-VL: the picture's deepstack rows join this layer's output
            x[span[0]:span[1]] += rows[:, (l + 1) * E : (l + 2) * E]
        hidden.append(x.copy())
    if POOL:
        # An embedding model: the normed states pooled into one vector, projected, length 1.
        h = rms(x, T["output_norm.weight"])
        v = {1: h.mean(0), 2: h[0], 3: h[-1]}[POOL]
        for d in ("dense_2.weight", "dense_3.weight"):
            if d in T:
                v = v @ T[d].T
        return hidden, (v / np.linalg.norm(v))[None, :]
    lm_head = T.get("output.weight", T["token_embd.weight"])  # tied when output.weight is absent
    logits = rms(x, T["token_embd_norm.weight" if LFM2 else "output_norm.weight"]) @ lm_head.T / LOGIT_SCALE
    if SOFTCAP > 0:
        logits = SOFTCAP * np.tanh(logits / SOFTCAP)
    return hidden, logits

def gelu(x):
    """GELU (tanh approximation) as ggml's CPU computes it: the input rounded to half precision,
    the result read from a half-precision table (exact outside [-10, 10])."""
    x16 = x.astype(np.float16).astype(np.float64)
    g = (0.5 * x16 * (1 + np.tanh(np.sqrt(2 / np.pi) * (x16 + 0.044715 * x16 ** 3)))).astype(np.float16).astype(np.float64)
    return np.where(x <= -10, 0.0, np.where(x >= 10, x, g))

def forward_gemma4(toks):
    """Gemma 4, written after transformers' Gemma4 text model (norm weights as stored in GGUF,
    i.e. with Gemma's +1 already added)."""
    n = len(toks); pos = np.arange(n)
    HS = int(kv_or(P + "attention.key_length_swa", HD)); ROT_S = int(kv_or(P + "rope.dimension_count_swa", HS))
    # Pictures: their rows (unscaled) replace the words' embeddings; the per-layer table reads
    # padding (word 0) there. Gemma 4 E2B/E4B (widths 1536, 2560) keep text's order; bigger ones
    # let a picture's words see each other both ways on sliding layers, within the window.
    span = None
    toks = list(toks)
    if a.pictures:
        rows = np.fromfile(a.pictures, dtype="<f4").reshape(-1, E)
        span = (a.picture_at, a.picture_at + len(rows))
        for i in range(*span):
            toks[i] = 0
    both_ways = span is not None and E not in (1536, 2560)
    shared = int(kv_or(P + "attention.shared_kv_layers", 0)); first_shared = n_layer - shared
    PD = int(kv_or(P + "embedding_length_per_layer_input", 0))
    unit = lambda x: x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)
    x = T["token_embd.weight"][toks] * np.sqrt(E)
    if span:
        x = x.copy()
        x[span[0]:span[1]] = rows
    if PD:
        # Per-layer inputs: the table's rows scaled by sqrt(PD), plus the embedding projected to
        # every layer (scaled by 1/sqrt(E), RMS-normed per layer); the sum scaled by 1/sqrt(2).
        tab = T["per_layer_token_embd.weight"][toks].reshape(n, n_layer, PD) * np.sqrt(PD)
        pr = (x @ T["per_layer_model_proj.weight"].T).reshape(n, n_layer, PD) / np.sqrt(E)
        ple = (rms(pr, T["per_layer_proj_norm.weight"]) + tab) / np.sqrt(2)
    caches, hidden = {}, []
    mask = np.triu(np.full((n, n), -np.inf, dtype=np.float32), 1)
    for l in range(n_layer):
        g = lambda s: T[f"blk.{l}.{s}.weight"]
        sl = sliding(l)
        hd, R = (HS, ROT_S) if sl else (HD, ROT)
        b, ff = (BASE_SWA, np.ones(R // 2)) if sl else (base, FF)
        h = rms(x, g("attn_norm"))
        q = rope(rms((h @ g("attn_q").T).reshape(n, H, hd), g("attn_q_norm")), pos, b, 1.0, R, ff)
        if l < first_shared:
            kr = h @ g("attn_k").T
            vr = h @ g("attn_v").T if f"blk.{l}.attn_v.weight" in T else kr  # no v: v is k's projection
            k = rope(rms(kr.reshape(n, HKV_L[l], hd), g("attn_k_norm")), pos, b, 1.0, R, ff)
            v = unit(vr.reshape(n, HKV_L[l], hd))
            caches[l] = (k, v)
        else:  # the last earlier layer of the same kind
            k, v = caches[max(s for s in range(first_shared) if sliding(s) == sl)]
        rep = H // k.shape[1]
        k = np.repeat(k, rep, axis=1); v = np.repeat(v, rep, axis=1)
        m = mask
        if sl:
            m = mask + np.where(np.arange(n)[:, None] - np.arange(n)[None, :] >= SWA, -np.inf, 0).astype(np.float32)
            if both_ways:
                m = m.copy()
                for i in range(*span):
                    for j in range(*span):
                        if j > i - SWA:
                            m[i, j] = 0
        sc = np.einsum("qhd,khd->hqk", q, k) + m  # no 1/sqrt(head size)
        sc = np.exp(sc - sc.max(-1, keepdims=True)); sc /= sc.sum(-1, keepdims=True)
        att = np.einsum("hqk,khd->qhd", sc, v).reshape(n, H * hd)
        x = x + rms(att @ g("attn_output").T, g("post_attention_norm"))
        hf = rms(x, g("ffn_norm"))
        f = (gelu(hf @ g("ffn_gate").T) * (hf @ g("ffn_up").T)) @ g("ffn_down").T
        if f"blk.{l}.ffn_gate_inp.weight" in T:
            f = rms(f, g("post_ffw_norm_1"))
            used = int(kv(P + "expert_used_count"))
            logits_r = (unit(x) / np.sqrt(E) * T[f"blk.{l}.ffn_gate_inp.scale"]) @ g("ffn_gate_inp").T
            p = np.exp(logits_r - logits_r.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
            hm = rms(x, g("pre_ffw_norm_2"))
            out = np.zeros_like(x)
            gu, down, esc = g("ffn_gate_up_exps"), g("ffn_down_exps"), T[f"blk.{l}.ffn_down_exps.scale"]
            half = gu.shape[1] // 2
            for t in range(n):
                top = np.argsort(-p[t])[:used]
                wts = p[t, top] / p[t, top].sum()
                for e, wt in zip(top, wts):
                    y = gu[e] @ hm[t]
                    out[t] += wt * esc[e] * (down[e] @ (gelu(y[:half]) * y[half:]))
            f = f + rms(out, g("post_ffw_norm_2"))
        x = x + rms(f, g("post_ffw_norm"))
        if PD:
            gt = gelu(x @ g("inp_gate").T) * ple[:, l, :]
            x = x + rms(gt @ g("proj").T, g("post_norm"))
        if f"blk.{l}.layer_output_scale.weight" in T:
            x = x * T[f"blk.{l}.layer_output_scale.weight"][0]
        hidden.append(x.copy())
    lm_head = T.get("output.weight", T["token_embd.weight"])
    logits = rms(x, T["output_norm.weight"]) @ lm_head.T
    if SOFTCAP > 0:
        logits = SOFTCAP * np.tanh(logits / SOFTCAP)
    return hidden, logits

def forward_qwen4(toks):
    """Qwen4 (qwen4exp), as llama.cpp's src/models/qwen4exp.cpp: hc parallel residual streams
    mixed before every block (no layer norms), the n-gram hash embedding at its layer."""
    HC = int(kv(P + "hyper_connection.count")); n = len(toks); pos = np.arange(n)
    NGL = int(kv(P + "ple.layers")[0]); NGS = int(kv(P + "ple.ngram_size")); PER = int(kv(P + "ple.heads_per_ngram"))
    PK = int(kv(P + "ple.conv_kernel")); EOS = int(kv(P + "ple.eos_token_id"))
    mults = [int(x) for x in kv(P + "ple.layer_multipliers")]; offs = [int(x) for x in kv(P + "ple.head_offsets")]; vocs = [int(x) for x in kv(P + "ple.head_vocab_sizes")]
    M64 = (1 << 64) - 1
    def mix(res, pre, inject=True):  # res [n, HC, E] -> mixed [n, E], weights [n, HC]
        g = T[f"{pre}_norm.weight"].reshape(HC, E)
        xn = (res / np.sqrt((res * res).mean(-1, keepdims=True) + eps) * g).reshape(res.shape[0], HC * E)
        down = T[f"{pre}_down_inject.weight" if inject else f"{pre}_down.weight"]
        li = xn @ down.T / HC
        rank = T[f"{pre}_up.weight"].shape[1]
        gate = silu(li[:, :rank]) @ T[f"{pre}_up.weight"].T
        mixed = (xn * sigmoid(gate)).reshape(-1, HC, E).mean(1)
        return mixed, (li[:, rank:] if inject else None)
    def add(res, block, inj):
        return res + block[:, None, :] * (2 * sigmoid(inj))[:, :, None]
    res = np.repeat(T["token_embd.weight"][toks][:, None, :], HC, axis=1)
    hidden = []
    for l in range(n_layer):
        g = lambda s: T[f"blk.{l}.{s}.weight"]
        if l == NGL:
            rows = []
            for i in range(n):
                ctx = [toks[i]]; cut = False
                for s in range(1, NGS):
                    t = None if cut or i - s < 0 else toks[i - s]
                    cut = cut or t is None or t == EOS
                    ctx.append(EOS if cut else t)
                r = []
                for m in range(2, NGS + 1):
                    mixed = 0
                    for j in range(m):
                        mixed ^= (ctx[j] * mults[j]) & M64
                    r += [mixed % vocs[(m - 2) * PER + k] + offs[(m - 2) * PER + k] for k in range(PER)]
                rows.append(r)
            emb = T["per_layer_token_embd.weight"][np.array(rows)].reshape(n, -1)
            gn = lambda x, w: x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w.reshape(HC, E)
            key = gn((emb @ g("ple_key").T).reshape(n, HC, E), g("ple_norm_key"))
            value = emb @ g("ple_value").T
            s = (key * gn(res, g("ple_norm_query"))).sum(-1) / np.sqrt(E)  # [n, HC]
            gate = sigmoid(np.sign(s) * np.sqrt(np.maximum(np.abs(s), 1e-6)))
            gated = value[:, None, :] * gate[:, :, None]
            normed = gn(gated, g("ple_norm_conv")).reshape(n, HC * E)
            wc = g("ple_conv1d").reshape(HC * E, PK)
            conv = np.zeros_like(normed)
            for t in range(n):
                for k in range(PK):
                    src = t - (PK - 1 - k) * NGS
                    if src >= 0:
                        conv[t] += wc[:, k] * normed[src]
            res = res + gated + silu(conv).reshape(n, HC, E)
        h, inj = mix(res, f"blk.{l}.hc_attn")
        if is_recurrent(l):
            o = delta_net(l, h)
        else:
            qg = (h @ g("attn_q").T).reshape(n, H, 2 * HD)
            q, gate = qg[..., :HD], qg[..., HD:].reshape(n, H * HD)
            k = (h @ g("attn_k").T).reshape(n, HKV, HD); v = (h @ g("attn_v").T).reshape(n, HKV, HD)
            q, k = rope(rms(q, g("attn_q_norm")), pos), rope(rms(k, g("attn_k_norm")), pos)
            k = np.repeat(k, H // HKV, axis=1); v = np.repeat(v, H // HKV, axis=1)
            sc = np.einsum("qhd,khd->hqk", q, k) / np.sqrt(HD) + np.triu(np.full((n, n), -np.inf), 1)
            sc = np.exp(sc - sc.max(-1, keepdims=True)); sc /= sc.sum(-1, keepdims=True)
            o = (np.einsum("hqk,khd->qhd", sc, v).reshape(n, H * HD) * sigmoid(gate)) @ g("attn_output").T
        res = add(res, o, inj)
        h, inj = mix(res, f"blk.{l}.hc_ffn")
        res = add(res, ffn(l, h), inj)
        hidden.append(res.reshape(n, HC * E).copy())
    mixed, _ = mix(res, "output_hc", inject=False)
    return hidden, mixed @ T["output.weight"].T

if arch == "qwen4exp":
    forward = forward_qwen4
if arch == "gemma4":
    forward = forward_gemma4
hidden, logits = forward(toks)

# Greedy generation: append the argmax and rerun, recomputing everything (no KV cache).
generated, seq, margins = [], list(toks), []
for _ in range(a.generate):
    _, lg = forward(seq)
    top2 = np.sort(lg[-1])[-2:]
    margins.append(float(top2[1] - top2[0]))
    nxt = int(lg[-1].argmax())
    generated.append(nxt); seq.append(nxt)
np.savez(a.out, tokens=np.array(toks), hidden=np.stack(hidden), logits=logits, generated=np.array(generated, dtype=np.int64))
if a.raw:
    import os
    os.makedirs(a.raw, exist_ok=True)
    np.stack(hidden).astype("<f4").tofile(os.path.join(a.raw, "hidden.f32"))
    logits.astype("<f4").tofile(os.path.join(a.raw, "logits.f32"))
    with open(os.path.join(a.raw, "generated.txt"), "w", encoding="utf-8") as f:
        f.write(",".join(map(str, generated)))
print("next-token argmax:", int(logits[-1].argmax()), "saved", a.out)
if generated:
    print("greedy:", generated, "smallest top-1/top-2 logit gap: %.4f" % min(margins))
