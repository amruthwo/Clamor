#!/usr/bin/env python3
"""Numpy reference for Clamor's image encoders (crates/clamor-engine-ggml/src/vision.rs).

    ref_vision.py MMPROJ.gguf PIXELS.f32 OUT.f32 [WIDTH HEIGHT]

PIXELS.f32: the encoder's input as Clamor prepares it (raw little-endian f32, channel-planar
[3][height][width], already normalized; Gemma 3's are square). OUT.f32: the image words, one row
each ([n_tokens][out_dim]; Qwen3-VL: [out_dim * (1 + deepstack layers)]).

Gemma 3 (SigLIP): 14x14 patches, learned positions, pre-norm transformer blocks (LayerNorm,
attention both ways, GELU-tanh MLP), post LayerNorm, 4x4 average pooling, RMS norm, projection.

Qwen3-VL (as Hugging Face's Qwen3VLVisionModel): a still picture through both frames' patch
kernels, learned positions stretched bilinearly (corners aligned) to the patch grid, 2-D rotary
(the first half of each head's pairs by the patch's row, the second by its column), patches in
2x2 merge order, GELU-tanh MLPs; the merger (LayerNorm, 2x2 concatenated, exact GELU MLP) and,
after the deepstack layers, their own mergers (LayerNorm after concatenating).
"""
import sys

import numpy as np
from gguf import GGUFReader


def load(path):
    r = GGUFReader(path)
    meta = {}
    for k, f in r.fields.items():
        if not f.data:
            continue
        v = [f.parts[i] for i in f.data]
        if f.types and f.types[0].name == "STRING":
            meta[k] = bytes(v[0]).decode()
        elif len(v) == 1 and f.types[0].name != "ARRAY":
            meta[k] = v[0].item() if hasattr(v[0], "item") and v[0].size == 1 else v[0]
        else:
            meta[k] = [x.item() if hasattr(x, "item") else x for x in v]
    w = {}
    for t in r.tensors:
        a = np.array(t.data)
        if a.dtype != np.float32:
            a = a.astype(np.float32)
        w[t.name] = a.reshape([int(x) for x in reversed(t.shape)])
    return meta, w


def scalar(m, k, d=None):
    v = m.get(k, d)
    if isinstance(v, (list, tuple, np.ndarray)) and len(v) == 1:
        v = v[0]
    return v.item() if hasattr(v, "item") else v


def layer_norm(x, w, b, eps):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def gelu_tanh(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


def gelu_erf(x):
    from math import erf
    return 0.5 * x * (1 + np.vectorize(erf)(x / np.sqrt(2)))


def attention(q, k, v):
    nh, dh = q.shape[1], q.shape[2]
    out = np.empty_like(q)
    for hd in range(nh):
        s = q[:, hd] @ k[:, hd].T / np.sqrt(dh)
        s = np.exp(s - s.max(-1, keepdims=True))
        out[:, hd] = (s / s.sum(-1, keepdims=True)) @ v[:, hd]
    return out


def bilinear_corners(grid, h, w):
    """grid [side, side, e] stretched to [h, w, e], corners aligned (torch linspace indices)."""
    side = grid.shape[0]
    ys = np.linspace(0, side - 1, h)
    xs = np.linspace(0, side - 1, w)
    y0 = np.floor(ys).astype(int); y1 = np.minimum(y0 + 1, side - 1); fy = (ys - y0)[:, None, None]
    x0 = np.floor(xs).astype(int); x1 = np.minimum(x0 + 1, side - 1); fx = (xs - x0)[None, :, None]
    g = lambda yy, xx: grid[yy][:, xx]
    return g(y0, x0) * (1 - fy) * (1 - fx) + g(y0, x1) * (1 - fy) * fx + g(y1, x0) * fy * (1 - fx) + g(y1, x1) * fy * fx


def encode_qwen3vl(meta, w, px, width, height):
    patch = int(scalar(meta, "clip.vision.patch_size"))
    e = int(scalar(meta, "clip.vision.embedding_length"))
    nh = int(scalar(meta, "clip.vision.attention.head_count"))
    nl = int(scalar(meta, "clip.vision.block_count"))
    eps = float(scalar(meta, "clip.vision.attention.layer_norm_epsilon", 1e-6))
    deep = [i for i, d in enumerate(meta["clip.vision.is_deepstack_layers"]) if d]
    dh = e // nh
    pw, ph = width // patch, height // patch
    # Patches in row order, then each 2x2 square's four together (the squares in row order).
    order = [(ty * 2 + dy) * pw + tx * 2 + dx for ty in range(ph // 2) for tx in range(pw // 2) for dy in range(2) for dx in range(2)]
    cols = px.reshape(3, ph, patch, pw, patch).transpose(1, 3, 0, 2, 4).reshape(ph * pw, -1).astype(np.float64)
    kern = (w["v.patch_embd.weight"] + w["v.patch_embd.weight.1"]).reshape(e, -1).astype(np.float64)
    x = (cols @ kern.T)[order] + w["v.patch_embd.bias"]
    side = int(round(np.sqrt(w["v.position_embd.weight"].shape[0])))
    pos = bilinear_corners(w["v.position_embd.weight"].reshape(side, side, e).astype(np.float64), ph, pw).reshape(ph * pw, e)
    x = x + pos[order]
    rows_ = np.array([o // pw for o in order]); cols_ = np.array([o % pw for o in order])
    inv = 10000.0 ** (-np.arange(dh // 4) * 4.0 / dh)
    ang = np.concatenate([rows_[:, None] * inv, cols_[:, None] * inv], axis=1)  # [n, dh/2]
    c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]

    def rot(t):  # pairs (j, j + dh/2)
        a, b = t[..., : dh // 2], t[..., dh // 2 :]
        return np.concatenate([a * c - b * s, a * s + b * c], axis=-1)

    n = len(order)
    deep_out = []
    for l in range(nl):
        g = lambda s_: w[f"v.blk.{l}.{s_}"]
        h = layer_norm(x, g("ln1.weight"), g("ln1.bias"), eps)
        qkv = h @ g("attn_qkv.weight").T + g("attn_qkv.bias")
        q, k, v = (qkv[:, i * e : (i + 1) * e].reshape(n, nh, dh) for i in range(3))
        out = attention(rot(q), rot(k), v)
        x = x + out.reshape(n, e) @ g("attn_out.weight").T + g("attn_out.bias")
        h = layer_norm(x, g("ln2.weight"), g("ln2.bias"), eps)
        x = x + gelu_tanh(h @ g("ffn_up.weight").T + g("ffn_up.bias")) @ g("ffn_down.weight").T + g("ffn_down.bias")
        if l in deep:
            d = lambda s_: w[f"v.deepstack.{l}.{s_}"]
            f = layer_norm(x.reshape(n // 4, 4 * e), d("norm.weight"), d("norm.bias"), eps)
            deep_out.append(gelu_erf(f @ d("fc1.weight").T + d("fc1.bias")) @ d("fc2.weight").T + d("fc2.bias"))
    y = layer_norm(x, w["v.post_ln.weight"], w["v.post_ln.bias"], eps).reshape(n // 4, 4 * e)
    y = gelu_erf(y @ w["mm.0.weight"].T + w["mm.0.bias"]) @ w["mm.2.weight"].T + w["mm.2.bias"]
    return np.concatenate([y] + deep_out, axis=1)


def encode_gemma4(meta, w, px, width, height):
    patch = int(scalar(meta, "clip.vision.patch_size"))
    e = int(scalar(meta, "clip.vision.embedding_length"))
    nh = int(scalar(meta, "clip.vision.attention.head_count"))
    nl = int(scalar(meta, "clip.vision.block_count"))
    eps = float(scalar(meta, "clip.vision.attention.layer_norm_epsilon", 1e-6))
    k = int(scalar(meta, "clip.vision.projector.scale_factor", 3) or 3)
    dh = e // nh
    pw, ph = width // patch, height // patch
    n = pw * ph
    rms = lambda x, g=None: x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * (1 if g is None else g)
    cols = (2 * px.astype(np.float64) - 1).reshape(3, ph, patch, pw, patch).transpose(1, 3, 0, 2, 4).reshape(n, -1)
    x = cols @ w["v.patch_embd.weight"].reshape(e, -1).T.astype(np.float64)
    xs, ys = np.arange(n) % pw, np.arange(n) // pw
    tab = w["v.position_embd.weight"]  # [2, positions, e]
    x = x + tab[0][xs] + tab[1][ys]
    half = dh // 2
    inv = 100.0 ** (-np.arange(half // 2) * 2.0 / half)

    def rot(t):  # [n, nh, dh]: the first half by column, the second by row, NEOX pairs in each
        out = t.copy()
        for o, p in ((0, xs), (half, ys)):
            ang = p[:, None] * inv
            c, s_ = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
            a_, b_ = t[..., o : o + half // 2], t[..., o + half // 2 : o + half]
            out[..., o : o + half // 2] = a_ * c - b_ * s_
            out[..., o + half // 2 : o + half] = a_ * s_ + b_ * c
        return out

    def lin(l, name, x):
        g = lambda s_, d: float(np.ravel(w[f"v.blk.{l}.{name}.{s_}"])[0]) if f"v.blk.{l}.{name}.{s_}" in w else d
        x = np.clip(x, g("input_min", -np.inf), g("input_max", np.inf))
        return np.clip(x @ w[f"v.blk.{l}.{name}.weight"].T, g("output_min", -np.inf), g("output_max", np.inf))

    for l in range(nl):
        g = lambda s_: w[f"v.blk.{l}.{s_}.weight"]
        h = rms(x, g("ln1"))
        q = rot(rms(lin(l, "attn_q", h).reshape(n, nh, dh), g("attn_q_norm")))
        kk = rot(rms(lin(l, "attn_k", h).reshape(n, nh, dh), g("attn_k_norm")))
        v = rms(lin(l, "attn_v", h).reshape(n, nh, dh))
        out = np.empty_like(q)
        for hd in range(nh):
            sc = q[:, hd] @ kk[:, hd].T  # q and k are normed: no 1/sqrt(dh)
            sc = np.exp(sc - sc.max(-1, keepdims=True))
            out[:, hd] = (sc / sc.sum(-1, keepdims=True)) @ v[:, hd]
        x = x + rms(lin(l, "attn_out", out.reshape(n, e)), g("attn_post_norm"))
        h = rms(x, g("ln2"))
        f = lin(l, "ffn_down", gelu_tanh(lin(l, "ffn_gate", h)) * lin(l, "ffn_up", h))
        x = x + rms(f, g("ffn_post_norm"))
    y = x.reshape(ph // k, k, pw // k, k, e).mean(axis=(1, 3)).reshape(-1, e) * np.sqrt(e)
    if "v.std_bias" in w:
        y = (y - w["v.std_bias"]) * w["v.std_scale"]
    return rms(y) @ w["mm.input_projection.weight"].T


def encode(meta, w, px, width=None, height=None):
    proj = meta.get("clip.vision.projector_type") or meta["clip.projector_type"]
    if proj == "gemma4v":
        return encode_gemma4(meta, w, px, width, height)
    if proj == "qwen3vl_merger":
        return encode_qwen3vl(meta, w, px, width, height)
    assert proj == "gemma3", proj
    size = int(scalar(meta, "clip.vision.image_size"))
    patch = int(scalar(meta, "clip.vision.patch_size"))
    e = int(scalar(meta, "clip.vision.embedding_length"))
    nh = int(scalar(meta, "clip.vision.attention.head_count"))
    nl = int(scalar(meta, "clip.vision.block_count"))
    eps = float(scalar(meta, "clip.vision.attention.layer_norm_epsilon", 1e-6))
    side = size // patch
    dh = e // nh
    px = px.reshape(3, side, patch, side, patch).transpose(1, 3, 0, 2, 4).reshape(side * side, 3 * patch * patch)
    x = px.astype(np.float64) @ w["v.patch_embd.weight"].reshape(e, -1).T.astype(np.float64)
    x = x + w["v.patch_embd.bias"] + w["v.position_embd.weight"]
    for l in range(nl):
        g = lambda s: w[f"v.blk.{l}.{s}"]
        up_w, up_b, down_w, down_b = g("ffn_up.weight"), g("ffn_up.bias"), g("ffn_down.weight"), g("ffn_down.bias")
        if down_w.shape[0] != e:  # numpy [out, in]: "down" must give back the width e
            up_w, up_b, down_w, down_b = down_w, down_b, up_w, up_b
        h = layer_norm(x, g("ln1.weight"), g("ln1.bias"), eps)
        q = (h @ g("attn_q.weight").T + g("attn_q.bias")).reshape(-1, nh, dh)
        k = (h @ g("attn_k.weight").T + g("attn_k.bias")).reshape(-1, nh, dh)
        v = (h @ g("attn_v.weight").T + g("attn_v.bias")).reshape(-1, nh, dh)
        out = np.empty_like(q)
        for hd in range(nh):
            s = q[:, hd] @ k[:, hd].T / np.sqrt(dh)
            s = np.exp(s - s.max(-1, keepdims=True))
            out[:, hd] = (s / s.sum(-1, keepdims=True)) @ v[:, hd]
        x = x + out.reshape(-1, e) @ g("attn_out.weight").T + g("attn_out.bias")
        h = layer_norm(x, g("ln2.weight"), g("ln2.bias"), eps)
        x = x + gelu_tanh(h @ up_w.T + up_b) @ down_w.T + down_b
    x = layer_norm(x, w["v.post_ln.weight"], w["v.post_ln.bias"], eps)
    k = int(scalar(meta, "clip.vision.projector.scale_factor", 0) or round(side / 16))
    n = side // k
    y = x.reshape(n, k, n, k, e).mean(axis=(1, 3)).reshape(n * n, e)
    y = y / np.sqrt((y ** 2).mean(-1, keepdims=True) + eps) * w["mm.soft_emb_norm.weight"]
    return y @ w["mm.input_projection.weight"]


def main():
    meta, w = load(sys.argv[1])
    px = np.fromfile(sys.argv[2], dtype="<f4")
    wh = [int(v) for v in sys.argv[4:6]] or [None, None]
    out = encode(meta, w, px, *wh).astype("<f4")
    out.tofile(sys.argv[3])
    print(f"{out.shape[0]} image words of {out.shape[1]}")


if __name__ == "__main__":
    main()
