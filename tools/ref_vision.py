#!/usr/bin/env python3
"""Numpy reference for Clamor's image encoders (crates/clamor-engine-ggml/src/vision.rs).

    ref_vision.py MMPROJ.gguf PIXELS.f32 OUT.f32

PIXELS.f32: the encoder's input as Clamor prepares it (raw little-endian f32, channel-planar
[3][size][size], already normalized). OUT.f32: the image words, [n_tokens][out_dim].

Gemma 3 (SigLIP): 14x14 patches, learned positions, pre-norm transformer blocks (LayerNorm,
attention both ways, GELU-tanh MLP), post LayerNorm, 4x4 average pooling, RMS norm, projection.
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


def encode(meta, w, px):
    proj = meta["clip.projector_type"]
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
    out = encode(meta, w, px).astype("<f4")
    out.tofile(sys.argv[3])
    print(f"{out.shape[0]} image words of {out.shape[1]}")


if __name__ == "__main__":
    main()
