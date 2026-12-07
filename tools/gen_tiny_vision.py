#!/usr/bin/env python3
"""Write a tiny random-weight image encoder ("mmproj" GGUF, f32) for engine tests.

    gen_tiny_vision.py OUT.gguf --out-dim 64 [--proj gemma3] [--seed 0] [--scale 1]

gemma3: a SigLIP-style encoder as in Gemma 3's mmproj files (same tensor names, the ffn_up/ffn_down
names swapped as some conversions wrote them), 112x112 pictures in 14x14 patches (8x8 patches),
pooled 2x2 (clip.vision.projector.scale_factor) into 16 image words of OUT_DIM.
tools/ref_vision.py is the matching reference.
"""
import argparse

import gguf
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("out")
p.add_argument("--out-dim", type=int, default=64)
p.add_argument("--proj", choices=["gemma3"], default="gemma3")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--scale", type=float, default=1.0, help="multiply the image words (the projection) by this: bigger words sway a tiny model's reply")
a = p.parse_args()
rng = np.random.default_rng(a.seed)

SIZE, PATCH, E, H, FF, L, MERGE = 112, 14, 32, 4, 48, 2, 2
side = SIZE // PATCH


def w(*shape, s=None):
    s = s if s is not None else 1 / np.sqrt(shape[-1])
    return (rng.standard_normal(shape) * s).astype(np.float32)


wr = gguf.GGUFWriter(a.out, "clip")
wr.add_string("clip.projector_type", a.proj)
wr.add_bool("clip.has_vision_encoder", True)
wr.add_bool("clip.use_gelu", True)
wr.add_uint32("clip.vision.image_size", SIZE)
wr.add_uint32("clip.vision.patch_size", PATCH)
wr.add_uint32("clip.vision.embedding_length", E)
wr.add_uint32("clip.vision.feed_forward_length", FF)
wr.add_uint32("clip.vision.projection_dim", a.out_dim)
wr.add_uint32("clip.vision.block_count", L)
wr.add_uint32("clip.vision.attention.head_count", H)
wr.add_float32("clip.vision.attention.layer_norm_epsilon", 1e-6)
wr.add_array("clip.vision.image_mean", [0.5, 0.5, 0.5])
wr.add_array("clip.vision.image_std", [0.5, 0.5, 0.5])
wr.add_uint32("clip.vision.projector.scale_factor", MERGE)

# numpy shapes are [out, in] (ggml's ne reversed); the patch kernel is [E, 3, PATCH, PATCH].
t = {
    "v.patch_embd.weight": w(E, 3, PATCH, PATCH, s=0.05),
    "v.patch_embd.bias": w(E, s=0.1),
    # Large, as in real SigLIP rows (values in the hundreds): GPUs' sums are tested on them.
    "v.position_embd.weight": w(side * side, E, s=1.0),
    "v.post_ln.weight": 1 + w(E, s=0.1),
    "v.post_ln.bias": w(E, s=0.1),
    "mm.soft_emb_norm.weight": 1 + w(E, s=0.1),
    "mm.input_projection.weight": w(E, a.out_dim, s=a.scale / np.sqrt(E)),
}
for l in range(L):
    b = f"v.blk.{l}."
    for n in ["ln1", "ln2"]:
        t[b + n + ".weight"] = 1 + w(E, s=0.1)
        t[b + n + ".bias"] = w(E, s=0.1)
    for n in ["attn_q", "attn_k", "attn_v", "attn_out"]:
        t[b + n + ".weight"] = w(E, E)
        t[b + n + ".bias"] = w(E, s=0.1)
    # Swapped names, as in Gemma 3's files: "ffn_down" widens, "ffn_up" narrows.
    t[b + "ffn_down.weight"] = w(FF, E)
    t[b + "ffn_down.bias"] = w(FF, s=0.1)
    t[b + "ffn_up.weight"] = w(E, FF)
    t[b + "ffn_up.bias"] = w(E, s=0.1)
for n, v in t.items():
    wr.add_tensor(n, v)
wr.write_header_to_file()
wr.write_kv_data_to_file()
wr.write_tensors_to_file()
wr.close()
