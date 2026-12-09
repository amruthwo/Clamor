#!/usr/bin/env python3
"""Write a tiny random-weight image encoder ("mmproj" GGUF, f32) for engine tests.

    gen_tiny_vision.py OUT.gguf --out-dim 64 [--proj gemma3] [--seed 0] [--scale 1]

gemma3: a SigLIP-style encoder as in Gemma 3's mmproj files (same tensor names, the ffn_up/ffn_down
names swapped as some conversions wrote them), 112x112 pictures in 14x14 patches (8x8 patches),
pooled 2x2 (clip.vision.projector.scale_factor) into 16 image words of OUT_DIM.

qwen3vl: as Qwen3-VL's mmproj files (qwen3vl_merger): 8x8 patches seen as two frames (two
kernels), fused qkv, learned positions for a 64x64 picture (stretched to other sizes), 2x2
patches merged per image word, 3 layers of which 0 and 2 also give "deepstack" rows: each image
word's row is 3 x OUT_DIM.
gemma4: as Gemma 4's mmproj files (gemma4v): 8x8 patches without bias, column and row position
tables, 2 RMS-normed blocks with q/k norms, clamped linear layers and a gated GELU, 3x3 squares
of patches averaged into image words, a final standardization and projection to OUT_DIM.
tools/ref_vision.py is the matching reference.
"""
import argparse

import gguf
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("out")
p.add_argument("--out-dim", type=int, default=64)
p.add_argument("--proj", choices=["gemma3", "qwen3vl", "gemma4"], default="gemma3")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--no-deepstack", action="store_true", help="qwen3vl: no deepstack layers (as Qwen3.5/3.6's encoder)")
p.add_argument("--scale", type=float, default=1.0, help="multiply the image words (the projection) by this: bigger words sway a tiny model's reply")
a = p.parse_args()
rng = np.random.default_rng(a.seed)

SIZE, PATCH, E, H, FF, L, MERGE = 112, 14, 32, 4, 48, 2, 2
if a.proj == "qwen3vl":
    SIZE, PATCH, L = 64, 8, 3
DEEP = [] if a.no_deepstack else [0, 2]
side = SIZE // PATCH


def w(*shape, s=None):
    s = s if s is not None else 1 / np.sqrt(shape[-1])
    return (rng.standard_normal(shape) * s).astype(np.float32)


if a.proj == "gemma4":
    PATCH, POS, L = 8, 64, 2
    wr = gguf.GGUFWriter(a.out, "clip")
    wr.add_bool("clip.has_vision_encoder", True)
    wr.add_string("clip.vision.projector_type", "gemma4v")
    wr.add_uint32("clip.vision.image_size", 224)
    wr.add_uint32("clip.vision.patch_size", PATCH)
    wr.add_uint32("clip.vision.embedding_length", E)
    wr.add_uint32("clip.vision.feed_forward_length", FF)
    wr.add_uint32("clip.vision.projection_dim", a.out_dim)
    wr.add_uint32("clip.vision.block_count", L)
    wr.add_uint32("clip.vision.attention.head_count", H)
    wr.add_float32("clip.vision.attention.layer_norm_epsilon", 1e-6)
    wr.add_array("clip.vision.image_mean", [0.0, 0.0, 0.0])
    wr.add_array("clip.vision.image_std", [1.0, 1.0, 1.0])
    dh = E // H
    t = {
        "v.patch_embd.weight": w(E, 3, PATCH, PATCH, s=0.05),
        # [2, positions, E]: the column table, then the row table.
        "v.position_embd.weight": w(2, POS, E, s=0.5),
        "v.std_bias": w(E, s=0.5),
        "v.std_scale": 1 + w(E, s=0.1),
        "mm.input_projection.weight": w(a.out_dim, E, s=a.scale / np.sqrt(E)),
    }
    for l in range(L):
        b = f"v.blk.{l}."
        for n in ["ln1", "ln2", "attn_post_norm", "ffn_post_norm"]:
            t[b + n + ".weight"] = 1 + w(E, s=0.1)
        for n in ["attn_q_norm", "attn_k_norm"]:
            t[b + n + ".weight"] = 1 + w(dh, s=0.1)
        shapes = {"attn_q": (E, E), "attn_k": (E, E), "attn_v": (E, E), "attn_out": (E, E), "ffn_gate": (FF, E), "ffn_up": (FF, E), "ffn_down": (E, FF)}
        for n, sh in shapes.items():
            t[b + n + ".weight"] = w(*sh)
            # Limits that bite on some values (the clamps are part of the model).
            t[b + n + ".input_min"] = np.array([-1.5], dtype=np.float32)
            t[b + n + ".input_max"] = np.array([1.5], dtype=np.float32)
            t[b + n + ".output_min"] = np.array([-2.0], dtype=np.float32)
            t[b + n + ".output_max"] = np.array([2.0], dtype=np.float32)
    for n, v in t.items():
        wr.add_tensor(n, v)
    wr.write_header_to_file()
    wr.write_kv_data_to_file()
    wr.write_tensors_to_file()
    wr.close()
    raise SystemExit

if a.proj == "qwen3vl":
    wr = gguf.GGUFWriter(a.out, "clip")
    wr.add_string("clip.projector_type", "qwen3vl_merger")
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
    wr.add_uint32("clip.vision.spatial_merge_size", MERGE)
    wr.add_array("clip.vision.is_deepstack_layers", [l in DEEP for l in range(L)])
    M = E * MERGE * MERGE
    t = {
        "v.patch_embd.weight": w(E, 3, PATCH, PATCH, s=0.05),
        "v.patch_embd.weight.1": w(E, 3, PATCH, PATCH, s=0.05),
        "v.patch_embd.bias": w(E, s=0.1),
        "v.position_embd.weight": w(side * side, E, s=1.0),
        "v.post_ln.weight": 1 + w(E, s=0.1),
        "v.post_ln.bias": w(E, s=0.1),
        "mm.0.weight": w(M, M),
        "mm.0.bias": w(M, s=0.1),
        "mm.2.weight": w(a.out_dim, M, s=a.scale / np.sqrt(M)),
        "mm.2.bias": w(a.out_dim, s=0.1 * a.scale),
    }
    for l in range(L):
        b = f"v.blk.{l}."
        for n in ["ln1", "ln2"]:
            t[b + n + ".weight"] = 1 + w(E, s=0.1)
            t[b + n + ".bias"] = w(E, s=0.1)
        t[b + "attn_qkv.weight"] = w(3 * E, E)
        t[b + "attn_qkv.bias"] = w(3 * E, s=0.1)
        t[b + "attn_out.weight"] = w(E, E)
        t[b + "attn_out.bias"] = w(E, s=0.1)
        t[b + "ffn_up.weight"] = w(FF, E)
        t[b + "ffn_up.bias"] = w(FF, s=0.1)
        t[b + "ffn_down.weight"] = w(E, FF)
        t[b + "ffn_down.bias"] = w(E, s=0.1)
        if l in DEEP:
            d = f"v.deepstack.{l}."
            t[d + "norm.weight"] = 1 + w(M, s=0.1)
            t[d + "norm.bias"] = w(M, s=0.1)
            t[d + "fc1.weight"] = w(M, M)
            t[d + "fc1.bias"] = w(M, s=0.1)
            t[d + "fc2.weight"] = w(a.out_dim, M, s=a.scale / np.sqrt(M))
            t[d + "fc2.bias"] = w(a.out_dim, s=0.1 * a.scale)
    for n, v in t.items():
        wr.add_tensor(n, v)
    wr.write_header_to_file()
    wr.write_kv_data_to_file()
    wr.write_tensors_to_file()
    wr.close()
    raise SystemExit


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
