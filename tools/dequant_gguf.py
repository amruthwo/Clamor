#!/usr/bin/env python3
"""Write an f32 copy of a GGUF (every tensor dequantized; metadata copied).

Usage: dequant_gguf.py IN.gguf OUT.gguf [--layers N]
--layers N keeps only the first N layers (a smaller, still valid model): an exact check of a real
model's layers on a machine without the memory for all of them as f32.
Used to check the engine against tools/ref_forward.py without quantization noise: with f32
weights the two must agree to ~1e-5, so any larger difference is a real bug.
"""
import sys
import numpy as np
import gguf

src, dst = sys.argv[1], sys.argv[2]
keep = int(sys.argv[sys.argv.index("--layers") + 1]) if "--layers" in sys.argv else None
r = gguf.GGUFReader(src)
arch = r.fields["general.architecture"].contents()
def kept(name):
    if keep is None or not name.startswith("blk."):
        return True
    return int(name.split(".")[1]) < keep
w = gguf.GGUFWriter(dst, arch)
for k, f in r.fields.items():
    if k.startswith("GGUF.") or k in ("general.architecture", "general.file_type"):
        continue
    vtype = f.types[0]
    sub = f.types[-1] if vtype == gguf.GGUFValueType.ARRAY else None
    value = keep if (keep is not None and k == f"{arch}.block_count") else f.contents()
    w.add_key_value(k, value, vtype, sub)
w.add_file_type(gguf.LlamaFileType.ALL_F32)
for t in r.tensors:
    if not kept(t.name):
        continue
    if t.tensor_type in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
        x = np.array(t.data, dtype=np.float32)
    else:
        x = gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float32)
    w.add_tensor(t.name, x.reshape(tuple(reversed(t.shape.tolist()))))
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print(f"wrote {dst}")
