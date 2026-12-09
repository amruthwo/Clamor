#!/usr/bin/env python3
"""Build crates/clamor-node/src/catalog.json: the models Clamor's model picker offers.

The list below is curated (name, maker, licence, a line about it, the Hugging Face repository).
Everything else is read from the real files, not typed in:
  - sizes and SHA-256 of each quantization, from Hugging Face's file listing (downloads are
    checked against these, and the catalog ships inside Clamor's signed releases);
  - the GGUF header of one file per model (only its first megabytes are downloaded):
    architecture, tokenizer, layers and widths (for speed predictions), context length,
    parameter count, and what its chat template supports (tools, thinking).
Whether Clamor can run a model is decided by clamor-node from the architecture and tokenizer
(the engine's lists), so the catalog stays true as the engine learns more.

Usage: tools/build-catalog.py   (network; a few hundred MB of headers; commit catalog.json)
"""
import json
import struct
import sys
import urllib.request
from pathlib import Path

HF = "https://huggingface.co"
QUANTS = ["Q8_0", "Q4_K_M"]
# Not the model: vision projectors, draft and multi-token-prediction heads, importance matrices
# (repositories hold them next to the model, often with the same quantization in the name).
HELPERS = ("mmproj", "mtp-", "dflash", "dspark", "imatrix", "draft")

# id, name, maker, licence, about, repo, extra capabilities (not visible in the chat template)
MODELS = [
    # Small: one laptop or phone.
    ("smollm2-360m", "SmolLM2 360M Instruct", "Hugging Face", "Apache-2.0", "Tiny and very fast; good for trying Clamor out.", "HuggingFaceTB/SmolLM2-360M-Instruct-GGUF", []),
    ("qwen3.5-0.8b", "Qwen3.5 0.8B", "Alibaba Qwen", "Apache-2.0", "Tiny and quick, with tools and switchable thinking.", "unsloth/Qwen3.5-0.8B-GGUF", ["vision"]),
    ("lfm2.5-1.2b", "LFM2.5 1.2B Instruct", "Liquid AI", "LFM Open License v1.0", "Small and very fast, even on a phone; uses tools.", "LiquidAI/LFM2.5-1.2B-Instruct-GGUF", []),
    ("llama-3.2-1b", "Llama 3.2 1B Instruct", "Meta", "Llama 3.2 Community License", "Small and quick all-rounder.", "bartowski/Llama-3.2-1B-Instruct-GGUF", []),
    ("hunyuan-1.8b", "Hunyuan 1.8B Instruct", "Tencent", "Tencent Hunyuan Community License (not valid in the EU, UK or South Korea)", "Small model that thinks before answering; uses tools.", "bartowski/tencent_Hunyuan-1.8B-Instruct-GGUF", []),
    ("qwen3.5-2b", "Qwen3.5 2B", "Alibaba Qwen", "Apache-2.0", "Small and quick, with tools and switchable thinking.", "unsloth/Qwen3.5-2B-GGUF", ["vision"]),
    ("qwen3-vl-2b", "Qwen3-VL 2B Instruct", "Alibaba Qwen", "Apache-2.0", "Small and quick; looks at pictures and reads text in them.", "Qwen/Qwen3-VL-2B-Instruct-GGUF", ["vision"]),
    ("gemma-4-e2b", "Gemma 4 E2B", "Google", "Apache-2.0", "Made for phones and laptops; thinks when asked, uses tools.", "unsloth/gemma-4-E2B-it-GGUF", ["vision"]),
    ("llama-3.2-3b", "Llama 3.2 3B Instruct", "Meta", "Llama 3.2 Community License", "A good everyday model for one laptop.", "bartowski/Llama-3.2-3B-Instruct-GGUF", []),
    ("smollm3-3b", "SmolLM3 3B", "Hugging Face", "Apache-2.0", "Small, fully open model with switchable thinking and tools.", "ggml-org/SmolLM3-3B-GGUF", []),
    ("phi-4-mini", "Phi-4 mini Instruct", "Microsoft", "MIT", "Small and good at reasoning and maths; uses tools.", "unsloth/Phi-4-mini-instruct-GGUF", []),
    ("qwen3.5-4b", "Qwen3.5 4B", "Alibaba Qwen", "Apache-2.0", "Strong small model with tools and switchable thinking.", "unsloth/Qwen3.5-4B-GGUF", ["vision"]),
    ("qwen3-4b-2507", "Qwen3 4B Instruct 2507", "Alibaba Qwen", "Apache-2.0", "Strong small model that answers straight away; uses tools.", "lmstudio-community/Qwen3-4B-Instruct-2507-GGUF", []),
    ("qwen3-vl-4b", "Qwen3-VL 4B Instruct", "Alibaba Qwen", "Apache-2.0", "Looks at pictures, screenshots and documents; uses tools.", "Qwen/Qwen3-VL-4B-Instruct-GGUF", ["vision"]),
    ("gemma-4-e4b", "Gemma 4 E4B", "Google", "Apache-2.0", "Capable for its size; thinks when asked, uses tools.", "unsloth/gemma-4-E4B-it-GGUF", ["vision"]),
    ("qwen2.5-coder-7b", "Qwen2.5 Coder 7B Instruct", "Alibaba Qwen", "Apache-2.0", "Writes and explains code; good for completion as you type.", "bartowski/Qwen2.5-Coder-7B-Instruct-GGUF", ["code"]),
    # Medium: one strong device, or two.
    ("hunyuan-7b", "Hunyuan 7B Instruct", "Tencent", "Tencent Hunyuan Community License (not valid in the EU, UK or South Korea)", "Thinks before answering; long context, uses tools.", "bartowski/tencent_Hunyuan-7B-Instruct-GGUF", []),
    ("llama-3.1-8b", "Llama 3.1 8B Instruct", "Meta", "Llama 3.1 Community License", "Capable all-rounder; uses tools.", "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF", []),
    ("qwen3-vl-8b", "Qwen3-VL 8B Instruct", "Alibaba Qwen", "Apache-2.0", "Strong at pictures, charts and documents; uses tools.", "Qwen/Qwen3-VL-8B-Instruct-GGUF", ["vision"]),
    ("granite-4.2-8b", "Granite 4.2 8B", "IBM", "Apache-2.0", "Business-minded all-rounder with tools and thinking.", "lmstudio-community/granite-4.2-8b-GGUF", []),
    ("lfm2.5-8b-a1b", "LFM2.5 8B-A1B", "Liquid AI", "LFM Open License v1.0", "Mixture of experts: an 8B model as quick as a 1B one.", "LiquidAI/LFM2.5-8B-A1B-GGUF", []),
    ("qwen3.5-9b", "Qwen3.5 9B", "Alibaba Qwen", "Apache-2.0", "Tools and switchable thinking; noticeably smarter.", "unsloth/Qwen3.5-9B-GGUF", ["vision"]),
    ("deepseek-r1-distill-qwen-7b", "DeepSeek R1 Distill Qwen 7B", "DeepSeek", "MIT", "Thinks step by step before answering.", "bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF", ["thinking"]),
    ("gemma-4-12b", "Gemma 4 12B", "Google", "Apache-2.0", "Strong all-rounder; thinks when asked, uses tools.", "unsloth/gemma-4-12B-it-GGUF", []),
    ("phi-4", "Phi-4", "Microsoft", "MIT", "Good at reasoning, maths and code.", "unsloth/phi-4-GGUF", []),
    ("gpt-oss-20b", "gpt-oss 20B", "OpenAI", "Apache-2.0", "OpenAI's open model: thinks (Less, Normal or More), uses tools; quick for its size.", "unsloth/gpt-oss-20b-GGUF", []),
    ("qwen2.5-coder-14b", "Qwen2.5 Coder 14B Instruct", "Alibaba Qwen", "Apache-2.0", "Writes and explains code; stronger.", "bartowski/Qwen2.5-Coder-14B-Instruct-GGUF", ["code"]),
    # Large: needs the swarm.
    ("mistral-small-3.2", "Mistral Small 3.2 24B Instruct", "Mistral AI", "Apache-2.0", "Fast, capable mid-size model; uses tools.", "unsloth/Mistral-Small-3.2-24B-Instruct-2506-GGUF", []),
    ("devstral-small", "Devstral Small 2507", "Mistral AI", "Apache-2.0", "Made for coding agents: reads code, uses tools.", "unsloth/Devstral-Small-2507-GGUF", ["code"]),
    ("lfm2.5-24b-a2b", "LFM2.5 24B-A2B", "Liquid AI", "LFM Open License v1.0", "Mixture of experts: big knowledge, small-model speed.", "LiquidAI/LFM2.5-24B-A2B-GGUF", []),
    ("gemma-4-26b-a4b", "Gemma 4 26B-A4B", "Google", "Apache-2.0", "Mixture of experts: strong and quick; thinks when asked, uses tools.", "unsloth/gemma-4-26B-A4B-it-GGUF", ["vision"]),
    ("qwen3.6-27b", "Qwen3.6 27B", "Alibaba Qwen", "Apache-2.0", "Very capable; tools and switchable thinking.", "unsloth/Qwen3.6-27B-GGUF", ["vision"]),
    ("qwen3.8-27b", "Qwen3.8 27B", "Alibaba Qwen", "Apache-2.0", "Very capable; thinks (Less, Normal or More), uses tools.", "unsloth/Qwen3.8-27B-GGUF", ["vision"]),
    ("qwen3-30b-a3b-2507", "Qwen3 30B-A3B Instruct 2507", "Alibaba Qwen", "Apache-2.0", "Mixture of experts: strong, and quick once split.", "unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF", []),
    ("qwen3-coder-30b-a3b", "Qwen3 Coder 30B-A3B Instruct", "Alibaba Qwen", "Apache-2.0", "One of the best open coding models; uses tools.", "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF", ["code"]),
    ("qwen3-vl-30b-a3b", "Qwen3-VL 30B-A3B Instruct", "Alibaba Qwen", "Apache-2.0", "Mixture of experts: sees pictures, strong and quick once split.", "Qwen/Qwen3-VL-30B-A3B-Instruct-GGUF", ["vision"]),
    ("gemma-4-31b", "Gemma 4 31B", "Google", "Apache-2.0", "Google's strongest open model; needs a well-stocked swarm.", "unsloth/gemma-4-31B-it-GGUF", ["vision"]),
    ("qwen3.6-35b-a3b", "Qwen3.6 35B-A3B", "Alibaba Qwen", "Apache-2.0", "Mixture of experts: very capable and quick for its size.", "ggml-org/Qwen3.6-35B-A3B-GGUF", ["vision"]),
    ("qwen4-35b-a3b", "Qwen4 35B-A3B", "Alibaba Qwen", "Apache-2.0", "Newest Qwen: thinks (Less, Normal or More), uses tools. 36 GB.", "lmstudio-community/Qwen4-35B-A3B-GGUF", []),
    ("llama-3.3-70b", "Llama 3.3 70B Instruct", "Meta", "Llama 3.3 Community License", "Large and strong; needs a swarm with lots of memory.", "bartowski/Llama-3.3-70B-Instruct-GGUF", []),
    # Older picks still worth having.
    ("qwen3-0.6b", "Qwen3 0.6B", "Alibaba Qwen", "Apache-2.0", "Tiny; also speeds up bigger Qwen3 models as their draft (see Speculative decoding).", "Qwen/Qwen3-0.6B-GGUF", ["thinking"]),
    ("qwen3-8b", "Qwen3 8B", "Alibaba Qwen", "Apache-2.0", "Tools and switchable thinking.", "Qwen/Qwen3-8B-GGUF", ["thinking"]),
    ("qwen2.5-7b", "Qwen2.5 7B Instruct", "Alibaba Qwen", "Apache-2.0", "Strong for its size: writing, reasoning, many languages.", "bartowski/Qwen2.5-7B-Instruct-GGUF", []),
    ("gemma-3-4b", "Gemma 3 4B", "Google", "Gemma Terms of Use", "Small all-rounder that can look at pictures.", "bartowski/google_gemma-3-4b-it-GGUF", ["vision"]),
    ("gemma-3-12b", "Gemma 3 12B", "Google", "Gemma Terms of Use", "Strong all-rounder that can look at pictures.", "bartowski/google_gemma-3-12b-it-GGUF", ["vision"]),
    # Embedding models: they turn text into vectors for search (/v1/embeddings, long documents in
    # chats); they cannot chat.
    ("embeddinggemma-300m", "EmbeddingGemma 300M", "Google", "Gemma Terms of Use", "Tiny and fast search vectors, 100+ languages; runs on a phone (not a chat model).", "ggml-org/embeddinggemma-300M-GGUF", ["embedding"]),
    ("qwen3-embedding-0.6b", "Qwen3 Embedding 0.6B", "Alibaba Qwen", "Apache-2.0", "Small, strong search vectors for text and code, 100+ languages (not a chat model).", "Qwen/Qwen3-Embedding-0.6B-GGUF", ["embedding"]),
    ("qwen3-embedding-4b", "Qwen3 Embedding 4B", "Alibaba Qwen", "Apache-2.0", "More accurate search vectors for text and code (not a chat model).", "Qwen/Qwen3-Embedding-4B-GGUF", ["embedding"]),
    ("qwen3-embedding-8b", "Qwen3 Embedding 8B", "Alibaba Qwen", "Apache-2.0", "The most accurate search vectors here (not a chat model).", "Qwen/Qwen3-Embedding-8B-GGUF", ["embedding"]),
]


def get_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "clamor-catalog"}), timeout=60) as r:
        return json.load(r)


class Stream:
    """Reads a remote file from the start, only as far as needed."""

    def __init__(self, url):
        self.r = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "clamor-catalog"}), timeout=60)
        self.buf = b""
        self.read_total = 0

    def take(self, n):
        while len(self.buf) < n:
            chunk = self.r.read(max(n - len(self.buf), 1 << 20))
            if not chunk:
                raise EOFError("file ended inside the header")
            self.buf += chunk
            self.read_total += len(chunk)
            if self.read_total > 256 << 20:
                raise RuntimeError("header larger than 256 MB?")
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def close(self):
        self.r.close()


SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def gguf_header(url):
    """The key/values a GGUF file starts with, and its parameter count (from the tensor list)."""
    s = Stream(url)
    try:
        u32 = lambda: struct.unpack("<I", s.take(4))[0]
        u64 = lambda: struct.unpack("<Q", s.take(8))[0]
        string = lambda: s.take(u64()).decode("utf-8", "replace")

        def value(t, keep):
            if t in SCALARS:
                fmt = SCALARS[t]
                return struct.unpack(fmt, s.take(struct.calcsize(fmt)))[0]
            if t == 8:
                return string()
            if t == 9:
                it, n = u32(), u64()
                if it in SCALARS and not keep:
                    s.take(struct.calcsize(SCALARS[it]) * n)
                    return None
                items = [value(it, keep) for _ in range(n)]
                return items if keep else None
            raise ValueError(f"unknown GGUF type {t}")

        if s.take(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        u32()  # version
        n_tensors, n_kv = u64(), u64()
        kv = {}
        for _ in range(n_kv):
            k = string()
            t = u32()
            v = value(t, keep=not k.startswith("tokenizer.ggml.") or k == "tokenizer.ggml.pre")
            if v is not None:
                kv[k] = v
        params = 0
        for _ in range(n_tensors):
            string()
            dims = [u64() for _ in range(u32())]
            u32(), u64()  # type, offset
            n = 1
            for d in dims:
                n *= d
            params += n
        return kv, params
    finally:
        s.close()


def main():
    out, problems = [], []
    for mid, name, maker, licence, about, repo, extra in MODELS:
        try:
            tree = get_json(f"{HF}/api/models/{repo}/tree/main")
        except Exception as e:
            problems.append(f"{repo}: {e}")
            continue
        files = []
        for q in QUANTS:
            cand = [f for f in tree if f["type"] == "file" and f["path"].lower().endswith(f"{q.lower()}.gguf") and "/" not in f["path"] and "-of-" not in f["path"] and "lfs" in f
                    and not any(h in f["path"].lower() for h in HELPERS)]
            if cand:
                f = min(cand, key=lambda f: len(f["path"]))
                files.append({"quant": q, "file": f["path"], "size": f["lfs"]["size"], "sha256": f["lfs"]["oid"]})
        if not files:
            problems.append(f"{repo}: no single-file {'/'.join(QUANTS)} GGUF")
            continue
        # Models that see pictures: their image encoder ("mmproj"), downloaded with them. f16 (the
        # one Clamor is checked with), else bf16 (also checked), else whatever there is.
        encoder = None
        if "vision" in extra:
            mm = [f for f in tree if f["type"] == "file" and "/" not in f["path"] and f["path"].lower().startswith("mmproj") and f["path"].endswith(".gguf") and "lfs" in f]
            low = lambda f: f["path"].lower()
            pick = [f for f in mm if "f16" in low(f) and "bf16" not in low(f)] or [f for f in mm if "bf16" in low(f)] or mm
            if not pick:
                problems.append(f"{repo}: no mmproj file for a model marked vision")
                continue
            f = min(pick, key=lambda f: len(f["path"]))
            quant = next((q for q in ("bf16", "f16", "f32", "q8_0") if q in low(f)), "f16")
            encoder = {"quant": quant, "file": f["path"], "size": f["lfs"]["size"], "sha256": f["lfs"]["oid"]}
        smallest = min(files, key=lambda f: f["size"])
        try:
            kv, params = gguf_header(f"{HF}/{repo}/resolve/main/{smallest['file']}")
        except Exception as e:
            problems.append(f"{repo}: reading the header: {e}")
            continue
        arch = kv.get("general.architecture", "")
        a = lambda k, d=None: kv.get(f"{arch}.{k}", d)
        tmpl = kv.get("tokenizer.chat_template", "") or ""
        caps = set(extra)
        if "tools" in tmpl:
            caps.add("tools")
        if "<think>" in tmpl or "enable_thinking" in tmpl or "reasoning_effort" in tmpl:
            caps.add("thinking")
        if a("pooling_type") is not None or arch in ("bert", "nomic-bert"):
            # Only vectors: its chat template (Qwen3-Embedding keeps Qwen3's) is never used.
            caps = {"embedding"}
        n_head, n_head_kv, n_embd = a("attention.head_count", 0), a("attention.head_count_kv"), a("embedding_length", 0)
        head_kv = n_head_kv if isinstance(n_head_kv, int) else n_head
        out.append({
            "id": mid, "name": name, "maker": maker, "license": licence, "about": about, "repo": repo,
            "arch": arch, "tokenizer_pre": kv.get("tokenizer.ggml.pre", "gpt2"),
            "params_b": round(params / 1e9, 2), "n_layers": a("block_count", 0), "hidden_dim": n_embd,
            "kv_ratio": round(head_kv / n_head, 4) if n_head else 1.0,
            "context": a("context_length", 0), "caps": sorted(caps), "files": files,
        })
        if encoder:
            out[-1]["encoder"] = encoder
        print(f"{mid}: {arch}/{out[-1]['tokenizer_pre']} {out[-1]['params_b']}B, {out[-1]['n_layers']} layers, caps {sorted(caps)}, {[f['quant'] for f in files]}", file=sys.stderr)
    dest = Path(__file__).resolve().parent.parent / "crates/clamor-node/src/catalog.json"
    dest.write_text(json.dumps({"generated_by": "tools/build-catalog.py", "models": out}, indent=1) + "\n")
    print(f"wrote {dest}: {len(out)} models", file=sys.stderr)
    if problems:
        print("PROBLEMS:\n  " + "\n  ".join(problems), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
