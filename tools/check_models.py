#!/usr/bin/env python3
"""Check the real models Clamor claims to run, before a release, without downloading weights.

For each repository below: picks its Q4_K_M file (or the smallest model file; the first part of a
split file), downloads only the GGUF header (metadata and tensor list: a few MB, fetched with HTTP
Range requests), and runs `examples/check_model.rs` on it, which does what Clamor does before
loading weights: architecture and tokenizer supported, hyperparameters, every tensor a stage needs,
tokenizing, and the chat template (plain, tools, thinking on and off).

Usage: tools/check_models.py [REPO ...]      (default: the list below and the picker's catalog; needs network)
       tools/check_models.py --header REPO   (fetch only; print the header file's path, for tests)
Headers are kept in ~/.cache/clamor-check-models. Exit status 1 if any model fails.
"""
import json, os, struct, subprocess, sys, urllib.request
from pathlib import Path

HF = "https://huggingface.co"
UA = {"User-Agent": "clamor-check-models"}

# One repository per family and size class Clamor supports. Add a model here when support for it
# is added (and keep the list honest: a family that fails here is not supported).
MODELS = [
    "bartowski/Llama-3.2-1B-Instruct-GGUF",
    "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
    "HuggingFaceTB/SmolLM2-360M-Instruct-GGUF",
    "bartowski/Qwen2.5-7B-Instruct-GGUF",
    "bartowski/Qwen2.5-Coder-14B-Instruct-GGUF",
    "bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF",
    "bartowski/DeepSeek-R1-Distill-Llama-8B-GGUF",
    "Qwen/Qwen3-8B-GGUF",
    "lmstudio-community/Qwen3-4B-Instruct-2507-GGUF",
    "ggml-org/Qwen3.5-0.8B-GGUF",
    "ggml-org/Qwen3.5-4B-GGUF",
    "ggml-org/Qwen3.8-27B-GGUF",
    "unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF",
    "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF",
    "ggml-org/Qwen3.6-35B-A3B-GGUF",
    "unsloth/Mistral-Small-3.2-24B-Instruct-2506-GGUF",
    "unsloth/Devstral-Small-2507-GGUF",
    "unsloth/phi-4-GGUF",
    "ggml-org/SmolLM3-3B-GGUF",
    "lmstudio-community/granite-4.2-8b-GGUF",
    "unsloth/Phi-4-mini-instruct-GGUF",
    "unsloth/gpt-oss-20b-GGUF",
    "ggml-org/gemma-3-1b-it-GGUF",
    "ggml-org/gemma-3-4b-it-GGUF",
    "Qwen/Qwen3-VL-4B-Instruct-GGUF",
    "unsloth/Qwen3-VL-30B-A3B-Instruct-GGUF",
    "ggml-org/gemma-4-E2B-it-GGUF",
    "ggml-org/gemma-4-E4B-it-GGUF",
    "ggml-org/gemma-4-26B-A4B-it-GGUF",
    "ggml-org/gemma-4-31B-it-GGUF",
    "tencent/Hy-MT2-7B-GGUF",
    "bartowski/tencent_Hunyuan-7B-Instruct-GGUF",
    "bartowski/tencent_Hunyuan-1.8B-Instruct-GGUF",
    "LiquidAI/LFM2.5-1.2B-Instruct-GGUF",
    "LiquidAI/LFM2.5-8B-A1B-GGUF",
    "LiquidAI/LFM2.5-24B-A2B-GGUF",
    "lmstudio-community/Qwen4-35B-A3B-GGUF",
]

HELPERS = ("mmproj", "mtp-", "dflash", "dspark", "imatrix", "draft")


def get_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return json.load(r)


def pick_file(repo):
    tree = get_json(f"{HF}/api/models/{repo}/tree/main")
    files = [f for f in tree if f["type"] == "file" and f["path"].endswith(".gguf") and "lfs" in f
             and "/" not in f["path"] and not any(h in f["path"].lower() for h in HELPERS)]
    files = [f for f in files if "-of-" not in f["path"] or "-00001-of-" in f["path"]]
    if not files:
        raise RuntimeError("no model file")
    q4 = [f for f in files if "q4_k_m" in f["path"].lower()]
    return min(q4 or files, key=lambda f: f["lfs"]["size"])["path"]


def fetch(url, start, end):
    req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={start}-{end - 1}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def header_length(buf):
    """Where the tensor data starts, or None if `buf` ends inside the header."""
    pos = 0

    def take(n):
        nonlocal pos
        if pos + n > len(buf):
            raise EOFError
        pos += n
        return buf[pos - n:pos]

    u32 = lambda: struct.unpack("<I", take(4))[0]
    u64 = lambda: struct.unpack("<Q", take(8))[0]

    def skip_value(t):
        if t in SIZES:
            return take(SIZES[t])
        if t == 8:
            return take(u64())
        if t == 9:
            it, n = u32(), u64()
            if it in SIZES:
                take(SIZES[it] * n)
            else:
                for _ in range(n):
                    skip_value(it)
            return None
        raise ValueError(f"unknown GGUF type {t}")

    try:
        if take(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        u32()
        n_tensors, n_kv = u64(), u64()
        alignment = 32
        for _ in range(n_kv):
            key = take(u64()).decode("utf-8", "replace")
            t = u32()
            v = skip_value(t)
            if key == "general.alignment" and v is not None:
                alignment = struct.unpack("<I", v)[0]
        for _ in range(n_tensors):
            take(u64())
            for _ in range(u32()):
                u64()
            u32(), u64()
        return (pos + alignment - 1) // alignment * alignment
    except EOFError:
        return None


def header(repo, cache):
    name = pick_file(repo)
    dest = cache / f"{repo.replace('/', '__')}__{name}.head"
    if dest.exists():
        return dest, name
    url = f"{HF}/{repo}/resolve/main/{name}"
    buf, want = b"", 8 << 20
    while True:
        buf += fetch(url, len(buf), want)
        n = header_length(buf)
        if n is not None:
            dest.write_bytes(buf[:n])
            return dest, name
        if want >= 512 << 20:
            raise RuntimeError("header larger than 512 MB?")
        want *= 2


def main():
    root = Path(__file__).resolve().parent.parent
    cache = Path(os.path.expanduser("~/.cache/clamor-check-models"))
    cache.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:2] == ["--header"]:
        print(header(sys.argv[2], cache)[0])
        return
    # And every chat model the picker recommends (several come from other uploaders).
    catalog = json.loads((root / "crates/clamor-node/src/catalog.json").read_text())["models"]
    listed = [m["repo"] for m in catalog if "embedding" not in m["caps"]]
    repos = sys.argv[1:] or MODELS + [r for r in listed if r not in MODELS]
    subprocess.run(["cargo", "build", "-q", "--release", "-p", "clamor-engine-ggml", "--example", "check_model"], cwd=root, check=True)
    exe = root / os.environ.get("CARGO_TARGET_DIR", "target") / "release/examples/check_model"
    failed = 0
    for repo in repos:
        try:
            path, name = header(repo, cache)
        except Exception as e:
            print(f"FAIL {repo}: fetching the header: {e}")
            failed += 1
            continue
        r = subprocess.run([str(exe), str(path), f"{repo} ({name})"], capture_output=True, text=True)
        print((r.stdout or r.stderr).strip().splitlines()[-1] if (r.stdout or r.stderr).strip() else f"FAIL {repo}: no output")
        failed += r.returncode != 0
    print(f"{len(repos) - failed} of {len(repos)} models ok")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
