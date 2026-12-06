#!/usr/bin/env python3
"""Run the differential check (examples/diff_check.rs) over real models.

Each model runs whole, on one device, in f32 (the reference), and then the ways Clamor can run it
(split at several layers with f16 or int8 between devices, prompts in chunks, a 16-bit KV cache);
any difference beyond rounding fails. This finds bugs tiny random test models cannot, such as real
weights' values overflowing f16 between devices (Gemma 3 4B, fixed in 0.9.9).

Usage: tools/diff_models.py [--quick] [--out DIR] [REPO[:FILE] ...]
       (default: NIGHTLY below; downloads with huggingface_hub into its cache, HF_HOME)
Writes DIR/<model>.json and DIR/summary.md (also to $GITHUB_STEP_SUMMARY in CI). Exit status 1 if
any model fails.
"""
import json, os, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from check_models import pick_file  # the same file choice (Q4_K_M, else the smallest)

# Small real models, one per family (about 7 GB together: fits a CI runner and its cache). Bigger
# ones by name, e.g. ggml-org/gemma-3-4b-it-GGUF (the f16 overflow), or on the swarm.
NIGHTLY = [
    "HuggingFaceTB/SmolLM2-360M-Instruct-GGUF",
    "bartowski/Llama-3.2-1B-Instruct-GGUF",
    "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
    "Qwen/Qwen3-0.6B-GGUF",
    "ggml-org/Qwen3.5-0.8B-GGUF",
    "ggml-org/gemma-3-1b-it-GGUF",
    "ggml-org/gemma-4-E2B-it-GGUF",
    "LiquidAI/LFM2.5-350M-GGUF",
    "bartowski/tencent_Hunyuan-0.5B-Instruct-GGUF",
]

ROOT = Path(__file__).resolve().parent.parent


def main():
    args = sys.argv[1:]
    quick = "--quick" in args
    out = Path(args[args.index("--out") + 1]) if "--out" in args else ROOT / "target" / "diff-models"
    repos = [a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or args[i - 1] != "--out")] or NIGHTLY
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cargo", "build", "-q", "--release", "-p", "clamor-engine-ggml", "--example", "diff_check"], cwd=ROOT, check=True)
    exe = ROOT / "target" / "release" / "examples" / ("diff_check.exe" if os.name == "nt" else "diff_check")
    from huggingface_hub import hf_hub_download

    results = []
    for spec in repos:
        repo, _, file = spec.partition(":")
        t0 = time.time()
        try:
            file = file or pick_file(repo)
            path = hf_hub_download(repo, file)
        except Exception as e:
            results.append((repo, file, "download failed", str(e), 0))
            print(f"{repo}: download failed: {e}", flush=True)
            continue
        js = out / (Path(file).stem + ".json")
        cmd = [str(exe), path, "--json", str(js)] + (["--quick"] if quick else [])
        print(f"== {repo} ({file})", flush=True)
        r = subprocess.run(cmd)
        mins = (time.time() - t0) / 60
        summary = json.loads(js.read_text()) if js.exists() else {}
        peak = summary.get("peak")
        note = f"largest value {peak:.0f} (layer {summary.get('peak_layer')})" if peak is not None else ""
        fails = summary.get("failures") or ([] if r.returncode == 0 else [f"exit status {r.returncode}"])
        results.append((repo, file, "ok" if r.returncode == 0 else "FAIL", "; ".join(fails[:3]) or note, mins))

    lines = ["| Model | File | Result | Notes | Minutes |", "|---|---|---|---|---|"]
    lines += [f"| {r} | {f} | {s} | {n} | {m:.1f} |" for r, f, s, n, m in results]
    text = "## Differential check of real models\n\n" + "\n".join(lines) + "\n"
    (out / "summary.md").write_text(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(text)
    print("\n" + text)
    sys.exit(0 if all(s == "ok" for _, _, s, _, _ in results) else 1)


if __name__ == "__main__":
    main()
