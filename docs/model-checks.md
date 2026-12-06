# Checking real models

Clamor's tests use tiny random models, which prove the architecture code matches a numpy
reference. They cannot catch problems that only real weights show: values too large for f16
between devices (Gemma 3 4B reaches 246,888 mid-model, f16 stops at 65,504), a bad cut point,
a window edge only a long prompt reaches. The differential check runs real models.

## What it does

`examples/diff_check.rs` runs a model whole, on one device, in f32 (the reference), recording
every layer's largest value and the next words it writes for three prompts (a short question,
a few turns, a long text past sliding windows and the 512-word prefill chunk). Then it runs the
model the ways Clamor can:

- split between two devices at several layers (where the values are largest, a spread, and the
  embedding-only head the coordinator runs), with f16 between devices;
- split in three;
- the prompt fed in chunks of 37;
- a 16-bit KV cache;
- int8 between devices (opt-in only: reported as a warning).

Each variant is fed the reference's words one by one (so one near tie does not derail the
rest) and its scores for the next word are compared with the reference's. A variant fails on
non-finite scores, on a different top word where the reference had a clear winner, or on an
error more than 4x the model's own noise floor (quantized models move ~5-10% from the smallest
change, the embedding sent as f16, while writing the same words). The reference itself fails
if it writes 8 invisible tokens in a row.

Cuts Clamor never makes (Gemma 4's layers that share a cache) are left out.

## Running it

    cargo run --release -p clamor-engine-ggml --example diff_check -- MODEL.gguf [--quick] [--steps N] [--json OUT.json]
    tools/diff_models.py [--quick] [REPO[:FILE] ...]    # downloads from Hugging Face; default: the nightly list

The `models` workflow runs `tools/diff_models.py` nightly on Linux x86_64 and aarch64 over
nine small models (one per family, ~7 GB, cached), and on demand from the Actions tab
(optionally naming other models, e.g. `ggml-org/gemma-3-4b-it-GGUF`). The summary table is on
the run's page; each model's JSON report is an artifact.

A 1B model takes about 4 minutes in quick mode on an 8-core laptop.

## Known results

- Gemma 3 4B with the 0.9.8 wire (no scaling): every f16 split fails on the first word
  (non-finite scores). Fixed in 0.9.9; the check was confirmed to catch it.
- int8 between devices is far off on models with large values (SmolLM2-360M: 0-1 of 8 words),
  because one scale covers the whole frame. Only reachable through the API
  (`act_dtype: "i8"`); chats always use f16.
