# Models

## Finding one

**Models → Find a model** lists models, and for each one how it would run
on *your* swarm right now: whether it fits, and roughly how fast (tokens per second), split over
how many devices. The predictions come from the swarm's measurements (the muster), so they
change as devices join, leave or pause.

- **Recommended / Hugging Face:** *Recommended* is Clamor's own list (below). Admins can also
  browse **Hugging Face**: what is trending there, a search, or a pasted link to one model. See
  [Browsing Hugging Face](#browsing-hugging-face).
- **Best quality / Smaller:** the Q8 file (best quality; what Clamor is tested with) or the Q4
  file (about half the size, so bigger models fit; should work, less tested).
- **Filters:** *Fits this swarm*, *Runs in Clamor*, and what a model can do: **Tools** (it can
  call functions), **Thinking** (it reasons step by step before answering), **Vision**
  (it can look at pictures; see [Pictures](vision.md)), **Embedding** (turns text into vectors
  for search; not a chat model), **Code**. Several can be on at once. Models that can see
  pictures in general, but not yet in Clamor, show Vision dimmed, marked "(later)".
- **Best fit** marks the biggest model that runs here at a usable speed.

Tap a model for its details: maker, licence, size, context length, the exact file and where it
comes from.

## Downloading

Admins see **Download** (or **Start**, once the swarm has the model). The file goes to the
coordinator's models folder; the other devices fetch only the layers they run, as for any model.
Downloads continue if you close the page, resume where they stopped if interrupted, and are
checked against the size and SHA-256 in Clamor's catalog (which ships inside Clamor's signed
releases): a changed or broken file is refused.

## Browsing Hugging Face

Most new models appear on Hugging Face first. **Find a model → Hugging Face** (admins) shows
GGUF models from there, so the picker stays current between Clamor releases:

- At first, what is trending; type a name to search, or paste a link to one model
  (`https://huggingface.co/owner/model-GGUF`). Deep link: `#models=hub` or `#models=hub:<search>`.
- **Well-known uploaders** (on by default) keeps to the model makers and the usual converters
  (ggml-org, unsloth, bartowski, lmstudio-community, ...). Anyone can upload to Hugging Face: with
  it off, check a model is what it says.
- Hugging Face says each model's architecture, so models Clamor can't run yet are marked with the
  reason, without downloading anything. For the others, the coordinator reads the start of one
  file (a few megabytes) to plan it: fit and speed appear after a few seconds ("Checking…").
- The file must be one `.gguf` file in Q8_0 or Q4_K_M. Big models that an uploader cuts into
  parts can't be loaded yet; the list says so.
- Only the coordinator talks to Hugging Face, and only while an admin browses: your searches go to
  Hugging Face. Downloads are checked against the size and SHA-256 Hugging Face publishes.

You can still add any `.gguf` file yourself: put it in the models folder of any device
(desktop app: tray menu, **Open models folder**).

## Managing models

**Models → On the swarm's devices** lists every model file in the swarm. Tap one to see which
devices hold it, start it, or delete it (admins):

- **Delete** next to a device removes the file from that device only (other copies stay).
- **Delete from all devices** removes the file everywhere, and also the parts of it that other
  devices cached while running it, so the disk space really comes back.

A model that is running cannot be deleted: stop it first. Devices older than Clamor 0.7.0 cannot
be asked to delete, and are listed when that happens.

## Several models at once

The swarm can run more than one model, memory permitting. While a model runs, **Start** (in
**Find a model** or on a model file) asks what to do:

- **Run alongside** keeps the running models and adds this one. If the swarm lacks the memory
  for both, Clamor says so and nothing is stopped.
- **Switch to this** stops the running models first.

The models running alongside are listed under **Also running**, each with its own **Stop**. In
a chat, the model picker in the header chooses between them (new chats start with the one you
used last); through the [API](api.md), the `model` field picks one by name.

## Where models are kept

**Model files** are in each device's models folder. In the desktop app, open it from the Models
tab (**Open models folder**, next to "On the swarm's devices") or the tray menu. Put a `.gguf` file
there, or delete one: Clamor notices within about ten seconds and the Models tab updates. One copy
on any device is enough; the others fetch only the layers they run.

**Downloaded parts:** a device that runs part of a model it doesn't have downloads just those
layers and keeps them, so the next start is quick:
- A part is reused for any layout whose layers it holds; a new, bigger part replaces the smaller
  ones it contains, instead of keeping both.
- A device downloads a part only with 2 GB to spare on its disk; otherwise it says so and the
  model starts without it.
- Parts take at most 32 GB, and never more than a quarter of the device's disk; the least
  recently used go first.
- Each device's card (Swarm tab) shows what its parts take, with **Clear** (its owner or an admin).
  Parts a running model uses stay.
- Stopping a model, or a model failing, stops the downloads it started.

## Copies: several people at full speed

When the model you start fits on one device, Clamor also runs a **copy** of it on every other
device with room (within each device's own settings: memory share, pausing, battery). Each
message then goes to the copy that will answer it soonest: the fastest device while it is free,
and a slower one once the fast one is busy enough that the slower one would be quicker. Two
people chatting at once each get a device of their own instead of sharing one.

- The Models tab shows them: "laptop · copies on S24, Spectre".
- Copies come and go with the devices: one that leaves (or pauses) stops answering, and a device
  that joins with room gets a copy, one at a time. A device where a copy did not fit is left
  alone for ten minutes.
- A model split across several devices (too big for one) has no copies.
- Stopping the model stops every copy. Apps and scripts can limit copies with `"copies": 1` (none)
  or another number when they start a model (`POST /api/pipeline`).
- Each device needs its own copy of the model's layers: a device without the model downloads them
  first (see **Swarm → Copying now**).

## When a device leaves

If a device that leaves (or is removed) has the swarm's **only copy** of a model, Clamor first
copies the model to another device with room (the coordinator if it can), checks that the copy
is the same model, and only then lets the device go. The app shows the progress. If no device
has room, you are told which models would be lost and can leave anyway (you can download them
again). If a copy fails, the device stays and nothing is lost.

## Graphics cards (GPUs)

When Clamor measures a device (**Coord. → Re-run the muster**, and when it joins), it also
measures the device's GPU, if its Clamor has GPU support: how fast it reads its memory and how
much video memory is free. The device's card in **Diagnostics** shows the result.

The planner then treats that device as two options, its GPU or its CPU, and uses whichever makes
the model faster. A model that fits in the GPU's memory runs there. A model too big for it runs
on the CPU, where there is more memory. Integrated graphics (Apple silicon, AMD's Radeon in
laptops and mini PCs) share the computer's memory, so they get the same room as the CPU and are
used when they are faster. If a GPU cannot run the model after all, that device runs its part on
the CPU instead.

- Which builds have GPU support: the Linux apps and `vulkan` command-line builds (Vulkan: NVIDIA,
  AMD and Intel graphics) and macOS (Metal). The Windows build is CPU-only for now.
- `clamor-node --device cpu` keeps a device on its CPU (its GPU is not measured); `--device auto`
  is the default.
- Checked by hand: an Apple M1 under Asahi Linux (Vulkan). Other GPUs are not yet tested.

## What Clamor runs today

| Family | Examples |
|---|---|
| Llama 3.x | Llama 3.1 8B, 3.2 1B/3B, 3.3 70B, SmolLM2, DeepSeek R1 distills of Llama |
| Qwen2.5 | Qwen2.5 0.5B-72B, Qwen2.5-Coder, DeepSeek R1 distills of Qwen |
| Qwen3 | Qwen3 0.6B-32B and its 2507 updates |
| Qwen3.5 / 3.8 | Qwen3.5 0.8B-9B, Qwen3.8-27B ([pictures](vision.md)) |
| Mixtures of experts | Qwen3-30B-A3B, Qwen3-Coder-30B-A3B, Qwen3.6-35B-A3B ([pictures](vision.md)) |
| Mistral (tekken) | Mistral Small 3.2 24B, Devstral Small |
| Phi-4 | Phi-4 14B, Phi-4-mini 3.8B |
| SmolLM3 | SmolLM3 3B |
| Granite | IBM Granite 4.2 8B |
| gpt-oss | OpenAI gpt-oss 20B and 120B (mixtures of experts) |
| Gemma 3 | Google Gemma 3 1B, 4B, 12B, 27B ([pictures](vision.md) with 4B and up) |
| Gemma 4 | Google Gemma 4 E2B, E4B, 12B, 31B, and the 26B-A4B mixture of experts ([pictures](vision.md), except 12B) |
| Qwen3-VL | Qwen3-VL 2B-32B and 30B-A3B ([pictures](vision.md)) |
| Hunyuan | Tencent Hunyuan 0.5B-7B Instruct, Hy-MT2 7B (translation) |
| LFM2 | LiquidAI LFM2.5 350M, 1.2B, and the 8B-A1B and 24B-A2B mixtures of experts |
| Qwen4 | Qwen4-35B-A3B (mixture of experts; one-file uploads such as lmstudio-community's) |
| Embedding models | Qwen3 Embedding 0.6B/4B/8B, EmbeddingGemma 300M ([search vectors](embeddings.md), not chat) |

`tools/check_models.py` checks a real file of each of these before every release (header,
tokenizer and chat template, without downloading the weights). Models with other architectures or
tokenizers (BERT-style embedding models, Inkling-2) are listed with the reason
they do not run yet, so you can see what is coming. Pictures work with Gemma 3, Gemma 4,
Qwen3-VL and Qwen3.5/3.6/3.8 ([Pictures](vision.md)).

**Thinking models** (marked *Thinking*, such as DeepSeek R1) reason step by step before they
answer. In the chat, the reasoning folds into a small "Thought it through" line above the
answer: tap it to read it. Through the [API](api.md), apps get the reply as the model wrote it,
reasoning included, between `<think>` and `</think>`.

**Gemma 4's small models** (E2B, E4B) give every layer an extra embedding of each word, which
travels with the model's working state from device to device (a little more network traffic),
and their last layers reuse earlier layers' memory, so Clamor keeps those layers on one device.

**Qwen4-35B-A3B** looks up each group of two and three words in a large table (several GB of the
file). The table stays on the disk of the device that runs the start of the model (the
coordinator, which must hold the whole file), and only the rows a word needs are read, so it does
not take memory. A few things are not there yet:
- the file must be one `.gguf` file (uploads split into `-00001-of-0000N` parts are not read yet);
- private chats are not offered for it (the table would have to be on the asking device);
- Qwen4 attends to a chosen part of a long conversation; Clamor attends to all of it, which is
  the same up to 2048 words and may answer a little differently beyond that;
- the extra "guess the next words" layer it ships with is not used.

## The catalog

The list is built by `tools/build-catalog.py` from the real files on Hugging Face: their sizes
and checksums, and the facts in each file's header (architecture, tokenizer, layers, context
length, whether its chat template supports tools or thinking). Only the name, maker, licence and
a line about each model are written by hand. Every model on it must run in Clamor (a test
checks), and `tools/check_models.py` checks each one's real file before every release.
