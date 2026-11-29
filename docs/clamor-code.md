# Clamor Code: coding tools on your swarm

Coding assistants that speak OpenAI's API can use your swarm's model instead of a cloud service:
chat about your code, edit files, run agents, and complete code as you type. Your code stays in
your house.

## What you need

1. **A model made for code.** Find one in **Models → Find a model**, filter **Code**:
   - **Qwen2.5-Coder 7B, 14B or 32B**: the best choice for editing and for completing code as you
     type (fill-in-the-middle).
   - **Qwen3 8B or 14B**: good for agents that call tools (it thinks first, which is slower).
   - Small models (1.5B, 3B) answer quickly but make many mistakes; 7B and up are worth the memory.
2. **A longer context.** Coding tools send a lot of text at once (their instructions, your files,
   the conversation). In **Models**, open the model and choose **Context: 16k** (or 32k) before
   **Start**. It takes more memory; the plan says whether it fits.
3. **The address and a key:** **Settings → Connect apps** shows the address
   (`http://<coordinator>:7421/v1`, or `https://<coordinator>:7424/v1` encrypted), the model's name,
   and lets you make a key (one per app). On the coordinator itself, apps need no key.

Below, replace `ADDRESS` with the address, `KEY` with your key and `MODEL` with the model's name
(for example `Qwen2.5-Coder-7B-Instruct-Q8_0`).

## Aider (terminal)

```sh
export OPENAI_API_BASE=ADDRESS
export OPENAI_API_KEY=KEY
aider --model openai/MODEL
```

With smaller models, `--edit-format whole` (the model rewrites whole files) is more reliable than
the default diff edits.

## Continue (VS Code, JetBrains)

In Continue's `config.yaml`:

```yaml
models:
  - name: Clamor
    provider: openai
    model: MODEL
    apiBase: ADDRESS
    apiKey: KEY
    roles: [chat, edit, apply]
  - name: Clamor autocomplete
    provider: openai
    model: MODEL
    apiBase: ADDRESS
    apiKey: KEY
    roles: [autocomplete]
    useLegacyCompletionsEndpoint: true
```

Autocomplete works best with Qwen2.5-Coder (it is trained to fill in the middle).

## opencode

In `opencode.json`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "clamor": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Clamor",
      "options": { "baseURL": "ADDRESS", "apiKey": "KEY" },
      "models": { "MODEL": { "name": "Clamor" } }
    }
  }
}
```

## Zed

In Zed's `settings.json`, then add the key in Zed's agent settings when it asks:

```json
"language_models": {
  "openai_compatible": {
    "Clamor": {
      "api_url": "ADDRESS",
      "available_models": [{ "name": "MODEL", "display_name": "Clamor", "max_tokens": 16384 }]
    }
  }
}
```

## Anything else

Any tool with an "OpenAI-compatible" or "custom OpenAI" option works the same way: the address,
the key and the model's name. Clamor supports chat (`/v1/chat/completions`, with tool calls for
agents) and completions (`/v1/completions`, with `suffix` for fill-in-the-middle). Details:
[Connecting apps](api.md).

## Good to know

- **Speed:** each step of an agent sends the whole conversation again, and Clamor reads all of it
  each time, which takes a while on CPUs. Reusing what was already read is planned.
- **Settings per request:** `temperature`, `top_p`, `top_k`, `seed` and the presence and frequency
  penalties are honoured (on swarms where every device runs Clamor 0.9.0 or later). Most coding
  tools ask for a low temperature, which suits code.
- **Not yet:** codebase search through embeddings (Clamor runs no embedding models yet), and
  Qwen3-Coder (a mixture-of-experts model the engine cannot run yet).
- **Tried here:** the chat API (with tool calls) through OpenAI's own Python library, and
  `/v1/completions` with fill-in-the-middle on Qwen2.5. The tool settings above follow each tool's
  documentation but were not each tried; tell us if one needs a change.
