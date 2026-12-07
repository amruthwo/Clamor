# Connecting apps (OpenAI-compatible API)

Clamor speaks the same API as OpenAI's chat models, so apps made for it can use your swarm's
model instead: coding assistants, chat apps, scripts and agent frameworks.

## What you need

1. **A model running** in the swarm (**Models**).
2. **The address:** in Clamor, **Settings → Connect apps → API keys** shows it, for example
   `http://192.168.1.40:7421/v1`. Apps on the coordinator computer, or on a device running the
   Clamor app, can also use `http://127.0.0.1:7421/v1`.
3. **An API key:** on the same screen, give the key a name and press **Create**. It is shown once:
   copy it into the app. A key acts as you, only for this API, and you can delete it any time.
   (Apps on your own device through `127.0.0.1` need no key; if an app insists on one, any text
   works there.)

The model name does not matter: the swarm runs one model, and every request goes to it.
`GET /v1/models` lists it.

## Examples

**curl**

```bash
curl http://192.168.1.40:7421/v1/chat/completions \
  -H "Authorization: Bearer clm_..." -H "Content-Type: application/json" \
  -d '{"model": "clamor", "messages": [{"role": "user", "content": "Hello!"}]}'
```

**Python** (OpenAI's own library)

```python
from openai import OpenAI
client = OpenAI(base_url="http://192.168.1.40:7421/v1", api_key="clm_...")
reply = client.chat.completions.create(model="clamor", messages=[{"role": "user", "content": "Hello!"}])
print(reply.choices[0].message.content)
```

**Apps:** look for an "OpenAI-compatible" or "custom OpenAI" provider and set its base URL (also
called API base or endpoint) to the address above and the key to your Clamor key. For example:
Continue (provider `openai` with `apiBase`), Aider (`--openai-api-base` and `--model
openai/<model>`), Open WebUI (**Settings → Connections → OpenAI API**). The exact settings differ
between apps and versions; their documentation names them.

## What works

- `GET /v1/models` and `POST /v1/chat/completions`, with or without streaming;
  `max_tokens` / `max_completion_tokens`, `stop`, and usage (`stream_options.include_usage`).
- Text messages from the `system`, `developer`, `user` and `assistant` roles.
- **How words are picked**, per request: `temperature`, `top_p`, `top_k`, `seed`,
  `presence_penalty` and `frequency_penalty`. Fields you leave out take the model family's
  recommended values; a request that sets none uses the swarm's (most likely word each time).
  Needs every device in the swarm on Clamor 0.9.0 or later (older ones ignore them safely).
- **Thinking on or off** for models that can (Qwen3): `"chat_template_kwargs": {"enable_thinking": false}`.
- **How hard it thinks**, for models that take a reasoning effort (gpt-oss, Qwen3.8, Qwen4):
  `"reasoning_effort": "low" | "medium" | "high"`, as in the Answers card's Less / Normal / More.
  Each model's own words work too (Qwen's `"xhigh"`); `"minimal"` means low, and `"none"` switches
  thinking off where the model can. Models without efforts ignore it; a value the model doesn't
  take gets `400` naming the ones it does.
- `POST /v1/completions`: a raw prompt, no chat template; `suffix` fills in the middle with
  models that support it (Qwen2.5-Coder, Qwen3), for code completion as you type. See
  [Clamor Code](clamor-code.md) for coding tools.
- **Tool calls** (functions): pass `tools`; when the model wants one, the reply has `tool_calls`
  and `finish_reason: "tool_calls"` (streamed too: the call arrives whole, near the end). Send the
  results back as `role: "tool"` messages with the call's `tool_call_id`, and the model carries
  on. `tool_choice: "none"` offers no tools. The model's own chat template describes the tools to
  it, so this works with models trained for tools: Qwen2.5 (and Coder), Qwen3, Qwen3.5/3.6/3.8,
  Qwen3-Coder, Qwen3-VL, Qwen4, Llama 3.1/3.2/3.3, gpt-oss, Gemma 4, Mistral Small 3.2, Devstral,
  Granite, Phi-4-mini, SmolLM3, LFM2 and Hunyuan. Each family writes calls its own way; Clamor
  reads them all and answers in OpenAI's shape. Others (Gemma 3, Phi-4, SmolLM2, the R1
  distills) answer `400 tools_unsupported`. Small models call well but may not finish the job:
  Llama 3.2 1B, for example, tends to call the tool again instead of using its result; 3B and up
  do better.

- **Pictures** for models that can see (Gemma 3): `image_url` parts with `data:` URLs (base64),
  as OpenAI takes them. Web addresses are not fetched. See [Pictures](vision.md).

- `POST /v1/embeddings` with a running embedding model (Qwen3 Embedding, EmbeddingGemma): see
  [Embedding models](embeddings.md).

Not yet:
- `n` greater than 1; pictures given as web addresses.

## Good to know

- On the plain address (port 7421) your key crosses your network unencrypted. Apps that accept
  self-signed certificates can use `https://<coordinator>:7424/v1` instead.
- Requests from apps share the swarm with people chatting: long replies keep it busy.
