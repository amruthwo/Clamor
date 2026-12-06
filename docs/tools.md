# Tools (MCP)

Tool servers give the model things it can **do** or **look up** while it answers you: your files,
a shopping list, your calendar, a smart home, a code repository. Clamor speaks the
[Model Context Protocol](https://modelcontextprotocol.io) (MCP), so the many existing MCP servers
work with it.

## Adding a tool server (admins)

**Coord. → Tools (MCP) → Add a tool server**, then one of:

- **Web address:** a server that runs somewhere on your network (or on the internet), such as
  any MCP server with a "streamable HTTP" address (usually ending in `/mcp`). If it needs a key, add a header line such as
  `Authorization: Bearer <key>`.
- **Program:** a server Clamor starts on the **coordinator**, such as
  `npx -y @modelcontextprotocol/server-filesystem /home/me/Shared` or
  `uvx mcp-server-time`. Add keys it needs as environment lines (`API_KEY=…`).
  **Only the swarm's owner** can add a program: it runs on the coordinator as the person who
  started Clamor there, with their files. Add only programs you trust.

Clamor connects straight away and lists the server's tools (tap a server to see them). Keys in
headers and environment lines stay on the coordinator: the dashboard shows their names, never
their values. **Reconnect** after a server was changed or restarted; **Remove** takes it away from
everyone.

## Using tools (everyone)

**Settings → Preferences → Tools:** switch on the servers your chats may use. It is your own
choice, like online mode: nobody else's chats change.

- The model decides when a tool helps. The chat shows "Using Kitchen: add_to_shopping…".
- **Tools that may change something ask you first:** the chat shows the tool, what it does and
  what the model wants to send, with **Allow** and **Deny**. Tools the server marks as read-only
  (looking things up) run without asking. If you don't answer within five minutes, or press
  **Stop**, it counts as Deny.
- Under the answer, Clamor shows what really happened ("Used: Kitchen · add_to_shopping",
  "Not allowed: …", "Failed: …"), whatever the model says about it.
- In the group chat, only the person who asked can allow their reply's tools; the others see that
  it is waiting.
- A reply may use tools up to eight times in a row.

## Which models

Tools need a model that can call them: Qwen2.5, Qwen3 and newer Qwen models (3.5, 3.6, 3.8,
Coder, VL, Qwen4), Llama 3.1/3.2/3.3, gpt-oss, Gemma 4, Mistral Small 3.2, Devstral, Granite,
Phi-4-mini, SmolLM3, LFM2 and Hunyuan. With other models (Gemma 3, Phi-4, SmolLM2, the R1
distills), the switches do nothing. Small models (under 4B) call simple tools well but can get
muddled with many tools or long results; bigger models use them much better.

## Privacy and safety

- What the model sends to a tool, and what comes back, goes **to that server**. A web-address
  server outside your house sees those parts of your conversation.
- Private chats never use tools: their words never leave your device.
- A server decides which of its tools are read-only. Clamor asks before every other tool, but
  trust in a server is still yours to give: add servers you would let act for you.
- Tool results are cut at 16 KB each so they fit the model's context.

## For developers

- Clamor is an MCP **client**: protocol version 2025-06-18, over stdio (one JSON message per line)
  or streamable HTTP (JSON or server-sent-event answers, `Mcp-Session-Id` kept). It uses
  `initialize`, `tools/list` (with paging) and `tools/call`, and answers the server's `ping`.
  Tested against the official Python SDK (`mcp` 2.3) both ways.
- Tool names are given to the model as `<server id>__<tool>`.
- Servers are kept on the coordinator in `<config dir>/swarms/mcp-<swarm id>.json`.
- API: `GET /api/mcp`, `POST /api/mcp` (admins; `program` only for the owner),
  `DELETE /api/mcp/<id>`, `POST /api/mcp/<id>/refresh`, `POST /api/me/prefs {"mcp": [ids]}`,
  `POST /api/chats/<id>/approve {"call", "allow"}`.
- Apps that use the OpenAI-compatible API bring their own tools (`tools` in the request); the
  swarm's MCP servers are for Clamor's chats.
