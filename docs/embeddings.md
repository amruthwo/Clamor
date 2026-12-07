# Embedding models and long documents

An embedding model turns a piece of text into a list of numbers (a *vector*) so that texts about
the same thing get similar numbers. It cannot chat. Clamor uses one for two things:

- **Long documents in chats.** A document too long for the chat model is searched: only the
  parts that match your question go to the model.
- **Apps**, through the OpenAI-style `POST /v1/embeddings`: code editors (Continue, for one) and
  note apps use it to search your files.

## Which ones run

| Model | Size | Good for |
|---|---|---|
| EmbeddingGemma 300M | 0.3 GB | Fast; 100+ languages; runs on a phone |
| Qwen3 Embedding 0.6B | 0.6 GB | Text and code, 100+ languages |
| Qwen3 Embedding 4B / 8B | 2.5-8 GB | More accurate, slower |

Find them under **Models → Find a model → Embedding**, and start one beside your chat model
(**Run alongside**). It takes little memory and, like any model small enough for one device,
gets a copy on every device with room, so many pieces are read at once.

BERT-style models (nomic-embed, bge, all-MiniLM) do not run yet.

## Long documents in chats

Attach a document as usual (**+** or drag and drop). When the conversation is too long for the
chat model and an embedding model is running, Clamor:

1. cuts the documents into parts of about 300 words,
2. turns each part and your question into vectors,
3. gives the model the parts closest to your question, in the document's own order, as many as
   fit.

The reply says what was read ("Read 6 of 58 parts of report.pdf"). The conversation keeps the
whole document; only what the model reads is shortened, so the next question can draw on other
parts. Without an embedding model, a document that does not fit cannot be answered, as before.

**It takes a while on a CPU.** Every part has to go through the embedding model once. A 60 KB
document (about 60 parts) took about two minutes with EmbeddingGemma on a laptop CPU; a
graphics card does it in seconds. Clamor starts reading as soon as you attach the document, so
much of that is done by the time you have typed your question, and the reply shows its
progress ("Reading report.pdf: 24 of 58 parts…"). **Stop** works while it reads. Follow-up
questions about the same document reuse what was read.

**Privacy.** In ordinary chats the document goes to the coordinator, as before, and the
embedding model reads it wherever it runs in the swarm. **Private chats** keep their files on
your device, so they do not use document search yet: a document there must fit the model whole.

## The API

```bash
curl http://<coordinator>:7421/v1/embeddings \
  -H "Authorization: Bearer $CLAMOR_KEY" -H "Content-Type: application/json" \
  -d '{"model": "Qwen3-Embedding-0.6B-Q8_0", "input": ["first text", "second text"]}'
```

- `input`: a string or a list of up to 2048 strings. Each must fit the model's context (2048
  tokens by default; longer texts get `400`: cut them first).
- `model`: a running embedding model by name; left out, the first one running.
- `dimensions`: shorter vectors (the first N numbers, scaled back to length 1). Both model
  families are trained for this; smaller indexes, slightly less accurate.
- `encoding_format`: `float` (default) or `base64`.
- Vectors have length 1, so the dot product of two is their cosine similarity.

Send the text itself. Some libraries send token numbers instead (LangChain's
`OpenAIEmbeddings` does by default); those belong to another model and are refused: set
`check_embedding_ctx_length=False`.

**Asking well.** Both families do best when a search question says what it is for:
- Qwen3 Embedding: `Instruct: Given a question, retrieve passages that answer it\nQuery: <question>`
  for questions; passages as they are.
- EmbeddingGemma: `task: search result | query: <question>` for questions and
  `title: none | text: <passage>` for passages.

Clamor does this itself for documents in chats; through the API you choose.

## How it is checked

The engine's vectors match a numpy reference for tiny models of both kinds (whole, split across
devices, and over a real ring), and llama.cpp's on the real files: identical to about 1e-7 with
the weights at full precision. With 8-bit weights the two engines differ slightly (cosine
0.9997), as their 8-bit arithmetic does.
