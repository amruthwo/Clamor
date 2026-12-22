# Pictures

Some models can look at pictures: you add a photo, a screenshot or a scanned page to a message and
ask about it ("what does this sign say?", "what's wrong with this plant?", "turn this table into
text").

## Which models

- **Gemma 3** 4B, 12B and 27B (Gemma 3 1B has no picture side)
- **Gemma 4** E2B, E4B, 31B and 26B-A4B. Not yet Gemma 4 12B: its picture side is built
  differently, so it runs with text only for now.
- **Qwen3-VL** 2B, 4B, 8B, 32B and 30B-A3B
- **Qwen3.5** 0.8B-9B, **Qwen3.6** 27B and 35B-A3B, **Qwen3.8** 27B

A model sees pictures with its **image encoder**, a second, smaller file (0.2-1.2 GB) whose name
starts with `mmproj`. In **Models → Find a model**, models marked **Vision** download
their encoder with them, in the same download. If you add model files by hand, put the matching
`mmproj-....gguf` file in the coordinator's models folder too (from the same Hugging Face page).
A running model that can see shows in the chat's model list. If it can't (no encoder, or no room
for one on the coordinator), the chat says so when you add a picture.

Deleting a model also deletes its encoder, unless another model in the folder uses it.

## In the chat

Press **+** (or drop the picture on the conversation) and pick one or more pictures, up to 8 per
message, alongside your question. Pictures show in the conversation, and the model can still see
them when you ask follow-up questions, as long as they fit its memory of the conversation.

- **Where they go:** pictures are kept on the **coordinator** with the chat (in the Clamor settings
  folder, under `pictures/`), like documents. Everyone who can open the chat can see them.
- **Size:** your device shrinks a picture to 1536 pixels on its longest side before sending it,
  so phones send little. Gemma 3 looks at every picture as 896 × 896. Qwen3-VL and Qwen3.5/3.6
  keep the picture's shape and look at up to about a megapixel (1024 image words, e.g.
  1344 × 768 for a wide photo; small pictures take fewer words), which is why they read small
  text well. Gemma 4 also keeps the shape, at up to 280 image words (about 0.6 megapixels, e.g.
  960 × 576). Full-size keeping may come later.
- **Time:** the coordinator looks at each picture once ("Looking at the picture…") and remembers
  the result, so follow-up questions are quick. On a GPU this takes a few seconds; on a CPU it can
  take a few minutes (on an M1's CPU about two minutes for Gemma 3 or a large picture with
  Qwen3-VL 2B; on its GPU about 12 seconds; Qwen3.5 0.8B and Gemma 4 E2B take 3-4 seconds there).
- **Auto:** with **Auto** chosen as the chat's model, a question with a picture goes to a running
  model that can see.
- **Private chats:** not yet. Their words never leave your device, and the image encoder would
  have to run on your device too.

## Scanned PDFs

A scanned PDF is pictures of pages, with no text in it. When you attach one, Clamor has a running
model that can see read it:

- **Where:** your device (in the app; the coordinator in a browser) draws each page without text
  as a picture, 1536 pixels on its longer side. Pages that do have text are used as they are.
- **Reading:** the pictures go to the coordinator, and the chat's model (or, if it can't see, the
  first running model that can) writes out each page's text, in order. The chip shows "Reading
  page 3 of 12…"; **Stop** keeps the pages read so far, and the document then says which pages
  were not read. Up to 50 scanned pages per document.
- **Time:** about 11 seconds per page with Qwen3.5 0.8B on an M1's GPU, most of it the model
  writing the text; on a CPU, more than a minute per page (the picture side is slow there).
- **Kept:** each page's text is kept with its picture on the coordinator (per model), so attaching
  the same document again is quick.
- **Then:** the text joins your message like any document (a long one is searched with an
  embedding model, as other documents).
- **No model that sees:** the chat asks you to start one (Models → Find a model → Vision) and
  attaches only the pages with text.
- **Private chats:** not yet, as for pictures; pages with text are attached.
- **How good:** small models read clean print well (a typed invoice, word for word, with Qwen3.5
  0.8B). Handwriting, small print and complex layouts need a bigger model. A reading can still
  be wrong: check figures that matter against the page.

## Through the API

Send pictures the way OpenAI's API takes them: `image_url` parts with a `data:` URL.

```json
{"model": "clamor", "messages": [{"role": "user", "content": [
  {"type": "text", "text": "What is in this picture?"},
  {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9j/4AAQ..."}}
]}]}
```

Web addresses (`https://...`) are refused: the coordinator does not fetch pages for apps. Up to 16
pictures per request, 20 MB each, and up to 54 MB for the whole request (two full-size pictures
in base64; shrink them first to send more). A model that can't see answers `400` saying so.

## How it works

The coordinator runs the start of every model (the words' embeddings), so it also runs the image
encoder, on the same GPU when it has one. The encoder turns a picture into "image words" in the
model's own embedding space (256 for Gemma 3; for Qwen3-VL and Qwen3.5/3.6 one per 32 × 32
pixels; for Gemma 4 one per 48 × 48); they take the
place of placeholder words in the prompt, and the rest of the swarm sees only hidden states, as for
any text. Every device in the ring needs Clamor 1.0 or later; with an older device in the ring the
model runs without pictures.

- **Gemma 3:** a picture's words see each other both ways, as Gemma 3 was trained, so every
  device is told where each picture is.
- **Qwen3-VL:** a picture's words are placed by row and column (its multi-axis rotary positions),
  and the text after a picture goes on from the picture's start plus its longer side, so every
  device is told each picture's grid. The encoder also gives extra rows ("deepstack") that are
  added after the model's first three layers; only the coordinator has them, so it runs those
  layers itself. The planner puts them there when the coordinator has room; if a layout gives it
  fewer, the model runs without pictures.
- **Qwen3.5/3.6/3.8:** the same encoder and positions as Qwen3-VL, without deepstack rows, so
  any layout works.
- **Gemma 4:** E2B and E4B read pictures in order, like text. In the bigger models a picture's
  words see each other both ways on the layers that look at a window of recent words (not on the
  layers that look at everything), as Google trained them, so every device is told where each
  picture is. The small models' per-layer word table reads "padding" where a picture is.

The model's memory plan includes the encoder on the coordinator (its file plus about 256 MB to
work in). If that doesn't fit, the model still runs, without seeing.
