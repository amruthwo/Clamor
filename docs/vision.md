# Pictures

Some models can look at pictures: you add a photo, a screenshot or a scanned page to a message and
ask about it ("what does this sign say?", "what's wrong with this plant?", "turn this table into
text").

## Which models

Today: **Gemma 3** 4B, 12B and 27B. (Gemma 3 1B has no picture side.) Qwen3-VL, Gemma 4 and
Qwen3.5/3.6 come next: they run in Clamor now, but only with text.

A model sees pictures with its **image encoder**, a second, smaller file (about 0.85 GB for Gemma 3)
whose name starts with `mmproj`. In **Models → Find a model**, models marked **Vision** download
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
  so phones send little; the model itself looks at 896 × 896 (Gemma 3), so nothing it could use
  is lost. Full-size keeping may come later.
- **Time:** the coordinator looks at each picture once ("Looking at the picture…") and remembers
  the result, so follow-up questions are quick. On a GPU this takes a few seconds; on a CPU it can
  take a few minutes (Gemma 3's encoder is big: on an M1's CPU about two and a half minutes, on its
  GPU about 12 seconds).
- **Auto:** with **Auto** chosen as the chat's model, a question with a picture goes to a running
  model that can see.
- **Private chats:** not yet. Their words never leave your device, and the image encoder would
  have to run on your device too.

## Through the API

Send pictures the way OpenAI's API takes them: `image_url` parts with a `data:` URL.

```json
{"model": "clamor", "messages": [{"role": "user", "content": [
  {"type": "text", "text": "What is in this picture?"},
  {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9j/4AAQ..."}}
]}]}
```

Web addresses (`https://...`) are refused: the coordinator does not fetch pages for apps. Up to 16
pictures per request, 20 MB each. A model that can't see answers `400` saying so.

## How it works

The coordinator runs the start of every model (the words' embeddings), so it also runs the image
encoder, on the same GPU when it has one. The encoder turns a picture into 256 "image words" in the
model's own embedding space; they take the place of 256 placeholder words in the prompt, and the
rest of the swarm sees only hidden states, as for any text. A picture's words see each other both
ways, as Gemma 3 was trained (every device in the ring needs Clamor 1.0 or later for that; with an
older device in the ring the model runs without pictures).

The model's memory plan includes the encoder on the coordinator (its file plus about 256 MB to
work in). If that doesn't fit, the model still runs, without seeing.
