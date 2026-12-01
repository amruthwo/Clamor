# Faster replies with a draft model

When a model is split across several devices, every word it writes has to travel around all of
them: the first device works on its layers, sends the result over the network to the next, and so
on back to the start. On home Wi-Fi those trips can take longer than the computing itself.

Speculative decoding lets a small model take some of that waiting away. A **draft model** of the
same family runs on the coordinator next to the first part of the big model and guesses the next
few words. The guesses travel around the ring together with the real word, and the big model
checks all of them in the same trip. Every guess it agrees with is a word written without a trip of
its own.

**The reply is the same.** The big model still decides every word: a guess is kept only when it is
exactly the word the big model would have written, and everything after the first wrong guess is
thrown away. (With quantized models, checking several words at once rounds numbers a little
differently than checking one at a time, so very occasionally a later word can differ, just as it
can between two different computers. On unquantized models the replies are identical.)

## Using it

Nothing to set up beyond having a suitable small model in the **coordinator's** models folder.
When a model starts, Clamor looks there for a draft model that:

- has **exactly the same vocabulary** (the same words with the same numbers: in practice, the same
  model family, such as Qwen3 0.6B for Qwen3 8B);
- is **much smaller**: at most a third of the model's size when the model is split across devices,
  and at most a tenth when it runs on one device (there are no network trips to save then, so only
  a very small draft can help);
- can **go back over wrong guesses**. Models with a running state instead of a word-by-word cache
  (Qwen3.5 and 3.8) cannot do that yet, so they get no draft, and are not used as one.

The smallest suitable model is used. The **Models** tab then shows *Speeding up with ...* and how
many of its guesses were kept, with a switch (admins) to turn it off and on while the model runs.

## It only helps when it is faster

Guessing costs time too: the draft model has to run, and checking several words takes the big
model a little longer than checking one. Clamor measures how long each word takes with and without
guessing, tries the other way now and then, and keeps guessing only while it is at least 5% faster.
So on one fast device, where guessing tends to lose, it quietly stays off; across slow links, where
it saves whole trips, it stays on. When it keeps losing, it tries ever less often (after 64 words, then 128,
256 ... up to every 4096), so a model where it never pays costs almost nothing.

**Measured on a real swarm** (Qwen3-4B split between a laptop on Wi-Fi and a wired desktop, Qwen3-0.6B
as the draft, all on CPUs): without guessing, 13.5 words a second. Each guessing step took about 200 ms
longer (the draft model's guesses, and both devices checking 5 words instead of 1), and only a third
of the guesses were kept, so guessing was slower and Clamor kept it off. A draft helps when a trip
round the ring is slow compared with the draft's guessing: slow or busy Wi-Fi links, phones in the
ring, or a draft that runs on a GPU.

## Settings, for apps

- `POST /api/pipeline` takes `"draft": false` to start a model without a draft model.
- `POST /api/pipeline/draft` with `{"on": true|false}` switches it while the model runs (admins).
- `GET /api/overview` shows `model.draft`: the draft model, whether it is on, and its guesses
  (`guessed`, `kept`).
- Copies of a model (several devices each running a whole copy) do not use a draft model.
- Every device in the model's ring must be on Clamor 0.9.5 or later; otherwise no draft is used.
