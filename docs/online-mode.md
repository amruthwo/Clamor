# Online mode

With online mode on, the model may search the web while it answers you, then answers from what
it found and lists its sources as links under the reply.

**Turn it on:** the **Models** tab → How the model answers you → **Online mode**. It is your own choice: it applies to the
replies to your messages, in your chats and in the group chat, and is off until you turn it on.

## How it works

- The model decides when to search. It is told today's date and to search for anything recent or
  changing (news, latest versions, prices, schedules) or facts it is unsure of, and to answer
  timeless questions directly.
- While it searches, the chat shows "Searching the web for …". A reply may search up to three
  times. **Stop** works throughout.
- The searches go to **DuckDuckGo**, from the coordinator, without an account. The model reads the
  top results (title, address and a short excerpt), not whole pages.
- The answer cites results by number, like [1]; the numbered links under it are those results.

## Privacy

Your questions stay in your swarm, but the **search queries the model writes leave your house**:
DuckDuckGo sees them (not who you are, and not your chat). Private chats never search: their words
never leave your device.

## Which models

Online mode needs a model that can call tools: Qwen3, Qwen2.5 (and Coder) and Llama 3.1/3.2/3.3. With
other models it does nothing. Small models search well but may answer poorly from the results;
bigger ones (Qwen3 4B and up) use them much better.

## Good to know

- DuckDuckGo is used without an official API. If it asks Clamor to slow down, the model is told the
  search failed and answers without it.
- Each search takes a few seconds on top of the reply.
