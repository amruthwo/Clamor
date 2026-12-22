# Private chats

A private chat keeps your words on your own device, even though the swarm does most of the
work.

## How it works

A language model is a long stack of layers. Your words only exist as words at the two ends of
that stack: on the way in (the first layers turn them into numbers) and on the way out (the last
layers turn numbers back into words). Everything in between is long lists of numbers.

In a private chat, **your device runs both ends**: the first and the last eighth of the model.
The swarm's other devices, the coordinator included, run the layers in between, with the parts
of the model they already have loaded. They only ever see numbers. The conversation itself is
kept on your device, not on the coordinator.

## Using it

Private chats are available in the **Clamor app on a member device** (or in a browser on that
device at `http://127.0.0.1:7421/`), where your own Clamor runs. In the chat list, under
**Private · this device**, press **+ New private chat**. The first time, press **Turn on private
chats**: your device loads its part of the model (a few hundred megabytes for a small model,
more for a large one), which takes a moment. After that, private chats work like the others:
replies appear as they are written, and **Stop** ends one early.

A model has to be running in the swarm first. If the model changes, or a device running part of
your private chat leaves, the chat says so; turn private chats on again.

On the coordinator's own computer there is no private option: the coordinator *is* that
computer, so your personal chats already stay on it.

## What it protects, and what it does not

**Protected:** what you write and what the model answers. It is never sent anywhere as text,
and stored readable only on your own devices (the coordinator keeps a sealed copy for your other
devices that it cannot open; see below). The swarm's owner cannot read it in the
coordinator's files.

**Not hidden:**

- *That* you chatted, when, and roughly how long the messages were: the other devices see the
  numbers go by.
- The numbers in the middle are not encryption. Researchers have shown that, with the same
  model and deliberate effort, numbers from a model's layers can sometimes be turned back into
  approximate text. Running more layers on your device makes this harder; Clamor runs an eighth
  of the model at each end.
- Your device's own files: anyone with access to your device can read its private chats.

So: private from the other people in the swarm, including whoever runs it, unless someone makes
a deliberate technical effort to reconstruct it.

## On all your devices

Your private chats follow you to your other devices in the swarm (on by default; **Settings →
Private chats on your devices**). Each person has a **chat key** that only their own devices
hold. Every change (a new chat, a message, a deletion) goes to the coordinator sealed with that
key: the coordinator keeps the sealed pieces so your devices catch up even if they are never on
at the same time, but it cannot read them. Your devices merge what the others wrote; two devices
writing while apart lose nothing.

**Linking a new device, once.** Add the device with **Add one of my devices**, then press **Link**
on both devices: each shows a six-digit code, and the codes must match. Only then does one hand
the chat key to the other. The check matters because the coordinator keeps the list of your
devices: if someone added a device of their own under your name, its code would not match yours.
Don't link if the codes differ.

What sync does not hide from the coordinator: that your devices sync, when, and how much.
Deleted chats leave the coordinator when your devices next tidy up the log (straight after the
deletion when one of them is online). A device you unlink keeps what it already had; there is no
way to take it back from a device, so unlink and remove a lost device from the swarm.

Switch **Sync my private chats** off on a device to keep its new private chats on it only.

## Good to know

- Your device needs room for its two ends of the model, and does the heaviest per-word work at
  the very end of the model, so a private chat can be a little slower than a normal one.
- **Away from home** ([Buoy](away-from-home.md)), private chats still work, more slowly: the
  coordinator passes the numbers between your device and the devices at home, encrypted end to end
  so it can't read them. Use private chats once at home first: that is when your device gets its
  part of the model.
