# People, roles and signing in

A swarm is shared by **people**, each with their own devices. Everyone who joins becomes a
person in the swarm; a device you add with **Add device → One of my devices** joins as *you*.

## Roles

| Role | Who | Can |
|---|---|---|
| **Owner** | Whoever started the swarm (the coordinator's computer) | Everything, including making people admins |
| **Admin** | Appointed by the owner | Add people, remove people and devices, start and stop models, re-run the muster |
| **Member** | Everyone else | Use the swarm (chat), see the dashboard, add their own devices, change their own devices' settings |

**Swarm** lists everyone, their role and their devices. The owner and admins also get a
**Coord.** tab (the crab): there, tap a person to change their role (the owner makes someone an
admin, or a member again) or to remove them (admins).
Removing someone makes all their devices leave, ends their sign-ins, and they need a new invitation to come back.

Every device in **Swarm** shows whose it is; tap one for its settings. You can change the settings
of your own devices (how much memory and CPU Clamor may use, when it pauses); only admins can change other
people's.

Admins also see devices **asking to join** under **Coord. → Needs you** (a dot on the crab says
so; see [joining](joining.md)): approve one only if it shows the same check code.

## Chats

**Chat** has a **Group** chat that everyone in the swarm shares (each message shows who
wrote it), and your own conversations (**New chat**), which only you can open, from any of your
devices. Conversations are kept on the coordinator, so whoever runs the coordinator's computer
could read the files. For chats that even the owner cannot read, use a [private
chat](private-chats.md) from the app on your own device.

**Documents:** press **+** in the message box (or drop files onto the chat, on a computer) to add
files. The model reads their text with your message; the chat shows each as a chip.

- Text files, Markdown, code, CSV and JSON (up to 512 KB each).
- Word (.docx), LibreOffice (.odt, .ods, .odp), Excel (.xlsx), PowerPoint (.pptx), EPUB books, web
  pages (.html), RTF and PDF (up to 20 MB each). Clamor reads out their text: paragraphs, tables
  as rows, spreadsheet sheets as comma-separated rows (up to 2,000 per sheet), slides numbered.
  Only the text goes into the chat, up to 512 KB of it.
- A scanned PDF (pictures of pages) is read by a running model that can see pictures, one page
  at a time ("Reading page 3 of 12…", with Stop); see [Pictures](vision.md#scanned-pdfs).
- In the app, your own device reads the files; in a private chat they never leave it. In a
  browser, the coordinator reads them.
- A long document fills the model's context quickly: a model started with a longer context
  (Models) can take more of it.

**How the model answers you** (the **Models** tab, under the running model; just for you):
- **Answers: Precise, Balanced or Creative.** Balanced (the default) uses the model makers'
  recommended settings; Precise sticks to the most likely words (steady answers, good for facts and
  code); Creative chooses more freely (stories, ideas).
- **Let the model think first:** thinking models (Qwen3) work an answer out before giving it,
  better for hard questions but slower. Turn it off for quick answers. DeepSeek R1 models always
  think. Thinking models no longer pick only the single most likely word, which made them go round
  in circles.
- **How much it thinks: Less, Normal or More**, for models that let you choose (gpt-oss, Qwen3.8,
  Qwen4). More is better for hard questions, but slower. Until you choose, the model decides.
- The chat box has a shortcut for thinking (the head button next to **+**) when the running model
  can switch it: lit means the model thinks first. The card on the Models tab says when a model
  can't switch (Llama doesn't think; DeepSeek R1 always does).
- **Online mode** is on the same card ([Online mode](online-mode.md)).
- Answers and thinking need every device in the swarm on Clamor 0.9.0 or later, and do not apply to
  private chats yet.

Replies appear **as the model writes them**. If you prefer to read a reply only once it is
finished, choose **All at once** in **Settings → Preferences**; you then see how far it has got ("Writing… 120 words so far"). Either way, **Stop**
ends a reply early and keeps what was written. A reply is finished and saved even if you close
the page meanwhile.

## Signing in

You rarely need to:

- **On the coordinator's computer** the dashboard is always the owner's.
- **In the Clamor app on any other device** you are already signed in as yourself: the app
  shows the swarm's dashboard through the device's own connection to the swarm, which is
  encrypted and signed with the device's key. (`clamor-node join` serves the same dashboard at
  `http://127.0.0.1:7421/` on that device.)

**In a browser** on another computer, phone or tablet, open the dashboard
(`http://<coordinator>:7421/`). It shows a six-digit code and waits. Then either:

- **approve it** from a device where you are signed in: the dashboard there shows "A browser
  wants to sign in", with the code. Check the code matches, and press **Approve as me**. The
  browser signs in as you. (Only approve codes you see on your own screen.)
- or open **Sign in with your PIN instead**, with your name and PIN. Set a PIN in the People
  section (**Set my PIN**). After 5 wrong PINs, PIN sign-in is locked for 15 minutes.

A browser stays signed in for 30 days, until you press **Sign out**, or until you are removed.

## Encryption

The connections between devices, and the app's dashboard on member devices, are encrypted. The
plain browser dashboard on port 7421 is not: someone on your network could see what it shows.
For an encrypted dashboard in a browser, open `https://<coordinator>:7424/` instead. Your browser
will warn that it does not know the certificate (Clamor makes its own; no certificate authority
is involved): accept it once for that address. The certificate stays the same while the swarm
exists.

## If you lose access

Whoever can run Clamor on the coordinator's computer is the owner: the dashboard there needs no
sign-in, and `clamor-node swarms` there shows the passphrase. There is no way to lock the owner
out of their own swarm.
