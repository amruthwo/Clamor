//! Long documents in chats. A document goes into the message as it is ("--- file: NAME ---" ...
//! "--- end of NAME ---"); when the conversation is then too long for the model and an
//! embedding model is running, only the parts of the documents that match the question are kept:
//! the documents are cut into pieces, the pieces and the question are turned into vectors, and
//! the closest pieces go in, in the documents' own order, until the prompt fits.

use crate::chats::{ChatMsg, Conversation};
use crate::coordinator::Shared;
use clamor_engine_ggml::{encode_chat_opts, ChatOptions, Tokenizer};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

/// About this many characters per piece (some 250-400 tokens): enough to carry a thought, small
/// enough that the useful parts of a long document fit beside each other.
const PIECE_CHARS: usize = 1200;
/// Text left between the kept pieces of a document.
const GAP: &str = "\n[…]\n";

/// A document inside a message: its name and where its text sits in the message.
#[derive(Debug, PartialEq)]
pub struct Block {
    pub name: String,
    pub body: std::ops::Range<usize>,
}

/// The documents in a message, in order.
pub fn blocks(content: &str) -> Vec<Block> {
    let mut out = Vec::new();
    let mut at = 0;
    while let Some(i) = content[at..].find("--- file: ") {
        let start = at + i;
        let Some(nl) = content[start..].find(" ---\n") else { break };
        let name = &content[start + "--- file: ".len()..start + nl];
        let body_start = start + nl + " ---\n".len();
        let end_marker = format!("\n--- end of {name} ---");
        let Some(e) = content[body_start..].find(&end_marker) else { break };
        out.push(Block { name: name.to_string(), body: body_start..body_start + e });
        at = body_start + e + end_marker.len();
    }
    out
}

/// A message's own words, without its documents.
pub fn question(content: &str) -> String {
    let mut text = content.to_string();
    for b in blocks(content).iter().rev() {
        let start = content[..b.body.start].rfind("--- file: ").unwrap_or(b.body.start);
        let end = b.body.end + format!("\n--- end of {} ---", b.name).len();
        text.replace_range(start..end, "");
    }
    text.trim().to_string()
}

/// A document's text in pieces of about `PIECE_CHARS`, cut at paragraph or line ends where it
/// can be (inside a very long line, at a char boundary).
pub fn pieces(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut cur = String::new();
    for line in text.split_inclusive('\n') {
        let mut line = line;
        while line.len() > PIECE_CHARS {
            let mut cut = PIECE_CHARS;
            while !line.is_char_boundary(cut) {
                cut -= 1;
            }
            // Prefer the last space before the cut.
            if let Some(sp) = line[..cut].rfind(' ').filter(|&s| s > PIECE_CHARS / 2) {
                cut = sp + 1;
            }
            if !cur.trim().is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            out.push(line[..cut].to_string());
            line = &line[cut..];
        }
        if cur.len() + line.len() > PIECE_CHARS && !cur.trim().is_empty() {
            out.push(std::mem::take(&mut cur));
        }
        cur.push_str(line);
    }
    if !cur.trim().is_empty() {
        out.push(cur);
    }
    out
}

/// The pieces to keep: the closest to the question first, while their tokens fit in `room`.
/// Returns, per piece, whether it is kept.
pub fn choose(scores: &[f32], tokens: &[usize], room: usize) -> Vec<bool> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    let mut keep = vec![false; scores.len()];
    let mut used = 0;
    for i in order {
        let need = tokens[i] + 2; // and the gap marker
        if used + need <= room {
            keep[i] = true;
            used += need;
        }
    }
    keep
}

/// How each embedding model family wants a search question and a passage put (Qwen3-Embedding:
/// an instruction before questions, passages as they are; EmbeddingGemma: a task line).
fn framing(model: &str) -> (String, &'static str) {
    let m = model.to_lowercase();
    if m.contains("qwen3-embedding") {
        ("Instruct: Given a question, retrieve passages from the documents that answer it\nQuery:".into(), "")
    } else if m.contains("embeddinggemma") {
        ("task: question answering | query: ".into(), "title: none | text: ")
    } else {
        (String::new(), "")
    }
}

/// Vectors already made, per model and text (follow-up questions about the same document do not
/// read it again). Cleared when it grows past a limit.
fn cache() -> &'static Mutex<HashMap<(String, u64), Vec<f32>>> {
    static C: OnceLock<Mutex<HashMap<(String, u64), Vec<f32>>>> = OnceLock::new();
    C.get_or_init(Default::default)
}
const CACHE_MAX: usize = 50_000;

fn hash(s: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    s.hash(&mut h);
    h.finish()
}

/// What reading the documents came to.
pub enum Fitted {
    /// Use the conversation as it is (it fits, or nothing can be done).
    Same,
    /// The conversation with only the parts of its documents that match the question, and what
    /// was read.
    Shorter(Conversation, String),
    /// Stop was pressed while the documents were being read.
    Stopped,
}

/// Pieces turned into vectors per call: small enough to show progress and notice Stop.
const BATCH: usize = 8;

/// Vectors for `texts`, made by the running embedding model where not cached (or being made by
/// another reader: then it waits for those). `progress(done, total)` as it goes; `None` when
/// `stop` fired.
async fn vectors(shared: &Shared, texts: &[String], progress: &(dyn Fn(usize, usize) + Send + Sync), stop: &tokio::sync::Notify) -> Result<Option<Vec<Vec<f32>>>, String> {
    let model = {
        let sw = shared.lock().unwrap();
        sw.models().into_iter().find(|p| p.embedding).map(|p| p.model.trim_end_matches(".gguf").to_string()).ok_or("no embedding model")?
    };
    let key = |t: &String| (model.clone(), hash(t));
    loop {
        // What is there, what another reader is making, and what is left for this one (marked
        // as being made until this pass ends, however it ends).
        let (todo, waiting, have) = {
            let c = cache().lock().unwrap();
            let mut busy = in_flight().lock().unwrap();
            let (mut todo, mut waiting, mut have) = (Vec::new(), 0, 0);
            let mut seen = std::collections::HashSet::new();
            for t in texts {
                if !seen.insert(hash(t)) {
                    continue;
                }
                if c.contains_key(&key(t)) {
                    have += 1;
                } else if busy.contains(&key(t)) {
                    waiting += 1;
                } else {
                    busy.insert(key(t));
                    todo.push(t.clone());
                }
            }
            (todo, waiting, have)
        };
        let _mine = InFlight(todo.iter().map(key).collect());
        let unique = have + waiting + todo.len();
        progress(have, unique);
        if todo.is_empty() && waiting == 0 {
            break;
        }
        if todo.is_empty() {
            tokio::select! {
                _ = tokio::time::sleep(std::time::Duration::from_millis(250)) => continue,
                _ = stop.notified() => return Ok(None),
            }
        }
        for (n, batch) in todo.chunks(BATCH).enumerate() {
            let got = tokio::select! {
                r = crate::embeddings::embed(shared, Some(&model), batch) => r.map_err(|(_, m)| m)?,
                _ = stop.notified() => return Ok(None),
            };
            let mut c = cache().lock().unwrap();
            if c.len() + batch.len() > CACHE_MAX {
                c.clear();
            }
            for (t, v) in batch.iter().zip(got.vectors) {
                c.insert(key(t), v);
            }
            drop(c);
            progress(have + (n + 1) * BATCH, unique);
        }
    }
    let c = cache().lock().unwrap();
    let out = texts.iter().map(|t| c.get(&key(t)).cloned().ok_or("a vector went missing")).collect::<Result<Vec<_>, _>>()?;
    Ok(Some(out))
}

/// Texts some reader is turning into vectors right now.
fn in_flight() -> &'static Mutex<std::collections::HashSet<(String, u64)>> {
    static F: OnceLock<Mutex<std::collections::HashSet<(String, u64)>>> = OnceLock::new();
    F.get_or_init(Default::default)
}

/// Marks texts as being read until dropped.
struct InFlight(Vec<(String, u64)>);
impl Drop for InFlight {
    fn drop(&mut self) {
        let mut busy = in_flight().lock().unwrap();
        for k in &self.0 {
            busy.remove(k);
        }
    }
}

/// When `conv` with its documents is too long for a prompt of `budget` tokens and an embedding
/// model is running: the conversation with only the parts of the documents that match the last
/// question, and a note saying what was read. `None`: it fits (or nothing can be done; the
/// usual rules then apply, which drop the oldest messages).
pub async fn fit_documents(shared: &Shared, tok: &Tokenizer, conv: &Conversation, opts: &ChatOptions, budget: usize, status: &(dyn Fn(String) + Send + Sync), stop: &tokio::sync::Notify) -> Fitted {
    match fit(shared, tok, conv, opts, budget, status, stop).await {
        Some(f) => f,
        None => Fitted::Same,
    }
}

async fn fit(shared: &Shared, tok: &Tokenizer, conv: &Conversation, opts: &ChatOptions, budget: usize, status: &(dyn Fn(String) + Send + Sync), stop: &tokio::sync::Notify) -> Option<Fitted> {
    let msgs = crate::chats::model_messages(conv);
    let full = encode_chat_opts(tok, &msgs, opts).ok()?.len();
    if full <= budget || !conv.messages.iter().any(|m| m.role == "user" && !blocks(&m.content).is_empty()) {
        return None;
    }
    if !shared.lock().unwrap().models().iter().any(|p| p.embedding && p.ready()) {
        return None;
    }
    // Room for the documents: the conversation without them, and a little to spare.
    let mut bare = conv.clone();
    let mut docs: Vec<(usize, Block)> = Vec::new();
    // Only what the model reads: after the last "New topic" line.
    let from = conv.messages.iter().rposition(|m| m.role == crate::chats::TOPIC).map_or(0, |i| i + 1);
    for (i, m) in conv.messages.iter().enumerate().skip(from) {
        if m.role == "user" {
            docs.extend(blocks(&m.content).into_iter().map(|b| (i, b)));
        }
    }
    for m in bare.messages.iter_mut() {
        if m.role == "user" {
            m.content = with_bodies(&m.content, |_, _| String::new());
        }
    }
    let base = encode_chat_opts(tok, &crate::chats::model_messages(&bare), opts).ok()?.len();
    let room = budget.saturating_sub(base + 16 + docs.len() * 32);
    if room < 128 {
        return None;
    }
    let ask = conv.messages.iter().rev().find(|m| m.role == "user").map(|m| question(&m.content)).unwrap_or_default();
    // Every document's pieces: (message, document, text).
    let mut all: Vec<(usize, usize, String)> = Vec::new();
    for (d, (i, b)) in docs.iter().enumerate() {
        all.extend(pieces(&conv.messages[*i].content[b.body.clone()]).into_iter().map(|p| (*i, d, p)));
    }
    let tokens: Vec<usize> = all.iter().map(|(_, _, p)| tok.encode(p, false).len()).collect();
    let scores: Vec<f32> = if ask.is_empty() {
        // No question ("summarise this"): the beginning of each document matters most.
        let mut n = HashMap::new();
        all.iter().map(|(_, d, _)| { let k = n.entry(*d).or_insert(0f32); *k += 1.0; -*k }).collect()
    } else {
        let model = shared.lock().unwrap().models().into_iter().find(|p| p.embedding).map(|p| p.model.clone()).unwrap_or_default();
        let (q, passage) = framing(&model);
        let mut texts: Vec<String> = all.iter().map(|(_, _, p)| format!("{passage}{p}")).collect();
        texts.push(format!("{q}{ask}"));
        let what = if docs.len() == 1 { docs[0].1.name.clone() } else { format!("{} documents", docs.len()) };
        let n_pieces = all.len();
        let progress = move |done: usize, _: usize| status(format!("Reading {what}: {} of {n_pieces} parts\u{2026}", done.min(n_pieces)));
        let v = match vectors(shared, &texts, &progress, stop).await {
            Ok(Some(v)) => v,
            Ok(None) => return Some(Fitted::Stopped),
            Err(e) => {
                eprintln!("document search: {e}");
                return None;
            }
        };
        let qv = v.last().unwrap();
        v[..all.len()].iter().map(|p| crate::embeddings::similarity(p, qv)).collect()
    };
    let keep = choose(&scores, &tokens, room);
    let mut out = conv.clone();
    let mut notes = Vec::new();
    for (d, (i, b)) in docs.iter().enumerate() {
        let kept: Vec<&str> = all.iter().zip(&keep).filter(|((_, dd, _), k)| *dd == d && **k).map(|((_, _, p), _)| p.trim_end_matches('\n')).collect();
        let total = all.iter().filter(|(_, dd, _)| *dd == d).count();
        if kept.len() < total {
            notes.push(format!("{} of {total} parts of {}", kept.len(), b.name));
        }
        let body = if kept.is_empty() {
            "(Too long to include; no part of it matched the question closely enough.)".to_string()
        } else if kept.len() < total {
            format!("(Only the parts that match the question: {} of {total}.)\n{}", kept.len(), kept.join(GAP))
        } else {
            conv.messages[*i].content[b.body.clone()].to_string()
        };
        let m: &mut ChatMsg = &mut out.messages[*i];
        let name = b.name.clone();
        m.content = with_bodies(&m.content, |n, old| if n == name { body.clone() } else { old.to_string() });
    }
    let note = if notes.is_empty() { return None } else { format!("Read {}", notes.join(", ")) };
    Some(Fitted::Shorter(out, note))
}

/// Documents shorter than this are not read ahead (they usually fit whole).
const READ_AHEAD_MIN: usize = 4000;

/// Start turning a just-attached document into vectors (before the question is sent), so a
/// question about it is answered sooner. `text` is the document as the message will hold it.
/// Returns how many pieces will be read (0: nothing to do).
pub fn read_ahead(shared: &Shared, text: String) -> usize {
    let model = shared.lock().unwrap().models().into_iter().find(|p| p.embedding && p.ready()).map(|p| p.model.clone());
    let Some(model) = model.filter(|_| text.len() >= READ_AHEAD_MIN) else { return 0 };
    let (_, passage) = framing(&model);
    let texts: Vec<String> = pieces(&text).into_iter().map(|p| format!("{passage}{p}")).collect();
    let n = texts.len();
    let shared = shared.clone();
    tokio::spawn(async move {
        let never = tokio::sync::Notify::new();
        if let Err(e) = vectors(&shared, &texts, &|_, _| {}, &never).await {
            eprintln!("reading a document ahead: {e}");
        }
    });
    n
}

/// `content` with each document's text replaced by `f(name, text)`.
fn with_bodies(content: &str, mut f: impl FnMut(&str, &str) -> String) -> String {
    let mut out = String::new();
    let mut at = 0;
    for b in blocks(content) {
        out.push_str(&content[at..b.body.start]);
        out.push_str(&f(&b.name, &content[b.body.clone()]));
        at = b.body.end;
    }
    out.push_str(&content[at..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn documents_in_a_message() {
        let m = "What does it say about cats?\n\n--- file: a.txt ---\nCats purr.\nDogs bark.\n--- end of a.txt ---\n\n--- file: b.md ---\n# B\n--- end of b.md ---";
        let bs = blocks(m);
        assert_eq!(bs.iter().map(|b| (b.name.as_str(), &m[b.body.clone()])).collect::<Vec<_>>(), vec![("a.txt", "Cats purr.\nDogs bark."), ("b.md", "# B")]);
        assert_eq!(question(m), "What does it say about cats?");
        assert_eq!(question("--- file: x ---\ny\n--- end of x ---"), "");
        let swapped = with_bodies(m, |n, _| n.to_uppercase());
        assert_eq!(blocks(&swapped).iter().map(|b| swapped[b.body.clone()].to_string()).collect::<Vec<_>>(), vec!["A.TXT", "B.MD"]);
        assert!(swapped.starts_with("What does it say about cats?"));
    }

    #[test]
    fn pieces_cover_the_text_and_stay_small() {
        let text = format!("{}\n{}\nshort line\n{}", "word ".repeat(700), "é".repeat(900), "x".repeat(3000));
        let ps = pieces(&text);
        assert_eq!(ps.concat(), text, "nothing lost or doubled");
        assert!(ps.iter().all(|p| p.len() <= PIECE_CHARS), "{:?}", ps.iter().map(|p| p.len()).collect::<Vec<_>>());
        assert!(ps.len() >= 6);
        assert!(pieces("").is_empty());
    }

    #[test]
    fn the_closest_pieces_are_kept_while_they_fit() {
        // Scores 0.9, 0.1, 0.8, 0.5 with 50 tokens each: room for two, the best two.
        assert_eq!(choose(&[0.9, 0.1, 0.8, 0.5], &[50; 4], 110), vec![true, false, true, false]);
        // A big close piece that does not fit leaves room for smaller ones.
        assert_eq!(choose(&[0.9, 0.8, 0.7], &[500, 40, 40], 100), vec![false, true, true]);
    }
}
