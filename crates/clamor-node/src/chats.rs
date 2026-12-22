//! Conversations, kept by the coordinator so they follow a person between their devices.
//!
//! * **Personal** conversations belong to one person; nobody else in the swarm can open them
//!   (the swarm's owner, who runs the coordinator, could read the files: private chats that
//!   even the owner cannot read come later).
//! * The **group** conversation is shared by everyone in the swarm; each message says who wrote
//!   it, and the model sees the names too.
//!
//! One JSON file per conversation, under `<config>/swarms/chats-<swarm id>/`.
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub const GROUP: &str = "group";

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ChatMsg {
    /// "user" or "assistant".
    pub role: String,
    /// Private chats synced across a person's devices (sync.rs): the message's id there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sid: Option<String>,
    pub content: String,
    /// Who wrote it (user messages).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub by: Option<String>,
    pub at: u64,
    /// For replies: how fast the model wrote it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tok_s: Option<f32>,
    /// For replies that failed: why.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// The reply was stopped before the model finished it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub stopped: bool,
    /// The model that wrote this reply (with several running: the chat's choice, or Auto's).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// For replies in online mode: the web pages the answer drew on, numbered as the model cites
    /// them ([1] is the first).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sources: Vec<crate::online::Source>,
    /// Tools the model used for this reply (or was refused), as they really went: shown under
    /// the answer, whatever the model says about them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<ToolUse>,
    /// For replies about documents too long to read whole: which parts were read ("Read 6 of
    /// 40 parts of report.pdf"), found by an embedding model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub read: Option<String>,
    /// Pictures with this message (kept in the pictures folder; pictures.rs).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pictures: Vec<crate::pictures::PictureRef>,
}

/// One tool call in a reply.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ToolUse {
    pub server: String,
    pub tool: String,
    /// "ran", "denied" or "failed".
    pub outcome: String,
}

/// A new personal chat's name, until its first question names it.
pub const NEW_TITLE: &str = "New chat";
/// Longest name a chat can be given.
pub const MAX_TITLE: usize = 80;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Conversation {
    pub id: String,
    pub title: String,
    /// The person it belongs to; None for the group.
    pub owner: Option<String>,
    pub messages: Vec<ChatMsg>,
    pub updated: u64,
    /// The model it talks to (a running model's file name); None: the person's last, else the
    /// first running.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
}

pub struct Chats {
    dir: PathBuf,
    convs: HashMap<String, Conversation>,
}

/// Messages kept per conversation (older ones are dropped).
const KEEP: usize = 500;

impl Chats {
    /// Choose the model a conversation talks to (None: the asker's last, else the first).
    /// Rename a personal chat (not the group). Returns the name it got, or None if there is no
    /// such chat or the name is empty.
    pub fn rename(&mut self, id: &str, title: &str) -> Option<String> {
        let t: String = title.split_whitespace().collect::<Vec<_>>().join(" ").chars().filter(|c| !c.is_control()).take(MAX_TITLE).collect();
        let c = self.convs.get_mut(id).filter(|c| c.owner.is_some())?;
        if t.is_empty() {
            return None;
        }
        c.title = t.clone();
        self.save(id);
        Some(t)
    }

    pub fn set_model(&mut self, id: &str, model: Option<String>) -> bool {
        let Some(c) = self.convs.get_mut(id) else { return false };
        c.model = model;
        self.save(id);
        true
    }

    pub fn load(config_dir: &Path, swarm_id: &str) -> Chats {
        let dir = config_dir.join("swarms").join(format!("chats-{swarm_id}"));
        let mut convs = HashMap::new();
        for e in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
            if let Some(c) = std::fs::read(e.path()).ok().and_then(|b| serde_json::from_slice::<Conversation>(&b).ok()) {
                convs.insert(c.id.clone(), c);
            }
        }
        convs.entry(GROUP.into()).or_insert_with(|| Conversation { id: GROUP.into(), title: "Group".into(), owner: None, messages: Vec::new(), updated: 0 , model: None });
        Chats { dir, convs }
    }

    fn save(&self, id: &str) {
        let Some(c) = self.convs.get(id) else { return };
        let r = crate::auth::write_private(&self.dir.join(format!("{id}.json")), &serde_json::to_vec(c).unwrap());
        if let Err(e) = r {
            eprintln!("could not save conversation {id}: {e:#}");
        }
    }

    /// May `person` open conversation `id`?
    pub fn can_open(&self, id: &str, person: &str) -> bool {
        self.convs.get(id).is_some_and(|c| c.owner.as_deref().is_none_or(|o| o == person))
    }

    pub fn get(&self, id: &str) -> Option<&Conversation> {
        self.convs.get(id)
    }

    /// The person's own conversations (newest first), without the messages.
    pub fn list(&self, person: &str) -> Vec<serde_json::Value> {
        let mut v: Vec<&Conversation> = self.convs.values().filter(|c| c.owner.as_deref() == Some(person)).collect();
        v.sort_by_key(|c| std::cmp::Reverse(c.updated));
        v.iter().map(|c| serde_json::json!({ "id": c.id, "title": c.title, "updated": c.updated, "count": c.messages.len() })).collect()
    }

    pub fn create(&mut self, person: &str, now: u64) -> String {
        let id = hex::encode(crate::auth::random_bytes::<8>());
        self.convs.insert(id.clone(), Conversation { id: id.clone(), title: NEW_TITLE.into(), owner: Some(person.into()), messages: Vec::new(), updated: now , model: None });
        self.save(&id);
        id
    }

    pub fn append(&mut self, id: &str, msg: ChatMsg) {
        let Some(c) = self.convs.get_mut(id) else { return };
        // A personal chat is named after its first question (unless it was renamed already).
        if c.owner.is_some() && c.messages.is_empty() && msg.role == "user" && c.title == NEW_TITLE {
            // Documents in the message ("--- file: NAME ---" ... ) do not make a title: the
            // question does, or else the first file's name.
            let question = msg.content.split("\n\n--- file: ").next().unwrap_or("").trim();
            let source = if question.is_empty() || question.starts_with("--- file: ") { msg.content.lines().find_map(|l| l.strip_prefix("--- file: ").and_then(|r| r.strip_suffix(" ---"))).unwrap_or("Document").to_string() } else { question.to_string() };
            let t: String = source.split_whitespace().collect::<Vec<_>>().join(" ");
            c.title = if t.chars().count() > 48 { format!("{}…", t.chars().take(47).collect::<String>()) } else { t };
        }
        c.updated = msg.at;
        c.messages.push(msg);
        if c.messages.len() > KEEP {
            let drop = c.messages.len() - KEEP;
            c.messages.drain(..drop);
        }
        self.save(id);
    }

    /// Empty a conversation (the group's "Clear"): its messages go for everyone.
    pub fn clear(&mut self, id: &str) {
        if let Some(c) = self.convs.get_mut(id) {
            c.messages.clear();
            self.save(id);
        }
    }

    pub fn delete(&mut self, id: &str) {
        if id != GROUP && self.convs.remove(id).is_some() {
            let _ = std::fs::remove_file(self.dir.join(format!("{id}.json")));
        }
    }

    /// A person's own conversations, whole (private chats on a device: what sync.rs sends).
    pub fn owned(&self, person: &str) -> Vec<Conversation> {
        self.convs.values().filter(|c| c.owner.as_deref() == Some(person)).cloned().collect()
    }

    /// Gives the person's messages their sync ids (once, kept).
    pub fn ensure_sids(&mut self, person: &str) {
        let ids: Vec<String> = self.convs.values().filter(|c| c.owner.as_deref() == Some(person) && c.messages.iter().any(|m| m.sid.is_none())).map(|c| c.id.clone()).collect();
        for id in ids {
            if let Some(c) = self.convs.get_mut(&id) {
                for m in c.messages.iter_mut().filter(|m| m.sid.is_none()) {
                    m.sid = Some(hex::encode(crate::auth::random_bytes::<8>()));
                }
            }
            self.save(&id);
        }
    }

    /// A conversation from another device (sync.rs): made here, or its title and model updated.
    pub fn put_conv(&mut self, id: &str, person: &str, title: &str, updated: u64, model: Option<String>) {
        let c = self.convs.entry(id.to_string()).or_insert_with(|| Conversation { id: id.into(), title: title.into(), owner: Some(person.into()), messages: Vec::new(), updated, model: None });
        c.title = title.into();
        c.model = model;
        c.updated = c.updated.max(updated);
        self.save(id);
    }

    /// A message from another device (sync.rs), in time order; once (by its sync id). Returns
    /// whether it was new here.
    pub fn insert_msg(&mut self, id: &str, person: &str, msg: ChatMsg) -> bool {
        let c = self.convs.entry(id.to_string()).or_insert_with(|| Conversation { id: id.into(), title: "Private chat".into(), owner: Some(person.into()), messages: Vec::new(), updated: msg.at, model: None });
        if msg.sid.is_some() && c.messages.iter().any(|m| m.sid == msg.sid) {
            return false;
        }
        let at = c.messages.iter().rposition(|m| m.at <= msg.at).map(|i| i + 1).unwrap_or(0);
        c.updated = c.updated.max(msg.at);
        c.messages.insert(at, msg);
        if c.messages.len() > KEEP {
            let drop = c.messages.len() - KEEP;
            c.messages.drain(..drop);
        }
        self.save(id);
        true
    }

    /// Pictures (their ids) that conversation `id` refers to.
    pub fn pictures_of(&self, id: &str) -> std::collections::HashSet<String> {
        self.convs.get(id).map(|c| c.messages.iter().flat_map(|m| m.pictures.iter().map(|p| p.id.clone())).collect()).unwrap_or_default()
    }

    /// Pictures any conversation refers to.
    pub fn pictures_in_use(&self) -> std::collections::HashSet<String> {
        self.convs.values().flat_map(|c| c.messages.iter().flat_map(|m| m.pictures.iter().map(|p| p.id.clone()))).collect()
    }

    /// Pictures of everything a person has (before `remove_person`).
    pub fn pictures_of_person(&self, person: &str) -> std::collections::HashSet<String> {
        self.convs.values().filter(|c| c.owner.as_deref() == Some(person)).flat_map(|c| c.messages.iter().flat_map(|m| m.pictures.iter().map(|p| p.id.clone()))).collect()
    }

    /// Forget everything a removed person had.
    pub fn remove_person(&mut self, person: &str) {
        let ids: Vec<String> = self.convs.values().filter(|c| c.owner.as_deref() == Some(person)).map(|c| c.id.clone()).collect();
        for id in ids {
            self.delete(&id);
        }
    }
}

/// A "New topic" line's role: the model sees only what comes after the last one.
pub const TOPIC: &str = "topic";

/// What the model sees for a conversation: in the group, every message is prefixed with its
/// author's name, and a short system message explains that.
pub fn model_messages(c: &Conversation) -> Vec<clamor_engine_ggml::ChatMessage> {
    model_messages_with(c, None).0
}

/// `model_messages`, with the messages' pictures for a model that sees (`words`: how many image
/// words a picture takes): the pictures of each message, in the same order as the messages.
/// Without `words`, pictures are left out.
pub fn model_messages_with(c: &Conversation, words: Option<&dyn Fn(&crate::pictures::PictureRef) -> u32>) -> (Vec<clamor_engine_ggml::ChatMessage>, Vec<Vec<crate::pictures::PictureRef>>) {
    let mut out = Vec::new();
    let mut pics = Vec::new();
    if c.owner.is_none() {
        out.push(clamor_engine_ggml::ChatMessage { role: "system".into(), content: "You are Clamor, the assistant in a group chat. Each person's message starts with their name and a colon. Answer the latest message directly, without starting your reply with a name, a label or a colon.".into(), ..Default::default() });
        pics.push(Vec::new());
    }
    // A "New topic" line: the model starts fresh after the last one (earlier messages stay
    // visible to people).
    let from = c.messages.iter().rposition(|m| m.role == TOPIC).map_or(0, |i| i + 1);
    for m in c.messages[from..].iter().filter(|m| m.error.is_none() && m.role != TOPIC) {
        let content = match (&m.by, c.owner.is_none(), m.role.as_str()) {
            (Some(by), true, "user") => format!("{by}: {}", m.content),
            (_, _, "assistant") => without_thinking(&m.content),
            _ => m.content.clone(),
        };
        let (counts, these) = match words {
            Some(w) => (m.pictures.iter().map(w).collect(), m.pictures.clone()),
            None => (Vec::new(), Vec::new()),
        };
        out.push(clamor_engine_ggml::ChatMessage { role: m.role.clone(), content, pictures: counts, ..Default::default() });
        pics.push(these);
    }
    (out, pics)
}

/// A reply as the model should see it later: its answer, without the thinking before it. A reply
/// cut off while still thinking has no answer at all; given back as it was, the model took its
/// own unfinished thoughts for the answer it had given.
pub fn without_thinking(reply: &str) -> String {
    match reply.rfind("</think>") {
        Some(i) => reply[i + "</think>".len()..].trim().to_string(),
        None if reply.trim_start().starts_with("<think>") => String::new(),
        None => reply.to_string(),
    }
}

/// Small models sometimes imitate the "Name: " format in a group chat: drop a leading name of
/// anyone in the conversation from a reply.
pub fn tidy_reply(c: &Conversation, reply: &str) -> String {
    let r = reply.trim();
    if c.owner.is_none() {
        for name in c.messages.iter().filter_map(|m| m.by.as_deref()).chain(["Clamor", "Assistant"]) {
            if let Some(rest) = r.strip_prefix(name).and_then(|x| x.strip_prefix(':')) {
                return rest.trim().to_string();
            }
            let lower = r.to_lowercase();
            if lower.starts_with(&format!("{}:", name.to_lowercase())) {
                return r[name.len() + 1..].trim().to_string();
            }
        }
    }
    r.to_string()
}

#[cfg(test)]
mod tests {
    /// The model sees its earlier answers without their thinking, and a reply cut off while
    /// still thinking as no answer (not as the thoughts).
    /// After a "New topic" line the model starts fresh; the messages before it stay (for
    /// people), and clearing empties the conversation.
    #[test]
    fn a_new_topic_starts_the_model_fresh() {
        let mut g = Conversation { id: GROUP.into(), title: "Group".into(), owner: None, messages: vec![], updated: 0 , model: None };
        g.messages.push(msg("user", "Old question", Some("Ann")));
        g.messages.push(msg("assistant", "Old answer", None));
        g.messages.push(ChatMsg { role: TOPIC.into(), by: Some("Bo".into()), at: 2, ..Default::default() });
        g.messages.push(msg("user", "New question", Some("Bo")));
        let m = model_messages(&g);
        assert_eq!(m.iter().map(|x| x.content.as_str()).collect::<Vec<_>>()[1..], ["Bo: New question"], "{m:?}");
        assert_eq!(g.messages.len(), 4, "the old messages stay");
        let dir = std::env::temp_dir().join(format!("clamor-chats-clear-{}", std::process::id()));
        let mut c = Chats::load(&dir, "s");
        c.append(GROUP, msg("user", "hi", Some("Ann")));
        c.clear(GROUP);
        assert!(c.get(GROUP).unwrap().messages.is_empty());
        assert!(Chats::load(&dir, "s").get(GROUP).unwrap().messages.is_empty(), "cleared on disk too");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn earlier_replies_lose_their_thinking() {
        assert_eq!(without_thinking("<think>\nhmm, Rome.\n</think>\n\nRome."), "Rome.");
        assert_eq!(without_thinking("<think>\nstill going and going"), "");
        assert_eq!(without_thinking("Just an answer."), "Just an answer.");
        let mut c = Conversation { id: "c".into(), title: "t".into(), owner: Some("p".into()), messages: vec![], updated: 0 , model: None };
        c.messages.push(ChatMsg { role: "user".into(), content: "Capital of Italy?".into(), by: None, at: 1, tok_s: None, error: None, stopped: false, ..Default::default() });
        c.messages.push(ChatMsg { role: "assistant".into(), content: "<think>\nlong thoughts".into(), by: None, at: 2, tok_s: None, error: None, stopped: false, ..Default::default() });
        let m = model_messages(&c);
        assert_eq!((m[1].role.as_str(), m[1].content.as_str()), ("assistant", ""));
    }

    use super::*;

    fn msg(role: &str, content: &str, by: Option<&str>) -> ChatMsg {
        ChatMsg { role: role.into(), content: content.into(), by: by.map(Into::into), at: 1, tok_s: None, error: None, stopped: false, ..Default::default() }
    }

    #[test]
    fn personal_chats_are_private_and_kept() {
        let dir = std::env::temp_dir().join(format!("clamor-chats-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut c = Chats::load(&dir, "s");
        let id = c.create("bea", 5);
        c.append(&id, msg("user", "What is   the capital of France?", Some("Bea")));
        assert!(c.can_open(&id, "bea") && !c.can_open(&id, "cal"), "personal");
        assert!(c.can_open(GROUP, "cal"), "the group is everyone's");
        assert_eq!(c.list("bea")[0]["title"], "What is the capital of France?");
        // A first message with a document: titled by the question, or the file's name.
        let id2 = c.create("bea", 2);
        c.append(&id2, ChatMsg { role: "user".into(), content: "Summarize this\n\n--- file: notes.md ---\n# Notes\n--- end of notes.md ---".into(), by: None, at: 2, tok_s: None, stopped: false, error: None, ..Default::default() });
        let id3 = c.create("bea", 3);
        c.append(&id3, ChatMsg { role: "user".into(), content: "--- file: plan.txt ---\nstep one\n--- end of plan.txt ---".into(), by: None, at: 3, tok_s: None, stopped: false, error: None, ..Default::default() });
        let titles: Vec<String> = c.list("bea").iter().map(|x| x["title"].as_str().unwrap().to_string()).collect();
        assert!(titles.contains(&"Summarize this".to_string()) && titles.contains(&"plan.txt".to_string()), "{titles:?}");
        assert!(c.list("cal").is_empty());
        let again = Chats::load(&dir, "s");
        assert_eq!(again.get(&id).unwrap().messages.len(), 1, "saved");
        c.remove_person("bea");
        assert!(c.get(&id).is_none() && Chats::load(&dir, "s").get(&id).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_model_sees_names_in_the_group_only() {
        let mut g = Conversation { id: GROUP.into(), title: "Group".into(), owner: None, messages: vec![], updated: 0 , model: None };
        g.messages.push(msg("user", "hi", Some("Bea")));
        let m = model_messages(&g);
        assert_eq!((m[0].role.as_str(), m[1].content.as_str()), ("system", "Bea: hi"));
        assert_eq!(tidy_reply(&g, "Bea: Paris."), "Paris.");
        assert_eq!(tidy_reply(&g, "bea: Paris."), "Paris.");
        assert_eq!(tidy_reply(&g, "Paris: a city."), "Paris: a city.", "only names of people in the chat");
        assert_eq!(tidy_reply(&g, "Clamor: Paris."), "Paris.", "nor its own name");
        g.owner = Some("bea".into());
        assert_eq!(model_messages(&g)[0].content, "hi");
        assert_eq!(tidy_reply(&g, "Bea: hi"), "Bea: hi", "personal chats are left alone");
    }

    #[test]
    fn a_renamed_chat_keeps_its_name() {
        let dir = std::env::temp_dir().join(format!("clamor-chats-rename-{}", std::process::id()));
        let mut c = Chats::load(&dir, "s");
        let id = c.create("bea", 1);
        assert_eq!(c.rename(&id, "  Dune   books \n").as_deref(), Some("Dune books"));
        c.append(&id, ChatMsg { role: "user".into(), content: "What about the books after Chapterhouse?".into(), at: 2, ..Default::default() });
        assert_eq!(c.list("bea")[0]["title"], "Dune books", "the first question must not undo a rename");
        assert!(c.rename(&id, "   ").is_none(), "no empty names");
        assert!(c.rename(GROUP, "Ours").is_none(), "the group keeps its name");
        assert_eq!(c.rename(&id, &"x".repeat(200)).unwrap().chars().count(), MAX_TITLE);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
