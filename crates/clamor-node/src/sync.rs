//! Private chats on all of a person's devices.
//!
//! Each person has a **chat key** that only their own devices hold. Their devices keep their
//! private conversations as before, and also put every change (a new chat, a message, a
//! deletion) on the coordinator, encrypted with that key: the coordinator stores and hands out
//! these pieces, so devices that are never on at the same time still catch up, but it cannot read
//! them. Each device merges what the others wrote (messages are only added, never changed in
//! place, so two devices writing while apart lose nothing).
//!
//! **Linking.** A device gets the chat key from another device of the same person, sealed to it
//! (X25519 between the two devices, keys derived from their swarm identities). The coordinator
//! keeps the list of a person's devices, so it could slip in a device of its own: a device
//! therefore hands its key only to devices the person has linked by hand, after checking that
//! both screens show the same six-digit code (computed from both devices' keys, so a stand-in
//! shows a different one). The first device of a person makes the key; linking is needed once
//! per new device.
//!
//! What the coordinator still sees: which person's devices sync, when, and how much.

use crate::auth::{hkdf32, random_bytes};
use anyhow::{anyhow, bail, Context, Result};
use base64::Engine;
use ed25519_dalek::{Signature, SigningKey, Verifier, VerifyingKey};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

const B64: base64::engine::GeneralPurpose = base64::engine::general_purpose::STANDARD;

// ------------------------------------------------------------------ keys and sealing

/// This device's sync key pair (X25519), derived from its identity in the swarm: nothing new to
/// keep, and separate from the signing key itself.
pub fn x_secret(sk: &SigningKey) -> [u8; 32] {
    hkdf32(&sk.to_bytes(), b"", b"clamor private sync x25519 v1")
}

pub fn x_public(sk: &SigningKey) -> [u8; 32] {
    curve25519_dalek::MontgomeryPoint::mul_base_clamped(x_secret(sk)).to_bytes()
}

const X_SIG_CONTEXT: &[u8] = b"clamor private sync key v1";

/// The device's signature over its sync key, so other devices know it is that device's.
pub fn sign_x(sk: &SigningKey, x: &[u8; 32]) -> String {
    use ed25519_dalek::Signer;
    hex::encode(sk.sign(&[X_SIG_CONTEXT, x].concat()).to_bytes())
}

pub fn verify_x(ed: &str, x: &[u8; 32], sig: &str) -> bool {
    let Some(vk) = hex::decode(ed).ok().and_then(|b| <[u8; 32]>::try_from(b).ok()).and_then(|b| VerifyingKey::from_bytes(&b).ok()) else { return false };
    let Some(sig) = hex::decode(sig).ok().and_then(|b| <[u8; 64]>::try_from(b).ok()).map(|b| Signature::from_bytes(&b)) else { return false };
    vk.verify(&[X_SIG_CONTEXT, x].concat(), &sig).is_ok()
}

/// The code both devices show when linking: from both devices' identities and sync keys, the
/// same on either side, different if anyone stands in between.
pub fn link_code(a_ed: &str, a_x: &[u8; 32], b_ed: &str, b_x: &[u8; 32]) -> String {
    let (first, second) = if a_ed <= b_ed { ((a_ed, a_x), (b_ed, b_x)) } else { ((b_ed, b_x), (a_ed, a_x)) };
    let h = Sha256::new().chain_update(b"clamor link v1").chain_update(first.0.as_bytes()).chain_update(first.1).chain_update(second.0.as_bytes()).chain_update(second.1).finalize();
    let n = u32::from_be_bytes([h[0], h[1], h[2], h[3]]) % 1_000_000;
    format!("{:03} {:03}", n / 1000, n % 1000)
}

/// A chat key's short name (to tell keys apart; reveals nothing about the key).
pub fn key_id(key: &[u8; 32]) -> String {
    hex::encode(&Sha256::new().chain_update(b"clamor chat key id").chain_update(key).finalize()[..8])
}

fn aead_seal(key: &[u8; 32], aad: &[u8], plain: &[u8]) -> Vec<u8> {
    use ring::aead::{Aad, LessSafeKey, Nonce, UnboundKey, CHACHA20_POLY1305};
    let k = LessSafeKey::new(UnboundKey::new(&CHACHA20_POLY1305, key).expect("32-byte key"));
    let nonce = random_bytes::<12>();
    let mut buf = plain.to_vec();
    k.seal_in_place_append_tag(Nonce::assume_unique_for_key(nonce), Aad::from(aad), &mut buf).expect("seal");
    [nonce.as_slice(), &buf].concat()
}

fn aead_open(key: &[u8; 32], aad: &[u8], sealed: &[u8]) -> Result<Vec<u8>> {
    use ring::aead::{Aad, LessSafeKey, Nonce, UnboundKey, CHACHA20_POLY1305};
    if sealed.len() < 12 + 16 {
        bail!("too short");
    }
    let k = LessSafeKey::new(UnboundKey::new(&CHACHA20_POLY1305, key).expect("32-byte key"));
    let nonce: [u8; 12] = sealed[..12].try_into().unwrap();
    let mut buf = sealed[12..].to_vec();
    let plain = k.open_in_place(Nonce::assume_unique_for_key(nonce), Aad::from(aad), &mut buf).map_err(|_| anyhow!("cannot decrypt"))?;
    Ok(plain.to_vec())
}

/// The key two devices share for sealing the chat key from one to the other.
fn box_key(my: &SigningKey, my_ed: &str, their_ed: &str, their_x: &[u8; 32]) -> [u8; 32] {
    let dh = curve25519_dalek::MontgomeryPoint(*their_x).mul_clamped(x_secret(my)).to_bytes();
    let (a, b) = if my_ed <= their_ed { (my_ed, their_ed) } else { (their_ed, my_ed) };
    hkdf32(&dh, format!("{a}{b}").as_bytes(), b"clamor chat key box v1")
}

/// The chat key, sealed from this device to another.
pub fn seal_key(my: &SigningKey, my_ed: &str, to_ed: &str, to_x: &[u8; 32], chat_key: &[u8; 32]) -> String {
    let aad = format!("{my_ed}>{to_ed}");
    B64.encode(aead_seal(&box_key(my, my_ed, to_ed, to_x), aad.as_bytes(), chat_key))
}

/// A chat key sealed to this device by `from_ed`.
pub fn open_key(my: &SigningKey, my_ed: &str, from_ed: &str, from_x: &[u8; 32], sealed: &str) -> Result<[u8; 32]> {
    let aad = format!("{from_ed}>{my_ed}");
    let plain = aead_open(&box_key(my, my_ed, from_ed, from_x), aad.as_bytes(), &B64.decode(sealed)?)?;
    plain.try_into().map_err(|_| anyhow!("not a key"))
}

/// A piece of the log: the key's id, then the sealed events.
pub fn seal_blob(chat_key: &[u8; 32], events: &[Event]) -> String {
    let id = key_id(chat_key);
    let plain = serde_json::to_vec(&Blob { v: 1, events: events.to_vec() }).unwrap();
    format!("{id}.{}", B64.encode(aead_seal(chat_key, format!("clamor sync blob v1 {id}").as_bytes(), &plain)))
}

/// The events in a piece, or None if it was sealed with another key (or damaged).
pub fn open_blob(chat_key: &[u8; 32], blob: &str) -> Option<Vec<Event>> {
    let (id, rest) = blob.split_once('.')?;
    if id != key_id(chat_key) {
        return None;
    }
    let plain = aead_open(chat_key, format!("clamor sync blob v1 {id}").as_bytes(), &B64.decode(rest).ok()?).ok()?;
    serde_json::from_slice::<Blob>(&plain).ok().map(|b| b.events)
}

#[derive(Serialize, Deserialize)]
struct Blob {
    v: u32,
    events: Vec<Event>,
}

/// A change to a person's private chats.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "t", rename_all = "lowercase")]
pub enum Event {
    /// A conversation (its title and model; new or changed).
    Conv { id: String, title: String, updated: u64, #[serde(default)] model: Option<String> },
    /// A message (identified by its `sid`).
    Msg { conv: String, msg: crate::chats::ChatMsg },
    Delete { conv: String, at: u64 },
    /// In a compacted log: the conversations that exist. Any other conversation a device got
    /// from the log before is gone.
    Live { convs: Vec<String> },
}

// ------------------------------------------------------------------ the coordinator's side

/// What the coordinator keeps for one person: their devices' sync keys, sealed chat keys, and
/// the log of encrypted pieces.
#[derive(Default, Serialize, Deserialize)]
pub struct Store {
    /// By device (its swarm identity, hex).
    #[serde(default)]
    pub devices: HashMap<String, DeviceEntry>,
    #[serde(default)]
    pub boxes: Vec<KeyBox>,
    /// Pieces up to here were replaced by a compacted copy (kept with seq = base).
    #[serde(default)]
    pub base: u64,
    #[serde(default)]
    pub head: u64,
    #[serde(default)]
    pub log: Vec<Entry>,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct DeviceEntry {
    pub x: String,
    pub sig: String,
    /// The chat key it holds, if any (its id).
    #[serde(default)]
    pub key_id: Option<String>,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct KeyBox {
    pub from: String,
    pub to: String,
    pub key_id: String,
    pub sealed: String,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Entry {
    pub seq: u64,
    pub from: String,
    pub blob: String,
}

/// Pieces kept per person before a device is asked to compact them.
pub const COMPACT_AFTER: u64 = 400;
/// Largest piece accepted.
pub const MAX_BLOB: usize = 2 << 20;
/// Largest request (pieces sent at once, or a compacted copy).
pub const MAX_REQUEST: usize = 96 << 20;
/// The most a person's log may hold.
pub const MAX_LOG_BYTES: usize = 256 << 20;

static STORE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn store_path(config_dir: &Path, swarm_id: &str, person: &str) -> PathBuf {
    config_dir.join("swarms").join(format!("sync-{swarm_id}")).join(format!("{}.json", hex::encode(person.as_bytes())))
}

impl Store {
    pub fn load(config_dir: &Path, swarm_id: &str, person: &str) -> Store {
        std::fs::read(store_path(config_dir, swarm_id, person)).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
    }

    pub fn save(&self, config_dir: &Path, swarm_id: &str, person: &str) -> Result<()> {
        crate::auth::write_private(&store_path(config_dir, swarm_id, person), &serde_json::to_vec(self)?)
    }

    fn bytes(&self) -> usize {
        self.log.iter().map(|e| e.blob.len()).sum()
    }
}

/// A removed person's pieces go with them.
pub fn forget_person(config_dir: &Path, swarm_id: &str, person: &str) {
    let _g = STORE_LOCK.lock().unwrap();
    let _ = std::fs::remove_file(store_path(config_dir, swarm_id, person));
}

/// Who is asking: a device of a person (only devices sync: they sign with their key).
pub struct Asker {
    pub person: String,
    pub key: String,
}

#[derive(Deserialize)]
pub struct HelloReq {
    pub x: String,
    pub sig: String,
    #[serde(default)]
    pub key_id: Option<String>,
}

/// POST /api/sync/hello: register this device's sync key (and which chat key it holds); answers
/// the person's devices and the keys sealed to this one.
pub fn hello(config_dir: &Path, swarm_id: &str, approved: &[crate::auth::ApprovedDevice], names: &std::collections::BTreeMap<String, String>, who: &Asker, req: HelloReq) -> Result<serde_json::Value> {
    let x: [u8; 32] = hex::decode(&req.x).ok().and_then(|b| b.try_into().ok()).context("x: 32 bytes, hex")?;
    if !verify_x(&who.key, &x, &req.sig) {
        bail!("the sync key is not signed by this device");
    }
    let _g = STORE_LOCK.lock().unwrap();
    let mut s = Store::load(config_dir, swarm_id, &who.person);
    s.devices.insert(who.key.clone(), DeviceEntry { x: req.x, sig: req.sig, key_id: req.key_id });
    // Only devices the swarm still has, of this person.
    let mine = |k: &str| approved.iter().any(|d| d.key == k && d.person == who.person);
    s.devices.retain(|k, _| mine(k));
    s.boxes.retain(|b| mine(&b.from) && mine(&b.to));
    s.save(config_dir, swarm_id, &who.person)?;
    let name = |k: &str| approved.iter().find(|d| d.key == k).map(|d| names.get(&d.name).cloned().unwrap_or_else(|| d.name.clone())).unwrap_or_default();
    let devices: Vec<serde_json::Value> = s.devices.iter().map(|(k, d)| serde_json::json!({ "ed": k, "name": name(k), "x": d.x, "sig": d.sig, "key_id": d.key_id })).collect();
    let boxes: Vec<&KeyBox> = s.boxes.iter().filter(|b| b.to == who.key).collect();
    Ok(serde_json::json!({ "devices": devices, "boxes": boxes, "base": s.base, "head": s.head }))
}

#[derive(Deserialize)]
pub struct BoxReq {
    pub to: String,
    pub key_id: String,
    pub sealed: String,
}

/// POST /api/sync/box: a chat key sealed to another device of the same person.
pub fn put_box(config_dir: &Path, swarm_id: &str, who: &Asker, req: BoxReq) -> Result<()> {
    let _g = STORE_LOCK.lock().unwrap();
    let mut s = Store::load(config_dir, swarm_id, &who.person);
    if !s.devices.contains_key(&req.to) || !s.devices.contains_key(&who.key) {
        bail!("not a device of yours that syncs private chats");
    }
    s.boxes.retain(|b| !(b.from == who.key && b.to == req.to));
    s.boxes.push(KeyBox { from: who.key.clone(), to: req.to, key_id: req.key_id, sealed: req.sealed });
    s.save(config_dir, swarm_id, &who.person)
}

/// GET /api/sync/log?after=N: the pieces after N (a compacted copy too, if N is before it).
pub fn log_after(config_dir: &Path, swarm_id: &str, who: &Asker, after: u64) -> serde_json::Value {
    let _g = STORE_LOCK.lock().unwrap();
    let s = Store::load(config_dir, swarm_id, &who.person);
    let entries: Vec<&Entry> = s.log.iter().filter(|e| e.seq > after).collect();
    serde_json::json!({ "entries": entries, "base": s.base, "head": s.head, "compact": s.head - s.base > COMPACT_AFTER })
}

#[derive(Deserialize)]
pub struct PushReq {
    pub blobs: Vec<String>,
}

/// POST /api/sync/log: add pieces.
pub fn push(config_dir: &Path, swarm_id: &str, who: &Asker, req: PushReq) -> Result<u64> {
    if req.blobs.iter().any(|b| b.len() > MAX_BLOB) {
        bail!("a piece is too large");
    }
    let _g = STORE_LOCK.lock().unwrap();
    let mut s = Store::load(config_dir, swarm_id, &who.person);
    if !s.devices.contains_key(&who.key) {
        bail!("say hello first");
    }
    if s.bytes() + req.blobs.iter().map(|b| b.len()).sum::<usize>() > MAX_LOG_BYTES {
        bail!("this person's private chats take too much room on the coordinator; delete some chats");
    }
    for blob in req.blobs {
        s.head += 1;
        s.log.push(Entry { seq: s.head, from: who.key.clone(), blob });
    }
    s.save(config_dir, swarm_id, &who.person)?;
    Ok(s.head)
}

#[derive(Deserialize)]
pub struct CompactReq {
    pub upto: u64,
    pub blobs: Vec<String>,
}

/// POST /api/sync/compact: a device that has everything up to `upto` replaces those pieces with
/// a copy of the chats as they are (deleted chats leave the coordinator then).
pub fn compact(config_dir: &Path, swarm_id: &str, who: &Asker, req: CompactReq) -> Result<()> {
    if req.blobs.iter().any(|b| b.len() > MAX_BLOB) {
        bail!("a piece is too large");
    }
    let _g = STORE_LOCK.lock().unwrap();
    let mut s = Store::load(config_dir, swarm_id, &who.person);
    if !s.devices.contains_key(&who.key) || req.upto <= s.base || req.upto > s.head {
        bail!("out of date: pull first");
    }
    s.log.retain(|e| e.seq > req.upto);
    let copy: Vec<Entry> = req.blobs.into_iter().map(|blob| Entry { seq: req.upto, from: who.key.clone(), blob }).collect();
    s.log.splice(0..0, copy);
    s.base = req.upto;
    s.save(config_dir, swarm_id, &who.person)
}

// ------------------------------------------------------------------ the device's side

/// This device's sync state for one swarm (kept in its config, never sent anywhere).
#[derive(Default, Serialize, Deserialize)]
pub struct DeviceState {
    /// Sync on (the default) or off for this device.
    #[serde(default = "yes")]
    pub on: bool,
    /// The person's chat key (base64).
    #[serde(default)]
    pub key: Option<String>,
    /// Own devices linked by hand (their identities): the only ones keys go to or come from.
    #[serde(default)]
    pub linked: Vec<String>,
    /// Devices this device has sealed the current key to.
    #[serde(default)]
    pub boxed: HashMap<String, String>,
    /// The last piece applied.
    #[serde(default)]
    pub applied: u64,
    /// What the log already has, per conversation: its header and its messages.
    #[serde(default)]
    pub synced: HashMap<String, Synced>,
    /// Conversations deleted (so pieces written before the deletion don't bring them back).
    #[serde(default)]
    pub deleted: HashMap<String, u64>,
}

fn yes() -> bool {
    true
}

#[derive(Clone, Default, Serialize, Deserialize)]
pub struct Synced {
    pub header: String,
    pub sids: HashSet<String>,
}

impl DeviceState {
    fn path(config_dir: &Path, swarm_id: &str) -> PathBuf {
        config_dir.join("private").join("swarms").join(format!("sync-{swarm_id}.json"))
    }

    pub fn load(config_dir: &Path, swarm_id: &str) -> DeviceState {
        std::fs::read(Self::path(config_dir, swarm_id)).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(DeviceState { on: true, ..Default::default() })
    }

    /// Saves the sync's own progress, keeping what the person set meanwhile (on/off, links: set
    /// by the screen while a sync round was under way).
    pub fn save_progress(&mut self, config_dir: &Path, swarm_id: &str) {
        let _g = DEVICE_LOCK.lock().unwrap();
        let now = Self::load(config_dir, swarm_id);
        self.on = now.on;
        self.linked = now.linked;
        self.boxed.retain(|ed, _| self.linked.contains(ed));
        self.write(config_dir, swarm_id);
    }

    /// Changes what the person sets (on/off, links), keeping the sync's progress.
    pub fn update(config_dir: &Path, swarm_id: &str, f: impl FnOnce(&mut DeviceState)) {
        let _g = DEVICE_LOCK.lock().unwrap();
        let mut st = Self::load(config_dir, swarm_id);
        f(&mut st);
        st.write(config_dir, swarm_id);
    }

    fn write(&self, config_dir: &Path, swarm_id: &str) {
        if let Err(e) = crate::auth::write_private(&Self::path(config_dir, swarm_id), &serde_json::to_vec(self).unwrap()) {
            eprintln!("could not save private chat sync state: {e:#}");
        }
    }

    pub fn chat_key(&self) -> Option<[u8; 32]> {
        self.key.as_deref().and_then(|k| B64.decode(k).ok()).and_then(|b| b.try_into().ok())
    }
}

static DEVICE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// What the device last heard, for its screen.
#[derive(Clone, Default, Serialize)]
pub struct View {
    /// "off", "waiting" (for a link), "synced", "error".
    pub state: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    pub devices: Vec<DeviceView>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_ok: Option<u64>,
}

#[derive(Clone, Serialize)]
pub struct DeviceView {
    pub ed: String,
    pub name: String,
    pub linked: bool,
    pub code: String,
    /// It holds the person's chat key (the same as this device's, once linked both ways).
    pub has_key: bool,
}

fn header_of(c: &crate::chats::Conversation) -> String {
    format!("{}\u{1}{}", c.title, c.model.as_deref().unwrap_or(""))
}

/// Local changes not yet in the log (and gives messages their sync ids).
pub fn changes(chats: &mut crate::chats::Chats, st: &mut DeviceState) -> Vec<Event> {
    let mut out = Vec::new();
    chats.ensure_sids(crate::private::ME);
    let live: Vec<crate::chats::Conversation> = chats.owned(crate::private::ME);
    let live_ids: HashSet<&str> = live.iter().map(|c| c.id.as_str()).collect();
    for c in &live {
        let s = st.synced.entry(c.id.clone()).or_default();
        let h = header_of(c);
        if s.header != h {
            out.push(Event::Conv { id: c.id.clone(), title: c.title.clone(), updated: c.updated, model: c.model.clone() });
            s.header = h;
        }
        for m in &c.messages {
            let sid = m.sid.clone().unwrap_or_default();
            if s.sids.insert(sid) {
                out.push(Event::Msg { conv: c.id.clone(), msg: m.clone() });
            }
        }
    }
    let gone: Vec<String> = st.synced.keys().filter(|k| !live_ids.contains(k.as_str())).cloned().collect();
    for id in gone {
        st.synced.remove(&id);
        let at = clamor_proto::unix_now();
        st.deleted.insert(id.clone(), at);
        out.push(Event::Delete { conv: id, at });
    }
    out
}

/// Applies another device's changes here. Returns whether anything changed.
pub fn apply(chats: &mut crate::chats::Chats, st: &mut DeviceState, events: Vec<Event>) -> bool {
    let mut changed = false;
    for e in events {
        match e {
            Event::Conv { id, title, updated, model } => {
                if st.deleted.contains_key(&id) {
                    continue;
                }
                chats.put_conv(&id, crate::private::ME, &title, updated, model.clone());
                let s = st.synced.entry(id.clone()).or_default();
                s.header = format!("{title}\u{1}{}", model.as_deref().unwrap_or(""));
                changed = true;
            }
            Event::Msg { conv, msg } => {
                if st.deleted.contains_key(&conv) {
                    continue;
                }
                let Some(sid) = msg.sid.clone() else { continue };
                if chats.insert_msg(&conv, crate::private::ME, msg) {
                    changed = true;
                }
                st.synced.entry(conv).or_default().sids.insert(sid);
            }
            Event::Delete { conv, at } => {
                st.deleted.insert(conv.clone(), at);
                st.synced.remove(&conv);
                if chats.get(&conv).is_some() {
                    chats.delete(&conv);
                    changed = true;
                }
            }
            Event::Live { convs } => {
                let keep: HashSet<String> = convs.into_iter().collect();
                // Only conversations the log had before: ones made here and not sent yet stay.
                let gone: Vec<String> = st.synced.keys().filter(|k| !keep.contains(*k)).cloned().collect();
                for id in gone {
                    st.synced.remove(&id);
                    st.deleted.insert(id.clone(), clamor_proto::unix_now());
                    if chats.get(&id).is_some() {
                        chats.delete(&id);
                        changed = true;
                    }
                }
            }
        }
    }
    changed
}

/// The chats as they are, for a compacted log, in pieces of a reasonable size.
pub fn snapshot(chats: &crate::chats::Chats, st: &DeviceState) -> Vec<Vec<Event>> {
    let mut pieces = vec![vec![Event::Live { convs: chats.owned(crate::private::ME).iter().map(|c| c.id.clone()).collect() }]];
    let mut size = 0usize;
    for c in chats.owned(crate::private::ME) {
        if !st.synced.contains_key(&c.id) {
            continue; // not sent yet: it goes as a change
        }
        let mut evs = vec![Event::Conv { id: c.id.clone(), title: c.title.clone(), updated: c.updated, model: c.model.clone() }];
        evs.extend(c.messages.iter().filter(|m| m.sid.is_some()).map(|m| Event::Msg { conv: c.id.clone(), msg: m.clone() }));
        for e in evs {
            let n = serde_json::to_vec(&e).map(|v| v.len()).unwrap_or(0);
            if size + n > MAX_BLOB / 2 && !pieces.last().unwrap().is_empty() {
                pieces.push(Vec::new());
                size = 0;
            }
            size += n;
            pieces.last_mut().unwrap().push(e);
        }
    }
    pieces
}

/// Splits changes into pieces small enough to send.
fn pieces(events: Vec<Event>) -> Vec<Vec<Event>> {
    let mut out: Vec<Vec<Event>> = vec![Vec::new()];
    let mut size = 0usize;
    for e in events {
        let n = serde_json::to_vec(&e).map(|v| v.len()).unwrap_or(0);
        if size + n > MAX_BLOB / 2 && !out.last().unwrap().is_empty() {
            out.push(Vec::new());
            size = 0;
        }
        size += n;
        out.last_mut().unwrap().push(e);
    }
    out.retain(|p| !p.is_empty());
    out
}

/// How often a device syncs (and at once after a change here, or when asked).
pub const SYNC_SECS: u64 = 10;
static SYNC_NUDGE: tokio::sync::Notify = tokio::sync::Notify::const_new();

/// Sync soon (a private chat changed here, or a link was confirmed).
pub fn nudge() {
    SYNC_NUDGE.notify_one();
}

/// The device's sync, for as long as it is in the swarm.
pub async fn run(target: crate::dashproxy::Shared, private: crate::private::Shared) {
    loop {
        if let Err(e) = tick(&target, &private).await {
            let mut p = private.lock().unwrap();
            if p.sync_view.state != "off" {
                p.sync_view.state = "error";
                p.sync_view.message = Some(format!("{e:#}"));
            }
        }
        tokio::select! {
            _ = tokio::time::sleep(std::time::Duration::from_secs(SYNC_SECS)) => {}
            _ = SYNC_NUDGE.notified() => {}
        }
    }
}

async fn call(target: &crate::dashproxy::Shared, method: &str, path: &str, body: Option<serde_json::Value>) -> Result<serde_json::Value> {
    let (status, bytes) = crate::dashproxy::call(target, method, path, body.map(|b| b.to_string().into_bytes()).unwrap_or_default()).await?;
    if status != 200 {
        bail!("{}", String::from_utf8_lossy(&bytes));
    }
    Ok(serde_json::from_slice(&bytes)?)
}

async fn tick(target: &crate::dashproxy::Shared, private: &crate::private::Shared) -> Result<()> {
    let Some(sk) = target.read().unwrap().as_ref().map(|t| t.key.clone()) else { return Ok(()) };
    let (config_dir, swarm_id) = {
        let p = private.lock().unwrap();
        match (&p.swarm_id, &p.chats) {
            (Some(id), Some(_)) => (p.config_dir.clone(), id.clone()),
            _ => return Ok(()),
        }
    };
    let mut st = DeviceState::load(&config_dir, &swarm_id);
    if !st.on {
        private.lock().unwrap().sync_view = View { state: "off", ..Default::default() };
        return Ok(());
    }
    let my_ed = hex::encode(sk.verifying_key().to_bytes());
    let my_x = x_public(&sk);
    let key_id_now = st.chat_key().map(|k| key_id(&k));
    let hello = call(target, "POST", "/api/sync/hello", Some(serde_json::json!({ "x": hex::encode(my_x), "sig": sign_x(&sk, &my_x), "key_id": key_id_now }))).await?;

    // The person's other devices that sync, with their (verified) sync keys.
    let mut others: Vec<(String, String, [u8; 32], Option<String>)> = Vec::new();
    for d in hello["devices"].as_array().into_iter().flatten() {
        let (Some(ed), Some(x), Some(sig)) = (d["ed"].as_str(), d["x"].as_str(), d["sig"].as_str()) else { continue };
        let Some(x) = hex::decode(x).ok().and_then(|b| <[u8; 32]>::try_from(b).ok()) else { continue };
        if ed == my_ed || !verify_x(ed, &x, sig) {
            continue;
        }
        others.push((ed.to_string(), d["name"].as_str().unwrap_or("").to_string(), x, d["key_id"].as_str().map(str::to_string)));
    }

    // The chat key: from a linked device, or made here if no device of this person has one.
    let mut fresh = false;
    for b in hello["boxes"].as_array().into_iter().flatten() {
        let (Some(from), Some(sealed)) = (b["from"].as_str(), b["sealed"].as_str()) else { continue };
        if !st.linked.iter().any(|l| l == from) {
            continue;
        }
        let Some((_, _, x, _)) = others.iter().find(|o| o.0 == from) else { continue };
        let Ok(k) = open_key(&sk, &my_ed, from, x, sealed) else { continue };
        let theirs = key_id(&k);
        // Two keys (two devices started apart): the smaller id wins, everywhere.
        if st.chat_key().is_none_or(|mine| theirs < key_id(&mine)) {
            st.key = Some(B64.encode(k));
            st.applied = 0;
            st.synced.clear();
            st.boxed.clear();
            fresh = true;
        }
    }
    if st.key.is_none() && !others.iter().any(|o| o.3.is_some()) {
        st.key = Some(B64.encode(random_bytes::<32>()));
        fresh = true;
    }
    if fresh {
        st.save_progress(&config_dir, &swarm_id);
        nudge();
    }
    let view_devices: Vec<DeviceView> = others.iter().map(|(ed, name, x, kid)| DeviceView { ed: ed.clone(), name: name.clone(), linked: st.linked.contains(ed), code: link_code(&my_ed, &my_x, ed, x), has_key: kid.is_some() && *kid == st.chat_key().map(|k| key_id(&k)) }).collect();
    let Some(chat_key) = st.chat_key() else {
        let p = &mut private.lock().unwrap();
        p.sync_view = View { state: "waiting", message: Some("Link this device with one of your others to see your private chats here".into()), devices: view_devices, last_ok: p.sync_view.last_ok };
        return Ok(());
    };
    let kid = key_id(&chat_key);

    // The key to linked devices that lack it.
    for (ed, _, x, their) in &others {
        if st.linked.contains(ed) && their.as_deref() != Some(kid.as_str()) && st.boxed.get(ed) != Some(&kid) {
            call(target, "POST", "/api/sync/box", Some(serde_json::json!({ "to": ed, "key_id": kid, "sealed": seal_key(&sk, &my_ed, ed, x, &chat_key) }))).await?;
            st.boxed.insert(ed.clone(), kid.clone());
        }
    }

    // Theirs, then ours.
    let log = call(target, "GET", &format!("/api/sync/log?after={}", st.applied), None).await?;
    let mut events = Vec::new();
    let mut last = st.applied;
    for e in log["entries"].as_array().into_iter().flatten() {
        let seq = e["seq"].as_u64().unwrap_or(0);
        last = last.max(seq);
        if e["from"].as_str() == Some(my_ed.as_str()) && seq > log["base"].as_u64().unwrap_or(0) {
            continue; // our own (a compacted copy is applied whoever made it)
        }
        if let Some(evs) = e["blob"].as_str().and_then(|b| open_blob(&chat_key, b)) {
            events.extend(evs);
        }
    }
    let head = log["head"].as_u64().unwrap_or(last);
    let (outgoing, before) = {
        let mut p = private.lock().unwrap();
        let chats = p.chats.as_mut().context("no chats")?;
        apply(chats, &mut st, events);
        let before = (st.synced.clone(), st.deleted.clone());
        (changes(chats, &mut st), before)
    };
    st.applied = last.max(st.applied);
    let had_deletes = outgoing.iter().any(|e| matches!(e, Event::Delete { .. }));
    if !outgoing.is_empty() {
        let blobs: Vec<String> = pieces(outgoing).iter().map(|p| seal_blob(&chat_key, p)).collect();
        let r = call(target, "POST", "/api/sync/log", Some(serde_json::json!({ "blobs": blobs }))).await;
        if let Err(e) = r {
            // Not sent: found again (and sent) next time.
            (st.synced, st.deleted) = before;
            st.save_progress(&config_dir, &swarm_id);
            return Err(e);
        }
    }
    st.save_progress(&config_dir, &swarm_id);

    // Deleted chats leave the coordinator, and long logs shrink: a copy of the chats as they are.
    // Only with everything up to `head` applied here, so the copy has it all; pieces sent since
    // (ours just now, or anyone's) stay as they are.
    let base = log["base"].as_u64().unwrap_or(0);
    if (had_deletes || log["compact"] == true) && st.applied >= head && head > base {
        let copy = {
            let p = private.lock().unwrap();
            snapshot(p.chats.as_ref().context("no chats")?, &st)
        };
        let blobs: Vec<String> = copy.iter().map(|p| seal_blob(&chat_key, p)).collect();
        let _ = call(target, "POST", "/api/sync/compact", Some(serde_json::json!({ "upto": head, "blobs": blobs }))).await;
    }
    let mut p = private.lock().unwrap();
    p.sync_view = View { state: "synced", message: None, devices: view_devices, last_ok: Some(clamor_proto::unix_now()) };
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chats::{ChatMsg, Chats};

    fn key(n: u8) -> SigningKey {
        SigningKey::from_bytes(&[n; 32])
    }

    #[test]
    fn keys_seal_between_two_devices_only() {
        let (a, b, c) = (key(1), key(2), key(3));
        let ed = |k: &SigningKey| hex::encode(k.verifying_key().to_bytes());
        let chat = random_bytes::<32>();
        let sealed = seal_key(&a, &ed(&a), &ed(&b), &x_public(&b), &chat);
        assert_eq!(open_key(&b, &ed(&b), &ed(&a), &x_public(&a), &sealed).unwrap(), chat);
        assert!(open_key(&c, &ed(&c), &ed(&a), &x_public(&a), &sealed).is_err(), "another device can't open it");
        // Signed sync keys; a key signed by another device is refused.
        let xb = x_public(&b);
        assert!(verify_x(&ed(&b), &xb, &sign_x(&b, &xb)));
        assert!(!verify_x(&ed(&b), &xb, &sign_x(&c, &xb)));
        // Both sides show the same code; a stand-in shows another.
        let code = link_code(&ed(&a), &x_public(&a), &ed(&b), &xb);
        assert_eq!(code, link_code(&ed(&b), &xb, &ed(&a), &x_public(&a)));
        assert_ne!(code, link_code(&ed(&a), &x_public(&a), &ed(&c), &x_public(&c)));
        assert_eq!(code.len(), 7);
    }

    #[test]
    fn pieces_open_only_with_their_key() {
        let k = random_bytes::<32>();
        let evs = vec![Event::Delete { conv: "x".into(), at: 5 }];
        let blob = seal_blob(&k, &evs);
        assert!(!blob.contains('x') || !blob.contains("\"conv\""), "sealed");
        assert_eq!(open_blob(&k, &blob), Some(evs));
        assert_eq!(open_blob(&random_bytes::<32>(), &blob), None);
    }

    fn msg(role: &str, text: &str, at: u64) -> ChatMsg {
        ChatMsg { role: role.into(), content: text.into(), at, ..Default::default() }
    }

    /// Two devices write while apart, then sync through a log: both end with everything, in time
    /// order, once each; a chat deleted on one goes on the other, and stays gone.
    #[test]
    fn two_devices_converge() {
        let dir = std::env::temp_dir().join(format!("clamor-sync-unit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut a = Chats::load(&dir.join("a"), "s");
        let mut b = Chats::load(&dir.join("b"), "s");
        let (mut sa, mut sb) = (DeviceState { on: true, ..Default::default() }, DeviceState { on: true, ..Default::default() });
        let mut log: Vec<(char, Vec<Event>)> = Vec::new();
        let id = a.create(crate::private::ME, 1);
        a.append(&id, msg("user", "hello from a", 10));
        log.push(('a', changes(&mut a, &mut sa)));
        // b gets it, both write.
        for (from, evs) in log.clone() {
            if from != 'b' {
                apply(&mut b, &mut sb, evs);
            }
        }
        assert_eq!(b.get(&id).unwrap().messages.len(), 1);
        assert_eq!(b.get(&id).unwrap().title, "hello from a");
        assert!(changes(&mut b, &mut sb).is_empty(), "nothing echoed back");
        a.append(&id, msg("assistant", "reply on a", 30));
        b.append(&id, msg("user", "written on b", 20));
        let other = b.create(crate::private::ME, 25);
        b.append(&other, msg("user", "b's own chat", 25));
        log.push(('a', changes(&mut a, &mut sa)));
        log.push(('b', changes(&mut b, &mut sb)));
        let sync = |c: &mut Chats, s: &mut DeviceState, me: char, log: &[(char, Vec<Event>)]| {
            for (from, evs) in log {
                if *from != me {
                    apply(c, s, evs.clone());
                }
            }
        };
        sync(&mut a, &mut sa, 'a', &log);
        sync(&mut b, &mut sb, 'b', &log);
        let texts = |c: &Chats, id: &str| c.get(id).unwrap().messages.iter().map(|m| m.content.clone()).collect::<Vec<_>>();
        assert_eq!(texts(&a, &id), ["hello from a", "written on b", "reply on a"]);
        assert_eq!(texts(&a, &id), texts(&b, &id));
        assert_eq!(texts(&a, &other), ["b's own chat"]);
        // Deleted on a: gone on b, and an old piece can't bring it back.
        a.delete(&other);
        let del = changes(&mut a, &mut sa);
        assert!(matches!(del.as_slice(), [Event::Delete { .. }]), "{del:?}");
        apply(&mut b, &mut sb, del);
        assert!(b.get(&other).is_none());
        sync(&mut b, &mut sb, 'z', &log);
        assert!(b.get(&other).is_none(), "stays deleted");
        // A compacted copy: a device that missed the deletion drops the chat too.
        let mut c = Chats::load(&dir.join("c"), "s");
        let mut sc = DeviceState { on: true, ..Default::default() };
        sync(&mut c, &mut sc, 'c', &log);
        assert!(c.get(&other).is_some());
        let copy: Vec<Event> = snapshot(&a, &sa).into_iter().flatten().collect();
        apply(&mut c, &mut sc, copy);
        assert!(c.get(&other).is_none(), "the copy says it's gone");
        assert_eq!(texts(&c, &id), texts(&a, &id));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A sync round under way doesn't undo a link (or "off") set on the screen meanwhile: it
    /// once did (the round saved its older copy).
    #[test]
    fn a_sync_round_keeps_what_the_person_set_meanwhile() {
        let dir = std::env::temp_dir().join(format!("clamor-sync-state-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut round = DeviceState::load(&dir, "s");
        assert!(round.on, "on by default");
        DeviceState::update(&dir, "s", |st| st.linked.push("b".into()));
        round.applied = 7;
        round.boxed.insert("c".into(), "k".into());
        round.save_progress(&dir, "s");
        let now = DeviceState::load(&dir, "s");
        assert_eq!((now.linked, now.applied), (vec!["b".to_string()], 7));
        assert!(now.boxed.is_empty(), "keys sent to a device not linked any more are forgotten");
        DeviceState::update(&dir, "s", |st| st.on = false);
        round.save_progress(&dir, "s");
        assert!(!DeviceState::load(&dir, "s").on);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_store_keeps_pieces_per_person_and_compacts() {
        let dir = std::env::temp_dir().join(format!("clamor-sync-store-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut approved = Vec::new();
        let names = std::collections::BTreeMap::new();
        let (a, b) = (key(1), key(2));
        for (k, n) in [(&a, "a"), (&b, "b")] {
            approved.push(crate::auth::ApprovedDevice { key: hex::encode(k.verifying_key().to_bytes()), name: n.into(), approved_unix: 0, person: "ada".into(), stay_home: false, buoy_relay: None });
        }
        let who = |k: &SigningKey| Asker { person: "ada".into(), key: hex::encode(k.verifying_key().to_bytes()) };
        let hi = |k: &SigningKey| HelloReq { x: hex::encode(x_public(k)), sig: sign_x(k, &x_public(k)), key_id: None };
        hello(&dir, "s", &approved, &names, &who(&a), hi(&a)).unwrap();
        let r = hello(&dir, "s", &approved, &names, &who(&b), hi(&b)).unwrap();
        assert_eq!(r["devices"].as_array().unwrap().len(), 2);
        // A forged sync key is refused.
        assert!(hello(&dir, "s", &approved, &names, &who(&a), hi(&b)).is_err());
        assert_eq!(push(&dir, "s", &who(&a), PushReq { blobs: vec!["1".into(), "2".into()] }).unwrap(), 2);
        assert_eq!(push(&dir, "s", &who(&b), PushReq { blobs: vec!["3".into()] }).unwrap(), 3);
        assert_eq!(log_after(&dir, "s", &who(&a), 1)["entries"].as_array().unwrap().len(), 2);
        compact(&dir, "s", &who(&a), CompactReq { upto: 2, blobs: vec!["copy".into()] }).unwrap();
        let all = log_after(&dir, "s", &who(&b), 0);
        let blobs: Vec<&str> = all["entries"].as_array().unwrap().iter().map(|e| e["blob"].as_str().unwrap()).collect();
        assert_eq!(blobs, ["copy", "3"]);
        assert_eq!(log_after(&dir, "s", &who(&b), 2)["entries"].as_array().unwrap().len(), 1, "up to date: no copy");
        assert!(compact(&dir, "s", &who(&a), CompactReq { upto: 2, blobs: vec![] }).is_err(), "already compacted");
        // A device that left the swarm drops out.
        approved.retain(|d| d.name != "b");
        assert_eq!(hello(&dir, "s", &approved, &names, &who(&a), hi(&a)).unwrap()["devices"].as_array().unwrap().len(), 1);
        forget_person(&dir, "s", "ada");
        assert_eq!(log_after(&dir, "s", &who(&a), 0)["entries"].as_array().unwrap().len(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
