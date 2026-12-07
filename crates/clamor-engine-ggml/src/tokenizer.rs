//! Byte-level BPE tokenizer (the GPT-2 family: Llama 3, Qwen2, SmolLM, StarCoder, ...), built
//! from a GGUF's `tokenizer.ggml.*` metadata.
//!
//! Pipeline: split out special tokens -> pre-tokenize with the model's regexes -> map bytes to
//! GPT-2's printable byte alphabet -> apply BPE merges by rank -> look up ids.
//!
//! Pre-tokenizer rules are per model family (`tokenizer.ggml.pre`). Only families checked
//! against Hugging Face's reference tokenizer are listed; anything else is refused, because a
//! wrong guess still "works" but silently produces different token ids.
//!
//! Control tokens (`<|im_start|>` and friends) are recognised only when the caller asks
//! (`parse_special`), which chat templates do and user text must not: otherwise a user could
//! type `<|im_end|>` and forge a turn boundary.
use crate::gguf::GgufFile;
use crate::{Error, Result};
use fancy_regex::Regex;
use std::collections::HashMap;
use std::sync::Mutex;

/// `tokenizer.ggml.token_type` values (llama.cpp's convention).
pub mod token_type {
    pub const NORMAL: i32 = 1;
    pub const UNKNOWN: i32 = 2;
    pub const CONTROL: i32 = 3;
    pub const USER_DEFINED: i32 = 4;
    pub const UNUSED: i32 = 5;
    pub const BYTE: i32 = 6;
}

const GPT2: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
const LLAMA3: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN2: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// Mistral's tekken (Mistral Small 3.x, Devstral): tokenizer.json's own pattern.
const TEKKEN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// OpenAI's o200k (gpt-oss, Phi-4-mini): tokenizer.json's own pattern.
const GPT4O: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// DeepSeek-V3's (llama.cpp's "hunyuan-dense" for Hunyuan 0.5B-7B): digits in threes, runs of
/// CJK, then words and punctuation.
const DEEPSEEK3: [&str; 3] = [r"\p{N}{1,3}", r"[一-龥぀-ゟ゠-ヿ]+", r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"##];
/// Qwen3.5: Qwen2's, with combining marks (\p{M}) counted as part of words.
const QWEN35: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Whether this tokenizer handles a model's `tokenizer.ggml.pre` (its pre-tokenizer).
pub fn supports_pre(pre: &str) -> bool {
    pre_rules(pre).is_some()
}

/// Whether the family's tokenizer composes text to NFC first (Hugging Face's tokenizer.json has an
/// NFC normalizer for every Qwen family; GGUF does not record it).
fn normalizes_nfc(pre: &str) -> bool {
    matches!(pre, "qwen2" | "deepseek-r1-qwen" | "qwen35")
}

/// (regexes applied in sequence, ignore_merges) for a `tokenizer.ggml.pre` value.
fn pre_rules(pre: &str) -> Option<(&'static [&'static str], bool)> {
    Some(match pre {
        // Granite 4.x: Hugging Face's ByteLevel splitting, which is GPT-2's.
        "gpt2" | "granite-docling" => (&[GPT2], false),
        // SentencePiece-style vocabularies (Gemma 3 "default", Gemma 4 "gemma4") do not split
        // by these rules (see `Spm`); named so their models count as supported.
        "default" | "gemma4" => (&[GPT2], false),
        // Digits split one by one, then GPT-2's rules.
        "smollm" | "starcoder" => (&[r"\p{N}", GPT2], false),
        // Llama 3 also takes a whole word straight from the vocabulary when it is there.
        // LFM2: Llama 3's rules (llama.cpp's "lfm2").
        "llama-bpe" | "llama3" | "lfm2" => (&[LLAMA3], true),
        // DeepSeek's R1 distills of Qwen2.5 name their own, but use exactly Qwen2's rules
        // (checked against their tokenizer.json; tests/tokenizer_ref.rs).
        // Tencent's Hunyuan (Hy-MT2): Qwen2's rules too (llama.cpp's "hunyuan").
        "qwen2" | "deepseek-r1-qwen" | "hunyuan" => (&[QWEN2], false),
        "qwen35" => (&[QWEN35], false),
        // Qwen4: Qwen3.5's rules, whole words looked up before merging (llama.cpp's ignore_merges), and
        // no NFC composition first (unlike Qwen3.5: checked against its tokenizer-compat/).
        "qwen4" => (&[QWEN35], true),
        "hunyuan-dense" => (&DEEPSEEK3, false),
        // tiktoken style: a piece that is a whole token is used as it is.
        "tekken" => (&[TEKKEN], true),
        "gpt-4o" => (&[GPT4O], false),
        // Phi-4 (dbrx) and SmolLM3 (smaug-bpe): Llama 3's pattern, merges applied as usual.
        "dbrx" | "smaug-bpe" => (&[LLAMA3], false),
        _ => return None,
    })
}

/// GPT-2's reversible map from bytes to printable characters, so every byte sequence has a
/// text form that BPE can work on.
fn byte_alphabet() -> ([char; 256], HashMap<char, u8>) {
    let mut enc = ['\0'; 256];
    let mut n = 0u32;
    for b in 0..=255u8 {
        let printable = (b'!'..=b'~').contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b);
        enc[b as usize] = if printable {
            b as char
        } else {
            n += 1;
            char::from_u32(255 + n).unwrap()
        };
    }
    let dec = enc.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
    (enc, dec)
}

pub struct Tokenizer {
    /// Token text in the byte alphabet, by id.
    tokens: Vec<String>,
    types: Vec<i32>,
    ids: HashMap<String, u32>,
    ranks: HashMap<(String, String), u32>,
    /// Literal-matched tokens, longest first: (text, id, is_control).
    specials: Vec<(String, u32, bool)>,
    pre: Vec<Regex>,
    ignore_merges: bool,
    /// Compose text to Unicode NFC before splitting it (Qwen's tokenizers do: "e" + a combining
    /// accent becomes "é", so decomposed text gives the same tokens as composed text).
    nfc: bool,
    enc: [char; 256],
    dec: HashMap<char, u8>,
    cache: Mutex<HashMap<String, Vec<u32>>>,
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    /// End-of-turn token for chat (falls back to eos).
    pub eot: Option<u32>,
    pub add_bos: bool,
    /// The file asks for an end token after a text (embedding models: Qwen3-Embedding pools
    /// the last token, which must be that end token).
    pub add_eos: bool,
    /// The model's chat template (Jinja), if the GGUF has one.
    pub chat_template: Option<String>,
    /// SentencePiece-style vocabularies (Gemma): tokens are plain text with spaces as "▁" and
    /// `<0xNN>` byte tokens for anything else; None for byte-level BPE.
    spm: Option<Spm>,
}

/// How a SentencePiece-style vocabulary merges: by score (SentencePiece's own BPE: Gemma 3,
/// Llama 2) or by merge rank on newline-separated pieces (Gemma 4).
enum Spm {
    Scores { scores: Vec<f32>, add_space_prefix: bool },
    Ranks,
}

impl Tokenizer {
    /// The same words with the same ids (a draft model for speculative decoding must match the
    /// big one exactly: its guesses are token ids).
    pub fn same_words(&self, other: &Tokenizer) -> bool {
        self.tokens == other.tokens
    }

    pub fn from_gguf(g: &GgufFile) -> Result<Self> {
        let model = g.get_str("tokenizer.ggml.model").unwrap_or_default();
        let tokens = g.get_arr_str("tokenizer.ggml.tokens").ok_or_else(|| Error::Gguf("no tokenizer.ggml.tokens".into()))?;
        // No merges is a valid (if inefficient) vocabulary: every byte is its own token.
        let merges = g.get_arr_str("tokenizer.ggml.merges").unwrap_or_default();
        let types = g.get_arr_i32("tokenizer.ggml.token_type").unwrap_or_else(|| vec![token_type::NORMAL; tokens.len()]);
        let pre = g.get_str("tokenizer.ggml.pre").unwrap_or_else(|| "gpt2".into());
        let mut t = match model.as_str() {
            "gpt2" => Self::from_parts(tokens, &merges, types, &pre)?,
            // SentencePiece (Gemma 3, Llama 2): merges by score.
            "llama" => {
                let scores = g.get_arr_f32("tokenizer.ggml.scores").ok_or_else(|| Error::Gguf("no tokenizer.ggml.scores".into()))?;
                let add_space_prefix = g.get_bool("tokenizer.ggml.add_space_prefix").unwrap_or(true);
                Self::from_spm(tokens, types, Spm::Scores { scores, add_space_prefix }, &[])?
            }
            // Gemma 4: SentencePiece-style text, merged by rank.
            "gemma4" => Self::from_spm(tokens, types, Spm::Ranks, &merges)?,
            other => return Err(Error::Gguf(format!("tokenizer model {other:?} is not supported yet"))),
        };
        t.bos = g.get_u32("tokenizer.ggml.bos_token_id");
        t.eos = g.get_u32("tokenizer.ggml.eos_token_id");
        t.eot = g.get_u32("tokenizer.ggml.eot_token_id").or(t.eos);
        t.add_bos = g.get_bool("tokenizer.ggml.add_bos_token").unwrap_or(false);
        t.add_eos = g.get_bool("tokenizer.ggml.add_eos_token").unwrap_or(false);
        t.chat_template = g.get_str("tokenizer.chat_template");
        Ok(t)
    }

    /// Build from raw parts: token texts (byte alphabet) by id, merges as `"left right"`
    /// strings in rank order, token types, and the pre-tokenizer name.
    pub fn from_parts(tokens: Vec<String>, merges: &[String], types: Vec<i32>, pre: &str) -> Result<Self> {
        let (rules, ignore_merges) = pre_rules(pre).ok_or_else(|| Error::Gguf(format!("pre-tokenizer {pre:?} is not supported yet")))?;
        if types.len() != tokens.len() {
            return Err(Error::Gguf(format!("{} token types for {} tokens", types.len(), tokens.len())));
        }
        let pre_rx = rules.iter().map(|r| Regex::new(r).expect("built-in pre-tokenizer regex")).collect();
        let ids = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        let mut ranks = HashMap::with_capacity(merges.len());
        for (r, m) in merges.iter().enumerate() {
            let (a, b) = m.split_once(' ').ok_or_else(|| Error::Gguf(format!("bad merge {m:?}")))?;
            ranks.entry((a.to_string(), b.to_string())).or_insert(r as u32);
        }
        let mut specials: Vec<(String, u32, bool)> = types
            .iter()
            .enumerate()
            .filter(|(_, &ty)| ty == token_type::CONTROL || ty == token_type::USER_DEFINED)
            .filter(|(i, _)| !tokens[*i].is_empty())
            .map(|(i, &ty)| (tokens[i].clone(), i as u32, ty == token_type::CONTROL))
            .collect();
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));
        let (enc, dec) = byte_alphabet();
        Ok(Self { tokens, types, ids, ranks, specials, pre: pre_rx, ignore_merges, nfc: normalizes_nfc(pre), enc, dec, cache: Mutex::new(HashMap::new()), bos: None, eos: None, eot: None, add_bos: false, add_eos: false, chat_template: None, spm: None })
    }

    /// A SentencePiece-style vocabulary (see `Spm`). `merges`: Gemma 4's, in rank order.
    fn from_spm(tokens: Vec<String>, types: Vec<i32>, spm: Spm, merges: &[String]) -> Result<Self> {
        let mut t = Self::from_parts(tokens, merges, types, "gpt2")?;
        if let Spm::Scores { scores, .. } = &spm {
            if scores.len() != t.tokens.len() {
                return Err(Error::Gguf(format!("{} scores for {} tokens", scores.len(), t.tokens.len())));
            }
        }
        // Gemma 4 splits only at newlines (BPE lookups assume no newline inside a piece).
        t.pre = if matches!(spm, Spm::Ranks) { vec![Regex::new(r"[^\n]+|[\n]+").expect("regex")] } else { Vec::new() };
        t.spm = Some(spm);
        Ok(t)
    }

    /// SentencePiece-style encoding of plain text (no special tokens in it).
    fn encode_spm(&self, text: &str, first: bool, out: &mut Vec<u32>) {
        let Some(spm) = &self.spm else { return };
        let mut text = text.replace(' ', "\u{2581}");
        if first && matches!(spm, Spm::Scores { add_space_prefix: true, .. }) {
            text.insert(0, '\u{2581}');
        }
        let pieces: Vec<String> = match spm {
            Spm::Scores { scores, .. } => self.spm_merge(&text, scores),
            Spm::Ranks => {
                let mut v = Vec::new();
                for p in self.pre_tokenize(&text) {
                    let syms: Vec<String> = p.chars().map(String::from).collect();
                    v.extend(self.merge_strings(syms));
                }
                v
            }
        };
        for p in pieces {
            match self.ids.get(&p) {
                Some(&id) => out.push(id),
                // Byte fallback: each UTF-8 byte as its <0xNN> token.
                None => out.extend(p.bytes().filter_map(|b| self.ids.get(&format!("<0x{b:02X}>")).copied())),
            }
        }
    }

    /// SentencePiece's BPE: start from single characters, and repeatedly merge the adjacent pair
    /// whose joined text is a token with the highest score (the leftmost on a tie). A heap with
    /// lazily skipped stale entries keeps long texts fast.
    fn spm_merge(&self, text: &str, scores: &[f32]) -> Vec<String> {
        use std::cmp::Ordering;
        use std::collections::BinaryHeap;
        #[derive(PartialEq)]
        struct Cand {
            score: f32,
            left: usize,
            len: usize,
        }
        impl Eq for Cand {}
        impl PartialOrd for Cand {
            fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
                Some(self.cmp(o))
            }
        }
        impl Ord for Cand {
            fn cmp(&self, o: &Self) -> Ordering {
                self.score.total_cmp(&o.score).then(o.left.cmp(&self.left))
            }
        }
        let mut syms: Vec<String> = text.chars().map(String::from).collect();
        let n = syms.len();
        let mut next: Vec<Option<usize>> = (0..n).map(|i| (i + 1 < n).then_some(i + 1)).collect();
        let mut prev: Vec<Option<usize>> = (0..n).map(|i| i.checked_sub(1)).collect();
        let mut alive = vec![true; n];
        let mut heap = BinaryHeap::new();
        let push = |heap: &mut BinaryHeap<Cand>, syms: &[String], l: usize, r: usize| {
            let joined = format!("{}{}", syms[l], syms[r]);
            if let Some(&id) = self.ids.get(&joined) {
                heap.push(Cand { score: scores[id as usize], left: l, len: joined.len() });
            }
        };
        for i in 0..n.saturating_sub(1) {
            push(&mut heap, &syms, i, i + 1);
        }
        while let Some(c) = heap.pop() {
            let l = c.left;
            let Some(r) = next[l] else { continue };
            // Stale: one side has changed since this pair was scored.
            if !alive[l] || !alive[r] || syms[l].len() + syms[r].len() != c.len {
                continue;
            }
            let right = std::mem::take(&mut syms[r]);
            syms[l].push_str(&right);
            alive[r] = false;
            next[l] = next[r];
            if let Some(nr) = next[r] {
                prev[nr] = Some(l);
            }
            if let Some(p) = prev[l] {
                push(&mut heap, &syms, p, l);
            }
            if let Some(nr) = next[l] {
                push(&mut heap, &syms, l, nr);
            }
        }
        let mut out = Vec::new();
        let mut i = (n > 0).then_some(0);
        while let Some(k) = i {
            out.push(std::mem::take(&mut syms[k]));
            i = next[k];
        }
        out
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn token_id(&self, text: &str) -> Option<u32> {
        self.ids.get(text).copied()
    }

    pub fn is_control(&self, id: u32) -> bool {
        self.types.get(id as usize).is_some_and(|&t| t == token_type::CONTROL)
    }

    /// Text to token ids. `parse_special`: recognise control tokens written as text (for chat
    /// templates, never for user input). User-defined added tokens are always recognised, as
    /// in llama.cpp and Hugging Face. BOS is not added; chat templates include it themselves.
    /// A text for an embedding model, as the file asks: start and end tokens around it, and
    /// any control tokens in the text taken as plain text.
    pub fn encode_text(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        if let (true, Some(b)) = (self.add_bos, self.bos) {
            ids.push(b);
        }
        ids.extend(self.encode(text, false));
        if let (true, Some(e)) = (self.add_eos, self.eos) {
            ids.push(e);
        }
        ids
    }

    pub fn encode(&self, text: &str, parse_special: bool) -> Vec<u32> {
        // Fragments: Ok(text to tokenize) or Err(special token id).
        let mut frags: Vec<std::result::Result<&str, u32>> = vec![Ok(text)];
        for (s, id, control) in &self.specials {
            if *control && !parse_special {
                continue;
            }
            let mut next = Vec::with_capacity(frags.len());
            for f in frags {
                match f {
                    Ok(t) if t.contains(s.as_str()) => {
                        let mut rest = t;
                        while let Some(i) = rest.find(s.as_str()) {
                            if i > 0 {
                                next.push(Ok(&rest[..i]));
                            }
                            next.push(Err(*id));
                            rest = &rest[i + s.len()..];
                        }
                        if !rest.is_empty() {
                            next.push(Ok(rest));
                        }
                    }
                    other => next.push(other),
                }
            }
            frags = next;
        }
        let mut out = Vec::new();
        // SentencePiece adds its space prefix only before the very start of the text.
        let mut first_plain = true;
        for f in frags {
            let at_start = std::mem::replace(&mut first_plain, false) && matches!(f, Ok(_));
            let first_plain = at_start;
            match f {
                Err(id) => out.push(id),
                Ok(t) if self.spm.is_some() => self.encode_spm(t, first_plain, &mut out),
                Ok(t) => {
                    let composed: String;
                    let t = if self.nfc && !unicode_normalization::is_nfc(t) {
                        use unicode_normalization::UnicodeNormalization;
                        composed = t.nfc().collect();
                        composed.as_str()
                    } else {
                        t
                    };
                    for piece in self.pre_tokenize(t) {
                        self.bpe(piece, &mut out);
                    }
                }
            }
        }
        out
    }

    /// Split by each pre-tokenizer regex in turn; text between matches stays as its own piece.
    fn pre_tokenize<'a>(&self, text: &'a str) -> Vec<&'a str> {
        let mut pieces = vec![text];
        for re in &self.pre {
            let mut next = Vec::with_capacity(pieces.len() * 2);
            for p in pieces {
                let mut last = 0;
                for m in re.find_iter(p).flatten() {
                    if m.start() > last {
                        next.push(&p[last..m.start()]);
                    }
                    if m.end() > m.start() {
                        next.push(m.as_str());
                    }
                    last = m.end();
                }
                if last < p.len() {
                    next.push(&p[last..]);
                }
            }
            pieces = next;
        }
        pieces
    }

    fn bpe(&self, piece: &str, out: &mut Vec<u32>) {
        let word: String = piece.bytes().map(|b| self.enc[b as usize]).collect();
        if let Some(ids) = self.cache.lock().unwrap().get(&word) {
            out.extend_from_slice(ids);
            return;
        }
        let ids = match self.ids.get(&word) {
            Some(&id) if self.ignore_merges => vec![id],
            _ => self.merge(&word),
        };
        out.extend_from_slice(&ids);
        let mut cache = self.cache.lock().unwrap();
        if cache.len() > 50_000 {
            cache.clear();
        }
        cache.insert(word, ids);
    }

    fn merge(&self, word: &str) -> Vec<u32> {
        self.merge_strings(word.chars().map(String::from).collect())
            .iter()
            .flat_map(|s| match self.ids.get(s) {
                Some(&id) => vec![id],
                // Every single byte character is a token in byte-level vocabularies; this only
                // guards against a broken vocabulary.
                None => s.chars().filter_map(|c| self.ids.get(&c.to_string()).copied()).collect(),
            })
            .collect()
    }

    /// BPE by merge rank over `syms`: the merged pieces (as text).
    fn merge_strings(&self, mut syms: Vec<String>) -> Vec<String> {
        while syms.len() > 1 {
            // Lowest-ranked adjacent pair.
            let best = (0..syms.len() - 1).filter_map(|i| self.ranks.get(&(syms[i].clone(), syms[i + 1].clone())).map(|&r| (r, i))).min();
            let Some((_, i)) = best else { break };
            let (a, b) = (syms[i].clone(), syms[i + 1].clone());
            // Merge every occurrence of this pair, left to right.
            let mut merged = Vec::with_capacity(syms.len());
            let mut k = 0;
            while k < syms.len() {
                if k + 1 < syms.len() && syms[k] == a && syms[k + 1] == b {
                    merged.push(format!("{a}{b}"));
                    k += 2;
                } else {
                    merged.push(std::mem::take(&mut syms[k]));
                    k += 1;
                }
            }
            syms = merged;
        }
        syms
    }

    /// The raw bytes a token stands for (control tokens: their text).
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        let Some(t) = self.tokens.get(id as usize) else { return Vec::new() };
        if self.types[id as usize] == token_type::CONTROL || self.types[id as usize] == token_type::USER_DEFINED {
            return t.as_bytes().to_vec();
        }
        if self.spm.is_some() {
            // SentencePiece: "▁" is a space; <0xNN> is that byte.
            if self.types[id as usize] == token_type::BYTE || (t.len() == 6 && t.starts_with("<0x") && t.ends_with('>')) {
                if let Ok(b) = u8::from_str_radix(&t[3..5], 16) {
                    return vec![b];
                }
            }
            return t.replace('\u{2581}', " ").into_bytes();
        }
        let mut out = Vec::with_capacity(t.len());
        for c in t.chars() {
            match self.dec.get(&c) {
                Some(&b) => out.push(b),
                None => out.extend_from_slice(c.to_string().as_bytes()),
            }
        }
        out
    }

    /// Token ids to text. `skip_control`: leave out control tokens such as `<|im_end|>`.
    /// A model's reply as text for people: control tokens left out, except gpt-oss's channel
    /// markers, which become thinking and answer (`chat::harmony_to_think`).
    pub fn decode_reply(&self, ids: &[u32]) -> String {
        if self.ids.contains_key("<|channel|>") {
            crate::chat::harmony_to_think(&self.decode(ids, false))
        } else if self.ids.contains_key("<|channel>") {
            // Gemma 4 (its channel and tool-call markers are not control tokens, so they survive
            // decoding); its calls become canonical `<tool_call>` blocks.
            crate::chat::gemma4_reply(&self.decode(ids, true))
        } else if CALL_MARKERS.iter().any(|m| self.ids.contains_key(*m)) {
            // LFM2, Mistral, Phi-4-mini: their call markers are control tokens; keep them to find
            // the calls, which become canonical `<tool_call>` blocks.
            let keep: Vec<u32> = CALL_MARKERS.iter().filter_map(|m| self.ids.get(*m).copied()).collect();
            let bytes: Vec<u8> = ids.iter().filter(|&&id| keep.contains(&id) || !self.is_control(id)).flat_map(|&id| self.token_bytes(id)).collect();
            let text = String::from_utf8_lossy(&bytes);
            crate::tools::phi_calls(&crate::tools::mistral_calls(&crate::tools::lfm2_calls(&text)))
        } else if self.ids.contains_key("<answer>") {
            // Hunyuan wraps its answer in <answer> tags: show just the answer.
            crate::chat::strip_answer_tags(&self.decode(ids, true))
        } else {
            self.decode(ids, true)
        }
    }

    pub fn decode(&self, ids: &[u32], skip_control: bool) -> String {
        let bytes: Vec<u8> = ids.iter().filter(|&&id| !(skip_control && self.is_control(id))).flat_map(|&id| self.token_bytes(id)).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// Control tokens that mark tool calls in replies (LFM2, Mistral, Phi-4-mini): kept when decoding.
const CALL_MARKERS: [&str; 7] = ["<|tool_call_start|>", "<|tool_call_end|>", "[TOOL_CALLS]", "[ARGS]", "[CALL_ID]", "<|tool_call|>", "<|/tool_call|>"];

/// Turns a stream of token ids into text, holding back bytes until they form whole UTF-8
/// characters (one emoji is often several tokens).
#[derive(Default)]
pub struct StreamDecoder {
    pending: Vec<u8>,
}

impl StreamDecoder {
    pub fn push(&mut self, tok: &Tokenizer, id: u32, skip_control: bool) -> String {
        if skip_control && tok.is_control(id) {
            return String::new();
        }
        self.pending.extend(tok.token_bytes(id));
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let s = s.to_string();
                self.pending.clear();
                s
            }
            Err(e) if e.error_len().is_none() => {
                // Incomplete character at the end: emit the valid prefix, keep the rest.
                let n = e.valid_up_to();
                let s = String::from_utf8_lossy(&self.pending[..n]).into_owned();
                self.pending.drain(..n);
                s
            }
            Err(_) => {
                let s = String::from_utf8_lossy(&self.pending).into_owned();
                self.pending.clear();
                s
            }
        }
    }

    /// Whatever is left at the end of a stream.
    pub fn finish(&mut self) -> String {
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_alphabet_is_a_bijection() {
        let (enc, dec) = byte_alphabet();
        assert_eq!(dec.len(), 256);
        for b in 0..=255u8 {
            assert_eq!(dec[&enc[b as usize]], b);
        }
        assert_eq!(enc[b' ' as usize], 'Ġ');
        assert_eq!(enc[b'\n' as usize], 'Ċ');
    }

    #[test]
    fn unknown_pre_tokenizers_are_refused() {
        assert!(Tokenizer::from_parts(vec!["a".into()], &[], vec![1], "mystery").is_err());
    }
}
