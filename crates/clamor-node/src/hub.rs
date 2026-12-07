//! Browsing Hugging Face for models, so the model picker stays current without a new Clamor.
//!
//! The listing comes from Hugging Face's public API (trending GGUF repositories, or a search),
//! which already says each repository's architecture, size and chat template: models whose
//! architecture Clamor cannot run yet are shown as such without downloading anything. For the
//! others, the coordinator reads the start of one file (its GGUF header: a few megabytes) for what
//! the planner needs (layers, widths, tokenizer). Results are kept in memory for a while.
//!
//! Downloads are checked against the size and SHA-256 Hugging Face lists for the file. Only the
//! coordinator talks to Hugging Face, and only when an admin browses (searches leave the house).
use crate::models::{CatalogFile, CatalogModel};
use anyhow::{anyhow, bail, Context, Result};
use serde::Serialize;
use serde_json::Value;
use std::collections::HashMap;
use std::io::Read;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

const HF: &str = "https://huggingface.co";

/// Uploaders whose GGUF files are known to be faithful conversions (the model makers themselves
/// and the well-known quantizers). Browsing shows only these unless asked for everything.
pub const WELL_KNOWN: &[&str] = &[
    "ggml-org", "unsloth", "bartowski", "lmstudio-community", "mradermacher", "Qwen", "google", "meta-llama", "mistralai", "microsoft",
    "HuggingFaceTB", "openai", "nvidia", "ibm-granite", "deepseek-ai", "allenai", "LiquidAI", "tiiuae", "NousResearch", "nomic-ai",
];

/// Tasks that are not chat models (pictures, speech, video): hidden unless asked for everything.
const NOT_CHAT: &[&str] = &[
    "text-to-speech", "text-to-audio", "automatic-speech-recognition", "audio-to-audio", "text-to-image", "image-to-image",
    "text-to-video", "image-to-video", "image-text-to-video", "unconditional-image-generation",
];

/// The quantizations offered: small (Q4_K_M) and near-exact (Q8_0).
const QUANTS: &[&str] = &["Q8_0", "Q4_K_M"];

/// One repository in a listing.
#[derive(Clone, Debug, Serialize)]
pub struct Listing {
    pub repo: String,
    pub author: String,
    pub downloads: u64,
    pub likes: u64,
    pub updated: String,
    pub task: Option<String>,
    pub arch: String,
    pub params_b: f64,
    pub context: u64,
    pub well_known: bool,
    /// The architecture is one Clamor runs (the tokenizer is checked with the details).
    pub runs: bool,
    pub why: Option<String>,
}

fn agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(15)))
        .timeout_recv_response(Some(Duration::from_secs(30)))
        .user_agent(concat!("clamor-node/", env!("CARGO_PKG_VERSION")))
        .build()
        .into()
}

fn get_json(url: &str) -> Result<Value> {
    let mut r = agent().get(url).call().with_context(|| format!("asking Hugging Face ({url})"))?;
    Ok(serde_json::from_reader(r.body_mut().with_config().limit(32 << 20).reader())?)
}

fn encode(q: &str) -> String {
    q.bytes().map(|b| if b.is_ascii_alphanumeric() || b"-_.".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect()
}

/// "owner/name" when `q` names one repository (or is a link to one), else None.
pub fn repo_of(q: &str) -> Option<String> {
    let q = q.trim();
    let path = q.strip_prefix("https://huggingface.co/").or_else(|| q.strip_prefix("huggingface.co/")).unwrap_or(q);
    let mut parts = path.split('/').filter(|p| !p.is_empty());
    let (owner, name) = (parts.next()?, parts.next()?);
    let ok = |s: &str| !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c));
    // A bare "a/b" only when it has no spaces; a link may go on (/tree/main, ...).
    (ok(owner) && ok(name) && (path != q || parts.next().is_none())).then(|| format!("{owner}/{name}"))
}

fn listing(v: &Value) -> Option<Listing> {
    let repo = v["id"].as_str()?.to_string();
    let author = repo.split('/').next().unwrap_or_default().to_string();
    let g = &v["gguf"];
    let arch = g["architecture"].as_str().unwrap_or_default().to_string();
    let why = if arch.is_empty() {
        Some("Hugging Face does not say what kind of model it is".to_string())
    } else if !clamor_engine_ggml::ARCHITECTURES.contains(&arch.as_str()) {
        Some(format!("the {arch} architecture is not supported yet"))
    } else {
        None
    };
    Some(Listing {
        well_known: WELL_KNOWN.iter().any(|w| w.eq_ignore_ascii_case(&author)),
        author,
        repo,
        downloads: v["downloads"].as_u64().unwrap_or(0),
        likes: v["likes"].as_u64().unwrap_or(0),
        updated: v["lastModified"].as_str().unwrap_or_default().to_string(),
        task: v["pipeline_tag"].as_str().map(String::from),
        params_b: (g["total"].as_f64().unwrap_or(0.0) / 1e7).round() / 100.0,
        context: g["context_length"].as_u64().unwrap_or(0),
        runs: why.is_none(),
        why,
        arch,
    })
}

const EXPAND: &str = "expand[]=gguf&expand[]=downloads&expand[]=likes&expand[]=pipeline_tag&expand[]=lastModified";

static LISTINGS: LazyLock<Mutex<HashMap<String, (Instant, Vec<Listing>)>>> = LazyLock::new(Default::default);

/// Trending GGUF repositories (or those matching `q`, or the one repository `q` names). With
/// `everything` false: only well-known uploaders and chat models. Kept for 15 minutes.
pub fn browse(q: &str, everything: bool) -> Result<Vec<Listing>> {
    let key = format!("{everything}|{}", q.trim().to_lowercase());
    if let Some((at, l)) = LISTINGS.lock().unwrap().get(&key) {
        if at.elapsed() < Duration::from_secs(15 * 60) {
            return Ok(l.clone());
        }
    }
    let found = if let Some(repo) = repo_of(q) {
        // One repository, named or linked: shown whoever uploaded it.
        vec![listing(&get_json(&format!("{HF}/api/models/{repo}?{EXPAND}"))?).ok_or_else(|| anyhow!("{repo} is not a model"))?]
    } else {
        let search = if q.trim().is_empty() { String::new() } else { format!("&search={}", encode(q.trim())) };
        let v = get_json(&format!("{HF}/api/models?filter=gguf&sort=trendingScore&direction=-1&limit=100{search}&{EXPAND}"))?;
        v.as_array()
            .map(|a| a.iter().filter_map(listing).collect::<Vec<_>>())
            .unwrap_or_default()
            .into_iter()
            .filter(|l| everything || (l.well_known && !l.task.as_deref().is_some_and(|t| NOT_CHAT.contains(&t))))
            .take(40)
            .collect()
    };
    LISTINGS.lock().unwrap().insert(key, (Instant::now(), found.clone()));
    Ok(found)
}

// ---------------------------------------------------------------- details

#[derive(Clone, Debug)]
pub enum Detail {
    Checking,
    Ready(Box<CatalogModel>),
    Failed(String),
}

static DETAILS: LazyLock<Mutex<HashMap<String, (Instant, Detail)>>> = LazyLock::new(Default::default);
static CHECKING: AtomicUsize = AtomicUsize::new(0);

/// What the planner needs about `repo`: known, being read now (started if not yet: a few at a
/// time), or why it failed. Kept for 6 hours (a failure for 10 minutes).
pub fn details(repo: &str) -> Detail {
    {
        let d = DETAILS.lock().unwrap();
        if let Some((at, det)) = d.get(repo) {
            let keep = match det {
                Detail::Checking => Duration::MAX,
                Detail::Ready(_) => Duration::from_secs(6 * 3600),
                Detail::Failed(_) => Duration::from_secs(600),
            };
            if at.elapsed() < keep {
                return det.clone();
            }
        }
    }
    if CHECKING.fetch_add(1, Ordering::SeqCst) >= 4 {
        CHECKING.fetch_sub(1, Ordering::SeqCst);
        return Detail::Checking;
    }
    DETAILS.lock().unwrap().insert(repo.to_string(), (Instant::now(), Detail::Checking));
    let r = repo.to_string();
    let spawned = std::thread::Builder::new().name("clamor-hub".into()).spawn(move || {
        let det = match inspect(&r) {
            Ok(m) => Detail::Ready(Box::new(m)),
            Err(e) => Detail::Failed(format!("{e:#}")),
        };
        DETAILS.lock().unwrap().insert(r, (Instant::now(), det));
        CHECKING.fetch_sub(1, Ordering::SeqCst);
    });
    if spawned.is_err() {
        CHECKING.fetch_sub(1, Ordering::SeqCst);
        DETAILS.lock().unwrap().remove(repo);
    }
    Detail::Checking
}

/// A model from Hugging Face by its catalog id ("hf:owner/name"), when its details are known.
pub fn model(id: &str) -> Option<CatalogModel> {
    let repo = id.strip_prefix("hf:")?;
    match details(repo) {
        Detail::Ready(m) => Some(*m),
        _ => None,
    }
}

/// Files in a repository that are not the model itself: the vision part, built-in draft heads,
/// importance matrices.
fn helper_file(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    ["mmproj", "mtp-", "dflash", "dspark", "imatrix", "draft"].iter().any(|h| n.contains(h))
}

/// The single-file model files for each quantization in a repository listing.
pub fn pick_files(tree: &Value) -> Vec<CatalogFile> {
    let files: Vec<(&str, u64, &str)> = tree
        .as_array()
        .map(|a| {
            a.iter()
                .filter(|f| f["type"] == "file")
                .filter_map(|f| Some((f["path"].as_str()?, f["lfs"]["size"].as_u64()?, f["lfs"]["oid"].as_str()?)))
                .filter(|(p, _, _)| p.to_ascii_lowercase().ends_with(".gguf") && !p.contains('/') && !p.contains("-of-") && !helper_file(p))
                .collect()
        })
        .unwrap_or_default();
    QUANTS
        .iter()
        .filter_map(|q| {
            let ql = q.to_ascii_lowercase();
            files
                .iter()
                .filter(|(p, _, _)| p.to_ascii_lowercase().trim_end_matches(".gguf").ends_with(&ql))
                .min_by_key(|(p, _, _)| p.len())
                .map(|(p, size, sha)| CatalogFile { quant: q.to_string(), file: p.to_string(), size: *size, sha256: sha.to_string() })
        })
        .collect()
}

/// A repository's image encoder ("mmproj" file, single file): f16 if there is one (the kind
/// Clamor is checked with), else bf16 (also checked), else the shortest name.
pub fn pick_encoder(tree: &Value) -> Option<CatalogFile> {
    let mm: Vec<(&str, u64, &str)> = tree
        .as_array()?
        .iter()
        .filter(|f| f["type"] == "file")
        .filter_map(|f| Some((f["path"].as_str()?, f["lfs"]["size"].as_u64()?, f["lfs"]["oid"].as_str()?)))
        .filter(|(p, _, _)| !p.contains('/') && p.to_ascii_lowercase().starts_with("mmproj") && p.to_ascii_lowercase().ends_with(".gguf"))
        .collect();
    let low = |p: &str| p.to_ascii_lowercase();
    let f16: Vec<_> = mm.iter().filter(|(p, _, _)| low(p).contains("f16") && !low(p).contains("bf16")).collect();
    let bf16: Vec<_> = mm.iter().filter(|(p, _, _)| low(p).contains("bf16")).collect();
    let pick = if !f16.is_empty() { f16 } else if !bf16.is_empty() { bf16 } else { mm.iter().collect() };
    pick.into_iter().min_by_key(|(p, _, _)| p.len()).map(|(p, size, sha)| {
        let quant = ["bf16", "f16", "f32", "q8_0"].into_iter().find(|q| low(p).contains(q)).unwrap_or("f16");
        CatalogFile { quant: quant.into(), file: p.to_string(), size: *size, sha256: sha.to_string() }
    })
}

/// Why a repository offers no file Clamor can take, in plain words.
fn no_files_reason(tree: &Value) -> String {
    let models: Vec<&str> = tree.as_array().map(|a| a.iter().filter_map(|f| f["path"].as_str()).filter(|p| p.to_ascii_lowercase().ends_with(".gguf") && !helper_file(p)).collect()).unwrap_or_default();
    if models.iter().any(|p| p.contains("-of-")) || (!models.is_empty() && models.iter().all(|p| p.contains('/'))) {
        // unsloth and others keep big files in folders, cut into parts.
        format!("its {} files come in parts, which Clamor can't load yet", QUANTS.join(" and "))
    } else if !models.is_empty() {
        format!("it has no {} file (only other quantizations)", QUANTS.join(" or "))
    } else {
        "it has no model file".to_string()
    }
}

fn inspect(repo: &str) -> Result<CatalogModel> {
    let tree = get_json(&format!("{HF}/api/models/{repo}/tree/main"))?;
    let files = pick_files(&tree);
    if files.is_empty() {
        bail!("{}", no_files_reason(&tree));
    }
    let encoder = pick_encoder(&tree);
    let smallest = files.iter().min_by_key(|f| f.size).unwrap();
    let url = format!("{HF}/{repo}/resolve/main/{}", smallest.file);
    let mut resp = agent().get(&url).call().with_context(|| format!("reading {url}"))?;
    let h = read_header(resp.body_mut().with_config().limit(256 << 20).reader()).with_context(|| format!("reading the header of {}", smallest.file))?;
    // Only an encoder Clamor can run for this family (Gemma 4 12B's is of another kind).
    let arch = h.str("general.architecture").unwrap_or_default();
    let encoder = encoder.filter(|e| {
        let url = format!("{HF}/{repo}/resolve/main/{}", e.file);
        let Ok(mut resp) = agent().get(&url).call() else { return false };
        let Ok(eh) = read_header(resp.body_mut().with_config().limit(64 << 20).reader()) else { return false };
        let kind = eh.str("clip.vision.projector_type").or_else(|| eh.str("clip.projector_type")).unwrap_or_default();
        crate::pictures::encoder_serves(&kind, &arch)
    });
    Ok(model_from(repo, &h, files, encoder))
}

pub fn model_from(repo: &str, h: &Header, files: Vec<CatalogFile>, encoder: Option<CatalogFile>) -> CatalogModel {
    let vision = encoder.is_some();
    let arch = h.str("general.architecture").unwrap_or_default();
    let a = |k: &str| h.num(&format!("{arch}.{k}"));
    let tmpl = h.str("tokenizer.chat_template").unwrap_or_default();
    let mut caps = Vec::new();
    if tmpl.contains("tools") {
        caps.push("tools".to_string());
    }
    // As tools/build-catalog.py: gpt-oss thinks in channels, with a reasoning effort.
    if tmpl.contains("<think>") || tmpl.contains("enable_thinking") || tmpl.contains("reasoning_effort") {
        caps.push("thinking".into());
    }
    if vision {
        caps.push("vision".into());
    }
    if a("pooling_type").is_some() {
        caps.push("embedding".into());
    }
    caps.sort();
    let (n_head, n_embd) = (a("attention.head_count").unwrap_or(0.0), a("embedding_length").unwrap_or(0.0));
    let head_kv = a("attention.head_count_kv").unwrap_or(n_head);
    let name = repo.rsplit('/').next().unwrap_or(repo);
    let name = name.strip_suffix("-GGUF").or_else(|| name.strip_suffix("-gguf")).unwrap_or(name);
    CatalogModel {
        id: format!("hf:{repo}"),
        name: name.replace(['-', '_'], " "),
        maker: repo.split('/').next().unwrap_or_default().to_string(),
        license: h.str("general.license").unwrap_or_default(),
        about: String::new(),
        repo: repo.to_string(),
        tokenizer_pre: h.str("tokenizer.ggml.pre").unwrap_or_else(|| "gpt2".into()),
        params_b: (h.params as f64 / 1e7).round() / 100.0,
        n_layers: a("block_count").unwrap_or(0.0) as u32,
        hidden_dim: n_embd as u32,
        kv_ratio: if n_head > 0.0 { ((head_kv / n_head) * 1e4).round() / 1e4 } else { 1.0 },
        context: a("context_length").unwrap_or(0.0) as u32,
        caps,
        files,
        encoder,
        arch,
    }
}

// ---------------------------------------------------------------- GGUF header

/// The key/values a GGUF file starts with (numbers and the strings that matter; the tokenizer's
/// long lists are skipped), and its parameter count.
#[derive(Debug, Default)]
pub struct Header {
    nums: HashMap<String, f64>,
    strs: HashMap<String, String>,
    pub params: u64,
}

impl Header {
    pub fn num(&self, k: &str) -> Option<f64> {
        self.nums.get(k).copied()
    }
    pub fn str(&self, k: &str) -> Option<String> {
        self.strs.get(k).cloned()
    }
}

struct In<R: Read>(R);

impl<R: Read> In<R> {
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut b = [0u8; N];
        self.0.read_exact(&mut b).context("the file ended inside its header")?;
        Ok(b)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }
    fn skip(&mut self, n: u64) -> Result<()> {
        let got = std::io::copy(&mut (&mut self.0).take(n), &mut std::io::sink())?;
        if got != n {
            bail!("the file ended inside its header");
        }
        Ok(())
    }
    fn string(&mut self, keep: bool) -> Result<Option<String>> {
        let n = self.u64()?;
        if n > 64 << 20 {
            bail!("a string of {n} bytes in the header");
        }
        if !keep {
            self.skip(n)?;
            return Ok(None);
        }
        let mut b = vec![0u8; n as usize];
        self.0.read_exact(&mut b).context("the file ended inside its header")?;
        Ok(Some(String::from_utf8_lossy(&b).into_owned()))
    }
    /// A value of GGUF type `t`: a number, a string (when `keep`), or skipped.
    fn value(&mut self, t: u32, keep: bool) -> Result<(Option<f64>, Option<String>)> {
        Ok(match t {
            0 => (Some(self.bytes::<1>()?[0] as f64), None),
            1 => (Some(self.bytes::<1>()?[0] as i8 as f64), None),
            2 => (Some(u16::from_le_bytes(self.bytes()?) as f64), None),
            3 => (Some(i16::from_le_bytes(self.bytes()?) as f64), None),
            4 => (Some(self.u32()? as f64), None),
            5 => (Some(i32::from_le_bytes(self.bytes()?) as f64), None),
            6 => (Some(f32::from_le_bytes(self.bytes()?) as f64), None),
            7 => (Some(self.bytes::<1>()?[0] as f64), None),
            8 => (None, self.string(keep)?),
            9 => {
                let (it, n) = (self.u32()?, self.u64()?);
                let size = match it {
                    0 | 1 | 7 => Some(1),
                    2 | 3 => Some(2),
                    4..=6 => Some(4),
                    10..=12 => Some(8),
                    _ => None,
                };
                match size {
                    Some(s) => self.skip(s * n)?,
                    None => {
                        for _ in 0..n {
                            self.value(it, false)?;
                        }
                    }
                }
                (None, None)
            }
            10 => (Some(self.u64()? as f64), None),
            11 => (Some(i64::from_le_bytes(self.bytes()?) as f64), None),
            12 => (Some(f64::from_le_bytes(self.bytes()?)), None),
            _ => bail!("unknown GGUF value type {t}"),
        })
    }
}

/// Read a GGUF header from the start of a file (stops after the tensor list).
pub fn read_header(r: impl Read) -> Result<Header> {
    let mut r = In(r);
    if &r.bytes::<4>()? != b"GGUF" {
        bail!("not a GGUF file");
    }
    r.u32()?;
    let (n_tensors, n_kv) = (r.u64()?, r.u64()?);
    let mut h = Header::default();
    for _ in 0..n_kv {
        let k = r.string(true)?.unwrap_or_default();
        let t = r.u32()?;
        let keep = !k.starts_with("tokenizer.ggml.") || k == "tokenizer.ggml.pre";
        let (num, s) = r.value(t, keep)?;
        if let Some(n) = num {
            h.nums.insert(k.clone(), n);
        }
        if let Some(s) = s {
            h.strs.insert(k, s);
        }
    }
    for _ in 0..n_tensors {
        r.string(false)?;
        let dims = r.u32()?;
        let mut n = 1u64;
        for _ in 0..dims {
            n = n.saturating_mul(r.u64()?);
        }
        r.u32()?;
        r.u64()?;
        h.params += n;
    }
    Ok(h)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repositories_named_or_linked() {
        assert_eq!(repo_of("unsloth/Qwen3.5-4B-GGUF").as_deref(), Some("unsloth/Qwen3.5-4B-GGUF"));
        assert_eq!(repo_of("https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF/tree/main").as_deref(), Some("ggml-org/Qwen3.5-4B-GGUF"));
        assert_eq!(repo_of("qwen 4b"), None);
        assert_eq!(repo_of("qwen"), None);
        assert_eq!(repo_of("a/b/c"), None, "a bare path is one repository only");
    }

    /// Model files are told apart from the vision part, draft heads and split files.
    #[test]
    fn the_model_files_of_a_repository() {
        let f = |p: &str, size: u64| serde_json::json!({ "type": "file", "path": p, "lfs": { "size": size, "oid": "ab" } });
        let tree = Value::Array(vec![
            f("Qwen3.5-4B-Q4_K_M.gguf", 3),
            f("Qwen3.5-4B-UD-Q4_K_M.gguf", 3),
            f("mtp-Qwen3.5-4B-Q4_K_M.gguf", 1),
            f("mmproj-Qwen3.5-4B-Q8_0.gguf", 1),
            f("Qwen3.5-4B-Q8_0-00001-of-00002.gguf", 5),
            f("Q8_0/Qwen3.5-4B-Q8_0.gguf", 5),
            serde_json::json!({ "type": "file", "path": "README.md" }),
        ]);
        let got = pick_files(&tree);
        assert_eq!(got.len(), 1, "{got:?}");
        assert_eq!(got[0].file, "Qwen3.5-4B-Q4_K_M.gguf");
        // Its image encoder, downloaded with it: f16 preferred.
        assert_eq!(pick_encoder(&tree).unwrap().file, "mmproj-Qwen3.5-4B-Q8_0.gguf");
        let mut both = tree.as_array().unwrap().clone();
        both.push(f("mmproj-Qwen3.5-4B-BF16.gguf", 2));
        both.push(f("mmproj-Qwen3.5-4B-F16.gguf", 2));
        assert_eq!(pick_encoder(&Value::Array(both)).unwrap().file, "mmproj-Qwen3.5-4B-F16.gguf");
        // No f16: bf16 before Q8_0, labelled as what it is (ggml-org's Qwen3.6-35B-A3B).
        let other = vec![f("mmproj-Qwen3.6-35B-A3B-Q8_0.gguf", 1), f("mmproj-Qwen3.6-35B-A3B-BF16.gguf", 2)];
        let e = pick_encoder(&Value::Array(other)).unwrap();
        assert_eq!((e.file.as_str(), e.quant.as_str()), ("mmproj-Qwen3.6-35B-A3B-BF16.gguf", "bf16"));
        assert!(pick_encoder(&Value::Array(vec![f("Qwen3.5-4B-Q4_K_M.gguf", 3)])).is_none());
    }

    #[test]
    fn why_a_repository_has_nothing_to_take() {
        let f = |p: &str| serde_json::json!({ "type": "file", "path": p, "lfs": { "size": 1, "oid": "ab" } });
        let tree = |ps: &[&str]| Value::Array(ps.iter().map(|p| f(p)).collect());
        assert!(no_files_reason(&tree(&["Q4_K_M/Big-Q4_K_M-00001-of-00002.gguf", "Q4_K_M/Big-Q4_K_M-00002-of-00002.gguf", "mmproj-F16.gguf"])).contains("in parts"));
        assert!(no_files_reason(&tree(&["Big-IQ2_XS.gguf"])).contains("only other quantizations"));
        assert_eq!(no_files_reason(&tree(&["README.md"])), "it has no model file");
    }

    /// The header reader against a real (tiny) GGUF file written by the test tools.
    #[test]
    fn reads_a_gguf_header() {
        let dir = std::env::temp_dir().join(format!("clamor-hub-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.gguf");
        let tools = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools");
        let ok = std::process::Command::new("python3").args([format!("{tools}/gen_tiny_llama.py"), path.display().to_string(), "--layers".into(), "3".into()]).output().is_ok_and(|o| o.status.success());
        if !ok {
            assert!(std::env::var("CLAMOR_REQUIRE_PY").is_err(), "python3 + numpy + gguf needed");
            return;
        }
        let h = read_header(std::fs::File::open(&path).unwrap()).unwrap();
        let m = model_from("someone/Tiny-GGUF", &h, vec![CatalogFile { quant: "Q8_0".into(), file: "tiny.gguf".into(), size: 1, sha256: "x".into() }], None);
        let g = clamor_engine_ggml::GgufFile::open(&path.display().to_string()).unwrap();
        let hp = clamor_engine_ggml::LlamaHparams::from_gguf(&g).unwrap();
        assert_eq!((m.arch.as_str(), m.n_layers, m.hidden_dim), ("llama", 3, hp.n_embd as u32));
        assert_eq!(m.name, "Tiny");
        assert!(m.params_b > 0.0 || h.params > 0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
