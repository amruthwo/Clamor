//! Pictures in chats: kept on the coordinator like the chats themselves, and turned into image
//! words by the model's image encoder (an `mmproj` file next to the model) on the device that
//! runs the start of the model.
//!
//! Pictures are shrunk on arrival to at most `MAX_SIDE` pixels on their longest side (the apps
//! shrink them before sending, so this only catches API uploads). The limit is a constant here,
//! not a property of the stored pictures or the protocol: raising it later keeps old chats valid.

use clamor_engine_ggml::{GgufFile, LlamaHparams, Projector, Rgb, VisionEncoder, VisionHparams};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

/// Longest side of a stored picture, in pixels.
pub const MAX_SIDE: u32 = 1536;
/// Largest picture accepted before shrinking (bytes).
pub const MAX_BYTES: usize = 20 << 20;
/// Memory an image encoder works in, besides its weights (planned with the model). Measured:
/// 127 MB for Gemma 3's encoder at 896 px, on the CPU and on Vulkan (examples/vision_once.rs).
pub const WORKING_BYTES: u64 = 256 << 20;

/// A picture in a message.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PictureRef {
    /// SHA-256 of the stored file (hex): its name in the pictures folder.
    pub id: String,
    pub width: u32,
    pub height: u32,
    /// The file's name when it was attached (shown; may be empty).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub name: String,
}

fn dir(config_dir: &Path) -> PathBuf {
    config_dir.join("pictures")
}

fn valid_id(id: &str) -> bool {
    id.len() == 64 && id.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

/// Keep a picture (PNG, JPEG or WebP bytes): shrunk if it is larger than `MAX_SIDE`, stored by
/// its content's hash (the same picture twice is stored once).
pub fn save(config_dir: &Path, bytes: &[u8], name: &str) -> Result<PictureRef, String> {
    if bytes.len() > MAX_BYTES {
        return Err(format!("the picture is too big ({} MB; up to {} MB)", bytes.len() >> 20, MAX_BYTES >> 20));
    }
    let img = Rgb::decode(bytes).map_err(|e| e.to_string())?;
    let (w, h) = (img.width, img.height);
    let (stored, w, h) = if w.max(h) > MAX_SIDE {
        let k = MAX_SIDE as f64 / w.max(h) as f64;
        let (nw, nh) = (((w as f64 * k).round() as u32).max(1), ((h as f64 * k).round() as u32).max(1));
        let small = img.resized(nw, nh);
        (jpeg(&small)?, nw, nh)
    } else {
        (bytes.to_vec(), w, h)
    };
    let id = hex::encode(Sha256::digest(&stored));
    let d = dir(config_dir);
    std::fs::create_dir_all(&d).map_err(|e| format!("cannot keep the picture: {e}"))?;
    let path = d.join(&id);
    if !path.exists() {
        let tmp = d.join(format!("{id}.part"));
        std::fs::write(&tmp, &stored).and_then(|_| std::fs::rename(&tmp, &path)).map_err(|e| format!("cannot keep the picture: {e}"))?;
    }
    let name: String = name.chars().filter(|c| !c.is_control()).take(120).collect();
    Ok(PictureRef { id, width: w, height: h, name })
}

/// How long a picture no conversation refers to is kept: long enough to be attached and sent (and
/// for an API request using it to finish).
pub const UNUSED_GRACE: std::time::Duration = std::time::Duration::from_secs(3600);

/// Remove pictures no conversation uses (`in_use`): those in `gone` (just deleted with their
/// conversation) at once, others once older than `grace`. A scanned page's text goes with its
/// picture; half-written files go too. The number of pictures removed.
pub fn sweep(config_dir: &Path, in_use: &std::collections::HashSet<String>, gone: &std::collections::HashSet<String>, grace: std::time::Duration) -> usize {
    let Ok(entries) = std::fs::read_dir(dir(config_dir)) else { return 0 };
    let mut removed = 0;
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        let Some(id) = name.get(..64).filter(|i| valid_id(i)) else { continue };
        if in_use.contains(id) {
            continue;
        }
        let old = e.metadata().and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok()).is_some_and(|age| age >= grace);
        if (gone.contains(id) || old) && std::fs::remove_file(e.path()).is_ok() && name.len() == 64 {
            removed += 1;
        }
    }
    removed
}

fn jpeg(img: &Rgb) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 90);
    image::ImageEncoder::write_image(enc, &img.data, img.width, img.height, image::ExtendedColorType::Rgb8).map_err(|e| format!("cannot shrink the picture: {e}"))?;
    Ok(out)
}

/// A stored picture's bytes and its type (for serving it).
pub fn load(config_dir: &Path, id: &str) -> Option<(Vec<u8>, &'static str)> {
    if !valid_id(id) {
        return None;
    }
    let b = std::fs::read(dir(config_dir).join(id)).ok()?;
    let mime = match b.get(..4) {
        Some([0x89, b'P', b'N', b'G']) => "image/png",
        Some([0xFF, 0xD8, ..]) => "image/jpeg",
        Some(b"RIFF") => "image/webp",
        _ => "application/octet-stream",
    };
    Some((b, mime))
}

/// Whether a file in a models folder is an image encoder (by name, as Hugging Face uploads name
/// them): kept out of the list of models.
pub fn is_encoder_name(name: &str) -> bool {
    name.to_ascii_lowercase().starts_with("mmproj")
}

/// Whether Clamor can show pictures to a model family (with an image encoder file).
pub fn family_sees(arch: &str) -> bool {
    [Projector::Gemma3, Projector::Qwen3VL, Projector::Gemma4].into_iter().any(|p| fits(p, arch))
}

/// Whether an encoder of type `kind` (the file's projector type) serves model family `arch`.
pub fn encoder_serves(kind: &str, arch: &str) -> bool {
    let p = match kind {
        "gemma3" => Projector::Gemma3,
        "qwen3vl_merger" => Projector::Qwen3VL,
        "gemma4v" => Projector::Gemma4,
        _ => return false,
    };
    fits(p, arch)
}

/// Which model families an encoder type serves.
fn fits(p: Projector, arch: &str) -> bool {
    match p {
        Projector::Gemma3 => arch == "gemma3",
        // Qwen3.5/3.6 use Qwen3-VL's encoder (without deepstack layers).
        Projector::Qwen3VL => matches!(arch, "qwen3vl" | "qwen3vlmoe" | "qwen35" | "qwen35moe"),
        Projector::Gemma4 => arch == "gemma4",
    }
}

#[cfg(test)]
mod serves_tests {
    use super::encoder_serves;

    #[test]
    fn encoders_serve_their_families() {
        assert!(encoder_serves("qwen3vl_merger", "qwen35") && encoder_serves("qwen3vl_merger", "qwen35moe") && encoder_serves("gemma4v", "gemma4"));
        // Gemma 4 12B's encoder is of another kind; Gemma 3's doesn't fit Gemma 4.
        assert!(!encoder_serves("gemma4uv", "gemma4") && !encoder_serves("gemma3", "gemma4") && !encoder_serves("gemma4v", "llama"));
    }
}

/// The image encoder for a model (`hp`, file `model`): an `mmproj` file in `models_dir` of the
/// model's family and width; with several, the one whose name is most like the model's.
pub fn encoder_for(models_dir: &Path, model: &str, hp: &LlamaHparams) -> Option<PathBuf> {
    let stem = |s: &str| s.to_ascii_lowercase().trim_start_matches("mmproj").trim_start_matches(['-', '_', '.']).trim_end_matches(".gguf").to_string();
    let want = stem(model);
    let mut best: Option<(usize, PathBuf)> = None;
    for e in std::fs::read_dir(models_dir).ok()?.flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        if !is_encoder_name(&name) || !name.to_ascii_lowercase().ends_with(".gguf") {
            continue;
        }
        let Some(p) = e.path().to_str().map(str::to_string) else { continue };
        let Ok(vh) = GgufFile::open_with_meta(&p).and_then(|g| VisionHparams::from_gguf(&g)) else { continue };
        // Qwen3-VL: the encoder's deepstack layers must be as many as the model adds.
        if vh.out_dim != hp.n_embd || !fits(vh.projector, &hp.arch) || vh.deepstack.len() as u32 != hp.scales.deepstack {
            continue;
        }
        let have = stem(&name);
        let score = want.chars().zip(have.chars()).take_while(|(a, b)| a == b).count();
        if best.as_ref().is_none_or(|(s, _)| score > *s) {
            best = Some((score, e.path()));
        }
    }
    best.map(|(_, p)| p)
}

/// The encoder a model file in `models_dir` uses, read from the model's header.
pub fn encoder_of_file(models_dir: &Path, model: &Path) -> Option<PathBuf> {
    let g = GgufFile::open_with_meta(model.to_str()?).ok()?;
    let hp = LlamaHparams::from_gguf(&g).ok()?;
    encoder_for(models_dir, &model.file_name()?.to_string_lossy(), &hp)
}

/// Whether another model file in `models_dir` (not `except`) uses the encoder `encoder`.
pub fn encoder_in_use(models_dir: &Path, encoder: &Path, except: &Path) -> bool {
    let Ok(rd) = std::fs::read_dir(models_dir) else { return true };
    rd.flatten().map(|e| e.path()).filter(|p| p != except && p.extension().is_some_and(|x| x == "gguf") && !p.file_name().is_some_and(|n| is_encoder_name(&n.to_string_lossy()))).any(|p| encoder_of_file(models_dir, &p).as_deref() == Some(encoder))
}

/// The encoder's sizes (from its file), for how many image words a picture takes.
pub fn encoder_hparams(path: &Path) -> Option<VisionHparams> {
    GgufFile::open_with_meta(path.to_str()?).and_then(|g| VisionHparams::from_gguf(&g)).ok()
}

/// How many image words `p` takes with this encoder (Qwen3-VL: by its size).
pub fn words(hp: &VisionHparams, p: &PictureRef) -> u32 {
    hp.words(p.width, p.height)
}

type Loaded = Arc<Mutex<VisionEncoder>>;

/// The last encoder used, kept loaded (several hundred MB), and its device.
fn loaded() -> &'static Mutex<Option<(PathBuf, usize, Loaded)>> {
    static L: OnceLock<Mutex<Option<(PathBuf, usize, Loaded)>>> = OnceLock::new();
    L.get_or_init(Default::default)
}

/// Encoded pictures, by encoder and picture: asking about the same picture again does not
/// encode it again.
fn rows_cache() -> &'static Mutex<HashMap<(PathBuf, String), Arc<Vec<f32>>>> {
    static C: OnceLock<Mutex<HashMap<(PathBuf, String), Arc<Vec<f32>>>>> = OnceLock::new();
    C.get_or_init(Default::default)
}
const ROWS_CACHE_MAX: usize = 64;

/// Forget the loaded encoder (its model stopped).
pub fn unload() {
    *loaded().lock().unwrap() = None;
}

/// The image words of each picture (in order), encoded with `encoder` on ggml device `device`.
pub async fn encode(config_dir: &Path, encoder: &Path, device: usize, threads: usize, pictures: &[PictureRef]) -> Result<Vec<Arc<Vec<f32>>>, String> {
    let mut out = Vec::with_capacity(pictures.len());
    for p in pictures {
        let key = (encoder.to_path_buf(), p.id.clone());
        if let Some(r) = rows_cache().lock().unwrap().get(&key).cloned() {
            out.push(r);
            continue;
        }
        let (bytes, _) = load(config_dir, &p.id).ok_or_else(|| format!("the picture {} is missing", if p.name.is_empty() { &p.id[..8] } else { &p.name }))?;
        let enc_path = encoder.to_path_buf();
        let rows = tokio::task::spawn_blocking(move || -> Result<Vec<f32>, String> {
            let img = Rgb::decode(&bytes).map_err(|e| e.to_string())?;
            let enc = {
                let mut l = loaded().lock().unwrap();
                match l.as_ref() {
                    Some((p, d, e)) if *p == enc_path && *d == device => e.clone(),
                    _ => {
                        *l = None;
                        let e = Arc::new(Mutex::new(VisionEncoder::load(enc_path.to_str().unwrap_or_default(), device, threads).map_err(|e| format!("cannot load the image encoder: {e}"))?));
                        *l = Some((enc_path.clone(), device, e.clone()));
                        e
                    }
                }
            };
            let r = enc.lock().unwrap().encode(&img).map_err(|e| format!("cannot look at the picture: {e}"))?;
            Ok(r)
        })
        .await
        .map_err(|e| e.to_string())??;
        let rows = Arc::new(rows);
        let mut c = rows_cache().lock().unwrap();
        if c.len() >= ROWS_CACHE_MAX {
            c.clear();
        }
        c.insert(key, rows.clone());
        out.push(rows);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pictures_no_chat_uses_are_removed() {
        use std::collections::HashSet;
        let dir = std::env::temp_dir().join(format!("clamor-pictures-sweep-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let png = |shade: u8| {
            let mut out = Vec::new();
            image::ImageEncoder::write_image(image::codecs::png::PngEncoder::new(&mut out), &vec![shade; 4 * 4 * 3], 4, 4, image::ExtendedColorType::Rgb8).unwrap();
            out
        };
        let (kept, deleted, fresh) = (save(&dir, &png(10), "a").unwrap().id, save(&dir, &png(20), "b").unwrap().id, save(&dir, &png(30), "c").unwrap().id);
        let text = super::dir(&dir).join(format!("{deleted}.read-0123456789abcdef.txt"));
        std::fs::write(&text, "page text").unwrap();
        std::fs::write(super::dir(&dir).join("notes.txt"), "not a picture").unwrap();
        let in_use: HashSet<String> = [kept.clone()].into();
        // A chat with `deleted` was deleted: it goes at once, with its text; `fresh` (no chat yet:
        // just attached) stays for now.
        assert_eq!(sweep(&dir, &in_use, &[deleted.clone()].into(), UNUSED_GRACE), 1);
        assert!(load(&dir, &deleted).is_none() && !text.exists());
        assert!(load(&dir, &kept).is_some() && load(&dir, &fresh).is_some());
        // Later (here: no grace), unused pictures go; used ones and other files stay.
        assert_eq!(sweep(&dir, &in_use, &HashSet::new(), std::time::Duration::ZERO), 1);
        assert!(load(&dir, &fresh).is_none() && load(&dir, &kept).is_some());
        assert!(super::dir(&dir).join("notes.txt").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pictures_are_kept_once_and_shrunk() {
        let dir = std::env::temp_dir().join(format!("clamor-pictures-{}", std::process::id()));
        let png = |w: u32, h: u32| {
            let img = image::RgbImage::from_fn(w, h, |x, y| image::Rgb([(x % 256) as u8, (y % 256) as u8, 7]));
            let mut b = Vec::new();
            image::DynamicImage::ImageRgb8(img).write_to(&mut std::io::Cursor::new(&mut b), image::ImageFormat::Png).unwrap();
            b
        };
        let small = png(40, 30);
        let a = save(&dir, &small, "a.png").unwrap();
        assert_eq!((a.width, a.height, a.name.as_str()), (40, 30, "a.png"));
        assert_eq!(save(&dir, &small, "again.png").unwrap().id, a.id, "the same picture is stored once");
        let (b, mime) = load(&dir, &a.id).unwrap();
        assert_eq!((b, mime), (small, "image/png"));
        let big = save(&dir, &png(3000, 1000), "").unwrap();
        assert_eq!((big.width, big.height), (MAX_SIDE, 512));
        assert_eq!(load(&dir, &big.id).unwrap().1, "image/jpeg");
        assert!(save(&dir, b"not a picture", "x").is_err());
        assert!(load(&dir, "../../etc/passwd").is_none() && load(&dir, &a.id.to_uppercase()).is_none());
        assert!(is_encoder_name("mmproj-google_gemma-3-4b-it-f16.gguf") && !is_encoder_name("gemma-3-4b-it.gguf"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// What a running model sees pictures with: its image encoder on the coordinator, and the device
/// to run it on (the GPU the start of the model runs on, else the coordinator's --device, else
/// the CPU).
#[derive(Clone)]
pub struct Eyes {
    pub encoder: PathBuf,
    pub hp: VisionHparams,
    device: usize,
    threads: usize,
    config_dir: PathBuf,
}

impl Eyes {
    /// The eyes of the running model `epoch`; None: it cannot see.
    pub fn of(shared: &crate::coordinator::Shared, epoch: u32) -> Option<Eyes> {
        let (encoder, stage_device, engine, config_dir) = {
            let mut sw = shared.lock().unwrap();
            let (engine, config_dir) = (sw.engine.clone(), sw.auth.config_dir.clone());
            let p = sw.pipeline_at(epoch)?;
            (p.encoder.clone()?, p.stages.first().and_then(|s| s.device.clone()), engine, config_dir)
        };
        let hp = encoder_hparams(&encoder)?;
        let device = match stage_device {
            Some(d) => clamor_engine_ggml::list_devices().into_iter().find(|x| x.name == d).map(|x| x.index).unwrap_or(clamor_engine_ggml::CPU_DEVICE),
            None => engine.device_index().ok().unwrap_or(clamor_engine_ggml::CPU_DEVICE),
        };
        Some(Eyes { encoder, hp, device, threads: engine.threads, config_dir })
    }

    /// How many image words a picture takes.
    pub fn words(&self, p: &PictureRef) -> u32 {
        words(&self.hp, p)
    }

    /// The picture's image words as a grid (columns, rows), when the model places them by row
    /// and column (Qwen3-VL); None when only where they are matters (Gemma 3).
    pub fn grid(&self, p: &PictureRef) -> Option<(u32, u32)> {
        (self.hp.projector == clamor_engine_ggml::Projector::Qwen3VL).then(|| self.hp.grid(p.width, p.height))
    }

    /// Kept pictures as image words.
    pub async fn encode(&self, pictures: &[PictureRef]) -> Result<Vec<Arc<Vec<f32>>>, String> {
        encode(&self.config_dir, &self.encoder, self.device, self.threads, pictures).await
    }

    /// Keep a picture (as `save`).
    pub fn keep(&self, bytes: &[u8], name: &str) -> Result<PictureRef, String> {
        save(&self.config_dir, bytes, name)
    }
}
