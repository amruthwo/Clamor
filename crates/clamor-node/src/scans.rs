//! Scanned pages: a running model that can see pictures writes out the text of a page (a PDF
//! page drawn as a picture by extract.rs on the device it was attached on). Each page is read
//! once per model; the text is kept next to the picture on the coordinator, so attaching the
//! same document again is instant.

use crate::coordinator::Shared;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::Json;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

/// What the model is asked to do with a page.
pub const READ_PAGE: &str = "Write out all the text on this page exactly as it is written, in reading order. Keep headings, lists and tables (write tables in Markdown). Write only the page's text: no description of the page and no comments. If the page has no text, write: (no text)";

/// Most words written for one page (a dense page of small print is about 1,500).
pub const MAX_WORDS: u32 = 2500;

#[derive(serde::Deserialize, Default)]
pub struct ReadReq {
    /// The chat's model, when it can see; otherwise the first running model that can.
    #[serde(default)]
    pub model: Option<String>,
}

/// Where a page's text is kept: next to the picture, one file per model.
fn kept(config_dir: &std::path::Path, id: &str, model: &str) -> std::path::PathBuf {
    let m = hex::encode(&Sha256::digest(model.as_bytes())[..6]);
    config_dir.join("pictures").join(format!("{id}.read-{m}.txt"))
}

/// The model to read with: `want` when it runs and can see, else the first that can.
fn seeing_model(shared: &Shared, want: Option<&str>) -> Option<String> {
    let sw = shared.lock().unwrap();
    let sees = |p: &&crate::pipeline::Pipeline| p.encoder.is_some() && p.ready();
    want.and_then(|w| sw.model_named(w)).filter(sees).or_else(|| sw.text_models().into_iter().find(sees)).map(|p| p.model.clone())
}

/// A run of the same line written again and again (greedy reading can loop on a table or a
/// row of dots): how many lines to keep, when the last `REPEATS` whole lines are one line.
const REPEATS: usize = 4;
fn looping(text: &str) -> Option<usize> {
    let lines: Vec<&str> = text.split('\n').collect();
    // The last element is an unfinished line.
    let whole = &lines[..lines.len().saturating_sub(1)];
    if whole.len() < REPEATS {
        return None;
    }
    let last = whole[whole.len() - 1].trim();
    if last.is_empty() || !whole[whole.len() - REPEATS..].iter().all(|l| l.trim() == last) {
        return None;
    }
    Some(whole.len() - REPEATS + 1)
}

/// POST /api/pictures/<id>/read {model?}: the text on a kept picture of a page, written out by a
/// model that can see ({text, model, cached}). Takes a while (the model writes every word);
/// closing the request stops it.
pub async fn read_page(State(shared): State<Shared>, Path(id): Path<String>, body: Option<Json<ReadReq>>) -> Result<Json<Value>, (StatusCode, String)> {
    let req = body.map(|b| b.0).unwrap_or_default();
    let config_dir = shared.lock().unwrap().auth.config_dir.clone();
    let Some((bytes, _)) = crate::pictures::load(&config_dir, &id) else {
        return Err((StatusCode::NOT_FOUND, "no such picture".into()));
    };
    let Some(model) = seeing_model(&shared, req.model.as_deref()) else {
        return Err((StatusCode::CONFLICT, "no running model can see pictures, so the scanned pages can't be read: start one that can (Models → Find a model → Vision), such as Qwen3.5 or Qwen3-VL".into()));
    };
    let file = kept(&config_dir, &id, &model);
    if let Ok(text) = std::fs::read_to_string(&file) {
        return Ok(Json(json!({ "text": text, "model": model, "cached": true })));
    }
    let (head, epoch, n_ctx, tok) = crate::portal::ready_pipeline_for(&shared, Some(&model))?;
    let tok = tok.ok_or((StatusCode::NOT_IMPLEMENTED, "this model's tokenizer is not supported yet".to_string()))?;
    let eyes = crate::pictures::Eyes::of(&shared, epoch).ok_or((StatusCode::CONFLICT, format!("{} can't see pictures right now", crate::models::display_name(&model))))?;
    let e = eyes.clone();
    let r = tokio::task::spawn_blocking(move || e.keep(&bytes, "page")).await.map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?.map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    let mut msg = clamor_engine_ggml::ChatMessage::new("user", READ_PAGE);
    msg.pictures.push(eyes.words(&r));
    // No thinking: the page's text is all that is wanted.
    let opts = clamor_engine_ggml::ChatOptions { enable_thinking: clamor_engine_ggml::template_can_skip_thinking(&tok).then_some(false), ..Default::default() };
    let (prompt, at) = clamor_engine_ggml::encode_chat_layout(&tok, &[msg], &opts).map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
    let room = n_ctx.saturating_sub(prompt.len() as u32);
    if room < 64 {
        return Err((StatusCode::BAD_REQUEST, format!("a page takes {} words to show the model; its context holds {n_ctx}", prompt.len())));
    }
    let rows = eyes.encode(std::slice::from_ref(&r)).await.map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))?;
    let seen = crate::generate::Seen { at, rows, grids: vec![eyes.grid(&r)] };
    let stop = std::sync::Arc::new(tokio::sync::Notify::new());
    let (tok2, stop2) = (tok.clone(), stop.clone());
    let mut checked = 0usize;
    let run = crate::generate::run_seeing(head, prompt, seen, MAX_WORDS.min(room), Some(stop.clone()), Some(Default::default()), Some(tok.clone()), move |t| {
        // Look for a loop every few words (decoding the whole reply each word would add up).
        if t.len() >= checked + 8 {
            checked = t.len();
            if looping(&tok2.decode_reply(t)).is_some() {
                stop2.notify_one();
            }
        }
    })
    .await;
    if let Some(e) = run.error {
        return Err((StatusCode::INTERNAL_SERVER_ERROR, e));
    }
    let mut text = crate::chats::without_thinking(&tok.decode_reply(&run.tokens));
    if let Some(keep) = looping(&format!("{text}\n")) {
        text = text.split('\n').take(keep).collect::<Vec<_>>().join("\n");
    }
    let text = text.trim().to_string();
    let _ = std::fs::write(&file, &text);
    Ok(Json(json!({ "text": text, "model": model, "cached": false })))
}

#[cfg(test)]
mod tests {
    use super::looping;

    #[test]
    fn a_line_written_again_and_again_is_cut() {
        assert_eq!(looping("Total\n....\n....\n....\n....\n"), Some(2), "keeps one of the repeats");
        assert_eq!(looping("a\nb\nc\nd\n"), None);
        assert_eq!(looping("x\nx\nx\n"), None, "three is not yet a loop");
        assert_eq!(looping("\n\n\n\n\n"), None, "blank lines are not a loop");
        assert_eq!(looping("x\nx\nx\nx"), None, "the last line is not finished");
    }
}
