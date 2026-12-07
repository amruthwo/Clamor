//! Embedding models: texts in, vectors out. Used by /v1/embeddings (apps index code or notes with
//! it) and by chats, to find the parts of a long document that answer a question.

use crate::coordinator::Shared;
use axum::http::StatusCode;
use clamor_transport::stage::{DoneReason, Event};
use std::time::Duration;

pub struct Embedded {
    /// The model that made them (file name without .gguf).
    pub model: String,
    /// One unit-length vector per text, in order.
    pub vectors: Vec<Vec<f32>>,
    /// Tokens read, all texts together.
    pub tokens: usize,
}

/// Most texts in one call (OpenAI allows 2048).
pub const MAX_TEXTS: usize = 2048;

/// Embed `texts` with the embedding model `want` names (else the first running one). Texts go to
/// the model's copies at once, each to the least busy, and are answered in order.
pub async fn embed(shared: &Shared, want: Option<&str>, texts: &[String]) -> Result<Embedded, (StatusCode, String)> {
    if texts.is_empty() {
        return Err((StatusCode::BAD_REQUEST, "no text to embed".into()));
    }
    if texts.len() > MAX_TEXTS {
        return Err((StatusCode::BAD_REQUEST, format!("at most {MAX_TEXTS} texts at once (got {})", texts.len())));
    }
    let model = {
        let sw = shared.lock().unwrap();
        want.and_then(|w| sw.model_named(w)).or_else(|| sw.models().into_iter().find(|p| p.embedding)).map(|p| p.model.trim_end_matches(".gguf").to_string()).unwrap_or_default()
    };
    let mut waiting = Vec::with_capacity(texts.len());
    let mut tokens = 0;
    for (i, text) in texts.iter().enumerate() {
        // Picked per text: each submit makes that copy busier, so the next goes elsewhere.
        let (head, _, n_ctx, tok) = crate::portal::ready_embedder_for(shared, want)?;
        let tok = tok.ok_or((StatusCode::NOT_IMPLEMENTED, "this model's tokenizer is not supported yet".to_string()))?;
        let ids = tok.encode_text(text);
        if ids.len() > n_ctx as usize {
            return Err((StatusCode::BAD_REQUEST, format!("text {i} is {} tokens; the embedding model takes at most {n_ctx} (split it into smaller pieces)", ids.len())));
        }
        tokens += ids.len();
        let (req, rx) = head.submit(ids, 1);
        waiting.push((head, req, rx));
    }
    let mut vectors = Vec::with_capacity(texts.len());
    for (i, (head, req, mut rx)) in waiting.into_iter().enumerate() {
        let mut got = None;
        loop {
            match tokio::time::timeout(Duration::from_secs(300), rx.recv()).await {
                Ok(Some(Event::Vector(v))) => got = Some(v),
                Ok(Some(Event::Done(DoneReason::Eos))) => break,
                Ok(Some(Event::Done(DoneReason::Failed(m)))) => return Err((StatusCode::INTERNAL_SERVER_ERROR, format!("text {i}: {m}"))),
                Ok(Some(Event::Done(r))) => return Err((StatusCode::INTERNAL_SERVER_ERROR, format!("text {i}: ended without a vector ({r:?})"))),
                Ok(Some(Event::Token { .. })) => return Err((StatusCode::INTERNAL_SERVER_ERROR, format!("{model} wrote words instead of a vector: is it an embedding model?"))),
                Ok(None) => return Err((StatusCode::SERVICE_UNAVAILABLE, "the model stopped".into())),
                Err(_) => {
                    head.cancel(req);
                    return Err((StatusCode::GATEWAY_TIMEOUT, format!("text {i}: no vector after 300 s")));
                }
            }
        }
        vectors.push(got.ok_or((StatusCode::INTERNAL_SERVER_ERROR, format!("text {i}: ended without a vector")))?);
    }
    Ok(Embedded { model, vectors, tokens })
}

/// The first `dims` numbers of a vector, scaled back to length 1. Qwen3-Embedding and
/// EmbeddingGemma are trained so a shorter prefix still works (smaller indexes, a little less
/// accurate).
pub fn shorten(v: &[f32], dims: usize) -> Vec<f32> {
    let mut out = v[..dims.min(v.len())].to_vec();
    let len = out.iter().map(|x| x * x).sum::<f32>().sqrt();
    if len > 0.0 {
        out.iter_mut().for_each(|x| *x /= len);
    }
    out
}

/// Cosine similarity of two unit-length vectors.
pub fn similarity(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shortened_vectors_have_length_one() {
        let v = shorten(&[3.0, 4.0, 12.0], 2);
        assert_eq!(v, vec![0.6, 0.8]);
        assert!((similarity(&v, &v) - 1.0).abs() < 1e-6);
        assert_eq!(shorten(&[1.0, 0.0], 5).len(), 2, "no longer than the vector");
    }
}
