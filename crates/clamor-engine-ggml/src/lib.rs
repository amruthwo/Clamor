//! Clamor's ggml engine: raw bindings plus a small safe layer.
//!
//! Enumerate compute devices, run a matmul on any backend (smoke test + micro-benchmark),
//! read GGUF metadata, run a layer range of a Llama model (`LlamaStage`), and
//! run one in a ring pipeline stage (`GgmlExecutor`, a `clamor_transport` `StageExecutor`).
#![allow(non_camel_case_types, non_snake_case, non_upper_case_globals, dead_code, clippy::all)]
#[allow(warnings)]
pub mod bindings;
pub use bindings as sys;

mod chat;
mod cpu;
mod devices;
mod executor;
mod gguf;
mod llama;
mod smoke;
mod tokenizer;
mod vision;
pub mod tools;

pub use chat::{encode_chat, encode_chat_opts, encode_chat_layout, PictureMarks, taking_turns, encode_chat_with_tools, render as render_chat, render_opts, render_with_tools, template_can_skip_thinking, template_efforts, effort_value, EFFORTS, template_supports_tools, ChatMessage, ChatOptions, CHATML};
pub use cpu::default_threads;

/// ggml's log, without its debug messages (one line per weight when the CPU repacks a model:
/// hundreds for a big one). Everything else still goes to stderr. Set up on first use.
pub(crate) fn quiet_logs() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    static LAST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    unsafe extern "C" fn log(level: sys::ggml_log_level, text: *const std::ffi::c_char, _: *mut std::ffi::c_void) {
        use std::sync::atomic::Ordering;
        // A continuation belongs to the message before it.
        let level = if level == sys::ggml_log_level_GGML_LOG_LEVEL_CONT { LAST.load(Ordering::Relaxed) } else { LAST.store(level, Ordering::Relaxed); level };
        if level != sys::ggml_log_level_GGML_LOG_LEVEL_DEBUG && !text.is_null() {
            eprint!("{}", unsafe { std::ffi::CStr::from_ptr(text) }.to_string_lossy());
        }
    }
    ONCE.call_once(|| unsafe { sys::ggml_log_set(Some(log), std::ptr::null_mut()) });
}
pub use devices::{list_devices, DeviceInfo, DeviceKind};

/// `StageOptions.device` for the CPU, reached without listing devices: that would start every
/// GPU backend compiled into the build (slow, and Metal's start can hang on a virtual GPU).
pub const CPU_DEVICE: usize = usize::MAX;
pub use executor::{decode_acts, encode_acts, end_tokens, NON_FINITE, ExecutorOptions, GgmlExecutor, ModelDrafter, PartExecutor, Sampling, SharedExecutor};
pub use gguf::{GgufFile, GgufTensorInfo, SlicePlan};
pub use llama::{EmbedHparams, Pooling, MoeHparams, Ngram, PerLayer, Scales, SsmHparams, plan_stage_slice, stage_tensors, stage_tensors_with, DEFAULT_PREFILL_CHUNK, KvType, LlamaHparams, LlamaInput, LlamaOutput, LlamaStage, Logits, PictureAttention, PictureRows, StageOptions};
pub use smoke::{matmul_check, matmul_gflops, mem_bandwidth_gbps, MatmulReport};
pub use vision::{Projector, Rgb, VisionEncoder, VisionHparams};
pub use tokenizer::{supports_pre, token_type, StreamDecoder, Tokenizer};

/// Model architectures the engine runs (`general.architecture`).
pub const ARCHITECTURES: &[&str] = &["llama", "qwen2", "qwen3", "qwen35", "qwen3moe", "qwen35moe", "smollm3", "granite", "phi3", "gpt-oss", "gemma3", "gemma4", "qwen3vl", "qwen3vlmoe", "hunyuan-dense", "lfm2", "lfm2moe", "qwen4exp", "gemma-embedding"];

/// Can the engine run a model with this architecture and pre-tokenizer? Why not, if not.
pub fn supports_model(arch: &str, tokenizer_pre: &str) -> std::result::Result<(), String> {
    if !ARCHITECTURES.contains(&arch) {
        return Err(format!("the {arch} architecture is not supported yet"));
    }
    if !supports_pre(tokenizer_pre) {
        return Err(format!("its tokenizer ({tokenizer_pre}) is not supported yet"));
    }
    Ok(())
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("ggml: {0}")]
    Ggml(String),
    #[error("no such device: {0}")]
    NoDevice(String),
    #[error("gguf: {0}")]
    Gguf(String),
    /// The device cannot run an op this graph needs (e.g. a virtual GPU missing a feature).
    /// Plan the stage onto another device.
    #[error("{device} does not support op {op}")]
    Unsupported { device: String, op: String },
}
pub type Result<T> = std::result::Result<T, Error>;

pub(crate) fn cstr(p: *const std::ffi::c_char) -> String {
    if p.is_null() {
        String::new()
    } else {
        unsafe { std::ffi::CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}
