//! What this binary is: version, platform, GPU variant, CPU level. Used by `clamor-node version`,
//! reported to the coordinator, and matched against release manifests by the updater.
pub use clamor_proto::BuildInfo;

/// Messages this build understands beyond its protocol version (see `BuildInfo::features`).
/// What this build understands, for the coordinator to decide what to send: "handover" (copying a
/// leaving device's models), "params" (a request's own settings travelling the ring).
/// "ringwait": reports when its ring links are up (ShardReady.linked), so a slow neighbour does not
/// fail the pipeline.
/// "multislot": runs stages of several models at once (ShardAssign.keep_others).
/// "cacheclear": deletes its downloaded model parts when asked (Message::ClearCache).
/// "threads": takes a stage's compute thread count from ShardAssign (Molt tries fewer).
/// "specdec": its stages understand Draft and Tokens frames (speculative decoding).
/// "pictures": its stages read where a request's pictures are from its settings (a picture's
/// image words attend to each other both ways).
/// "grids": its stages read each picture's grid of image words from its settings (Qwen3-VL's
/// RoPE positions by row and column).
/// "buoy": takes Message::Buoy (how to reach the coordinator away from home).
pub const FEATURES: &[&str] = &["handover", "params", "ringwait", "multislot", "cacheclear", "specdec", "pictures", "grids", "buoy", "threads"];

pub fn current() -> BuildInfo {
    BuildInfo {
        version: env!("CARGO_PKG_VERSION").into(),
        target: env!("CLAMOR_TARGET").into(),
        variant: env!("CLAMOR_VARIANT").into(),
        cpu: env!("CLAMOR_CPU_LEVEL").into(),
        commit: env!("CLAMOR_COMMIT").into(),
        features: FEATURES.iter().map(|f| f.to_string()).collect(),
    }
}

/// One line for humans.
pub fn describe(b: &BuildInfo) -> String {
    let gpu = if b.variant == "cpu" { "none" } else { &b.variant };
    format!("clamor {} for {} (GPU backends: {gpu}; CPU level: {}; commit {})", b.version, b.target, b.cpu, b.commit)
}
