//! The GPU this node can run a stage on: found and measured through the engine that will use
//! it, so any GPU the build supports counts (NVIDIA, AMD, Intel through Vulkan; Apple through
//! Metal), not only those a vendor tool reports.

use clamor_engine_ggml::{list_devices, matmul_check, matmul_gflops, mem_bandwidth_gbps, DeviceKind};
use clamor_proto::{AccelBench, BenchReport};

/// Measure this node's GPU into `report` (its accel fields). Nothing happens with `--device cpu`
/// (the owner wants the CPU only) or in a build without GPU support. `device` is the
/// `--device` setting: `auto` picks the GPU with the most memory, a name or index picks that one.
pub fn measure_into(report: &mut BenchReport, device: &str) {
    let device = device.trim();
    if device.eq_ignore_ascii_case("cpu") {
        return;
    }
    let devs = list_devices();
    let is_gpu = |k: DeviceKind| matches!(k, DeviceKind::Gpu | DeviceKind::IntegratedGpu);
    let chosen = if device.eq_ignore_ascii_case("auto") {
        devs.iter().filter(|d| is_gpu(d.kind)).max_by_key(|d| d.memory_total)
    } else {
        devs.iter().find(|d| is_gpu(d.kind) && (d.name.eq_ignore_ascii_case(device) || device.parse::<usize>().ok() == Some(d.index)))
    };
    let Some(d) = chosen else { return };
    // A GPU whose results are wrong (or that cannot multiply at all) is not offered.
    match matmul_check(d.index) {
        Ok(r) if r.max_abs_err < 0.05 => {}
        Ok(r) => return eprintln!("{} gives wrong results (error {:.1e}): not used", d.description, r.max_abs_err),
        Err(e) => return eprintln!("{} cannot be used: {e}", d.description),
    }
    // Weights bigger than the GPU's caches, but at most an eighth of its free memory.
    let mb = ((d.memory_free >> 20) / 8).clamp(32, 256) as usize;
    match (mem_bandwidth_gbps(d.index, mb, 20), matmul_gflops(d.index, 1024, 8)) {
        (Ok(bw), Ok(gflops)) => {
            report.accel_mem_bw_gbps = Some(bw);
            report.accel_tflops = Some(gflops / 1000.0);
            report.accel = Some(AccelBench {
                device: d.name.clone(),
                name: d.description.clone(),
                mem_total_bytes: d.memory_total,
                mem_free_bytes: d.memory_free,
                unified: d.kind == DeviceKind::IntegratedGpu || d.name.starts_with("Metal"),
            });
        }
        (Err(e), _) | (_, Err(e)) => eprintln!("measuring {} failed: {e}", d.description),
    }
}
