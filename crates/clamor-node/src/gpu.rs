//! The GPU this node can run a stage on: found and measured through the engine that will use
//! it, so any GPU the build supports counts (NVIDIA, AMD, Intel through Vulkan; Apple through
//! Metal), not only those a vendor tool reports.
//!
//! The measuring runs in a child process (`clamor-node gpu-probe`): a graphics driver that
//! crashes (as one did on a Windows laptop: an access violation while measuring) takes only the
//! child down. The node then skips that GPU, tries the next, or stays on the CPU.

use clamor_engine_ggml::{list_devices, matmul_check, matmul_gflops, mem_bandwidth_gbps, DeviceInfo, DeviceKind};
use clamor_proto::{AccelBench, BenchReport};
use serde::{Deserialize, Serialize};
use std::io::BufRead;
use std::time::Duration;

/// What a probe found: the GPU and its numbers.
#[derive(Serialize, Deserialize)]
pub struct Probe {
    pub accel: AccelBench,
    pub mem_bw_gbps: f64,
    pub tflops: f64,
}

/// Shares system memory: integrated graphics, and Apple's GPUs (Metal names them "MTL0").
pub fn is_unified(d: &DeviceInfo) -> bool {
    d.kind == DeviceKind::IntegratedGpu || d.name.starts_with("MTL") || d.name.starts_with("Metal")
}

/// GPUs worth trying, best first: dedicated before integrated, then by memory. `device`: the
/// `--device` setting (`auto`, or a name or index to try only that one).
fn candidates(device: &str) -> Vec<DeviceInfo> {
    let mut gpus: Vec<DeviceInfo> = list_devices().into_iter().filter(|d| matches!(d.kind, DeviceKind::Gpu | DeviceKind::IntegratedGpu)).collect();
    if !device.eq_ignore_ascii_case("auto") {
        gpus.retain(|d| d.name.eq_ignore_ascii_case(device) || device.parse::<usize>().ok() == Some(d.index));
    }
    gpus.sort_by_key(|d| (is_unified(d), std::cmp::Reverse(d.memory_total)));
    gpus
}

/// The child's side (`clamor-node gpu-probe`): try each candidate not in `skip`, announcing it
/// first ("trying <index>" on stdout, so a crash names the GPU), and print the first that
/// measures well as JSON.
pub fn probe_main(device: &str, skip: &[usize]) {
    for d in candidates(device).into_iter().filter(|d| !skip.contains(&d.index)) {
        println!("trying {} {}", d.index, d.description);
        let _ = std::io::Write::flush(&mut std::io::stdout());
        // Test hook: crash like a faulty driver on this GPU.
        if std::env::var("CLAMOR_TEST_GPU_PROBE_CRASH").ok().and_then(|v| v.parse::<usize>().ok()) == Some(d.index) {
            std::process::abort();
        }
        match matmul_check(d.index) {
            Ok(r) if r.max_abs_err < 0.05 => {}
            Ok(r) => {
                println!("wrong {} {}: error {:.1e}", d.index, d.description, r.max_abs_err);
                continue;
            }
            Err(e) => {
                println!("unusable {} {}: {e}", d.index, d.description);
                continue;
            }
        }
        // Weights bigger than the GPU's caches, but at most an eighth of its free memory.
        let mb = ((d.memory_free >> 20) / 8).clamp(32, 256) as usize;
        match (mem_bandwidth_gbps(d.index, mb, 20), matmul_gflops(d.index, 1024, 8)) {
            (Ok(bw), Ok(gflops)) => {
                let p = Probe {
                    accel: AccelBench { device: d.name.clone(), name: d.description.clone(), mem_total_bytes: d.memory_total, mem_free_bytes: d.memory_free, unified: is_unified(&d) },
                    mem_bw_gbps: bw,
                    tflops: gflops / 1000.0,
                };
                println!("result {}", serde_json::to_string(&p).unwrap_or_default());
                return;
            }
            (Err(e), _) | (_, Err(e)) => println!("unusable {} {}: {e}", d.index, d.description),
        }
    }
    println!("none");
}

/// Measure this node's GPU into `report` (its accel fields), in child processes. Nothing happens
/// with `--device cpu` (the owner wants the CPU only), and a build without GPU support finds none.
pub fn measure_into(report: &mut BenchReport, device: &str) {
    let device = device.trim();
    // A build without GPU support has none to measure (and the Android app, which runs Clamor
    // inside itself, has no separate program to start a probe with).
    if device.eq_ignore_ascii_case("cpu") || env!("CLAMOR_VARIANT") == "cpu" {
        return;
    }
    let Ok(exe) = std::env::current_exe() else { return };
    let mut skip: Vec<usize> = Vec::new();
    for _ in 0..4 {
        let mut cmd = std::process::Command::new(&exe);
        cmd.args(["gpu-probe", "--device", device]);
        for s in &skip {
            cmd.args(["--skip", &s.to_string()]);
        }
        let Ok(mut child) = cmd.stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::null()).spawn() else { return };
        let stdout = child.stdout.take().expect("piped");
        // A hung driver must not hold the benchmark forever: stopped after two minutes.
        let child = std::sync::Arc::new(std::sync::Mutex::new(child));
        let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (c2, d2) = (child.clone(), done.clone());
        std::thread::spawn(move || {
            for _ in 0..1200 {
                std::thread::sleep(Duration::from_millis(100));
                if d2.load(std::sync::atomic::Ordering::Relaxed) {
                    return;
                }
            }
            let _ = c2.lock().unwrap().kill();
        });
        let mut trying: Option<(usize, String)> = None;
        let mut found: Option<Probe> = None;
        for line in std::io::BufReader::new(stdout).lines().map_while(Result::ok) {
            if let Some(rest) = line.strip_prefix("trying ") {
                let (i, name) = rest.split_once(' ').unwrap_or((rest, ""));
                trying = i.parse().ok().map(|i| (i, name.to_string()));
                println!("measuring the GPU: {name}");
            } else if let Some(json) = line.strip_prefix("result ") {
                found = serde_json::from_str(json).ok();
            } else if line.starts_with("wrong ") || line.starts_with("unusable ") {
                println!("GPU not used: {}", line.split_once(' ').map(|x| x.1).unwrap_or(""));
            }
        }
        let status = child.lock().unwrap().wait();
        done.store(true, std::sync::atomic::Ordering::Relaxed);
        if let Some(p) = found {
            report.accel_mem_bw_gbps = Some(p.mem_bw_gbps);
            report.accel_tflops = Some(p.tflops);
            report.accel = Some(p.accel);
            return;
        }
        match (status, trying) {
            // The probe crashed (or hung and was stopped) on this GPU: skip it, try the next.
            (Ok(s), Some((i, name))) if !s.success() => {
                println!("GPU not used: measuring {name} crashed ({s}); trying the others");
                skip.push(i);
            }
            _ => return, // done: no (other) usable GPU
        }
    }
}
