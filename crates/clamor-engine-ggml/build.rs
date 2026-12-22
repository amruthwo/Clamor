//! Builds the vendored ggml with CMake and links it statically.
//! GPU backends are opt-in cargo features (cuda, vulkan, metal, hip, opencl).
use std::env;
use std::path::PathBuf;

fn on(feature: &str) -> bool {
    env::var(format!("CARGO_FEATURE_{}", feature.to_uppercase())).is_ok()
}

fn main() {
    let root = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("../../vendor/ggml");
    println!("cargo:rerun-if-changed={}", root.display());
    println!("cargo:rerun-if-changed=build.rs");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap();
    let mut cfg = cmake::Config::new(&root);
    cfg.define("BUILD_SHARED_LIBS", "OFF")
        .define("GGML_BUILD_TESTS", "OFF")
        .define("GGML_BUILD_EXAMPLES", "OFF")
        .define("GGML_OPENMP", "OFF")
        .define("CMAKE_POSITION_INDEPENDENT_CODE", "ON")
        .profile("Release");
    // Release means no C asserts. ggml leaves NDEBUG to CMake's release flags, which the cmake
    // crate replaces with its own on MSVC (dropping /DNDEBUG): Windows builds ran ggml's debug
    // asserts, and an infinity reaching RMS norm aborted the whole node ("Assertion failed:
    // scale > 0.0f") instead of failing one request. (GGML_ASSERT checks stay on everywhere.)
    cfg.cflag("-DNDEBUG").cxxflag("-DNDEBUG");

    // CPU instruction sets. With GGML_NATIVE off, ggml enables *no* SIMD extensions on x86 (no
    // AVX/AVX2/FMA), which is several times slower. CLAMOR_GGML_CPU picks a level:
    //   native        tune for this machine (don't copy the binary elsewhere)
    //   x86-64-v3     AVX2, FMA, F16C, BMI2: Intel Haswell (2013) / AMD Zen (2017) and newer
    //   generic       baseline only (SSE2 on x86, NEON on arm64: e.g. a Raspberry Pi 4)
    //   armv8.x-a...  passed to -march on arm64, e.g. armv8.2-a+dotprod+fp16
    // Default: x86-64-v3 on x86_64; armv8.2-a+dotprod+fp16 on arm64, as the releases are built (every
    // Apple Silicon Mac, phones of recent years, Raspberry Pi 5, ARM servers): ggml's fast quantized
    // kernels, and its repacked weights, need dot-product instructions (2.5x faster prompts on an
    // M1). Generic elsewhere. CLAMOR_GGML_NATIVE=1 still means native.
    println!("cargo:rerun-if-env-changed=CLAMOR_GGML_CPU");
    println!("cargo:rerun-if-env-changed=CLAMOR_GGML_NATIVE");
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let level = match (env::var("CLAMOR_GGML_CPU"), env::var("CLAMOR_GGML_NATIVE").as_deref()) {
        (Ok(l), _) => l,
        (Err(_), Ok("1")) => "native".to_string(),
        _ if arch == "x86_64" => "x86-64-v3".to_string(),
        _ if arch == "aarch64" => "armv8.2-a+dotprod+fp16".to_string(),
        _ => "generic".to_string(),
    };
    cfg.define("GGML_NATIVE", if level == "native" { "ON" } else { "OFF" });
    // Always set (empty unless chosen): CMake keeps a value from an earlier build in its cache, so
    // a "generic" build after an armv8.2-a one silently kept dot-product instructions.
    cfg.define("GGML_CPU_ARM_ARCH", if level.starts_with("armv") { level.as_str() } else { "" });
    match level.as_str() {
        "native" | "generic" => {}
        "x86-64-v3" if arch == "x86_64" => {
            for o in ["GGML_SSE42", "GGML_AVX", "GGML_AVX2", "GGML_FMA", "GGML_F16C", "GGML_BMI2"] {
                cfg.define(o, "ON");
            }
        }
        l if l.starts_with("armv") && arch == "aarch64" => {}
        l => panic!("CLAMOR_GGML_CPU={l} does not apply to target arch {arch}"),
    }

    let mut libs: Vec<&str> = vec!["ggml", "ggml-cpu", "ggml-base"];
    if on("cuda") {
        cfg.define("GGML_CUDA", "ON");
        libs.push("ggml-cuda");
    }
    if on("vulkan") {
        cfg.define("GGML_VULKAN", "ON");
        libs.push("ggml-vulkan");
    }
    if on("hip") {
        cfg.define("GGML_HIP", "ON");
        libs.push("ggml-hip");
    }
    if on("opencl") {
        cfg.define("GGML_OPENCL", "ON");
        libs.push("ggml-opencl");
    }
    // ggml turns its BLAS backend on by default for Apple targets (Accelerate). Decide explicitly so
    // the libraries we link always match what CMake built.
    if target_os == "macos" || target_os == "ios" {
        cfg.define("GGML_BLAS", "ON").define("GGML_BLAS_VENDOR", "Apple");
        libs.push("ggml-blas");
    } else {
        cfg.define("GGML_BLAS", "OFF");
    }
    if on("metal") {
        cfg.define("GGML_METAL", "ON").define("GGML_METAL_EMBED_LIBRARY", "ON");
        libs.push("ggml-metal");
    }

    if target_os == "android" {
        // cargo-ndk sets ANDROID_NDK_HOME; hand the toolchain file to CMake.
        if let Ok(ndk) = env::var("ANDROID_NDK_HOME").or_else(|_| env::var("ANDROID_NDK_ROOT")) {
            cfg.define("CMAKE_TOOLCHAIN_FILE", format!("{ndk}/build/cmake/android.toolchain.cmake"));
            cfg.define("ANDROID_ABI", "arm64-v8a").define("ANDROID_PLATFORM", "android-28");
        }
    }

    // Windows: ggml's Vulkan backend builds a helper (the shader generator) as its own CMake
    // project deep inside the build folder, and Visual Studio's build tools fail on paths over
    // 260 characters (FTK1011). CLAMOR_SHORT_BUILD_DIR (set in CI) moves CMake's work to a short
    // folder, one per OUT_DIR so targets and profiles never share one.
    println!("cargo:rerun-if-env-changed=CLAMOR_SHORT_BUILD_DIR");
    if let Ok(short) = env::var("CLAMOR_SHORT_BUILD_DIR") {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        env::var("OUT_DIR").unwrap_or_default().hash(&mut h);
        cfg.out_dir(PathBuf::from(short).join(format!("{:08x}", h.finish() as u32)));
    }
    let dst = cfg.build();
    for sub in ["lib", "lib64"] {
        println!("cargo:rustc-link-search=native={}", dst.join(sub).display());
    }
    for l in &libs {
        println!("cargo:rustc-link-lib=static={l}");
    }

    match target_os.as_str() {
        "macos" | "ios" => {
            println!("cargo:rustc-link-lib=c++");
            // ggml's Objective-C checks the OS version (@available), which needs
            // ___isPlatformVersionAtLeast from clang's runtime library. Rust does not link it,
            // and the check is only compiled out when building for the current macOS release.
            if let Ok(out) = std::process::Command::new("clang").arg("--print-runtime-dir").output() {
                let dir = String::from_utf8_lossy(&out.stdout).trim().to_string();
                let lib = if target_os == "ios" { "clang_rt.ios" } else { "clang_rt.osx" };
                if std::path::Path::new(&dir).join(format!("lib{lib}.a")).exists() {
                    println!("cargo:rustc-link-search=native={dir}");
                    println!("cargo:rustc-link-lib=static={lib}");
                }
            }
            println!("cargo:rustc-link-lib=framework=Accelerate");
            if on("metal") {
                for f in ["Foundation", "Metal", "MetalKit"] {
                    println!("cargo:rustc-link-lib=framework={f}");
                }
            }
        }
        // ggml-cpu reads CPU info from the registry (RegOpenKeyExA etc.).
        "windows" => {
            println!("cargo:rustc-link-lib=advapi32");
            if on("vulkan") {
                // The Vulkan SDK's import library; vulkan-1.dll itself ships next to the .exe.
                if let Ok(sdk) = env::var("VULKAN_SDK") {
                    println!("cargo:rustc-link-search=native={sdk}/Lib");
                }
                println!("cargo:rustc-link-lib=vulkan-1");
            }
        }
        "android" => {
            println!("cargo:rustc-link-lib=c++_shared");
            println!("cargo:rustc-link-lib=log");
            if on("vulkan") {
                println!("cargo:rustc-link-lib=vulkan");
            }
        }
        _ => {
            println!("cargo:rustc-link-lib=stdc++");
            println!("cargo:rustc-link-lib=pthread");
            println!("cargo:rustc-link-lib=m");
            println!("cargo:rustc-link-lib=dl");
            if on("vulkan") {
                println!("cargo:rustc-link-lib=vulkan");
            }
        }
    }
}
