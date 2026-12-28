//! GPU detection for --n-gpu-layers.
//! Conservative: we only claim GPU support when we can confirm the
//! llama-cli binary was actually compiled with that backend.

use std::process::{Command, Stdio};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub enum GpuBackend {
    Cuda,
    Metal,
    Vulkan,
    None,
}

/// Detect which GPU backend the *running* llama-cli supports.
/// Falls back to None if uncertain.
pub fn detect_backend(llama_bin: &str) -> GpuBackend {
    // Ask llama-cli to print its build info; look for backend tags.
    let help = run_help(llama_bin);

    #[cfg(target_os = "macos")]
    if help.contains("Metal") || help.contains("metal") {
        return GpuBackend::Metal;
    }

    if help.contains("CUDA") || help.contains("cuda") || has_nvidia_smi() {
        // Only claim CUDA if the binary knows about it
        if help.contains("CUDA") || help.contains("cuda") {
            return GpuBackend::Cuda;
        }
    }

    if help.contains("Vulkan") || help.contains("vulkan") {
        return GpuBackend::Vulkan;
    }

    GpuBackend::None
}

/// Resolve --n-gpu-layers value.
/// -1 = auto (full offload if GPU found), >=0 = honour as-is.
pub fn resolve_gpu_layers(requested: i32, llama_bin: &str) -> i32 {
    if requested >= 0 {
        return requested;
    }
    match detect_backend(llama_bin) {
        GpuBackend::None => 0,
        _ => 999,
    }
}

pub fn backend_label(b: GpuBackend) -> &'static str {
    match b {
        GpuBackend::Cuda => "CUDA (NVIDIA)",
        GpuBackend::Metal => "Metal (Apple)",
        GpuBackend::Vulkan => "Vulkan",
        GpuBackend::None => "CPU only",
    }
}

// ─ internal helpers ───────────────────────────────────────────────────────────

fn run_help(bin: &str) -> String {
    // `llama-cli --help` prints build flags including CUDA/Metal/Vulkan
    Command::new(bin)
        .arg("--help")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map(|o| {
            let mut s = String::from_utf8_lossy(&o.stdout).to_string();
            s.push_str(&String::from_utf8_lossy(&o.stderr));
            s
        })
        .unwrap_or_default()
}

fn has_nvidia_smi() -> bool {
    Command::new("nvidia-smi")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}
