//! GPU auto-detection for llama.cpp --n-gpu-layers
//!
//! Returns the recommended number of GPU layers to offload.
//! -1 means "auto": we probe the system and return a sensible default.

use std::process::{Command, Stdio};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuBackend {
    Cuda,
    Metal,   // macOS
    Vulkan,
    None,
}

pub fn detect_backend() -> GpuBackend {
    // macOS: Metal is always available on Apple Silicon / recent AMD GPUs
    #[cfg(target_os = "macos")]
    {
        return GpuBackend::Metal;
    }

    // Linux / Windows: try nvidia-smi first, then vulkaninfo
    if has_nvidia_gpu() {
        return GpuBackend::Cuda;
    }
    if has_vulkan() {
        return GpuBackend::Vulkan;
    }

    GpuBackend::None
}

/// Resolve `--n-gpu-layers` value.
/// * `requested == -1`  → auto-detect: full offload if GPU found, 0 otherwise
/// * `requested >= 0`   → honour as-is
pub fn resolve_gpu_layers(requested: i32) -> i32 {
    if requested >= 0 {
        return requested;
    }
    match detect_backend() {
        GpuBackend::None => 0,
        // 999 is the llama.cpp convention for "offload all layers"
        _ => 999,
    }
}

pub fn backend_label(backend: GpuBackend) -> &'static str {
    match backend {
        GpuBackend::Cuda   => "CUDA (NVIDIA)",
        GpuBackend::Metal  => "Metal (Apple)",
        GpuBackend::Vulkan => "Vulkan",
        GpuBackend::None   => "CPU only",
    }
}

// ── probes ───────────────────────────────────────────────────────────────────

fn has_nvidia_gpu() -> bool {
    Command::new("nvidia-smi")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn has_vulkan() -> bool {
    // Try vulkaninfo; if not installed try checking /dev/dri on Linux
    if Command::new("vulkaninfo")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
    {
        return true;
    }
    #[cfg(target_os = "linux")]
    {
        return std::path::Path::new("/dev/dri").exists();
    }
    false
}
