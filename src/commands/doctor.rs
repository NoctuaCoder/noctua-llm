use colored::*;
use serde::Serialize;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use crate::config;
use crate::gpu;

#[derive(Debug, Serialize)]
struct DoctorReport {
    version: String,
    llama_cli: BinaryStatus,
    llama_server: BinaryStatus,
    gpu_backend: String,
    config_path: String,
    config_exists: bool,
    models_dir: String,
    models_dir_exists: bool,
    gguf_count: usize,
    gguf_total_bytes: u64,
    ready: bool,
}

#[derive(Debug, Serialize)]
struct BinaryStatus {
    name: String,
    found: bool,
    version: Option<String>,
}

fn probe_binary(bin: &str) -> BinaryStatus {
    let output = Command::new(bin)
        .arg("--version")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output();

    match output {
        Ok(o) => {
            let combined = format!(
                "{}{}",
                String::from_utf8_lossy(&o.stdout),
                String::from_utf8_lossy(&o.stderr)
            );
            let first_line = combined
                .lines()
                .map(str::trim)
                .find(|l| !l.is_empty())
                .map(ToOwned::to_owned);
            BinaryStatus {
                name: bin.to_string(),
                found: true,
                version: first_line,
            }
        }
        Err(_) => BinaryStatus {
            name: bin.to_string(),
            found: false,
            version: None,
        },
    }
}

fn scan_models_dir(dir: &Path) -> (bool, usize, u64) {
    if !dir.exists() || !dir.is_dir() {
        return (false, 0, 0);
    }
    let mut count = 0usize;
    let mut total_bytes = 0u64;
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            let is_gguf = path
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("gguf"))
                .unwrap_or(false);
            if is_gguf {
                count += 1;
                if let Ok(meta) = entry.metadata() {
                    total_bytes += meta.len();
                }
            }
        }
    }
    (true, count, total_bytes)
}

fn format_bytes(bytes: u64) -> String {
    const GB: f64 = 1_073_741_824.0;
    const MB: f64 = 1_048_576.0;
    if bytes as f64 >= GB {
        format!("{:.2} GB", bytes as f64 / GB)
    } else if bytes as f64 >= MB {
        format!("{:.1} MB", bytes as f64 / MB)
    } else {
        format!("{} B", bytes)
    }
}

pub fn run(as_json: bool) {
    let cfg = config::load();
    let llama_cli_bin = cfg
        .llama_path
        .clone()
        .unwrap_or_else(|| "llama-cli".to_string());
    let llama_server_bin = if let Some(ref p) = cfg.llama_path {
        let p = PathBuf::from(p);
        p.parent()
            .map(|dir| dir.join("llama-server").to_string_lossy().to_string())
            .unwrap_or_else(|| "llama-server".to_string())
    } else {
        "llama-server".to_string()
    };

    let cli_status = probe_binary(&llama_cli_bin);
    let server_status = probe_binary(&llama_server_bin);
    let backend = if cli_status.found {
        gpu::detect_backend(&llama_cli_bin)
    } else {
        gpu::GpuBackend::None
    };

    let cfg_path = config::config_path();
    let models_dir = PathBuf::from(cfg.models_dir.unwrap_or_else(|| "models".to_string()));
    let (models_dir_exists, gguf_count, gguf_total_bytes) = scan_models_dir(&models_dir);

    let ready = cli_status.found && server_status.found;

    let report = DoctorReport {
        version: env!("CARGO_PKG_VERSION").to_string(),
        llama_cli: cli_status,
        llama_server: server_status,
        gpu_backend: gpu::backend_label(backend).to_string(),
        config_path: cfg_path.display().to_string(),
        config_exists: cfg_path.exists(),
        models_dir: models_dir.display().to_string(),
        models_dir_exists,
        gguf_count,
        gguf_total_bytes,
        ready,
    };

    if as_json {
        if let Ok(out) = serde_json::to_string_pretty(&report) {
            println!("{}", out);
        }
        return;
    }

    println!(
        "{}",
        format!("noctua-llm doctor (v{})", report.version)
            .bold()
            .cyan()
    );
    println!("{}", "─".repeat(48).dimmed());

    let ok = "✓".green().bold();
    let miss = "✗".red().bold();
    let info = "•".yellow().bold();

    if report.llama_cli.found {
        let v = report.llama_cli.version.as_deref().unwrap_or("detected");
        println!("{} llama-cli     : {} ({})", ok, report.llama_cli.name, v);
    } else {
        println!(
            "{} llama-cli     : not found ({})",
            miss, report.llama_cli.name
        );
    }

    if report.llama_server.found {
        let v = report.llama_server.version.as_deref().unwrap_or("detected");
        println!(
            "{} llama-server  : {} ({})",
            ok, report.llama_server.name, v
        );
    } else {
        println!(
            "{} llama-server  : not found ({})",
            miss, report.llama_server.name
        );
    }

    println!("{} GPU backend   : {}", info, report.gpu_backend);
    println!(
        "{} Config file   : {} ({})",
        info,
        report.config_path,
        if report.config_exists {
            "present"
        } else {
            "using defaults"
        }
    );
    println!(
        "{} Models dir    : {} ({} GGUF, {})",
        info,
        report.models_dir,
        report.gguf_count,
        format_bytes(report.gguf_total_bytes)
    );

    println!("{}", "─".repeat(48).dimmed());
    if report.ready {
        println!(
            "{}",
            "Environment is ready for local inference.".green().bold()
        );
    } else {
        println!(
            "{}",
            "Install llama.cpp (llama-cli + llama-server) or set `noctua-llm config --llama-path <path>`."
                .yellow()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_format_bytes() {
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(5 * 1_048_576), "5.0 MB");
        assert_eq!(format_bytes(2 * 1_073_741_824), "2.00 GB");
    }

    #[test]
    fn test_scan_missing_dir() {
        let (exists, count, total) = scan_models_dir(Path::new("/nonexistent_noctua_dir_12345"));
        assert!(!exists);
        assert_eq!(count, 0);
        assert_eq!(total, 0);
    }
}
