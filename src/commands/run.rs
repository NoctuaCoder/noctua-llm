use crate::config;
use crate::gpu;
use colored::Colorize;
use std::path::Path;
use std::process::{Command, Stdio};

pub fn run(model: &str, prompt: &str, ctx_size: u32, threads: u32, gpu_layers: i32) {
    let cfg = config::load();
    let models_dir = cfg.models_dir.unwrap_or_else(|| "models".to_string());
    let model_path = Path::new(&models_dir).join(model);

    if !model_path.exists() {
        eprintln!(
            "  {} Model not found: {}",
            "error:".red().bold(),
            model_path.display().to_string().yellow()
        );
        std::process::exit(1);
    }

    let llama_bin = resolve_llama_bin(&cfg.llama_path);
    let layers = gpu::resolve_gpu_layers(gpu_layers, &llama_bin);
    let backend = gpu::detect_backend(&llama_bin);

    println!("{}", "\n  noctua-llm — running inference".cyan().bold());
    println!("{}", "  ───────────────────────────────────".dimmed());
    println!("  {} {}", "model:  ".dimmed(), model.white().bold());
    println!(
        "  {} {}",
        "gpu:    ".dimmed(),
        gpu::backend_label(backend).yellow()
    );
    println!("  {} {}", "layers: ".dimmed(), layers.to_string().yellow());
    println!("  {} {}\n", "prompt: ".dimmed(), prompt.white().italic());

    let status = Command::new(&llama_bin)
        .args([
            "-m",
            model_path.to_str().unwrap(),
            "-p",
            prompt,
            "--ctx-size",
            &ctx_size.to_string(),
            "--threads",
            &threads.to_string(),
            "-n",
            "512",
            "--n-gpu-layers",
            &layers.to_string(),
            "--color",
        ])
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status();

    match status {
        Ok(s) if s.success() => println!("\n  {} inference complete.", "✓".green().bold()),
        Ok(s) => {
            eprintln!(
                "  {} exit code: {}",
                "error:".red().bold(),
                s.code().unwrap_or(-1)
            );
            std::process::exit(1);
        }
        Err(e) => {
            eprintln!("  {} {}", "error:".red().bold(), e);
            std::process::exit(1);
        }
    }
}

pub fn resolve_llama_bin(configured: &Option<String>) -> String {
    if let Some(p) = configured {
        if !p.is_empty() {
            return p.clone();
        }
    }
    for bin in ["llama-cli", "llama", "main"] {
        if Command::new("which")
            .arg(bin)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
        {
            return bin.to_string();
        }
    }
    "llama-cli".to_string()
}
