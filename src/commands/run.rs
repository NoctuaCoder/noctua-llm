use colored::Colorize;
use std::path::Path;
use std::process::{Command, Stdio};

pub fn run(model: &str, prompt: &str, ctx_size: u32, threads: u32) {
    let model_path = Path::new("models").join(model);

    // Validate model file exists
    if !model_path.exists() {
        eprintln!(
            "  {} Model not found: {}",
            "error:".red().bold(),
            model_path.display().to_string().yellow()
        );
        eprintln!(
            "  {}",
            "Tip: run `voidkitty-llm list` to see available models.".dimmed()
        );
        std::process::exit(1);
    }

    // Find llama-cli in PATH
    let llama_bin = find_llama_cli();

    println!("{}", "\n  voidkitty-llm — running inference".cyan().bold());
    println!("{}", "  ───────────────────────────────────".dimmed());
    println!("  {} {}", "model:".dimmed(), model.white().bold());
    println!("  {} {}", "ctx:".dimmed(), ctx_size.to_string().white());
    println!("  {} {}", "threads:".dimmed(), threads.to_string().white());
    println!("  {} {}\n", "prompt:".dimmed(), prompt.white().italic());

    let status = Command::new(&llama_bin)
        .args([
            "-m", model_path.to_str().unwrap(),
            "-p", prompt,
            "--ctx-size", &ctx_size.to_string(),
            "--threads", &threads.to_string(),
            "-n", "512",
            "--color",
        ])
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status();

    match status {
        Ok(s) if s.success() => {
            println!("\n  {} inference complete.", "✓".green().bold());
        }
        Ok(s) => {
            eprintln!(
                "  {} llama-cli exited with code: {}",
                "error:".red().bold(),
                s.code().unwrap_or(-1)
            );
            std::process::exit(1);
        }
        Err(e) => {
            eprintln!(
                "  {} Failed to run `{}`: {}",
                "error:".red().bold(),
                llama_bin,
                e
            );
            eprintln!(
                "  {}",
                "Make sure llama.cpp is installed and llama-cli is in your PATH.".dimmed()
            );
            std::process::exit(1);
        }
    }
}

fn find_llama_cli() -> String {
    // Try common binary names for llama.cpp
    let candidates = ["llama-cli", "llama", "main"];

    for bin in candidates {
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

    // Default fallback — will error naturally if not found
    "llama-cli".to_string()
}
