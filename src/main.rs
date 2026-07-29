use clap::{Parser, Subcommand};
use anyhow::{Context, Result};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

/// voidkitty-llm — lightweight local LLM runtime manager
#[derive(Parser)]
#[command(name = "voidkitty-llm", version, about, long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// List all locally available GGUF models
    List,

    /// Run a model with a prompt
    Run {
        /// Model filename (e.g. mistral-7b.gguf)
        model: String,

        /// Prompt to send to the model
        #[arg(short, long)]
        prompt: String,

        /// Maximum number of tokens to generate
        #[arg(short = 'n', long, default_value_t = 256)]
        max_tokens: u32,
    },

    /// Pull / register a model path into the models directory
    Pull {
        /// Full path to the .gguf file you want to register
        path: String,
    },
}

/// Returns the `models/` directory, creating it if needed.
fn models_dir() -> Result<PathBuf> {
    // Look for the dir relative to the current working directory.
    // In development: project root / models
    let dir = Path::new("models").to_path_buf();
    if !dir.exists() {
        fs::create_dir_all(&dir)
            .context("Failed to create models/ directory")?;
    }
    Ok(dir)
}

/// Returns all .gguf files found inside `models/`.
fn list_models(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut models = Vec::new();
    for entry in fs::read_dir(dir).context("Cannot read models/ directory")? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("gguf") {
            models.push(path);
        }
    }
    models.sort();
    Ok(models)
}

/// Searches common locations for the `llama-cli` binary.
fn find_llama_cli() -> Option<PathBuf> {
    // 1. Honour an explicit env-var override
    if let Ok(p) = std::env::var("LLAMA_CLI_PATH") {
        let path = PathBuf::from(p);
        if path.exists() {
            return Some(path);
        }
    }

    // 2. Try well-known paths
    let candidates = [
        "/usr/local/bin/llama-cli",
        "/usr/bin/llama-cli",
        "./llama.cpp/build/bin/llama-cli",
        "./llama-cli",
    ];
    for c in candidates {
        let p = PathBuf::from(c);
        if p.exists() {
            return Some(p);
        }
    }

    // 3. Fall back to PATH lookup via `which`
    if let Ok(output) = Command::new("which").arg("llama-cli").output() {
        if output.status.success() {
            let s = String::from_utf8_lossy(&output.stdout).trim().to_string();
            if !s.is_empty() {
                return Some(PathBuf::from(s));
            }
        }
    }

    None
}

fn cmd_list() -> Result<()> {
    let dir = models_dir()?;
    let models = list_models(&dir)?;

    if models.is_empty() {
        println!("No models found in {}.", dir.display());
        println!("Use `voidkitty-llm pull <path>` to register a model.");
    } else {
        println!("Available models ({}):", models.len());
        for m in &models {
            println!("  {}", m.file_name().unwrap_or_default().to_string_lossy());
        }
    }
    Ok(())
}

fn cmd_run(model: &str, prompt: &str, max_tokens: u32) -> Result<()> {
    let dir = models_dir()?;
    let model_path = dir.join(model);

    if !model_path.exists() {
        anyhow::bail!(
            "Model '{}' not found in {}. Run `voidkitty-llm list` to see available models.",
            model,
            dir.display()
        );
    }

    let llama_cli = find_llama_cli().context(
        "llama-cli not found. Install llama.cpp or set the LLAMA_CLI_PATH env variable.",
    )?;

    println!("Running '{}' with llama-cli...", model);
    println!("Prompt: {}\n", prompt);

    let status = Command::new(&llama_cli)
        .args([
            "-m",
            model_path.to_str().unwrap(),
            "-p",
            prompt,
            "-n",
            &max_tokens.to_string(),
            "--log-disable",
        ])
        .status()
        .with_context(|| format!("Failed to execute llama-cli at {}", llama_cli.display()))?;

    if !status.success() {
        anyhow::bail!("llama-cli exited with status: {}", status);
    }
    Ok(())
}

fn cmd_pull(src_path: &str) -> Result<()> {
    let src = PathBuf::from(src_path);

    if !src.exists() {
        anyhow::bail!("File not found: {}", src.display());
    }
    if src.extension().and_then(|e| e.to_str()) != Some("gguf") {
        anyhow::bail!("Expected a .gguf file, got: {}", src.display());
    }

    let dir = models_dir()?;
    let file_name = src.file_name().context("Invalid filename")?;
    let dest = dir.join(file_name);

    if dest.exists() {
        println!("Model '{}' is already registered.", file_name.to_string_lossy());
        return Ok(());
    }

    // Create a symlink so we don't copy potentially large files.
    #[cfg(unix)]
    std::os::unix::fs::symlink(&src, &dest)
        .with_context(|| format!("Failed to symlink {} -> {}", src.display(), dest.display()))?;

    #[cfg(not(unix))]
    fs::copy(&src, &dest)
        .with_context(|| format!("Failed to copy {} -> {}", src.display(), dest.display()))?;

    println!(
        "Registered '{}' in {}.",
        file_name.to_string_lossy(),
        dir.display()
    );
    Ok(())
}

fn main() {
    let cli = Cli::parse();

    let result = match cli.command {
        Commands::List => cmd_list(),
        Commands::Run { model, prompt, max_tokens } => cmd_run(&model, &prompt, max_tokens),
        Commands::Pull { path } => cmd_pull(&path),
    };

    if let Err(e) = result {
        eprintln!("error: {e:#}");
        std::process::exit(1);
    }
}
