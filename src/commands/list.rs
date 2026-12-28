use crate::config;
use colored::Colorize;
use std::fs;
use std::path::Path;

pub fn run() {
    let cfg = config::load();
    let models_dir = cfg.models_dir.unwrap_or_else(|| "models".to_string());
    let models_path = Path::new(&models_dir);

    println!("{}", "\n  noctua-llm — available models".cyan().bold());
    println!("{}", "  ─────────────────────────────────".dimmed());

    if !models_path.exists() {
        println!(
            "  {} No models directory found at: {}",
            "!".yellow(),
            models_dir.yellow()
        );
        println!(
            "  {}",
            "Tip: run `noctua-llm pull owner/repo/model.gguf` to download a model.".dimmed()
        );
        return;
    }

    let entries = match fs::read_dir(models_path) {
        Ok(e) => e,
        Err(err) => {
            eprintln!("  {} Failed to read models dir: {}", "error:".red(), err);
            return;
        }
    };

    let mut count = 0;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("gguf") {
            let name = path.file_name().unwrap().to_string_lossy();
            let size = fs::metadata(&path)
                .map(|m| format_size(m.len()))
                .unwrap_or_else(|_| "?".to_string());
            println!(
                "  {} {}  {}",
                "▸".green(),
                name.white().bold(),
                size.dimmed()
            );
            count += 1;
        }
    }

    if count == 0 {
        println!("  {} No .gguf models found.", "!".yellow());
        println!(
            "  {}",
            "Tip: run `noctua-llm pull owner/repo/model.gguf`".dimmed()
        );
    } else {
        println!(
            "\n  {} model(s) found in {}\n",
            count.to_string().green(),
            models_dir.dimmed()
        );
    }
}

fn format_size(bytes: u64) -> String {
    const GB: u64 = 1_073_741_824;
    const MB: u64 = 1_048_576;
    if bytes >= GB {
        format!("{:.1} GB", bytes as f64 / GB as f64)
    } else if bytes >= MB {
        format!("{:.0} MB", bytes as f64 / MB as f64)
    } else {
        format!("{} B", bytes)
    }
}
