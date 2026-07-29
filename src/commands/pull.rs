use anyhow::{bail, Result};
use colored::Colorize;
use indicatif::{ProgressBar, ProgressStyle};
use reqwest::blocking::Client;
use std::fs;
use std::io::Write;
use std::path::Path;
use crate::config;

pub fn run(model: &str, override_url: Option<&str>) {
    println!("{}", "\n  voidkitty-llm — pull".cyan().bold());
    println!("{}", "  ───────────────────────────".dimmed());

    let cfg = config::load();
    let models_dir = cfg.models_dir.unwrap_or_else(|| "models".to_string());

    let (url, filename) = match override_url {
        Some(u) => {
            let fname = u.split('/').last().unwrap_or("model.gguf").to_string();
            (u.to_string(), fname)
        }
        None => match resolve_hf_url(model) {
            Ok(pair) => pair,
            Err(e) => {
                eprintln!("  {} {}", "error:".red().bold(), e);
                eprintln!(
                    "  {}",
                    "Format: owner/repo/filename.gguf  OR use --url <direct-url>".dimmed()
                );
                std::process::exit(1);
            }
        },
    };

    println!("  {} {}", "url:".dimmed(), url.dimmed());
    println!("  {} {}\n", "dest:".dimmed(), format!("{}/{}", models_dir, filename).white().bold());

    if let Err(e) = download(&url, &models_dir, &filename) {
        eprintln!("  {} {}", "error:".red().bold(), e);
        std::process::exit(1);
    }

    println!(
        "\n  {} Downloaded to {}/{}",
        "✓".green().bold(),
        models_dir,
        filename.white().bold()
    );
    println!(
        "  {}",
        format!("Run: voidkitty-llm chat --model {}", filename).dimmed()
    );
    println!();
}

/// Parse `owner/repo/filename.gguf` into a Hugging Face download URL
fn resolve_hf_url(model: &str) -> Result<(String, String)> {
    let parts: Vec<&str> = model.splitn(3, '/').collect();
    if parts.len() != 3 {
        bail!("Expected format: owner/repo/filename.gguf");
    }
    let (owner, repo, filename) = (parts[0], parts[1], parts[2]);
    let url = format!(
        "https://huggingface.co/{}/{}/resolve/main/{}",
        owner, repo, filename
    );
    Ok((url, filename.to_string()))
}

fn download(url: &str, dest_dir: &str, filename: &str) -> Result<()> {
    fs::create_dir_all(dest_dir)
        .map_err(|e| anyhow::anyhow!("Cannot create models dir: {}", e))?;

    let dest_path = Path::new(dest_dir).join(filename);

    let client = Client::builder()
        .user_agent("voidkitty-llm/0.3")
        .build()?;

    let mut response = client.get(url).send()?;

    if !response.status().is_success() {
        bail!("HTTP {} — {}", response.status(), url);
    }

    let total = response.content_length().unwrap_or(0);

    let pb = ProgressBar::new(total);
    pb.set_style(
        ProgressStyle::with_template(
            "  {bar:40.cyan/blue}  {bytes}/{total_bytes}  {bytes_per_sec}  ETA {eta}"
        )
        .unwrap()
        .progress_chars("██░"),
    );

    let mut file = fs::File::create(&dest_path)
        .map_err(|e| anyhow::anyhow!("Cannot create file {}: {}", dest_path.display(), e))?;

    let mut downloaded: u64 = 0;
    let mut buf = vec![0u8; 8192];

    loop {
        use std::io::Read;
        let n = response.read(&mut buf)?;
        if n == 0 { break; }
        file.write_all(&buf[..n])?;
        downloaded += n as u64;
        pb.set_position(downloaded);
    }

    pb.finish_and_clear();
    Ok(())
}
