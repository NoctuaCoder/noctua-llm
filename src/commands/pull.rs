//! `noctua-llm pull` — download GGUF models from Hugging Face.
//!
//! Supported input formats:
//!   owner/repo                         → auto-selects best Q4_K_M (or largest quant)
//!   owner/repo/filename.gguf           → downloads that exact file
//!   owner/repo --quant Q5_K_M          → picks the best match for that quant tag
//!   --url <direct-url>                 → raw HTTP/HTTPS download
//!
//! Features:
//!   • Queries the Hugging Face Hub API to list .gguf files in the repo
//!   • Picks the best quantisation automatically when no filename is given
//!   • Resumes interrupted downloads with HTTP Range requests
//!   • Skips files that are already fully downloaded

use crate::config;
use anyhow::{bail, Context, Result};
use colored::Colorize;
use indicatif::{ProgressBar, ProgressStyle};
use reqwest::blocking::Client;
use serde::Deserialize;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

// ─────────────────────────────────────────────────────────────────────

/// Quantisation preference order — tried left-to-right when no --quant given.
const QUANT_PREFERENCE: &[&str] = &[
    "Q4_K_M", "Q4_K_S", "Q5_K_M", "Q5_K_S", "Q3_K_M", "Q6_K", "Q8_0", "Q2_K",
];

#[derive(Deserialize)]
struct HfFile {
    #[serde(rename = "rfilename")]
    name: String,
    size: Option<u64>,
}

#[derive(Deserialize)]
struct HfRepoInfo {
    siblings: Vec<HfFile>,
}

// ─────────────────────────────────────────────────────────────────────

pub fn run(model: &str, override_url: Option<&str>, quant_filter: Option<&str>) {
    println!("{}", "\n  noctua-llm — pull".cyan().bold());
    println!("{}", "  ───────────────────────────".dimmed());

    let cfg = config::load();
    let models_dir = cfg.models_dir.unwrap_or_else(|| "models".to_string());

    let (url, filename) = match override_url {
        Some(u) => {
            let fname = u.split('/').next_back().unwrap_or("model.gguf").to_string();
            (u.to_string(), fname)
        }
        None => match resolve(model, quant_filter) {
            Ok(pair) => pair,
            Err(e) => {
                eprintln!("  {} {}", "error:".red().bold(), e);
                eprintln!(
                    "  {}",
                    "Formats: owner/repo  |  owner/repo/file.gguf  |  --url <url>".dimmed()
                );
                std::process::exit(1);
            }
        },
    };

    let dest_path = Path::new(&models_dir).join(&filename);

    println!("  {}  {}", "model:".dimmed(), filename.white().bold());
    println!(
        "  {}  {}",
        "dest: ".dimmed(),
        dest_path.display().to_string().white()
    );
    println!("  {}  {}\n", "url:  ".dimmed(), url.dimmed());

    // Skip if already fully downloaded
    if dest_path.exists() {
        if let Ok(remote_size) = check_remote_size(&url) {
            let local_size = fs::metadata(&dest_path).map(|m| m.len()).unwrap_or(0);
            if local_size == remote_size {
                println!(
                    "  {} Already downloaded ({}).",
                    "✔".green().bold(),
                    human_size(local_size).cyan()
                );
                println!(
                    "  {}",
                    format!("Run: noctua-llm run --model {}", filename).dimmed()
                );
                return;
            }
            if local_size > 0 {
                println!(
                    "  {} Resuming from {} / {}",
                    "↺".yellow(),
                    human_size(local_size).yellow(),
                    human_size(remote_size).white()
                );
            }
        }
    }

    if let Err(e) = download(&url, &models_dir, &filename) {
        eprintln!("  {} {}", "error:".red().bold(), e);
        std::process::exit(1);
    }

    println!(
        "\n  {} {}",
        "✔ Done!".green().bold(),
        dest_path.display().to_string().white()
    );
    println!(
        "  {}",
        format!("Run: noctua-llm run --model {}", filename).dimmed()
    );
    println!();
}

// ── URL resolution ────────────────────────────────────────────────────────────

/// Resolves `model` argument into (download_url, filename).
/// Accepts:
///   owner/repo/file.gguf  → direct
///   owner/repo            → queries HF API, picks best quant
fn resolve(model: &str, quant_filter: Option<&str>) -> Result<(String, String)> {
    let parts: Vec<&str> = model.splitn(3, '/').collect();
    match parts.len() {
        3 => {
            // Explicit filename
            let (owner, repo, filename) = (parts[0], parts[1], parts[2]);
            let url = hf_resolve_url(owner, repo, filename);
            Ok((url, filename.to_string()))
        }
        2 => {
            // Auto-select best GGUF from the repo
            let (owner, repo) = (parts[0], parts[1]);
            let filename = pick_best_gguf(owner, repo, quant_filter)
                .with_context(|| format!("Could not find a suitable GGUF in {}/{}", owner, repo))?;
            let url = hf_resolve_url(owner, repo, &filename);
            Ok((url, filename))
        }
        _ => bail!("Expected owner/repo or owner/repo/filename.gguf"),
    }
}

fn hf_resolve_url(owner: &str, repo: &str, filename: &str) -> String {
    format!(
        "https://huggingface.co/{}/{}/resolve/main/{}",
        owner, repo, filename
    )
}

/// Queries the HF Hub API and picks the best matching GGUF file.
fn pick_best_gguf(owner: &str, repo: &str, quant_filter: Option<&str>) -> Result<String> {
    let api_url = format!("https://huggingface.co/api/models/{}/{}", owner, repo);

    let client = http_client();
    let info: HfRepoInfo = client
        .get(&api_url)
        .send()
        .with_context(|| format!("Cannot reach Hugging Face API for {}/{}", owner, repo))?
        .json()
        .with_context(|| "Failed to parse Hugging Face API response")?;

    let ggufs: Vec<&HfFile> = info
        .siblings
        .iter()
        .filter(|f| f.name.ends_with(".gguf"))
        .collect();

    if ggufs.is_empty() {
        bail!("No .gguf files found in {}/{}", owner, repo);
    }

    // Print all available files
    println!("  {}  {}/{}", "repo:".dimmed(), owner, repo);
    println!("  {}", "Available GGUF files:".dimmed());
    for f in &ggufs {
        let size_str = f.size.map(human_size).unwrap_or_else(|| "?".to_string());
        println!(
            "    {} {}  {}",
            "▸".cyan(),
            f.name.white(),
            size_str.dimmed()
        );
    }
    println!();

    // If a quant filter is given, match on it
    if let Some(q) = quant_filter {
        let q_upper = q.to_uppercase();
        if let Some(f) = ggufs
            .iter()
            .find(|f| f.name.to_uppercase().contains(&q_upper))
        {
            println!(
                "  {} Matched quant filter: {}",
                "✔".green(),
                f.name.white().bold()
            );
            return Ok(f.name.clone());
        }
        bail!("No GGUF matching quant '{}' found in {}/{}", q, owner, repo);
    }

    // Auto-pick by preference order
    for preferred in QUANT_PREFERENCE {
        if let Some(f) = ggufs
            .iter()
            .find(|f| f.name.to_uppercase().contains(preferred))
        {
            println!("  {} Auto-selected: {}", "✔".green(), f.name.white().bold());
            return Ok(f.name.clone());
        }
    }

    // Fallback: largest file
    let best = ggufs.iter().max_by_key(|f| f.size.unwrap_or(0)).unwrap();
    println!(
        "  {} Fallback (largest): {}",
        "▸".yellow(),
        best.name.white().bold()
    );
    Ok(best.name.clone())
}

// ── Download with resume ────────────────────────────────────────────────────────

fn download(url: &str, dest_dir: &str, filename: &str) -> Result<()> {
    fs::create_dir_all(dest_dir)
        .with_context(|| format!("Cannot create models dir: {}", dest_dir))?;

    let dest_path = Path::new(dest_dir).join(filename);

    // Check how much we already have (for resume)
    let already = if dest_path.exists() {
        fs::metadata(&dest_path).map(|m| m.len()).unwrap_or(0)
    } else {
        0
    };

    let client = http_client();

    // Build request — add Range header if resuming
    let req = if already > 0 {
        client
            .get(url)
            .header("Range", format!("bytes={}-", already))
    } else {
        client.get(url)
    };

    let mut response = req
        .send()
        .with_context(|| format!("HTTP request failed: {}", url))?;

    let status = response.status();
    // 200 = full download, 206 = partial (resume), anything else = error
    if !status.is_success() {
        bail!("HTTP {} — {}", status, url);
    }

    // If server ignored our Range header (returned 200 instead of 206),
    // restart from zero to avoid corruption.
    let resume = status.as_u16() == 206;
    let offset = if resume { already } else { 0 };

    let content_length = response.content_length().unwrap_or(0);
    let total = offset + content_length;

    let pb = ProgressBar::new(total);
    pb.set_position(offset);
    pb.set_style(
        ProgressStyle::with_template(
            "  {bar:42.cyan/238}  {bytes}/{total_bytes}  {bytes_per_sec}  ETA {eta}",
        )
        .unwrap()
        .progress_chars("██░"),
    );

    // Open file: append if resuming, create/truncate otherwise
    let mut file = if resume && offset > 0 {
        OpenOptions::new()
            .append(true)
            .open(&dest_path)
            .with_context(|| format!("Cannot open for append: {}", dest_path.display()))?
    } else {
        fs::File::create(&dest_path)
            .with_context(|| format!("Cannot create: {}", dest_path.display()))?
    };

    let mut downloaded = offset;
    let mut buf = vec![0u8; 65_536]; // 64 KiB chunks

    loop {
        use std::io::Read;
        let n = response
            .read(&mut buf)
            .with_context(|| "Read error during download")?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])
            .with_context(|| "Write error during download")?;
        downloaded += n as u64;
        pb.set_position(downloaded);
    }

    pb.finish_and_clear();
    Ok(())
}

// ── Helpers ──────────────────────────────────────────────────────────────────

fn http_client() -> Client {
    Client::builder()
        .user_agent("noctua-llm/0.9")
        .timeout(None)
        .build()
        .expect("HTTP client")
}

/// Sends a HEAD request and returns Content-Length if available.
fn check_remote_size(url: &str) -> Result<u64> {
    let client = http_client();
    let resp = client.head(url).send()?;
    resp.content_length()
        .ok_or_else(|| anyhow::anyhow!("No Content-Length in HEAD response"))
}

fn human_size(bytes: u64) -> String {
    const GB: u64 = 1 << 30;
    const MB: u64 = 1 << 20;
    const KB: u64 = 1 << 10;
    if bytes >= GB {
        format!("{:.2} GB", bytes as f64 / GB as f64)
    } else if bytes >= MB {
        format!("{:.1} MB", bytes as f64 / MB as f64)
    } else if bytes >= KB {
        format!("{:.0} KB", bytes as f64 / KB as f64)
    } else {
        format!("{} B", bytes)
    }
}
