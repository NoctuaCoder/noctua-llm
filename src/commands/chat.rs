use crate::commands::run::resolve_llama_bin;
use crate::config;
use crate::gpu;
use colored::Colorize;
use std::io::{BufRead, Write};
use std::path::Path;
use std::process::{Command, Stdio};

pub fn run(model: &str, ctx_size: u32, threads: u32, gpu_layers: i32) {
    let cfg = config::load();
    let models_dir = cfg
        .models_dir
        .clone()
        .unwrap_or_else(|| "models".to_string());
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

    println!("{}", "\n  noctua-llm — chat mode".cyan().bold());
    println!("{}", "  ───────────────────────────────────".dimmed());
    println!("  {} {}", "model:  ".dimmed(), model.white().bold());
    println!(
        "  {} {}",
        "gpu:    ".dimmed(),
        gpu::backend_label(backend).yellow()
    );
    println!("  {} {}", "layers: ".dimmed(), layers.to_string().yellow());
    println!(
        "  {} Type {} to exit.\n",
        "tip:    ".dimmed(),
        "exit or Ctrl+C".yellow()
    );

    let mut child = Command::new(&llama_bin)
        .args([
            "-m",
            model_path.to_str().unwrap(),
            "--ctx-size",
            &ctx_size.to_string(),
            "--threads",
            &threads.to_string(),
            "-n",
            "-1",
            "--n-gpu-layers",
            &layers.to_string(),
            "--interactive",
            "--instruct",
            "--color",
            "--in-prefix",
            "### Human: ",
            "--in-suffix",
            "\n### Assistant:",
            "--reverse-prompt",
            "### Human:",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::inherit())
        .stderr(Stdio::null())
        .spawn()
        .unwrap_or_else(|e| {
            eprintln!("  {} {}", "error:".red().bold(), e);
            std::process::exit(1);
        });

    let mut child_stdin = child.stdin.take().expect("no stdin");
    let stdin = std::io::stdin();

    loop {
        print!("{} ", "you>".green().bold());
        std::io::stdout().flush().unwrap();
        let mut line = String::new();
        match stdin.lock().read_line(&mut line) {
            Ok(0) | Err(_) => break,
            _ => {}
        }
        let t = line.trim();
        if t.eq_ignore_ascii_case("exit") || t.eq_ignore_ascii_case("quit") {
            println!("  {} Goodbye!", "✓".green());
            break;
        }
        if t.is_empty() {
            continue;
        }
        writeln!(child_stdin, "{}", t).unwrap_or(());
    }
    drop(child_stdin);
    let _ = child.wait();
}
