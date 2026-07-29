use colored::Colorize;
use crate::config::{self, config_path};

pub fn run(llama_path: Option<&str>, models_dir: Option<&str>, show: bool) {
    let mut cfg = config::load();

    let mut changed = false;

    if let Some(p) = llama_path {
        cfg.llama_path = Some(p.to_string());
        println!("  {} llama_path = {}", "✓".green(), p.white().bold());
        changed = true;
    }

    if let Some(d) = models_dir {
        cfg.models_dir = Some(d.to_string());
        println!("  {} models_dir = {}", "✓".green(), d.white().bold());
        changed = true;
    }

    if changed {
        match config::save(&cfg) {
            Ok(_) => println!(
                "  {} Saved to {}\n",
                "✓".green().bold(),
                config_path().display().to_string().dimmed()
            ),
            Err(e) => eprintln!("  {} Failed to save config: {}", "error:".red(), e),
        }
    }

    if show || !changed {
        let path = config_path();
        println!("{}", "\n  voidkitty-llm — configuration".cyan().bold());
        println!("{}", "  ──────────────────────────────".dimmed());
        println!(
            "  {} {}",
            "config file:".dimmed(),
            path.display().to_string().white()
        );
        println!(
            "  {} {}",
            "llama_path: ".dimmed(),
            cfg.llama_path
                .as_deref()
                .unwrap_or("(auto-detect)")
                .white()
                .bold()
        );
        println!(
            "  {} {}\n",
            "models_dir: ".dimmed(),
            cfg.models_dir
                .as_deref()
                .unwrap_or("models")
                .white()
                .bold()
        );
    }
}
