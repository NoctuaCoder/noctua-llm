use colored::Colorize;

pub fn run(model: &str) {
    println!("{}", "\n  voidkitty-llm — pull".cyan().bold());
    println!("{}", "  ─────────────────────".dimmed());
    println!(
        "  {} Model download is not yet implemented.",
        "!".yellow().bold()
    );
    println!(
        "  Requested: {}",
        model.white().bold()
    );
    println!();
    println!("  {}", "Planned: download GGUF models from Hugging Face or a direct URL.".dimmed());
    println!("  {}", "For now, place .gguf files manually in the models/ directory.".dimmed());
    println!();
}
