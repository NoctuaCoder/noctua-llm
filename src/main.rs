mod cli;
mod commands;
mod config;

use clap::Parser;
use cli::{Cli, Commands};

fn main() {
    let cli = Cli::parse();

    match cli.command {
        Commands::List => commands::list::run(),
        Commands::Run { model, prompt, ctx_size, threads } => {
            commands::run::run(&model, &prompt, ctx_size, threads);
        }
        Commands::Pull { model, url } => {
            commands::pull::run(&model, url.as_deref());
        }
        Commands::Chat { model, ctx_size, threads } => {
            commands::chat::run(&model, ctx_size, threads);
        }
        Commands::Config { llama_path, models_dir, show } => {
            commands::config_cmd::run(llama_path.as_deref(), models_dir.as_deref(), show);
        }
        Commands::Serve { model, port, host, ctx_size, threads } => {
            commands::serve::run(&model, &host, port, ctx_size, threads);
        }
    }
}
