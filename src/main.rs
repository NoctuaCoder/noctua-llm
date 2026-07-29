mod cli;
mod commands;

use clap::Parser;
use cli::{Cli, Commands};

fn main() {
    let cli = Cli::parse();

    match cli.command {
        Commands::List => commands::list::run(),
        Commands::Run { model, prompt, ctx_size, threads } => {
            commands::run::run(&model, &prompt, ctx_size, threads);
        }
        Commands::Pull { model } => {
            commands::pull::run(&model);
        }
    }
}
