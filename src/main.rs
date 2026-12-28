mod cli;
mod commands;
mod config;
mod gpu;
mod server_pool;
mod template;

use clap::Parser;
use cli::{Cli, Commands};

fn main() {
    let cli = Cli::parse();
    match cli.command {
        Commands::Doctor { json } => commands::doctor::run(json),
        Commands::List => commands::list::run(),
        Commands::Run {
            model,
            prompt,
            ctx_size,
            threads,
            gpu_layers,
        } => commands::run::run(&model, &prompt, ctx_size, threads, gpu_layers),
        Commands::Pull { model, url, quant } => {
            commands::pull::run(&model, url.as_deref(), quant.as_deref())
        }
        Commands::Chat {
            model,
            ctx_size,
            threads,
            gpu_layers,
        } => commands::chat::run(&model, ctx_size, threads, gpu_layers),
        Commands::Config {
            llama_path,
            models_dir,
            show,
        } => commands::config_cmd::run(llama_path.as_deref(), models_dir.as_deref(), show),
        Commands::Serve {
            models,
            port,
            host,
            ctx_size,
            threads,
            gpu_layers,
            proxy,
            no_hot,
        } => commands::serve::run(
            &models, &host, port, ctx_size, threads, gpu_layers, proxy, !no_hot,
        ),
    }
}
