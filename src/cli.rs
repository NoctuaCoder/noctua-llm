use clap::{Parser, Subcommand};

/// voidkitty-llm — local LLM runtime manager
#[derive(Parser)]
#[command(name = "voidkitty-llm")]
#[command(version = "0.2.0")]
#[command(about = "A lightweight local LLM runtime manager built on top of llama.cpp")]
#[command(long_about = None)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Subcommand)]
pub enum Commands {
    /// List available models in the models/ directory
    List,

    /// Run a GGUF model with a prompt
    Run {
        /// Model filename (e.g. mistral-7b.gguf)
        #[arg(short, long)]
        model: String,

        /// Prompt to send to the model
        #[arg(short, long)]
        prompt: String,

        /// Context size (default: 2048)
        #[arg(long, default_value_t = 2048)]
        ctx_size: u32,

        /// Number of threads to use (default: 4)
        #[arg(long, default_value_t = 4)]
        threads: u32,
    },

    /// Download a model (placeholder for future implementation)
    Pull {
        /// Model name or URL to download
        model: String,
    },
}
