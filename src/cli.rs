use clap::{Parser, Subcommand};

/// voidkitty-llm — local LLM runtime manager
#[derive(Parser)]
#[command(name = "voidkitty-llm")]
#[command(version = "0.4.0")]
#[command(about = "A lightweight local LLM runtime manager built on top of llama.cpp")]
#[command(long_about = None)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Subcommand)]
pub enum Commands {
    /// List available models in the models directory
    List,

    /// Run a GGUF model with a single prompt (one-shot)
    Run {
        #[arg(short, long)]
        model: String,
        #[arg(short, long)]
        prompt: String,
        #[arg(long, default_value_t = 2048)]
        ctx_size: u32,
        #[arg(long, default_value_t = 4)]
        threads: u32,
    },

    /// Interactive chat session with a model
    Chat {
        #[arg(short, long)]
        model: String,
        #[arg(long, default_value_t = 4096)]
        ctx_size: u32,
        #[arg(long, default_value_t = 4)]
        threads: u32,
    },

    /// Download a GGUF model from Hugging Face or a direct URL
    Pull {
        /// Model in format `owner/repo/filename.gguf` or a full URL
        model: String,
        /// Override download URL directly
        #[arg(long)]
        url: Option<String>,
    },

    /// Start a local HTTP API server (OpenAI-compatible)
    Serve {
        /// Model filename inside models/ directory
        #[arg(short, long)]
        model: String,
        /// Port to listen on
        #[arg(long, default_value_t = 8080)]
        port: u16,
        /// Host to bind
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Context size
        #[arg(long, default_value_t = 4096)]
        ctx_size: u32,
        /// Number of threads
        #[arg(long, default_value_t = 4)]
        threads: u32,
    },

    /// Manage voidkitty-llm configuration
    Config {
        #[arg(long)]
        llama_path: Option<String>,
        #[arg(long)]
        models_dir: Option<String>,
        #[arg(long, action)]
        show: bool,
    },
}
