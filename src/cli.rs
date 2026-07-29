use clap::{Parser, Subcommand};

/// voidkitty-llm — local LLM runtime manager
#[derive(Parser)]
#[command(name = "voidkitty-llm")]
#[command(version = "0.3.0")]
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

    /// Run a GGUF model with a single prompt
    Run {
        /// Model filename inside models/ (e.g. mistral-7b.gguf)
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

    /// Interactive chat session with a model
    Chat {
        /// Model filename inside models/ (e.g. mistral-7b.gguf)
        #[arg(short, long)]
        model: String,

        /// Context size (default: 4096)
        #[arg(long, default_value_t = 4096)]
        ctx_size: u32,

        /// Number of threads to use (default: 4)
        #[arg(long, default_value_t = 4)]
        threads: u32,
    },

    /// Download a GGUF model from Hugging Face or a direct URL
    Pull {
        /// Model name in format `owner/repo/filename.gguf` or a full URL
        model: String,

        /// Override download URL directly
        #[arg(long)]
        url: Option<String>,
    },

    /// Manage voidkitty-llm configuration
    Config {
        /// Set the path to llama-cli binary
        #[arg(long)]
        llama_path: Option<String>,

        /// Set the models directory path
        #[arg(long)]
        models_dir: Option<String>,

        /// Show current configuration
        #[arg(long, action)]
        show: bool,
    },
}
