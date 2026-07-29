use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "voidkitty-llm")]
#[command(version = "0.6.0")]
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
        #[arg(short, long)] model: String,
        #[arg(short, long)] prompt: String,
        #[arg(long, default_value_t = 2048)] ctx_size: u32,
        #[arg(long, default_value_t = 4)]    threads: u32,
        /// GPU layers to offload (-1 = auto-detect, 0 = CPU only)
        #[arg(long, default_value_t = -1)]   gpu_layers: i32,
    },

    /// Interactive chat session with a model
    Chat {
        #[arg(short, long)] model: String,
        #[arg(long, default_value_t = 4096)] ctx_size: u32,
        #[arg(long, default_value_t = 4)]    threads: u32,
        #[arg(long, default_value_t = -1)]   gpu_layers: i32,
    },

    /// Download a GGUF model from Hugging Face or a direct URL
    Pull {
        model: String,
        #[arg(long)] url: Option<String>,
    },

    /// Start a local HTTP API server + Web UI (OpenAI-compatible, multi-model)
    Serve {
        /// One or more model filenames inside models/ (repeatable: -m a.gguf -m b.gguf)
        #[arg(short, long, num_args = 1.., value_delimiter = ',')] models: Vec<String>,
        #[arg(long, default_value_t = 8080)]        port: u16,
        #[arg(long, default_value = "127.0.0.1")]   host: String,
        #[arg(long, default_value_t = 4096)]        ctx_size: u32,
        #[arg(long, default_value_t = 4)]           threads: u32,
        #[arg(long, default_value_t = -1)]          gpu_layers: i32,
    },

    /// Manage voidkitty-llm configuration
    Config {
        #[arg(long)] llama_path: Option<String>,
        #[arg(long)] models_dir: Option<String>,
        #[arg(long, action)] show: bool,
    },
}
