use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(
    name = "noctua-llm",
    version = env!("CARGO_PKG_VERSION"),
    about = "A lightweight local LLM runtime manager built on top of llama.cpp"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Subcommand)]
pub enum Commands {
    /// Inspect local llama.cpp binaries, GPU backend, config and GGUF models
    Doctor {
        /// Output machine-readable JSON report
        #[arg(long, action)]
        json: bool,
    },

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
        /// GPU layers (-1 = auto-detect, 0 = CPU only)
        #[arg(long, default_value_t = -1)]
        gpu_layers: i32,
    },

    /// Interactive terminal chat
    Chat {
        #[arg(short, long)]
        model: String,
        #[arg(long, default_value_t = 4096)]
        ctx_size: u32,
        #[arg(long, default_value_t = 4)]
        threads: u32,
        #[arg(long, default_value_t = -1)]
        gpu_layers: i32,
    },

    /// Download a GGUF model from Hugging Face.
    /// Accepts: owner/repo  |  owner/repo/filename.gguf  |  --url <direct-url>
    Pull {
        /// Model identifier: owner/repo  or  owner/repo/filename.gguf
        model: String,
        /// Override with a direct download URL
        #[arg(long)]
        url: Option<String>,
        /// Preferred quantisation tag, e.g. Q5_K_M (auto-selects if omitted)
        #[arg(long)]
        quant: Option<String>,
    },

    /// Start local API + Web UI
    Serve {
        /// Model filename(s) inside models/ (repeatable)
        #[arg(short, long, num_args = 1..)]
        models: Vec<String>,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 4096)]
        ctx_size: u32,
        #[arg(long, default_value_t = 4)]
        threads: u32,
        #[arg(long, default_value_t = -1)]
        gpu_layers: i32,
        /// Proxy to a running llama-server instead of managing one internally
        #[arg(long)]
        proxy: Option<String>,
        /// Disable hot mode: spawn llama-cli per request (slower, less RAM)
        #[arg(long, default_value_t = false)]
        no_hot: bool,
    },

    /// Manage configuration
    Config {
        #[arg(long)]
        llama_path: Option<String>,
        #[arg(long)]
        models_dir: Option<String>,
        #[arg(long, action)]
        show: bool,
    },
}
