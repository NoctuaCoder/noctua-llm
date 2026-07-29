# voidkitty-llm

A lightweight local LLM runtime manager built on top of `llama.cpp`.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-2021-orange.svg)](https://www.rust-lang.org)

## Status

Functional CLI, multi-model local API server with streaming SSE, GPU auto-detection, and embedded Web UI. Built on top of `llama.cpp`.

## Features

- 📥 **Download** GGUF models from Hugging Face (with progress bar)
- 📝 **Run** one-shot inference from the terminal
- 💬 **Chat** interactively in the terminal
- 🌐 **Serve** a local OpenAI-compatible REST API
- 🔴 **Streaming** token-by-token SSE (`stream: true`)
- 🖥️ **Web UI** embedded at `http://localhost:8080/` — chat in the browser
- 🧠 **Multi-model** — load several models and switch per-request
- ⚡ **GPU auto-detect** — CUDA, Metal (Apple), Vulkan, or CPU fallback
- ⚙️ **Config** file at `~/.config/voidkitty/config.toml`

## Installation

```bash
git clone https://github.com/NoctuaCoder/voidkitty-llm-.git
cd voidkitty-llm-
cargo build --release
# binary at: ./target/release/voidkitty-llm
```

**Prerequisite:** [llama.cpp](https://github.com/ggerganov/llama.cpp) installed with `llama-cli` in `$PATH`.

## Usage

### Download a model
```bash
voidkitty-llm pull TheBloke/Mistral-7B-v0.1-GGUF/mistral-7b-v0.1.Q4_K_M.gguf
```

### List local models
```bash
voidkitty-llm list
```

### One-shot inference
```bash
voidkitty-llm run --model mistral-7b-v0.1.Q4_K_M.gguf --prompt "What is Rust?"
# GPU auto-detected; override with --gpu-layers 0 (CPU) or --gpu-layers 35
```

### Interactive terminal chat
```bash
voidkitty-llm chat --model mistral-7b-v0.1.Q4_K_M.gguf
```

### Local API + Web UI (multi-model)
```bash
# Single model
voidkitty-llm serve --model mistral-7b-v0.1.Q4_K_M.gguf

# Multiple models (selectable per request)
voidkitty-llm serve --model mistral-7b-v0.1.Q4_K_M.gguf --model phi-2.Q4_K_M.gguf

# Open http://localhost:8080 in your browser for the Web UI
```

#### API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET`  | `/` | **Web UI** (chat in browser) |
| `GET`  | `/health` | Health check |
| `GET`  | `/v1/models` | List loaded models |
| `POST` | `/v1/completions` | Text completion (`stream: true` supported) |
| `POST` | `/v1/chat/completions` | Chat (`stream: true` supported) |

#### Streaming example
```bash
curl -N http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Tell me about Rust"}],"max_tokens":512,"stream":true}'
```

#### Multi-model: select per-request
```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"phi-2.Q4_K_M.gguf","messages":[...]}'
```

#### OpenAI SDK compatibility
```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8080/v1", api_key="voidkitty")
stream = client.chat.completions.create(
    model="mistral-7b-v0.1.Q4_K_M.gguf",
    messages=[{"role": "user", "content": "Hello!"}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

### GPU flags
```bash
# Auto-detect (default): uses CUDA/Metal/Vulkan if available
voidkitty-llm serve --model model.gguf

# Force CPU only
voidkitty-llm serve --model model.gguf --gpu-layers 0

# Manual layer count
voidkitty-llm serve --model model.gguf --gpu-layers 35
```

### Configuration
```bash
voidkitty-llm config --llama-path /usr/local/bin/llama-cli
voidkitty-llm config --models-dir ~/models
voidkitty-llm config --show
```

## Project layout

```text
.
├── Cargo.toml
├── README.md
├── src/
│   ├── main.rs
│   ├── cli.rs
│   ├── config.rs
│   ├── gpu.rs              ← GPU auto-detection
│   └── commands/
│       ├── list.rs
│       ├── run.rs
│       ├── pull.rs
│       ├── chat.rs
│       ├── serve.rs           ← multi-model + streaming + Web UI
│       └── config_cmd.rs
├── models/
└── scripts/
```

## Roadmap

- [x] Bootstrap Rust project
- [x] CLI argument parsing (`clap`)
- [x] `list`, `run`, `pull`, `chat` commands
- [x] `serve` command (OpenAI-compatible API)
- [x] Config file (`~/.config/voidkitty/config.toml`)
- [x] Streaming SSE (`stream: true`)
- [x] GPU auto-detection (CUDA / Metal / Vulkan)
- [x] Multi-model server
- [x] Embedded Web UI
- [ ] Persistent chat history (per session file)
- [ ] Model metadata / quantization info in `list`
- [ ] One-click installer script

## Notes

The API is designed to be compatible with OpenAI's shape so existing tooling (OpenAI SDK, LangChain, Open WebUI, etc.) can point to `http://localhost:8080/v1` without changes.

## Credits

- [llama.cpp](https://github.com/ggerganov/llama.cpp) — inference engine
- [TheBloke](https://huggingface.co/TheBloke) — GGUF quantizations
