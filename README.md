# voidkitty-llm

A lightweight local LLM runtime manager built on top of `llama.cpp`.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-2021-orange.svg)](https://www.rust-lang.org)

## Status

Early prototype — functional CLI and local API server with **streaming SSE support**. Built on top of `llama.cpp` as the inference engine.

## Features

- 📥 **Download** GGUF models from Hugging Face
- 📝 **Run** one-shot inference from the terminal
- 💬 **Chat** interactively with any GGUF model
- 🌐 **Serve** a local OpenAI-compatible REST API
- 🔴 **Streaming** token-by-token SSE on `/v1/completions` and `/v1/chat/completions`
- ⚙️ **Config** file at `~/.config/voidkitty/config.toml`

## Installation

```bash
git clone https://github.com/NoctuaCoder/voidkitty-llm-.git
cd voidkitty-llm-
cargo build --release
# binary at: ./target/release/voidkitty-llm
```

**Prerequisite:** [llama.cpp](https://github.com/ggerganov/llama.cpp) must be installed and `llama-cli` available in `$PATH`.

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
```

### Interactive chat
```bash
voidkitty-llm chat --model mistral-7b-v0.1.Q4_K_M.gguf
```

### Local API server (OpenAI-compatible)
```bash
voidkitty-llm serve --model mistral-7b-v0.1.Q4_K_M.gguf --port 8080
```

#### Endpoints

| Method | Path | Stream? | Description |
|--------|------|---------|-------------|
| `GET`  | `/health` | — | Health check |
| `GET`  | `/v1/models` | — | List loaded model |
| `POST` | `/v1/completions` | ✅ `"stream": true` | Text completion |
| `POST` | `/v1/chat/completions` | ✅ `"stream": true` | Chat completion |

#### Non-streaming example
```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Hello!"}], "max_tokens": 256}'
```

#### Streaming example (SSE)
```bash
curl -N http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Tell me about Rust"}],
    "max_tokens": 512,
    "stream": true
  }'
```

Each SSE event looks like:
```
data: {"id":"cmpl-...","object":"chat.completion.chunk","choices":[{"delta":{"content":"Rust"}}]}

data: {"id":"cmpl-...","object":"chat.completion.chunk","choices":[{"delta":{"content":" is"}}]}

data: [DONE]
```

This format is **compatible with the OpenAI JS/Python SDKs** — just point `baseURL` to `http://localhost:8080/v1`.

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
│   └── commands/
│       ├── list.rs
│       ├── run.rs
│       ├── pull.rs
│       ├── chat.rs
│       ├── serve.rs      ← streaming SSE lives here
│       └── config_cmd.rs
├── models/
└── scripts/
```

## Roadmap

- [x] Bootstrap Rust project
- [x] CLI argument parsing (`clap`)
- [x] `list` command
- [x] `run` command (one-shot inference)
- [x] `pull` command (Hugging Face download + progress bar)
- [x] `chat` command (interactive mode)
- [x] `serve` command (local OpenAI-compatible API)
- [x] Config file (`~/.config/voidkitty/config.toml`)
- [x] Streaming SSE (`stream: true` on completions + chat)
- [ ] Multi-model server (load multiple models)
- [ ] GPU auto-detection (`--n-gpu-layers`)
- [ ] Web UI

## Notes

This project uses `llama.cpp` as the inference engine rather than reimplementing model execution from scratch. The API is designed to be compatible with OpenAI's API shape so existing tooling (OpenAI SDK, LangChain, etc.) can point to `http://localhost:8080/v1` and work out of the box.

When `stream: true`, the server spawns `llama-cli`, reads its stdout byte-by-byte, and emits one SSE `data:` event per character chunk — so the client sees tokens appearing in real time.

## Credits

- [llama.cpp](https://github.com/ggerganov/llama.cpp) — inference engine
- [TheBloke](https://huggingface.co/TheBloke) — GGUF model quantizations
