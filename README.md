# voidkitty-llm

A lightweight local LLM runtime manager built on top of `llama.cpp`.

## Status

Early prototype — CLI is functional. Requires `llama.cpp` installed locally.

## Goals

- Run local GGUF models through `llama.cpp`
- Offer simple commands: `pull`, `list`, and `run`
- Keep setup lightweight and Linux-friendly
- Add a local REST API layer later

## Requirements

- [Rust](https://rustup.rs/) 1.70+
- [`llama.cpp`](https://github.com/ggerganov/llama.cpp) compiled — the `llama-cli` binary must be in your PATH  
  (or set `LLAMA_CLI_PATH=/path/to/llama-cli`)
- A `.gguf` model file

## Build

```bash
git clone https://github.com/NoctuaCoder/voidkitty-llm-
cd voidkitty-llm-
cargo build --release
# binary at ./target/release/voidkitty-llm
```

## Usage

### Register a model

```bash
voidkitty-llm pull /path/to/mistral-7b-instruct.gguf
# → symlinks the file into ./models/
```

### List available models

```bash
voidkitty-llm list
# Available models (1):
#   mistral-7b-instruct.gguf
```

### Run a model

```bash
voidkitty-llm run mistral-7b-instruct.gguf --prompt "Hello, who are you?"
voidkitty-llm run mistral-7b-instruct.gguf --prompt "Explain Rust lifetimes" --max-tokens 512
```

### Override llama-cli path

```bash
LLAMA_CLI_PATH=~/llama.cpp/build/bin/llama-cli voidkitty-llm run ...
```

## Project layout

```text
.
├── Cargo.toml
├── README.md
├── src/
│   └── main.rs
├── models/       ← symlinks to your .gguf files live here
└── scripts/
```

## Roadmap

- [x] Bootstrap Rust project
- [x] Add CLI argument parsing (`clap`)
- [x] `list` command — show available models
- [x] `run` command — call `llama-cli` with prompt
- [x] `pull` command — register a local .gguf file
- [x] Auto-detect `llama-cli` in PATH / common locations
- [ ] Download models from Hugging Face
- [ ] Add local HTTP API
- [ ] Config file (`~/.config/voidkitty-llm/config.toml`)
- [ ] Shell completions

## Notes

This project uses `llama.cpp` as the inference engine rather than reimplementing model execution from scratch.
