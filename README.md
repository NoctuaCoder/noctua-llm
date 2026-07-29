# voidkitty-llm

A lightweight local LLM runtime manager built on top of `llama.cpp`.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-2021-orange.svg)](https://www.rust-lang.org)

## Features

- 📥 **Download** GGUF models from Hugging Face (progress bar)
- 📝 **Run** one-shot inference from the terminal
- 💬 **Chat** interactively in the terminal
- 🌐 **Serve** local OpenAI-compatible REST API
- 🔴 **Streaming** SSE token-by-token (`stream: true`)
- 🖥️ **Web UI** at `http://localhost:8080/` with Markdown rendering
- 🧠 **Multi-model** — load several GGUFs, switch per request via `"model"` field
- ⚡ **GPU auto-detect** — reads `llama-cli --help` to confirm CUDA/Metal/Vulkan support
- 💬 **Chat templates** — ChatML, Llama 2, Llama 3, Alpaca — auto-detected from filename
- 🔀 **Proxy mode** — forward to a running `llama-server` for hot-model DX
- 🧵 **Per-request threads** — each request runs in its own OS thread
- 🔥 **Hot model** (default) — manages a `llama-server` process per model; zero GGUF reload between requests
- ⚙️ **Config** at `~/.config/voidkitty/config.toml`

## Installation

```bash
git clone https://github.com/NoctuaCoder/voidkitty-llm-.git
cd voidkitty-llm-
cargo build --release
# binary: ./target/release/voidkitty-llm
```

**Prerequisite:** [llama.cpp](https://github.com/ggerganov/llama.cpp) installed, `llama-cli` and `llama-server` in `$PATH`.

## Usage

### Download a model
```bash
voidkitty-llm pull TheBloke/Mistral-7B-v0.1-GGUF/mistral-7b-v0.1.Q4_K_M.gguf
voidkitty-llm pull bartowski/Meta-Llama-3-8B-Instruct-GGUF/Meta-Llama-3-8B-Instruct-Q4_K_M.gguf
```

### Serve — hot mode (default, recommended)
```bash
voidkitty-llm serve --model mistral-7b-v0.1.Q4_K_M.gguf
# Starts a managed llama-server on a free port.
# The GGUF stays in memory — no reload between requests.
# → Web UI: http://localhost:8080
# → API:    http://localhost:8080/v1
```

### Serve — multi-model
```bash
voidkitty-llm serve \
  --model mistral-7b-v0.1.Q4_K_M.gguf \
  --model Meta-Llama-3-8B-Instruct-Q4_K_M.gguf
# Each model gets its own llama-server process on its own port.
# Switch in the Web UI dropdown or pass "model" in the JSON body.
```

### Serve — disable hot mode (low RAM, slower)
```bash
voidkitty-llm serve --model model.gguf --no-hot
# Spawns llama-cli per request. Reloads the GGUF every time.
```

### Proxy mode (external llama-server)
```bash
# Start llama-server manually:
llama-server -m models/mistral-7b-v0.1.Q4_K_M.gguf --port 8081

# Point voidkitty at it:
voidkitty-llm serve --model mistral-7b-v0.1.Q4_K_M.gguf --proxy http://127.0.0.1:8081
```

### GPU flags
```bash
voidkitty-llm serve --model model.gguf               # auto-detect
voidkitty-llm serve --model model.gguf --gpu-layers 0  # force CPU
voidkitty-llm serve --model model.gguf --gpu-layers 35 # manual
```

### Chat templates

Auto-detected from the model filename:

| Filename contains | Template |
|-------------------|----------|
| `llama-3`, `llama3` | Llama 3 (`<\|begin_of_text\|>` ... `<\|eot_id\|>`) |
| `llama-2`, `codellama` | Llama 2 (`[INST]` ... `[/INST]`) |
| `mistral`, `qwen`, `phi-3`, `hermes`, `chatml` | ChatML (`<\|im_start\|>`) |
| everything else | ChatML (safe default) |

### API endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET`  | `/` | Web UI with Markdown rendering |
| `GET`  | `/health` | Health check |
| `GET`  | `/v1/models` | List loaded models |
| `POST` | `/v1/completions` | Text completion (`stream: true` ✅) |
| `POST` | `/v1/chat/completions` | Chat (`stream: true` ✅) |

#### Streaming + OpenAI SDK
```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8080/v1", api_key="voidkitty")
for chunk in client.chat.completions.create(
    model="mistral-7b-v0.1.Q4_K_M.gguf",
    messages=[{"role": "user", "content": "Hello!"}],
    stream=True
):
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

## Project layout

```text
src/
├── main.rs
├── cli.rs
├── config.rs
├── gpu.rs           ← honest GPU detection (reads llama-cli --help)
├── server_pool.rs   ← hot model: managed llama-server pool
├── template.rs      ← ChatML / Llama2 / Llama3 / Alpaca formatters
└── commands/
    ├── serve.rs        ← multi-model, threads, proxy, SSE, Web UI
    ├── run.rs
    ├── chat.rs
    ├── pull.rs
    ├── list.rs
    └── config_cmd.rs
```

## Roadmap

- [x] CLI + all subcommands
- [x] Streaming SSE (`stream: true`)
- [x] GPU auto-detect (CUDA / Metal / Vulkan — confirmed from binary)
- [x] Multi-model server + per-request model selection
- [x] Chat templates (ChatML, Llama 2, Llama 3, Alpaca)
- [x] Proxy mode (`--proxy` → llama-server, model stays hot)
- [x] Per-request threads (concurrent requests)
- [x] SSE role only on first chunk (OpenAI-spec)
- [x] Embedded Web UI with Markdown rendering
- [x] Hot model — managed `llama-server` pool, zero GGUF reload
- [ ] Persistent chat history (session files)
- [ ] Model metadata in `list` (size, quantization, template)
- [ ] One-click installer script
- [ ] GGUF metadata reading (auto-detect template from model card)

## Credits

- [llama.cpp](https://github.com/ggerganov/llama.cpp) — inference engine
- [TheBloke](https://huggingface.co/TheBloke) / [bartowski](https://huggingface.co/bartowski) — GGUF quantizations
