<div align="center">

<img src="./assets/banner-flora.svg" alt="voidkitty-llm — Local LLM Runtime Manager" width="100%" />

<br/><br/>

[![License: MIT](https://img.shields.io/badge/license-MIT-511c28?style=flat-square&logo=opensourceinitiative&logoColor=f5ebdf)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-2021-6b2838?style=flat-square&logo=rust&logoColor=f5ebdf)](https://www.rust-lang.org)
[![Backend](https://img.shields.io/badge/backend-llama.cpp%20%2F%20GGUF-84374a?style=flat-square)](https://github.com/ggerganov/llama.cpp)

</div>

---

A lightweight local LLM runtime manager built on top of `llama.cpp`.

## Features

- 📥 **Smart pull** — `owner/repo` auto-selects the best GGUF; resumes interrupted downloads
- 📝 **Run** one-shot inference from the terminal
- 💬 **Chat** interactively in the terminal
- 🌐 **Serve** local OpenAI-compatible REST API
- 🔴 **Streaming** SSE token-by-token (`stream: true`)
- 🖥️ **Web UI** at `http://localhost:8080/` with Markdown rendering
- 🧠 **Multi-model** — load several GGUFs, switch per request via `"model"` field
- ⚡ **GPU auto-detect** — reads `llama-cli --help` to confirm CUDA/Metal/Vulkan support
- 💬 **Chat templates** — ChatML, Llama 2, Llama 3, Alpaca — auto-detected from filename
- 🔥 **Hot model** (default) — managed `llama-server` pool; zero GGUF reload between requests
- 🔀 **Proxy mode** — forward to a running `llama-server`
- 🧵 **Per-request threads** — concurrent requests, no blocking
- ⚙️ **Config** at `~/.config/voidkitty/config.toml`

## Installation

```bash
git clone https://github.com/NoctuaCoder/voidkitty-llm.git
cd voidkitty-llm
cargo build --release
# binary: ./target/release/voidkitty-llm
```

**Prerequisite:** [llama.cpp](https://github.com/ggerganov/llama.cpp) installed — `llama-cli` and `llama-server` in `$PATH`.

## Usage

### Pull a model

```bash
# Auto-select best quantisation (Q4_K_M preferred)
voidkitty-llm pull bartowski/Meta-Llama-3-8B-Instruct-GGUF

# Pick a specific quant
voidkitty-llm pull bartowski/Meta-Llama-3-8B-Instruct-GGUF --quant Q5_K_M

# Exact filename
voidkitty-llm pull bartowski/Meta-Llama-3-8B-Instruct-GGUF/Meta-Llama-3-8B-Instruct-Q4_K_M.gguf

# Direct URL
voidkitty-llm pull any/repo --url https://example.com/model.gguf
```

Interrupted downloads are **resumed automatically** — just run the same command again.

### Serve — hot mode (default, recommended)

```bash
voidkitty-llm serve --model Meta-Llama-3-8B-Instruct-Q4_K_M.gguf
# Starts a managed llama-server on a free port.
# GGUF stays in memory — zero reload between requests.
# → Web UI: http://localhost:8080
# → API:    http://localhost:8080/v1
```

### Serve — multi-model

```bash
voidkitty-llm serve \
  --model mistral-7b-v0.1.Q4_K_M.gguf \
  --model Meta-Llama-3-8B-Instruct-Q4_K_M.gguf
# Each model gets its own llama-server process.
# Switch in the Web UI dropdown or via the "model" field in the JSON body.
```

### Serve — disable hot mode

```bash
voidkitty-llm serve --model model.gguf --no-hot
# Spawns llama-cli per request — lower RAM, higher latency.
```

### Chat templates

Auto-detected from the model filename:

| Filename contains | Template |
|---|---|
| `llama-3`, `llama3` | Llama 3 |
| `llama-2`, `codellama` | Llama 2 |
| `mistral`, `qwen`, `phi-3`, `hermes`, `chatml` | ChatML |
| everything else | ChatML (safe default) |

### API endpoints

| Method | Path | Description |
|---|---|---|
| `GET`  | `/` | Web UI |
| `GET`  | `/health` | Health check |
| `GET`  | `/v1/models` | List loaded models |
| `POST` | `/v1/completions` | Text completion (`stream: true` ✅) |
| `POST` | `/v1/chat/completions` | Chat (`stream: true` ✅) |

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8080/v1", api_key="voidkitty")
for chunk in client.chat.completions.create(
    model="Meta-Llama-3-8B-Instruct-Q4_K_M.gguf",
    messages=[{"role": "user", "content": "Hello!"}],
    stream=True,
):
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

## Project layout

```text
src/
├── main.rs
├── cli.rs
├── config.rs
├── gpu.rs           ← honest GPU detection
├── server_pool.rs   ← hot model: managed llama-server pool
├── template.rs      ← ChatML / Llama 2 / Llama 3 / Alpaca
└── commands/
    ├── serve.rs        ← multi-model, threads, SSE, Web UI, proxy
    ├── run.rs
    ├── chat.rs
    ├── pull.rs         ← smart download: auto-quant, resume
    ├── list.rs
    └── config_cmd.rs
```

## Roadmap

- [x] CLI + all subcommands
- [x] Streaming SSE (`stream: true`)
- [x] GPU auto-detect (CUDA / Metal / Vulkan)
- [x] Multi-model server + per-request model selection
- [x] Chat templates (ChatML, Llama 2, Llama 3, Alpaca)
- [x] Hot model — managed `llama-server` pool, zero GGUF reload
- [x] Proxy mode (`--proxy` → external llama-server)
- [x] Per-request threads (concurrent requests)
- [x] SSE role only on first chunk (OpenAI-spec)
- [x] Web UI with Markdown rendering
- [x] Smart pull — auto-select GGUF from `owner/repo`, resume downloads
- [ ] Persistent chat history (session files)
- [ ] Model metadata in `list` (size, quant, template)
- [ ] GGUF metadata reading (auto-detect template from model header)
- [ ] One-click installer script

## Credits

- [llama.cpp](https://github.com/ggerganov/llama.cpp) — inference engine
- [bartowski](https://huggingface.co/bartowski) / [TheBloke](https://huggingface.co/TheBloke) — GGUF quantizations
