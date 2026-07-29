# voidkitty-llm

A lightweight local LLM runtime manager built on top of `llama.cpp`.

## Status

Early prototype. The goal is to provide a simple CLI and later a local REST API for running GGUF models with a clean developer experience.

## Goals

- Run local GGUF models through `llama.cpp`
- Offer simple commands like `pull`, `list`, and `run`
- Keep setup lightweight and Linux-friendly
- Add a local API layer later

## Planned commands

```bash
voidkitty-llm pull <model>
voidkitty-llm list
voidkitty-llm run <model> --prompt "Hello"
```

## Project layout

```text
.
├── Cargo.toml
├── README.md
├── src/
│   └── main.rs
├── models/
└── scripts/
```

## Roadmap

- [x] Bootstrap Rust project
- [ ] Add CLI argument parsing
- [ ] Detect local `llama.cpp`
- [ ] Run `llama-cli` with a prompt
- [ ] Add model download support
- [ ] Add local HTTP API

## Notes

This project is intended to use `llama.cpp` as the inference engine rather than reimplementing model execution from scratch.
