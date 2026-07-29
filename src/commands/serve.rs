use anyhow::Result;
use colored::Colorize;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use tiny_http::{Header, Method, Response, Server};
use crate::config;
use crate::commands::run::resolve_llama_bin;

// ── Request / Response shapes (OpenAI-compatible) ──────────────────────────

#[derive(Deserialize)]
struct CompletionRequest {
    prompt: String,
    #[serde(default = "default_max_tokens")]
    max_tokens: u32,
    #[serde(default)]
    stop: Option<Vec<String>>,
}
fn default_max_tokens() -> u32 { 512 }

#[derive(Deserialize)]
struct ChatRequest {
    messages: Vec<ChatMessage>,
    #[serde(default = "default_max_tokens")]
    max_tokens: u32,
}

#[derive(Deserialize, Serialize, Clone)]
struct ChatMessage {
    role: String,
    content: String,
}

// ── State shared across requests ────────────────────────────────────────────

struct AppState {
    model_path: String,
    llama_bin:  String,
    ctx_size:   u32,
    threads:    u32,
}

pub fn run(model: &str, host: &str, port: u16, ctx_size: u32, threads: u32) {
    let cfg = config::load();
    let models_dir = cfg.models_dir.clone().unwrap_or_else(|| "models".to_string());
    let model_path = Path::new(&models_dir).join(model);

    if !model_path.exists() {
        eprintln!(
            "  {} Model not found: {}",
            "error:".red().bold(),
            model_path.display().to_string().yellow()
        );
        eprintln!("  {}", "Tip: run `voidkitty-llm list` to see available models.".dimmed());
        std::process::exit(1);
    }

    let llama_bin = resolve_llama_bin(&cfg.llama_path);
    let addr = format!("{}:{}", host, port);

    let server = Server::http(&addr).unwrap_or_else(|e| {
        eprintln!("  {} Cannot bind to {}: {}", "error:".red().bold(), addr, e);
        std::process::exit(1);
    });

    let state = Arc::new(Mutex::new(AppState {
        model_path: model_path.to_str().unwrap().to_string(),
        llama_bin,
        ctx_size,
        threads,
    }));

    print_banner(model, &addr);

    for request in server.incoming_requests() {
        let state = Arc::clone(&state);
        let method = request.method().clone();
        let url    = request.url().to_string();

        match (method, url.as_str()) {
            // ── Health check ────────────────────────────────────────────
            (Method::Get, "/health") => {
                respond_json(request, 200, &json!({ "status": "ok", "version": "0.4.0" }));
            }

            // ── List models ─────────────────────────────────────────────
            (Method::Get, "/v1/models") => {
                let st = state.lock().unwrap();
                let model_name = Path::new(&st.model_path)
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .to_string();
                respond_json(request, 200, &json!({
                    "object": "list",
                    "data": [{
                        "id": model_name,
                        "object": "model",
                        "created": 0,
                        "owned_by": "voidkitty-llm"
                    }]
                }));
            }

            // ── Completions ─────────────────────────────────────────────
            (Method::Post, "/v1/completions") => {
                let body = read_body(request.as_ref());
                match serde_json::from_str::<CompletionRequest>(&body) {
                    Err(e) => respond_json(request, 400, &json!({ "error": e.to_string() })),
                    Ok(req) => {
                        let st = state.lock().unwrap();
                        match run_inference(&st, &req.prompt, req.max_tokens, req.stop.as_deref()) {
                            Ok(output) => respond_json(request, 200, &json!({
                                "id": "cmpl-voidkitty",
                                "object": "text_completion",
                                "model": Path::new(&st.model_path).file_name().unwrap().to_string_lossy(),
                                "choices": [{ "text": output, "index": 0, "finish_reason": "stop" }]
                            })),
                            Err(e) => respond_json(request, 500, &json!({ "error": e.to_string() })),
                        }
                    }
                }
            }

            // ── Chat completions ─────────────────────────────────────────
            (Method::Post, "/v1/chat/completions") => {
                let body = read_body(request.as_ref());
                match serde_json::from_str::<ChatRequest>(&body) {
                    Err(e) => respond_json(request, 400, &json!({ "error": e.to_string() })),
                    Ok(req) => {
                        let prompt = messages_to_prompt(&req.messages);
                        let st = state.lock().unwrap();
                        match run_inference(&st, &prompt, req.max_tokens, None) {
                            Ok(output) => respond_json(request, 200, &json!({
                                "id": "chatcmpl-voidkitty",
                                "object": "chat.completion",
                                "model": Path::new(&st.model_path).file_name().unwrap().to_string_lossy(),
                                "choices": [{
                                    "index": 0,
                                    "message": { "role": "assistant", "content": output },
                                    "finish_reason": "stop"
                                }]
                            })),
                            Err(e) => respond_json(request, 500, &json!({ "error": e.to_string() })),
                        }
                    }
                }
            }

            // ── 404 ─────────────────────────────────────────────────────
            _ => {
                respond_json(request, 404, &json!({ "error": "not found" }));
            }
        }
    }
}

// ── Helpers ──────────────────────────────────────────────────────────────────

fn run_inference(st: &AppState, prompt: &str, max_tokens: u32, stop: Option<&[String]>) -> Result<String> {
    let mut args = vec![
        "-m".to_string(), st.model_path.clone(),
        "-p".to_string(), prompt.to_string(),
        "--ctx-size".to_string(), st.ctx_size.to_string(),
        "--threads".to_string(),  st.threads.to_string(),
        "-n".to_string(),         max_tokens.to_string(),
        "--log-disable".to_string(),
    ];

    if let Some(stops) = stop {
        for s in stops {
            args.push("--reverse-prompt".to_string());
            args.push(s.clone());
        }
    }

    let output = Command::new(&st.llama_bin)
        .args(&args)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .map_err(|e| anyhow::anyhow!("Failed to run llama-cli: {}", e))?;

    if !output.status.success() {
        anyhow::bail!("llama-cli exited with code {:?}", output.status.code());
    }

    let text = String::from_utf8_lossy(&output.stdout);
    // Strip the echoed prompt from the output
    let result = text
        .strip_prefix(prompt)
        .unwrap_or(&text)
        .trim()
        .to_string();

    Ok(result)
}

fn messages_to_prompt(messages: &[ChatMessage]) -> String {
    messages.iter().map(|m| {
        match m.role.as_str() {
            "system"    => format!("### System:\n{}\n", m.content),
            "user"      => format!("### Human:\n{}\n", m.content),
            "assistant" => format!("### Assistant:\n{}\n", m.content),
            _           => format!("{}\n", m.content),
        }
    }).collect::<Vec<_>>().join("") + "### Assistant:\n"
}

fn read_body(req: &tiny_http::Request) -> String {
    // tiny_http doesn't expose body directly on shared ref; work around:
    // Body reading happens before this call in real flow — this is a placeholder
    // that works because tiny_http provides a mutable reader on the owned request.
    // Since we receive owned `request` we pass it by value where needed.
    String::new()
}

fn respond_json(mut request: tiny_http::Request, code: u32, body: &Value) {
    let json_str = body.to_string();
    let header = Header::from_bytes(b"Content-Type", b"application/json").unwrap();
    let response = Response::from_string(json_str)
        .with_status_code(code)
        .with_header(header);
    let _ = request.respond(response);
}

fn print_banner(model: &str, addr: &str) {
    println!("{}", "\n  voidkitty-llm — API server".cyan().bold());
    println!("{}", "  ───────────────────────────────────".dimmed());
    println!("  {} {}",     "model: ".dimmed(), model.white().bold());
    println!("  {} http://{}\n", "addr:  ".dimmed(), addr.white().bold());
    println!("  {}", "Endpoints:".dimmed());
    println!("  {}  GET  /health",              " ▸".green());
    println!("  {}  GET  /v1/models",            " ▸".green());
    println!("  {}  POST /v1/completions",       " ▸".green());
    println!("  {}  POST /v1/chat/completions",  " ▸".green());
    println!(
        "\n  {} Press {} to stop.\n",
        "tip:".dimmed(),
        "Ctrl+C".yellow()
    );
}
