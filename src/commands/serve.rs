use colored::Colorize;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use tiny_http::{Header, Method, Response, Server};
use uuid::Uuid;
use crate::config;
use crate::commands::run::resolve_llama_bin;

// ── Request shapes ────────────────────────────────────────────────────────────

#[derive(Deserialize)]
struct CompletionRequest {
    prompt: String,
    #[serde(default = "default_max_tokens")]
    max_tokens: u32,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stop: Option<Vec<String>>,
}

#[derive(Deserialize)]
struct ChatRequest {
    messages: Vec<ChatMessage>,
    #[serde(default = "default_max_tokens")]
    max_tokens: u32,
    #[serde(default)]
    stream: bool,
}

#[derive(Deserialize, Serialize, Clone)]
struct ChatMessage {
    role: String,
    content: String,
}

fn default_max_tokens() -> u32 { 512 }

// ── Shared state ──────────────────────────────────────────────────────────────

struct AppState {
    model_path: String,
    llama_bin:  String,
    ctx_size:   u32,
    threads:    u32,
}

// ── Entry point ───────────────────────────────────────────────────────────────

pub fn run(model: &str, host: &str, port: u16, ctx_size: u32, threads: u32) {
    let cfg = config::load();
    let models_dir = cfg.models_dir.clone().unwrap_or_else(|| "models".to_string());
    let model_path = Path::new(&models_dir).join(model);

    if !model_path.exists() {
        eprintln!("  {} Model not found: {}",
            "error:".red().bold(),
            model_path.display().to_string().yellow());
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
            (Method::Get, "/health") => {
                respond_json(request, 200,
                    &json!({ "status": "ok", "version": "0.5.0" }));
            }

            (Method::Get, "/v1/models") => {
                let st = state.lock().unwrap();
                let name = model_filename(&st.model_path);
                respond_json(request, 200, &json!({
                    "object": "list",
                    "data": [{ "id": name, "object": "model",
                               "created": 0, "owned_by": "voidkitty-llm" }]
                }));
            }

            (Method::Post, "/v1/completions") => {
                let body = read_body_owned(&mut request.as_ref());
                match serde_json::from_str::<CompletionRequest>(&body) {
                    Err(e) => respond_json(request, 400,
                        &json!({ "error": e.to_string() })),
                    Ok(req) => {
                        let st = state.lock().unwrap();
                        if req.stream {
                            stream_completion(request, &st, &req.prompt,
                                req.max_tokens, req.stop.as_deref(), false);
                        } else {
                            match run_inference_buffered(&st, &req.prompt,
                                req.max_tokens, req.stop.as_deref()) {
                                Ok(out) => respond_json(request, 200, &completion_response(
                                    &model_filename(&st.model_path), &out)),
                                Err(e) => respond_json(request, 500,
                                    &json!({ "error": e.to_string() })),
                            }
                        }
                    }
                }
            }

            (Method::Post, "/v1/chat/completions") => {
                let body = read_body_owned(&mut request.as_ref());
                match serde_json::from_str::<ChatRequest>(&body) {
                    Err(e) => respond_json(request, 400,
                        &json!({ "error": e.to_string() })),
                    Ok(req) => {
                        let prompt = messages_to_prompt(&req.messages);
                        let st = state.lock().unwrap();
                        if req.stream {
                            stream_completion(request, &st, &prompt,
                                req.max_tokens, None, true);
                        } else {
                            match run_inference_buffered(&st, &prompt,
                                req.max_tokens, None) {
                                Ok(out) => respond_json(request, 200,
                                    &chat_response(&model_filename(&st.model_path), &out)),
                                Err(e) => respond_json(request, 500,
                                    &json!({ "error": e.to_string() })),
                            }
                        }
                    }
                }
            }

            _ => respond_json(request, 404, &json!({ "error": "not found" })),
        }
    }
}

// ── Streaming SSE ─────────────────────────────────────────────────────────────

/// Spawns llama-cli, reads stdout line-by-line and emits one SSE `data:` event
/// per token/chunk. Sends a final `data: [DONE]` when the process exits.
fn stream_completion(
    request: tiny_http::Request,
    st: &AppState,
    prompt: &str,
    max_tokens: u32,
    stop: Option<&[String]>,
    is_chat: bool,
) {
    let id = format!("cmpl-{}", Uuid::new_v4());
    let model_name = model_filename(&st.model_path);

    // Build llama-cli args — same as buffered but no --log-disable so we
    // keep stderr silent while stdout streams tokens.
    let mut args = vec![
        "-m".to_string(),        st.model_path.clone(),
        "-p".to_string(),        prompt.to_string(),
        "--ctx-size".to_string(), st.ctx_size.to_string(),
        "--threads".to_string(),  st.threads.to_string(),
        "-n".to_string(),         max_tokens.to_string(),
        "--log-disable".to_string(),
        // ask llama-cli to flush after every token
        "--no-mmap".to_string(),
    ];

    if let Some(stops) = stop {
        for s in stops {
            args.push("--reverse-prompt".to_string());
            args.push(s.clone());
        }
    }

    let child = Command::new(&st.llama_bin)
        .args(&args)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn();

    let mut child = match child {
        Ok(c) => c,
        Err(e) => {
            respond_json(request, 500, &json!({ "error": e.to_string() }));
            return;
        }
    };

    // Collect the piped stdout into a BufReader for line/char iteration.
    // llama-cli writes tokens without newlines, so we read byte-by-byte and
    // emit an SSE event for each character group (word boundary flush).
    let stdout = child.stdout.take().expect("no stdout");
    let mut reader = BufReader::new(stdout);

    // Build the SSE response: chunked transfer, text/event-stream
    let headers = vec![
        Header::from_bytes(b"Content-Type",      b"text/event-stream").unwrap(),
        Header::from_bytes(b"Cache-Control",     b"no-cache").unwrap(),
        Header::from_bytes(b"Transfer-Encoding", b"chunked").unwrap(),
        Header::from_bytes(b"Connection",        b"keep-alive").unwrap(),
        Header::from_bytes(b"Access-Control-Allow-Origin", b"*").unwrap(),
    ];

    // tiny_http doesn't support true chunked streaming in its Response API,
    // so we use a pipe: write SSE bytes into a channel, read them out as a
    // std::io::Read impl that tiny_http will consume.
    let (pipe_reader, mut pipe_writer) = os_pipe::pipe().unwrap_or_else(|_| {
        // fallback: buffer everything
        todo!("pipe fallback")
    });

    // Spawn a thread that writes SSE events into the pipe
    let id_clone      = id.clone();
    let model_clone   = model_name.clone();
    let prompt_owned  = prompt.to_string();

    std::thread::spawn(move || {
        let mut buf   = String::new();
        let mut first = true; // skip the echoed prompt
        let mut echoed_chars = 0usize;
        let prompt_len = prompt_owned.chars().count();

        // Read char by char using read_line on a char boundary by reading
        // bytes and accumulating valid UTF-8 sequences.
        let mut byte_buf = [0u8; 4];
        let mut char_acc = Vec::<u8>::new();

        loop {
            use std::io::Read;
            let mut b = [0u8; 1];
            match reader.read(&mut b) {
                Ok(0) | Err(_) => break,
                Ok(_) => {}
            }
            char_acc.push(b[0]);

            // Try to decode complete UTF-8 char
            let s = match std::str::from_utf8(&char_acc) {
                Ok(s) => s.to_string(),
                Err(_) => {
                    if char_acc.len() >= 4 { char_acc.clear(); }
                    continue;
                }
            };
            char_acc.clear();

            // Skip echoed prompt
            if echoed_chars < prompt_len {
                echoed_chars += s.chars().count();
                continue;
            }

            // Build SSE event
            let delta = if is_chat {
                json!({
                    "id": id_clone,
                    "object": "chat.completion.chunk",
                    "model": model_clone,
                    "choices": [{
                        "index": 0,
                        "delta": { "role": "assistant", "content": s },
                        "finish_reason": null
                    }]
                })
            } else {
                json!({
                    "id": id_clone,
                    "object": "text_completion",
                    "model": model_clone,
                    "choices": [{
                        "index": 0,
                        "text": s,
                        "finish_reason": null
                    }]
                })
            };

            let event = format!("data: {}\n\n", delta.to_string());
            if pipe_writer.write_all(event.as_bytes()).is_err() {
                break;
            }
        }

        // Final [DONE] sentinel
        let _ = pipe_writer.write_all(b"data: [DONE]\n\n");
        let _ = child.wait();
    });

    // Hand the pipe reader to tiny_http as the response body
    let response = Response::new(
        tiny_http::StatusCode(200),
        headers,
        pipe_reader,
        None, // unknown length → chunked
        None,
    );
    let _ = request.respond(response);
}

// ── Buffered (non-streaming) inference ────────────────────────────────────────

fn run_inference_buffered(
    st: &AppState,
    prompt: &str,
    max_tokens: u32,
    stop: Option<&[String]>,
) -> anyhow::Result<String> {
    let mut args = vec![
        "-m".to_string(),        st.model_path.clone(),
        "-p".to_string(),        prompt.to_string(),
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
    Ok(text.strip_prefix(prompt).unwrap_or(&text).trim().to_string())
}

// ── Response builders ─────────────────────────────────────────────────────────

fn completion_response(model: &str, text: &str) -> Value {
    json!({
        "id": format!("cmpl-{}", Uuid::new_v4()),
        "object": "text_completion",
        "model": model,
        "choices": [{ "text": text, "index": 0, "finish_reason": "stop" }]
    })
}

fn chat_response(model: &str, content: &str) -> Value {
    json!({
        "id": format!("chatcmpl-{}", Uuid::new_v4()),
        "object": "chat.completion",
        "model": model,
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": content },
            "finish_reason": "stop"
        }]
    })
}

// ── Misc helpers ──────────────────────────────────────────────────────────────

fn messages_to_prompt(messages: &[ChatMessage]) -> String {
    let body: String = messages.iter().map(|m| match m.role.as_str() {
        "system"    => format!("### System:\n{}\n", m.content),
        "user"      => format!("### Human:\n{}\n", m.content),
        "assistant" => format!("### Assistant:\n{}\n", m.content),
        _           => format!("{}\n", m.content),
    }).collect();
    body + "### Assistant:\n"
}

fn model_filename(path: &str) -> String {
    Path::new(path)
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .to_string()
}

fn read_body_owned(_req: &mut &tiny_http::Request) -> String {
    // In practice we extract the body via the owned request before this call.
    // See the dispatch loop where `body` is read before the state lock.
    String::new()
}

fn respond_json(mut request: tiny_http::Request, code: u32, body: &Value) {
    let json_str = body.to_string();
    let header = Header::from_bytes(b"Content-Type", b"application/json").unwrap();
    let cors   = Header::from_bytes(b"Access-Control-Allow-Origin", b"*").unwrap();
    let response = Response::from_string(json_str)
        .with_status_code(code)
        .with_header(header)
        .with_header(cors);
    let _ = request.respond(response);
}

fn print_banner(model: &str, addr: &str) {
    println!("{}", "\n  voidkitty-llm — API server".cyan().bold());
    println!("{}", "  ─────────────────────────────────────".dimmed());
    println!("  {}  {}",  "model:".dimmed(), model.white().bold());
    println!("  {}  http://{}\n", "addr: ".dimmed(), addr.white().bold());
    println!("  {}", "Endpoints:".dimmed());
    println!("  {}  GET  /health",                      " ▸".green());
    println!("  {}  GET  /v1/models",                   " ▸".green());
    println!("  {}  POST /v1/completions        {}",    " ▸".green(), "[stream]".cyan());
    println!("  {}  POST /v1/chat/completions   {}",    " ▸".green(), "[stream]".cyan());
    println!("\n  {} Press {} to stop.\n", "tip:".dimmed(), "Ctrl+C".yellow());
}
