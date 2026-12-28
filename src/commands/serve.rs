//! HTTP server: multi-model, per-request threads, streaming SSE, Web UI.
//!
//! Two inference modes (chosen at startup):
//!   1. Hot mode  (default) — manages a llama-server process per model.
//!      The GGUF stays in memory; zero reload between requests.
//!   2. Direct spawn        — calls llama-cli per request (--no-hot flag).
//!   3. Proxy mode          — forwards to an external llama-server (--proxy URL).

use crate::commands::run::resolve_llama_bin;
use crate::config;
use crate::gpu;
use crate::server_pool::ServerPool;
use crate::template::{ChatTemplate, Message};
use colored::Colorize;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::{Arc, RwLock};
use std::thread;
use tiny_http::{Header, Method, Response, Server};
use uuid::Uuid;

// ── Shapes ───────────────────────────────────────────────────────────────────

#[derive(Deserialize)]
struct CompletionReq {
    prompt: String,
    #[serde(default = "d512")]
    max_tokens: u32,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stop: Option<Vec<String>>,
    model: Option<String>,
}
#[derive(Deserialize)]
struct ChatReq {
    messages: Vec<ChatMsg>,
    #[serde(default = "d512")]
    max_tokens: u32,
    #[serde(default)]
    stream: bool,
    model: Option<String>,
}
#[derive(Deserialize, Serialize, Clone)]
struct ChatMsg {
    role: String,
    content: String,
}
fn d512() -> u32 {
    512
}

// ── State ─────────────────────────────────────────────────────────────────────

#[derive(Clone)]
struct ModelEntry {
    name: String,
    model_path: std::path::PathBuf,
    template: ChatTemplate,
}

struct AppState {
    models: HashMap<String, ModelEntry>,
    default_model: String,
    llama_bin: String,
    ctx_size: u32,
    threads: u32,
    gpu_layers: i32,
    /// Hot mode: keeps llama-server alive between requests
    pool: Option<ServerPool>,
    /// External proxy URL (skips pool and direct spawn)
    proxy_url: Option<String>,
}

// ── Entry point ───────────────────────────────────────────────────────────────

#[allow(clippy::too_many_arguments)]
pub fn run(
    models: &[String],
    host: &str,
    port: u16,
    ctx_size: u32,
    threads: u32,
    gpu_layers: i32,
    proxy: Option<String>,
    hot: bool,
) {
    let cfg = config::load();
    let models_dir = cfg
        .models_dir
        .clone()
        .unwrap_or_else(|| "models".to_string());
    let llama_bin = resolve_llama_bin(&cfg.llama_path);
    let layers = gpu::resolve_gpu_layers(gpu_layers, &llama_bin);
    let backend = gpu::detect_backend(&llama_bin);

    let mut model_map: HashMap<String, ModelEntry> = HashMap::new();
    for m in models {
        let path = Path::new(&models_dir).join(m);
        if !path.exists() {
            eprintln!(
                "  {} Model not found: {}",
                "error:".red().bold(),
                path.display().to_string().yellow()
            );
            std::process::exit(1);
        }
        model_map.insert(
            m.clone(),
            ModelEntry {
                name: m.clone(),
                model_path: path,
                template: ChatTemplate::detect(m),
            },
        );
    }
    if model_map.is_empty() {
        eprintln!(
            "  {} Provide at least one --model <file.gguf>",
            "error:".red().bold()
        );
        std::process::exit(1);
    }

    let default_model = models[0].clone();
    let addr = format!("{}:{}", host, port);
    let server = Server::http(&addr).unwrap_or_else(|e| {
        eprintln!("  {} Cannot bind {}: {}", "error:".red().bold(), addr, e);
        std::process::exit(1);
    });

    // Pool is active when --no-hot is NOT set and --proxy is NOT set
    let pool = if hot && proxy.is_none() {
        Some(ServerPool::new())
    } else {
        None
    };
    let mode = match (&proxy, &pool) {
        (Some(u), _) => format!("proxy → {}", u),
        (_, Some(_)) => "hot (llama-server per model)".to_string(),
        _ => "direct spawn (llama-cli per request)".to_string(),
    };

    let state = Arc::new(RwLock::new(AppState {
        models: model_map,
        default_model,
        llama_bin,
        ctx_size,
        threads,
        gpu_layers: layers,
        pool,
        proxy_url: proxy.clone(),
    }));

    print_banner(
        models,
        &addr,
        gpu::backend_label(backend),
        layers,
        proxy.as_deref(),
        &mode,
    );

    for request in server.incoming_requests() {
        let state = Arc::clone(&state);
        thread::spawn(move || handle(request, state));
    }
}

// ── Request handler ───────────────────────────────────────────────────────────

fn handle(mut request: tiny_http::Request, state: Arc<RwLock<AppState>>) {
    let method = request.method().clone();
    let url = request.url().split('?').next().unwrap_or("").to_string();

    let body = if method == Method::Post {
        let mut s = String::new();
        let _ = request.as_reader().read_to_string(&mut s);
        s
    } else {
        String::new()
    };

    match (method, url.as_str()) {
        (Method::Get, "/") | (Method::Get, "/ui") => {
            let st = state.read().unwrap();
            let opts: String = st
                .models
                .keys()
                .map(|k| format!("<option value=\"{}\">{}</option>", k, k))
                .collect::<Vec<_>>()
                .join("\n");
            let default = st.default_model.clone();
            drop(st);
            respond_html(request, 200, &web_ui_html(&opts, &default));
        }

        (Method::Get, "/health") => {
            respond_json(request, 200, &json!({ "status": "ok", "version": "0.8.0" }))
        }

        (Method::Get, "/v1/models") => {
            let st = state.read().unwrap();
            let data: Vec<Value> = st
                .models
                .keys()
                .map(|k| json!({ "id": k, "object": "model", "owned_by": "noctua-llm" }))
                .collect();
            drop(st);
            respond_json(request, 200, &json!({ "object": "list", "data": data }));
        }

        // ── POST /v1/completions ───────────────────────────────────────────────
        (Method::Post, "/v1/completions") => {
            match serde_json::from_str::<CompletionReq>(&body) {
                Err(e) => respond_json(request, 400, &json!({ "error": e.to_string() })),
                Ok(req) => {
                    let st = state.read().unwrap();
                    match resolve_model(&st, req.model.as_deref()) {
                        None => respond_json(request, 404, &json!({ "error": "model not loaded" })),
                        Some(entry) => {
                            if let Some(proxy) = &st.proxy_url {
                                proxy_request(request, proxy, &body, false, req.stream);
                            } else if let Some(pool) = &st.pool {
                                // Hot path: proxy through managed llama-server
                                let pool = pool.clone();
                                let name = entry.name.clone();
                                let mpath = entry.model_path.clone();
                                let lbin = st.llama_bin.clone();
                                let ctx = st.ctx_size;
                                let thr = st.threads;
                                let gpu = st.gpu_layers;
                                let stream = req.stream;
                                drop(st);
                                match pool.get_or_start(&name, &mpath, &lbin, ctx, thr, gpu) {
                                    Err(e) => respond_json(request, 503, &json!({ "error": e })),
                                    Ok(base_url) => {
                                        proxy_request(request, &base_url, &body, false, stream)
                                    }
                                }
                            } else if req.stream {
                                stream_sse(
                                    request,
                                    entry,
                                    &req.prompt,
                                    req.max_tokens,
                                    req.stop.as_deref(),
                                    false,
                                    &st,
                                );
                            } else {
                                match infer_buffered(
                                    entry,
                                    &req.prompt,
                                    req.max_tokens,
                                    req.stop.as_deref(),
                                    &st,
                                ) {
                                    Ok(out) => respond_json(
                                        request,
                                        200,
                                        &completion_resp(&entry.name, &out),
                                    ),
                                    Err(e) => respond_json(
                                        request,
                                        500,
                                        &json!({ "error": e.to_string() }),
                                    ),
                                }
                            }
                        }
                    }
                }
            }
        }

        // ── POST /v1/chat/completions ─────────────────────────────────────────
        (Method::Post, "/v1/chat/completions") => {
            match serde_json::from_str::<ChatReq>(&body) {
                Err(e) => respond_json(request, 400, &json!({ "error": e.to_string() })),
                Ok(req) => {
                    let st = state.read().unwrap();
                    match resolve_model(&st, req.model.as_deref()) {
                        None => respond_json(request, 404, &json!({ "error": "model not loaded" })),
                        Some(entry) => {
                            let msgs: Vec<Message> = req
                                .messages
                                .iter()
                                .map(|m| Message {
                                    role: m.role.clone(),
                                    content: m.content.clone(),
                                })
                                .collect();
                            let prompt = entry.template.format(&msgs);
                            if let Some(proxy) = &st.proxy_url {
                                proxy_request(request, proxy, &body, true, req.stream);
                            } else if let Some(pool) = &st.pool {
                                // Hot path
                                let pool = pool.clone();
                                let name = entry.name.clone();
                                let mpath = entry.model_path.clone();
                                let lbin = st.llama_bin.clone();
                                let ctx = st.ctx_size;
                                let thr = st.threads;
                                let gpu = st.gpu_layers;
                                let stream = req.stream;
                                drop(st);
                                match pool.get_or_start(&name, &mpath, &lbin, ctx, thr, gpu) {
                                    Err(e) => respond_json(request, 503, &json!({ "error": e })),
                                    Ok(base_url) => {
                                        proxy_request(request, &base_url, &body, true, stream)
                                    }
                                }
                            } else if req.stream {
                                stream_sse(
                                    request,
                                    entry,
                                    &prompt,
                                    req.max_tokens,
                                    None,
                                    true,
                                    &st,
                                );
                            } else {
                                match infer_buffered(entry, &prompt, req.max_tokens, None, &st) {
                                    Ok(out) => {
                                        respond_json(request, 200, &chat_resp(&entry.name, &out))
                                    }
                                    Err(e) => respond_json(
                                        request,
                                        500,
                                        &json!({ "error": e.to_string() }),
                                    ),
                                }
                            }
                        }
                    }
                }
            }
        }

        _ => respond_json(request, 404, &json!({ "error": "not found" })),
    }
}

// ── Proxy ─────────────────────────────────────────────────────────────────────

fn proxy_request(
    request: tiny_http::Request,
    proxy_base: &str,
    body: &str,
    is_chat: bool,
    stream: bool,
) {
    let endpoint = if is_chat {
        "/v1/chat/completions"
    } else {
        "/v1/completions"
    };
    let url = format!("{}{}", proxy_base.trim_end_matches('/'), endpoint);

    let client = reqwest::blocking::Client::builder()
        .timeout(None)
        .build()
        .unwrap();

    let res = client
        .post(&url)
        .header("Content-Type", "application/json")
        .body(body.to_string())
        .send();

    match res {
        Err(e) => respond_json(
            request,
            502,
            &json!({ "error": format!("proxy error: {}", e) }),
        ),
        Ok(mut upstream) => {
            let status = upstream.status().as_u16();
            if stream {
                let (pipe_r, mut pipe_w) = os_pipe::pipe().expect("pipe");
                thread::spawn(move || {
                    use std::io::Read;
                    let mut buf = [0u8; 1024];
                    loop {
                        match upstream.read(&mut buf) {
                            Ok(0) | Err(_) => break,
                            Ok(n) => {
                                if pipe_w.write_all(&buf[..n]).is_err() {
                                    break;
                                }
                            }
                        }
                    }
                });
                let _ = request.respond(Response::new(
                    tiny_http::StatusCode(status),
                    sse_headers(),
                    pipe_r,
                    None,
                    None,
                ));
            } else {
                let body_str = upstream.text().unwrap_or_default();
                let val: Value = serde_json::from_str(&body_str)
                    .unwrap_or_else(|_| json!({ "error": body_str }));
                respond_json(request, status as u32, &val);
            }
        }
    }
}

// ── Direct spawn SSE (--no-hot fallback) ──────────────────────────────────────

fn stream_sse(
    request: tiny_http::Request,
    entry: &ModelEntry,
    prompt: &str,
    max_tokens: u32,
    stop: Option<&[String]>,
    is_chat: bool,
    st: &AppState,
) {
    let id = format!("cmpl-{}", Uuid::new_v4());
    let model_name = entry.name.clone();
    let model_path = entry.model_path.to_str().unwrap_or("").to_string();
    let prompt_own = prompt.to_string();
    let llama_bin = st.llama_bin.clone();
    let ctx_size = st.ctx_size;
    let threads = st.threads;
    let gpu_layers = st.gpu_layers;

    let mut args: Vec<String> = vec![
        "-m".into(),
        model_path.clone(),
        "-p".into(),
        prompt_own.clone(),
        "--ctx-size".into(),
        ctx_size.to_string(),
        "--threads".into(),
        threads.to_string(),
        "-n".into(),
        max_tokens.to_string(),
        "--n-gpu-layers".into(),
        gpu_layers.to_string(),
        "--log-disable".into(),
    ];
    if let Some(stops) = stop {
        for s in stops {
            args.push("--reverse-prompt".into());
            args.push(s.clone());
        }
    }

    let child = Command::new(&llama_bin)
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

    let stdout = child.stdout.take().expect("no stdout");
    let (pipe_r, mut pipe_w) = os_pipe::pipe().expect("pipe");
    let prompt_len = prompt_own.chars().count();

    thread::spawn(move || {
        use std::io::Read;
        let mut reader = std::io::BufReader::new(stdout);
        let mut acc_buf: Vec<u8> = Vec::new();
        let mut echoed = 0usize;
        let mut first_chunk = true;

        loop {
            let mut b = [0u8; 1];
            match reader.read(&mut b) {
                Ok(0) | Err(_) => break,
                Ok(_) => {}
            }
            acc_buf.push(b[0]);
            let s = match std::str::from_utf8(&acc_buf) {
                Ok(s) => s.to_string(),
                Err(_) => {
                    if acc_buf.len() >= 4 {
                        acc_buf.clear();
                    }
                    continue;
                }
            };
            acc_buf.clear();

            if echoed < prompt_len {
                echoed += s.chars().count();
                continue;
            }

            let chunk = if is_chat {
                let delta = if first_chunk {
                    json!({ "role": "assistant", "content": s })
                } else {
                    json!({ "content": s })
                };
                json!({
                    "id": id, "object": "chat.completion.chunk", "model": model_name,
                    "choices": [{ "index": 0, "delta": delta, "finish_reason": null }]
                })
            } else {
                json!({
                    "id": id, "object": "text_completion", "model": model_name,
                    "choices": [{ "index": 0, "text": s, "finish_reason": null }]
                })
            };
            first_chunk = false;

            let event = format!("data: {}\n\n", chunk);
            if pipe_w.write_all(event.as_bytes()).is_err() {
                break;
            }
        }

        let done_chunk = if is_chat {
            json!({
                "id": id, "object": "chat.completion.chunk", "model": model_name,
                "choices": [{ "index": 0, "delta": {}, "finish_reason": "stop" }]
            })
        } else {
            json!({
                "id": id, "object": "text_completion", "model": model_name,
                "choices": [{ "index": 0, "text": "", "finish_reason": "stop" }]
            })
        };
        let _ = pipe_w.write_all(format!("data: {}\n\n", done_chunk).as_bytes());
        let _ = pipe_w.write_all(b"data: [DONE]\n\n");
        let _ = child.wait();
    });

    let _ = request.respond(Response::new(
        tiny_http::StatusCode(200),
        sse_headers(),
        pipe_r,
        None,
        None,
    ));
}

// ── Buffered inference (--no-hot) ─────────────────────────────────────────────

fn infer_buffered(
    entry: &ModelEntry,
    prompt: &str,
    max_tokens: u32,
    stop: Option<&[String]>,
    st: &AppState,
) -> anyhow::Result<String> {
    let ctx = st.ctx_size.to_string();
    let thr = st.threads.to_string();
    let n = max_tokens.to_string();
    let gpu = st.gpu_layers.to_string();
    let mpath = entry.model_path.to_str().unwrap_or("").to_string();
    let mut args = vec![
        "-m",
        &mpath,
        "-p",
        prompt,
        "--ctx-size",
        &ctx,
        "--threads",
        &thr,
        "-n",
        &n,
        "--n-gpu-layers",
        &gpu,
        "--log-disable",
    ];
    let stops_owned: Vec<String>;
    if let Some(s) = stop {
        stops_owned = s.to_vec();
        for s in &stops_owned {
            args.push("--reverse-prompt");
            args.push(s);
        }
    }
    let out = Command::new(&st.llama_bin)
        .args(&args)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .map_err(|e| anyhow::anyhow!("llama-cli: {}", e))?;
    if !out.status.success() {
        anyhow::bail!("exit {:?}", out.status.code());
    }
    let t = String::from_utf8_lossy(&out.stdout);
    Ok(t.strip_prefix(prompt).unwrap_or(&t).trim().to_string())
}

// ── Helpers ───────────────────────────────────────────────────────────────────

fn resolve_model<'a>(st: &'a AppState, requested: Option<&str>) -> Option<&'a ModelEntry> {
    match requested {
        Some(n) => st.models.get(n),
        None => st.models.get(&st.default_model),
    }
}

fn sse_headers() -> Vec<Header> {
    vec![
        Header::from_bytes(b"Content-Type", b"text/event-stream").unwrap(),
        Header::from_bytes(b"Cache-Control", b"no-cache").unwrap(),
        Header::from_bytes(b"Connection", b"keep-alive").unwrap(),
        Header::from_bytes(b"Access-Control-Allow-Origin", b"*").unwrap(),
    ]
}
fn respond_json(r: tiny_http::Request, code: u32, body: &Value) {
    let _ = r.respond(
        Response::from_string(body.to_string())
            .with_status_code(code)
            .with_header(Header::from_bytes(b"Content-Type", b"application/json").unwrap())
            .with_header(Header::from_bytes(b"Access-Control-Allow-Origin", b"*").unwrap()),
    );
}
fn respond_html(r: tiny_http::Request, code: u32, html: &str) {
    let _ = r.respond(
        Response::from_string(html.to_string())
            .with_status_code(code)
            .with_header(Header::from_bytes(b"Content-Type", b"text/html; charset=utf-8").unwrap()),
    );
}
fn completion_resp(model: &str, text: &str) -> Value {
    json!({ "id": format!("cmpl-{}", Uuid::new_v4()), "object": "text_completion",
        "model": model, "choices": [{ "text": text, "index": 0, "finish_reason": "stop" }] })
}
fn chat_resp(model: &str, content: &str) -> Value {
    json!({ "id": format!("chatcmpl-{}", Uuid::new_v4()), "object": "chat.completion",
        "model": model, "choices": [{
            "index": 0, "finish_reason": "stop",
            "message": { "role": "assistant", "content": content }
        }] })
}

fn print_banner(
    models: &[String],
    addr: &str,
    backend: &str,
    layers: i32,
    proxy: Option<&str>,
    mode: &str,
) {
    println!("{}", "\n  noctua-llm — API server".cyan().bold());
    println!("{}", "  ─────────────────────────────────────".dimmed());
    for m in models {
        println!("  {}  {}", "model:   ".dimmed(), m.white().bold());
    }
    if proxy.is_none() {
        println!(
            "  {}  {}  ({} layers)",
            "gpu:     ".dimmed(),
            backend.yellow(),
            layers
        );
    }
    println!("  {}  {}", "mode:    ".dimmed(), mode.cyan());
    println!(
        "  {}  http://{}\n",
        "addr:    ".dimmed(),
        addr.white().bold()
    );
    println!("  {}", "Endpoints:".dimmed());
    println!("  {}  GET  /                  Web UI", " ▸".green());
    println!("  {}  GET  /health", " ▸".green());
    println!("  {}  GET  /v1/models", " ▸".green());
    println!(
        "  {}  POST /v1/completions     {}",
        " ▸".green(),
        "[stream]".cyan()
    );
    println!(
        "  {}  POST /v1/chat/completions {}",
        " ▸".green(),
        "[stream]".cyan()
    );
    println!(
        "\n  {} Press {} to stop.\n",
        "tip:".dimmed(),
        "Ctrl+C".yellow()
    );
}

// ── Embedded Web UI ───────────────────────────────────────────────────────────

fn web_ui_html(model_options: &str, default_model: &str) -> String {
    format!(
        r##"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>noctua-llm</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
:root{{
  --bg:#0d0d0f;--surface:#16161a;--surface2:#1c1c22;--border:#2a2a35;
  --text:#e2e2e8;--muted:#7a7a8c;--accent:#7c6af7;--accent2:#5e4fe0;
  --green:#4ade80;--font:'Inter',system-ui,sans-serif;--mono:'JetBrains Mono','Fira Code',monospace;
}}
*{{box-sizing:border-box;margin:0;padding:0}}
html,body{{height:100%;background:var(--bg);color:var(--text);font-family:var(--font)}}
body{{display:flex;flex-direction:column;height:100dvh}}
header{{display:flex;align-items:center;gap:12px;padding:14px 20px;
  border-bottom:1px solid var(--border);background:var(--surface);flex-shrink:0}}
.logo{{display:flex;align-items:center;gap:8px;font-weight:700;font-size:15px}}
.badge{{font-size:10px;background:var(--accent);color:#fff;padding:2px 7px;
  border-radius:99px;font-weight:600;letter-spacing:.4px}}
.model-select{{margin-left:auto;background:var(--surface2);border:1px solid var(--border);
  color:var(--text);padding:5px 10px;border-radius:8px;font-size:13px;cursor:pointer}}
#messages{{flex:1;overflow-y:auto;padding:24px 20px;display:flex;flex-direction:column;gap:16px}}
.msg{{display:flex;gap:12px;max-width:820px;width:100%}}
.msg.user{{align-self:flex-end;flex-direction:row-reverse}}
.msg.assistant{{align-self:flex-start}}
.avatar{{width:32px;height:32px;border-radius:50%;flex-shrink:0;
  display:flex;align-items:center;justify-content:center;font-size:14px;font-weight:700}}
.msg.user .avatar{{background:var(--accent);color:#fff}}
.msg.assistant .avatar{{background:var(--surface2);color:var(--accent);border:1px solid var(--border)}}
.bubble{{padding:10px 14px;border-radius:14px;font-size:14px;line-height:1.7;
  max-width:calc(100% - 44px);word-break:break-word}}
.msg.user .bubble{{background:var(--accent2);color:#fff;border-bottom-right-radius:4px}}
.msg.assistant .bubble{{background:var(--surface2);color:var(--text);
  border:1px solid var(--border);border-bottom-left-radius:4px}}
.bubble p{{margin:.3em 0}}.bubble p:first-child{{margin-top:0}}.bubble p:last-child{{margin-bottom:0}}
.bubble code{{background:rgba(255,255,255,.08);padding:1px 5px;border-radius:4px;font-family:var(--mono);font-size:12.5px}}
.bubble pre{{background:#0a0a0c;border:1px solid var(--border);border-radius:8px;padding:12px 14px;overflow-x:auto;margin:8px 0}}
.bubble pre code{{background:none;padding:0;font-size:13px;color:#a9b1d6}}
.bubble ul,.bubble ol{{padding-left:1.4em;margin:.4em 0}}.bubble li{{margin:.15em 0}}
.bubble h1,.bubble h2,.bubble h3{{margin:.5em 0 .25em;font-weight:600}}
.bubble h1{{font-size:1.15em}}.bubble h2{{font-size:1.05em}}.bubble h3{{font-size:1em}}
.bubble strong{{font-weight:600}}.bubble em{{font-style:italic}}
.bubble hr{{border:none;border-top:1px solid var(--border);margin:.6em 0}}
.bubble blockquote{{border-left:3px solid var(--accent);padding-left:10px;margin:.4em 0;color:var(--muted);font-style:italic}}
.bubble table{{width:100%;border-collapse:collapse;margin:.5em 0;font-size:13px}}
.bubble th,.bubble td{{border:1px solid var(--border);padding:5px 10px;text-align:left}}
.bubble th{{background:rgba(255,255,255,.05);font-weight:600}}
.cursor{{display:inline-block;width:8px;height:14px;background:var(--accent);
  animation:blink .9s step-end infinite;vertical-align:text-bottom;margin-left:2px;border-radius:2px}}
@keyframes blink{{50%{{opacity:0}}}}
#empty{{display:flex;flex-direction:column;align-items:center;justify-content:center;
  flex:1;gap:10px;color:var(--muted);user-select:none;padding:40px}}
#empty svg{{opacity:.25}}
#empty h2{{font-size:18px;color:var(--text);opacity:.7;font-weight:600}}
#empty p{{font-size:13px;text-align:center;max-width:320px;line-height:1.6}}
#input-area{{padding:14px 20px 18px;border-top:1px solid var(--border);background:var(--surface);flex-shrink:0}}
.input-row{{display:flex;gap:10px;align-items:flex-end;max-width:860px;margin:0 auto}}
#prompt{{flex:1;background:var(--surface2);border:1px solid var(--border);
  color:var(--text);padding:10px 14px;border-radius:12px;resize:none;font-size:14px;
  font-family:var(--font);line-height:1.5;max-height:160px;outline:none;transition:border-color .15s}}
#prompt:focus{{border-color:var(--accent)}}
#prompt::placeholder{{color:var(--muted)}}
#send-btn{{background:var(--accent);color:#fff;border:none;border-radius:10px;
  width:40px;height:40px;cursor:pointer;flex-shrink:0;display:flex;
  align-items:center;justify-content:center;transition:background .15s,transform .1s}}
#send-btn:hover{{background:var(--accent2)}}
#send-btn:active{{transform:scale(.94)}}
#send-btn:disabled{{opacity:.4;cursor:not-allowed}}
.params-row{{display:flex;gap:10px;margin:8px auto 0;max-width:860px;align-items:center;flex-wrap:wrap}}
.param-label{{font-size:11px;color:var(--muted);display:flex;align-items:center;gap:5px}}
.param-label input{{width:54px;background:var(--surface2);border:1px solid var(--border);
  color:var(--text);padding:3px 7px;border-radius:6px;font-size:12px;text-align:center}}
#status{{font-size:11px;color:var(--muted);margin-left:auto}}
</style></head>
<body>
<header>
  <div class="logo">
    <svg width="26" height="26" viewBox="0 0 26 26" fill="none">
      <rect width="26" height="26" rx="7" fill="#7c6af7"/>
      <path d="M7 13c0-3.314 2.686-6 6-6s6 2.686 6 6" stroke="white" stroke-width="2" stroke-linecap="round"/>
      <circle cx="13" cy="16" r="2.5" fill="white"/>
      <circle cx="8.5" cy="15.5" r="1.5" fill="white" opacity=".5"/>
      <circle cx="17.5" cy="15.5" r="1.5" fill="white" opacity=".5"/>
    </svg>
    noctua-llm
  </div>
  <span class="badge">local</span>
  <select class="model-select" id="model-select">{model_options}</select>
</header>
<div id="messages">
  <div id="empty">
    <svg width="56" height="56" viewBox="0 0 56 56" fill="none">
      <circle cx="28" cy="28" r="27" stroke="#7c6af7" stroke-width="2"/>
      <path d="M18 28c0-5.523 4.477-10 10-10s10 4.477 10 10" stroke="#7c6af7" stroke-width="2.5" stroke-linecap="round"/>
      <circle cx="28" cy="32" r="4" fill="#7c6af7"/>
      <circle cx="19" cy="31" r="2.5" fill="#7c6af7" opacity=".4"/>
      <circle cx="37" cy="31" r="2.5" fill="#7c6af7" opacity=".4"/>
    </svg>
    <h2>noctua-llm</h2>
    <p>Local LLM chat powered by llama.cpp.<br>Select a model and start chatting.</p>
  </div>
</div>
<div id="input-area">
  <div class="input-row">
    <textarea id="prompt" rows="1" placeholder="Send a message..."></textarea>
    <button id="send-btn" title="Send (Enter)">
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
        <line x1="22" y1="2" x2="11" y2="13"/><polygon points="22 2 15 22 11 13 2 9 22 2"/>
      </svg>
    </button>
  </div>
  <div class="params-row">
    <label class="param-label">max tokens <input type="number" id="max-tokens" value="512" min="64" max="4096"></label>
    <span id="status"></span>
  </div>
</div>
<script>
function renderMd(raw) {{
  const lines = raw.split('\n');
  let html = '', inCode = false, codeLang = '', codeBuf = '', inList = false, listTag = '';
  function flushList() {{
    if (inList) {{ html += `</${{listTag}}>`; inList = false; listTag = ''; }}
  }}
  function inline(s) {{
    return s
      .replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')
      .replace(/`([^`]+)`/g,'<code>$1</code>')
      .replace(/\*\*([^*]+)\*\*/g,'<strong>$1</strong>')
      .replace(/\*([^*]+)\*/g,'<em>$1</em>')
      .replace(/~~([^~]+)~~/g,'<del>$1</del>')
      .replace(/\[([^\]]+)\]\(([^)]+)\)/g,'<a href="$2" target="_blank" rel="noopener">$1</a>');
  }}
  for (const raw_line of lines) {{
    const line = raw_line;
    if (/^```/.test(line)) {{
      if (!inCode) {{ flushList(); inCode = true; codeLang = line.slice(3).trim(); codeBuf = ''; }}
      else {{ html += `<pre><code class="language-${{codeLang}}">${{codeBuf.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')}}</code></pre>`; inCode = false; codeBuf = ''; }}
      continue;
    }}
    if (inCode) {{ codeBuf += line + '\n'; continue; }}
    const hm = line.match(/^(#{{1,3}}) (.+)$/);
    if (hm) {{ flushList(); html += `<h${{hm[1].length}}>${{inline(hm[2])}}</h${{hm[1].length}}>`; continue; }}
    if (/^(-{{3,}}|\*{{3,}})$/.test(line.trim())) {{ flushList(); html += '<hr>'; continue; }}
    if (/^> /.test(line)) {{ flushList(); html += `<blockquote>${{inline(line.slice(2))}}</blockquote>`; continue; }}
    if (/^[\-\*] /.test(line)) {{
      if (!inList || listTag !== 'ul') {{ flushList(); html += '<ul>'; inList = true; listTag = 'ul'; }}
      html += `<li>${{inline(line.slice(2))}}</li>`; continue;
    }}
    if (/^\d+\. /.test(line)) {{
      if (!inList || listTag !== 'ol') {{ flushList(); html += '<ol>'; inList = true; listTag = 'ol'; }}
      html += `<li>${{inline(line.replace(/^\d+\.\s+/,''))}}</li>`; continue;
    }}
    flushList();
    if (line.trim() === '') {{ html += ''; continue; }}
    html += `<p>${{inline(line)}}</p>`;
  }}
  if (inCode && codeBuf) html += `<pre><code>${{codeBuf}}</code></pre>`;
  flushList();
  return html;
}}
const messagesEl  = document.getElementById('messages');
const emptyEl     = document.getElementById('empty');
const promptEl    = document.getElementById('prompt');
const sendBtn     = document.getElementById('send-btn');
const modelSelect = document.getElementById('model-select');
const maxTokensEl = document.getElementById('max-tokens');
const statusEl    = document.getElementById('status');
let history   = [];
let streaming = false;
promptEl.addEventListener('input', () => {{
  promptEl.style.height = 'auto';
  promptEl.style.height = Math.min(promptEl.scrollHeight, 160) + 'px';
}});
promptEl.addEventListener('keydown', e => {{
  if (e.key === 'Enter' && !e.shiftKey) {{ e.preventDefault(); send(); }}
}});
sendBtn.addEventListener('click', send);
function appendMessage(role, rawContent) {{
  emptyEl.style.display = 'none';
  const div = document.createElement('div');
  div.className = 'msg ' + role;
  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  if (role === 'assistant') {{ bubble.innerHTML = renderMd(rawContent); }}
  else {{ bubble.textContent = rawContent; }}
  div.innerHTML = `<div class="avatar">${{role === 'user' ? 'U' : '\ud83d\udc31'}}</div>`;
  div.appendChild(bubble);
  messagesEl.appendChild(div);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return bubble;
}}
function appendStreamBubble() {{
  emptyEl.style.display = 'none';
  const div = document.createElement('div');
  div.className = 'msg assistant';
  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  bubble.innerHTML = '<span class="cursor"></span>';
  div.innerHTML = '<div class="avatar">\ud83d\udc31</div>';
  div.appendChild(bubble);
  messagesEl.appendChild(div);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return bubble;
}}
async function send() {{
  const text = promptEl.value.trim();
  if (!text || streaming) return;
  appendMessage('user', text);
  history.push({{ role: 'user', content: text }});
  promptEl.value = ''; promptEl.style.height = 'auto';
  const model  = modelSelect.value;
  const maxTok = parseInt(maxTokensEl.value) || 512;
  streaming = true; sendBtn.disabled = true; statusEl.textContent = 'generating\u2026';
  const bubble = appendStreamBubble();
  let accumulated = '';
  try {{
    const resp = await fetch('/v1/chat/completions', {{
      method:'POST', headers:{{'Content-Type':'application/json'}},
      body: JSON.stringify({{ model, messages: history, max_tokens: maxTok, stream: true }})
    }});
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    while (true) {{
      const {{done, value}} = await reader.read();
      if (done) break;
      buf += dec.decode(value, {{stream: true}});
      const lines = buf.split('\n'); buf = lines.pop();
      for (const line of lines) {{
        if (!line.startsWith('data:')) continue;
        const raw = line.slice(5).trim();
        if (raw === '[DONE]') break;
        try {{
          const chunk = JSON.parse(raw);
          const delta = chunk.choices?.[0]?.delta?.content ?? '';
          if (!delta) continue;
          accumulated += delta;
          bubble.innerHTML = renderMd(accumulated) + '<span class="cursor"></span>';
          messagesEl.scrollTop = messagesEl.scrollHeight;
        }} catch(_) {{}}
      }}
    }}
    bubble.innerHTML = renderMd(accumulated);
    history.push({{ role: 'assistant', content: accumulated }});
  }} catch(err) {{
    bubble.textContent = '[Error: ' + err.message + ']';
  }} finally {{
    streaming = false; sendBtn.disabled = false;
    statusEl.textContent = ''; promptEl.focus();
  }}
}}
modelSelect.value = '{default_model}';
</script>
</body></html>
"##,
        model_options = model_options,
        default_model = default_model
    )
}
