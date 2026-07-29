use colored::Colorize;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex, RwLock};
use tiny_http::{Header, Method, Response, Server};
use uuid::Uuid;
use crate::config;
use crate::commands::run::resolve_llama_bin;
use crate::gpu;

// ── Shapes ──────────────────────────────────────────────────────────────────

#[derive(Deserialize)] struct CompletionRequest {
    prompt:     String,
    #[serde(default = "default_512")] max_tokens: u32,
    #[serde(default)] stream: bool,
    #[serde(default)] stop:   Option<Vec<String>>,
    model: Option<String>,
}
#[derive(Deserialize)] struct ChatRequest {
    messages:   Vec<ChatMessage>,
    #[serde(default = "default_512")] max_tokens: u32,
    #[serde(default)] stream: bool,
    model: Option<String>,
}
#[derive(Deserialize, Serialize, Clone)] struct ChatMessage { role: String, content: String }
fn default_512() -> u32 { 512 }

// ── State ──────────────────────────────────────────────────────────────────────

#[derive(Clone)]
struct ModelEntry {
    name:       String,   // filename, used as model id
    model_path: String,
}

struct AppState {
    models:    HashMap<String, ModelEntry>, // key = model filename
    default_model: String,
    llama_bin: String,
    ctx_size:  u32,
    threads:   u32,
    gpu_layers: i32,
}

// ── Entry point ──────────────────────────────────────────────────────────────

pub fn run(models: &[String], host: &str, port: u16, ctx_size: u32, threads: u32, gpu_layers: i32) {
    let cfg        = config::load();
    let models_dir = cfg.models_dir.clone().unwrap_or_else(|| "models".to_string());
    let llama_bin  = resolve_llama_bin(&cfg.llama_path);
    let layers     = gpu::resolve_gpu_layers(gpu_layers);
    let backend    = gpu::detect_backend();

    // Validate + build model map
    let mut model_map: HashMap<String, ModelEntry> = HashMap::new();
    for m in models {
        let path = Path::new(&models_dir).join(m);
        if !path.exists() {
            eprintln!("  {} Model not found: {}", "error:".red().bold(), path.display().to_string().yellow());
            std::process::exit(1);
        }
        model_map.insert(m.clone(), ModelEntry {
            name:       m.clone(),
            model_path: path.to_str().unwrap().to_string(),
        });
    }

    if model_map.is_empty() {
        eprintln!("  {} Provide at least one --model <filename.gguf>", "error:".red().bold());
        std::process::exit(1);
    }

    let default_model = models[0].clone();
    let addr = format!("{}:{}", host, port);

    let server = Server::http(&addr).unwrap_or_else(|e| {
        eprintln!("  {} Cannot bind {}: {}", "error:".red().bold(), addr, e);
        std::process::exit(1);
    });

    let state = Arc::new(RwLock::new(AppState {
        models: model_map,
        default_model: default_model.clone(),
        llama_bin,
        ctx_size,
        threads,
        gpu_layers: layers,
    }));

    print_banner(models, &addr, gpu::backend_label(backend), layers);

    for mut request in server.incoming_requests() {
        let state = Arc::clone(&state);
        let method = request.method().clone();
        let url    = request.url().split('?').next().unwrap_or("").to_string();

        // Read body upfront for POST requests
        let body = if method == Method::Post {
            let mut s = String::new();
            let _ = request.as_reader().read_to_string(&mut s);
            s
        } else { String::new() };

        match (method, url.as_str()) {

            // ── Static / Web UI ─────────────────────────────────────────
            (Method::Get, "/" ) | (Method::Get, "/ui") => {
                let st = state.read().unwrap();
                let model_options: String = st.models.keys()
                    .map(|k| format!("<option value=\"{}\">{}</option>", k, k))
                    .collect::<Vec<_>>().join("\n");
                let html = web_ui_html(&model_options, &st.default_model);
                respond_html(request, 200, &html);
            }

            // ── Health ─────────────────────────────────────────────────
            (Method::Get, "/health") => {
                respond_json(request, 200, &json!({ "status": "ok", "version": "0.6.0" }));
            }

            // ── Models list ──────────────────────────────────────────────
            (Method::Get, "/v1/models") => {
                let st = state.read().unwrap();
                let data: Vec<Value> = st.models.keys().map(|k| json!({
                    "id": k, "object": "model", "created": 0, "owned_by": "voidkitty-llm"
                })).collect();
                respond_json(request, 200, &json!({ "object": "list", "data": data }));
            }

            // ── Completions ─────────────────────────────────────────────
            (Method::Post, "/v1/completions") => {
                match serde_json::from_str::<CompletionRequest>(&body) {
                    Err(e) => respond_json(request, 400, &json!({ "error": e.to_string() })),
                    Ok(req) => {
                        let st = state.read().unwrap();
                        let entry = resolve_model(&st, req.model.as_deref());
                        match entry {
                            None => respond_json(request, 404, &json!({ "error": "model not loaded" })),
                            Some(entry) => {
                                if req.stream {
                                    stream_sse(request, &entry.model_path, &entry.name,
                                        &req.prompt, req.max_tokens, req.stop.as_deref(),
                                        false, &st);
                                } else {
                                    match infer_buffered(&entry.model_path, &req.prompt,
                                        req.max_tokens, req.stop.as_deref(), &st) {
                                        Ok(out) => respond_json(request, 200,
                                            &completion_resp(&entry.name, &out)),
                                        Err(e) => respond_json(request, 500,
                                            &json!({ "error": e.to_string() })),
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // ── Chat completions ─────────────────────────────────────────
            (Method::Post, "/v1/chat/completions") => {
                match serde_json::from_str::<ChatRequest>(&body) {
                    Err(e) => respond_json(request, 400, &json!({ "error": e.to_string() })),
                    Ok(req) => {
                        let prompt = messages_to_prompt(&req.messages);
                        let st = state.read().unwrap();
                        let entry = resolve_model(&st, req.model.as_deref());
                        match entry {
                            None => respond_json(request, 404, &json!({ "error": "model not loaded" })),
                            Some(entry) => {
                                if req.stream {
                                    stream_sse(request, &entry.model_path, &entry.name,
                                        &prompt, req.max_tokens, None, true, &st);
                                } else {
                                    match infer_buffered(&entry.model_path, &prompt,
                                        req.max_tokens, None, &st) {
                                        Ok(out) => respond_json(request, 200,
                                            &chat_resp(&entry.name, &out)),
                                        Err(e) => respond_json(request, 500,
                                            &json!({ "error": e.to_string() })),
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
}

// ── Model resolution ───────────────────────────────────────────────────────────

fn resolve_model<'a>(st: &'a AppState, requested: Option<&str>) -> Option<&'a ModelEntry> {
    match requested {
        Some(name) => st.models.get(name),
        None       => st.models.get(&st.default_model),
    }
}

// ── Streaming SSE ─────────────────────────────────────────────────────────────

fn stream_sse(
    request:    tiny_http::Request,
    model_path: &str,
    model_name: &str,
    prompt:     &str,
    max_tokens: u32,
    stop:       Option<&[String]>,
    is_chat:    bool,
    st:         &AppState,
) {
    let id         = format!("cmpl-{}", Uuid::new_v4());
    let model_name = model_name.to_string();
    let model_path = model_path.to_string();
    let prompt_own = prompt.to_string();
    let llama_bin  = st.llama_bin.clone();
    let ctx_size   = st.ctx_size;
    let threads    = st.threads;
    let gpu_layers = st.gpu_layers;

    let mut args = vec![
        "-m".to_string(),         model_path.clone(),
        "-p".to_string(),         prompt_own.clone(),
        "--ctx-size".to_string(), ctx_size.to_string(),
        "--threads".to_string(),  threads.to_string(),
        "-n".to_string(),         max_tokens.to_string(),
        "--n-gpu-layers".to_string(), gpu_layers.to_string(),
        "--log-disable".to_string(),
    ];
    if let Some(stops) = stop {
        for s in stops { args.push("--reverse-prompt".to_string()); args.push(s.clone()); }
    }

    let child = Command::new(&llama_bin)
        .args(&args)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn();

    let mut child = match child {
        Ok(c) => c,
        Err(e) => { respond_json(request, 500, &json!({ "error": e.to_string() })); return; }
    };

    let stdout = child.stdout.take().expect("no stdout");

    let (pipe_reader, mut pipe_writer) = os_pipe::pipe()
        .expect("failed to create pipe");

    let prompt_len = prompt_own.chars().count();

    std::thread::spawn(move || {
        use std::io::Read;
        let mut reader = std::io::BufReader::new(stdout);
        let mut char_acc: Vec<u8> = Vec::new();
        let mut echoed = 0usize;

        loop {
            let mut b = [0u8; 1];
            match reader.read(&mut b) {
                Ok(0) | Err(_) => break,
                Ok(_) => {}
            }
            char_acc.push(b[0]);
            let s = match std::str::from_utf8(&char_acc) {
                Ok(s) => s.to_string(),
                Err(_) => { if char_acc.len() >= 4 { char_acc.clear(); } continue; }
            };
            char_acc.clear();

            if echoed < prompt_len { echoed += s.chars().count(); continue; }

            let delta = if is_chat {
                json!({ "id": id, "object": "chat.completion.chunk", "model": model_name,
                    "choices": [{ "index": 0, "delta": { "role": "assistant", "content": s }, "finish_reason": null }] })
            } else {
                json!({ "id": id, "object": "text_completion", "model": model_name,
                    "choices": [{ "index": 0, "text": s, "finish_reason": null }] })
            };

            let event = format!("data: {}\n\n", delta);
            if pipe_writer.write_all(event.as_bytes()).is_err() { break; }
        }
        let _ = pipe_writer.write_all(b"data: [DONE]\n\n");
        let _ = child.wait();
    });

    let headers = vec![
        Header::from_bytes(b"Content-Type",      b"text/event-stream").unwrap(),
        Header::from_bytes(b"Cache-Control",     b"no-cache").unwrap(),
        Header::from_bytes(b"Connection",        b"keep-alive").unwrap(),
        Header::from_bytes(b"Access-Control-Allow-Origin", b"*").unwrap(),
    ];
    let response = Response::new(
        tiny_http::StatusCode(200), headers, pipe_reader, None, None);
    let _ = request.respond(response);
}

// ── Buffered inference ──────────────────────────────────────────────────────────

fn infer_buffered(
    model_path: &str, prompt: &str, max_tokens: u32,
    stop: Option<&[String]>, st: &AppState,
) -> anyhow::Result<String> {
    let mut args = vec![
        "-m".to_string(),         model_path.to_string(),
        "-p".to_string(),         prompt.to_string(),
        "--ctx-size".to_string(), st.ctx_size.to_string(),
        "--threads".to_string(),  st.threads.to_string(),
        "-n".to_string(),         max_tokens.to_string(),
        "--n-gpu-layers".to_string(), st.gpu_layers.to_string(),
        "--log-disable".to_string(),
    ];
    if let Some(stops) = stop {
        for s in stops { args.push("--reverse-prompt".to_string()); args.push(s.clone()); }
    }
    let out = Command::new(&st.llama_bin).args(&args)
        .stdout(Stdio::piped()).stderr(Stdio::null()).output()
        .map_err(|e| anyhow::anyhow!("llama-cli failed: {}", e))?;
    if !out.status.success() { anyhow::bail!("exit {:?}", out.status.code()); }
    let text = String::from_utf8_lossy(&out.stdout);
    Ok(text.strip_prefix(prompt).unwrap_or(&text).trim().to_string())
}

// ── Helpers ───────────────────────────────────────────────────────────────────

fn messages_to_prompt(messages: &[ChatMessage]) -> String {
    let body: String = messages.iter().map(|m| match m.role.as_str() {
        "system"    => format!("### System:\n{}\n", m.content),
        "user"      => format!("### Human:\n{}\n", m.content),
        "assistant" => format!("### Assistant:\n{}\n", m.content),
        _           => format!("{}\n", m.content),
    }).collect();
    body + "### Assistant:\n"
}

fn completion_resp(model: &str, text: &str) -> Value {
    json!({ "id": format!("cmpl-{}", Uuid::new_v4()), "object": "text_completion", "model": model,
        "choices": [{ "text": text, "index": 0, "finish_reason": "stop" }] })
}
fn chat_resp(model: &str, content: &str) -> Value {
    json!({ "id": format!("chatcmpl-{}", Uuid::new_v4()), "object": "chat.completion", "model": model,
        "choices": [{ "index": 0, "message": { "role": "assistant", "content": content }, "finish_reason": "stop" }] })
}

fn respond_json(mut req: tiny_http::Request, code: u32, body: &Value) {
    let s = body.to_string();
    let _ = req.respond(Response::from_string(s).with_status_code(code)
        .with_header(Header::from_bytes(b"Content-Type", b"application/json").unwrap())
        .with_header(Header::from_bytes(b"Access-Control-Allow-Origin", b"*").unwrap()));
}
fn respond_html(mut req: tiny_http::Request, code: u32, html: &str) {
    let _ = req.respond(Response::from_string(html.to_string()).with_status_code(code)
        .with_header(Header::from_bytes(b"Content-Type", b"text/html; charset=utf-8").unwrap()));
}

fn print_banner(models: &[String], addr: &str, backend: &str, layers: i32) {
    println!("{}", "\n  voidkitty-llm — API server".cyan().bold());
    println!("{}", "  ─────────────────────────────────────".dimmed());
    for m in models { println!("  {}  {}", "model: ".dimmed(), m.white().bold()); }
    println!("  {}  {}",      "gpu:   ".dimmed(), backend.yellow());
    println!("  {}  {} layers", "offload:".dimmed(), layers.to_string().yellow());
    println!("  {}  http://{}\n", "addr:  ".dimmed(), addr.white().bold());
    println!("  {}", "Endpoints:".dimmed());
    println!("  {}  GET  /          Web UI",                    " ▸".green());
    println!("  {}  GET  /health",                              " ▸".green());
    println!("  {}  GET  /v1/models",                          " ▸".green());
    println!("  {}  POST /v1/completions      {}",             " ▸".green(), "[stream]".cyan());
    println!("  {}  POST /v1/chat/completions {}",             " ▸".green(), "[stream]".cyan());
    println!("\n  {} Press {} to stop.\n", "tip:".dimmed(), "Ctrl+C".yellow());
}

// ── Embedded Web UI ───────────────────────────────────────────────────────────

fn web_ui_html(model_options: &str, default_model: &str) -> String {
    format!(r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>voidkitty-llm</title>
<style>
  :root {{
    --bg: #0d0d0f; --surface: #16161a; --surface2: #1c1c22;
    --border: #2a2a35; --text: #e2e2e8; --muted: #7a7a8c;
    --accent: #7c6af7; --accent2: #5e4fe0; --green: #4ade80;
    --font: 'Inter', system-ui, sans-serif;
    --mono: 'JetBrains Mono', 'Fira Code', monospace;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ height: 100%; background: var(--bg); color: var(--text); font-family: var(--font); }}
  body {{ display: flex; flex-direction: column; height: 100dvh; }}

  /* Header */
  header {{
    display: flex; align-items: center; gap: 12px;
    padding: 14px 20px; border-bottom: 1px solid var(--border);
    background: var(--surface); flex-shrink: 0;
  }}
  .logo {{ display: flex; align-items: center; gap: 8px; font-weight: 700; font-size: 15px; }}
  .logo-icon {{ width: 26px; height: 26px; }}
  .badge {{ font-size: 10px; background: var(--accent); color: #fff;
            padding: 2px 7px; border-radius: 99px; font-weight: 600; letter-spacing: .4px; }}
  .model-select {{
    margin-left: auto; background: var(--surface2); border: 1px solid var(--border);
    color: var(--text); padding: 5px 10px; border-radius: 8px; font-size: 13px; cursor: pointer;
  }}

  /* Messages */
  #messages {{
    flex: 1; overflow-y: auto; padding: 24px 20px;
    display: flex; flex-direction: column; gap: 16px;
  }}
  .msg {{ display: flex; gap: 12px; max-width: 820px; width: 100%; }}
  .msg.user  {{ align-self: flex-end; flex-direction: row-reverse; }}
  .msg.assistant {{ align-self: flex-start; }}
  .avatar {{
    width: 32px; height: 32px; border-radius: 50%; flex-shrink: 0;
    display: flex; align-items: center; justify-content: center;
    font-size: 14px; font-weight: 700;
  }}
  .msg.user .avatar      {{ background: var(--accent);  color: #fff; }}
  .msg.assistant .avatar {{ background: var(--surface2); color: var(--accent); border: 1px solid var(--border); }}
  .bubble {{
    padding: 10px 14px; border-radius: 14px; font-size: 14px; line-height: 1.65;
    max-width: calc(100% - 44px); white-space: pre-wrap; word-break: break-word;
  }}
  .msg.user .bubble {{
    background: var(--accent2); color: #fff;
    border-bottom-right-radius: 4px;
  }}
  .msg.assistant .bubble {{
    background: var(--surface2); color: var(--text);
    border: 1px solid var(--border); border-bottom-left-radius: 4px;
  }}
  .bubble code {{
    background: rgba(255,255,255,.07); padding: 1px 5px;
    border-radius: 4px; font-family: var(--mono); font-size: 12.5px;
  }}
  .bubble pre {{
    background: #0a0a0c; border: 1px solid var(--border); border-radius: 8px;
    padding: 12px 14px; overflow-x: auto; margin: 8px 0;
  }}
  .bubble pre code {{ background: none; padding: 0; font-size: 13px; }}
  .cursor {{ display: inline-block; width: 8px; height: 14px;
             background: var(--accent); animation: blink .9s step-end infinite;
             vertical-align: text-bottom; margin-left: 2px; border-radius: 2px; }}
  @keyframes blink {{ 50% {{ opacity: 0; }} }}

  /* Empty state */
  #empty {{
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    flex: 1; gap: 10px; color: var(--muted); user-select: none; padding: 40px;
  }}
  #empty svg {{ opacity: .25; }}
  #empty h2 {{ font-size: 18px; color: var(--text); opacity: .7; font-weight: 600; }}
  #empty p  {{ font-size: 13px; text-align: center; max-width: 320px; line-height: 1.6; }}

  /* Input area */
  #input-area {{
    padding: 14px 20px 18px; border-top: 1px solid var(--border);
    background: var(--surface); flex-shrink: 0;
  }}
  .input-row {{ display: flex; gap: 10px; align-items: flex-end; max-width: 860px; margin: 0 auto; }}
  #prompt {{
    flex: 1; background: var(--surface2); border: 1px solid var(--border);
    color: var(--text); padding: 10px 14px; border-radius: 12px; resize: none;
    font-size: 14px; font-family: var(--font); line-height: 1.5; max-height: 160px;
    outline: none; transition: border-color .15s;
  }}
  #prompt:focus {{ border-color: var(--accent); }}
  #prompt::placeholder {{ color: var(--muted); }}
  #send-btn {{
    background: var(--accent); color: #fff; border: none; border-radius: 10px;
    width: 40px; height: 40px; cursor: pointer; flex-shrink: 0;
    display: flex; align-items: center; justify-content: center;
    transition: background .15s, transform .1s;
  }}
  #send-btn:hover  {{ background: var(--accent2); }}
  #send-btn:active {{ transform: scale(.94); }}
  #send-btn:disabled {{ opacity: .4; cursor: not-allowed; }}
  .params-row {{
    display: flex; gap: 10px; margin-top: 8px; align-items: center;
    max-width: 860px; margin: 8px auto 0; flex-wrap: wrap;
  }}
  .param-label {{ font-size: 11px; color: var(--muted); display: flex; align-items: center; gap: 5px; }}
  .param-label input {{ width: 54px; background: var(--surface2); border: 1px solid var(--border);
    color: var(--text); padding: 3px 7px; border-radius: 6px; font-size: 12px; text-align: center; }}
  #status {{ font-size: 11px; color: var(--muted); margin-left: auto; }}
</style>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
</head>
<body>

<header>
  <div class="logo">
    <svg class="logo-icon" viewBox="0 0 26 26" fill="none" xmlns="http://www.w3.org/2000/svg">
      <rect width="26" height="26" rx="7" fill="#7c6af7"/>
      <path d="M7 13c0-3.314 2.686-6 6-6s6 2.686 6 6" stroke="white" stroke-width="2" stroke-linecap="round"/>
      <circle cx="13" cy="16" r="2.5" fill="white"/>
      <circle cx="8.5" cy="15.5" r="1.5" fill="white" opacity=".5"/>
      <circle cx="17.5" cy="15.5" r="1.5" fill="white" opacity=".5"/>
    </svg>
    voidkitty-llm
  </div>
  <span class="badge">local</span>
  <select class="model-select" id="model-select">
    {model_options}
  </select>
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
    <h2>voidkitty-llm</h2>
    <p>Local LLM chat running on top of llama.cpp.<br>Select a model above and start chatting.</p>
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
const messagesEl  = document.getElementById('messages');
const emptyEl     = document.getElementById('empty');
const promptEl    = document.getElementById('prompt');
const sendBtn     = document.getElementById('send-btn');
const modelSelect = document.getElementById('model-select');
const maxTokensEl = document.getElementById('max-tokens');
const statusEl    = document.getElementById('status');

let history = []; // {{ role, content }}
let streaming = false;

// Auto-resize textarea
promptel: promptEl.addEventListener('input', () => {{
  promptEl.style.height = 'auto';
  promptEl.style.height = Math.min(promptEl.scrollHeight, 160) + 'px';
}});

promptEl.addEventListener('keydown', e => {{
  if (e.key === 'Enter' && !e.shiftKey) {{ e.preventDefault(); send(); }}
}});
sendBtn.addEventListener('click', send);

function appendMessage(role, content) {{
  emptyEl.style.display = 'none';
  const div = document.createElement('div');
  div.className = 'msg ' + role;
  div.innerHTML = `
    <div class="avatar">${{role === 'user' ? 'U' : '🐱'}}</div>
    <div class="bubble"></div>`;
  div.querySelector('.bubble').textContent = content;
  messagesEl.appendChild(div);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return div.querySelector('.bubble');
}}

function appendStreamBubble() {{
  emptyEl.style.display = 'none';
  const div = document.createElement('div');
  div.className = 'msg assistant';
  div.innerHTML = '<div class="avatar">🐱</div><div class="bubble"><span class="cursor"></span></div>';
  messagesEl.appendChild(div);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return div.querySelector('.bubble');
}}

async function send() {{
  const text = promptEl.value.trim();
  if (!text || streaming) return;

  appendMessage('user', text);
  history.push({{ role: 'user', content: text }});
  promptEl.value = '';
  promptEl.style.height = 'auto';

  const model    = modelSelect.value;
  const maxTok   = parseInt(maxTokensEl.value) || 512;
  streaming      = true;
  sendBtn.disabled = true;
  statusEl.textContent = 'generating...';

  const bubble = appendStreamBubble();
  let accumulated = '';

  try {{
    const resp = await fetch('/v1/chat/completions', {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify({{
        model,
        messages: history,
        max_tokens: maxTok,
        stream: true
      }})
    }});

    const reader = resp.body.getReader();
    const dec    = new TextDecoder();
    let buf = '';

    while (true) {{
      const {{ done, value }} = await reader.read();
      if (done) break;
      buf += dec.decode(value, {{ stream: true }});
      const lines = buf.split('\n');
      buf = lines.pop();
      for (const line of lines) {{
        if (!line.startsWith('data:')) continue;
        const raw = line.slice(5).trim();
        if (raw === '[DONE]') break;
        try {{
          const chunk = JSON.parse(raw);
          const delta = chunk.choices?.[0]?.delta?.content ?? '';
          accumulated += delta;
          // Remove cursor, update text, re-add cursor
          bubble.innerHTML = escapeHtml(accumulated) + '<span class="cursor"></span>';
          messagesEl.scrollTop = messagesEl.scrollHeight;
        }} catch (_) {{}}
      }}
    }}

    // Finalise: remove cursor
    bubble.textContent = accumulated;
    history.push({{ role: 'assistant', content: accumulated }});

  }} catch (err) {{
    bubble.textContent = '[Error: ' + err.message + ']';
  }} finally {{
    streaming = false;
    sendBtn.disabled = false;
    statusEl.textContent = '';
    promptEl.focus();
  }}
}}

function escapeHtml(s) {{
  return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}}

// Set default model
modelSelect.value = '{default_model}';
</script>
</body>
</html>
"#, model_options = model_options, default_model = default_model)
}
