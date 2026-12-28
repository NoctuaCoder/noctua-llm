//! Managed llama-server pool.
//!
//! Keeps one `llama-server` process alive per model.  On the first request
//! for a model the pool starts the server on a random free port and waits
//! for it to become ready (polls `/health`).  Subsequent requests reuse the
//! already-running process — no GGUF reload, no cold-start latency.
//!
//! Shutdown: when the pool is dropped (i.e. the main process exits) every
//! child process is killed via `Child::kill`.

use std::collections::HashMap;
use std::net::TcpListener;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const READY_TIMEOUT_SECS: u64 = 120;
const POLL_INTERVAL_MS: u64 = 200;

/// A single managed llama-server instance.
struct ManagedServer {
    child: Child,
    /// HTTP base URL, e.g. "http://127.0.0.1:41234"
    pub url: String,
}

impl Drop for ManagedServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Thread-safe pool: model filename → running server.
#[derive(Clone)]
pub struct ServerPool {
    inner: Arc<Mutex<HashMap<String, Arc<ManagedServer>>>>,
}

impl ServerPool {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Return the base URL for `model_name`, starting the server if needed.
    /// Blocks until the server is ready or the timeout expires.
    pub fn get_or_start(
        &self,
        model_name: &str,
        model_path: &std::path::Path,
        llama_bin: &str,
        ctx_size: u32,
        threads: u32,
        gpu_layers: i32,
    ) -> Result<String, String> {
        // Fast path: already running
        {
            let map = self.inner.lock().unwrap();
            if let Some(srv) = map.get(model_name) {
                return Ok(srv.url.clone());
            }
        }

        // Resolve llama-server binary (same prefix as llama-cli)
        let server_bin = resolve_server_bin(llama_bin);

        // Pick a free port
        let port = free_port().map_err(|e| format!("no free port: {}", e))?;
        let url = format!("http://127.0.0.1:{}", port);

        let child = Command::new(&server_bin)
            .args([
                "-m",
                model_path.to_str().unwrap_or(""),
                "--port",
                &port.to_string(),
                "--host",
                "127.0.0.1",
                "--ctx-size",
                &ctx_size.to_string(),
                "--threads",
                &threads.to_string(),
                "--n-gpu-layers",
                &gpu_layers.to_string(),
                "--log-disable",
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("failed to start {}: {}", server_bin, e))?;

        let srv = Arc::new(ManagedServer {
            child,
            url: url.clone(),
        });

        // Store immediately so concurrent requests don't race to start a second
        {
            let mut map = self.inner.lock().unwrap();
            map.insert(model_name.to_string(), Arc::clone(&srv));
        }

        // Poll /health until ready
        wait_for_ready(&url)?;

        Ok(url)
    }

    /// Stop (kill) a specific model's server and remove it from the pool.
    /// Next request will cold-start a new process.
    #[allow(dead_code)]
    pub fn evict(&self, model_name: &str) {
        let mut map = self.inner.lock().unwrap();
        map.remove(model_name);
    }

    /// List all currently running model names.
    #[allow(dead_code)]
    pub fn running(&self) -> Vec<String> {
        let map = self.inner.lock().unwrap();
        map.keys().cloned().collect()
    }
}

// ── helpers ────────────────────────────────────────────────────────────────────

/// Map "llama-cli" → "llama-server", handle full paths like
/// "/usr/local/bin/llama-cli" → "/usr/local/bin/llama-server".
fn resolve_server_bin(llama_bin: &str) -> String {
    // Try simple name substitution first
    let candidate = llama_bin
        .replace("llama-cli", "llama-server")
        .replace("llama-main", "llama-server");
    if candidate != llama_bin {
        return candidate;
    }
    // Fallback: look for "llama-server" on PATH
    "llama-server".to_string()
}

/// Bind to port 0 on loopback and return the OS-assigned port number.
fn free_port() -> Result<u16, String> {
    TcpListener::bind("127.0.0.1:0")
        .map(|l| l.local_addr().unwrap().port())
        .map_err(|e| e.to_string())
}

/// Block until `{url}/health` returns 200, or READY_TIMEOUT_SECS elapses.
fn wait_for_ready(url: &str) -> Result<(), String> {
    let health = format!("{}/health", url);
    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(READY_TIMEOUT_SECS);
    loop {
        match client.get(&health).send() {
            Ok(r) if r.status().is_success() => return Ok(()),
            _ => {}
        }
        if Instant::now() >= deadline {
            return Err(format!(
                "llama-server at {} did not become ready within {}s",
                url, READY_TIMEOUT_SECS
            ));
        }
        std::thread::sleep(Duration::from_millis(POLL_INTERVAL_MS));
    }
}
