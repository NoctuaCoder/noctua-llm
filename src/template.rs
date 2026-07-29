//! Chat prompt templates per model family.
//!
//! Detects the family from the model filename and formats the
//! messages slice into the appropriate raw prompt string.

#[derive(Debug, Clone, Copy)]
pub enum ChatTemplate {
    /// <|im_start|>role\ncontent<|im_end|>\n  (Qwen, Mistral-Instruct, etc.)
    ChatML,
    /// [INST] ... [/INST]  (Llama 2 / Code Llama)
    Llama2,
    /// <|start_header_id|>role<|end_header_id|>\ncontent<|eot_id|>  (Llama 3)
    Llama3,
    /// ### Human: / ### Assistant:  (legacy, Alpaca-ish)
    Alpaca,
}

#[derive(Debug, Clone)]
pub struct Message {
    pub role:    String,
    pub content: String,
}

impl ChatTemplate {
    /// Detect template from model filename (lowercase match).
    pub fn detect(model_filename: &str) -> Self {
        let f = model_filename.to_lowercase();
        if f.contains("llama-3") || f.contains("llama3") || f.contains("meta-llama-3") {
            return ChatTemplate::Llama3;
        }
        if f.contains("llama-2") || f.contains("llama2") || f.contains("codellama") {
            return ChatTemplate::Llama2;
        }
        if f.contains("mistral") || f.contains("qwen") || f.contains("chatml")
            || f.contains("phi-3") || f.contains("hermes") || f.contains("openhermes")
        {
            return ChatTemplate::ChatML;
        }
        // Default: ChatML is safer than Alpaca for most modern models
        ChatTemplate::ChatML
    }

    /// Format a slice of messages into the raw prompt expected by this template.
    pub fn format(&self, messages: &[Message]) -> String {
        match self {
            ChatTemplate::ChatML  => format_chatml(messages),
            ChatTemplate::Llama2  => format_llama2(messages),
            ChatTemplate::Llama3  => format_llama3(messages),
            ChatTemplate::Alpaca  => format_alpaca(messages),
        }
    }
}

// ── formatters ───────────────────────────────────────────────────────────────────

fn format_chatml(messages: &[Message]) -> String {
    let mut s = String::new();
    for m in messages {
        s.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n", m.role, m.content));
    }
    s.push_str("<|im_start|>assistant\n");
    s
}

fn format_llama2(messages: &[Message]) -> String {
    // System message gets special wrapping; user/assistant alternate.
    let mut s = String::new();
    let mut system = "";
    let mut pairs: Vec<(&str, &str)> = Vec::new();
    let mut pending_user: Option<&str> = None;

    for m in messages {
        match m.role.as_str() {
            "system" => system = &m.content,
            "user" => pending_user = Some(&m.content),
            "assistant" => {
                if let Some(u) = pending_user.take() {
                    pairs.push((u, &m.content));
                }
            }
            _ => {}
        }
    }

    for (i, (user, asst)) in pairs.iter().enumerate() {
        s.push_str("<s>[INST] ");
        if i == 0 && !system.is_empty() {
            s.push_str(&format!("<<SYS>>\n{}\n<</SYS>>\n\n", system));
        }
        s.push_str(user);
        s.push_str(" [/INST] ");
        s.push_str(asst);
        s.push_str(" </s>");
    }
    // Trailing user turn (no assistant yet)
    if let Some(u) = pending_user {
        s.push_str("<s>[INST] ");
        if pairs.is_empty() && !system.is_empty() {
            s.push_str(&format!("<<SYS>>\n{}\n<</SYS>>\n\n", system));
        }
        s.push_str(u);
        s.push_str(" [/INST]");
    }
    s
}

fn format_llama3(messages: &[Message]) -> String {
    let mut s = String::from("<|begin_of_text|>");
    for m in messages {
        s.push_str(&format!(
            "<|start_header_id|>{}<|end_header_id|>\n\n{}<|eot_id|>\n",
            m.role, m.content
        ));
    }
    s.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
    s
}

fn format_alpaca(messages: &[Message]) -> String {
    let body: String = messages.iter().map(|m| match m.role.as_str() {
        "system"    => format!("### System:\n{}\n", m.content),
        "user"      => format!("### Human:\n{}\n", m.content),
        "assistant" => format!("### Assistant:\n{}\n", m.content),
        _           => format!("{}\n", m.content),
    }).collect();
    body + "### Assistant:\n"
}
