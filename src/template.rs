//! Chat prompt templates per model family.
//!
//! Detects the family from the model filename and formats the
//! messages slice into the appropriate raw prompt string.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatTemplate {
    /// <|im_start|>role\ncontent<|im_end|>\n  (Qwen 2.5/3, Mistral, Phi-3/4, SmolLM, etc.)
    ChatML,
    /// [INST] ... [/INST]  (Llama 2 / Code Llama)
    Llama2,
    /// <|start_header_id|>role<|end_header_id|>\n\ncontent<|eot_id|>  (Llama 3 / 3.1 / 3.2 / 3.3)
    Llama3,
    /// <start_of_turn>user\n...<end_of_turn>\n<start_of_turn>model\n  (Gemma 2 / Gemma 3)
    Gemma,
    /// <｜begin▁of▁sentence｜>...<｜User｜>...<｜Assistant｜>  (DeepSeek R1 / V2 / V3)
    DeepSeek,
    /// ### Human: / ### Assistant:  (legacy, Alpaca-ish)
    Alpaca,
}

#[derive(Debug, Clone)]
pub struct Message {
    pub role: String,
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
        if f.contains("gemma") {
            return ChatTemplate::Gemma;
        }
        if f.contains("deepseek") {
            return ChatTemplate::DeepSeek;
        }
        if f.contains("alpaca") {
            return ChatTemplate::Alpaca;
        }
        if f.contains("mistral")
            || f.contains("qwen")
            || f.contains("chatml")
            || f.contains("phi-3")
            || f.contains("phi-4")
            || f.contains("smollm")
            || f.contains("hermes")
            || f.contains("openhermes")
        {
            return ChatTemplate::ChatML;
        }
        // Default: ChatML is safer than Alpaca for most modern models
        ChatTemplate::ChatML
    }

    /// Format a slice of messages into the raw prompt expected by this template.
    pub fn format(&self, messages: &[Message]) -> String {
        match self {
            ChatTemplate::ChatML => format_chatml(messages),
            ChatTemplate::Llama2 => format_llama2(messages),
            ChatTemplate::Llama3 => format_llama3(messages),
            ChatTemplate::Gemma => format_gemma(messages),
            ChatTemplate::DeepSeek => format_deepseek(messages),
            ChatTemplate::Alpaca => format_alpaca(messages),
        }
    }
}

// ── formatters ───────────────────────────────────────────────────────────────────

fn format_chatml(messages: &[Message]) -> String {
    let mut s = String::new();
    for m in messages {
        s.push_str(&format!(
            "<|im_start|>{}\n{}<|im_end|>\n",
            m.role, m.content
        ));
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

fn format_gemma(messages: &[Message]) -> String {
    // Gemma uses "user" and "model" turns; prepend any system message to the first user turn.
    let mut s = String::new();
    let mut pending_system: Option<&str> = None;

    for m in messages {
        match m.role.as_str() {
            "system" => pending_system = Some(&m.content),
            "user" => {
                s.push_str("<start_of_turn>user\n");
                if let Some(sys) = pending_system.take() {
                    s.push_str(sys);
                    s.push_str("\n\n");
                }
                s.push_str(&m.content);
                s.push_str("<end_of_turn>\n");
            }
            "assistant" => {
                s.push_str(&format!(
                    "<start_of_turn>model\n{}<end_of_turn>\n",
                    m.content
                ));
            }
            _ => {}
        }
    }
    s.push_str("<start_of_turn>model\n");
    s
}

fn format_deepseek(messages: &[Message]) -> String {
    let mut s = String::from("<｜begin▁of▁sentence｜>");
    for m in messages {
        match m.role.as_str() {
            "system" => {
                s.push_str(&m.content);
                s.push('\n');
            }
            "user" => s.push_str(&format!("<｜User｜>{}", m.content)),
            "assistant" => s.push_str(&format!(
                "<｜Assistant｜>{}<｜end▁of▁sentence｜>",
                m.content
            )),
            _ => {}
        }
    }
    s.push_str("<｜Assistant｜>");
    s
}

fn format_alpaca(messages: &[Message]) -> String {
    let body: String = messages
        .iter()
        .map(|m| match m.role.as_str() {
            "system" => format!("### System:\n{}\n", m.content),
            "user" => format!("### Human:\n{}\n", m.content),
            "assistant" => format!("### Assistant:\n{}\n", m.content),
            _ => format!("{}\n", m.content),
        })
        .collect();
    body + "### Assistant:\n"
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(role: &str, content: &str) -> Message {
        Message {
            role: role.to_string(),
            content: content.to_string(),
        }
    }

    #[test]
    fn test_detect_model_families() {
        assert_eq!(
            ChatTemplate::detect("Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"),
            ChatTemplate::Llama3
        );
        assert_eq!(
            ChatTemplate::detect("codellama-7b-instruct.Q4_K_M.gguf"),
            ChatTemplate::Llama2
        );
        assert_eq!(
            ChatTemplate::detect("gemma-3-4b-it-Q4_K_M.gguf"),
            ChatTemplate::Gemma
        );
        assert_eq!(
            ChatTemplate::detect("DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf"),
            ChatTemplate::DeepSeek
        );
        assert_eq!(
            ChatTemplate::detect("Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf"),
            ChatTemplate::ChatML
        );
        assert_eq!(ChatTemplate::detect("alpaca-7b.gguf"), ChatTemplate::Alpaca);
        assert_eq!(
            ChatTemplate::detect("unknown-custom-model.gguf"),
            ChatTemplate::ChatML
        );
    }

    #[test]
    fn test_format_gemma_with_system() {
        let out = ChatTemplate::Gemma.format(&[msg("system", "Be concise."), msg("user", "Hello")]);
        assert_eq!(
            out,
            "<start_of_turn>user\nBe concise.\n\nHello<end_of_turn>\n<start_of_turn>model\n"
        );
    }

    #[test]
    fn test_format_deepseek() {
        let out = ChatTemplate::DeepSeek
            .format(&[msg("system", "You are helpful."), msg("user", "2+2?")]);
        assert_eq!(
            out,
            "<｜begin▁of▁sentence｜>You are helpful.\n<｜User｜>2+2?<｜Assistant｜>"
        );
    }

    #[test]
    fn test_format_chatml() {
        let out = ChatTemplate::ChatML.format(&[msg("user", "Hi")]);
        assert_eq!(
            out,
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn test_format_llama3() {
        let out = ChatTemplate::Llama3.format(&[msg("user", "Hi")]);
        assert_eq!(
            out,
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>\n<|start_header_id|>assistant<|end_header_id|>\n\n"
        );
    }
}
