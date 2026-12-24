//! Harmony-style chat prompt and ATEM tool-call formatting for Muse-Glimmer-1.5.
//!
//! Follows `Muse-Glimmer-1.5-30B-NVFP4/chat_template.jinja` verbatim:
//! - `<|begin_of_text|><|start|>system<|message|>...<|eot|>` with Meta system preamble,
//!   knowledge cutoff, optional instructions, optional ATEM tool schemas, reasoning strength
//!   (`low=8`, `medium=32`, `high=256`, `xhigh=512`), and valid recipients list;
//! - `<|start|>user<|message|>...<|eot|>`, `<|start|>tool <name><|message|><tool_output ...>`,
//!   `<|start|>assistant to=self|commentary|user|<tool_name><|message|>...<|eom|>`/`<|eot|>`;
//! - ends with `<|start|>assistant` to open generation.

use crate::error::ModelError;
use crate::inkling::prompt::{ContentPart, Effort, Message, Role, Tool, ToolCall, VideoSource};
use crate::muse_glimmer::config::MuseGlimmerConfig;
use crate::muse_glimmer::model::{escape_user_text, MuseGlimmerEffort};
use crate::qwen4::prompt::{EncodedMultimodal, ImageSpan, VideoSpan};
use crate::tokenizer::Tokenizer;
use serde_json::Value;

impl MuseGlimmerEffort {
    /// Maps a server-level `Effort` onto Muse-Glimmer's four supported reasoning levels.
    pub fn from_effort(e: Effort) -> Self {
        match e {
            Effort::None | Effort::Minimal | Effort::Low => Self::Low,
            Effort::Medium => Self::Medium,
            Effort::High => Self::High,
            Effort::XHigh => Self::Xhigh,
        }
    }
}

fn esc_header(value: &str) -> String {
    escape_user_text(value).replace(['\r', '\n'], " ")
}

fn esc_attr(value: &str) -> String {
    esc_header(value)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn normalize_instructions(text: &str) -> String {
    escape_user_text(text)
        .replace("Reasoning effort", "Reasoning strength")
        .replace("Reasoning Effort", "Reasoning Strength")
        .replace("reasoning effort", "reasoning strength")
        .replace("REASONING EFFORT", "REASONING STRENGTH")
}

fn render_fn_line(name: &str, fn_obj: &Value) -> String {
    let desc = fn_obj.get("description").and_then(Value::as_str).unwrap_or("");
    let params = fn_obj.get("parameters");
    let p_json = match params {
        Some(Value::Object(map)) if !map.is_empty() => {
            let mut s = serde_json::to_string(map).unwrap_or_else(|_| "{}".into());
            if !map.contains_key("additionalProperties") && s.ends_with('}') {
                s.pop();
                s.push_str(", \"additionalProperties\": false}");
            }
            s
        }
        Some(other) if !other.is_null() && !other.as_object().is_some_and(|m| m.is_empty()) => {
            serde_json::to_string(other).unwrap_or_else(|_| "{}".into())
        }
        _ => "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}".to_string(),
    };
    let name_json = serde_json::to_string(name).unwrap_or_else(|_| "\"\"".into());
    let desc_json = serde_json::to_string(desc).unwrap_or_else(|_| "\"\"".into());
    format!(
        "\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}",
        escape_user_text(&name_json),
        escape_user_text(&desc_json),
        escape_user_text(&p_json)
    )
}

fn render_tool_defs(tools: &[Tool]) -> String {
    let mut out = String::new();
    out.push_str(
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n",
    );
    out.push_str("You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n");
    out.push_str("<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n");
    out.push_str("String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n");
    out.push_str("Here are the functions available in JSONSchema format:\n");

    let mut fns = String::new();
    for tool in tools {
        let fn_obj = tool.definition.get("function").unwrap_or(&tool.definition);
        fns.push_str(&render_fn_line(&tool.name, fn_obj));
    }
    out.push_str("// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas");
    out.push_str(&fns);
    out.push_str("\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n");
    out.push_str("(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n");
    out.push_str("to=example_tool_name_1.example_function_name_1\n\n");
    out.push_str("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n");
    out.push_str("<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n");
    out.push_str("</atem:invoke>\n</atem:function_calls>\n\n");
    out.push_str("to=example_tool_name_2.example_function_name_2\n\n");
    out.push_str("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n");
    out.push_str("<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n");
    out.push_str("<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n");
    out.push_str("</atem:invoke>\n</atem:function_calls>\n\n");
    out.push_str("Tool Use Constraints:\n");
    out.push_str("You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.");
    out
}

fn render_valid_recipients(tools: &[Tool]) -> String {
    let mut recipients = vec!["\"self\"".to_string(), "\"commentary\"".to_string()];
    let mut out = String::new();
    out.push_str("Use the appropriate recipient for each message:\n\n");
    out.push_str("- \"self\": private reasoning and tool planning.\n");
    out.push_str("- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");
    if let Some(first) = tools.first() {
        recipients.push(format!("\"{}\"", esc_header(&format!("[func_name] (e.g., {})", first.name))));
        out.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    recipients.push("\"user\"".to_string());
    out.push_str("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n");
    out.push_str(&format!("\n# Valid recipients: {}.", recipients.join(", ")));
    out
}

fn render_atem(tc: &ToolCall) -> String {
    let mut out = format!("<atem:function_calls>\n<atem:invoke name=\"{}\">\n", esc_attr(&tc.name));
    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&tc.arguments) {
        for (k, v) in map {
            out.push_str(&format!("<atem:parameter name=\"{}\">", esc_attr(&k)));
            match v {
                Value::Bool(b) => out.push_str(if b { "true" } else { "false" }),
                Value::Null => out.push_str("null"),
                Value::String(s) => out.push_str(&escape_user_text(&s)),
                Value::Number(n) => out.push_str(&n.to_string()),
                other => out.push_str(&escape_user_text(&other.to_string())),
            }
            out.push_str("</atem:parameter>\n");
        }
    }
    out.push_str("</atem:invoke>\n</atem:function_calls>");
    out
}

fn resolve_tool_name(messages: &[Message], msg: &Message) -> String {
    if let Some(tcid) = msg.tool_call_id.as_deref() {
        for m in messages {
            for tc in &m.tool_calls {
                if tc.id == tcid {
                    return tc.name.clone();
                }
            }
        }
        if !tcid.is_empty() {
            return tcid.to_string();
        }
    }
    "tool".to_string()
}

fn render_turns(all_messages: &[Message], slice: &[Message], out: &mut String) {
    for (idx, msg) in slice.iter().enumerate() {
        let end_token = if idx + 1 < slice.len() && slice[idx + 1].role == msg.role { "<|eom|>" } else { "<|eot|>" };
        match msg.role {
            Role::System => {
                out.push_str("<|start|>system<|message|>");
                out.push_str(&escape_user_text(&msg.content));
                out.push_str("<|eot|>");
            }
            Role::User => {
                out.push_str("<|start|>user<|message|>");
                out.push_str(&escape_user_text(&msg.content));
                out.push_str("<|eot|>");
            }
            Role::Tool => {
                let tname = resolve_tool_name(all_messages, msg);
                out.push_str("<|start|>tool ");
                out.push_str(&esc_header(&tname));
                out.push_str("<|message|><tool_output name=\"");
                out.push_str(&esc_attr(&tname));
                out.push_str("\">\n");
                out.push_str(&escape_user_text(&msg.content));
                out.push_str("\n</tool_output><|eot|>");
            }
            Role::Assistant => {
                if let Some(ref r) = msg.reasoning {
                    if !r.is_empty() {
                        out.push_str("<|start|>assistant to=self<|message|>");
                        out.push_str(&escape_user_text(r));
                        out.push_str("<|eom|>");
                    }
                }
                let body = escape_user_text(&msg.content);
                if !msg.tool_calls.is_empty() {
                    if !body.is_empty() {
                        out.push_str("<|start|>assistant to=commentary<|message|>");
                        out.push_str(&body);
                        out.push_str("<|eom|>");
                    }
                    for (ti, tc) in msg.tool_calls.iter().enumerate() {
                        out.push_str("<|start|>assistant to=");
                        out.push_str(&esc_header(&tc.name));
                        out.push_str("<|message|>");
                        out.push_str(&render_atem(tc));
                        out.push_str(if ti + 1 == msg.tool_calls.len() { end_token } else { "<|eom|>" });
                    }
                } else if !body.is_empty() || msg.reasoning.as_deref().is_none_or(str::is_empty) {
                    out.push_str("<|start|>assistant to=user<|message|>");
                    out.push_str(&body);
                    out.push_str("<|eot|>");
                }
            }
        }
    }
}

/// Renders a full conversation into the Muse-Glimmer-1.5 Harmony prompt string, ending with
/// `<|start|>assistant` to begin generation.
pub fn render_chat(messages: &[Message], tools: &[Tool], effort: MuseGlimmerEffort) -> String {
    let (instructions, rest) = match messages.first() {
        Some(m) if m.role == Role::System => (Some(normalize_instructions(&m.content)), &messages[1..]),
        _ => (None, messages),
    };

    let mut parts: Vec<String> = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs".into(),
        "Knowledge cutoff: 2026-02-28.".into(),
    ];
    if let Some(ref ins) = instructions {
        if !ins.is_empty() {
            parts.push(ins.clone());
        }
    }
    if !tools.is_empty() {
        parts.push(render_tool_defs(tools));
    }
    if !instructions.as_deref().unwrap_or("").to_ascii_lowercase().contains("reasoning strength:") {
        parts.push(format!("Reasoning strength: {}.", effort.strength()));
    }
    parts.push(render_valid_recipients(tools));

    let mut out = String::new();
    out.push_str("<|begin_of_text|><|start|>system<|message|>");
    out.push_str(&parts.join("\n\n"));
    out.push_str("<|eot|>");
    render_turns(messages, rest, &mut out);
    out.push_str("<|start|>assistant");
    out
}

/// Renders only the new turns appended after an already-served assistant turn that ended with
/// `<|eot|>`, ending with `<|start|>assistant`.
pub fn render_more_turns_after(all_messages: &[Message], new_messages: &[Message]) -> String {
    let mut out = String::new();
    render_turns(all_messages, new_messages, &mut out);
    out.push_str("<|start|>assistant");
    out
}

/// Encodes a full Muse-Glimmer conversation to token IDs.
pub fn encode_chat(
    tok: &Tokenizer,
    messages: &[Message],
    tools: &[Tool],
    effort: MuseGlimmerEffort,
) -> Result<Vec<u32>, ModelError> {
    tok.encode(&render_chat(messages, tools, effort))
}

/// Encodes only newly appended turns after a completed assistant turn.
pub fn encode_more_turns_after(
    tok: &Tokenizer,
    all_messages: &[Message],
    new_messages: &[Message],
) -> Result<Vec<u32>, ModelError> {
    tok.encode(&render_more_turns_after(all_messages, new_messages))
}

/// Token layout for one preprocessed Muse-Glimmer video inside a prompt.
#[derive(Clone, Debug, PartialEq)]
pub struct MuseGlimmerVideoPromptLayout {
    /// One timestamp in seconds per temporal group (`grid.t` entries).
    pub timestamps: Vec<f64>,
    /// Merged vision tokens per temporal group (`(grid.h * grid.w) / merge_size^2`).
    pub tokens_per_group: usize,
}

/// Special token IDs used for Muse-Glimmer multimodal prompt expansion (`MuseGlimmerProcessor`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MuseGlimmerVisionTokens {
    pub image_token_id: u32,
    pub image_start_token_id: u32,
    pub image_end_token_id: u32,
    pub video_token_id: u32,
    pub video_start_token_id: u32,
    pub video_end_token_id: u32,
    pub video_sep_token_id: u32,
}

impl MuseGlimmerVisionTokens {
    /// Resolves the vision delimiter and placeholder token IDs from `cfg` and `tok`.
    pub fn resolve(cfg: &MuseGlimmerConfig, tok: &Tokenizer) -> Result<Self, ModelError> {
        let need = |s: &str| -> Result<u32, ModelError> {
            tok.token_id(s)
                .ok_or_else(|| ModelError::Format(format!("tokenizer is missing vision special token {s:?}")))
        };
        let image_token_id = match cfg.image_token_id {
            Some(id) => id,
            None => need("<|patch|>")?,
        };
        let video_token_id = match cfg.video_token_id {
            Some(id) => id,
            None => need("<|video|>")?,
        };
        Ok(Self {
            image_token_id,
            image_start_token_id: need("<|image_start|>")?,
            image_end_token_id: need("<|image_end|>")?,
            video_token_id,
            video_start_token_id: need("<|vid_start|>")?,
            video_end_token_id: need("<|vid_end|>")?,
            video_sep_token_id: need("<|vid_frame_separator|>")?,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_turns_multimodal(
    tok: &Tokenizer,
    vtoks: MuseGlimmerVisionTokens,
    all_messages: &[Message],
    slice: &[Message],
    token_offset: usize,
    out: &mut Vec<u32>,
    image_spans: &mut Vec<ImageSpan>,
    video_spans: &mut Vec<VideoSpan>,
    image_count_for: &mut impl FnMut(&[u8], [u8; 32]) -> Result<usize, ModelError>,
    video_layout_for: &mut impl FnMut(&VideoSource, [u8; 32]) -> Result<MuseGlimmerVideoPromptLayout, ModelError>,
) -> Result<(), ModelError> {
    for (idx, msg) in slice.iter().enumerate() {
        if !msg.has_media() {
            let mut s = String::new();
            render_turns(all_messages, &slice[idx..idx + 1], &mut s);
            // Fix `<|eom|>` vs `<|eot|>` when consecutive messages share role.
            if idx + 1 < slice.len() && slice[idx + 1].role == msg.role && s.ends_with("<|eot|>") {
                let n = s.len() - "<|eot|>".len();
                s.truncate(n);
                s.push_str("<|eom|>");
            }
            out.extend(tok.encode(&s)?);
            continue;
        }
        let (open, close) = match msg.role {
            Role::User => ("<|start|>user<|message|>".to_string(), "<|eot|>".to_string()),
            Role::Tool => {
                let tname = resolve_tool_name(all_messages, msg);
                (
                    format!(
                        "<|start|>tool {}<|message|><tool_output name=\"{}\">\n",
                        esc_header(&tname),
                        esc_attr(&tname)
                    ),
                    "\n</tool_output><|eot|>".to_string(),
                )
            }
            Role::System | Role::Assistant => {
                return Err(ModelError::Unsupported(
                    "media content is only supported in user and tool messages".into(),
                ));
            }
        };
        out.extend(tok.encode(&open)?);
        for part in &msg.parts {
            match part {
                ContentPart::Text(text) => {
                    if !text.is_empty() {
                        out.extend(tok.encode(&escape_user_text(text))?);
                    }
                }
                ContentPart::Image { bytes, sha256 } => {
                    let count = image_count_for(bytes, *sha256)?;
                    let start = token_offset + out.len();
                    out.push(vtoks.image_start_token_id);
                    out.extend(std::iter::repeat_n(vtoks.image_token_id, count));
                    out.push(vtoks.image_end_token_id);
                    let image_index = image_spans.len();
                    image_spans.push(ImageSpan { start, end: token_offset + out.len(), sha256: *sha256, image_index });
                }
                ContentPart::Video { source, sha256 } => {
                    let layout = video_layout_for(source, *sha256)?;
                    let start = token_offset + out.len();
                    out.push(vtoks.video_start_token_id);
                    let n_groups = layout.timestamps.len();
                    for (g, &ts) in layout.timestamps.iter().enumerate() {
                        let ts_str = format!("Time: {ts:.1}s");
                        out.extend(tok.encode(&ts_str)?);
                        out.extend(std::iter::repeat_n(vtoks.video_token_id, layout.tokens_per_group));
                        out.push(if g + 1 < n_groups { vtoks.video_sep_token_id } else { vtoks.video_end_token_id });
                    }
                    if n_groups == 0 {
                        out.push(vtoks.video_end_token_id);
                    }
                    let video_index = video_spans.len();
                    video_spans.push(VideoSpan { start, end: token_offset + out.len(), sha256: *sha256, video_index });
                }
            }
        }
        out.extend(tok.encode(&close)?);
    }
    Ok(())
}

/// Encodes a full multimodal Muse-Glimmer conversation into tokens + exact image/video spans.
#[allow(clippy::too_many_arguments)]
pub fn encode_chat_multimodal(
    tok: &Tokenizer,
    vtoks: MuseGlimmerVisionTokens,
    messages: &[Message],
    tools: &[Tool],
    effort: MuseGlimmerEffort,
    mut image_count_for: impl FnMut(&[u8], [u8; 32]) -> Result<usize, ModelError>,
    mut video_layout_for: impl FnMut(&VideoSource, [u8; 32]) -> Result<MuseGlimmerVideoPromptLayout, ModelError>,
) -> Result<EncodedMultimodal, ModelError> {
    let (instructions, rest) = match messages.first() {
        Some(m) if m.role == Role::System => {
            if m.has_media() {
                return Err(ModelError::Unsupported("media content is not supported in system messages".into()));
            }
            (Some(normalize_instructions(&m.content)), &messages[1..])
        }
        _ => (None, messages),
    };

    let mut parts: Vec<String> = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs".into(),
        "Knowledge cutoff: 2026-02-28.".into(),
    ];
    if let Some(ref ins) = instructions {
        if !ins.is_empty() {
            parts.push(ins.clone());
        }
    }
    if !tools.is_empty() {
        parts.push(render_tool_defs(tools));
    }
    if !instructions.as_deref().unwrap_or("").to_ascii_lowercase().contains("reasoning strength:") {
        parts.push(format!("Reasoning strength: {}.", effort.strength()));
    }
    parts.push(render_valid_recipients(tools));

    let header = format!("<|begin_of_text|><|start|>system<|message|>{}<|eot|>", parts.join("\n\n"));
    let mut tokens = tok.encode(&header)?;
    let mut image_spans = Vec::new();
    let mut video_spans = Vec::new();
    encode_turns_multimodal(
        tok,
        vtoks,
        messages,
        rest,
        0,
        &mut tokens,
        &mut image_spans,
        &mut video_spans,
        &mut image_count_for,
        &mut video_layout_for,
    )?;
    tokens.extend(tok.encode("<|start|>assistant")?);
    Ok(EncodedMultimodal { tokens, image_spans, video_spans })
}

/// Encodes newly appended multimodal turns after a completed assistant turn.
#[allow(clippy::too_many_arguments)]
pub fn encode_more_turns_after_multimodal(
    tok: &Tokenizer,
    vtoks: MuseGlimmerVisionTokens,
    all_messages: &[Message],
    new_messages: &[Message],
    token_offset: usize,
    mut image_count_for: impl FnMut(&[u8], [u8; 32]) -> Result<usize, ModelError>,
    mut video_layout_for: impl FnMut(&VideoSource, [u8; 32]) -> Result<MuseGlimmerVideoPromptLayout, ModelError>,
) -> Result<EncodedMultimodal, ModelError> {
    let mut tokens = Vec::new();
    let mut image_spans = Vec::new();
    let mut video_spans = Vec::new();
    encode_turns_multimodal(
        tok,
        vtoks,
        all_messages,
        new_messages,
        token_offset,
        &mut tokens,
        &mut image_spans,
        &mut video_spans,
        &mut image_count_for,
        &mut video_layout_for,
    )?;
    tokens.extend(tok.encode("<|start|>assistant")?);
    Ok(EncodedMultimodal { tokens, image_spans, video_spans })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::muse_glimmer::model::single_turn_prompt;
    use serde_json::json;

    #[test]
    fn render_chat_single_user_matches_single_turn_prompt() {
        let msgs = [Message::text(Role::User, "Hello world")];
        assert_eq!(
            render_chat(&msgs, &[], MuseGlimmerEffort::Low),
            single_turn_prompt("Hello world", MuseGlimmerEffort::Low)
        );
    }

    #[test]
    fn render_chat_handles_system_tools_reasoning_and_tool_outputs() {
        let tool = Tool {
            name: "get_weather".into(),
            definition: json!({
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Fetch weather",
                    "parameters": {
                        "type": "object",
                        "properties": { "city": { "type": "string" } },
                        "required": ["city"]
                    }
                }
            }),
        };
        let mut assistant = Message::text(Role::Assistant, "Checking now.");
        assistant.reasoning = Some("Need weather for Dublin.".into());
        assistant.tool_calls = vec![ToolCall {
            id: "call_0".into(),
            name: "get_weather".into(),
            arguments: r#"{"city":"Dublin"}"#.into(),
        }];
        let mut tool_msg = Message::text(Role::Tool, "12C, cloudy");
        tool_msg.tool_call_id = Some("call_0".into());

        let msgs = [
            Message::text(Role::System, "Be concise."),
            Message::text(Role::User, "Weather in Dublin?"),
            assistant,
            tool_msg,
        ];
        let rendered = render_chat(&msgs, &[tool], MuseGlimmerEffort::Medium);
        assert!(rendered.contains("Be concise."));
        assert!(rendered.contains("Reasoning strength: 32."));
        assert!(rendered.contains("\"name\": \"get_weather\""));
        assert!(rendered.contains("[func_name] (e.g., get_weather)"));
        assert!(rendered.contains("<|start|>assistant to=self<|message|>Need weather for Dublin.<|eom|>"));
        assert!(rendered.contains("<|start|>assistant to=commentary<|message|>Checking now.<|eom|>"));
        assert!(rendered.contains(
            "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Dublin</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>"
        ));
        assert!(rendered.contains(
            "<|start|>tool get_weather<|message|><tool_output name=\"get_weather\">\n12C, cloudy\n</tool_output><|eot|>"
        ));
        assert!(rendered.ends_with("<|start|>assistant"));
    }
}
