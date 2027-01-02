//! The chat-completions request and its responses, as JSON.
//!
//! What is read from a request: `messages` (text, inline `image_url`, `video_url` and
//! `video` frame-array data URIs, assistant `tool_calls`, and `tool` results), `tools`
//! (function definitions), `tool_choice` (`auto` or `none`), `max_completion_tokens` or
//! `max_tokens`, `temperature`, `top_p`, `top_k`, `presence_penalty`, `thinking_budget`,
//! `seed`, `stop`, `stream`, `stream_options.include_usage`, `reasoning_effort`, and
//! `chat_template_kwargs.enable_thinking`. What is
//! refused, because answering without it would not be what was asked for: non-function
//! tools, forced `tool_choice`, more than one choice, remote media URLs, unsupported
//! content types. Everything else is ignored.

use crate::media::{hash_video_frames, parse_image_data_uri, parse_video_data_uri};
use dluth_model::inkling::prompt::{ContentPart, Effort, Message, Role, Tool, ToolCall, VideoSource};
use dluth_model::qwen4::{MAX_ENCODED_IMAGE_BYTES, MAX_ENCODED_VIDEO_BYTES};
use serde_json::{json, Value};

#[derive(Clone, Debug, PartialEq)]
pub struct ChatRequest {
    /// The name the client used for the model, echoed in the response.
    pub model: Option<String>,
    pub messages: Vec<Message>,
    pub tools: Vec<Tool>,
    pub max_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub min_p: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub thinking_budget: Option<usize>,
    pub seed: Option<u64>,
    pub stop: Vec<String>,
    pub stream: bool,
    pub include_usage: bool,
    pub effort: Option<Effort>,
}

fn parse_content(content: &Value, role: Role, role_name: &str) -> Result<(String, Vec<ContentPart>), String> {
    match content {
        Value::String(text) => Ok((text.clone(), Vec::new())),
        Value::Null => Ok((String::new(), Vec::new())),
        Value::Array(parts) => {
            let mut text_out = String::new();
            let mut parsed = Vec::with_capacity(parts.len());
            let mut has_media = false;
            for part in parts {
                let kind = part.get("type").and_then(Value::as_str).unwrap_or("text");
                match kind {
                    "text" | "input_text" => {
                        let Some(text) = part.get("text").and_then(Value::as_str) else {
                            return Err(format!("a {role_name} message has a {kind:?} part without a string `text`"));
                        };
                        text_out.push_str(text);
                        parsed.push(ContentPart::Text(text.to_string()));
                    }
                    "image_url" | "input_image" => {
                        if !matches!(role, Role::User | Role::Tool) {
                            return Err(format!(
                                "a {role_name} message has an `{kind}` part; image content is only supported in user and tool messages"
                            ));
                        }
                        let url = match part.get("image_url") {
                            Some(Value::String(s)) => s.as_str(),
                            Some(Value::Object(obj)) => obj
                                .get("url")
                                .and_then(Value::as_str)
                                .ok_or_else(|| format!("an `{kind}` part is missing its string `url`"))?,
                            _ => return Err(format!("an `{kind}` part is missing its `image_url` field")),
                        };
                        let (bytes, sha256) = parse_image_data_uri(url, MAX_ENCODED_IMAGE_BYTES)?;
                        parsed.push(ContentPart::Image { bytes, sha256 });
                        has_media = true;
                    }
                    "video_url" | "video" => {
                        if !matches!(role, Role::User | Role::Tool) {
                            return Err(format!(
                                "a {role_name} message has a `{kind}` part; video content is only supported in user and tool messages"
                            ));
                        }
                        let field = if kind == "video_url" {
                            part.get("video_url")
                        } else {
                            part.get("video").or_else(|| part.get("video_url"))
                        };
                        let (source, sha256) = match field {
                            Some(Value::String(s)) => {
                                let (bytes, extension, sha256) = parse_video_data_uri(s, MAX_ENCODED_VIDEO_BYTES)?;
                                (VideoSource::Container { bytes, extension }, sha256)
                            }
                            Some(Value::Object(obj)) => {
                                let url = obj
                                    .get("url")
                                    .and_then(Value::as_str)
                                    .ok_or_else(|| format!("a `{kind}` part is missing its string `url`"))?;
                                let (bytes, extension, sha256) = parse_video_data_uri(url, MAX_ENCODED_VIDEO_BYTES)?;
                                (VideoSource::Container { bytes, extension }, sha256)
                            }
                            Some(Value::Array(items)) => {
                                if items.is_empty() {
                                    return Err(format!("a `{kind}` part has an empty frame list"));
                                }
                                let fps_bits = match part.get("fps") {
                                    None | Some(Value::Null) => None,
                                    Some(v) => {
                                        let fps = v
                                            .as_f64()
                                            .filter(|f| f.is_finite() && *f > 0.0)
                                            .ok_or_else(|| {
                                                format!("a `{kind}` part has an invalid `fps`; a finite positive number is needed")
                                            })?;
                                        Some(fps.to_bits())
                                    }
                                };
                                let mut frames = Vec::with_capacity(items.len());
                                let mut total_bytes = 0usize;
                                for item in items {
                                    let url = match item {
                                        Value::String(s) => s.as_str(),
                                        Value::Object(obj) => obj
                                            .get("url")
                                            .and_then(Value::as_str)
                                            .ok_or_else(|| {
                                                format!("a `{kind}` frame entry is missing its string `url`")
                                            })?,
                                        _ => {
                                            return Err(format!(
                                                "a `{kind}` frame list entry must be a data:image/... URI string or object"
                                            ))
                                        }
                                    };
                                    let remaining = MAX_ENCODED_VIDEO_BYTES.saturating_sub(total_bytes);
                                    if remaining == 0 {
                                        return Err(format!(
                                            "decoded video frame list exceeds maximum size of {MAX_ENCODED_VIDEO_BYTES} bytes"
                                        ));
                                    }
                                    let (bytes, _) =
                                        parse_image_data_uri(url, MAX_ENCODED_IMAGE_BYTES.min(remaining))?;
                                    total_bytes += bytes.len();
                                    frames.push(bytes);
                                }
                                let sha256 = hash_video_frames(&frames, fps_bits);
                                (VideoSource::Frames { frames, fps_bits }, sha256)
                            }
                            _ => {
                                return Err(format!(
                                    "a `{kind}` part is missing its `{kind}` data URI or frame list"
                                ))
                            }
                        };
                        parsed.push(ContentPart::Video { source, sha256 });
                        has_media = true;
                    }
                    _ => {
                        return Err(format!(
                            "a {role_name} message has content of type {kind:?}; only text, image_url, video_url and video are supported"
                        ))
                    }
                }
            }
            if !has_media {
                parsed.clear();
            }
            Ok((text_out, parsed))
        }
        _ => Err(format!("the content of a {role_name} message is neither text nor a list of parts")),
    }
}

fn number<T>(root: &Value, name: &str, read: impl Fn(&Value) -> Option<T>) -> Result<Option<T>, String> {
    match root.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => read(value).map(Some).ok_or_else(|| format!("`{name}` is not a number this field takes")),
    }
}

/// Reads a `reasoning_effort` value accepted by any model the server runs.
/// `"off"` is Qwen4's name for no thinking and maps to `Effort::None`.
pub fn parse_effort(name: &str) -> Result<Effort, String> {
    if name == "off" {
        return Ok(Effort::None);
    }
    Effort::parse(name)
        .map_err(|_| format!("reasoning effort {name:?}; use off, none, minimal, low, medium, high, xhigh or max"))
}

fn parse_tool_calls(value: &Value) -> Result<Vec<ToolCall>, String> {
    let Some(items) = value.as_array() else {
        return Err("`tool_calls` must be a list".into());
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let Some(obj) = item.as_object() else {
            return Err("an entry in `tool_calls` is not a JSON object".into());
        };
        if let Some(kind) = obj.get("type").and_then(Value::as_str) {
            if kind != "function" {
                return Err(format!("tool call of type {kind:?}; only \"function\" is supported"));
            }
        }
        let id = match obj.get("id") {
            None | Some(Value::Null) => String::new(),
            Some(Value::String(s)) => s.clone(),
            Some(_) => return Err("`tool_calls[].id` must be a string".into()),
        };
        let Some(func) = obj.get("function").and_then(Value::as_object) else {
            return Err("an entry in `tool_calls` is missing its `function` object".into());
        };
        let Some(name) = func.get("name").and_then(Value::as_str).filter(|s| !s.is_empty()) else {
            return Err("a tool call's `function.name` is missing or empty".into());
        };
        let arguments = match func.get("arguments") {
            None | Some(Value::Null) => String::new(),
            Some(Value::String(s)) => s.clone(),
            Some(other) => other.to_string(),
        };
        out.push(ToolCall { id, name: name.to_string(), arguments });
    }
    Ok(out)
}

fn parse_tools(root: &Value) -> Result<Vec<Tool>, String> {
    let items = match root.get("tools") {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::Array(items)) => items,
        Some(_) => return Err("`tools` must be a list".into()),
    };
    let mut tools = Vec::with_capacity(items.len());
    for item in items {
        let Some(obj) = item.as_object() else {
            return Err("an entry in `tools` is not a JSON object".into());
        };
        let kind = obj.get("type").and_then(Value::as_str).unwrap_or("");
        if kind != "function" {
            return Err(format!("tool of type {kind:?}; only \"function\" tools are supported"));
        }
        let Some(func) = obj.get("function").and_then(Value::as_object) else {
            return Err("a tool is missing its `function` object".into());
        };
        let Some(name) = func.get("name").and_then(Value::as_str).filter(|s| !s.is_empty()) else {
            return Err("a tool's `function.name` is missing or empty".into());
        };
        tools.push(Tool { name: name.to_string(), definition: item.clone() });
    }
    Ok(tools)
}

/// Reads a chat-completions request. The error is a sentence for the client.
pub fn parse_chat(body: &[u8]) -> Result<ChatRequest, String> {
    let root: Value = serde_json::from_slice(body).map_err(|e| format!("the body is not JSON: {e}"))?;
    if !root.is_object() {
        return Err("the body is not a JSON object".into());
    }
    let Some(list) = root.get("messages").and_then(Value::as_array) else {
        return Err("`messages` is missing or not a list".into());
    };
    if list.is_empty() {
        return Err("`messages` is empty".into());
    }
    let mut messages = Vec::with_capacity(list.len());
    for entry in list {
        let name = entry.get("role").and_then(Value::as_str).unwrap_or("");
        let role = match name {
            "system" | "developer" => Role::System,
            "user" => Role::User,
            "assistant" => Role::Assistant,
            "tool" => Role::Tool,
            other => {
                return Err(format!("a message has the role {other:?}; system, user, assistant and tool are supported"))
            }
        };
        let tool_calls = match entry.get("tool_calls") {
            None | Some(Value::Null) => Vec::new(),
            Some(v) => {
                let parsed = parse_tool_calls(v)?;
                if !parsed.is_empty() && role != Role::Assistant {
                    return Err(format!("a {name} message cannot carry `tool_calls`"));
                }
                parsed
            }
        };
        let tool_call_id = match entry.get("tool_call_id") {
            None | Some(Value::Null) => None,
            Some(Value::String(id)) => Some(id.clone()),
            Some(_) => return Err("`tool_call_id` must be a string".into()),
        };
        let (content, parts) = parse_content(entry.get("content").unwrap_or(&Value::Null), role, name)?;
        let reasoning = entry
            .get("reasoning_content")
            .or_else(|| entry.get("reasoning"))
            .and_then(Value::as_str)
            .map(str::to_string);
        messages.push(Message { role, content, parts, reasoning, tool_calls, tool_call_id });
    }
    let mut tools = parse_tools(&root)?;
    match root.get("tool_choice") {
        None | Some(Value::Null) => {}
        Some(Value::String(choice)) if choice == "auto" => {}
        Some(Value::String(choice)) if choice == "none" => tools.clear(),
        Some(_) => return Err("`tool_choice` only supports \"auto\" and \"none\"".into()),
    }
    if root.get("n").and_then(Value::as_u64).is_some_and(|n| n != 1) {
        return Err("`n` other than 1 is not supported".into());
    }
    let count = |v: &Value| v.as_u64().and_then(|n| usize::try_from(n).ok());
    let max_tokens = match number(&root, "max_completion_tokens", count)? {
        Some(n) => Some(n),
        None => number(&root, "max_tokens", count)?,
    };
    let real = |v: &Value| v.as_f64().map(|f| f as f32).filter(|f| f.is_finite() && *f >= 0.0);
    let unit = |v: &Value| v.as_f64().map(|f| f as f32).filter(|f| f.is_finite() && (0.0..=1.0).contains(f));
    let penalty = |v: &Value| v.as_f64().map(|f| f as f32).filter(|f| f.is_finite() && (-2.0..=2.0).contains(f));
    let stop = match root.get("stop") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(one)) => vec![one.clone()],
        Some(Value::Array(many)) => many
            .iter()
            .map(|s| s.as_str().map(str::to_string).ok_or("`stop` holds something that is not a string"))
            .collect::<Result<_, _>>()?,
        Some(_) => return Err("`stop` is neither a string nor a list of strings".into()),
    };
    let mut effort = match root.get("reasoning_effort") {
        None | Some(Value::Null) => None,
        Some(Value::String(name)) => Some(parse_effort(name)?),
        Some(_) => return Err("`reasoning_effort` is not a string".into()),
    };
    if let Some(kwargs) = root.get("chat_template_kwargs").filter(|v| !v.is_null()) {
        let Some(obj) = kwargs.as_object() else {
            return Err("`chat_template_kwargs` is not a JSON object".into());
        };
        if let Some(flag) = obj.get("enable_thinking").filter(|v| !v.is_null()) {
            let Some(enabled) = flag.as_bool() else {
                return Err("`chat_template_kwargs.enable_thinking` is not a boolean".into());
            };
            if effort.is_none() {
                effort = Some(if enabled { Effort::High } else { Effort::None });
            }
        }
    }
    Ok(ChatRequest {
        model: root.get("model").and_then(Value::as_str).map(str::to_string),
        messages,
        tools,
        max_tokens,
        temperature: number(&root, "temperature", real)?,
        top_p: number(&root, "top_p", real)?,
        top_k: number(&root, "top_k", count)?,
        min_p: number(&root, "min_p", unit)?,
        presence_penalty: number(&root, "presence_penalty", penalty)?,
        thinking_budget: number(&root, "thinking_budget", count)?,
        seed: number(&root, "seed", Value::as_u64)?,
        stop,
        stream: root.get("stream").and_then(Value::as_bool).unwrap_or(false),
        include_usage: root
            .get("stream_options")
            .and_then(|o| o.get("include_usage"))
            .and_then(Value::as_bool)
            .unwrap_or(false),
        effort,
    })
}

/// Token counts of a finished request, and what the engine did to answer it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    /// Generated tokens produced inside the reasoning/thinking channel.
    pub reasoning_tokens: usize,
    /// Tokens of the prompt that were not read again, because the model still held them.
    pub reused_tokens: usize,
    pub sweeps: usize,
    pub guessed: usize,
    pub guessed_right: usize,
    pub prompt_seconds: f64,
    pub generation_seconds: f64,
}

impl Usage {
    pub fn json(&self) -> Value {
        json!({
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "prompt_tokens_details": {"cached_tokens": self.reused_tokens},
            "completion_tokens_details": {"reasoning_tokens": self.reasoning_tokens},
            "dluth": {
                "sweeps": self.sweeps,
                "guessed": self.guessed,
                "guessed_right": self.guessed_right,
                "prompt_seconds": self.prompt_seconds,
                "generation_seconds": self.generation_seconds,
            },
        })
    }
}

/// What every response to one request has in common.
#[derive(Clone, Debug)]
pub struct Envelope {
    pub id: String,
    pub model: String,
    pub created: u64,
}

/// The whole answer in one response.
pub fn completion(
    e: &Envelope,
    content: &str,
    reasoning: &str,
    tool_calls: &[ToolCall],
    finish: &str,
    usage: &Usage,
) -> String {
    let mut message = if tool_calls.is_empty() {
        json!({"role": "assistant", "content": content})
    } else {
        let calls: Vec<Value> = tool_calls
            .iter()
            .map(|tc| {
                json!({
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments},
                })
            })
            .collect();
        let body = if content.is_empty() { Value::Null } else { json!(content) };
        json!({"role": "assistant", "content": body, "tool_calls": calls})
    };
    if !reasoning.is_empty() {
        message["reasoning_content"] = json!(reasoning);
    }
    json!({
        "id": e.id,
        "object": "chat.completion",
        "created": e.created,
        "model": e.model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": usage.json(),
    })
    .to_string()
}

/// A streamed delta carrying one validated tool call.
pub fn tool_call_delta(index: usize, call: &ToolCall) -> Value {
    json!({
        "tool_calls": [{
            "index": index,
            "id": call.id,
            "type": "function",
            "function": {"name": call.name, "arguments": call.arguments},
        }]
    })
}

/// One event of a streamed answer: a piece of the message, or (with `finish`) its end.
pub fn chunk(e: &Envelope, delta: Value, finish: Option<&str>) -> String {
    json!({
        "id": e.id,
        "object": "chat.completion.chunk",
        "created": e.created,
        "model": e.model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    })
    .to_string()
}

/// The last event of a streamed answer when the client asked for the usage: no choices.
pub fn usage_chunk(e: &Envelope, usage: &Usage) -> String {
    json!({
        "id": e.id,
        "object": "chat.completion.chunk",
        "created": e.created,
        "model": e.model,
        "choices": [],
        "usage": usage.json(),
    })
    .to_string()
}

pub fn error(message: &str, kind: &str, code: &str) -> String {
    json!({"error": {"message": message, "type": kind, "code": code}}).to_string()
}

/// Static capabilities advertised for the served model in `GET /v1/models`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ModelCapabilities {
    pub tools: bool,
    pub vision: bool,
    pub video: bool,
    pub reasoning: bool,
}

/// Metadata describing the served model returned by `GET /v1/models`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelInfo {
    pub id: String,
    pub context_length: usize,
    pub capabilities: ModelCapabilities,
}

pub fn models(info: &ModelInfo, created: u64) -> String {
    json!({
        "object": "list",
        "data": [{
            "id": info.id,
            "object": "model",
            "created": created,
            "owned_by": "dluth",
            "context_length": info.context_length,
            "capabilities": {
                "tools": info.capabilities.tools,
                "vision": info.capabilities.vision,
                "video": info.capabilities.video,
                "reasoning": info.capabilities.reasoning,
            }
        }]
    })
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(text: &str) -> Result<ChatRequest, String> {
        parse_chat(text.as_bytes())
    }

    #[test]
    fn a_full_request_is_read() {
        let r = parse(
            r#"{"model":"m","messages":[
                {"role":"developer","content":"S"},
                {"role":"user","content":[{"type":"text","text":"a"},{"text":"b"}]},
                {"role":"assistant","content":null,"reasoning_content":"hm"},
                {"role":"user","content":"c"}],
               "max_tokens":5,"max_completion_tokens":7,"temperature":0,"top_p":0.5,"top_k":20,"min_p":0.05,
               "presence_penalty":1.5,"thinking_budget":512,"seed":9,
               "stop":["x","y"],"stream":true,"stream_options":{"include_usage":true},
               "reasoning_effort":"low","unknown":{"ignored":true},"tools":[],"n":1}"#,
        )
        .unwrap();
        assert_eq!(r.model.as_deref(), Some("m"));
        let roles: Vec<Role> = r.messages.iter().map(|m| m.role).collect();
        assert_eq!(roles, [Role::System, Role::User, Role::Assistant, Role::User]);
        assert_eq!(r.messages[1].content, "ab");
        assert_eq!((r.messages[2].content.as_str(), r.messages[2].reasoning.as_deref()), ("", Some("hm")));
        assert_eq!(
            (r.max_tokens, r.temperature, r.top_p, r.top_k, r.min_p, r.presence_penalty, r.thinking_budget, r.seed),
            (Some(7), Some(0.0), Some(0.5), Some(20), Some(0.05), Some(1.5), Some(512), Some(9))
        );
        assert_eq!(r.stop, ["x", "y"]);
        assert!(r.stream && r.include_usage);
        assert_eq!(r.effort, Some(Effort::Low));
    }

    #[test]
    fn a_minimal_request_has_no_settings() {
        let r = parse(r#"{"messages":[{"role":"user","content":"hi"}],"stop":"END","max_tokens":3}"#).unwrap();
        assert_eq!((r.model, r.temperature, r.top_p, r.seed, r.effort), (None, None, None, None, None));
        assert_eq!((r.max_tokens, r.stop, r.stream, r.include_usage), (Some(3), vec!["END".to_string()], false, false));
        let off = parse(r#"{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"off"}"#).unwrap();
        assert_eq!(off.effort, Some(Effort::None));
    }

    #[test]
    fn tools_and_tool_messages_are_read() {
        let r = parse(
            r#"{"messages":[
                {"role":"user","content":"weather?"},
                {"role":"assistant","content":null,"tool_calls":[
                    {"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Boston\"}"}}
                ]},
                {"role":"tool","tool_call_id":"call_1","content":"12C"}],
               "tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object"}}}],
               "tool_choice":"auto"}"#,
        )
        .unwrap();
        assert_eq!(r.tools.len(), 1);
        assert_eq!(r.tools[0].name, "get_weather");
        assert_eq!(r.messages[1].tool_calls.len(), 1);
        assert_eq!(r.messages[1].tool_calls[0].id, "call_1");
        assert_eq!(r.messages[1].tool_calls[0].name, "get_weather");
        assert_eq!(r.messages[2].role, Role::Tool);
        assert_eq!(r.messages[2].tool_call_id.as_deref(), Some("call_1"));
        assert_eq!(r.messages[2].content, "12C");

        let none = parse(
            r#"{"messages":[{"role":"user","content":"hi"}],
               "tools":[{"type":"function","function":{"name":"f"}}],
               "tool_choice":"none"}"#,
        )
        .unwrap();
        assert!(none.tools.is_empty());
    }

    #[test]
    fn image_url_and_input_image_parts_are_parsed_and_remote_urls_refused() {
        let r = parse(
            r#"{"messages":[{"role":"user","content":[
                {"type":"text","text":"before "},
                {"type":"image_url","image_url":{"url":"data:image/png;base64,Zm9v","detail":"high"}},
                {"type":"text","text":" middle "},
                {"type":"input_image","image_url":"data:image/jpeg;base64,YmFy"}
            ]}]}"#,
        )
        .unwrap();
        assert_eq!(r.messages.len(), 1);
        assert_eq!(r.messages[0].content, "before  middle ");
        assert!(r.messages[0].has_media());
        assert_eq!(r.messages[0].parts.len(), 4);
        assert_eq!(r.messages[0].parts[0], ContentPart::Text("before ".into()));
        assert_eq!(
            r.messages[0].parts[1],
            ContentPart::Image { bytes: b"foo".to_vec(), sha256: crate::media::sha256(b"foo") }
        );
        assert_eq!(r.messages[0].parts[2], ContentPart::Text(" middle ".into()));
        assert_eq!(
            r.messages[0].parts[3],
            ContentPart::Image { bytes: b"bar".to_vec(), sha256: crate::media::sha256(b"bar") }
        );

        // Remote URLs must be refused (server makes no outgoing connections).
        let remote = parse(
            r#"{"messages":[{"role":"user","content":[
                {"type":"image_url","image_url":{"url":"https://example.com/cat.png"}}
            ]}]}"#,
        )
        .unwrap_err();
        assert!(remote.contains("remote image URLs"), "{remote}");

        // System and assistant messages cannot carry images.
        let sys = parse(
            r#"{"messages":[{"role":"system","content":[
                {"type":"image_url","image_url":{"url":"data:image/png;base64,Zm9v"}}
            ]}]}"#,
        )
        .unwrap_err();
        assert!(sys.contains("user and tool"), "{sys}");
    }

    #[test]
    fn video_url_and_video_frame_array_parts_are_parsed_and_remote_urls_refused() {
        let r = parse(
            r#"{"messages":[{"role":"user","content":[
                {"type":"video_url","video_url":{"url":"data:video/mp4;base64,Zm9v"}},
                {"type":"text","text":" then "},
                {"type":"video","video":[
                    "data:image/png;base64,Zm9v",
                    {"url":"data:image/png;base64,YmFy"}
                ],"fps":2.0}
            ]}]}"#,
        )
        .unwrap();
        assert_eq!(r.messages[0].content, " then ");
        assert!(r.messages[0].has_media());
        assert_eq!(r.messages[0].parts.len(), 3);
        assert_eq!(
            r.messages[0].parts[0],
            ContentPart::Video {
                source: VideoSource::Container { bytes: b"foo".to_vec(), extension: "mp4".into() },
                sha256: crate::media::sha256(b"foo"),
            }
        );
        let expected_frames = vec![b"foo".to_vec(), b"bar".to_vec()];
        let expected_fps = Some(2.0_f64.to_bits());
        assert_eq!(
            r.messages[0].parts[2],
            ContentPart::Video {
                source: VideoSource::Frames { frames: expected_frames.clone(), fps_bits: expected_fps },
                sha256: crate::media::hash_video_frames(&expected_frames, expected_fps),
            }
        );

        let remote = parse(
            r#"{"messages":[{"role":"user","content":[
                {"type":"video_url","video_url":{"url":"https://example.com/clip.mp4"}}
            ]}]}"#,
        )
        .unwrap_err();
        assert!(remote.contains("remote video URLs"), "{remote}");

        let remote_frame = parse(
            r#"{"messages":[{"role":"user","content":[
                {"type":"video","video":["https://example.com/frame.png"]}
            ]}]}"#,
        )
        .unwrap_err();
        assert!(remote_frame.contains("remote image URLs"), "{remote_frame}");

        let empty = parse(r#"{"messages":[{"role":"user","content":[{"type":"video","video":[]}]}]}"#).unwrap_err();
        assert!(empty.contains("empty frame list"), "{empty}");

        let bad_fps = parse(
            r#"{"messages":[{"role":"user","content":[
                {"type":"video","video":["data:image/png;base64,Zm9v"],"fps":0}
            ]}]}"#,
        )
        .unwrap_err();
        assert!(bad_fps.contains("fps"), "{bad_fps}");

        let sys = parse(
            r#"{"messages":[{"role":"system","content":[
                {"type":"video_url","video_url":{"url":"data:video/mp4;base64,Zm9v"}}
            ]}]}"#,
        )
        .unwrap_err();
        assert!(sys.contains("user and tool"), "{sys}");
    }

    #[test]
    fn what_cannot_be_answered_as_asked_is_refused_in_words() {
        for (body, word) in [
            ("not json", "not JSON"),
            ("[1]", "not a JSON object"),
            ("{}", "`messages`"),
            (r#"{"messages":[]}"#, "empty"),
            (r#"{"messages":[{"role":"moderator","content":"x"}]}"#, "\"moderator\""),
            (r#"{"messages":[{"content":"x"}]}"#, "role"),
            (r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{}}]}]}"#, "image_url"),
            (r#"{"messages":[{"role":"user","content":7}]}"#, "neither text"),
            (r#"{"messages":[{"role":"assistant","content":"","tool_calls":[{"id":"1"}]}]}"#, "`function`"),
            (
                r#"{"messages":[{"role":"user","content":"","tool_calls":[{"id":"1","type":"function","function":{"name":"f"}}]}]}"#,
                "`tool_calls`",
            ),
            (r#"{"messages":[{"role":"user","content":"x"}],"tools":[{"type":"function"}]}"#, "`function`"),
            (r#"{"messages":[{"role":"user","content":"x"}],"tools":[{"type":"code_interpreter"}]}"#, "function"),
            (r#"{"messages":[{"role":"user","content":"x"}],"tool_choice":"required"}"#, "`tool_choice`"),
            (r#"{"messages":[{"role":"user","content":"x"}],"n":2}"#, "`n`"),
            (r#"{"messages":[{"role":"user","content":"x"}],"temperature":-1}"#, "`temperature`"),
            (r#"{"messages":[{"role":"user","content":"x"}],"top_k":-1}"#, "`top_k`"),
            (r#"{"messages":[{"role":"user","content":"x"}],"min_p":-0.1}"#, "`min_p`"),
            (r#"{"messages":[{"role":"user","content":"x"}],"min_p":1.1}"#, "`min_p`"),
            (r#"{"messages":[{"role":"user","content":"x"}],"presence_penalty":2.5}"#, "`presence_penalty`"),
            (r#"{"messages":[{"role":"user","content":"x"}],"presence_penalty":-2.5}"#, "`presence_penalty`"),
            (r#"{"messages":[{"role":"user","content":"x"}],"thinking_budget":-1}"#, "`thinking_budget`"),
            (r#"{"messages":[{"role":"user","content":"x"}],"max_tokens":"many"}"#, "`max_tokens`"),
            (r#"{"messages":[{"role":"user","content":"x"}],"stop":[1]}"#, "`stop`"),
            (r#"{"messages":[{"role":"user","content":"x"}],"reasoning_effort":"extreme"}"#, "extreme"),
            (r#"{"messages":[{"role":"user","content":"x"}],"chat_template_kwargs":"no"}"#, "`chat_template_kwargs`"),
            (
                r#"{"messages":[{"role":"user","content":"x"}],"chat_template_kwargs":{"enable_thinking":"yes"}}"#,
                "`chat_template_kwargs.enable_thinking`",
            ),
        ] {
            let e = parse(body).unwrap_err();
            assert!(e.contains(word), "{body}: {e}");
        }
    }

    #[test]
    fn chat_template_kwargs_enable_thinking_maps_to_effort_and_yields_to_reasoning_effort() {
        let off =
            parse(r#"{"messages":[{"role":"user","content":"x"}],"chat_template_kwargs":{"enable_thinking":false}}"#)
                .unwrap();
        assert_eq!(off.effort, Some(Effort::None));

        let on =
            parse(r#"{"messages":[{"role":"user","content":"x"}],"chat_template_kwargs":{"enable_thinking":true}}"#)
                .unwrap();
        assert_eq!(on.effort, Some(Effort::High));

        let explicit = parse(
            r#"{"messages":[{"role":"user","content":"x"}],"reasoning_effort":"low","chat_template_kwargs":{"enable_thinking":false}}"#,
        )
        .unwrap();
        assert_eq!(explicit.effort, Some(Effort::Low));
    }

    #[test]
    fn responses_are_the_shapes_clients_expect() {
        let e = Envelope { id: "chatcmpl-1".into(), model: "m".into(), created: 5 };
        let usage =
            Usage { prompt_tokens: 3, completion_tokens: 4, reasoning_tokens: 2, reused_tokens: 2, ..Usage::default() };
        let v: Value = serde_json::from_str(&completion(&e, "hi \"you\"\n", "thought", &[], "stop", &usage)).unwrap();
        assert_eq!(v["object"], "chat.completion");
        assert_eq!(v["choices"][0]["message"]["content"], "hi \"you\"\n");
        assert_eq!(v["choices"][0]["message"]["reasoning_content"], "thought");
        assert_eq!(v["choices"][0]["finish_reason"], "stop");
        assert_eq!(
            (
                v["usage"]["total_tokens"].as_u64(),
                v["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64(),
                v["usage"]["completion_tokens_details"]["reasoning_tokens"].as_u64(),
            ),
            (Some(7), Some(2), Some(2))
        );
        let v: Value = serde_json::from_str(&completion(&e, "x", "", &[], "length", &usage)).unwrap();
        assert!(v["choices"][0]["message"].get("reasoning_content").is_none());
        let call =
            ToolCall { id: "call_1_0".into(), name: "get_weather".into(), arguments: r#"{"city":"Boston"}"#.into() };
        let v: Value =
            serde_json::from_str(&completion(&e, "", "checking", std::slice::from_ref(&call), "tool_calls", &usage))
                .unwrap();
        assert!(v["choices"][0]["message"]["content"].is_null());
        assert_eq!(v["choices"][0]["message"]["tool_calls"][0]["id"], "call_1_0");
        assert_eq!(v["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "get_weather");
        assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
        let td = tool_call_delta(0, &call);
        assert_eq!(td["tool_calls"][0]["index"], 0);
        assert_eq!(td["tool_calls"][0]["function"]["arguments"], r#"{"city":"Boston"}"#);

        let text = chunk(&e, json!({"content": "a\nb"}), None);
        assert!(!text.contains('\n'), "an event is one line");
        let v: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(
            (v["object"].as_str(), v["choices"][0]["delta"]["content"].as_str()),
            (Some("chat.completion.chunk"), Some("a\nb"))
        );
        assert!(v["choices"][0]["finish_reason"].is_null());
        let v: Value = serde_json::from_str(&chunk(&e, json!({}), Some("stop"))).unwrap();
        assert_eq!(v["choices"][0]["finish_reason"], "stop");
        let v: Value = serde_json::from_str(&usage_chunk(&e, &usage)).unwrap();
        assert!(v["choices"].as_array().unwrap().is_empty() && v["usage"]["completion_tokens"] == 4);
        let v: Value =
            serde_json::from_str(&error("no \"such\" thing", "invalid_request_error", "context_length_exceeded"))
                .unwrap();
        assert_eq!(v["error"]["message"], "no \"such\" thing");
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert_eq!(v["error"]["code"], "context_length_exceeded");
        let info = ModelInfo {
            id: "inkling-2-mini".into(),
            context_length: 8192,
            capabilities: ModelCapabilities { tools: false, vision: false, video: false, reasoning: true },
        };
        let v: Value = serde_json::from_str(&models(&info, 5)).unwrap();
        assert_eq!(v["data"][0]["id"], "inkling-2-mini");
        assert_eq!(v["data"][0]["context_length"], 8192);
        assert_eq!(v["data"][0]["capabilities"]["tools"], false);
        assert_eq!(v["data"][0]["capabilities"]["vision"], false);
        assert_eq!(v["data"][0]["capabilities"]["video"], false);
        assert_eq!(v["data"][0]["capabilities"]["reasoning"], true);
    }
}
