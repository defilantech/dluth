//! Pure-Rust Ling-3.3-flash (Bailing V3) chat prompt encoding and reply/tool parsing.
//!
//! Matches `Ling-3.3-flash/chat_template.jinja`:
//! - System turn: `<role>SYSTEM</role>{system_content}{tools_block}{detailed thinking on|off}<|role_end|>`
//! - User turns: `<role>HUMAN</role>{content}<|role_end|>`
//! - Assistant turns: `<role>ASSISTANT</role>\n<think>{reasoning}</think>{content}{tool_calls}<|role_end|>`
//! - Tool results: batched under `<role>OBSERVATION</role>\n<tool_response>\n{resp}\n</tool_response>...<|role_end|>`
//!   with 1-to-1 `tool_call_id` reordering to match the preceding assistant turn's `tool_calls` order.
//! - Tool calls use `<tool_call>{name}\n<arg_key>{k}</arg_key>\n<arg_value>{v}</arg_value>\n</tool_call>`.

use crate::error::ModelError;
use crate::inkling::prompt::{ContentPart, Message, Role, Tool, ToolCall, VideoSource};
use crate::qwen4::prompt::{encode_segments, Segment, VideoPromptLayout};
use crate::tokenizer::Tokenizer;
use serde_json::{Map, Value};

pub const BOS_TOKEN: &str = "<|startoftext|>";
pub const PAD_TOKEN: &str = "<|endoftext|>";
pub const EOS_TOKEN: &str = "<|role_end|>";
pub const ROLE_OPEN: &str = "<role>";
pub const ROLE_END: &str = "</role>";
pub const SYSTEM_ROLE: &str = "SYSTEM";
pub const HUMAN_ROLE: &str = "HUMAN";
pub const ASSISTANT_ROLE: &str = "ASSISTANT";
pub const OBSERVATION_ROLE: &str = "OBSERVATION";
pub const THINK_START: &str = "<think>";
pub const THINK_END: &str = "</think>";
pub const TOOL_CALL_START: &str = "<tool_call>";
pub const TOOL_CALL_END: &str = "</tool_call>";
pub const TOOL_RESPONSE_START: &str = "<tool_response>";
pub const TOOL_RESPONSE_END: &str = "</tool_response>";
pub const ARG_KEY_START: &str = "<arg_key>";
pub const ARG_KEY_END: &str = "</arg_key>";
pub const ARG_VALUE_START: &str = "<arg_value>";
pub const ARG_VALUE_END: &str = "</arg_value>";
pub const VISION_START_TOKEN: &str = "<|vision_start|>";
pub const IMAGE_PAD_TOKEN: &str = "<|image_pad|>";
pub const VISION_END_TOKEN: &str = "<|vision_end|>";
pub const VIDEO_START_TOKEN: &str = "<|video_start|>";
pub const VIDEO_PAD_TOKEN: &str = "<|video_pad|>";
pub const VIDEO_END_TOKEN: &str = "<|video_end|>";

/// Prompt formatting options for Ling-3.3-flash (`chat_template.jinja`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ling3ChatOptions {
    /// Emits `detailed thinking on` and ends the generation prompt with `\n<think>` when true,
    /// or `detailed thinking off` and `\n<think></think>` when false.
    pub enable_thinking: bool,
    /// Preserves prior assistant `<think>` blocks across turns (Bailing V3 default: `true`).
    pub preserve_thinking: bool,
    /// Prefixes image/video placeholders with `Picture N: ` / `Video N: `.
    pub add_vision_id: bool,
}

impl Default for Ling3ChatOptions {
    fn default() -> Self {
        Self { enable_thinking: true, preserve_thinking: true, add_vision_id: false }
    }
}

/// Parsed assistant reply from Ling-3.3-flash (`<think>` + text + `<tool_call>` blocks).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ParsedLing3Reply {
    pub reasoning: Option<String>,
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
}

fn seg_special(s: impl Into<String>) -> Segment {
    Segment { text: s.into(), allow_special: true }
}

fn seg_data(s: impl Into<String>) -> Segment {
    Segment { text: s.into(), allow_special: false }
}

fn push_role_header(out: &mut Vec<Segment>, role: &str) {
    out.push(seg_special(ROLE_OPEN));
    out.push(seg_data(role));
    out.push(seg_special(ROLE_END));
}

fn render_message_plain(
    msg: &Message,
    do_vision_count: bool,
    add_vision_id: bool,
    image_count: &mut usize,
    video_count: &mut usize,
) -> String {
    if msg.parts.is_empty() {
        return msg.content.clone();
    }
    let mut s = String::new();
    for part in &msg.parts {
        match part {
            ContentPart::Text(t) => s.push_str(t),
            ContentPart::Image { .. } => {
                if do_vision_count {
                    *image_count += 1;
                }
                if add_vision_id {
                    s.push_str(&format!("Picture {}: ", *image_count));
                }
                s.push_str(VISION_START_TOKEN);
                s.push_str(IMAGE_PAD_TOKEN);
                s.push_str(VISION_END_TOKEN);
            }
            ContentPart::Video { .. } => {
                if do_vision_count {
                    *video_count += 1;
                }
                if add_vision_id {
                    s.push_str(&format!("Video {}: ", *video_count));
                }
                s.push_str(VIDEO_START_TOKEN);
                s.push_str(VIDEO_PAD_TOKEN);
                s.push_str(VIDEO_END_TOKEN);
            }
        }
    }
    s
}

fn push_message_segments(
    out: &mut Vec<Segment>,
    msg: &Message,
    do_vision_count: bool,
    add_vision_id: bool,
    image_count: &mut usize,
    video_count: &mut usize,
) {
    if msg.parts.is_empty() {
        if !msg.content.is_empty() {
            out.push(seg_data(&msg.content));
        }
        return;
    }
    for part in &msg.parts {
        match part {
            ContentPart::Text(t) => {
                if !t.is_empty() {
                    out.push(seg_data(t));
                }
            }
            ContentPart::Image { .. } => {
                if do_vision_count {
                    *image_count += 1;
                }
                if add_vision_id {
                    out.push(seg_data(format!("Picture {}: ", *image_count)));
                }
                out.push(seg_special(VISION_START_TOKEN));
                out.push(seg_special(IMAGE_PAD_TOKEN));
                out.push(seg_special(VISION_END_TOKEN));
            }
            ContentPart::Video { .. } => {
                if do_vision_count {
                    *video_count += 1;
                }
                if add_vision_id {
                    out.push(seg_data(format!("Video {}: ", *video_count)));
                }
                out.push(seg_special(VIDEO_START_TOKEN));
                out.push(seg_special(VIDEO_PAD_TOKEN));
                out.push(seg_special(VIDEO_END_TOKEN));
            }
        }
    }
}

fn push_tools_block(out: &mut Vec<Segment>, tools: &[Tool]) {
    out.push(seg_data(
        "# Tools\n\n\
         You may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n\
         <tools>",
    ));
    for tool in tools {
        out.push(seg_data(format!("\n{}", tool.definition)));
    }
    out.push(seg_data(
        "\n</tools>\n\n\
         If none of the functions can be used, point it out. If the given question lacks the parameters required by the function, also point it out.\n\
         If you need to use a function, for each function call, output the function name and arguments within the following XML format:\n\
         <tool_call>{function-name}\n\
         <arg_key>{arg-key-1}</arg_key>\n\
         <arg_value>{arg-value-1}</arg_value>\n\
         <arg_key>{arg-key-2}</arg_key>\n\
         <arg_value>{arg-value-2}</arg_value>\n\
         ...\n\
         </tool_call>\n",
    ));
}

fn split_inline_think(content: &str) -> (String, String) {
    if let Some(end_idx) = content.find(THINK_END) {
        let before = content[..end_idx].trim_end_matches('\n');
        let reasoning = match before.rsplit_once(THINK_START) {
            Some((_, r)) => r.trim_start_matches('\n').to_string(),
            None => before.trim_start_matches('\n').to_string(),
        };
        let rest = content[end_idx + THINK_END.len()..].trim_start_matches('\n').to_string();
        (reasoning, rest)
    } else {
        (String::new(), content.to_string())
    }
}

fn push_tool_call_segments(out: &mut Vec<Segment>, tc: &ToolCall) {
    out.push(seg_special(TOOL_CALL_START));
    out.push(seg_data(&tc.name));
    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&tc.arguments) {
        for (k, v) in map {
            out.push(seg_data("\n"));
            out.push(seg_special(ARG_KEY_START));
            out.push(seg_data(k));
            out.push(seg_special(ARG_KEY_END));
            out.push(seg_data("\n"));
            out.push(seg_special(ARG_VALUE_START));
            match v {
                Value::String(s) => out.push(seg_data(s)),
                other => out.push(seg_data(other.to_string())),
            }
            out.push(seg_special(ARG_VALUE_END));
        }
    }
    out.push(seg_data("\n"));
    out.push(seg_special(TOOL_CALL_END));
}

fn last_real_user_query_index(messages: &[Message]) -> usize {
    let mut last_idx = messages.len().saturating_sub(1);
    for (idx, msg) in messages.iter().enumerate().rev() {
        if msg.role == Role::User {
            let mut ic = 0usize;
            let mut vc = 0usize;
            let text = render_message_plain(msg, false, false, &mut ic, &mut vc);
            if !(text.starts_with(TOOL_RESPONSE_START) && text.ends_with(TOOL_RESPONSE_END)) {
                last_idx = idx;
                break;
            }
        }
    }
    last_idx
}

/// Builds the exact Bailing V3 prompt segments (protocol tokens separated from user/tool text).
pub fn conversation_segments(
    messages: &[Message],
    tools: &[Tool],
    opts: Ling3ChatOptions,
    add_generation_prompt: bool,
) -> Result<Vec<Segment>, ModelError> {
    if messages.is_empty() {
        return Err(ModelError::Format("chat prompt requires at least one message".into()));
    }
    let thinking_instruction = if opts.enable_thinking { "detailed thinking on" } else { "detailed thinking off" };
    let mut out = Vec::new();
    let mut image_count = 0usize;
    let mut video_count = 0usize;

    // 1. System header (always emitted first).
    push_role_header(&mut out, SYSTEM_ROLE);
    let mut has_thinking_instruction = false;
    if messages[0].role == Role::System {
        let sys_plain =
            render_message_plain(&messages[0], false, opts.add_vision_id, &mut image_count, &mut video_count);
        if sys_plain.contains("detailed thinking on") || sys_plain.contains("detailed thinking off") {
            has_thinking_instruction = true;
        }
        push_message_segments(&mut out, &messages[0], false, opts.add_vision_id, &mut image_count, &mut video_count);
        if (!tools.is_empty() || !has_thinking_instruction) && !sys_plain.is_empty() && !sys_plain.ends_with('\n') {
            out.push(seg_data("\n"));
        }
    }
    if !tools.is_empty() {
        push_tools_block(&mut out, tools);
    }
    if !has_thinking_instruction {
        out.push(seg_data(thinking_instruction));
    }
    out.push(seg_special(EOS_TOKEN));

    // 2. Message turns.
    let last_query_idx = last_real_user_query_index(messages);
    let mut i = 0usize;
    while i < messages.len() {
        let msg = &messages[i];
        match msg.role {
            Role::System => {
                if i > 0 {
                    push_role_header(&mut out, SYSTEM_ROLE);
                    push_message_segments(&mut out, msg, true, opts.add_vision_id, &mut image_count, &mut video_count);
                    out.push(seg_special(EOS_TOKEN));
                }
                i += 1;
            }
            Role::User => {
                push_role_header(&mut out, HUMAN_ROLE);
                push_message_segments(&mut out, msg, true, opts.add_vision_id, &mut image_count, &mut video_count);
                out.push(seg_special(EOS_TOKEN));
                i += 1;
            }
            Role::Assistant => {
                let raw = render_message_plain(msg, true, opts.add_vision_id, &mut image_count, &mut video_count);
                let (reasoning, mut content) = match &msg.reasoning {
                    Some(r) if !r.is_empty() => (r.clone(), raw),
                    _ => split_inline_think(&raw),
                };
                if !msg.tool_calls.is_empty() {
                    content = content.trim_end_matches('\n').to_string();
                }

                push_role_header(&mut out, ASSISTANT_ROLE);
                out.push(seg_data("\n"));
                out.push(seg_special(THINK_START));
                if (opts.preserve_thinking || i > last_query_idx) && !reasoning.is_empty() {
                    let trimmed_r = reasoning.trim_matches('\n');
                    if !trimmed_r.is_empty() {
                        out.push(seg_data(trimmed_r));
                    }
                    out.push(seg_special(THINK_END));
                    let trimmed_c = content.trim_start_matches('\n');
                    if !trimmed_c.is_empty() {
                        out.push(seg_data(trimmed_c));
                    }
                } else {
                    out.push(seg_special(THINK_END));
                    if !content.is_empty() {
                        out.push(seg_data(&content));
                    }
                }
                for (tc_idx, tc) in msg.tool_calls.iter().enumerate() {
                    if (tc_idx == 0 && !content.is_empty()) || tc_idx > 0 {
                        out.push(seg_data("\n"));
                    }
                    push_tool_call_segments(&mut out, tc);
                }
                out.push(seg_special(EOS_TOKEN));
                i += 1;
            }
            Role::Tool => {
                let batch_start = i;
                let mut responses: Vec<(Option<&str>, Vec<Segment>, bool)> = Vec::new();
                while i < messages.len() && messages[i].role == Role::Tool {
                    let mut segs = Vec::new();
                    let has_media = messages[i]
                        .parts
                        .iter()
                        .any(|p| matches!(p, ContentPart::Image { .. } | ContentPart::Video { .. }))
                        || messages[i].content.contains(IMAGE_PAD_TOKEN)
                        || messages[i].content.contains(VIDEO_PAD_TOKEN);
                    push_message_segments(
                        &mut segs,
                        &messages[i],
                        true,
                        opts.add_vision_id,
                        &mut image_count,
                        &mut video_count,
                    );
                    responses.push((messages[i].tool_call_id.as_deref(), segs, has_media));
                    i += 1;
                }

                // Match chat_template.jinja: reorder batched tool responses 1-to-1 by call_id
                // when all IDs are unique, non-empty, and contain no media placeholders.
                let order = reorder_tool_batch(batch_start.checked_sub(1).map(|p| &messages[p]), &responses);

                push_role_header(&mut out, OBSERVATION_ROLE);
                for idx in order {
                    out.push(seg_data("\n"));
                    out.push(seg_special(TOOL_RESPONSE_START));
                    out.push(seg_data("\n"));
                    out.extend(responses[idx].1.iter().cloned());
                    out.push(seg_data("\n"));
                    out.push(seg_special(TOOL_RESPONSE_END));
                }
                out.push(seg_special(EOS_TOKEN));
            }
        }
    }

    if add_generation_prompt {
        push_role_header(&mut out, ASSISTANT_ROLE);
        out.push(seg_data("\n"));
        out.push(seg_special(THINK_START));
        if !opts.enable_thinking {
            out.push(seg_special(THINK_END));
        }
    }
    Ok(out)
}

fn reorder_tool_batch(previous: Option<&Message>, responses: &[(Option<&str>, Vec<Segment>, bool)]) -> Vec<usize> {
    let default_order: Vec<usize> = (0..responses.len()).collect();
    if responses.len() <= 1 {
        return default_order;
    }
    let Some(prev) = previous else {
        return default_order;
    };
    if prev.role != Role::Assistant || prev.tool_calls.len() != responses.len() {
        return default_order;
    }
    let call_ids: Vec<&str> = prev.tool_calls.iter().map(|tc| tc.id.as_str()).collect();
    let result_ids: Vec<&str> = responses.iter().map(|r| r.0.unwrap_or("")).collect();
    if call_ids == result_ids {
        return default_order;
    }
    let mut ordered = Vec::with_capacity(responses.len());
    for &cid in &call_ids {
        if cid.is_empty()
            || call_ids.iter().filter(|&&x| x == cid).count() != 1
            || result_ids.iter().filter(|&&x| x == cid).count() != 1
        {
            return default_order;
        }
        let pos = result_ids.iter().position(|&x| x == cid).unwrap();
        if responses[pos].2 {
            return default_order;
        }
        ordered.push(pos);
    }
    ordered
}

/// Renders the exact chat prompt string (for testing and diagnostics).
pub fn render_chat(
    messages: &[Message],
    tools: &[Tool],
    opts: Ling3ChatOptions,
    add_generation_prompt: bool,
) -> Result<String, ModelError> {
    let segs = conversation_segments(messages, tools, opts, add_generation_prompt)?;
    Ok(segs.into_iter().map(|s| s.text).collect())
}

/// Encodes a full conversation into Ling-3.3-flash token IDs.
pub fn encode_chat(
    tok: &Tokenizer,
    messages: &[Message],
    tools: &[Tool],
    opts: Ling3ChatOptions,
) -> Result<Vec<u32>, ModelError> {
    let segs = conversation_segments(messages, tools, opts, true)?;
    encode_segments(tok, &segs)
}

/// Encodes incremental follow-up turns after an existing prefix.
pub fn encode_more_turns_after(
    tok: &Tokenizer,
    full_messages: &[Message],
    prefix_len: usize,
    tools: &[Tool],
    opts: Ling3ChatOptions,
) -> Result<Vec<u32>, ModelError> {
    let prefix_segs = conversation_segments(&full_messages[..prefix_len], tools, opts, false)?;
    let prefix = encode_segments(tok, &prefix_segs)?;
    let full = encode_chat(tok, full_messages, tools, opts)?;
    if !full.starts_with(&prefix) {
        return Err(ModelError::Format("incremental Ling-3.3 prompt diverged from cached prefix".into()));
    }
    Ok(full[prefix.len()..].to_vec())
}

/// Token span `[start, end)` and SHA-256 content hash for an image or video in a Ling-3.3 prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ling3MediaSpan {
    pub start: usize,
    pub end: usize,
    pub sha256: [u8; 32],
}

/// Encoded multimodal Ling-3.3-flash prompt with content-addressed image/video spans.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodedLing3Multimodal {
    pub tokens: Vec<u32>,
    pub image_spans: Vec<Ling3MediaSpan>,
    pub video_spans: Vec<Ling3MediaSpan>,
}

fn require_special_id(tok: &Tokenizer, token: &str) -> Result<u32, ModelError> {
    tok.token_id(token)
        .ok_or_else(|| ModelError::Format(format!("tokenizer missing required Ling-3.3 special token {token:?}")))
}

/// Encodes a full multimodal Ling-3.3-flash conversation, expanding each image into
/// `<|vision_start|><|image_pad|> * N<|vision_end|>\n` and each video into
/// `<|video_start|><{t:.1} seconds><|vision_start|><|video_pad|> * G<|vision_end|>...<|video_end|>`
/// matching `processing_bailingmm2.py`.
pub fn encode_chat_multimodal<FI, FV>(
    tok: &Tokenizer,
    messages: &[Message],
    tools: &[Tool],
    opts: Ling3ChatOptions,
    base_offset: usize,
    on_image: FI,
    on_video: FV,
) -> Result<EncodedLing3Multimodal, ModelError>
where
    FI: FnMut(&[u8], [u8; 32]) -> Result<usize, ModelError>,
    FV: FnMut(&VideoSource, [u8; 32]) -> Result<VideoPromptLayout, ModelError>,
{
    let segs = conversation_segments(messages, tools, opts, true)?;
    expand_segments_multimodal(tok, &segs, messages, base_offset, on_image, on_video)
}

/// Encodes incremental follow-up turns (`messages[start_idx..]`) + generation prompt with
/// multimodal expansion, without re-decoding media from earlier turns.
pub fn encode_more_turns_after_multimodal<FI, FV>(
    tok: &Tokenizer,
    full_messages: &[Message],
    start_idx: usize,
    opts: Ling3ChatOptions,
    base_offset: usize,
    on_image: FI,
    on_video: FV,
) -> Result<EncodedLing3Multimodal, ModelError>
where
    FI: FnMut(&[u8], [u8; 32]) -> Result<usize, ModelError>,
    FV: FnMut(&VideoSource, [u8; 32]) -> Result<VideoPromptLayout, ModelError>,
{
    let tail = &full_messages[start_idx..];
    let mut out = Vec::new();
    let mut image_count = 0usize;
    let mut video_count = 0usize;
    for msg in &full_messages[..start_idx] {
        for part in &msg.parts {
            match part {
                ContentPart::Image { .. } => image_count += 1,
                ContentPart::Video { .. } => video_count += 1,
                ContentPart::Text(_) => {}
            }
        }
    }
    let last_query_idx = last_real_user_query_index(full_messages);
    let mut i = start_idx;
    while i < full_messages.len() {
        let msg = &full_messages[i];
        match msg.role {
            Role::System => {
                push_role_header(&mut out, SYSTEM_ROLE);
                push_message_segments(&mut out, msg, true, opts.add_vision_id, &mut image_count, &mut video_count);
                out.push(seg_special(EOS_TOKEN));
                i += 1;
            }
            Role::User => {
                push_role_header(&mut out, HUMAN_ROLE);
                push_message_segments(&mut out, msg, true, opts.add_vision_id, &mut image_count, &mut video_count);
                out.push(seg_special(EOS_TOKEN));
                i += 1;
            }
            Role::Assistant => {
                let raw = render_message_plain(msg, true, opts.add_vision_id, &mut image_count, &mut video_count);
                let (reasoning, mut content) = match &msg.reasoning {
                    Some(r) if !r.is_empty() => (r.clone(), raw),
                    _ => split_inline_think(&raw),
                };
                if !msg.tool_calls.is_empty() {
                    content = content.trim_end_matches('\n').to_string();
                }
                push_role_header(&mut out, ASSISTANT_ROLE);
                out.push(seg_data("\n"));
                out.push(seg_special(THINK_START));
                if (opts.preserve_thinking || i > last_query_idx) && !reasoning.is_empty() {
                    let trimmed_r = reasoning.trim_matches('\n');
                    if !trimmed_r.is_empty() {
                        out.push(seg_data(trimmed_r));
                    }
                    out.push(seg_special(THINK_END));
                    let trimmed_c = content.trim_start_matches('\n');
                    if !trimmed_c.is_empty() {
                        out.push(seg_data(trimmed_c));
                    }
                } else {
                    out.push(seg_special(THINK_END));
                    if !content.is_empty() {
                        out.push(seg_data(&content));
                    }
                }
                for (tc_idx, tc) in msg.tool_calls.iter().enumerate() {
                    if (tc_idx == 0 && !content.is_empty()) || tc_idx > 0 {
                        out.push(seg_data("\n"));
                    }
                    push_tool_call_segments(&mut out, tc);
                }
                out.push(seg_special(EOS_TOKEN));
                i += 1;
            }
            Role::Tool => {
                let batch_start = i;
                let mut responses: Vec<(Option<&str>, Vec<Segment>, bool)> = Vec::new();
                while i < full_messages.len() && full_messages[i].role == Role::Tool {
                    let mut segs = Vec::new();
                    let has_media = full_messages[i]
                        .parts
                        .iter()
                        .any(|p| matches!(p, ContentPart::Image { .. } | ContentPart::Video { .. }))
                        || full_messages[i].content.contains(IMAGE_PAD_TOKEN)
                        || full_messages[i].content.contains(VIDEO_PAD_TOKEN);
                    push_message_segments(
                        &mut segs,
                        &full_messages[i],
                        true,
                        opts.add_vision_id,
                        &mut image_count,
                        &mut video_count,
                    );
                    responses.push((full_messages[i].tool_call_id.as_deref(), segs, has_media));
                    i += 1;
                }
                let order = reorder_tool_batch(batch_start.checked_sub(1).map(|p| &full_messages[p]), &responses);
                push_role_header(&mut out, OBSERVATION_ROLE);
                for idx in order {
                    out.push(seg_data("\n"));
                    out.push(seg_special(TOOL_RESPONSE_START));
                    out.push(seg_data("\n"));
                    out.extend(responses[idx].1.iter().cloned());
                    out.push(seg_data("\n"));
                    out.push(seg_special(TOOL_RESPONSE_END));
                }
                out.push(seg_special(EOS_TOKEN));
            }
        }
    }
    push_role_header(&mut out, ASSISTANT_ROLE);
    out.push(seg_data("\n"));
    out.push(seg_special(THINK_START));
    if !opts.enable_thinking {
        out.push(seg_special(THINK_END));
    }
    expand_segments_multimodal(tok, &out, tail, base_offset, on_image, on_video)
}

fn expand_segments_multimodal<FI, FV>(
    tok: &Tokenizer,
    segs: &[Segment],
    messages: &[Message],
    base_offset: usize,
    mut on_image: FI,
    mut on_video: FV,
) -> Result<EncodedLing3Multimodal, ModelError>
where
    FI: FnMut(&[u8], [u8; 32]) -> Result<usize, ModelError>,
    FV: FnMut(&VideoSource, [u8; 32]) -> Result<VideoPromptLayout, ModelError>,
{
    let mut images_in_order: Vec<(&[u8], [u8; 32])> = Vec::new();
    let mut videos_in_order: Vec<(&VideoSource, [u8; 32])> = Vec::new();
    for msg in messages {
        for part in &msg.parts {
            match part {
                ContentPart::Image { bytes, sha256 } => images_in_order.push((bytes.as_slice(), *sha256)),
                ContentPart::Video { source, sha256 } => videos_in_order.push((source, *sha256)),
                ContentPart::Text(_) => {}
            }
        }
    }
    let has_images = !images_in_order.is_empty();
    let has_videos = !videos_in_order.is_empty();
    if !has_images && !has_videos {
        return Ok(EncodedLing3Multimodal {
            tokens: encode_segments(tok, segs)?,
            image_spans: Vec::new(),
            video_spans: Vec::new(),
        });
    }

    let vision_start_id = require_special_id(tok, VISION_START_TOKEN)?;
    let vision_end_id = require_special_id(tok, VISION_END_TOKEN)?;
    let image_pad_id = if has_images { Some(require_special_id(tok, IMAGE_PAD_TOKEN)?) } else { None };
    let video_start_id = if has_videos { Some(require_special_id(tok, VIDEO_START_TOKEN)?) } else { None };
    let video_end_id = if has_videos { Some(require_special_id(tok, VIDEO_END_TOKEN)?) } else { None };
    let video_pad_id = if has_videos { Some(require_special_id(tok, VIDEO_PAD_TOKEN)?) } else { None };
    let nl_ids = tok.encode("\n")?;

    let mut tokens = Vec::new();
    let mut image_spans = Vec::new();
    let mut video_spans = Vec::new();
    let mut pending: Vec<Segment> = Vec::new();
    let mut img_cur = 0usize;
    let mut vid_cur = 0usize;

    let mut s = 0usize;
    while s < segs.len() {
        let is_img_triple = s + 2 < segs.len()
            && segs[s].allow_special
            && segs[s].text == VISION_START_TOKEN
            && segs[s + 1].allow_special
            && segs[s + 1].text == IMAGE_PAD_TOKEN
            && segs[s + 2].allow_special
            && segs[s + 2].text == VISION_END_TOKEN;
        let is_vid_triple = s + 2 < segs.len()
            && segs[s].allow_special
            && segs[s].text == VIDEO_START_TOKEN
            && segs[s + 1].allow_special
            && segs[s + 1].text == VIDEO_PAD_TOKEN
            && segs[s + 2].allow_special
            && segs[s + 2].text == VIDEO_END_TOKEN;

        if is_img_triple {
            if !pending.is_empty() {
                tokens.extend(encode_segments(tok, &pending)?);
                pending.clear();
            }
            let (bytes, sha256) = images_in_order
                .get(img_cur)
                .copied()
                .ok_or_else(|| ModelError::Format("image placeholder exceeds image inputs".into()))?;
            img_cur += 1;
            let n_toks = on_image(bytes, sha256)?;
            let span_start = base_offset + tokens.len();
            tokens.push(vision_start_id);
            tokens.extend(std::iter::repeat_n(image_pad_id.expect("checked"), n_toks));
            tokens.push(vision_end_id);
            let span_end = base_offset + tokens.len();
            tokens.extend_from_slice(&nl_ids);
            image_spans.push(Ling3MediaSpan { start: span_start, end: span_end, sha256 });
            s += 3;
        } else if is_vid_triple {
            if !pending.is_empty() {
                tokens.extend(encode_segments(tok, &pending)?);
                pending.clear();
            }
            let (source, sha256) = videos_in_order
                .get(vid_cur)
                .copied()
                .ok_or_else(|| ModelError::Format("video placeholder exceeds video inputs".into()))?;
            vid_cur += 1;
            let layout = on_video(source, sha256)?;
            let span_start = base_offset + tokens.len();
            tokens.push(video_start_id.expect("checked"));
            let vpad = video_pad_id.expect("checked");
            for &ts in &layout.timestamps {
                tokens.extend(tok.encode(&format!("<{ts:.1} seconds>"))?);
                tokens.push(vision_start_id);
                tokens.extend(std::iter::repeat_n(vpad, layout.tokens_per_group));
                tokens.push(vision_end_id);
            }
            tokens.push(video_end_id.expect("checked"));
            let span_end = base_offset + tokens.len();
            video_spans.push(Ling3MediaSpan { start: span_start, end: span_end, sha256 });
            s += 3;
        } else {
            pending.push(segs[s].clone());
            s += 1;
        }
    }
    if !pending.is_empty() {
        tokens.extend(encode_segments(tok, &pending)?);
    }
    Ok(EncodedLing3Multimodal { tokens, image_spans, video_spans })
}

/// Parses Ling-3.3-flash assistant output into optional `<think>` reasoning, visible content,
/// and XML `<tool_call>` invocations (`<arg_key>` / `<arg_value>` pairs).
pub fn parse_ling3_reply(raw: &str, thinking_started: bool) -> ParsedLing3Reply {
    let body = raw.strip_suffix(EOS_TOKEN).unwrap_or(raw);

    let (reasoning, after_think) = if thinking_started {
        if let Some(end_idx) = body.find(THINK_END) {
            let r = body[..end_idx].trim().to_string();
            let rest = &body[end_idx + THINK_END.len()..];
            (if r.is_empty() { None } else { Some(r) }, rest)
        } else {
            let r = body.trim().to_string();
            return ParsedLing3Reply {
                reasoning: if r.is_empty() { None } else { Some(r) },
                content: String::new(),
                tool_calls: Vec::new(),
            };
        }
    } else if let Some(end_idx) = body.find(THINK_END) {
        let before = &body[..end_idx];
        let r = match before.rsplit_once(THINK_START) {
            Some((_, inner)) => inner.trim().to_string(),
            None => before.trim().to_string(),
        };
        (if r.is_empty() { None } else { Some(r) }, &body[end_idx + THINK_END.len()..])
    } else {
        (None, body)
    };

    let mut content = String::new();
    let mut tool_calls = Vec::new();
    let mut rest = after_think;
    let mut call_num = 0usize;

    while let Some(start) = rest.find(TOOL_CALL_START) {
        content.push_str(&rest[..start]);
        let after_open = &rest[start + TOOL_CALL_START.len()..];
        let Some(end) = after_open.find(TOOL_CALL_END) else {
            // Unclosed tool call: preserve trailing text verbatim.
            content.push_str(&rest[start..]);
            rest = "";
            break;
        };
        let block = &after_open[..end];
        if let Some(tc) = parse_tool_call_block(block, call_num) {
            call_num += 1;
            tool_calls.push(tc);
        }
        rest = &after_open[end + TOOL_CALL_END.len()..];
    }
    content.push_str(rest);

    ParsedLing3Reply { reasoning, content: content.trim().to_string(), tool_calls }
}

fn parse_tool_call_block(block: &str, call_num: usize) -> Option<ToolCall> {
    let trimmed = block.trim();
    if trimmed.is_empty() {
        return None;
    }
    let (name_part, mut args_rest) = match trimmed.find(ARG_KEY_START) {
        Some(idx) => (trimmed[..idx].trim(), &trimmed[idx..]),
        None => (trimmed, ""),
    };
    if name_part.is_empty() {
        return None;
    }

    let mut map = Map::new();
    while let Some(k_start) = args_rest.find(ARG_KEY_START) {
        let after_k_open = &args_rest[k_start + ARG_KEY_START.len()..];
        let Some(k_end) = after_k_open.find(ARG_KEY_END) else {
            break;
        };
        let key = after_k_open[..k_end].trim().to_string();
        let after_k = &after_k_open[k_end + ARG_KEY_END.len()..];
        let Some(v_start) = after_k.find(ARG_VALUE_START) else {
            break;
        };
        let after_v_open = &after_k[v_start + ARG_VALUE_START.len()..];
        let Some(v_end) = after_v_open.find(ARG_VALUE_END) else {
            break;
        };
        let raw_val = &after_v_open[..v_end];
        let val = serde_json::from_str::<Value>(raw_val).unwrap_or_else(|_| Value::String(raw_val.to_string()));
        map.insert(key, val);
        args_rest = &after_v_open[v_end + ARG_VALUE_END.len()..];
    }

    Some(ToolCall {
        id: format!("call_{call_num}"),
        name: name_part.to_string(),
        arguments: Value::Object(map).to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inkling::prompt::VideoSource;

    #[test]
    fn renders_basic_thinking_on_and_off() {
        let msgs = [Message::text(Role::User, "Hi")];
        let on =
            render_chat(&msgs, &[], Ling3ChatOptions { enable_thinking: true, ..Default::default() }, true).unwrap();
        assert_eq!(
            on,
            "<role>SYSTEM</role>detailed thinking on<|role_end|><role>HUMAN</role>Hi<|role_end|><role>ASSISTANT</role>\n<think>"
        );

        let off =
            render_chat(&msgs, &[], Ling3ChatOptions { enable_thinking: false, ..Default::default() }, true).unwrap();
        assert_eq!(
            off,
            "<role>SYSTEM</role>detailed thinking off<|role_end|><role>HUMAN</role>Hi<|role_end|><role>ASSISTANT</role>\n<think></think>"
        );
    }

    #[test]
    fn system_message_respects_explicit_thinking_instruction() {
        let msgs =
            [Message::text(Role::System, "Be concise. detailed thinking off"), Message::text(Role::User, "2+2?")];
        let rendered = render_chat(&msgs, &[], Ling3ChatOptions::default(), true).unwrap();
        assert!(rendered.starts_with("<role>SYSTEM</role>Be concise. detailed thinking off<|role_end|>"));
        assert!(!rendered.contains("detailed thinking on"));
    }

    #[test]
    fn reorders_out_of_order_tool_responses_by_call_id() {
        let mut assistant = Message::text(Role::Assistant, "Checking both.");
        assistant.reasoning = Some("Need weather and time.".into());
        assistant.tool_calls = vec![
            ToolCall { id: "c1".into(), name: "weather".into(), arguments: r#"{"city":"NYC"}"#.into() },
            ToolCall { id: "c2".into(), name: "clock".into(), arguments: r#"{"tz":"UTC","fmt":24}"#.into() },
        ];
        let mut t2 = Message::text(Role::Tool, "12:00");
        t2.tool_call_id = Some("c2".into());
        let mut t1 = Message::text(Role::Tool, "Sunny");
        t1.tool_call_id = Some("c1".into());

        let tool_spec = Tool {
            name: "weather".into(),
            definition: serde_json::json!({
                "type": "function",
                "function": {"name": "weather", "description": "Get weather", "parameters": {"type": "object"}}
            }),
        };
        let rendered = render_chat(
            &[Message::text(Role::User, "status?"), assistant, t2, t1],
            &[tool_spec],
            Ling3ChatOptions::default(),
            true,
        )
        .unwrap();

        let obs_pos = rendered.find("<role>OBSERVATION</role>").unwrap();
        let obs = &rendered[obs_pos..];
        let p_sunny = obs.find("Sunny").unwrap();
        let p_time = obs.find("12:00").unwrap();
        assert!(p_sunny < p_time, "tool responses must be reordered to match assistant tool_calls: {obs}");
        assert!(
            rendered.contains("<tool_call>weather\n<arg_key>city</arg_key>\n<arg_value>NYC</arg_value>\n</tool_call>")
        );
        assert!(rendered.contains("<arg_key>fmt</arg_key>\n<arg_value>24</arg_value>"));
    }

    #[test]
    fn parses_ling3_reasoning_and_xml_tool_calls() {
        let raw = "Let me check.\n</think>\nCalling tool now.\n\
                   <tool_call>search_docs\n\
                   <arg_key>query</arg_key>\n\
                   <arg_value>Kimi Delta Attention</arg_value>\n\
                   <arg_key>limit</arg_key>\n\
                   <arg_value>5</arg_value>\n\
                   </tool_call><|role_end|>";
        let parsed = parse_ling3_reply(raw, true);
        assert_eq!(parsed.reasoning.as_deref(), Some("Let me check."));
        assert_eq!(parsed.content, "Calling tool now.");
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "search_docs");
        let args: Value = serde_json::from_str(&parsed.tool_calls[0].arguments).unwrap();
        assert_eq!(args["query"], "Kimi Delta Attention");
        assert_eq!(args["limit"], 5);
    }

    #[test]
    fn renders_multimodal_placeholders_with_optional_ids() {
        let msg = Message {
            role: Role::User,
            content: String::new(),
            parts: vec![
                ContentPart::Image { bytes: vec![1], sha256: [0; 32] },
                ContentPart::Text(" compare with ".into()),
                ContentPart::Video { source: VideoSource::frames(vec![vec![2]], None), sha256: [1; 32] },
            ],
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        };
        let rendered = render_chat(
            &[msg],
            &[],
            Ling3ChatOptions { enable_thinking: false, preserve_thinking: true, add_vision_id: true },
            true,
        )
        .unwrap();
        assert!(rendered.contains(
            "Picture 1: <|vision_start|><|image_pad|><|vision_end|> compare with Video 1: <|video_start|><|video_pad|><|video_end|>"
        ));
    }
}
