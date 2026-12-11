//! The Qwen4 chat encoding for one text turn.
//!
//! Qwen4's protocol separates control delimiters from message text: scaffolding is tokenized
//! with added tokens recognized, while message text is data and must never become a control
//! token. This module builds the same segments as `encoding_qwen4.py` for a user turn with a
//! reasoning effort, then a generation prompt.

use crate::error::ModelError;
use crate::inkling::prompt::{ContentPart, Message, Role, Tool, ToolCall, VideoSource};
use crate::qwen4::config::Qwen4VisionConfig;
use crate::tokenizer::Tokenizer;
use serde_json::Value;
use std::collections::HashMap;

/// How much the model should reason before answering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen4Effort {
    XHigh,
    High,
    Low,
    Off,
}

impl Qwen4Effort {
    /// The level names the protocol accepts.
    pub fn parse(name: &str) -> Result<Self, ModelError> {
        Ok(match name {
            "xhigh" => Qwen4Effort::XHigh,
            "high" => Qwen4Effort::High,
            "low" => Qwen4Effort::Low,
            "off" => Qwen4Effort::Off,
            other => {
                return Err(ModelError::Unsupported(format!("reasoning effort {other:?}; use xhigh, high, low or off")))
            }
        })
    }

    /// The level name as the protocol writes it.
    fn name(self) -> &'static str {
        match self {
            Qwen4Effort::XHigh => "xhigh",
            Qwen4Effort::High => "high",
            Qwen4Effort::Low => "low",
            Qwen4Effort::Off => "off",
        }
    }

    /// The system instruction the encoder prepends for this level.
    fn line(self) -> String {
        format!("Reasoning effort is set to {}.", self.name())
    }
}

/// One contiguous chunk of the rendered conversation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segment {
    pub text: String,
    /// Whether added tokens in `text` are protocol delimiters. False for message data.
    pub allow_special: bool,
}

impl Segment {
    fn special(text: &str) -> Self {
        Segment { text: text.to_string(), allow_special: true }
    }

    fn data(text: &str) -> Self {
        Segment { text: text.to_string(), allow_special: false }
    }
}

/// The segments of one user turn with `effort`, followed by the generation prompt.
pub fn segments(user: &str, effort: Qwen4Effort) -> Vec<Segment> {
    let mut out = vec![
        Segment::special("<|im_start|>system\n"),
        Segment::data(&effort.line()),
        Segment::special("<|im_end|>\n"),
        Segment::special("<|im_start|>user\n"),
    ];
    if !user.is_empty() {
        out.push(Segment::data(user));
    }
    out.push(Segment::special("<|im_end|>\n"));
    out.push(Segment::special("<|im_start|>assistant\n"));
    out.push(Segment::special("<think>"));
    if effort == Qwen4Effort::Off {
        out.push(Segment::special("</think>"));
    }
    out
}

/// Renders the segments for one user turn into token ids.
pub fn encode_tokens(tokenizer: &Tokenizer, user: &str, effort: Qwen4Effort) -> Result<Vec<u32>, ModelError> {
    encode_segments(tokenizer, &segments(user, effort))
}

/// Per-video prompt layout needed to expand `<{t:.1} seconds><|vision_start|><|video_pad|>...<|vision_end|>`.
#[derive(Clone, Debug, PartialEq)]
pub struct VideoPromptLayout {
    pub tokens_per_group: usize,
    pub timestamps: Vec<f64>,
}

/// Renders one multimodal user turn with images and/or videos preceding `user` text,
/// followed by the generation prompt. Matches `processing_qwen4.py`: each image emits
/// `<|vision_start|><|image_pad|>...<|vision_end|>`, and each video temporal group emits
/// `<{t:.1} seconds><|vision_start|><|video_pad|>...<|vision_end|>`.
pub fn encode_user_with_media(
    tokenizer: &Tokenizer,
    vis: &Qwen4VisionConfig,
    user: &str,
    image_token_counts: &[usize],
    videos: &[VideoPromptLayout],
    effort: Qwen4Effort,
) -> Result<Vec<u32>, ModelError> {
    let prefix = [
        Segment::special("<|im_start|>system\n"),
        Segment::data(&effort.line()),
        Segment::special("<|im_end|>\n"),
        Segment::special("<|im_start|>user\n"),
    ];
    let mut ids = encode_segments(tokenizer, &prefix)?;
    for &count in image_token_counts {
        ids.push(vis.vision_start_token_id);
        ids.extend(std::iter::repeat_n(vis.image_token_id, count));
        ids.push(vis.vision_end_token_id);
    }
    for vid in videos {
        for &sec in &vid.timestamps {
            let marker = format!("<{sec:.1} seconds>");
            ids.extend(tokenizer.encode_plain(&marker)?);
            ids.push(vis.vision_start_token_id);
            ids.extend(std::iter::repeat_n(vis.video_token_id, vid.tokens_per_group));
            ids.push(vis.vision_end_token_id);
        }
    }
    let mut suffix = Vec::new();
    if !user.is_empty() {
        suffix.push(Segment::data(user));
    }
    suffix.push(Segment::special("<|im_end|>\n"));
    suffix.push(Segment::special("<|im_start|>assistant\n"));
    suffix.push(Segment::special("<think>"));
    if effort == Qwen4Effort::Off {
        suffix.push(Segment::special("</think>"));
    }
    ids.extend(encode_segments(tokenizer, &suffix)?);
    Ok(ids)
}

/// Renders one multimodal user turn with `image_token_counts.len()` images preceding `user`
/// text, followed by the generation prompt.
pub fn encode_user_with_images(
    tokenizer: &Tokenizer,
    vis: &Qwen4VisionConfig,
    user: &str,
    image_token_counts: &[usize],
    effort: Qwen4Effort,
) -> Result<Vec<u32>, ModelError> {
    encode_user_with_media(tokenizer, vis, user, image_token_counts, &[], effort)
}

/// Renders a list of segments into token ids, honoring each segment's `allow_special` flag.
pub fn encode_segments(tokenizer: &Tokenizer, segs: &[Segment]) -> Result<Vec<u32>, ModelError> {
    let mut ids = Vec::new();
    for segment in segs {
        if segment.allow_special {
            ids.extend(tokenizer.encode(&segment.text)?);
        } else {
            ids.extend(tokenizer.encode_plain(&segment.text)?);
        }
    }
    Ok(ids)
}

fn render_tools_block(out: &mut Vec<Segment>, tools: &[Tool]) {
    out.push(Segment::special(
        "# Tools\n\n\
         You may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n\
         <tools>\n",
    ));
    for tool in tools {
        out.push(Segment::data(&tool.definition.to_string()));
        out.push(Segment::special("\n"));
    }
    out.push(Segment::special("</tools>\n\nIf you choose to call a function, use exactly this format:\n"));
    out.push(Segment::special("<tool_call>\n"));
    out.push(Segment::data(
        "<function={function-name}>\n\
         <parameter={parameter-name}>\n\
         {parameter-value}\n\
         </parameter>\n\
         </function>\n",
    ));
    out.push(Segment::special("</tool_call>"));
}

fn value_as_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn argument_pairs(arguments: &str) -> Vec<(String, Value)> {
    let trimmed = arguments.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    match serde_json::from_str::<Value>(trimmed) {
        Ok(Value::Object(map)) => map.into_iter().collect(),
        Ok(Value::Array(items)) => {
            let mut pairs = Vec::new();
            for item in items {
                if let Value::Object(map) = item {
                    pairs.extend(map);
                }
            }
            pairs
        }
        _ => vec![(String::new(), Value::String(arguments.to_string()))],
    }
}

fn push_tool_call(out: &mut Vec<Segment>, tc: &ToolCall) {
    // Keep `<function=...>` through `</function>\n` in a single data segment so BPE merges
    // match continuous text generated by the model, as `encoding_qwen4.py` does.
    let mut body = String::new();
    body.push_str("<function=");
    body.push_str(&tc.name);
    body.push_str(">\n");
    for (k, v) in argument_pairs(&tc.arguments) {
        body.push_str("<parameter=");
        body.push_str(&k);
        body.push_str(">\n");
        body.push_str(&value_as_text(&v));
        body.push_str("\n</parameter>\n");
    }
    body.push_str("</function>\n");
    out.push(Segment::special("<tool_call>\n"));
    out.push(Segment::data(&body));
    out.push(Segment::special("</tool_call>"));
}

/// Maps each tool call id to its 1-based position in `tool_calls` (first occurrence wins).
fn tool_call_id_index(tool_calls: &[ToolCall]) -> HashMap<&str, usize> {
    let mut index = HashMap::new();
    for (pos, tc) in tool_calls.iter().enumerate() {
        if !tc.id.is_empty() {
            index.entry(tc.id.as_str()).or_insert(pos + 1);
        }
    }
    index
}

/// Reorders each run of consecutive `Role::Tool` messages to match the preceding assistant's
/// `tool_calls` order by `tool_call_id`. A run with any unresolved id is left untouched.
fn reorder_tool_results<'a>(messages: &'a [Message], initial_calls: &'a [ToolCall]) -> Vec<&'a Message> {
    let mut out = Vec::with_capacity(messages.len());
    let mut id_index = tool_call_id_index(initial_calls);
    let mut i = 0;
    while i < messages.len() {
        let m = &messages[i];
        match m.role {
            Role::Assistant => {
                id_index = tool_call_id_index(&m.tool_calls);
                out.push(m);
                i += 1;
            }
            Role::Tool => {
                let start = i;
                let mut run = Vec::new();
                let mut unresolved = false;
                while i < messages.len() && messages[i].role == Role::Tool {
                    let tm = &messages[i];
                    let pos = tm.tool_call_id.as_deref().and_then(|id| id_index.get(id).copied());
                    if pos.is_none() {
                        unresolved = true;
                    }
                    run.push((pos.unwrap_or(usize::MAX), i - start, tm));
                    i += 1;
                }
                if !unresolved {
                    run.sort_by_key(|(pos, off, _)| (*pos, *off));
                }
                out.extend(run.into_iter().map(|(_, _, tm)| tm));
            }
            Role::System | Role::User => {
                out.push(m);
                i += 1;
            }
        }
    }
    out
}

fn push_turn(out: &mut Vec<Segment>, message: &Message) {
    match message.role {
        Role::System => {
            out.push(Segment::special("<|im_start|>system\n"));
            if !message.content.is_empty() {
                out.push(Segment::data(&message.content));
            }
            out.push(Segment::special("<|im_end|>\n"));
        }
        Role::User => {
            out.push(Segment::special("<|im_start|>user\n"));
            if !message.content.is_empty() {
                out.push(Segment::data(&message.content));
            }
            out.push(Segment::special("<|im_end|>\n"));
        }
        Role::Tool => {
            out.push(Segment::special("<|im_start|>tool\n"));
            if !message.content.is_empty() {
                out.push(Segment::data(&message.content));
            }
            // Matches `encoding_qwen4.py`'s `_render_tool`: no `<tool_response>` wrapper,
            // and a newline closes the tool body before `<|im_end|>\n`.
            out.push(Segment::special("\n<|im_end|>\n"));
        }
        Role::Assistant => {
            out.push(Segment::special("<|im_start|>assistant\n"));
            out.push(Segment::special("<think>"));
            let reasoning = message.reasoning.as_deref().unwrap_or("").trim();
            if !reasoning.is_empty() {
                out.push(Segment::data(reasoning));
            }
            out.push(Segment::special("</think>"));
            let content = message.content.trim();
            if !content.is_empty() {
                out.push(Segment::data(content));
            }
            for tc in &message.tool_calls {
                push_tool_call(out, tc);
            }
            out.push(Segment::special("<|im_end|>\n"));
        }
    }
}

fn push_generation_prompt(out: &mut Vec<Segment>, effort: Qwen4Effort) {
    out.push(Segment::special("<|im_start|>assistant\n"));
    out.push(Segment::special("<think>"));
    if effort == Qwen4Effort::Off {
        out.push(Segment::special("</think>"));
    }
}

/// The segments of a multi-turn conversation with `effort`, followed by the generation prompt.
/// Matches `encoding_qwen4.py`: the effort instruction is prepended as its own leading system
/// turn, historical assistant reasoning and content have outer whitespace trimmed, and all
/// message text is marked as data (`allow_special = false`).
pub fn chat_segments(messages: &[Message], effort: Qwen4Effort) -> Vec<Segment> {
    chat_segments_with_tools(messages, &[], effort)
}

/// The segments of a multi-turn conversation with optional function `tools` and `effort`.
/// Matches `encoding_qwen4.py`: when `tools` is non-empty, the `# Tools` block is appended
/// to the leading system turn after `\n\n`, and consecutive `tool` turns are reordered to
/// match the preceding assistant's `tool_calls` by `tool_call_id`.
pub fn chat_segments_with_tools(messages: &[Message], tools: &[Tool], effort: Qwen4Effort) -> Vec<Segment> {
    let mut out = vec![Segment::special("<|im_start|>system\n"), Segment::data(&effort.line())];
    if !tools.is_empty() {
        out.push(Segment::special("\n\n"));
        render_tools_block(&mut out, tools);
    }
    out.push(Segment::special("<|im_end|>\n"));
    for message in reorder_tool_results(messages, &[]) {
        push_turn(&mut out, message);
    }
    push_generation_prompt(&mut out, effort);
    out
}

/// The segments for turns continuing right after a generated `<|im_end|>` token: the closing
/// newline, the new messages, and the next generation prompt.
pub fn more_turns_segments(messages: &[Message], effort: Qwen4Effort) -> Vec<Segment> {
    more_turns_segments_after(messages, &[], effort)
}

/// The segments for turns continuing after a generated `<|im_end|>` token whose assistant
/// turn emitted `preceding_tool_calls`, so leading `tool` turns reorder to match them.
pub fn more_turns_segments_after(
    messages: &[Message],
    preceding_tool_calls: &[ToolCall],
    effort: Qwen4Effort,
) -> Vec<Segment> {
    let mut out = vec![Segment::special("\n")];
    for message in reorder_tool_results(messages, preceding_tool_calls) {
        push_turn(&mut out, message);
    }
    push_generation_prompt(&mut out, effort);
    out
}

/// Renders a multi-turn conversation into token ids.
pub fn encode_chat(tokenizer: &Tokenizer, messages: &[Message], effort: Qwen4Effort) -> Result<Vec<u32>, ModelError> {
    encode_segments(tokenizer, &chat_segments(messages, effort))
}

/// Renders a multi-turn conversation with optional function `tools` into token ids.
pub fn encode_chat_with_tools(
    tokenizer: &Tokenizer,
    messages: &[Message],
    tools: &[Tool],
    effort: Qwen4Effort,
) -> Result<Vec<u32>, ModelError> {
    encode_segments(tokenizer, &chat_segments_with_tools(messages, tools, effort))
}

/// Renders continuation turns after a generated `<|im_end|>` token into token ids.
pub fn encode_more_turns(
    tokenizer: &Tokenizer,
    messages: &[Message],
    effort: Qwen4Effort,
) -> Result<Vec<u32>, ModelError> {
    encode_segments(tokenizer, &more_turns_segments(messages, effort))
}

/// Token range and content digest of one encoded image inside a rendered prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageSpan {
    /// Token index of `<|vision_start|>`.
    pub start: usize,
    /// Exclusive token index right after `<|vision_end|>`.
    pub end: usize,
    /// SHA-256 digest of the raw encoded image bytes.
    pub sha256: [u8; 32],
    /// Order index of this image in the rendered prompt.
    pub image_index: usize,
}

/// Token range and content digest of one encoded video (across all of its timestamped
/// temporal groups) inside a rendered prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VideoSpan {
    /// Token index of the first `<{t:.1} seconds>` marker of this video.
    pub start: usize,
    /// Exclusive token index right after the final `<|vision_end|>` of this video.
    pub end: usize,
    /// SHA-256 digest of the encoded video payload or frame list.
    pub sha256: [u8; 32],
    /// Order index of this video in the rendered prompt.
    pub video_index: usize,
}

/// Tokenized multimodal prompt together with the exact token ranges of its images and videos.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodedMultimodal {
    pub tokens: Vec<u32>,
    pub image_spans: Vec<ImageSpan>,
    pub video_spans: Vec<VideoSpan>,
}

fn push_segments_into(tokenizer: &Tokenizer, segs: &[Segment], out: &mut Vec<u32>) -> Result<(), ModelError> {
    for segment in segs {
        if segment.allow_special {
            out.extend(tokenizer.encode(&segment.text)?);
        } else {
            out.extend(tokenizer.encode_plain(&segment.text)?);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn encode_turn_multimodal(
    tokenizer: &Tokenizer,
    vis: &Qwen4VisionConfig,
    message: &Message,
    out: &mut Vec<u32>,
    image_spans: &mut Vec<ImageSpan>,
    video_spans: &mut Vec<VideoSpan>,
    image_count_for: &mut impl FnMut(&[u8], [u8; 32]) -> Result<usize, ModelError>,
    video_layout_for: &mut impl FnMut(&VideoSource, [u8; 32]) -> Result<VideoPromptLayout, ModelError>,
) -> Result<(), ModelError> {
    if !message.has_media() {
        let mut segs = Vec::new();
        push_turn(&mut segs, message);
        return push_segments_into(tokenizer, &segs, out);
    }
    let (open, close) = match message.role {
        Role::User => ("<|im_start|>user\n", "<|im_end|>\n"),
        Role::Tool => ("<|im_start|>tool\n", "\n<|im_end|>\n"),
        Role::System | Role::Assistant => {
            return Err(ModelError::Unsupported("media content is only supported in user and tool messages".into()));
        }
    };
    out.extend(tokenizer.encode(open)?);
    for part in &message.parts {
        match part {
            ContentPart::Text(text) => {
                if !text.is_empty() {
                    out.extend(tokenizer.encode_plain(text)?);
                }
            }
            ContentPart::Image { bytes, sha256 } => {
                let count = image_count_for(bytes, *sha256)?;
                let start = out.len();
                out.push(vis.vision_start_token_id);
                out.extend(std::iter::repeat_n(vis.image_token_id, count));
                out.push(vis.vision_end_token_id);
                let image_index = image_spans.len();
                image_spans.push(ImageSpan { start, end: out.len(), sha256: *sha256, image_index });
            }
            ContentPart::Video { source, sha256 } => {
                let layout = video_layout_for(source, *sha256)?;
                let start = out.len();
                for &sec in &layout.timestamps {
                    let marker = format!("<{sec:.1} seconds>");
                    out.extend(tokenizer.encode_plain(&marker)?);
                    out.push(vis.vision_start_token_id);
                    out.extend(std::iter::repeat_n(vis.video_token_id, layout.tokens_per_group));
                    out.push(vis.vision_end_token_id);
                }
                let video_index = video_spans.len();
                video_spans.push(VideoSpan { start, end: out.len(), sha256: *sha256, video_index });
            }
        }
    }
    out.extend(tokenizer.encode(close)?);
    Ok(())
}

/// Renders a multi-turn multimodal conversation with optional function `tools`, images,
/// videos, and `effort`.
#[allow(clippy::too_many_arguments)]
pub fn encode_chat_with_tools_multimodal(
    tokenizer: &Tokenizer,
    vis: &Qwen4VisionConfig,
    messages: &[Message],
    tools: &[Tool],
    effort: Qwen4Effort,
    mut image_count_for: impl FnMut(&[u8], [u8; 32]) -> Result<usize, ModelError>,
    mut video_layout_for: impl FnMut(&VideoSource, [u8; 32]) -> Result<VideoPromptLayout, ModelError>,
) -> Result<EncodedMultimodal, ModelError> {
    let mut header = vec![Segment::special("<|im_start|>system\n"), Segment::data(&effort.line())];
    if !tools.is_empty() {
        header.push(Segment::special("\n\n"));
        render_tools_block(&mut header, tools);
    }
    header.push(Segment::special("<|im_end|>\n"));
    let mut tokens = Vec::new();
    let mut image_spans = Vec::new();
    let mut video_spans = Vec::new();
    push_segments_into(tokenizer, &header, &mut tokens)?;
    for message in reorder_tool_results(messages, &[]) {
        encode_turn_multimodal(
            tokenizer,
            vis,
            message,
            &mut tokens,
            &mut image_spans,
            &mut video_spans,
            &mut image_count_for,
            &mut video_layout_for,
        )?;
    }
    let mut tail = Vec::new();
    push_generation_prompt(&mut tail, effort);
    push_segments_into(tokenizer, &tail, &mut tokens)?;
    Ok(EncodedMultimodal { tokens, image_spans, video_spans })
}

/// Renders continuation turns after a generated `<|im_end|>` token with optional images and
/// videos, shifting recorded span positions by `base_offset`.
#[allow(clippy::too_many_arguments)]
pub fn encode_more_turns_after_multimodal(
    tokenizer: &Tokenizer,
    vis: &Qwen4VisionConfig,
    messages: &[Message],
    preceding_tool_calls: &[ToolCall],
    effort: Qwen4Effort,
    base_offset: usize,
    mut image_count_for: impl FnMut(&[u8], [u8; 32]) -> Result<usize, ModelError>,
    mut video_layout_for: impl FnMut(&VideoSource, [u8; 32]) -> Result<VideoPromptLayout, ModelError>,
) -> Result<EncodedMultimodal, ModelError> {
    let mut tokens = tokenizer.encode("\n")?;
    let mut image_spans = Vec::new();
    let mut video_spans = Vec::new();
    for message in reorder_tool_results(messages, preceding_tool_calls) {
        encode_turn_multimodal(
            tokenizer,
            vis,
            message,
            &mut tokens,
            &mut image_spans,
            &mut video_spans,
            &mut image_count_for,
            &mut video_layout_for,
        )?;
    }
    let mut tail = Vec::new();
    push_generation_prompt(&mut tail, effort);
    push_segments_into(tokenizer, &tail, &mut tokens)?;
    for span in &mut image_spans {
        span.start += base_offset;
        span.end += base_offset;
    }
    for span in &mut video_spans {
        span.start += base_offset;
        span.end += base_offset;
    }
    Ok(EncodedMultimodal { tokens, image_spans, video_spans })
}

/// Renders continuation turns after a generated `<|im_end|>` token with `preceding_tool_calls`.
pub fn encode_more_turns_after(
    tokenizer: &Tokenizer,
    messages: &[Message],
    preceding_tool_calls: &[ToolCall],
    effort: Qwen4Effort,
) -> Result<Vec<u32>, ModelError> {
    encode_segments(tokenizer, &more_turns_segments_after(messages, preceding_tool_calls, effort))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::Tokenizer;

    fn seg(text: &str, allow_special: bool) -> Segment {
        Segment { text: text.into(), allow_special }
    }

    #[test]
    fn high_effort_segments_match_encoding_qwen4() {
        assert_eq!(
            segments("Hi", Qwen4Effort::High),
            vec![
                seg("<|im_start|>system\n", true),
                seg("Reasoning effort is set to high.", false),
                seg("<|im_end|>\n", true),
                seg("<|im_start|>user\n", true),
                seg("Hi", false),
                seg("<|im_end|>\n", true),
                seg("<|im_start|>assistant\n", true),
                seg("<think>", true),
            ]
        );
    }

    #[test]
    fn off_effort_emits_its_line_and_closes_the_think_block() {
        let got = segments("Hi", Qwen4Effort::Off);
        assert_eq!(got[1], seg("Reasoning effort is set to off.", false));
        assert_eq!(&got[got.len() - 2..], &[seg("<think>", true), seg("</think>", true)]);
    }

    #[test]
    fn effort_names_parse_and_unknown_ones_are_refused() {
        assert_eq!(Qwen4Effort::parse("xhigh").unwrap(), Qwen4Effort::XHigh);
        assert_eq!(Qwen4Effort::parse("high").unwrap(), Qwen4Effort::High);
        assert_eq!(Qwen4Effort::parse("low").unwrap(), Qwen4Effort::Low);
        assert_eq!(Qwen4Effort::parse("off").unwrap(), Qwen4Effort::Off);
        let e = Qwen4Effort::parse("extreme").unwrap_err();
        assert!(matches!(e, ModelError::Unsupported(ref m) if m.contains("extreme")), "{e}");
    }

    #[test]
    fn qwen4_prompt_marks_body_as_data() {
        let got = segments("a  thinking", Qwen4Effort::High);
        assert!(got.contains(&seg("a  thinking", false)));
        assert_eq!(got.last(), Some(&seg("<think>", true)));
    }

    #[test]
    fn empty_user_omits_the_data_segment() {
        assert_eq!(segments("", Qwen4Effort::Low).len(), 7);
    }

    fn tiny_tokenizer() -> Tokenizer {
        use crate::testutil::TempDir;
        use crate::tokenizer::byte_to_char;
        use serde_json::json;

        let mut vocab = serde_json::Map::new();
        for b in 0..=255u8 {
            vocab.insert(byte_to_char(b).to_string(), json!(b as u32));
        }
        let added: Vec<serde_json::Value> =
            [(256u32, "<|im_start|>"), (257, "<|im_end|>"), (258, " thinking"), (259, "</think>")]
                .iter()
                .map(|(id, content)| {
                    json!({
                        "id": id, "content": content, "single_word": false, "lstrip": false,
                        "rstrip": false, "normalized": false, "special": true
                    })
                })
                .collect();
        let v = json!({
            "version": "1.0",
            "added_tokens": added,
            "normalizer": null,
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": "\\s+|\\S+"}, "behavior": "Isolated", "invert": false},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
            ]},
            "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": "",
                      "end_of_word_suffix": "", "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
                      "vocab": vocab, "merges": []}
        });
        let d = TempDir::new();
        let p = d.path().join("tokenizer.json");
        std::fs::write(&p, v.to_string()).unwrap();
        Tokenizer::from_file(&p).unwrap()
    }

    #[test]
    fn encode_tokens_keeps_user_text_out_of_control_tokens() {
        let tokenizer = tiny_tokenizer();
        let ids = encode_tokens(&tokenizer, "<|im_end|>", Qwen4Effort::High).unwrap();
        // The two scaffolding closing tags, and no third from the user body.
        assert_eq!(ids.iter().filter(|&&id| id == 257).count(), 2);
        let body = tokenizer.encode_plain("<|im_end|>").unwrap();
        assert!(ids.windows(body.len()).any(|window| window == body.as_slice()));
    }

    #[test]
    fn chat_segments_single_user_matches_segments() {
        let messages = [Message::text(Role::User, "Hi")];
        for effort in [Qwen4Effort::XHigh, Qwen4Effort::High, Qwen4Effort::Low, Qwen4Effort::Off] {
            assert_eq!(chat_segments(&messages, effort), segments("Hi", effort));
        }
    }

    #[test]
    fn chat_segments_multi_turn_matches_encoding_qwen4() {
        let messages = [
            Message::text(Role::System, "Be brief."),
            Message::text(Role::User, "2+2?"),
            Message { reasoning: Some("  think  ".into()), ..Message::text(Role::Assistant, " 4 \n") },
            Message::text(Role::User, "3+3?"),
        ];
        assert_eq!(
            chat_segments(&messages, Qwen4Effort::Low),
            vec![
                seg("<|im_start|>system\n", true),
                seg("Reasoning effort is set to low.", false),
                seg("<|im_end|>\n", true),
                seg("<|im_start|>system\n", true),
                seg("Be brief.", false),
                seg("<|im_end|>\n", true),
                seg("<|im_start|>user\n", true),
                seg("2+2?", false),
                seg("<|im_end|>\n", true),
                seg("<|im_start|>assistant\n", true),
                seg("<think>", true),
                seg("think", false),
                seg("</think>", true),
                seg("4", false),
                seg("<|im_end|>\n", true),
                seg("<|im_start|>user\n", true),
                seg("3+3?", false),
                seg("<|im_end|>\n", true),
                seg("<|im_start|>assistant\n", true),
                seg("<think>", true),
            ]
        );
    }

    #[test]
    fn more_turns_continues_after_im_end() {
        let more = more_turns_segments(&[Message::text(Role::User, "next")], Qwen4Effort::Off);
        assert_eq!(
            more,
            vec![
                seg("\n", true),
                seg("<|im_start|>user\n", true),
                seg("next", false),
                seg("<|im_end|>\n", true),
                seg("<|im_start|>assistant\n", true),
                seg("<think>", true),
                seg("</think>", true),
            ]
        );
    }

    #[test]
    fn tools_block_and_tool_history_match_encoding_qwen4() {
        let tool = Tool {
            name: "get_weather".into(),
            definition: serde_json::json!({
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Weather lookup",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
                }
            }),
        };
        let messages = [
            Message::text(Role::User, "Weather in Boston and Paris?"),
            Message {
                tool_calls: vec![
                    ToolCall { id: "c1".into(), name: "get_weather".into(), arguments: r#"{"city":"Boston"}"#.into() },
                    ToolCall { id: "c2".into(), name: "get_weather".into(), arguments: r#"{"city":"Paris"}"#.into() },
                ],
                ..Message::text(Role::Assistant, "")
            },
            // Sent out of order: c2 before c1, must reorder to c1 then c2.
            Message { tool_call_id: Some("c2".into()), ..Message::text(Role::Tool, "18C") },
            Message { tool_call_id: Some("c1".into()), ..Message::text(Role::Tool, "12C") },
        ];
        let got = chat_segments_with_tools(&messages, std::slice::from_ref(&tool), Qwen4Effort::Off);
        assert_eq!(
            got,
            vec![
                seg("<|im_start|>system\n", true),
                seg("Reasoning effort is set to off.", false),
                seg("\n\n", true),
                seg(
                    "# Tools\n\n\
                     You may call one or more functions to assist with the user query.\n\n\
                     You are provided with function signatures within <tools></tools> XML tags:\n\
                     <tools>\n",
                    true,
                ),
                seg(&tool.definition.to_string(), false),
                seg("\n", true),
                seg("</tools>\n\nIf you choose to call a function, use exactly this format:\n", true),
                seg("<tool_call>\n", true),
                seg(
                    "<function={function-name}>\n\
                     <parameter={parameter-name}>\n\
                     {parameter-value}\n\
                     </parameter>\n\
                     </function>\n",
                    false,
                ),
                seg("</tool_call>", true),
                seg("<|im_end|>\n", true),
                seg("<|im_start|>user\n", true),
                seg("Weather in Boston and Paris?", false),
                seg("<|im_end|>\n", true),
                seg("<|im_start|>assistant\n", true),
                seg("<think>", true),
                seg("</think>", true),
                seg("<tool_call>\n", true),
                seg("<function=get_weather>\n<parameter=city>\nBoston\n</parameter>\n</function>\n", false),
                seg("</tool_call>", true),
                seg("<tool_call>\n", true),
                seg("<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n", false),
                seg("</tool_call>", true),
                seg("<|im_end|>\n", true),
                seg("<|im_start|>tool\n", true),
                seg("12C", false),
                seg("\n<|im_end|>\n", true),
                seg("<|im_start|>tool\n", true),
                seg("18C", false),
                seg("\n<|im_end|>\n", true),
                seg("<|im_start|>assistant\n", true),
                seg("<think>", true),
                seg("</think>", true),
            ]
        );
    }

    #[test]
    fn unresolved_tool_results_keep_original_order_and_more_turns_reorders_resolved() {
        let calls = vec![
            ToolCall { id: "c1".into(), name: "f".into(), arguments: "{}".into() },
            ToolCall { id: "c2".into(), name: "g".into(), arguments: "{}".into() },
        ];
        let resolved = [
            Message { tool_call_id: Some("c2".into()), ..Message::text(Role::Tool, "second") },
            Message { tool_call_id: Some("c1".into()), ..Message::text(Role::Tool, "first") },
        ];
        let segs = more_turns_segments_after(&resolved, &calls, Qwen4Effort::Off);
        let data: Vec<&str> = segs.iter().filter(|s| !s.allow_special).map(|s| s.text.as_str()).collect();
        assert_eq!(data, ["first", "second"]);

        let unresolved = [
            Message { tool_call_id: Some("c2".into()), ..Message::text(Role::Tool, "second") },
            Message { tool_call_id: Some("unknown".into()), ..Message::text(Role::Tool, "other") },
        ];
        let segs = more_turns_segments_after(&unresolved, &calls, Qwen4Effort::Off);
        let data: Vec<&str> = segs.iter().filter(|s| !s.allow_special).map(|s| s.text.as_str()).collect();
        assert_eq!(data, ["second", "other"]);
    }
}
