//! The model's reply, token by token, cut into what it thought and what it said.
//!
//! A reply is a run of messages. Each opens with the model's role token and a token saying
//! what kind of content follows, and closes with an end-of-message token; after the last
//! one comes the token that ends the turn. Thinking and text are the kinds passed on; any
//! other kind is dropped.

use dluth_model::inkling::prompt::{Tool, ToolCall};
use dluth_model::nemochonk::{SpecialTokenPolicy, TekkenTokenizer};
use dluth_model::tokenizer::Tokenizer;
use serde_json::{Map, Value};
use std::borrow::Cow;

/// A piece of a reply, in the order the model produced it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Delta {
    Reasoning(String),
    Content(String),
    ToolCall { index: usize, call: ToolCall },
}

/// The ids of the tokens that structure a reply. One a tokenizer does not have is None and
/// never matches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Markers {
    pub message_model: Option<u32>,
    pub content_text: Option<u32>,
    pub content_thinking: Option<u32>,
    pub end_message: Option<u32>,
    pub end_turn: Option<u32>,
}

impl Markers {
    pub fn of(tokenizer: &Tokenizer) -> Self {
        Markers {
            message_model: tokenizer.token_id("<|message_model|>"),
            content_text: tokenizer.token_id("<|content_text|>"),
            content_thinking: tokenizer.token_id("<|content_thinking|>"),
            end_message: tokenizer.token_id("<|end_message|>"),
            end_turn: tokenizer.token_id("<|content_model_end_sampling|>"),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Channel {
    /// Between messages. Text here (a reply that does not open a message) is taken as text.
    Outside,
    /// After the role token, before the kind of content is known.
    Header,
    Thinking,
    Text,
}

/// Tokens of text held back at most while their bytes end in the middle of a character.
const HELD_TOKENS: usize = 8;

/// Turns a reply's tokens into pieces of text.
pub struct ReplyReader<'t> {
    tokenizer: &'t Tokenizer,
    markers: Markers,
    channel: Channel,
    pending: Vec<u32>,
    reasoning_tokens: usize,
}

impl<'t> ReplyReader<'t> {
    pub fn new(tokenizer: &'t Tokenizer, markers: Markers) -> Self {
        ReplyReader { tokenizer, markers, channel: Channel::Outside, pending: Vec::new(), reasoning_tokens: 0 }
    }

    /// Number of generated tokens read inside the thinking channel.
    pub fn reasoning_tokens(&self) -> usize {
        self.reasoning_tokens
    }

    fn flush(&mut self) -> Option<Delta> {
        if self.pending.is_empty() {
            return None;
        }
        let text = self.tokenizer.decode(&self.pending);
        self.pending.clear();
        Some(match self.channel {
            Channel::Thinking => Delta::Reasoning(text),
            _ => Delta::Content(text),
        })
    }

    /// The next token of the reply. Returns the text that is now complete, if any.
    pub fn push(&mut self, token: u32) -> Option<Delta> {
        let is = |marker: Option<u32>| marker == Some(token);
        let m = self.markers;
        if is(m.message_model) {
            let out = self.flush();
            self.channel = Channel::Header;
            return out;
        }
        if is(m.end_message) || is(m.end_turn) {
            let out = self.flush();
            self.channel = Channel::Outside;
            return out;
        }
        if self.channel == Channel::Header {
            if is(m.content_text) {
                self.channel = Channel::Text;
            } else if is(m.content_thinking) {
                self.channel = Channel::Thinking;
            }
            // Anything else in a header (a name, another kind of content) is dropped, and
            // so is that message's content: the channel stays Header until it ends.
            return None;
        }
        if is(m.content_text) || is(m.content_thinking) {
            // A kind-of-content token outside a header is not text to show.
            return None;
        }
        if self.channel == Channel::Thinking {
            self.reasoning_tokens += 1;
        }
        self.pending.push(token);
        // A character can be split across tokens. Hold the tokens back while their bytes
        // end in half a character, but not forever: bytes that never become one are shown
        // as the replacement character.
        let text = self.tokenizer.decode(&self.pending);
        if text.ends_with('\u{FFFD}') && self.pending.len() < HELD_TOKENS {
            return None;
        }
        self.flush()
    }

    /// The end of the reply: whatever was still held back.
    pub fn finish(&mut self) -> Option<Delta> {
        self.flush()
    }
}

/// Watches the text of a reply for strings that end it. Text is passed on a little late:
/// what might still turn out to be the beginning of such a string is held back.
pub struct StopFilter {
    stops: Vec<String>,
    held: String,
    longest: usize,
}

impl StopFilter {
    /// Empty strings are ignored.
    pub fn new(stops: &[String]) -> Self {
        let stops: Vec<String> = stops.iter().filter(|s| !s.is_empty()).cloned().collect();
        let longest = stops.iter().map(|s| s.len()).max().unwrap_or(0);
        StopFilter { stops, held: String::new(), longest }
    }

    /// More text. Returns what can be passed on, and whether a stop string was reached (in
    /// which case nothing more should be pushed; the stop string itself is not passed on).
    pub fn push(&mut self, text: &str) -> (String, bool) {
        if self.stops.is_empty() {
            return (text.to_string(), false);
        }
        self.held.push_str(text);
        if let Some(at) = self.stops.iter().filter_map(|s| self.held.find(s.as_str())).min() {
            let out = self.held[..at].to_string();
            self.held.clear();
            return (out, true);
        }
        // The last `longest - 1` bytes could be the start of a stop string.
        let mut keep_from = self.held.len().saturating_sub(self.longest - 1);
        while !self.held.is_char_boundary(keep_from) {
            keep_from -= 1;
        }
        let out = self.held[..keep_from].to_string();
        self.held.drain(..keep_from);
        (out, false)
    }

    /// The end of the text: what was held back.
    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

/// The ids of the Qwen4 tokens that structure a reply. One a tokenizer does not have is
/// None and never matches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Qwen4Markers {
    pub think_open: Option<u32>,
    pub think_close: Option<u32>,
    pub tool_call_open: Option<u32>,
    pub tool_call_close: Option<u32>,
    pub im_end: Option<u32>,
    pub end_of_text: Option<u32>,
}

impl Qwen4Markers {
    pub fn of(tokenizer: &Tokenizer) -> Self {
        Qwen4Markers {
            think_open: tokenizer.token_id("<think>"),
            think_close: tokenizer.token_id("</think>"),
            tool_call_open: tokenizer.token_id("<tool_call>"),
            tool_call_close: tokenizer.token_id("</tool_call>"),
            im_end: tokenizer.token_id("<|im_end|>"),
            end_of_text: tokenizer.token_id("<|endoftext|>"),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Qwen4Channel {
    Thinking,
    Text,
    ToolCall,
    Done,
}

fn collect_schema_types(schema: &Value, out: &mut Vec<&'static str>) {
    if let Some(t) = schema.get("type") {
        match t {
            Value::String(s) => {
                if let Some(norm) = normalize_schema_type(s) {
                    if !out.contains(&norm) {
                        out.push(norm);
                    }
                }
            }
            Value::Array(items) => {
                for item in items {
                    if let Some(norm) = item.as_str().and_then(normalize_schema_type) {
                        if !out.contains(&norm) {
                            out.push(norm);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    for branch_key in ["anyOf", "oneOf"] {
        if let Some(Value::Array(branches)) = schema.get(branch_key) {
            for branch in branches {
                collect_schema_types(branch, out);
            }
        }
    }
    if let Some(Value::Array(vals)) = schema.get("enum") {
        for v in vals {
            let norm = value_schema_type(v);
            if !out.contains(&norm) {
                out.push(norm);
            }
        }
    }
}

fn normalize_schema_type(name: &str) -> Option<&'static str> {
    match name {
        "string" => Some("string"),
        "integer" => Some("integer"),
        "number" => Some("number"),
        "boolean" => Some("boolean"),
        "object" => Some("object"),
        "array" => Some("array"),
        "null" => Some("null"),
        _ => None,
    }
}

fn value_schema_type(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(n) if n.is_i64() || n.is_u64() => "integer",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn matches_schema_type(v: &Value, ty: &str) -> bool {
    match ty {
        "null" => v.is_null(),
        "boolean" => v.is_boolean(),
        "integer" => v.as_i64().is_some() || v.as_u64().is_some(),
        "number" => v.is_number(),
        "string" => v.is_string(),
        "array" => v.is_array(),
        "object" => v.is_object(),
        _ => false,
    }
}

fn param_schema<'a>(tools: &'a [Tool], fn_name: &str, key: &str) -> Option<&'a Value> {
    let tool = tools.iter().find(|t| t.name == fn_name)?;
    tool.definition.get("function")?.get("parameters")?.get("properties")?.get(key)
}

fn decode_param_value(raw: &str, schema: Option<&Value>) -> Value {
    let mut allowed = Vec::new();
    if let Some(s) = schema {
        collect_schema_types(s, &mut allowed);
    }
    if allowed.as_slice() == ["string"] {
        return Value::String(raw.to_string());
    }
    let trimmed = raw.trim();
    if let Ok(parsed) = serde_json::from_str::<Value>(trimmed) {
        if allowed.is_empty() || allowed.iter().any(|ty| matches_schema_type(&parsed, ty)) {
            return parsed;
        }
    }
    // Qwen4 occasionally emits Python-cased boolean/null literals (`True`, `False`, `None`)
    // inside XML tool parameters; coerce them when the tool schema expects that type.
    if allowed.contains(&"boolean") {
        if trimmed.eq_ignore_ascii_case("true") {
            return Value::Bool(true);
        }
        if trimmed.eq_ignore_ascii_case("false") {
            return Value::Bool(false);
        }
    }
    if allowed.contains(&"null") && trimmed == "None" {
        return Value::Null;
    }
    Value::String(raw.to_string())
}

fn strip_protocol_newlines(raw: &str) -> &str {
    let s = raw.strip_prefix("\r\n").or_else(|| raw.strip_prefix('\n')).unwrap_or(raw);
    s.strip_suffix("\r\n").or_else(|| s.strip_suffix('\n')).unwrap_or(s)
}

/// Parses the XML body inside Qwen4's `<tool_call>...</tool_call>` delimiters:
/// `<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>`.
/// Returns `None` for any malformed markup so the caller falls back to plain text.
pub fn parse_qwen4_tool_call(body: &str, tools: &[Tool]) -> Option<(String, String)> {
    let trimmed = body.trim();
    let rest = trimmed.strip_prefix("<function=")?;
    let rest = rest.strip_suffix("</function>")?;
    let gt = rest.find('>')?;
    let name = rest[..gt].trim();
    if name.is_empty() || name.contains('<') || name.contains('\n') || name.contains('\r') {
        return None;
    }
    let mut inner = &rest[gt + 1..];
    let mut args = Map::new();
    loop {
        inner = inner.trim_start_matches([' ', '\t', '\r', '\n']);
        if inner.is_empty() {
            break;
        }
        let p_rest = inner.strip_prefix("<parameter=")?;
        let k_end = p_rest.find('>')?;
        let key = p_rest[..k_end].trim();
        if key.is_empty() || key.contains('<') || key.contains('\n') || key.contains('\r') {
            return None;
        }
        let after_gt = &p_rest[k_end + 1..];
        let close = after_gt.find("</parameter>")?;
        let raw_val = strip_protocol_newlines(&after_gt[..close]);
        let decoded = decode_param_value(raw_val, param_schema(tools, name, key));
        args.insert(key.to_string(), decoded);
        inner = &after_gt[close + "</parameter>".len()..];
    }
    Some((name.to_string(), Value::Object(args).to_string()))
}

/// Turns a Qwen4 reply's tokens into reasoning, text, and validated tool-call pieces.
///
/// When `thinking` is true (the prompt ended with `<think>`), tokens emit `Delta::Reasoning`
/// until `</think>`, then `Delta::Content` (and `Delta::ToolCall` when `tools` is non-empty)
/// until `<|im_end|>` or `<|endoftext|>`. When `thinking` is false (`reasoning_effort == off`),
/// tokens emit `Delta::Content` from the start. Any malformed or unclosed `<tool_call>` block
/// is flushed back as plain `Delta::Content` text rather than an invalid call.
pub struct Qwen4ReplyReader<'t> {
    tokenizer: &'t Tokenizer,
    markers: Qwen4Markers,
    channel: Qwen4Channel,
    pending: Vec<u32>,
    tools: Cow<'t, [Tool]>,
    call_id_prefix: String,
    tool_tokens: Vec<u32>,
    next_tool_index: usize,
    reasoning_tokens: usize,
}

impl<'t> Qwen4ReplyReader<'t> {
    pub fn new(tokenizer: &'t Tokenizer, markers: Qwen4Markers, thinking: bool) -> Self {
        let channel = if thinking { Qwen4Channel::Thinking } else { Qwen4Channel::Text };
        Qwen4ReplyReader {
            tokenizer,
            markers,
            channel,
            pending: Vec::new(),
            tools: Cow::Borrowed(&[]),
            call_id_prefix: "call".into(),
            tool_tokens: Vec::new(),
            next_tool_index: 0,
            reasoning_tokens: 0,
        }
    }

    /// Number of generated tokens read inside `<think>...</think>`.
    pub fn reasoning_tokens(&self) -> usize {
        self.reasoning_tokens
    }

    /// Whether the reader is currently inside the `<think>...</think>` channel.
    pub fn in_thinking(&self) -> bool {
        self.channel == Qwen4Channel::Thinking
    }

    pub fn with_tools(
        tokenizer: &'t Tokenizer,
        markers: Qwen4Markers,
        thinking: bool,
        tools: &'t [Tool],
        call_id_prefix: impl Into<String>,
    ) -> Self {
        let mut reader = Self::new(tokenizer, markers, thinking);
        reader.tools = Cow::Borrowed(tools);
        reader.call_id_prefix = call_id_prefix.into();
        reader
    }

    pub fn with_owned_tools(
        tokenizer: &'t Tokenizer,
        markers: Qwen4Markers,
        thinking: bool,
        tools: Vec<Tool>,
        call_id_prefix: impl Into<String>,
    ) -> Self {
        let mut reader = Self::new(tokenizer, markers, thinking);
        reader.tools = Cow::Owned(tools);
        reader.call_id_prefix = call_id_prefix.into();
        reader
    }

    fn flush(&mut self) -> Option<Delta> {
        if self.pending.is_empty() {
            return None;
        }
        let text = self.tokenizer.decode(&self.pending);
        self.pending.clear();
        match self.channel {
            Qwen4Channel::Thinking => Some(Delta::Reasoning(text)),
            Qwen4Channel::Text => Some(Delta::Content(text)),
            Qwen4Channel::ToolCall | Qwen4Channel::Done => None,
        }
    }

    fn flush_unclosed_tool(&mut self) -> Delta {
        let body = self.tokenizer.decode(&self.tool_tokens);
        self.tool_tokens.clear();
        Delta::Content(format!("<tool_call>{body}"))
    }

    /// The next token of the reply. Returns the piece that is now complete, if any.
    pub fn push(&mut self, token: u32) -> Option<Delta> {
        if self.channel == Qwen4Channel::Done {
            return None;
        }
        let is = |marker: Option<u32>| marker == Some(token);
        let m = self.markers;
        if self.channel == Qwen4Channel::ToolCall {
            if is(m.im_end) || is(m.end_of_text) {
                let out = self.flush_unclosed_tool();
                self.channel = Qwen4Channel::Done;
                return Some(out);
            }
            if is(m.tool_call_open) {
                // Previous `<tool_call>` was never closed; return it as text and start anew.
                return Some(self.flush_unclosed_tool());
            }
            if is(m.tool_call_close) {
                let body = self.tokenizer.decode(&self.tool_tokens);
                self.tool_tokens.clear();
                self.channel = Qwen4Channel::Text;
                return Some(match parse_qwen4_tool_call(&body, self.tools.as_ref()) {
                    Some((name, arguments)) => {
                        let index = self.next_tool_index;
                        self.next_tool_index += 1;
                        let id = format!("{}_{index}", self.call_id_prefix);
                        Delta::ToolCall { index, call: ToolCall { id, name, arguments } }
                    }
                    None => Delta::Content(format!("<tool_call>{body}</tool_call>")),
                });
            }
            self.tool_tokens.push(token);
            return None;
        }
        if is(m.im_end) || is(m.end_of_text) {
            let out = self.flush();
            self.channel = Qwen4Channel::Done;
            return out;
        }
        if is(m.think_close) {
            let out = self.flush();
            if self.channel == Qwen4Channel::Thinking {
                self.channel = Qwen4Channel::Text;
            }
            return out;
        }
        if is(m.think_open) {
            return None;
        }
        if !self.tools.is_empty() && self.channel == Qwen4Channel::Text && is(m.tool_call_open) {
            let out = self.flush();
            self.channel = Qwen4Channel::ToolCall;
            self.tool_tokens.clear();
            return out;
        }
        if self.channel == Qwen4Channel::Thinking {
            self.reasoning_tokens += 1;
        }
        self.pending.push(token);
        let text = self.tokenizer.decode(&self.pending);
        if text.ends_with('\u{FFFD}') && self.pending.len() < HELD_TOKENS {
            return None;
        }
        self.flush()
    }

    /// The end of the reply: whatever was still held back.
    pub fn finish(&mut self) -> Option<Delta> {
        if self.channel == Qwen4Channel::ToolCall {
            let out = self.flush_unclosed_tool();
            self.channel = Qwen4Channel::Done;
            return Some(out);
        }
        self.flush()
    }
}

/// The ids of the DeepSeek-V4.1 tokens that structure a reply.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeepseekV41Markers {
    pub think_open: Option<u32>,
    pub think_close: Option<u32>,
    pub eos: Option<u32>,
    pub dsml: Option<u32>,
}

impl DeepseekV41Markers {
    pub fn of(tokenizer: &Tokenizer) -> Self {
        DeepseekV41Markers {
            think_open: tokenizer.token_id(dluth_model::deepseek_v41::prompt::THINK_START),
            think_close: tokenizer.token_id(dluth_model::deepseek_v41::prompt::THINK_END),
            eos: tokenizer.token_id(dluth_model::deepseek_v41::prompt::EOS_TOKEN),
            dsml: tokenizer.token_id(dluth_model::deepseek_v41::prompt::DSML_TOKEN),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DeepseekV41Channel {
    Thinking,
    Text,
    DsmlBlock,
    Done,
}

const DSML_OPEN: &str = "\n\n<｜DSML｜ calls>\n";
const DSML_CLOSE: &str = "\n</｜DSML｜ calls>";

/// Length of the longest suffix of `s` that is a non-empty strict prefix of `DSML_OPEN`.
fn dsml_open_prefix_suffix_len(s: &str) -> usize {
    let max_k = s.len().min(DSML_OPEN.len().saturating_sub(1));
    for k in (1..=max_k).rev() {
        if s.is_char_boundary(s.len() - k) && DSML_OPEN.is_char_boundary(k) && s.ends_with(&DSML_OPEN[..k]) {
            return k;
        }
    }
    0
}

/// Turns a DeepSeek-V4.1 reply's tokens into streaming reasoning, text, and parallel DSML tool calls.
///
/// When `tools_enabled` is true, holds back only a trailing suffix that could begin
/// `"\n\n<｜DSML｜ calls>\n"` so an incoming DSML block never leaks markup into `Delta::Content`.
/// Any malformed or unclosed DSML block is flushed back as plain `Delta::Content`.
pub struct DeepseekV41ReplyReader<'t> {
    tokenizer: &'t Tokenizer,
    markers: DeepseekV41Markers,
    channel: DeepseekV41Channel,
    tools_enabled: bool,
    call_id_prefix: String,
    pending: Vec<u32>,
    held_text: String,
    dsml_raw: String,
    next_tool_index: usize,
    reasoning_tokens: usize,
}

impl<'t> DeepseekV41ReplyReader<'t> {
    pub fn new(
        tokenizer: &'t Tokenizer,
        markers: DeepseekV41Markers,
        thinking: bool,
        tools_enabled: bool,
        call_id_prefix: impl Into<String>,
    ) -> Self {
        let channel = if thinking { DeepseekV41Channel::Thinking } else { DeepseekV41Channel::Text };
        Self {
            tokenizer,
            markers,
            channel,
            tools_enabled,
            call_id_prefix: call_id_prefix.into(),
            pending: Vec::new(),
            held_text: String::new(),
            dsml_raw: String::new(),
            next_tool_index: 0,
            reasoning_tokens: 0,
        }
    }

    pub fn reasoning_tokens(&self) -> usize {
        self.reasoning_tokens
    }

    pub fn in_thinking(&self) -> bool {
        self.channel == DeepseekV41Channel::Thinking
    }

    fn drain_pending_text(&mut self) -> Option<String> {
        if self.pending.is_empty() {
            return None;
        }
        let text = self.tokenizer.decode(&self.pending);
        self.pending.clear();
        Some(text)
    }

    fn process_dsml_chunk(&mut self, chunk: &str, out: &mut Vec<Delta>) {
        self.dsml_raw.push_str(chunk);
        if let Some(close_at) = self.dsml_raw.find(DSML_CLOSE) {
            let body_end = close_at;
            let after_close = self.dsml_raw[close_at + DSML_CLOSE.len()..].to_string();
            let parsed = self.dsml_raw[..body_end]
                .strip_prefix(DSML_OPEN)
                .and_then(|body| dluth_model::deepseek_v41::parse_dsml_calls_body(body, &self.call_id_prefix));
            if let Some(calls) = parsed {
                self.dsml_raw.clear();
                self.channel = DeepseekV41Channel::Text;
                for mut call in calls {
                    let index = self.next_tool_index;
                    self.next_tool_index += 1;
                    call.id = format!("{}_{index}", self.call_id_prefix);
                    out.push(Delta::ToolCall { index, call });
                }
            } else {
                let raw_block = self.dsml_raw[..close_at + DSML_CLOSE.len()].to_string();
                self.dsml_raw.clear();
                self.channel = DeepseekV41Channel::Text;
                out.push(Delta::Content(raw_block));
            }
            if !after_close.is_empty() {
                self.emit_text_chunk(&after_close, out);
            }
        }
    }

    fn emit_text_chunk(&mut self, chunk: &str, out: &mut Vec<Delta>) {
        if chunk.is_empty() {
            return;
        }
        if !self.tools_enabled {
            out.push(Delta::Content(chunk.to_string()));
            return;
        }
        self.held_text.push_str(chunk);
        if let Some(open_at) = self.held_text.find(DSML_OPEN) {
            if open_at > 0 {
                out.push(Delta::Content(self.held_text[..open_at].to_string()));
            }
            let rest = self.held_text[open_at..].to_string();
            self.held_text.clear();
            self.channel = DeepseekV41Channel::DsmlBlock;
            self.dsml_raw.clear();
            self.process_dsml_chunk(&rest, out);
            return;
        }
        let keep = dsml_open_prefix_suffix_len(&self.held_text);
        let emit_len = self.held_text.len() - keep;
        if emit_len > 0 {
            let ready = self.held_text[..emit_len].to_string();
            self.held_text.drain(..emit_len);
            out.push(Delta::Content(ready));
        }
    }

    fn flush_held_text(&mut self, out: &mut Vec<Delta>) {
        if !self.held_text.is_empty() {
            out.push(Delta::Content(std::mem::take(&mut self.held_text)));
        }
    }

    fn flush_dsml_as_text(&mut self, out: &mut Vec<Delta>) {
        if !self.dsml_raw.is_empty() {
            out.push(Delta::Content(std::mem::take(&mut self.dsml_raw)));
        }
    }

    /// Feeds one generated token and appends any completed deltas to `out`.
    pub fn push(&mut self, token: u32, out: &mut Vec<Delta>) {
        if self.channel == DeepseekV41Channel::Done {
            return;
        }
        let is = |marker: Option<u32>| marker == Some(token);
        let m = self.markers;

        if is(m.eos) {
            self.finish(out);
            self.channel = DeepseekV41Channel::Done;
            return;
        }

        if self.channel == DeepseekV41Channel::DsmlBlock {
            self.pending.push(token);
            let piece = self.tokenizer.decode(&self.pending);
            if piece.ends_with('\u{FFFD}') && self.pending.len() < HELD_TOKENS {
                return;
            }
            self.pending.clear();
            self.process_dsml_chunk(&piece, out);
            return;
        }

        if is(m.think_close) {
            if let Some(text) = self.drain_pending_text() {
                if self.channel == DeepseekV41Channel::Thinking {
                    out.push(Delta::Reasoning(text));
                } else {
                    self.emit_text_chunk(&text, out);
                }
            }
            if self.channel == DeepseekV41Channel::Thinking {
                self.channel = DeepseekV41Channel::Text;
            }
            return;
        }
        if is(m.think_open) {
            return;
        }

        if self.channel == DeepseekV41Channel::Thinking {
            self.reasoning_tokens += 1;
        }
        self.pending.push(token);
        let text = self.tokenizer.decode(&self.pending);
        if text.ends_with('\u{FFFD}') && self.pending.len() < HELD_TOKENS {
            return;
        }
        self.pending.clear();
        match self.channel {
            DeepseekV41Channel::Thinking => out.push(Delta::Reasoning(text)),
            DeepseekV41Channel::Text => self.emit_text_chunk(&text, out),
            DeepseekV41Channel::DsmlBlock | DeepseekV41Channel::Done => {}
        }
    }

    /// Flushes any held-back bytes or unclosed DSML block at the end of the reply.
    pub fn finish(&mut self, out: &mut Vec<Delta>) {
        if let Some(text) = self.drain_pending_text() {
            match self.channel {
                DeepseekV41Channel::Thinking => out.push(Delta::Reasoning(text)),
                DeepseekV41Channel::Text => self.emit_text_chunk(&text, out),
                DeepseekV41Channel::DsmlBlock => self.process_dsml_chunk(&text, out),
                DeepseekV41Channel::Done => {}
            }
        }
        self.flush_held_text(out);
        self.flush_dsml_as_text(out);
    }
}

/// Special-token IDs structuring a Muse-Glimmer-1.5 Harmony reply.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MuseGlimmerMarkers {
    pub start: Option<u32>,
    pub message: Option<u32>,
    pub eom: Option<u32>,
    pub eot: Option<u32>,
    pub end_of_text: Option<u32>,
}

impl MuseGlimmerMarkers {
    pub fn of(tokenizer: &Tokenizer) -> Self {
        Self {
            start: tokenizer.token_id("<|start|>"),
            message: tokenizer.token_id("<|message|>"),
            eom: tokenizer.token_id("<|eom|>"),
            eot: tokenizer.token_id("<|eot|>"),
            end_of_text: tokenizer.token_id("<|end_of_text|>"),
        }
    }

    pub fn is_turn_end(self, token: u32) -> bool {
        self.eot == Some(token) || self.end_of_text == Some(token)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MuseGlimmerChannel {
    /// Reading `assistant to=<recipient>` before `<|message|>`.
    Header,
    /// Between `<|eom|>` and the next `<|start|>`.
    Outside,
    /// `to=self` private reasoning channel.
    Thinking,
    /// `to=user` or `to=commentary` user-visible text channel.
    Text,
    /// `to=<tool_name>` ATEM XML tool invocation channel.
    ToolCall,
    Done,
}

fn unescape_xml_attr(s: &str) -> String {
    s.replace("&quot;", "\"").replace("&#39;", "'").replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
}

fn find_attr_value<'a>(tag_attrs: &'a str, attr_name: &str) -> Option<&'a str> {
    let needle = format!("{attr_name}=\"");
    let start = tag_attrs.find(&needle)? + needle.len();
    let rest = &tag_attrs[start..];
    let end = rest.find('"')?;
    Some(&rest[..end])
}

fn tool_param_is_string(tools: &[Tool], tool_name: &str, param_name: &str) -> bool {
    tools
        .iter()
        .find(|t| t.name == tool_name)
        .and_then(|t| t.definition.get("function").unwrap_or(&t.definition).pointer("/parameters/properties"))
        .and_then(|p| p.get(param_name))
        .and_then(|s| s.get("type"))
        .and_then(Value::as_str)
        == Some("string")
}

fn resolve_atem_tool_name(raw: &str, tools: &[Tool]) -> String {
    if tools.iter().any(|t| t.name == raw) {
        return raw.to_string();
    }
    // Muse-Glimmer's chat template includes dotted `namespace.function` examples, so with flat
    // OpenAI tools the model occasionally emits `shell.shell`, `glob.glob`, or `functions.shell`.
    // When `raw` is not a registered tool, strip a single namespace prefix if `suffix` is a
    // registered flat tool and either the prefix is doubled/generic or no dotted tool shares that
    // suffix.
    if let Some((prefix, suffix)) = raw.rsplit_once('.') {
        if !suffix.is_empty() && tools.iter().any(|t| t.name == suffix) {
            let dot_suffix = format!(".{suffix}");
            let generic_or_doubled = prefix == suffix || matches!(prefix, "functions" | "tools" | "default_api");
            if generic_or_doubled || !tools.iter().any(|t| t.name.ends_with(&dot_suffix)) {
                return suffix.to_string();
            }
        }
    }
    raw.to_string()
}

/// Parses one ATEM `<atem:invoke name="..."><atem:parameter name="...">...</atem:parameter></atem:invoke>`
/// block into `(tool_name, json_arguments)`.
fn parse_atem_tool_call(body: &str, tools: &[Tool]) -> Option<(String, String)> {
    let invoke_open = body.find("<atem:invoke")?;
    let after_open = &body[invoke_open + "<atem:invoke".len()..];
    let gt = after_open.find('>')?;
    let invoke_attrs = &after_open[..gt];
    let raw_name = unescape_xml_attr(find_attr_value(invoke_attrs, "name")?);
    let name = resolve_atem_tool_name(&raw_name, tools);
    let inner_start = &after_open[gt + 1..];
    let invoke_close = inner_start.find("</atem:invoke>")?;
    let mut rest = &inner_start[..invoke_close];

    let mut args = Map::new();
    while let Some(p_open) = rest.find("<atem:parameter") {
        let after_p = &rest[p_open + "<atem:parameter".len()..];
        let Some(p_gt) = after_p.find('>') else { break };
        let p_attrs = &after_p[..p_gt];
        let p_body_start = &after_p[p_gt + 1..];
        let Some(p_close) = p_body_start.find("</atem:parameter>") else { break };
        let raw_val = &p_body_start[..p_close];
        if let Some(key_raw) = find_attr_value(p_attrs, "name") {
            let key = unescape_xml_attr(key_raw);
            let parsed = if tool_param_is_string(tools, &name, &key) {
                Value::String(raw_val.to_string())
            } else {
                serde_json::from_str::<Value>(raw_val).unwrap_or_else(|_| Value::String(raw_val.to_string()))
            };
            args.insert(key, parsed);
        }
        rest = &p_body_start[p_close + "</atem:parameter>".len()..];
    }

    Some((name, serde_json::to_string(&Value::Object(args)).unwrap_or_else(|_| "{}".into())))
}

/// Streaming parser for Muse-Glimmer-1.5 Harmony replies (`to=self`, `to=user`, `to=commentary`,
/// and `to=<tool_name>` with `<atem:function_calls>`).
pub struct MuseGlimmerReplyReader<'t> {
    tokenizer: &'t Tokenizer,
    markers: MuseGlimmerMarkers,
    tools: Cow<'t, [Tool]>,
    call_id_prefix: String,
    next_tool_index: usize,
    channel: MuseGlimmerChannel,
    header_tokens: Vec<u32>,
    pending: Vec<u32>,
    tool_tokens: Vec<u32>,
    reasoning_tokens: usize,
}

impl<'t> MuseGlimmerReplyReader<'t> {
    pub fn new(
        tokenizer: &'t Tokenizer,
        markers: MuseGlimmerMarkers,
        tools: &'t [Tool],
        call_id_prefix: impl Into<String>,
    ) -> Self {
        Self {
            tokenizer,
            markers,
            tools: Cow::Borrowed(tools),
            call_id_prefix: call_id_prefix.into(),
            next_tool_index: 0,
            // Prompt ends with `<|start|>assistant`, so generation opens directly in the header.
            channel: MuseGlimmerChannel::Header,
            header_tokens: Vec::new(),
            pending: Vec::new(),
            tool_tokens: Vec::new(),
            reasoning_tokens: 0,
        }
    }

    pub fn reasoning_tokens(&self) -> usize {
        self.reasoning_tokens
    }

    fn flush_pending(&mut self, out: &mut Vec<Delta>) {
        if self.pending.is_empty() {
            return;
        }
        let text = self.tokenizer.decode(&self.pending);
        self.pending.clear();
        match self.channel {
            MuseGlimmerChannel::Thinking => out.push(Delta::Reasoning(text)),
            MuseGlimmerChannel::Text => out.push(Delta::Content(text)),
            MuseGlimmerChannel::Header
            | MuseGlimmerChannel::Outside
            | MuseGlimmerChannel::ToolCall
            | MuseGlimmerChannel::Done => {}
        }
    }

    fn flush_tool_block(&mut self, out: &mut Vec<Delta>) {
        if self.tool_tokens.is_empty() {
            return;
        }
        let body = self.tokenizer.decode(&self.tool_tokens);
        self.tool_tokens.clear();
        match parse_atem_tool_call(&body, self.tools.as_ref()) {
            Some((name, arguments)) => {
                let index = self.next_tool_index;
                self.next_tool_index += 1;
                let id = format!("{}_{index}", self.call_id_prefix);
                out.push(Delta::ToolCall { index, call: ToolCall { id, name, arguments } });
            }
            None => out.push(Delta::Content(body)),
        }
    }

    fn resolve_header_channel(&mut self) {
        let header = self.tokenizer.decode(&self.header_tokens);
        self.header_tokens.clear();
        let trimmed = header.trim();
        let recipient =
            trimmed.rsplit("to=").next().filter(|_| trimmed.contains("to=")).map(str::trim).unwrap_or("user");
        self.channel = match recipient {
            "self" => MuseGlimmerChannel::Thinking,
            "user" | "commentary" | "" => MuseGlimmerChannel::Text,
            _ if !self.tools.is_empty() => MuseGlimmerChannel::ToolCall,
            _ => MuseGlimmerChannel::Text,
        };
    }

    pub fn push(&mut self, token: u32, out: &mut Vec<Delta>) {
        if self.channel == MuseGlimmerChannel::Done {
            return;
        }
        let m = self.markers;
        if m.is_turn_end(token) {
            if self.channel == MuseGlimmerChannel::ToolCall {
                self.flush_tool_block(out);
            } else {
                self.flush_pending(out);
            }
            self.header_tokens.clear();
            self.channel = MuseGlimmerChannel::Done;
            return;
        }
        if m.eom == Some(token) {
            if self.channel == MuseGlimmerChannel::ToolCall {
                self.flush_tool_block(out);
            } else {
                self.flush_pending(out);
            }
            self.header_tokens.clear();
            self.channel = MuseGlimmerChannel::Outside;
            return;
        }
        if m.start == Some(token) {
            if self.channel == MuseGlimmerChannel::ToolCall {
                self.flush_tool_block(out);
            } else {
                self.flush_pending(out);
            }
            self.header_tokens.clear();
            self.channel = MuseGlimmerChannel::Header;
            return;
        }
        if m.message == Some(token) {
            if self.channel == MuseGlimmerChannel::Header {
                self.resolve_header_channel();
            }
            return;
        }
        match self.channel {
            MuseGlimmerChannel::Header => self.header_tokens.push(token),
            MuseGlimmerChannel::Outside | MuseGlimmerChannel::Done => {}
            MuseGlimmerChannel::ToolCall => self.tool_tokens.push(token),
            MuseGlimmerChannel::Thinking | MuseGlimmerChannel::Text => {
                if self.channel == MuseGlimmerChannel::Thinking {
                    self.reasoning_tokens += 1;
                }
                self.pending.push(token);
                let text = self.tokenizer.decode(&self.pending);
                if text.ends_with('\u{FFFD}') && self.pending.len() < HELD_TOKENS {
                    return;
                }
                self.flush_pending(out);
            }
        }
    }

    pub fn finish(&mut self, out: &mut Vec<Delta>) {
        if self.channel == MuseGlimmerChannel::ToolCall {
            self.flush_tool_block(out);
        } else {
            self.flush_pending(out);
        }
    }
}

/// Special token IDs structuring a Mistral 5 / NemoChonk (`InstructTokenizerV15`) reply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NemoChonkMarkers {
    pub eos: Option<u32>,
    pub begin_think: Option<u32>,
    pub end_think: Option<u32>,
    pub tool_calls: Option<u32>,
    pub args: Option<u32>,
}

impl NemoChonkMarkers {
    pub fn of(tok: &TekkenTokenizer) -> Self {
        Self {
            eos: tok.special_token_id("</s>"),
            begin_think: tok.special_token_id("[THINK]"),
            end_think: tok.special_token_id("[/THINK]"),
            tool_calls: tok.special_token_id("[TOOL_CALLS]"),
            args: tok.special_token_id("[ARGS]"),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum NemoChonkChannel {
    Content,
    Thinking,
    ToolName,
    ToolArgs,
}

/// Streams a NemoChonk token sequence into reasoning, visible content, and structured tool calls.
pub struct NemoChonkReplyReader<'t> {
    tok: &'t TekkenTokenizer,
    markers: NemoChonkMarkers,
    channel: NemoChonkChannel,
    pending: Vec<u32>,
    tool_name_ids: Vec<u32>,
    tool_args_ids: Vec<u32>,
    call_prefix: String,
    call_count: usize,
    reasoning_tokens: usize,
}

impl<'t> NemoChonkReplyReader<'t> {
    pub fn new(tok: &'t TekkenTokenizer, markers: NemoChonkMarkers, call_prefix: impl Into<String>) -> Self {
        Self {
            tok,
            markers,
            channel: NemoChonkChannel::Content,
            pending: Vec::new(),
            tool_name_ids: Vec::new(),
            tool_args_ids: Vec::new(),
            call_prefix: call_prefix.into(),
            call_count: 0,
            reasoning_tokens: 0,
        }
    }

    pub fn reasoning_tokens(&self) -> usize {
        self.reasoning_tokens
    }

    pub fn has_tool_calls(&self) -> bool {
        self.call_count > 0
    }

    fn flush_text(&mut self, out: &mut Vec<Delta>) {
        if self.pending.is_empty() {
            return;
        }
        let text = self.tok.decode(&self.pending, SpecialTokenPolicy::Ignore).unwrap_or_default();
        self.pending.clear();
        if text.is_empty() {
            return;
        }
        match self.channel {
            NemoChonkChannel::Thinking => out.push(Delta::Reasoning(text)),
            NemoChonkChannel::Content => out.push(Delta::Content(text)),
            NemoChonkChannel::ToolName | NemoChonkChannel::ToolArgs => {}
        }
    }

    fn flush_tool_call(&mut self, out: &mut Vec<Delta>) {
        if self.tool_name_ids.is_empty() && self.tool_args_ids.is_empty() {
            return;
        }
        let name = self.tok.decode(&self.tool_name_ids, SpecialTokenPolicy::Ignore).unwrap_or_default();
        let arguments = self.tok.decode(&self.tool_args_ids, SpecialTokenPolicy::Ignore).unwrap_or_default();
        self.tool_name_ids.clear();
        self.tool_args_ids.clear();
        let name = name.trim().to_string();
        let arguments = arguments.trim().to_string();
        if name.is_empty() {
            return;
        }
        let index = self.call_count;
        self.call_count += 1;
        let id = format!("{}_{}", self.call_prefix, index + 1);
        out.push(Delta::ToolCall { index, call: ToolCall { id, name, arguments } });
    }

    pub fn push(&mut self, token: u32, out: &mut Vec<Delta>) {
        if self.markers.eos == Some(token) {
            return;
        }
        if self.markers.begin_think == Some(token)
            && !matches!(self.channel, NemoChonkChannel::ToolName | NemoChonkChannel::ToolArgs)
        {
            self.flush_text(out);
            self.channel = NemoChonkChannel::Thinking;
            return;
        }
        if self.markers.end_think == Some(token) && self.channel == NemoChonkChannel::Thinking {
            self.flush_text(out);
            self.channel = NemoChonkChannel::Content;
            return;
        }
        if self.markers.tool_calls == Some(token) {
            if matches!(self.channel, NemoChonkChannel::ToolName | NemoChonkChannel::ToolArgs) {
                self.flush_tool_call(out);
            } else {
                self.flush_text(out);
            }
            self.channel = NemoChonkChannel::ToolName;
            return;
        }
        if self.markers.args == Some(token) && self.channel == NemoChonkChannel::ToolName {
            self.channel = NemoChonkChannel::ToolArgs;
            return;
        }

        match self.channel {
            NemoChonkChannel::ToolName => self.tool_name_ids.push(token),
            NemoChonkChannel::ToolArgs => self.tool_args_ids.push(token),
            NemoChonkChannel::Thinking | NemoChonkChannel::Content => {
                if self.channel == NemoChonkChannel::Thinking {
                    self.reasoning_tokens += 1;
                }
                self.pending.push(token);
                let text = self.tok.decode(&self.pending, SpecialTokenPolicy::Ignore).unwrap_or_default();
                if text.ends_with('\u{FFFD}') && self.pending.len() < HELD_TOKENS {
                    return;
                }
                self.flush_text(out);
            }
        }
    }

    pub fn finish(&mut self, out: &mut Vec<Delta>) {
        if matches!(self.channel, NemoChonkChannel::ToolName | NemoChonkChannel::ToolArgs) {
            self.flush_tool_call(out);
        } else {
            self.flush_text(out);
        }
    }
}

/// Token IDs for Ling-3.3-flash reply streaming (`<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<|role_end|>`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ling3Markers {
    pub think_open: Option<u32>,
    pub think_close: Option<u32>,
    pub tool_call_open: Option<u32>,
    pub tool_call_close: Option<u32>,
    pub eos: Option<u32>,
}

impl Ling3Markers {
    pub fn of(tokenizer: &Tokenizer) -> Self {
        Self {
            think_open: tokenizer.token_id(dluth_model::ling3::prompt::THINK_START),
            think_close: tokenizer.token_id(dluth_model::ling3::prompt::THINK_END),
            tool_call_open: tokenizer.token_id(dluth_model::ling3::prompt::TOOL_CALL_START),
            tool_call_close: tokenizer.token_id(dluth_model::ling3::prompt::TOOL_CALL_END),
            eos: tokenizer.token_id(dluth_model::ling3::prompt::EOS_TOKEN),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Ling3Channel {
    Thinking,
    Text,
    ToolCall,
    Done,
}

const LING3_TC_OPEN: &str = dluth_model::ling3::prompt::TOOL_CALL_START;
const LING3_TC_CLOSE: &str = dluth_model::ling3::prompt::TOOL_CALL_END;

fn ling3_tc_prefix_suffix_len(s: &str) -> usize {
    let max_k = s.len().min(LING3_TC_OPEN.len().saturating_sub(1));
    for k in (1..=max_k).rev() {
        if s.is_char_boundary(s.len() - k) && LING3_TC_OPEN.is_char_boundary(k) && s.ends_with(&LING3_TC_OPEN[..k]) {
            return k;
        }
    }
    0
}

/// Streams a Ling-3.3-flash reply into `Delta::Reasoning`, `Delta::Content`, and XML `Delta::ToolCall`.
pub struct Ling3ReplyReader<'t> {
    tokenizer: &'t Tokenizer,
    markers: Ling3Markers,
    channel: Ling3Channel,
    tools_enabled: bool,
    call_id_prefix: String,
    pending: Vec<u32>,
    held_text: String,
    tool_raw: String,
    next_tool_index: usize,
    reasoning_tokens: usize,
}

impl<'t> Ling3ReplyReader<'t> {
    pub fn new(
        tokenizer: &'t Tokenizer,
        markers: Ling3Markers,
        thinking: bool,
        tools_enabled: bool,
        call_id_prefix: impl Into<String>,
    ) -> Self {
        Self {
            tokenizer,
            markers,
            channel: if thinking { Ling3Channel::Thinking } else { Ling3Channel::Text },
            tools_enabled,
            call_id_prefix: call_id_prefix.into(),
            pending: Vec::new(),
            held_text: String::new(),
            tool_raw: String::new(),
            next_tool_index: 0,
            reasoning_tokens: 0,
        }
    }

    pub fn reasoning_tokens(&self) -> usize {
        self.reasoning_tokens
    }

    pub fn in_thinking(&self) -> bool {
        self.channel == Ling3Channel::Thinking
    }

    pub fn has_tool_calls(&self) -> bool {
        self.next_tool_index > 0
    }

    /// Whether the reader has entered a tool call or holds buffered non-whitespace text
    /// (such as a partial `<tool_call>` prefix or incomplete multi-byte UTF-8 sequence).
    pub fn has_pending_output(&self) -> bool {
        self.channel == Ling3Channel::ToolCall
            || self.next_tool_index > 0
            || self.held_text.chars().any(|c| !c.is_whitespace())
            || !self.pending.is_empty()
    }

    fn drain_pending(&mut self) -> Option<String> {
        if self.pending.is_empty() {
            return None;
        }
        let text = self.tokenizer.decode(&self.pending);
        self.pending.clear();
        Some(text)
    }

    fn emit_tool_block(&mut self, raw: &str, out: &mut Vec<Delta>) {
        let wrapped = format!("{LING3_TC_OPEN}{raw}{LING3_TC_CLOSE}");
        let parsed = dluth_model::ling3::parse_ling3_reply(&wrapped, false);
        if !parsed.tool_calls.is_empty() {
            for mut call in parsed.tool_calls {
                let index = self.next_tool_index;
                self.next_tool_index += 1;
                call.id = format!("{}_{}", self.call_id_prefix, index + 1);
                out.push(Delta::ToolCall { index, call });
            }
        } else {
            out.push(Delta::Content(wrapped));
        }
    }

    fn process_tool_chunk(&mut self, chunk: &str, out: &mut Vec<Delta>) {
        self.tool_raw.push_str(chunk);
        if let Some(close_at) = self.tool_raw.find(LING3_TC_CLOSE) {
            let body = self.tool_raw[..close_at].to_string();
            let after = self.tool_raw[close_at + LING3_TC_CLOSE.len()..].to_string();
            self.tool_raw.clear();
            self.channel = Ling3Channel::Text;
            self.emit_tool_block(&body, out);
            if !after.is_empty() {
                self.emit_text_chunk(&after, out);
            }
        }
    }

    fn emit_text_chunk(&mut self, chunk: &str, out: &mut Vec<Delta>) {
        if chunk.is_empty() {
            return;
        }
        if !self.tools_enabled {
            out.push(Delta::Content(chunk.to_string()));
            return;
        }
        self.held_text.push_str(chunk);
        if let Some(open_at) = self.held_text.find(LING3_TC_OPEN) {
            if open_at > 0 {
                out.push(Delta::Content(self.held_text[..open_at].to_string()));
            }
            let rest = self.held_text[open_at + LING3_TC_OPEN.len()..].to_string();
            self.held_text.clear();
            self.channel = Ling3Channel::ToolCall;
            self.tool_raw.clear();
            self.process_tool_chunk(&rest, out);
            return;
        }
        let keep = ling3_tc_prefix_suffix_len(&self.held_text);
        let emit_len = self.held_text.len() - keep;
        if emit_len > 0 {
            let ready = self.held_text[..emit_len].to_string();
            self.held_text.drain(..emit_len);
            out.push(Delta::Content(ready));
        }
    }

    pub fn push(&mut self, token: u32, out: &mut Vec<Delta>) {
        if self.channel == Ling3Channel::Done {
            return;
        }
        let m = self.markers;
        if m.eos == Some(token) {
            self.finish(out);
            self.channel = Ling3Channel::Done;
            return;
        }
        if m.think_open == Some(token) {
            if let Some(t) = self.drain_pending() {
                if self.channel == Ling3Channel::Text {
                    self.emit_text_chunk(&t, out);
                }
            }
            self.channel = Ling3Channel::Thinking;
            return;
        }
        if m.think_close == Some(token) {
            if let Some(t) = self.drain_pending() {
                if self.channel == Ling3Channel::Thinking {
                    out.push(Delta::Reasoning(t));
                }
            }
            self.channel = Ling3Channel::Text;
            return;
        }
        if self.tools_enabled && m.tool_call_open == Some(token) && self.channel == Ling3Channel::Text {
            if let Some(t) = self.drain_pending() {
                self.emit_text_chunk(&t, out);
            }
            if !self.held_text.is_empty() {
                out.push(Delta::Content(std::mem::take(&mut self.held_text)));
            }
            self.channel = Ling3Channel::ToolCall;
            self.tool_raw.clear();
            return;
        }
        if self.tools_enabled && m.tool_call_close == Some(token) && self.channel == Ling3Channel::ToolCall {
            if let Some(t) = self.drain_pending() {
                self.tool_raw.push_str(&t);
            }
            let body = std::mem::take(&mut self.tool_raw);
            self.channel = Ling3Channel::Text;
            self.emit_tool_block(&body, out);
            return;
        }

        if self.channel == Ling3Channel::Thinking {
            self.reasoning_tokens += 1;
        }
        self.pending.push(token);
        let text = self.tokenizer.decode(&self.pending);
        if text.ends_with('\u{FFFD}') && self.pending.len() < HELD_TOKENS {
            return;
        }
        self.pending.clear();
        match self.channel {
            Ling3Channel::Thinking => out.push(Delta::Reasoning(text)),
            Ling3Channel::Text => self.emit_text_chunk(&text, out),
            Ling3Channel::ToolCall => self.process_tool_chunk(&text, out),
            Ling3Channel::Done => {}
        }
    }

    pub fn finish(&mut self, out: &mut Vec<Delta>) {
        if let Some(t) = self.drain_pending() {
            match self.channel {
                Ling3Channel::Thinking => out.push(Delta::Reasoning(t)),
                Ling3Channel::Text => self.emit_text_chunk(&t, out),
                Ling3Channel::ToolCall => self.process_tool_chunk(&t, out),
                Ling3Channel::Done => {}
            }
        }
        if !self.held_text.is_empty() {
            out.push(Delta::Content(std::mem::take(&mut self.held_text)));
        }
        if !self.tool_raw.is_empty() {
            let raw = std::mem::take(&mut self.tool_raw);
            out.push(Delta::Content(format!("{LING3_TC_OPEN}{raw}")));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tiny fixture's tokenizer: one token per byte, and the message tokens from 256.
    /// It has no thinking token, so one is made up, with another for a kind nobody knows.
    fn tiny() -> (Tokenizer, Markers) {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-inkling/tokenizer.json");
        let tokenizer = Tokenizer::from_file(&path).unwrap();
        let mut markers = Markers::of(&tokenizer);
        assert_eq!(
            (markers.message_model, markers.content_text, markers.end_message),
            (Some(258), Some(259), Some(260))
        );
        assert_eq!((markers.end_turn, markers.content_thinking), (Some(261), None));
        markers.content_thinking = Some(THINKING);
        (tokenizer, markers)
    }
    const THINKING: u32 = 270;
    const OTHER_KIND: u32 = 271;

    fn read(tokens: &[u32]) -> Vec<Delta> {
        let (tokenizer, markers) = tiny();
        let mut reader = ReplyReader::new(&tokenizer, markers);
        let mut out: Vec<Delta> = tokens.iter().filter_map(|t| reader.push(*t)).collect();
        out.extend(reader.finish());
        out
    }

    fn bytes(text: &str) -> Vec<u32> {
        text.bytes().map(u32::from).collect()
    }

    fn reasoning(text: &str) -> Delta {
        Delta::Reasoning(text.into())
    }

    fn content(text: &str) -> Delta {
        Delta::Content(text.into())
    }

    #[test]
    fn a_reply_is_cut_into_thinking_and_text() {
        let mut tokens = vec![258, THINKING];
        tokens.extend(bytes("hm"));
        tokens.extend([260, 258, 259]);
        tokens.extend(bytes("ok"));
        tokens.extend([260, 261]);
        assert_eq!(read(&tokens), [reasoning("h"), reasoning("m"), content("o"), content("k")]);
        // Nothing but the structure: nothing to show.
        assert!(read(&[258, 259, 260, 261]).is_empty());
        // A reply that does not open a message is taken as text.
        assert_eq!(read(&bytes("a")), [content("a")]);
    }

    #[test]
    fn a_message_of_another_kind_is_dropped() {
        let mut tokens = vec![258, OTHER_KIND];
        tokens.extend(bytes("secret"));
        tokens.extend([260, 258, 259]);
        tokens.extend(bytes("x"));
        tokens.push(260);
        assert_eq!(read(&tokens), [content("x")]);
        // A name before the kind of content does not change the kind.
        let mut named = vec![258];
        named.extend(bytes("me"));
        named.push(259);
        named.extend(bytes("y"));
        assert_eq!(read(&named), [content("y")]);
    }

    #[test]
    fn a_character_split_across_tokens_comes_whole() {
        // é is the bytes C3 A9, one token each here.
        let mut tokens = vec![258, 259];
        tokens.extend(bytes("aé"));
        assert_eq!(read(&tokens), [content("a"), content("é")]);
        // Held back at the end of a message, half a character still comes out, as the
        // replacement character.
        assert_eq!(read(&[258, 259, 0xC3, 260]), [content("\u{FFFD}")]);
        // Bytes that never become a character are not held back forever.
        let mut junk = vec![258, 259];
        junk.extend([0xC3; 20]);
        let out = read(&junk);
        assert!(
            out.len() >= 2 && out.iter().all(|d| matches!(d, Delta::Content(t) if t.contains('\u{FFFD}'))),
            "{out:?}"
        );
    }

    fn filtered(stops: &[&str], pieces: &[&str]) -> (String, bool) {
        let stops: Vec<String> = stops.iter().map(|s| s.to_string()).collect();
        let mut filter = StopFilter::new(&stops);
        let mut out = String::new();
        for piece in pieces {
            let (text, stopped) = filter.push(piece);
            out.push_str(&text);
            if stopped {
                return (out, true);
            }
        }
        out.push_str(&filter.finish());
        (out, false)
    }

    #[test]
    fn text_passes_unchanged_without_stop_strings_or_matches() {
        assert_eq!(filtered(&[], &["ab", "cd"]), ("abcd".into(), false));
        assert_eq!(filtered(&[""], &["ab", "cd"]), ("abcd".into(), false));
        assert_eq!(filtered(&["xyz"], &["ab", "cx", "y", "d"]), ("abcxyd".into(), false));
        // Text that ends in the beginning of a stop string is still passed on at the end.
        assert_eq!(filtered(&["END"], &["the EN"]), ("the EN".into(), false));
    }

    #[test]
    fn a_stop_string_ends_the_text_before_it_even_across_pieces() {
        assert_eq!(filtered(&["END"], &["one EN", "D two"]), ("one ".into(), true));
        assert_eq!(filtered(&["END"], &["END"]), (String::new(), true));
        // The earliest of several.
        assert_eq!(filtered(&["two", "one"], &["a one a two"]), ("a ".into(), true));
        // Held-back text never splits a character: é is two bytes.
        assert_eq!(filtered(&["STOP"], &["é", "é", "éST", "OPx"]), ("ééé".into(), true));
    }

    #[test]
    fn held_back_text_is_only_as_long_as_a_stop_string_could_need() {
        let mut filter = StopFilter::new(&["abc".to_string()]);
        assert_eq!(filter.push("hello"), ("hel".to_string(), false));
        assert_eq!(filter.push("!"), ("l".to_string(), false));
        assert_eq!(filter.finish(), "o!");
    }

    fn tiny_qwen4() -> (Tokenizer, Qwen4Markers) {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-qwen4/tokenizer.json");
        let tokenizer = Tokenizer::from_file(&path).unwrap();
        let mut markers = Qwen4Markers::of(&tokenizer);
        assert_eq!(
            (markers.think_open, markers.think_close, markers.im_end, markers.end_of_text),
            (Some(258), Some(259), Some(257), None)
        );
        markers.end_of_text = Some(QWEN4_EOT);
        (tokenizer, markers)
    }
    const QWEN4_EOT: u32 = 270;

    fn read_qwen4(tokens: &[u32], thinking: bool) -> Vec<Delta> {
        let (tokenizer, markers) = tiny_qwen4();
        let mut reader = Qwen4ReplyReader::new(&tokenizer, markers, thinking);
        let mut out: Vec<Delta> = tokens.iter().filter_map(|t| reader.push(*t)).collect();
        out.extend(reader.finish());
        out
    }

    #[test]
    fn qwen4_reply_splits_thinking_and_content() {
        // Prompt ended with <think>, or stream itself begins with <think>: both split cleanly.
        let mut tokens = vec![258];
        tokens.extend(bytes("hm"));
        tokens.push(259);
        tokens.extend(bytes(" ok"));
        tokens.push(257);
        tokens.extend(bytes("trailing"));
        assert_eq!(
            read_qwen4(&tokens, true),
            [reasoning("h"), reasoning("m"), content(" "), content("o"), content("k")]
        );
        // Without a leading <think> token (as generated after prompt-prefilled <think>).
        let mut body = bytes("plan");
        body.push(259);
        body.extend(bytes("ans"));
        body.push(QWEN4_EOT);
        assert_eq!(
            read_qwen4(&body, true),
            [reasoning("p"), reasoning("l"), reasoning("a"), reasoning("n"), content("a"), content("n"), content("s"),]
        );
    }

    #[test]
    fn qwen4_reply_without_thinking_emits_only_content() {
        let mut tokens = bytes("hi");
        tokens.push(257);
        assert_eq!(read_qwen4(&tokens, false), [content("h"), content("i")]);
        // Even if stray think tags appear when thinking is off, only content is emitted.
        let mut with_tags = vec![258];
        with_tags.extend(bytes("a"));
        with_tags.push(259);
        with_tags.extend(bytes("b"));
        assert_eq!(read_qwen4(&with_tags, false), [content("a"), content("b")]);
    }

    #[test]
    fn qwen4_reply_handles_empty_think_and_utf8_splits() {
        // Empty <think></think> emits no reasoning and delivers content cleanly.
        let mut empty = vec![258, 259];
        empty.extend(bytes("ok"));
        empty.push(257);
        assert_eq!(read_qwen4(&empty, true), [content("o"), content("k")]);
        // Multi-byte UTF-8 characters split across single-byte tokens in both channels.
        let mut split = bytes("é");
        split.push(259);
        split.extend(bytes("🚀"));
        split.push(257);
        assert_eq!(read_qwen4(&split, true), [reasoning("é"), content("🚀")]);
        // Unfinished character at </think> flushes cleanly as U+FFFD on the thinking channel.
        let mut cut = vec![0xC3, 259];
        cut.extend(bytes("x"));
        assert_eq!(read_qwen4(&cut, true), [reasoning("\u{FFFD}"), content("x")]);
        // Invalid byte runs are not held back forever.
        let junk = vec![0xC3; 20];
        let out = read_qwen4(&junk, false);
        assert!(
            out.len() >= 2 && out.iter().all(|d| matches!(d, Delta::Content(t) if t.contains('\u{FFFD}'))),
            "{out:?}"
        );
    }

    const QWEN4_TC_OPEN: u32 = 271;
    const QWEN4_TC_CLOSE: u32 = 272;

    fn sample_tools() -> Vec<Tool> {
        vec![Tool {
            name: "lookup".into(),
            definition: serde_json::json!({
                "type": "function",
                "function": {
                    "name": "lookup",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "zip": {"type": "string"},
                            "limit": {"type": "integer"},
                            "strict": {"type": "boolean"},
                            "optional": {"type": ["string", "null"]},
                            "tags": {"type": "array"}
                        }
                    }
                }
            }),
        }]
    }

    fn read_qwen4_with_tools(tokens: &[u32], thinking: bool, tools: &[Tool]) -> Vec<Delta> {
        let (tokenizer, mut markers) = tiny_qwen4();
        markers.tool_call_open = Some(QWEN4_TC_OPEN);
        markers.tool_call_close = Some(QWEN4_TC_CLOSE);
        let mut reader = Qwen4ReplyReader::with_tools(&tokenizer, markers, thinking, tools, "call_1");
        let mut out: Vec<Delta> = tokens.iter().filter_map(|t| reader.push(*t)).collect();
        out.extend(reader.finish());
        out
    }

    #[test]
    fn qwen4_reply_extracts_tool_calls_with_schema_types() {
        let tools = sample_tools();
        let mut tokens = bytes("plan");
        tokens.push(259); // </think>
        tokens.push(QWEN4_TC_OPEN);
        tokens.extend(bytes(
            "\n<function=lookup>\n\
             <parameter=zip>\n02138\n</parameter>\n\
             <parameter=limit>\n5\n</parameter>\n\
             <parameter=strict>\ntrue\n</parameter>\n\
             <parameter=tags>\n[\"a\",\"b\"]\n</parameter>\n\
             </function>\n",
        ));
        tokens.push(QWEN4_TC_CLOSE);
        tokens.push(257); // <|im_end|>
        let deltas = read_qwen4_with_tools(&tokens, true, &tools);
        let call = deltas.iter().find_map(|d| match d {
            Delta::ToolCall { index, call } => Some((*index, call.clone())),
            _ => None,
        });
        let (index, call) = call.expect("expected a parsed tool call");
        assert_eq!((index, call.id.as_str(), call.name.as_str()), (0, "call_1_0", "lookup"));
        let args: Value = serde_json::from_str(&call.arguments).unwrap();
        assert_eq!(args["zip"], Value::String("02138".into()));
        assert_eq!(args["limit"], Value::from(5));
        assert_eq!(args["strict"], Value::Bool(true));
        assert_eq!(args["tags"], serde_json::json!(["a", "b"]));

        // Python-cased True/False/None coerce when schema expects boolean/null, but a string
        // parameter keeps "True" verbatim.
        let (name, raw_args) = parse_qwen4_tool_call(
            "\n<function=lookup>\n\
             <parameter=zip>\nTrue\n</parameter>\n\
             <parameter=strict>\nTrue\n</parameter>\n\
             <parameter=optional>\nNone\n</parameter>\n\
             </function>\n",
            &tools,
        )
        .expect("python-cased values must parse");
        assert_eq!(name, "lookup");
        let py_args: Value = serde_json::from_str(&raw_args).unwrap();
        assert_eq!(py_args["zip"], Value::String("True".into()));
        assert_eq!(py_args["strict"], Value::Bool(true));
        assert_eq!(py_args["optional"], Value::Null);
        let (_, raw_false) = parse_qwen4_tool_call(
            "\n<function=lookup>\n<parameter=strict>\nFalse\n</parameter>\n</function>\n",
            &tools,
        )
        .unwrap();
        assert_eq!(serde_json::from_str::<Value>(&raw_false).unwrap()["strict"], Value::Bool(false));
    }

    #[test]
    fn qwen4_malformed_or_unclosed_tool_calls_return_as_text() {
        let tools = sample_tools();
        // 1. Malformed body inside <tool_call>...</tool_call>: missing </function>.
        let mut bad = vec![QWEN4_TC_OPEN];
        bad.extend(bytes("\n<function=lookup>\n<parameter=zip>\n02138\n</parameter>\n"));
        bad.push(QWEN4_TC_CLOSE);
        bad.push(257);
        let deltas = read_qwen4_with_tools(&bad, false, &tools);
        assert!(deltas.iter().all(|d| matches!(d, Delta::Content(_))), "{deltas:?}");
        let text: String = deltas
            .into_iter()
            .filter_map(|d| match d {
                Delta::Content(s) => Some(s),
                _ => None,
            })
            .collect();
        assert!(text.starts_with("<tool_call>") && text.ends_with("</tool_call>"), "{text:?}");

        // 2. Unclosed <tool_call> cut off by <|im_end|> or length cutoff (finish).
        let mut unclosed = vec![QWEN4_TC_OPEN];
        unclosed.extend(bytes("\n<function=lookup>\n"));
        let deltas = read_qwen4_with_tools(&unclosed, false, &tools);
        assert_eq!(deltas, [content("<tool_call>\n<function=lookup>\n")]);

        // 3. Empty function name, stray text, or JSON instead of XML: never a valid call.
        for bad_body in [
            "",
            "{\"name\":\"lookup\"}",
            "\n<function=>\n</function>\n",
            "\n<function=lookup>\nstray\n</function>\n",
            "\n<function=lookup>\n<parameter=zip>\n1\n</function>\n",
        ] {
            assert!(parse_qwen4_tool_call(bad_body, &tools).is_none(), "should reject {bad_body:?}");
        }
    }

    #[test]
    fn deepseek_v41_reader_streams_thinking_content_and_parallel_dsml_tool_calls() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-deepseek-v41");
        let tok = Tokenizer::from_dir(&dir).unwrap();
        let markers = DeepseekV41Markers::of(&tok);
        let raw = "plan</think>Checking.\n\n\
            <｜DSML｜ calls>\n\
            <｜DSML｜ invoke name=\"lookup\">\n\
            <｜DSML｜ parameter name=\"q\" string=\"true\">abc</｜DSML｜ parameter>\n\
            <｜DSML｜ parameter name=\"n\" string=\"false\">2</｜DSML｜ parameter>\n\
            </｜DSML｜ invoke>\n\
            <｜DSML｜ invoke name=\"ping\">\n\
            </｜DSML｜ invoke>\n\
            </｜DSML｜ calls><｜end▁of▁sentence｜>";
        let ids = tok.encode(raw).unwrap();
        let mut reader = DeepseekV41ReplyReader::new(&tok, markers, true, true, "call_1");
        let mut deltas = Vec::new();
        for &id in &ids {
            reader.push(id, &mut deltas);
        }
        reader.finish(&mut deltas);
        let reasoning: String = deltas
            .iter()
            .filter_map(|d| match d {
                Delta::Reasoning(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        let content: String = deltas
            .iter()
            .filter_map(|d| match d {
                Delta::Content(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        let calls: Vec<(usize, &ToolCall)> = deltas
            .iter()
            .filter_map(|d| match d {
                Delta::ToolCall { index, call } => Some((*index, call)),
                _ => None,
            })
            .collect();
        assert_eq!(reasoning, "plan");
        assert_eq!(content, "Checking.");
        assert_eq!(calls.len(), 2);
        assert_eq!((calls[0].0, calls[0].1.id.as_str(), calls[0].1.name.as_str()), (0, "call_1_0", "lookup"));
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].1.arguments).unwrap(),
            serde_json::json!({"q": "abc", "n": 2})
        );
        assert_eq!((calls[1].0, calls[1].1.id.as_str(), calls[1].1.name.as_str()), (1, "call_1_1", "ping"));
        assert_eq!(calls[1].1.arguments, "{}");
        assert!(reader.reasoning_tokens() > 0);
    }

    #[test]
    fn deepseek_v41_reader_flushes_unclosed_or_malformed_dsml_as_content() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-deepseek-v41");
        let tok = Tokenizer::from_dir(&dir).unwrap();
        let markers = DeepseekV41Markers::of(&tok);
        let raw = "hi\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"broken\">";
        let ids = tok.encode(raw).unwrap();
        let mut reader = DeepseekV41ReplyReader::new(&tok, markers, false, true, "call_2");
        let mut deltas = Vec::new();
        for &id in &ids {
            reader.push(id, &mut deltas);
        }
        reader.finish(&mut deltas);
        let content: String = deltas
            .iter()
            .filter_map(|d| match d {
                Delta::Content(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(content, raw);
        assert!(!deltas.iter().any(|d| matches!(d, Delta::ToolCall { .. })));
    }

    #[test]
    fn muse_glimmer_reply_reader_parses_reasoning_content_and_atem_tools() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-muse-glimmer/tokenizer.json");
        let tok = Tokenizer::from_file(&path).unwrap();
        let markers = MuseGlimmerMarkers::of(&tok);
        let tools = vec![Tool {
            name: "calc".into(),
            definition: serde_json::json!({
                "type": "function",
                "function": {
                    "name": "calc",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "expr": { "type": "string" },
                            "precision": { "type": "integer" }
                        }
                    }
                }
            }),
        }];

        // 1. Reasoning + final answer.
        let reply1 = " to=self<|message|>Think Dublin.<|eom|><|start|>assistant to=user<|message|>Dublin<|eot|>";
        let mut r1 = MuseGlimmerReplyReader::new(&tok, markers, &[], "call");
        let mut d1 = Vec::new();
        for id in tok.encode(reply1).unwrap() {
            r1.push(id, &mut d1);
        }
        r1.finish(&mut d1);
        let reasoning: String = d1
            .iter()
            .filter_map(|d| match d {
                Delta::Reasoning(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        let content: String = d1
            .iter()
            .filter_map(|d| match d {
                Delta::Content(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(reasoning, "Think Dublin.");
        assert_eq!(content, "Dublin");
        assert!(r1.reasoning_tokens() > 0);

        // 2. Commentary + ATEM tool call with typed parameters.
        let reply2 = " to=commentary<|message|>Computing...<|eom|><|start|>assistant to=calc<|message|><atem:function_calls>\n<atem:invoke name=\"calc\">\n<atem:parameter name=\"expr\"> 2 + 2 </atem:parameter>\n<atem:parameter name=\"precision\">4</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>";
        let mut r2 = MuseGlimmerReplyReader::new(&tok, markers, &tools, "call");
        let mut d2 = Vec::new();
        for id in tok.encode(reply2).unwrap() {
            r2.push(id, &mut d2);
        }
        r2.finish(&mut d2);
        let content2: String = d2
            .iter()
            .filter_map(|d| match d {
                Delta::Content(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(content2, "Computing...");
        let calls: Vec<&ToolCall> = d2
            .iter()
            .filter_map(|d| match d {
                Delta::ToolCall { call, .. } => Some(call),
                _ => None,
            })
            .collect();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "calc");
        let parsed: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(parsed["expr"], Value::String(" 2 + 2 ".into()));
        assert_eq!(parsed["precision"], serde_json::json!(4));
    }

    #[test]
    fn muse_glimmer_reply_normalizes_hallucinated_namespace_prefixes() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-muse-glimmer/tokenizer.json");
        let tok = Tokenizer::from_file(&path).unwrap();
        let markers = MuseGlimmerMarkers::of(&tok);
        let tools = vec![
            Tool {
                name: "shell".into(),
                definition: serde_json::json!({
                    "type": "function",
                    "function": {
                        "name": "shell",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "command": { "type": "string" }
                            }
                        }
                    }
                }),
            },
            Tool {
                name: "glob".into(),
                definition: serde_json::json!({
                    "type": "function",
                    "function": {
                        "name": "glob",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "pattern": { "type": "string" }
                            }
                        }
                    }
                }),
            },
            Tool {
                name: "search".into(),
                definition: serde_json::json!({ "type": "function", "function": { "name": "search" } }),
            },
            Tool {
                name: "mcp.search".into(),
                definition: serde_json::json!({ "type": "function", "function": { "name": "mcp.search" } }),
            },
        ];

        // Doubled, generic, and unambiguous namespace prefixes resolve to the registered flat tool.
        assert_eq!(resolve_atem_tool_name("shell.shell", &tools), "shell");
        assert_eq!(resolve_atem_tool_name("glob.glob", &tools), "glob");
        assert_eq!(resolve_atem_tool_name("functions.shell", &tools), "shell");
        assert_eq!(resolve_atem_tool_name("tools.glob", &tools), "glob");
        assert_eq!(resolve_atem_tool_name("default_api.shell", &tools), "shell");
        assert_eq!(resolve_atem_tool_name("example_ns.glob", &tools), "glob");
        // Exact dotted tools, ambiguous namespaces, and unknown tools are preserved verbatim.
        assert_eq!(resolve_atem_tool_name("mcp.search", &tools), "mcp.search");
        assert_eq!(resolve_atem_tool_name("mcp_b.search", &tools), "mcp_b.search");
        assert_eq!(resolve_atem_tool_name("foo.bar", &tools), "foo.bar");

        // End-to-end streaming reader normalizes `shell.shell` before looking up parameter schemas.
        let reply = " to=shell.shell<|message|><atem:function_calls>\n\
            <atem:invoke name=\"shell.shell\">\n\
            <atem:parameter name=\"command\">12345</atem:parameter>\n\
            </atem:invoke>\n\
            </atem:function_calls><|eom|><|start|>assistant to=functions.glob<|message|><atem:function_calls>\n\
            <atem:invoke name=\"functions.glob\">\n\
            <atem:parameter name=\"pattern\">**/*.rs</atem:parameter>\n\
            </atem:invoke>\n\
            </atem:function_calls><|eot|>";
        let mut reader = MuseGlimmerReplyReader::new(&tok, markers, &tools, "call");
        let mut deltas = Vec::new();
        for id in tok.encode(reply).unwrap() {
            reader.push(id, &mut deltas);
        }
        reader.finish(&mut deltas);
        let calls: Vec<&ToolCall> = deltas
            .iter()
            .filter_map(|d| match d {
                Delta::ToolCall { call, .. } => Some(call),
                _ => None,
            })
            .collect();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "shell");
        let shell_args: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        // Normalized name matches the `shell` schema so numeric-looking text stays a JSON string.
        assert_eq!(shell_args["command"], Value::String("12345".into()));
        assert_eq!(calls[1].name, "glob");
        let glob_args: Value = serde_json::from_str(&calls[1].arguments).unwrap();
        assert_eq!(glob_args["pattern"], Value::String("**/*.rs".into()));
    }

    #[test]
    fn nemochonk_reply_reader_streams_reasoning_content_and_tool_calls() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-nemochonk");
        let tok = TekkenTokenizer::from_dir(&dir).unwrap();
        let markers = NemoChonkMarkers::of(&tok);
        let mut ids = Vec::new();
        ids.push(tok.require_special_token("[THINK]").unwrap());
        ids.extend(tok.encode_ordinary("plan").unwrap());
        ids.push(tok.require_special_token("[/THINK]").unwrap());
        ids.extend(tok.encode_ordinary("answer").unwrap());
        ids.push(tok.require_special_token("[TOOL_CALLS]").unwrap());
        ids.extend(tok.encode_ordinary("get_weather").unwrap());
        ids.push(tok.require_special_token("[ARGS]").unwrap());
        ids.extend(tok.encode_ordinary("{\"city\": \"Paris\"}").unwrap());
        ids.push(tok.eos_id().unwrap());

        let mut reader = NemoChonkReplyReader::new(&tok, markers, "nc");
        let mut deltas = Vec::new();
        for id in ids {
            reader.push(id, &mut deltas);
        }
        reader.finish(&mut deltas);

        let reasoning: String = deltas
            .iter()
            .filter_map(|d| match d {
                Delta::Reasoning(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        let content: String = deltas
            .iter()
            .filter_map(|d| match d {
                Delta::Content(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        let calls: Vec<&ToolCall> = deltas
            .iter()
            .filter_map(|d| match d {
                Delta::ToolCall { call, .. } => Some(call),
                _ => None,
            })
            .collect();
        assert_eq!(reasoning, "plan");
        assert_eq!(content, "answer");
        assert_eq!(reader.reasoning_tokens(), 4);
        assert!(reader.has_tool_calls());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "nc_1");
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments, "{\"city\": \"Paris\"}");
    }

    #[test]
    fn ling3_reply_reader_streams_reasoning_content_and_xml_tool_calls() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-ling3");
        let tok = Tokenizer::from_dir(&dir).unwrap();
        let markers = Ling3Markers::of(&tok);
        let mut ids = Vec::new();
        ids.extend(tok.encode("plan").unwrap());
        ids.push(tok.token_id("</think>").unwrap());
        ids.extend(tok.encode("checking ").unwrap());
        ids.push(tok.token_id("<tool_call>").unwrap());
        ids.extend(tok.encode("get_weather\n").unwrap());
        ids.push(tok.token_id("<arg_key>").unwrap());
        ids.extend(tok.encode("city").unwrap());
        ids.push(tok.token_id("</arg_key>").unwrap());
        ids.extend(tok.encode("\n").unwrap());
        ids.push(tok.token_id("<arg_value>").unwrap());
        ids.extend(tok.encode("Dublin").unwrap());
        ids.push(tok.token_id("</arg_value>").unwrap());
        ids.extend(tok.encode("\n").unwrap());
        ids.push(tok.token_id("</tool_call>").unwrap());
        ids.push(tok.token_id("<|role_end|>").unwrap());

        let mut reader = Ling3ReplyReader::new(&tok, markers, true, true, "l3");
        let mut deltas = Vec::new();
        for id in ids {
            reader.push(id, &mut deltas);
        }
        reader.finish(&mut deltas);

        let reasoning: String = deltas
            .iter()
            .filter_map(|d| match d {
                Delta::Reasoning(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        let content: String = deltas
            .iter()
            .filter_map(|d| match d {
                Delta::Content(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        let calls: Vec<&ToolCall> = deltas
            .iter()
            .filter_map(|d| match d {
                Delta::ToolCall { call, .. } => Some(call),
                _ => None,
            })
            .collect();
        assert_eq!(reasoning, "plan");
        assert_eq!(content, "checking ");
        assert_eq!(reader.reasoning_tokens(), 4);
        assert!(reader.has_tool_calls());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "l3_1");
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments, "{\"city\":\"Dublin\"}");
    }
}
