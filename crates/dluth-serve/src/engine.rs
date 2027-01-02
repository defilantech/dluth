//! The model behind the server: a conversation in, pieces of a reply out.
//!
//! The engine remembers the conversation it answered last, as the exact tokens the model
//! was fed and produced. Chat clients send the whole conversation again with every turn.
//! When the next request is the remembered conversation plus the reply it was given plus
//! new messages, only the new messages are fed: the model still holds the rest. Anything
//! else starts the sequence from its first token.

use crate::api::{ChatRequest, ModelCapabilities, ModelInfo, Usage};
use crate::cache::{media_prefix_matches, MediaKey, PrefixCache};
use crate::reply::{
    DeepseekV41Markers, DeepseekV41ReplyReader, Delta, Ling3Markers, Ling3ReplyReader, Markers, MuseGlimmerMarkers,
    MuseGlimmerReplyReader, NemoChonkMarkers, NemoChonkReplyReader, Qwen4Markers, Qwen4ReplyReader, ReplyReader,
    StopFilter,
};
use dluth_model::comm::{bf16_to_f32, f32_to_bf16_rne};
use dluth_model::deepseek_v41::{
    encode_chat as encode_deepseek_chat, encode_chat_multimodal as encode_deepseek_chat_multimodal,
    encode_more_turns_after as encode_deepseek_more_turns_after,
    encode_more_turns_after_multimodal as encode_deepseek_more_turns_after_multimodal,
    preprocess_image_bytes as preprocess_deepseek_image_bytes, trim_host_heap, DeepseekV41Effort, DeepseekV41Model,
    DeepseekV41Snapshot, DeepseekV41VisionConfig, DeepseekV41VisionEncoder, PreparedImage as DeepseekPreparedImage,
};
use dluth_model::inkling::prompt::{chat, more_turns, Effort, Message, Role, Tool, ToolCall, VideoSource};
use dluth_model::inkling::sample::{Sampler, Sampling};
use dluth_model::inkling::{Drafter, Inkling, LookupDrafter, Ops};
use dluth_model::ling3::{
    compute_ling3_mrope_positions, encode_chat as encode_ling3_chat,
    encode_chat_multimodal as encode_ling3_chat_multimodal, encode_more_turns_after as encode_ling3_more_turns_after,
    encode_more_turns_after_multimodal as encode_ling3_more_turns_after_multimodal, Ling3ChatOptions, Ling3Ops,
    Ling3Snapshot,
};
use dluth_model::muse_glimmer::{
    encode_chat as encode_muse_glimmer_chat, encode_chat_multimodal as encode_muse_glimmer_chat_multimodal,
    encode_more_turns_after as encode_muse_glimmer_more_turns_after,
    encode_more_turns_after_multimodal as encode_muse_glimmer_more_turns_after_multimodal,
    preprocess_image_bytes as preprocess_muse_glimmer_image_bytes,
    preprocess_video_source as preprocess_muse_glimmer_video_source, MuseGlimmer, MuseGlimmerEffort,
    MuseGlimmerImagePreprocessorConfig, MuseGlimmerOps, MuseGlimmerVideoPreprocessorConfig,
    MuseGlimmerVideoPromptLayout, MuseGlimmerVisionEncoder, MuseGlimmerVisionTokens, PreprocessedMuseGlimmerImage,
    PreprocessedMuseGlimmerVideo,
};
use dluth_model::nemochonk::{
    encode_chat_more_turns_after_multimodal as encode_nemochonk_more_turns_after_multimodal,
    encode_chat_multimodal_with_spans as encode_nemochonk_chat_multimodal_with_spans,
    preprocess_image_bytes as preprocess_nemochonk_image_bytes, tool_calls_equivalent, NemoChonk, NemoChonkEffort,
    NemoChonkOps, NemoChonkSnapshot, NemoChonkVisionEncoder, PreparedNemoChonkImage, TekkenTokenizer,
    DEFAULT_MAX_IMAGE_PIXELS,
};
use dluth_model::qwen4::prompt::{
    encode_chat_with_tools, encode_chat_with_tools_multimodal, encode_more_turns_after,
    encode_more_turns_after_multimodal, Qwen4Effort, VideoPromptLayout,
};
use dluth_model::qwen4::{
    preprocess_image_bytes, preprocess_video_container_bytes, preprocess_video_frame_bytes, GridThw, PreprocessedImage,
    PreprocessedVideo, Qwen4, Qwen4ImagePreprocessorConfig, Qwen4Ops, Qwen4Snapshot, Qwen4VideoPreprocessorConfig,
    VisionEncoder,
};
use dluth_model::tokenizer::Tokenizer;
use dluth_model::ModelError;
use std::time::Instant;

/// Why a reply ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    /// The model ended its turn, or a stop string was reached.
    Stop,
    /// The limit on new tokens, or the end of the context, was reached.
    Length,
    /// The model finished its turn after emitting one or more tool calls.
    ToolCalls,
}

impl Finish {
    pub fn name(self) -> &'static str {
        match self {
            Finish::Stop => "stop",
            Finish::Length => "length",
            Finish::ToolCalls => "tool_calls",
        }
    }
}

#[derive(Debug, PartialEq)]
pub enum EngineError {
    /// The request cannot be answered as asked: the client's to fix.
    Refused(String),
    /// The prompt exceeds the model's active context limit.
    ContextLengthExceeded(String),
    /// Something went wrong on this side.
    Failed(String),
}

/// Identifier for an active chat session inside a batched `Engine`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SessionId(pub u64);

/// One update emitted by `Engine::step_batch` for an admitted chat session.
#[derive(Debug)]
pub enum SessionEvent {
    /// A piece of content, reasoning, or tool call output for the session.
    Delta { id: SessionId, delta: Delta },
    /// The session completed normally.
    Finished { id: SessionId, finish: Finish, usage: Usage },
    /// The session failed mid-flight.
    Failed { id: SessionId, error: EngineError },
}

/// Something that answers chat requests.
pub trait Engine {
    /// The name the model is listed under.
    fn name(&self) -> &str;

    /// Metadata advertised on `GET /v1/models` (context length and supported capabilities).
    fn model_info(&self) -> ModelInfo {
        ModelInfo { id: self.name().to_string(), context_length: 0, capabilities: ModelCapabilities::default() }
    }

    /// Answers `request`, handing each piece of the reply to `sink` as it is produced.
    /// `sink` returns false when nobody is listening any more, which ends the reply.
    fn chat(
        &mut self,
        request: &ChatRequest,
        sink: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<(Finish, Usage), EngineError>;

    /// Like `chat`, calling `on_progress` before and between prompt-reading batches.
    /// Returning `false` cancels prompt reading early before generation starts.
    fn chat_with_progress(
        &mut self,
        request: &ChatRequest,
        on_progress: &mut dyn FnMut() -> bool,
        sink: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<(Finish, Usage), EngineError> {
        if !on_progress() {
            return Ok((Finish::Stop, Usage::default()));
        }
        self.chat(request, sink)
    }

    /// Maximum concurrent chat sessions this engine can advance together. Defaults to `1`,
    /// which uses `chat_with_progress` one request at a time.
    fn max_batch(&self) -> usize {
        1
    }

    /// Admits a new chat request into a free batch slot, validating the request and
    /// preparing its prompt (including decoding inline media).
    fn admit(&mut self, _request: ChatRequest) -> Result<SessionId, EngineError> {
        Err(EngineError::Failed("this engine does not support batched execution".into()))
    }

    /// Advances all active sessions by one scheduler step (a prefill chunk or a decode sweep)
    /// and returns any deltas, completions, or errors produced.
    fn step_batch(&mut self) -> Vec<SessionEvent> {
        Vec::new()
    }

    /// Cancels an active session (for instance when its client disconnects or stalls),
    /// freeing its slot and returning the usage accrued so far.
    fn cancel_session(&mut self, _id: SessionId) -> Option<Usage> {
        None
    }

    /// Whether the engine has entered an unrecoverable degraded state (such as losing a
    /// multi-node peer rank) and `/health` should return 503.
    fn is_degraded(&self) -> bool {
        false
    }
}

/// Outcome of reading a prompt into a model.
struct FeedResult {
    reused: usize,
    fed: usize,
    cancelled: bool,
}

/// Default host-memory budget for cached conversation prefixes (2 GiB).
pub const DEFAULT_CACHE_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// How the engine generates.
#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    /// The name the model is listed under.
    pub name: String,
    /// Tokens fed at once when a prompt is read.
    pub prompt_batch: usize,
    /// Guessed tokens per sweep; 0 for none.
    pub guesses: usize,
    /// When true (and `guesses >= 15`), dynamically switches between 7 and `guesses` proposals
    /// based on recent acceptance so low-acceptance prose avoids the `batch > 8` MMA N-tile while
    /// high-acceptance text keeps full speculation width.
    pub adaptive_guesses: bool,
    /// How many last tokens must have appeared before for a guess to be made.
    pub match_run: usize,
    /// Used when a request does not say.
    pub temperature: f32,
    /// Used when a request does not say.
    pub top_p: f32,
    /// Used when a request does not say (`0` disables top-k filtering).
    pub top_k: usize,
    /// Used when a request does not say (`0.0` disables min-p filtering).
    pub min_p: f32,
    /// Used when a request does not say (`0.0` disables presence penalty).
    pub presence_penalty: f32,
    /// Maximum reasoning tokens before forcing `</think>` on Qwen4 (`0` disables the cap).
    pub thinking_budget: usize,
    /// Used when a request does not say.
    pub effort: Effort,
    /// Host-memory budget, in bytes, for keeping recent conversation prefix snapshots (`0` disables caching).
    pub cache_bytes: usize,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            name: "dluth".into(),
            prompt_batch: 16,
            guesses: 4,
            adaptive_guesses: false,
            match_run: 2,
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            presence_penalty: 0.0,
            thinking_budget: 0,
            effort: Effort::High,
            cache_bytes: DEFAULT_CACHE_BYTES,
        }
    }
}

/// The conversation answered last.
struct Served {
    messages: Vec<Message>,
    effort: Effort,
    /// The prompt's tokens and the reply's, ending with the token that ends a turn.
    text: Vec<u32>,
    /// The reply as the client was given it.
    content: String,
}

/// An Inkling model answering chat requests.
pub struct InklingEngine<'w, 't, O: Ops> {
    model: Inkling<'w, O>,
    /// What proposes tokens. It is told of every batch the model is fed, so that one which
    /// reads the model's values keeps step with the text the model holds.
    drafter: Box<dyn Drafter<O::V> + 't>,
    tokenizer: &'t Tokenizer,
    markers: Markers,
    options: Options,
    /// The tokens the model has been fed, in order. Empty when that is not known.
    held: Vec<u32>,
    served: Option<Served>,
    requests: u64,
}

fn refused(e: ModelError) -> EngineError {
    match e {
        ModelError::Capacity(m) => EngineError::ContextLengthExceeded(m),
        ModelError::Unsupported(m) => EngineError::Refused(m),
        other => EngineError::Failed(other.to_string()),
    }
}

impl<'w, 't, O: Ops> InklingEngine<'w, 't, O> {
    /// An engine whose guesses, if `options.guesses` is not 0, come from the text itself
    /// (`LookupDrafter`).
    pub fn new(model: Inkling<'w, O>, tokenizer: &'t Tokenizer, options: Options) -> Self {
        let lookup = LookupDrafter::new(options.match_run.max(4), options.match_run);
        // The lookup wants none of the model's values, so asking for them cannot fail.
        Self::with_drafter(model, tokenizer, options, Box::new(lookup)).unwrap_or_else(|_| unreachable!())
    }

    /// An engine whose guesses come from `drafter` (the model's draft head, for one).
    pub fn with_drafter(
        mut model: Inkling<'w, O>,
        tokenizer: &'t Tokenizer,
        options: Options,
        drafter: Box<dyn Drafter<O::V> + 't>,
    ) -> Result<Self, EngineError> {
        if options.guesses > 0 {
            model.tap(&drafter.wants()).map_err(refused)?;
        }
        let markers = Markers::of(tokenizer);
        Ok(InklingEngine { model, drafter, tokenizer, markers, options, held: Vec::new(), served: None, requests: 0 })
    }

    /// The prompt's tokens. If the request continues the conversation answered last, they
    /// begin with that conversation's exact tokens, the model's own reply included.
    fn prompt(&self, request: &ChatRequest, effort: Effort) -> Result<Vec<u32>, EngineError> {
        if let Some(served) = &self.served {
            let n = served.messages.len();
            let continues = served.effort == effort
                && request.messages.len() > n
                && request.messages[..n] == served.messages[..]
                && request.messages[n].role == Role::Assistant
                && request.messages[n].content.trim() == served.content.trim();
            if continues {
                let more = more_turns(&request.messages[n + 1..]);
                let mut tokens = served.text.clone();
                tokens.extend(self.tokenizer.encode(&more).map_err(refused)?);
                return Ok(tokens);
            }
        }
        self.tokenizer.encode(&chat(&request.messages, effort)).map_err(refused)
    }

    /// Feeds `tokens`, of which the model may already hold a beginning. Stops early if
    /// `on_progress` returns `false`.
    fn feed(&mut self, tokens: &[u32], on_progress: &mut dyn FnMut() -> bool) -> Result<FeedResult, ModelError> {
        if !on_progress() {
            return Ok(FeedResult { reused: 0, fed: 0, cancelled: true });
        }
        let reuse = !self.held.is_empty()
            && tokens.len() > self.held.len()
            && tokens.starts_with(&self.held)
            && self.model.next_position() == self.held.len();
        let start = if reuse { self.held.len() } else { 0 };
        // Not known again until everything is fed: a failure half way must not leave a
        // claim about what the model holds.
        self.held.clear();
        let mut pos = start;
        for batch in tokens[start..].chunks(self.options.prompt_batch.max(1)) {
            self.model.feed(batch, pos)?;
            if self.options.guesses > 0 {
                self.drafter.fed(pos, batch.len(), self.model.tapped())?;
            }
            pos += batch.len();
            if !on_progress() {
                return Ok(FeedResult { reused: start, fed: pos, cancelled: true });
            }
        }
        Ok(FeedResult { reused: start, fed: pos, cancelled: false })
    }
}

impl<O: Ops> Engine for InklingEngine<'_, '_, O> {
    fn name(&self) -> &str {
        &self.options.name
    }

    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            id: self.options.name.clone(),
            context_length: self.model.capacity(),
            capabilities: ModelCapabilities { tools: false, vision: false, video: false, reasoning: true },
        }
    }

    fn chat(
        &mut self,
        request: &ChatRequest,
        sink: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<(Finish, Usage), EngineError> {
        self.chat_with_progress(request, &mut || true, sink)
    }

    fn chat_with_progress(
        &mut self,
        request: &ChatRequest,
        on_progress: &mut dyn FnMut() -> bool,
        sink: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<(Finish, Usage), EngineError> {
        if request.messages.iter().any(Message::has_media) {
            return Err(EngineError::Refused("this model does not support image or video inputs".into()));
        }
        if !request.tools.is_empty()
            || request.messages.iter().any(|m| m.role == Role::Tool || !m.tool_calls.is_empty())
        {
            return Err(EngineError::Refused("this model does not support tool calls".into()));
        }
        if request.thinking_budget.unwrap_or(self.options.thinking_budget) > 0 {
            return Err(EngineError::Refused("this model does not support thinking_budget".into()));
        }
        self.requests += 1;
        let effort = request.effort.unwrap_or(self.options.effort);
        let tokens = self.prompt(request, effort)?;
        let capacity = self.model.capacity();
        if tokens.len() >= capacity {
            return Err(EngineError::ContextLengthExceeded(format!(
                "the conversation is {} tokens long, and the context holds {capacity}",
                tokens.len()
            )));
        }
        let room = capacity - tokens.len();
        let max_new = request.max_tokens.unwrap_or(room).min(room);
        if max_new == 0 {
            return Err(EngineError::Refused("no new tokens were asked for".into()));
        }
        // The remembered conversation is gone from here on: either this request replaces
        // it, or it fails and nothing is known.
        self.served = None;

        let started = Instant::now();
        let feed = self.feed(&tokens, on_progress).map_err(refused)?;
        let prompt_seconds = started.elapsed().as_secs_f64();
        if feed.cancelled {
            let usage = Usage {
                prompt_tokens: tokens.len(),
                completion_tokens: 0,
                reused_tokens: feed.reused,
                prompt_seconds,
                ..Usage::default()
            };
            return Ok((Finish::Stop, usage));
        }
        let reused = feed.reused;

        let eos = self.model.config().eos;
        let mut sampler = Sampler::new(Sampling {
            temperature: request.temperature.unwrap_or(self.options.temperature),
            top_p: request.top_p.unwrap_or(self.options.top_p),
            top_k: request.top_k.unwrap_or(self.options.top_k),
            presence_penalty: request.presence_penalty.unwrap_or(self.options.presence_penalty),
            // Without a seed from the client, each request draws differently.
            seed: request.seed.unwrap_or_else(|| {
                let nanos = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_nanos() as u64);
                nanos ^ self.requests.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            }),
        })
        .with_min_p(request.min_p.unwrap_or(self.options.min_p));
        // With no guesses asked for, the drafter is neither asked nor told of anything:
        // keeping one in step costs time, and this engine never changes its mind.
        let mut nothing = dluth_model::inkling::NoDraft;
        let drafter: &mut dyn Drafter<O::V> =
            if self.options.guesses == 0 { &mut nothing } else { self.drafter.as_mut() };

        let mut reader = ReplyReader::new(self.tokenizer, self.markers);
        let mut stops = StopFilter::new(&request.stop);
        let mut content = String::new();
        let mut stopped = false;
        let mut pass_on = |delta: Delta, content: &mut String, stopped: &mut bool| -> bool {
            match delta {
                Delta::Content(text) => {
                    let (text, hit) = stops.push(&text);
                    *stopped |= hit;
                    content.push_str(&text);
                    (text.is_empty() || sink(Delta::Content(text))) && !hit
                }
                reasoning => sink(reasoning),
            }
        };
        let mut text = tokens.clone();
        let started = Instant::now();
        let result = self.model.continue_drafted(
            &mut text,
            max_new,
            eos,
            drafter,
            self.options.guesses,
            &mut |scores| sampler.pick(scores),
            &mut |token| match reader.push(token) {
                Some(delta) => pass_on(delta, &mut content, &mut stopped),
                None => true,
            },
        );
        let stats = result.map_err(refused)?;
        let generation_seconds = started.elapsed().as_secs_f64();
        // What was still held back: half a character, or the possible start of a stop string.
        if !stopped {
            if let Some(delta) = reader.finish() {
                pass_on(delta, &mut content, &mut stopped);
            }
            let rest = stops.finish();
            if !rest.is_empty() {
                content.push_str(&rest);
                sink(Delta::Content(rest));
            }
        }

        let generated = text.len() - tokens.len();
        let ended = text.last() == Some(&eos);
        // The model has been fed everything but the last token chosen.
        self.held = text[..text.len() - 1].to_vec();
        let finish = if ended || stopped || generated < max_new { Finish::Stop } else { Finish::Length };
        if ended {
            self.served = Some(Served { messages: request.messages.clone(), effort, text, content });
        }
        let usage = Usage {
            prompt_tokens: tokens.len(),
            completion_tokens: generated,
            reasoning_tokens: reader.reasoning_tokens(),
            reused_tokens: reused,
            sweeps: stats.sweeps,
            guessed: stats.drafted,
            guessed_right: stats.accepted,
            prompt_seconds,
            generation_seconds,
        };
        Ok((finish, usage))
    }
}

/// Maps the server's effort enum to Qwen4's four protocol levels.
pub fn qwen4_effort(effort: Effort) -> Qwen4Effort {
    match effort {
        Effort::None => Qwen4Effort::Off,
        Effort::Minimal | Effort::Low => Qwen4Effort::Low,
        Effort::Medium | Effort::High => Qwen4Effort::High,
        Effort::XHigh => Qwen4Effort::XHigh,
    }
}

/// The Qwen4 conversation answered last.
struct Qwen4Served {
    messages: Vec<Message>,
    tools: Vec<Tool>,
    effort: Qwen4Effort,
    /// The prompt's tokens and the reply's, ending with `<|im_end|>`.
    text: Vec<u32>,
    /// Content-addressed media spans already embedded inside `text`.
    media: Vec<MediaKey>,
    /// The reply's content as the client was given it.
    content: String,
    /// The reply's reasoning as the client was given it.
    reasoning: String,
    /// The reply's validated tool calls as the client was given them.
    tool_calls: Vec<ToolCall>,
}

/// The conversation currently resident in one slot's live state, not yet copied into host
/// memory. Consecutive turns of this conversation continue in place with zero snapshot or
/// restore copies; switching to another conversation flushes it into the host LRU cache first.
struct Qwen4Live {
    tokens: Vec<u32>,
    media: Vec<MediaKey>,
    served: Option<Qwen4Served>,
    idle_seq: u64,
    mtp_synced: bool,
    dflash_synced: bool,
}

/// Execution phase of an active continuous-batching session.
enum SessionPhase {
    /// Feeding prompt tokens from `pos` up to `prepared.tokens.len()`.
    Prefill { pos: usize },
    /// Decoding: `pending_token` was already emitted and waits to be fed on the next sweep.
    Decoding { pending_token: u32 },
}

/// Per-request mutable state for an in-flight continuous-batching session.
struct ActiveSession<'t> {
    id: SessionId,
    request: ChatRequest,
    effort: Qwen4Effort,
    prepared: PreparedPrompt,
    reused: usize,
    max_new: usize,
    thinking_budget: usize,
    sampler: Sampler,
    reader: Qwen4ReplyReader<'t>,
    stops: StopFilter,
    text: Vec<u32>,
    content: String,
    reasoning: String,
    tool_calls: Vec<ToolCall>,
    stopped: bool,
    ended_im_end: bool,
    ended_eos: bool,
    hit_thinking_budget: bool,
    thinking_closed_forced: bool,
    prompt_seconds: f64,
    prefill_started: Instant,
    gen_started: Option<Instant>,
    sweeps: usize,
    guessed: usize,
    guessed_right: usize,
    phase: SessionPhase,
}

/// Lifecycle state of one sequence slot inside `Qwen4Engine`.
enum SlotState<'t> {
    Empty,
    Idle(Box<Qwen4Live>),
    Active(Box<ActiveSession<'t>>),
}

/// Prepared prompt tokens together with content-addressed media keys and any preprocessed
/// images and videos not yet covered by a reused prefix.
struct PreparedPrompt {
    tokens: Vec<u32>,
    media: Vec<MediaKey>,
    images: Vec<(MediaKey, PreprocessedImage)>,
    videos: Vec<(MediaKey, PreprocessedVideo)>,
}

/// One cached Qwen4 prefix state: either a committed turn boundary (`served: Some(...)`)
/// or a prefix retained after a stop-string cut or cancelled prefill (`served: None`).
struct Qwen4Cached<O: Qwen4Ops> {
    snapshot: Qwen4Snapshot<O>,
    served: Option<Qwen4Served>,
}

/// Maximum tokens fed in one prefill chunk while other slots are actively decoding,
/// keeping active decoders' inter-token latency bounded when a 16K to 64K prompt arrives.
const INTERLEAVED_PREFILL_CHUNK: usize = 256;

/// Number of batched decode sweeps run between prefill chunks whenever both prefilling
/// and decoding sessions are active concurrently.
const DECODE_STEPS_PER_PREFILL_CHUNK: usize = 4;

fn effective_prefill_chunk(prompt_batch: usize, has_decoders: bool) -> usize {
    let base = prompt_batch.max(1);
    if has_decoders {
        base.min(INTERLEAVED_PREFILL_CHUNK)
    } else {
        base
    }
}

/// A Qwen4 model answering chat requests.
///
/// Active conversations stay live in `model`'s sequence slots so consecutive turns reuse their
/// GDN, PLE, QSA KV pages/slabs, and MTP/DFlash2 state in place without host copies. When
/// another conversation needs a slot, the idle live state is flushed into a bounded-memory
/// host LRU prefix cache so alternating conversations still reuse their prefixes without
/// re-prefilling. When opened with more than one slot (`--max-batch > 1`), multiple active
/// sessions advance concurrently via `admit` / `step_batch` / `cancel_session`.
pub struct Qwen4Engine<'w, 't, O: Qwen4Ops> {
    model: Qwen4<'w, O>,
    vision: Option<Box<dyn VisionEncoder + 't>>,
    image_prep: Option<Qwen4ImagePreprocessorConfig>,
    video_prep: Option<Qwen4VideoPreprocessorConfig>,
    tokenizer: &'t Tokenizer,
    markers: Qwen4Markers,
    options: Options,
    slots: Vec<SlotState<'t>>,
    cache: PrefixCache<Qwen4Cached<O>>,
    requests: u64,
    idle_clock: u64,
    prefill_cursor: usize,
    decode_steps_until_prefill: usize,
    prefill_steps: u64,
    decode_steps: u64,
    live_slot_hits: u64,
    host_cache_restores: u64,
}

impl<'w, 't, O: Qwen4Ops> Qwen4Engine<'w, 't, O> {
    pub fn new(mut model: Qwen4<'w, O>, tokenizer: &'t Tokenizer, options: Options) -> Self {
        let markers = Qwen4Markers::of(tokenizer);
        if options.guesses > 0 && model.has_mtp() && !model.has_dflash() {
            let _ = model.set_mtp_active(true);
        }
        let slot_count = model.slot_count();
        let slots = (0..slot_count).map(|_| SlotState::Empty).collect();
        let cache = PrefixCache::new(options.cache_bytes);
        Qwen4Engine {
            model,
            vision: None,
            image_prep: None,
            video_prep: None,
            tokenizer,
            markers,
            options,
            slots,
            cache,
            requests: 0,
            idle_clock: 0,
            prefill_cursor: 0,
            decode_steps_until_prefill: 0,
            prefill_steps: 0,
            decode_steps: 0,
            live_slot_hits: 0,
            host_cache_restores: 0,
        }
    }

    /// Attaches a vision encoder and image preprocessor so the engine accepts inline
    /// `image_url`, `video_url` and `video` parts in chat requests.
    pub fn with_vision(
        mut self,
        vision: Box<dyn VisionEncoder + 't>,
        image_prep: Qwen4ImagePreprocessorConfig,
    ) -> Self {
        let vis_cfg = vision.config();
        self.vision = Some(vision);
        self.image_prep = Some(image_prep);
        if self.video_prep.is_none() {
            self.video_prep = Some(Qwen4VideoPreprocessorConfig::default_for(&vis_cfg));
        }
        self
    }

    /// Overrides the video preprocessor configuration (e.g. from `video_preprocessor_config.json`
    /// and `--max-video-frames`).
    pub fn with_video_prep(mut self, video_prep: Qwen4VideoPreprocessorConfig) -> Self {
        self.video_prep = Some(video_prep);
        self
    }

    /// The next sequence position the underlying model expects in slot 0 (0 when reset).
    pub fn next_position(&self) -> usize {
        self.model.next_position()
    }

    /// Whether a committed conversation prefix is currently held live in any model slot without
    /// having been copied to host memory.
    pub fn has_live_prefix(&self) -> bool {
        self.slots.iter().any(|s| matches!(s, SlotState::Idle(_)))
    }

    /// Number of conversation prefixes currently held in the host LRU cache.
    pub fn cached_prefixes(&self) -> usize {
        self.cache.len()
    }

    /// Host memory, in bytes, currently occupied by cached conversation snapshots.
    pub fn cached_bytes(&self) -> usize {
        self.cache.used_bytes()
    }

    /// Admissions that reused a warm idle device slot in place with zero host restore copy.
    pub fn live_slot_hits(&self) -> u64 {
        self.live_slot_hits
    }

    /// Admissions that restored a conversation prefix from the host LRU cache.
    pub fn host_cache_restores(&self) -> u64 {
        self.host_cache_restores
    }

    /// Number of stepped prefill chunks executed by `step_batch`.
    pub fn prefill_steps(&self) -> u64 {
        self.prefill_steps
    }

    /// Number of stepped decode sweeps executed by `step_batch`.
    pub fn decode_steps(&self) -> u64 {
        self.decode_steps
    }

    /// Resets `slot`'s live GDN, PLE and QSA state without discarding snapshots in the cache.
    fn reset_slot_live(&mut self, slot: usize) {
        self.slots[slot] = SlotState::Empty;
        let _ = self.model.reset_slot(slot);
    }

    /// Resets slot 0's live GDN, PLE and QSA state without discarding snapshots in the cache.
    fn reset_live(&mut self) {
        self.reset_slot_live(0);
    }

    /// Moves `slot`'s idle live conversation into the host LRU cache before `slot` is
    /// overwritten for another conversation.
    fn flush_slot(&mut self, slot: usize) {
        let prev = std::mem::replace(&mut self.slots[slot], SlotState::Empty);
        if let SlotState::Idle(live) = prev {
            if self.model.slot_next_position(slot).ok() == Some(live.tokens.len()) {
                let _ = self.save_slot_snapshot(slot, live.tokens, live.media, live.served);
            }
        }
    }

    /// Moves slot 0's live conversation into the host LRU cache.
    fn flush_live(&mut self) {
        self.flush_slot(0);
    }

    fn set_slot_idle(&mut self, slot: usize, tokens: Vec<u32>, media: Vec<MediaKey>, served: Option<Qwen4Served>) {
        self.idle_clock += 1;
        let mtp_synced = slot == 0 && self.model.mtp_active();
        let dflash_synced = slot == 0 && self.model.dflash_active();
        self.slots[slot] = SlotState::Idle(Box::new(Qwen4Live {
            tokens,
            media,
            served,
            idle_seq: self.idle_clock,
            mtp_synced,
            dflash_synced,
        }));
    }

    fn matches_served(served: &Qwen4Served, request: &ChatRequest, effort: Qwen4Effort) -> bool {
        let n = served.messages.len();
        served.effort == effort
            && served.tools == request.tools
            && request.messages.len() > n
            && request.messages[..n] == served.messages[..]
            && request.messages[n].role == Role::Assistant
            && request.messages[n].content.trim() == served.content.trim()
            && request.messages[n].tool_calls == served.tool_calls
            && request.messages[n]
                .reasoning
                .as_deref()
                .filter(|r| !r.is_empty())
                .is_none_or(|r| r.trim() == served.reasoning.trim())
    }

    /// Saves `slot`'s current state into the bounded LRU prefix cache when a cache budget
    /// is configured. Returns `false` if snapshotting failed.
    fn save_slot_snapshot(
        &mut self,
        slot: usize,
        held: Vec<u32>,
        media: Vec<MediaKey>,
        served: Option<Qwen4Served>,
    ) -> bool {
        if self.cache.budget_bytes() == 0 {
            return true;
        }
        match self.model.snapshot_slot(slot) {
            Ok(snap) => {
                let bytes = snap.byte_size() + held.len() * 4;
                self.cache.insert_with_media(held, media, Qwen4Cached { snapshot: snap, served }, bytes);
                true
            }
            Err(_) => false,
        }
    }

    fn save_snapshot(&mut self, held: Vec<u32>, media: Vec<MediaKey>, served: Option<Qwen4Served>) -> bool {
        self.save_slot_snapshot(0, held, media, served)
    }

    /// Builds the prompt's tokens and content-addressed media spans. If the request strictly
    /// continues any idle live slot or cached conversation, the prompt starts with that
    /// conversation's exact tokens and media keys, and only images introduced in new turns
    /// are decoded.
    fn prepare_prompt(&self, request: &ChatRequest, effort: Qwen4Effort) -> Result<PreparedPrompt, EngineError> {
        let has_media = request.messages.iter().any(Message::has_media);
        if has_media && (self.vision.is_none() || self.image_prep.is_none()) {
            return Err(EngineError::Refused("this Qwen4 model has no vision encoder".into()));
        }

        let live_served = self
            .slots
            .iter()
            .filter_map(|s| match s {
                SlotState::Idle(l) => l.served.as_ref(),
                _ => None,
            })
            .filter(|s| Self::matches_served(s, request, effort))
            .max_by_key(|s| s.text.len());
        let cache_served = self
            .cache
            .find_best(|entry| entry.state.served.as_ref().is_some_and(|s| Self::matches_served(s, request, effort)))
            .map(|idx| {
                self.cache.get(idx).expect("index from find_best").state.served.as_ref().expect("matched served entry")
            });
        let matched = match (live_served, cache_served) {
            (Some(l), Some(c)) if l.text.len() >= c.text.len() => Some(l),
            (Some(_), Some(c)) => Some(c),
            (Some(l), None) => Some(l),
            (None, Some(c)) => Some(c),
            (None, None) => None,
        };

        if let Some(served) = matched {
            let n = served.messages.len();
            let tail_msgs = &request.messages[n + 1..];
            let tail_has_media = tail_msgs.iter().any(Message::has_media);
            if !tail_has_media {
                let more =
                    encode_more_turns_after(self.tokenizer, tail_msgs, &served.tool_calls, effort).map_err(refused)?;
                let mut tokens = served.text.clone();
                tokens.extend(more);
                return Ok(PreparedPrompt {
                    tokens,
                    media: served.media.clone(),
                    images: Vec::new(),
                    videos: Vec::new(),
                });
            }
            let vis = self.vision.as_ref().expect("checked vision above").config();
            let prep_cfg = self.image_prep.as_ref().expect("checked image_prep above");
            let video_cfg = self.video_prep.as_ref().expect("video_prep initialized with vision");
            let mut decoded_images: Vec<PreprocessedImage> = Vec::new();
            let mut decoded_videos: Vec<PreprocessedVideo> = Vec::new();
            let encoded = encode_more_turns_after_multimodal(
                self.tokenizer,
                &vis,
                tail_msgs,
                &served.tool_calls,
                effort,
                served.text.len(),
                |bytes, _sha| {
                    let prep = preprocess_image_bytes(bytes, prep_cfg)?;
                    let n_tok = prep.num_tokens;
                    decoded_images.push(prep);
                    Ok(n_tok)
                },
                |source, _sha| {
                    let prep = match source {
                        VideoSource::Container { bytes, extension } => {
                            preprocess_video_container_bytes(bytes, extension, video_cfg)?
                        }
                        VideoSource::Frames { frames, fps_bits } => {
                            let fps = fps_bits.map(f64::from_bits);
                            let slices: Vec<&[u8]> = frames.iter().map(Vec::as_slice).collect();
                            preprocess_video_frame_bytes(&slices, fps, video_cfg)?
                        }
                    };
                    let layout = VideoPromptLayout {
                        tokens_per_group: prep.tokens_per_group,
                        timestamps: prep.timestamps.clone(),
                    };
                    decoded_videos.push(prep);
                    Ok(layout)
                },
            )
            .map_err(|e| EngineError::Refused(e.to_string()))?;
            let mut tokens = served.text.clone();
            tokens.extend(encoded.tokens);
            let mut media = served.media.clone();
            let mut images = Vec::with_capacity(decoded_images.len());
            for (span, prep) in encoded.image_spans.into_iter().zip(decoded_images) {
                let key = MediaKey { start: span.start, end: span.end, sha256: span.sha256 };
                media.push(key);
                images.push((key, prep));
            }
            let mut videos = Vec::with_capacity(decoded_videos.len());
            for (span, prep) in encoded.video_spans.into_iter().zip(decoded_videos) {
                let key = MediaKey { start: span.start, end: span.end, sha256: span.sha256 };
                media.push(key);
                videos.push((key, prep));
            }
            media.sort_by_key(|k| k.start);
            return Ok(PreparedPrompt { tokens, media, images, videos });
        }

        if !has_media {
            let tokens =
                encode_chat_with_tools(self.tokenizer, &request.messages, &request.tools, effort).map_err(refused)?;
            return Ok(PreparedPrompt { tokens, media: Vec::new(), images: Vec::new(), videos: Vec::new() });
        }

        let vis = self.vision.as_ref().expect("checked vision above").config();
        let prep_cfg = self.image_prep.as_ref().expect("checked image_prep above");
        let video_cfg = self.video_prep.as_ref().expect("video_prep initialized with vision");
        let mut decoded_images: Vec<PreprocessedImage> = Vec::new();
        let mut decoded_videos: Vec<PreprocessedVideo> = Vec::new();
        let encoded = encode_chat_with_tools_multimodal(
            self.tokenizer,
            &vis,
            &request.messages,
            &request.tools,
            effort,
            |bytes, _sha| {
                let prep = preprocess_image_bytes(bytes, prep_cfg)?;
                let n_tok = prep.num_tokens;
                decoded_images.push(prep);
                Ok(n_tok)
            },
            |source, _sha| {
                let prep = match source {
                    VideoSource::Container { bytes, extension } => {
                        preprocess_video_container_bytes(bytes, extension, video_cfg)?
                    }
                    VideoSource::Frames { frames, fps_bits } => {
                        let fps = fps_bits.map(f64::from_bits);
                        let slices: Vec<&[u8]> = frames.iter().map(Vec::as_slice).collect();
                        preprocess_video_frame_bytes(&slices, fps, video_cfg)?
                    }
                };
                let layout =
                    VideoPromptLayout { tokens_per_group: prep.tokens_per_group, timestamps: prep.timestamps.clone() };
                decoded_videos.push(prep);
                Ok(layout)
            },
        )
        .map_err(|e| EngineError::Refused(e.to_string()))?;
        let mut media = Vec::with_capacity(encoded.image_spans.len() + encoded.video_spans.len());
        let mut images = Vec::with_capacity(decoded_images.len());
        for (span, prep) in encoded.image_spans.into_iter().zip(decoded_images) {
            let key = MediaKey { start: span.start, end: span.end, sha256: span.sha256 };
            media.push(key);
            images.push((key, prep));
        }
        let mut videos = Vec::with_capacity(decoded_videos.len());
        for (span, prep) in encoded.video_spans.into_iter().zip(decoded_videos) {
            let key = MediaKey { start: span.start, end: span.end, sha256: span.sha256 };
            media.push(key);
            videos.push((key, prep));
        }
        media.sort_by_key(|k| k.start);
        Ok(PreparedPrompt { tokens: encoded.tokens, media, images, videos })
    }

    /// Feeds one prompt chunk (`pos..chunk_end`) into `slot`, keeping image and video spans
    /// intact so `feed_slot_multimodal` sees complete `<|vision_start|>...<|vision_end|>`
    /// blocks and snapshots never land mid-media. Returns `chunk_end`.
    fn feed_prompt_chunk(
        model: &mut Qwen4<'w, O>,
        vision: Option<&(dyn VisionEncoder + 't)>,
        slot: usize,
        prompt: &PreparedPrompt,
        pos: usize,
        batch_limit: usize,
    ) -> Result<usize, ModelError> {
        let tokens = &prompt.tokens;
        let is_multimodal_seq = !prompt.media.is_empty() || model.slot_rope_delta(slot)? != 0;
        let mut chunk_end = (pos + batch_limit).min(tokens.len());
        // Never split a chunk inside an image or video span so `feed_multimodal` sees complete
        // `<|vision_start|>...<|vision_end|>` blocks and snapshots never land mid-media.
        if let Some(span) = prompt
            .images
            .iter()
            .map(|(m, _)| *m)
            .chain(prompt.videos.iter().map(|(m, _)| *m))
            .find(|m| m.start < chunk_end && m.end > chunk_end)
        {
            if span.start > pos {
                chunk_end = span.start;
            } else {
                chunk_end = span.end;
            }
        }
        let chunk = &tokens[pos..chunk_end];
        let chunk_images: Vec<&PreprocessedImage> =
            prompt.images.iter().filter(|(m, _)| m.start >= pos && m.end <= chunk_end).map(|(_, prep)| prep).collect();
        let chunk_videos: Vec<&PreprocessedVideo> =
            prompt.videos.iter().filter(|(m, _)| m.start >= pos && m.end <= chunk_end).map(|(_, prep)| prep).collect();

        if !chunk_images.is_empty() || !chunk_videos.is_empty() {
            let vision =
                vision.ok_or_else(|| ModelError::Unsupported("this Qwen4 model has no vision encoder".into()))?;
            let (img_embeds, img_grids) = if !chunk_images.is_empty() {
                let mut patches = Vec::new();
                let mut grids: Vec<GridThw> = Vec::with_capacity(chunk_images.len());
                for img in &chunk_images {
                    patches.extend_from_slice(&img.patches);
                    grids.push(img.grid);
                }
                let embeds = vision.encode(&patches, &grids)?;
                (embeds, grids)
            } else {
                (Vec::new(), Vec::new())
            };
            let (vid_embeds, vid_grids) = if !chunk_videos.is_empty() {
                let mut patches = Vec::new();
                let mut grids: Vec<GridThw> = Vec::with_capacity(chunk_videos.len());
                for vid in &chunk_videos {
                    patches.extend_from_slice(&vid.patches);
                    grids.push(vid.grid);
                }
                let embeds = vision.encode(&patches, &grids)?;
                (embeds, grids)
            } else {
                (Vec::new(), Vec::new())
            };
            model.feed_slot_multimodal(slot, chunk, pos, &img_embeds, &img_grids, &vid_embeds, &vid_grids)?;
        } else if is_multimodal_seq {
            model.feed_slot_multimodal(slot, chunk, pos, &[], &[], &[], &[])?;
        } else {
            model.feed_slot(slot, chunk, pos)?;
        }
        Ok(chunk_end)
    }

    /// Feeds `prompt` on slot 0, continuing the live model state in place when it is the
    /// longest matching prefix (both tokens and media SHA-256 spans), otherwise flushing the
    /// live state to the host LRU cache and restoring the longest matching cached snapshot
    /// (or resetting from 0). Images already covered by the reused prefix skip the vision
    /// encoder completely.
    fn feed(
        &mut self,
        prompt: &PreparedPrompt,
        on_progress: &mut dyn FnMut() -> bool,
    ) -> Result<FeedResult, ModelError> {
        if !on_progress() {
            return Ok(FeedResult { reused: 0, fed: 0, cancelled: true });
        }
        let tokens = &prompt.tokens;
        let live_len = match &self.slots[0] {
            SlotState::Idle(l)
                if !l.tokens.is_empty()
                    && tokens.len() >= l.tokens.len()
                    && tokens.starts_with(&l.tokens)
                    && media_prefix_matches(l.tokens.len(), &l.media, &prompt.media)
                    && self.model.next_position() == l.tokens.len() =>
            {
                l.tokens.len()
            }
            _ => 0,
        };
        let cache_hit = self.cache.find_best(|entry| {
            !entry.tokens.is_empty()
                && tokens.len() >= entry.tokens.len()
                && tokens.starts_with(&entry.tokens)
                && media_prefix_matches(entry.tokens.len(), &entry.media, &prompt.media)
                && entry.state.snapshot.position() == entry.tokens.len()
        });
        let cache_len = cache_hit.map_or(0, |idx| self.cache.get(idx).expect("index from find_best").tokens.len());
        let start = if live_len > 0 && live_len >= cache_len {
            // Live state is already on the device; consume the slot as we advance past it.
            self.slots[0] = SlotState::Empty;
            self.live_slot_hits += 1;
            live_len
        } else if let Some(idx) = cache_hit {
            // Pull the target entry out before flushing slot 0 so flushing cannot evict it.
            let entry = self.cache.remove(idx);
            self.flush_live();
            let reused = entry.tokens.len();
            if let Err(e) = self.model.restore(&entry.state.snapshot) {
                let _ = self.model.reset();
                return Err(e);
            }
            self.host_cache_restores += 1;
            if self.cache.used_bytes().saturating_add(entry.bytes) <= self.cache.budget_bytes() {
                self.cache.insert_with_media(entry.tokens, entry.media, entry.state, entry.bytes);
            }
            reused
        } else {
            self.flush_live();
            self.model.reset()?;
            0
        };

        let batch_limit = self.options.prompt_batch.max(1);
        let mut pos = start;
        while pos < tokens.len() {
            let chunk_end =
                match Self::feed_prompt_chunk(&mut self.model, self.vision.as_deref(), 0, prompt, pos, batch_limit) {
                    Ok(end) => end,
                    Err(e) => {
                        let _ = self.model.reset();
                        return Err(e);
                    }
                };
            pos = chunk_end;
            if !on_progress() {
                return Ok(FeedResult { reused: start, fed: pos, cancelled: true });
            }
        }
        Ok(FeedResult { reused: start, fed: pos, cancelled: false })
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_delta(
        id: SessionId,
        stops: &mut StopFilter,
        stopped: &mut bool,
        content: &mut String,
        reasoning: &mut String,
        tool_calls: &mut Vec<ToolCall>,
        delta: Delta,
        events: &mut Vec<SessionEvent>,
    ) {
        match delta {
            Delta::Content(text) => {
                let (text, hit) = stops.push(&text);
                *stopped |= hit;
                content.push_str(&text);
                if !text.is_empty() {
                    events.push(SessionEvent::Delta { id, delta: Delta::Content(text) });
                }
            }
            Delta::Reasoning(text) => {
                reasoning.push_str(&text);
                events.push(SessionEvent::Delta { id, delta: Delta::Reasoning(text) });
            }
            Delta::ToolCall { index, call } => {
                let rest = stops.finish();
                if !rest.is_empty() {
                    content.push_str(&rest);
                    events.push(SessionEvent::Delta { id, delta: Delta::Content(rest) });
                }
                tool_calls.push(call.clone());
                events.push(SessionEvent::Delta { id, delta: Delta::ToolCall { index, call } });
            }
        }
    }

    fn emit_session_delta(session: &mut ActiveSession<'t>, delta: Delta, events: &mut Vec<SessionEvent>) {
        Self::emit_delta(
            session.id,
            &mut session.stops,
            &mut session.stopped,
            &mut session.content,
            &mut session.reasoning,
            &mut session.tool_calls,
            delta,
            events,
        );
    }

    /// Processes one sampled token for a session (with `sampler` disjoint so `step_drafted_sweep_slot0`
    /// can borrow `sampler` and the token callback simultaneously). Returns `true` if generation
    /// should continue, or `false` if this token ended the reply or tripped `thinking_budget`.
    #[allow(clippy::too_many_arguments)]
    fn on_token_parts(
        id: SessionId,
        prompt_len: usize,
        max_new: usize,
        thinking_budget: usize,
        reader: &mut Qwen4ReplyReader<'t>,
        stops: &mut StopFilter,
        text: &mut Vec<u32>,
        content: &mut String,
        reasoning: &mut String,
        tool_calls: &mut Vec<ToolCall>,
        stopped: &mut bool,
        ended_im_end: &mut bool,
        ended_eos: &mut bool,
        hit_thinking_budget: &mut bool,
        tok: u32,
        markers: Qwen4Markers,
        eos_id: u32,
        events: &mut Vec<SessionEvent>,
    ) -> bool {
        text.push(tok);
        if Some(tok) == markers.im_end {
            *ended_im_end = true;
            return false;
        }
        if tok == eos_id || Some(tok) == markers.end_of_text {
            *ended_eos = true;
            return false;
        }
        if let Some(delta) = reader.push(tok) {
            Self::emit_delta(id, stops, stopped, content, reasoning, tool_calls, delta, events);
            if *stopped {
                return false;
            }
        }
        if thinking_budget > 0
            && !*hit_thinking_budget
            && reader.in_thinking()
            && reader.reasoning_tokens() >= thinking_budget
        {
            *hit_thinking_budget = true;
            return false;
        }
        let generated = text.len() - prompt_len;
        generated < max_new
    }

    fn on_session_token(
        session: &mut ActiveSession<'t>,
        tok: u32,
        markers: Qwen4Markers,
        eos_id: u32,
        events: &mut Vec<SessionEvent>,
    ) -> bool {
        Self::on_token_parts(
            session.id,
            session.prepared.tokens.len(),
            session.max_new,
            session.thinking_budget,
            &mut session.reader,
            &mut session.stops,
            &mut session.text,
            &mut session.content,
            &mut session.reasoning,
            &mut session.tool_calls,
            &mut session.stopped,
            &mut session.ended_im_end,
            &mut session.ended_eos,
            &mut session.hit_thinking_budget,
            tok,
            markers,
            eos_id,
            events,
        )
    }

    /// If `session` just tripped `thinking_budget`, injects `</think>`, resets the presence
    /// penalty seen set, and samples the first post-thinking token when room remains. Returns
    /// `Ok(true)` if the session continues decoding, `Ok(false)` if it is now ready to finalize.
    fn handle_thinking_budget(&mut self, slot: usize, events: &mut Vec<SessionEvent>) -> Result<bool, ModelError> {
        let eos_id = self.model.config().eos_token_id;
        let markers = self.markers;
        let SlotState::Active(session) = &mut self.slots[slot] else {
            return Ok(false);
        };
        if !session.hit_thinking_budget
            || session.thinking_closed_forced
            || session.stopped
            || session.ended_im_end
            || session.ended_eos
        {
            return Ok(false);
        }
        session.thinking_closed_forced = true;
        let generated = session.text.len() - session.prepared.tokens.len();
        let remaining = session.max_new.saturating_sub(generated);
        let Some(close_id) = markers.think_close else {
            return Ok(false);
        };
        if remaining == 0 {
            return Ok(false);
        }
        if let Some(delta) = session.reader.push(close_id) {
            Self::emit_session_delta(session, delta, events);
        }
        if session.stopped {
            return Ok(false);
        }
        let last_tok = *session.text.last().expect("thinking budget fired after at least one token");
        let fed_pos = self.model.slot_next_position(slot)?;
        self.model.feed_slot(slot, &[last_tok, close_id], fed_pos)?;
        session.text.push(close_id);
        session.sampler.clear_seen();
        if remaining == 1 {
            return Ok(false);
        }
        let next_tok = self.model.sample_next_slot(slot, &mut session.sampler)?;
        let go_on = Self::on_session_token(session, next_tok, markers, eos_id, events);
        if go_on {
            session.phase = SessionPhase::Decoding { pending_token: next_tok };
        }
        Ok(go_on)
    }

    /// Finalizes a finished active session on `slot`, retaining its live prefix when eligible
    /// and emitting `SessionEvent::Finished`.
    fn finalize_session(&mut self, slot: usize, events: &mut Vec<SessionEvent>) {
        let prev = std::mem::replace(&mut self.slots[slot], SlotState::Empty);
        let SlotState::Active(mut session) = prev else {
            return;
        };
        if !session.stopped {
            if let Some(delta) = session.reader.finish() {
                Self::emit_session_delta(&mut session, delta, events);
            }
            if !session.stopped {
                let rest = session.stops.finish();
                if !rest.is_empty() {
                    session.content.push_str(&rest);
                    events.push(SessionEvent::Delta { id: session.id, delta: Delta::Content(rest) });
                }
            }
        }
        let generation_seconds = session.gen_started.map_or(0.0, |t| t.elapsed().as_secs_f64());
        let generated = session.text.len() - session.prepared.tokens.len();
        let ended = session.ended_im_end || session.ended_eos;
        let done = ended || session.stopped || generated < session.max_new;
        let finish = if !done {
            Finish::Length
        } else if !session.tool_calls.is_empty() {
            Finish::ToolCalls
        } else {
            Finish::Stop
        };
        let usage = Usage {
            prompt_tokens: session.prepared.tokens.len(),
            completion_tokens: generated,
            reasoning_tokens: session.reader.reasoning_tokens(),
            reused_tokens: session.reused,
            sweeps: session.sweeps,
            guessed: session.guessed,
            guessed_right: session.guessed_right,
            prompt_seconds: session.prompt_seconds,
            generation_seconds,
        };
        let id = session.id;
        let fed_len = self.model.slot_next_position(slot).unwrap_or(0);
        let markers = self.markers;
        if session.ended_im_end && !session.stopped {
            if self.cache.budget_bytes() > 0 {
                let held = session.text[..fed_len].to_vec();
                let served = Qwen4Served {
                    messages: session.request.messages,
                    tools: session.request.tools,
                    effort: session.effort,
                    text: session.text,
                    media: session.prepared.media.clone(),
                    content: session.content,
                    reasoning: session.reasoning,
                    tool_calls: session.tool_calls,
                };
                self.set_slot_idle(slot, held, session.prepared.media, Some(served));
            } else {
                self.reset_slot_live(slot);
            }
        } else if !session.ended_eos && self.cache.budget_bytes() > 0 && fed_len > 0 && fed_len <= session.text.len() {
            let held = session.text[..fed_len].to_vec();
            let served = if finish == Finish::Length && !session.stopped {
                let mut closed = session.text;
                if session.reader.in_thinking() {
                    if let Some(close) = markers.think_close {
                        closed.push(close);
                    }
                }
                if let Some(im_end) = markers.im_end {
                    closed.push(im_end);
                }
                Some(Qwen4Served {
                    messages: session.request.messages,
                    tools: session.request.tools,
                    effort: session.effort,
                    text: closed,
                    media: session.prepared.media.clone(),
                    content: session.content,
                    reasoning: session.reasoning,
                    tool_calls: session.tool_calls,
                })
            } else {
                None
            };
            self.set_slot_idle(slot, held, session.prepared.media, served);
        } else {
            self.reset_slot_live(slot);
        }
        events.push(SessionEvent::Finished { id, finish, usage });
    }

    fn fail_session(&mut self, slot: usize, err: ModelError, events: &mut Vec<SessionEvent>) {
        let prev = std::mem::replace(&mut self.slots[slot], SlotState::Empty);
        let _ = self.model.reset_slot(slot);
        if let SlotState::Active(session) = prev {
            events.push(SessionEvent::Failed { id: session.id, error: refused(err) });
        }
    }

    /// Samples the first generated token on `slot` immediately after prefill finishes.
    fn finish_prefill_slot(&mut self, slot: usize, events: &mut Vec<SessionEvent>) {
        let eos_id = self.model.config().eos_token_id;
        let markers = self.markers;
        let sampled = {
            let SlotState::Active(session) = &mut self.slots[slot] else {
                return;
            };
            session.prompt_seconds = session.prefill_started.elapsed().as_secs_f64();
            session.gen_started = Some(Instant::now());
            self.model.sample_next_slot(slot, &mut session.sampler)
        };
        let first_tok = match sampled {
            Ok(tok) => tok,
            Err(e) => {
                self.fail_session(slot, e, events);
                return;
            }
        };
        let go_on = {
            let SlotState::Active(session) = &mut self.slots[slot] else {
                return;
            };
            let go = Self::on_session_token(session, first_tok, markers, eos_id, events);
            if go {
                session.phase = SessionPhase::Decoding { pending_token: first_tok };
            }
            go
        };
        if !go_on {
            match self.handle_thinking_budget(slot, events) {
                Ok(true) => {}
                Ok(false) => self.finalize_session(slot, events),
                Err(e) => self.fail_session(slot, e, events),
            }
        }
    }
}

impl<O: Qwen4Ops> Engine for Qwen4Engine<'_, '_, O> {
    fn name(&self) -> &str {
        &self.options.name
    }

    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            id: self.options.name.clone(),
            context_length: self.model.capacity(),
            capabilities: ModelCapabilities {
                tools: true,
                vision: self.vision.is_some(),
                video: self.vision.is_some() && self.video_prep.is_some(),
                reasoning: true,
            },
        }
    }

    fn chat(
        &mut self,
        request: &ChatRequest,
        sink: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<(Finish, Usage), EngineError> {
        self.chat_with_progress(request, &mut || true, sink)
    }

    fn chat_with_progress(
        &mut self,
        request: &ChatRequest,
        on_progress: &mut dyn FnMut() -> bool,
        sink: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<(Finish, Usage), EngineError> {
        self.requests += 1;
        let effort = qwen4_effort(request.effort.unwrap_or(self.options.effort));
        let prepared = self.prepare_prompt(request, effort)?;
        let tokens = &prepared.tokens;
        let capacity = self.model.capacity();
        if tokens.len() >= capacity {
            return Err(EngineError::ContextLengthExceeded(format!(
                "the conversation is {} tokens long, and the context holds {capacity}",
                tokens.len()
            )));
        }
        let room = capacity - tokens.len();
        let max_new = request.max_tokens.unwrap_or(room).min(room);
        if max_new == 0 {
            return Err(EngineError::Refused("no new tokens were asked for".into()));
        }

        let started = Instant::now();
        let feed = self.feed(&prepared, on_progress).map_err(refused)?;
        let prompt_seconds = started.elapsed().as_secs_f64();
        if feed.cancelled {
            if feed.fed > feed.reused {
                let fed_media: Vec<MediaKey> = prepared.media.iter().copied().filter(|m| m.end <= feed.fed).collect();
                let _ = self.save_snapshot(tokens[..feed.fed].to_vec(), fed_media, None);
            }
            if feed.fed > 0 || feed.reused > 0 {
                self.reset_live();
            }
            let usage = Usage {
                prompt_tokens: tokens.len(),
                completion_tokens: 0,
                reused_tokens: feed.reused,
                prompt_seconds,
                ..Usage::default()
            };
            return Ok((Finish::Stop, usage));
        }
        let reused = feed.reused;

        let mut sampler = Sampler::new(Sampling {
            temperature: request.temperature.unwrap_or(self.options.temperature),
            top_p: request.top_p.unwrap_or(self.options.top_p),
            top_k: request.top_k.unwrap_or(self.options.top_k),
            presence_penalty: request.presence_penalty.unwrap_or(self.options.presence_penalty),
            seed: request.seed.unwrap_or_else(|| {
                let nanos = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_nanos() as u64);
                nanos ^ self.requests.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            }),
        })
        .with_min_p(request.min_p.unwrap_or(self.options.min_p));
        if effort != Qwen4Effort::Off {
            // Reset presence_penalty when `</think>` closes so words discussed during
            // reasoning never penalize tool names, JSON keys or final answer tokens.
            sampler.reset_seen_on(self.markers.think_close);
        }

        let call_prefix = format!("call_{}", self.requests);
        let mut reader = Qwen4ReplyReader::with_tools(
            self.tokenizer,
            self.markers,
            effort != Qwen4Effort::Off,
            &request.tools,
            call_prefix,
        );
        let mut stops = StopFilter::new(&request.stop);
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut tool_calls = Vec::new();
        let mut stopped = false;
        let mut disconnected = false;
        let mut pass_on = |delta: Delta,
                           content: &mut String,
                           reasoning: &mut String,
                           tool_calls: &mut Vec<ToolCall>,
                           stopped: &mut bool,
                           disconnected: &mut bool| {
            match delta {
                Delta::Content(text) => {
                    let (text, hit) = stops.push(&text);
                    *stopped |= hit;
                    content.push_str(&text);
                    if !text.is_empty() && !sink(Delta::Content(text)) {
                        *disconnected = true;
                        return false;
                    }
                    !hit
                }
                Delta::Reasoning(text) => {
                    reasoning.push_str(&text);
                    if !sink(Delta::Reasoning(text)) {
                        *disconnected = true;
                        return false;
                    }
                    true
                }
                Delta::ToolCall { index, call } => {
                    let rest = stops.finish();
                    if !rest.is_empty() {
                        content.push_str(&rest);
                        if !sink(Delta::Content(rest)) {
                            *disconnected = true;
                            return false;
                        }
                    }
                    tool_calls.push(call.clone());
                    if !sink(Delta::ToolCall { index, call }) {
                        *disconnected = true;
                        return false;
                    }
                    true
                }
            }
        };

        let mut text = tokens.clone();
        let mut ended_im_end = false;
        let mut ended_eos = false;
        let mut hit_thinking_budget = false;
        let thinking_budget = request.thinking_budget.unwrap_or(self.options.thinking_budget);
        let eos_id = self.model.config().eos_token_id;
        let guesses = if self.model.dflash_active() || self.model.mtp_active() { self.options.guesses } else { 0 };
        let markers = self.markers;
        let started = Instant::now();
        let mut stats =
            match self.model.continue_drafted_sampled(&mut text, max_new, eos_id, guesses, &mut sampler, &mut |next| {
                if Some(next) == markers.im_end {
                    ended_im_end = true;
                    return false;
                }
                if next == eos_id || Some(next) == markers.end_of_text {
                    ended_eos = true;
                    return false;
                }
                if let Some(delta) = reader.push(next) {
                    if !pass_on(delta, &mut content, &mut reasoning, &mut tool_calls, &mut stopped, &mut disconnected) {
                        return false;
                    }
                }
                if thinking_budget > 0 && reader.in_thinking() && reader.reasoning_tokens() >= thinking_budget {
                    hit_thinking_budget = true;
                    return false;
                }
                true
            }) {
                Ok(stats) => stats,
                Err(e) => {
                    self.reset_live();
                    return Err(refused(e));
                }
            };
        if hit_thinking_budget && !stopped && !disconnected && !ended_im_end && !ended_eos {
            let remaining = max_new.saturating_sub(text.len() - tokens.len());
            if let (Some(close_id), true) = (markers.think_close, remaining >= 1) {
                if let Some(delta) = reader.push(close_id) {
                    pass_on(delta, &mut content, &mut reasoning, &mut tool_calls, &mut stopped, &mut disconnected);
                }
                if !stopped && !disconnected {
                    let last_tok = *text.last().expect("thinking budget fired after at least one token");
                    let fed_pos = self.model.next_position();
                    if let Err(e) = self.model.feed(&[last_tok, close_id], fed_pos) {
                        self.reset_live();
                        return Err(refused(e));
                    }
                    text.push(close_id);
                    sampler.clear_seen();
                    if remaining > 1 {
                        match self.model.continue_drafted_sampled(
                            &mut text,
                            remaining - 1,
                            eos_id,
                            guesses,
                            &mut sampler,
                            &mut |next| {
                                if Some(next) == markers.im_end {
                                    ended_im_end = true;
                                    return false;
                                }
                                if next == eos_id || Some(next) == markers.end_of_text {
                                    ended_eos = true;
                                    return false;
                                }
                                if let Some(delta) = reader.push(next) {
                                    if !pass_on(
                                        delta,
                                        &mut content,
                                        &mut reasoning,
                                        &mut tool_calls,
                                        &mut stopped,
                                        &mut disconnected,
                                    ) {
                                        return false;
                                    }
                                }
                                true
                            },
                        ) {
                            Ok(more) => {
                                stats.sweeps += more.sweeps;
                                stats.drafted += more.drafted;
                                stats.accepted += more.accepted;
                            }
                            Err(e) => {
                                self.reset_live();
                                return Err(refused(e));
                            }
                        }
                    }
                }
            }
        }
        let generation_seconds = started.elapsed().as_secs_f64();
        let generated = text.len() - tokens.len();

        if !stopped && !disconnected {
            if let Some(delta) = reader.finish() {
                pass_on(delta, &mut content, &mut reasoning, &mut tool_calls, &mut stopped, &mut disconnected);
            }
            if !stopped && !disconnected {
                let rest = stops.finish();
                if !rest.is_empty() {
                    content.push_str(&rest);
                    if !sink(Delta::Content(rest)) {
                        disconnected = true;
                    }
                }
            }
        }

        let ended = ended_im_end || ended_eos;
        let done = ended || stopped || disconnected || generated < max_new;
        let finish = if !done {
            Finish::Length
        } else if !tool_calls.is_empty() {
            Finish::ToolCalls
        } else {
            Finish::Stop
        };
        let fed_len = self.model.next_position();
        if ended_im_end && !stopped && !disconnected {
            if self.cache.budget_bytes() > 0 {
                // The model has been fed everything except the terminating `<|im_end|>` token.
                // Keep it live on the device for zero-copy continuation; flush to host RAM only
                // if a different conversation arrives.
                let held = text[..fed_len].to_vec();
                let served = Qwen4Served {
                    messages: request.messages.clone(),
                    tools: request.tools.clone(),
                    effort,
                    text,
                    media: prepared.media.clone(),
                    content,
                    reasoning,
                    tool_calls,
                };
                self.set_slot_idle(0, held, prepared.media, Some(served));
            } else {
                self.reset_live();
            }
        } else if !disconnected && !ended_eos && self.cache.budget_bytes() > 0 && fed_len > 0 && fed_len <= text.len() {
            // Length cutoff or stop-string cut: keep the fed prefix live on the device so the
            // next turn continues in place instead of cold-prefilling the entire conversation.
            let held = text[..fed_len].to_vec();
            let served = if finish == Finish::Length && !stopped {
                let mut closed = text;
                if reader.in_thinking() {
                    if let Some(close) = markers.think_close {
                        closed.push(close);
                    }
                }
                if let Some(im_end) = markers.im_end {
                    closed.push(im_end);
                }
                Some(Qwen4Served {
                    messages: request.messages.clone(),
                    tools: request.tools.clone(),
                    effort,
                    text: closed,
                    media: prepared.media.clone(),
                    content,
                    reasoning,
                    tool_calls,
                })
            } else {
                None
            };
            self.set_slot_idle(0, held, prepared.media, served);
        } else {
            // If the client disconnected before any generated token was fed back into the
            // model, preserve the prefilled prompt snapshot so an immediate retry reuses it.
            if disconnected && fed_len == tokens.len() && tokens.len() > reused {
                let _ = self.save_snapshot(tokens.clone(), prepared.media, None);
            }
            self.reset_live();
        }
        let usage = Usage {
            prompt_tokens: tokens.len(),
            completion_tokens: generated,
            reasoning_tokens: reader.reasoning_tokens(),
            reused_tokens: reused,
            sweeps: stats.sweeps,
            guessed: stats.drafted,
            guessed_right: stats.accepted,
            prompt_seconds,
            generation_seconds,
        };
        Ok((finish, usage))
    }

    fn max_batch(&self) -> usize {
        self.model.slot_count()
    }

    fn admit(&mut self, request: ChatRequest) -> Result<SessionId, EngineError> {
        self.requests += 1;
        let id = SessionId(self.requests);
        let effort = qwen4_effort(request.effort.unwrap_or(self.options.effort));
        let prepared = self.prepare_prompt(&request, effort)?;
        let capacity = self.model.capacity();
        if prepared.tokens.len() >= capacity {
            return Err(EngineError::ContextLengthExceeded(format!(
                "the conversation is {} tokens long, and the context holds {capacity}",
                prepared.tokens.len()
            )));
        }
        let room = capacity - prepared.tokens.len();
        let max_new = request.max_tokens.unwrap_or(room).min(room);
        if max_new == 0 {
            return Err(EngineError::Refused("no new tokens were asked for".into()));
        }
        let active_count = self.slots.iter().filter(|s| matches!(s, SlotState::Active(_))).count();
        if active_count >= self.slots.len() {
            return Err(EngineError::Refused("all batch slots are busy".into()));
        }

        // Entering multi-session concurrency disables slot 0 speculation so slot 0 can join
        // `decode_slots_advance` immediately without invalidating its main-model state.
        if active_count >= 1 {
            let _ = self.model.set_mtp_active(false);
            let _ = self.model.set_dflash_active(false);
        }

        let want_solo_spec = active_count == 0 && self.options.guesses > 0;
        let has_drafter = self.model.has_dflash() || self.model.has_mtp();

        let tokens = &prepared.tokens;
        let best_live = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(slot, st)| match st {
                SlotState::Idle(l)
                    if !l.tokens.is_empty()
                        && tokens.len() >= l.tokens.len()
                        && tokens.starts_with(&l.tokens)
                        && media_prefix_matches(l.tokens.len(), &l.media, &prepared.media)
                        && self.model.slot_next_position(slot).ok() == Some(l.tokens.len()) =>
                {
                    Some((slot, l.tokens.len(), l.idle_seq))
                }
                _ => None,
            })
            .max_by_key(|&(slot, len, seq)| (len, usize::from(want_solo_spec && has_drafter && slot == 0), seq))
            .map(|(slot, len, _)| (slot, len));
        let cache_hit = self.cache.find_best(|entry| {
            !entry.tokens.is_empty()
                && tokens.len() >= entry.tokens.len()
                && tokens.starts_with(&entry.tokens)
                && media_prefix_matches(entry.tokens.len(), &entry.media, &prepared.media)
                && entry.state.snapshot.position() == entry.tokens.len()
        });
        let cache_len = cache_hit.map_or(0, |idx| self.cache.get(idx).expect("index from find_best").tokens.len());

        let (slot, reused) = if let Some((s, live_len)) = best_live.filter(|&(_, len)| len >= cache_len) {
            let prev = std::mem::replace(&mut self.slots[s], SlotState::Empty);
            if let SlotState::Idle(live) = prev {
                if s == 0 {
                    if want_solo_spec && live.dflash_synced && self.model.has_dflash() {
                        let _ = self.model.set_dflash_active(true);
                    } else {
                        let _ = self.model.set_dflash_active(false);
                    }
                    if want_solo_spec && !self.model.dflash_active() && live.mtp_synced && self.model.has_mtp() {
                        let _ = self.model.set_mtp_active(true);
                    } else {
                        let _ = self.model.set_mtp_active(false);
                    }
                }
            }
            self.live_slot_hits += 1;
            (s, live_len)
        } else {
            // Choose a free slot: prefer slot 0 when running solo with a drafter so solo
            // throughput keeps full DFlash2/MTP speed; otherwise prefer an Empty slot, then
            // the least recently used Idle slot.
            let s = if want_solo_spec && has_drafter && !matches!(self.slots[0], SlotState::Active(_)) {
                0
            } else if let Some(empty) = self.slots.iter().position(|st| matches!(st, SlotState::Empty)) {
                empty
            } else {
                self.slots
                    .iter()
                    .enumerate()
                    .filter_map(|(i, st)| match st {
                        SlotState::Idle(l) => Some((i, l.idle_seq)),
                        _ => None,
                    })
                    .min_by_key(|&(_, seq)| seq)
                    .map(|(i, _)| i)
                    .expect("checked active_count < slots.len()")
            };
            if let Some(idx) = cache_hit {
                let entry = self.cache.remove(idx);
                self.flush_slot(s);
                let reused = entry.tokens.len();
                if s == 0 {
                    let _ = self.model.reset_slot(0);
                    if want_solo_spec && self.model.has_dflash() && entry.state.snapshot.has_dflash() {
                        let _ = self.model.set_dflash_active(true);
                    } else if want_solo_spec
                        && self.model.has_mtp()
                        && !self.model.has_dflash()
                        && entry.state.snapshot.has_mtp()
                    {
                        let _ = self.model.set_mtp_active(true);
                    } else {
                        let _ = self.model.set_dflash_active(false);
                        let _ = self.model.set_mtp_active(false);
                    }
                }
                if let Err(e) = self.model.restore_slot(s, &entry.state.snapshot) {
                    let _ = self.model.reset_slot(s);
                    return Err(refused(e));
                }
                self.host_cache_restores += 1;
                if self.cache.used_bytes().saturating_add(entry.bytes) <= self.cache.budget_bytes() {
                    self.cache.insert_with_media(entry.tokens, entry.media, entry.state, entry.bytes);
                }
                (s, reused)
            } else {
                self.flush_slot(s);
                self.model.reset_slot(s).map_err(refused)?;
                if s == 0 {
                    if want_solo_spec && self.model.has_dflash() {
                        let _ = self.model.set_dflash_active(true);
                    } else if want_solo_spec && self.model.has_mtp() {
                        let _ = self.model.set_mtp_active(true);
                    } else {
                        let _ = self.model.set_dflash_active(false);
                        let _ = self.model.set_mtp_active(false);
                    }
                }
                (s, 0)
            }
        };

        let mut sampler = Sampler::new(Sampling {
            temperature: request.temperature.unwrap_or(self.options.temperature),
            top_p: request.top_p.unwrap_or(self.options.top_p),
            top_k: request.top_k.unwrap_or(self.options.top_k),
            presence_penalty: request.presence_penalty.unwrap_or(self.options.presence_penalty),
            seed: request.seed.unwrap_or_else(|| {
                let nanos = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_nanos() as u64);
                nanos ^ id.0.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            }),
        })
        .with_min_p(request.min_p.unwrap_or(self.options.min_p));
        if effort != Qwen4Effort::Off {
            sampler.reset_seen_on(self.markers.think_close);
        }
        let reader = Qwen4ReplyReader::with_owned_tools(
            self.tokenizer,
            self.markers,
            effort != Qwen4Effort::Off,
            request.tools.clone(),
            format!("call_{}", id.0),
        );
        let stops = StopFilter::new(&request.stop);
        let thinking_budget = request.thinking_budget.unwrap_or(self.options.thinking_budget);
        let text = prepared.tokens.clone();
        self.slots[slot] = SlotState::Active(Box::new(ActiveSession {
            id,
            request,
            effort,
            prepared,
            reused,
            max_new,
            thinking_budget,
            sampler,
            reader,
            stops,
            text,
            content: String::new(),
            reasoning: String::new(),
            tool_calls: Vec::new(),
            stopped: false,
            ended_im_end: false,
            ended_eos: false,
            hit_thinking_budget: false,
            thinking_closed_forced: false,
            prompt_seconds: 0.0,
            prefill_started: Instant::now(),
            gen_started: None,
            sweeps: 0,
            guessed: 0,
            guessed_right: 0,
            phase: SessionPhase::Prefill { pos: reused },
        }));
        Ok(id)
    }

    fn step_batch(&mut self) -> Vec<SessionEvent> {
        let mut events = Vec::new();
        let n_slots = self.slots.len();
        let mut prefill_slots = Vec::new();
        let mut decode_slots: Vec<(usize, u32)> = Vec::new();
        for (slot, st) in self.slots.iter().enumerate() {
            if let SlotState::Active(s) = st {
                match s.phase {
                    SessionPhase::Prefill { .. } => prefill_slots.push(slot),
                    SessionPhase::Decoding { pending_token } => decode_slots.push((slot, pending_token)),
                }
            }
        }
        if prefill_slots.is_empty() && decode_slots.is_empty() {
            self.decode_steps_until_prefill = 0;
            return events;
        }
        let has_decoders = !decode_slots.is_empty();
        // A prefill session with a 100% prefix hit needs zero prefill compute, so promote it
        // straight into decoding without waiting for the decode-budget countdown.
        let ready_prefill_slot = prefill_slots.iter().copied().find(|&s| {
            matches!(
                &self.slots[s],
                SlotState::Active(sess)
                    if matches!(sess.phase, SessionPhase::Prefill { pos } if pos >= sess.prepared.tokens.len())
            )
        });
        let do_prefill = match (!prefill_slots.is_empty(), has_decoders) {
            (true, false) => true,
            (false, true) => {
                self.decode_steps_until_prefill = 0;
                false
            }
            (true, true) => {
                if ready_prefill_slot.is_some() || self.decode_steps_until_prefill == 0 {
                    true
                } else {
                    self.decode_steps_until_prefill -= 1;
                    false
                }
            }
            (false, false) => unreachable!(),
        };

        if do_prefill {
            // Promote a 100% cache-hit slot first; otherwise pick the next prefilling slot
            // round-robin starting at `prefill_cursor`.
            let slot = if let Some(s) = ready_prefill_slot {
                s
            } else {
                let s = (0..n_slots)
                    .map(|off| (self.prefill_cursor + off) % n_slots)
                    .find(|s| prefill_slots.contains(s))
                    .expect("prefill_slots non-empty");
                self.prefill_cursor = (s + 1) % n_slots;
                s
            };

            let batch_limit = effective_prefill_chunk(self.options.prompt_batch, has_decoders);
            let done_prefill = {
                let SlotState::Active(session) = &mut self.slots[slot] else {
                    return events;
                };
                let SessionPhase::Prefill { pos } = session.phase else {
                    return events;
                };
                if pos >= session.prepared.tokens.len() {
                    Ok((true, false))
                } else {
                    match Self::feed_prompt_chunk(
                        &mut self.model,
                        self.vision.as_deref(),
                        slot,
                        &session.prepared,
                        pos,
                        batch_limit,
                    ) {
                        Ok(chunk_end) => {
                            session.phase = SessionPhase::Prefill { pos: chunk_end };
                            Ok((chunk_end >= session.prepared.tokens.len(), chunk_end > pos))
                        }
                        Err(e) => Err(e),
                    }
                }
            };
            match done_prefill {
                Ok((done, fed_any)) => {
                    if fed_any {
                        self.prefill_steps += 1;
                        self.decode_steps_until_prefill = DECODE_STEPS_PER_PREFILL_CHUNK;
                    }
                    if done {
                        self.finish_prefill_slot(slot, &mut events);
                    }
                }
                Err(e) => self.fail_session(slot, e, &mut events),
            }
            return events;
        }

        self.decode_steps += 1;

        // Decode step. When only slot 0 is active (no other prefilling or decoding sessions)
        // and a drafter is active, run one speculative sweep to keep full solo throughput.
        let total_active = prefill_slots.len() + decode_slots.len();
        let eos_id = self.model.config().eos_token_id;
        let markers = self.markers;
        if total_active == 1
            && decode_slots.len() == 1
            && decode_slots[0].0 == 0
            && self.options.guesses > 0
            && (self.model.dflash_active() || self.model.mtp_active())
        {
            let (slot, pending) = decode_slots[0];
            let guesses = self.options.guesses;
            let step_res = {
                let SlotState::Active(session) = &mut self.slots[slot] else {
                    return events;
                };
                let remaining = session.max_new.saturating_sub(session.text.len() - session.prepared.tokens.len());
                if remaining == 0 {
                    Ok(None)
                } else {
                    let s = &mut **session;
                    let prompt_len = s.prepared.tokens.len();
                    let id = s.id;
                    let max_new = s.max_new;
                    let thinking_budget = s.thinking_budget;
                    let mut go_on = true;
                    let res =
                        self.model.step_drafted_sweep_slot0(pending, remaining, guesses, &mut s.sampler, &mut |tok| {
                            go_on = Self::on_token_parts(
                                id,
                                prompt_len,
                                max_new,
                                thinking_budget,
                                &mut s.reader,
                                &mut s.stops,
                                &mut s.text,
                                &mut s.content,
                                &mut s.reasoning,
                                &mut s.tool_calls,
                                &mut s.stopped,
                                &mut s.ended_im_end,
                                &mut s.ended_eos,
                                &mut s.hit_thinking_budget,
                                tok,
                                markers,
                                eos_id,
                                &mut events,
                            );
                            go_on
                        });
                    res.map(|step| Some((step, go_on)))
                }
            };
            match step_res {
                Ok(Some((step, go_on))) => {
                    if let SlotState::Active(session) = &mut self.slots[slot] {
                        session.sweeps += step.stats.sweeps;
                        session.guessed += step.stats.drafted;
                        session.guessed_right += step.stats.accepted;
                        if go_on {
                            if let Some(&last_tok) = step.tokens.last() {
                                session.phase = SessionPhase::Decoding { pending_token: last_tok };
                            }
                            return events;
                        }
                    }
                    match self.handle_thinking_budget(slot, &mut events) {
                        Ok(true) => {}
                        Ok(false) => self.finalize_session(slot, &mut events),
                        Err(e) => self.fail_session(slot, e, &mut events),
                    }
                }
                Ok(None) => self.finalize_session(slot, &mut events),
                Err(e) => self.fail_session(slot, e, &mut events),
            }
            return events;
        }

        // Batched non-speculative decode across all active decoding slots.
        if decode_slots.len() > 1 {
            let _ = self.model.set_mtp_active(false);
            let _ = self.model.set_dflash_active(false);
        }
        if let Err(e) = self.model.decode_slots_advance(&decode_slots) {
            for (slot, _) in decode_slots {
                self.fail_session(slot, ModelError::Device(e.to_string()), &mut events);
            }
            return events;
        }
        let sampled_tokens = {
            let mut rest = self.slots.as_mut_slice();
            let mut base = 0usize;
            let mut targets: Vec<(usize, &mut Sampler)> = Vec::with_capacity(decode_slots.len());
            for &(slot, _) in &decode_slots {
                let rel = slot - base;
                let (_, tail) = rest.split_at_mut(rel);
                let (head, after) = tail.split_first_mut().expect("ascending unique slot index");
                rest = after;
                base = slot + 1;
                if let SlotState::Active(session) = head {
                    session.sweeps += 1;
                    targets.push((slot, &mut session.sampler));
                }
            }
            self.model.sample_slots(&mut targets)
        };
        let next_tokens = match sampled_tokens {
            Ok(toks) => toks,
            Err(e) => {
                for (slot, _) in decode_slots {
                    self.fail_session(slot, ModelError::Device(e.to_string()), &mut events);
                }
                return events;
            }
        };
        for ((slot, _), next_tok) in decode_slots.into_iter().zip(next_tokens) {
            let go_on = {
                let SlotState::Active(session) = &mut self.slots[slot] else {
                    continue;
                };
                let go = Self::on_session_token(session, next_tok, markers, eos_id, &mut events);
                if go {
                    session.phase = SessionPhase::Decoding { pending_token: next_tok };
                }
                go
            };
            if !go_on {
                match self.handle_thinking_budget(slot, &mut events) {
                    Ok(true) => {}
                    Ok(false) => self.finalize_session(slot, &mut events),
                    Err(e) => self.fail_session(slot, e, &mut events),
                }
            }
        }
        events
    }

    fn cancel_session(&mut self, id: SessionId) -> Option<Usage> {
        let slot = self.slots.iter().position(|st| matches!(st, SlotState::Active(s) if s.id == id))?;
        let prev = std::mem::replace(&mut self.slots[slot], SlotState::Empty);
        let SlotState::Active(session) = prev else {
            return None;
        };
        let fed_len = self.model.slot_next_position(slot).unwrap_or(0);
        let mut kept_live = false;
        if self.cache.budget_bytes() > 0 {
            match session.phase {
                SessionPhase::Prefill { pos } if pos > session.reused && fed_len == pos => {
                    let fed_media: Vec<MediaKey> =
                        session.prepared.media.iter().copied().filter(|m| m.end <= pos).collect();
                    self.set_slot_idle(slot, session.prepared.tokens[..pos].to_vec(), fed_media, None);
                    kept_live = true;
                }
                SessionPhase::Decoding { .. }
                    if fed_len == session.prepared.tokens.len() && session.prepared.tokens.len() > session.reused =>
                {
                    self.set_slot_idle(slot, session.prepared.tokens.clone(), session.prepared.media, None);
                    kept_live = true;
                }
                _ => {}
            }
        }
        if !kept_live {
            let _ = self.model.reset_slot(slot);
        }
        let generated = session.text.len() - session.prepared.tokens.len();
        let prompt_seconds = match session.phase {
            SessionPhase::Prefill { .. } => session.prefill_started.elapsed().as_secs_f64(),
            SessionPhase::Decoding { .. } => session.prompt_seconds,
        };
        let generation_seconds = session.gen_started.map_or(0.0, |t| t.elapsed().as_secs_f64());
        Some(Usage {
            prompt_tokens: session.prepared.tokens.len(),
            completion_tokens: generated,
            reasoning_tokens: session.reader.reasoning_tokens(),
            reused_tokens: session.reused,
            sweeps: session.sweeps,
            guessed: session.guessed,
            guessed_right: session.guessed_right,
            prompt_seconds,
            generation_seconds,
        })
    }
}

struct DeepseekV41Served {
    messages: Vec<Message>,
    tools: Vec<Tool>,
    effort: DeepseekV41Effort,
    text: Vec<u32>,
    media: Vec<MediaKey>,
    content: String,
    reasoning: String,
    tool_calls: Vec<ToolCall>,
}

struct DeepseekV41Live {
    tokens: Vec<u32>,
    media: Vec<MediaKey>,
    served: Option<DeepseekV41Served>,
}

struct DeepseekV41Cached {
    snapshot: DeepseekV41Snapshot,
    served: Option<DeepseekV41Served>,
}

/// Upper bound on rank-0 host memory used to cache BF16-packed DeepSeek-V4.1 image
/// embeddings across prefix misses (256 MiB holds ~25 full-resolution 1,024-token images).
const MAX_IMAGE_EMBED_CACHE_BYTES: usize = 256 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ImageEmbedKey {
    sha256: [u8; 32],
    max_image_tokens: usize,
    min_pixels: usize,
    patch_size: usize,
    downsample_ratio: usize,
    max_wh_ratio: Option<usize>,
}

impl ImageEmbedKey {
    fn new(sha256: [u8; 32], cfg: &DeepseekV41VisionConfig) -> Self {
        Self {
            sha256,
            max_image_tokens: cfg.max_image_tokens,
            min_pixels: cfg.min_pixels,
            patch_size: cfg.patch_size,
            downsample_ratio: cfg.downsample_ratio,
            max_wh_ratio: cfg.max_wh_ratio,
        }
    }
}

struct ImageEmbedEntry {
    key: ImageEmbedKey,
    num_tokens: usize,
    embeds_bf16: Vec<u16>,
    bytes: usize,
}

/// Bounded host-memory LRU cache of BF16-packed ViT + Aligner image spans keyed by raw-image
/// SHA-256 and preprocessing parameters. Avoids re-decoding and re-encoding historical images
/// whenever a text prefix diverges (for example, Build <-> Plan mode switches).
struct ImageEmbedCache {
    budget: usize,
    used: usize,
    entries: Vec<ImageEmbedEntry>,
}

impl ImageEmbedCache {
    fn new(budget: usize) -> Self {
        Self { budget, used: 0, entries: Vec::new() }
    }

    fn get_num_tokens(&self, key: &ImageEmbedKey) -> Option<usize> {
        self.entries.iter().find(|e| &e.key == key).map(|e| e.num_tokens)
    }

    fn get_f32(&mut self, key: &ImageEmbedKey) -> Option<Vec<f32>> {
        let pos = self.entries.iter().position(|e| &e.key == key)?;
        let last = self.entries.len() - 1;
        if pos != last {
            let entry = self.entries.remove(pos);
            self.entries.push(entry);
        }
        let bf16 = &self.entries.last().expect("non-empty").embeds_bf16;
        Some(bf16.iter().map(|&b| bf16_to_f32(b)).collect())
    }

    fn insert(&mut self, key: ImageEmbedKey, num_tokens: usize, embeds_f32: &[f32]) {
        if self.budget == 0 || embeds_f32.is_empty() {
            return;
        }
        let bytes = embeds_f32.len() * std::mem::size_of::<u16>();
        if bytes > self.budget {
            return;
        }
        let mut evicted_any = false;
        if let Some(pos) = self.entries.iter().position(|e| e.key == key) {
            let old = self.entries.remove(pos);
            self.used = self.used.saturating_sub(old.bytes);
            evicted_any = true;
        }
        while self.used.saturating_add(bytes) > self.budget && !self.entries.is_empty() {
            let old = self.entries.remove(0);
            self.used = self.used.saturating_sub(old.bytes);
            evicted_any = true;
        }
        if evicted_any {
            trim_host_heap();
        }
        let embeds_bf16: Vec<u16> = embeds_f32.iter().map(|&v| f32_to_bf16_rne(v)).collect();
        self.used += bytes;
        self.entries.push(ImageEmbedEntry { key, num_tokens, embeds_bf16, bytes });
    }
}

enum DeepseekPreparedImageSource {
    Patches { key: ImageEmbedKey, prep: DeepseekPreparedImage },
    Cached { key: ImageEmbedKey, raw_bytes: Vec<u8> },
}

struct DeepseekPreparedPrompt {
    tokens: Vec<u32>,
    media: Vec<MediaKey>,
    images: Vec<(MediaKey, DeepseekPreparedImageSource)>,
}

/// A DeepSeek-V4.1-Flash model answering chat requests, with prefix caching over the
/// sliding-window KV, compressed KV, indexer key cache, compressor partial groups, and
/// Engram token history.
pub struct DeepseekV41Engine<'t, M: DeepseekV41Model> {
    model: M,
    tokenizer: &'t Tokenizer,
    vision: Option<Box<dyn DeepseekV41VisionEncoder + 't>>,
    image_token_id: Option<u32>,
    vision_cfg: Option<DeepseekV41VisionConfig>,
    markers: DeepseekV41Markers,
    eos: u32,
    options: Options,
    live: Option<DeepseekV41Live>,
    cache: PrefixCache<DeepseekV41Cached>,
    image_cache: ImageEmbedCache,
    requests: u64,
}

impl<'t, M: DeepseekV41Model> DeepseekV41Engine<'t, M> {
    pub fn new(model: M, tokenizer: &'t Tokenizer, eos: u32, options: Options) -> Self {
        let markers = DeepseekV41Markers::of(tokenizer);
        let cache = PrefixCache::new(options.cache_bytes);
        let img_budget = (options.cache_bytes / 4).min(MAX_IMAGE_EMBED_CACHE_BYTES);
        Self {
            model,
            tokenizer,
            vision: None,
            image_token_id: None,
            vision_cfg: None,
            markers,
            eos,
            options,
            live: None,
            cache,
            image_cache: ImageEmbedCache::new(img_budget),
            requests: 0,
        }
    }

    /// Attaches a vision encoder and effective vision preprocessing configuration so the
    /// engine accepts inline `image_url` content parts in chat requests.
    pub fn with_vision(
        mut self,
        vision: Box<dyn DeepseekV41VisionEncoder + 't>,
        image_token_id: u32,
        vision_cfg: DeepseekV41VisionConfig,
    ) -> Self {
        self.vision = Some(vision);
        self.image_token_id = Some(image_token_id);
        self.vision_cfg = Some(vision_cfg);
        self
    }

    pub fn next_position(&self) -> usize {
        self.model.next_position()
    }

    pub fn cached_prefixes(&self) -> usize {
        self.cache.len()
    }

    fn matches_served(served: &DeepseekV41Served, request: &ChatRequest, effort: DeepseekV41Effort) -> bool {
        let n = served.messages.len();
        served.effort == effort
            && served.tools == request.tools
            && request.messages.len() > n
            && request.messages[..n] == served.messages[..]
            && request.messages[n].role == Role::Assistant
            && request.messages[n].content.trim() == served.content.trim()
            && request.messages[n].tool_calls == served.tool_calls
            && request.messages[n]
                .reasoning
                .as_deref()
                .filter(|r| !r.is_empty())
                .is_none_or(|r| r.trim() == served.reasoning.trim())
    }

    fn evict_entries(&mut self, evicted: Vec<crate::cache::CacheEntry<DeepseekV41Cached>>) {
        if evicted.is_empty() {
            return;
        }
        let ids: Vec<u64> = evicted.iter().map(|e| e.state.snapshot.id).collect();
        drop(evicted);
        trim_host_heap();
        for id in ids {
            let _ = self.model.evict_snapshot(id);
        }
    }

    fn save_snapshot(
        &mut self,
        tokens: Vec<u32>,
        media: Vec<MediaKey>,
        served: Option<DeepseekV41Served>,
        reserved_bytes: usize,
    ) {
        let budget = self.cache.budget_bytes();
        if budget == 0 || tokens.is_empty() {
            return;
        }
        let tok_bytes = tokens.len() * std::mem::size_of::<u32>();
        let est_snap = self.model.estimate_snapshot_bytes();
        let est_total = est_snap.saturating_add(tok_bytes);
        if est_total > budget {
            return;
        }
        if est_snap > 0 {
            let pre_evicted = self.cache.evict_to_fit(est_total, reserved_bytes);
            self.evict_entries(pre_evicted);
        }
        if let Ok(snapshot) = self.model.snapshot() {
            let snap_id = snapshot.id;
            let bytes = snapshot.byte_size() + tok_bytes;
            let (stored, evicted) =
                self.cache.insert_with_media_evicting(tokens, media, DeepseekV41Cached { snapshot, served }, bytes);
            if !stored {
                trim_host_heap();
                let _ = self.model.evict_snapshot(snap_id);
            }
            self.evict_entries(evicted);
        }
    }

    fn flush_live(&mut self, reserved_bytes: usize) {
        if let Some(live) = self.live.take() {
            if self.model.next_position() == live.tokens.len() {
                self.save_snapshot(live.tokens, live.media, live.served, reserved_bytes);
            }
        }
    }

    fn prepare_prompt(
        &self,
        request: &ChatRequest,
        effort: DeepseekV41Effort,
    ) -> Result<DeepseekPreparedPrompt, EngineError> {
        let has_media = request.messages.iter().any(Message::has_media);
        if has_media && (self.vision.is_none() || self.image_token_id.is_none() || self.vision_cfg.is_none()) {
            return Err(EngineError::Refused("this DeepSeek-V4.1 model has no vision encoder".into()));
        }

        let live_served =
            self.live.as_ref().and_then(|l| l.served.as_ref()).filter(|s| Self::matches_served(s, request, effort));
        let cache_served = self
            .cache
            .find_best(|entry| entry.state.served.as_ref().is_some_and(|s| Self::matches_served(s, request, effort)))
            .and_then(|idx| self.cache.get(idx))
            .and_then(|entry| entry.state.served.as_ref());

        let matched = match (live_served, cache_served) {
            (Some(l), Some(c)) if l.text.len() >= c.text.len() => Some(l),
            (Some(_), Some(c)) => Some(c),
            (Some(l), None) => Some(l),
            (None, Some(c)) => Some(c),
            (None, None) => None,
        };

        if let Some(served) = matched {
            let n = served.messages.len();
            let tail = &request.messages[n + 1..];
            let tail_has_media = tail.iter().any(Message::has_media);
            if !tail_has_media {
                let more = encode_deepseek_more_turns_after(self.tokenizer, tail, &served.tool_calls, effort)
                    .map_err(refused)?;
                let mut tokens = served.text.clone();
                tokens.extend(more);
                return Ok(DeepseekPreparedPrompt { tokens, media: served.media.clone(), images: Vec::new() });
            }
            let image_token_id = self.image_token_id.expect("checked vision above");
            let vis_cfg = self.vision_cfg.expect("checked vision above");
            let mut decoded_images: Vec<DeepseekPreparedImageSource> = Vec::new();
            let encoded = encode_deepseek_more_turns_after_multimodal(
                self.tokenizer,
                image_token_id,
                tail,
                &served.tool_calls,
                effort,
                served.text.len(),
                |bytes, sha| {
                    let key = ImageEmbedKey::new(sha, &vis_cfg);
                    if let Some(count) = self.image_cache.get_num_tokens(&key) {
                        decoded_images.push(DeepseekPreparedImageSource::Cached { key, raw_bytes: bytes.to_vec() });
                        return Ok(count);
                    }
                    let prep = preprocess_deepseek_image_bytes(bytes, &vis_cfg)?;
                    let count = prep.plan.num_image_tokens();
                    decoded_images.push(DeepseekPreparedImageSource::Patches { key, prep });
                    Ok(count)
                },
            )
            .map_err(refused)?;
            let mut tokens = served.text.clone();
            tokens.extend(encoded.tokens);
            let mut media = served.media.clone();
            let mut images = Vec::with_capacity(decoded_images.len());
            for (span, src) in encoded.image_spans.into_iter().zip(decoded_images) {
                let key = MediaKey { start: span.start, end: span.end, sha256: span.sha256 };
                media.push(key);
                images.push((key, src));
            }
            media.sort_by_key(|k| k.start);
            return Ok(DeepseekPreparedPrompt { tokens, media, images });
        }

        if !has_media {
            let tokens =
                encode_deepseek_chat(self.tokenizer, &request.messages, &request.tools, effort).map_err(refused)?;
            return Ok(DeepseekPreparedPrompt { tokens, media: Vec::new(), images: Vec::new() });
        }

        let image_token_id = self.image_token_id.expect("checked vision above");
        let vis_cfg = self.vision_cfg.expect("checked vision above");
        let mut decoded_images: Vec<DeepseekPreparedImageSource> = Vec::new();
        let encoded = encode_deepseek_chat_multimodal(
            self.tokenizer,
            image_token_id,
            &request.messages,
            &request.tools,
            effort,
            |bytes, sha| {
                let key = ImageEmbedKey::new(sha, &vis_cfg);
                if let Some(count) = self.image_cache.get_num_tokens(&key) {
                    decoded_images.push(DeepseekPreparedImageSource::Cached { key, raw_bytes: bytes.to_vec() });
                    return Ok(count);
                }
                let prep = preprocess_deepseek_image_bytes(bytes, &vis_cfg)?;
                let count = prep.plan.num_image_tokens();
                decoded_images.push(DeepseekPreparedImageSource::Patches { key, prep });
                Ok(count)
            },
        )
        .map_err(refused)?;
        let mut media = Vec::with_capacity(decoded_images.len());
        let mut images = Vec::with_capacity(decoded_images.len());
        for (span, src) in encoded.image_spans.into_iter().zip(decoded_images) {
            let key = MediaKey { start: span.start, end: span.end, sha256: span.sha256 };
            media.push(key);
            images.push((key, src));
        }
        media.sort_by_key(|k| k.start);
        Ok(DeepseekPreparedPrompt { tokens: encoded.tokens, media, images })
    }

    /// Feeds `prompt` into the model, reusing a live or cached strict prefix when available
    /// (verifying media SHA-256 spans match), and returns `(last_logits, reused, cancelled)`.
    fn feed(
        &mut self,
        prompt: &DeepseekPreparedPrompt,
        on_progress: &mut dyn FnMut() -> bool,
    ) -> Result<(Vec<f32>, usize, bool), ModelError> {
        let tokens = &prompt.tokens;
        let live_prefix = self.live.as_ref().and_then(|live| {
            let k = live.tokens.len();
            (k > 0
                && k < tokens.len()
                && tokens.starts_with(&live.tokens)
                && media_prefix_matches(k, &live.media, &prompt.media)
                && self.model.next_position() == k)
                .then_some(k)
        });
        let cache_idx = self.cache.find_best(|entry| {
            !entry.tokens.is_empty()
                && tokens.len() > entry.tokens.len()
                && tokens.starts_with(&entry.tokens)
                && media_prefix_matches(entry.tokens.len(), &entry.media, &prompt.media)
        });
        let cache_prefix = cache_idx.and_then(|i| self.cache.get(i)).map(|e| e.tokens.len());

        let reused = match (live_prefix, cache_prefix) {
            (Some(l), Some(c)) if l >= c => {
                self.live = None;
                l
            }
            (Some(l), None) => {
                self.live = None;
                l
            }
            (_, Some(_)) => {
                // Remove the target entry before flushing the live conversation so a tight cache
                // budget cannot evict the entry we are about to restore (or shift its index).
                let idx = cache_idx.expect("cache_prefix came from cache_idx");
                let entry = self.cache.remove(idx);
                self.flush_live(entry.bytes);
                let n = entry.state.snapshot.pos;
                let restore_res = self.model.restore(&entry.state.snapshot);
                if self.cache.used_bytes().saturating_add(entry.bytes) <= self.cache.budget_bytes() {
                    let (_, evicted) =
                        self.cache.insert_with_media_evicting(entry.tokens, entry.media, entry.state, entry.bytes);
                    self.evict_entries(evicted);
                } else {
                    let snap_id = entry.state.snapshot.id;
                    drop(entry);
                    trim_host_heap();
                    let _ = self.model.evict_snapshot(snap_id);
                }
                restore_res?;
                n
            }
            (None, None) => {
                self.flush_live(0);
                self.model.reset();
                0
            }
        };

        let prefill_chunk = self.options.prompt_batch.max(1);
        let mut last_logits = Vec::new();
        let mut img_cursor = 0usize;
        while img_cursor < prompt.images.len() && prompt.images[img_cursor].0.end <= reused {
            img_cursor += 1;
        }
        let mut fed = reused;
        while fed < tokens.len() {
            if !on_progress() {
                if fed > 0 && self.model.next_position() == fed {
                    let live_media: Vec<MediaKey> = prompt.media.iter().copied().filter(|m| m.end <= fed).collect();
                    self.live =
                        Some(DeepseekV41Live { tokens: tokens[..fed].to_vec(), media: live_media, served: None });
                } else {
                    self.model.reset();
                }
                return Ok((Vec::new(), reused, true));
            }
            if let Some((key, src)) = prompt.images.get(img_cursor) {
                if key.start == fed {
                    let embed_key = match src {
                        DeepseekPreparedImageSource::Patches { key, .. } => *key,
                        DeepseekPreparedImageSource::Cached { key, .. } => *key,
                    };
                    let span = if let Some(cached) = self.image_cache.get_f32(&embed_key) {
                        cached
                    } else {
                        let vision = self.vision.as_deref().ok_or_else(|| {
                            ModelError::Unsupported("this DeepSeek-V4.1 model has no vision encoder".into())
                        })?;
                        let computed = match src {
                            DeepseekPreparedImageSource::Patches { prep, .. } => {
                                vision.encode_image_span(&prep.patches, prep.plan.n_vit_h, prep.plan.n_vit_w)?
                            }
                            DeepseekPreparedImageSource::Cached { raw_bytes, .. } => {
                                let vis_cfg = self.vision_cfg.ok_or_else(|| {
                                    ModelError::Unsupported("this DeepSeek-V4.1 model has no vision encoder".into())
                                })?;
                                let prep = preprocess_deepseek_image_bytes(raw_bytes, &vis_cfg)?;
                                vision.encode_image_span(&prep.patches, prep.plan.n_vit_h, prep.plan.n_vit_w)?
                            }
                        };
                        self.image_cache.insert(embed_key, key.end - key.start, &computed);
                        computed
                    };
                    let is_last = key.end == tokens.len();
                    last_logits = self.model.prefill_image_embeddings(&span, is_last)?;
                    fed = key.end;
                    img_cursor += 1;
                    continue;
                }
            }
            let next_img_start = prompt.images.get(img_cursor).map_or(tokens.len(), |(k, _)| k.start);
            let end = (fed + prefill_chunk).min(next_img_start);
            let is_last = end == tokens.len();
            let lookahead = if end < next_img_start {
                let next_end = (end + prefill_chunk).min(next_img_start);
                &tokens[end..next_end]
            } else {
                &[][..]
            };
            last_logits = if lookahead.is_empty() {
                self.model.prefill_tokens(&tokens[fed..end], is_last)?
            } else {
                self.model.prefill_tokens_with_lookahead(&tokens[fed..end], lookahead, is_last)?
            };
            fed = end;
        }
        Ok((last_logits, reused, false))
    }
}

impl<M: DeepseekV41Model> Engine for DeepseekV41Engine<'_, M> {
    fn name(&self) -> &str {
        &self.options.name
    }

    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            id: self.options.name.clone(),
            context_length: self.model.capacity(),
            capabilities: ModelCapabilities {
                tools: true,
                vision: self.vision.is_some(),
                video: false,
                reasoning: true,
            },
        }
    }

    fn chat(
        &mut self,
        request: &ChatRequest,
        sink: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<(Finish, Usage), EngineError> {
        self.chat_with_progress(request, &mut || true, sink)
    }

    fn chat_with_progress(
        &mut self,
        request: &ChatRequest,
        on_progress: &mut dyn FnMut() -> bool,
        sink: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<(Finish, Usage), EngineError> {
        self.requests += 1;
        let effort = DeepseekV41Effort::from_effort(request.effort.unwrap_or(self.options.effort));
        let prompt = self.prepare_prompt(request, effort)?;
        let capacity = self.model.capacity();
        if prompt.tokens.len() >= capacity {
            return Err(EngineError::ContextLengthExceeded(format!(
                "the conversation is {} tokens long, and the context holds {capacity}",
                prompt.tokens.len()
            )));
        }
        let room = capacity - prompt.tokens.len();
        let max_new = request.max_tokens.unwrap_or(room).min(room);
        if max_new == 0 {
            return Err(EngineError::Refused("no new tokens were asked for".into()));
        }

        let started = Instant::now();
        let (mut logits, reused, cancelled) = self.feed(&prompt, on_progress).map_err(refused)?;
        let prompt_seconds = started.elapsed().as_secs_f64();
        if cancelled {
            let usage = Usage {
                prompt_tokens: prompt.tokens.len(),
                completion_tokens: 0,
                reused_tokens: reused,
                prompt_seconds,
                ..Usage::default()
            };
            return Ok((Finish::Stop, usage));
        }

        let mut sampler = Sampler::new(Sampling {
            temperature: request.temperature.unwrap_or(self.options.temperature),
            top_p: request.top_p.unwrap_or(self.options.top_p),
            top_k: request.top_k.unwrap_or(self.options.top_k),
            presence_penalty: request.presence_penalty.unwrap_or(self.options.presence_penalty),
            seed: request.seed.unwrap_or_else(|| {
                let nanos = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_nanos() as u64);
                nanos ^ self.requests.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            }),
        })
        .with_min_p(request.min_p.unwrap_or(self.options.min_p));
        if effort.is_thinking() {
            sampler.reset_seen_on(self.markers.think_close);
        }

        let thinking_budget = request.thinking_budget.unwrap_or(self.options.thinking_budget);
        let tools_enabled = !request.tools.is_empty();
        let call_prefix = format!("call_{}", self.requests);
        let mut reader =
            DeepseekV41ReplyReader::new(self.tokenizer, self.markers, effort.is_thinking(), tools_enabled, call_prefix);
        let mut stops = StopFilter::new(&request.stop);

        let mut all_tokens = prompt.tokens.clone();
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut tool_calls = Vec::new();
        let mut deltas_buf = Vec::new();
        let mut generated = 0usize;
        let mut sweeps = 0usize;
        let mut guessed = 0usize;
        let mut guessed_right = 0usize;
        let mut stopped = false;
        let mut listener_gone = false;
        let mut hit_eos = false;
        let max_guesses = self.options.guesses.min(self.model.dspark_block_size());
        let max_verify = self.model.max_verify_guesses();
        let suffix_depth = if self.options.guesses > 0 { max_verify } else { 0 };
        let mut suffix_cooldown = 0usize;
        let mut suffix_idx = if suffix_depth > 0 { Some(SuffixIndex::new(prompt.tokens.len())) } else { None };

        let gen_started = Instant::now();
        let mut emit_deltas = |deltas: &mut Vec<Delta>,
                               content: &mut String,
                               reasoning: &mut String,
                               tool_calls: &mut Vec<ToolCall>,
                               stopped: &mut bool,
                               listener_gone: &mut bool| {
            for delta in deltas.drain(..) {
                if *stopped || *listener_gone {
                    break;
                }
                match delta {
                    Delta::Reasoning(r) => {
                        reasoning.push_str(&r);
                        if !sink(Delta::Reasoning(r)) {
                            *listener_gone = true;
                        }
                    }
                    Delta::Content(text) => {
                        let (ready, hit) = stops.push(&text);
                        *stopped |= hit;
                        if !ready.is_empty() {
                            content.push_str(&ready);
                            if !sink(Delta::Content(ready)) {
                                *listener_gone = true;
                            }
                        }
                    }
                    Delta::ToolCall { index, call } => {
                        tool_calls.push(call.clone());
                        if !sink(Delta::ToolCall { index, call }) {
                            *listener_gone = true;
                        }
                    }
                }
            }
        };

        // Pick and emit the first token from prefill logits.
        let mut last_tok = {
            let forced_think_end = thinking_budget > 0
                && reader.in_thinking()
                && reader.reasoning_tokens() >= thinking_budget
                && self.markers.think_close.is_some();
            if forced_think_end {
                self.markers.think_close.expect("checked above")
            } else {
                sampler.pick(&logits)
            }
        };
        generated += 1;
        sweeps += 1;
        all_tokens.push(last_tok);
        reader.push(last_tok, &mut deltas_buf);
        emit_deltas(&mut deltas_buf, &mut content, &mut reasoning, &mut tool_calls, &mut stopped, &mut listener_gone);
        if last_tok == self.eos {
            hit_eos = true;
            if self.model.next_position() < capacity {
                let _ = self.model.step_token(last_tok);
            }
        }

        while generated < max_new && !hit_eos && !stopped && !listener_gone {
            let forced_think_end = thinking_budget > 0
                && reader.in_thinking()
                && reader.reasoning_tokens() >= thinking_budget
                && self.markers.think_close.is_some();
            let rem_think = if thinking_budget > 0 && reader.in_thinking() {
                thinking_budget.saturating_sub(reader.reasoning_tokens())
            } else {
                usize::MAX
            };
            let room_left = capacity.saturating_sub(self.model.next_position() + 1);
            let max_rem = max_new.saturating_sub(generated + 1).min(room_left).min(rem_think.saturating_sub(1));
            let want_drafts = if forced_think_end { 0 } else { max_guesses.min(max_rem) };
            let suffix_want = if forced_think_end { 0 } else { suffix_depth.min(max_rem) };

            // Zero-cost lossless O(1) full-context n-gram suffix lookup over prompt + generated
            // history (up to 1M tokens): because DeepSeek-V4.1 activates 6 of 384 experts per
            // token, each mispredicted draft adds unique expert DRAM traffic (~7 ms/token).
            // Require an exact 6-gram match yielding >= 6 continuation tokens when DSpark is
            // active so fresh code/prose never suffers spurious misfires, while verbatim edits
            // and repeated blocks bypass DSpark at up to `max_verify` tokens per sweep.
            if let Some(sidx) = suffix_idx.as_mut() {
                sidx.sync(&all_tokens);
            }
            let min_ngram = 6;
            let suffix_min_len = if want_drafts > 0 { 6 } else { 2 };
            let suffix_drafts = if suffix_cooldown == 0 && suffix_want >= suffix_min_len && all_tokens.len() > min_ngram
            {
                let hist = &all_tokens[..all_tokens.len() - 1];
                let ctx_tail = &hist[hist.len().saturating_sub(5)..];
                let cand = suffix_idx
                    .as_ref()
                    .map(|s| s.draft(hist, ctx_tail, last_tok, suffix_want, min_ngram))
                    .unwrap_or_default();
                if cand.len() >= suffix_min_len {
                    cand
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            };
            let used_suffix = !suffix_drafts.is_empty();
            let use_prob_dspark = !used_suffix && want_drafts > 0 && sampler.is_unfiltered_sampled();
            let (drafts, prob_verify) = if used_suffix {
                (suffix_drafts, None)
            } else if use_prob_dspark {
                let draft_seed = sampler.next_seed();
                let verify_seed = sampler.next_seed();
                let temp = sampler.temperature();
                let d = self.model.dspark_draft_sampled(last_tok, want_drafts, temp, draft_seed).map_err(refused)?;
                (d, Some((temp, verify_seed)))
            } else if want_drafts > 0 {
                let mut d = self.model.dspark_draft(last_tok, want_drafts).map_err(refused)?;
                if let Some(sidx) = suffix_idx.as_ref() {
                    extend_draft_with_suffix(sidx, &all_tokens, &mut d, suffix_want);
                }
                (d, None)
            } else {
                (Vec::new(), None)
            };

            if drafts.is_empty() {
                logits = self.model.step_token(last_tok).map_err(refused)?;
                sweeps += 1;
                let next = if forced_think_end {
                    self.markers.think_close.expect("checked above")
                } else {
                    sampler.pick(&logits)
                };
                generated += 1;
                all_tokens.push(next);
                reader.push(next, &mut deltas_buf);
                emit_deltas(
                    &mut deltas_buf,
                    &mut content,
                    &mut reasoning,
                    &mut tool_calls,
                    &mut stopped,
                    &mut listener_gone,
                );
                if next == self.eos {
                    hit_eos = true;
                    if self.model.next_position() < capacity {
                        let _ = self.model.step_token(next);
                    }
                    break;
                }
                last_tok = next;
                continue;
            }

            let mut batch = Vec::with_capacity(1 + drafts.len());
            batch.push(last_tok);
            batch.extend_from_slice(&drafts);
            if let Some((temp, verify_seed)) = prob_verify {
                let emitted = self.model.verify_tokens_sampled(&batch, temp, verify_seed).map_err(refused)?;
                sweeps += 1;
                guessed += drafts.len();
                let mut keep = 1usize;
                for (i, &tok) in emitted.iter().enumerate() {
                    generated += 1;
                    all_tokens.push(tok);
                    reader.push(tok, &mut deltas_buf);
                    emit_deltas(
                        &mut deltas_buf,
                        &mut content,
                        &mut reasoning,
                        &mut tool_calls,
                        &mut stopped,
                        &mut listener_gone,
                    );
                    if tok == self.eos {
                        hit_eos = true;
                    }
                    if i + 1 < emitted.len() {
                        guessed_right += 1;
                        keep = i + 2;
                        if hit_eos || stopped || listener_gone || generated >= max_new {
                            break;
                        }
                    } else {
                        last_tok = tok;
                    }
                }
                self.model.commit_verified(keep).map_err(refused)?;
                suffix_cooldown = suffix_cooldown.saturating_sub(1);
                if hit_eos && self.model.next_position() < all_tokens.len() && self.model.next_position() < capacity {
                    let _ = self.model.step_token(self.eos);
                }
                continue;
            }
            let greedy_picks = if sampler.is_greedy_no_penalty() {
                Some(self.model.verify_tokens_greedy(&batch).map_err(refused)?)
            } else {
                None
            };
            let near_rows = if greedy_picks.is_none() {
                match sampler.near_reach_delta() {
                    Some(delta) => self.model.verify_tokens_near(&batch, delta).map_err(refused)?,
                    None => None,
                }
            } else {
                None
            };
            let v_logits = if greedy_picks.is_none() && near_rows.is_none() {
                Some(self.model.verify_tokens(&batch).map_err(refused)?)
            } else {
                None
            };
            sweeps += 1;
            guessed += drafts.len();

            let mut keep = 1usize;
            let mut accepted_here = 0usize;
            let mut next_tok = if let Some(picks) = &greedy_picks {
                picks[0]
            } else if let Some(rows) = &near_rows {
                sampler.pick_from_top(&rows[0])
            } else {
                sampler.pick(&v_logits.as_ref().expect("checked")[0])
            };
            let mut all_accepted = true;
            for (i, &d) in drafts.iter().enumerate() {
                generated += 1;
                all_tokens.push(next_tok);
                reader.push(next_tok, &mut deltas_buf);
                emit_deltas(
                    &mut deltas_buf,
                    &mut content,
                    &mut reasoning,
                    &mut tool_calls,
                    &mut stopped,
                    &mut listener_gone,
                );
                if next_tok == self.eos {
                    hit_eos = true;
                }
                if next_tok == d {
                    guessed_right += 1;
                    accepted_here += 1;
                    keep = i + 2;
                    if hit_eos || stopped || listener_gone || generated >= max_new {
                        all_accepted = false;
                        break;
                    }
                    next_tok = if let Some(picks) = &greedy_picks {
                        picks[i + 1]
                    } else if let Some(rows) = &near_rows {
                        sampler.pick_from_top(&rows[i + 1])
                    } else {
                        sampler.pick(&v_logits.as_ref().expect("checked")[i + 1])
                    };
                } else {
                    all_accepted = false;
                    last_tok = next_tok;
                    break;
                }
            }
            if used_suffix {
                if accepted_here >= 2 {
                    suffix_cooldown = 0;
                } else if accepted_here == 0 {
                    suffix_cooldown = 4;
                } else {
                    suffix_cooldown = suffix_cooldown.saturating_sub(1);
                }
            } else {
                suffix_cooldown = suffix_cooldown.saturating_sub(1);
            }
            if all_accepted {
                generated += 1;
                all_tokens.push(next_tok);
                reader.push(next_tok, &mut deltas_buf);
                emit_deltas(
                    &mut deltas_buf,
                    &mut content,
                    &mut reasoning,
                    &mut tool_calls,
                    &mut stopped,
                    &mut listener_gone,
                );
                if next_tok == self.eos {
                    hit_eos = true;
                }
                last_tok = next_tok;
            }
            self.model.commit_verified(keep).map_err(refused)?;
            if hit_eos && self.model.next_position() < all_tokens.len() && self.model.next_position() < capacity {
                let _ = self.model.step_token(self.eos);
            }
        }

        if !stopped && !listener_gone {
            reader.finish(&mut deltas_buf);
            emit_deltas(
                &mut deltas_buf,
                &mut content,
                &mut reasoning,
                &mut tool_calls,
                &mut stopped,
                &mut listener_gone,
            );
            let tail = stops.finish();
            if !tail.is_empty() && !listener_gone {
                content.push_str(&tail);
                let _ = sink(Delta::Content(tail));
            }
        }
        let generation_seconds = gen_started.elapsed().as_secs_f64();

        // Keep live conversation prefix when the model's committed position matches `all_tokens`.
        if hit_eos && self.model.next_position() == all_tokens.len() {
            let served = DeepseekV41Served {
                messages: request.messages.clone(),
                tools: request.tools.clone(),
                effort,
                text: all_tokens.clone(),
                media: prompt.media.clone(),
                content,
                reasoning,
                tool_calls: tool_calls.clone(),
            };
            self.live = Some(DeepseekV41Live { tokens: all_tokens, media: prompt.media, served: Some(served) });
        } else if self.model.next_position() > 0 && self.model.next_position() <= all_tokens.len() {
            let committed = self.model.next_position();
            let live_media: Vec<MediaKey> = prompt.media.into_iter().filter(|m| m.end <= committed).collect();
            self.live =
                Some(DeepseekV41Live { tokens: all_tokens[..committed].to_vec(), media: live_media, served: None });
        } else {
            self.live = None;
            self.model.reset();
        }

        let finish = if !tool_calls.is_empty() && (hit_eos || stopped) {
            Finish::ToolCalls
        } else if hit_eos || stopped || listener_gone {
            Finish::Stop
        } else {
            Finish::Length
        };
        let usage = Usage {
            prompt_tokens: prompt.tokens.len(),
            completion_tokens: generated,
            reasoning_tokens: reader.reasoning_tokens(),
            reused_tokens: reused,
            sweeps,
            guessed,
            guessed_right,
            prompt_seconds,
            generation_seconds,
        };
        Ok((finish, usage))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MuseGlimmerMediaCacheKey {
    sha256: [u8; 32],
    is_video: bool,
    max_tokens: usize,
    max_frames: usize,
    patch_size: usize,
    merge_size: usize,
}

impl MuseGlimmerMediaCacheKey {
    fn image(sha256: [u8; 32], cfg: &MuseGlimmerImagePreprocessorConfig) -> Self {
        Self {
            sha256,
            is_video: false,
            max_tokens: cfg.max_image_tokens,
            max_frames: 0,
            patch_size: cfg.patch_size,
            merge_size: cfg.merge_size,
        }
    }

    fn video(sha256: [u8; 32], cfg: &MuseGlimmerVideoPreprocessorConfig) -> Self {
        Self {
            sha256,
            is_video: true,
            max_tokens: cfg.max_video_frame_tokens,
            max_frames: cfg.max_frames,
            patch_size: cfg.patch_size,
            merge_size: cfg.merge_size,
        }
    }
}

struct MuseGlimmerMediaCacheEntry {
    key: MuseGlimmerMediaCacheKey,
    tokens_per_group: usize,
    timestamps: Vec<f64>,
    embeds_bf16: Vec<u16>,
    bytes: usize,
}

struct MuseGlimmerMediaCache {
    budget: usize,
    used: usize,
    entries: Vec<MuseGlimmerMediaCacheEntry>,
}

impl MuseGlimmerMediaCache {
    fn new(budget: usize) -> Self {
        Self { budget, used: 0, entries: Vec::new() }
    }

    fn get_image_tokens(&self, key: &MuseGlimmerMediaCacheKey) -> Option<usize> {
        self.entries.iter().find(|e| &e.key == key).map(|e| e.tokens_per_group)
    }

    fn get_video_layout(&self, key: &MuseGlimmerMediaCacheKey) -> Option<MuseGlimmerVideoPromptLayout> {
        self.entries.iter().find(|e| &e.key == key).map(|e| MuseGlimmerVideoPromptLayout {
            timestamps: e.timestamps.clone(),
            tokens_per_group: e.tokens_per_group,
        })
    }

    fn get_f32(&mut self, key: &MuseGlimmerMediaCacheKey) -> Option<Vec<f32>> {
        let pos = self.entries.iter().position(|e| &e.key == key)?;
        let last = self.entries.len() - 1;
        if pos != last {
            let entry = self.entries.remove(pos);
            self.entries.push(entry);
        }
        let bf16 = &self.entries.last().expect("non-empty").embeds_bf16;
        Some(bf16.iter().map(|&b| bf16_to_f32(b)).collect())
    }

    fn insert(
        &mut self,
        key: MuseGlimmerMediaCacheKey,
        tokens_per_group: usize,
        timestamps: Vec<f64>,
        embeds_f32: &[f32],
    ) {
        if self.budget == 0 || embeds_f32.is_empty() {
            return;
        }
        let bytes = embeds_f32.len() * std::mem::size_of::<u16>();
        if bytes > self.budget {
            return;
        }
        let mut evicted_any = false;
        if let Some(pos) = self.entries.iter().position(|e| e.key == key) {
            let old = self.entries.remove(pos);
            self.used = self.used.saturating_sub(old.bytes);
            evicted_any = true;
        }
        while self.used.saturating_add(bytes) > self.budget && !self.entries.is_empty() {
            let old = self.entries.remove(0);
            self.used = self.used.saturating_sub(old.bytes);
            evicted_any = true;
        }
        if evicted_any {
            trim_host_heap();
        }
        let embeds_bf16: Vec<u16> = embeds_f32.iter().map(|&v| f32_to_bf16_rne(v)).collect();
        self.used += bytes;
        self.entries.push(MuseGlimmerMediaCacheEntry { key, tokens_per_group, timestamps, embeds_bf16, bytes });
    }
}

enum MuseGlimmerMediaSource {
    ImagePatches { key: MuseGlimmerMediaCacheKey, prep: PreprocessedMuseGlimmerImage },
    ImageCached { key: MuseGlimmerMediaCacheKey, raw_bytes: Vec<u8> },
    VideoPatches { key: MuseGlimmerMediaCacheKey, prep: PreprocessedMuseGlimmerVideo },
    VideoCached { key: MuseGlimmerMediaCacheKey, source: VideoSource },
}

struct MuseGlimmerPreparedSpan {
    start: usize,
    end: usize,
    placeholder_id: u32,
    source: MuseGlimmerMediaSource,
}

struct MuseGlimmerPreparedPrompt {
    tokens: Vec<u32>,
    media: Vec<MediaKey>,
    spans: Vec<MuseGlimmerPreparedSpan>,
    reuse_plan: usize,
}

struct MuseGlimmerServed {
    messages: Vec<Message>,
    tools: Vec<Tool>,
    effort: MuseGlimmerEffort,
    text: Vec<u32>,
    media: Vec<MediaKey>,
    content: String,
    reasoning: String,
    tool_calls: Vec<ToolCall>,
}

struct MuseGlimmerLive {
    tokens: Vec<u32>,
    media: Vec<MediaKey>,
    served: Option<MuseGlimmerServed>,
}

/// A Muse-Glimmer-1.5 model answering chat requests over any `MuseGlimmerOps` backend.
pub struct MuseGlimmerEngine<'t, O: MuseGlimmerOps> {
    model: MuseGlimmer<O>,
    tokenizer: &'t Tokenizer,
    vision: Option<Box<dyn MuseGlimmerVisionEncoder + 't>>,
    vision_tokens: Option<MuseGlimmerVisionTokens>,
    image_cfg: Option<MuseGlimmerImagePreprocessorConfig>,
    video_cfg: Option<MuseGlimmerVideoPreprocessorConfig>,
    media_cache: MuseGlimmerMediaCache,
    markers: MuseGlimmerMarkers,
    options: Options,
    live: Option<MuseGlimmerLive>,
    next_call_seq: u64,
}

impl<'t, O: MuseGlimmerOps> MuseGlimmerEngine<'t, O> {
    pub fn new(model: MuseGlimmer<O>, tokenizer: &'t Tokenizer, options: Options) -> Self {
        let markers = MuseGlimmerMarkers::of(tokenizer);
        let media_budget = (options.cache_bytes / 4).min(MAX_IMAGE_EMBED_CACHE_BYTES);
        Self {
            model,
            tokenizer,
            vision: None,
            vision_tokens: None,
            image_cfg: None,
            video_cfg: None,
            media_cache: MuseGlimmerMediaCache::new(media_budget),
            markers,
            options,
            live: None,
            next_call_seq: 0,
        }
    }

    /// Attaches a ViT-G/14 perception encoder so the engine accepts inline image and video content parts.
    pub fn with_vision(
        mut self,
        vision: Box<dyn MuseGlimmerVisionEncoder + 't>,
        vision_tokens: MuseGlimmerVisionTokens,
        image_cfg: MuseGlimmerImagePreprocessorConfig,
        video_cfg: MuseGlimmerVideoPreprocessorConfig,
    ) -> Self {
        self.vision = Some(vision);
        self.vision_tokens = Some(vision_tokens);
        self.image_cfg = Some(image_cfg);
        self.video_cfg = Some(video_cfg);
        self
    }

    fn effective_sampling(&self, request: &ChatRequest) -> Sampling {
        Sampling {
            temperature: request.temperature.unwrap_or(self.options.temperature),
            top_p: request.top_p.unwrap_or(self.options.top_p),
            top_k: request.top_k.unwrap_or(self.options.top_k),
            presence_penalty: request.presence_penalty.unwrap_or(self.options.presence_penalty),
            seed: request.seed.unwrap_or_else(|| {
                let nanos = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_nanos() as u64);
                nanos ^ self.next_call_seq.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            }),
        }
    }

    fn clamp_reuse(&self, full: &[u32], media: &[MediaKey]) -> usize {
        let Some(live) = &self.live else { return 0 };
        let mut common = live.tokens.iter().zip(full).take_while(|(a, b)| a == b).count();
        common = common.min(full.len().saturating_sub(1));
        // Never split inside a media span, and stop before the first media span whose SHA-256 differs.
        for m in media {
            if m.start < common && common < m.end {
                common = m.start;
            }
        }
        for m in &live.media {
            if m.start < common && common < m.end {
                common = m.start;
            }
        }
        while common > 0 && !media_prefix_matches(common, &live.media, media) {
            // Rewind to the start of the last media span overlapping `0..common`.
            let next =
                media.iter().chain(live.media.iter()).filter(|m| m.start < common).map(|m| m.start).max().unwrap_or(0);
            common = next;
        }
        if common > 0 && self.model.can_truncate_to(common) {
            common
        } else {
            0
        }
    }

    fn build_prompt(
        &self,
        request: &ChatRequest,
        effort: MuseGlimmerEffort,
    ) -> Result<MuseGlimmerPreparedPrompt, EngineError> {
        let has_media = request.messages.iter().any(Message::has_media);
        if has_media
            && (self.vision.is_none()
                || self.vision_tokens.is_none()
                || self.image_cfg.is_none()
                || self.video_cfg.is_none())
        {
            return Err(EngineError::Refused("this Muse-Glimmer model has no vision encoder".into()));
        }

        // Exact multi-turn continuation after a served assistant turn that ended with `<|eot|>`.
        if let Some(live) = &self.live {
            if let Some(served) = &live.served {
                if served.effort == effort
                    && served.tools == request.tools
                    && request.messages.len() > served.messages.len() + 1
                    && request.messages[..served.messages.len()] == served.messages[..]
                {
                    let prev_reply = &request.messages[served.messages.len()];
                    if prev_reply.role == Role::Assistant
                        && prev_reply.content.trim() == served.content.trim()
                        && prev_reply.tool_calls == served.tool_calls
                        && prev_reply
                            .reasoning
                            .as_deref()
                            .filter(|r| !r.is_empty())
                            .is_none_or(|r| r.trim() == served.reasoning.trim())
                    {
                        let new_msgs = &request.messages[served.messages.len() + 1..];
                        let tail_has_media = new_msgs.iter().any(Message::has_media);
                        if !tail_has_media {
                            let tail =
                                encode_muse_glimmer_more_turns_after(self.tokenizer, &request.messages, new_msgs)
                                    .map_err(|e| EngineError::Failed(e.to_string()))?;
                            let mut full = served.text.clone();
                            full.extend_from_slice(&tail);
                            let reuse = served.text.len();
                            return Ok(MuseGlimmerPreparedPrompt {
                                tokens: full,
                                media: served.media.clone(),
                                spans: Vec::new(),
                                reuse_plan: reuse,
                            });
                        }
                        let vtoks = self.vision_tokens.expect("checked above");
                        let img_cfg = self.image_cfg.expect("checked above");
                        let vid_cfg = self.video_cfg.expect("checked above");
                        let mut img_sources = Vec::new();
                        let mut vid_sources = Vec::new();
                        let encoded = encode_muse_glimmer_more_turns_after_multimodal(
                            self.tokenizer,
                            vtoks,
                            &request.messages,
                            new_msgs,
                            served.text.len(),
                            |bytes, sha| {
                                let key = MuseGlimmerMediaCacheKey::image(sha, &img_cfg);
                                if let Some(n) = self.media_cache.get_image_tokens(&key) {
                                    img_sources
                                        .push(MuseGlimmerMediaSource::ImageCached { key, raw_bytes: bytes.to_vec() });
                                    return Ok(n);
                                }
                                let prep = preprocess_muse_glimmer_image_bytes(bytes, &img_cfg)?;
                                let n = prep.num_tokens;
                                img_sources.push(MuseGlimmerMediaSource::ImagePatches { key, prep });
                                Ok(n)
                            },
                            |source, sha| {
                                let key = MuseGlimmerMediaCacheKey::video(sha, &vid_cfg);
                                if let Some(layout) = self.media_cache.get_video_layout(&key) {
                                    vid_sources
                                        .push(MuseGlimmerMediaSource::VideoCached { key, source: source.clone() });
                                    return Ok(layout);
                                }
                                let prep = preprocess_muse_glimmer_video_source(source, &vid_cfg)?;
                                let layout = MuseGlimmerVideoPromptLayout {
                                    timestamps: prep.timestamps.clone(),
                                    tokens_per_group: prep.tokens_per_group,
                                };
                                vid_sources.push(MuseGlimmerMediaSource::VideoPatches { key, prep });
                                Ok(layout)
                            },
                        )
                        .map_err(|e| EngineError::Refused(e.to_string()))?;
                        let mut full = served.text.clone();
                        full.extend_from_slice(&encoded.tokens);
                        let mut media = served.media.clone();
                        let mut spans = Vec::with_capacity(img_sources.len() + vid_sources.len());
                        for (s, src) in encoded.image_spans.into_iter().zip(img_sources) {
                            media.push(MediaKey { start: s.start, end: s.end, sha256: s.sha256 });
                            spans.push(MuseGlimmerPreparedSpan {
                                start: s.start,
                                end: s.end,
                                placeholder_id: vtoks.image_token_id,
                                source: src,
                            });
                        }
                        for (s, src) in encoded.video_spans.into_iter().zip(vid_sources) {
                            media.push(MediaKey { start: s.start, end: s.end, sha256: s.sha256 });
                            spans.push(MuseGlimmerPreparedSpan {
                                start: s.start,
                                end: s.end,
                                placeholder_id: vtoks.video_token_id,
                                source: src,
                            });
                        }
                        media.sort_by_key(|k| k.start);
                        spans.sort_by_key(|s| s.start);
                        let reuse = served.text.len();
                        return Ok(MuseGlimmerPreparedPrompt { tokens: full, media, spans, reuse_plan: reuse });
                    }
                }
            }
        }

        if !has_media {
            let full = encode_muse_glimmer_chat(self.tokenizer, &request.messages, &request.tools, effort)
                .map_err(|e| EngineError::Failed(e.to_string()))?;
            let reuse_plan = self.clamp_reuse(&full, &[]);
            return Ok(MuseGlimmerPreparedPrompt { tokens: full, media: Vec::new(), spans: Vec::new(), reuse_plan });
        }

        let vtoks = self.vision_tokens.expect("checked above");
        let img_cfg = self.image_cfg.expect("checked above");
        let vid_cfg = self.video_cfg.expect("checked above");
        let mut img_sources = Vec::new();
        let mut vid_sources = Vec::new();
        let encoded = encode_muse_glimmer_chat_multimodal(
            self.tokenizer,
            vtoks,
            &request.messages,
            &request.tools,
            effort,
            |bytes, sha| {
                let key = MuseGlimmerMediaCacheKey::image(sha, &img_cfg);
                if let Some(n) = self.media_cache.get_image_tokens(&key) {
                    img_sources.push(MuseGlimmerMediaSource::ImageCached { key, raw_bytes: bytes.to_vec() });
                    return Ok(n);
                }
                let prep = preprocess_muse_glimmer_image_bytes(bytes, &img_cfg)?;
                let n = prep.num_tokens;
                img_sources.push(MuseGlimmerMediaSource::ImagePatches { key, prep });
                Ok(n)
            },
            |source, sha| {
                let key = MuseGlimmerMediaCacheKey::video(sha, &vid_cfg);
                if let Some(layout) = self.media_cache.get_video_layout(&key) {
                    vid_sources.push(MuseGlimmerMediaSource::VideoCached { key, source: source.clone() });
                    return Ok(layout);
                }
                let prep = preprocess_muse_glimmer_video_source(source, &vid_cfg)?;
                let layout = MuseGlimmerVideoPromptLayout {
                    timestamps: prep.timestamps.clone(),
                    tokens_per_group: prep.tokens_per_group,
                };
                vid_sources.push(MuseGlimmerMediaSource::VideoPatches { key, prep });
                Ok(layout)
            },
        )
        .map_err(|e| EngineError::Refused(e.to_string()))?;

        let mut media = Vec::with_capacity(img_sources.len() + vid_sources.len());
        let mut spans = Vec::with_capacity(img_sources.len() + vid_sources.len());
        for (s, src) in encoded.image_spans.into_iter().zip(img_sources) {
            media.push(MediaKey { start: s.start, end: s.end, sha256: s.sha256 });
            spans.push(MuseGlimmerPreparedSpan {
                start: s.start,
                end: s.end,
                placeholder_id: vtoks.image_token_id,
                source: src,
            });
        }
        for (s, src) in encoded.video_spans.into_iter().zip(vid_sources) {
            media.push(MediaKey { start: s.start, end: s.end, sha256: s.sha256 });
            spans.push(MuseGlimmerPreparedSpan {
                start: s.start,
                end: s.end,
                placeholder_id: vtoks.video_token_id,
                source: src,
            });
        }
        media.sort_by_key(|k| k.start);
        spans.sort_by_key(|s| s.start);
        let reuse_plan = self.clamp_reuse(&encoded.tokens, &media);
        Ok(MuseGlimmerPreparedPrompt { tokens: encoded.tokens, media, spans, reuse_plan })
    }

    fn resolve_media_embeds(&mut self, src: &MuseGlimmerMediaSource) -> Result<Vec<f32>, ModelError> {
        let vision = self
            .vision
            .as_deref()
            .ok_or_else(|| ModelError::Unsupported("Muse-Glimmer engine has no vision encoder".into()))?;
        match src {
            MuseGlimmerMediaSource::ImageCached { key, raw_bytes } => {
                if let Some(embeds) = self.media_cache.get_f32(key) {
                    return Ok(embeds);
                }
                let img_cfg = self.image_cfg.expect("vision attached");
                let prep = preprocess_muse_glimmer_image_bytes(raw_bytes, &img_cfg)?;
                let embeds = vision.encode(&prep.patches, &[prep.grid])?;
                self.media_cache.insert(*key, prep.num_tokens, Vec::new(), &embeds);
                Ok(embeds)
            }
            MuseGlimmerMediaSource::ImagePatches { key, prep } => {
                if let Some(embeds) = self.media_cache.get_f32(key) {
                    return Ok(embeds);
                }
                let embeds = vision.encode(&prep.patches, &[prep.grid])?;
                self.media_cache.insert(*key, prep.num_tokens, Vec::new(), &embeds);
                Ok(embeds)
            }
            MuseGlimmerMediaSource::VideoCached { key, source } => {
                if let Some(embeds) = self.media_cache.get_f32(key) {
                    return Ok(embeds);
                }
                let vid_cfg = self.video_cfg.expect("vision attached");
                let prep = preprocess_muse_glimmer_video_source(source, &vid_cfg)?;
                let embeds = vision.encode(&prep.patches, &[prep.grid])?;
                self.media_cache.insert(*key, prep.tokens_per_group, prep.timestamps, &embeds);
                Ok(embeds)
            }
            MuseGlimmerMediaSource::VideoPatches { key, prep } => {
                if let Some(embeds) = self.media_cache.get_f32(key) {
                    return Ok(embeds);
                }
                let embeds = vision.encode(&prep.patches, &[prep.grid])?;
                self.media_cache.insert(*key, prep.tokens_per_group, prep.timestamps.clone(), &embeds);
                Ok(embeds)
            }
        }
    }

    fn feed_tokens_chunked(
        &mut self,
        tokens: &[u32],
        prompt_total: usize,
        want_last_logits: bool,
        on_progress: &mut dyn FnMut() -> bool,
    ) -> Result<(Option<Vec<f32>>, bool), ModelError> {
        let chunk_size = self.options.prompt_batch.max(1);
        let drafter_win = self.model.drafter_window();
        let mut fed = 0usize;
        while fed < tokens.len() {
            if !on_progress() {
                return Ok((None, true));
            }
            let end = (fed + chunk_size).min(tokens.len());
            let slice = &tokens[fed..end];
            let next_pos = self.model.cached() + slice.len();
            let skip_drafter = drafter_win > 0 && prompt_total.saturating_sub(next_pos) >= drafter_win;
            self.model.set_skip_drafter_ingest(skip_drafter);
            let res = if want_last_logits && end == tokens.len() {
                self.model.step_batch(slice).map(Some)
            } else {
                self.model.prefill_no_logits(slice).map(|()| None)
            };
            self.model.set_skip_drafter_ingest(false);
            let logits = res?;
            if logits.is_some() {
                return Ok((logits, false));
            }
            fed = end;
        }
        Ok((None, false))
    }

    fn feed_embeds_chunked(
        &mut self,
        embeds: &[f32],
        prompt_total: usize,
        want_last_logits: bool,
        on_progress: &mut dyn FnMut() -> bool,
    ) -> Result<(Option<Vec<f32>>, bool), ModelError> {
        let d = self.model.cfg().hidden_size;
        let total = embeds.len() / d;
        let chunk_size = self.options.prompt_batch.max(1);
        let drafter_win = self.model.drafter_window();
        let mut fed = 0usize;
        while fed < total {
            if !on_progress() {
                return Ok((None, true));
            }
            let end = (fed + chunk_size).min(total);
            let slice = &embeds[fed * d..end * d];
            let next_pos = self.model.cached() + (end - fed);
            let skip_drafter = drafter_win > 0 && prompt_total.saturating_sub(next_pos) >= drafter_win;
            self.model.set_skip_drafter_ingest(skip_drafter);
            let res = if want_last_logits && end == total {
                self.model.step_embeds_batch(slice).map(Some)
            } else {
                self.model.prefill_embeds_no_logits(slice).map(|()| None)
            };
            self.model.set_skip_drafter_ingest(false);
            let logits = res?;
            if logits.is_some() {
                return Ok((logits, false));
            }
            fed = end;
        }
        Ok((None, false))
    }
}

impl<O: MuseGlimmerOps> Engine for MuseGlimmerEngine<'_, O> {
    fn name(&self) -> &str {
        &self.options.name
    }

    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            id: self.options.name.clone(),
            context_length: self.model.max_seq(),
            capabilities: ModelCapabilities {
                tools: true,
                vision: self.vision.is_some(),
                video: self.vision.is_some() && self.video_cfg.is_some(),
                reasoning: true,
            },
        }
    }

    fn chat(
        &mut self,
        request: &ChatRequest,
        sink: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<(Finish, Usage), EngineError> {
        self.chat_with_progress(request, &mut || true, sink)
    }

    fn chat_with_progress(
        &mut self,
        request: &ChatRequest,
        on_progress: &mut dyn FnMut() -> bool,
        sink: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<(Finish, Usage), EngineError> {
        let effort = MuseGlimmerEffort::from_effort(request.effort.unwrap_or(self.options.effort));
        let prepared = self.build_prompt(request, effort)?;
        let prompt_tokens = &prepared.tokens;
        let capacity = self.model.max_seq();
        if prompt_tokens.len() >= capacity {
            return Err(EngineError::ContextLengthExceeded(format!(
                "prompt is {} tokens; context limit is {capacity}",
                prompt_tokens.len()
            )));
        }
        let max_new = request.max_tokens.unwrap_or(capacity - prompt_tokens.len()).min(capacity - prompt_tokens.len());

        let prompt_started = Instant::now();
        let reused = if prepared.reuse_plan > 0 && self.model.can_truncate_to(prepared.reuse_plan) {
            self.model.truncate(prepared.reuse_plan).map_err(|e| EngineError::Failed(e.to_string()))?;
            prepared.reuse_plan
        } else {
            self.live = None;
            self.model.reset();
            0
        };

        let mut first_logits = None;
        let mut cancelled = false;
        let mut pos = reused;
        let hidden = self.model.cfg().hidden_size;

        let prompt_total = prompt_tokens.len();
        for span in &prepared.spans {
            if span.end <= pos {
                continue;
            }
            if pos < span.start {
                let (l, c) = self
                    .feed_tokens_chunked(&prompt_tokens[pos..span.start], prompt_total, false, on_progress)
                    .map_err(|e| EngineError::Failed(e.to_string()))?;
                if c {
                    cancelled = true;
                    break;
                }
                let _ = l;
                pos = span.start;
            }
            if !on_progress() {
                cancelled = true;
                break;
            }
            let embeds = self.resolve_media_embeds(&span.source).map_err(|e| EngineError::Failed(e.to_string()))?;
            let mut emb_cursor = 0usize;
            while pos < span.end {
                if prompt_tokens[pos] == span.placeholder_id {
                    let run_start = pos;
                    while pos < span.end && prompt_tokens[pos] == span.placeholder_id {
                        pos += 1;
                    }
                    let run_len = pos - run_start;
                    let emb_end = emb_cursor + run_len;
                    if emb_end * hidden > embeds.len() {
                        return Err(EngineError::Failed(format!(
                            "media placeholder count {emb_end} exceeds encoded feature count {}",
                            embeds.len() / hidden
                        )));
                    }
                    let is_final = pos == prompt_tokens.len();
                    let (l, c) = self
                        .feed_embeds_chunked(
                            &embeds[emb_cursor * hidden..emb_end * hidden],
                            prompt_total,
                            is_final,
                            on_progress,
                        )
                        .map_err(|e| EngineError::Failed(e.to_string()))?;
                    emb_cursor = emb_end;
                    if c {
                        cancelled = true;
                        break;
                    }
                    if l.is_some() {
                        first_logits = l;
                    }
                } else {
                    let run_start = pos;
                    while pos < span.end && prompt_tokens[pos] != span.placeholder_id {
                        pos += 1;
                    }
                    let is_final = pos == prompt_tokens.len();
                    let (l, c) = self
                        .feed_tokens_chunked(&prompt_tokens[run_start..pos], prompt_total, is_final, on_progress)
                        .map_err(|e| EngineError::Failed(e.to_string()))?;
                    if c {
                        cancelled = true;
                        break;
                    }
                    if l.is_some() {
                        first_logits = l;
                    }
                }
            }
            if cancelled {
                break;
            }
        }
        if !cancelled && pos < prompt_tokens.len() {
            let (l, c) = self
                .feed_tokens_chunked(&prompt_tokens[pos..], prompt_total, true, on_progress)
                .map_err(|e| EngineError::Failed(e.to_string()))?;
            cancelled = c;
            if l.is_some() {
                first_logits = l;
            }
        }
        if cancelled {
            let committed = self.model.cached();
            self.live = if committed > 0 && committed <= prompt_tokens.len() {
                let live_media: Vec<MediaKey> = prepared.media.into_iter().filter(|m| m.end <= committed).collect();
                Some(MuseGlimmerLive { tokens: prompt_tokens[..committed].to_vec(), media: live_media, served: None })
            } else {
                None
            };
            return Ok((
                Finish::Stop,
                Usage {
                    prompt_tokens: prompt_tokens.len(),
                    reused_tokens: reused,
                    prompt_seconds: prompt_started.elapsed().as_secs_f64(),
                    ..Usage::default()
                },
            ));
        }
        let prompt_seconds = prompt_started.elapsed().as_secs_f64();

        let gen_started = Instant::now();
        let mut sampler =
            Sampler::new(self.effective_sampling(request)).with_min_p(request.min_p.unwrap_or(self.options.min_p));
        let greedy_fast = sampler.is_greedy_no_penalty();
        let top_k_fast = sampler.effective_top_k().filter(|&k| k > 1 && k <= 64);

        self.next_call_seq += 1;
        let call_prefix = format!("call_{}", self.next_call_seq);
        let mut reader = MuseGlimmerReplyReader::new(self.tokenizer, self.markers, &request.tools, call_prefix);
        let mut stops = StopFilter::new(&request.stop);

        let mut all_tokens = prompt_tokens.clone();
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut tool_calls: Vec<ToolCall> = Vec::new();
        let mut deltas_buf = Vec::new();
        let mut generated = 0usize;
        let mut sweeps = 1usize;
        let mut guessed = 0usize;
        let mut guessed_right = 0usize;
        let mut hit_turn_end = false;
        let mut hit_stop_string = false;
        let mut listener_gone = false;

        let mut emit_deltas = |deltas: &mut Vec<Delta>,
                               content: &mut String,
                               reasoning: &mut String,
                               tool_calls: &mut Vec<ToolCall>,
                               stopped: &mut bool,
                               gone: &mut bool| {
            for delta in deltas.drain(..) {
                match delta {
                    Delta::Reasoning(text) => {
                        reasoning.push_str(&text);
                        if !sink(Delta::Reasoning(text)) {
                            *gone = true;
                            return;
                        }
                    }
                    Delta::Content(text) => {
                        let (piece, matched) = stops.push(&text);
                        if !piece.is_empty() {
                            content.push_str(&piece);
                            if !sink(Delta::Content(piece)) {
                                *gone = true;
                                return;
                            }
                        }
                        if matched {
                            *stopped = true;
                            return;
                        }
                    }
                    Delta::ToolCall { index, call } => {
                        tool_calls.push(call.clone());
                        if !sink(Delta::ToolCall { index, call }) {
                            *gone = true;
                            return;
                        }
                    }
                }
            }
        };

        let mut cur_tok = if max_new > 0 {
            let logits = first_logits.expect("non-empty prompt tail produces logits");
            Some(sampler.pick(&logits))
        } else {
            None
        };

        let max_spec = self.options.guesses.min(self.model.max_draft());
        let use_spec = self.model.has_drafter() && max_spec > 0;
        let use_adaptive = use_spec && self.options.adaptive_guesses && max_spec >= 15;
        let mut cur_spec = if use_adaptive { 7 } else { max_spec };

        while let Some(tok) = cur_tok.take() {
            generated += 1;
            all_tokens.push(tok);
            reader.push(tok, &mut deltas_buf);
            emit_deltas(
                &mut deltas_buf,
                &mut content,
                &mut reasoning,
                &mut tool_calls,
                &mut hit_stop_string,
                &mut listener_gone,
            );
            if self.markers.is_turn_end(tok) || self.model.cfg().eos_token_ids.contains(&tok) {
                hit_turn_end = true;
                // Commit the turn-ending token into the KV cache so the next turn reuses it cleanly.
                if self.model.cached() < capacity {
                    let _ = self.model.step_no_logits(tok);
                }
                break;
            }
            if hit_stop_string || listener_gone || generated >= max_new {
                if self.model.cached() < capacity {
                    let _ = self.model.step_no_logits(tok);
                }
                break;
            }

            let start_pos = self.model.cached();
            let spec_k = if use_spec {
                cur_spec.min(max_new.saturating_sub(generated)).min(capacity.saturating_sub(start_pos + 1))
            } else {
                0
            };

            sweeps += 1;
            if spec_k > 0 {
                let guesses = self.model.draft_step(tok, spec_k).map_err(|e| EngineError::Failed(e.to_string()))?;
                guessed += guesses.len();
                let mut batch = Vec::with_capacity(1 + guesses.len());
                batch.push(tok);
                batch.extend_from_slice(&guesses);

                let (accepted, bonus) = if greedy_fast {
                    let verified =
                        self.model.verify_batch_argmax(&batch).map_err(|e| EngineError::Failed(e.to_string()))?;
                    let mut acc = 0usize;
                    while acc < guesses.len() && verified[acc] == guesses[acc] {
                        acc += 1;
                    }
                    (acc, verified[acc])
                } else if let Some(top_k) = top_k_fast {
                    let topk_batch =
                        self.model.verify_batch_topk(&batch, top_k).map_err(|e| EngineError::Failed(e.to_string()))?;
                    let mut acc = 0usize;
                    let mut correction = None;
                    for (i, &g) in guesses.iter().enumerate() {
                        let picked = sampler.pick_from_top(&topk_batch[i]);
                        if picked == g {
                            acc += 1;
                        } else {
                            correction = Some(picked);
                            break;
                        }
                    }
                    let next = correction.unwrap_or_else(|| sampler.pick_from_top(&topk_batch[guesses.len()]));
                    (acc, next)
                } else {
                    let logits_batch =
                        self.model.verify_batch_logits(&batch).map_err(|e| EngineError::Failed(e.to_string()))?;
                    let mut acc = 0usize;
                    let mut correction = None;
                    for (i, &g) in guesses.iter().enumerate() {
                        let picked = sampler.pick(&logits_batch[i]);
                        if picked == g {
                            acc += 1;
                        } else {
                            correction = Some(picked);
                            break;
                        }
                    }
                    let next = correction.unwrap_or_else(|| sampler.pick(&logits_batch[guesses.len()]));
                    (acc, next)
                };

                if use_adaptive {
                    if accepted >= 5 {
                        cur_spec = max_spec;
                    } else if cur_spec > 7 && accepted <= 3 {
                        cur_spec = 7;
                    }
                }

                let mut emitted_acc = 0usize;
                let mut stopped_early = false;
                for &g in &guesses[..accepted] {
                    emitted_acc += 1;
                    generated += 1;
                    all_tokens.push(g);
                    reader.push(g, &mut deltas_buf);
                    emit_deltas(
                        &mut deltas_buf,
                        &mut content,
                        &mut reasoning,
                        &mut tool_calls,
                        &mut hit_stop_string,
                        &mut listener_gone,
                    );
                    if self.markers.is_turn_end(g) || self.model.cfg().eos_token_ids.contains(&g) {
                        hit_turn_end = true;
                        stopped_early = true;
                        break;
                    }
                    if hit_stop_string || listener_gone || generated >= max_new {
                        stopped_early = true;
                        break;
                    }
                }
                guessed_right += emitted_acc;
                // Commit `tok` (at `start_pos`) plus all emitted accepted guesses into KV + drafter.
                self.model
                    .commit_verified(start_pos, 1 + emitted_acc)
                    .map_err(|e| EngineError::Failed(e.to_string()))?;
                if stopped_early {
                    break;
                }
                cur_tok = Some(bonus);
            } else {
                let next_tok = if greedy_fast {
                    self.model.step_argmax(tok).map_err(|e| EngineError::Failed(e.to_string()))?
                } else {
                    let logits = self.model.step(tok).map_err(|e| EngineError::Failed(e.to_string()))?;
                    sampler.pick(&logits)
                };
                cur_tok = Some(next_tok);
            }
        }

        if !hit_stop_string && !listener_gone {
            reader.finish(&mut deltas_buf);
            emit_deltas(
                &mut deltas_buf,
                &mut content,
                &mut reasoning,
                &mut tool_calls,
                &mut hit_stop_string,
                &mut listener_gone,
            );
            let tail = stops.finish();
            if !tail.is_empty() && !listener_gone {
                content.push_str(&tail);
                let _ = sink(Delta::Content(tail));
            }
        }
        let generation_seconds = gen_started.elapsed().as_secs_f64();

        if hit_turn_end && self.model.cached() == all_tokens.len() {
            let served = MuseGlimmerServed {
                messages: request.messages.clone(),
                tools: request.tools.clone(),
                effort,
                text: all_tokens.clone(),
                media: prepared.media.clone(),
                content,
                reasoning,
                tool_calls: tool_calls.clone(),
            };
            self.live = Some(MuseGlimmerLive { tokens: all_tokens, media: prepared.media, served: Some(served) });
        } else if self.model.cached() > 0 && self.model.cached() <= all_tokens.len() {
            let committed = self.model.cached();
            let live_media: Vec<MediaKey> = prepared.media.into_iter().filter(|m| m.end <= committed).collect();
            self.live =
                Some(MuseGlimmerLive { tokens: all_tokens[..committed].to_vec(), media: live_media, served: None });
        } else {
            self.live = None;
            self.model.reset();
        }

        let finish = if !tool_calls.is_empty() && (hit_turn_end || hit_stop_string) {
            Finish::ToolCalls
        } else if hit_turn_end || hit_stop_string || listener_gone {
            Finish::Stop
        } else {
            Finish::Length
        };
        let usage = Usage {
            prompt_tokens: prompt_tokens.len(),
            completion_tokens: generated,
            reasoning_tokens: reader.reasoning_tokens(),
            reused_tokens: reused,
            sweeps,
            guessed,
            guessed_right,
            prompt_seconds,
            generation_seconds,
        };
        Ok((finish, usage))
    }
}

/// Searches the recent token history for the longest matching n-gram (`6..=min_ngram`) ending
/// with `anchor` and returns up to `max_drafts` following tokens (when at least 2 tokens follow).
/// Prefers the longest match, breaking ties by most recent occurrence.
fn ngram_suffix_draft(history: &[u32], anchor: u32, max_drafts: usize, min_ngram: usize) -> Vec<u32> {
    if max_drafts < 2 || history.len() < 4 {
        return Vec::new();
    }
    let min_n = min_ngram.clamp(3, 6);
    let len = history.len();
    let window_start = len.saturating_sub(32_768);
    for n in (min_n..=6).rev() {
        let prefix_len = n - 1;
        if len < prefix_len + 3 {
            continue;
        }
        let tail = &history[len - prefix_len..len];
        let earliest = window_start.max(prefix_len);
        // `idx + 2 < len` ensures at least 2 continuation tokens exist after the matched anchor.
        let latest = len - 3;
        if earliest > latest {
            continue;
        }
        for idx in (earliest..=latest).rev() {
            if history[idx] == anchor && &history[idx - prefix_len..idx] == tail {
                let end = (idx + 1 + max_drafts).min(len);
                return history[idx + 1..end].to_vec();
            }
        }
    }
    Vec::new()
}

/// Flat O(1) hash-chained 3-gram index covering the full context window (up to 512K+ tokens)
/// without any 32K scan cap. Every token position `pos >= 2` is chained by `(t[pos-2], t[pos-1],
/// t[pos])` in strictly descending recency order so lookups inspect the newest matches first and
/// finish in microseconds regardless of prompt length.
struct SuffixIndex {
    head: Vec<u32>,
    prev: Vec<u32>,
    mask: usize,
}

impl SuffixIndex {
    const MAX_CHAIN: usize = 64;

    fn new(expected_tokens: usize) -> Self {
        let buckets = (expected_tokens.saturating_mul(2)).next_power_of_two().clamp(4096, 1 << 20);
        Self { head: vec![u32::MAX; buckets], prev: Vec::with_capacity(expected_tokens + 256), mask: buckets - 1 }
    }

    #[inline]
    fn hash3(&self, a: u32, b: u32, c: u32) -> usize {
        let x = (a as u64).wrapping_mul(0x9E37_79B1_85EB_CA87)
            ^ (b as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
            ^ (c as u64).wrapping_mul(0x1656_67B1_9E37_79F9);
        ((x ^ (x >> 32)) as usize) & self.mask
    }

    /// Incrementally indexes any tokens appended to `tokens` since the previous `sync`.
    fn sync(&mut self, tokens: &[u32]) {
        let start = self.prev.len();
        if tokens.len() <= start {
            return;
        }
        self.prev.reserve(tokens.len() - start);
        for pos in start..tokens.len() {
            if pos >= 2 {
                let h = self.hash3(tokens[pos - 2], tokens[pos - 1], tokens[pos]);
                let old = self.head[h];
                self.prev.push(old);
                self.head[h] = pos as u32;
            } else {
                self.prev.push(u32::MAX);
            }
        }
    }

    /// Finds the longest matching n-gram (`min_ngram..=6`) in `history` ending with
    /// `[ctx_tail.., anchor]` across the entire indexed context, breaking ties by most recent
    /// occurrence. Returns up to `max_drafts` continuation tokens when at least 2 follow.
    fn draft(&self, history: &[u32], ctx_tail: &[u32], anchor: u32, max_drafts: usize, min_ngram: usize) -> Vec<u32> {
        let min_n = min_ngram.clamp(3, 6);
        let max_n = 6.min(ctx_tail.len() + 1);
        let len = history.len();
        if max_drafts < 2 || max_n < min_n || len < min_n + 2 || ctx_tail.len() < 2 {
            return Vec::new();
        }
        let tlen = ctx_tail.len();
        let a = ctx_tail[tlen - 2];
        let b = ctx_tail[tlen - 1];
        let mut cur = self.head[self.hash3(a, b, anchor)];
        let latest = len - 3;
        let mut best_n = 0usize;
        let mut best_idx = 0usize;
        let mut inspected = 0usize;

        while cur != u32::MAX && inspected < Self::MAX_CHAIN {
            let idx = cur as usize;
            cur = self.prev[idx];
            if idx > latest || idx < 2 {
                continue;
            }
            inspected += 1;
            if history[idx] != anchor || history[idx - 1] != b || history[idx - 2] != a {
                continue;
            }
            let mut matched = 3usize;
            let cap = max_n.min(idx + 1);
            while matched < cap && history[idx - matched] == ctx_tail[tlen - matched] {
                matched += 1;
            }
            if matched >= min_n && matched > best_n {
                best_n = matched;
                best_idx = idx;
                if best_n == max_n {
                    break;
                }
            }
        }

        if best_n >= min_n {
            let end = (best_idx + 1 + max_drafts).min(len);
            history[best_idx + 1..end].to_vec()
        } else {
            Vec::new()
        }
    }
}

/// Extends a speculative draft vector `ds_toks` up to `max_total` tokens whenever the tail of
/// `[all_tokens.., ds_toks..]` matches a 6-gram anywhere in `sidx` with at least 4 continuation
/// tokens. Strictly lossless because all appended tokens undergo exact target-model verification.
fn extend_draft_with_suffix(sidx: &SuffixIndex, all_tokens: &[u32], ds_toks: &mut Vec<u32>, max_total: usize) {
    let rem = max_total.saturating_sub(ds_toks.len());
    if rem < 4 || ds_toks.is_empty() || all_tokens.len() < 8 {
        return;
    }
    let ds_anchor = *ds_toks.last().expect("checked non-empty");
    let ds_prefix = &ds_toks[..ds_toks.len() - 1];
    let mut tail_buf = [0u32; 5];
    let total_pre = all_tokens.len() + ds_prefix.len();
    let take = total_pre.min(5);
    let start = total_pre - take;
    for (k, slot) in tail_buf[..take].iter_mut().enumerate() {
        let p = start + k;
        *slot = if p < all_tokens.len() { all_tokens[p] } else { ds_prefix[p - all_tokens.len()] };
    }
    let ext = sidx.draft(all_tokens, &tail_buf[..take], ds_anchor, rem, 6);
    if ext.len() >= 4 {
        ds_toks.extend_from_slice(&ext);
    }
}

struct NemoChonkServed {
    messages: Vec<Message>,
    tools: Vec<Tool>,
    effort: NemoChonkEffort,
    text: Vec<u32>,
    media: Vec<MediaKey>,
    content: String,
    reasoning: String,
    tool_calls: Vec<ToolCall>,
}

struct NemoChonkLive {
    tokens: Vec<u32>,
    media: Vec<MediaKey>,
    served: Option<NemoChonkServed>,
}

struct NemoChonkCached {
    snapshot: NemoChonkSnapshot,
    served: Option<NemoChonkServed>,
}

struct NemoChonkPreparedPrompt {
    tokens: Vec<u32>,
    media: Vec<MediaKey>,
    images: Vec<(MediaKey, PreparedNemoChonkImage)>,
}

/// A Mistral 5 Nano / NemoChonk model answering chat requests over any `NemoChonkOps` backend,
/// with bounded host-memory LRU prefix caching (`--cache-mb`) across GDP recurrent states,
/// DSA KV/indexer caches, and MTP state.
pub struct NemoChonkEngine<'t, O: NemoChonkOps> {
    model: NemoChonk<O>,
    vision: Option<Box<dyn NemoChonkVisionEncoder + 't>>,
    max_image_pixels: usize,
    tokenizer: &'t TekkenTokenizer,
    markers: NemoChonkMarkers,
    eos: u32,
    options: Options,
    live: Option<NemoChonkLive>,
    cache: PrefixCache<NemoChonkCached>,
    next_call_seq: u64,
}

impl<'t, O: NemoChonkOps> NemoChonkEngine<'t, O> {
    pub fn new(model: NemoChonk<O>, tokenizer: &'t TekkenTokenizer, options: Options) -> Result<Self, ModelError> {
        let eos = tokenizer.eos_id()?;
        let markers = NemoChonkMarkers::of(tokenizer);
        let cache = PrefixCache::new(options.cache_bytes);
        Ok(Self {
            model,
            vision: None,
            max_image_pixels: DEFAULT_MAX_IMAGE_PIXELS,
            tokenizer,
            markers,
            eos,
            options,
            live: None,
            cache,
            next_call_seq: 0,
        })
    }

    /// Attaches a Pixtral vision encoder for multimodal `image_url` chat requests.
    pub fn with_vision(mut self, vision: Box<dyn NemoChonkVisionEncoder + 't>, max_image_pixels: usize) -> Self {
        self.vision = Some(vision);
        self.max_image_pixels = max_image_pixels;
        self
    }

    pub fn cached_prefixes(&self) -> usize {
        self.cache.len()
    }

    pub fn cache_used_bytes(&self) -> usize {
        self.cache.used_bytes()
    }

    fn matches_served(served: &NemoChonkServed, request: &ChatRequest, effort: NemoChonkEffort) -> bool {
        let n = served.messages.len();
        served.effort == effort
            && served.tools == request.tools
            && request.messages.len() > n + 1
            && request.messages[..n] == served.messages[..]
            && request.messages[n].role == Role::Assistant
            && request.messages[n].content.trim() == served.content.trim()
            && tool_calls_equivalent(&request.messages[n].tool_calls, &served.tool_calls)
            && request.messages[n]
                .reasoning
                .as_deref()
                .filter(|r| !r.is_empty())
                .is_none_or(|r| r.trim() == served.reasoning.trim())
    }

    fn save_snapshot(
        &mut self,
        tokens: Vec<u32>,
        media: Vec<MediaKey>,
        served: Option<NemoChonkServed>,
        reserved_bytes: usize,
    ) {
        let budget = self.cache.budget_bytes();
        if budget == 0 || tokens.is_empty() {
            return;
        }
        let tok_bytes = tokens.len() * std::mem::size_of::<u32>();
        let est_snap = self.model.estimate_snapshot_bytes();
        let est_total = est_snap.saturating_add(tok_bytes);
        if est_total > budget {
            return;
        }
        if est_snap > 0 {
            let pre_evicted = self.cache.evict_to_fit(est_total, reserved_bytes);
            if !pre_evicted.is_empty() {
                drop(pre_evicted);
                trim_host_heap();
            }
        }
        if let Ok(snapshot) = self.model.snapshot() {
            let bytes = snapshot.byte_size().saturating_add(tok_bytes);
            let (stored, evicted) =
                self.cache.insert_with_media_evicting(tokens, media, NemoChonkCached { snapshot, served }, bytes);
            if !stored || !evicted.is_empty() {
                drop(evicted);
                trim_host_heap();
            }
        }
    }

    fn flush_live(&mut self, reserved_bytes: usize) {
        if let Some(live) = self.live.take() {
            if self.model.cached() == live.tokens.len() {
                self.save_snapshot(live.tokens, live.media, live.served, reserved_bytes);
            }
        }
    }

    fn prepare_prompt(
        &self,
        request: &ChatRequest,
        effort: NemoChonkEffort,
    ) -> Result<NemoChonkPreparedPrompt, EngineError> {
        let vis_cfg = self.vision.as_ref().map(|v| v.vision_cfg());
        let max_image_pixels = self.max_image_pixels;

        let live_served =
            self.live.as_ref().and_then(|l| l.served.as_ref()).filter(|s| Self::matches_served(s, request, effort));
        let cache_served = self
            .cache
            .find_best(|entry| entry.state.served.as_ref().is_some_and(|s| Self::matches_served(s, request, effort)))
            .and_then(|idx| self.cache.get(idx))
            .and_then(|entry| entry.state.served.as_ref());

        let matched = match (live_served, cache_served) {
            (Some(l), Some(c)) if l.text.len() >= c.text.len() => Some(l),
            (Some(_), Some(c)) => Some(c),
            (Some(l), None) => Some(l),
            (None, Some(c)) => Some(c),
            (None, None) => None,
        };

        if let Some(served) = matched {
            let n = served.messages.len();
            let tail = &request.messages[n + 1..];
            let first_user = !served.messages.iter().any(|m| m.role == Role::User);
            let mut prepared_images: Vec<PreparedNemoChonkImage> = Vec::new();
            let encoded = encode_nemochonk_more_turns_after_multimodal(
                self.tokenizer,
                vis_cfg.as_ref(),
                tail,
                &request.tools,
                Some(effort),
                first_user,
                served.text.len(),
                |bytes, _sha| {
                    let vcfg = vis_cfg
                        .as_ref()
                        .ok_or_else(|| ModelError::Unsupported("this NemoChonk model has no vision encoder".into()))?;
                    let prep = preprocess_nemochonk_image_bytes(bytes, vcfg, max_image_pixels)?;
                    let dims = (prep.merged_h, prep.merged_w);
                    prepared_images.push(prep);
                    Ok(dims)
                },
            )
            .map_err(|e| EngineError::Refused(e.to_string()))?;

            let mut tokens = served.text.clone();
            tokens.extend(encoded.tokens);
            let mut media = served.media.clone();
            let mut images = Vec::with_capacity(prepared_images.len());
            for (span, prep) in encoded.image_spans.into_iter().zip(prepared_images) {
                let key = MediaKey { start: span.start, end: span.end, sha256: span.sha256 };
                media.push(key);
                images.push((key, prep));
            }
            return Ok(NemoChonkPreparedPrompt { tokens, media, images });
        }

        let mut prepared_images: Vec<PreparedNemoChonkImage> = Vec::new();
        let encoded = encode_nemochonk_chat_multimodal_with_spans(
            self.tokenizer,
            vis_cfg.as_ref(),
            &request.messages,
            &request.tools,
            Some(effort),
            |bytes, _sha| {
                let vcfg = vis_cfg
                    .as_ref()
                    .ok_or_else(|| ModelError::Unsupported("this NemoChonk model has no vision encoder".into()))?;
                let prep = preprocess_nemochonk_image_bytes(bytes, vcfg, max_image_pixels)?;
                let dims = (prep.merged_h, prep.merged_w);
                prepared_images.push(prep);
                Ok(dims)
            },
        )
        .map_err(|e| EngineError::Refused(e.to_string()))?;
        let mut media = Vec::with_capacity(encoded.image_spans.len());
        let mut images = Vec::with_capacity(prepared_images.len());
        for (span, prep) in encoded.image_spans.into_iter().zip(prepared_images) {
            let key = MediaKey { start: span.start, end: span.end, sha256: span.sha256 };
            media.push(key);
            images.push((key, prep));
        }
        Ok(NemoChonkPreparedPrompt { tokens: encoded.tokens, media, images })
    }

    fn effective_sampling(&self, request: &ChatRequest) -> Sampling {
        Sampling {
            temperature: request.temperature.unwrap_or(self.options.temperature),
            top_p: request.top_p.unwrap_or(self.options.top_p),
            top_k: request.top_k.unwrap_or(self.options.top_k),
            presence_penalty: request.presence_penalty.unwrap_or(self.options.presence_penalty),
            seed: request.seed.unwrap_or_else(|| {
                let nanos = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_nanos() as u64);
                nanos ^ self.next_call_seq.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            }),
        }
    }
}

impl<O: NemoChonkOps> Engine for NemoChonkEngine<'_, O> {
    fn name(&self) -> &str {
        &self.options.name
    }

    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            id: self.options.name.clone(),
            context_length: self.model.ops().max_seq(),
            capabilities: ModelCapabilities {
                tools: true,
                vision: self.vision.is_some(),
                video: false,
                reasoning: true,
            },
        }
    }

    fn chat(
        &mut self,
        request: &ChatRequest,
        sink: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<(Finish, Usage), EngineError> {
        self.chat_with_progress(request, &mut || true, sink)
    }

    fn chat_with_progress(
        &mut self,
        request: &ChatRequest,
        on_progress: &mut dyn FnMut() -> bool,
        sink: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<(Finish, Usage), EngineError> {
        let effort = NemoChonkEffort::from_effort(request.effort.unwrap_or(self.options.effort));
        let vis_cfg = self.vision.as_ref().map(|v| v.vision_cfg());
        let prepared = self.prepare_prompt(request, effort)?;
        let prompt_tokens = prepared.tokens;
        let prompt_media = prepared.media;
        if prompt_tokens.is_empty() {
            return Err(EngineError::Refused("prompt encoded to zero tokens".into()));
        }
        let max_seq = self.model.ops().max_seq();
        if prompt_tokens.len() >= max_seq {
            return Err(EngineError::ContextLengthExceeded(format!(
                "prompt ({} tokens) reaches or exceeds context limit ({max_seq})",
                prompt_tokens.len()
            )));
        }

        // Exact-prefix reuse: GDP linear attention is recurrent, so we can continue only when
        // the new prompt strictly extends the exact live or cached token sequence AND every
        // media span inside the prefix has an identical range and SHA-256 digest.
        let live_prefix = self.live.as_ref().and_then(|live| {
            let k = live.tokens.len();
            (k > 0
                && k < prompt_tokens.len()
                && prompt_tokens.starts_with(&live.tokens)
                && media_prefix_matches(k, &live.media, &prompt_media)
                && self.model.cached() == k)
                .then_some(k)
        });
        let cache_idx = self.cache.find_best(|entry| {
            !entry.tokens.is_empty()
                && entry.tokens.len() < prompt_tokens.len()
                && prompt_tokens.starts_with(&entry.tokens)
                && media_prefix_matches(entry.tokens.len(), &entry.media, &prompt_media)
                && entry.state.snapshot.pos == entry.tokens.len()
        });
        let cache_prefix = cache_idx.and_then(|i| self.cache.get(i)).map(|e| e.tokens.len());

        let reused = match (live_prefix, cache_prefix) {
            (Some(l), Some(c)) if l >= c => {
                self.live = None;
                l
            }
            (Some(l), None) => {
                self.live = None;
                l
            }
            (_, Some(_)) => {
                // Remove target entry before flushing live state so a tight cache budget cannot
                // evict the entry we are about to restore (or shift its index).
                let idx = cache_idx.expect("cache_prefix came from cache_idx");
                let entry = self.cache.remove(idx);
                self.flush_live(entry.bytes);
                let n = entry.state.snapshot.pos;
                let restore_res = self.model.restore(&entry.state.snapshot);
                if self.cache.used_bytes().saturating_add(entry.bytes) <= self.cache.budget_bytes() {
                    let (_, evicted) =
                        self.cache.insert_with_media_evicting(entry.tokens, entry.media, entry.state, entry.bytes);
                    if !evicted.is_empty() {
                        drop(evicted);
                        trim_host_heap();
                    }
                } else {
                    drop(entry);
                    trim_host_heap();
                }
                restore_res.map_err(|e| EngineError::Failed(e.to_string()))?;
                n
            }
            (None, None) => {
                self.flush_live(0);
                self.model.reset();
                0
            }
        };
        let mut live_tokens = prompt_tokens[..reused].to_vec();

        let prompt_start = Instant::now();
        // Encode only images that sit after the reused prefix.
        let mut suffix_img_embeds: Vec<f32> = Vec::new();
        let image_token_id = vis_cfg.map(|v| v.image_token_id);
        let d = self.model.cfg().dim;
        if let Some(vision) = self.vision.as_deref() {
            for (span, prep) in &prepared.images {
                if span.start >= reused {
                    let embeds = vision
                        .encode(&prep.patches, prep.grid_h, prep.grid_w)
                        .map_err(|e| EngineError::Failed(e.to_string()))?;
                    suffix_img_embeds.extend_from_slice(&embeds);
                }
            }
        }

        let to_feed = &prompt_tokens[reused..];
        let chunk = self.options.prompt_batch.max(1);
        let mut offset = 0usize;
        let mut img_cursor = 0usize;
        let mut logits = Vec::new();
        while offset < to_feed.len() {
            if !on_progress() {
                // If cancellation landed mid-image, reset live state so `live_media` never straddles a span.
                if !live_tokens.is_empty()
                    && self.model.cached() == live_tokens.len()
                    && !prompt_media.iter().any(|m| m.start < live_tokens.len() && m.end > live_tokens.len())
                {
                    let live_media: Vec<MediaKey> =
                        prompt_media.iter().copied().filter(|m| m.end <= live_tokens.len()).collect();
                    self.live = Some(NemoChonkLive { tokens: live_tokens, media: live_media, served: None });
                } else {
                    self.live = None;
                    self.model.reset();
                }
                return Ok((
                    Finish::Stop,
                    Usage {
                        prompt_tokens: prompt_tokens.len(),
                        reused_tokens: reused,
                        prompt_seconds: prompt_start.elapsed().as_secs_f64(),
                        ..Usage::default()
                    },
                ));
            }
            let end = (offset + chunk).min(to_feed.len());
            let slice = &to_feed[offset..end];
            let is_last = end == to_feed.len();
            let n_img = image_token_id.map_or(0, |id| slice.iter().filter(|&&t| t == id).count());
            if n_img > 0 {
                let id = image_token_id.expect("image_token_id set when n_img > 0");
                let sub = &suffix_img_embeds[img_cursor * d..(img_cursor + n_img) * d];
                img_cursor += n_img;
                if is_last {
                    logits =
                        self.model.step_mixed_batch(slice, id, sub).map_err(|e| EngineError::Failed(e.to_string()))?;
                } else {
                    self.model
                        .step_mixed_batch_no_logits(slice, id, sub)
                        .map_err(|e| EngineError::Failed(e.to_string()))?;
                }
            } else if is_last {
                logits = self.model.step_batch(slice).map_err(|e| EngineError::Failed(e.to_string()))?;
            } else {
                self.model.step_batch_no_logits(slice).map_err(|e| EngineError::Failed(e.to_string()))?;
            }
            live_tokens.extend_from_slice(slice);
            offset = end;
        }
        let prompt_seconds = prompt_start.elapsed().as_secs_f64();

        self.next_call_seq += 1;
        let sampling = self.effective_sampling(request);
        let mut sampler = Sampler::new(sampling).with_min_p(request.min_p.unwrap_or(self.options.min_p));
        let mut reader =
            NemoChonkReplyReader::new(self.tokenizer, self.markers, format!("call_{}", self.next_call_seq));
        let mut stop_filter = StopFilter::new(&request.stop);
        let max_new = request.max_tokens.unwrap_or(max_seq - prompt_tokens.len()).min(max_seq - prompt_tokens.len());

        let gen_start = Instant::now();
        let mut generated = 0usize;
        let mut sweeps = 0usize;
        let mut guessed = 0usize;
        let mut guessed_right = 0usize;
        let mut finish = Finish::Length;
        let mut deltas = Vec::new();
        let mut client_gone = false;
        let mut hit_eos = false;
        let mut hit_stop_string = false;
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut tool_calls: Vec<ToolCall> = Vec::new();

        let mut emit_delta =
            |d: Delta, stop_filter: &mut StopFilter, sink: &mut dyn FnMut(Delta) -> bool| -> (bool, bool) {
                match d {
                    Delta::Content(text) => {
                        let (emit, hit) = stop_filter.push(&text);
                        let mut gone = false;
                        if !emit.is_empty() {
                            content.push_str(&emit);
                            if !sink(Delta::Content(emit)) {
                                gone = true;
                            }
                        }
                        (hit, gone)
                    }
                    Delta::Reasoning(text) => {
                        reasoning.push_str(&text);
                        (false, !sink(Delta::Reasoning(text)))
                    }
                    Delta::ToolCall { index, call } => {
                        tool_calls.push(call.clone());
                        (false, !sink(Delta::ToolCall { index, call }))
                    }
                }
            };

        let mut emit_token = |token: u32,
                              eos: u32,
                              reader: &mut NemoChonkReplyReader<'_>,
                              deltas: &mut Vec<Delta>,
                              stop_filter: &mut StopFilter,
                              sink: &mut dyn FnMut(Delta) -> bool|
         -> (bool, bool, bool) {
            if token == eos {
                return (true, false, false);
            }
            deltas.clear();
            reader.push(token, deltas);
            for d in deltas.drain(..) {
                let (hit, gone) = emit_delta(d, stop_filter, sink);
                if hit || gone {
                    return (false, hit, gone);
                }
            }
            (false, false, false)
        };

        let max_verify = self.model.ops().max_verify_guesses();
        let mtp_depth = if self.options.guesses > 0 && self.model.ops().has_mtp() {
            self.options.guesses.min(max_verify)
        } else {
            0
        };
        let suffix_depth = if self.options.guesses > 0 { max_verify } else { 0 };
        let greedy_fast = sampler.is_greedy_no_penalty();
        let mut suffix_cooldown = 0usize;

        if max_new > 0 {
            let mut anchor = sampler.pick(&logits);
            generated += 1;
            sweeps += 1;
            let (is_eos, hit_stop, gone) =
                emit_token(anchor, self.eos, &mut reader, &mut deltas, &mut stop_filter, sink);
            client_gone = gone;
            if is_eos {
                hit_eos = true;
                finish = Finish::Stop;
                if live_tokens.len() < max_seq && self.model.step_no_logits(anchor).is_ok() {
                    live_tokens.push(anchor);
                }
            } else if hit_stop {
                hit_stop_string = true;
                finish = Finish::Stop;
            } else if !client_gone {
                while generated < max_new && live_tokens.len() < max_seq {
                    let remaining = max_new - generated;
                    let room = max_seq.saturating_sub(live_tokens.len() + 1);
                    let mtp_want = mtp_depth.min(remaining.saturating_sub(1)).min(room);
                    let suffix_want = suffix_depth.min(remaining.saturating_sub(1)).min(room);
                    let want = mtp_want.max(suffix_want);
                    if want == 0 {
                        let next_tok = if greedy_fast {
                            self.model.ops_mut().step_argmax(anchor).map_err(|e| EngineError::Failed(e.to_string()))?
                        } else {
                            logits = self.model.step(anchor).map_err(|e| EngineError::Failed(e.to_string()))?;
                            sampler.pick(&logits)
                        };
                        live_tokens.push(anchor);
                        anchor = next_tok;
                        generated += 1;
                        sweeps += 1;
                        let (e, s, g) = emit_token(anchor, self.eos, &mut reader, &mut deltas, &mut stop_filter, sink);
                        client_gone = g;
                        if e {
                            hit_eos = true;
                            finish = Finish::Stop;
                            if live_tokens.len() < max_seq && self.model.step_no_logits(anchor).is_ok() {
                                live_tokens.push(anchor);
                            }
                            break;
                        }
                        if s {
                            hit_stop_string = true;
                            finish = Finish::Stop;
                            break;
                        }
                        if client_gone {
                            break;
                        }
                        continue;
                    }

                    // Try zero-cost prompt/output n-gram suffix lookup first; require >= 3 tokens
                    // to skip MTP when an MTP head is active, or >= 2 otherwise.
                    let min_ngram = if suffix_cooldown > 0 { 5 } else { 3 };
                    let suffix_min_len = if mtp_want > 0 { 3 } else { 2 };
                    let suffix_drafts = if suffix_want >= suffix_min_len {
                        let cand = ngram_suffix_draft(&live_tokens, anchor, suffix_want, min_ngram);
                        if cand.len() >= suffix_min_len {
                            cand
                        } else {
                            Vec::new()
                        }
                    } else {
                        Vec::new()
                    };
                    let used_suffix = !suffix_drafts.is_empty();
                    let drafts = if used_suffix {
                        suffix_drafts
                    } else if mtp_want > 0 {
                        self.model
                            .ops_mut()
                            .draft_mtp_adaptive(anchor, mtp_want)
                            .map_err(|e| EngineError::Failed(e.to_string()))?
                    } else {
                        Vec::new()
                    };
                    if drafts.is_empty() {
                        let next_tok = if greedy_fast {
                            self.model.ops_mut().step_argmax(anchor).map_err(|e| EngineError::Failed(e.to_string()))?
                        } else {
                            logits = self.model.step(anchor).map_err(|e| EngineError::Failed(e.to_string()))?;
                            sampler.pick(&logits)
                        };
                        live_tokens.push(anchor);
                        anchor = next_tok;
                        generated += 1;
                        sweeps += 1;
                        let (e, s, g) = emit_token(anchor, self.eos, &mut reader, &mut deltas, &mut stop_filter, sink);
                        client_gone = g;
                        if e || s || g {
                            if e {
                                hit_eos = true;
                                finish = Finish::Stop;
                                if live_tokens.len() < max_seq && self.model.step_no_logits(anchor).is_ok() {
                                    live_tokens.push(anchor);
                                }
                            } else if s {
                                hit_stop_string = true;
                                finish = Finish::Stop;
                            }
                            break;
                        }
                        continue;
                    }

                    let mut verify_tokens = Vec::with_capacity(1 + drafts.len());
                    verify_tokens.push(anchor);
                    verify_tokens.extend_from_slice(&drafts);

                    let mut accepted = 0usize;
                    let mut bonus_opt: Option<u32> = None;
                    let mut accepted_hit_eos = false;
                    if greedy_fast {
                        let verified = self
                            .model
                            .ops_mut()
                            .verify_batch_argmax(&verify_tokens)
                            .map_err(|e| EngineError::Failed(e.to_string()))?;
                        for (j, &d) in drafts.iter().enumerate() {
                            let picked = verified[j];
                            if picked == d {
                                accepted += 1;
                                if picked == self.eos {
                                    accepted_hit_eos = true;
                                    break;
                                }
                            } else {
                                bonus_opt = Some(picked);
                                break;
                            }
                        }
                        if !accepted_hit_eos && bonus_opt.is_none() {
                            bonus_opt = Some(verified[accepted]);
                        }
                    } else if let Some(near_rows) = match sampler.near_reach_delta() {
                        Some(delta) => self
                            .model
                            .ops_mut()
                            .verify_batch_near(&verify_tokens, delta)
                            .map_err(|e| EngineError::Failed(e.to_string()))?,
                        None => None,
                    } {
                        for (j, &d) in drafts.iter().enumerate() {
                            let picked = sampler.pick_from_top(&near_rows[j]);
                            if picked == d {
                                accepted += 1;
                                if picked == self.eos {
                                    accepted_hit_eos = true;
                                    break;
                                }
                            } else {
                                bonus_opt = Some(picked);
                                break;
                            }
                        }
                        if !accepted_hit_eos && bonus_opt.is_none() {
                            bonus_opt = Some(sampler.pick_from_top(&near_rows[accepted]));
                        }
                    } else {
                        let verify_logits = self
                            .model
                            .ops_mut()
                            .verify_batch(&verify_tokens)
                            .map_err(|e| EngineError::Failed(e.to_string()))?;
                        for (j, &d) in drafts.iter().enumerate() {
                            let picked = sampler.pick(&verify_logits[j]);
                            if picked == d {
                                accepted += 1;
                                if picked == self.eos {
                                    accepted_hit_eos = true;
                                    break;
                                }
                            } else {
                                bonus_opt = Some(picked);
                                break;
                            }
                        }
                        if !accepted_hit_eos && bonus_opt.is_none() {
                            bonus_opt = Some(sampler.pick(&verify_logits[accepted]));
                        }
                    }
                    sweeps += 1;
                    guessed += drafts.len();
                    let bonus = if accepted_hit_eos { None } else { bonus_opt };
                    guessed_right += accepted;
                    if used_suffix {
                        if accepted >= 2 {
                            suffix_cooldown = 0;
                        } else if accepted == 0 {
                            suffix_cooldown = 4;
                        } else {
                            suffix_cooldown = suffix_cooldown.saturating_sub(1);
                        }
                    } else {
                        suffix_cooldown = suffix_cooldown.saturating_sub(1);
                    }
                    self.model.ops_mut().commit_verified(accepted).map_err(|e| EngineError::Failed(e.to_string()))?;
                    live_tokens.extend_from_slice(&verify_tokens[..=accepted]);

                    let mut done = false;
                    for &tok in &drafts[..accepted] {
                        generated += 1;
                        let (e, s, g) = emit_token(tok, self.eos, &mut reader, &mut deltas, &mut stop_filter, sink);
                        client_gone = g;
                        if e || s || g || generated == max_new {
                            if e {
                                hit_eos = true;
                                finish = Finish::Stop;
                            } else if s {
                                hit_stop_string = true;
                                finish = Finish::Stop;
                            }
                            done = true;
                            break;
                        }
                    }
                    if done {
                        break;
                    }
                    if let Some(b_tok) = bonus {
                        generated += 1;
                        let (e, s, g) = emit_token(b_tok, self.eos, &mut reader, &mut deltas, &mut stop_filter, sink);
                        client_gone = g;
                        if e {
                            hit_eos = true;
                            finish = Finish::Stop;
                            if live_tokens.len() < max_seq && self.model.step_no_logits(b_tok).is_ok() {
                                live_tokens.push(b_tok);
                            }
                            break;
                        }
                        if s || g {
                            if s {
                                hit_stop_string = true;
                                finish = Finish::Stop;
                            }
                            break;
                        }
                        anchor = b_tok;
                    }
                }
            }
        }

        if !client_gone {
            deltas.clear();
            reader.finish(&mut deltas);
            let mut stopped = false;
            for d in deltas.drain(..) {
                let (hit, gone) = emit_delta(d, &mut stop_filter, sink);
                if gone {
                    client_gone = true;
                    break;
                }
                if hit {
                    hit_stop_string = true;
                    finish = Finish::Stop;
                    stopped = true;
                    break;
                }
            }
            if !stopped && !client_gone {
                let tail = stop_filter.finish();
                if !tail.is_empty() {
                    content.push_str(&tail);
                    let _ = sink(Delta::Content(tail));
                }
            }
        }

        if !live_tokens.is_empty() && self.model.cached() == live_tokens.len() {
            let served = if hit_eos && !hit_stop_string && !client_gone && live_tokens.last() == Some(&self.eos) {
                Some(NemoChonkServed {
                    messages: request.messages.clone(),
                    tools: request.tools.clone(),
                    effort,
                    text: live_tokens.clone(),
                    media: prompt_media.clone(),
                    content,
                    reasoning,
                    tool_calls,
                })
            } else {
                None
            };
            self.live = Some(NemoChonkLive { tokens: live_tokens, media: prompt_media, served });
        } else {
            self.live = None;
            self.model.reset();
        }

        if finish == Finish::Stop && reader.has_tool_calls() {
            finish = Finish::ToolCalls;
        }
        let generation_seconds = gen_start.elapsed().as_secs_f64();
        let usage = Usage {
            prompt_tokens: prompt_tokens.len(),
            completion_tokens: generated,
            reasoning_tokens: reader.reasoning_tokens(),
            reused_tokens: reused,
            sweeps,
            guessed,
            guessed_right,
            prompt_seconds,
            generation_seconds,
        };
        Ok((finish, usage))
    }
}

#[derive(Clone)]
struct Ling3Served {
    messages: Vec<Message>,
    tools: Vec<Tool>,
    thinking: bool,
    text: Vec<u32>,
    media: Vec<MediaKey>,
    content: String,
    reasoning: String,
    tool_calls: Vec<ToolCall>,
}

struct Ling3Live {
    tokens: Vec<u32>,
    media: Vec<MediaKey>,
    served: Option<Ling3Served>,
}

struct Ling3Cached {
    snapshot: Ling3Snapshot,
    served: Option<Ling3Served>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Ling3VisCacheKey {
    sha256: [u8; 32],
    max_pixels: usize,
    max_frames: usize,
}

struct Ling3VisCacheEntry {
    key: Ling3VisCacheKey,
    grid: GridThw,
    embeds_bf16: Vec<u16>,
    bytes: usize,
}

struct Ling3VisCache {
    budget: usize,
    used: usize,
    entries: Vec<Ling3VisCacheEntry>,
}

impl Ling3VisCache {
    fn new(budget: usize) -> Self {
        Self { budget, used: 0, entries: Vec::new() }
    }

    fn get_f32(&mut self, key: &Ling3VisCacheKey) -> Option<(GridThw, Vec<f32>)> {
        let pos = self.entries.iter().position(|e| &e.key == key)?;
        let last = self.entries.len() - 1;
        if pos != last {
            let entry = self.entries.remove(pos);
            self.entries.push(entry);
        }
        let e = self.entries.last().expect("non-empty");
        Some((e.grid, e.embeds_bf16.iter().map(|&b| bf16_to_f32(b)).collect()))
    }

    fn insert(&mut self, key: Ling3VisCacheKey, grid: GridThw, embeds_f32: &[f32]) {
        if self.budget == 0 || embeds_f32.is_empty() {
            return;
        }
        let bytes = embeds_f32.len() * std::mem::size_of::<u16>();
        if bytes > self.budget {
            return;
        }
        if let Some(pos) = self.entries.iter().position(|e| e.key == key) {
            let old = self.entries.remove(pos);
            self.used = self.used.saturating_sub(old.bytes);
        }
        while self.used.saturating_add(bytes) > self.budget && !self.entries.is_empty() {
            let old = self.entries.remove(0);
            self.used = self.used.saturating_sub(old.bytes);
        }
        let embeds_bf16: Vec<u16> = embeds_f32.iter().map(|&v| f32_to_bf16_rne(v)).collect();
        self.used += bytes;
        self.entries.push(Ling3VisCacheEntry { key, grid, embeds_bf16, bytes });
    }
}

struct Ling3PreparedPrompt {
    tokens: Vec<u32>,
    media: Vec<MediaKey>,
    images: Vec<(MediaKey, PreprocessedImage)>,
    videos: Vec<(MediaKey, PreprocessedVideo)>,
}

/// A Ling-3.3-flash model answering OpenAI-compatible chat requests, with prefix caching over
/// KDA recurrent/conv states and CSA MLA/indexer caches, multimodal image/video encoding with
/// 3D interleaved mRoPE, and lossless DSpark / n-gram suffix speculation.
pub struct Ling3Engine<'t, M: Ling3Ops> {
    model: M,
    tokenizer: &'t Tokenizer,
    vision: Option<Box<dyn VisionEncoder + 't>>,
    image_prep: Option<Qwen4ImagePreprocessorConfig>,
    video_prep: Option<Qwen4VideoPreprocessorConfig>,
    markers: Ling3Markers,
    eos: u32,
    options: Options,
    live: Option<Ling3Live>,
    cache: PrefixCache<Ling3Cached>,
    vis_cache: Ling3VisCache,
    requests: u64,
}

impl<'t, M: Ling3Ops> Ling3Engine<'t, M> {
    pub fn new(model: M, tokenizer: &'t Tokenizer, options: Options) -> Self {
        let eos = model.config().eos_token_id;
        let markers = Ling3Markers::of(tokenizer);
        let cache = PrefixCache::new(options.cache_bytes);
        let vis_budget = (options.cache_bytes / 4).min(MAX_IMAGE_EMBED_CACHE_BYTES);
        Self {
            model,
            tokenizer,
            vision: None,
            image_prep: None,
            video_prep: None,
            markers,
            eos,
            options,
            live: None,
            cache,
            vis_cache: Ling3VisCache::new(vis_budget),
            requests: 0,
        }
    }

    /// Attaches a vision encoder and image preprocessor so the engine accepts inline
    /// `image_url`, `input_image`, `video_url`, and `video` content parts.
    pub fn with_vision(
        mut self,
        vision: Box<dyn VisionEncoder + 't>,
        image_prep: Qwen4ImagePreprocessorConfig,
    ) -> Self {
        let vis_cfg = vision.config();
        self.vision = Some(vision);
        self.image_prep = Some(image_prep);
        if self.video_prep.is_none() {
            self.video_prep = Some(Qwen4VideoPreprocessorConfig::default_for(&vis_cfg));
        }
        self
    }

    /// Overrides the video preprocessor configuration (e.g. `--max-video-frames`).
    pub fn with_video_prep(mut self, video_prep: Qwen4VideoPreprocessorConfig) -> Self {
        self.video_prep = Some(video_prep);
        self
    }

    pub fn cached_prefixes(&self) -> usize {
        self.cache.len()
    }

    fn matches_served(served: &Ling3Served, request: &ChatRequest, thinking: bool) -> bool {
        let n = served.messages.len();
        served.thinking == thinking
            && served.tools == request.tools
            && request.messages.len() > n
            && request.messages[..n] == served.messages[..]
            && request.messages[n].role == Role::Assistant
            && request.messages[n].content.trim() == served.content.trim()
            && request.messages[n].tool_calls == served.tool_calls
            && request.messages[n]
                .reasoning
                .as_deref()
                .filter(|r| !r.is_empty())
                .is_none_or(|r| r.trim() == served.reasoning.trim())
    }

    fn evict_entries(&mut self, evicted: Vec<crate::cache::CacheEntry<Ling3Cached>>) {
        if evicted.is_empty() {
            return;
        }
        let ids: Vec<u64> = evicted.iter().map(|e| e.state.snapshot.id).collect();
        drop(evicted);
        trim_host_heap();
        for id in ids {
            let _ = self.model.evict_snapshot(id);
        }
    }

    fn save_snapshot(
        &mut self,
        tokens: Vec<u32>,
        media: Vec<MediaKey>,
        served: Option<Ling3Served>,
        reserved_bytes: usize,
    ) {
        let budget = self.cache.budget_bytes();
        if budget == 0 || tokens.is_empty() {
            return;
        }
        let est_bytes = self.model.estimate_snapshot_bytes() + tokens.len() * std::mem::size_of::<u32>();
        if est_bytes > budget {
            return;
        }
        let pre_evicted = self.cache.evict_to_fit(est_bytes, reserved_bytes);
        self.evict_entries(pre_evicted);
        if let Ok(snapshot) = self.model.snapshot() {
            let snap_id = snapshot.id;
            let bytes = snapshot.byte_size() + tokens.len() * std::mem::size_of::<u32>();
            if bytes > budget {
                drop(snapshot);
                trim_host_heap();
                let _ = self.model.evict_snapshot(snap_id);
                return;
            }
            let pre_evicted = self.cache.evict_to_fit(bytes, reserved_bytes);
            self.evict_entries(pre_evicted);
            let (stored, evicted) =
                self.cache.insert_with_media_evicting(tokens, media, Ling3Cached { snapshot, served }, bytes);
            if !stored {
                trim_host_heap();
                let _ = self.model.evict_snapshot(snap_id);
            }
            self.evict_entries(evicted);
        }
    }

    fn flush_live(&mut self, reserved_bytes: usize) {
        if let Some(live) = self.live.take() {
            if self.model.pos() == live.tokens.len() {
                self.save_snapshot(live.tokens, live.media, live.served, reserved_bytes);
            }
        }
    }

    fn prepare_prompt(&self, request: &ChatRequest, thinking: bool) -> Result<Ling3PreparedPrompt, EngineError> {
        let has_media = request.messages.iter().any(Message::has_media);
        if has_media && (self.vision.is_none() || self.image_prep.is_none()) {
            return Err(EngineError::Refused("this Ling-3.3 model has no vision encoder".into()));
        }
        let opts = Ling3ChatOptions { enable_thinking: thinking, ..Default::default() };
        let live_served =
            self.live.as_ref().and_then(|l| l.served.as_ref()).filter(|s| Self::matches_served(s, request, thinking));
        let cache_served = self
            .cache
            .find_best(|entry| entry.state.served.as_ref().is_some_and(|s| Self::matches_served(s, request, thinking)))
            .and_then(|idx| self.cache.get(idx))
            .and_then(|entry| entry.state.served.as_ref());
        let matched = match (live_served, cache_served) {
            (Some(l), Some(c)) if l.text.len() >= c.text.len() => Some(l),
            (Some(_), Some(c)) => Some(c),
            (Some(l), None) => Some(l),
            (None, Some(c)) => Some(c),
            (None, None) => None,
        };
        if let Some(served) = matched {
            let n = served.messages.len();
            let tail_msgs = &request.messages[n + 1..];
            if !tail_msgs.iter().any(Message::has_media) {
                let more =
                    encode_ling3_more_turns_after(self.tokenizer, &request.messages, n + 1, &request.tools, opts)
                        .map_err(refused)?;
                let mut tokens = served.text.clone();
                tokens.extend(more);
                return Ok(Ling3PreparedPrompt {
                    tokens,
                    media: served.media.clone(),
                    images: Vec::new(),
                    videos: Vec::new(),
                });
            }
            let prep_cfg = self.image_prep.as_ref().expect("checked above");
            let video_cfg = self.video_prep.as_ref().expect("video_prep initialized with vision");
            let mut decoded_images = Vec::new();
            let mut decoded_videos = Vec::new();
            let encoded = encode_ling3_more_turns_after_multimodal(
                self.tokenizer,
                &request.messages,
                n + 1,
                opts,
                served.text.len(),
                |bytes, _sha| {
                    let prep = preprocess_image_bytes(bytes, prep_cfg)?;
                    let n_tok = prep.num_tokens;
                    decoded_images.push(prep);
                    Ok(n_tok)
                },
                |source, _sha| {
                    let prep = match source {
                        VideoSource::Container { bytes, extension } => {
                            preprocess_video_container_bytes(bytes, extension, video_cfg)?
                        }
                        VideoSource::Frames { frames, fps_bits } => {
                            let fps = fps_bits.map(f64::from_bits);
                            let slices: Vec<&[u8]> = frames.iter().map(Vec::as_slice).collect();
                            preprocess_video_frame_bytes(&slices, fps, video_cfg)?
                        }
                    };
                    let layout = VideoPromptLayout {
                        tokens_per_group: prep.tokens_per_group,
                        timestamps: prep.timestamps.clone(),
                    };
                    decoded_videos.push(prep);
                    Ok(layout)
                },
            )
            .map_err(refused)?;
            let mut tokens = served.text.clone();
            tokens.extend(encoded.tokens);
            let mut media = served.media.clone();
            let mut images = Vec::with_capacity(decoded_images.len());
            for (span, prep) in encoded.image_spans.into_iter().zip(decoded_images) {
                let key = MediaKey { start: span.start, end: span.end, sha256: span.sha256 };
                media.push(key);
                images.push((key, prep));
            }
            let mut videos = Vec::with_capacity(decoded_videos.len());
            for (span, prep) in encoded.video_spans.into_iter().zip(decoded_videos) {
                let key = MediaKey { start: span.start, end: span.end, sha256: span.sha256 };
                media.push(key);
                videos.push((key, prep));
            }
            media.sort_by_key(|k| k.start);
            return Ok(Ling3PreparedPrompt { tokens, media, images, videos });
        }

        if !has_media {
            let tokens = encode_ling3_chat(self.tokenizer, &request.messages, &request.tools, opts).map_err(refused)?;
            return Ok(Ling3PreparedPrompt { tokens, media: Vec::new(), images: Vec::new(), videos: Vec::new() });
        }

        let prep_cfg = self.image_prep.as_ref().expect("checked above");
        let video_cfg = self.video_prep.as_ref().expect("video_prep initialized with vision");
        let mut decoded_images = Vec::new();
        let mut decoded_videos = Vec::new();
        let encoded = encode_ling3_chat_multimodal(
            self.tokenizer,
            &request.messages,
            &request.tools,
            opts,
            0,
            |bytes, _sha| {
                let prep = preprocess_image_bytes(bytes, prep_cfg)?;
                let n_tok = prep.num_tokens;
                decoded_images.push(prep);
                Ok(n_tok)
            },
            |source, _sha| {
                let prep = match source {
                    VideoSource::Container { bytes, extension } => {
                        preprocess_video_container_bytes(bytes, extension, video_cfg)?
                    }
                    VideoSource::Frames { frames, fps_bits } => {
                        let fps = fps_bits.map(f64::from_bits);
                        let slices: Vec<&[u8]> = frames.iter().map(Vec::as_slice).collect();
                        preprocess_video_frame_bytes(&slices, fps, video_cfg)?
                    }
                };
                let layout =
                    VideoPromptLayout { tokens_per_group: prep.tokens_per_group, timestamps: prep.timestamps.clone() };
                decoded_videos.push(prep);
                Ok(layout)
            },
        )
        .map_err(refused)?;
        let mut media = Vec::with_capacity(decoded_images.len() + decoded_videos.len());
        let mut images = Vec::with_capacity(decoded_images.len());
        for (span, prep) in encoded.image_spans.into_iter().zip(decoded_images) {
            let key = MediaKey { start: span.start, end: span.end, sha256: span.sha256 };
            media.push(key);
            images.push((key, prep));
        }
        let mut videos = Vec::with_capacity(decoded_videos.len());
        for (span, prep) in encoded.video_spans.into_iter().zip(decoded_videos) {
            let key = MediaKey { start: span.start, end: span.end, sha256: span.sha256 };
            media.push(key);
            videos.push((key, prep));
        }
        media.sort_by_key(|k| k.start);
        Ok(Ling3PreparedPrompt { tokens: encoded.tokens, media, images, videos })
    }

    fn feed(
        &mut self,
        prompt: &Ling3PreparedPrompt,
        on_progress: &mut dyn FnMut() -> bool,
    ) -> Result<(Vec<f32>, usize, bool), ModelError> {
        let tokens = &prompt.tokens;
        let live_exact = self.live.as_ref().is_some_and(|l| {
            self.model.pos() == l.tokens.len()
                && l.tokens.len() < tokens.len()
                && tokens.starts_with(&l.tokens)
                && media_prefix_matches(l.tokens.len(), &l.media, &prompt.media)
        });
        let best_cached = self.cache.find_best(|entry| {
            entry.tokens.len() < tokens.len()
                && tokens.starts_with(&entry.tokens)
                && media_prefix_matches(entry.tokens.len(), &entry.media, &prompt.media)
        });
        let live_len = if live_exact { self.live.as_ref().map_or(0, |l| l.tokens.len()) } else { 0 };
        let cache_len = best_cached.and_then(|i| self.cache.get(i)).map_or(0, |e| e.tokens.len());

        let start = if live_len >= cache_len && live_len > 0 {
            self.live = None;
            live_len
        } else if let Some(idx) = best_cached {
            let snap_bytes = self.cache.get(idx).map_or(0, |e| e.bytes);
            self.flush_live(snap_bytes);
            let snap = self.cache.touch(idx).state.snapshot.clone();
            let len = snap.pos;
            self.model.restore(&snap)?;
            len
        } else {
            self.flush_live(0);
            self.model.reset();
            0
        };

        let chunk_sz = self.options.prompt_batch.max(1);
        let mut cursor = start;
        let mut logits = Vec::new();
        while cursor < tokens.len() {
            if !on_progress() {
                let live_media = prompt.media.iter().copied().filter(|m| m.end <= cursor).collect();
                self.live = Some(Ling3Live { tokens: tokens[..cursor].to_vec(), media: live_media, served: None });
                return Ok((Vec::new(), start, true));
            }
            let mut end = (cursor + chunk_sz).min(tokens.len());
            // Never split a chunk inside an image or video span so `prefill_multimodal` sees complete spans.
            if let Some(span) = prompt
                .images
                .iter()
                .map(|(m, _)| *m)
                .chain(prompt.videos.iter().map(|(m, _)| *m))
                .find(|m| m.start < end && m.end > end)
            {
                end = if span.start > cursor { span.start } else { span.end };
            }

            let chunk_toks = &tokens[cursor..end];
            let chunk_imgs: Vec<&(MediaKey, PreprocessedImage)> =
                prompt.images.iter().filter(|(m, _)| m.start >= cursor && m.end <= end).collect();
            let chunk_vids: Vec<&(MediaKey, PreprocessedVideo)> =
                prompt.videos.iter().filter(|(m, _)| m.start >= cursor && m.end <= end).collect();

            if !chunk_imgs.is_empty() || !chunk_vids.is_empty() {
                let vision = self
                    .vision
                    .as_deref()
                    .ok_or_else(|| ModelError::Unsupported("this Ling-3.3 model has no vision encoder".into()))?;
                let max_px = self.image_prep.as_ref().map_or(0, |p| p.max_pixels);
                let max_fr = self.video_prep.as_ref().map_or(0, |p| p.max_frames);
                let cfg = self.model.config().clone();
                let mut ordered: Vec<(usize, bool, usize)> = Vec::with_capacity(chunk_imgs.len() + chunk_vids.len());
                for (i, (m, _)) in chunk_imgs.iter().enumerate() {
                    ordered.push((m.start, false, i));
                }
                for (i, (m, _)) in chunk_vids.iter().enumerate() {
                    ordered.push((m.start, true, i));
                }
                ordered.sort_by_key(|&(pos, _, _)| pos);

                let mut visual_embeds = Vec::new();
                let mut img_grids = Vec::new();
                let mut vid_grids = Vec::new();
                for &(_, is_vid, idx) in &ordered {
                    if !is_vid {
                        let (m, prep) = chunk_imgs[idx];
                        let key = Ling3VisCacheKey { sha256: m.sha256, max_pixels: max_px, max_frames: 0 };
                        let emb = if let Some((g, cached)) = self.vis_cache.get_f32(&key) {
                            img_grids.push(g);
                            cached
                        } else {
                            let emb = vision.encode(&prep.patches, &[prep.grid])?;
                            self.vis_cache.insert(key, prep.grid, &emb);
                            img_grids.push(prep.grid);
                            emb
                        };
                        visual_embeds.extend_from_slice(&emb);
                    } else {
                        let (m, prep) = chunk_vids[idx];
                        let key = Ling3VisCacheKey { sha256: m.sha256, max_pixels: max_px, max_frames: max_fr };
                        let emb = if let Some((g, cached)) = self.vis_cache.get_f32(&key) {
                            vid_grids.push(g);
                            cached
                        } else {
                            let emb = vision.encode(&prep.patches, &[prep.grid])?;
                            self.vis_cache.insert(key, prep.grid, &emb);
                            vid_grids.push(prep.grid);
                            emb
                        };
                        visual_embeds.extend_from_slice(&emb);
                    }
                }
                let (rope_positions, _) = compute_ling3_mrope_positions(
                    chunk_toks,
                    &cfg,
                    &img_grids,
                    &vid_grids,
                    self.model.rope_pos() as usize,
                )?;
                let want_logits = end == tokens.len();
                let out = self.model.prefill_multimodal(chunk_toks, &visual_embeds, &rope_positions, want_logits)?;
                if want_logits {
                    logits = out;
                }
            } else if end < tokens.len() {
                self.model.prefill_chunk(chunk_toks)?;
            } else {
                logits = self.model.prefill(chunk_toks)?;
            }
            cursor = end;
        }
        Ok((logits, start, false))
    }

    pub fn into_model(self) -> M {
        self.model
    }
}

/// Default per-turn thinking token cap for Ling-3.3-flash when neither the request nor the
/// server sets an explicit `thinking_budget`. Ling-3.3's native chat template is binary
/// (`detailed thinking on` / `off`), so intermediate `reasoning_effort` levels map to bounded
/// reasoning budgets while `xhigh` / `max` remains unbounded (`0`).
pub(crate) fn ling3_effort_thinking_budget(effort: Effort) -> usize {
    match effort {
        Effort::None => 0,
        Effort::Minimal => 512,
        Effort::Low => 1_536,
        Effort::Medium => 4_096,
        Effort::High => 8_192,
        Effort::XHigh => 0,
    }
}

/// Maximum consecutive post-`</think>` whitespace tokens during which a forced
/// thinking-budget close suppresses immediate EOS and re-opening `<think>`.
const LING3_EMPTY_EOS_GUARD_TOKENS: usize = 16;

fn mask_empty_eos_after_forced_think(logits: &mut [f32], eos: u32, marker_eos: Option<u32>, think_open: Option<u32>) {
    let mut masked = 0usize;
    let mut mask_id = |id: u32| {
        if masked + 1 < logits.len() {
            if let Some(slot) = logits.get_mut(id as usize) {
                if *slot != f32::NEG_INFINITY {
                    *slot = f32::NEG_INFINITY;
                    masked += 1;
                }
            }
        }
    };
    mask_id(eos);
    if let Some(m_eos) = marker_eos {
        mask_id(m_eos);
    }
    if let Some(open) = think_open {
        mask_id(open);
    }
}

fn ling3_has_post_think_output(content: &str, tool_calls: &[ToolCall], reader: &Ling3ReplyReader<'_>) -> bool {
    !tool_calls.is_empty() || content.chars().any(|c| !c.is_whitespace()) || reader.has_pending_output()
}

impl<M: Ling3Ops> Engine for Ling3Engine<'_, M> {
    fn name(&self) -> &str {
        &self.options.name
    }

    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            id: self.options.name.clone(),
            context_length: self.model.max_seq(),
            capabilities: ModelCapabilities {
                tools: true,
                vision: self.vision.is_some(),
                video: self.vision.is_some() && self.video_prep.is_some(),
                reasoning: true,
            },
        }
    }

    fn chat(
        &mut self,
        request: &ChatRequest,
        sink: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<(Finish, Usage), EngineError> {
        self.chat_with_progress(request, &mut || true, sink)
    }

    fn chat_with_progress(
        &mut self,
        request: &ChatRequest,
        on_progress: &mut dyn FnMut() -> bool,
        sink: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<(Finish, Usage), EngineError> {
        self.requests += 1;
        let effort = request.effort.unwrap_or(self.options.effort);
        let thinking = !matches!(effort, Effort::None);
        let prompt = self.prepare_prompt(request, thinking)?;
        let capacity = self.model.max_seq();
        if prompt.tokens.len() >= capacity {
            return Err(EngineError::ContextLengthExceeded(format!(
                "the conversation is {} tokens long, and the context holds {capacity}",
                prompt.tokens.len()
            )));
        }
        let room = capacity - prompt.tokens.len();
        let max_new = request.max_tokens.unwrap_or(room).min(room);
        if max_new == 0 {
            return Err(EngineError::Refused("no new tokens were asked for".into()));
        }

        let started = Instant::now();
        let (logits, reused, cancelled) = self.feed(&prompt, on_progress).map_err(refused)?;
        let prompt_seconds = started.elapsed().as_secs_f64();
        if cancelled {
            return Ok((
                Finish::Stop,
                Usage {
                    prompt_tokens: prompt.tokens.len(),
                    completion_tokens: 0,
                    reused_tokens: reused,
                    prompt_seconds,
                    ..Usage::default()
                },
            ));
        }
        let min_prompt_snap = if self.model.config().num_hidden_layers >= 32 { 128 } else { 1 };
        if reused < prompt.tokens.len() && prompt.tokens.len() >= min_prompt_snap {
            self.save_snapshot(prompt.tokens.clone(), prompt.media.clone(), None, 0);
        }

        let mut sampler = Sampler::new(Sampling {
            temperature: request.temperature.unwrap_or(self.options.temperature),
            top_p: request.top_p.unwrap_or(self.options.top_p),
            top_k: request.top_k.unwrap_or(self.options.top_k),
            presence_penalty: request.presence_penalty.unwrap_or(self.options.presence_penalty),
            seed: request.seed.unwrap_or_else(|| {
                let nanos = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_nanos() as u64);
                nanos ^ self.requests.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            }),
        })
        .with_min_p(request.min_p.unwrap_or(self.options.min_p));
        if thinking {
            sampler.reset_seen_on(self.markers.think_close);
        }

        let thinking_budget = if !thinking {
            0
        } else if let Some(budget) = request.thinking_budget {
            budget
        } else if self.options.thinking_budget > 0 {
            self.options.thinking_budget
        } else {
            ling3_effort_thinking_budget(effort)
        };
        let tools_enabled = !request.tools.is_empty();
        let call_prefix = format!("call_{}", self.requests);
        let mut reader = Ling3ReplyReader::new(self.tokenizer, self.markers, thinking, tools_enabled, call_prefix);
        let mut stops = StopFilter::new(&request.stop);

        let mut all_tokens = prompt.tokens.clone();
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut tool_calls = Vec::new();
        let mut deltas_buf = Vec::new();
        let mut generated = 0usize;
        let mut sweeps = 0usize;
        let mut guessed = 0usize;
        let mut guessed_right = 0usize;
        let mut empty_eos_guard_rem = 0usize;
        let mut stopped = false;
        let mut listener_gone = false;
        let mut hit_eos = false;
        let suffix_depth = if self.options.guesses > 0 { 15 } else { 0 };
        let mut suffix_cooldown = 0usize;
        let mut suffix_idx = if suffix_depth > 0 { Some(SuffixIndex::new(prompt.tokens.len())) } else { None };

        let gen_started = Instant::now();
        let mut emit_deltas = |deltas: &mut Vec<Delta>,
                               content: &mut String,
                               reasoning: &mut String,
                               tool_calls: &mut Vec<ToolCall>,
                               stopped: &mut bool,
                               listener_gone: &mut bool| {
            for delta in deltas.drain(..) {
                if *stopped || *listener_gone {
                    break;
                }
                match delta {
                    Delta::Reasoning(r) => {
                        reasoning.push_str(&r);
                        if !sink(Delta::Reasoning(r)) {
                            *listener_gone = true;
                        }
                    }
                    Delta::Content(text) => {
                        let (ready, hit) = stops.push(&text);
                        *stopped |= hit;
                        if !ready.is_empty() {
                            content.push_str(&ready);
                            if !sink(Delta::Content(ready)) {
                                *listener_gone = true;
                            }
                        }
                    }
                    Delta::ToolCall { index, call } => {
                        tool_calls.push(call.clone());
                        if !sink(Delta::ToolCall { index, call }) {
                            *listener_gone = true;
                        }
                    }
                }
            }
        };

        let mut last_tok = {
            let forced_think_end = thinking_budget > 0
                && reader.in_thinking()
                && reader.reasoning_tokens() >= thinking_budget
                && self.markers.think_close.is_some();
            if forced_think_end {
                empty_eos_guard_rem = LING3_EMPTY_EOS_GUARD_TOKENS;
                self.markers.think_close.expect("checked above")
            } else {
                sampler.pick(&logits)
            }
        };
        generated += 1;
        sweeps += 1;
        all_tokens.push(last_tok);
        reader.push(last_tok, &mut deltas_buf);
        emit_deltas(&mut deltas_buf, &mut content, &mut reasoning, &mut tool_calls, &mut stopped, &mut listener_gone);
        if last_tok == self.eos {
            hit_eos = true;
            if self.model.pos() < capacity {
                let _ = self.model.step(last_tok);
            }
        }

        while generated < max_new && !hit_eos && !stopped && !listener_gone {
            let forced_think_end = thinking_budget > 0
                && reader.in_thinking()
                && reader.reasoning_tokens() >= thinking_budget
                && self.markers.think_close.is_some();
            let guard_empty_eos = empty_eos_guard_rem > 0;
            let rem_think = if thinking_budget > 0 && reader.in_thinking() {
                thinking_budget.saturating_sub(reader.reasoning_tokens())
            } else {
                usize::MAX
            };
            let room_left = capacity.saturating_sub(self.model.pos() + 1);
            let max_rem = max_new.saturating_sub(generated + 1).min(room_left).min(rem_think.saturating_sub(1));
            let suffix_want = if forced_think_end || guard_empty_eos { 0 } else { suffix_depth.min(max_rem) };

            let dspark_block = self.model.dspark_block_size();
            let dspark_want = if forced_think_end || guard_empty_eos || self.options.guesses == 0 {
                0
            } else {
                dspark_block.min(self.options.guesses).min(max_rem)
            };

            if let Some(sidx) = suffix_idx.as_mut() {
                sidx.sync(&all_tokens);
            }
            let suffix_min_match = if dspark_want > 0 { 6 } else { 4 };
            let suffix_min_len = if dspark_want > 0 { 8 } else { 3 };
            let extend_dspark_with_suffix = |ds_toks: &mut Vec<u32>, sidx: Option<&SuffixIndex>| {
                let Some(sidx) = sidx else { return };
                let rem = suffix_want.saturating_sub(ds_toks.len());
                if rem < 4 || ds_toks.is_empty() || all_tokens.len() < 8 {
                    return;
                }
                // Build the 5-token context tail immediately preceding `ds_toks.last()` across
                // `[all_tokens.., ds_toks[..ds_toks.len() - 1]]` and extend on a 6-gram hit with
                // >= 4 continuation tokens (avoiding 2-tile MoE overhead on short boilerplate hits).
                let ds_anchor = *ds_toks.last().expect("checked non-empty");
                let ds_prefix = &ds_toks[..ds_toks.len() - 1];
                let mut tail_buf = [0u32; 5];
                let total_pre = all_tokens.len() + ds_prefix.len();
                let take = total_pre.min(5);
                let start = total_pre - take;
                for (k, slot) in tail_buf[..take].iter_mut().enumerate() {
                    let p = start + k;
                    *slot = if p < all_tokens.len() { all_tokens[p] } else { ds_prefix[p - all_tokens.len()] };
                }
                let ext = sidx.draft(&all_tokens, &tail_buf[..take], ds_anchor, rem, 6);
                if ext.len() >= 4 {
                    ds_toks.extend_from_slice(&ext);
                }
            };
            let (drafts, from_suffix) = if suffix_cooldown == 0
                && suffix_want >= suffix_min_len
                && all_tokens.len() > suffix_min_match
            {
                let hist = &all_tokens[..all_tokens.len() - 1];
                let ctx_tail = &hist[hist.len().saturating_sub(5)..];
                let cand = suffix_idx
                    .as_ref()
                    .map(|s| s.draft(hist, ctx_tail, last_tok, suffix_want, suffix_min_match))
                    .unwrap_or_default();
                if cand.len() >= suffix_min_len {
                    (cand, true)
                } else if dspark_want > 0 {
                    let (mut ds_toks, ds_confs) = self.model.dspark_draft(last_tok, dspark_want).map_err(refused)?;
                    // Keep full draft block when O(1) commit_verified is available (tiled verify
                    // costs nearly the same for 6 vs 3 tokens and reuses one warm CUDA Graph).
                    if !self.model.supports_commit_verified() && ds_toks.len() > 1 && ds_confs.len() == ds_toks.len() {
                        let mut joint = 1.0f32;
                        let mut keep_n = 1usize;
                        for (i, &c) in ds_confs.iter().enumerate() {
                            joint *= c.clamp(0.0, 1.0);
                            if i == 0 || joint >= 0.08 {
                                keep_n = i + 1;
                            } else {
                                break;
                            }
                        }
                        ds_toks.truncate(keep_n);
                    }
                    extend_dspark_with_suffix(&mut ds_toks, suffix_idx.as_ref());
                    (ds_toks, false)
                } else {
                    (Vec::new(), false)
                }
            } else if dspark_want > 0 {
                let (mut ds_toks, ds_confs) = self.model.dspark_draft(last_tok, dspark_want).map_err(refused)?;
                if !self.model.supports_commit_verified() && ds_toks.len() > 1 && ds_confs.len() == ds_toks.len() {
                    let mut joint = 1.0f32;
                    let mut keep_n = 1usize;
                    for (i, &c) in ds_confs.iter().enumerate() {
                        joint *= c.clamp(0.0, 1.0);
                        if i == 0 || joint >= 0.08 {
                            keep_n = i + 1;
                        } else {
                            break;
                        }
                    }
                    ds_toks.truncate(keep_n);
                }
                extend_dspark_with_suffix(&mut ds_toks, suffix_idx.as_ref());
                (ds_toks, false)
            } else {
                (Vec::new(), false)
            };

            if drafts.is_empty() {
                suffix_cooldown = suffix_cooldown.saturating_sub(1);
                let next = if forced_think_end {
                    let _ = self.model.step_greedy(last_tok).map_err(refused)?;
                    empty_eos_guard_rem = LING3_EMPTY_EOS_GUARD_TOKENS;
                    self.markers.think_close.expect("checked above")
                } else if guard_empty_eos {
                    let mut l = self.model.step(last_tok).map_err(refused)?;
                    mask_empty_eos_after_forced_think(&mut l, self.eos, self.markers.eos, self.markers.think_open);
                    sampler.pick(&l)
                } else if sampler.is_greedy_no_penalty() {
                    self.model.step_greedy(last_tok).map_err(refused)?
                } else if let Some(delta) = sampler.near_reach_delta() {
                    match self.model.step_near(last_tok, delta).map_err(refused)? {
                        Some(rows) => sampler.pick_from_top(&rows),
                        None => {
                            let l = self.model.step(last_tok).map_err(refused)?;
                            sampler.pick(&l)
                        }
                    }
                } else {
                    let l = self.model.step(last_tok).map_err(refused)?;
                    sampler.pick(&l)
                };
                sweeps += 1;
                generated += 1;
                all_tokens.push(next);
                reader.push(next, &mut deltas_buf);
                emit_deltas(
                    &mut deltas_buf,
                    &mut content,
                    &mut reasoning,
                    &mut tool_calls,
                    &mut stopped,
                    &mut listener_gone,
                );
                if guard_empty_eos {
                    if ling3_has_post_think_output(&content, &tool_calls, &reader) {
                        empty_eos_guard_rem = 0;
                    } else {
                        empty_eos_guard_rem = empty_eos_guard_rem.saturating_sub(1);
                    }
                }
                last_tok = next;
                if next == self.eos {
                    hit_eos = true;
                    if self.model.pos() < capacity {
                        let _ = self.model.step_greedy(next);
                    }
                }
                continue;
            }

            // Lossless speculative verification with O(1) `commit_verified` when supported and within
            // `verify_cap`, or snapshot + verify_tokens + exact rollback on mismatch otherwise.
            let can_commit = self.model.supports_commit_verified() && (1 + drafts.len()) <= self.model.verify_cap();
            let pre_snap = if can_commit { None } else { Some(self.model.snapshot().map_err(refused)?) };
            let mut verify_seq = Vec::with_capacity(1 + drafts.len());
            verify_seq.push(last_tok);
            verify_seq.extend_from_slice(&drafts);
            let greedy_picks = if sampler.is_greedy_no_penalty() {
                Some(self.model.verify_tokens_greedy(&verify_seq).map_err(refused)?)
            } else {
                None
            };
            let near_rows = if greedy_picks.is_none() {
                match sampler.near_reach_delta() {
                    Some(delta) => self.model.verify_tokens_near(&verify_seq, delta).map_err(refused)?,
                    None => None,
                }
            } else {
                None
            };
            let verified_logits = if greedy_picks.is_none() && near_rows.is_none() {
                Some(self.model.verify_tokens(&verify_seq).map_err(refused)?)
            } else {
                None
            };
            sweeps += 1;
            guessed += drafts.len();

            let mut pick_at = |idx: usize| -> u32 {
                if let Some(picks) = &greedy_picks {
                    picks[idx]
                } else if let Some(rows) = &near_rows {
                    sampler.pick_from_top(&rows[idx])
                } else {
                    sampler.pick(&verified_logits.as_ref().expect("checked")[idx])
                }
            };

            let mut accepted = 0usize;
            let mut bonus_tok = None;
            let mut mismatched = false;
            let mut draft_hit_eos = false;
            for (i, &draft_tok) in drafts.iter().enumerate() {
                if generated + accepted >= max_new {
                    mismatched = true;
                    break;
                }
                let target_tok = pick_at(i);
                if target_tok == draft_tok {
                    accepted += 1;
                    guessed_right += 1;
                    if draft_tok == self.eos {
                        draft_hit_eos = true;
                        break;
                    }
                } else {
                    bonus_tok = Some(target_tok);
                    mismatched = true;
                    break;
                }
            }
            if !mismatched && !draft_hit_eos && generated + accepted < max_new {
                bonus_tok = Some(pick_at(drafts.len()));
            }
            if from_suffix && accepted == 0 {
                suffix_cooldown = 4;
            } else if !from_suffix {
                suffix_cooldown = suffix_cooldown.saturating_sub(1);
            }

            // Commit the accepted prefix (`1 + accepted` tokens): O(1) via `commit_verified` when
            // supported, or snapshot restore + replay otherwise.
            let total_emit = accepted + usize::from(bonus_tok.is_some());
            if can_commit {
                self.model.commit_verified(1 + accepted).map_err(refused)?;
            } else if let Some(pre_snap) = pre_snap {
                if accepted < drafts.len() {
                    self.model.restore(&pre_snap).map_err(refused)?;
                    let mut replay = Vec::with_capacity(1 + accepted);
                    replay.push(last_tok);
                    replay.extend_from_slice(&drafts[..accepted]);
                    let _ = self.model.prefill_greedy(&replay).map_err(refused)?;
                }
                if pre_snap.id != 0 {
                    let _ = self.model.evict_snapshot(pre_snap.id);
                }
            }

            let mut emitted_seq = Vec::with_capacity(total_emit);
            emitted_seq.extend_from_slice(&drafts[..accepted]);
            if let Some(bt) = bonus_tok {
                emitted_seq.push(bt);
            }
            for &tok in &emitted_seq {
                if generated >= max_new || hit_eos || stopped || listener_gone {
                    break;
                }
                generated += 1;
                all_tokens.push(tok);
                reader.push(tok, &mut deltas_buf);
                emit_deltas(
                    &mut deltas_buf,
                    &mut content,
                    &mut reasoning,
                    &mut tool_calls,
                    &mut stopped,
                    &mut listener_gone,
                );
                last_tok = tok;
                if tok == self.eos {
                    hit_eos = true;
                    // Only step `eos` when it came from the uncommitted `bonus_tok`; a drafted
                    // `eos` was already committed by `commit_verified(1 + accepted)`.
                    if self.model.pos() < all_tokens.len() && self.model.pos() < capacity {
                        let _ = self.model.step_greedy(tok);
                    }
                    break;
                }
            }
        }

        if !stopped && !listener_gone {
            reader.finish(&mut deltas_buf);
            emit_deltas(
                &mut deltas_buf,
                &mut content,
                &mut reasoning,
                &mut tool_calls,
                &mut stopped,
                &mut listener_gone,
            );
            let tail = stops.finish();
            if !tail.is_empty() {
                content.push_str(&tail);
                let _ = sink(Delta::Content(tail));
            }
        }

        let decode_seconds = gen_started.elapsed().as_secs_f64();
        let finish = if !tool_calls.is_empty() {
            Finish::ToolCalls
        } else if hit_eos || stopped || listener_gone {
            Finish::Stop
        } else {
            Finish::Length
        };

        let live_pos = self.model.pos();
        let live_served = if hit_eos && live_pos == all_tokens.len() {
            Some(Ling3Served {
                messages: request.messages.clone(),
                tools: request.tools.clone(),
                thinking,
                text: all_tokens.clone(),
                media: prompt.media.clone(),
                content,
                reasoning,
                tool_calls,
            })
        } else {
            None
        };
        if live_pos > 0 && live_pos <= all_tokens.len() {
            let live_media = prompt.media.iter().copied().filter(|m| m.end <= live_pos).collect();
            self.live =
                Some(Ling3Live { tokens: all_tokens[..live_pos].to_vec(), media: live_media, served: live_served });
        } else {
            self.live = None;
        }

        let usage = Usage {
            prompt_tokens: prompt.tokens.len(),
            completion_tokens: generated,
            reasoning_tokens: reader.reasoning_tokens(),
            reused_tokens: reused,
            prompt_seconds,
            generation_seconds: decode_seconds,
            sweeps,
            guessed,
            guessed_right,
        };
        Ok((finish, usage))
    }
}

#[cfg(test)]
mod tests {
    use super::{effective_prefill_chunk, ImageEmbedCache, ImageEmbedKey, INTERLEAVED_PREFILL_CHUNK};
    use dluth_model::deepseek_v41::DeepseekV41VisionConfig;

    #[test]
    fn interleaved_prefill_chunk_caps_when_decoders_are_active() {
        assert_eq!(effective_prefill_chunk(512, false), 512);
        assert_eq!(effective_prefill_chunk(1024, false), 1024);
        assert_eq!(effective_prefill_chunk(512, true), INTERLEAVED_PREFILL_CHUNK);
        assert_eq!(effective_prefill_chunk(1024, true), INTERLEAVED_PREFILL_CHUNK);
        assert_eq!(effective_prefill_chunk(64, true), 64);
        assert_eq!(effective_prefill_chunk(0, true), 1);
    }

    #[test]
    fn image_embed_cache_lru_evicts_respects_zero_budget_and_keys_by_config() {
        let cfg_a = DeepseekV41VisionConfig {
            num_hidden_layers: 2,
            hidden_size: 32,
            num_attention_heads: 4,
            intermediate_size: 64,
            patch_size: 2,
            rope_theta: 10000.0,
            downsample_ratio: 2,
            max_image_tokens: 32,
            min_pixels: 16,
            max_wh_ratio: None,
        };
        let mut cfg_b = cfg_a;
        cfg_b.max_image_tokens = 16;

        // Zero budget disables caching completely.
        let mut zero = ImageEmbedCache::new(0);
        let k1 = ImageEmbedKey::new([1u8; 32], &cfg_a);
        zero.insert(k1, 8, &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(zero.get_num_tokens(&k1), None);
        assert_eq!(zero.get_f32(&k1), None);

        // Budget of 16 bytes fits two 4-element BF16 spans (8 bytes each).
        let mut cache = ImageEmbedCache::new(16);
        let k2 = ImageEmbedKey::new([2u8; 32], &cfg_a);
        let k3 = ImageEmbedKey::new([3u8; 32], &cfg_a);
        let k1_diff_cfg = ImageEmbedKey::new([1u8; 32], &cfg_b);

        cache.insert(k1, 8, &[1.0, 2.0, 3.0, 4.0]);
        cache.insert(k2, 6, &[5.0, 6.0, 7.0, 8.0]);
        assert_eq!(cache.get_num_tokens(&k1), Some(8));
        assert_eq!(cache.get_num_tokens(&k1_diff_cfg), None, "different max_image_tokens must miss");

        // Touch k1 so k2 becomes LRU, then insert k3 -> k2 must be evicted, k1 and k3 remain.
        assert_eq!(cache.get_f32(&k1), Some(vec![1.0, 2.0, 3.0, 4.0]));
        cache.insert(k3, 4, &[9.0, 10.0, 11.0, 12.0]);
        assert_eq!(cache.get_num_tokens(&k2), None, "LRU entry k2 must be evicted");
        assert_eq!(cache.get_num_tokens(&k1), Some(8), "touched entry k1 must stay");
        assert_eq!(cache.get_f32(&k3), Some(vec![9.0, 10.0, 11.0, 12.0]));
    }

    #[test]
    fn nemochonk_engine_answers_tiny_chat_and_reuses_exact_prefix() {
        use crate::api::ChatRequest;
        use crate::engine::{Engine, NemoChonkEngine, Options};
        use dluth_model::inkling::prompt::{Effort, Message, Role};
        use dluth_model::nemochonk::{load_config, NemoChonkCpu, TekkenTokenizer};
        use dluth_model::weights::Weights;
        use std::path::PathBuf;

        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-nemochonk");
        let cfg = load_config(&dir).unwrap();
        let weights = Weights::open_dir(&dir).unwrap();
        let tok = TekkenTokenizer::from_dir(&dir).unwrap();
        let model = NemoChonkCpu::new(cfg, &weights, 128).unwrap();
        let opts =
            Options { name: "tiny-nemochonk".into(), temperature: 0.0, effort: Effort::Low, ..Options::default() };
        let mut engine = NemoChonkEngine::new(model, &tok, opts).unwrap();

        let req1 = ChatRequest {
            model: None,
            messages: vec![Message::text(Role::User, "hi")],
            tools: Vec::new(),
            max_tokens: Some(4),
            temperature: Some(0.0),
            top_p: None,
            top_k: None,
            min_p: None,
            presence_penalty: None,
            thinking_budget: None,
            seed: Some(1),
            stop: Vec::new(),
            stream: false,
            include_usage: true,
            effort: Some(Effort::Low),
        };
        let mut got1 = Vec::new();
        let (_, usage1) = engine
            .chat(&req1, &mut |d| {
                got1.push(d);
                true
            })
            .unwrap();
        assert_eq!(usage1.completion_tokens, 4);
        assert_eq!(usage1.reused_tokens, 0);

        // Second request with the same prompt resets cleanly and produces repeatable output.
        let mut got2 = Vec::new();
        let (_, usage2) = engine
            .chat(&req1, &mut |d| {
                got2.push(d);
                true
            })
            .unwrap();
        assert_eq!(got1, got2, "greedy NemoChonkEngine output must be deterministic");
        assert_eq!(usage2.reused_tokens, 0);

        // Turn 1 with max_tokens=1 leaves the exact prompt live in the recurrent state; a
        // follow-up turn extending that exact prefix must reuse all prompt tokens and match a
        // cold engine bit-for-bit.
        let mut req_turn1 = req1.clone();
        req_turn1.max_tokens = Some(1);
        let (_, u_t1) = engine.chat(&req_turn1, &mut |_| true).unwrap();
        assert_eq!(u_t1.reused_tokens, 0);

        let mut req_turn2 = req1.clone();
        req_turn2.messages = vec![
            Message::text(Role::User, "hi"),
            Message::text(Role::Assistant, "ok"),
            Message::text(Role::User, "more"),
        ];
        let mut warm = Vec::new();
        let (_, u_warm) = engine
            .chat(&req_turn2, &mut |d| {
                warm.push(d);
                true
            })
            .unwrap();
        assert_eq!(u_warm.reused_tokens, u_t1.prompt_tokens, "exact prefix must be reused");

        let cold_model = NemoChonkCpu::new(load_config(&dir).unwrap(), &weights, 128).unwrap();
        let mut cold_engine = NemoChonkEngine::new(
            cold_model,
            &tok,
            Options { name: "tiny-nemochonk".into(), temperature: 0.0, effort: Effort::Low, ..Options::default() },
        )
        .unwrap();
        let mut cold = Vec::new();
        let (_, u_cold) = cold_engine
            .chat(&req_turn2, &mut |d| {
                cold.push(d);
                true
            })
            .unwrap();
        assert_eq!(u_cold.reused_tokens, 0);
        assert_eq!(warm, cold, "prefix-reused continuation must match a cold forward pass");

        // Speculative MTP decoding (guesses = 3) must match guesses = 0 bit-for-bit on both
        // greedy (temperature = 0) and seeded sampled (temperature = 0.8) requests.
        for temp in [0.0f32, 0.8f32] {
            let mut req_s = req1.clone();
            req_s.max_tokens = Some(8);
            req_s.temperature = Some(temp);
            req_s.seed = Some(42);

            let mut e0 = NemoChonkEngine::new(
                NemoChonkCpu::new(load_config(&dir).unwrap(), &weights, 128).unwrap(),
                &tok,
                Options {
                    name: "tiny-nemochonk".into(),
                    guesses: 0,
                    temperature: temp,
                    effort: Effort::Low,
                    ..Options::default()
                },
            )
            .unwrap();
            let mut e3 = NemoChonkEngine::new(
                NemoChonkCpu::new(load_config(&dir).unwrap(), &weights, 128).unwrap(),
                &tok,
                Options {
                    name: "tiny-nemochonk".into(),
                    guesses: 3,
                    temperature: temp,
                    effort: Effort::Low,
                    ..Options::default()
                },
            )
            .unwrap();

            let mut out0 = Vec::new();
            let (_, u0) = e0
                .chat(&req_s, &mut |d| {
                    out0.push(d);
                    true
                })
                .unwrap();
            let mut out3 = Vec::new();
            let (_, u3) = e3
                .chat(&req_s, &mut |d| {
                    out3.push(d);
                    true
                })
                .unwrap();
            assert_eq!(out3, out0, "MTP guesses=3 must match guesses=0 at temp={temp}");
            assert_eq!(u0.guessed, 0);
            assert!(u3.guessed > 0, "MTP guesses=3 must draft tokens at temp={temp}");
        }
    }

    #[test]
    fn ngram_suffix_draft_prefers_longest_and_most_recent_match() {
        use crate::engine::ngram_suffix_draft;

        let history = vec![
            1, 2, 10, 11, 12, 99, 98, 97, // older 3-gram
            8, 9, 10, 11, 12, 40, 41, 42, 43, // 5-gram match
            5, 6, 10, 11, 12, 70, 71, 72, // newer 3-gram
            8, 9, 10, 11, // trailing prefix before anchor=12
        ];
        assert_eq!(ngram_suffix_draft(&history, 12, 7, 3), vec![40, 41, 42, 43, 5, 6, 10]);
        assert_eq!(ngram_suffix_draft(&history, 12, 2, 3), vec![40, 41]);
        assert!(ngram_suffix_draft(&history, 12, 7, 6).is_empty());

        let h2 = vec![10, 11, 12, 1, 2, 3, 10, 11, 12, 7, 8, 9, 99, 10, 11];
        assert_eq!(ngram_suffix_draft(&h2, 12, 5, 3), vec![7, 8, 9, 99, 10]);
        let h3 = vec![10, 11, 12, 10, 11];
        assert_eq!(ngram_suffix_draft(&h3, 12, 5, 3), vec![10, 11]);
        assert!(ngram_suffix_draft(&h3, 12, 1, 3).is_empty());
        let h4 = vec![1, 2, 3, 10, 11];
        assert!(ngram_suffix_draft(&h4, 12, 5, 3).is_empty());
    }

    #[test]
    fn suffix_index_matches_full_context_beyond_32k_and_matches_oracle() {
        use crate::engine::{ngram_suffix_draft, SuffixIndex};

        // 1. Matches oracle identically across longest-match and most-recent tie-breaking cases.
        let history = vec![
            1, 2, 10, 11, 12, 99, 98, 97, // older 3-gram
            8, 9, 10, 11, 12, 40, 41, 42, 43, // 5-gram match
            5, 6, 10, 11, 12, 70, 71, 72, // newer 3-gram
            8, 9, 10, 11, // trailing prefix before anchor=12
        ];
        let mut idx = SuffixIndex::new(history.len());
        idx.sync(&history);
        let tail = &history[history.len() - 5..];
        assert_eq!(idx.draft(&history, tail, 12, 7, 3), ngram_suffix_draft(&history, 12, 7, 3));
        assert_eq!(idx.draft(&history, tail, 12, 2, 3), vec![40, 41]);
        assert!(idx.draft(&history, tail, 12, 7, 6).is_empty());

        // 2. Finds a match placed 100K tokens back (well past the legacy 32K scan cap).
        let mut long_hist: Vec<u32> = (0..100_000u32).map(|i| 1000 + (i % 50_000)).collect();
        let needle = [77, 78, 79, 80, 81];
        let continuation = [901, 902, 903, 904, 905, 906];
        long_hist[40..45].copy_from_slice(&needle);
        long_hist[45..51].copy_from_slice(&continuation);
        // Append the prefix `[77, 78, 79, 80]` at the very end; anchor is `81`.
        long_hist.extend_from_slice(&needle[..4]);
        let mut long_idx = SuffixIndex::new(long_hist.len());
        long_idx.sync(&long_hist);
        assert!(ngram_suffix_draft(&long_hist, 81, 6, 5).is_empty(), "legacy 32K scan cannot see pos 40");
        let got = long_idx.draft(&long_hist, &needle[..4], 81, 6, 5);
        assert_eq!(got, continuation);

        // 3. Incremental `sync` after appending a newer occurrence prefers the newer one.
        let newer = [888, 889, 890];
        long_hist.push(81);
        long_hist.extend_from_slice(&newer);
        long_hist.extend_from_slice(&needle[..4]);
        long_idx.sync(&long_hist);
        let got2 = long_idx.draft(&long_hist, &needle[..4], 81, 6, 5);
        assert_eq!(got2[..3], newer);

        // 4. `extend_draft_with_suffix` extends a short DSpark draft from a 6-gram match > 32K
        //    tokens back and caps at `max_total`.
        let mut hist_1m: Vec<u32> = (0..50_000u32).map(|i| 2000 + (i % 40_000)).collect();
        let pat = [11, 12, 13, 14, 15, 16];
        let tail_ext = [501, 502, 503, 504, 505, 506, 507, 508];
        hist_1m[100..106].copy_from_slice(&pat);
        hist_1m[106..114].copy_from_slice(&tail_ext);
        hist_1m.extend_from_slice(&pat[..3]);
        let mut idx_1m = SuffixIndex::new(hist_1m.len());
        idx_1m.sync(&hist_1m);
        let mut ds = vec![14, 15, 16];
        crate::engine::extend_draft_with_suffix(&idx_1m, &hist_1m, &mut ds, 11);
        assert_eq!(ds, vec![14, 15, 16, 501, 502, 503, 504, 505, 506, 507, 508]);
    }

    #[test]
    fn ling3_engine_hybrid_dspark_suffix_extension_is_lossless() {
        use crate::api::ChatRequest;
        use crate::engine::{Engine, Ling3Engine, Options};
        use dluth_model::inkling::prompt::{Effort, Message, Role};
        use dluth_model::ling3::{Ling3Config, Ling3Ops, Ling3Snapshot};
        use dluth_model::tokenizer::Tokenizer;

        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-ling3");
        let tok = Tokenizer::from_dir(&dir).unwrap();
        let cpu_plain =
            dluth_model::ling3::Ling3Cpu::load(&dir, 128, dluth_model::ling3::Ling3ExpertQuant::Native).unwrap();
        let cpu_hybrid =
            dluth_model::ling3::Ling3Cpu::load(&dir, 128, dluth_model::ling3::Ling3ExpertQuant::Native).unwrap();

        let user_text = "alpha beta gamma delta epsilon zeta";
        let full_prompt = dluth_model::ling3::encode_chat(
            &tok,
            &[Message::text(Role::User, user_text)],
            &[],
            dluth_model::ling3::Ling3ChatOptions { enable_thinking: false, ..Default::default() },
        )
        .unwrap();
        // Force target logits to follow a 16-token span from the user message. Mock DSpark drafts
        // 3 tokens whose tail completes a 6-gram in `full_prompt` with >=4 continuation tokens,
        // triggering hybrid suffix extension in the same verify sweep.
        let guide = full_prompt[4..20].to_vec();
        let prompt_len = full_prompt.len();
        struct HybridMockLing3 {
            inner: dluth_model::ling3::Ling3Cpu,
            prompt_len: usize,
            guide: Vec<u32>,
            dspark_calls: usize,
            max_verify_len: usize,
        }
        impl HybridMockLing3 {
            fn apply_guide(&self, pos_after: usize, logits: &mut [f32]) {
                let step = pos_after.saturating_sub(self.prompt_len);
                if let Some(&t) = self.guide.get(step) {
                    if (t as usize) < logits.len() {
                        logits[t as usize] += 1000.0;
                    }
                }
            }
        }
        impl Ling3Ops for HybridMockLing3 {
            fn config(&self) -> &Ling3Config {
                self.inner.config()
            }
            fn pos(&self) -> usize {
                self.inner.pos()
            }
            fn max_seq(&self) -> usize {
                self.inner.max_seq()
            }
            fn reset(&mut self) {
                self.inner.reset();
            }
            fn step(&mut self, token: u32) -> Result<Vec<f32>, dluth_model::ModelError> {
                let mut l = self.inner.step(token)?;
                self.apply_guide(self.inner.pos(), &mut l);
                Ok(l)
            }
            fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, dluth_model::ModelError> {
                let mut l = self.inner.prefill(tokens)?;
                self.apply_guide(self.inner.pos(), &mut l);
                Ok(l)
            }
            fn verify_tokens(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, dluth_model::ModelError> {
                self.max_verify_len = self.max_verify_len.max(tokens.len());
                let start_pos = self.inner.pos();
                let mut out = self.inner.verify_tokens(tokens)?;
                for (i, l) in out.iter_mut().enumerate() {
                    self.apply_guide(start_pos + i + 1, l);
                }
                Ok(out)
            }
            fn snapshot(&self) -> Result<Ling3Snapshot, dluth_model::ModelError> {
                self.inner.snapshot()
            }
            fn restore(&mut self, snap: &Ling3Snapshot) -> Result<(), dluth_model::ModelError> {
                self.inner.restore(snap)
            }
            fn dspark_block_size(&self) -> usize {
                3
            }
            fn dspark_draft(
                &mut self,
                _last_token: u32,
                max_drafts: usize,
            ) -> Result<(Vec<u32>, Vec<f32>), dluth_model::ModelError> {
                self.dspark_calls += 1;
                let step = self.inner.pos().saturating_sub(self.prompt_len) + 1;
                let end = (step + max_drafts.min(3)).min(self.guide.len());
                if step < end {
                    let toks = self.guide[step..end].to_vec();
                    let confs = vec![0.99; toks.len()];
                    Ok((toks, confs))
                } else {
                    Ok((Vec::new(), Vec::new()))
                }
            }
        }

        let opts_plain = Options {
            name: "tiny-ling3".into(),
            guesses: 0,
            temperature: 0.0,
            effort: Effort::None,
            cache_bytes: 64 * 1024 * 1024,
            ..Options::default()
        };
        let opts_hybrid = Options { guesses: 5, ..opts_plain.clone() };
        let mut e_plain = Ling3Engine::new(
            HybridMockLing3 { inner: cpu_plain, prompt_len, guide: guide.clone(), dspark_calls: 0, max_verify_len: 0 },
            &tok,
            opts_plain,
        );
        let mut e_hybrid = Ling3Engine::new(
            HybridMockLing3 { inner: cpu_hybrid, prompt_len, guide, dspark_calls: 0, max_verify_len: 0 },
            &tok,
            opts_hybrid,
        );
        let req = ChatRequest {
            model: None,
            messages: vec![Message::text(Role::User, user_text)],
            tools: Vec::new(),
            max_tokens: Some(18),
            temperature: Some(0.0),
            top_p: None,
            top_k: None,
            min_p: None,
            presence_penalty: None,
            thinking_budget: None,
            seed: Some(7),
            stop: Vec::new(),
            stream: false,
            include_usage: false,
            effort: Some(Effort::None),
        };
        let mut out_plain = String::new();
        let mut out_hybrid = String::new();
        let (f_plain, u_plain) = e_plain
            .chat(&req, &mut |d| {
                if let crate::engine::Delta::Content(s) = d {
                    out_plain.push_str(&s);
                }
                true
            })
            .unwrap();
        let (f_hybrid, u_hybrid) = e_hybrid
            .chat(&req, &mut |d| {
                if let crate::engine::Delta::Content(s) = d {
                    out_hybrid.push_str(&s);
                }
                true
            })
            .unwrap();
        assert_eq!(f_plain, f_hybrid);
        assert_eq!(out_plain, out_hybrid, "hybrid DSpark + suffix extension must be lossless");
        assert_eq!(u_plain.completion_tokens, u_hybrid.completion_tokens);
        let m = e_hybrid.into_model();
        assert!(m.dspark_calls >= 1, "mock DSpark must run");
        assert!(
            m.max_verify_len > 4,
            "hybrid suffix extension must extend 3-token DSpark draft in same verify sweep (max_verify_len={})",
            m.max_verify_len
        );
    }

    #[test]
    fn ling3_effort_thinking_budget_and_forced_think_close_respect_overrides() {
        use crate::api::ChatRequest;
        use crate::engine::{ling3_effort_thinking_budget, Delta, Engine, Ling3Engine, Options};
        use dluth_model::inkling::prompt::{Effort, Message, Role};
        use dluth_model::tokenizer::Tokenizer;

        assert_eq!(ling3_effort_thinking_budget(Effort::None), 0);
        assert_eq!(ling3_effort_thinking_budget(Effort::Minimal), 512);
        assert_eq!(ling3_effort_thinking_budget(Effort::Low), 1_536);
        assert_eq!(ling3_effort_thinking_budget(Effort::Medium), 4_096);
        assert_eq!(ling3_effort_thinking_budget(Effort::High), 8_192);
        assert_eq!(ling3_effort_thinking_budget(Effort::XHigh), 0);

        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-ling3");
        let tok = Tokenizer::from_dir(&dir).unwrap();
        let base_req = ChatRequest {
            model: None,
            messages: vec![Message::text(Role::User, "hi")],
            tools: Vec::new(),
            max_tokens: Some(8),
            temperature: Some(0.0),
            top_p: None,
            top_k: None,
            min_p: None,
            presence_penalty: None,
            thinking_budget: Some(2),
            seed: Some(1),
            stop: Vec::new(),
            stream: false,
            include_usage: false,
            effort: Some(Effort::Low),
        };

        // Explicit `thinking_budget = Some(2)` forces `</think>` after 2 reasoning tokens and emits content.
        let cpu_cap =
            dluth_model::ling3::Ling3Cpu::load(&dir, 128, dluth_model::ling3::Ling3ExpertQuant::Native).unwrap();
        let mut eng_cap = Ling3Engine::new(
            cpu_cap,
            &tok,
            Options {
                name: "tiny-ling3".into(),
                guesses: 0,
                temperature: 0.0,
                effort: Effort::Low,
                ..Options::default()
            },
        );
        let mut saw_reasoning = false;
        let mut saw_content = false;
        let (_f, u_cap) = eng_cap
            .chat(&base_req, &mut |d| {
                match d {
                    Delta::Reasoning(s) if !s.is_empty() => saw_reasoning = true,
                    Delta::Content(s) if !s.is_empty() => saw_content = true,
                    _ => {}
                }
                true
            })
            .unwrap();
        assert!(saw_reasoning, "thinking mode must produce reasoning tokens before cap");
        assert!(saw_content, "forced </think> at budget=2 must transition to content");
        assert!(u_cap.reasoning_tokens <= 2, "reasoning_tokens={} exceeded cap=2", u_cap.reasoning_tokens);

        // Explicit `thinking_budget = Some(0)` overrides server default `thinking_budget = 2` back to unbounded.
        let cpu_unb =
            dluth_model::ling3::Ling3Cpu::load(&dir, 128, dluth_model::ling3::Ling3ExpertQuant::Native).unwrap();
        let mut eng_unb = Ling3Engine::new(
            cpu_unb,
            &tok,
            Options {
                name: "tiny-ling3".into(),
                guesses: 0,
                temperature: 0.0,
                effort: Effort::Low,
                thinking_budget: 2,
                ..Options::default()
            },
        );
        let req_unb = ChatRequest { thinking_budget: Some(0), ..base_req };
        let (_f2, u_unb) = eng_unb.chat(&req_unb, &mut |_| true).unwrap();
        assert!(
            u_unb.reasoning_tokens > 2,
            "explicit thinking_budget=0 must override server cap=2 (got {})",
            u_unb.reasoning_tokens
        );
    }

    #[test]
    fn ling3_forced_think_close_suppresses_empty_eos_and_reopen() {
        use crate::api::ChatRequest;
        use crate::engine::{Delta, Engine, Finish, Ling3Engine, Ling3Ops, Options};
        use dluth_model::inkling::prompt::{Effort, Message, Role};
        use dluth_model::ling3::{Ling3Config, Ling3Snapshot};
        use dluth_model::tokenizer::Tokenizer;

        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-ling3");
        let tok = Tokenizer::from_dir(&dir).unwrap();
        let cpu1 = dluth_model::ling3::Ling3Cpu::load(&dir, 128, dluth_model::ling3::Ling3ExpertQuant::Native).unwrap();
        let markers = crate::reply::Ling3Markers::of(&tok);
        let eos = cpu1.config().eos_token_id;
        let think_open = markers.think_open.expect("think_open");
        let think_close = markers.think_close.expect("think_close");
        let nl = tok.encode("\n").unwrap()[0];
        let thought = tok.encode("x").unwrap()[0];
        let answer = tok.encode("ok").unwrap()[0];
        assert_ne!(nl, eos);
        assert_ne!(answer, eos);
        assert_ne!(answer, think_open);

        // Scripted logits by generation step (0 = prefill logits, 1 = after token 0, ...):
        // Case 1 (forced close at budget=2):
        //   step 0 -> thought (reasoning #1)
        //   step 1 -> thought (reasoning #2; budget reached, engine injects `</think>`)
        //   step 2 -> `</think>` injected (step_greedy ignored)
        //   step 3 -> `\n` (whitespace only; guard stays active)
        //   step 4 -> `eos` highest, `think_open` 2nd, `answer` 3rd (guard masks eos & think_open -> picks `answer`)
        //   step 5 -> `eos` highest (guard cleared after `answer` -> cleanly stops)
        struct EmptyEosMock {
            inner: dluth_model::ling3::Ling3Cpu,
            prompt_len: usize,
            script: Vec<Vec<(u32, f32)>>,
        }
        impl EmptyEosMock {
            fn override_logits(&self, logits: &mut [f32]) {
                let step = self.inner.pos().saturating_sub(self.prompt_len);
                if let Some(entries) = self.script.get(step) {
                    logits.fill(-100.0);
                    for &(id, score) in entries {
                        logits[id as usize] = score;
                    }
                }
            }
        }
        impl Ling3Ops for EmptyEosMock {
            fn config(&self) -> &Ling3Config {
                self.inner.config()
            }
            fn pos(&self) -> usize {
                self.inner.pos()
            }
            fn max_seq(&self) -> usize {
                self.inner.max_seq()
            }
            fn reset(&mut self) {
                self.inner.reset();
            }
            fn step(&mut self, token: u32) -> Result<Vec<f32>, dluth_model::ModelError> {
                let mut l = self.inner.step(token)?;
                self.override_logits(&mut l);
                Ok(l)
            }
            fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, dluth_model::ModelError> {
                let mut l = self.inner.prefill(tokens)?;
                self.prompt_len = self.inner.pos();
                self.override_logits(&mut l);
                Ok(l)
            }
            fn verify_tokens(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, dluth_model::ModelError> {
                let mut out = self.inner.verify_tokens(tokens)?;
                for l in &mut out {
                    self.override_logits(l);
                }
                Ok(out)
            }
            fn snapshot(&self) -> Result<Ling3Snapshot, dluth_model::ModelError> {
                self.inner.snapshot()
            }
            fn restore(&mut self, snap: &Ling3Snapshot) -> Result<(), dluth_model::ModelError> {
                self.inner.restore(snap)
            }
        }

        let mock1 = EmptyEosMock {
            inner: cpu1,
            prompt_len: 0,
            script: vec![
                vec![(thought, 10.0)],
                vec![(thought, 10.0)],
                vec![(thought, 10.0)],
                vec![(nl, 10.0)],
                vec![(eos, 30.0), (think_open, 20.0), (answer, 10.0)],
                vec![(eos, 30.0), (answer, 10.0)],
            ],
        };
        let mut eng1 = Ling3Engine::new(
            mock1,
            &tok,
            Options {
                name: "tiny-ling3".into(),
                guesses: 5,
                temperature: 0.0,
                effort: Effort::Low,
                ..Options::default()
            },
        );
        let req_forced = ChatRequest {
            model: None,
            messages: vec![Message::text(Role::User, "hi")],
            tools: Vec::new(),
            max_tokens: Some(16),
            temperature: Some(0.0),
            top_p: None,
            top_k: None,
            min_p: None,
            presence_penalty: None,
            thinking_budget: Some(2),
            seed: Some(1),
            stop: Vec::new(),
            stream: false,
            include_usage: false,
            effort: Some(Effort::Low),
        };
        let mut got_content = String::new();
        let (fin1, u1) = eng1
            .chat(&req_forced, &mut |d| {
                if let Delta::Content(s) = d {
                    got_content.push_str(&s);
                }
                true
            })
            .unwrap();
        assert_eq!(fin1, Finish::Stop);
        assert_eq!(u1.reasoning_tokens, 2, "must not re-enter <think> after forced close");
        assert!(
            got_content.trim() == tok.decode(&[answer]).trim(),
            "expected suppressed EOS/think_open to emit answer token, got {:?}",
            got_content
        );

        // Case 2 (natural `</think>` with unbounded budget): immediate EOS after `</think>` is NOT suppressed.
        let cpu2 = dluth_model::ling3::Ling3Cpu::load(&dir, 128, dluth_model::ling3::Ling3ExpertQuant::Native).unwrap();
        let mock2 = EmptyEosMock {
            inner: cpu2,
            prompt_len: 0,
            script: vec![vec![(thought, 10.0)], vec![(think_close, 10.0)], vec![(eos, 30.0), (answer, 10.0)]],
        };
        let mut eng2 = Ling3Engine::new(
            mock2,
            &tok,
            Options {
                name: "tiny-ling3".into(),
                guesses: 0,
                temperature: 0.0,
                effort: Effort::XHigh,
                ..Options::default()
            },
        );
        let req_natural = ChatRequest { thinking_budget: Some(0), effort: Some(Effort::XHigh), ..req_forced };
        let mut got_content2 = String::new();
        let (fin2, u2) = eng2
            .chat(&req_natural, &mut |d| {
                if let Delta::Content(s) = d {
                    got_content2.push_str(&s);
                }
                true
            })
            .unwrap();
        assert_eq!(fin2, Finish::Stop);
        assert_eq!(u2.reasoning_tokens, 1);
        assert!(got_content2.is_empty(), "natural </think> must allow immediate EOS, got {:?}", got_content2);
    }

    #[test]
    fn nemochonk_engine_multimodal_and_media_aware_prefix_reuse() {
        use crate::api::ChatRequest;
        use crate::engine::{Engine, NemoChonkEngine, Options};
        use dluth_model::inkling::prompt::{ContentPart, Effort, Message, Role};
        use dluth_model::nemochonk::{load_config, CpuNemoChonkVision, NemoChonkCpu, TekkenTokenizer};
        use dluth_model::weights::Weights;
        use std::path::PathBuf;

        let make_bmp = |r: u8, g: u8, b: u8| -> Vec<u8> {
            let (w, h) = (16u32, 16u32);
            let row_bytes = (w * 3).next_multiple_of(4);
            let pix_bytes = row_bytes * h;
            let file_size = 54 + pix_bytes;
            let mut out = Vec::with_capacity(file_size as usize);
            out.extend_from_slice(b"BM");
            out.extend_from_slice(&file_size.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&54u32.to_le_bytes());
            out.extend_from_slice(&40u32.to_le_bytes());
            out.extend_from_slice(&w.to_le_bytes());
            out.extend_from_slice(&h.to_le_bytes());
            out.extend_from_slice(&1u16.to_le_bytes());
            out.extend_from_slice(&24u16.to_le_bytes());
            out.extend_from_slice(&[0u8; 24]);
            for _ in 0..h {
                for _ in 0..w {
                    out.extend_from_slice(&[b, g, r]);
                }
                while out.len() % 4 != 54 % 4 {
                    out.push(0);
                }
            }
            out
        };
        let img_a = make_bmp(220, 20, 20);
        let img_b = make_bmp(20, 20, 220);

        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-nemochonk");
        let cfg = load_config(&dir).unwrap();
        let weights = Weights::open_dir(&dir).unwrap();
        let tok = TekkenTokenizer::from_dir(&dir).unwrap();
        let vision = CpuNemoChonkVision::load(&cfg, &weights).unwrap();
        let model = NemoChonkCpu::new(cfg.clone(), &weights, 128).unwrap();
        let opts = Options {
            name: "tiny-nemochonk".into(),
            guesses: 0,
            temperature: 0.0,
            effort: Effort::Low,
            ..Options::default()
        };
        let mut engine = NemoChonkEngine::new(model, &tok, opts.clone()).unwrap().with_vision(Box::new(vision), 65_536);

        let make_req = |msgs: Vec<Message>, max_tokens: usize| ChatRequest {
            model: None,
            messages: msgs,
            tools: Vec::new(),
            max_tokens: Some(max_tokens),
            temperature: Some(0.0),
            top_p: None,
            top_k: None,
            min_p: None,
            presence_penalty: None,
            thinking_budget: None,
            seed: Some(1),
            stop: Vec::new(),
            stream: false,
            include_usage: true,
            effort: Some(Effort::Low),
        };

        let user_a = Message::with_parts(
            Role::User,
            vec![ContentPart::Image { bytes: img_a.clone(), sha256: [1u8; 32] }, ContentPart::Text("hi".into())],
        );
        let user_b = Message::with_parts(
            Role::User,
            vec![ContentPart::Image { bytes: img_b.clone(), sha256: [2u8; 32] }, ContentPart::Text("hi".into())],
        );

        // Turn 1 with image A (`max_tokens = 1` leaves exact prompt live).
        let (_, u1) = engine.chat(&make_req(vec![user_a.clone()], 1), &mut |_| true).unwrap();
        assert_eq!(u1.reused_tokens, 0);

        // Turn 2 extending image A must reuse the full multimodal prefix and match a cold engine.
        let turn2_a = vec![user_a, Message::text(Role::Assistant, "ok"), Message::text(Role::User, "more")];
        let mut warm_a = Vec::new();
        let (_, u2_a) = engine
            .chat(&make_req(turn2_a.clone(), 4), &mut |d| {
                warm_a.push(d);
                true
            })
            .unwrap();
        assert_eq!(u2_a.reused_tokens, u1.prompt_tokens, "same-image follow-up must reuse prefix");

        let cold_vis = CpuNemoChonkVision::load(&cfg, &weights).unwrap();
        let mut cold_engine =
            NemoChonkEngine::new(NemoChonkCpu::new(cfg.clone(), &weights, 128).unwrap(), &tok, opts.clone())
                .unwrap()
                .with_vision(Box::new(cold_vis), 65_536);
        let mut cold_a = Vec::new();
        let _ = cold_engine
            .chat(&make_req(turn2_a, 4), &mut |d| {
                cold_a.push(d);
                true
            })
            .unwrap();
        assert_eq!(warm_a, cold_a, "reused multimodal prefix must match cold forward pass");

        // Now send a Turn 1 with image A again, then Turn 2 with DIFFERENT image B of the SAME
        // resolution (identical `[IMG]` token sequence, different SHA-256): MUST NOT reuse!
        let _ = engine
            .chat(
                &make_req(
                    vec![Message::with_parts(
                        Role::User,
                        vec![ContentPart::Image { bytes: img_a, sha256: [1u8; 32] }, ContentPart::Text("hi".into())],
                    )],
                    1,
                ),
                &mut |_| true,
            )
            .unwrap();
        let turn2_b = vec![user_b, Message::text(Role::Assistant, "ok"), Message::text(Role::User, "more")];
        let (_, u2_b) = engine.chat(&make_req(turn2_b, 2), &mut |_| true).unwrap();
        assert_eq!(u2_b.reused_tokens, 0, "different same-size image must never reuse prefix");
    }

    #[test]
    fn nemochonk_engine_prefix_cache_survives_session_switch_evicts_lru_and_preserves_cancel() {
        use crate::api::ChatRequest;
        use crate::engine::{Engine, NemoChonkEngine, Options};
        use dluth_model::inkling::prompt::{Effort, Message, Role};
        use dluth_model::nemochonk::{load_config, NemoChonkCpu, TekkenTokenizer};
        use dluth_model::weights::Weights;
        use std::path::PathBuf;

        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-nemochonk");
        let cfg = load_config(&dir).unwrap();
        let weights = Weights::open_dir(&dir).unwrap();
        let tok = TekkenTokenizer::from_dir(&dir).unwrap();

        let make_req = |msgs: Vec<Message>, max_tokens: usize| ChatRequest {
            model: None,
            messages: msgs,
            tools: Vec::new(),
            max_tokens: Some(max_tokens),
            temperature: Some(0.0),
            top_p: None,
            top_k: None,
            min_p: None,
            presence_penalty: None,
            thinking_budget: None,
            seed: Some(7),
            stop: Vec::new(),
            stream: false,
            include_usage: true,
            effort: Some(Effort::Low),
        };

        // 1. Session A -> Session B -> Session A turn 2 restores from host PrefixCache and matches cold bit-for-bit.
        let opts = Options {
            name: "tiny-nemochonk".into(),
            guesses: 3,
            prompt_batch: 4,
            temperature: 0.0,
            effort: Effort::Low,
            cache_bytes: 64 * 1024 * 1024,
            ..Options::default()
        };
        let mut engine =
            NemoChonkEngine::new(NemoChonkCpu::new(cfg.clone(), &weights, 128).unwrap(), &tok, opts.clone()).unwrap();

        let (_, u_a1) =
            engine.chat(&make_req(vec![Message::text(Role::User, "alpha beta")], 1), &mut |_| true).unwrap();
        assert_eq!(u_a1.reused_tokens, 0);
        assert_eq!(engine.cached_prefixes(), 0);

        let (_, u_b1) =
            engine.chat(&make_req(vec![Message::text(Role::User, "gamma delta")], 1), &mut |_| true).unwrap();
        assert_eq!(u_b1.reused_tokens, 0);
        assert_eq!(engine.cached_prefixes(), 1, "switching sessions must snapshot live A into host cache");
        let snap_a_bytes = engine.cache_used_bytes();
        assert!(snap_a_bytes > 0);

        let turn2_a = vec![
            Message::text(Role::User, "alpha beta"),
            Message::text(Role::Assistant, "ok"),
            Message::text(Role::User, "follow up"),
        ];
        let mut warm_a2 = Vec::new();
        let (_, u_a2) = engine
            .chat(&make_req(turn2_a.clone(), 6), &mut |d| {
                warm_a2.push(d);
                true
            })
            .unwrap();
        assert_eq!(u_a2.reused_tokens, u_a1.prompt_tokens, "Session A must restore from PrefixCache after Session B");

        let mut cold_engine =
            NemoChonkEngine::new(NemoChonkCpu::new(cfg.clone(), &weights, 128).unwrap(), &tok, opts.clone()).unwrap();
        let mut cold_a2 = Vec::new();
        let (_, u_cold) = cold_engine
            .chat(&make_req(turn2_a.clone(), 6), &mut |d| {
                cold_a2.push(d);
                true
            })
            .unwrap();
        assert_eq!(u_cold.reused_tokens, 0);
        assert_eq!(warm_a2, cold_a2, "restored snapshot continuation must match cold pass bit-for-bit");

        // 2. Tight budget (fits only 1 snapshot): returning to A after B MUST remove A before flushing B,
        //    otherwise flushing B would evict A before it can be restored.
        let tight_budget = snap_a_bytes + (snap_a_bytes / 4).max(16);
        let mut tight = NemoChonkEngine::new(
            NemoChonkCpu::new(cfg.clone(), &weights, 128).unwrap(),
            &tok,
            Options { cache_bytes: tight_budget, ..opts.clone() },
        )
        .unwrap();
        let _ = tight.chat(&make_req(vec![Message::text(Role::User, "alpha beta")], 1), &mut |_| true).unwrap();
        let _ = tight.chat(&make_req(vec![Message::text(Role::User, "gamma delta")], 1), &mut |_| true).unwrap();
        assert_eq!(tight.cached_prefixes(), 1);
        let (_, u_tight_a2) = tight.chat(&make_req(turn2_a.clone(), 4), &mut |_| true).unwrap();
        assert_eq!(
            u_tight_a2.reused_tokens, u_a1.prompt_tokens,
            "tight-budget restore must not evict target entry before reading it"
        );

        // 3. Cancelled prefill with cache_bytes = 0 must STILL keep live partial prefill for immediate retry.
        let mut zero_cache = NemoChonkEngine::new(
            NemoChonkCpu::new(cfg.clone(), &weights, 128).unwrap(),
            &tok,
            Options { cache_bytes: 0, prompt_batch: 4, ..opts.clone() },
        )
        .unwrap();
        let mut ticks = 0usize;
        let _ = zero_cache
            .chat_with_progress(
                &make_req(turn2_a.clone(), 4),
                &mut || {
                    ticks += 1;
                    ticks <= 1
                },
                &mut |_| true,
            )
            .unwrap();
        assert_eq!(zero_cache.cached_prefixes(), 0);
        let (_, u_retry) = zero_cache.chat(&make_req(turn2_a.clone(), 4), &mut |_| true).unwrap();
        assert_eq!(u_retry.reused_tokens, 4, "immediate retry after cancel must reuse committed live chunk");

        // 4. Cancelled prefill with cache_bytes > 0 survives an intervening side request via PrefixCache.
        let mut cancel_cache =
            NemoChonkEngine::new(NemoChonkCpu::new(cfg.clone(), &weights, 128).unwrap(), &tok, opts).unwrap();
        let mut ticks2 = 0usize;
        let _ = cancel_cache
            .chat_with_progress(
                &make_req(turn2_a.clone(), 4),
                &mut || {
                    ticks2 += 1;
                    ticks2 <= 2
                },
                &mut |_| true,
            )
            .unwrap();
        // Side request with a distinct system prompt flushes the partial prefill (8 tokens) into PrefixCache.
        let _ = cancel_cache
            .chat(
                &make_req(vec![Message::text(Role::System, "title"), Message::text(Role::User, "side")], 1),
                &mut |_| true,
            )
            .unwrap();
        let mut resumed = Vec::new();
        let (_, u_resumed) = cancel_cache
            .chat(&make_req(turn2_a, 6), &mut |d| {
                resumed.push(d);
                true
            })
            .unwrap();
        assert_eq!(u_resumed.reused_tokens, 8, "cancelled prefill must restore after an intervening side request");
        assert_eq!(resumed, cold_a2, "resumed prefill after cancel + side request must match cold pass");
    }

    #[test]
    fn nemochonk_engine_served_turn_reuses_prefix_when_client_strips_reasoning_or_reformats_tools() {
        use crate::api::ChatRequest;
        use crate::engine::{Engine, NemoChonkEngine, Options};
        use dluth_model::inkling::prompt::{Effort, Message, Role, Tool, ToolCall};
        use dluth_model::nemochonk::{
            load_config, CpuNemoChonkOps, NemoChonk, NemoChonkConfig, NemoChonkOps, NemoChonkSnapshot, TekkenTokenizer,
        };
        use dluth_model::weights::Weights;
        use dluth_model::ModelError;
        use serde_json::json;
        use std::path::PathBuf;

        /// Wraps `CpuNemoChonkOps` to force Turn 1 to emit a scripted `[THINK]...[/THINK] + content +
        /// `[TOOL_CALLS]` + `</s>` reply while running all real model state, snapshots, and restores.
        struct ScriptedTurn1Ops<'a> {
            inner: CpuNemoChonkOps<'a>,
            script: Vec<u32>,
            cursor: usize,
        }

        impl<'a> ScriptedTurn1Ops<'a> {
            fn forced_logits(&mut self, mut real: Vec<f32>) -> Vec<f32> {
                if self.cursor < self.script.len() {
                    let target = self.script[self.cursor] as usize;
                    self.cursor += 1;
                    for v in &mut real {
                        *v = -10.0;
                    }
                    real[target] = 10.0;
                }
                real
            }
        }

        impl NemoChonkOps for ScriptedTurn1Ops<'_> {
            fn cfg(&self) -> &NemoChonkConfig {
                self.inner.cfg()
            }
            fn max_seq(&self) -> usize {
                self.inner.max_seq()
            }
            fn cached(&self) -> usize {
                self.inner.cached()
            }
            fn reset(&mut self) {
                self.inner.reset();
            }
            fn step_token_inner(&mut self, token: u32, want_logits: bool) -> Result<Option<Vec<f32>>, ModelError> {
                let out = self.inner.step_token_inner(token, want_logits)?;
                Ok(out.map(|l| self.forced_logits(l)))
            }
            fn prefill_batch(
                &mut self,
                tokens: &[u32],
                want_last_logits: bool,
            ) -> Result<Option<Vec<f32>>, ModelError> {
                let out = self.inner.prefill_batch(tokens, want_last_logits)?;
                Ok(out.map(|l| self.forced_logits(l)))
            }
            fn estimate_snapshot_bytes(&self) -> usize {
                self.inner.estimate_snapshot_bytes()
            }
            fn snapshot(&self) -> Result<NemoChonkSnapshot, ModelError> {
                self.inner.snapshot()
            }
            fn restore(&mut self, snap: &NemoChonkSnapshot) -> Result<(), ModelError> {
                self.inner.restore(snap)
            }
        }

        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-nemochonk");
        let cfg = load_config(&dir).unwrap();
        let weights = Weights::open_dir(&dir).unwrap();
        let tok = TekkenTokenizer::from_dir(&dir).unwrap();

        let mut script = Vec::new();
        script.push(tok.require_special_token("[THINK]").unwrap());
        script.extend(tok.encode_ordinary("p").unwrap());
        script.push(tok.require_special_token("[/THINK]").unwrap());
        script.extend(tok.encode_ordinary("ok").unwrap());
        script.push(tok.require_special_token("[TOOL_CALLS]").unwrap());
        script.extend(tok.encode_ordinary("f").unwrap());
        script.push(tok.require_special_token("[ARGS]").unwrap());
        script.extend(tok.encode_ordinary("{\"a\": 1}").unwrap());
        script.push(tok.eos_id().unwrap());

        let ops = ScriptedTurn1Ops {
            inner: CpuNemoChonkOps::new(cfg, &weights, 128).unwrap(),
            script: script.clone(),
            cursor: 0,
        };
        let opts = Options {
            name: "tiny-nemochonk".into(),
            guesses: 0,
            temperature: 0.0,
            effort: Effort::Low,
            cache_bytes: 64 * 1024 * 1024,
            ..Options::default()
        };
        let mut engine = NemoChonkEngine::new(NemoChonk::from_ops(ops), &tok, opts).unwrap();

        let tools = vec![Tool { name: "f".into(), definition: json!({"name": "f"}) }];
        let req1 = ChatRequest {
            model: None,
            messages: vec![Message::text(Role::User, "hi")],
            tools: tools.clone(),
            max_tokens: Some(32),
            temperature: Some(0.0),
            top_p: None,
            top_k: None,
            min_p: None,
            presence_penalty: None,
            thinking_budget: None,
            seed: Some(1),
            stop: Vec::new(),
            stream: false,
            include_usage: true,
            effort: Some(Effort::Low),
        };
        let mut turn1_deltas = Vec::new();
        let (fin1, u1) = engine
            .chat(&req1, &mut |d| {
                turn1_deltas.push(d);
                true
            })
            .unwrap();
        assert_eq!(fin1, crate::engine::Finish::ToolCalls);
        let expected_turn1_total = u1.prompt_tokens + script.len();

        // Interleave an unrelated side request so Turn 1's served state is flushed to PrefixCache.
        let side_req = ChatRequest {
            messages: vec![Message::text(Role::System, "t"), Message::text(Role::User, "x")],
            tools: Vec::new(),
            max_tokens: Some(1),
            ..req1.clone()
        };
        let _ = engine.chat(&side_req, &mut |_| true).unwrap();
        assert_eq!(engine.cached_prefixes(), 1);

        // Turn 2: OpenAI client sends back the assistant message WITHOUT `reasoning` and with
        // compact JSON tool arguments (`{"a":1}`), followed by a Tool result.
        let mut asst = Message::text(Role::Assistant, "ok");
        asst.tool_calls.push(ToolCall { id: "call_1".into(), name: "f".into(), arguments: r#"{"a":1}"#.into() });
        let req2 = ChatRequest {
            messages: vec![Message::text(Role::User, "hi"), asst, Message::text(Role::Tool, "2")],
            max_tokens: Some(3),
            ..req1
        };
        let (_, u2) = engine.chat(&req2, &mut |_| true).unwrap();
        assert_eq!(
            u2.reused_tokens, expected_turn1_total,
            "Turn 2 must restore Turn 1's full served prefix (including [THINK]...[/THINK]) even when client strips reasoning"
        );
    }

    #[test]
    fn ling3_engine_answers_chat_reuses_prefix_and_speculates_losslessly() {
        use crate::api::ChatRequest;
        use crate::engine::{Engine, Ling3Engine, Options};
        use crate::reply::Delta;
        use dluth_model::inkling::prompt::{Effort, Message, Role};
        use dluth_model::tokenizer::Tokenizer;

        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-ling3");
        let tok = Tokenizer::from_dir(&dir).unwrap();
        let cpu_plain =
            dluth_model::ling3::Ling3Cpu::load(&dir, 128, dluth_model::ling3::Ling3ExpertQuant::Native).unwrap();
        let cpu_spec =
            dluth_model::ling3::Ling3Cpu::load(&dir, 128, dluth_model::ling3::Ling3ExpertQuant::Native).unwrap();

        let opts_plain = Options {
            name: "tiny-ling3".into(),
            guesses: 0,
            temperature: 0.0,
            effort: Effort::None,
            cache_bytes: 64 * 1024 * 1024,
            ..Options::default()
        };
        let opts_spec = Options { guesses: 8, ..opts_plain.clone() };
        // Wrap real `Ling3Cpu` so the first 4 generated tokens deterministically match an earlier
        // 4-token span in the prompt, forcing `ngram_suffix_draft` to draft a suffix that then
        // partially mismatches and exercises real `Ling3Cpu::snapshot` / `verify_tokens` / `restore`.
        use dluth_model::ling3::{Ling3Config, Ling3Ops, Ling3Snapshot};
        struct GuidedLing3 {
            inner: dluth_model::ling3::Ling3Cpu,
            prompt_len: usize,
            guide: Vec<u32>,
        }
        impl GuidedLing3 {
            fn apply_guide(&self, pos_after: usize, logits: &mut [f32]) {
                let step = pos_after.saturating_sub(self.prompt_len);
                if let Some(&tok) = self.guide.get(step) {
                    if (tok as usize) < logits.len() {
                        logits[tok as usize] += 1000.0;
                    }
                }
            }
        }
        impl Ling3Ops for GuidedLing3 {
            fn config(&self) -> &Ling3Config {
                self.inner.config()
            }
            fn pos(&self) -> usize {
                self.inner.pos()
            }
            fn max_seq(&self) -> usize {
                self.inner.max_seq()
            }
            fn reset(&mut self) {
                self.inner.reset();
            }
            fn step(&mut self, token: u32) -> Result<Vec<f32>, dluth_model::ModelError> {
                let mut l = self.inner.step(token)?;
                self.apply_guide(self.inner.pos(), &mut l);
                Ok(l)
            }
            fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, dluth_model::ModelError> {
                let mut l = self.inner.prefill(tokens)?;
                self.apply_guide(self.inner.pos(), &mut l);
                Ok(l)
            }
            fn verify_tokens(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, dluth_model::ModelError> {
                let start_pos = self.inner.pos();
                let mut out = self.inner.verify_tokens(tokens)?;
                for (i, l) in out.iter_mut().enumerate() {
                    self.apply_guide(start_pos + i + 1, l);
                }
                Ok(out)
            }
            fn snapshot(&self) -> Result<Ling3Snapshot, dluth_model::ModelError> {
                self.inner.snapshot()
            }
            fn restore(&mut self, snap: &Ling3Snapshot) -> Result<(), dluth_model::ModelError> {
                self.inner.restore(snap)
            }
        }

        let user_text = "alpha beta gamma delta epsilon zeta eta theta";
        let full_prompt = dluth_model::ling3::encode_chat(
            &tok,
            &[Message::text(Role::User, user_text)],
            &[],
            dluth_model::ling3::Ling3ChatOptions { enable_thinking: false, ..Default::default() },
        )
        .unwrap();
        let guide = full_prompt[2..6].to_vec();
        let prompt_len = full_prompt.len();
        let mut e_plain =
            Ling3Engine::new(GuidedLing3 { inner: cpu_plain, prompt_len, guide: guide.clone() }, &tok, opts_plain);
        let mut e_spec = Ling3Engine::new(GuidedLing3 { inner: cpu_spec, prompt_len, guide }, &tok, opts_spec);

        let req1 = ChatRequest {
            model: None,
            messages: vec![Message::text(Role::User, user_text)],
            tools: Vec::new(),
            max_tokens: Some(10),
            temperature: Some(0.0),
            top_p: None,
            top_k: None,
            min_p: None,
            presence_penalty: None,
            thinking_budget: None,
            seed: Some(7),
            stop: Vec::new(),
            stream: false,
            include_usage: true,
            effort: Some(Effort::None),
        };
        let mut out_plain = String::new();
        let (f1, u1) = e_plain
            .chat(&req1, &mut |d| {
                if let Delta::Content(s) = d {
                    out_plain.push_str(&s);
                }
                true
            })
            .unwrap();
        let mut out_spec = String::new();
        let (f2, u2) = e_spec
            .chat(&req1, &mut |d| {
                if let Delta::Content(s) = d {
                    out_spec.push_str(&s);
                }
                true
            })
            .unwrap();
        assert_eq!(f1, f2);
        assert_eq!(u1.completion_tokens, 10);
        assert_eq!(u2.completion_tokens, 10);
        assert!(u2.guessed > 0, "expected suffix speculation to draft at least once");
        assert_eq!(out_plain, out_spec, "lossless suffix speculation must match plain greedy decode");
        assert_eq!(
            e_spec.into_model().pos(),
            e_plain.into_model().pos(),
            "suffix speculation rollback must leave model position identical to plain decode"
        );
    }

    #[test]
    fn ling3_engine_skips_snapshot_when_estimated_bytes_exceed_cache_budget() {
        use super::*;
        use dluth_model::ling3::{Ling3Config, Ling3Cpu, Ling3ExpertQuant, Ling3Ops, Ling3Snapshot};
        use std::path::PathBuf;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        struct CountingLing3 {
            inner: Ling3Cpu,
            snaps: Arc<AtomicUsize>,
        }
        impl Ling3Ops for CountingLing3 {
            fn config(&self) -> &Ling3Config {
                self.inner.config()
            }
            fn pos(&self) -> usize {
                self.inner.pos()
            }
            fn max_seq(&self) -> usize {
                self.inner.max_seq()
            }
            fn reset(&mut self) {
                self.inner.reset();
            }
            fn step(&mut self, token: u32) -> Result<Vec<f32>, dluth_model::ModelError> {
                self.inner.step(token)
            }
            fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, dluth_model::ModelError> {
                self.inner.prefill(tokens)
            }
            fn verify_tokens(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, dluth_model::ModelError> {
                self.inner.verify_tokens(tokens)
            }
            fn estimate_snapshot_bytes(&self) -> usize {
                self.inner.estimate_snapshot_bytes()
            }
            fn snapshot(&self) -> Result<Ling3Snapshot, dluth_model::ModelError> {
                self.snaps.fetch_add(1, Ordering::Relaxed);
                self.inner.snapshot()
            }
            fn restore(&mut self, snap: &Ling3Snapshot) -> Result<(), dluth_model::ModelError> {
                self.inner.restore(snap)
            }
        }

        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-ling3");
        let tok = Tokenizer::from_dir(&dir).unwrap();
        let cpu = Ling3Cpu::load(&dir, 64, Ling3ExpertQuant::Native).unwrap();
        let snaps = Arc::new(AtomicUsize::new(0));
        // Budget of 64 bytes is smaller than any Ling-3.3 snapshot, so `save_snapshot` must skip
        // allocating a host snapshot before calling `model.snapshot()`.
        let opts = Options { guesses: 0, cache_bytes: 64, ..Options::default() };
        let mut engine = Ling3Engine::new(CountingLing3 { inner: cpu, snaps: Arc::clone(&snaps) }, &tok, opts);
        let mk_req = |msg: &str| ChatRequest {
            model: None,
            messages: vec![Message::text(Role::User, msg)],
            tools: Vec::new(),
            max_tokens: Some(2),
            temperature: Some(0.0),
            top_p: None,
            top_k: None,
            min_p: None,
            presence_penalty: None,
            thinking_budget: None,
            seed: Some(1),
            stop: Vec::new(),
            stream: false,
            include_usage: true,
            effort: Some(Effort::None),
        };
        engine.chat(&mk_req("first turn"), &mut |_| true).unwrap();
        // A second distinct request flushes `live` through `save_snapshot`.
        engine.chat(&mk_req("second turn"), &mut |_| true).unwrap();
        assert_eq!(snaps.load(Ordering::Relaxed), 0, "must not allocate snapshot when estimate exceeds cache_bytes");
    }
}
