//! The model behind the server: a conversation in, pieces of a reply out.
//!
//! The engine remembers the conversation it answered last, as the exact tokens the model
//! was fed and produced. Chat clients send the whole conversation again with every turn.
//! When the next request is the remembered conversation plus the reply it was given plus
//! new messages, only the new messages are fed: the model still holds the rest. Anything
//! else starts the sequence from its first token.

use crate::api::{ChatRequest, Usage};
use crate::cache::{media_prefix_matches, MediaKey, PrefixCache};
use crate::reply::{Delta, Markers, Qwen4Markers, Qwen4ReplyReader, ReplyReader, StopFilter};
use dluth_model::inkling::prompt::{chat, more_turns, Effort, Message, Role, Tool, ToolCall, VideoSource};
use dluth_model::inkling::sample::{Sampler, Sampling};
use dluth_model::inkling::{Drafter, Inkling, LookupDrafter, Ops};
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
    /// Something went wrong on this side.
    Failed(String),
}

/// Something that answers chat requests.
pub trait Engine {
    /// The name the model is listed under.
    fn name(&self) -> &str;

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
    /// How many last tokens must have appeared before for a guess to be made.
    pub match_run: usize,
    /// Used when a request does not say.
    pub temperature: f32,
    /// Used when a request does not say.
    pub top_p: f32,
    /// Used when a request does not say (`0` disables top-k filtering).
    pub top_k: usize,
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
            match_run: 2,
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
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
        ModelError::Capacity(m) | ModelError::Unsupported(m) => EngineError::Refused(m),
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
            return Err(EngineError::Refused(format!(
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
        });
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

/// The conversation currently resident in `model`'s live state, not yet copied into host
/// memory. Consecutive turns of this conversation continue in place with zero snapshot or
/// restore copies; switching to another conversation flushes it into the host LRU cache first.
struct Qwen4Live {
    tokens: Vec<u32>,
    media: Vec<MediaKey>,
    served: Option<Qwen4Served>,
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

/// A Qwen4 model answering chat requests.
///
/// The active conversation stays live in `model` so consecutive turns reuse its GDN, PLE,
/// QSA KV pages/slabs, and MTP/DFlash2 state in place without host copies. When another
/// conversation arrives, the live state is flushed into a bounded-memory host LRU prefix cache
/// so multiple alternating conversations still reuse their prefixes without re-prefilling.
/// After any error or client disconnect, the live model state is reset cleanly so partial
/// recurrent state never leaks into the next request.
pub struct Qwen4Engine<'w, 't, O: Qwen4Ops> {
    model: Qwen4<'w, O>,
    vision: Option<Box<dyn VisionEncoder + 't>>,
    image_prep: Option<Qwen4ImagePreprocessorConfig>,
    video_prep: Option<Qwen4VideoPreprocessorConfig>,
    tokenizer: &'t Tokenizer,
    markers: Qwen4Markers,
    options: Options,
    live: Option<Qwen4Live>,
    cache: PrefixCache<Qwen4Cached<O>>,
    requests: u64,
}

impl<'w, 't, O: Qwen4Ops> Qwen4Engine<'w, 't, O> {
    pub fn new(mut model: Qwen4<'w, O>, tokenizer: &'t Tokenizer, options: Options) -> Self {
        let markers = Qwen4Markers::of(tokenizer);
        if options.guesses > 0 && model.has_mtp() && !model.has_dflash() {
            let _ = model.set_mtp_active(true);
        }
        let cache = PrefixCache::new(options.cache_bytes);
        Qwen4Engine {
            model,
            vision: None,
            image_prep: None,
            video_prep: None,
            tokenizer,
            markers,
            options,
            live: None,
            cache,
            requests: 0,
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

    /// The next sequence position the underlying model expects (0 when reset).
    pub fn next_position(&self) -> usize {
        self.model.next_position()
    }

    /// Whether a committed conversation prefix is currently held live in the model without
    /// having been copied to host memory.
    pub fn has_live_prefix(&self) -> bool {
        self.live.is_some()
    }

    /// Number of conversation prefixes currently held in the host LRU cache.
    pub fn cached_prefixes(&self) -> usize {
        self.cache.len()
    }

    /// Host memory, in bytes, currently occupied by cached conversation snapshots.
    pub fn cached_bytes(&self) -> usize {
        self.cache.used_bytes()
    }

    /// Resets live GDN, PLE and QSA state without discarding committed snapshots in the cache.
    fn reset_live(&mut self) {
        self.live = None;
        let _ = self.model.reset();
    }

    /// Moves the currently live conversation into the host LRU cache before `model` is
    /// overwritten for another conversation.
    fn flush_live(&mut self) {
        if let Some(live) = self.live.take() {
            if self.model.next_position() == live.tokens.len() {
                let _ = self.save_snapshot(live.tokens, live.media, live.served);
            }
        }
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

    /// Saves the model's current state into the bounded LRU prefix cache when a cache budget
    /// is configured. Returns `false` if snapshotting failed.
    fn save_snapshot(&mut self, held: Vec<u32>, media: Vec<MediaKey>, served: Option<Qwen4Served>) -> bool {
        if self.cache.budget_bytes() == 0 {
            return true;
        }
        match self.model.snapshot() {
            Ok(snap) => {
                let bytes = snap.byte_size() + held.len() * 4;
                self.cache.insert_with_media(held, media, Qwen4Cached { snapshot: snap, served }, bytes);
                true
            }
            Err(_) => false,
        }
    }

    /// Builds the prompt's tokens and content-addressed media spans. If the request strictly
    /// continues the live or any cached conversation, the prompt starts with that conversation's
    /// exact tokens and media keys, and only images introduced in the new turns are decoded.
    fn prepare_prompt(&self, request: &ChatRequest, effort: Qwen4Effort) -> Result<PreparedPrompt, EngineError> {
        let has_media = request.messages.iter().any(Message::has_media);
        if has_media && (self.vision.is_none() || self.image_prep.is_none()) {
            return Err(EngineError::Refused("this Qwen4 model has no vision encoder".into()));
        }

        let live_served =
            self.live.as_ref().and_then(|l| l.served.as_ref()).filter(|s| Self::matches_served(s, request, effort));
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

    /// Feeds `prompt`, continuing the live model state in place when it is the longest matching
    /// prefix (both tokens and media SHA-256 spans), otherwise flushing the live state to the
    /// host LRU cache and restoring the longest matching cached snapshot (or resetting from 0).
    /// Images already covered by the reused prefix skip the vision encoder completely.
    fn feed(
        &mut self,
        prompt: &PreparedPrompt,
        on_progress: &mut dyn FnMut() -> bool,
    ) -> Result<FeedResult, ModelError> {
        if !on_progress() {
            return Ok(FeedResult { reused: 0, fed: 0, cancelled: true });
        }
        let tokens = &prompt.tokens;
        let live_len = self
            .live
            .as_ref()
            .filter(|l| {
                !l.tokens.is_empty()
                    && tokens.len() >= l.tokens.len()
                    && tokens.starts_with(&l.tokens)
                    && media_prefix_matches(l.tokens.len(), &l.media, &prompt.media)
                    && self.model.next_position() == l.tokens.len()
            })
            .map_or(0, |l| l.tokens.len());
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
            self.live = None;
            live_len
        } else if let Some(idx) = cache_hit {
            // Pull the target entry out before flushing `self.live` so flushing cannot evict it.
            let entry = self.cache.remove(idx);
            self.flush_live();
            let reused = entry.tokens.len();
            if let Err(e) = self.model.restore(&entry.state.snapshot) {
                let _ = self.model.reset();
                return Err(e);
            }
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
        let is_multimodal_seq = !prompt.media.is_empty() || self.model.rope_delta() != 0;
        let mut pos = start;
        while pos < tokens.len() {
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
            let chunk_images: Vec<&PreprocessedImage> = prompt
                .images
                .iter()
                .filter(|(m, _)| m.start >= pos && m.end <= chunk_end)
                .map(|(_, prep)| prep)
                .collect();
            let chunk_videos: Vec<&PreprocessedVideo> = prompt
                .videos
                .iter()
                .filter(|(m, _)| m.start >= pos && m.end <= chunk_end)
                .map(|(_, prep)| prep)
                .collect();

            let feed_res = if !chunk_images.is_empty() || !chunk_videos.is_empty() {
                let vision = self
                    .vision
                    .as_ref()
                    .ok_or_else(|| ModelError::Unsupported("this Qwen4 model has no vision encoder".into()))?;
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
                self.model.feed_multimodal(chunk, pos, &img_embeds, &img_grids, &vid_embeds, &vid_grids)
            } else if is_multimodal_seq {
                self.model.feed_multimodal(chunk, pos, &[], &[], &[], &[])
            } else {
                self.model.feed(chunk, pos)
            };
            if let Err(e) = feed_res {
                let _ = self.model.reset();
                return Err(e);
            }
            pos = chunk_end;
            if !on_progress() {
                return Ok(FeedResult { reused: start, fed: pos, cancelled: true });
            }
        }
        Ok(FeedResult { reused: start, fed: pos, cancelled: false })
    }
}

impl<O: Qwen4Ops> Engine for Qwen4Engine<'_, '_, O> {
    fn name(&self) -> &str {
        &self.options.name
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
            return Err(EngineError::Refused(format!(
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
        });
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
        let guesses = if self.model.has_dflash() || self.model.mtp_active() { self.options.guesses } else { 0 };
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
                self.live = Some(Qwen4Live { tokens: held, media: prepared.media, served: Some(served) });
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
            self.live = Some(Qwen4Live { tokens: held, media: prepared.media, served });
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
}
