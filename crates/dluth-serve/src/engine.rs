//! The model behind the server: a conversation in, pieces of a reply out.
//!
//! The engine remembers the conversation it answered last, as the exact tokens the model
//! was fed and produced. Chat clients send the whole conversation again with every turn.
//! When the next request is the remembered conversation plus the reply it was given plus
//! new messages, only the new messages are fed: the model still holds the rest. Anything
//! else starts the sequence from its first token.

use crate::api::{ChatRequest, Usage};
use crate::reply::{Delta, Markers, Qwen4Markers, Qwen4ReplyReader, ReplyReader, StopFilter};
use dluth_model::inkling::prompt::{chat, more_turns, Effort, Message, Role, Tool, ToolCall};
use dluth_model::inkling::sample::{Sampler, Sampling};
use dluth_model::inkling::{Drafter, Inkling, LookupDrafter, Ops};
use dluth_model::qwen4::prompt::{encode_chat_with_tools, encode_more_turns_after, Qwen4Effort};
use dluth_model::qwen4::{Qwen4, Qwen4Ops, Qwen4Snapshot};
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
}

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
    pub effort: Effort,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            name: "dluth".into(),
            prompt_batch: 16,
            guesses: 4,
            match_run: 2,
            temperature: 1.0,
            effort: Effort::High,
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

    /// Feeds `tokens`, of which the model may already hold a beginning. Returns how many
    /// it held.
    fn feed(&mut self, tokens: &[u32]) -> Result<usize, ModelError> {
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
        }
        Ok(start)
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
        if !request.tools.is_empty()
            || request.messages.iter().any(|m| m.role == Role::Tool || !m.tool_calls.is_empty())
        {
            return Err(EngineError::Refused("this model does not support tool calls".into()));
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
        let reused = self.feed(&tokens).map_err(refused)?;
        let prompt_seconds = started.elapsed().as_secs_f64();

        let eos = self.model.config().eos;
        let mut sampler = Sampler::new(Sampling {
            temperature: request.temperature.unwrap_or(self.options.temperature),
            top_p: request.top_p.unwrap_or(1.0),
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
    /// The reply's content as the client was given it.
    content: String,
    /// The reply's reasoning as the client was given it.
    reasoning: String,
    /// The reply's validated tool calls as the client was given them.
    tool_calls: Vec<ToolCall>,
}

/// A Qwen4 model answering chat requests.
///
/// Strict-append continuation reuses live GDN, PLE and QSA state when a follow-up request
/// matches the last cleanly completed turn. Whenever a request cannot strictly append, or
/// after any error, client disconnect, stop-string cut or length cutoff, the engine calls
/// `model.reset()` so corrupted recurrent state never leaks into the next request.
pub struct Qwen4Engine<'w, 't, O: Qwen4Ops> {
    model: Qwen4<'w, O>,
    tokenizer: &'t Tokenizer,
    markers: Qwen4Markers,
    options: Options,
    /// The tokens covered by `snapshot`. Empty when reset.
    held: Vec<u32>,
    /// Single committed turn-boundary snapshot (GDN + conv1d + PLE + QSA watermark).
    snapshot: Option<Qwen4Snapshot<O>>,
    served: Option<Qwen4Served>,
    requests: u64,
}

impl<'w, 't, O: Qwen4Ops> Qwen4Engine<'w, 't, O> {
    pub fn new(mut model: Qwen4<'w, O>, tokenizer: &'t Tokenizer, options: Options) -> Self {
        let markers = Qwen4Markers::of(tokenizer);
        if options.guesses > 0 && model.has_mtp() && !model.has_dflash() {
            let _ = model.set_mtp_active(true);
        }
        Qwen4Engine { model, tokenizer, markers, options, held: Vec::new(), snapshot: None, served: None, requests: 0 }
    }

    /// The next sequence position the underlying model expects (0 when reset).
    pub fn next_position(&self) -> usize {
        self.model.next_position()
    }

    /// Resets live GDN, PLE and QSA state and forgets any cached conversation and snapshot.
    fn clear_state(&mut self) {
        self.held.clear();
        self.snapshot = None;
        self.served = None;
        let _ = self.model.reset();
    }

    /// The prompt's tokens. If the request strictly continues the conversation answered last,
    /// they begin with that conversation's exact tokens, the model's own reply included.
    fn prompt(&self, request: &ChatRequest, effort: Qwen4Effort) -> Result<Vec<u32>, EngineError> {
        if let Some(served) = &self.served {
            let n = served.messages.len();
            let continues = served.effort == effort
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
                    .is_none_or(|r| r.trim() == served.reasoning.trim());
            if continues {
                let more =
                    encode_more_turns_after(self.tokenizer, &request.messages[n + 1..], &served.tool_calls, effort)
                        .map_err(refused)?;
                let mut tokens = served.text.clone();
                tokens.extend(more);
                return Ok(tokens);
            }
        }
        encode_chat_with_tools(self.tokenizer, &request.messages, &request.tools, effort).map_err(refused)
    }

    /// Feeds `tokens`, restoring the committed turn-boundary snapshot when `tokens` strictly
    /// extends `held`; otherwise drops the snapshot, resets GDN/QSA/PLE state, and reads from 0.
    fn feed(&mut self, tokens: &[u32]) -> Result<usize, ModelError> {
        let can_reuse = self.snapshot.as_ref().is_some_and(|snap| {
            !self.held.is_empty()
                && tokens.len() > self.held.len()
                && tokens.starts_with(&self.held)
                && snap.position() == self.held.len()
        });
        let start = if can_reuse {
            let snap = self.snapshot.take().expect("checked above");
            let reused = self.held.len();
            self.held.clear();
            if let Err(e) = self.model.restore(&snap) {
                let _ = self.model.reset();
                return Err(e);
            }
            reused
        } else {
            self.held.clear();
            self.snapshot = None;
            self.model.reset()?;
            0
        };
        let mut pos = start;
        for batch in tokens[start..].chunks(self.options.prompt_batch.max(1)) {
            if let Err(e) = self.model.feed(batch, pos) {
                let _ = self.model.reset();
                return Err(e);
            }
            pos += batch.len();
        }
        Ok(start)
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
        self.requests += 1;
        let effort = qwen4_effort(request.effort.unwrap_or(self.options.effort));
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
        self.served = None;

        let started = Instant::now();
        let reused = self.feed(&tokens).map_err(refused)?;
        let prompt_seconds = started.elapsed().as_secs_f64();

        let mut sampler = Sampler::new(Sampling {
            temperature: request.temperature.unwrap_or(self.options.temperature),
            top_p: request.top_p.unwrap_or(1.0),
            seed: request.seed.unwrap_or_else(|| {
                let nanos = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_nanos() as u64);
                nanos ^ self.requests.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            }),
        });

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
        let eos_id = self.model.config().eos_token_id;
        let guesses = if self.model.has_dflash() || self.model.mtp_active() { self.options.guesses } else { 0 };
        let markers = self.markers;
        let started = Instant::now();
        let stats = match self.model.continue_drafted(
            &mut text,
            max_new,
            eos_id,
            guesses,
            &mut |scores| sampler.pick(scores),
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
                    if !pass_on(delta, &mut content, &mut reasoning, &mut tool_calls, &mut stopped, &mut disconnected) {
                        return false;
                    }
                }
                true
            },
        ) {
            Ok(stats) => stats,
            Err(e) => {
                self.clear_state();
                return Err(refused(e));
            }
        };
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
        if ended_im_end && !stopped && !disconnected {
            // The model has been fed everything except the terminating `<|im_end|>` token.
            // Save one committed turn-boundary snapshot so a continuing turn can restore cleanly.
            match self.model.snapshot() {
                Ok(snap) => {
                    self.held = text[..text.len() - 1].to_vec();
                    self.snapshot = Some(snap);
                    self.served = Some(Qwen4Served {
                        messages: request.messages.clone(),
                        tools: request.tools.clone(),
                        effort,
                        text,
                        content,
                        reasoning,
                        tool_calls,
                    });
                }
                Err(_) => self.clear_state(),
            }
        } else {
            self.clear_state();
        }
        let usage = Usage {
            prompt_tokens: tokens.len(),
            completion_tokens: generated,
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
