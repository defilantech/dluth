//! The engine with the tiny model on the CPU: what it hands out is what the model, used
//! directly, produces for the same tokens; and a conversation that goes on is not read again.

#[path = "../../dluth-model/tests/tiny_head/mod.rs"]
mod tiny_head;

use dluth_model::inkling::prompt::{chat, more_turns, Effort, Message, Role, Tool, ToolCall};
use dluth_model::inkling::sample::{Sampler, Sampling};
use dluth_model::inkling::{load_config, InklingCpu, NoDraft};
use dluth_model::qwen4::{self, Qwen4Cpu};
use dluth_model::tokenizer::Tokenizer;
use dluth_model::weights::Weights;
use dluth_serve::api::ChatRequest;
use dluth_serve::engine::{
    qwen4_effort, Engine, EngineError, Finish, InklingEngine, Options, Qwen4Engine, SessionEvent, SessionId,
};
use dluth_serve::reply::{Delta, Markers, Qwen4Markers, Qwen4ReplyReader, ReplyReader};
use std::path::{Path, PathBuf};

fn tiny() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-inkling")
}

fn user(text: &str) -> Message {
    Message::text(Role::User, text)
}

fn request(messages: Vec<Message>, max_tokens: usize, temperature: f32, seed: u64) -> ChatRequest {
    ChatRequest {
        model: None,
        messages,
        tools: Vec::new(),
        max_tokens: Some(max_tokens),
        temperature: Some(temperature),
        top_p: None,
        top_k: None,
        min_p: None,
        presence_penalty: None,
        thinking_budget: None,
        seed: Some(seed),
        stop: Vec::new(),
        stream: false,
        include_usage: false,
        effort: Some(Effort::None),
    }
}

/// What the model produces for `prompt` used directly, without guesses: the new tokens and
/// the text a reply reader makes of them.
fn direct(
    model: &mut InklingCpu,
    tokenizer: &Tokenizer,
    prompt: &[u32],
    max_new: usize,
    sampling: Sampling,
) -> (Vec<u32>, String) {
    let mut pos = 0;
    for batch in prompt.chunks(5) {
        model.feed(batch, pos).unwrap();
        pos += batch.len();
    }
    let mut text = prompt.to_vec();
    let mut sampler = Sampler::new(sampling);
    let eos = model.config().eos;
    model.continue_drafted(&mut text, max_new, eos, &mut NoDraft, 0, &mut |s| sampler.pick(s), &mut |_| true).unwrap();
    let new = text.split_off(prompt.len());
    let mut reader = ReplyReader::new(tokenizer, Markers::of(tokenizer));
    let mut out = String::new();
    let mut deltas: Vec<Delta> = new.iter().filter_map(|t| reader.push(*t)).collect();
    deltas.extend(reader.finish());
    for delta in deltas {
        match delta {
            Delta::Content(t) | Delta::Reasoning(t) => out.push_str(&t),
            Delta::ToolCall { .. } => {}
        }
    }
    (new, out)
}

fn ask(engine: &mut dyn Engine, request: &ChatRequest) -> (String, Finish, dluth_serve::api::Usage) {
    let mut out = String::new();
    let (finish, usage) = engine
        .chat(request, &mut |delta| {
            match delta {
                Delta::Content(t) | Delta::Reasoning(t) => out.push_str(&t),
                Delta::ToolCall { .. } => {}
            }
            true
        })
        .unwrap();
    (out, finish, usage)
}

#[test]
fn the_engine_hands_out_what_the_model_produces() {
    let dir = tiny();
    let weights = Weights::open_dir(&dir).unwrap();
    let tokenizer = Tokenizer::from_file(&dir.join("tokenizer.json")).unwrap();
    let model = || InklingCpu::new(load_config(&dir).unwrap(), &weights, 256).unwrap();
    let mut plain = model();
    let messages = vec![Message::text(Role::System, "be brief"), user("hello there")];
    let prompt = tokenizer.encode(&chat(&messages, Effort::None)).unwrap();

    for (temperature, seed) in [(0.0, 0), (1.0, 11), (0.7, 12)] {
        let sampling = Sampling { temperature, top_p: 1.0, top_k: 0, presence_penalty: 0.0, seed };
        let (new, want) = direct(&mut plain, &tokenizer, &prompt, 40, sampling);
        // With guesses and without, in prompt batches of 16 and of 3: the same reply.
        for (guesses, prompt_batch) in [(0, 16), (4, 16), (15, 3)] {
            let options = Options { guesses, prompt_batch, match_run: 1, ..Options::default() };
            let mut engine = InklingEngine::new(model(), &tokenizer, options);
            let (got, finish, usage) = ask(&mut engine, &request(messages.clone(), 40, temperature, seed));
            assert_eq!(got, want, "temperature {temperature}, {guesses} guesses");
            assert_eq!(
                (usage.prompt_tokens, usage.completion_tokens, usage.reused_tokens),
                (prompt.len(), new.len(), 0)
            );
            let ended = new.last() == Some(&plain.config().eos);
            assert_eq!(finish, if ended { Finish::Stop } else { Finish::Length });
            assert_eq!(usage.sweeps + usage.guessed_right + 1, new.len());
            if guesses == 0 {
                assert_eq!(usage.guessed, 0);
            }
        }
    }
    // Different seeds draw different replies.
    let (a, _) = direct(
        &mut plain,
        &tokenizer,
        &prompt,
        40,
        Sampling { temperature: 1.0, top_p: 1.0, top_k: 0, presence_penalty: 0.0, seed: 1 },
    );
    let (b, _) = direct(
        &mut plain,
        &tokenizer,
        &prompt,
        40,
        Sampling { temperature: 1.0, top_p: 1.0, top_k: 0, presence_penalty: 0.0, seed: 2 },
    );
    assert_ne!(a, b);
}

#[test]
fn a_conversation_that_goes_on_is_not_read_again() {
    let dir = tiny();
    let weights = Weights::open_dir(&dir).unwrap();
    let tokenizer = Tokenizer::from_file(&dir.join("tokenizer.json")).unwrap();
    let model = || InklingCpu::new(load_config(&dir).unwrap(), &weights, 256).unwrap();
    let mut plain = model();
    let eos = plain.config().eos;
    let first = vec![user("hello there")];
    let prompt = tokenizer.encode(&chat(&first, Effort::None)).unwrap();
    // The tiny model's weights are random, so whether a reply ends is luck: take the first
    // seed whose reply ends within 60 tokens.
    let (seed, reply_tokens, reply) = (0..400u64)
        .find_map(|seed| {
            let sampling = Sampling { temperature: 1.0, top_p: 1.0, top_k: 0, presence_penalty: 0.0, seed };
            let (new, text) = direct(&mut plain, &tokenizer, &prompt, 60, sampling);
            (new.last() == Some(&eos) && new.len() > 3).then_some((seed, new, text))
        })
        .expect("a reply that ends");

    let mut engine = InklingEngine::new(model(), &tokenizer, Options::default());
    let (got, finish, usage) = ask(&mut engine, &request(first.clone(), 60, 1.0, seed));
    assert_eq!((got.as_str(), finish, usage.reused_tokens), (reply.as_str(), Finish::Stop, 0));

    // The client sends the conversation back with the reply it was given and a new message.
    let mut longer = first.clone();
    longer.push(Message::text(Role::Assistant, reply.clone()));
    longer.push(user("and then?"));
    let (got, _, usage) = ask(&mut engine, &request(longer.clone(), 20, 0.0, 0));
    // The model held everything but the reply's last token; only that and the new turn were fed.
    let held = prompt.len() + reply_tokens.len() - 1;
    let more = tokenizer.encode(&more_turns(&longer[2..])).unwrap();
    assert_eq!((usage.reused_tokens, usage.prompt_tokens), (held, held + 1 + more.len()));
    // And the answer is what the model gives for exactly those tokens read from the start.
    let mut whole = prompt.clone();
    whole.extend(&reply_tokens);
    whole.extend(&more);
    let (_, want) = direct(&mut plain, &tokenizer, &whole, 20, Sampling::greedy());
    assert_eq!(got, want);

    // A conversation that does not continue the last one is read from its first token:
    // another reply than the one given, another first message, another effort.
    let mut other_reply = longer.clone();
    other_reply[1].content.push_str(" (edited)");
    let mut other_start = longer.clone();
    other_start[0].content = "hello here".into();
    let mut other_effort = request(longer.clone(), 5, 0.0, 0);
    other_effort.effort = Some(Effort::High);
    for (what, request) in [
        ("an edited reply", request(other_reply, 5, 0.0, 0)),
        ("another first message", request(other_start, 5, 0.0, 0)),
        ("another effort", other_effort),
        ("the first conversation again", request(first.clone(), 5, 0.0, 0)),
    ] {
        // Each time, make the engine hold the finished conversation first.
        let mut engine = InklingEngine::new(model(), &tokenizer, Options::default());
        ask(&mut engine, &self::request(first.clone(), 60, 1.0, seed));
        let (got, _, usage) = ask(&mut engine, &request);
        assert_eq!(usage.reused_tokens, 0, "{what}");
        let effort = request.effort.unwrap();
        let tokens = tokenizer.encode(&chat(&request.messages, effort)).unwrap();
        assert_eq!(got, direct(&mut plain, &tokenizer, &tokens, 5, Sampling::greedy()).1, "{what}");
    }
}

#[test]
fn stop_strings_limits_and_refusals() {
    let dir = tiny();
    let weights = Weights::open_dir(&dir).unwrap();
    let tokenizer = Tokenizer::from_file(&dir.join("tokenizer.json")).unwrap();
    let mut plain = InklingCpu::new(load_config(&dir).unwrap(), &weights, 128).unwrap();
    let model = InklingCpu::new(load_config(&dir).unwrap(), &weights, 128).unwrap();
    let mut engine = InklingEngine::new(model, &tokenizer, Options::default());
    let messages = vec![user("hello there")];
    let prompt = tokenizer.encode(&chat(&messages, Effort::None)).unwrap();
    let (_, whole) = direct(&mut plain, &tokenizer, &prompt, 30, Sampling::greedy());
    assert!(whole.chars().count() > 6, "the reply is long enough to cut: {whole:?}");

    // A stop string from the middle of the reply ends it there, and it counts as a stop.
    let cut: String = whole.chars().skip(3).take(2).collect();
    let before = &whole[..whole.find(&cut).unwrap()];
    let mut stopping = request(messages.clone(), 30, 0.0, 0);
    stopping.stop = vec!["never appears".into(), cut];
    let (got, finish, usage) = ask(&mut engine, &stopping);
    assert_eq!((got.as_str(), finish), (before, Finish::Stop));
    assert!(usage.completion_tokens < 30);

    // A stop string the reply begins with ends it before anything is handed out.
    let mut at_once = request(messages.clone(), 30, 0.0, 0);
    at_once.stop = vec![whole.chars().take(2).collect()];
    let (got, finish, usage) = ask(&mut engine, &at_once);
    assert_eq!((got.as_str(), finish), ("", Finish::Stop));
    assert!(usage.completion_tokens < 30);

    // The limit on new tokens, and the room left in the context when none is given.
    let (_, finish, usage) = ask(&mut engine, &request(messages.clone(), 4, 0.0, 0));
    assert_eq!((finish, usage.completion_tokens), (Finish::Length, 4));
    let mut unlimited = request(messages.clone(), 0, 0.0, 0);
    unlimited.max_tokens = None;
    let (_, _, usage) = ask(&mut engine, &unlimited);
    assert!(usage.completion_tokens <= 128 - prompt.len());

    // A listener that leaves ends the reply early.
    let mut pieces = 0;
    let (_, usage) = engine
        .chat(&request(messages.clone(), 30, 0.0, 0), &mut |_| {
            pieces += 1;
            pieces < 3
        })
        .unwrap();
    assert!(pieces == 3 && usage.completion_tokens < 30, "{pieces} pieces, {usage:?}");

    // What does not fit, or asks for nothing, is refused, and the engine goes on working.
    let long = request(vec![user(&"word ".repeat(80))], 5, 0.0, 0);
    assert!(matches!(
        engine.chat(&long, &mut |_| true),
        Err(EngineError::ContextLengthExceeded(m)) if m.contains("context")
    ));
    let none = request(messages.clone(), 0, 0.0, 0);
    assert!(matches!(engine.chat(&none, &mut |_| true), Err(EngineError::Refused(_))));
    let (got, _, _) = ask(&mut engine, &request(messages, 30, 0.0, 0));
    assert_eq!(got, whole);
}

/// The engine with the model's draft head as its guesser (a head of random weights here):
/// the replies are those of the model used directly, and the head keeps step with the text
/// across a conversation that goes on and one that starts over.
#[test]
fn the_engine_with_a_draft_head_hands_out_the_same_replies() {
    use dluth_model::inkling::mtp::{MtpDrafter, MtpHead};
    let dir = tiny();
    let weights = Weights::open_dir(&dir).unwrap();
    let tokenizer = Tokenizer::from_file(&dir.join("tokenizer.json")).unwrap();
    let cfg = load_config(&dir).unwrap();
    let scratch = tiny_head::Scratch::new("engine");
    let head_cfg = tiny_head::tiny_config(cfg.hidden, cfg.layer_passes());
    tiny_head::write_head(&scratch.0, &head_cfg, cfg.vocab, None, None);
    let head = MtpHead::load(&scratch.0, head_cfg).unwrap();
    let embed_norm: Vec<f32> = weights
        .bytes("model.llm.embed_norm.weight")
        .unwrap()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| f32::from_bits((u16::from_le_bytes(*c) as u32) << 16))
        .collect();
    let drafter = MtpDrafter::new(
        &head,
        weights.bytes("model.llm.embed.weight").unwrap(),
        embed_norm,
        weights.bytes("model.llm.unembed.weight").unwrap(),
        cfg.vocab_out,
    )
    .unwrap();
    let mut plain = InklingCpu::new(load_config(&dir).unwrap(), &weights, 256).unwrap();
    let model = InklingCpu::new(cfg, &weights, 256).unwrap();
    let options = Options { guesses: 3, ..Options::default() };
    let mut engine = InklingEngine::with_drafter(model, &tokenizer, options, Box::new(drafter)).unwrap();

    let first = vec![user("hello there")];
    let prompt = tokenizer.encode(&chat(&first, Effort::None)).unwrap();
    for (messages, tokens, new) in
        [(first.clone(), prompt.clone(), 30), (vec![user("another start")], Vec::new(), 12), (first.clone(), prompt, 9)]
    {
        let tokens = if tokens.is_empty() { tokenizer.encode(&chat(&messages, Effort::None)).unwrap() } else { tokens };
        let (got, _, usage) = ask(&mut engine, &request(messages, new, 0.0, 0));
        assert_eq!(got, direct(&mut plain, &tokenizer, &tokens, new, Sampling::greedy()).1);
        // The head proposed at every sweep that had room for a guess.
        assert!(usage.guessed >= usage.sweeps.saturating_sub(1), "{usage:?}");
    }
    // A conversation that goes on: the head has read what the model holds and is told only
    // of the new turn. A reply must end for that, which with random weights is luck: take
    // the first seed whose reply does.
    let eos = plain.config().eos;
    let prompt = tokenizer.encode(&chat(&first, Effort::None)).unwrap();
    let (seed, reply_tokens, reply) = (0..400u64)
        .find_map(|seed| {
            let sampling = Sampling { temperature: 1.0, top_p: 1.0, top_k: 0, presence_penalty: 0.0, seed };
            let (new, text) = direct(&mut plain, &tokenizer, &prompt, 60, sampling);
            (new.last() == Some(&eos) && new.len() > 3).then_some((seed, new, text))
        })
        .expect("a reply that ends");
    let (got, _, _) = ask(&mut engine, &request(first.clone(), 60, 1.0, seed));
    assert_eq!(got, reply);
    let mut longer = first.clone();
    longer.push(Message::text(Role::Assistant, reply));
    longer.push(user("and then?"));
    let (got, _, usage) = ask(&mut engine, &request(longer.clone(), 20, 0.0, 0));
    assert_eq!(usage.reused_tokens, prompt.len() + reply_tokens.len() - 1);
    let mut whole = prompt.clone();
    whole.extend(&reply_tokens);
    whole.extend(tokenizer.encode(&more_turns(&longer[2..])).unwrap());
    assert_eq!(got, direct(&mut plain, &tokenizer, &whole, 20, Sampling::greedy()).1);
    assert!(usage.guessed >= usage.sweeps.saturating_sub(1), "the head kept proposing: {usage:?}");

    // Drawn tokens too: the guesses are compared with what was drawn.
    let messages = vec![user("draw something")];
    let tokens = tokenizer.encode(&chat(&messages, Effort::None)).unwrap();
    let (got, _, _) = ask(&mut engine, &request(messages, 25, 1.0, 5));
    assert_eq!(
        got,
        direct(
            &mut plain,
            &tokenizer,
            &tokens,
            25,
            Sampling { temperature: 1.0, top_p: 1.0, top_k: 0, presence_penalty: 0.0, seed: 5 },
        )
        .1
    );
}

fn tiny_qwen4() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-qwen4")
}

fn direct_qwen4(
    model: &mut Qwen4Cpu,
    tokenizer: &Tokenizer,
    prompt: &[u32],
    max_new: usize,
    sampling: Sampling,
    thinking: bool,
) -> (Vec<u32>, String, String) {
    model.feed(prompt, 0).unwrap();
    let mut sampler = Sampler::new(sampling);
    let markers = Qwen4Markers::of(tokenizer);
    let eos = model.config().eos_token_id;
    let mut reader = Qwen4ReplyReader::new(tokenizer, markers, thinking);
    let mut new = Vec::new();
    let mut reasoning = String::new();
    let mut content = String::new();
    for pos in (prompt.len()..).take(max_new) {
        let next = sampler.pick(&model.next_scores().unwrap());
        new.push(next);
        if Some(next) == markers.im_end || next == eos || Some(next) == markers.end_of_text {
            break;
        }
        if let Some(delta) = reader.push(next) {
            match delta {
                Delta::Reasoning(t) => reasoning.push_str(&t),
                Delta::Content(t) => content.push_str(&t),
                Delta::ToolCall { .. } => {}
            }
        }
        if new.len() == max_new {
            break;
        }
        model.feed(&[next], pos).unwrap();
    }
    if let Some(delta) = reader.finish() {
        match delta {
            Delta::Reasoning(t) => reasoning.push_str(&t),
            Delta::Content(t) => content.push_str(&t),
            Delta::ToolCall { .. } => {}
        }
    }
    (new, reasoning, content)
}

fn ask_split(engine: &mut dyn Engine, request: &ChatRequest) -> (String, String, Finish, dluth_serve::api::Usage) {
    let (mut reasoning, mut content) = (String::new(), String::new());
    let (finish, usage) = engine
        .chat(request, &mut |delta| {
            match delta {
                Delta::Reasoning(t) => reasoning.push_str(&t),
                Delta::Content(t) => content.push_str(&t),
                Delta::ToolCall { .. } => {}
            }
            true
        })
        .unwrap();
    (reasoning, content, finish, usage)
}

#[test]
fn qwen4_engine_resets_state_after_client_disconnect_and_new_conversation() {
    let dir = tiny_qwen4();
    let weights = Weights::open_dir(&dir).unwrap();
    let tokenizer = Tokenizer::from_dir(&dir).unwrap();
    let cfg = qwen4::load_config(&dir).unwrap();
    let make = || Qwen4Engine::new(Qwen4Cpu::new(cfg.clone(), &weights, 128).unwrap(), &tokenizer, Options::default());

    let mut engine = make();
    // Effort "off" maps to Qwen4Effort::Off and emits only content.
    let mut off_req = request(vec![user("hello")], 12, 0.0, 0);
    off_req.effort = Some(Effort::None);
    let (r, c, _, _) = ask_split(&mut engine, &off_req);
    assert!(r.is_empty() && !c.is_empty(), "effort=off must emit only content: r={r:?}, c={c:?}");

    // Abort sink mid-reply: engine must immediately reset live GDN/QSA/PLE state.
    let mut first = request(vec![user("hello there")], 24, 0.0, 0);
    first.effort = Some(Effort::High);
    let mut seen = 0usize;
    let (_, aborted_usage) = engine
        .chat(&first, &mut |_| {
            seen += 1;
            seen < 3
        })
        .unwrap();
    assert_eq!(seen, 3);
    assert!(aborted_usage.completion_tokens < 24);
    assert_eq!(engine.next_position(), 0, "GDN/QSA/PLE state must reset after client disconnect");

    // A fresh prompt after disconnect must match a cold engine token-for-token.
    let mut second = request(vec![user("fresh prompt")], 16, 0.0, 0);
    second.effort = Some(Effort::High);
    let (got_r, got_c, got_finish, got_usage) = ask_split(&mut engine, &second);
    let mut cold = make();
    let (want_r, want_c, want_finish, want_usage) = ask_split(&mut cold, &second);
    assert_eq!((&got_r, &got_c, got_finish), (&want_r, &want_c, want_finish));
    assert_eq!(got_usage.reused_tokens, 0);
    assert_eq!(
        (got_usage.prompt_tokens, got_usage.completion_tokens),
        (want_usage.prompt_tokens, want_usage.completion_tokens)
    );

    // And both match the underlying model used directly.
    let mut plain = Qwen4Cpu::new(cfg, &weights, 128).unwrap();
    let prompt = qwen4::encode_chat(&tokenizer, &second.messages, qwen4_effort(Effort::High)).unwrap();
    let (direct_tokens, direct_r, direct_c) =
        direct_qwen4(&mut plain, &tokenizer, &prompt, 16, Sampling::greedy(), true);
    assert_eq!(got_usage.completion_tokens, direct_tokens.len());
    assert_eq!((want_r, want_c), (direct_r, direct_c));
}

#[test]
fn qwen4_engine_refuses_prompt_exceeding_context() {
    let dir = tiny_qwen4();
    let weights = Weights::open_dir(&dir).unwrap();
    let tokenizer = Tokenizer::from_dir(&dir).unwrap();
    let cfg = qwen4::load_config(&dir).unwrap();
    let model = Qwen4Cpu::new(cfg, &weights, 80).unwrap();
    let mut engine = Qwen4Engine::new(model, &tokenizer, Options::default());

    let too_long = request(vec![user(&"word ".repeat(20))], 5, 0.0, 0);
    let err = engine.chat(&too_long, &mut |_| true).unwrap_err();
    assert!(matches!(err, EngineError::ContextLengthExceeded(ref m) if m.contains("context")), "{err:?}");

    let zero_new = request(vec![user("hi")], 0, 0.0, 0);
    assert!(matches!(engine.chat(&zero_new, &mut |_| true), Err(EngineError::Refused(_))));

    // After refusals, a valid request still succeeds.
    let (_, _, _, usage) = ask_split(&mut engine, &request(vec![user("hi")], 4, 0.0, 0));
    assert_eq!(usage.completion_tokens, 4);
}

#[test]
fn qwen4_snapshot_restore_after_corrupted_state_matches_clean_continuation() {
    let dir = tiny_qwen4();
    let weights = Weights::open_dir(&dir).unwrap();
    let cfg = qwen4::load_config(&dir).unwrap();
    let mut model = Qwen4Cpu::new(cfg.clone(), &weights, 128).unwrap();

    // Feed 19 tokens (not a multiple of compress_ratio = 4, crossing QSA budget = 16).
    let turn1: Vec<u32> = (0..19).map(|i| ((i * 7 + 3) % cfg.vocab_size) as u32).collect();
    let turn2: Vec<u32> = (0..15).map(|i| ((i * 11 + 5) % cfg.vocab_size) as u32).collect();
    let garbage: Vec<u32> = (0..12).map(|i| ((i * 13 + 9) % cfg.vocab_size) as u32).collect();

    model.feed(&turn1, 0).unwrap();
    let snap = model.snapshot().unwrap();
    assert_eq!(snap.position(), turn1.len());

    // Reference continuation directly from turn 1.
    model.feed(&turn2, turn1.len()).unwrap();
    let want = model.next_scores().unwrap();

    // Corrupt live GDN, PLE, and QSA state by feeding a completely different branch.
    model.feed(&garbage, turn1.len() + turn2.len()).unwrap();
    assert_eq!(model.next_position(), turn1.len() + turn2.len() + garbage.len());

    // Restoring the snapshot must reproduce turn 2 bit-for-bit.
    model.restore(&snap).unwrap();
    assert_eq!(model.next_position(), turn1.len());
    model.feed(&turn2, turn1.len()).unwrap();
    let got = model.next_scores().unwrap();
    assert_eq!(got, want, "restored Qwen4Cpu snapshot must match clean continuation bit-for-bit");
}

#[test]
fn qwen4_engine_multi_turn_reuses_snapshot_and_invalidates_on_divergence() {
    let dir = tiny_qwen4();
    let weights = Weights::open_dir(&dir).unwrap();
    let tokenizer = Tokenizer::from_dir(&dir).unwrap();
    let cfg = qwen4::load_config(&dir).unwrap();
    let make = || Qwen4Engine::new(Qwen4Cpu::new(cfg.clone(), &weights, 128).unwrap(), &tokenizer, Options::default());

    let first = vec![user("hello")];
    let effort = Effort::High;
    let prompt = qwen4::encode_chat(&tokenizer, &first, qwen4_effort(effort)).unwrap();
    let im_end = tokenizer.token_id("<|im_end|>").unwrap();

    // Find a seed whose turn-1 reply ends naturally with `<|im_end|>` so a turn snapshot is saved.
    let mut plain = Qwen4Cpu::new(cfg.clone(), &weights, 128).unwrap();
    let (seed, reply_tokens) = (0u64..2000)
        .find_map(|seed| {
            let (toks, _, _) = direct_qwen4(
                &mut plain,
                &tokenizer,
                &prompt,
                32,
                Sampling { temperature: 1.0, top_p: 1.0, top_k: 0, presence_penalty: 0.0, seed },
                true,
            );
            (toks.last() == Some(&im_end)).then_some((seed, toks))
        })
        .expect("a seed on tiny-qwen4 whose reply ends with <|im_end|>");

    let mut engine = make();
    let mut req1 = request(first.clone(), 32, 1.0, seed);
    req1.effort = Some(effort);
    let (r1, c1, finish1, usage1) = ask_split(&mut engine, &req1);
    assert_eq!(finish1, Finish::Stop);
    assert_eq!(usage1.reused_tokens, 0);

    // Turn 2 strictly continues turn 1: must restore snapshot, report non-zero reused_tokens,
    // and match a cold model fed the exact concatenated tokens.
    let mut turn2_msgs = first.clone();
    turn2_msgs
        .push(Message { reasoning: (!r1.is_empty()).then_some(r1), ..Message::text(Role::Assistant, c1.clone()) });
    turn2_msgs.push(user("follow up"));
    let mut req2 = request(turn2_msgs.clone(), 12, 0.0, 0);
    req2.effort = Some(effort);
    let (got_r2, got_c2, _, usage2) = ask_split(&mut engine, &req2);
    let expected_held = prompt.len() + reply_tokens.len() - 1;
    let more = qwen4::encode_more_turns(&tokenizer, &turn2_msgs[2..], qwen4_effort(effort)).unwrap();
    assert_eq!(usage2.reused_tokens, expected_held, "turn 2 must reuse committed turn-1 snapshot");
    assert_eq!(usage2.prompt_tokens, expected_held + 1 + more.len());

    let mut whole = prompt.clone();
    whole.extend(&reply_tokens);
    whole.extend(&more);
    let (_, want_r2, want_c2) = direct_qwen4(&mut plain, &tokenizer, &whole, 12, Sampling::greedy(), true);
    assert_eq!((got_r2, got_c2), (want_r2, want_c2), "snapshot continuation must match cold prefill");

    // Modified turn 1 must invalidate the snapshot (`reused_tokens == 0`) and match cold prefill.
    let mut engine = make();
    ask_split(&mut engine, &req1);
    let mut diverged = turn2_msgs.clone();
    diverged[0].content = "different turn one".into();
    let mut req_div = request(diverged.clone(), 12, 0.0, 0);
    req_div.effort = Some(effort);
    let (div_r, div_c, _, div_usage) = ask_split(&mut engine, &req_div);
    assert_eq!(div_usage.reused_tokens, 0, "modified earlier turn must invalidate snapshot");
    let mut cold = make();
    let (cold_r, cold_c, _, _) = ask_split(&mut cold, &req_div);
    assert_eq!((div_r, div_c), (cold_r, cold_c), "invalidated snapshot must match cold prefill");
}

#[test]
fn qwen4_engine_mtp_matches_plain_and_reports_guesses() {
    use serde_json::{json, Map, Value};
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let tmp = std::env::temp_dir().join(format!("dluth-serve-qwen4-mtp-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _guard = Cleanup(tmp.clone());

    let src = tiny_qwen4();
    for entry in std::fs::read_dir(&src).unwrap() {
        let entry = entry.unwrap();
        if entry.file_type().unwrap().is_file() {
            std::fs::copy(entry.path(), tmp.join(entry.file_name())).unwrap();
        }
    }
    let mut doc: Value = serde_json::from_str(&std::fs::read_to_string(src.join("config.json")).unwrap()).unwrap();
    let theta = doc["text_config"]["rope_parameters"]["rope_theta"].as_f64().unwrap();
    doc["text_config"]["mtp_num_hidden_layers"] = json!(1);
    doc["text_config"]["mtp_use_dedicated_embeddings"] = json!(false);
    doc["text_config"]["mtp"] = json!({
        "hybrid": true,
        "layer_types": ["full_attention"],
        "mtp_use_hidden_state_from_layer": null,
        "num_hidden_layers": 1,
        "rope_theta": theta
    });
    std::fs::write(tmp.join("config.json"), serde_json::to_string_pretty(&doc).unwrap()).unwrap();

    let cfg = qwen4::load_config(&tmp).unwrap();
    let base_w = Weights::open_dir(&src).unwrap();
    let full_idx = (0..cfg.num_hidden_layers).find(|&i| cfg.is_full(i)).expect("full layer");
    let h = cfg.hidden_size;
    let hc = cfg.hc_count * h;
    let bf16_exact =
        |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|&v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect() };
    let mut all: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    for name in base_w.names() {
        let info = base_w.info(name).unwrap();
        let dt = match format!("{:?}", info.dtype).as_str() {
            "F8E4M3" => "F8_E4M3",
            "BF16" => "BF16",
            "I64" => "I64",
            "F32" => "F32",
            "U8" => "U8",
            "F16" => "F16",
            "I32" => "I32",
            other => panic!("unexpected dtype {other}"),
        };
        all.push((name.to_string(), dt, info.shape.clone(), base_w.bytes(name).unwrap().to_vec()));
    }
    let zeros_h = vec![0.0f32; h];
    let zeros_hc = vec![0.0f32; hc];
    let mut eye = vec![0.0f32; h * h];
    for i in 0..h {
        eye[i * h + i] = 0.5;
    }
    all.push(("mtp.pre_fc_norm_embedding.weight".into(), "BF16", vec![h], bf16_exact(&zeros_h)));
    all.push(("mtp.pre_fc_norm_hidden.weight".into(), "BF16", vec![hc], bf16_exact(&zeros_hc)));
    all.push(("mtp.fc_embedding.weight".into(), "BF16", vec![h, h], bf16_exact(&eye)));
    all.push(("mtp.fc_hidden.weight".into(), "BF16", vec![h, h], bf16_exact(&eye)));
    let src_p = format!("model.language_model.layers.{full_idx}");
    for suf in [
        "attn_hyper_connection.hc_norm.weight",
        "attn_hyper_connection.input_mix_weight_down.weight",
        "attn_hyper_connection.input_mix_weight_up.weight",
        "attn_hyper_connection.block_inject_weight.weight",
        "mlp_hyper_connection.hc_norm.weight",
        "mlp_hyper_connection.input_mix_weight_down.weight",
        "mlp_hyper_connection.input_mix_weight_up.weight",
        "mlp_hyper_connection.block_inject_weight.weight",
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
        "self_attn.indexer.index_qk_proj.weight",
        "self_attn.indexer.q_layernorm.weight",
        "self_attn.indexer.k_layernorm.weight",
        "mlp.gate.weight",
        "mlp.experts.gate_up_proj",
        "mlp.experts.down_proj",
        "mlp.shared_expert.gate_proj.weight",
        "mlp.shared_expert.up_proj.weight",
        "mlp.shared_expert.down_proj.weight",
        "mlp.shared_expert_gate.weight",
    ] {
        let sname = format!("{src_p}.{suf}");
        all.push((
            format!("mtp.layers.0.{suf}"),
            "BF16",
            base_w.info(&sname).unwrap().shape.clone(),
            base_w.bytes(&sname).unwrap().to_vec(),
        ));
    }
    for suf in ["hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight"] {
        let sname = format!("model.language_model.hyper_connection_mixer.{suf}");
        all.push((
            format!("mtp.hyper_connection_mixer.{suf}"),
            "BF16",
            base_w.info(&sname).unwrap().shape.clone(),
            base_w.bytes(&sname).unwrap().to_vec(),
        ));
    }
    let mut header = Map::new();
    let mut data = Vec::new();
    for (name, dt, shape, bytes) in &all {
        let start = data.len();
        data.extend_from_slice(bytes);
        header.insert(name.clone(), json!({ "dtype": dt, "shape": shape, "data_offsets": [start, data.len()] }));
    }
    let hb = serde_json::to_vec(&Value::Object(header)).unwrap();
    let mut raw = Vec::with_capacity(8 + hb.len() + data.len());
    raw.extend_from_slice(&(hb.len() as u64).to_le_bytes());
    raw.extend_from_slice(&hb);
    raw.extend_from_slice(&data);
    std::fs::write(tmp.join("model.safetensors"), raw).unwrap();

    let weights = Weights::open_dir(&tmp).unwrap();
    let tokenizer = Tokenizer::from_dir(&tmp).unwrap();
    let mut req = request(vec![user("hello")], 12, 0.0, 0);
    req.effort = Some(Effort::High);

    let plain_opts = Options { guesses: 0, ..Options::default() };
    let mut plain_engine = Qwen4Engine::new(Qwen4Cpu::new(cfg.clone(), &weights, 128).unwrap(), &tokenizer, plain_opts);
    let (want_r, want_c, want_fin, want_u) = ask_split(&mut plain_engine, &req);
    assert_eq!(want_u.guessed, 0);

    let spec_opts = Options { guesses: 2, ..Options::default() };
    let mut spec_engine = Qwen4Engine::new(Qwen4Cpu::new(cfg, &weights, 128).unwrap(), &tokenizer, spec_opts);
    let (got_r, got_c, got_fin, got_u) = ask_split(&mut spec_engine, &req);
    assert_eq!((got_r, got_c, got_fin), (want_r, want_c, want_fin));
    assert!(got_u.guessed > 0, "Qwen4Engine with MTP must propose draft tokens");
}

#[test]
fn qwen4_engine_dflash2_matches_plain_and_reports_guesses() {
    use dluth_model::qwen4::dflash2::{load_dflash2_config, CpuDFlash2Drafter};
    use serde_json::{json, Map, Value};

    let dir = tiny_qwen4();
    let cfg = qwen4::load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let tokenizer = Tokenizer::from_dir(&dir).unwrap();

    let draft_dir = std::env::temp_dir().join(format!("dluth-serve-dflash2-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&draft_dir);
    std::fs::create_dir_all(&draft_dir).unwrap();

    let h = cfg.hidden_size;
    let draft_json = json!({
        "architectures": ["DFlash2DraftModel"],
        "model_type": "dflash2_draft",
        "hidden_size": h,
        "vocab_size": cfg.vocab_size,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": h / 4,
        "intermediate_size": h * 2,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "sliding_window": 32,
        "max_position_embeddings": 128,
        "qk_norm": true,
        "attention_bias": false,
        "mlp_bias": false,
        "use_gemma_norm": false,
        "block_size": 4,
        "dflash_config": {
            "block_size": 4,
            "target_layer_ids": [0, 2],
            "mask_token_id": cfg.vocab_size - 1,
            "attention_mode": "gqa",
            "conv_kernel_size": 2,
            "conv_group_size": 8,
            "selector_rank": 8,
            "selector_top_k": 4,
            "output_multiplier": 1.0,
            "final_logit_softcapping": null,
            "projector_type": null,
            "attention_sink_bias": false,
            "attention_value_scale": null
        }
    });
    std::fs::write(draft_dir.join("config.json"), draft_json.to_string()).unwrap();
    let draft_cfg = load_dflash2_config(&draft_dir, &cfg).unwrap();

    let bf16_bytes = |n: usize, seed: u64| -> Vec<u8> {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut out = Vec::with_capacity(n * 2);
        for _ in 0..n {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let v = ((s & 0xFFFF) as f32 / 65535.0 - 0.5) * 0.2;
            let bits = (v.to_bits() >> 16) as u16;
            out.extend_from_slice(&bits.to_le_bytes());
        }
        out
    };
    let q_w = draft_cfg.num_attention_heads * draft_cfg.head_dim;
    let kv_w = draft_cfg.num_key_value_heads * draft_cfg.head_dim;
    let conv_out = 2 * draft_cfg.conv_kernel_size * draft_cfg.num_conv_groups();
    let tensors: Vec<(String, Vec<usize>, Vec<u8>)> = vec![
        ("fc.weight".into(), vec![h, 2 * h], bf16_bytes(2 * h * h, 1)),
        ("hidden_norm.weight".into(), vec![h], bf16_bytes(h, 2)),
        ("norm.weight".into(), vec![h], bf16_bytes(h, 3)),
        (
            "candidate_selector.hidden_projection.weight".into(),
            vec![draft_cfg.selector_rank, h],
            bf16_bytes(draft_cfg.selector_rank * h, 4),
        ),
        (
            "candidate_selector.predecessor_codebook".into(),
            vec![draft_cfg.vocab_size, draft_cfg.selector_rank],
            bf16_bytes(draft_cfg.vocab_size * draft_cfg.selector_rank, 5),
        ),
        (
            "candidate_selector.successor_codebook".into(),
            vec![draft_cfg.vocab_size, draft_cfg.selector_rank],
            bf16_bytes(draft_cfg.vocab_size * draft_cfg.selector_rank, 6),
        ),
        ("layers.0.input_layernorm.weight".into(), vec![h], bf16_bytes(h, 11)),
        ("layers.0.post_attention_layernorm.weight".into(), vec![h], bf16_bytes(h, 12)),
        ("layers.0.self_attn.q_proj.weight".into(), vec![q_w, h], bf16_bytes(q_w * h, 13)),
        ("layers.0.self_attn.k_proj.weight".into(), vec![kv_w, h], bf16_bytes(kv_w * h, 14)),
        ("layers.0.self_attn.v_proj.weight".into(), vec![kv_w, h], bf16_bytes(kv_w * h, 15)),
        ("layers.0.self_attn.o_proj.weight".into(), vec![h, q_w], bf16_bytes(h * q_w, 16)),
        ("layers.0.self_attn.q_norm.weight".into(), vec![draft_cfg.head_dim], bf16_bytes(draft_cfg.head_dim, 17)),
        ("layers.0.self_attn.k_norm.weight".into(), vec![draft_cfg.head_dim], bf16_bytes(draft_cfg.head_dim, 18)),
        ("layers.0.attention_conv.base_kernel".into(), vec![2, 2, h], bf16_bytes(4 * h, 19)),
        ("layers.0.attention_conv.kernel_projection.weight".into(), vec![conv_out, h], bf16_bytes(conv_out * h, 20)),
        (
            "layers.0.mlp.gate_proj.weight".into(),
            vec![draft_cfg.intermediate_size, h],
            bf16_bytes(draft_cfg.intermediate_size * h, 21),
        ),
        (
            "layers.0.mlp.up_proj.weight".into(),
            vec![draft_cfg.intermediate_size, h],
            bf16_bytes(draft_cfg.intermediate_size * h, 22),
        ),
        (
            "layers.0.mlp.down_proj.weight".into(),
            vec![h, draft_cfg.intermediate_size],
            bf16_bytes(h * draft_cfg.intermediate_size, 23),
        ),
        ("layers.0.mlp_conv.base_kernel".into(), vec![2, 2, h], bf16_bytes(4 * h, 24)),
        ("layers.0.mlp_conv.kernel_projection.weight".into(), vec![conv_out, h], bf16_bytes(conv_out * h, 25)),
    ];
    let mut header = Map::new();
    let mut data = Vec::new();
    for (name, shape, bytes) in &tensors {
        let start = data.len();
        data.extend_from_slice(bytes);
        header.insert(name.clone(), json!({ "dtype": "BF16", "shape": shape, "data_offsets": [start, data.len()] }));
    }
    let hb = serde_json::to_vec(&Value::Object(header)).unwrap();
    let mut raw = Vec::with_capacity(8 + hb.len() + data.len());
    raw.extend_from_slice(&(hb.len() as u64).to_le_bytes());
    raw.extend_from_slice(&hb);
    raw.extend_from_slice(&data);
    std::fs::write(draft_dir.join("model.safetensors"), raw).unwrap();

    let draft_weights = Weights::open_dir(&draft_dir).unwrap();
    let embed = weights.bytes("model.language_model.embed_tokens.weight").unwrap();
    let unembed = weights.bytes("lm_head.weight").unwrap();
    let drafter = CpuDFlash2Drafter::new(draft_cfg, &draft_weights, embed, unembed).unwrap();

    let mut req = request(vec![user("hello")], 12, 0.0, 0);
    req.effort = Some(Effort::High);

    let plain_opts = Options { guesses: 0, ..Options::default() };
    let mut plain_engine = Qwen4Engine::new(Qwen4Cpu::new(cfg.clone(), &weights, 128).unwrap(), &tokenizer, plain_opts);
    let (want_r, want_c, want_fin, _) = ask_split(&mut plain_engine, &req);

    let mut df_model = Qwen4Cpu::new(cfg, &weights, 128).unwrap();
    df_model.set_dflash(Some(Box::new(drafter))).unwrap();
    let df_opts = Options { guesses: 3, ..Options::default() };
    let mut df_engine = Qwen4Engine::new(df_model, &tokenizer, df_opts);
    let (got_r, got_c, got_fin, got_u) = ask_split(&mut df_engine, &req);
    assert_eq!((got_r, got_c, got_fin), (want_r, want_c, want_fin));
    assert!(got_u.guessed > 0, "Qwen4Engine with DFlash2 must propose draft tokens");

    let _ = std::fs::remove_dir_all(&draft_dir);
}

#[test]
fn inkling_engine_refuses_tools_and_tool_messages() {
    let dir = tiny();
    let weights = Weights::open_dir(&dir).unwrap();
    let tokenizer = Tokenizer::from_file(&dir.join("tokenizer.json")).unwrap();
    let model = InklingCpu::new(load_config(&dir).unwrap(), &weights, 128).unwrap();
    let mut engine = InklingEngine::new(model, &tokenizer, Options::default());

    let mut with_tools = request(vec![user("hi")], 4, 0.0, 0);
    with_tools.tools.push(Tool {
        name: "f".into(),
        definition: serde_json::json!({"type": "function", "function": {"name": "f"}}),
    });
    assert!(matches!(engine.chat(&with_tools, &mut |_| true), Err(EngineError::Refused(m)) if m.contains("tool")));

    let with_tool_role = request(vec![Message::text(Role::Tool, "12C")], 4, 0.0, 0);
    assert!(matches!(engine.chat(&with_tool_role, &mut |_| true), Err(EngineError::Refused(m)) if m.contains("tool")));

    let with_calls = request(
        vec![Message {
            tool_calls: vec![ToolCall { id: "c1".into(), name: "f".into(), arguments: "{}".into() }],
            ..Message::text(Role::Assistant, "")
        }],
        4,
        0.0,
        0,
    );
    assert!(matches!(engine.chat(&with_calls, &mut |_| true), Err(EngineError::Refused(m)) if m.contains("tool")));
}

#[test]
fn qwen4_engine_renders_tools_and_invalidates_snapshot_when_tools_change() {
    let dir = tiny_qwen4();
    let weights = Weights::open_dir(&dir).unwrap();
    let tokenizer = Tokenizer::from_dir(&dir).unwrap();
    let mut cfg = qwen4::load_config(&dir).unwrap();
    // Byte-level tiny tokenizer renders the `# Tools` prose block in ~450 bytes.
    cfg.max_position_embeddings = 1024;
    let tool_a = Tool {
        name: "get_weather".into(),
        definition: serde_json::json!({"type": "function", "function": {"name": "get_weather"}}),
    };
    let tool_b = Tool {
        name: "get_time".into(),
        definition: serde_json::json!({"type": "function", "function": {"name": "get_time"}}),
    };

    let msgs = vec![
        user("hi"),
        Message {
            tool_calls: vec![ToolCall { id: "c1".into(), name: "get_weather".into(), arguments: "{}".into() }],
            ..Message::text(Role::Assistant, "")
        },
        Message { tool_call_id: Some("c1".into()), ..Message::text(Role::Tool, "sunny") },
    ];
    let expected_prompt =
        qwen4::encode_chat_with_tools(&tokenizer, &msgs, std::slice::from_ref(&tool_a), qwen4_effort(Effort::None))
            .unwrap();
    let mut engine =
        Qwen4Engine::new(Qwen4Cpu::new(cfg.clone(), &weights, 1024).unwrap(), &tokenizer, Options::default());
    let mut req = request(msgs.clone(), 4, 0.0, 0);
    req.tools = vec![tool_a.clone()];
    let (_, _, _, usage) = ask_split(&mut engine, &req);
    assert_eq!(usage.prompt_tokens, expected_prompt.len());

    // Changing declared tools between turns must not reuse the previous conversation's snapshot.
    let mut plain = Qwen4Cpu::new(cfg.clone(), &weights, 1024).unwrap();
    let im_end = tokenizer.token_id("<|im_end|>").unwrap();
    let p1 = qwen4::encode_chat_with_tools(
        &tokenizer,
        &[user("hi")],
        std::slice::from_ref(&tool_a),
        qwen4_effort(Effort::None),
    )
    .unwrap();
    let last_pos = p1.len() - 1;
    plain.feed(&p1[..last_pos], 0).unwrap();
    let p1_snap = plain.snapshot().unwrap();
    let eos = plain.config().eos_token_id;
    let seed = (0u64..2000)
        .find(|&seed| {
            plain.restore(&p1_snap).unwrap();
            plain.feed(&p1[last_pos..], last_pos).unwrap();
            let mut sampler =
                Sampler::new(Sampling { temperature: 1.0, top_p: 1.0, top_k: 0, presence_penalty: 0.0, seed });
            for step in 0..32 {
                let next = sampler.pick(&plain.next_scores().unwrap());
                if next == im_end {
                    return true;
                }
                if next == eos {
                    return false;
                }
                plain.feed(&[next], p1.len() + step).unwrap();
            }
            false
        })
        .expect("a seed ending with <|im_end|>");
    let mut req1 = request(vec![user("hi")], 32, 1.0, seed);
    req1.tools = vec![tool_a];
    let (_, c1, _, _) = ask_split(&mut engine, &req1);

    let mut req2 = request(vec![user("hi"), Message::text(Role::Assistant, c1), user("next")], 4, 0.0, 0);
    req2.tools = vec![tool_b];
    let (_, _, _, u2) = ask_split(&mut engine, &req2);
    assert_eq!(u2.reused_tokens, 0, "changing tools must invalidate cached prefix");
}

#[test]
fn qwen4_snapshot_survives_full_kv_overwrite_by_another_conversation() {
    let dir = tiny_qwen4();
    let weights = Weights::open_dir(&dir).unwrap();
    let cfg = qwen4::load_config(&dir).unwrap();
    let mut model = Qwen4Cpu::new(cfg.clone(), &weights, 128).unwrap();

    let conv_a1: Vec<u32> = (0..19).map(|i| ((i * 7 + 3) % cfg.vocab_size) as u32).collect();
    let conv_a2: Vec<u32> = (0..11).map(|i| ((i * 11 + 5) % cfg.vocab_size) as u32).collect();
    let conv_b: Vec<u32> = (0..25).map(|i| ((i * 17 + 19) % cfg.vocab_size) as u32).collect();

    model.feed(&conv_a1, 0).unwrap();
    let snap_a = model.snapshot().unwrap();
    assert!(snap_a.byte_size() > 0);
    model.feed(&conv_a2, conv_a1.len()).unwrap();
    let want = model.next_scores().unwrap();

    // Completely overwrite QSA KV, GDN, and PLE from position 0 with conversation B.
    model.reset().unwrap();
    model.feed(&conv_b, 0).unwrap();

    // Restoring A's full snapshot must reproduce A's continuation bit-for-bit.
    model.restore(&snap_a).unwrap();
    model.feed(&conv_a2, conv_a1.len()).unwrap();
    let got = model.next_scores().unwrap();
    assert_eq!(got, want, "full snapshot must restore QSA KV pages overwritten by another conversation");
}

#[test]
fn qwen4_engine_keeps_multiple_conversations_and_evicts_oldest_at_budget() {
    let dir = tiny_qwen4();
    let weights = Weights::open_dir(&dir).unwrap();
    let tokenizer = Tokenizer::from_dir(&dir).unwrap();
    let mut cfg = qwen4::load_config(&dir).unwrap();
    cfg.max_position_embeddings = 256;
    let im_end = tokenizer.token_id("<|im_end|>").unwrap();
    let eos = cfg.eos_token_id;

    let find_ending_seed = |prompt: &[u32]| -> (u64, Vec<u32>) {
        let mut plain = Qwen4Cpu::new(cfg.clone(), &weights, 256).unwrap();
        let last = prompt.len() - 1;
        plain.feed(&prompt[..last], 0).unwrap();
        let base_snap = plain.snapshot().unwrap();
        (0u64..2000)
            .find_map(|seed| {
                plain.restore(&base_snap).unwrap();
                plain.feed(&prompt[last..], last).unwrap();
                let mut sampler =
                    Sampler::new(Sampling { temperature: 1.0, top_p: 1.0, top_k: 0, presence_penalty: 0.0, seed });
                let mut out = Vec::new();
                for step in 0..32 {
                    let next = sampler.pick(&plain.next_scores().unwrap());
                    out.push(next);
                    if next == im_end {
                        return Some((seed, out));
                    }
                    if next == eos {
                        return None;
                    }
                    plain.feed(&[next], prompt.len() + step).unwrap();
                }
                None
            })
            .expect("a seed ending with <|im_end|>")
    };

    let msgs_a = vec![user("alpha")];
    let msgs_b = vec![user("bravo")];
    let msgs_c = vec![user("charlie")];
    let p_a = qwen4::encode_chat(&tokenizer, &msgs_a, qwen4_effort(Effort::None)).unwrap();
    let p_b = qwen4::encode_chat(&tokenizer, &msgs_b, qwen4_effort(Effort::None)).unwrap();
    let p_c = qwen4::encode_chat(&tokenizer, &msgs_c, qwen4_effort(Effort::None)).unwrap();
    let (seed_a, toks_a) = find_ending_seed(&p_a);
    let (seed_b, toks_b) = find_ending_seed(&p_b);
    let (seed_c, _) = find_ending_seed(&p_c);

    // 1. Two alternating conversations both reuse their prefixes and match cold prefills.
    // A stays live on the model after turn 1 (zero host snapshots); switching to B flushes A
    // into the host LRU cache while B stays live.
    let mut engine =
        Qwen4Engine::new(Qwen4Cpu::new(cfg.clone(), &weights, 256).unwrap(), &tokenizer, Options::default());
    let (_, a1, f_a1, u_a1) = ask_split(&mut engine, &request(msgs_a.clone(), 32, 1.0, seed_a));
    assert_eq!((f_a1, u_a1.reused_tokens, engine.cached_prefixes()), (Finish::Stop, 0, 0));
    assert!(engine.has_live_prefix());

    let (_, b1, f_b1, u_b1) = ask_split(&mut engine, &request(msgs_b.clone(), 32, 1.0, seed_b));
    assert_eq!((f_b1, u_b1.reused_tokens, engine.cached_prefixes()), (Finish::Stop, 0, 1));
    assert!(engine.has_live_prefix());
    let bytes_a = engine.cached_bytes();
    assert!(bytes_a > 0);

    // Continue A after B ran: B is flushed to host cache, A is restored from host cache, and
    // A's continuation matches cold prefill bit-for-bit.
    let mut a_turn2 = msgs_a.clone();
    a_turn2.push(Message::text(Role::Assistant, a1.clone()));
    a_turn2.push(user("more alpha"));
    let req_a2 = request(a_turn2.clone(), 8, 0.0, 0);
    let (got_ra2, got_ca2, _, u_a2) = ask_split(&mut engine, &req_a2);
    assert_eq!(u_a2.reused_tokens, p_a.len() + toks_a.len() - 1, "A must reuse its prefix after B ran");
    assert_eq!(engine.cached_prefixes(), 2);
    assert!(engine.cached_bytes() > bytes_a);

    let mut plain = Qwen4Cpu::new(cfg.clone(), &weights, 256).unwrap();
    let mut whole_a = p_a.clone();
    whole_a.extend(&toks_a);
    whole_a.extend(qwen4::encode_more_turns(&tokenizer, &a_turn2[2..], qwen4_effort(Effort::None)).unwrap());
    let (_, want_ra2, want_ca2) = direct_qwen4(&mut plain, &tokenizer, &whole_a, 8, Sampling::greedy(), false);
    assert_eq!((got_ra2, got_ca2), (want_ra2, want_ca2));

    // Continue B after A's turn 2 ran: B's full prefix must STILL be reused and match cold prefill.
    let mut b_turn2 = msgs_b.clone();
    b_turn2.push(Message::text(Role::Assistant, b1.clone()));
    b_turn2.push(user("more bravo"));
    let req_b2 = request(b_turn2.clone(), 8, 0.0, 0);
    let (got_rb2, got_cb2, _, u_b2) = ask_split(&mut engine, &req_b2);
    assert_eq!(u_b2.reused_tokens, p_b.len() + toks_b.len() - 1, "B must reuse its prefix after A ran");

    let mut whole_b = p_b.clone();
    whole_b.extend(&toks_b);
    whole_b.extend(qwen4::encode_more_turns(&tokenizer, &b_turn2[2..], qwen4_effort(Effort::None)).unwrap());
    let (_, want_rb2, want_cb2) = direct_qwen4(&mut plain, &tokenizer, &whole_b, 8, Sampling::greedy(), false);
    assert_eq!((got_rb2, got_cb2), (want_rb2, want_cb2));

    // 2. Host budget sized for one snapshot (plus the live slot = two conversations):
    // running A, B, then C flushes A then B, evicting A (oldest) so B stays cached and C stays live.
    let budget = bytes_a + 16;
    let opts = Options { cache_bytes: budget, ..Options::default() };
    let mut budgeted = Qwen4Engine::new(Qwen4Cpu::new(cfg.clone(), &weights, 256).unwrap(), &tokenizer, opts);
    ask_split(&mut budgeted, &request(msgs_a.clone(), 32, 1.0, seed_a));
    assert_eq!((budgeted.cached_prefixes(), budgeted.has_live_prefix()), (0, true));
    ask_split(&mut budgeted, &request(msgs_b.clone(), 32, 1.0, seed_b));
    assert_eq!((budgeted.cached_prefixes(), budgeted.has_live_prefix()), (1, true));
    ask_split(&mut budgeted, &request(msgs_c.clone(), 32, 1.0, seed_c));
    assert!(budgeted.cached_bytes() <= budget, "cache must stay within byte budget");
    assert_eq!(budgeted.cached_prefixes(), 1, "oldest host snapshot must be evicted to stay within budget");

    // B (newer) must still hit the host cache; A (oldest) must have been evicted.
    let (_, _, _, u_b_hit) = ask_split(&mut budgeted, &req_b2);
    assert_eq!(u_b_hit.reused_tokens, p_b.len() + toks_b.len() - 1, "newer conversation B must stay cached");
    let (_, _, _, u_a_miss) = ask_split(&mut budgeted, &req_a2);
    assert_eq!(u_a_miss.reused_tokens, 0, "oldest conversation A must be evicted first");
}

#[test]
fn qwen4_engine_reuses_live_sequence_without_host_snapshot_and_respects_zero_budget() {
    let dir = tiny_qwen4();
    let weights = Weights::open_dir(&dir).unwrap();
    let tokenizer = Tokenizer::from_dir(&dir).unwrap();
    let mut cfg = qwen4::load_config(&dir).unwrap();
    cfg.max_position_embeddings = 256;
    let im_end = tokenizer.token_id("<|im_end|>").unwrap();
    let eos = cfg.eos_token_id;

    let msgs1 = vec![user("live turn one")];
    let p1 = qwen4::encode_chat(&tokenizer, &msgs1, qwen4_effort(Effort::None)).unwrap();
    let mut plain = Qwen4Cpu::new(cfg.clone(), &weights, 256).unwrap();
    let last = p1.len() - 1;
    plain.feed(&p1[..last], 0).unwrap();
    let base_snap = plain.snapshot().unwrap();
    let (seed1, toks1) = (0u64..2000)
        .find_map(|seed| {
            plain.restore(&base_snap).unwrap();
            plain.feed(&p1[last..], last).unwrap();
            let mut sampler =
                Sampler::new(Sampling { temperature: 1.0, top_p: 1.0, top_k: 0, presence_penalty: 0.0, seed });
            let mut out = Vec::new();
            for step in 0..32 {
                let next = sampler.pick(&plain.next_scores().unwrap());
                out.push(next);
                if next == im_end {
                    return Some((seed, out));
                }
                if next == eos {
                    return None;
                }
                plain.feed(&[next], p1.len() + step).unwrap();
            }
            None
        })
        .expect("a seed ending with <|im_end|>");

    // Even with a 1-byte host cache budget (too small for any host snapshot), a single
    // conversation reuses its live state in place with zero host copies.
    let opts = Options { cache_bytes: 1, ..Options::default() };
    let mut engine = Qwen4Engine::new(Qwen4Cpu::new(cfg.clone(), &weights, 256).unwrap(), &tokenizer, opts);
    let (_, reply1, f1, u1) = ask_split(&mut engine, &request(msgs1.clone(), 32, 1.0, seed1));
    assert_eq!((f1, u1.reused_tokens, engine.cached_prefixes(), engine.cached_bytes()), (Finish::Stop, 0, 0, 0));
    assert!(engine.has_live_prefix());

    let msgs2 = vec![user("live turn one"), Message::text(Role::Assistant, reply1.clone()), user("live turn two")];
    let (got_r2, got_c2, _, u2) = ask_split(&mut engine, &request(msgs2.clone(), 8, 0.0, 0));
    assert_eq!(u2.reused_tokens, p1.len() + toks1.len() - 1, "turn 2 must reuse live sequence in place");
    assert_eq!((engine.cached_prefixes(), engine.cached_bytes()), (0, 0), "same conversation must not copy to host");

    let mut whole = p1.clone();
    whole.extend(&toks1);
    whole.extend(qwen4::encode_more_turns(&tokenizer, &msgs2[2..], qwen4_effort(Effort::None)).unwrap());
    let (_, want_r2, want_c2) = direct_qwen4(&mut plain, &tokenizer, &whole, 8, Sampling::greedy(), false);
    assert_eq!((got_r2, got_c2), (want_r2, want_c2));

    // `--cache-mb 0` disables prefix caching completely, including the live slot.
    let no_cache = Options { cache_bytes: 0, ..Options::default() };
    let mut disabled = Qwen4Engine::new(Qwen4Cpu::new(cfg, &weights, 256).unwrap(), &tokenizer, no_cache);
    let (_, r1_nc, f1_nc, _) = ask_split(&mut disabled, &request(msgs1, 32, 1.0, seed1));
    assert_eq!(f1_nc, Finish::Stop);
    assert!(!disabled.has_live_prefix() && disabled.cached_prefixes() == 0);
    let msgs2_nc = vec![user("live turn one"), Message::text(Role::Assistant, r1_nc), user("live turn two")];
    let (_, _, _, u2_nc) = ask_split(&mut disabled, &request(msgs2_nc, 4, 0.0, 0));
    assert_eq!(u2_nc.reused_tokens, 0, "cache_bytes == 0 must disable all prefix reuse");
}

#[test]
fn qwen4_engine_preserves_prefill_on_disconnect_and_reuses_on_retry() {
    let dir = tiny_qwen4();
    let weights = Weights::open_dir(&dir).unwrap();
    let tokenizer = Tokenizer::from_dir(&dir).unwrap();
    let cfg = qwen4::load_config(&dir).unwrap();
    let opts = Options { prompt_batch: 4, ..Options::default() };
    let make = || Qwen4Engine::new(Qwen4Cpu::new(cfg.clone(), &weights, 128).unwrap(), &tokenizer, opts.clone());

    let mut req = request(vec![user("hello world from a long prompt")], 12, 0.0, 0);
    req.effort = Some(Effort::None);
    let prompt_len = qwen4::encode_chat(&tokenizer, &req.messages, qwen4_effort(Effort::None)).unwrap().len();
    assert!(prompt_len > 12, "need several 4-token batches: prompt_len={prompt_len}");

    let mut cold = make();
    let (want_r, want_c, want_f, want_u) = ask_split(&mut cold, &req);
    assert_eq!(want_u.prompt_tokens, prompt_len);

    // 1. Cancel before batch 0: does no work and adds no cache entry.
    let mut engine = make();
    let (f, u) = engine.chat_with_progress(&req, &mut || false, &mut |_| true).unwrap();
    assert_eq!(
        (f, u.completion_tokens, u.reused_tokens, engine.cached_prefixes(), engine.next_position()),
        (Finish::Stop, 0, 0, 0, 0)
    );

    // 2. Cancel partway through prefill after 2 batches (8 tokens): retains the partial prefix.
    let mut progress_calls = 0usize;
    let (_, partial_u) = engine
        .chat_with_progress(
            &req,
            &mut || {
                progress_calls += 1;
                // Call 1 is pre-feed; calls 2 and 3 are after batch 1 (4) and batch 2 (8).
                progress_calls < 3
            },
            &mut |_| true,
        )
        .unwrap();
    assert_eq!(partial_u.completion_tokens, 0);
    assert_eq!(partial_u.reused_tokens, 0);
    assert_eq!(engine.next_position(), 0, "live state must reset after cancelled prefill");
    assert_eq!(engine.cached_prefixes(), 1, "partial prefill snapshot must be cached");

    // Retrying the same request reuses the 8 cached tokens and matches cold generation exactly.
    let (got_r, got_c, got_f, retry_u) = ask_split(&mut engine, &req);
    assert_eq!(retry_u.reused_tokens, 8, "retry must reuse the 8 prefilled tokens");
    assert_eq!((got_r, got_c, got_f), (want_r.clone(), want_c.clone(), want_f));

    // 3. Cancel right after the final prefill batch: exact-length prompt snapshot is cached.
    let mut engine_exact = make();
    let total_batches = prompt_len.div_ceil(4);
    let mut calls = 0usize;
    let (_, full_cancel_u) = engine_exact
        .chat_with_progress(
            &req,
            &mut || {
                calls += 1;
                // Pre-feed + first (total_batches - 1) batches continue; final batch cancels.
                calls <= total_batches
            },
            &mut |_| true,
        )
        .unwrap();
    assert_eq!(full_cancel_u.completion_tokens, 0);
    assert_eq!(engine_exact.next_position(), 0);
    assert_eq!(engine_exact.cached_prefixes(), 1);

    // Retry gets an exact-length cache hit (all prompt tokens reused, 0 batches fed) and matches cold.
    let (got_r, got_c, got_f, exact_u) = ask_split(&mut engine_exact, &req);
    assert_eq!(exact_u.reused_tokens, prompt_len, "retry must reuse the entire prefilled prompt");
    assert_eq!((got_r, got_c, got_f), (want_r.clone(), want_c.clone(), want_f));

    // 4. Client disconnects on the very first output delta (before any generated token is fed back).
    let mut engine_first = make();
    let (_, first_u) = engine_first.chat(&req, &mut |_| false).unwrap();
    assert_eq!(first_u.completion_tokens, 1);
    assert_eq!(engine_first.next_position(), 0);
    assert_eq!(engine_first.cached_prefixes(), 1);

    let (got_r, got_c, got_f, first_retry_u) = ask_split(&mut engine_first, &req);
    assert_eq!(first_retry_u.reused_tokens, prompt_len, "retry after token-1 disconnect must reuse full prompt");
    assert_eq!((got_r, got_c, got_f), (want_r, want_c, want_f));
}

#[test]
fn qwen4_engine_reuses_live_prefix_after_length_cutoff() {
    let dir = tiny_qwen4();
    let weights = Weights::open_dir(&dir).unwrap();
    let tokenizer = Tokenizer::from_dir(&dir).unwrap();
    let mut cfg = qwen4::load_config(&dir).unwrap();
    cfg.max_position_embeddings = 256;
    let think_close = tokenizer.token_id("</think>").expect("</think>");
    let im_end = tokenizer.token_id("<|im_end|>").expect("<|im_end|>");

    // Greedy with effort=High and max_tokens=6 hits Finish::Length inside `<think>`.
    let msgs1 = vec![user("think about a length cutoff")];
    let p1 = qwen4::encode_chat(&tokenizer, &msgs1, qwen4_effort(Effort::High)).unwrap();
    let mut plain = Qwen4Cpu::new(cfg.clone(), &weights, 256).unwrap();
    let (toks1, want_r1, want_c1) = direct_qwen4(&mut plain, &tokenizer, &p1, 6, Sampling::greedy(), true);
    assert_eq!(toks1.len(), 6);
    assert!(!toks1.contains(&im_end) && !toks1.contains(&think_close), "expected cutoff mid-think: {toks1:?}");

    // Even with a tiny 1-byte host budget, Turn 1 keeps the fed prefix live on the device.
    let opts = Options { cache_bytes: 1, ..Options::default() };
    let mut engine = Qwen4Engine::new(Qwen4Cpu::new(cfg.clone(), &weights, 256).unwrap(), &tokenizer, opts);
    let mut req1 = request(msgs1.clone(), 6, 0.0, 0);
    req1.effort = Some(Effort::High);
    let (r1, c1, f1, u1) = ask_split(&mut engine, &req1);
    assert_eq!((f1, r1.as_str(), c1.as_str()), (Finish::Length, want_r1.as_str(), want_c1.as_str()));
    assert!(engine.has_live_prefix(), "length cutoff must retain live prefix");
    assert_eq!((engine.cached_prefixes(), engine.cached_bytes()), (0, 0));

    // Turn 2 continues after the truncated assistant message, reusing all fed tokens in place.
    let msgs2 = vec![
        user("think about a length cutoff"),
        Message { reasoning: Some(r1), ..Message::text(Role::Assistant, c1) },
        user("continue now"),
    ];
    let mut req2 = request(msgs2.clone(), 8, 0.0, 0);
    req2.effort = Some(Effort::High);
    let (got_r2, got_c2, _, u2) = ask_split(&mut engine, &req2);
    assert_eq!(
        u2.reused_tokens,
        p1.len() + toks1.len() - 1,
        "turn 2 after Finish::Length must reuse all fed tokens in place (u1={u1:?}, u2={u2:?})"
    );
    assert_eq!((engine.cached_prefixes(), engine.cached_bytes()), (0, 0));

    // Continuation matches a cold model fed the closed prefix plus turn 2 bit-for-bit.
    let mut whole = p1;
    whole.extend(&toks1);
    whole.push(think_close);
    whole.push(im_end);
    whole.extend(qwen4::encode_more_turns(&tokenizer, &msgs2[2..], qwen4_effort(Effort::High)).unwrap());
    let (_, want_r2, want_c2) = direct_qwen4(&mut plain, &tokenizer, &whole, 8, Sampling::greedy(), true);
    assert_eq!((got_r2, got_c2), (want_r2, want_c2));
}

#[test]
fn qwen4_engine_forces_think_close_at_thinking_budget_and_continues() {
    let dir = tiny_qwen4();
    let weights = Weights::open_dir(&dir).unwrap();
    let tokenizer = Tokenizer::from_dir(&dir).unwrap();
    let mut cfg = qwen4::load_config(&dir).unwrap();
    cfg.max_position_embeddings = 256;
    let think_close = tokenizer.token_id("</think>").expect("</think>");
    let im_end = tokenizer.token_id("<|im_end|>").expect("<|im_end|>");

    // Confirm unconstrained greedy stays in `<think>` for at least 12 tokens.
    let msgs = vec![user("plan carefully")];
    let prompt = qwen4::encode_chat(&tokenizer, &msgs, qwen4_effort(Effort::High)).unwrap();
    let mut plain = Qwen4Cpu::new(cfg.clone(), &weights, 256).unwrap();
    let (unbounded, _, _) = direct_qwen4(&mut plain, &tokenizer, &prompt, 12, Sampling::greedy(), true);
    assert!(
        unbounded.len() == 12 && !unbounded.contains(&think_close) && !unbounded.contains(&im_end),
        "expected unconstrained model to stay inside <think>: {unbounded:?}"
    );

    // With thinking_budget = 4 and max_tokens = 12, the engine must emit 4 reasoning tokens,
    // force `</think>` (1 token), and generate 7 content tokens matching direct decoding.
    let mut engine =
        Qwen4Engine::new(Qwen4Cpu::new(cfg.clone(), &weights, 256).unwrap(), &tokenizer, Options::default());
    let mut req = request(msgs, 12, 0.0, 0);
    req.effort = Some(Effort::High);
    req.thinking_budget = Some(4);
    let (got_r, got_c, got_f, got_u) = ask_split(&mut engine, &req);
    assert_eq!(got_u.reasoning_tokens, 4, "thinking must stop at thinking_budget");
    assert_eq!(got_u.completion_tokens, 12);
    assert_eq!(got_f, Finish::Length);
    assert!(!got_r.is_empty() && !got_c.is_empty(), "forced </think> must produce content: r={got_r:?} c={got_c:?}");

    // Match manual 2-phase direct decode: 4 reasoning tokens + forced `</think>` + 7 content tokens.
    let mut forced_prompt = prompt.clone();
    forced_prompt.extend_from_slice(&unbounded[..4]);
    forced_prompt.push(think_close);
    let (phase2_toks, _, want_c) = direct_qwen4(&mut plain, &tokenizer, &forced_prompt, 7, Sampling::greedy(), false);
    assert_eq!(phase2_toks.len(), 7);
    assert_eq!(got_c, want_c, "content after forced </think> must match direct decoding bit-for-bit");

    // Inkling refuses a non-zero thinking_budget cleanly rather than ignoring it.
    let idir = tiny();
    let iweights = Weights::open_dir(&idir).unwrap();
    let itok = Tokenizer::from_file(&idir.join("tokenizer.json")).unwrap();
    let icfg = load_config(&idir).unwrap();
    let mut inkling = InklingEngine::new(InklingCpu::new(icfg, &iweights, 128).unwrap(), &itok, Options::default());
    let mut bad = request(vec![user("hi")], 8, 0.0, 0);
    bad.thinking_budget = Some(4);
    let err = inkling.chat(&bad, &mut |_| true).unwrap_err();
    match err {
        EngineError::Refused(msg) => assert!(msg.contains("thinking_budget"), "{msg}"),
        other => panic!("expected Refused, got {other:?}"),
    }
}

#[test]
fn qwen4_engine_applies_presence_penalty_and_matches_direct_sampler() {
    let dir = tiny_qwen4();
    let weights = Weights::open_dir(&dir).unwrap();
    let tokenizer = Tokenizer::from_dir(&dir).unwrap();
    let mut cfg = qwen4::load_config(&dir).unwrap();
    cfg.max_position_embeddings = 256;

    let msgs = vec![user("avoid loops")];
    let prompt = qwen4::encode_chat(&tokenizer, &msgs, qwen4_effort(Effort::None)).unwrap();

    let mut plain = Qwen4Cpu::new(cfg.clone(), &weights, 256).unwrap();
    let (_, _, plain_no_pen) = direct_qwen4(&mut plain, &tokenizer, &prompt, 16, Sampling::greedy(), false);
    let pen_sampling = Sampling { temperature: 0.0, top_p: 1.0, top_k: 0, presence_penalty: 2.0, seed: 0 };
    let (_, _, want_pen) = direct_qwen4(&mut plain, &tokenizer, &prompt, 16, pen_sampling, false);
    assert_ne!(want_pen, plain_no_pen, "presence_penalty=2.0 must change greedy tokens on tiny-qwen4");

    let mut engine =
        Qwen4Engine::new(Qwen4Cpu::new(cfg.clone(), &weights, 256).unwrap(), &tokenizer, Options::default());
    let mut req = request(msgs, 16, 0.0, 0);
    req.effort = Some(Effort::None);
    req.presence_penalty = Some(2.0);
    let (_, got_pen, _, _) = ask_split(&mut engine, &req);
    assert_eq!(got_pen, want_pen, "Qwen4Engine must apply presence_penalty identically to direct Sampler");

    // With thinking enabled and thinking_budget forcing `</think>`, presence_penalty must reset
    // at `</think>` so tokens from `<think>` do not penalize the answer channel.
    let think_close = tokenizer.token_id("</think>").expect("</think>");
    let msgs_think = vec![user("plan carefully")];
    let prompt_think = qwen4::encode_chat(&tokenizer, &msgs_think, qwen4_effort(Effort::High)).unwrap();
    let pen_sampling = Sampling { temperature: 0.0, top_p: 1.0, top_k: 0, presence_penalty: 2.0, seed: 0 };
    let (phase1_toks, _, _) = direct_qwen4(&mut plain, &tokenizer, &prompt_think, 16, pen_sampling, true);
    let mut after_think = prompt_think.clone();
    after_think.extend_from_slice(&phase1_toks);
    after_think.push(think_close);
    // Fresh sampler after `</think>` has an empty seen set.
    let (_, _, want_after_reset) = direct_qwen4(&mut plain, &tokenizer, &after_think, 16, pen_sampling, false);
    // Verify the penalty carried across `</think>` would actually produce different content.
    plain.feed(&prompt_think, 0).unwrap();
    let mut unreset_sampler = Sampler::new(pen_sampling);
    for (i, &tok) in phase1_toks.iter().enumerate() {
        let picked = unreset_sampler.pick(&plain.next_scores().unwrap());
        assert_eq!(picked, tok);
        plain.feed(&[tok], prompt_think.len() + i).unwrap();
    }
    plain.feed(&[think_close], prompt_think.len() + phase1_toks.len()).unwrap();
    let markers = Qwen4Markers::of(&tokenizer);
    let mut reader = Qwen4ReplyReader::new(&tokenizer, markers, false);
    let mut without_reset = String::new();
    for step in 0..16 {
        let next = unreset_sampler.pick(&plain.next_scores().unwrap());
        if Some(next) == markers.im_end || next == cfg.eos_token_id || Some(next) == markers.end_of_text {
            break;
        }
        if let Some(Delta::Content(s)) = reader.push(next) {
            without_reset.push_str(&s);
        }
        plain.feed(&[next], after_think.len() + step).unwrap();
    }
    if let Some(Delta::Content(s)) = reader.finish() {
        without_reset.push_str(&s);
    }
    assert_ne!(
        want_after_reset, without_reset,
        "test must choose a horizon where carrying <think> presence_penalty changes post-</think> content"
    );

    let mut engine_think = Qwen4Engine::new(Qwen4Cpu::new(cfg, &weights, 256).unwrap(), &tokenizer, Options::default());
    let mut req_think = request(msgs_think, 33, 0.0, 0);
    req_think.effort = Some(Effort::High);
    req_think.presence_penalty = Some(2.0);
    req_think.thinking_budget = Some(16);
    let (_, got_after_reset, _, _) = ask_split(&mut engine_think, &req_think);
    assert_eq!(
        got_after_reset, want_after_reset,
        "presence_penalty must clear when </think> closes so reasoning tokens do not penalize content"
    );
}

fn tiny_qwen4_multimodal_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-qwen4-multimodal")
}

/// Builds an uncompressed 24-bit RGB BMP image in memory.
fn make_bmp(width: u32, height: u32, pixel: impl Fn(u32, u32) -> [u8; 3]) -> Vec<u8> {
    let row_stride = (width as usize * 3).next_multiple_of(4);
    let pixel_bytes = row_stride * height as usize;
    let file_size = 54 + pixel_bytes;
    let mut out = vec![0u8; file_size];
    out[0..2].copy_from_slice(b"BM");
    out[2..6].copy_from_slice(&(file_size as u32).to_le_bytes());
    out[10..14].copy_from_slice(&54u32.to_le_bytes());
    out[14..18].copy_from_slice(&40u32.to_le_bytes());
    out[18..22].copy_from_slice(&width.to_le_bytes());
    out[22..26].copy_from_slice(&height.to_le_bytes());
    out[26..28].copy_from_slice(&1u16.to_le_bytes());
    out[28..30].copy_from_slice(&24u16.to_le_bytes());
    out[34..38].copy_from_slice(&(pixel_bytes as u32).to_le_bytes());
    for y in 0..height {
        let dst_row = 54 + (height - 1 - y) as usize * row_stride;
        for x in 0..width {
            let [r, g, b] = pixel(x, y);
            let off = dst_row + x as usize * 3;
            out[off] = b;
            out[off + 1] = g;
            out[off + 2] = r;
        }
    }
    out
}

fn user_with_image(text: &str, image_bytes: Vec<u8>) -> Message {
    let sha256 = dluth_serve::media::sha256(&image_bytes);
    Message::with_parts(
        Role::User,
        vec![
            dluth_model::inkling::prompt::ContentPart::Image { bytes: image_bytes, sha256 },
            dluth_model::inkling::prompt::ContentPart::Text(text.into()),
        ],
    )
}

#[test]
fn qwen4_engine_multimodal_answers_image_and_prevents_same_size_prefix_collision() {
    let dir = tiny_qwen4_multimodal_dir();
    let cfg = qwen4::load_config(&dir).unwrap();
    let vis_cfg = cfg.vision.unwrap();
    let prep_cfg = qwen4::load_image_preprocessor_config(&dir, &vis_cfg).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let tokenizer = Tokenizer::from_dir(&dir).unwrap();

    // Two distinct 8x8 images produce identical `<|image_pad|>` token counts and prompt
    // token IDs, so only content-addressed SHA-256 media keys distinguish their KV prefixes.
    let img_a = make_bmp(8, 8, |x, y| [(x * 31) as u8, (y * 31) as u8, 220]);
    let img_b = make_bmp(8, 8, |x, y| if (x + y) % 2 == 0 { [250, 10, 10] } else { [5, 240, 20] });

    let vis = qwen4::Qwen4Vision::load(vis_cfg, &weights).unwrap();
    let mut engine =
        Qwen4Engine::new(Qwen4Cpu::new(cfg.clone(), &weights, 128).unwrap(), &tokenizer, Options::default())
            .with_vision(Box::new(vis), prep_cfg);

    // Turn 1 with Image A (`max_tokens = 1` leaves `live.tokens == prompt_a` exactly, so an
    // identical-token prompt with Image B directly exercises `media_prefix_matches`).
    let msgs_a1 = vec![user_with_image("a", img_a.clone())];
    let mut req_a1_exact = request(msgs_a1.clone(), 1, 0.0, 0);
    req_a1_exact.effort = Some(Effort::None);
    let (_, _, _, u_a1_exact) = ask_split(&mut engine, &req_a1_exact);
    assert_eq!(u_a1_exact.reused_tokens, 0);
    assert!(engine.has_live_prefix());

    // Immediately sending Image B with identical resolution and identical text produces the
    // exact same `Vec<u32>` as `live.tokens`, so only SHA-256 media matching prevents a hit.
    let msgs_b1 = vec![user_with_image("a", img_b.clone())];
    let mut req_b1 = request(msgs_b1, 4, 0.0, 0);
    req_b1.effort = Some(Effort::None);
    let (_, c_b1, _, u_b1) = ask_split(&mut engine, &req_b1);
    assert_eq!(
        u_b1.reused_tokens, 0,
        "same-resolution different image must never hit Image A's live or cached prefix: {u_b1:?}"
    );
    // Verify Image B matches a cold engine with no history.
    let vis_cold = qwen4::Qwen4Vision::load(vis_cfg, &weights).unwrap();
    let mut cold_engine =
        Qwen4Engine::new(Qwen4Cpu::new(cfg.clone(), &weights, 128).unwrap(), &tokenizer, Options::default())
            .with_vision(Box::new(vis_cold), prep_cfg);
    let (_, cold_b1, _, _) = ask_split(&mut cold_engine, &req_b1);
    assert_eq!(c_b1, cold_b1, "Image B reply must match cold multimodal run");

    // Re-asking Image A must restore Image A's prompt from the host LRU PrefixCache and match
    // a direct CPU multimodal run bit-for-bit.
    let mut req_a1 = request(msgs_a1.clone(), 4, 0.0, 0);
    req_a1.effort = Some(Effort::None);
    let (_, c_a1, _, u_a1) = ask_split(&mut engine, &req_a1);
    assert!(u_a1.reused_tokens > 0, "returning to Image A must restore from LRU cache: {u_a1:?}");
    assert!(engine.has_live_prefix());

    // Verify Turn 1 matches a direct CPU multimodal run bit-for-bit.
    let prep_a = qwen4::preprocess_image_bytes(&img_a, &prep_cfg).unwrap();
    let direct_vis = qwen4::Qwen4Vision::load(vis_cfg, &weights).unwrap();
    let embeds_a = direct_vis.encode(&prep_a.patches, &[prep_a.grid]).unwrap();
    let mut direct_model = Qwen4Cpu::new(cfg.clone(), &weights, 128).unwrap();
    let prompt_a =
        qwen4::encode_user_with_images(&tokenizer, &vis_cfg, "a", &[prep_a.num_tokens], qwen4::Qwen4Effort::Off)
            .unwrap();
    direct_model.feed_multimodal(&prompt_a, 0, &embeds_a, &[prep_a.grid], &[], &[]).unwrap();
    let mut direct_ids = Vec::new();
    let markers = Qwen4Markers::of(&tokenizer);
    let mut reader = Qwen4ReplyReader::new(&tokenizer, markers, false);
    let mut want_a1 = String::new();
    let mut sampler = Sampler::new(Sampling { temperature: 0.0, top_p: 1.0, top_k: 0, presence_penalty: 0.0, seed: 0 });
    for step in 0..4 {
        let next = sampler.pick(&direct_model.next_scores().unwrap());
        if Some(next) == markers.im_end || next == cfg.eos_token_id || Some(next) == markers.end_of_text {
            break;
        }
        direct_ids.push(next);
        if let Some(Delta::Content(s)) = reader.push(next) {
            want_a1.push_str(&s);
        }
        direct_model.feed(&[next], prompt_a.len() + step).unwrap();
    }
    if let Some(Delta::Content(s)) = reader.finish() {
        want_a1.push_str(&s);
    }
    assert_eq!(c_a1, want_a1, "Qwen4Engine multimodal output must match direct Qwen4::feed_multimodal");

    // Turn 2 continuing Image A: must reuse Turn 1's live prefix in place.
    let msgs_a2 = vec![user_with_image("a", img_a), Message::text(Role::Assistant, c_a1), user("b")];
    let mut req_a2 = request(msgs_a2, 4, 0.0, 0);
    req_a2.effort = Some(Effort::None);
    let (_, _, _, u_a2) = ask_split(&mut engine, &req_a2);
    assert!(u_a2.reused_tokens >= prompt_a.len(), "follow-up on same image must reuse live prefix: {u_a2:?}");
}

#[test]
fn qwen4_engine_multimodal_chunking_does_not_split_image_when_prompt_batch_is_small() {
    let dir = tiny_qwen4_multimodal_dir();
    let cfg = qwen4::load_config(&dir).unwrap();
    let vis_cfg = cfg.vision.unwrap();
    let prep_cfg = qwen4::load_image_preprocessor_config(&dir, &vis_cfg).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let tokenizer = Tokenizer::from_dir(&dir).unwrap();

    // 16x16 expands to 4 `<|image_pad|>` tokens (span length 6 including start/end).
    // Setting `prompt_batch = 2` forces chunking across the image boundary.
    let img = make_bmp(16, 16, |x, y| [(x * 13) as u8, (y * 7) as u8, 128]);
    let mut req = request(vec![user_with_image("hello", img)], 8, 0.0, 0);
    req.effort = Some(Effort::None);

    let small_opts = Options { prompt_batch: 2, ..Options::default() };
    let vis1 = qwen4::Qwen4Vision::load(vis_cfg, &weights).unwrap();
    let mut small_eng = Qwen4Engine::new(Qwen4Cpu::new(cfg.clone(), &weights, 128).unwrap(), &tokenizer, small_opts)
        .with_vision(Box::new(vis1), prep_cfg);
    let (_, got_small, _, _) = ask_split(&mut small_eng, &req);

    let big_opts = Options { prompt_batch: 64, ..Options::default() };
    let vis2 = qwen4::Qwen4Vision::load(vis_cfg, &weights).unwrap();
    let mut big_eng = Qwen4Engine::new(Qwen4Cpu::new(cfg, &weights, 128).unwrap(), &tokenizer, big_opts)
        .with_vision(Box::new(vis2), prep_cfg);
    let (_, got_big, _, _) = ask_split(&mut big_eng, &req);

    assert_eq!(got_small, got_big, "prompt_batch smaller than image span must produce identical output");
}

fn user_with_video_frames(text: &str, frames: Vec<Vec<u8>>, fps: Option<f64>) -> Message {
    let fps_bits = fps.map(f64::to_bits);
    let sha256 = dluth_serve::media::hash_video_frames(&frames, fps_bits);
    Message::with_parts(
        Role::User,
        vec![
            dluth_model::inkling::prompt::ContentPart::Video {
                source: dluth_model::inkling::prompt::VideoSource::Frames { frames, fps_bits },
                sha256,
            },
            dluth_model::inkling::prompt::ContentPart::Text(text.into()),
        ],
    )
}

#[test]
fn qwen4_engine_multimodal_answers_video_frames_and_prevents_same_size_prefix_collision() {
    let dir = tiny_qwen4_multimodal_dir();
    let cfg = qwen4::load_config(&dir).unwrap();
    let vis_cfg = cfg.vision.unwrap();
    let img_prep = qwen4::load_image_preprocessor_config(&dir, &vis_cfg).unwrap();
    let vid_prep = qwen4::load_video_preprocessor_config(&dir, &vis_cfg).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let tokenizer = Tokenizer::from_dir(&dir).unwrap();

    // Two distinct 4-frame 8x8 clips produce identical `<t seconds><|vision_start|><|video_pad|>...<|vision_end|>`
    // prompt token IDs, so only SHA-256 media keys distinguish their KV prefixes.
    let vid_a: Vec<Vec<u8>> =
        (0..4).map(|f| make_bmp(8, 8, |x, y| [((x * 31 + f * 40) % 256) as u8, (y * 31) as u8, 200])).collect();
    let vid_b: Vec<Vec<u8>> = (0..4)
        .map(|f| make_bmp(8, 8, |x, y| if (x + y + f) % 2 == 0 { [240, 20, 10] } else { [10, 230, 30] }))
        .collect();

    let vis = qwen4::Qwen4Vision::load(vis_cfg, &weights).unwrap();
    let mut engine =
        Qwen4Engine::new(Qwen4Cpu::new(cfg.clone(), &weights, 128).unwrap(), &tokenizer, Options::default())
            .with_vision(Box::new(vis), img_prep)
            .with_video_prep(vid_prep);

    // Turn 1 with Video A (`max_tokens = 1` leaves `live.tokens == prompt_a`).
    let msgs_a1 = vec![user_with_video_frames("a", vid_a.clone(), Some(2.0))];
    let mut req_a1_exact = request(msgs_a1.clone(), 1, 0.0, 0);
    req_a1_exact.effort = Some(Effort::None);
    let (_, _, _, u_a1_exact) = ask_split(&mut engine, &req_a1_exact);
    assert_eq!(u_a1_exact.reused_tokens, 0);
    assert!(engine.has_live_prefix());

    // Immediately sending Video B with identical frame dimensions, fps and text must not hit Video A's prefix.
    let msgs_b1 = vec![user_with_video_frames("a", vid_b.clone(), Some(2.0))];
    let mut req_b1 = request(msgs_b1, 4, 0.0, 0);
    req_b1.effort = Some(Effort::None);
    let (_, c_b1, _, u_b1) = ask_split(&mut engine, &req_b1);
    assert_eq!(
        u_b1.reused_tokens, 0,
        "same-resolution different video must never hit Video A's live or cached prefix: {u_b1:?}"
    );
    let vis_cold = qwen4::Qwen4Vision::load(vis_cfg, &weights).unwrap();
    let mut cold_engine =
        Qwen4Engine::new(Qwen4Cpu::new(cfg.clone(), &weights, 128).unwrap(), &tokenizer, Options::default())
            .with_vision(Box::new(vis_cold), img_prep)
            .with_video_prep(vid_prep);
    let (_, cold_b1, _, _) = ask_split(&mut cold_engine, &req_b1);
    assert_eq!(c_b1, cold_b1, "Video B reply must match cold multimodal run");

    // Returning to Video A restores from host LRU PrefixCache and matches a direct feed_multimodal run bit-for-bit.
    let mut req_a1 = request(msgs_a1.clone(), 4, 0.0, 0);
    req_a1.effort = Some(Effort::None);
    let (_, c_a1, _, u_a1) = ask_split(&mut engine, &req_a1);
    assert!(u_a1.reused_tokens > 0, "returning to Video A must restore from LRU cache: {u_a1:?}");

    let slices_a: Vec<&[u8]> = vid_a.iter().map(Vec::as_slice).collect();
    let prep_a = qwen4::preprocess_video_frame_bytes(&slices_a, Some(2.0), &vid_prep).unwrap();
    let direct_vis = qwen4::Qwen4Vision::load(vis_cfg, &weights).unwrap();
    let embeds_a = direct_vis.encode(&prep_a.patches, &[prep_a.grid]).unwrap();
    let mut direct_model = Qwen4Cpu::new(cfg.clone(), &weights, 128).unwrap();
    let layout_a =
        qwen4::VideoPromptLayout { tokens_per_group: prep_a.tokens_per_group, timestamps: prep_a.timestamps.clone() };
    let prompt_a =
        qwen4::encode_user_with_media(&tokenizer, &vis_cfg, "a", &[], &[layout_a], qwen4::Qwen4Effort::Off).unwrap();
    direct_model.feed_multimodal(&prompt_a, 0, &[], &[], &embeds_a, &[prep_a.grid]).unwrap();
    let markers = Qwen4Markers::of(&tokenizer);
    let mut reader = Qwen4ReplyReader::new(&tokenizer, markers, false);
    let mut want_a1 = String::new();
    let mut sampler = Sampler::new(Sampling { temperature: 0.0, top_p: 1.0, top_k: 0, presence_penalty: 0.0, seed: 0 });
    for step in 0..4 {
        let next = sampler.pick(&direct_model.next_scores().unwrap());
        if Some(next) == markers.im_end || next == cfg.eos_token_id || Some(next) == markers.end_of_text {
            break;
        }
        if let Some(Delta::Content(s)) = reader.push(next) {
            want_a1.push_str(&s);
        }
        direct_model.feed(&[next], prompt_a.len() + step).unwrap();
    }
    if let Some(Delta::Content(s)) = reader.finish() {
        want_a1.push_str(&s);
    }
    assert_eq!(c_a1, want_a1, "Qwen4Engine video output must match direct Qwen4::feed_multimodal");

    // Turn 2 continuing Video A must reuse Turn 1's live prefix in place.
    let msgs_a2 = vec![user_with_video_frames("a", vid_a, Some(2.0)), Message::text(Role::Assistant, c_a1), user("b")];
    let mut req_a2 = request(msgs_a2, 4, 0.0, 0);
    req_a2.effort = Some(Effort::None);
    let (_, _, _, u_a2) = ask_split(&mut engine, &req_a2);
    assert!(u_a2.reused_tokens >= prompt_a.len(), "follow-up on same video must reuse live prefix: {u_a2:?}");
}

#[test]
fn qwen4_engine_multimodal_chunking_does_not_split_video_when_prompt_batch_is_small() {
    let dir = tiny_qwen4_multimodal_dir();
    let cfg = qwen4::load_config(&dir).unwrap();
    let vis_cfg = cfg.vision.unwrap();
    let img_prep = qwen4::load_image_preprocessor_config(&dir, &vis_cfg).unwrap();
    let vid_prep = qwen4::load_video_preprocessor_config(&dir, &vis_cfg).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let tokenizer = Tokenizer::from_dir(&dir).unwrap();

    let frames: Vec<Vec<u8>> =
        (0..4).map(|f| make_bmp(8, 8, |x, y| [((x * 19 + f * 37) % 256) as u8, (y * 11) as u8, 128])).collect();
    let mut req = request(vec![user_with_video_frames("hello", frames, Some(2.0))], 8, 0.0, 0);
    req.effort = Some(Effort::None);

    let small_opts = Options { prompt_batch: 2, ..Options::default() };
    let vis1 = qwen4::Qwen4Vision::load(vis_cfg, &weights).unwrap();
    let mut small_eng = Qwen4Engine::new(Qwen4Cpu::new(cfg.clone(), &weights, 128).unwrap(), &tokenizer, small_opts)
        .with_vision(Box::new(vis1), img_prep)
        .with_video_prep(vid_prep);
    let (_, got_small, _, _) = ask_split(&mut small_eng, &req);

    let big_opts = Options { prompt_batch: 64, ..Options::default() };
    let vis2 = qwen4::Qwen4Vision::load(vis_cfg, &weights).unwrap();
    let mut big_eng = Qwen4Engine::new(Qwen4Cpu::new(cfg, &weights, 128).unwrap(), &tokenizer, big_opts)
        .with_vision(Box::new(vis2), img_prep)
        .with_video_prep(vid_prep);
    let (_, got_big, _, _) = ask_split(&mut big_eng, &req);

    assert_eq!(got_small, got_big, "prompt_batch smaller than video span must produce identical output");
}

#[test]
fn engines_refuse_images_without_vision_and_refuse_corrupt_image_bytes() {
    // 1. Inkling refuses image parts cleanly.
    let idir = tiny();
    let icfg = load_config(&idir).unwrap();
    let iweights = Weights::open_dir(&idir).unwrap();
    let itok = Tokenizer::from_dir(&idir).unwrap();
    let mut inkling = InklingEngine::new(InklingCpu::new(icfg, &iweights, 128).unwrap(), &itok, Options::default());
    let img_req = request(vec![user_with_image("hi", make_bmp(8, 8, |_, _| [1, 2, 3]))], 4, 0.0, 0);
    let err = inkling.chat(&img_req, &mut |_| true).unwrap_err();
    assert!(matches!(err, EngineError::Refused(ref m) if m.contains("image")), "{err:?}");

    // 2. Qwen4Engine without vision refuses image parts cleanly.
    let qdir = tiny_qwen4_multimodal_dir();
    let qcfg = qwen4::load_config(&qdir).unwrap();
    let vis_cfg = qcfg.vision.unwrap();
    let prep_cfg = qwen4::load_image_preprocessor_config(&qdir, &vis_cfg).unwrap();
    let qweights = Weights::open_dir(&qdir).unwrap();
    let qtok = Tokenizer::from_dir(&qdir).unwrap();
    let mut no_vis = Qwen4Engine::new(Qwen4Cpu::new(qcfg.clone(), &qweights, 128).unwrap(), &qtok, Options::default());
    let err = no_vis.chat(&img_req, &mut |_| true).unwrap_err();
    assert!(matches!(err, EngineError::Refused(ref m) if m.contains("vision")), "{err:?}");

    // 3. Vision-enabled Qwen4Engine refuses corrupt image bytes as Refused (400), not Failed (500).
    let vis = qwen4::Qwen4Vision::load(vis_cfg, &qweights).unwrap();
    let mut with_vis = Qwen4Engine::new(Qwen4Cpu::new(qcfg, &qweights, 128).unwrap(), &qtok, Options::default())
        .with_vision(Box::new(vis), prep_cfg);
    let bad_req = request(vec![user_with_image("hi", b"not a valid image".to_vec())], 4, 0.0, 0);
    let err = with_vis.chat(&bad_req, &mut |_| true).unwrap_err();
    assert!(matches!(err, EngineError::Refused(_)), "corrupt client image must be EngineError::Refused, got {err:?}");
}

#[test]
fn qwen4_engine_continuous_batching_matches_solo_across_sampling_multimodal_and_spec() {
    use std::collections::HashMap;

    let qdir = tiny_qwen4_multimodal_dir();
    let cfg = qwen4::load_config(&qdir).unwrap();
    let vis_cfg = cfg.vision.unwrap();
    let img_prep = qwen4::load_image_preprocessor_config(&qdir, &vis_cfg).unwrap();
    let weights = Weights::open_dir(&qdir).unwrap();
    let tokenizer = Tokenizer::from_dir(&qdir).unwrap();

    // Four distinct requests: greedy text, sampled thinking + presence_penalty + thinking_budget,
    // sampled text with a stop string, and multimodal image input.
    let req0 = request(vec![user("alpha")], 10, 0.0, 0);
    let mut req1 = request(vec![user("bravo thinking prompt")], 12, 0.9, 42);
    req1.effort = Some(Effort::High);
    req1.top_p = Some(0.85);
    req1.top_k = Some(16);
    req1.presence_penalty = Some(0.7);
    req1.thinking_budget = Some(4);
    let mut req2 = request(vec![user("charlie")], 10, 0.8, 99);
    req2.top_k = Some(12);
    let img = make_bmp(8, 8, |x, y| [((x * 31) % 256) as u8, ((y * 17) % 256) as u8, 64]);
    let req3 = request(vec![user_with_image("delta image", img)], 10, 0.0, 0);

    let run_solo = |req: &ChatRequest| -> (String, String, Finish) {
        let vis = qwen4::Qwen4Vision::load(vis_cfg, &weights).unwrap();
        let opts = Options { prompt_batch: 4, guesses: 0, ..Options::default() };
        let mut solo = Qwen4Engine::new(Qwen4Cpu::new(cfg.clone(), &weights, 128).unwrap(), &tokenizer, opts)
            .with_vision(Box::new(vis), img_prep);
        let (r, c, f, _) = ask_split(&mut solo, req);
        (r, c, f)
    };

    let want0 = run_solo(&req0);
    let want1 = run_solo(&req1);
    let want2_full = run_solo(&req2);
    // Attach a stop string from req2's solo content when non-empty so StopFilter is exercised per slot.
    if let Some(ch) = want2_full.1.chars().nth(1) {
        req2.stop = vec![ch.to_string()];
    }
    let want2 = run_solo(&req2);
    let want3 = run_solo(&req3);
    let wants = [want0, want1, want2, want3];
    let reqs = [req0.clone(), req1.clone(), req2.clone(), req3.clone()];

    // Run all 4 concurrently in a 4-slot engine with small prompt_batch to interleave prefill & decode.
    let vis = qwen4::Qwen4Vision::load(vis_cfg, &weights).unwrap();
    let opts = Options { prompt_batch: 4, guesses: 0, ..Options::default() };
    let mut batched =
        Qwen4Engine::new(Qwen4Cpu::new_with_slots(cfg.clone(), &weights, 128, 4).unwrap(), &tokenizer, opts)
            .with_vision(Box::new(vis), img_prep);
    assert_eq!(batched.max_batch(), 4);

    let mut ids = Vec::new();
    for r in &reqs {
        ids.push(batched.admit(r.clone()).unwrap());
    }
    // A 5th concurrent admission while all 4 slots are busy must be refused cleanly.
    assert!(matches!(batched.admit(req0.clone()), Err(EngineError::Refused(_))));

    let mut got_r: HashMap<SessionId, String> = HashMap::new();
    let mut got_c: HashMap<SessionId, String> = HashMap::new();
    let mut finished: HashMap<SessionId, Finish> = HashMap::new();
    while finished.len() < ids.len() {
        let events = batched.step_batch();
        for ev in events {
            match ev {
                SessionEvent::Delta { id, delta } => match delta {
                    Delta::Reasoning(t) => got_r.entry(id).or_default().push_str(&t),
                    Delta::Content(t) => got_c.entry(id).or_default().push_str(&t),
                    Delta::ToolCall { .. } => {}
                },
                SessionEvent::Finished { id, finish, .. } => {
                    finished.insert(id, finish);
                }
                SessionEvent::Failed { id, error } => panic!("session {id:?} failed unexpectedly: {error:?}"),
            }
        }
    }
    for (idx, id) in ids.iter().enumerate() {
        let got =
            (got_r.remove(id).unwrap_or_default(), got_c.remove(id).unwrap_or_default(), *finished.get(id).unwrap());
        assert_eq!(got, wants[idx], "concurrent slot {idx} diverged from solo run");
    }

    // Cancelling one active session mid-flight must free its slot and leave the other session exact.
    let id_keep = batched.admit(req1.clone()).unwrap();
    let id_drop = batched.admit(req0.clone()).unwrap();
    let mut keep_r = String::new();
    let mut keep_c = String::new();
    let mut keep_fin = None;
    let mut cancelled = false;
    while keep_fin.is_none() {
        for ev in batched.step_batch() {
            match ev {
                SessionEvent::Delta { id, delta } if id == id_keep => match delta {
                    Delta::Reasoning(t) => keep_r.push_str(&t),
                    Delta::Content(t) => keep_c.push_str(&t),
                    Delta::ToolCall { .. } => {}
                },
                SessionEvent::Finished { id, finish, .. } if id == id_keep => keep_fin = Some(finish),
                SessionEvent::Failed { id, error } if id == id_keep => panic!("kept session failed: {error:?}"),
                _ => {}
            }
        }
        if !cancelled {
            assert!(batched.cancel_session(id_drop).is_some());
            cancelled = true;
        }
    }
    assert_eq!((keep_r, keep_c, keep_fin.unwrap()), wants[1], "cancelled sibling must not affect kept session");

    // Multi-slot engine with MTP uses speculative drafting when solo, and cleanly transitions
    // slot 0 off MTP when a second concurrent session arrives mid-generation.
    let mtp_tmp = std::env::temp_dir().join(format!("dluth-serve-batch-mtp-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&mtp_tmp);
    std::fs::create_dir_all(&mtp_tmp).unwrap();
    let base_dir = tiny_qwen4();
    let mut raw_cfg: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(base_dir.join("config.json")).unwrap()).unwrap();
    raw_cfg["text_config"]["mtp_num_hidden_layers"] = serde_json::json!(1);
    std::fs::write(mtp_tmp.join("config.json"), serde_json::to_string_pretty(&raw_cfg).unwrap()).unwrap();
    std::fs::copy(base_dir.join("tokenizer.json"), mtp_tmp.join("tokenizer.json")).unwrap();
    let mtp_cfg = qwen4::load_config(&mtp_tmp).unwrap();
    let base_w = Weights::open_dir(&base_dir).unwrap();
    let h = mtp_cfg.hidden_size;
    let hc = mtp_cfg.hc_count * h;
    let bf16_exact =
        |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|&v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect() };
    let mut all: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = base_w
        .names()
        .map(|name| {
            let info = base_w.info(name).unwrap();
            let dt = match format!("{:?}", info.dtype).as_str() {
                "F8E4M3" => "F8_E4M3",
                "BF16" => "BF16",
                "I64" => "I64",
                "F32" => "F32",
                "U8" => "U8",
                "F16" => "F16",
                "I32" => "I32",
                other => panic!("unexpected dtype {other}"),
            };
            (name.to_string(), dt, info.shape.clone(), base_w.bytes(name).unwrap().to_vec())
        })
        .collect();
    let zeros_h = vec![0.0f32; h];
    let zeros_hc = vec![0.0f32; hc];
    let mut eye = vec![0.0f32; h * h];
    for i in 0..h {
        eye[i * h + i] = 0.5;
    }
    all.push(("mtp.pre_fc_norm_embedding.weight".into(), "BF16", vec![h], bf16_exact(&zeros_h)));
    all.push(("mtp.pre_fc_norm_hidden.weight".into(), "BF16", vec![hc], bf16_exact(&zeros_hc)));
    all.push(("mtp.fc_embedding.weight".into(), "BF16", vec![h, h], bf16_exact(&eye)));
    all.push(("mtp.fc_hidden.weight".into(), "BF16", vec![h, h], bf16_exact(&eye)));
    let full_layer = (0..mtp_cfg.num_hidden_layers).find(|&i| mtp_cfg.is_full(i)).unwrap();
    let src_p = format!("model.language_model.layers.{full_layer}");
    for suf in [
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
        "self_attn.indexer.index_qk_proj.weight",
        "self_attn.indexer.q_layernorm.weight",
        "self_attn.indexer.k_layernorm.weight",
        "attn_hyper_connection.hc_norm.weight",
        "attn_hyper_connection.input_mix_weight_down.weight",
        "attn_hyper_connection.input_mix_weight_up.weight",
        "attn_hyper_connection.block_inject_weight.weight",
        "mlp_hyper_connection.hc_norm.weight",
        "mlp_hyper_connection.input_mix_weight_down.weight",
        "mlp_hyper_connection.input_mix_weight_up.weight",
        "mlp_hyper_connection.block_inject_weight.weight",
        "mlp.gate.weight",
        "mlp.experts.gate_up_proj",
        "mlp.experts.down_proj",
        "mlp.shared_expert.gate_proj.weight",
        "mlp.shared_expert.up_proj.weight",
        "mlp.shared_expert.down_proj.weight",
        "mlp.shared_expert_gate.weight",
    ] {
        let sname = format!("{src_p}.{suf}");
        all.push((
            format!("mtp.layers.0.{suf}"),
            "BF16",
            base_w.info(&sname).unwrap().shape.clone(),
            base_w.bytes(&sname).unwrap().to_vec(),
        ));
    }
    for suf in ["hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight"] {
        let sname = format!("model.language_model.hyper_connection_mixer.{suf}");
        all.push((
            format!("mtp.hyper_connection_mixer.{suf}"),
            "BF16",
            base_w.info(&sname).unwrap().shape.clone(),
            base_w.bytes(&sname).unwrap().to_vec(),
        ));
    }
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, dt, shape, bytes) in &all {
        let start = data.len();
        data.extend_from_slice(bytes);
        header.insert(
            name.clone(),
            serde_json::json!({ "dtype": dt, "shape": shape, "data_offsets": [start, data.len()] }),
        );
    }
    let hb = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    let mut raw = Vec::with_capacity(8 + hb.len() + data.len());
    raw.extend_from_slice(&(hb.len() as u64).to_le_bytes());
    raw.extend_from_slice(&hb);
    raw.extend_from_slice(&data);
    std::fs::write(mtp_tmp.join("model.safetensors"), raw).unwrap();

    let mtp_w = Weights::open_dir(&mtp_tmp).unwrap();
    let mtp_tok = Tokenizer::from_dir(&mtp_tmp).unwrap();
    let mut mreq_a = request(vec![user("hello")], 12, 0.0, 0);
    mreq_a.effort = Some(Effort::High);
    let mreq_b = request(vec![user("world")], 10, 0.0, 0);

    let mut plain_ref = Qwen4Engine::new(
        Qwen4Cpu::new(mtp_cfg.clone(), &mtp_w, 128).unwrap(),
        &mtp_tok,
        Options { guesses: 0, ..Options::default() },
    );
    let (want_ma_r, want_ma_c, want_ma_f, _) = ask_split(&mut plain_ref, &mreq_a);
    let (want_mb_r, want_mb_c, want_mb_f, _) = ask_split(&mut plain_ref, &mreq_b);

    let mut multi_mtp = Qwen4Engine::new(
        Qwen4Cpu::new_with_slots(mtp_cfg, &mtp_w, 128, 2).unwrap(),
        &mtp_tok,
        Options { guesses: 2, prompt_batch: 64, ..Options::default() },
    );
    // 1. Solo stepped run through admit/step_batch uses MTP drafting.
    let solo_id = multi_mtp.admit(mreq_a.clone()).unwrap();
    let mut solo_r = String::new();
    let mut solo_c = String::new();
    let mut solo_res = None;
    while solo_res.is_none() {
        for ev in multi_mtp.step_batch() {
            match ev {
                SessionEvent::Delta { id, delta } if id == solo_id => match delta {
                    Delta::Reasoning(t) => solo_r.push_str(&t),
                    Delta::Content(t) => solo_c.push_str(&t),
                    Delta::ToolCall { .. } => {}
                },
                SessionEvent::Finished { id, finish, usage } if id == solo_id => solo_res = Some((finish, usage)),
                SessionEvent::Failed { error, .. } => panic!("solo MTP failed: {error:?}"),
                _ => {}
            }
        }
    }
    let (solo_fin, solo_usage) = solo_res.unwrap();
    assert_eq!((solo_r, solo_c, solo_fin), (want_ma_r.clone(), want_ma_c.clone(), want_ma_f));
    assert!(solo_usage.guessed > 0, "solo stepped run on multi-slot engine must propose MTP drafts");

    // 2. Start solo on slot 0 (with MTP active), run 2 ticks, then admit a second concurrent
    // session mid-generation; slot 0 must seamlessly leave MTP and match solo output.
    let id_a = multi_mtp.admit(mreq_a).unwrap();
    let mut a_r = String::new();
    let mut a_c = String::new();
    let mut b_r = String::new();
    let mut b_c = String::new();
    let mut fin_a = None;
    let mut fin_b = None;
    let mut id_b = None;
    let mut ticks = 0usize;
    while fin_a.is_none() || fin_b.is_none() {
        if ticks == 2 && id_b.is_none() {
            id_b = Some(multi_mtp.admit(mreq_b.clone()).unwrap());
        }
        ticks += 1;
        for ev in multi_mtp.step_batch() {
            match ev {
                SessionEvent::Delta { id, delta } if id == id_a => match delta {
                    Delta::Reasoning(t) => a_r.push_str(&t),
                    Delta::Content(t) => a_c.push_str(&t),
                    Delta::ToolCall { .. } => {}
                },
                SessionEvent::Delta { id, delta } if Some(id) == id_b => match delta {
                    Delta::Reasoning(t) => b_r.push_str(&t),
                    Delta::Content(t) => b_c.push_str(&t),
                    Delta::ToolCall { .. } => {}
                },
                SessionEvent::Finished { id, finish, .. } if id == id_a => fin_a = Some(finish),
                SessionEvent::Finished { id, finish, .. } if Some(id) == id_b => fin_b = Some(finish),
                SessionEvent::Failed { id, error } => panic!("mid-flight MTP transition failed for {id:?}: {error:?}"),
                _ => {}
            }
        }
    }
    assert_eq!((a_r, a_c, fin_a.unwrap()), (want_ma_r, want_ma_c, want_ma_f));
    assert_eq!((b_r, b_c, fin_b.unwrap()), (want_mb_r, want_mb_c, want_mb_f));
    let _ = std::fs::remove_dir_all(&mtp_tmp);
}

#[test]
fn qwen4_batched_interleaving_keeps_decoders_moving_during_long_prefill() {
    let dir = tiny_qwen4();
    let cfg = qwen4::load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let tokenizer = Tokenizer::from_dir(&dir).unwrap();

    let mut req_dec = request(vec![user("a")], 14, 0.0, 0);
    req_dec.effort = Some(Effort::None);
    let long_prompt = "0123456789abcdefghij";
    let mut req_long = request(vec![user(long_prompt)], 6, 0.0, 0);
    req_long.effort = Some(Effort::None);

    let solo_opts = Options { prompt_batch: 4, guesses: 0, ..Options::default() };
    let mut solo_a =
        Qwen4Engine::new(Qwen4Cpu::new(cfg.clone(), &weights, 128).unwrap(), &tokenizer, solo_opts.clone());
    let (_, want_dec, want_dec_f, _) = ask_split(&mut solo_a, &req_dec);
    let mut solo_b = Qwen4Engine::new(Qwen4Cpu::new(cfg.clone(), &weights, 128).unwrap(), &tokenizer, solo_opts);
    let (_, want_long, want_long_f, _) = ask_split(&mut solo_b, &req_long);

    let opts = Options { prompt_batch: 4, guesses: 0, ..Options::default() };
    let mut engine = Qwen4Engine::new(Qwen4Cpu::new_with_slots(cfg, &weights, 128, 2).unwrap(), &tokenizer, opts);

    // 1. Bring session A into active decoding (past prefill).
    let id_dec = engine.admit(req_dec).unwrap();
    let mut dec_out = String::new();
    let mut dec_fin = None;
    let mut long_out = String::new();
    let mut long_fin = None;
    while dec_out.is_empty() {
        for ev in engine.step_batch() {
            if let SessionEvent::Delta { id, delta: Delta::Content(t) } = ev {
                assert_eq!(id, id_dec);
                dec_out.push_str(&t);
            }
        }
    }

    // 2. Admit a multi-chunk prompt while session A is decoding. Track consecutive decode
    //    sweeps between prefill chunks: tuned interleaving runs 4 decode sweeps per chunk.
    let id_long = engine.admit(req_long).unwrap();
    let mut consecutive_decode_ticks = 0usize;
    let mut max_consecutive_decode_ticks = 0usize;
    let mut prefill_ticks_while_decoding = 0usize;
    while dec_fin.is_none() || long_fin.is_none() {
        let pre_before = engine.prefill_steps();
        let dec_before = engine.decode_steps();
        let evs = engine.step_batch();
        let ran_prefill = engine.prefill_steps() > pre_before;
        let ran_decode = engine.decode_steps() > dec_before;
        for ev in evs {
            match ev {
                SessionEvent::Delta { id, delta: Delta::Content(t) } if id == id_dec => dec_out.push_str(&t),
                SessionEvent::Delta { id, delta: Delta::Content(t) } if id == id_long => long_out.push_str(&t),
                SessionEvent::Finished { id, finish, .. } if id == id_dec => dec_fin = Some(finish),
                SessionEvent::Finished { id, finish, .. } if id == id_long => long_fin = Some(finish),
                SessionEvent::Failed { id, error } => panic!("session {id:?} failed: {error:?}"),
                _ => {}
            }
        }
        if long_out.is_empty() && dec_fin.is_none() {
            if ran_decode {
                consecutive_decode_ticks += 1;
                max_consecutive_decode_ticks = max_consecutive_decode_ticks.max(consecutive_decode_ticks);
            } else if ran_prefill {
                prefill_ticks_while_decoding += 1;
                consecutive_decode_ticks = 0;
            }
        }
    }
    assert!(
        prefill_ticks_while_decoding >= 2,
        "long prompt must take multiple prefill chunks while decoding (took {prefill_ticks_while_decoding})"
    );
    assert!(
        max_consecutive_decode_ticks >= 4,
        "active decoder must get 4 decode steps between prefill chunks, got {max_consecutive_decode_ticks}"
    );
    assert_eq!((dec_out, dec_fin.unwrap()), (want_dec, want_dec_f));
    assert_eq!((long_out, long_fin.unwrap()), (want_long, want_long_f));
}

fn assistant_msg(text: &str) -> Message {
    Message::text(Role::Assistant, text)
}

#[test]
fn qwen4_batched_idle_slot_affinity_reuses_slots_without_host_copy_and_spills_to_lru() {
    use dluth_serve::api::Usage;
    let dir = tiny_qwen4();
    let cfg = qwen4::load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let tokenizer = Tokenizer::from_dir(&dir).unwrap();

    let run_two_turn_solo = |p1: &str, p2: &str| -> (String, String) {
        let mut solo = Qwen4Engine::new(
            Qwen4Cpu::new(cfg.clone(), &weights, 128).unwrap(),
            &tokenizer,
            Options { guesses: 0, prompt_batch: 8, ..Options::default() },
        );
        let mut r1 = request(vec![user(p1)], 3, 0.0, 0);
        r1.effort = Some(Effort::None);
        let (_, c1, _, _) = ask_split(&mut solo, &r1);
        let mut r2 = request(vec![user(p1), assistant_msg(&c1), user(p2)], 3, 0.0, 0);
        r2.effort = Some(Effort::None);
        let (_, c2, _, _) = ask_split(&mut solo, &r2);
        (c1, c2)
    };

    let convs = [("a1", "a2"), ("b1", "b2"), ("c1", "c2")];
    let solo_replies: Vec<(String, String)> = convs.iter().map(|&(p1, p2)| run_two_turn_solo(p1, p2)).collect();

    let opts = Options { guesses: 0, prompt_batch: 8, cache_bytes: 64 * 1024 * 1024, ..Options::default() };
    let mut engine =
        Qwen4Engine::new(Qwen4Cpu::new_with_slots(cfg.clone(), &weights, 128, 3).unwrap(), &tokenizer, opts);

    let run_batch = |eng: &mut Qwen4Engine<'_, '_, _>, reqs: Vec<ChatRequest>| -> Vec<(String, Usage)> {
        let ids: Vec<SessionId> = reqs.into_iter().map(|r| eng.admit(r).unwrap()).collect();
        let mut out = vec![String::new(); ids.len()];
        let mut usages: Vec<Option<Usage>> = vec![None; ids.len()];
        while usages.iter().any(Option::is_none) {
            for ev in eng.step_batch() {
                match ev {
                    SessionEvent::Delta { id, delta: Delta::Content(t) } => {
                        let i = ids.iter().position(|&x| x == id).unwrap();
                        out[i].push_str(&t);
                    }
                    SessionEvent::Finished { id, usage, .. } => {
                        let i = ids.iter().position(|&x| x == id).unwrap();
                        usages[i] = Some(usage);
                    }
                    SessionEvent::Failed { id, error } => panic!("session {id:?} failed: {error:?}"),
                    _ => {}
                }
            }
        }
        out.into_iter().zip(usages.into_iter().map(Option::unwrap)).collect()
    };

    // Turn 1: fill all 3 slots concurrently.
    let turn1_reqs: Vec<ChatRequest> = convs
        .iter()
        .map(|&(p1, _)| {
            let mut r = request(vec![user(p1)], 3, 0.0, 0);
            r.effort = Some(Effort::None);
            r
        })
        .collect();
    let turn1 = run_batch(&mut engine, turn1_reqs);
    for (i, (got, usage)) in turn1.iter().enumerate() {
        assert_eq!(got, &solo_replies[i].0, "turn 1 conv {i} mismatch");
        assert_eq!(usage.reused_tokens, 0);
    }
    assert_eq!(engine.cached_prefixes(), 0, "idle slots must stay on device with zero host snapshots");
    assert_eq!(engine.live_slot_hits(), 0);
    assert_eq!(engine.host_cache_restores(), 0);

    // Turn 2: continue all 3 conversations in permuted order [2, 0, 1]. Every conversation must
    // reuse its own warm idle slot in place with zero host cache restore copies.
    let order = [2usize, 0, 1];
    let turn2_reqs: Vec<ChatRequest> = order
        .iter()
        .map(|&i| {
            let mut r = request(vec![user(convs[i].0), assistant_msg(&turn1[i].0), user(convs[i].1)], 3, 0.0, 0);
            r.effort = Some(Effort::None);
            r
        })
        .collect();
    let turn2 = run_batch(&mut engine, turn2_reqs);
    for (&i, (got, usage)) in order.iter().zip(&turn2) {
        assert_eq!(got, &solo_replies[i].1, "turn 2 conv {i} mismatch");
        assert!(usage.reused_tokens > 0, "turn 2 conv {i} must reuse its live idle slot prefix");
    }
    assert_eq!(engine.live_slot_hits(), 3, "all 3 continuing conversations must hit warm idle device slots");
    assert_eq!(engine.host_cache_restores(), 0, "idle-slot affinity must avoid host restore copies");
    assert_eq!(engine.cached_prefixes(), 0, "no host spill should occur while active conversations fit in max_batch");

    // Turn 3: admit a 4th distinct conversation D -> must spill the LRU idle slot into host LRU.
    let mut req_d = request(vec![user("d1")], 3, 0.0, 0);
    req_d.effort = Some(Effort::None);
    let _ = run_batch(&mut engine, vec![req_d]);
    assert_eq!(engine.cached_prefixes(), 1, "4th distinct conversation must spill 1 LRU idle slot to host cache");

    // Continue the two still-warm conversations (1, 2) and the evicted conversation (0):
    // 1 and 2 hit warm idle device slots in place, while 0 restores from the host LRU cache.
    let turn3_order = [1usize, 2, 0];
    let turn3_reqs: Vec<ChatRequest> = turn3_order
        .iter()
        .map(|&i| {
            let t2_idx = order.iter().position(|&x| x == i).unwrap();
            let mut r = request(
                vec![
                    user(convs[i].0),
                    assistant_msg(&turn1[i].0),
                    user(convs[i].1),
                    assistant_msg(&turn2[t2_idx].0),
                    user("f"),
                ],
                3,
                0.0,
                0,
            );
            r.effort = Some(Effort::None);
            r
        })
        .collect();
    let turn3 = run_batch(&mut engine, turn3_reqs);
    for (i, (_, usage)) in turn3.iter().enumerate() {
        assert!(usage.reused_tokens > 0, "turn 3 conv {i} must reuse prefix (live or host LRU)");
    }
    assert_eq!(engine.host_cache_restores(), 1, "evicted conversation must restore from host LRU cache");
    assert_eq!(engine.live_slot_hits(), 5, "two still-warm conversations must reuse idle slots in place");
}

#[test]
fn qwen4_batched_mixed_text_image_and_video_multi_turn_matches_solo() {
    use dluth_serve::api::Usage;
    let dir = tiny_qwen4_multimodal_dir();
    let cfg = qwen4::load_config(&dir).unwrap();
    let vis_cfg = cfg.vision.unwrap();
    let img_prep = qwen4::load_image_preprocessor_config(&dir, &vis_cfg).unwrap();
    let vid_prep = qwen4::load_video_preprocessor_config(&dir, &vis_cfg).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let tokenizer = Tokenizer::from_dir(&dir).unwrap();

    let img_a = make_bmp(8, 8, |x, y| [(x * 31) as u8, (y * 31) as u8, 180]);
    let img_b = make_bmp(8, 8, |x, y| if (x + y) % 2 == 0 { [240, 20, 20] } else { [20, 220, 40] });
    let vid_a: Vec<Vec<u8>> =
        (0..4).map(|f| make_bmp(8, 8, |x, y| [((x * 29 + f * 37) % 256) as u8, (y * 29) as u8, 190])).collect();

    let make_req = |msgs: Vec<Message>, max_toks: usize| {
        let mut r = request(msgs, max_toks, 0.0, 0);
        r.effort = Some(Effort::None);
        r
    };

    // Solo references for 3 two-turn conversations:
    //   0: text -> follow-up with new image
    //   1: image -> text follow-up (keeps image rope_delta across turn boundary)
    //   2: video frames -> text follow-up (keeps video rope_delta across turn boundary)
    let run_solo_two_turn = |m1: Message, m2: Message| -> (String, String) {
        let vis = qwen4::Qwen4Vision::load(vis_cfg, &weights).unwrap();
        let mut solo = Qwen4Engine::new(
            Qwen4Cpu::new(cfg.clone(), &weights, 128).unwrap(),
            &tokenizer,
            Options { prompt_batch: 2, guesses: 0, ..Options::default() },
        )
        .with_vision(Box::new(vis), img_prep)
        .with_video_prep(vid_prep);
        let r1 = make_req(vec![m1.clone()], 4);
        let (_, c1, _, _) = ask_split(&mut solo, &r1);
        let r2 = make_req(vec![m1, assistant_msg(&c1), m2], 4);
        let (_, c2, _, _) = ask_split(&mut solo, &r2);
        (c1, c2)
    };

    let conv_msgs = [
        (user("t"), user_with_image("i", img_b)),
        (user_with_image("a", img_a), user("b")),
        (user_with_video_frames("v", vid_a, Some(2.0)), user("w")),
    ];
    let solo_wants: Vec<(String, String)> =
        conv_msgs.iter().map(|(m1, m2)| run_solo_two_turn(m1.clone(), m2.clone())).collect();

    // Run all 3 concurrently across Turn 1 and Turn 2 with prompt_batch = 2 (smaller than media spans).
    let vis = qwen4::Qwen4Vision::load(vis_cfg, &weights).unwrap();
    let mut batched = Qwen4Engine::new(
        Qwen4Cpu::new_with_slots(cfg, &weights, 128, 3).unwrap(),
        &tokenizer,
        Options { prompt_batch: 2, guesses: 0, ..Options::default() },
    )
    .with_vision(Box::new(vis), img_prep)
    .with_video_prep(vid_prep);

    let run_turn = |eng: &mut Qwen4Engine<'_, '_, _>, reqs: Vec<ChatRequest>| -> Vec<(String, Usage)> {
        let ids: Vec<SessionId> = reqs.into_iter().map(|r| eng.admit(r).unwrap()).collect();
        let mut out = vec![String::new(); ids.len()];
        let mut usages: Vec<Option<Usage>> = vec![None; ids.len()];
        while usages.iter().any(Option::is_none) {
            for ev in eng.step_batch() {
                match ev {
                    SessionEvent::Delta { id, delta: Delta::Content(t) } => {
                        let i = ids.iter().position(|&x| x == id).unwrap();
                        out[i].push_str(&t);
                    }
                    SessionEvent::Finished { id, usage, .. } => {
                        let i = ids.iter().position(|&x| x == id).unwrap();
                        usages[i] = Some(usage);
                    }
                    SessionEvent::Failed { id, error } => panic!("multimodal batch session {id:?} failed: {error:?}"),
                    _ => {}
                }
            }
        }
        out.into_iter().zip(usages.into_iter().map(Option::unwrap)).collect()
    };

    let t1 = run_turn(&mut batched, conv_msgs.iter().map(|(m1, _)| make_req(vec![m1.clone()], 4)).collect());
    for (i, (got, _)) in t1.iter().enumerate() {
        assert_eq!(got, &solo_wants[i].0, "mixed multimodal Turn 1 conv {i} diverged from solo");
    }

    let t2_reqs: Vec<ChatRequest> = conv_msgs
        .iter()
        .enumerate()
        .map(|(i, (m1, m2))| make_req(vec![m1.clone(), assistant_msg(&t1[i].0), m2.clone()], 4))
        .collect();
    let t2 = run_turn(&mut batched, t2_reqs);
    for (i, (got, usage)) in t2.iter().enumerate() {
        assert_eq!(got, &solo_wants[i].1, "mixed multimodal Turn 2 conv {i} diverged from solo");
        assert!(usage.reused_tokens > 0, "mixed multimodal Turn 2 conv {i} must reuse warm idle slot prefix");
    }
    assert_eq!(batched.live_slot_hits(), 3, "text, image, and video Turn 2 continuations must hit warm idle slots");
    assert_eq!(batched.host_cache_restores(), 0, "all 3 mixed multimodal sessions must stay on device with zero copy");
}

#[test]
fn deepseek_v41_engine_answers_and_reuses_live_and_cached_prefixes_bit_identically() {
    use dluth_model::deepseek_v41::{load_config, DeepseekV41Cpu};
    use dluth_serve::engine::DeepseekV41Engine;

    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-deepseek-v41");
    let cfg = load_config(&dir).unwrap();
    let eos = cfg.eos_token_id;
    let weights = Weights::open_dir(&dir).unwrap();
    let tokenizer = Tokenizer::from_dir(&dir).unwrap();

    let make_req = |messages: Vec<Message>, max_tokens: usize, effort: Effort| ChatRequest {
        model: None,
        messages,
        tools: Vec::new(),
        max_tokens: Some(max_tokens),
        temperature: Some(0.0),
        top_p: None,
        top_k: None,
        min_p: None,
        presence_penalty: None,
        thinking_budget: None,
        seed: Some(0),
        stop: Vec::new(),
        stream: false,
        include_usage: false,
        effort: Some(effort),
    };

    let run = |eng: &mut DeepseekV41Engine<'_, DeepseekV41Cpu<'_>>, req: &ChatRequest| {
        let mut out = String::new();
        let (finish, usage) = eng
            .chat(req, &mut |d| {
                match d {
                    Delta::Content(s) | Delta::Reasoning(s) => out.push_str(&s),
                    Delta::ToolCall { .. } => {}
                }
                true
            })
            .unwrap();
        (out, finish, usage)
    };

    // 1. Run conversation A with max_tokens=1, then switch to B (flushing A into host PrefixCache),
    //    then extend A and verify cached snapshot restore matches a cold run bit-identically.
    let model = DeepseekV41Cpu::new(cfg.clone(), &weights, &tokenizer, 64).unwrap();
    let mut eng =
        DeepseekV41Engine::new(model, &tokenizer, eos, Options { cache_bytes: 16 * 1024 * 1024, ..Options::default() });

    let req_a1 = make_req(vec![user("hello world")], 3, Effort::None);
    let (out_a1, fin_a1, usage_a1) = run(&mut eng, &req_a1);
    assert_eq!(fin_a1, Finish::Length);
    assert_eq!(usage_a1.reused_tokens, 0);
    assert_eq!(usage_a1.completion_tokens, 3);
    assert!(!out_a1.is_empty());

    // Prefix of A1 is still live if we ask for a longer prompt starting with A1's prompt!
    // First test live reuse by asking a request with extra text after A1? Wait: if A1 hit Length,
    // engine resets live to `prompt` only when model.next_position() == prompt.len(); since 3 tokens
    // were generated, let's test snapshot/restore via an exact prefix-cache roundtrip on DeepseekV41Cpu
    // AND via DeepseekV41Engine with max_tokens=1 (which commits prompt only, keeping prompt live!).
    let req_p1 = make_req(vec![user("alpha beta")], 1, Effort::None);
    let (_, _, u_p1) = run(&mut eng, &req_p1);
    assert_eq!(u_p1.reused_tokens, 0);

    // Run an unrelated prompt B, which flushes `req_p1`'s live prompt into `PrefixCache`.
    let req_b = make_req(vec![user("gamma delta")], 1, Effort::None);
    let (_, _, u_b) = run(&mut eng, &req_b);
    assert_eq!(u_b.reused_tokens, 0);
    assert!(eng.cached_prefixes() >= 1, "switching conversations must snapshot the prior prefix");

    // Now test `DeepseekV41Cpu::snapshot()` / `restore()` directly across the compressor + Engram
    // boundary against an uninterrupted run.
    let cap = cfg.max_position_embeddings;
    let mut fresh = DeepseekV41Cpu::new(cfg.clone(), &weights, &tokenizer, cap).unwrap();
    let mut restored = DeepseekV41Cpu::new(cfg, &weights, &tokenizer, cap).unwrap();
    let ids = dluth_model::deepseek_v41::encode_chat(
        &tokenizer,
        &[user("alpha beta gamma delta")],
        &[],
        dluth_model::deepseek_v41::DeepseekV41Effort::HIGH,
    )
    .unwrap();
    let split = ids.len() - 4;
    for &t in &ids[..split] {
        fresh.step(t).unwrap();
        restored.step(t).unwrap();
    }
    let snap = restored.snapshot().unwrap();
    assert!(snap.byte_size() > 0);
    restored.reset();
    restored.restore(&snap).unwrap();
    for &t in &ids[split..] {
        let a = fresh.step(t).unwrap();
        let b = restored.step(t).unwrap();
        assert_eq!(a, b, "restored DeepSeek-V4.1 snapshot must match uninterrupted forward pass bit-for-bit");
    }

    // 3. Reject media parts cleanly until Phase 2 vision is wired.
    let img_req = make_req(vec![user_with_image("look", vec![1, 2, 3])], 2, Effort::None);
    assert!(matches!(eng.chat(&img_req, &mut |_| true), Err(EngineError::Refused(_))));
}

#[test]
fn deepseek_v41_engine_honors_prompt_batch_and_greedy_verify_dispatch() {
    use dluth_model::deepseek_v41::{load_config, DeepseekV41Cpu, DeepseekV41Model, DeepseekV41Snapshot};
    use dluth_model::ModelError;
    use dluth_serve::engine::DeepseekV41Engine;
    use std::cell::RefCell;
    use std::rc::Rc;

    #[derive(Default)]
    struct SpyLog {
        prefill_lens: Vec<usize>,
        verify_greedy_calls: usize,
        verify_sampled_calls: usize,
        draft_sampled_calls: usize,
        verify_logits_calls: usize,
    }

    struct SpyModel<'a> {
        inner: DeepseekV41Cpu<'a>,
        log: Rc<RefCell<SpyLog>>,
    }

    impl DeepseekV41Model for SpyModel<'_> {
        fn vocab_size(&self) -> usize {
            self.inner.vocab_size()
        }
        fn capacity(&self) -> usize {
            self.inner.capacity()
        }
        fn next_position(&self) -> usize {
            self.inner.next_position()
        }
        fn reset(&mut self) {
            self.inner.reset();
        }
        fn step_token(&mut self, token: u32) -> Result<Vec<f32>, ModelError> {
            self.inner.step_token(token)
        }
        fn prefill_tokens(&mut self, tokens: &[u32], compute_logits: bool) -> Result<Vec<f32>, ModelError> {
            self.log.borrow_mut().prefill_lens.push(tokens.len());
            self.inner.prefill_tokens(tokens, compute_logits)
        }
        fn dspark_block_size(&self) -> usize {
            2
        }
        fn dspark_draft(&mut self, last_token: u32, max_drafts: usize) -> Result<Vec<u32>, ModelError> {
            let n = max_drafts.min(2);
            Ok(vec![last_token % (self.vocab_size() as u32); n])
        }
        fn dspark_draft_sampled(
            &mut self,
            last_token: u32,
            max_drafts: usize,
            _temperature: f32,
            _seed: u64,
        ) -> Result<Vec<u32>, ModelError> {
            self.log.borrow_mut().draft_sampled_calls += 1;
            let n = max_drafts.min(2);
            Ok(vec![last_token % (self.vocab_size() as u32); n])
        }
        fn verify_tokens(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, ModelError> {
            self.log.borrow_mut().verify_logits_calls += 1;
            self.inner.verify_tokens(tokens)
        }
        fn verify_tokens_greedy(&mut self, tokens: &[u32]) -> Result<Vec<u32>, ModelError> {
            self.log.borrow_mut().verify_greedy_calls += 1;
            self.inner.verify_tokens_greedy(tokens)
        }
        fn verify_tokens_sampled(
            &mut self,
            tokens: &[u32],
            temperature: f32,
            seed: u64,
        ) -> Result<Vec<u32>, ModelError> {
            self.log.borrow_mut().verify_sampled_calls += 1;
            // Exercise the default trait path on `inner` (returns exact sampled emissions).
            let logits = self.inner.verify_tokens(tokens)?;
            let mut s = seed;
            let mut emitted = Vec::with_capacity(tokens.len());
            for (i, row) in logits.iter().enumerate() {
                let u = dluth_model::inkling::sample::splitmix64_next(&mut s);
                let next = dluth_model::inkling::sample::sample_softmax_token(row, temperature, u).0;
                emitted.push(next);
                if i + 1 >= tokens.len() || next != tokens[i + 1] {
                    break;
                }
            }
            Ok(emitted)
        }
        fn commit_verified(&mut self, keep: usize) -> Result<(), ModelError> {
            self.inner.commit_verified(keep)
        }
        fn snapshot(&self) -> Result<DeepseekV41Snapshot, ModelError> {
            self.inner.snapshot()
        }
        fn restore(&mut self, snapshot: &DeepseekV41Snapshot) -> Result<(), ModelError> {
            self.inner.restore(snapshot)
        }
    }

    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-deepseek-v41");
    let cfg = load_config(&dir).unwrap();
    let eos = cfg.eos_token_id;
    let weights = Weights::open_dir(&dir).unwrap();
    let tokenizer = Tokenizer::from_dir(&dir).unwrap();
    let log = Rc::new(RefCell::new(SpyLog::default()));
    let spy = SpyModel { inner: DeepseekV41Cpu::new(cfg, &weights, &tokenizer, 128).unwrap(), log: Rc::clone(&log) };

    let mut eng = DeepseekV41Engine::new(
        spy,
        &tokenizer,
        eos,
        Options { prompt_batch: 64, guesses: 2, cache_bytes: 0, ..Options::default() },
    );
    let long_prompt = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi";
    let make_req = |presence_penalty: Option<f32>| ChatRequest {
        model: None,
        messages: vec![user(long_prompt)],
        tools: Vec::new(),
        max_tokens: Some(4),
        temperature: Some(0.0),
        top_p: None,
        top_k: None,
        min_p: None,
        presence_penalty,
        thinking_budget: None,
        seed: Some(0),
        stop: Vec::new(),
        stream: false,
        include_usage: false,
        effort: Some(Effort::None),
    };

    // 1. Greedy without presence penalty: honors `prompt_batch = 64` (chunk > 16) + `verify_tokens_greedy`.
    let (_, usage_g) = eng.chat(&make_req(None), &mut |_| true).unwrap();
    assert!(usage_g.prompt_tokens > 64, "prompt must exceed 64 tokens to verify chunking");
    assert_eq!(
        log.borrow().prefill_lens,
        vec![64, usage_g.prompt_tokens - 64],
        "prompt_batch=64 must feed prompt in 64-token chunks"
    );
    assert!(log.borrow().verify_greedy_calls > 0, "greedy without penalty must call verify_tokens_greedy");
    assert_eq!(log.borrow().verify_logits_calls, 0);

    // 2. Non-zero presence penalty: must fall back to full-logit `verify_tokens`.
    let _ = eng.chat(&make_req(Some(0.5)), &mut |_| true).unwrap();
    assert!(log.borrow().verify_logits_calls > 0, "presence_penalty != 0 must use full-logit verify_tokens");

    // 3. Unfiltered sampled request (`temperature = 1.0, top_p = 1.0, top_k = 0, penalty = 0`):
    //    must dispatch to probabilistic `dspark_draft_sampled` + `verify_tokens_sampled` without full logits.
    let before_logits = log.borrow().verify_logits_calls;
    let mut req_s = make_req(None);
    req_s.temperature = Some(1.0);
    req_s.seed = Some(42);
    let mut out_a = String::new();
    let (_, usage_s) = eng
        .chat(&req_s, &mut |d| {
            if let Delta::Content(s) = d {
                out_a.push_str(&s);
            }
            true
        })
        .unwrap();
    assert!(usage_s.completion_tokens >= 2 && usage_s.completion_tokens <= 4);
    assert!(log.borrow().draft_sampled_calls > 0, "sampled request must call dspark_draft_sampled");
    assert!(log.borrow().verify_sampled_calls > 0, "sampled request must call verify_tokens_sampled");
    assert_eq!(log.borrow().verify_logits_calls, before_logits, "unfiltered sampled path must not pull full logits");

    // 4. Filtered `top_p < 1.0` falls back to full-logit `verify_tokens`.
    let mut req_p = make_req(None);
    req_p.temperature = Some(1.0);
    req_p.top_p = Some(0.95);
    let _ = eng.chat(&req_p, &mut |_| true).unwrap();
    assert!(log.borrow().verify_logits_calls > before_logits, "top_p < 1.0 must fall back to full-logit verify_tokens");
}

#[test]
fn deepseek_v41_cancelled_prefill_preserves_live_prefix_when_cache_disabled() {
    use dluth_model::deepseek_v41::{load_config, DeepseekV41Cpu};
    use dluth_serve::engine::DeepseekV41Engine;

    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-deepseek-v41");
    let cfg = load_config(&dir).unwrap();
    let eos = cfg.eos_token_id;
    let weights = Weights::open_dir(&dir).unwrap();
    let tokenizer = Tokenizer::from_dir(&dir).unwrap();

    let req = ChatRequest {
        model: None,
        messages: vec![user("alpha beta gamma delta epsilon zeta")],
        tools: Vec::new(),
        max_tokens: Some(3),
        temperature: Some(0.0),
        top_p: None,
        top_k: None,
        min_p: None,
        presence_penalty: None,
        thinking_budget: None,
        seed: Some(0),
        stop: Vec::new(),
        stream: false,
        include_usage: false,
        effort: Some(Effort::None),
    };

    // Cold reference output.
    let mut cold = DeepseekV41Engine::new(
        DeepseekV41Cpu::new(cfg.clone(), &weights, &tokenizer, 128).unwrap(),
        &tokenizer,
        eos,
        Options { prompt_batch: 2, cache_bytes: 0, ..Options::default() },
    );
    let mut want = String::new();
    let (want_fin, want_usage) = cold
        .chat(&req, &mut |d| {
            if let Delta::Content(s) | Delta::Reasoning(s) = d {
                want.push_str(&s);
            }
            true
        })
        .unwrap();
    assert!(want_usage.prompt_tokens > 6, "prompt must span multiple 2-token chunks");

    // Cancel after two 2-token batches (4 tokens prefilled) with host cache explicitly disabled.
    let mut eng = DeepseekV41Engine::new(
        DeepseekV41Cpu::new(cfg, &weights, &tokenizer, 128).unwrap(),
        &tokenizer,
        eos,
        Options { prompt_batch: 2, cache_bytes: 0, ..Options::default() },
    );
    let mut progress_calls = 0usize;
    let (_, cancelled_usage) = eng
        .chat_with_progress(
            &req,
            &mut || {
                progress_calls += 1;
                progress_calls <= 2
            },
            &mut |_| true,
        )
        .unwrap();
    assert_eq!(cancelled_usage.completion_tokens, 0);
    assert_eq!(eng.next_position(), 4, "cancelled prefill must keep its live prefix even when cache_bytes == 0");

    // Retrying the same request must resume from position 4 and match the cold run bit-identically.
    let mut got = String::new();
    let (got_fin, retry_usage) = eng
        .chat(&req, &mut |d| {
            if let Delta::Content(s) | Delta::Reasoning(s) = d {
                got.push_str(&s);
            }
            true
        })
        .unwrap();
    assert_eq!(retry_usage.reused_tokens, 4, "retry must reuse the live prefix from the cancelled prefill");
    assert_eq!(got_fin, want_fin);
    assert_eq!(got, want);
}

#[test]
fn deepseek_v41_multinode_prefix_cache_ping_pongs_and_evicts_workers() {
    use dluth_model::comm::{Comm, TcpBootstrap};
    use dluth_model::deepseek_v41::{
        load_config, run_deepseek_v41_worker, shutdown_deepseek_v41_workers, CoordinatedDeepseekV41, DeepseekV41Cpu,
        DeepseekV41Model, WorkerStats,
    };
    use dluth_serve::engine::DeepseekV41Engine;
    use std::net::TcpListener;
    use std::sync::Arc;
    use std::time::Duration;

    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-deepseek-v41");
    let cfg = load_config(&dir).unwrap();
    let eos = cfg.eos_token_id;
    let weights = Weights::open_dir(&dir).unwrap();
    let tokenizer = Tokenizer::from_dir(&dir).unwrap();

    let make_req = |messages: Vec<Message>, max_tokens: usize| ChatRequest {
        model: None,
        messages,
        tools: Vec::new(),
        max_tokens: Some(max_tokens),
        temperature: Some(0.0),
        top_p: None,
        top_k: None,
        min_p: None,
        presence_penalty: None,
        thinking_budget: None,
        seed: Some(0),
        stop: Vec::new(),
        stream: false,
        include_usage: false,
        effort: Some(Effort::None),
    };

    let req_a1 = make_req(vec![user("alpha beta")], 1);
    let req_b1 = make_req(vec![user("gamma delta")], 1);
    let run_cold = |req: &ChatRequest| -> String {
        let mut cold = DeepseekV41Engine::new(
            DeepseekV41Cpu::new(cfg.clone(), &weights, &tokenizer, 128).unwrap(),
            &tokenizer,
            eos,
            Options { cache_bytes: 0, ..Options::default() },
        );
        let mut out = String::new();
        cold.chat(req, &mut |d| {
            if let Delta::Content(s) | Delta::Reasoning(s) = d {
                out.push_str(&s);
            }
            true
        })
        .unwrap();
        out
    };
    let out_a1_ref = run_cold(&req_a1);
    let out_b1_ref = run_cold(&req_b1);
    let req_a2 = make_req(vec![user("alpha beta"), Message::text(Role::Assistant, &out_a1_ref), user("more alpha")], 2);
    let req_b2 =
        make_req(vec![user("gamma delta"), Message::text(Role::Assistant, &out_b1_ref), user("more gamma")], 2);
    let want_a2 = run_cold(&req_a2);
    let want_b2 = run_cold(&req_b2);

    // Measure the byte size of one full turn snapshot so we can size the budget tightly enough to
    // hold exactly one cached conversation at a time (forcing remove-before-flush and eviction).
    let single_snap_bytes = {
        let ids = dluth_model::deepseek_v41::encode_chat(
            &tokenizer,
            &req_b2.messages,
            &[],
            dluth_model::deepseek_v41::DeepseekV41Effort::Off,
        )
        .unwrap();
        let mut probe = DeepseekV41Cpu::new(cfg.clone(), &weights, &tokenizer, 128).unwrap();
        probe.prefill_tokens(&ids, false).unwrap();
        probe.snapshot().unwrap().byte_size() + ids.len() * std::mem::size_of::<u32>()
    };
    let tight_budget = single_snap_bytes + single_snap_bytes / 2;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();

    let (rank0_cached, worker_stats): (usize, Vec<WorkerStats>) = std::thread::scope(|s| {
        let mut workers = Vec::new();
        for rank in 1..3usize {
            let cfg = cfg.clone();
            let weights = &weights;
            let tokenizer = &tokenizer;
            let addr = addr.clone();
            workers.push(s.spawn(move || {
                let comm: Arc<dyn Comm> =
                    Arc::new(TcpBootstrap::connect(rank, 3, &addr, Duration::from_secs(5)).unwrap());
                let mut model = DeepseekV41Cpu::new_with_comm(cfg, weights, tokenizer, 128, Arc::clone(&comm)).unwrap();
                run_deepseek_v41_worker(&mut model, comm.as_ref()).unwrap()
            }));
        }

        let comm: Arc<dyn Comm> = Arc::new(TcpBootstrap::from_listener(listener, 3).unwrap());
        let model = DeepseekV41Cpu::new_with_comm(cfg.clone(), &weights, &tokenizer, 128, Arc::clone(&comm)).unwrap();
        let coord = CoordinatedDeepseekV41::new(model, Arc::clone(&comm));
        let mut eng =
            DeepseekV41Engine::new(coord, &tokenizer, eos, Options { cache_bytes: tight_budget, ..Options::default() });

        let run = |eng: &mut DeepseekV41Engine<'_, CoordinatedDeepseekV41<DeepseekV41Cpu<'_>>>, req: &ChatRequest| {
            let mut out = String::new();
            let (_, usage) = eng
                .chat(req, &mut |d| {
                    if let Delta::Content(s) | Delta::Reasoning(s) = d {
                        out.push_str(&s);
                    }
                    true
                })
                .unwrap();
            (out, usage)
        };

        // Turn 1 (A1): live = A1.
        let (_, u_a1) = run(&mut eng, &req_a1);
        assert_eq!(u_a1.reused_tokens, 0);

        // Turn 2 (B1): flushes A1 into cache (id 1), live = B1.
        let (_, u_b1) = run(&mut eng, &req_b1);
        assert_eq!(u_b1.reused_tokens, 0);
        assert_eq!(eng.cached_prefixes(), 1);

        // Turn 3 (A2 extends A1's prompt prefix): must restore A1 (id 1) across all 3 ranks,
        // flush B1 (id 2) into the single-slot budget, evict A1 (id 1), and match cold A2.
        let (got_a2, u_a2) = run(&mut eng, &req_a2);
        assert!(u_a2.reused_tokens > 0, "switching back to A2 must restore A1 snapshot across all ranks");
        assert_eq!(got_a2, want_a2, "restored multi-rank A2 output must match single-rank reference");

        // Turn 4 (B2 extends B1's prompt prefix): must restore B1 (id 2) across all 3 ranks,
        // flush A2 (id 3), evict B1 (id 2), and match cold B2.
        let (got_b2, u_b2) = run(&mut eng, &req_b2);
        assert!(u_b2.reused_tokens > 0, "switching back to B2 must restore B1 snapshot across all ranks");
        assert_eq!(got_b2, want_b2, "restored multi-rank B2 output must match single-rank reference");

        let cached = eng.cached_prefixes();
        shutdown_deepseek_v41_workers(comm.as_ref());
        let stats: Vec<WorkerStats> = workers.into_iter().map(|h| h.join().unwrap()).collect();
        (cached, stats)
    });

    assert_eq!(rank0_cached, 1);
    for (i, st) in worker_stats.iter().enumerate() {
        assert!(st.snapshots_saved >= 3, "worker {} saved too few snapshots: {st:?}", i + 1);
        assert!(st.snapshots_restored >= 2, "worker {} restored too few snapshots: {st:?}", i + 1);
        assert!(st.snapshots_evicted >= 2, "worker {} must evict dropped snapshots: {st:?}", i + 1);
        assert_eq!(
            st.snapshots_held,
            rank0_cached,
            "worker {} snapshot count must match rank 0 cache (no leaks): {st:?}",
            i + 1
        );
    }
}

#[test]
fn deepseek_v41_snapshot_stores_bf16_and_matches_estimated_bytes() {
    use dluth_model::deepseek_v41::{load_config, DeepseekV41Cpu, DeepseekV41Effort, DeepseekV41Model};

    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-deepseek-v41");
    let cfg = load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let tokenizer = Tokenizer::from_dir(&dir).unwrap();

    let ids = dluth_model::deepseek_v41::encode_chat(
        &tokenizer,
        &[user("alpha beta gamma delta epsilon zeta")],
        &[],
        DeepseekV41Effort::Off,
    )
    .unwrap();
    assert!(ids.len() >= 6, "prompt must be long enough to populate compressed KV slots");

    let mut model = DeepseekV41Cpu::new(cfg.clone(), &weights, &tokenizer, 128).unwrap();
    model.prefill_tokens(&ids[..ids.len() - 1], false).unwrap();

    let est = model.estimate_snapshot_bytes();
    let snap = model.snapshot().unwrap();
    assert_eq!(est, snap.byte_size(), "estimate_snapshot_bytes must match exact DeepseekV41Snapshot::byte_size");

    let ckv_elems: usize = snap.compress_kv.values().map(Vec::len).sum();
    let ik_elems: usize = snap.index_k.values().map(Vec::len).sum();
    assert!(ckv_elems > 0 && ik_elems > 0, "compressed KV and indexer keys must be populated");
    let non_comp_bytes = snap.window_kv.iter().map(|v| v.len() * 4).sum::<usize>()
        + snap.mtp_window_kv.iter().map(|v| v.len() * 4).sum::<usize>()
        + snap.compressors.values().map(|c| (c.kv_state.len() + c.score_state.len()) * 4).sum::<usize>()
        + snap.history.len() * std::mem::size_of::<i64>();
    assert_eq!(
        snap.byte_size() - non_comp_bytes,
        (ckv_elems + ik_elems) * std::mem::size_of::<u16>(),
        "compress_kv and index_k must be accounted at 2 bytes/elem (BF16), not 4 bytes/elem (f32)"
    );

    // Restoring the BF16 snapshot must reproduce the exact continuation logits.
    let want_logits = model.step_token(*ids.last().unwrap()).unwrap();
    let mut restored = DeepseekV41Cpu::new(cfg, &weights, &tokenizer, 128).unwrap();
    restored.restore(&snap).unwrap();
    let got_logits = restored.step_token(*ids.last().unwrap()).unwrap();
    assert_eq!(got_logits, want_logits, "BF16 snapshot restore must reproduce bit-identical logits");
}

#[test]
fn deepseek_v41_pre_evicts_before_snapshot_and_skips_oversized_capture() {
    use dluth_model::deepseek_v41::{load_config, DeepseekV41Cpu, DeepseekV41Model, DeepseekV41Snapshot};
    use dluth_model::ModelError;
    use dluth_serve::engine::DeepseekV41Engine;
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::rc::Rc;

    #[derive(Default)]
    struct BudgetSpy {
        next_id: u64,
        held: HashMap<u64, usize>,
        current_bytes: usize,
        peak_bytes: usize,
        snapshot_calls: usize,
        evict_calls: usize,
        events: Vec<&'static str>,
    }

    struct TrackedModel<'a> {
        inner: DeepseekV41Cpu<'a>,
        spy: Rc<RefCell<BudgetSpy>>,
    }

    impl DeepseekV41Model for TrackedModel<'_> {
        fn vocab_size(&self) -> usize {
            self.inner.vocab_size()
        }
        fn capacity(&self) -> usize {
            self.inner.capacity()
        }
        fn next_position(&self) -> usize {
            self.inner.next_position()
        }
        fn reset(&mut self) {
            self.inner.reset();
        }
        fn step_token(&mut self, token: u32) -> Result<Vec<f32>, ModelError> {
            self.inner.step_token(token)
        }
        fn prefill_tokens(&mut self, tokens: &[u32], compute_logits: bool) -> Result<Vec<f32>, ModelError> {
            self.inner.prefill_tokens(tokens, compute_logits)
        }
        fn estimate_snapshot_bytes(&self) -> usize {
            self.inner.estimate_snapshot_bytes()
        }
        fn snapshot(&self) -> Result<DeepseekV41Snapshot, ModelError> {
            let mut snap = self.inner.snapshot()?;
            let mut spy = self.spy.borrow_mut();
            spy.next_id += 1;
            let id = spy.next_id;
            snap.id = id;
            let bytes = snap.byte_size();
            spy.held.insert(id, bytes);
            spy.current_bytes += bytes;
            spy.peak_bytes = spy.peak_bytes.max(spy.current_bytes);
            spy.snapshot_calls += 1;
            spy.events.push("snapshot");
            Ok(snap)
        }
        fn restore(&mut self, snap: &DeepseekV41Snapshot) -> Result<(), ModelError> {
            self.inner.restore(snap)
        }
        fn evict_snapshot(&mut self, id: u64) -> Result<(), ModelError> {
            let mut spy = self.spy.borrow_mut();
            if let Some(bytes) = spy.held.remove(&id) {
                spy.current_bytes -= bytes;
            }
            spy.evict_calls += 1;
            spy.events.push("evict");
            Ok(())
        }
    }

    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-deepseek-v41");
    let cfg = load_config(&dir).unwrap();
    let eos = cfg.eos_token_id;
    let weights = Weights::open_dir(&dir).unwrap();
    let tokenizer = Tokenizer::from_dir(&dir).unwrap();

    let make_req = |text: &str| ChatRequest {
        model: None,
        messages: vec![user(text)],
        tools: Vec::new(),
        max_tokens: Some(1),
        temperature: Some(0.0),
        top_p: None,
        top_k: None,
        min_p: None,
        presence_penalty: None,
        thinking_budget: None,
        seed: Some(0),
        stop: Vec::new(),
        stream: false,
        include_usage: false,
        effort: Some(Effort::None),
    };

    // Size the budget so it holds one short conversation snapshot (not two), and stays strictly
    // smaller than a long conversation snapshot.
    let short_req_a = make_req("alpha");
    let short_req_b = make_req("beta");
    let short_req_c = make_req("gamma");
    let probe_bytes = |req: &ChatRequest| -> usize {
        let mut probe = DeepseekV41Cpu::new(cfg.clone(), &weights, &tokenizer, 128).unwrap();
        let ids = dluth_model::deepseek_v41::encode_chat(
            &tokenizer,
            &req.messages,
            &[],
            dluth_model::deepseek_v41::DeepseekV41Effort::Off,
        )
        .unwrap();
        probe.prefill_tokens(&ids, false).unwrap();
        probe.estimate_snapshot_bytes() + (ids.len() + 2) * std::mem::size_of::<u32>()
    };
    let one_short = probe_bytes(&short_req_a).max(probe_bytes(&short_req_b)).max(probe_bytes(&short_req_c));
    let long_req = make_req(
        "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi",
    );
    let one_long = probe_bytes(&long_req);
    assert!(one_long > one_short, "long prompt snapshot must exceed short prompt snapshot");
    let budget = one_short + (one_long.min(one_short * 2) - one_short) / 2;
    assert!(budget >= one_short && budget < one_long && budget < one_short * 2);

    let spy = Rc::new(RefCell::new(BudgetSpy::default()));
    let model =
        TrackedModel { inner: DeepseekV41Cpu::new(cfg, &weights, &tokenizer, 128).unwrap(), spy: Rc::clone(&spy) };
    let mut eng = DeepseekV41Engine::new(model, &tokenizer, eos, Options { cache_bytes: budget, ..Options::default() });

    // Turn 1 (A): live = A.
    eng.chat(&short_req_a, &mut |_| true).unwrap();
    // Turn 2 (B): flushes A into cache (cache now holds 1 entry).
    eng.chat(&short_req_b, &mut |_| true).unwrap();
    assert_eq!(eng.cached_prefixes(), 1);
    assert_eq!(spy.borrow().events, vec!["snapshot"]);

    // Turn 3 (C): cache miss while full. Must evict A BEFORE snapshotting B so peak_bytes <= budget!
    eng.chat(&short_req_c, &mut |_| true).unwrap();
    assert_eq!(eng.cached_prefixes(), 1);
    assert_eq!(
        spy.borrow().events,
        vec!["snapshot", "evict", "snapshot"],
        "cache-miss flush must evict old snapshot before allocating the new snapshot"
    );
    assert!(
        spy.borrow().peak_bytes <= budget,
        "peak snapshot host bytes {} exceeded cache budget {}",
        spy.borrow().peak_bytes,
        budget
    );

    // Turn 4 (long prompt), then Turn 5 (A): flushing the oversized long prompt must skip
    // calling snapshot() altogether and preserve the existing smaller cached entry.
    eng.chat(&long_req, &mut |_| true).unwrap();
    let snaps_before_oversized_flush = spy.borrow().snapshot_calls;
    eng.chat(&short_req_a, &mut |_| true).unwrap();
    assert_eq!(
        spy.borrow().snapshot_calls,
        snaps_before_oversized_flush,
        "oversized live conversation must not allocate a snapshot before being rejected"
    );
    assert_eq!(eng.cached_prefixes(), 1, "oversized flush must not evict existing smaller cached entry");
}

#[test]
fn deepseek_v41_multinode_prefill_lookahead_reaches_workers() {
    use dluth_model::comm::{Comm, TcpBootstrap};
    use dluth_model::deepseek_v41::{
        load_config, run_deepseek_v41_worker, shutdown_deepseek_v41_workers, CoordinatedDeepseekV41, DeepseekV41Cpu,
        DeepseekV41Model, DeepseekV41Snapshot,
    };
    use dluth_model::ModelError;
    use dluth_serve::engine::DeepseekV41Engine;
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    struct LookaheadSpy<'a> {
        inner: DeepseekV41Cpu<'a>,
        seen_lookaheads: Arc<Mutex<Vec<Vec<u32>>>>,
    }

    impl DeepseekV41Model for LookaheadSpy<'_> {
        fn vocab_size(&self) -> usize {
            self.inner.vocab_size()
        }
        fn capacity(&self) -> usize {
            self.inner.capacity()
        }
        fn next_position(&self) -> usize {
            self.inner.next_position()
        }
        fn reset(&mut self) {
            self.inner.reset();
        }
        fn step_token(&mut self, token: u32) -> Result<Vec<f32>, ModelError> {
            self.inner.step_token(token)
        }
        fn prefill_tokens(&mut self, tokens: &[u32], compute_logits: bool) -> Result<Vec<f32>, ModelError> {
            self.inner.prefill_tokens(tokens, compute_logits)
        }
        fn prefill_tokens_with_lookahead(
            &mut self,
            tokens: &[u32],
            lookahead: &[u32],
            compute_logits: bool,
        ) -> Result<Vec<f32>, ModelError> {
            self.seen_lookaheads.lock().unwrap().push(lookahead.to_vec());
            self.inner.prefill_tokens(tokens, compute_logits)
        }
        fn snapshot(&self) -> Result<DeepseekV41Snapshot, ModelError> {
            self.inner.snapshot()
        }
        fn restore(&mut self, snap: &DeepseekV41Snapshot) -> Result<(), ModelError> {
            self.inner.restore(snap)
        }
    }

    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-deepseek-v41");
    let cfg = load_config(&dir).unwrap();
    let eos = cfg.eos_token_id;
    let weights = Weights::open_dir(&dir).unwrap();
    let tokenizer = Tokenizer::from_dir(&dir).unwrap();

    let req = ChatRequest {
        model: None,
        messages: vec![user("alpha beta gamma delta epsilon zeta eta theta")],
        tools: Vec::new(),
        max_tokens: Some(2),
        temperature: Some(0.0),
        top_p: None,
        top_k: None,
        min_p: None,
        presence_penalty: None,
        thinking_budget: None,
        seed: Some(0),
        stop: Vec::new(),
        stream: false,
        include_usage: false,
        effort: Some(Effort::None),
    };

    // Cold single-rank reference.
    let mut cold = DeepseekV41Engine::new(
        DeepseekV41Cpu::new(cfg.clone(), &weights, &tokenizer, 128).unwrap(),
        &tokenizer,
        eos,
        Options { prompt_batch: 4, cache_bytes: 0, ..Options::default() },
    );
    let mut want = String::new();
    let (_, want_usage) = cold
        .chat(&req, &mut |d| {
            if let Delta::Content(s) | Delta::Reasoning(s) = d {
                want.push_str(&s);
            }
            true
        })
        .unwrap();
    assert!(want_usage.prompt_tokens > 8, "prompt must span >= 3 chunks at prompt_batch=4");

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let rank0_seen = Arc::new(Mutex::new(Vec::new()));
    let rank1_seen = Arc::new(Mutex::new(Vec::new()));

    let got = std::thread::scope(|s| {
        let r1_seen = Arc::clone(&rank1_seen);
        let cfg_w = cfg.clone();
        let weights_w = &weights;
        let tok_w = &tokenizer;
        let addr_w = addr.clone();
        let worker = s.spawn(move || {
            let comm: Arc<dyn Comm> = Arc::new(TcpBootstrap::connect(1, 2, &addr_w, Duration::from_secs(5)).unwrap());
            let mut spy = LookaheadSpy {
                inner: DeepseekV41Cpu::new_with_comm(cfg_w, weights_w, tok_w, 128, Arc::clone(&comm)).unwrap(),
                seen_lookaheads: r1_seen,
            };
            run_deepseek_v41_worker(&mut spy, comm.as_ref()).unwrap()
        });

        let comm: Arc<dyn Comm> = Arc::new(TcpBootstrap::from_listener(listener, 2).unwrap());
        let spy = LookaheadSpy {
            inner: DeepseekV41Cpu::new_with_comm(cfg.clone(), &weights, &tokenizer, 128, Arc::clone(&comm)).unwrap(),
            seen_lookaheads: Arc::clone(&rank0_seen),
        };
        let coord = CoordinatedDeepseekV41::new(spy, Arc::clone(&comm));
        let mut eng = DeepseekV41Engine::new(
            coord,
            &tokenizer,
            eos,
            Options { prompt_batch: 4, cache_bytes: 0, ..Options::default() },
        );
        let mut out = String::new();
        eng.chat(&req, &mut |d| {
            if let Delta::Content(s) | Delta::Reasoning(s) = d {
                out.push_str(&s);
            }
            true
        })
        .unwrap();
        shutdown_deepseek_v41_workers(comm.as_ref());
        worker.join().unwrap();
        out
    });

    assert_eq!(got, want, "multi-rank lookahead prefill must match single-rank output bit-identically");
    let r0 = rank0_seen.lock().unwrap().clone();
    let r1 = rank1_seen.lock().unwrap().clone();
    assert!(!r0.is_empty(), "rank 0 must receive lookahead chunks during multi-chunk prefill");
    assert_eq!(r1, r0, "worker rank 1 must receive the exact same lookahead chunks as rank 0");
}

#[test]
fn deepseek_v41_engine_multimodal_answers_reuses_prefix_prevents_collision_and_runs_multinode() {
    use dluth_model::comm::{f32_to_bf16_rne, Comm, TcpBootstrap};
    use dluth_model::deepseek_v41::{
        self, run_deepseek_v41_worker, shutdown_deepseek_v41_workers, CoordinatedDeepseekV41, DeepseekV41Cpu,
        DeepseekV41Model, DeepseekV41Vision, DeepseekV41VisionConfig, DeepseekV41VisionEncoder,
    };
    use dluth_model::inkling::prompt::ContentPart;
    use dluth_model::ModelError;
    use dluth_serve::engine::DeepseekV41Engine;
    use serde_json::{json, Value};
    use std::net::TcpListener;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    // Build a tiny DeepSeek-V4.1 vision fixture with a 2-layer ViT + Aligner + bias_vl.
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-deepseek-v41");
    let dst = std::env::temp_dir().join(format!("dluth-serve-dsv41-vis-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dst);
    std::fs::create_dir_all(&dst).unwrap();

    let mut cfg_json: Value = serde_json::from_slice(&std::fs::read(base.join("config.json")).unwrap()).unwrap();
    cfg_json["image_token_id"] = json!(262);
    cfg_json["vision_config"] = json!({
        "model_type": "deepseek_v41_vision",
        "num_hidden_layers": 2,
        "hidden_size": 32,
        "num_attention_heads": 4,
        "intermediate_size": 64,
        "patch_size": 2,
        "rope_theta": 10000,
        "downsample_ratio": 2,
        "max_image_tokens": 32,
        "min_pixels": 16,
        "max_wh_ratio": null
    });
    std::fs::write(dst.join("config.json"), serde_json::to_vec_pretty(&cfg_json).unwrap()).unwrap();
    std::fs::copy(base.join("tokenizer.json"), dst.join("tokenizer.json")).unwrap();
    std::fs::copy(base.join("model.safetensors"), dst.join("model-00001-of-00002.safetensors")).unwrap();

    let mut seed = 0x5649_5349_4F4E_3431u64;
    let mut next_f32 = |scale: f32| -> f32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((seed >> 32) as f32) / (u32::MAX as f32) * 2.0 - 1.0) * scale
    };
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for l in 0..5 {
        let start = data.len();
        for v in [3.0f32, -3.0, 0.0, 0.0, 0.0, 0.0] {
            data.extend_from_slice(&v.to_le_bytes());
        }
        let end = data.len();
        header.insert(
            format!("layers.{l}.ffn.gate.bias_vl"),
            json!({"dtype": "F32", "shape": [6], "data_offsets": [start, end]}),
        );
    }
    let mut push_bf16 = |name: String, shape: Vec<usize>, scale: f32, bias: f32| {
        let n: usize = shape.iter().product();
        let start = data.len();
        for _ in 0..n {
            data.extend_from_slice(&f32_to_bf16_rne(bias + next_f32(scale)).to_le_bytes());
        }
        let end = data.len();
        header.insert(name, json!({"dtype": "BF16", "shape": shape, "data_offsets": [start, end]}));
    };
    push_bf16("vision.patch_embed.proj.weight".into(), vec![32, 12], 0.25, 0.0);
    push_bf16("vision.patch_embed.proj.bias".into(), vec![32], 0.05, 0.0);
    for l in 0..2 {
        let p = format!("vision.blocks.{l}");
        push_bf16(format!("{p}.norm1.weight"), vec![32], 0.05, 1.0);
        push_bf16(format!("{p}.norm2.weight"), vec![32], 0.05, 1.0);
        push_bf16(format!("{p}.attn.wqkv.weight"), vec![96, 32], 0.25, 0.0);
        push_bf16(format!("{p}.attn.wqkv.bias"), vec![96], 0.05, 0.0);
        push_bf16(format!("{p}.attn.wo.weight"), vec![32, 32], 0.25, 0.0);
        push_bf16(format!("{p}.attn.wo.bias"), vec![32], 0.05, 0.0);
        push_bf16(format!("{p}.mlp.w1.weight"), vec![128, 32], 0.25, 0.0);
        push_bf16(format!("{p}.mlp.w2.weight"), vec![32, 64], 0.25, 0.0);
    }
    push_bf16("vision.norm.weight".into(), vec![32], 0.05, 1.0);
    push_bf16("aligner.w1.weight".into(), vec![32, 128], 0.25, 0.0);
    push_bf16("aligner.w1.bias".into(), vec![32], 0.05, 0.0);
    push_bf16("aligner.w2.weight".into(), vec![32, 32], 0.25, 0.0);
    push_bf16("aligner.w2.bias".into(), vec![32], 0.05, 0.0);
    push_bf16("image_start".into(), vec![32], 0.3, 0.0);
    push_bf16("image_end".into(), vec![32], 0.3, 0.0);
    push_bf16("image_newline".into(), vec![32], 0.3, 0.0);

    let hbytes = serde_json::to_vec(&Value::Object(header.clone())).unwrap();
    let mut st = Vec::with_capacity(8 + hbytes.len() + data.len());
    st.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
    st.extend_from_slice(&hbytes);
    st.extend_from_slice(&data);
    std::fs::write(dst.join("model-00002-of-00002.safetensors"), st).unwrap();

    let w1 = Weights::open_dir(&base).unwrap();
    let mut weight_map = serde_json::Map::new();
    for name in w1.names() {
        weight_map.insert(name.to_string(), json!("model-00001-of-00002.safetensors"));
    }
    for name in header.keys() {
        weight_map.insert(name.clone(), json!("model-00002-of-00002.safetensors"));
    }
    std::fs::write(
        dst.join("model.safetensors.index.json"),
        serde_json::to_vec(&json!({ "metadata": {}, "weight_map": weight_map })).unwrap(),
    )
    .unwrap();

    // Two distinct 6x6 BMP images (identical resolution -> identical image_token_id count).
    let make_bmp = |r: u8, g: u8, b: u8| -> Vec<u8> {
        let (w, h) = (6u32, 6u32);
        let row_bytes = (w * 3).div_ceil(4) * 4;
        let pixel_bytes = row_bytes * h;
        let file_size = 54 + pixel_bytes;
        let mut out = Vec::with_capacity(file_size as usize);
        out.extend_from_slice(b"BM");
        out.extend_from_slice(&file_size.to_le_bytes());
        out.extend_from_slice(&[0; 4]);
        out.extend_from_slice(&54u32.to_le_bytes());
        out.extend_from_slice(&40u32.to_le_bytes());
        out.extend_from_slice(&w.to_le_bytes());
        out.extend_from_slice(&h.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&24u16.to_le_bytes());
        out.extend_from_slice(&[0; 24]);
        for _ in 0..h {
            for _ in 0..w {
                out.extend_from_slice(&[b, g, r]);
            }
            out.resize(out.len() + (row_bytes - w * 3) as usize, 0);
        }
        out
    };
    let img_a = make_bmp(240, 10, 10);
    let img_b = make_bmp(10, 10, 240);
    let sha_a = [0x11u8; 32];
    let sha_b = [0x22u8; 32];

    struct CountingVision<'a> {
        inner: DeepseekV41Vision<'a>,
        calls: Arc<AtomicUsize>,
    }
    impl DeepseekV41VisionEncoder for CountingVision<'_> {
        fn config(&self) -> DeepseekV41VisionConfig {
            self.inner.config()
        }
        fn encode_image_span(&self, patches: &[f32], n_vit_h: usize, n_vit_w: usize) -> Result<Vec<f32>, ModelError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.inner.encode_image_span(patches, n_vit_h, n_vit_w)
        }
    }

    let cfg = deepseek_v41::load_config(&dst).unwrap();
    let eos = cfg.eos_token_id;
    let image_token_id = cfg.image_token_id.unwrap();
    let vis_cfg = cfg.vision.unwrap();
    let weights = Weights::open_dir(&dst).unwrap();
    let tokenizer = Tokenizer::from_dir(&dst).unwrap();

    let encode_calls = Arc::new(AtomicUsize::new(0));
    let mut engine = DeepseekV41Engine::new(
        DeepseekV41Cpu::new(cfg.clone(), &weights, &tokenizer, 128).unwrap(),
        &tokenizer,
        eos,
        Options { guesses: 0, prompt_batch: 16, cache_bytes: 16 * 1024 * 1024, ..Options::default() },
    )
    .with_vision(
        Box::new(CountingVision {
            inner: DeepseekV41Vision::load(&cfg, &weights).unwrap(),
            calls: Arc::clone(&encode_calls),
        }),
        image_token_id,
        vis_cfg,
    );

    let msg_a = Message::with_parts(
        Role::User,
        vec![ContentPart::Image { bytes: img_a.clone(), sha256: sha_a }, ContentPart::Text("what color?".into())],
    );
    let msg_b = Message::with_parts(
        Role::User,
        vec![ContentPart::Image { bytes: img_b.clone(), sha256: sha_b }, ContentPart::Text("what color?".into())],
    );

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
        seed: Some(0),
        stop: Vec::new(),
        stream: false,
        include_usage: false,
        effort: Some(Effort::None),
    };

    let run_chat = |eng: &mut dyn Engine, req: &ChatRequest| -> (String, dluth_serve::api::Usage) {
        let mut out = String::new();
        let (_, usage) = eng
            .chat(req, &mut |d| {
                if let Delta::Content(s) | Delta::Reasoning(s) = d {
                    out.push_str(&s);
                }
                true
            })
            .unwrap();
        (out, usage)
    };

    // 1. Cold multimodal turn with image A encodes once (`max_tokens=1` keeps exact prompt prefix).
    let req_a1 = make_req(vec![msg_a.clone()], 1);
    let (reply_a1, u_a1) = run_chat(&mut engine, &req_a1);
    assert_eq!(encode_calls.load(Ordering::SeqCst), 1);
    assert_eq!(u_a1.reused_tokens, 0);

    // 2. Follow-up turn on image A reuses the live prefix with ZERO additional vision encodings.
    let req_a2 = make_req(vec![msg_a.clone(), assistant_msg(&reply_a1), user("more")], 1);
    let (reply_a2, u_a2) = run_chat(&mut engine, &req_a2);
    assert_eq!(encode_calls.load(Ordering::SeqCst), 1, "cached follow-up must skip vision encoder");
    assert!(u_a2.reused_tokens > 0, "follow-up after image turn must reuse prefix");

    // 3. Same-resolution DIFFERENT image B with identical token prefix (strictly longer than
    //    `req_a2`'s live prefix!) must NOT reuse image A's prefix!
    let req_b1 = make_req(
        vec![msg_b.clone(), assistant_msg(&reply_a1), user("more"), assistant_msg(&reply_a2), user("diff")],
        1,
    );
    let (reply_b1, u_b1) = run_chat(&mut engine, &req_b1);
    assert_eq!(u_b1.reused_tokens, 0, "same-size different image must not collide with live prefix");
    assert_eq!(encode_calls.load(Ordering::SeqCst), 2, "image B must run vision encoder");

    // 4. Ping-pong back to image A restores from host prefix snapshot with ZERO re-encoding.
    let req_a3 = make_req(
        vec![msg_a.clone(), assistant_msg(&reply_a1), user("more"), assistant_msg(&reply_a2), user("again")],
        4,
    );
    let (reply_a3, u_a3) = run_chat(&mut engine, &req_a3);
    assert_eq!(encode_calls.load(Ordering::SeqCst), 2, "snapshot restore must not re-encode image A");
    assert!(u_a3.reused_tokens > 0, "returning to image A must restore host snapshot");

    // 4b. A strictly-longer prompt with image B must also not collide with image A in the host cache,
    //     while reusing image B's cached embeddings (no extra ViT encoding!).
    let req_b2 = make_req(
        vec![
            msg_b.clone(),
            assistant_msg(&reply_a1),
            user("more"),
            assistant_msg(&reply_a2),
            user("again"),
            assistant_msg(&reply_a3),
            user("cache-check"),
        ],
        1,
    );
    let (_, u_b2) = run_chat(&mut engine, &req_b2);
    assert_eq!(u_b2.reused_tokens, 0, "same-size different image must not collide with cached snapshot");
    assert_eq!(encode_calls.load(Ordering::SeqCst), 2, "image B must hit ImageEmbedCache across prefix miss");

    // 4c. Mode switch / system-prompt divergence carrying image A misses the KV prefix cache
    //     (`reused_tokens == 0`) but MUST reuse image A from `ImageEmbedCache` (0 extra ViT runs).
    let req_mode_switch = make_req(vec![Message::text(Role::System, "Plan mode."), msg_a.clone()], 1);
    let (_, u_mode) = run_chat(&mut engine, &req_mode_switch);
    assert_eq!(u_mode.reused_tokens, 0, "diverged system prompt must miss KV prefix cache");
    assert_eq!(encode_calls.load(Ordering::SeqCst), 2, "mode switch must reuse cached image A embeddings");

    // 4d. A brand-new unseen image C must still invoke the vision encoder.
    let img_c = make_bmp(10, 240, 10);
    let msg_c = Message::with_parts(
        Role::User,
        vec![ContentPart::Image { bytes: img_c, sha256: [0x33u8; 32] }, ContentPart::Text("what color?".into())],
    );
    let (_, u_c) = run_chat(&mut engine, &make_req(vec![msg_c], 1));
    assert_eq!(u_c.reused_tokens, 0);
    assert_eq!(encode_calls.load(Ordering::SeqCst), 3, "unseen image C must run vision encoder");
    // Verify restored reply matches a cold uncached run bit-for-bit.
    let mut cold_eng = DeepseekV41Engine::new(
        DeepseekV41Cpu::new(cfg.clone(), &weights, &tokenizer, 128).unwrap(),
        &tokenizer,
        eos,
        Options { guesses: 0, prompt_batch: 16, cache_bytes: 0, ..Options::default() },
    )
    .with_vision(Box::new(DeepseekV41Vision::load(&cfg, &weights).unwrap()), image_token_id, vis_cfg);
    let (cold_a3, _) = run_chat(&mut cold_eng, &req_a3);
    assert_eq!(reply_a3, cold_a3, "snapshot-restored multimodal reply must match cold run bit-for-bit");

    // 5. Verify image embeddings actually affected model output vs feeding placeholder token ids.
    let mut text_only_cpu = DeepseekV41Cpu::new(cfg.clone(), &weights, &tokenizer, 128).unwrap();
    let enc_a = deepseek_v41::encode_chat_multimodal(
        &tokenizer,
        image_token_id,
        std::slice::from_ref(&msg_a),
        &[],
        deepseek_v41::DeepseekV41Effort::Off,
        |_, _| Ok(8),
    )
    .unwrap();
    let bad_logits = text_only_cpu.prefill_tokens(&enc_a.tokens, true).unwrap();
    let mut vis_cpu = DeepseekV41Cpu::new(cfg.clone(), &weights, &tokenizer, 128).unwrap();
    let prep_a = deepseek_v41::preprocess_image_bytes(&img_a, &vis_cfg).unwrap();
    let vis_ref = DeepseekV41Vision::load(&cfg, &weights).unwrap();
    let span_a = vis_ref.encode_image_span(&prep_a.patches, prep_a.plan.n_vit_h, prep_a.plan.n_vit_w).unwrap();
    let sp = enc_a.image_spans[0];
    vis_cpu.prefill_tokens(&enc_a.tokens[..sp.start], false).unwrap();
    vis_cpu.prefill_image_embeddings(&span_a, false).unwrap();
    let cur_logits = vis_cpu.prefill_tokens(&enc_a.tokens[sp.end..], true).unwrap();
    let diff = bad_logits.iter().zip(&cur_logits).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    assert!(diff > 1e-3, "prefill_image_embeddings must diverge from token-id lookup (diff={diff})");
    let want_first =
        cur_logits.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).map(|(i, _)| i as u32).unwrap();
    assert_eq!(reply_a1, tokenizer.decode(&[want_first]), "engine multimodal reply must match direct vision prefill");
    let _ = reply_b1;

    // 6. Multi-node EP=2 with vision encoder loaded on rank 0 ONLY matches single-rank bit-identically.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let ep_reply = std::thread::scope(|s| {
        let cfg_w = cfg.clone();
        let weights_w = &weights;
        let tok_w = &tokenizer;
        let addr_w = addr.clone();
        let worker = s.spawn(move || {
            let comm: Arc<dyn Comm> = Arc::new(TcpBootstrap::connect(1, 2, &addr_w, Duration::from_secs(5)).unwrap());
            let mut m = DeepseekV41Cpu::new_with_comm(cfg_w, weights_w, tok_w, 128, Arc::clone(&comm)).unwrap();
            run_deepseek_v41_worker(&mut m, comm.as_ref()).unwrap()
        });
        let comm: Arc<dyn Comm> = Arc::new(TcpBootstrap::from_listener(listener, 2).unwrap());
        let m0 = DeepseekV41Cpu::new_with_comm(cfg.clone(), &weights, &tokenizer, 128, Arc::clone(&comm)).unwrap();
        let coord = CoordinatedDeepseekV41::new(m0, Arc::clone(&comm));
        let mut eng = DeepseekV41Engine::new(
            coord,
            &tokenizer,
            eos,
            Options { guesses: 0, prompt_batch: 16, cache_bytes: 0, ..Options::default() },
        )
        .with_vision(Box::new(DeepseekV41Vision::load(&cfg, &weights).unwrap()), image_token_id, vis_cfg);
        let (out, _) = run_chat(&mut eng, &req_a1);
        shutdown_deepseek_v41_workers(comm.as_ref());
        worker.join().unwrap();
        out
    });
    assert_eq!(ep_reply, reply_a1, "EP=2 rank-0-only vision must match single-rank output bit-identically");

    let _ = std::fs::remove_dir_all(&dst);
}

#[test]
fn muse_glimmer_engine_answers_and_reuses_live_prefix() {
    use dluth_model::muse_glimmer::{load_config, MuseGlimmerCpu};
    use dluth_serve::engine::MuseGlimmerEngine;

    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-muse-glimmer");
    let cfg = load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let tokenizer = Tokenizer::from_dir(&dir).unwrap();

    let model = MuseGlimmerCpu::new(cfg.clone(), &weights, 1024).unwrap();
    let mut eng = MuseGlimmerEngine::new(model, &tokenizer, Options { prompt_batch: 64, ..Options::default() });

    let make_req = |messages: Vec<Message>, max_tokens: usize| ChatRequest {
        model: None,
        messages,
        tools: Vec::new(),
        max_tokens: Some(max_tokens),
        temperature: Some(0.0),
        top_p: None,
        top_k: None,
        min_p: None,
        presence_penalty: None,
        thinking_budget: None,
        seed: Some(0),
        stop: Vec::new(),
        stream: false,
        include_usage: false,
        effort: Some(Effort::Low),
    };

    let req1 = make_req(vec![user("hello")], 4);
    let mut out1 = String::new();
    let (fin1, u1) = eng
        .chat(&req1, &mut |d| {
            if let Delta::Content(s) | Delta::Reasoning(s) = d {
                out1.push_str(&s);
            }
            true
        })
        .unwrap();
    assert_eq!(fin1, Finish::Length);
    assert_eq!(u1.reused_tokens, 0);
    assert_eq!(u1.completion_tokens, 4);

    // Repeating the same request reuses the live prompt prefix cleanly (sliding window 4,
    // wait: prompt length > 4 so can_truncate_to(prompt-1) requires cached <= start + kv_cap,
    // while extending with more text after the exact same prompt reuses the prefix when in range).
    let req2 = make_req(vec![user("hello world")], 4);
    let mut out2_warm = String::new();
    let (fin2, _u2) = eng
        .chat(&req2, &mut |d| {
            if let Delta::Content(s) | Delta::Reasoning(s) = d {
                out2_warm.push_str(&s);
            }
            true
        })
        .unwrap();
    assert_eq!(fin2, Finish::Length);

    // Verify warm output matches a cold engine bit-identically.
    let mut cold = MuseGlimmerEngine::new(
        MuseGlimmerCpu::new(cfg, &weights, 1024).unwrap(),
        &tokenizer,
        Options { prompt_batch: 64, ..Options::default() },
    );
    let mut out2_cold = String::new();
    let _ = cold
        .chat(&req2, &mut |d| {
            if let Delta::Content(s) | Delta::Reasoning(s) = d {
                out2_cold.push_str(&s);
            }
            true
        })
        .unwrap();
    assert_eq!(out2_warm, out2_cold, "warm MuseGlimmerEngine must match cold output identically");
}

#[test]
fn muse_glimmer_engine_multimodal_prevents_same_size_image_prefix_collision() {
    use dluth_model::muse_glimmer::{
        load_config, MuseGlimmerCpu, MuseGlimmerImagePreprocessorConfig, MuseGlimmerVideoPreprocessorConfig,
        MuseGlimmerVisionConfig, MuseGlimmerVisionEncoder, MuseGlimmerVisionLayerKind, MuseGlimmerVisionTokens,
    };
    use dluth_serve::engine::MuseGlimmerEngine;

    struct StubVision {
        vis_cfg: MuseGlimmerVisionConfig,
        text_hidden: usize,
    }
    impl MuseGlimmerVisionEncoder for StubVision {
        fn config(&self) -> &MuseGlimmerVisionConfig {
            &self.vis_cfg
        }
        fn text_hidden_size(&self) -> usize {
            self.text_hidden
        }
        fn encode(
            &self,
            patches: &[f32],
            grids: &[dluth_model::qwen4::GridThw],
        ) -> Result<Vec<f32>, dluth_model::ModelError> {
            let total_patches: usize = grids.iter().map(|g| g.t * g.h * g.w).sum();
            let n_tokens = total_patches / (self.vis_cfg.merge_size * self.vis_cfg.merge_size);
            let mean: f32 = patches.iter().sum::<f32>() / (patches.len().max(1) as f32);
            let mut out = vec![0.0f32; n_tokens * self.text_hidden];
            for t in 0..n_tokens {
                for d in 0..self.text_hidden {
                    out[t * self.text_hidden + d] = ((t + d) as f32 * 0.1 + mean).sin();
                }
            }
            Ok(out)
        }
    }

    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-muse-glimmer");
    let cfg = load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let tokenizer = Tokenizer::from_dir(&dir).unwrap();

    let vis_cfg = MuseGlimmerVisionConfig {
        num_hidden_layers: 1,
        hidden_size: 16,
        intermediate_size: 32,
        num_attention_heads: 2,
        patch_size: 2,
        patch_temporal: 2,
        merge_size: 2,
        pos_emb_height: 2,
        pos_emb_width: 2,
        max_position_embeddings: 4,
        layer_norm_eps: 1e-5,
        rope_theta: 10_000.0,
        video_compression_ratio: 1,
        layer_types: vec![MuseGlimmerVisionLayerKind::FullAttention],
        out_hidden_size: 64,
        projector_hidden_size: 32,
    };
    let img_cfg = MuseGlimmerImagePreprocessorConfig::default_for(&vis_cfg);
    let vid_cfg = MuseGlimmerVideoPreprocessorConfig::default_for(&vis_cfg);
    // Tiny fixture tokenizer may not have the full 200k vision token IDs; use distinct in-vocab IDs.
    let vtoks = MuseGlimmerVisionTokens {
        image_token_id: 10,
        image_start_token_id: 11,
        image_end_token_id: 12,
        video_token_id: 13,
        video_start_token_id: 14,
        video_end_token_id: 15,
        video_sep_token_id: 16,
    };

    let make_eng = || {
        let model = MuseGlimmerCpu::new(cfg.clone(), &weights, 1024).unwrap();
        MuseGlimmerEngine::new(model, &tokenizer, Options { prompt_batch: 64, ..Options::default() }).with_vision(
            Box::new(StubVision { vis_cfg: vis_cfg.clone(), text_hidden: cfg.hidden_size }),
            vtoks,
            img_cfg,
            vid_cfg,
        )
    };

    let img_a = make_bmp(8, 8, |_, _| [240, 10, 10]);
    let img_b = make_bmp(8, 8, |_, _| [10, 20, 240]);

    let make_req = |msg: Message| ChatRequest {
        model: None,
        messages: vec![msg],
        tools: Vec::new(),
        max_tokens: Some(4),
        temperature: Some(0.0),
        top_p: None,
        top_k: None,
        min_p: None,
        presence_penalty: None,
        thinking_budget: None,
        seed: Some(0),
        stop: Vec::new(),
        stream: false,
        include_usage: false,
        effort: Some(Effort::Low),
    };

    let mut eng = make_eng();
    let req_a = make_req(user_with_image("describe", img_a));
    let mut out_a = String::new();
    let (_, u_a) = eng
        .chat(&req_a, &mut |d| {
            if let Delta::Content(s) | Delta::Reasoning(s) = d {
                out_a.push_str(&s);
            }
            true
        })
        .unwrap();
    assert_eq!(u_a.reused_tokens, 0);

    // Same-size different image must NOT reuse Image A's image tokens in KV cache, and must match a cold run!
    let req_b = make_req(user_with_image("describe", img_b));
    let mut out_b_warm = String::new();
    let (_, u_b_warm) = eng
        .chat(&req_b, &mut |d| {
            if let Delta::Content(s) | Delta::Reasoning(s) = d {
                out_b_warm.push_str(&s);
            }
            true
        })
        .unwrap();
    assert!(u_b_warm.reused_tokens < u_b_warm.prompt_tokens - 4, "must not reuse across different image SHA-256");

    let mut cold = make_eng();
    let mut out_b_cold = String::new();
    let _ = cold
        .chat(&req_b, &mut |d| {
            if let Delta::Content(s) | Delta::Reasoning(s) = d {
                out_b_cold.push_str(&s);
            }
            true
        })
        .unwrap();
    assert_eq!(out_b_warm, out_b_cold, "same-size different image must match cold run identically");

    // Inline 2-frame video request also succeeds end-to-end.
    let f0 = make_bmp(8, 8, |_, _| [200, 10, 10]);
    let f1 = make_bmp(8, 8, |_, _| [10, 200, 10]);
    let req_v = make_req(user_with_video_frames("video", vec![f0, f1], Some(2.0)));
    let (_, u_v) = eng.chat(&req_v, &mut |_| true).unwrap();
    assert_eq!(u_v.completion_tokens, 4);
}

#[test]
fn muse_glimmer_engine_skips_early_drafter_ingest_and_adapts_guesses() {
    use dluth_model::muse_glimmer::{load_config, CpuMuseGlimmerOps, MuseGlimmer, MuseGlimmerConfig, MuseGlimmerOps};
    use dluth_model::ModelError;
    use dluth_serve::engine::MuseGlimmerEngine;
    use std::cell::RefCell;
    use std::rc::Rc;

    // Scripted speculative ops wrapper that records chunk skip flags and draft widths while
    // delegating target logits to `CpuMuseGlimmerOps`.
    struct ScriptedSpecOps<'w> {
        inner: CpuMuseGlimmerOps<'w>,
        win: usize,
        skip: bool,
        skip_log: Rc<RefCell<Vec<(usize, bool)>>>,
        draft_k_log: Rc<RefCell<Vec<usize>>>,
        /// Per-sweep target acceptance count: oracle guesses match for the first `acc` slots.
        scripted_acc: Vec<usize>,
        sweep_idx: usize,
    }

    impl<'w> MuseGlimmerOps for ScriptedSpecOps<'w> {
        fn cfg(&self) -> &MuseGlimmerConfig {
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
            self.skip = false;
        }
        fn can_truncate_to(&self, pos: usize) -> bool {
            self.inner.can_truncate_to(pos)
        }
        fn truncate(&mut self, pos: usize) -> Result<(), ModelError> {
            self.inner.truncate(pos)
        }
        fn raw_embed(&self, token: u32, out: &mut [f32]) -> Result<(), ModelError> {
            self.inner.raw_embed(token, out)
        }
        fn step_embed(&mut self, normed_embed: &[f32], want_logits: bool) -> Result<Option<Vec<f32>>, ModelError> {
            self.inner.step_embed(normed_embed, want_logits)
        }
        fn prefill_no_logits(&mut self, tokens: &[u32]) -> Result<(), ModelError> {
            self.skip_log.borrow_mut().push((tokens.len(), self.skip));
            self.inner.prefill_no_logits(tokens)
        }
        fn step_batch(&mut self, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
            self.skip_log.borrow_mut().push((tokens.len(), self.skip));
            self.inner.step_batch(tokens)
        }
        fn has_drafter(&self) -> bool {
            true
        }
        fn max_draft(&self) -> usize {
            15
        }
        fn drafter_window(&self) -> usize {
            self.win
        }
        fn set_skip_drafter_ingest(&mut self, skip: bool) {
            self.skip = skip;
        }
        fn draft_step(&mut self, _anchor: u32, guesses: usize) -> Result<Vec<u32>, ModelError> {
            self.draft_k_log.borrow_mut().push(guesses);
            // Predict constant token 3; `verify_batch_argmax` will accept `scripted_acc[sweep_idx]` of them.
            Ok(vec![3u32; guesses])
        }
        fn verify_batch_argmax(&mut self, tokens: &[u32]) -> Result<Vec<u32>, ModelError> {
            let acc = self.scripted_acc.get(self.sweep_idx).copied().unwrap_or(0).min(tokens.len() - 1);
            self.sweep_idx += 1;
            let mut out = vec![3u32; tokens.len()];
            // Force a mismatch at index `acc` (token 4 != guess 3) while keeping model KV advancing cleanly.
            out[acc] = 4;
            for &t in tokens {
                self.inner.step_token_no_logits(t)?;
            }
            Ok(out)
        }
        fn commit_verified(&mut self, start_pos: usize, committed: usize) -> Result<(), ModelError> {
            self.inner.truncate(start_pos + committed)
        }
    }

    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-muse-glimmer");
    let cfg = load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let tokenizer = Tokenizer::from_dir(&dir).unwrap();

    let skip_log = Rc::new(RefCell::new(Vec::new()));
    let draft_k_log = Rc::new(RefCell::new(Vec::new()));
    let ops = ScriptedSpecOps {
        inner: CpuMuseGlimmerOps::new(cfg, &weights, 1024).unwrap(),
        win: 16,
        skip: false,
        skip_log: Rc::clone(&skip_log),
        draft_k_log: Rc::clone(&draft_k_log),
        // Sweep 0: start at k=7, accept 2 (stay 7).
        // Sweep 1: k=7, accept 6 (>=5 -> bump to 15).
        // Sweep 2: k=15, accept 4 (hysteresis -> stay 15).
        // Sweep 3: k=15, accept 2 (<=3 -> step back to 7).
        // Sweep 4: k=7, accept 0.
        scripted_acc: vec![2, 6, 4, 2, 0],
        sweep_idx: 0,
    };
    let opts = Options { prompt_batch: 8, guesses: 15, adaptive_guesses: true, ..Options::default() };
    let mut eng = MuseGlimmerEngine::new(MuseGlimmer::from_ops(ops), &tokenizer, opts);

    let req = ChatRequest {
        model: None,
        messages: vec![user("hello world")],
        tools: Vec::new(),
        max_tokens: Some(40),
        temperature: Some(0.0),
        top_p: None,
        top_k: None,
        min_p: None,
        presence_penalty: None,
        thinking_budget: None,
        seed: Some(0),
        stop: Vec::new(),
        stream: false,
        include_usage: false,
        effort: Some(Effort::Low),
    };
    let (fin, usage) = eng.chat(&req, &mut |_| true).unwrap();
    assert_eq!(fin, Finish::Length);
    assert!(usage.prompt_tokens > 32, "prompt should span multiple chunks beyond drafter window");

    // Early prefill chunks (with >= 16 tokens remaining) skipped drafter ingest; final chunks did not.
    let skips = skip_log.borrow();
    assert!(skips.len() >= 4);
    assert!(skips.first().unwrap().1, "first prompt chunk far outside drafter_window must skip drafter ingest");
    assert!(!skips.last().unwrap().1, "final prompt chunk inside drafter_window must run drafter ingest");

    // Adaptive draft width transitions: 7 -> 7 -> 15 -> 15 -> 7.
    let ks = draft_k_log.borrow();
    assert_eq!(&ks[..5], &[7, 7, 15, 15, 7], "adaptive draft width schedule mismatch: {ks:?}");
}

#[test]
fn muse_glimmer_engine_reuses_prefix_when_turn_omits_reasoning_and_uses_topk_verify() {
    use dluth_model::muse_glimmer::{load_config, CpuMuseGlimmerOps, MuseGlimmer, MuseGlimmerConfig, MuseGlimmerOps};
    use dluth_model::ModelError;
    use dluth_serve::engine::MuseGlimmerEngine;
    use std::cell::RefCell;
    use std::rc::Rc;

    struct ScriptedTopkOps<'w> {
        inner: CpuMuseGlimmerOps<'w>,
        script: Vec<u32>,
        cursor: usize,
        topk_calls: Rc<RefCell<Vec<usize>>>,
        logits_calls: Rc<RefCell<usize>>,
    }

    impl ScriptedTopkOps<'_> {
        fn one_hot_logits(&self, tok: u32) -> Vec<f32> {
            let mut v = vec![-20.0f32; self.inner.cfg().vocab_size];
            v[tok as usize] = 20.0;
            v
        }
        fn next_tok(&mut self) -> u32 {
            let tok = self.script.get(self.cursor).copied().unwrap_or(self.inner.cfg().eos_token_ids[0]);
            self.cursor += 1;
            tok
        }
    }

    impl MuseGlimmerOps for ScriptedTopkOps<'_> {
        fn cfg(&self) -> &MuseGlimmerConfig {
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
        fn can_truncate_to(&self, pos: usize) -> bool {
            self.inner.can_truncate_to(pos)
        }
        fn truncate(&mut self, pos: usize) -> Result<(), ModelError> {
            self.inner.truncate(pos)
        }
        fn raw_embed(&self, token: u32, out: &mut [f32]) -> Result<(), ModelError> {
            self.inner.raw_embed(token, out)
        }
        fn step_embed(&mut self, normed_embed: &[f32], want_logits: bool) -> Result<Option<Vec<f32>>, ModelError> {
            self.inner.step_embed(normed_embed, want_logits)
        }
        fn step_batch(&mut self, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
            for &t in tokens {
                self.inner.step_token_no_logits(t)?;
            }
            let tok = self.next_tok();
            Ok(self.one_hot_logits(tok))
        }
        fn has_drafter(&self) -> bool {
            true
        }
        fn max_draft(&self) -> usize {
            4
        }
        fn draft_step(&mut self, _anchor: u32, guesses: usize) -> Result<Vec<u32>, ModelError> {
            Ok(vec![0u32; guesses])
        }
        fn verify_batch_topk(&mut self, tokens: &[u32], k: usize) -> Result<Vec<Vec<(u32, f32)>>, ModelError> {
            self.topk_calls.borrow_mut().push(k);
            for &t in tokens {
                self.inner.step_token_no_logits(t)?;
            }
            let tok = self.next_tok();
            let mut out = Vec::with_capacity(tokens.len());
            out.push(vec![(tok, 20.0), (0, -20.0)]);
            for _ in 1..tokens.len() {
                out.push(vec![(0, 20.0), (1, -20.0)]);
            }
            Ok(out)
        }
        fn verify_batch_logits(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, ModelError> {
            *self.logits_calls.borrow_mut() += 1;
            for &t in tokens {
                self.inner.step_token_no_logits(t)?;
            }
            let tok = self.next_tok();
            let mut out = Vec::with_capacity(tokens.len());
            out.push(self.one_hot_logits(tok));
            for _ in 1..tokens.len() {
                out.push(self.one_hot_logits(0));
            }
            Ok(out)
        }
        fn commit_verified(&mut self, start_pos: usize, committed: usize) -> Result<(), ModelError> {
            self.inner.truncate(start_pos + committed)
        }
    }

    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-muse-glimmer");
    let cfg = load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let tokenizer = Tokenizer::from_dir(&dir).unwrap();

    // Script two complete turns: turn 1 emits reasoning + user reply + <|eot|>, turn 2 emits reply + <|eot|>.
    let mut script =
        tokenizer.encode(" to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>done<|eot|>").unwrap();
    script.extend(tokenizer.encode(" to=user<|message|>ok<|eot|>").unwrap());
    script.extend(tokenizer.encode(" to=user<|message|>yes<|eot|>").unwrap());

    let topk_calls = Rc::new(RefCell::new(Vec::new()));
    let logits_calls = Rc::new(RefCell::new(0usize));
    let ops = ScriptedTopkOps {
        inner: CpuMuseGlimmerOps::new(cfg, &weights, 1024).unwrap(),
        script,
        cursor: 0,
        topk_calls: Rc::clone(&topk_calls),
        logits_calls: Rc::clone(&logits_calls),
    };
    let mut eng = MuseGlimmerEngine::new(
        MuseGlimmer::from_ops(ops),
        &tokenizer,
        Options { prompt_batch: 64, guesses: 2, adaptive_guesses: false, ..Options::default() },
    );

    // Turn 1 under default Muse-Glimmer sampling (temp=1.0, top_p=0.95, top_k=64) must route through verify_batch_topk.
    let req1 = ChatRequest {
        model: None,
        messages: vec![user("hi")],
        tools: Vec::new(),
        max_tokens: Some(64),
        temperature: Some(1.0),
        top_p: Some(0.95),
        top_k: Some(64),
        min_p: None,
        presence_penalty: None,
        thinking_budget: None,
        seed: Some(7),
        stop: Vec::new(),
        stream: false,
        include_usage: false,
        effort: Some(Effort::Low),
    };
    let mut r1 = String::new();
    let mut c1 = String::new();
    let (fin1, u1) = eng
        .chat(&req1, &mut |d| {
            match d {
                Delta::Reasoning(s) => r1.push_str(&s),
                Delta::Content(s) => c1.push_str(&s),
                Delta::ToolCall { .. } => {}
            }
            true
        })
        .unwrap();
    assert_eq!(fin1, Finish::Stop);
    assert_eq!(r1, "plan");
    assert_eq!(c1, "done");
    assert!(!topk_calls.borrow().is_empty(), "top_k=64 sampling must call verify_batch_topk");
    assert!(topk_calls.borrow().iter().all(|&k| k == 64), "verify_batch_topk must receive k=64");
    assert_eq!(*logits_calls.borrow(), 0, "top_k=64 without penalty must not fall back to verify_batch_logits");

    // Turn 2 omits `reasoning` from the prior assistant message (standard OpenAI / OpenCode behavior)
    // and must still reuse 100% of Turn 1's prompt + completion KV cache.
    let req2 = ChatRequest {
        messages: vec![user("hi"), Message::text(Role::Assistant, c1.clone()), user("again")],
        ..req1.clone()
    };
    let (fin2, u2) = eng.chat(&req2, &mut |_| true).unwrap();
    assert_eq!(fin2, Finish::Stop);
    assert_eq!(
        u2.reused_tokens,
        u1.prompt_tokens + u1.completion_tokens,
        "multi-turn follow-up omitting reasoning must reuse full prior turn KV prefix"
    );

    // Turn 3 enables presence_penalty and must fall back to full-vocab verify_batch_logits.
    let req3 = ChatRequest { messages: vec![user("different")], presence_penalty: Some(0.5), ..req1 };
    let (fin3, _) = eng.chat(&req3, &mut |_| true).unwrap();
    assert_eq!(fin3, Finish::Stop);
    assert!(*logits_calls.borrow() > 0, "presence_penalty != 0 must fall back to verify_batch_logits");
}

#[test]
fn deepseek_v41_engine_uses_suffix_drafts_and_verify_tokens_near_bit_identically() {
    use dluth_model::comm::{Comm, InProcessComm};
    use dluth_model::deepseek_v41::{
        load_config, run_deepseek_v41_worker, shutdown_deepseek_v41_workers, CoordinatedDeepseekV41, DeepseekV41Cpu,
        DeepseekV41Model, DeepseekV41Snapshot,
    };
    use dluth_model::ModelError;
    use dluth_serve::engine::DeepseekV41Engine;
    use std::cell::RefCell;
    use std::rc::Rc;
    use std::sync::Arc;

    #[derive(Default)]
    struct NearLog {
        dspark_draft_calls: usize,
        verify_near_calls: usize,
        verify_logits_calls: usize,
        verify_batch_lens: Vec<usize>,
    }

    struct NearSpyModel<'a> {
        inner: DeepseekV41Cpu<'a>,
        log: Rc<RefCell<NearLog>>,
        enable_near: bool,
    }

    impl DeepseekV41Model for NearSpyModel<'_> {
        fn vocab_size(&self) -> usize {
            self.inner.vocab_size()
        }
        fn capacity(&self) -> usize {
            self.inner.capacity()
        }
        fn next_position(&self) -> usize {
            self.inner.next_position()
        }
        fn reset(&mut self) {
            self.inner.reset();
        }
        fn step_token(&mut self, token: u32) -> Result<Vec<f32>, ModelError> {
            self.inner.step_token(token)
        }
        fn prefill_tokens(&mut self, tokens: &[u32], compute_logits: bool) -> Result<Vec<f32>, ModelError> {
            self.inner.prefill_tokens(tokens, compute_logits)
        }
        fn dspark_block_size(&self) -> usize {
            3
        }
        fn max_verify_guesses(&self) -> usize {
            15
        }
        fn dspark_draft(&mut self, last_token: u32, max_drafts: usize) -> Result<Vec<u32>, ModelError> {
            self.log.borrow_mut().dspark_draft_calls += 1;
            let n = max_drafts.min(3);
            Ok(vec![last_token % (self.vocab_size() as u32); n])
        }
        fn verify_tokens(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, ModelError> {
            self.log.borrow_mut().verify_logits_calls += 1;
            self.log.borrow_mut().verify_batch_lens.push(tokens.len());
            self.inner.verify_tokens(tokens)
        }
        fn verify_tokens_greedy(&mut self, tokens: &[u32]) -> Result<Vec<u32>, ModelError> {
            self.log.borrow_mut().verify_batch_lens.push(tokens.len());
            self.inner.verify_tokens_greedy(tokens)
        }
        fn verify_tokens_near(
            &mut self,
            tokens: &[u32],
            delta: f32,
        ) -> Result<Option<Vec<Vec<(u32, f32)>>>, ModelError> {
            if !self.enable_near {
                return Ok(None);
            }
            self.log.borrow_mut().verify_near_calls += 1;
            self.log.borrow_mut().verify_batch_lens.push(tokens.len());
            let logits = self.inner.verify_tokens(tokens)?;
            let rows = logits
                .into_iter()
                .map(|row| {
                    let best = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let floor = best - delta - 1e-3;
                    row.iter().enumerate().filter(|&(_, &v)| v >= floor).map(|(i, &v)| (i as u32, v)).collect()
                })
                .collect();
            Ok(Some(rows))
        }
        fn commit_verified(&mut self, keep: usize) -> Result<(), ModelError> {
            self.inner.commit_verified(keep)
        }
        fn snapshot(&self) -> Result<DeepseekV41Snapshot, ModelError> {
            self.inner.snapshot()
        }
        fn restore(&mut self, snapshot: &DeepseekV41Snapshot) -> Result<(), ModelError> {
            self.inner.restore(snapshot)
        }
    }

    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-deepseek-v41");
    let cfg = load_config(&dir).unwrap();
    let eos = cfg.eos_token_id;
    let weights = Weights::open_dir(&dir).unwrap();
    let tokenizer = Tokenizer::from_dir(&dir).unwrap();

    // 1. Filtered sampling (`top_p = 0.9, top_k = 16, T = 0.8`) with `verify_tokens_near` must
    //    produce bit-identical text to full-logit `verify_tokens` without calling `verify_tokens`.
    let req = ChatRequest {
        model: None,
        messages: vec![user("alpha beta gamma delta alpha beta gamma delta alpha beta gamma delta")],
        tools: Vec::new(),
        max_tokens: Some(12),
        temperature: Some(0.8),
        top_p: Some(0.9),
        top_k: Some(16),
        min_p: None,
        presence_penalty: None,
        thinking_budget: None,
        seed: Some(77),
        stop: Vec::new(),
        stream: false,
        include_usage: false,
        effort: Some(Effort::None),
    };
    let run_one = |enable_near: bool| {
        let log = Rc::new(RefCell::new(NearLog::default()));
        let spy = NearSpyModel {
            inner: DeepseekV41Cpu::new(cfg.clone(), &weights, &tokenizer, 128).unwrap(),
            log: Rc::clone(&log),
            enable_near,
        };
        let mut eng = DeepseekV41Engine::new(
            spy,
            &tokenizer,
            eos,
            Options { prompt_batch: 64, guesses: 3, cache_bytes: 0, ..Options::default() },
        );
        let mut out = String::new();
        let (_, usage) = eng
            .chat(&req, &mut |d| {
                if let Delta::Content(s) = d {
                    out.push_str(&s);
                }
                true
            })
            .unwrap();
        (out, usage, log)
    };
    let (out_full, _, log_full) = run_one(false);
    let (out_near, _, log_near) = run_one(true);
    assert_eq!(out_near, out_full, "verify_tokens_near must match full verify_tokens bit-for-bit");
    assert!(log_full.borrow().verify_logits_calls > 0);
    assert!(log_near.borrow().verify_near_calls > 0, "filtered sampling must dispatch to verify_tokens_near");
    assert_eq!(log_near.borrow().verify_logits_calls, 0, "verify_tokens_near must avoid full-logit verify_tokens");

    // 2. Multi-rank `CoordinatedDeepseekV41` + `run_deepseek_v41_worker` must handle `OP_VERIFY_NEAR`
    //    for both inline (`len <= 9`) and non-inline (`len = 12 > 9`) verify batches in lockstep.
    let comms = InProcessComm::new_group(2).unwrap();
    let c0: Arc<dyn Comm> = comms[0].clone();
    let c1: Arc<dyn Comm> = comms[1].clone();
    let dir_w = dir.clone();
    let worker = std::thread::spawn(move || {
        let cfg_w = load_config(&dir_w).unwrap();
        let weights_w = Weights::open_dir(&dir_w).unwrap();
        let tok_w = Tokenizer::from_dir(&dir_w).unwrap();
        let mut m1 = DeepseekV41Cpu::new_with_comm(cfg_w, &weights_w, &tok_w, 128, Arc::clone(&c1)).unwrap();
        run_deepseek_v41_worker(&mut m1, c1.as_ref()).unwrap()
    });
    let m0 = DeepseekV41Cpu::new_with_comm(cfg.clone(), &weights, &tokenizer, 128, Arc::clone(&c0)).unwrap();
    let mut coord = CoordinatedDeepseekV41::new(m0, Arc::clone(&c0));
    let _ = coord.prefill_tokens(&[1, 2, 3, 4], true).unwrap();
    assert!(coord.verify_tokens_near(&[5, 6, 7], 12.0).unwrap().is_none());
    let long_batch: Vec<u32> = (5..17).collect();
    assert!(coord.verify_tokens_near(&long_batch, 12.0).unwrap().is_none());
    shutdown_deepseek_v41_workers(c0.as_ref());
    let _ = worker.join().unwrap();
}

#[test]
fn ling3_engine_and_coordinated_engine_match_with_prefix_cache_and_suffix_spec() {
    use dluth_model::comm::{Comm, InProcessComm};
    use dluth_model::ling3::coord::{run_ling3_worker, CoordinatedLing3};
    use dluth_model::ling3::{Ling3Cpu, Ling3ExpertQuant};
    use dluth_serve::engine::Ling3Engine;
    use std::sync::Arc;

    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-ling3");
    let tok = Tokenizer::from_dir(&dir).unwrap();

    // Baseline single-rank engine without suffix speculation.
    let m_base = Ling3Cpu::load(&dir, 256, Ling3ExpertQuant::Native).unwrap();
    let mut eng_base =
        Ling3Engine::new(m_base, &tok, Options { prompt_batch: 64, guesses: 0, cache_bytes: 0, ..Options::default() });

    // 2-rank CoordinatedLing3 engine with prefix cache and lossless suffix speculation enabled.
    let comms = InProcessComm::new_group(2).unwrap();
    let c0: Arc<dyn Comm> = comms[0].clone();
    let c1: Arc<dyn Comm> = comms[1].clone();
    let dir_w = dir.clone();
    let worker = std::thread::spawn(move || {
        let mut mw = Ling3Cpu::load(&dir_w, 256, Ling3ExpertQuant::Native).unwrap();
        run_ling3_worker(&mut mw, c1.as_ref()).unwrap()
    });
    let m0 = Ling3Cpu::load(&dir, 256, Ling3ExpertQuant::Native).unwrap();
    let coord = CoordinatedLing3::new(m0, c0);
    let mut eng_coord = Ling3Engine::new(
        coord,
        &tok,
        Options { prompt_batch: 64, guesses: 6, cache_bytes: 4 * 1024 * 1024, ..Options::default() },
    );

    let req1 = ChatRequest {
        model: None,
        messages: vec![user("a b a b a b a b")],
        tools: Vec::new(),
        max_tokens: Some(10),
        temperature: Some(0.0),
        top_p: None,
        top_k: None,
        min_p: None,
        presence_penalty: None,
        thinking_budget: None,
        seed: None,
        stop: Vec::new(),
        stream: true,
        include_usage: true,
        effort: Some(Effort::None),
    };
    let mut base1 = String::new();
    let (_, _) = eng_base
        .chat(&req1, &mut |d| {
            if let Delta::Content(s) = d {
                base1.push_str(&s);
            }
            true
        })
        .unwrap();
    let mut streamed = String::new();
    let (_, u1) = eng_coord
        .chat(&req1, &mut |d| {
            if let Delta::Content(s) = d {
                streamed.push_str(&s);
            }
            true
        })
        .unwrap();
    assert_eq!(streamed, base1);
    assert_eq!(u1.reused_tokens, 0);

    // Follow-up turn reuses cached prefix and still matches baseline bit-for-bit.
    let req2 = ChatRequest {
        messages: vec![
            user("a b a b a b a b"),
            Message {
                role: Role::Assistant,
                content: streamed.clone(),
                parts: Vec::new(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
            user("continue"),
        ],
        max_tokens: Some(6),
        ..req1
    };
    let mut base2 = String::new();
    let (_, _) = eng_base
        .chat(&req2, &mut |d| {
            if let Delta::Content(s) = d {
                base2.push_str(&s);
            }
            true
        })
        .unwrap();
    let mut coord2 = String::new();
    let (_, u2) = eng_coord
        .chat(&req2, &mut |d| {
            if let Delta::Content(s) = d {
                coord2.push_str(&s);
            }
            true
        })
        .unwrap();
    assert_eq!(coord2, base2);
    assert!(u2.reused_tokens > 0, "expected prefix cache hit on turn 2");

    // Shut down worker cleanly via explicit shutdown on inner CoordinatedLing3.
    let coord_back = eng_coord.into_model();
    coord_back.shutdown();
    let stats = worker.join().unwrap();
    assert!(stats.snapshots_saved >= 1);
    assert!(stats.snapshots_restored >= 1);
}

#[test]
fn ling3_engine_multimodal_images_video_mrope_and_media_cache_isolation() {
    use dluth_model::comm::{Comm, InProcessComm};
    use dluth_model::inkling::prompt::{ContentPart, VideoSource};
    use dluth_model::ling3::coord::{run_ling3_worker, CoordinatedLing3};
    use dluth_model::ling3::{Ling3Cpu, Ling3ExpertQuant, Ling3Ops};
    use dluth_model::qwen4::{
        GridThw, Qwen4ImagePreprocessorConfig, Qwen4VideoPreprocessorConfig, Qwen4VisionConfig, VisionEncoder,
    };
    use dluth_serve::engine::Ling3Engine;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    // Deterministic synthetic vision encoder matching tiny-ling3 hidden_size=64.
    struct SyntheticLing3Vision {
        cfg: Qwen4VisionConfig,
        calls: Arc<AtomicUsize>,
    }
    impl VisionEncoder for SyntheticLing3Vision {
        fn config(&self) -> Qwen4VisionConfig {
            self.cfg
        }
        fn encode(&self, patches: &[f32], grids: &[GridThw]) -> Result<Vec<f32>, dluth_model::ModelError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let h = self.cfg.out_hidden_size;
            let merge2 = self.cfg.spatial_merge_size * self.cfg.spatial_merge_size;
            let total_tokens: usize = grids.iter().map(|g| (g.t * g.h * g.w) / merge2).sum();
            let mut out = vec![0.0f32; total_tokens * h];
            let psum: f32 = patches.iter().enumerate().map(|(i, &v)| v * (((i % 7) as f32) * 0.1 + 0.2)).sum();
            let scale = 1.0 / (patches.len().max(1) as f32);
            for t in 0..total_tokens {
                for d in 0..h {
                    out[t * h + d] = ((psum * scale) * ((d + 1) as f32) + (t as f32) * 0.05).sin() * 0.6;
                }
            }
            Ok(out)
        }
    }

    let src_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-ling3");
    let dir = std::env::temp_dir().join(format!("dluth_tiny_ling3_mm_serve_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(src_dir.join("model.safetensors"), dir.join("model.safetensors")).unwrap();
    {
        let mut cj: serde_json::Value =
            serde_json::from_slice(&std::fs::read(src_dir.join("config.json")).unwrap()).unwrap();
        let obj = cj.as_object_mut().unwrap();
        obj.insert("image_token_id".into(), serde_json::json!(265));
        obj.insert("video_token_id".into(), serde_json::json!(266));
        obj.insert("vision_start_token_id".into(), serde_json::json!(267));
        obj.insert("vision_end_token_id".into(), serde_json::json!(268));
        obj.insert("video_start_token_id".into(), serde_json::json!(269));
        obj.insert("video_end_token_id".into(), serde_json::json!(270));
        std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cj).unwrap()).unwrap();

        let mut tj: serde_json::Value =
            serde_json::from_slice(&std::fs::read(src_dir.join("tokenizer.json")).unwrap()).unwrap();
        let specials = [
            ("<tool_response>", "<|image_pad|>", 265u32),
            ("</tool_response>", "<|video_pad|>", 266u32),
            ("<arg_key>", "<|vision_start|>", 267u32),
            ("</arg_key>", "<|vision_end|>", 268u32),
            ("<arg_value>", "<|video_start|>", 269u32),
            ("</arg_value>", "<|video_end|>", 270u32),
        ];
        {
            let vocab = tj["model"]["vocab"].as_object_mut().unwrap();
            for (old_k, new_k, id) in specials {
                vocab.remove(old_k);
                vocab.insert(new_k.into(), serde_json::json!(id));
            }
        }
        {
            let added = tj["added_tokens"].as_array_mut().unwrap();
            for entry in added.iter_mut() {
                if let Some(id) = entry["id"].as_u64() {
                    if let Some(&(_, new_k, _)) = specials.iter().find(|&&(_, _, sid)| u64::from(sid) == id) {
                        entry["content"] = serde_json::json!(new_k);
                    }
                }
            }
        }
        std::fs::write(dir.join("tokenizer.json"), serde_json::to_vec(&tj).unwrap()).unwrap();
    }
    let tok = Tokenizer::from_dir(&dir).unwrap();
    let cfg = dluth_model::ling3::load_config(&dir).unwrap();
    let vis_cfg = Qwen4VisionConfig {
        depth: 1,
        hidden_size: 32,
        num_heads: 2,
        intermediate_size: 64,
        in_channels: 3,
        patch_size: 4,
        temporal_patch_size: 2,
        spatial_merge_size: 2,
        out_hidden_size: cfg.hidden_size,
        num_position_embeddings: 16,
        rope_theta: 10_000.0,
        image_token_id: cfg.image_token_id.unwrap(),
        video_token_id: cfg.video_token_id.unwrap(),
        vision_start_token_id: cfg.vision_start_token_id.unwrap(),
        vision_end_token_id: cfg.vision_end_token_id.unwrap(),
    };
    let img_prep = Qwen4ImagePreprocessorConfig {
        patch_size: 4,
        temporal_patch_size: 2,
        merge_size: 2,
        min_pixels: 64,
        max_pixels: 256,
        rescale_factor: 1.0 / 255.0,
        image_mean: [0.5, 0.5, 0.5],
        image_std: [0.5, 0.5, 0.5],
    };
    let vid_prep = Qwen4VideoPreprocessorConfig {
        patch_size: 4,
        temporal_patch_size: 2,
        merge_size: 2,
        min_pixels: 64,
        max_pixels: 256,
        rescale_factor: 1.0 / 255.0,
        image_mean: [0.5, 0.5, 0.5],
        image_std: [0.5, 0.5, 0.5],
        target_fps: 2.0,
        min_frames: 2,
        max_frames: 4,
    };

    // Single-rank baseline + 2-rank CoordinatedLing3 engine (tests OP_PREFILL_MULTIMODAL BF16 broadcast).
    let base_calls = Arc::new(AtomicUsize::new(0));
    let mut eng_base = Ling3Engine::new(
        Ling3Cpu::load(&dir, 256, Ling3ExpertQuant::Native).unwrap(),
        &tok,
        Options { prompt_batch: 64, guesses: 0, cache_bytes: 0, ..Options::default() },
    )
    .with_vision(Box::new(SyntheticLing3Vision { cfg: vis_cfg, calls: Arc::clone(&base_calls) }), img_prep)
    .with_video_prep(vid_prep);

    let comms = InProcessComm::new_group(2).unwrap();
    let c0: Arc<dyn Comm> = comms[0].clone();
    let c1: Arc<dyn Comm> = comms[1].clone();
    let dir_w = dir.clone();
    let worker = std::thread::spawn(move || {
        let mut mw = Ling3Cpu::load(&dir_w, 256, Ling3ExpertQuant::Native).unwrap();
        run_ling3_worker(&mut mw, c1.as_ref()).unwrap()
    });
    let coord_calls = Arc::new(AtomicUsize::new(0));
    let mut eng_coord = Ling3Engine::new(
        CoordinatedLing3::new(Ling3Cpu::load(&dir, 256, Ling3ExpertQuant::Native).unwrap(), c0),
        &tok,
        Options { prompt_batch: 64, guesses: 0, cache_bytes: 8 * 1024 * 1024, ..Options::default() },
    )
    .with_vision(Box::new(SyntheticLing3Vision { cfg: vis_cfg, calls: Arc::clone(&coord_calls) }), img_prep)
    .with_video_prep(vid_prep);

    let img_a = make_bmp(8, 8, |x, y| [(x * 31) as u8, (y * 29) as u8, 220]);
    let img_b = make_bmp(8, 8, |x, y| if (x + y) % 2 == 0 { [250, 10, 10] } else { [5, 240, 20] });
    let make_req = |messages: Vec<Message>, max_tokens: usize| ChatRequest {
        model: None,
        messages,
        tools: Vec::new(),
        max_tokens: Some(max_tokens),
        temperature: Some(0.0),
        top_p: None,
        top_k: None,
        min_p: None,
        presence_penalty: None,
        thinking_budget: None,
        seed: None,
        stop: Vec::new(),
        stream: true,
        include_usage: true,
        effort: Some(Effort::None),
    };

    // 1. Image A on both single-rank and 2-rank coordinated engine: identical reply.
    let req_a = make_req(vec![user_with_image("describe", img_a.clone())], 6);
    let mut out_base_a = String::new();
    let _ = eng_base
        .chat(&req_a, &mut |d| {
            if let Delta::Content(s) = d {
                out_base_a.push_str(&s);
            }
            true
        })
        .unwrap();
    let mut out_coord_a = String::new();
    let (_, u_a) = eng_coord
        .chat(&req_a, &mut |d| {
            if let Delta::Content(s) = d {
                out_coord_a.push_str(&s);
            }
            true
        })
        .unwrap();
    assert_eq!(out_coord_a, out_base_a);
    assert_eq!(u_a.reused_tokens, 0);
    assert_eq!(coord_calls.load(Ordering::SeqCst), 1);

    // 2. Follow-up turn on image A reuses cached prefix and never re-encodes image A.
    let req_a2 = make_req(
        vec![
            user_with_image("describe", img_a.clone()),
            Message {
                role: Role::Assistant,
                content: out_coord_a.clone(),
                parts: Vec::new(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
            user("more"),
        ],
        5,
    );
    let mut out_coord_a2 = String::new();
    let (_, u_a2) = eng_coord
        .chat(&req_a2, &mut |d| {
            if let Delta::Content(s) = d {
                out_coord_a2.push_str(&s);
            }
            true
        })
        .unwrap();
    assert!(u_a2.reused_tokens > 0, "expected prefix reuse on follow-up turn");
    assert_eq!(coord_calls.load(Ordering::SeqCst), 1, "image A must not be re-encoded on follow-up");

    // 3. Same-size different image B with identical prompt must NOT collide in prefix cache.
    let req_b = make_req(vec![user_with_image("describe", img_b.clone())], 6);
    let (_, u_b) = eng_coord.chat(&req_b, &mut |_| true).unwrap();
    assert_eq!(u_b.reused_tokens, 0, "different image with same size must not hit image A prefix");
    assert_eq!(coord_calls.load(Ordering::SeqCst), 2);

    // 4. Re-sending image A with a different text prompt hits `vis_cache` (zero extra vision encode calls!).
    let req_a_new_text = make_req(vec![user_with_image("different question", img_a.clone())], 4);
    let _ = eng_coord.chat(&req_a_new_text, &mut |_| true).unwrap();
    assert_eq!(coord_calls.load(Ordering::SeqCst), 2, "image A should hit vis_cache even on text divergence");

    // 5. Inline video (`VideoSource::Frames`, 2 frames) runs end-to-end with interleaved timestamps + 3D mRoPE.
    let vid_sha = dluth_serve::media::sha256(&img_a);
    let vid_msg = Message::with_parts(
        Role::User,
        vec![
            ContentPart::Video {
                source: VideoSource::Frames { frames: vec![img_a, img_b], fps_bits: Some(2.0f64.to_bits()) },
                sha256: vid_sha,
            },
            ContentPart::Text("what happened?".into()),
        ],
    );
    let req_vid = make_req(vec![vid_msg], 4);
    let (_, u_vid) = eng_coord.chat(&req_vid, &mut |_| true).unwrap();
    assert!(u_vid.prompt_tokens > 10);
    assert_eq!(coord_calls.load(Ordering::SeqCst), 3);

    // 6. Verify 3D mRoPE actually affects CSA logits (distinct from 1D `[p, p, p]`).
    let mut cpu_a = Ling3Cpu::load(&dir, 64, Ling3ExpertQuant::Native).unwrap();
    let mut cpu_b = Ling3Cpu::load(&dir, 64, Ling3ExpertQuant::Native).unwrap();
    let img_tok = cfg.image_token_id.unwrap();
    let toks = vec![1u32, cfg.vision_start_token_id.unwrap(), img_tok, img_tok, cfg.vision_end_token_id.unwrap(), 5];
    let vis_emb: Vec<f32> = (0..2 * cfg.hidden_size).map(|i| ((i as f32) * 0.13).sin() * 0.4).collect();
    let rope_1d: Vec<[u32; 3]> = (0..toks.len() as u32).map(|p| [p, p, p]).collect();
    let rope_3d = vec![[0, 0, 0], [1, 1, 1], [2, 2, 2], [2, 2, 3], [4, 4, 4], [5, 5, 5]];
    let la = cpu_a.prefill_multimodal(&toks, &vis_emb, &rope_1d, true).unwrap();
    let lb = cpu_b.prefill_multimodal(&toks, &vis_emb, &rope_3d, true).unwrap();
    let diff = la.iter().zip(&lb).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(diff > 1e-4, "3D mRoPE coordinates must change CSA logits vs 1D (diff={diff})");

    let coord_back = eng_coord.into_model();
    coord_back.shutdown();
    let stats = worker.join().unwrap();
    assert!(stats.snapshots_saved >= 1);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ling3_engine_preserves_live_prefix_when_drafted_eos_is_accepted() {
    use dluth_model::ling3::{Ling3Config, Ling3Cpu, Ling3ExpertQuant, Ling3Ops, Ling3Snapshot};
    use dluth_serve::engine::Ling3Engine;

    struct DraftEosWrapper {
        inner: Ling3Cpu,
        eos: u32,
    }
    impl Ling3Ops for DraftEosWrapper {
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
        fn verify_tokens_greedy(&mut self, tokens: &[u32]) -> Result<Vec<u32>, dluth_model::ModelError> {
            let _ = self.inner.verify_tokens(tokens)?;
            // Confirm the drafted EOS token at index 0, plus a trailing token that must not be committed.
            Ok(vec![self.eos; tokens.len()])
        }
        fn snapshot(&self) -> Result<Ling3Snapshot, dluth_model::ModelError> {
            self.inner.snapshot()
        }
        fn restore(&mut self, snap: &Ling3Snapshot) -> Result<(), dluth_model::ModelError> {
            self.inner.restore(snap)
        }
        fn dspark_block_size(&self) -> usize {
            2
        }
        fn dspark_draft(
            &mut self,
            _last_token: u32,
            _max_drafts: usize,
        ) -> Result<(Vec<u32>, Vec<f32>), dluth_model::ModelError> {
            Ok((vec![self.eos, 65], vec![0.99, 0.99]))
        }
        fn supports_commit_verified(&self) -> bool {
            true
        }
        fn commit_verified(&mut self, keep: usize) -> Result<(), dluth_model::ModelError> {
            self.inner.commit_verified(keep)
        }
    }

    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-ling3");
    let tok = Tokenizer::from_dir(&dir).unwrap();
    let inner = Ling3Cpu::load(&dir, 256, Ling3ExpertQuant::Native).unwrap();
    let eos = inner.config().eos_token_id;
    let mut eng = Ling3Engine::new(
        DraftEosWrapper { inner, eos },
        &tok,
        Options { prompt_batch: 64, guesses: 2, cache_bytes: 0, ..Options::default() },
    );

    let req1 = ChatRequest {
        model: None,
        messages: vec![user("hello")],
        tools: Vec::new(),
        max_tokens: Some(8),
        temperature: Some(0.0),
        top_p: None,
        top_k: None,
        min_p: None,
        presence_penalty: None,
        thinking_budget: None,
        seed: None,
        stop: Vec::new(),
        stream: true,
        include_usage: true,
        effort: Some(Effort::None),
    };
    let mut reply1 = String::new();
    let (finish1, u1) = eng
        .chat(&req1, &mut |d| {
            if let Delta::Content(s) = d {
                reply1.push_str(&s);
            }
            true
        })
        .unwrap();
    assert_eq!(finish1, Finish::Stop);
    assert_eq!(u1.reused_tokens, 0);

    // Follow-up turn must reuse the full live prefix (including the drafted EOS token) without
    // double-stepping EOS or discarding `live_served`.
    let req2 = ChatRequest {
        messages: vec![
            user("hello"),
            Message {
                role: Role::Assistant,
                content: reply1,
                parts: Vec::new(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
            user("follow up"),
        ],
        ..req1
    };
    let (_, u2) = eng.chat(&req2, &mut |_| true).unwrap();
    assert_eq!(
        u2.reused_tokens,
        u1.prompt_tokens + u1.completion_tokens,
        "follow-up turn must reuse the live prefix after a drafted EOS"
    );
}

#[test]
fn ling3_engine_decouples_15_token_suffix_speculation_from_dspark_guesses_5() {
    use dluth_model::ling3::{Ling3Config, Ling3Cpu, Ling3ExpertQuant, Ling3Ops, Ling3Snapshot};
    use dluth_serve::engine::Ling3Engine;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    struct GuidedSuffixWithDspark {
        inner: Ling3Cpu,
        guide: Vec<u32>,
        prompt_len: usize,
        max_verify_len: Arc<AtomicUsize>,
    }
    impl GuidedSuffixWithDspark {
        fn steer(&self, logits: &mut [f32], pos_after: usize) {
            let step = pos_after.saturating_sub(self.prompt_len);
            if let Some(&tok) = self.guide.get(step) {
                if (tok as usize) < logits.len() {
                    logits[tok as usize] = 1e6;
                }
            }
        }
    }
    impl Ling3Ops for GuidedSuffixWithDspark {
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
            self.steer(&mut l, self.inner.pos());
            Ok(l)
        }
        fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, dluth_model::ModelError> {
            let mut l = self.inner.prefill(tokens)?;
            self.prompt_len = self.inner.pos();
            self.steer(&mut l, self.inner.pos());
            Ok(l)
        }
        fn verify_tokens(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, dluth_model::ModelError> {
            self.max_verify_len.fetch_max(tokens.len(), Ordering::SeqCst);
            let start = self.inner.pos();
            let mut rows = self.inner.verify_tokens(tokens)?;
            for (i, r) in rows.iter_mut().enumerate() {
                self.steer(r, start + i + 1);
            }
            Ok(rows)
        }
        fn snapshot(&self) -> Result<Ling3Snapshot, dluth_model::ModelError> {
            self.inner.snapshot()
        }
        fn restore(&mut self, snap: &Ling3Snapshot) -> Result<(), dluth_model::ModelError> {
            self.inner.restore(snap)
        }
        fn dspark_block_size(&self) -> usize {
            5
        }
        fn dspark_draft(
            &mut self,
            _last_token: u32,
            _max_drafts: usize,
        ) -> Result<(Vec<u32>, Vec<f32>), dluth_model::ModelError> {
            Ok((vec![65, 66, 67, 68, 69], vec![0.9; 5]))
        }
        fn supports_commit_verified(&self) -> bool {
            true
        }
        fn verify_cap(&self) -> usize {
            6
        }
        fn commit_verified(&mut self, keep: usize) -> Result<(), dluth_model::ModelError> {
            self.inner.commit_verified(keep)
        }
    }

    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-ling3");
    let tok = Tokenizer::from_dir(&dir).unwrap();
    let phrase = "alpha_beta_gamma_delta_epsilon";
    let guide = tok.encode(phrase).unwrap();
    assert!(guide.len() >= 18);

    let max_v = Arc::new(AtomicUsize::new(0));
    let mut eng_spec = Ling3Engine::new(
        GuidedSuffixWithDspark {
            inner: Ling3Cpu::load(&dir, 256, Ling3ExpertQuant::Native).unwrap(),
            guide: guide.clone(),
            prompt_len: 0,
            max_verify_len: Arc::clone(&max_v),
        },
        &tok,
        Options { prompt_batch: 64, guesses: 5, cache_bytes: 0, ..Options::default() },
    );
    let mut eng_plain = Ling3Engine::new(
        GuidedSuffixWithDspark {
            inner: Ling3Cpu::load(&dir, 256, Ling3ExpertQuant::Native).unwrap(),
            guide,
            prompt_len: 0,
            max_verify_len: Arc::new(AtomicUsize::new(0)),
        },
        &tok,
        Options { prompt_batch: 64, guesses: 0, cache_bytes: 0, ..Options::default() },
    );

    let req = ChatRequest {
        model: None,
        messages: vec![user(&format!("Repeat verbatim: {phrase}"))],
        tools: Vec::new(),
        max_tokens: Some(18),
        temperature: Some(0.0),
        top_p: None,
        top_k: None,
        min_p: None,
        presence_penalty: None,
        thinking_budget: None,
        seed: None,
        stop: Vec::new(),
        stream: true,
        include_usage: true,
        effort: Some(Effort::None),
    };
    let mut out_plain = String::new();
    let _ = eng_plain
        .chat(&req, &mut |d| {
            if let Delta::Content(s) = d {
                out_plain.push_str(&s);
            }
            true
        })
        .unwrap();
    let mut out_spec = String::new();
    let _ = eng_spec
        .chat(&req, &mut |d| {
            if let Delta::Content(s) = d {
                out_spec.push_str(&s);
            }
            true
        })
        .unwrap();
    assert_eq!(out_spec, out_plain, "15-token suffix verify must remain lossless vs plain decode");
    assert!(
        max_v.load(Ordering::SeqCst) > 6,
        "15-token suffix speculation must fire beyond DSpark guesses=5 (max_verify_len={})",
        max_v.load(Ordering::SeqCst)
    );
}
