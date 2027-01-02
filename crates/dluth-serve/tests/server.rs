//! The server over real sockets, with an engine that says what it is told to.

use dluth_model::inkling::prompt::{Message, Role, ToolCall};
use dluth_model::inkling::sample::{Sampler, Sampling};
use dluth_model::qwen4::{self, Qwen4Cpu, Qwen4Effort};
use dluth_model::tokenizer::Tokenizer;
use dluth_model::weights::Weights;
use dluth_serve::api::{ChatRequest, ModelCapabilities, ModelInfo, Usage};
use dluth_serve::engine::{Engine, EngineError, Finish, Options, Qwen4Engine, SessionEvent, SessionId};
use dluth_serve::reply::Delta;
use dluth_serve::server::{serve, stop, stop_on_signals, Config};
use serde_json::Value;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Answers by the last message's text: "refuse", "fail", "fail late", "slow", or anything
/// else for a reply of some thinking and two pieces of text.
struct Scripted {
    log: Arc<Mutex<Vec<String>>>,
}

impl Engine for Scripted {
    fn name(&self) -> &str {
        "scripted"
    }

    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            id: "scripted".into(),
            context_length: 16_384,
            capabilities: ModelCapabilities { tools: true, vision: false, video: false, reasoning: true },
        }
    }

    fn chat(
        &mut self,
        request: &ChatRequest,
        sink: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<(Finish, Usage), EngineError> {
        let asked = request.messages.last().map(|m| m.content.clone()).unwrap_or_default();
        self.log.lock().unwrap().push(asked.clone());
        match asked.as_str() {
            "refuse" => return Err(EngineError::Refused("that is too long".into())),
            "overflow" => return Err(EngineError::ContextLengthExceeded("prompt exceeds context limit".into())),
            "fail" => return Err(EngineError::Failed("the device fell over".into())),
            "slow" => std::thread::sleep(Duration::from_millis(600)),
            "brief" => std::thread::sleep(Duration::from_millis(100)),
            "call tool" => {
                let mut heard = sink(Delta::Reasoning("checking".into()));
                heard = heard
                    && sink(Delta::ToolCall {
                        index: 0,
                        call: ToolCall {
                            id: "call_1_0".into(),
                            name: "get_weather".into(),
                            arguments: r#"{"city":"Boston"}"#.into(),
                        },
                    });
                if !heard {
                    self.log.lock().unwrap().push("nobody listening".into());
                }
                return Ok((Finish::ToolCalls, Usage { prompt_tokens: 5, completion_tokens: 4, ..Usage::default() }));
            }
            "guessy" => {
                let mut heard = sink(Delta::Reasoning("thinking ".into()));
                for piece in ["Hello", " there"] {
                    heard = heard && sink(Delta::Content(piece.into()));
                }
                if !heard {
                    self.log.lock().unwrap().push("nobody listening".into());
                }
                let usage = Usage {
                    prompt_tokens: 6,
                    completion_tokens: 5,
                    reused_tokens: 2,
                    guessed: 4,
                    guessed_right: 3,
                    prompt_seconds: 0.5,
                    generation_seconds: 1.0,
                    ..Usage::default()
                };
                return Ok((Finish::Stop, usage));
            }
            _ => {}
        }
        let mut heard = sink(Delta::Reasoning("thinking ".into()));
        if asked == "fail late" {
            return Err(EngineError::Failed("the device fell over".into()));
        }
        for piece in ["Hello", " \"world\"\n"] {
            heard = heard && sink(Delta::Content(piece.into()));
        }
        if !heard {
            self.log.lock().unwrap().push("nobody listening".into());
        }
        let finish = if request.max_tokens == Some(1) { Finish::Length } else { Finish::Stop };
        Ok((finish, Usage { prompt_tokens: 3, completion_tokens: 2, ..Usage::default() }))
    }
}

struct Running {
    addr: SocketAddr,
    flag: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<Vec<String>>>,
    asked: Arc<Mutex<Vec<String>>>,
}

fn start(config: Config) -> Running {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let flag = Arc::new(AtomicBool::new(false));
    let asked = Arc::new(Mutex::new(Vec::new()));
    let (stop_flag, log) = (flag.clone(), asked.clone());
    let thread = std::thread::spawn(move || {
        let mut lines = Vec::new();
        serve(listener, &mut Scripted { log }, config, stop_flag, &mut |line| lines.push(line.to_string())).unwrap();
        lines
    });
    Running { addr, flag, thread: Some(thread), asked }
}

impl Running {
    /// Stops the server and returns its log lines.
    fn finish(mut self) -> Vec<String> {
        stop(self.addr, &self.flag);
        self.thread.take().unwrap().join().unwrap()
    }
}

/// Sends raw bytes and returns (status, body).
fn send(addr: SocketAddr, raw: &str) -> (u16, String) {
    let mut stream = TcpStream::connect(addr).unwrap();
    stream.write_all(raw.as_bytes()).unwrap();
    let mut text = String::new();
    stream.read_to_string(&mut text).unwrap();
    let status = text.split(' ').nth(1).and_then(|s| s.parse().ok()).unwrap_or(0);
    let body = text.split_once("\r\n\r\n").map_or(String::new(), |(_, b)| b.to_string());
    (status, body)
}

fn get(addr: SocketAddr, path: &str) -> (u16, String) {
    send(addr, &format!("GET {path} HTTP/1.1\r\nHost: x\r\n\r\n"))
}

fn post(addr: SocketAddr, body: &str, extra: &str) -> (u16, String) {
    let head =
        format!("POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n{extra}Content-Length: {}\r\n\r\n", body.len());
    send(addr, &format!("{head}{body}"))
}

fn chat(text: &str, more: &str) -> String {
    format!(r#"{{"model":"mine","messages":[{{"role":"user","content":"{text}"}}]{more}}}"#)
}

fn json(body: &str) -> Value {
    serde_json::from_str(body).unwrap_or_else(|e| panic!("{e}: {body}"))
}

#[test]
fn the_small_routes_answer_without_the_model() {
    let server = start(Config::default());
    let (status, body) = get(server.addr, "/health");
    assert_eq!((status, json(&body)["status"].as_str()), (200, Some("ok")));
    let (status, body) = get(server.addr, "/v1/models?x=1");
    let models = json(&body);
    assert_eq!((status, models["data"][0]["id"].as_str()), (200, Some("scripted")));
    assert_eq!(models["data"][0]["context_length"], 16_384);
    assert_eq!(models["data"][0]["capabilities"]["tools"], true);
    assert_eq!(models["data"][0]["capabilities"]["vision"], false);
    assert_eq!(models["data"][0]["capabilities"]["video"], false);
    assert_eq!(models["data"][0]["capabilities"]["reasoning"], true);
    assert_eq!(get(server.addr, "/nothing").0, 404);
    assert_eq!(get(server.addr, "/v1/chat/completions").0, 405);
    assert_eq!(send(server.addr, "POST /v1/models HTTP/1.1\r\nContent-Length: 0\r\n\r\n").0, 405);
    assert_eq!(send(server.addr, "POST /v1/chat/completions HTTP/1.1\r\n\r\n").0, 411);
    assert_eq!(send(server.addr, "nonsense\r\n\r\n").0, 400);
    let (status, body) = post(server.addr, "{\"messages\":[]}", "");
    assert_eq!(status, 400);
    assert!(json(&body)["error"]["message"].as_str().unwrap().contains("empty"));
    // None of that reached the engine, and none of it is a chat in the log.
    assert!(server.asked.lock().unwrap().is_empty());
    assert!(server.finish().is_empty());
}

#[test]
fn a_reply_comes_whole_or_as_events() {
    let server = start(Config::default());
    let (status, body) = post(server.addr, &chat("hi", ""), "");
    let v = json(&body);
    assert_eq!(status, 200);
    assert_eq!(v["object"], "chat.completion");
    assert_eq!(v["model"], "mine");
    assert_eq!(v["choices"][0]["message"]["content"], "Hello \"world\"\n");
    assert_eq!(v["choices"][0]["message"]["reasoning_content"], "thinking ");
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    assert_eq!(v["usage"]["total_tokens"], 5);
    assert_eq!(
        json(&post(server.addr, &chat("hi", r#","max_tokens":1"#), "").1)["choices"][0]["finish_reason"],
        "length"
    );

    let (status, body) =
        post(server.addr, &chat("hi", r#","stream":true,"stream_options":{"include_usage":true}"#), "");
    assert_eq!(status, 200);
    let events: Vec<&str> =
        body.split("\n\n").filter(|e| !e.is_empty()).map(|e| e.strip_prefix("data: ").unwrap()).collect();
    assert_eq!(events.len(), 7, "{events:?}");
    assert_eq!(*events.last().unwrap(), "[DONE]");
    let parsed: Vec<Value> = events[..6].iter().map(|e| json(e)).collect();
    assert_eq!(parsed[0]["choices"][0]["delta"]["role"], "assistant");
    assert_eq!(parsed[1]["choices"][0]["delta"]["reasoning_content"], "thinking ");
    assert_eq!(parsed[2]["choices"][0]["delta"]["content"], "Hello");
    assert_eq!(parsed[3]["choices"][0]["delta"]["content"], " \"world\"\n");
    assert_eq!(parsed[4]["choices"][0]["finish_reason"], "stop");
    assert!(parsed[3]["choices"][0]["finish_reason"].is_null());
    assert_eq!(parsed[5]["usage"]["completion_tokens"], 2);
    assert!(parsed.iter().all(|p| p["object"] == "chat.completion.chunk" && p["id"] == parsed[0]["id"]));
    // Without the option there is no usage event.
    let (_, body) = post(server.addr, &chat("hi", r#","stream":true"#), "");
    assert_eq!(body.matches("data: ").count(), 6);
    assert!(!body.contains("\"usage\""));

    let lines = server.finish();
    assert_eq!(lines.len(), 4);
    assert!(lines[0].starts_with("chat 1: 3 prompt tokens") && lines[0].ends_with("stop"), "{}", lines[0]);
    // The log says how much, never what.
    assert!(lines.iter().all(|l| !l.contains("Hello") && !l.contains("hi")));
}

#[test]
fn failures_get_a_status_while_one_can_still_be_sent() {
    let server = start(Config::default());
    for stream in ["", r#","stream":true"#] {
        let (status, body) = post(server.addr, &chat("refuse", stream), "");
        assert_eq!((status, json(&body)["error"]["message"].as_str()), (400, Some("that is too long")));
        assert_eq!(json(&body)["error"]["type"], "invalid_request_error");
        assert_eq!(json(&body)["error"]["code"], "invalid_request_error");
        let (status, body) = post(server.addr, &chat("overflow", stream), "");
        assert_eq!((status, json(&body)["error"]["message"].as_str()), (400, Some("prompt exceeds context limit")));
        assert_eq!(json(&body)["error"]["type"], "invalid_request_error");
        assert_eq!(json(&body)["error"]["code"], "context_length_exceeded");
        let (status, body) = post(server.addr, &chat("fail", stream), "");
        assert_eq!((status, json(&body)["error"]["type"].as_str()), (500, Some("server_error")));
        assert_eq!(json(&body)["error"]["code"], "internal_error");
    }
    // After the first piece of a streamed reply the status is sent: the error is an event.
    let (status, body) = post(server.addr, &chat("fail late", r#","stream":true"#), "");
    assert_eq!(status, 200);
    let last = body.split("\n\n").filter(|e| !e.is_empty()).last().unwrap();
    let last_err = json(last.strip_prefix("data: ").unwrap());
    assert_eq!(last_err["error"]["message"], "the device fell over");
    assert_eq!(last_err["error"]["code"], "internal_error");
    assert!(!body.contains("[DONE]"));
    // Not streamed, the same failure is a plain 500.
    assert_eq!(post(server.addr, &chat("fail late", ""), "").0, 500);
    let lines = server.finish();
    assert!(lines[0].contains("400") && lines[1].contains("400") && lines[2].contains("500"), "{lines:?}");
}

#[test]
fn a_key_is_asked_for_when_one_is_set() {
    let server = start(Config { api_key: Some("s3cret-key".into()), ..Config::default() });
    assert_eq!(get(server.addr, "/health").0, 200);
    assert_eq!(get(server.addr, "/v1/models").0, 401);
    assert_eq!(post(server.addr, &chat("hi", ""), "").0, 401);
    assert_eq!(post(server.addr, &chat("hi", ""), "Authorization: Bearer s3cret-kez\r\n").0, 401);
    assert_eq!(post(server.addr, &chat("hi", ""), "Authorization: Bearer s3cret-key-and-more\r\n").0, 401);
    assert_eq!(post(server.addr, &chat("hi", ""), "Authorization: s3cret-key\r\n").0, 401);
    assert_eq!(post(server.addr, &chat("hi", ""), "X-API-Key: wrong-key\r\n").0, 401);
    assert_eq!(post(server.addr, &chat("hi", ""), "authorization: bearer s3cret-key\r\n").0, 200);
    assert_eq!(post(server.addr, &chat("hi-xkey", ""), "X-API-Key: s3cret-key\r\n").0, 200);
    let (status, body) = get(server.addr, "/v1/models");
    assert_eq!(
        (status, json(&body)["error"]["type"].as_str(), json(&body)["error"]["code"].as_str()),
        (401, Some("authentication_error"), Some("invalid_api_key"))
    );
    assert_eq!(send(server.addr, "GET /v1/models HTTP/1.1\r\nAuthorization: Bearer s3cret-key\r\n\r\n").0, 200);
    assert_eq!(send(server.addr, "GET /v1/models HTTP/1.1\r\nX-API-Key: s3cret-key\r\n\r\n").0, 200);
    assert_eq!(get(server.addr, "/metrics").0, 200);
    assert_eq!(*server.asked.lock().unwrap(), ["hi", "hi-xkey"]);
    server.finish();
}

#[test]
fn requests_wait_their_turn_and_a_full_queue_says_so() {
    let server = start(Config { queue: 1, ..Config::default() });
    let addr = server.addr;
    let slow = |name: &'static str| std::thread::spawn(move || post(addr, &chat(name, ""), ""));
    // The first is being answered (it takes 0.6 s), the second waits in the queue of one.
    let first = slow("slow");
    std::thread::sleep(Duration::from_millis(150));
    let second = slow("second");
    std::thread::sleep(Duration::from_millis(150));
    // The third finds the queue full, and is told at once; the small routes still answer.
    let started = std::time::Instant::now();
    let (status, body) = post(addr, &chat("third", ""), "");
    assert_eq!(status, 503);
    assert!(json(&body)["error"]["message"].as_str().unwrap().contains("busy"));
    assert_eq!(json(&body)["error"]["code"], "server_overloaded");
    assert_eq!(get(addr, "/health").0, 200);
    assert!(started.elapsed() < Duration::from_millis(250), "the refusal waited for the model");
    assert_eq!(first.join().unwrap().0, 200);
    assert_eq!(second.join().unwrap().0, 200);
    assert_eq!(*server.asked.lock().unwrap(), ["slow", "second"]);
    server.finish();
}

/// A request must arrive whole within the server's patience, however steadily its bytes
/// trickle in: the connection is dropped when the time is up, not a while after the last byte.
#[test]
fn a_request_that_trickles_in_is_dropped_when_its_time_is_up() {
    let server = start(Config { patience: Duration::from_millis(400), ..Config::default() });
    let mut stream = TcpStream::connect(server.addr).unwrap();
    let started = std::time::Instant::now();
    let mut dropped_after = None;
    // A byte every 100 ms: each arrives well inside the patience, the whole never does.
    for byte in "GET /health HTTP/1.1\r\nX-Slow: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".bytes() {
        if stream.write_all(&[byte]).is_err() {
            dropped_after = Some(started.elapsed());
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    // Writes into a closed connection fail a little after it closed; what matters is that
    // it closed long before the request would have finished (6 seconds at this pace).
    let dropped_after = dropped_after.expect("the connection was kept open");
    assert!(dropped_after < Duration::from_millis(1500), "dropped after {dropped_after:?}");
    // A request that arrives in time is still answered.
    assert_eq!(get(server.addr, "/health").0, 200);
    server.finish();
}

#[test]
fn a_client_that_leaves_ends_its_reply_and_the_next_is_served() {
    let server = start(Config::default());
    // Ask for a slow streamed reply and hang up before it starts.
    let body = chat("slow", r#","stream":true"#);
    let mut stream = TcpStream::connect(server.addr).unwrap();
    write!(stream, "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
    std::thread::sleep(Duration::from_millis(100));
    drop(stream);
    assert_eq!(post(server.addr, &chat("hi", ""), "").0, 200);
    // The slow reply was produced but not delivered and the hi reply was delivered; both
    // count as successes, and this scrape is a probe and does not.
    let (status, body) = get(server.addr, "/metrics");
    assert_eq!(status, 200);
    assert!(body.contains("dluth_requests_total{outcome=\"success\"} 2"), "{body}");
    let lines = server.finish();
    assert_eq!(lines.len(), 2);
    assert!(lines[1].ends_with("stop"), "{}", lines[1]);
}

#[test]
fn qwen4_engine_answers_chat_and_streams_reasoning_and_content() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-qwen4");
    let weights = Weights::open_dir(&dir).unwrap();
    let tokenizer = Tokenizer::from_dir(&dir).unwrap();
    let cfg = qwen4::load_config(&dir).unwrap();
    let think_close = tokenizer.token_id("</think>").expect("</think>");
    let im_end = tokenizer.token_id("<|im_end|>").expect("<|im_end|>");

    // Find a seed on the random tiny model that emits reasoning, then `</think>`, then content.
    let prompt = qwen4::encode_chat(&tokenizer, &[Message::text(Role::User, "hi")], Qwen4Effort::High).unwrap();
    let mut probe = Qwen4Cpu::new(cfg.clone(), &weights, 128).unwrap();
    let seed = (0..2000u64)
        .find(|&seed| {
            probe.feed(&prompt, 0).unwrap();
            let mut sampler =
                Sampler::new(Sampling { temperature: 1.0, top_p: 1.0, top_k: 0, presence_penalty: 0.0, seed });
            let mut saw_reason = false;
            let mut saw_close = false;
            let mut saw_content = false;
            for step in 0..48 {
                let next = sampler.pick(&probe.next_scores().unwrap());
                if next == im_end || next == cfg.eos_token_id {
                    break;
                }
                if next == think_close {
                    saw_close = true;
                } else if !saw_close {
                    saw_reason = true;
                } else {
                    saw_content = true;
                    break;
                }
                probe.feed(&[next], prompt.len() + step).unwrap();
            }
            saw_reason && saw_close && saw_content
        })
        .expect("a seed producing reasoning and content");

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let flag = Arc::new(AtomicBool::new(false));
    let stop_flag = flag.clone();
    let dir_bg = dir.clone();
    let thread = std::thread::spawn(move || {
        let weights = Weights::open_dir(&dir_bg).unwrap();
        let tokenizer = Tokenizer::from_dir(&dir_bg).unwrap();
        let cfg = qwen4::load_config(&dir_bg).unwrap();
        let model = Qwen4Cpu::new(cfg, &weights, 128).unwrap();
        let mut engine =
            Qwen4Engine::new(model, &tokenizer, Options { name: "tiny-qwen4".into(), ..Options::default() });
        serve(listener, &mut engine, Config::default(), stop_flag, &mut |_| {}).unwrap();
    });

    // Non-streamed JSON populates both reasoning_content and content, plus usage.
    let extra = format!(r#","max_tokens":48,"temperature":1.0,"seed":{seed},"reasoning_effort":"high""#);
    let (status, body) = post(addr, &chat("hi", &extra), "");
    assert_eq!(status, 200, "{body}");
    let v = json(&body);
    let reasoning_json = v["choices"][0]["message"]["reasoning_content"].as_str().unwrap_or("");
    let content_json = v["choices"][0]["message"]["content"].as_str().unwrap_or("");
    assert!(!reasoning_json.is_empty(), "expected reasoning_content in {v}");
    assert!(!content_json.is_empty(), "expected content in {v}");
    assert_eq!(v["usage"]["prompt_tokens"].as_u64(), Some(prompt.len() as u64));
    let comp = v["usage"]["completion_tokens"].as_u64().unwrap_or(0);
    let reas = v["usage"]["completion_tokens_details"]["reasoning_tokens"].as_u64().unwrap_or(0);
    assert!(reas > 0 && reas < comp, "expected 0 < reasoning_tokens ({reas}) < completion_tokens ({comp}) in {v}");

    // Streamed SSE chunks populate reasoning_content, content, and usage identically.
    let stream_extra = format!(
        r#","max_tokens":48,"temperature":1.0,"seed":{seed},"reasoning_effort":"high","stream":true,"stream_options":{{"include_usage":true}}"#
    );
    let (status, body) = post(addr, &chat("hi", &stream_extra), "");
    assert_eq!(status, 200, "{body}");
    let events: Vec<&str> =
        body.split("\n\n").filter(|e| !e.is_empty()).map(|e| e.strip_prefix("data: ").unwrap()).collect();
    assert_eq!(*events.last().unwrap(), "[DONE]");
    let mut streamed_reasoning = String::new();
    let mut streamed_content = String::new();
    let mut saw_usage = false;
    for raw in &events[..events.len() - 1] {
        let ev = json(raw);
        if let Some(delta) = ev["choices"].get(0).and_then(|c| c.get("delta")) {
            if let Some(r) = delta.get("reasoning_content").and_then(Value::as_str) {
                streamed_reasoning.push_str(r);
            }
            if let Some(c) = delta.get("content").and_then(Value::as_str) {
                streamed_content.push_str(c);
            }
        }
        if ev["usage"].is_object() {
            saw_usage = true;
            assert_eq!(ev["usage"]["prompt_tokens"].as_u64(), Some(prompt.len() as u64));
            assert_eq!(ev["usage"]["completion_tokens"], v["usage"]["completion_tokens"]);
            assert_eq!(
                ev["usage"]["completion_tokens_details"]["reasoning_tokens"],
                v["usage"]["completion_tokens_details"]["reasoning_tokens"]
            );
        }
    }
    assert_eq!(streamed_reasoning, reasoning_json);
    assert_eq!(streamed_content, content_json);
    assert!(saw_usage, "expected streamed usage chunk");

    // reasoning_effort="off" populates only content, with no reasoning_content.
    let (status, body) = post(addr, &chat("hi", r#","max_tokens":8,"temperature":0,"reasoning_effort":"off""#), "");
    assert_eq!(status, 200, "{body}");
    let off = json(&body);
    assert!(off["choices"][0]["message"].get("reasoning_content").is_none(), "{off}");
    assert!(!off["choices"][0]["message"]["content"].as_str().unwrap_or("").is_empty(), "{off}");
    assert_eq!(off["usage"]["completion_tokens_details"]["reasoning_tokens"].as_u64(), Some(0));

    // Prompt exceeding context returns HTTP 400.
    let long_prompt = "word ".repeat(30);
    let (status, body) = post(addr, &chat(&long_prompt, r#","max_tokens":4"#), "");
    assert_eq!(status, 400, "{body}");
    assert!(json(&body)["error"]["message"].as_str().unwrap_or("").contains("context"), "{body}");

    stop(addr, &flag);
    thread.join().unwrap();
}

#[test]
fn tool_calls_return_in_json_and_stream_with_finish_reason() {
    let server = start(Config::default());
    let tools = r#","tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]"#;

    // Non-streaming tool call reply.
    let (status, body) = post(server.addr, &chat("call tool", tools), "");
    assert_eq!(status, 200, "{body}");
    let v = json(&body);
    assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
    assert!(v["choices"][0]["message"]["content"].is_null());
    assert_eq!(v["choices"][0]["message"]["reasoning_content"], "checking");
    let tc = &v["choices"][0]["message"]["tool_calls"][0];
    assert_eq!((tc["id"].as_str(), tc["type"].as_str()), (Some("call_1_0"), Some("function")));
    assert_eq!(
        (tc["function"]["name"].as_str(), tc["function"]["arguments"].as_str()),
        (Some("get_weather"), Some(r#"{"city":"Boston"}"#))
    );

    // Streaming tool call reply.
    let (status, body) = post(server.addr, &chat("call tool", &format!("{tools},\"stream\":true")), "");
    assert_eq!(status, 200, "{body}");
    let events: Vec<Value> = body
        .split("\n\n")
        .filter(|e| !e.is_empty())
        .filter_map(|e| e.strip_prefix("data: "))
        .filter(|&e| e != "[DONE]")
        .map(json)
        .collect();
    let tc_delta = events
        .iter()
        .find_map(|ev| ev["choices"][0]["delta"]["tool_calls"].as_array())
        .expect("expected streamed tool_calls delta");
    assert_eq!(tc_delta[0]["index"], 0);
    assert_eq!(tc_delta[0]["id"], "call_1_0");
    assert_eq!(tc_delta[0]["function"]["name"], "get_weather");
    assert_eq!(tc_delta[0]["function"]["arguments"], r#"{"city":"Boston"}"#);
    assert_eq!(events.last().unwrap()["choices"][0]["finish_reason"], "tool_calls");

    // Follow-up conversation containing assistant tool_calls and role=tool message.
    let followup = r#"{"model":"mine","messages":[
        {"role":"user","content":"call tool"},
        {"role":"assistant","content":null,"tool_calls":[{"id":"call_1_0","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Boston\"}"}}]},
        {"role":"tool","tool_call_id":"call_1_0","content":"12C"}
    ],"tools":[{"type":"function","function":{"name":"get_weather"}}]}"#;
    let (status, body) = post(server.addr, followup, "");
    assert_eq!(status, 200, "{body}");
    assert_eq!(json(&body)["choices"][0]["finish_reason"], "stop");

    let lines = server.finish();
    assert_eq!(lines.len(), 3);
    assert!(lines[0].ends_with("tool_calls"), "{}", lines[0]);
    assert!(lines[1].ends_with("tool_calls"), "{}", lines[1]);
}

#[test]
fn metrics_are_scrapable_and_count_what_happened() {
    let server = start(Config { api_key: Some("s3cret-key".into()), ..Config::default() });
    // Open like /health: no key, and the scrape answers any method.
    let mut stream = TcpStream::connect(server.addr).unwrap();
    stream.write_all(b"GET /metrics HTTP/1.1\r\nHost: x\r\n\r\n").unwrap();
    let mut raw = String::new();
    stream.read_to_string(&mut raw).unwrap();
    assert!(raw.starts_with("HTTP/1.1 200 OK\r\n"), "{raw}");
    assert!(raw.contains("Content-Type: text/plain; version=0.0.4; charset=utf-8"), "{raw}");
    let body = raw.split_once("\r\n\r\n").map_or("", |(_, b)| b);
    assert!(body.contains("# TYPE dluth_requests_total counter"), "{body}");
    // /metrics is a probe, so the scrape is not counted: still zero before any chat.
    assert!(body.contains("dluth_requests_total{outcome=\"success\"} 0"), "{body}");
    let (status, body) = send(server.addr, "POST /metrics HTTP/1.1\r\nHost: x\r\nContent-Length: 0\r\n\r\n");
    assert_eq!(status, 200);
    assert!(body.contains("dluth_requests_total{outcome=\"success\"} 0"), "{body}");

    // /health is an open probe and is not counted; /v1/models takes the key and counts.
    assert_eq!(get(server.addr, "/health").0, 200);
    let (status, _) =
        send(server.addr, "GET /v1/models HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer s3cret-key\r\n\r\n");
    assert_eq!(status, 200);

    let (status, _) = post(server.addr, &chat("hi", ""), "Authorization: Bearer s3cret-key\r\n");
    assert_eq!(status, 200);
    let (status, _) = post(server.addr, &chat("refuse", ""), "Authorization: Bearer s3cret-key\r\n");
    assert_eq!(status, 400);
    let (status, _) = post(server.addr, &chat("fail", ""), "Authorization: Bearer s3cret-key\r\n");
    assert_eq!(status, 500);
    assert_eq!(get(server.addr, "/nope").0, 404);

    let (status, body) = get(server.addr, "/metrics");
    assert_eq!(status, 200);
    // success: /v1/models and the chat; the scrapes and /health are probes and do not
    // count. refused: "refuse" and the 404. failed: "fail".
    assert!(body.contains("dluth_requests_total{outcome=\"success\"} 2"), "{body}");
    assert!(body.contains("dluth_requests_total{outcome=\"refused\"} 2"), "{body}");
    assert!(body.contains("dluth_requests_total{outcome=\"failed\"} 1"), "{body}");
    assert!(body.contains("dluth_requests_total{outcome=\"overloaded\"} 0"), "{body}");
    // The scripted engine's default reply: 3 prompt tokens and 2 new.
    assert!(body.contains("dluth_prompt_tokens_total 3"), "{body}");
    assert!(body.contains("dluth_completion_tokens_total 2"), "{body}");
    // One replied request, so one time-to-first-token sample.
    assert!(body.contains("dluth_time_to_first_token_seconds_count 1"), "{body}");
    assert!(body.contains("dluth_guessed_total 0"), "{body}");
    server.finish();
}

#[test]
fn metrics_count_guesses_and_reuse() {
    let server = start(Config::default());
    let (status, _) = post(server.addr, &chat("guessy", ""), "");
    assert_eq!(status, 200);
    let (status, body) = get(server.addr, "/metrics");
    assert_eq!(status, 200);
    assert!(body.contains("dluth_guessed_total 4"), "{body}");
    assert!(body.contains("dluth_guessed_accepted_total 3"), "{body}");
    assert!(body.contains("dluth_cached_tokens_total 2"), "{body}");
    assert!(body.contains("dluth_prompt_tokens_total 6"), "{body}");
    assert!(body.contains("dluth_completion_tokens_total 5"), "{body}");
    assert!(body.contains("dluth_time_to_first_token_seconds_count 1"), "{body}");
    server.finish();
}

#[test]
fn a_failed_reply_still_records_its_time_to_first_token() {
    let server = start(Config::default());
    // A successful chat records one time-to-first-token sample.
    let (status, _) = post(server.addr, &chat("hi", ""), "");
    assert_eq!(status, 200);
    // "fail late" gives one piece of reply and then fails; the error path still records
    // the sample, so the count is two.
    let (status, _) = post(server.addr, &chat("fail late", ""), "");
    assert_eq!(status, 500);
    let (status, body) = get(server.addr, "/metrics");
    assert_eq!(status, 200);
    assert!(body.contains("dluth_time_to_first_token_seconds_count 2"), "{body}");
    server.finish();
}

#[test]
fn a_full_connection_count_turns_a_request_away_and_counts_it() {
    let server = start(Config { connections: 1, ..Config::default() });
    let addr = server.addr;
    // Hold the only slot with a socket that sends nothing; its reader thread blocks.
    let held = TcpStream::connect(addr).unwrap();
    // Let the acceptor take the held connection into its count before the next one
    // arrives, so the turn-away is not a race with the accept loop.
    std::thread::sleep(Duration::from_millis(100));
    // A second connection finds the count at the limit and is turned away with a 503. The
    // server turns a connection away on accept, before it reads a request, so the client
    // only has to read the reply; sending nothing keeps the close a clean FIN.
    let mut turned = TcpStream::connect(addr).unwrap();
    let mut turned_reply = String::new();
    turned.read_to_string(&mut turned_reply).unwrap();
    assert!(turned_reply.starts_with("HTTP/1.1 503"), "{turned_reply}");
    // Free the held slot, then scrape. A scrape turned away while the slot is still held
    // would count overloaded too, so retry until one gets a slot and require at least the
    // one that was turned away.
    drop(held);
    let mut scraped = None;
    for _ in 0..50 {
        if let Ok(mut stream) = TcpStream::connect(addr) {
            if stream.write_all(b"GET /metrics HTTP/1.1\r\nHost: x\r\n\r\n").is_ok() {
                let mut text = String::new();
                // Turning away a connection before reading its request bytes can deliver a TCP
                // RST on Linux, so treat a reset the same as a 503 and retry until the slot frees.
                if stream.read_to_string(&mut text).is_ok() && text.starts_with("HTTP/1.1 200") {
                    scraped = Some(text.split_once("\r\n\r\n").map_or(String::new(), |(_, b)| b.to_string()));
                    break;
                }
            }
        }
        std::thread::sleep(Duration::from_millis(40));
    }
    let body = scraped.expect("the scrape never got a connection slot");
    let overloaded = body
        .lines()
        .find(|l| l.starts_with("dluth_requests_total{outcome=\"overloaded\"}"))
        .and_then(|l| l.rsplit(' ').next())
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(0);
    assert!(overloaded >= 1, "the turned-away request was not counted: {body}");
    server.finish();
}

#[test]
fn the_waiting_gauge_tracks_queued_requests() {
    let server = start(Config { queue: 1, ..Config::default() });
    let addr = server.addr;
    let ask = |name: &'static str| std::thread::spawn(move || post(addr, &chat(name, ""), ""));
    // The first is being answered (it takes 0.6 s); the second waits in the queue of one.
    let first = ask("slow");
    std::thread::sleep(Duration::from_millis(150));
    let second = ask("slow");
    // Poll until the gauge shows the second waiting, rather than assuming a fixed delay
    // landed, so a loaded machine does not fail this spuriously.
    let mut waited = false;
    for _ in 0..50 {
        let (status, body) = get(addr, "/metrics");
        if status == 200 && body.contains("dluth_requests_waiting 1") {
            waited = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(40));
    }
    assert!(waited, "the waiting gauge never showed 1");
    // The queue is full: the next request is told so at once, and counted overloaded.
    let (status, body) = post(addr, &chat("slow", ""), "");
    assert_eq!(status, 503);
    assert!(json(&body)["error"]["message"].as_str().unwrap().contains("busy"));
    assert_eq!(json(&body)["error"]["code"], "server_overloaded");
    assert_eq!(first.join().unwrap().0, 200);
    assert_eq!(second.join().unwrap().0, 200);
    let (status, body) = get(addr, "/metrics");
    assert_eq!(status, 200);
    assert!(body.contains("dluth_requests_waiting 0"), "{body}");
    assert!(body.contains("dluth_requests_total{outcome=\"overloaded\"} 1"), "{body}");
    server.finish();
}

struct SlowPrefill {
    batches: usize,
    per_batch: Duration,
    ran: Arc<Mutex<Vec<usize>>>,
}

impl Engine for SlowPrefill {
    fn name(&self) -> &str {
        "slow-prefill"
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
        let asked = request.messages.last().map(|m| m.content.as_str()).unwrap_or("");
        if asked == "refuse" {
            return Err(EngineError::Refused("prompt too long".into()));
        }
        if !on_progress() {
            self.ran.lock().unwrap().push(0);
            return Ok((Finish::Stop, Usage { prompt_tokens: self.batches, ..Usage::default() }));
        }
        let mut done = 0usize;
        for _ in 0..self.batches {
            std::thread::sleep(self.per_batch);
            done += 1;
            if !on_progress() {
                self.ran.lock().unwrap().push(done);
                return Ok((Finish::Stop, Usage { prompt_tokens: self.batches, ..Usage::default() }));
            }
        }
        self.ran.lock().unwrap().push(done);
        let _ = sink(Delta::Content("ready".into()));
        Ok((Finish::Stop, Usage { prompt_tokens: self.batches, completion_tokens: 1, ..Usage::default() }))
    }
}

#[test]
fn prefill_sends_sse_keepalives_and_cancels_when_client_leaves() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let flag = Arc::new(AtomicBool::new(false));
    let ran = Arc::new(Mutex::new(Vec::new()));
    let (stop_flag, ran_bg) = (flag.clone(), ran.clone());
    let thread = std::thread::spawn(move || {
        let mut lines = Vec::new();
        let mut engine = SlowPrefill { batches: 20, per_batch: Duration::from_millis(25), ran: ran_bg };
        let cfg = Config { keepalive: Duration::from_millis(60), ..Config::default() };
        serve(listener, &mut engine, cfg, stop_flag, &mut |line| lines.push(line.to_string())).unwrap();
        lines
    });

    // 1. Prompt-validation refusal still returns HTTP 400 JSON with no SSE headers or keepalives.
    let (status, body) = post(addr, &chat("refuse", r#","stream":true"#), "");
    assert_eq!(status, 400, "{body}");
    assert!(!body.contains(": keepalive"), "{body}");

    // 2. Long streamed prefill emits periodic `: keepalive` comments before the first data chunk.
    let (status, body) = post(addr, &chat("go", r#","stream":true"#), "");
    assert_eq!(status, 200, "{body}");
    let keepalives = body.matches(": keepalive\n\n").count();
    assert!(keepalives >= 2, "expected periodic SSE keepalives during 500ms prefill: {body:?}");
    let first_keepalive = body.find(": keepalive\n\n").unwrap();
    let first_data = body.find("data: ").unwrap();
    assert!(first_keepalive < first_data, "keepalive must arrive before first data chunk: {body:?}");
    let data_events: Vec<&str> = body.split("\n\n").filter_map(|e| e.strip_prefix("data: ")).collect();
    assert_eq!(*data_events.last().unwrap(), "[DONE]");
    let parsed: Vec<Value> = data_events[..data_events.len() - 1].iter().map(|e| json(e)).collect();
    assert_eq!(parsed[0]["choices"][0]["delta"]["role"], "assistant");
    assert_eq!(parsed[1]["choices"][0]["delta"]["content"], "ready");

    // 3. Dropping a streamed client mid-prefill cancels remaining batches early.
    let body_req = chat("drop-stream", r#","stream":true"#);
    let mut stream = TcpStream::connect(addr).unwrap();
    write!(stream, "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body_req}", body_req.len())
        .unwrap();
    std::thread::sleep(Duration::from_millis(90));
    drop(stream);
    // A synchronous follow-up only finishes after the cancelled prefill exits.
    assert_eq!(post(addr, &chat("refuse", ""), "").0, 400);

    // 4. Dropping a non-streamed client mid-prefill also cancels remaining batches early.
    let body_req = chat("drop-json", "");
    let mut stream = TcpStream::connect(addr).unwrap();
    write!(stream, "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body_req}", body_req.len())
        .unwrap();
    std::thread::sleep(Duration::from_millis(90));
    drop(stream);
    assert_eq!(post(addr, &chat("refuse", ""), "").0, 400);

    stop(addr, &flag);
    let lines = thread.join().unwrap();
    let batches = ran.lock().unwrap().clone();
    assert_eq!(batches.len(), 3, "{batches:?}");
    assert_eq!(batches[0], 20, "completed prefill must run all batches");
    assert!(batches[1] < 15, "streamed prefill should cancel early after disconnect, ran {}/20", batches[1]);
    assert!(batches[2] < 15, "non-streamed prefill should cancel early after disconnect, ran {}/20", batches[2]);
    assert_eq!(lines.len(), 6, "{lines:?}");
    assert!(lines[2].ends_with("; the client had gone"), "{}", lines[2]);
    assert!(lines[4].ends_with("; the client had gone"), "{}", lines[4]);
}

#[test]
fn the_waiting_gauge_never_goes_negative() {
    let server = start(Config { queue: 8, ..Config::default() });
    let addr = server.addr;
    // Eight senders post while a scraper watches the gauge, so the increment-before-send
    // ordering is exercised under real contention. A posting sender blocks until its
    // request is answered, so once every sender has joined the gauge is back at zero.
    let stop = Arc::new(AtomicBool::new(false));
    let answered = Arc::new(AtomicUsize::new(0));
    let lowest = Arc::new(AtomicI64::new(i64::MAX));
    let highest = Arc::new(AtomicUsize::new(0));
    let mut senders = Vec::new();
    for _ in 0..8 {
        let (addr, answered) = (addr, answered.clone());
        senders.push(std::thread::spawn(move || {
            for i in 0..8 {
                let prompt = if i % 4 == 3 { "brief" } else { "hi" };
                let (status, body) = post(addr, &chat(prompt, ""), "");
                assert!(status == 200 || status == 503, "unexpected status {status}: {body}");
                if status == 200 {
                    answered.fetch_add(1, Ordering::SeqCst);
                }
            }
        }));
    }
    let (stop_s, lowest_s, highest_s) = (stop.clone(), lowest.clone(), highest.clone());
    let scraper = std::thread::spawn(move || {
        while !stop_s.load(Ordering::SeqCst) {
            let (status, body) = get(addr, "/metrics");
            if status != 200 {
                continue;
            }
            if let Some(value) = body
                .lines()
                .find(|l| l.starts_with("dluth_requests_waiting "))
                .and_then(|l| l.rsplit(' ').next())
                .and_then(|v| v.parse::<i64>().ok())
            {
                lowest_s.fetch_min(value, Ordering::SeqCst);
                if value >= 0 {
                    highest_s.fetch_max(value as usize, Ordering::SeqCst);
                }
            }
        }
    });
    for sender in senders {
        sender.join().unwrap();
    }
    stop.store(true, Ordering::SeqCst);
    scraper.join().unwrap();
    let (status, body) = get(addr, "/metrics");
    assert_eq!(status, 200);
    assert!(body.contains("dluth_requests_waiting 0"), "{body}");
    // Only the chats counted; the scrapes are probes and the gauge is back at rest.
    let expected = answered.load(Ordering::SeqCst);
    assert!(
        body.contains(&format!("dluth_requests_total{{outcome=\"success\"}} {expected}")),
        "expected {expected} successes in:\n{body}"
    );
    assert!(lowest.load(Ordering::SeqCst) >= 0, "the waiting gauge went negative");
    assert!(highest.load(Ordering::SeqCst) >= 1, "the waiting gauge never rose above zero");
    server.finish();
}

#[test]
fn a_cancelled_prefill_is_not_counted() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let flag = Arc::new(AtomicBool::new(false));
    let stop_flag = flag.clone();
    let thread = std::thread::spawn(move || {
        serve(
            listener,
            &mut SlowPrefill {
                batches: 20,
                per_batch: Duration::from_millis(25),
                ran: Arc::new(Mutex::new(Vec::new())),
            },
            Config { keepalive: Duration::from_millis(60), ..Config::default() },
            stop_flag,
            &mut |_| {},
        )
        .unwrap();
    });
    // One request runs to completion and counts as a success.
    let (status, _) = post(addr, &chat("go", r#","stream":true"#), "");
    assert_eq!(status, 200);
    // One request is cancelled by a disconnect mid-prefill and counts as nothing.
    let body = chat("drop", r#","stream":true"#);
    let mut stream = TcpStream::connect(addr).unwrap();
    write!(stream, "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
    std::thread::sleep(Duration::from_millis(90));
    drop(stream);
    // A synchronous follow-up is only answered after the cancelled request is handled.
    assert_eq!(post(addr, &chat("refuse", ""), "").0, 400);
    let (status, body) = get(addr, "/metrics");
    assert_eq!(status, 200);
    // Only the completed "go" request counted; the cancelled one counts as nothing and the
    // refused one as refused, so a single time-to-first-token sample was taken.
    assert!(body.contains("dluth_requests_total{outcome=\"success\"} 1"), "{body}");
    assert!(body.contains("dluth_requests_total{outcome=\"refused\"} 1"), "{body}");
    assert!(body.contains("dluth_time_to_first_token_seconds_count 1"), "{body}");
    stop(addr, &flag);
    thread.join().unwrap();
}

#[test]
fn the_idle_endpoint_reports_idle_and_busy() {
    let server = start(Config { api_key: Some("s3cret-key".into()), ..Config::default() });
    // Open like /health: no key, and any method answers it.
    let (status, body) = get(server.addr, "/idle");
    assert_eq!((status, json(&body)["idle"].as_bool()), (200, Some(true)));
    assert_eq!(json(&body)["answering"].as_u64(), Some(0));
    assert_eq!(json(&body)["waiting"].as_u64(), Some(0));
    assert_eq!(send(server.addr, "POST /idle HTTP/1.1\r\nHost: x\r\nContent-Length: 0\r\n\r\n").0, 200);

    // A reply being written is busy; the key gates the chat, not the probe.
    let addr = server.addr;
    let reply = std::thread::spawn(move || post(addr, &chat("slow", ""), "Authorization: Bearer s3cret-key\r\n"));
    // Poll for the stable window in which the reply is being written and nothing
    // waits, rather than assuming a fixed delay landed inside the 600 ms reply.
    let mut busy = None;
    for _ in 0..50 {
        let (status, body) = get(addr, "/idle");
        let v = json(&body);
        if status == 503
            && v["idle"].as_bool() == Some(false)
            && v["answering"].as_u64() == Some(1)
            && v["waiting"].as_u64() == Some(0)
        {
            busy = Some(v);
            break;
        }
        std::thread::sleep(Duration::from_millis(40));
    }
    assert!(busy.is_some(), "the idle endpoint never reported the reply in progress");
    assert_eq!(reply.join().unwrap().0, 200);

    // Idle again once the reply is delivered.
    let mut idle = false;
    for _ in 0..50 {
        let (status, body) = get(server.addr, "/idle");
        if status == 200 && json(&body)["idle"].as_bool() == Some(true) {
            idle = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(40));
    }
    assert!(idle, "the idle endpoint never returned to idle");
    // The probes are not counted as traffic: only the chat above counts.
    let (status, body) = get(server.addr, "/metrics");
    assert_eq!(status, 200);
    assert!(body.contains("dluth_requests_total{outcome=\"success\"} 1"), "{body}");
    server.finish();
}

#[test]
fn a_signal_stops_accepting_and_drains_the_requests_it_has() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let flag = Arc::new(AtomicBool::new(false));
    stop_on_signals(flag.clone());
    let (done_tx, done_rx) = std::sync::mpsc::channel::<Vec<String>>();
    let thread = std::thread::spawn(move || {
        let mut lines = Vec::new();
        let mut engine = Scripted { log: Arc::new(Mutex::new(Vec::new())) };
        serve(listener, &mut engine, Config { queue: 1, ..Config::default() }, flag, &mut |line| {
            lines.push(line.to_string())
        })
        .unwrap();
        let _ = done_tx.send(lines);
    });
    // The first reply is being written (it takes 600 ms). Wait for the server to
    // report it answering, rather than assuming a fixed delay landed.
    let first = std::thread::spawn(move || post(addr, &chat("slow", ""), ""));
    let mut answering = false;
    for _ in 0..50 {
        let (status, body) = get(addr, "/idle");
        if status == 503 && json(&body)["answering"].as_u64() == Some(1) {
            answering = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(40));
    }
    assert!(answering, "the first reply never started being answered");
    // The second is sent now and waits in the queue of one.
    let second = std::thread::spawn(move || post(addr, &chat("brief", ""), ""));
    let mut waiting = false;
    for _ in 0..50 {
        let (status, body) = get(addr, "/idle");
        if status == 503 && json(&body)["waiting"].as_u64() == Some(1) {
            waiting = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(40));
    }
    assert!(waiting, "the second request never queued");
    // SIGTERM ends the run: no new requests are accepted, the ones in hand are
    // finished, and `serve` returns.
    // SAFETY: `stop_on_signals` installed an async-signal-safe SIGTERM handler above,
    // so raising SIGTERM in this process sets `flag` without terminating the test runner.
    unsafe { assert_eq!(libc::raise(libc::SIGTERM), 0) };
    assert_eq!(first.join().unwrap().0, 200);
    assert_eq!(second.join().unwrap().0, 200);
    // The server exited on its own; the log holds the two replies it drained.
    let lines = done_rx.recv_timeout(Duration::from_secs(15)).expect("the server did not exit after the signal");
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert!(lines[0].ends_with("stop") && lines[1].ends_with("stop"), "{lines:?}");
    thread.join().expect("the serve thread panicked");
}

struct BatchedScripted {
    max_batch: usize,
    next_id: u64,
    active: Vec<(SessionId, String, usize)>,
    peak_active: Arc<AtomicUsize>,
    cancelled: Arc<AtomicUsize>,
}

impl Engine for BatchedScripted {
    fn name(&self) -> &str {
        "batched-scripted"
    }

    fn chat(
        &mut self,
        _request: &ChatRequest,
        _sink: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<(Finish, Usage), EngineError> {
        unreachable!("max_batch > 1 must use batched scheduler")
    }

    fn max_batch(&self) -> usize {
        self.max_batch
    }

    fn admit(&mut self, request: ChatRequest) -> Result<SessionId, EngineError> {
        let asked = request.messages.last().map(|m| m.content.clone()).unwrap_or_default();
        if asked == "refuse" {
            return Err(EngineError::Refused("bad prompt".into()));
        }
        assert!(self.active.len() < self.max_batch, "admitted past max_batch");
        self.next_id += 1;
        let id = SessionId(self.next_id);
        self.active.push((id, asked, 0));
        self.peak_active.fetch_max(self.active.len(), Ordering::SeqCst);
        Ok(id)
    }

    fn step_batch(&mut self) -> Vec<SessionEvent> {
        std::thread::sleep(Duration::from_millis(25));
        let mut events = Vec::new();
        let mut done = Vec::new();
        for (idx, (id, prompt, step)) in self.active.iter_mut().enumerate() {
            let pieces = if prompt == "long" { 20 } else { 4 };
            if *step < pieces {
                events.push(SessionEvent::Delta { id: *id, delta: Delta::Content(format!("{prompt}[{}]", *step)) });
                *step += 1;
            }
            if *step >= pieces {
                done.push(idx);
            }
        }
        for idx in done.into_iter().rev() {
            let (id, _, steps) = self.active.remove(idx);
            events.push(SessionEvent::Finished {
                id,
                finish: Finish::Stop,
                usage: Usage { prompt_tokens: 2, completion_tokens: steps, sweeps: steps, ..Usage::default() },
            });
        }
        events
    }

    fn cancel_session(&mut self, id: SessionId) -> Option<Usage> {
        let pos = self.active.iter().position(|(sid, _, _)| *sid == id)?;
        let (_, _, steps) = self.active.remove(pos);
        self.cancelled.fetch_add(1, Ordering::SeqCst);
        Some(Usage { prompt_tokens: 2, completion_tokens: steps, sweeps: steps, ..Usage::default() })
    }
}

#[test]
fn batched_server_runs_concurrent_clients_tracks_idle_and_isolates_dropped_peer() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let flag = Arc::new(AtomicBool::new(false));
    let peak_active = Arc::new(AtomicUsize::new(0));
    let cancelled = Arc::new(AtomicUsize::new(0));
    let (stop_flag, peak_bg, cancel_bg) = (flag.clone(), peak_active.clone(), cancelled.clone());
    let thread = std::thread::spawn(move || {
        let mut lines = Vec::new();
        let mut engine = BatchedScripted {
            max_batch: 4,
            next_id: 0,
            active: Vec::new(),
            peak_active: peak_bg,
            cancelled: cancel_bg,
        };
        serve(listener, &mut engine, Config { queue: 8, ..Config::default() }, stop_flag, &mut |line| {
            lines.push(line.to_string())
        })
        .unwrap();
        lines
    });

    // 1. Launch 8 concurrent clients (4 streaming, 4 non-streaming) against max_batch=4.
    let mut handles = Vec::new();
    for i in 0..8usize {
        let stream = i % 2 == 0;
        let label = format!("c{i}");
        handles.push(std::thread::spawn(move || {
            let extra = if stream { r#","stream":true"# } else { "" };
            let (status, body) = post(addr, &chat(&label, extra), "");
            (label, stream, status, body)
        }));
    }
    let mut saw_multi_answering = false;
    for _ in 0..40 {
        let (status, body) = get(addr, "/idle");
        if status == 503 && json(&body)["answering"].as_u64().unwrap_or(0) >= 2 {
            saw_multi_answering = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    for h in handles {
        let (label, stream, status, body) = h.join().unwrap();
        assert_eq!(status, 200, "client {label} failed: {body}");
        let want = format!("{label}[0]{label}[1]{label}[2]{label}[3]");
        if stream {
            let events: Vec<&str> = body.split("\n\n").filter_map(|e| e.strip_prefix("data: ")).collect();
            assert_eq!(*events.last().unwrap(), "[DONE]");
            let mut got = String::new();
            for ev in &events[..events.len() - 1] {
                if let Some(c) = json(ev)["choices"][0]["delta"]["content"].as_str() {
                    got.push_str(c);
                }
            }
            assert_eq!(got, want, "streamed reply for {label} mixed with another client");
        } else {
            assert_eq!(json(&body)["choices"][0]["message"]["content"], want);
        }
    }
    assert!(peak_active.load(Ordering::SeqCst) >= 2, "scheduler must advance multiple clients concurrently");
    assert!(saw_multi_answering, "/idle must report answering >= 2 during concurrent batch");

    // 2. Prompt refusal returns 400 and does not leak the answering count.
    let (status, _) = post(addr, &chat("refuse", ""), "");
    assert_eq!(status, 400);

    // 3. A dropped client is cancelled without blocking or corrupting its concurrent sibling.
    let drop_req = chat("long", r#","stream":true"#);
    let mut drop_sock = TcpStream::connect(addr).unwrap();
    write!(drop_sock, "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{drop_req}", drop_req.len())
        .unwrap();
    let sibling = std::thread::spawn(move || post(addr, &chat("sib", ""), ""));
    std::thread::sleep(Duration::from_millis(40));
    drop(drop_sock);
    let (sib_status, sib_body) = sibling.join().unwrap();
    assert_eq!(sib_status, 200, "{sib_body}");
    assert_eq!(json(&sib_body)["choices"][0]["message"]["content"], "sib[0]sib[1]sib[2]sib[3]");

    // Wait briefly for the cancelled peer to be noticed and drained.
    let mut drained = false;
    for _ in 0..40 {
        let (status, body) = get(addr, "/idle");
        if status == 200 && json(&body)["idle"] == true && json(&body)["answering"] == 0 {
            drained = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(drained, "/idle must return 200 idle=true after all concurrent and cancelled sessions finish");
    assert!(cancelled.load(Ordering::SeqCst) >= 1, "dropped peer must trigger engine.cancel_session");

    stop(addr, &flag);
    let _ = thread.join().unwrap();
}

#[test]
fn batched_qwen4_http_server_matches_solo_across_concurrent_clients() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-qwen4");
    let cfg = qwen4::load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let tokenizer = Tokenizer::from_dir(&dir).unwrap();

    let prompts = ["alpha", "bravo", "charlie", "delta"];
    let mut wants = Vec::new();
    {
        let mut solo = Qwen4Engine::new(
            Qwen4Cpu::new(cfg.clone(), &weights, 128).unwrap(),
            &tokenizer,
            Options { name: "tiny-qwen4".into(), guesses: 0, prompt_batch: 4, ..Options::default() },
        );
        for p in &prompts {
            let req = ChatRequest {
                model: None,
                messages: vec![Message::text(Role::User, *p)],
                tools: Vec::new(),
                max_tokens: Some(8),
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
                effort: Some(dluth_model::inkling::prompt::Effort::None),
            };
            let mut content = String::new();
            solo.chat(&req, &mut |d| {
                if let Delta::Content(t) = d {
                    content.push_str(&t);
                }
                true
            })
            .unwrap();
            wants.push(content);
        }
    }

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let flag = Arc::new(AtomicBool::new(false));
    let stop_flag = flag.clone();
    let server = std::thread::spawn(move || {
        let weights = Weights::open_dir(&dir).unwrap();
        let tokenizer = Tokenizer::from_dir(&dir).unwrap();
        let model = Qwen4Cpu::new_with_slots(cfg, &weights, 128, 4).unwrap();
        let mut engine = Qwen4Engine::new(
            model,
            &tokenizer,
            Options { name: "tiny-qwen4".into(), guesses: 0, prompt_batch: 4, ..Options::default() },
        );
        serve(listener, &mut engine, Config { queue: 8, ..Config::default() }, stop_flag, &mut |_| {}).unwrap();
    });

    let mut handles = Vec::new();
    for (idx, p) in prompts.iter().enumerate() {
        let stream = idx % 2 == 0;
        let prompt = (*p).to_string();
        handles.push(std::thread::spawn(move || {
            let extra = if stream {
                r#","max_tokens":8,"temperature":0,"seed":0,"reasoning_effort":"none","stream":true"#
            } else {
                r#","max_tokens":8,"temperature":0,"seed":0,"reasoning_effort":"none""#
            };
            let (status, body) = post(addr, &chat(&prompt, extra), "");
            (idx, stream, status, body)
        }));
    }
    for h in handles {
        let (idx, stream, status, body) = h.join().unwrap();
        assert_eq!(status, 200, "prompt {} failed: {body}", prompts[idx]);
        let got = if stream {
            let events: Vec<&str> = body.split("\n\n").filter_map(|e| e.strip_prefix("data: ")).collect();
            assert_eq!(*events.last().unwrap(), "[DONE]");
            let mut out = String::new();
            for ev in &events[..events.len() - 1] {
                if let Some(c) = json(ev)["choices"][0]["delta"]["content"].as_str() {
                    out.push_str(c);
                }
            }
            out
        } else {
            json(&body)["choices"][0]["message"]["content"].as_str().unwrap().to_string()
        };
        assert_eq!(got, wants[idx], "concurrent HTTP reply for {} diverged from solo", prompts[idx]);
    }

    let (status, body) = get(addr, "/idle");
    assert_eq!(status, 200, "{body}");
    assert_eq!(json(&body)["idle"], true);
    assert_eq!(json(&body)["answering"], 0);

    stop(addr, &flag);
    server.join().unwrap();
}

fn make_test_bmp(width: u32, height: u32, pixel: impl Fn(u32, u32) -> [u8; 3]) -> Vec<u8> {
    let row_bytes = (width * 3).div_ceil(4) * 4;
    let pixel_bytes = row_bytes * height;
    let file_size = 54 + pixel_bytes;
    let mut buf = Vec::with_capacity(file_size as usize);
    buf.extend_from_slice(b"BM");
    buf.extend_from_slice(&file_size.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&54u32.to_le_bytes());
    buf.extend_from_slice(&40u32.to_le_bytes());
    buf.extend_from_slice(&(width as i32).to_le_bytes());
    buf.extend_from_slice(&(height as i32).to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&24u16.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&pixel_bytes.to_le_bytes());
    buf.extend_from_slice(&2835i32.to_le_bytes());
    buf.extend_from_slice(&2835i32.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    for y in (0..height).rev() {
        for x in 0..width {
            let [r, g, b] = pixel(x, y);
            buf.extend_from_slice(&[b, g, r]);
        }
        buf.extend(std::iter::repeat_n(0u8, (row_bytes - width * 3) as usize));
    }
    buf
}

fn encode_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 { TABLE[((n >> 6) & 63) as usize] as char } else { '=' });
        out.push(if chunk.len() > 2 { TABLE[(n & 63) as usize] as char } else { '=' });
    }
    out
}

#[test]
fn batched_qwen4_http_server_handles_mixed_multimodal_and_text_concurrently() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-qwen4-multimodal");
    let cfg = qwen4::load_config(&dir).unwrap();
    let vis_cfg = cfg.vision.unwrap();
    let img_prep = qwen4::load_image_preprocessor_config(&dir, &vis_cfg).unwrap();
    let vid_prep = qwen4::load_video_preprocessor_config(&dir, &vis_cfg).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let tokenizer = Tokenizer::from_dir(&dir).unwrap();

    let img_bytes = make_test_bmp(8, 8, |x, y| [(x * 31) as u8, (y * 31) as u8, 180]);
    let vid_frames: Vec<Vec<u8>> =
        (0..4).map(|f| make_test_bmp(8, 8, |x, y| [((x * 29 + f * 37) % 256) as u8, (y * 29) as u8, 190])).collect();
    let img_url = format!("data:image/bmp;base64,{}", encode_base64(&img_bytes));
    let vid_urls: Vec<String> =
        vid_frames.iter().map(|f| format!("data:image/bmp;base64,{}", encode_base64(f))).collect();

    let http_bodies = [
        serde_json::json!({
            "messages": [{"role": "user", "content": "plain text prompt"}],
            "max_tokens": 5, "temperature": 0.0, "seed": 0, "reasoning_effort": "none", "stream": true
        })
        .to_string(),
        serde_json::json!({
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": img_url}},
                {"type": "text", "text": "describe image"}
            ]}],
            "max_tokens": 5, "temperature": 0.0, "seed": 0, "reasoning_effort": "none", "stream": false
        })
        .to_string(),
        serde_json::json!({
            "messages": [{"role": "user", "content": [
                {"type": "video", "video": vid_urls, "fps": 2.0},
                {"type": "text", "text": "describe clip"}
            ]}],
            "max_tokens": 5, "temperature": 0.0, "seed": 0, "reasoning_effort": "none", "stream": true
        })
        .to_string(),
    ];

    // Solo reference replies from a 1-slot vision engine.
    let mut wants = Vec::new();
    {
        let vis = qwen4::Qwen4Vision::load(vis_cfg, &weights).unwrap();
        let mut solo = Qwen4Engine::new(
            Qwen4Cpu::new(cfg.clone(), &weights, 128).unwrap(),
            &tokenizer,
            Options { name: "tiny-qwen4-mm".into(), guesses: 0, prompt_batch: 2, ..Options::default() },
        )
        .with_vision(Box::new(vis), img_prep)
        .with_video_prep(vid_prep);
        for body in &http_bodies {
            let req = dluth_serve::api::parse_chat(body.as_bytes()).unwrap();
            let mut content = String::new();
            solo.chat(&req, &mut |d| {
                if let Delta::Content(t) = d {
                    content.push_str(&t);
                }
                true
            })
            .unwrap();
            wants.push(content);
        }
    }

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let flag = Arc::new(AtomicBool::new(false));
    let stop_flag = flag.clone();
    let server = std::thread::spawn(move || {
        let weights = Weights::open_dir(&dir).unwrap();
        let tokenizer = Tokenizer::from_dir(&dir).unwrap();
        let vis = qwen4::Qwen4Vision::load(vis_cfg, &weights).unwrap();
        let model = Qwen4Cpu::new_with_slots(cfg, &weights, 128, 3).unwrap();
        let mut engine = Qwen4Engine::new(
            model,
            &tokenizer,
            Options { name: "tiny-qwen4-mm".into(), guesses: 0, prompt_batch: 2, ..Options::default() },
        )
        .with_vision(Box::new(vis), img_prep)
        .with_video_prep(vid_prep);
        serve(listener, &mut engine, Config { queue: 8, ..Config::default() }, stop_flag, &mut |_| {}).unwrap();
    });

    let mut handles = Vec::new();
    for (idx, body) in http_bodies.into_iter().enumerate() {
        let stream = idx != 1;
        handles.push(std::thread::spawn(move || {
            let (status, resp) = post(addr, &body, "");
            (idx, stream, status, resp)
        }));
    }
    for h in handles {
        let (idx, stream, status, resp) = h.join().unwrap();
        assert_eq!(status, 200, "mixed multimodal client {idx} failed: {resp}");
        let got = if stream {
            let events: Vec<&str> = resp.split("\n\n").filter_map(|e| e.strip_prefix("data: ")).collect();
            assert_eq!(*events.last().unwrap(), "[DONE]");
            let mut out = String::new();
            for ev in &events[..events.len() - 1] {
                if let Some(c) = json(ev)["choices"][0]["delta"]["content"].as_str() {
                    out.push_str(c);
                }
            }
            out
        } else {
            json(&resp)["choices"][0]["message"]["content"].as_str().unwrap().to_string()
        };
        assert_eq!(got, wants[idx], "concurrent mixed multimodal HTTP client {idx} diverged from solo");
    }

    stop(addr, &flag);
    server.join().unwrap();
}

#[test]
fn queued_streaming_requests_receive_keepalives_and_drop_when_client_leaves() {
    let server = start(Config { queue: 2, keepalive: Duration::from_millis(60), ..Config::default() });
    let addr = server.addr;

    // 1. Occupy the single model slot for 600 ms so the next streaming request waits in the queue.
    let first = std::thread::spawn(move || post(addr, &chat("slow", ""), ""));
    std::thread::sleep(Duration::from_millis(80));

    // 2. Connect a streaming request directly and verify HTTP 200 + `: keepalive` arrive while
    //    `first` is still running, before the assistant reply streams to completion.
    let req_body = chat("hi", r#","stream":true"#);
    let mut queued = TcpStream::connect(addr).unwrap();
    let deadline = std::time::Instant::now() + Duration::from_millis(450);
    let mut prefix = Vec::new();
    let mut chunk = [0u8; 256];
    write!(
        queued,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{req_body}",
        req_body.len()
    )
    .unwrap();
    while let Some(remaining) = deadline.checked_duration_since(std::time::Instant::now()) {
        if remaining.is_zero() {
            break;
        }
        queued.set_read_timeout(Some(remaining)).unwrap();
        let n = queued.read(&mut chunk).unwrap();
        assert!(n > 0, "queued stream closed prematurely");
        prefix.extend_from_slice(&chunk[..n]);
        if String::from_utf8_lossy(&prefix).contains(": keepalive\n\n") {
            break;
        }
    }
    let early = String::from_utf8_lossy(&prefix).into_owned();
    assert!(early.starts_with("HTTP/1.1 200 OK\r\n"), "expected SSE headers while queued: {early:?}");
    assert!(early.contains(": keepalive\n\n"), "expected SSE keepalive while queued: {early:?}");
    assert!(!early.contains("data: "), "first data event should not arrive before slow finishes: {early:?}");
    let (idle_status, idle_body) = get(addr, "/idle");
    let idle = json(&idle_body);
    assert_eq!(
        (idle_status, idle["answering"].as_u64(), idle["waiting"].as_u64()),
        (503, Some(1), Some(1)),
        "keepalive must arrive while the request is still queued behind slow: {idle_body}"
    );

    // Drain the rest of the queued stream after `first` finishes.
    queued.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let mut rest = Vec::new();
    queued.read_to_end(&mut rest).unwrap();
    let full = format!("{early}{}", String::from_utf8_lossy(&rest));
    assert_eq!(full.matches("HTTP/1.1 ").count(), 1, "headers must be written only once: {full:?}");
    assert!(full.contains("data: [DONE]\n\n"), "queued stream must complete cleanly: {full:?}");
    assert_eq!(first.join().unwrap().0, 200);

    // 3. A queued streaming request whose prompt is later refused after keepalives began must
    //    report the error as an SSE data event, never a second HTTP status line.
    let blocker = std::thread::spawn(move || post(addr, &chat("slow", ""), ""));
    std::thread::sleep(Duration::from_millis(80));
    let refused_handle = std::thread::spawn(move || post(addr, &chat("refuse", r#","stream":true"#), ""));
    assert_eq!(blocker.join().unwrap().0, 200);
    let (status, body) = refused_handle.join().unwrap();
    assert_eq!(status, 200, "stream already started with keepalive: {body:?}");
    assert!(body.contains(": keepalive\n\n"), "expected queued keepalive before refusal: {body:?}");
    assert!(!body.contains("HTTP/1.1 400"), "must not emit a second status line: {body:?}");
    let last = body.split("\n\n").filter(|e| !e.is_empty()).last().unwrap();
    assert_eq!(json(last.strip_prefix("data: ").unwrap())["error"]["message"], "that is too long");

    // 4. A client that disconnects while waiting in the queue (even non-streaming, where no
    //    keepalive writes occur) is dropped via `peer_closed` before the engine runs it and
    //    decrements the waiting gauge cleanly.
    let blocker2 = std::thread::spawn(move || post(addr, &chat("slow", ""), ""));
    std::thread::sleep(Duration::from_millis(80));
    let drop_body = chat("should-not-run", "");
    let mut dropper = TcpStream::connect(addr).unwrap();
    write!(
        dropper,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{drop_body}",
        drop_body.len()
    )
    .unwrap();
    std::thread::sleep(Duration::from_millis(100));
    drop(dropper);
    // While `blocker2` is still answering, the queue keeper must notice the closed socket and
    // drop the waiting count back to 0 so the queue slot is freed immediately.
    let mut cleared_while_busy = false;
    for _ in 0..25 {
        let (status, body) = get(addr, "/idle");
        let v = json(&body);
        if status == 503 && v["answering"].as_u64() == Some(1) && v["waiting"].as_u64() == Some(0) {
            cleared_while_busy = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(cleared_while_busy, "disconnected queued request must free its queue slot while the model is still busy");
    let follow = std::thread::spawn(move || post(addr, &chat("hi", ""), ""));
    assert_eq!(blocker2.join().unwrap().0, 200);
    assert_eq!(follow.join().unwrap().0, 200);

    let (status, metrics) = get(addr, "/metrics");
    assert_eq!(status, 200);
    assert!(metrics.contains("dluth_requests_waiting 0"), "{metrics}");
    let asked = server.asked.lock().unwrap().clone();
    assert!(
        !asked.iter().any(|s| s == "should-not-run"),
        "disconnected queued request must never reach the engine: {asked:?}"
    );
    server.finish();
}

/// Verifies that `serve_batched` reclaims a cancelled active session's hot KV slot BEFORE
/// admitting a queued follow-up request, and leaks zero slots across repeated abort-and-retry
/// cycles.
#[test]
fn batched_scheduler_reclaims_cancelled_slot_before_admitting_followup() {
    struct ReclaimOrderEngine {
        next_id: u64,
        active: Vec<(SessionId, String, usize)>,
        hot_reclaimed: bool,
        reclaimed_hits: Arc<AtomicUsize>,
        cancelled: Arc<AtomicUsize>,
        step_entered: Arc<AtomicBool>,
    }

    impl Engine for ReclaimOrderEngine {
        fn name(&self) -> &str {
            "reclaim-order"
        }

        fn chat(
            &mut self,
            _request: &ChatRequest,
            _sink: &mut dyn FnMut(Delta) -> bool,
        ) -> Result<(Finish, Usage), EngineError> {
            unreachable!("max_batch > 1 must use batched scheduler")
        }

        fn max_batch(&self) -> usize {
            2
        }

        fn admit(&mut self, request: ChatRequest) -> Result<SessionId, EngineError> {
            let asked = request.messages.last().map(|m| m.content.clone()).unwrap_or_default();
            assert!(self.active.len() < 2, "admitted past max_batch");
            if asked == "retry" && self.hot_reclaimed {
                self.reclaimed_hits.fetch_add(1, Ordering::SeqCst);
                self.hot_reclaimed = false;
            }
            self.next_id += 1;
            let id = SessionId(self.next_id);
            self.active.push((id, asked, 0));
            Ok(id)
        }

        fn step_batch(&mut self) -> Vec<SessionEvent> {
            self.step_entered.store(true, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(80));
            let mut events = Vec::new();
            let mut done = Vec::new();
            for (idx, (id, prompt, step)) in self.active.iter_mut().enumerate() {
                let pieces = if prompt == "abort-me" { 40 } else { 1 };
                if *step < pieces {
                    events.push(SessionEvent::Delta { id: *id, delta: Delta::Content("ok".into()) });
                    *step += 1;
                }
                if *step >= pieces {
                    done.push(idx);
                }
            }
            for idx in done.into_iter().rev() {
                let (id, _, steps) = self.active.remove(idx);
                events.push(SessionEvent::Finished {
                    id,
                    finish: Finish::Stop,
                    usage: Usage { prompt_tokens: 4, completion_tokens: steps, sweeps: steps, ..Usage::default() },
                });
            }
            events
        }

        fn cancel_session(&mut self, id: SessionId) -> Option<Usage> {
            let pos = self.active.iter().position(|(sid, _, _)| *sid == id)?;
            let (_, prompt, steps) = self.active.remove(pos);
            if prompt == "abort-me" {
                self.hot_reclaimed = true;
            }
            self.cancelled.fetch_add(1, Ordering::SeqCst);
            Some(Usage { prompt_tokens: 4, completion_tokens: steps, sweeps: steps, ..Usage::default() })
        }
    }

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let flag = Arc::new(AtomicBool::new(false));
    let reclaimed_hits = Arc::new(AtomicUsize::new(0));
    let cancelled = Arc::new(AtomicUsize::new(0));
    let step_entered = Arc::new(AtomicBool::new(false));
    let (stop_flag, hits_bg, cancel_bg, step_bg) =
        (flag.clone(), reclaimed_hits.clone(), cancelled.clone(), step_entered.clone());
    let thread = std::thread::spawn(move || {
        let mut engine = ReclaimOrderEngine {
            next_id: 0,
            active: Vec::new(),
            hot_reclaimed: false,
            reclaimed_hits: hits_bg,
            cancelled: cancel_bg,
            step_entered: step_bg,
        };
        serve(listener, &mut engine, Config { queue: 8, ..Config::default() }, stop_flag, &mut |_| {}).unwrap();
    });

    // Repeat cancel-and-immediate-retry cycles while step_batch is in flight.
    // Because max_batch is 2, an engine that admits before reclaiming would admit "retry"
    // into slot 1 before calling cancel_session("abort-me"), missing `hot_reclaimed`.
    const CYCLES: usize = 6;
    for _ in 0..CYCLES {
        step_entered.store(false, Ordering::SeqCst);
        let body = chat("abort-me", r#","stream":true"#);
        let mut client = TcpStream::connect(addr).unwrap();
        write!(
            client,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        // Wait until `step_batch` is sleeping on "abort-me".
        for _ in 0..40 {
            if step_entered.load(Ordering::SeqCst) {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(step_entered.load(Ordering::SeqCst), "abort-me never entered step_batch");
        // Drop client A and immediately send follow-up "retry" while step_batch is still sleeping.
        drop(client);
        let (status, reply) = post(addr, &chat("retry", ""), "");
        assert_eq!(status, 200, "retry failed: {reply}");
        assert_eq!(json(&reply)["choices"][0]["message"]["content"], "ok");
    }

    assert_eq!(cancelled.load(Ordering::SeqCst), CYCLES);
    assert_eq!(
        reclaimed_hits.load(Ordering::SeqCst),
        CYCLES,
        "every follow-up must see the cancelled slot reclaimed before admission"
    );
    let (status, idle_body) = get(addr, "/idle");
    assert_eq!(status, 200, "slots leaked after cancel-reclaim cycles: {idle_body}");
    let (status, metrics) = get(addr, "/metrics");
    assert_eq!(status, 200);
    assert!(metrics.contains(&format!("dluth_cancel_reclaim_total {CYCLES}")), "{metrics}");

    stop(addr, &flag);
    thread.join().unwrap();
}

/// Verifies that when a multi-node worker rank dies mid-collective, rank 0 aborts within
/// `comm_step_timeout`, flips `/health` and `/healthz` to HTTP 503 (`degraded`), and exits
/// cleanly with an error when `exit_on_peer_loss` is enabled.
#[test]
fn peer_loss_flips_health_to_503_and_aborts_cleanly_when_configured() {
    use dluth_model::comm::{Comm, TcpBootstrap};

    struct CommEngine {
        comm: Arc<TcpBootstrap>,
    }

    impl Engine for CommEngine {
        fn name(&self) -> &str {
            "comm-engine"
        }

        fn chat(
            &mut self,
            _request: &ChatRequest,
            sink: &mut dyn FnMut(Delta) -> bool,
        ) -> Result<(Finish, Usage), EngineError> {
            let mut buf = [1.0f32; 2];
            self.comm.allreduce_sum_f32(&mut buf).map_err(|e| EngineError::Failed(e.to_string()))?;
            let _ = sink(Delta::Content("ok".into()));
            Ok((Finish::Stop, Usage { prompt_tokens: 1, completion_tokens: 1, ..Usage::default() }))
        }

        fn is_degraded(&self) -> bool {
            self.comm.is_peer_lost()
        }
    }

    // 1. Non-exiting mode: verify /health and /healthz flip from 200 to 503 after worker loss.
    let comm_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let comm_addr = comm_listener.local_addr().unwrap().to_string();
    let worker_h = std::thread::spawn(move || {
        TcpBootstrap::connect_with_timeouts(1, 2, &comm_addr, Duration::from_secs(2), Some(Duration::from_millis(120)))
            .unwrap()
    });
    let master = Arc::new(
        TcpBootstrap::from_listener_with_timeouts(
            comm_listener,
            2,
            Duration::from_secs(2),
            Some(Duration::from_millis(120)),
        )
        .unwrap(),
    );
    let worker = worker_h.join().unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let flag = Arc::new(AtomicBool::new(false));
    let (stop_flag, master_bg) = (flag.clone(), Arc::clone(&master));
    let server_thread = std::thread::spawn(move || {
        let mut engine = CommEngine { comm: master_bg };
        serve(listener, &mut engine, Config { exit_on_peer_loss: false, ..Config::default() }, stop_flag, &mut |_| {})
    });

    assert_eq!(get(addr, "/health").0, 200);
    assert_eq!(get(addr, "/healthz").0, 200);

    // Drop the worker without participating in the next collective, then issue a chat request.
    drop(worker);
    let started = std::time::Instant::now();
    let (status, body) = post(addr, &chat("hello", ""), "");
    assert_eq!(status, 500, "peer loss must fail in-flight request cleanly: {body}");
    assert!(body.contains("peer lost"), "expected peer lost diagnostic: {body}");
    assert!(started.elapsed() < Duration::from_secs(2), "peer loss hung past step timeout");

    // Both /health and /healthz must now report HTTP 503 degraded.
    let (h_status, h_body) = get(addr, "/health");
    assert_eq!(h_status, 503, "/health must degrade to 503: {h_body}");
    assert_eq!(json(&h_body)["status"], "degraded");
    let (hz_status, _) = get(addr, "/healthz");
    assert_eq!(hz_status, 503, "/healthz must degrade to 503");

    stop(addr, &flag);
    server_thread.join().unwrap().unwrap();

    // 2. Exiting mode (`exit_on_peer_loss: true`): `serve()` stops and returns an error.
    let comm_listener2 = TcpListener::bind("127.0.0.1:0").unwrap();
    let comm_addr2 = comm_listener2.local_addr().unwrap().to_string();
    let worker_h2 = std::thread::spawn(move || {
        TcpBootstrap::connect_with_timeouts(1, 2, &comm_addr2, Duration::from_secs(2), Some(Duration::from_millis(120)))
            .unwrap()
    });
    let master2 = Arc::new(
        TcpBootstrap::from_listener_with_timeouts(
            comm_listener2,
            2,
            Duration::from_secs(2),
            Some(Duration::from_millis(120)),
        )
        .unwrap(),
    );
    let worker2 = worker_h2.join().unwrap();

    let listener2 = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr2 = listener2.local_addr().unwrap();
    let flag2 = Arc::new(AtomicBool::new(false));
    let (stop_flag2, master_bg2) = (flag2.clone(), Arc::clone(&master2));
    let server_thread2 = std::thread::spawn(move || {
        let mut engine = CommEngine { comm: master_bg2 };
        serve(listener2, &mut engine, Config { exit_on_peer_loss: true, ..Config::default() }, stop_flag2, &mut |_| {})
    });
    drop(worker2);
    let (status2, _) = post(addr2, &chat("hello", ""), "");
    assert_eq!(status2, 500);
    let exit_res = server_thread2.join().unwrap();
    assert!(exit_res.is_err(), "exit_on_peer_loss must return an error so orchestrators restart the pod");
}
