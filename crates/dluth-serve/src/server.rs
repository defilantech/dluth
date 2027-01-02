//! The server: connections in, one generation at a time.
//!
//! Each connection is read and checked on a thread of its own, so that a slow client, a
//! health check or a bad request never waits for a generation. A chat request that checks
//! out is put in a short queue. The thread that called `serve` owns the model, takes the
//! requests one at a time and writes each reply to its connection as it is produced.
//! When the queue is full, a request is told so at once instead of waiting unseen.
//!
//! `GET /idle` says whether a reply is being written or a request waits, so a router or
//! an operator can drain before a roll. A SIGTERM or SIGINT ends the run the same way
//! `stop` does: no new requests are accepted, the ones in hand are finished, and `serve`
//! returns.

use crate::api::{self, ChatRequest, Envelope, ModelInfo, Usage};
use crate::engine::{Engine, EngineError, Finish, SessionEvent, SessionId};
use crate::http::{self, Request};
use crate::metrics::{Metrics, Outcome};
use crate::reply::Delta;
use serde_json::json;
use std::cell::RefCell;
use std::collections::VecDeque;
use std::io::{self, BufReader, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[derive(Clone, Debug)]
pub struct Config {
    /// If set, requests under `/v1/` must carry `Authorization: Bearer <key>`.
    pub api_key: Option<String>,
    /// Chat requests that may wait for the model. One more is being answered.
    pub queue: usize,
    /// How long a connection may take to send its whole request, and how long each write
    /// of a reply may take to be accepted.
    pub patience: Duration,
    /// Connections being read at once; more are turned away.
    pub connections: usize,
    /// Interval between SSE comment keepalives written during long prompt prefills (`0` disables).
    pub keepalive: Duration,
    /// The numbers `/metrics` renders. Shared by every reader thread, the acceptor and
    /// the generation thread; cloning the `Arc` is the sharing.
    pub metrics: Arc<Metrics>,
    /// Shared flag flipped to `true` when an unrecoverable cluster peer loss is observed so
    /// `/health` and `/healthz` immediately report HTTP 503 (`degraded`).
    pub degraded: Arc<AtomicBool>,
    /// When true, observing a cluster peer loss also stops the server and returns an error so
    /// an orchestrator (such as LLMKube/Kubernetes) restarts the pod automatically.
    pub exit_on_peer_loss: bool,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            api_key: None,
            queue: 8,
            patience: Duration::from_secs(30),
            connections: 64,
            keepalive: Duration::from_secs(5),
            metrics: Arc::new(Metrics::new()),
            degraded: Arc::new(AtomicBool::new(false)),
            exit_on_peer_loss: false,
        }
    }
}

/// Asks a running `serve` to return: set the flag, then make one connection so that the
/// wait for connections wakes up and sees it.
pub fn stop(addr: SocketAddr, flag: &AtomicBool) {
    flag.store(true, Ordering::SeqCst);
    let _ = TcpStream::connect(addr);
}

/// The flag the signal handlers set. A handler is a C callback and cannot capture, so
/// the address of the run's flag is kept here; `stop_on_signals` stores it before the
/// handlers are installed.
static SIGNAL_FLAG: AtomicPtr<AtomicBool> = AtomicPtr::new(std::ptr::null_mut());

/// Sets the stop flag from a signal. A lock-free atomic store, which is what a signal
/// handler may do.
extern "C" fn note_stop_signal(_signal: libc::c_int) {
    // SAFETY: `stop_on_signals` stores the address before the handlers are installed,
    // and keeps the flag alive for the life of the process, so the pointer is never
    // null and never dangling while a signal can find it.
    unsafe {
        let flag = SIGNAL_FLAG.load(Ordering::SeqCst);
        if !flag.is_null() {
            (*flag).store(true, Ordering::SeqCst);
        }
    }
}

/// Installs handlers for SIGTERM and SIGINT that set `flag`, the same flag `stop` sets:
/// `serve` stops accepting new requests, finishes the ones it has, and returns. The
/// flag is kept alive for the life of the process (one small leak per call), so a
/// signal that arrives after the run has ended is still safe.
pub fn stop_on_signals(flag: Arc<AtomicBool>) {
    // SAFETY: leaking keeps the flag alive for the rest of the process, so the address
    // stored for the handler can never dangle.
    let flag: &'static AtomicBool = Box::leak(Box::new(flag));
    // SAFETY: the address is stored before the handlers are installed, and the handler
    // only stores to an atomic through it. A zeroed `sigaction` has an empty signal
    // mask (nothing is blocked while the handler runs) and a null restorer; SA_RESTART
    // makes the kernel resume interrupted reads and writes instead of failing them.
    unsafe {
        SIGNAL_FLAG.store(flag as *const AtomicBool as *mut AtomicBool, Ordering::SeqCst);
        let mut action: libc::sigaction = std::mem::zeroed();
        action.sa_sigaction = note_stop_signal as extern "C" fn(libc::c_int) as libc::sighandler_t;
        action.sa_flags = libc::SA_RESTART;
        for signal in [libc::SIGTERM, libc::SIGINT] {
            libc::sigaction(signal, &action, std::ptr::null_mut());
        }
    }
}

struct Job {
    request: ChatRequest,
    stream: TcpStream,
    started: bool,
    last_ping: Instant,
}

enum QueueSendError {
    Full(Box<Job>),
    Disconnected(Box<Job>),
}

enum QueueTryRecv {
    Item(Box<Job>),
    Empty,
    Disconnected,
}

enum QueueRecvTimeout {
    Item(Box<Job>),
    Timeout,
    Disconnected,
}

struct QueueState {
    capacity: usize,
    senders: usize,
    closed: bool,
    items: VecDeque<Job>,
}

struct JobQueue {
    state: Mutex<QueueState>,
    changed: Condvar,
}

struct QueueSender {
    inner: Arc<JobQueue>,
}

struct QueueReceiver {
    inner: Arc<JobQueue>,
}

fn job_queue(capacity: usize) -> (QueueSender, QueueReceiver) {
    let inner = Arc::new(JobQueue {
        state: Mutex::new(QueueState { capacity, senders: 1, closed: false, items: VecDeque::with_capacity(capacity) }),
        changed: Condvar::new(),
    });
    (QueueSender { inner: Arc::clone(&inner) }, QueueReceiver { inner })
}

impl Clone for QueueSender {
    fn clone(&self) -> Self {
        let mut guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.senders += 1;
        drop(guard);
        QueueSender { inner: Arc::clone(&self.inner) }
    }
}

impl Drop for QueueSender {
    fn drop(&mut self) {
        let mut guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.senders = guard.senders.saturating_sub(1);
        if guard.senders == 0 {
            self.inner.changed.notify_all();
        }
    }
}

impl QueueSender {
    fn try_send(&self, job: Job) -> Result<(), QueueSendError> {
        let mut guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.closed || guard.senders == 0 {
            return Err(QueueSendError::Disconnected(Box::new(job)));
        }
        if guard.items.len() >= guard.capacity {
            return Err(QueueSendError::Full(Box::new(job)));
        }
        guard.items.push_back(job);
        self.inner.changed.notify_all();
        Ok(())
    }
}

impl Drop for QueueReceiver {
    fn drop(&mut self) {
        let mut guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.closed = true;
        guard.items.clear();
        self.inner.changed.notify_all();
    }
}

impl QueueReceiver {
    fn queue(&self) -> Arc<JobQueue> {
        Arc::clone(&self.inner)
    }

    fn pop_front_locked(&self, guard: &mut QueueState) -> Option<Job> {
        let job = guard.items.pop_front()?;
        if guard.items.is_empty() && guard.senders == 0 {
            self.inner.changed.notify_all();
        }
        Some(job)
    }

    fn recv(&self) -> Option<Job> {
        let mut guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(job) = self.pop_front_locked(&mut guard) {
                return Some(job);
            }
            if guard.senders == 0 {
                return None;
            }
            guard = self.inner.changed.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn recv_timeout(&self, timeout: Duration) -> QueueRecvTimeout {
        let deadline = Instant::now() + timeout;
        let mut guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(job) = self.pop_front_locked(&mut guard) {
                return QueueRecvTimeout::Item(Box::new(job));
            }
            if guard.senders == 0 {
                return QueueRecvTimeout::Disconnected;
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return QueueRecvTimeout::Timeout;
            }
            let (next, _) = self.inner.changed.wait_timeout(guard, left).unwrap_or_else(|e| e.into_inner());
            guard = next;
        }
    }

    fn try_recv(&self) -> QueueTryRecv {
        let mut guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(job) = self.pop_front_locked(&mut guard) {
            QueueTryRecv::Item(Box::new(job))
        } else if guard.senders == 0 {
            QueueTryRecv::Disconnected
        } else {
            QueueTryRecv::Empty
        }
    }
}

/// Keeps queued streaming requests alive with periodic SSE comment keepalives and drops any
/// queued request whose peer disconnects before the engine picks it up.
fn maintain_queue(queue: Arc<JobQueue>, keepalive: Duration, patience: Duration, metrics: Arc<Metrics>) {
    let poll = if keepalive.is_zero() {
        Duration::from_millis(50)
    } else {
        (keepalive / 2).clamp(Duration::from_millis(10), Duration::from_millis(250))
    };
    let ping_timeout = Duration::from_millis(200).min(patience.max(Duration::from_millis(1)));
    let mut guard = queue.state.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if guard.closed {
            break;
        }
        if guard.items.is_empty() {
            if guard.senders == 0 {
                break;
            }
            guard = queue.changed.wait(guard).unwrap_or_else(|e| e.into_inner());
            continue;
        }
        let mut idx = 0;
        while idx < guard.items.len() {
            let mut drop_job = peer_closed(&guard.items[idx].stream);
            if !drop_job
                && guard.items[idx].request.stream
                && !keepalive.is_zero()
                && guard.items[idx].last_ping.elapsed() >= keepalive
            {
                let job = &mut guard.items[idx];
                job.last_ping = Instant::now();
                let _ = job.stream.set_write_timeout(Some(ping_timeout));
                let written = (|| -> io::Result<()> {
                    if !job.started {
                        job.started = true;
                        http::start_events(&mut job.stream)?;
                    }
                    http::write_comment(&mut job.stream, "keepalive")
                })();
                let _ = job.stream.set_write_timeout(Some(patience));
                if written.is_err() {
                    drop_job = true;
                }
            }
            if drop_job {
                guard.items.remove(idx);
                metrics.dequeued();
            } else {
                idx += 1;
            }
        }
        if guard.items.is_empty() {
            continue;
        }
        let (next, _) = queue.changed.wait_timeout(guard, poll).unwrap_or_else(|e| e.into_inner());
        guard = next;
    }
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// Whether two strings are equal, in time that depends only on their lengths.
fn same(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// Reads from a connection until a moment that is fixed when the request starts. A read
/// timeout by itself would start again with every byte, so that a client sending a byte now
/// and then could hold its place for ever.
struct Until<'s> {
    stream: &'s TcpStream,
    deadline: Instant,
}

impl io::Read for Until<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let left = self.deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(io::ErrorKind::TimedOut.into());
        }
        self.stream.set_read_timeout(Some(left))?;
        let mut stream = self.stream;
        stream.read(buf)
    }
}

fn error_code_for_status(status: u16) -> &'static str {
    match status {
        401 => "invalid_api_key",
        404 => "not_found",
        405 => "method_not_allowed",
        408 => "request_timeout",
        413 => "request_too_large",
        429 => "rate_limit_exceeded",
        503 => "server_overloaded",
        500.. => "internal_error",
        _ => "invalid_request_error",
    }
}

fn engine_error_parts(e: &EngineError) -> (u16, &'static str, &'static str, &str) {
    match e {
        EngineError::ContextLengthExceeded(m) => (400, "invalid_request_error", "context_length_exceeded", m.as_str()),
        EngineError::Refused(m) => (400, "invalid_request_error", "invalid_request_error", m.as_str()),
        EngineError::Failed(m) => (500, "server_error", "internal_error", m.as_str()),
    }
}

fn refuse_with_code(stream: &mut TcpStream, status: u16, code: &str, message: &str) {
    let kind = match status {
        401 => "authentication_error",
        500.. => "server_error",
        _ => "invalid_request_error",
    };
    let _ = http::write_json(stream, status, &api::error(message, kind, code));
}

fn refuse(stream: &mut TcpStream, status: u16, message: &str) {
    refuse_with_code(stream, status, error_code_for_status(status), message);
}

/// Reads one connection's request and answers it, or queues it for the model.
fn receive(mut stream: TcpStream, config: &Config, model: &ModelInfo, jobs: &QueueSender) {
    // The listener is polled non-blocking; the accepted socket is set back to blocking
    // so the timeouts below are the only pacing.
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_write_timeout(Some(config.patience));
    let until = Until { stream: &stream, deadline: Instant::now() + config.patience };
    let request = match http::read_request(&mut BufReader::new(until)) {
        Ok(request) => request,
        // A connection that never sent a request counts as nothing: it was never answered.
        Err(http::Refusal::Gone) => return,
        Err(refusal) => {
            config.metrics.request(Outcome::Refused);
            return refuse(&mut stream, refusal.status(), refusal.message());
        }
    };
    let Request { method, path, .. } = &request;
    // /health, /healthz, /metrics and /idle are probe endpoints, not API traffic, so
    // they are not counted in dluth_requests_total; steady polling must not dilute the
    // error rate.
    if path == "/health" || path == "/healthz" {
        if config.degraded.load(Ordering::SeqCst) {
            let _ =
                http::write_json(&mut stream, 503, &json!({"status": "degraded", "reason": "peer lost"}).to_string());
        } else {
            let _ = http::write_json(&mut stream, 200, &json!({"status": "ok"}).to_string());
        }
        return;
    }
    if path == "/metrics" {
        // Open like /health: no key, and any method answers it.
        let _ =
            http::write_text(&mut stream, 200, "text/plain; version=0.0.4; charset=utf-8", &config.metrics.render());
        return;
    }
    if path == "/idle" {
        // Open like /health: no key, and any method answers it. 200 when no reply is
        // being written and nothing waits, 503 when the model is busy; the split is
        // what a router or LLMKube's drain-before-a-roll reads. Read waiting before
        // answering (reverse of the answering -> dequeued handoff) so both are never
        // observed as zero mid-handoff.
        let waiting = config.metrics.waiting_count();
        let answering = config.metrics.answering_count();
        let idle = answering == 0 && waiting == 0;
        let body = json!({ "idle": idle, "answering": answering, "waiting": waiting });
        let _ = http::write_json(&mut stream, if idle { 200 } else { 503 }, &body.to_string());
        return;
    }
    let known = path == "/v1/models" || path == "/v1/chat/completions";
    if !known {
        config.metrics.request(Outcome::Refused);
        return refuse(&mut stream, 404, "there is nothing at this path");
    }
    if let Some(key) = &config.api_key {
        // Accept either `Authorization: Bearer <key>` (scheme case-insensitive) or `X-API-Key: <key>`.
        let bearer = request
            .header("authorization")
            .and_then(|h| h.split_once(' '))
            .filter(|(scheme, _)| scheme.eq_ignore_ascii_case("bearer"))
            .map(|(_, key)| key);
        let given = bearer.or_else(|| request.header("x-api-key")).unwrap_or("");
        if !same(given, key) {
            config.metrics.request(Outcome::Refused);
            return refuse(&mut stream, 401, "a valid API key is needed");
        }
    }
    match (method.as_str(), path.as_str()) {
        ("GET", "/v1/models") => {
            config.metrics.request(Outcome::Success);
            let _ = http::write_json(&mut stream, 200, &api::models(model, now()));
        }
        ("POST", "/v1/chat/completions") => match api::parse_chat(&request.body) {
            Err(why) => {
                config.metrics.request(Outcome::Refused);
                refuse(&mut stream, 400, &why)
            }
            Ok(chat) => {
                // queued() runs before the send: the generation thread can take the job off
                // the queue, and off the gauge, the moment it is sent, so counting first is
                // what keeps the waiting gauge from ever going negative. A refusal at a full
                // or stopping queue takes the count straight back off.
                config.metrics.queued();
                let job = Job { request: chat, stream, started: false, last_ping: Instant::now() };
                match jobs.try_send(job) {
                    Ok(()) => {}
                    Err(QueueSendError::Full(mut job)) => {
                        config.metrics.dequeued();
                        config.metrics.request(Outcome::Overloaded);
                        refuse(&mut job.stream, 503, "the model is busy and its queue is full; try again shortly")
                    }
                    Err(QueueSendError::Disconnected(mut job)) => {
                        config.metrics.dequeued();
                        config.metrics.request(Outcome::Overloaded);
                        refuse(&mut job.stream, 503, "the server is stopping")
                    }
                }
            }
        },
        _ => {
            config.metrics.request(Outcome::Refused);
            refuse(&mut stream, 405, "this path does not take that method")
        }
    }
}

/// Non-blocking check for whether the peer has already closed its end of the connection.
fn peer_closed(stream: &TcpStream) -> bool {
    if stream.set_nonblocking(true).is_err() {
        return false;
    }
    let mut byte = [0u8; 1];
    let closed = loop {
        match stream.peek(&mut byte) {
            Ok(0) => break true,
            Ok(_) => break false,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => break false,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => break true,
        }
    };
    let _ = stream.set_nonblocking(false);
    closed
}

fn is_peer_loss_error(e: &EngineError) -> bool {
    matches!(e, EngineError::Failed(m) if m.contains("peer lost"))
}

/// Answers one chat request on its connection. Returns a line for the log and whether an
/// unrecoverable cluster peer loss occurred.
fn answer(engine: &mut dyn Engine, job: Job, number: u64, keepalive: Duration, metrics: &Metrics) -> (String, bool) {
    let Job { request, stream, started, last_ping } = job;
    let envelope = Envelope {
        id: format!("chatcmpl-{:x}-{number}", now()),
        model: request.model.clone().unwrap_or_else(|| engine.name().to_string()),
        created: now(),
    };
    // Time to first token is measured from when the job is picked up, not when the
    // request arrived, so queue wait shows in the waiting gauge instead. The first real
    // delta sets it; a prefill keepalive is an SSE comment, not a token.
    let picked_up = Instant::now();
    let mut first_token: Option<Instant> = None;
    struct State<'a> {
        stream: TcpStream,
        envelope: &'a Envelope,
        keepalive: Duration,
        // A streamed reply's HTTP headers are written on the first prefill keepalive or the
        // first output piece, so prompt-validation refusals still get a plain HTTP error status.
        started: bool,
        role_sent: bool,
        client_gone: bool,
        last_ping: Instant,
        content: String,
        reasoning: String,
        tool_calls: Vec<dluth_model::inkling::prompt::ToolCall>,
    }
    impl State<'_> {
        fn start_stream(&mut self) -> io::Result<()> {
            if !self.started {
                self.started = true;
                http::start_events(&mut self.stream)?;
            }
            Ok(())
        }
        fn ensure_role(&mut self) -> io::Result<()> {
            self.start_stream()?;
            if !self.role_sent {
                self.role_sent = true;
                http::write_event(
                    &mut self.stream,
                    &api::chunk(self.envelope, json!({"role": "assistant", "content": ""}), None),
                )?;
            }
            Ok(())
        }
    }
    let state = RefCell::new(State {
        stream,
        envelope: &envelope,
        keepalive,
        started,
        role_sent: false,
        client_gone: false,
        last_ping,
        content: String::new(),
        reasoning: String::new(),
        tool_calls: Vec::new(),
    });
    let result = engine.chat_with_progress(
        &request,
        &mut || {
            let mut s = state.borrow_mut();
            if peer_closed(&s.stream) {
                s.client_gone = true;
                return false;
            }
            if request.stream && !s.keepalive.is_zero() && s.last_ping.elapsed() >= s.keepalive {
                s.last_ping = Instant::now();
                let written = s.start_stream().and_then(|()| http::write_comment(&mut s.stream, "keepalive"));
                if written.is_err() {
                    s.client_gone = true;
                    return false;
                }
            }
            true
        },
        &mut |delta| {
            // The first real delta is the first token; this runs for content, reasoning and
            // tool-call deltas alike, and never for the on_progress keepalive comments.
            if first_token.is_none() {
                first_token = Some(Instant::now());
            }
            let mut s = state.borrow_mut();
            if !request.stream {
                match delta {
                    Delta::Content(text) => s.content.push_str(&text),
                    Delta::Reasoning(text) => s.reasoning.push_str(&text),
                    Delta::ToolCall { call, .. } => s.tool_calls.push(call),
                }
                return true;
            }
            let piece = match delta {
                Delta::Content(text) => json!({"content": text}),
                Delta::Reasoning(text) => json!({"reasoning_content": text}),
                Delta::ToolCall { index, call } => api::tool_call_delta(index, &call),
            };
            let written =
                s.ensure_role().and_then(|()| http::write_event(&mut s.stream, &api::chunk(&envelope, piece, None)));
            written.is_ok()
        },
    );
    let mut s = state.into_inner();
    match result {
        Err(e) => {
            if let Some(first) = first_token {
                metrics.time_to_first_token(first.saturating_duration_since(picked_up));
            }
            metrics.request(match &e {
                EngineError::ContextLengthExceeded(_) | EngineError::Refused(_) => Outcome::Refused,
                EngineError::Failed(_) => Outcome::Failed,
            });
            let (status, kind, code, message) = engine_error_parts(&e);
            if s.started {
                let _ = http::write_event(&mut s.stream, &api::error(message, kind, code));
            } else {
                refuse_with_code(&mut s.stream, status, code, message);
            }
            let peer_lost = is_peer_loss_error(&e) || engine.is_degraded();
            (format!("chat {number}: {status}: {message}"), peer_lost)
        }
        Ok((finish, usage)) => {
            // Success reflects the engine's answer, so a reply that was produced but never
            // delivered still counts. A prefill cancelled before any piece of the reply
            // arrived is not counted: the connection ended before the server answered it.
            if !(s.client_gone && first_token.is_none()) {
                metrics.request(Outcome::Success);
                metrics.reply(&usage, first_token.map(|first| first.saturating_duration_since(picked_up)));
            }
            if s.client_gone {
                return (log_line(number, &usage, finish.name(), false), engine.is_degraded());
            }
            let written = if request.stream {
                (|| {
                    s.ensure_role()?;
                    http::write_event(&mut s.stream, &api::chunk(&envelope, json!({}), Some(finish.name())))?;
                    if request.include_usage {
                        http::write_event(&mut s.stream, &api::usage_chunk(&envelope, &usage))?;
                    }
                    s.stream.write_all(b"data: [DONE]\n\n")?;
                    s.stream.flush()
                })()
            } else {
                http::write_json(
                    &mut s.stream,
                    200,
                    &api::completion(&envelope, &s.content, &s.reasoning, &s.tool_calls, finish.name(), &usage),
                )
            };
            (log_line(number, &usage, finish.name(), written.is_ok()), engine.is_degraded())
        }
    }
}

fn log_line(number: u64, u: &Usage, finish: &str, delivered: bool) -> String {
    format!(
        "chat {number}: {} prompt tokens ({} held) in {:.2} s; {} new in {:.2} s, {:.1} per second; {} sweeps, {} guessed, {} right; {finish}{}",
        u.prompt_tokens,
        u.reused_tokens,
        u.prompt_seconds,
        u.completion_tokens,
        u.generation_seconds,
        u.completion_tokens as f64 / u.generation_seconds.max(1e-9),
        u.sweeps,
        u.guessed,
        u.guessed_right,
        if delivered { "" } else { "; the client had gone" }
    )
}

/// Maximum queued unsent output bytes per client connection before dropping a stalled peer
/// in continuous-batching mode.
const MAX_PENDING_BYTES: usize = 4 * 1024 * 1024;

#[derive(Clone, Copy, PartialEq, Eq)]
enum FlushState {
    Empty,
    Pending,
    Dead,
}

fn flush_nonblocking_buf(
    stream: &mut TcpStream,
    buf: &mut Vec<u8>,
    off: &mut usize,
    stalled_since: &mut Option<Instant>,
    patience: Duration,
) -> FlushState {
    while *off < buf.len() {
        match stream.write(&buf[*off..]) {
            Ok(0) => return FlushState::Dead,
            Ok(n) => {
                *off += n;
                *stalled_since = None;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                let since = *stalled_since.get_or_insert_with(Instant::now);
                if since.elapsed() >= patience || buf.len() - *off > MAX_PENDING_BYTES {
                    return FlushState::Dead;
                }
                return FlushState::Pending;
            }
            Err(_) => return FlushState::Dead,
        }
    }
    buf.clear();
    *off = 0;
    *stalled_since = None;
    FlushState::Empty
}

fn peer_closed_nonblocking(stream: &TcpStream) -> bool {
    let mut byte = [0u8; 1];
    loop {
        match stream.peek(&mut byte) {
            Ok(0) => return true,
            Ok(_) => return false,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => return false,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => return true,
        }
    }
}

/// A finished connection whose final bytes hit `WouldBlock` and are drained asynchronously
/// so active GPU slots never block on a slow reader.
struct DrainingConn {
    stream: TcpStream,
    buf: Vec<u8>,
    off: usize,
    stalled_since: Option<Instant>,
}

impl DrainingConn {
    fn flush(&mut self, patience: Duration) -> FlushState {
        flush_nonblocking_buf(&mut self.stream, &mut self.buf, &mut self.off, &mut self.stalled_since, patience)
    }
}

struct ActiveConn {
    id: SessionId,
    number: u64,
    request: ChatRequest,
    envelope: Envelope,
    stream: TcpStream,
    out_buf: Vec<u8>,
    out_off: usize,
    stalled_since: Option<Instant>,
    picked_up: Instant,
    first_token: Option<Instant>,
    started: bool,
    role_sent: bool,
    last_ping: Instant,
    content: String,
    reasoning: String,
    tool_calls: Vec<dluth_model::inkling::prompt::ToolCall>,
}

impl ActiveConn {
    fn start_stream(&mut self) {
        if !self.started {
            self.started = true;
            let _ = http::start_events(&mut self.out_buf);
        }
    }

    fn ensure_role(&mut self) {
        self.start_stream();
        if !self.role_sent {
            self.role_sent = true;
            let _ = http::write_event(
                &mut self.out_buf,
                &api::chunk(&self.envelope, json!({"role": "assistant", "content": ""}), None),
            );
        }
    }

    fn flush(&mut self, patience: Duration) -> FlushState {
        flush_nonblocking_buf(&mut self.stream, &mut self.out_buf, &mut self.out_off, &mut self.stalled_since, patience)
    }

    fn into_draining(self) -> DrainingConn {
        DrainingConn { stream: self.stream, buf: self.out_buf, off: self.out_off, stalled_since: self.stalled_since }
    }
}

fn finish_cancelled_conn(engine: &mut dyn Engine, conn: ActiveConn, metrics: &Metrics, log: &mut dyn FnMut(&str)) {
    let usage = engine.cancel_session(conn.id).unwrap_or_default();
    if let Some(first) = conn.first_token {
        metrics.request(Outcome::Success);
        metrics.reply(&usage, Some(first.saturating_duration_since(conn.picked_up)));
    }
    log(&log_line(conn.number, &usage, Finish::Stop.name(), false));
    metrics.cancel_reclaim();
    metrics.answered();
}

/// Reclaims any disconnected or stalled active sessions and writes SSE keepalives before
/// queued follow-up requests are admitted, so a rapid cancel-and-resend reuses the warm KV
/// slot instead of allocating a cold slot or hitting max-batch saturation.
fn reclaim_cancelled_conns(
    engine: &mut dyn Engine,
    active: &mut Vec<ActiveConn>,
    config: &Config,
    log: &mut dyn FnMut(&str),
) {
    let mut idx = 0;
    while idx < active.len() {
        let mut drop_conn = peer_closed_nonblocking(&active[idx].stream);
        if !drop_conn
            && active[idx].request.stream
            && active[idx].first_token.is_none()
            && !config.keepalive.is_zero()
            && active[idx].last_ping.elapsed() >= config.keepalive
        {
            active[idx].last_ping = Instant::now();
            active[idx].start_stream();
            let _ = http::write_comment(&mut active[idx].out_buf, "keepalive");
        }
        if !drop_conn && active[idx].flush(config.patience) == FlushState::Dead {
            drop_conn = true;
        }
        if drop_conn {
            let conn = active.remove(idx);
            finish_cancelled_conn(engine, conn, &config.metrics, log);
        } else {
            idx += 1;
        }
    }
}

fn admit_batched_job(
    engine: &mut dyn Engine,
    job: Job,
    number: &mut u64,
    config: &Config,
    active: &mut Vec<ActiveConn>,
    draining: &mut Vec<DrainingConn>,
    log: &mut dyn FnMut(&str),
) {
    *number += 1;
    let req_number = *number;
    // answering() runs before dequeued() so /idle never observes idle mid-handoff.
    config.metrics.answering();
    config.metrics.dequeued();
    let Job { request, stream, started, last_ping } = job;
    let envelope = Envelope {
        id: format!("chatcmpl-{:x}-{req_number}", now()),
        model: request.model.clone().unwrap_or_else(|| engine.name().to_string()),
        created: now(),
    };
    let picked_up = Instant::now();
    let _ = stream.set_nonblocking(true);
    match engine.admit(request.clone()) {
        Ok(id) => {
            active.push(ActiveConn {
                id,
                number: req_number,
                request,
                envelope,
                stream,
                out_buf: Vec::new(),
                out_off: 0,
                stalled_since: None,
                picked_up,
                first_token: None,
                started,
                role_sent: false,
                last_ping,
                content: String::new(),
                reasoning: String::new(),
                tool_calls: Vec::new(),
            });
        }
        Err(e) => {
            config.metrics.request(match &e {
                EngineError::ContextLengthExceeded(_) | EngineError::Refused(_) => Outcome::Refused,
                EngineError::Failed(_) => Outcome::Failed,
            });
            let (status, kind, code, message) = engine_error_parts(&e);
            let mut buf = Vec::new();
            if started {
                let _ = http::write_event(&mut buf, &api::error(message, kind, code));
            } else {
                let _ = http::write_json(&mut buf, status, &api::error(message, kind, code));
            }
            let mut d = DrainingConn { stream, buf, off: 0, stalled_since: None };
            if d.flush(config.patience) == FlushState::Pending {
                draining.push(d);
            }
            log(&format!("chat {req_number}: {status}: {message}"));
            config.metrics.answered();
        }
    }
}

/// Continuous-batching scheduler loop used when `engine.max_batch() > 1`.
///
/// Admits queued jobs up to `engine.max_batch()`, advances all active sessions one step at a
/// time via `engine.step_batch()`, and flushes per-client TCP buffers non-blockingly so a
/// slow, stalled, or disconnected peer never stalls other active slots.
fn serve_batched(engine: &mut dyn Engine, queue: QueueReceiver, config: &Config, log: &mut dyn FnMut(&str)) {
    let max_batch = engine.max_batch().max(1);
    let mut active: Vec<ActiveConn> = Vec::with_capacity(max_batch);
    let mut draining: Vec<DrainingConn> = Vec::new();
    let mut number = 0u64;
    let mut channel_closed = false;

    loop {
        // 1. Reclaim disconnected/stalled active peers BEFORE admitting queued follow-ups so
        // rapid cancel-and-retry loops reuse the hot KV slot instead of cold-starting another.
        reclaim_cancelled_conns(engine, &mut active, config, log);
        draining.retain_mut(|d| d.flush(config.patience) == FlushState::Pending);

        // 2. Drain newly arrived jobs up to `max_batch`. When idle, block on `queue`.
        if active.is_empty() {
            if channel_closed {
                break;
            }
            if draining.is_empty() {
                match queue.recv() {
                    Some(job) => admit_batched_job(engine, job, &mut number, config, &mut active, &mut draining, log),
                    None => break,
                }
            } else {
                match queue.recv_timeout(Duration::from_millis(5)) {
                    QueueRecvTimeout::Item(job) => {
                        admit_batched_job(engine, *job, &mut number, config, &mut active, &mut draining, log)
                    }
                    QueueRecvTimeout::Timeout => {
                        draining.retain_mut(|d| d.flush(config.patience) == FlushState::Pending);
                        continue;
                    }
                    QueueRecvTimeout::Disconnected => break,
                }
            }
        }
        while active.len() < max_batch && !channel_closed {
            match queue.try_recv() {
                QueueTryRecv::Item(job) => {
                    admit_batched_job(engine, *job, &mut number, config, &mut active, &mut draining, log)
                }
                QueueTryRecv::Empty => break,
                QueueTryRecv::Disconnected => {
                    channel_closed = true;
                    break;
                }
            }
        }

        // Check newly admitted peers too before launching a step.
        reclaim_cancelled_conns(engine, &mut active, config, log);
        draining.retain_mut(|d| d.flush(config.patience) == FlushState::Pending);

        if active.is_empty() {
            continue;
        }

        // 3. Advance all active sessions by one scheduler step.
        let events = engine.step_batch();
        for event in events {
            match event {
                SessionEvent::Delta { id, delta } => {
                    let Some(pos) = active.iter().position(|c| c.id == id) else {
                        continue;
                    };
                    let conn = &mut active[pos];
                    if conn.first_token.is_none() {
                        conn.first_token = Some(Instant::now());
                    }
                    if !conn.request.stream {
                        match delta {
                            Delta::Content(text) => conn.content.push_str(&text),
                            Delta::Reasoning(text) => conn.reasoning.push_str(&text),
                            Delta::ToolCall { call, .. } => conn.tool_calls.push(call),
                        }
                    } else {
                        let piece = match delta {
                            Delta::Content(text) => json!({"content": text}),
                            Delta::Reasoning(text) => json!({"reasoning_content": text}),
                            Delta::ToolCall { index, call } => api::tool_call_delta(index, &call),
                        };
                        conn.ensure_role();
                        let _ = http::write_event(&mut conn.out_buf, &api::chunk(&conn.envelope, piece, None));
                        if conn.flush(config.patience) == FlushState::Dead {
                            let conn = active.remove(pos);
                            finish_cancelled_conn(engine, conn, &config.metrics, log);
                        }
                    }
                }
                SessionEvent::Finished { id, finish, usage } => {
                    let Some(pos) = active.iter().position(|c| c.id == id) else {
                        continue;
                    };
                    let mut conn = active.remove(pos);
                    config.metrics.request(Outcome::Success);
                    config
                        .metrics
                        .reply(&usage, conn.first_token.map(|first| first.saturating_duration_since(conn.picked_up)));
                    if conn.request.stream {
                        conn.ensure_role();
                        let _ = http::write_event(
                            &mut conn.out_buf,
                            &api::chunk(&conn.envelope, json!({}), Some(finish.name())),
                        );
                        if conn.request.include_usage {
                            let _ = http::write_event(&mut conn.out_buf, &api::usage_chunk(&conn.envelope, &usage));
                        }
                        conn.out_buf.extend_from_slice(b"data: [DONE]\n\n");
                    } else {
                        let _ = http::write_json(
                            &mut conn.out_buf,
                            200,
                            &api::completion(
                                &conn.envelope,
                                &conn.content,
                                &conn.reasoning,
                                &conn.tool_calls,
                                finish.name(),
                                &usage,
                            ),
                        );
                    }
                    let req_number = conn.number;
                    let flush_state = conn.flush(config.patience);
                    let delivered = flush_state != FlushState::Dead;
                    if flush_state == FlushState::Pending {
                        draining.push(conn.into_draining());
                    }
                    log(&log_line(req_number, &usage, finish.name(), delivered));
                    config.metrics.answered();
                }
                SessionEvent::Failed { id, error } => {
                    let Some(pos) = active.iter().position(|c| c.id == id) else {
                        continue;
                    };
                    let mut conn = active.remove(pos);
                    let req_number = conn.number;
                    if let Some(first) = conn.first_token {
                        config.metrics.time_to_first_token(first.saturating_duration_since(conn.picked_up));
                    }
                    config.metrics.request(match &error {
                        EngineError::ContextLengthExceeded(_) | EngineError::Refused(_) => Outcome::Refused,
                        EngineError::Failed(_) => Outcome::Failed,
                    });
                    let peer_lost = is_peer_loss_error(&error) || engine.is_degraded();
                    if peer_lost {
                        config.degraded.store(true, Ordering::SeqCst);
                    }
                    let (status, kind, code, message) = engine_error_parts(&error);
                    if conn.started {
                        let _ = http::write_event(&mut conn.out_buf, &api::error(message, kind, code));
                    } else {
                        let _ = http::write_json(&mut conn.out_buf, status, &api::error(message, kind, code));
                    }
                    if conn.flush(config.patience) == FlushState::Pending {
                        draining.push(conn.into_draining());
                    }
                    log(&format!("chat {req_number}: {status}: {message}"));
                    config.metrics.answered();
                    if peer_lost && config.exit_on_peer_loss {
                        channel_closed = true;
                        break;
                    }
                }
            }
        }
        if config.degraded.load(Ordering::SeqCst) && config.exit_on_peer_loss {
            break;
        }
    }

    // Drain any buffered final responses before exiting on shutdown.
    while !draining.is_empty() {
        draining.retain_mut(|d| d.flush(config.patience) == FlushState::Pending);
        if !draining.is_empty() {
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}

/// Serves `engine` on `listener` until `stop_flag` is set (see `stop`). Each finished
/// request is reported to `log` in one line that says nothing of what was asked or
/// answered.
pub fn serve(
    listener: TcpListener,
    engine: &mut dyn Engine,
    config: Config,
    stop_flag: Arc<AtomicBool>,
    log: &mut dyn FnMut(&str),
) -> io::Result<()> {
    let (jobs, queue) = job_queue(config.queue.max(1));
    let queue_keeper = {
        let shared = queue.queue();
        let (keepalive, patience, metrics) = (config.keepalive, config.patience, config.metrics.clone());
        std::thread::Builder::new()
            .name("dluth-queue".into())
            .spawn(move || maintain_queue(shared, keepalive, patience, metrics))?
    };
    let model = engine.model_info();
    let acceptor = {
        let stop_flag = stop_flag.clone();
        let config = config.clone();
        let reading = Arc::new(AtomicUsize::new(0));
        std::thread::Builder::new().name("dluth-accept".into()).spawn(move || {
            // Polled rather than blocked on accept: the stop flag (set by `stop` or by
            // a signal) is seen within one poll, and a signal never has to interrupt a
            // blocking accept to end the run.
            let _ = listener.set_nonblocking(true);
            loop {
                if stop_flag.load(Ordering::SeqCst) {
                    break;
                }
                let Ok((mut stream, _peer)) = listener.accept() else {
                    std::thread::sleep(Duration::from_millis(10));
                    continue;
                };
                if reading.load(Ordering::SeqCst) >= config.connections {
                    config.metrics.request(Outcome::Overloaded);
                    refuse(&mut stream, 503, "too many connections; try again shortly");
                    continue;
                }
                reading.fetch_add(1, Ordering::SeqCst);
                let (config, model, jobs, done) = (config.clone(), model.clone(), jobs.clone(), reading.clone());
                let spawned = std::thread::Builder::new().name("dluth-read".into()).spawn(move || {
                    receive(stream, &config, &model, &jobs);
                    done.fetch_sub(1, Ordering::SeqCst);
                });
                if spawned.is_err() {
                    reading.fetch_sub(1, Ordering::SeqCst);
                }
            }
            // Dropping the last sender here ends the loop below once the readers are done.
        })?
    };
    if engine.max_batch() > 1 {
        serve_batched(engine, queue, &config, log);
        if config.degraded.load(Ordering::SeqCst) && config.exit_on_peer_loss {
            stop_flag.store(true, Ordering::SeqCst);
        }
        let _ = acceptor.join();
        let _ = queue_keeper.join();
        if config.degraded.load(Ordering::SeqCst) && config.exit_on_peer_loss {
            return Err(io::Error::new(io::ErrorKind::BrokenPipe, "cluster peer lost"));
        }
        return Ok(());
    }
    let mut number = 0;
    let mut aborted_peer_loss = false;
    while let Some(job) = queue.recv() {
        number += 1;
        // Every queued() is paired with a dequeued(), and every answering() with an
        // answered(); the pairings are what keep the gauges honest. answering() runs
        // before dequeued() so /idle never reads idle while a request is in hand.
        config.metrics.answering();
        config.metrics.dequeued();
        let (line, peer_lost) = answer(engine, job, number, config.keepalive, &config.metrics);
        log(&line);
        config.metrics.answered();
        if peer_lost {
            config.degraded.store(true, Ordering::SeqCst);
            if config.exit_on_peer_loss {
                stop_flag.store(true, Ordering::SeqCst);
                aborted_peer_loss = true;
                break;
            }
        }
    }
    drop(queue);
    let _ = acceptor.join();
    let _ = queue_keeper.join();
    if aborted_peer_loss {
        return Err(io::Error::new(io::ErrorKind::BrokenPipe, "cluster peer lost"));
    }
    Ok(())
}
