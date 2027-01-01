//! The server's own numbers: what it answered, what waits, and what the model did.
//!
//! Everything lives for the process and resets on restart. A connection is counted by the
//! answer it receives, including a 503 turned away at the accept gate; a connection that
//! ends before any answer counts as nothing. The `/health` and `/metrics` probes are not
//! counted, so steady polling does not dilute the request counters. A chat request whose
//! prefill was cancelled before any piece of its reply arrived counts as nothing; a reply
//! that was produced but not delivered still counts.
//! The waiting gauge counts chat requests queued for the model; the request being
//! answered is not waiting but is counted by the answering counter, and `/idle` reads
//! both to say whether the server is busy. Time to first token is measured from when
//! the server starts answering a request, so queue wait shows in the gauge instead.

use crate::api::Usage;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicI64, AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

/// Why a request ended, as the label on `dluth_requests_total`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// Answered with 200.
    Success,
    /// Refused with a 4xx: the request was the client's to fix.
    Refused,
    /// Failed with a 5xx: something went wrong on this side.
    Failed,
    /// Turned away with a 503: the queue or the connections were full, or the server
    /// is stopping.
    Overloaded,
}

impl Outcome {
    /// The label this outcome carries.
    pub fn label(self) -> &'static str {
        match self {
            Outcome::Success => "success",
            Outcome::Refused => "refused",
            Outcome::Failed => "failed",
            Outcome::Overloaded => "overloaded",
        }
    }

    fn slot(self) -> usize {
        match self {
            Outcome::Success => 0,
            Outcome::Refused => 1,
            Outcome::Failed => 2,
            Outcome::Overloaded => 3,
        }
    }

    const ALL: [Outcome; 4] = [Outcome::Success, Outcome::Refused, Outcome::Failed, Outcome::Overloaded];
}

/// The upper bounds of `dluth_time_to_first_token_seconds`, in seconds. A sample above
/// the last bound lands in the `+Inf` bucket. The range runs to 300 s so a cold, long
/// prefill is not clamped into `+Inf`.
pub const TTFT_BOUNDS: [f64; 12] = [0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0];

/// The server's numbers. Every field is an atomic, so the reader threads, the acceptor
/// and the generation thread can all update them while a scrape reads them; a scrape is
/// a best-effort point-in-time read, and `Relaxed` orderings are enough because no two
/// counters constrain each other.
#[derive(Debug, Default)]
pub struct Metrics {
    outcomes: [AtomicU64; 4],
    waiting: AtomicI64,
    answering: AtomicUsize,
    prompt_tokens: AtomicU64,
    completion_tokens: AtomicU64,
    cached_tokens: AtomicU64,
    guessed: AtomicU64,
    guessed_accepted: AtomicU64,
    cancel_reclaims: AtomicU64,
    prompt_nanos: AtomicU64,
    generation_nanos: AtomicU64,
    ttft_nanos: AtomicU64,
    ttft_buckets: [AtomicU64; 13],
}

impl Metrics {
    /// New, all zero.
    pub fn new() -> Self {
        Self::default()
    }

    /// One request answered: its outcome, counted once.
    pub fn request(&self, outcome: Outcome) {
        self.outcomes[outcome.slot()].fetch_add(1, Ordering::Relaxed);
    }

    /// A chat request accepted into the queue.
    pub fn queued(&self) {
        self.waiting.fetch_add(1, Ordering::SeqCst);
    }

    /// A queued request taken up for answering. Every `queued` is paired with a
    /// `dequeued`; the pairing is what keeps the gauge honest.
    pub fn dequeued(&self) {
        self.waiting.fetch_sub(1, Ordering::SeqCst);
    }

    /// A reply started being written on the generation thread.
    pub fn answering(&self) {
        self.answering.fetch_add(1, Ordering::SeqCst);
    }

    /// The reply being written is finished. Every `answering` is paired with an
    /// `answered`; the pairing is what keeps the `/idle` answer honest.
    pub fn answered(&self) {
        self.answering.fetch_sub(1, Ordering::SeqCst);
    }

    /// How many replies are being written now.
    pub fn answering_count(&self) -> usize {
        self.answering.load(Ordering::SeqCst)
    }

    /// How many chat requests wait for the model.
    pub fn waiting_count(&self) -> i64 {
        self.waiting.load(Ordering::SeqCst)
    }

    /// Whether a reply is in progress or a request waits: the question `/idle` asks.
    /// Reads `waiting` before `answering` (the reverse of the `answering` -> `dequeued`
    /// handoff) so a probe never sees both as zero during handoff.
    pub fn busy(&self) -> bool {
        self.waiting_count() > 0 || self.answering_count() > 0
    }

    /// One finished chat request: its tokens and seconds, and its time to first token
    /// when one was seen.
    pub fn reply(&self, usage: &Usage, ttft: Option<Duration>) {
        self.prompt_tokens.fetch_add(usage.prompt_tokens as u64, Ordering::Relaxed);
        self.completion_tokens.fetch_add(usage.completion_tokens as u64, Ordering::Relaxed);
        self.cached_tokens.fetch_add(usage.reused_tokens as u64, Ordering::Relaxed);
        self.guessed.fetch_add(usage.guessed as u64, Ordering::Relaxed);
        self.guessed_accepted.fetch_add(usage.guessed_right as u64, Ordering::Relaxed);
        self.prompt_nanos.fetch_add(nanos(usage.prompt_seconds), Ordering::Relaxed);
        self.generation_nanos.fetch_add(nanos(usage.generation_seconds), Ordering::Relaxed);
        if let Some(ttft) = ttft {
            self.time_to_first_token(ttft);
        }
    }

    /// One time-to-first-token sample, without a reply's counters.
    pub fn time_to_first_token(&self, ttft: Duration) {
        let bucket = TTFT_BOUNDS.iter().position(|bound| ttft.as_secs_f64() <= *bound).unwrap_or(TTFT_BOUNDS.len());
        self.ttft_buckets[bucket].fetch_add(1, Ordering::Relaxed);
        self.ttft_nanos.fetch_add(nanos(ttft.as_secs_f64()), Ordering::Relaxed);
    }

    /// A cancelled active session whose slot was reclaimed before releasing its connection.
    pub fn cancel_reclaim(&self) {
        self.cancel_reclaims.fetch_add(1, Ordering::Relaxed);
    }

    /// The whole body of `/metrics`, in the Prometheus text format 0.0.4. Buckets are
    /// stored per bound and cumulated here, so every series is rendered even at zero.
    pub fn render(&self) -> String {
        fn counter(out: &mut String, name: &str, help: &str, value: u64) {
            let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} counter\n{name} {value}");
        }
        fn counter_secs(out: &mut String, name: &str, help: &str, nanos: u64) {
            let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} counter\n{name} {:.6}", nanos as f64 / 1e9);
        }
        fn gauge(out: &mut String, name: &str, help: &str, value: impl std::fmt::Display) {
            let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} gauge\n{name} {value}");
        }

        let mut out = String::new();
        let _ = writeln!(out, "# HELP dluth_requests_total Requests by outcome.");
        let _ = writeln!(out, "# TYPE dluth_requests_total counter");
        for outcome in Outcome::ALL {
            let _ = writeln!(
                out,
                "dluth_requests_total{{outcome=\"{}\"}} {}",
                outcome.label(),
                self.outcomes[outcome.slot()].load(Ordering::Relaxed)
            );
        }
        gauge(
            &mut out,
            "dluth_requests_waiting",
            "Chat requests waiting for the model.",
            self.waiting.load(Ordering::Relaxed),
        );
        counter(
            &mut out,
            "dluth_prompt_tokens_total",
            "Prompt tokens read.",
            self.prompt_tokens.load(Ordering::Relaxed),
        );
        counter(
            &mut out,
            "dluth_completion_tokens_total",
            "Tokens generated.",
            self.completion_tokens.load(Ordering::Relaxed),
        );
        counter(
            &mut out,
            "dluth_cached_tokens_total",
            "Prompt tokens reused from a cached prefix.",
            self.cached_tokens.load(Ordering::Relaxed),
        );
        counter(&mut out, "dluth_guessed_total", "Speculative tokens drafted.", self.guessed.load(Ordering::Relaxed));
        counter(
            &mut out,
            "dluth_guessed_accepted_total",
            "Drafted tokens the model kept.",
            self.guessed_accepted.load(Ordering::Relaxed),
        );
        counter(
            &mut out,
            "dluth_cancel_reclaim_total",
            "Cancelled active sessions whose KV slots were reclaimed.",
            self.cancel_reclaims.load(Ordering::Relaxed),
        );
        counter_secs(
            &mut out,
            "dluth_prompt_seconds_total",
            "Seconds spent reading prompts.",
            self.prompt_nanos.load(Ordering::Relaxed),
        );
        counter_secs(
            &mut out,
            "dluth_generation_seconds_total",
            "Seconds spent generating.",
            self.generation_nanos.load(Ordering::Relaxed),
        );

        let _ = writeln!(
            out,
            "# HELP dluth_time_to_first_token_seconds Time from the server starting to \
answer a request to its first piece of reply, in seconds.\n\
# TYPE dluth_time_to_first_token_seconds histogram"
        );
        // The +Inf bucket and the count are the same running total, read once, so a scrape
        // racing an observation can never show them disagreeing.
        let mut running = 0;
        for (slot, bound) in TTFT_BOUNDS.iter().enumerate() {
            running += self.ttft_buckets[slot].load(Ordering::Relaxed);
            let _ = writeln!(out, "dluth_time_to_first_token_seconds_bucket{{le=\"{bound}\"}} {running}");
        }
        running += self.ttft_buckets[TTFT_BOUNDS.len()].load(Ordering::Relaxed);
        let _ = writeln!(out, "dluth_time_to_first_token_seconds_bucket{{le=\"+Inf\"}} {running}");
        let _ = writeln!(
            out,
            "dluth_time_to_first_token_seconds_sum {:.6}\n\
dluth_time_to_first_token_seconds_count {running}",
            self.ttft_nanos.load(Ordering::Relaxed) as f64 / 1e9
        );
        out
    }
}

/// Seconds to nanoseconds. The cast saturates, so a huge or negative reading becomes
/// `u64::MAX` or 0 instead of panicking.
fn nanos(seconds: f64) -> u64 {
    (seconds * 1e9) as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;

    #[test]
    fn a_zeroed_registry_renders_the_whole_format() {
        let metrics = Metrics::new();
        assert_eq!(
            metrics.render(),
            "\
# HELP dluth_requests_total Requests by outcome.
# TYPE dluth_requests_total counter
dluth_requests_total{outcome=\"success\"} 0
dluth_requests_total{outcome=\"refused\"} 0
dluth_requests_total{outcome=\"failed\"} 0
dluth_requests_total{outcome=\"overloaded\"} 0
# HELP dluth_requests_waiting Chat requests waiting for the model.
# TYPE dluth_requests_waiting gauge
dluth_requests_waiting 0
# HELP dluth_prompt_tokens_total Prompt tokens read.
# TYPE dluth_prompt_tokens_total counter
dluth_prompt_tokens_total 0
# HELP dluth_completion_tokens_total Tokens generated.
# TYPE dluth_completion_tokens_total counter
dluth_completion_tokens_total 0
# HELP dluth_cached_tokens_total Prompt tokens reused from a cached prefix.
# TYPE dluth_cached_tokens_total counter
dluth_cached_tokens_total 0
# HELP dluth_guessed_total Speculative tokens drafted.
# TYPE dluth_guessed_total counter
dluth_guessed_total 0
# HELP dluth_guessed_accepted_total Drafted tokens the model kept.
# TYPE dluth_guessed_accepted_total counter
dluth_guessed_accepted_total 0
# HELP dluth_cancel_reclaim_total Cancelled active sessions whose KV slots were reclaimed.
# TYPE dluth_cancel_reclaim_total counter
dluth_cancel_reclaim_total 0
# HELP dluth_prompt_seconds_total Seconds spent reading prompts.
# TYPE dluth_prompt_seconds_total counter
dluth_prompt_seconds_total 0.000000
# HELP dluth_generation_seconds_total Seconds spent generating.
# TYPE dluth_generation_seconds_total counter
dluth_generation_seconds_total 0.000000
# HELP dluth_time_to_first_token_seconds Time from the server starting to answer a request to its first piece of reply, in seconds.
# TYPE dluth_time_to_first_token_seconds histogram
dluth_time_to_first_token_seconds_bucket{le=\"0.05\"} 0
dluth_time_to_first_token_seconds_bucket{le=\"0.1\"} 0
dluth_time_to_first_token_seconds_bucket{le=\"0.25\"} 0
dluth_time_to_first_token_seconds_bucket{le=\"0.5\"} 0
dluth_time_to_first_token_seconds_bucket{le=\"1\"} 0
dluth_time_to_first_token_seconds_bucket{le=\"2.5\"} 0
dluth_time_to_first_token_seconds_bucket{le=\"5\"} 0
dluth_time_to_first_token_seconds_bucket{le=\"10\"} 0
dluth_time_to_first_token_seconds_bucket{le=\"30\"} 0
dluth_time_to_first_token_seconds_bucket{le=\"60\"} 0
dluth_time_to_first_token_seconds_bucket{le=\"120\"} 0
dluth_time_to_first_token_seconds_bucket{le=\"300\"} 0
dluth_time_to_first_token_seconds_bucket{le=\"+Inf\"} 0
dluth_time_to_first_token_seconds_sum 0.000000
dluth_time_to_first_token_seconds_count 0
"
        );
    }

    #[test]
    fn recorded_values_appear_in_the_render() {
        let metrics = Metrics::new();
        metrics.request(Outcome::Success);
        metrics.request(Outcome::Success);
        metrics.request(Outcome::Refused);
        metrics.queued();
        metrics.queued();
        metrics.queued();
        metrics.dequeued();
        metrics.dequeued();
        let usage = Usage {
            prompt_tokens: 10,
            completion_tokens: 4,
            reused_tokens: 2,
            guessed: 5,
            guessed_right: 4,
            prompt_seconds: 1.5,
            generation_seconds: 2.0,
            ..Usage::default()
        };
        metrics.reply(&usage, Some(Duration::from_millis(300)));
        metrics.cancel_reclaim();
        let rendered = metrics.render();
        for line in [
            "dluth_requests_total{outcome=\"success\"} 2",
            "dluth_requests_total{outcome=\"refused\"} 1",
            "dluth_requests_total{outcome=\"failed\"} 0",
            "dluth_requests_total{outcome=\"overloaded\"} 0",
            "dluth_requests_waiting 1",
            "dluth_prompt_tokens_total 10",
            "dluth_completion_tokens_total 4",
            "dluth_cached_tokens_total 2",
            "dluth_guessed_total 5",
            "dluth_guessed_accepted_total 4",
            "dluth_cancel_reclaim_total 1",
            "dluth_prompt_seconds_total 1.500000",
            "dluth_generation_seconds_total 2.000000",
            "dluth_time_to_first_token_seconds_bucket{le=\"0.25\"} 0",
            "dluth_time_to_first_token_seconds_bucket{le=\"0.5\"} 1",
            "dluth_time_to_first_token_seconds_bucket{le=\"1\"} 1",
            "dluth_time_to_first_token_seconds_bucket{le=\"+Inf\"} 1",
            "dluth_time_to_first_token_seconds_sum 0.300000",
            "dluth_time_to_first_token_seconds_count 1",
        ] {
            assert!(rendered.lines().any(|l| l == line), "missing {line:?} in:\n{rendered}");
        }
    }

    #[test]
    fn busy_reads_the_reply_in_progress_and_the_queue() {
        let metrics = Metrics::new();
        assert!(!metrics.busy());
        // A reply being written is busy on its own.
        metrics.answering();
        assert!(metrics.busy());
        assert_eq!(metrics.answering_count(), 1);
        metrics.answered();
        assert!(!metrics.busy());
        assert_eq!(metrics.answering_count(), 0);
        // A request waiting for the model is busy too.
        metrics.queued();
        metrics.queued();
        assert!(metrics.busy());
        assert_eq!(metrics.waiting_count(), 2);
        metrics.dequeued();
        metrics.dequeued();
        assert!(!metrics.busy());
        assert_eq!(metrics.waiting_count(), 0);
        // Both at once is busy, and the counts say which is which.
        metrics.queued();
        metrics.answering();
        assert!(metrics.busy());
        assert_eq!(metrics.answering_count(), 1);
        assert_eq!(metrics.waiting_count(), 1);
        metrics.answered();
        metrics.dequeued();
        assert!(!metrics.busy());
    }

    #[test]
    fn the_count_matches_the_inf_bucket() {
        let metrics = Metrics::new();
        // One sample inside the bounds and one above the last bound, so the +Inf bucket
        // and the count must both come out two.
        metrics.time_to_first_token(Duration::from_millis(400));
        metrics.time_to_first_token(Duration::from_secs(400));
        let rendered = metrics.render();
        assert!(rendered.contains("dluth_time_to_first_token_seconds_bucket{le=\"+Inf\"} 2"), "{rendered}");
        assert!(rendered.contains("dluth_time_to_first_token_seconds_count 2"), "{rendered}");
    }

    #[test]
    fn the_inf_bucket_and_count_agree_under_concurrent_observation() {
        let metrics = Arc::new(Metrics::new());
        let stop = Arc::new(AtomicBool::new(false));
        let writers: Vec<_> = (0..4)
            .map(|_| {
                let (metrics, stop) = (metrics.clone(), stop.clone());
                std::thread::spawn(move || {
                    let mut i = 0u64;
                    while !stop.load(Ordering::Relaxed) {
                        metrics.time_to_first_token(Duration::from_millis(1 + i % 400_000));
                        i += 1;
                    }
                })
            })
            .collect();
        let mut renders = 0;
        while renders < 10_000 {
            let rendered = metrics.render();
            let inf = value_after(&rendered, "dluth_time_to_first_token_seconds_bucket{le=\"+Inf\"} ");
            let count = value_after(&rendered, "dluth_time_to_first_token_seconds_count ");
            assert_eq!(inf, count, "render {renders} disagrees:\n{rendered}");
            renders += 1;
        }
        stop.store(true, Ordering::Relaxed);
        for writer in writers {
            writer.join().unwrap();
        }
    }

    /// The numeric value on the first rendered line that starts with `prefix`.
    fn value_after(rendered: &str, prefix: &str) -> u64 {
        rendered
            .lines()
            .find(|line| line.starts_with(prefix))
            .and_then(|line| line.rsplit(' ').next())
            .and_then(|value| value.parse().ok())
            .unwrap_or_else(|| panic!("no rendered line starts with {prefix:?}"))
    }
}
