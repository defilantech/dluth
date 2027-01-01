//! What the programs that serve a model share: their arguments, and the run itself.

use crate::api::parse_effort;
use crate::engine::{Engine, InklingEngine, Options};
use crate::server::{serve, stop_on_signals, Config};
use dluth_model::inkling::{Drafter, Inkling, Ops};
use dluth_model::tokenizer::Tokenizer;
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

/// Default context length for Qwen4 when `--context` is not given.
pub const QWEN4_DEFAULT_CONTEXT: usize = 262_144;

/// Default context length for DeepSeek-V4.1 when `--context` is not given.
pub const DEEPSEEK_V41_DEFAULT_CONTEXT: usize = 163_840;

/// Default context length for Muse-Glimmer-1.5 when `--context` is not given.
pub const MUSE_GLIMMER_DEFAULT_CONTEXT: usize = 65_536;

/// Default context length for NemoChonk when `--context` is not given.
pub const NEMOCHONK_DEFAULT_CONTEXT: usize = 65_536;

/// Default context length for Ling-3.3 when `--context` is not given.
pub const LING3_DEFAULT_CONTEXT: usize = 65_536;

pub const USAGE: &str = "serve --model <directory> [--listen <address:port>] [--context <tokens>] \
[--name <model name>] [--guesses <per sweep>] [--match <tokens>] [--prompt-batch <tokens>] \
[--temperature <default>] [--top-p <default>] [--top-k <default>] [--presence-penalty <default>] \
[--thinking-budget <tokens>] [--effort <default>] [--queue <requests>] [--max-batch <requests>] \
[--head on|off] [--draft <directory>] [--kv-cache bf16|fp8|fp4] [--linear-quant bf16|q8] [--cache-mb <MiB>] [--max-image-pixels <pixels>] \
[--max-video-frames <frames>] [--rank <rank>] [--world-size <ranks>] [--master-addr <host:port>] \
[--comm auto|rdma|tcp] [--comm-boot-timeout-ms <ms>] [--comm-step-timeout-ms <ms>] [--exit-on-peer-loss on|off]";

/// Global KV cache precision override (`--kv-cache`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvCacheKind {
    Bf16,
    Fp8,
    Fp4,
}

/// Target linear-weight precision override (`--linear-quant`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinearQuantKind {
    Bf16,
    Q8,
}

/// Collective transport selection for multi-node serving (`--world-size > 1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommKind {
    /// Prefer pure-Rust `libibverbs` RoCE v2 RDMA when available, falling back to TCP.
    Auto,
    /// Require pure-Rust `libibverbs` RoCE v2 RDMA (fail if no active HCA is present).
    Rdma,
    /// Pure-Rust TCP collectives over `--master-addr`.
    Tcp,
}

/// The environment variable that, when set, is the key clients must send.
pub const KEY_VARIABLE: &str = "DLUTH_API_KEY";

/// The git commit baked in at build time (`DLUTH_GIT_SHA`, or `git rev-parse --short=12 HEAD`).
pub fn build_commit() -> &'static str {
    env!("DLUTH_BUILD_COMMIT")
}

/// The version line printed by `--version`: `<program> <version> (<commit>)`.
pub fn version_line(program: &str) -> String {
    format!("{program} {} ({})", env!("CARGO_PKG_VERSION"), build_commit())
}

#[derive(Clone, Debug, PartialEq)]
pub struct ServeArgs {
    pub model: PathBuf,
    /// Only this machine unless told otherwise.
    pub listen: String,
    /// The longest conversation, in tokens, prompt and reply together.
    pub context: usize,
    /// Whether `--context` was given, for models whose default context differs from 8192.
    pub context_given: bool,
    pub queue: usize,
    pub options: Options,
    /// Whether `--guesses` was given, for a program whose default depends on the guesser.
    pub guesses_given: bool,
    /// Whether `--prompt-batch` was given, for a program that reads prompts in wider sweeps
    /// than the default where it can.
    pub prompt_batch_given: bool,
    /// Whether `--cache-mb` was explicitly passed on the command line.
    pub cache_bytes_given: bool,
    /// Whether `--temperature`, `--top-p`, or `--top-k` were explicitly passed on the CLI.
    pub temperature_given: bool,
    pub top_p_given: bool,
    pub top_k_given: bool,
    /// Whether the model's own draft head is to be used where there is one.
    pub head: bool,
    /// Optional external draft model directory (e.g. a Qwen4 or Muse-Glimmer DFlash-2 checkpoint).
    pub draft: Option<PathBuf>,
    /// Global KV cache precision (`bf16` default, `fp4` for unit-scale NVFP4 on Muse-Glimmer global layers).
    pub kv_cache: KvCacheKind,
    pub kv_cache_given: bool,
    /// Target linear-weight precision (`bf16` default, `q8` for on-load block-32 Q8_0 on NemoChonk HIP).
    pub linear_quant: LinearQuantKind,
    pub linear_quant_given: bool,
    /// Maximum decoded pixel area (`width * height`) allowed per input image.
    pub max_image_pixels: usize,
    /// Whether `--max-image-pixels` was explicitly passed on the command line.
    pub max_image_pixels_given: bool,
    /// Maximum sampled frames allowed per input video.
    pub max_video_frames: usize,
    /// Whether `--max-video-frames` was explicitly passed on the command line.
    pub max_video_frames_given: bool,
    /// Maximum concurrent conversations interleaved in continuous-batching sweeps.
    pub max_batch: usize,
    /// Whether `--max-batch` was explicitly passed on the command line.
    pub max_batch_given: bool,
    /// Multi-node rank (`0..world_size`). Rank 0 serves HTTP; ranks `1..world_size` run workers.
    pub rank: usize,
    pub rank_given: bool,
    /// Number of participating EP ranks (default `1`).
    pub world_size: usize,
    pub world_size_given: bool,
    /// Rank 0 TCP rendezvous address (`host:port`) required when `world_size > 1`.
    pub master_addr: Option<String>,
    /// Multi-node collective transport (`auto`, `rdma`, or `tcp`).
    pub comm: CommKind,
    /// Timeout waiting for all ranks to complete cluster rendezvous at startup.
    pub comm_boot_timeout: std::time::Duration,
    pub comm_boot_timeout_given: bool,
    /// Per-collective timeout waiting on peers during inference steps (`None` disables).
    pub comm_step_timeout: Option<std::time::Duration>,
    pub comm_step_timeout_given: bool,
    /// Whether rank 0 exits non-zero upon cluster peer loss so orchestrators restart it.
    pub exit_on_peer_loss: bool,
    pub exit_on_peer_loss_given: bool,
}

/// Reads the arguments after `serve`. The error is a sentence for the person who typed them.
pub fn parse(args: &[String]) -> Result<ServeArgs, String> {
    let mut out = ServeArgs {
        model: PathBuf::new(),
        listen: "127.0.0.1:8080".into(),
        context: 8192,
        context_given: false,
        queue: Config::default().queue,
        options: Options::default(),
        guesses_given: false,
        prompt_batch_given: false,
        cache_bytes_given: false,
        temperature_given: false,
        top_p_given: false,
        top_k_given: false,
        head: true,
        draft: None,
        kv_cache: KvCacheKind::Bf16,
        kv_cache_given: false,
        linear_quant: LinearQuantKind::Bf16,
        linear_quant_given: false,
        max_image_pixels: dluth_model::qwen4::DEFAULT_MAX_IMAGE_PIXELS,
        max_image_pixels_given: false,
        max_video_frames: dluth_model::qwen4::DEFAULT_MAX_VIDEO_FRAMES,
        max_video_frames_given: false,
        max_batch: 1,
        max_batch_given: false,
        rank: 0,
        rank_given: false,
        world_size: 1,
        world_size_given: false,
        master_addr: None,
        comm: CommKind::Auto,
        comm_boot_timeout: dluth_model::comm::DEFAULT_COMM_BOOT_TIMEOUT,
        comm_boot_timeout_given: false,
        comm_step_timeout: Some(dluth_model::comm::DEFAULT_COMM_STEP_TIMEOUT),
        comm_step_timeout_given: false,
        exit_on_peer_loss: false,
        exit_on_peer_loss_given: false,
    };
    let mut name = None;
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let value = it.next().ok_or_else(|| format!("{flag} needs a value; {USAGE}"))?;
        let count = |least: usize| -> Result<usize, String> {
            value
                .parse::<usize>()
                .ok()
                .filter(|n| *n >= least)
                .ok_or_else(|| format!("{flag} {value}: a number of at least {least} is needed"))
        };
        match flag.as_str() {
            "--model" => out.model = PathBuf::from(value),
            "--listen" => out.listen = value.clone(),
            "--context" => {
                out.context = count(2)?;
                out.context_given = true;
            }
            "--name" => name = Some(value.clone()),
            "--guesses" => {
                out.options.guesses = count(0)?;
                out.guesses_given = true;
            }
            "--head" => {
                out.head = match value.as_str() {
                    "on" => true,
                    "off" => false,
                    other => return Err(format!("--head {other}: on or off is needed")),
                }
            }
            "--draft" => out.draft = Some(PathBuf::from(value)),
            "--match" => out.options.match_run = count(1)?,
            "--prompt-batch" => {
                out.options.prompt_batch = count(1)?;
                out.prompt_batch_given = true;
            }
            "--queue" => out.queue = count(1)?,
            "--temperature" => {
                out.options.temperature = value
                    .parse::<f32>()
                    .ok()
                    .filter(|t| t.is_finite() && *t >= 0.0)
                    .ok_or_else(|| format!("--temperature {value}: a number of at least 0 is needed"))?;
                out.temperature_given = true;
            }
            "--top-p" => {
                out.options.top_p = value
                    .parse::<f32>()
                    .ok()
                    .filter(|p| p.is_finite() && *p > 0.0 && *p <= 1.0)
                    .ok_or_else(|| format!("--top-p {value}: a number in (0, 1] is needed"))?;
                out.top_p_given = true;
            }
            "--top-k" => {
                out.options.top_k = count(0)?;
                out.top_k_given = true;
            }
            "--presence-penalty" => {
                out.options.presence_penalty = value
                    .parse::<f32>()
                    .ok()
                    .filter(|p| p.is_finite() && (-2.0..=2.0).contains(p))
                    .ok_or_else(|| format!("--presence-penalty {value}: a number in [-2, 2] is needed"))?;
            }
            "--thinking-budget" => out.options.thinking_budget = count(0)?,
            "--effort" => out.options.effort = parse_effort(value)?,
            "--cache-mb" => {
                let mb = count(0)?;
                out.options.cache_bytes = mb
                    .checked_mul(1024 * 1024)
                    .ok_or_else(|| format!("--cache-mb {value}: budget in bytes overflows"))?;
                out.cache_bytes_given = true;
            }
            "--max-image-pixels" => {
                out.max_image_pixels = count(1)?;
                out.max_image_pixels_given = true;
            }
            "--max-video-frames" => {
                out.max_video_frames = count(1)?;
                out.max_video_frames_given = true;
            }
            "--max-batch" => {
                out.max_batch = count(1)?;
                out.max_batch_given = true;
            }
            "--rank" => {
                out.rank = count(0)?;
                out.rank_given = true;
            }
            "--world-size" => {
                out.world_size = count(1)?;
                out.world_size_given = true;
            }
            "--master-addr" => out.master_addr = Some(value.clone()),
            "--kv-cache" => {
                out.kv_cache = match value.as_str() {
                    "bf16" => KvCacheKind::Bf16,
                    "fp8" => KvCacheKind::Fp8,
                    "fp4" => KvCacheKind::Fp4,
                    other => return Err(format!("--kv-cache {other}: bf16, fp8 or fp4 is needed")),
                };
                out.kv_cache_given = true;
            }
            "--linear-quant" => {
                out.linear_quant = match value.as_str() {
                    "bf16" => LinearQuantKind::Bf16,
                    "q8" => LinearQuantKind::Q8,
                    other => return Err(format!("--linear-quant {other}: bf16 or q8 is needed")),
                };
                out.linear_quant_given = true;
            }
            "--comm" => {
                out.comm = match value.as_str() {
                    "auto" => CommKind::Auto,
                    "rdma" => CommKind::Rdma,
                    "tcp" => CommKind::Tcp,
                    other => return Err(format!("--comm {other}: auto, rdma or tcp is needed")),
                };
            }
            "--comm-boot-timeout-ms" => {
                let ms = value
                    .parse::<u64>()
                    .ok()
                    .filter(|&n| n >= 1)
                    .ok_or_else(|| format!("--comm-boot-timeout-ms {value}: a number of at least 1 is needed"))?;
                out.comm_boot_timeout = std::time::Duration::from_millis(ms);
                out.comm_boot_timeout_given = true;
            }
            "--comm-step-timeout-ms" => {
                let ms = value
                    .parse::<u64>()
                    .ok()
                    .ok_or_else(|| format!("--comm-step-timeout-ms {value}: a non-negative integer is needed"))?;
                out.comm_step_timeout = (ms > 0).then(|| std::time::Duration::from_millis(ms));
                out.comm_step_timeout_given = true;
            }
            "--exit-on-peer-loss" => {
                out.exit_on_peer_loss = match value.as_str() {
                    "on" => true,
                    "off" => false,
                    other => return Err(format!("--exit-on-peer-loss {other}: on or off is needed")),
                };
                out.exit_on_peer_loss_given = true;
            }
            other => return Err(format!("unknown argument {other}; {USAGE}")),
        }
    }
    if out.model.as_os_str().is_empty() {
        return Err(format!("--model is needed; {USAGE}"));
    }
    if out.rank >= out.world_size {
        return Err(format!("--rank {} must be less than --world-size {}", out.rank, out.world_size));
    }
    if out.world_size > 1 && out.master_addr.is_none() {
        return Err(format!("--master-addr is needed when --world-size > 1; {USAGE}"));
    }
    if !out.exit_on_peer_loss_given {
        out.exit_on_peer_loss = out.world_size > 1;
    }
    // Listed under the directory's name unless told otherwise.
    out.options.name = name
        .or_else(|| out.model.file_name().map(|n| n.to_string_lossy().into_owned()))
        .unwrap_or_else(|| "dluth".into());
    Ok(out)
}

/// Applies multi-node environment defaults (`DLUTH_RANK`/`RANK`, `DLUTH_WORLD_SIZE`/`WORLD_SIZE`,
/// `DLUTH_MASTER_ADDR` or `MASTER_ADDR` + `MASTER_PORT`) for any flag not passed on the command line.
pub fn apply_multinode_env(args: &mut ServeArgs, env: impl Fn(&str) -> Option<String>) -> Result<(), String> {
    let pick = |primary: &str, fallback: &str| {
        env(primary).filter(|s| !s.trim().is_empty()).or_else(|| env(fallback).filter(|s| !s.trim().is_empty()))
    };
    if !args.world_size_given {
        if let Some(raw) = pick("DLUTH_WORLD_SIZE", "WORLD_SIZE") {
            let n = raw
                .trim()
                .parse::<usize>()
                .ok()
                .filter(|&n| n >= 1)
                .ok_or_else(|| format!("WORLD_SIZE={raw:?}: a whole number at least 1 is needed"))?;
            args.world_size = n;
        }
    }
    if !args.rank_given {
        if let Some(raw) = pick("DLUTH_RANK", "RANK") {
            let n = raw
                .trim()
                .parse::<usize>()
                .map_err(|_| format!("RANK={raw:?}: a non-negative whole number is needed"))?;
            args.rank = n;
        }
    }
    if args.master_addr.is_none() {
        if let Some(raw) = env("DLUTH_MASTER_ADDR").filter(|s| !s.trim().is_empty()) {
            args.master_addr = Some(raw.trim().to_string());
        } else if let Some(host) = env("MASTER_ADDR").filter(|s| !s.trim().is_empty()) {
            let host = host.trim();
            if host.contains(':') {
                args.master_addr = Some(host.to_string());
            } else {
                let port = env("MASTER_PORT").filter(|s| !s.trim().is_empty()).unwrap_or_else(|| "29500".into());
                args.master_addr = Some(format!("{host}:{}", port.trim()));
            }
        }
    }
    if args.rank >= args.world_size {
        return Err(format!("--rank {} must be less than --world-size {}", args.rank, args.world_size));
    }
    if args.world_size > 1 && args.master_addr.is_none() {
        return Err(format!("--master-addr is needed when --world-size > 1; {USAGE}"));
    }
    if !args.comm_boot_timeout_given {
        if let Some(raw) = env("DLUTH_COMM_BOOT_TIMEOUT_MS").filter(|s| !s.trim().is_empty()) {
            let ms = raw
                .trim()
                .parse::<u64>()
                .ok()
                .filter(|&n| n >= 1)
                .ok_or_else(|| format!("DLUTH_COMM_BOOT_TIMEOUT_MS={raw:?}: a number of at least 1 is needed"))?;
            args.comm_boot_timeout = std::time::Duration::from_millis(ms);
        }
    }
    if !args.comm_step_timeout_given {
        if let Some(raw) = env("DLUTH_COMM_STEP_TIMEOUT_MS").filter(|s| !s.trim().is_empty()) {
            let ms = raw
                .trim()
                .parse::<u64>()
                .map_err(|_| format!("DLUTH_COMM_STEP_TIMEOUT_MS={raw:?}: a non-negative integer is needed"))?;
            args.comm_step_timeout = (ms > 0).then(|| std::time::Duration::from_millis(ms));
        }
    }
    if !args.exit_on_peer_loss_given {
        args.exit_on_peer_loss = args.world_size > 1;
    }
    Ok(())
}

/// Applies sampling defaults from a Qwen4 checkpoint's `generation_config.json` for any
/// setting not explicitly passed on the command line.
pub fn apply_qwen4_generation_defaults(args: &mut ServeArgs, defaults: dluth_model::qwen4::GenerationDefaults) {
    if !args.temperature_given {
        if let Some(t) = defaults.temperature {
            args.options.temperature = t;
        }
    }
    if !args.top_p_given {
        if let Some(p) = defaults.top_p {
            args.options.top_p = p;
        }
    }
    if !args.top_k_given {
        if let Some(k) = defaults.top_k {
            args.options.top_k = k;
        }
    }
}

/// Serves any `Engine` until a SIGTERM or SIGINT ends the run: it stops accepting new
/// requests, finishes the ones it has, and returns. Prints where it listens and one line
/// per request to standard error; never a key, a prompt or a reply.
pub fn serve_engine(engine: &mut dyn Engine, args: &ServeArgs, summary: &str) -> Result<(), String> {
    let listener = TcpListener::bind(&args.listen).map_err(|e| format!("cannot listen on {}: {e}", args.listen))?;
    let address = listener.local_addr().map_err(|e| e.to_string())?;
    let api_key = std::env::var(KEY_VARIABLE).ok().filter(|k| !k.is_empty());
    eprintln!(
        "serving {} on http://{address}/v1 ({summary}, {})",
        args.options.name,
        if api_key.is_some() { "a key is required" } else { "no key is required" }
    );
    let config = Config { api_key, queue: args.queue, exit_on_peer_loss: args.exit_on_peer_loss, ..Config::default() };
    let flag = Arc::new(AtomicBool::new(false));
    // SIGTERM and SIGINT drain the server: stop accepting, finish the requests in
    // hand, then return.
    stop_on_signals(flag.clone());
    serve(listener, engine, config, flag, &mut |line| eprintln!("{line}")).map_err(|e| e.to_string())
}

/// Serves an Inkling `model` until the process ends.
pub fn run<'t, O: Ops>(
    model: Inkling<'_, O>,
    tokenizer: &'t Tokenizer,
    args: &ServeArgs,
    drafter: Option<Box<dyn Drafter<O::V> + 't>>,
) -> Result<(), String> {
    let summary = format!(
        "context {} tokens, {} guesses per sweep from {}",
        model.capacity(),
        args.options.guesses,
        if drafter.is_some() { "the model's draft head" } else { "the text itself" },
    );
    let mut engine = match drafter {
        Some(drafter) => InklingEngine::with_drafter(model, tokenizer, args.options.clone(), drafter)
            .map_err(|e| format!("the drafter does not fit the model: {e:?}"))?,
        None => InklingEngine::new(model, tokenizer, args.options.clone()),
    };
    serve_engine(&mut engine, args, &summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use dluth_model::inkling::prompt::Effort;

    fn args(text: &str) -> Vec<String> {
        text.split_whitespace().map(str::to_string).collect()
    }

    #[test]
    fn arguments_are_read_and_the_rest_defaults() {
        let a = parse(&args("--model /models/Inkling-2-Mini")).unwrap();
        assert_eq!((a.listen.as_str(), a.context, a.options.name.as_str()), ("127.0.0.1:8080", 8192, "Inkling-2-Mini"));
        assert_eq!((a.options.guesses, a.options.match_run, a.options.prompt_batch), (4, 2, 16));
        assert!(!a.context_given && !a.guesses_given && !a.prompt_batch_given);
        assert!(!a.temperature_given && !a.top_p_given && !a.top_k_given);
        assert_eq!(
            (a.options.top_p, a.options.top_k, a.options.presence_penalty, a.options.thinking_budget),
            (1.0, 0, 0.0, 0)
        );
        let a = parse(&args(
            "--listen 0.0.0.0:9000 --model m --context 4096 --name mine --guesses 0 --match 3 --prompt-batch 8 \
             --temperature 0 --top-p 0.9 --top-k 20 --presence-penalty 1.5 --thinking-budget 4096 --effort low --queue 2",
        ))
        .unwrap();
        assert_eq!((a.listen.as_str(), a.context, a.queue, a.options.name.as_str()), ("0.0.0.0:9000", 4096, 2, "mine"));
        assert_eq!((a.options.guesses, a.options.match_run, a.options.prompt_batch), (0, 3, 8));
        assert!(a.context_given && a.guesses_given && a.prompt_batch_given);
        assert!(a.temperature_given && a.top_p_given && a.top_k_given);
        assert_eq!(
            (
                a.options.temperature,
                a.options.top_p,
                a.options.top_k,
                a.options.presence_penalty,
                a.options.thinking_budget,
                a.options.effort,
            ),
            (0.0, 0.9, 20, 1.5, 4096, Effort::Low)
        );
        assert!(a.guesses_given && a.head);
        let a = parse(&args("--model m --head off --effort off --draft /models/dflash2 --cache-mb 512")).unwrap();
        assert!(!a.context_given && !a.guesses_given && !a.head);
        assert_eq!(a.options.effort, Effort::None);
        assert_eq!(a.draft, Some(PathBuf::from("/models/dflash2")));
        assert_eq!(a.options.cache_bytes, 512 * 1024 * 1024);
        let disabled = parse(&args("--model m --cache-mb 0")).unwrap();
        assert_eq!(disabled.options.cache_bytes, 0);

        let default_px = parse(&args("--model m")).unwrap();
        assert_eq!(default_px.max_image_pixels, dluth_model::qwen4::DEFAULT_MAX_IMAGE_PIXELS);
        assert!(!default_px.max_image_pixels_given);
        let custom_px = parse(&args("--model m --max-image-pixels 1048576")).unwrap();
        assert_eq!(custom_px.max_image_pixels, 1_048_576);
        assert!(custom_px.max_image_pixels_given);

        assert_eq!(default_px.max_video_frames, dluth_model::qwen4::DEFAULT_MAX_VIDEO_FRAMES);
        assert!(!default_px.max_video_frames_given);
        let custom_frames = parse(&args("--model m --max-video-frames 32")).unwrap();
        assert_eq!(custom_frames.max_video_frames, 32);
        assert!(custom_frames.max_video_frames_given);

        assert_eq!(default_px.max_batch, 1);
        assert!(!default_px.max_batch_given);
        let custom_batch = parse(&args("--model m --max-batch 4")).unwrap();
        assert_eq!(custom_batch.max_batch, 4);
        assert!(custom_batch.max_batch_given);

        assert_eq!(default_px.linear_quant, LinearQuantKind::Bf16);
        assert!(!default_px.linear_quant_given);
        let q8 = parse(&args("--model m --linear-quant q8")).unwrap();
        assert_eq!(q8.linear_quant, LinearQuantKind::Q8);
        assert!(q8.linear_quant_given);

        let ep =
            parse(&args("--model m --rank 1 --world-size 3 --master-addr 192.168.1.28:29500 --comm rdma")).unwrap();
        assert_eq!((ep.rank, ep.world_size, ep.comm), (1, 3, CommKind::Rdma));
        assert_eq!(ep.master_addr.as_deref(), Some("192.168.1.28:29500"));
    }

    #[test]
    fn bad_arguments_are_refused_in_words() {
        for (text, word) in [
            ("", "--model is needed"),
            ("--model", "needs a value"),
            ("--model m --context 1", "at least 2"),
            ("--model m --context many", "--context many"),
            ("--model m --match 0", "at least 1"),
            ("--model m --temperature -1", "--temperature -1"),
            ("--model m --top-p 0", "--top-p 0"),
            ("--model m --top-p 1.5", "--top-p 1.5"),
            ("--model m --top-k -1", "--top-k -1"),
            ("--model m --presence-penalty 2.5", "--presence-penalty 2.5"),
            ("--model m --presence-penalty -2.5", "--presence-penalty -2.5"),
            ("--model m --thinking-budget -1", "--thinking-budget -1"),
            ("--model m --effort extreme", "extreme"),
            ("--model m --cache-mb -5", "--cache-mb -5"),
            ("--model m --max-image-pixels 0", "at least 1"),
            ("--model m --max-video-frames 0", "at least 1"),
            ("--model m --max-batch 0", "at least 1"),
            ("--model m --port 80", "unknown argument --port"),
            ("--model m --head maybe", "on or off"),
            ("--model m --world-size 0", "at least 1"),
            ("--model m --rank 2 --world-size 2 --master-addr 127.0.0.1:29500", "less than --world-size"),
            ("--model m --world-size 3", "--master-addr is needed"),
            ("--model m --comm nccl", "auto, rdma or tcp"),
            ("--model m --comm-boot-timeout-ms 0", "at least 1"),
            ("--model m --comm-step-timeout-ms nope", "non-negative"),
            ("--model m --exit-on-peer-loss maybe", "on or off"),
            ("--model m --kv-cache int4", "bf16, fp8 or fp4"),
            ("--model m --linear-quant q4", "bf16 or q8"),
        ] {
            let e = parse(&args(text)).unwrap_err();
            assert!(e.contains(word), "{text}: {e}");
        }
    }

    #[test]
    fn kv_cache_flag_parses_bf16_fp8_and_fp4() {
        let a = parse(&args("--model m --kv-cache fp8")).unwrap();
        assert_eq!(a.kv_cache, KvCacheKind::Fp8);
        assert!(a.kv_cache_given);
        let b = parse(&args("--model m --kv-cache bf16")).unwrap();
        assert_eq!(b.kv_cache, KvCacheKind::Bf16);
        let c = parse(&args("--model m --kv-cache fp4")).unwrap();
        assert_eq!(c.kv_cache, KvCacheKind::Fp4);
    }

    #[test]
    fn qwen4_generation_defaults_fill_only_unset_cli_flags() {
        let defaults =
            dluth_model::qwen4::GenerationDefaults { temperature: Some(0.8), top_p: Some(0.95), top_k: Some(20) };
        let mut a = parse(&args("--model m")).unwrap();
        apply_qwen4_generation_defaults(&mut a, defaults);
        assert_eq!((a.options.temperature, a.options.top_p, a.options.top_k), (0.8, 0.95, 20));

        let mut b = parse(&args("--model m --temperature 0 --top-p 1.0 --top-k 0")).unwrap();
        apply_qwen4_generation_defaults(&mut b, defaults);
        assert_eq!((b.options.temperature, b.options.top_p, b.options.top_k), (0.0, 1.0, 0));
    }

    #[test]
    fn multinode_env_fills_only_unset_cli_flags() {
        let mut a = parse(&args("--model m")).unwrap();
        apply_multinode_env(&mut a, |k| match k {
            "RANK" => Some("2".into()),
            "WORLD_SIZE" => Some("3".into()),
            "MASTER_ADDR" => Some("192.168.1.28".into()),
            "MASTER_PORT" => Some("29500".into()),
            _ => None,
        })
        .unwrap();
        assert_eq!((a.rank, a.world_size), (2, 3));
        assert_eq!(a.master_addr.as_deref(), Some("192.168.1.28:29500"));

        let mut b = parse(&args("--model m --rank 0 --world-size 2 --master-addr 10.0.0.1:29501")).unwrap();
        apply_multinode_env(&mut b, |k| match k {
            "DLUTH_RANK" => Some("1".into()),
            "DLUTH_WORLD_SIZE" => Some("4".into()),
            "DLUTH_MASTER_ADDR" => Some("192.168.1.28:29500".into()),
            _ => None,
        })
        .unwrap();
        assert_eq!((b.rank, b.world_size), (0, 2));
        assert_eq!(b.master_addr.as_deref(), Some("10.0.0.1:29501"));
    }

    #[test]
    fn comm_timeouts_and_exit_on_peer_loss_parse_from_cli_and_env() {
        let single = parse(&args("--model m")).unwrap();
        assert!(!single.exit_on_peer_loss);
        assert_eq!(single.comm_boot_timeout, dluth_model::comm::DEFAULT_COMM_BOOT_TIMEOUT);
        assert_eq!(single.comm_step_timeout, Some(dluth_model::comm::DEFAULT_COMM_STEP_TIMEOUT));

        let multi = parse(&args(
            "--model m --rank 0 --world-size 2 --master-addr 127.0.0.1:29500 --comm-boot-timeout-ms 45000 --comm-step-timeout-ms 5000",
        ))
        .unwrap();
        assert!(multi.exit_on_peer_loss);
        assert_eq!(multi.comm_boot_timeout, std::time::Duration::from_millis(45_000));
        assert_eq!(multi.comm_step_timeout, Some(std::time::Duration::from_millis(5_000)));

        let disabled = parse(&args(
            "--model m --rank 0 --world-size 2 --master-addr 127.0.0.1:29500 --comm-step-timeout-ms 0 --exit-on-peer-loss off",
        ))
        .unwrap();
        assert!(!disabled.exit_on_peer_loss);
        assert_eq!(disabled.comm_step_timeout, None);

        let mut from_env = parse(&args("--model m")).unwrap();
        apply_multinode_env(&mut from_env, |k| match k {
            "DLUTH_WORLD_SIZE" => Some("2".into()),
            "DLUTH_RANK" => Some("0".into()),
            "DLUTH_MASTER_ADDR" => Some("127.0.0.1:29500".into()),
            "DLUTH_COMM_BOOT_TIMEOUT_MS" => Some("90000".into()),
            "DLUTH_COMM_STEP_TIMEOUT_MS" => Some("12000".into()),
            _ => None,
        })
        .unwrap();
        assert!(from_env.exit_on_peer_loss);
        assert_eq!(from_env.comm_boot_timeout, std::time::Duration::from_millis(90_000));
        assert_eq!(from_env.comm_step_timeout, Some(std::time::Duration::from_millis(12_000)));
    }

    #[test]
    fn version_line_includes_version_and_commit() {
        let line = version_line("dluth-cuda");
        let commit = build_commit();
        assert!(!commit.is_empty());
        assert_eq!(line, format!("dluth-cuda {} ({commit})", env!("CARGO_PKG_VERSION")));
    }
}
