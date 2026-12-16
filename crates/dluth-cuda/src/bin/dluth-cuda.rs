//! Serves an Inkling 2 or Qwen4 model from a CUDA device in the chat-completions format.
//!
//!     dluth-cuda serve --model <directory> [--listen <address:port>] [--context <tokens>] ...
//!
//! The arguments are those of `dluth serve`. Before it listens, the program runs one token
//! through the model, which copies every layer's weights to the device, so that the first
//! request does not pay for that.

use dluth_cuda::deepseek_v41::{estimate_device_bytes as estimate_deepseek_bytes, DeepseekV41Cuda};
use dluth_cuda::dflash2::CudaDFlash2Drafter;
use dluth_cuda::draft_head::CudaDraftHead;
use dluth_cuda::ops::CudaOps;
use dluth_cuda::qwen4::{estimate_device_bytes, CudaQwen4Ops};
use dluth_cuda::rdma::{RdmaComm, RdmaConfig};
use dluth_cuda::vision::CudaQwen4Vision;
use dluth_cuda::wide::{WideOps, WideVec, MAX_SWEEP};
use dluth_cuda::{CudaDevice, Module};
use dluth_model::comm::{Comm, SingleRankComm, TcpComm};
use dluth_model::deepseek_v41::{self, DeepseekV41Model, DeepseekV41Snapshot, EngramOpts};
use dluth_model::inkling::mtp::load_mtp_config;
use dluth_model::inkling::{load_config, model_kind, Drafter, Inkling, ModelKind};
use dluth_model::qwen4::{self, Qwen4};
use dluth_model::tokenizer::Tokenizer;
use dluth_model::weights::Weights;
use dluth_model::ModelError;
use dluth_serve::cli;
use dluth_serve::engine::{DeepseekV41Engine, Qwen4Engine};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

fn serve_inkling(mut args: cli::ServeArgs) -> Result<(), String> {
    if args.draft.is_some() {
        return Err("--draft is only supported with Qwen4 models".into());
    }
    if args.max_image_pixels_given {
        return Err("--max-image-pixels is only supported with Qwen4 vision models".into());
    }
    if args.max_video_frames_given {
        return Err("--max-video-frames is only supported with Qwen4 vision models".into());
    }
    if args.max_batch_given && args.max_batch > 1 {
        return Err("--max-batch above 1 is only supported with Qwen4 models".into());
    }
    if args.world_size > 1 {
        return Err("--world-size > 1 is only supported with DeepSeek-V4.1 models".into());
    }
    let text = |e: &dyn std::fmt::Display| e.to_string();
    let weights = Weights::open_dir(&args.model).map_err(|e| text(&e))?;
    let tokenizer = Tokenizer::from_dir(&args.model).map_err(|e| text(&e))?;
    let cfg = load_config(&args.model).map_err(|e| text(&e))?;
    let dev = CudaDevice::open(0).map_err(|e| text(&e))?;
    let module = Module::load_embedded(&dev).map_err(|e| text(&e))?;
    let mut ops = CudaOps::new(&dev, &module).map_err(|e| text(&e))?;
    // The model's own draft head, if the checkpoint has one: it proposes tokens that the
    // model then checks several at a time. It reads the model's output table on the device.
    if !args.prompt_batch_given {
        // Measured on the GB10: reading gets faster up to here and no faster beyond.
        args.options.prompt_batch = 256;
    }
    if args.options.prompt_batch > MAX_SWEEP {
        return Err(format!("--prompt-batch: the device takes at most {MAX_SWEEP} positions at a time"));
    }
    // A head that is switched off is not looked at; one whose description cannot be read
    // is done without, with the reason said.
    let described = if args.head {
        load_mtp_config(&args.model).unwrap_or_else(|e| {
            eprintln!("going without the draft head: {e}");
            None
        })
    } else {
        None
    };
    let head: Option<Box<dyn Drafter<WideVec> + '_>> = match described {
        Some(head_cfg) if args.model.join("mtp.safetensors").exists() => {
            let (h, vocab_out) = (cfg.hidden, cfg.vocab_out);
            let unembed = &weights.bytes("model.llm.unembed.weight").map_err(|e| text(&e))?[..vocab_out * h * 2];
            let table = ops.device_weight(unembed).map_err(|e| text(&e))?;
            let embed_norm: Vec<f32> = weights
                .bytes("model.llm.embed_norm.weight")
                .map_err(|e| text(&e))?
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32::from_bits((u16::from_le_bytes(*c) as u32) << 16))
                .collect();
            let embed = weights.bytes("model.llm.embed.weight").map_err(|e| text(&e))?;
            let head = CudaDraftHead::load(
                &dev,
                &module,
                &args.model,
                head_cfg,
                embed,
                embed_norm,
                table,
                vocab_out,
                args.context,
            )
            .map_err(|e| text(&e))?;
            // Two guesses a sweep is where this head pays best on this machine.
            if !args.guesses_given {
                args.options.guesses = 2;
            }
            Some(Box::new(head))
        }
        _ => None,
    };
    let mut model = Inkling::with_ops(cfg, &weights, args.context, WideOps::new(ops)).map_err(|e| text(&e))?;

    // Any token will do: each layer's weights go to the device the first time the layer runs.
    let started = Instant::now();
    model.forward_token(0, 0).map_err(|e| text(&e))?;
    eprintln!(
        "{:.1} GB of weights on the device after {:.0} s",
        model.ops().weight_bytes() as f64 / 1e9,
        started.elapsed().as_secs_f64()
    );
    cli::run(model, &tokenizer, &args, head)
}

fn serve_qwen4(mut args: cli::ServeArgs) -> Result<(), String> {
    if args.world_size > 1 {
        return Err("--world-size > 1 is only supported with DeepSeek-V4.1 models".into());
    }
    let text = |e: &dyn std::fmt::Display| e.to_string();
    if !args.prompt_batch_given {
        args.options.prompt_batch = 512;
    }
    let cfg = qwen4::load_config(&args.model).map_err(|e| text(&e))?;
    if let Some(defaults) = qwen4::load_generation_defaults(&args.model).map_err(|e| text(&e))? {
        cli::apply_qwen4_generation_defaults(&mut args, defaults);
    }
    let context = if args.context_given {
        if args.context > cfg.max_position_embeddings {
            return Err(format!(
                "--context {} exceeds the model's limit of {}",
                args.context, cfg.max_position_embeddings
            ));
        }
        args.context
    } else {
        cli::QWEN4_DEFAULT_CONTEXT.min(cfg.max_position_embeddings)
    };
    let dev = CudaDevice::open(0).map_err(|e| text(&e))?;
    let needed = estimate_device_bytes(&cfg, context).map_err(|e| text(&e))?;
    let (free, total) = dev.memory_info().map_err(|e| text(&e))?;
    if needed > free {
        return Err(format!(
            "estimated {:.1} GB for weights and {context}-token context exceeds {:.1} GB free on the device ({:.1} GB total)",
            needed as f64 / 1e9,
            free as f64 / 1e9,
            total as f64 / 1e9,
        ));
    }
    let weights = Weights::open_dir(&args.model).map_err(|e| text(&e))?;
    let tokenizer = Tokenizer::from_dir(&args.model).map_err(|e| text(&e))?;
    let module = Module::load_embedded(&dev).map_err(|e| text(&e))?;
    let started = Instant::now();
    let mut ops = CudaQwen4Ops::new(&dev, &module, &weights, &cfg, &args.model).map_err(|e| text(&e))?;
    let mut dflash_weight_bytes = 0usize;
    let dflash = if let Some(draft_dir) = &args.draft {
        let draft_cfg = qwen4::dflash2::load_dflash2_config(draft_dir, &cfg).map_err(|e| text(&e))?;
        let max_proposals = draft_cfg.max_proposals();
        if !args.guesses_given {
            args.options.guesses = max_proposals;
        } else if args.options.guesses > max_proposals {
            return Err(format!(
                "--guesses {} exceeds the DFlash2 drafter's limit of {max_proposals}",
                args.options.guesses
            ));
        }
        if args.options.guesses > 0 {
            let draft_weights = Weights::open_dir(draft_dir).map_err(|e| text(&e))?;
            let unembed_dev =
                ops.device_weight(weights.bytes("lm_head.weight").map_err(|e| text(&e))?).map_err(|e| text(&e))?;
            let embed_host = weights.bytes("model.language_model.embed_tokens.weight").map_err(|e| text(&e))?;
            let drafter = CudaDFlash2Drafter::new(&dev, &module, draft_cfg, &draft_weights, embed_host, unembed_dev)
                .map_err(|e| text(&e))?;
            dflash_weight_bytes = drafter.weight_bytes();
            Some(drafter)
        } else {
            None
        }
    } else {
        None
    };
    let mut vision_weight_bytes = 0usize;
    let vision = if let Some(vis_cfg) = cfg.vision {
        let mut prep = qwen4::load_image_preprocessor_config(&args.model, &vis_cfg).map_err(|e| text(&e))?;
        prep = prep.with_max_pixels(args.max_image_pixels).map_err(|e| text(&e))?;
        let mut vprep = qwen4::load_video_preprocessor_config(&args.model, &vis_cfg).map_err(|e| text(&e))?;
        vprep = vprep.with_max_frames(args.max_video_frames).map_err(|e| text(&e))?;
        let enc = CudaQwen4Vision::load(&dev, &module, vis_cfg, &weights).map_err(|e| text(&e))?;
        vision_weight_bytes = enc.weight_bytes();
        Some((enc, prep, vprep))
    } else {
        if args.max_image_pixels_given {
            return Err("--max-image-pixels requires a vision-capable Qwen4 model".into());
        }
        if args.max_video_frames_given {
            return Err("--max-video-frames requires a vision-capable Qwen4 model".into());
        }
        None
    };
    let has_vision = vision.is_some();
    let mut model = Qwen4::with_slots(cfg, &weights, context, args.max_batch, ops).map_err(|e| text(&e))?;
    let use_dflash = dflash.is_some();
    if let Some(drafter) = dflash {
        model.set_dflash(Some(Box::new(drafter))).map_err(|e| text(&e))?;
    }
    let use_mtp = !use_dflash && args.head && model.has_mtp();
    if !use_dflash && !use_mtp {
        args.options.guesses = 0;
    } else if use_mtp && !args.guesses_given {
        // Measured on GB10: 1 guess per sweep maximizes median throughput across reasoning and code.
        args.options.guesses = 1;
    }
    if use_dflash {
        model.feed(&[0], 0).map_err(|e| text(&e))?;
    } else if use_mtp && args.options.guesses > 0 {
        model.set_mtp_active(true).map_err(|e| text(&e))?;
        // Warm up two tokens so both the main layers and the MTP head land on the device.
        model.feed(&[0, 0], 0).map_err(|e| text(&e))?;
    } else {
        // Warm up one token so every lazily-converted weight matrix is on the device before listening.
        model.forward_token(0, 0).map_err(|e| text(&e))?;
    }
    model.reset().map_err(|e| text(&e))?;
    eprintln!(
        "{:.1} GB of weights on the device after {:.0} s",
        (model.ops().weight_bytes() + dflash_weight_bytes + vision_weight_bytes) as f64 / 1e9,
        started.elapsed().as_secs_f64()
    );
    let mut summary = if use_dflash && args.options.guesses > 0 {
        let noun = if args.options.guesses == 1 { "guess" } else { "guesses" };
        format!("context {context} tokens, {} {noun} per sweep from DFlash2", args.options.guesses)
    } else if use_mtp && args.options.guesses > 0 {
        let noun = if args.options.guesses == 1 { "guess" } else { "guesses" };
        format!("context {context} tokens, {} {noun} per sweep from the model's MTP head", args.options.guesses)
    } else {
        format!("context {context} tokens")
    };
    if has_vision {
        summary.push_str(", vision enabled");
    }
    if args.max_batch > 1 {
        summary.push_str(&format!(", up to {} concurrent requests", args.max_batch));
    }
    let mut engine = Qwen4Engine::new(model, &tokenizer, args.options.clone());
    if let Some((enc, prep, vprep)) = vision {
        engine = engine.with_vision(Box::new(enc), prep).with_video_prep(vprep);
    }
    cli::serve_engine(&mut engine, &args, &summary)
}

const OP_STEP: u32 = 1;
const OP_RESET: u32 = 2;
const OP_SHUTDOWN: u32 = 3;
const OP_PREFILL: u32 = 4;
const OP_DSPARK_DRAFT: u32 = 5;
const OP_VERIFY: u32 = 6;
const OP_COMMIT: u32 = 7;
const OP_PREFILL_IMAGE: u32 = 8;
const OP_VERIFY_GREEDY: u32 = 9;
const OP_DSPARK_DRAFT_SAMPLED: u32 = 10;
const OP_VERIFY_SAMPLED: u32 = 11;
const CMD_LEN: usize = 12; // 48 bytes -> single inline RoCE v2 RDMA send (<= 64 B)
const CMD_INLINE_TOKS: usize = CMD_LEN - 2;

/// Rank-0 wrapper that broadcasts lockstep step/reset commands to worker ranks `1..world_size`
/// before invoking the local GPU forward pass.
struct CoordinatedDeepseekV41<M> {
    inner: M,
    comm: Arc<dyn Comm>,
}

impl<M: DeepseekV41Model> DeepseekV41Model for CoordinatedDeepseekV41<M> {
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
        if self.comm.world_size() > 1 {
            let mut cmd = [0u32; CMD_LEN];
            cmd[0] = OP_RESET;
            let _ = self.comm.broadcast_u32(0, &mut cmd);
        }
        self.inner.reset();
    }

    fn step_token(&mut self, token: u32) -> Result<Vec<f32>, ModelError> {
        if self.comm.world_size() > 1 {
            let mut cmd = [0u32; CMD_LEN];
            cmd[0] = OP_STEP;
            cmd[1] = token;
            self.comm.broadcast_u32(0, &mut cmd)?;
        }
        self.inner.step_token(token)
    }

    fn prefill_tokens(&mut self, tokens: &[u32], compute_logits: bool) -> Result<Vec<f32>, ModelError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        if self.comm.world_size() > 1 {
            let packed = ((tokens.len() as u32) << 1) | u32::from(compute_logits);
            let mut cmd = [0u32; CMD_LEN];
            cmd[0] = OP_PREFILL;
            cmd[1] = packed;
            if tokens.len() <= CMD_INLINE_TOKS {
                cmd[2..2 + tokens.len()].copy_from_slice(tokens);
                self.comm.broadcast_u32(0, &mut cmd)?;
            } else {
                self.comm.broadcast_u32(0, &mut cmd)?;
                let mut buf = tokens.to_vec();
                self.comm.broadcast_u32(0, &mut buf)?;
            }
        }
        self.inner.prefill_tokens(tokens, compute_logits)
    }

    fn prefill_image_embeddings(&mut self, embeds: &[f32], compute_logits: bool) -> Result<Vec<f32>, ModelError> {
        if embeds.is_empty() {
            return Ok(Vec::new());
        }
        if self.comm.world_size() > 1 {
            let packed = ((embeds.len() as u32) << 1) | u32::from(compute_logits);
            let mut cmd = [0u32; CMD_LEN];
            cmd[0] = OP_PREFILL_IMAGE;
            cmd[1] = packed;
            self.comm.broadcast_u32(0, &mut cmd)?;
            let mut bits: Vec<u32> = embeds.iter().map(|&v| v.to_bits()).collect();
            self.comm.broadcast_u32(0, &mut bits)?;
        }
        self.inner.prefill_image_embeddings(embeds, compute_logits)
    }

    fn dspark_block_size(&self) -> usize {
        self.inner.dspark_block_size()
    }

    fn dspark_draft(&mut self, last_token: u32, max_drafts: usize) -> Result<Vec<u32>, ModelError> {
        if self.comm.world_size() > 1 {
            let mut cmd = [0u32; CMD_LEN];
            cmd[0] = OP_DSPARK_DRAFT;
            cmd[1] = last_token;
            cmd[2] = max_drafts as u32;
            self.comm.broadcast_u32(0, &mut cmd)?;
        }
        self.inner.dspark_draft(last_token, max_drafts)
    }

    fn dspark_draft_sampled(
        &mut self,
        last_token: u32,
        max_drafts: usize,
        temperature: f32,
        seed: u64,
    ) -> Result<Vec<u32>, ModelError> {
        if self.comm.world_size() > 1 {
            let mut cmd = [0u32; CMD_LEN];
            cmd[0] = OP_DSPARK_DRAFT_SAMPLED;
            cmd[1] = last_token;
            cmd[2] = max_drafts as u32;
            cmd[3] = temperature.to_bits();
            cmd[4] = seed as u32;
            cmd[5] = (seed >> 32) as u32;
            self.comm.broadcast_u32(0, &mut cmd)?;
        }
        self.inner.dspark_draft_sampled(last_token, max_drafts, temperature, seed)
    }

    fn verify_tokens(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, ModelError> {
        if self.comm.world_size() > 1 {
            let mut cmd = [0u32; CMD_LEN];
            cmd[0] = OP_VERIFY;
            cmd[1] = tokens.len() as u32;
            if tokens.len() <= CMD_INLINE_TOKS {
                cmd[2..2 + tokens.len()].copy_from_slice(tokens);
                self.comm.broadcast_u32(0, &mut cmd)?;
            } else {
                self.comm.broadcast_u32(0, &mut cmd)?;
                let mut buf = tokens.to_vec();
                self.comm.broadcast_u32(0, &mut buf)?;
            }
        }
        self.inner.verify_tokens(tokens)
    }

    fn verify_tokens_greedy(&mut self, tokens: &[u32]) -> Result<Vec<u32>, ModelError> {
        if self.comm.world_size() > 1 {
            let mut cmd = [0u32; CMD_LEN];
            cmd[0] = OP_VERIFY_GREEDY;
            cmd[1] = tokens.len() as u32;
            if tokens.len() <= CMD_INLINE_TOKS {
                cmd[2..2 + tokens.len()].copy_from_slice(tokens);
                self.comm.broadcast_u32(0, &mut cmd)?;
            } else {
                self.comm.broadcast_u32(0, &mut cmd)?;
                let mut buf = tokens.to_vec();
                self.comm.broadcast_u32(0, &mut buf)?;
            }
        }
        self.inner.verify_tokens_greedy(tokens)
    }

    fn verify_tokens_sampled(&mut self, tokens: &[u32], temperature: f32, seed: u64) -> Result<Vec<u32>, ModelError> {
        if self.comm.world_size() > 1 {
            let mut cmd = [0u32; CMD_LEN];
            cmd[0] = OP_VERIFY_SAMPLED;
            cmd[1] = tokens.len() as u32;
            cmd[2] = temperature.to_bits();
            cmd[3] = seed as u32;
            cmd[4] = (seed >> 32) as u32;
            let inline_cap = CMD_LEN - 5;
            if tokens.len() <= inline_cap {
                cmd[5..5 + tokens.len()].copy_from_slice(tokens);
                self.comm.broadcast_u32(0, &mut cmd)?;
            } else {
                self.comm.broadcast_u32(0, &mut cmd)?;
                let mut buf = tokens.to_vec();
                self.comm.broadcast_u32(0, &mut buf)?;
            }
        }
        self.inner.verify_tokens_sampled(tokens, temperature, seed)
    }

    fn commit_verified(&mut self, keep: usize) -> Result<(), ModelError> {
        if self.comm.world_size() > 1 {
            let mut cmd = [0u32; CMD_LEN];
            cmd[0] = OP_COMMIT;
            cmd[1] = keep as u32;
            self.comm.broadcast_u32(0, &mut cmd)?;
        }
        self.inner.commit_verified(keep)
    }

    fn snapshot(&self) -> Result<DeepseekV41Snapshot, ModelError> {
        self.inner.snapshot()
    }

    fn restore(&mut self, snap: &DeepseekV41Snapshot) -> Result<(), ModelError> {
        self.inner.restore(snap)
    }
}

fn build_comm(args: &cli::ServeArgs) -> Result<(Arc<dyn Comm>, String), String> {
    let text = |e: &dyn std::fmt::Display| e.to_string();
    if args.world_size == 1 {
        return Ok((Arc::new(SingleRankComm), "single-rank".into()));
    }
    let master =
        args.master_addr.as_deref().ok_or_else(|| "--master-addr is needed when --world-size > 1".to_string())?;
    let timeout = Duration::from_secs(120);
    match args.comm {
        cli::CommKind::Tcp => {
            let tcp = TcpComm::connect(args.rank, args.world_size, master, timeout).map_err(|e| text(&e))?;
            Ok((Arc::new(tcp), format!("EP={} tcp", args.world_size)))
        }
        cli::CommKind::Rdma => {
            let rdma_cfg = RdmaConfig::from_env().map_err(|e| text(&e))?;
            let rdma =
                RdmaComm::connect(args.rank, args.world_size, master, timeout, rdma_cfg).map_err(|e| text(&e))?;
            let desc = format!("EP={} rdma({})", args.world_size, rdma.hca_name());
            Ok((Arc::new(rdma), desc))
        }
        cli::CommKind::Auto => {
            let rdma_cfg = RdmaConfig::from_env().map_err(|e| text(&e))?;
            match RdmaComm::connect(args.rank, args.world_size, master, timeout, rdma_cfg) {
                Ok(rdma) => {
                    let desc = format!("EP={} rdma({})", args.world_size, rdma.hca_name());
                    Ok((Arc::new(rdma), desc))
                }
                Err(e) => {
                    eprintln!("rank {}: RoCE RDMA unavailable ({e}); falling back to TCP collectives", args.rank);
                    let tcp = TcpComm::connect(args.rank, args.world_size, master, timeout).map_err(|e| text(&e))?;
                    Ok((Arc::new(tcp), format!("EP={} tcp", args.world_size)))
                }
            }
        }
    }
}

fn serve_deepseek_v41(args: cli::ServeArgs) -> Result<(), String> {
    if args.draft.is_some() {
        return Err("--draft is not supported for DeepSeek-V4.1 models".into());
    }
    if args.max_image_pixels_given || args.max_video_frames_given {
        return Err("DeepSeek-V4.1 vision serving is not yet implemented".into());
    }
    if args.max_batch > 1 {
        return Err("--max-batch > 1 is not yet supported for DeepSeek-V4.1 models".into());
    }
    let text = |e: &dyn std::fmt::Display| e.to_string();
    let cfg = deepseek_v41::load_config(&args.model).map_err(|e| text(&e))?;
    let eos = cfg.eos_token_id;
    let context = if args.context_given {
        args.context
    } else {
        cfg.max_position_embeddings.min(cli::DEEPSEEK_V41_DEFAULT_CONTEXT)
    };
    let est_gb = estimate_deepseek_bytes(&cfg, context, args.world_size) as f64 / (1024.0 * 1024.0 * 1024.0);
    eprintln!(
        "rank {}/{}: estimated device footprint {:.2} GiB (Engram stays on disk)",
        args.rank, args.world_size, est_gb
    );

    let (comm, comm_desc) = build_comm(&args)?;
    let tokenizer = Tokenizer::from_dir(&args.model).map_err(|e| text(&e))?;
    let dev = CudaDevice::open(0).map_err(|e| text(&e))?;
    let module = Module::load_embedded(&dev).map_err(|e| text(&e))?;

    let started = Instant::now();
    // Drop `Weights` immediately after device upload so all 48 safetensors mmaps are unmapped
    // before serving starts, freeing unified memory page-cache headroom on GB10.
    let mut model = {
        let weights = Weights::open_dir(&args.model).map_err(|e| text(&e))?;
        DeepseekV41Cuda::load_with_comm(
            &dev,
            &module,
            &args.model,
            cfg,
            &weights,
            &tokenizer,
            context,
            Arc::clone(&comm),
            EngramOpts::default(),
        )
        .map_err(|e| text(&e))?
    };
    comm.barrier().map_err(|e| text(&e))?;
    eprintln!(
        "rank {}/{}: DeepSeek-V4.1 ready on GB10 after {:.1} s ({comm_desc})",
        args.rank,
        args.world_size,
        started.elapsed().as_secs_f64()
    );

    if args.rank > 0 {
        // Worker rank loop: follow rank 0's lockstep commands until shutdown.
        let mut cmd = [0u32; CMD_LEN];
        loop {
            comm.broadcast_u32(0, &mut cmd).map_err(|e| text(&e))?;
            match cmd[0] {
                OP_STEP => {
                    let _ = model.step_token(cmd[1]).map_err(|e| text(&e))?;
                }
                OP_PREFILL => {
                    let count = (cmd[1] >> 1) as usize;
                    let compute_logits = (cmd[1] & 1) != 0;
                    if count <= CMD_INLINE_TOKS {
                        let _ = model.prefill_tokens(&cmd[2..2 + count], compute_logits).map_err(|e| text(&e))?;
                    } else {
                        let mut buf = vec![0u32; count];
                        comm.broadcast_u32(0, &mut buf).map_err(|e| text(&e))?;
                        let _ = model.prefill_tokens(&buf, compute_logits).map_err(|e| text(&e))?;
                    }
                }
                OP_DSPARK_DRAFT => {
                    let _ = model.dspark_draft(cmd[1], cmd[2] as usize).map_err(|e| text(&e))?;
                }
                OP_DSPARK_DRAFT_SAMPLED => {
                    let temp = f32::from_bits(cmd[3]);
                    let seed = (cmd[4] as u64) | ((cmd[5] as u64) << 32);
                    let _ = model.dspark_draft_sampled(cmd[1], cmd[2] as usize, temp, seed).map_err(|e| text(&e))?;
                }
                OP_VERIFY => {
                    let count = cmd[1] as usize;
                    if count <= CMD_INLINE_TOKS {
                        let _ = model.verify_tokens(&cmd[2..2 + count]).map_err(|e| text(&e))?;
                    } else {
                        let mut buf = vec![0u32; count];
                        comm.broadcast_u32(0, &mut buf).map_err(|e| text(&e))?;
                        let _ = model.verify_tokens(&buf).map_err(|e| text(&e))?;
                    }
                }
                OP_VERIFY_GREEDY => {
                    let count = cmd[1] as usize;
                    if count <= CMD_INLINE_TOKS {
                        let _ = model.verify_tokens_greedy(&cmd[2..2 + count]).map_err(|e| text(&e))?;
                    } else {
                        let mut buf = vec![0u32; count];
                        comm.broadcast_u32(0, &mut buf).map_err(|e| text(&e))?;
                        let _ = model.verify_tokens_greedy(&buf).map_err(|e| text(&e))?;
                    }
                }
                OP_VERIFY_SAMPLED => {
                    let count = cmd[1] as usize;
                    let temp = f32::from_bits(cmd[2]);
                    let seed = (cmd[3] as u64) | ((cmd[4] as u64) << 32);
                    let inline_cap = CMD_LEN - 5;
                    if count <= inline_cap {
                        let _ = model.verify_tokens_sampled(&cmd[5..5 + count], temp, seed).map_err(|e| text(&e))?;
                    } else {
                        let mut buf = vec![0u32; count];
                        comm.broadcast_u32(0, &mut buf).map_err(|e| text(&e))?;
                        let _ = model.verify_tokens_sampled(&buf, temp, seed).map_err(|e| text(&e))?;
                    }
                }
                OP_COMMIT => {
                    model.commit_verified(cmd[1] as usize).map_err(|e| text(&e))?;
                }
                OP_PREFILL_IMAGE => {
                    let count = (cmd[1] >> 1) as usize;
                    let compute_logits = (cmd[1] & 1) != 0;
                    let mut bits = vec![0u32; count];
                    comm.broadcast_u32(0, &mut bits).map_err(|e| text(&e))?;
                    let embeds: Vec<f32> = bits.into_iter().map(f32::from_bits).collect();
                    let _ = model.prefill_image_embeddings(&embeds, compute_logits).map_err(|e| text(&e))?;
                }
                OP_RESET => model.reset(),
                OP_SHUTDOWN => break,
                other => return Err(format!("rank {}: unknown coordinator opcode {other}", args.rank)),
            }
        }
        return Ok(());
    }

    let mut options = args.options.clone();
    if !args.prompt_batch_given {
        // Matches `MAX_PREFILL_BATCH` in `deepseek_v41.rs` so long prompts use full 2048-token TC prefill batches.
        options.prompt_batch = 2048;
    }
    let dspark_block = model.dspark_block_size();
    if !args.head || dspark_block == 0 {
        options.guesses = 0;
    } else if !args.guesses_given {
        options.guesses = dspark_block;
    } else {
        options.guesses = options.guesses.min(dspark_block);
    }
    if args.world_size > 1 {
        // Live prefix reuse remains active; host LRU snapshots stay disabled across multi-node ranks.
        options.cache_bytes = 0;
    }
    let summary = if options.guesses > 0 {
        format!("context {context} tokens, {} DSpark guesses per sweep, {comm_desc}", options.guesses)
    } else {
        format!("context {context} tokens, {comm_desc}")
    };
    let coordinated = CoordinatedDeepseekV41 { inner: model, comm: Arc::clone(&comm) };
    let mut engine = DeepseekV41Engine::new(coordinated, &tokenizer, eos, options);
    let result = cli::serve_engine(&mut engine, &args, &summary);
    if args.world_size > 1 {
        let mut cmd = [0u32; CMD_LEN];
        cmd[0] = OP_SHUTDOWN;
        let _ = comm.broadcast_u32(0, &mut cmd);
    }
    result
}

fn run(args: &[String]) -> Result<(), String> {
    match args.first().map(String::as_str) {
        Some("--help" | "-h") => {
            println!("usage: dluth-cuda {}", cli::USAGE);
            return Ok(());
        }
        Some("--version" | "-V") => {
            println!("{}", cli::version_line("dluth-cuda"));
            return Ok(());
        }
        Some("serve") => {}
        _ => return Err(format!("usage: dluth-cuda {}", cli::USAGE)),
    }
    let mut args = cli::parse(&args[1..])?;
    cli::apply_multinode_env(&mut args, |k| std::env::var(k).ok())?;
    let text = |e: &dyn std::fmt::Display| e.to_string();
    match model_kind(&args.model).map_err(|e| text(&e))? {
        ModelKind::Inkling2Loop => serve_inkling(args),
        ModelKind::Qwen4Moe => serve_qwen4(args),
        ModelKind::Qwen3 => Err("serve takes an Inkling 2, Qwen4 or DeepSeek-V4.1 model".into()),
        ModelKind::DeepseekV41 => serve_deepseek_v41(args),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            // One line whatever the message quotes.
            let line: String = message.chars().map(|c| if c.is_control() { ' ' } else { c }).collect();
            eprintln!("dluth-cuda: {line}");
            ExitCode::from(1)
        }
    }
}
