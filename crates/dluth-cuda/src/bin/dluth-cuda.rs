//! Serves an Inkling 2 or Qwen4 model from a CUDA device in the chat-completions format.
//!
//!     dluth-cuda serve --model <directory> [--listen <address:port>] [--context <tokens>] ...
//!
//! The arguments are those of `dluth serve`. Before it listens, the program runs one token
//! through the model, which copies every layer's weights to the device, so that the first
//! request does not pay for that.

use dluth_cuda::deepseek_v41::{estimate_device_bytes as estimate_deepseek_bytes, DeepseekV41Cuda};
use dluth_cuda::deepseek_v41_vision::DeepseekV41VisionCuda;
use dluth_cuda::dflash2::CudaDFlash2Drafter;
use dluth_cuda::draft_head::CudaDraftHead;
use dluth_cuda::muse_glimmer::CudaMuseGlimmerOps;
use dluth_cuda::muse_glimmer_vision::CudaMuseGlimmerVision;
use dluth_cuda::ops::CudaOps;
use dluth_cuda::qwen4::{estimate_device_bytes, CudaQwen4Ops};
use dluth_cuda::rdma::{RdmaComm, RdmaConfig};
use dluth_cuda::vision::CudaQwen4Vision;
use dluth_cuda::wide::{WideOps, WideVec, MAX_SWEEP};
use dluth_cuda::{CudaDevice, Module};
use dluth_model::comm::{Comm, SingleRankComm, TcpComm};
use dluth_model::deepseek_v41::{
    self, run_deepseek_v41_worker, shutdown_deepseek_v41_workers, CoordinatedDeepseekV41, DeepseekV41Model, EngramOpts,
};
use dluth_model::inkling::mtp::load_mtp_config;
use dluth_model::inkling::{load_config, model_kind, Drafter, Inkling, ModelKind};
use dluth_model::muse_glimmer::{self, MuseGlimmer};
use dluth_model::qwen4::{self, Qwen4};
use dluth_model::tokenizer::Tokenizer;
use dluth_model::weights::Weights;
use dluth_serve::cli;
use dluth_serve::engine::{DeepseekV41Engine, MuseGlimmerEngine, Qwen4Engine};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

fn serve_inkling(mut args: cli::ServeArgs) -> Result<(), String> {
    if args.draft.is_some() {
        return Err("--draft is only supported with Qwen4 and Muse-Glimmer models".into());
    }
    if args.kv_cache_given {
        return Err("--kv-cache is only supported with Muse-Glimmer models".into());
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
    if args.kv_cache_given {
        return Err("--kv-cache is only supported with Muse-Glimmer models".into());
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
    if args.kv_cache_given {
        return Err("--kv-cache is only supported with Muse-Glimmer models".into());
    }
    if args.max_video_frames_given {
        return Err("--max-video-frames is only supported with Qwen4 vision models".into());
    }
    if args.max_batch > 1 {
        return Err("--max-batch > 1 is not yet supported for DeepSeek-V4.1 models".into());
    }
    let text = |e: &dyn std::fmt::Display| e.to_string();
    let cfg = deepseek_v41::load_config(&args.model).map_err(|e| text(&e))?;
    if cfg.vision.is_none() && args.max_image_pixels_given {
        return Err("--max-image-pixels requires a vision-capable model".into());
    }
    let vision_plan = if args.rank == 0 {
        if let Some(vis_cfg) = cfg.vision {
            let effective_cfg = vis_cfg.with_max_pixels(args.max_image_pixels).map_err(|e| text(&e))?;
            let image_token_id =
                cfg.image_token_id.ok_or_else(|| "config.json has vision_config but no image_token_id".to_string())?;
            Some((image_token_id, effective_cfg))
        } else {
            None
        }
    } else {
        None
    };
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
    // Vision encoder weights (~0.91 GiB BF16) are loaded on rank 0 only; worker ranks receive
    // encoded image embeddings from rank 0 over `comm`.
    let (mut model, vision) = {
        let weights = Weights::open_dir(&args.model).map_err(|e| text(&e))?;
        let vision = match vision_plan {
            Some((image_token_id, effective_cfg)) => {
                let enc = DeepseekV41VisionCuda::load(&dev, &module, &cfg, &weights).map_err(|e| text(&e))?;
                eprintln!(
                    "rank 0/{}: loaded DeepSeek-V4.1 vision encoder ({:.2} GiB on device)",
                    args.world_size,
                    enc.weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0)
                );
                Some((enc, image_token_id, effective_cfg))
            }
            None => None,
        };
        let model = DeepseekV41Cuda::load_with_comm(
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
        .map_err(|e| text(&e))?;
        (model, vision)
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
        let _ = run_deepseek_v41_worker(&mut model, comm.as_ref()).map_err(|e| text(&e))?;
        return Ok(());
    }

    let mut options = args.options.clone();
    if !args.prompt_batch_given {
        // Matches `MAX_PREFILL_BATCH` in `deepseek_v41.rs` so long prompts use full 4096-token TC prefill batches.
        options.prompt_batch = 4096;
    }
    let dspark_block = model.dspark_block_size();
    if !args.head || dspark_block == 0 {
        options.guesses = 0;
    } else if !args.guesses_given {
        options.guesses = dspark_block;
    } else {
        options.guesses = options.guesses.min(dspark_block);
    }
    let has_vision = vision.is_some();
    let mut summary = if options.guesses > 0 {
        format!("context {context} tokens, {} DSpark guesses per sweep, {comm_desc}", options.guesses)
    } else {
        format!("context {context} tokens, {comm_desc}")
    };
    if has_vision {
        summary.push_str(", vision enabled");
    }
    let coordinated = CoordinatedDeepseekV41::new(model, Arc::clone(&comm));
    let mut engine = DeepseekV41Engine::new(coordinated, &tokenizer, eos, options);
    if let Some((enc, image_token_id, effective_cfg)) = vision {
        engine = engine.with_vision(Box::new(enc), image_token_id, effective_cfg);
    }
    let result = cli::serve_engine(&mut engine, &args, &summary);
    shutdown_deepseek_v41_workers(comm.as_ref());
    result
}

fn serve_muse_glimmer(mut args: cli::ServeArgs) -> Result<(), String> {
    if args.max_batch_given && args.max_batch > 1 {
        return Err("--max-batch > 1 is not yet supported for Muse-Glimmer models".into());
    }
    if args.world_size > 1 {
        return Err("--world-size > 1 is only supported with DeepSeek-V4.1 models".into());
    }
    let text = |e: &dyn std::fmt::Display| e.to_string();
    let cfg = muse_glimmer::load_config(&args.model).map_err(|e| text(&e))?;
    let context = if args.context_given {
        args.context
    } else {
        cfg.max_position_embeddings.min(cli::MUSE_GLIMMER_DEFAULT_CONTEXT)
    };
    if context == 0 || context > cfg.max_position_embeddings {
        return Err(format!("--context {context} must be between 1 and {}", cfg.max_position_embeddings));
    }
    if !args.prompt_batch_given {
        args.options.prompt_batch = 1024;
    }
    if let Ok(Some(gen_defaults)) = qwen4::config::load_generation_defaults(&args.model) {
        if !args.temperature_given {
            if let Some(t) = gen_defaults.temperature {
                args.options.temperature = t;
            }
        }
        if !args.top_p_given {
            if let Some(p) = gen_defaults.top_p {
                args.options.top_p = p;
            }
        }
        if !args.top_k_given {
            if let Some(k) = gen_defaults.top_k {
                args.options.top_k = k;
            }
        }
    }

    let draft_loaded = match args.draft.as_ref() {
        Some(dir) => {
            let dcfg = muse_glimmer::load_dflash2_config(dir, &cfg).map_err(|e| text(&e))?;
            let dw = Weights::open_dir(dir).map_err(|e| text(&e))?;
            if !args.guesses_given {
                args.options.guesses = dcfg.max_proposals();
                args.options.adaptive_guesses = dcfg.max_proposals() >= 15;
            } else {
                args.options.guesses = args.options.guesses.min(dcfg.max_proposals());
                args.options.adaptive_guesses = false;
            }
            Some((dcfg, dw))
        }
        None => {
            args.options.guesses = 0;
            args.options.adaptive_guesses = false;
            None
        }
    };

    let weights = Weights::open_dir(&args.model).map_err(|e| text(&e))?;
    let tokenizer = Tokenizer::from_dir(&args.model).map_err(|e| text(&e))?;
    let dev = CudaDevice::open(0).map_err(|e| text(&e))?;
    let module = Module::load_embedded(&dev).map_err(|e| text(&e))?;

    let kv_mode = match args.kv_cache {
        cli::KvCacheKind::Bf16 => muse_glimmer::MuseGlimmerKvMode::Bf16,
        cli::KvCacheKind::Fp4 => muse_glimmer::MuseGlimmerKvMode::Nvfp4Global,
    };
    let started = Instant::now();
    let mut ops = CudaMuseGlimmerOps::with_kv_mode(&dev, &module, cfg.clone(), &weights, context, kv_mode)
        .map_err(|e| text(&e))?;
    let has_draft = draft_loaded.is_some();
    if let Some((dcfg, dw)) = draft_loaded {
        ops.attach_dflash2(&module, dcfg, &dw).map_err(|e| text(&e))?;
    }
    let vision = if let Some(vis_cfg) = cfg.vision.as_ref() {
        let (mut img_cfg, mut vid_cfg) =
            muse_glimmer::load_processor_configs(&args.model, vis_cfg).map_err(|e| text(&e))?;
        if args.max_image_pixels_given {
            img_cfg = img_cfg.with_max_pixels(args.max_image_pixels).map_err(|e| text(&e))?;
            vid_cfg = vid_cfg.with_max_pixels(args.max_image_pixels).map_err(|e| text(&e))?;
        }
        if args.max_video_frames_given {
            vid_cfg = vid_cfg.with_max_frames(args.max_video_frames).map_err(|e| text(&e))?;
        }
        let vtoks = muse_glimmer::MuseGlimmerVisionTokens::resolve(&cfg, &tokenizer).map_err(|e| text(&e))?;
        let enc = CudaMuseGlimmerVision::load(&dev, &module, &cfg, &weights).map_err(|e| text(&e))?;
        Some((enc, vtoks, img_cfg, vid_cfg))
    } else {
        if args.max_image_pixels_given || args.max_video_frames_given {
            return Err("this Muse-Glimmer model has no vision encoder".into());
        }
        None
    };
    let total_bytes = ops.weight_bytes() + vision.as_ref().map_or(0, |(v, _, _, _)| v.weight_bytes());
    eprintln!(
        "{:.1} GB of weights and KV cache on the device after {:.0} s",
        total_bytes as f64 / 1e9,
        started.elapsed().as_secs_f64()
    );
    let model = MuseGlimmer::from_ops(ops);
    let mut engine = MuseGlimmerEngine::new(model, &tokenizer, args.options.clone());
    let mut summary = if has_draft && args.options.guesses > 0 {
        if args.options.adaptive_guesses && args.options.guesses >= 15 {
            format!("context {context} tokens, 7..={} adaptive guesses per sweep from DFlash-2", args.options.guesses)
        } else {
            let noun = if args.options.guesses == 1 { "guess" } else { "guesses" };
            format!("context {context} tokens, {} {noun} per sweep from DFlash-2", args.options.guesses)
        }
    } else {
        format!("context {context} tokens")
    };
    if kv_mode == muse_glimmer::MuseGlimmerKvMode::Nvfp4Global {
        summary.push_str(", NVFP4 global KV");
    }
    if let Some((enc, vtoks, img_cfg, vid_cfg)) = vision {
        engine = engine.with_vision(Box::new(enc), vtoks, img_cfg, vid_cfg);
        summary.push_str(", vision");
    }
    cli::serve_engine(&mut engine, &args, &summary)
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
        ModelKind::MuseGlimmer => serve_muse_glimmer(args),
        ModelKind::NemoChonk => Err("serve does not support NemoChonk on CUDA yet".into()),
        ModelKind::Ling3 => Err("serve does not support Ling-3.3 on CUDA yet".into()),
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
