//! Runs or serves a model from an AMD HIP device (Strix Halo / `gfx1151`).
//!
//!     dluth-hip serve --model <directory> [--listen <address:port>] [--context <tokens>] ...
//!     dluth-hip generate --model <directory> --prompt "..." [--effort low|high|max] [--max-new N] [--max-seq N]

use dluth_hip::{HipDevice, HipNemoChonk, HipNemoChonkOps, HipNemoChonkVision, Module, NemoChonkLinearQuant};
use dluth_model::inkling::prompt::{ContentPart, Message, Role};
use dluth_model::inkling::{model_kind, ModelKind};
use dluth_model::nemochonk::{
    self, NemoChonkEffort, NemoChonkOps, NemoChonkVisionEncoder, SpecialTokenPolicy, TekkenTokenizer,
    DEFAULT_MAX_IMAGE_PIXELS,
};
use dluth_model::weights::Weights;
use dluth_serve::cli;
use dluth_serve::engine::NemoChonkEngine;
use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

fn serve_nemochonk(mut args: cli::ServeArgs) -> Result<(), String> {
    if args.max_batch_given && args.max_batch > 1 {
        return Err("--max-batch > 1 is not yet supported for NemoChonk models".into());
    }
    if args.world_size > 1 {
        return Err("--world-size > 1 is not supported on HIP".into());
    }
    let text = |e: &dyn std::fmt::Display| e.to_string();
    let cfg = nemochonk::load_config(&args.model).map_err(|e| text(&e))?;
    let context =
        if args.context_given { args.context } else { cfg.max_position_embeddings.min(cli::NEMOCHONK_DEFAULT_CONTEXT) };
    if !args.prompt_batch_given {
        args.options.prompt_batch = 4096;
    }
    let mtp_present = cfg.mtp.is_some();
    if !args.head {
        args.options.guesses = 0;
    } else if !args.guesses_given {
        args.options.guesses = if mtp_present { 5 } else { 0 };
    }
    let weights = Weights::open_dir(&args.model).map_err(|e| text(&e))?;
    let tokenizer = TekkenTokenizer::from_dir(&args.model).map_err(|e| text(&e))?;
    let dev = HipDevice::open(0).map_err(|e| text(&e))?;
    let module = Module::load_embedded(&dev).map_err(|e| text(&e))?;

    let t0 = Instant::now();
    let vision = if cfg.vision.is_some() {
        Some(HipNemoChonkVision::load(&dev, &module, &cfg, &weights).map_err(|e| text(&e))?)
    } else {
        if args.max_image_pixels_given {
            return Err("this NemoChonk model has no vision encoder".into());
        }
        None
    };
    let linear_quant = match args.linear_quant {
        cli::LinearQuantKind::Bf16 => NemoChonkLinearQuant::Bf16,
        cli::LinearQuantKind::Q8 => NemoChonkLinearQuant::Q8,
    };
    let ops =
        HipNemoChonkOps::load_with_quant(&dev, &module, cfg, &weights, context, linear_quant).map_err(|e| text(&e))?;
    eprintln!("dluth-hip: loaded NemoChonk onto {} in {:.2}s", dev.gcn_arch(), t0.elapsed().as_secs_f64());

    let max_spec = ops.max_verify_guesses();
    let model = HipNemoChonk::from_ops(ops);
    let mut engine = NemoChonkEngine::new(model, &tokenizer, args.options.clone()).map_err(|e| text(&e))?;
    let quant_label = match linear_quant {
        NemoChonkLinearQuant::Bf16 => "bf16",
        NemoChonkLinearQuant::Q8 => "q8",
    };
    let mut summary = format!(
        "{} context {context} tokens, linear {quant_label}, {} adaptive MTP guesses (+{} n-gram suffix), prompt batch {}, prefix cache {} MiB",
        dev.gcn_arch(),
        args.options.guesses.min(max_spec),
        if args.options.guesses > 0 { max_spec } else { 0 },
        args.options.prompt_batch,
        args.options.cache_bytes / (1024 * 1024),
    );
    if let Some(vis) = vision {
        engine = engine.with_vision(Box::new(vis), args.max_image_pixels);
        summary.push_str(", vision");
    }
    cli::serve_engine(&mut engine, &args, &summary)
}

fn generate_cmd(args: &[String]) -> Result<(), String> {
    let mut model_dir: Option<PathBuf> = None;
    let mut prompt: Option<String> = None;
    let mut effort_str = String::from("high");
    let mut max_new = 64usize;
    let mut max_seq: Option<usize> = None;
    let mut guesses: Option<usize> = None;
    let mut linear_quant = NemoChonkLinearQuant::Bf16;
    let mut images: Vec<PathBuf> = Vec::new();
    let mut max_image_pixels: Option<usize> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                model_dir = Some(PathBuf::from(args.get(i).ok_or("--model needs a directory")?));
            }
            "--prompt" => {
                i += 1;
                prompt = Some(args.get(i).ok_or("--prompt needs a string")?.clone());
            }
            "--effort" => {
                i += 1;
                effort_str = args.get(i).ok_or("--effort needs low, high, or max")?.clone();
            }
            "--max-new" => {
                i += 1;
                max_new = args
                    .get(i)
                    .ok_or("--max-new needs a number")?
                    .parse()
                    .map_err(|_| "--max-new must be a positive integer")?;
            }
            "--max-seq" => {
                i += 1;
                max_seq = Some(
                    args.get(i)
                        .ok_or("--max-seq needs a number")?
                        .parse()
                        .map_err(|_| "--max-seq must be a positive integer")?,
                );
            }
            "--guesses" => {
                i += 1;
                guesses = Some(
                    args.get(i)
                        .ok_or("--guesses needs a number")?
                        .parse()
                        .map_err(|_| "--guesses must be a non-negative integer")?,
                );
            }
            "--linear-quant" => {
                i += 1;
                let v = args.get(i).ok_or("--linear-quant needs bf16 or q8")?;
                linear_quant = match v.as_str() {
                    "bf16" => NemoChonkLinearQuant::Bf16,
                    "q8" => NemoChonkLinearQuant::Q8,
                    other => return Err(format!("--linear-quant {other}: bf16 or q8 is needed")),
                };
            }
            "--image" => {
                i += 1;
                images.push(PathBuf::from(args.get(i).ok_or("--image needs a file path")?));
            }
            "--max-image-pixels" => {
                i += 1;
                max_image_pixels = Some(
                    args.get(i)
                        .ok_or("--max-image-pixels needs a number")?
                        .parse()
                        .map_err(|_| "--max-image-pixels must be a positive integer")?,
                );
            }
            other => return Err(format!("unknown flag {other:?}")),
        }
        i += 1;
    }
    let model_dir = model_dir.ok_or("--model is required")?;
    let prompt = prompt.ok_or("--prompt is required")?;
    if images.is_empty() && max_image_pixels.is_some() {
        return Err("--max-image-pixels requires --image".into());
    }
    let text = |e: &dyn std::fmt::Display| e.to_string();

    if model_kind(&model_dir).map_err(|e| text(&e))? != ModelKind::NemoChonk {
        return Err("dluth-hip generate currently supports NemoChonk checkpoints".into());
    }
    let effort = NemoChonkEffort::parse(&effort_str).map_err(|e| text(&e))?;
    let cfg = nemochonk::load_config(&model_dir).map_err(|e| text(&e))?;
    let max_seq = max_seq.unwrap_or_else(|| cfg.max_position_embeddings.min(4096));
    let guesses = guesses.unwrap_or_else(|| cfg.mtp.map_or(0, |m| m.depth));
    let weights = Weights::open_dir(&model_dir).map_err(|e| text(&e))?;
    let tok = TekkenTokenizer::from_dir(&model_dir).map_err(|e| text(&e))?;
    let eos = tok.eos_id().map_err(|e| text(&e))?;

    let dev = HipDevice::open(0).map_err(|e| text(&e))?;
    let module = Module::load_embedded(&dev).map_err(|e| text(&e))?;
    let t_load = Instant::now();
    let (prompt_ids, img_embeds): (Vec<u32>, Option<(u32, Vec<f32>)>) = if images.is_empty() {
        (nemochonk::encode_single_turn(&tok, &prompt, effort).map_err(|e| text(&e))?, None)
    } else {
        let vcfg = cfg.vision.ok_or("this NemoChonk model has no vision encoder")?;
        let vision = HipNemoChonkVision::load(&dev, &module, &cfg, &weights).map_err(|e| text(&e))?;
        let max_px = max_image_pixels.unwrap_or(DEFAULT_MAX_IMAGE_PIXELS);
        let mut parts = Vec::with_capacity(images.len() + 1);
        let mut dims = Vec::with_capacity(images.len());
        let mut all_embeds = Vec::new();
        for path in &images {
            let prep = nemochonk::preprocess_image_file(path, &vcfg, max_px).map_err(|e| text(&e))?;
            let embeds = vision.encode(&prep.patches, prep.grid_h, prep.grid_w).map_err(|e| text(&e))?;
            dims.push((prep.merged_h, prep.merged_w));
            all_embeds.extend_from_slice(&embeds);
            parts.push(ContentPart::Image { bytes: Vec::new(), sha256: [0; 32] });
        }
        if !prompt.is_empty() {
            parts.push(ContentPart::Text(prompt.clone()));
        }
        let msgs = [Message::with_parts(Role::User, parts)];
        let mut idx = 0usize;
        let ids = nemochonk::encode_chat_multimodal(&tok, Some(&vcfg), &msgs, &[], Some(effort), |_, _| {
            let d = dims[idx];
            idx += 1;
            Ok(d)
        })
        .map_err(|e| text(&e))?;
        (ids, Some((vcfg.image_token_id, all_embeds)))
    };
    let ops =
        HipNemoChonkOps::load_with_quant(&dev, &module, cfg, &weights, max_seq, linear_quant).map_err(|e| text(&e))?;
    let mut model = HipNemoChonk::from_ops(ops);
    let load_s = t_load.elapsed().as_secs_f64();

    let started = Instant::now();
    let mut decode_start = started;
    let mut ttft = 0.0f64;
    let mut stdout = std::io::stdout();
    let mut out_ids = Vec::new();
    let mut shown = String::new();
    let img_arg = img_embeds.as_ref().map(|(id, emb)| (*id, emb.as_slice()));
    let stats = model
        .ops_mut()
        .generate_greedy_speculative_mixed(&prompt_ids, img_arg, max_new, eos, guesses, &mut |tid| {
            if out_ids.is_empty() && ttft == 0.0 {
                ttft = started.elapsed().as_secs_f64();
                decode_start = Instant::now();
            }
            if tid == eos {
                return;
            }
            out_ids.push(tid);
            let decoded = tok.decode(&out_ids, SpecialTokenPolicy::Keep).unwrap_or_default();
            if !decoded.ends_with('\u{FFFD}') && decoded.len() > shown.len() && decoded.starts_with(&shown) {
                let _ = write!(stdout, "{}", &decoded[shown.len()..]);
                let _ = stdout.flush();
                shown = decoded;
            }
        })
        .map_err(|e| text(&e))?;
    let decode_s = decode_start.elapsed().as_secs_f64();
    let decoded = tok.decode(&out_ids, SpecialTokenPolicy::Keep).unwrap_or_default();
    if decoded.len() > shown.len() && decoded.starts_with(&shown) {
        let _ = write!(stdout, "{}", &decoded[shown.len()..]);
    }
    let _ = writeln!(stdout);
    let _ = stdout.flush();

    let decode_toks = stats.produced.saturating_sub(1);
    let decode_rate = if decode_toks > 0 && decode_s > 0.0 { decode_toks as f64 / decode_s } else { 0.0 };
    eprintln!(
        "device: {}, load: {:.2}s, prompt: {} tokens, generated: {} tokens, sweeps: {}, accepted: {}/{}, ttft: {:.2}s, decode: {:.2} tok/s",
        dev.gcn_arch(),
        load_s,
        prompt_ids.len(),
        stats.produced,
        stats.sweeps,
        stats.accepted,
        stats.drafted,
        ttft,
        decode_rate
    );
    Ok(())
}

fn run(args: &[String]) -> Result<(), String> {
    match args.first().map(String::as_str) {
        Some("--help" | "-h") => {
            println!("usage: dluth-hip {}\n       dluth-hip generate --model <dir> --prompt \"...\" [--effort low|high|max] [--max-new N] [--max-seq N]", cli::USAGE);
            return Ok(());
        }
        Some("--version" | "-V") => {
            println!("{}", cli::version_line("dluth-hip"));
            return Ok(());
        }
        Some("generate") => return generate_cmd(&args[1..]),
        Some("serve") => {}
        _ => return Err(format!("usage: dluth-hip {}", cli::USAGE)),
    }
    let args = cli::parse(&args[1..])?;
    let text = |e: &dyn std::fmt::Display| e.to_string();
    match model_kind(&args.model).map_err(|e| text(&e))? {
        ModelKind::NemoChonk => serve_nemochonk(args),
        other => Err(format!("dluth-hip serve does not support {other:?} yet; supported is NemoChonk")),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            let line: String = message.chars().map(|c| if c.is_control() { ' ' } else { c }).collect();
            eprintln!("dluth-hip: {line}");
            ExitCode::from(1)
        }
    }
}
