//! The `dluth` command-line program.

use dluth_model::config::load_config;
use dluth_model::deepseek_v41::{self, DeepseekV41Cpu, DeepseekV41Effort, DeepseekV41Model, DeepseekV41Vision};
use dluth_model::inkling::prompt::{single_turn, Effort};
use dluth_model::inkling::prompt::{ContentPart, Message, Role};
use dluth_model::inkling::{self, InklingCpu, ModelKind};
use dluth_model::muse_glimmer::{
    self, CpuMuseGlimmerVision, MuseGlimmerCpu, MuseGlimmerEffort, MuseGlimmerVideoPromptLayout,
    MuseGlimmerVisionEncoder, MuseGlimmerVisionTokens,
};
use dluth_model::nemochonk::{
    self, CpuNemoChonkVision, NemoChonkCpu, NemoChonkEffort, NemoChonkVisionEncoder, SpecialTokenPolicy,
    TekkenTokenizer, DEFAULT_MAX_IMAGE_PIXELS,
};
use dluth_model::qwen3::Qwen3Cpu;
use dluth_model::qwen4::prompt::Qwen4Effort;
use dluth_model::qwen4::{self, Qwen4Cpu};
use dluth_model::tokenizer::{qwen3_chat_prompt, Tokenizer};
use dluth_model::weights::Weights;
use dluth_model::ModelError;
use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

const USAGE: &str = "usage: dluth generate --model <dir> --prompt <text> [--image <path>]... [--video <path>]... [--max-image-pixels <n>] [--max-video-frames <n>] [--max-new <n>] [--max-seq <n>] [--effort <level>]\n       dluth serve --model <dir> [--listen <address:port>] [--context <tokens>] (see the README for the rest)\n       dluth measure --url <http://host:port> --model <name> --prompt <text> (times any chat-completions server)";

/// Why a run ended without doing its job. The two kinds map to different exit statuses.
enum Failure {
    /// The request was turned down before any generation: bad arguments, a model that
    /// cannot be loaded, or a request that does not fit. Exit status 2.
    Refused(String),
    /// Something went wrong while generating. Exit status 1.
    Failed(String),
}

struct GenerateArgs {
    model: PathBuf,
    prompt: String,
    max_new: usize,
    max_seq: usize,
    /// Reasoning effort, for models that take one.
    effort: Option<String>,
    /// Optional image files to attach to a Qwen4 multimodal prompt.
    images: Vec<PathBuf>,
    /// Optional video files or frame directories to attach to a Qwen4 multimodal prompt.
    videos: Vec<PathBuf>,
    /// Optional upper bound on resized pixels per image.
    max_image_pixels: Option<usize>,
    /// Optional upper bound on sampled frames per video.
    max_video_frames: Option<usize>,
}

/// What the program needs from a model, whichever one it is.
trait Generator {
    fn generate(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        eos: u32,
        on_token: &mut dyn FnMut(u32),
    ) -> Result<Vec<u32>, ModelError>;
}

impl Generator for Qwen3Cpu<'_> {
    fn generate(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        eos: u32,
        on_token: &mut dyn FnMut(u32),
    ) -> Result<Vec<u32>, ModelError> {
        self.generate_greedy_with(prompt, max_new, eos, on_token)
    }
}

impl Generator for InklingCpu<'_> {
    fn generate(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        eos: u32,
        on_token: &mut dyn FnMut(u32),
    ) -> Result<Vec<u32>, ModelError> {
        self.generate_greedy_with(prompt, max_new, eos, on_token)
    }
}

impl Generator for Qwen4Cpu<'_> {
    fn generate(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        eos: u32,
        on_token: &mut dyn FnMut(u32),
    ) -> Result<Vec<u32>, ModelError> {
        self.generate_greedy_with(prompt, max_new, eos, on_token)
    }
}

impl Generator for DeepseekV41Cpu<'_> {
    fn generate(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        eos: u32,
        on_token: &mut dyn FnMut(u32),
    ) -> Result<Vec<u32>, ModelError> {
        self.generate(prompt, max_new, eos, &mut |t| on_token(t))
    }
}

impl Generator for MuseGlimmerCpu<'_> {
    fn generate(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        eos: u32,
        on_token: &mut dyn FnMut(u32),
    ) -> Result<Vec<u32>, ModelError> {
        let mut stops = self.cfg().eos_token_ids.clone();
        if !stops.contains(&eos) {
            stops.push(eos);
        }
        self.generate_greedy_with(prompt, max_new, &stops, on_token)
    }
}

struct MuseGlimmerMultimodal<'w> {
    model: MuseGlimmerCpu<'w>,
    spans: Vec<(usize, usize, u32, Vec<f32>)>,
}

impl Generator for MuseGlimmerMultimodal<'_> {
    fn generate(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        eos: u32,
        on_token: &mut dyn FnMut(u32),
    ) -> Result<Vec<u32>, ModelError> {
        if prompt.is_empty() {
            return Err(ModelError::Capacity("prompt must not be empty".into()));
        }
        if prompt.len() + max_new > self.model.max_seq() {
            return Err(ModelError::Capacity(format!(
                "prompt ({}) + max_new ({max_new}) exceeds max_seq ({})",
                prompt.len(),
                self.model.max_seq()
            )));
        }
        self.model.reset();
        let d = self.model.cfg().hidden_size;
        let mut first_logits = None;
        let mut pos = 0usize;
        for (start, end, placeholder, embeds) in &self.spans {
            if pos < *start {
                self.model.prefill_no_logits(&prompt[pos..*start])?;
                pos = *start;
            }
            let mut emb_cursor = 0usize;
            while pos < *end {
                if prompt[pos] == *placeholder {
                    let r0 = pos;
                    while pos < *end && prompt[pos] == *placeholder {
                        pos += 1;
                    }
                    let rlen = pos - r0;
                    let slice = &embeds[emb_cursor * d..(emb_cursor + rlen) * d];
                    emb_cursor += rlen;
                    if pos == prompt.len() {
                        first_logits = Some(self.model.step_embeds_batch(slice)?);
                    } else {
                        self.model.prefill_embeds_no_logits(slice)?;
                    }
                } else {
                    let r0 = pos;
                    while pos < *end && prompt[pos] != *placeholder {
                        pos += 1;
                    }
                    if pos == prompt.len() {
                        first_logits = Some(self.model.step_batch(&prompt[r0..pos])?);
                    } else {
                        self.model.prefill_no_logits(&prompt[r0..pos])?;
                    }
                }
            }
        }
        if pos < prompt.len() {
            first_logits = Some(self.model.step_batch(&prompt[pos..])?);
        }
        let mut stops = self.model.cfg().eos_token_ids.clone();
        if !stops.contains(&eos) {
            stops.push(eos);
        }
        let mut out = Vec::with_capacity(max_new);
        let logits = first_logits.expect("non-empty prompt produces logits");
        let mut next =
            logits.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).map(|(i, _)| i as u32).unwrap_or(eos);
        for step_idx in 0..max_new {
            out.push(next);
            on_token(next);
            if stops.contains(&next) || step_idx + 1 == max_new {
                break;
            }
            next = self.model.step_argmax(next)?;
        }
        Ok(out)
    }
}

struct DeepseekV41Multimodal<'w> {
    model: DeepseekV41Cpu<'w>,
    image_spans: Vec<(usize, usize, Vec<f32>)>,
}

impl Generator for DeepseekV41Multimodal<'_> {
    fn generate(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        eos: u32,
        on_token: &mut dyn FnMut(u32),
    ) -> Result<Vec<u32>, ModelError> {
        if prompt.is_empty() {
            return Err(ModelError::Capacity("prompt must not be empty".into()));
        }
        if prompt.len() + max_new > self.model.capacity() {
            return Err(ModelError::Capacity(format!(
                "prompt ({}) + max_new ({max_new}) exceeds capacity ({})",
                prompt.len(),
                self.model.capacity()
            )));
        }
        let mut logits = Vec::new();
        let mut pos = 0usize;
        let mut span_idx = 0usize;
        while pos < prompt.len() {
            if let Some((start, end, embeds)) = self.image_spans.get(span_idx) {
                if *start == pos {
                    logits = self.model.prefill_image_embeddings(embeds, *end == prompt.len())?;
                    pos = *end;
                    span_idx += 1;
                    continue;
                }
            }
            let next_start = self.image_spans.get(span_idx).map_or(prompt.len(), |(s, _, _)| *s);
            logits = self.model.prefill_tokens(&prompt[pos..next_start], next_start == prompt.len())?;
            pos = next_start;
        }
        let mut out = Vec::with_capacity(max_new);
        for _ in 0..max_new {
            let next =
                logits.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).map(|(i, _)| i as u32).unwrap_or(eos);
            out.push(next);
            on_token(next);
            if next == eos || out.len() == max_new {
                break;
            }
            logits = self.model.step_token(next)?;
        }
        Ok(out)
    }
}

struct Qwen4Multimodal<'w> {
    model: Qwen4Cpu<'w>,
    image_embeds: Vec<f32>,
    image_grids: Vec<qwen4::GridThw>,
    video_embeds: Vec<f32>,
    video_grids: Vec<qwen4::GridThw>,
}

impl Generator for Qwen4Multimodal<'_> {
    fn generate(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        eos: u32,
        on_token: &mut dyn FnMut(u32),
    ) -> Result<Vec<u32>, ModelError> {
        self.model.generate_greedy_multimodal_with(
            prompt,
            &self.image_embeds,
            &self.image_grids,
            &self.video_embeds,
            &self.video_grids,
            max_new,
            eos,
            on_token,
        )
    }
}

fn parse_generate(args: &[String]) -> Result<GenerateArgs, String> {
    let (mut model, mut prompt, mut max_new, mut max_seq) = (None, None, 64usize, 4096usize);
    let mut effort = None;
    let mut images = Vec::new();
    let mut videos = Vec::new();
    let mut max_image_pixels = None;
    let mut max_video_frames = None;
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        let count =
            |text: &String| text.parse::<usize>().map_err(|_| format!("{flag} needs a whole number, got {text:?}"));
        match flag.as_str() {
            "--model" => model = Some(PathBuf::from(value()?)),
            "--prompt" => prompt = Some(value()?.clone()),
            "--max-new" => max_new = count(value()?)?,
            "--max-seq" => max_seq = count(value()?)?,
            "--effort" => effort = Some(value()?.clone()),
            "--image" => images.push(PathBuf::from(value()?)),
            "--video" => videos.push(PathBuf::from(value()?)),
            "--max-image-pixels" => max_image_pixels = Some(count(value()?)?),
            "--max-video-frames" => max_video_frames = Some(count(value()?)?),
            other => return Err(format!("unknown argument {other}; {USAGE}")),
        }
    }
    Ok(GenerateArgs {
        model: model.ok_or_else(|| format!("--model is required; {USAGE}"))?,
        prompt: prompt.ok_or_else(|| format!("--prompt is required; {USAGE}"))?,
        max_new,
        max_seq,
        effort,
        images,
        videos,
        max_image_pixels,
        max_video_frames,
    })
}

/// A request that does not fit is a refusal; anything else that surfaces mid-run is a failure.
fn classify(e: ModelError) -> Failure {
    match e {
        ModelError::Capacity(_) => Failure::Refused(e.to_string()),
        other => Failure::Failed(other.to_string()),
    }
}

fn generate_nemochonk(args: GenerateArgs) -> Result<(), Failure> {
    let refused = |e: ModelError| Failure::Refused(e.to_string());
    if !args.videos.is_empty() || args.max_video_frames.is_some() {
        return Err(Failure::Refused("--video is not supported for NemoChonk models".into()));
    }
    if args.images.is_empty() && args.max_image_pixels.is_some() {
        return Err(Failure::Refused("--max-image-pixels requires --image".into()));
    }
    let effort = NemoChonkEffort::parse(args.effort.as_deref().unwrap_or("high")).map_err(refused)?;
    let cfg = nemochonk::load_config(&args.model).map_err(refused)?;
    let weights = Weights::open_dir(&args.model).map_err(refused)?;
    let tokenizer = TekkenTokenizer::from_dir(&args.model).map_err(refused)?;
    let eos = tokenizer.eos_id().map_err(refused)?;

    let (prompt_ids, image_embed_pair): (Vec<u32>, Option<(u32, Vec<f32>)>) = if args.images.is_empty() {
        (nemochonk::encode_single_turn(&tokenizer, &args.prompt, effort).map_err(refused)?, None)
    } else {
        let vcfg = cfg.vision.ok_or_else(|| Failure::Refused("this NemoChonk model has no vision encoder".into()))?;
        let vision = CpuNemoChonkVision::load(&cfg, &weights).map_err(refused)?;
        let max_px = args.max_image_pixels.unwrap_or(DEFAULT_MAX_IMAGE_PIXELS);
        let mut parts = Vec::with_capacity(args.images.len() + 1);
        let mut dims = Vec::with_capacity(args.images.len());
        let mut all_embeds = Vec::new();
        for path in &args.images {
            let prep = nemochonk::preprocess_image_file(path, &vcfg, max_px).map_err(refused)?;
            let embeds = vision.encode(&prep.patches, prep.grid_h, prep.grid_w).map_err(refused)?;
            dims.push((prep.merged_h, prep.merged_w));
            all_embeds.extend_from_slice(&embeds);
            parts.push(ContentPart::Image { bytes: Vec::new(), sha256: [0; 32] });
        }
        if !args.prompt.is_empty() {
            parts.push(ContentPart::Text(args.prompt.clone()));
        }
        let msgs = [Message::with_parts(Role::User, parts)];
        let mut idx = 0usize;
        let ids = nemochonk::encode_chat_multimodal(&tokenizer, Some(&vcfg), &msgs, &[], Some(effort), |_, _| {
            let d = dims[idx];
            idx += 1;
            Ok(d)
        })
        .map_err(refused)?;
        (ids, Some((vcfg.image_token_id, all_embeds)))
    };

    let mut model = NemoChonkCpu::new(cfg, &weights, args.max_seq).map_err(refused)?;

    let started = Instant::now();
    let mut first_token_at = None;
    let mut shown = String::new();
    let mut text_ids: Vec<u32> = Vec::new();
    let mut stdout = std::io::stdout();
    let mut emit = |token: u32| {
        first_token_at.get_or_insert_with(Instant::now);
        if token == eos {
            return;
        }
        text_ids.push(token);
        let text = tokenizer.decode(&text_ids, SpecialTokenPolicy::Keep).unwrap_or_default();
        if !text.ends_with('\u{FFFD}') && text.len() > shown.len() && text.starts_with(&shown) {
            let _ = write!(stdout, "{}", &text[shown.len()..]);
            let _ = stdout.flush();
            shown = text;
        }
    };
    let generated = if let Some((img_tok, img_embeds)) = image_embed_pair {
        if prompt_ids.is_empty() {
            return Err(Failure::Refused("prompt must contain at least one token".into()));
        }
        if prompt_ids.len() + args.max_new > args.max_seq {
            return Err(Failure::Refused(format!(
                "prompt ({}) + max_new ({}) exceeds the cache of {}",
                prompt_ids.len(),
                args.max_new,
                args.max_seq
            )));
        }
        let mut produced = 0usize;
        if args.max_new > 0 {
            let mut logits = model.step_mixed_batch(&prompt_ids, img_tok, &img_embeds).map_err(classify)?;
            for _ in 0..args.max_new {
                let next = logits
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                    .map(|(i, _)| i as u32)
                    .unwrap_or(eos);
                emit(next);
                produced += 1;
                if next == eos || produced == args.max_new {
                    break;
                }
                logits = model.step(next).map_err(classify)?;
            }
        }
        produced
    } else {
        model.generate(&prompt_ids, args.max_new, eos, &mut emit).map_err(classify)?
    };
    let elapsed = started.elapsed();
    let text = tokenizer.decode(&text_ids, SpecialTokenPolicy::Keep).unwrap_or_default();
    if text.len() > shown.len() && text.starts_with(&shown) {
        let _ = write!(stdout, "{}", &text[shown.len()..]);
    }
    let _ = writeln!(stdout);
    let _ = stdout.flush();

    let ttft = first_token_at.map(|t| t.duration_since(started).as_secs_f64()).unwrap_or(0.0);
    let decode_secs =
        first_token_at.map(|t| elapsed.saturating_sub(t.duration_since(started)).as_secs_f64()).unwrap_or(0.0);
    let decode_tokens = generated.saturating_sub(1);
    let decode_rate = if decode_tokens > 0 && decode_secs > 0.0 { decode_tokens as f64 / decode_secs } else { 0.0 };
    eprintln!(
        "prompt: {} tokens, generated: {} tokens, ttft: {:.2}s, decode: {:.1} tok/s",
        prompt_ids.len(),
        generated,
        ttft,
        decode_rate
    );
    Ok(())
}

fn generate(args: GenerateArgs) -> Result<(), Failure> {
    let refused = |e: ModelError| Failure::Refused(e.to_string());
    // The model's own configuration says which model it is.
    let kind = inkling::model_kind(&args.model).map_err(refused)?;
    if kind == ModelKind::NemoChonk {
        return generate_nemochonk(args);
    }
    let weights = Weights::open_dir(&args.model).map_err(refused)?;
    let tokenizer = Tokenizer::from_dir(&args.model).map_err(refused)?;
    let (mut model, eos, prompt_ids, stops): (Box<dyn Generator + '_>, u32, Vec<u32>, Vec<u32>) = match kind {
        ModelKind::Qwen3 => {
            if args.effort.is_some() {
                return Err(Failure::Refused("--effort is not an option of this model".into()));
            }
            if !args.images.is_empty() || args.max_image_pixels.is_some() {
                return Err(Failure::Refused("--image is only supported with Qwen4 vision models".into()));
            }
            if !args.videos.is_empty() || args.max_video_frames.is_some() {
                return Err(Failure::Refused("--video is only supported with Qwen4 vision models".into()));
            }
            let cfg = load_config(&args.model).map_err(refused)?;
            let eos = cfg.eos_token_id;
            let ids = tokenizer.encode(&qwen3_chat_prompt(&args.prompt)).map_err(refused)?;
            let model = Qwen3Cpu::new(cfg, &weights, args.max_seq).map_err(refused)?;
            (Box::new(model), eos, ids, vec![eos])
        }
        ModelKind::Inkling2Loop => {
            if !args.images.is_empty() || args.max_image_pixels.is_some() {
                return Err(Failure::Refused("--image is only supported with Qwen4 vision models".into()));
            }
            if !args.videos.is_empty() || args.max_video_frames.is_some() {
                return Err(Failure::Refused("--video is only supported with Qwen4 vision models".into()));
            }
            let effort = Effort::parse(args.effort.as_deref().unwrap_or("high")).map_err(refused)?;
            let cfg = inkling::load_config(&args.model).map_err(refused)?;
            let eos = cfg.eos;
            let ids = tokenizer.encode(&single_turn(&args.prompt, effort)).map_err(refused)?;
            let model = InklingCpu::new(cfg, &weights, args.max_seq).map_err(refused)?;
            (Box::new(model), eos, ids, vec![eos])
        }
        ModelKind::Qwen4Moe => {
            let effort = Qwen4Effort::parse(args.effort.as_deref().unwrap_or("high")).map_err(refused)?;
            let cfg = qwen4::load_config(&args.model).map_err(refused)?;
            // The reference stops on either end token: its generation config lists both.
            let end = cfg.eos_token_id;
            let eos = tokenizer.token_id("<|im_end|>").unwrap_or(end);
            let mut stops = vec![eos];
            if end != eos {
                stops.push(end);
            }
            if args.images.is_empty() && args.videos.is_empty() {
                if args.max_image_pixels.is_some() {
                    return Err(Failure::Refused("--max-image-pixels requires --image".into()));
                }
                if args.max_video_frames.is_some() {
                    return Err(Failure::Refused("--max-video-frames requires --video".into()));
                }
                let ids = qwen4::prompt::encode_tokens(&tokenizer, &args.prompt, effort).map_err(refused)?;
                let model = Qwen4Cpu::new(cfg, &weights, args.max_seq).map_err(refused)?;
                (Box::new(model), eos, ids, stops)
            } else {
                if args.images.is_empty() && args.max_image_pixels.is_some() {
                    return Err(Failure::Refused("--max-image-pixels requires --image".into()));
                }
                if args.videos.is_empty() && args.max_video_frames.is_some() {
                    return Err(Failure::Refused("--max-video-frames requires --video".into()));
                }
                let Some(vis_cfg) = cfg.vision else {
                    return Err(Failure::Refused("this Qwen4 model has no vision encoder".into()));
                };
                let vision = qwen4::Qwen4Vision::load(vis_cfg, &weights).map_err(refused)?;
                let (image_embeds, image_grids, image_token_counts) = if !args.images.is_empty() {
                    let mut prep_cfg = qwen4::load_image_preprocessor_config(&args.model, &vis_cfg).map_err(refused)?;
                    if let Some(cap) = args.max_image_pixels {
                        prep_cfg = prep_cfg.with_max_pixels(cap).map_err(refused)?;
                    }
                    let mut all_patches = Vec::new();
                    let mut image_grids = Vec::with_capacity(args.images.len());
                    let mut token_counts = Vec::with_capacity(args.images.len());
                    for path in &args.images {
                        let prep = qwen4::preprocess_image_file(path, &prep_cfg).map_err(refused)?;
                        all_patches.extend_from_slice(&prep.patches);
                        image_grids.push(prep.grid);
                        token_counts.push(prep.num_tokens);
                    }
                    let embeds = vision.encode(&all_patches, &image_grids).map_err(refused)?;
                    (embeds, image_grids, token_counts)
                } else {
                    (Vec::new(), Vec::new(), Vec::new())
                };
                let (video_embeds, video_grids, video_layouts) = if !args.videos.is_empty() {
                    let mut vprep_cfg =
                        qwen4::load_video_preprocessor_config(&args.model, &vis_cfg).map_err(refused)?;
                    if let Some(cap) = args.max_video_frames {
                        vprep_cfg = vprep_cfg.with_max_frames(cap).map_err(refused)?;
                    }
                    let mut all_patches = Vec::new();
                    let mut video_grids = Vec::with_capacity(args.videos.len());
                    let mut layouts = Vec::with_capacity(args.videos.len());
                    for path in &args.videos {
                        let prep = qwen4::preprocess_video_file(path, &vprep_cfg).map_err(refused)?;
                        all_patches.extend_from_slice(&prep.patches);
                        video_grids.push(prep.grid);
                        layouts.push(qwen4::VideoPromptLayout {
                            tokens_per_group: prep.tokens_per_group,
                            timestamps: prep.timestamps,
                        });
                    }
                    let embeds = vision.encode(&all_patches, &video_grids).map_err(refused)?;
                    (embeds, video_grids, layouts)
                } else {
                    (Vec::new(), Vec::new(), Vec::new())
                };
                let ids = qwen4::encode_user_with_media(
                    &tokenizer,
                    &vis_cfg,
                    &args.prompt,
                    &image_token_counts,
                    &video_layouts,
                    effort,
                )
                .map_err(refused)?;
                let model = Qwen4Cpu::new(cfg, &weights, args.max_seq).map_err(refused)?;
                (
                    Box::new(Qwen4Multimodal { model, image_embeds, image_grids, video_embeds, video_grids }),
                    eos,
                    ids,
                    stops,
                )
            }
        }
        ModelKind::DeepseekV41 => {
            if !args.videos.is_empty() || args.max_video_frames.is_some() {
                return Err(Failure::Refused("--video is only supported with Qwen4 vision models".into()));
            }
            let effort = DeepseekV41Effort::parse(args.effort.as_deref().unwrap_or("high")).map_err(refused)?;
            let cfg = deepseek_v41::load_config(&args.model).map_err(refused)?;
            let eos = cfg.eos_token_id;
            if args.images.is_empty() {
                if args.max_image_pixels.is_some() {
                    return Err(Failure::Refused("--max-image-pixels requires --image".into()));
                }
                let ids = deepseek_v41::encode_single_turn(&tokenizer, &args.prompt, effort).map_err(refused)?;
                let model = DeepseekV41Cpu::new(cfg, &weights, &tokenizer, args.max_seq).map_err(refused)?;
                (Box::new(model), eos, ids, vec![eos])
            } else {
                let mut vis_cfg = cfg
                    .vision
                    .ok_or_else(|| Failure::Refused("this DeepSeek-V4.1 model has no vision encoder".into()))?;
                if let Some(cap) = args.max_image_pixels {
                    vis_cfg = vis_cfg.with_max_pixels(cap).map_err(refused)?;
                }
                let image_token_id = cfg
                    .image_token_id
                    .ok_or_else(|| Failure::Refused("config.json has vision_config but no image_token_id".into()))?;
                let vision = DeepseekV41Vision::load(&cfg, &weights).map_err(refused)?;
                let mut parts = Vec::with_capacity(args.images.len() + 1);
                let mut encoded_spans = Vec::with_capacity(args.images.len());
                for path in &args.images {
                    let bytes =
                        std::fs::read(path).map_err(|source| refused(ModelError::Io { path: path.clone(), source }))?;
                    let prep = deepseek_v41::preprocess_image_bytes(&bytes, &vis_cfg).map_err(refused)?;
                    let embeds = vision
                        .encode_image_span(&prep.patches, prep.plan.n_vit_h, prep.plan.n_vit_w)
                        .map_err(refused)?;
                    encoded_spans.push((prep.plan.num_image_tokens(), embeds));
                    parts.push(ContentPart::Image { bytes, sha256: [0; 32] });
                }
                if !args.prompt.is_empty() {
                    parts.push(ContentPart::Text(args.prompt.clone()));
                }
                let msgs = [Message::with_parts(Role::User, parts)];
                let mut span_idx = 0usize;
                let encoded =
                    deepseek_v41::encode_chat_multimodal(&tokenizer, image_token_id, &msgs, &[], effort, |_, _| {
                        let count = encoded_spans[span_idx].0;
                        span_idx += 1;
                        Ok(count)
                    })
                    .map_err(refused)?;
                let image_spans: Vec<(usize, usize, Vec<f32>)> = encoded
                    .image_spans
                    .into_iter()
                    .zip(encoded_spans)
                    .map(|(s, (_, embeds))| (s.start, s.end, embeds))
                    .collect();
                let model = DeepseekV41Cpu::new(cfg, &weights, &tokenizer, args.max_seq).map_err(refused)?;
                (Box::new(DeepseekV41Multimodal { model, image_spans }), eos, encoded.tokens, vec![eos])
            }
        }
        ModelKind::MuseGlimmer => {
            let effort = MuseGlimmerEffort::parse(args.effort.as_deref().unwrap_or("low")).map_err(refused)?;
            let cfg = muse_glimmer::load_config(&args.model).map_err(refused)?;
            let mut stops = cfg.eos_token_ids.clone();
            if let Some(eot) = tokenizer.token_id("<|eot|>") {
                if !stops.contains(&eot) {
                    stops.push(eot);
                }
            }
            let eos = stops.last().copied().unwrap_or_else(|| cfg.primary_eos());
            if args.images.is_empty() && args.videos.is_empty() {
                if args.max_image_pixels.is_some() || args.max_video_frames.is_some() {
                    return Err(Failure::Refused(
                        "--max-image-pixels and --max-video-frames require at least one --image or --video".into(),
                    ));
                }
                let prompt_text = muse_glimmer::single_turn_prompt(&args.prompt, effort);
                let ids = tokenizer.encode(&prompt_text).map_err(refused)?;
                let model = MuseGlimmerCpu::new(cfg, &weights, args.max_seq).map_err(refused)?;
                (Box::new(model), eos, ids, stops)
            } else {
                let vis_cfg = cfg
                    .vision
                    .as_ref()
                    .ok_or_else(|| Failure::Refused("this Muse-Glimmer model has no vision encoder".into()))?;
                let (mut img_cfg, mut vid_cfg) =
                    muse_glimmer::load_processor_configs(&args.model, vis_cfg).map_err(refused)?;
                if let Some(cap) = args.max_image_pixels {
                    img_cfg = img_cfg.with_max_pixels(cap).map_err(refused)?;
                    vid_cfg = vid_cfg.with_max_pixels(cap).map_err(refused)?;
                }
                if let Some(cap) = args.max_video_frames {
                    vid_cfg = vid_cfg.with_max_frames(cap).map_err(refused)?;
                }
                let vtoks = MuseGlimmerVisionTokens::resolve(&cfg, &tokenizer).map_err(refused)?;
                let vision = CpuMuseGlimmerVision::load(&cfg, &weights).map_err(refused)?;

                let mut parts = Vec::with_capacity(args.images.len() + args.videos.len() + 1);
                let mut img_encoded = Vec::with_capacity(args.images.len());
                for path in &args.images {
                    let prep = muse_glimmer::preprocess_image_file(path, &img_cfg).map_err(refused)?;
                    let embeds = vision.encode(&prep.patches, &[prep.grid]).map_err(refused)?;
                    img_encoded.push((prep.num_tokens, embeds));
                    parts.push(ContentPart::Image { bytes: Vec::new(), sha256: [0; 32] });
                }
                let mut vid_encoded = Vec::with_capacity(args.videos.len());
                for path in &args.videos {
                    let prep = muse_glimmer::preprocess_video_file(path, &vid_cfg).map_err(refused)?;
                    let embeds = vision.encode(&prep.patches, &[prep.grid]).map_err(refused)?;
                    let layout = MuseGlimmerVideoPromptLayout {
                        timestamps: prep.timestamps,
                        tokens_per_group: prep.tokens_per_group,
                    };
                    vid_encoded.push((layout, embeds));
                    parts.push(ContentPart::Video {
                        source: dluth_model::inkling::prompt::VideoSource::Frames {
                            frames: Vec::new(),
                            fps_bits: None,
                        },
                        sha256: [0; 32],
                    });
                }
                if !args.prompt.is_empty() {
                    parts.push(ContentPart::Text(args.prompt.clone()));
                }
                let msgs = [Message::with_parts(Role::User, parts)];
                let mut ii = 0usize;
                let mut vi = 0usize;
                let encoded = muse_glimmer::encode_chat_multimodal(
                    &tokenizer,
                    vtoks,
                    &msgs,
                    &[],
                    effort,
                    |_, _| {
                        let count = img_encoded[ii].0;
                        ii += 1;
                        Ok(count)
                    },
                    |_, _| {
                        let layout = vid_encoded[vi].0.clone();
                        vi += 1;
                        Ok(layout)
                    },
                )
                .map_err(refused)?;
                let mut spans: Vec<(usize, usize, u32, Vec<f32>)> =
                    Vec::with_capacity(img_encoded.len() + vid_encoded.len());
                for (s, (_, emb)) in encoded.image_spans.into_iter().zip(img_encoded) {
                    spans.push((s.start, s.end, vtoks.image_token_id, emb));
                }
                for (s, (_, emb)) in encoded.video_spans.into_iter().zip(vid_encoded) {
                    spans.push((s.start, s.end, vtoks.video_token_id, emb));
                }
                spans.sort_by_key(|s| s.0);
                let model = MuseGlimmerCpu::new(cfg, &weights, args.max_seq).map_err(refused)?;
                (Box::new(MuseGlimmerMultimodal { model, spans }), eos, encoded.tokens, stops)
            }
        }
        ModelKind::NemoChonk => {
            return Err(Failure::Refused("NemoChonk forward pass is not implemented yet".into()));
        }
        ModelKind::Ling3 => {
            let enable_thinking = match args.effort.as_deref() {
                None => true,
                Some("off" | "none") => false,
                Some("low" | "medium" | "high" | "on") => true,
                Some(other) => {
                    return Err(Failure::Refused(format!(
                        "--effort for Ling-3.3 must be off, none, on, low, medium, or high; got {other:?}"
                    )));
                }
            };
            let cfg = dluth_model::ling3::load_config(&args.model).map_err(refused)?;
            let eos = cfg.eos_token_id;
            let opts = dluth_model::ling3::Ling3ChatOptions { enable_thinking, ..Default::default() };
            if args.images.is_empty() && args.videos.is_empty() {
                let messages = [Message::text(Role::User, &args.prompt)];
                let prompt_ids = dluth_model::ling3::encode_chat(&tokenizer, &messages, &[], opts).map_err(refused)?;
                let model = dluth_model::ling3::Ling3Cpu::new(
                    cfg,
                    &weights,
                    args.max_seq,
                    dluth_model::ling3::Ling3ExpertQuant::Native,
                )
                .map_err(refused)?;
                let stops = vec![eos];
                struct Ling3Gen(dluth_model::ling3::Ling3Cpu);
                impl Generator for Ling3Gen {
                    fn generate(
                        &mut self,
                        prompt: &[u32],
                        max_new: usize,
                        eos: u32,
                        on_token: &mut dyn FnMut(u32),
                    ) -> Result<Vec<u32>, ModelError> {
                        self.0.generate(prompt, max_new, eos, on_token)
                    }
                }
                (Box::new(Ling3Gen(model)), eos, prompt_ids, stops)
            } else {
                let vis_cfg =
                    cfg.vision.ok_or_else(|| Failure::Refused("this Ling-3.3 model has no vision encoder".into()))?;
                let vision = dluth_model::ling3::Ling3Vision::load(&cfg, &weights).map_err(refused)?;
                let img_prep = dluth_model::ling3::load_ling3_image_preprocessor(&args.model, vis_cfg, 4_194_304)
                    .map_err(refused)?;
                let vid_prep = dluth_model::ling3::load_ling3_video_preprocessor(&args.model, vis_cfg, 4_194_304, 32)
                    .map_err(refused)?;
                let mut parts = Vec::new();
                for path in &args.images {
                    let bytes =
                        std::fs::read(path).map_err(|e| Failure::Refused(format!("{}: {e}", path.display())))?;
                    parts.push(ContentPart::Image { bytes, sha256: [0; 32] });
                }
                for path in &args.videos {
                    let bytes =
                        std::fs::read(path).map_err(|e| Failure::Refused(format!("{}: {e}", path.display())))?;
                    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("mp4").to_string();
                    parts.push(ContentPart::Video {
                        source: dluth_model::inkling::prompt::VideoSource::Container { bytes, extension: ext },
                        sha256: [0; 32],
                    });
                }
                parts.push(dluth_model::inkling::prompt::ContentPart::Text(args.prompt.clone()));
                let messages = [Message::with_parts(Role::User, parts)];
                let mut img_embeds = Vec::new();
                let mut img_grids = Vec::new();
                let mut vid_embeds = Vec::new();
                let mut vid_grids = Vec::new();
                let encoded = dluth_model::ling3::encode_chat_multimodal(
                    &tokenizer,
                    &messages,
                    &[],
                    opts,
                    0,
                    |bytes, _| {
                        let prep = dluth_model::qwen4::preprocess_image_bytes(bytes, &img_prep)?;
                        let n = prep.num_tokens;
                        let emb = vision.encode(&prep.patches, &[prep.grid])?;
                        img_embeds.extend_from_slice(&emb);
                        img_grids.push(prep.grid);
                        Ok(n)
                    },
                    |source, _| {
                        let prep = match source {
                            dluth_model::inkling::prompt::VideoSource::Container { bytes, extension } => {
                                dluth_model::qwen4::preprocess_video_container_bytes(bytes, extension, &vid_prep)?
                            }
                            dluth_model::inkling::prompt::VideoSource::Frames { frames, fps_bits } => {
                                let slices: Vec<&[u8]> = frames.iter().map(Vec::as_slice).collect();
                                dluth_model::qwen4::preprocess_video_frame_bytes(
                                    &slices,
                                    fps_bits.map(f64::from_bits),
                                    &vid_prep,
                                )?
                            }
                        };
                        let layout = dluth_model::qwen4::prompt::VideoPromptLayout {
                            tokens_per_group: prep.tokens_per_group,
                            timestamps: prep.timestamps.clone(),
                        };
                        let emb = vision.encode(&prep.patches, &[prep.grid])?;
                        vid_embeds.extend_from_slice(&emb);
                        vid_grids.push(prep.grid);
                        Ok(layout)
                    },
                )
                .map_err(refused)?;
                let mut all_vis = img_embeds;
                all_vis.extend_from_slice(&vid_embeds);
                let (rope_pos, _) =
                    dluth_model::ling3::compute_ling3_mrope_positions(&encoded.tokens, &cfg, &img_grids, &vid_grids, 0)
                        .map_err(refused)?;
                let model = dluth_model::ling3::Ling3Cpu::new(
                    cfg,
                    &weights,
                    args.max_seq,
                    dluth_model::ling3::Ling3ExpertQuant::Native,
                )
                .map_err(refused)?;
                let stops = vec![eos];
                struct Ling3MmGen {
                    model: dluth_model::ling3::Ling3Cpu,
                    vis: Vec<f32>,
                    rope: Vec<dluth_model::ling3::Ling3RopePos>,
                }
                impl Generator for Ling3MmGen {
                    fn generate(
                        &mut self,
                        prompt: &[u32],
                        max_new: usize,
                        eos: u32,
                        on_token: &mut dyn FnMut(u32),
                    ) -> Result<Vec<u32>, ModelError> {
                        use dluth_model::ling3::Ling3Ops;
                        let mut logits = self.model.prefill_multimodal(prompt, &self.vis, &self.rope, true)?;
                        let mut generated = Vec::with_capacity(max_new);
                        for _ in 0..max_new {
                            let next = logits
                                .iter()
                                .enumerate()
                                .max_by(|a, b| a.1.total_cmp(b.1))
                                .map_or(0, |(i, _)| i as u32);
                            generated.push(next);
                            on_token(next);
                            if next == eos {
                                break;
                            }
                            if generated.len() < max_new {
                                logits = self.model.step(next)?;
                            }
                        }
                        Ok(generated)
                    }
                }
                (Box::new(Ling3MmGen { model, vis: all_vis, rope: rope_pos }), eos, encoded.tokens, stops)
            }
        }
    };

    let started = Instant::now();
    let mut first_token_at = None;
    let mut shown = String::new();
    let mut text_ids: Vec<u32> = Vec::new();
    let mut stdout = std::io::stdout();
    let generated = model
        .generate(&prompt_ids, args.max_new, eos, &mut |token| {
            first_token_at.get_or_insert_with(Instant::now);
            if stops.contains(&token) {
                return;
            }
            text_ids.push(token);
            // Print what is new. A token can end in the middle of a character; wait for the rest.
            let text = tokenizer.decode(&text_ids);
            if !text.ends_with('\u{FFFD}') && text.len() > shown.len() && text.starts_with(&shown) {
                let _ = write!(stdout, "{}", &text[shown.len()..]);
                let _ = stdout.flush();
                shown = text;
            }
        })
        .map_err(classify)?;
    // Whatever was held back (an unfinished character at the very end) is printed now.
    let text = tokenizer.decode(&text_ids);
    println!("{}", text.strip_prefix(shown.as_str()).unwrap_or(""));

    let finished = Instant::now();
    let first = first_token_at.unwrap_or(finished);
    let prompt_secs = (first - started).as_secs_f64();
    let decode_secs = (finished - first).as_secs_f64();
    let decoded = generated.len().saturating_sub(1);
    eprintln!(
        "prompt: {} tokens in {:.2} s ({:.2} tokens/s); generated: {} tokens, {:.2} tokens/s after the first",
        prompt_ids.len(),
        prompt_secs,
        prompt_ids.len() as f64 / prompt_secs.max(1e-9),
        generated.len(),
        if decoded > 0 { decoded as f64 / decode_secs.max(1e-9) } else { 0.0 },
    );
    Ok(())
}

/// Serves a model on the CPU in the chat-completions format. The CPU model is the slow
/// reference; the program in the CUDA crate serves the same way from a GPU.
fn serve(args: &[String]) -> Result<(), Failure> {
    let refused = |e: ModelError| Failure::Refused(e.to_string());
    let args = dluth_serve::cli::parse(args).map_err(Failure::Refused)?;
    if args.world_size > 1 {
        return Err(Failure::Refused(
            "--world-size > 1 is only supported by dluth-cuda for DeepSeek-V4.1 models".into(),
        ));
    }
    if args.linear_quant_given {
        return Err(Failure::Refused("--linear-quant is only supported by dluth-hip for NemoChonk models".into()));
    }
    let kind = inkling::model_kind(&args.model).map_err(refused)?;
    match kind {
        ModelKind::Inkling2Loop => {
            if args.draft.is_some() {
                return Err(Failure::Refused("--draft is only supported with Qwen4 and Muse-Glimmer models".into()));
            }
            if args.kv_cache_given {
                return Err(Failure::Refused("--kv-cache is only supported with Muse-Glimmer models".into()));
            }
            if args.max_image_pixels_given {
                return Err(Failure::Refused("--max-image-pixels is only supported with Qwen4 vision models".into()));
            }
            if args.max_video_frames_given {
                return Err(Failure::Refused("--max-video-frames is only supported with Qwen4 vision models".into()));
            }
            if args.max_batch_given && args.max_batch > 1 {
                return Err(Failure::Refused("--max-batch above 1 is only supported with Qwen4 models".into()));
            }
            let weights = Weights::open_dir(&args.model).map_err(refused)?;
            let tokenizer = Tokenizer::from_dir(&args.model).map_err(refused)?;
            let cfg = inkling::load_config(&args.model).map_err(refused)?;
            let model = InklingCpu::new(cfg, &weights, args.context).map_err(refused)?;
            dluth_serve::cli::run(model, &tokenizer, &args, None).map_err(Failure::Failed)
        }
        ModelKind::Qwen4Moe => {
            if args.kv_cache_given {
                return Err(Failure::Refused("--kv-cache is only supported with Muse-Glimmer models".into()));
            }
            let mut args = args;
            let cfg = qwen4::load_config(&args.model).map_err(refused)?;
            if let Some(defaults) = qwen4::load_generation_defaults(&args.model).map_err(refused)? {
                dluth_serve::cli::apply_qwen4_generation_defaults(&mut args, defaults);
            }
            let context = if args.context_given {
                if args.context > cfg.max_position_embeddings {
                    return Err(Failure::Refused(format!(
                        "--context {} exceeds the model's limit of {}",
                        args.context, cfg.max_position_embeddings
                    )));
                }
                args.context
            } else {
                dluth_serve::cli::QWEN4_DEFAULT_CONTEXT.min(cfg.max_position_embeddings)
            };
            let weights = Weights::open_dir(&args.model).map_err(refused)?;
            let draft_weights = match &args.draft {
                Some(dir) => Some(Weights::open_dir(dir).map_err(refused)?),
                None => None,
            };
            let tokenizer = Tokenizer::from_dir(&args.model).map_err(refused)?;
            let dflash = match (&args.draft, &draft_weights) {
                (Some(draft_dir), Some(dw)) => {
                    let draft_cfg = qwen4::dflash2::load_dflash2_config(draft_dir, &cfg).map_err(refused)?;
                    let max_proposals = draft_cfg.max_proposals();
                    if !args.guesses_given {
                        args.options.guesses = max_proposals;
                    } else if args.options.guesses > max_proposals {
                        return Err(Failure::Refused(format!(
                            "--guesses {} exceeds the DFlash2 drafter's limit of {max_proposals}",
                            args.options.guesses
                        )));
                    }
                    if args.options.guesses > 0 {
                        let embed = weights.bytes("model.language_model.embed_tokens.weight").map_err(refused)?;
                        let unembed = weights.bytes("lm_head.weight").map_err(refused)?;
                        Some(qwen4::dflash2::CpuDFlash2Drafter::new(draft_cfg, dw, embed, unembed).map_err(refused)?)
                    } else {
                        None
                    }
                }
                _ => None,
            };
            let vision = if let Some(vis_cfg) = cfg.vision {
                let mut prep = qwen4::load_image_preprocessor_config(&args.model, &vis_cfg).map_err(refused)?;
                prep = prep.with_max_pixels(args.max_image_pixels).map_err(refused)?;
                let mut vprep = qwen4::load_video_preprocessor_config(&args.model, &vis_cfg).map_err(refused)?;
                vprep = vprep.with_max_frames(args.max_video_frames).map_err(refused)?;
                let enc = qwen4::Qwen4Vision::load(vis_cfg, &weights).map_err(refused)?;
                Some((enc, prep, vprep))
            } else {
                if args.max_image_pixels_given {
                    return Err(Failure::Refused("--max-image-pixels requires a vision-capable Qwen4 model".into()));
                }
                if args.max_video_frames_given {
                    return Err(Failure::Refused("--max-video-frames requires a vision-capable Qwen4 model".into()));
                }
                None
            };
            let has_vision = vision.is_some();
            let mut model = Qwen4Cpu::new_with_slots(cfg, &weights, context, args.max_batch).map_err(refused)?;
            let use_dflash = dflash.is_some();
            if let Some(drafter) = dflash {
                model.set_dflash(Some(Box::new(drafter))).map_err(refused)?;
            }
            let use_mtp = !use_dflash && args.head && model.has_mtp();
            if !use_dflash && !use_mtp {
                args.options.guesses = 0;
            } else if use_mtp && !args.guesses_given {
                args.options.guesses = 1;
            }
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
            let mut engine = dluth_serve::engine::Qwen4Engine::new(model, &tokenizer, args.options.clone());
            if let Some((enc, prep, vprep)) = vision {
                engine = engine.with_vision(Box::new(enc), prep).with_video_prep(vprep);
            }
            dluth_serve::cli::serve_engine(&mut engine, &args, &summary).map_err(Failure::Failed)
        }
        ModelKind::Qwen3 => Err(Failure::Refused("serve takes an Inkling 2, Qwen4 or DeepSeek-V4.1 model".into())),
        ModelKind::DeepseekV41 => {
            if args.draft.is_some() {
                return Err(Failure::Refused("--draft is not supported for DeepSeek-V4.1 models".into()));
            }
            if args.kv_cache_given {
                return Err(Failure::Refused("--kv-cache is only supported with Muse-Glimmer models".into()));
            }
            if args.max_video_frames_given {
                return Err(Failure::Refused("--max-video-frames is only supported with Qwen4 vision models".into()));
            }
            if args.max_batch > 1 {
                return Err(Failure::Refused("--max-batch > 1 is not yet supported for DeepSeek-V4.1 models".into()));
            }
            let cfg = deepseek_v41::load_config(&args.model).map_err(refused)?;
            if cfg.vision.is_none() && args.max_image_pixels_given {
                return Err(Failure::Refused("--max-image-pixels requires a vision-capable model".into()));
            }
            let eos = cfg.eos_token_id;
            let context = if args.context_given {
                args.context
            } else {
                cfg.max_position_embeddings.min(dluth_serve::cli::DEEPSEEK_V41_DEFAULT_CONTEXT)
            };
            let weights = Weights::open_dir(&args.model).map_err(refused)?;
            let tokenizer = Tokenizer::from_dir(&args.model).map_err(refused)?;
            let vision = if let Some(vis_cfg) = cfg.vision {
                let effective_cfg = vis_cfg.with_max_pixels(args.max_image_pixels).map_err(refused)?;
                let image_token_id = cfg
                    .image_token_id
                    .ok_or_else(|| Failure::Refused("config.json has vision_config but no image_token_id".into()))?;
                let enc = DeepseekV41Vision::load(&cfg, &weights).map_err(refused)?;
                Some((enc, image_token_id, effective_cfg))
            } else {
                None
            };
            let has_vision = vision.is_some();
            let model = DeepseekV41Cpu::new(cfg, &weights, &tokenizer, context).map_err(refused)?;
            let mut options = args.options.clone();
            let dspark_block = model.dspark_block_size();
            if !args.head || dspark_block == 0 {
                options.guesses = 0;
            } else if !args.guesses_given {
                options.guesses = dspark_block;
            } else {
                options.guesses = options.guesses.min(dspark_block);
            }
            let mut summary = if options.guesses > 0 {
                format!("context {context} tokens, {} DSpark guesses per sweep", options.guesses)
            } else {
                format!("context {context} tokens")
            };
            if has_vision {
                summary.push_str(", vision enabled");
            }
            let mut engine = dluth_serve::engine::DeepseekV41Engine::new(model, &tokenizer, eos, options);
            if let Some((enc, image_token_id, effective_cfg)) = vision {
                engine = engine.with_vision(Box::new(enc), image_token_id, effective_cfg);
            }
            dluth_serve::cli::serve_engine(&mut engine, &args, &summary).map_err(Failure::Failed)
        }
        ModelKind::MuseGlimmer => {
            if args.max_batch > 1 {
                return Err(Failure::Refused("--max-batch > 1 is not yet supported for Muse-Glimmer models".into()));
            }
            let cfg = muse_glimmer::load_config(&args.model).map_err(refused)?;
            let context = if args.context_given {
                args.context
            } else {
                cfg.max_position_embeddings.min(dluth_serve::cli::MUSE_GLIMMER_DEFAULT_CONTEXT)
            };
            let weights = Weights::open_dir(&args.model).map_err(refused)?;
            let tokenizer = Tokenizer::from_dir(&args.model).map_err(refused)?;
            let mut options = args.options.clone();
            if let Ok(Some(gen_defaults)) = qwen4::config::load_generation_defaults(&args.model) {
                if !args.temperature_given {
                    if let Some(t) = gen_defaults.temperature {
                        options.temperature = t;
                    }
                }
                if !args.top_p_given {
                    if let Some(p) = gen_defaults.top_p {
                        options.top_p = p;
                    }
                }
                if !args.top_k_given {
                    if let Some(k) = gen_defaults.top_k {
                        options.top_k = k;
                    }
                }
            }
            let kv_mode = match args.kv_cache {
                dluth_serve::cli::KvCacheKind::Bf16 => muse_glimmer::MuseGlimmerKvMode::Bf16,
                dluth_serve::cli::KvCacheKind::Fp4 => muse_glimmer::MuseGlimmerKvMode::Nvfp4Global,
                dluth_serve::cli::KvCacheKind::Fp8 => {
                    return Err(Failure::Refused("--kv-cache fp8 is not supported with Muse-Glimmer models".into()));
                }
            };
            let mut ops = muse_glimmer::CpuMuseGlimmerOps::with_kv_mode(cfg.clone(), &weights, context, kv_mode)
                .map_err(refused)?;
            let draft_weights = match args.draft.as_ref() {
                Some(dir) => Some((dir.clone(), Weights::open_dir(dir).map_err(refused)?)),
                None => None,
            };
            let has_draft = draft_weights.is_some();
            if let Some((dir, dw)) = draft_weights.as_ref() {
                let dcfg = muse_glimmer::load_dflash2_config(dir, &cfg).map_err(refused)?;
                if !args.guesses_given {
                    options.guesses = dcfg.max_proposals();
                } else {
                    options.guesses = options.guesses.min(dcfg.max_proposals());
                }
                let drafter = muse_glimmer::CpuMuseGlimmerDFlash::new(dcfg, dw, &cfg, &weights).map_err(refused)?;
                ops.attach_drafter(drafter).map_err(refused)?;
            } else {
                options.guesses = 0;
            }
            let vision = if let Some(vis_cfg) = cfg.vision.as_ref() {
                let (mut img_cfg, mut vid_cfg) =
                    muse_glimmer::load_processor_configs(&args.model, vis_cfg).map_err(refused)?;
                if args.max_image_pixels_given {
                    img_cfg = img_cfg.with_max_pixels(args.max_image_pixels).map_err(refused)?;
                    vid_cfg = vid_cfg.with_max_pixels(args.max_image_pixels).map_err(refused)?;
                }
                if args.max_video_frames_given {
                    vid_cfg = vid_cfg.with_max_frames(args.max_video_frames).map_err(refused)?;
                }
                let vtoks = MuseGlimmerVisionTokens::resolve(&cfg, &tokenizer).map_err(refused)?;
                let enc = CpuMuseGlimmerVision::load(&cfg, &weights).map_err(refused)?;
                Some((enc, vtoks, img_cfg, vid_cfg))
            } else {
                if args.max_image_pixels_given || args.max_video_frames_given {
                    return Err(Failure::Refused("this Muse-Glimmer model has no vision encoder".into()));
                }
                None
            };
            let model = muse_glimmer::MuseGlimmer::from_ops(ops);
            let mut summary = if has_draft && options.guesses > 0 {
                format!("context {context} tokens, {} DFlash-2 guesses per sweep", options.guesses)
            } else {
                format!("context {context} tokens")
            };
            let mut engine = dluth_serve::engine::MuseGlimmerEngine::new(model, &tokenizer, options);
            if let Some((enc, vtoks, img_cfg, vid_cfg)) = vision {
                engine = engine.with_vision(Box::new(enc), vtoks, img_cfg, vid_cfg);
                summary.push_str(", vision");
            }
            dluth_serve::cli::serve_engine(&mut engine, &args, &summary).map_err(Failure::Failed)
        }
        ModelKind::NemoChonk => {
            if args.max_batch > 1 {
                return Err(Failure::Refused("--max-batch > 1 is not yet supported for NemoChonk models".into()));
            }
            let mut options = args.options.clone();
            let cfg = nemochonk::load_config(&args.model).map_err(refused)?;
            let context = if args.context_given {
                args.context
            } else {
                cfg.max_position_embeddings.min(dluth_serve::cli::NEMOCHONK_DEFAULT_CONTEXT)
            };
            let mtp_depth = cfg.mtp.map_or(0, |m| m.depth);
            if !args.head {
                options.guesses = 0;
            } else if !args.guesses_given {
                options.guesses = mtp_depth;
            }
            let weights = Weights::open_dir(&args.model).map_err(refused)?;
            let tokenizer = TekkenTokenizer::from_dir(&args.model).map_err(refused)?;
            let vision = if cfg.vision.is_some() {
                Some(CpuNemoChonkVision::load(&cfg, &weights).map_err(refused)?)
            } else {
                if args.max_image_pixels_given {
                    return Err(Failure::Refused("this NemoChonk model has no vision encoder".into()));
                }
                None
            };
            let model = NemoChonkCpu::new(cfg, &weights, context).map_err(refused)?;
            let mut engine =
                dluth_serve::engine::NemoChonkEngine::new(model, &tokenizer, options.clone()).map_err(refused)?;
            let mut summary = if options.guesses > 0 && mtp_depth > 0 {
                format!("context {context} tokens, {} MTP guesses", options.guesses.min(mtp_depth))
            } else {
                format!("context {context} tokens")
            };
            if let Some(vis) = vision {
                engine = engine.with_vision(Box::new(vis), args.max_image_pixels);
                summary.push_str(", vision");
            }
            dluth_serve::cli::serve_engine(&mut engine, &args, &summary).map_err(Failure::Failed)
        }
        ModelKind::Ling3 => {
            if args.max_batch > 1 {
                return Err(Failure::Refused("--max-batch > 1 is not yet supported for Ling-3.3 models".into()));
            }
            let cfg = dluth_model::ling3::load_config(&args.model).map_err(refused)?;
            let context = if args.context_given {
                if args.context > cfg.max_position_embeddings {
                    return Err(Failure::Refused(format!(
                        "--context {} exceeds the model's limit of {}",
                        args.context, cfg.max_position_embeddings
                    )));
                }
                args.context
            } else {
                cfg.max_position_embeddings.min(8192)
            };
            let weights = Weights::open_dir(&args.model).map_err(refused)?;
            let tokenizer = Tokenizer::from_dir(&args.model).map_err(refused)?;
            let vision_pack = if let Some(vis_cfg) = cfg.vision {
                if weights.info("model.visual.patch_embed.proj.weight").is_ok() {
                    let vis = dluth_model::ling3::Ling3Vision::load(&cfg, &weights).map_err(refused)?;
                    let img_prep =
                        dluth_model::ling3::load_ling3_image_preprocessor(&args.model, vis_cfg, args.max_image_pixels)
                            .map_err(refused)?;
                    let vid_prep = dluth_model::ling3::load_ling3_video_preprocessor(
                        &args.model,
                        vis_cfg,
                        args.max_image_pixels,
                        args.max_video_frames,
                    )
                    .map_err(refused)?;
                    Some((vis, img_prep, vid_prep))
                } else {
                    None
                }
            } else {
                None
            };
            let has_vision = vision_pack.is_some();
            let model =
                dluth_model::ling3::Ling3Cpu::new(cfg, &weights, context, dluth_model::ling3::Ling3ExpertQuant::Native)
                    .map_err(refused)?;
            let mut engine = dluth_serve::engine::Ling3Engine::new(model, &tokenizer, args.options.clone());
            if let Some((vis, img_prep, vid_prep)) = vision_pack {
                engine = engine.with_vision(Box::new(vis), img_prep).with_video_prep(vid_prep);
            }
            let summary = if has_vision {
                format!("context {context} tokens, vision")
            } else {
                format!("context {context} tokens")
            };
            dluth_serve::cli::serve_engine(&mut engine, &args, &summary).map_err(Failure::Failed)
        }
    }
}

fn run(args: &[String]) -> Result<(), Failure> {
    match args.first().map(String::as_str) {
        None => Err(Failure::Refused(USAGE.into())),
        Some("--help" | "-h") => {
            println!("{USAGE}");
            Ok(())
        }
        Some("--version" | "-V") => {
            println!("{}", dluth_serve::cli::version_line("dluth"));
            Ok(())
        }
        Some("generate") => generate(parse_generate(&args[1..]).map_err(Failure::Refused)?),
        Some("serve") => serve(&args[1..]),
        Some("measure") => {
            let args = dluth_serve::measure::parse_args(&args[1..]).map_err(Failure::Refused)?;
            let key = std::env::var(dluth_serve::cli::KEY_VARIABLE).ok().filter(|k| !k.is_empty());
            dluth_serve::measure::run(&args, key, &mut std::io::stdout()).map_err(Failure::Failed)
        }
        Some(other) => Err(Failure::Refused(format!("unknown command {other}; {USAGE}"))),
    }
}

/// Messages can quote user input (a path, a flag). Keep the report to one line whatever it holds.
fn one_line(message: &str) -> String {
    message.chars().map(|c| if c.is_control() { ' ' } else { c }).collect()
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(Failure::Refused(message)) => {
            eprintln!("dluth: {}", one_line(&message));
            ExitCode::from(2)
        }
        Err(Failure::Failed(message)) => {
            eprintln!("dluth: {}", one_line(&message));
            ExitCode::from(1)
        }
    }
}
