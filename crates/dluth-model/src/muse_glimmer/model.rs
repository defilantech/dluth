//! Muse-Glimmer-1.5 text forward pass, structured around `MuseGlimmerOps`.
//!
//! `CpuMuseGlimmerOps` is the bit-clear CPU reference in `f32` that the `sm_121a` CUDA backend
//! is verified against. It supports both unquantized `Bf16` checkpoints and `ModelOptNvfp4`
//! checkpoints (block-16 E2M1 weights with E4M3 block scales and F32 `weight_scale_2`).
//!
//! Sliding-window attention layers (`layer_types[i] == SlidingAttention`) store their KV cache
//! in a fixed-size circular ring of capacity `min(max_seq, sliding_window)`, while global NoPE
//! layers (`FullAttention`) keep all positions `0..max_seq`.

use crate::error::ModelError;
use crate::muse_glimmer::config::{validate_weights, MuseGlimmerConfig, MuseGlimmerWeightFormat};
use crate::muse_glimmer::dflash2::{CpuMuseGlimmerDFlash, MUSE_GLIMMER_MAX_DRAFT};
use crate::weights::Weights;
use dluth_core::bf16_to_f32;
use dluth_kernels::{blockfloat, cpu};

/// Global NoPE KV cache precision for Muse-Glimmer-1.5 (local sliding-window layers stay BF16).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MuseGlimmerKvMode {
    /// Lossless BF16 global KV cache.
    #[default]
    Bf16,
    /// Unit-global-scale NVFP4 (`1x16` E2M1 blocks + E4M3 block scales, global scale `1.0`) on
    /// the 13 global NoPE layers (3.56x smaller global KV cache for 256K-1M contexts).
    Nvfp4Global,
}

/// Reasoning effort levels defined by the Muse-Glimmer-1.5 chat template.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MuseGlimmerEffort {
    Low,
    Medium,
    High,
    Xhigh,
}

impl MuseGlimmerEffort {
    pub fn parse(s: &str) -> Result<Self, ModelError> {
        match s {
            "low" => Ok(Self::Low),
            "medium" => Ok(Self::Medium),
            "high" => Ok(Self::High),
            "xhigh" => Ok(Self::Xhigh),
            other => Err(ModelError::Format(format!(
                "unsupported reasoning effort {other:?}; expected \"low\", \"medium\", \"high\" or \"xhigh\""
            ))),
        }
    }

    pub fn strength(self) -> u32 {
        match self {
            Self::Low => 8,
            Self::Medium => 32,
            Self::High => 256,
            Self::Xhigh => 512,
        }
    }
}

/// Neutralizes control token openers and bare media placeholders in caller-supplied text,
/// matching `esc()` in `chat_template.jinja`.
pub fn escape_user_text(text: &str) -> String {
    text.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")
}

/// Formats one user prompt in Muse-Glimmer-1.5's chat template (without tools), matching
/// `chat_template.jinja` with `add_generation_prompt=true` and `current_date=none`.
pub fn single_turn_prompt(user: &str, effort: MuseGlimmerEffort) -> String {
    let escaped = escape_user_text(user);
    let strength = effort.strength();
    format!(
        "<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\n\
Knowledge cutoff: 2026-02-28.\n\n\
Reasoning strength: {strength}.\n\n\
Use the appropriate recipient for each message:\n\n\
- \"self\": private reasoning and tool planning.\n\
- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n\
- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n\
# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|><|start|>user<|message|>{escaped}<|eot|><|start|>assistant"
    )
}

/// Backend contract for running Muse-Glimmer-1.5 text decoding.
pub trait MuseGlimmerOps {
    fn cfg(&self) -> &MuseGlimmerConfig;
    fn max_seq(&self) -> usize;
    fn cached(&self) -> usize;
    fn reset(&mut self);

    /// Whether the live KV cache can safely rewind from `self.cached()` to `pos` without
    /// having overwritten any sliding-window slots needed by positions `>= pos`.
    fn can_truncate_to(&self, pos: usize) -> bool;

    /// Rewinds the live KV cache to `pos` (requiring `can_truncate_to(pos)`).
    fn truncate(&mut self, pos: usize) -> Result<(), ModelError>;

    /// Reads one raw (un-normed) token embedding row of length `cfg.hidden_size`.
    /// Kept un-normed so DFlash-2 can share `embed_tokens` directly.
    fn raw_embed(&self, token: u32, out: &mut [f32]) -> Result<(), ModelError>;

    /// Advances the model by one pre-normed input embedding of length `cfg.hidden_size`,
    /// returning softcapped `[vocab_size]` logits when `want_logits` is true.
    fn step_embed(&mut self, normed_embed: &[f32], want_logits: bool) -> Result<Option<Vec<f32>>, ModelError>;

    /// Advances the model by one token id, returning softcapped `[vocab_size]` logits.
    fn step_token(&mut self, token: u32) -> Result<Vec<f32>, ModelError> {
        let mut raw = vec![0.0f32; self.cfg().hidden_size];
        self.raw_embed(token, &mut raw)?;
        let mut normed = vec![0.0f32; self.cfg().hidden_size];
        cpu::rmsnorm_plain(&raw, self.cfg().rms_norm_eps, &mut normed);
        Ok(self.step_embed(&normed, true)?.expect("step_embed(..., true) must return logits"))
    }

    /// Advances the model by one token id without running `lm_head`.
    fn step_token_no_logits(&mut self, token: u32) -> Result<(), ModelError> {
        let mut raw = vec![0.0f32; self.cfg().hidden_size];
        self.raw_embed(token, &mut raw)?;
        let mut normed = vec![0.0f32; self.cfg().hidden_size];
        cpu::rmsnorm_plain(&raw, self.cfg().rms_norm_eps, &mut normed);
        let _ = self.step_embed(&normed, false)?;
        Ok(())
    }

    /// Advances the model by one token id and returns the greedy argmax token id.
    /// Backends can override this to avoid downloading the full `[vocab_size]` logits vector.
    fn step_token_argmax(&mut self, token: u32) -> Result<u32, ModelError> {
        let logits = self.step_token(token)?;
        Ok(argmax(&logits))
    }

    /// Feeds a slice of pre-normed input embeddings (`[n, cfg.hidden_size]`) without running `lm_head`.
    fn prefill_embeds_no_logits(&mut self, normed_embeds: &[f32]) -> Result<(), ModelError> {
        let d = self.cfg().hidden_size;
        if !normed_embeds.len().is_multiple_of(d) {
            return Err(ModelError::Format(format!(
                "prefill_embeds_no_logits length {} is not a multiple of hidden_size {d}",
                normed_embeds.len()
            )));
        }
        let n = normed_embeds.len() / d;
        if n == 0 {
            return Ok(());
        }
        if self.cached() + n > self.max_seq() {
            return Err(ModelError::Capacity(format!(
                "sequence length {} exceeds max_seq {}",
                self.cached() + n,
                self.max_seq()
            )));
        }
        for i in 0..n {
            let _ = self.step_embed(&normed_embeds[i * d..(i + 1) * d], false)?;
        }
        Ok(())
    }

    /// Feeds a non-empty slice of pre-normed input embeddings (`[n, cfg.hidden_size]`) and
    /// returns softcapped logits for the final position.
    fn step_embeds_batch(&mut self, normed_embeds: &[f32]) -> Result<Vec<f32>, ModelError> {
        let d = self.cfg().hidden_size;
        if !normed_embeds.len().is_multiple_of(d) || normed_embeds.is_empty() {
            return Err(ModelError::Format(format!(
                "step_embeds_batch length {} must be a positive multiple of hidden_size {d}",
                normed_embeds.len()
            )));
        }
        let n = normed_embeds.len() / d;
        if self.cached() + n > self.max_seq() {
            return Err(ModelError::Capacity(format!(
                "sequence length {} exceeds max_seq {}",
                self.cached() + n,
                self.max_seq()
            )));
        }
        for i in 0..n - 1 {
            let _ = self.step_embed(&normed_embeds[i * d..(i + 1) * d], false)?;
        }
        Ok(self
            .step_embed(&normed_embeds[(n - 1) * d..n * d], true)?
            .expect("step_embed(..., true) must return logits"))
    }

    /// Feeds a slice of tokens without running `lm_head`.
    fn prefill_no_logits(&mut self, tokens: &[u32]) -> Result<(), ModelError> {
        for &tok in tokens {
            self.step_token_no_logits(tok)?;
        }
        Ok(())
    }

    /// Feeds a non-empty slice of tokens and returns logits for the last token.
    fn step_batch(&mut self, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::Capacity("prompt must not be empty".into()));
        }
        if self.cached() + tokens.len() > self.max_seq() {
            return Err(ModelError::Capacity(format!(
                "sequence length {} exceeds max_seq {}",
                self.cached() + tokens.len(),
                self.max_seq()
            )));
        }
        for &tok in &tokens[..tokens.len() - 1] {
            self.step_token_no_logits(tok)?;
        }
        self.step_token(*tokens.last().unwrap())
    }

    /// Whether a DFlash-2 drafter is attached to this backend.
    fn has_drafter(&self) -> bool {
        false
    }

    /// Maximum draft proposals per sweep (`block_size - 1`, or 0 when no drafter is attached).
    fn max_draft(&self) -> usize {
        0
    }

    /// Sliding-window length of the attached drafter's context KV ring (`0` when no drafter is attached).
    fn drafter_window(&self) -> usize {
        0
    }

    /// Tells the backend that upcoming prefill chunks fall entirely outside the attached drafter's
    /// sliding window by the time generation starts, so drafter tap ingestion may be skipped.
    fn set_skip_drafter_ingest(&mut self, _skip: bool) {}

    /// Proposes up to `guesses` tokens following `anchor` at `self.cached()`.
    fn draft_step(&mut self, _anchor: u32, _guesses: usize) -> Result<Vec<u32>, ModelError> {
        Ok(Vec::new())
    }

    /// Runs one verification sweep on `tokens` (`[anchor, g_0, ..., g_{k-1}]`) and returns the
    /// greedy argmax token for each position `0..tokens.len()`. Caller must follow with
    /// `commit_verified(start_pos, committed)` where `1 <= committed <= tokens.len()`.
    fn verify_batch_argmax(&mut self, tokens: &[u32]) -> Result<Vec<u32>, ModelError> {
        let mut out = Vec::with_capacity(tokens.len());
        for &tok in tokens {
            out.push(self.step_token_argmax(tok)?);
        }
        Ok(out)
    }

    /// Runs one verification sweep on `tokens` and returns `[tokens.len()]` softcapped logit
    /// vectors (used for exact rejection sampling when `temperature > 0` or penalties are active).
    /// Caller must follow with `commit_verified(start_pos, committed)`.
    fn verify_batch_logits(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, ModelError> {
        let mut out = Vec::with_capacity(tokens.len());
        for &tok in tokens {
            out.push(self.step_token(tok)?);
        }
        Ok(out)
    }

    /// Runs one verification sweep on `tokens` and returns the top-`k` `(token_id, logit)` pairs
    /// per position, sorted descending by logit with lowest-id tie-breaking. Used when `top_k`
    /// sampling is active without presence penalty so GPU backends avoid transferring the full
    /// `[batch, vocab]` logits tensor. Caller must follow with `commit_verified(start_pos, committed)`.
    fn verify_batch_topk(&mut self, tokens: &[u32], k: usize) -> Result<Vec<Vec<(u32, f32)>>, ModelError> {
        if k == 0 {
            return Err(ModelError::Format("verify_batch_topk k must be >= 1".into()));
        }
        let logits_batch = self.verify_batch_logits(tokens)?;
        let keep = k.min(self.cfg().vocab_size);
        Ok(logits_batch.iter().map(|row| top_k_row(row, keep)).collect())
    }

    /// Commits the first `committed` tokens (`1..=m`) of the preceding `verify_batch_*` sweep
    /// starting at `start_pos`, rolling back rejected KV slots and ingesting the committed
    /// target-layer taps into the attached drafter.
    fn commit_verified(&mut self, start_pos: usize, committed: usize) -> Result<(), ModelError> {
        self.truncate(start_pos + committed)
    }
}

/// One linear weight matrix stored as either BF16 or ModelOpt NVFP4.
#[derive(Clone, Copy)]
enum LinearWeight<'w> {
    Bf16(&'w [u8]),
    Nvfp4 { codes: &'w [u8], scales: &'w [u8], scale2: f32 },
}

impl<'w> LinearWeight<'w> {
    fn load(w: &'w Weights, prefix: &str, fmt: MuseGlimmerWeightFormat) -> Result<Self, ModelError> {
        Ok(match fmt {
            MuseGlimmerWeightFormat::Bf16 => Self::Bf16(w.bytes(&format!("{prefix}.weight"))?),
            MuseGlimmerWeightFormat::ModelOptNvfp4 => Self::Nvfp4 {
                codes: w.bytes(&format!("{prefix}.weight"))?,
                scales: w.bytes(&format!("{prefix}.weight_scale"))?,
                scale2: read_f32_scalar(w, &format!("{prefix}.weight_scale_2"))?,
            },
        })
    }

    fn matvec(&self, rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
        match *self {
            Self::Bf16(bytes) => cpu::matvec_bf16(bytes, rows, cols, x, out),
            Self::Nvfp4 { codes, scales, scale2 } => {
                blockfloat::matvec_nvfp4(codes, scales, scale2, rows, cols, x, out)
            }
        }
    }

    fn decode_row(&self, row: usize, cols: usize, out: &mut [f32]) {
        match *self {
            Self::Bf16(bytes) => {
                let row_bytes = &bytes[row * cols * 2..(row + 1) * cols * 2];
                for (o, chunk) in out.iter_mut().zip(row_bytes.as_chunks::<2>().0) {
                    *o = bf16_to_f32(u16::from_le_bytes(*chunk));
                }
            }
            Self::Nvfp4 { codes, scales, scale2 } => {
                let row_codes = &codes[row * (cols / 2)..(row + 1) * (cols / 2)];
                let row_scales = &scales[row * (cols / 16)..(row + 1) * (cols / 16)];
                blockfloat::decode_nvfp4_row(
                    blockfloat::Nvfp4Row { codes: row_codes, scales: row_scales, factor: scale2 },
                    out,
                );
            }
        }
    }
}

fn read_f32_scalar(w: &Weights, name: &str) -> Result<f32, ModelError> {
    let bytes = w.bytes(name)?;
    if bytes.len() != 4 {
        return Err(ModelError::Format(format!("{name}: expected 4 bytes for f32 scalar, got {}", bytes.len())));
    }
    Ok(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn load_bf16_vec(w: &Weights, name: &str) -> Result<Vec<f32>, ModelError> {
    Ok(w.bytes(name)?.as_chunks::<2>().0.iter().map(|c| bf16_to_f32(u16::from_le_bytes(*c))).collect())
}

fn reserve_cache(positions: usize, width: usize) -> Result<Vec<f32>, ModelError> {
    let refusal = || ModelError::Capacity(format!("cannot reserve a cache of {positions} positions of {width} values"));
    let len = positions.checked_mul(width).ok_or_else(refusal)?;
    let mut cache = Vec::new();
    cache.try_reserve_exact(len).map_err(|_| refusal())?;
    cache.resize(len, 0.0);
    Ok(cache)
}

fn add_into(x: &mut [f32], delta: &[f32]) {
    for (a, b) in x.iter_mut().zip(delta) {
        *a += b;
    }
}

struct CpuLayer<'w> {
    input_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    pre_ffn_norm: Vec<f32>,
    post_ffn_norm: Vec<f32>,
    q_proj: LinearWeight<'w>,
    k_proj: LinearWeight<'w>,
    v_proj: LinearWeight<'w>,
    attn_gate_proj: LinearWeight<'w>,
    o_proj: LinearWeight<'w>,
    mlp_gate_proj: LinearWeight<'w>,
    mlp_up_proj: LinearWeight<'w>,
    mlp_down_proj: LinearWeight<'w>,
    /// Ring capacity: `min(max_seq, sliding_window)` for sliding layers, `max_seq` for global layers.
    kv_cap: usize,
    /// `sliding_window` for sliding layers, `0` for global layers.
    window: usize,
    /// Per-layer RoPE theta (`0.0` => NoPE).
    rope_theta: f32,
    k_cache: Vec<f32>,
    v_cache: Vec<f32>,
}

struct CpuScratch {
    x: Vec<f32>,
    normed: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_gate: Vec<f32>,
    head_tmp: Vec<f32>,
    attended: Vec<f32>,
    delta: Vec<f32>,
    mlp_gate: Vec<f32>,
    mlp_up: Vec<f32>,
    mlp_gated: Vec<f32>,
}

/// CPU reference backend for Muse-Glimmer-1.5.
pub struct CpuMuseGlimmerOps<'w> {
    cfg: MuseGlimmerConfig,
    embed: LinearWeight<'w>,
    layers: Vec<CpuLayer<'w>>,
    final_norm: Vec<f32>,
    lm_head: LinearWeight<'w>,
    max_seq: usize,
    cached: usize,
    kv_mode: MuseGlimmerKvMode,
    s: CpuScratch,
    drafter: Option<CpuMuseGlimmerDFlash<'w>>,
    /// Per-layer tap slot index (`None` if not tapped, `Some(slot)` otherwise).
    tap_slot: Vec<Option<usize>>,
    /// Scratch holding tapped target hidden states for the most recent uncommitted verify batch.
    verify_taps: Vec<f32>,
    verify_batch_len: usize,
    /// When true, `step_embed` appends tapped features to `verify_taps` instead of immediately
    /// ingesting them into `drafter`.
    staging_verify: bool,
    /// When true, non-verify prefill steps skip drafter ingestion for tokens outside the window.
    skip_drafter_ingest: bool,
}

impl<'w> CpuMuseGlimmerOps<'w> {
    pub fn new(cfg: MuseGlimmerConfig, w: &'w Weights, max_seq: usize) -> Result<Self, ModelError> {
        Self::with_kv_mode(cfg, w, max_seq, MuseGlimmerKvMode::Bf16)
    }

    pub fn with_kv_mode(
        cfg: MuseGlimmerConfig,
        w: &'w Weights,
        max_seq: usize,
        kv_mode: MuseGlimmerKvMode,
    ) -> Result<Self, ModelError> {
        if max_seq == 0 || max_seq > cfg.max_position_embeddings {
            return Err(ModelError::Capacity(format!(
                "max_seq {max_seq} must be between 1 and the model's limit of {}",
                cfg.max_position_embeddings
            )));
        }
        if kv_mode == MuseGlimmerKvMode::Nvfp4Global && !cfg.head_dim.is_multiple_of(blockfloat::NVFP4_BLOCK) {
            return Err(ModelError::Unsupported(format!(
                "Nvfp4Global KV cache requires head_dim multiple of {}, got {}",
                blockfloat::NVFP4_BLOCK,
                cfg.head_dim
            )));
        }
        validate_weights(w, &cfg)?;

        let fmt = cfg.weight_format;
        let embed = LinearWeight::load(w, "model.language_model.embed_tokens", fmt)?;
        let lm_head = LinearWeight::load(w, "lm_head", fmt)?;
        let final_norm = load_bf16_vec(w, "model.language_model.norm.weight")?;

        let kv_dim = cfg.kv_dim();
        let q_dim = cfg.q_dim();
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.language_model.layers.{i}");
            let is_sliding = cfg.is_sliding(i);
            let window = if is_sliding { cfg.sliding_window } else { 0 };
            let kv_cap =
                if is_sliding { max_seq.min(cfg.sliding_window + MUSE_GLIMMER_MAX_DRAFT + 1) } else { max_seq };
            layers.push(CpuLayer {
                input_norm: load_bf16_vec(w, &format!("{p}.input_layernorm.weight"))?,
                post_attn_norm: load_bf16_vec(w, &format!("{p}.post_attention_layernorm.weight"))?,
                pre_ffn_norm: load_bf16_vec(w, &format!("{p}.pre_feedforward_layernorm.weight"))?,
                post_ffn_norm: load_bf16_vec(w, &format!("{p}.post_feedforward_layernorm.weight"))?,
                q_proj: LinearWeight::load(w, &format!("{p}.self_attn.q_proj"), fmt)?,
                k_proj: LinearWeight::load(w, &format!("{p}.self_attn.k_proj"), fmt)?,
                v_proj: LinearWeight::load(w, &format!("{p}.self_attn.v_proj"), fmt)?,
                attn_gate_proj: LinearWeight::load(w, &format!("{p}.self_attn.gate_proj"), fmt)?,
                o_proj: LinearWeight::load(w, &format!("{p}.self_attn.o_proj"), fmt)?,
                mlp_gate_proj: LinearWeight::load(w, &format!("{p}.mlp.gate_proj"), fmt)?,
                mlp_up_proj: LinearWeight::load(w, &format!("{p}.mlp.up_proj"), fmt)?,
                mlp_down_proj: LinearWeight::load(w, &format!("{p}.mlp.down_proj"), fmt)?,
                kv_cap,
                window,
                rope_theta: cfg.layer_rope_theta[i],
                k_cache: reserve_cache(kv_cap, kv_dim)?,
                v_cache: reserve_cache(kv_cap, kv_dim)?,
            });
        }

        let s = CpuScratch {
            x: vec![0.0; cfg.hidden_size],
            normed: vec![0.0; cfg.hidden_size],
            q: vec![0.0; q_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            attn_gate: vec![0.0; q_dim],
            head_tmp: vec![0.0; cfg.head_dim],
            attended: vec![0.0; q_dim],
            delta: vec![0.0; cfg.hidden_size],
            mlp_gate: vec![0.0; cfg.intermediate_size],
            mlp_up: vec![0.0; cfg.intermediate_size],
            mlp_gated: vec![0.0; cfg.intermediate_size],
        };

        let num_layers = cfg.num_hidden_layers;
        Ok(Self {
            cfg,
            embed,
            layers,
            final_norm,
            lm_head,
            max_seq,
            cached: 0,
            kv_mode,
            s,
            drafter: None,
            tap_slot: vec![None; num_layers],
            verify_taps: Vec::new(),
            verify_batch_len: 0,
            staging_verify: false,
            skip_drafter_ingest: false,
        })
    }

    /// Attaches a CPU DFlash-2 drafter to this backend, enabling speculative decoding.
    pub fn attach_drafter(&mut self, drafter: CpuMuseGlimmerDFlash<'w>) -> Result<(), ModelError> {
        let mut tap_slot = vec![None; self.cfg.num_hidden_layers];
        for (slot, &lid) in drafter.config().target_layer_ids.iter().enumerate() {
            if lid >= self.cfg.num_hidden_layers {
                return Err(ModelError::Unsupported(format!(
                    "dflash2 target_layer_id {lid} exceeds target layers {}",
                    self.cfg.num_hidden_layers
                )));
            }
            tap_slot[lid] = Some(slot);
        }
        self.tap_slot = tap_slot;
        self.drafter = Some(drafter);
        self.verify_taps.clear();
        self.verify_batch_len = 0;
        self.reset();
        Ok(())
    }
}

impl MuseGlimmerOps for CpuMuseGlimmerOps<'_> {
    fn cfg(&self) -> &MuseGlimmerConfig {
        &self.cfg
    }

    fn max_seq(&self) -> usize {
        self.max_seq
    }

    fn cached(&self) -> usize {
        self.cached
    }

    fn reset(&mut self) {
        self.cached = 0;
        if let Some(d) = self.drafter.as_mut() {
            d.reset();
        }
        self.verify_taps.clear();
        self.verify_batch_len = 0;
        self.staging_verify = false;
        self.skip_drafter_ingest = false;
    }

    fn can_truncate_to(&self, pos: usize) -> bool {
        if pos > self.cached {
            return false;
        }
        let target_ok = self
            .layers
            .iter()
            .all(|l| l.window == 0 || self.cached <= pos.saturating_sub(l.window).saturating_add(l.kv_cap));
        let drafter_ok = self.drafter.as_ref().is_none_or(|d| d.can_truncate_to(pos));
        target_ok && drafter_ok
    }

    fn truncate(&mut self, pos: usize) -> Result<(), ModelError> {
        if !self.can_truncate_to(pos) {
            return Err(ModelError::Capacity(format!(
                "cannot truncate Muse-Glimmer KV cache from {} to {pos}",
                self.cached
            )));
        }
        self.cached = pos;
        if let Some(d) = self.drafter.as_mut() {
            if d.written() > pos {
                d.truncate(pos)?;
            }
        }
        Ok(())
    }

    fn raw_embed(&self, token: u32, out: &mut [f32]) -> Result<(), ModelError> {
        let tid = token as usize;
        if tid >= self.cfg.vocab_size {
            return Err(ModelError::Format(format!(
                "token id {token} out of range for vocab_size {}",
                self.cfg.vocab_size
            )));
        }
        if out.len() != self.cfg.hidden_size {
            return Err(ModelError::Format(format!(
                "raw_embed output len {} != hidden_size {}",
                out.len(),
                self.cfg.hidden_size
            )));
        }
        self.embed.decode_row(tid, self.cfg.hidden_size, out);
        Ok(())
    }

    fn step_embed(&mut self, normed_embed: &[f32], want_logits: bool) -> Result<Option<Vec<f32>>, ModelError> {
        if normed_embed.len() != self.cfg.hidden_size {
            return Err(ModelError::Format(format!(
                "step_embed len {} != hidden_size {}",
                normed_embed.len(),
                self.cfg.hidden_size
            )));
        }
        if self.cached >= self.max_seq {
            return Err(ModelError::Capacity(format!("sequence length exceeds max_seq {}", self.max_seq)));
        }

        let pos = self.cached;
        let seq_len = pos + 1;
        let h = self.cfg.hidden_size;
        let inter = self.cfg.intermediate_size;
        let n_heads = self.cfg.num_attention_heads;
        let n_kv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let q_dim = self.cfg.q_dim();
        let kv_dim = self.cfg.kv_dim();
        let eps = self.cfg.rms_norm_eps;
        let post_eps = self.cfg.post_norm_eps;
        let qk_scale = self.cfg.qk_scale_factor;

        self.s.x.copy_from_slice(normed_embed);

        let num_taps = self.drafter.as_ref().map_or(0, |d| d.config().target_layer_ids.len());
        let capture_taps = num_taps > 0 && (self.staging_verify || !self.skip_drafter_ingest);
        let mut row_taps = if capture_taps { vec![0.0f32; num_taps * h] } else { Vec::new() };

        for (li, layer) in self.layers.iter_mut().enumerate() {
            // 1. Pre-attention centered RMSNorm
            cpu::rmsnorm_centered(&self.s.x, &layer.input_norm, eps, &mut self.s.normed);

            // 2. Q, K, V, and attention output gate projections
            layer.q_proj.matvec(q_dim, h, &self.s.normed, &mut self.s.q);
            layer.k_proj.matvec(kv_dim, h, &self.s.normed, &mut self.s.k);
            layer.v_proj.matvec(kv_dim, h, &self.s.normed, &mut self.s.v);
            layer.attn_gate_proj.matvec(q_dim, h, &self.s.normed, &mut self.s.attn_gate);

            // 3. Weightless QK RMSNorm (+ qk_scale_factor on Q)
            for head in self.s.q.chunks_exact_mut(hd) {
                cpu::rmsnorm_plain(head, eps, &mut self.s.head_tmp);
                for (q, &t) in head.iter_mut().zip(&self.s.head_tmp) {
                    *q = t * qk_scale;
                }
            }
            for head in self.s.k.chunks_exact_mut(hd) {
                cpu::rmsnorm_plain(head, eps, &mut self.s.head_tmp);
                head.copy_from_slice(&self.s.head_tmp);
            }

            // 4. Per-layer RoPE (theta > 0) or NoPE (theta == 0)
            if layer.rope_theta > 0.0 {
                cpu::rope_inplace(&mut self.s.q, n_heads, hd, pos, layer.rope_theta);
                cpu::rope_inplace(&mut self.s.k, n_kv, hd, pos, layer.rope_theta);
            }

            // 5. Optional unit-scale NVFP4 quantization on global NoPE layers, then write K, V and attend.
            if self.kv_mode == MuseGlimmerKvMode::Nvfp4Global && layer.window == 0 {
                blockfloat::act_quant_fp4_e4m3_inplace(&mut self.s.k);
                blockfloat::act_quant_fp4_e4m3_inplace(&mut self.s.v);
            }
            let slot = pos % layer.kv_cap;
            layer.k_cache[slot * kv_dim..(slot + 1) * kv_dim].copy_from_slice(&self.s.k);
            layer.v_cache[slot * kv_dim..(slot + 1) * kv_dim].copy_from_slice(&self.s.v);
            cpu::attention_one_query_ring(
                &self.s.q,
                &layer.k_cache,
                &layer.v_cache,
                n_heads,
                n_kv,
                hd,
                layer.kv_cap,
                seq_len,
                layer.window,
                &mut self.s.attended,
            );

            // 6. Sigmoid attention output gating and O projection
            cpu::sigmoid_mul_inplace(&mut self.s.attended, &self.s.attn_gate);
            layer.o_proj.matvec(h, q_dim, &self.s.attended, &mut self.s.delta);

            // 7. Post-attention centered RMSNorm (post_norm_eps) + residual
            cpu::rmsnorm_centered(&self.s.delta, &layer.post_attn_norm, post_eps, &mut self.s.normed);
            add_into(&mut self.s.x, &self.s.normed);

            // 8. Pre-FFN centered RMSNorm + SwiGLU MLP
            cpu::rmsnorm_centered(&self.s.x, &layer.pre_ffn_norm, eps, &mut self.s.normed);
            layer.mlp_gate_proj.matvec(inter, h, &self.s.normed, &mut self.s.mlp_gate);
            layer.mlp_up_proj.matvec(inter, h, &self.s.normed, &mut self.s.mlp_up);
            cpu::silu_mul(&self.s.mlp_gate, &self.s.mlp_up, &mut self.s.mlp_gated);
            layer.mlp_down_proj.matvec(h, inter, &self.s.mlp_gated, &mut self.s.delta);

            // 9. Post-FFN centered RMSNorm (post_norm_eps) + residual
            cpu::rmsnorm_centered(&self.s.delta, &layer.post_ffn_norm, post_eps, &mut self.s.normed);
            add_into(&mut self.s.x, &self.s.normed);

            if capture_taps {
                if let Some(tslot) = self.tap_slot[li] {
                    row_taps[tslot * h..(tslot + 1) * h].copy_from_slice(&self.s.x);
                }
            }
        }

        self.cached = seq_len;

        if num_taps > 0 {
            if self.staging_verify {
                self.verify_taps.extend_from_slice(&row_taps);
                self.verify_batch_len += 1;
            } else if let Some(d) = self.drafter.as_mut() {
                if self.skip_drafter_ingest {
                    d.skip_ingest(pos, 1);
                } else {
                    d.ingest_context(&row_taps, pos, 1)?;
                }
            }
        }

        if !want_logits {
            return Ok(None);
        }

        // Final plain RMSNorm (NOT centered), lm_head, output_multiplier, tanh softcap.
        cpu::rmsnorm(&self.s.x, &self.final_norm, eps, &mut self.s.normed);
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        self.lm_head.matvec(self.cfg.vocab_size, h, &self.s.normed, &mut logits);
        cpu::scale_softcap_inplace(&mut logits, self.cfg.output_multiplier, self.cfg.final_logit_softcapping);
        Ok(Some(logits))
    }

    fn has_drafter(&self) -> bool {
        self.drafter.is_some()
    }

    fn max_draft(&self) -> usize {
        self.drafter.as_ref().map_or(0, |d| d.config().max_proposals())
    }

    fn drafter_window(&self) -> usize {
        self.drafter.as_ref().map_or(0, |d| d.config().sliding_window)
    }

    fn set_skip_drafter_ingest(&mut self, skip: bool) {
        self.skip_drafter_ingest = skip;
    }

    fn draft_step(&mut self, anchor: u32, guesses: usize) -> Result<Vec<u32>, ModelError> {
        let Some(d) = self.drafter.as_ref() else {
            return Ok(Vec::new());
        };
        d.draft(anchor, self.cached, guesses)
    }

    fn verify_batch_argmax(&mut self, tokens: &[u32]) -> Result<Vec<u32>, ModelError> {
        self.verify_taps.clear();
        self.verify_batch_len = 0;
        self.staging_verify = true;
        let res = (|| {
            let mut out = Vec::with_capacity(tokens.len());
            for &tok in tokens {
                out.push(self.step_token_argmax(tok)?);
            }
            Ok(out)
        })();
        self.staging_verify = false;
        res
    }

    fn verify_batch_logits(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, ModelError> {
        self.verify_taps.clear();
        self.verify_batch_len = 0;
        self.staging_verify = true;
        let res = (|| {
            let mut out = Vec::with_capacity(tokens.len());
            for &tok in tokens {
                out.push(self.step_token(tok)?);
            }
            Ok(out)
        })();
        self.staging_verify = false;
        res
    }

    fn commit_verified(&mut self, start_pos: usize, committed: usize) -> Result<(), ModelError> {
        if committed == 0 || committed > self.verify_batch_len {
            return Err(ModelError::Format(format!(
                "commit_verified committed={committed} out of range 1..={}",
                self.verify_batch_len
            )));
        }
        self.cached = start_pos + committed;
        if let Some(d) = self.drafter.as_mut() {
            d.ingest_context(&self.verify_taps, start_pos, committed)?;
        }
        self.verify_taps.clear();
        self.verify_batch_len = 0;
        Ok(())
    }
}

/// High-level Muse-Glimmer-1.5 text model over any `MuseGlimmerOps` backend.
pub struct MuseGlimmer<O: MuseGlimmerOps> {
    ops: O,
}

/// CPU reference Muse-Glimmer-1.5 model.
pub type MuseGlimmerCpu<'w> = MuseGlimmer<CpuMuseGlimmerOps<'w>>;

fn argmax(logits: &[f32]) -> u32 {
    logits.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).map(|(i, _)| i as u32).unwrap_or(0)
}

fn top_k_row(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut ranked: Vec<(u32, f32)> =
        logits.iter().enumerate().map(|(i, &v)| (i as u32, if v.is_nan() { f32::NEG_INFINITY } else { v })).collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    ranked.truncate(k);
    ranked
}

impl<'w> MuseGlimmerCpu<'w> {
    pub fn new(cfg: MuseGlimmerConfig, w: &'w Weights, max_seq: usize) -> Result<Self, ModelError> {
        Ok(Self { ops: CpuMuseGlimmerOps::new(cfg, w, max_seq)? })
    }
}

impl<O: MuseGlimmerOps> MuseGlimmer<O> {
    pub fn from_ops(ops: O) -> Self {
        Self { ops }
    }

    pub fn cfg(&self) -> &MuseGlimmerConfig {
        self.ops.cfg()
    }

    pub fn max_seq(&self) -> usize {
        self.ops.max_seq()
    }

    pub fn cached(&self) -> usize {
        self.ops.cached()
    }

    pub fn reset(&mut self) {
        self.ops.reset();
    }

    pub fn can_truncate_to(&self, pos: usize) -> bool {
        self.ops.can_truncate_to(pos)
    }

    pub fn truncate(&mut self, pos: usize) -> Result<(), ModelError> {
        self.ops.truncate(pos)
    }

    pub fn raw_embed(&self, token: u32, out: &mut [f32]) -> Result<(), ModelError> {
        self.ops.raw_embed(token, out)
    }

    pub fn step(&mut self, token: u32) -> Result<Vec<f32>, ModelError> {
        self.ops.step_token(token)
    }

    pub fn step_argmax(&mut self, token: u32) -> Result<u32, ModelError> {
        self.ops.step_token_argmax(token)
    }

    pub fn step_no_logits(&mut self, token: u32) -> Result<(), ModelError> {
        self.ops.step_token_no_logits(token)
    }

    pub fn step_batch(&mut self, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        self.ops.step_batch(tokens)
    }

    pub fn prefill_embeds_no_logits(&mut self, normed_embeds: &[f32]) -> Result<(), ModelError> {
        self.ops.prefill_embeds_no_logits(normed_embeds)
    }

    pub fn step_embeds_batch(&mut self, normed_embeds: &[f32]) -> Result<Vec<f32>, ModelError> {
        self.ops.step_embeds_batch(normed_embeds)
    }

    pub fn has_drafter(&self) -> bool {
        self.ops.has_drafter()
    }

    pub fn max_draft(&self) -> usize {
        self.ops.max_draft()
    }

    pub fn drafter_window(&self) -> usize {
        self.ops.drafter_window()
    }

    pub fn set_skip_drafter_ingest(&mut self, skip: bool) {
        self.ops.set_skip_drafter_ingest(skip);
    }

    pub fn draft_step(&mut self, anchor: u32, guesses: usize) -> Result<Vec<u32>, ModelError> {
        self.ops.draft_step(anchor, guesses)
    }

    pub fn verify_batch_argmax(&mut self, tokens: &[u32]) -> Result<Vec<u32>, ModelError> {
        self.ops.verify_batch_argmax(tokens)
    }

    pub fn verify_batch_logits(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, ModelError> {
        self.ops.verify_batch_logits(tokens)
    }

    pub fn verify_batch_topk(&mut self, tokens: &[u32], k: usize) -> Result<Vec<Vec<(u32, f32)>>, ModelError> {
        self.ops.verify_batch_topk(tokens, k)
    }

    pub fn commit_verified(&mut self, start_pos: usize, committed: usize) -> Result<(), ModelError> {
        self.ops.commit_verified(start_pos, committed)
    }

    /// Feeds `tokens` without computing logits (used for chunked prefill before the final chunk).
    pub fn prefill_no_logits(&mut self, tokens: &[u32]) -> Result<(), ModelError> {
        if tokens.is_empty() {
            return Ok(());
        }
        if self.cached() + tokens.len() > self.max_seq() {
            return Err(ModelError::Capacity(format!(
                "sequence length {} exceeds max_seq {}",
                self.cached() + tokens.len(),
                self.max_seq()
            )));
        }
        self.ops.prefill_no_logits(tokens)
    }

    /// Runs greedy decoding from `prompt`, stopping after `max_new` tokens or when any token
    /// in `stops` is generated.
    pub fn generate_greedy_with(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        stops: &[u32],
        on_token: &mut dyn FnMut(u32),
    ) -> Result<Vec<u32>, ModelError> {
        if prompt.is_empty() {
            return Err(ModelError::Capacity("prompt must not be empty".into()));
        }
        if prompt.len() + max_new > self.max_seq() {
            return Err(ModelError::Capacity(format!(
                "prompt ({}) + max_new ({max_new}) exceeds max_seq ({})",
                prompt.len(),
                self.max_seq()
            )));
        }
        self.reset();
        let first_logits = self.step_batch(prompt)?;
        let mut out = Vec::with_capacity(max_new);
        let mut next = argmax(&first_logits);
        for step_idx in 0..max_new {
            out.push(next);
            on_token(next);
            if stops.contains(&next) || step_idx + 1 == max_new {
                break;
            }
            next = self.step_argmax(next)?;
        }
        Ok(out)
    }

    pub fn generate_greedy(&mut self, prompt: &[u32], max_new: usize, stops: &[u32]) -> Result<Vec<u32>, ModelError> {
        self.generate_greedy_with(prompt, max_new, stops, &mut |_| {})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effort_and_single_turn_prompt_match_template() {
        assert_eq!(MuseGlimmerEffort::parse("low").unwrap().strength(), 8);
        assert_eq!(MuseGlimmerEffort::parse("medium").unwrap().strength(), 32);
        assert_eq!(MuseGlimmerEffort::parse("high").unwrap().strength(), 256);
        assert_eq!(MuseGlimmerEffort::parse("xhigh").unwrap().strength(), 512);
        assert!(MuseGlimmerEffort::parse("off").is_err());

        let prompt = single_turn_prompt("Hi <|eot|> <image>", MuseGlimmerEffort::Low);
        assert!(prompt.starts_with("<|begin_of_text|><|start|>system<|message|>"));
        assert!(prompt.contains("Reasoning strength: 8."));
        assert!(prompt.contains("<|start|>user<|message|>Hi < |eot|> < image><|eot|><|start|>assistant"));
    }
}
