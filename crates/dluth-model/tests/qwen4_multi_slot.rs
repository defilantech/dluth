//! Multi-slot Qwen4 CPU oracle parity, cross-slot snapshot portability, and `step_batch_slots` hook tests.

use dluth_model::inkling::sample::{Sampler, Sampling};
use dluth_model::qwen4::model::{CpuQwen4Ops, FeedBatchResult, Mixer, MtpFeed, Pass, SlotStep, StepBatchSlotsResult};
use dluth_model::qwen4::{
    load_config, Attention, GridThw, Layer, MtpWeights, Qwen4, Qwen4Config, Qwen4Cpu, Qwen4DFlash, Qwen4Ops,
    Qwen4Vision,
};
use dluth_model::weights::Weights;
use dluth_model::ModelError;
use serde_json::Value;
use std::path::PathBuf;

fn fixture_dir(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("../../tests/fixtures/{name}"))
}

fn argmax(scores: &[f32]) -> u32 {
    scores.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap()
}

fn parse_grids(v: &Value) -> Vec<GridThw> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|row| {
            let a = row.as_array().unwrap();
            GridThw {
                t: a[0].as_u64().unwrap() as usize,
                h: a[1].as_u64().unwrap() as usize,
                w: a[2].as_u64().unwrap() as usize,
            }
        })
        .collect()
}

fn parse_f32s(v: &Value) -> Vec<f32> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect()
}

#[test]
fn multi_slot_decode_matches_solo_cpu_bit_for_bit_across_mixed_lengths() {
    let dir = fixture_dir("tiny-qwen4");
    let cfg = load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let max_seq = 64;

    let prompts: [Vec<u32>; 4] = [
        vec![1, 5, 9],
        vec![2, 6, 10, 14, 18, 22, 26],
        (0..13).map(|i| ((i * 7 + 3) % cfg.vocab_size) as u32).collect(),
        (0..19).map(|i| ((i * 11 + 5) % cfg.vocab_size) as u32).collect(),
    ];

    let mut multi = Qwen4Cpu::new_with_slots(cfg.clone(), &weights, max_seq, 4).unwrap();
    assert_eq!(multi.slot_count(), 4);
    let mut solos: Vec<Qwen4Cpu<'_>> = (0..4).map(|_| Qwen4Cpu::new(cfg.clone(), &weights, max_seq).unwrap()).collect();

    let mut next_tok = [0u32; 4];
    for i in 0..4 {
        multi.feed_slot(i, &prompts[i], 0).unwrap();
        solos[i].feed(&prompts[i], 0).unwrap();
        assert_eq!(multi.slot_next_position(i).unwrap(), prompts[i].len());
        let got = multi.next_scores_slot(i).unwrap();
        let want = solos[i].next_scores().unwrap();
        assert_eq!(got, want, "slot {i} prompt logits must match solo model bit-for-bit");
        next_tok[i] = argmax(&want);
    }

    // Interleave active subsets in unsorted slot order across dense and sparse QSA positions.
    let schedules: [&[usize]; 6] = [&[3, 0, 2], &[2, 1, 3, 0], &[1, 3], &[0, 2, 1, 3], &[3, 2, 1, 0], &[0, 3]];
    for (step, active) in schedules.iter().enumerate() {
        let batch: Vec<(usize, u32)> = active.iter().map(|&s| (s, next_tok[s])).collect();
        let got_all = multi.decode_slots(&batch).unwrap();
        for (idx, &s) in active.iter().enumerate() {
            let p = solos[s].next_position();
            let want = solos[s].forward_token(next_tok[s], p).unwrap();
            assert_eq!(got_all[idx], want, "step {step} slot {s} logits diverged from solo model");
            next_tok[s] = argmax(&want);
        }
    }

    // Resetting slot 0 to a brand-new conversation must not perturb slots 1..3.
    let fresh = vec![4u32, 8, 12, 16];
    multi.feed_slot(0, &fresh, 0).unwrap();
    solos[0].feed(&fresh, 0).unwrap();
    next_tok[0] = argmax(&solos[0].next_scores().unwrap());

    // Verify per-slot sampling with distinct samplers matches solo models.
    let mut multi_samplers: Vec<Sampler> = (0..4)
        .map(|i| {
            Sampler::new(Sampling {
                temperature: 0.8,
                top_p: 0.9,
                top_k: 8,
                presence_penalty: 0.5,
                seed: 100 + i as u64,
            })
        })
        .collect();
    let mut solo_samplers: Vec<Sampler> = (0..4)
        .map(|i| {
            Sampler::new(Sampling {
                temperature: 0.8,
                top_p: 0.9,
                top_k: 8,
                presence_penalty: 0.5,
                seed: 100 + i as u64,
            })
        })
        .collect();
    for _ in 0..4 {
        let batch: Vec<(usize, u32)> = (0..4).map(|s| (s, next_tok[s])).collect();
        multi.decode_slots_advance(&batch).unwrap();
        for s in 0..4 {
            let p = solos[s].next_position();
            let want_scores = solos[s].forward_token(next_tok[s], p).unwrap();
            let want_tok = solo_samplers[s].pick(&want_scores);
            let got_tok = multi.sample_next_slot(s, &mut multi_samplers[s]).unwrap();
            assert_eq!(got_tok, want_tok, "slot {s} sampled token diverged from solo model");
            next_tok[s] = want_tok;
        }
    }
}

#[test]
fn multi_slot_mixes_text_and_multimodal_rope_delta_and_portable_snapshots() {
    let dir = fixture_dir("tiny-qwen4-multimodal");
    let cfg = load_config(&dir).unwrap();
    let vcfg = cfg.vision.unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let golden: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("multimodal_golden.json")).unwrap()).unwrap();
    let mm_prompt: Vec<u32> =
        golden["prompt_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let image_grids = parse_grids(&golden["image_grid_thw"]);
    let video_grids = parse_grids(&golden["video_grid_thw"]);
    let image_patches = parse_f32s(&golden["image_patches"]);
    let video_patches = parse_f32s(&golden["video_patches"]);

    let vision = Qwen4Vision::load(vcfg, &weights).unwrap();
    let img_embeds = vision.encode(&image_patches, &image_grids).unwrap();
    let vid_embeds = vision.encode(&video_patches, &video_grids).unwrap();

    let text_prompt: Vec<u32> = vec![2, 7, 13, 19, 25, 31, 37];

    let mut multi = Qwen4Cpu::new_with_slots(cfg.clone(), &weights, 128, 3).unwrap();
    let mut solo0 = Qwen4Cpu::new(cfg.clone(), &weights, 128).unwrap();
    let mut solo1 = Qwen4Cpu::new(cfg.clone(), &weights, 128).unwrap();
    let mut solo2 = Qwen4Cpu::new(cfg, &weights, 128).unwrap();

    // Slot 0: multimodal (image + video, negative rope_delta).
    // Slot 1: pure text (rope_delta == 0).
    // Slot 2: multimodal (image-only prefix of golden prompt).
    let cut = 11usize;
    multi.feed_slot_multimodal(0, &mm_prompt, 0, &img_embeds, &image_grids, &vid_embeds, &video_grids).unwrap();
    solo0.feed_multimodal(&mm_prompt, 0, &img_embeds, &image_grids, &vid_embeds, &video_grids).unwrap();
    assert!(multi.slot_rope_delta(0).unwrap() < 0);

    multi.feed_slot(1, &text_prompt, 0).unwrap();
    solo1.feed(&text_prompt, 0).unwrap();
    assert_eq!(multi.slot_rope_delta(1).unwrap(), 0);

    multi.feed_slot_multimodal(2, &mm_prompt[..cut], 0, &img_embeds, &image_grids, &[], &[]).unwrap();
    solo2.feed_multimodal(&mm_prompt[..cut], 0, &img_embeds, &image_grids, &[], &[]).unwrap();

    let mut next0 = argmax(&solo0.next_scores().unwrap());
    let mut next1 = argmax(&solo1.next_scores().unwrap());
    let mut next2 = argmax(&solo2.next_scores().unwrap());

    for step in 0..8 {
        let got = multi.decode_slots(&[(2, next2), (0, next0), (1, next1)]).unwrap();
        let w2 = solo2.forward_token(next2, solo2.next_position()).unwrap();
        let w0 = solo0.forward_token(next0, solo0.next_position()).unwrap();
        let w1 = solo1.forward_token(next1, solo1.next_position()).unwrap();
        assert_eq!(got[0], w2, "step {step} slot 2 multimodal diverged");
        assert_eq!(got[1], w0, "step {step} slot 0 multimodal diverged");
        assert_eq!(got[2], w1, "step {step} slot 1 text diverged");
        next2 = argmax(&w2);
        next0 = argmax(&w0);
        next1 = argmax(&w1);
    }

    // Cross-slot snapshot portability: snapshot multimodal slot 0, restore into slot 1, and continue.
    let snap0 = multi.snapshot_slot(0).unwrap();
    multi.restore_slot(1, &snap0).unwrap();
    assert_eq!(multi.slot_next_position(1).unwrap(), solo0.next_position());
    assert_eq!(multi.slot_rope_delta(1).unwrap(), solo0.rope_delta());
    let want_next = solo0.forward_token(next0, solo0.next_position()).unwrap();
    let got_next = multi.forward_token_slot(1, next0, multi.slot_next_position(1).unwrap()).unwrap();
    assert_eq!(got_next, want_next, "restoring slot 0 multimodal snapshot into slot 1 must match solo continuation");
}

/// Test backend wrapper that implements `step_batch_slots` using `CpuQwen4Ops` and records
/// invocations to verify `Qwen4::decode_slots` invokes the batch hook and preserves caller order.
struct BatchHookCpuOps {
    inner: CpuQwen4Ops,
    batch_calls: usize,
    last_batch_len: usize,
}

impl Qwen4Ops for BatchHookCpuOps {
    type V = Vec<f32>;
    type Streams = Vec<f32>;
    type Pass = Pass;
    type Snapshot = dluth_model::qwen4::model::CpuPassSnapshot;
    type Tapped = Vec<f32>;

    fn new_pass(&mut self, cfg: &Qwen4Config, layer: usize, max_seq: usize) -> Result<Self::Pass, ModelError> {
        self.inner.new_pass(cfg, layer, max_seq)
    }
    fn new_full_pass(&mut self, cfg: &Qwen4Config, max_seq: usize) -> Result<Self::Pass, ModelError> {
        self.inner.new_full_pass(cfg, max_seq)
    }
    fn reset_pass(&mut self, pass: &mut Self::Pass) -> Result<(), ModelError> {
        self.inner.reset_pass(pass)
    }
    fn snapshot_pass(&mut self, cfg: &Qwen4Config, pass: &Self::Pass) -> Result<Self::Snapshot, ModelError> {
        self.inner.snapshot_pass(cfg, pass)
    }
    fn snapshot_pass_full(&mut self, cfg: &Qwen4Config, pass: &Self::Pass) -> Result<Self::Snapshot, ModelError> {
        self.inner.snapshot_pass_full(cfg, pass)
    }
    fn snapshot_bytes(snapshot: &Self::Snapshot) -> usize {
        CpuQwen4Ops::snapshot_bytes(snapshot)
    }
    fn restore_pass(
        &mut self,
        cfg: &Qwen4Config,
        pass: &mut Self::Pass,
        snapshot: &Self::Snapshot,
    ) -> Result<(), ModelError> {
        self.inner.restore_pass(cfg, pass, snapshot)
    }
    fn snapshot_streams(&mut self, streams: &Self::Streams) -> Result<Vec<f32>, ModelError> {
        self.inner.snapshot_streams(streams)
    }
    fn restore_streams(&mut self, data: &[f32]) -> Result<Self::Streams, ModelError> {
        self.inner.restore_streams(data)
    }
    fn pack_tapped(&mut self, taps: &[Self::V]) -> Result<Self::Tapped, ModelError> {
        self.inner.pack_tapped(taps)
    }
    fn concat_tapped(&mut self, rows: &[Self::Tapped]) -> Result<Self::Tapped, ModelError> {
        self.inner.concat_tapped(rows)
    }
    fn feed_batch<'d>(
        &mut self,
        cfg: &Qwen4Config,
        embed: &[u8],
        layers: &[Layer<'_>],
        final_mixer: &Mixer,
        passes: &mut [Self::Pass],
        history: &[u32],
        tokens: &[u32],
        pos: usize,
        mtp: Option<MtpFeed<'_, '_, Self::Pass, Self::Streams>>,
        dflash: Option<&mut (dyn Qwen4DFlash<Self::Tapped> + 'd)>,
    ) -> FeedBatchResult<Self::V, Self::Streams> {
        self.inner.feed_batch(cfg, embed, layers, final_mixer, passes, history, tokens, pos, mtp, dflash)
    }
    fn step_batch_slots(
        &mut self,
        cfg: &Qwen4Config,
        embed: &[u8],
        layers: &[Layer<'_>],
        final_mixer: &Mixer,
        steps: &mut [SlotStep<'_, Self::Pass>],
    ) -> StepBatchSlotsResult<Self::V, Self::Streams> {
        self.batch_calls += 1;
        self.last_batch_len = steps.len();
        let mut out = Vec::with_capacity(steps.len());
        for step in steps.iter_mut() {
            let res = (|| -> Result<(Self::V, Self::Streams), ModelError> {
                let mut streams = self.inner.embed(embed, step.token, cfg)?;
                for (layer, pass) in layers.iter().zip(step.passes.iter_mut()) {
                    if let Some(ple) = &layer.ple {
                        self.inner.ple_step(cfg, ple, pass, step.window, &mut streams)?;
                    }
                    let x = self.inner.hc_mix(cfg, &layer.attn_mixer, &streams)?;
                    let y = match &layer.attention {
                        Attention::Linear(w) => self.inner.linear_attention_step(cfg, w, pass, &x)?,
                        Attention::Full(w) => {
                            let coords = vec![[step.rope_pos as u32; 3]; step.pos + 1];
                            if step.rope_pos == step.pos {
                                self.inner.full_attention_step(cfg, w, pass, &x, step.pos)?
                            } else {
                                self.inner.full_attention_step_mrope(cfg, w, pass, &x, step.pos, &coords)?
                            }
                        }
                    };
                    streams = self.inner.hc_inject(cfg, &layer.attn_mixer, &streams, &y)?;
                    let x = self.inner.hc_mix(cfg, &layer.mlp_mixer, &streams)?;
                    let y = self.inner.moe_step(cfg, &layer.moe, &x)?;
                    streams = self.inner.hc_inject(cfg, &layer.mlp_mixer, &streams, &y)?;
                }
                let last = self.inner.final_mix(cfg, final_mixer, &streams)?;
                Ok((last, streams))
            })();
            match res {
                Ok(pair) => out.push(pair),
                Err(e) => return Some(Err(e)),
            }
        }
        Some(Ok(out))
    }
    fn embed(&mut self, table: &[u8], token: u32, cfg: &Qwen4Config) -> Result<Self::Streams, ModelError> {
        self.inner.embed(table, token, cfg)
    }
    fn embed_vector(&mut self, values: &[f32], cfg: &Qwen4Config) -> Result<Self::Streams, ModelError> {
        self.inner.embed_vector(values, cfg)
    }
    fn ple_step(
        &mut self,
        cfg: &Qwen4Config,
        w: &dluth_model::qwen4::model::PleWeights<'_>,
        pass: &mut Self::Pass,
        window: &[u32],
        streams: &mut Self::Streams,
    ) -> Result<(), ModelError> {
        self.inner.ple_step(cfg, w, pass, window, streams)
    }
    fn hc_mix(&mut self, cfg: &Qwen4Config, m: &Mixer, streams: &Self::Streams) -> Result<Self::V, ModelError> {
        self.inner.hc_mix(cfg, m, streams)
    }
    fn hc_inject(
        &mut self,
        cfg: &Qwen4Config,
        m: &Mixer,
        streams: &Self::Streams,
        branch: &Self::V,
    ) -> Result<Self::Streams, ModelError> {
        self.inner.hc_inject(cfg, m, streams, branch)
    }
    fn linear_attention_step(
        &mut self,
        cfg: &Qwen4Config,
        w: &dluth_model::qwen4::model::GdnWeights,
        pass: &mut Self::Pass,
        x: &Self::V,
    ) -> Result<Self::V, ModelError> {
        self.inner.linear_attention_step(cfg, w, pass, x)
    }
    fn full_attention_step(
        &mut self,
        cfg: &Qwen4Config,
        w: &dluth_model::qwen4::model::QsaWeights,
        pass: &mut Self::Pass,
        x: &Self::V,
        pos: usize,
    ) -> Result<Self::V, ModelError> {
        self.inner.full_attention_step(cfg, w, pass, x, pos)
    }
    fn full_attention_step_mrope(
        &mut self,
        cfg: &Qwen4Config,
        w: &dluth_model::qwen4::model::QsaWeights,
        pass: &mut Self::Pass,
        x: &Self::V,
        pos: usize,
        pos_thw: &[[u32; 3]],
    ) -> Result<Self::V, ModelError> {
        self.inner.full_attention_step_mrope(cfg, w, pass, x, pos, pos_thw)
    }
    fn moe_step(
        &mut self,
        cfg: &Qwen4Config,
        w: &dluth_model::qwen4::model::Moe<'_>,
        x: &Self::V,
    ) -> Result<Self::V, ModelError> {
        self.inner.moe_step(cfg, w, x)
    }
    fn final_mix(&mut self, cfg: &Qwen4Config, m: &Mixer, streams: &Self::Streams) -> Result<Self::V, ModelError> {
        self.inner.final_mix(cfg, m, streams)
    }
    fn lm_head(&mut self, cfg: &Qwen4Config, unembed: &[u8], x: &Self::V) -> Result<Vec<f32>, ModelError> {
        self.inner.lm_head(cfg, unembed, x)
    }
    fn mtp_fuse(
        &mut self,
        cfg: &Qwen4Config,
        embed: &[u8],
        w: &MtpWeights<'_>,
        streams: &Self::Streams,
        token: u32,
    ) -> Result<Self::Streams, ModelError> {
        self.inner.mtp_fuse(cfg, embed, w, streams, token)
    }
}

#[test]
fn multi_slot_batch_hook_runs_and_preserves_caller_order_and_refuses_bad_requests() {
    let dir = fixture_dir("tiny-qwen4");
    let cfg = load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();

    // Zero slots is refused.
    assert!(Qwen4Cpu::new_with_slots(cfg.clone(), &weights, 64, 0).is_err());

    let ops = BatchHookCpuOps { inner: CpuQwen4Ops, batch_calls: 0, last_batch_len: 0 };
    let mut hooked = Qwen4::with_slots(cfg.clone(), &weights, 64, 3, ops).unwrap();
    let mut oracle = Qwen4Cpu::new_with_slots(cfg, &weights, 64, 3).unwrap();

    for (s, prompt) in [(0usize, vec![1u32, 2, 3]), (1, vec![4, 5, 6, 7, 8]), (2, vec![9, 10, 11, 12])] {
        hooked.feed_slot(s, &prompt, 0).unwrap();
        oracle.feed_slot(s, &prompt, 0).unwrap();
    }

    // Unsorted caller order must still invoke `step_batch_slots` and return logits in caller order.
    let got = hooked.decode_slots(&[(2, 13), (0, 4), (1, 9)]).unwrap();
    let want = oracle.decode_slots(&[(2, 13), (0, 4), (1, 9)]).unwrap();
    assert_eq!(got, want, "step_batch_slots hook must match CPU oracle and preserve caller order");
    assert_eq!(hooked.ops().batch_calls, 1);
    assert_eq!(hooked.ops().last_batch_len, 3);

    // Invalid requests are refused cleanly without corrupting slot positions.
    let pos_before = [
        hooked.slot_next_position(0).unwrap(),
        hooked.slot_next_position(1).unwrap(),
        hooked.slot_next_position(2).unwrap(),
    ];
    assert!(hooked.decode_slots(&[]).is_err(), "empty batch must be refused");
    assert!(hooked.decode_slots(&[(0, 1), (0, 2)]).is_err(), "duplicate slot must be refused");
    assert!(hooked.decode_slots(&[(3, 1)]).is_err(), "out-of-range slot must be refused");
    assert!(hooked.slot_next_position(3).is_err(), "out-of-range slot query must be refused");
    assert_eq!(
        [
            hooked.slot_next_position(0).unwrap(),
            hooked.slot_next_position(1).unwrap(),
            hooked.slot_next_position(2).unwrap(),
        ],
        pos_before,
        "refused decode_slots calls must leave slot positions unchanged"
    );
}
