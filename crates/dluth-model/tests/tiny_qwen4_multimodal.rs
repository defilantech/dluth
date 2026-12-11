//! End-to-end multimodal Qwen4 CPU parity tests (vision encoder + 3D interleaved mRoPE +
//! QSA block-start mRoPE + PLE raw-token preservation + `rope_delta` decode continuation)
//! against HuggingFace `Qwen4MoeForConditionalGeneration` (`tests/fixtures/tiny-qwen4-multimodal/`).

use dluth_kernels::vision::GridThw;
use dluth_model::qwen4::{
    compute_rope_index, load_config, load_image_preprocessor_config, load_video_preprocessor_config, patchify_rgb,
    patchify_video_rgb, preprocess_rgb, preprocess_sampled_rgb_frames, resize_rgb_bicubic, smart_resize,
    smart_resize_video, Qwen4Cpu, Qwen4ImagePreprocessorConfig, Qwen4VideoPreprocessorConfig, Qwen4Vision,
};
use dluth_model::weights::Weights;
use dluth_model::ModelError;
use serde_json::Value;
use std::path::PathBuf;

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-qwen4-multimodal")
}

fn parse_grids(val: &Value) -> Vec<GridThw> {
    val.as_array()
        .unwrap()
        .iter()
        .map(|g| {
            let a = g.as_array().unwrap();
            GridThw {
                t: a[0].as_u64().unwrap() as usize,
                h: a[1].as_u64().unwrap() as usize,
                w: a[2].as_u64().unwrap() as usize,
            }
        })
        .collect()
}

fn parse_f32s(val: &Value) -> Vec<f32> {
    val.as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect()
}

fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f32 = logits.iter().map(|&x| (x - max).exp()).sum();
    let log_sum = max + sum_exp.ln();
    logits.iter().map(|&x| x - log_sum).collect()
}

fn argmax(logits: &[f32]) -> u32 {
    logits.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).map(|(i, _)| i as u32).unwrap()
}

#[test]
fn tiny_qwen4_multimodal_matches_pytorch_reference() {
    let dir = fixture_dir();
    let cfg = load_config(&dir).expect("load tiny-qwen4-multimodal config");
    let vcfg = cfg.vision.expect("vision_config must be present");
    let weights = Weights::open_dir(&dir).expect("open weights");
    let vision = Qwen4Vision::load(vcfg, &weights).expect("load vision encoder");
    let mut model = Qwen4Cpu::new(cfg.clone(), &weights, 64).expect("create Qwen4Cpu");

    let golden: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("multimodal_golden.json")).unwrap()).unwrap();
    let prompt_ids: Vec<u32> =
        golden["prompt_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let image_grids = parse_grids(&golden["image_grid_thw"]);
    let video_grids = parse_grids(&golden["video_grid_thw"]);
    let image_patches = parse_f32s(&golden["image_patches"]);
    let video_patches = parse_f32s(&golden["video_patches"]);
    let want_positions: Vec<[u32; 3]> = golden["position_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| {
            let a = p.as_array().unwrap();
            [a[0].as_u64().unwrap() as u32, a[1].as_u64().unwrap() as u32, a[2].as_u64().unwrap() as u32]
        })
        .collect();
    let want_delta = golden["rope_delta"].as_i64().unwrap();
    let want_generated: Vec<u32> =
        golden["generated_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let want_top5 = golden["top5"].as_array().unwrap();

    // 1. Verify prompt exercises sparse QSA indexing (prompt length > indexer_budget).
    assert!(prompt_ids.len() > cfg.indexer_budget);

    // 2. Verify compute_rope_index matches HuggingFace get_rope_index bit-for-bit.
    let rope_idx = compute_rope_index(&prompt_ids, &vcfg, &image_grids, &video_grids, 0).expect("compute_rope_index");
    assert_eq!(rope_idx.positions, want_positions, "3D position_ids mismatch");
    let got_delta = rope_idx.max_pos as i64 + 1 - prompt_ids.len() as i64;
    assert_eq!(got_delta, want_delta, "rope_delta mismatch");

    // 3. Encode image and video patches through CPU ViT and feed into Qwen4Cpu.
    let image_embeds = vision.encode(&image_patches, &image_grids).expect("encode image");
    let video_embeds = vision.encode(&video_patches, &video_grids).expect("encode video");
    model
        .feed_multimodal(&prompt_ids, 0, &image_embeds, &image_grids, &video_embeds, &video_grids)
        .expect("feed_multimodal");
    assert_eq!(model.rope_delta(), want_delta);
    assert_eq!(model.pos_thw(), want_positions.as_slice());

    // 4. Verify 4 greedy decode steps match HuggingFace top-1 tokens and top-5 logprobs.
    // Measured max top-5 logprob error is 1.57e-5; 1e-4 leaves comfortable margin.
    let tol = 1e-4f32;
    let mut max_err = 0.0f32;
    let mut logits = model.next_scores().expect("prompt logits");
    for (step, (&want_tok, top_entry)) in want_generated.iter().zip(want_top5).enumerate() {
        let got_tok = argmax(&logits);
        assert_eq!(got_tok, want_tok, "step {step}: top-1 token mismatch (got {got_tok}, want {want_tok})");
        let lps = log_softmax(&logits);
        let ids: Vec<usize> =
            top_entry["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        let ref_lps: Vec<f32> =
            top_entry["logprobs"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        for (rank, (&id, &want_lp)) in ids.iter().zip(&ref_lps).enumerate() {
            let err = (lps[id] - want_lp).abs();
            max_err = max_err.max(err);
            assert!(
                err <= tol,
                "step {step} rank {rank} token {id}: logprob {} vs {want_lp} (err {err}, tol {tol})",
                lps[id]
            );
        }
        if step + 1 < want_generated.len() {
            let pos = prompt_ids.len() + step;
            logits = model.forward_token(want_tok, pos).expect("decode step");
            let expected_coord = (pos as i64 + want_delta) as u32;
            assert_eq!(model.pos_thw()[pos], [expected_coord; 3]);
        }
    }
    eprintln!("tiny_qwen4_multimodal max top-5 logprob err: {max_err:.3e}");
}

#[test]
fn multimodal_snapshot_restore_and_multi_turn_match_single_pass() {
    let dir = fixture_dir();
    let cfg = load_config(&dir).unwrap();
    let vcfg = cfg.vision.unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let vision = Qwen4Vision::load(vcfg, &weights).unwrap();

    let golden: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("multimodal_golden.json")).unwrap()).unwrap();
    let prompt_ids: Vec<u32> =
        golden["prompt_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let image_grids = parse_grids(&golden["image_grid_thw"]);
    let video_grids = parse_grids(&golden["video_grid_thw"]);
    let image_embeds = vision.encode(&parse_f32s(&golden["image_patches"]), &image_grids).unwrap();
    let video_embeds = vision.encode(&parse_f32s(&golden["video_patches"]), &video_grids).unwrap();

    // Whole prompt in one call.
    let mut single = Qwen4Cpu::new(cfg.clone(), &weights, 64).unwrap();
    single.feed_multimodal(&prompt_ids, 0, &image_embeds, &image_grids, &video_embeds, &video_grids).unwrap();
    let want_prompt_logits = single.next_scores().unwrap();
    let next_tok = argmax(&want_prompt_logits);
    let want_next_logits = single.forward_token(next_tok, prompt_ids.len()).unwrap();

    // Split between the image segment (first 11 tokens: [3, 5, vs, im*6, ve, 7]) and the video tail,
    // snapshotting at the boundary, clobbering live state with text, restoring, and continuing.
    let cut = 11usize;
    let mut multi = Qwen4Cpu::new(cfg.clone(), &weights, 64).unwrap();
    multi.feed_multimodal(&prompt_ids[..cut], 0, &image_embeds, &image_grids, &[], &[]).unwrap();
    let snap = multi.snapshot().unwrap();
    assert_eq!(snap.position(), cut);
    assert!(snap.byte_size() >= cut * 12);

    // Clobber live caches with an unrelated pure-text sequence.
    multi.feed(&[4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], 0).unwrap();
    assert_eq!(multi.rope_delta(), 0);
    assert!(multi.pos_thw().is_empty());

    // Restore snapshot and feed turn 2 (the video + trailing text).
    multi.restore(&snap).unwrap();
    assert_eq!(multi.next_position(), cut);
    assert_eq!(multi.rope_delta(), -3);
    multi.feed_multimodal(&prompt_ids[cut..], cut, &[], &[], &video_embeds, &video_grids).unwrap();
    assert_eq!(multi.rope_delta(), -7);
    assert_eq!(multi.next_scores().unwrap(), want_prompt_logits);
    assert_eq!(multi.forward_token(next_tok, prompt_ids.len()).unwrap(), want_next_logits);
    assert_eq!(multi.pos_thw(), single.pos_thw());
}

#[test]
fn multimodal_speculative_verify_matches_single_step_decode() {
    let dir = fixture_dir();
    let cfg = load_config(&dir).unwrap();
    let vcfg = cfg.vision.unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let vision = Qwen4Vision::load(vcfg, &weights).unwrap();

    let golden: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("multimodal_golden.json")).unwrap()).unwrap();
    let prompt_ids: Vec<u32> =
        golden["prompt_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let image_grids = parse_grids(&golden["image_grid_thw"]);
    let video_grids = parse_grids(&golden["video_grid_thw"]);
    let image_embeds = vision.encode(&parse_f32s(&golden["image_patches"]), &image_grids).unwrap();
    let video_embeds = vision.encode(&parse_f32s(&golden["video_patches"]), &video_grids).unwrap();

    let mut plain = Qwen4Cpu::new(cfg.clone(), &weights, 64).unwrap();
    plain.feed_multimodal(&prompt_ids, 0, &image_embeds, &image_grids, &video_embeds, &video_grids).unwrap();
    let mut plain_seq = prompt_ids.clone();
    let mut logits = plain.next_scores().unwrap();
    for step in 0..4 {
        let tok = argmax(&logits);
        plain_seq.push(tok);
        if step + 1 < 4 {
            logits = plain.forward_token(tok, prompt_ids.len() + step).unwrap();
        }
    }

    let mut drafted = Qwen4Cpu::new(cfg, &weights, 64).unwrap();
    drafted.feed_multimodal(&prompt_ids, 0, &image_embeds, &image_grids, &video_embeds, &video_grids).unwrap();
    let mut drafted_seq = prompt_ids.clone();
    let mut proposal_step = 0usize;
    let stats = drafted
        .continue_with_proposer(
            &mut drafted_seq,
            4,
            u32::MAX,
            2,
            &mut |_, room| {
                proposal_step += 1;
                // First sweep: propose one right token and one wrong token to force partial rollback.
                if proposal_step == 1 {
                    vec![plain_seq[prompt_ids.len() + 1], 0].into_iter().take(room).collect()
                } else {
                    vec![0; room]
                }
            },
            &mut argmax,
            &mut |_| true,
        )
        .unwrap();
    assert_eq!(drafted_seq, plain_seq);
    assert_eq!(stats.accepted, 1);
    assert_eq!(drafted.pos_thw(), plain.pos_thw());
    assert_eq!(drafted.next_scores().unwrap(), plain.next_scores().unwrap());
}

#[test]
fn multimodal_refuses_invalid_inputs_and_text_only_model() {
    // Text-only fixture refuses feed_multimodal.
    let text_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-qwen4");
    let text_cfg = load_config(&text_dir).unwrap();
    let text_weights = Weights::open_dir(&text_dir).unwrap();
    let mut text_model = Qwen4Cpu::new(text_cfg, &text_weights, 32).unwrap();
    let err = text_model.feed_multimodal(&[3, 4], 0, &[], &[], &[], &[]).unwrap_err();
    assert!(matches!(err, ModelError::Unsupported(_)), "{err:?}");

    // Multimodal fixture refuses wrong image/video embedding lengths.
    let dir = fixture_dir();
    let cfg = load_config(&dir).unwrap();
    let vcfg = cfg.vision.unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let mut model = Qwen4Cpu::new(cfg.clone(), &weights, 64).unwrap();
    let im = vcfg.image_token_id;
    let vd = vcfg.video_token_id;
    let err = model
        .feed_multimodal(&[3, im, im, im, im, 4], 0, &[0.0; 10], &[GridThw { t: 1, h: 4, w: 4 }], &[], &[])
        .unwrap_err();
    assert!(matches!(err, ModelError::Format(_)), "{err:?}");
    let err = model
        .feed_multimodal(&[3, vd, vd, vd, vd, 4], 0, &[], &[], &[0.0; 10], &[GridThw { t: 1, h: 4, w: 4 }])
        .unwrap_err();
    assert!(matches!(err, ModelError::Format(_)), "{err:?}");

    // Multimodal config with mismatched mrope_section sum is refused.
    let mut doc: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    doc["text_config"]["rope_parameters"]["mrope_section"] = serde_json::json!([1, 1, 1]);
    let tmp = std::env::temp_dir().join(format!("dluth-qwen4-mm-cfg-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    std::fs::write(tmp.join("config.json"), doc.to_string()).unwrap();
    let err = load_config(&tmp).unwrap_err();
    assert!(matches!(err, ModelError::Unsupported(_)), "{err:?}");
    assert!(err.to_string().contains("mrope_section"), "{err}");
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn image_preprocess_matches_pytorch_reference() {
    let dir = fixture_dir();
    let golden: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("image_preprocess_golden.json")).unwrap()).unwrap();
    let patch_size = golden["patch_size"].as_u64().unwrap() as usize;
    let temporal_patch_size = golden["temporal_patch_size"].as_u64().unwrap() as usize;
    let merge_size = golden["merge_size"].as_u64().unwrap() as usize;
    let mean = parse_f32s(&golden["image_mean"]);
    let std = parse_f32s(&golden["image_std"]);

    for (idx, case) in golden["cases"].as_array().unwrap().iter().enumerate() {
        let w = case["width"].as_u64().unwrap() as usize;
        let h = case["height"].as_u64().unwrap() as usize;
        let min_pixels = case["min_pixels"].as_u64().unwrap() as usize;
        let max_pixels = case["max_pixels"].as_u64().unwrap() as usize;
        let want_rh = case["resized_height"].as_u64().unwrap() as usize;
        let want_rw = case["resized_width"].as_u64().unwrap() as usize;
        let want_grid_arr = case["grid_thw"].as_array().unwrap();
        let want_grid = GridThw {
            t: want_grid_arr[0].as_u64().unwrap() as usize,
            h: want_grid_arr[1].as_u64().unwrap() as usize,
            w: want_grid_arr[2].as_u64().unwrap() as usize,
        };
        let rgb: Vec<u8> = case["rgb"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u8).collect();
        let want_resized: Vec<u8> =
            case["resized_rgb"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u8).collect();
        let want_patches = parse_f32s(&case["patches"]);

        let cfg = Qwen4ImagePreprocessorConfig {
            min_pixels,
            max_pixels,
            patch_size,
            temporal_patch_size,
            merge_size,
            image_mean: [mean[0], mean[1], mean[2]],
            image_std: [std[0], std[1], std[2]],
            rescale_factor: 1.0 / 255.0,
        };

        // 1. smart_resize must match bit-for-bit.
        let (rh, rw) = smart_resize(h, w, cfg.factor(), min_pixels, max_pixels).unwrap();
        assert_eq!((rh, rw), (want_rh, want_rw), "case {idx}: smart_resize mismatch");

        // 2. Separable antialiased bicubic must match PyTorch F.interpolate(uint8) within 1 LSB.
        let got_resized = resize_rgb_bicubic(&rgb, w, h, rw, rh).unwrap();
        let max_u8_diff =
            got_resized.iter().zip(&want_resized).map(|(&a, &b)| (a as i32 - b as i32).abs()).max().unwrap_or(0);
        assert!(max_u8_diff <= 1, "case {idx}: bicubic max uint8 diff {max_u8_diff} > 1");

        // 3. Patchify + normalization on the exact resized pixels must match PyTorch to < 1e-6.
        let exact_patch = patchify_rgb(&want_resized, rw, rh, &cfg).unwrap();
        assert_eq!(exact_patch.grid, want_grid);
        assert_eq!(exact_patch.patches.len(), want_patches.len());
        let max_patch_err =
            exact_patch.patches.iter().zip(&want_patches).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_patch_err < 1e-6, "case {idx}: patchify max err {max_patch_err}");

        // 4. Full preprocess_rgb (resize + normalize + patchify) stays within 1 uint8 LSB (2/255).
        let full = preprocess_rgb(&rgb, w, h, &cfg).unwrap();
        assert_eq!(full.grid, want_grid);
        let max_full_err = full.patches.iter().zip(&want_patches).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
        let lsb_tol = (1.0 / 255.0) / std[0] + 1e-5;
        assert!(max_full_err <= lsb_tol, "case {idx}: preprocess_rgb max err {max_full_err} > {lsb_tol}");
        eprintln!("image preprocess case {idx} ({w}x{h} -> {rw}x{rh}): u8 diff={max_u8_diff}, patch err={max_patch_err:.3e}, full err={max_full_err:.3e}");
    }
}

#[test]
fn preprocessor_config_loads_qwen4_layout_and_refuses_unsupported() {
    let dir = fixture_dir();
    let cfg = load_config(&dir).unwrap();
    let vis = cfg.vision.unwrap();
    // Absent preprocessor_config.json returns defaults matching vision_config.
    let def = load_image_preprocessor_config(&dir, &vis).unwrap();
    assert_eq!((def.patch_size, def.temporal_patch_size, def.merge_size), (4, 2, 2));

    let tmp = std::env::temp_dir().join(format!("dluth-qwen4-prep-cfg-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let valid = serde_json::json!({
        "size": { "shortest_edge": 64, "longest_edge": 1024 },
        "patch_size": 4,
        "temporal_patch_size": 2,
        "merge_size": 2,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5]
    });
    std::fs::write(tmp.join("preprocessor_config.json"), valid.to_string()).unwrap();
    let loaded = load_image_preprocessor_config(&tmp, &vis).unwrap();
    assert_eq!((loaded.min_pixels, loaded.max_pixels), (64, 1024));
    let capped = loaded.with_max_pixels(256).unwrap();
    assert_eq!(capped.max_pixels, 256);
    assert!(matches!(loaded.with_max_pixels(32), Err(ModelError::Unsupported(_))));

    // Refuses patch_size mismatch and disabled normalization.
    let mut bad = valid.clone();
    bad["patch_size"] = serde_json::json!(16);
    std::fs::write(tmp.join("preprocessor_config.json"), bad.to_string()).unwrap();
    assert!(matches!(load_image_preprocessor_config(&tmp, &vis), Err(ModelError::Unsupported(_))));

    let mut bad = valid;
    bad["do_normalize"] = serde_json::json!(false);
    std::fs::write(tmp.join("preprocessor_config.json"), bad.to_string()).unwrap();
    assert!(matches!(load_image_preprocessor_config(&tmp, &vis), Err(ModelError::Unsupported(_))));
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn video_preprocess_matches_pytorch_reference() {
    let dir = fixture_dir();
    let cfg_full = load_config(&dir).unwrap();
    let vis = cfg_full.vision.unwrap();
    let vprep = load_video_preprocessor_config(&dir, &vis).unwrap();
    assert_eq!((vprep.min_pixels, vprep.max_pixels, vprep.patch_size), (128, 4096, 4));

    let golden: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("video_preprocess_golden.json")).unwrap()).unwrap();
    let patch_size = golden["patch_size"].as_u64().unwrap() as usize;
    let temporal_patch_size = golden["temporal_patch_size"].as_u64().unwrap() as usize;
    let merge_size = golden["merge_size"].as_u64().unwrap() as usize;
    let mean = parse_f32s(&golden["image_mean"]);
    let std = parse_f32s(&golden["image_std"]);

    for (idx, case) in golden["cases"].as_array().unwrap().iter().enumerate() {
        let num_frames = case["num_frames"].as_u64().unwrap() as usize;
        let w = case["width"].as_u64().unwrap() as usize;
        let h = case["height"].as_u64().unwrap() as usize;
        let frame_indices: Vec<usize> =
            case["frame_indices"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        let source_fps = case["source_fps"].as_f64().unwrap();
        let min_pixels = case["min_pixels"].as_u64().unwrap() as usize;
        let max_pixels = case["max_pixels"].as_u64().unwrap() as usize;
        let want_rh = case["resized_height"].as_u64().unwrap() as usize;
        let want_rw = case["resized_width"].as_u64().unwrap() as usize;
        let want_grid_arr = case["grid_thw"].as_array().unwrap();
        let want_grid = GridThw {
            t: want_grid_arr[0].as_u64().unwrap() as usize,
            h: want_grid_arr[1].as_u64().unwrap() as usize,
            w: want_grid_arr[2].as_u64().unwrap() as usize,
        };
        let want_ts: Vec<f64> = case["timestamps"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        let frames_owned: Vec<Vec<u8>> = case["frames_rgb"]
            .as_array()
            .unwrap()
            .iter()
            .map(|fr| fr.as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u8).collect())
            .collect();
        let frame_refs: Vec<&[u8]> = frames_owned.iter().map(Vec::as_slice).collect();
        let resized_owned: Vec<Vec<u8>> = case["resized_frames_rgb"]
            .as_array()
            .unwrap()
            .iter()
            .map(|fr| fr.as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u8).collect())
            .collect();
        let resized_refs: Vec<&[u8]> = resized_owned.iter().map(Vec::as_slice).collect();
        let want_patches = parse_f32s(&case["patches"]);

        let cfg = Qwen4VideoPreprocessorConfig {
            min_pixels,
            max_pixels,
            patch_size,
            temporal_patch_size,
            merge_size,
            image_mean: [mean[0], mean[1], mean[2]],
            image_std: [std[0], std[1], std[2]],
            rescale_factor: 1.0 / 255.0,
            min_frames: 2,
            max_frames: 64,
            target_fps: 2.0,
        };

        let (rh, rw) =
            smart_resize_video(num_frames, h, w, temporal_patch_size, cfg.factor(), min_pixels, max_pixels).unwrap();
        assert_eq!((rh, rw), (want_rh, want_rw), "video case {idx}: smart_resize_video mismatch");

        // Exact temporal patchify + odd-frame padding parity on reference resized frames.
        let (exact_patches, exact_grid) = patchify_video_rgb(&resized_refs, rw, rh, &cfg).unwrap();
        assert_eq!(exact_grid, want_grid, "video case {idx}: patchify grid mismatch");
        assert_eq!(exact_patches.len(), want_patches.len());
        let max_patch_err =
            exact_patches.iter().zip(&want_patches).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_patch_err < 1e-6, "video case {idx}: patchify_video_rgb max err {max_patch_err}");

        // Full resize + temporal patchify + midpoint timestamps parity (within 2 uint8 LSBs).
        let got = preprocess_sampled_rgb_frames(&frame_refs, w, h, &frame_indices, source_fps, &cfg).unwrap();
        assert_eq!(got.grid, want_grid, "video case {idx}: grid mismatch");
        assert_eq!(got.timestamps.len(), want_ts.len());
        for (g, w_t) in got.timestamps.iter().zip(&want_ts) {
            assert!((g - w_t).abs() < 1e-12, "video case {idx}: timestamp {g} != {w_t}");
        }
        let max_err = got.patches.iter().zip(&want_patches).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
        let lsb2_tol = (2.0 / 255.0) / std[0] + 1e-5;
        assert!(max_err <= lsb2_tol, "video case {idx}: video patches max err {max_err} > {lsb2_tol}");
        eprintln!(
            "video preprocess case {idx} ({num_frames}x{w}x{h} -> {:?}): patch_err={max_patch_err:.3e}, full_err={max_err:.3e}",
            got.grid
        );
    }
}
