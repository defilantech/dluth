//! Golden parity and validation tests for the Qwen4 CPU vision encoder against HuggingFace
//! `Qwen4MoeVisionModel` (`tests/fixtures/tiny-qwen4-vision/`).

use dluth_kernels::vision::{pos_embed_interpolation, vision_cu_seqlens, vision_position_ids, GridThw};
use dluth_model::qwen4::{load_config, Qwen4Vision};
use dluth_model::weights::Weights;
use dluth_model::ModelError;
use serde_json::Value;
use std::path::PathBuf;

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-qwen4-vision")
}

#[test]
fn tiny_qwen4_vision_matches_pytorch_reference() {
    let dir = fixture_dir();
    let cfg = load_config(&dir).expect("load tiny-qwen4-vision config");
    let vcfg = cfg.vision.expect("vision_config must be parsed");
    assert_eq!(vcfg.depth, 2);
    assert_eq!(vcfg.hidden_size, 16);
    assert_eq!(vcfg.num_heads, 4);
    assert_eq!(vcfg.out_hidden_size, 32);
    assert_eq!(
        (vcfg.vision_start_token_id, vcfg.vision_end_token_id, vcfg.image_token_id, vcfg.video_token_id),
        (250, 251, 252, 253)
    );

    let weights = Weights::open_dir(&dir).expect("open vision weights");
    let vision = Qwen4Vision::load(vcfg, &weights).expect("load vision encoder");

    let golden: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("vision_golden.json")).unwrap()).unwrap();
    let grids: Vec<GridThw> = golden["grid_thw"]
        .as_array()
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
        .collect();
    let patches: Vec<f32> = golden["patches"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
    let want_out: Vec<f32> =
        golden["pooler_output"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();

    // 1. Verify exact geometry helpers against transformers' vision_utils.
    let kcfg = vcfg.kernel_config();
    let got_interp = pos_embed_interpolation(&grids, kcfg.num_grid_per_side(), kcfg.spatial_merge_size);
    let want_idx = golden["interp_indices"].as_array().unwrap();
    let want_wts = golden["interp_weights"].as_array().unwrap();
    assert_eq!(got_interp.len(), want_idx.len());
    for (i, &(idx, wts)) in got_interp.iter().enumerate() {
        let wi: Vec<usize> = want_idx[i].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        let ww: Vec<f32> = want_wts[i].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        assert_eq!(idx.as_slice(), wi.as_slice(), "interp_indices mismatch at patch {i}");
        for tap in 0..4 {
            assert!(
                (wts[tap] - ww[tap]).abs() < 1e-6,
                "interp_weights mismatch at patch {i} tap {tap}: got {}, want {}",
                wts[tap],
                ww[tap]
            );
        }
    }

    let got_pos = vision_position_ids(&grids, kcfg.spatial_merge_size);
    let want_pos: Vec<[usize; 2]> = golden["position_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| {
            let a = p.as_array().unwrap();
            [a[0].as_u64().unwrap() as usize, a[1].as_u64().unwrap() as usize]
        })
        .collect();
    assert_eq!(got_pos, want_pos, "vision_position_ids mismatch");

    let got_cu = vision_cu_seqlens(&grids);
    let want_cu: Vec<usize> =
        golden["cu_seqlens"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
    assert_eq!(got_cu, want_cu, "vision_cu_seqlens mismatch");

    // 2. Verify full end-to-end ViT + patch merger output matches PyTorch reference.
    // Measured error is 1.86e-8; 1e-5 leaves comfortable margin without masking real drift.
    let got_out = vision.encode(&patches, &grids).expect("vision encode");
    assert_eq!(got_out.len(), want_out.len());
    for (i, (&a, &b)) in got_out.iter().zip(&want_out).enumerate() {
        let diff = (a - b).abs();
        assert!(diff <= 1e-5 * (1.0 + b.abs()), "pooler_output mismatch at {i}: got {a}, want {b} (diff {diff})");
    }
}

#[test]
fn vision_config_refuses_unsupported_fields_and_invalid_inputs() {
    let dir = fixture_dir();
    let base: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();

    let tmp = std::env::temp_dir().join(format!("dluth-qwen4-vis-cfg-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();

    let check_refused = |mut doc: Value, needle: &str| {
        std::fs::write(tmp.join("config.json"), doc.to_string()).unwrap();
        let err = load_config(&tmp).expect_err(&format!("expected refusal for {needle}"));
        let msg = err.to_string();
        assert!(msg.contains(needle), "expected {needle:?} in {msg:?}");
        let _ = &mut doc;
    };

    // 1. Non-empty deepstack_visual_indexes refused.
    let mut d = base.clone();
    d["vision_config"]["deepstack_visual_indexes"] = serde_json::json!([8, 16]);
    check_refused(d, "deepstack_visual_indexes");

    // 2. Non-axial vision RoPE refused.
    let mut d = base.clone();
    d["vision_config"]["rope_parameters"]["rope_type"] = serde_json::json!("default");
    check_refused(d, "axial");

    // 3. Non-square num_position_embeddings refused.
    let mut d = base.clone();
    d["vision_config"]["num_position_embeddings"] = serde_json::json!(15);
    check_refused(d, "perfect square");

    // 4. out_hidden_size mismatch refused.
    let mut d = base.clone();
    d["vision_config"]["out_hidden_size"] = serde_json::json!(64);
    check_refused(d, "out_hidden_size");

    // 5. Missing special token ID refused.
    let mut d = base.clone();
    d.as_object_mut().unwrap().remove("image_token_id");
    check_refused(d, "image_token_id");

    // 6. Duplicate special token IDs refused.
    let mut d = base.clone();
    d["video_token_id"] = d["image_token_id"].clone();
    check_refused(d, "distinct");

    // 7. language_model_only: true disables vision cleanly.
    let mut d = base.clone();
    d["language_model_only"] = serde_json::json!(true);
    std::fs::write(tmp.join("config.json"), d.to_string()).unwrap();
    let cfg = load_config(&tmp).expect("language_model_only should load");
    assert!(cfg.vision.is_none());

    let _ = std::fs::remove_dir_all(&tmp);

    // 8. Encode refuses empty grids, non-divisible spatial dims, and mismatched patch length.
    let cfg = load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let vision = Qwen4Vision::load(cfg.vision.unwrap(), &weights).unwrap();
    assert!(matches!(vision.encode(&[], &[]), Err(ModelError::Format(_))));
    assert!(matches!(
        vision.encode(&vec![0.0; 3 * 2 * 4 * 4 * 9], &[GridThw { t: 1, h: 3, w: 3 }]),
        Err(ModelError::Format(_))
    ));
    assert!(matches!(vision.encode(&[0.0; 10], &[GridThw { t: 1, h: 4, w: 4 }]), Err(ModelError::Format(_))));
}
