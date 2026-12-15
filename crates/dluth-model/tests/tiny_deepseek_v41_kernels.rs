//! Verifies the committed tiny quantized DeepSeek-V4.1-Flash fixture and every CPU reference
//! kernel against the PyTorch reference vectors in `tests/fixtures/tiny-deepseek-v41/golden.json`.

use dluth_core::{bf16_to_f32, DType};
use dluth_kernels::{
    blockfloat, deepseek_attn, deepseek_engram, deepseek_hc,
    moe::{self, DeepseekMxfp4Expert, DeepseekMxfp4Weights, Fp8Block2dWeight},
    router,
};
use dluth_model::deepseek_v41::{load_config, validate_weights, DeepseekV41WeightFormat};
use dluth_model::inkling::{model_kind, ModelKind};
use dluth_model::tokenizer::Tokenizer;
use dluth_model::weights::Weights;
use serde_json::Value;
use std::path::PathBuf;

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-deepseek-v41")
}

fn f32s(v: &Value) -> Vec<f32> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect()
}

fn usizes(v: &Value) -> Vec<usize> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect()
}

fn i64s(v: &Value) -> Vec<i64> {
    v.as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect()
}

fn read_f32(w: &Weights, name: &str) -> Vec<f32> {
    let info = w.info(name).unwrap();
    let bytes = w.bytes(name).unwrap();
    match info.dtype {
        DType::F32 => bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect(),
        DType::BF16 => bytes.as_chunks::<2>().0.iter().map(|&c| bf16_to_f32(u16::from_le_bytes(c))).collect(),
        other => panic!("unexpected dtype {other:?} for {name}"),
    }
}

fn assert_close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: len {} != {}", got.len(), want.len());
    for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
        assert!((a - b).abs() <= tol * (1.0 + b.abs()), "{what}[{i}]: got {a}, expected {b} (tol {tol})");
    }
}

#[test]
fn tiny_deepseek_v41_fixture_validates_and_matches_kernel_goldens() {
    let dir = fixture_dir();
    assert_eq!(model_kind(&dir).unwrap(), ModelKind::DeepseekV41);
    let cfg = load_config(&dir).unwrap();
    assert_eq!(cfg.weight_format, DeepseekV41WeightFormat::Fp8Mxfp4);
    let _tok = Tokenizer::from_dir(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    validate_weights(&weights, &cfg).unwrap();

    let golden: Value = serde_json::from_slice(&std::fs::read(dir.join("golden.json")).unwrap()).unwrap();

    // 1. YaRN inverse frequencies.
    let rs = cfg.rope_scaling.unwrap();
    let freqs = deepseek_attn::yarn_inv_freqs(
        cfg.qk_rope_head_dim,
        rs.original_max_position_embeddings,
        cfg.compress_rope_theta,
        rs.factor,
        rs.beta_fast,
        rs.beta_slow,
    );
    assert_close(&freqs, &f32s(&golden["yarn_inv_freqs"]), 1e-6, "yarn_inv_freqs");

    // 2. Engram layout, hashing, MXFP8 gather, FP8 wkv projection, and gated injection.
    let layout = deepseek_engram::EngramLayout::build(
        &cfg.engram_layer_ids,
        cfg.engram_max_ngram_size,
        cfg.engram_n_heads,
        cfg.engram_head_dim,
        cfg.engram_vocab_size,
        cfg.engram_compressed_vocab_size,
    );
    assert_eq!(layout.primes[0], i64s(&golden["engram_primes"]));
    assert_eq!(layout.offsets[0], i64s(&golden["engram_offsets"]));
    assert_eq!(layout.multipliers[0], i64s(&golden["engram_multipliers"]));

    let eg = &golden["kernels"]["engram"];
    let history = i64s(&eg["history"]);
    let pos = eg["pos"].as_u64().unwrap() as usize;
    let hash_ids = layout.hash_at(&history, pos, 2);
    assert_eq!(hash_ids[0], usizes(&eg["hash_ids"]));

    let mut gathered = vec![0.0f32; layout.n_hash_cols() * cfg.engram_head_dim];
    deepseek_engram::gather_mxfp8_rows(
        weights.bytes("layers.1.engram.embed.weight").unwrap(),
        weights.bytes("layers.1.engram.embed.scale").unwrap(),
        cfg.engram_head_dim,
        &hash_ids[0],
        &mut gathered,
    );
    assert_close(&gathered, &f32s(&eg["gathered"]), 1e-6, "engram_gathered");

    let mut kv = vec![0.0f32; cfg.engram_out_dim()];
    blockfloat::matvec_fp8_block2d(
        weights.bytes("layers.1.engram.wkv.weight").unwrap(),
        weights.bytes("layers.1.engram.wkv.scale").unwrap(),
        cfg.engram_out_dim(),
        cfg.engram_in_dim(),
        &gathered,
        &mut kv,
    );
    assert_close(&kv, &f32s(&eg["kv"]), 1e-4, "engram_kv");

    let x_in = f32s(&eg["x_in"]);
    let qw = read_f32(&weights, "layers.1.engram.q_weight");
    let kw = read_f32(&weights, "layers.1.engram.k_weight");
    let mut x_out = vec![0.0f32; x_in.len()];
    deepseek_engram::inject(&x_in, &kv, &qw, &kw, cfg.hc_mult, cfg.hidden_size, cfg.rms_norm_eps, true, &mut x_out);
    assert_close(&x_out, &f32s(&eg["x_out"]), 1e-4, "engram_x_out");

    // 3. Lagged Sinkhorn Hyper-Connections (layer 0 attention sub-block).
    let hcg = &golden["kernels"]["hc"];
    let hc_x = f32s(&hcg["x_in"]);
    let hc_fn = read_f32(&weights, "layers.0.hc_attn_fn");
    let hc_base = read_f32(&weights, "layers.0.hc_attn_base");
    let hc_scale_v = read_f32(&weights, "layers.0.hc_attn_scale");
    let hc_scale: [f32; 3] = hc_scale_v.try_into().unwrap();
    let mix = deepseek_hc::hc_mixes(
        &hc_x,
        &hc_fn,
        &hc_scale,
        &hc_base,
        cfg.hc_mult,
        cfg.hidden_size,
        cfg.rms_norm_eps,
        cfg.hc_sinkhorn_iters,
        cfg.hc_eps,
    );
    assert_close(&mix.pre, &f32s(&hcg["pre_out"]), 1e-5, "hc_pre_out");
    assert_close(&mix.post, &f32s(&hcg["post_out"]), 1e-5, "hc_post_out");
    assert_close(&mix.comb, &f32s(&hcg["comb_out"]), 1e-5, "hc_comb_out");

    let mut collapsed = vec![0.0f32; cfg.hidden_size];
    deepseek_hc::hc_pre(&hc_x, &f32s(&hcg["pre_in"]), cfg.hidden_size, &mut collapsed);
    assert_close(&collapsed, &f32s(&hcg["collapsed"]), 1e-6, "hc_collapsed");

    let mut post_out = vec![0.0f32; hc_x.len()];
    deepseek_hc::hc_post(&f32s(&hcg["attn_out"]), &hc_x, &mix.post, &mix.comb, cfg.hidden_size, &mut post_out);
    assert_close(&post_out, &f32s(&hcg["post_applied"]), 1e-5, "hc_post_applied");

    // 4. DeepSeek-V4.1 MXFP4 + 2D FP8 MoE (single-rank AND 3-rank EP=3 split!).
    let moeg = &golden["kernels"]["moe_l0"];
    let mx = f32s(&moeg["x_in"]);
    let mut gate_logits = vec![0.0f32; cfg.n_routed_experts];
    dluth_kernels::cpu::matvec_bf16(
        weights.bytes("layers.0.ffn.gate.weight").unwrap(),
        cfg.n_routed_experts,
        cfg.hidden_size,
        &mx,
        &mut gate_logits,
    );
    let gate_bias = read_f32(&weights, "layers.0.ffn.gate.bias");
    let chosen = router::choose_sqrtsoftplus(
        &gate_logits,
        &gate_bias,
        cfg.num_experts_per_tok,
        cfg.norm_topk_prob,
        cfg.routed_scaling_factor,
    );
    let got_ids: Vec<usize> = chosen.iter().map(|&(i, _)| i).collect();
    let got_ws: Vec<f32> = chosen.iter().map(|&(_, w)| w).collect();
    assert_eq!(got_ids, usizes(&moeg["chosen_experts"]));
    assert_close(&got_ws, &f32s(&moeg["chosen_weights"]), 1e-5, "moe_chosen_weights");

    let experts: Vec<DeepseekMxfp4Expert> = (0..cfg.n_routed_experts)
        .map(|e| DeepseekMxfp4Expert {
            w1_codes: weights.bytes(&format!("layers.0.ffn.experts.{e}.w1.weight")).unwrap(),
            w1_scales: weights.bytes(&format!("layers.0.ffn.experts.{e}.w1.scale")).unwrap(),
            w2_codes: weights.bytes(&format!("layers.0.ffn.experts.{e}.w2.weight")).unwrap(),
            w2_scales: weights.bytes(&format!("layers.0.ffn.experts.{e}.w2.scale")).unwrap(),
            w3_codes: weights.bytes(&format!("layers.0.ffn.experts.{e}.w3.weight")).unwrap(),
            w3_scales: weights.bytes(&format!("layers.0.ffn.experts.{e}.w3.scale")).unwrap(),
        })
        .collect();
    let shared_w1 = Fp8Block2dWeight {
        values: weights.bytes("layers.0.ffn.shared_experts.w1.weight").unwrap(),
        scales: weights.bytes("layers.0.ffn.shared_experts.w1.scale").unwrap(),
    };
    let shared_w2 = Fp8Block2dWeight {
        values: weights.bytes("layers.0.ffn.shared_experts.w2.weight").unwrap(),
        scales: weights.bytes("layers.0.ffn.shared_experts.w2.scale").unwrap(),
    };
    let shared_w3 = Fp8Block2dWeight {
        values: weights.bytes("layers.0.ffn.shared_experts.w3.weight").unwrap(),
        scales: weights.bytes("layers.0.ffn.shared_experts.w3.scale").unwrap(),
    };

    let full_w = DeepseekMxfp4Weights { expert_offset: 0, experts: &experts, shared_w1, shared_w2, shared_w3 };
    let y_full = moe::deepseek_step_mxfp4_with_routing(
        &mx,
        &full_w,
        cfg.hidden_size,
        cfg.moe_intermediate_size,
        cfg.moe_intermediate_size,
        cfg.swiglu_limit,
        &chosen,
    );
    let want_y = f32s(&moeg["y_out"]);
    assert_close(&y_full, &want_y, 1e-4, "moe_l0_y_out");

    // Verify EP=3 routed-expert split across 3 ranks (2 experts per rank) sums identically!
    let mut ep3_sum = vec![0.0f32; cfg.hidden_size];
    let zero_shared_vals = vec![0u8; cfg.moe_intermediate_size * cfg.hidden_size];
    let zero_shared_scales = vec![127u8; (cfg.moe_intermediate_size / 32) * (cfg.hidden_size / 32)];
    let zero_shared = Fp8Block2dWeight { values: &zero_shared_vals, scales: &zero_shared_scales };
    for rank in 0..3 {
        let rank_w = DeepseekMxfp4Weights {
            expert_offset: rank * 2,
            experts: &experts[rank * 2..(rank + 1) * 2],
            shared_w1: if rank == 0 { shared_w1 } else { zero_shared },
            shared_w2: if rank == 0 { shared_w2 } else { zero_shared },
            shared_w3: if rank == 0 { shared_w3 } else { zero_shared },
        };
        let partial = moe::deepseek_step_mxfp4_with_routing(
            &mx,
            &rank_w,
            cfg.hidden_size,
            cfg.moe_intermediate_size,
            cfg.moe_intermediate_size,
            cfg.swiglu_limit,
            &chosen,
        );
        for (a, &b) in ep3_sum.iter_mut().zip(&partial) {
            *a += b;
        }
    }
    assert_close(&ep3_sum, &y_full, 1e-6, "moe_l0_ep3_sum");
}
