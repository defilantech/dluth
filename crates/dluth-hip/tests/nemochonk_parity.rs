//! GPU-vs-CPU parity tests for NemoChonk on AMD Strix Halo (`gfx1151`).
//!
//! 1. `tiny_nemochonk_gpu_matches_cpu_oracle_and_golden`: compares `HipNemoChonkOps` against
//!    `NemoChonkCpu` AND `tests/fixtures/tiny-nemochonk/golden.json` across the 6-token prompt
//!    and 6 greedy decode steps (exercising GDP Householder-3, Wide Residuals, DSA sparse
//!    selection with `seq > topk`, dense clamped squared-ReLU FFN, and MXFP4 Shortcut MoE).
//! 2. `real_nemochonk_gpu_matches_cpu_and_measures_decode` (`#[ignore]`): loads the real 95.2B
//!    checkpoint from `DLUTH_NEMOCHONK_95B` onto `gfx1151`, checks coherent reasoning/output,
//!    and prints measured prefill and decode throughput.

use dluth_hip::{HipDevice, HipNemoChonk, HipNemoChonkOps, Module};
use dluth_model::nemochonk::{
    encode_single_turn, load_config, NemoChonkCpu, NemoChonkEffort, NemoChonkOps, SpecialTokenPolicy, TekkenTokenizer,
};
use dluth_model::weights::Weights;
use serde_json::Value;
use std::path::PathBuf;
use std::time::Instant;

fn tiny_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-nemochonk")
}

fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f32 = logits.iter().map(|&x| (x - max).exp()).sum();
    let log_z = max + sum_exp.ln();
    logits.iter().map(|&x| x - log_z).collect()
}

#[test]
fn tiny_nemochonk_gpu_matches_cpu_oracle_and_golden() {
    let dev = HipDevice::open(0).expect("open AMD HIP device 0");
    let module = Module::load_embedded(&dev).expect("load embedded gfx1151 HSACO");

    let dir = tiny_dir();
    let cfg = load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let golden: Value = serde_json::from_slice(&std::fs::read(dir.join("golden.json")).unwrap()).unwrap();
    let prompt: Vec<u32> = golden["prompt"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let steps = golden["steps"].as_array().unwrap();

    let mut cpu = NemoChonkCpu::new(cfg.clone(), &weights, 64).unwrap();
    let gpu_ops = HipNemoChonkOps::load(&dev, &module, cfg, &weights, 64).unwrap();
    let mut gpu = HipNemoChonk::from_ops(gpu_ops);

    let mut cpu_logits = cpu.step_batch(&prompt).unwrap();
    let mut gpu_logits = gpu.step_batch(&prompt).unwrap();

    for (step_idx, step) in steps.iter().enumerate() {
        let max_diff = cpu_logits.iter().zip(&gpu_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "step {step_idx}: GPU vs CPU max logit diff {max_diff}");

        let lp = log_softmax(&gpu_logits);
        let want_tok = step["token"].as_u64().unwrap() as u32;
        let got_tok = lp.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).map(|(i, _)| i as u32).unwrap();
        assert_eq!(got_tok, want_tok, "step {step_idx}: GPU top token mismatch");

        let top_ids: Vec<usize> =
            step["top_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        let top_lps: Vec<f32> =
            step["top_logprobs"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        for (&id, &want_lp) in top_ids.iter().zip(&top_lps) {
            let diff = (lp[id] - want_lp).abs();
            assert!(diff <= 1e-4, "step {step_idx} token {id}: GPU logprob {} vs golden {want_lp}", lp[id]);
        }

        if step_idx + 1 < steps.len() {
            cpu_logits = cpu.step(want_tok).unwrap();
            gpu_logits = gpu.step(want_tok).unwrap();
        }
    }

    // Also verify reset + step_greedy matches golden tokens identically.
    gpu.reset();
    let (&last, prefix) = prompt.split_last().unwrap();
    for &tid in prefix {
        gpu.step_no_logits(tid).unwrap();
    }
    let mut cur = last;
    for (step_idx, step) in steps.iter().enumerate() {
        let want_tok = step["token"].as_u64().unwrap() as u32;
        let got = gpu.ops_mut().step_greedy(cur).unwrap();
        assert_eq!(got, want_tok, "step_greedy mismatch at step {step_idx}");
        cur = want_tok;
    }
}

#[test]
fn tiny_nemochonk_gpu_mtp_and_speculative_match_cpu_oracle() {
    let dev = HipDevice::open(0).expect("open AMD HIP device 0");
    let module = Module::load_embedded(&dev).expect("load embedded gfx1151 HSACO");

    let dir = tiny_dir();
    let cfg = load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let golden: Value = serde_json::from_slice(&std::fs::read(dir.join("golden.json")).unwrap()).unwrap();
    let prompt: Vec<u32> = golden["prompt"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let first_tok = golden["steps"][0]["token"].as_u64().unwrap() as u32;
    let mtp_steps = golden["mtp_steps"].as_array().unwrap();

    let mut cpu = NemoChonkCpu::new(cfg.clone(), &weights, 64).unwrap();
    let gpu_ops = HipNemoChonkOps::load(&dev, &module, cfg.clone(), &weights, 64).unwrap();
    let mut gpu = HipNemoChonk::from_ops(gpu_ops);

    let cpu_p = cpu.step_batch(&prompt).unwrap();
    let gpu_p = gpu.step_batch(&prompt).unwrap();
    let p_diff = cpu_p.iter().zip(&gpu_p).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(p_diff < 1e-4, "batched prefill GPU vs CPU max diff {p_diff}");

    let (cpu_d, cpu_dl) = cpu.ops_mut().draft_mtp(first_tok, 3, true).unwrap();
    let (gpu_d, gpu_dl) = gpu.ops_mut().draft_mtp(first_tok, 3, true).unwrap();
    assert_eq!(gpu_d, cpu_d, "GPU vs CPU MTP draft token mismatch");
    for (d, step) in mtp_steps.iter().enumerate() {
        let want_tok = step["token"].as_u64().unwrap() as u32;
        assert_eq!(gpu_d[d], want_tok, "MTP depth {d}: GPU top token mismatch");
        let max_diff = cpu_dl[d].iter().zip(&gpu_dl[d]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "MTP depth {d}: GPU vs CPU max logit diff {max_diff}");
    }

    // GPU speculative greedy decode must match plain greedy decode AND CPU oracle token for token.
    let mut cpu_toks = Vec::new();
    cpu.generate_speculative(&prompt, 12, 2, 0, &mut |t| cpu_toks.push(t)).unwrap();

    let mut gpu_plain = Vec::new();
    let s0 = gpu.ops_mut().generate_greedy_speculative(&prompt, 12, 2, 0, &mut |t| gpu_plain.push(t)).unwrap();
    assert_eq!(gpu_plain, cpu_toks, "GPU plain greedy must match CPU");
    assert_eq!(s0.drafted, 0);

    let mut gpu_spec = Vec::new();
    let s3 = gpu.ops_mut().generate_greedy_speculative(&prompt, 12, 2, 3, &mut |t| gpu_spec.push(t)).unwrap();
    assert_eq!(gpu_spec, cpu_toks, "GPU MTP speculative decode must match CPU/plain token for token");
    assert!(s3.drafted > 0, "GPU MTP speculative decode must draft tokens");

    // Verify explicit partial rollback (accept = 0, 1, 2) matches CPU oracle within 1e-4.
    for accept in 0..=2usize {
        let mut ref_cpu = NemoChonkCpu::new(cfg.clone(), &weights, 64).unwrap();
        let _ = ref_cpu.step_batch(&prompt).unwrap();
        gpu.reset();
        let _ = gpu.step_batch(&prompt).unwrap();

        let verify_seq = [10u32, 20, 30, 40];
        let v_cpu = ref_cpu.ops_mut().verify_batch(&verify_seq).unwrap();
        let v_gpu = gpu.ops_mut().verify_batch(&verify_seq).unwrap();
        for (i, (c, g)) in v_cpu.iter().zip(&v_gpu).enumerate() {
            let diff = c.iter().zip(g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(diff < 1e-4, "verify_batch[{i}] GPU vs CPU diff {diff}");
        }
        ref_cpu.ops_mut().commit_verified(accept).unwrap();
        gpu.ops_mut().commit_verified(accept).unwrap();

        let ref_next = ref_cpu.step(55).unwrap();
        let gpu_next = gpu.step(55).unwrap();
        let next_diff = ref_next.iter().zip(&gpu_next).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(next_diff < 1e-4, "post-rollback(accept={accept}) target diff {next_diff}");

        let (rd, rdl) = ref_cpu.ops_mut().draft_mtp(77, 2, true).unwrap();
        let (gd, gdl) = gpu.ops_mut().draft_mtp(77, 2, true).unwrap();
        assert_eq!(gd, rd, "post-rollback(accept={accept}) MTP draft tokens diverged");
        for d in 0..2 {
            let mdiff = rdl[d].iter().zip(&gdl[d]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(mdiff < 1e-4, "post-rollback(accept={accept}) MTP depth {d} diff {mdiff}");
        }
    }
}

#[test]
#[ignore = "requires DLUTH_NEMOCHONK_95B real checkpoint and a Strix Halo (gfx1151) GPU"]
fn real_nemochonk_gpu_generates_and_measures_throughput() {
    let Ok(dir) = std::env::var("DLUTH_NEMOCHONK_95B") else {
        eprintln!("skip: DLUTH_NEMOCHONK_95B not set");
        return;
    };
    let dir = PathBuf::from(dir);
    let dev = HipDevice::open(0).expect("open AMD HIP device 0");
    let module = Module::load_embedded(&dev).expect("load embedded gfx1151 HSACO");

    let cfg = load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let tok = TekkenTokenizer::from_dir(&dir).unwrap();
    let eos = tok.eos_id().unwrap();
    let think_id = tok.require_special_token("[THINK]").unwrap();

    let t_load = Instant::now();
    let ops = HipNemoChonkOps::load(&dev, &module, cfg, &weights, 1024).unwrap();
    let mut gpu = HipNemoChonk::from_ops(ops);
    eprintln!("loaded 95.2B NemoChonk (+MTP) onto gfx1151 in {:.2}s", t_load.elapsed().as_secs_f64());

    let prompt = encode_single_turn(
        &tok,
        "Write a concise Rust function that merges overlapping half-open intervals and include a brief explanation.",
        NemoChonkEffort::Low,
    )
    .unwrap();
    eprintln!("prompt length: {} tokens", prompt.len());

    // Warm up GPU clocks / page tables before timing guesses = 0..3.
    let _ = gpu.ops_mut().generate_greedy_speculative(&prompt, 4, eos, 0, &mut |_| {}).unwrap();

    // 1. Plain greedy baseline (guesses=0) with batched prefill.
    let mut plain_ids = Vec::new();
    let mut ttft_plain = 0.0f64;
    let t0 = Instant::now();
    let mut t_dec = Instant::now();
    let s0 = gpu
        .ops_mut()
        .generate_greedy_speculative(&prompt, 128, eos, 0, &mut |tid| {
            if plain_ids.is_empty() {
                ttft_plain = t0.elapsed().as_secs_f64();
                t_dec = Instant::now();
            }
            plain_ids.push(tid);
        })
        .unwrap();
    let dec_s0 = t_dec.elapsed().as_secs_f64();
    let rate0 = plain_ids.len().saturating_sub(1) as f64 / dec_s0.max(1e-9);
    let ms_sw0 = 1000.0 * dec_s0 / s0.sweeps.saturating_sub(1).max(1) as f64;
    eprintln!(
        "guesses=0: produced={} sweeps={} ttft={:.2}s ({:.1} prompt tok/s) decode={:.2} tok/s ({:.1} ms/sweep)",
        s0.produced,
        s0.sweeps,
        ttft_plain,
        prompt.len() as f64 / ttft_plain.max(1e-9),
        rate0,
        ms_sw0
    );
    assert_eq!(plain_ids[0], think_id);

    // 2. Built-in MoE MTP speculative decoding for guesses = 1, 2, 3 (must match guesses=0 token for token).
    for g in [1usize, 2, 3] {
        let mut spec_ids = Vec::new();
        let mut ttft_g = 0.0f64;
        let t0 = Instant::now();
        let mut t_dec = Instant::now();
        let sg = gpu
            .ops_mut()
            .generate_greedy_speculative(&prompt, 128, eos, g, &mut |tid| {
                if spec_ids.is_empty() {
                    ttft_g = t0.elapsed().as_secs_f64();
                    t_dec = Instant::now();
                }
                spec_ids.push(tid);
            })
            .unwrap();
        let dec_sg = t_dec.elapsed().as_secs_f64();
        let rate_g = spec_ids.len().saturating_sub(1) as f64 / dec_sg.max(1e-9);
        let ms_sw = 1000.0 * dec_sg / sg.sweeps.saturating_sub(1).max(1) as f64;
        let acc_pct = if sg.drafted > 0 { 100.0 * sg.accepted as f64 / sg.drafted as f64 } else { 0.0 };
        eprintln!(
            "guesses={g}: produced={} sweeps={} accepted={}/{} ({:.1}%) ttft={:.2}s decode={:.2} tok/s ({:.1} ms/sweep, {:.2}x vs plain)",
            sg.produced,
            sg.sweeps,
            sg.accepted,
            sg.drafted,
            acc_pct,
            ttft_g,
            rate_g,
            ms_sw,
            rate_g / rate0.max(1e-9)
        );
        assert_eq!(spec_ids, plain_ids, "MTP guesses={g} must match guesses=0 token for token!");
    }

    // 3. Measure batched prefill throughput on a ~256-token prompt.
    let long_text = "Explain how a hash map resolves collisions using Robin Hood open addressing. ".repeat(18);
    let long_prompt = encode_single_turn(&tok, &long_text, NemoChonkEffort::Low).unwrap();
    gpu.reset();
    let t_lp = Instant::now();
    let _ = gpu.ops_mut().prefill_greedy(&long_prompt).unwrap();
    let lp_s = t_lp.elapsed().as_secs_f64();
    eprintln!(
        "batched prefill: {} tokens in {:.2}s ({:.1} prompt tok/s)",
        long_prompt.len(),
        lp_s,
        long_prompt.len() as f64 / lp_s.max(1e-9)
    );

    let rendered = tok.decode(&plain_ids, SpecialTokenPolicy::Keep).unwrap();
    eprintln!("sample output:\n{rendered}");
}
