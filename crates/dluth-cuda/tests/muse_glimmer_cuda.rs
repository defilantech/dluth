//! GPU parity and benchmark tests for `CudaMuseGlimmerOps` on GB10 (`sm_121a`).

use dluth_cuda::muse_glimmer::CudaMuseGlimmerOps;
use dluth_cuda::{CudaDevice, Module};
use dluth_model::muse_glimmer::{load_config, single_turn_prompt, MuseGlimmer, MuseGlimmerCpu, MuseGlimmerEffort};
use dluth_model::tokenizer::Tokenizer;
use dluth_model::weights::Weights;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn log_softmax(x: &[f32]) -> Vec<f32> {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let log_sum = x.iter().map(|v| (v - max).exp()).sum::<f32>().ln();
    x.iter().map(|v| v - max - log_sum).collect()
}

fn tiny_fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-muse-glimmer")
}

#[test]
fn tiny_muse_glimmer_cuda_matches_cpu_oracle_and_golden() {
    let dev = CudaDevice::open(0).expect("open GB10 device");
    let module = Module::load_embedded(&dev).expect("load embedded cubin");

    let dir = tiny_fixture_dir();
    let cfg = load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let golden: Value = serde_json::from_slice(&std::fs::read(dir.join("golden.json")).unwrap()).unwrap();
    let prompt: Vec<u32> = golden["prompt"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let steps = golden["steps"].as_array().unwrap();

    let mut cpu = MuseGlimmerCpu::new(cfg.clone(), &weights, 64).unwrap();
    let mut gpu = MuseGlimmer::from_ops(CudaMuseGlimmerOps::new(&dev, &module, cfg.clone(), &weights, 64).unwrap());

    // Raw un-normed embedding parity (needed for DFlash-2).
    let mut raw_cpu = vec![0.0f32; cfg.hidden_size];
    let mut raw_gpu = vec![0.0f32; cfg.hidden_size];
    cpu.raw_embed(cfg.bos_token_id, &mut raw_cpu).unwrap();
    gpu.raw_embed(cfg.bos_token_id, &mut raw_gpu).unwrap();
    for (i, (&c, &g)) in raw_cpu.iter().zip(&raw_gpu).enumerate() {
        assert!((c - g).abs() <= 1e-6, "raw_embed[{i}]: cpu={c} gpu={g}");
    }

    // Batched prefill + 6 decode steps (exercises sliding-window ring wrap-around).
    let mut cpu_logits = cpu.step_batch(&prompt).unwrap();
    let mut gpu_logits = gpu.step_batch(&prompt).unwrap();
    let mut max_lp_diff = 0.0f32;

    for (step_idx, step) in steps.iter().enumerate() {
        let lp_cpu = log_softmax(&cpu_logits);
        let lp_gpu = log_softmax(&gpu_logits);
        let want_tok = step["token"].as_u64().unwrap() as u32;
        let got_tok = lp_gpu.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).unwrap().0 as u32;
        assert_eq!(got_tok, want_tok, "step {step_idx}: GPU top token {got_tok} != {want_tok}");

        let top_ids: Vec<usize> =
            step["top_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        for &id in &top_ids {
            let diff = (lp_gpu[id] - lp_cpu[id]).abs();
            max_lp_diff = max_lp_diff.max(diff);
            // GPU stores KV in BF16 (matching Muse-Glimmer serving spec) while CPU oracle keeps KV
            // in F32; measured max top-5 drift on the tiny random-weight model is ~0.007.
            assert!(
                diff <= 0.02,
                "step {step_idx} token {id}: gpu logprob {} vs cpu {} (diff {diff})",
                lp_gpu[id],
                lp_cpu[id]
            );
        }
        if step_idx + 1 < steps.len() {
            cpu_logits = cpu.step(want_tok).unwrap();
            gpu_logits = gpu.step(want_tok).unwrap();
        }
    }

    // Single-token GPU stepping must agree with batched prefill GPU stepping.
    let mut gpu_single = MuseGlimmer::from_ops(CudaMuseGlimmerOps::new(&dev, &module, cfg, &weights, 64).unwrap());
    let mut single_logits = Vec::new();
    for &tid in &prompt {
        single_logits = gpu_single.step(tid).unwrap();
    }
    gpu.reset();
    let batch_logits = gpu.step_batch(&prompt).unwrap();
    for (i, (&a, &b)) in single_logits.iter().zip(&batch_logits).enumerate() {
        assert!((a - b).abs() <= 1e-4, "batch vs single logit[{i}]: {a} vs {b}");
    }
    eprintln!("tiny_muse_glimmer_cuda: max top-5 logprob diff vs CPU = {max_lp_diff:.6}");
}

#[test]
#[ignore]
fn real_muse_glimmer_30b_cuda_matches_recorded_golden_and_benchmarks_gb10() {
    let Ok(dir) = std::env::var("DLUTH_MUSE_GLIMMER_30B") else {
        eprintln!("skip: DLUTH_MUSE_GLIMMER_30B not set");
        return;
    };
    let dir = Path::new(&dir);
    let dev = CudaDevice::open(0).expect("open GB10 device");
    let module = Module::load_embedded(&dev).expect("load embedded cubin");

    let cfg = load_config(dir).unwrap();
    let tok = Tokenizer::from_dir(dir).unwrap();
    let weights = Weights::open_dir(dir).unwrap();

    let t_load = Instant::now();
    let ops = CudaMuseGlimmerOps::new(&dev, &module, cfg.clone(), &weights, 4096).unwrap();
    let weight_gb = ops.weight_bytes() as f64 / 1e9;
    eprintln!("loaded Muse-Glimmer-1.5-30B-NVFP4 ({weight_gb:.2} GB) in {:.2} s", t_load.elapsed().as_secs_f64());
    let mut gpu = MuseGlimmer::from_ops(ops);

    // 1. Verify exact parity against recorded CPU golden fixture.
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/muse-glimmer-1.5-30b-greedy.json");
    let golden: Value = serde_json::from_str(&std::fs::read_to_string(&fixture).unwrap()).unwrap();
    let case = &golden["cases"][0];
    let prompt: Vec<u32> = serde_json::from_value(case["prompt_ids"].clone()).unwrap();
    let want: Vec<u32> = serde_json::from_value(case["generated_ids"].clone()).unwrap();

    let mut logits = gpu.step_batch(&prompt).unwrap();
    let mut max_diff = 0.0f32;
    for (step, &expected) in want.iter().enumerate() {
        let lp = log_softmax(&logits);
        let got = lp.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).unwrap().0 as u32;
        assert_eq!(got, expected, "real 30B step {step}: GPU chose {got} instead of {expected}");
        let ids: Vec<u32> = serde_json::from_value(case["top5"][step]["ids"].clone()).unwrap();
        let lps: Vec<f32> = serde_json::from_value(case["top5"][step]["logprobs"].clone()).unwrap();
        for (&id, &want_lp) in ids.iter().zip(&lps) {
            let diff = (lp[id as usize] - want_lp).abs();
            max_diff = max_diff.max(diff);
            // Measured max top-5 logprob diff on the real 30B checkpoint (BF16 KV vs F32 CPU KV) is ~0.004.
            assert!(
                diff <= 0.02,
                "real 30B step {step} token {id}: gpu logprob {} vs cpu oracle {want_lp} (diff {diff})",
                lp[id as usize]
            );
        }
        if step + 1 < want.len() {
            logits = gpu.step(expected).unwrap();
        }
    }
    eprintln!("real 30B golden: {} tokens matched, max top-5 logprob diff = {max_diff:.5}", want.len());

    // 2. Real chat prompt generation & GB10 speed measurement.
    let chat_prompt = single_turn_prompt("What is the capital of Ireland? Answer in one word.", MuseGlimmerEffort::Low);
    let chat_ids = tok.encode(&chat_prompt).unwrap();
    let mut stops = cfg.eos_token_ids.clone();
    if let Some(eot) = tok.token_id("<|eot|>") {
        stops.push(eot);
    }

    let t0 = Instant::now();
    let mut first_at = None;
    let out = gpu
        .generate_greedy_with(&chat_ids, 64, &stops, &mut |_| {
            first_at.get_or_insert_with(Instant::now);
        })
        .unwrap();
    let t1 = Instant::now();
    let first = first_at.unwrap_or(t1);
    let prefill_s = (first - t0).as_secs_f64();
    let decode_s = (t1 - first).as_secs_f64();
    let decoded = out.len().saturating_sub(1);
    let reply = tok.decode(&out);
    eprintln!(
        "GB10 chat: prompt {} tok in {:.3} s ({:.1} tok/s), decode {} tok in {:.3} s ({:.2} tok/s)\nreply: {reply:?}",
        chat_ids.len(),
        prefill_s,
        chat_ids.len() as f64 / prefill_s.max(1e-9),
        decoded,
        decode_s,
        decoded as f64 / decode_s.max(1e-9),
    );
    assert!(reply.contains("Dublin"), "expected Dublin in reply: {reply:?}");
}
