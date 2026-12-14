//! GPU oracle tests for `DeepseekV41Cuda` against the CPU reference and PyTorch golden fixture.

use dluth_cuda::deepseek_v41::{estimate_device_bytes, DeepseekV41Cuda};
use dluth_cuda::{CudaDevice, Module};
use dluth_model::comm::{Comm, InProcessComm};
use dluth_model::deepseek_v41::{load_config, DeepseekV41Cpu, DeepseekV41Model, EngramOpts};
use dluth_model::tokenizer::Tokenizer;
use dluth_model::weights::Weights;
use serde_json::Value;
use std::path::PathBuf;
use std::sync::Arc;

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-deepseek-v41")
}

fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f32 = logits.iter().map(|&x| (x - max).exp()).sum();
    let log_z = max + sum_exp.ln();
    logits.iter().map(|&x| x - log_z).collect()
}

#[test]
fn tiny_deepseek_v41_cuda_matches_cpu_oracle_and_golden() {
    let dir = fixture_dir();
    let cfg = load_config(&dir).unwrap();
    let tok = Tokenizer::from_dir(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let golden: Value = serde_json::from_slice(&std::fs::read(dir.join("golden.json")).unwrap()).unwrap();
    let prompt: Vec<u32> = golden["prompt"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let steps = golden["steps"].as_array().unwrap();

    assert!(estimate_device_bytes(&cfg, 64, 1) > 0);

    let dev = CudaDevice::open(0).unwrap();
    let module = Module::load_embedded(&dev).unwrap();
    let mut gpu = DeepseekV41Cuda::load(&dev, &module, &dir, cfg.clone(), &weights, &tok, 64).unwrap();
    let mut cpu = DeepseekV41Cpu::new(cfg, &weights, &tok, 64).unwrap();

    let mut gpu_logits = Vec::new();
    let mut cpu_logits = Vec::new();
    for &tid in &prompt {
        gpu_logits = gpu.step(tid).unwrap();
        cpu_logits = cpu.step(tid).unwrap();
    }

    for (step_idx, step) in steps.iter().enumerate() {
        let lp = log_softmax(&gpu_logits);
        let cpu_lp = log_softmax(&cpu_logits);
        let max_vs_cpu = lp.iter().zip(&cpu_lp).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_vs_cpu <= 5e-4, "step {step_idx}: GPU vs CPU max logprob diff {max_vs_cpu}");

        let want_tok = step["token"].as_u64().unwrap() as u32;
        let got_tok = lp.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).map(|(i, _)| i as u32).unwrap();
        assert_eq!(got_tok, want_tok, "step {step_idx}: top token mismatch");

        let top_ids: Vec<usize> =
            step["top_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        let top_lps: Vec<f32> =
            step["top_logprobs"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        for (&id, &want_lp) in top_ids.iter().zip(&top_lps) {
            let diff = (lp[id] - want_lp).abs();
            assert!(diff <= 5e-4, "step {step_idx} token {id}: diff {diff}");
        }

        if step_idx + 1 < steps.len() {
            gpu_logits = gpu.step(want_tok).unwrap();
            cpu_logits = cpu.step(want_tok).unwrap();
        }
    }

    // Verify lossless GPU snapshot / restore roundtrip.
    let snap = gpu.snapshot().unwrap();
    gpu.reset();
    gpu.restore(&snap).unwrap();
    let a = gpu.step(1).unwrap();
    let b = cpu.step(1).unwrap();
    let diff = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    assert!(diff <= 5e-4, "post-restore GPU vs CPU logit diff {diff}");
}

#[test]
fn tiny_deepseek_v41_cuda_three_threads_ep3_matches_golden() {
    let dir = fixture_dir();
    let cfg = load_config(&dir).unwrap();
    let tok = Tokenizer::from_dir(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let golden: Value = serde_json::from_slice(&std::fs::read(dir.join("golden.json")).unwrap()).unwrap();
    let prompt: Vec<u32> = golden["prompt"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let steps = golden["steps"].as_array().unwrap();

    let group = InProcessComm::new_group(3).unwrap();
    let rank_logits: Vec<Vec<Vec<f32>>> = std::thread::scope(|s| {
        let handles: Vec<_> = group
            .into_iter()
            .map(|comm| {
                let dir = &dir;
                let cfg = cfg.clone();
                let weights = &weights;
                let tok = &tok;
                let prompt = &prompt;
                s.spawn(move || {
                    let dev = CudaDevice::open(0).unwrap();
                    let module = Module::load_embedded(&dev).unwrap();
                    let comm_dyn: Arc<dyn Comm> = comm;
                    let mut gpu = DeepseekV41Cuda::load_with_comm(
                        &dev,
                        &module,
                        dir,
                        cfg,
                        weights,
                        tok,
                        64,
                        comm_dyn,
                        EngramOpts::default(),
                    )
                    .unwrap();
                    let mut out = Vec::with_capacity(steps.len());
                    let mut logits = Vec::new();
                    for &tid in prompt {
                        logits = gpu.step(tid).unwrap();
                    }
                    for (step_idx, step) in steps.iter().enumerate() {
                        out.push(logits.clone());
                        if step_idx + 1 < steps.len() {
                            let want_tok = step["token"].as_u64().unwrap() as u32;
                            logits = gpu.step(want_tok).unwrap();
                        }
                    }
                    out
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    assert_eq!(rank_logits[0], rank_logits[1]);
    assert_eq!(rank_logits[0], rank_logits[2]);
    for (step_idx, step) in steps.iter().enumerate() {
        let lp = log_softmax(&rank_logits[0][step_idx]);
        let want_tok = step["token"].as_u64().unwrap() as u32;
        let got_tok = lp.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).map(|(i, _)| i as u32).unwrap();
        assert_eq!(got_tok, want_tok, "GPU EP=3 step {step_idx}: top token mismatch");
    }
}
