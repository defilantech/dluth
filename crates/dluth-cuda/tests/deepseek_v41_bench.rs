//! Real DeepSeek-V4.1-Flash-1214 shape kernel & single-layer microbenchmark on NVIDIA GB10.
//!
//! Run on a GB10 with:
//!     cargo test --release -p dluth-cuda --test deepseek_v41_bench -- --ignored --nocapture

use dluth_core::{Backend, Buffer};
use dluth_cuda::{CudaDevice, Module};
use std::ffi::c_void;
use std::time::Instant;

fn alloc_pattern(dev: &CudaDevice, bytes: usize, seed: u8) -> Buffer {
    let buf = dev.alloc(bytes).unwrap();
    let mut data = vec![0u8; bytes];
    for (i, b) in data.iter_mut().enumerate() {
        *b = seed.wrapping_add((i.wrapping_mul(31) >> 4) as u8);
    }
    dev.upload(&buf, &data).unwrap();
    buf
}

fn alloc_f32_pattern(dev: &CudaDevice, len: usize, scale: f32) -> Buffer {
    let buf = dev.alloc(len * 4).unwrap();
    let data: Vec<f32> = (0..len).map(|i| (((i % 29) as f32) - 14.0) * scale).collect();
    // SAFETY: `f32` has no padding bytes and `data` lives through `upload`.
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, len * 4) };
    dev.upload(&buf, bytes).unwrap();
    buf
}

fn bench_kernel<F: FnMut()>(dev: &CudaDevice, warmup: usize, iters: usize, mut f: F) -> f64 {
    for _ in 0..warmup {
        f();
    }
    dev.synchronize().unwrap();
    let t0 = Instant::now();
    for _ in 0..iters {
        f();
    }
    dev.synchronize().unwrap();
    t0.elapsed().as_secs_f64() * 1e6 / iters as f64
}

#[test]
#[ignore = "benchmarks real DeepSeek-V4.1-Flash-1214 kernel shapes on a GB10"]
fn bench_1214_shapes_on_gb10() {
    let dev = CudaDevice::open(0).unwrap();
    let module = Module::load_embedded(&dev).unwrap();

    // Real DeepSeek-V4.1-Flash-1214 dimensions:
    let h: u32 = 5120;
    let inter: u32 = 2304;
    let nh: u32 = 64;
    let d: u32 = 512;
    let q_lora: u32 = 1280;
    let o_groups: u32 = 8;
    let o_lora: u32 = 1024;
    let vocab: u32 = 129_280;
    let win: u32 = 2048;
    let topk: u32 = 2048;

    let x_h = alloc_f32_pattern(&dev, h as usize, 0.05);
    let x_inter = alloc_f32_pattern(&dev, inter as usize, 0.05);
    let out_inter = alloc_f32_pattern(&dev, inter as usize, 0.0);
    let out_h = alloc_f32_pattern(&dev, h as usize, 0.0);
    let out_q = alloc_f32_pattern(&dev, (nh * d) as usize, 0.0);
    let x_qr = alloc_f32_pattern(&dev, q_lora as usize, 0.05);
    let out_logits = alloc_f32_pattern(&dev, vocab as usize, 0.0);

    // 1. Vectorized 4-warp MXFP4 GEMV [2304, 5120] and fused gate+up+SiLU [2304, 5120].
    let mxfp4_codes = alloc_pattern(&dev, (inter * h / 2) as usize, 0x35);
    let mxfp4_scales = alloc_pattern(&dev, (inter * h / 32) as usize, 125);
    let mxfp4_codes3 = alloc_pattern(&dev, (inter * h / 2) as usize, 0x57);
    let mxfp4_scales3 = alloc_pattern(&dev, (inter * h / 32) as usize, 125);
    let k_mxfp4 = module.kernel("ds_mxfp4_matvec").unwrap();
    let us_mxfp4_up = bench_kernel(&dev, 10, 100, || {
        let mut c = mxfp4_codes.handle;
        let mut s = mxfp4_scales.handle;
        let mut x = x_h.handle;
        let mut o = out_inter.handle;
        let mut r = inter;
        let mut k = h;
        let mut acc = 0u32;
        let mut args: [*mut c_void; 7] = [
            &mut c as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
            &mut x as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut acc as *mut _ as *mut c_void,
        ];
        // SAFETY: benchmark buffers sized for `[inter, h]` MXFP4 matvec.
        unsafe { k_mxfp4.launch((r.div_ceil(4), 1, 1), (32, 4, 1), &mut args) }.unwrap();
    });
    let mxfp4_bytes = (inter * h / 2 + inter * h / 32) as f64;
    let mxfp4_gbps = mxfp4_bytes / (us_mxfp4_up * 1e-6) / 1e9;

    // 1b. Fused 2-expert EP=3 routed gate+up+SiLU (`top_k=6`, 2 distinct cold local active experts).
    let p1c = dev.alloc(16).unwrap();
    let p1s = dev.alloc(16).unwrap();
    let p3c = dev.alloc(16).unwrap();
    let p3s = dev.alloc(16).unwrap();
    let p2c = dev.alloc(16).unwrap();
    let p2s = dev.alloc(16).unwrap();
    let mxfp4_codes_b = alloc_pattern(&dev, (inter * h / 2) as usize, 0x41);
    let mxfp4_scales_b = alloc_pattern(&dev, (inter * h / 32) as usize, 125);
    let mxfp4_codes3_b = alloc_pattern(&dev, (inter * h / 2) as usize, 0x63);
    let mxfp4_scales3_b = alloc_pattern(&dev, (inter * h / 32) as usize, 125);
    let mxfp4_d_codes = alloc_pattern(&dev, (h * inter / 2) as usize, 0x24);
    let mxfp4_d_scales = alloc_pattern(&dev, (h * inter / 32) as usize, 125);
    let mxfp4_d_codes_b = alloc_pattern(&dev, (h * inter / 2) as usize, 0x29);
    let mxfp4_d_scales_b = alloc_pattern(&dev, (h * inter / 32) as usize, 125);
    let pair = |a: u64, b: u64| [a.to_le_bytes(), b.to_le_bytes()].concat();
    dev.upload(&p1c, &pair(mxfp4_codes.handle, mxfp4_codes_b.handle)).unwrap();
    dev.upload(&p1s, &pair(mxfp4_scales.handle, mxfp4_scales_b.handle)).unwrap();
    dev.upload(&p3c, &pair(mxfp4_codes3.handle, mxfp4_codes3_b.handle)).unwrap();
    dev.upload(&p3s, &pair(mxfp4_scales3.handle, mxfp4_scales3_b.handle)).unwrap();
    dev.upload(&p2c, &pair(mxfp4_d_codes.handle, mxfp4_d_codes_b.handle)).unwrap();
    dev.upload(&p2s, &pair(mxfp4_d_scales.handle, mxfp4_d_scales_b.handle)).unwrap();
    let chosen_ids = dev.alloc(24).unwrap();
    let ids_host: [u32; 6] = [0, 1, 130, 131, 260, 261];
    // SAFETY: POD `[u32; 6]`.
    dev.upload(&chosen_ids, unsafe { std::slice::from_raw_parts(ids_host.as_ptr() as *const u8, 24) }).unwrap();
    let chosen_wts = alloc_f32_pattern(&dev, 6, 0.1);
    let moe_act = alloc_f32_pattern(&dev, (6 * inter) as usize, 0.0);
    let k_fused_gu = module.kernel("ds_mxfp4_gate_up_silu_routed").unwrap();
    let k_fused_down = module.kernel("ds_mxfp4_down_routed").unwrap();
    let us_fused_2exp_gu = bench_kernel(&dev, 10, 100, || {
        let mut a1c = p1c.handle;
        let mut a1s = p1s.handle;
        let mut a3c = p3c.handle;
        let mut a3s = p3s.handle;
        let mut x = x_h.handle;
        let mut ids = chosen_ids.handle;
        let mut wts = chosen_wts.handle;
        let mut act = moe_act.handle;
        let mut iu = inter;
        let mut hu = h;
        let mut off = 0u32;
        let mut loc = 2u32;
        let mut lim = 7.0f32;
        let mut args: [*mut c_void; 13] = [
            &mut a1c as *mut _ as *mut c_void,
            &mut a1s as *mut _ as *mut c_void,
            &mut a3c as *mut _ as *mut c_void,
            &mut a3s as *mut _ as *mut c_void,
            &mut x as *mut _ as *mut c_void,
            &mut ids as *mut _ as *mut c_void,
            &mut wts as *mut _ as *mut c_void,
            &mut act as *mut _ as *mut c_void,
            &mut iu as *mut _ as *mut c_void,
            &mut hu as *mut _ as *mut c_void,
            &mut off as *mut _ as *mut c_void,
            &mut loc as *mut _ as *mut c_void,
            &mut lim as *mut _ as *mut c_void,
        ];
        // SAFETY: benchmark buffers sized for 2 active local MXFP4 experts.
        unsafe { k_fused_gu.launch((inter.div_ceil(4), 6, 1), (32, 4, 1), &mut args) }.unwrap();
    });
    let us_fused_2exp_down = bench_kernel(&dev, 10, 100, || {
        let mut a2c = p2c.handle;
        let mut a2s = p2s.handle;
        let mut act = moe_act.handle;
        let mut ids = chosen_ids.handle;
        let mut out = out_h.handle;
        let mut hu = h;
        let mut iu = inter;
        let mut tk = 6u32;
        let mut off = 0u32;
        let mut loc = 2u32;
        let mut args: [*mut c_void; 10] = [
            &mut a2c as *mut _ as *mut c_void,
            &mut a2s as *mut _ as *mut c_void,
            &mut act as *mut _ as *mut c_void,
            &mut ids as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut hu as *mut _ as *mut c_void,
            &mut iu as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
            &mut off as *mut _ as *mut c_void,
            &mut loc as *mut _ as *mut c_void,
        ];
        // SAFETY: benchmark buffers sized for 2 active local MXFP4 down projections.
        unsafe { k_fused_down.launch((h.div_ceil(4), 1, 1), (32, 4, 1), &mut args) }.unwrap();
    });

    // 2. MXFP4 down [5120, 2304].
    let us_mxfp4_down = bench_kernel(&dev, 10, 100, || {
        let mut c = mxfp4_d_codes.handle;
        let mut s = mxfp4_d_scales.handle;
        let mut x = x_inter.handle;
        let mut o = out_h.handle;
        let mut r = h;
        let mut k = inter;
        let mut acc = 1u32;
        let mut args: [*mut c_void; 7] = [
            &mut c as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
            &mut x as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut acc as *mut _ as *mut c_void,
        ];
        // SAFETY: benchmark buffers sized for `[h, inter]` MXFP4 matvec.
        unsafe { k_mxfp4.launch((r.div_ceil(4), 1, 1), (32, 4, 1), &mut args) }.unwrap();
    });
    let mxfp4_d_gbps = mxfp4_bytes / (us_mxfp4_down * 1e-6) / 1e9;

    // 3. 2D FP8 GEMV [32768, 1280] (`wq_b`: 41.9 MB).
    let wqb_rows = nh * d;
    let fp8_vals = alloc_pattern(&dev, (wqb_rows * q_lora) as usize, 0x38);
    let fp8_scales = alloc_pattern(&dev, ((wqb_rows / 32) * (q_lora / 32)) as usize, 125);
    let k_fp8 = module.kernel("ds_fp8_block2d_matvec").unwrap();
    let us_wqb = bench_kernel(&dev, 5, 50, || {
        let mut v = fp8_vals.handle;
        let mut s = fp8_scales.handle;
        let mut x = x_qr.handle;
        let mut o = out_q.handle;
        let mut r = wqb_rows;
        let mut k = q_lora;
        let mut acc = 0u32;
        let mut args: [*mut c_void; 7] = [
            &mut v as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
            &mut x as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut acc as *mut _ as *mut c_void,
        ];
        // SAFETY: benchmark buffers sized for `[wqb_rows, q_lora]` 2D FP8 matvec.
        unsafe { k_fp8.launch((r.div_ceil(4), 1, 1), (32, 4, 1), &mut args) }.unwrap();
    });
    let wqb_bytes = (wqb_rows * q_lora + (wqb_rows / 32) * (q_lora / 32)) as f64;
    let wqb_gbps = wqb_bytes / (us_wqb * 1e-6) / 1e9;

    // 4. 2D FP8 Grouped wo_a (`o_groups=8, o_lora=1024, group_in=4096` -> 33.5 MB FP8!).
    let woa_rows = o_groups * o_lora;
    let group_in = (nh / o_groups) * d;
    let woa_vals = alloc_pattern(&dev, (woa_rows * group_in) as usize, 0x38);
    let woa_scales = alloc_pattern(&dev, ((woa_rows / 32) * (group_in / 32)) as usize, 125);
    let wo_mid = alloc_f32_pattern(&dev, woa_rows as usize, 0.0);
    let k_woa = module.kernel("ds_grouped_wo_a_fp8").unwrap();
    let us_woa = bench_kernel(&dev, 5, 50, || {
        let mut o = out_q.handle;
        let mut v = woa_vals.handle;
        let mut s = woa_scales.handle;
        let mut m = wo_mid.handle;
        let mut og = o_groups;
        let mut gin = group_in;
        let mut olr = o_lora;
        let mut args: [*mut c_void; 7] = [
            &mut o as *mut _ as *mut c_void,
            &mut v as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut og as *mut _ as *mut c_void,
            &mut gin as *mut _ as *mut c_void,
            &mut olr as *mut _ as *mut c_void,
        ];
        // SAFETY: benchmark buffers sized for `[o_groups * o_lora, group_in]` FP8 grouped wo_a.
        unsafe { k_woa.launch((woa_rows.div_ceil(4), 1, 1), (32, 4, 1), &mut args) }.unwrap();
    });
    let woa_bytes = (woa_rows * group_in + (woa_rows / 32) * (group_in / 32)) as f64;
    let woa_gbps = woa_bytes / (us_woa * 1e-6) / 1e9;

    // 5. Register-resident 128-thread Sparse Attention (64h, d=512, 2048 win + 2048 comp).
    let n_slots = win + topk;
    let win_kv = alloc_f32_pattern(&dev, (win * d) as usize, 0.02);
    let comp_kv = alloc_f32_pattern(&dev, (topk * d) as usize, 0.02);
    let sink = alloc_f32_pattern(&dev, nh as usize, 0.1);
    let idxs_vec: Vec<i32> = (0..n_slots as i32).collect();
    let idxs_buf = dev.alloc(idxs_vec.len() * 4).unwrap();
    // SAFETY: POD `Vec<i32>`.
    let idx_bytes = unsafe { std::slice::from_raw_parts(idxs_vec.as_ptr() as *const u8, idxs_vec.len() * 4) };
    dev.upload(&idxs_buf, idx_bytes).unwrap();
    let attn_o = alloc_f32_pattern(&dev, (nh * d) as usize, 0.0);
    let k_attn = module.kernel("ds_sparse_attn_token").unwrap();
    let us_attn = bench_kernel(&dev, 5, 50, || {
        let mut q = out_q.handle;
        let mut wk = win_kv.handle;
        let mut ck = comp_kv.handle;
        let mut sk = sink.handle;
        let mut ix = idxs_buf.handle;
        let mut o = attn_o.handle;
        let mut nhu = nh;
        let mut du = d;
        let mut winu = win;
        let mut nsu = n_slots;
        let mut inv_sd = (d as f32).powf(-0.5);
        let mut args: [*mut c_void; 11] = [
            &mut q as *mut _ as *mut c_void,
            &mut wk as *mut _ as *mut c_void,
            &mut ck as *mut _ as *mut c_void,
            &mut sk as *mut _ as *mut c_void,
            &mut ix as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut nhu as *mut _ as *mut c_void,
            &mut du as *mut _ as *mut c_void,
            &mut winu as *mut _ as *mut c_void,
            &mut nsu as *mut _ as *mut c_void,
            &mut inv_sd as *mut _ as *mut c_void,
        ];
        // SAFETY: benchmark buffers sized for `[nh, d]` direct 2-buffer sparse attention.
        unsafe { k_attn.launch((nh, 1, 1), (128, 1, 1), &mut args) }.unwrap();
    });
    // Reference output from `ds_sparse_attn_token` for exact 1214-shape parity check.
    let mut ref_attn_bytes = vec![0u8; (nh * d * 4) as usize];
    dev.download(&attn_o, &mut ref_attn_bytes).unwrap();
    let ref_attn: Vec<f32> = ref_attn_bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();

    // 5b. Split-K Multi-Head FlashMQA (`ds_sparse_attn_splitk` + `ds_sparse_attn_combine`).
    let max_splits = 32u32;
    let partial_o = alloc_f32_pattern(&dev, (max_splits * nh * d) as usize, 0.0);
    let partial_m = alloc_f32_pattern(&dev, (max_splits * nh) as usize, 0.0);
    let partial_l = alloc_f32_pattern(&dev, (max_splits * nh) as usize, 0.0);
    let attn_o_sk = alloc_f32_pattern(&dev, (nh * d) as usize, 0.0);
    let k_splitk = module.kernel("ds_sparse_attn_splitk").unwrap();
    let k_combine = module.kernel("ds_sparse_attn_combine").unwrap();
    let mut best_splitk_us = f64::MAX;
    let mut best_splits = 1u32;
    for &splits in &[1u32, 12, 16, 24, 32] {
        let us = bench_kernel(&dev, 5, 50, || {
            let mut q = out_q.handle;
            let mut wk = win_kv.handle;
            let mut ck = comp_kv.handle;
            let mut sk = sink.handle;
            let mut ix = idxs_buf.handle;
            let mut o = attn_o_sk.handle;
            let mut po = partial_o.handle;
            let mut pm = partial_m.handle;
            let mut pl = partial_l.handle;
            let mut nhu = nh;
            let mut du = d;
            let mut winu = win;
            let mut nsu = n_slots;
            let mut sp = splits;
            let mut inv_sd = (d as f32).powf(-0.5);
            let mut args: [*mut c_void; 15] = [
                &mut q as *mut _ as *mut c_void,
                &mut wk as *mut _ as *mut c_void,
                &mut ck as *mut _ as *mut c_void,
                &mut sk as *mut _ as *mut c_void,
                &mut ix as *mut _ as *mut c_void,
                &mut o as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut pm as *mut _ as *mut c_void,
                &mut pl as *mut _ as *mut c_void,
                &mut nhu as *mut _ as *mut c_void,
                &mut du as *mut _ as *mut c_void,
                &mut winu as *mut _ as *mut c_void,
                &mut nsu as *mut _ as *mut c_void,
                &mut sp as *mut _ as *mut c_void,
                &mut inv_sd as *mut _ as *mut c_void,
            ];
            // SAFETY: benchmark buffers sized for `[nh, d]` Split-K FlashMQA.
            unsafe { k_splitk.launch((nh.div_ceil(16), splits, 1), (32, 8, 1), &mut args) }.unwrap();
            if splits > 1 {
                let mut cargs: [*mut c_void; 8] = [
                    &mut po as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pl as *mut _ as *mut c_void,
                    &mut sk as *mut _ as *mut c_void,
                    &mut o as *mut _ as *mut c_void,
                    &mut nhu as *mut _ as *mut c_void,
                    &mut du as *mut _ as *mut c_void,
                    &mut sp as *mut _ as *mut c_void,
                ];
                // SAFETY: benchmark buffers sized for Split-K combine.
                unsafe { k_combine.launch((nh, 1, 1), (128, 1, 1), &mut cargs) }.unwrap();
            }
        });
        let mut got_bytes = vec![0u8; (nh * d * 4) as usize];
        dev.download(&attn_o_sk, &mut got_bytes).unwrap();
        let got: Vec<f32> = got_bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
        let max_diff = ref_attn.iter().zip(got.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-5, "splitk(splits={splits}) max_diff={max_diff}");
        println!("SparseAttn SK{splits:<2}[64h, 4096kv] : {us:8.1} us (max_diff={max_diff:.2e})");
        if us < best_splitk_us {
            best_splitk_us = us;
            best_splits = splits;
        }
    }

    // 6. Vectorized 4-warp BF16 lm_head [129280, 5120] (1.32 GB) + TP=3 row-sharded [43094, 5120].
    let head_w = alloc_pattern(&dev, (vocab * h * 2) as usize, 0x3c);
    let k_bf16 = module.kernel("ds_bf16_matvec").unwrap();
    let us_head = bench_kernel(&dev, 3, 20, || {
        let mut w = head_w.handle;
        let mut x = x_h.handle;
        let mut o = out_logits.handle;
        let mut r = vocab;
        let mut k = h;
        let mut acc = 0u32;
        let mut args: [*mut c_void; 6] = [
            &mut w as *mut _ as *mut c_void,
            &mut x as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut acc as *mut _ as *mut c_void,
        ];
        // SAFETY: benchmark buffers sized for `[vocab, h]` BF16 matvec.
        unsafe { k_bf16.launch((r.div_ceil(4), 1, 1), (32, 4, 1), &mut args) }.unwrap();
    });
    let head_bytes = (vocab * h * 2) as f64;
    let head_gbps = head_bytes / (us_head * 1e-6) / 1e9;

    let tp_vocab = vocab.div_ceil(3);
    let us_head_tp3 = bench_kernel(&dev, 3, 30, || {
        let mut w = head_w.handle;
        let mut x = x_h.handle;
        let mut o = out_logits.handle;
        let mut r = tp_vocab;
        let mut k = h;
        let mut acc = 0u32;
        let mut args: [*mut c_void; 6] = [
            &mut w as *mut _ as *mut c_void,
            &mut x as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut acc as *mut _ as *mut c_void,
        ];
        // SAFETY: benchmark buffers sized for `[tp_vocab, h]` BF16 matvec.
        unsafe { k_bf16.launch((r.div_ceil(4), 1, 1), (32, 4, 1), &mut args) }.unwrap();
    });

    // 7. Stage B EP=3 + TP=3 sharded worst-case rank 0 (`24` heads = 3/8 o_groups, `768` shared).
    let tp_nh = 24u32;
    let tp_og = 3u32;
    let tp_wqb_rows = tp_nh * d;
    let us_wqb_tp3 = bench_kernel(&dev, 5, 50, || {
        let mut v = fp8_vals.handle;
        let mut s = fp8_scales.handle;
        let mut x = x_qr.handle;
        let mut o = out_q.handle;
        let mut r = tp_wqb_rows;
        let mut k = q_lora;
        let mut acc = 0u32;
        let mut args: [*mut c_void; 7] = [
            &mut v as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
            &mut x as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut acc as *mut _ as *mut c_void,
        ];
        // SAFETY: benchmark buffers sized for `[tp_wqb_rows, q_lora]` 2D FP8 matvec.
        unsafe { k_fp8.launch((r.div_ceil(4), 1, 1), (32, 4, 1), &mut args) }.unwrap();
    });
    let us_woa_tp3 = bench_kernel(&dev, 5, 50, || {
        let mut o = out_q.handle;
        let mut v = woa_vals.handle;
        let mut s = woa_scales.handle;
        let mut m = wo_mid.handle;
        let mut og = tp_og;
        let mut gin = group_in;
        let mut olr = o_lora;
        let mut args: [*mut c_void; 7] = [
            &mut o as *mut _ as *mut c_void,
            &mut v as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut og as *mut _ as *mut c_void,
            &mut gin as *mut _ as *mut c_void,
            &mut olr as *mut _ as *mut c_void,
        ];
        // SAFETY: benchmark buffers sized for `[3 * 1024, 4096]` FP8 grouped wo_a.
        unsafe { k_woa.launch(((tp_og * o_lora).div_ceil(4), 1, 1), (32, 4, 1), &mut args) }.unwrap();
    });
    let tp_splits = 48u32;
    let partial_o_tp = alloc_f32_pattern(&dev, (tp_splits * tp_nh * d) as usize, 0.0);
    let partial_m_tp = alloc_f32_pattern(&dev, (tp_splits * tp_nh) as usize, 0.0);
    let partial_l_tp = alloc_f32_pattern(&dev, (tp_splits * tp_nh) as usize, 0.0);
    let us_attn_tp3 = bench_kernel(&dev, 5, 50, || {
        let mut q = out_q.handle;
        let mut wk = win_kv.handle;
        let mut ck = comp_kv.handle;
        let mut sk = sink.handle;
        let mut ix = idxs_buf.handle;
        let mut o = attn_o_sk.handle;
        let mut po = partial_o_tp.handle;
        let mut pm = partial_m_tp.handle;
        let mut pl = partial_l_tp.handle;
        let mut nhu = tp_nh;
        let mut du = d;
        let mut winu = win;
        let mut nsu = n_slots;
        let mut sp = tp_splits;
        let mut inv_sd = (d as f32).powf(-0.5);
        let mut args: [*mut c_void; 15] = [
            &mut q as *mut _ as *mut c_void,
            &mut wk as *mut _ as *mut c_void,
            &mut ck as *mut _ as *mut c_void,
            &mut sk as *mut _ as *mut c_void,
            &mut ix as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut pl as *mut _ as *mut c_void,
            &mut nhu as *mut _ as *mut c_void,
            &mut du as *mut _ as *mut c_void,
            &mut winu as *mut _ as *mut c_void,
            &mut nsu as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut inv_sd as *mut _ as *mut c_void,
        ];
        // SAFETY: benchmark buffers sized for `[24, 512]` Split-K FlashMQA with 48 splits.
        unsafe { k_splitk.launch((tp_nh.div_ceil(16), tp_splits, 1), (32, 8, 1), &mut args) }.unwrap();
        let mut cargs: [*mut c_void; 8] = [
            &mut po as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut pl as *mut _ as *mut c_void,
            &mut sk as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut nhu as *mut _ as *mut c_void,
            &mut du as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
        ];
        // SAFETY: benchmark buffers sized for 48-split combine on 24 heads.
        unsafe { k_combine.launch((tp_nh, 1, 1), (128, 1, 1), &mut cargs) }.unwrap();
    });

    // 8. GPU Indexer (32h x 128d, 8192 compressed slots = 32K context) + GPU Radix Top-K (2048).
    let ih = 32u32;
    let idim = 128u32;
    let comp_len = 8192u32;
    let d_iq = alloc_f32_pattern(&dev, (ih * idim) as usize, 0.05);
    let d_ik = alloc_f32_pattern(&dev, (comp_len * idim) as usize, 0.05);
    let d_iw = alloc_f32_pattern(&dev, ih as usize, 0.1);
    let d_sc = alloc_f32_pattern(&dev, comp_len as usize, 0.0);
    let d_tk = dev.alloc((topk * 4) as usize).unwrap();
    let k_idx_sc = module.kernel("ds_indexer_scores").unwrap();
    let k_idx_tk = module.kernel("ds_select_topk_compressed").unwrap();
    let us_indexer = bench_kernel(&dev, 5, 50, || {
        let mut p_iq = d_iq.handle;
        let mut p_ik = d_ik.handle;
        let mut p_iw = d_iw.handle;
        let mut p_cm = 0u64;
        let mut p_sc = d_sc.handle;
        let mut ihu = ih;
        let mut idu = idim;
        let mut clu = comp_len;
        let mut args: [*mut c_void; 8] = [
            &mut p_iq as *mut _ as *mut c_void,
            &mut p_ik as *mut _ as *mut c_void,
            &mut p_iw as *mut _ as *mut c_void,
            &mut p_cm as *mut _ as *mut c_void,
            &mut p_sc as *mut _ as *mut c_void,
            &mut ihu as *mut _ as *mut c_void,
            &mut idu as *mut _ as *mut c_void,
            &mut clu as *mut _ as *mut c_void,
        ];
        // SAFETY: benchmark buffers sized for `[32, 128]` indexer over 8192 slots.
        unsafe { k_idx_sc.launch((comp_len.div_ceil(8), 1, 1), (32, 8, 1), &mut args) }.unwrap();
        let mut p_out = d_tk.handle;
        let mut tku = topk;
        let mut offu = win;
        let mut targs: [*mut c_void; 6] = [
            &mut p_sc as *mut _ as *mut c_void,
            &mut p_cm as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut clu as *mut _ as *mut c_void,
            &mut tku as *mut _ as *mut c_void,
            &mut offu as *mut _ as *mut c_void,
        ];
        // SAFETY: benchmark buffers sized for 8192 -> 2048 radix top-k.
        unsafe { k_idx_tk.launch((1, 1, 1), (256, 1, 1), &mut targs) }.unwrap();
    });

    // 9. Batched B=16 prefill GEMM (`ds_fp8_block2d_gemm` on full 41.9 MB `wq_b` & `ds_grouped_wo_a_fp8_batch`).
    let batch = 16u32;
    let x_qr_b = alloc_f32_pattern(&dev, (batch * q_lora) as usize, 0.05);
    let out_q_b = alloc_f32_pattern(&dev, (batch * wqb_rows) as usize, 0.0);
    let wo_mid_b = alloc_f32_pattern(&dev, (batch * woa_rows) as usize, 0.0);
    let k_fp8_gemm = module.kernel("ds_fp8_block2d_gemm").unwrap();
    let k_woa_batch = module.kernel("ds_grouped_wo_a_fp8_batch").unwrap();
    let us_wqb_b16 = bench_kernel(&dev, 3, 20, || {
        let mut v = fp8_vals.handle;
        let mut s = fp8_scales.handle;
        let mut x = x_qr_b.handle;
        let mut o = out_q_b.handle;
        let mut r = wqb_rows;
        let mut k = q_lora;
        let mut b = batch;
        let mut acc = 0u32;
        let mut args: [*mut c_void; 8] = [
            &mut v as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
            &mut x as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut acc as *mut _ as *mut c_void,
        ];
        // SAFETY: benchmark buffers sized for `[16, 32768]` x `[32768, 1280]` FP8 Tensor Core GEMM.
        unsafe { k_fp8_gemm.launch((r.div_ceil(64), 1, 1), (128, 1, 1), &mut args) }.unwrap();
    });
    let us_woa_b16 = bench_kernel(&dev, 3, 20, || {
        let mut o = out_q_b.handle;
        let mut v = woa_vals.handle;
        let mut s = woa_scales.handle;
        let mut m = wo_mid_b.handle;
        let mut og = o_groups;
        let mut gin = group_in;
        let mut olr = o_lora;
        let mut b = batch;
        let mut args: [*mut c_void; 8] = [
            &mut o as *mut _ as *mut c_void,
            &mut v as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut og as *mut _ as *mut c_void,
            &mut gin as *mut _ as *mut c_void,
            &mut olr as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
        ];
        // SAFETY: benchmark buffers sized for `[16, 8*4096]` FP8 Tensor Core grouped wo_a.
        unsafe { k_woa_batch.launch((woa_rows.div_ceil(32), 1, 1), (64, 1, 1), &mut args) }.unwrap();
    });

    // 10. Real 1214/1017 sparse attention slot count (`sliding_window=128 + index_topk=512 = 640` slots) at TP=3 (24h).
    let real_slots = 640u32;
    let real_splits = 24u32;
    let us_attn_real_tp3 = bench_kernel(&dev, 5, 50, || {
        let mut q = out_q.handle;
        let mut wk = win_kv.handle;
        let mut ck = comp_kv.handle;
        let mut sk = sink.handle;
        let mut ix = idxs_buf.handle;
        let mut o = attn_o_sk.handle;
        let mut po = partial_o_tp.handle;
        let mut pm = partial_m_tp.handle;
        let mut pl = partial_l_tp.handle;
        let mut nhu = tp_nh;
        let mut du = d;
        let mut winu = 128u32;
        let mut nsu = real_slots;
        let mut sp = real_splits;
        let mut inv_sd = (d as f32).powf(-0.5);
        let mut args: [*mut c_void; 15] = [
            &mut q as *mut _ as *mut c_void,
            &mut wk as *mut _ as *mut c_void,
            &mut ck as *mut _ as *mut c_void,
            &mut sk as *mut _ as *mut c_void,
            &mut ix as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut pl as *mut _ as *mut c_void,
            &mut nhu as *mut _ as *mut c_void,
            &mut du as *mut _ as *mut c_void,
            &mut winu as *mut _ as *mut c_void,
            &mut nsu as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut inv_sd as *mut _ as *mut c_void,
        ];
        // SAFETY: benchmark buffers sized for `[24, 512]` Split-K FlashMQA on 640 real slots.
        unsafe { k_splitk.launch((tp_nh.div_ceil(16), real_splits, 1), (32, 8, 1), &mut args) }.unwrap();
        let mut cargs: [*mut c_void; 8] = [
            &mut po as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut pl as *mut _ as *mut c_void,
            &mut sk as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut nhu as *mut _ as *mut c_void,
            &mut du as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
        ];
        // SAFETY: benchmark buffers sized for 24-split combine on 24 heads.
        unsafe { k_combine.launch((tp_nh, 1, 1), (128, 1, 1), &mut cargs) }.unwrap();
    });

    println!("=== DeepSeek-V4.1-Flash-1214 GB10 Optimized Kernel Benchmark ===");
    println!("MXFP4 up       [2304 x 5120] : {us_mxfp4_up:8.1} us ({mxfp4_gbps:6.1} GB/s)");
    println!("MXFP4 down     [5120 x 2304] : {us_mxfp4_down:8.1} us ({mxfp4_d_gbps:6.1} GB/s)");
    println!(
        "MXFP4 fused2gu [2x2x2304x5120]: {us_fused_2exp_gu:7.1} us ({:.1} GB/s)",
        4.0 * mxfp4_bytes / (us_fused_2exp_gu * 1e-6) / 1e9
    );
    println!(
        "MXFP4 fused2dn [2x5120x2304] : {us_fused_2exp_down:8.1} us ({:.1} GB/s)",
        2.0 * mxfp4_bytes / (us_fused_2exp_down * 1e-6) / 1e9
    );
    println!("FP8   wq_b     [32768 x 1280]: {us_wqb:8.1} us ({wqb_gbps:6.1} GB/s)");
    println!("FP8   wo_a     [8x1024x4096] : {us_woa:8.1} us ({woa_gbps:6.1} GB/s)");
    println!("SparseAttn old [64h, 4096kv] : {us_attn:8.1} us");
    println!(
        "SparseAttn best[SK{best_splits:<2}]        : {best_splitk_us:8.1} us ({:.2}x faster)",
        us_attn / best_splitk_us
    );
    println!("Indexer+TopK   [8192 -> 2048]: {us_indexer:8.1} us");
    println!("BF16  head     [129280x5120] : {us_head:8.1} us ({head_gbps:6.1} GB/s)");
    println!("--- Batched Prefill (B=16, cold >33 MB weights read ONCE) ---");
    println!(
        "FP8   wq_b B16 [16x32768x1280]: {us_wqb_b16:7.1} us ({:.1} us/tok, {:.1}x per-tok speedup)",
        us_wqb_b16 / 16.0,
        (us_wqb * 16.0) / us_wqb_b16
    );
    println!(
        "FP8   wo_a B16 [16x8x1024x4096]: {us_woa_b16:6.1} us ({:.1} us/tok, {:.1}x per-tok speedup)",
        us_woa_b16 / 16.0,
        (us_woa * 16.0) / us_woa_b16
    );
    println!("--- Stage B EP=3 + TP=3 (rank 0: 24h / 3 o_groups / 768 shared / 43094 vocab) ---");
    println!("FP8   wq_b TP3 [12288 x 1280]: {us_wqb_tp3:8.1} us");
    println!("FP8   wo_a TP3 [3x1024x4096] : {us_woa_tp3:8.1} us");
    println!("SparseAttn TP3 [24h, SK48]   : {us_attn_tp3:8.1} us (4096 slots)");
    println!("SparseAttn TP3 [24h, SK24]   : {us_attn_real_tp3:8.1} us (640 real 1214 slots)");
    println!("BF16  head TP3 [43094 x 5120]: {us_head_tp3:8.1} us");

    // Cold-DRAM 40L EP=3+TP=3 decode projection using measured cold GB/s (real 640-slot 1214 config):
    let cold_fp8_gbps = wqb_gbps.min(woa_gbps);
    let cold_mxfp4_gbps = 2.0 * mxfp4_bytes / (us_fused_2exp_down * 1e-6) / 1e9;
    let dense_tp3_bytes: f64 = 12288.0 * 1280.0
        + 3.0 * 1024.0 * 4096.0
        + 5120.0 * 3072.0
        + 3.0 * 768.0 * 5120.0
        + 1280.0 * 5120.0
        + 5120.0 * 512.0
        + 384.0 * 5120.0 * 2.0;
    let routed_2exp_bytes = 6.0 * mxfp4_bytes;
    let cold_layer_us = (dense_tp3_bytes / (cold_fp8_gbps * 1e9)) * 1e6
        + (routed_2exp_bytes / (cold_mxfp4_gbps * 1e9)) * 1e6
        + us_attn_real_tp3
        + us_indexer * 0.2
        + 30.0; // ~2x 20 KiB RoCE v2 AllReduces
    let cold_tp3_ms = (cold_layer_us * 40.0 + us_head_tp3) / 1000.0;
    println!("Cold-DRAM 40L EP=3+TP=3 dec  : {cold_tp3_ms:.1} ms/tok ({:.1} tok/s)", 1000.0 / cold_tp3_ms);
}

#[test]
#[ignore = "benchmarks real DeepSeek-V4.1-Flash-1214 B=6 verify kernels on a GB10"]
fn bench_wave8_b6_decode_on_gb10() {
    let dev = CudaDevice::open(0).unwrap();
    let module = Module::load_embedded(&dev).unwrap();

    let h: u32 = 5120;
    let inter: u32 = 2304;
    let batch: u32 = 6;
    let top_k: u32 = 6;
    let n_local_active: usize = 10; // ~10 unique local experts out of 128 on EP=3 at B=6, top_k=6 (~188 MB cold DRAM!)
    let d: u32 = 512;
    let tp_nh: u32 = 24;
    let hc: u32 = 4;

    // 1. Cold 10-expert B=6 routed MoE (`gate_up_silu_grouped` + `act_quant_fp8_pack_routed` + `down_grouped` + `moe_sum_partials`).
    let mut w1c_bufs = Vec::with_capacity(n_local_active);
    let mut w1s_bufs = Vec::with_capacity(n_local_active);
    let mut w3c_bufs = Vec::with_capacity(n_local_active);
    let mut w3s_bufs = Vec::with_capacity(n_local_active);
    let mut w2c_bufs = Vec::with_capacity(n_local_active);
    let mut w2s_bufs = Vec::with_capacity(n_local_active);
    for e in 0..n_local_active {
        let s = (e as u8).wrapping_mul(17).wrapping_add(3);
        w1c_bufs.push(alloc_pattern(&dev, (inter * h / 2) as usize, s));
        w1s_bufs.push(alloc_pattern(&dev, (inter * h / 32) as usize, 125));
        w3c_bufs.push(alloc_pattern(&dev, (inter * h / 2) as usize, s.wrapping_add(1)));
        w3s_bufs.push(alloc_pattern(&dev, (inter * h / 32) as usize, 125));
        w2c_bufs.push(alloc_pattern(&dev, (h * inter / 2) as usize, s.wrapping_add(2)));
        w2s_bufs.push(alloc_pattern(&dev, (h * inter / 32) as usize, 125));
    }
    let upload_ptrs = |bufs: &[Buffer]| -> Buffer {
        let ptrs: Vec<u64> = bufs.iter().map(|b| b.handle).collect();
        let out = dev.alloc(ptrs.len() * 8).unwrap();
        // SAFETY: `u64` has no padding bytes.
        let bytes = unsafe { std::slice::from_raw_parts(ptrs.as_ptr() as *const u8, ptrs.len() * 8) };
        dev.upload(&out, bytes).unwrap();
        out
    };
    let p1c = upload_ptrs(&w1c_bufs);
    let p1s = upload_ptrs(&w1s_bufs);
    let p3c = upload_ptrs(&w3c_bufs);
    let p3s = upload_ptrs(&w3s_bufs);
    let p2c = upload_ptrs(&w2c_bufs);
    let p2s = upload_ptrs(&w2s_bufs);

    // 12 local assignments across 10 unique local experts (2 experts shared by 2 tokens, 8 by 1 token).
    let mut chosen_ids_host = vec![200u32; (batch * top_k) as usize]; // remote by default
    let assign: [(u32, u32, u32); 12] = [
        (0, 0, 0),
        (0, 1, 1),
        (1, 0, 0),
        (1, 1, 2),
        (2, 0, 1),
        (2, 1, 3),
        (3, 0, 4),
        (3, 1, 5),
        (4, 0, 6),
        (4, 1, 7),
        (5, 0, 8),
        (5, 1, 9),
    ];
    for (tok, slot, e) in assign {
        chosen_ids_host[(tok * top_k + slot) as usize] = e;
    }
    let chosen_ids = dev.alloc(chosen_ids_host.len() * 4).unwrap();
    // SAFETY: `u32` has no padding bytes.
    dev.upload(&chosen_ids, unsafe {
        std::slice::from_raw_parts(chosen_ids_host.as_ptr() as *const u8, chosen_ids_host.len() * 4)
    })
    .unwrap();
    let chosen_wts = alloc_f32_pattern(&dev, (batch * top_k) as usize, 0.1);
    let x_e4m3 = alloc_pattern(&dev, (batch * h) as usize, 0x38);
    let x_scales = alloc_f32_pattern(&dev, (batch * h / 32) as usize, 0.01);
    let moe_act = alloc_f32_pattern(&dev, (batch * top_k * inter) as usize, 0.0);
    let moe_act_e4m3 = alloc_pattern(&dev, (batch * top_k * inter) as usize, 0x38);
    let moe_act_scales = alloc_pattern(&dev, (batch * top_k * inter / 32) as usize, 125);
    let moe_partials = alloc_f32_pattern(&dev, (batch * top_k * h) as usize, 0.0);
    let moe_out = alloc_f32_pattern(&dev, (batch * h) as usize, 0.0);
    let grp_e = dev.alloc(64 * 4).unwrap();
    let grp_s = dev.alloc(64 * 4).unwrap();
    let grp_c = dev.alloc(64 * 4).unwrap();
    let grp_sl = dev.alloc(64 * 4).unwrap();
    let grp_n = dev.alloc(4).unwrap();

    let k_grp = module.kernel("ds_moe_group_tokens_par").unwrap();
    let k_gu = module.kernel("ds_mxfp4_fp8_tc_gate_up_silu_grouped").unwrap();
    let k_pack = module.kernel("ds_act_quant_fp8_pack_routed").unwrap();
    let k_dn = module.kernel("ds_mxfp4_fp8_tc_down_grouped").unwrap();
    let k_gu_b8 = module.kernel("ds_mxfp4_fp8_tc_gate_up_silu_pack_b8").unwrap();
    let k_dn_b8 = module.kernel("ds_mxfp4_fp8_tc_down_b8").unwrap();
    let k_sum = module.kernel("ds_moe_sum_partials").unwrap();
    let max_groups = (batch * top_k).min(128);
    let mut off = 0u32;
    let mut loc = 128u32;
    let mut lim = 7.0f32;

    // Run grouping once so grp_* are populated.
    {
        let mut ids = chosen_ids.handle;
        let mut bu = batch;
        let mut tk = top_k;
        let mut ge = grp_e.handle;
        let mut gs = grp_s.handle;
        let mut gc = grp_c.handle;
        let mut gsl = grp_sl.handle;
        let mut gn = grp_n.handle;
        let mut args: [*mut c_void; 10] = [
            &mut ids as *mut _ as *mut c_void,
            &mut bu as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
            &mut off as *mut _ as *mut c_void,
            &mut loc as *mut _ as *mut c_void,
            &mut ge as *mut _ as *mut c_void,
            &mut gs as *mut _ as *mut c_void,
            &mut gc as *mut _ as *mut c_void,
            &mut gsl as *mut _ as *mut c_void,
            &mut gn as *mut _ as *mut c_void,
        ];
        // SAFETY: benchmark buffers sized for grouping 36 slots across 128 experts.
        unsafe { k_grp.launch((1, 1, 1), (512, 1, 1), &mut args) }.unwrap();
    }

    let us_moe_gu = bench_kernel(&dev, 5, 30, || {
        let mut a1c = p1c.handle;
        let mut a1s = p1s.handle;
        let mut a3c = p3c.handle;
        let mut a3s = p3s.handle;
        let mut xe = x_e4m3.handle;
        let mut xs = x_scales.handle;
        let mut wt = chosen_wts.handle;
        let mut ge = grp_e.handle;
        let mut gs = grp_s.handle;
        let mut gc = grp_c.handle;
        let mut gsl = grp_sl.handle;
        let mut gn = grp_n.handle;
        let mut act = moe_act.handle;
        let mut iu = inter;
        let mut hu = h;
        let mut tk = top_k;
        let mut args: [*mut c_void; 17] = [
            &mut a1c as *mut _ as *mut c_void,
            &mut a1s as *mut _ as *mut c_void,
            &mut a3c as *mut _ as *mut c_void,
            &mut a3s as *mut _ as *mut c_void,
            &mut xe as *mut _ as *mut c_void,
            &mut xs as *mut _ as *mut c_void,
            &mut wt as *mut _ as *mut c_void,
            &mut ge as *mut _ as *mut c_void,
            &mut gs as *mut _ as *mut c_void,
            &mut gc as *mut _ as *mut c_void,
            &mut gsl as *mut _ as *mut c_void,
            &mut gn as *mut _ as *mut c_void,
            &mut act as *mut _ as *mut c_void,
            &mut iu as *mut _ as *mut c_void,
            &mut hu as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
            &mut lim as *mut _ as *mut c_void,
        ];
        // SAFETY: benchmark buffers sized for 10 active local experts.
        unsafe { k_gu.launch((inter.div_ceil(64), max_groups, 1), (128, 1, 1), &mut args) }.unwrap();
    });
    let us_moe_pack = bench_kernel(&dev, 5, 50, || {
        let mut act = moe_act.handle;
        let mut ids = chosen_ids.handle;
        let mut ae = moe_act_e4m3.handle;
        let mut asc = moe_act_scales.handle;
        let mut iu = inter;
        let mut tk = top_k;
        let mut args: [*mut c_void; 8] = [
            &mut act as *mut _ as *mut c_void,
            &mut ids as *mut _ as *mut c_void,
            &mut ae as *mut _ as *mut c_void,
            &mut asc as *mut _ as *mut c_void,
            &mut iu as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
            &mut off as *mut _ as *mut c_void,
            &mut loc as *mut _ as *mut c_void,
        ];
        // SAFETY: benchmark buffers sized for `[6, 6, 2304]`.
        unsafe { k_pack.launch((inter / 32, top_k, batch), (32, 1, 1), &mut args) }.unwrap();
    });
    let us_moe_dn = bench_kernel(&dev, 5, 30, || {
        let mut a2c = p2c.handle;
        let mut a2s = p2s.handle;
        let mut ae = moe_act_e4m3.handle;
        let mut asc = moe_act_scales.handle;
        let mut ge = grp_e.handle;
        let mut gs = grp_s.handle;
        let mut gc = grp_c.handle;
        let mut gsl = grp_sl.handle;
        let mut gn = grp_n.handle;
        let mut part = moe_partials.handle;
        let mut hu = h;
        let mut iu = inter;
        let mut tk = top_k;
        let mut args: [*mut c_void; 13] = [
            &mut a2c as *mut _ as *mut c_void,
            &mut a2s as *mut _ as *mut c_void,
            &mut ae as *mut _ as *mut c_void,
            &mut asc as *mut _ as *mut c_void,
            &mut ge as *mut _ as *mut c_void,
            &mut gs as *mut _ as *mut c_void,
            &mut gc as *mut _ as *mut c_void,
            &mut gsl as *mut _ as *mut c_void,
            &mut gn as *mut _ as *mut c_void,
            &mut part as *mut _ as *mut c_void,
            &mut hu as *mut _ as *mut c_void,
            &mut iu as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
        ];
        // SAFETY: benchmark buffers sized for 10 active local experts.
        unsafe { k_dn.launch((h.div_ceil(64), max_groups, 1), (128, 1, 1), &mut args) }.unwrap();
    });
    let us_moe_gu_b8 = bench_kernel(&dev, 5, 30, || {
        let mut a1c = p1c.handle;
        let mut a1s = p1s.handle;
        let mut a3c = p3c.handle;
        let mut a3s = p3s.handle;
        let mut xe = x_e4m3.handle;
        let mut xs = x_scales.handle;
        let mut wt = chosen_wts.handle;
        let mut ge = grp_e.handle;
        let mut gs = grp_s.handle;
        let mut gc = grp_c.handle;
        let mut gsl = grp_sl.handle;
        let mut gn = grp_n.handle;
        let mut oe = moe_act_e4m3.handle;
        let mut os = moe_act_scales.handle;
        let mut iu = inter;
        let mut hu = h;
        let mut tk = top_k;
        let mut args: [*mut c_void; 18] = [
            &mut a1c as *mut _ as *mut c_void,
            &mut a1s as *mut _ as *mut c_void,
            &mut a3c as *mut _ as *mut c_void,
            &mut a3s as *mut _ as *mut c_void,
            &mut xe as *mut _ as *mut c_void,
            &mut xs as *mut _ as *mut c_void,
            &mut wt as *mut _ as *mut c_void,
            &mut ge as *mut _ as *mut c_void,
            &mut gs as *mut _ as *mut c_void,
            &mut gc as *mut _ as *mut c_void,
            &mut gsl as *mut _ as *mut c_void,
            &mut gn as *mut _ as *mut c_void,
            &mut oe as *mut _ as *mut c_void,
            &mut os as *mut _ as *mut c_void,
            &mut iu as *mut _ as *mut c_void,
            &mut hu as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
            &mut lim as *mut _ as *mut c_void,
        ];
        // SAFETY: benchmark buffers sized for 10 active local experts.
        unsafe { k_gu_b8.launch((inter / 64, max_groups, 1), (128, 1, 1), &mut args) }.unwrap();
    });
    let us_moe_dn_b8 = bench_kernel(&dev, 5, 30, || {
        let mut a2c = p2c.handle;
        let mut a2s = p2s.handle;
        let mut ae = moe_act_e4m3.handle;
        let mut asc = moe_act_scales.handle;
        let mut ge = grp_e.handle;
        let mut gs = grp_s.handle;
        let mut gc = grp_c.handle;
        let mut gsl = grp_sl.handle;
        let mut gn = grp_n.handle;
        let mut part = moe_partials.handle;
        let mut hu = h;
        let mut iu = inter;
        let mut tk = top_k;
        let mut args: [*mut c_void; 13] = [
            &mut a2c as *mut _ as *mut c_void,
            &mut a2s as *mut _ as *mut c_void,
            &mut ae as *mut _ as *mut c_void,
            &mut asc as *mut _ as *mut c_void,
            &mut ge as *mut _ as *mut c_void,
            &mut gs as *mut _ as *mut c_void,
            &mut gc as *mut _ as *mut c_void,
            &mut gsl as *mut _ as *mut c_void,
            &mut gn as *mut _ as *mut c_void,
            &mut part as *mut _ as *mut c_void,
            &mut hu as *mut _ as *mut c_void,
            &mut iu as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
        ];
        // SAFETY: benchmark buffers sized for 10 active local experts.
        unsafe { k_dn_b8.launch((h / 64, max_groups, 1), (128, 1, 1), &mut args) }.unwrap();
    });

    let us_moe_sum = bench_kernel(&dev, 5, 50, || {
        let mut part = moe_partials.handle;
        let mut ids = chosen_ids.handle;
        let mut out = moe_out.handle;
        let mut hu = h;
        let mut tk = top_k;
        let mut args: [*mut c_void; 7] = [
            &mut part as *mut _ as *mut c_void,
            &mut ids as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut hu as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
            &mut off as *mut _ as *mut c_void,
            &mut loc as *mut _ as *mut c_void,
        ];
        // SAFETY: benchmark buffers sized for `[6, 6, 5120]` -> `[6, 5120]`.
        unsafe { k_sum.launch((h.div_ceil(256), batch, 1), (256, 1, 1), &mut args) }.unwrap();
    });

    // 2. B=6 FlashMQA (`24h`, 640 slots, `num_splits=8` vs `24h` single-split).
    let q_b6 = alloc_f32_pattern(&dev, (batch * tp_nh * d) as usize, 0.05);
    let win_kv = alloc_f32_pattern(&dev, (128 * d) as usize, 0.05);
    let batch_kv = alloc_f32_pattern(&dev, (batch * d) as usize, 0.05);
    let comp_kv = alloc_pattern(&dev, (512 * d * 2) as usize, 0x3c);
    let sink = alloc_f32_pattern(&dev, tp_nh as usize, 0.0);
    let mut idxs_h = vec![0i32; (batch * 640) as usize];
    for t in 0..batch as usize {
        for s in 0..640usize {
            idxs_h[t * 640 + s] = if s < 128 { s as i32 } else { (128 + batch as usize + (s - 128)) as i32 };
        }
    }
    let all_idxs = dev.alloc(idxs_h.len() * 4).unwrap();
    // SAFETY: `i32` has no padding bytes.
    dev.upload(&all_idxs, unsafe { std::slice::from_raw_parts(idxs_h.as_ptr() as *const u8, idxs_h.len() * 4) })
        .unwrap();
    let attn_o = alloc_f32_pattern(&dev, (batch * tp_nh * d) as usize, 0.0);
    let partial_o = alloc_f32_pattern(&dev, (batch * 8 * tp_nh * d) as usize, 0.0);
    let partial_m = alloc_f32_pattern(&dev, (batch * 8 * tp_nh) as usize, 0.0);
    let partial_l = alloc_f32_pattern(&dev, (batch * 8 * tp_nh) as usize, 0.0);
    let k_fmqa = module.kernel("ds_sparse_flash_mqa_tc_d512").unwrap();
    let k_fmqa24 = module.kernel("ds_sparse_flash_mqa_tc_d512_24h").unwrap();
    let k_comb = module.kernel("ds_sparse_attn_combine_batch").unwrap();
    let us_fmqa_sk8 = bench_kernel(&dev, 5, 50, || {
        let mut qp = q_b6.handle;
        let mut wk = win_kv.handle;
        let mut bk = batch_kv.handle;
        let mut ck = comp_kv.handle;
        let mut sk = sink.handle;
        let mut ix = all_idxs.handle;
        let mut op = attn_o.handle;
        let mut po = partial_o.handle;
        let mut pm = partial_m.handle;
        let mut pl = partial_l.handle;
        let mut nhu = tp_nh;
        let mut winu = 128u32;
        let mut bkvu = batch;
        let mut strd = 640u32;
        let mut nsu = 640u32;
        let mut sp = 8u32;
        let mut inv_sd = (d as f32).powf(-0.5);
        let mut args: [*mut c_void; 17] = [
            &mut qp as *mut _ as *mut c_void,
            &mut wk as *mut _ as *mut c_void,
            &mut bk as *mut _ as *mut c_void,
            &mut ck as *mut _ as *mut c_void,
            &mut sk as *mut _ as *mut c_void,
            &mut ix as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut pl as *mut _ as *mut c_void,
            &mut nhu as *mut _ as *mut c_void,
            &mut winu as *mut _ as *mut c_void,
            &mut bkvu as *mut _ as *mut c_void,
            &mut strd as *mut _ as *mut c_void,
            &mut nsu as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut inv_sd as *mut _ as *mut c_void,
        ];
        // SAFETY: benchmark buffers sized for `[6, 24, 512]` Split-K=8 FlashMQA.
        unsafe { k_fmqa.launch((2, sp, batch), (128, 1, 1), &mut args) }.unwrap();
        let mut du = d;
        let mut cargs: [*mut c_void; 8] = [
            &mut po as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut pl as *mut _ as *mut c_void,
            &mut sk as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut nhu as *mut _ as *mut c_void,
            &mut du as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
        ];
        // SAFETY: benchmark buffers sized for 8-split combine.
        unsafe { k_comb.launch((tp_nh, batch, 1), (128, 1, 1), &mut cargs) }.unwrap();
    });
    let us_fmqa_24h_sk1 = bench_kernel(&dev, 5, 50, || {
        let mut qp = q_b6.handle;
        let mut wk = win_kv.handle;
        let mut bk = batch_kv.handle;
        let mut ck = comp_kv.handle;
        let mut sk = sink.handle;
        let mut ix = all_idxs.handle;
        let mut op = attn_o.handle;
        let mut nhu = tp_nh;
        let mut winu = 128u32;
        let mut bkvu = batch;
        let mut strd = 640u32;
        let mut nsu = 640u32;
        let mut inv_sd = (d as f32).powf(-0.5);
        let mut args: [*mut c_void; 13] = [
            &mut qp as *mut _ as *mut c_void,
            &mut wk as *mut _ as *mut c_void,
            &mut bk as *mut _ as *mut c_void,
            &mut ck as *mut _ as *mut c_void,
            &mut sk as *mut _ as *mut c_void,
            &mut ix as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut nhu as *mut _ as *mut c_void,
            &mut winu as *mut _ as *mut c_void,
            &mut bkvu as *mut _ as *mut c_void,
            &mut strd as *mut _ as *mut c_void,
            &mut nsu as *mut _ as *mut c_void,
            &mut inv_sd as *mut _ as *mut c_void,
        ];
        // SAFETY: benchmark buffers sized for `[6, 24, 512]` 24h FlashMQA.
        unsafe { k_fmqa24.launch((1, 1, batch), (256, 1, 1), &mut args) }.unwrap();
    });

    // 3. B=6 `ds_hc_mixes_proj` (80 calls/sweep) and `ds_bf16_small_batch` (`compressor` 512x5120, `gate` 384x5120).
    let streams = alloc_f32_pattern(&dev, (batch * hc * h) as usize, 0.05);
    let hc_fn = alloc_f32_pattern(&dev, (24 * hc * h) as usize, 0.01);
    let hc_mix = alloc_f32_pattern(&dev, (batch * 24) as usize, 0.0);
    let hc_rstd = alloc_f32_pattern(&dev, batch as usize, 0.0);
    let k_hc = module.kernel("ds_hc_mixes_proj").unwrap();
    let us_hc_proj = bench_kernel(&dev, 10, 100, || {
        let mut sp = streams.handle;
        let mut fp = hc_fn.handle;
        let mut mp = hc_mix.handle;
        let mut rp = hc_rstd.handle;
        let mut hcu = hc;
        let mut hu = h;
        let mut bu = batch;
        let mut eps = 1e-6f32;
        let mut args: [*mut c_void; 8] = [
            &mut sp as *mut _ as *mut c_void,
            &mut fp as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut rp as *mut _ as *mut c_void,
            &mut hcu as *mut _ as *mut c_void,
            &mut hu as *mut _ as *mut c_void,
            &mut bu as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        // SAFETY: benchmark buffers sized for `hc=4, h=5120, batch=6`.
        unsafe { k_hc.launch((25, 1, 1), (256, 1, 1), &mut args) }.unwrap();
    });

    let gu_bytes = (n_local_active as f64) * 2.0 * (inter as f64 * h as f64) * (17.0 / 32.0);
    let dn_bytes = (n_local_active as f64) * (h as f64 * inter as f64) * (17.0 / 32.0);
    println!("=== Wave 8 B=6 1214 EP=3 Microbenchmark (GB10) ===");
    println!(
        "MoE 10-exp gate+up (125.3 MB): {us_moe_gu:7.1} us ({:5.1} GB/s) -> 40L = {:5.2} ms",
        gu_bytes / (us_moe_gu * 1e-6) / 1e9,
        us_moe_gu * 40.0 / 1000.0
    );
    println!(
        "MoE pack_routed              : {us_moe_pack:7.1} us              -> 40L = {:5.2} ms",
        us_moe_pack * 40.0 / 1000.0
    );
    println!(
        "MoE 10-exp down    ( 62.7 MB): {us_moe_dn:7.1} us ({:5.1} GB/s) -> 40L = {:5.2} ms",
        dn_bytes / (us_moe_dn * 1e-6) / 1e9,
        us_moe_dn * 40.0 / 1000.0
    );
    println!(
        "MoE sum_partials             : {us_moe_sum:7.1} us              -> 40L = {:5.2} ms",
        us_moe_sum * 40.0 / 1000.0
    );
    println!(
        "MoE 10-exp TOTAL   (188.0 MB): {:7.1} us ({:5.1} GB/s) -> 40L = {:5.2} ms",
        us_moe_gu + us_moe_pack + us_moe_dn + us_moe_sum,
        (gu_bytes + dn_bytes) / ((us_moe_gu + us_moe_pack + us_moe_dn + us_moe_sum) * 1e-6) / 1e9,
        (us_moe_gu + us_moe_pack + us_moe_dn + us_moe_sum) * 40.0 / 1000.0
    );
    println!(
        "W8  10-exp gu+pack (125.3 MB): {us_moe_gu_b8:7.1} us ({:5.1} GB/s) -> 40L = {:5.2} ms",
        gu_bytes / (us_moe_gu_b8 * 1e-6) / 1e9,
        us_moe_gu_b8 * 40.0 / 1000.0
    );
    println!(
        "W8  10-exp down_b8 ( 62.7 MB): {us_moe_dn_b8:7.1} us ({:5.1} GB/s) -> 40L = {:5.2} ms",
        dn_bytes / (us_moe_dn_b8 * 1e-6) / 1e9,
        us_moe_dn_b8 * 40.0 / 1000.0
    );
    println!(
        "W8  10-exp TOTAL   (188.0 MB): {:7.1} us ({:5.1} GB/s) -> 40L = {:5.2} ms (save {:+.2} ms!)",
        us_moe_gu_b8 + us_moe_dn_b8 + us_moe_sum,
        (gu_bytes + dn_bytes) / ((us_moe_gu_b8 + us_moe_dn_b8 + us_moe_sum) * 1e-6) / 1e9,
        (us_moe_gu_b8 + us_moe_dn_b8 + us_moe_sum) * 40.0 / 1000.0,
        ((us_moe_gu + us_moe_pack + us_moe_dn) - (us_moe_gu_b8 + us_moe_dn_b8)) * 40.0 / 1000.0
    );
    println!(
        "FlashMQA 24h B=6 640sk SK=8  : {us_fmqa_sk8:7.1} us              -> 40L = {:5.2} ms",
        us_fmqa_sk8 * 40.0 / 1000.0
    );
    println!(
        "FlashMQA 24h B=6 640sk 24h   : {us_fmqa_24h_sk1:7.1} us              -> 40L = {:5.2} ms",
        us_fmqa_24h_sk1 * 40.0 / 1000.0
    );
    println!(
        "hc_mixes_proj B=6 (80x/sw)   : {us_hc_proj:7.1} us              -> 80x = {:5.2} ms",
        us_hc_proj * 80.0 / 1000.0
    );

    // 4. Cold-DRAM B=6 FP8 b8 kernels (rotate across 4 copies so weights exceed L2 cache).
    let k_fp8_b8 = module.kernel("ds_fp8_tc_gemm_b8").unwrap();
    let k_woa_b8 = module.kernel("ds_grouped_wo_a_fp8_tc_b8").unwrap();
    let k_gu_b8 = module.kernel("ds_fp8_tc_gate_up_silu_b8").unwrap();
    let k_bf16_sb = module.kernel("ds_bf16_small_batch").unwrap();

    // wq_b: [12288, 1280] (16.2 MB x 4 = 65 MB cold)
    let wqb_v: Vec<Buffer> = (0..4).map(|i| alloc_pattern(&dev, 12288 * 1280, 0x20 + i)).collect();
    let wqb_s: Vec<Buffer> = (0..4).map(|_| alloc_pattern(&dev, (12288 / 32) * (1280 / 32), 125)).collect();
    let mut idx_wqb = 0usize;
    let us_wqb_b8 = bench_kernel(&dev, 8, 40, || {
        let i = idx_wqb & 3;
        idx_wqb += 1;
        let mut vp = wqb_v[i].handle;
        let mut sp = wqb_s[i].handle;
        let mut xe = x_e4m3.handle;
        let mut xs = x_scales.handle;
        let mut op = attn_o.handle;
        let mut r = 12288u32;
        let mut c = 1280u32;
        let mut bu = batch;
        let mut acc = 0u32;
        let mut args: [*mut c_void; 9] = [
            &mut vp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut xe as *mut _ as *mut c_void,
            &mut xs as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut bu as *mut _ as *mut c_void,
            &mut acc as *mut _ as *mut c_void,
        ];
        // SAFETY: benchmark buffers sized for `[12288, 1280]` FP8 b8 GEMM.
        unsafe { k_fp8_b8.launch((r.div_ceil(16), 1, 1), (128, 1, 1), &mut args) }.unwrap();
    });

    // wo_b: [5120, 3072] (16.2 MB x 4 = 65 MB cold)
    let wob_v: Vec<Buffer> = (0..4).map(|i| alloc_pattern(&dev, 5120 * 3072, 0x30 + i)).collect();
    let wob_s: Vec<Buffer> = (0..4).map(|_| alloc_pattern(&dev, (5120 / 32) * (3072 / 32), 125)).collect();
    let mut idx_wob = 0usize;
    let us_wob_b8 = bench_kernel(&dev, 8, 40, || {
        let i = idx_wob & 3;
        idx_wob += 1;
        let mut vp = wob_v[i].handle;
        let mut sp = wob_s[i].handle;
        let mut xe = x_e4m3.handle;
        let mut xs = x_scales.handle;
        let mut op = moe_out.handle;
        let mut r = 5120u32;
        let mut c = 3072u32;
        let mut bu = batch;
        let mut acc = 0u32;
        let mut args: [*mut c_void; 9] = [
            &mut vp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut xe as *mut _ as *mut c_void,
            &mut xs as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut bu as *mut _ as *mut c_void,
            &mut acc as *mut _ as *mut c_void,
        ];
        // SAFETY: benchmark buffers sized for `[5120, 3072]` FP8 b8 GEMM.
        unsafe { k_fp8_b8.launch((r.div_ceil(16), 1, 1), (128, 1, 1), &mut args) }.unwrap();
    });

    // wo_a: [3, 1024, 4096] (13.0 MB x 4 = 52 MB cold)
    let woa_v: Vec<Buffer> = (0..4).map(|i| alloc_pattern(&dev, 3 * 1024 * 4096, 0x40 + i)).collect();
    let woa_s: Vec<Buffer> = (0..4).map(|_| alloc_pattern(&dev, (3 * 1024 / 32) * (4096 / 32), 125)).collect();
    let woa_xe = alloc_pattern(&dev, (batch * 3 * 4096) as usize, 0x38);
    let woa_xs = alloc_f32_pattern(&dev, (batch * 3 * 4096 / 32) as usize, 0.01);
    let mut idx_woa = 0usize;
    let us_woa_b8 = bench_kernel(&dev, 8, 40, || {
        let i = idx_woa & 3;
        idx_woa += 1;
        let mut vp = woa_v[i].handle;
        let mut sp = woa_s[i].handle;
        let mut xe = woa_xe.handle;
        let mut xs = woa_xs.handle;
        let mut op = moe_out.handle;
        let mut og = 3u32;
        let mut gin = 4096u32;
        let mut olr = 1024u32;
        let mut bu = batch;
        let mut args: [*mut c_void; 9] = [
            &mut xe as *mut _ as *mut c_void,
            &mut xs as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut og as *mut _ as *mut c_void,
            &mut gin as *mut _ as *mut c_void,
            &mut olr as *mut _ as *mut c_void,
            &mut bu as *mut _ as *mut c_void,
        ];
        // SAFETY: benchmark buffers sized for `[3, 1024, 4096]` FP8 b8 grouped wo_a.
        unsafe { k_woa_b8.launch(((og * olr).div_ceil(16), 1, 1), (128, 1, 1), &mut args) }.unwrap();
    });

    // shared gate+up: 2 x [768, 5120] (8.1 MB x 8 = 65 MB cold)
    let sh1_v: Vec<Buffer> = (0..8).map(|i| alloc_pattern(&dev, 768 * 5120, 0x50 + i)).collect();
    let sh1_s: Vec<Buffer> = (0..8).map(|_| alloc_pattern(&dev, (768 / 32) * (5120 / 32), 125)).collect();
    let sh3_v: Vec<Buffer> = (0..8).map(|i| alloc_pattern(&dev, 768 * 5120, 0x60 + i)).collect();
    let sh3_s: Vec<Buffer> = (0..8).map(|_| alloc_pattern(&dev, (768 / 32) * (5120 / 32), 125)).collect();
    let mut idx_sh = 0usize;
    let us_sh_b8 = bench_kernel(&dev, 8, 40, || {
        let i = idx_sh & 7;
        idx_sh += 1;
        let mut v1 = sh1_v[i].handle;
        let mut s1 = sh1_s[i].handle;
        let mut v3 = sh3_v[i].handle;
        let mut s3 = sh3_s[i].handle;
        let mut xe = x_e4m3.handle;
        let mut xs = x_scales.handle;
        let mut op = moe_act.handle;
        let mut r = 768u32;
        let mut c = 5120u32;
        let mut bu = batch;
        let mut args: [*mut c_void; 11] = [
            &mut v1 as *mut _ as *mut c_void,
            &mut s1 as *mut _ as *mut c_void,
            &mut v3 as *mut _ as *mut c_void,
            &mut s3 as *mut _ as *mut c_void,
            &mut xe as *mut _ as *mut c_void,
            &mut xs as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut bu as *mut _ as *mut c_void,
            &mut lim as *mut _ as *mut c_void,
        ];
        // SAFETY: benchmark buffers sized for `2 x [768, 5120]` FP8 b8 shared gate+up.
        unsafe { k_gu_b8.launch((r.div_ceil(16), 1, 1), (128, 1, 1), &mut args) }.unwrap();
    });

    // BF16 small_batch lm_head [43094, 5120] (441 MB cold)
    let head_w = alloc_pattern(&dev, 43094 * 5120 * 2, 0x3c);
    let head_x = alloc_f32_pattern(&dev, (batch * 5120) as usize, 0.05);
    let head_o = alloc_f32_pattern(&dev, (batch * 43094) as usize, 0.0);
    let us_head_b6 = bench_kernel(&dev, 3, 15, || {
        let mut wp = head_w.handle;
        let mut xp = head_x.handle;
        let mut op = head_o.handle;
        let mut r = 43094u32;
        let mut c = 5120u32;
        let mut bu = batch;
        let mut acc = 0u32;
        let mut args: [*mut c_void; 7] = [
            &mut wp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut bu as *mut _ as *mut c_void,
            &mut acc as *mut _ as *mut c_void,
        ];
        // SAFETY: benchmark buffers sized for `[43094, 5120]` BF16 small_batch.
        unsafe { k_bf16_sb.launch((r.div_ceil(4), 1, 1), (32, 4, 1), &mut args) }.unwrap();
    });

    println!(
        "FP8 b8 wq_b   [12288x1280]   : {us_wqb_b8:7.1} us ({:5.1} GB/s) -> 40L = {:5.2} ms",
        (12288.0 * 1280.0) / (us_wqb_b8 * 1e-6) / 1e9,
        us_wqb_b8 * 40.0 / 1000.0
    );
    println!(
        "FP8 b8 wo_b   [ 5120x3072]   : {us_wob_b8:7.1} us ({:5.1} GB/s) -> 40L = {:5.2} ms",
        (5120.0 * 3072.0) / (us_wob_b8 * 1e-6) / 1e9,
        us_wob_b8 * 40.0 / 1000.0
    );
    println!(
        "FP8 b8 wo_a   [3x1024x4096]  : {us_woa_b8:7.1} us ({:5.1} GB/s) -> 40L = {:5.2} ms",
        (3.0 * 1024.0 * 4096.0) / (us_woa_b8 * 1e-6) / 1e9,
        us_woa_b8 * 40.0 / 1000.0
    );
    println!(
        "FP8 b8 sh_gu  [2x768x5120]   : {us_sh_b8:7.1} us ({:5.1} GB/s) -> 40L = {:5.2} ms",
        (2.0 * 768.0 * 5120.0) / (us_sh_b8 * 1e-6) / 1e9,
        us_sh_b8 * 40.0 / 1000.0
    );
    println!(
        "BF16   head   [43094x5120]   : {us_head_b6:7.1} us ({:5.1} GB/s)",
        (43094.0 * 5120.0 * 2.0) / (us_head_b6 * 1e-6) / 1e9
    );
}
