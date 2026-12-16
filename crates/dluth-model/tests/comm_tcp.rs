//! Loopback TCP collective tests for `TcpBootstrap` / `TcpComm` and 3-rank EP=3 DeepSeek-V4.1.

use dluth_model::comm::{bf16_to_f32, f32_to_bf16_rne, Comm, TcpBootstrap};
use dluth_model::deepseek_v41::{load_config, DeepseekV41Cpu};
use dluth_model::tokenizer::Tokenizer;
use dluth_model::weights::Weights;
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

#[test]
fn tcp_comm_allgather_allreduce_broadcast_and_ep3_deepseek_v41_match_single_rank() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();

    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-deepseek-v41");
    let cfg = load_config(&dir).unwrap();
    let tok = Tokenizer::from_dir(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();

    // Cold single-rank reference on 4 tokens.
    let prompt = [0u32, 3, 7, 11];
    let mut single = DeepseekV41Cpu::new(cfg.clone(), &weights, &tok, 32).unwrap();
    let mut want_logits = Vec::new();
    for &t in &prompt {
        want_logits = single.step(t).unwrap();
    }

    let rank_logits: Vec<Vec<f32>> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        for rank in 0..3usize {
            let cfg = cfg.clone();
            let weights = &weights;
            let tok = &tok;
            let addr = addr.clone();
            let listener_opt = if rank == 0 { Some(listener.try_clone().unwrap()) } else { None };
            handles.push(s.spawn(move || {
                let comm = match listener_opt {
                    Some(l) => TcpBootstrap::from_listener(l, 3).unwrap(),
                    None => TcpBootstrap::connect(rank, 3, &addr, Duration::from_secs(5)).unwrap(),
                };
                // Test allgather_bytes (used by RdmaComm QP exchange).
                let gathered = comm.allgather_bytes(&[(rank as u8) + 10, 0xAB]).unwrap();
                assert_eq!(gathered, vec![vec![10, 0xAB], vec![11, 0xAB], vec![12, 0xAB]]);

                // Test broadcast_u32.
                let mut bcast = if rank == 0 { vec![123u32, 456] } else { vec![0, 0] };
                comm.broadcast_u32(0, &mut bcast).unwrap();
                assert_eq!(bcast, vec![123, 456]);

                // Test allreduce_sum_bf16 across 3 ranks.
                let mut bf = vec![f32_to_bf16_rne(rank as f32 + 1.25), f32_to_bf16_rne(-0.5 * (rank as f32))];
                comm.allreduce_sum_bf16(&mut bf).unwrap();
                assert_eq!(bf[0], f32_to_bf16_rne(6.75));
                assert_eq!(bf16_to_f32(bf[1]), -1.5);

                let comm_dyn: Arc<dyn Comm> = Arc::new(comm);
                let mut model = DeepseekV41Cpu::new_with_comm(cfg, weights, tok, 32, comm_dyn).unwrap();
                let mut logits = Vec::new();
                for &t in &prompt {
                    logits = model.step(t).unwrap();
                }
                logits
            }));
        }
        drop(listener);
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    assert_eq!(rank_logits[0], rank_logits[1]);
    assert_eq!(rank_logits[0], rank_logits[2]);
    let max_diff = rank_logits[0].iter().zip(&want_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_diff <= 1e-5, "TcpComm EP=3 vs single-rank max logit diff {max_diff}");
}
