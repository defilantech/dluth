//! Lockstep multi-rank command coordinator for Ling-3.3-flash `EP`/`TP` serving.
//!
//! Rank 0 wraps its local [`Ling3Ops`] in [`CoordinatedLing3`] and broadcasts 48-byte command
//! headers (fitting inside a single inline RoCE v2 RDMA send) to worker ranks `1..world_size`
//! running [`run_ling3_worker`]. Prefix snapshots remain local on every rank, indexed by a
//! rank-0-assigned `u64` snapshot ID so conversation switching never ships KDA/CSA states over
//! the network.

use crate::comm::Comm;
use crate::error::ModelError;
use crate::ling3::config::Ling3Config;
use crate::ling3::model::{Ling3Ops, Ling3Snapshot};
use crate::ling3::vision::Ling3RopePos;
use dluth_core::{bf16_to_f32, f32_to_bf16};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

const OP_STEP: u32 = 1;
const OP_PREFILL: u32 = 2;
const OP_VERIFY: u32 = 3;
const OP_RESET: u32 = 4;
const OP_SNAPSHOT: u32 = 5;
const OP_RESTORE: u32 = 6;
const OP_EVICT: u32 = 7;
const OP_SHUTDOWN: u32 = 8;
const OP_STEP_GREEDY: u32 = 9;
const OP_PREFILL_GREEDY: u32 = 10;
const OP_VERIFY_GREEDY: u32 = 11;
const OP_STEP_NEAR: u32 = 12;
const OP_VERIFY_NEAR: u32 = 13;
const OP_DSPARK_DRAFT: u32 = 14;
const OP_COMMIT_VERIFIED: u32 = 15;
const OP_PREFILL_CHUNK: u32 = 16;
const OP_PREFILL_MULTIMODAL: u32 = 17;

const CMD_LEN: usize = 12; // 48 bytes -> inline RoCE v2 RDMA send
const CMD_INLINE_TOKS: usize = CMD_LEN - 2;
const CMD_NEAR_INLINE_TOKS: usize = CMD_LEN - 3;

fn pack_u64(cmd: &mut [u32; CMD_LEN], off: usize, v: u64) {
    cmd[off] = v as u32;
    cmd[off + 1] = (v >> 32) as u32;
}

fn unpack_u64(cmd: &[u32; CMD_LEN], off: usize) -> u64 {
    (cmd[off] as u64) | ((cmd[off + 1] as u64) << 32)
}

/// Summary returned by [`run_ling3_worker`] on clean shutdown.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ling3WorkerStats {
    pub snapshots_saved: usize,
    pub snapshots_restored: usize,
    pub snapshots_evicted: usize,
    pub snapshots_held: usize,
}

/// Rank-0 wrapper that broadcasts lockstep commands to worker ranks `1..world_size`.
pub struct CoordinatedLing3<M> {
    inner: M,
    comm: Arc<dyn Comm>,
    next_snap_id: AtomicU64,
}

impl<M> CoordinatedLing3<M> {
    pub fn new(inner: M, comm: Arc<dyn Comm>) -> Self {
        Self { inner, comm, next_snap_id: AtomicU64::new(1) }
    }

    pub fn shutdown(&self) {
        shutdown_ling3_workers(self.comm.as_ref());
    }
}

/// Signals worker ranks `1..world_size` to exit [`run_ling3_worker`] cleanly.
pub fn shutdown_ling3_workers(comm: &dyn Comm) {
    if comm.world_size() > 1 {
        let mut cmd = [0u32; CMD_LEN];
        cmd[0] = OP_SHUTDOWN;
        let _ = comm.broadcast_u32(0, &mut cmd);
    }
}

impl<M: Ling3Ops> Ling3Ops for CoordinatedLing3<M> {
    fn config(&self) -> &Ling3Config {
        self.inner.config()
    }

    fn pos(&self) -> usize {
        self.inner.pos()
    }

    fn rope_pos(&self) -> u32 {
        self.inner.rope_pos()
    }

    fn max_seq(&self) -> usize {
        self.inner.max_seq()
    }

    fn reset(&mut self) {
        if self.comm.world_size() > 1 {
            let mut cmd = [0u32; CMD_LEN];
            cmd[0] = OP_RESET;
            let _ = self.comm.broadcast_u32(0, &mut cmd);
        }
        self.inner.reset();
    }

    fn step(&mut self, token: u32) -> Result<Vec<f32>, ModelError> {
        if self.comm.world_size() > 1 {
            let mut cmd = [0u32; CMD_LEN];
            cmd[0] = OP_STEP;
            cmd[1] = token;
            self.comm.broadcast_u32(0, &mut cmd)?;
        }
        self.inner.step(token)
    }

    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::Format("prefill requires at least one token".into()));
        }
        if self.comm.world_size() > 1 {
            let mut cmd = [0u32; CMD_LEN];
            cmd[0] = OP_PREFILL;
            cmd[1] = tokens.len() as u32;
            if tokens.len() <= CMD_INLINE_TOKS {
                cmd[2..2 + tokens.len()].copy_from_slice(tokens);
                self.comm.broadcast_u32(0, &mut cmd)?;
            } else {
                self.comm.broadcast_u32(0, &mut cmd)?;
                let mut buf = tokens.to_vec();
                self.comm.broadcast_u32(0, &mut buf)?;
            }
        }
        self.inner.prefill(tokens)
    }

    fn prefill_chunk(&mut self, tokens: &[u32]) -> Result<(), ModelError> {
        if tokens.is_empty() {
            return Ok(());
        }
        if self.comm.world_size() > 1 {
            let mut cmd = [0u32; CMD_LEN];
            cmd[0] = OP_PREFILL_CHUNK;
            cmd[1] = tokens.len() as u32;
            if tokens.len() <= CMD_INLINE_TOKS {
                cmd[2..2 + tokens.len()].copy_from_slice(tokens);
                self.comm.broadcast_u32(0, &mut cmd)?;
            } else {
                self.comm.broadcast_u32(0, &mut cmd)?;
                let mut buf = tokens.to_vec();
                self.comm.broadcast_u32(0, &mut buf)?;
            }
        }
        self.inner.prefill_chunk(tokens)
    }

    fn prefill_multimodal(
        &mut self,
        tokens: &[u32],
        visual_embeds: &[f32],
        rope_positions: &[Ling3RopePos],
        compute_logits: bool,
    ) -> Result<Vec<f32>, ModelError> {
        if tokens.is_empty() {
            return if compute_logits {
                Err(ModelError::Format("prefill_multimodal requires at least one token".into()))
            } else {
                Ok(Vec::new())
            };
        }
        if self.comm.world_size() > 1 {
            let mut cmd = [0u32; CMD_LEN];
            cmd[0] = OP_PREFILL_MULTIMODAL;
            cmd[1] = tokens.len() as u32;
            cmd[2] = visual_embeds.len() as u32;
            cmd[3] = u32::from(compute_logits);
            self.comm.broadcast_u32(0, &mut cmd)?;

            let mut tok_buf = tokens.to_vec();
            self.comm.broadcast_u32(0, &mut tok_buf)?;

            let mut rope_buf = Vec::with_capacity(rope_positions.len() * 3);
            for &[t, h, w] in rope_positions {
                rope_buf.push(t);
                rope_buf.push(h);
                rope_buf.push(w);
            }
            self.comm.broadcast_u32(0, &mut rope_buf)?;

            if !visual_embeds.is_empty() {
                // Pack visual embeddings as BF16 pairs into u32 words (2x less RDMA traffic, lossless for BF16 ViT).
                let n_words = visual_embeds.len().div_ceil(2);
                let mut packed = Vec::with_capacity(n_words);
                let mut i = 0;
                while i < visual_embeds.len() {
                    let lo = f32_to_bf16(visual_embeds[i]) as u32;
                    let hi = if i + 1 < visual_embeds.len() { f32_to_bf16(visual_embeds[i + 1]) as u32 } else { 0 };
                    packed.push(lo | (hi << 16));
                    i += 2;
                }
                self.comm.broadcast_u32(0, &mut packed)?;
                let mut local_embeds = Vec::with_capacity(visual_embeds.len());
                for &word in &packed {
                    local_embeds.push(bf16_to_f32((word & 0xffff) as u16));
                    if local_embeds.len() < visual_embeds.len() {
                        local_embeds.push(bf16_to_f32((word >> 16) as u16));
                    }
                }
                return self.inner.prefill_multimodal(tokens, &local_embeds, rope_positions, compute_logits);
            }
        }
        self.inner.prefill_multimodal(tokens, visual_embeds, rope_positions, compute_logits)
    }

    fn verify_tokens(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, ModelError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        if self.comm.world_size() > 1 {
            let mut cmd = [0u32; CMD_LEN];
            cmd[0] = OP_VERIFY;
            cmd[1] = tokens.len() as u32;
            if tokens.len() <= CMD_INLINE_TOKS {
                cmd[2..2 + tokens.len()].copy_from_slice(tokens);
                self.comm.broadcast_u32(0, &mut cmd)?;
            } else {
                self.comm.broadcast_u32(0, &mut cmd)?;
                let mut buf = tokens.to_vec();
                self.comm.broadcast_u32(0, &mut buf)?;
            }
        }
        self.inner.verify_tokens(tokens)
    }

    fn estimate_snapshot_bytes(&self) -> usize {
        self.inner.estimate_snapshot_bytes()
    }

    fn snapshot(&self) -> Result<Ling3Snapshot, ModelError> {
        let id = if self.comm.world_size() > 1 {
            let id = self.next_snap_id.fetch_add(1, Ordering::Relaxed);
            let mut cmd = [0u32; CMD_LEN];
            cmd[0] = OP_SNAPSHOT;
            pack_u64(&mut cmd, 1, id);
            self.comm.broadcast_u32(0, &mut cmd)?;
            id
        } else {
            0
        };
        let mut snap = self.inner.snapshot()?;
        snap.id = id;
        Ok(snap)
    }

    fn restore(&mut self, snap: &Ling3Snapshot) -> Result<(), ModelError> {
        if self.comm.world_size() > 1 {
            let mut cmd = [0u32; CMD_LEN];
            cmd[0] = OP_RESTORE;
            pack_u64(&mut cmd, 1, snap.id);
            self.comm.broadcast_u32(0, &mut cmd)?;
        }
        self.inner.restore(snap)
    }

    fn evict_snapshot(&mut self, id: u64) -> Result<(), ModelError> {
        if self.comm.world_size() > 1 && id != 0 {
            let mut cmd = [0u32; CMD_LEN];
            cmd[0] = OP_EVICT;
            pack_u64(&mut cmd, 1, id);
            self.comm.broadcast_u32(0, &mut cmd)?;
        }
        self.inner.evict_snapshot(id)
    }

    fn step_greedy(&mut self, token: u32) -> Result<u32, ModelError> {
        if self.comm.world_size() > 1 {
            let mut cmd = [0u32; CMD_LEN];
            cmd[0] = OP_STEP_GREEDY;
            cmd[1] = token;
            self.comm.broadcast_u32(0, &mut cmd)?;
        }
        self.inner.step_greedy(token)
    }

    fn prefill_greedy(&mut self, tokens: &[u32]) -> Result<u32, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::Format("prefill requires at least one token".into()));
        }
        if self.comm.world_size() > 1 {
            let mut cmd = [0u32; CMD_LEN];
            cmd[0] = OP_PREFILL_GREEDY;
            cmd[1] = tokens.len() as u32;
            if tokens.len() <= CMD_INLINE_TOKS {
                cmd[2..2 + tokens.len()].copy_from_slice(tokens);
                self.comm.broadcast_u32(0, &mut cmd)?;
            } else {
                self.comm.broadcast_u32(0, &mut cmd)?;
                let mut buf = tokens.to_vec();
                self.comm.broadcast_u32(0, &mut buf)?;
            }
        }
        self.inner.prefill_greedy(tokens)
    }

    fn verify_tokens_greedy(&mut self, tokens: &[u32]) -> Result<Vec<u32>, ModelError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        if self.comm.world_size() > 1 {
            let mut cmd = [0u32; CMD_LEN];
            cmd[0] = OP_VERIFY_GREEDY;
            cmd[1] = tokens.len() as u32;
            if tokens.len() <= CMD_INLINE_TOKS {
                cmd[2..2 + tokens.len()].copy_from_slice(tokens);
                self.comm.broadcast_u32(0, &mut cmd)?;
            } else {
                self.comm.broadcast_u32(0, &mut cmd)?;
                let mut buf = tokens.to_vec();
                self.comm.broadcast_u32(0, &mut buf)?;
            }
        }
        self.inner.verify_tokens_greedy(tokens)
    }

    fn step_near(&mut self, token: u32, delta: f32) -> Result<Option<Vec<(u32, f32)>>, ModelError> {
        if self.comm.world_size() > 1 {
            let mut cmd = [0u32; CMD_LEN];
            cmd[0] = OP_STEP_NEAR;
            cmd[1] = token;
            cmd[2] = delta.to_bits();
            self.comm.broadcast_u32(0, &mut cmd)?;
        }
        self.inner.step_near(token, delta)
    }

    fn verify_tokens_near(&mut self, tokens: &[u32], delta: f32) -> Result<Option<Vec<Vec<(u32, f32)>>>, ModelError> {
        if tokens.is_empty() {
            return Ok(Some(Vec::new()));
        }
        if self.comm.world_size() > 1 {
            let mut cmd = [0u32; CMD_LEN];
            cmd[0] = OP_VERIFY_NEAR;
            cmd[1] = tokens.len() as u32;
            cmd[2] = delta.to_bits();
            if tokens.len() <= CMD_NEAR_INLINE_TOKS {
                cmd[3..3 + tokens.len()].copy_from_slice(tokens);
                self.comm.broadcast_u32(0, &mut cmd)?;
            } else {
                self.comm.broadcast_u32(0, &mut cmd)?;
                let mut buf = tokens.to_vec();
                self.comm.broadcast_u32(0, &mut buf)?;
            }
        }
        self.inner.verify_tokens_near(tokens, delta)
    }

    fn dspark_block_size(&self) -> usize {
        self.inner.dspark_block_size()
    }

    fn dspark_draft(&mut self, last_token: u32, max_drafts: usize) -> Result<(Vec<u32>, Vec<f32>), ModelError> {
        if self.comm.world_size() > 1 {
            let mut cmd = [0u32; CMD_LEN];
            cmd[0] = OP_DSPARK_DRAFT;
            cmd[1] = last_token;
            cmd[2] = max_drafts as u32;
            self.comm.broadcast_u32(0, &mut cmd)?;
        }
        self.inner.dspark_draft(last_token, max_drafts)
    }

    fn supports_commit_verified(&self) -> bool {
        self.inner.supports_commit_verified()
    }

    fn verify_cap(&self) -> usize {
        self.inner.verify_cap()
    }

    fn commit_verified(&mut self, keep: usize) -> Result<(), ModelError> {
        if self.comm.world_size() > 1 {
            let mut cmd = [0u32; CMD_LEN];
            cmd[0] = OP_COMMIT_VERIFIED;
            cmd[1] = keep as u32;
            self.comm.broadcast_u32(0, &mut cmd)?;
        }
        self.inner.commit_verified(keep)
    }
}

/// Worker loop for ranks `1..world_size` following rank 0's [`CoordinatedLing3`] commands.
pub fn run_ling3_worker<M: Ling3Ops>(model: &mut M, comm: &dyn Comm) -> Result<Ling3WorkerStats, ModelError> {
    let mut snaps: HashMap<u64, Ling3Snapshot> = HashMap::new();
    let mut stats = Ling3WorkerStats::default();
    let mut cmd = [0u32; CMD_LEN];

    loop {
        comm.broadcast_u32(0, &mut cmd)?;
        match cmd[0] {
            OP_STEP => {
                let _ = model.step(cmd[1])?;
            }
            OP_STEP_GREEDY => {
                let _ = model.step_greedy(cmd[1])?;
            }
            OP_STEP_NEAR => {
                let _ = model.step_near(cmd[1], f32::from_bits(cmd[2]))?;
            }
            OP_PREFILL | OP_PREFILL_GREEDY | OP_PREFILL_CHUNK => {
                let op = cmd[0];
                let len = cmd[1] as usize;
                let tokens = if len <= CMD_INLINE_TOKS {
                    cmd[2..2 + len].to_vec()
                } else {
                    let mut buf = vec![0u32; len];
                    comm.broadcast_u32(0, &mut buf)?;
                    buf
                };
                if op == OP_PREFILL_CHUNK {
                    model.prefill_chunk(&tokens)?;
                } else if op == OP_PREFILL_GREEDY {
                    let _ = model.prefill_greedy(&tokens)?;
                } else {
                    let _ = model.prefill(&tokens)?;
                }
            }
            OP_VERIFY | OP_VERIFY_GREEDY => {
                let greedy = cmd[0] == OP_VERIFY_GREEDY;
                let len = cmd[1] as usize;
                let tokens = if len <= CMD_INLINE_TOKS {
                    cmd[2..2 + len].to_vec()
                } else {
                    let mut buf = vec![0u32; len];
                    comm.broadcast_u32(0, &mut buf)?;
                    buf
                };
                if greedy {
                    let _ = model.verify_tokens_greedy(&tokens)?;
                } else {
                    let _ = model.verify_tokens(&tokens)?;
                }
            }
            OP_VERIFY_NEAR => {
                let len = cmd[1] as usize;
                let delta = f32::from_bits(cmd[2]);
                let tokens = if len <= CMD_NEAR_INLINE_TOKS {
                    cmd[3..3 + len].to_vec()
                } else {
                    let mut buf = vec![0u32; len];
                    comm.broadcast_u32(0, &mut buf)?;
                    buf
                };
                let _ = model.verify_tokens_near(&tokens, delta)?;
            }
            OP_DSPARK_DRAFT => {
                let _ = model.dspark_draft(cmd[1], cmd[2] as usize)?;
            }
            OP_COMMIT_VERIFIED => {
                model.commit_verified(cmd[1] as usize)?;
            }
            OP_PREFILL_MULTIMODAL => {
                let n_toks = cmd[1] as usize;
                let n_vis_elems = cmd[2] as usize;
                let compute_logits = cmd[3] != 0;
                let mut tokens = vec![0u32; n_toks];
                comm.broadcast_u32(0, &mut tokens)?;
                let mut rope_flat = vec![0u32; n_toks * 3];
                comm.broadcast_u32(0, &mut rope_flat)?;
                let rope_positions: Vec<Ling3RopePos> = rope_flat.as_chunks::<3>().0.to_vec();
                let mut visual_embeds = Vec::with_capacity(n_vis_elems);
                if n_vis_elems > 0 {
                    let mut packed = vec![0u32; n_vis_elems.div_ceil(2)];
                    comm.broadcast_u32(0, &mut packed)?;
                    for &word in &packed {
                        visual_embeds.push(bf16_to_f32((word & 0xffff) as u16));
                        if visual_embeds.len() < n_vis_elems {
                            visual_embeds.push(bf16_to_f32((word >> 16) as u16));
                        }
                    }
                }
                let _ = model.prefill_multimodal(&tokens, &visual_embeds, &rope_positions, compute_logits)?;
            }
            OP_RESET => {
                model.reset();
            }
            OP_SNAPSHOT => {
                let id = unpack_u64(&cmd, 1);
                let mut snap = model.snapshot()?;
                snap.id = id;
                snaps.insert(id, snap);
                stats.snapshots_saved += 1;
            }
            OP_RESTORE => {
                let id = unpack_u64(&cmd, 1);
                let snap = snaps
                    .get(&id)
                    .ok_or_else(|| ModelError::Format(format!("worker missing Ling-3.3 snapshot {id}")))?;
                model.restore(snap)?;
                stats.snapshots_restored += 1;
            }
            OP_EVICT => {
                let id = unpack_u64(&cmd, 1);
                if snaps.remove(&id).is_some() {
                    stats.snapshots_evicted += 1;
                }
            }
            OP_SHUTDOWN => {
                stats.snapshots_held = snaps.len();
                return Ok(stats);
            }
            other => return Err(ModelError::Format(format!("unknown Ling-3.3 worker opcode {other}"))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::comm::InProcessComm;
    use crate::ling3::{Ling3Cpu, Ling3ExpertQuant};
    use std::path::PathBuf;

    #[test]
    fn coordinated_ling3_drives_workers_through_prefill_verify_snapshot_and_shutdown() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-ling3");
        let comms = InProcessComm::new_group(3).unwrap();
        let c0 = Arc::clone(&comms[0]);
        let workers: Vec<_> = comms[1..]
            .iter()
            .map(|c| {
                let c = Arc::clone(c);
                let d = dir.clone();
                std::thread::spawn(move || {
                    let mut m = Ling3Cpu::load(&d, 64, Ling3ExpertQuant::Native).unwrap();
                    run_ling3_worker(&mut m, c.as_ref()).unwrap()
                })
            })
            .collect();

        let local = Ling3Cpu::load(&dir, 64, Ling3ExpertQuant::Native).unwrap();
        let mut coord = CoordinatedLing3::new(local, c0);
        let p = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let l0 = coord.prefill(&p).unwrap();
        assert_eq!(coord.pos(), p.len());
        let snap = coord.snapshot().unwrap();
        assert_ne!(snap.id, 0);
        let v = coord.verify_tokens(&[13, 14, 15]).unwrap();
        assert_eq!(v.len(), 3);
        coord.restore(&snap).unwrap();
        let s0 = coord.step(13).unwrap();
        assert_eq!(s0, v[0]);
        coord.evict_snapshot(snap.id).unwrap();
        coord.reset();
        let l0_again = coord.prefill(&p).unwrap();
        assert_eq!(l0, l0_again);
        coord.shutdown();

        for w in workers {
            let st = w.join().unwrap();
            assert_eq!(st.snapshots_saved, 1);
            assert_eq!(st.snapshots_restored, 1);
            assert_eq!(st.snapshots_evicted, 1);
            assert_eq!(st.snapshots_held, 0);
        }
    }
}
