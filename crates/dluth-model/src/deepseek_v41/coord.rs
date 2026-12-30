//! Lockstep multi-rank command coordinator for DeepSeek-V4.1 expert-parallel serving.
//!
//! Rank 0 wraps its local `DeepseekV41Model` in [`CoordinatedDeepseekV41`] and broadcasts compact
//! 48-byte command headers (fitting in a single inline RoCE v2 RDMA send) to worker ranks
//! `1..world_size`, which run [`run_deepseek_v41_worker`]. Host-RAM prefix snapshots stay local to
//! each rank and are addressed by a rank-0-assigned snapshot ID, so switching between conversations
//! restores KV state in lockstep without transferring KV caches over the network.

use crate::comm::Comm;
use crate::deepseek_v41::model::{trim_host_heap, DeepseekV41Model, DeepseekV41Snapshot};
use crate::error::ModelError;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

const OP_STEP: u32 = 1;
const OP_RESET: u32 = 2;
const OP_SHUTDOWN: u32 = 3;
const OP_PREFILL: u32 = 4;
const OP_DSPARK_DRAFT: u32 = 5;
const OP_VERIFY: u32 = 6;
const OP_COMMIT: u32 = 7;
const OP_PREFILL_IMAGE: u32 = 8;
const OP_VERIFY_GREEDY: u32 = 9;
const OP_DSPARK_DRAFT_SAMPLED: u32 = 10;
const OP_VERIFY_SAMPLED: u32 = 11;
const OP_SNAPSHOT: u32 = 12;
const OP_RESTORE: u32 = 13;
const OP_EVICT_SNAPSHOT: u32 = 14;
const OP_PREFILL_LOOKAHEAD: u32 = 15;
const OP_VERIFY_NEAR: u32 = 16;
const CMD_LEN: usize = 12; // 48 bytes -> single inline RoCE v2 RDMA send (<= 64 B)
const CMD_INLINE_TOKS: usize = CMD_LEN - 2;

/// Summary returned by [`run_deepseek_v41_worker`] on clean shutdown.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkerStats {
    pub snapshots_saved: usize,
    pub snapshots_restored: usize,
    pub snapshots_evicted: usize,
    pub snapshots_held: usize,
}

fn pack_u64(cmd: &mut [u32; CMD_LEN], offset: usize, value: u64) {
    cmd[offset] = value as u32;
    cmd[offset + 1] = (value >> 32) as u32;
}

fn unpack_u64(cmd: &[u32; CMD_LEN], offset: usize) -> u64 {
    (cmd[offset] as u64) | ((cmd[offset + 1] as u64) << 32)
}

/// Rank-0 wrapper that broadcasts lockstep commands to worker ranks `1..world_size` before
/// invoking the local model forward pass or snapshot operation.
pub struct CoordinatedDeepseekV41<M> {
    inner: M,
    comm: Arc<dyn Comm>,
    next_snap_id: AtomicU64,
}

impl<M> CoordinatedDeepseekV41<M> {
    pub fn new(inner: M, comm: Arc<dyn Comm>) -> Self {
        Self { inner, comm, next_snap_id: AtomicU64::new(1) }
    }

    pub fn into_inner(self) -> M {
        self.inner
    }

    /// Tells worker ranks `1..world_size` to exit their command loop cleanly.
    pub fn shutdown(&self) {
        shutdown_deepseek_v41_workers(self.comm.as_ref());
    }
}

/// Broadcasts the shutdown opcode from rank 0 so worker ranks exit [`run_deepseek_v41_worker`].
pub fn shutdown_deepseek_v41_workers(comm: &dyn Comm) {
    if comm.world_size() > 1 {
        let mut cmd = [0u32; CMD_LEN];
        cmd[0] = OP_SHUTDOWN;
        let _ = comm.broadcast_u32(0, &mut cmd);
    }
}

impl<M: DeepseekV41Model> DeepseekV41Model for CoordinatedDeepseekV41<M> {
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    fn capacity(&self) -> usize {
        self.inner.capacity()
    }

    fn next_position(&self) -> usize {
        self.inner.next_position()
    }

    fn reset(&mut self) {
        if self.comm.world_size() > 1 {
            let mut cmd = [0u32; CMD_LEN];
            cmd[0] = OP_RESET;
            let _ = self.comm.broadcast_u32(0, &mut cmd);
        }
        self.inner.reset();
    }

    fn step_token(&mut self, token: u32) -> Result<Vec<f32>, ModelError> {
        if self.comm.world_size() > 1 {
            let mut cmd = [0u32; CMD_LEN];
            cmd[0] = OP_STEP;
            cmd[1] = token;
            self.comm.broadcast_u32(0, &mut cmd)?;
        }
        self.inner.step_token(token)
    }

    fn prefill_tokens(&mut self, tokens: &[u32], compute_logits: bool) -> Result<Vec<f32>, ModelError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        if self.comm.world_size() > 1 {
            let packed = ((tokens.len() as u32) << 1) | u32::from(compute_logits);
            let mut cmd = [0u32; CMD_LEN];
            cmd[0] = OP_PREFILL;
            cmd[1] = packed;
            if tokens.len() <= CMD_INLINE_TOKS {
                cmd[2..2 + tokens.len()].copy_from_slice(tokens);
                self.comm.broadcast_u32(0, &mut cmd)?;
            } else {
                self.comm.broadcast_u32(0, &mut cmd)?;
                let mut buf = tokens.to_vec();
                self.comm.broadcast_u32(0, &mut buf)?;
            }
        }
        self.inner.prefill_tokens(tokens, compute_logits)
    }

    fn prefill_tokens_with_lookahead(
        &mut self,
        tokens: &[u32],
        lookahead: &[u32],
        compute_logits: bool,
    ) -> Result<Vec<f32>, ModelError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        if lookahead.is_empty() {
            return self.prefill_tokens(tokens, compute_logits);
        }
        if self.comm.world_size() > 1 {
            let packed = ((tokens.len() as u32) << 1) | u32::from(compute_logits);
            let mut cmd = [0u32; CMD_LEN];
            cmd[0] = OP_PREFILL_LOOKAHEAD;
            cmd[1] = packed;
            cmd[2] = lookahead.len() as u32;
            self.comm.broadcast_u32(0, &mut cmd)?;
            let mut buf = tokens.to_vec();
            self.comm.broadcast_u32(0, &mut buf)?;
            let mut next_buf = lookahead.to_vec();
            self.comm.broadcast_u32(0, &mut next_buf)?;
        }
        self.inner.prefill_tokens_with_lookahead(tokens, lookahead, compute_logits)
    }

    fn prefill_image_embeddings(&mut self, embeds: &[f32], compute_logits: bool) -> Result<Vec<f32>, ModelError> {
        if embeds.is_empty() {
            return Ok(Vec::new());
        }
        if self.comm.world_size() > 1 {
            let packed = ((embeds.len() as u32) << 1) | u32::from(compute_logits);
            let mut cmd = [0u32; CMD_LEN];
            cmd[0] = OP_PREFILL_IMAGE;
            cmd[1] = packed;
            self.comm.broadcast_u32(0, &mut cmd)?;
            let mut bits: Vec<u32> = embeds.iter().map(|&v| v.to_bits()).collect();
            self.comm.broadcast_u32(0, &mut bits)?;
        }
        self.inner.prefill_image_embeddings(embeds, compute_logits)
    }

    fn dspark_block_size(&self) -> usize {
        self.inner.dspark_block_size()
    }

    fn max_verify_guesses(&self) -> usize {
        self.inner.max_verify_guesses()
    }

    fn dspark_draft(&mut self, last_token: u32, max_drafts: usize) -> Result<Vec<u32>, ModelError> {
        if self.comm.world_size() > 1 {
            let mut cmd = [0u32; CMD_LEN];
            cmd[0] = OP_DSPARK_DRAFT;
            cmd[1] = last_token;
            cmd[2] = max_drafts as u32;
            self.comm.broadcast_u32(0, &mut cmd)?;
        }
        self.inner.dspark_draft(last_token, max_drafts)
    }

    fn dspark_draft_sampled(
        &mut self,
        last_token: u32,
        max_drafts: usize,
        temperature: f32,
        seed: u64,
    ) -> Result<Vec<u32>, ModelError> {
        if self.comm.world_size() > 1 {
            let mut cmd = [0u32; CMD_LEN];
            cmd[0] = OP_DSPARK_DRAFT_SAMPLED;
            cmd[1] = last_token;
            cmd[2] = max_drafts as u32;
            cmd[3] = temperature.to_bits();
            pack_u64(&mut cmd, 4, seed);
            self.comm.broadcast_u32(0, &mut cmd)?;
        }
        self.inner.dspark_draft_sampled(last_token, max_drafts, temperature, seed)
    }

    fn verify_tokens(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, ModelError> {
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

    fn verify_tokens_greedy(&mut self, tokens: &[u32]) -> Result<Vec<u32>, ModelError> {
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

    fn verify_tokens_near(&mut self, tokens: &[u32], delta: f32) -> Result<Option<Vec<Vec<(u32, f32)>>>, ModelError> {
        if self.comm.world_size() > 1 {
            let mut cmd = [0u32; CMD_LEN];
            cmd[0] = OP_VERIFY_NEAR;
            cmd[1] = tokens.len() as u32;
            cmd[2] = delta.to_bits();
            let inline_cap = CMD_LEN - 3;
            if tokens.len() <= inline_cap {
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

    fn verify_tokens_sampled(&mut self, tokens: &[u32], temperature: f32, seed: u64) -> Result<Vec<u32>, ModelError> {
        if self.comm.world_size() > 1 {
            let mut cmd = [0u32; CMD_LEN];
            cmd[0] = OP_VERIFY_SAMPLED;
            cmd[1] = tokens.len() as u32;
            cmd[2] = temperature.to_bits();
            pack_u64(&mut cmd, 3, seed);
            let inline_cap = CMD_LEN - 5;
            if tokens.len() <= inline_cap {
                cmd[5..5 + tokens.len()].copy_from_slice(tokens);
                self.comm.broadcast_u32(0, &mut cmd)?;
            } else {
                self.comm.broadcast_u32(0, &mut cmd)?;
                let mut buf = tokens.to_vec();
                self.comm.broadcast_u32(0, &mut buf)?;
            }
        }
        self.inner.verify_tokens_sampled(tokens, temperature, seed)
    }

    fn commit_verified(&mut self, keep: usize) -> Result<(), ModelError> {
        if self.comm.world_size() > 1 {
            let mut cmd = [0u32; CMD_LEN];
            cmd[0] = OP_COMMIT;
            cmd[1] = keep as u32;
            self.comm.broadcast_u32(0, &mut cmd)?;
        }
        self.inner.commit_verified(keep)
    }

    fn estimate_snapshot_bytes(&self) -> usize {
        self.inner.estimate_snapshot_bytes()
    }

    fn snapshot(&self) -> Result<DeepseekV41Snapshot, ModelError> {
        let mut snap = self.inner.snapshot()?;
        if self.comm.world_size() > 1 {
            let id = self.next_snap_id.fetch_add(1, Ordering::Relaxed);
            let mut cmd = [0u32; CMD_LEN];
            cmd[0] = OP_SNAPSHOT;
            pack_u64(&mut cmd, 1, id);
            self.comm.broadcast_u32(0, &mut cmd)?;
            snap.id = id;
        }
        Ok(snap)
    }

    fn restore(&mut self, snap: &DeepseekV41Snapshot) -> Result<(), ModelError> {
        if self.comm.world_size() > 1 {
            if snap.id == 0 {
                return Err(ModelError::Format("multi-rank restore called with uncoordinated snapshot id 0".into()));
            }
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
            cmd[0] = OP_EVICT_SNAPSHOT;
            pack_u64(&mut cmd, 1, id);
            self.comm.broadcast_u32(0, &mut cmd)?;
        }
        self.inner.evict_snapshot(id)
    }
}

/// Worker-rank command loop matching [`CoordinatedDeepseekV41`]. Runs until rank 0 broadcasts
/// shutdown, maintaining rank-local host snapshots keyed by the snapshot ID assigned on rank 0.
pub fn run_deepseek_v41_worker<M: DeepseekV41Model>(model: &mut M, comm: &dyn Comm) -> Result<WorkerStats, ModelError> {
    let mut cmd = [0u32; CMD_LEN];
    let mut snapshots: HashMap<u64, DeepseekV41Snapshot> = HashMap::new();
    let mut stats = WorkerStats::default();
    loop {
        comm.broadcast_u32(0, &mut cmd)?;
        match cmd[0] {
            OP_STEP => {
                let _ = model.step_token(cmd[1])?;
            }
            OP_PREFILL => {
                let count = (cmd[1] >> 1) as usize;
                let compute_logits = (cmd[1] & 1) != 0;
                if count <= CMD_INLINE_TOKS {
                    let _ = model.prefill_tokens(&cmd[2..2 + count], compute_logits)?;
                } else {
                    let mut buf = vec![0u32; count];
                    comm.broadcast_u32(0, &mut buf)?;
                    let _ = model.prefill_tokens(&buf, compute_logits)?;
                }
            }
            OP_PREFILL_LOOKAHEAD => {
                let count = (cmd[1] >> 1) as usize;
                let compute_logits = (cmd[1] & 1) != 0;
                let lookahead_len = cmd[2] as usize;
                let mut buf = vec![0u32; count];
                comm.broadcast_u32(0, &mut buf)?;
                let mut next_buf = vec![0u32; lookahead_len];
                comm.broadcast_u32(0, &mut next_buf)?;
                let _ = model.prefill_tokens_with_lookahead(&buf, &next_buf, compute_logits)?;
            }
            OP_DSPARK_DRAFT => {
                let _ = model.dspark_draft(cmd[1], cmd[2] as usize)?;
            }
            OP_DSPARK_DRAFT_SAMPLED => {
                let temp = f32::from_bits(cmd[3]);
                let seed = unpack_u64(&cmd, 4);
                let _ = model.dspark_draft_sampled(cmd[1], cmd[2] as usize, temp, seed)?;
            }
            OP_VERIFY => {
                let count = cmd[1] as usize;
                if count <= CMD_INLINE_TOKS {
                    let _ = model.verify_tokens(&cmd[2..2 + count])?;
                } else {
                    let mut buf = vec![0u32; count];
                    comm.broadcast_u32(0, &mut buf)?;
                    let _ = model.verify_tokens(&buf)?;
                }
            }
            OP_VERIFY_GREEDY => {
                let count = cmd[1] as usize;
                if count <= CMD_INLINE_TOKS {
                    let _ = model.verify_tokens_greedy(&cmd[2..2 + count])?;
                } else {
                    let mut buf = vec![0u32; count];
                    comm.broadcast_u32(0, &mut buf)?;
                    let _ = model.verify_tokens_greedy(&buf)?;
                }
            }
            OP_VERIFY_NEAR => {
                let count = cmd[1] as usize;
                let delta = f32::from_bits(cmd[2]);
                let inline_cap = CMD_LEN - 3;
                if count <= inline_cap {
                    let _ = model.verify_tokens_near(&cmd[3..3 + count], delta)?;
                } else {
                    let mut buf = vec![0u32; count];
                    comm.broadcast_u32(0, &mut buf)?;
                    let _ = model.verify_tokens_near(&buf, delta)?;
                }
            }
            OP_VERIFY_SAMPLED => {
                let count = cmd[1] as usize;
                let temp = f32::from_bits(cmd[2]);
                let seed = unpack_u64(&cmd, 3);
                let inline_cap = CMD_LEN - 5;
                if count <= inline_cap {
                    let _ = model.verify_tokens_sampled(&cmd[5..5 + count], temp, seed)?;
                } else {
                    let mut buf = vec![0u32; count];
                    comm.broadcast_u32(0, &mut buf)?;
                    let _ = model.verify_tokens_sampled(&buf, temp, seed)?;
                }
            }
            OP_COMMIT => {
                model.commit_verified(cmd[1] as usize)?;
            }
            OP_PREFILL_IMAGE => {
                let count = (cmd[1] >> 1) as usize;
                let compute_logits = (cmd[1] & 1) != 0;
                let mut bits = vec![0u32; count];
                comm.broadcast_u32(0, &mut bits)?;
                let embeds: Vec<f32> = bits.into_iter().map(f32::from_bits).collect();
                let _ = model.prefill_image_embeddings(&embeds, compute_logits)?;
            }
            OP_SNAPSHOT => {
                let id = unpack_u64(&cmd, 1);
                let mut snap = model.snapshot()?;
                snap.id = id;
                snapshots.insert(id, snap);
                stats.snapshots_saved += 1;
            }
            OP_RESTORE => {
                let id = unpack_u64(&cmd, 1);
                let snap = snapshots
                    .get(&id)
                    .ok_or_else(|| ModelError::Format(format!("rank {}: missing snapshot id {id}", comm.rank())))?;
                model.restore(snap)?;
                stats.snapshots_restored += 1;
            }
            OP_EVICT_SNAPSHOT => {
                let id = unpack_u64(&cmd, 1);
                if let Some(snap) = snapshots.remove(&id) {
                    drop(snap);
                    trim_host_heap();
                    stats.snapshots_evicted += 1;
                }
            }
            OP_RESET => model.reset(),
            OP_SHUTDOWN => break,
            other => {
                return Err(ModelError::Format(format!("rank {}: unknown coordinator opcode {other}", comm.rank())))
            }
        }
    }
    stats.snapshots_held = snapshots.len();
    Ok(stats)
}
