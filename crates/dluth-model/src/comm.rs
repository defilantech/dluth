//! Pure-Rust collective communication primitives (`Comm`) for multi-rank `EP` / `TP` execution.
//!
//! Three implementations live here, with zero third-party networking or collective dependencies:
//! - [`SingleRankComm`]: zero-overhead no-op when `world_size == 1`.
//! - [`InProcessComm`]: deterministic multi-thread group for CPU tests and CI verification.
//! - [`TcpComm`] / [`TcpBootstrap`]: pure-Rust TCP control plane and fallback collective transport
//!   (`TCP_NODELAY`), also reused by `dluth-cuda`'s pure-Rust `libibverbs` RoCE v2 backend to
//!   exchange Queue Pair metadata (`lid`, `qpn`, `psn`, `gid`) at startup.
//!
//! Every `allreduce_sum_f32` sums rank partials in strict ascending rank order (`0..world_size`)
//! so floating-point addition order is deterministic across transports.

use crate::error::ModelError;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// Default timeout waiting for all ranks to complete TCP rendezvous at cluster startup.
pub const DEFAULT_COMM_BOOT_TIMEOUT: Duration = Duration::from_secs(120);

/// Default per-collective timeout waiting on peer ranks during inference steps.
pub const DEFAULT_COMM_STEP_TIMEOUT: Duration = Duration::from_secs(30);

/// Converts an IEEE-754 `f32` to BF16 (`u16`) using round-to-nearest-even.
#[inline]
pub fn f32_to_bf16_rne(x: f32) -> u16 {
    let bits = x.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7fff + lsb) >> 16) as u16
}

/// Converts a BF16 (`u16`) bit pattern to `f32`.
#[inline]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Collective communication interface shared by CPU (`InProcessComm`, `TcpComm`) and GPU
/// (`RdmaComm` over `libibverbs` RoCE v2).
pub trait Comm: Send + Sync {
    fn rank(&self) -> usize;
    fn world_size(&self) -> usize;

    /// In-place elementwise sum across all ranks, writing the identical reduced vector back to
    /// every rank in deterministic rank order (`0..world_size`).
    fn allreduce_sum_f32(&self, buf: &mut [f32]) -> Result<(), ModelError>;

    /// In-place elementwise BF16 sum across all ranks (accumulated in `f32` in ascending rank
    /// order and rounded back to BF16 RNE). Halves wire bytes for large prefill payloads.
    fn allreduce_sum_bf16(&self, buf: &mut [u16]) -> Result<(), ModelError> {
        let mut tmp: Vec<f32> = buf.iter().map(|&b| bf16_to_f32(b)).collect();
        self.allreduce_sum_f32(&mut tmp)?;
        for (dst, &v) in buf.iter_mut().zip(&tmp) {
            *dst = f32_to_bf16_rne(v);
        }
        Ok(())
    }

    /// Broadcasts `buf` from `root` to every rank.
    fn broadcast_u32(&self, root: usize, buf: &mut [u32]) -> Result<(), ModelError>;

    /// Blocks until every rank in the group reaches the barrier.
    fn barrier(&self) -> Result<(), ModelError>;

    /// Whether this collective group has observed an unrecoverable peer loss or timeout.
    fn is_peer_lost(&self) -> bool {
        false
    }

    /// Collectively pins a host-accessible buffer `[ptr, ptr + len)` as a Direct Memory Region for
    /// zero-copy RDMA sends and direct `RDMA_WRITE_WITH_IMM` AllGather. All ranks must invoke this
    /// in the same order with matching `len` so peers can exchange remote keys. Default is a no-op
    /// for non-RDMA transports.
    ///
    /// # Safety
    /// The caller must guarantee `[ptr, ptr + len)` stays valid and unmoved until
    /// [`unregister_direct_buf`](Self::unregister_direct_buf) is called with the same `ptr`.
    unsafe fn register_direct_buf(&self, _ptr: *const u8, _len: usize) {}

    /// Unregisters a buffer previously registered with [`register_direct_buf`](Self::register_direct_buf).
    fn unregister_direct_buf(&self, _ptr: *const u8) {}

    /// Gathers `send` (identical length `n` on every rank) from all ranks in ascending rank order
    /// into `recv` of length `world_size * n`, writing identical results on every rank.
    fn allgather_u32(&self, send: &[u32], recv: &mut [u32]) -> Result<(), ModelError> {
        let ws = self.world_size();
        let n = send.len();
        if recv.len() != ws * n {
            return Err(ModelError::Format(format!(
                "allgather_u32 recv len {} != world_size ({ws}) * send len ({n})",
                recv.len()
            )));
        }
        if n == 0 {
            return Ok(());
        }
        if ws == 1 {
            recv.copy_from_slice(send);
            return Ok(());
        }
        let my_rank = self.rank();
        for r in 0..ws {
            let slot = &mut recv[r * n..(r + 1) * n];
            if r == my_rank {
                slot.copy_from_slice(send);
            }
            self.broadcast_u32(r, slot)?;
        }
        Ok(())
    }
}

/// Zero-overhead collective for a single-rank process.
#[derive(Clone, Copy, Debug, Default)]
pub struct SingleRankComm;

impl Comm for SingleRankComm {
    fn rank(&self) -> usize {
        0
    }

    fn world_size(&self) -> usize {
        1
    }

    fn allreduce_sum_f32(&self, _buf: &mut [f32]) -> Result<(), ModelError> {
        Ok(())
    }

    fn allreduce_sum_bf16(&self, _buf: &mut [u16]) -> Result<(), ModelError> {
        Ok(())
    }

    fn broadcast_u32(&self, root: usize, _buf: &mut [u32]) -> Result<(), ModelError> {
        if root != 0 {
            return Err(ModelError::Format(format!("broadcast root {root} >= world_size 1")));
        }
        Ok(())
    }

    fn barrier(&self) -> Result<(), ModelError> {
        Ok(())
    }
}

struct InProcessState {
    world_size: usize,
    phase: u64,
    arrived: usize,
    /// Number of non-last ranks from the previous phase that have not yet copied its output.
    /// New collectives wait until `draining == 0` so back-to-back broadcasts cannot overwrite
    /// `bcast_u32` or `reduced` before slower threads wake up and read them.
    draining: usize,
    expected_len: Option<usize>,
    partials: Vec<Vec<f32>>,
    reduced: Vec<f32>,
    bcast_u32: Vec<u32>,
    error: Option<String>,
}

struct InProcessGroup {
    state: Mutex<InProcessState>,
    cv: Condvar,
}

/// Deterministic in-process collective across `world_size` threads in the same process.
pub struct InProcessComm {
    rank: usize,
    group: Arc<InProcessGroup>,
}

impl InProcessComm {
    /// Creates a synchronized collective group of `world_size` handles (ranks `0..world_size`).
    pub fn new_group(world_size: usize) -> Result<Vec<Arc<Self>>, ModelError> {
        if world_size == 0 {
            return Err(ModelError::Format("world_size must be at least 1".into()));
        }
        let group = Arc::new(InProcessGroup {
            state: Mutex::new(InProcessState {
                world_size,
                phase: 0,
                arrived: 0,
                draining: 0,
                expected_len: None,
                partials: vec![Vec::new(); world_size],
                reduced: Vec::new(),
                bcast_u32: Vec::new(),
                error: None,
            }),
            cv: Condvar::new(),
        });
        Ok((0..world_size).map(|rank| Arc::new(Self { rank, group: Arc::clone(&group) })).collect())
    }
}

impl Comm for InProcessComm {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.group.state.lock().expect("in-process comm poisoned").world_size
    }

    fn allreduce_sum_f32(&self, buf: &mut [f32]) -> Result<(), ModelError> {
        let mut st = self.group.state.lock().expect("in-process comm poisoned");
        while st.draining > 0 {
            st = self.group.cv.wait(st).expect("in-process comm poisoned");
        }
        let my_phase = st.phase;
        if let Some(len) = st.expected_len {
            if len != buf.len() {
                st.error =
                    Some(format!("allreduce length mismatch: rank {} passed {}, expected {len}", self.rank, buf.len()));
            }
        } else {
            st.expected_len = Some(buf.len());
        }
        st.partials[self.rank].clear();
        st.partials[self.rank].extend_from_slice(buf);
        st.arrived += 1;

        let is_last = st.arrived == st.world_size;
        if is_last {
            if st.error.is_none() {
                let len = buf.len();
                let ws = st.world_size;
                let InProcessState { partials, reduced, .. } = &mut *st;
                reduced.clear();
                reduced.resize(len, 0.0);
                for partial in partials.iter().take(ws) {
                    for (acc, &v) in reduced.iter_mut().zip(partial) {
                        *acc += v;
                    }
                }
            }
            st.arrived = 0;
            st.expected_len = None;
            st.draining = st.world_size - 1;
            st.phase += 1;
            self.group.cv.notify_all();
        } else {
            while st.phase == my_phase {
                st = self.group.cv.wait(st).expect("in-process comm poisoned");
            }
        }

        let res = match &st.error {
            Some(err) => Err(ModelError::Format(err.clone())),
            None => {
                buf.copy_from_slice(&st.reduced);
                Ok(())
            }
        };
        if !is_last {
            st.draining -= 1;
            if st.draining == 0 {
                self.group.cv.notify_all();
            }
        }
        res
    }

    fn broadcast_u32(&self, root: usize, buf: &mut [u32]) -> Result<(), ModelError> {
        let mut st = self.group.state.lock().expect("in-process comm poisoned");
        if root >= st.world_size {
            return Err(ModelError::Format(format!("broadcast root {root} >= world_size {}", st.world_size)));
        }
        while st.draining > 0 {
            st = self.group.cv.wait(st).expect("in-process comm poisoned");
        }
        let my_phase = st.phase;
        if let Some(len) = st.expected_len {
            if len != buf.len() {
                st.error =
                    Some(format!("broadcast length mismatch: rank {} passed {}, expected {len}", self.rank, buf.len()));
            }
        } else {
            st.expected_len = Some(buf.len());
        }
        if self.rank == root {
            st.bcast_u32.clear();
            st.bcast_u32.extend_from_slice(buf);
        }
        st.arrived += 1;

        let is_last = st.arrived == st.world_size;
        if is_last {
            st.arrived = 0;
            st.expected_len = None;
            st.draining = st.world_size - 1;
            st.phase += 1;
            self.group.cv.notify_all();
        } else {
            while st.phase == my_phase {
                st = self.group.cv.wait(st).expect("in-process comm poisoned");
            }
        }

        let res = match &st.error {
            Some(err) => Err(ModelError::Format(err.clone())),
            None => {
                if self.rank != root {
                    buf.copy_from_slice(&st.bcast_u32);
                }
                Ok(())
            }
        };
        if !is_last {
            st.draining -= 1;
            if st.draining == 0 {
                self.group.cv.notify_all();
            }
        }
        res
    }

    fn barrier(&self) -> Result<(), ModelError> {
        let mut st = self.group.state.lock().expect("in-process comm poisoned");
        while st.draining > 0 {
            st = self.group.cv.wait(st).expect("in-process comm poisoned");
        }
        let my_phase = st.phase;
        st.arrived += 1;
        if st.arrived == st.world_size {
            st.arrived = 0;
            st.phase += 1;
            self.group.cv.notify_all();
        } else {
            while st.phase == my_phase {
                st = self.group.cv.wait(st).expect("in-process comm poisoned");
            }
        }
        Ok(())
    }
}

fn peer_lost_err(ctx: &str, e: std::io::Error) -> ModelError {
    ModelError::PeerLost(format!("tcp comm ({ctx}): {e}"))
}

fn configure_timeouts(stream: &TcpStream, timeout: Option<Duration>, ctx: &str) -> Result<(), ModelError> {
    stream.set_read_timeout(timeout).map_err(|e| peer_lost_err(ctx, e))?;
    stream.set_write_timeout(timeout).map_err(|e| peer_lost_err(ctx, e))?;
    Ok(())
}

enum TcpRole {
    /// Rank 0 holds one TCP connection per worker rank `1..world_size` (index `r - 1`).
    Master(Vec<TcpStream>),
    /// Worker rank `r > 0` holds its TCP connection to rank 0.
    Worker(TcpStream),
}

/// Pure-Rust star-topology TCP control channel and collective group.
///
/// Rank 0 binds `master_addr`; ranks `1..world_size` connect with retries until `boot_timeout`.
/// Every socket uses `TCP_NODELAY` and enforces `step_timeout` on collective reads and writes so
/// a lost or hung worker fails fast with [`ModelError::PeerLost`] instead of hanging forever.
///
/// Besides implementing [`Comm`] directly (usable on Mac/CI and as a fallback transport),
/// [`TcpBootstrap::allgather_bytes`] is used by `dluth-cuda`'s RoCE v2 RDMA backend to exchange
/// Queue Pair credentials (`lid`, `qpn`, `psn`, `gid`) before transitioning QPs to `RTS`.
pub struct TcpBootstrap {
    rank: usize,
    world_size: usize,
    peer_lost: AtomicBool,
    role: Mutex<TcpRole>,
}

impl TcpBootstrap {
    /// Establishes the TCP control plane among `world_size` ranks via `master_addr` using the
    /// default per-step collective timeout ([`DEFAULT_COMM_STEP_TIMEOUT`]).
    pub fn connect(
        rank: usize,
        world_size: usize,
        master_addr: &str,
        connect_timeout: Duration,
    ) -> Result<Self, ModelError> {
        Self::connect_with_timeouts(rank, world_size, master_addr, connect_timeout, Some(DEFAULT_COMM_STEP_TIMEOUT))
    }

    /// Establishes the TCP control plane among `world_size` ranks with separate startup
    /// (`boot_timeout`) and per-collective (`step_timeout`) timeouts.
    pub fn connect_with_timeouts(
        rank: usize,
        world_size: usize,
        master_addr: &str,
        boot_timeout: Duration,
        step_timeout: Option<Duration>,
    ) -> Result<Self, ModelError> {
        if world_size == 0 || rank >= world_size {
            return Err(ModelError::Format(format!("invalid rank {rank} for world_size {world_size}")));
        }
        if world_size == 1 {
            return Ok(Self {
                rank: 0,
                world_size: 1,
                peer_lost: AtomicBool::new(false),
                role: Mutex::new(TcpRole::Master(Vec::new())),
            });
        }
        if rank == 0 {
            let listener = TcpListener::bind(master_addr).map_err(|e| peer_lost_err("bind master", e))?;
            Self::accept_workers_with_timeout(listener, world_size, boot_timeout, step_timeout)
        } else {
            let deadline = Instant::now() + boot_timeout;
            let mut stream = loop {
                match TcpStream::connect(master_addr) {
                    Ok(s) => break s,
                    Err(e) => {
                        if Instant::now() >= deadline {
                            return Err(peer_lost_err("connect master", e));
                        }
                        std::thread::sleep(Duration::from_millis(25));
                    }
                }
            };
            stream.set_nodelay(true).map_err(|e| peer_lost_err("set_nodelay", e))?;
            let remaining = deadline.saturating_duration_since(Instant::now()).max(Duration::from_millis(1));
            configure_timeouts(&stream, Some(remaining), "boot handshake timeout")?;
            stream.write_all(&(rank as u32).to_le_bytes()).map_err(|e| peer_lost_err("send rank", e))?;
            let mut ack = [0u8; 4];
            stream.read_exact(&mut ack).map_err(|e| peer_lost_err("read ack", e))?;
            if u32::from_le_bytes(ack) != world_size as u32 {
                return Err(ModelError::Format(format!(
                    "master world_size {} != local world_size {world_size}",
                    u32::from_le_bytes(ack)
                )));
            }
            configure_timeouts(&stream, step_timeout, "set step timeout")?;
            Ok(Self { rank, world_size, peer_lost: AtomicBool::new(false), role: Mutex::new(TcpRole::Worker(stream)) })
        }
    }

    /// Binds an already-created `TcpListener` on rank 0 (handy for ephemeral-port tests).
    pub fn from_listener(listener: TcpListener, world_size: usize) -> Result<Self, ModelError> {
        Self::from_listener_with_timeouts(
            listener,
            world_size,
            DEFAULT_COMM_BOOT_TIMEOUT,
            Some(DEFAULT_COMM_STEP_TIMEOUT),
        )
    }

    /// Binds an already-created `TcpListener` on rank 0 with explicit boot and per-step timeouts.
    pub fn from_listener_with_timeouts(
        listener: TcpListener,
        world_size: usize,
        boot_timeout: Duration,
        step_timeout: Option<Duration>,
    ) -> Result<Self, ModelError> {
        if world_size == 0 {
            return Err(ModelError::Format("world_size must be at least 1".into()));
        }
        if world_size == 1 {
            return Ok(Self {
                rank: 0,
                world_size: 1,
                peer_lost: AtomicBool::new(false),
                role: Mutex::new(TcpRole::Master(Vec::new())),
            });
        }
        Self::accept_workers_with_timeout(listener, world_size, boot_timeout, step_timeout)
    }

    fn accept_workers_with_timeout(
        listener: TcpListener,
        world_size: usize,
        boot_timeout: Duration,
        step_timeout: Option<Duration>,
    ) -> Result<Self, ModelError> {
        listener.set_nonblocking(true).map_err(|e| peer_lost_err("listener nonblocking", e))?;
        let deadline = Instant::now() + boot_timeout;
        let mut slots: Vec<Option<TcpStream>> = (0..world_size - 1).map(|_| None).collect();
        let mut accepted = 0usize;
        while accepted < world_size - 1 {
            let mut stream = match listener.accept() {
                Ok((s, _)) => s,
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    if Instant::now() >= deadline {
                        return Err(ModelError::PeerLost(format!(
                            "tcp comm (accept worker): timed out after {} ms waiting for {} of {} ranks",
                            boot_timeout.as_millis(),
                            world_size - 1 - accepted,
                            world_size - 1
                        )));
                    }
                    std::thread::sleep(Duration::from_millis(10));
                    continue;
                }
                Err(e) => return Err(peer_lost_err("accept worker", e)),
            };
            stream.set_nonblocking(false).map_err(|e| peer_lost_err("worker blocking", e))?;
            stream.set_nodelay(true).map_err(|e| peer_lost_err("set_nodelay", e))?;
            let remaining = deadline.saturating_duration_since(Instant::now()).max(Duration::from_millis(1));
            configure_timeouts(&stream, Some(remaining), "worker handshake timeout")?;
            let mut rank_buf = [0u8; 4];
            stream.read_exact(&mut rank_buf).map_err(|e| peer_lost_err("read worker rank", e))?;
            let peer = u32::from_le_bytes(rank_buf) as usize;
            if peer == 0 || peer >= world_size {
                return Err(ModelError::Format(format!("worker sent invalid rank {peer} for world_size {world_size}")));
            }
            if slots[peer - 1].is_some() {
                return Err(ModelError::Format(format!("duplicate connection from worker rank {peer}")));
            }
            stream
                .write_all(&(world_size as u32).to_le_bytes())
                .map_err(|e| peer_lost_err("send world_size ack", e))?;
            configure_timeouts(&stream, step_timeout, "set step timeout")?;
            slots[peer - 1] = Some(stream);
            accepted += 1;
        }
        let peers: Vec<TcpStream> = slots.into_iter().map(|s| s.expect("all worker ranks connected")).collect();
        Ok(Self { rank: 0, world_size, peer_lost: AtomicBool::new(false), role: Mutex::new(TcpRole::Master(peers)) })
    }

    fn write_exact(&self, s: &mut TcpStream, data: &[u8], ctx: &str) -> Result<(), ModelError> {
        s.write_all(data).map_err(|e| {
            self.peer_lost.store(true, Ordering::SeqCst);
            peer_lost_err(ctx, e)
        })
    }

    fn read_exact(&self, s: &mut TcpStream, data: &mut [u8], ctx: &str) -> Result<(), ModelError> {
        s.read_exact(data).map_err(|e| {
            self.peer_lost.store(true, Ordering::SeqCst);
            peer_lost_err(ctx, e)
        })
    }

    fn check_alive(&self, ctx: &str) -> Result<(), ModelError> {
        if self.peer_lost.load(Ordering::SeqCst) {
            return Err(ModelError::PeerLost(format!("tcp comm ({ctx}): cluster peer already lost")));
        }
        Ok(())
    }

    /// Exchanges fixed-size byte payloads of length `local.len()` across all ranks, returning
    /// `world_size` buffers ordered by rank `0..world_size`.
    pub fn allgather_bytes(&self, local: &[u8]) -> Result<Vec<Vec<u8>>, ModelError> {
        if self.world_size == 1 {
            return Ok(vec![local.to_vec()]);
        }
        self.check_alive("allgather")?;
        let n = local.len();
        let mut role = self.role.lock().expect("tcp comm poisoned");
        match &mut *role {
            TcpRole::Master(peers) => {
                let mut gathered = Vec::with_capacity(self.world_size);
                gathered.push(local.to_vec());
                for p in peers.iter_mut() {
                    let mut buf = vec![0u8; n];
                    self.read_exact(p, &mut buf, "allgather recv")?;
                    gathered.push(buf);
                }
                for p in peers.iter_mut() {
                    for chunk in &gathered {
                        self.write_exact(p, chunk, "allgather send")?;
                    }
                }
                Ok(gathered)
            }
            TcpRole::Worker(stream) => {
                self.write_exact(stream, local, "allgather send")?;
                let mut gathered = Vec::with_capacity(self.world_size);
                for _ in 0..self.world_size {
                    let mut buf = vec![0u8; n];
                    self.read_exact(stream, &mut buf, "allgather recv")?;
                    gathered.push(buf);
                }
                Ok(gathered)
            }
        }
    }
}

/// Alias emphasizing [`TcpBootstrap`]'s role as a full [`Comm`] transport.
pub type TcpComm = TcpBootstrap;

impl Comm for TcpBootstrap {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.world_size
    }

    fn is_peer_lost(&self) -> bool {
        self.peer_lost.load(Ordering::SeqCst)
    }

    fn allreduce_sum_f32(&self, buf: &mut [f32]) -> Result<(), ModelError> {
        if self.world_size == 1 || buf.is_empty() {
            return Ok(());
        }
        self.check_alive("allreduce")?;
        let byte_len = buf.len() * 4;
        let mut role = self.role.lock().expect("tcp comm poisoned");
        match &mut *role {
            TcpRole::Master(peers) => {
                // Accumulate in strict ascending rank order: rank 0 first, then 1..world_size.
                let mut raw = vec![0u8; byte_len];
                for p in peers.iter_mut() {
                    self.read_exact(p, &mut raw, "allreduce recv")?;
                    for (acc, chunk) in buf.iter_mut().zip(raw.as_chunks::<4>().0) {
                        *acc += f32::from_le_bytes(*chunk);
                    }
                }
                for (dst, &v) in raw.as_chunks_mut::<4>().0.iter_mut().zip(buf.iter()) {
                    *dst = v.to_le_bytes();
                }
                for p in peers.iter_mut() {
                    self.write_exact(p, &raw, "allreduce send")?;
                }
                Ok(())
            }
            TcpRole::Worker(stream) => {
                let mut raw = vec![0u8; byte_len];
                for (dst, &v) in raw.as_chunks_mut::<4>().0.iter_mut().zip(buf.iter()) {
                    *dst = v.to_le_bytes();
                }
                self.write_exact(stream, &raw, "allreduce send")?;
                self.read_exact(stream, &mut raw, "allreduce recv")?;
                for (dst, chunk) in buf.iter_mut().zip(raw.as_chunks::<4>().0) {
                    *dst = f32::from_le_bytes(*chunk);
                }
                Ok(())
            }
        }
    }

    fn broadcast_u32(&self, root: usize, buf: &mut [u32]) -> Result<(), ModelError> {
        if root >= self.world_size {
            return Err(ModelError::Format(format!("broadcast root {root} >= world_size {}", self.world_size)));
        }
        if self.world_size == 1 || buf.is_empty() {
            return Ok(());
        }
        self.check_alive("broadcast")?;
        let byte_len = buf.len() * 4;
        let mut raw = vec![0u8; byte_len];
        let mut role = self.role.lock().expect("tcp comm poisoned");
        match &mut *role {
            TcpRole::Master(peers) => {
                if root == 0 {
                    for (dst, &v) in raw.as_chunks_mut::<4>().0.iter_mut().zip(buf.iter()) {
                        *dst = v.to_le_bytes();
                    }
                } else {
                    self.read_exact(&mut peers[root - 1], &mut raw, "bcast recv from root")?;
                    for (dst, chunk) in buf.iter_mut().zip(raw.as_chunks::<4>().0) {
                        *dst = u32::from_le_bytes(*chunk);
                    }
                }
                for (idx, p) in peers.iter_mut().enumerate() {
                    if idx + 1 != root {
                        self.write_exact(p, &raw, "bcast send")?;
                    }
                }
                Ok(())
            }
            TcpRole::Worker(stream) => {
                if self.rank == root {
                    for (dst, &v) in raw.as_chunks_mut::<4>().0.iter_mut().zip(buf.iter()) {
                        *dst = v.to_le_bytes();
                    }
                    self.write_exact(stream, &raw, "bcast send")?;
                } else {
                    self.read_exact(stream, &mut raw, "bcast recv")?;
                    for (dst, chunk) in buf.iter_mut().zip(raw.as_chunks::<4>().0) {
                        *dst = u32::from_le_bytes(*chunk);
                    }
                }
                Ok(())
            }
        }
    }

    fn barrier(&self) -> Result<(), ModelError> {
        let mut dummy = [0.0f32; 1];
        self.allreduce_sum_f32(&mut dummy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comm_allgather_u32_orders_ranks_deterministically() {
        let single = SingleRankComm;
        let mut single_out = vec![0u32; 3];
        single.allgather_u32(&[7, 8, 9], &mut single_out).unwrap();
        assert_eq!(single_out, vec![7, 8, 9]);
        assert!(single.allgather_u32(&[1, 2], &mut single_out).is_err());

        let group = InProcessComm::new_group(3).unwrap();
        let handles: Vec<_> = group
            .into_iter()
            .map(|c| {
                std::thread::spawn(move || {
                    let base = (c.rank() as u32 + 1) * 100;
                    let send = [base, base + 1, base + 2];
                    let mut recv = vec![0u32; 9];
                    c.allgather_u32(&send, &mut recv).unwrap();
                    recv
                })
            })
            .collect();
        for h in handles {
            assert_eq!(h.join().unwrap(), vec![100, 101, 102, 200, 201, 202, 300, 301, 302]);
        }
    }

    #[test]
    fn in_process_comm_allreduce_and_broadcast_are_deterministic() {
        let group = InProcessComm::new_group(3).unwrap();
        let handles: Vec<_> = group
            .into_iter()
            .map(|c| {
                std::thread::spawn(move || {
                    let r = c.rank() as f32;
                    let mut v = vec![1.0 + r, 10.0 * (r + 1.0), -0.5 * r];
                    c.allreduce_sum_f32(&mut v).unwrap();
                    let mut tok = if c.rank() == 0 { vec![42u32, 99u32] } else { vec![0u32; 2] };
                    c.broadcast_u32(0, &mut tok).unwrap();
                    c.barrier().unwrap();
                    (v, tok)
                })
            })
            .collect();
        for h in handles {
            let (v, tok) = h.join().unwrap();
            assert_eq!(v, vec![6.0, 60.0, -1.5]);
            assert_eq!(tok, vec![42, 99]);
        }
    }

    #[test]
    fn tcp_comm_boot_timeout_aborts_when_worker_missing() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let start = Instant::now();
        let err = TcpBootstrap::from_listener_with_timeouts(
            listener,
            2,
            Duration::from_millis(80),
            Some(Duration::from_millis(100)),
        )
        .err()
        .expect("missing worker must time out");
        assert!(matches!(err, ModelError::PeerLost(_)), "expected PeerLost, got {err:?}");
        assert!(start.elapsed() < Duration::from_secs(2), "boot timeout hung: {:?}", start.elapsed());
    }

    #[test]
    fn tcp_comm_detects_killed_or_stalled_worker_within_step_timeout_and_latches_peer_lost() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let worker_handle = std::thread::spawn(move || {
            TcpBootstrap::connect_with_timeouts(1, 2, &addr, Duration::from_secs(2), Some(Duration::from_millis(120)))
                .unwrap()
        });
        let master = TcpBootstrap::from_listener_with_timeouts(
            listener,
            2,
            Duration::from_secs(2),
            Some(Duration::from_millis(120)),
        )
        .unwrap();
        let worker = worker_handle.join().unwrap();

        // Sanity: barrier works while both ranks are healthy.
        let m_ref = Arc::new(master);
        let w_ref = Arc::new(worker);
        let w_barrier = Arc::clone(&w_ref);
        let j = std::thread::spawn(move || w_barrier.barrier().unwrap());
        m_ref.barrier().unwrap();
        j.join().unwrap();
        assert!(!m_ref.is_peer_lost());

        // Case 1: worker stalls (stays open without sending) -> master times out within step_timeout.
        let start = Instant::now();
        let mut buf = [1.0f32; 4];
        let err = m_ref.allreduce_sum_f32(&mut buf).unwrap_err();
        assert!(matches!(err, ModelError::PeerLost(_)), "expected PeerLost on stall, got {err:?}");
        assert!(start.elapsed() < Duration::from_secs(2), "step timeout did not fire: {:?}", start.elapsed());
        assert!(m_ref.is_peer_lost(), "peer_lost must latch true after timeout");

        // Subsequent calls fail immediately without blocking.
        let fast = Instant::now();
        let err2 = m_ref.barrier().unwrap_err();
        assert!(matches!(err2, ModelError::PeerLost(_)), "{err2:?}");
        assert!(fast.elapsed() < Duration::from_millis(50));
        drop(w_ref);
    }
}
