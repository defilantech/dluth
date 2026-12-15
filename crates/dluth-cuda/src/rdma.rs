//! Pure-Rust `libibverbs` RoCE v2 RDMA collective (`RdmaComm`) implementing `dluth_model::comm::Comm`.
//!
//! Zero NCCL dependency. Queue Pair metadata (`lid`, `qpn`, `psn`, `gid`) is exchanged at startup
//! over `TcpBootstrap::allgather_bytes` on the management/socket NIC (e.g. `enP7s7`), and every
//! layer's `[hidden_size] f32` MoE AllReduce (20 KiB on `DeepSeek-V4.1-Flash-1214`) runs directly
//! over ConnectX RoCE v2 RC Queue Pairs with persistent registered Memory Regions (`ibv_reg_mr`).
//!
//! Ordering and RNR-free protocol:
//! - Rank 0 pre-posts one `RECV` per worker at init (before the startup barrier) and re-posts
//!   all `RECV`s before sending the reduced reply, so workers never hit Receiver-Not-Ready.
//! - Each worker pre-posts its `RECV` before sending its partial, so rank 0 never hits RNR.
//! - Rank 0 sums partials in strict ascending rank order (`0..world_size`), matching
//!   `InProcessComm` and `TcpComm` bit-for-bit.

use dluth_model::comm::{Comm, TcpBootstrap};
use dluth_model::ModelError;
use std::time::Duration;

/// RoCE v2 HCA and QoS settings read from the environment (matching `ahazidgx1/2/3` defaults).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RdmaConfig {
    /// Preferred HCA names from `DLUTH_RDMA_DEVS` (comma-separated). Empty picks the first active HCA.
    pub devs: Vec<String>,
    /// RoCE v2 GID table index (`DLUTH_RDMA_GID_INDEX`, default `3`).
    pub gid_index: u8,
    /// RoCE v2 IP Traffic Class / DSCP (`DLUTH_RDMA_TC`, default `106`).
    pub traffic_class: u8,
    /// InfiniBand/RoCE Service Level (`DLUTH_RDMA_SL`, default `0`).
    pub service_level: u8,
    /// Maximum single-round AllReduce payload in bytes (default `1 MiB`; larger buffers chunk automatically).
    pub max_bytes: usize,
}

impl Default for RdmaConfig {
    fn default() -> Self {
        Self { devs: Vec::new(), gid_index: 3, traffic_class: 106, service_level: 0, max_bytes: 1024 * 1024 }
    }
}

impl RdmaConfig {
    /// Loads RoCE v2 settings from `DLUTH_RDMA_DEVS`, `DLUTH_RDMA_GID_INDEX`, `DLUTH_RDMA_TC`,
    /// and `DLUTH_RDMA_SL`.
    pub fn from_env() -> Result<Self, ModelError> {
        let mut cfg = Self::default();
        if let Ok(raw) = std::env::var("DLUTH_RDMA_DEVS") {
            cfg.devs = raw.split(',').map(str::trim).filter(|s| !s.is_empty()).map(str::to_string).collect();
        }
        if let Ok(raw) = std::env::var("DLUTH_RDMA_GID_INDEX") {
            cfg.gid_index = raw
                .parse::<u8>()
                .map_err(|_| ModelError::Format(format!("DLUTH_RDMA_GID_INDEX={raw:?} is not a valid u8")))?;
        }
        if let Ok(raw) = std::env::var("DLUTH_RDMA_TC") {
            cfg.traffic_class = raw
                .parse::<u8>()
                .map_err(|_| ModelError::Format(format!("DLUTH_RDMA_TC={raw:?} is not a valid u8")))?;
        }
        if let Ok(raw) = std::env::var("DLUTH_RDMA_SL") {
            cfg.service_level = raw
                .parse::<u8>()
                .map_err(|_| ModelError::Format(format!("DLUTH_RDMA_SL={raw:?} is not a valid u8")))?;
        }
        Ok(cfg)
    }
}

#[cfg(has_ibverbs)]
mod imp {
    use super::*;
    use std::ffi::{c_void, CStr};
    use std::sync::Mutex;

    #[allow(non_camel_case_types, non_snake_case, non_upper_case_globals, dead_code, clippy::all)]
    mod ibv {
        include!(concat!(env!("OUT_DIR"), "/ibv_sys.rs"));
    }

    const PORT_NUM: u8 = 1;
    const EP_WIRE_LEN: usize = 26;

    #[derive(Clone, Copy, Debug, Default)]
    struct QpEndpoint {
        lid: u16,
        qpn: u32,
        psn: u32,
        gid: [u8; 16],
    }

    impl QpEndpoint {
        fn encode(&self, out: &mut [u8]) {
            out[0..2].copy_from_slice(&self.lid.to_le_bytes());
            out[2..6].copy_from_slice(&self.qpn.to_le_bytes());
            out[6..10].copy_from_slice(&self.psn.to_le_bytes());
            out[10..26].copy_from_slice(&self.gid);
        }

        fn decode(raw: &[u8]) -> Self {
            let mut gid = [0u8; 16];
            gid.copy_from_slice(&raw[10..26]);
            Self {
                lid: u16::from_le_bytes([raw[0], raw[1]]),
                qpn: u32::from_le_bytes([raw[2], raw[3], raw[4], raw[5]]),
                psn: u32::from_le_bytes([raw[6], raw[7], raw[8], raw[9]]),
                gid,
            }
        }
    }

    struct RegisteredBuf {
        data: Vec<u8>,
        mr: *mut ibv::ibv_mr,
    }

    impl RegisteredBuf {
        fn new(pd: *mut ibv::ibv_pd, len: usize) -> Result<Self, ModelError> {
            let mut data = vec![0u8; len];
            let access =
                (ibv::IBV_ACCESS_LOCAL_WRITE | ibv::IBV_ACCESS_REMOTE_WRITE | ibv::IBV_ACCESS_REMOTE_READ) as i32;
            // SAFETY: `pd` is a valid Protection Domain, `data` lives inside `RegisteredBuf` and
            // is never reallocated before `ibv_dereg_mr` runs in `Drop`.
            let mr = unsafe { ibv::dluth_ibv_reg_mr(pd, data.as_mut_ptr() as *mut c_void, len, access) };
            if mr.is_null() {
                return Err(ModelError::Device(format!("ibv_reg_mr failed for {len} bytes")));
            }
            Ok(Self { data, mr })
        }

        fn lkey(&self) -> u32 {
            // SAFETY: `self.mr` is non-null and valid until `Drop`.
            unsafe { (*self.mr).lkey }
        }

        fn addr(&self) -> u64 {
            self.data.as_ptr() as u64
        }
    }

    impl Drop for RegisteredBuf {
        fn drop(&mut self) {
            if !self.mr.is_null() {
                // SAFETY: `self.mr` was returned by `dluth_ibv_reg_mr` and is deregistered once
                // while `self.data` is still alive.
                unsafe {
                    ibv::ibv_dereg_mr(self.mr);
                }
            }
        }
    }

    struct PeerQp {
        qp: *mut ibv::ibv_qp,
        recv_buf: RegisteredBuf,
    }

    struct RdmaInner {
        ctx: *mut ibv::ibv_context,
        pd: *mut ibv::ibv_pd,
        send_cq: *mut ibv::ibv_cq,
        recv_cq: *mut ibv::ibv_cq,
        send_buf: RegisteredBuf,
        peers: Vec<PeerQp>,
        max_bytes: usize,
        is_master: bool,
    }

    // SAFETY: `RdmaInner` is exclusively synchronized by a `Mutex` inside `RdmaComm`, and all
    // libibverbs handles (`ctx`, `pd`, `cq`, `qp`, `mr`) are thread-safe under external locking.
    unsafe impl Send for RdmaInner {}

    impl Drop for RdmaInner {
        fn drop(&mut self) {
            for p in &mut self.peers {
                if !p.qp.is_null() {
                    // SAFETY: `p.qp` was created by `ibv_create_qp` and is destroyed before CQ/PD.
                    unsafe {
                        ibv::ibv_destroy_qp(p.qp);
                    }
                    p.qp = std::ptr::null_mut();
                }
            }
            // Drop MRs (`recv_buf` inside `peers`, then `send_buf`) before destroying PD/CQ/ctx.
            self.peers.clear();
            if !self.send_buf.mr.is_null() {
                // SAFETY: deregister `send_buf.mr` before `ibv_dealloc_pd`.
                unsafe {
                    ibv::ibv_dereg_mr(self.send_buf.mr);
                }
                self.send_buf.mr = std::ptr::null_mut();
            }
            if !self.send_cq.is_null() {
                // SAFETY: all QPs referencing `self.send_cq` have been destroyed above.
                unsafe {
                    ibv::ibv_destroy_cq(self.send_cq);
                }
            }
            if !self.recv_cq.is_null() {
                // SAFETY: all QPs referencing `self.recv_cq` have been destroyed above.
                unsafe {
                    ibv::ibv_destroy_cq(self.recv_cq);
                }
            }
            if !self.pd.is_null() {
                // SAFETY: all QPs and MRs referencing `self.pd` have been destroyed above.
                unsafe {
                    ibv::ibv_dealloc_pd(self.pd);
                }
            }
            if !self.ctx.is_null() {
                // SAFETY: all objects belonging to `self.ctx` have been destroyed above.
                unsafe {
                    ibv::ibv_close_device(self.ctx);
                }
            }
        }
    }

    fn post_recv(qp: *mut ibv::ibv_qp, buf: &RegisteredBuf, bytes: usize, wr_id: u64) -> Result<(), ModelError> {
        let mut sge = ibv::ibv_sge { addr: buf.addr(), length: bytes as u32, lkey: buf.lkey() };
        let mut wr = ibv::ibv_recv_wr { wr_id, next: std::ptr::null_mut(), sg_list: &mut sge, num_sge: 1 };
        let mut bad: *mut ibv::ibv_recv_wr = std::ptr::null_mut();
        // SAFETY: `qp` is a valid RTS RC QP, `wr` and `sge` point to live registered memory `buf`.
        let rc = unsafe { ibv::dluth_ibv_post_recv(qp, &mut wr, &mut bad) };
        if rc != 0 {
            return Err(ModelError::Device(format!("ibv_post_recv failed with errno {rc}")));
        }
        Ok(())
    }

    fn post_send(qp: *mut ibv::ibv_qp, buf: &RegisteredBuf, bytes: usize, wr_id: u64) -> Result<(), ModelError> {
        let mut sge = ibv::ibv_sge { addr: buf.addr(), length: bytes as u32, lkey: buf.lkey() };
        // SAFETY: `ibv_send_wr` is a plain C struct with unions; zero-initialization sets unused
        // union fields cleanly before setting explicit fields below.
        let mut wr: ibv::ibv_send_wr = unsafe { std::mem::zeroed() };
        wr.wr_id = wr_id;
        wr.sg_list = &mut sge;
        wr.num_sge = 1;
        wr.opcode = ibv::IBV_WR_SEND;
        wr.send_flags = ibv::IBV_SEND_SIGNALED;
        let mut bad: *mut ibv::ibv_send_wr = std::ptr::null_mut();
        // SAFETY: `qp` is a valid RTS RC QP, `wr` and `sge` point to live registered memory `buf`.
        let rc = unsafe { ibv::dluth_ibv_post_send(qp, &mut wr, &mut bad) };
        if rc != 0 {
            return Err(ModelError::Device(format!("ibv_post_send failed with errno {rc}")));
        }
        Ok(())
    }

    fn poll_completions(cq: *mut ibv::ibv_cq, expected: usize) -> Result<(), ModelError> {
        let mut done = 0usize;
        // SAFETY: `ibv_wc` is a POD C struct initialized by `dluth_ibv_poll_cq`.
        let mut wcs: [ibv::ibv_wc; 8] = unsafe { std::mem::zeroed() };
        while done < expected {
            let ask = (expected - done).min(wcs.len()) as i32;
            // SAFETY: `cq` is a valid Completion Queue and `wcs` holds at least `ask` entries.
            let n = unsafe { ibv::dluth_ibv_poll_cq(cq, ask, wcs.as_mut_ptr()) };
            if n < 0 {
                return Err(ModelError::Device(format!("ibv_poll_cq failed with {n}")));
            }
            for wc in &wcs[..n as usize] {
                if wc.status != ibv::IBV_WC_SUCCESS {
                    return Err(ModelError::Device(format!(
                        "RDMA work completion error: status={} wr_id={}",
                        wc.status, wc.wr_id
                    )));
                }
                done += 1;
            }
        }
        Ok(())
    }

    fn transition_qp_to_rts(
        qp: *mut ibv::ibv_qp,
        local_psn: u32,
        remote: &QpEndpoint,
        cfg: &RdmaConfig,
        active_mtu: u32,
    ) -> Result<(), ModelError> {
        // 1. RESET -> INIT.
        // SAFETY: zero-initializing C attr struct before populating fields named in mask.
        let mut attr: ibv::ibv_qp_attr = unsafe { std::mem::zeroed() };
        attr.qp_state = ibv::IBV_QPS_INIT;
        attr.pkey_index = 0;
        attr.port_num = PORT_NUM;
        attr.qp_access_flags = ibv::IBV_ACCESS_LOCAL_WRITE | ibv::IBV_ACCESS_REMOTE_READ | ibv::IBV_ACCESS_REMOTE_WRITE;
        let mask = (ibv::IBV_QP_STATE | ibv::IBV_QP_PKEY_INDEX | ibv::IBV_QP_PORT | ibv::IBV_QP_ACCESS_FLAGS) as i32;
        // SAFETY: `qp` is valid and `attr` initializes every field selected by `mask`.
        let rc = unsafe { ibv::ibv_modify_qp(qp, &mut attr, mask) };
        if rc != 0 {
            return Err(ModelError::Device(format!("ibv_modify_qp(INIT) failed with errno {rc}")));
        }

        // 2. INIT -> RTR (RoCE v2 GRH with `gid_index` and `traffic_class`).
        // SAFETY: zero-initializing C attr struct before populating fields named in mask.
        let mut attr: ibv::ibv_qp_attr = unsafe { std::mem::zeroed() };
        attr.qp_state = ibv::IBV_QPS_RTR;
        attr.path_mtu = active_mtu;
        attr.dest_qp_num = remote.qpn;
        attr.rq_psn = remote.psn;
        attr.max_dest_rd_atomic = 1;
        attr.min_rnr_timer = 12;
        attr.ah_attr.is_global = 1;
        attr.ah_attr.dlid = remote.lid;
        attr.ah_attr.sl = cfg.service_level;
        attr.ah_attr.src_path_bits = 0;
        attr.ah_attr.port_num = PORT_NUM;
        attr.ah_attr.grh.dgid.raw = remote.gid;
        attr.ah_attr.grh.sgid_index = cfg.gid_index;
        attr.ah_attr.grh.hop_limit = 64;
        attr.ah_attr.grh.traffic_class = cfg.traffic_class;
        let mask = (ibv::IBV_QP_STATE
            | ibv::IBV_QP_AV
            | ibv::IBV_QP_PATH_MTU
            | ibv::IBV_QP_DEST_QPN
            | ibv::IBV_QP_RQ_PSN
            | ibv::IBV_QP_MAX_DEST_RD_ATOMIC
            | ibv::IBV_QP_MIN_RNR_TIMER) as i32;
        // SAFETY: `qp` is in INIT and `attr` initializes every field selected by `mask`.
        let rc = unsafe { ibv::ibv_modify_qp(qp, &mut attr, mask) };
        if rc != 0 {
            return Err(ModelError::Device(format!("ibv_modify_qp(RTR) failed with errno {rc}")));
        }

        // 3. RTR -> RTS.
        // SAFETY: zero-initializing C attr struct before populating fields named in mask.
        let mut attr: ibv::ibv_qp_attr = unsafe { std::mem::zeroed() };
        attr.qp_state = ibv::IBV_QPS_RTS;
        attr.timeout = 14;
        attr.retry_cnt = 7;
        attr.rnr_retry = 7;
        attr.sq_psn = local_psn;
        attr.max_rd_atomic = 1;
        let mask = (ibv::IBV_QP_STATE
            | ibv::IBV_QP_TIMEOUT
            | ibv::IBV_QP_RETRY_CNT
            | ibv::IBV_QP_RNR_RETRY
            | ibv::IBV_QP_SQ_PSN
            | ibv::IBV_QP_MAX_QP_RD_ATOMIC) as i32;
        // SAFETY: `qp` is in RTR and `attr` initializes every field selected by `mask`.
        let rc = unsafe { ibv::ibv_modify_qp(qp, &mut attr, mask) };
        if rc != 0 {
            return Err(ModelError::Device(format!("ibv_modify_qp(RTS) failed with errno {rc}")));
        }
        Ok(())
    }

    fn open_active_hca(
        cfg: &RdmaConfig,
    ) -> Result<(*mut ibv::ibv_context, String, ibv::ibv_port_attr, [u8; 16]), ModelError> {
        let mut count = 0i32;
        // SAFETY: `count` is a valid out-pointer for `ibv_get_device_list`.
        let list = unsafe { ibv::ibv_get_device_list(&mut count) };
        if list.is_null() || count <= 0 {
            return Err(ModelError::Device("no RDMA / InfiniBand HCA devices found by libibverbs".into()));
        }
        let mut chosen: Option<(*mut ibv::ibv_context, String, ibv::ibv_port_attr, [u8; 16])> = None;
        for i in 0..count as usize {
            // SAFETY: `list` has `count` non-null entries returned by `ibv_get_device_list`.
            let dev = unsafe { *list.add(i) };
            // SAFETY: `dev` is a valid element of `list`; `ibv_get_device_name` returns a NUL-terminated string.
            let name = unsafe { CStr::from_ptr(ibv::ibv_get_device_name(dev)) }.to_string_lossy().into_owned();
            if !cfg.devs.is_empty() && !cfg.devs.iter().any(|wanted| wanted == &name) {
                continue;
            }
            // SAFETY: `dev` is valid until `ibv_free_device_list`.
            let ctx = unsafe { ibv::ibv_open_device(dev) };
            if ctx.is_null() {
                continue;
            }
            // SAFETY: `ibv_port_attr` is a POD C struct populated by `dluth_ibv_query_port`.
            let mut port_attr: ibv::ibv_port_attr = unsafe { std::mem::zeroed() };
            // SAFETY: `ctx` is an open HCA context and `port_attr` is a valid out-pointer.
            let rc = unsafe { ibv::dluth_ibv_query_port(ctx, PORT_NUM, &mut port_attr) };
            if rc == 0 && port_attr.state == ibv::IBV_PORT_ACTIVE {
                // SAFETY: `ibv_gid` is a 16-byte C union populated by `ibv_query_gid`.
                let mut gid: ibv::ibv_gid = unsafe { std::mem::zeroed() };
                // SAFETY: `ctx` is valid and `gid` is a valid out-pointer.
                let grc = unsafe { ibv::ibv_query_gid(ctx, PORT_NUM, cfg.gid_index as i32, &mut gid) };
                if grc == 0 {
                    // SAFETY: `gid.raw` is a `[u8; 16]` union member initialized by `ibv_query_gid`.
                    let raw = unsafe { gid.raw };
                    chosen = Some((ctx, name, port_attr, raw));
                    break;
                }
            }
            // SAFETY: closing unselected context opened in this loop iteration.
            unsafe {
                ibv::ibv_close_device(ctx);
            }
        }
        // SAFETY: frees the list returned by `ibv_get_device_list`; open `ctx` stays valid.
        unsafe {
            ibv::ibv_free_device_list(list);
        }
        chosen.ok_or_else(|| {
            ModelError::Device(format!(
                "no active RoCE v2 HCA port found (DLUTH_RDMA_DEVS={:?}, gid_index={})",
                cfg.devs, cfg.gid_index
            ))
        })
    }

    /// Pure-Rust `libibverbs` RoCE v2 collective group.
    pub struct RdmaComm {
        bootstrap: TcpBootstrap,
        hca_name: String,
        inner: Mutex<RdmaInner>,
    }

    impl RdmaComm {
        /// Connects `world_size` ranks over RoCE v2 using `master_addr` for TCP QP metadata exchange.
        pub fn connect(
            rank: usize,
            world_size: usize,
            master_addr: &str,
            connect_timeout: Duration,
            cfg: RdmaConfig,
        ) -> Result<Self, ModelError> {
            let bootstrap = TcpBootstrap::connect(rank, world_size, master_addr, connect_timeout)?;
            if world_size == 1 {
                return Err(ModelError::Format("RdmaComm requires world_size > 1".into()));
            }
            let (ctx, hca_name, port_attr, gid) = open_active_hca(&cfg)?;
            // SAFETY: `ctx` is an open libibverbs device context.
            let pd = unsafe { ibv::ibv_alloc_pd(ctx) };
            if pd.is_null() {
                // SAFETY: cleanup on allocation failure.
                unsafe { ibv::ibv_close_device(ctx) };
                return Err(ModelError::Device("ibv_alloc_pd failed".into()));
            }
            let cq_entries = ((world_size * 4).max(32)) as i32;
            // SAFETY: `ctx` is valid; completion channel is null (polled mode). Separate send/recv
            // CQs prevent early next-round RECV completions from racing with current-round SEND polls.
            let send_cq = unsafe { ibv::ibv_create_cq(ctx, cq_entries, std::ptr::null_mut(), std::ptr::null_mut(), 0) };
            let recv_cq = unsafe { ibv::ibv_create_cq(ctx, cq_entries, std::ptr::null_mut(), std::ptr::null_mut(), 0) };
            if send_cq.is_null() || recv_cq.is_null() {
                // SAFETY: cleanup on failure.
                unsafe {
                    if !send_cq.is_null() {
                        ibv::ibv_destroy_cq(send_cq);
                    }
                    if !recv_cq.is_null() {
                        ibv::ibv_destroy_cq(recv_cq);
                    }
                    ibv::ibv_dealloc_pd(pd);
                    ibv::ibv_close_device(ctx);
                }
                return Err(ModelError::Device("ibv_create_cq failed".into()));
            }

            let is_master = rank == 0;
            let num_peers = if is_master { world_size - 1 } else { 1 };
            let send_buf = RegisteredBuf::new(pd, cfg.max_bytes)?;
            let mut peers = Vec::with_capacity(num_peers);
            let mut local_eps = Vec::with_capacity(num_peers);

            for p in 0..num_peers {
                // SAFETY: zero-initializing C struct before setting required fields.
                let mut init: ibv::ibv_qp_init_attr = unsafe { std::mem::zeroed() };
                init.send_cq = send_cq;
                init.recv_cq = recv_cq;
                init.qp_type = ibv::IBV_QPT_RC;
                init.cap.max_send_wr = 16;
                init.cap.max_recv_wr = 16;
                init.cap.max_send_sge = 1;
                init.cap.max_recv_sge = 1;
                // SAFETY: `pd` and `cq` are valid and outlive the created QP.
                let qp = unsafe { ibv::ibv_create_qp(pd, &mut init) };
                if qp.is_null() {
                    return Err(ModelError::Device("ibv_create_qp failed".into()));
                }
                let recv_buf = RegisteredBuf::new(pd, cfg.max_bytes)?;
                // SAFETY: `qp` is non-null and holds its assigned `qp_num`.
                let qpn = unsafe { (*qp).qp_num };
                let psn = ((rank as u32 + 1) * 1009 + p as u32) & 0x00ff_ffff;
                local_eps.push(QpEndpoint { lid: port_attr.lid, qpn, psn, gid });
                peers.push(PeerQp { qp, recv_buf });
            }

            // Exchange QP endpoints: every rank sends `world_size - 1` slots (`EP_WIRE_LEN` each).
            let slot_count = world_size - 1;
            let mut wire = vec![0u8; slot_count * EP_WIRE_LEN];
            if is_master {
                for (i, ep) in local_eps.iter().enumerate() {
                    ep.encode(&mut wire[i * EP_WIRE_LEN..(i + 1) * EP_WIRE_LEN]);
                }
            } else {
                local_eps[0].encode(&mut wire[0..EP_WIRE_LEN]);
            }
            let gathered = bootstrap.allgather_bytes(&wire)?;

            let mtu = port_attr.active_mtu;
            if is_master {
                for (i, peer) in peers.iter().enumerate() {
                    let remote = QpEndpoint::decode(&gathered[i + 1][0..EP_WIRE_LEN]);
                    transition_qp_to_rts(peer.qp, local_eps[i].psn, &remote, &cfg, mtu)?;
                    // Pre-post first round's RECV before barrier so workers never see RNR.
                    post_recv(peer.qp, &peer.recv_buf, cfg.max_bytes, i as u64)?;
                }
            } else {
                let off = (rank - 1) * EP_WIRE_LEN;
                let remote = QpEndpoint::decode(&gathered[0][off..off + EP_WIRE_LEN]);
                transition_qp_to_rts(peers[0].qp, local_eps[0].psn, &remote, &cfg, mtu)?;
            }
            bootstrap.barrier()?;

            Ok(Self {
                bootstrap,
                hca_name,
                inner: Mutex::new(RdmaInner {
                    ctx,
                    pd,
                    send_cq,
                    recv_cq,
                    send_buf,
                    peers,
                    max_bytes: cfg.max_bytes,
                    is_master,
                }),
            })
        }

        pub fn hca_name(&self) -> &str {
            &self.hca_name
        }
    }

    impl Comm for RdmaComm {
        fn rank(&self) -> usize {
            self.bootstrap.rank()
        }

        fn world_size(&self) -> usize {
            self.bootstrap.world_size()
        }

        fn allreduce_sum_f32(&self, buf: &mut [f32]) -> Result<(), ModelError> {
            if buf.is_empty() {
                return Ok(());
            }
            let mut inner = self.inner.lock().expect("rdma comm poisoned");
            let max_elems = (inner.max_bytes / 4).max(1);
            for chunk in buf.chunks_mut(max_elems) {
                let byte_len = chunk.len() * 4;
                if inner.is_master {
                    let n_peers = inner.peers.len();
                    // 1. Wait for all workers' SEND completions into pre-posted RECV buffers.
                    poll_completions(inner.recv_cq, n_peers)?;
                    // 2. Deterministic ascending rank sum: rank 0 + rank 1 + ... + rank (world_size - 1).
                    for peer in &inner.peers {
                        for (acc, bytes) in chunk.iter_mut().zip(peer.recv_buf.data[..byte_len].as_chunks::<4>().0) {
                            *acc += f32::from_le_bytes(*bytes);
                        }
                    }
                    for (dst, &v) in inner.send_buf.data[..byte_len].as_chunks_mut::<4>().0.iter_mut().zip(chunk.iter())
                    {
                        *dst = v.to_le_bytes();
                    }
                    // 3. Re-post next round's RECVs BEFORE replying so workers never hit RNR.
                    let max_bytes = inner.max_bytes;
                    for (i, peer) in inner.peers.iter().enumerate() {
                        post_recv(peer.qp, &peer.recv_buf, max_bytes, i as u64)?;
                    }
                    // 4. Send reduced vector to every worker and wait for send completions.
                    for (i, peer) in inner.peers.iter().enumerate() {
                        post_send(peer.qp, &inner.send_buf, byte_len, 1000 + i as u64)?;
                    }
                    poll_completions(inner.send_cq, n_peers)?;
                } else {
                    for (dst, &v) in inner.send_buf.data[..byte_len].as_chunks_mut::<4>().0.iter_mut().zip(chunk.iter())
                    {
                        *dst = v.to_le_bytes();
                    }
                    let qp = inner.peers[0].qp;
                    let max_bytes = inner.max_bytes;
                    // 1. Pre-post RECV before SEND so rank 0's reply never hits RNR.
                    post_recv(qp, &inner.peers[0].recv_buf, max_bytes, 1)?;
                    // 2. Send partial to rank 0.
                    post_send(qp, &inner.send_buf, byte_len, 2)?;
                    // 3. Wait for our SEND completion and rank 0's RECV reply on their respective CQs.
                    poll_completions(inner.send_cq, 1)?;
                    poll_completions(inner.recv_cq, 1)?;
                    for (dst, bytes) in
                        chunk.iter_mut().zip(inner.peers[0].recv_buf.data[..byte_len].as_chunks::<4>().0)
                    {
                        *dst = f32::from_le_bytes(*bytes);
                    }
                }
            }
            Ok(())
        }

        fn broadcast_u32(&self, root: usize, buf: &mut [u32]) -> Result<(), ModelError> {
            self.bootstrap.broadcast_u32(root, buf)
        }

        fn barrier(&self) -> Result<(), ModelError> {
            self.bootstrap.barrier()
        }
    }
}

#[cfg(not(has_ibverbs))]
mod imp {
    use super::*;

    /// Stub when built without `libibverbs-dev`; `--comm auto` falls back to `TcpComm`.
    pub struct RdmaComm;

    impl RdmaComm {
        pub fn connect(
            _rank: usize,
            _world_size: usize,
            _master_addr: &str,
            _connect_timeout: Duration,
            _cfg: RdmaConfig,
        ) -> Result<Self, ModelError> {
            Err(ModelError::Unsupported(
                "dluth-cuda was built without libibverbs-dev; install libibverbs-dev or pass --comm tcp".into(),
            ))
        }

        pub fn hca_name(&self) -> &str {
            "none"
        }
    }

    impl Comm for RdmaComm {
        fn rank(&self) -> usize {
            0
        }
        fn world_size(&self) -> usize {
            1
        }
        fn allreduce_sum_f32(&self, _buf: &mut [f32]) -> Result<(), ModelError> {
            unreachable!()
        }
        fn broadcast_u32(&self, _root: usize, _buf: &mut [u32]) -> Result<(), ModelError> {
            unreachable!()
        }
        fn barrier(&self) -> Result<(), ModelError> {
            unreachable!()
        }
    }
}

pub use imp::RdmaComm;
