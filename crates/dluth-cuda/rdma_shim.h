#pragma once

#include <infiniband/verbs.h>
#include <stddef.h>
#include <stdint.h>

// Non-inline wrappers around libibverbs static-inline operations so Rust FFI
// can invoke them safely with bindgen-generated ABI-exact structs.
int dluth_ibv_query_port(struct ibv_context* ctx, uint8_t port_num, struct ibv_port_attr* attr);
struct ibv_mr* dluth_ibv_reg_mr(struct ibv_pd* pd, void* addr, size_t length, int access);
int dluth_ibv_post_send(struct ibv_qp* qp, struct ibv_send_wr* wr, struct ibv_send_wr** bad_wr);
int dluth_ibv_post_recv(struct ibv_qp* qp, struct ibv_recv_wr* wr, struct ibv_recv_wr** bad_wr);
int dluth_ibv_poll_cq(struct ibv_cq* cq, int num_entries, struct ibv_wc* wc);
