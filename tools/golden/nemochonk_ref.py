"""Generate the tiny quantized NemoChonk fixture and its reference golden vectors.

Test tooling only. Nothing here is part of the engine.

Usage:
    python3 tools/golden/nemochonk_ref.py tests/fixtures

Writes tests/fixtures/tiny-nemochonk/:
  - params.json                (7 sublayers "M-M*EME": GDP, dense FFN, GDP, DSA+MoE, GDP+MoE, MXFP4 experts)
  - tekken.json                (Tekken v15 byte-level BPE with NemoChonk special token IDs)
  - consolidated.safetensors   (BF16 dense/attn/GDP/shared + F32 qscale_weight + packed U8 MXFP4 experts)
  - golden.json                (6-token prompt + 6 greedy decode steps with top-5 logprobs & tokens)

All math follows the verified Mistral 5 / NemoChonk equations using standard-library Python
so it reproduces identically on any machine without extra dependencies.
"""

import base64
import json
import math
import random
import struct
import sys
from pathlib import Path

SEED = 20261227

FP4_E2M1 = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]

DIM = 32
HIDDEN_DIM = 64
N_LAYERS = 7
PATTERN = "M-M*EME"
DSA_SHARING = "off,off,off,full,off,off,off"
N_HEADS = 4
N_KV_HEADS = 1
HEAD_DIM = 8
Q_DIM = N_HEADS * HEAD_DIM
KV_DIM = N_KV_HEADS * HEAD_DIM
NORM_EPS = 1e-5
CLAMP_SCALE = 16.0

GDP_QK_HEADS = 2
GDP_V_HEADS = 2
GDP_QK_DIM = 8
GDP_V_DIM = 8
GDP_CONV = 4
GDP_HOUSEHOLDER = 3
GDP_Q_DIM = GDP_QK_HEADS * GDP_QK_DIM
GDP_K_DIM = GDP_Q_DIM * GDP_HOUSEHOLDER
GDP_O_DIM = GDP_V_HEADS * GDP_V_DIM
GDP_V_DIM_TOTAL = GDP_O_DIM * GDP_HOUSEHOLDER
GDP_BETA_DIM = GDP_V_HEADS * GDP_HOUSEHOLDER

DSA_TOPK = 4
DSA_N_HEADS = 2
DSA_HEAD_DIM = 8
DSA_NORM_EPS = 1e-6

NUM_EXPERTS = 6
TOP_K_EXPERTS = 2
ROUTED_SCALE = 3.16
EXPERT_HIDDEN = 64
EXPERT_LATENT = 32

NUM_RESIDUALS = 3
MAX_FORGET = 0.1
BLOCK_SIZE_IN = 32

NUM_SPECIAL = 40
VOCAB_SIZE = NUM_SPECIAL + 256
MAX_POS = 128

TEKKEN_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def f32_to_bf16_u16(x: float) -> int:
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    rounding_bias = 0x7FFF + ((bits >> 16) & 1)
    return ((bits + rounding_bias) >> 16) & 0xFFFF


def bf16_u16_to_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u << 16))[0]


def make_bf16_vec(rng: random.Random, n: int, mean: float, std: float):
    raw_u16 = [f32_to_bf16_u16(rng.gauss(mean, std)) for _ in range(n)]
    data = struct.pack(f"<{n}H", *raw_u16)
    vals = [bf16_u16_to_f32(u) for u in raw_u16]
    return data, vals


def make_bf16_mat(rng: random.Random, rows: int, cols: int, std: float):
    raw_u16 = []
    mat = []
    for _ in range(rows):
        row_u16 = [f32_to_bf16_u16(rng.gauss(0.0, std)) for _ in range(cols)]
        raw_u16.extend(row_u16)
        mat.append([bf16_u16_to_f32(u) for u in row_u16])
    data = struct.pack(f"<{rows * cols}H", *raw_u16)
    return data, mat


def make_qscale_f32(mat: list[list[float]], block_in: int):
    rows = len(mat)
    cols = len(mat[0])
    assert cols % block_in == 0
    scales = []
    for r in range(rows):
        for g in range(0, cols, block_in):
            amax = max(abs(v) for v in mat[r][g : g + block_in])
            raw_s = max(amax / 448.0, 2.0 ** -126)
            bits = struct.unpack("<I", struct.pack("<f", raw_s))[0]
            exp = ((bits + 0x007FFFFF) & 0x7F800000) >> 23
            exp = max(1, min(254, exp))
            scales.append(struct.unpack("<f", struct.pack("<I", exp << 23))[0])
    data = struct.pack(f"<{len(scales)}f", *scales)
    return data, [rows, cols // block_in]


def quantize_fp4_nibble(v: float) -> int:
    best_code = 0
    best_err = float("inf")
    for code, val in enumerate(FP4_E2M1):
        err = abs(val - v)
        if err < best_err:
            best_err = err
            best_code = code
    return best_code


def make_mxfp4_mat(rng: random.Random, rows: int, cols: int, std: float):
    assert cols % 32 == 0
    codes_bytes = bytearray()
    scale_bytes = bytearray()
    decoded = []
    for _ in range(rows):
        raw_row = [rng.gauss(0.0, std) for _ in range(cols)]
        dec_row = []
        for g in range(0, cols, 32):
            blk = raw_row[g : g + 32]
            amax = max(abs(v) for v in blk)
            raw_s = max(amax / 6.0, 2.0 ** -126)
            bits = struct.unpack("<I", struct.pack("<f", raw_s))[0]
            exp = ((bits + 0x007FFFFF) & 0x7F800000) >> 23
            exp = max(1, min(254, exp))
            scale_bytes.append(exp)
            scale = 2.0 ** (exp - 127)
            for j in range(0, 32, 2):
                c0 = quantize_fp4_nibble(blk[j] / scale)
                c1 = quantize_fp4_nibble(blk[j + 1] / scale)
                codes_bytes.append((c0 & 0xF) | ((c1 & 0xF) << 4))
                dec_row.append(FP4_E2M1[c0] * scale)
                dec_row.append(FP4_E2M1[c1] * scale)
        decoded.append(dec_row)
    return bytes(codes_bytes), bytes(scale_bytes), decoded


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def silu(x: float) -> float:
    return x * sigmoid(x)


def softplus(x: float) -> float:
    return x if x > 20.0 else math.log1p(math.exp(x))


def matvec(mat: list[list[float]], x: list[float]) -> list[float]:
    return [sum(w * xv for w, xv in zip(row, x)) for row in mat]


def rmsnorm(x: list[float], w: list[float], eps: float) -> list[float]:
    ms = sum(v * v for v in x) / len(x)
    scale = 1.0 / math.sqrt(ms + eps)
    return [v * scale * wi for v, wi in zip(x, w)]


def layernorm(x: list[float], w: list[float], b: list[float], eps: float) -> list[float]:
    mean = sum(x) / len(x)
    var = sum((v - mean) ** 2 for v in x) / len(x)
    inv = 1.0 / math.sqrt(var + eps)
    return [(v - mean) * inv * wi + bi for v, wi, bi in zip(x, w, b)]


def clamped_relu2(x: list[float], scale: float) -> list[float]:
    out = []
    for v in x:
        c = scale * math.tanh(v / scale)
        r = c if c > 0.0 else 0.0
        out.append(r * r)
    return out


def wide_read_norm(streams: list[list[float]], read_logit: list[float], norm_w: list[float]) -> list[float]:
    factors = [sigmoid(l) for l in read_logit]
    mixed = [0.0] * DIM
    for f, st in zip(factors, streams):
        for i in range(DIM):
            mixed[i] += f * st[i]
    return rmsnorm(mixed, norm_w, NORM_EPS)


def wide_write(streams: list[list[float]], update: list[float], write_logit: list[float], ret_logit: list[float]):
    for s in range(NUM_RESIDUALS):
        w = 2.0 * sigmoid(write_logit[s])
        r = 1.0 - MAX_FORGET * sigmoid(-ret_logit[s])
        streams[s] = [streams[s][i] * r + update[i] * w for i in range(DIM)]


def conv_step(hist: list[list[float]], x: list[float], weight: list[list[float]]) -> list[float]:
    k = len(weight[0])
    out = []
    for c in range(len(x)):
        s = weight[c][k - 1] * x[c]
        for j in range(k - 1):
            s += weight[c][j] * hist[c][j]
        out.append(silu(s))
        hist[c] = hist[c][1:] + [x[c]]
    return out


def l2norm(v: list[float], scale: float) -> list[float]:
    inv = scale / math.sqrt(sum(x * x for x in v) + 1e-6)
    return [x * inv for x in v]


def build_tekken_json() -> dict:
    specials = [
        (0, "<unk>", True),
        (1, "<s>", True),
        (2, "</s>", True),
        (3, "[INST]", True),
        (4, "[/INST]", True),
        (5, "[AVAILABLE_TOOLS]", True),
        (6, "[/AVAILABLE_TOOLS]", True),
        (7, "[TOOL_RESULTS]", True),
        (8, "[/TOOL_RESULTS]", True),
        (9, "[TOOL_CALLS]", True),
        (10, "[IMG]", True),
        (11, "<pad>", True),
        (12, "[IMG_BREAK]", True),
        (13, "[IMG_END]", True),
        (14, "[PREFIX]", True),
        (15, "[MIDDLE]", True),
        (16, "[SUFFIX]", True),
        (17, "[SYSTEM_PROMPT]", True),
        (18, "[/SYSTEM_PROMPT]", True),
        (19, "[TOOL_CONTENT]", True),
    ]
    for i in range(20, 32):
        specials.append((i, f"<SPECIAL_{i}>", True))
    specials.extend([
        (32, "[ARGS]", True),
        (33, "[CALL_ID]", True),
        (34, "[THINK]", False),
        (35, "[/THINK]", False),
        (36, "[MODEL_SETTINGS]", True),
        (37, "[/MODEL_SETTINGS]", True),
        (38, "<SPECIAL_38>", True),
        (39, "<SPECIAL_39>", True),
    ])
    vocab = [
        {
            "rank": b,
            "token_bytes": base64.b64encode(bytes([b])).decode("ascii"),
            "token_str": chr(b) if 32 <= b < 127 else None,
        }
        for b in range(256)
    ]
    return {
        "config": {
            "pattern": TEKKEN_PATTERN,
            "num_vocab_tokens": VOCAB_SIZE,
            "default_vocab_size": VOCAB_SIZE,
            "default_num_special_tokens": NUM_SPECIAL,
            "version": "v15",
        },
        "vocab": vocab,
        "special_tokens": [{"rank": r, "token_str": s, "is_control": c} for r, s, c in specials],
        "model_settings_builder": {
            "reasoning_effort": {
                "type": "enum",
                "accepts_none": True,
                "default": "high",
                "values": ["low", "high", "max"],
            },
            "json_schema": {"type": "json_schema", "accepts_none": False, "default": None},
        },
    }


def build_params_json() -> dict:
    return {
        "dim": DIM,
        "n_layers": N_LAYERS,
        "head_dim": HEAD_DIM,
        "hidden_dim": HIDDEN_DIM,
        "n_heads": N_HEADS,
        "n_kv_heads": N_KV_HEADS,
        "rope_theta": 10000.0,
        "norm_eps": NORM_EPS,
        "vocab_size": VOCAB_SIZE,
        "tied_embeddings": False,
        "max_position_embeddings": MAX_POS,
        "ragged_attention": None,
        "nope": "nope",
        "softmax_tanh_gating": None,
        "llama_4_scaling": None,
        "q_lora_rank": None,
        "qk_rope_head_dim": None,
        "qk_nope_head_dim": None,
        "kv_lora_rank": None,
        "v_head_dim": None,
        "ssmax_scaling": False,
        "lerope": False,
        "dsa": {
            "topk": DSA_TOPK,
            "n_heads": DSA_N_HEADS,
            "head_dim": DSA_HEAD_DIM,
            "rope_head_dim": 0,
            "match_nope": True,
            "ssmax_scaling": False,
            "norm_eps": DSA_NORM_EPS,
            "sharing": DSA_SHARING,
            "fp8_indexer": False,
            "fp8_kv_cache": False,
        },
        "yarn": None,
        "kv_sharing": None,
        "moe": {
            "expert_parallel": 1,
            "expert_model_parallel": 1,
            "route_every_n": 1,
            "first_k_dense_replace": 0,
            "num_experts": NUM_EXPERTS,
            "num_experts_per_tok": TOP_K_EXPERTS,
            "num_expert_groups": 1,
            "num_expert_groups_per_tok": 1,
            "routed_scale": ROUTED_SCALE,
            "expert_hidden_dim": EXPERT_HIDDEN,
            "num_shared_experts": 1,
            "expert_latent_dim": EXPERT_LATENT,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "experts_fake_quant": "mxfp4",
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": True,
            "router_bias_space": "score",
        },
        "hybrid_layer_pattern": PATTERN,
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": CLAMP_SCALE,
        "unemb_logits_in_fp32": True,
        "gdp": {
            "n_qk_heads": GDP_QK_HEADS,
            "n_v_heads": GDP_V_HEADS,
            "qk_head_dim": GDP_QK_DIM,
            "v_head_dim": GDP_V_DIM,
            "conv_kernel_size": GDP_CONV,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": None},
            "num_householder": GDP_HOUSEHOLDER,
        },
        "residual": {
            "residual_discount": None,
            "wide_residual": {
                "num_residuals": NUM_RESIDUALS,
                "wide_embedding": False,
                "write_init_scale": 0.01,
                "retention": {"init": 0.999, "max_forget": MAX_FORGET},
            },
        },
        "quantization": {
            "qscheme_act": "BLOCK",
            "qformat_weight": "fp8_e4m3",
            "qdynamic_act": True,
            "qscheme_weight": "BLOCK",
            "use_ue8m0_for_qscales": True,
            "block_size_out": 1,
            "block_size_in": BLOCK_SIZE_IN,
            "quantize_kv_a": False,
            "qformat_act": "fp8_e4m3",
            "quantize_attn_projections": True,
            "quantize_indexer_q_projection": True,
        },
        "converted": {"PackMxfp4RoutedExperts": True},
        "mtp": {
            "n_layers": 1,
            "depth": 3,
            "ragged_attention": None,
            "target_activation_layers": "-1",
            "norm_strategy": "megatron",
            "dspark": None,
            "is_moe": True,
            "nope": "nope",
            "shortcut_moe": True,
            "dsa": {
                "topk": DSA_TOPK,
                "n_heads": DSA_N_HEADS,
                "head_dim": DSA_HEAD_DIM,
                "rope_head_dim": 0,
                "match_nope": True,
                "ssmax_scaling": False,
                "norm_eps": DSA_NORM_EPS,
                "sharing": None,
                "fp8_indexer": False,
                "fp8_kv_cache": False,
            },
        },
        "vision_encoder": {
            "image_token_id": 10,
            "image_break_token_id": 12,
            "image_end_token_id": 13,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "mm_projector_id": "patch_merge",
            "spatial_merge_size": 2,
            "hidden_size": 16,
            "num_channels": 3,
            "image_size": 32,
            "max_image_size": 32,
            "patch_size": 4,
            "rope_theta": 10000.0,
            "add_pre_mm_projector_layer_norm": True,
            "adapter_bias": False,
            "projector_gelu_tanh_approximate": True,
        },
    }


def write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]):
    header = {}
    blob = bytearray()
    for name in sorted(tensors):
        dtype, shape, raw = tensors[name]
        start = len(blob)
        blob.extend(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, len(blob)]}
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        fh.write(blob)


def generate(out_root: Path):
    out_dir = out_root / "tiny-nemochonk"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    tensors: dict[str, tuple[str, list[int], bytes]] = {}
    w: dict[str, object] = {}

    def add_bf16_vec(name: str, n: int, mean: float = 1.0, std: float = 0.08):
        raw, vals = make_bf16_vec(rng, n, mean, std)
        tensors[name] = ("BF16", [n], raw)
        w[name] = vals

    def add_f32_vec(name: str, n: int, std: float = 0.2):
        vals = [struct.unpack("<f", struct.pack("<f", rng.gauss(0.0, std)))[0] for _ in range(n)]
        tensors[name] = ("F32", [n], struct.pack(f"<{n}f", *vals))
        w[name] = vals

    def add_bf16_mat(name: str, rows: int, cols: int, std: float = 0.08):
        raw, mat = make_bf16_mat(rng, rows, cols, std)
        tensors[name] = ("BF16", [rows, cols], raw)
        w[name] = mat

    def add_qlinear(prefix: str, rows: int, cols: int, std: float = 0.08):
        raw, mat = make_bf16_mat(rng, rows, cols, std)
        tensors[f"{prefix}.weight"] = ("BF16", [rows, cols], raw)
        w[f"{prefix}.weight"] = mat
        qraw, qshape = make_qscale_f32(mat, BLOCK_SIZE_IN)
        tensors[f"{prefix}.qscale_weight"] = ("F32", qshape, qraw)

    def add_wide_conn(prefix: str):
        add_bf16_vec(f"{prefix}.reader.read_logit", NUM_RESIDUALS, mean=0.0, std=0.6)
        add_bf16_vec(f"{prefix}.writer.write_logit", NUM_RESIDUALS, mean=-0.5, std=0.6)
        add_bf16_vec(f"{prefix}.writer.discount.retention_logit", NUM_RESIDUALS, mean=1.5, std=0.6)

    def add_gdp(p: str):
        add_bf16_vec(f"{p}.attention_norm.weight", DIM)
        add_wide_conn(f"{p}.attention_connection")
        add_bf16_mat(f"{p}.attention.wq.weight", GDP_Q_DIM, DIM)
        add_bf16_mat(f"{p}.attention.wk.weight", GDP_K_DIM, DIM)
        add_bf16_mat(f"{p}.attention.wv.weight", GDP_V_DIM_TOTAL, DIM)
        add_bf16_mat(f"{p}.attention.wo.weight", DIM, GDP_O_DIM)
        add_bf16_mat(f"{p}.attention.wo_gate.weight", GDP_O_DIM, DIM)
        add_bf16_vec(f"{p}.attention.o_norm.weight", GDP_O_DIM)
        add_bf16_mat(f"{p}.attention.q_conv1d.weight", GDP_Q_DIM, GDP_CONV, std=0.25)
        add_bf16_mat(f"{p}.attention.k_conv1d.weight", GDP_K_DIM, GDP_CONV, std=0.25)
        add_bf16_mat(f"{p}.attention.v_conv1d.weight", GDP_V_DIM_TOTAL, GDP_CONV, std=0.25)
        add_bf16_mat(f"{p}.attention.w_beta.weight", GDP_BETA_DIM, DIM)
        add_bf16_mat(f"{p}.attention.w_decay.weight", GDP_V_HEADS, DIM)
        add_bf16_vec(f"{p}.attention.decay.A_log", GDP_V_HEADS, mean=0.0, std=0.5)
        add_bf16_vec(f"{p}.attention.decay.dt_bias", GDP_V_HEADS, mean=-1.0, std=0.5)

    def add_dsa(p: str):
        add_bf16_vec(f"{p}.attention_norm.weight", DIM)
        add_wide_conn(f"{p}.attention_connection")
        add_qlinear(f"{p}.attention.wq", Q_DIM, DIM)
        add_qlinear(f"{p}.attention.wk", KV_DIM, DIM)
        add_qlinear(f"{p}.attention.wv", KV_DIM, DIM)
        add_qlinear(f"{p}.attention.wo", DIM, Q_DIM)
        add_bf16_vec(f"{p}.attention.indexer.q_input_norm.weight", DIM)
        add_bf16_vec(f"{p}.attention.indexer.q_input_norm.bias", DIM, mean=0.0, std=0.05)
        add_bf16_vec(f"{p}.attention.indexer.k_norm.weight", DSA_HEAD_DIM)
        add_bf16_vec(f"{p}.attention.indexer.k_norm.bias", DSA_HEAD_DIM, mean=0.0, std=0.05)
        add_qlinear(f"{p}.attention.indexer.wq_b", DSA_N_HEADS * DSA_HEAD_DIM, DIM)
        add_bf16_mat(f"{p}.attention.indexer.wk.weight", DSA_HEAD_DIM, DIM)
        add_bf16_mat(f"{p}.attention.indexer.weights_proj.weight", DSA_N_HEADS, DIM)

    def add_dense_ffn(p: str):
        add_bf16_vec(f"{p}.ffn_norm.weight", DIM)
        add_wide_conn(f"{p}.ffn_connection")
        add_qlinear(f"{p}.ffn.ffn.w1", HIDDEN_DIM, DIM)
        add_qlinear(f"{p}.ffn.ffn.w2", DIM, HIDDEN_DIM)

    def add_moe(p: str):
        add_bf16_vec(f"{p}.ffn_norm.weight", DIM)
        add_wide_conn(f"{p}.ffn_connection")
        add_bf16_vec(f"{p}.shortcut_moe_pre_norm.weight", DIM)
        add_bf16_vec(f"{p}.shortcut_moe_reader.read_logit", NUM_RESIDUALS, mean=0.0, std=0.6)
        add_bf16_mat(f"{p}.gate.weight", NUM_EXPERTS, DIM, std=0.2)
        add_f32_vec(f"{p}.router_biases", NUM_EXPERTS, std=0.3)
        add_bf16_mat(f"{p}.routed_expert_down_proj.weight", EXPERT_LATENT, DIM)
        add_bf16_vec(f"{p}.routed_expert_norm.weight", EXPERT_LATENT)
        add_bf16_mat(f"{p}.routed_expert_up_proj.weight", DIM, EXPERT_LATENT)
        add_qlinear(f"{p}.shared_experts.w1", EXPERT_HIDDEN, DIM)
        add_qlinear(f"{p}.shared_experts.w2", DIM, EXPERT_HIDDEN)
        for e in range(NUM_EXPERTS):
            ep = f"{p}.experts.{e}"
            c1, s1, d1 = make_mxfp4_mat(rng, EXPERT_HIDDEN, EXPERT_LATENT, 0.1)
            tensors[f"{ep}.w1.weight"] = ("U8", [EXPERT_HIDDEN, EXPERT_LATENT // 2], c1)
            tensors[f"{ep}.w1.weight_scale"] = ("U8", [EXPERT_HIDDEN, EXPERT_LATENT // 32], s1)
            w[f"{ep}.w1.weight"] = d1
            c2, s2, d2 = make_mxfp4_mat(rng, EXPERT_LATENT, EXPERT_HIDDEN, 0.1)
            tensors[f"{ep}.w2.weight"] = ("U8", [EXPERT_LATENT, EXPERT_HIDDEN // 2], c2)
            tensors[f"{ep}.w2.weight_scale"] = ("U8", [EXPERT_LATENT, EXPERT_HIDDEN // 32], s2)
            w[f"{ep}.w2.weight"] = d2

    add_bf16_mat("tok_embeddings.weight", VOCAB_SIZE, DIM, std=0.15)
    add_bf16_vec("norm.weight", DIM)
    add_bf16_mat("output.weight", VOCAB_SIZE, DIM, std=0.15)
    add_bf16_vec("wide_residual_readout.read_logit", NUM_RESIDUALS, mean=0.0, std=0.6)

    # Blocks derived from "M-M*EME": (0, GdpOnly), (1, DenseFfn), (2, GdpOnly), (3, DsaMoe), (5, GdpMoe)
    blocks = [(0, "M"), (1, "-"), (2, "M"), (3, "*E"), (5, "ME")]
    for idx, kind in blocks:
        p = f"layers.{idx}"
        if "M" in kind:
            add_gdp(p)
        if "*" in kind:
            add_dsa(p)
        if kind == "-":
            add_dense_ffn(p)
        if "E" in kind:
            add_moe(p)

    # Optional 1-layer depth-3 Shortcut-MoE MTP head (added AFTER backbone so backbone RNG is unchanged).
    def add_mtp():
        add_bf16_vec("mtp_norm_e.weight", DIM)
        add_bf16_vec("mtp_norm_h.weight", DIM)
        add_qlinear("mtp_linear", DIM, 2 * DIM)
        add_bf16_vec("mtp_norm.weight", DIM)
        p = "mtp_layers.0"
        add_bf16_vec(f"{p}.attention_norm.weight", DIM)
        add_qlinear(f"{p}.attention.wq", Q_DIM, DIM)
        add_qlinear(f"{p}.attention.wk", KV_DIM, DIM)
        add_qlinear(f"{p}.attention.wv", KV_DIM, DIM)
        add_qlinear(f"{p}.attention.wo", DIM, Q_DIM)
        add_bf16_vec(f"{p}.attention.indexer.q_input_norm.weight", DIM)
        add_bf16_vec(f"{p}.attention.indexer.q_input_norm.bias", DIM, mean=0.0, std=0.05)
        add_bf16_vec(f"{p}.attention.indexer.k_norm.weight", DSA_HEAD_DIM)
        add_bf16_vec(f"{p}.attention.indexer.k_norm.bias", DSA_HEAD_DIM, mean=0.0, std=0.05)
        add_qlinear(f"{p}.attention.indexer.wq_b", DSA_N_HEADS * DSA_HEAD_DIM, DIM)
        add_bf16_mat(f"{p}.attention.indexer.wk.weight", DSA_HEAD_DIM, DIM)
        add_bf16_mat(f"{p}.attention.indexer.weights_proj.weight", DSA_N_HEADS, DIM)
        add_bf16_vec(f"{p}.ffn_norm.weight", DIM)
        add_bf16_vec(f"{p}.shortcut_moe_pre_norm.weight", DIM)
        add_bf16_mat(f"{p}.gate.weight", NUM_EXPERTS, DIM, std=0.2)
        add_f32_vec(f"{p}.router_biases", NUM_EXPERTS, std=0.3)
        add_bf16_mat(f"{p}.routed_expert_down_proj.weight", EXPERT_LATENT, DIM)
        add_bf16_vec(f"{p}.routed_expert_norm.weight", EXPERT_LATENT)
        add_bf16_mat(f"{p}.routed_expert_up_proj.weight", DIM, EXPERT_LATENT)
        add_qlinear(f"{p}.shared_experts.w1", EXPERT_HIDDEN, DIM)
        add_qlinear(f"{p}.shared_experts.w2", DIM, EXPERT_HIDDEN)
        for e in range(NUM_EXPERTS):
            ep = f"{p}.experts.{e}"
            c1, s1, d1 = make_mxfp4_mat(rng, EXPERT_HIDDEN, EXPERT_LATENT, 0.1)
            tensors[f"{ep}.w1.weight"] = ("U8", [EXPERT_HIDDEN, EXPERT_LATENT // 2], c1)
            tensors[f"{ep}.w1.weight_scale"] = ("U8", [EXPERT_HIDDEN, EXPERT_LATENT // 32], s1)
            w[f"{ep}.w1.weight"] = d1
            c2, s2, d2 = make_mxfp4_mat(rng, EXPERT_LATENT, EXPERT_HIDDEN, 0.1)
            tensors[f"{ep}.w2.weight"] = ("U8", [EXPERT_LATENT, EXPERT_HIDDEN // 2], c2)
            tensors[f"{ep}.w2.weight_scale"] = ("U8", [EXPERT_LATENT, EXPERT_HIDDEN // 32], s2)
            w[f"{ep}.w2.weight"] = d2

    add_mtp()

    # Optional 2-layer Pixtral vision encoder + patch_merger + vision_language_adapter
    # (added AFTER MTP so backbone and MTP RNG streams stay bit-for-bit unchanged).
    VIS_LAYERS = 2
    VIS_DIM = 16
    VIS_HEADS = 2
    VIS_HEAD_DIM = VIS_DIM // VIS_HEADS
    VIS_INTER = 32
    VIS_PATCH = 4
    VIS_MERGE = 2
    VIS_CH = 3
    VIS_PATCH_FLAT = VIS_CH * VIS_PATCH * VIS_PATCH
    VIS_MERGED_DIM = VIS_DIM * VIS_MERGE * VIS_MERGE

    def add_vision():
        raw, mat = make_bf16_mat(rng, VIS_DIM, VIS_PATCH_FLAT, 0.12)
        tensors["vision_encoder.patch_conv.weight"] = ("BF16", [VIS_DIM, VIS_CH, VIS_PATCH, VIS_PATCH], raw)
        w["vision_encoder.patch_conv.weight"] = mat
        add_bf16_vec("vision_encoder.ln_pre.weight", VIS_DIM)
        for l in range(VIS_LAYERS):
            p = f"vision_encoder.transformer.layers.{l}"
            add_bf16_vec(f"{p}.attention_norm.weight", VIS_DIM)
            add_bf16_mat(f"{p}.attention.wq.weight", VIS_DIM, VIS_DIM)
            add_bf16_mat(f"{p}.attention.wk.weight", VIS_DIM, VIS_DIM)
            add_bf16_mat(f"{p}.attention.wv.weight", VIS_DIM, VIS_DIM)
            add_bf16_mat(f"{p}.attention.wo.weight", VIS_DIM, VIS_DIM)
            add_bf16_vec(f"{p}.ffn_norm.weight", VIS_DIM)
            add_bf16_mat(f"{p}.feed_forward.w1.weight", VIS_INTER, VIS_DIM)
            add_bf16_mat(f"{p}.feed_forward.w2.weight", VIS_DIM, VIS_INTER)
            add_bf16_mat(f"{p}.feed_forward.w3.weight", VIS_INTER, VIS_DIM)
        add_bf16_vec("pre_mm_projector_norm.weight", VIS_DIM)
        add_bf16_mat("patch_merger.merging_layer.weight", VIS_DIM, VIS_MERGED_DIM)
        add_bf16_mat("vision_language_adapter.w_in.weight", DIM, VIS_DIM)
        add_bf16_mat("vision_language_adapter.w_out.weight", DIM, DIM)

    add_vision()

    # Run independent reference forward pass.
    gdp_states = {
        idx: {
            "q_hist": [[0.0] * (GDP_CONV - 1) for _ in range(GDP_Q_DIM)],
            "k_hist": [[0.0] * (GDP_CONV - 1) for _ in range(GDP_K_DIM)],
            "v_hist": [[0.0] * (GDP_CONV - 1) for _ in range(GDP_V_DIM_TOTAL)],
            "S": [[[0.0] * GDP_QK_DIM for _ in range(GDP_V_DIM)] for _ in range(GDP_V_HEADS)],
        }
        for idx, kind in blocks
        if "M" in kind
    }
    dsa_caches = {idx: {"k": [], "v": [], "idx_k": []} for idx, kind in blocks if "*" in kind}

    def forward_embed(emb: list[float]) -> tuple[list[float], list[float]]:
        streams = [list(emb) for _ in range(NUM_RESIDUALS)]
        for idx, kind in blocks:
            p = f"layers.{idx}"
            shortcut_in = None
            if "E" in kind:
                shortcut_in = wide_read_norm(
                    streams, w[f"{p}.shortcut_moe_reader.read_logit"], w[f"{p}.shortcut_moe_pre_norm.weight"]
                )
            if "M" in kind:
                attn_in = wide_read_norm(
                    streams, w[f"{p}.attention_connection.reader.read_logit"], w[f"{p}.attention_norm.weight"]
                )
                st = gdp_states[idx]
                q = conv_step(st["q_hist"], matvec(w[f"{p}.attention.wq.weight"], attn_in), w[f"{p}.attention.q_conv1d.weight"])
                k = conv_step(st["k_hist"], matvec(w[f"{p}.attention.wk.weight"], attn_in), w[f"{p}.attention.k_conv1d.weight"])
                v = conv_step(st["v_hist"], matvec(w[f"{p}.attention.wv.weight"], attn_in), w[f"{p}.attention.v_conv1d.weight"])
                gate = matvec(w[f"{p}.attention.wo_gate.weight"], attn_in)
                decay_raw = matvec(w[f"{p}.attention.w_decay.weight"], attn_in)
                beta_raw = matvec(w[f"{p}.attention.w_beta.weight"], attn_in)
                a_log = w[f"{p}.attention.decay.A_log"]
                dt_bias = w[f"{p}.attention.decay.dt_bias"]
                ratio = GDP_V_HEADS // GDP_QK_HEADS
                core_out = []
                for hv in range(GDP_V_HEADS):
                    hk = hv // ratio
                    decay = math.exp(-math.exp(a_log[hv]) * softplus(decay_raw[hv] + dt_bias[hv]))
                    S = st["S"][hv]
                    for dv in range(GDP_V_DIM):
                        for dk in range(GDP_QK_DIM):
                            S[dv][dk] *= decay
                    for u in range(GDP_HOUSEHOLDER):
                        k_off = (hk * GDP_HOUSEHOLDER + u) * GDP_QK_DIM
                        v_off = (hv * GDP_HOUSEHOLDER + u) * GDP_V_DIM
                        beta = sigmoid(beta_raw[hv * GDP_HOUSEHOLDER + u])
                        k_hat = l2norm(k[k_off : k_off + GDP_QK_DIM], 1.0)
                        for dv in range(GDP_V_DIM):
                            v_pred = sum(S[dv][dk] * k_hat[dk] for dk in range(GDP_QK_DIM))
                            delta = beta * (v[v_off + dv] - v_pred)
                            for dk in range(GDP_QK_DIM):
                                S[dv][dk] += delta * k_hat[dk]
                    q_off = hk * GDP_QK_DIM
                    q_hat = l2norm(q[q_off : q_off + GDP_QK_DIM], 1.0 / math.sqrt(GDP_QK_DIM))
                    for dv in range(GDP_V_DIM):
                        core_out.append(sum(S[dv][dk] * q_hat[dk] for dk in range(GDP_QK_DIM)))
                o_norm_w = w[f"{p}.attention.o_norm.weight"]
                normed = []
                for hv in range(GDP_V_HEADS):
                    s0, s1 = hv * GDP_V_DIM, (hv + 1) * GDP_V_DIM
                    gated = [core_out[j] * silu(gate[j]) for j in range(s0, s1)]
                    normed.extend(rmsnorm(gated, o_norm_w[s0:s1], NORM_EPS))
                attn_out = matvec(w[f"{p}.attention.wo.weight"], normed)
                wide_write(
                    streams,
                    attn_out,
                    w[f"{p}.attention_connection.writer.write_logit"],
                    w[f"{p}.attention_connection.writer.discount.retention_logit"],
                )
            elif "*" in kind:
                attn_in = wide_read_norm(
                    streams, w[f"{p}.attention_connection.reader.read_logit"], w[f"{p}.attention_norm.weight"]
                )
                q = matvec(w[f"{p}.attention.wq.weight"], attn_in)
                k = matvec(w[f"{p}.attention.wk.weight"], attn_in)
                v = matvec(w[f"{p}.attention.wv.weight"], attn_in)
                q_in_ln = layernorm(
                    attn_in,
                    w[f"{p}.attention.indexer.q_input_norm.weight"],
                    w[f"{p}.attention.indexer.q_input_norm.bias"],
                    DSA_NORM_EPS,
                )
                idx_q = matvec(w[f"{p}.attention.indexer.wq_b.weight"], q_in_ln)
                idx_k = layernorm(
                    matvec(w[f"{p}.attention.indexer.wk.weight"], attn_in),
                    w[f"{p}.attention.indexer.k_norm.weight"],
                    w[f"{p}.attention.indexer.k_norm.bias"],
                    DSA_NORM_EPS,
                )
                w_scale = (DSA_HEAD_DIM ** -0.5) * (DSA_N_HEADS ** -0.5)
                idx_w = [val * w_scale for val in matvec(w[f"{p}.attention.indexer.weights_proj.weight"], attn_in)]
                cache = dsa_caches[idx]
                cache["k"].append(k)
                cache["v"].append(v)
                cache["idx_k"].append(idx_k)
                seq_len = len(cache["k"])
                if seq_len <= DSA_TOPK:
                    selected = list(range(seq_len))
                else:
                    scored = []
                    for t in range(seq_len):
                        kt = cache["idx_k"][t]
                        sc = 0.0
                        for h in range(DSA_N_HEADS):
                            qh = idx_q[h * DSA_HEAD_DIM : (h + 1) * DSA_HEAD_DIM]
                            dot = sum(a * b for a, b in zip(qh, kt))
                            if dot > 0.0:
                                sc += idx_w[h] * dot
                        scored.append((-sc, t))
                    scored.sort()
                    selected = sorted(t for _, t in scored[:DSA_TOPK])
                scale = HEAD_DIM ** -0.5
                ctx = []
                for hq in range(N_HEADS):
                    qh = q[hq * HEAD_DIM : (hq + 1) * HEAD_DIM]
                    raw_s = [sum(a * b for a, b in zip(qh, cache["k"][t])) * scale for t in selected]
                    m = max(raw_s)
                    exps = [math.exp(s - m) for s in raw_s]
                    inv_sum = 1.0 / sum(exps)
                    oh = [0.0] * HEAD_DIM
                    for e_val, t in zip(exps, selected):
                        prob = e_val * inv_sum
                        vt = cache["v"][t]
                        for j in range(HEAD_DIM):
                            oh[j] += prob * vt[j]
                    ctx.extend(oh)
                attn_out = matvec(w[f"{p}.attention.wo.weight"], ctx)
                wide_write(
                    streams,
                    attn_out,
                    w[f"{p}.attention_connection.writer.write_logit"],
                    w[f"{p}.attention_connection.writer.discount.retention_logit"],
                )

            if kind == "-":
                ffn_in = wide_read_norm(
                    streams, w[f"{p}.ffn_connection.reader.read_logit"], w[f"{p}.ffn_norm.weight"]
                )
                mid = clamped_relu2(matvec(w[f"{p}.ffn.ffn.w1.weight"], ffn_in), CLAMP_SCALE)
                ffn_out = matvec(w[f"{p}.ffn.ffn.w2.weight"], mid)
                wide_write(
                    streams,
                    ffn_out,
                    w[f"{p}.ffn_connection.writer.write_logit"],
                    w[f"{p}.ffn_connection.writer.discount.retention_logit"],
                )
            elif "E" in kind:
                ffn_in = wide_read_norm(
                    streams, w[f"{p}.ffn_connection.reader.read_logit"], w[f"{p}.ffn_norm.weight"]
                )
                shared_mid = clamped_relu2(matvec(w[f"{p}.shared_experts.w1.weight"], ffn_in), CLAMP_SCALE)
                shared_out = matvec(w[f"{p}.shared_experts.w2.weight"], shared_mid)

                assert shortcut_in is not None
                r_logits = matvec(w[f"{p}.gate.weight"], shortcut_in)
                r_bias = w[f"{p}.router_biases"]
                keys = [(-(sigmoid(l) + b), e) for e, (l, b) in enumerate(zip(r_logits, r_bias))]
                keys.sort()
                chosen = [e for _, e in keys[:TOP_K_EXPERTS]]
                raw_w = [sigmoid(r_logits[e]) for e in chosen]
                norm_scale = ROUTED_SCALE / sum(raw_w)
                weights_k = [rw * norm_scale for rw in raw_w]

                latent = matvec(w[f"{p}.routed_expert_down_proj.weight"], shortcut_in)
                routed_latent = [0.0] * EXPERT_LATENT
                for e, wk in zip(chosen, weights_k):
                    emid = clamped_relu2(matvec(w[f"{p}.experts.{e}.w1.weight"], latent), CLAMP_SCALE)
                    eout = matvec(w[f"{p}.experts.{e}.w2.weight"], emid)
                    for j in range(EXPERT_LATENT):
                        routed_latent[j] += wk * eout[j]
                routed_latent = rmsnorm(routed_latent, w[f"{p}.routed_expert_norm.weight"], NORM_EPS)
                routed_out = matvec(w[f"{p}.routed_expert_up_proj.weight"], routed_latent)
                combined = [a + b for a, b in zip(shared_out, routed_out)]
                wide_write(
                    streams,
                    combined,
                    w[f"{p}.ffn_connection.writer.write_logit"],
                    w[f"{p}.ffn_connection.writer.discount.retention_logit"],
                )

        final_h = wide_read_norm(streams, w["wide_residual_readout.read_logit"], w["norm.weight"])
        return final_h, matvec(w["output.weight"], final_h)

    def forward_token(token_id: int) -> tuple[list[float], list[float]]:
        return forward_embed(w["tok_embeddings.weight"][token_id])

    def gelu_tanh(x: float) -> float:
        return 0.5 * x * (1.0 + math.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)))

    def forward_vision(patches: list[list[float]], grid_h: int, grid_w: int) -> list[list[float]]:
        n_tok = grid_h * grid_w
        assert len(patches) == n_tok
        x = [rmsnorm(matvec(w["vision_encoder.patch_conv.weight"], p), w["vision_encoder.ln_pre.weight"], 1e-5) for p in patches]

        # 2D RoPE frequencies: freqs = 1 / theta^(arange(0, head_dim, 2) / head_dim)
        # freqs_h uses freqs[::2], freqs_w uses freqs[1::2], concatenated [freqs_h, freqs_w].
        freqs = [1.0 / (10000.0 ** (2.0 * i / VIS_HEAD_DIM)) for i in range(VIS_HEAD_DIM // 2)]
        freqs_h_base = freqs[0::2]
        freqs_w_base = freqs[1::2]
        cos_sin = []
        for py in range(grid_h):
            for px in range(grid_w):
                angles = [py * f for f in freqs_h_base] + [px * f for f in freqs_w_base]
                cos_sin.append([(math.cos(a), math.sin(a)) for a in angles])

        def apply_rope(vec_list: list[list[float]]) -> list[list[float]]:
            out_list = []
            for t in range(n_tok):
                v = list(vec_list[t])
                cs = cos_sin[t]
                for h_i in range(VIS_HEADS):
                    base = h_i * VIS_HEAD_DIM
                    for k_i, (c, s) in enumerate(cs):
                        re = v[base + 2 * k_i]
                        im = v[base + 2 * k_i + 1]
                        v[base + 2 * k_i] = re * c - im * s
                        v[base + 2 * k_i + 1] = re * s + im * c
                out_list.append(v)
            return out_list

        scale = VIS_HEAD_DIM ** -0.5
        for l in range(VIS_LAYERS):
            p = f"vision_encoder.transformer.layers.{l}"
            normed = [rmsnorm(t, w[f"{p}.attention_norm.weight"], 1e-5) for t in x]
            qs = apply_rope([matvec(w[f"{p}.attention.wq.weight"], t) for t in normed])
            ks = apply_rope([matvec(w[f"{p}.attention.wk.weight"], t) for t in normed])
            vs = [matvec(w[f"{p}.attention.wv.weight"], t) for t in normed]
            attn_outs = []
            for tq in range(n_tok):
                ctx = []
                for h_i in range(VIS_HEADS):
                    qh = qs[tq][h_i * VIS_HEAD_DIM : (h_i + 1) * VIS_HEAD_DIM]
                    scores = [
                        sum(a * b for a, b in zip(qh, ks[tk][h_i * VIS_HEAD_DIM : (h_i + 1) * VIS_HEAD_DIM])) * scale
                        for tk in range(n_tok)
                    ]
                    m = max(scores)
                    exps = [math.exp(s - m) for s in scores]
                    inv_s = 1.0 / sum(exps)
                    oh = [0.0] * VIS_HEAD_DIM
                    for tk, e_v in enumerate(exps):
                        prob = e_v * inv_s
                        vh = vs[tk][h_i * VIS_HEAD_DIM : (h_i + 1) * VIS_HEAD_DIM]
                        for j in range(VIS_HEAD_DIM):
                            oh[j] += prob * vh[j]
                    ctx.extend(oh)
                attn_outs.append(matvec(w[f"{p}.attention.wo.weight"], ctx))
            h_mid = [[a + b for a, b in zip(xt, at)] for xt, at in zip(x, attn_outs)]
            ffn_in = [rmsnorm(t, w[f"{p}.ffn_norm.weight"], 1e-5) for t in h_mid]
            ffn_out = []
            for t in ffn_in:
                g = matvec(w[f"{p}.feed_forward.w1.weight"], t)
                u = matvec(w[f"{p}.feed_forward.w3.weight"], t)
                mid = [silu(gv) * uv for gv, uv in zip(g, u)]
                ffn_out.append(matvec(w[f"{p}.feed_forward.w2.weight"], mid))
            x = [[a + b for a, b in zip(ht, ft)] for ht, ft in zip(h_mid, ffn_out)]

        # pre_mm_projector_norm uses text norm_eps (MistralLarge5ForConditionalGeneration).
        x = [rmsnorm(t, w["pre_mm_projector_norm.weight"], NORM_EPS) for t in x]

        # PatchMerger: F.unfold([1, D, H, W], s, s) -> channel outer, (dy, dx) inner!
        mh, mw = grid_h // VIS_MERGE, grid_w // VIS_MERGE
        merged = []
        for by in range(mh):
            for bx in range(mw):
                vec = []
                for c in range(VIS_DIM):
                    for dy in range(VIS_MERGE):
                        for dx in range(VIS_MERGE):
                            vec.append(x[(by * VIS_MERGE + dy) * grid_w + (bx * VIS_MERGE + dx)][c])
                merged.append(matvec(w["patch_merger.merging_layer.weight"], vec))

        # VisionLanguageAdapter with tanh-approximate GELU.
        embeds = []
        for mv in merged:
            hi = [gelu_tanh(v) for v in matvec(w["vision_language_adapter.w_in.weight"], mv)]
            embeds.append(matvec(w["vision_language_adapter.w_out.weight"], hi))
        return embeds

    mtp_cache = {"k": [], "v": [], "idx_k": []}

    def forward_mtp(token_id: int, prev_h: list[float]) -> tuple[list[float], list[float]]:
        e_norm = rmsnorm(w["tok_embeddings.weight"][token_id], w["mtp_norm_e.weight"], NORM_EPS)
        h_norm = rmsnorm(prev_h, w["mtp_norm_h.weight"], NORM_EPS)
        x = matvec(w["mtp_linear.weight"], e_norm + h_norm)
        p = "mtp_layers.0"
        residual = list(x)
        attn_in = rmsnorm(x, w[f"{p}.attention_norm.weight"], NORM_EPS)
        shortcut_in = rmsnorm(residual, w[f"{p}.shortcut_moe_pre_norm.weight"], NORM_EPS)

        q = matvec(w[f"{p}.attention.wq.weight"], attn_in)
        k = matvec(w[f"{p}.attention.wk.weight"], attn_in)
        v = matvec(w[f"{p}.attention.wv.weight"], attn_in)
        q_in_ln = layernorm(
            attn_in,
            w[f"{p}.attention.indexer.q_input_norm.weight"],
            w[f"{p}.attention.indexer.q_input_norm.bias"],
            DSA_NORM_EPS,
        )
        idx_q = matvec(w[f"{p}.attention.indexer.wq_b.weight"], q_in_ln)
        idx_k = layernorm(
            matvec(w[f"{p}.attention.indexer.wk.weight"], attn_in),
            w[f"{p}.attention.indexer.k_norm.weight"],
            w[f"{p}.attention.indexer.k_norm.bias"],
            DSA_NORM_EPS,
        )
        w_scale = (DSA_HEAD_DIM ** -0.5) * (DSA_N_HEADS ** -0.5)
        idx_w = [val * w_scale for val in matvec(w[f"{p}.attention.indexer.weights_proj.weight"], attn_in)]
        mtp_cache["k"].append(k)
        mtp_cache["v"].append(v)
        mtp_cache["idx_k"].append(idx_k)
        seq_len = len(mtp_cache["k"])
        if seq_len <= DSA_TOPK:
            selected = list(range(seq_len))
        else:
            scored = []
            for t in range(seq_len):
                kt = mtp_cache["idx_k"][t]
                sc = 0.0
                for h_i in range(DSA_N_HEADS):
                    qh = idx_q[h_i * DSA_HEAD_DIM : (h_i + 1) * DSA_HEAD_DIM]
                    dot = sum(a * b for a, b in zip(qh, kt))
                    if dot > 0.0:
                        sc += idx_w[h_i] * dot
                scored.append((-sc, t))
            scored.sort()
            selected = sorted(t for _, t in scored[:DSA_TOPK])
        scale = HEAD_DIM ** -0.5
        ctx = []
        for hq in range(N_HEADS):
            qh = q[hq * HEAD_DIM : (hq + 1) * HEAD_DIM]
            raw_s = [sum(a * b for a, b in zip(qh, mtp_cache["k"][t])) * scale for t in selected]
            m = max(raw_s)
            exps = [math.exp(s - m) for s in raw_s]
            inv_sum = 1.0 / sum(exps)
            oh = [0.0] * HEAD_DIM
            for e_val, t in zip(exps, selected):
                prob = e_val * inv_sum
                vt = mtp_cache["v"][t]
                for j in range(HEAD_DIM):
                    oh[j] += prob * vt[j]
            ctx.extend(oh)
        attn_out = matvec(w[f"{p}.attention.wo.weight"], ctx)
        residual = [a + b for a, b in zip(residual, attn_out)]

        ffn_in = rmsnorm(residual, w[f"{p}.ffn_norm.weight"], NORM_EPS)
        shared_mid = clamped_relu2(matvec(w[f"{p}.shared_experts.w1.weight"], ffn_in), CLAMP_SCALE)
        shared_out = matvec(w[f"{p}.shared_experts.w2.weight"], shared_mid)

        r_logits = matvec(w[f"{p}.gate.weight"], shortcut_in)
        r_bias = w[f"{p}.router_biases"]
        keys = [(-(sigmoid(l) + b), e) for e, (l, b) in enumerate(zip(r_logits, r_bias))]
        keys.sort()
        chosen = [e for _, e in keys[:TOP_K_EXPERTS]]
        raw_w = [sigmoid(r_logits[e]) for e in chosen]
        norm_scale = ROUTED_SCALE / sum(raw_w)
        weights_k = [rw * norm_scale for rw in raw_w]

        latent = matvec(w[f"{p}.routed_expert_down_proj.weight"], shortcut_in)
        routed_latent = [0.0] * EXPERT_LATENT
        for e, wk in zip(chosen, weights_k):
            emid = clamped_relu2(matvec(w[f"{p}.experts.{e}.w1.weight"], latent), CLAMP_SCALE)
            eout = matvec(w[f"{p}.experts.{e}.w2.weight"], emid)
            for j in range(EXPERT_LATENT):
                routed_latent[j] += wk * eout[j]
        routed_latent = rmsnorm(routed_latent, w[f"{p}.routed_expert_norm.weight"], NORM_EPS)
        routed_out = matvec(w[f"{p}.routed_expert_up_proj.weight"], routed_latent)
        residual = [r + s + u for r, s, u in zip(residual, shared_out, routed_out)]
        next_h = rmsnorm(residual, w["mtp_norm.weight"], NORM_EPS)
        return next_h, matvec(w["output.weight"], next_h)

    def record_step(logits_vec: list[float]) -> dict:
        m = max(logits_vec)
        log_z = m + math.log(sum(math.exp(x - m) for x in logits_vec))
        lps = [x - log_z for x in logits_vec]
        ranked = sorted(range(VOCAB_SIZE), key=lambda i: (-lps[i], i))
        top5 = ranked[:5]
        return {
            "token": top5[0],
            "top_ids": top5,
            "top_logprobs": [lps[i] for i in top5],
        }

    # 6-token prompt (> conv_kernel=4 and > dsa.topk=4) + 6 greedy decode steps.
    prompt = [1, 3, NUM_SPECIAL + ord("H"), NUM_SPECIAL + ord("i"), NUM_SPECIAL + ord("!"), 4]
    logits = None
    prompt_hiddens = []
    for tid in prompt:
        final_h, logits = forward_token(tid)
        prompt_hiddens.append(final_h)

    # Feed prompt pairs (prompt[t+1], target_hidden[t]) into the MTP KV cache, then draft depth=3.
    for t in range(len(prompt) - 1):
        forward_mtp(prompt[t + 1], prompt_hiddens[t])

    steps = []
    first_step = record_step(logits)
    steps.append(first_step)

    mtp_steps = []
    cur_tok = first_step["token"]
    cur_h = prompt_hiddens[-1]
    for _ in range(3):
        cur_h, mtp_logits = forward_mtp(cur_tok, cur_h)
        rec = record_step(mtp_logits)
        mtp_steps.append(rec)
        cur_tok = rec["token"]

    # Remaining 5 backbone greedy steps.
    _, logits = forward_token(first_step["token"])
    for _ in range(5):
        rec = record_step(logits)
        steps.append(rec)
        _, logits = forward_token(rec["token"])

    # Seeded 4x4 patch image -> 2x2 merged vision embeddings + multimodal forward step.
    vis_grid_h, vis_grid_w = 4, 4
    vis_patches = [
        [round(rng.gauss(0.0, 0.5), 4) for _ in range(VIS_PATCH_FLAT)]
        for _ in range(vis_grid_h * vis_grid_w)
    ]
    vis_embeds = forward_vision(vis_patches, vis_grid_h, vis_grid_w)

    # Fresh state for multimodal prompt: [BOS, [INST], IMG, IMG, IMG_BREAK, IMG, IMG, IMG_END, [/INST]]
    for st in gdp_states.values():
        for h_row in st["q_hist"]:
            for j in range(len(h_row)):
                h_row[j] = 0.0
        for h_row in st["k_hist"]:
            for j in range(len(h_row)):
                h_row[j] = 0.0
        for h_row in st["v_hist"]:
            for j in range(len(h_row)):
                h_row[j] = 0.0
        for hv in range(GDP_V_HEADS):
            for dv in range(GDP_V_DIM):
                for dk in range(GDP_QK_DIM):
                    st["S"][hv][dv][dk] = 0.0
    for c in dsa_caches.values():
        c["k"].clear()
        c["v"].clear()
        c["idx_k"].clear()

    mm_tokens = [1, 3, 10, 10, 12, 10, 10, 13, 4]
    mm_logits = None
    img_cursor = 0
    for tid in mm_tokens:
        if tid == 10:
            _, mm_logits = forward_embed(vis_embeds[img_cursor])
            img_cursor += 1
        else:
            _, mm_logits = forward_token(tid)
    assert img_cursor == len(vis_embeds)
    mm_step = record_step(mm_logits)

    (out_dir / "params.json").write_text(json.dumps(build_params_json(), indent=2) + "\n")
    (out_dir / "tekken.json").write_text(json.dumps(build_tekken_json(), indent=2) + "\n")
    write_safetensors(out_dir / "consolidated.safetensors", tensors)
    (out_dir / "golden.json").write_text(
        json.dumps(
            {
                "prompt": prompt,
                "steps": steps,
                "mtp_steps": mtp_steps,
                "vision": {
                    "grid_h": vis_grid_h,
                    "grid_w": vis_grid_w,
                    "patches": vis_patches,
                    "embeds": vis_embeds,
                    "mm_tokens": mm_tokens,
                    "mm_step": mm_step,
                },
            },
            indent=2,
        )
        + "\n"
    )
    print(f"wrote {out_dir} ({len(tensors)} tensors, {len(steps)} golden steps, {len(mtp_steps)} mtp steps, vision {vis_grid_h}x{vis_grid_w})")


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("tests/fixtures")
    generate(root)
