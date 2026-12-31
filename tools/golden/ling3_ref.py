"""Generate the tiny quantized Ling-3.3-flash fixture and its reference vectors.

Test tooling only. Nothing here is part of the engine.

Usage:
    python3 tools/golden/ling3_ref.py tests/fixtures

Writes tests/fixtures/tiny-ling3/:
  - config.json         (bailing_moe_v3_vl + bailing_hybrid, 4 layers: 3 KDA + 1 CSA,
                         1 dense + 3 MoE layers, 16x16 block-wise FP8 E4M3)
  - tokenizer.json      (Bailing byte-level BPE with chat/think/tool special tokens)
  - model.safetensors   (exact F8_E4M3 + F32 weight_scale_inv / BF16 / F32 weights)
  - golden.json         (22-token prompt exceeding CSA indexer budget + 6 greedy steps)

All math follows `modeling_bailing_moe_v3_3.py` verbatim using standard-library Python so
it reproduces identically on any machine without extra dependencies.
"""

import json
import math
import random
import struct
import sys
from pathlib import Path

SEED = 20261231

HIDDEN = 64
INTER = 96
MOE_INTER = 32
SHARED_INTER = 32
VOCAB = 272
LAYERS = 4
FIRST_K_DENSE = 1

N_HEADS = 4
HEAD_DIM = 16
KDA_DIM = N_HEADS * HEAD_DIM
CONV_K = 4
KDA_LOWER_BOUND = -5.0

Q_LORA = 32
KV_LORA = 32
QK_NOPE = 16
QK_ROPE = 8
QK_DIM = QK_NOPE + QK_ROPE
V_DIM = 16

INDEX_HEADS = 2
INDEX_DIM = 16
INDEX_RATIO = 4
INDEX_TOPK = 16
INDEX_BUDGET = INDEX_TOPK // INDEX_RATIO

N_EXPERTS = 8
TOP_K = 2
N_GROUP = 2
TOPK_GROUP = 1
ROUTED_SCALE = 2.5

FP8_BLOCK = 16
ROPE_THETA = 20000000.0
RMS_EPS = 1e-6
INDEX_NORM_EPS = 1e-6
EXPERT_LIMITS = [0.0, 0.0, 0.5, 0.5]
SHARE_LIMITS = [0.0, 0.0, 0.5, 0.5]

SPECIAL_TOKENS = [
    (256, "<|startoftext|>"),
    (257, "<|endoftext|>"),
    (258, "<|role_end|>"),
    (259, "<role>"),
    (260, "</role>"),
    (261, "<think>"),
    (262, "</think>"),
    (263, "<tool_call>"),
    (264, "</tool_call>"),
    (265, "<tool_response>"),
    (266, "</tool_response>"),
    (267, "<arg_key>"),
    (268, "</arg_key>"),
    (269, "<arg_value>"),
    (270, "</arg_value>"),
    (271, "[gMASK]"),
]
BOS_ID = 256
PAD_ID = 257
EOS_ID = 258
ROLE_OPEN_ID = 259
ROLE_END_ID = 260
THINK_START_ID = 261


def byte_to_char(b: int) -> str:
    if 0 <= b <= 32:
        return chr(256 + b)
    if 127 <= b <= 160:
        return chr(256 + 33 + (b - 127))
    if b == 173:
        return chr(256 + 67)
    return chr(b)


def f32_round(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_to_bf16_u16(x: float) -> int:
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    rounding_bias = 0x7FFF + ((bits >> 16) & 1)
    return ((bits + rounding_bias) >> 16) & 0xFFFF


def bf16_u16_to_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u << 16))[0]


def e4m3_to_f32(code: int) -> float:
    sign = -1.0 if (code & 0x80) else 1.0
    exp = (code >> 3) & 0xF
    mant = code & 0x7
    if exp == 0xF and mant == 0x7:
        return float("nan")
    if exp == 0:
        return sign * (mant / 8.0) * (2.0 ** -6)
    return sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))


_E4M3_POS = [(code, e4m3_to_f32(code)) for code in range(0, 0x7F)]


def f32_to_e4m3(val: float) -> int:
    sign = 0x80 if math.copysign(1.0, val) < 0.0 else 0
    mag = abs(val)
    if mag >= 448.0:
        return sign | 0x7E
    best_code = 0
    best_err = float("inf")
    for code, v in _E4M3_POS:
        err = abs(v - mag)
        if err < best_err:
            best_err = err
            best_code = code
    return sign | best_code


def sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def silu(x: float) -> float:
    return x * sigmoid(x)


def rmsnorm(x: list[float], w: list[float], eps: float) -> list[float]:
    mean_sq = sum(v * v for v in x) / len(x)
    inv = 1.0 / math.sqrt(mean_sq + eps)
    return [v * inv * wi for v, wi in zip(x, w)]


def layernorm(x: list[float], w: list[float], b: list[float], eps: float) -> list[float]:
    n = len(x)
    mean = sum(x) / n
    var = sum((v - mean) * (v - mean) for v in x) / n
    inv = 1.0 / math.sqrt(var + eps)
    return [(v - mean) * inv * wi + bi for v, wi, bi in zip(x, w, b)]


def matvec(mat: list[list[float]], x: list[float]) -> list[float]:
    return [sum(wi * xi for wi, xi in zip(row, x)) for row in mat]


def rope_cos_sin(pos: int, rotary_dim: int, theta: float) -> tuple[list[float], list[float]]:
    half = rotary_dim // 2
    cos, sin = [], []
    for i in range(half):
        inv_freq = 1.0 / (theta ** ((2 * i) / rotary_dim))
        ang = pos * inv_freq
        cos.append(math.cos(ang))
        sin.append(math.sin(ang))
    return cos, sin


def apply_rope_interleave(x: list[float], cos: list[float], sin: list[float]) -> list[float]:
    out = list(x)
    for i in range(len(cos)):
        even, odd = out[2 * i], out[2 * i + 1]
        c, s = cos[i], sin[i]
        out[2 * i] = even * c - odd * s
        out[2 * i + 1] = odd * c + even * s
    return out


def log_softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    z = sum(math.exp(v - m) for v in logits)
    lz = m + math.log(z)
    return [v - lz for v in logits]


def build_tokenizer() -> dict:
    vocab = {byte_to_char(b): b for b in range(256)}
    added = []
    for tid, tok in SPECIAL_TOKENS:
        vocab[tok] = tid
        added.append({
            "id": tid,
            "content": tok,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        })
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
            "use_regex": False,
        },
        "post_processor": None,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": True,
            "trim_offsets": True,
            "use_regex": True,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "vocab": vocab,
            "merges": [],
        },
    }


class TensorPacker:
    def __init__(self):
        self.entries: list[tuple[str, str, list[int], bytes]] = []

    def add_bf16(self, name: str, shape: list[int], vals: list[float]) -> list[float]:
        u16s = [f32_to_bf16_u16(v) for v in vals]
        self.entries.append((name, "BF16", shape, struct.pack(f"<{len(u16s)}H", *u16s)))
        return [bf16_u16_to_f32(u) for u in u16s]

    def add_bf16_2d(self, name: str, rows: int, cols: int, rng: random.Random, std: float) -> list[list[float]]:
        flat = self.add_bf16(name, [rows, cols], [rng.gauss(0.0, std) for _ in range(rows * cols)])
        return [flat[r * cols : (r + 1) * cols] for r in range(rows)]

    def add_f32(self, name: str, shape: list[int], vals: list[float]) -> list[float]:
        rvals = [f32_round(v) for v in vals]
        self.entries.append((name, "F32", shape, struct.pack(f"<{len(rvals)}f", *rvals)))
        return rvals

    def add_fp8_linear(
        self,
        prefix: str,
        rows: int,
        cols: int,
        rng: random.Random,
        std: float,
    ) -> list[list[float]]:
        raw = [[rng.gauss(0.0, std) for _ in range(cols)] for _ in range(rows)]
        sr = (rows + FP8_BLOCK - 1) // FP8_BLOCK
        sc = (cols + FP8_BLOCK - 1) // FP8_BLOCK
        scales = [[1.0] * sc for _ in range(sr)]
        codes = bytearray(rows * cols)
        decoded = [[0.0] * cols for _ in range(rows)]
        for br in range(sr):
            r0, r1 = br * FP8_BLOCK, min((br + 1) * FP8_BLOCK, rows)
            for bc in range(sc):
                c0, c1 = bc * FP8_BLOCK, min((bc + 1) * FP8_BLOCK, cols)
                amax = 0.0
                for r in range(r0, r1):
                    for c in range(c0, c1):
                        amax = max(amax, abs(raw[r][c]))
                scale = f32_round(max(amax / 448.0, 1e-6))
                scales[br][bc] = scale
                inv = 1.0 / scale
                for r in range(r0, r1):
                    for c in range(c0, c1):
                        code = f32_to_e4m3(raw[r][c] * inv)
                        codes[r * cols + c] = code
                        decoded[r][c] = e4m3_to_f32(code) * scale
        self.entries.append((f"{prefix}.weight", "F8_E4M3", [rows, cols], bytes(codes)))
        flat_s = [scales[br][bc] for br in range(sr) for bc in range(sc)]
        self.entries.append((f"{prefix}.weight_scale_inv", "F32", [sr, sc], struct.pack(f"<{len(flat_s)}f", *flat_s)))
        return decoded

    def write(self, path: Path):
        header = {}
        blob = bytearray()
        for name, dtype, shape, data in self.entries:
            start = len(blob)
            blob.extend(data)
            header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, len(blob)]}
        hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        with path.open("wb") as f:
            f.write(struct.pack("<Q", len(hbytes)))
            f.write(hbytes)
            f.write(blob)


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("tests/fixtures")
    out_dir = root / "tiny-ling3"
    out_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "model_type": "bailing_moe_v3_vl",
        "tie_word_embeddings": False,
        "norm_query_embeds": False,
        "quantization_config": {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "activation_scheme": "dynamic",
            "weight_block_size": [FP8_BLOCK, FP8_BLOCK],
        },
        "text_config": {
            "model_type": "bailing_hybrid",
            "num_hidden_layers": LAYERS,
            "hidden_size": HIDDEN,
            "intermediate_size": INTER,
            "vocab_size": VOCAB,
            "max_position_embeddings": 1024,
            "first_k_dense_replace": FIRST_K_DENSE,
            "eos_token_id": EOS_ID,
            "pad_token_id": PAD_ID,
            "num_attention_heads": N_HEADS,
            "num_key_value_heads": N_HEADS,
            "head_dim": HEAD_DIM,
            "q_lora_rank": Q_LORA,
            "kv_lora_rank": KV_LORA,
            "qk_nope_head_dim": QK_NOPE,
            "qk_rope_head_dim": QK_ROPE,
            "v_head_dim": V_DIM,
            "qk_head_dim": QK_DIM,
            "rotary_dim": QK_ROPE,
            "partial_rotary_factor": 0.5,
            "rope_theta": ROPE_THETA,
            "rms_norm_eps": RMS_EPS,
            "rope_interleave": True,
            "rope_scaling": None,
            "mrope_section": [1, 1, 2],
            "use_interleaved_frame_timestamp": True,
            "layer_group_size": [1, 1, 1, 0],
            "group_norm_size": 1,
            "linear_silu": True,
            "use_mla_nope": False,
            "short_conv_kernel_size": CONV_K,
            "gated_attention_proj_granularity_type": "head_wise",
            "no_kda_lora": True,
            "kda_safe_gate": True,
            "kda_lower_bound": KDA_LOWER_BOUND,
            "index_n_heads": INDEX_HEADS,
            "index_head_dim": INDEX_DIM,
            "index_topk": INDEX_TOPK,
            "index_compress_ratio": INDEX_RATIO,
            "index_weighted_pooling": True,
            "index_k_norm_type": "LayerNorm",
            "index_k_norm_eps": INDEX_NORM_EPS,
            "indexer_rope_interleave": True,
            "num_experts": N_EXPERTS,
            "num_experts_per_tok": TOP_K,
            "moe_intermediate_size": MOE_INTER,
            "moe_shared_expert_intermediate_size": SHARED_INTER,
            "num_shared_experts": 1,
            "n_group": N_GROUP,
            "topk_group": TOPK_GROUP,
            "score_function": "sigmoid",
            "scoring_func": "sigmoid",
            "topk_method": "noaux_tc",
            "moe_router_enable_expert_bias": True,
            "norm_topk_prob": True,
            "routed_scaling_factor": ROUTED_SCALE,
            "hidden_act": "silu",
            "use_qkv_bias": False,
            "use_bias": False,
            "tie_word_embeddings": False,
            "use_attention_residual": False,
            "use_power_adaptive_activation": False,
            "use_latent_moe": False,
            "num_nextn_predict_layers": 0,
            "expert_swiglu_limit_list": EXPERT_LIMITS,
            "share_expert_swiglu_limit_list": SHARE_LIMITS,
        },
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (out_dir / "tokenizer.json").write_text(json.dumps(build_tokenizer(), indent=2) + "\n")

    rng = random.Random(SEED)
    p = TensorPacker()

    embed = p.add_bf16_2d("model.word_embeddings.weight", VOCAB, HIDDEN, rng, 0.25)
    final_norm = p.add_bf16("model.norm.weight", [HIDDEN], [1.0 + rng.gauss(0.0, 0.05) for _ in range(HIDDEN)])
    lm_head = p.add_bf16_2d("lm_head.weight", VOCAB, HIDDEN, rng, 0.2)

    layers = []
    for l in range(LAYERS):
        lp = f"model.layers.{l}"
        in_norm = p.add_bf16(f"{lp}.input_layernorm.weight", [HIDDEN], [1.0 + rng.gauss(0.0, 0.05) for _ in range(HIDDEN)])
        post_norm = p.add_bf16(
            f"{lp}.post_attention_layernorm.weight",
            [HIDDEN],
            [1.0 + rng.gauss(0.0, 0.05) for _ in range(HIDDEN)],
        )
        ap = f"{lp}.attention"
        if l < 3:
            attn = {
                "kind": "kda",
                "q_proj": p.add_fp8_linear(f"{ap}.q_proj", KDA_DIM, HIDDEN, rng, 0.12),
                "k_proj": p.add_fp8_linear(f"{ap}.k_proj", KDA_DIM, HIDDEN, rng, 0.12),
                "v_proj": p.add_fp8_linear(f"{ap}.v_proj", KDA_DIM, HIDDEN, rng, 0.12),
                "f_proj": p.add_fp8_linear(f"{ap}.f_proj", KDA_DIM, HIDDEN, rng, 0.12),
                "g_proj": p.add_fp8_linear(f"{ap}.g_proj", KDA_DIM, HIDDEN, rng, 0.12),
                "o_proj": p.add_fp8_linear(f"{ap}.o_proj", HIDDEN, KDA_DIM, rng, 0.12),
                "b_proj": p.add_bf16_2d(f"{ap}.b_proj.weight", N_HEADS, HIDDEN, rng, 0.15),
                "q_conv1d": [
                    p.add_bf16(f"{ap}.q_conv1d.weight", [KDA_DIM, 1, CONV_K], [rng.gauss(0.0, 0.25) for _ in range(KDA_DIM * CONV_K)])
                ][0],
                "k_conv1d": [
                    p.add_bf16(f"{ap}.k_conv1d.weight", [KDA_DIM, 1, CONV_K], [rng.gauss(0.0, 0.25) for _ in range(KDA_DIM * CONV_K)])
                ][0],
                "v_conv1d": [
                    p.add_bf16(f"{ap}.v_conv1d.weight", [KDA_DIM, 1, CONV_K], [rng.gauss(0.0, 0.25) for _ in range(KDA_DIM * CONV_K)])
                ][0],
                "a_log": p.add_f32(f"{ap}.A_log", [N_HEADS], [math.log(rng.uniform(1.0, 4.0)) for _ in range(N_HEADS)]),
                "dt_bias": p.add_f32(f"{ap}.dt_bias", [KDA_DIM], [rng.gauss(0.0, 0.25) for _ in range(KDA_DIM)]),
                "o_norm": p.add_bf16(f"{ap}.o_norm.weight", [HEAD_DIM], [1.0 + rng.gauss(0.0, 0.05) for _ in range(HEAD_DIM)]),
            }
        else:
            ip = f"{ap}.indexer"
            w_kc_flat = p.add_bf16(f"{ap}.w_kc", [N_HEADS, QK_NOPE, KV_LORA], [rng.gauss(0.0, 0.12) for _ in range(N_HEADS * QK_NOPE * KV_LORA)])
            w_vc_flat = p.add_bf16(f"{ap}.w_vc", [N_HEADS, KV_LORA, V_DIM], [rng.gauss(0.0, 0.12) for _ in range(N_HEADS * KV_LORA * V_DIM)])
            ape_flat = p.add_bf16(f"{ip}.wk_gate_ape", [INDEX_RATIO, INDEX_DIM], [rng.gauss(0.0, 0.2) for _ in range(INDEX_RATIO * INDEX_DIM)])
            attn = {
                "kind": "csa",
                "q_a_proj": p.add_fp8_linear(f"{ap}.q_a_proj", Q_LORA, HIDDEN, rng, 0.12),
                "q_a_norm": p.add_bf16(f"{ap}.q_a_layernorm.weight", [Q_LORA], [1.0 + rng.gauss(0.0, 0.05) for _ in range(Q_LORA)]),
                "q_b_proj": p.add_fp8_linear(f"{ap}.q_b_proj", N_HEADS * QK_DIM, Q_LORA, rng, 0.12),
                "kv_a_proj": p.add_fp8_linear(f"{ap}.kv_a_proj_with_mqa", KV_LORA + QK_ROPE, HIDDEN, rng, 0.12),
                "kv_a_norm": p.add_bf16(f"{ap}.kv_a_layernorm.weight", [KV_LORA], [1.0 + rng.gauss(0.0, 0.05) for _ in range(KV_LORA)]),
                "w_kc": w_kc_flat,
                "w_vc": w_vc_flat,
                "g_proj": p.add_bf16_2d(f"{ap}.g_proj.weight", N_HEADS, HIDDEN, rng, 0.15),
                "dense": p.add_fp8_linear(f"{ap}.dense", HIDDEN, N_HEADS * V_DIM, rng, 0.12),
                "idx_wq_b": p.add_bf16_2d(f"{ip}.wq_b.weight", INDEX_HEADS * INDEX_DIM, Q_LORA, rng, 0.15),
                "idx_wk": p.add_bf16_2d(f"{ip}.wk.weight", INDEX_DIM, HIDDEN, rng, 0.15),
                "idx_wk_gate": p.add_bf16_2d(f"{ip}.wk_gate.weight", INDEX_DIM, HIDDEN, rng, 0.15),
                "idx_wk_gate_ape": [ape_flat[r * INDEX_DIM : (r + 1) * INDEX_DIM] for r in range(INDEX_RATIO)],
                "idx_k_norm_w": p.add_bf16(f"{ip}.k_norm.weight", [INDEX_DIM], [1.0 + rng.gauss(0.0, 0.05) for _ in range(INDEX_DIM)]),
                "idx_k_norm_b": p.add_bf16(f"{ip}.k_norm.bias", [INDEX_DIM], [rng.gauss(0.0, 0.05) for _ in range(INDEX_DIM)]),
                "idx_weights_proj": p.add_bf16_2d(f"{ip}.weights_proj.weight", INDEX_HEADS, HIDDEN, rng, 0.15),
            }

        mp = f"{lp}.mlp"
        if l < FIRST_K_DENSE:
            mlp = {
                "kind": "dense",
                "gate": p.add_fp8_linear(f"{mp}.gate_proj", INTER, HIDDEN, rng, 0.12),
                "up": p.add_fp8_linear(f"{mp}.up_proj", INTER, HIDDEN, rng, 0.12),
                "down": p.add_fp8_linear(f"{mp}.down_proj", HIDDEN, INTER, rng, 0.12),
            }
        else:
            # Slightly larger gate/up scale in layers 2-3 so SwiGLU clamp (0.5) actively triggers.
            exp_std = 0.28 if EXPERT_LIMITS[l] > 0.0 else 0.12
            experts = []
            for e in range(N_EXPERTS):
                ep = f"{mp}.experts.{e}"
                experts.append({
                    "gate": p.add_fp8_linear(f"{ep}.gate_proj", MOE_INTER, HIDDEN, rng, exp_std),
                    "up": p.add_fp8_linear(f"{ep}.up_proj", MOE_INTER, HIDDEN, rng, exp_std),
                    "down": p.add_fp8_linear(f"{ep}.down_proj", HIDDEN, MOE_INTER, rng, 0.10),
                })
            mlp = {
                "kind": "moe",
                "router_w": p.add_bf16_2d(f"{mp}.gate.weight", N_EXPERTS, HIDDEN, rng, 0.25),
                "router_bias": p.add_f32(f"{mp}.gate.expert_bias", [N_EXPERTS], [rng.gauss(0.0, 0.1) for _ in range(N_EXPERTS)]),
                "shared": {
                    "gate": p.add_fp8_linear(f"{mp}.shared_experts.gate_proj", SHARED_INTER, HIDDEN, rng, exp_std),
                    "up": p.add_fp8_linear(f"{mp}.shared_experts.up_proj", SHARED_INTER, HIDDEN, rng, exp_std),
                    "down": p.add_fp8_linear(f"{mp}.shared_experts.down_proj", HIDDEN, SHARED_INTER, rng, 0.10),
                },
                "experts": experts,
            }

        layers.append({
            "in_norm": in_norm,
            "post_norm": post_norm,
            "attn": attn,
            "mlp": mlp,
            "exp_limit": EXPERT_LIMITS[l],
            "sh_limit": SHARE_LIMITS[l],
        })

    p.write(out_dir / "model.safetensors")

    # Recurrent KDA states and CSA KV/indexer caches.
    kda_states = {
        l: {
            "q_conv": [[0.0] * (CONV_K - 1) for _ in range(KDA_DIM)],
            "k_conv": [[0.0] * (CONV_K - 1) for _ in range(KDA_DIM)],
            "v_conv": [[0.0] * (CONV_K - 1) for _ in range(KDA_DIM)],
            "S": [[[0.0] * HEAD_DIM for _ in range(HEAD_DIM)] for _ in range(N_HEADS)],
        }
        for l in range(3)
    }
    csa_state = {
        "kv": [],
        "raw_cos": [],
        "raw_sin": [],
        "raw_wk": [],
        "raw_wk_gate": [],
        "pooled": [],
    }
    clamped_hits = 0

    def conv_step(x: list[float], w_flat: list[float], hist: list[list[float]]) -> list[float]:
        out = [0.0] * KDA_DIM
        for c in range(KDA_DIM):
            w = w_flat[c * CONV_K : (c + 1) * CONV_K]
            h = hist[c]
            acc = sum(h[j] * w[j] for j in range(CONV_K - 1)) + x[c] * w[CONV_K - 1]
            h[:-1] = h[1:]
            h[-1] = x[c]
            out[c] = silu(acc)
        return out

    def eval_swiglu(w: dict, x: list[float], limit: float) -> list[float]:
        nonlocal clamped_hits
        g = matvec(w["gate"], x)
        u = matvec(w["up"], x)
        act = []
        for gi, ui in zip(g, u):
            sg = silu(gi)
            if limit > 0.0:
                if sg > limit or ui > limit or ui < -limit:
                    clamped_hits += 1
                sg = min(sg, limit)
                ui = max(-limit, min(limit, ui))
            act.append(sg * ui)
        return matvec(w["down"], act)

    def step(tok: int, pos: int) -> list[float]:
        x = list(embed[tok])
        cos, sin = rope_cos_sin(pos, QK_ROPE, ROPE_THETA)
        for l, ly in enumerate(layers):
            normed = rmsnorm(x, ly["in_norm"], RMS_EPS)
            attn = ly["attn"]
            if attn["kind"] == "kda":
                st = kda_states[l]
                q_c = conv_step(matvec(attn["q_proj"], normed), attn["q_conv1d"], st["q_conv"])
                k_c = conv_step(matvec(attn["k_proj"], normed), attn["k_conv1d"], st["k_conv"])
                v_c = conv_step(matvec(attn["v_proj"], normed), attn["v_conv1d"], st["v_conv"])
                f_raw = matvec(attn["f_proj"], normed)
                g_raw = matvec(attn["g_proj"], normed)
                beta = [sigmoid(b) for b in matvec(attn["b_proj"], normed)]

                kda_y = []
                q_scale = HEAD_DIM ** -0.5
                for h in range(N_HEADS):
                    s0, s1 = h * HEAD_DIM, (h + 1) * HEAD_DIM
                    qh = q_c[s0:s1]
                    kh = k_c[s0:s1]
                    vh = v_c[s0:s1]
                    fh = f_raw[s0:s1]
                    gh = g_raw[s0:s1]
                    dt_h = attn["dt_bias"][s0:s1]
                    a_exp = math.exp(attn["a_log"][h])

                    q_inv = q_scale / math.sqrt(sum(v * v for v in qh) + 1e-6)
                    k_inv = 1.0 / math.sqrt(sum(v * v for v in kh) + 1e-6)
                    qn = [v * q_inv for v in qh]
                    kn = [v * k_inv for v in kh]

                    S = st["S"][h]
                    for i in range(HEAD_DIM):
                        gk = KDA_LOWER_BOUND * sigmoid(a_exp * (fh[i] + dt_h[i]))
                        dec = math.exp(gk)
                        S[i] = [v * dec for v in S[i]]
                    pred = [sum(kn[i] * S[i][j] for i in range(HEAD_DIM)) for j in range(HEAD_DIM)]
                    for i in range(HEAD_DIM):
                        bki = beta[h] * kn[i]
                        for j in range(HEAD_DIM):
                            S[i][j] += bki * (vh[j] - pred[j])
                    o_raw = [sum(qn[i] * S[i][j] for i in range(HEAD_DIM)) for j in range(HEAD_DIM)]
                    o_n = rmsnorm(o_raw, attn["o_norm"], RMS_EPS)
                    kda_y.extend([o_n[j] * sigmoid(gh[j]) for j in range(HEAD_DIM)])
                attn_out = matvec(attn["o_proj"], kda_y)
            else:
                q_lora = rmsnorm(matvec(attn["q_a_proj"], normed), attn["q_a_norm"], RMS_EPS)
                q_b = matvec(attn["q_b_proj"], q_lora)
                q_pass, q_rot = [], []
                for h in range(N_HEADS):
                    base = h * QK_DIM
                    q_pass.append(q_b[base : base + QK_NOPE])
                    q_rot.append(apply_rope_interleave(q_b[base + QK_NOPE : base + QK_DIM], cos, sin))

                kv_a = matvec(attn["kv_a_proj"], normed)
                latent = rmsnorm(kv_a[:KV_LORA], attn["kv_a_norm"], RMS_EPS)
                k_rot = apply_rope_interleave(kv_a[KV_LORA:], cos, sin)
                csa_state["kv"].append(latent + k_rot)

                csa_state["raw_cos"].append(cos)
                csa_state["raw_sin"].append(sin)
                csa_state["raw_wk"].append(matvec(attn["idx_wk"], normed))
                csa_state["raw_wk_gate"].append(matvec(attn["idx_wk_gate"], normed))
                if len(csa_state["raw_wk"]) == INDEX_RATIO:
                    pooled = []
                    for d in range(INDEX_DIM):
                        lgs = [
                            csa_state["raw_wk_gate"][r][d] + attn["idx_wk_gate_ape"][r][d]
                            for r in range(INDEX_RATIO)
                        ]
                        ml = max(lgs)
                        es = [math.exp(v - ml) for v in lgs]
                        se = sum(es)
                        pooled.append(sum(csa_state["raw_wk"][r][d] * (es[r] / se) for r in range(INDEX_RATIO)))
                    kn = layernorm(pooled, attn["idx_k_norm_w"], attn["idx_k_norm_b"], INDEX_NORM_EPS)
                    kr = apply_rope_interleave(kn, csa_state["raw_cos"][0], csa_state["raw_sin"][0])
                    csa_state["pooled"].append(kr)
                    csa_state["raw_cos"].clear()
                    csa_state["raw_sin"].clear()
                    csa_state["raw_wk"].clear()
                    csa_state["raw_wk_gate"].clear()

                total = pos + 1
                complete = total // INDEX_RATIO
                if total < (INDEX_BUDGET + 1) * INDEX_RATIO or complete <= INDEX_BUDGET:
                    selected = list(range(total))
                else:
                    iq_flat = matvec(attn["idx_wq_b"], q_lora)
                    iq = [
                        apply_rope_interleave(iq_flat[ih * INDEX_DIM : (ih + 1) * INDEX_DIM], cos, sin)
                        for ih in range(INDEX_HEADS)
                    ]
                    iw = matvec(attn["idx_weights_proj"], normed)
                    bscores = []
                    for b in range(complete):
                        kb = csa_state["pooled"][b]
                        s = 0.0
                        for ih in range(INDEX_HEADS):
                            dot = sum(a * c for a, c in zip(iq[ih], kb))
                            if dot > 0.0:
                                s += dot * iw[ih]
                        bscores.append((s, b))
                    bscores.sort(key=lambda pair: (-pair[0], pair[1]))
                    chosen_b = sorted(b for _, b in bscores[:INDEX_BUDGET])
                    selected = []
                    for b in chosen_b:
                        selected.extend(range(b * INDEX_RATIO, (b + 1) * INDEX_RATIO))
                    selected.extend(range(complete * INDEX_RATIO, total))

                g_head = [sigmoid(v) for v in matvec(attn["g_proj"], normed)]
                scale = QK_DIM ** -0.5
                csa_y = []
                for h in range(N_HEADS):
                    wkc_base = h * QK_NOPE * KV_LORA
                    q_abs = [
                        sum(q_pass[h][d] * attn["w_kc"][wkc_base + d * KV_LORA + r] for d in range(QK_NOPE))
                        for r in range(KV_LORA)
                    ]
                    q_full = q_abs + q_rot[h]
                    lgs = [
                        sum(a * b for a, b in zip(q_full, csa_state["kv"][t])) * scale
                        for t in selected
                    ]
                    ml = max(lgs)
                    exps = [math.exp(v - ml) for v in lgs]
                    se = sum(exps)
                    ctx = [0.0] * KV_LORA
                    for e_w, t in zip(exps, selected):
                        w = e_w / se
                        kt = csa_state["kv"][t]
                        for r in range(KV_LORA):
                            ctx[r] += w * kt[r]
                    wvc_base = h * KV_LORA * V_DIM
                    for d in range(V_DIM):
                        val = sum(ctx[r] * attn["w_vc"][wvc_base + r * V_DIM + d] for r in range(KV_LORA))
                        csa_y.append(val * g_head[h])
                attn_out = matvec(attn["dense"], csa_y)

            x = [a + b for a, b in zip(x, attn_out)]
            normed = rmsnorm(x, ly["post_norm"], RMS_EPS)

            mlp = ly["mlp"]
            if mlp["kind"] == "dense":
                mlp_out = eval_swiglu(mlp, normed, 0.0)
            else:
                mlp_out = eval_swiglu(mlp["shared"], normed, ly["sh_limit"])
                r_logits = matvec(mlp["router_w"], normed)
                scores = [sigmoid(v) for v in r_logits]
                routing = [s + b for s, b in zip(scores, mlp["router_bias"])]
                grp_size = N_EXPERTS // N_GROUP
                gscores = []
                for g in range(N_GROUP):
                    sl = sorted(routing[g * grp_size : (g + 1) * grp_size], reverse=True)
                    gscores.append((sl[0] + sl[1], g))
                gscores.sort(key=lambda pair: (-pair[0], pair[1]))
                allowed = {g for _, g in gscores[:TOPK_GROUP]}
                cand = [
                    (routing[e] if (e // grp_size) in allowed else float("-inf"), e)
                    for e in range(N_EXPERTS)
                ]
                cand.sort(key=lambda pair: (-pair[0], pair[1]))
                chosen = [(e, scores[e]) for _, e in cand[:TOP_K]]
                ssum = sum(w for _, w in chosen) + 1e-20
                for eid, sw in chosen:
                    wt = (sw / ssum) * ROUTED_SCALE
                    eo = eval_swiglu(mlp["experts"][eid], normed, ly["exp_limit"])
                    mlp_out = [a + wt * b for a, b in zip(mlp_out, eo)]
            x = [a + b for a, b in zip(x, mlp_out)]

        normed = rmsnorm(x, final_norm, RMS_EPS)
        return matvec(lm_head, normed)

    # 22-token chat prompt so CSA sparse indexer runs past (budget + 1) * ratio = 20.
    prompt = (
        [ROLE_OPEN_ID]
        + [ord(c) for c in "HUMAN"]
        + [ROLE_END_ID]
        + [ord(c) for c in "Hello Ling3!"]
        + [EOS_ID, ROLE_OPEN_ID]
        + [ord(c) for c in "A"]
        + [ROLE_END_ID, THINK_START_ID]
    )
    assert len(prompt) >= (INDEX_BUDGET + 1) * INDEX_RATIO

    pos = 0
    logits = []
    for tok in prompt:
        logits = step(tok, pos)
        pos += 1

    steps = []
    for _ in range(6):
        lp = log_softmax(logits)
        ranked = sorted(range(VOCAB), key=lambda i: lp[i], reverse=True)
        top5 = ranked[:5]
        tok = top5[0]
        steps.append({
            "token": tok,
            "top_ids": top5,
            "top_logprobs": [round(lp[i], 7) for i in top5],
        })
        logits = step(tok, pos)
        pos += 1

    assert clamped_hits > 0, "expected SwiGLU clamp limit to trigger in layers 2..3"
    golden = {
        "seed": SEED,
        "prompt": prompt,
        "steps": steps,
    }
    (out_dir / "golden.json").write_text(json.dumps(golden, indent=2) + "\n")
    print(
        f"Wrote {out_dir} (prompt_len={len(prompt)}, clamped_hits={clamped_hits}, "
        f"tokens={[s['token'] for s in steps]})"
    )


if __name__ == "__main__":
    main()
