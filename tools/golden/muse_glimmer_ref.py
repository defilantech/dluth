"""Generate the tiny quantized Muse-Glimmer-1.5 fixture and its reference vectors.

Test tooling only. Nothing here is part of the engine.

Usage:
    python3 tools/golden/muse_glimmer_ref.py tests/fixtures

Writes tests/fixtures/tiny-muse-glimmer/:
  - config.json         (ModelOpt MIXED_PRECISION NVFP4, 4 layers: 3 SWA-4 RoPE + 1 global NoPE)
  - tokenizer.json      (Muse-Glimmer byte-level BPE with special tokens)
  - model.safetensors   (exact U8 NVFP4 / F8_E4M3 block scales / F32 scale_2 & input_scale / BF16 norms)
  - golden.json         (prompt + 6 greedy decode steps with top-5 logprobs & tokens)

All math follows Hugging Face transformers `modeling_muse_glimmer.py` verbatim using
standard-library Python so it reproduces identically on any machine without extra deps.
"""

import json
import math
import random
import struct
import sys
from pathlib import Path

SEED = 20261223
FP4_E2M1 = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]

HIDDEN = 32
INTER = 64
LAYERS = 4
N_HEADS = 4
N_KV = 2
HEAD_DIM = 8
Q_DIM = N_HEADS * HEAD_DIM
KV_DIM = N_KV * HEAD_DIM
VOCAB = 272
SLIDING_WINDOW = 4
ROPE_THETA = 500000.0
RMS_EPS = 1e-5
POST_EPS = 1e-8
QK_SCALE = 3.87
OUT_MULT = 0.19611613513818404
SOFTCAP = 20.0

BOS_ID = 256
EOS_ID = 257
EOM_ID = 258
EOT_ID = 259
PAD_ID = 260
START_ID = 261
MSG_ID = 262


def byte_to_char(b: int) -> str:
    if 0 <= b <= 32:
        return chr(256 + b)
    if 127 <= b <= 160:
        return chr(256 + 33 + (b - 127))
    if b == 173:
        return chr(256 + 67)
    return chr(b)


def f32_to_bf16_u16(x: float) -> int:
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    # Round-to-nearest-even to upper 16 bits.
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


def f32_to_e4m3_positive(val: float) -> int:
    """Quantize a positive float to nearest finite positive FP8 E4M3 code."""
    best_code = 1
    best_err = float("inf")
    for code in range(1, 0x7F):  # 0x7F is NaN
        v = e4m3_to_f32(code)
        err = abs(v - val)
        if err < best_err:
            best_err = err
            best_code = code
    return best_code


def quantize_fp4_nibble(v: float) -> int:
    best_code = 0
    best_err = float("inf")
    for code, val in enumerate(FP4_E2M1):
        err = abs(val - v)
        if err < best_err:
            best_err = err
            best_code = code
    return best_code


def quantize_nvfp4(rng: random.Random, rows: int, cols: int, scale: float):
    """Generate a deterministic ModelOpt NVFP4 matrix (codes, scales, scale2) and decoded f32 matrix."""
    assert cols % 16 == 0
    raw = [[rng.gauss(0.0, scale) for _ in range(cols)] for _ in range(rows)]
    amax = max(max(abs(v) for v in row) for row in raw)
    scale2 = max(amax / 2688.0, 1e-6)
    # Round scale2 through IEEE f32 so stored bytes match computation.
    scale2 = struct.unpack("<f", struct.pack("<f", scale2))[0]

    codes = bytearray()
    scales = bytearray()
    decoded = []

    for r in range(rows):
        dec_row = [0.0] * cols
        for b in range(cols // 16):
            blk = raw[r][b * 16 : (b + 1) * 16]
            bmax = max(abs(v) for v in blk)
            want_s = max(bmax / (6.0 * scale2), 2.0 ** -9)
            s_code = f32_to_e4m3_positive(min(want_s, 448.0))
            s_val = e4m3_to_f32(s_code)
            scales.append(s_code)
            denom = s_val * scale2
            for j in range(0, 16, 2):
                c0 = quantize_fp4_nibble(blk[j] / denom)
                c1 = quantize_fp4_nibble(blk[j + 1] / denom)
                codes.append((c1 << 4) | c0)
                dec_row[b * 16 + j] = FP4_E2M1[c0] * s_val * scale2
                dec_row[b * 16 + j + 1] = FP4_E2M1[c1] * s_val * scale2
        decoded.append(dec_row)

    return bytes(codes), bytes(scales), scale2, decoded


def make_bf16_vec(rng: random.Random, n: int, mean: float, std: float):
    raw_u16 = [f32_to_bf16_u16(rng.gauss(mean, std)) for _ in range(n)]
    data = b"".join(struct.pack("<H", u) for u in raw_u16)
    vals = [bf16_u16_to_f32(u) for u in raw_u16]
    return data, vals


def write_safetensors(path: Path, entries: list[tuple[str, str, list[int], bytes]]):
    header = {}
    blob = bytearray()
    for name, dtype, shape, data in sorted(entries, key=lambda e: e[0]):
        start = len(blob)
        blob.extend(data)
        end = len(blob)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, end]}
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        f.write(blob)


def build_tokenizer() -> dict:
    vocab = {byte_to_char(b): b for b in range(256)}
    specials = [
        (BOS_ID, "<|begin_of_text|>"),
        (EOS_ID, "<|end_of_text|>"),
        (EOM_ID, "<|eom|>"),
        (EOT_ID, "<|eot|>"),
        (PAD_ID, "<|finetune_right_pad|>"),
        (START_ID, "<|start|>"),
        (MSG_ID, "<|message|>"),
    ]
    for idx in range(263, VOCAB):
        specials.append((idx, f"<|reserved_special_token_{idx}|>"))
    added_tokens = [
        {
            "id": tid,
            "content": content,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
        for tid, content in specials
    ]
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": r"\s+|[^\s]+"},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": True,
                    "use_regex": False,
                },
            ],
        },
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": True,
            "vocab": vocab,
            "merges": [],
        },
    }


def rmsnorm_plain(x: list[float], eps: float) -> list[float]:
    ms = sum(v * v for v in x) / len(x)
    s = (ms + eps) ** -0.5
    return [v * s for v in x]


def rmsnorm_centered(x: list[float], w: list[float], eps: float) -> list[float]:
    ms = sum(v * v for v in x) / len(x)
    s = (ms + eps) ** -0.5
    return [v * s * (1.0 + g) for v, g in zip(x, w)]


def rmsnorm_scaled(x: list[float], w: list[float], eps: float) -> list[float]:
    ms = sum(v * v for v in x) / len(x)
    s = (ms + eps) ** -0.5
    return [v * s * g for v, g in zip(x, w)]


def matvec(mat: list[list[float]], x: list[float]) -> list[float]:
    return [sum(w * v for w, v in zip(row, x)) for row in mat]


def rope(heads: list[list[float]], pos: int, theta: float) -> list[list[float]]:
    half = HEAD_DIM // 2
    out = []
    for h in heads:
        nh = list(h)
        for i in range(half):
            freq = 1.0 / (theta ** ((2.0 * i) / HEAD_DIM))
            ang = pos * freq
            c, s = math.cos(ang), math.sin(ang)
            a, b = h[i], h[i + half]
            nh[i] = a * c - b * s
            nh[i + half] = a * s + b * c
        out.append(nh)
    return out


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def log_softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    log_z = m + math.log(sum(exps))
    return [v - log_z for v in logits]


def main():
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} <fixtures-root>", file=sys.stderr)
        sys.exit(2)

    out_dir = Path(sys.argv[1]) / "tiny-muse-glimmer"
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(SEED)
    tensors = []
    q_layers = {}

    def add_nvfp4(prefix: str, rows: int, cols: int, std: float, scalar_0d: bool, input_scale: bool):
        codes, scales, scale2, dec = quantize_nvfp4(rng, rows, cols, std)
        tensors.append((f"{prefix}.weight", "U8", [rows, cols // 2], codes))
        tensors.append((f"{prefix}.weight_scale", "F8_E4M3", [rows, cols // 16], scales))
        s_shape = [] if scalar_0d else [1]
        tensors.append((f"{prefix}.weight_scale_2", "F32", s_shape, struct.pack("<f", scale2)))
        if input_scale:
            tensors.append((f"{prefix}.input_scale", "F32", s_shape, struct.pack("<f", 0.05)))
        q_layers[prefix] = {"quant_algo": "NVFP4" if input_scale else "W4A16_NVFP4", "group_size": 16}
        return dec

    embed = add_nvfp4("model.language_model.embed_tokens", VOCAB, HIDDEN, 0.35, False, False)
    lm_head = add_nvfp4("lm_head", VOCAB, HIDDEN, 0.35, False, False)
    fn_bytes, final_norm = make_bf16_vec(rng, HIDDEN, 1.0, 0.2)
    tensors.append(("model.language_model.norm.weight", "BF16", [HIDDEN], fn_bytes))

    layer_types = ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]
    layer_rope_theta = [ROPE_THETA, ROPE_THETA, ROPE_THETA, 0.0]

    model_layers = []
    for i in range(LAYERS):
        p = f"model.language_model.layers.{i}"
        in_b, in_w = make_bf16_vec(rng, HIDDEN, 0.0, 0.25)
        pa_b, pa_w = make_bf16_vec(rng, HIDDEN, -0.1, 0.25)
        pf_b, pf_w = make_bf16_vec(rng, HIDDEN, 0.05, 0.25)
        pff_b, pff_w = make_bf16_vec(rng, HIDDEN, -0.05, 0.25)
        tensors.append((f"{p}.input_layernorm.weight", "BF16", [HIDDEN], in_b))
        tensors.append((f"{p}.post_attention_layernorm.weight", "BF16", [HIDDEN], pa_b))
        tensors.append((f"{p}.pre_feedforward_layernorm.weight", "BF16", [HIDDEN], pf_b))
        tensors.append((f"{p}.post_feedforward_layernorm.weight", "BF16", [HIDDEN], pff_b))

        model_layers.append({
            "input_norm": in_w,
            "post_attn_norm": pa_w,
            "pre_ffn_norm": pf_w,
            "post_ffn_norm": pff_w,
            "q": add_nvfp4(f"{p}.self_attn.q_proj", Q_DIM, HIDDEN, 0.25, False, False),
            "k": add_nvfp4(f"{p}.self_attn.k_proj", KV_DIM, HIDDEN, 0.25, False, False),
            "v": add_nvfp4(f"{p}.self_attn.v_proj", KV_DIM, HIDDEN, 0.25, False, False),
            "attn_gate": add_nvfp4(f"{p}.self_attn.gate_proj", Q_DIM, HIDDEN, 0.25, False, False),
            "o": add_nvfp4(f"{p}.self_attn.o_proj", HIDDEN, Q_DIM, 0.25, False, False),
            "mlp_gate": add_nvfp4(f"{p}.mlp.gate_proj", INTER, HIDDEN, 0.25, True, True),
            "mlp_up": add_nvfp4(f"{p}.mlp.up_proj", INTER, HIDDEN, 0.25, True, True),
            "mlp_down": add_nvfp4(f"{p}.mlp.down_proj", HIDDEN, INTER, 0.25, True, True),
            "is_sliding": layer_types[i] == "sliding_attention",
            "rope_theta": layer_rope_theta[i],
        })

    cfg = {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "dtype": "bfloat16",
        "model_type": "muse_glimmer",
        "text_config": {
            "attention_bias": False,
            "attention_dropout": 0.0,
            "bos_token_id": BOS_ID,
            "eos_token_id": [EOS_ID, EOT_ID],
            "final_logit_softcapping": SOFTCAP,
            "head_dim": HEAD_DIM,
            "hidden_activation": "silu",
            "hidden_size": HIDDEN,
            "intermediate_size": INTER,
            "layer_rope_theta": layer_rope_theta,
            "layer_types": layer_types,
            "max_position_embeddings": 2048,
            "model_type": "muse_glimmer_text",
            "num_attention_heads": N_HEADS,
            "num_hidden_layers": LAYERS,
            "num_key_value_heads": N_KV,
            "output_multiplier": OUT_MULT,
            "pad_token_id": PAD_ID,
            "post_norm_eps": POST_EPS,
            "qk_scale_factor": QK_SCALE,
            "rms_norm_eps": RMS_EPS,
            "rope_parameters": {"rope_theta": ROPE_THETA, "rope_type": "default"},
            "sliding_window": SLIDING_WINDOW,
            "tie_word_embeddings": False,
            "use_cache": True,
            "vocab_size": VOCAB,
        },
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": None,
            "quantized_layers": q_layers,
        },
    }

    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (out_dir / "tokenizer.json").write_text(json.dumps(build_tokenizer(), indent=2) + "\n")
    write_safetensors(out_dir / "model.safetensors", tensors)

    # Run independent reference forward pass over a 6-token prompt (> SLIDING_WINDOW=4) + 6 decode steps.
    k_caches = [[] for _ in range(LAYERS)]
    v_caches = [[] for _ in range(LAYERS)]

    def step(tok: int, pos: int) -> list[float]:
        x = rmsnorm_plain(embed[tok], RMS_EPS)
        for li, ly in enumerate(model_layers):
            normed = rmsnorm_centered(x, ly["input_norm"], RMS_EPS)
            q_flat = matvec(ly["q"], normed)
            k_flat = matvec(ly["k"], normed)
            v_flat = matvec(ly["v"], normed)
            gate_flat = matvec(ly["attn_gate"], normed)

            q_heads = [
                [v * QK_SCALE for v in rmsnorm_plain(q_flat[h * HEAD_DIM : (h + 1) * HEAD_DIM], RMS_EPS)]
                for h in range(N_HEADS)
            ]
            k_heads = [
                rmsnorm_plain(k_flat[h * HEAD_DIM : (h + 1) * HEAD_DIM], RMS_EPS)
                for h in range(N_KV)
            ]
            v_heads = [
                v_flat[h * HEAD_DIM : (h + 1) * HEAD_DIM]
                for h in range(N_KV)
            ]

            if ly["rope_theta"] > 0.0:
                q_heads = rope(q_heads, pos, ly["rope_theta"])
                k_heads = rope(k_heads, pos, ly["rope_theta"])

            k_caches[li].append(k_heads)
            v_caches[li].append(v_heads)

            seq_len = pos + 1
            start = max(0, seq_len - SLIDING_WINDOW) if ly["is_sliding"] else 0
            scale = HEAD_DIM ** -0.5
            group = N_HEADS // N_KV
            attn_out = []
            for h in range(N_HEADS):
                kvh = h // group
                qh = q_heads[h]
                scores = [
                    sum(a * b for a, b in zip(qh, k_caches[li][t][kvh])) * scale
                    for t in range(start, seq_len)
                ]
                ms = max(scores)
                exps = [math.exp(s - ms) for s in scores]
                s_sum = sum(exps)
                probs = [e / s_sum for e in exps]
                head_out = [0.0] * HEAD_DIM
                for prob, t in zip(probs, range(start, seq_len)):
                    vh = v_caches[li][t][kvh]
                    for d in range(HEAD_DIM):
                        head_out[d] += prob * vh[d]
                attn_out.extend(head_out)

            gated_attn = [a * sigmoid(g) for a, g in zip(attn_out, gate_flat)]
            delta = matvec(ly["o"], gated_attn)
            delta = rmsnorm_centered(delta, ly["post_attn_norm"], POST_EPS)
            x = [a + b for a, b in zip(x, delta)]

            normed = rmsnorm_centered(x, ly["pre_ffn_norm"], RMS_EPS)
            mg = matvec(ly["mlp_gate"], normed)
            mu = matvec(ly["mlp_up"], normed)
            hidden_mlp = [(g * sigmoid(g)) * u for g, u in zip(mg, mu)]
            delta = matvec(ly["mlp_down"], hidden_mlp)
            delta = rmsnorm_centered(delta, ly["post_ffn_norm"], POST_EPS)
            x = [a + b for a, b in zip(x, delta)]

        normed = rmsnorm_scaled(x, final_norm, RMS_EPS)
        logits = matvec(lm_head, normed)
        return [SOFTCAP * math.tanh((v * OUT_MULT) / SOFTCAP) for v in logits]

    prompt = [BOS_ID, START_ID, ord("H"), ord("i"), EOT_ID, MSG_ID]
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

    golden = {
        "seed": SEED,
        "prompt": prompt,
        "steps": steps,
    }
    (out_dir / "golden.json").write_text(json.dumps(golden, indent=2) + "\n")
    print(f"Wrote {out_dir} (prompt={prompt}, tokens={[s['token'] for s in steps]})")


if __name__ == "__main__":
    main()
