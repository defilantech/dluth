"""Generate the tiny quantized DeepSeek-V4.1-Flash fixture and its reference vectors.

Test tooling only. Nothing here is part of the engine.

Usage:
    tools/golden/.venv/bin/python -I tools/golden/deepseek_v41_ref.py tests/fixtures

Writes tests/fixtures/tiny-deepseek-v41/:
  - config.json         (real Fp8Mxfp4 quantization_config, 5 layers, 6 experts, Engram L1)
  - tokenizer.json      (DeepSeek-V4.1 empty Sequence normalizer + 3 chained Split + ByteLevel)
  - model.safetensors   (~220 KB, exact I8 MXFP4 / F8_E4M3 + F8_E8M0 / BF16 / F32 layout)
  - golden.json         (per-kernel reference vectors + end-to-end prefill & greedy decode)

All math follows DeepSeek-V4.1-Flash-1214/inference/{model.py,kernel.py,engram.py} verbatim
in pure CPU PyTorch/NumPy so it reproduces identically on any machine without a GPU.
"""

import json
import math
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

SEED = 1234
FP4_TABLE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)
FP4_MIDPOINTS = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]


def byte_to_char(b: int) -> str:
    if 0 <= b <= 32:
        return chr(256 + b)
    if 127 <= b <= 160:
        return chr(256 + 33 + (b - 127))
    if b == 173:
        return chr(256 + 67)
    return chr(b)


def build_tiny_tokenizer() -> tuple[dict, list[str]]:
    """256 byte tokens (ids 3..258) plus DeepSeek-V4.1 special tokens (ids 0..2, 259..263)."""
    vocab = {}
    id_to_text = [""] * 264
    specials = [
        (0, "<｜begin▁of▁sentence｜>", False, True),
        (1, "<｜end▁of▁sentence｜>", False, True),
        (2, "<｜▁pad▁｜>", False, True),
        (259, "<｜User｜>", True, False),
        (260, "<｜Assistant｜>", True, False),
        (261, "<｜System｜>", True, False),
        (262, "<think>", True, False),
        (263, "</think>", True, False),
    ]
    for tid, content, _, _ in specials:
        id_to_text[tid] = content
    for b in range(256):
        ch = byte_to_char(b)
        tid = b + 3
        vocab[ch] = tid
        try:
            id_to_text[tid] = bytes([b]).decode("utf-8")
        except UnicodeDecodeError:
            id_to_text[tid] = "\ufffd"

    added_tokens = [
        {
            "id": tid,
            "content": content,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": normalized,
            "special": special,
        }
        for tid, content, normalized, special in specials
    ]
    doc = {
        "version": "1.0",
        "added_tokens": added_tokens,
        "normalizer": {"type": "Sequence", "normalizers": []},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": "\\p{N}{1,3}"}, "behavior": "Isolated", "invert": False},
                {
                    "type": "Split",
                    "pattern": {"Regex": "[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+"},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "Split",
                    "pattern": {
                        "Regex": "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"
                    },
                    "behavior": "Isolated",
                    "invert": False,
                },
                {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
            ],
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
    return doc, id_to_text


def build_compressed_token_map(id_to_text: list[str], raw_vocab_by_id: dict[int, str]) -> tuple[list[int], int]:
    """Exact mirror of build_compressed_token_map in inference/engram.py."""
    sentinel = "\ue000"
    ws_re = re.compile(r"[ \t\r\n]+")
    key_to_new: dict[str, int] = {}
    lookup = [0] * len(id_to_text)
    for tid, text in enumerate(id_to_text):
        if "\ufffd" in text:
            key = raw_vocab_by_id[tid]
        else:
            s = unicodedata.normalize("NFKC", text)
            s = unicodedata.normalize("NFD", s)
            s = "".join(c for c in s if unicodedata.category(c) != "Mn")
            s = s.lower()
            s = ws_re.sub(" ", s)
            if s == " ":
                s = sentinel
            s = s.strip()
            s = s.replace(sentinel, " ")
            key = s if s else text
        if key not in key_to_new:
            key_to_new[key] = len(key_to_new)
        lookup[tid] = key_to_new[key]
    return lookup, len(key_to_new)


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29):
        if n == p:
            return True
        if n % p == 0:
            return False
    d = 31
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def find_next_prime(start: int, seen: set[int]) -> int:
    c = start + 1
    while not is_prime(c) or c in seen:
        c += 1
    return c


def fast_round_ue8m0(x: torch.Tensor) -> torch.Tensor:
    """Matches fast_round_scale in inference/kernel.py -> float8_e8m0fnu."""
    bits = x.float().view(torch.int32)
    exp = (bits >> 23) & 0xFF
    man = bits & ((1 << 23) - 1)
    code = (exp + (man != 0).to(torch.int32)).clamp(0, 254).to(torch.uint8)
    return code.view(torch.float8_e8m0fnu)


def e8m0_to_f32(s: torch.Tensor) -> torch.Tensor:
    return s.float()


def quant_e2m1_codes(x: torch.Tensor) -> torch.Tensor:
    """Round float32 tensor in [-6, 6] to 4-bit E2M1 codes (uint8 0..15), ties to even."""
    sign = (x < 0).to(torch.uint8) << 3
    mag = x.abs()
    code = torch.full_like(sign, 7)
    code = torch.where(mag <= 5.0, torch.tensor(6, dtype=torch.uint8), code)
    code = torch.where(mag < 3.5, torch.tensor(5, dtype=torch.uint8), code)
    code = torch.where(mag <= 2.5, torch.tensor(4, dtype=torch.uint8), code)
    code = torch.where(mag < 1.75, torch.tensor(3, dtype=torch.uint8), code)
    code = torch.where(mag <= 1.25, torch.tensor(2, dtype=torch.uint8), code)
    code = torch.where(mag < 0.75, torch.tensor(1, dtype=torch.uint8), code)
    code = torch.where(mag <= 0.25, torch.tensor(0, dtype=torch.uint8), code)
    return sign | code


def quantize_fp8_block2d(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [R, C] float32 matrix to 2D [32, 32] F8_E4M3 + F8_E8M0."""
    r, c = w.shape
    tiles = w.view(r // 32, 32, c // 32, 32).transpose(1, 2)
    amax = tiles.abs().amax(dim=(2, 3)).clamp(min=1e-4)
    scale = fast_round_ue8m0(amax / 448.0)
    sf = scale.float()[:, :, None, None]
    q = (tiles / sf).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    q = q.transpose(1, 2).contiguous().view(r, c)
    return q, scale


def quantize_mxfp4(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [R, C] float32 matrix to 1x32 MXFP4 packed I8 [R, C/2] + F8_E8M0 [R, C/32]."""
    r, c = w.shape
    blocks = w.view(r, c // 32, 32)
    amax = blocks.abs().amax(dim=-1).clamp(min=6.0 * (2.0**-126))
    scale = fast_round_ue8m0(amax / 6.0)
    sf = scale.float().unsqueeze(-1)
    codes = quant_e2m1_codes((blocks / sf).clamp(-6.0, 6.0)).view(r, c // 2, 2)
    packed = (codes[..., 0] | (codes[..., 1] << 4)).view(torch.int8).contiguous()
    return packed, scale


def quantize_mxfp8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [R, C] float32 matrix to 1x32 MXFP8 F8_E4M3 [R, C] + F8_E8M0 [R, C/32]."""
    r, c = w.shape
    blocks = w.view(r, c // 32, 32)
    amax = blocks.abs().amax(dim=-1).clamp(min=1e-4)
    scale = fast_round_ue8m0(amax / 448.0)
    sf = scale.float().unsqueeze(-1)
    q = (blocks / sf).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(r, c)
    return q, scale


def act_quant_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Block-32 FP8 UE8M0 activation quantization matching kernel.py:act_quant."""
    blocks = x.float().view(*x.shape[:-1], x.shape[-1] // 32, 32)
    amax = blocks.abs().amax(dim=-1).clamp(min=1e-4)
    scale = fast_round_ue8m0(amax / 448.0)
    q = (blocks / scale.float().unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.view_as(x), scale


def act_quant_fp8_deq(x: torch.Tensor) -> torch.Tensor:
    q, s = act_quant_fp8(x)
    return (q.float().view(*x.shape[:-1], x.shape[-1] // 32, 32) * s.float().unsqueeze(-1)).view_as(x)


def act_quant_fp4_deq(x: torch.Tensor, block_size: int, use_e4m3_scale: bool) -> torch.Tensor:
    blocks = x.float().view(*x.shape[:-1], x.shape[-1] // block_size, block_size)
    if use_e4m3_scale:
        amax = blocks.abs().amax(dim=-1).clamp(min=6.0 * (2.0**-9))
        sf = (amax / 6.0).to(torch.float8_e4m3fn).float()
    else:
        amax = blocks.abs().amax(dim=-1).clamp(min=6.0 * (2.0**-126))
        sf = fast_round_ue8m0(amax / 6.0).float()
    codes = quant_e2m1_codes((blocks / sf.unsqueeze(-1)).clamp(-6.0, 6.0)).long()
    return (FP4_TABLE[codes] * sf.unsqueeze(-1)).view_as(x)


def fp8_linear(x: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor) -> torch.Tensor:
    r, c = w_q.shape
    x_deq = act_quant_fp8_deq(x)
    w_deq = (w_q.float().view(r // 32, 32, c // 32, 32) * w_s.float()[:, None, :, None]).view(r, c)
    return F.linear(x_deq, w_deq)


def mxfp4_linear(x: torch.Tensor, w_i8: torch.Tensor, w_s: torch.Tensor) -> torch.Tensor:
    r = w_i8.size(0)
    c = w_i8.size(1) * 2
    x_deq = act_quant_fp8_deq(x)
    u = w_i8.view(torch.uint8)
    lo = FP4_TABLE[(u & 0x0F).long()]
    hi = FP4_TABLE[((u >> 4) & 0x0F).long()]
    w_vals = torch.stack([lo, hi], dim=-1).view(r, c // 32, 32)
    w_deq = (w_vals * w_s.float().unsqueeze(-1)).view(r, c)
    return F.linear(x_deq, w_deq)


def rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * w.float()


def hc_split_sinkhorn(mixes: torch.Tensor, scale: torch.Tensor, base: torch.Tensor, hc: int, iters: int, eps: float):
    pre = torch.sigmoid(mixes[..., :hc] * scale[0] + base[:hc]) + eps
    post = 2.0 * torch.sigmoid(mixes[..., hc : 2 * hc] * scale[1] + base[hc : 2 * hc])
    comb = (mixes[..., 2 * hc :] * scale[2] + base[2 * hc :]).unflatten(-1, (hc, hc))
    comb = comb.softmax(dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


def precompute_freqs(dim: int, seqlen: int, orig_seq: int, base: float, factor: float, bf: float, bs: float):
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if orig_seq > 0:
        def cdim(rot):
            return dim * math.log(orig_seq / (rot * 2 * math.pi)) / (2 * math.log(base))
        low = max(math.floor(cdim(bf)), 0)
        high = min(math.ceil(cdim(bs)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1.0 - ramp
        freqs = freqs / factor * (1.0 - smooth) + freqs * smooth
    angles = torch.outer(torch.arange(seqlen, dtype=torch.float32), freqs)
    return freqs, torch.polar(torch.ones_like(angles), angles)


def apply_rope(x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    c = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    fc = freqs_cis.conj() if inverse else freqs_cis
    fc = fc.view(1, c.size(-1))
    return torch.view_as_real(c * fc).flatten(-2)


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: {sys.argv[0]} <fixtures_dir>")
    out_dir = Path(sys.argv[1]) / "tiny-deepseek-v41"
    out_dir.mkdir(parents=True, exist_ok=True)

    tok_doc, id_to_text = build_tiny_tokenizer()
    raw_vocab_by_id = {tid: tok for tok, tid in tok_doc["model"]["vocab"].items()}
    for e in tok_doc["added_tokens"]:
        raw_vocab_by_id[e["id"]] = e["content"]
    token_map, compressed_vocab_size = build_compressed_token_map(id_to_text, raw_vocab_by_id)

    # Engram prime table for layer 1: max_ngram=3, n_heads=2, engram_vocab_size=16 -> 17+19+23+29 = 88 rows.
    seen: set[int] = set()
    engram_primes = []
    for _ in range(2):
        cur = 15
        for _ in range(2):
            cur = find_next_prime(cur, seen)
            seen.add(cur)
            engram_primes.append(cur)
    engram_offsets = np.cumsum([0, *engram_primes[:-1]]).tolist()
    engram_rows = sum(engram_primes)
    assert engram_rows == 88

    max_long = np.iinfo(np.int64).max
    bound = max(1, (max_long // compressed_vocab_size) // 2)
    engram_mult = (np.random.default_rng(10007 * 1).integers(0, bound, size=(3,), dtype=np.int64) * 2 + 1).tolist()

    cfg = {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "dtype": "bfloat16",
        "bos_token_id": 0,
        "eos_token_id": 1,
        "pad_token_id": 2,
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
        },
        "text_config": {
            "model_type": "deepseek_v41_text",
            "vocab_size": 264,
            "hidden_size": 32,
            "moe_intermediate_size": 32,
            "num_hidden_layers": 5,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "head_dim": 32,
            "qk_rope_head_dim": 8,
            "q_lora_rank": 32,
            "o_lora_rank": 32,
            "o_groups": 2,
            "hidden_act": "silu",
            "swiglu_limit": 10.0,
            "rms_norm_eps": 1e-20,
            "attention_bias": False,
            "attention_dropout": 0.0,
            "tie_word_embeddings": False,
            "max_position_embeddings": 128,
            "rope_theta": 10000,
            "rope_scaling": {
                "rope_type": "yarn",
                "factor": 4,
                "beta_fast": 32,
                "beta_slow": 1,
                "original_max_position_embeddings": 32,
            },
            "n_routed_experts": 6,
            "n_shared_experts": 1,
            "num_experts_per_tok": 2,
            "scoring_func": "sqrtsoftplus",
            "topk_method": "noaux_tc",
            "norm_topk_prob": True,
            "routed_scaling_factor": 1.5,
            "sliding_window": 8,
            "compress_ratios": [0, 2, 2, 1, 1],
            "compress_rope_theta": 160000,
            "kv_source_layer_ids": [1, 3],
            "index_source_layer_ids": [1, 3, 4],
            "index_n_heads": 2,
            "index_head_dim": 32,
            "index_topk": 4,
            "candidate_source_layer_id": 3,
            "candidate_topk_blocks": 2,
            "candidate_block_size": 2,
            "hc_mult": 4,
            "hc_sinkhorn_iters": 20,
            "hc_eps": 1e-6,
            "engram_layer_ids": [1],
            "engram_num_embeddings": [engram_rows],
            "engram_max_ngram_size": 3,
            "engram_vocab_size": 16,
            "engram_n_heads": 2,
            "engram_head_dim": 32,
            "engram_pad_token_id": 2,
            "engram_compressed_vocab_size": compressed_vocab_size,
            "num_nextn_predict_layers": 0,
        },
    }

    g = torch.Generator().manual_seed(SEED)
    def randn(*shape, std=0.2):
        return torch.randn(*shape, generator=g, dtype=torch.float32) * std

    tensors: dict[str, torch.Tensor] = {}
    def put_bf16(name, t):
        tensors[name] = t.to(torch.bfloat16)
    def put_fp8(prefix, t):
        q, s = quantize_fp8_block2d(t)
        tensors[f"{prefix}.weight"] = q
        tensors[f"{prefix}.scale"] = s
    def put_fp4(prefix, t):
        q, s = quantize_mxfp4(t)
        tensors[f"{prefix}.weight"] = q
        tensors[f"{prefix}.scale"] = s

    H, D, RD, QL, OL, OG, NH, INTER, NE, HC = 32, 32, 8, 32, 32, 2, 4, 32, 6, 4
    put_bf16("embed.weight", randn(264, H, std=0.5))
    put_bf16("norm.weight", 1.0 + randn(H, std=0.05))
    put_bf16("head.weight", randn(264, H, std=0.3))

    for l in range(5):
        p = f"layers.{l}"
        put_bf16(f"{p}.attn_norm.weight", 1.0 + randn(H, std=0.05))
        put_bf16(f"{p}.ffn_norm.weight", 1.0 + randn(H, std=0.05))
        tensors[f"{p}.attn.attn_sink"] = randn(NH, std=0.5)
        put_bf16(f"{p}.attn.q_norm.weight", 1.0 + randn(QL, std=0.05))
        put_bf16(f"{p}.attn.kv_norm.weight", 1.0 + randn(D, std=0.05))
        put_fp8(f"{p}.attn.wq_a", randn(QL, H))
        put_fp8(f"{p}.attn.wq_b", randn(NH * D, QL))
        put_fp8(f"{p}.attn.wkv", randn(D, H))
        put_fp8(f"{p}.attn.wo_a", randn(OG * OL, (NH // OG) * D))
        put_fp8(f"{p}.attn.wo_b", randn(H, OG * OL))
        if l in (1, 3):
            put_bf16(f"{p}.attn.compressor.norm.weight", 1.0 + randn(D, std=0.05))
            put_bf16(f"{p}.attn.compressor.wkv.weight", randn(D, H))
            if l == 1:
                put_bf16(f"{p}.attn.compressor.wgate.weight", randn(D, H))
        if l in (1, 3, 4):
            put_fp8(f"{p}.attn.indexer.wq_b", randn(2 * 32, QL))
            put_bf16(f"{p}.attn.indexer.weights_proj.weight", randn(2, H))
            if l in (1, 3):
                put_bf16(f"{p}.attn.indexer.wk.weight", randn(32, D))
                put_bf16(f"{p}.attn.indexer.k_norm.weight", 1.0 + randn(32, std=0.05))
        put_bf16(f"{p}.ffn.gate.weight", randn(NE, H, std=0.5))
        tensors[f"{p}.ffn.gate.bias"] = randn(NE, std=0.2)
        put_fp8(f"{p}.ffn.shared_experts.w1", randn(INTER, H))
        put_fp8(f"{p}.ffn.shared_experts.w2", randn(H, INTER))
        put_fp8(f"{p}.ffn.shared_experts.w3", randn(INTER, H))
        for e in range(NE):
            put_fp4(f"{p}.ffn.experts.{e}.w1", randn(INTER, H))
            put_fp4(f"{p}.ffn.experts.{e}.w2", randn(H, INTER))
            put_fp4(f"{p}.ffn.experts.{e}.w3", randn(INTER, H))
        for sub in ("attn", "ffn"):
            tensors[f"{p}.hc_{sub}_fn"] = randn(24, HC * H, std=0.1)
            tensors[f"{p}.hc_{sub}_base"] = randn(24, std=0.2)
            tensors[f"{p}.hc_{sub}_scale"] = torch.tensor([0.5, 0.5, 0.5], dtype=torch.float32)

    eq, es = quantize_mxfp8(randn(engram_rows, 32, std=0.3))
    tensors["layers.1.engram.embed.weight"] = eq
    tensors["layers.1.engram.embed.scale"] = es
    put_fp8("layers.1.engram.wkv", randn((HC + 1) * H, 4 * 32))
    put_bf16("layers.1.engram.k_weight", 1.0 + randn(HC, H, std=0.05))
    put_bf16("layers.1.engram.q_weight", 1.0 + randn(HC, H, std=0.05))

    # Pre-dequantize wo_a to BF16 once, matching convert.py:157-173.
    wo_a_bf16 = {}
    for l in range(5):
        wq = tensors[f"layers.{l}.attn.wo_a.weight"]
        ws = tensors[f"layers.{l}.attn.wo_a.scale"]
        r, c = wq.shape
        wo_a_bf16[l] = (wq.float().view(r // 32, 32, c // 32, 32) * ws.float()[:, None, :, None]).view(r, c).bfloat16().float()

    # Run token-by-token reference forward pass for prompt + 4 greedy decode steps.
    _, freqs_base = precompute_freqs(RD, 128, 0, 10000.0, 4.0, 32.0, 1.0)
    yarn_freqs, freqs_comp = precompute_freqs(RD, 128, 32, 160000.0, 4.0, 32.0, 1.0)

    prompt = [0, 259, 75, 104, 111, 111, 114, 35, 52, 53, 54, 55, 260, 262]  # 14 tokens (> sliding_window=8!)
    window_kv = [torch.zeros(8, D) for _ in range(5)]
    comp_kv_state = {1: torch.zeros(2, D)}
    comp_score_state = {1: torch.full((2, D), -math.inf)}
    compress_kv = {1: torch.zeros(64, D), 3: torch.zeros(128, D)}
    index_k = {1: torch.zeros(64, 32), 3: torch.zeros(128, 32)}
    history: list[int] = []
    pad_comp = token_map[2]

    kernel_golden = {}

    def step_token(tid: int, pos: int, record_kernels: bool = False) -> torch.Tensor:
        history.append(token_map[tid])
        # Engram hashes for layer 1.
        toks = []
        blocked = False
        for shift in range(3):
            if pos < shift:
                blocked = True
            else:
                src = history[pos - shift]
                if src == -1:
                    blocked = True
                if not blocked:
                    toks.append(src)
                    continue
            toks.append(pad_comp)
        rolling = toks[0] * engram_mult[0]
        hids = []
        for ni in range(2):
            rolling ^= toks[ni + 1] * engram_mult[ni + 1]
            for h_idx in range(2):
                col = ni * 2 + h_idx
                hids.append(int(rolling % engram_primes[col]) + engram_offsets[col])

        h = tensors["embed.weight"][tid].float().unsqueeze(0).repeat(HC, 1)  # [HC, H]
        pre_mix = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)

        shared_compress_kv = None
        shared_index_k = None
        shared_topk = None
        shared_candidates = None
        ratios = [0, 2, 2, 1, 1]

        for l in range(5):
            p = f"layers.{l}"
            if l == 1:
                ev = tensors["layers.1.engram.embed.weight"][hids].float()
                es_r = tensors["layers.1.engram.embed.scale"][hids].float()
                gathered = (ev.view(4, 1, 32) * es_r.unsqueeze(-1)).view(4 * 32)
                kv = fp8_linear(gathered, tensors["layers.1.engram.wkv.weight"], tensors["layers.1.engram.wkv.scale"])
                key = kv[: HC * H].view(HC, H)
                val = kv[HC * H :]
                qw = tensors["layers.1.engram.q_weight"].float()
                kw = tensors["layers.1.engram.k_weight"].float()
                rstd = torch.rsqrt(h.square().mean(-1) + 1e-20) * torch.rsqrt(key.square().mean(-1) + 1e-20)
                dot = (h * (qw * kw) * key).sum(-1) * rstd * (H**-0.5)
                gate = torch.sigmoid(torch.copysign(dot.abs().clamp(min=1e-6).sqrt(), dot))
                h_after = h + gate.unsqueeze(-1) * val.unsqueeze(0)
                if record_kernels:
                    kernel_golden["engram"] = {
                        "pos": pos,
                        "history": list(history),
                        "hash_ids": hids,
                        "gathered": gathered.tolist(),
                        "x_in": h.flatten().tolist(),
                        "kv": kv.tolist(),
                        "x_out": h_after.flatten().tolist(),
                    }
                h = h_after

            # Attention sub-block
            res = h.clone()
            flat = h.flatten()
            rsqrt = torch.rsqrt(flat.square().mean() + 1e-20)
            mixes = F.linear(flat, tensors[f"{p}.hc_attn_fn"]) * rsqrt
            attn_pre, attn_post, attn_comb = hc_split_sinkhorn(
                mixes, tensors[f"{p}.hc_attn_scale"], tensors[f"{p}.hc_attn_base"], HC, 20, 1e-6
            )
            x = (pre_mix.unsqueeze(-1) * h).sum(dim=0)
            if record_kernels and l == 0:
                kernel_golden["hc"] = {
                    "x_in": res.flatten().tolist(),
                    "pre_in": pre_mix.tolist(),
                    "pre_out": attn_pre.tolist(),
                    "post_out": attn_post.tolist(),
                    "comb_out": attn_comb.flatten().tolist(),
                    "collapsed": x.tolist(),
                }
            xn = rmsnorm(x, tensors[f"{p}.attn_norm.weight"], 1e-20)

            ratio = ratios[l]
            fc = freqs_comp if ratio > 0 else freqs_base
            qr = rmsnorm(
                fp8_linear(xn, tensors[f"{p}.attn.wq_a.weight"], tensors[f"{p}.attn.wq_a.scale"]),
                tensors[f"{p}.attn.q_norm.weight"],
                1e-20,
            )
            q = fp8_linear(qr, tensors[f"{p}.attn.wq_b.weight"], tensors[f"{p}.attn.wq_b.scale"]).view(NH, D)
            q = torch.cat([q[:, :-RD], apply_rope(q[:, -RD:], fc[pos : pos + 1], False)], dim=-1)

            wkv = rmsnorm(
                fp8_linear(xn, tensors[f"{p}.attn.wkv.weight"], tensors[f"{p}.attn.wkv.scale"]),
                tensors[f"{p}.attn.kv_norm.weight"],
                1e-20,
            )
            wkv = torch.cat([wkv[:-RD], apply_rope(wkv[-RD:].unsqueeze(0), fc[pos : pos + 1], False).squeeze(0)], dim=-1)
            wkv = act_quant_fp8_deq(wkv)
            window_kv[l][pos % 8] = wkv
            oldest = pos % 8 + 1
            win_idxs = [s if s <= pos else -1 for s in list(range(oldest, 8)) + list(range(oldest))]

            kv_all = window_kv[l]
            all_idxs = list(win_idxs)
            if ratio > 0:
                comp_len = (pos + 1) // ratio
                latent = None
                if l in (1, 3):
                    if ratio == 1:
                        latent = rmsnorm(
                            F.linear(xn, tensors[f"{p}.attn.compressor.wkv.weight"].float()),
                            tensors[f"{p}.attn.compressor.norm.weight"],
                            1e-20,
                        )
                    else:
                        slot = pos % ratio
                        comp_kv_state[l][slot] = F.linear(xn, tensors[f"{p}.attn.compressor.wkv.weight"].float())
                        comp_score_state[l][slot] = F.linear(xn, tensors[f"{p}.attn.compressor.wgate.weight"].float())
                        if (pos + 1) % ratio == 0:
                            pooled = (comp_kv_state[l] * comp_score_state[l].softmax(dim=0)).sum(dim=0)
                            latent = rmsnorm(pooled, tensors[f"{p}.attn.compressor.norm.weight"], 1e-20)
                    shared_compress_kv = compress_kv[l]

                if l in (1, 3, 4):
                    if l in (1, 3) and latent is not None:
                        k_idx = rmsnorm(
                            F.linear(latent, tensors[f"{p}.attn.indexer.wk.weight"].float()),
                            tensors[f"{p}.attn.indexer.k_norm.weight"],
                            1e-20,
                        )
                        fpos = pos + 1 - ratio
                        k_idx = torch.cat(
                            [k_idx[:-RD], apply_rope(k_idx[-RD:].unsqueeze(0), fc[fpos : fpos + 1], False).squeeze(0)],
                            dim=-1,
                        )
                        k_idx = act_quant_fp4_deq(k_idx, 32, False)
                        index_k[l][pos // ratio] = k_idx
                    if l in (1, 3):
                        shared_index_k = index_k[l]
                    if comp_len == 0:
                        shared_topk = []
                    else:
                        iq = fp8_linear(
                            qr, tensors[f"{p}.attn.indexer.wq_b.weight"], tensors[f"{p}.attn.indexer.wq_b.scale"]
                        ).view(2, 32)
                        iq = torch.cat([iq[:, :-RD], apply_rope(iq[:, -RD:], fc[pos : pos + 1], False)], dim=-1)
                        iq = act_quant_fp4_deq(iq, 32, False)
                        iw = F.linear(xn, tensors[f"{p}.attn.indexer.weights_proj.weight"].float()) * (
                            (32**-0.5) * (2**-0.5)
                        )
                        ik = shared_index_k[:comp_len]
                        iscore = (torch.einsum("hd,td->ht", iq, ik).relu() * iw.unsqueeze(-1)).sum(dim=0)
                        if l == 3:
                            # select_candidate_blocks (block_size=2, topk_blocks=2)
                            pad_n = (-comp_len) % 2
                            bs = F.pad(iscore, (0, pad_n), value=-math.inf).view(-1, 2).amax(dim=-1)
                            bs[(comp_len - 1) // 2] = math.inf
                            top_b_idx = torch.argsort(bs, descending=True, stable=True)[: min(2, bs.numel())]
                            top_b_val = bs[top_b_idx]
                            keep_b = torch.zeros_like(bs, dtype=torch.bool)
                            keep_b[top_b_idx[top_b_val > -math.inf]] = True
                            shared_candidates = keep_b.repeat_interleave(2)[:comp_len]
                        elif l == 4:
                            iscore = iscore.masked_fill(~shared_candidates, -math.inf)
                        k_top = min(4, comp_len)
                        t_idxs = torch.argsort(iscore, descending=True, stable=True)[:k_top].sort().values
                        shared_topk = [int(i) + 8 if iscore[int(i)] > -math.inf else -1 for i in t_idxs]
                        if record_kernels and l == 4:
                            kernel_golden["indexer_l4"] = {
                                "pos": pos,
                                "comp_len": comp_len,
                                "candidates": shared_candidates.tolist(),
                                "topk_idxs": shared_topk,
                            }
                if latent is not None:
                    fpos = pos + 1 - ratio
                    lat_r = torch.cat(
                        [latent[:-RD], apply_rope(latent[-RD:].unsqueeze(0), fc[fpos : fpos + 1], False).squeeze(0)],
                        dim=-1,
                    )
                    lat_r = act_quant_fp4_deq(lat_r, 16, True)
                    compress_kv[l][pos // ratio] = lat_r
                kv_all = torch.cat([kv_all, shared_compress_kv[:comp_len]], dim=0)
                all_idxs = all_idxs + shared_topk

            # sparse_attn
            scale = D**-0.5
            sink = tensors[f"{p}.attn.attn_sink"].float()
            o = torch.zeros(NH, D)
            for hh in range(NH):
                max_s = -1e30
                sc_list = []
                for idx in all_idxs:
                    if idx < 0:
                        sc_list.append(-math.inf)
                    else:
                        sv = float((q[hh] * kv_all[idx]).sum()) * scale
                        sc_list.append(sv)
                        if sv > max_s:
                            max_s = sv
                sum_e = math.exp(float(sink[hh]) - max_s)
                for idx, sv in zip(all_idxs, sc_list):
                    if idx < 0:
                        continue
                    pe = math.exp(sv - max_s)
                    sum_e += pe
                    o[hh] += pe * kv_all[idx]
                o[hh] /= sum_e
            # Inverse RoPE on o[..., -RD:]
            o = torch.cat([o[:, :-RD], apply_rope(o[:, -RD:], fc[pos : pos + 1], True)], dim=-1)
            o_q = act_quant_fp8_deq(o.view(OG, -1))
            wo_a_g = wo_a_bf16[l].view(OG, OL, -1)
            og_out = torch.einsum("gd,grd->gr", o_q, wo_a_g).flatten()
            attn_out = fp8_linear(og_out, tensors[f"{p}.attn.wo_b.weight"], tensors[f"{p}.attn.wo_b.scale"])

            h = attn_post.unsqueeze(-1) * attn_out.unsqueeze(0) + torch.sum(
                attn_comb.unsqueeze(-1) * res.unsqueeze(1), dim=0
            )
            if record_kernels and l == 0:
                kernel_golden["hc"]["attn_out"] = attn_out.tolist()
                kernel_golden["hc"]["post_applied"] = h.flatten().tolist()

            # FFN / MoE sub-block
            res = h.clone()
            flat = h.flatten()
            rsqrt = torch.rsqrt(flat.square().mean() + 1e-20)
            mixes = F.linear(flat, tensors[f"{p}.hc_ffn_fn"]) * rsqrt
            ffn_pre, ffn_post, ffn_comb = hc_split_sinkhorn(
                mixes, tensors[f"{p}.hc_ffn_scale"], tensors[f"{p}.hc_ffn_base"], HC, 20, 1e-6
            )
            x = (attn_pre.unsqueeze(-1) * h).sum(dim=0)
            xn = rmsnorm(x, tensors[f"{p}.ffn_norm.weight"], 1e-20)

            g_logits = F.linear(xn, tensors[f"{p}.ffn.gate.weight"].float())
            g_scores = F.softplus(g_logits).sqrt()
            g_bias = tensors[f"{p}.ffn.gate.bias"].float()
            e_idxs = (g_scores + g_bias).topk(2).indices.sort().values
            e_w = g_scores[e_idxs]
            e_w = (e_w / (e_w.sum() + 1e-20)) * 1.5

            ffn_out = torch.zeros(H)
            for ei, ew in zip(e_idxs.tolist(), e_w.tolist()):
                g1 = mxfp4_linear(xn, tensors[f"{p}.ffn.experts.{ei}.w1.weight"], tensors[f"{p}.ffn.experts.{ei}.w1.scale"])
                u3 = mxfp4_linear(xn, tensors[f"{p}.ffn.experts.{ei}.w3.weight"], tensors[f"{p}.ffn.experts.{ei}.w3.scale"])
                act = F.silu(g1.clamp(max=10.0)) * u3.clamp(-10.0, 10.0) * ew
                ffn_out += mxfp4_linear(act, tensors[f"{p}.ffn.experts.{ei}.w2.weight"], tensors[f"{p}.ffn.experts.{ei}.w2.scale"])
            sg1 = fp8_linear(xn, tensors[f"{p}.ffn.shared_experts.w1.weight"], tensors[f"{p}.ffn.shared_experts.w1.scale"])
            su3 = fp8_linear(xn, tensors[f"{p}.ffn.shared_experts.w3.weight"], tensors[f"{p}.ffn.shared_experts.w3.scale"])
            sact = F.silu(sg1.clamp(max=10.0)) * su3.clamp(-10.0, 10.0)
            ffn_out += fp8_linear(sact, tensors[f"{p}.ffn.shared_experts.w2.weight"], tensors[f"{p}.ffn.shared_experts.w2.scale"])
            if record_kernels and l == 0:
                kernel_golden["moe_l0"] = {
                    "x_in": xn.tolist(),
                    "chosen_experts": e_idxs.tolist(),
                    "chosen_weights": e_w.tolist(),
                    "y_out": ffn_out.tolist(),
                }

            h = ffn_post.unsqueeze(-1) * ffn_out.unsqueeze(0) + torch.sum(
                ffn_comb.unsqueeze(-1) * res.unsqueeze(1), dim=0
            )
            pre_mix = ffn_pre

        h_final = (pre_mix.unsqueeze(-1) * h).sum(dim=0)
        h_norm = rmsnorm(h_final, tensors["norm.weight"], 1e-20)
        return F.linear(h_norm, tensors["head.weight"].float())

    # Prefill prompt, recording kernel vectors on the last prompt token (pos = 13).
    last_logits = None
    for pos, tid in enumerate(prompt):
        last_logits = step_token(tid, pos, record_kernels=(pos == len(prompt) - 1))

    steps = []
    next_pos = len(prompt)
    for _ in range(4):
        log_probs = F.log_softmax(last_logits, dim=-1)
        top_vals, top_ids = log_probs.topk(5)
        pick = int(top_ids[0])
        steps.append({"token": pick, "top_ids": top_ids.tolist(), "top_logprobs": top_vals.tolist()})
        last_logits = step_token(pick, next_pos, record_kernels=False)
        next_pos += 1

    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (out_dir / "tokenizer.json").write_text(json.dumps(tok_doc, indent=1) + "\n")
    save_file(tensors, str(out_dir / "model.safetensors"))

    golden = {
        "reference_dtype": "f32",
        "seed": SEED,
        "compressed_vocab_size": compressed_vocab_size,
        "engram_primes": engram_primes,
        "engram_offsets": engram_offsets,
        "engram_multipliers": engram_mult,
        "yarn_inv_freqs": yarn_freqs.tolist(),
        "prompt": prompt,
        "steps": steps,
        "kernels": kernel_golden,
    }
    (out_dir / "golden.json").write_text(json.dumps(golden, indent=2) + "\n")
    st_bytes = (out_dir / "model.safetensors").stat().st_size
    print(f"wrote {out_dir} (model.safetensors = {st_bytes} bytes, steps = {[s['token'] for s in steps]})")


if __name__ == "__main__":
    main()
