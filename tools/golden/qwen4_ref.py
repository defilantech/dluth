"""Generate the tiny Qwen4 fixture, its reference vectors, and the real-checkpoint golden.

Test tooling only. Nothing here is part of the engine.

Usage:
    python -I qwen4_ref.py <fixtures_dir>
    python -I qwen4_ref.py vision <fixtures_dir>
    python -I qwen4_ref.py greedy <model_dir> <fixtures_dir>

The first form (also spelled `tiny`) writes tests/fixtures/tiny-qwen4/:
config.json, tokenizer.json, model.safetensors and golden.json. It needs
transformers 5.26.0 (the first release with `qwen4_moe`) and torch.

The second form records a short greedy run of the real BF16 Qwen4-35B-A3B
checkpoint into tests/fixtures/qwen4-35b-a3b-greedy.json. It reads the text
model only and needs the checkpoint directory. The reference is run in BF16,
so the recording also carries how far the reference differs from itself
between a whole-sequence pass and its own decode path.

The tiny model is seeded, so running the script again reproduces every
committed file. The golden vectors are recorded from the reference itself,
never from the Rust formulas. Weights are rounded to BF16 once, then loaded
back as f32, so the reference and the Rust kernels see exactly the same values.
"""
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import Qwen4MoeConfig, Qwen4MoeForCausalLM, Qwen4MoeForConditionalGeneration, Qwen4MoeTextConfig, Qwen4MoeVisionConfig
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_compression_mask
import transformers.models.qwen4_moe.modeling_qwen4_moe as q4

SEED = 1234
SEQ = 26
RATIO = 4
BUDGET = 16
SHARDS = 4
EOS = 1
# tiny-qwen3's tokenizer has 256 base ids and four added tokens (max id 259);
# the fixture embedding covers every id the copied tokenizer can emit.
VOCAB = 260
TOP = 5


def tiny_config() -> Qwen4MoeTextConfig:
    return Qwen4MoeTextConfig(
        vocab_size=VOCAB,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        hidden_act="silu",
        max_position_embeddings=128,
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
        attention_bias=False,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "mrope_interleaved": True,
            "mrope_section": [1, 1, 0],
            "partial_rotary_factor": 0.25,
        },
        linear_conv_kernel_dim=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_experts_per_tok=2,
        num_experts=8,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        bos_token_id=EOS,
        eos_token_id=EOS,
        hc_count=4,
        hc_lowrank=8,
        ple_layer_ids=[2],
        ple_embed_dim=16,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=4,
        ngram_vocab_size_base=100,
        make_ngram_vocab_size_divisible_by=8,
        seed=SEED,
        split_ngram_parts=SHARDS,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        indexer_budget=BUDGET,
        indexer_compress_ratio=RATIO,
        output_gate_type="sigmoid",
    )


def config_json(cfg: Qwen4MoeTextConfig) -> dict:
    text = cfg.to_dict()
    # The checkpoint spells the indexed layers "full_attention"; the slice-1
    # loader accepts only that name. The reference has already normalized it.
    text["layer_types"] = ["full_attention" if t == "indexed_attention" else t for t in text["layer_types"]]
    text["model_type"] = "qwen4_moe_text"
    # The reference keeps these inside rope_parameters or omits them, but the
    # loader requires a text-level copy.
    text["partial_rotary_factor"] = cfg.rope_parameters["partial_rotary_factor"]
    text["mamba_ssm_dtype"] = "float32"
    return {"model_type": "qwen4_moe", "text_config": text}


def rounded_weights(lm: Qwen4MoeForCausalLM) -> dict:
    """Round every floating weight to BF16 once and load it back as f32."""
    raw = {k: v.detach().clone() for k, v in lm.state_dict().items()}
    bf16 = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in raw.items()}
    lm.load_state_dict(bf16, strict=True)
    return bf16


def fixture_weights(bf16: dict) -> dict:
    out = {}
    for k, v in bf16.items():
        # The released checkpoint nests the text model under model.language_model.
        name = "model.language_model." + k[6:] if k.startswith("model.") else k
        out[name] = v.contiguous()
    key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight"
    table = out.pop(key)
    rows = table.shape[0] // SHARDS
    for i in range(SHARDS):
        out[f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"] = (
            table[i * rows : (i + 1) * rows].contiguous()
        )
    return out


def flat(t: torch.Tensor) -> list:
    return [float(x) for x in t.detach().reshape(-1).to(torch.float32).tolist()]


def tiny(fixtures: Path) -> None:
    out_dir = fixtures / "tiny-qwen4"
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = tiny_config()
    torch.manual_seed(SEED)
    lm = Qwen4MoeForCausalLM(cfg).float()
    lm.eval()
    # _init_weights leaves the PLE conv and every RMSNorm weight at zero and the
    # GDN dt_bias uniform; randomize them so the vectors exercise those paths.
    with torch.no_grad():
        for module in lm.modules():
            if isinstance(module, q4.Qwen4MoeTextRMSNorm):
                module.weight.normal_(0.0, 0.2)
            elif isinstance(module, q4.Qwen4MoeTextRMSNormGated):
                module.weight.normal_(1.0, 0.2)
            elif isinstance(module, q4.Qwen4MoeTextGatedDeltaNet):
                module.dt_bias.normal_(0.0, 0.5)
            elif isinstance(module, q4.Qwen4MoeTextPLELayer):
                module.conv1d.weight.normal_(0.0, 0.2)
    bf16 = rounded_weights(lm)
    sd = lm.state_dict()

    (out_dir / "config.json").write_text(json.dumps(config_json(cfg), indent=1) + "\n")
    # The tokenizer is reused from tiny-qwen3; its ids reach 259, so VOCAB is 260.
    template = fixtures / "tiny-qwen3" / "tokenizer.json"
    (out_dir / "tokenizer.json").write_text(template.read_text())
    save_file(fixture_weights(bf16), str(out_dir / "model.safetensors"))

    prefix = "model"
    golden = {"config": {"seq": SEQ, "ratio": RATIO, "budget": BUDGET}}

    # Hyper-connections: layer 0's attention mixer and the final mixer.
    hc = lm.model.layers[0].attn_hyper_connection
    mixer = lm.model.hyper_connection_mixer
    torch.manual_seed(11)
    hyper = torch.randn(1, SEQ, cfg.hc_count * cfg.hidden_size)
    y = torch.randn(1, SEQ, cfg.hidden_size)
    with torch.no_grad():
        mixed, hyper_in, injection = hc(hyper)
        injected = hyper_in + (y.unsqueeze(-2) * injection.unsqueeze(-1)).flatten(-2)
        final = mixer(hyper)
    golden["hyperconn"] = {
        "hc_norm": flat(sd[f"{prefix}.layers.0.attn_hyper_connection.hc_norm.weight"]),
        "down": flat(sd[f"{prefix}.layers.0.attn_hyper_connection.input_mix_weight_down.weight"]),
        "up": flat(sd[f"{prefix}.layers.0.attn_hyper_connection.input_mix_weight_up.weight"]),
        "block": flat(sd[f"{prefix}.layers.0.attn_hyper_connection.block_inject_weight.weight"]),
        "mixer_norm": flat(sd[f"{prefix}.hyper_connection_mixer.hc_norm.weight"]),
        "mixer_down": flat(sd[f"{prefix}.hyper_connection_mixer.input_mix_weight_down.weight"]),
        "mixer_up": flat(sd[f"{prefix}.hyper_connection_mixer.input_mix_weight_up.weight"]),
        "hyper": flat(hyper),
        "y": flat(y),
        "mixed": flat(mixed),
        "injection": flat(injection),
        "injected": flat(injected),
        "final": flat(final),
    }

    # PLE: capture the reference's n-gram ids and its embedding output.
    ple = lm.model.layers[1].ple
    tokens = torch.tensor([[3, 5, 8, 2, 9, 4, 6, EOS, 7, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26]])
    captured = {}

    def capture_ids(_module, args):
        captured["rows"] = args[0].detach().clone()

    handle = ple.ple_embedding.ngram_embedding.register_forward_pre_hook(capture_ids)
    with torch.no_grad():
        embedding = ple.ple_embedding(tokens, None)
        ple_out = ple(hyper, tokens, None, conv_mask=None)
    handle.remove()
    table = sd[f"{prefix}.layers.1.ple.ple_embedding.ngram_embedding.weight"]
    rows_per_shard = table.shape[0] // SHARDS
    golden["ple"] = {
        "key_proj": flat(sd[f"{prefix}.layers.1.ple.key_proj.weight"]),
        "value_proj": flat(sd[f"{prefix}.layers.1.ple.value_proj.weight"]),
        "norm_key": flat(sd[f"{prefix}.layers.1.ple.norm_key.weight"]),
        "norm_query": flat(sd[f"{prefix}.layers.1.ple.norm_query.weight"]),
        "norm_conv": flat(sd[f"{prefix}.layers.1.ple.norm_conv.weight"]),
        "conv": flat(sd[f"{prefix}.layers.1.ple.conv1d.weight"]),
        "multipliers": [int(x) for x in sd[f"{prefix}.layers.1.ple.ple_embedding.layer_multipliers"].tolist()],
        "vocab_sizes": [int(x) for x in sd[f"{prefix}.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes"].tolist()],
        "offsets": [int(x) for x in sd[f"{prefix}.layers.1.ple.ple_embedding.ngram_heads_offsets"].tolist()],
        "shards": [flat(table[i * rows_per_shard : (i + 1) * rows_per_shard]) for i in range(SHARDS)],
        "tokens": [int(x) for x in tokens.reshape(-1).tolist()],
        "hidden": flat(hyper),
        "rows": [int(x) for x in captured["rows"].reshape(-1).tolist()],
        "embedding": flat(embedding),
        "output": flat(ple_out),
    }

    # Gated DeltaNet on layer 0.
    gdn = lm.model.layers[0].linear_attn
    torch.manual_seed(22)
    gdn_in = torch.randn(1, SEQ, cfg.hidden_size)
    with torch.no_grad():
        gdn_out = gdn(gdn_in)
    golden["gdn"] = {
        "in_qkv": flat(sd[f"{prefix}.layers.0.linear_attn.in_proj_qkv.weight"]),
        "in_z": flat(sd[f"{prefix}.layers.0.linear_attn.in_proj_z.weight"]),
        "in_b": flat(sd[f"{prefix}.layers.0.linear_attn.in_proj_b.weight"]),
        "in_a": flat(sd[f"{prefix}.layers.0.linear_attn.in_proj_a.weight"]),
        "conv": flat(sd[f"{prefix}.layers.0.linear_attn.conv1d.weight"]),
        "a_log": flat(sd[f"{prefix}.layers.0.linear_attn.A_log"]),
        "dt_bias": flat(sd[f"{prefix}.layers.0.linear_attn.dt_bias"]),
        "norm": flat(sd[f"{prefix}.layers.0.linear_attn.norm.weight"]),
        "out_proj": flat(sd[f"{prefix}.layers.0.linear_attn.out_proj.weight"]),
        "input": flat(gdn_in),
        "output": flat(gdn_out),
    }

    # Qwen sparse attention on layer 3, across the parity matrix.
    attn = lm.model.layers[3].self_attn
    # Ties at the cutoff are the Rust's own choice, covered by
    # qsa::tests::selection_breaks_ties_by_lower_block_index; these vectors are tie-free.
    torch.manual_seed(36)
    base = torch.randn(1, SEQ, cfg.hidden_size)
    original = q4.select_compression_indices
    cases = []
    for seq in [1, 4, 15, 16, 17, 20, 26]:
        hidden = base[:, :seq]
        mask = create_compression_mask(cfg, hidden, None)
        pos = torch.arange(seq)[None, None, :].expand(3, 1, -1)
        cos, sin = lm.model.rotary_emb(hidden, pos)
        captured_scores = {}

        def capture_scores(scores, *args, **kwargs):
            captured_scores["scores"] = scores.detach().clone()
            return original(scores, *args, **kwargs)

        q4.select_compression_indices = capture_scores
        try:
            with torch.no_grad():
                out, _ = attn(hidden, (cos, sin), attention_mask=mask)
                selected = attn.indexer(hidden, (cos, sin), mask)
        finally:
            q4.select_compression_indices = original
        scores = captured_scores["scores"]
        blocks = scores.shape[-1]
        group_budget = BUDGET // RATIO
        for t in range(seq):
            complete = (t + 1) // RATIO
            take = min(group_budget, complete)
            # A tie only matters when it straddles the top-k cutoff.
            if complete > take and take > 0:
                vals = sorted(scores[0, t, :complete].tolist(), reverse=True)
                if vals[take - 1] == vals[take]:
                    raise SystemExit(f"tie at the top-k cutoff at seq {seq}, position {t}")
        cases.append(
            {
                "seq": seq,
                "input": flat(hidden),
                "scores": flat(scores) if blocks else [],
                "blocks": blocks,
                "selected": [[int(x) for x in selected[0, t].tolist() if int(x) >= 0] for t in range(seq)],
                "output": flat(out),
            }
        )
    golden["qsa"] = {
        "q_proj": flat(sd[f"{prefix}.layers.3.self_attn.q_proj.weight"]),
        "k_proj": flat(sd[f"{prefix}.layers.3.self_attn.k_proj.weight"]),
        "v_proj": flat(sd[f"{prefix}.layers.3.self_attn.v_proj.weight"]),
        "o_proj": flat(sd[f"{prefix}.layers.3.self_attn.o_proj.weight"]),
        "q_norm": flat(sd[f"{prefix}.layers.3.self_attn.q_norm.weight"]),
        "k_norm": flat(sd[f"{prefix}.layers.3.self_attn.k_norm.weight"]),
        "index_qk_proj": flat(sd[f"{prefix}.layers.3.self_attn.indexer.index_qk_proj.weight"]),
        "index_q_norm": flat(sd[f"{prefix}.layers.3.self_attn.indexer.q_layernorm.weight"]),
        "index_k_norm": flat(sd[f"{prefix}.layers.3.self_attn.indexer.k_layernorm.weight"]),
        "cases": cases,
    }

    # Whole model: a 28-token prompt crossing indexer_budget=16, then eight greedy tokens.
    # The EOS at position 9 exercises the PLE reset in the middle of the prompt.
    prompt = [3, 5, 8, 2, 9, 4, 6, 7, 10, 1, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28]
    generated, top = greedy_cached(lm, prompt, 8)
    noise = self_check(lm, prompt + generated, len(prompt))
    golden["model"] = {
        "reference_self_difference": noise["top5"],
        "cases": [
            {
                "prompt": f"{len(prompt)} ids",
                "prompt_ids": prompt,
                "generated_ids": generated,
                "top5": top,
            }
        ],
    }

    (out_dir / "golden.json").write_text(json.dumps(golden, indent=1) + "\n")
    print(f"wrote {out_dir}")


def greedy_cached(lm, ids, max_new):
    """Greedy decoding with the reference's own cache, recording its top five candidates."""
    generated, top = [], []
    with torch.no_grad():
        cache = DynamicCache(config=lm.config)
        out = lm(input_ids=torch.tensor([ids]), cache=cache, use_cache=True)
        logits = out.logits[0, -1].float()
        for step in range(max_new):
            logprobs = torch.log_softmax(logits, -1)
            values, indices = logprobs.topk(TOP)
            if len(values) > 1 and float(values[0] - values[1]) < 1e-4:
                raise SystemExit(f"near-tie at step {step}: margin {float(values[0] - values[1])}")
            top.append({"ids": indices.tolist(), "logprobs": values.tolist()})
            nxt = int(indices[0])
            generated.append(nxt)
            if step + 1 < max_new:
                out = lm(input_ids=torch.tensor([[nxt]]), cache=cache, use_cache=True)
                logits = out.logits[0, -1].float()
    return generated, top


def self_check(lm, ids, prompt_len):
    """How far the reference is from itself over the generated part: the whole sequence
    at once versus its own cached decode path. Reports the chosen token and the top five."""
    with torch.no_grad():
        whole = torch.log_softmax(lm(input_ids=torch.tensor([ids])).logits[0].float(), -1)
        cache = DynamicCache(config=lm.config)
        out = lm(input_ids=torch.tensor([ids[:prompt_len]]), cache=cache, use_cache=True)
        rows = [out.logits[0, -1]]
        for token in ids[prompt_len:-1]:
            out = lm(input_ids=torch.tensor([[token]]), cache=cache, use_cache=True)
            rows.append(out.logits[0, -1])
        stepped = torch.log_softmax(torch.stack(rows).float(), -1)
    whole = whole[prompt_len - 1 : len(ids) - 1]
    top = whole.topk(TOP, -1).indices
    chosen = top[:, :1]
    return {
        "top1": float((whole.gather(1, chosen) - stepped.gather(1, chosen)).abs().max()),
        "top5": float((whole.gather(1, top) - stepped.gather(1, top)).abs().max()),
    }


def real_greedy(model_dir: Path, fixtures: Path) -> None:
    """Record a short BF16 greedy run of the real checkpoint, text model only."""
    import time

    from transformers import AutoTokenizer

    with open(model_dir / "config.json", encoding="utf-8") as f:
        raw = json.load(f)
    cfg = Qwen4MoeTextConfig(**raw["text_config"])
    tok = AutoTokenizer.from_pretrained(
        model_dir / "tokenizer-compat", local_files_only=True, trust_remote_code=False
    )
    started = time.time()
    lm = Qwen4MoeForCausalLM.from_pretrained(
        model_dir,
        config=cfg,
        dtype=torch.bfloat16,
        local_files_only=True,
        trust_remote_code=False,
        key_mapping={"model.language_model.": "model."},
    )
    lm.eval()
    print(f"loaded in {time.time() - started:.0f} s", file=sys.stderr, flush=True)

    # A full chat turn for "What is 2 + 2?" at high effort: the system effort line, the user
    # turn, then the assistant header and an open think block. This tokenizer maps the opener
    # to ordinary ids, so the recording is a forward-pass oracle, not the CLI's exact prompt.
    prompt = tok.encode(
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
        "<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n"
        "<|im_start|>assistant\n thinking",
        add_special_tokens=False,
    )
    text = tok.decode(prompt)
    assert text.startswith("<|im_start|>system\n") and "<|im_start|>assistant" in text, text
    started = time.time()
    generated, top = greedy_cached(lm, prompt, 3)
    if all(token == 248046 for token in generated):
        raise SystemExit(f"the recording generated only <|im_end|>: {generated}")
    noise = self_check(lm, prompt + generated, len(prompt))
    print(
        f"recorded {len(generated)} tokens in {time.time() - started:.0f} s, "
        f"self-difference top1 {noise['top1']} top5 {noise['top5']}",
        file=sys.stderr,
        flush=True,
    )
    write(
        fixtures / "qwen4-35b-a3b-greedy.json",
        {
            "model": "Qwen/Qwen4-35B-A3B",
            "reference_dtype": "bfloat16",
            "reference_self_check": noise,
            "cases": [
                {
                    "prompt": "What is 2 + 2?",
                    "prompt_ids": prompt,
                    "generated_ids": generated,
                    "generated_text": tok.decode(generated),
                    "top5": top,
                }
            ],
        },
    )


def tiny_vision(fixtures: Path) -> None:
    """Generate tests/fixtures/tiny-qwen4-vision/ from HuggingFace Qwen4MoeVisionModel."""
    torch.manual_seed(SEED)
    text_cfg = tiny_config()
    vis_cfg = Qwen4MoeVisionConfig(
        depth=2,
        hidden_size=16,
        num_heads=4,
        intermediate_size=32,
        in_channels=3,
        patch_size=4,
        temporal_patch_size=2,
        spatial_merge_size=2,
        out_hidden_size=text_cfg.hidden_size,
        num_position_embeddings=16,
        hidden_act="gelu_pytorch_tanh",
        initializer_range=0.2,
        deepstack_visual_indexes=[],
        rope_parameters={"rope_type": "axial", "rope_theta": 10000.0},
    )
    vis = q4.Qwen4MoeVisionModel(vis_cfg)
    vis.eval()

    # Round every weight to BF16 once and reload as f32 so Rust and PyTorch see identical weights.
    bf16 = {k: (v.detach().clone().to(torch.bfloat16) if v.is_floating_point() else v.detach().clone()) for k, v in vis.state_dict().items()}
    vis.load_state_dict({k: v.to(torch.float32) if v.is_floating_point() else v for k, v in bf16.items()}, strict=True)

    # Packed batch: one 4x4 image (16 patches -> 4 tokens) + one 2-step 4x6 video (48 patches -> 12 tokens).
    grid_thw = torch.tensor([[1, 4, 4], [2, 4, 6]], dtype=torch.long)
    total_patches = int((grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]).sum().item())
    patch_dim = vis_cfg.in_channels * vis_cfg.temporal_patch_size * vis_cfg.patch_size * vis_cfg.patch_size
    g = torch.Generator().manual_seed(SEED + 17)
    patches = torch.randn((total_patches, patch_dim), generator=g, dtype=torch.float32) * 0.5

    with torch.no_grad():
        interp_idx, interp_wts = q4.get_vision_interpolation_indices_and_weights(
            grid_thw,
            num_grid_per_side=vis.num_grid_per_side,
            mode=vis.interpolation_mode,
            align_corners=vis.interpolation_align_corners,
            spatial_merge_size=vis_cfg.spatial_merge_size,
        )
        pos_ids = q4.get_vision_position_ids(grid_thw, vis_cfg.spatial_merge_size)
        cu_seqlens, _ = q4.get_vision_attention_seqlens(grid_thw, vis_cfg)
        out = vis(patches, grid_thw=grid_thw)

    out_dir = fixtures / "tiny-qwen4-vision"
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg_doc = config_json(text_cfg)
    cfg_doc["language_model_only"] = False
    cfg_doc["vision_start_token_id"] = 250
    cfg_doc["vision_end_token_id"] = 251
    cfg_doc["image_token_id"] = 252
    cfg_doc["video_token_id"] = 253
    cfg_doc["vision_config"] = {
        "model_type": "qwen4_moe_vision",
        "depth": vis_cfg.depth,
        "hidden_size": vis_cfg.hidden_size,
        "num_heads": vis_cfg.num_heads,
        "intermediate_size": vis_cfg.intermediate_size,
        "in_channels": vis_cfg.in_channels,
        "patch_size": vis_cfg.patch_size,
        "temporal_patch_size": vis_cfg.temporal_patch_size,
        "spatial_merge_size": vis_cfg.spatial_merge_size,
        "out_hidden_size": vis_cfg.out_hidden_size,
        "num_position_embeddings": vis_cfg.num_position_embeddings,
        "hidden_act": vis_cfg.hidden_act,
        "deepstack_visual_indexes": [],
        "rope_parameters": {"rope_type": "axial", "rope_theta": 10000.0},
    }
    write(out_dir / "config.json", cfg_doc)

    # Save weights under the checkpoint's `model.visual.*` prefix.
    tensors = {f"model.visual.{k}": v.contiguous() for k, v in bf16.items()}
    save_file(tensors, str(out_dir / "model.safetensors"))

    write(
        out_dir / "vision_golden.json",
        {
            "grid_thw": grid_thw.tolist(),
            "patches": flat(patches),
            "interp_indices": interp_idx.tolist(),
            "interp_weights": [[float(x) for x in row] for row in interp_wts.tolist()],
            "position_ids": pos_ids.tolist(),
            "cu_seqlens": cu_seqlens.tolist(),
            "last_hidden_state": flat(out.last_hidden_state),
            "pooler_output": flat(out.pooler_output),
        },
    )


def tiny_multimodal(fixtures: Path) -> None:
    """Generate tests/fixtures/tiny-qwen4-multimodal/ from HuggingFace Qwen4MoeForConditionalGeneration."""
    torch.manual_seed(SEED + 23)
    text_cfg = Qwen4MoeTextConfig(
        vocab_size=VOCAB,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        hidden_act="silu",
        max_position_embeddings=128,
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
        attention_bias=False,
        initializer_range=0.2,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 100.0,
            "mrope_interleaved": True,
            "mrope_section": [2, 1, 1],
            "partial_rotary_factor": 0.5,
        },
        linear_conv_kernel_dim=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_experts_per_tok=2,
        num_experts=8,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        bos_token_id=EOS,
        eos_token_id=EOS,
        hc_count=4,
        hc_lowrank=8,
        ple_layer_ids=[2],
        ple_embed_dim=16,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=4,
        ngram_vocab_size_base=100,
        make_ngram_vocab_size_divisible_by=8,
        seed=SEED,
        split_ngram_parts=SHARDS,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        indexer_budget=12,
        indexer_compress_ratio=RATIO,
        output_gate_type="sigmoid",
    )
    vis_cfg = Qwen4MoeVisionConfig(
        depth=2,
        hidden_size=16,
        num_heads=4,
        intermediate_size=32,
        in_channels=3,
        patch_size=4,
        temporal_patch_size=2,
        spatial_merge_size=2,
        out_hidden_size=text_cfg.hidden_size,
        num_position_embeddings=16,
        hidden_act="gelu_pytorch_tanh",
        initializer_range=0.2,
        deepstack_visual_indexes=[],
        rope_parameters={"rope_type": "axial", "rope_theta": 10000.0},
    )
    vs, ve, im, vd = 250, 251, 252, 253
    cfg = Qwen4MoeConfig(
        text_config=text_cfg,
        vision_config=vis_cfg,
        image_token_id=im,
        video_token_id=vd,
        vision_start_token_id=vs,
        vision_end_token_id=ve,
    )
    model = Qwen4MoeForConditionalGeneration(cfg).float()
    model.eval()
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, q4.Qwen4MoeTextRMSNorm):
                module.weight.normal_(0.0, 0.2)
            elif isinstance(module, q4.Qwen4MoeTextRMSNormGated):
                module.weight.normal_(1.0, 0.2)
            elif isinstance(module, q4.Qwen4MoeTextGatedDeltaNet):
                module.dt_bias.normal_(0.0, 0.5)
            elif isinstance(module, q4.Qwen4MoeTextPLELayer):
                module.conv1d.weight.normal_(0.0, 0.2)

    bf16 = {
        k: (v.detach().clone().to(torch.bfloat16) if v.is_floating_point() else v.detach().clone())
        for k, v in model.state_dict().items()
    }
    model.load_state_dict({k: v.to(torch.float32) if v.is_floating_point() else v for k, v in bf16.items()}, strict=True)

    # Prompt of 26 tokens (exceeds indexer_budget=12) containing:
    # - 1 image [1, 4, 6] -> 6 tokens (non-diagonal block starts at tokens 4 and 8)
    # - 1 two-frame video [2, 4, 4] -> 2 separate 4-token runs (timestamp-separated)
    # - text around and between them; rope_delta = -7
    prompt = [3, 5, vs] + [im] * 6 + [ve, 7, vs] + [vd] * 4 + [ve, 8, vs] + [vd] * 4 + [ve, 9, 10]
    mm_types = [1 if t == im else (2 if t == vd else 0) for t in prompt]
    image_grid_thw = torch.tensor([[1, 4, 6]], dtype=torch.long)
    video_grid_thw = torch.tensor([[2, 4, 4]], dtype=torch.long)
    patch_dim = vis_cfg.in_channels * vis_cfg.temporal_patch_size * vis_cfg.patch_size * vis_cfg.patch_size
    g = torch.Generator().manual_seed(SEED + 29)
    image_patches = torch.randn((24, patch_dim), generator=g, dtype=torch.float32) * 0.5
    video_patches = torch.randn((32, patch_dim), generator=g, dtype=torch.float32) * 0.5

    input_ids = torch.tensor([prompt], dtype=torch.long)
    mm_token_type_ids = torch.tensor([mm_types], dtype=torch.int)

    with torch.no_grad():
        pos_ids, rope_deltas = model.model.get_rope_index(
            input_ids=input_ids,
            mm_token_type_ids=mm_token_type_ids,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
        )
        cache = DynamicCache(config=text_cfg)
        out = model(
            input_ids=input_ids,
            pixel_values=image_patches,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=video_patches,
            video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            cache=cache,
            use_cache=True,
        )
        logits = out.logits[0, -1].float()
        generated, top = [], []
        for step in range(4):
            logprobs = torch.log_softmax(logits, -1)
            values, indices = logprobs.topk(TOP)
            if float(values[0] - values[1]) < 1e-4:
                raise SystemExit(f"near-tie at multimodal step {step}: margin {float(values[0] - values[1])}")
            top.append({"ids": indices.tolist(), "logprobs": values.tolist()})
            nxt = int(indices[0])
            generated.append(nxt)
            if step + 1 < 4:
                out = model(input_ids=torch.tensor([[nxt]], dtype=torch.long), cache=cache, use_cache=True)
                logits = out.logits[0, -1].float()

    out_dir = fixtures / "tiny-qwen4-multimodal"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Reuse tiny-qwen3's tokenizer (max id 259, covering VOCAB=260) so CLI tests can run on this dir.
    (out_dir / "tokenizer.json").write_text((fixtures / "tiny-qwen3" / "tokenizer.json").read_text())

    # Record a PyTorch reference image-preprocessing fixture matching Qwen2VLImageProcessor:
    # smart_resize -> uint8 antialiased bicubic F.interpolate -> rescale/normalize -> merge-grouped patchify.
    import math
    import torch.nn.functional as F

    def py_smart_resize(h: int, w: int, factor: int, min_pixels: int, max_pixels: int) -> tuple[int, int]:
        h_bar = round(h / factor) * factor
        w_bar = round(w / factor) * factor
        if h_bar * w_bar > max_pixels:
            beta = math.sqrt((h * w) / max_pixels)
            h_bar = max(factor, math.floor(h / beta / factor) * factor)
            w_bar = max(factor, math.floor(w / beta / factor) * factor)
        elif h_bar * w_bar < min_pixels:
            beta = math.sqrt(min_pixels / (h * w))
            h_bar = math.ceil(h * beta / factor) * factor
            w_bar = math.ceil(w * beta / factor) * factor
        return h_bar, w_bar

    def py_preprocess(img_hwc_u8: torch.Tensor, patch_size: int, merge_size: int, tp: int, min_px: int, max_px: int):
        h, w, _ = img_hwc_u8.shape
        rh, rw = py_smart_resize(h, w, patch_size * merge_size, min_px, max_px)
        chw = img_hwc_u8.permute(2, 0, 1).unsqueeze(0)
        resized = F.interpolate(chw, size=(rh, rw), mode="bicubic", align_corners=False, antialias=True)
        norm = (resized.float() / 255.0 - 0.5) / 0.5
        gh, gw = rh // patch_size, rw // patch_size
        patches = norm.reshape(1, 3, gh // merge_size, merge_size, patch_size, gw // merge_size, merge_size, patch_size)
        patches = patches.permute(0, 2, 5, 3, 6, 1, 4, 7)
        flat_patches = (
            patches.unsqueeze(6)
            .expand(-1, -1, -1, -1, -1, -1, tp, -1, -1)
            .reshape(gh * gw, 3 * tp * patch_size * patch_size)
        )
        return {
            "width": w,
            "height": h,
            "min_pixels": min_px,
            "max_pixels": max_px,
            "resized_height": rh,
            "resized_width": rw,
            "grid_thw": [1, gh, gw],
            "rgb": [int(x) for x in img_hwc_u8.reshape(-1).tolist()],
            "resized_rgb": [int(x) for x in resized[0].permute(1, 2, 0).reshape(-1).tolist()],
            "patches": flat(flat_patches),
        }

    pg = torch.Generator().manual_seed(SEED + 41)
    # Case 1: downsample with area > max_pixels (19x27 rounds to 16x24=384 > 256 -> downscaled to 8x16).
    # Case 2: upscale with area < min_pixels (7x11 rounds to 8x8=64 < 256 -> upscaled to 16x24).
    img_down = torch.randint(0, 256, (19, 27, 3), generator=pg, dtype=torch.uint8)
    img_up = torch.randint(0, 256, (7, 11, 3), generator=pg, dtype=torch.uint8)
    write(
        out_dir / "image_preprocess_golden.json",
        {
            "patch_size": vis_cfg.patch_size,
            "temporal_patch_size": vis_cfg.temporal_patch_size,
            "merge_size": vis_cfg.spatial_merge_size,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "cases": [
                py_preprocess(img_down, vis_cfg.patch_size, vis_cfg.spatial_merge_size, vis_cfg.temporal_patch_size, 64, 256),
                py_preprocess(img_up, vis_cfg.patch_size, vis_cfg.spatial_merge_size, vis_cfg.temporal_patch_size, 256, 1024),
            ],
        },
    )

    # Record video_preprocessor_config.json and video preprocessing golden (matching Qwen3VLVideoProcessor).
    write(
        out_dir / "video_preprocessor_config.json",
        {
            "size": {"shortest_edge": 128, "longest_edge": 4096},
            "patch_size": vis_cfg.patch_size,
            "temporal_patch_size": vis_cfg.temporal_patch_size,
            "merge_size": vis_cfg.spatial_merge_size,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "processor_class": "Qwen4VLProcessor",
            "video_processor_type": "Qwen3VLVideoProcessor",
        },
    )

    def py_smart_resize_video(num_frames: int, h: int, w: int, tf: int, factor: int, min_px: int, max_px: int):
        if h < factor or w < factor:
            scale = max(factor / h, factor / w)
            h = int(h * scale)
            w = int(w * scale)
        h_bar = round(h / factor) * factor
        w_bar = round(w / factor) * factor
        t_bar = math.ceil(num_frames / tf) * tf
        if t_bar * h_bar * w_bar > max_px:
            beta = math.sqrt((t_bar * h * w) / max_px)
            h_bar = max(factor, math.floor(h / beta / factor) * factor)
            w_bar = max(factor, math.floor(w / beta / factor) * factor)
        elif t_bar * h_bar * w_bar < min_px:
            beta = math.sqrt(min_px / (t_bar * h * w))
            h_bar = math.ceil(h * beta / factor) * factor
            w_bar = math.ceil(w * beta / factor) * factor
        return h_bar, w_bar

    def py_preprocess_video(
        frames_thwc_u8: torch.Tensor,
        frame_indices: list[int],
        source_fps: float,
        patch_size: int,
        merge_size: int,
        tp: int,
        min_px: int,
        max_px: int,
    ):
        t, h, w, _ = frames_thwc_u8.shape
        rh, rw = py_smart_resize_video(t, h, w, tp, patch_size * merge_size, min_px, max_px)
        tchw = frames_thwc_u8.permute(0, 3, 1, 2)
        resized = F.interpolate(tchw, size=(rh, rw), mode="bicubic", align_corners=False, antialias=True)
        norm = (resized.float() / 255.0 - 0.5) / 0.5
        pad = (-t) % tp
        if pad:
            norm = torch.cat((norm, norm[-1:].expand(pad, -1, -1, -1)), dim=0)
        padded_t = norm.shape[0]
        gt = padded_t // tp
        gh, gw = rh // patch_size, rw // patch_size
        patches = norm.reshape(gt, tp, 3, gh // merge_size, merge_size, patch_size, gw // merge_size, merge_size, patch_size)
        patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
        flat_patches = patches.reshape(gt * gh * gw, 3 * tp * patch_size * patch_size)
        padded_idx = list(frame_indices)
        if len(padded_idx) % tp != 0:
            padded_idx.extend([padded_idx[-1]] * (tp - len(padded_idx) % tp))
        timestamps = [
            (padded_idx[i] / source_fps + padded_idx[i + tp - 1] / source_fps) / 2.0
            for i in range(0, len(padded_idx), tp)
        ]
        return {
            "num_frames": t,
            "width": w,
            "height": h,
            "frame_indices": frame_indices,
            "source_fps": source_fps,
            "min_pixels": min_px,
            "max_pixels": max_px,
            "resized_height": rh,
            "resized_width": rw,
            "grid_thw": [gt, gh, gw],
            "timestamps": timestamps,
            "frames_rgb": [[int(x) for x in frames_thwc_u8[i].reshape(-1).tolist()] for i in range(t)],
            "resized_frames_rgb": [[int(x) for x in resized[i].permute(1, 2, 0).reshape(-1).tolist()] for i in range(t)],
            "patches": flat(flat_patches),
        }

    vg = torch.Generator().manual_seed(SEED + 53)
    # Case 1: 4 frames of 19x27 downscaled under tight spatiotemporal max_pixels (4*16*24=1536 > 1024 -> 8x16).
    # Case 2: 3 odd frames of 7x11 padded to 4 frames (grid_t=2) and upscaled to >= min_pixels.
    vid_down = torch.randint(0, 256, (4, 19, 27, 3), generator=vg, dtype=torch.uint8)
    vid_odd = torch.randint(0, 256, (3, 7, 11, 3), generator=vg, dtype=torch.uint8)
    write(
        out_dir / "video_preprocess_golden.json",
        {
            "patch_size": vis_cfg.patch_size,
            "temporal_patch_size": vis_cfg.temporal_patch_size,
            "merge_size": vis_cfg.spatial_merge_size,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "cases": [
                py_preprocess_video(
                    vid_down, [0, 16, 31, 47], 24.0, vis_cfg.patch_size, vis_cfg.spatial_merge_size, vis_cfg.temporal_patch_size, 128, 1024
                ),
                py_preprocess_video(
                    vid_odd, [0, 12, 24], 12.0, vis_cfg.patch_size, vis_cfg.spatial_merge_size, vis_cfg.temporal_patch_size, 1024, 4096
                ),
            ],
        },
    )

    cfg_doc = config_json(text_cfg)
    cfg_doc["language_model_only"] = False
    cfg_doc["vision_start_token_id"] = vs
    cfg_doc["vision_end_token_id"] = ve
    cfg_doc["image_token_id"] = im
    cfg_doc["video_token_id"] = vd
    cfg_doc["vision_config"] = {
        "model_type": "qwen4_moe_vision",
        "depth": vis_cfg.depth,
        "hidden_size": vis_cfg.hidden_size,
        "num_heads": vis_cfg.num_heads,
        "intermediate_size": vis_cfg.intermediate_size,
        "in_channels": vis_cfg.in_channels,
        "patch_size": vis_cfg.patch_size,
        "temporal_patch_size": vis_cfg.temporal_patch_size,
        "spatial_merge_size": vis_cfg.spatial_merge_size,
        "out_hidden_size": vis_cfg.out_hidden_size,
        "num_position_embeddings": vis_cfg.num_position_embeddings,
        "hidden_act": vis_cfg.hidden_act,
        "deepstack_visual_indexes": [],
        "rope_parameters": {"rope_type": "axial", "rope_theta": 10000.0},
    }
    write(out_dir / "config.json", cfg_doc)

    tensors = {k: v.contiguous() for k, v in bf16.items()}
    key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight"
    table = tensors.pop(key)
    rows = table.shape[0] // SHARDS
    for i in range(SHARDS):
        tensors[f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"] = (
            table[i * rows : (i + 1) * rows].contiguous()
        )
    save_file(tensors, str(out_dir / "model.safetensors"))

    write(
        out_dir / "multimodal_golden.json",
        {
            "prompt_ids": prompt,
            "image_grid_thw": image_grid_thw.tolist(),
            "video_grid_thw": video_grid_thw.tolist(),
            "image_patches": flat(image_patches),
            "video_patches": flat(video_patches),
            "position_ids": [[int(pos_ids[0, 0, i]), int(pos_ids[1, 0, i]), int(pos_ids[2, 0, i])] for i in range(len(prompt))],
            "rope_delta": int(rope_deltas[0, 0].item()),
            "generated_ids": generated,
            "top5": top,
        },
    )
    print(f"wrote {out_dir}")


def write(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1) + "\n")


def main() -> None:
    args = sys.argv[1:]
    if len(args) == 1:
        tiny(Path(args[0]).resolve())
    elif len(args) == 2 and args[0] == "vision":
        tiny_vision(Path(args[1]).resolve())
    elif len(args) == 2 and args[0] == "multimodal":
        tiny_multimodal(Path(args[1]).resolve())
    elif len(args) == 3 and args[0] == "greedy":
        real_greedy(Path(args[1]).resolve(), Path(args[2]).resolve())
    else:
        raise SystemExit(
            "usage: python -I qwen4_ref.py <fixtures_dir>\n"
            "       python -I qwen4_ref.py vision <fixtures_dir>\n"
            "       python -I qwen4_ref.py multimodal <fixtures_dir>\n"
            "       python -I qwen4_ref.py greedy <model_dir> <fixtures_dir>"
        )


if __name__ == "__main__":
    main()
