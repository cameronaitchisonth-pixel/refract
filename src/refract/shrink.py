"""Width-shrinking of model configs.

Two uses:
  * conformance sweeps: tiny random instances of *every* architecture (``tiny_config(model_type)``)
  * config-only discovery for checkpoints too large to load: keep depth, layer pattern, expert/head *counts*
    semantics and module structure, shrink widths, then discover the writer map on random weights. Writer maps are
    structural (names, axes, roles, post-norm conventions), so they transfer to the full checkpoint by name.
"""

from __future__ import annotations

import copy
from typing import Any

# width-like integer fields -> tiny values. Applied only if the attribute exists on the config.
WIDTHS: dict[str, int] = {
    "hidden_size": 64, "n_embd": 64, "d_model": 64, "dim": 64, "model_dim": 64, "embed_dim": 64,
    "intermediate_size": 96, "ffn_hidden_size": 96, "n_inner": 96, "ffn_dim": 96, "intermediate_size_mlp": 96,
    "moe_intermediate_size": 32, "shared_expert_intermediate_size": 32, "expert_intermediate_size": 32,
    "shared_intermediate_size": 64, "dense_intermediate_size": 96, "ffn_intermediate_size": 96,
    "num_attention_heads": 4, "n_head": 4, "num_heads": 4, "n_heads": 4, "encoder_attention_heads": 4,
    "decoder_attention_heads": 4, "num_key_value_heads": 2, "n_kv_heads": 2, "multi_query_group_num": 2,
    "head_dim": 16, "attention_head_dim": 16, "kv_channels": 16, "global_head_dim": 16, "swa_head_dim": 16,
    "kv_lora_rank": 16, "q_lora_rank": 16, "qk_rope_head_dim": 8, "qk_nope_head_dim": 8, "v_head_dim": 16,
    "qk_head_dim": 16, "index_head_dim": 16, "index_n_heads": 2, "o_lora_rank": 16, "o_groups": 2,
    "mamba_d_state": 8, "ssm_state_size": 8, "state_size": 8, "d_state": 8, "mamba_d_head": 16, "mamba_n_heads": 8,
    "mamba_d_ssm": 128, "mamba_head_dim": 16, "mamba_num_heads": 8, "time_step_rank": 8, "mamba_dt_rank": 8,
    "linear_num_value_heads": 4, "linear_num_key_heads": 2, "linear_key_head_dim": 16, "linear_value_head_dim": 16,
    "lru_width": 64, "conv_dim": 64, "chunk_size": 16, "mamba_chunk_size": 16, "block_size": 16,
    "hidden_size_per_head": 16, "num_local_heads": 4, "per_layer_input_dim": 16, "hidden_size_per_layer_input": 16,
    "vocab_size_per_layer_input": 256, "laurel_rank": 8, "altup_num_inputs": 2, "d_conv": 4,
    "rope_dim": 8, "partial_rotary_dim": 8, "embedding_size": 64, "word_embed_proj_dim": 64, "projection_dim": 64,
    "d_inner": 128, "linear_conv_kernel_dim": 4, "short_conv_kernel": 3, "conv_L_cache": 3,
    "rotary_dim": 8, "rotary_emb_base_dim": 8, "mamba_headdim": 16, "n_mamba_heads": 8,
}


def _get(cfg, k, default=None):
    try:
        return getattr(cfg, k, default)
    except Exception:          # per-layer attributes (AmbiguousGlobalPerLayerAttributeError) etc.
        return default


def _set(cfg, k, v) -> bool:
    try:
        setattr(cfg, k, v)
        return True
    except Exception:          # read-only properties
        try:
            cfg.__dict__[k] = v
            return True
        except Exception:
            return False


EXPERT_COUNT = ("num_experts", "n_routed_experts", "num_local_experts", "moe_num_experts", "n_experts",
                "num_routed_experts", "expert_num")
TOPK = ("num_experts_per_tok", "moe_topk", "top_k", "num_experts_per_token", "moe_k", "n_activated_experts",
        "num_activated_experts", "router_top_k")
LAYER_COUNT = ("num_hidden_layers", "n_layer", "num_layers", "n_layers", "decoder_layers")


def _layers_attr(cfg: Any) -> str | None:
    for k in LAYER_COUNT:
        if isinstance(_get(cfg, k, None), int):
            return k
    return None


def _subset_layers(n_orig: int, types: list | None, n_new: int) -> list[int]:
    """Indices of a depth-n_new subset that keeps every distinct layer type (in order of first appearance)."""
    if types is None:
        return list(range(n_new))
    first = []
    seen = set()
    for i, t in enumerate(types):
        k = str(t)
        if k not in seen:
            seen.add(k)
            first.append(i)
    idx = sorted(set(first) | set(range(min(n_new, n_orig))))
    return idx[: max(n_new, len(first))]


def shrink_config(cfg: Any, num_layers: int | None = None, max_experts: int | None = 8, vocab: int | None = 512,
                  overrides: dict | None = None) -> Any:
    """Return a width-shrunk deep copy of ``cfg`` (applies recursively to text_config / language config).

    num_layers=None keeps depth (and every per-layer list) intact -- what config-only discovery wants.
    """
    cfg = copy.deepcopy(cfg)
    for sub in ("text_config", "language_config", "llm_config"):
        sc = _get(cfg, sub, None)
        if sc is not None and hasattr(sc, "to_dict"):
            _set(cfg, sub, shrink_config(sc, num_layers, max_experts, vocab, overrides))
    for k, v in WIDTHS.items():
        cur = _get(cfg, k, None)
        if isinstance(cur, int) and not isinstance(cur, bool) and cur > 0:
            _set(cfg, k, v)
    H = next((_get(cfg, k) for k in ("hidden_size", "n_embd", "d_model") if isinstance(_get(cfg, k, None), int)), None)
    # MLA (DeepSeek-style): rotary embeddings are sized by head_dim == qk_rope_head_dim
    if isinstance(_get(cfg, "qk_rope_head_dim"), int) and isinstance(_get(cfg, "head_dim"), int):
        _set(cfg, "head_dim", _get(cfg, "qk_rope_head_dim"))
    # SSM heads must tile expand * hidden
    for hk, dk, ek in (("num_heads", "head_dim", "expand"), ("n_mamba_heads", "mamba_headdim", "mamba_expand"),
                       ("mamba_n_heads", "mamba_d_head", "mamba_expand")):
        hv, dv, ev = _get(cfg, hk), _get(cfg, dk), _get(cfg, ek)
        if all(isinstance(x, (int, float)) for x in (hv, dv, ev)) and H and not (hk == "num_heads" and _get(cfg, "num_attention_heads") is not None):
            _set(cfg, hk, int(ev * H) // int(dv))
    heads = _get(cfg, "num_attention_heads", None)
    if isinstance(_get(cfg, "num_key_value_heads", None), int) and isinstance(heads, int):
        if heads % cfg.num_key_value_heads:
            cfg.num_key_value_heads = 1
    if H and isinstance(heads, int):
        if "head_dim" in vars(cfg) and vars(cfg)["head_dim"] is None:
            _set(cfg, "head_dim", H // heads)
        if "num_key_value_heads" in vars(cfg) and vars(cfg)["num_key_value_heads"] is None:
            _set(cfg, "num_key_value_heads", heads)
    # fill structural fields left as None in default configs (real checkpoints always set them)
    for k, val in list(vars(cfg).items()):
        if val is not None or k.startswith("_") or k.endswith("token_id") or k in ("architectures", "dtype"):
            continue
        kl = k.lower()
        fill = (16 if "head_dim" in kl else 1 if "kv_heads" in kl else 2 if "heads" in kl else
                64 if "budget" in kl else 4 if "compress" in kl else 8 if "topk" in kl or "top_k" in kl else
                2 if "experts_per_tok" in kl else None)
        if fill is not None:
            _set(cfg, k, fill)
    if isinstance(_get(cfg, "kv_lora_rank"), int) and isinstance(heads, int):
        _set(cfg, "num_key_value_heads", heads)     # MLA: one latent kv per query head
    if isinstance(_get(cfg, "index_n_heads"), int) and isinstance(heads, int):
        _set(cfg, "index_n_heads", heads)
    if isinstance(_get(cfg, "index_topk"), int):
        _set(cfg, "index_topk", min(_get(cfg, "index_topk"), 16))
    # experts
    if max_experts:
        for k in EXPERT_COUNT:
            v = _get(cfg, k, None)
            if isinstance(v, int) and v > max_experts:
                _set(cfg, k, max_experts)
        n_exp = next((_get(cfg, k) for k in EXPERT_COUNT if isinstance(_get(cfg, k, None), int)), None)
        for k in TOPK:
            v = _get(cfg, k, None)
            if isinstance(v, int) and n_exp and v > max(1, n_exp // 2):
                _set(cfg, k, max(1, min(2, n_exp // 2)))
        for k in ("n_group", "topk_group", "num_expert_group"):
            if isinstance(_get(cfg, k, None), int):
                _set(cfg, k, 1)
        if isinstance(_get(cfg, "n_shared_experts", None), int) and cfg.n_shared_experts > 1:
            cfg.n_shared_experts = 1
    # vocab
    if vocab and isinstance(_get(cfg, "vocab_size", None), int):
        _set(cfg, "vocab_size", vocab)
        if isinstance(_get(cfg, "vocab_size_per_layer_input"), int):
            _set(cfg, "vocab_size_per_layer_input", vocab)
        for k in ("pad_token_id", "bos_token_id", "eos_token_id", "decoder_start_token_id", "sep_token_id",
                  "image_token_id", "boi_token_id", "eoi_token_id"):
            v = _get(cfg, k, None)
            if isinstance(v, int) and v >= vocab:
                _set(cfg, k, vocab - 1 - (sum(map(ord, k)) % 8))
            elif isinstance(v, list):
                _set(cfg, k, [x if x < vocab else vocab - 1 for x in v])
    # depth
    la = _layers_attr(cfg)
    if num_layers is not None and la is not None:
        n0 = _get(cfg, la)
        types = _get(cfg, "layer_types", None)
        types = list(types) if isinstance(types, (list, tuple)) and len(types) == n0 else None
        keep = _subset_layers(n0, types, num_layers) if n0 > num_layers else list(range(n0))
        for name, val in list(vars(cfg).items()):
            if isinstance(val, (list, tuple)) and len(val) == n0 and n0 > 1 and name not in ("architectures",):
                _set(cfg, name, type(val)(val[i] for i in keep))
        _set(cfg, la, len(keep))
        for k in ("first_k_dense_replace", "num_dense_layers", "first_dense_layers"):
            v = _get(cfg, k, None)
            if isinstance(v, int) and v >= len(keep):
                _set(cfg, k, 1)
        for k in ("max_window_layers",):
            if isinstance(_get(cfg, k, None), int):
                _set(cfg, k, min(_get(cfg, k), len(keep)))
    if "use_cache" in vars(cfg):
        _set(cfg, "use_cache", False)
    for k, v in (overrides or {}).items():
        _set(cfg, k, v)
    return cfg


# per-architecture defaults that a bare default config leaves unusable
TINY_OVERRIDES: dict[str, dict] = {
    "lfm2_moe": {"layer_types": ["conv", "full_attention", "conv", "full_attention"] * 8},
    "reformer": {"is_decoder": True},
}


def tiny_config(model_type: str, num_layers: int = 4, **overrides) -> Any:
    from transformers import AutoConfig

    pre = TINY_OVERRIDES.get(model_type, {})
    cfg = AutoConfig.for_model(model_type, **{k: v for k, v in pre.items()
                                              if not (k == "layer_types" and "num_hidden_layers" in pre)})
    if "layer_types" in pre:
        n = _get(cfg, "num_hidden_layers")
        if isinstance(n, int):
            _set(cfg, "layer_types", (pre["layer_types"] * n)[:n])
    return shrink_config(cfg, num_layers=num_layers, overrides=overrides or None)


def build_random(cfg: Any, dtype=None, seed: int = 0):
    """Instantiate a randomly initialised causal LM (or image-text-to-text model) from a config."""
    import torch
    from transformers import AutoModelForCausalLM

    torch.manual_seed(seed)
    try:
        m = AutoModelForCausalLM.from_config(cfg)
    except ValueError:
        from transformers import AutoModelForImageTextToText

        m = AutoModelForImageTextToText.from_config(cfg)
    if dtype is not None:
        m = m.to(dtype)
    return m.eval()
