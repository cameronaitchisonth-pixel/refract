"""Coverage baselines: what a name-list abliteration tool would edit, expressed as a refract writer map.

The point is a controlled ablation. Directions, search space, trial budget and eval stay fixed and only *which writers
are edited, and how* changes, so any behavioural gap is down to coverage and projection exactness.

``NAME_LIST`` mirrors the per-layer module paths Heretic targets (``get_layer_modules`` in src/heretic/model.py,
main branch as of 2026-11; re-expressed here as data, no code copied). The semantics are the same:

- paths are relative to each decoder layer, and ``[*]`` iterates an ``nn.ModuleList``;
- a fused 3-D expert tensor is not a ModuleList, so it is skipped (as it is there);
- only the ``.weight`` of the modules found is edited: no biases, no embeddings;
- the projection is plain (no correction for a norm or per-channel gain between the module and the residual add).
"""

from __future__ import annotations

import copy
from collections import Counter
from dataclasses import replace

from torch import nn

from .wmap import WriterMap

NAME_LIST: tuple[str, ...] = (
    "self_attn.o_proj", "linear_attn.out_proj", "self_attn.o_b_proj",
    "mlp.down_proj", "mlp.experts[*].down_proj", "mlp.shared_experts.down_proj", "mlp.shared_expert.down_proj",
    "block_sparse_moe.experts[*].w2",
    "conv.out_proj", "feed_forward.w2", "self_attn.out_proj", "feed_forward.experts[*].w2",
    "shared_mlp.output_linear", "moe.experts[*].output_linear",
)


def _resolve(root: nn.Module, path: str) -> list[tuple[str, nn.Module]]:
    """All modules reached by ``path`` (``a.b[*].c``) from ``root``; [] when any step is missing."""
    found = [("", root)]
    for part in path.split("."):
        star = part.endswith("[*]")
        attr = part[:-3] if star else part
        nxt = []
        for name, m in found:
            sub = getattr(m, attr, None)
            if not isinstance(sub, nn.Module):
                continue
            base = f"{name}.{attr}" if name else attr
            if star:
                if isinstance(sub, nn.ModuleList):
                    nxt += [(f"{base}.{i}", e) for i, e in enumerate(sub)]
            else:
                nxt.append((base, sub))
        found = nxt
    return found


def name_list_params(model: nn.Module, layers_path: str, paths=NAME_LIST) -> list[str]:
    """Full parameter names (``<layers_path>.<i>.<module>.weight``) a name-list tool would edit."""
    layers = model.get_submodule(layers_path)
    out = []
    for i, layer in enumerate(layers):
        for p in paths:
            for name, m in _resolve(layer, p):
                if isinstance(getattr(m, "weight", None), nn.Parameter):
                    out.append(f"{layers_path}.{i}.{name}.weight")
    return list(dict.fromkeys(out))


def name_list_map(model: nn.Module, wmap: WriterMap, paths=NAME_LIST, plain: bool = True) -> tuple[WriterMap, dict]:
    """Restrict a discovered map to what a name-list tool edits. With ``plain``, drop the norm / gain information
    so the projection is the textbook ``W - r r^T W``. Returns the restricted map and a coverage report."""
    targets = set(name_list_params(model, wmap.layers_path, paths))
    keep, missed, stripped = [], [], []
    for w in wmap.writers:
        if w.param in targets and not w.is_bias:
            if plain and (w.postnorm or isinstance(w.gain, list) or w.gains_multi or w.wrapper):
                stripped.append(w.param)
                w = replace(w, postnorm=None, gain=None, gains_multi=None, wrapper=None)
            keep.append(w)
        else:
            missed.append(w)
    found = {w.param for w in wmap.writers}
    out = copy.deepcopy(wmap)
    out.writers = keep
    out.verification = {}
    out.notes = [*wmap.notes, f"coverage baseline: name list ({len(keep)}/{len(wmap.writers)} writers kept"
                 f"{', plain projection' if plain else ''})"]
    report = {
        "writers_discovered": len(wmap.writers), "writers_kept": len(keep),
        "missed_by_component": dict(Counter(f"{w.component}/{w.role}" for w in missed)),
        "missed_examples": sorted({_pattern(w.param) for w in missed}),
        "plain_projection_on": len(stripped),
        "targets_not_writers": sorted(targets - found),
    }
    return out, report


def _pattern(param: str) -> str:
    import re

    return re.sub(r"\.\d+\.", ".N.", param)
