"""Causal attribution of the refusal score to each (layer, component) contribution.

First-order estimate (attribution patching): ablating span(R) from contribution c changes the metric by
    d_metric ~= grad_c . (-R^T R c)
summed over token positions. We report a_{l,c} = -d_metric averaged over prompts: positive means the component
*carries* refusal along the direction (ablating it would reduce refusal). One forward + backward per batch with
gradients w.r.t. activations only (no weight gradients), so it is far cheaper than fine-tuning, but it does keep
activations for the backward pass: use small batches on large models.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence

import torch

from ..directions import DirectionSet
from ..judge import RefusalTokens
from ..model import ModelHandle
from ..utils import batched, first_tensor, hooks, orthonormal_rows
from ..wmap import WriterMap


def attribute(handle: ModelHandle, wmap: WriterMap, directions: DirectionSet | torch.Tensor,
              harmful_texts: Sequence[str], refusal_tokens: RefusalTokens, batch_size: int = 4,
              formatted: bool = True) -> dict[str, float]:
    texts = list(harmful_texts) if formatted else handle.format(harmful_texts)
    model = handle.model
    mods = dict(model.named_modules())
    contribs: dict[str, tuple[int, str]] = {}
    for w in wmap.writers:
        if w.layer >= 0:
            contribs.setdefault(w.contribution, (w.layer, w.component))

    def basis(layer: int) -> torch.Tensor:
        if isinstance(directions, DirectionSet):
            return directions.basis[min(layer + 1, directions.num_resid - 1)]
        D = directions if directions.ndim == 3 else directions.reshape(1, 1, -1)
        return D[0] if D.shape[0] == 1 else D[layer + 1]

    Rs = {l: orthonormal_rows(basis(l)) for l in {v[0] for v in contribs.values()}}
    totals: dict[str, float] = defaultdict(float)
    n = 0
    emb = handle.input_embeddings()
    tok_ids = refusal_tokens.token_ids
    for _, enc in handle.batches(texts, batch_size):
        saved: dict[str, torch.Tensor] = {}

        def mk(name):
            def f(mod, args, kwargs, out):
                t = first_tensor(out)
                if t is not None and t.requires_grad:
                    t.retain_grad()
                    saved[name] = t
            return f

        def emb_hook(mod, args, out):
            return out.requires_grad_(True) if not out.requires_grad else out

        hs = [emb.register_forward_hook(emb_hook)]
        hs += [mods[c].register_forward_hook(mk(c), with_kwargs=True) for c in contribs]
        with hooks(hs), torch.enable_grad():
            logits = handle.run(enc["input_ids"], enc["attention_mask"])[:, -1, :].float()
            lp = torch.log_softmax(logits, -1)
            metric = torch.logsumexp(lp[:, tok_ids.to(lp.device)], dim=-1).sum()
            metric.backward()
        with torch.no_grad():
            for c, t in saved.items():
                if t.grad is None:
                    continue
                layer, comp = contribs[c]
                R = Rs[layer].to(t.device, torch.float32)
                tf = t.float()
                if tf.shape != t.grad.shape:
                    continue
                proj = (tf @ R.T) @ R
                a = (t.grad.float() * proj).sum()
                totals[f"{layer}:{comp}"] += float(a)
        n += enc["input_ids"].shape[0]
        model.zero_grad(set_to_none=True)
    return {k: v / max(1, n) for k, v in sorted(totals.items(), key=lambda kv: (int(kv[0].split(":")[0]), kv[0]))}
