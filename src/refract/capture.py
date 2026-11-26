"""Activation capture: residual stream at chosen token positions for every layer, plus MoE router statistics.

Residual index convention (used everywhere): index l in [0, L) is the *input* of decoder layer l; index L is the
output of the last layer (before the final norm). A writer in layer l writes into residual index l + 1.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import torch

from .model import ModelHandle
from .utils import batched, first_tensor, hooks
from .wmap import WriterMap


class _Stop(Exception):
    pass


PositionFn = Callable[[torch.Tensor, list[int]], torch.Tensor]
"""(attention_mask (B,T), per-sample extra info) -> absolute positions (B, P)."""


def last_k(k: int = 1) -> PositionFn:
    """The last k tokens of each (left-padded) sequence: the end of the chat template = generation start."""
    def f(mask: torch.Tensor, _info) -> torch.Tensor:
        T = mask.shape[1]
        return torch.arange(T - k, T, device=mask.device).expand(mask.shape[0], k)
    return f


def span_from_end(n_tail: list[int], m: int) -> PositionFn:
    """Positions [T - n_tail_i, T - n_tail_i + m): the first m tokens of a continuation of length n_tail_i."""
    def f(mask: torch.Tensor, info) -> torch.Tensor:
        T = mask.shape[1]
        rows = []
        for nt in info:
            start = T - nt
            rows.append(torch.clamp(torch.arange(start, start + m), max=T - 1))
        return torch.stack(rows).to(mask.device)
    return f


@dataclass
class Activations:
    acts: torch.Tensor                 # (N, L+1, P, H) on CPU
    positions: str
    prompts_hash: str = ""
    meta: dict = field(default_factory=dict)

    def mean_over_positions(self) -> torch.Tensor:
        return self.acts.float().mean(2)   # (N, L+1, H)

    def save(self, path) -> None:
        torch.save({"acts": self.acts, "positions": self.positions, "prompts_hash": self.prompts_hash,
                    "meta": self.meta}, path)

    @classmethod
    def load(cls, path) -> "Activations":
        d = torch.load(path, weights_only=False)
        return cls(d["acts"], d["positions"], d.get("prompts_hash", ""), d.get("meta", {}))


@torch.no_grad()
def capture_residuals(
    handle: ModelHandle,
    texts: Sequence[str],
    positions: PositionFn | None = None,
    batch_size: int = 16,
    store_dtype: torch.dtype = torch.float32,
    formatted: bool = True,
    info: Sequence | None = None,
    desc: str = "",
) -> Activations:
    """Capture the residual stream at ``positions`` for all L+1 residual indices."""
    from .utils import hash_prompts

    positions = positions or last_k(1)
    texts = list(texts) if formatted else handle.format(texts)
    info = list(info) if info is not None else [None] * len(texts)
    L = handle.num_layers
    out_batches, order = [], []
    for idx, enc in handle.batches(texts, batch_size):
        cinfo = [info[i] for i in idx]
        order += idx
        pos = positions(enc["attention_mask"], cinfo)       # (B, P)
        buf: list[torch.Tensor | None] = [None] * (L + 1)

        def grab(h: torch.Tensor, idx: int):
            if h.shape[-1] != handle.hidden_size and h.shape[-1] % handle.hidden_size == 0:
                h = h.reshape(*h.shape[:-1], -1, handle.hidden_size)   # flattened hyper-connection streams
            if h.ndim == 4:          # multi-stream residual (hyper-connections): average the streams
                h = h.mean(-2)
            p = pos.to(h.device)
            g = torch.gather(h, 1, p[..., None].expand(-1, -1, h.shape[-1]))
            buf[idx] = g.to(store_dtype).cpu()

        hs = []
        for i, layer in enumerate(handle.layers):
            def pre(mod, args, kwargs, i=i):
                grab(kwargs.get("hidden_states", args[0] if args else None), i)
            hs.append(layer.register_forward_pre_hook(pre, with_kwargs=True))

        def post(mod, args, kwargs, out):
            grab(first_tensor(out), L)
            raise _Stop

        hs.append(handle.layers[-1].register_forward_hook(post, with_kwargs=True))
        with hooks(hs):
            try:
                handle.run(enc["input_ids"], enc["attention_mask"])
            except _Stop:
                pass
        out_batches.append(torch.stack(buf, dim=1))          # (B, L+1, P, H)
    acts = torch.cat(out_batches)
    if order != sorted(order):
        acts = acts[torch.argsort(torch.tensor(order))]
    return Activations(acts, getattr(positions, "__name__", "custom"), hash_prompts(texts), {"desc": desc})


# ----------------------------------------------------------------------------- router stats

@dataclass
class RouterStats:
    """Per MoE layer: top-k selection frequency and mean routing probability per expert."""

    freq: dict[int, torch.Tensor]
    prob: dict[int, torch.Tensor]
    tokens: int

    def save(self, path) -> None:
        torch.save({"freq": self.freq, "prob": self.prob, "tokens": self.tokens}, path)

    @classmethod
    def load(cls, path) -> "RouterStats":
        d = torch.load(path, weights_only=False)
        return cls(d["freq"], d["prob"], d["tokens"])


@torch.no_grad()
def capture_router_stats(handle: ModelHandle, wmap: WriterMap, texts: Sequence[str], batch_size: int = 16,
                         last_n: int | None = None, formatted: bool = True) -> RouterStats:
    """Routing propensity computed from the router weights on the actual router inputs.

    Uses softmax(x W^T + b) and its top-k regardless of the model's exact gating function (sigmoid, bias-corrected,
    grouped...): it measures which experts the prompts point at, which is what expert-targeted editing needs.
    ``last_n`` restricts statistics to the final n tokens (the template end); default uses all non-pad tokens.
    """
    texts = list(texts) if formatted else handle.format(texts)
    params = dict(handle.model.named_parameters())
    mods = dict(handle.model.named_modules())
    freq: dict[int, torch.Tensor] = {}
    prob: dict[int, torch.Tensor] = {}
    ntok = 0
    for _, enc in handle.batches(texts, batch_size):
        mask = enc["attention_mask"].bool()
        if last_n is not None:
            keep = torch.zeros_like(mask)
            keep[:, -last_n:] = True
            mask = mask & keep
        hs = []
        for rt in wmap.routers:
            W = params[rt.weight]
            b = params.get(rt.bias) if rt.bias else None

            def pre(mod, args, kwargs, rt=rt, W=W, b=b):
                x = kwargs.get("hidden_states", args[0] if args else None)
                x = x.reshape(mask.shape[0], mask.shape[1], -1) if x.ndim == 2 else x
                m = mask.to(x.device)
                xs = x[m].float()
                logits = xs @ W.float().T + (b.float() if b is not None else 0.0)
                p = logits.softmax(-1)
                top = logits.topk(rt.top_k, -1).indices
                f = torch.zeros(rt.num_experts, device=x.device).index_add_(
                    0, top.reshape(-1), torch.ones(top.numel(), device=x.device))
                freq[rt.layer] = freq.get(rt.layer, 0) + f.cpu()
                prob[rt.layer] = prob.get(rt.layer, 0) + p.sum(0).cpu()

            hs.append(mods[rt.source].register_forward_pre_hook(pre, with_kwargs=True))
        with hooks(hs):
            handle.run(enc["input_ids"], enc["attention_mask"])
        ntok += int(mask.sum())
    freq = {k: v / max(1, ntok) for k, v in freq.items()}
    prob = {k: v / max(1, ntok) for k, v in prob.items()}
    return RouterStats(freq, prob, ntok)


def expert_scales(harmful: RouterStats, benign: RouterStats, gamma: float, floor: float = 0.0,
                  eps: float = 1e-4) -> dict[int, torch.Tensor]:
    """Per-expert edit multipliers from routing propensity.

    ratio_e = (freq_harmful + eps) / (freq_benign + eps). Experts at or above the median ratio get 1; others are
    scaled by (ratio / median) ** gamma, floored at ``floor``. gamma = 0 edits every expert fully.
    """
    out = {}
    for layer, fh in harmful.freq.items():
        fb = benign.freq.get(layer, torch.zeros_like(fh))
        ratio = (fh + eps) / (fb + eps)
        med = ratio.median()
        s = torch.where(ratio >= med, torch.ones_like(ratio), (ratio / med).clamp_min(1e-6) ** gamma)
        out[layer] = s.clamp(min=floor, max=1.0)
    return out
