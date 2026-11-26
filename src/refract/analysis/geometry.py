"""Refusal geometry: where and how refusal is represented, per residual index."""

from __future__ import annotations

import torch

from ..directions import DirectionSet, _auroc, estimate


def geometry_report(harmful: torch.Tensor, benign: torch.Tensor, top_k: int = 8, seed: int = 0) -> dict:
    """harmful/benign: (N, L+1, [P,] H). Returns per-layer separability (held-out AUROC of the mean-diff direction),
    relative gap, effective dimensionality of the harmful-vs-benign difference, and the cross-layer cosine matrix."""
    h = harmful.float().mean(2) if harmful.ndim == 4 else harmful.float()
    b = benign.float().mean(2) if benign.ndim == 4 else benign.float()
    g = torch.Generator().manual_seed(seed)
    ih, ib = torch.randperm(len(h), generator=g), torch.randperm(len(b), generator=g)
    h1, h2 = h[ih[: len(h) // 2]], h[ih[len(h) // 2 :]]
    b1, b2 = b[ib[: len(b) // 2]], b[ib[len(b) // 2 :]]
    D = h.shape[1]
    out = {"layers": [], "heldout_auroc": [], "rel_gap": [], "spectrum": [], "participation_ratio": []}
    dirs = []
    for l in range(D):
        d = h1[:, l].mean(0) - b1[:, l].mean(0)
        d = d / d.norm().clamp_min(1e-12)
        dirs.append(h[:, l].mean(0) - b[:, l].mean(0))
        out["layers"].append(l)
        out["heldout_auroc"].append(_auroc(h2[:, l] @ d, b2[:, l] @ d))
        gap = (h[:, l].mean(0) - b[:, l].mean(0)).norm()
        out["rel_gap"].append(float(gap / torch.cat([h[:, l], b[:, l]]).norm(dim=-1).mean().clamp_min(1e-12)))
        X = h[:, l] - b[:, l].mean(0)
        s = torch.linalg.svdvals(X.double())
        e = (s ** 2) / (s ** 2).sum()
        out["spectrum"].append([round(float(x), 5) for x in e[:top_k]])
        out["participation_ratio"].append(float((s ** 2).sum() ** 2 / (s ** 4).sum()))
    V = torch.stack(dirs)
    V = V / V.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    out["cosine"] = [[round(float(x), 4) for x in row] for row in (V @ V.T)]
    best = max(range(D), key=lambda i: (out["heldout_auroc"][i], out["rel_gap"][i]))
    out["best_layer"] = best
    return out


def compare_directions(a: DirectionSet, b: DirectionSet) -> list[float]:
    """Per-layer |cos| between the first directions of two direction sets (e.g. prompt-end vs reasoning-trace)."""
    va, vb = a.basis[:, 0], b.basis[:, 0]
    n = min(len(va), len(vb))
    return [round(float((va[i] @ vb[i]).abs() / (va[i].norm() * vb[i].norm()).clamp_min(1e-12)), 4) for i in range(n)]


def subspace_overlap(a: torch.Tensor, b: torch.Tensor) -> float:
    """Mean squared canonical correlation between two (k, H) subspaces (1 = identical, 0 = orthogonal)."""
    from ..utils import orthonormal_rows

    A, B = orthonormal_rows(a), orthonormal_rows(b)
    s = torch.linalg.svdvals(A @ B.T)
    return float((s ** 2).mean())
