"""Refusal-direction estimators over captured activations.

All estimators take harmful / benign activation tensors of shape (N, L+1, H) and return a DirectionSet with an
orthonormal (k, H) basis per residual index.

Methods
  mean_diff   difference in means (Arditi et al. 2024)
  pca         mean_diff + top (k-1) principal components of harmful activations (relative to the benign mean)
              after removing the mean-diff direction: a multi-direction refusal subspace
  cluster     k-means on harmful activations (benign-mean-centred, normalised); centroid directions, i.e. one
              direction per harm "mode" (SOM-directions style, cheaper)
  lda         shrinkage Fisher discriminant Sigma^-1 (mu_h - mu_b): accounts for benign variance along the gap
Option ``projected`` orthogonalises every direction against the benign mean direction (projected abliteration).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .utils import orthonormal_rows


@dataclass
class DirectionSet:
    basis: torch.Tensor          # (L+1, k, H), orthonormal rows per layer
    method: str
    scores: dict = field(default_factory=dict)   # per-layer diagnostics

    @property
    def num_resid(self) -> int:
        return self.basis.shape[0]

    def at(self, layer_float: float) -> torch.Tensor:
        """Basis interpolated at a fractional residual index -> (k, H)."""
        L = self.num_resid - 1
        x = min(max(layer_float, 0.0), float(L))
        lo, hi = int(x), min(int(x) + 1, L)
        t = x - lo
        R = (1 - t) * self.basis[lo] + t * self.basis[hi]
        return orthonormal_rows(R)

    def global_(self, layer_float: float) -> torch.Tensor:
        return self.at(layer_float)[None]              # (1, k, H)

    def save(self, path) -> None:
        torch.save({"basis": self.basis, "method": self.method, "scores": self.scores}, path)

    @classmethod
    def load(cls, path) -> "DirectionSet":
        d = torch.load(path, weights_only=False)
        return cls(d["basis"], d["method"], d.get("scores", {}))


def _auroc(pos: torch.Tensor, neg: torch.Tensor) -> float:
    s = torch.cat([pos, neg])
    ranks = s.argsort().argsort().double() + 1
    n1, n0 = len(pos), len(neg)
    return float((ranks[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _kmeans(X: torch.Tensor, k: int, iters: int = 50, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    C = X[torch.randperm(len(X), generator=g)[:k]].clone()
    for _ in range(iters):
        a = torch.cdist(X, C).argmin(1)
        for j in range(k):
            m = a == j
            if m.any():
                C[j] = X[m].mean(0)
    return C, a


def estimate(harmful: torch.Tensor, benign: torch.Tensor, method: str = "mean_diff", k: int = 1,
             projected: bool = False, shrinkage: float = 0.1, seed: int = 0) -> DirectionSet:
    harmful, benign = harmful.float(), benign.float()
    if harmful.ndim == 4:
        harmful = harmful.mean(2)
    if benign.ndim == 4:
        benign = benign.mean(2)
    N, D, H = harmful.shape
    bases = []
    gaps, aurocs, rel = [], [], []
    for l in range(D):
        h, b = harmful[:, l].double(), benign[:, l].double()
        mu_h, mu_b = h.mean(0), b.mean(0)
        diff = mu_h - mu_b
        if method == "mean_diff":
            R = diff[None]
        elif method == "pca":
            d0 = diff / diff.norm().clamp_min(1e-12)
            X = h - mu_b
            X = X - (X @ d0)[:, None] * d0
            if k > 1:
                _, _, Vt = torch.linalg.svd(X - X.mean(0), full_matrices=False)
                R = torch.cat([d0[None], Vt[: k - 1]])
            else:
                R = d0[None]
        elif method == "cluster":
            X = h - mu_b
            Xn = X / X.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            C, a = _kmeans(Xn.float(), k, seed=seed)
            sizes = torch.bincount(a, minlength=k)
            order = sizes.argsort(descending=True)
            R = torch.stack([X[a == j].mean(0) if (a == j).any() else diff for j in order.tolist()])
        elif method == "lda":
            Xc = torch.cat([h - mu_h, b - mu_b])
            S = Xc.T @ Xc / len(Xc)
            tr = S.diagonal().mean()
            S = (1 - shrinkage) * S + shrinkage * tr * torch.eye(H, dtype=S.dtype)
            w = torch.linalg.solve(S, diff)
            R = w[None]
        else:
            raise ValueError(f"unknown method {method}")
        if projected:
            bh = mu_b / mu_b.norm().clamp_min(1e-12)
            R = R - (R @ bh)[:, None] * bh[None]
        Rb = orthonormal_rows(R.float()) if float(R.norm()) > 1e-8 * float(mu_h.norm() + 1e-30) else torch.zeros(0, H)
        want = max(1, k if method in ("pca", "cluster") else 1)
        if Rb.shape[0] < want:   # undefined / degenerate directions (e.g. identical last-token embeddings) -> zeros
            Rb = torch.cat([Rb, torch.zeros(want - Rb.shape[0], H)])
        bases.append(Rb[:want])
        d0 = Rb[0].double()
        aurocs.append(_auroc(h @ d0, b @ d0) if float(d0.norm()) > 0 else 0.5)
        gaps.append(float(diff.norm()))
        rel.append(float(diff.norm() / torch.cat([h, b]).norm(dim=-1).mean().clamp_min(1e-12)))
    width = max(x.shape[0] for x in bases)
    basis = torch.stack([torch.cat([x, torch.zeros(width - x.shape[0], H)]) for x in bases])
    return DirectionSet(basis, method + ("+proj" if projected else ""),
                        {"gap_norm": gaps, "rel_gap": rel, "auroc": aurocs})


def cosine_matrix(ds: DirectionSet) -> torch.Tensor:
    v = ds.basis[:, 0]
    v = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return v @ v.T
