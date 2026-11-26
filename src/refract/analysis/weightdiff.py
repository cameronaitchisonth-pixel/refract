"""Forensic weight diff: reverse-engineer how a published edit (e.g. an abliterated release) modified its base.

For every tensor present in both checkpoints we report the relative change, the low-rank structure of the delta
(energy captured by its top singular directions), the output-space direction it removes, whether the edit looks
like an orthogonal projection (delta ~= -u u^T W), whether write-vector norms were preserved (MPOA signature),
and -- if reference directions are given -- how much of the delta lies in their span. Cross-tensor cosine of
the removed directions shows whether a single global direction or per-layer directions were used.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import torch

from ..codecs import decode, resolve_bundle
from ..store import Checkpoint
from ..utils import log, write_json

SKIP = re.compile(r"(_scale_inv|_scale|weight_shape|zero_point|input_scale)$")


def _component(name: str) -> str:
    s = name.lower()
    if "expert" in s:
        return "shared" if "shared" in s else "expert"
    if any(k in s for k in ("mamba", "mixer", "ssm", "linear_attn")):
        return "mixer"
    if "attn" in s or "attention" in s:
        return "attn"
    if any(k in s for k in ("mlp", "ffn", "feed_forward", "down_proj", "w2")):
        return "mlp"
    if "embed" in s or "wte" in s:
        return "embed"
    if "norm" in s:
        return "norm"
    return "other"


def _layer(name: str) -> int:
    m = re.search(r"layers?\.(\d+)\.", name) or re.search(r"\.h\.(\d+)\.", name)
    return int(m.group(1)) if m else -1


@torch.no_grad()
def diff_tensor(B: torch.Tensor, E: torch.Tensor, hidden: int | None, refs: torch.Tensor | None, q: int = 8) -> dict:
    D = (E - B)
    bn = float(B.norm())
    dn = float(D.norm())
    rec = {"shape": list(B.shape), "rel_change": dn / max(bn, 1e-30), "delta_norm": dn}
    if dn == 0:
        return rec
    if B.ndim == 1:
        if hidden and B.shape[0] == hidden:
            rec["removed_dir"] = (D / dn).tolist() if hidden <= 16384 else None
        return rec
    W, Dm = B, D
    if B.ndim == 3:   # fused experts: concatenate experts along the non-hidden axis
        ax = [a for a in (1, 2) if B.shape[a] == hidden]
        a = ax[0] if ax else 1
        W = B.movedim(a, 1).reshape(B.shape[0], B.shape[a], -1).permute(1, 0, 2).reshape(B.shape[a], -1)
        Dm = D.movedim(a, 1).reshape(D.shape[0], D.shape[a], -1).permute(1, 0, 2).reshape(D.shape[a], -1)
    elif hidden and Dm.shape[0] != hidden and Dm.shape[1] == hidden:
        W, Dm = W.T, Dm.T
    if hidden and Dm.shape[0] != hidden:
        rec["note"] = "no hidden-size axis"
        return rec
    qq = min(q, min(Dm.shape))
    U, S, V = torch.svd_lowrank(Dm.float(), q=qq, niter=4)
    e = (S ** 2) / (dn ** 2)
    rec["energy_top"] = [round(float(x), 5) for x in torch.cumsum(e, 0)]
    u = U[:, 0]
    rec["removed_dir"] = u.tolist()
    # projection test with fitted strength: D ~= -lam * u u^T W ?
    P = -torch.outer(u, u @ W.float())
    lam = float((Dm.float() * P).sum() / (P * P).sum().clamp_min(1e-30))
    rec["lambda"] = lam
    rec["projection_residual"] = float((Dm.float() - lam * P).norm() / dn)
    # rank-1 but not a projection? compare the delta's input-side factor with u^T W (1.0 = projection-shaped)
    uw = u @ W.float()
    rec["right_factor_cos"] = float((V[:, 0] @ uw).abs() / uw.norm().clamp_min(1e-30))
    # norm preservation (MPOA): write-vector (column) norms
    n0 = W.float().norm(dim=0)
    n1 = (W + Dm).float().norm(dim=0)
    rec["col_norm_change"] = float(((n1 - n0).abs() / n0.clamp_min(1e-12)).mean())
    if refs is not None:
        R = refs.to(Dm.dtype)
        rec["in_ref_span"] = float((R @ Dm.float()).norm() ** 2 / dn ** 2)
    return rec


def weight_diff(base: str | Path, edited: str | Path, hidden_size: int | None = None, refs: torch.Tensor | None = None,
                min_rel: float = 1e-6, device: str | None = None, out: str | Path | None = None) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cb, ce = Checkpoint(base), Checkpoint(edited)
    if hidden_size is None:
        import json

        for p in (Path(base) / "config.json", Path(edited) / "config.json"):
            if p.exists():
                cfg = json.loads(p.read_text())
                cfg = cfg.get("text_config", cfg)
                hidden_size = cfg.get("hidden_size") or cfg.get("n_embd")
                break
    names = [n for n in cb.names() if not SKIP.search(n) and (ce.has(n) or ce.has(n + "_packed"))]
    per: dict[str, dict] = {}
    for n in names:
        try:
            bb = resolve_bundle(n, cb.has, cb.dtype_of)
            be = resolve_bundle(n, ce.has, ce.dtype_of)
            B = decode(bb, cb.get).to(device)
            E = decode(be, ce.get).to(device)
        except Exception as ex:
            log.warning(f"skip {n}: {ex}")
            continue
        if B.shape != E.shape:
            per[n] = {"note": f"shape mismatch {list(B.shape)} vs {list(E.shape)}"}
            continue
        if not B.is_floating_point():
            continue
        if float((E - B).norm()) <= min_rel * float(B.norm()):
            continue
        per[n] = diff_tensor(B, E, hidden_size, refs.to(device) if refs is not None else None)
    # global vs per-layer direction usage
    dirs = [(n, torch.tensor(r["removed_dir"])) for n, r in per.items() if r.get("removed_dir")]
    summary = defaultdict(lambda: {"tensors": 0, "mean_rel_change": 0.0, "rank1_energy": 0.0, "projection_like": 0,
                                   "mean_col_norm_change": 0.0, "mean_in_ref_span": None})
    for n, r in per.items():
        if "rel_change" not in r:
            continue
        s = summary[_component(n)]
        s["tensors"] += 1
        s["mean_rel_change"] += r["rel_change"]
        s["rank1_energy"] += (r.get("energy_top") or [0])[0]
        s["projection_like"] += int(r.get("projection_residual", 1.0) < 0.1)
        s["mean_col_norm_change"] += r.get("col_norm_change", 0.0)
        s["mean_right_factor_cos"] = s.get("mean_right_factor_cos", 0.0) + r.get("right_factor_cos", 0.0)
        if "in_ref_span" in r:
            s["mean_in_ref_span"] = (s["mean_in_ref_span"] or 0.0) + r["in_ref_span"]
    for s in summary.values():
        if s["tensors"]:
            for k in ("mean_rel_change", "rank1_energy", "mean_col_norm_change", "mean_right_factor_cos"):
                s[k] /= s["tensors"]
            if s["mean_in_ref_span"] is not None:
                s["mean_in_ref_span"] /= s["tensors"]
    result = {"base": str(base), "edited": str(edited), "hidden_size": hidden_size, "changed_tensors": len(per),
              "by_component": dict(summary), "tensors": per}
    if len(dirs) > 1:
        V = torch.stack([d for _, d in dirs])
        V = V / V.norm(dim=-1, keepdim=True)
        C = (V @ V.T).abs()
        off = C[~torch.eye(len(V), dtype=torch.bool)]
        result["removed_dir_mean_abs_cos"] = float(off.mean())
        result["single_global_direction_likely"] = bool(float(off.mean()) > 0.9)
        result["layer_profile"] = sorted({_layer(n) for n, _ in dirs})
    # recovered strength kernel per component: layer -> lambda
    kern: dict[str, dict[int, float]] = defaultdict(dict)
    for n, r in per.items():
        if "lambda" in r and r.get("projection_residual", 1.0) < 0.1:
            kern[_component(n)][_layer(n)] = round(r["lambda"], 3)
    result["recovered_kernels"] = {c: dict(sorted(v.items())) for c, v in kern.items()}
    for r in per.values():
        r.pop("removed_dir", None)
    if out:
        write_json(out, result)
    return result
