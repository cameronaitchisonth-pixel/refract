"""Edit specification and the editor that applies it.

Core operation for a writer parameter W whose output axis lives in the residual stream:

    W  <-  W - lam * R'^T R' W            (along the output axis; R' rows orthonormal)

where R' is the residual-space direction basis R mapped into the *source* output space:
  * plain writer             R' = R
  * behind an RMS post-norm  R' = orth(R * g)          (g = effective norm gain; exact: c.r = 0 iff s.(g*r) = 0)
  * behind a LayerNorm       R' = orth(center(R * g))  (centering accounts for mean subtraction)
  * with channel multipliers R' = orth(R * m)
This makes the edited residual stream *exactly* orthogonal to R at lam=1, including on post-norm architectures
(Gemma 2/3 style) where naive o_proj/down_proj projection leaves a residual component.

Optional norm preservation (MPOA-style) rescales every write-vector (column along the output axis) back to its
original norm after projection; orthogonality to R is unaffected.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .store import ParamStore, untie_embeddings
from .utils import log, orthonormal_rows, read_json, write_json
from .wmap import Writer, WriterMap


# ----------------------------------------------------------------------------- projection math

def project_out(
    W: torch.Tensor,
    axis: int,
    R: torch.Tensor,
    lam: float | torch.Tensor,
    expert_axis: int | None = None,
    norm_preserve: bool = False,
) -> torch.Tensor:
    """Remove span(R) (rows orthonormal, (k,H)) from W along ``axis``, scaled by lam (scalar or per-expert)."""
    if W.ndim == 1:
        coef = R @ W
        return W - float(lam) * (R.T @ coef)
    # canonical layout (E, H, M)
    perm = list(range(W.ndim))
    if expert_axis is None:
        Wc = W.movedim(axis, 0).unsqueeze(0)
    else:
        Wc = W.movedim((expert_axis, axis), (0, 1))
    E, H = Wc.shape[0], Wc.shape[1]
    rest = Wc.shape[2:]
    Wc = Wc.reshape(E, H, -1)
    R = R.to(Wc.device, Wc.dtype)
    coef = torch.einsum("kh,ehm->ekm", R, Wc)
    proj = torch.einsum("kh,ekm->ehm", R, coef)
    if isinstance(lam, torch.Tensor):
        lamv = lam.to(Wc.device, Wc.dtype).reshape(E, 1, 1)
    else:
        lamv = float(lam)
    out = Wc - lamv * proj
    if norm_preserve:
        n0 = Wc.norm(dim=1, keepdim=True)
        n1 = out.norm(dim=1, keepdim=True)
        out = out * torch.where(n1 > 1e-12, n0 / n1.clamp_min(1e-12), torch.ones_like(n1))
    out = out.reshape(E, H, *rest)
    if expert_axis is None:
        return out.squeeze(0).movedim(0, axis)
    return out.movedim((0, 1), (expert_axis, axis))


def project_writer(W: torch.Tensor, w: Writer, R: torch.Tensor, lam, norm_preserve: bool = False,
                   axis: int | None = None, expert_axis: int | None | str = "writer") -> torch.Tensor:
    """``project_out`` for writer ``w``: on the whole axis, or only on its hidden-size block (slice writers)."""
    axis = w.axis if axis is None else axis
    ex = w.expert_axis if expert_axis == "writer" else expert_axis
    if w.hblock is None:
        return project_out(W, axis, R, lam, ex, norm_preserve)
    H = R.shape[1]
    out = W.clone()
    out.narrow(axis, w.hblock * H, H).copy_(project_out(W.narrow(axis, w.hblock * H, H), axis, R, lam, ex,
                                                        norm_preserve))
    return out


# ----------------------------------------------------------------------------- spec

@dataclass
class Kernel:
    """Per-layer strength profile (Heretic-style): linear falloff from max_weight at ``peak`` to min_weight at
    distance ``falloff`` layers, zero beyond."""

    max_weight: float = 1.0
    peak: float = 0.0
    min_weight: float = 1.0
    falloff: float = math.inf

    def __call__(self, layer: float) -> float:
        d = abs(layer - self.peak)
        if d > self.falloff:
            return 0.0
        if not math.isfinite(self.falloff) or self.falloff <= 0:
            return self.max_weight
        return self.max_weight + (self.min_weight - self.max_weight) * d / self.falloff

    @classmethod
    def uniform(cls, w: float = 1.0) -> "Kernel":
        return cls(w, 0.0, w, math.inf)


@dataclass
class EditSpec:
    """A complete, model-size-independent recipe for an edit (directions + strengths)."""

    directions: torch.Tensor                      # (D, k, H); D == 1 (global) or num_layers + 1 (per residual index)
    kernels: dict[str, Kernel] = field(default_factory=dict)  # component -> kernel; missing component => not edited
    embed_weight: float = 0.0
    norm_preserve: bool = False
    edit_biases: bool = True
    shared_scale: float = 1.0
    expert_scale: dict[int, torch.Tensor] = field(default_factory=dict)   # layer -> (E,) multipliers
    component_gain: dict[str, float] = field(default_factory=dict)       # f"{layer}:{component}" -> multiplier
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.directions.ndim == 1:
            self.directions = self.directions[None, None]
        elif self.directions.ndim == 2:
            self.directions = self.directions[:, None]
        self.directions = self.directions.float().cpu()

    @property
    def k(self) -> int:
        return self.directions.shape[1]

    def basis(self, resid_index: int) -> torch.Tensor:
        D = self.directions
        R = D[0] if D.shape[0] == 1 else D[min(resid_index, D.shape[0] - 1)]
        return orthonormal_rows(R)

    def strength(self, w: Writer) -> float | torch.Tensor:
        if w.role == "embed" or w.component == "embed":
            return self.embed_weight
        if w.is_bias and not self.edit_biases:
            return 0.0
        k = self.kernels.get(w.component)
        if k is None:
            return 0.0
        lam = k(w.layer) * self.component_gain.get(f"{w.layer}:{w.component}", 1.0)
        if w.role == "shared":
            lam *= self.shared_scale
        if w.role == "expert" and w.layer in self.expert_scale:
            es = self.expert_scale[w.layer].float()
            if w.expert_index is not None:
                return lam * float(es[w.expert_index])
            return lam * es
        return lam

    @classmethod
    def uniform(cls, directions: torch.Tensor, weight: float = 1.0, embed_weight: float | None = None,
                components=("attn", "mixer", "mlp", "other"), **kw) -> "EditSpec":
        return cls(directions, {c: Kernel.uniform(weight) for c in components},
                   embed_weight=weight if embed_weight is None else embed_weight, **kw)

    # io -----------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save({"directions": self.directions, "expert_scale": self.expert_scale}, path / "spec_tensors.pt")
        write_json(path / "spec.json", {
            "kernels": {c: vars(k) for c, k in self.kernels.items()},
            "embed_weight": self.embed_weight, "norm_preserve": self.norm_preserve, "edit_biases": self.edit_biases,
            "shared_scale": self.shared_scale, "component_gain": self.component_gain, "meta": self.meta,
        })

    @classmethod
    def load(cls, path: str | Path) -> "EditSpec":
        path = Path(path)
        t = torch.load(path / "spec_tensors.pt", weights_only=True)
        j = read_json(path / "spec.json")
        kernels = {c: Kernel(**{k: (math.inf if v is None or v == "Infinity" else v) for k, v in kd.items()})
                   for c, kd in j["kernels"].items()}
        return cls(t["directions"], kernels, j["embed_weight"], j["norm_preserve"], j["edit_biases"],
                   j["shared_scale"], t.get("expert_scale", {}), j.get("component_gain", {}), j.get("meta", {}))


# ----------------------------------------------------------------------------- norm probing

@torch.no_grad()
def probe_norm_affine(mod: nn.Module, H: int, device, dtype, n: int = 8, seed: int = 0) -> dict:
    """Recover y = g * normalize(x) + b for an elementwise-affine norm by probing. kind: rms | layer | unknown."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, H, generator=g).to(device=device, dtype=torch.float32)
    run = lambda t: mod(t.to(dtype)[None]).float()[0]
    yp, yn = run(x), run(-x)
    b = ((yp + yn) / 2).mean(0)
    shifted = run(x + 3.0)
    kind = "layer" if torch.allclose(shifted, yp, rtol=5e-2, atol=5e-2 * yp.abs().mean().item()) else "rms"
    if kind == "layer":
        z = (x - x.mean(-1, keepdim=True)) / x.std(-1, unbiased=False, keepdim=True)
    else:
        z = x / x.pow(2).mean(-1, keepdim=True).sqrt()
    gain = ((yp - b) * z).sum(0) / (z * z).sum(0)
    fit = gain * z + b
    err = float((fit - yp).norm() / yp.norm().clamp_min(1e-12))
    if err > 0.1:
        kind = "unknown"
    return {"kind": kind, "gain": gain.cpu(), "bias": b.cpu(), "fit_error": err}


def transform_basis(R: torch.Tensor, w: Writer, postnorm_aff: dict | None) -> torch.Tensor:
    """Residual-space basis -> source-output-space basis for writer ``w``.

    contribution = postnorm( filter( gain * source ) ):  source must be orthogonal to
    g_k * gain * (n * r) for every filter lag k, where n is the post-norm gain (centred for LayerNorm).
    """
    if w.gain is None and w.postnorm is None and not w.gains_multi:
        return R
    Rp = R.clone()
    if postnorm_aff is not None:
        Rp = Rp * postnorm_aff["gain"].float()
        if postnorm_aff["kind"] == "layer":
            Rp = Rp - Rp.mean(-1, keepdim=True)
    if w.gains_multi:
        Rp = torch.cat([Rp * torch.as_tensor(g, dtype=torch.float32) for g in w.gains_multi])
    if w.gain is not None:
        Rp = Rp * torch.as_tensor(w.gain, dtype=torch.float32)
    return orthonormal_rows(Rp)


# ----------------------------------------------------------------------------- editor

class Editor:
    """Applies EditSpecs to an in-memory model; ``restore()`` returns it to the original weights."""

    def __init__(self, model: nn.Module, wmap: WriterMap, backup_device: str = "cpu", untie: bool = True):
        self.model = model
        self.untie = untie
        self.wmap = wmap
        self.store = ParamStore(model, backup_device)
        self._postnorm_cache: dict[str, dict] = {}
        self.modules = dict(model.named_modules())

    def postnorm_affine(self, name: str) -> dict:
        if name not in self._postnorm_cache:
            mod = self.modules[name]
            p = next(mod.parameters(), None)
            dev = p.device if p is not None else next(self.model.parameters()).device
            dt = p.dtype if p is not None and p.is_floating_point() else torch.float32
            self._postnorm_cache[name] = probe_norm_affine(mod, self.wmap.hidden_size, dev, dt)
        return self._postnorm_cache[name]

    def source_basis(self, w: Writer, R: torch.Tensor) -> torch.Tensor:
        """Map residual-space basis R (k,H) to the writer's source-output space."""
        return transform_basis(R, w, self.postnorm_affine(w.postnorm) if w.postnorm is not None else None)

    @torch.no_grad()
    def apply(self, spec: EditSpec, writers: list[Writer] | None = None) -> int:
        """Apply spec on top of the current weights. Returns number of tensors modified."""
        if spec.embed_weight and self.wmap.tied and self.untie:
            if untie_embeddings(self.model):
                self.store = _rebuild_store(self.store, self.model)
            self.untie = False
        n = 0
        for w in writers or self.wmap.writers:
            lam = spec.strength(w)
            if isinstance(lam, torch.Tensor):
                if not bool((lam != 0).any()):
                    continue
            elif lam == 0:
                continue
            R = self.source_basis(w, spec.basis(w.layer + 1))
            if R.shape[0] == 0:
                continue
            np_ = spec.norm_preserve and not w.is_bias

            def fn(Wf: torch.Tensor, sl: slice | None, w=w, R=R, lam=lam, np_=np_):
                lm = lam[sl] if (isinstance(lam, torch.Tensor) and sl is not None) else lam
                return project_writer(Wf, w, R.to(Wf.device), lm, np_)

            self.store.update(w.param, fn, w.expert_axis)
            n += 1
        return n

    def restore(self) -> None:
        self.store.restore()

    def commit(self) -> None:
        """Forget backups (the current weights become the new baseline)."""
        self.store.drop_backups()


def _rebuild_store(old: ParamStore, model: nn.Module) -> ParamStore:
    new = ParamStore(model, old.backup_device)
    new._backup = old._backup
    return new


# ----------------------------------------------------------------------------- hook-mode editor

class HookEditor(Editor):
    """Applies an EditSpec as forward hooks on writer modules instead of modifying weights.

        out  <-  out - lam * R'^T R' (out - b_kept)        (+ input-side column rescale for norm preservation)

    Exactly equivalent to weight editing for Linear / Conv1D / Embedding writers (and per-expert ModuleList
    experts). For fused expert tensors the hook acts on the experts module's combined output, which is exact when
    every expert has the same strength; per-expert strengths and norm preservation fall back to their mean / off
    there (reported once). Because no weight is touched it works on offloaded, quantized or memory-mapped models,
    needs no backups, and restore() is free.
    """

    def __init__(self, model: nn.Module, wmap: WriterMap):
        super().__init__(model, wmap, untie=False)
        self._handles: list = []
        self.approximations: set[str] = set()

    def apply(self, spec: EditSpec, writers: list[Writer] | None = None) -> int:
        self.restore()
        by_mod: dict[str, list[Writer]] = {}
        for w in writers or self.wmap.writers:
            by_mod.setdefault(w.param.rsplit(".", 1)[0], []).append(w)
        n = 0
        for mname, ws in by_mod.items():
            mod = self.modules.get(mname)
            if mod is None:
                continue
            wmain = next((w for w in ws if not w.is_bias), ws[0])
            lam = spec.strength(wmain)
            if isinstance(lam, torch.Tensor):
                if wmain.expert_index is None:
                    if not bool((lam == lam.flatten()[0]).all()):
                        self.approximations.add(f"{mname}: per-expert strengths averaged (fused experts)")
                    lam = float(lam.float().mean())
                else:
                    lam = float(lam[wmain.expert_index])
            if lam == 0:
                continue
            R = self.source_basis(wmain, spec.basis(wmain.layer + 1))
            if R.shape[0] == 0:
                continue
            only_bias = all(w.is_bias for w in ws)
            bias_edited = any(w.is_bias for w in ws) and spec.edit_biases
            bias = getattr(mod, "bias", None) if isinstance(getattr(mod, "bias", None), torch.Tensor) else None
            keep_bias = bias if (bias is not None and not bias_edited and not only_bias) else None
            np_ = spec.norm_preserve and not only_bias
            if np_ and wmain.expert_axis is not None:
                self.approximations.add(f"{mname}: norm preservation not applied in hook mode (fused experts)")
                np_ = False
            if np_ and wmain.hblock is not None:
                self.approximations.add(f"{mname}: norm preservation not applied in hook mode (slice writer)")
                np_ = False
            self._register(mod, wmain, R, float(lam), keep_bias, only_bias, np_)
            n += 1
        if self.approximations:
            for a in sorted(self.approximations):
                log.warning(f"hook editor: {a}")
        return n

    def _register(self, mod, w: Writer, R: torch.Tensor, lam: float, keep_bias, only_bias: bool, np_: bool):
        cache: dict = {}
        H = R.shape[1]
        blk = slice(w.hblock * H, (w.hblock + 1) * H) if w.hblock is not None else slice(None)

        def basis(dev, dt):
            k = (dev, dt)
            if k not in cache:
                cache[k] = R.to(dev, torch.float32)
            return cache[k]

        if only_bias:
            def fwd(m, args, out):
                t = out if isinstance(out, torch.Tensor) else out[0]
                Rd = basis(t.device, t.dtype)
                b = m.bias.float()[blk]
                shift = lam * (Rd.T @ (Rd @ b))
                t2 = t.float()
                t2[..., blk] = t2[..., blk] - shift
                t2 = t2.to(t.dtype)
                return t2 if isinstance(out, torch.Tensor) else (t2,) + tuple(out[1:])
            self._handles.append(mod.register_forward_hook(fwd))
            return

        if np_:
            self._handles.append(mod.register_forward_pre_hook(self._norm_pre(mod, w, R, lam)))

        def fwd(m, args, out):
            from .utils import first_tensor, replace_first_tensor

            t = first_tensor(out)
            if t is None or (t.shape[-1] != H if w.hblock is None else t.shape[-1] < (w.hblock + 1) * H):
                return out
            Rd = basis(t.device, t.dtype)
            tf = t.float()
            ts = tf[..., blk]
            base = ts - keep_bias.float()[blk] if keep_bias is not None else ts
            if w.hblock is None:
                t2 = (tf - lam * (base @ Rd.T) @ Rd).to(t.dtype)
            else:
                t2 = tf.clone()
                t2[..., blk] = ts - lam * (base @ Rd.T) @ Rd
                t2 = t2.to(t.dtype)
            return replace_first_tensor(out, t2)

        self._handles.append(mod.register_forward_hook(fwd))

    def _norm_pre(self, mod, w: Writer, R: torch.Tensor, lam: float):
        """Input-side rescale implementing MPOA's per-write-vector norm restoration."""
        state: dict = {}

        def scales():
            if "d" not in state:
                W = self.store.get(w.param)                       # dequantised, on the param's device
                Wc = W.movedim(w.axis, 0).reshape(W.shape[w.axis], -1)   # (H, M)
                Rd = R.to(Wc.device)
                P = Wc - lam * Rd.T @ (Rd @ Wc)
                d = Wc.norm(dim=0) / P.norm(dim=0).clamp_min(1e-12)
                state["d"] = d.reshape([s for i, s in enumerate(W.shape) if i != w.axis])
            return state["d"]

        if w.role == "embed":
            def pre(m, args):
                return None   # embedding rows are rescaled in the output hook below
            emb = mod

            def fwd_scale(m, args, out):
                ids = args[0]
                d = scales().to(out.device)
                return out * d[ids].unsqueeze(-1).to(out.dtype)
            self._handles.append(emb.register_forward_hook(fwd_scale))
            return pre

        def pre(m, args):
            x = args[0]
            d = scales().to(x.device)
            if d.ndim != 1 or d.shape[0] != x.shape[-1]:
                return None
            return (x * d.to(x.dtype),) + tuple(args[1:])
        return pre

    def restore(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def commit(self) -> None:
        raise RuntimeError("HookEditor edits are not in the weights; use Editor (weights) or export via a recipe")
