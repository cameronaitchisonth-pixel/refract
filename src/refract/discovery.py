"""Model-agnostic discovery of residual-stream writers by probing.

Algorithm (per distinct decoder-layer signature, then replicated by name):

1. Run one forward pass on random tokens, recording every submodule's inputs/outputs inside representative layers.
2. Residual decomposition: find the smallest set of submodules whose outputs, with per-channel gains,
   reconstruct ``layer_out - layer_in`` exactly (least squares, per channel). These are the *contributions*.
3. A parameter-free contribution is a wrapper (post-norm, dropout, scaler). Its *source* is the module whose output
   matches the wrapper's input. Scale-invariant wrappers become post-norms (their affine gain is probed later).
4. Writer test: for each parameter in the source with an axis of size ``hidden_size``, add a large rank-1
   perturbation ``alpha * r (x) u`` along that axis and replay the source module. The parameter is a writer on that axis
   iff the output change is parallel to ``r`` at every token. This is exactly the property projection editing relies on,
   so it handles Linear, Conv1D (transposed), biases and fused 3-D expert tensors in any layout.
5. Pre-layer contributions (token / position embeddings, embedding norms) are found the same way against the
   input of layer 0.
6. Verification: apply a full-strength projection of a random direction to every writer and check that the
   residual stream becomes orthogonal to it at every layer.
"""

from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

from .model import ModelHandle
from .store import ParamStore
from .utils import dtype_tolerance, first_tensor, hooks, log, pattern_of, replace_first_tensor
from .wmap import Router, Writer, WriterMap


class DiscoveryError(RuntimeError):
    pass


@dataclass
class _Rec:
    inputs: dict[str, tuple[tuple, dict]] = field(default_factory=dict)
    outputs: dict[str, torch.Tensor] = field(default_factory=dict)
    full: dict[str, Any] = field(default_factory=dict)          # raw module outputs (for clamping)
    layer_call: tuple[tuple, dict] | None = None
    layer_in: torch.Tensor | None = None
    layer_out: torch.Tensor | None = None
    active: bool = False                                          # inside the layer's own forward
    called_in: set = field(default_factory=set)                   # submodules called by the layer's forward
    called_out: set = field(default_factory=set)                  # ... called by someone else (the parent model)

    def outside(self) -> list[str]:
        """Top-most submodules that the parent invokes outside the layer's forward (e.g. a reference model calling
        ``layer.engram(h)`` between blocks). Their effect is on the residual *before* this layer's input."""
        only = self.called_out - self.called_in
        return sorted(n for n in only if not any(o != n and _is_ancestor(o, n) for o in only))


def layer_signature(layer: nn.Module) -> tuple:
    return (type(layer).__name__,
            tuple(sorted({(pattern_of(n), tuple(p.shape)) for n, p in layer.named_parameters()})))


def _component_of(name: str, has_experts: bool) -> str:
    s = name.lower()
    if any(k in s for k in ("mamba", "ssm", "mixer", "linear_attn", "linear_attention", "conv", "rwkv", "recurrent")):
        return "mixer"
    if any(k in s for k in ("attn", "attention")):
        return "attn"
    if has_experts or any(k in s for k in ("mlp", "ffn", "feed_forward", "moe", "expert", "fc", "dense_h")):
        return "mlp"
    return "other"


def _top_k(cfg: Any) -> int:
    for k in ("num_experts_per_tok", "moe_topk", "top_k", "num_experts_per_token", "moe_k", "n_activated_experts"):
        v = getattr(cfg, k, None)
        if isinstance(v, int) and v > 0:
            return v
    return 1


def _conform(o: torch.Tensor | None, shape: torch.Size) -> torch.Tensor | None:
    """View a module output in residual shape: exact, token-flattened (B*T, H), or broadcastable (1, T, H)."""
    if o is None or o.shape[-1] != shape[-1]:
        return None
    if o.shape == shape:
        return o
    if o.numel() == shape.numel():
        return o.reshape(shape)
    if o.ndim == len(shape) - 1 and tuple(o.shape[:-1]) == tuple(shape[:-2]):
        return o.unsqueeze(-2).expand(shape)          # one stream -> hyper-connection streams
    try:
        return o.expand(shape)
    except RuntimeError:
        return None


def as_streams(h: torch.Tensor, H: int) -> torch.Tensor:
    """View a residual whose width is a multiple of hidden_size (flattened hyper-connection streams) as (..., m, H)."""
    if h.shape[-1] == H or h.shape[-1] % H:
        return h
    return h.reshape(*h.shape[:-1], h.shape[-1] // H, H)


def _depth(name: str) -> int:
    return 0 if not name else name.count(".") + 1


def _is_ancestor(a: str, b: str) -> bool:
    return b.startswith(a + ".") if a else True


# ----------------------------------------------------------------------------- recording

def _record(handle: ModelHandle, ids: torch.Tensor, rep_layers: list[int], pre_modules: list[str]) -> tuple[dict[int, _Rec], _Rec]:
    model = handle.model
    recs = {i: _Rec() for i in rep_layers}
    pre = _Rec()
    hs: list = []

    def mk_pre(rec: _Rec, name: str):
        def f(mod, args, kwargs):
            rec.inputs[name] = (args, kwargs)
            (rec.called_in if rec.active else rec.called_out).add(name)
        return f

    def mk_out(rec: _Rec, name: str):
        def f(mod, args, kwargs, out):
            t = first_tensor(out)
            if t is not None:
                rec.outputs[name] = t.detach().clone()
            rec.full[name] = out
        return f

    for i in rep_layers:
        layer = handle.layers[i]
        rec = recs[i]

        def lin(mod, args, kwargs, rec=rec):
            h = kwargs.get("hidden_states", args[0] if args else None)
            rec.layer_in = h.detach().clone()
            rec.layer_call = (args, kwargs)
            rec.active = True

        def lout(mod, args, kwargs, out, rec=rec):
            rec.layer_out = first_tensor(out).detach().clone()
            rec.active = False

        hs.append(layer.register_forward_pre_hook(lin, with_kwargs=True))
        hs.append(layer.register_forward_hook(lout, with_kwargs=True))
        for name, m in layer.named_modules():
            if name:
                hs.append(m.register_forward_pre_hook(mk_pre(rec, name), with_kwargs=True))
                hs.append(m.register_forward_hook(mk_out(rec, name), with_kwargs=True))

    mods = dict(model.named_modules())
    for name in pre_modules:
        hs.append(mods[name].register_forward_pre_hook(mk_pre(pre, name), with_kwargs=True))
        hs.append(mods[name].register_forward_hook(mk_out(pre, name), with_kwargs=True))

    def l0(mod, args, kwargs):
        h = kwargs.get("hidden_states", args[0] if args else None)
        pre.layer_in = h.detach().clone()

    hs.append(handle.layers[0].register_forward_pre_hook(l0, with_kwargs=True))
    with hooks(hs), torch.no_grad():
        handle.run(ids, torch.ones_like(ids))
    return recs, pre


# ----------------------------------------------------------------------------- decomposition

def _fit(target: torch.Tensor, outs: dict[str, torch.Tensor], cands: list[str], tol: float, max_size: int = 3,
         base: torch.Tensor | None = None, fixed: list[str] | None = None):
    """Smallest subset of candidates s.t. target = g0 * base + sum_i g_i * out_i with per-channel gains.

    ``base`` is the layer input (residual carried through, possibly rescaled: beam / depth-scaled residuals);
    without it the target is a pure sum (pre-layer embeddings). Returns (subset, rel_err, gains (s,H), g0 (H)|None).
    """
    H = target.shape[-1]
    b = target.reshape(-1, H).double()
    bn = b.norm().clamp_min(1e-30)
    X0 = [base.reshape(-1, H).double()] if base is not None else []
    best = None
    subsets = ([tuple(fixed)] if fixed else
               (sub for size in range(1, max_size + 1) for sub in itertools.combinations(cands, size)))
    last_size = 0
    for sub in subsets:
        if best is not None and best[1] < tol and len(sub) > last_size:
            return best
        last_size = len(sub)
        if any(_is_ancestor(a, c) or _is_ancestor(c, a) for a, c in itertools.combinations(sub, 2)):
            continue
        if True:
            X = torch.stack(X0 + [outs[n].reshape(-1, H).double() for n in sub], dim=-1)  # (N,H,s[+1])
            A = X.permute(1, 0, 2)                    # (H, N, s)
            y = b.T.unsqueeze(-1)                      # (H, N, 1)
            sol = torch.linalg.lstsq(A, y).solution    # (H, s, 1)
            rel = float(((A @ sol) - y).norm() / bn)
            g = sol.squeeze(-1).T.float()          # (s[+1], H)
            # the carried residual must actually be carried: a fit that drops it (g0 ~ 0) means the layer
            # output is a renormalised mixture (post-LN), not an additive update
            if X0 and float(g[0].abs().mean()) < 0.5:
                continue
            if best is None or rel < best[1]:
                best = (sub, rel, g[len(X0):], g[0] if X0 else None)
    if fixed:
        return best
    return best if best is not None and best[1] < tol else None


def _greedy_fit(target, outs, cands, tol, base=None, max_size: int = 8):
    """Forward selection for layers with many parallel contributions (e.g. LongCat-Flash: 2 attn + 2 MLP + MoE)."""
    chosen: list[str] = []
    best = None
    for _ in range(min(max_size, len(cands))):
        step = None
        for c in cands:
            if c in chosen or any(_is_ancestor(a, c) or _is_ancestor(c, a) for a in chosen):
                continue
            f = _fit(target, outs, [], tol, base=base, fixed=chosen + [c])
            if f is not None and (step is None or f[1] < step[1]):
                step = f
        if step is None:
            break
        chosen = list(step[0])
        best = step
        if best[1] < tol:
            # backward elimination: drop members whose removal keeps the fit exact (zero-gain passengers)
            changed = True
            while changed and len(chosen) > 1:
                changed = False
                for c in list(chosen):
                    rest = [x for x in chosen if x != c]
                    f = _fit(target, outs, [], tol, base=base, fixed=rest)
                    if f is not None and f[1] < tol:
                        chosen, best, changed = rest, f, True
                        break
            return best
    return None


def _augment_fit(fit, target, outs, cands, tol, layer: nn.Module, base=None):
    """Add contributions too small to matter for the tolerance but structurally real: any unused candidate that
    owns weight matrices and cuts the residual error by >= 10x is included."""
    chosen = list(fit[0])
    changed = True
    while changed:
        changed = False
        for c in cands:
            if c in chosen or any(_is_ancestor(a, c) or _is_ancestor(c, a) for a in chosen):
                continue
            if not any(p.ndim >= 2 for p in layer.get_submodule(c).parameters()):
                continue
            f = _fit(target, outs, [], tol, base=base, fixed=chosen + [c])
            if f is not None and f[1] < 0.1 * fit[1] and fit[1] > 1e-9:
                chosen, fit, changed = chosen + [c], f, True
                break
    return fit


def _effective_children(layer: nn.Module) -> list[str]:
    """Direct children, with ModuleList / ModuleDict containers expanded into their (called) elements."""
    out = []
    for n, m in layer.named_children():
        if isinstance(m, (nn.ModuleList, nn.ModuleDict)):
            out += [f"{n}.{k}" for k, _ in m.named_children()]
        else:
            out.append(n)
    return out


def _simplify_gain(g: torch.Tensor, tol: float):
    if torch.allclose(g, torch.ones_like(g), atol=tol, rtol=0):
        return None
    m = float(g.mean())
    if float((g - m).abs().max()) <= tol * max(1.0, abs(m)):
        return m
    return [float(x) for x in g]


def _norm_like(mod: nn.Module, x: torch.Tensor, tol: float) -> bool:
    if any(p.ndim >= 2 for p in mod.parameters()):
        return False
    # normalise to unit RMS first so the norm's epsilon cannot mask scale invariance on tiny activations
    xs = (x.float() / x.float().pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-12)).to(x.dtype)
    with torch.no_grad():
        y1 = first_tensor(mod(xs)).float()
        y2 = first_tensor(mod(xs * 2.0)).float()
    return float((y1 - y2).norm() / y1.norm().clamp_min(1e-12)) < tol


def _passthrough_gain(x: torch.Tensor, y: torch.Tensor, tol: float):
    """y = g * x per channel? Return gain (simplified) or raise."""
    X = x.reshape(-1, x.shape[-1]).double()
    Y = y.reshape(-1, y.shape[-1]).double()
    g = (X * Y).sum(0) / (X * X).sum(0).clamp_min(1e-30)
    err = float((X * g - Y).norm() / Y.norm().clamp_min(1e-30))
    if err > tol:
        return None, err
    return _simplify_gain(g.float(), tol), err


def _match_source(x: torch.Tensor, outs: dict[str, torch.Tensor], exclude: str, tol: float) -> str | None:
    """Module whose output equals x up to a per-token scale (cosine ~ 1). Prefer the shallowest (ancestor)."""
    xf = x.reshape(-1, x.shape[-1]).float()
    hits = []
    for n, o in outs.items():
        if n == exclude or _is_ancestor(exclude, n) or o.shape != x.shape:
            continue
        of = o.reshape(-1, o.shape[-1]).float()
        cos = torch.nn.functional.cosine_similarity(of, xf, dim=-1, eps=1e-12)
        if float(cos.min()) > 1 - tol:
            hits.append(n)
    if not hits:
        return None
    hits.sort(key=lambda n: (_depth(n), n))
    return hits[0]


def _depthwise_only(mod: nn.Module, H: int) -> bool:
    """Only per-channel parameters (norm gains, depthwise conv kernels (H,1,K) / (H,K)) -- a channelwise wrapper."""
    ps = list(mod.parameters())
    return bool(ps) and all(p.ndim == 1 or (p.shape[0] == H and p[0].numel() <= 32) for p in ps) and \
        any(p.ndim >= 2 for p in ps)


def _with_first(call: tuple[tuple, dict], z: torch.Tensor) -> tuple[tuple, dict]:
    args, kwargs = call
    if args and isinstance(args[0], torch.Tensor):
        return (z,) + tuple(args[1:]), kwargs
    k2 = dict(kwargs)
    key = "hidden_states" if "hidden_states" in k2 else next(k for k, v in k2.items() if isinstance(v, torch.Tensor))
    k2[key] = z
    return args, k2


def _temporal_gains(mod: nn.Module, call, like: torch.Tensor, tol: float):
    """Impulse-probe a channelwise linear time-invariant filter y_t = b + sum_k G_k * x_{t-k} (G_k diagonal).
    Returns ([G_0, G_1, ...] as (H,) tensors, bias (H,)) or None if the module is not such a filter."""
    B, T, H = like.shape[0], like.shape[1], like.shape[-1]
    dt = like.dtype

    def run(z):
        a, k = _with_first(call, z.to(dt))
        with torch.no_grad():
            return first_tensor(mod(*a, **k)).float()

    z0 = torch.zeros(like.shape, device=like.device)
    y0 = run(z0)
    t0 = T // 2
    imp = z0.clone()
    imp[:, t0] = 1.0
    y = run(imp) - y0
    y2 = run(2 * imp) - y0
    half = z0.clone()
    half[:, t0, : H // 2] = 1.0
    yh = run(half) - y0
    scale = float(y.abs().max().clamp_min(1e-12))
    if float((y2 - 2 * y).abs().max()) > tol * 2 * scale:          # not linear
        return None
    if float(yh[..., H // 2 :].abs().max()) > tol * scale:          # not channelwise
        return None
    gains = []
    for t in range(T):
        g = y[0, t]
        if float(g.abs().max()) > 1e-6 * scale:
            gains.append(g)
    if float((y0 - y0[:, :1]).abs().max()) > tol * max(1e-12, float(y0.abs().max())):
        return None                                                 # bias not time-invariant
    return gains, y0[0, 0]


def _parent_with_matrices(root: nn.Module, name: str) -> str | None:
    """Wrapper applied *inside* its parent's forward (e.g. an Embedding subclass that normalises its own output)."""
    if "." not in name:
        return None
    parent = name.rsplit(".", 1)[0]
    mod = root.get_submodule(parent)
    if any(p.ndim >= 2 for p in mod.parameters(recurse=False)):
        return parent
    return None


# ----------------------------------------------------------------------------- causal contribution test

def _causal_contributions(layer: nn.Module, rec: "_Rec", H: int, tol: float, gen: torch.Generator):
    """Fallback when the residual update is not a fixed-gain sum (hyper-connections / multi-stream residuals,
    input-dependent mixing). With every child clamped to its recorded output, perturb one child's output along
    r (x) v and replay the layer: the child is a contribution iff the layer-output change is, in every row
    (token, stream), parallel to a fixed vector g*r -- i.e. it enters the residual through channel-preserving
    (diagonal) maps mixed only by per-row scalars. Returns [(name, gain or None)]."""
    args, kwargs = rec.layer_call
    children = [n for n in _effective_children(layer) if n in rec.full]

    def run(perturb: str | None, r: torch.Tensor | None):
        hs = []
        for n in children:
            def f(mod, a, k, out, n=n):
                o = rec.full[n]
                # outputs that are the module's own input (pass-through, e.g. hyper-connection "hyper_input")
                # must follow the live input, otherwise clamping would discard upstream perturbations
                rin = first_tensor(rec.inputs.get(n)) if n in rec.inputs else None
                if rin is not None and isinstance(o, (tuple, list)):
                    live = first_tensor((a, k))
                    o = type(o)(live if x is rin else x for x in o)
                if n == perturb:
                    t = first_tensor(o)
                    v = torch.randn(t.shape[:-1] + (1,), generator=gen).to(t.device, t.dtype)
                    eps = 0.5 * float(t.float().norm(dim=-1).mean().clamp_min(1e-6))
                    return replace_first_tensor(o, t + eps * v * r.to(t.device, t.dtype))
                return o
            hs.append(layer.get_submodule(n).register_forward_hook(f, with_kwargs=True))
        with hooks(hs), torch.no_grad():
            return first_tensor(layer(*args, **kwargs)).float()

    base = run(None, None)
    found = []
    for n in children:
        t = rec.outputs.get(n)
        if t is None or t.shape[-1] != H:
            continue
        ws, rs = [], []
        ok = True
        for _ in range(3):
            r = torch.randn(H, generator=gen)
            r = r / r.norm()
            d = (run(n, r) - base).reshape(-1, H)
            dn = d.norm(dim=-1)
            act = dn > 1e-4 * float(dn.max().clamp_min(1e-30))
            if float(dn.max()) <= 1e-6 * float(base.norm(dim=-1).max().clamp_min(1e-12)) or int(act.sum()) == 0:
                ok = False
                break
            U, S, Vh = torch.linalg.svd(d[act].double(), full_matrices=False)
            if float(S[0] ** 2 / (S ** 2).sum()) < 1 - tol:
                ok = False
                break
            w = Vh[0].float()
            if float(w @ r) < 0:
                w = -w
            ws.append(w)
            rs.append(r)
        if not ok:
            continue
        if all(abs(float(w @ r)) > 1 - tol for w, r in zip(ws, rs)):
            found.append((n, None))
            continue
        Wt, Rt = torch.stack(ws), torch.stack(rs)
        g = (Wt * Rt).sum(0) / (Rt * Rt).sum(0).clamp_min(1e-12)
        pred = torch.nn.functional.normalize(g * Rt, dim=-1)
        if bool(((pred * Wt).sum(-1).abs() > 1 - 10 * tol).all()):
            found.append((n, [float(x) for x in g / g.abs().mean()]))
    return found


# ----------------------------------------------------------------------------- writer test

def _replay(mod: nn.Module, call: tuple[tuple, dict], observe: nn.Module | None = None) -> torch.Tensor:
    """Re-run a module on recorded inputs; return its output, or the input of ``observe`` (a descendant)."""
    args, kwargs = call
    if observe is None:
        with torch.no_grad():
            return first_tensor(mod(*args, **kwargs)).float()
    seen = {}

    def grab(m, a, k):
        seen["x"] = first_tensor((a, k))

    h = observe.register_forward_pre_hook(grab, with_kwargs=True)
    try:
        with torch.no_grad():
            mod(*args, **kwargs)
    finally:
        h.remove()
    return seen["x"].float()


def _internal_postnorm(layer: nn.Module, src: str, rec: "_Rec", tol: float) -> str | None:
    """A norm-like descendant of ``src`` that produces src's output (the block normalises its own output)."""
    out = rec.outputs.get(src)
    if out is None:
        return None
    for n, m in layer.get_submodule(src).named_modules():
        full = f"{src}.{n}" if n else None
        if not full or full not in rec.outputs or full not in rec.inputs:
            continue
        o = rec.outputs[full]
        if o.shape != out.shape or not torch.allclose(o.float(), out.float(), rtol=1e-4, atol=1e-6):
            continue
        x = first_tensor(rec.inputs[full])
        if x is not None and x.shape == o.shape and _norm_like(m, x, tol):
            return full
    return None


def _writer_test(store: ParamStore, pname: str, axis: int, mod: nn.Module, call, base: torch.Tensor,
                 r: torch.Tensor, gen: torch.Generator, tol: float, observe: nn.Module | None = None,
                 hblock: int | None = None) -> bool | None:
    """True/False if conclusive, None if the parameter did not affect the output on this probe.

    ``hblock``: perturb only the hblock-th hidden-size block of ``axis`` (slice writers in fused projections)."""
    W = store.get(pname)
    H = r.shape[0]
    shape = [1] * W.ndim
    shape[axis] = H
    ushape = list(W.shape)
    ushape[axis] = 1
    u = torch.randn(ushape, generator=gen).to(W.device)
    blk = r.to(W.device).reshape(shape) * u
    if hblock is None:
        pert = blk
        wn = float(W.norm())
    else:
        pert = torch.zeros_like(W)
        pert.narrow(axis, hblock * H, H).copy_(blk)
        wn = float(W.narrow(axis, hblock * H, H).norm())
    alpha = 0.5 * wn / float(pert.norm()) if wn > 0 else 1.0 / float(pert.norm())
    store.set(pname, W + alpha * pert)
    try:
        new = _replay(mod, call, observe)
    finally:
        store.restore()          # restore raw bytes (exact even for quantized storage)
        store.drop_backups()
    d = (new - base).reshape(-1, base.shape[-1])
    dn = d.norm(dim=-1)
    if float(dn.max()) <= 1e-6 * float(base.norm(dim=-1).max().clamp_min(1e-12)):
        return None
    rr = r.to(d.device).float()
    par = (d @ rr)[:, None] * rr
    perp = (d - par).norm(dim=-1)
    active = dn > 1e-3 * dn.max()
    return bool(float((perp[active] / dn[active]).max()) < tol)


MAX_HBLOCKS = 8


def _axis_candidates(shp, H: int) -> list[tuple[int, int | None]]:
    """Writer-axis candidates: every axis of size H, then every hidden-size block of axes of size k*H (k <= 8)."""
    full = [(a, None) for a, n in enumerate(shp) if n == H]
    blocks = [(a, k) for a, n in enumerate(shp) if n != H and n % H == 0 and 1 < n // H <= MAX_HBLOCKS
              for k in range(n // H)]
    return full + blocks


def _module_check(handle: ModelHandle, mod: nn.Module, call, abs_writers: list[Writer], r: torch.Tensor) -> float:
    """Project ``r`` out of the module's (residual) input and out of the given writers (strength 1); return the max
    |cos(output, r)|. ~0 means the writer set is complete for this module."""
    from .edit import EditSpec, Editor

    H = handle.hidden_size
    tmp = WriterMap(model_type="tmp", hidden_size=H, num_layers=handle.num_layers, layers_path=handle.layers_path,
                    writers=abs_writers)
    ed = Editor(handle.model, tmp, untie=False)
    ed.apply(EditSpec.uniform(r, 1.0, embed_weight=1.0))
    try:
        x = first_tensor(call)
        xs = as_streams(x.float(), H)
        rr = r.to(xs.device)
        xp = (xs - (xs @ rr)[..., None] * rr).reshape(x.shape).to(x.dtype)
        a, k = _with_first(call, xp)
        with torch.no_grad():
            out = first_tensor(mod(*a, **k)).float()
        o = as_streams(out, H).reshape(-1, H)
        return float(((o @ rr).abs() / o.norm(dim=-1).clamp_min(1e-12)).max())
    finally:
        ed.restore()


def _scan_stream_module(handle: ModelHandle, store: ParamStore, layer: nn.Module, name: str, rec: "_Rec", li: int,
                        r: torch.Tensor, gen: torch.Generator, tol: float, notes: list[str]) -> list[Writer]:
    """Writers of a submodule that the parent calls *between* layers and that updates the residual stream
    (e.g. DeepSeek-V4.1's engram: ``h = layer.engram(h, ...)`` before ``layer(h)``). Every weight with a hidden-size
    axis (or hidden-size block) gets the writer test against the module's own output; the resulting set must make
    the module map r-orthogonal inputs to r-orthogonal outputs. They write into residual index ``li``."""
    H = handle.hidden_size
    mod = layer.get_submodule(name)
    call, out = rec.inputs.get(name), rec.outputs.get(name)
    x = first_tensor(call) if call is not None else None
    if x is None or out is None:
        return []
    xs, ys = as_streams(x.float(), H), as_streams(out.float(), H)
    if xs.shape != ys.shape or xs.shape[-1] != H:
        return []                                    # not a residual -> residual module (e.g. a cache / hash helper)
    if torch.allclose(xs, ys):
        return []
    prefix = f"{handle.layers_path}.{li}."
    base = _replay(mod, call)
    by_pat: dict[str, list[tuple[str, nn.Parameter]]] = defaultdict(list)
    for n, p in mod.named_parameters():
        by_pat[pattern_of(n)].append((n, p))
    found: list[Writer] = []
    for pat, members in by_pat.items():
        shp = store.shape(prefix + name + "." + members[0][0])
        for axis, hb in _axis_candidates(shp, H):
            verdict = None
            for mname, _ in members[:64]:
                verdict = _writer_test(store, prefix + name + "." + mname, axis, mod, call, base, r, gen, tol,
                                       hblock=hb)
                if verdict is not None:
                    break
            if verdict:
                for mname, p in members:
                    found.append(Writer(param=f"{name}.{mname}", layer=li - 1, axis=axis,
                                        component="embed" if li == 0 else _component_of(name, False),
                                        role="embed" if li == 0 else "dense", source=name, contribution=name,
                                        is_bias=mname.endswith("bias") or p.ndim == 1, hblock=hb,
                                        shape=list(store.shape(prefix + name + "." + mname))))
                break
    absw = [Writer(**{**vars(w), "param": prefix + w.param, "source": prefix + w.source,
                      "contribution": prefix + w.contribution}) for w in found]
    cos = _module_check(handle, mod, call, absw, r) if absw else 1.0
    lim = max(dtype_tolerance(handle.dtype) / 10, 1e-4)
    if cos >= lim:
        notes.append(f"layer {li}: {name} (called between layers) updates the residual stream but its writers do not "
                     f"make it r-orthogonal (max |cos| {cos:.3g}); edits there are approximate")
    else:
        desc = ", ".join(f"{w.param}" + (f"[block {w.hblock}]" if w.hblock is not None else "") for w in found)
        notes.append(f"layer {li}: {name} is called between layers and writes the residual via {desc}")
    return found


# ----------------------------------------------------------------------------- main entry

@torch.no_grad()
def discover(handle: ModelHandle, n_tokens: int = 32, batch_size: int = 2, seed: int = 0, verify: bool = True,
             tol: float | None = None) -> WriterMap:
    model = handle.model
    H = handle.hidden_size
    dtype = handle.dtype
    tol = tol or dtype_tolerance(dtype)
    gen = torch.Generator().manual_seed(seed)
    vocab = handle.input_embeddings().weight.shape[0]
    ids = torch.randint(0, vocab, (batch_size, n_tokens), generator=gen).to(handle.input_device)

    groups: dict[tuple, list[int]] = defaultdict(list)
    for i, layer in enumerate(handle.layers):
        groups[layer_signature(layer)].append(i)
    reps = [v[0] for v in groups.values()]

    mods = dict(model.named_modules())
    layer_names = {f"{handle.layers_path}.{i}" for i in range(handle.num_layers)}
    in_layers = lambda n: any(n == ln or n.startswith(ln + ".") for ln in layer_names)
    pre_cands = [n for n, m in mods.items()
                 if n and not in_layers(n) and n != handle.layers_path and any(True for _ in m.parameters(recurse=False))]

    recs, pre = _record(handle, ids, reps, pre_cands)
    store = ParamStore(model)
    writers: list[Writer] = []
    routers: list[Router] = []
    postnorms: dict[str, dict] = {}
    notes: list[str] = []
    r = torch.randn(H, generator=gen)
    r = r / r.norm()

    sig_info: dict[tuple, dict] = {}
    # ---------- per representative layer
    for li in reps:
        rec = recs[li]
        layer = handle.layers[li]
        sig = layer_signature(layer)
        prefix = f"{handle.layers_path}.{li}."
        if rec.layer_in is None or rec.layer_out is None:
            notes.append(f"layers {groups[sig]} ({type(layer).__name__}) are not executed on a text-only probe "
                         f"(e.g. cross-attention to images); they are not edited")
            continue
        inp, outp = as_streams(rec.layer_in.float(), H), as_streams(rec.layer_out.float(), H)
        delta = outp - inp
        outside = rec.outside()
        is_out = lambda n: any(n == o or _is_ancestor(o, n) for o in outside)
        outs = {n: c.float() for n, o in rec.outputs.items()
                if not is_out(n) and (c := _conform(o, outp.shape)) is not None}
        children = [n for n in _effective_children(layer) if n in outs]
        ftol = tol * 1e-2 if dtype in (torch.float32, torch.float64) else tol
        fit = _fit(outp, outs, children, ftol, base=inp)
        if fit is None and ftol < tol:
            fit = _fit(outp, outs, children, tol, base=inp)
        if fit is None:
            fit = _greedy_fit(outp, outs, children, tol, base=inp)
        if fit is None:
            deep = sorted([n for n in outs if _depth(n) <= 3], key=lambda n: (-float(outs[n].norm()), n))[:10]
            fit = _fit(outp, outs, deep, tol, base=inp)
        if fit is not None:
            fit = _augment_fit(fit, outp, outs, children, tol, layer, base=inp)
            contribs, rel, gains, g0 = fit
            contrib_gains = [_simplify_gain(g, tol) for g in gains]
            if isinstance(_simplify_gain(g0, tol), list):
                notes.append(f"layer {li}: the residual is carried with a per-channel gain; orthogonality to a "
                             f"fixed direction is not preserved exactly across this layer")
            log.debug(f"layer {li}: contributions {contribs} (rel err {rel:.2e})")
        else:
            cc = _causal_contributions(layer, rec, H, tol, gen)
            if not cc:
                raise DiscoveryError(
                    f"layer {li} ({type(layer).__name__}): no additive residual contributions. The residual stream "
                    f"appears to be renormalised inside the layer (post-LN / BERT-style, MiniMax-01 / DeepNorm-style); "
                    f"exact projection editing is not possible for this architecture")
            contribs = [n for n, _ in cc]
            contrib_gains = [g for _, g in cc]
            if li == reps[0] or not any("causally" in x for x in notes):
                notes.append(f"layer {li}: residual is not a fixed-gain sum (multi-stream / hyper-connections?); "
                             f"contributions identified causally: {contribs}")

        def _build(contribs, contrib_gains, from_ls):
            rel_writers: list[Writer] = []
            rel_routers: list[Router] = []
            sig_info[sig] = {"contribs": list(contribs), "ls": from_ls}
            for ci, c in enumerate(contribs):
                gain = contrib_gains[ci]
                cmod = layer.get_submodule(c)
                src, postnorm = c, None
                multi, wrapper = None, None
                if _depthwise_only(cmod, H) and c in rec.inputs:
                    x = _conform(first_tensor(rec.inputs[c]), outp.shape)
                    s0 = _match_source(x, outs, c, tol) if x is not None else None
                    tg = _temporal_gains(cmod, rec.inputs[c], first_tensor(rec.inputs[c]).float(), tol) if s0 else None
                    if tg is not None:
                        lag_gains, cbias = tg
                        wrapper = c
                        if len(lag_gains) == 1:
                            gain = _merge_gain(gain, _simplify_gain(lag_gains[0], tol))
                        else:
                            multi = [[float(v) for v in g] for g in lag_gains]
                            if gain is not None:
                                gg = torch.as_tensor(gain, dtype=torch.float32)
                                multi = [[float(v) for v in torch.as_tensor(g) * gg] for g in multi]
                                gain = None
                        for bn, bp in cmod.named_parameters():
                            if bn.endswith("bias") and bp.ndim == 1 and bp.shape[0] == H:
                                rel_writers.append(Writer(param=f"{c}.{bn}", layer=li, axis=0,
                                                          component=_component_of(c, False), role="norm_bias",
                                                          source=c, contribution=c, is_bias=True, shape=[H]))
                        src = s0
                if src == c and not any(p.ndim >= 2 for p in cmod.parameters()):
                    cin = rec.inputs.get(c)
                    x = _conform(first_tensor(cin), outp.shape) if cin is not None else None
                    if x is None:
                        raise DiscoveryError(f"layer {li}: wrapper {c} has no usable input")
                    s = _match_source(x, outs, c, tol)
                    if s is None:
                        raise DiscoveryError(
                            f"layer {li}: cannot find the source feeding {c}. If {c} normalises the residual stream itself "
                            f"(post-LN / BERT-style, DeepNorm-style), exact projection editing is not possible")
                    if _norm_like(cmod, x, tol):
                        postnorm = c
                    else:
                        pg, err = _passthrough_gain(x.float(), outs[c], tol)
                        if err > tol:
                            raise DiscoveryError(f"layer {li}: {c} is neither a norm nor a per-channel scaler")
                        gain = _merge_gain(gain, pg)
                    src = s
                smod = layer.get_submodule(src)
                call = rec.inputs[src]
                observe = None
                if postnorm is None:
                    inner = _internal_postnorm(layer, src, rec, tol)
                    if inner is not None:          # e.g. AXK1: MoE block ends with its own post-norm
                        postnorm = inner
                        observe = layer.get_submodule(inner)
                base = _replay(smod, call, observe)
                sparams = list(smod.named_parameters())
                has_experts = any("experts" in n.split(".") for n, _ in sparams)
                comp = _component_of(src, has_experts)
                by_pat: dict[str, list[tuple[str, nn.Parameter]]] = defaultdict(list)
                for n, p in sparams:
                    by_pat[pattern_of(n)].append((n, p))
                found_any = False
                n_experts = None
                for pat, members in by_pat.items():
                    shp = store.shape(prefix + src + "." + members[0][0])
                    axes = _axis_candidates(shp, H)
                    if not axes:
                        continue
                    verdict_axis, verdict_block = None, None
                    for axis, hb in axes:
                        verdict = None
                        for mname, _ in members[:64]:
                            if observe is not None and (src + "." + mname).startswith(postnorm + "."):
                                break
                            verdict = _writer_test(store, prefix + src + "." + mname, axis, smod, call, base, r, gen, tol,
                                                   observe, hblock=hb)
                            if verdict is not None:
                                break
                        if verdict:
                            verdict_axis, verdict_block = axis, hb
                            break
                    if verdict_axis is None:
                        continue
                    found_any = True
                    for mname, p in members:
                        segs = mname.split(".")
                        expert_index = None
                        expert_axis = None
                        role = "dense"
                        if "experts" in segs:
                            role = "expert"
                            j = segs.index("experts")
                            if j + 1 < len(segs) and segs[j + 1].isdigit():
                                expert_index = int(segs[j + 1])
                            elif len(shp) >= 2 + (0 if mname.endswith("bias") else 1) and verdict_axis != 0:
                                expert_axis = 0
                                n_experts = shp[0]
                        elif any("shared" in s for s in (src + "." + mname).split(".")):
                            role = "shared"
                        rel_writers.append(Writer(
                            param=src + "." + mname, layer=li, axis=verdict_axis, component=comp, role=role, source=src,
                            contribution=c, is_bias=mname.endswith("bias") or (p.ndim == 1) or (expert_axis == 0 and p.ndim == 2),
                            expert_axis=expert_axis, expert_index=expert_index, postnorm=postnorm, gain=gain,
                            shape=list(store.shape(prefix + src + "." + mname)), gains_multi=multi, wrapper=wrapper,
                            hblock=verdict_block))
                    if n_experts is None:
                        idx = {int(m.split("experts.")[1].split(".")[0]) for m, _ in members
                               if "experts." in m and m.split("experts.")[1].split(".")[0].isdigit()}
                        if idx:
                            n_experts = max(idx) + 1
                if not found_any:
                    notes.append(f"layer {li}: contribution {c} (source {src}) has no projectable writer")
                if postnorm is not None:
                    info, aff = _postnorm_info(layer.get_submodule(postnorm), H, rec.layer_in.device, dtype)
                    postnorms[postnorm] = info
                    if aff["kind"] == "unknown":
                        notes.append(f"layer {li}: post-norm {postnorm} is not elementwise-affine; edits behind it are approximate")
                    if aff["kind"] == "layer" and float(aff["bias"].abs().max()) > 0:
                        bname = postnorm + ".bias"
                        if store.has(prefix + bname):
                            rel_writers.append(Writer(param=bname, layer=li, axis=0, component=comp, role="norm_bias",
                                                      source=postnorm, contribution=c, is_bias=True, gain=gain))
                # router
                if has_experts and n_experts:
                    for n, p in sparams:
                        if "experts" in n.split(".") or p.ndim != 2 or tuple(p.shape) != (n_experts, H):
                            continue
                        modname = n.rsplit(".", 1)[0]
                        bname = modname + ".bias"
                        bias = src + "." + bname if any(bn == bname for bn, _ in sparams) else None
                        rel_routers.append(Router(layer=li, source=src, weight=src + "." + n, bias=bias,
                                                  num_experts=n_experts, top_k=_top_k(handle.text_config)))
                        break
            return rel_writers, rel_routers

        rel_writers, rel_routers = _build(contribs, contrib_gains, fit is not None)
        cos = _layer_check(handle, li, rec, rel_writers, r)
        lim = max(dtype_tolerance(dtype) / 10, 1e-4)
        if cos >= lim:
            # verification-driven fallback: every child that owns weight matrices is a candidate contribution;
            # keep the set that makes this layer map r-orthogonal inputs to r-orthogonal outputs, then prune it
            cands = [n for n in _effective_children(layer) if n in outs
                     and any(p.ndim >= 2 for p in layer.get_submodule(n).parameters())]
            built = {}
            for c in cands:
                try:
                    built[c] = _build([c], [None], False)
                except DiscoveryError:
                    continue
            allw = [w for c in built for w in built[c][0]]
            if allw and _layer_check(handle, li, rec, allw, r) < lim:
                keep = list(built)
                for c in list(keep):
                    trial = [w for k in keep if k != c for w in built[k][0]]
                    if trial and _layer_check(handle, li, rec, trial, r) < lim:
                        keep.remove(c)
                rel_writers = [w for k in keep for w in built[k][0]]
                rel_routers = [rt for k in keep for rt in built[k][1]]
                sig_info[sig] = {"contribs": keep, "ls": False}
                notes.append(f"layer {li}: contributions established by per-layer verification: {keep}")
            else:
                notes.append(f"layer {li}: per-layer orthogonality check fails (max |cos| {cos:.3g}); "
                             f"edits on this layer type are approximate")
        # submodules the parent calls between layers (they write into residual li, i.e. "layer li - 1")
        for on in outside:
            rel_writers = rel_writers + _scan_stream_module(handle, store, layer, on, rec, li, r, gen, tol, notes)
        # replicate across same-signature layers
        for lj in groups[sig]:
            pj = f"{handle.layers_path}.{lj}."
            for w in rel_writers:
                writers.append(Writer(**{**vars(w), "param": pj + w.param, "layer": lj + (w.layer - li),
                                         "source": pj + w.source,
                                         "contribution": pj + w.contribution,
                                         "postnorm": (pj + w.postnorm) if w.postnorm else None,
                                         "wrapper": (pj + w.wrapper) if w.wrapper else None}))
            for rt in rel_routers:
                routers.append(Router(layer=lj, source=pj + rt.source, weight=pj + rt.weight,
                                      bias=(pj + rt.bias) if rt.bias else None, num_experts=rt.num_experts, top_k=rt.top_k))
        for pn in list(postnorms):
            if not pn.startswith(handle.layers_path):
                info = postnorms.pop(pn)
                for lj in groups[sig]:
                    postnorms[f"{handle.layers_path}.{lj}.{pn}"] = info

    # ---------- per-layer refresh of layer-specific gains (learned scales, temporal filters) that must not be
    # copied from the representative layer
    _refresh_layer_gains(handle, writers, groups, sig_info, ids, tol, notes)

    # ---------- pre-layer (embeddings)
    embed_mod = handle.input_embeddings()
    embed_name = next(n for n, m in mods.items() if m is embed_mod)
    h0 = as_streams(pre.layer_in.float(), H)
    pouts = {n: c.float() for n, o in pre.outputs.items() if (c := _conform(o, h0.shape)) is not None}
    fit = _fit(h0, pouts, list(pouts), tol)
    pre_writers: list[Writer] = []
    if fit is None:
        notes.append("pre-layer: could not decompose layer-0 input; editing the token embedding only")
        pre_writers.append(Writer(param=embed_name + ".weight", layer=-1, axis=1, component="embed", role="embed",
                                  source=embed_name, contribution=embed_name))
    else:
        contribs, rel, gains, _ = fit
        for ci, c in enumerate(contribs):
            gain = _simplify_gain(gains[ci], tol)
            cmod = mods[c]
            src, postnorm = c, None
            if not any(p.ndim >= 2 for p in cmod.parameters()):
                x = _conform(first_tensor(pre.inputs[c]), h0.shape)
                s = _match_source(x, pouts, c, tol) or _parent_with_matrices(model, c)
                if s is None:
                    raise DiscoveryError(f"pre-layer: cannot find the source feeding {c}")
                if _norm_like(cmod, x, tol):
                    postnorm = c
                    postnorms[c], aff = _postnorm_info(cmod, H, h0.device, dtype)
                    if aff["kind"] == "layer" and float(aff["bias"].abs().max()) > 0 and store.has(c + ".bias"):
                        pre_writers.append(Writer(param=c + ".bias", layer=-1, axis=0, component="embed",
                                                  role="norm_bias", source=c, contribution=c, is_bias=True,
                                                  gain=gain, shape=[H]))
                src = s
            for n, p in mods[src].named_parameters(recurse=False):
                axes = [a for a, k in enumerate(p.shape) if k == H]
                if p.ndim == 2 and axes:
                    axis = 1 if p.shape[1] == H else axes[0]
                    pre_writers.append(Writer(param=f"{src}.{n}", layer=-1, axis=axis, component="embed", role="embed",
                                              source=src, contribution=c, postnorm=postnorm, gain=gain,
                                              shape=list(p.shape)))
    writers = pre_writers + writers

    out_emb = handle.output_embeddings()
    tied = out_emb is not None and out_emb.weight.data_ptr() == embed_mod.weight.data_ptr()
    wmap = WriterMap(model_type=getattr(handle.config, "model_type", type(model).__name__), hidden_size=H,
                     num_layers=handle.num_layers, layers_path=handle.layers_path, writers=writers, routers=routers,
                     embed=embed_name + ".weight", tied=tied, postnorms=postnorms, notes=notes)
    try:
        from transformers.conversion_mapping import get_model_conversion_mapping

        for rule in get_model_conversion_mapping(model):
            wmap.conversions.append({
                "kind": "rename" if type(rule).__name__ == "WeightRenaming" else "convert",
                "sources": list(getattr(rule, "source_patterns", []) or []),
                "targets": list(getattr(rule, "target_patterns", []) or []),
                "ops": [type(o).__name__ for o in (getattr(rule, "operations", None) or [])]})
    except Exception:
        pass
    for n in notes:
        log.warning(n)
    if verify:
        wmap.verification = verify_writer_map(handle, wmap, seed=seed + 1)
    return wmap


def _postnorm_info(mod: nn.Module, H: int, device, dtype) -> dict:
    """Probe a post-norm and record how its effective gain relates to its weight (offset 0, or 1 for Gemma)."""
    from .edit import probe_norm_affine

    p0 = next(mod.parameters(), None)
    aff = probe_norm_affine(mod, H, p0.device if p0 is not None else device, p0.dtype if p0 is not None else dtype)
    info = {"kind": aff["kind"], "fit_error": aff["fit_error"], "has_weight": False, "weight_offset": None}
    w = getattr(mod, "weight", None)
    if isinstance(w, torch.Tensor) and tuple(w.shape) == (H,):
        diff = aff["gain"] - w.detach().float().cpu()
        info["has_weight"] = True
        if float(diff.std()) < 1e-2 * max(1.0, float(diff.abs().mean())):
            info["weight_offset"] = round(float(diff.mean()), 4)
    else:
        info["const_gain"] = float(aff["gain"].mean())
    return info, aff


def _refresh_layer_gains(handle: ModelHandle, writers: list[Writer], groups, sig_info, ids, tol, notes) -> None:
    H = handle.hidden_size
    need = sorted({w.layer for w in writers if w.layer >= 0 and (w.gains_multi or isinstance(w.gain, list))})
    if not need:
        return
    first_of = {}
    for sig, idxs in groups.items():
        for i in idxs:
            first_of[i] = (sig, idxs[0])
    todo = [l for l in need for l2 in [l] if first_of[l][1] != l]
    others = sorted({lj for l in need for lj in groups[first_of[l][0]] if lj != first_of[l][1]})
    if not others:
        return
    recs, _ = _record(handle, ids, others, [])
    for lj in others:
        rec = recs[lj]
        if rec.layer_in is None:
            continue
        sig = first_of[lj][0]
        info = sig_info.get(sig, {})
        pj = f"{handle.layers_path}.{lj}."
        lw = [w for w in writers if w.layer == lj]
        inp, outp = as_streams(rec.layer_in.float(), H), as_streams(rec.layer_out.float(), H)
        outs = {n: c.float() for n, o in rec.outputs.items() if (c := _conform(o, outp.shape)) is not None}
        # temporal filters
        wrappers = {w.wrapper for w in lw if w.gains_multi and w.wrapper}
        new_multi = {}
        for wr in wrappers:
            rel = wr[len(pj):]
            if rel in rec.inputs:
                tg = _temporal_gains(handle.layers[lj].get_submodule(rel), rec.inputs[rel],
                                     first_tensor(rec.inputs[rel]).float(), tol)
                if tg is not None:
                    new_multi[wr] = [[float(v) for v in g] for g in tg[0]]
        # least-squares vector gains
        new_gain = {}
        if info.get("ls") and any(isinstance(w.gain, list) for w in lw):
            cs = info["contribs"]
            if all(c in outs for c in cs):
                f = _fit(outp, outs, [], tol, base=inp, fixed=cs)
                if f is not None and f[1] < tol:
                    for c, g in zip(cs, f[2]):
                        new_gain[pj + c] = _simplify_gain(g, tol)
        for w in lw:
            if w.gains_multi and w.wrapper in new_multi:
                w.gains_multi = new_multi[w.wrapper]
            if isinstance(w.gain, list) and w.contribution in new_gain and w.postnorm is None and not w.wrapper:
                w.gain = new_gain[w.contribution]


def _layer_check(handle: ModelHandle, li: int, rec: "_Rec", rel_writers: list[Writer], r: torch.Tensor) -> float:
    """Project ``r`` out of the layer input and out of every candidate writer (strength 1); return the max |cos|
    between the replayed layer output and r. ~0 means the writer set is complete for this layer."""
    from .edit import EditSpec, Editor

    pj = f"{handle.layers_path}.{li}."
    absw = [Writer(**{**vars(w), "param": pj + w.param, "source": pj + w.source, "contribution": pj + w.contribution,
                      "postnorm": (pj + w.postnorm) if w.postnorm else None,
                      "wrapper": (pj + w.wrapper) if w.wrapper else None}) for w in rel_writers if w.layer == li]
    return _module_check(handle, handle.layers[li], rec.layer_call, absw, r)


def _merge_gain(a, b):
    if a is None:
        return b
    if b is None:
        return a
    ta = torch.as_tensor(a, dtype=torch.float32)
    tb = torch.as_tensor(b, dtype=torch.float32)
    g = ta * tb
    return float(g) if g.ndim == 0 else [float(x) for x in g]


# ----------------------------------------------------------------------------- verification

@torch.no_grad()
def residual_alignment(handle: ModelHandle, r: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """max_t |cos(h_t, r)| at the input of every layer and the output of the last layer -> (L+1,)."""
    vals: list[float] = []
    hs = []

    H = r.shape[0]

    def pre(mod, args, kwargs):
        h = as_streams(kwargs.get("hidden_states", args[0] if args else None).float(), H)
        vals.append(float((h @ r.to(h.device)).abs().div(h.norm(dim=-1).clamp_min(1e-12)).max()))

    def post(mod, args, kwargs, out):
        h = as_streams(first_tensor(out).float(), H)
        vals.append(float((h @ r.to(h.device)).abs().div(h.norm(dim=-1).clamp_min(1e-12)).max()))

    for layer in handle.layers:
        hs.append(layer.register_forward_pre_hook(pre, with_kwargs=True))
    hs.append(handle.layers[-1].register_forward_hook(post, with_kwargs=True))
    with hooks(hs):
        handle.run(ids, torch.ones_like(ids))
    return torch.tensor(vals)


@torch.no_grad()
def verify_writer_map(handle: ModelHandle, wmap: WriterMap, seed: int = 1, n_tokens: int = 24,
                      editor: str = "weights") -> dict:
    """Full-strength random-direction edit -> max |cos(h, r)| at every layer. ``editor="hook"`` checks the same thing
    without writing any weight (use on quantised / offloaded models, where re-encoding would blur the check)."""
    from .edit import EditSpec, Editor, HookEditor

    gen = torch.Generator().manual_seed(seed)
    H = wmap.hidden_size
    r = torch.randn(H, generator=gen)
    r = r / r.norm()
    vocab = handle.input_embeddings().weight.shape[0]
    ids = torch.randint(0, vocab, (2, n_tokens), generator=gen).to(handle.input_device)
    before = residual_alignment(handle, r, ids)
    ed = (HookEditor(handle.model, wmap) if editor == "hook"
          else Editor(handle.model, wmap, untie=False))   # tied LM head is irrelevant to the residual check
    ed.apply(EditSpec.uniform(r, 1.0))
    after = residual_alignment(handle, r, ids)
    ed.restore()
    tol = dtype_tolerance(handle.dtype) / 10
    res = {
        "max_cos_before": float(before.max()), "max_cos_after": float(after.max()),
        "per_layer_after": [round(float(x), 6) for x in after], "tolerance": tol,
        "passed": bool(float(after.max()) < max(tol, 1e-4)),
    }
    lvl = log.info if res["passed"] else log.warning
    lvl(f"verification: max |cos(h, r)| {res['max_cos_before']:.3g} -> {res['max_cos_after']:.3g} "
        f"({'PASS' if res['passed'] else 'FAIL'})")
    return res
