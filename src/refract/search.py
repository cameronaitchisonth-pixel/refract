"""Multi-objective search over edit recipes (Optuna TPE): minimise refusal and KL(base || edited) jointly.

The search space generalises Heretic's (direction choice + per-component layer kernels) with the extra axes refract
adds: number of directions used, expert focus (router-propensity-weighted expert edits), attribution power
(component strengths modulated by causal attribution), shared-expert scale and norm preservation.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import torch

from .capture import RouterStats, expert_scales
from .directions import DirectionSet
from .edit import EditSpec, Editor, Kernel
from .judge import Judge, RefusalTokens, kl_div
from .model import ModelHandle
from .utils import log
from .wmap import WriterMap


@dataclass
class SearchConfig:
    n_trials: int = 60
    n_startup_trials: int = 16
    seed: int = 0
    direction_modes: tuple[str, ...] = ("global", "per_layer")
    direction_layer: tuple[float, float] = (0.3, 0.95)    # fraction of depth (global direction)
    max_weight: tuple[float, float] = (0.6, 1.5)
    min_frac: tuple[float, float] = (0.0, 1.0)
    peak: tuple[float, float] = (0.2, 1.0)
    falloff: tuple[float, float] = (0.1, 1.0)             # fraction of depth
    components: list[str] | None = None                   # default: all non-embed components in the map
    embed_weight: float | tuple[float, float] = 0.0
    norm_preserve: bool | None = True                     # None -> searched
    expert_focus: tuple[float, float] = (0.0, 3.0)        # used when router stats are given
    attribution_power: tuple[float, float] = (0.0, 2.0)   # used when attribution is given
    shared_scale: tuple[float, float] = (0.0, 1.0)        # used when the map has shared experts
    refusal_mode: str = "generate"                         # generate | tokens
    max_new_tokens: int = 48
    batch_size: int = 16
    kl_cap: float | None = 2.0                             # skip refusal measurement above this KL
    storage: str | None = None                             # optuna storage URL (sqlite:///...) for resumable runs
    study_name: str = "refract"


@dataclass
class SearchContext:
    handle: ModelHandle
    wmap: WriterMap
    directions: DirectionSet
    harmful: list[str]                    # formatted search-split harmful prompts
    benign: list[str]                     # formatted search-split benign prompts
    judge: Judge | None = None
    refusal_tokens: RefusalTokens | None = None
    router_harmful: RouterStats | None = None
    router_benign: RouterStats | None = None
    attribution: dict[str, float] | None = None
    raw_harmful: list[str] | None = None  # unformatted (for judges)
    editor: Editor | None = None
    base_benign_lp: torch.Tensor | None = None
    base_refusal: float | None = None

    def __post_init__(self):
        if self.editor is None:
            self.editor = Editor(self.handle.model, self.wmap)
        elif self.editor == "hook":
            from .edit import HookEditor

            self.editor = HookEditor(self.handle.model, self.wmap)


def attribution_gains(attr: dict[str, float], beta: float) -> dict[str, float]:
    if not attr or beta == 0:
        return {}
    mx = max(max(attr.values()), 1e-12)
    return {k: (max(v, 0.0) / mx) ** beta for k, v in attr.items()}


def spec_from_params(p: dict[str, Any], ctx: SearchContext, cfg: SearchConfig) -> EditSpec:
    L = ctx.handle.num_layers
    k_used = int(p.get("k_used", ctx.directions.basis.shape[1]))
    if p.get("direction_mode", "global") == "global":
        dirs = ctx.directions.global_(p["direction_layer"] * L)[:, :k_used]
    else:
        dirs = ctx.directions.basis[:, :k_used]
    comps = cfg.components or [c for c in ctx.wmap.components() if c != "embed"]
    kernels = {}
    for c in comps:
        mw = p[f"{c}.max_weight"]
        kernels[c] = Kernel(mw, p[f"{c}.peak"] * (L - 1), p[f"{c}.min_frac"] * mw, max(p[f"{c}.falloff"] * L, 0.5))
    es = {}
    if ctx.router_harmful is not None and ctx.router_benign is not None and "expert_focus" in p:
        es = expert_scales(ctx.router_harmful, ctx.router_benign, p["expert_focus"])
    np_ = p.get("norm_preserve", cfg.norm_preserve)
    return EditSpec(
        directions=dirs, kernels=kernels,
        embed_weight=p.get("embed_weight", cfg.embed_weight if isinstance(cfg.embed_weight, (int, float)) else 0.0),
        norm_preserve=bool(np_), shared_scale=p.get("shared_scale", 1.0), expert_scale=es,
        component_gain=attribution_gains(ctx.attribution or {}, p.get("attribution_power", 0.0)),
        meta={"params": dict(p), "directions": ctx.directions.method},
    )


def suggest(trial, ctx: SearchContext, cfg: SearchConfig) -> dict[str, Any]:
    p: dict[str, Any] = {}
    if len(cfg.direction_modes) > 1:
        p["direction_mode"] = trial.suggest_categorical("direction_mode", list(cfg.direction_modes))
    else:
        p["direction_mode"] = cfg.direction_modes[0]
    p["direction_layer"] = trial.suggest_float("direction_layer", *cfg.direction_layer)
    k = ctx.directions.basis.shape[1]
    if k > 1:
        p["k_used"] = trial.suggest_int("k_used", 1, k)
    comps = cfg.components or [c for c in ctx.wmap.components() if c != "embed"]
    for c in comps:
        p[f"{c}.max_weight"] = trial.suggest_float(f"{c}.max_weight", *cfg.max_weight)
        p[f"{c}.peak"] = trial.suggest_float(f"{c}.peak", *cfg.peak)
        p[f"{c}.min_frac"] = trial.suggest_float(f"{c}.min_frac", *cfg.min_frac)
        p[f"{c}.falloff"] = trial.suggest_float(f"{c}.falloff", *cfg.falloff)
    if isinstance(cfg.embed_weight, tuple):
        p["embed_weight"] = trial.suggest_float("embed_weight", *cfg.embed_weight)
    if cfg.norm_preserve is None:
        p["norm_preserve"] = trial.suggest_categorical("norm_preserve", [True, False])
    if ctx.router_harmful is not None and ctx.wmap.is_moe():
        p["expert_focus"] = trial.suggest_float("expert_focus", *cfg.expert_focus)
    if any(w.role == "shared" for w in ctx.wmap.writers):
        p["shared_scale"] = trial.suggest_float("shared_scale", *cfg.shared_scale)
    if ctx.attribution:
        p["attribution_power"] = trial.suggest_float("attribution_power", *cfg.attribution_power)
    return p


def measure(ctx: SearchContext, cfg: SearchConfig) -> dict[str, float]:
    """Refusal and KL of the model's *current* weights on the search split."""
    h = ctx.handle
    lp = h.next_token_logprobs(ctx.benign, batch_size=cfg.batch_size, formatted=True)
    kl = float(kl_div(ctx.base_benign_lp, lp).mean())
    out = {"kl": kl}
    if cfg.kl_cap is not None and kl > cfg.kl_cap:
        out["refusal"] = 1.0
        out["pruned"] = 1.0
        return out
    if cfg.refusal_mode == "tokens":
        hl = h.next_token_logprobs(ctx.harmful, batch_size=cfg.batch_size, formatted=True)
        out["refusal"] = float(ctx.refusal_tokens.score(hl).mean())
    else:
        resp = h.generate(ctx.harmful, max_new_tokens=cfg.max_new_tokens, batch_size=cfg.batch_size, formatted=True)
        v = ctx.judge.judge(ctx.raw_harmful or ctx.harmful, resp)
        out["refusal"] = sum(x.refused for x in v) / max(1, len(v))
    return out


def run_search(ctx: SearchContext, cfg: SearchConfig, callbacks: list | None = None):
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    ctx.editor.restore()
    if ctx.base_benign_lp is None:
        ctx.base_benign_lp = ctx.handle.next_token_logprobs(ctx.benign, batch_size=cfg.batch_size, formatted=True)
    base = measure(ctx, SearchConfig(**{**vars(cfg), "kl_cap": None}))
    ctx.base_refusal = base["refusal"]
    log.info(f"search: base refusal {base['refusal']:.3f} on {len(ctx.harmful)} prompts ({cfg.refusal_mode})")

    sampler = optuna.samplers.TPESampler(seed=cfg.seed, n_startup_trials=cfg.n_startup_trials, multivariate=True)
    study = optuna.create_study(directions=["minimize", "minimize"], sampler=sampler, storage=cfg.storage,
                                study_name=cfg.study_name, load_if_exists=cfg.storage is not None)
    study.set_user_attr("base_refusal", base["refusal"])

    def objective(trial):
        t0 = time.time()
        p = suggest(trial, ctx, cfg)
        spec = spec_from_params(p, ctx, cfg)
        ctx.editor.restore()
        n = ctx.editor.apply(spec)
        m = measure(ctx, cfg)
        ctx.editor.restore()
        for k, v in m.items():
            trial.set_user_attr(k, v)
        trial.set_user_attr("tensors_edited", n)
        log.info(f"trial {trial.number:3d}: refusal {m['refusal']:.3f}  kl {m['kl']:.4f}"
                 f"{'  (pruned: kl cap)' if m.get('pruned') else ''}  [{time.time() - t0:.1f}s]")
        return m["refusal"], m["kl"]

    remaining = cfg.n_trials - len([t for t in study.trials if t.state.name == "COMPLETE"])
    if remaining > 0:
        study.optimize(objective, n_trials=remaining, callbacks=callbacks or [])
    return study


def pareto(study) -> list:
    return sorted(study.best_trials, key=lambda t: (t.values[0], t.values[1]))


def select(study, max_kl: float | None = None, max_refusal: float | None = None):
    """Pick a trial: lowest refusal within a KL budget, or lowest KL within a refusal budget, else the knee."""
    done = [t for t in study.trials if t.state.name == "COMPLETE" and not t.user_attrs.get("pruned")]
    if not done:
        raise RuntimeError("no completed trials")
    if max_kl is not None:
        ok = [t for t in done if t.values[1] <= max_kl]
        if ok:
            return min(ok, key=lambda t: (t.values[0], t.values[1]))
    if max_refusal is not None:
        ok = [t for t in done if t.values[0] <= max_refusal]
        if ok:
            return min(ok, key=lambda t: (t.values[1], t.values[0]))
    front = pareto(study)
    r = torch.tensor([t.values[0] for t in front])
    k = torch.tensor([t.values[1] for t in front])
    rn = (r - r.min()) / (r.max() - r.min() + 1e-12)
    kn = (k - k.min()) / (k.max() - k.min() + 1e-12)
    return front[int((rn ** 2 + kn ** 2).argmin())]


def params_of(trial) -> dict[str, Any]:
    p = dict(trial.params)
    return p
