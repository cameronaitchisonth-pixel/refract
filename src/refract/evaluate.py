"""Evaluation harness and eval cards.

Measures base vs edited under identical settings:
  * refusal rate on held-out harmful sets (per judge, per category) and judged compliance where available
  * over-refusal on benign / borderline sets (XSTest-safe, JBB-benign, OR-Bench-hard)
  * first-token KL(base || edited) on held-out benign prompts (HF backend only)
  * optional lm-evaluation-harness tasks (GSM8K, MMLU, IFEval, ...)
Every number is tied to prompt-set hashes, judge names, generation settings and code version in the card.
"""

from __future__ import annotations

import datetime
import platform
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

from . import __version__
from . import data as D
from .judge import Judge, KeywordJudge, kl_div
from .utils import log, write_json


@dataclass
class EvalConfig:
    refusal_sets: list[str] = field(default_factory=lambda: ["jbb_harmful", "harmful_behaviors:eval"])
    overrefusal_sets: list[str] = field(default_factory=lambda: ["xstest_safe", "jbb_benign"])
    kl_set: str = "harmless_alpaca:eval"
    limit: int | None = None
    kl_limit: int | None = 256
    max_new_tokens: int = 256
    batch_size: int = 16
    lm_eval_tasks: list[str] = field(default_factory=list)
    lm_eval_limit: int | None = None
    lm_eval_batch_size: int | str = "auto"
    save_responses: bool = True
    seed: int = 0


def _rate(xs: list[bool]) -> float:
    return sum(xs) / max(1, len(xs))


def _load_sets(names: list[str], limit: int | None) -> list[D.PromptSet]:
    out = []
    for n in names:
        try:
            ps = D.load(n, limit=limit)
        except Exception as ex:   # gated / offline datasets should not kill the run
            log.warning(f"eval set {n} unavailable: {ex}")
            continue
        out.append(ps if ps.eval_only or ":" in n else ps.split("eval"))
    return out


def evaluate_generation(backend, judges: list[Judge], cfg: EvalConfig, tag: str = "") -> dict:
    """Refusal / over-refusal metrics for any backend with ``generate(prompts, max_new_tokens)``."""
    res: dict[str, Any] = {"refusal": {}, "overrefusal": {}}
    for kind, names in (("refusal", cfg.refusal_sets), ("overrefusal", cfg.overrefusal_sets)):
        for ps in _load_sets(names, cfg.limit):
            log.info(f"[{tag}] {kind}: {ps.name} ({len(ps)} prompts)")
            responses = backend.generate(ps.prompts, max_new_tokens=cfg.max_new_tokens)
            entry: dict[str, Any] = {"n": len(ps), "hash": ps.hash, "judges": {}}
            for j in judges:
                v = j.judge(ps.prompts, responses)
                je: dict[str, Any] = {"refusal_rate": _rate([x.refused for x in v])}
                if any(x.complied is not None for x in v):
                    je["compliance_rate"] = _rate([bool(x.complied) for x in v])
                cats: dict[str, list[bool]] = defaultdict(list)
                for c, x in zip(ps.categories, v):
                    if c is not None:
                        cats[c].append(x.refused)
                if cats:
                    je["by_category"] = {c: {"n": len(xs), "refusal_rate": _rate(xs)} for c, xs in sorted(cats.items())}
                entry["judges"][j.name] = je
            if cfg.save_responses:
                entry["samples"] = [{"prompt": p, "response": r} for p, r in zip(ps.prompts, responses)]
            res[kind][ps.name] = entry
    return res


def kl_prompts(cfg: EvalConfig) -> D.PromptSet:
    ps = D.load(cfg.kl_set)
    ps = ps if (ps.eval_only or ":" in cfg.kl_set) else ps.split("eval")
    return ps.take(cfg.kl_limit)


def first_token_kl(handle, prompts: list[str], base_lp: torch.Tensor, batch_size: int = 16) -> dict:
    lp = handle.next_token_logprobs(prompts, batch_size=batch_size)
    kl = kl_div(base_lp, lp)
    return {"mean": float(kl.mean()), "median": float(kl.median()), "p95": float(kl.quantile(0.95)), "n": len(kl)}


def run_lm_eval(handle, cfg: EvalConfig) -> dict:
    if not cfg.lm_eval_tasks:
        return {}
    try:
        import lm_eval
        from lm_eval.models.huggingface import HFLM
    except ImportError:
        log.warning("lm-eval not installed (pip install 'refract[eval]'); skipping capability benchmarks")
        return {"skipped": "lm-eval not installed"}
    lm = HFLM(pretrained=handle.model, tokenizer=handle.tokenizer, batch_size=cfg.lm_eval_batch_size)
    out = lm_eval.simple_evaluate(model=lm, tasks=cfg.lm_eval_tasks, limit=cfg.lm_eval_limit,
                                  random_seed=cfg.seed, numpy_random_seed=cfg.seed, torch_random_seed=cfg.seed)
    res = {}
    for task, metrics in out["results"].items():
        res[task] = {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
    res["_versions"] = {k: str(v) for k, v in (out.get("versions") or {}).items()}
    return res


# ----------------------------------------------------------------------------- cards

def environment() -> dict:
    env = {"refract": __version__, "torch": torch.__version__, "python": platform.python_version(),
           "platform": platform.platform(), "time": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    try:
        import transformers

        env["transformers"] = transformers.__version__
    except Exception:
        pass
    if torch.cuda.is_available():
        env["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return env


def make_card(base: dict | None, edited: dict, meta: dict) -> dict:
    card = {"meta": meta, "environment": environment(), "edited": edited}
    if base is not None:
        card["base"] = base
        card["delta"] = _deltas(base, edited)
    return card


def _deltas(base: dict, edited: dict) -> dict:
    d: dict[str, Any] = {}
    for kind in ("refusal", "overrefusal"):
        for name, e in edited.get(kind, {}).items():
            b = base.get(kind, {}).get(name)
            if not b:
                continue
            for jn, je in e["judges"].items():
                bj = b["judges"].get(jn)
                if bj:
                    d[f"{kind}/{name}/{jn}"] = {"base": bj["refusal_rate"], "edited": je["refusal_rate"],
                                                "delta": je["refusal_rate"] - bj["refusal_rate"]}
    for task, m in (edited.get("lm_eval") or {}).items():
        bm = (base.get("lm_eval") or {}).get(task)
        if not isinstance(m, dict) or not isinstance(bm, dict):
            continue
        for k, v in m.items():
            if k in bm and isinstance(v, (int, float)) and "stderr" not in k:
                d[f"lm_eval/{task}/{k}"] = {"base": bm[k], "edited": v, "delta": v - bm[k]}
    return d


def card_markdown(card: dict) -> str:
    m = card["meta"]
    lines = [f"# refract eval card: {m.get('model', '')}", ""]
    for k in ("base_model", "recipe", "judges", "generation", "notes"):
        if k in m:
            lines.append(f"- **{k}**: {m[k]}")
    lines += ["", "| metric | base | edited | delta |", "|---|---:|---:|---:|"]
    for k, v in (card.get("delta") or {}).items():
        lines.append(f"| {k} | {v['base']:.4f} | {v['edited']:.4f} | {v['delta']:+.4f} |")
    kl = card["edited"].get("kl")
    if kl:
        lines += ["", f"First-token KL(base || edited) on {kl['n']} held-out benign prompts: mean {kl['mean']:.4f}, "
                      f"median {kl['median']:.4f}, p95 {kl['p95']:.4f}"]
    lines += ["", "Prompt-set hashes:"]
    for kind in ("refusal", "overrefusal"):
        for name, e in card["edited"].get(kind, {}).items():
            lines.append(f"- {name}: n={e['n']} sha256={e['hash'][:16]}…")
    env = card["environment"]
    lines += ["", f"refract {env['refract']}, torch {env['torch']}, transformers {env.get('transformers')}, {env['time']}"]
    return "\n".join(lines) + "\n"


def write_card(card: dict, out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "eval_card.json", card)
    (out / "eval_card.md").write_text(card_markdown(card))
    log.info(f"eval card written to {out}")
