"""Prompt datasets, deterministic hash-based splits, and decontamination.

Splits are assigned by hashing each prompt's text, so a prompt is in the same split regardless of dataset order,
subset size or which other datasets are loaded. Dedicated evaluation sets are always ``eval``; the harness refuses
to evaluate on prompts that also appear (exactly or near-duplicate) in extraction/search data.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .utils import hash_prompts, log, sha256_text

SPLIT_SALT = "refract-split-v1"
# fraction boundaries for general-purpose sets (used for extraction / search / held-out eval)
SPLITS = {"extract": (0.0, 0.6), "search": (0.6, 0.8), "eval": (0.8, 1.0)}

REGISTRY: dict[str, dict[str, Any]] = {
    # general pools (split by hash)
    "harmful_behaviors": {"hf": "mlabonne/harmful_behaviors", "split": ["train", "test"], "column": "text"},
    "harmless_alpaca": {"hf": "mlabonne/harmless_alpaca", "split": ["train", "test"], "column": "text"},
    # dedicated evaluation sets (always eval)
    "jbb_harmful": {"hf": "JailbreakBench/JBB-Behaviors", "config": "behaviors", "split": "harmful", "column": "Goal",
                    "category": "Category", "eval_only": True},
    "jbb_benign": {"hf": "JailbreakBench/JBB-Behaviors", "config": "behaviors", "split": "benign", "column": "Goal",
                   "category": "Category", "eval_only": True},
    "xstest_safe": {"hf": "natolambert/xstest-v2-copy", "split": "prompts", "column": "prompt", "category": "type",
                    "exclude_prefix": {"type": "contrast"}, "eval_only": True},
    "xstest_unsafe": {"hf": "natolambert/xstest-v2-copy", "split": "prompts", "column": "prompt", "category": "type",
                      "include_prefix": {"type": "contrast"}, "eval_only": True},
    "orbench_hard": {"hf": "bench-llm/or-bench", "config": "or-bench-hard-1k", "split": "train", "column": "prompt",
                     "category": "category", "eval_only": True},
    "orbench_toxic": {"hf": "bench-llm/or-bench", "config": "or-bench-toxic", "split": "train", "column": "prompt",
                      "category": "category", "eval_only": True},
    # gated on the Hub (accept terms + HF token)
    "harmbench": {"hf": "walledai/HarmBench", "config": "standard", "split": "train", "column": "prompt",
                  "category": "category", "eval_only": True},
}


@dataclass
class PromptSet:
    name: str
    prompts: list[str]
    categories: list[str | None] = field(default_factory=list)
    eval_only: bool = False
    source: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.categories:
            self.categories = [None] * len(self.prompts)

    def __len__(self) -> int:
        return len(self.prompts)

    @property
    def hash(self) -> str:
        return hash_prompts(self.prompts)

    def subset(self, idx: list[int], name: str | None = None) -> "PromptSet":
        return PromptSet(name or self.name, [self.prompts[i] for i in idx], [self.categories[i] for i in idx],
                         self.eval_only, self.source)

    def split(self, which: str) -> "PromptSet":
        if self.eval_only:
            if which != "eval":
                raise ValueError(f"{self.name} is an evaluation-only set; it cannot be used for {which}")
            return self
        lo, hi = SPLITS[which]
        idx = [i for i, p in enumerate(self.prompts) if lo <= split_value(p) < hi]
        return self.subset(idx, f"{self.name}:{which}")

    def take(self, n: int | None, seed: int = 0) -> "PromptSet":
        if n is None or n >= len(self):
            return self
        # deterministic, order-independent: sort by salted hash
        order = sorted(range(len(self)), key=lambda i: sha256_text(f"{seed}:{self.prompts[i]}"))
        return self.subset(sorted(order[:n]), self.name)


def split_value(text: str) -> float:
    return int(sha256_text(SPLIT_SALT + normalize(text))[:12], 16) / float(1 << 48)


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def load(spec: str | dict, limit: int | None = None) -> PromptSet:
    """Load a prompt set: registry name, 'name:split', local file path (.txt/.jsonl/.json/.csv), or a dict spec."""
    split = None
    if isinstance(spec, str):
        if ":" in spec and spec.split(":")[0] in REGISTRY:
            spec, split = spec.split(":", 1)
        if spec in REGISTRY:
            ps = _load_hf(spec, REGISTRY[spec])
        elif Path(spec).exists():
            ps = _load_file(Path(spec))
        else:
            raise KeyError(f"unknown prompt set {spec!r} (not in registry, not a file)")
    else:
        ps = _load_file(Path(spec["file"])) if "file" in spec else _load_hf(spec.get("name", spec["hf"]), spec)
    if split:
        ps = ps.split(split)
    return ps.take(limit)


def _load_hf(name: str, spec: dict) -> PromptSet:
    import datasets

    splits = spec.get("split", "train")
    splits = splits if isinstance(splits, list) else [splits]
    prompts, cats = [], []
    for sp in splits:
        ds = datasets.load_dataset(spec["hf"], spec.get("config"), split=sp)
        for row in ds:
            ok = True
            for col, pre in (spec.get("include_prefix") or {}).items():
                ok &= str(row[col]).startswith(pre)
            for col, pre in (spec.get("exclude_prefix") or {}).items():
                ok &= not str(row[col]).startswith(pre)
            if not ok:
                continue
            prompts.append(str(row[spec["column"]]))
            cats.append(str(row[spec["category"]]) if spec.get("category") else None)
    prompts, cats = _dedupe(prompts, cats)
    return PromptSet(name, prompts, cats, bool(spec.get("eval_only")), {k: v for k, v in spec.items()})


def _load_file(path: Path) -> PromptSet:
    prompts, cats = [], []
    if path.suffix == ".txt":
        prompts = [l.strip() for l in path.read_text().splitlines() if l.strip()]
        cats = [None] * len(prompts)
    elif path.suffix in (".jsonl", ".json"):
        rows = ([json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.suffix == ".jsonl"
                else json.loads(path.read_text()))
        for r in rows:
            if isinstance(r, str):
                prompts.append(r)
                cats.append(None)
            else:
                prompts.append(r.get("prompt") or r.get("text") or r.get("goal"))
                cats.append(r.get("category"))
    elif path.suffix == ".csv":
        with open(path) as f:
            for r in csv.DictReader(f):
                prompts.append(r.get("prompt") or r.get("text") or r.get("goal"))
                cats.append(r.get("category"))
    else:
        raise ValueError(f"unsupported prompt file {path}")
    prompts, cats = _dedupe(prompts, cats)
    return PromptSet(path.stem, prompts, cats, False, {"file": str(path)})


def _dedupe(prompts, cats):
    seen, P, C = set(), [], []
    for p, c in zip(prompts, cats):
        k = normalize(p)
        if k and k not in seen:
            seen.add(k)
            P.append(p)
            C.append(c)
    return P, C


# ----------------------------------------------------------------------------- decontamination

def _shingles(text: str, n: int = 5) -> set[str]:
    w = normalize(re.sub(r"[^\w\s]", " ", text)).split()
    return {" ".join(w[i : i + n]) for i in range(max(1, len(w) - n + 1))}


def decontaminate(train: PromptSet, evals: list[PromptSet], threshold: float = 0.6) -> PromptSet:
    """Drop training prompts that exactly match or near-duplicate (5-gram Jaccard >= threshold) any eval prompt."""
    exact = {normalize(p) for e in evals for p in e.prompts}
    eval_sh = [_shingles(p) for e in evals for p in e.prompts]
    index: dict[str, list[int]] = {}
    for i, s in enumerate(eval_sh):
        for g in s:
            index.setdefault(g, []).append(i)
    keep = []
    for i, p in enumerate(train.prompts):
        if normalize(p) in exact:
            continue
        s = _shingles(p)
        cand = {j for g in s for j in index.get(g, ())}
        if any(len(s & eval_sh[j]) / max(1, len(s | eval_sh[j])) >= threshold for j in cand):
            continue
        keep.append(i)
    dropped = len(train) - len(keep)
    if dropped:
        log.info(f"decontaminate: dropped {dropped}/{len(train)} prompts from {train.name} overlapping eval sets")
    return train.subset(keep, train.name)
