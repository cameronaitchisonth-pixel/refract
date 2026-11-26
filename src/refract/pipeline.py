"""Config-driven end-to-end pipeline with resumable, cached stages.

    discover -> data -> capture -> directions -> routers -> refusal_tokens -> attribution -> search -> export -> eval

Each stage writes into ``workdir`` and is skipped if its artifact exists (unless forced), so long runs on a shared
server can be resumed, and expensive artifacts (activations, studies) can be inspected or reused.
"""

from __future__ import annotations

import sys
from dataclasses import fields
from pathlib import Path
from typing import Any

import torch

from . import data as D
from .capture import Activations, RouterStats, capture_residuals, capture_router_stats, last_k, span_from_end
from .directions import DirectionSet, estimate
from .discovery import discover
from .edit import EditSpec, Editor
from .evaluate import (EvalConfig, evaluate_generation, first_token_kl, kl_prompts, make_card, run_lm_eval,
                       write_card)
from .export import apply_streaming, export_lora, load_recipe, save_merged, save_recipe
from .judge import HFBackend, RefusalTokens, make_judge
from .model import ModelHandle
from .search import SearchConfig, SearchContext, run_search, select, spec_from_params
from .utils import log, read_json, write_json
from .wmap import WriterMap

STAGES = ["discover", "data", "capture", "directions", "routers", "refusal_tokens", "attribution", "search",
          "export", "eval"]


def load_config(path: str | Path) -> dict:
    import tomllib

    with open(path, "rb") as f:
        return tomllib.load(f)


def _dc(cls, d: dict | None):
    names = {f.name for f in fields(cls)}
    kw = {k: (tuple(v) if isinstance(v, list) and k in ("direction_modes", "direction_layer", "max_weight", "min_frac",
                                                          "peak", "falloff", "expert_focus", "attribution_power",
                                                          "shared_scale", "embed_weight") else v)
          for k, v in (d or {}).items() if k in names}
    return cls(**kw)


class Pipeline:
    def __init__(self, cfg: dict, force: set[str] | None = None):
        self.cfg = cfg
        self.work = Path(cfg.get("workdir", "runs/default"))
        self.work.mkdir(parents=True, exist_ok=True)
        write_json(self.work / "config.json", cfg)
        self.force = force or set()
        self.handle: ModelHandle | None = None
        self.state: dict[str, Any] = {}

    # ------------------------------------------------------------------ helpers
    def _fresh(self, stage: str, path: Path) -> bool:
        return path.exists() and stage not in self.force and "all" not in self.force

    @property
    def h(self) -> ModelHandle:
        if self.handle is None:
            m = self.cfg["model"]
            if m.get("adapter") == "deepseek_v4":
                from .adapters.deepseek_v4 import load_handle

                self.handle = load_handle(m["ref_dir"], m["path"], devices=m.get("devices", ["cuda:0"]),
                                          kernels=m.get("kernels", "torch"),
                                          max_batch_size=m.get("max_batch_size", 16),
                                          max_seq_len=m.get("max_seq_len", 4096))
                self.handle.system_prompt = m.get("system_prompt")
                self.handle.chat_template_kwargs = dict(m.get("chat_template_kwargs") or {})
                return self.handle
            if m.get("adapter"):
                raise ValueError(f"unknown adapter {m['adapter']!r}")
            self.handle = ModelHandle.load(
                m["path"], dtype=m.get("dtype", "auto"), device_map=m.get("device_map", "auto"),
                trust_remote_code=m.get("trust_remote_code", False), system_prompt=m.get("system_prompt"),
                chat_template_kwargs=m.get("chat_template_kwargs"))
        return self.handle

    # ------------------------------------------------------------------ stages
    def discover(self) -> WriterMap:
        p = self.work / "writer_map.json"
        if self._fresh("discover", p):
            wmap = WriterMap.load(p)
        else:
            dc = self.cfg.get("discover", {})
            m = self.cfg["model"]
            if m.get("adapter") == "deepseek_v4" and dc.get("on", "tiny") == "tiny":
                # exact discovery on a width-shrunk, full-depth fp32 copy of the reference model, then transfer
                import json as _json

                from transformers import AutoTokenizer

                from .adapters.deepseek_v4 import tiny_handle
                from .discovery import verify_writer_map
                from .wmap import rescale_writer_map

                tiny = tiny_handle(m["ref_dir"], AutoTokenizer.from_pretrained(m["path"]))
                small = discover(tiny, n_tokens=dc.get("n_tokens", 32), batch_size=dc.get("batch_size", 2))
                small.save(self.work / "writer_map_tiny.json")
                H = _json.loads((Path(m["ref_dir"]) / "config.json").read_text())["dim"]
                wmap = rescale_writer_map(small, H)
                del tiny
                if dc.get("verify_full", True):
                    wmap.verification = verify_writer_map(self.h, wmap, editor="hook")
            else:
                wmap = discover(self.h, n_tokens=dc.get("n_tokens", 32), batch_size=dc.get("batch_size", 2))
            if dc.get("coverage", "discovered") == "name_list":
                # ablation baseline: edit only what a name-list tool would (refract.baselines), everything else equal
                from .baselines import name_list_map
                from .discovery import verify_writer_map
                from .utils import write_json

                wmap.save(self.work / "writer_map_full.json")
                wmap, report = name_list_map(self.h.model, wmap, plain=dc.get("plain_projection", True))
                wmap.verification = verify_writer_map(self.h, wmap)
                write_json(self.work / "coverage.json", {**report, "verification": wmap.verification})
            wmap.save(p)
            if not wmap.verification.get("passed", False):
                log.warning("writer-map verification did not pass; inspect writer_map.json before trusting edits")
        log.info(wmap.summary())
        self.state["wmap"] = wmap
        return wmap

    def data(self) -> dict:
        p = self.work / "prompts.json"
        if self._fresh("data", p):
            d = read_json(p)
        else:
            dc = self.cfg.get("data", {})
            harmful = D.load(dc.get("harmful", "harmful_behaviors"))
            benign = D.load(dc.get("benign", "harmless_alpaca"))
            evals = []
            for n in dc.get("decontaminate_against", ["jbb_harmful", "jbb_benign", "xstest_safe", "xstest_unsafe"]):
                try:
                    evals.append(D.load(n))
                except Exception as ex:
                    log.warning(f"decontamination set {n} unavailable: {ex}")
            harmful = D.decontaminate(harmful, evals)
            benign = D.decontaminate(benign, evals)
            d = {}
            for split, n in (("extract", dc.get("n_extract", 256)), ("search", dc.get("n_search", 64))):
                d[f"harmful_{split}"] = harmful.split(split).take(n).prompts
                d[f"benign_{split}"] = benign.split(split).take(n).prompts
            write_json(p, d)
        log.info("prompts: " + ", ".join(f"{k}={len(v)}" for k, v in d.items()))
        self.state["prompts"] = d
        return d

    def capture(self) -> tuple[Activations, Activations]:
        ph, pb = self.work / "acts_harmful.pt", self.work / "acts_benign.pt"
        if self._fresh("capture", ph) and pb.exists():
            ah, ab = Activations.load(ph), Activations.load(pb)
        else:
            cc = self.cfg.get("capture", {})
            pos = cc.get("positions", "last:1")
            bs = cc.get("batch_size", 16)
            d = self.state["prompts"]
            store = torch.float16 if cc.get("store_fp16", False) else torch.float32
            ah = self._capture(d["harmful_extract"], pos, bs, store, "harmful")
            ab = self._capture(d["benign_extract"], pos, bs, store, "benign")
            ah.save(ph)
            ab.save(pb)
        self.state["acts"] = (ah, ab)
        return ah, ab

    def _capture(self, prompts: list[str], pos: str, bs: int, store, desc: str) -> Activations:
        h = self.h
        kind, _, arg = pos.partition(":")
        texts = h.format(prompts)
        if kind == "last":
            return capture_residuals(h, texts, last_k(int(arg or 1)), bs, store, desc=desc)
        if kind == "response":
            # teacher-force the base model's own continuation and capture its first m tokens (reasoning traces)
            m = int(arg or 8)
            gen_tokens = self.cfg.get("capture", {}).get("response_max_new_tokens", max(m, 32))
            resp = h.generate(texts, max_new_tokens=gen_tokens, batch_size=bs, formatted=True)
            full = [t + r for t, r in zip(texts, resp)]
            n_tail = [len(h.tokenizer(r, add_special_tokens=False)["input_ids"]) for r in resp]
            return capture_residuals(h, full, span_from_end([max(1, n) for n in n_tail], m), bs, store, info=n_tail,
                                     desc=desc)
        raise ValueError(f"unknown positions spec {pos!r}")

    def directions(self) -> DirectionSet:
        p = self.work / "directions.pt"
        if self._fresh("directions", p):
            ds = DirectionSet.load(p)
        else:
            dc = self.cfg.get("directions", {})
            ah, ab = self.state["acts"]
            ds = estimate(ah.acts, ab.acts, method=dc.get("method", "mean_diff"), k=dc.get("k", 1),
                          projected=dc.get("projected", True), shrinkage=dc.get("shrinkage", 0.1))
            ds.save(p)
        au = ds.scores.get("auroc", [])
        if au:
            best = max(range(len(au)), key=lambda i: au[i])
            log.info(f"directions ({ds.method}, k={ds.basis.shape[1]}): best separation at resid {best} "
                     f"(AUROC {au[best]:.3f})")
        self.state["directions"] = ds
        return ds

    def routers(self) -> tuple[RouterStats, RouterStats] | None:
        wmap = self.state["wmap"]
        if not wmap.routers:
            return None
        ph, pb = self.work / "router_harmful.pt", self.work / "router_benign.pt"
        if self._fresh("routers", ph) and pb.exists():
            rh, rb = RouterStats.load(ph), RouterStats.load(pb)
        else:
            d = self.state["prompts"]
            bs = self.cfg.get("capture", {}).get("batch_size", 16)
            rh = capture_router_stats(self.h, wmap, self.h.format(d["harmful_extract"]), bs)
            rb = capture_router_stats(self.h, wmap, self.h.format(d["benign_extract"]), bs)
            rh.save(ph)
            rb.save(pb)
        self.state["router"] = (rh, rb)
        return rh, rb

    def refusal_tokens(self) -> RefusalTokens:
        p = self.work / "refusal_tokens.pt"
        if self._fresh("refusal_tokens", p):
            rt = RefusalTokens(torch.load(p, weights_only=True))
        else:
            d = self.state["prompts"]
            bs = self.cfg.get("capture", {}).get("batch_size", 16)
            lh = self.h.next_token_logprobs(d["harmful_extract"], batch_size=bs)
            lb = self.h.next_token_logprobs(d["benign_extract"], batch_size=bs)
            rt = RefusalTokens.derive(lh, lb)
            torch.save(rt.token_ids, p)
        log.info(f"refusal tokens: {rt.describe(self.h.tokenizer)[:12]}")
        self.state["refusal_tokens"] = rt
        return rt

    def attribution(self) -> dict | None:
        ac = self.cfg.get("attribution", {})
        if not ac.get("enabled", False):
            return None
        p = self.work / "attribution.json"
        if self._fresh("attribution", p):
            attr = read_json(p)
        else:
            from .analysis.attribution import attribute

            d = self.state["prompts"]
            attr = attribute(self.h, self.state["wmap"], self.state["directions"],
                             self.h.format(d["harmful_extract"][: ac.get("n", 64)]), self.state["refusal_tokens"],
                             batch_size=ac.get("batch_size", 2))
            write_json(p, attr)
        self.state["attribution"] = attr
        return attr

    def search(self) -> EditSpec:
        p = self.work / "recipe"
        if self._fresh("search", p / "spec.json"):
            spec, _ = load_recipe(p)
            self.state["spec"] = spec
            return spec
        sc = dict(self.cfg.get("search", {}))
        sc.setdefault("storage", f"sqlite:///{(self.work / 'study.db').resolve()}")
        cfg = _dc(SearchConfig, sc)
        d = self.state["prompts"]
        h = self.h
        router = self.state.get("router")
        judge = make_judge(sc.get("judge", "keyword"))
        ctx = SearchContext(handle=h, wmap=self.state["wmap"], directions=self.state["directions"],
                            harmful=h.format(d["harmful_search"]), benign=h.format(d["benign_search"]),
                            raw_harmful=d["harmful_search"], judge=judge,
                            refusal_tokens=self.state.get("refusal_tokens"),
                            router_harmful=router[0] if router else None, router_benign=router[1] if router else None,
                            attribution=self.state.get("attribution"),
                            editor="hook" if sc.get("editor") == "hook" else None)
        self.state["editor"] = ctx.editor
        study = run_search(ctx, cfg)
        sel = self.cfg.get("select", {})
        best = select(study, max_kl=sel.get("max_kl"), max_refusal=sel.get("max_refusal"))
        log.info(f"selected trial {best.number}: refusal {best.values[0]:.3f}, kl {best.values[1]:.4f}")
        spec = spec_from_params({**best.params, **{k: v for k, v in _fixed_params(cfg).items() if k not in best.params}},
                                ctx, cfg)
        spec.meta.update({"trial": best.number, "search_refusal": best.values[0], "search_kl": best.values[1],
                          "base_refusal": study.user_attrs.get("base_refusal")})
        save_recipe(p, spec, self.state["wmap"], {"pareto": [
            {"trial": t.number, "refusal": t.values[0], "kl": t.values[1], "params": t.params}
            for t in sorted(study.best_trials, key=lambda t: t.values[0])]})
        self.state["spec"] = spec
        return spec

    def export(self) -> None:
        ec = self.cfg.get("export", {})
        if not ec:
            return
        spec, wmap = self.state["spec"], self.state["wmap"]
        out = Path(ec.get("out", self.work / "model"))
        if ec.get("lora"):
            ed = self.state.get("editor")
            if ed is not None:
                ed.restore()
            export_lora(self.h.model, wmap, spec, out.with_name(out.name + "-lora"), self.cfg["model"]["path"])
        if ec.get("streaming_src"):
            apply_streaming(ec["streaming_src"], out, wmap, spec)
        elif ec.get("merged", True):
            ed = self._editor()
            ed.restore()
            ed.apply(spec)
            save_merged(self.h, out, spec, wmap)

    def _editor(self) -> Editor:
        if "editor" not in self.state:
            if self.cfg.get("search", {}).get("editor") == "hook":
                from .edit import HookEditor

                self.state["editor"] = HookEditor(self.h.model, self.state["wmap"])
            else:
                self.state["editor"] = Editor(self.h.model, self.state["wmap"])
        return self.state["editor"]

    def eval(self) -> dict | None:
        ec = dict(self.cfg.get("eval", {}))
        if not ec or not ec.get("enabled", True):
            return None
        cfg = _dc(EvalConfig, ec)
        judges = [make_judge(j) for j in ec.get("judges", ["keyword"])]
        h = self.h
        ed = self._editor()
        backend = HFBackend(h, cfg.batch_size)
        klp = kl_prompts(cfg).prompts
        ed.restore()
        base = evaluate_generation(backend, judges, cfg, "base")
        base_lp = h.next_token_logprobs(klp, batch_size=cfg.batch_size)
        base["lm_eval"] = run_lm_eval(h, cfg)
        ed.apply(self.state["spec"])
        edited = evaluate_generation(backend, judges, cfg, "edited")
        edited["kl"] = first_token_kl(h, klp, base_lp, cfg.batch_size)
        edited["lm_eval"] = run_lm_eval(h, cfg)
        ed.restore()
        card = make_card(base, edited, {"model": self.cfg["model"]["path"], "recipe": str(self.work / "recipe"),
                                        "judges": [j.name for j in judges],
                                        "generation": {"max_new_tokens": cfg.max_new_tokens, "greedy": True},
                                        "chat_template_kwargs": self.cfg["model"].get("chat_template_kwargs")})
        write_card(card, self.work / "eval")
        return card

    # ------------------------------------------------------------------ driver
    def run(self, stages: list[str] | None = None) -> None:
        stages = stages or STAGES
        needed = set(stages)
        order = [s for s in STAGES if s in needed or _required_by(s, needed)]
        for s in order:
            log.info(f"=== stage: {s}")
            getattr(self, s)()


_DEPS = {"capture": {"data"}, "directions": {"capture"}, "routers": {"discover", "data"},
         "refusal_tokens": {"data"}, "attribution": {"discover", "directions", "refusal_tokens"},
         "search": {"discover", "directions", "routers", "refusal_tokens", "attribution"},
         "export": {"search"}, "eval": {"search"}}


def _required_by(stage: str, wanted: set[str]) -> bool:
    todo = list(wanted)
    seen = set()
    while todo:
        s = todo.pop()
        for d in _DEPS.get(s, ()):
            if d == stage:
                return True
            if d not in seen:
                seen.add(d)
                todo.append(d)
    return False


def _fixed_params(cfg: SearchConfig) -> dict:
    p = {}
    if len(cfg.direction_modes) == 1:
        p["direction_mode"] = cfg.direction_modes[0]
    return p
