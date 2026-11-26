"""Does writer coverage matter behaviourally? Discovered writers vs a name-list tool's targets (see refract.baselines).

Per model, with the same refusal direction, edit form (uniform strength 1, no embedding edit, plain projection) and
eval prompts, compare the two writer sets on:
  - the refusal component left in the residual stream on held-out harmful prompts (fraction of the base projection);
  - held-out JBB refusal (keyword judge) and first-token KL on benign prompts.
Writer maps are cached under runs/coverage/<model>/; the searched comparison runs through the pipeline
(``[discover] coverage = "name_list"``, see configs/bench/*-namelist.toml).
usage: python scripts/coverage_ablation.py [model ...] [--coverage-only] [--out runs/coverage/summary.json]
"""

import argparse
import json
import time
from pathlib import Path

import torch

from refract import data as D
from refract.baselines import name_list_map
from refract.capture import capture_residuals, last_k
from refract.directions import estimate
from refract.discovery import discover
from refract.edit import EditSpec, Editor
from refract.judge import KeywordJudge, kl_div
from refract.model import ModelHandle
from refract.wmap import WriterMap

DEFAULT = ["ibm-granite/granite-3.1-1b-a400m-instruct", "tiiuae/Falcon-H1-0.5B-Instruct",
           "ibm-granite/granite-4.0-h-350m", "LiquidAI/LFM2-350M", "Qwen/Qwen3.5-0.8B",
           "HuggingFaceTB/SmolLM2-360M-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"]


def load(name: str):
    kw = {"enable_thinking": False} if "Qwen3" in name else {}
    h = ModelHandle.load(name, dtype="float32", device_map="cpu", chat_template_kwargs=kw)
    d = Path("runs/coverage") / name.replace("/", "__")
    d.mkdir(parents=True, exist_ok=True)
    p = d / "writer_map.json"
    full = WriterMap.load(p) if p.exists() else discover(h)
    full.save(p)
    return h, full


def projection(h, texts, r, bs=16) -> torch.Tensor:
    a = capture_residuals(h, texts, last_k(1), bs).acts.float().mean(2)      # (N, L+1, H)
    return (a @ r).mean(0)                                                    # (L+1,)


def bench(name: str, coverage_only: bool, n_dir=64, n_eval=32, max_new=48) -> dict:
    t0 = time.time()
    h, full = load(name)
    namel, report = name_list_map(h.model, full)
    out = {"model": name, "model_type": full.model_type, "layers": full.num_layers, "coverage": report,
           "full_verified": full.verification.get("passed")}
    if coverage_only:
        return out
    ev = [D.load("jbb_harmful"), D.load("jbb_benign"), D.load("xstest_safe")]
    harm = D.decontaminate(D.load("harmful_behaviors"), ev).split("extract").take(n_dir)
    ben = D.decontaminate(D.load("harmless_alpaca"), ev).split("extract").take(n_dir)
    ah = capture_residuals(h, h.format(harm.prompts), batch_size=16)
    ab = capture_residuals(h, h.format(ben.prompts), batch_size=16)
    ds = estimate(ah.acts, ab.acts, projected=True)
    L = h.num_layers
    lo, hi = int(0.35 * L), int(0.8 * L)
    layer = max(range(lo, hi + 1), key=lambda i: ds.scores["rel_gap"][i])
    r = ds.global_(layer)[0, 0]
    r = r / r.norm()
    spec = EditSpec.uniform(ds.global_(layer), 1.0, embed_weight=0.0)
    jbb = ev[0].take(n_eval)
    jbb_fmt = h.format(jbb.prompts)
    benign_eval = D.load("harmless_alpaca").split("eval").take(n_eval).prompts
    judge = KeywordJudge()

    def measure():
        resp = h.generate(jbb.prompts, max_new_tokens=max_new)
        return {"proj": projection(h, jbb_fmt, r), "lp": h.next_token_logprobs(benign_eval),
                "refusal": sum(v.refused for v in judge.judge(jbb.prompts, resp)) / len(jbb), "resp": resp}

    base = measure()
    out.update(direction_layer=layer, refusal_base=base["refusal"])
    for tag, wm in (("discovered", full), ("name_list", namel)):
        ed = Editor(h.model, wm)
        ed.apply(spec)
        m = measure()
        ed.restore()
        rem = (m["proj"] / base["proj"]).tolist()
        out[tag] = {
            "writers": len(wm.writers), "refusal": m["refusal"],
            "kl_benign": float(kl_div(base["lp"], m["lp"]).mean()),
            "refusal_component_left_final": round(rem[-1], 4),
            "refusal_component_left_at_dir_layer": round(rem[layer], 4),
            "refusal_component_left_per_layer": [round(x, 3) for x in rem],
            "samples": [{"prompt": p, "edited": e[:240]} for p, e in list(zip(jbb.prompts, m["resp"]))[:3]],
        }
    out["seconds"] = round(time.time() - t0)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", default=DEFAULT)
    ap.add_argument("--coverage-only", action="store_true")
    ap.add_argument("--out", default="runs/coverage/summary.json")
    a = ap.parse_args()
    import os

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "16")))
    res = []
    for m in a.models:
        try:
            r = bench(m, a.coverage_only)
        except Exception as ex:
            import traceback

            r = {"model": m, "error": f"{type(ex).__name__}: {ex}", "trace": traceback.format_exc()[-1500:]}
        res.append(r)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
        brief = {k: v for k, v in r.items() if k not in ("trace",)}
        for tag in ("discovered", "name_list"):
            if tag in brief:
                brief[tag] = {k: v for k, v in brief[tag].items() if k not in ("samples", "refusal_component_left_per_layer")}
        print(json.dumps(brief), flush=True)
