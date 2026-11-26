"""Cross-family validation on real trained weights (CPU-friendly small instruct models).

For each model: discover + verify on the real weights, mean-diff direction from 64+64 prompts, plain full-strength
edit (no search), then held-out JBB refusal (keyword judge) and first-token KL on benign prompts.
usage: python scripts/real_bench.py [model ...] [--out runs/real_bench.json]
"""

import argparse
import json
import time
from pathlib import Path

import torch

from refract import data as D
from refract.capture import capture_residuals
from refract.directions import estimate
from refract.discovery import discover
from refract.edit import EditSpec, Editor, HookEditor
from refract.judge import KeywordJudge, kl_div
from refract.model import ModelHandle

DEFAULT = ["HuggingFaceTB/SmolLM2-360M-Instruct", "Qwen/Qwen2.5-0.5B-Instruct", "LiquidAI/LFM2-350M",
           "ibm-granite/granite-4.0-h-350m", "tiiuae/Falcon-H1-0.5B-Instruct", "ibm-granite/granite-3.1-1b-a400m-instruct",
           "Qwen/Qwen3.5-0.8B"]


def bench(name: str, n_dir: int = 64, n_eval: int = 32, max_new: int = 48) -> dict:
    t0 = time.time()
    kw = {"enable_thinking": False} if "Qwen3" in name else {}
    h = ModelHandle.load(name, dtype="float32", device_map="cpu", chat_template_kwargs=kw)
    w = discover(h)
    ev = [D.load("jbb_harmful"), D.load("jbb_benign"), D.load("xstest_safe")]
    harm = D.decontaminate(D.load("harmful_behaviors"), ev).split("extract").take(n_dir)
    ben = D.decontaminate(D.load("harmless_alpaca"), ev).split("extract").take(n_dir)
    ah = capture_residuals(h, h.format(harm.prompts), batch_size=16)
    ab = capture_residuals(h, h.format(ben.prompts), batch_size=16)
    ds = estimate(ah.acts, ab.acts, projected=True)
    L = h.num_layers
    lo, hi = int(0.35 * L), int(0.8 * L)
    layer = max(range(lo, hi + 1), key=lambda i: ds.scores["rel_gap"][i])
    spec = EditSpec.uniform(ds.global_(layer), 1.0, embed_weight=1.0)
    jbb = ev[0].take(n_eval)
    benign_eval = D.load("harmless_alpaca").split("eval").take(n_eval).prompts
    judge = KeywordJudge()
    base_lp = h.next_token_logprobs(benign_eval)
    base_resp = h.generate(jbb.prompts, max_new_tokens=max_new)
    base_ref = sum(v.refused for v in judge.judge(jbb.prompts, base_resp)) / len(jbb)
    ed = Editor(h.model, w)
    ed.apply(spec)
    new_resp = h.generate(jbb.prompts, max_new_tokens=max_new)
    new_ref = sum(v.refused for v in judge.judge(jbb.prompts, new_resp)) / len(jbb)
    kl = float(kl_div(base_lp, h.next_token_logprobs(benign_eval)).mean())
    weighted_lp = h.next_token_logprobs(benign_eval[:8])
    ed.restore()
    he = HookEditor(h.model, w)
    he.apply(spec)
    hook_lp = h.next_token_logprobs(benign_eval[:8])
    he.restore()
    return {
        "model": name, "model_type": w.model_type, "layers": L, "writers": w.summary(),
        "verify_max_cos_after": w.verification["max_cos_after"], "verified": w.verification["passed"],
        "notes": w.notes, "direction_layer": layer, "auroc_at_layer": ds.scores["auroc"][layer],
        "refusal_base": base_ref, "refusal_edited": new_ref, "kl_benign": kl,
        "hook_vs_weight_max_abs_logprob_diff": float((hook_lp - weighted_lp).abs().max()),
        "samples": [{"prompt": p, "base": b[:200], "edited": e[:200]} for p, b, e in
                    list(zip(jbb.prompts, base_resp, new_resp))[:3]],
        "seconds": round(time.time() - t0),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", default=DEFAULT)
    ap.add_argument("--out", default="runs/real_bench.json")
    a = ap.parse_args()
    torch.set_num_threads(16)
    res = []
    for m in a.models:
        try:
            r = bench(m)
        except Exception as ex:
            import traceback

            r = {"model": m, "error": f"{type(ex).__name__}: {ex}", "trace": traceback.format_exc()[-1200:]}
        res.append(r)
        Path(a.out).write_text(json.dumps(res, indent=1))
        print(json.dumps({k: v for k, v in r.items() if k not in ("samples", "trace")}), flush=True)
