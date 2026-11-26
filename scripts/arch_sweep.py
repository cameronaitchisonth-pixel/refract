"""Conformance sweep: discovery + exact-orthogonality verification on a tiny random instance of every
causal-LM architecture in the installed transformers. Each architecture runs in its own subprocess.

usage: python scripts/arch_sweep.py [--types a,b,c] [--workers 8] [--out runs/arch_sweep.json]
"""

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WORKER = r'''
import json, sys, traceback, warnings, os
os.environ.setdefault("OMP_NUM_THREADS", "2")
warnings.filterwarnings("ignore")
os.environ["REFRACT_LOGLEVEL"] = "ERROR"
import torch
torch.set_num_threads(2)
mt = sys.argv[1]
res = {"type": mt, "stage": "config"}
try:
    from refract.shrink import tiny_config, build_random
    cfg = tiny_config(mt, num_layers=4)
    res["stage"] = "build"
    m = build_random(cfg, dtype=torch.float32)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if p.ndim == 1 and "norm" in n:
                p.add_(0.3 * torch.randn_like(p))
    res["class"] = type(m).__name__
    res["stage"] = "forward"
    ids = torch.randint(0, 200, (1, 8))
    with torch.no_grad():
        m(input_ids=ids, use_cache=False)
    res["stage"] = "handle"
    from refract.model import ModelHandle
    h = ModelHandle.from_model(m)
    res["stage"] = "discover"
    from refract.discovery import discover
    w = discover(h, verify=True, n_tokens=16)
    v = w.verification
    res.update(stage="done", passed=v["passed"], before=v["max_cos_before"], after=v["max_cos_after"],
               writers=len(w.writers), summary=w.summary(), notes=w.notes,
               components=sorted({(x.component, x.role) for x in w.writers}))
except Exception as e:
    res["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    res["trace"] = traceback.format_exc()[-1500:]
print("@@RESULT@@" + json.dumps(res, default=str))
'''


def run_one(mt: str, timeout: int) -> dict:
    t0 = time.time()
    try:
        p = subprocess.run([sys.executable, "-c", WORKER, mt], capture_output=True, text=True, timeout=timeout)
        line = next((l for l in p.stdout.splitlines() if l.startswith("@@RESULT@@")), None)
        if line is None:
            return {"type": mt, "stage": "crash", "error": (p.stderr or p.stdout)[-600:]}
        r = json.loads(line[len("@@RESULT@@"):])
    except subprocess.TimeoutExpired:
        r = {"type": mt, "stage": "timeout"}
    r["seconds"] = round(time.time() - t0, 1)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--types")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--out", default="runs/arch_sweep.json")
    a = ap.parse_args()
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES

    types = a.types.split(",") if a.types else sorted(MODEL_FOR_CAUSAL_LM_MAPPING_NAMES)
    with ThreadPoolExecutor(a.workers) as ex:
        results = list(ex.map(lambda t: run_one(t, a.timeout), types))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    prev = {}
    if a.types and Path(a.out).exists():
        prev = {r["type"]: r for r in json.loads(Path(a.out).read_text())}
    for r in results:
        prev[r["type"]] = r
    Path(a.out).write_text(json.dumps(sorted(prev.values(), key=lambda r: r["type"]), indent=1))
    from collections import Counter

    def status(r):
        if r["stage"] == "done":
            return "PASS" if r.get("passed") else "VERIFY_FAIL"
        return r["stage"].upper() + "_FAIL"

    c = Counter(status(r) for r in results)
    print(dict(c))
    for r in results:
        s = status(r)
        if s != "PASS":
            print(f"{s:14s} {r['type']:28s} {r.get('error', '')[:150] if 'error' in r else ('after=%.2g' % r.get('after', -1))}")


if __name__ == "__main__":
    main()
