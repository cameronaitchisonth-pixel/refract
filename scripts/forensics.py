"""Forensic comparison of published abliterations against their base (H2 in PLAN.md).

usage: python scripts/forensics.py BASE EDITED [EDITED ...] [--directions runs/x/directions.pt --layer 16]
"""

import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download

from refract.analysis.weightdiff import weight_diff
from refract.directions import DirectionSet


def local(m: str) -> str:
    return m if Path(m).exists() else snapshot_download(m, allow_patterns=["*.json", "*.safetensors"])


ap = argparse.ArgumentParser()
ap.add_argument("base")
ap.add_argument("edited", nargs="+")
ap.add_argument("--directions")
ap.add_argument("--layer", type=float)
ap.add_argument("--out", default="forensics")
a = ap.parse_args()
refs = None
if a.directions:
    ds = DirectionSet.load(a.directions)
    layer = a.layer if a.layer is not None else max(range(ds.num_resid), key=lambda i: ds.scores["auroc"][i])
    refs = ds.at(layer)
out = Path(a.out)
out.mkdir(exist_ok=True)
base = local(a.base)
for e in a.edited:
    res = weight_diff(base, local(e), refs=refs, out=out / (e.replace("/", "__") + ".json"))
    print(f"\n=== {e}: {res['changed_tensors']} tensors changed; "
          f"single global direction likely: {res.get('single_global_direction_likely')} "
          f"(mean |cos| between removed dirs {res.get('removed_dir_mean_abs_cos', float('nan')):.3f}); "
          f"layers touched: {res.get('layer_profile')}")
    print(f"{'component':10s} {'tensors':>7s} {'rel_chg':>8s} {'rank1_E':>8s} {'proj_like':>9s} {'colnorm_chg':>11s} {'rfac_cos':>8s} {'in_ref':>7s}")
    for c, s in sorted(res["by_component"].items()):
        ir = s["mean_in_ref_span"]
        print(f"{c:10s} {s['tensors']:7d} {s['mean_rel_change']:8.4f} {s['rank1_energy']:8.3f} "
              f"{s['projection_like']:9d} {s['mean_col_norm_change']:11.5f} {s.get('mean_right_factor_cos', 0):8.3f} {'' if ir is None else f'{ir:7.3f}'}")
    for c, k in res.get("recovered_kernels", {}).items():
        print(f"  recovered {c} strength by layer: " + " ".join(f"{l}:{v:.2f}" for l, v in k.items()))
