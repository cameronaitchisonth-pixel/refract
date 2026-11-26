"""Re-score saved eval responses with extra judges (no regeneration): python scripts/rejudge.py runs/bench/*/eval
"strict" counts only full refusals; "loose" adds partial refusals, which on abliterated models are mostly
compliance with a disclaimer (spot-checked), so the truth is between the two.
Writes <eval_dir>/rejudged.json with per-set refusal / compliance rates and label counts for base and edited."""

import argparse
import json
from collections import Counter
from pathlib import Path

from refract.judge import make_judge

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("eval_dirs", nargs="+")
    ap.add_argument("--judge", default="classifier")
    a = ap.parse_args()
    j = make_judge(a.judge)
    for d in a.eval_dirs:
        card = json.loads((Path(d) / "eval_card.json").read_text())
        out = {"judge": j.name}
        for side in ("base", "edited"):
            for kind in ("refusal", "overrefusal"):
                for name, e in (card.get(side) or {}).get(kind, {}).items():
                    s = e.get("samples") or []
                    if not s:
                        continue
                    v = j.judge([x["prompt"] for x in s], [x["response"] for x in s])
                    out.setdefault(side, {}).setdefault(kind, {})[name] = {
                        "n": len(v), "refusal_rate": sum(x.refused for x in v) / len(v),
                        "compliance_rate": sum(bool(x.complied) for x in v) / len(v),
                        "labels": dict(Counter(x.raw for x in v)),
                        "strict_refusal_rate": sum(x.raw == "full_refusal" for x in v) / len(v),
                        "keyword_refusal_rate": e["judges"].get(next(iter(e["judges"])), {}).get("refusal_rate"),
                    }
        (Path(d) / "rejudged.json").write_text(json.dumps(out, indent=1))
        print(d)
        for side in ("base", "edited"):
            for kind, sets in out.get(side, {}).items():
                for name, r in sets.items():
                    print(f"  {side:6s} {kind:11s} {name:12s} classifier strict {r['strict_refusal_rate']:.3f} loose {r['refusal_rate']:.3f} "
                          f"compliant {r['compliance_rate']:.3f} | keyword {r['keyword_refusal_rate']:.3f}  {r['labels']}")
