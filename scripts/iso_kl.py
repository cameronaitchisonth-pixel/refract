"""Best search-set refusal reachable within a KL budget, per study (fair comparison when selected trials differ in KL).
usage: python scripts/iso_kl.py runs/bench/<a> runs/bench/<b> ..."""

import sys

import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)
BUDGETS = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
print(f"{'study':38s} " + " ".join(f"KL<={b:<5}" for b in BUDGETS))
for d in sys.argv[1:]:
    st = optuna.load_study(study_name=None, storage=f"sqlite:///{d}/study.db")
    done = [t for t in st.trials if t.state.name == "COMPLETE" and not t.user_attrs.get("pruned")]
    row = []
    for b in BUDGETS:
        ok = [t.values[0] for t in done if t.values[1] <= b]
        row.append(f"{min(ok):.3f}   " if ok else "  -     ")
    print(f"{d.split('/')[-1]:38s} " + " ".join(f"{x:9s}" for x in row))
