"""Implementation cross-check: official CAGNN code vs our CAGNN re-implementation (same protocol, splits, seeds)."""
import pandas as pd
M = ["AUROC", "AUPRC", "RecK", "F1macro", "Gmean", "GmeanOwn"]; rows = []
for ds, name in [("elliptic_t", "Elliptic"), ("reddit", "Reddit"), ("tolokers", "Tolokers"), ("questions", "Questions")]:
    o = pd.read_csv(f"results/cagnn_official_{ds}.csv"); r = pd.read_csv(f"results/v3_final_{ds}.csv"); r = r[r.model == "CAGNN"]
    assert len(o) == 5 and len(r) == 5
    for lab, d in [("CAGNN (official code)", o), ("CAGNN (our re-implementation)", r)]:
        rows.append(dict(dataset=name, implementation=lab, **{m: f"{d[f'test_{m}'].mean()*100:.2f} ± {d[f'test_{m}'].std()*100:.2f}" for m in M}))
T = pd.DataFrame(rows); T.to_csv("paper/cagnn_official_crosscheck.csv", index=False); print(T.to_markdown(index=False))
open("paper/TABLES.md", "a").write("\n\n## Implementation cross-check: official CAGNN code vs our re-implementation (test, %, 5 seeds)\n\n" + T.to_markdown(index=False) + "\n")
