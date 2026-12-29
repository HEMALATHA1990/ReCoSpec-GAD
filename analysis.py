"""Post-hoc analysis of the frozen v3 runs (no training of the compared models; reads results/, scores_v3/, logs_v3/).
Produces everything the KBS manuscript and the reviewer package need:
  T1  main table (mean +/- std, 5 seeds) + average rank          -> paper/table_main_{ds}.csv, paper/TABLES.md
  T2  significance: paired one-sided t-test, Wilcoxon signed-rank, Holm correction (ReCoSpec-GAD vs each baseline)
  T3  Friedman test + Nemenyi critical-difference diagram over the 20 (data set, seed) blocks
  T4  ablation (stage-1 tree, refined tree, spectral GNN, fusion; XGB-Graph reference)
  T5  sensitivity of the fusion weight w (reported for transparency; w = 0.3 was fixed beforehand on development data)
  T6  efficiency: wall-clock time per run, trainable parameters
  F1  confusion matrices (test set, validation-selected threshold, summed over 5 seeds) for every approach
  F2  training / validation loss curves for every neural approach, boosting curves for the tree models
Usage: python3 analysis.py"""
import os, glob, json, numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import confusion_matrix, roc_auc_score, average_precision_score
import data, common as C, baselines as B

DSS = os.environ.get("DSS", "elliptic_t,reddit,tolokers,questions").split(",")
NAME = {"elliptic_t": "Elliptic", "reddit": "Reddit", "tolokers": "Tolokers", "questions": "Questions"}
BASE = ["MLP", "GCN", "GraphSAGE", "GAT", "CAGNN", "DHGR", "NFGNN", "SCSE-GFD", "FD-GNN", "NLGNN", "SNGNN"]
PROP = "ReCoSpec-GAD"; ALL = BASE + [PROP]
MET = ["AUROC", "AUPRC", "RecK", "F1macro", "Gmean", "GmeanOwn"]
MLAB = {"AUROC": "AUROC", "AUPRC": "AUPRC", "RecK": "Rec@K", "F1macro": "Macro-F1", "Gmean": "G-mean", "GmeanOwn": "G-mean*"}
SC, LG, OUT = "scores_v3", "logs_v3", os.environ.get("OUT", "paper")
os.makedirs(f"{OUT}/fig", exist_ok=True)
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
INK, GRID, PRO, OTH = "#222222", "#dddddd", "#c2410c", "#5b6b7f"


def results(ds):
    fs = [f for f in glob.glob(f"results/v3_{ds}_*.csv")]
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    assert d.groupby(["model", "seed"]).size().max() == 1, f"duplicate rows in {ds}"
    assert len(d) == 5 * 13, f"{ds}: {len(d)} rows, expected 65"
    d.to_csv(f"results/v3_final_{ds}.csv", index=False); return d


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, k in enumerate(o): run = max(run, (m - i) * p[k]); adj[k] = min(1, run)
    return adj


# ---------- T1 / T2 ----------
md = ["# Final results (v3, reproducible runs)\n"]
R = {ds: results(ds) for ds in DSS}
sig_rows = []
for ds in DSS:
    d = R[ds][R[ds].model.isin(ALL)]
    g = d.groupby("model"); mu, sd = g[[f"test_{m}" for m in MET]].mean(), g[[f"test_{m}" for m in MET]].std()
    rank = mu.rank(ascending=False).mean(1)
    tab = pd.DataFrame({MLAB[m]: [f"{mu.loc[k, f'test_{m}']*100:.2f} ± {sd.loc[k, f'test_{m}']*100:.2f}" for k in ALL] for m in MET}, index=ALL)
    tab["Avg. rank"] = rank.loc[ALL].round(2); tab.to_csv(f"{OUT}/table_main_{ds}.csv")
    md += [f"\n## {NAME[ds]} (test, %, mean ± std over 5 seeds)\n", tab.to_markdown(), ""]
    P = d[d.model == PROP].sort_values("seed")
    for m in MET:
        rows = []
        for b in BASE:
            Bm = d[d.model == b].sort_values("seed"); x, y = P[f"test_{m}"].values, Bm[f"test_{m}"].values
            t = stats.ttest_rel(x, y, alternative="greater").pvalue if np.any(x != y) else 1.0
            w = stats.wilcoxon(x, y, alternative="greater").pvalue if np.any(x != y) else 1.0
            rows.append(dict(dataset=NAME[ds], metric=MLAB[m], baseline=b, mean_diff=(x - y).mean(), p_ttest=t, p_wilcoxon=w))
        ad = holm([r["p_ttest"] for r in rows])
        for r, a in zip(rows, ad): r["p_ttest_holm"] = a
        sig_rows += rows
S = pd.DataFrame(sig_rows); S.to_csv(f"{OUT}/significance.csv", index=False)
cnt = S.assign(win=(S.p_ttest_holm < 0.05) & (S.mean_diff > 0)).groupby(["dataset", "metric"]).win.sum().unstack()[[MLAB[m] for m in MET]]
md += ["\n## Significance: baselines (of 11) beaten by ReCoSpec-GAD, paired one-sided t-test, Holm-corrected p < 0.05\n", cnt.to_markdown(),
       "\nWilcoxon signed-rank p-values are also in significance.csv (with 5 seeds its smallest attainable one-sided p is 0.031).\n"]

# ---------- T3 Friedman + Nemenyi CD ----------
def cd_diagram(avg, cd, title, path):
    k = len(avg); order = avg.sort_values(); fig, ax = plt.subplots(figsize=(7.2, 2.6))
    lo, hi = 1, k; ax.set_xlim(lo - 0.5, hi + 0.5); ax.set_ylim(0, 1); ax.axis("off")
    ax.hlines(0.8, lo, hi, color=INK, lw=1)
    for r in range(lo, hi + 1): ax.vlines(r, 0.78, 0.82, color=INK, lw=1); ax.text(r, 0.86, str(r), ha="center", fontsize=7)
    half = (k + 1) // 2
    for i, (mname, r) in enumerate(order.items()):
        left = i < half; yy = 0.68 - 0.085 * (i if left else i - half); xx = lo - 0.4 if left else hi + 0.4
        col = PRO if mname == PROP else INK
        ax.plot([r, r, xx], [0.8, yy, yy], color=col, lw=0.8)
        ax.text(xx + (-0.05 if left else 0.05), yy, f"{mname} ({r:.2f})", ha="right" if left else "left", va="center", fontsize=7, color=col)
    ax.hlines(0.95, lo, lo + cd, color=INK, lw=2); ax.text(lo + cd / 2, 0.98, f"CD = {cd:.2f}", ha="center", fontsize=7)
    ax.set_title(title, fontsize=8, pad=16); fig.savefig(path + ".png", dpi=300, bbox_inches="tight"); fig.savefig(path + ".pdf", bbox_inches="tight"); plt.close(fig)

fr_rows = []
for m in MET:
    blocks = []
    for ds in DSS:
        d = R[ds][R[ds].model.isin(ALL)].pivot(index="seed", columns="model", values=f"test_{m}")[ALL]; blocks.append(d)
    M = pd.concat(blocks).values; N, k = M.shape
    ranks = np.vstack([stats.rankdata(-row) for row in M]); avg = pd.Series(ranks.mean(0), index=ALL)
    chi, p = stats.friedmanchisquare(*M.T)
    q = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2); cd = q * np.sqrt(k * (k + 1) / (6 * N))
    fr_rows.append(dict(metric=MLAB[m], N_blocks=N, k=k, chi2=chi, p=p, CD=cd, rank_ReCoSpec=avg[PROP], best_baseline=avg.drop(PROP).idxmin(), rank_best_baseline=avg.drop(PROP).min()))
    cd_diagram(avg, cd, f"Nemenyi test, {MLAB[m]} (Friedman p = {p:.1e}, N = {N})", f"{OUT}/fig/cd_{m}")
FR = pd.DataFrame(fr_rows); FR.to_csv(f"{OUT}/friedman_nemenyi.csv", index=False)
md += ["\n## Friedman test and Nemenyi critical difference (20 blocks = 4 data sets x 5 seeds, 12 methods)\n", FR.round(4).to_markdown(index=False), ""]

# ---------- loaders ----------
_D = {}
def split(ds, sd):
    if (ds, sd) not in _D: _D[(ds, sd)] = data.load(ds, sd)
    return _D[(ds, sd)]
def sc(ds, m, sd): return np.load(f"{SC}/{ds}/{m}_{sd}.npy").astype(np.float64)

# ---------- T4 ablation + T5 sensitivity ----------
from proposed import rankn
ab_rows, sens_rows = [], []
for ds in DSS:
    for sd in range(5):
        D = split(ds, sd); y = D["y"]
        comp = {"Stage-1 tree": sc(ds, f"{PROP}_tree0", sd), "Refined tree (stage 2)": sc(ds, f"{PROP}_tree_refined", sd),
                "Spectral GNN ensemble": sc(ds, f"{PROP}_gnn", sd), "Fusion = ReCoSpec-GAD": sc(ds, PROP, sd), "XGB-Graph (reference)": sc(ds, "XGB-Graph", sd)}
        for k, s in comp.items():
            ab_rows.append(dict(dataset=NAME[ds], seed=sd, variant=k, **{m: v for m, v in C.evaluate(s, D).items() if m.startswith("test_")}))
        g, t = comp["Spectral GNN ensemble"], rankn(comp["Refined tree (stage 2)"])
        for w in np.round(np.linspace(0, 1, 11), 1):
            s = w * g + (1 - w) * t
            sens_rows.append(dict(dataset=NAME[ds], seed=sd, w=w, test_AUPRC=average_precision_score(y[D["te"]], s[D["te"]]),
                                  test_AUROC=roc_auc_score(y[D["te"]], s[D["te"]]), val_AUPRC=average_precision_score(y[D["va"]], s[D["va"]])))
AB = pd.DataFrame(ab_rows); AB.to_csv(f"{OUT}/ablation_per_run.csv", index=False)
abm = AB.groupby(["dataset", "variant"])[[f"test_{m}" for m in MET]].mean().mul(100).round(2); abm.columns = [MLAB[m] for m in MET]
md += ["\n## Ablation (test, %, mean over 5 seeds)\n", abm.to_markdown(), ""]
SE = pd.DataFrame(sens_rows); SE.to_csv(f"{OUT}/sensitivity_w_per_run.csv", index=False)
sem = SE.groupby(["dataset", "w"])[["val_AUPRC", "test_AUPRC", "test_AUROC"]].mean().round(4)
md += ["\n## Sensitivity to the fusion weight w (w = 0.3 fixed a priori on development data; shown for transparency)\n", sem.unstack(0).to_markdown(), ""]
fig, axs = plt.subplots(1, 4, figsize=(7.2, 1.9))
for ax, ds in zip(axs, DSS):
    q = SE[SE.dataset == NAME[ds]].groupby("w")
    for col, c, lab in [("test_AUPRC", PRO, "test AUPRC"), ("val_AUPRC", OTH, "val AUPRC")]:
        ax.errorbar(q[col].mean().index, q[col].mean(), yerr=q[col].std(), color=c, lw=1.5, ms=3, marker="o", capsize=2, label=lab)
    ax.axvline(0.3, color=GRID, lw=1, ls="--"); ax.set_title(NAME[ds]); ax.set_xlabel("fusion weight w (GNN)"); ax.grid(color=GRID, lw=0.4)
axs[0].set_ylabel("AUPRC"); axs[0].legend(frameon=False, fontsize=6)
fig.tight_layout(); fig.savefig(f"{OUT}/fig/sensitivity_w.png", dpi=300); fig.savefig(f"{OUT}/fig/sensitivity_w.pdf"); plt.close(fig)

# ---------- T6 efficiency ----------
eff = []
for ds in DSS:
    D = C.prep(split(ds, 0)); fin = D["Xt"].shape[1]
    for m in ALL + ["XGB-Graph"]:
        t = R[ds][R[ds].model == m].time; npar = ""
        if m in B.REF or m in B.JOURNAL:
            cls = B.REF[m] if m in B.REF else B.JOURNAL[m][0]; npar = sum(p.numel() for p in cls(fin).parameters() if p.requires_grad)
        eff.append(dict(dataset=NAME[ds], model=m, time_mean_s=t.mean(), time_std_s=t.std(), trainable_params=npar))
EF = pd.DataFrame(eff); EF.to_csv(f"{OUT}/efficiency.csv", index=False)
md += ["\n## Efficiency (wall-clock seconds per run, 2-core CPU, mean over 5 seeds)\n",
       EF.pivot(index="model", columns="dataset", values="time_mean_s").round(1).to_markdown(), ""]

# ---------- F1 confusion matrices ----------
cm_rows = []
for ds in DSS:
    fig, axs = plt.subplots(3, 5, figsize=(7.2, 4.6)); [a.axis("off") for a in axs.flat]
    for ax, m in zip(axs.flat, ALL + ["XGB-Graph"]):
        ax.axis("on"); tot = np.zeros((2, 2), int)
        for sd in range(5):
            D = split(ds, sd); s = sc(ds, m, sd); thr = C.best_threshold(s, D["y"], D["va"])
            cm = confusion_matrix(D["y"][D["te"]], (s[D["te"]] >= thr).astype(int), labels=[0, 1]); tot += cm
            cm_rows.append(dict(dataset=NAME[ds], model=m, seed=sd, threshold=thr, TN=cm[0, 0], FP=cm[0, 1], FN=cm[1, 0], TP=cm[1, 1]))
        nrm = tot / tot.sum(1, keepdims=True)
        ax.imshow(nrm, cmap="Oranges" if m == PROP else "Greys", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2): ax.text(j, i, f"{tot[i, j]}\n{nrm[i, j]*100:.1f}%", ha="center", va="center", fontsize=5.5, color="white" if nrm[i, j] > 0.6 else INK)
        ax.set_xticks([0, 1], ["normal", "fraud"], fontsize=6); ax.set_yticks([0, 1], ["normal", "fraud"], fontsize=6)
        ax.set_title(m, fontsize=7, color=PRO if m == PROP else INK); ax.tick_params(length=0)
    fig.supxlabel("predicted", fontsize=7); fig.supylabel("true", fontsize=7)
    fig.suptitle(f"{NAME[ds]}: test confusion matrices (validation-selected threshold, summed over 5 seeds)", fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig/confusion_{ds}.png", dpi=300); fig.savefig(f"{OUT}/fig/confusion_{ds}.pdf"); plt.close(fig)
pd.DataFrame(cm_rows).to_csv(f"{OUT}/confusion_matrices_per_run.csv", index=False)

# ---------- F2 loss / boosting curves ----------
import xgboost as xgb
def xgb_curve(ds, sd):
    """re-fit XGB-Graph with identical (deterministic) settings to record its boosting curve; checks it reproduces the score."""
    D = C.prep(split(ds, sd)); X = D["X"]; A = D["A"].tocsr(); Am = C.row_norm(A); feats = [X]; H = X
    for _ in range(2):
        mean = Am @ H; mx = np.zeros_like(H)
        for i in range(A.shape[0]):
            nb = A.indices[A.indptr[i]:A.indptr[i + 1]]
            if len(nb): mx[i] = H[nb].max(0)
        feats += [mean, mx]; H = mean
    F_ = np.hstack(feats); y = D["y"]
    m = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.9, colsample_bytree=0.8, random_state=sd,
                          eval_metric=["logloss", "aucpr"], n_jobs=1, early_stopping_rounds=30)
    m.fit(F_[D["tr"]], y[D["tr"]], eval_set=[(F_[D["tr"]], y[D["tr"]]), (F_[D["va"]], y[D["va"]])], verbose=False)
    ev = m.evals_result(); diff = float(np.abs(m.predict_proba(F_)[:, 1] - sc(ds, "XGB-Graph", sd)).max())
    return pd.DataFrame(dict(round=range(len(ev["validation_0"]["logloss"])), train_loss=ev["validation_0"]["logloss"],
                             val_loss=ev["validation_1"]["logloss"], val_auprc=ev["validation_1"]["aucpr"])), m.best_iteration, diff
xchk = []
for ds in DSS:
    for sd in range(5):
        cu, bi, diff = xgb_curve(ds, sd); cu.to_csv(f"{LG}/{ds}/XGB-Graph_seed{sd}.csv", index=False)
        xchk.append(dict(dataset=NAME[ds], seed=sd, best_iteration=bi, max_abs_score_diff_vs_reported=diff))
pd.DataFrame(xchk).to_csv(f"{OUT}/xgb_curve_reproduction_check.csv", index=False)

for ds in DSS:
    panels = BASE + [f"{PROP} (GNN)", f"{PROP} (tree)", "XGB-Graph"]
    fig, axs = plt.subplots(4, 4, figsize=(7.2, 6.6)); [a.axis("off") for a in axs.flat]
    for ax, m in zip(axs.flat, panels):
        ax.axis("on")
        for sd in range(5):
            if m == f"{PROP} (tree)":
                L = pd.read_csv(f"{LG}/{ds}/{PROP}_tree_seed{sd}.csv"); L = L[L.fold == 0]
                for st, ls in [(L.stage_seed.min(), "-"), (L.stage_seed.max(), "--")]:
                    q = L[L.stage_seed == st]; ax.plot(q["round"], q.inner_aucpr, color=PRO, lw=0.6, ls=ls, alpha=0.8)
                ax.set_ylabel("inner AUPRC", fontsize=6); continue
            f = f"{LG}/{ds}/{PROP}_GNN_seed{sd}_init0.csv" if m == f"{PROP} (GNN)" else f"{LG}/{ds}/{m}_seed{sd}.csv"
            L = pd.read_csv(f); xcol = "round" if m == "XGB-Graph" else "epoch"
            ax.plot(L[xcol], L.train_loss, color=PRO if PROP in m else INK, lw=0.6, alpha=0.8, label="train" if sd == 0 else None)
            ax.plot(L[xcol], L.val_loss, color=OTH, lw=0.6, ls="--", alpha=0.8, label="validation" if sd == 0 else None)
            if "selected" in L and L.selected.any(): ax.axvline(L[xcol][L.selected == 1].iloc[-1], color=GRID, lw=0.5)
        ax.set_title(m, fontsize=7, color=PRO if PROP in m else INK); ax.grid(color=GRID, lw=0.3); ax.tick_params(labelsize=6)
    axs.flat[0].legend(frameon=False, fontsize=6)
    fig.suptitle(f"{NAME[ds]}: training (solid) and validation (dashed) loss per epoch, 5 seeds; tree panels: boosting rounds", fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig/loss_curves_{ds}.png", dpi=300); fig.savefig(f"{OUT}/fig/loss_curves_{ds}.pdf"); plt.close(fig)

open(f"{OUT}/TABLES.md", "w").write("\n".join(md)); print("\n".join(md))
