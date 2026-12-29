"""Final manuscript figures, drawn at the printed width (6.27 in) so that no scaling is needed.
Outputs per figure: vector PDF, SVG (text kept as text, Times New Roman requested) and 600-dpi PNG.
All numbers are read from the audited result files."""
import os, re, glob, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.ticker
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
OUT = os.environ.get("FIG_DIR", "paper/manuscript_figures_regenerated"); R = os.environ.get("PROJECT_DIR", "."); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "Liberation Serif", "mathtext.fontset": "stix", "font.size": 7.5, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False,
    "svg.fonttype": "none", "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.labelsize": 7.5, "axes.titlesize": 8.5})
PW = 6.27  # printed text width (A4, 1-inch margins)
DSS = [("elliptic_t", "Elliptic"), ("reddit", "Reddit"), ("tolokers", "Tolokers"), ("questions", "Questions")]
BASE = ["MLP", "GCN", "GraphSAGE", "GAT", "CAGNN", "DHGR", "NFGNN", "SCSE-GFD", "FD-GNN", "NLGNN", "SNGNN"]; PROP = "ReCoSpec-GAD"; ALL = BASE + [PROP]
BLUE, BLUE_L, GREEN, GREEN_L, ORANGE, ORANGE_L, GREY, GREY_L, RED, GOLD, GOLD_L = "#2F5597", "#DEEBF7", "#38761D", "#E2F0D9", "#C55A11", "#FBE5D6", "#595959", "#F2F2F2", "#C00000", "#7F6000", "#FFF2CC"

def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(f"{OUT}/{name}.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(f"{OUT}/{name}.svg", bbox_inches="tight", pad_inches=0.02)
    s = open(f"{OUT}/{name}.svg").read()   # ask the viewer for Times New Roman (metric-identical to Liberation Serif)
    s = s.replace("'Liberation Serif'", "'Times New Roman', 'Liberation Serif', serif").replace('"Liberation Serif"', "'Times New Roman', 'Liberation Serif', serif")
    open(f"{OUT}/{name}.svg", "w").write(s); plt.close(fig)

def wbox(ax, x, y, w, h, title, lines, head, fill, fs=6.6, tfs=7.0, step=0.15, align="left"):
    ax.add_patch(FancyBboxPatch((x + 0.025, y - 0.025), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc="#C8C8C8", ec="none", zorder=1))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=fill, ec=head, lw=0.8, zorder=2))
    th = 0.15 + 0.125 * title.count("\n")
    ax.add_patch(FancyBboxPatch((x, y + h - th - 0.06), w, th + 0.06, boxstyle="round,pad=0,rounding_size=0.05", fc=head, ec=head, lw=0.8, zorder=3))
    ax.add_patch(Rectangle((x + 0.004, y + h - th - 0.06), w - 0.008, 0.05, fc=head, ec="none", zorder=3))
    ax.text(x + w / 2, y + h - th / 2 - 0.03, title, ha="center", va="center", color="white", fontsize=tfs, weight="bold", zorder=4, linespacing=1.05)
    ty = y + h - th - 0.115
    for ln in lines:
        ax.text(x + (w / 2 if align == "center" else 0.055), ty, ln, ha="center" if align == "center" else "left", va="top", fontsize=fs, zorder=4)
        ty -= step
def arr(ax, p, q, c="#404040", lw=1.0, ls="-", rad=0.0, ms=8):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=c, linestyle=ls, connectionstyle=f"arc3,rad={rad}", zorder=6, shrinkA=0, shrinkB=0))
def lane(ax, x, y, w, h, label, c, fill):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc=fill, ec=c, lw=0.7, ls=(0, (4, 2)), zorder=0))
    ax.text(x + w - 0.08, y + h - 0.045, label, ha="right", va="top", fontsize=7.4, weight="bold", color=c, zorder=1)

# ============================ Fig. 1: architecture ============================
W, H = PW, 4.85
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
# input strip
ax.add_patch(FancyBboxPatch((0.045, 4.195), 6.17, 0.6, boxstyle="round,pad=0,rounding_size=0.05", fc="#C8C8C8", ec="none"))
ax.add_patch(FancyBboxPatch((0.02, 4.22), 6.17, 0.6, boxstyle="round,pad=0,rounding_size=0.05", fc=GREY_L, ec=GREY, lw=0.8))
ax.add_patch(FancyBboxPatch((0.02, 4.22), 0.62, 0.6, boxstyle="round,pad=0,rounding_size=0.05", fc=GREY, ec=GREY, lw=0.8))
ax.text(0.33, 4.52, "Input", color="white", weight="bold", fontsize=7.4, ha="center", va="center")
ax.text(0.75, 4.63, r"Attributed graph $G=(V,E,\mathbf{X})$;  labels of the training nodes $V_{\rm tr}$ only", fontsize=6.8, va="center")
ax.text(0.75, 4.41, r"Disjoint $V_{\rm tr}$ / $V_{\rm va}$ / $V_{\rm te}$;  GNN inputs standardised with training-set statistics", fontsize=6.8, va="center")
gx, gy = 5.6, 4.52
P = [(gx - 0.3, gy - 0.05), (gx - 0.1, gy + 0.15), (gx + 0.12, gy - 0.02), (gx + 0.36, gy + 0.12), (gx + 0.0, gy - 0.18), (gx + 0.38, gy - 0.15)]
for a_, b_ in [(0, 1), (1, 2), (2, 3), (0, 4), (4, 2), (1, 4), (2, 5)]: ax.plot([P[a_][0], P[b_][0]], [P[a_][1], P[b_][1]], color="#7F7F7F", lw=0.6, zorder=4)
for i, (px, py) in enumerate(P): ax.add_patch(Circle((px, py), 0.04, fc=RED if i == 2 else "white", ec="#404040", lw=0.6, zorder=5))
# lane A: tree branch
lane(ax, 0.14, 2.6, 5.98, 1.57, "(a) Tree branch: leakage-free score-context refinement", BLUE, "#F7FAFD")
bw, bh, by = 1.415, 1.31, 2.66; xs = [0.21 + i * (bw + 0.09) for i in range(4)]
wbox(ax, xs[0], by, bw, bh, "Neighbourhood\nfeatures F", [r"• own features $\mathbf{x}_i$", r"• 1-hop mean $\bar{\mathbf{A}}\mathbf{X}$ and maximum", r"• 2-hop mean $\bar{\mathbf{A}}^{2}\mathbf{X}$ and maximum", "• computed without labels", "  (Eq. 1)"], BLUE, BLUE_L)
wbox(ax, xs[1], by, bw, bh, "Stage 1\nout-of-fold XGBoost", ["• 5 stratified folds of V_tr".replace("V_tr", r"$V_{\rm tr}$"), "• each node scored by a", "  model blind to its label", "• inner 15% early stopping", "  (AUPRC, 100 rounds)", "• ≤ 2000 trees, depth 6"], BLUE, BLUE_L)
wbox(ax, xs[2], by, bw, bh, r"Score context" + "\n" + r"$\mathbf{c}(s^{(1)})$", ["summary of neighbours'", "stage-1 scores:", "• 1-hop and 2-hop mean", "• maximum", "• sum and log(1 + sum)", "  (Eq. 3)"], BLUE, BLUE_L)
wbox(ax, xs[3], by, bw, bh, "Stage 2\nout-of-fold XGBoost", [r"• input $[\mathbf{F},\ \mathbf{c}(s^{(1)})]$", "• new fold split (seed + 1)", "• same early stopping", "• validation labels", "  never used", r"• output: score $s_T$"], BLUE, BLUE_L)
for i in range(3): arr(ax, (xs[i] + bw, by + 0.55), (xs[i + 1], by + 0.55))
ax.text(xs[1] + bw + 0.045, by + bh + 0.04, r"$s^{(1)}$", fontsize=7, ha="center")
# lane B: GNN branch
lane(ax, 0.14, 1.0, 5.98, 1.55, "(b) Multi-band spectral gated GNN (five initialisations)", GREEN, "#F8FBF6")
bw2, bh2, by2 = 1.12, 1.29, 1.06; xs2 = [0.21 + i * (bw2 + 0.08) for i in range(5)]
F2 = 6.2
wbox(ax, xs2[0], by2, bw2, bh2, "Leak-free\nlabel context", ["Y: fraud / legit /", "unlabelled (training)", r"$\mathbf{L}^{(1)}=\bar{\mathbf{A}}\mathbf{Y}$", r"$\mathbf{L}^{(2)}=\bar{\mathbf{A}}\mathbf{L}^{(1)}-{\rm diag}(\rho)\mathbf{Y}$", r"no $i\to j\to i$ walks (Eq. 5)"], GREEN, GREEN_L, fs=F2)
wbox(ax, xs2[1], by2, bw2, bh2, "Input\nembedding", [r"$\tilde{\mathbf{x}}=[{\rm std}(\mathbf{X}),\,{\rm std}(\mathbf{L})]$", r"$\mathbf{h}={\rm ReLU}({\rm MLP}(\tilde{\mathbf{x}}))$", "hidden size 64"], GREEN, GREEN_L, fs=F2)
wbox(ax, xs2[2], by2, bw2, bh2, "Six spectral\nbands", [r"ego: $\mathbf{h}$", r"low-pass: $\hat{\mathbf{A}}\mathbf{h}$, $\hat{\mathbf{A}}^{2}\mathbf{h}$", r"high-pass: $(\mathbf{I}-\hat{\mathbf{A}})\mathbf{h}$,", r"      $(\mathbf{I}-\hat{\mathbf{A}})^{2}\mathbf{h}$", r"ego-diff.: $\mathbf{h}-\bar{\mathbf{A}}\mathbf{h}$", "Linear + ReLU per band"], GREEN, GREEN_L, fs=F2)
wbox(ax, xs2[3], by2, bw2, bh2, "Node-wise\nsoftmax gate", [r"$\alpha_i={\rm softmax}(\mathbf{W}_g\,\mathbf{u}_i)$", r"$\mathbf{u}_i$: the six band outputs", r"$\mathbf{z}_i=\Sigma_b\,\alpha_{ib}\,\mathbf{h}_i^{(b)}$", "dropout 0.2", "MLP → class logits"], GREEN, GREEN_L, fs=F2)
wbox(ax, xs2[4], by2, bw2, bh2, "Training and\nensemble", ["weighted cross-entropy", r"+ ranking loss ($\lambda=1$)", "best validation-AUPRC", "checkpoint; 5 inits,", "rank-averaged", r"→ score $s_G$"], GREEN, GREEN_L, fs=F2)
for i in range(4): arr(ax, (xs2[i] + bw2, by2 + 0.55), (xs2[i + 1], by2 + 0.55))
# input arrows
arr(ax, (1.2, 4.22), (1.2, by + bh))
ax.plot([0.08, 0.08], [4.22, by2 + 0.55], color="#404040", lw=1.0, zorder=6); arr(ax, (0.08, by2 + 0.55), (xs2[0], by2 + 0.55))
# bottom row
wbox(ax, 0.02, 0.03, 2.2, 0.9, "Leakage controls", ["(1) out-of-fold scores for every training node", "(2) self-returning walks removed from L", r"(3) checkpoints, thresholds and $w$: validation only", "(4) test labels used only for evaluation"], GOLD, GOLD_L, fs=6.3, step=0.14)
wbox(ax, 2.45, 0.03, 1.72, 0.9, "Decision", [r"threshold chosen on $V_{\rm va}$", "(macro-F1; G-mean* variant)", r"→ fraud scores and labels", r"   for the test nodes $V_{\rm te}$"], ORANGE, ORANGE_L, fs=6.5, step=0.145)
wbox(ax, 4.4, 0.03, 1.72, 0.9, "Rank fusion (Eq. 9)", [r"$r(\cdot)$ = rank / $n$", r"$s=0.3\,s_G+0.7\,r(s_T)$", r"($s_G$: mean of GNN ranks)", "weight fixed in advance"], ORANGE, ORANGE_L, fs=6.5, step=0.145)
arr(ax, (4.4, 0.42), (4.17, 0.42))
ax.plot([xs[3] + bw, 6.2, 6.2], [by + 0.55, by + 0.55, 0.55], color="#404040", lw=1.0, zorder=6); arr(ax, (6.2, 0.55), (6.12, 0.55))
ax.text(6.235, 1.8, r"$s_T$", fontsize=7.2, rotation=0, ha="left", va="center")
arr(ax, (xs2[4] + bw2 / 2, by2), (xs2[4] + bw2 / 2, 0.93)); ax.text(xs2[4] + bw2 / 2 - 0.05, 0.98, r"$s_G$", fontsize=7.2, va="center", ha="right")
save(fig, "fig1_architecture")

# ============================ Fig. 2: leakage controls ============================
W, H = PW, 2.5
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
ax.text(0.03, 2.47, "(a) Out-of-fold scoring of training nodes", fontsize=8.3, weight="bold", va="top")
ax.add_patch(Rectangle((0.05, 2.12), 0.16, 0.11, fc="#BDD7EE", ec=BLUE, lw=0.5)); ax.text(0.25, 2.175, "folds used for fitting", fontsize=6.6, va="center")
ax.add_patch(Rectangle((1.45, 2.12), 0.16, 0.11, fc="#F4B183", ec=ORANGE, lw=0.5)); ax.text(1.65, 2.175, "fold being scored", fontsize=6.6, va="center")
for k in range(5):
    y = 1.72 - k * 0.33
    for f in range(5):
        c, e = ("#F4B183", ORANGE) if f == k else ("#BDD7EE", BLUE)
        ax.add_patch(FancyBboxPatch((0.05 + f * 0.31, y), 0.26, 0.24, boxstyle="round,pad=0,rounding_size=0.035", fc=c, ec=e, lw=0.6))
        ax.text(0.18 + f * 0.31, y + 0.12, f"F{f+1}", ha="center", va="center", fontsize=6.4)
    ax.text(1.65, y + 0.12, f"model {k+1} → scores of fold F{k+1}", fontsize=6.8, va="center")
ax.text(0.05, 0.08, "Inside every model, 15% of its fitting nodes are held out for early stopping.", fontsize=6.6, style="italic")
for k in range(5): ax.plot([3.05, 3.12], [1.84 - k * 0.33] * 2, color="#7F7F7F", lw=0.6)
ax.plot([3.12, 3.12], [1.84 - 4 * 0.33, 1.84], color="#7F7F7F", lw=0.6); arr(ax, (3.12, 1.18), (3.2, 1.18), c="#7F7F7F", lw=0.7, ms=6)
wbox(ax, 3.22, 1.3, 1.08, 0.78, "Validation / test", ["mean of the five", "models; validation", "labels not used"], GREY, GREY_L, fs=6.6, step=0.15, align="center")
wbox(ax, 3.22, 0.36, 1.08, 0.8, "Result", ["every training score", "comes from a model", "blind to its label"], ORANGE, ORANGE_L, fs=6.6, step=0.15, align="center")
ax.plot([4.42, 4.42], [0.1, 2.42], color="#A6A6A6", lw=0.6, ls=(0, (3, 2)))
ax.text(4.5, 2.47, "(b) Two-hop label context", fontsize=8.3, weight="bold", va="top")
Pn = {"i": (4.78, 1.15), "j1": (5.38, 1.62), "j2": (5.38, 0.62), "k1": (6.05, 1.85), "k2": (6.05, 1.35), "k3": (6.05, 0.42)}
for u, v in [("i", "j1"), ("i", "j2"), ("j1", "k1"), ("j1", "k2"), ("j2", "k3")]: ax.plot([Pn[u][0], Pn[v][0]], [Pn[u][1], Pn[v][1]], color="#7F7F7F", lw=0.9, zorder=1)
lab = {"i": "$i$", "j1": "$j_1$", "j2": "$j_2$", "k1": "$k_1$", "k2": "$k_2$", "k3": "$k_3$"}
for n, (x, y) in Pn.items():
    fc, ec = (RED, "#7F0000") if n == "i" else (("#BDD7EE", BLUE) if n[0] == "j" else ("#C5E0B4", GREEN))
    ax.add_patch(Circle((x + 0.02, y - 0.02), 0.12, fc="#C8C8C8", ec="none", zorder=2)); ax.add_patch(Circle((x, y), 0.12, fc=fc, ec=ec, lw=0.8, zorder=3))
    ax.text(x, y, lab[n], ha="center", va="center", fontsize=8.5, color="white" if n == "i" else "black", zorder=4)
ax.add_patch(FancyArrowPatch((4.86, 1.3), (5.25, 1.63), connectionstyle="arc3,rad=-0.45", arrowstyle="-|>", mutation_scale=8, color=RED, lw=0.9, ls=(0, (3, 2)), zorder=5))
ax.add_patch(FancyArrowPatch((5.27, 1.49), (4.92, 1.1), connectionstyle="arc3,rad=-0.45", arrowstyle="-|>", mutation_scale=8, color=RED, lw=0.9, ls=(0, (3, 2)), zorder=5))
ax.text(4.5, 2.22, r"Removed: $i\to j\to i$ would copy $y_i$", fontsize=6.8, color=RED, va="top"); ax.text(4.5, 2.07, r"into node $i$'s own feature", fontsize=6.8, color=RED, va="top")
ax.text(4.5, 0.08, r"Kept: $i\to j\to k$ with $k\neq i$", fontsize=6.8, color=GREEN)
save(fig, "fig2_leakage_free_training")

# ============================ Fig. 3: statistical comparison ============================
FR = pd.read_csv(f"{R}/paper/friedman_nemenyi.csv"); SG = pd.read_csv(f"{R}/paper/significance.csv")
NAVY, NAVY_D, GREYB = "#2F5597", "#1F3864", "#A6A6A6"
def avg_ranks(metric):
    M = pd.concat([pd.read_csv(f"{R}/results/v3_final_{ds}.csv").pipe(lambda d: d[d.model.isin(ALL)].pivot(index="seed", columns="model", values=f"test_{metric}")[ALL]) for ds, _ in DSS]).values
    return pd.Series(np.vstack([stats.rankdata(-r) for r in M]).mean(0), index=ALL)
fig = plt.figure(figsize=(PW, 5.6)); gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.08], hspace=0.6, wspace=0.55)
for k, lab in enumerate(["AUROC", "AUPRC"]):
    ax = fig.add_subplot(gs[0, k]); r = avg_ranks(lab).sort_values(ascending=False); cd = float(FR[FR.metric == lab].CD.iloc[0]); p = float(FR[FR.metric == lab].p.iloc[0])
    best = r.min()
    ax.axvspan(0, best + cd, color="#EDEDED", lw=0, zorder=0)
    ax.axvline(best + cd, color="#404040", lw=0.9, ls=(0, (4, 2)), zorder=1)
    ax.grid(axis="x", color="#D9D9D9", lw=0.5, zorder=0); ax.set_axisbelow(True)
    ax.barh(range(len(r)), r.values, color=[NAVY if n == PROP else GREYB for n in r.index], height=0.64, edgecolor="white", lw=0.5, zorder=2)
    for i, (n, v) in enumerate(r.items()):
        ax.text(v + 0.18, i, f"{v:.2f}", va="center", fontsize=6.8, color=NAVY_D if n == PROP else "#262626", weight="bold" if n == PROP else "normal", zorder=4,
                bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.9))
    ax.set_yticks(range(len(r)), r.index, fontsize=7.2); ax.set_xlim(0, 12.6); ax.set_xticks([0, 2, 4, 6, 8, 10, 12]); ax.tick_params(axis="y", length=0)
    [t.set_fontweight("bold") or t.set_color(NAVY_D) for t in ax.get_yticklabels() if t.get_text() == PROP]
    a_, e_ = f"{p:.1e}".split("e-")
    ax.set_xlabel("Average Friedman rank (lower is better)\n" + rf"Friedman test: $p$ = {a_}$\times10^{{-{int(e_)}}}$", fontsize=7.2)
    ax.set_title(f"({'ab'[k]}) {lab}", fontweight="bold", loc="left")
    ax.text(best + cd + 0.2, 11.62, f"CD = {cd:.2f}", fontsize=6.6, color="#404040", va="center")
    ax.text(0.15, -0.95, "within CD of best", fontsize=6.0, color="#595959", va="center", style="italic")
    ax.set_ylim(-1.4, len(r) - 0.4)
ax = fig.add_subplot(gs[1, :])
cols = [(d, m) for _, d in DSS for m in ["AUROC", "AUPRC"]]
Pm = np.array([[float(SG[(SG.dataset == d) & (SG.metric == m) & (SG.baseline == b)].p_ttest_holm.iloc[0]) for d, m in cols] for b in BASE])
cmap = LinearSegmentedColormap.from_list("sig", ["#F3F7FB", "#BDD7EE", "#6F9FD8", "#2F5597", "#1F3864"])
Z = np.clip(-np.log10(Pm), 0, 5); Zm = np.where(Pm < 0.05, Z, np.nan)
ax.imshow(np.zeros_like(Z), cmap=LinearSegmentedColormap.from_list("w", ["white", "white"]), aspect="auto")
im = ax.imshow(Zm, cmap=cmap, vmin=1.3, vmax=5, aspect="auto")
for i in range(len(BASE)):
    for j in range(len(cols)):
        pv = Pm[i, j]
        if pv >= 0.05:
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc="#F2F2F2", ec="#BFBFBF", hatch="////", lw=0, zorder=2))
            ax.text(j, i, "n.s.", ha="center", va="center", fontsize=6.8, color="#404040", zorder=3, bbox=dict(boxstyle="round,pad=0.1", fc="#F2F2F2", ec="none"))
            continue
        txt = "< 0.001" if pv < 0.001 else f"{pv:.3f}"
        ax.text(j, i, txt, ha="center", va="center", fontsize=6.8, color="white" if Z[i, j] > 2.9 else "#1F2A3A", zorder=3)
ax.set_yticks(range(len(BASE)), BASE, fontsize=7.2); ax.set_xticks(range(len(cols)), ["AUROC", "AUPRC"] * 4, fontsize=6.9)
for j, (_, d) in enumerate(DSS): ax.text(2 * j + 0.5, -0.82, d, ha="center", fontsize=7.6, weight="bold", color="#262626")
ax.set_xticks(np.arange(-0.5, len(cols)), minor=True); ax.set_yticks(np.arange(-0.5, len(BASE)), minor=True)
ax.grid(which="minor", color="white", lw=1.0); ax.tick_params(which="both", length=0)
for j in range(1, 4): ax.axvline(2 * j - 0.5, color="#7F7F7F", lw=0.8, zorder=4)
for s_ in ax.spines.values(): s_.set_visible(True); s_.set_color("#7F7F7F"); s_.set_linewidth(0.6)
ax.set_title("(c) Holm-adjusted p-values: ReCoSpec-GAD better than each baseline (one-sided paired t-test)", fontweight="bold", loc="left", pad=17)
ax.set_xlabel("Hatched cells: not significant (n.s., p ≥ 0.05)", fontsize=7)
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015); cb.set_label(r"$-\log_{10}p$", fontsize=7); cb.ax.tick_params(labelsize=6.5); cb.outline.set_linewidth(0.4)
cb.set_ticks([1.3, 2, 3, 4, 5]); cb.set_ticklabels(["1.3", "2", "3", "4", "≥ 5"])
save(fig, "fig3_cd_diagrams")

# ============================ Fig. 4: ablation ============================
AB = pd.read_csv(f"{R}/paper/ablation_per_run.csv")
V = [("XGB-Graph (reference)", "XGB-Graph", "#7F7F7F", "D"), ("Stage-1 tree", "Stage-1 tree", "#5B9BD5", "s"), ("Refined tree (stage 2)", "Refined tree", BLUE, "s"),
     ("Spectral GNN ensemble", "Spectral GNN", GREEN, "^"), ("Fusion = ReCoSpec-GAD", "ReCoSpec-GAD", ORANGE, "o")]
fig, axs = plt.subplots(2, 4, figsize=(PW, 3.7), gridspec_kw={"wspace": 0.14, "hspace": 0.66})
for r_, (mcol, mlab) in enumerate([("test_AUROC", "AUROC (%)"), ("test_AUPRC", "AUPRC (%)")]):
    for j, (ds, nm) in enumerate(DSS):
        ax = axs[r_, j]; vals = []
        for i, (key, lab, c, mk) in enumerate(V):
            x = AB[(AB.variant == key) & (AB.dataset == nm)][mcol] * 100; mu, sd = x.mean(), x.std(); vals += [mu - sd, mu + sd]; yy = len(V) - 1 - i
            ax.errorbar(mu, yy, xerr=sd, fmt=mk, color=c, ms=5, mec="white", mew=0.5, elinewidth=0.9, capsize=2, zorder=3)
            ax.text(mu, yy + 0.3, f"{mu:.2f}", ha="center", va="bottom", fontsize=6.4, color=c, weight="bold" if key.startswith("Fusion") else "normal")
        lo, hi = min(vals), max(vals); pad = (hi - lo) * 0.2 + 0.3; ax.set_xlim(lo - pad, hi + pad); ax.set_ylim(-0.6, len(V) - 0.15)
        ax.set_yticks(range(len(V)), [v[1] for v in V][::-1] if j == 0 else [""] * len(V), fontsize=7.2)
        ax.tick_params(axis="x", labelsize=6.5, length=2); ax.tick_params(axis="y", length=0); ax.grid(axis="both", color="#EBEBEB", lw=0.5); ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        if r_ == 0: ax.set_title(nm, fontweight="bold")
        ax.set_xlabel(mlab, fontsize=7.2)
save(fig, "fig7_ablation")

# ============================ Fig. 5: fusion weight ============================
S = pd.read_csv(f"{R}/paper/sensitivity_w_per_run.csv")
fig, axs = plt.subplots(1, 4, figsize=(PW, 2.45))
for ax, (ds, nm) in zip(axs, DSS):
    q = S[S.dataset == nm]
    for sd, g in q.groupby("seed"): g = g.sort_values("w"); ax.plot(g.w, g.test_AUPRC, color="#E8A87C", lw=0.6, zorder=1)
    mt = q.groupby("w").test_AUPRC.mean(); mv = q.groupby("w").val_AUPRC.mean()
    ax.plot(mt.index, mt.values, color=ORANGE, lw=1.5, marker="o", ms=3, zorder=3, label="test (mean)")
    ax.plot(mv.index, mv.values, color=BLUE, lw=1.1, ls=(0, (4, 2)), marker="s", ms=2.4, zorder=2, label="validation (mean)")
    ax.axvline(0.3, color="#7F7F7F", lw=0.7, ls=":"); v = mt.iloc[(np.abs(mt.index - 0.3)).argmin()]
    yl = ax.get_ylim(); ax.text(0.33, yl[0] + 0.06 * (yl[1] - yl[0]), f"{v:.4f}", fontsize=6.6, color=ORANGE, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"))
    ax.set_title(nm, fontweight="bold"); ax.set_xlabel("GNN weight $w$", fontsize=7.2); ax.tick_params(labelsize=6.6)
    ax.grid(color="#E8E8E8", lw=0.5); ax.set_axisbelow(True); ax.set_xticks([0, 0.5, 1.0]); ax.set_xticklabels(["0", "0.5", "1"])
axs[0].set_ylabel("AUPRC", fontsize=7.5)
h, l = axs[0].get_legend_handles_labels(); h.append(plt.Line2D([], [], color="#E8A87C", lw=0.6)); l.append("test (each seed)")
fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.06)); fig.tight_layout(w_pad=0.5, rect=(0, 0.06, 1, 1)); save(fig, "fig6_sensitivity")

# ============================ Fig. 6: confusion matrices ============================
cm = pd.read_csv(f"{R}/paper/confusion_matrices_per_run.csv")
cmc = LinearSegmentedColormap.from_list("cm", ["#F4F8FC", "#BBD4EA", "#6A9FCF", "#3A73AD"])
fig, axs = plt.subplots(2, 4, figsize=(PW, 3.55), gridspec_kw={"wspace": 0.08, "hspace": 0.45})
for j, (ds, nm) in enumerate(DSS):
    for i, m in enumerate([PROP, "CAGNN"]):
        g = cm[(cm.dataset == nm) & (cm.model == m)][["TN", "FP", "FN", "TP"]].sum(); M = np.array([[g.TN, g.FP], [g.FN, g.TP]]); Rr = M / M.sum(1, keepdims=True)
        ax = axs[i, j]; ax.imshow(Rr, cmap=cmc, vmin=0, vmax=1)
        for a in range(2):
            for b in range(2):
                c = "white" if Rr[a, b] > 0.62 else "#14283C"
                ax.text(b, a - 0.11, f"{Rr[a, b]*100:.1f}%", ha="center", va="center", fontsize=8.6, weight="bold", color=c)
                ax.text(b, a + 0.22, f"n = {M[a, b]:,}", ha="center", va="center", fontsize=6.6, color=c)
        ax.set_xticks([0, 1], ["Normal", "Fraud"], fontsize=7); ax.set_yticks([0, 1], ["Normal", "Fraud"] if j == 0 else ["", ""], fontsize=7)
        ax.set_xticks([0.5], minor=True); ax.set_yticks([0.5], minor=True); ax.grid(which="minor", color="white", lw=2.5); ax.tick_params(which="both", length=0)
        [s_.set_visible(False) for s_ in ax.spines.values()]
        if i == 0: ax.set_title(nm, fontweight="bold")
        if j == 0: ax.set_ylabel(f"{m}\nTrue class", fontsize=7.4, weight="bold" if m == PROP else "normal")
        ax.set_xlabel("Predicted class", fontsize=7)
save(fig, "fig4_confusion_matrices")

# ============================ Fig. 7: training dynamics ============================
fig, axs = plt.subplots(3, 4, figsize=(PW, 4.75))
for j, (ds, nm) in enumerate(DSS):
    tr, va, ap, sel = [], [], [], []
    for sd in range(5):
        for k in range(5):
            L = pd.read_csv(f"{R}/logs_v3/{ds}/ReCoSpec-GAD_GNN_seed{sd}_init{k}.csv")
            tr.append(L.train_loss.values[:100]); va.append(L.val_loss.values[:100]); ap.append(L.val_auprc.values[:100]); sel.append(int(L.loc[L.val_auprc.idxmax(), "epoch"]))
    n = min(map(len, tr)); e = np.arange(n); T, Vv, A = (np.array([t[:n] for t in X]) for X in (tr, va, ap)); med = np.median(sel)
    ax = axs[0, j]
    for M_, c, lab, ls in [(T, GREEN, "training loss", "-"), (Vv, ORANGE, "validation loss", "--")]:
        ax.plot(e, M_.mean(0), color=c, lw=1.2, ls=ls, label=lab); ax.fill_between(e, np.percentile(M_, 10, 0), np.percentile(M_, 90, 0), color=c, alpha=0.18, lw=0)
    ax.set_title(nm, fontweight="bold")
    ax = axs[1, j]; ax.plot(e, A.mean(0), color=BLUE, lw=1.2); ax.fill_between(e, np.percentile(A, 10, 0), np.percentile(A, 90, 0), color=BLUE, alpha=0.18, lw=0)
    for r_ in (0, 1):
        axs[r_, j].axvspan(min(sel), max(sel), color="#7F7F7F", alpha=0.12, lw=0); axs[r_, j].axvline(med, color="#333", lw=0.8, ls=":")
        axs[r_, j].set_xlabel("epoch", fontsize=7); axs[r_, j].tick_params(labelsize=6.5); axs[r_, j].set_xticks([0, 50, 100])
    yl = axs[1, j].get_ylim(); axs[1, j].text(med + 3, yl[0] + 0.06 * (yl[1] - yl[0]), f"median\nselected\nepoch {med:.0f}", fontsize=6.2)
    ax = axs[2, j]
    for sd in range(5):
        Tl = pd.read_csv(f"{R}/logs_v3/{ds}/ReCoSpec-GAD_tree_seed{sd}.csv")
        for st, c in zip(sorted(Tl.stage_seed.unique()), [BLUE, RED]):
            q = Tl[(Tl.stage_seed == st) & (Tl.fold == 0)]; ax.plot(q["round"], q.inner_aucpr, color=c, lw=0.7, alpha=0.8, label=("stage 1" if st == min(Tl.stage_seed) else "stage 2") if sd == 0 else None)
    ax.set_xlabel("boosting round", fontsize=7); ax.tick_params(labelsize=6.5); ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
axs[0, 0].set_ylabel("GNN loss", fontsize=7.4); axs[1, 0].set_ylabel("validation AUPRC", fontsize=7.4); axs[2, 0].set_ylabel("inner AUPRC (tree)", fontsize=7.4)
axs[0, 0].legend(fontsize=6.4, loc="upper right"); axs[2, 0].legend(fontsize=6.4, loc="lower right")
fig.tight_layout(h_pad=0.6, w_pad=0.4); save(fig, "fig5_training_dynamics")

# ============================ Fig. 8: training loss of all methods ============================
PAL = ["#7F7F7F", "#56B4E9", "#0072B2", "#003F5C", "#009E73", "#66C2A5", "#CC79A7", "#8C564B", "#E69F00", "#D4B000", "#9C9C2B", "#D55E00"]
fig, axs = plt.subplots(1, 4, figsize=(PW, 2.7))
for ax, (ds, nm) in zip(axs, DSS):
    for m, c in zip(ALL, PAL):
        fs = sorted(glob.glob(f"{R}/logs_v3/{ds}/{m}_GNN_seed*_init*.csv" if m == PROP else f"{R}/logs_v3/{ds}/{m}_seed[0-9].csv"))
        C = [pd.read_csv(f).train_loss.values for f in fs]; n = min(map(len, C)); y = np.array([x[:n] for x in C]).mean(0)
        ax.plot(np.arange(n), y, color=c, lw=1.5 if m == PROP else 0.85, label=m + (" (GNN)" if m == PROP else ""), zorder=3 if m == PROP else 2)
    ax.set_yscale("log"); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_title(nm, fontweight="bold"); ax.set_xlabel("epoch", fontsize=7)
    ax.tick_params(labelsize=6.5, which="both"); ax.grid(color="#EDEDED", lw=0.5, which="major"); ax.set_axisbelow(True)
axs[0].set_ylabel("training loss (log scale)", fontsize=7.4)
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=6, fontsize=6.6, bbox_to_anchor=(0.5, -0.01), columnspacing=1.0, handlelength=1.6)
fig.tight_layout(w_pad=0.5, rect=(0, 0.13, 1, 1)); save(fig, "fig8_training_loss_all")
print("all figures written")
