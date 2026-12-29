import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif"],
                     "mathtext.fontset": "stix", "svg.fonttype": "none"})
W, H = 6.27, 4.55
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 72.6); ax.axis("off")
EC, LW, FS = "#1f2d4a", 0.9, 7.6
def box(x, y, w, h, lw=LW, r=1.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc="white", ec=EC, lw=lw))
def txt(x, y, s, **k): ax.text(x, y, s, ha="center", va="center", fontsize=k.pop("fs", FS), **k)
def arr(x0, y0, x1, y1): ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=LW, color="black", mutation_scale=7, shrinkA=0, shrinkB=0))
def line(xs, ys): ax.plot(xs, ys, color="black", lw=LW, solid_capstyle="butt")

# Input
box(33, 63.4, 34, 8.4, lw=1.2)
txt(50, 69.6, "Input", fontweight="bold", fs=8.2)
txt(50, 67.2, r"Attributed graph $G=(V,E,\mathbf{X})$")
txt(50, 64.9, r"labels of $V_{\mathrm{tr}}$ only;  disjoint $V_{\mathrm{tr}}\,/\,V_{\mathrm{va}}\,/\,V_{\mathrm{te}}$", fs=7.2)
arr(50, 63.4, 50, 58.6)
line([33, 3], [67.6, 67.6]); arr(3, 67.6, 3, 37.0)

# (a) tree branch
box(8, 42.6, 84, 16.0, lw=1.2, r=2.4)
txt(50, 55.7, "(a)  Tree branch: leakage-free score-context refinement", fs=8)
A = [(10.5, "Neighbourhood\nfeatures $\\mathbf{F}$"), (31.5, "Stage 1: out-of-fold\nXGBoost"),
     (52.5, "Score context\n$\\mathbf{c}(s^{(1)})$"), (73.5, "Stage 2: out-of-fold\nXGBoost on $[\\mathbf{F},\\,\\mathbf{c}]$")]
bw, by, bh = 16.5, 44.8, 8.0
for x, s in A: box(x, by, bw, bh); txt(x + bw / 2, by + bh / 2, s, linespacing=1.35)
for i in range(3): arr(A[i][0] + bw, by + bh / 2, A[i + 1][0], by + bh / 2)
txt((A[1][0] + bw + A[2][0]) / 2, by + bh / 2 + 1.5, r"$s^{(1)}$", fs=7.4)
# s_T out of the tree branch to fusion
line([92, 97.5], [50.6, 50.6]); line([97.5, 97.5], [50.6, 7.0]); arr(97.5, 7.0, 89.6, 7.0)
txt(95.0, 52.1, r"$s_T$", fs=8)

# (b) GNN branch
box(3, 20.6, 89, 16.4, lw=1.2, r=2.4)
txt(47.5, 34.1, "(b)  Multi-band spectral gated GNN (five initialisations)", fs=8)
B = [(5.0, "Leak-free label\ncontext (no $i\\!\\to\\!j\\!\\to\\!i$)"), (22.5, "Input\nembedding"), (40.0, "Six spectral\nbands"),
     (57.5, "Node-wise\nsoftmax gate"), (75.0, "Training and\nensemble")]
bw2, by2, bh2 = 15.0, 23.0, 8.0
for x, s in B: box(x, by2, bw2, bh2); txt(x + bw2 / 2, by2 + bh2 / 2, s, linespacing=1.35)
for i in range(4): arr(B[i][0] + bw2, by2 + bh2 / 2, B[i + 1][0], by2 + bh2 / 2)
# s_G down to fusion
arr(82.5, 20.6, 82.5, 11.4); txt(84.6, 16.0, r"$s_G$", fs=8)

# Rank fusion and decision
box(66, 2.6, 23.6, 8.8)
txt(77.8, 8.6, "Rank fusion (Eq. 9)")
txt(77.8, 5.0, r"$s=0.3\,s_G+0.7\,r(s_T)$", fs=7.6)
arr(66, 7.0, 59.5, 7.0)
box(38, 2.6, 21.5, 8.8)
txt(48.75, 8.6, "Decision")
txt(48.75, 5.0, r"threshold chosen on $V_{\mathrm{va}}$", fs=7.2)

# Leakage controls
box(3, 1.6, 30, 15.2, r=1.6)
txt(18, 14.4, "Leakage controls", fontweight="bold", fs=7.8)
for k, s in enumerate(["(1) out-of-fold tree scores", "(2) self-returning label walks removed",
                       "(3) checkpoints, thresholds, $w$: validation", "(4) test labels: evaluation only"]):
    ax.text(4.6, 11.4 - 2.75 * k, s, ha="left", va="center", fontsize=7.0)

for ext in ("png", "pdf", "svg"):
    fig.savefig(f"paper/manuscript_figures/Fig1.{ext}", dpi=600 if ext == "png" else None)
