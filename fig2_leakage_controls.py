import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif"],
                     "mathtext.fontset": "stix", "svg.fonttype": "none"})
W, H = 6.27, 2.6
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 41.5); ax.axis("off")
EC, LW = "#1f2d4a", 0.8
GREY = "#f3c3a0"   # fold being scored (soft orange)
FIT = "#d7e5f3"    # folds used for fitting (light blue)
def box(x, y, w, h, fc="white", lw=LW, r=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=EC, lw=lw))
def txt(x, y, s, fs=7.4, **k): ax.text(x, y, s, ha=k.pop("ha", "center"), va="center", fontsize=fs, **k)
def arr(x0, y0, x1, y1, **k):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=LW, color="black", mutation_scale=7, shrinkA=0, shrinkB=0, **k))

# ---------------- (a) ----------------
txt(1, 39.3, "(a) Out-of-fold scoring of training nodes", fs=8.2, ha="left", fontweight="bold")
box(1.5, 34.6, 3.2, 2.2, fc=FIT); txt(5.6, 35.7, "fold used for fitting", fs=7.0, ha="left")
box(25.5, 34.6, 3.2, 2.2, fc=GREY); txt(29.6, 35.7, "fold being scored", fs=7.0, ha="left")
fw, fh, gap = 5.6, 3.6, 1.0
ys = [29.0 - 5.4 * r for r in range(5)]
for r, y in enumerate(ys):
    for c in range(5):
        x = 1.5 + c * (fw + gap)
        box(x, y, fw, fh, fc=GREY if c == r else FIT)
        txt(x + fw / 2, y + fh / 2, f"F{c+1}", fs=7.0)
    txt(35.0, y + fh / 2, f"model {r+1} $\\rightarrow$ scores of F{r+1}", fs=7.2, ha="left")
# bracket
bx = 54.0; ytop, ybot = ys[0] + fh / 2, ys[-1] + fh / 2
ax.plot([bx - 1.2, bx, bx, bx - 1.2], [ytop, ytop, ybot, ybot], color="black", lw=LW)
ymid = (ytop + ybot) / 2
ax.plot([bx, bx + 1.6], [ymid, ymid], color="black", lw=LW)
ax.plot([bx + 1.6, bx + 1.6], [ymid - 5.6, ymid + 5.6], color="black", lw=LW)
arr(bx + 1.6, ymid + 5.6, bx + 3.2, ymid + 5.6); arr(bx + 1.6, ymid - 5.6, bx + 3.2, ymid - 5.6)
box(bx + 3.2, ymid + 2.2, 18.4, 6.8, fc="#fbe6d6")
txt(bx + 12.4, ymid + 7.1, "Training nodes", fs=7.4, fontweight="bold")
txt(bx + 12.4, ymid + 4.2, "score from the model\nblind to its label", fs=7.0, linespacing=1.25)
box(bx + 3.2, ymid - 9.0, 18.4, 6.8, fc="#eceff3")
txt(bx + 12.4, ymid - 3.9, "Validation / test nodes", fs=7.4, fontweight="bold")
txt(bx + 12.4, ymid - 6.8, "mean of the five models;\nvalidation labels unused", fs=7.0, linespacing=1.25)
txt(1.5, 1.6, "Within each model, 15% of its fitting nodes are held out for early stopping.", fs=6.9, ha="left", style="italic")

ax.plot([76.6, 76.6], [1.0, 40.5], color="#8a8f98", lw=0.6, ls=(0, (3, 3)))

# ---------------- (b) ----------------
txt(78, 39.3, "(b) Two-hop label context", fs=8.2, ha="left", fontweight="bold")
R = 1.9
P = {"i": (81.0, 15.5), "j1": (88.0, 22.5), "j2": (88.0, 8.5), "k1": (96.2, 28.0), "k2": (96.2, 17.0), "k3": (96.2, 4.6)}
for a, b in [("i", "j1"), ("i", "j2"), ("j1", "k1"), ("j1", "k2"), ("j2", "k3")]:
    ax.plot(*zip(P[a], P[b]), color="black", lw=LW, zorder=1)
lab = {"i": "$i$", "j1": "$j_1$", "j2": "$j_2$", "k1": "$k_1$", "k2": "$k_2$", "k3": "$k_3$"}
for n, (x, y) in P.items():
    ax.add_patch(Circle((x, y), R, fc={"i": "#e8a7a2", "j": "#d7e5f3", "k": "#d9ebd3"}[n[0]], ec=EC, lw=LW, zorder=2))
    txt(x, y, lab[n], fs=7.6, zorder=3)
# removed walk i -> j1 -> i (dashed)
for (a, b, rad) in [("i", "j1", -0.45), ("j1", "i", -0.45)]:
    (x0, y0), (x1, y1) = P[a], P[b]
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>", mutation_scale=6,
                                 lw=LW, ls=(0, (2.5, 1.8)), color="black", shrinkA=R * 6.2, shrinkB=R * 6.2, zorder=4))
txt(78, 34.2, r"Removed: $i\rightarrow j\rightarrow i$, which would" "\n" r"copy $y_i$ into node $i$'s own input", fs=6.9, ha="left", linespacing=1.3)
txt(78, 1.6, r"Kept: $i\rightarrow j\rightarrow k$ with $k\neq i$", fs=6.9, ha="left")
for ext in ("png", "pdf", "svg"):
    fig.savefig(f"paper/manuscript_figures/Fig2.{ext}", dpi=600 if ext == "png" else None)
