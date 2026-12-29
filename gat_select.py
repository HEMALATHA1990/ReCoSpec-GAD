"""Apply the pre-registered rule (PROTOCOL.md, 2026-12-25 23:15): GAT on Elliptic uses the lr in {0.01, 0.005, 0.001}
with the highest mean VALIDATION AUPRC over 5 seeds. If it is not 0.01, the chosen runs replace the lr = 0.01 rows,
logs and scores in the canonical v3 locations; the lr = 0.01 runs are moved to archive_gat_lr0.01/."""
import os, shutil, pandas as pd
ds = "elliptic_t"; H = f"results/v3_{ds}_heavy.csv"
base = pd.read_csv(H); g01 = base[base.model == "GAT"].assign(lr=0.01)
c = [g01] + [pd.read_csv(f"results/gatlr_{ds}_{lr}.csv").assign(lr=lr) for lr in (0.005, 0.001)]
allg = pd.concat(c); assert allg.groupby("lr").size().eq(5).all(), allg.groupby("lr").size()
summ = allg.groupby("lr")[["val_AUPRC", "test_AUPRC", "test_AUROC"]].mean()
summ.to_csv("results/gat_lr_selection_elliptic.csv"); print(summ.round(4))
best = float(summ.val_AUPRC.idxmax()); print("selected lr (validation AUPRC):", best)
os.makedirs("archive_gat_lr0.01", exist_ok=True); allg.to_csv("archive_gat_lr0.01/gat_all_lrs_elliptic.csv", index=False)
if best != 0.01:
    for sd in range(5):
        for src, dst in [(f"logs_v3/{ds}/GAT_seed{sd}.csv", f"archive_gat_lr0.01/GAT_seed{sd}.csv"),
                         (f"scores_v3/{ds}/GAT_{sd}.npy", f"archive_gat_lr0.01/GAT_{sd}.npy")]:
            shutil.copy(src, dst)
        shutil.copy(f"logs_gatlr/{best:g}/{ds}/GAT_seed{sd}.csv", f"logs_v3/{ds}/GAT_seed{sd}.csv")
        shutil.copy(f"scores_gatlr/{best:g}/{ds}/GAT_{sd}.npy", f"scores_v3/{ds}/GAT_{sd}.npy")
    new = allg[allg.lr == best].drop(columns="lr")
    base = pd.concat([base[base.model != "GAT"], new[base.columns]], ignore_index=True)
    base.to_csv(H, index=False); print("replaced GAT rows, logs and scores with lr =", best)
else:
    print("lr = 0.01 kept; nothing replaced")
