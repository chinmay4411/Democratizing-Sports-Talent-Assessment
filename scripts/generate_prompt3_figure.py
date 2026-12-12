"""
Generate Prompt 3 Figure 11:
  Left : Long Jump 6-Algorithm + StackingEnsemble Model Comparison (Val R2 & Test R2)
  Right: Cross-Dataset Athletics Pose Transfer (norm_MPJPE & PCK@0.20 on Jump-Broadcast val)
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(r"C:\code\sports-biomechanics-ai")
RES_DIR = ROOT / "deliverables" / "results"
FIG_PATH = ROOT / "deliverables" / "figures" / "fig11_prompt3_retraining_and_pose_transfer.png"

df6 = pd.read_csv(RES_DIR / "long_jump_6algo_comparison.csv")
df_opt = pd.read_csv(RES_DIR / "optimization_comparison.csv")
stack_row = df_opt[(df_opt["sport"] == "long_jump") & (df_opt["model"] == "Optimized_StackingEnsemble")].iloc[0]

models = ["Stacking\nEnsemble\n(opt_v2)", "Ridge\n(ridge_v3)", "Linear\nRegression", "Gradient\nBoosting", "XGBoost", "Random\nForest", "Extra\nTrees"]
val_r2 = [stack_row["val_R2"]] + df6["val_R2"].tolist()
test_r2 = [stack_row["test_R2"]] + df6["test_R2"].tolist()

df_pose = pd.read_csv(RES_DIR / "pose_transfer_comparison.csv")
pose_labels = ["A: Jump-Broadcast\nTrain Only", "B: YouTube Skijump\nZero-Shot", "C: Combined\nJB + Skijump"]
mpjpe = df_pose["norm_MPJPE"].tolist()
pck20 = df_pose["PCK_0.20_pct"].tolist()

plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": "#cbd5e1"})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=180)
fig.patch.set_facecolor("white")

# Left panel: Val vs Test R2 across algorithms
x = np.arange(len(models))
w = 0.36
b1 = ax1.bar(x - w / 2, val_r2, width=w, label="Validation R² (n=38, Selection)", color="#1d4ed8")
b2 = ax1.bar(x + w / 2, test_r2, width=w, label="Untouched Test R² (n=38)", color="#0ea5e9")
ax1.set_xticks(x)
ax1.set_xticklabels(models, fontsize=8.2)
ax1.set_ylim(0.55, 0.95)
ax1.set_ylabel("R² Score (Higher is Better)")
ax1.set_title("Long Jump 16-Feature Model Comparison (70/15/15 Split)", fontweight="bold", pad=10)
ax1.grid(axis="y", linestyle="--", alpha=0.4)
ax1.legend(loc="lower left", frameon=True, fontsize=8.5)
for bar in list(b1) + list(b2):
    h = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=7.2)

# Right panel: Pose Transfer dual axis (MPJPE vs PCK@0.20)
xp = np.arange(len(pose_labels))
w2 = 0.35
ax2_r = ax2.twinx()
bp1 = ax2.bar(xp - w2 / 2, mpjpe, width=w2, color="#dc2626", alpha=0.88, label="norm_MPJPE (Lower is Better)")
bp2 = ax2_r.bar(xp + w2 / 2, pck20, width=w2, color="#16a34a", alpha=0.88, label="PCK@0.20 % (Higher is Better)")

ax2.set_xticks(xp)
ax2.set_xticklabels(pose_labels, fontsize=8.8)
ax2.set_ylabel("Normalized MPJPE (Torso Units) ↓", color="#991b1b")
ax2_r.set_ylabel("PCK@0.20 (%) ↑", color="#166534")
ax2.set_ylim(0, 1.6)
ax2_r.set_ylim(0, 32)
ax2.set_title("Cross-Dataset Pose Transfer on Jump-Broadcast Val (n=115)", fontweight="bold", pad=10)
ax2.grid(axis="y", linestyle="--", alpha=0.35)

for bar in bp1:
    h = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.03, f"{h:.3f}", ha="center", va="bottom", fontsize=8.2, color="#991b1b")
for bar in bp2:
    h = bar.get_height()
    ax2_r.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.2, color="#166534")

lines1, labels1 = ax2.get_legend_handles_labels()
lines2, labels2 = ax2_r.get_legend_handles_labels()
ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper right", frameon=True, fontsize=8.2)

plt.tight_layout()
plt.savefig(FIG_PATH, dpi=180, bbox_inches="tight")
print(f"Saved figure: {FIG_PATH}")
