"""
Generate all additional conference-paper figures and tier classification CSVs
from verified experimental outputs in deliverables/results/ and data/*.csv.
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from src.scoring_engine import PerformanceScorer

RESULTS_DIR = PROJECT_ROOT / "deliverables" / "results"
FIG_DIR = PROJECT_ROOT / "deliverables" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "figure.dpi": 240,
})


def draw_box(ax, x, y, w, h, text, fc="#eff6ff", ec="#1e3a8a", tc="#0f172a", fs=8.0):
    box = patches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.02",
        facecolor=fc, edgecolor=ec, linewidth=1.3
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold")


def draw_arrow(ax, x1, y1, x2, y2, color="#334155"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", color=color, lw=1.4))


def make_dataset_composition():
    lj = pd.read_csv(PROJECT_ROOT / "data" / "long_jump_training_data.csv")
    hj = pd.read_csv(PROJECT_ROOT / "data" / "high_jump_training_data.csv")

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8))

    # Panel A: Long Jump Target Distribution
    axes[0].hist(lj["distance"], bins=15, color="#2563eb", alpha=0.82, edgecolor="#0f172a")
    axes[0].axvline(lj["distance"].mean(), color="#dc2626", linestyle="--", lw=1.3, label=f"Mean={lj['distance'].mean():.2f} m")
    axes[0].set_title("Long Jump Synthetic Target (n=250)", fontweight="bold")
    axes[0].set_xlabel("Distance (m)")
    axes[0].set_ylabel("Samples")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    # Panel B: High Jump Target Distribution
    axes[1].hist(hj["height"], bins=15, color="#047857", alpha=0.82, edgecolor="#0f172a")
    axes[1].axvline(hj["height"].mean(), color="#dc2626", linestyle="--", lw=1.3, label=f"Mean={hj['height'].mean():.2f} m")
    axes[1].set_title("High Jump Synthetic Target (n=250)", fontweight="bold")
    axes[1].set_xlabel("Bar Height (m)")
    axes[1].set_ylabel("Samples")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    # Panel C: Athlete Category Breakdown
    cats = sorted(set(lj["athlete_category"].unique()) | set(hj["athlete_category"].unique()))
    lj_counts = [int((lj["athlete_category"] == c).sum()) for c in cats]
    hj_counts = [int((hj["athlete_category"] == c).sum()) for c in cats]
    x = np.arange(len(cats))
    w = 0.36
    axes[2].bar(x - w/2, lj_counts, width=w, label="Long Jump (Syn)", color="#2563eb", edgecolor="#0f172a")
    axes[2].bar(x + w/2, hj_counts, width=w, label="High Jump (Syn)", color="#047857", edgecolor="#0f172a")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(cats, rotation=18, fontsize=8)
    axes[2].set_title("Tier Distribution (Real-World Labeled = 0)", fontweight="bold")
    axes[2].set_ylabel("Samples")
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="y", linestyle="--", alpha=0.4)

    fig.suptitle("Dataset Composition: Internally Generated Synthetic Datasets vs. Zero Labeled Real Trials", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_dataset_composition.png", bbox_inches="tight")
    plt.close(fig)


def make_data_processing_pipeline():
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    ax.set_title("End-to-End Video Processing, Pose Estimation, and Prediction Pipeline", pad=8, fontweight="bold")

    top = [
        ("1. Video Input\nMP4/AVI/MOV/WebM\n(<= 100 MB)", 0.2),
        ("2. OpenCV Frames\nBGR -> RGB\nFPS Metadata", 2.3),
        ("3. MediaPipe Pose\n33 3D Landmarks\n(complexity=2)", 4.4),
        ("4. Preprocessing\nVis >= 0.5 Filter\nLinear Interp.", 6.5),
        ("5. Feature Eng.\n6 Raw + 10 Physics\n= 16 Features", 8.6),
    ]
    for i, (lbl, x) in enumerate(top):
        draw_box(ax, x, 2.0, 1.85, 1.1, lbl, fc="#eff6ff", ec="#1e3a8a", fs=7.7)
        if i < len(top) - 1:
            draw_arrow(ax, x + 1.85, 2.55, top[i + 1][1], 2.55)

    draw_arrow(ax, 9.52, 2.0, 9.52, 1.4)
    bot = [
        ("6. StandardScaler\nTrain-Only Fit\n(Leakage-Free)", 8.6),
        ("7. ML Regression\nDT / RF / XGB /\nStacking Ensemble", 6.5),
        ("8. Performance Score\n0-100 Proportional\n+ Tier Grade", 4.4),
        ("9. Coaching Feedback\nRule-Based Drills\n+ Visualizations", 2.3),
        ("10. SQLite Audit\nmodel_evaluations\n(Pred vs Truth)", 0.2),
    ]
    for i, (lbl, x) in enumerate(bot):
        draw_box(ax, x, 0.3, 1.85, 1.1, lbl, fc="#ecfdf5", ec="#047857", fs=7.7)
        if i < len(bot) - 1:
            draw_arrow(ax, x, 0.85, bot[i + 1][1] + 1.85, 0.85)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_data_processing_pipeline.png", bbox_inches="tight")
    plt.close(fig)


def make_experimental_setup():
    fig, ax = plt.subplots(figsize=(10.5, 4.0))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.0)
    ax.axis("off")
    ax.set_title("Reproducible Experimental Setup & Evaluation Protocol (RANDOM_SEED = 42)", pad=8, fontweight="bold")

    draw_box(ax, 0.3, 2.4, 2.5, 1.1, "Dataset Pool\n250 Samples / Sport\n16 Engineered Features", fc="#f5f3ff", ec="#6d28d9", fs=8.0)
    draw_arrow(ax, 2.8, 2.95, 3.4, 3.2)
    draw_arrow(ax, 2.8, 2.75, 3.4, 2.15)
    draw_arrow(ax, 2.8, 2.55, 3.4, 1.1)

    draw_box(ax, 3.4, 2.85, 2.3, 0.75, "Train Split (70%, n=174)\nStandardScaler Fit", fc="#dbeafe", ec="#1d4ed8", fs=7.8)
    draw_box(ax, 3.4, 1.8, 2.3, 0.75, "Validation Split (15%, n=38)\n+ 5-Fold CV (n=212)", fc="#dbeafe", ec="#1d4ed8", fs=7.8)
    draw_box(ax, 3.4, 0.75, 2.3, 0.75, "Held-Out Test (15%, n=38)\nUnseen Evaluation", fc="#fee2e2", ec="#b91c1c", fs=7.8)

    draw_arrow(ax, 5.7, 3.2, 6.4, 2.55)
    draw_arrow(ax, 5.7, 2.15, 6.4, 2.35)
    draw_arrow(ax, 5.7, 1.1, 6.4, 2.05)

    draw_box(ax, 6.4, 1.35, 3.7, 1.8,
             "4 Models Evaluated Identically:\n1. DecisionTreeRegressor\n2. RandomForestRegressor\n3. XGBRegressor\n4. StackingRegressor (XGB+GBR+RF -> Ridge)\n\nMetrics: MAE, RMSE, R2, MAPE\n+ Derived Tier Accuracy / F1 / Confusion Matrix",
             fc="#ecfdf5", ec="#047857", fs=7.8)

    draw_box(ax, 0.3, 0.15, 9.8, 0.48,
             "Subject-Wise Real-World Protocol (GroupShuffleSplit by athlete_id) ready in scripts/run_hybrid_experiments.py",
             fc="#fffbeb", ec="#d97706", fs=7.8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_experimental_setup.png", bbox_inches="tight")
    plt.close(fig)


def make_combined_mae_rmse():
    df_sum = pd.read_csv(RESULTS_DIR / "synthetic_model_comparison.csv")
    models = ["DecisionTree", "RandomForest", "XGBoost", "StackingEnsemble"]
    x = np.arange(len(models))
    w = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1))
    for ax, sport, title in zip(axes, ["long_jump", "high_jump"], ["Long Jump Error Metrics (m)", "High Jump Error Metrics (m)"]):
        sub = df_sum[df_sum["sport"] == sport].set_index("model").loc[models]
        b1 = ax.bar(x - w/2, sub["test_MAE"], width=w, label="Test MAE (m)", color="#2563eb", edgecolor="#0f172a")
        b2 = ax.bar(x + w/2, sub["test_RMSE"], width=w, label="Test RMSE (m)", color="#64748b", edgecolor="#0f172a")
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=16)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("Error (meters, lower is better)")
        ax.legend(fontsize=8.5)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        for bars in (b1, b2):
            for b in bars:
                ax.text(b.get_x() + b.get_width()/2, b.get_height(), f"{b.get_height():.3f}",
                        ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    fig.suptitle("MAE and RMSE Comparison Across Models (Held-Out Synthetic Test Set, n=38)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_mae_rmse_comparison.png", bbox_inches="tight")
    plt.close(fig)


def make_tier_classification_and_confusion_matrices():
    df = pd.read_csv(RESULTS_DIR / "synthetic_predictions.csv")
    rows = []
    cms = {}
    labels_by_sport = {}

    for sport in ["long_jump", "high_jump"]:
        scorer = PerformanceScorer(sport)
        for m in ["DecisionTree", "RandomForest", "XGBoost", "StackingEnsemble"]:
            sub = df[(df["sport"] == sport) & (df["model"] == m)]
            yt = [scorer.calculate_score(v)["category"] for v in sub["actual_value"]]
            yp = [scorer.calculate_score(v)["category"] for v in sub["predicted_value"]]
            acc = accuracy_score(yt, yp)
            p, r, f1, _ = precision_recall_fscore_support(yt, yp, average="weighted", zero_division=0)
            rows.append({
                "sport": sport,
                "model": m,
                "n_test": len(sub),
                "accuracy": round(float(acc), 4),
                "precision_weighted": round(float(p), 4),
                "recall_weighted": round(float(r), 4),
                "f1_weighted": round(float(f1), 4),
            })
            if m == "StackingEnsemble":
                lbls = sorted(list(set(yt) | set(yp)))
                labels_by_sport[sport] = lbls
                cms[sport] = confusion_matrix(yt, yp, labels=lbls)

    pd.DataFrame(rows).to_csv(RESULTS_DIR / "tier_classification_metrics.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, sport, title in zip(axes, ["long_jump", "high_jump"], ["Long Jump Tier Confusion Matrix\n(StackingEnsemble, n=38)", "High Jump Tier Confusion Matrix\n(StackingEnsemble, n=38)"]):
        cm = cms[sport]
        lbls = labels_by_sport[sport]
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(np.arange(len(lbls)))
        ax.set_yticks(np.arange(len(lbls)))
        ax.set_xticklabels(lbls, rotation=25, ha="right", fontsize=8)
        ax.set_yticklabels(lbls, fontsize=8)
        ax.set_xlabel("Predicted Performance Tier")
        ax.set_ylabel("Actual Performance Tier")
        ax.set_title(title, fontweight="bold")
        thresh = cm.max() / 2.0
        for r_i in range(cm.shape[0]):
            for c_i in range(cm.shape[1]):
                ax.text(c_i, r_i, str(cm[r_i, c_i]), ha="center", va="center",
                        color="white" if cm[r_i, c_i] > thresh else "#0f172a", fontweight="bold")
    fig.suptitle("Derived Performance-Tier Confusion Matrices (Synthetic Held-Out Test Set)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig10_confusion_matrices.png", bbox_inches="tight")
    plt.close(fig)


def main():
    make_dataset_composition()
    make_data_processing_pipeline()
    make_experimental_setup()
    make_combined_mae_rmse()
    make_tier_classification_and_confusion_matrices()
    print("Conference figures & tier classification CSV generated successfully.")


if __name__ == "__main__":
    main()

