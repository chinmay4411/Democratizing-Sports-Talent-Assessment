"""
Generate publication-quality research figures from actual experimental CSVs and
verified system architecture specifications.

Outputs PNG figures to deliverables/figures/.
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "deliverables" / "results"
FIG_DIR = PROJECT_ROOT / "deliverables" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "figure.dpi": 220,
})


def draw_box(ax, x, y, w, h, text, fc="#eff6ff", ec="#1d4ed8", tc="#0f172a", fs=8.5):
    box = patches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.02",
        facecolor=fc, edgecolor=ec, linewidth=1.4
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold")


def draw_arrow(ax, x1, y1, x2, y2, color="#334155"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", color=color, lw=1.5))


def make_architecture_diagram():
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    ax.set_title("Figure 1: Verified System Architecture (AI Sports Performance Assessment System)", pad=10, fontweight="bold")

    draw_box(ax, 0.5, 4.7, 9.0, 0.9, "PRESENTATION TIER: HTML5 + Vanilla JS (ES2022) + Vite + Canvas 2D + WebRTC", fc="#dbeafe", ec="#1e40af")
    draw_arrow(ax, 5.0, 4.7, 5.0, 4.15)
    draw_box(ax, 0.5, 3.25, 9.0, 0.9, "APPLICATION GATEWAY: Flask 3.0 (:3456) | 19 REST Endpoints | JWT Auth | Upload & Analysis", fc="#e0e7ff", ec="#3730a3")

    draw_arrow(ax, 3.0, 3.25, 3.0, 2.75)
    draw_arrow(ax, 7.2, 3.25, 7.2, 2.75)

    draw_box(ax, 0.5, 1.55, 5.0, 1.2,
             "CV & ML PRODUCTION ENGINE\nOpenCV -> MediaPipe Pose (33 Landmarks)\n6 Raw + 10 Engineered Features\nXGBoost / Stacking Ensemble + Scoring + Feedback",
             fc="#ecfdf5", ec="#047857", fs=8.0)
    draw_box(ax, 5.8, 1.55, 3.7, 1.2,
             "DEEP LEARNING SERVICE (FastAPI :8000)\nAthletePerformanceNet (PyTorch)\nTCN + BiLSTM + 15-D Physics Branch\n(Independently Deployed)",
             fc="#fef3c7", ec="#b45309", fs=8.0)

    draw_arrow(ax, 3.0, 1.55, 3.0, 1.0)
    draw_box(ax, 0.5, 0.2, 9.0, 0.8, "PERSISTENCE TIER: SQLite (data/sports_ai.db) via SQLAlchemy ORM + model_evaluations Log", fc="#f1f5f9", ec="#475569")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_system_architecture.png", bbox_inches="tight")
    plt.close(fig)


def make_synthetic_workflow():
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.2)
    ax.axis("off")
    ax.set_title("Figure 2: Internally Generated Synthetic Dataset Workflow (create_training_data.py)", pad=8, fontweight="bold")

    steps = [
        ("1. Literature Params\nSeed=42, Normal/Beta\nDistributions", 0.3),
        ("2. Feature Sampling\n250 Samples/Sport\n(6 Raw Features)", 2.25),
        ("3. Target Formula\nLinear Combo +\nGaussian Noise", 4.2),
        ("4. Interaction Eng.\n6 Raw + 10 Physics\n= 16 Features", 6.15),
        ("5. CSV Output\ndata/*_training_data.csv\n(Synthetic Benchmark)", 8.1),
    ]
    for idx, (label, x) in enumerate(steps):
        draw_box(ax, x, 0.9, 1.65, 1.3, label, fc="#f5f3ff", ec="#6d28d9", fs=8.0)
        if idx < len(steps) - 1:
            draw_arrow(ax, x + 1.65, 1.55, steps[idx + 1][1], 1.55)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_synthetic_workflow.png", bbox_inches="tight")
    plt.close(fig)


def make_real_world_workflow():
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.4)
    ax.axis("off")
    ax.set_title("Figure 3: Real-World Video Ingestion & MediaPipe 33-Landmark Pipeline (prepare_real_world_dataset.py)", pad=8, fontweight="bold")

    steps = [
        ("1. Video + Manifest\nConsent & Ground-Truth\n(Athlete/Trial ID)", 0.2),
        ("2. OpenCV + MediaPipe\n33 3D Landmarks\nVisibility >= 0.5", 2.15),
        ("3. Temporal Repair\nLinear Interp. of\nLow-Conf. Joints", 4.1),
        ("4. Biomech. Features\nAngles, COM, Velocity\n+ Height Calibration", 6.05),
        ("5. Anonymized CSV\nSHA-256 Athlete ID\n+ Ground Truth", 8.0),
    ]
    for idx, (label, x) in enumerate(steps):
        draw_box(ax, x, 1.0, 1.7, 1.35, label, fc="#ecfdf5", ec="#047857", fs=7.8)
        if idx < len(steps) - 1:
            draw_arrow(ax, x + 1.7, 1.67, steps[idx + 1][1], 1.67)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_real_world_workflow.png", bbox_inches="tight")
    plt.close(fig)


def make_hybrid_methodology_diagram():
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.5)
    ax.axis("off")
    ax.set_title("Figure 4: Hybrid Training & Leakage-Free Subject-Wise Evaluation Protocol", pad=8, fontweight="bold")

    draw_box(ax, 0.4, 3.2, 2.7, 0.9, "Synthetic Training Pool\n(n=250/sport, Internal)", fc="#f5f3ff", ec="#6d28d9", fs=8.2)
    draw_box(ax, 0.4, 1.8, 2.7, 0.9, "Real-World Labeled Pool\n(Subject-Wise Split by Athlete ID)", fc="#ecfdf5", ec="#047857", fs=8.2)

    draw_box(ax, 3.8, 3.3, 2.4, 0.75, "Exp A: Synthetic-Only", fc="#eff6ff", ec="#1d4ed8", fs=8.2)
    draw_box(ax, 3.8, 2.25, 2.4, 0.75, "Exp B: Real-Only (Train)", fc="#eff6ff", ec="#1d4ed8", fs=8.2)
    draw_box(ax, 3.8, 1.2, 2.4, 0.75, "Exp C: Hybrid (Syn + Real)", fc="#eff6ff", ec="#1d4ed8", fs=8.2)

    draw_arrow(ax, 3.1, 3.65, 3.8, 3.65)
    draw_arrow(ax, 3.1, 3.45, 3.8, 1.7)
    draw_arrow(ax, 3.1, 2.45, 3.8, 2.6)
    draw_arrow(ax, 3.1, 2.05, 3.8, 1.55)

    draw_box(ax, 6.9, 1.9, 2.7, 1.6,
             "Independent Real-World\nTest Set (Unseen Athletes)\nMAE, RMSE, R2, MAPE\n(Zero Athlete Leakage)",
             fc="#fef2f2", ec="#dc2626", fs=8.2)
    draw_arrow(ax, 6.2, 3.65, 6.9, 2.95)
    draw_arrow(ax, 6.2, 2.62, 6.9, 2.7)
    draw_arrow(ax, 6.2, 1.57, 6.9, 2.4)

    draw_box(ax, 0.4, 0.25, 9.2, 0.65,
             "Note: Currently Exp A/B/C on real-world test report INSUFFICIENT_REAL_WORLD_DATA until labeled real videos are supplied.",
             fc="#fffbeb", ec="#d97706", fs=8.2)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_hybrid_training_architecture.png", bbox_inches="tight")
    plt.close(fig)


def make_metric_charts(df_sum: pd.DataFrame):
    models = ["DecisionTree", "RandomForest", "XGBoost", "StackingEnsemble"]
    palette = ["#94a3b8", "#60a5fa", "#2563eb", "#047857"]

    for metric, fname, title, ylabel in [
        ("test_MAE", "fig5_mae_comparison.png", "Test MAE Comparison (Synthetic 70/15/15 Split)", "MAE (meters, lower is better)"),
        ("test_RMSE", "fig6_rmse_comparison.png", "Test RMSE Comparison (Synthetic 70/15/15 Split)", "RMSE (meters, lower is better)"),
        ("test_R2", "fig7_r2_comparison.png", "Test R² Comparison (Synthetic 70/15/15 Split)", "R² Score (higher is better)"),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
        for ax, sport, stitle in zip(axes, ["long_jump", "high_jump"], ["Long Jump Distance (m)", "High Jump Height (m)"]):
            sub = df_sum[df_sum["sport"] == sport].set_index("model").loc[models]
            vals = sub[metric].values
            bars = ax.bar(models, vals, color=palette, edgecolor="#1e293b", linewidth=0.7)
            ax.set_title(stitle, fontweight="bold")
            ax.set_ylabel(ylabel)
            ax.tick_params(axis="x", rotation=20)
            ax.grid(axis="y", linestyle="--", alpha=0.4)
            if metric == "test_R2":
                ax.set_ylim(0, 1.0)
                ax.errorbar(models, sub["cv5_R2_mean"].values, yerr=sub["cv5_R2_std"].values,
                            fmt="o", color="#dc2626", capsize=4, label="5-Fold CV R² ± std")
                ax.legend(fontsize=8, loc="lower right")
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.3f}",
                        ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        fig.suptitle(f"{title}\n(Note: Computed on Internal Synthetic Benchmark; Real-World Validation Pending)", fontweight="bold")
        fig.tight_layout()
        fig.savefig(FIG_DIR / fname, bbox_inches="tight")
        plt.close(fig)


def make_actual_vs_predicted_and_errors(df_pred: pd.DataFrame):
    # Actual vs Predicted for StackingEnsemble vs DecisionTree
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    for ax, sport, unit_label in zip(axes, ["long_jump", "high_jump"], ["Distance (m)", "Height (m)"]):
        for model, color, marker in [("DecisionTree", "#94a3b8", "s"), ("StackingEnsemble", "#047857", "o")]:
            sub = df_pred[(df_pred["sport"] == sport) & (df_pred["model"] == model)]
            ax.scatter(sub["actual_value"], sub["predicted_value"], alpha=0.8, label=model, color=color, marker=marker, s=38)
        mn = min(df_pred[df_pred["sport"] == sport]["actual_value"].min(), df_pred[df_pred["sport"] == sport]["predicted_value"].min())
        mx = max(df_pred[df_pred["sport"] == sport]["actual_value"].max(), df_pred[df_pred["sport"] == sport]["predicted_value"].max())
        ax.plot([mn, mx], [mn, mx], "r--", lw=1.2, label="Ideal (y = x)")
        ax.set_title(f"{sport.replace('_', ' ').title()}: Actual vs. Predicted", fontweight="bold")
        ax.set_xlabel(f"Actual {unit_label}")
        ax.set_ylabel(f"Predicted {unit_label}")
        ax.legend(fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.4)
    fig.suptitle("Actual vs. Predicted Values on Held-Out Synthetic Test Set (n=38)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig8_actual_vs_predicted.png", bbox_inches="tight")
    plt.close(fig)

    # Error distribution
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, sport in zip(axes, ["long_jump", "high_jump"]):
        for model, color in [("DecisionTree", "#94a3b8"), ("XGBoost", "#2563eb"), ("StackingEnsemble", "#047857")]:
            sub = df_pred[(df_pred["sport"] == sport) & (df_pred["model"] == model)]
            ax.hist(sub["error"], bins=10, alpha=0.45, label=model, color=color, edgecolor="#1e293b")
        ax.axvline(0, color="#dc2626", linestyle="--", lw=1.2)
        ax.set_title(f"{sport.replace('_', ' ').title()}: Prediction Error Distribution", fontweight="bold")
        ax.set_xlabel("Prediction Error (Predicted - Actual, m)")
        ax.set_ylabel("Sample Count")
        ax.legend(fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.suptitle("Residual Error Distribution Across Models (Synthetic Test Set, n=38)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig9_error_distribution.png", bbox_inches="tight")
    plt.close(fig)


def main():
    df_sum = pd.read_csv(RESULTS_DIR / "synthetic_model_comparison.csv")
    df_pred = pd.read_csv(RESULTS_DIR / "synthetic_predictions.csv")

    make_architecture_diagram()
    make_synthetic_workflow()
    make_real_world_workflow()
    make_hybrid_methodology_diagram()
    make_metric_charts(df_sum)
    make_actual_vs_predicted_and_errors(df_pred)

    figs = sorted(FIG_DIR.glob("*.png"))
    print(f"Generated {len(figs)} figures in {FIG_DIR}:")
    for f in figs:
        print(f"  - {f.name} ({f.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()

