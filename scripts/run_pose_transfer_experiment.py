"""
Step 2 & 3 Experiment: Cross-Dataset Athletic Pose Imputation / Localization Transfer
on Jump-Broadcast (unseen-athlete val split, n=122 frames, 8 athletes).

Compares:
  1. Jump-Broadcast Train Only (n=1,805)
  2. YouTube Skijump Train Only (n=2,159, zero-shot cross-sport transfer)
  3. Combined Jump-Broadcast + YouTube Skijump (n=3,964)

Task: Given upper-body + hip canonical keypoints (normalized by torso height),
predict lower-limb ankle/knee positions (simulating occlusion recovery in jump landings).
Reports Normalized MPJPE (torso-height units) and PCK@0.10 / PCK@0.20.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

ROOT = Path(r"C:\code\sports-biomechanics-ai")
JB_CSV = ROOT / "data" / "external" / "unified_jump_broadcast_keypoints.csv"
SJ_CSV = ROOT / "data" / "external" / "unified_skijump_body_keypoints.csv"
RES_DIR = ROOT / "deliverables" / "results"

INPUT_JOINTS = ["head", "r_shoulder", "l_shoulder", "r_elbow", "l_elbow", "r_hand", "l_hand", "r_hip", "l_hip"]
TARGET_JOINTS = ["r_knee", "l_knee", "r_ankle", "l_ankle"]


def prepare_normalized_xy(df: pd.DataFrame):
    # Compute torso height = distance(mid_shoulder, mid_hip) for scale-invariant normalization
    mid_sh_x = 0.5 * (df["r_shoulder_x"] + df["l_shoulder_x"])
    mid_sh_y = 0.5 * (df["r_shoulder_y"] + df["l_shoulder_y"])
    mid_hip_x = 0.5 * (df["r_hip_x"] + df["l_hip_x"])
    mid_hip_y = 0.5 * (df["r_hip_y"] + df["l_hip_y"])
    torso = np.sqrt((mid_sh_x - mid_hip_x) ** 2 + (mid_sh_y - mid_hip_y) ** 2)

    req_vis = [f"{j}_vis" for j in INPUT_JOINTS + TARGET_JOINTS]
    valid = (torso > 10.0) & (df[req_vis].min(axis=1) >= 1)
    sub = df[valid].copy()
    t = torso[valid].values[:, None]
    cx = mid_hip_x[valid].values[:, None]
    cy = mid_hip_y[valid].values[:, None]

    X_cols = []
    for j in INPUT_JOINTS:
        X_cols.append(((sub[f"{j}_x"].values[:, None] - cx) / t))
        X_cols.append(((sub[f"{j}_y"].values[:, None] - cy) / t))
    Y_cols = []
    for j in TARGET_JOINTS:
        Y_cols.append(((sub[f"{j}_x"].values[:, None] - cx) / t))
        Y_cols.append(((sub[f"{j}_y"].values[:, None] - cy) / t))

    return np.hstack(X_cols), np.hstack(Y_cols)


def eval_pose_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    # Reshape to (N, 4_joints, 2_coords)
    gt = y_true.reshape(-1, len(TARGET_JOINTS), 2)
    pr = y_pred.reshape(-1, len(TARGET_JOINTS), 2)
    dists = np.linalg.norm(gt - pr, axis=2)  # torso-normalized units
    return {
        "n_eval_frames": int(gt.shape[0]),
        "norm_MPJPE": round(float(np.mean(dists)), 4),
        "PCK_0.10_pct": round(float(np.mean(dists <= 0.10) * 100.0), 2),
        "PCK_0.20_pct": round(float(np.mean(dists <= 0.20) * 100.0), 2),
    }


def main():
    jb = pd.read_csv(JB_CSV)
    sj = pd.read_csv(SJ_CSV)

    X_jb_tr, Y_jb_tr = prepare_normalized_xy(jb[jb["split"] == "train"])
    X_jb_va, Y_jb_va = prepare_normalized_xy(jb[jb["split"] == "val"])
    X_sj_tr, Y_sj_tr = prepare_normalized_xy(sj[sj["split"] == "train"])

    experiments = {
        "A_JumpBroadcast_Train_Only": (X_jb_tr, Y_jb_tr),
        "B_YouTubeSkijump_ZeroShot": (X_sj_tr, Y_sj_tr),
        "C_Combined_JB_Plus_Skijump": (np.vstack([X_jb_tr, X_sj_tr]), np.vstack([Y_jb_tr, Y_sj_tr])),
    }

    rows = []
    for name, (X_tr, Y_tr) in experiments.items():
        mdl = ExtraTreesRegressor(n_estimators=200, max_depth=16, random_state=42, n_jobs=-1)
        mdl.fit(X_tr, Y_tr)
        pred = mdl.predict(X_jb_va)
        m = eval_pose_metrics(Y_jb_va, pred)
        rows.append({"experiment": name, "n_train_frames": int(len(X_tr)), **m})

    df_res = pd.DataFrame(rows)
    df_res.to_csv(RES_DIR / "pose_transfer_comparison.csv", index=False)
    print(df_res.to_string(index=False))


if __name__ == "__main__":
    main()

