"""
Step 2: Harmonize Jump-Broadcast and YouTube Skijump keypoint annotations into a
canonical 13-joint body representation (keeping ski equipment separate), verify
athlete-wise split separation, and compute per-joint visibility & posture stats.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"C:\code\sports-biomechanics-ai")
JB_DIR = ROOT / "data" / "external" / "jump-broadcast" / "jump-broadcast"
SJ_DIR = ROOT / "data" / "external" / "youtube_skijump_dataset" / "youtube_skijump_dataset"
OUT_DIR = ROOT / "data" / "external"

# Canonical 13-joint body schema shared across both datasets
# Jump-Broadcast uses rwri/lwri (and rhan/lhan); Skijump uses rhan/lhan
CANONICAL_JOINTS = [
    ("head", "head", "head"),
    ("r_shoulder", "rsho", "rsho"),
    ("r_elbow", "relb", "relb"),
    ("r_hand", "rwri", "rhan"),
    ("l_shoulder", "lsho", "lsho"),
    ("l_elbow", "lelb", "lelb"),
    ("l_hand", "lwri", "lhan"),
    ("r_hip", "rhip", "rhip"),
    ("r_knee", "rkne", "rkne"),
    ("r_ankle", "rank", "rank"),
    ("l_hip", "lhip", "lhip"),
    ("l_knee", "lkne", "lkne"),
    ("l_ankle", "lank", "lank"),
]

SKI_EQUIP_JOINTS = ["rsti", "rsta", "lsti", "lsta"]


def load_semicolon_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=";", skiprows=1)


def harmonize_df(df: pd.DataFrame, dataset_name: str, split_name: str, is_skijump: bool) -> pd.DataFrame:
    out = pd.DataFrame({
        "dataset": dataset_name,
        "split": split_name,
        "event_id": df["event"],
        "frame_num": df["frame_num"],
        "athlete": df["athlete"].astype(str).str.strip(),
        "slowmotion": df["slowmotion"],
    })
    for canon, jb_col, sj_col in CANONICAL_JOINTS:
        src = sj_col if is_skijump else jb_col
        out[f"{canon}_x"] = pd.to_numeric(df[f"{src}_x"], errors="coerce")
        out[f"{canon}_y"] = pd.to_numeric(df[f"{src}_y"], errors="coerce")
        out[f"{canon}_vis"] = pd.to_numeric(df[f"{src}_s"], errors="coerce").fillna(0).astype(int)
    return out


def extract_ski_equipment(df: pd.DataFrame, split_name: str) -> pd.DataFrame:
    out = pd.DataFrame({
        "dataset": "youtube_skijump_dataset",
        "split": split_name,
        "event_id": df["event"],
        "frame_num": df["frame_num"],
        "athlete": df["athlete"].astype(str).str.strip(),
    })
    for col in SKI_EQUIP_JOINTS:
        out[f"{col}_x"] = pd.to_numeric(df[f"{col}_x"], errors="coerce")
        out[f"{col}_y"] = pd.to_numeric(df[f"{col}_y"], errors="coerce")
        out[f"{col}_vis"] = pd.to_numeric(df[f"{col}_s"], errors="coerce").fillna(0).astype(int)
    return out


def main():
    jb_tr = harmonize_df(load_semicolon_csv(JB_DIR / "keypoints" / "train.csv"), "jump_broadcast", "train", False)
    jb_va = harmonize_df(load_semicolon_csv(JB_DIR / "keypoints" / "val.csv"), "jump_broadcast", "val", False)
    jb_all = pd.concat([jb_tr, jb_va], ignore_index=True)

    sj_tr_raw = load_semicolon_csv(SJ_DIR / "keypoints" / "train.csv")
    sj_va_raw = load_semicolon_csv(SJ_DIR / "keypoints" / "val.csv")
    sj_tr = harmonize_df(sj_tr_raw, "youtube_skijump", "train", True)
    sj_va = harmonize_df(sj_va_raw, "youtube_skijump", "val", True)
    sj_all = pd.concat([sj_tr, sj_va], ignore_index=True)

    ski_equip = pd.concat([
        extract_ski_equipment(sj_tr_raw, "train"),
        extract_ski_equipment(sj_va_raw, "val"),
    ], ignore_index=True)

    jb_all.to_csv(OUT_DIR / "unified_jump_broadcast_keypoints.csv", index=False)
    sj_all.to_csv(OUT_DIR / "unified_skijump_body_keypoints.csv", index=False)
    ski_equip.to_csv(OUT_DIR / "skijump_equipment_keypoints.csv", index=False)

    # Audit athlete overlap & visibility stats
    jb_tr_ath = set(jb_tr["athlete"].unique())
    jb_va_ath = set(jb_va["athlete"].unique())
    sj_tr_ath = set(sj_tr["athlete"].unique())
    sj_va_ath = set(sj_va["athlete"].unique())

    vis_cols = [f"{c}_vis" for c, _, _ in CANONICAL_JOINTS]
    summary = {
        "jump_broadcast": {
            "train_frames": len(jb_tr),
            "val_frames": len(jb_va),
            "total_loaded_frames": len(jb_all),
            "train_athletes": len(jb_tr_ath),
            "val_athletes": len(jb_va_ath),
            "athlete_overlap_train_val": len(jb_tr_ath & jb_va_ath),
            "slowmotion_pct": round(float(jb_all["slowmotion"].mean() * 100), 2),
            "pct_visible_2": round(float((jb_all[vis_cols].values == 2).mean() * 100), 2),
            "pct_occluded_1": round(float((jb_all[vis_cols].values == 1).mean() * 100), 2),
            "pct_invisible_0": round(float((jb_all[vis_cols].values == 0).mean() * 100), 2),
        },
        "youtube_skijump": {
            "train_frames": len(sj_tr),
            "val_frames": len(sj_va),
            "total_loaded_frames": len(sj_all),
            "train_athletes": len(sj_tr_ath),
            "val_athletes": len(sj_va_ath),
            "athlete_overlap_train_val": len(sj_tr_ath & sj_va_ath),
            "slowmotion_pct": round(float(sj_all["slowmotion"].mean() * 100), 2),
            "pct_visible_2": round(float((sj_all[vis_cols].values == 2).mean() * 100), 2),
            "pct_occluded_1": round(float((sj_all[vis_cols].values == 1).mean() * 100), 2),
            "pct_invisible_0": round(float((sj_all[vis_cols].values == 0).mean() * 100), 2),
            "ski_equipment_rows_separated": len(ski_equip),
        },
    }
    (ROOT / "deliverables" / "results" / "external_pose_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

