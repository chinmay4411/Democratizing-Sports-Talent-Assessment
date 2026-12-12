# Real-World Dataset Access, Licensing & Integration Guide

Because external sports datasets require either academic license approval or manual web-portal download (and none carry verified long-jump distance or high-jump bar-height regression labels out of the box), **none of the external datasets below have been fabricated or falsely claimed as integrated**. Exact access procedures:

---

## 1. Jump-Broadcast Dataset (University of Augsburg)
- **Official URL:** `https://www.uni-augsburg.de/en/fakultaet/fai/informatik/prof/mmc/research/datensatze/`
- **Contents:** 2,403 hand-annotated images (20 body keypoints) + 1,797 segmentation masks extracted from 26 TV/YouTube videos (~27 h, 193 male/female athletes) covering Long Jump, High Jump, and Triple Jump.
- **License & Restrictions:** Academic/research use per University of Augsburg MMC group terms.
- **Manual Access Steps:** Download the archive from the MMC Research Datasets page, extract images + JSON/CSV keypoint annotations into `datasetsml/jump_broadcast/`, and use exclusively for **2D pose detection & keypoint robustness evaluation (PCK/OKS)**—not distance regression.

## 2. Olympic Highlights Dataset (GTI, Universidad Politécnica de Madrid)
- **Official URL:** `https://gti.ssr.upm.es/data/olympichighlights`
- **Contents:** 20 full-length broadcast finals (~10.2 h, 938 highlight events, 137 athletes) spanning High Jump, Long Jump, Javelin, and Pole Vault with temporal segment labels (`HL`, `UN`, `NHL`) and athlete identities.
- **License & Restrictions:** Public research benchmark; YouTube broadcast footage subject to standard academic fair-use/platform terms.
- **Manual Access Steps:** Download the metadata & annotations package (`videos.csv`, event logs), download/trim the 5 Long Jump and 5 High Jump finals, transcribe broadcast scoreboard distances/bar heights manually into `data/real_world_manifest_template.csv` (marking `consent_verified=true` only where permitted), and run `python scripts/prepare_real_world_dataset.py`.

## 3. SportsPose Dataset (Technical University of Denmark)
- **Project & Access URL:** `https://christianingwersen.github.io/SportsPose/` | `https://christianingwersen.github.io/SportsPose/download.html` | GitHub: `https://github.com/ChristianIngwersen/SportsPose` | DOI: `10.11583/dtu.29382803`
- **Contents:** >176,000 3D poses (~1.5M frames) from 24 subjects across 7 camera views and 5 sports (Soccer, Tennis, Jump, Baseball Pitch, Volleyball), validated against optical mocap (MPJPE = 34.5 mm).
- **License & Restrictions:** Strictly **academic use** via request form on `download.html`.
- **Manual Access Steps:** Submit the academic access request at `download.html`, read and accept the license, and use the `Jump` sequences to validate **3D joint-angle & landmark accuracy** (not long/high jump distance).

## 4. AthletePose3D (CVPRW 2025)
- **Paper:** `https://openaccess.thecvf.com/content/CVPR2025W/CVSPORTS/papers/Yeung_AthletePose3D_A_Benchmark_Dataset_for_3D_Human_Pose_Estimation_and_Kinematic_Validation_in_Athletic_Movements_CVPRW_2025_paper.pdf`
- **Repository Status:** Toolkit present in `datasetsml/AthletePose3D-main/` (1.3M frames, 165k postures across 12 sports in full dataset); actual `.npy`/`.pkl` pose files require separate license download per `datasetsml/AthletePose3D-main/license/README.md`.

