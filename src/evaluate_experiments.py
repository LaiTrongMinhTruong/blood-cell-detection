"""
Mục 2.2: Thực nghiệm & Thu thập Kết quả Đánh giá Khoa học Toàn diện (Cross-Domain v2 — Bản Chốt)
Phụ trách: Lại Trọng Minh Trường (21110934)

Thực thi 4 nhóm thực nghiệm định lượng trên hệ thống Cross-Domain v2 (3 bệnh viện: PBC, Raabin, Matek — 40,155 ảnh):
  - Exp A: Chất lượng Tiền xử lý ảnh trên 600 ảnh phân tầng 3 bệnh viện (200 PBC + 200 Raabin + 200 Matek):
           PSNR (dB), SSIM, Shannon Entropy, RMS Contrast & Độ lệch quang học nền huyết tương liên bệnh viện (ΔRGB, ΔE*ab).
  - Exp B: Tổng hợp độ đo phân loại chính thức (Accuracy, Precision, Recall, Macro-F1, Per-Class F1/Recall) của
           4 mô hình chốt v2 trên 14,743 ảnh Unseen Matek & bảng lộ trình tiến hóa 4 chặng (BCCD ML -> BCCD CNN -> v1 -> v2).
  - Exp C: Suy luận thực tế từ 4 file trọng số chốt trong `models/` trên tập con phân tầng Matek (mặc định 800 ảnh = 200/lớp;
           hỗ trợ `--full` cho toàn bộ 14,743 ảnh trên GPU) để thu xác suất, tính ROC-AUC & PR-AP và vẽ biểu đồ 300 DPI.
  - Exp D: Benchmark tốc độ xử lý & thông lượng thực tế (Latency ms/ảnh & Throughput FPS) cho từng bước Physics-DIP v2
           và từng mô hình chốt End-to-End (có/không 3× Flip TTA).

Đầu ra:
  - Bảng CSV & metrics_summary.json tại `outputs/experiments_2_2/`
  - 4 biểu đồ 300 DPI tại `outputs/figures/06_evaluation_2_2/`
"""

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.adaptive_preprocessing import (
    auto_clean_borders,
    extract_physics_dip_cnn_img,
    gentle_unsharp_mask,
    plasma_white_balance,
    reinhard_color_normalize,
)
from src.baseline_ml import WBC_CLASSES, extract_raw_features
from src.dl_models import (
    get_eval_transform,
    load_dl_checkpoint,
    load_reinhard_ref_stats,
    preprocess_for_dl,
)
from src.preprocessing import apply_clahe_lab, denoise_image, extract_plasma_bg_mask

LABEL_TO_IDX = {c: i for i, c in enumerate(WBC_CLASSES)}


# ---------------------------------------------------------------------------
# Helpers đo chất lượng ảnh & độ đồng nhất quang học liên bệnh viện
# ---------------------------------------------------------------------------
def _shannon_entropy(gray: np.ndarray) -> float:
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    probs = hist / max(float(hist.sum()), 1.0)
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


def _measure_img_pair(ref_bgr: np.ndarray, proc_bgr: np.ndarray) -> dict:
    psnr = float(peak_signal_noise_ratio(ref_bgr, proc_bgr, data_range=255))
    ssim = float(structural_similarity(ref_bgr, proc_bgr, channel_axis=2, data_range=255))
    g_ref = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
    g_prc = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2GRAY)
    ent_ref, ent_prc = _shannon_entropy(g_ref), _shannon_entropy(g_prc)
    rms_ref, rms_prc = float(g_ref.std()), float(g_prc.std())
    return {
        "psnr": psnr,
        "ssim": ssim,
        "entropy": ent_prc,
        "entropy_gain": ent_prc - ent_ref,
        "rms": rms_prc,
        "rms_gain": rms_prc - rms_ref,
    }


def _plasma_stats(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Trả về trung vị (RGB, CIE-Lab chuẩn [L*:0-100, a*:-128..127, b*:-128..127]) của nền huyết tương."""
    bg_mask, med_rgb = extract_plasma_bg_mask(img_bgr)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    med_lab_cv = np.median(lab[bg_mask], axis=0)
    med_lab_std = np.array(
        [med_lab_cv[0] * (100.0 / 255.0), med_lab_cv[1] - 128.0, med_lab_cv[2] - 128.0],
        dtype=np.float32,
    )
    return med_rgb.astype(np.float32), med_lab_std


# ---------------------------------------------------------------------------
# EXP A: Đánh giá định lượng Tiền xử lý ảnh trên 3 bệnh viện (600 ảnh)
# ---------------------------------------------------------------------------
def run_exp_a_enhancement(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    out_dir: Path,
    fig_dir: Path,
    per_source_class: int = 50,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n=== [EXP A] Đánh giá chất lượng Tiền xử lý trên 600 ảnh (PBC + Raabin + Matek) ===")
    df_all = pd.concat([df_train, df_test], ignore_index=True)
    ref_stats = load_reinhard_ref_stats()

    samples = []
    for src in ["PBC", "Raabin", "Matek"]:
        for cls in WBC_CLASSES:
            sub = df_all[(df_all["source"] == src) & (df_all["label"] == cls)]
            take = sub.sample(n=min(per_source_class, len(sub)), random_state=42)
            for p in take["filepath"]:
                im = cv2.imread(p)
                if im is not None:
                    samples.append((src, cls, im))

    # Resize chuẩn 224×224 để so sánh PSNR/SSIM công bằng trên cùng hệ tọa độ không gian
    raw_224 = [
        (src, cls, cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA if min(im.shape[:2]) > 224 else cv2.INTER_CUBIC))
        for src, cls, im in samples
    ]

    def _to_224(im):
        return cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA if min(im.shape[:2]) > 224 else cv2.INTER_CUBIC)

    method_specs = [
        ("0. Ảnh gốc (Raw 224×224)", lambda im: _to_224(im)),
        ("1. Gaussian Blur (5×5)", lambda im: _to_224(denoise_image(im, "gaussian"))),
        ("2. Bilateral Filter (d=7)", lambda im: _to_224(denoise_image(im, "bilateral"))),
        ("3. v1 Basic DIP (Bilateral + CLAHE 2.0)", lambda im: _to_224(apply_clahe_lab(denoise_image(im, "bilateral"), clip_limit=2.0))),
        ("4. v1 Adaptive (Reinhard + Light CLAHE 1.5)", lambda im: _to_224(apply_clahe_lab(reinhard_color_normalize(im, ref_stats=ref_stats, strength=0.85), clip_limit=1.5))),
        ("5. Beer–Lambert Plasma WB (s=0.85)", lambda im: extract_physics_dip_cnn_img(im, out_size=224, wb_strength=0.85, sharpen_amount=0.0)),
        ("6. v2 Physics-DIP Chốt (WB + Unsharp ★)", lambda im: extract_physics_dip_cnn_img(im, out_size=224, wb_strength=0.85, sharpen_amount=0.35)),
    ]

    rows = []
    hospital_conv_rows = []

    for m_name, fn in method_specs:
        is_raw = m_name.startswith("0.")

        def _eval_one(item_orig, item_ref):
            src, _, im_orig = item_orig
            _, _, im_ref = item_ref
            proc = fn(im_orig)
            if not is_raw:
                met = _measure_img_pair(im_ref, proc)
            else:
                g = cv2.cvtColor(proc, cv2.COLOR_BGR2GRAY)
                met = {
                    "psnr": None,
                    "ssim": None,
                    "entropy": _shannon_entropy(g),
                    "entropy_gain": 0.0,
                    "rms": float(g.std()),
                    "rms_gain": 0.0,
                }
            p_rgb, p_lab = _plasma_stats(proc)
            return src, met, p_rgb, p_lab

        results = Parallel(n_jobs=-1, backend="threading")(
            delayed(_eval_one)(o, r) for o, r in zip(samples, raw_224)
        )

        psnrs, ssims, ents, ent_gains, rmss, rms_gains = [], [], [], [], [], []
        by_src_rgb = {"PBC": [], "Raabin": [], "Matek": []}
        by_src_lab = {"PBC": [], "Raabin": [], "Matek": []}

        for src, met, p_rgb, p_lab in results:
            if met["psnr"] is not None:
                psnrs.append(met["psnr"])
                ssims.append(met["ssim"])
            ents.append(met["entropy"])
            ent_gains.append(met["entropy_gain"])
            rmss.append(met["rms"])
            rms_gains.append(met["rms_gain"])
            by_src_rgb[src].append(p_rgb)
            by_src_lab[src].append(p_lab)

        mean_rgb = {s: np.mean(by_src_rgb[s], axis=0) for s in ["PBC", "Raabin", "Matek"]}
        mean_lab = {s: np.mean(by_src_lab[s], axis=0) for s in ["PBC", "Raabin", "Matek"]}

        pairs = [("PBC", "Raabin"), ("PBC", "Matek"), ("Raabin", "Matek")]
        inter_rgb_dist = float(np.mean([np.linalg.norm(mean_rgb[a] - mean_rgb[b]) for a, b in pairs]))
        inter_lab_de = float(np.mean([np.linalg.norm(mean_lab[a] - mean_lab[b]) for a, b in pairs]))

        rows.append({
            "Method": m_name,
            "Num_Images": len(samples),
            "PSNR_dB": round(float(np.mean(psnrs)), 2) if psnrs else None,
            "PSNR_Std": round(float(np.std(psnrs)), 2) if psnrs else None,
            "SSIM": round(float(np.mean(ssims)), 4) if ssims else None,
            "SSIM_Std": round(float(np.std(ssims)), 4) if ssims else None,
            "Entropy_bits": round(float(np.mean(ents)), 3),
            "Entropy_Gain": round(float(np.mean(ent_gains)), 4),
            "RMS_Contrast": round(float(np.mean(rmss)), 2),
            "RMS_Gain": round(float(np.mean(rms_gains)), 2),
            "InterHospital_Plasma_dRGB": round(inter_rgb_dist, 2),
            "InterHospital_Plasma_dE": round(inter_lab_de, 2),
        })

        if m_name.startswith(("0.", "4.", "6.")):
            for s in ["PBC", "Raabin", "Matek"]:
                r_m, g_m, b_m = mean_rgb[s]
                l_m, a_m, bb_m = mean_lab[s]
                hospital_conv_rows.append({
                    "Method": m_name,
                    "Hospital": s,
                    "Plasma_R": round(float(r_m), 1),
                    "Plasma_G": round(float(g_m), 1),
                    "Plasma_B": round(float(b_m), 1),
                    "Plasma_L_star": round(float(l_m), 2),
                    "Plasma_a_star": round(float(a_m), 2),
                    "Plasma_b_star": round(float(bb_m), 2),
                })

    df_enh = pd.DataFrame(rows)
    df_conv = pd.DataFrame(hospital_conv_rows)
    df_enh.to_csv(out_dir / "table_enhancement_v2.csv", index=False)
    df_conv.to_csv(out_dir / "table_hospital_plasma_convergence.csv", index=False)
    print(df_enh.to_string(index=False))

    # Biểu đồ 1: PSNR/SSIM & Sự suy giảm Độ lệch quang học liên bệnh viện ΔE*ab
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.5))
    short_labels = [
        "Raw",
        "Gaussian\n(5×5)",
        "Bilateral\n(d=7)",
        "v1 Basic\n(Bil+CLAHE)",
        "v1 Adaptive\n(Reinhard)",
        "Plasma WB\n(s=0.85)",
        "v2 Physics-DIP\n(WB+Unsharp ★)",
    ]

    # Panel trái: Độ lệch màu nền huyết tương ΔE*ab giữa 3 bệnh viện (càng thấp càng đồng nhất!)
    de_vals = df_enh["InterHospital_Plasma_dE"].values
    bar_cols = ["#94a3b8", "#94a3b8", "#94a3b8", "#f59e0b", "#fb923c", "#0ea5e9", "#0d9488"]
    bars1 = ax1.bar(short_labels, de_vals, color=bar_cols, width=0.58)
    for b, v in zip(bars1, de_vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.2f}", ha="center", fontsize=8.8, fontweight="bold")
    ax1.tick_params(axis="x", labelsize=8.4)
    ax1.set_title("Độ lệch quang học nền huyết tương giữa 3 Bệnh viện (ΔE*ab ↓)", fontsize=11.2, fontweight="bold")
    ax1.set_ylabel("Khoảng cách màu trung bình ΔE*ab (Càng thấp càng tốt)")
    ax1.set_ylim(0, max(de_vals) * 1.18)
    ax1.grid(axis="y", alpha=0.3)

    # Panel phải: SSIM & PSNR (bỏ dòng Raw)
    df_sub = df_enh.iloc[1:].reset_index(drop=True)
    sub_lbls = short_labels[1:]
    x = np.arange(len(sub_lbls))
    ax2_twin = ax2.twinx()
    b_psnr = ax2.bar(x - 0.18, df_sub["PSNR_dB"], width=0.34, color="#3b82f6", alpha=0.88, label="PSNR (dB)")
    b_ssim = ax2_twin.bar(x + 0.18, df_sub["SSIM"], width=0.34, color="#10b981", alpha=0.88, label="SSIM (0–1)")
    for b, v in zip(b_psnr, df_sub["PSNR_dB"]):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", fontsize=8.2, color="#1d4ed8", fontweight="bold")
    for b, v in zip(b_ssim, df_sub["SSIM"]):
        ax2_twin.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", fontsize=8.2, color="#047857", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(sub_lbls, fontsize=8.8)
    ax2.set_ylabel("PSNR (dB)", color="#1d4ed8")
    ax2_twin.set_ylabel("SSIM", color="#047857")
    ax2.set_ylim(0, max(df_sub["PSNR_dB"]) * 1.18)
    ax2_twin.set_ylim(0, 1.12)
    ax2.set_title("Độ bảo toàn cấu trúc (SSIM) & Tỉ số tín hiệu/nhiễu (PSNR) trên 600 ảnh", fontsize=11.2, fontweight="bold")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.6)
    ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(fig_dir / "exp_2_2_preprocessing_metrics.png", dpi=300, bbox_inches="tight")
    plt.close()
    return df_enh, df_conv


# ---------------------------------------------------------------------------
# EXP B: Tổng hợp Độ đo Phân loại Chính thức 4 Mô hình Chốt (14,743 ảnh Matek)
# ---------------------------------------------------------------------------
def run_exp_b_official_classification(out_dir: Path, fig_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    print("\n=== [EXP B] Tổng hợp kết quả Phân loại Chính thức trên 14,743 ảnh Unseen Matek ===")
    v2_json = json.loads((PROJECT_ROOT / "outputs" / "colab_crossdomain_4stages_metrics.json").read_text(encoding="utf-8"))
    v1_json = json.loads((PROJECT_ROOT / "outputs" / "colab_crossdomain_4stages_metrics_v1.json").read_text(encoding="utf-8"))
    ml_bccd = json.loads((PROJECT_ROOT / "outputs" / "baseline_ml_metrics.json").read_text(encoding="utf-8"))
    dl_bccd = json.loads((PROJECT_ROOT / "outputs" / "colab_wbc_metrics.json").read_text(encoding="utf-8"))

    # 1. Bảng 4 mô hình chốt v2
    stage_rows = []
    per_class_rows = []
    matek_support = {"EOSINOPHIL": 424, "LYMPHOCYTE": 3937, "MONOCYTE": 1789, "NEUTROPHIL": 8593}

    for key, info in v2_json.items():
        stage_rows.append({
            "Model_Key": key,
            "Stage_Model": info["stage"],
            "Val_Acc_PBC_Raabin": round(info["val_accuracy_pbc_raabin"] * 100, 2),
            "Matek_Test_Acc": round(info["matek_test_accuracy"] * 100, 2),
            "Matek_Precision_Macro": round(info["matek_precision_macro"] * 100, 2),
            "Matek_Recall_Macro": round(info["matek_recall_macro"] * 100, 2),
            "Matek_F1_Macro": round(info["matek_f1_macro"] * 100, 2),
            "EOS_F1": round(info["per_class_f1"]["EOSINOPHIL"] * 100, 2),
            "LYM_F1": round(info["per_class_f1"]["LYMPHOCYTE"] * 100, 2),
            "MON_F1": round(info["per_class_f1"]["MONOCYTE"] * 100, 2),
            "NEU_F1": round(info["per_class_f1"]["NEUTROPHIL"] * 100, 2),
            "Train_Minutes_T4": info["train_minutes"],
        })
        for cls in WBC_CLASSES:
            per_class_rows.append({
                "Model_Key": key,
                "Stage_Model": info["stage"],
                "Class": cls,
                "F1_Pct": round(info["per_class_f1"][cls] * 100, 2),
                "Recall_Pct": round(info["per_class_recall"][cls] * 100, 2),
                "Support_Matek": matek_support[cls],
            })

    df_4stages = pd.DataFrame(stage_rows)
    df_per_cls = pd.DataFrame(per_class_rows)
    df_4stages.to_csv(out_dir / "table_classification_v2_4stages.csv", index=False)
    df_per_cls.to_csv(out_dir / "table_per_class_metrics_v2.csv", index=False)

    # 2. Bảng tiến hóa 4 chặng nghiên cứu của nhóm
    evo_rows = [
        {
            "Phase": "Chặng 1a — ML truyền thống (Raw)",
            "Dataset_Protocol": "BCCD Kaggle (2,487 Test)",
            "Model": "SVM / RF (346-feat Raw)",
            "Test_Acc_Pct": round(ml_bccd["RF_Raw"]["accuracy"] * 100, 2),
            "Macro_F1_Pct": round(ml_bccd["RF_Raw"]["f1_macro"] * 100, 2),
            "Key_Finding": "Không hiệu quả trên ảnh thô, cần chuyển sang DIP & Deep Learning",
        },
        {
            "Phase": "Chặng 1b — ML truyền thống (DIP)",
            "Dataset_Protocol": "BCCD Kaggle (2,487 Test)",
            "Model": "SVM (Bilateral + CLAHE + ROI)",
            "Test_Acc_Pct": round(ml_bccd["SVM_Preprocessed"]["accuracy"] * 100, 2),
            "Macro_F1_Pct": round(ml_bccd["SVM_Preprocessed"]["f1_macro"] * 100, 2),
            "Key_Finding": "Cải thiện mạnh (+28.4%) nhưng trần ML cổ điển vẫn dừng dưới 70%",
        },
        {
            "Phase": "Chặng 2 — Deep Learning trên BCCD",
            "Dataset_Protocol": "BCCD Kaggle (2,487 Test)",
            "Model": "ResNet50 / MobileNetV2",
            "Test_Acc_Pct": round(dl_bccd["mobilenetv2_raw"]["accuracy"] * 100, 2),
            "Macro_F1_Pct": round(dl_bccd["mobilenetv2_raw"]["f1_macro"] * 100, 2),
            "Key_Finding": "BCCD chỉ nhân bản xoay từ ~348 tế bào gốc & có lỗi nhãn, kết quả không ổn định",
        },
        {
            "Phase": "Chặng 3 — Cross-Domain v1 (Reinhard+CLAHE)",
            "Dataset_Protocol": "PBC+Raabin -> Unseen Matek (14,743)",
            "Model": "ResNet50+CBAM (Reinhard + CLAHE + ROI)",
            "Test_Acc_Pct": round(v1_json["stage3_resnet50_cbam_adaptive"]["matek_test_accuracy"] * 100, 2),
            "Macro_F1_Pct": round(v1_json["stage3_resnet50_cbam_adaptive"]["matek_f1_macro"] * 100, 2),
            "Key_Finding": "Đánh giá khách quan nhưng Reinhard/CLAHE làm tối nền & tụt F1 Monocyte (60.85%)",
        },
        {
            "Phase": "Chặng 4a — Cross-Domain v2 (Raw Baseline)",
            "Dataset_Protocol": "PBC+Raabin -> Unseen Matek (14,743)",
            "Model": "ResNet50 Raw (Bậc 1b)",
            "Test_Acc_Pct": round(v2_json["stage1_resnet50_raw"]["matek_test_accuracy"] * 100, 2),
            "Macro_F1_Pct": round(v2_json["stage1_resnet50_raw"]["matek_f1_macro"] * 100, 2),
            "Key_Finding": "Mốc đối chiếu CNN chuẩn không xử lý ảnh trên bệnh viện Đức",
        },
        {
            "Phase": "Chặng 4b ★ — Cross-Domain v2 (CHỐT ỨNG DỤNG)",
            "Dataset_Protocol": "PBC+Raabin -> Unseen Matek (14,743)",
            "Model": "ResNet50+CBAM (Physics-DIP + Stain-Aug + TTA)",
            "Test_Acc_Pct": round(v2_json["stage3_resnet50_cbam_physics"]["matek_test_accuracy"] * 100, 2),
            "Macro_F1_Pct": round(v2_json["stage3_resnet50_cbam_physics"]["matek_f1_macro"] * 100, 2),
            "Key_Finding": "Vượt trội mọi mốc (+1.77% Acc, +2.84% Macro-F1, 96.64% EOS F1) — chốt làm ứng dụng",
        },
    ]
    df_evo = pd.DataFrame(evo_rows)
    df_evo.to_csv(out_dir / "table_evolution_4phases.csv", index=False)
    print(df_4stages[["Stage_Model", "Val_Acc_PBC_Raabin", "Matek_Test_Acc", "Matek_F1_Macro", "EOS_F1", "MON_F1"]].to_string(index=False))

    # Biểu đồ 2: So sánh F1-Score từng dòng Bạch cầu giữa 4 mô hình chốt v2
    fig, ax = plt.subplots(figsize=(12.2, 5.5))
    x = np.arange(len(WBC_CLASSES))
    w = 0.19
    model_specs = [
        ("stage1_ml_raw", "Bậc 1a — ML Raw (31.85% Acc)", "#ef4444"),
        ("stage1_resnet50_raw", "Bậc 1b — ResNet50 Raw (91.34% Acc)", "#f59e0b"),
        ("stage2_resnet50_physics_dip", "Bậc 2 — ResNet50 Physics-DIP (90.86% Acc)", "#0ea5e9"),
        ("stage3_resnet50_cbam_physics", "Bậc 3b ★ — ResNet50+CBAM Physics-DIP+TTA (93.11% Acc)", "#0d9488"),
    ]
    for idx, (m_key, m_lbl, col) in enumerate(model_specs):
        vals = [v2_json[m_key]["per_class_f1"][c] * 100.0 for c in WBC_CLASSES]
        bars = ax.bar(x + (idx - 1.5) * w, vals, width=w, label=m_lbl, color=col)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", fontsize=8.0, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n(n={matek_support[c]:,})" for c in WBC_CLASSES], fontsize=10.0, fontweight="bold")
    ax.set_ylabel("F1-Score trên Unseen Matek (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Mục 2.2 — So sánh F1-Score từng dòng Bạch cầu của 4 Mô hình Chốt trên Matek (14,743 ảnh)", fontsize=12.0, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.8)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "exp_2_2_per_class_f1_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()
    return df_4stages, df_per_cls, df_evo


# ---------------------------------------------------------------------------
# EXP C: Suy luận thật thu xác suất, ROC-AUC & PR-AP trên Matek
# ---------------------------------------------------------------------------
class _EvalImgDataset(Dataset):
    def __init__(self, paths: list[str], mode: str):
        self.paths = paths
        self.mode = mode
        self.tf = get_eval_transform()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        im = cv2.imread(self.paths[idx])
        if im is None:
            im = np.zeros((224, 224, 3), dtype=np.uint8)
        proc = preprocess_for_dl(im, mode=self.mode)
        rgb = cv2.cvtColor(proc, cv2.COLOR_BGR2RGB)
        return self.tf(rgb)


@torch.no_grad()
def _infer_cnn_probs(ckpt_path: Path, paths: list[str], use_tta: bool = False, batch_size: int = 32) -> np.ndarray:
    model, _, mode, _, device = load_dl_checkpoint(ckpt_path)
    ds = _EvalImgDataset(paths, mode=mode)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=min(4, os.cpu_count() or 2))
    probs_all = []
    for xb in loader:
        xb = xb.to(device)
        p = torch.softmax(model(xb), dim=1)
        if use_tta:
            p = (
                p
                + torch.softmax(model(torch.flip(xb, dims=[3])), dim=1)
                + torch.softmax(model(torch.flip(xb, dims=[2])), dim=1)
            ) / 3.0
        probs_all.append(p.cpu().numpy())
    return np.vstack(probs_all).astype(np.float32)


def _load_histgb_joblib(path: Path):
    """Nạp model HistGradientBoosting (.joblib) kèm shim tương thích sklearn 1.6 -> 1.9+."""
    try:
        import sklearn._loss._loss as _sk_loss
        sys.modules.setdefault("_loss", _sk_loss)
    except Exception:
        pass
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return joblib.load(path)


def _extract_raw_feat_path(path: str) -> np.ndarray:
    im = cv2.imread(path)
    if im is None:
        return np.zeros(346, dtype=np.float32)
    return np.nan_to_num(extract_raw_features(im)).astype(np.float32)


def run_exp_c_roc_pr(
    df_test: pd.DataFrame,
    out_dir: Path,
    fig_dir: Path,
    roc_samples: int = 800,
    run_full: bool = False,
) -> pd.DataFrame:
    if run_full or roc_samples >= len(df_test):
        df_sub = df_test.reset_index(drop=True)
    else:
        per_cls = max(1, roc_samples // len(WBC_CLASSES))
        parts = []
        for cls in WBC_CLASSES:
            g = df_test[df_test["label"] == cls]
            parts.append(g.sample(n=min(per_cls, len(g)), random_state=42))
        df_sub = pd.concat(parts, ignore_index=True)

    print(f"\n=== [EXP C] Suy luận thực tế 4 Mô hình Chốt trên {len(df_sub):,} ảnh Matek (ROC-AUC & PR-AP) ===")
    paths = df_sub["filepath"].tolist()
    y_true = df_sub["label"].map(LABEL_TO_IDX).values
    y_bin = label_binarize(y_true, classes=[0, 1, 2, 3])
    models_dir = PROJECT_ROOT / "models"

    probs_dict = {}

    # 1a. ML Raw
    t0 = time.perf_counter()
    ml_bundle = _load_histgb_joblib(models_dir / "crossdomain_stage1_ml_raw.joblib")
    ml_clf = ml_bundle["model"] if isinstance(ml_bundle, dict) else ml_bundle
    feats = np.vstack(Parallel(n_jobs=-1, backend="loky")(delayed(_extract_raw_feat_path)(p) for p in paths))
    probs_dict["stage1_ml_raw"] = ml_clf.predict_proba(feats).astype(np.float32)
    print(f"  [1a ML Raw] xong trong {time.perf_counter() - t0:.1f}s")

    # 1b. ResNet50 Raw
    t0 = time.perf_counter()
    probs_dict["stage1_resnet50_raw"] = _infer_cnn_probs(
        models_dir / "crossdomain_stage1_resnet50_raw.pth", paths, use_tta=False
    )
    print(f"  [1b ResNet50 Raw] xong trong {time.perf_counter() - t0:.1f}s")

    # 2. ResNet50 Physics-DIP
    t0 = time.perf_counter()
    probs_dict["stage2_resnet50_physics_dip"] = _infer_cnn_probs(
        models_dir / "crossdomain_stage2_resnet50_basic_dip.pth", paths, use_tta=False
    )
    print(f"  [2 ResNet50 Physics-DIP] xong trong {time.perf_counter() - t0:.1f}s")

    # 3b. ResNet50+CBAM Physics-DIP + 3× TTA
    t0 = time.perf_counter()
    probs_dict["stage3_resnet50_cbam_physics"] = _infer_cnn_probs(
        models_dir / "crossdomain_stage3_resnet50_cbam_adaptive.pth", paths, use_tta=True
    )
    print(f"  [3b ResNet50+CBAM Physics-DIP + TTA] xong trong {time.perf_counter() - t0:.1f}s")

    np.savez_compressed(out_dir / "matek_sample_probs_v2.npz", y_true=y_true, **probs_dict)

    stage_names = {
        "stage1_ml_raw": "Bậc 1a — ML Raw (346-feat)",
        "stage1_resnet50_raw": "Bậc 1b — ResNet50 Raw",
        "stage2_resnet50_physics_dip": "Bậc 2 — ResNet50 Physics-DIP",
        "stage3_resnet50_cbam_physics": "Bậc 3b ★ — ResNet50+CBAM Physics-DIP + TTA",
    }

    rows = []
    for k, probs in probs_dict.items():
        preds = probs.argmax(axis=1)
        aucs = [roc_auc_score(y_bin[:, i], probs[:, i]) for i in range(4)]
        aps = [average_precision_score(y_bin[:, i], probs[:, i]) for i in range(4)]
        rows.append({
            "Model_Key": k,
            "Stage_Model": stage_names[k],
            "Eval_Samples": int(len(y_true)),
            "Sample_Acc_Pct": round(accuracy_score(y_true, preds) * 100, 2),
            "Sample_Macro_F1_Pct": round(f1_score(y_true, preds, average="macro") * 100, 2),
            "Macro_ROC_AUC": round(float(np.mean(aucs)), 4),
            "Macro_PR_AP": round(float(np.mean(aps)), 4),
            "EOS_AUC": round(float(aucs[0]), 4),
            "LYM_AUC": round(float(aucs[1]), 4),
            "MON_AUC": round(float(aucs[2]), 4),
            "NEU_AUC": round(float(aucs[3]), 4),
            "EOS_AP": round(float(aps[0]), 4),
            "LYM_AP": round(float(aps[1]), 4),
            "MON_AP": round(float(aps[2]), 4),
            "NEU_AP": round(float(aps[3]), 4),
        })

    df_roc = pd.DataFrame(rows)
    df_roc.to_csv(out_dir / "table_roc_pr_v2.csv", index=False)
    print(df_roc[["Stage_Model", "Sample_Acc_Pct", "Macro_ROC_AUC", "Macro_PR_AP"]].to_string(index=False))

    # Biểu đồ 3: 3 panel — ROC 4 lớp (Bậc 3b ★) | PR 4 lớp (Bậc 3b ★) | Macro-ROC đối sánh 4 bậc
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.2, 5.2))
    cls_colors = ["#e11d48", "#4f46e5", "#0d9488", "#d97706"]
    best_probs = probs_dict["stage3_resnet50_cbam_physics"]

    for i, (cname, col) in enumerate(zip(WBC_CLASSES, cls_colors)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], best_probs[:, i])
        auc_v = roc_auc_score(y_bin[:, i], best_probs[:, i])
        ax1.plot(fpr, tpr, color=col, lw=2.2, label=f"{cname} (AUC={auc_v:.4f})")

        prec_c, rec_c, _ = precision_recall_curve(y_bin[:, i], best_probs[:, i])
        ap_v = average_precision_score(y_bin[:, i], best_probs[:, i])
        ax2.plot(rec_c, prec_c, color=col, lw=2.2, label=f"{cname} (AP={ap_v:.4f})")

    ax1.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.45)
    ax1.set_title(f"ROC Curve theo Lớp — Bậc 3b ★\n(Matek n={len(y_true):,} ảnh phân tầng)", fontsize=10.8, fontweight="bold")
    ax1.set_xlabel("False Positive Rate (FPR)")
    ax1.set_ylabel("True Positive Rate (TPR)")
    ax1.legend(loc="lower right", fontsize=8.4)
    ax1.grid(True, alpha=0.3)

    ax2.set_title(f"Precision–Recall Curve — Bậc 3b ★\n(Matek n={len(y_true):,} ảnh phân tầng)", fontsize=10.8, fontweight="bold")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.legend(loc="lower left", fontsize=8.4)
    ax2.grid(True, alpha=0.3)

    # Macro-average ROC của 4 bậc mô hình
    grid_fpr = np.linspace(0, 1, 200)
    stage_colors = [
        ("stage1_ml_raw", "#ef4444", "--"),
        ("stage1_resnet50_raw", "#f59e0b", "-."),
        ("stage2_resnet50_physics_dip", "#0ea5e9", ":"),
        ("stage3_resnet50_cbam_physics", "#0d9488", "-"),
    ]
    for k, col, ls in stage_colors:
        pr = probs_dict[k]
        mean_tpr = np.zeros_like(grid_fpr)
        for i in range(4):
            fpr_i, tpr_i, _ = roc_curve(y_bin[:, i], pr[:, i])
            mean_tpr += np.interp(grid_fpr, fpr_i, tpr_i)
        mean_tpr /= 4.0
        m_auc = float(df_roc.loc[df_roc["Model_Key"] == k, "Macro_ROC_AUC"].values[0])
        ax3.plot(grid_fpr, mean_tpr, color=col, ls=ls, lw=2.4 if k == "stage3_resnet50_cbam_physics" else 1.8,
                 label=f"{stage_names[k].split('—')[0].strip()} (AUC={m_auc:.4f})")

    ax3.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.45)
    ax3.set_title("So sánh Macro-ROC 4 Mô hình Chốt v2", fontsize=10.8, fontweight="bold")
    ax3.set_xlabel("False Positive Rate (FPR)")
    ax3.set_ylabel("Macro-Average TPR")
    ax3.legend(loc="lower right", fontsize=8.4)
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(fig_dir / "exp_2_2_roc_pr_curves_v2.png", dpi=300, bbox_inches="tight")
    plt.close()
    return df_roc


# ---------------------------------------------------------------------------
# EXP D: Benchmark Tốc độ Xử lý & Thông lượng thực tế (Latency ms/ảnh & FPS)
# ---------------------------------------------------------------------------
def run_exp_d_speed(df_test: pd.DataFrame, out_dir: Path, fig_dir: Path, num_imgs: int = 50) -> pd.DataFrame:
    print(f"\n=== [EXP D] Benchmark Tốc độ Xử lý (Latency ms/ảnh & FPS) trên {num_imgs} ảnh Matek (CPU) ===")
    sample_imgs = []
    for p in df_test["filepath"].iloc[: num_imgs * 2]:
        im = cv2.imread(p)
        if im is not None:
            sample_imgs.append(im)
        if len(sample_imgs) >= num_imgs:
            break

    models_dir = PROJECT_ROOT / "models"
    ml_bundle = _load_histgb_joblib(models_dir / "crossdomain_stage1_ml_raw.joblib")
    ml_clf = ml_bundle["model"] if isinstance(ml_bundle, dict) else ml_bundle
    m_1b, _, _, _, dev = load_dl_checkpoint(models_dir / "crossdomain_stage1_resnet50_raw.pth")
    m_2, _, _, _, _ = load_dl_checkpoint(models_dir / "crossdomain_stage2_resnet50_basic_dip.pth")
    m_3b, _, _, _, _ = load_dl_checkpoint(models_dir / "crossdomain_stage3_resnet50_cbam_adaptive.pth")
    eval_tf = get_eval_transform()

    def _bench(fn, imgs):
        # Warmup 3 ảnh
        for im in imgs[:3]:
            fn(im)
        t0 = time.perf_counter()
        for im in imgs:
            fn(im)
        dt = (time.perf_counter() - t0) / len(imgs)
        return round(dt * 1000.0, 2), round(1.0 / max(dt, 1e-9), 2)

    @torch.no_grad()
    def _run_cnn_e2e(model, im, mode, use_tta=False):
        proc = preprocess_for_dl(im, mode=mode)
        x = eval_tf(cv2.cvtColor(proc, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(dev)
        p = torch.softmax(model(x), dim=1)
        if use_tta:
            p = (p + torch.softmax(model(torch.flip(x, [3])), dim=1) + torch.softmax(model(torch.flip(x, [2])), dim=1)) / 3.0
        return int(p.argmax(1).item())

    specs = [
        ("Tiền xử lý", "1. Auto Border Clean (2 ngưỡng trễ)", lambda im: auto_clean_borders(im)),
        ("Tiền xử lý", "2. Beer–Lambert Plasma WB", lambda im: plasma_white_balance(im, strength=0.85)),
        ("Tiền xử lý", "3. Gentle Unsharp Masking", lambda im: gentle_unsharp_mask(im, sigma=1.0, amount=0.35)),
        ("Tiền xử lý", "4. Full Physics-DIP v2 (224×224)", lambda im: extract_physics_dip_cnn_img(im, out_size=224)),
        ("End-to-End", "Bậc 1a — ML Raw (346-feat + HistGB)", lambda im: ml_clf.predict(np.nan_to_num(extract_raw_features(im)).reshape(1, -1))),
        ("End-to-End", "Bậc 1b — ResNet50 Raw", lambda im: _run_cnn_e2e(m_1b, im, "raw", False)),
        ("End-to-End", "Bậc 2 — ResNet50 Physics-DIP", lambda im: _run_cnn_e2e(m_2, im, "physics_dip", False)),
        ("End-to-End", "Bậc 3b — ResNet50+CBAM (Single-Pass)", lambda im: _run_cnn_e2e(m_3b, im, "physics_dip", False)),
        ("End-to-End", "Bậc 3b ★ — ResNet50+CBAM + 3× TTA", lambda im: _run_cnn_e2e(m_3b, im, "physics_dip", True)),
    ]

    rows = []
    for cat, name, fn in specs:
        ms, fps = _bench(fn, sample_imgs)
        rows.append({
            "Category": cat,
            "Component_or_Pipeline": name,
            "Device": str(dev).upper(),
            "Latency_ms_per_img": ms,
            "Throughput_FPS": fps,
        })

    df_spd = pd.DataFrame(rows)
    df_spd.to_csv(out_dir / "table_speed_fps_v2.csv", index=False)
    print(df_spd.to_string(index=False))

    # Biểu đồ 4: Latency & FPS (2 panel tách riêng Tiền xử lý vs End-to-End cho dễ đọc tỉ lệ)
    df_pre = df_spd[df_spd["Category"] == "Tiền xử lý"]
    df_e2e = df_spd[df_spd["Category"] == "End-to-End"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.0))

    b1 = ax1.barh(df_pre["Component_or_Pipeline"], df_pre["Latency_ms_per_img"], color=["#94a3b8", "#38bdf8", "#0ea5e9", "#0d9488"])
    for b, ms, fps in zip(b1, df_pre["Latency_ms_per_img"], df_pre["Throughput_FPS"]):
        ax1.text(ms + max(df_pre["Latency_ms_per_img"]) * 0.03, b.get_y() + b.get_height() / 2,
                 f"{ms:.2f} ms ({fps:.0f} FPS)", va="center", fontsize=8.8, fontweight="bold")
    ax1.set_xlim(0, max(df_pre["Latency_ms_per_img"]) * 1.42)
    ax1.set_xlabel("Độ trễ trung bình (ms / ảnh)")
    ax1.set_title("Chi phí thời gian từng bước Physics-DIP v2 (CPU)", fontsize=11.0, fontweight="bold")
    ax1.invert_yaxis()
    ax1.grid(axis="x", alpha=0.3)

    b2 = ax2.barh(df_e2e["Component_or_Pipeline"], df_e2e["Latency_ms_per_img"], color=["#ef4444", "#f59e0b", "#0ea5e9", "#14b8a6", "#0f766e"])
    for b, ms, fps in zip(b2, df_e2e["Latency_ms_per_img"], df_e2e["Throughput_FPS"]):
        ax2.text(ms + max(df_e2e["Latency_ms_per_img"]) * 0.025, b.get_y() + b.get_height() / 2,
                 f"{ms:.1f} ms ({fps:.1f} FPS)", va="center", fontsize=8.8, fontweight="bold")
    ax2.set_xlim(0, max(df_e2e["Latency_ms_per_img"]) * 1.38)
    ax2.set_xlabel("Độ trễ End-to-End trung bình (ms / ảnh)")
    ax2.set_title(f"Tốc độ Suy luận End-to-End 4 Mô hình Chốt ({str(dev).upper()})", fontsize=11.0, fontweight="bold")
    ax2.invert_yaxis()
    ax2.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(fig_dir / "exp_2_2_latency_fps_v2.png", dpi=300, bbox_inches="tight")
    plt.close()
    return df_spd


def main():
    parser = argparse.ArgumentParser(description="Thực nghiệm & Thu thập độ đo Mục 2.2 (Cross-Domain v2).")
    parser.add_argument("--roc-samples", type=int, default=800, help="Số ảnh Matek phân tầng để vẽ ROC/PR (mặc định 800 = 200/lớp).")
    parser.add_argument("--full", action="store_true", help="Chạy suy luận ROC/PR trên toàn bộ 14,743 ảnh Matek (khuyến nghị trên GPU).")
    parser.add_argument("--speed-imgs", type=int, default=50, help="Số ảnh benchmark Latency/FPS (mặc định 50).")
    args = parser.parse_args()

    out_dir = PROJECT_ROOT / "outputs" / "experiments_2_2"
    fig_dir = PROJECT_ROOT / "outputs" / "figures" / "06_evaluation_2_2"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df_train = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "crossdomain_train.csv")
    df_test = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "crossdomain_test_matek.csv")

    df_enh, df_conv = run_exp_a_enhancement(df_train, df_test, out_dir, fig_dir, per_source_class=50)
    df_4stages, df_per_cls, df_evo = run_exp_b_official_classification(out_dir, fig_dir)
    df_roc = run_exp_c_roc_pr(df_test, out_dir, fig_dir, roc_samples=args.roc_samples, run_full=args.full)
    df_spd = run_exp_d_speed(df_test, out_dir, fig_dir, num_imgs=args.speed_imgs)

    summary = {
        "protocol": "Cross-Domain v2 (Train/Val: PBC+Raabin 25,412 -> Unseen External Test: Matek 14,743)",
        "final_selected_model": "Bậc 3b — ResNet50+CBAM (Physics-DIP + Stain-Aug + 3× TTA)",
        "enhancement_metrics_600imgs": df_enh.to_dict(orient="records"),
        "hospital_plasma_convergence": df_conv.to_dict(orient="records"),
        "classification_4stages_official_14743": df_4stages.to_dict(orient="records"),
        "evolution_4phases": df_evo.to_dict(orient="records"),
        "roc_pr_sample_eval": df_roc.to_dict(orient="records"),
        "speed_benchmark": df_spd.to_dict(orient="records"),
    }
    (out_dir / "metrics_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nHoàn tất toàn bộ thực nghiệm Mục 2.2 (Cross-Domain v2)! Lưu tại: {out_dir} & {fig_dir}")


if __name__ == "__main__":
    main()
