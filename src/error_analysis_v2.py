"""
Mục 1.3 & 2.3 (Cross-Domain v2 — Unseen Matek / Munich AML-LMU):
Phân tích Kết quả Định lượng, Định tính, Failure Analysis & Grad-CAM cho mô hình chốt v2.

Phụ trách: Duy Luân (1.3, 2.3, 2.4, 3.2, 3.4)

Hỗ trợ 2 chế độ chạy an toàn đa nền tảng (Windows / Linux / Google Colab):
  1. Chế độ nhanh (mặc định khi máy chưa tải ảnh gốc Matek):
       python src/error_analysis_v2.py
     Đọc xác suất thực nghiệm từ `outputs/experiments_2_2/matek_sample_probs_v2.npz`
     (800 ảnh Matek phân tầng: 200 ảnh/lớp, random_state=42) của 4 mô hình chốt v2.
     Xuất ma trận nhầm lẫn đối sánh 1b vs 3b ★, bảng Top cặp lớp nhầm lẫn,
     phân bố độ tin cậy (Confidence), tỉ lệ lỗi từng lớp & báo cáo JSON/CSV v2.

  2. Chế độ đầy đủ kèm ảnh & Grad-CAM (khi máy đã tải Matek qua `src/download_multisource.py --sources matek`):
       python src/error_analysis_v2.py --with-images            # 800 ảnh phân tầng (nhanh)
       python src/error_analysis_v2.py --with-images --full     # toàn bộ 14,743 ảnh Matek (nên chạy trên GPU/Colab)
     Tự động ánh xạ đường dẫn CSV từ Linux sang Windows/Colab cục bộ, suy luận checkpoint
     `models/crossdomain_stage1_resnet50_raw.pth` vs `models/crossdomain_stage3_resnet50_cbam_adaptive.pth` (3× Flip TTA),
     và xuất thêm:
       - Grad-CAM Gallery 4 lớp (Mục 1.3): `outputs/figures/03_classification/gradcam_resnet50_cbam_v2_gallery.png`
       - Lưới ảnh dự đoán ĐÚNG kèm Physics-DIP & Grad-CAM (Mục 2.3)
       - Lưới ảnh dự đoán SAI (Failure Cases) kèm Physics-DIP, Grad-CAM & chẩn đoán nguyên nhân (Mục 2.3)
       - Bảng phân loại nguyên nhân gốc rễ định lượng (`table_failure_root_causes_v2.csv`)
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.adaptive_preprocessing import auto_clean_borders, extract_physics_dip_cnn_img
from src.baseline_ml import WBC_CLASSES
from src.dl_models import (
    compute_gradcam,
    get_eval_transform,
    load_dl_checkpoint,
    preprocess_for_dl,
)

LABEL_TO_IDX = {c: i for i, c in enumerate(WBC_CLASSES)}
CLASS_COLORS = {
    "EOSINOPHIL": "#e67e22",
    "LYMPHOCYTE": "#2ecc71",
    "MONOCYTE": "#9b59b6",
    "NEUTROPHIL": "#3498db",
}


# ---------------------------------------------------------------------------
# Helpers: Giải quyết đường dẫn đa nền tảng cho Matek CSV
# ---------------------------------------------------------------------------
def resolve_matek_filepath(raw_path: str, custom_data_dir: Path | None = None) -> Path | None:
    """Ánh xạ đường dẫn tuyệt đối (kể cả Linux cache từ máy khác) sang đường dẫn Matek cục bộ."""
    p = Path(raw_path)
    if p.exists():
        return p

    norm = raw_path.replace("\\", "/")
    rel_candidates = []
    for marker in ("AML-Cytomorphology-JPG/", "aml-cytomorphology-2/"):
        if marker in norm:
            rel_candidates.append(norm.split(marker, 1)[1])

    # Nếu không khớp marker chuẩn, thử lấy 2 thành phần cuối (VD: EOS/EOS_0001.jpg)
    parts = [s for s in norm.split("/") if s]
    if len(parts) >= 2:
        rel_candidates.append("/".join(parts[-2:]))

    search_roots = []
    if custom_data_dir is not None:
        search_roots.append(custom_data_dir)
    search_roots.extend([
        PROJECT_ROOT / "data" / "raw" / "matek-munich-aml" / "AML-Cytomorphology-JPG",
        PROJECT_ROOT / "data" / "raw" / "matek-munich-aml",
        Path.home() / ".cache" / "kagglehub" / "datasets" / "umarsani1605" / "aml-cytomorphology-2" / "versions" / "1" / "AML-Cytomorphology-JPG",
    ])

    for root in search_roots:
        if not root.exists():
            continue
        for rel in rel_candidates:
            cand = root / rel
            if cand.exists():
                return cand
    return None


def imread_unicode(path: str | Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


# ---------------------------------------------------------------------------
# Dataset & suy luận thực tế (dùng khi máy có ảnh Matek)
# ---------------------------------------------------------------------------
class MatekEvalDataset(Dataset):
    def __init__(self, paths: list[str], mode: str):
        self.paths = paths
        self.mode = mode
        self.tf = get_eval_transform()

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img_bgr = imread_unicode(self.paths[idx])
        if img_bgr is None:
            img_bgr = np.zeros((224, 224, 3), dtype=np.uint8)
        proc = preprocess_for_dl(img_bgr, mode=self.mode)
        rgb = cv2.cvtColor(proc, cv2.COLOR_BGR2RGB)
        return self.tf(rgb)


@torch.no_grad()
def predict_probs_checkpoint(
    ckpt_path: Path,
    paths: list[str],
    mode: str,
    device: torch.device,
    use_tta: bool = False,
    batch_size: int = 32,
) -> tuple[np.ndarray, torch.nn.Module, str]:
    model, arch, ckpt_mode, _, _ = load_dl_checkpoint(ckpt_path, device=device)
    model.eval()
    eff_mode = mode or ckpt_mode
    loader = DataLoader(
        MatekEvalDataset(paths, mode=eff_mode),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    all_probs = []
    for x in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            p = torch.softmax(model(x), dim=1)
            if use_tta:
                p_h = torch.softmax(model(torch.flip(x, [3])), dim=1)
                p_v = torch.softmax(model(torch.flip(x, [2])), dim=1)
                p = (p + p_h + p_v) / 3.0
        all_probs.append(p.float().cpu().numpy())
    return np.vstack(all_probs).astype(np.float32), model, arch


# ---------------------------------------------------------------------------
# Phân tích định lượng từ mảng xác suất (dùng chung cho cả 2 chế độ)
# ---------------------------------------------------------------------------
def build_pred_df(y_true: np.ndarray, probs: np.ndarray, paths: list[str] | None = None) -> pd.DataFrame:
    y_pred = np.argmax(probs, axis=1)
    conf = np.max(probs, axis=1)
    df = pd.DataFrame({
        "y_true": y_true.astype(int),
        "y_pred": y_pred.astype(int),
        "label": [WBC_CLASSES[i] for i in y_true],
        "pred_label": [WBC_CLASSES[i] for i in y_pred],
        "confidence": conf.astype(float),
        "correct": (y_true == y_pred),
    })
    for i, c in enumerate(WBC_CLASSES):
        df[f"prob_{c}"] = probs[:, i].astype(float)
    if paths is not None:
        df["local_filepath"] = paths
    return df


def compute_top_confused_pairs(df_1b: pd.DataFrame, df_3b: pd.DataFrame) -> pd.DataFrame:
    """Thống kê Top cặp lớp nhầm lẫn của mô hình chốt 3b ★ và đối chiếu với 1b Raw."""
    wrong_3b = df_3b[~df_3b["correct"]]
    wrong_1b = df_1b[~df_1b["correct"]]
    total_err_3b = max(len(wrong_3b), 1)

    cnt_1b = (
        wrong_1b.groupby(["label", "pred_label"])
        .size()
        .to_dict()
    )
    rows = []
    if len(wrong_3b) > 0:
        grouped = (
            wrong_3b.groupby(["label", "pred_label"])
            .agg(
                Error_Count_3b=("confidence", "size"),
                Mean_Confidence_3b=("confidence", "mean"),
            )
            .reset_index()
            .sort_values("Error_Count_3b", ascending=False)
        )
        for _, r in grouped.iterrows():
            key = (r["label"], r["pred_label"])
            c_1b = int(cnt_1b.get(key, 0))
            c_3b = int(r["Error_Count_3b"])
            rows.append({
                "True_Label": r["label"],
                "Predicted_Label": r["pred_label"],
                "Error_Count_1b_Raw": c_1b,
                "Error_Count_3b_CBAM": c_3b,
                "Delta_Errors": c_3b - c_1b,
                "Pct_of_Total_Errors_3b": round(c_3b / total_err_3b * 100.0, 2),
                "Mean_Confidence_3b": round(float(r["Mean_Confidence_3b"]), 4),
            })
    return pd.DataFrame(rows)


def compute_per_class_comparison(df_1b: pd.DataFrame, df_3b: pd.DataFrame) -> pd.DataFrame:
    f1_1b = f1_score(df_1b["y_true"], df_1b["y_pred"], average=None, labels=[0, 1, 2, 3], zero_division=0)
    f1_3b = f1_score(df_3b["y_true"], df_3b["y_pred"], average=None, labels=[0, 1, 2, 3], zero_division=0)
    rc_1b = recall_score(df_1b["y_true"], df_1b["y_pred"], average=None, labels=[0, 1, 2, 3], zero_division=0)
    rc_3b = recall_score(df_3b["y_true"], df_3b["y_pred"], average=None, labels=[0, 1, 2, 3], zero_division=0)

    rows = []
    for i, c in enumerate(WBC_CLASSES):
        sub_1b = df_1b[df_1b["y_true"] == i]
        sub_3b = df_3b[df_3b["y_true"] == i]
        err_1b = int((~sub_1b["correct"]).sum())
        err_3b = int((~sub_3b["correct"]).sum())
        rows.append({
            "Class": c,
            "Support": int(len(sub_3b)),
            "Errors_1b_Raw": err_1b,
            "Errors_3b_CBAM": err_3b,
            "Error_Reduction": err_1b - err_3b,
            "Recall_1b_Pct": round(float(rc_1b[i]) * 100.0, 2),
            "Recall_3b_Pct": round(float(rc_3b[i]) * 100.0, 2),
            "F1_1b_Pct": round(float(f1_1b[i]) * 100.0, 2),
            "F1_3b_Pct": round(float(f1_3b[i]) * 100.0, 2),
            "Delta_F1_Pct": round(float(f1_3b[i] - f1_1b[i]) * 100.0, 2),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Biểu đồ 300 DPI cho Mục 2.3
# ---------------------------------------------------------------------------
def plot_confusion_matrices_v2(
    df_1b: pd.DataFrame,
    df_3b: pd.DataFrame,
    fig_dir: Path,
    sample_desc: str,
) -> tuple[np.ndarray, np.ndarray]:
    cm_1b = confusion_matrix(df_1b["y_true"], df_1b["y_pred"], labels=[0, 1, 2, 3])
    cm_3b = confusion_matrix(df_3b["y_true"], df_3b["y_pred"], labels=[0, 1, 2, 3])

    cm_1b_norm = cm_1b.astype(float) / np.maximum(cm_1b.sum(axis=1, keepdims=True), 1) * 100.0
    cm_3b_norm = cm_3b.astype(float) / np.maximum(cm_3b.sum(axis=1, keepdims=True), 1) * 100.0

    acc_1b = accuracy_score(df_1b["y_true"], df_1b["y_pred"]) * 100.0
    acc_3b = accuracy_score(df_3b["y_true"], df_3b["y_pred"]) * 100.0

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 11.2))
    fig.suptitle(
        f"Mục 2.3 – So sánh Ma trận nhầm lẫn trên Unseen Matek ({sample_desc})\n"
        f"Bậc 1b ResNet50 Raw ({acc_1b:.2f}%) vs Bậc 3b ★ ResNet50+CBAM Physics-DIP + TTA ({acc_3b:.2f}%)",
        fontsize=13.0,
        fontweight="bold",
    )

    configs = [
        (axes[0, 0], cm_1b, "d", "Blues", "1. Bậc 1b (ResNet50 Raw) – Số lượng mẫu"),
        (axes[0, 1], cm_3b, "d", "Greens", "2. Bậc 3b ★ (ResNet50+CBAM + TTA) – Số lượng mẫu"),
        (axes[1, 0], cm_1b_norm, ".1f", "Blues", "3. Bậc 1b (ResNet50 Raw) – Recall theo hàng (%)"),
        (axes[1, 1], cm_3b_norm, ".1f", "Greens", "4. Bậc 3b ★ (ResNet50+CBAM + TTA) – Recall theo hàng (%)"),
    ]
    for ax, mat, fmt, cmap, title in configs:
        sns.heatmap(
            mat,
            annot=True,
            fmt=fmt,
            cmap=cmap,
            xticklabels=WBC_CLASSES,
            yticklabels=WBC_CLASSES,
            cbar=True,
            ax=ax,
            annot_kws={"size": 10.5, "weight": "bold"},
        )
        ax.set_title(title, fontsize=10.8, fontweight="bold")
        ax.set_xlabel("Nhãn Dự đoán (Predicted)")
        ax.set_ylabel("Nhãn Thực tế (Ground Truth – Matek)")

    plt.tight_layout()
    out_path = fig_dir / "cm_comparison_v2_matek_1b_vs_3b.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  -> Đã lưu: {out_path}")
    return cm_1b, cm_3b


def plot_confidence_and_error_rate_v2(
    df_1b: pd.DataFrame,
    df_3b: pd.DataFrame,
    fig_dir: Path,
    sample_desc: str,
):
    corr = df_3b[df_3b["correct"]]["confidence"]
    wrong = df_3b[~df_3b["correct"]]["confidence"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.1))
    fig.suptitle(
        f"Mục 2.3 – Phân bố Độ tin cậy & Tỉ lệ lỗi theo lớp trên Unseen Matek ({sample_desc})",
        fontsize=12.8,
        fontweight="bold",
    )

    ax1.hist(
        corr,
        bins=22,
        alpha=0.72,
        color="#27ae60",
        label=f"Dự đoán Đúng (n={len(corr)}, TB={corr.mean():.3f})",
        density=True,
    )
    if len(wrong) > 0:
        ax1.hist(
            wrong,
            bins=18,
            alpha=0.75,
            color="#e74c3c",
            label=f"Dự đoán Sai (n={len(wrong)}, TB={wrong.mean():.3f})",
            density=True,
        )
    ax1.set_title("Độ tin cậy (Confidence) – Mô hình chốt Bậc 3b ★", fontsize=11.0, fontweight="bold")
    ax1.set_xlabel("Xác suất lớp dự đoán cao nhất (Confidence)")
    ax1.set_ylabel("Mật độ phân bố")
    ax1.legend(fontsize=9.3)
    ax1.grid(True, alpha=0.3)

    x = np.arange(len(WBC_CLASSES))
    w = 0.36
    err_1b = [(1.0 - df_1b[df_1b["label"] == c]["correct"].mean()) * 100.0 for c in WBC_CLASSES]
    err_3b = [(1.0 - df_3b[df_3b["label"] == c]["correct"].mean()) * 100.0 for c in WBC_CLASSES]

    b1 = ax2.bar(x - w / 2, err_1b, width=w, color="#7f8c8d", label="Bậc 1b – ResNet50 Raw")
    b2 = ax2.bar(x + w / 2, err_3b, width=w, color="#2980b9", label="Bậc 3b ★ – ResNet50+CBAM + TTA")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}%", ha="center", fontsize=8.8, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(WBC_CLASSES, fontsize=9.8)
    ax2.set_title("So sánh Tỉ lệ lỗi (Error Rate %) theo từng lớp", fontsize=11.0, fontweight="bold")
    ax2.set_ylabel("Tỉ lệ dự đoán sai (%)")
    ax2.set_ylim(0, max(err_1b + err_3b) + 7.5)
    ax2.legend(fontsize=9.2)
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out_path = fig_dir / "confidence_and_error_rate_v2_2_3.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  -> Đã lưu: {out_path}")


# ---------------------------------------------------------------------------
# Định tính & Grad-CAM (chỉ chạy khi máy có ảnh gốc Matek cục bộ)
# ---------------------------------------------------------------------------
def diagnose_failure_v2(img_bgr: np.ndarray, row: pd.Series) -> str:
    """Phân loại nguyên nhân gốc rễ định lượng cho ảnh dự đoán sai trên Matek v2."""
    _, bmask = auto_clean_borders(img_bgr)
    border_ratio = float(np.mean(bmask > 0))
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    valid = (bmask == 0)
    mean_v = float(hsv[:, :, 2][valid].mean()) if np.any(valid) else 128.0
    mean_s = float(hsv[:, :, 1][valid].mean()) if np.any(valid) else 64.0

    if border_ratio > 0.08:
        return "Viền đen xoay lớn / Sát mép ảnh"
    if lap_var < 35.0:
        return "Ảnh mờ / Độ nét thấp (Low Laplacian Var)"
    if mean_v < 130 or mean_v > 235 or mean_s < 22:
        return "Biến thiên ánh sáng / Màu nhuộm lệch miền"
    if {row["label"], row["pred_label"]} == {"MONOCYTE", "NEUTROPHIL"}:
        return "Chồng lấn hình thái (MON–NEU)"
    if {row["label"], row["pred_label"]} == {"MONOCYTE", "LYMPHOCYTE"}:
        return "Chồng lấn hình thái (MON–LYM)"
    return "Chồng lấn hình thái học tự nhiên (Huyết học)"


def generate_gradcam_and_qualitative(
    df_3b: pd.DataFrame,
    model_3b: torch.nn.Module,
    arch_3b: str,
    device: torch.device,
    fig_dir_23: Path,
    fig_dir_cls: Path,
    out_dir: Path,
):
    # 1. Grad-CAM Gallery 4 lớp (Mục 1.3): 4 dòng x 3 cột (Raw | Physics-DIP v2 | Grad-CAM)
    fig, axes = plt.subplots(4, 3, figsize=(11.5, 13.8))
    fig.suptitle(
        "Mục 1.3 – Minh họa Grad-CAM của Mô hình chính Bậc 3b ★ (ResNet50+CBAM, Physics-DIP v2) trên Matek",
        fontsize=12.6,
        fontweight="bold",
    )
    for r, cls in enumerate(WBC_CLASSES):
        sub = df_3b[(df_3b["label"] == cls) & (df_3b["correct"])].sort_values("confidence", ascending=False)
        if len(sub) == 0:
            continue
        row = sub.iloc[min(len(sub) // 4, len(sub) - 1)]
        im = imread_unicode(row["local_filepath"])
        if im is None:
            continue
        phys = extract_physics_dip_cnn_img(im, out_size=224, wb_strength=0.85, sharpen_amount=0.35)
        overlay, pred_lbl, probs = compute_gradcam(model_3b, arch_3b, im, mode="physics_dip", device=device)
        conf = float(np.max(probs)) * 100.0
        for c_i, (pic, ttl) in enumerate([
            (im, f"{cls} – Ảnh gốc Matek"),
            (phys, "Sau Physics-DIP v2 (224×224)"),
            (overlay, f"Grad-CAM (Pred: {pred_lbl}, {conf:.1f}%)"),
        ]):
            axes[r, c_i].imshow(cv2.cvtColor(pic, cv2.COLOR_BGR2RGB))
            axes[r, c_i].set_title(ttl, fontsize=9.8, fontweight="bold")
            axes[r, c_i].set_xticks([])
            axes[r, c_i].set_yticks([])
    plt.tight_layout()
    gc_path = fig_dir_cls / "gradcam_resnet50_cbam_v2_gallery.png"
    plt.savefig(gc_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  -> Đã lưu Grad-CAM Mục 1.3: {gc_path}")

    # 2. Lưới ảnh ĐÚNG tiêu biểu (Mục 2.3): 4 lớp x 3 mẫu
    fig, axes = plt.subplots(4, 3, figsize=(12.2, 13.5))
    fig.suptitle(
        "Mục 2.3 – Trường hợp dự đoán ĐÚNG tiêu biểu (kèm Grad-CAM ResNet50+CBAM, Unseen Matek)",
        fontsize=12.6,
        fontweight="bold",
    )
    for r, cls in enumerate(WBC_CLASSES):
        sub = df_3b[(df_3b["label"] == cls) & (df_3b["correct"])].sort_values("confidence", ascending=False)
        if len(sub) == 0:
            continue
        idxs = sorted(set([0, len(sub) // 3, (2 * len(sub)) // 3]))[:3]
        for c_i, pick in enumerate(idxs):
            row = sub.iloc[pick]
            im = imread_unicode(row["local_filepath"])
            if im is None:
                continue
            overlay, _, _ = compute_gradcam(model_3b, arch_3b, im, mode="physics_dip", device=device)
            axes[r, c_i].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
            axes[r, c_i].set_title(
                f"True: {row['label']}\nPred: {row['pred_label']} ({row['confidence']*100:.1f}%)",
                fontsize=9.5,
                color="#145a32",
                fontweight="bold",
            )
            axes[r, c_i].set_xticks([])
            axes[r, c_i].set_yticks([])
    plt.tight_layout()
    ok_path = fig_dir_23 / "qualitative_correct_gradcam_v2_2_3.png"
    plt.savefig(ok_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  -> Đã lưu: {ok_path}")

    # 3. Failure Root-Cause Taxonomy & lưới ảnh SAI (Mục 2.3)
    wrong_df = df_3b[~df_3b["correct"]].sort_values("confidence", ascending=False).copy()
    causes = []
    for _, row in wrong_df.iterrows():
        im = imread_unicode(row["local_filepath"])
        if im is None:
            causes.append("Không đọc được ảnh")
        else:
            causes.append(diagnose_failure_v2(im, row))
    wrong_df["root_cause"] = causes

    cause_counts = (
        wrong_df["root_cause"]
        .value_counts()
        .reset_index()
        .rename(columns={"index": "Root_Cause", "root_cause": "Root_Cause", "count": "Count"})
    )
    if len(cause_counts.columns) == 2:
        cause_counts.columns = ["Root_Cause", "Count"]
    cause_counts["Percentage"] = (cause_counts["Count"] / max(len(wrong_df), 1) * 100.0).round(2)
    cause_counts.to_csv(out_dir / "table_failure_root_causes_v2.csv", index=False)
    print(f"  -> Đã lưu: {out_dir / 'table_failure_root_causes_v2.csv'}")

    top_wrong = wrong_df.head(12)
    if len(top_wrong) > 0:
        n_rows = int(np.ceil(len(top_wrong) / 3))
        fig, axes = plt.subplots(n_rows, 3, figsize=(12.6, 3.6 * n_rows))
        axes = np.atleast_2d(axes)
        fig.suptitle(
            "Mục 2.3 – Failure Cases tiêu biểu trên Unseen Matek (kèm Grad-CAM & Nguyên nhân gốc rễ)",
            fontsize=12.6,
            fontweight="bold",
        )
        for ax in axes.ravel():
            ax.axis("off")
        for idx, (_, row) in enumerate(top_wrong.iterrows()):
            r, c_i = divmod(idx, 3)
            ax = axes[r, c_i]
            im = imread_unicode(row["local_filepath"])
            if im is None:
                continue
            overlay, _, _ = compute_gradcam(model_3b, arch_3b, im, mode="physics_dip", device=device)
            ax.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
            ax.set_title(
                f"True: {row['label']} | Pred: {row['pred_label']} ({row['confidence']*100:.1f}%)\n"
                f"Nguyên nhân: {row['root_cause']}",
                fontsize=8.6,
                color="#922b21",
                fontweight="bold",
            )
            ax.axis("on")
            ax.set_xticks([])
            ax.set_yticks([])
        plt.tight_layout()
        fail_path = fig_dir_23 / "qualitative_failure_gradcam_v2_2_3.png"
        plt.savefig(fail_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"  -> Đã lưu: {fail_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Phân tích lỗi Mục 2.3 & Grad-CAM Mục 1.3 trên Cross-Domain v2 (Matek).")
    parser.add_argument("--with-images", action="store_true", help="Suy luận trực tiếp từ ảnh Matek cục bộ & xuất Grad-CAM.")
    parser.add_argument("--full", action="store_true", help="Chạy đủ 14,743 ảnh Matek (chỉ nên dùng khi có GPU CUDA).")
    parser.add_argument("--per-class", type=int, default=200, help="Số ảnh/lớp khi không bật --full (mặc định 200 -> 800 ảnh).")
    parser.add_argument("--data-dir", type=str, default=None, help="Đường dẫn thư mục ảnh Matek nếu lưu ở nơi khác.")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    out_dir = PROJECT_ROOT / "outputs" / "experiments_2_3"
    fig_dir_23 = PROJECT_ROOT / "outputs" / "figures" / "07_error_analysis_2_3"
    fig_dir_cls = PROJECT_ROOT / "outputs" / "figures" / "03_classification"
    for d in (out_dir, fig_dir_23, fig_dir_cls):
        d.mkdir(parents=True, exist_ok=True)

    npz_default = PROJECT_ROOT / "outputs" / "experiments_2_2" / "matek_sample_probs_v2.npz"
    v2_metrics_path = PROJECT_ROOT / "outputs" / "colab_crossdomain_4stages_metrics.json"
    full_v2_ref = json.loads(v2_metrics_path.read_text(encoding="utf-8")) if v2_metrics_path.exists() else {}

    paths_local: list[str] | None = None
    model_3b, arch_3b = None, "resnet50_cbam"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.with_images:
        csv_path = PROJECT_ROOT / "data" / "processed" / "crossdomain_test_matek.csv"
        df_matek = pd.read_csv(csv_path)
        custom_dir = Path(args.data_dir) if args.data_dir else None
        probe = resolve_matek_filepath(str(df_matek["filepath"].iloc[0]), custom_dir)
        if probe is None:
            print(
                "[!] Không tìm thấy ảnh Matek cục bộ trên máy này.\n"
                "    Hãy chạy: python src/download_multisource.py --sources matek\n"
                "    Hoặc truyền --data-dir <đường_dẫn_thư_mục_AML-Cytomorphology-JPG>.\n"
                "    (Tự động chuyển về chế độ phân tích nhanh từ matek_sample_probs_v2.npz)"
            )
            args.with_images = False
        else:
            if args.full:
                df_sub = df_matek.reset_index(drop=True)
                eval_mode = "full_matek_14743"
                sample_desc = f"Full Matek: {len(df_sub):,} ảnh"
            else:
                parts = [
                    df_matek[df_matek["label"] == c].sample(
                        n=min(args.per_class, int((df_matek["label"] == c).sum())),
                        random_state=42,
                    )
                    for c in WBC_CLASSES
                ]
                df_sub = pd.concat(parts, ignore_index=True)
                eval_mode = f"stratified_images_{len(df_sub)}"
                sample_desc = f"Phân tầng {args.per_class}/lớp: {len(df_sub):,} ảnh"

            resolved = [resolve_matek_filepath(str(p), custom_dir) for p in df_sub["filepath"].tolist()]
            keep = [i for i, rp in enumerate(resolved) if rp is not None]
            df_sub = df_sub.iloc[keep].reset_index(drop=True)
            paths_local = [str(resolved[i]) for i in keep]
            y_true = np.array([LABEL_TO_IDX[l] for l in df_sub["label"]], dtype=np.int64)

            print(f"\n=== [CROSS-DOMAIN v2] Suy luận thực tế trên {len(paths_local):,} ảnh Matek (device={device}) ===")
            t0 = time.perf_counter()
            probs_1b, _, _ = predict_probs_checkpoint(
                PROJECT_ROOT / "models" / "crossdomain_stage1_resnet50_raw.pth",
                paths_local, mode="raw", device=device, use_tta=False, batch_size=args.batch_size,
            )
            print(f"  [1b ResNet50 Raw] xong trong {time.perf_counter() - t0:.1f}s")
            t1 = time.perf_counter()
            probs_3b, model_3b, arch_3b = predict_probs_checkpoint(
                PROJECT_ROOT / "models" / "crossdomain_stage3_resnet50_cbam_adaptive.pth",
                paths_local, mode="physics_dip", device=device, use_tta=True, batch_size=args.batch_size,
            )
            print(f"  [3b ResNet50+CBAM Physics-DIP + 3× TTA] xong trong {time.perf_counter() - t1:.1f}s")
            np.savez_compressed(
                out_dir / f"matek_probs_v2_{eval_mode}.npz",
                y_true=y_true,
                stage1_resnet50_raw=probs_1b,
                stage3_resnet50_cbam_physics=probs_3b,
            )

    if not args.with_images:
        if not npz_default.exists():
            raise FileNotFoundError(f"Không tìm thấy {npz_default}")
        data = np.load(npz_default, allow_pickle=True)
        y_true = data["y_true"].astype(np.int64)
        probs_1b = data["stage1_resnet50_raw"].astype(np.float32)
        probs_3b = data["stage3_resnet50_cbam_physics"].astype(np.float32)
        eval_mode = f"stratified_npz_{len(y_true)}"
        sample_desc = f"Phân tầng 200/lớp từ Exp 2.2: {len(y_true):,} ảnh"
        print(f"\n=== [CROSS-DOMAIN v2] Phân tích nhanh từ {npz_default.name} ({sample_desc}) ===")

    df_1b = build_pred_df(y_true, probs_1b, paths_local)
    df_3b = build_pred_df(y_true, probs_3b, paths_local)

    cm_1b, cm_3b = plot_confusion_matrices_v2(df_1b, df_3b, fig_dir_23, sample_desc)
    plot_confidence_and_error_rate_v2(df_1b, df_3b, fig_dir_23, sample_desc)

    df_pairs = compute_top_confused_pairs(df_1b, df_3b)
    df_cls = compute_per_class_comparison(df_1b, df_3b)
    df_pairs.to_csv(out_dir / "table_top_confused_pairs_v2.csv", index=False)
    df_cls.to_csv(out_dir / "table_error_comparison_1b_vs_3b_v2.csv", index=False)
    print(f"  -> Đã lưu: {out_dir / 'table_top_confused_pairs_v2.csv'}")
    print(f"  -> Đã lưu: {out_dir / 'table_error_comparison_1b_vs_3b_v2.csv'}")

    if args.with_images and model_3b is not None and paths_local is not None:
        print("\n=== Đang xuất Grad-CAM (Mục 1.3) & Lưới định tính Đúng/Sai (Mục 2.3) ===")
        generate_gradcam_and_qualitative(df_3b, model_3b, arch_3b, device, fig_dir_23, fig_dir_cls, out_dir)

    err_1b = int((~df_1b["correct"]).sum())
    err_3b = int((~df_3b["correct"]).sum())
    summary = {
        "protocol": "Cross-Domain v2 (Train/Val: PBC+Raabin -> Unseen Test: Matek/Munich AML-LMU)",
        "eval_mode": eval_mode,
        "total_eval_samples": int(len(y_true)),
        "model_baseline_1b": "Bậc 1b — ResNet50 Raw",
        "model_final_3b": "Bậc 3b ★ — ResNet50+CBAM (Physics-DIP + Stain-Aug + 3× TTA)",
        "acc_1b_pct": round(float(accuracy_score(df_1b["y_true"], df_1b["y_pred"]) * 100.0), 2),
        "acc_3b_pct": round(float(accuracy_score(df_3b["y_true"], df_3b["y_pred"]) * 100.0), 2),
        "macro_f1_1b_pct": round(float(f1_score(df_1b["y_true"], df_1b["y_pred"], average="macro") * 100.0), 2),
        "macro_f1_3b_pct": round(float(f1_score(df_3b["y_true"], df_3b["y_pred"], average="macro") * 100.0), 2),
        "errors_1b": err_1b,
        "errors_3b": err_3b,
        "errors_reduced": err_1b - err_3b,
        "mean_confidence_correct_3b": round(float(df_3b[df_3b["correct"]]["confidence"].mean()), 4),
        "mean_confidence_wrong_3b": round(float(df_3b[~df_3b["correct"]]["confidence"].mean()), 4) if err_3b > 0 else 0.0,
        "cm_1b_raw": cm_1b.tolist(),
        "cm_3b_cbam": cm_3b.tolist(),
        "per_class_comparison": df_cls.to_dict(orient="records"),
        "top_confused_pairs": df_pairs.to_dict(orient="records"),
        "full_matek_14743_reference": {
            "stage1_resnet50_raw": full_v2_ref.get("stage1_resnet50_raw", {}),
            "stage3_resnet50_cbam_physics": full_v2_ref.get("stage3_resnet50_cbam_physics", {}),
        },
        "has_gradcam_and_qualitative": bool(args.with_images and model_3b is not None),
    }
    summary_path = out_dir / "error_analysis_v2_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  -> Đã lưu: {summary_path}")

    print("\n=== TÓM TẮT KẾT QUẢ PHÂN TÍCH LỖI CROSS-DOMAIN v2 ===")
    print(f"  Mẫu đánh giá: {len(y_true):,} ảnh ({eval_mode})")
    print(f"  Bậc 1b (ResNet50 Raw)           : Acc={summary['acc_1b_pct']:.2f}% | Macro-F1={summary['macro_f1_1b_pct']:.2f}% | Lỗi={err_1b}")
    print(f"  Bậc 3b ★ (ResNet50+CBAM + TTA)  : Acc={summary['acc_3b_pct']:.2f}% | Macro-F1={summary['macro_f1_3b_pct']:.2f}% | Lỗi={err_3b} (Giảm {err_1b - err_3b} lỗi)")
    print(f"  Confidence TB (Đúng vs Sai)     : {summary['mean_confidence_correct_3b']:.4f} vs {summary['mean_confidence_wrong_3b']:.4f}")
    if len(df_pairs) > 0:
        print("\nTop cặp lớp nhầm lẫn (3b ★):")
        print(df_pairs.head(6).to_string(index=False))


if __name__ == "__main__":
    main()
