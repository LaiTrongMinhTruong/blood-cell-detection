"""
Mục 2.3: Phân tích Kết quả Định lượng và Định tính (Quantitative & Qualitative Error / Failure Analysis)
Dự án: Nhận diện và Phát hiện Tế bào máu (Blood Cell Detection)

Đầu vào: Kết quả dự đoán thật trên 2,487 ảnh tập Test từ Mục 2.2 (outputs/experiments_2_2/).
Đầu ra:
  1. Ma trận nhầm lẫn đối sánh Baseline vs Cải tiến 1.4 (Số lượng & Chuẩn hóa %).
  2. Thống kê các cặp lớp nhầm lẫn nhiều nhất (Top Confused Pairs) & phân bố độ tin cậy (Confidence).
  3. Lưới ảnh minh họa trực quan các trường hợp dự đoán ĐÚNG tiêu biểu (4 dòng bạch cầu).
  4. Lưới ảnh minh họa các trường hợp dự đoán SAI (Failure Cases) kèm mặt nạ phân đoạn để chẩn đoán.
  5. Phân loại định lượng nguyên nhân gốc rễ các trường hợp thất bại (Failure Root-Cause Taxonomy).
"""

import json
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.improved_pipeline import (
    WBC_CLASSES,
    imread_unicode,
    preprocess_improved,
    segment_wbc_dual_zone,
)


def plot_confusion_matrices(df_base: pd.DataFrame, df_imp: pd.DataFrame, fig_dir: Path):
    """Vẽ 4 ma trận nhầm lẫn (Baseline vs Improved 1.4, Counts & Normalized %) ở 300 DPI."""
    cm_base = confusion_matrix(df_base["y_true"], df_base["y_pred"], labels=[0, 1, 2, 3])
    cm_imp = confusion_matrix(df_imp["y_true"], df_imp["y_pred"], labels=[0, 1, 2, 3])

    cm_base_norm = cm_base.astype(float) / cm_base.sum(axis=1, keepdims=True) * 100.0
    cm_imp_norm = cm_imp.astype(float) / cm_imp.sum(axis=1, keepdims=True) * 100.0

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 11))
    fig.suptitle(
        "Mục 2.3 – So sánh Ma trận nhầm lẫn trên tập Test độc lập (2,487 ảnh): Gốc vs Cải tiến 1.4",
        fontsize=13.5,
        fontweight="bold",
    )

    configs = [
        (axes[0, 0], cm_base, "d", "Blues", "1. Pipeline Gốc – Số lượng mẫu (Counts)"),
        (axes[0, 1], cm_imp, "d", "Greens", "2. Pipeline Cải tiến 1.4 – Số lượng mẫu (Counts)"),
        (axes[1, 0], cm_base_norm, ".1f", "Blues", "3. Pipeline Gốc – Tỉ lệ Recall theo hàng (%)"),
        (axes[1, 1], cm_imp_norm, ".1f", "Greens", "4. Pipeline Cải tiến 1.4 – Tỉ lệ Recall theo hàng (%)"),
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
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Nhãn Dự đoán (Predicted)")
        ax.set_ylabel("Nhãn Thực tế (Ground Truth)")

    plt.tight_layout()
    out_path = fig_dir / "cm_comparison_baseline_vs_improved.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Da luu ma tran nham lan tai: {out_path}")
    return cm_base, cm_imp


def plot_confidence_analysis(df_imp: pd.DataFrame, fig_dir: Path):
    """Phân tích phân bố độ tin cậy dự đoán giữa nhóm Đúng và nhóm Sai."""
    corr = df_imp[df_imp["correct"]]["confidence"]
    wrong = df_imp[~df_imp["correct"]]["confidence"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    ax1.hist(corr, bins=25, alpha=0.75, color="#2ecc71", label=f"Dự đoán Đúng (n={len(corr)}, TB={corr.mean():.3f})", density=True)
    ax1.hist(wrong, bins=25, alpha=0.75, color="#e74c3c", label=f"Dự đoán Sai (n={len(wrong)}, TB={wrong.mean():.3f})", density=True)
    ax1.set_title("Phân bố Độ tin cậy (Confidence) – Đúng vs Sai", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Xác suất dự đoán lớp cao nhất (Confidence)")
    ax1.set_ylabel("Mật độ phân bố")
    ax1.legend(fontsize=9.5)
    ax1.grid(True, alpha=0.3)

    # Tỉ lệ lỗi theo từng lớp
    err_rates = []
    for c in WBC_CLASSES:
        sub = df_imp[df_imp["label"] == c]
        err_rates.append((1.0 - sub["correct"].mean()) * 100.0)
    bars = ax2.bar(WBC_CLASSES, err_rates, color=["#e67e22", "#2ecc71", "#9b59b6", "#3498db"])
    for b, val in zip(bars, err_rates):
        ax2.text(b.get_x() + b.get_width() / 2, val + 0.5, f"{val:.2f}%", ha="center", fontweight="bold")
    ax2.set_title("Tỉ lệ dự đoán sai (Error Rate %) theo từng dòng Bạch cầu", fontsize=11.5, fontweight="bold")
    ax2.set_ylabel("Tỉ lệ lỗi (%)")
    ax2.set_ylim(0, max(err_rates) + 6)
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out_path = fig_dir / "confidence_and_error_rate_2_3.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Da luu bieu do phan bo do tin cay tai: {out_path}")


def _make_dual_overlay(img_bgr: np.ndarray):
    enh, _, bmask = preprocess_improved(img_bgr, clip_limit=2.0)
    seg = segment_wbc_dual_zone(enh, border_mask=bmask)
    vis = enh.copy()
    nuc_ov = np.zeros_like(vis)
    nuc_ov[seg["nucleus_mask"] > 0] = (0, 230, 0)
    cyto_ov = np.zeros_like(vis)
    cyto_ov[seg["cytoplasm_inner"] > 0] = (0, 80, 255)
    vis = cv2.addWeighted(vis, 0.74, nuc_ov, 0.26, 0)
    vis = cv2.addWeighted(vis, 1.0, cyto_ov, 0.32, 0)
    return vis, seg, bmask


def diagnose_failure_sample(img_bgr: np.ndarray, seg: dict, bmask: np.ndarray) -> str:
    """Phân loại nguyên nhân gốc rễ định lượng cho từng ảnh dự đoán sai."""
    h, w = img_bgr.shape[:2]
    nuc_area = int(np.count_nonzero(seg["nucleus_mask"]))
    border_ratio = float(np.mean(bmask > 0))
    cx, cy = seg["centroid"]
    near_edge = (cx < 40) or (cx > w - 40) or (cy < 40) or (cy > h - 40)

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    valid = (bmask == 0)
    mean_v = float(hsv[:, :, 2][valid].mean()) if np.any(valid) else 128.0
    mean_s = float(hsv[:, :, 1][valid].mean()) if np.any(valid) else 64.0

    if nuc_area < 450:
        return "Lỗi phân đoạn / Nhân nhuộm quá nhạt"
    if near_edge or border_ratio > 0.14:
        return "Tế bào sát mép ảnh / Viền xoay lớn"
    if mean_v < 115 or mean_v > 225 or mean_s < 28:
        return "Biến thiên ánh sáng / Màu nhuộm bất thường"
    return "Chồng lấn hình thái học tự nhiên (Huyết học)"


def plot_qualitative_correct(df_imp: pd.DataFrame, fig_dir: Path):
    """Vẽ lưới minh họa 12 trường hợp dự đoán ĐÚNG tiêu biểu (3 mẫu x 4 lớp)."""
    fig, axes = plt.subplots(4, 3, figsize=(12.5, 13))
    fig.suptitle(
        "Mục 2.3 – Minh họa các trường hợp dự đoán ĐÚNG tiêu biểu (kèm phân đoạn Song vùng Nhân–Bào tương)",
        fontsize=13,
        fontweight="bold",
    )

    for r, cls in enumerate(WBC_CLASSES):
        sub = df_imp[(df_imp["label"] == cls) & (df_imp["correct"])].sort_values("confidence", ascending=False)
        picks = sub.iloc[[0, len(sub) // 3, (2 * len(sub)) // 3]]
        for c_idx, (_, row) in enumerate(picks.iterrows()):
            im = imread_unicode(row["local_filepath"])
            vis, _, _ = _make_dual_overlay(im)
            ax = axes[r, c_idx]
            ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
            ax.set_title(
                f"True: {row['label']}\nPred: {row['pred_label']} ({row['confidence']*100:.1f}%)",
                fontsize=9.5,
                color="#145a32",
                fontweight="bold",
            )
            ax.set_xticks([])
            ax.set_yticks([])

    plt.tight_layout()
    out_path = fig_dir / "qualitative_correct_cases_2_3.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Da luu anh minh hoa truong hop DUNG tai: {out_path}")


def analyze_and_plot_failures(df_imp: pd.DataFrame, out_dir: Path, fig_dir: Path):
    """Phân tích định lượng nguyên nhân lỗi trên TOÀN BỘ mẫu sai và vẽ lưới Failure Cases."""
    df_err = df_imp[~df_imp["correct"]].copy().reset_index(drop=True)

    # 1. Thống kê các cặp nhầm lẫn phổ biến nhất
    pair_stats = (
        df_err.groupby(["label", "pred_label"])
        .agg(
            Error_Count=("confidence", "count"),
            Mean_Confidence=("confidence", "mean"),
        )
        .reset_index()
        .sort_values("Error_Count", ascending=False)
    )
    pair_stats["Pct_of_Total_Errors"] = (pair_stats["Error_Count"] / len(df_err) * 100.0).round(2)
    pair_stats["Mean_Confidence"] = pair_stats["Mean_Confidence"].round(4)
    pair_stats.to_csv(out_dir / "table_top_confused_pairs.csv", index=False)

    # 2. Chẩn đoán nguyên nhân gốc rễ cho TẤT CẢ các mẫu dự đoán sai
    causes = []
    for _, row in df_err.iterrows():
        im = imread_unicode(row["local_filepath"])
        enh, _, bmask = preprocess_improved(im, clip_limit=2.0)
        seg = segment_wbc_dual_zone(enh, border_mask=bmask)
        causes.append(diagnose_failure_sample(im, seg, bmask))
    df_err["root_cause"] = causes

    cause_summary = (
        df_err["root_cause"]
        .value_counts()
        .reset_index()
        .rename(columns={"index": "Root_Cause", "root_cause": "Root_Cause", "count": "Count"})
    )
    # Chuẩn hóa tên cột cho mọi phiên bản pandas
    cause_summary.columns = ["Root_Cause", "Count"]
    cause_summary["Percentage"] = (cause_summary["Count"] / len(df_err) * 100.0).round(2)
    cause_summary.to_csv(out_dir / "table_failure_root_causes.csv", index=False)

    # 3. Vẽ lưới 12 mẫu dự đoán SAI tiêu biểu (ưu tiên các cặp lỗi nhiều nhất & độ tin cậy cao)
    selected_rows = []
    for _, prow in pair_stats.head(6).iterrows():
        sub = df_err[
            (df_err["label"] == prow["label"]) & (df_err["pred_label"] == prow["pred_label"])
        ].sort_values("confidence", ascending=False)
        for k in range(min(2, len(sub))):
            selected_rows.append(sub.iloc[k])
    selected_rows = selected_rows[:12]

    n_show = len(selected_rows)
    ncols = 4
    nrows = int(np.ceil(n_show / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(15.5, 4.0 * nrows))
    axes = np.atleast_2d(axes)
    fig.suptitle(
        "Mục 2.3 – Minh họa các trường hợp dự đoán SAI tiêu biểu (Failure Cases) kèm chẩn đoán nguyên nhân",
        fontsize=13.5,
        fontweight="bold",
    )

    for idx, ax in enumerate(axes.ravel()):
        if idx >= n_show:
            ax.axis("off")
            continue
        row = selected_rows[idx]
        im = imread_unicode(row["local_filepath"])
        vis, _, _ = _make_dual_overlay(im)
        ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        ax.set_title(
            f"True: {row['label']} → Pred: {row['pred_label']} ({row['confidence']*100:.1f}%)\n[{row['root_cause']}]",
            fontsize=8.8,
            color="#922b21",
            fontweight="bold",
        )
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    out_path = fig_dir / "qualitative_failure_cases_2_3.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Da luu anh minh hoa truong hop SAI tai: {out_path}")

    return df_err, pair_stats, cause_summary


def main():
    exp_dir = PROJECT_ROOT / "outputs" / "experiments_2_2"
    out_dir = PROJECT_ROOT / "outputs" / "experiments_2_3"
    fig_dir = PROJECT_ROOT / "outputs" / "figures" / "07_error_analysis_2_3"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df_base = pd.read_csv(exp_dir / "test_predictions_baseline.csv")
    df_imp = pd.read_csv(exp_dir / "test_predictions_improved.csv")

    cm_base, cm_imp = plot_confusion_matrices(df_base, df_imp, fig_dir)
    plot_confidence_analysis(df_imp, fig_dir)
    plot_qualitative_correct(df_imp, fig_dir)
    df_err, pair_stats, cause_summary = analyze_and_plot_failures(df_imp, out_dir, fig_dir)

    summary = {
        "total_test_samples": int(len(df_imp)),
        "baseline_total_errors": int((~df_base["correct"]).sum()),
        "improved_total_errors": int((~df_imp["correct"]).sum()),
        "errors_reduced": int((~df_base["correct"]).sum() - (~df_imp["correct"]).sum()),
        "cm_baseline": cm_base.tolist(),
        "cm_improved": cm_imp.tolist(),
        "mean_confidence_correct": round(float(df_imp[df_imp["correct"]]["confidence"].mean()), 4),
        "mean_confidence_wrong": round(float(df_imp[~df_imp["correct"]]["confidence"].mean()), 4),
        "top_confused_pairs": pair_stats.to_dict(orient="records"),
        "failure_root_causes": cause_summary.to_dict(orient="records"),
    }
    with open(out_dir / "error_analysis_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== TÓM TẮT PHÂN TÍCH LỖI MỤC 2.3 ===")
    print(f"Tổng mẫu Test       : {summary['total_test_samples']:,}")
    print(f"Số lỗi Baseline     : {summary['baseline_total_errors']:,}")
    print(f"Số lỗi Cải tiến 1.4 : {summary['improved_total_errors']:,} (Giảm {summary['errors_reduced']} lỗi)")
    print("\n--- Top cặp nhầm lẫn ---")
    print(pair_stats.head(8).to_string(index=False))
    print("\n--- Phân loại nguyên nhân gốc rễ lỗi ---")
    print(cause_summary.to_string(index=False))


if __name__ == "__main__":
    main()
