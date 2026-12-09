"""
Module Baseline Học có giám sát (Classical Supervised Machine Learning)
Mục tiêu:
  - Xây dựng mô hình Baseline (SVM RBF & Random Forest) trên bộ đặc trưng 346 chiều
    (Shape + Color HSV/LAB + GLCM + HOG).
  - Đối chứng trực tiếp giữa 2 đầu vào:
      1. Ảnh gốc (Raw): không Bilateral Denoise, không CLAHE, không Hybrid ROI.
      2. Ảnh đã tiền xử lý/chỉnh sửa (Preprocessed): Bilateral + CLAHE (LAB) + Hybrid HSV/LAB + ROI Crop.
  - Lưu trọng số (.pkl) vào models/ và báo cáo định lượng (Accuracy, Macro-F1, Latency/FPS, Confusion Matrix).
"""

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from skimage.feature import graycomatrix, graycoprops, hog
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from tqdm import tqdm

from src.image_pipeline import extract_classical_features


WBC_CLASSES = ["EOSINOPHIL", "LYMPHOCYTE", "MONOCYTE", "NEUTROPHIL"]
LABEL_TO_IDX = {c: i for i, c in enumerate(WBC_CLASSES)}


def extract_raw_features(img_bgr: np.ndarray) -> np.ndarray:
    """
    Trích xuất cùng vector 346 đặc trưng trực tiếp trên ẢNH GỐC (không Denoise, không CLAHE, không Hybrid ROI):
      - Shape (5): Otsu thô trên kênh Grayscale toàn ảnh.
      - Color (12): Mean/Std HSV & LAB trên toàn ảnh resize 64x64.
      - GLCM (5) & HOG (324): Trên toàn ảnh Grayscale resize 64x64.
    """
    gray_full = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, otsu_bin = cv2.threshold(gray_full, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(otsu_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_cnts = [c for c in contours if cv2.contourArea(c) >= 180]

    if valid_cnts:
        cnt = max(valid_cnts, key=cv2.contourArea)
        area = float(cv2.contourArea(cnt))
        perimeter = float(cv2.arcLength(cnt, True))
        circularity = (4.0 * np.pi * area) / (perimeter ** 2 + 1e-6)
        hull_area = float(cv2.contourArea(cv2.convexHull(cnt)))
        solidity = area / (hull_area + 1e-6)
        n_lobes = float(len(valid_cnts))
    else:
        area, perimeter, circularity, solidity, n_lobes = 0.0, 0.0, 0.0, 0.0, 0.0

    shape_feats = np.array([area, perimeter, circularity, solidity, n_lobes], dtype=np.float32)

    img_64 = cv2.resize(img_bgr, (64, 64), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(img_64, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img_64, cv2.COLOR_BGR2LAB)
    color_feats = np.concatenate([
        hsv.mean(axis=(0, 1)),
        hsv.std(axis=(0, 1)),
        lab.mean(axis=(0, 1)),
        lab.std(axis=(0, 1)),
    ]).astype(np.float32)

    gray_64 = cv2.cvtColor(img_64, cv2.COLOR_BGR2GRAY)
    gray_q = (gray_64 // 8).astype(np.uint8)
    glcm = graycomatrix(
        gray_q,
        distances=[1, 2],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=32,
        symmetric=True,
        normed=True,
    )
    glcm_feats = np.array([
        graycoprops(glcm, "contrast").mean(),
        graycoprops(glcm, "dissimilarity").mean(),
        graycoprops(glcm, "homogeneity").mean(),
        graycoprops(glcm, "energy").mean(),
        graycoprops(glcm, "correlation").mean(),
    ], dtype=np.float32)

    hog_feats = hog(
        gray_64,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)

    return np.concatenate([shape_feats, color_feats, glcm_feats, hog_feats])


def extract_features_for_mode(img_bgr: np.ndarray, mode: str = "preprocessed") -> np.ndarray:
    """Trích đặc trưng theo chế độ 'raw' hoặc 'preprocessed'."""
    if mode == "raw":
        return extract_raw_features(img_bgr)
    if mode == "preprocessed":
        return extract_classical_features(img_bgr, use_clahe=True)
    raise ValueError(f"Mode khong hop le: {mode}")


def _extract_worker(task: tuple[str, str, int]) -> tuple[np.ndarray, int]:
    filepath, mode, label_idx = task
    img = cv2.imread(filepath)
    if img is None:
        raise FileNotFoundError(f"Khong doc duoc anh: {filepath}")
    return extract_features_for_mode(img, mode=mode), label_idx


def load_or_compute_features(
    df: pd.DataFrame,
    mode: str,
    split_name: str,
    cache_dir: Path,
    force_recompute: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Trích xuất đặc trưng kèm cache .npz để tăng tốc các lần chạy đánh giá sau."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"features_{mode}_{split_name}.npz"
    if cache_file.exists() and not force_recompute:
        data = np.load(cache_file)
        if len(data["y"]) == len(df):
            return data["X"], data["y"]

    tasks = [(str(row["filepath"]), mode, LABEL_TO_IDX[row["label"]]) for _, row in df.iterrows()]
    max_workers = max(1, min(os.cpu_count() or 4, 8))
    feats, labels = [], []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        for f_vec, lbl in tqdm(ex.map(_extract_worker, tasks, chunksize=64), total=len(tasks), desc=f"Extract [{mode}/{split_name}]"):
            feats.append(f_vec)
            labels.append(lbl)

    X = np.vstack(feats).astype(np.float32)
    y = np.array(labels, dtype=np.int64)
    np.savez_compressed(cache_file, X=X, y=y)
    return X, y


def evaluate_classifier(clf, X_test: np.ndarray, y_test: np.ndarray, name: str) -> tuple[dict, np.ndarray]:
    """Đánh giá hiệu năng & đo thời gian suy luận trên tập Test."""
    t0 = time.perf_counter()
    y_pred = clf.predict(X_test)
    elapsed_s = time.perf_counter() - t0
    ms_per_img = (elapsed_s / max(1, len(y_test))) * 1000.0
    fps = len(y_test) / max(elapsed_s, 1e-9)

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_test, y_pred, average="macro")), 4),
        "recall_macro": round(float(recall_score(y_test, y_pred, average="macro")), 4),
        "f1_macro": round(float(f1_score(y_test, y_pred, average="macro")), 4),
        "inference_ms_per_sample": round(ms_per_img, 4),
        "throughput_samples_per_sec": round(fps, 1),
    }
    print(f"\n=== [{name}] Accuracy: {metrics['accuracy']*100:.2f}% | Macro-F1: {metrics['f1_macro']*100:.2f}% | {ms_per_img:.3f} ms/mau ===")
    print(classification_report(y_test, y_pred, target_names=WBC_CLASSES, digits=4))
    return metrics, y_pred


def plot_baseline_comparison(metrics_dict: dict, cms: dict, out_dir: Path):
    """Xuất biểu đồ so sánh Baseline Raw vs Preprocessed & Confusion Matrices (300 DPI)."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Biểu đồ cột Accuracy & Macro-F1
    names = list(metrics_dict.keys())
    accs = [metrics_dict[k]["accuracy"] * 100 for k in names]
    f1s = [metrics_dict[k]["f1_macro"] * 100 for k in names]

    x = np.arange(len(names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 5.2))
    b1 = ax.bar(x - width / 2, accs, width, label="Accuracy (%)", color="#2b5c8f")
    b2 = ax.bar(x + width / 2, f1s, width, label="Macro-F1 (%)", color="#2e8b57")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=12, fontweight="bold")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Điểm đánh giá (%)")
    ax.set_title("So sánh Baseline Học có giám sát: Ảnh gốc (Raw) vs Tiền xử lý (Edited/CLAHE+ROI)", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    for bars in (b1, b2):
        ax.bar_label(bars, fmt="%.2f%%", padding=3, fontsize=9)
    plt.tight_layout()
    plt.savefig(out_dir / "baseline_ml_comparison.png", dpi=300)
    plt.close()

    # 2. Ma trận nhầm lẫn cho SVM Raw vs SVM Preprocessed
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, key in zip(axes, ["SVM_Raw", "SVM_Preprocessed"]):
        sns.heatmap(
            cms[key],
            annot=True,
            fmt="d",
            cmap="Blues" if "Raw" in key else "Greens",
            xticklabels=WBC_CLASSES,
            yticklabels=WBC_CLASSES,
            ax=ax,
        )
        ax.set_title(f"{key} (Acc: {metrics_dict[key]['accuracy']*100:.2f}%)", fontweight="bold")
        ax.set_xlabel("Dự đoán")
        ax.set_ylabel("Thực tế")
    plt.tight_layout()
    plt.savefig(out_dir / "baseline_svm_confusion_matrices.png", dpi=300)
    plt.close()


def main():
    project_root = Path(__file__).resolve().parent.parent
    processed_dir = project_root / "data" / "processed"
    cache_dir = project_root / "outputs" / "cache"
    models_dir = project_root / "models"
    fig_dir = project_root / "outputs" / "figures" / "03_classification"
    models_dir.mkdir(parents=True, exist_ok=True)

    df_train = pd.read_csv(processed_dir / "train.csv")
    df_val = pd.read_csv(processed_dir / "val.csv")
    df_test = pd.read_csv(processed_dir / "test.csv")

    # Gộp train + val để fit sau khi đã kiểm chứng, hoặc train trên train.csv và chọn C trên val.csv
    all_metrics = {}
    cms = {}

    for mode in ["raw", "preprocessed"]:
        X_tr, y_tr = load_or_compute_features(df_train, mode, "train", cache_dir)
        X_va, y_va = load_or_compute_features(df_val, mode, "val", cache_dir)
        X_te, y_te = load_or_compute_features(df_test, mode, "test", cache_dir)

        # Chọn siêu tham số C tốt nhất trên tập Validation cho SVM RBF
        best_c, best_val_acc = 1.0, -1.0
        for c_val in [1.0, 5.0, 10.0]:
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("svm", SVC(C=c_val, kernel="rbf", gamma="scale", random_state=42)),
            ])
            pipe.fit(X_tr, y_tr)
            va_acc = accuracy_score(y_va, pipe.predict(X_va))
            print(f"[{mode}] SVM C={c_val} -> Val Acc: {va_acc*100:.2f}%")
            if va_acc > best_val_acc:
                best_val_acc = va_acc
                best_c = c_val

        # Huấn luyện SVM cuối cùng (có probability=True phục vụ giao diện Demo)
        svm_pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("svm", SVC(C=best_c, kernel="rbf", gamma="scale", probability=True, random_state=42)),
        ])
        svm_pipe.fit(X_tr, y_tr)
        svm_key = f"SVM_{'Raw' if mode == 'raw' else 'Preprocessed'}"
        metrics_svm, pred_svm = evaluate_classifier(svm_pipe, X_te, y_te, svm_key)
        metrics_svm["best_val_acc"] = round(float(best_val_acc), 4)
        metrics_svm["best_C"] = best_c
        all_metrics[svm_key] = metrics_svm
        cms[svm_key] = confusion_matrix(y_te, pred_svm)
        joblib.dump(svm_pipe, models_dir / f"baseline_svm_{mode}.pkl")

        # Huấn luyện Random Forest đối chứng
        rf_clf = RandomForestClassifier(
            n_estimators=250,
            max_depth=None,
            min_samples_split=2,
            n_jobs=-1,
            random_state=42,
        )
        rf_clf.fit(X_tr, y_tr)
        rf_key = f"RF_{'Raw' if mode == 'raw' else 'Preprocessed'}"
        metrics_rf, pred_rf = evaluate_classifier(rf_clf, X_te, y_te, rf_key)
        metrics_rf["best_val_acc"] = round(float(accuracy_score(y_va, rf_clf.predict(X_va))), 4)
        all_metrics[rf_key] = metrics_rf
        cms[rf_key] = confusion_matrix(y_te, pred_rf)
        joblib.dump(rf_clf, models_dir / f"baseline_rf_{mode}.pkl")

    metrics_path = project_root / "outputs" / "baseline_ml_metrics.json"
    metrics_path.write_text(json.dumps(all_metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_baseline_comparison(all_metrics, cms, fig_dir)
    print(f"\nDa luu ket qua Baseline ML tai: {metrics_path}")


if __name__ == "__main__":
    main()
