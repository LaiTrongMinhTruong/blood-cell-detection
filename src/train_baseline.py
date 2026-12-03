"""
Giai doan 3.1: Huan luyen mo hinh Baseline (Classical Machine Learning: SVM & Random Forest)
Su dung 346 dac trung co dien (Shape + Color + GLCM + HOG) tu src/image_pipeline.py.
"""

import json
import time
from pathlib import Path
import cv2
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from joblib import Parallel, delayed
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

from image_pipeline import extract_classical_features


CLASSES = ["EOSINOPHIL", "LYMPHOCYTE", "MONOCYTE", "NEUTROPHIL"]
LABEL_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


def _extract_one(filepath: str) -> np.ndarray:
    img = cv2.imread(filepath)
    if img is None:
        return np.zeros(346, dtype=np.float32)
    return extract_classical_features(img, use_clahe=True)


def extract_dataset_features(df: pd.DataFrame, desc: str) -> tuple[np.ndarray, np.ndarray]:
    t0 = time.time()
    print(f"Dang trich xuat 346 dac trung cho tap {desc} ({len(df):,} anh)...")
    feats = Parallel(n_jobs=-1, backend="loky")(
        delayed(_extract_one)(p) for p in df["filepath"].tolist()
    )
    X = np.vstack(feats).astype(np.float32)
    # Xu ly NaN/Inf neu co
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    y = df["label"].map(LABEL_TO_IDX).to_numpy(dtype=np.int64)
    print(f"  -> Hoan thanh {desc}: X={X.shape} trong {time.time() - t0:.1f}s")
    return X, y


def plot_confusion_matrix(y_true, y_pred, model_name: str, save_path: Path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(7.5, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASSES,
        yticklabels=CLASSES,
        cbar=True,
        annot_kws={"size": 11, "weight": "bold"},
    )
    plt.title(f"Ma trận nhầm lẫn – Mô hình Baseline ({model_name})\n(Tập Test độc lập: {len(y_true):,} ảnh)", fontsize=12.5, fontweight="bold")
    plt.xlabel("Nhãn dự đoán (Predicted)", fontsize=11)
    plt.ylabel("Nhãn thực tế (Ground Truth)", fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def main():
    project_root = Path(__file__).resolve().parent.parent
    processed_dir = project_root / "data" / "processed"
    models_dir = project_root / "models"
    outputs_dir = project_root / "outputs"
    fig_dir = outputs_dir / "figures"
    models_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    cache_file = processed_dir / "baseline_features.npz"
    if cache_file.exists():
        print(f"Dang tai lai dac trung da luu tu {cache_file}...")
        data = np.load(cache_file)
        X_train, y_train = data["X_train"], data["y_train"]
        X_test, y_test = data["X_test"], data["y_test"]
    else:
        df_train = pd.read_csv(processed_dir / "train.csv")
        df_test = pd.read_csv(processed_dir / "test.csv")
        X_train, y_train = extract_dataset_features(df_train, "Train")
        X_test, y_test = extract_dataset_features(df_test, "Test")
        np.savez_compressed(cache_file, X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test)
        print(f"Da luu cache dac trung tai: {cache_file}")

    candidates = {
        "RandomForest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)),
        ]),
        "SVM_RBF": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(C=3.0, kernel="rbf", gamma="scale", probability=True, random_state=42)),
        ]),
    }

    results = {}
    best_name = None
    best_f1 = -1.0
    best_pipe = None
    best_preds = None

    for name, pipe in candidates.items():
        t0 = time.time()
        print(f"\n--- Dang huan luyen Baseline: {name} ---")
        pipe.fit(X_train, y_train)
        train_time = time.time() - t0

        y_pred = pipe.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="macro")
        rec = recall_score(y_test, y_pred, average="macro")
        f1 = f1_score(y_test, y_pred, average="macro")

        results[name] = {
            "accuracy": round(float(acc), 4),
            "precision_macro": round(float(prec), 4),
            "recall_macro": round(float(rec), 4),
            "f1_macro": round(float(f1), 4),
            "train_time_sec": round(float(train_time), 2),
        }

        print(f"[{name}] Test Accuracy: {acc*100:.2f}% | Macro-F1: {f1*100:.2f}% | Time: {train_time:.1f}s")
        print(classification_report(y_test, y_pred, target_names=CLASSES, digits=4))

        if f1 > best_f1:
            best_f1 = f1
            best_name = name
            best_pipe = pipe
            best_preds = y_pred

    # Luu mo hinh Baseline tot nhat & metrics & Confusion Matrix
    model_path = models_dir / "baseline_model.pkl"
    joblib.dump({"model_name": best_name, "pipeline": best_pipe, "classes": CLASSES}, model_path)

    metrics_path = outputs_dir / "baseline_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump({"best_model": best_name, "models": results}, f, indent=2, ensure_ascii=False)

    cm_path = fig_dir / "baseline_confusion_matrix.png"
    plot_confusion_matrix(y_test, best_preds, best_name, cm_path)

    print(f"\n=== HOAN THANH BASELINE ===")
    print(f"Mo hinh tot nhat : {best_name} (Macro-F1 = {best_f1*100:.2f}%)")
    print(f"Da luu model tai : {model_path}")
    print(f"Da luu metrics   : {metrics_path}")
    print(f"Da luu Confusion : {cm_path}")


if __name__ == "__main__":
    main()
