"""
Module Đánh giá Độ bền vững (Robustness), Mở rộng (Cross-Dataset) & Ablation Study
Phục vụ mục 2.2 - 2.5:
  1. Stress-test trên tập Test bị suy biến theo 5 nhóm điều kiện:
       - Ánh sáng & tương phản (Thiếu sáng gamma=1.8, Dư sáng, Giảm tương phản)
       - Nhiễu (Gaussian noise, Salt & Pepper noise)
       - Độ mờ (Gaussian blur, Motion blur)
       - Góc chụp / Hình học (Xoay 35°, Xoay 90°)
       - Độ phân giải (Downscale 0.5x, 0.25x)
  2. Thí nghiệm loại bỏ từng thành phần (Ablation Study):
       - Full Pipeline (Bilateral + CLAHE + Hybrid HSV/LAB + Morph/Watershed + ROI)
       - Bỏ Bilateral | Bỏ CLAHE | Bỏ Morphology/Watershed | Bỏ ROI Crop
  3. Đánh giá mở rộng trên tập TEST_SIMPLE / bộ dữ liệu ngoài (Cross-Dataset).
  4. Xuất bảng CSV/JSON và biểu đồ 300 DPI tại outputs/figures/05_robustness_ablation/.
"""

import argparse
import json
from pathlib import Path
import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from skimage.feature import graycomatrix, graycoprops, hog
from sklearn.metrics import accuracy_score, f1_score
import torch
from tqdm import tqdm

from src.baseline_ml import WBC_CLASSES, LABEL_TO_IDX, extract_raw_features
from src.dl_models import get_eval_transform, load_dl_checkpoint, preprocess_for_dl
from src.image_pipeline import (
    apply_clahe_lab,
    denoise_image,
    extract_classical_features,
    extract_roi_and_contours,
    segment_wbc_nucleus,
)


# ==============================================================================
# 1. CÁC HÀM MÔ PHỎNG SUY BIẾN ẢNH (PERTURBATIONS)
# ==============================================================================

def apply_perturbation(img_bgr: np.ndarray, condition: str, seed: int = 42) -> np.ndarray:
    """Áp dụng các điều kiện suy biến lên ảnh BGR đầu vào (deterministic theo seed)."""
    if condition == "clean":
        return img_bgr.copy()

    rng = np.random.default_rng(seed)
    h, w = img_bgr.shape[:2]

    if condition == "dark_gamma_1.8":
        table = np.array([((i / 255.0) ** 1.8) * 255 for i in range(256)], dtype=np.uint8)
        return cv2.LUT(img_bgr, table)

    if condition == "bright_overexposed":
        return cv2.convertScaleAbs(img_bgr, alpha=1.25, beta=45)

    if condition == "low_contrast":
        return cv2.convertScaleAbs(img_bgr, alpha=0.55, beta=55)

    if condition == "gaussian_noise_s25":
        noise = rng.normal(0.0, 25.0, img_bgr.shape).astype(np.float32)
        noisy = np.clip(img_bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return noisy

    if condition == "salt_pepper_p03":
        out = img_bgr.copy()
        prob = 0.03
        mask = rng.random((h, w))
        out[mask < prob / 2] = 0
        out[(mask >= prob / 2) & (mask < prob)] = 255
        return out

    if condition == "gaussian_blur_7":
        return cv2.GaussianBlur(img_bgr, (7, 7), 0)

    if condition == "motion_blur_13":
        k = 13
        kernel = np.zeros((k, k), dtype=np.float32)
        kernel[k // 2, :] = np.ones(k, dtype=np.float32) / k
        return cv2.filter2D(img_bgr, -1, kernel)

    if condition == "rotate_35":
        mat = cv2.getRotationMatrix2D((w // 2, h // 2), 35, 1.0)
        return cv2.warpAffine(img_bgr, mat, (w, h), borderMode=cv2.BORDER_REFLECT_101)

    if condition == "rotate_90":
        return cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE)

    if condition == "low_res_0.5x":
        small = cv2.resize(img_bgr, (max(16, w // 2), max(16, h // 2)), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    if condition == "low_res_0.25x":
        small = cv2.resize(img_bgr, (max(16, w // 4), max(16, h // 4)), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    raise ValueError(f"Dieu kien suy bien khong ho tro: {condition}")


PERTURBATION_GROUPS = [
    ("clean", "Ảnh chuẩn (Clean)"),
    ("dark_gamma_1.8", "Thiếu sáng (Gamma 1.8)"),
    ("bright_overexposed", "Dư sáng (+45)"),
    ("low_contrast", "Tương phản thấp"),
    ("gaussian_noise_s25", "Nhiễu Gaussian (σ=25)"),
    ("salt_pepper_p03", "Nhiễu Muối tiêu (3%)"),
    ("gaussian_blur_7", "Mờ Gaussian (7×7)"),
    ("motion_blur_13", "Mờ chuyển động (13px)"),
    ("rotate_35", "Xoay góc 35°"),
    ("rotate_90", "Xoay góc 90°"),
    ("low_res_0.5x", "Độ phân giải 0.5×"),
    ("low_res_0.25x", "Độ phân giải 0.25×"),
]


# ==============================================================================
# 2. ABLATION FEATURE EXTRACTOR (LOẠI BỎ TỪNG THÀNH PHẦN PIPELINE)
# ==============================================================================

def extract_ablation_features(
    img_bgr: np.ndarray,
    use_bilateral: bool = True,
    use_clahe: bool = True,
    use_morph_watershed: bool = True,
    use_roi_crop: bool = True,
) -> np.ndarray:
    """
    Phiên bản tham số hóa của extract_classical_features để chạy thí nghiệm Ablation Study:
      - Tắt/bật Bilateral Denoising
      - Tắt/bật CLAHE (LAB)
      - Tắt/bật Morphology (Open->Close) & Watershed
      - Tắt/bật ROI Crop
    """
    work = denoise_image(img_bgr, method="bilateral") if use_bilateral else img_bgr.copy()
    if use_clahe:
        work = apply_clahe_lab(work)

    seg = segment_wbc_nucleus(work)
    mask_used = seg["mask_clean"] if use_morph_watershed else seg["binary_otsu"]

    if use_roi_crop:
        roi_info = extract_roi_and_contours(work, mask_used)
        roi_bgr = roi_info["roi_bgr"]
        cnt = roi_info["main_contour"]
        lobes = float(roi_info["nucleus_lobes_count"])
    else:
        roi_bgr = work
        contours, _ = cv2.findContours(mask_used, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_cnts = [c for c in contours if cv2.contourArea(c) >= 180]
        cnt = max(valid_cnts, key=cv2.contourArea) if valid_cnts else None
        lobes = float(len(valid_cnts))

    if cnt is not None:
        area = float(cv2.contourArea(cnt))
        perimeter = float(cv2.arcLength(cnt, True))
        circularity = (4.0 * np.pi * area) / (perimeter ** 2 + 1e-6)
        hull_area = float(cv2.contourArea(cv2.convexHull(cnt)))
        solidity = area / (hull_area + 1e-6)
    else:
        area, perimeter, circularity, solidity = 0.0, 0.0, 0.0, 0.0
    shape_feats = np.array([area, perimeter, circularity, solidity, lobes], dtype=np.float32)

    roi_resized = cv2.resize(roi_bgr, (64, 64), interpolation=cv2.INTER_AREA)
    roi_hsv = cv2.cvtColor(roi_resized, cv2.COLOR_BGR2HSV)
    roi_lab = cv2.cvtColor(roi_resized, cv2.COLOR_BGR2LAB)
    color_feats = np.concatenate([
        roi_hsv.mean(axis=(0, 1)),
        roi_hsv.std(axis=(0, 1)),
        roi_lab.mean(axis=(0, 1)),
        roi_lab.std(axis=(0, 1)),
    ]).astype(np.float32)

    roi_gray = cv2.cvtColor(roi_resized, cv2.COLOR_BGR2GRAY)
    roi_q = (roi_gray // 8).astype(np.uint8)
    glcm = graycomatrix(
        roi_q,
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
        roi_gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)

    return np.concatenate([shape_feats, color_feats, glcm_feats, hog_feats])


# ==============================================================================
# 3. CHẠY STRESS-TEST, ABLATION & CROSS-DATASET
# ==============================================================================

def stratified_sample(df: pd.DataFrame, max_samples: int, seed: int = 42) -> pd.DataFrame:
    if max_samples <= 0 or max_samples >= len(df):
        return df.reset_index(drop=True)
    per_cls = max(1, max_samples // len(WBC_CLASSES))
    sampled = (
        df.groupby("label", group_keys=False)
        .apply(lambda g: g.sample(n=min(len(g), per_cls), random_state=seed))
        .reset_index(drop=True)
    )
    return sampled


@torch.no_grad()
def predict_dl_batch(model, images_bgr: list[np.ndarray], mode: str, device: torch.device, batch_size: int = 32) -> np.ndarray:
    tf = get_eval_transform()
    preds = []
    for i in range(0, len(images_bgr), batch_size):
        chunk = images_bgr[i:i + batch_size]
        tensors = []
        for im in chunk:
            proc = preprocess_for_dl(im, mode=mode)
            tensors.append(tf(cv2.cvtColor(proc, cv2.COLOR_BGR2RGB)))
        batch_t = torch.stack(tensors).to(device)
        out = model(batch_t)
        preds.extend(out.argmax(1).cpu().numpy().tolist())
    return np.array(preds, dtype=np.int64)


def run_robustness_evaluation(df_eval: pd.DataFrame, models_dir: Path, out_dir: Path) -> pd.DataFrame:
    """Chạy stress-test qua 12 điều kiện cho tất cả model có sẵn trong models/."""
    y_true = np.array([LABEL_TO_IDX[lbl] for lbl in df_eval["label"]], dtype=np.int64)
    clean_images = [cv2.imread(str(p)) for p in df_eval["filepath"]]

    # Thu thập các model hiện có
    ml_models = {}
    for fname, label, feat_mode in [
        ("baseline_svm_raw.pkl", "SVM (Raw)", "raw"),
        ("baseline_svm_preprocessed.pkl", "SVM (Preprocessed)", "preprocessed"),
        ("baseline_rf_preprocessed.pkl", "RandomForest (Preprocessed)", "preprocessed"),
    ]:
        fpath = models_dir / fname
        if fpath.exists():
            ml_models[label] = (joblib.load(fpath), feat_mode)

    dl_models = {}
    for fname, label in [
        ("mobilenetv2_raw.pth", "MobileNetV2 (Raw)"),
        ("mobilenetv2_fixed_roi.pth", "MobileNetV2 (Fixed-ROI)"),
        ("resnet50_raw.pth", "ResNet50 (Raw)"),
        ("resnet50_fixed_roi.pth", "ResNet50 (Fixed-ROI)"),
        ("best_wbc_resnet50.pth", "ResNet50 (CLAHE-ROI)"),
    ]:
        fpath = models_dir / fname
        if fpath.exists():
            dl_models[label] = load_dl_checkpoint(fpath)

    records = []
    for cond_key, cond_label in tqdm(PERTURBATION_GROUPS, desc="Robustness Stress-Test"):
        perturbed = [apply_perturbation(im, cond_key, seed=42 + idx) for idx, im in enumerate(clean_images)]

        for model_name, (clf, feat_mode) in ml_models.items():
            if feat_mode == "raw":
                X = np.vstack([extract_raw_features(im) for im in perturbed])
            else:
                X = np.vstack([extract_classical_features(im, use_clahe=True) for im in perturbed])
            y_pred = clf.predict(X)
            records.append({
                "model": model_name,
                "condition_key": cond_key,
                "condition": cond_label,
                "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
                "f1_macro": round(float(f1_score(y_true, y_pred, average="macro")), 4),
            })

        for model_name, (m, arch, mode, _, device) in dl_models.items():
            y_pred = predict_dl_batch(m, perturbed, mode=mode, device=device)
            records.append({
                "model": model_name,
                "condition_key": cond_key,
                "condition": cond_label,
                "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
                "f1_macro": round(float(f1_score(y_true, y_pred, average="macro")), 4),
            })

    df_res = pd.DataFrame(records)
    # Tính độ suy giảm (Delta Accuracy so với 'clean')
    clean_map = df_res[df_res["condition_key"] == "clean"].set_index("model")["accuracy"].to_dict()
    df_res["acc_drop_pct"] = df_res.apply(
        lambda r: round((clean_map.get(r["model"], r["accuracy"]) - r["accuracy"]) * 100.0, 2),
        axis=1,
    )
    df_res.to_csv(out_dir / "robustness_results.csv", index=False)
    return df_res


def run_ablation_study(df_eval: pd.DataFrame, models_dir: Path, out_dir: Path) -> pd.DataFrame:
    """Thí nghiệm loại bỏ từng thành phần trên Baseline SVM Preprocessed (và ResNet50 nếu có)."""
    y_true = np.array([LABEL_TO_IDX[lbl] for lbl in df_eval["label"]], dtype=np.int64)
    images = [cv2.imread(str(p)) for p in df_eval["filepath"]]

    svm_path = models_dir / "baseline_svm_preprocessed.pkl"
    if not svm_path.exists():
        print("[Luu y] Chua co baseline_svm_preprocessed.pkl de chay Ablation Study.")
        return pd.DataFrame()
    svm_clf = joblib.load(svm_path)

    ablation_configs = [
        ("1. Full Pipeline (Đầy đủ)", True, True, True, True),
        ("2. Bỏ Bilateral Denoising", False, True, True, True),
        ("3. Bỏ CLAHE (kênh L)", True, False, True, True),
        ("4. Bỏ Morphology & Watershed", True, True, False, True),
        ("5. Bỏ cắt vùng ROI (Toàn ảnh)", True, True, True, False),
    ]

    rows = []
    for cfg_name, bil, clahe, mw, roi in tqdm(ablation_configs, desc="Ablation Study"):
        X = np.vstack([
            extract_ablation_features(im, use_bilateral=bil, use_clahe=clahe, use_morph_watershed=mw, use_roi_crop=roi)
            for im in images
        ])
        y_pred = svm_clf.predict(X)
        rows.append({
            "config": cfg_name,
            "use_bilateral": bil,
            "use_clahe": clahe,
            "use_morph_watershed": mw,
            "use_roi_crop": roi,
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "f1_macro": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        })

    df_abl = pd.DataFrame(rows)
    full_acc = df_abl.iloc[0]["accuracy"]
    df_abl["delta_vs_full_pct"] = ((df_abl["accuracy"] - full_acc) * 100.0).round(2)
    df_abl.to_csv(out_dir / "ablation_results.csv", index=False)
    return df_abl


def run_cross_dataset_eval(external_dir: Path, models_dir: Path, out_dir: Path) -> pd.DataFrame:
    """Đánh giá mở rộng trên bộ dữ liệu khác (cấu trúc <external_dir>/<CLASS>/*.jpg|jpeg|png)."""
    if not external_dir.exists():
        print(f"[Cross-Dataset] Khong tim thay thu muc ngoai: {external_dir}")
        return pd.DataFrame()

    images, y_true = [], []
    for cls in WBC_CLASSES:
        cls_dir = external_dir / cls
        if not cls_dir.exists():
            continue
        for p in sorted(cls_dir.glob("*.*")):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                im = cv2.imread(str(p))
                if im is not None:
                    images.append(im)
                    y_true.append(LABEL_TO_IDX[cls])

    if not images:
        print(f"[Cross-Dataset] Thu muc {external_dir} khong co anh hop le theo 4 lop {WBC_CLASSES}.")
        return pd.DataFrame()

    y_true_arr = np.array(y_true, dtype=np.int64)
    rows = []

    for fname, label, feat_mode in [
        ("baseline_svm_raw.pkl", "SVM (Raw)", "raw"),
        ("baseline_svm_preprocessed.pkl", "SVM (Preprocessed)", "preprocessed"),
        ("baseline_rf_preprocessed.pkl", "RandomForest (Preprocessed)", "preprocessed"),
    ]:
        fpath = models_dir / fname
        if fpath.exists():
            clf = joblib.load(fpath)
            X = np.vstack([
                extract_raw_features(im) if feat_mode == "raw" else extract_classical_features(im, use_clahe=True)
                for im in images
            ])
            y_pred = clf.predict(X)
            rows.append({
                "dataset": external_dir.name,
                "n_samples": len(images),
                "model": label,
                "accuracy": round(float(accuracy_score(y_true_arr, y_pred)), 4),
                "f1_macro": round(float(f1_score(y_true_arr, y_pred, average="macro")), 4),
            })

    for fname, label in [
        ("mobilenetv2_raw.pth", "MobileNetV2 (Raw)"),
        ("mobilenetv2_fixed_roi.pth", "MobileNetV2 (Fixed-ROI)"),
        ("resnet50_raw.pth", "ResNet50 (Raw)"),
        ("resnet50_fixed_roi.pth", "ResNet50 (Fixed-ROI)"),
    ]:
        fpath = models_dir / fname
        if fpath.exists():
            m, _, mode, _, device = load_dl_checkpoint(fpath)
            y_pred = predict_dl_batch(m, images, mode=mode, device=device)
            rows.append({
                "dataset": external_dir.name,
                "n_samples": len(images),
                "model": label,
                "accuracy": round(float(accuracy_score(y_true_arr, y_pred)), 4),
                "f1_macro": round(float(f1_score(y_true_arr, y_pred, average="macro")), 4),
            })

    df_ext = pd.DataFrame(rows)
    df_ext.to_csv(out_dir / "cross_dataset_results.csv", index=False)
    return df_ext


def generate_robustness_figures(
    sample_img_bgr: np.ndarray,
    df_rob: pd.DataFrame,
    df_abl: pd.DataFrame,
    fig_dir: Path,
):
    """Xuất các biểu đồ 300 DPI cho Báo cáo mục 2.2 - 2.5."""
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Minh họa các điều kiện suy biến trên 1 ảnh thật
    fig, axes = plt.subplots(3, 4, figsize=(15, 10))
    for ax, (cond_key, cond_label) in zip(axes.ravel(), PERTURBATION_GROUPS):
        im = apply_perturbation(sample_img_bgr, cond_key, seed=42)
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_title(cond_label, fontsize=10, fontweight="bold")
        ax.axis("off")
    plt.suptitle("Minh họa 12 điều kiện kiểm thử Độ bền vững (Ánh sáng, Nhiễu, Mờ, Góc chụp, Độ phân giải)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fig_dir / "perturbation_samples.png", dpi=300)
    plt.close()

    # 2. Heatmap Accuracy (%) qua các điều kiện suy biến
    if not df_rob.empty:
        piv = df_rob.pivot(index="condition", columns="model", values="accuracy") * 100.0
        order = [lbl for _, lbl in PERTURBATION_GROUPS if lbl in piv.index]
        piv = piv.loc[order]
        plt.figure(figsize=(12, 7))
        sns.heatmap(piv, annot=True, fmt=".1f", cmap="YlGnBu", vmin=20, vmax=100)
        plt.title("Độ chính xác (%) của các mô hình trước 12 điều kiện suy biến ảnh", fontweight="bold")
        plt.xlabel("Mô hình")
        plt.ylabel("Điều kiện đầu vào")
        plt.tight_layout()
        plt.savefig(fig_dir / "robustness_heatmap.png", dpi=300)
        plt.close()

    # 3. Biểu đồ Ablation Study
    if not df_abl.empty:
        fig, ax = plt.subplots(figsize=(9.5, 5))
        colors = ["#2e8b57" if i == 0 else "#4682b4" for i in range(len(df_abl))]
        bars = ax.barh(df_abl["config"][::-1], (df_abl["accuracy"] * 100)[::-1], color=colors[::-1])
        ax.set_xlim(0, 105)
        ax.set_xlabel("Accuracy (%)")
        ax.set_title("Thí nghiệm Ablation Study: Ảnh hưởng khi loại bỏ từng thành phần Pipeline", fontweight="bold")
        ax.grid(axis="x", alpha=0.3)
        ax.bar_label(bars, fmt="%.2f%%", padding=4, fontsize=9.5)
        plt.tight_layout()
        plt.savefig(fig_dir / "ablation_study.png", dpi=300)
        plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-samples", type=int, default=600, help="So mau phan tang tu test.csv (0 = toan bo)")
    parser.add_argument("--external-dir", type=str, default="", help="Thu muc du lieu ngoai (tuy chon)")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    processed_dir = project_root / "data" / "processed"
    models_dir = project_root / "models"
    out_dir = project_root / "outputs"
    fig_dir = out_dir / "figures" / "05_robustness_ablation"

    df_test = pd.read_csv(processed_dir / "test.csv")
    df_eval = stratified_sample(df_test, args.max_samples)
    print(f"Danh gia Robustness & Ablation tren {len(df_eval)} mau (Test goc: {len(df_test)}).")

    df_rob = run_robustness_evaluation(df_eval, models_dir, out_dir)
    df_abl = run_ablation_study(df_eval, models_dir, out_dir)

    ext_path = Path(args.external_dir) if args.external_dir else (project_root / "data" / "raw" / "blood-cells" / "TEST_SIMPLE")
    df_ext = run_cross_dataset_eval(ext_path, models_dir, out_dir)

    sample_img = cv2.imread(str(df_eval["filepath"].iloc[0]))
    generate_robustness_figures(sample_img, df_rob, df_abl, fig_dir)

    print("\n=== KET QUA ROBUSTNESS (TOM TAT) ===")
    if not df_rob.empty:
        print(df_rob.pivot(index="condition", columns="model", values="accuracy").round(4))
    if not df_abl.empty:
        print("\n=== KET QUA ABLATION STUDY ===")
        print(df_abl[["config", "accuracy", "f1_macro", "delta_vs_full_pct"]])
    if not df_ext.empty:
        print("\n=== KET QUA CROSS-DATASET / TEST_SIMPLE ===")
        print(df_ext)


if __name__ == "__main__":
    main()
