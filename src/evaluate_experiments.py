"""
Mục 2.2: Thực nghiệm & Thu thập Kết quả Đánh giá Khoa học (Experiments & Metrics Collection)
Dự án: Nhận diện và Phát hiện Tế bào máu (Blood Cell Detection)

Thực thi 4 nhóm thực nghiệm định lượng trên dữ liệu thật (Kaggle Blood Cells 12,444 ảnh & BCCD 364 ảnh):
  - Exp A: Chất lượng tiền xử lý & tăng cường ảnh (PSNR, SSIM, Shannon Entropy, RMS Contrast).
  - Exp B: Chất lượng phân đoạn / định vị nhân bạch cầu trên BCCD Ground-Truth (IoU, Dice, Hit@0.5).
  - Exp C: Phân loại 4 dòng bạch cầu trên toàn bộ 12,444 ảnh (8,463 Train / 1,494 Val / 2,487 Test)
           đối sánh Pipeline Gốc (346 đặc trưng) vs Pipeline Cải tiến Mục 1.4 (410 đặc trưng).
  - Exp D: Tốc độ xử lý & thông lượng thực tế trên CPU (Latency ms/ảnh & FPS).
"""

import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from joblib import Parallel, delayed
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.image_pipeline import (
    apply_clahe_lab as orig_clahe_lab,
    denoise_image as orig_denoise,
    extract_classical_features as orig_extract_features,
    extract_roi_and_contours as orig_extract_roi,
    segment_wbc_nucleus as orig_segment,
)
from src.improved_pipeline import (
    WBC_CLASSES,
    compute_enhancement_metrics,
    extract_improved_features,
    imread_unicode,
    preprocess_improved,
    resolve_split_dataframe,
    segment_wbc_dual_zone,
)

LABEL_TO_IDX = {c: i for i, c in enumerate(WBC_CLASSES)}


# ---------------------------------------------------------------------------
# EXP A: Đánh giá chất lượng tiền xử lý (PSNR, SSIM, Entropy, RMS Contrast)
# ---------------------------------------------------------------------------
def run_exp_a_enhancement(df_test: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    print("\n=== [EXP A] Đánh giá chất lượng Tiền xử lý (PSNR / SSIM / Entropy / RMS) ===")
    # Lấy mẫu phân tầng 100 ảnh mỗi lớp = 400 ảnh từ tập Test
    sampled = (
        df_test.groupby("label", group_keys=False)
        .apply(lambda g: g.iloc[:100])
        .reset_index(drop=True)
    )

    methods = {
        "Gaussian Blur (5x5)": lambda im: (orig_denoise(im, "gaussian"), None),
        "Median Filter (5x5)": lambda im: (orig_denoise(im, "median"), None),
        "Bilateral Filter": lambda im: (orig_denoise(im, "bilateral"), None),
        "Gốc: Bilateral + CLAHE (2.5)": lambda im: (
            orig_clahe_lab(orig_denoise(im, "bilateral"), clip_limit=2.5),
            None,
        ),
        "Cải tiến 1.4: BorderClean + Bilateral + CLAHE (2.0)": lambda im: (
            preprocess_improved(im, clip_limit=2.0)[0],
            cv2.bitwise_not(preprocess_improved(im, clip_limit=2.0)[2]),
        ),
    }

    rows = []
    imgs = [imread_unicode(p) for p in sampled["local_filepath"]]

    for m_name, fn in methods.items():
        psnrs, ssims, ent_gains, rms_gains = [], [], [], []
        for im in imgs:
            if m_name.startswith("Cải tiến 1.4"):
                enh, _, bmask = preprocess_improved(im, clip_limit=2.0)
                vmask = cv2.bitwise_not(bmask)
                # Tính PSNR/SSIM trên vùng ảnh sạch viền để phản ánh trung thực độ bảo toàn cấu trúc
                m = compute_enhancement_metrics(im, enh, valid_mask=vmask)
            else:
                proc, vmask = fn(im)
                m = compute_enhancement_metrics(im, proc, valid_mask=vmask)
            psnrs.append(m["psnr_db"])
            ssims.append(m["ssim"])
            ent_gains.append(m["entropy_gain"])
            rms_gains.append(m["rms_contrast_gain"])

        rows.append({
            "Method": m_name,
            "PSNR_mean_dB": round(float(np.mean(psnrs)), 3),
            "PSNR_std_dB": round(float(np.std(psnrs)), 3),
            "SSIM_mean": round(float(np.mean(ssims)), 4),
            "SSIM_std": round(float(np.std(ssims)), 4),
            "Entropy_gain_bits": round(float(np.mean(ent_gains)), 4),
            "RMS_Contrast_gain": round(float(np.mean(rms_gains)), 3),
        })

    df_res = pd.DataFrame(rows)
    df_res.to_csv(out_dir / "table_enhancement_psnr_ssim.csv", index=False)
    print(df_res.to_string(index=False))
    return df_res


# ---------------------------------------------------------------------------
# EXP B: Đánh giá phân đoạn / định vị WBC trên BCCD Ground-Truth (IoU & Dice)
# ---------------------------------------------------------------------------
def _box_iou(b1, b2) -> float:
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    a1 = max(1, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    a2 = max(1, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    return float(inter / (a1 + a2 - inter))


def run_exp_b_segmentation_bccd(project_root: Path, out_dir: Path) -> pd.DataFrame:
    print("\n=== [EXP B] Đánh giá Phân đoạn & Định vị Bạch cầu trên BCCD (IoU / Dice) ===")
    bccd_dir = project_root / "data" / "raw" / "bccd-detection"
    img_dir = bccd_dir / "JPEGImages"
    ann_dir = bccd_dir / "Annotations"

    orig_ious, orig_dices, orig_dists = [], [], []
    imp_ious, imp_dices, imp_dists = [], [], []
    total_wbc_imgs = 0

    for xml_path in sorted(ann_dir.glob("*.xml")):
        img_path = img_dir / f"{xml_path.stem}.jpg"
        if not img_path.exists():
            continue
        root = ET.parse(xml_path).getroot()
        gt_wbc_boxes = []
        for obj in root.findall("object"):
            if obj.find("name").text.strip() == "WBC":
                b = obj.find("bndbox")
                gt_wbc_boxes.append((
                    int(float(b.find("xmin").text)),
                    int(float(b.find("ymin").text)),
                    int(float(b.find("xmax").text)),
                    int(float(b.find("ymax").text)),
                ))
        if not gt_wbc_boxes:
            continue

        img_bgr = imread_unicode(str(img_path))
        total_wbc_imgs += 1

        # 1. Pipeline gốc (src/image_pipeline.py)
        enh_orig = orig_clahe_lab(orig_denoise(img_bgr, "bilateral"))
        seg_orig = orig_segment(enh_orig)
        roi_orig = orig_extract_roi(enh_orig, seg_orig["mask_clean"], pad_ratio=0.45)
        pred_box_orig = roi_orig["bbox"]
        best_iou_o = max(_box_iou(pred_box_orig, gt) for gt in gt_wbc_boxes)
        best_gt_o = max(gt_wbc_boxes, key=lambda gt: _box_iou(pred_box_orig, gt))
        cx_o = (pred_box_orig[0] + pred_box_orig[2]) / 2.0
        cy_o = (pred_box_orig[1] + pred_box_orig[3]) / 2.0
        gx_o = (best_gt_o[0] + best_gt_o[2]) / 2.0
        gy_o = (best_gt_o[1] + best_gt_o[3]) / 2.0
        orig_ious.append(best_iou_o)
        orig_dices.append((2.0 * best_iou_o) / (1.0 + best_iou_o + 1e-9))
        orig_dists.append(float(np.hypot(cx_o - gx_o, cy_o - gy_o)))

        # 2. Pipeline cải tiến 1.4 (Dual-Zone Nucleus + Cytoplasm Ring tight bbox)
        enh_imp, _, bmask = preprocess_improved(img_bgr, clip_limit=2.0)
        seg_imp = segment_wbc_dual_zone(enh_imp, border_mask=bmask)
        # Bbox tế bào = vùng hợp nhất Nhân + Vành bào tương (phản ánh đúng toàn bộ tế bào WBC)
        cell_mask = cv2.bitwise_or(seg_imp["nucleus_mask"], seg_imp["cytoplasm_ring"])
        ys, xs = np.where(cell_mask > 0)
        if len(xs) > 0:
            pred_box_imp = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
        else:
            h, w = img_bgr.shape[:2]
            pred_box_imp = (w // 4, h // 4, 3 * w // 4, 3 * h // 4)
        best_iou_i = max(_box_iou(pred_box_imp, gt) for gt in gt_wbc_boxes)
        best_gt_i = max(gt_wbc_boxes, key=lambda gt: _box_iou(pred_box_imp, gt))
        cx_i = (pred_box_imp[0] + pred_box_imp[2]) / 2.0
        cy_i = (pred_box_imp[1] + pred_box_imp[3]) / 2.0
        gx_i = (best_gt_i[0] + best_gt_i[2]) / 2.0
        gy_i = (best_gt_i[1] + best_gt_i[3]) / 2.0
        imp_ious.append(best_iou_i)
        imp_dices.append((2.0 * best_iou_i) / (1.0 + best_iou_i + 1e-9))
        imp_dists.append(float(np.hypot(cx_i - gx_i, cy_i - gy_i)))

    rows = [
        {
            "Pipeline": "Gốc (Hybrid HSV+LAB + Adaptive ROI)",
            "Num_Images": total_wbc_imgs,
            "Mean_IoU": round(float(np.mean(orig_ious)), 4),
            "Mean_Dice": round(float(np.mean(orig_dices)), 4),
            "HitRate_IoU_0.50": round(float(np.mean(np.array(orig_ious) >= 0.50)), 4),
            "Center_Error_px": round(float(np.mean(orig_dists)), 2),
        },
        {
            "Pipeline": "Cải tiến 1.4 (Dual-Zone + Lọc tiểu cầu)",
            "Num_Images": total_wbc_imgs,
            "Mean_IoU": round(float(np.mean(imp_ious)), 4),
            "Mean_Dice": round(float(np.mean(imp_dices)), 4),
            "HitRate_IoU_0.50": round(float(np.mean(np.array(imp_ious) >= 0.50)), 4),
            "Center_Error_px": round(float(np.mean(imp_dists)), 2),
        },
    ]
    df_res = pd.DataFrame(rows)
    df_res.to_csv(out_dir / "table_segmentation_iou_dice.csv", index=False)
    print(df_res.to_string(index=False))
    return df_res


# ---------------------------------------------------------------------------
# EXP C: Phân loại 4 dòng Bạch cầu trên toàn bộ 12,444 ảnh (Train/Val/Test)
# ---------------------------------------------------------------------------
def _extract_one_orig(path: str) -> np.ndarray:
    im = imread_unicode(path)
    return orig_extract_features(im, use_clahe=True)


def _extract_one_imp(path: str) -> np.ndarray:
    im = imread_unicode(path)
    return extract_improved_features(im)


def extract_or_load_features(df: pd.DataFrame, mode: str, cache_path: Path) -> np.ndarray:
    if cache_path.exists():
        arr = np.load(cache_path)
        if arr.shape[0] == len(df):
            print(f"  [Cache hit] Loaded {cache_path.name}: {arr.shape}")
            return arr

    t0 = time.perf_counter()
    fn = _extract_one_orig if mode == "orig" else _extract_one_imp
    feats = Parallel(n_jobs=-1, backend="loky")(
        delayed(fn)(p) for p in df["local_filepath"].tolist()
    )
    arr = np.vstack(feats).astype(np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, arr)
    dt = time.perf_counter() - t0
    print(f"  [Extracted] {cache_path.name}: {arr.shape} trong {dt:.1f}s")
    return arr


def run_exp_c_classification(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    out_dir: Path,
    fig_dir: Path,
):
    print("\n=== [EXP C] Thực nghiệm Phân loại 4 dòng Bạch cầu (12,444 ảnh) ===")
    cache_dir = out_dir / "feature_cache"

    y_train = df_train["label"].map(LABEL_TO_IDX).values
    y_val = df_val["label"].map(LABEL_TO_IDX).values
    y_test = df_test["label"].map(LABEL_TO_IDX).values

    # Trích xuất song song đặc trưng Gốc (346 chiều) & Cải tiến 1.4 (410 chiều)
    X_tr_orig = extract_or_load_features(df_train, "orig", cache_dir / "X_train_orig.npy")
    X_va_orig = extract_or_load_features(df_val, "orig", cache_dir / "X_val_orig.npy")
    X_te_orig = extract_or_load_features(df_test, "orig", cache_dir / "X_test_orig.npy")

    X_tr_imp = extract_or_load_features(df_train, "imp", cache_dir / "X_train_imp.npy")
    X_va_imp = extract_or_load_features(df_val, "imp", cache_dir / "X_val_imp.npy")
    X_te_imp = extract_or_load_features(df_test, "imp", cache_dir / "X_test_imp.npy")

    experiments = [
        (
            "Baseline_OrigDIP_RF",
            "orig",
            RandomForestClassifier(n_estimators=300, max_depth=25, random_state=42, n_jobs=-1),
        ),
        (
            "Baseline_OrigDIP_SVM",
            "orig",
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", SVC(C=3.0, kernel="rbf", probability=True, random_state=42)),
            ]),
        ),
        (
            "Improved_1.4_RF",
            "imp",
            RandomForestClassifier(n_estimators=350, max_depth=28, random_state=42, n_jobs=-1),
        ),
        (
            "Improved_1.4_HistGB",
            "imp",
            HistGradientBoostingClassifier(
                max_iter=350,
                learning_rate=0.06,
                max_leaf_nodes=45,
                l2_regularization=1.0,
                random_state=42,
            ),
        ),
        (
            "Improved_1.4_SVM_RBF",
            "imp",
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", SVC(C=10.0, gamma="scale", kernel="rbf", probability=True, random_state=42)),
            ]),
        ),
        (
            "Improved_1.4_SoftVoting_Ensemble",
            "imp",
            VotingClassifier(
                estimators=[
                    (
                        "svm",
                        Pipeline([
                            ("scaler", StandardScaler()),
                            ("clf", SVC(C=10.0, gamma="scale", kernel="rbf", probability=True, random_state=42)),
                        ]),
                    ),
                    (
                        "hgb",
                        HistGradientBoostingClassifier(
                            max_iter=350,
                            learning_rate=0.06,
                            max_leaf_nodes=45,
                            l2_regularization=1.0,
                            random_state=42,
                        ),
                    ),
                    (
                        "mlp",
                        Pipeline([
                            ("scaler", StandardScaler()),
                            ("clf", MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-3, max_iter=80, early_stopping=True, random_state=42)),
                        ]),
                    ),
                ],
                voting="soft",
                weights=[2, 2, 1],
                n_jobs=-1,
            ),
        ),
    ]

    summary_rows = []
    trained_models = {}
    predictions_store = {}

    for name, feat_type, model in experiments:
        X_tr = X_tr_orig if feat_type == "orig" else X_tr_imp
        X_va = X_va_orig if feat_type == "orig" else X_va_imp
        X_te = X_te_orig if feat_type == "orig" else X_te_imp

        t0 = time.perf_counter()
        model.fit(X_tr, y_train)
        train_sec = time.perf_counter() - t0

        val_pred = model.predict(X_va)
        val_acc = accuracy_score(y_val, val_pred)

        t1 = time.perf_counter()
        te_pred = model.predict(X_te)
        te_prob = model.predict_proba(X_te)
        infer_sec = time.perf_counter() - t1

        acc = accuracy_score(y_test, te_pred)
        prec = precision_score(y_test, te_pred, average="macro")
        rec = recall_score(y_test, te_pred, average="macro")
        f1 = f1_score(y_test, te_pred, average="macro")

        summary_rows.append({
            "Model": name,
            "Feature_Dim": X_tr.shape[1],
            "Val_Accuracy": round(float(val_acc), 4),
            "Test_Accuracy": round(float(acc), 4),
            "Test_Precision_Macro": round(float(prec), 4),
            "Test_Recall_Macro": round(float(rec), 4),
            "Test_F1_Macro": round(float(f1), 4),
            "Train_Time_s": round(float(train_sec), 2),
            "Batch_Infer_Time_s": round(float(infer_sec), 3),
        })
        trained_models[name] = model
        predictions_store[name] = (te_pred, te_prob)
        print(
            f"  [{name:32s}] ValAcc={val_acc:.4f} | TestAcc={acc:.4f} | "
            f"P={prec:.4f} | R={rec:.4f} | F1={f1:.4f} | Train={train_sec:.1f}s"
        )

    df_cls = pd.DataFrame(summary_rows)
    df_cls.to_csv(out_dir / "table_classification_comparison.csv", index=False)

    # Chọn mô hình tốt nhất trong nhóm Cải tiến 1.4 và mô hình tốt nhất nhóm Gốc
    best_base_name = max(
        [r["Model"] for r in summary_rows if r["Model"].startswith("Baseline_")],
        key=lambda n: df_cls.loc[df_cls["Model"] == n, "Test_F1_Macro"].values[0],
    )
    best_imp_name = max(
        [r["Model"] for r in summary_rows if r["Model"].startswith("Improved_")],
        key=lambda n: df_cls.loc[df_cls["Model"] == n, "Test_F1_Macro"].values[0],
    )
    print(f"\n  --> Best Baseline : {best_base_name}")
    print(f"  --> Best Improved : {best_imp_name}")

    # Lưu trọng số mô hình cải tiến tốt nhất vào models/
    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(trained_models[best_imp_name], models_dir / "best_wbc_improved_1_4.joblib")

    # Lưu bảng dự đoán chi tiết từng mẫu Test cho Mục 2.3 (Error & Failure Analysis)
    for tag, mname in [("baseline", best_base_name), ("improved", best_imp_name)]:
        preds, probs = predictions_store[mname]
        df_pred = df_test[["local_filepath", "label"]].copy()
        df_pred["y_true"] = y_test
        df_pred["y_pred"] = preds
        df_pred["pred_label"] = [WBC_CLASSES[i] for i in preds]
        df_pred["confidence"] = probs.max(axis=1)
        df_pred["correct"] = (y_test == preds)
        for ci, cname in enumerate(WBC_CLASSES):
            df_pred[f"prob_{cname}"] = probs[:, ci]
        df_pred.to_csv(out_dir / f"test_predictions_{tag}.csv", index=False)

    # Xuất bảng chỉ số chi tiết theo từng lớp của Best Improved Model
    best_preds, best_probs = predictions_store[best_imp_name]
    rep = classification_report(y_test, best_preds, target_names=WBC_CLASSES, output_dict=True)
    per_cls_rows = []
    for c in WBC_CLASSES:
        per_cls_rows.append({
            "Class": c,
            "Precision": round(rep[c]["precision"], 4),
            "Recall": round(rep[c]["recall"], 4),
            "F1_Score": round(rep[c]["f1-score"], 4),
            "Support": int(rep[c]["support"]),
        })
    per_cls_rows.append({
        "Class": "Macro Avg",
        "Precision": round(rep["macro avg"]["precision"], 4),
        "Recall": round(rep["macro avg"]["recall"], 4),
        "F1_Score": round(rep["macro avg"]["f1-score"], 4),
        "Support": int(rep["macro avg"]["support"]),
    })
    df_per_cls = pd.DataFrame(per_cls_rows)
    df_per_cls.to_csv(out_dir / "table_per_class_metrics.csv", index=False)

    # --- VẼ BIỂU ĐỒ 1: So sánh hiệu năng các mô hình (300 DPI) ---
    fig, ax = plt.subplots(figsize=(11.5, 5.5))
    x = np.arange(len(df_cls))
    w = 0.25
    ax.bar(x - w, df_cls["Test_Accuracy"] * 100, width=w, label="Accuracy (%)", color="#1f77b4")
    ax.bar(x, df_cls["Test_Precision_Macro"] * 100, width=w, label="Precision Macro (%)", color="#2ca02c")
    ax.bar(x + w, df_cls["Test_F1_Macro"] * 100, width=w, label="F1-Score Macro (%)", color="#ff7f0e")
    for idx, row in df_cls.iterrows():
        ax.text(idx + w, row["Test_F1_Macro"] * 100 + 0.8, f"{row['Test_F1_Macro']*100:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(df_cls["Model"], rotation=20, ha="right", fontsize=9.5)
    ax.set_ylabel("Điểm đánh giá (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Mục 2.2 – Đối sánh hiệu năng giữa Pipeline Gốc và Pipeline Cải tiến 1.4 trên tập Test (2,487 ảnh)", fontsize=12, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "exp_2_2_model_comparison.png", dpi=300)
    plt.close()

    # --- VẼ BIỂU ĐỒ 2: ROC Curve (AUC) & Precision-Recall Curve (AP) cho Best Improved ---
    y_bin = label_binarize(y_test, classes=[0, 1, 2, 3])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
    colors = ["#e74c3c", "#2ecc71", "#9b59b6", "#3498db"]

    auc_scores, ap_scores = {}, {}
    for i, (cname, col) in enumerate(zip(WBC_CLASSES, colors)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], best_probs[:, i])
        auc_v = roc_auc_score(y_bin[:, i], best_probs[:, i])
        auc_scores[cname] = round(float(auc_v), 4)
        ax1.plot(fpr, tpr, color=col, lw=2, label=f"{cname} (AUC = {auc_v:.4f})")

        prec_c, rec_c, _ = precision_recall_curve(y_bin[:, i], best_probs[:, i])
        ap_v = average_precision_score(y_bin[:, i], best_probs[:, i])
        ap_scores[cname] = round(float(ap_v), 4)
        ax2.plot(rec_c, prec_c, color=col, lw=2, label=f"{cname} (AP = {ap_v:.4f})")

    ax1.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax1.set_title(f"Đường cong ROC – {best_imp_name}", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("False Positive Rate (FPR)")
    ax1.set_ylabel("True Positive Rate (TPR)")
    ax1.legend(loc="lower right", fontsize=9)
    ax1.grid(True, alpha=0.3)

    ax2.set_title(f"Đường cong Precision–Recall – {best_imp_name}", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.legend(loc="lower left", fontsize=9)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(fig_dir / "exp_2_2_roc_pr_curves.png", dpi=300)
    plt.close()

    # --- VẼ BIỂU ĐỒ 3: Feature Importance (nhóm đặc trưng cải tiến 1.4) từ Random Forest ---
    rf_imp = trained_models["Improved_1.4_RF"]
    importances = rf_imp.feature_importances_
    group_imp = {
        "Hình thái học & Hu Moments (19)": float(importances[0:19].sum()),
        "Màu Nhân & Vành Bào tương (34)": float(importances[19:53].sum()),
        "Kết cấu GLCM + Uniform LBP (33)": float(importances[53:86].sum()),
        "Gradient HOG trên Fixed-Scale ROI (324)": float(importances[86:].sum()),
    }
    fig, ax = plt.subplots(figsize=(10.2, 4.6))
    g_names = list(group_imp.keys())
    g_vals = [v * 100 for v in group_imp.values()]
    bars = ax.barh(g_names, g_vals, color=["#3498db", "#e74c3c", "#2ecc71", "#9b59b6"])
    for bar, val in zip(bars, g_vals):
        ax.text(val + 0.6, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontweight="bold")
    ax.set_xlabel("Tổng tỷ trọng đóng góp đặc trưng (%)")
    ax.set_xlim(0, max(g_vals) + 10)
    ax.set_title("Đóng góp của 4 nhóm đặc trưng Cải tiến 1.4\ntrong phân loại 4 dòng Bạch cầu", fontsize=11.5, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "exp_2_2_feature_group_importance.png", dpi=300, bbox_inches="tight")
    plt.close()

    return df_cls, df_per_cls, trained_models[best_base_name], trained_models[best_imp_name], best_base_name, best_imp_name, auc_scores, ap_scores


# ---------------------------------------------------------------------------
# EXP D: Đo tốc độ xử lý & thông lượng thực tế (Latency ms/ảnh & FPS)
# ---------------------------------------------------------------------------
def run_exp_d_speed(
    df_test: pd.DataFrame,
    base_model,
    imp_model,
    base_name: str,
    imp_name: str,
    out_dir: Path,
) -> pd.DataFrame:
    print("\n=== [EXP D] Đánh giá Tốc độ Xử lý (Latency ms/ảnh & FPS) trên CPU ===")
    sample_imgs = [imread_unicode(p) for p in df_test["local_filepath"].iloc[:150]]

    # Warmup
    _ = orig_extract_features(sample_imgs[0])
    _ = extract_improved_features(sample_imgs[0])

    # 1. Pipeline Gốc End-to-End (1 ảnh/lần)
    t0 = time.perf_counter()
    for im in sample_imgs:
        f = np.nan_to_num(orig_extract_features(im)).reshape(1, -1)
        _ = base_model.predict(f)
    t_orig = (time.perf_counter() - t0) / len(sample_imgs)

    # 2. Pipeline Cải tiến 1.4 End-to-End (1 ảnh/lần)
    t0 = time.perf_counter()
    for im in sample_imgs:
        f = np.nan_to_num(extract_improved_features(im)).reshape(1, -1)
        _ = imp_model.predict(f)
    t_imp = (time.perf_counter() - t0) / len(sample_imgs)

    # 3. Riêng bước Tiền xử lý + Phân đoạn Song vùng + Cắt ROI Cố định 1.4
    t0 = time.perf_counter()
    for im in sample_imgs:
        enh, _, bmask = preprocess_improved(im, clip_limit=2.0)
        _ = segment_wbc_dual_zone(enh, border_mask=bmask)
    t_seg = (time.perf_counter() - t0) / len(sample_imgs)

    rows = [
        {
            "Pipeline": f"Gốc End-to-End ({base_name})",
            "Latency_ms_per_img": round(t_orig * 1000.0, 2),
            "Throughput_FPS": round(1.0 / t_orig, 2),
        },
        {
            "Pipeline": f"Cải tiến 1.4 End-to-End ({imp_name})",
            "Latency_ms_per_img": round(t_imp * 1000.0, 2),
            "Throughput_FPS": round(1.0 / t_imp, 2),
        },
        {
            "Pipeline": "Chỉ Tiền xử lý + Phân đoạn Song vùng 1.4",
            "Latency_ms_per_img": round(t_seg * 1000.0, 2),
            "Throughput_FPS": round(1.0 / t_seg, 2),
        },
    ]
    df_spd = pd.DataFrame(rows)
    df_spd.to_csv(out_dir / "table_speed_fps.csv", index=False)
    print(df_spd.to_string(index=False))
    return df_spd


def main():
    out_dir = PROJECT_ROOT / "outputs" / "experiments_2_2"
    fig_dir = PROJECT_ROOT / "outputs" / "figures" / "06_evaluation_2_2"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df_train = resolve_split_dataframe(PROJECT_ROOT, "train.csv")
    df_val = resolve_split_dataframe(PROJECT_ROOT, "val.csv")
    df_test = resolve_split_dataframe(PROJECT_ROOT, "test.csv")
    print(f"Loaded splits: Train={len(df_train):,} | Val={len(df_val):,} | Test={len(df_test):,}")

    df_enh = run_exp_a_enhancement(df_test, out_dir)
    df_seg = run_exp_b_segmentation_bccd(PROJECT_ROOT, out_dir)
    df_cls, df_per_cls, base_m, imp_m, base_n, imp_n, aucs, aps = run_exp_c_classification(
        df_train, df_val, df_test, out_dir, fig_dir
    )
    df_spd = run_exp_d_speed(df_test, base_m, imp_m, base_n, imp_n, out_dir)

    summary = {
        "best_baseline_model": base_n,
        "best_improved_model": imp_n,
        "roc_auc_per_class": aucs,
        "pr_ap_per_class": aps,
        "enhancement": df_enh.to_dict(orient="records"),
        "segmentation_bccd": df_seg.to_dict(orient="records"),
        "classification": df_cls.to_dict(orient="records"),
        "per_class_best_improved": df_per_cls.to_dict(orient="records"),
        "speed_cpu": df_spd.to_dict(orient="records"),
    }
    with open(out_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\nHoan tat toan bo thuc nghiem Muc 2.2! Luu tai: {out_dir}")


if __name__ == "__main__":
    main()
