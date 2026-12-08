"""
Mục 2.2: Thực nghiệm & Thu thập Kết quả Đánh giá Khoa học Toàn diện (Experiments & Metrics Collection v2)
Dự án: Nhận diện và Phát hiện Tế bào máu (Blood Cell Detection)

Thực thi 5 nhóm thực nghiệm định lượng trên dữ liệu thật (Kaggle Blood Cells 12,444 + 71 TEST_SIMPLE & BCCD 364 ảnh):
  - Exp A: Chất lượng tiền xử lý trên vùng tiêu bản hợp lệ (Masked PSNR, Masked SSIM, Entropy, RMS Contrast).
  - Exp B: Chất lượng phân đoạn / định vị tế bào Bạch cầu trên 358 ảnh BCCD Ground-Truth (IoU, Dice, Hit@0.5).
  - Exp C: Phân loại 4 dòng bạch cầu trên toàn bộ 12,444 ảnh (8,463 Train / 1,494 Val / 2,487 Test) + kiểm chứng TEST_SIMPLE (71 ảnh gốc).
  - Exp D: Tốc độ xử lý & thông lượng thực tế trên CPU (Latency ms/ảnh & FPS).
  - Exp E: Nghiên cứu loại bỏ/tích lũy từng thành phần cải tiến Mục 1.4 (Incremental Component Ablation)
           chứng minh không có bước xử lý nào dư thừa.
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
from joblib import Parallel, delayed
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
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
    collect_test_simple_dataframe,
    compute_enhancement_metrics,
    detect_black_rotation_border,
    extract_improved_features,
    imread_unicode,
    preprocess_improved,
    resolve_split_dataframe,
    segment_wbc_dual_zone,
)

LABEL_TO_IDX = {c: i for i, c in enumerate(WBC_CLASSES)}


def make_calibrated_rbf_svm(c_val: float = 10.0):
    """Tạo bộ phân loại RBF-SVM kèm hiệu chuẩn xác suất Platt/Sigmoid chuẩn scikit-learn >= 1.6 (không warning)."""
    base_svm = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(C=c_val, gamma="scale", kernel="rbf", random_state=42)),
    ])
    return CalibratedClassifierCV(estimator=base_svm, method="sigmoid", cv=3, n_jobs=-1)


# ---------------------------------------------------------------------------
# EXP A: Đánh giá chất lượng Tiền xử lý (Masked PSNR, Masked SSIM, Entropy, RMS)
# ---------------------------------------------------------------------------
def run_exp_a_enhancement(df_test: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    print("\n=== [EXP A] Đánh giá chất lượng Tiền xử lý trên vùng tiêu bản hợp lệ (400 ảnh) ===")
    sampled = pd.concat(
        [df_test[df_test["label"] == c].iloc[:100] for c in WBC_CLASSES],
        ignore_index=True,
    )
    imgs = [imread_unicode(p) for p in sampled["local_filepath"]]
    valid_masks = [cv2.bitwise_not(detect_black_rotation_border(im)) for im in imgs]

    method_specs = [
        ("Gaussian Blur (5x5)", lambda im: orig_denoise(im, "gaussian")),
        ("Median Filter (5x5)", lambda im: orig_denoise(im, "median")),
        ("Bilateral Filter (d=7)", lambda im: orig_denoise(im, "bilateral")),
        ("Gốc: Bilateral + CLAHE (clip=2.5)", lambda im: orig_clahe_lab(orig_denoise(im, "bilateral"), clip_limit=2.5)),
        ("Cải tiến 1.4: BorderClean + Bilateral + CLAHE (clip=2.0)", lambda im: preprocess_improved(im, clip_limit=2.0)[0]),
    ]

    rows = []
    for m_name, fn in method_specs:
        psnrs_v, ssims_v, psnrs_f, ent_gains, rms_gains = [], [], [], [], []
        for im, vmask in zip(imgs, valid_masks):
            proc = fn(im)
            m = compute_enhancement_metrics(im, proc, valid_mask=vmask)
            psnrs_v.append(m["psnr_valid_db"])
            ssims_v.append(m["ssim_valid"])
            psnrs_f.append(m["psnr_full_db"])
            ent_gains.append(m["entropy_gain"])
            rms_gains.append(m["rms_contrast_gain"])

        rows.append({
            "Method": m_name,
            "PSNR_Valid_dB": round(float(np.mean(psnrs_v)), 3),
            "PSNR_Valid_Std": round(float(np.std(psnrs_v)), 3),
            "SSIM_Valid": round(float(np.mean(ssims_v)), 4),
            "SSIM_Valid_Std": round(float(np.std(ssims_v)), 4),
            "PSNR_FullFrame_dB": round(float(np.mean(psnrs_f)), 3),
            "Entropy_Gain_bits": round(float(np.mean(ent_gains)), 4),
            "RMS_Contrast_Gain": round(float(np.mean(rms_gains)), 3),
        })

    df_res = pd.DataFrame(rows)
    df_res.to_csv(out_dir / "table_enhancement_psnr_ssim.csv", index=False)
    print(df_res.to_string(index=False))
    return df_res


# ---------------------------------------------------------------------------
# EXP B: Đánh giá Phân đoạn & Định vị Bạch cầu trên BCCD Ground-Truth (IoU & Dice)
# ---------------------------------------------------------------------------
def _box_iou(b1, b2) -> float:
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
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

        # 1. Pipeline gốc
        enh_orig = orig_clahe_lab(orig_denoise(img_bgr, "bilateral"))
        seg_orig = orig_segment(enh_orig)
        roi_orig = orig_extract_roi(enh_orig, seg_orig["mask_clean"], pad_ratio=0.45)
        pred_box_orig = roi_orig["bbox"]
        best_gt_o = max(gt_wbc_boxes, key=lambda gt: _box_iou(pred_box_orig, gt))
        best_iou_o = _box_iou(pred_box_orig, best_gt_o)
        orig_ious.append(best_iou_o)
        orig_dices.append((2.0 * best_iou_o) / (1.0 + best_iou_o + 1e-9))
        orig_dists.append(float(np.hypot(
            (pred_box_orig[0] + pred_box_orig[2] - best_gt_o[0] - best_gt_o[2]) / 2.0,
            (pred_box_orig[1] + pred_box_orig[3] - best_gt_o[1] - best_gt_o[3]) / 2.0,
        )))

        # 2. Pipeline Cải tiến 1.4
        enh_imp, _, bmask = preprocess_improved(img_bgr, clip_limit=2.0)
        seg_imp = segment_wbc_dual_zone(enh_imp, border_mask=bmask)
        cell_mask = cv2.bitwise_or(seg_imp["nucleus_mask"], seg_imp["cytoplasm_ring"])
        ys, xs = np.where(cell_mask > 0)
        if len(xs) > 0:
            pred_box_imp = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
        else:
            h, w = img_bgr.shape[:2]
            pred_box_imp = (w // 4, h // 4, 3 * w // 4, 3 * h // 4)
        best_gt_i = max(gt_wbc_boxes, key=lambda gt: _box_iou(pred_box_imp, gt))
        best_iou_i = _box_iou(pred_box_imp, best_gt_i)
        imp_ious.append(best_iou_i)
        imp_dices.append((2.0 * best_iou_i) / (1.0 + best_iou_i + 1e-9))
        imp_dists.append(float(np.hypot(
            (pred_box_imp[0] + pred_box_imp[2] - best_gt_i[0] - best_gt_i[2]) / 2.0,
            (pred_box_imp[1] + pred_box_imp[3] - best_gt_i[1] - best_gt_i[3]) / 2.0,
        )))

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
# EXP C & EXP E: Phân loại 4 dòng Bạch cầu & Ablation từng thành phần Mục 1.4
# ---------------------------------------------------------------------------
def _extract_one_orig(path: str) -> np.ndarray:
    return orig_extract_features(imread_unicode(path), use_clahe=True)


def _extract_one_imp(path: str) -> np.ndarray:
    return extract_improved_features(imread_unicode(path))


def extract_all_cached(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    df_simple: pd.DataFrame,
    cache_npz: Path,
):
    """Lưu cache đặc trưng vào data/processed/*.npz (đã được cấu hình sẵn trong .gitignore của nhóm)."""
    expected_dim_imp = 418
    if cache_npz.exists():
        data = np.load(cache_npz)
        if (
            "X_tr_imp" in data
            and data["X_tr_imp"].shape == (len(df_train), expected_dim_imp)
            and "X_si_imp" in data
        ):
            print(f"  [Cache hit] Nạp đặc trưng từ {cache_npz.name}")
            return {k: data[k] for k in data.files}

    def _run(df_sub, fn, label):
        t0 = time.perf_counter()
        feats = Parallel(n_jobs=-1, backend="loky")(
            delayed(fn)(p) for p in df_sub["local_filepath"].tolist()
        )
        arr = np.nan_to_num(np.vstack(feats).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        print(f"  [Extracted] {label:16s}: {arr.shape} trong {time.perf_counter() - t0:.1f}s")
        return arr

    arrays = {
        "X_tr_orig": _run(df_train, _extract_one_orig, "Train Orig (346)"),
        "X_va_orig": _run(df_val, _extract_one_orig, "Val Orig (346)"),
        "X_te_orig": _run(df_test, _extract_one_orig, "Test Orig (346)"),
        "X_si_orig": _run(df_simple, _extract_one_orig, "Simple Orig(346)"),
        "X_tr_imp": _run(df_train, _extract_one_imp, "Train Imp (418)"),
        "X_va_imp": _run(df_val, _extract_one_imp, "Val Imp (418)"),
        "X_te_imp": _run(df_test, _extract_one_imp, "Test Imp (418)"),
        "X_si_imp": _run(df_simple, _extract_one_imp, "Simple Imp (418)"),
    }
    cache_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_npz, **arrays)
    return arrays


def run_exp_c_and_e(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    df_simple: pd.DataFrame,
    out_dir: Path,
    fig_dir: Path,
):
    print("\n=== [EXP C] Thực nghiệm Phân loại 4 dòng Bạch cầu (12,444 ảnh + 71 TEST_SIMPLE) ===")
    cache_npz = PROJECT_ROOT / "data" / "processed" / "cache_features_1_4_v2.npz"
    arrs = extract_all_cached(df_train, df_val, df_test, df_simple, cache_npz)

    y_train = df_train["label"].map(LABEL_TO_IDX).values
    y_val = df_val["label"].map(LABEL_TO_IDX).values
    y_test = df_test["label"].map(LABEL_TO_IDX).values
    y_simple = df_simple["label"].map(LABEL_TO_IDX).values

    experiments = [
        (
            "Baseline_OrigDIP_RF",
            "orig",
            RandomForestClassifier(n_estimators=300, max_depth=25, random_state=42, n_jobs=-1),
        ),
        (
            "Baseline_OrigDIP_SVM",
            "orig",
            make_calibrated_rbf_svm(c_val=3.0),
        ),
        (
            "Improved_1.4_RF",
            "imp",
            RandomForestClassifier(n_estimators=350, max_depth=28, random_state=42, n_jobs=-1),
        ),
        (
            "Improved_1.4_SVM_RBF",
            "imp",
            make_calibrated_rbf_svm(c_val=10.0),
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
            "Improved_1.4_SoftVoting_Ensemble",
            "imp",
            VotingClassifier(
                estimators=[
                    ("svm", make_calibrated_rbf_svm(c_val=10.0)),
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
        X_tr = arrs["X_tr_orig"] if feat_type == "orig" else arrs["X_tr_imp"]
        X_va = arrs["X_va_orig"] if feat_type == "orig" else arrs["X_va_imp"]
        X_te = arrs["X_te_orig"] if feat_type == "orig" else arrs["X_te_imp"]
        X_si = arrs["X_si_orig"] if feat_type == "orig" else arrs["X_si_imp"]

        t0 = time.perf_counter()
        model.fit(X_tr, y_train)
        train_sec = time.perf_counter() - t0

        val_acc = accuracy_score(y_val, model.predict(X_va))

        t1 = time.perf_counter()
        te_pred = model.predict(X_te)
        te_prob = model.predict_proba(X_te)
        infer_sec = time.perf_counter() - t1

        si_acc = accuracy_score(y_simple, model.predict(X_si))
        acc = accuracy_score(y_test, te_pred)
        prec = precision_score(y_test, te_pred, average="macro")
        rec = recall_score(y_test, te_pred, average="macro")
        f1 = f1_score(y_test, te_pred, average="macro")

        summary_rows.append({
            "Model": name,
            "Feature_Dim": int(X_tr.shape[1]),
            "Val_Accuracy": round(float(val_acc), 4),
            "Test_Accuracy": round(float(acc), 4),
            "Test_Precision_Macro": round(float(prec), 4),
            "Test_Recall_Macro": round(float(rec), 4),
            "Test_F1_Macro": round(float(f1), 4),
            "TestSimple_71_Accuracy": round(float(si_acc), 4),
            "Train_Time_s": round(float(train_sec), 2),
            "Batch_Infer_Time_s": round(float(infer_sec), 3),
        })
        trained_models[name] = model
        predictions_store[name] = (te_pred, te_prob)
        print(
            f"  [{name:32s}] Val={val_acc:.4f} | TestAcc={acc:.4f} | "
            f"F1={f1:.4f} | TestSimple={si_acc:.4f} | Train={train_sec:.1f}s"
        )

    df_cls = pd.DataFrame(summary_rows)
    df_cls.to_csv(out_dir / "table_classification_comparison.csv", index=False)

    # --- EXP E: Incremental Component Ablation Study của Mục 1.4 (cùng bộ phân loại HistGB) ---
    print("\n=== [EXP E] Kiểm chứng đóng góp tích lũy từng thành phần cải tiến Mục 1.4 (Ablation) ===")
    Xtr_i, Xte_i = arrs["X_tr_imp"], arrs["X_te_imp"]
    ablation_configs = [
        (
            "0. Gốc (Adaptive ROI + 346 đặc trưng)",
            arrs["X_tr_orig"],
            arrs["X_te_orig"],
        ),
        (
            "1. + BorderClean, Fixed-Scale ROI & Màu Nhân-Bào tương cơ bản (354)",
            np.hstack([Xtr_i[:, 21:33], Xtr_i[:, 36:54], Xtr_i[:, 94:418]]),
            np.hstack([Xte_i[:, 21:33], Xte_i[:, 36:54], Xte_i[:, 94:418]]),
        ),
        (
            "2. + Hình thái học, Độ lõm Concavity & 7 Hu Moments (375)",
            np.hstack([Xtr_i[:, 0:21], Xtr_i[:, 21:33], Xtr_i[:, 36:54], Xtr_i[:, 94:418]]),
            np.hstack([Xte_i[:, 0:21], Xte_i[:, 21:33], Xte_i[:, 36:54], Xte_i[:, 94:418]]),
        ),
        (
            "3. + Độ thô Nhiễm sắc & Chỉ số Huyết học Eos/Mono (385)",
            np.hstack([Xtr_i[:, 0:61], Xtr_i[:, 94:418]]),
            np.hstack([Xte_i[:, 0:61], Xte_i[:, 94:418]]),
        ),
        (
            "4. + Kết cấu Vi thể High-Res 128x128 GLCM + LBP (Đầy đủ 418)",
            Xtr_i,
            Xte_i,
        ),
    ]
    abl_rows = []
    for step_name, Xtr_s, Xte_s in ablation_configs:
        clf_abl = HistGradientBoostingClassifier(
            max_iter=350, learning_rate=0.06, max_leaf_nodes=45, l2_regularization=1.0, random_state=42
        )
        clf_abl.fit(Xtr_s, y_train)
        p_s = clf_abl.predict(Xte_s)
        acc_s = accuracy_score(y_test, p_s)
        f1_s = f1_score(y_test, p_s, average="macro")
        abl_rows.append({
            "Ablation_Step": step_name,
            "Feature_Dim": int(Xtr_s.shape[1]),
            "Classifier": "HistGradientBoosting",
            "Test_Accuracy": round(float(acc_s), 4),
            "Test_F1_Macro": round(float(f1_s), 4),
        })
        print(f"  [{step_name:65s}] Dim={Xtr_s.shape[1]:3d} | TestAcc={acc_s:.4f} | F1={f1_s:.4f}")

    df_abl = pd.DataFrame(abl_rows)
    df_abl.to_csv(out_dir / "table_ablation_1_4_steps.csv", index=False)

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

    # Lưu trọng số chuẩn .pkl (đúng quy ước models/*.pkl trong .gitignore của nhóm)
    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(trained_models[best_imp_name], models_dir / "best_wbc_improved_1_4.pkl")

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

    # --- VẼ BIỂU ĐỒ 1: So sánh hiệu năng 6 mô hình (300 DPI) ---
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
    plt.savefig(fig_dir / "exp_2_2_model_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()

    # --- VẼ BIỂU ĐỒ 2: ROC Curve (AUC) & Precision-Recall Curve (AP) ---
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
    plt.savefig(fig_dir / "exp_2_2_roc_pr_curves.png", dpi=300, bbox_inches="tight")
    plt.close()

    # --- VẼ BIỂU ĐỒ 3: Tỷ trọng đóng góp 4 nhóm đặc trưng & Đường tiến triển Ablation ---
    rf_imp = trained_models["Improved_1.4_RF"]
    importances = rf_imp.feature_importances_
    group_imp = {
        "Hình thái, Độ lõm & Hu Moments (21)": float(importances[0:21].sum()),
        "Màu Nhân & Bào tương Nội vi (40)": float(importances[21:61].sum()),
        "Kết cấu High-Res GLCM + LBP (33)": float(importances[61:94].sum()),
        "Gradient HOG trên Fixed-Scale ROI (324)": float(importances[94:418].sum()),
    }
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(14.5, 4.8))
    g_names = list(group_imp.keys())
    g_vals = [v * 100 for v in group_imp.values()]
    bars = ax_l.barh(g_names, g_vals, color=["#3498db", "#e74c3c", "#2ecc71", "#9b59b6"])
    for bar, val in zip(bars, g_vals):
        ax_l.text(val + 0.6, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontweight="bold")
    ax_l.set_xlabel("Tổng tỷ trọng đóng góp đặc trưng (%)")
    ax_l.set_xlim(0, max(g_vals) + 12)
    ax_l.set_title("Đóng góp của 4 nhóm đặc trưng Cải tiến 1.4", fontsize=11, fontweight="bold")
    ax_l.grid(axis="x", alpha=0.3)

    steps_short = [f"Bước {i}" for i in range(len(df_abl))]
    acc_abl = df_abl["Test_Accuracy"].values * 100.0
    f1_abl = df_abl["Test_F1_Macro"].values * 100.0
    ax_r.plot(steps_short, acc_abl, "o-", lw=2.2, color="#1f77b4", label="Test Accuracy (%)")
    ax_r.plot(steps_short, f1_abl, "s--", lw=2.0, color="#ff7f0e", label="Test F1-Macro (%)")
    for i, v in enumerate(acc_abl):
        ax_r.text(i, v + 0.7, f"{v:.2f}%", ha="center", fontsize=8.8, fontweight="bold")
    ax_r.set_ylim(min(acc_abl) - 4, max(acc_abl) + 5)
    ax_r.set_ylabel("Điểm trên tập Test 2,487 ảnh (%)")
    ax_r.set_title("Đóng góp tích lũy từng bước cải tiến Mục 1.4 (Ablation)", fontsize=11, fontweight="bold")
    ax_r.legend(loc="lower right")
    ax_r.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(fig_dir / "exp_2_2_feature_group_importance.png", dpi=300, bbox_inches="tight")
    plt.close()

    return df_cls, df_per_cls, df_abl, trained_models[best_base_name], trained_models[best_imp_name], best_base_name, best_imp_name, auc_scores, ap_scores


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

    _ = orig_extract_features(sample_imgs[0])
    _ = extract_improved_features(sample_imgs[0])

    t0 = time.perf_counter()
    for im in sample_imgs:
        f = np.nan_to_num(orig_extract_features(im)).reshape(1, -1)
        _ = base_model.predict(f)
    t_orig = (time.perf_counter() - t0) / len(sample_imgs)

    t0 = time.perf_counter()
    for im in sample_imgs:
        f = np.nan_to_num(extract_improved_features(im)).reshape(1, -1)
        _ = imp_model.predict(f)
    t_imp = (time.perf_counter() - t0) / len(sample_imgs)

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
    df_simple = collect_test_simple_dataframe(PROJECT_ROOT)
    print(
        f"Loaded splits: Train={len(df_train):,} | Val={len(df_val):,} | "
        f"Test={len(df_test):,} | TestSimple={len(df_simple):,}"
    )

    df_enh = run_exp_a_enhancement(df_test, out_dir)
    df_seg = run_exp_b_segmentation_bccd(PROJECT_ROOT, out_dir)
    df_cls, df_per_cls, df_abl, base_m, imp_m, base_n, imp_n, aucs, aps = run_exp_c_and_e(
        df_train, df_val, df_test, df_simple, out_dir, fig_dir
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
        "ablation_1_4_steps": df_abl.to_dict(orient="records"),
        "per_class_best_improved": df_per_cls.to_dict(orient="records"),
        "speed_cpu": df_spd.to_dict(orient="records"),
    }
    with open(out_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\nHoan tat toan bo thuc nghiem Muc 2.2! Luu tai: {out_dir}")


if __name__ == "__main__":
    main()
