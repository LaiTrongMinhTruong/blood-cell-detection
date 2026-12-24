"""
Hệ thống Phân tích & Phân loại 4 dòng Bạch cầu qua Ảnh kính hiển vi — Phiên bản Nhánh `main`
Tập dữ liệu gốc: Kaggle `paultimothymooney/blood-cells` (12,444 ảnh)
Bộ não sử dụng (Single-source Main):
  - Improved 1.4 HistGB của Đức (418 đặc trưng Hình thái – Huyết học – Kết cấu: 93.81% Test Acc)
  - 4 mô hình Deep Learning CNN train trên tập Kaggle Main (MobileNetV2 / ResNet50 — Raw & Fixed-ROI: ~88.5–89.9% Acc)
  - Tùy chọn Baseline ML (SVM / Random Forest nếu có file .pkl cục bộ)
  - 2 Pipeline trực quan từng bước:
      1. Cải tiến Mục 1.4 (Khử góc đen xoay -> Khử nhiễu -> CLAHE -> Phân đoạn Song vùng Nhân/Bào tương -> Fixed-Scale ROI 160×160)
      2. Gốc Mục 1.3 (Khử nhiễu -> CLAHE -> Hybrid HSV+LAB -> Otsu -> Morphology -> Watershed -> Contours & ROI)
"""

from pathlib import Path
import json
import sys
import tempfile
import time
import warnings

import altair as alt
import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline_ml import WBC_CLASSES, extract_raw_features
from src.evaluate_robustness import PERTURBATION_GROUPS, apply_perturbation
from src.image_pipeline import (
    apply_clahe_lab,
    denoise_image,
    extract_classical_features,
    extract_fixed_scale_roi,
    extract_roi_and_contours,
    segment_wbc_nucleus,
)
from src.improved_pipeline import (
    clean_rotation_borders,
    compute_enhancement_metrics,
    extract_fixed_scale_roi_v2,
    extract_improved_features,
    resolve_split_dataframe,
    segment_wbc_dual_zone,
)

try:
    import torch
    from src.dl_models import (
        compute_gradcam,
        load_dl_checkpoint,
        predict_single_image,
    )

    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False


st.set_page_config(
    page_title="WBC Hematology AI (Main — Kaggle 93.8%)",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Clinical Hematology Metadata & Main Branch Model Registry
# ---------------------------------------------------------------------------
WBC_META = {
    "EOSINOPHIL": {
        "vi": "Bạch cầu ái toan (Eosinophil)",
        "color": "#e11d48",
        "bg": "#fff1f2",
        "border": "#fecdd3",
        "cue": "Nhân thường chia 2 thùy dạng kính râm; bào tương giàu hạt tròn bắt màu đỏ-cam đặc trưng.",
    },
    "LYMPHOCYTE": {
        "vi": "Bạch cầu lympho (Lymphocyte)",
        "color": "#4f46e5",
        "bg": "#eef2ff",
        "border": "#c7d2fe",
        "cue": "Nhân tròn đậm chiếm gần toàn bộ tế bào (>75% diện tích); viền bào tương rất mảnh màu xanh nhạt.",
    },
    "MONOCYTE": {
        "vi": "Bạch cầu mono (Monocyte)",
        "color": "#0d9488",
        "bg": "#f0fdfa",
        "border": "#99f6e4",
        "cue": "Kích thước lớn nhất trong 4 dòng; nhân hình hạt đậu hoặc móng ngựa lõm sâu; bào tương rộng màu xám-lam mịn.",
    },
    "NEUTROPHIL": {
        "vi": "Bạch cầu đa nhân trung tính (Neutrophil)",
        "color": "#d97706",
        "bg": "#fffbeb",
        "border": "#fde68a",
        "cue": "Nhân phân 3–5 thùy nối bằng sợi nhiễm sắc mảnh; bào tương sáng chứa các hạt mịn trung tính.",
    },
}

MODEL_REGISTRY = [
    {
        "id": "histgb_1_4_kaggle",
        "label": "Improved 1.4 HistGB (Đức — 418 đặc trưng Kaggle)",
        "file": "improved_1_4_kaggle_histgb.joblib",
        "kind": "histgb_kaggle",
        "group": "Improved 1.4 ML (Main)",
        "desc": "93.81% Test Acc | 93.89% F1 (Mục 1.4)",
        "default": True,
        "priority": 1,
    },
    {
        "id": "mobilenetv2_raw_main",
        "label": "MobileNetV2 (Raw — Kaggle Main)",
        "file": "mobilenetv2_raw.pth",
        "kind": "dl",
        "group": "Main Kaggle DL",
        "desc": "89.87% Test Acc | Nhẹ & nhanh",
        "default": True,
        "priority": 2,
    },
    {
        "id": "resnet50_raw_main",
        "label": "ResNet50 (Raw — Kaggle Main)",
        "file": "resnet50_raw.pth",
        "kind": "dl",
        "group": "Main Kaggle DL",
        "desc": "88.98% Test Acc | Ảnh gốc Kaggle",
        "default": True,
        "priority": 3,
    },
    {
        "id": "resnet50_fixed_roi_main",
        "label": "ResNet50 (Fixed-ROI — Kaggle Main)",
        "file": "resnet50_fixed_roi.pth",
        "kind": "dl",
        "group": "Main Kaggle DL",
        "desc": "88.74% Test Acc | Fixed-Scale ROI",
        "default": True,
        "priority": 4,
    },
    {
        "id": "mobilenetv2_fixed_roi_main",
        "label": "MobileNetV2 (Fixed-ROI — Kaggle Main)",
        "file": "mobilenetv2_fixed_roi.pth",
        "kind": "dl",
        "group": "Main Kaggle DL",
        "desc": "88.50% Test Acc | Fixed-Scale ROI",
        "default": False,
        "priority": 5,
    },
    {
        "id": "svm_raw",
        "label": "SVM Baseline (Raw)",
        "file": "baseline_svm_raw.pkl",
        "kind": "baseline_ml",
        "feat_mode": "raw",
        "group": "Baseline ML",
        "desc": "SVM đặc trưng thô",
        "default": False,
        "priority": 6,
    },
    {
        "id": "svm_prep",
        "label": "SVM Baseline (Preprocessed)",
        "file": "baseline_svm_preprocessed.pkl",
        "kind": "baseline_ml",
        "feat_mode": "preprocessed",
        "group": "Baseline ML",
        "desc": "SVM tiền xử lý 1.3",
        "default": False,
        "priority": 7,
    },
    {
        "id": "rf_prep",
        "label": "Random Forest (Preprocessed)",
        "file": "baseline_rf_preprocessed.pkl",
        "kind": "baseline_ml",
        "feat_mode": "preprocessed",
        "group": "Baseline ML",
        "desc": "Random Forest tiền xử lý 1.3",
        "default": False,
        "priority": 8,
    },
]


def inject_custom_css():
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1440px;
        }
        .hero-banner {
            background: linear-gradient(135deg, #1e293b 0%, #312e81 55%, #2563eb 100%);
            color: #ffffff;
            padding: 1.35rem 1.65rem;
            border-radius: 14px;
            margin-bottom: 1.2rem;
            box-shadow: 0 6px 22px rgba(30, 41, 59, 0.16);
        }
        .hero-banner h1 {
            margin: 0 0 0.35rem 0;
            font-size: 1.65rem;
            font-weight: 700;
            letter-spacing: -0.01em;
            color: #ffffff;
        }
        .hero-banner p {
            margin: 0;
            font-size: 0.94rem;
            color: #e2e8f0;
            line-height: 1.45;
        }
        .pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-top: 0.75rem;
        }
        .pill {
            background: rgba(255, 255, 255, 0.16);
            border: 1px solid rgba(255, 255, 255, 0.28);
            color: #f8fafc;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }
        .diag-card {
            border-radius: 12px;
            padding: 1.15rem 1.3rem;
            border: 1.5px solid #e2e8f0;
            background: #ffffff;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05);
            margin-bottom: 0.85rem;
        }
        .diag-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            font-weight: 700;
            color: #64748b;
            margin-bottom: 0.25rem;
        }
        .diag-class {
            font-size: 1.65rem;
            font-weight: 800;
            line-height: 1.15;
            margin: 0.1rem 0 0.3rem 0;
        }
        .diag-cue {
            font-size: 0.88rem;
            color: #334155;
            margin-top: 0.45rem;
            line-height: 1.45;
        }
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
            gap: 0.65rem;
            margin: 0.65rem 0 1rem 0;
        }
        .kpi-box {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 0.65rem 0.85rem;
        }
        .kpi-title {
            font-size: 0.75rem;
            color: #64748b;
            font-weight: 600;
        }
        .kpi-val {
            font-size: 1.12rem;
            font-weight: 700;
            color: #0f172a;
            margin-top: 0.15rem;
        }
        .section-heading {
            font-size: 1.12rem;
            font-weight: 700;
            color: #0f172a;
            border-left: 4px solid #2563eb;
            padding-left: 0.65rem;
            margin: 0.8rem 0 0.7rem 0;
        }
        div[data-testid="stSidebar"] {
            background-color: #f8fafc;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def bgr_to_rgb(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def get_available_models() -> list[dict]:
    models_dir = PROJECT_ROOT / "models"
    avail = []
    for entry in MODEL_REGISTRY:
        if entry["kind"] == "dl" and not TORCH_AVAILABLE:
            continue
        p = models_dir / entry["file"]
        if p.exists():
            item = dict(entry)
            item["path"] = p
            avail.append(item)
    return sorted(avail, key=lambda x: x["priority"])


@st.cache_resource(show_spinner=False)
def load_dl_model_cached(path_str: str):
    return load_dl_checkpoint(Path(path_str))


@st.cache_resource(show_spinner=False)
def load_joblib_cached(path_str: str):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return joblib.load(path_str)


@st.cache_data(show_spinner=False)
def load_kaggle_test_df() -> pd.DataFrame | None:
    main_csv = PROJECT_ROOT / "data" / "processed" / "test.csv"
    if main_csv.exists():
        return resolve_split_dataframe(PROJECT_ROOT, "test.csv")
    return None


def resolve_sample_image_path(row: pd.Series) -> Path | None:
    for col in ("local_filepath", "filepath"):
        if col in row and pd.notna(row[col]):
            p = Path(str(row[col]))
            if p.exists():
                return p
    return None


# ---------------------------------------------------------------------------
# Step-by-Step Image Processing Pipelines (Improved 1.4 & Classic 1.3)
# ---------------------------------------------------------------------------
def draw_dual_zone_overlay(img_bgr: np.ndarray, seg: dict) -> np.ndarray:
    vis = img_bgr.copy()
    if np.any(seg["cytoplasm_ring"] > 0):
        ring_cnts, _ = cv2.findContours(seg["cytoplasm_ring"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, ring_cnts, -1, (0, 215, 255), 1)
    if np.any(seg["cytoplasm_inner"] > 0):
        green_layer = np.zeros_like(vis)
        green_layer[:, :] = (60, 200, 80)
        m = seg["cytoplasm_inner"] > 0
        vis[m] = cv2.addWeighted(vis[m], 0.65, green_layer[m], 0.35, 0)
    if seg["cluster_contours"]:
        cv2.drawContours(vis, seg["cluster_contours"], -1, (255, 220, 0), 2)
    cx, cy = seg["centroid"]
    cv2.drawMarker(vis, (cx, cy), (0, 0, 255), markerType=cv2.MARKER_CROSS, markerSize=12, thickness=2)
    return vis


def run_visual_pipeline(
    img_bgr: np.ndarray,
    pipeline_mode: str,
    denoise_method: str,
    clip_limit: float,
) -> dict:
    h0, w0 = img_bgr.shape[:2]

    if pipeline_mode == "improved_1_4":
        cleaned, border_mask = clean_rotation_borders(img_bgr)
        valid_mask = cv2.bitwise_not(border_mask)
        denoised = denoise_image(cleaned, method=denoise_method)
        enhanced = apply_clahe_lab(denoised, clip_limit=clip_limit)
        seg_dz = segment_wbc_dual_zone(enhanced, border_mask=border_mask)
        dual_vis = draw_dual_zone_overlay(enhanced, seg_dz)
        roi_160, _ = extract_fixed_scale_roi_v2(enhanced, seg_dz["centroid"], crop_size=160)
        enh_metrics = compute_enhancement_metrics(img_bgr, enhanced, valid_mask=valid_mask)
        nuc_ratio = float(np.count_nonzero(seg_dz["nucleus_mask"])) / max(1, enhanced.shape[0] * enhanced.shape[1]) * 100.0

        steps = [
            ("1. Ảnh gốc đầu vào", bgr_to_rgb(img_bgr), f"{w0}×{h0} px"),
            ("2. Mặt nạ góc đen xoay", border_mask, f"{np.count_nonzero(border_mask)} px biên"),
            ("3. Khử góc đen (Plasma P75)", bgr_to_rgb(cleaned), "Loại biên giả tam giác"),
            (f"4. Khử nhiễu ({denoise_method})", bgr_to_rgb(denoised), "Làm mịn nền hồng cầu"),
            ("5. CLAHE kênh L* (LAB)", bgr_to_rgb(enhanced), f"clipLimit={clip_limit:.1f}"),
            ("6. Bản đồ nhân tím (HSV+LAB)", seg_dz["purple_map"], "Lọc ngoài vùng biên"),
            ("7. Mặt nạ Nhân (Lọc tiểu cầu)", seg_dz["nucleus_mask"], f"Otsu T*={seg_dz['otsu_thresh']:.0f}"),
            ("8. Vành Bào tương nội vi", seg_dz["cytoplasm_inner"], "Bán kính 2–11px lọc nền"),
            ("9. Song vùng Nhân–Bào tương", bgr_to_rgb(dual_vis), f"Lobes: {seg_dz['contour_lobes']} / WS: {seg_dz['watershed_lobes']}"),
            ("10. Fixed-Scale ROI (160×160)", bgr_to_rgb(roi_160), "BORDER_REFLECT_101"),
        ]
        stats = {
            "Kích thước gốc": f"{w0} × {h0}",
            "Masked PSNR": f"{enh_metrics['psnr_valid_db']:.2f} dB",
            "Masked SSIM": f"{enh_metrics['ssim_valid']:.4f}",
            "Entropy Gain": f"{enh_metrics['entropy_gain']:+.3f} bits",
            "RMS Contrast": f"{enh_metrics['rms_contrast_gain']:+.2f}",
            "Số thùy nhân": f"{seg_dz['contour_lobes']} (WS: {seg_dz['watershed_lobes']})",
            "Diện tích nhân": f"{nuc_ratio:.1f}% khung",
            "Ngưỡng Otsu": f"T* = {seg_dz['otsu_thresh']:.0f}",
        }
        return {"steps": steps, "stats": stats, "preview_overlay": dual_vis, "enhanced": enhanced}

    # Classic Pipeline 1.3
    denoised = denoise_image(img_bgr, method=denoise_method)
    enhanced = apply_clahe_lab(denoised, clip_limit=clip_limit)
    seg = segment_wbc_nucleus(enhanced)
    roi_info = extract_roi_and_contours(enhanced, seg["mask_clean"])
    fixed_roi = extract_fixed_scale_roi(denoised, crop_size=160, clip_limit=min(clip_limit, 2.0))
    watershed_vis = enhanced.copy()
    watershed_vis[seg["markers"] == -1] = [0, 0, 255]
    enh_metrics = compute_enhancement_metrics(img_bgr, enhanced)
    nuc_ratio = float(np.count_nonzero(seg["mask_clean"])) / max(1, enhanced.shape[0] * enhanced.shape[1]) * 100.0

    steps = [
        ("1. Ảnh gốc đầu vào", bgr_to_rgb(img_bgr), f"{w0}×{h0} px"),
        (f"2. Khử nhiễu ({denoise_method})", bgr_to_rgb(denoised), "Pipeline gốc 1.3"),
        ("3. CLAHE kênh L* (LAB)", bgr_to_rgb(enhanced), f"clipLimit={clip_limit:.1f}"),
        ("4. Bản đồ nhân tím (HSV+LAB)", seg["s_channel"], "Bản đồ lai ghép"),
        ("5. Phân ngưỡng Otsu", seg["binary_otsu"], f"T* = {seg['otsu_thresh']:.0f}"),
        ("6. Morphology (Open→Close)", seg["mask_clean"], "Khử nhiễu & lấp lỗ"),
        ("7. Watershed (Đường đê đỏ)", bgr_to_rgb(watershed_vis), "Tách thùy nhân dính"),
        ("8. Contours & BBox", bgr_to_rgb(roi_info["overlay_bgr"]), f"Số thùy = {roi_info['nucleus_lobes_count']}"),
        ("9. ROI theo Contour", bgr_to_rgb(roi_info["roi_bgr"]), "Cắt bám sát nhân"),
        ("10. Fixed-Scale ROI (160×160)", bgr_to_rgb(fixed_roi), "Bảo toàn tỉ lệ"),
    ]
    stats = {
        "Kích thước gốc": f"{w0} × {h0}",
        "PSNR": f"{enh_metrics['psnr_full_db']:.2f} dB",
        "SSIM": f"{enh_metrics['ssim_full']:.4f}",
        "Entropy Gain": f"{enh_metrics['entropy_gain']:+.3f} bits",
        "RMS Contrast": f"{enh_metrics['rms_contrast_gain']:+.2f}",
        "Số thùy nhân": f"{roi_info['nucleus_lobes_count']}",
        "Diện tích nhân": f"{nuc_ratio:.1f}% khung",
        "Ngưỡng Otsu": f"T* = {seg['otsu_thresh']:.0f}",
    }
    return {"steps": steps, "stats": stats, "preview_overlay": roi_info["overlay_bgr"], "enhanced": enhanced}


# ---------------------------------------------------------------------------
# Unified Inference for Main Branch Models
# ---------------------------------------------------------------------------
def run_selected_models(img_bgr: np.ndarray, selected_entries: list[dict]) -> list[dict]:
    results = []
    for entry in selected_entries:
        p = str(entry["path"])
        t0 = time.perf_counter()

        if entry["kind"] == "histgb_kaggle":
            bundle = load_joblib_cached(p)
            clf = bundle["model"]
            classes = bundle.get("classes", WBC_CLASSES)
            feats = np.nan_to_num(extract_improved_features(img_bgr)).astype(np.float32).reshape(1, -1)
            probs = clf.predict_proba(feats)[0]
            ms = (time.perf_counter() - t0) * 1000.0
            pred_idx = int(np.argmax(probs))
            results.append(
                {
                    "id": entry["id"],
                    "Model": entry["label"],
                    "Nhóm": entry["group"],
                    "Chế độ ảnh": "improved_1.4 (418-feat)",
                    "Dự đoán": classes[pred_idx],
                    "Độ tin cậy (%)": round(float(probs[pred_idx] * 100.0), 2),
                    "Thời gian (ms)": round(ms, 1),
                    "probs": probs,
                    "proc_bgr": img_bgr,
                    "dl_bundle": None,
                }
            )

        elif entry["kind"] == "dl":
            model, arch, mode, classes, device = load_dl_model_cached(p)
            pred_lbl, probs, proc_bgr = predict_single_image(model, img_bgr, mode=mode, device=device)
            ms = (time.perf_counter() - t0) * 1000.0
            pred_idx = int(np.argmax(probs))
            results.append(
                {
                    "id": entry["id"],
                    "Model": entry["label"],
                    "Nhóm": entry["group"],
                    "Chế độ ảnh": mode,
                    "Dự đoán": pred_lbl,
                    "Độ tin cậy (%)": round(float(probs[pred_idx] * 100.0), 2),
                    "Thời gian (ms)": round(ms, 1),
                    "probs": probs,
                    "proc_bgr": proc_bgr,
                    "dl_bundle": (model, arch, mode, classes, device),
                }
            )

        elif entry["kind"] == "baseline_ml":
            clf = load_joblib_cached(p)
            feat_mode = entry.get("feat_mode", "preprocessed")
            feats = (
                extract_raw_features(img_bgr)
                if feat_mode == "raw"
                else extract_classical_features(img_bgr, use_clahe=True)
            )
            X = feats.reshape(1, -1)
            if hasattr(clf, "predict_proba"):
                probs = clf.predict_proba(X)[0]
            else:
                idx = int(clf.predict(X)[0])
                probs = np.eye(len(WBC_CLASSES))[idx]
            ms = (time.perf_counter() - t0) * 1000.0
            pred_idx = int(np.argmax(probs))
            results.append(
                {
                    "id": entry["id"],
                    "Model": entry["label"],
                    "Nhóm": entry["group"],
                    "Chế độ ảnh": feat_mode,
                    "Dự đoán": WBC_CLASSES[pred_idx],
                    "Độ tin cậy (%)": round(float(probs[pred_idx] * 100.0), 2),
                    "Thời gian (ms)": round(ms, 1),
                    "probs": probs,
                    "proc_bgr": img_bgr,
                    "dl_bundle": None,
                }
            )
    return results


def build_prob_chart(probs: np.ndarray) -> alt.Chart:
    df_p = pd.DataFrame(
        {
            "Lớp": WBC_CLASSES,
            "Xác suất (%)": np.round(probs * 100.0, 2),
            "Màu": [WBC_META[c]["color"] for c in WBC_CLASSES],
        }
    )
    bars = (
        alt.Chart(df_p)
        .mark_bar(cornerRadiusEnd=6, height=26)
        .encode(
            x=alt.X("Xác suất (%):Q", scale=alt.Scale(domain=[0, 108]), title="Xác suất dự đoán (%)"),
            y=alt.Y("Lớp:N", sort="-x", title=None),
            color=alt.Color("Màu:N", scale=None, legend=None),
            tooltip=["Lớp", "Xác suất (%)"],
        )
    )
    labels = bars.mark_text(align="left", baseline="middle", dx=6, fontWeight="bold", fontSize=12).encode(
        text=alt.Text("Xác suất (%):Q", format=".1f")
    )
    return (bars + labels).properties(height=168).configure_axis(labelFontSize=12, titleFontSize=12)


# ---------------------------------------------------------------------------
# Main Analysis View
# ---------------------------------------------------------------------------
def render_analysis_view(
    img_bgr: np.ndarray,
    selected_entries: list[dict],
    pipeline_mode: str,
    denoise_method: str,
    clip_limit: float,
    pert_key: str,
    ground_truth: str | None = None,
    key_prefix: str = "img",
):
    work_bgr = apply_perturbation(img_bgr, pert_key, seed=42)

    with st.spinner("Đang chạy pipeline xử lý ảnh và suy luận mô hình nhánh main..."):
        pipe_out = run_visual_pipeline(
            work_bgr,
            pipeline_mode=pipeline_mode,
            denoise_method=denoise_method,
            clip_limit=clip_limit,
        )
        preds = run_selected_models(work_bgr, selected_entries=selected_entries)

    # ---------------- Section 1: Hero Diagnostic Result + Grad-CAM ----------------
    st.markdown('<div class="section-heading">1. Kết quả Chẩn đoán & Giải thích trực quan (Grad-CAM)</div>', unsafe_allow_html=True)

    if not preds:
        st.warning("Chưa có mô hình nào được chọn. Hãy chọn ít nhất 1 mô hình ở thanh bên trái.")
    else:
        primary = preds[0]
        pred_cls = primary["Dự đoán"]
        meta = WBC_META[pred_cls]

        agree_count = sum(1 for r in preds if r["Dự đoán"] == pred_cls)
        ens_probs = np.mean([r["probs"] for r in preds], axis=0)
        ens_idx = int(np.argmax(ens_probs))
        ens_cls = WBC_CLASSES[ens_idx]
        ens_conf = float(ens_probs[ens_idx] * 100.0)
        ens_html = (
            f'<div style="font-size:0.84rem;color:#1e3a8a;margin-top:0.3rem;">'
            f'🤝 <b>Hội chẩn Ensemble ({len(preds)} mô hình Main):</b> '
            f'<b>{ens_cls}</b> ({ens_conf:.2f}%) • Đồng thuận <b>{agree_count}/{len(preds)}</b></div>'
            if len(preds) > 1
            else ""
        )
        gt_html = ""
        if ground_truth:
            is_ok = pred_cls == ground_truth
            badge_bg = "#dcfce7" if is_ok else "#fee2e2"
            badge_fg = "#166534" if is_ok else "#991b1b"
            badge_txt = f"✓ Khớp nhãn thực tế ({ground_truth})" if is_ok else f"✗ Khác nhãn thực tế (GT: {ground_truth})"
            gt_html = (
                f'<span style="display:inline-block;margin-top:0.4rem;padding:0.2rem 0.65rem;'
                f'border-radius:999px;font-size:0.8rem;font-weight:700;background:{badge_bg};color:{badge_fg};">'
                f"{badge_txt}</span>"
            )

        col_diag, col_cam = st.columns([1.25, 1.0], gap="large")
        with col_diag:
            st.markdown(
                f"""
                <div class="diag-card" style="background:{meta['bg']};border-color:{meta['border']};">
                    <div class="diag-label">Dự đoán chính • {primary['Model']}</div>
                    <div class="diag-class" style="color:{meta['color']};">{pred_cls}</div>
                    <div style="font-size:0.95rem;font-weight:600;color:#1e293b;">
                        {meta['vi']} &nbsp;|&nbsp; Độ tin cậy: <b>{primary['Độ tin cậy (%)']:.2f}%</b>
                        &nbsp;|&nbsp; Trễ: <b>{primary['Thời gian (ms)']:.1f} ms</b>
                    </div>
                    {ens_html}
                    {gt_html}
                    <div class="diag-cue">💡 <b>Đặc điểm huyết học:</b> {meta['cue']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.altair_chart(build_prob_chart(primary["probs"]), width="stretch")

        with col_cam:
            dl_preds = [r for r in preds if r["dl_bundle"] is not None]
            if dl_preds:
                cam_labels = [r["Model"] for r in dl_preds]
                sel_cam_name = st.selectbox(
                    "Bản đồ nhiệt chú ý Grad-CAM (CNN Kaggle Main):",
                    cam_labels,
                    index=0,
                    key=f"{key_prefix}_gradcam_sel",
                )
                sel_rec = next(r for r in dl_preds if r["Model"] == sel_cam_name)
                m, arch, mode, _, device = sel_rec["dl_bundle"]
                cam_bgr, cam_lbl, cam_probs = compute_gradcam(m, arch, work_bgr, mode=mode, device=device)
                c_in, c_hm = st.columns(2)
                c_in.image(
                    bgr_to_rgb(sel_rec["proc_bgr"]),
                    caption=f"Đầu vào của mô hình ({mode})",
                    width="stretch",
                )
                c_hm.image(
                    bgr_to_rgb(cam_bgr),
                    caption=f"Grad-CAM → {cam_lbl} ({cam_probs.max()*100:.1f}%)",
                    width="stretch",
                )
            else:
                st.info("Chọn thêm ít nhất một mô hình CNN ở thanh bên trái để hiển thị Grad-CAM.")

    # ---------------- Section 2: Step-by-Step Image Processing Pipeline ----------------
    pipe_title_map = {
        "improved_1_4": "Pipeline Cải tiến Mục 1.4 của Đức (Khử góc đen + Phân đoạn Song vùng)",
        "classic_1_3": "Pipeline Gốc Mục 1.3 (Bilateral + CLAHE + Watershed)",
    }
    st.markdown(
        f'<div class="section-heading">2. Các bước Xử lý ảnh trung gian — {pipe_title_map[pipeline_mode]}</div>',
        unsafe_allow_html=True,
    )

    kpi_cards = "".join(
        f'<div class="kpi-box"><div class="kpi-title">{k}</div><div class="kpi-val">{v}</div></div>'
        for k, v in pipe_out["stats"].items()
    )
    st.markdown(f'<div class="kpi-grid">{kpi_cards}</div>', unsafe_allow_html=True)

    steps = pipe_out["steps"]
    for row_start in range(0, len(steps), 5):
        chunk = steps[row_start : row_start + 5]
        cols = st.columns(len(chunk))
        for col, (title, img_arr, sub) in zip(cols, chunk):
            col.image(img_arr, caption=f"{title}\n({sub})", width="stretch")

    # ---------------- Section 3: Multi-Model Comparison Table ----------------
    if preds:
        st.markdown('<div class="section-heading">3. Đối sánh các Mô hình trên nhánh main</div>', unsafe_allow_html=True)
        rows = []
        for r in preds:
            row_dict = {
                "Mô hình": r["Model"],
                "Nhóm": r["Nhóm"],
                "Chế độ tiền xử lý": r["Chế độ ảnh"],
                "Dự đoán": r["Dự đoán"],
                "Độ tin cậy (%)": r["Độ tin cậy (%)"],
                "Thời gian (ms)": r["Thời gian (ms)"],
            }
            if ground_truth:
                row_dict["Kết quả"] = "✓ Đúng" if r["Dự đoán"] == ground_truth else "✗ Sai"
            rows.append(row_dict)
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Tab 2: Main Branch Experimental Benchmarks & Report Figures
# ---------------------------------------------------------------------------
def render_benchmark_tab():
    out_dir = PROJECT_ROOT / "outputs"

    st.markdown('<div class="section-heading">1. Kết quả Thực nghiệm Cải tiến Mục 1.4 & Mục 2.2 (Đức — 12,444 ảnh Kaggle)</div>', unsafe_allow_html=True)
    cls_csv = out_dir / "experiments_2_2" / "table_classification_comparison.csv"
    if cls_csv.exists():
        st.dataframe(pd.read_csv(cls_csv), width="stretch", hide_index=True)

    st.markdown('<div class="section-heading">2. Kết quả Baseline ML & Deep Learning CNN (Kaggle Blood Cells)</div>', unsafe_allow_html=True)
    main_rows = []
    for fname, group in [
        ("baseline_ml_metrics.json", "Baseline ML"),
        ("colab_wbc_metrics.json", "Deep Learning (Colab)"),
    ]:
        p = out_dir / fname
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            for model_name, m in data.items():
                main_rows.append(
                    {
                        "Nhóm": group,
                        "Mô hình": model_name,
                        "Accuracy (%)": round(m.get("accuracy", 0) * 100, 2),
                        "Precision (%)": round(m.get("precision_macro", 0) * 100, 2),
                        "Recall (%)": round(m.get("recall_macro", 0) * 100, 2),
                        "Macro-F1 (%)": round(m.get("f1_macro", 0) * 100, 2),
                        "Latency (ms)": m.get("inference_ms_per_sample", "-"),
                    }
                )
    if main_rows:
        st.dataframe(pd.DataFrame(main_rows), width="stretch", hide_index=True)

    st.markdown('<div class="section-heading">3. Thư viện Hình minh họa 300 DPI phục vụ Báo cáo</div>', unsafe_allow_html=True)
    fig_root = out_dir / "figures"
    gallery_groups = {
        "Sơ đồ Pipeline & Các bước Xử lý ảnh (1.1 – 1.3)": [
            fig_root / "02_preprocessing" / "overall_pipeline_architecture.png",
            fig_root / "02_preprocessing" / "pipeline_steps_4_classes.png",
        ],
        "Ma trận nhầm lẫn & Grad-CAM (Kaggle Main)": [
            fig_root / "03_classification" / "colab_wbc_confusion_matrices.png",
            fig_root / "03_classification" / "gradcam_resnet50_fixed_roi.png",
        ],
        "Cải tiến Mục 1.4 & Đánh giá Mục 2.2 / 2.3 (Đức)": sorted((fig_root / "05_improvements").glob("*.png"))
        + sorted((fig_root / "06_evaluation_2_2").glob("*.png"))[:4]
        + sorted((fig_root / "07_error_analysis_2_3").glob("*.png"))[:2],
    }

    sel_grp = st.selectbox("Chọn nhóm hình minh họa:", list(gallery_groups.keys()))
    valid_imgs = [p for p in gallery_groups[sel_grp] if p.exists()]
    if valid_imgs:
        for i in range(0, len(valid_imgs), 2):
            pair = valid_imgs[i : i + 2]
            cols = st.columns(len(pair))
            for c, img_p in zip(cols, pair):
                c.image(str(img_p), caption=img_p.name, width="stretch")


# ---------------------------------------------------------------------------
# App Entrypoint
# ---------------------------------------------------------------------------
def main():
    inject_custom_css()
    available_models = get_available_models()
    df_test = load_kaggle_test_df()

    device_lbl = "CUDA GPU" if (TORCH_AVAILABLE and torch.cuda.is_available()) else "CPU"
    st.markdown(
        f"""
        <div class="hero-banner">
            <h1>🔬 WBC Hematology AI — Phiên bản Gốc Kaggle (main • 93.81% Acc)</h1>
            <p>
                Nhánh <b>main</b> (Single-source Kaggle <code>blood-cells</code> 12,444 ảnh) — Sử dụng bộ não gốc gồm
                <b>Improved 1.4 HistGB của Đức (418 đặc trưng Huyết học — 93.81% Acc)</b> cùng <b>4 mô hình CNN Kaggle</b>
                (MobileNetV2 / ResNet50 ~88.5–89.9%) và Grad-CAM.
            </p>
            <div class="pill-row">
                <span class="pill">4 Lớp: Eosinophil • Lymphocyte • Monocyte • Neutrophil</span>
                <span class="pill">Bộ não Main: {len(available_models)} models (Max 93.81% Acc)</span>
                <span class="pill">Nguồn: Kaggle Blood Cells (12,444 ảnh)</span>
                <span class="pill">Thiết bị: {device_lbl}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---------------- Sidebar Controls ----------------
    with st.sidebar:
        st.header("⚙️ Cấu hình Pipeline (Main)")
        pipe_choice = st.selectbox(
            "Pipeline hiển thị từng bước:",
            [
                ("improved_1_4", "Cải tiến Mục 1.4 (Khử góc đen + Dual-Zone)"),
                ("classic_1_3", "Gốc Mục 1.3 (Bilateral + CLAHE + Watershed)"),
            ],
            format_func=lambda x: x[1],
            index=0,
        )[0]

        denoise_method = st.selectbox(
            "Bộ lọc khử nhiễu:",
            ["bilateral", "gaussian", "median", "none"],
            index=0,
        )
        clip_limit = st.slider("CLAHE clipLimit (kênh L*)", 1.0, 5.0, 2.0, 0.1)

        st.divider()
        st.header("🧠 Chọn Mô hình Nhánh Main")
        preset = st.radio(
            "Bộ chọn nhanh:",
            [
                "Mặc định (Đức 1.4 93.8% + Top 3 CNN)",
                "Tất cả mô hình nhánh main",
                "Tùy chọn thủ công",
            ],
            index=0,
        )
        all_labels = [m["label"] for m in available_models]
        default_labels = [m["label"] for m in available_models if m["default"]] or all_labels[:3]

        if preset == "Mặc định (Đức 1.4 93.8% + Top 3 CNN)":
            selected_labels = default_labels
            st.caption(f"Đang dùng **{len(selected_labels)}** mô hình gốc nhánh main (chủ lực: Improved 1.4 HistGB 93.81%).")
        elif preset == "Tất cả mô hình nhánh main":
            selected_labels = all_labels
            st.caption(f"Đang chạy toàn bộ **{len(all_labels)}** mô hình nhánh main.")
        else:
            selected_labels = st.multiselect(
                "Chọn mô hình đối sánh (mô hình đầu là dự đoán chính):",
                options=all_labels,
                default=default_labels,
            )
        selected_entries = [m for m in available_models if m["label"] in selected_labels]

        st.divider()
        st.header("🧪 Giả lập Suy biến (Stress-Test)")
        pert_map = {lbl: key for key, lbl in PERTURBATION_GROUPS}
        sel_pert_lbl = st.selectbox("Điều kiện ảnh đầu vào:", list(pert_map.keys()), index=0)
        pert_key = pert_map[sel_pert_lbl]

    # ---------------- Main Tabs ----------------
    tab_demo, tab_bench = st.tabs(
        ["🖥️ Demo Trực quan (Ảnh / Mẫu Test / Camera / Video)", "📊 Số liệu Thực nghiệm & Báo cáo"]
    )

    with tab_demo:
        input_mode = st.radio(
            "Chọn nguồn dữ liệu đầu vào:",
            [
                "🖼️ Tải ảnh từ máy",
                "🧪 Chọn ảnh mẫu Test (Kaggle)",
                "📷 Camera (Chụp ảnh / Live)",
                "🎞️ Video (.mp4 / .avi / .mov)",
            ],
            horizontal=True,
        )

        # ---- Mode 1: Upload local image ----
        if input_mode.startswith("🖼️"):
            up = st.file_uploader(
                "Kéo thả hoặc chọn ảnh tế bào máu kính hiển vi",
                type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
            )
            if up is not None:
                file_bytes = np.asarray(bytearray(up.read()), dtype=np.uint8)
                img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                if img_bgr is None:
                    st.error("Không thể giải mã tệp ảnh này. Vui lòng thử định dạng JPG/PNG khác.")
                else:
                    st.caption(f"Đã nạp: **{up.name}** — Kích thước `{img_bgr.shape[1]}×{img_bgr.shape[0]}` px")
                    render_analysis_view(
                        img_bgr,
                        selected_entries,
                        pipe_choice,
                        denoise_method,
                        clip_limit,
                        pert_key,
                        ground_truth=None,
                        key_prefix="upload",
                    )
            else:
                st.info("👆 Hãy tải lên một ảnh tế bào bạch cầu, hoặc chuyển sang mục **🧪 Chọn ảnh mẫu Test (Kaggle)** để thử ngay!")

        # ---- Mode 2: Sample from Kaggle Test ----
        elif input_mode.startswith("🧪"):
            if df_test is None or len(df_test) == 0:
                st.warning("Chưa tìm thấy `data/processed/test.csv`.")
            else:
                c_cls, c_idx = st.columns([1.0, 1.5])
                sel_cls = c_cls.selectbox("Dòng bạch cầu (Ground Truth):", WBC_CLASSES)
                sub = df_test[df_test["label"] == sel_cls].reset_index(drop=True)
                max_idx = max(0, min(99, len(sub) - 1))
                sample_idx = c_idx.slider(f"Ảnh mẫu (0–{max_idx})", 0, max_idx, 0) if max_idx > 0 else 0

                if len(sub) > 0:
                    row = sub.iloc[sample_idx]
                    img_path = resolve_sample_image_path(row)
                    if img_path is not None and img_path.exists():
                        data_bytes = np.fromfile(str(img_path), dtype=np.uint8)
                        img_bgr = cv2.imdecode(data_bytes, cv2.IMREAD_COLOR)
                        if img_bgr is not None:
                            st.caption(
                                f"Mẫu: **{img_path.name}** | Tập: **Kaggle Test** | "
                                f"Nhãn thực tế (GT): **{sel_cls}** | Kích thước: `{img_bgr.shape[1]}×{img_bgr.shape[0]}` px"
                            )
                            render_analysis_view(
                                img_bgr,
                                selected_entries,
                                pipe_choice,
                                denoise_method,
                                clip_limit,
                                pert_key,
                                ground_truth=sel_cls,
                                key_prefix="sample",
                            )
                        else:
                            st.error(f"Không đọc được ảnh tại `{img_path}`.")
                    else:
                        st.error("Không tìm thấy tệp ảnh trên ổ đĩa. Hãy chạy `python src/download_data.py` hoặc tải ảnh từ máy.")

        # ---- Mode 3: Camera ----
        elif input_mode.startswith("📷"):
            cam_mode = st.radio(
                "Chế độ Camera:",
                ["Chụp ảnh trực tiếp (Trình duyệt)", "Webcam Live (OpenCV Local)"],
                horizontal=True,
            )
            if cam_mode.startswith("Chụp"):
                cam_img = st.camera_input("Chụp ảnh tiêu bản / màn hình kính hiển vi")
                if cam_img is not None:
                    file_bytes = np.asarray(bytearray(cam_img.read()), dtype=np.uint8)
                    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                    if img_bgr is not None:
                        render_analysis_view(
                            img_bgr,
                            selected_entries,
                            pipe_choice,
                            denoise_method,
                            clip_limit,
                            pert_key,
                            ground_truth=None,
                            key_prefix="camera",
                        )
            else:
                c_dev, c_btn = st.columns([1, 2])
                dev_id = c_dev.number_input("Camera Device ID", min_value=0, max_value=5, value=0)
                run_live = c_btn.toggle("Bật luồng Webcam trực tiếp", value=False)
                live_entry = next(
                    (e for e in selected_entries if "mobilenet" in e["id"]),
                    selected_entries[0] if selected_entries else None,
                )
                if live_entry:
                    st.caption(f"Mô hình suy luận thời gian thực: **{live_entry['label']}**")
                frame_placeholder = st.empty()
                info_placeholder = st.empty()
                if run_live:
                    cap = cv2.VideoCapture(int(dev_id))
                    if not cap.isOpened():
                        st.error(f"Không mở được Webcam (Device {dev_id}).")
                    else:
                        try:
                            while run_live:
                                ret, frame = cap.read()
                                if not ret:
                                    break
                                work = apply_perturbation(frame, pert_key)
                                pipe_out = run_visual_pipeline(work, pipe_choice, denoise_method, clip_limit)
                                combined = np.hstack(
                                    [
                                        cv2.resize(work, (320, 240)),
                                        cv2.resize(pipe_out["enhanced"], (320, 240)),
                                        cv2.resize(pipe_out["preview_overlay"], (320, 240)),
                                    ]
                                )
                                frame_placeholder.image(
                                    bgr_to_rgb(combined),
                                    caption="Trái: Đầu vào | Giữa: CLAHE | Phải: Phân đoạn & Tâm tế bào",
                                    width="stretch",
                                )
                                if live_entry:
                                    res = run_selected_models(work, [live_entry])[0]
                                    info_placeholder.success(
                                        f"**{res['Model']}** → **{res['Dự đoán']}** "
                                        f"({res['Độ tin cậy (%)']:.1f}% | {res['Thời gian (ms)']:.0f} ms)"
                                    )
                                time.sleep(0.05)
                        finally:
                            cap.release()

        # ---- Mode 4: Video ----
        else:
            up_vid = st.file_uploader("Tải lên video kính hiển vi (.mp4, .avi, .mov)", type=["mp4", "avi", "mov"])
            c1, c2 = st.columns(2)
            stride = c1.number_input("Lấy mẫu mỗi N khung hình (stride)", min_value=1, max_value=120, value=15)
            max_frames = c2.number_input("Số khung hình phân tích tối đa", min_value=1, max_value=60, value=12)

            if up_vid is not None:
                if not selected_entries:
                    st.warning("Hãy chọn ít nhất 1 mô hình ở thanh bên trái trước khi phân tích video.")
                else:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(up_vid.name).suffix) as tmp:
                        tmp.write(up_vid.read())
                        vid_path = tmp.name

                    cap = cv2.VideoCapture(vid_path)
                    sampled_frames, frame_records = [], []
                    frame_idx = 0
                    prog = st.progress(0.0, text="Đang trích xuất & phân tích khung hình...")
                    try:
                        while cap.isOpened() and len(sampled_frames) < max_frames:
                            ret, frame = cap.read()
                            if not ret:
                                break
                            if frame_idx % stride == 0:
                                sampled_frames.append((frame_idx, frame))
                                work = apply_perturbation(frame, pert_key)
                                preds = run_selected_models(work, selected_entries)
                                rec = {"Frame": frame_idx}
                                for p_rec in preds:
                                    rec[p_rec["Model"]] = f"{p_rec['Dự đoán']} ({p_rec['Độ tin cậy (%)']:.1f}%)"
                                frame_records.append(rec)
                                prog.progress(len(sampled_frames) / max_frames)
                            frame_idx += 1
                    finally:
                        cap.release()
                        prog.empty()

                    if sampled_frames:
                        st.success(f"Đã phân tích xong **{len(sampled_frames)}** khung hình từ `{up_vid.name}`.")
                        st.dataframe(pd.DataFrame(frame_records), width="stretch", hide_index=True)
                        sel_f = (
                            st.slider("Chọn khung hình để xem chi tiết Pipeline & Grad-CAM:", 0, len(sampled_frames) - 1, 0)
                            if len(sampled_frames) > 1
                            else 0
                        )
                        f_num, f_bgr = sampled_frames[sel_f]
                        st.markdown(f"#### Chi tiết Khung hình #{f_num}")
                        render_analysis_view(
                            f_bgr,
                            selected_entries,
                            pipe_choice,
                            denoise_method,
                            clip_limit,
                            pert_key,
                            ground_truth=None,
                            key_prefix=f"vid_{f_num}",
                        )
                    else:
                        st.error("Không đọc được khung hình hợp lệ từ video này.")

    with tab_bench:
        render_benchmark_tab()


if __name__ == "__main__":
    main()
