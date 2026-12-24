"""
Hệ thống Phân tích & Phân loại 4 dòng Bạch cầu qua Ảnh kính hiển vi (WBC Classification Demo)
Phiên bản Nâng cấp — Tích hợp:
  - 4 nguồn đầu vào: Ảnh tĩnh tải lên | Ảnh mẫu Test (Kaggle & Đa nguồn BCCD/PBC/Raabin) | Camera | Video.
  - 3 chế độ Pipeline Xử lý ảnh trực quan từng bước (tùy chỉnh tham số thời gian thực):
      1. Adaptive Multi-source Pipeline (Scale 240px -> Auto Border-Clean -> Reinhard Stain Norm -> Dual-Zone -> ROI 224x224)
      2. Pipeline Cải tiến Mục 1.4 (Khử góc đen -> Bilateral -> CLAHE -> Dual-Zone Nhân/Bào tương -> Fixed-Scale ROI 160x160)
      3. Pipeline Gốc Mục 1.3 (Khử nhiễu -> CLAHE -> Hybrid HSV+LAB -> Otsu -> Morphology -> Watershed -> Contours & ROI)
  - Suy luận & Đối sánh Đa mô hình:
      * Multi-source: ResNet50+CBAM Adaptive (99.38%), MobileNetV2/ResNet50 Adaptive & Raw, Improved 1.4 HistGB (418 đặc trưng)
      * Single-source Main (Kaggle): ResNet50 & MobileNetV2 (Fixed-ROI / Raw), Baseline ML (nếu có)
  - Trực quan hóa Bản đồ nhiệt Grad-CAM, Chỉ số chất lượng ảnh (Masked PSNR/SSIM/Entropy) & Stress-test suy biến ảnh.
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

from src.adaptive_preprocessing import (
    adaptive_standardize_image,
    auto_clean_borders,
    extract_adaptive_cnn_roi,
    extract_physics_dip_cnn_img,
    gentle_unsharp_mask,
    locate_wbc_center,
    plasma_white_balance,
    reinhard_color_normalize,
    standardize_resolution,
)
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
        load_reinhard_ref_stats,
        predict_single_image,
    )

    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False


st.set_page_config(
    page_title="WBC Hematology AI — Phân tích & Phân loại Bạch cầu",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Clinical Hematology Metadata & Styling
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
    # --- 4 Mô hình Chốt Cross-Domain v2 (Train: PBC + Raabin -> Unseen Test: Matek AML-LMU 14,743 ảnh) ---
    {
        "id": "cd_stage3_cbam",
        "label": "Bậc 3b — ResNet50+CBAM Physics-DIP + TTA [93.11% ⭐ Chốt]",
        "file": "crossdomain_stage3_resnet50_cbam_adaptive.pth",
        "kind": "dl",
        "group": "Bậc 3b — Physics-DIP + CBAM",
        "desc": "93.11% Acc | 90.09% F1 | 96.64% EOS F1 (Chủ lực ứng dụng)",
        "default": True,
        "priority": 1,
    },
    {
        "id": "cd_stage2_basic_dip",
        "label": "Bậc 2 — ResNet50 Physics-DIP (Tham chiếu) [90.86%]",
        "file": "crossdomain_stage2_resnet50_basic_dip.pth",
        "kind": "dl",
        "group": "Bậc 2 — Physics-DIP (Tham chiếu)",
        "desc": "90.86% Acc | Beer–Lambert Plasma WB + Gentle Unsharp",
        "default": True,
        "priority": 2,
    },
    {
        "id": "cd_stage1_resnet_raw",
        "label": "Bậc 1b — ResNet50 Ảnh gốc (Raw) [91.34%]",
        "file": "crossdomain_stage1_resnet50_raw.pth",
        "kind": "dl",
        "group": "Bậc 1b — Raw CNN Baseline",
        "desc": "91.34% Acc | 87.25% F1 | Không xử lý ảnh",
        "default": True,
        "priority": 3,
    },
    {
        "id": "cd_stage1_ml_raw",
        "label": "Bậc 1a — ML Ảnh gốc (Raw 346-feat) [31.85%]",
        "file": "crossdomain_stage1_ml_raw.joblib",
        "kind": "ml_raw_joblib",
        "group": "Bậc 1a — Raw ML Baseline",
        "desc": "31.85% Acc | 23.89% F1 | Không xử lý ảnh",
        "default": True,
        "priority": 4,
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
            background: linear-gradient(135deg, #0f172a 0%, #0f4c5c 58%, #0d9488 100%);
            color: #ffffff;
            padding: 1.35rem 1.65rem;
            border-radius: 14px;
            margin-bottom: 1.2rem;
            box-shadow: 0 6px 22px rgba(15, 23, 42, 0.14);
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
            background: rgba(255, 255, 255, 0.15);
            border: 1px solid rgba(255, 255, 255, 0.25);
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
            border-left: 4px solid #0d9488;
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
def get_ref_stats() -> dict:
    if TORCH_AVAILABLE:
        return load_reinhard_ref_stats()
    stats_path = PROJECT_ROOT / "outputs" / "reinhard_ref_stats.json"
    if stats_path.exists():
        raw = json.loads(stats_path.read_text(encoding="utf-8"))
        return {
            "mean": np.array(raw["mean"], dtype=np.float32),
            "std": np.array(raw["std"], dtype=np.float32),
        }
    return {
        "mean": np.array([196.0, 134.5, 128.0], dtype=np.float32),
        "std": np.array([26.0, 9.5, 9.0], dtype=np.float32),
    }


@st.cache_resource(show_spinner=False)
def load_dl_model_cached(path_str: str):
    return load_dl_checkpoint(Path(path_str))


@st.cache_resource(show_spinner=False)
def load_histgb_cached(path_str: str):
    """Nạp model HistGradientBoosting (.joblib) kèm shim tương thích sklearn 1.6 -> 1.9+."""
    try:
        import sklearn._loss._loss as _sk_loss

        sys.modules.setdefault("_loss", _sk_loss)
    except Exception:
        pass
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return joblib.load(path_str)


@st.cache_resource(show_spinner=False)
def load_baseline_ml_cached(path_str: str):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return joblib.load(path_str)


# ---------------------------------------------------------------------------
# Sample Dataset Path Resolution (Cross-platform Linux / Windows)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_sample_datasets() -> dict[str, pd.DataFrame]:
    datasets = {}

    matek_csv = PROJECT_ROOT / "data" / "processed" / "crossdomain_test_matek.csv"
    if matek_csv.exists():
        datasets["Unseen Test: Matek / Munich AML-LMU (14,743 ảnh)"] = pd.read_csv(matek_csv)

    val_csv = PROJECT_ROOT / "data" / "processed" / "crossdomain_val.csv"
    if val_csv.exists():
        datasets["Validation: PBC Barcelona + Raabin-WBC"] = pd.read_csv(val_csv)

    ms_csv = PROJECT_ROOT / "data" / "processed" / "multisource_test.csv"
    if ms_csv.exists():
        datasets["Đa nguồn cũ (Multi-source Test)"] = pd.read_csv(ms_csv)

    return datasets


def resolve_sample_image_path(row: pd.Series) -> Path | None:
    for col in ("local_filepath", "filepath"):
        if col in row and pd.notna(row[col]):
            p = Path(str(row[col]))
            if p.exists():
                return p
    # Fallback ánh xạ theo tên nguồn trong data/raw
    fname = str(row.get("filepath", "")).replace("\\", "/").split("/")[-1]
    label = str(row.get("label", ""))
    src = str(row.get("source", ""))
    raw_dir = PROJECT_ROOT / "data" / "raw"
    candidates = [
        raw_dir / "matek-munich-aml" / "AML-Cytomorphology-JPG" / str(row.get("original_split", "")) / fname,
        raw_dir / "pbc-barcelona" / "bloodcells_dataset" / label.lower() / fname,
        raw_dir / "raabin-wbc" / "TestA" / "TestA" / label.capitalize() / fname,
        raw_dir / "blood-cells" / str(row.get("original_split", "TEST")) / label / fname,
    ]
    for c in candidates:
        if c.exists():
            return c
    src_map = {"PBC": "pbc-barcelona", "Raabin": "raabin-wbc", "Matek": "matek-munich-aml"}
    if src in src_map and (raw_dir / src_map[src]).exists():
        hits = list((raw_dir / src_map[src]).rglob(fname))
        if hits:
            return hits[0]
    return None


# ---------------------------------------------------------------------------
# Step-by-Step Image Processing Pipelines (3 Modes)
# ---------------------------------------------------------------------------
def draw_dual_zone_overlay(img_bgr: np.ndarray, seg: dict) -> np.ndarray:
    """Vẽ lớp phủ Song vùng: Nhân (cyan), Bào tương nội vi (xanh lá), Ranh giới tế bào (vàng)."""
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
    color_strength: float,
    ref_stats: dict,
) -> dict:
    """Chạy tuần tự từng bước xử lý ảnh theo chế độ đã chọn, trả về danh sách ảnh trung gian + chỉ số."""
    h0, w0 = img_bgr.shape[:2]

    if pipeline_mode == "physics_dip_v2":
        cleaned_full, bmask_full = auto_clean_borders(img_bgr)
        valid_full = cv2.bitwise_not(bmask_full)
        wb_full = plasma_white_balance(cleaned_full, strength=color_strength, valid_mask=valid_full)
        sharp_full = gentle_unsharp_mask(wb_full, sigma=1.0, amount=0.35)
        phys_224 = extract_physics_dip_cnn_img(img_bgr, out_size=224, wb_strength=color_strength, sharpen_amount=0.35)

        # Nhánh phân đoạn Song vùng (Mục 1.4) trên ảnh Plasma-WB 240px để trích 418 đặc trưng & đo KPI
        wb_240 = standardize_resolution(wb_full, short_side=240)
        _, bmask_240 = auto_clean_borders(standardize_resolution(img_bgr, short_side=240))
        denoised_240 = denoise_image(wb_240, method=denoise_method)
        enh_240 = apply_clahe_lab(denoised_240, clip_limit=clip_limit)
        seg_dz = segment_wbc_dual_zone(enh_240, border_mask=bmask_240)
        dual_vis = draw_dual_zone_overlay(wb_240, seg_dz)
        roi_160, _ = extract_fixed_scale_roi_v2(enh_240, seg_dz["centroid"], crop_size=160)
        v1_ref_roi = extract_adaptive_cnn_roi(img_bgr, ref_stats=ref_stats, crop_size=224, light_clahe=True, color_strength=color_strength)
        enh_metrics = compute_enhancement_metrics(img_bgr, sharp_full, valid_mask=valid_full)
        nuc_ratio = float(np.count_nonzero(seg_dz["nucleus_mask"])) / max(1, wb_240.shape[0] * wb_240.shape[1]) * 100.0

        steps = [
            ("1. Ảnh gốc đầu vào", bgr_to_rgb(img_bgr), f"{w0}×{h0} px"),
            ("2. Auto Border Clean", bgr_to_rgb(cleaned_full), "2 ngưỡng trễ (0% chạm ảnh sạch)"),
            ("3. Beer–Lambert Plasma WB", bgr_to_rgb(wb_full), f"strength={color_strength:.2f} (đồng bộ đèn)"),
            ("4. Gentle Unsharp Mask", bgr_to_rgb(sharp_full), "Làm nét vi hạt, không tối nền"),
            ("5. Physics-DIP CNN (224×224)", bgr_to_rgb(phys_224), "Đầu vào v2 (93.11% Acc)"),
            ("6. Bản đồ nhân tím (HSV+LAB)", seg_dz["purple_map"], "Tách nhân cho nhánh 418-feat"),
            ("7. Mặt nạ nhân sạch", seg_dz["nucleus_mask"], f"Otsu T*={seg_dz['otsu_thresh']:.0f}"),
            ("8. Phân đoạn Song vùng", bgr_to_rgb(dual_vis), f"Lobes: {seg_dz['contour_lobes']} / WS: {seg_dz['watershed_lobes']}"),
            ("9. Fixed-Scale ROI (160×160)", bgr_to_rgb(roi_160), "Cho 418 đặc trưng Đức"),
            ("10. Đối chiếu v1 (Reinhard+CLAHE)", bgr_to_rgb(v1_ref_roi), "Bản cũ bị tối nền Monocyte"),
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
        return {
            "steps": steps,
            "stats": stats,
            "preview_overlay": dual_vis,
            "enhanced": sharp_full,
            "cnn_input_bgr": phys_224,
            "ml_input_bgr": wb_240,
        }

    if pipeline_mode == "adaptive":
        resized = standardize_resolution(img_bgr, short_side=240)
        cleaned, border_mask = auto_clean_borders(resized)
        valid_mask = cv2.bitwise_not(border_mask)
        reinhard_bgr = reinhard_color_normalize(
            cleaned, ref_stats=ref_stats, valid_mask=valid_mask, strength=color_strength
        )
        denoised = denoise_image(reinhard_bgr, method=denoise_method)
        enhanced = apply_clahe_lab(denoised, clip_limit=clip_limit)
        seg_dz = segment_wbc_dual_zone(enhanced, border_mask=border_mask)
        dual_vis = draw_dual_zone_overlay(enhanced, seg_dz)
        roi_160, _ = extract_fixed_scale_roi_v2(enhanced, seg_dz["centroid"], crop_size=160)
        roi_224 = extract_adaptive_cnn_roi(
            img_bgr, ref_stats=ref_stats, crop_size=224, light_clahe=True, color_strength=color_strength
        )
        enh_metrics = compute_enhancement_metrics(resized, enhanced, valid_mask=valid_mask)
        nuc_ratio = float(np.count_nonzero(seg_dz["nucleus_mask"])) / max(1, enhanced.shape[0] * enhanced.shape[1]) * 100.0

        steps = [
            ("1. Ảnh gốc đầu vào", bgr_to_rgb(img_bgr), f"{w0}×{h0} px"),
            ("2. Scale 240px & Khử viền", bgr_to_rgb(cleaned), f"{cleaned.shape[1]}×{cleaned.shape[0]} px"),
            ("3. Chuẩn hóa màu Reinhard", bgr_to_rgb(reinhard_bgr), f"strength={color_strength:.2f}"),
            (f"4. Khử nhiễu ({denoise_method})", bgr_to_rgb(denoised), "Bảo toàn biên nhân"),
            ("5. CLAHE kênh L* (LAB)", bgr_to_rgb(enhanced), f"clipLimit={clip_limit:.1f}"),
            ("6. Bản đồ nhân tím (HSV+LAB)", seg_dz["purple_map"], "Kênh S + Blue-excess"),
            ("7. Mặt nạ nhân sạch", seg_dz["nucleus_mask"], f"Otsu T*={seg_dz['otsu_thresh']:.0f}"),
            ("8. Phân đoạn Song vùng", bgr_to_rgb(dual_vis), f"Lobes: {seg_dz['contour_lobes']} / WS: {seg_dz['watershed_lobes']}"),
            ("9. Fixed-Scale ROI (160×160)", bgr_to_rgb(roi_160), "Cho đặc trưng Mục 1.4"),
            ("10. Adaptive CNN ROI (224×224)", bgr_to_rgb(roi_224), "Light CLAHE 1.5 + Reflect"),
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
        return {
            "steps": steps,
            "stats": stats,
            "preview_overlay": dual_vis,
            "enhanced": enhanced,
            "cnn_input_bgr": roi_224,
            "ml_input_bgr": reinhard_bgr,
        }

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
        return {
            "steps": steps,
            "stats": stats,
            "preview_overlay": dual_vis,
            "enhanced": enhanced,
            "cnn_input_bgr": roi_160,
            "ml_input_bgr": enhanced,
        }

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
    return {
        "steps": steps,
        "stats": stats,
        "preview_overlay": roi_info["overlay_bgr"],
        "enhanced": enhanced,
        "cnn_input_bgr": fixed_roi,
        "ml_input_bgr": enhanced,
    }


# ---------------------------------------------------------------------------
# Unified Multi-Model Inference
# ---------------------------------------------------------------------------
def run_selected_models(
    img_bgr: np.ndarray,
    selected_entries: list[dict],
    ref_stats: dict,
    use_tta: bool,
    color_strength: float,
    override_cnn_bgr: np.ndarray | None = None,
    override_ml_bgr: np.ndarray | None = None,
    override_label: str | None = None,
) -> list[dict]:
    results = []
    for entry in selected_entries:
        p = str(entry["path"])
        t0 = time.perf_counter()

        if entry["kind"] == "dl":
            model, arch, mode, classes, device = load_dl_model_cached(p)
            if override_cnn_bgr is not None:
                eff_img = override_cnn_bgr
                eff_mode = "raw"
                disp_mode = f"override ({override_label})"
            else:
                eff_img = img_bgr
                eff_mode = mode
                disp_mode = mode

            pred_lbl, probs, proc_bgr = predict_single_image(
                model,
                eff_img,
                mode=eff_mode,
                device=device,
                ref_stats=ref_stats,
                use_tta=(use_tta and (mode in ("physics_dip", "hybrid_physics", "adaptive", "hybrid_adaptive") or override_cnn_bgr is not None)),
                color_strength=color_strength,
            )
            ms = (time.perf_counter() - t0) * 1000.0
            pred_idx = int(np.argmax(probs))
            results.append(
                {
                    "id": entry["id"],
                    "Model": entry["label"],
                    "Nhóm": entry["group"],
                    "Chế độ ảnh": disp_mode,
                    "Dự đoán": pred_lbl,
                    "Độ tin cậy (%)": round(float(probs[pred_idx] * 100.0), 2),
                    "Thời gian (ms)": round(ms, 1),
                    "probs": probs,
                    "proc_bgr": proc_bgr,
                    "eff_img": eff_img,
                    "eff_mode": eff_mode,
                    "entry": entry,
                    "dl_bundle": (model, arch, eff_mode, classes, device),
                }
            )

        elif entry["kind"] == "histgb":
            bundle = load_histgb_cached(p)
            clf = bundle["model"]
            classes = bundle.get("classes", WBC_CLASSES)
            if override_ml_bgr is not None:
                std_img = override_ml_bgr
                disp_mode = f"override ({override_label}) + 418-feat"
            elif bundle.get("mode") == "plasma_wb":
                resized = standardize_resolution(img_bgr, short_side=240)
                cleaned, bmask = auto_clean_borders(resized)
                std_img = plasma_white_balance(cleaned, strength=color_strength, valid_mask=cv2.bitwise_not(bmask))
                disp_mode = "plasma_wb + 418-feat"
            else:
                m_ref = bundle.get("ref_stats", ref_stats)
                std_img, _ = adaptive_standardize_image(
                    img_bgr, ref_stats=m_ref, short_side=240, color_strength=color_strength
                )
                disp_mode = "adaptive + 418-feat"
            feats = np.nan_to_num(extract_improved_features(std_img)).astype(np.float32).reshape(1, -1)
            probs = clf.predict_proba(feats)[0]
            ms = (time.perf_counter() - t0) * 1000.0
            pred_idx = int(np.argmax(probs))
            results.append(
                {
                    "id": entry["id"],
                    "Model": entry["label"],
                    "Nhóm": entry["group"],
                    "Chế độ ảnh": disp_mode,
                    "Dự đoán": classes[pred_idx],
                    "Độ tin cậy (%)": round(float(probs[pred_idx] * 100.0), 2),
                    "Thời gian (ms)": round(ms, 1),
                    "probs": probs,
                    "proc_bgr": std_img,
                    "eff_img": std_img,
                    "eff_mode": disp_mode,
                    "entry": entry,
                    "dl_bundle": None,
                }
            )

        elif entry["kind"] == "ml_raw_joblib":
            bundle = load_histgb_cached(p)
            clf = bundle["model"]
            classes = bundle.get("classes", WBC_CLASSES)
            feats = np.nan_to_num(extract_raw_features(img_bgr)).astype(np.float32).reshape(1, -1)
            probs = clf.predict_proba(feats)[0]
            ms = (time.perf_counter() - t0) * 1000.0
            pred_idx = int(np.argmax(probs))
            results.append(
                {
                    "id": entry["id"],
                    "Model": entry["label"],
                    "Nhóm": entry["group"],
                    "Chế độ ảnh": "raw (346-feat thô)",
                    "Dự đoán": classes[pred_idx],
                    "Độ tin cậy (%)": round(float(probs[pred_idx] * 100.0), 2),
                    "Thời gian (ms)": round(ms, 1),
                    "probs": probs,
                    "proc_bgr": img_bgr,
                    "eff_img": img_bgr,
                    "eff_mode": "raw",
                    "entry": entry,
                    "dl_bundle": None,
                }
            )

        elif entry["kind"] == "baseline_ml":
            clf = load_baseline_ml_cached(p)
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
                    "entry": entry,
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
# Main Analysis View (Hero Diagnosis + Grad-CAM + Step-by-Step + Comparison)
# ---------------------------------------------------------------------------
def render_analysis_view(
    img_bgr: np.ndarray,
    selected_entries: list[dict],
    pipeline_mode: str,
    denoise_method: str,
    clip_limit: float,
    color_strength: float,
    use_tta: bool,
    apply_pipe_to_models: bool,
    pert_key: str,
    ref_stats: dict,
    ground_truth: str | None = None,
    key_prefix: str = "img",
):
    work_bgr = apply_perturbation(img_bgr, pert_key, seed=42)

    with st.spinner("Đang chạy pipeline xử lý ảnh và suy luận mô hình..."):
        pipe_out = run_visual_pipeline(
            work_bgr,
            pipeline_mode=pipeline_mode,
            denoise_method=denoise_method,
            clip_limit=clip_limit,
            color_strength=color_strength,
            ref_stats=ref_stats,
        )
        preds = run_selected_models(
            work_bgr,
            selected_entries=selected_entries,
            ref_stats=ref_stats,
            use_tta=use_tta,
            color_strength=color_strength,
            override_cnn_bgr=pipe_out["cnn_input_bgr"] if apply_pipe_to_models else None,
            override_ml_bgr=pipe_out["ml_input_bgr"] if apply_pipe_to_models else None,
            override_label=pipeline_mode if apply_pipe_to_models else None,
        )

    # ---------------- Section 1: Hero Diagnostic Result + Grad-CAM ----------------
    st.markdown('<div class="section-heading">1. Kết quả Chẩn đoán & Giải thích trực quan (Grad-CAM)</div>', unsafe_allow_html=True)

    if not preds:
        st.warning("Chưa có mô hình nào được chọn. Hãy chọn ít nhất 1 mô hình ở thanh bên trái.")
    else:
        if apply_pipe_to_models:
            st.info(
                f"🔬 **Chế độ thử nghiệm Pipeline đang BẬT**: Các mô hình đang nhận trực tiếp ảnh đầu ra của "
                f"`{pipeline_mode}` (Khử nhiễu: `{denoise_method}`, CLAHE: `{clip_limit:.1f}`, Reinhard: `{color_strength:.2f}`)."
            )

        # Bộ chọn thống nhất: đổi mô hình sẽ cập nhật ĐỒNG THỜI Thẻ chẩn đoán + Biểu đồ xác suất + Grad-CAM
        pred_names = [r["Model"] for r in preds]
        sel_model_name = st.selectbox(
            "🔍 Chọn mô hình hiển thị chi tiết (đồng bộ Chẩn đoán • Biểu đồ xác suất • Grad-CAM):",
            pred_names,
            index=0,
            key=f"{key_prefix}_detail_model_sel",
        )
        primary = next(r for r in preds if r["Model"] == sel_model_name)
        pred_cls = primary["Dự đoán"]
        meta = WBC_META[pred_cls]

        # Consensus & Soft-Voting Ensemble across selected models
        agree_count = sum(1 for r in preds if r["Dự đoán"] == pred_cls)
        ens_probs = np.mean([r["probs"] for r in preds], axis=0)
        ens_idx = int(np.argmax(ens_probs))
        ens_cls = WBC_CLASSES[ens_idx]
        ens_conf = float(ens_probs[ens_idx] * 100.0)
        ens_html = (
            f'<div style="font-size:0.84rem;color:#0f4c5c;margin-top:0.3rem;">'
            f'🤝 <b>Hội chẩn Ensemble ({len(preds)} mô hình):</b> '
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
                    <div class="diag-label">Mô hình đang xem • {primary['Model']} ({primary['Chế độ ảnh']})</div>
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
            if primary["dl_bundle"] is not None:
                m, arch, eff_mode, _, device = primary["dl_bundle"]
                cam_bgr, cam_lbl, cam_probs = compute_gradcam(
                    m,
                    arch,
                    primary["eff_img"],
                    mode=eff_mode,
                    device=device,
                    ref_stats=ref_stats,
                    color_strength=color_strength,
                )
                st.caption(f"Bản đồ nhiệt chú ý **Grad-CAM** của `{primary['Model']}`:")
                c_in, c_hm = st.columns(2)
                c_in.image(
                    bgr_to_rgb(primary["proc_bgr"]),
                    caption=f"Đầu vào của mô hình ({primary['Chế độ ảnh']})",
                    width="stretch",
                )
                c_hm.image(
                    bgr_to_rgb(cam_bgr),
                    caption=f"Grad-CAM → {cam_lbl} ({cam_probs.max()*100:.1f}%)",
                    width="stretch",
                )
            else:
                st.info(
                    f"`{primary['Model']}` là mô hình Học máy cổ điển (418 đặc trưng Huyết học — không có bản đồ nhiệt CNN Grad-CAM). "
                    "Chọn một mô hình CNN ở ô phía trên để xem bản đồ nhiệt Grad-CAM."
                )
                st.image(
                    bgr_to_rgb(primary["proc_bgr"]),
                    caption=f"Ảnh chuẩn hóa đầu vào cho trích xuất 418 đặc trưng ({primary['Chế độ ảnh']})",
                    width="stretch",
                )

    # ---------------- Section 2: Step-by-Step Image Processing Pipeline ----------------
    pipe_title_map = {
        "physics_dip_v2": "Physics-Based DIP v2 (Beer–Lambert Plasma WB + Gentle Unsharp — 93.11% Acc)",
        "adaptive": "Adaptive v1 (Global Reinhard + Light CLAHE 1.5 — Đối chứng)",
        "improved_1_4": "Pipeline Cải tiến Mục 1.4 (Khử góc đen + Phân đoạn Song vùng)",
        "classic_1_3": "Pipeline Gốc Mục 1.3 (Bilateral + CLAHE + Watershed)",
    }
    st.markdown(
        f'<div class="section-heading">2. Các bước Xử lý ảnh trung gian — {pipe_title_map[pipeline_mode]}</div>',
        unsafe_allow_html=True,
    )

    # KPI strip for image enhancement & segmentation metrics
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
        st.markdown('<div class="section-heading">3. Đối sánh Đa mô hình trên ảnh hiện tại</div>', unsafe_allow_html=True)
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
# Tab 2: Experimental Benchmarks & Report Figures
# ---------------------------------------------------------------------------
def render_benchmark_tab():
    out_dir = PROJECT_ROOT / "outputs"
    fig_root = out_dir / "figures"

    # ---------------- 1. Lộ trình Tiến hóa Toàn đề tài ----------------
    st.markdown(
        '<div class="section-heading">1. Lộ trình Tiến hóa Toàn đề tài (Từ SVM/RF & BCCD → Cross-Domain v1 → Chốt v2 93.11%)</div>',
        unsafe_allow_html=True,
    )
    evo_rows = [
        {"Giai đoạn": "GĐ 1 — Học máy truyền thống (SVM / RF trên BCCD)", "Dữ liệu": "Kaggle BCCD (348 tế bào gốc xoay)", "Kết quả chính": "40.5% (Raw) → 68.9% (DIP)", "Nhận xét & Quyết định": "Đặc trưng thủ công truyền thống còn hạn chế → chuyển sang Deep Learning."},
        {"Giai đoạn": "GĐ 2 — Deep Learning ban đầu trên BCCD", "Dữ liệu": "Kaggle BCCD (12,444 ảnh xoay)", "Kết quả chính": "88.5% – 89.9% (MobileNetV2 / ResNet50)", "Nhận xét & Quyết định": "Tập ít tế bào gốc + nhiễu nhãn nên chưa phát huy sức mạnh CNN → mở rộng thêm dữ liệu."},
        {"Giai đoạn": "GĐ 3 — Cross-Domain v1 (Reinhard toàn khung + CLAHE + ROI)", "Dữ liệu": "Train: PBC+Raabin (25,412) → Test: Matek (14,743)", "Kết quả chính": "88.03% Acc / 83.74% F1 (thấp hơn Raw)", "Nhận xét & Quyết định": "Tách riêng bệnh viện giúp đánh giá khách quan; phát hiện CLAHE + Reinhard toàn khung làm tối bào tương Monocyte."},
        {"Giai đoạn": "GĐ 4 — Cross-Domain v2 (Beer–Lambert Plasma WB + Unsharp + CBAM) ★", "Dữ liệu": "Train: PBC+Raabin (25,412) → Test: Matek (14,743)", "Kết quả chính": "93.11% Acc / 90.09% F1 (Vượt Raw trên cả 4/4 lớp!)", "Nhận xét & Quyết định": "Khắc phục hoàn toàn lỗi v1 (+5.08% Acc / +6.35% F1), chứng minh rõ hiệu quả Xử lý ảnh → CHỐT LÀM ỨNG DỤNG."},
    ]
    st.dataframe(pd.DataFrame(evo_rows), width="stretch", hide_index=True)
    evo_fig = fig_root / "03_classification" / "research_evolution_summary.png"
    if evo_fig.exists():
        st.image(str(evo_fig), caption="Tổng quan Lộ trình Tiến hóa Giải pháp qua 4 Giai đoạn (300 DPI)", width="stretch")

    # ---------------- 2. Kết quả 4 Mô hình Chốt Cross-Domain v2 ----------------
    cd_p = out_dir / "colab_crossdomain_4stages_metrics.json"
    if cd_p.exists():
        st.markdown(
            '<div class="section-heading">2. Kết quả 4 Mô hình Chốt Cross-Domain v2 (Unseen Test: Matek AML-LMU, 14,743 ảnh)</div>',
            unsafe_allow_html=True,
        )
        cd_data = json.loads(cd_p.read_text(encoding="utf-8"))
        cd_rows = []
        for _, m in cd_data.items():
            f1_c = m.get("per_class_f1", {})
            cd_rows.append(
                {
                    "Mô hình / Bậc": m.get("stage", "-"),
                    "Val PBC+Raabin (%)": round((m.get("val_accuracy_pbc_raabin") or 0) * 100, 2),
                    "Matek Acc (%)": round(m.get("matek_test_accuracy", 0) * 100, 2),
                    "Matek Macro-F1 (%)": round(m.get("matek_f1_macro", 0) * 100, 2),
                    "Macro-Recall (%)": round(m.get("matek_recall_macro", 0) * 100, 2),
                    "EOS F1": round(f1_c.get("EOSINOPHIL", 0) * 100, 2),
                    "LYT F1": round(f1_c.get("LYMPHOCYTE", 0) * 100, 2),
                    "MON F1": round(f1_c.get("MONOCYTE", 0) * 100, 2),
                    "NEU F1": round(f1_c.get("NEUTROPHIL", 0) * 100, 2),
                }
            )
        st.dataframe(pd.DataFrame(cd_rows), width="stretch", hide_index=True)

        c_prog, c_cm = st.columns([1.05, 1.0])
        p_prog = fig_root / "03_classification" / "crossdomain_4stages_progression.png"
        p_cm = fig_root / "03_classification" / "crossdomain_4stages_confusion_matrices.png"
        if p_prog.exists():
            c_prog.image(str(p_prog), caption="Biểu đồ đối sánh 4 mô hình chốt trên Unseen Matek (14,743 ảnh)", width="stretch")
        if p_cm.exists():
            c_cm.image(str(p_cm), caption="Ma trận nhầm lẫn 2×2 cho đúng 4 mô hình chốt (v2)", width="stretch")

    # ---------------- 3. Đối chiếu v1 vs v2 ----------------
    v1_p = out_dir / "colab_crossdomain_4stages_metrics_v1.json"
    if v1_p.exists() and cd_p.exists():
        st.markdown(
            '<div class="section-heading">3. Minh chứng Hiệu quả Cải tiến Phép biến đổi: Lần 1 (v1) vs Lần 2 (v2)</div>',
            unsafe_allow_html=True,
        )
        v1_data = json.loads(v1_p.read_text(encoding="utf-8"))
        v2_data = json.loads(cd_p.read_text(encoding="utf-8"))
        pairs = [
            ("Bậc 2 — Tham chiếu (Basic DIP → Physics-DIP)", "stage2_resnet50_basic_dip", "stage2_resnet50_physics_dip"),
            ("Bậc 3b — Chốt ứng dụng (ResNet50+CBAM + TTA)", "stage3_resnet50_cbam_adaptive", "stage3_resnet50_cbam_physics"),
        ]
        comp_rows = []
        for title, k1, k2 in pairs:
            if k1 in v1_data and k2 in v2_data:
                a1, a2 = v1_data[k1]["matek_test_accuracy"] * 100, v2_data[k2]["matek_test_accuracy"] * 100
                f1, f2 = v1_data[k1]["matek_f1_macro"] * 100, v2_data[k2]["matek_f1_macro"] * 100
                comp_rows.append(
                    {
                        "Bậc so sánh": title,
                        "v1 Acc (Reinhard+CLAHE)": f"{a1:.2f}%",
                        "v2 Acc (Beer–Lambert WB)": f"{a2:.2f}%",
                        "Tăng trưởng Acc": f"{a2 - a1:+.2f}%",
                        "v1 Macro-F1": f"{f1:.2f}%",
                        "v2 Macro-F1": f"{f2:.2f}%",
                        "Tăng trưởng F1": f"{f2 - f1:+.2f}%",
                    }
                )
        if comp_rows:
            st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

        c_v12, c_wb = st.columns([1.1, 1.0])
        p_v12 = fig_root / "03_classification" / "crossdomain_v1_vs_v2_comparison.png"
        p_wb = fig_root / "02_preprocessing" / "crossdomain_adaptive_standardization.png"
        if p_v12.exists():
            c_v12.image(str(p_v12), caption="So sánh trực tiếp v1 (Reinhard+CLAHE) vs v2 (Beer–Lambert WB)", width="stretch")
        if p_wb.exists():
            c_wb.image(str(p_wb), caption="Minh họa đồng bộ quang học Beer–Lambert trên 3 bệnh viện (PBC, Raabin, Matek)", width="stretch")

    # ---------------- 4. Minh chứng Giai đoạn đầu trên BCCD (SVM/RF & CNN) ----------------
    st.markdown(
        '<div class="section-heading">4. Minh chứng Giai đoạn đầu trên Tập ít dữ liệu BCCD (SVM/RF truyền thống & CNN BCCD)</div>',
        unsafe_allow_html=True,
    )
    bccd_rows = []
    for fname, grp in [("baseline_ml_metrics.json", "Học máy truyền thống (BCCD)"), ("colab_wbc_metrics.json", "Deep Learning CNN (BCCD)")]:
        p = out_dir / fname
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            for mname, m in d.items():
                bccd_rows.append(
                    {
                        "Nhóm giai đoạn đầu": grp,
                        "Mô hình": mname,
                        "Test Accuracy (%)": round(m.get("accuracy", 0) * 100, 2),
                        "Precision (%)": round(m.get("precision_macro", 0) * 100, 2),
                        "Recall (%)": round(m.get("recall_macro", 0) * 100, 2),
                        "Macro-F1 (%)": round(m.get("f1_macro", 0) * 100, 2),
                    }
                )
    if bccd_rows:
        c_tbl, c_fig = st.columns([1.05, 1.1])
        with c_tbl:
            st.dataframe(pd.DataFrame(bccd_rows), width="stretch", hide_index=True)
        with c_fig:
            p_bccd = fig_root / "03_classification" / "bccd_baseline_vs_dl_summary.png"
            if p_bccd.exists():
                st.image(str(p_bccd), caption="Biểu đồ minh chứng ML truyền thống & CNN trên tập BCCD ít tế bào gốc", width="stretch")

    # ---------------- 5. Thư viện Hình EDA 3 Bệnh viện & Sơ đồ Pipeline ----------------
    st.markdown('<div class="section-heading">5. Thư viện Hình EDA 3 Bệnh viện & Sơ đồ Pipeline (300 DPI)</div>', unsafe_allow_html=True)
    eda_imgs = [
        fig_root / "01_eda" / "crossdomain_distribution.png",
        fig_root / "01_eda" / "crossdomain_domain_comparison.png",
        fig_root / "02_preprocessing" / "overall_pipeline_architecture.png",
    ]
    valid_eda = [p for p in eda_imgs if p.exists()]
    if valid_eda:
        cols = st.columns(len(valid_eda))
        for c, img_p in zip(cols, valid_eda):
            c.image(str(img_p), caption=img_p.name, width="stretch")


# ---------------------------------------------------------------------------
# App Entrypoint
# ---------------------------------------------------------------------------
def main():
    inject_custom_css()
    available_models = get_available_models()
    ref_stats = get_ref_stats()
    sample_datasets = load_sample_datasets()

    cd_models = [m for m in available_models if m["id"].startswith("cd_stage")]
    has_cd = len(cd_models) > 0
    n_ms = len(available_models)
    device_lbl = "CUDA GPU" if (TORCH_AVAILABLE and torch.cuda.is_available()) else "CPU"

    if has_cd:
        banner_title = "🔬 WBC Hematology AI — Cross-Domain v2 (PBC + Raabin → Matek AML-LMU • 93.11% Acc)"
        banner_sub = (
            "Huấn luyện trên <b>PBC Barcelona + Raabin-WBC (25,412 ảnh)</b>, kiểm thử độc lập trên "
            "<b>Matek / Munich AML-LMU (14,743 ảnh)</b> — Đối sánh trực tiếp <b>4 mô hình chốt (1a ML Raw → 1b ResNet50 Raw → 2 Physics-DIP → 3b ResNet50+CBAM 93.11% ★)</b>."
        )
        pill_brain = f"4 Mô hình Chốt v2 (Max 93.11% Acc / 90.09% F1)"
        pill_src = "Train: PBC + Raabin | Unseen Test: Matek LMU"
    else:
        banner_title = "🔬 WBC Hematology AI — Cross-Domain & Multi-source"
        banner_sub = (
            f"Nhánh <b>feat/multi-source-dataset-pipeline</b> — Đã sẵn sàng dữ liệu kiểm thử chéo <b>Matek / Munich AML-LMU (14,743 ảnh)</b> "
            f"và bộ <b>Adaptive Unified Pipeline</b> (Reinhard CIE-Lab + Dual-Zone + ResNet50+CBAM). Chạy notebook Colab 4 bậc để nạp thêm bộ trọng số Cross-Domain."
        )
        pill_brain = f"Models khả dụng: {n_ms}"
        pill_src = "PBC • Raabin • Matek LMU"

    st.markdown(
        f"""
        <div class="hero-banner">
            <h1>{banner_title}</h1>
            <p>{banner_sub}</p>
            <div class="pill-row">
                <span class="pill">4 Lớp: Eosinophil • Lymphocyte • Monocyte • Neutrophil</span>
                <span class="pill">{pill_brain}</span>
                <span class="pill">{pill_src}</span>
                <span class="pill">Thiết bị: {device_lbl}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---------------- Sidebar Controls ----------------
    with st.sidebar:
        st.header("⚙️ Cấu hình Xử lý ảnh")
        pipe_choice = st.selectbox(
            "Pipeline hiển thị từng bước:",
            [
                ("physics_dip_v2", "Physics-Based DIP v2 — Beer–Lambert WB (Mặc định)"),
                ("adaptive", "Adaptive v1 — Reinhard + CLAHE (Đối chứng)"),
                ("improved_1_4", "Cải tiến Mục 1.4 (Dual-Zone)"),
                ("classic_1_3", "Gốc Mục 1.3 (Watershed)"),
            ],
            format_func=lambda x: x[1],
            index=0,
        )[0]

        denoise_method = st.selectbox(
            "Bộ lọc khử nhiễu (nhánh phân đoạn):",
            ["bilateral", "gaussian", "median", "none"],
            index=0,
        )
        clip_limit = st.slider("CLAHE clipLimit (nhánh phân đoạn)", 1.0, 5.0, 2.0, 0.1)
        color_strength = st.slider(
            "Cường độ chuẩn hóa nguồn sáng (Beer–Lambert WB)",
            0.0,
            1.0,
            0.85,
            0.05,
            help="Đồng bộ ánh sáng nền huyết tương giữa các bệnh viện theo định luật Beer–Lambert mà bảo toàn màu bào tương Monocyte.",
        )
        use_tta = st.toggle("Bật TTA (3× Flip) cho Physics-DIP CNN", value=True)
        apply_pipe_to_models = st.toggle(
            "Áp dụng Pipeline & tham số trên vào đầu vào Mô hình",
            value=False,
            help=(
                "Mặc định (Tắt): mỗi mô hình dùng đúng chế độ tiền xử lý lúc huấn luyện (physics_dip/raw) để đạt 93.11% Acc trên Matek. "
                "Khi Bật: ép toàn bộ mô hình nhận trực tiếp ảnh đầu ra của Pipeline/Denoise/CLAHE đang chọn ở trên để kiểm chứng tác động lên độ tin cậy."
            ),
        )
        if not apply_pipe_to_models:
            st.caption("ℹ️ Mặc định: đổi *Pipeline / Khử nhiễu / CLAHE* sẽ cập nhật 10 ảnh Mục 2; kéo *Beer–Lambert WB* hoặc bật công tắc trên sẽ tác động trực tiếp vào độ tin cậy dự đoán.")

        st.divider()
        st.header("🧠 Chọn Mô hình Đối sánh")
        all_labels = [m["label"] for m in available_models]
        default_labels = [m["label"] for m in cd_models] if has_cd else all_labels
        preset_opts = [
            "Trọn bộ 4 Mô hình Chốt (Mặc định)",
            "Tùy chọn thủ công",
        ]

        preset = st.radio("Bộ chọn nhanh:", preset_opts, index=0)
        if preset == preset_opts[0]:
            selected_labels = default_labels
            st.caption(f"Đang đối sánh đủ **{len(selected_labels)}** mô hình chốt (1a, 1b, 2, 3b).")
        else:
            selected_labels = st.multiselect(
                "Chọn mô hình đối sánh:",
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
                "🧪 Chọn ảnh mẫu Test",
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
                        color_strength,
                        use_tta,
                        apply_pipe_to_models,
                        pert_key,
                        ref_stats,
                        ground_truth=None,
                        key_prefix="upload",
                    )
            else:
                st.info("👆 Hãy tải lên một ảnh tế bào bạch cầu (từ máy tính hoặc kính hiển vi), hoặc chuyển sang mục **🧪 Chọn ảnh mẫu Test** để thử ngay!")

        # ---- Mode 2: Sample from Test sets ----
        elif input_mode.startswith("🧪"):
            if not sample_datasets:
                st.warning("Chưa tìm thấy tập mẫu `data/processed/multisource_test.csv` hoặc `data/processed/test.csv`.")
            else:
                c_ds, c_src, c_cls, c_idx = st.columns([1.4, 1.0, 1.0, 1.2])
                ds_name = c_ds.selectbox("Bộ dữ liệu mẫu:", list(sample_datasets.keys()))
                df_ds = sample_datasets[ds_name]

                sources = sorted(df_ds["source"].dropna().unique().tolist()) if "source" in df_ds.columns else ["All"]
                sel_src = c_src.selectbox("Nguồn ảnh:", sources)
                sub_src = df_ds[df_ds["source"] == sel_src] if "source" in df_ds.columns else df_ds

                avail_cls = [c for c in WBC_CLASSES if c in sub_src["label"].values]
                sel_cls = c_cls.selectbox("Dòng bạch cầu (GT):", avail_cls)
                sub = sub_src[sub_src["label"] == sel_cls].reset_index(drop=True)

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
                                f"Mẫu: **{img_path.name}** | Nguồn: **{sel_src}** | "
                                f"Nhãn thực tế (GT): **{sel_cls}** | Kích thước: `{img_bgr.shape[1]}×{img_bgr.shape[0]}` px"
                            )
                            render_analysis_view(
                                img_bgr,
                                selected_entries,
                                pipe_choice,
                                denoise_method,
                                clip_limit,
                                color_strength,
                                use_tta,
                                apply_pipe_to_models,
                                pert_key,
                                ref_stats,
                                ground_truth=sel_cls,
                                key_prefix="sample",
                            )
                        else:
                            st.error(f"Không đọc được ảnh tại `{img_path}`.")
                    else:
                        st.error(
                            "Không tìm thấy tệp ảnh mẫu trên ổ đĩa. Hãy chạy `python src/download_data.py` "
                            "hoặc dùng chế độ **Tải ảnh từ máy**."
                        )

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
                            color_strength,
                            use_tta,
                            apply_pipe_to_models,
                            pert_key,
                            ref_stats,
                            ground_truth=None,
                            key_prefix="camera",
                        )
            else:
                c_dev, c_btn = st.columns([1, 2])
                dev_id = c_dev.number_input("Camera Device ID", min_value=0, max_value=5, value=0)
                run_live = c_btn.toggle("Bật luồng Webcam trực tiếp", value=False)
                # Ưu tiên model nhẹ nhất trong danh sách đang chọn để đạt FPS cao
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
                        st.error(f"Không mở được Webcam (Device {dev_id}). Hãy kiểm tra thiết bị hoặc dùng chế độ Chụp ảnh trình duyệt.")
                    else:
                        try:
                            while run_live:
                                ret, frame = cap.read()
                                if not ret:
                                    break
                                work = apply_perturbation(frame, pert_key)
                                pipe_out = run_visual_pipeline(
                                    work, pipe_choice, denoise_method, clip_limit, color_strength, ref_stats
                                )
                                combined = np.hstack(
                                    [
                                        cv2.resize(work, (320, 240)),
                                        cv2.resize(pipe_out["enhanced"], (320, 240)),
                                        cv2.resize(pipe_out["preview_overlay"], (320, 240)),
                                    ]
                                )
                                frame_placeholder.image(
                                    bgr_to_rgb(combined),
                                    caption="Trái: Đầu vào | Giữa: Chuẩn hóa + CLAHE | Phải: Phân đoạn & Tâm tế bào",
                                    width="stretch",
                                )
                                if live_entry:
                                    res = run_selected_models(
                                        work, [live_entry], ref_stats, use_tta=False, color_strength=color_strength
                                    )[0]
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
                                preds = run_selected_models(
                                    work,
                                    selected_entries,
                                    ref_stats,
                                    use_tta=False,
                                    color_strength=color_strength,
                                )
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
                            color_strength,
                            use_tta,
                            apply_pipe_to_models,
                            pert_key,
                            ref_stats,
                            ground_truth=None,
                            key_prefix=f"vid_{f_num}",
                        )
                    else:
                        st.error("Không đọc được khung hình hợp lệ từ video này.")

    with tab_bench:
        render_benchmark_tab()


if __name__ == "__main__":
    main()
