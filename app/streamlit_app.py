"""
Giao diện Demo Trực quan (Streamlit App - Mục 1.5)
Hỗ trợ:
  1. Nạp dữ liệu từ 3 nguồn: Ảnh tĩnh | Video (.mp4/.avi) | Camera (Chụp ảnh / Webcam Live).
  2. Mô phỏng suy biến trực tiếp (Ánh sáng, Nhiễu, Mờ, Góc chụp, Độ phân giải).
  3. Hiển thị toàn bộ các ảnh trung gian của từng bước xử lý ảnh:
       Gốc -> Khử nhiễu -> CLAHE (LAB) -> Bản đồ nhân tím (HSV+LAB)
       -> Phân ngưỡng Otsu -> Morphology -> Watershed -> Contours & ROI -> Fixed-Scale ROI.
  4. Đối sánh dự đoán giữa Baseline ML (SVM Raw / Preprocessed, Random Forest)
     và 2 Mô hình Deep Learning (MobileNetV2, ResNet50) kèm Grad-CAM.
"""

from pathlib import Path
import sys
import tempfile
import time
import json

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

try:
    import torch
    from src.dl_models import compute_gradcam, load_dl_checkpoint, predict_single_image
    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False


st.set_page_config(
    page_title="Blood Cell Detection & Analysis Demo",
    page_icon="🔬",
    layout="wide",
)


def bgr_to_rgb(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


@st.cache_resource
def load_all_models():
    models_dir = PROJECT_ROOT / "models"
    ml_models = {}
    for fname, label, feat_mode in [
        ("baseline_svm_raw.pkl", "SVM Baseline (Raw)", "raw"),
        ("baseline_svm_preprocessed.pkl", "SVM Baseline (Preprocessed)", "preprocessed"),
        ("baseline_rf_preprocessed.pkl", "Random Forest (Preprocessed)", "preprocessed"),
    ]:
        p = models_dir / fname
        if p.exists():
            ml_models[label] = (joblib.load(p), feat_mode)

    dl_models = {}
    if TORCH_AVAILABLE:
        for fname, label in [
            ("mobilenetv2_raw.pth", "MobileNetV2 (Raw)"),
            ("mobilenetv2_fixed_roi.pth", "MobileNetV2 (Fixed-ROI)"),
            ("resnet50_raw.pth", "ResNet50 (Raw)"),
            ("resnet50_fixed_roi.pth", "ResNet50 (Fixed-ROI)"),
            ("best_wbc_resnet50.pth", "ResNet50 (CLAHE-ROI)"),
        ]:
            p = models_dir / fname
            if p.exists():
                dl_models[label] = load_dl_checkpoint(p)
    return ml_models, dl_models


def run_step_by_step_pipeline(img_bgr: np.ndarray, denoise_method: str, clip_limit: float):
    """Chạy tuần tự từng bước xử lý ảnh với tham số tùy chỉnh từ giao diện."""
    denoised = denoise_image(img_bgr, method=denoise_method)
    enhanced = apply_clahe_lab(denoised, clip_limit=clip_limit)
    seg = segment_wbc_nucleus(enhanced)
    roi_info = extract_roi_and_contours(enhanced, seg["mask_clean"])
    fixed_roi = extract_fixed_scale_roi(denoised, crop_size=160, clip_limit=min(clip_limit, 2.0))

    watershed_vis = enhanced.copy()
    watershed_vis[seg["markers"] == -1] = [0, 0, 255]

    return {
        "original": img_bgr,
        "denoised": denoised,
        "clahe": enhanced,
        "purple_map": seg["s_channel"],
        "otsu_thresh": seg["otsu_thresh"],
        "binary_otsu": seg["binary_otsu"],
        "mask_clean": seg["mask_clean"],
        "watershed": watershed_vis,
        "overlay": roi_info["overlay_bgr"],
        "roi": roi_info["roi_bgr"],
        "fixed_roi": fixed_roi,
        "lobes": roi_info["nucleus_lobes_count"],
    }


def predict_all_models(img_bgr: np.ndarray, ml_models: dict, dl_models: dict) -> list[dict]:
    """Chạy dự đoán trên toàn bộ Baseline ML & DL models đang khả dụng."""
    results = []
    for name, (clf, feat_mode) in ml_models.items():
        t0 = time.perf_counter()
        feats = extract_raw_features(img_bgr) if feat_mode == "raw" else extract_classical_features(img_bgr, use_clahe=True)
        X = feats.reshape(1, -1)
        if hasattr(clf, "predict_proba"):
            probs = clf.predict_proba(X)[0]
        else:
            idx = int(clf.predict(X)[0])
            probs = np.eye(len(WBC_CLASSES))[idx]
        ms = (time.perf_counter() - t0) * 1000.0
        pred_idx = int(np.argmax(probs))
        results.append({
            "Model": name,
            "Nhóm": "Baseline ML",
            "Dự đoán": WBC_CLASSES[pred_idx],
            "Độ tin cậy (%)": round(float(probs[pred_idx] * 100), 2),
            "Thời gian (ms)": round(ms, 2),
            "probs": probs,
        })

    for name, (m, arch, mode, _, device) in dl_models.items():
        t0 = time.perf_counter()
        pred_lbl, probs, _ = predict_single_image(m, img_bgr, mode=mode, device=device)
        ms = (time.perf_counter() - t0) * 1000.0
        pred_idx = int(np.argmax(probs))
        results.append({
            "Model": name,
            "Nhóm": "Deep Learning",
            "Dự đoán": pred_lbl,
            "Độ tin cậy (%)": round(float(probs[pred_idx] * 100), 2),
            "Thời gian (ms)": round(ms, 2),
            "probs": probs,
        })
    return results


def render_analysis_view(img_bgr: np.ndarray, ml_models: dict, dl_models: dict, denoise_method: str, clip_limit: float, pert_key: str):
    """Hiển thị ảnh trung gian từng bước + kết quả dự đoán + Grad-CAM cho 1 ảnh BGR."""
    work_bgr = apply_perturbation(img_bgr, pert_key, seed=42)
    steps = run_step_by_step_pipeline(work_bgr, denoise_method=denoise_method, clip_limit=clip_limit)

    st.subheader("1. Ảnh trung gian từng bước xử lý (Image Processing Pipeline)")
    row1 = st.columns(5)
    row1[0].image(bgr_to_rgb(steps["original"]), caption="1. Ảnh đầu vào", use_container_width=True)
    row1[1].image(bgr_to_rgb(steps["denoised"]), caption=f"2. Khử nhiễu ({denoise_method})", use_container_width=True)
    row1[2].image(bgr_to_rgb(steps["clahe"]), caption=f"3. CLAHE kênh L (clip={clip_limit})", use_container_width=True)
    row1[3].image(steps["purple_map"], caption="4. Bản đồ nhân tím (HSV+LAB)", use_container_width=True)
    row1[4].image(steps["binary_otsu"], caption=f"5. Otsu (T*={steps['otsu_thresh']:.0f})", use_container_width=True)

    row2 = st.columns(5)
    row2[0].image(steps["mask_clean"], caption="6. Morphology (Open→Close)", use_container_width=True)
    row2[1].image(bgr_to_rgb(steps["watershed"]), caption="7. Watershed (đường đê đỏ)", use_container_width=True)
    row2[2].image(bgr_to_rgb(steps["overlay"]), caption=f"8. Contours & BBox (Lobes={steps['lobes']})", use_container_width=True)
    row2[3].image(bgr_to_rgb(steps["roi"]), caption="9a. ROI theo Contour", use_container_width=True)
    row2[4].image(bgr_to_rgb(steps["fixed_roi"]), caption="9b. Fixed-Scale ROI (160×160)", use_container_width=True)

    st.divider()
    st.subheader("2. Kết quả Dự đoán & Đối sánh Mô hình (Baseline ML vs Deep Learning)")
    preds = predict_all_models(work_bgr, ml_models, dl_models)
    if not preds:
        st.warning("Chưa tìm thấy file trọng số trong thư mục `models/`. Hãy chạy `python -m src.baseline_ml` và `python -m src.dl_models` trước.")
        return

    df_pred = pd.DataFrame([{k: v for k, v in r.items() if k != "probs"} for r in preds])
    c_left, c_right = st.columns([1.3, 1.0])
    with c_left:
        st.dataframe(df_pred, use_container_width=True, hide_index=True)

        # Biểu đồ xác suất của mô hình tốt nhất (ưu tiên DL Fixed-ROI nếu có)
        best_row = preds[-1]
        prob_df = pd.DataFrame({"Loại bạch cầu": WBC_CLASSES, "Xác suất (%)": (best_row["probs"] * 100).round(2)})
        st.caption(f"Phân bố xác suất 4 lớp theo **{best_row['Model']}**:")
        st.bar_chart(prob_df.set_index("Loại bạch cầu"))

    with c_right:
        if dl_models:
            dl_names = list(dl_models.keys())
            sel_dl = st.selectbox("Xem bản đồ nhiệt Grad-CAM cho mô hình:", dl_names, index=len(dl_names) - 1)
            m, arch, mode, _, device = dl_models[sel_dl]
            cam_bgr, cam_lbl, _ = compute_gradcam(m, arch, work_bgr, mode=mode, device=device)
            st.image(bgr_to_rgb(cam_bgr), caption=f"Grad-CAM ({sel_dl}) → Dự đoán: {cam_lbl}", use_container_width=True)
        else:
            st.info("Cần file trọng số Deep Learning (.pth) trong `models/` để hiển thị Grad-CAM.")


def render_benchmark_tab():
    st.subheader("Tổng hợp Kết quả Thực nghiệm (Baseline ML, Deep Learning, Độ bền vững & Ablation)")
    out_dir = PROJECT_ROOT / "outputs"

    rows = []
    for fname, group in [("baseline_ml_metrics.json", "Baseline ML"), ("dl_wbc_metrics.json", "Deep Learning (Local)"), ("colab_wbc_metrics.json", "Deep Learning (Colab)")]:
        p = out_dir / fname
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            for model_name, m in data.items():
                rows.append({
                    "Nguồn": group,
                    "Mô hình": model_name,
                    "Accuracy (%)": round(m.get("accuracy", 0) * 100, 2),
                    "Precision (%)": round(m.get("precision_macro", 0) * 100, 2),
                    "Recall (%)": round(m.get("recall_macro", 0) * 100, 2),
                    "Macro-F1 (%)": round(m.get("f1_macro", 0) * 100, 2),
                    "Latency (ms)": m.get("inference_ms_per_sample", "-"),
                })
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    rob_csv = out_dir / "robustness_results.csv"
    if rob_csv.exists():
        st.markdown("#### Bảng Độ bền vững (Accuracy theo 12 điều kiện ảnh)")
        df_rob = pd.read_csv(rob_csv)
        st.dataframe(df_rob.pivot(index="condition", columns="model", values="accuracy").round(4), use_container_width=True)

    abl_csv = out_dir / "ablation_results.csv"
    if abl_csv.exists():
        st.markdown("#### Kết quả Ablation Study (Loại bỏ từng thành phần Pipeline)")
        st.dataframe(pd.read_csv(abl_csv), use_container_width=True, hide_index=True)

    fig_dir = out_dir / "figures" / "05_robustness_ablation"
    if fig_dir.exists():
        imgs = sorted(fig_dir.glob("*.png"))
        if imgs:
            cols = st.columns(min(2, len(imgs)))
            for idx, im_p in enumerate(imgs):
                cols[idx % 2].image(str(im_p), caption=im_p.name, use_container_width=True)


def main():
    st.title("🔬 Hệ thống Phân tích & Nhận dạng Tế bào máu (Blood Cell Analysis)")
    st.caption("Pipeline Xử lý ảnh (Bilateral + CLAHE + Hybrid HSV/LAB + Watershed) • Baseline ML (SVM/RF) • Deep Learning (MobileNetV2 / ResNet50 + Grad-CAM)")

    ml_models, dl_models = load_all_models()

    with st.sidebar:
        st.header("⚙️ Cấu hình Pipeline")
        denoise_method = st.selectbox("Bộ lọc khử nhiễu", ["bilateral", "gaussian", "median", "none"], index=0)
        clip_limit = st.slider("CLAHE clipLimit (kênh L)", 1.0, 5.0, 2.5, 0.1)

        st.header("🧪 Stress-Test Suy biến ảnh")
        pert_map = {lbl: key for key, lbl in PERTURBATION_GROUPS}
        sel_pert_lbl = st.selectbox("Điều kiện giả lập", list(pert_map.keys()), index=0)
        pert_key = pert_map[sel_pert_lbl]

        st.divider()
        st.write(f"**Models khả dụng:** {len(ml_models)} ML | {len(dl_models)} DL")

    tab_demo, tab_bench = st.tabs(["🖥️ Demo Trực quan (Ảnh / Video / Camera)", "📊 Bảng Số liệu & Độ bền vững"])

    with tab_demo:
        input_mode = st.radio("Chọn nguồn dữ liệu đầu vào:", ["🖼️ Ảnh tĩnh (Image)", "🎞️ Video (.mp4 / .avi)", "📷 Camera"], horizontal=True)

        if input_mode.startswith("🖼️"):
            src_choice = st.radio("Nguồn ảnh:", ["Tải ảnh lên", "Chọn ảnh mẫu từ tập Test"], horizontal=True)
            img_bgr = None
            if src_choice == "Tải ảnh lên":
                up = st.file_uploader("Chọn file ảnh tế bào máu", type=["jpg", "jpeg", "png", "bmp"])
                if up is not None:
                    file_bytes = np.asarray(bytearray(up.read()), dtype=np.uint8)
                    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            else:
                test_csv = PROJECT_ROOT / "data" / "processed" / "test.csv"
                if test_csv.exists():
                    df_test = pd.read_csv(test_csv)
                    sel_cls = st.selectbox("Chọn dòng bạch cầu:", WBC_CLASSES)
                    sub = df_test[df_test["label"] == sel_cls].reset_index(drop=True)
                    sample_idx = st.slider("Chỉ số ảnh mẫu", 0, min(50, len(sub) - 1), 0)
                    img_path = Path(sub.loc[sample_idx, "filepath"])
                    if img_path.exists():
                        img_bgr = cv2.imread(str(img_path))
                        st.info(f"Nhãn gốc (Ground Truth): **{sel_cls}** — `{img_path.name}`")
                    else:
                        st.error(f"Không tìm thấy ảnh tại {img_path}")
                else:
                    st.warning("Chưa có `data/processed/test.csv`.")

            if img_bgr is not None:
                render_analysis_view(img_bgr, ml_models, dl_models, denoise_method, clip_limit, pert_key)

        elif input_mode.startswith("🎞️"):
            up_vid = st.file_uploader("Tải lên video (.mp4, .avi, .mov)", type=["mp4", "avi", "mov"])
            c1, c2 = st.columns(2)
            stride = c1.number_input("Lấy mẫu mỗi N khung hình (stride)", min_value=1, max_value=60, value=10)
            max_frames = c2.number_input("Số khung hình phân tích tối đa", min_value=1, max_value=100, value=15)

            if up_vid is not None:
                with tempfile.NamedTemporaryFile(delete=False, suffix=Path(up_vid.name).suffix) as tmp:
                    tmp.write(up_vid.read())
                    vid_path = tmp.name

                cap = cv2.VideoCapture(vid_path)
                sampled_frames, frame_records = [], []
                frame_idx = 0
                while cap.isOpened() and len(sampled_frames) < max_frames:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    if frame_idx % stride == 0:
                        sampled_frames.append((frame_idx, frame))
                        preds = predict_all_models(apply_perturbation(frame, pert_key), ml_models, dl_models)
                        rec = {"Frame": frame_idx}
                        for p in preds:
                            rec[p["Model"]] = f"{p['Dự đoán']} ({p['Độ tin cậy (%)']}%)"
                        frame_records.append(rec)
                    frame_idx += 1
                cap.release()

                if sampled_frames:
                    st.success(f"Đã trích xuất và phân tích {len(sampled_frames)} khung hình.")
                    st.dataframe(pd.DataFrame(frame_records), use_container_width=True, hide_index=True)
                    sel_f = st.slider("Chọn khung hình để xem chi tiết các bước trung gian", 0, len(sampled_frames) - 1, 0)
                    f_num, f_bgr = sampled_frames[sel_f]
                    st.markdown(f"### Chi tiết Khung hình #{f_num}")
                    render_analysis_view(f_bgr, ml_models, dl_models, denoise_method, clip_limit, pert_key)
                else:
                    st.error("Không đọc được khung hình từ video.")

        else:
            cam_mode = st.radio("Chế độ Camera:", ["Chụp ảnh trực tiếp (Trình duyệt)", "Webcam Live (OpenCV Local)"], horizontal=True)
            if cam_mode.startswith("Chụp"):
                cam_img = st.camera_input("Chụp ảnh tiêu bản / màn hình kính hiển vi")
                if cam_img is not None:
                    file_bytes = np.asarray(bytearray(cam_img.read()), dtype=np.uint8)
                    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                    render_analysis_view(img_bgr, ml_models, dl_models, denoise_method, clip_limit, pert_key)
            else:
                run_live = st.checkbox("Bật luồng Webcam trực tiếp (Device 0)")
                frame_placeholder = st.empty()
                info_placeholder = st.empty()
                if run_live:
                    cap = cv2.VideoCapture(0)
                    if not cap.isOpened():
                        st.error("Không mở được Webcam (Device 0).")
                    else:
                        while run_live:
                            ret, frame = cap.read()
                            if not ret:
                                break
                            work = apply_perturbation(frame, pert_key)
                            steps = run_step_by_step_pipeline(work, denoise_method, clip_limit)
                            preds = predict_all_models(work, ml_models, dl_models)
                            summary_txt = " | ".join([f"{p['Model']}: {p['Dự đoán']} ({p['Độ tin cậy (%)']}%)" for p in preds])
                            combined = np.hstack([
                                cv2.resize(steps["original"], (320, 240)),
                                cv2.resize(steps["clahe"], (320, 240)),
                                cv2.resize(steps["overlay"], (320, 240)),
                            ])
                            frame_placeholder.image(bgr_to_rgb(combined), caption="Trái: Đầu vào | Giữa: CLAHE | Phải: Contours & ROI", use_container_width=True)
                            info_placeholder.info(summary_txt if summary_txt else "Chưa có model trong models/")
                            time.sleep(0.05)
                        cap.release()

    with tab_bench:
        render_benchmark_tab()


if __name__ == "__main__":
    main()
