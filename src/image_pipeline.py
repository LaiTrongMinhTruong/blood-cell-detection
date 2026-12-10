"""
Giai doan 2: Pipeline Xu ly anh truyen thong (Classical Computer Vision)
Bao gom:
  - 2.1 Tien xu ly: Khu nhieu (Gaussian/Median/Bilateral) + CLAHE tren kenh L (LAB)
  - 2.2 Phan vung: Kenh S (HSV) + Otsu Thresholding + Morphology (Opening -> Closing) + Watershed
  - 2.3 Dem te bao, cat vung quan tam (ROI Crop) va trich xuat dac trung (Shape + Color + GLCM + HOG)
"""

from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from skimage.feature import graycomatrix, graycoprops, hog


def denoise_image(img_bgr: np.ndarray, method: str = "bilateral") -> np.ndarray:
    """Khu nhieu anh hien vi, uu tien Bilateral de khu nhieu ma van giu sac net bien nhan."""
    if method == "gaussian":
        return cv2.GaussianBlur(img_bgr, (5, 5), 0)
    if method == "median":
        return cv2.medianBlur(img_bgr, 5)
    if method == "bilateral":
        return cv2.bilateralFilter(img_bgr, d=7, sigmaColor=50, sigmaSpace=50)
    return img_bgr.copy()


def apply_clahe_lab(img_bgr: np.ndarray, clip_limit: float = 2.5, tile_grid_size=(8, 8)) -> np.ndarray:
    """Tang tuong phan cuc bo bang CLAHE tren rieng kenh L (LAB) de khong lam lech mau thuoc nhuom."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_ch)
    lab_merged = cv2.merge((l_enhanced, a_ch, b_ch))
    return cv2.cvtColor(lab_merged, cv2.COLOR_LAB2BGR)


def segment_wbc_nucleus(img_enhanced_bgr: np.ndarray):
    """
    Phan vung nhan bach cau bang phuong phap lai ghep HSV + LAB (Hybrid Purple-Nucleus Mask):
      - Bo qua 4 goc tam giac den va mep vien xoay (V > 35 va erode vien den)
      - Loai bo hong cau mau do-cam-vang nho kenh Hue (95 <= H <= 168) va kenh b trong LAB (xanh duong thap)
      - Ket hop kenh S (HSV) va (255 - b) (LAB) thanh ban do do dac trung nhan tim (purple_map)
      - Otsu Thresholding + Morphology (Open -> Close) + Watershed
    """
    hsv = cv2.cvtColor(img_enhanced_bgr, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)

    lab = cv2.cvtColor(img_enhanced_bgr, cv2.COLOR_BGR2LAB)
    _, a_ch, b_ch = cv2.split(lab)

    # 1. Mat na loai bo 4 goc tam giac den va mep vien xoay (erode 7px vao trong)
    valid_region = (v_ch > 35).astype(np.uint8) * 255
    border_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    valid_region = cv2.erode(valid_region, border_kernel, iterations=1)

    # 2. Ban do nhan mau tim-xanh: ket hop do bao hoa S cao + sac xanh duong (b < 128)
    #    Hong cau co b > 128 (nghieng vang/do) nen bi triet tieu hoan toan!
    blue_excess = np.clip(128.0 - b_ch.astype(np.float32), 0, 128) * 2.0
    purple_hue_mask = ((h_ch >= 95) & (h_ch <= 168)).astype(np.float32)

    purple_map = (0.55 * s_ch.astype(np.float32) + 0.45 * blue_excess) * purple_hue_mask
    purple_map = np.clip(purple_map, 0, 255).astype(np.uint8)
    purple_map = cv2.bitwise_and(purple_map, purple_map, mask=valid_region)
    purple_blur = cv2.GaussianBlur(purple_map, (5, 5), 0)

    # 3. Phan nguong tu dong Otsu tren ban do nhan tim
    otsu_val, binary_otsu = cv2.threshold(purple_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Dam bao nguong toi thieu de khong bi cat nen khi anh mo
    if otsu_val < 30:
        _, binary_otsu = cv2.threshold(purple_blur, 30, 255, cv2.THRESH_BINARY)

    # 4. Combo Hinh thai hoc chuan: Opening (xoa bui nen) -> Closing (va lo den trong nhan)
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    mask_open = cv2.morphologyEx(binary_otsu, cv2.MORPH_OPEN, kernel_open, iterations=1)
    mask_clean = cv2.morphologyEx(mask_open, cv2.MORPH_CLOSE, kernel_close, iterations=2)

    # 5. Watershed tach cac vung dinh nhau
    sure_bg = cv2.dilate(mask_clean, kernel_open, iterations=3)
    dist = cv2.distanceTransform(mask_clean, cv2.DIST_L2, 5)
    if dist.max() > 0:
        _, sure_fg = cv2.threshold(dist, 0.45 * dist.max(), 255, 0)
        sure_fg = np.uint8(sure_fg)
    else:
        sure_fg = np.zeros_like(mask_clean)

    unknown = cv2.subtract(sure_bg, sure_fg)
    num_labels, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(img_enhanced_bgr.copy(), markers)

    return {
        "s_channel": purple_map,
        "otsu_thresh": float(otsu_val),
        "binary_otsu": binary_otsu,
        "mask_clean": mask_clean,
        "dist_transform": dist,
        "markers": markers,
    }


def extract_roi_and_contours(img_enhanced_bgr: np.ndarray, mask_clean: np.ndarray, pad_ratio: float = 0.45):
    """
    Tim contours nhan bach cau, loc nhieu nho, dem so vung nhan,
    va cat vung ROI (mo rong them pad_ratio de lay tron ca bao tuong quanh nhan).
    """
    h, w = img_enhanced_bgr.shape[:2]
    contours, _ = cv2.findContours(mask_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Loc cac contour du lon de la nhan bach cau (tranh tieu cau/bui nho)
    valid_contours = [c for c in contours if cv2.contourArea(c) >= 180]

    overlay = img_enhanced_bgr.copy()
    cv2.drawContours(overlay, valid_contours, -1, (0, 255, 0), 2)

    if valid_contours:
        # Lay hop nhat bounding box cua cac thuy nhan (vi Neutrophil co the tach 2-3 thuy gan nhau)
        # Uu tien cum nhan lon nhat
        largest = max(valid_contours, key=cv2.contourArea)
        x, y, bw, bh = cv2.boundingRect(largest)
        cx, cy = x + bw / 2.0, y + bh / 2.0

        # Gom cac thuy nhan nam gan nhan chinh (trong ban kinh 75px)
        near_pts = [largest]
        for c in valid_contours:
            if c is largest:
                continue
            x2, y2, bw2, bh2 = cv2.boundingRect(c)
            cx2, cy2 = x2 + bw2 / 2.0, y2 + bh2 / 2.0
            if np.hypot(cx - cx2, cy - cy2) <= 75:
                near_pts.append(c)

        all_pts = np.vstack(near_pts)
        x, y, bw, bh = cv2.boundingRect(all_pts)
        side = int(max(bw, bh) * (1.0 + 2 * pad_ratio))
        side = max(side, 80)

        center_x, center_y = x + bw // 2, y + bh // 2
        x1 = max(0, center_x - side // 2)
        y1 = max(0, center_y - side // 2)
        x2 = min(w, x1 + side)
        y2 = min(h, y1 + side)
        x1 = max(0, x2 - side)
        y1 = max(0, y2 - side)

        roi_bgr = img_enhanced_bgr[y1:y2, x1:x2]
        roi_mask = mask_clean[y1:y2, x1:x2]
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 0, 255), 2)
        bbox = (x1, y1, x2, y2)
        main_contour = largest
    else:
        # Fallback: lay vung trung tam neu anh khong tach duoc nhan ro
        side = min(h, w)
        x1 = (w - side) // 2
        y1 = (h - side) // 2
        roi_bgr = img_enhanced_bgr[y1:y1 + side, x1:x1 + side]
        roi_mask = mask_clean[y1:y1 + side, x1:x1 + side]
        bbox = (x1, y1, x1 + side, y1 + side)
        main_contour = None

    return {
        "valid_contours": valid_contours,
        "main_contour": main_contour,
        "nucleus_lobes_count": len(valid_contours),
        "bbox": bbox,
        "roi_bgr": roi_bgr,
        "roi_mask": roi_mask,
        "overlay_bgr": overlay,
    }


def extract_classical_features(img_bgr: np.ndarray, use_clahe: bool = True) -> np.ndarray:
    """
    Trich xuat vector dac trung co dien cho Mo hinh Baseline (SVM / Random Forest):
      1. Shape Features (5): Area, Perimeter, Circularity, Solidity, Num_Lobes
      2. Color Stats (12)  : Mean & Std cua 3 kenh HSV + 3 kenh LAB tren vung ROI
      3. GLCM Texture (5)  : Contrast, Dissimilarity, Homogeneity, Energy, Correlation
      4. HOG Features (324): Huong gradient tren ROI resize 64x64
    Tong cong: 346 dac trung so / anh.
    """
    denoised = denoise_image(img_bgr, method="bilateral")
    enhanced = apply_clahe_lab(denoised) if use_clahe else denoised
    seg = segment_wbc_nucleus(enhanced)
    roi_info = extract_roi_and_contours(enhanced, seg["mask_clean"])

    # 1. Shape features (5)
    cnt = roi_info["main_contour"]
    if cnt is not None:
        area = float(cv2.contourArea(cnt))
        perimeter = float(cv2.arcLength(cnt, True))
        circularity = (4.0 * np.pi * area) / (perimeter ** 2 + 1e-6)
        hull_area = float(cv2.contourArea(cv2.convexHull(cnt)))
        solidity = area / (hull_area + 1e-6)
    else:
        area, perimeter, circularity, solidity = 0.0, 0.0, 0.0, 0.0
    shape_feats = np.array([area, perimeter, circularity, solidity, float(roi_info["nucleus_lobes_count"])], dtype=np.float32)

    # 2. Color statistics tren ROI (12)
    roi_resized = cv2.resize(roi_info["roi_bgr"], (64, 64), interpolation=cv2.INTER_AREA)
    roi_hsv = cv2.cvtColor(roi_resized, cv2.COLOR_BGR2HSV)
    roi_lab = cv2.cvtColor(roi_resized, cv2.COLOR_BGR2LAB)
    color_feats = np.concatenate([
        roi_hsv.mean(axis=(0, 1)),
        roi_hsv.std(axis=(0, 1)),
        roi_lab.mean(axis=(0, 1)),
        roi_lab.std(axis=(0, 1)),
    ]).astype(np.float32)

    # 3. GLCM Texture features (5)
    roi_gray = cv2.cvtColor(roi_resized, cv2.COLOR_BGR2GRAY)
    # Luong tu hoa ve 32 muc xam de tinh GLCM nhanh va on dinh
    roi_q = (roi_gray // 8).astype(np.uint8)
    glcm = graycomatrix(roi_q, distances=[1, 2], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=32, symmetric=True, normed=True)
    glcm_feats = np.array([
        graycoprops(glcm, "contrast").mean(),
        graycoprops(glcm, "dissimilarity").mean(),
        graycoprops(glcm, "homogeneity").mean(),
        graycoprops(glcm, "energy").mean(),
        graycoprops(glcm, "correlation").mean(),
    ], dtype=np.float32)

    # 4. HOG features (324)
    hog_feats = hog(
        roi_gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)

    return np.concatenate([shape_feats, color_feats, glcm_feats, hog_feats])


def extract_fixed_scale_roi(img_bgr: np.ndarray, crop_size: int = 224, clip_limit: float = 1.5) -> np.ndarray:
    """
    Cải tiến Centered Context Crop (224x224) + Light CLAHE (clip=1.5):
      - Nhánh tìm tâm: Bilateral + Hybrid HSV+LAB + Otsu + Morphology + Gom thùy nhân Neutrophil (<=75px).
      - Nhánh ảnh màu CNN: KHÔNG chạy Bilateral trên ảnh màu đầu ra để bảo toàn vi hạt bào tương 2-3px,
        cắt ô vuông 224x224 khớp 1:1 đầu vào ResNet50/MobileNetV2 (không phóng to gây mờ, giữ trọn Hồng cầu tham chiếu).
    """
    denoised = denoise_image(img_bgr, method="bilateral")
    enh_seg = apply_clahe_lab(denoised, clip_limit=2.0)
    seg = segment_wbc_nucleus(enh_seg)
    h, w = img_bgr.shape[:2]
    contours, _ = cv2.findContours(seg["mask_clean"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_cnts = [c for c in contours if cv2.contourArea(c) >= 180]
    if valid_cnts:
        largest = max(valid_cnts, key=cv2.contourArea)
        x, y, bw, bh = cv2.boundingRect(largest)
        cx0, cy0 = x + bw / 2.0, y + bh / 2.0
        near_cnts = [largest]
        for c in valid_cnts:
            if c is largest:
                continue
            x2, y2, bw2, bh2 = cv2.boundingRect(c)
            if np.hypot(cx0 - (x2 + bw2 / 2.0), cy0 - (y2 + bh2 / 2.0)) <= 75:
                near_cnts.append(c)
        x, y, bw, bh = cv2.boundingRect(np.vstack(near_cnts))
        cx, cy = x + bw // 2, y + bh // 2
    else:
        cx, cy = w // 2, h // 2

    # Ảnh màu đầu ra cho CNN: chỉ Light CLAHE trực tiếp từ ảnh gốc (KHÔNG Bilateral)
    enhanced_cnn = apply_clahe_lab(img_bgr, clip_limit=clip_limit)
    crop_s = min(crop_size, h, w)
    half = crop_s // 2
    x1 = max(0, min(w - crop_s, cx - half))
    y1 = max(0, min(h - crop_s, cy - half))
    return enhanced_cnn[y1:y1 + crop_s, x1:x1 + crop_s]


def run_full_pipeline_for_demo(img_bgr: np.ndarray):
    """Chay full pipeline va tra ve toan bo anh trung gian (cho Bao cao & Streamlit App)."""
    denoised = denoise_image(img_bgr, method="bilateral")
    enhanced = apply_clahe_lab(denoised)
    seg = segment_wbc_nucleus(enhanced)
    roi_info = extract_roi_and_contours(enhanced, seg["mask_clean"])

    watershed_vis = enhanced.copy()
    watershed_vis[seg["markers"] == -1] = [0, 0, 255]  # Duong de Watershed mau do

    return {
        "original_bgr": img_bgr,
        "denoised_bgr": denoised,
        "clahe_bgr": enhanced,
        "s_channel": seg["s_channel"],
        "otsu_thresh": seg["otsu_thresh"],
        "binary_otsu": seg["binary_otsu"],
        "mask_clean": seg["mask_clean"],
        "watershed_bgr": watershed_vis,
        "overlay_bgr": roi_info["overlay_bgr"],
        "roi_bgr": roi_info["roi_bgr"],
        "nucleus_lobes_count": roi_info["nucleus_lobes_count"],
        "bbox": roi_info["bbox"],
    }


def generate_report_figures():
    """Tao 2 hinh minh hoa 300 DPI cho Chuong 4 Bao cao."""
    project_root = Path(__file__).resolve().parent.parent
    df_train = pd.read_csv(project_root / "data" / "processed" / "train.csv")
    fig_dir = project_root / "outputs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    classes = ["EOSINOPHIL", "LYMPHOCYTE", "MONOCYTE", "NEUTROPHIL"]

    # --- HINH 1: So sanh cac bo loc khu nhieu & CLAHE (Muc 1.2 Barem) ---
    sample_path = df_train[df_train["label"] == "EOSINOPHIL"]["filepath"].iloc[0]
    img_bgr = cv2.imread(sample_path)
    img_gauss = denoise_image(img_bgr, "gaussian")
    img_med = denoise_image(img_bgr, "median")
    img_bilat = denoise_image(img_bgr, "bilateral")
    img_clahe = apply_clahe_lab(img_bilat)

    fig, axes = plt.subplots(1, 5, figsize=(17, 3.8))
    fig.suptitle("So sánh các kỹ thuật Tiền xử lý (Khử nhiễu & Cân bằng tương phản cục bộ CLAHE trên kênh L)", fontsize=13, fontweight="bold")
    comp_items = [
        (img_bgr, "1. Ảnh gốc"),
        (img_gauss, "2. Gaussian Blur (5x5)"),
        (img_med, "3. Median Filter (5x5)"),
        (img_bilat, "4. Bilateral Filter\n(Giữ sắc biên)"),
        (img_clahe, "5. Bilateral + CLAHE\n(Kênh L - Đề xuất)"),
    ]
    for ax, (im, title) in zip(axes, comp_items):
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(fig_dir / "preprocessing_filter_comparison.png", dpi=300)
    plt.close()

    # --- HINH 2: Truc quan hoa toan bo 6 buoc Pipeline tren 4 dong Bach cau that ---
    fig, axes = plt.subplots(4, 6, figsize=(18, 11.5))
    fig.suptitle("Minh họa từng bước Pipeline Xử lý ảnh truyền thống trên 4 dòng Bạch cầu thật", fontsize=14.5, fontweight="bold")
    col_titles = [
        "1. Ảnh gốc (RGB)",
        "2. Tiền xử lý\n(Bilateral + CLAHE)",
        "3. Bản đồ Nhân tím\n(Hybrid HSV + LAB)",
        "4. Otsu + Morphology\n(Open → Close)",
        "5. Watershed + Contour\n& Khung ROI",
        "6. Vùng ROI cắt gọn\n(Đầu vào AI)",
    ]

    for row_idx, cls in enumerate(classes):
        fpath = df_train[df_train["label"] == cls]["filepath"].iloc[1]
        im_bgr = cv2.imread(fpath)
        res = run_full_pipeline_for_demo(im_bgr)
        feats = extract_classical_features(im_bgr)

        row_imgs = [
            (cv2.cvtColor(res["original_bgr"], cv2.COLOR_BGR2RGB), None),
            (cv2.cvtColor(res["clahe_bgr"], cv2.COLOR_BGR2RGB), None),
            (res["s_channel"], "gray"),
            (res["mask_clean"], "gray"),
            (cv2.cvtColor(res["overlay_bgr"], cv2.COLOR_BGR2RGB), None),
            (cv2.cvtColor(res["roi_bgr"], cv2.COLOR_BGR2RGB), None),
        ]

        for col_idx, (im, cmap) in enumerate(row_imgs):
            ax = axes[row_idx, col_idx]
            ax.imshow(im, cmap=cmap)
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=10.5, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(cls, fontsize=11, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

        print(
            f"[{cls:10s}] Otsu T*={res['otsu_thresh']:5.1f} | "
            f"Area={feats[0]:7.1f} | Circ={feats[2]:.3f} | Solid={feats[3]:.3f} | "
            f"Lobes={int(feats[4])} | FeatureVec={feats.shape[0]} chieu"
        )

    plt.tight_layout()
    plt.savefig(fig_dir / "pipeline_steps_4_classes.png", dpi=300)
    plt.close()
    print(f"\nDa luu 2 hinh minh hoa Pipeline tai: {fig_dir}")


if __name__ == "__main__":
    generate_report_figures()
