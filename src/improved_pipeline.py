"""
Mục 1.4: Module Đề xuất & Triển khai Cải tiến Pipeline Xử lý ảnh số (Improved DIP Pipeline v2)
Dự án: Phân loại 4 dòng Bạch cầu (WBC Classification)

Các cải tiến chuyên sâu so với phương pháp gốc (src/image_pipeline.py):
  1. Khử viền đen tam giác do xoay ảnh (Border-Artifact Detection & Plasma Percentile-75 Fill):
     Chỉ xóa các thành phần liên thông tối (V <= 25) tiếp giáp biên ngoài ảnh, bảo toàn 100% nhân tối ở giữa,
     loại bỏ hoàn toàn biên giả độ tương phản cao trước khi qua Bilateral Filter và CLAHE (clipLimit=2.0).
  2. Phân đoạn Song vùng Nhân – Vành Bào tương Nội vi Lọc Huyết tương (Dual-Zone Segmentation):
     - Lọc nhiễu tiểu cầu bằng điều kiện kép (khoảng cách <= 55 px VÀ diện tích >= 12% thùy chính).
     - Xây dựng Vành Bào tương Nội vi (bán kính 2..11 px) kết hợp lọc nền huyết tương (loại vùng S < 18 & L* > 218),
       giảm thiểu hiện tượng hồng cầu lân cận tràn vào làm nhiễu màu bào tương.
  3. Cắt ROI Cố định Tỉ lệ (Fixed-Scale Centered ROI 160x160 với BORDER_REFLECT_101):
     Bảo toàn tuyệt đối tỉ lệ kích thước vật lý giữa bạch cầu và hồng cầu xung quanh (~7-8 um).
  4. Bộ đặc trưng Hình thái – Huyết học – Kết cấu Độ phân giải cao (418 chiều):
     - Nhóm 1 [0:21]   (21 chiều): 14 đặc trưng hình thái & độ lõm (Concavity) + 7 bất biến Log-Hu Moments.
     - Nhóm 2 [21:61]  (40 chiều): Màu sắc & độ thô chất nhiễm sắc Nhân (15) + Màu & độ hạt Vành Bào tương Nội vi (20)
                                   + 5 chỉ số Huyết học chuyên biệt (Hạt ái toan Eosinophil, Bào tương xám-lam Monocyte, Delta LAB).
     - Nhóm 3 [61:94]  (33 chiều): Kết cấu trên ROI độ phân giải cao 128x128 (5 GLCM + 28 Uniform LBP đa bán kính R=1, R=2)
                                   giữ nguyên cấu trúc hạt vi thể thay vì hạ mẫu sớm xuống 64x64.
     - Nhóm 4 [94:418] (324 chiều): Gradient định hướng HOG trên Fixed-Scale ROI 64x64 sạch viền.
"""

from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern
from skimage.metrics import peak_signal_noise_ratio as psnr_metric
from skimage.metrics import structural_similarity as ssim_metric

WBC_CLASSES = ["EOSINOPHIL", "LYMPHOCYTE", "MONOCYTE", "NEUTROPHIL"]

FEATURE_GROUPS = {
    "Morphology_Hu (21)": (0, 21),
    "DualZone_Color_Hema (40)": (21, 61),
    "HighRes_GLCM_LBP (33)": (61, 94),
    "FixedScale_HOG (324)": (94, 418),
}


def imread_unicode(path: str) -> np.ndarray:
    """Đọc ảnh an toàn với đường dẫn chứa ký tự Unicode/tiếng Việt trên Windows, Linux và macOS."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Khong the doc anh tai: {path}")
    return img


def resolve_split_dataframe(project_root: Path, split_csv: str) -> pd.DataFrame:
    """
    Đọc file CSV chia tập chuẩn (train.csv hoặc multisource_train.csv).
    Ưu tiên dùng trực tiếp `filepath` nếu tệp tồn tại trên máy hiện tại (hỗ trợ đa nguồn & Colab);
    nếu không tồn tại thì tự động ánh xạ về `data/raw/blood-cells/<original_split>/<label>/<fname>`.
    """
    csv_path = project_root / "data" / "processed" / split_csv
    df = pd.read_csv(csv_path)
    raw_root = project_root / "data" / "raw" / "blood-cells"

    resolved_paths = []
    for _, row in df.iterrows():
        orig = str(row["filepath"])
        if Path(orig).exists():
            resolved_paths.append(orig)
            continue
        norm_orig = orig.replace("\\", "/")
        fname = norm_orig.split("/")[-1]
        split_name = str(row["original_split"])
        label = str(row["label"])
        resolved_paths.append(str(raw_root / split_name / label / fname))

    out = df.copy()
    out["local_filepath"] = resolved_paths
    return out


def collect_test_simple_dataframe(project_root: Path) -> pd.DataFrame:
    """Thu thập tập TEST_SIMPLE (71 ảnh gốc không xoay viền của Kaggle) để kiểm chứng độc lập."""
    simple_root = project_root / "data" / "raw" / "blood-cells" / "TEST_SIMPLE"
    rows = []
    if simple_root.exists():
        for cls in WBC_CLASSES:
            cls_dir = simple_root / cls
            if not cls_dir.exists():
                continue
            for p in sorted(cls_dir.glob("*.*")):
                if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    rows.append({
                        "filepath": str(p),
                        "local_filepath": str(p),
                        "label": cls,
                        "original_split": "TEST_SIMPLE",
                    })
    return pd.DataFrame(rows)


def detect_black_rotation_border(
    img_bgr: np.ndarray,
    v_thresh: int = 55,
    v_fringe: int = 135,
) -> np.ndarray:
    """
    Phát hiện chính xác vùng viền đen / tối góc do xoay ảnh hoặc tối góc kính hiển vi
    bằng thuật toán 2 ngưỡng trễ (chỉ lấy các thành phần tối tiếp giáp biên ngoài,
    tuyệt đối không xóa nhầm nhân tối ở giữa ảnh).
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    h, w = v_ch.shape

    purple_nuc = (h_ch >= 95) & (h_ch <= 168) & (s_ch >= 85) & (v_ch >= 40)
    dark = ((v_ch <= v_thresh) & (~purple_nuc)).astype(np.uint8)

    num_labels, labels = cv2.connectedComponents(dark, connectivity=8)
    seed_mask = np.zeros((h, w), dtype=np.uint8)

    if num_labels > 1:
        m = min(2, h - 1, w - 1)
        border_ids = set(
            np.concatenate([
                labels[:m, :].ravel(),
                labels[h - m:, :].ravel(),
                labels[:, :m].ravel(),
                labels[:, w - m:].ravel(),
            ])
        )
        border_ids.discard(0)
        for bid in border_ids:
            comp = labels == bid
            if np.count_nonzero(comp) >= 12:
                seed_mask[comp] = 255

    border_mask = np.zeros((h, w), dtype=np.uint8)
    if np.any(seed_mask > 0):
        band_size = max(19, int(round(min(h, w) * 0.08)) | 1)
        band = cv2.dilate(
            seed_mask,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (band_size, band_size)),
            iterations=1,
        )
        non_purple_fringe = (v_ch <= v_fringe) & (~((h_ch >= 95) & (h_ch <= 168) & (s_ch >= 65)))
        grown = np.where((seed_mask > 0) | ((band > 0) & non_purple_fringe), 255, 0).astype(np.uint8)

        _, lbl2 = cv2.connectedComponents(grown, connectivity=8)
        seed_lbls = set(lbl2[seed_mask > 0].ravel())
        seed_lbls.discard(0)
        for bid in seed_lbls:
            border_mask[lbl2 == bid] = 255

        k_morph = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        border_mask = cv2.morphologyEx(border_mask, cv2.MORPH_CLOSE, k_morph)
        border_mask = cv2.dilate(border_mask, k_morph, iterations=1)

    return border_mask


def clean_rotation_borders(img_bgr: np.ndarray, v_thresh: int = 55, v_fringe: int = 135):
    """Thay thế vùng viền đen xoay bằng màu nền huyết tương (phân vị thứ 75 trên vùng hợp lệ)."""
    border_mask = detect_black_rotation_border(img_bgr, v_thresh=v_thresh, v_fringe=v_fringe)
    valid_mask = cv2.bitwise_not(border_mask)

    cleaned = img_bgr.copy()
    if np.any(border_mask > 0) and np.any(valid_mask > 0):
        valid_pixels = img_bgr[valid_mask > 0]
        bg_color = np.percentile(valid_pixels, 75, axis=0).astype(np.uint8)
        cleaned[border_mask > 0] = bg_color

    return cleaned, border_mask


def preprocess_improved(
    img_bgr: np.ndarray,
    clip_limit: float = 2.0,
    standardize_domain: bool = False,
    ref_stats: dict | None = None,
):
    """
    Chuỗi Tiền xử lý Cải tiến Mục 1.4 (đúng thứ tự vật lý):
      0. (Tùy chọn đa nguồn) Chuẩn hóa tỉ lệ không gian (short_side=240) + Reinhard Stain Normalization
      1. Khử viền đen xoay (tránh biên giả khi lọc và cân bằng lược đồ xám cục bộ)
      2. Lọc song phương Bilateral Filter (d=7, sigmaColor=50, sigmaSpace=50)
      3. Cân bằng tương phản cục bộ CLAHE trên riêng kênh L* (CIE-Lab, clipLimit=2.0, tile=8x8)
    """
    work_img = img_bgr
    if standardize_domain:
        from src.adaptive_preprocessing import standardize_resolution, reinhard_color_normalize
        work_img = standardize_resolution(img_bgr, short_side=240)

    cleaned, border_mask = clean_rotation_borders(work_img)
    if standardize_domain:
        valid_mask = cv2.bitwise_not(border_mask)
        cleaned = reinhard_color_normalize(cleaned, ref_stats=ref_stats, valid_mask=valid_mask, strength=0.85)

    denoised = cv2.bilateralFilter(cleaned, d=7, sigmaColor=50, sigmaSpace=50)
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    l_enh = clahe.apply(l_ch)
    enhanced = cv2.cvtColor(cv2.merge((l_enh, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    return enhanced, cleaned, border_mask


def compute_enhancement_metrics(orig_bgr: np.ndarray, proc_bgr: np.ndarray, valid_mask: np.ndarray = None) -> dict:
    """
    Tính bộ độ đo chất lượng ảnh chuẩn Xử lý ảnh số trên VÙNG TIÊU BẢN HỢP LỆ (valid_mask > 0):
      - Masked PSNR (dB) & Masked SSIM: phản ánh trung thực độ bảo toàn cấu trúc sinh học,
        không bị nhiễu giả bởi vùng góc đen xoay đã chủ động khử bỏ.
      - Full-frame PSNR (dB): giữ lại để đối chiếu toàn khung.
      - Shannon Entropy (bits) & RMS Contrast trên vùng tiêu bản hợp lệ.
    """
    orig_gray = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY)
    proc_gray = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2GRAY)

    psnr_full = float(psnr_metric(orig_gray, proc_gray, data_range=255))
    ssim_full, ssim_map = ssim_metric(orig_gray, proc_gray, data_range=255, full=True)

    if valid_mask is not None and np.any(valid_mask > 0):
        # Co nhẹ 3px trên valid_mask để cửa sổ SSIM 7x7 không chạm biên khử góc
        eroded_valid = cv2.erode(
            valid_mask,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
            iterations=1,
        )
        m_bool = (eroded_valid > 0) if np.any(eroded_valid > 0) else (valid_mask > 0)
        diff = orig_gray[m_bool].astype(np.float64) - proc_gray[m_bool].astype(np.float64)
        mse_valid = float(np.mean(diff ** 2))
        psnr_valid = 99.0 if mse_valid < 1e-10 else float(10.0 * np.log10((255.0 ** 2) / mse_valid))
        ssim_valid = float(np.mean(ssim_map[m_bool]))
    else:
        m_bool = np.ones_like(orig_gray, dtype=bool)
        psnr_valid = psnr_full
        ssim_valid = float(ssim_full)

    def _entropy_and_rms(gray_img):
        vals = gray_img[m_bool]
        hist, _ = np.histogram(vals, bins=256, range=(0, 256))
        prob = hist[hist > 0] / float(vals.size)
        ent = float(-np.sum(prob * np.log2(prob)))
        rms = float(np.std(vals.astype(np.float32)))
        return ent, rms

    ent_orig, rms_orig = _entropy_and_rms(orig_gray)
    ent_proc, rms_proc = _entropy_and_rms(proc_gray)

    return {
        "psnr_valid_db": psnr_valid,
        "psnr_full_db": psnr_full,
        "ssim_valid": ssim_valid,
        "ssim_full": float(ssim_full),
        "entropy_orig": ent_orig,
        "entropy_proc": ent_proc,
        "entropy_gain": ent_proc - ent_orig,
        "rms_contrast_orig": rms_orig,
        "rms_contrast_proc": rms_proc,
        "rms_contrast_gain": rms_proc - rms_orig,
    }


def segment_wbc_dual_zone(img_enhanced_bgr: np.ndarray, border_mask: np.ndarray = None):
    """
    Phân đoạn Song vùng Nhân – Bào tương Nội vi (Dual-Zone Segmentation v2):
      - Bản đồ nhân tím lai ghép HSV + LAB trên vùng tiêu bản hợp lệ.
      - Phân ngưỡng tự động Otsu (sàn 30) + Opening (5x5) -> Closing (11x11, 2 vòng).
      - Lọc tiểu cầu bằng ngưỡng kép: khoảng cách <= 55 px VÀ diện tích >= 12% thùy lớn nhất.
      - Tạo 2 mặt nạ bào tương:
          * cytoplasm_inner (bán kính 2..11 px, đã lọc nền huyết tương trắng): dùng để đo màu & hạt bào tương
            mà không bị hồng cầu ở xa tràn vào.
          * cytoplasm_ring (bán kính 2..18 px): bao phủ toàn bộ ranh giới tế bào để định vị hộp giới hạn WBC.
    """
    h, w = img_enhanced_bgr.shape[:2]
    hsv = cv2.cvtColor(img_enhanced_bgr, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    lab = cv2.cvtColor(img_enhanced_bgr, cv2.COLOR_BGR2LAB)
    l_ch, _, b_ch = cv2.split(lab)

    if border_mask is not None:
        valid_region = cv2.bitwise_not(border_mask)
    else:
        valid_region = (v_ch > 35).astype(np.uint8) * 255
        valid_region = cv2.erode(
            valid_region,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
            iterations=1,
        )

    blue_excess = np.clip(128.0 - b_ch.astype(np.float32), 0, 128) * 2.0
    purple_hue = ((h_ch >= 95) & (h_ch <= 168)).astype(np.float32)
    purple_map = np.clip(
        (0.55 * s_ch.astype(np.float32) + 0.45 * blue_excess) * purple_hue,
        0,
        255,
    ).astype(np.uint8)
    purple_map = cv2.bitwise_and(purple_map, purple_map, mask=valid_region)
    purple_blur = cv2.GaussianBlur(purple_map, (5, 5), 0)

    otsu_val, binary_otsu = cv2.threshold(
        purple_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    if otsu_val < 30:
        _, binary_otsu = cv2.threshold(purple_blur, 30, 255, cv2.THRESH_BINARY)

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    mask_open = cv2.morphologyEx(binary_otsu, cv2.MORPH_OPEN, k_open, iterations=1)
    mask_clean = cv2.morphologyEx(mask_open, cv2.MORPH_CLOSE, k_close, iterations=2)

    contours, _ = cv2.findContours(mask_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_cnts = [c for c in contours if cv2.contourArea(c) >= 180]

    nucleus_mask = np.zeros((h, w), dtype=np.uint8)
    cluster_cnts = []
    main_contour = None

    if valid_cnts:
        largest = max(valid_cnts, key=cv2.contourArea)
        main_contour = largest
        largest_area = cv2.contourArea(largest)
        x, y, bw, bh = cv2.boundingRect(largest)
        cx_main, cy_main = x + bw / 2.0, y + bh / 2.0

        cluster_cnts = [largest]
        for c in valid_cnts:
            if c is largest:
                continue
            c_area = cv2.contourArea(c)
            x2, y2, bw2, bh2 = cv2.boundingRect(c)
            cx2, cy2 = x2 + bw2 / 2.0, y2 + bh2 / 2.0
            if np.hypot(cx_main - cx2, cy_main - cy2) <= 55.0 and c_area >= 0.12 * largest_area:
                cluster_cnts.append(c)

        cv2.drawContours(nucleus_mask, cluster_cnts, -1, 255, thickness=cv2.FILLED)

    watershed_lobes = 0
    if np.any(nucleus_mask > 0):
        dist = cv2.distanceTransform(nucleus_mask, cv2.DIST_L2, 5)
        dist_smooth = cv2.GaussianBlur(dist, (5, 5), 0)
        if dist_smooth.max() > 0:
            _, sure_fg = cv2.threshold(dist_smooth, 0.48 * dist_smooth.max(), 255, 0)
            sure_fg = np.uint8(sure_fg)
            n_comp, _ = cv2.connectedComponents(sure_fg)
            watershed_lobes = max(1, n_comp - 1)

    if np.any(nucleus_mask > 0):
        k_outer_18 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (37, 37))  # r ~ 18px (toàn tế bào)
        k_inner_11 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))  # r ~ 11px (bào tương nội vi)
        k_margin_2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))    # r ~ 2px  (đệm màng nhân)

        dil_18 = cv2.dilate(nucleus_mask, k_outer_18, iterations=1)
        dil_11 = cv2.dilate(nucleus_mask, k_inner_11, iterations=1)
        dil_02 = cv2.dilate(nucleus_mask, k_margin_2, iterations=1)

        cytoplasm_ring = cv2.bitwise_and(cv2.subtract(dil_18, dil_02), valid_region)
        raw_inner = cv2.bitwise_and(cv2.subtract(dil_11, dil_02), valid_region)

        # Loại trừ nền huyết tương trắng nhạt (S < 18 và L* > 218) khỏi vành bào tương nội vi
        non_plasma = ((s_ch >= 18) | (l_ch <= 218)).astype(np.uint8) * 255
        cytoplasm_inner = cv2.bitwise_and(raw_inner, non_plasma)
        if np.count_nonzero(cytoplasm_inner) < 30:
            cytoplasm_inner = raw_inner
    else:
        cytoplasm_ring = np.zeros((h, w), dtype=np.uint8)
        cytoplasm_inner = np.zeros((h, w), dtype=np.uint8)

    if np.any(nucleus_mask > 0):
        m = cv2.moments(nucleus_mask)
        if m["m00"] > 0:
            cx, cy = int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"])
        else:
            cx, cy = w // 2, h // 2
    else:
        cx, cy = w // 2, h // 2

    return {
        "purple_map": purple_map,
        "otsu_thresh": float(otsu_val),
        "mask_clean": mask_clean,
        "nucleus_mask": nucleus_mask,
        "cytoplasm_ring": cytoplasm_ring,
        "cytoplasm_inner": cytoplasm_inner,
        "cluster_contours": cluster_cnts,
        "main_contour": main_contour,
        "contour_lobes": len(cluster_cnts),
        "watershed_lobes": watershed_lobes,
        "centroid": (cx, cy),
    }


def extract_fixed_scale_roi_v2(
    img_enhanced_bgr: np.ndarray,
    centroid: tuple[int, int],
    crop_size: int = 160,
):
    """Cắt ROI Cố định Tỉ lệ (160x160) dùng BORDER_REFLECT_101 bảo toàn 100% tỉ lệ kích thước vật lý."""
    h, w = img_enhanced_bgr.shape[:2]
    cx, cy = centroid
    half = crop_size // 2

    pad_left = max(0, half - cx)
    pad_top = max(0, half - cy)
    pad_right = max(0, (cx + half) - w)
    pad_bottom = max(0, (cy + half) - h)

    if pad_left or pad_top or pad_right or pad_bottom:
        padded = cv2.copyMakeBorder(
            img_enhanced_bgr,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            borderType=cv2.BORDER_REFLECT_101,
        )
        cx_p, cy_p = cx + pad_left, cy + pad_top
    else:
        padded = img_enhanced_bgr
        cx_p, cy_p = cx, cy

    x1, y1 = cx_p - half, cy_p - half
    roi = padded[y1 : y1 + crop_size, x1 : x1 + crop_size]
    bbox_orig = (max(0, cx - half), max(0, cy - half), min(w, cx + half), min(h, cy + half))
    return roi, bbox_orig


def extract_improved_features(img_bgr: np.ndarray) -> np.ndarray:
    """
    Trích xuất vector đặc trưng Cải tiến Mục 1.4 (418 chiều):
      - Nhóm 1 [0:21]   (21): 14 đặc trưng hình thái & độ lõm hạt đậu (Concavity) + 7 Log-Hu Moments.
      - Nhóm 2 [21:61]  (40): Màu & độ thô chất nhiễm sắc Nhân (15) + Màu & độ hạt Vành Bào tương Nội vi (20)
                              + 5 chỉ số Huyết học chuyên biệt (Eosinophil Granule Index, Monocyte Blue-Gray Index, Delta LAB).
      - Nhóm 3 [61:94]  (33): Kết cấu vi thể trên ROI 128x128 (5 GLCM + 28 Uniform LBP R=1, R=2).
      - Nhóm 4 [94:418] (324): HOG định hướng trên Fixed-Scale ROI 64x64.
    """
    enhanced, _, border_mask = preprocess_improved(img_bgr, clip_limit=2.0)
    seg = segment_wbc_dual_zone(enhanced, border_mask=border_mask)
    roi_bgr, _ = extract_fixed_scale_roi_v2(enhanced, seg["centroid"], crop_size=160)

    nuc_mask = seg["nucleus_mask"]
    cyto_inner = seg["cytoplasm_inner"]

    # --- 1. Hình thái học, Độ lõm (Concavity) & 7 Log-Hu Moments (21 chiều) ---
    total_area = float(np.count_nonzero(nuc_mask))
    cnt = seg["main_contour"]
    if cnt is not None and len(cnt) >= 5:
        main_area = float(cv2.contourArea(cnt))
        perimeter = float(cv2.arcLength(cnt, True))
        circularity = (4.0 * np.pi * main_area) / (perimeter ** 2 + 1e-6)
        hull_area = float(cv2.contourArea(cv2.convexHull(cnt)))
        solidity = main_area / (hull_area + 1e-6)
        concavity_area = max(0.0, hull_area - main_area)
        concavity_ratio = concavity_area / (hull_area + 1e-6)
        _, _, bw, bh = cv2.boundingRect(cnt)
        extent = main_area / (float(bw * bh) + 1e-6)
        aspect_ratio = float(min(bw, bh)) / (float(max(bw, bh)) + 1e-6)
        equiv_diam = float(np.sqrt(4.0 * total_area / np.pi))
        try:
            (_, _), (ma, MA), _ = cv2.fitEllipse(cnt)
            eccentricity = float(np.sqrt(max(0.0, 1.0 - (min(ma, MA) / (max(ma, MA) + 1e-6)) ** 2)))
        except cv2.error:
            eccentricity = 0.0
        hu = cv2.HuMoments(cv2.moments(nuc_mask)).ravel()
        hu_log = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)
    else:
        main_area = perimeter = circularity = solidity = concavity_area = concavity_ratio = 0.0
        extent = aspect_ratio = equiv_diam = eccentricity = 0.0
        hu_log = np.zeros(7, dtype=np.float32)

    nc_ratio = total_area / float(160 * 160)
    morph_feats = np.concatenate([
        np.array([
            total_area,
            main_area,
            perimeter,
            circularity,
            solidity,
            concavity_area,
            concavity_ratio,
            extent,
            eccentricity,
            aspect_ratio,
            equiv_diam,
            nc_ratio,
            float(seg["contour_lobes"]),
            float(seg["watershed_lobes"]),
        ], dtype=np.float32),
        hu_log.astype(np.float32),
    ])

    # --- 2. Màu Song vùng, Độ thô Chất nhiễm sắc & Chỉ số Huyết học (40 chiều) ---
    enh_lab = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB).astype(np.float32)
    enh_hsv = cv2.cvtColor(enhanced, cv2.COLOR_BGR2HSV).astype(np.float32)
    enh_gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap_abs = np.abs(cv2.Laplacian(enh_gray, cv2.CV_32F, ksize=3))
    gx = cv2.Sobel(enh_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(enh_gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)

    if np.any(nuc_mask > 0):
        n_idx = nuc_mask > 0
        nuc_lab = enh_lab[n_idx]
        nuc_hsv = enh_hsv[n_idx]
        nuc_lab_mean, nuc_lab_std = nuc_lab.mean(axis=0), nuc_lab.std(axis=0)
        nuc_hsv_mean, nuc_hsv_std = nuc_hsv.mean(axis=0), nuc_hsv.std(axis=0)
        nuc_tex = np.array([
            float(enh_gray[n_idx].std()),
            float(lap_abs[n_idx].std()),
            float(grad_mag[n_idx].mean()),
        ], dtype=np.float32)
    else:
        nuc_lab_mean = nuc_lab_std = nuc_hsv_mean = nuc_hsv_std = np.zeros(3, dtype=np.float32)
        nuc_tex = np.zeros(3, dtype=np.float32)

    if np.any(cyto_inner > 0):
        c_idx = cyto_inner > 0
        cyto_lab = enh_lab[c_idx]
        cyto_hsv = enh_hsv[c_idx]
        cyto_lab_mean = cyto_lab.mean(axis=0)
        cyto_lab_std = cyto_lab.std(axis=0)
        cyto_lab_p85 = np.percentile(cyto_lab, 85, axis=0).astype(np.float32)
        cyto_hsv_mean = cyto_hsv.mean(axis=0)
        cyto_hsv_std = cyto_hsv.std(axis=0)
        cyto_hsv_p85 = np.percentile(cyto_hsv, 85, axis=0).astype(np.float32)
        cyto_tex = np.array([
            float(lap_abs[c_idx].std()),
            float(grad_mag[c_idx].mean()),
        ], dtype=np.float32)
        # Hạt ái toan Eosinophil: sắc đỏ-cam cao (a* > 136) VÀ độ bão hòa S > 35 (loại hồng cầu nhạt)
        eos_granule_ratio = float(np.mean((cyto_lab[:, 1] > 136.0) & (cyto_hsv[:, 1] > 35.0)))
        # Bào tương xám-lam của Monocyte: thiên lam nhẹ (b* < 126) và không đỏ (a* < 134)
        mono_bluegray_ratio = float(np.mean((cyto_lab[:, 2] < 126.0) & (cyto_lab[:, 1] < 134.0)))
    else:
        cyto_lab_mean = cyto_lab_std = cyto_lab_p85 = np.zeros(3, dtype=np.float32)
        cyto_hsv_mean = cyto_hsv_std = cyto_hsv_p85 = np.zeros(3, dtype=np.float32)
        cyto_tex = np.zeros(2, dtype=np.float32)
        eos_granule_ratio = 0.0
        mono_bluegray_ratio = 0.0

    hema_feats = np.array([
        eos_granule_ratio,
        mono_bluegray_ratio,
        cyto_lab_mean[0] - nuc_lab_mean[0],
        cyto_lab_mean[1] - nuc_lab_mean[1],
        cyto_lab_mean[2] - nuc_lab_mean[2],
    ], dtype=np.float32)

    color_hema_feats = np.concatenate([
        nuc_lab_mean, nuc_lab_std, nuc_hsv_mean, nuc_hsv_std, nuc_tex,
        cyto_lab_mean, cyto_lab_std, cyto_lab_p85,
        cyto_hsv_mean, cyto_hsv_std, cyto_hsv_p85, cyto_tex,
        hema_feats,
    ]).astype(np.float32)

    # --- 3. Kết cấu Vi thể trên ROI độ phân giải cao 128x128: GLCM (5) + Uniform LBP (28) = 33 chiều ---
    roi_128_gray = cv2.cvtColor(
        cv2.resize(roi_bgr, (128, 128), interpolation=cv2.INTER_AREA),
        cv2.COLOR_BGR2GRAY,
    )
    roi_q = (roi_128_gray // 8).astype(np.uint8)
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

    lbp1 = local_binary_pattern(roi_128_gray, P=8, R=1, method="uniform")
    hist_lbp1, _ = np.histogram(lbp1.ravel(), bins=np.arange(0, 11), range=(0, 10), density=True)

    lbp2 = local_binary_pattern(roi_128_gray, P=16, R=2, method="uniform")
    hist_lbp2, _ = np.histogram(lbp2.ravel(), bins=np.arange(0, 19), range=(0, 18), density=True)

    texture_feats = np.concatenate([
        glcm_feats,
        hist_lbp1.astype(np.float32),
        hist_lbp2.astype(np.float32),
    ])

    # --- 4. Gradient Định hướng HOG trên Fixed-Scale ROI 64x64 (324 chiều) ---
    roi_64_gray = cv2.resize(roi_128_gray, (64, 64), interpolation=cv2.INTER_AREA)
    hog_feats = hog(
        roi_64_gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)

    return np.concatenate([morph_feats, color_hema_feats, texture_feats, hog_feats])


def generate_section_1_4_figures(project_root: Path):
    """Xuất hình minh họa 300 DPI đối chiếu Pipeline Gốc vs Pipeline Cải tiến Mục 1.4."""
    from src.image_pipeline import run_full_pipeline_for_demo

    df_train = resolve_split_dataframe(project_root, "train.csv")
    fig_dir = project_root / "outputs" / "figures" / "05_improvements"
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(4, 5, figsize=(17, 12))
    fig.suptitle(
        "Mục 1.4 – So sánh trực quan Pipeline Gốc và Pipeline Cải tiến trên 4 dòng Bạch cầu",
        fontsize=14,
        fontweight="bold",
    )
    col_titles = [
        "1. Ảnh gốc (Có viền đen xoay)",
        "2. Tiền xử lý Cải tiến\n(Khử viền + Bilateral + CLAHE)",
        "3. Song vùng Nhân (Xanh)\n& Bào tương Nội vi (Đỏ)",
        "4. ROI Gốc (Adaptive)\n[Méo tỉ lệ / Dính viền]",
        "5. ROI Cải tiến (160×160)\n[Bảo toàn tỉ lệ & Sạch viền]",
    ]

    for row_idx, cls in enumerate(WBC_CLASSES):
        fpath = df_train[df_train["label"] == cls]["local_filepath"].iloc[1]
        img_bgr = imread_unicode(fpath)

        orig_res = run_full_pipeline_for_demo(img_bgr)
        enhanced, _, border_mask = preprocess_improved(img_bgr, clip_limit=2.0)
        seg = segment_wbc_dual_zone(enhanced, border_mask=border_mask)
        roi_fixed, _ = extract_fixed_scale_roi_v2(enhanced, seg["centroid"], crop_size=160)

        dual_vis = enhanced.copy()
        nuc_overlay = np.zeros_like(dual_vis)
        nuc_overlay[seg["nucleus_mask"] > 0] = (0, 220, 0)
        cyto_overlay = np.zeros_like(dual_vis)
        cyto_overlay[seg["cytoplasm_inner"] > 0] = (0, 80, 255)
        dual_vis = cv2.addWeighted(dual_vis, 0.72, nuc_overlay, 0.28, 0)
        dual_vis = cv2.addWeighted(dual_vis, 1.0, cyto_overlay, 0.34, 0)

        row_imgs = [
            cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
            cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB),
            cv2.cvtColor(dual_vis, cv2.COLOR_BGR2RGB),
            cv2.cvtColor(cv2.resize(orig_res["roi_bgr"], (160, 160)), cv2.COLOR_BGR2RGB),
            cv2.cvtColor(roi_fixed, cv2.COLOR_BGR2RGB),
        ]

        for col_idx, im in enumerate(row_imgs):
            ax = axes[row_idx, col_idx]
            ax.imshow(im)
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=10, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(cls, fontsize=11, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

    plt.tight_layout()
    out_path = fig_dir / "improvement_1_4_visual_comparison.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Da xuat hinh minh hoa Muc 1.4 tai: {out_path}")


if __name__ == "__main__":
    import sys
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root))
    generate_section_1_4_figures(root)
