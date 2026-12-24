"""
Mục 1.2 & 1.3 (Nâng cấp Đa nguồn – Adaptive Unified Preprocessing Pipeline):
Một pipeline xử lý ảnh THỐNG NHẤT DUY NHẤT (không hardcode if-else theo tên bộ dataset),
tự động thích nghi với đặc tính quang học, kích thước và màu thuốc nhuộm của từng ảnh đầu vào:

  1. standardize_resolution()     : Quy đổi đồng bộ tỉ lệ không gian (cạnh ngắn = 240 px, giữ nguyên aspect ratio)
                                    giúp kernel hình thái học & bán kính lọc tiểu cầu đồng nhất giữa BCCD (320×240),
                                    PBC (360×363) và Raabin-WBC (575×575).
  2. auto_clean_borders()         : Tự động phát hiện & lấp góc đen tam giác (V <= 25 dính biên) bằng màu nền
                                    huyết tương Percentile_75; ảnh sạch không có góc đen sẽ tự động bỏ qua.
  3. reinhard_color_normalize()   : Chuẩn hóa màu thuốc nhuộm & độ sáng theo Reinhard (2001) trên không gian CIE-Lab,
                                    đưa ảnh từ nhiều bệnh viện / kính hiển vi khác nhau về cùng phân bố màu chuẩn.
  4. extract_adaptive_roi()       : Tách tâm cụm nhân bằng Hybrid HSV+LAB + Otsu + Morphology (lọc tiểu cầu nhiễu),
                                    cắt khung Fixed-Scale 224×224 với BORDER_REFLECT_101 + Light CLAHE (1.5) cho CNN.
"""

from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt


# Thống kê tham chiếu chuẩn CIE-Lab (OpenCV uint8 scale: L in [0,255], a,b in [0,255])
# tương ứng tiêu bản Giemsa/Wright sáng rõ, nền huyết tương sạch, nhân tím đậm, hồng cầu hồng dịu.
# Có thể tính lại chính xác hơn từ tập ảnh mẫu chuẩn bằng hàm compute_lab_reference_stats().
DEFAULT_LAB_REF_STATS = {
    "mean": np.array([196.0, 134.5, 128.0], dtype=np.float32),
    "std": np.array([26.0, 9.5, 9.0], dtype=np.float32),
}


def standardize_resolution(img_bgr: np.ndarray, short_side: int = 240) -> np.ndarray:
    """
    Chuẩn hóa tỉ lệ không gian theo cạnh ngắn (mặc định 240 px, giữ nguyên tỉ lệ khung hình).
    - Ảnh lớn hơn (PBC 360×363, Raabin 575×575): dùng INTER_AREA tránh răng cưa / aliasing.
    - Ảnh nhỏ hơn: dùng INTER_CUBIC giữ mượt biên.
    """
    h, w = img_bgr.shape[:2]
    cur_short = min(h, w)
    if cur_short == short_side:
        return img_bgr.copy()
    scale = short_side / float(cur_short)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(img_bgr, (new_w, new_h), interpolation=interp)


def auto_clean_borders(
    img_bgr: np.ndarray,
    v_thresh: int = 55,
    v_fringe: int = 135,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Tự động phát hiện và lấp đầy góc đen / viền tối mép ảnh (do xoay ảnh hoặc tối góc kính hiển vi)
    bằng thuật toán 2 ngưỡng trễ (Hysteresis Border-Artifact Removal):
      1. Tìm hạt giống tối (V <= v_thresh, mặc định 55) tiếp giáp 2px mép ngoài, loại trừ nhân tím.
      2. Chỉ khi phát hiện hạt giống góc tối thực sự (>= 12 px), mới loang nhẹ vào dải chuyển tiếp
         tối/xanh rêu kế cận (V <= v_fringe trong vùng đệm 19x19 quanh hạt giống) để xóa sạch viền mờ.
      3. Ảnh sạch không có góc tối (PBC, Raabin) sẽ có border_mask = 0 và giữ nguyên 100%.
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
        band = cv2.dilate(
            seed_mask,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)),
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

    valid_mask = cv2.bitwise_not(border_mask)
    cleaned = img_bgr.copy()
    if np.any(border_mask > 0) and np.any(valid_mask > 0):
        bg_color = np.percentile(img_bgr[valid_mask > 0], 75, axis=0).astype(np.uint8)
        cleaned[border_mask > 0] = bg_color

    return cleaned, border_mask


def compute_lab_reference_stats(ref_images_bgr: list[np.ndarray]) -> dict:
    """Tính trung bình (mean) và độ lệch chuẩn (std) chuẩn trên không gian CIE-Lab từ danh sách ảnh mẫu chuẩn."""
    means, stds = [], []
    for img in ref_images_bgr:
        std_img = standardize_resolution(img, short_side=240)
        clean_img, bmask = auto_clean_borders(std_img)
        valid = bmask == 0
        lab = cv2.cvtColor(clean_img, cv2.COLOR_BGR2LAB).astype(np.float32)
        pixels = lab[valid] if np.any(valid) else lab.reshape(-1, 3)
        means.append(pixels.mean(axis=0))
        stds.append(pixels.std(axis=0))
    return {
        "mean": np.mean(means, axis=0).astype(np.float32),
        "std": np.mean(stds, axis=0).astype(np.float32),
    }


def reinhard_color_normalize(
    img_bgr: np.ndarray,
    ref_stats: dict | None = None,
    valid_mask: np.ndarray | None = None,
    strength: float = 0.85,
) -> np.ndarray:
    """
    Chuẩn hóa màu thuốc nhuộm & độ sáng theo Reinhard et al. (2001) trên không gian CIE-Lab:
        c_norm = ((c - mu_src) / (sigma_src + eps)) * sigma_ref + mu_ref
    Pha trộn nhẹ theo hệ số `strength` (mặc định 0.85) để đồng bộ tông màu giữa nhiều bệnh viện
    mà vẫn bảo toàn tương phản hạt đặc hiệu (đặc biệt hạt đỏ-cam của Eosinophil).
    """
    stats = ref_stats if ref_stats is not None else DEFAULT_LAB_REF_STATS
    ref_mean = stats["mean"]
    ref_std = stats["std"]

    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    if valid_mask is not None and np.any(valid_mask > 0):
        pixels = lab[valid_mask > 0]
    else:
        pixels = lab.reshape(-1, 3)

    src_mean = pixels.mean(axis=0)
    src_std = np.maximum(pixels.std(axis=0), 1.0)

    # Giới hạn hệ số khuếch đại độ lệch chuẩn trong [0.5, 2.0] tránh khuếch đại nhiễu trên ảnh phẳng
    scale_ratio = np.clip(ref_std / src_std, 0.5, 2.0)
    lab_norm = (lab - src_mean) * scale_ratio + ref_mean
    lab_blend = strength * lab_norm + (1.0 - strength) * lab
    lab_out = np.clip(lab_blend, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab_out, cv2.COLOR_LAB2BGR)


def locate_wbc_center(img_bgr: np.ndarray, border_mask: np.ndarray | None = None) -> tuple[int, int, np.ndarray]:
    """
    Tìm tâm cụm nhân bạch cầu trên ảnh đã chuẩn hóa kích thước & màu sắc:
      Bilateral -> CLAHE(2.0) -> Hybrid HSV+LAB -> Otsu(min=30) -> Open/Close
      -> Gom cụm các thùy nhân trong bán kính <= 55 px & diện tích >= 12% thùy chính (lọc tiểu cầu).
    """
    h, w = img_bgr.shape[:2]
    valid_mask = cv2.bitwise_not(border_mask) if border_mask is not None else np.full((h, w), 255, dtype=np.uint8)

    denoised = cv2.bilateralFilter(img_bgr, d=7, sigmaColor=50, sigmaSpace=50)
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_enh = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_ch)
    enh = cv2.cvtColor(cv2.merge((l_enh, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    hsv = cv2.cvtColor(enh, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, _ = cv2.split(hsv)
    _, _, b_enh = cv2.split(cv2.cvtColor(enh, cv2.COLOR_BGR2LAB))

    blue_excess = np.clip(128.0 - b_enh.astype(np.float32), 0, 128) * 2.0
    purple_gate = ((h_ch >= 95) & (h_ch <= 168)).astype(np.float32)
    purple_map = np.clip((0.55 * s_ch.astype(np.float32) + 0.45 * blue_excess) * purple_gate, 0, 255).astype(np.uint8)
    purple_map = cv2.bitwise_and(purple_map, purple_map, mask=valid_mask)

    blur = cv2.GaussianBlur(purple_map, (5, 5), 0)
    otsu_val, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if otsu_val < 30:
        _, binary = cv2.threshold(blur, 30, 255, cv2.THRESH_BINARY)

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_cnts = [c for c in contours if cv2.contourArea(c) >= 120]
    if not valid_cnts:
        return w // 2, h // 2, mask

    largest = max(valid_cnts, key=cv2.contourArea)
    max_area = cv2.contourArea(largest)
    lx, ly, lw, lh = cv2.boundingRect(largest)
    lcx, lcy = lx + lw / 2.0, ly + lh / 2.0

    cluster = []
    for c in valid_cnts:
        area = cv2.contourArea(c)
        x, y, cw, ch = cv2.boundingRect(c)
        ccx, ccy = x + cw / 2.0, y + ch / 2.0
        dist = float(np.hypot(ccx - lcx, ccy - lcy))
        if dist <= 55.0 and area >= 0.12 * max_area:
            cluster.append(c)

    if not cluster:
        cluster = [largest]

    all_pts = np.vstack(cluster)
    x, y, bw, bh = cv2.boundingRect(all_pts)
    cx = int(round(x + bw / 2.0))
    cy = int(round(y + bh / 2.0))
    return cx, cy, mask


def adaptive_standardize_image(
    img_bgr: np.ndarray,
    ref_stats: dict | None = None,
    short_side: int = 240,
    color_strength: float = 0.85,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Chuẩn hóa ảnh toàn khung (dùng trực tiếp cho nhánh Xử lý ảnh cổ điển / Mục 1.4 của Đức):
      1. Chuẩn hóa kích thước theo cạnh ngắn (240 px)
      2. Tự động khử viền đen xoay (nếu có)
      3. Chuẩn hóa màu thuốc nhuộm Reinhard trên CIE-Lab
    Trả về: (ảnh BGR đã đồng bộ, border_mask).
    """
    resized = standardize_resolution(img_bgr, short_side=short_side)
    cleaned, bmask = auto_clean_borders(resized)
    valid_mask = cv2.bitwise_not(bmask)
    norm_bgr = reinhard_color_normalize(cleaned, ref_stats=ref_stats, valid_mask=valid_mask, strength=color_strength)
    return norm_bgr, bmask


def plasma_white_balance(
    img_bgr: np.ndarray,
    ref_plasma_bgr: tuple[float, float, float] = (238.0, 232.0, 228.0),
    strength: float = 0.85,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """
    Chuẩn hóa nguồn sáng nền huyết tương theo định luật Beer–Lambert (Plasma-Guided White Balance):
      - Chỉ ước lượng màu đèn kính hiển vi I_0 từ top 20% điểm ảnh sáng nhất & ít bão hòa nhất (nền huyết tương),
        tuyệt đối KHÔNG dùng điểm ảnh của chính tế bào bạch cầu.
      - Chia chuẩn hóa I_wb = I * (I_ref / I_0) với gain chặn trong [0.75, 1.35].
      - Đồng bộ hoàn toàn ánh sáng giữa nhiều bệnh viện (PBC, Raabin, Matek) mà bảo toàn 100%
        chênh lệch độ sáng/màu sắc sinh học giữa Monocyte (to, bào tương nhạt) và Lymphocyte (nhỏ, nhân đậm).
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    s_ch, v_ch = hsv[:, :, 1], hsv[:, :, 2]

    if valid_mask is not None and np.any(valid_mask > 0):
        v_valid = v_ch[valid_mask > 0]
        s_valid = s_ch[valid_mask > 0]
        v_th = np.percentile(v_valid, 80)
        s_th = np.percentile(s_valid, 35)
        bg_mask = (valid_mask > 0) & (v_ch >= v_th) & (s_ch <= max(s_th, 35))
        if np.count_nonzero(bg_mask) < 50:
            bg_mask = (valid_mask > 0) & (v_ch >= np.percentile(v_valid, 85))
    else:
        v_th = np.percentile(v_ch, 80)
        s_th = np.percentile(s_ch, 35)
        bg_mask = (v_ch >= v_th) & (s_ch <= max(s_th, 35))
        if np.count_nonzero(bg_mask) < 50:
            bg_mask = v_ch >= np.percentile(v_ch, 85)

    bg_bgr = np.median(img_bgr[bg_mask], axis=0).astype(np.float32)
    bg_bgr = np.maximum(bg_bgr, 30.0)
    ref = np.array(ref_plasma_bgr, dtype=np.float32)
    gain = np.clip(ref / bg_bgr, 0.75, 1.35)

    wb = np.clip(img_bgr.astype(np.float32) * gain, 0, 255)
    out = strength * wb + (1.0 - strength) * img_bgr.astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def gentle_unsharp_mask(img_bgr: np.ndarray, sigma: float = 1.0, amount: float = 0.35) -> np.ndarray:
    """Làm nét nhẹ vi hạt bào tương và bờ nhân (Unsharp Masking) mà không làm tối nền huyết tương như CLAHE."""
    blur = cv2.GaussianBlur(img_bgr, (0, 0), sigmaX=sigma)
    sharp = cv2.addWeighted(img_bgr, 1.0 + amount, blur, -amount, 0)
    return np.clip(sharp, 0, 255).astype(np.uint8)


def extract_physics_dip_cnn_img(
    img_bgr: np.ndarray,
    out_size: int = 224,
    wb_strength: float = 0.85,
    sharpen_amount: float = 0.35,
) -> np.ndarray:
    """
    Pipeline Xử lý ảnh Chuẩn Vật lý (Physics-Based DIP v2) cho nhánh Deep Learning:
      1. Auto Border Clean (2 ngưỡng trễ — xóa sạch góc đen xoay nếu có, 0% chạm ảnh sạch)
      2. Beer–Lambert Plasma White Balance (đồng bộ đèn kính hiển vi 3 bệnh viện, giữ trọn đặc trưng Monocyte)
      3. Gentle Unsharp Masking (làm nét vi hạt bào tương 2–3px, KHÔNG chạy CLAHE / Bilateral gây tối/mờ)
      4. Resize giữ trọn ngữ cảnh tế bào & vòng hồng cầu về 224×224 (INTER_AREA tránh răng cưa, không cắt lệch tâm).
    """
    cleaned, bmask = auto_clean_borders(img_bgr)
    valid_mask = cv2.bitwise_not(bmask)
    wb = plasma_white_balance(cleaned, strength=wb_strength, valid_mask=valid_mask)
    if sharpen_amount > 0:
        wb = gentle_unsharp_mask(wb, sigma=1.0, amount=sharpen_amount)
    interp = cv2.INTER_AREA if min(wb.shape[:2]) > out_size else cv2.INTER_CUBIC
    return cv2.resize(wb, (out_size, out_size), interpolation=interp)


def extract_basic_dip_roi(
    img_bgr: np.ndarray,
    crop_size: int = 224,
    clip_limit: float = 2.0,
) -> np.ndarray:
    """
    Pipeline Xử lý ảnh Cơ bản (Bậc 2 — Basic DIP, KHÔNG có Reinhard Color Normalization):
      1. Chuẩn hóa tỉ lệ không gian (short_side=240) + Tự động khử viền đen
      2. Khử nhiễu Bilateral (d=7, sigma=50) + CLAHE kênh L* (clipLimit=2.0)
      3. Tìm tâm cụm nhân bạch cầu -> Cắt ô vuông 224×224 quanh tâm với BORDER_REFLECT_101.
    """
    resized = standardize_resolution(img_bgr, short_side=240)
    cleaned, bmask = auto_clean_borders(resized)
    denoised = cv2.bilateralFilter(cleaned, d=7, sigmaColor=50, sigmaSpace=50)
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_enh = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8)).apply(l_ch)
    enhanced = cv2.cvtColor(cv2.merge((l_enh, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    cx, cy, _ = locate_wbc_center(cleaned, border_mask=bmask)
    h, w = enhanced.shape[:2]
    half = crop_size // 2
    x1, y1 = cx - half, cy - half
    x2, y2 = x1 + crop_size, y1 + crop_size

    pad_l = max(0, -x1)
    pad_t = max(0, -y1)
    pad_r = max(0, x2 - w)
    pad_b = max(0, y2 - h)

    if any(p > 0 for p in (pad_l, pad_t, pad_r, pad_b)):
        padded = cv2.copyMakeBorder(enhanced, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REFLECT_101)
        roi = padded[y1 + pad_t : y2 + pad_t, x1 + pad_l : x2 + pad_l]
    else:
        roi = enhanced[y1:y2, x1:x2]

    if roi.shape[0] != crop_size or roi.shape[1] != crop_size:
        roi = cv2.resize(roi, (crop_size, crop_size), interpolation=cv2.INTER_AREA)
    return roi


def extract_adaptive_cnn_roi(
    img_bgr: np.ndarray,
    ref_stats: dict | None = None,
    crop_size: int = 224,
    light_clahe: bool = True,
    color_strength: float = 0.85,
) -> np.ndarray:
    """
    Pipeline đầu vào chuẩn hóa cho Deep Learning (MobileNetV2 / ResNet50 / ResNet50+CBAM):
      1. Chuẩn hóa tỉ lệ không gian (short_side=240) + Auto Border Clean + Reinhard Color Normalization
      2. Tìm tâm cụm nhân bạch cầu (nhánh riêng có Bilateral để tách mask sạch)
      3. Trên nhánh ảnh màu (KHÔNG chạy Bilateral để giữ trọn vi hạt bào tương 2–3px):
         Light CLAHE (clipLimit=1.5) trên kênh L* -> Cắt ô vuông 224×224 quanh tâm với BORDER_REFLECT_101.
    """
    norm_bgr, bmask = adaptive_standardize_image(
        img_bgr, ref_stats=ref_stats, short_side=240, color_strength=color_strength
    )
    cx, cy, _ = locate_wbc_center(norm_bgr, border_mask=bmask)

    color_src = norm_bgr
    if light_clahe:
        lab = cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_enh = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8)).apply(l_ch)
        color_src = cv2.cvtColor(cv2.merge((l_enh, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    h, w = color_src.shape[:2]
    half = crop_size // 2
    x1, y1 = cx - half, cy - half
    x2, y2 = x1 + crop_size, y1 + crop_size

    pad_l = max(0, -x1)
    pad_t = max(0, -y1)
    pad_r = max(0, x2 - w)
    pad_b = max(0, y2 - h)

    if any(p > 0 for p in (pad_l, pad_t, pad_r, pad_b)):
        padded = cv2.copyMakeBorder(color_src, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REFLECT_101)
        roi = padded[y1 + pad_t : y2 + pad_t, x1 + pad_l : x2 + pad_l]
    else:
        roi = color_src[y1:y2, x1:x2]

    if roi.shape[0] != crop_size or roi.shape[1] != crop_size:
        roi = cv2.resize(roi, (crop_size, crop_size), interpolation=cv2.INTER_AREA)
    return roi


def visualize_multisource_standardization(
    samples_by_source: dict[str, tuple[str, np.ndarray]],
    out_path: Path,
    ref_stats: dict | None = None,
):
    """
    Vẽ hình minh họa 300 DPI so sánh 4 cột cho từng nguồn dữ liệu (BCCD, PBC, Raabin):
      Cột 1: Ảnh gốc (khác kích thước, khác tông màu nhuộm, có góc đen)
      Cột 2: Sau chuẩn hóa kích thước & Auto Border-Clean
      Cột 3: Sau chuẩn hóa màu thuốc nhuộm Reinhard (CIE-Lab)
      Cột 4: Đầu ra đồng bộ Standardized ROI 224×224 (+ Light CLAHE 1.5)
    """
    n_rows = len(samples_by_source)
    fig, axes = plt.subplots(n_rows, 4, figsize=(14, 3.3 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = [
        "1. Ảnh gốc (Raw)",
        "2. Scale + Auto Border Clean",
        "3. Reinhard Stain Normalize",
        "4. Standardized ROI (224×224)",
    ]
    src_title = " – ".join(samples_by_source.keys())
    fig.suptitle(
        f"Minh họa Adaptive Unified Pipeline: Đồng bộ hóa ảnh đa bệnh viện ({src_title})",
        fontsize=13.5,
        fontweight="bold",
    )

    for r, (src_name, (cls_name, img_bgr)) in enumerate(samples_by_source.items()):
        h0, w0 = img_bgr.shape[:2]
        resized = standardize_resolution(img_bgr, short_side=240)
        cleaned, bmask = auto_clean_borders(resized)
        norm_bgr = reinhard_color_normalize(cleaned, ref_stats=ref_stats, valid_mask=cv2.bitwise_not(bmask))
        roi_bgr = extract_adaptive_cnn_roi(img_bgr, ref_stats=ref_stats, crop_size=224, light_clahe=True)

        imgs = [img_bgr, cleaned, norm_bgr, roi_bgr]
        for c, im in enumerate(imgs):
            ax = axes[r, c]
            ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            if r == 0:
                ax.set_title(col_titles[c], fontsize=10.5, fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"{src_name}\n({cls_name})\n{w0}×{h0}", fontsize=9.5, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Đã xuất hình minh họa Adaptive Standardization tại: {out_path}")
