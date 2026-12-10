"""
CHƯƠNG TRÌNH TƯƠNG TÁC 3: Chỉnh tham số Morphology & Watershed trực tiếp (Trackbars)
Chạy lệnh từ thư mục gốc dự án:
    .venv/bin/python docs/baocaochoTruong/demo_watershed_interactive.py

Các thanh trượt linh hoạt:
  - Mode (0: 2 tế bào dính hình số 8 | 1: Ảnh tế bào máu thật từ dataset)
  - FG_Ratio% (15..90): Ngưỡng cắt Distance Transform tìm hạt giống (Sure Foreground)
      -> Kéo thấp (<55%) để thấy lỗi Under-segmentation (không tách được 2 tế bào dính!)
      -> Kéo cao (>80%) để thấy lỗi Mất tế bào nhỏ!
  - Open_K (1..15)  : Kích thước kernel phép Mở (Opening)
  - Close_K (1..21) : Kích thước kernel phép Đóng (Closing)
Bấm phím 'q' hoặc ESC để thoát.
"""

from pathlib import Path
import cv2
import numpy as np
import pandas as pd


def make_synthetic_touching():
    np.random.seed(42)
    h, w = 240, 320
    gray = np.random.normal(38, 8, (h, w)).clip(0, 255).astype(np.uint8)
    cells = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(cells, (95, 120), 42, 205, -1)
    cv2.circle(cells, (162, 120), 40, 205, -1)
    cv2.circle(cells, (260, 145), 30, 195, -1)
    cells = cv2.GaussianBlur(cells, (7, 7), 0)
    gray = np.maximum(gray, cells)
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return bgr, binary


def load_real_sample(project_root: Path):
    df = pd.read_csv(project_root / "data" / "processed" / "train.csv")
    bgr = cv2.imread(df[df["label"] == "NEUTROPHIL"]["filepath"].iloc[1])
    denoised = cv2.bilateralFilter(bgr, 7, 50, 50)
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    enh = cv2.cvtColor(cv2.merge((cv2.createCLAHE(2.0, (8, 8)).apply(l_ch), a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    hsv = cv2.cvtColor(enh, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    _, _, b_enh = cv2.split(cv2.cvtColor(enh, cv2.COLOR_BGR2LAB))
    valid = cv2.erode((v_ch > 35).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)), 1)
    blue_excess = np.clip(128.0 - b_enh.astype(np.float32), 0, 128) * 2.0
    purple_hue = ((h_ch >= 95) & (h_ch <= 168)).astype(np.float32)
    pmap = np.clip((0.55 * s_ch.astype(np.float32) + 0.45 * blue_excess) * purple_hue, 0, 255).astype(np.uint8)
    pmap = cv2.bitwise_and(pmap, pmap, mask=valid)
    _, binary = cv2.threshold(cv2.GaussianBlur(pmap, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return enh, binary


def main():
    project_root = Path(__file__).resolve().parent.parent.parent
    syn_bgr, syn_bin = make_synthetic_touching()
    real_bgr, real_bin = load_real_sample(project_root)

    win = "Demo Watershed & Morphology (Truong) - Bam 'q' de thoat"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.createTrackbar("Mode (0:So8, 1:That)", win, 0, 1, lambda x: None)
    cv2.createTrackbar("FG_Ratio %", win, 65, 92, lambda x: None)
    cv2.createTrackbar("Open_K", win, 5, 15, lambda x: None)
    cv2.createTrackbar("Close_K", win, 7, 21, lambda x: None)

    while True:
        mode = cv2.getTrackbarPos("Mode (0:So8, 1:That)", win)
        fg_pct = max(10, cv2.getTrackbarPos("FG_Ratio %", win))
        ok = max(1, cv2.getTrackbarPos("Open_K", win)) | 1
        ck = max(1, cv2.getTrackbarPos("Close_K", win)) | 1

        img_bgr, binary = (syn_bgr, syn_bin) if mode == 0 else (real_bgr, real_bin)

        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ok, ok))
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ck, ck))
        mask = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k_open, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close, iterations=1)

        sure_bg = cv2.dilate(mask, k_open, iterations=3)
        dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        dist_vis = cv2.applyColorMap(cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), cv2.COLORMAP_JET)

        if dist.max() > 0:
            _, sure_fg = cv2.threshold(dist, (fg_pct / 100.0) * dist.max(), 255, 0)
            sure_fg = np.uint8(sure_fg)
        else:
            sure_fg = np.zeros_like(mask)

        unknown = cv2.subtract(sure_bg, sure_fg)
        num_labels, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0
        markers = cv2.watershed(img_bgr.copy(), markers)

        res = img_bgr.copy()
        colors = [(80, 220, 80), (255, 160, 50), (50, 220, 255), (220, 80, 220)]
        for lid in range(2, num_labels + 1):
            c = colors[(lid - 2) % len(colors)]
            res[markers == lid] = (0.55 * res[markers == lid] + 0.45 * np.array(c)).astype(np.uint8)
        res[markers == -1] = [0, 0, 255]

        p1 = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        p2 = dist_vis
        p3 = cv2.cvtColor(sure_fg, cv2.COLOR_GRAY2BGR)
        p4 = res

        cv2.putText(p1, f"1. Mask (Open={ok}, Close={ck})", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 255, 255), 2)
        cv2.putText(p2, "2. Distance Transform", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 2)
        cv2.putText(p3, f"3. Hat giong (FG > {fg_pct}% max)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 255, 0), 2)
        cv2.putText(p4, f"4. Watershed (Dem = {max(0, num_labels - 1)})", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 255, 255), 2)

        grid = np.vstack([np.hstack([p1, p2]), np.hstack([p3, p4])])
        cv2.imshow(win, grid)
        if (cv2.waitKey(30) & 0xFF) in (ord("q"), 27):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
