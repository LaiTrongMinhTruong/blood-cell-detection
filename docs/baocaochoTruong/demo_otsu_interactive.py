"""
CHƯƠNG TRÌNH TƯƠNG TÁC 2: Quan sát cách Otsu chọn ngưỡng T* trên ảnh thật (Có thanh trượt)
Chạy lệnh từ thư mục gốc dự án:
    .venv/bin/python docs/baocaochoTruong/demo_otsu_interactive.py

Chức năng:
  - Kéo thanh trượt 'Manual T' (0..255) để tự cắt ngưỡng và so sánh với ngưỡng T* mà Otsu tự tính.
  - Kéo 'Img Index' để chuyển qua lại giữa các ảnh Eosinophil/Lymphocyte/Monocyte/Neutrophil thật.
  - Bật 'Min Clamp 30' (0/1) để quan sát cơ chế chặn ngoại lệ khi ngưỡng quá nhỏ.
Bấm phím 'q' hoặc ESC để thoát.
"""

from pathlib import Path
import cv2
import numpy as np
import pandas as pd


def compute_purple_map(img_bgr):
    denoised = cv2.bilateralFilter(img_bgr, 7, 50, 50)
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    enhanced = cv2.cvtColor(cv2.merge((cv2.createCLAHE(2.0, (8, 8)).apply(l_ch), a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    hsv = cv2.cvtColor(enhanced, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    _, _, b_enh = cv2.split(cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB))

    valid = cv2.erode((v_ch > 35).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)), 1)
    blue_excess = np.clip(128.0 - b_enh.astype(np.float32), 0, 128) * 2.0
    purple_hue = ((h_ch >= 95) & (h_ch <= 168)).astype(np.float32)
    pmap = np.clip((0.55 * s_ch.astype(np.float32) + 0.45 * blue_excess) * purple_hue, 0, 255).astype(np.uint8)
    pmap = cv2.bitwise_and(pmap, pmap, mask=valid)
    return enhanced, cv2.GaussianBlur(pmap, (5, 5), 0)


def main():
    project_root = Path(__file__).resolve().parent.parent.parent
    df = pd.read_csv(project_root / "data" / "processed" / "train.csv")
    sample_rows = [df[df["label"] == c].iloc[1] for c in ["EOSINOPHIL", "LYMPHOCYTE", "MONOCYTE", "NEUTROPHIL"]]

    win = "Demo Otsu Thresholding (Truong) - Bam 'q' de thoat"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.createTrackbar("Anh (0..3)", win, 0, 3, lambda x: None)
    cv2.createTrackbar("Manual T", win, 60, 255, lambda x: None)

    last_idx = -1
    cached = None

    while True:
        idx = cv2.getTrackbarPos("Anh (0..3)", win)
        manual_t = cv2.getTrackbarPos("Manual T", win)

        if idx != last_idx:
            row = sample_rows[idx]
            raw = cv2.imread(row["filepath"])
            enh, pmap = compute_purple_map(raw)
            otsu_t, otsu_mask = cv2.threshold(pmap, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            cached = (row["label"], enh, pmap, int(otsu_t), otsu_mask)
            last_idx = idx

        label, enh, pmap, otsu_t, otsu_mask = cached
        _, manual_mask = cv2.threshold(pmap, manual_t, 255, cv2.THRESH_BINARY)

        p1 = enh.copy()
        p2 = cv2.cvtColor(pmap, cv2.COLOR_GRAY2BGR)
        p3 = cv2.cvtColor(otsu_mask, cv2.COLOR_GRAY2BGR)
        p4 = cv2.cvtColor(manual_mask, cv2.COLOR_GRAY2BGR)

        cv2.putText(p1, f"1. {label} (CLAHE)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2)
        cv2.putText(p2, "2. Ban do Nhan tim", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2)
        cv2.putText(p3, f"3. Otsu tu dong (T*={otsu_t})", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 0), 2)
        cv2.putText(p4, f"4. Nguong tu chinh (T={manual_t})", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 165, 255), 2)

        grid = np.vstack([np.hstack([p1, p2]), np.hstack([p3, p4])])
        cv2.imshow(win, grid)
        if (cv2.waitKey(30) & 0xFF) in (ord("q"), 27):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
