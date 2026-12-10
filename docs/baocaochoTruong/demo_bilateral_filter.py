"""
CHƯƠNG TRÌNH TƯƠNG TÁC 1: Khám phá thuật toán Bilateral Filter (Có thanh trượt Trackbars)
Chạy lệnh từ thư mục gốc dự án:
    .venv/bin/python docs/baocaochoTruong/demo_bilateral_filter.py

Các thanh trượt linh hoạt:
  - d (1..25)          : Đường kính vùng lân cận
  - sigmaColor (1..150): Độ rộng trộn màu (càng lớn càng làm bệt màu khác nhau)
  - sigmaSpace (1..150): Độ rộng lọc theo khoảng cách tọa độ
Bấm phím 'q' hoặc ESC để thoát.
"""

from pathlib import Path
import cv2
import numpy as np
import pandas as pd


def main():
    project_root = Path(__file__).resolve().parent.parent.parent
    df = pd.read_csv(project_root / "data" / "processed" / "train.csv")
    img_path = df[df["label"] == "EOSINOPHIL"]["filepath"].iloc[0]
    img_bgr = cv2.imread(img_path)
    # Phóng to 1.5x để dễ quan sát chi tiết hạt bào tương và biên nhân
    img_bgr = cv2.resize(img_bgr, (0, 0), fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)

    win = "Demo Bilateral Filter (Truong) - Bam 'q' de thoat"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.createTrackbar("d (1..25)", win, 7, 25, lambda x: None)
    cv2.createTrackbar("sigmaColor", win, 50, 150, lambda x: None)
    cv2.createTrackbar("sigmaSpace", win, 50, 150, lambda x: None)

    while True:
        d = max(1, cv2.getTrackbarPos("d (1..25)", win))
        sc = max(1, cv2.getTrackbarPos("sigmaColor", win))
        ss = max(1, cv2.getTrackbarPos("sigmaSpace", win))

        bilat = cv2.bilateralFilter(img_bgr, d=d, sigmaColor=sc, sigmaSpace=ss)
        k_gauss = d if d % 2 == 1 else d + 1
        gauss = cv2.GaussianBlur(img_bgr, (k_gauss, k_gauss), 0)

        p1 = img_bgr.copy()
        p2 = gauss.copy()
        p3 = bilat.copy()
        cv2.putText(p1, "Anh goc (Original)", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
        cv2.putText(p2, f"GaussianBlur ({k_gauss}x{k_gauss})", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 200, 255), 2)
        cv2.putText(p3, f"Bilateral (d={d}, sC={sc}, sS={ss})", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)

        combined = np.hstack([p1, p2, p3])
        cv2.imshow(win, combined)
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), 27):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
