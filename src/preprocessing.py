"""
Mục 1.2: Module Tiền xử lý & Tăng cường ảnh (Preprocessing & Data Augmentation)
Phụ trách: Lại Trọng Minh Trường (21110934)

Bao gồm đầy đủ các kỹ thuật chuẩn học thuật cho ảnh kính hiển vi tế bào máu:
  1. Khử nhiễu (Denoising): Gaussian Blur, Median Filter, Bilateral Filter (giữ sắc biên nhân).
  2. Cân bằng tương phản: Global Histogram Equalization vs CLAHE trên riêng kênh L (CIE-Lab).
  3. Chuẩn hóa (Normalization): Resize (224x224) và chuẩn hóa phân bố chuẩn (ImageNet mean/std).
  4. Biến đổi hình học & Data Augmentation chuẩn Y khoa (Xoay, Lật ngang/dọc, Zoom, Chỉnh sáng nhẹ).
  5. Xuất tự động 3 bộ hình minh họa 300 DPI phục vụ trực tiếp Báo cáo mục 1.2.
"""

from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def denoise_image(img_bgr: np.ndarray, method: str = "bilateral") -> np.ndarray:
    """Khử nhiễu ảnh vi thể. Bilateral Filter được ưu tiên vì khử nhiễu nền nhưng bảo toàn biên nhân tế bào."""
    if method == "gaussian":
        return cv2.GaussianBlur(img_bgr, (5, 5), 0)
    if method == "median":
        return cv2.medianBlur(img_bgr, 5)
    if method == "bilateral":
        return cv2.bilateralFilter(img_bgr, d=7, sigmaColor=50, sigmaSpace=50)
    return img_bgr.copy()


def apply_global_he_lab(img_bgr: np.ndarray) -> np.ndarray:
    """Cân bằng Histogram toàn cục trên kênh L (dùng để so sánh đối chứng với CLAHE)."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_eq = cv2.equalizeHist(l_ch)
    return cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def apply_clahe_lab(img_bgr: np.ndarray, clip_limit: float = 2.0, tile_grid_size=(8, 8)) -> np.ndarray:
    """Cân bằng tương phản thích ứng cục bộ (CLAHE) trên riêng kênh L (CIE-Lab) để không làm sai lệch màu nhuộm Giemsa."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge((l_enhanced, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def resize_and_normalize(img_bgr: np.ndarray, size=(224, 224)) -> np.ndarray:
    """Resize về kích thước chuẩn và chuẩn hóa theo phân bố ImageNet (sẵn sàng cấp cho các module phía sau)."""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, size, interpolation=cv2.INTER_AREA)
    img_float = img_resized.astype(np.float32) / 255.0
    return (img_float - IMAGENET_MEAN) / IMAGENET_STD


def preprocess_image(img_bgr: np.ndarray, use_bilateral: bool = True, clip_limit: float = 2.0) -> np.ndarray:
    """Hàm tiền xử lý chuẩn của nhóm (Đầu vào: BGR gốc -> Đầu ra: BGR đã khử nhiễu & tăng tương phản CLAHE)."""
    out = denoise_image(img_bgr, method="bilateral") if use_bilateral else img_bgr.copy()
    out = apply_clahe_lab(out, clip_limit=clip_limit, tile_grid_size=(8, 8))
    return out


def augment_blood_cell_samples(img_bgr: np.ndarray) -> dict[str, np.ndarray]:
    """
    Minh họa các phép biến đổi hình học & Data Augmentation chuẩn Y khoa:
      - NÊN dùng: Lật ngang/dọc, Xoay góc, Zoom nhẹ, Thay đổi độ sáng nhẹ.
      - TRÁNH dùng: Đổi mạnh sắc độ (Hue Shift) vì sẽ phá hủy màu sắc thuốc nhuộm đặc trưng.
    """
    h, w = img_bgr.shape[:2]
    center = (w // 2, h // 2)

    flip_h = cv2.flip(img_bgr, 1)
    flip_v = cv2.flip(img_bgr, 0)

    rot_mat = cv2.getRotationMatrix2D(center, angle=25, scale=1.0)
    rot_25 = cv2.warpAffine(img_bgr, rot_mat, (w, h), borderMode=cv2.BORDER_REFLECT_101)

    zoom_mat = cv2.getRotationMatrix2D(center, angle=0, scale=1.18)
    zoom_in = cv2.warpAffine(img_bgr, zoom_mat, (w, h), borderMode=cv2.BORDER_REFLECT_101)

    bright = cv2.convertScaleAbs(img_bgr, alpha=1.12, beta=10)

    return {
        "1. Ảnh sau CLAHE": img_bgr,
        "2. Lật ngang (H-Flip)": flip_h,
        "3. Lật dọc (V-Flip)": flip_v,
        "4. Xoay +25° (Reflect)": rot_25,
        "5. Phóng nhẹ (Zoom 1.18×)": zoom_in,
        "6. Tăng sáng nhẹ (+12%)": bright,
    }


def generate_preprocessing_report_figures():
    """Tạo 3 bộ hình minh họa 300 DPI phục vụ mục 1.2 của Báo cáo."""
    project_root = Path(__file__).resolve().parent.parent
    df_train = pd.read_csv(project_root / "data" / "processed" / "train.csv")
    fig_dir = project_root / "outputs" / "figures" / "02_preprocessing"
    fig_dir.mkdir(parents=True, exist_ok=True)

    sample_path = df_train[df_train["label"] == "EOSINOPHIL"]["filepath"].iloc[0]
    img_bgr = cv2.imread(sample_path)

    # --- HÌNH 1: So sánh các bộ lọc khử nhiễu & CLAHE ---
    img_gauss = denoise_image(img_bgr, "gaussian")
    img_med = denoise_image(img_bgr, "median")
    img_bilat = denoise_image(img_bgr, "bilateral")
    img_clahe = apply_clahe_lab(img_bilat, clip_limit=2.0)

    fig, axes = plt.subplots(1, 5, figsize=(17, 3.8))
    fig.suptitle("So sánh các kỹ thuật Tiền xử lý (Khử nhiễu & Cân bằng tương phản cục bộ CLAHE trên kênh L)", fontsize=13, fontweight="bold")
    for ax, (im, title) in zip(axes, [
        (img_bgr, "1. Ảnh gốc"),
        (img_gauss, "2. Gaussian Blur (5×5)"),
        (img_med, "3. Median Filter (5×5)"),
        (img_bilat, "4. Bilateral Filter\n(Giữ sắc biên)"),
        (img_clahe, "5. Bilateral + CLAHE\n(Kênh L – Đề xuất)"),
    ]):
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(fig_dir / "preprocessing_filter_comparison.png", dpi=300)
    plt.close()

    # --- HÌNH 2: So sánh Ảnh gốc vs Global HE vs CLAHE kèm Histogram kênh L ---
    img_he = apply_global_he_lab(img_bilat)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.2))
    fig.suptitle("So sánh cân bằng Histogram toàn cục (Global HE) và cục bộ (CLAHE) trên kênh L (CIE-Lab)", fontsize=13.5, fontweight="bold")

    triplets = [
        (img_bgr, "1. Ảnh gốc (Original)"),
        (img_he, "2. Global HE (Khuếch đại nhiễu nền)"),
        (img_clahe, "3. CLAHE clipLimit=2.0 (Đề xuất)"),
    ]
    for col, (im, title) in enumerate(triplets):
        axes[0, col].imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        axes[0, col].set_title(title, fontsize=11, fontweight="bold")
        axes[0, col].axis("off")

        l_ch = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)[:, :, 0]
        # Loại bỏ các pixel góc đen xoay (L < 10) để biểu đồ histogram phản ánh đúng vùng tiêu bản
        l_valid = l_ch[l_ch > 10]
        axes[1, col].hist(l_valid.ravel(), bins=64, range=(0, 255), color="#2b5c8f", alpha=0.85)
        axes[1, col].set_title(f"Histogram kênh L – {title.split('.')[1].strip()}", fontsize=10)
        axes[1, col].set_xlabel("Mức sáng kênh L (0–255)")
        axes[1, col].set_ylabel("Số lượng pixel")
        axes[1, col].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(fig_dir / "preprocessing_clahe_histogram.png", dpi=300)
    plt.close()

    # --- HÌNH 3: Minh họa các phép Data Augmentation chuẩn Y khoa ---
    aug_dict = augment_blood_cell_samples(img_clahe)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2))
    fig.suptitle("Minh họa các phép Biến đổi hình học & Tăng cường dữ liệu (Data Augmentation) chuẩn Y khoa", fontsize=13.5, fontweight="bold")
    for ax, (title, im) in zip(axes.ravel(), aug_dict.items()):
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(fig_dir / "preprocessing_augmentation_demo.png", dpi=300)
    plt.close()

    print(f"Da xuat 3 bo hinh minh hoa Tien xu ly (Muc 1.2) tai: {fig_dir}")


if __name__ == "__main__":
    generate_preprocessing_report_figures()
