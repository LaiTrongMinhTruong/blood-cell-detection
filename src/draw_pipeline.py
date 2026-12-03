"""
Mục 1.1: Vẽ Sơ đồ Pipeline Tổng thể Hệ thống (300 DPI) phục vụ Báo cáo & Thuyết trình.
Phụ trách: Lại Trọng Minh Trường (21110934)
"""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def draw_box(ax, x, y, w, h, title, body, fc, ec, title_color="#111111"):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.004,rounding_size=0.015",
        facecolor=fc, edgecolor=ec, linewidth=1.8, zorder=3
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h - 0.022, title,
        ha="center", va="top", fontsize=9.5, fontweight="bold", color=title_color, zorder=4
    )
    ax.text(
        x + w / 2, y + h / 2 - 0.022, body,
        ha="center", va="center", fontsize=8.2, color="#222222", linespacing=1.35, zorder=4
    )


def draw_arrow(ax, x1, y1, x2, y2, color="#333333", rad=0.0):
    arrow = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=7,head_width=4",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=2.0, zorder=5
    )
    ax.add_patch(arrow)


def main():
    project_root = Path(__file__).resolve().parent.parent
    out_path = project_root / "outputs" / "figures" / "02_preprocessing" / "overall_pipeline_architecture.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(16, 8.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Tiêu đề chính
    ax.text(
        0.5, 0.965,
        "SƠ ĐỒ PIPELINE TỔNG THỂ HỆ THỐNG PHÂN TÍCH, PHÂN LOẠI & PHÁT HIỆN TẾ BÀO MÁU",
        ha="center", va="top", fontsize=14, fontweight="bold", color="#0f2942"
    )
    ax.text(
        0.5, 0.928,
        "Kiến trúc 2 Module (Dual-Mode): Module 1 – Phân loại 4 dòng Bạch cầu (Classification) | Module 2 – Phát hiện & Đếm RBC / WBC / Platelets (Detection)",
        ha="center", va="top", fontsize=9.8, color="#444444", style="italic"
    )

    # Khung nền 2 nhánh
    ax.add_patch(FancyBboxPatch((0.23, 0.48), 0.75, 0.40, boxstyle="round,pad=0.01,rounding_size=0.02",
                                facecolor="#f4f8fc", edgecolor="#4a86c5", linewidth=1.2, linestyle="--", zorder=1))
    ax.text(0.245, 0.865, "NHÁNH MODULE 1: PHÂN LOẠI CHUYÊN SÂU 4 DÒNG BẠCH CẦU (12,444 ảnh – Kaggle Blood Cells)",
            fontsize=9.2, fontweight="bold", color="#1b4f8c", va="top")

    ax.add_patch(FancyBboxPatch((0.23, 0.05), 0.75, 0.38, boxstyle="round,pad=0.01,rounding_size=0.02",
                                facecolor="#f6fbf6", edgecolor="#4aa35a", linewidth=1.2, linestyle="--", zorder=1))
    ax.text(0.245, 0.415, "NHÁNH MODULE 2: PHÁT HIỆN & ĐẾM 3 LOẠI TẾ BÀO MÁU (364 ảnh / 4,886 boxes – BCCD Official)",
            fontsize=9.2, fontweight="bold", color="#1f6e32", va="top")

    # 1. Đầu vào chung (trái)
    draw_box(
        ax, 0.015, 0.37, 0.165, 0.24,
        "1. ẢNH ĐẦU VÀO",
        "Ảnh kính hiển vi\nnhuộm Giemsa / Wright\n(RGB / BGR)\n• Module 1: 320×240\n• Module 2: 640×480",
        fc="#fff8e6", ec="#d99b00", title_color="#8a5a00"
    )

    # --- NHÁNH MODULE 1 ---
    draw_box(
        ax, 0.245, 0.535, 0.155, 0.28,
        "2. TIỀN XỬ LÝ (1.2)",
        "• Bilateral Filter\n  (khử nhiễu, giữ biên)\n• Chuyển CIE-Lab\n• CLAHE trên kênh L\n  (clip=2.0, grid=8×8)\n• Augmentation Y khoa",
        fc="#e8f1fb", ec="#2b6cb0", title_color="#1a4971"
    )

    draw_box(
        ax, 0.435, 0.535, 0.17, 0.28,
        "3. PHÂN ĐOẠN & TRÍCH\nĐẶC TRƯNG (1.3)",
        "\n• Hybrid HSV + LAB\n  (cô lập nhân tím)\n• Otsu Thresholding\n• Open → Close (Elip)\n• Watershed & Contours\n• Cắt ROI / Shape-HOG",
        fc="#e8f1fb", ec="#2b6cb0", title_color="#1a4971"
    )

    draw_box(
        ax, 0.64, 0.535, 0.155, 0.28,
        "4. PHÂN LOẠI (1.3)",
        "• Transfer Learning:\n  MobileNetV2\n  ResNet50\n• AdamW + CosineLR\n• [Mở rộng 1.4/2.4:\n  Baseline SVM, Grad-CAM]",
        fc="#dce8f8", ec="#1e4e8c", title_color="#102e54"
    )

    draw_box(
        ax, 0.83, 0.535, 0.135, 0.28,
        "5. ĐẦU RA WBC",
        "Nhãn + Xác suất (%):\n• Eosinophil\n• Lymphocyte\n• Monocyte\n• Neutrophil\n+ Ảnh trung gian",
        fc="#eef2ff", ec="#4f46e5", title_color="#312e81"
    )

    # --- NHÁNH MODULE 2 ---
    draw_box(
        ax, 0.245, 0.10, 0.155, 0.26,
        "2. CHUẨN HÓA (2.1)",
        "• Đọc nhãn Pascal VOC\n  (.xml) → YOLO (.txt)\n• Chia Train/Val/Test\n  (70% – 15% – 15%)\n• Resize Letterbox 640",
        fc="#e6f6e9", ec="#2e8b47", title_color="#175227"
    )

    draw_box(
        ax, 0.435, 0.10, 0.17, 0.26,
        "3. TĂNG CƯỜNG (1.2)",
        "• Mosaic Augmentation\n• Lật ngang/dọc (0.5)\n• Xoay ±15°\n• Giữ nguyên sắc màu\n  (hsv_h = 0.015)",
        fc="#e6f6e9", ec="#2e8b47", title_color="#175227"
    )

    draw_box(
        ax, 0.64, 0.10, 0.155, 0.26,
        "4. PHÁT HIỆN (1.3)",
        "• Mô hình YOLOv8s\n  (Pre-trained COCO)\n• 3 Loss: Box, Cls, DFL\n• Early Stopping\n  (mAP@0.5 = 94.46%)",
        fc="#d3f0d9", ec="#1e6b34", title_color="#0e421d"
    )

    draw_box(
        ax, 0.83, 0.10, 0.135, 0.26,
        "5. ĐẦU RA ĐẾM",
        "Bounding Boxes +\nĐếm tổng số lượng:\n• RBC (Hồng cầu)\n• WBC (Bạch cầu)\n• Platelets (Tiểu cầu)",
        fc="#ecfdf5", ec="#059669", title_color="#064e3b"
    )

    # Mũi tên nhánh trên
    draw_arrow(ax, 0.185, 0.54, 0.240, 0.675, color="#1b4f8c", rad=0.14)
    draw_arrow(ax, 0.405, 0.675, 0.430, 0.675, color="#1b4f8c")
    draw_arrow(ax, 0.610, 0.675, 0.635, 0.675, color="#1b4f8c")
    draw_arrow(ax, 0.800, 0.675, 0.825, 0.675, color="#1b4f8c")

    # Mũi tên nhánh dưới
    draw_arrow(ax, 0.185, 0.44, 0.240, 0.230, color="#1f6e32", rad=-0.14)
    draw_arrow(ax, 0.405, 0.230, 0.430, 0.230, color="#1f6e32")
    draw_arrow(ax, 0.610, 0.230, 0.635, 0.230, color="#1f6e32")
    draw_arrow(ax, 0.800, 0.230, 0.825, 0.230, color="#1f6e32")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Da xuat So do Pipeline Tong the 300 DPI tai: {out_path}")


if __name__ == "__main__":
    main()
