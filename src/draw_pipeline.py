"""
Mục 1.1: Vẽ Sơ đồ Pipeline Tổng thể Hệ thống (300 DPI) phục vụ Báo cáo & Thuyết trình.
Phạm vi: Phân loại chuyên sâu 4 dòng Bạch cầu (Eosinophil, Lymphocyte, Monocyte, Neutrophil).
Phụ trách: Lại Trọng Minh Trường (21110934)
"""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def draw_box(ax, x, y, w, h, title, body, fc, ec, title_color="#111111"):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.004,rounding_size=0.018",
        facecolor=fc, edgecolor=ec, linewidth=1.8, zorder=3
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h - 0.035, title,
        ha="center", va="top", fontsize=9.8, fontweight="bold", color=title_color, zorder=4
    )
    ax.text(
        x + w / 2, y + h / 2 - 0.045, body,
        ha="center", va="center", fontsize=8.5, color="#222222", linespacing=1.38, zorder=4
    )


def draw_arrow(ax, x1, y1, x2, y2, color="#1b4f8c", rad=0.0):
    arrow = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=7.5,head_width=4.5",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=2.1, zorder=5
    )
    ax.add_patch(arrow)


def main():
    project_root = Path(__file__).resolve().parent.parent
    out_path = project_root / "outputs" / "figures" / "02_preprocessing" / "overall_pipeline_architecture.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(16, 5.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Tiêu đề chính
    ax.text(
        0.5, 0.945,
        "SƠ ĐỒ PIPELINE TỔNG THỂ HỆ THỐNG PHÂN TÍCH & PHÂN LOẠI 4 DÒNG BẠCH CẦU (WBC)",
        ha="center", va="top", fontsize=14, fontweight="bold", color="#0f2942"
    )
    ax.text(
        0.5, 0.875,
        "Quy trình kết hợp Xử lý ảnh số chuyên sâu (DIP), Trích đặc trưng Huyết học & Học máy / Học sâu (12,444 ảnh – Kaggle Blood Cells)",
        ha="center", va="top", fontsize=9.8, color="#444444", style="italic"
    )

    # Khung nền tổng thể cho pipeline xử lý
    ax.add_patch(FancyBboxPatch(
        (0.012, 0.07), 0.976, 0.74,
        boxstyle="round,pad=0.01,rounding_size=0.025",
        facecolor="#f4f8fc", edgecolor="#4a86c5", linewidth=1.3, linestyle="--", zorder=1
    ))
    ax.text(
        0.028, 0.785,
        "PIPELINE PHÂN LOẠI 4 DÒNG BẠCH CẦU: EOSINOPHIL • LYMPHOCYTE • MONOCYTE • NEUTROPHIL",
        fontsize=9.2, fontweight="bold", color="#1b4f8c", va="top"
    )

    y_box = 0.14
    h_box = 0.56

    # 1. Ảnh đầu vào
    draw_box(
        ax, 0.025, y_box, 0.160, h_box,
        "1. ẢNH ĐẦU VÀO",
        "Ảnh kính hiển vi\nnhuộm Giemsa / Wright\n(RGB / BGR)\n• Kích thước: 320×240\n• 12,444 ảnh (4 lớp)\n• Train / Val / Test",
        fc="#fff8e6", ec="#d99b00", title_color="#8a5a00"
    )

    # 2. Tiền xử lý (1.2)
    draw_box(
        ax, 0.215, y_box, 0.170, h_box,
        "2. TIỀN XỬ LÝ (1.2)",
        "• Khử góc đen viền ảnh\n  (Border-Artifact Clean)\n• Bilateral Filter\n  (khử nhiễu, giữ biên)\n• CIE-Lab + CLAHE (L)\n• Augmentation Y khoa",
        fc="#e8f1fb", ec="#2b6cb0", title_color="#1a4971"
    )

    # 3. Phân đoạn & Trích đặc trưng (1.3 / 1.4)
    draw_box(
        ax, 0.415, y_box, 0.180, h_box,
        "3. PHÂN ĐOẠN & TRÍCH\nĐẶC TRƯNG (1.3 – 1.4)",
        "\n• Hybrid HSV + LAB\n• Otsu + Open→Close\n• Watershed & Dual-Zone\n  (Nhân + Bào tương)\n• Fixed-Scale ROI &\n  418 Đặc trưng Huyết học",
        fc="#e8f1fb", ec="#2b6cb0", title_color="#1a4971"
    )

    # 4. Mô hình phân loại (1.3 / 1.4)
    draw_box(
        ax, 0.625, y_box, 0.180, h_box,
        "4. PHÂN LOẠI & CẢI\nTIẾN MÔ HÌNH",
        "\n• Baseline: SVM, RF\n• Deep Learning:\n  MobileNetV2, ResNet50\n• Cải tiến 1.4 (DIP +\n  HistGB: 93.81% Acc)\n• Đánh giá & Grad-CAM",
        fc="#dce8f8", ec="#1e4e8c", title_color="#102e54"
    )

    # 5. Đầu ra WBC
    draw_box(
        ax, 0.835, y_box, 0.140, h_box,
        "5. ĐẦU RA WBC",
        "Nhãn + Xác suất (%):\n• Eosinophil\n• Lymphocyte\n• Monocyte\n• Neutrophil\n+ Ảnh trung gian\n  & Demo Streamlit",
        fc="#eef2ff", ec="#4f46e5", title_color="#312e81"
    )

    # Mũi tên nối 5 khối
    y_mid = y_box + h_box / 2
    draw_arrow(ax, 0.188, y_mid, 0.212, y_mid, color="#1b4f8c")
    draw_arrow(ax, 0.388, y_mid, 0.412, y_mid, color="#1b4f8c")
    draw_arrow(ax, 0.598, y_mid, 0.622, y_mid, color="#1b4f8c")
    draw_arrow(ax, 0.808, y_mid, 0.832, y_mid, color="#1b4f8c")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Da xuat So do Pipeline Tong the 300 DPI tai: {out_path}")


if __name__ == "__main__":
    main()
