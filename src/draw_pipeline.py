"""
Mục 1.1: Vẽ Sơ đồ Pipeline Tổng thể Hệ thống Cross-Domain v2 (300 DPI) phục vụ Báo cáo & Bảo vệ.
Phạm vi chốt: Phân loại 4 dòng Bạch cầu Đa bệnh viện bằng Physics-Based DIP v2 + ResNet50+CBAM + TTA.
Phụ trách: Lại Trọng Minh Trường (21110934)
"""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def draw_box(ax, x, y, w, h, title, body, fc, ec, title_color="#111111", title_fs=9.6, body_fs=8.3, title_pad=0.025, body_shift=0.045):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.004,rounding_size=0.016",
        facecolor=fc, edgecolor=ec, linewidth=1.8, zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h - title_pad, title,
        ha="center", va="top", fontsize=title_fs, fontweight="bold", color=title_color, zorder=4,
    )
    ax.text(
        x + w / 2, y + (h - body_shift) / 2, body,
        ha="center", va="center", fontsize=body_fs, color="#1f2937", linespacing=1.40, zorder=4,
    )


def draw_arrow(ax, x1, y1, x2, y2, color="#0f4c81", lw=2.2):
    arrow = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=7.5,head_width=4.6",
        color=color, linewidth=lw, zorder=5,
    )
    ax.add_patch(arrow)


def main():
    project_root = Path(__file__).resolve().parent.parent
    out_path = project_root / "outputs" / "figures" / "02_preprocessing" / "overall_pipeline_architecture.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(17.0, 6.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Tiêu đề chính
    ax.text(
        0.5, 0.965,
        "SƠ ĐỒ PIPELINE TỔNG THỂ HỆ THỐNG PHÂN LOẠI 4 DÒNG BẠCH CẦU ĐA BỆNH VIỆN (CROSS-DOMAIN v2)",
        ha="center", va="top", fontsize=14.2, fontweight="bold", color="#0f172a",
    )
    ax.text(
        0.5, 0.912,
        "Xử lý ảnh Chuẩn Vật lý (Physics-DIP v2: Beer–Lambert Plasma WB + Gentle Unsharp) kết hợp ResNet50+CBAM & 3× Flip TTA  •  40,155 ảnh (3 bệnh viện độc lập)",
        ha="center", va="top", fontsize=9.8, color="#475569", style="italic",
    )

    # Khung nền trên cho Pipeline chính
    ax.add_patch(FancyBboxPatch(
        (0.012, 0.255), 0.976, 0.615,
        boxstyle="round,pad=0.008,rounding_size=0.022",
        facecolor="#f8fafc", edgecolor="#3b82f6", linewidth=1.35, linestyle="--", zorder=1,
    ))
    ax.text(
        0.025, 0.850,
        "LUỒNG XỬ LÝ CHỐT ỨNG DỤNG (BẬC 3b ★)  •  4 LỚP: EOSINOPHIL • LYMPHOCYTE • MONOCYTE • NEUTROPHIL",
        fontsize=9.2, fontweight="bold", color="#1d4ed8", va="top",
    )

    y_box = 0.295
    h_box = 0.515

    # Khối 1: Đầu vào đa bệnh viện
    draw_box(
        ax, 0.022, y_box, 0.168, h_box,
        "1. ẢNH ĐẦU VÀO\nĐA BỆNH VIỆN (1.1, 2.1)",
        "Phết máu nhuộm Giemsa/Wright\n(RGB/BGR uint8, khác màu đèn)\n• PBC (TBN): 9,080 (360×363)\n• Raabin (Iran): 16,332 (575×575)\n  → Train 85% / Val 15% (25,412)\n• Matek (Đức): 14,743 (400×400)\n  → Unseen External Test (100%)",
        fc="#fffbeb", ec="#d97706", title_color="#92400e",
    )

    # Khối 2: Tiền xử lý vật lý Physics-DIP v2
    draw_box(
        ax, 0.214, y_box, 0.205, h_box,
        "2. TIỀN XỬ LÝ VẬT LÝ\nPHYSICS-DIP v2 (1.2)",
        "1) Auto Border Clean (2 ngưỡng trễ)\n   Lấp góc đen xoay; 0% chạm ảnh sạch\n2) Beer–Lambert Plasma WB (s=0.85)\n   Ước lượng nền huyết tương top-20%\n   → đồng bộ ánh sáng 3 bệnh viện\n3) Gentle Unsharp (σ=1.0, α=0.35)\n   Nét vi hạt 2–3px, giữ sáng bào tương\n4) Resize toàn khung 224×224\n   (INTER_AREA/CUBIC) + Stain-Aug",
        fc="#ecfeff", ec="#0891b2", title_color="#155e75",
    )

    # Khối 3: Học sâu chú ý ResNet50+CBAM
    draw_box(
        ax, 0.443, y_box, 0.195, h_box,
        "3. MÔ HÌNH NHẬN DẠNG\n& CẢI TIẾN (1.3, 1.4)",
        "• Backbone: ResNet50 (ImageNet V2)\n• CBAM Attention (sau layer4 2048c):\n  - Channel Attention (hạt & sắc độ)\n  - Spatial Attention (tập trung WBC)\n• CrossEntropy + Class Weights\n  + Label Smoothing (0.08)\n• AdamW (lr=2e-4) + CosineAnnealing\n• Suy luận: 3× Flip TTA + Grad-CAM",
        fc="#eff6ff", ec="#2563eb", title_color="#1e40af",
    )

    # Khối 4: Thực nghiệm & Đánh giá
    draw_box(
        ax, 0.662, y_box, 0.160, h_box,
        "4. THỰC NGHIỆM &\nĐÁNH GIÁ (2.2 – 2.5)",
        "Kiểm chứng trên 14,743 ảnh\nMatek Munich (0% rò rỉ):\n• Accuracy: 93.11%\n• Macro-F1: 90.09%\n• EOS F1: 96.64%\n• PSNR / SSIM / ΔRGB nền\n• ROC-AUC, PR-AP & FPS\n• Failure & Robustness Test",
        fc="#f0fdf4", ec="#16a34a", title_color="#166534",
    )

    # Khối 5: Đầu ra & Demo
    draw_box(
        ax, 0.846, y_box, 0.132, h_box,
        "5. ĐẦU RA &\nDEMO ỨNG DỤNG (1.5)",
        "• Dự đoán nhãn WBC\n  + Xác suất 4 lớp (%)\n• Bản đồ nhiệt Grad-CAM\n  (trên tầng CBAM)\n• Hiển thị ảnh trung gian\n  từng bước xử lý\n• Web App Streamlit\n  (Ảnh / Video / Camera)",
        fc="#f5f3ff", ec="#7c3aed", title_color="#5b21b6",
    )

    y_mid = y_box + h_box / 2
    draw_arrow(ax, 0.192, y_mid, 0.212, y_mid, color="#0f4c81")
    draw_arrow(ax, 0.421, y_mid, 0.441, y_mid, color="#0f4c81")
    draw_arrow(ax, 0.640, y_mid, 0.660, y_mid, color="#0f4c81")
    draw_arrow(ax, 0.824, y_mid, 0.844, y_mid, color="#0f4c81")

    # Dải đáy: Thang đối sánh 4 mô hình chốt của nhóm
    ax.add_patch(FancyBboxPatch(
        (0.012, 0.032), 0.976, 0.190,
        boxstyle="round,pad=0.008,rounding_size=0.018",
        facecolor="#f1f5f9", edgecolor="#64748b", linewidth=1.2, zorder=1,
    ))
    ax.text(
        0.025, 0.205,
        "THANG ĐỐI SÁNH 4 MÔ HÌNH CHỐT CROSS-DOMAIN v2 (TRÊN TẬP TEST ĐỘC LẬP MATEK MUNICH — 14,743 ẢNH):",
        fontsize=8.9, fontweight="bold", color="#334155", va="top",
    )

    stages = [
        ("Bậc 1a — ML Raw (HistGB 346-feat)", "Matek Acc: 31.85% | Macro-F1: 23.89%\n(ML cổ điển suy sụp khi lệch miền)", "#fee2e2", "#dc2626", "#991b1b"),
        ("Bậc 1b — ResNet50 Raw (Ảnh gốc)", "Matek Acc: 91.34% | Macro-F1: 87.25%\n(CNN cơ sở chưa xử lý ánh sáng)", "#fef3c7", "#d97706", "#92400e"),
        ("Bậc 2 — ResNet50 Physics-DIP", "Matek Acc: 90.86% | Macro-F1: 86.34%\n(Tham chiếu: WB + Unsharp, chưa CBAM)", "#e0f2fe", "#0284c7", "#075985"),
        ("Bậc 3b ★ — ResNet50+CBAM Physics-DIP+TTA", "Matek Acc: 93.11% | Macro-F1: 90.09%\n(+1.77% Acc, +2.84% F1, EOS F1: 96.64%)", "#dcfce7", "#15803d", "#14532d"),
    ]
    sw = 0.222
    gap = 0.020
    x0 = 0.024
    for i, (st_title, st_body, fc, ec, tc) in enumerate(stages):
        xi = x0 + i * (sw + gap)
        draw_box(
            ax, xi, 0.046, sw, 0.132, st_title, st_body, fc=fc, ec=ec, title_color=tc,
            title_fs=8.2, body_fs=7.7, title_pad=0.014, body_shift=0.036,
        )
        if i < len(stages) - 1:
            draw_arrow(ax, xi + sw + 0.002, 0.112, xi + sw + gap - 0.002, 0.112, color="#475569", lw=1.7)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Đã xuất Sơ đồ Pipeline Tổng thể Cross-Domain v2 (300 DPI) tại: {out_path}")


if __name__ == "__main__":
    main()
