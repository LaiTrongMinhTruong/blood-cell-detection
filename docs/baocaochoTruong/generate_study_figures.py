"""
Script tạo trọn bộ 6 ảnh minh họa chuyên sâu vào docs/baocaochoTruong/
để nhúng trực tiếp vào docs/bao_cao_cho_truong.md giúp Trường học & demo bảo vệ.
"""

from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def main():
    project_root = Path(__file__).resolve().parent.parent.parent
    out_dir = Path(__file__).resolve().parent
    df_train = pd.read_csv(project_root / "data" / "processed" / "train.csv")

    # Chọn 1 ảnh Eosinophil thật (có rõ hồng cầu đỏ cam + nhân tím + hạt bào tương)
    sample_path = df_train[df_train["label"] == "EOSINOPHIL"]["filepath"].iloc[0]
    img_bgr = cv2.imread(sample_path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # =========================================================================
    # 1. DEMO BILATERAL FILTER (so sánh tham số d, sigmaColor, sigmaSpace)
    # =========================================================================
    g_blur = cv2.GaussianBlur(img_bgr, (7, 7), 0)
    b_light = cv2.bilateralFilter(img_bgr, d=7, sigmaColor=25, sigmaSpace=25)
    b_std = cv2.bilateralFilter(img_bgr, d=7, sigmaColor=50, sigmaSpace=50)
    b_heavy = cv2.bilateralFilter(img_bgr, d=15, sigmaColor=120, sigmaSpace=120)

    fig, axes = plt.subplots(1, 5, figsize=(17, 3.6))
    fig.suptitle("Minh họa tác động của Bilateral Filter vs Gaussian Blur trên ảnh Eosinophil thật", fontsize=13, fontweight="bold")
    for ax, (im, title) in zip(axes, [
        (img_bgr, "1. Ảnh gốc"),
        (g_blur, "2. Gaussian (7×7)\nLàm mờ cả biên nhân"),
        (b_light, "3. Bilateral nhẹ\n(d=7, σC=25, σS=25)"),
        (b_std, "4. Bilateral chuẩn\n(d=7, σC=50, σS=50)"),
        (b_heavy, "5. Bilateral quá mạnh\n(d=15, σC=120 → bệt hạt)"),
    ]):
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_dir / "demo_bilateral_comparison.png", dpi=220)
    plt.close()

    # =========================================================================
    # 2. DEMO TÁCH RIÊNG 3 KÊNH L, A, B TRONG KHÔNG GIAN CIE-LAB
    # =========================================================================
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)

    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    fig.suptitle("Tách riêng 3 kênh L, a, b trong không gian màu CIE-Lab", fontsize=13, fontweight="bold")
    axes[0].imshow(img_rgb); axes[0].set_title("Ảnh gốc (RGB)", fontweight="bold")
    axes[1].imshow(l_ch, cmap="gray"); axes[1].set_title("Kênh L (Độ sáng 0–255)\n→ Chỉ chạy CLAHE ở đây!", fontweight="bold")
    axes[2].imshow(a_ch, cmap="RdYlGn_r"); axes[2].set_title("Kênh a (Xanh lá ↔ Đỏ/Tía)\nHồng cầu & nhân đều cao", fontweight="bold")
    axes[3].imshow(b_ch, cmap="coolwarm"); axes[3].set_title("Kênh b (Xanh dương ↔ Vàng)\nNhân tím RẤT THẤP (xanh)!", fontweight="bold")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_dir / "demo_lab_channels.png", dpi=220)
    plt.close()

    # =========================================================================
    # 3. DEMO INTER_AREA vs INTER_NEAREST (Chống răng cưa / Aliasing)
    # =========================================================================
    # Cắt vùng quanh tế bào (140x140) -> thu nhỏ xuống 48x48 bằng 2 cờ khác nhau -> phóng to lên bằng NEAREST để soi rõ pixel!
    h, w = img_rgb.shape[:2]
    crop = img_rgb[40:180, 90:230]
    down_nearest = cv2.resize(crop, (48, 48), interpolation=cv2.INTER_NEAREST)
    down_area = cv2.resize(crop, (48, 48), interpolation=cv2.INTER_AREA)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    fig.suptitle("So sánh thu nhỏ ảnh (140×140 → 48×48): INTER_NEAREST (Răng cưa) vs INTER_AREA (Chống răng cưa)", fontsize=12.5, fontweight="bold")
    axes[0].imshow(crop)
    axes[0].set_title("1. Vùng tế bào gốc (140×140)", fontweight="bold")
    axes[1].imshow(down_nearest, interpolation="nearest")
    axes[1].set_title("2. cv2.INTER_NEAREST (48×48)\nViền bậc thang răng cưa & vỡ hạt!", fontweight="bold", color="#b91c1c")
    axes[2].imshow(down_area, interpolation="nearest")
    axes[2].set_title("3. cv2.INTER_AREA (48×48)\nTrung bình vùng pixel → mượt, giữ biên!", fontweight="bold", color="#15803d")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_dir / "demo_inter_area_vs_nearest.png", dpi=220)
    plt.close()

    # =========================================================================
    # 4. DEMO TÁCH KÊNH H, S, V & XÓA HỒNG CẦU BẰNG HYBRID HSV + LAB
    # =========================================================================
    # Chọn ảnh Eosinophil thứ 2 (cái từng bị dính hồng cầu khi chỉ dùng kênh S!)
    sample_rbc_path = df_train[df_train["label"] == "EOSINOPHIL"]["filepath"].iloc[1]
    im2_bgr = cv2.imread(sample_rbc_path)
    im2_rgb = cv2.cvtColor(im2_bgr, cv2.COLOR_BGR2RGB)
    im2_bilat = cv2.bilateralFilter(im2_bgr, 7, 50, 50)
    lab2 = cv2.cvtColor(im2_bilat, cv2.COLOR_BGR2LAB)
    l2, a2, b2 = cv2.split(lab2)
    im2_enh = cv2.cvtColor(cv2.merge((cv2.createCLAHE(2.0, (8, 8)).apply(l2), a2, b2)), cv2.COLOR_LAB2BGR)

    hsv2 = cv2.cvtColor(im2_enh, cv2.COLOR_BGR2HSV)
    h2, s2, v2 = cv2.split(hsv2)
    _, _, b2_enh = cv2.split(cv2.cvtColor(im2_enh, cv2.COLOR_BGR2LAB))

    # Otsu chỉ trên kênh S (bị dính hồng cầu!)
    _, mask_s_only = cv2.threshold(cv2.GaussianBlur(s2, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Hybrid HSV + LAB (xóa sạch hồng cầu & 4 góc đen!)
    valid = cv2.erode((v2 > 35).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)), iterations=1)
    blue_excess = np.clip(128.0 - b2_enh.astype(np.float32), 0, 128) * 2.0
    purple_hue = ((h2 >= 95) & (h2 <= 168)).astype(np.float32)
    purple_map = np.clip((0.55 * s2.astype(np.float32) + 0.45 * blue_excess) * purple_hue, 0, 255).astype(np.uint8)
    purple_map = cv2.bitwise_and(purple_map, purple_map, mask=valid)
    otsu_val, mask_hybrid = cv2.threshold(cv2.GaussianBlur(purple_map, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    fig, axes = plt.subplots(2, 4, figsize=(16, 7.6))
    fig.suptitle("Tách kênh HSV và Minh họa cơ chế Xóa Hồng cầu bằng Hybrid HSV + LAB", fontsize=13.5, fontweight="bold")
    top = [
        (im2_rgb, None, "1. Ảnh gốc (Eosinophil)"),
        (h2, "hsv", "2. Kênh H (Hue: 0–179)\nTím nằm trong [95..168]"),
        (s2, "gray", "3. Kênh S (Saturation)\nNhân sáng nhưng Hồng cầu cũng sáng"),
        (v2, "gray", "4. Kênh V (Value)\n4 góc xoay có V < 35 (đen)"),
    ]
    bot = [
        (mask_s_only, "gray", "5. Otsu CHỈ dùng kênh S\n[LOI]: Dính cả đám Hồng cầu!"),
        (blue_excess, "gray", "6. Thành phần (128 - b) từ LAB\nHồng cầu bị triệt tiêu về 0!"),
        (purple_map, "gray", "7. Bản đồ Nhân tím Hybrid\nSạch bóng Hồng cầu & góc đen"),
        (mask_hybrid, "gray", f"8. Otsu trên Hybrid (T*={int(otsu_val)})\n[CHUAN]: Chỉ còn nhân WBC!"),
    ]
    for col, (im, cmap, title) in enumerate(top):
        axes[0, col].imshow(im, cmap=cmap); axes[0, col].set_title(title, fontsize=9.8, fontweight="bold"); axes[0, col].axis("off")
    for col, (im, cmap, title) in enumerate(bot):
        axes[1, col].imshow(im, cmap=cmap); axes[1, col].set_title(title, fontsize=9.8, fontweight="bold"); axes[1, col].axis("off")
    plt.tight_layout()
    plt.savefig(out_dir / "demo_hsv_and_remove_rbc.png", dpi=220)
    plt.close()

    # =========================================================================
    # 5. DEMO ĐƯỜNG CONG PHƯƠNG SAI OTSU (Giải thích cách Otsu tự tìm T*)
    # =========================================================================
    p_blur = cv2.GaussianBlur(purple_map, (5, 5), 0)
    hist = cv2.calcHist([p_blur], [0], None, [256], [0, 256]).ravel()
    prob = hist / hist.sum()
    variances = np.zeros(256)
    for t in range(1, 255):
        w0 = prob[:t].sum()
        w1 = prob[t:].sum()
        if w0 == 0 or w1 == 0:
            continue
        mu0 = (np.arange(0, t) * prob[:t]).sum() / w0
        mu1 = (np.arange(t, 256) * prob[t:]).sum() / w1
        variances[t] = w0 * w1 * ((mu0 - mu1) ** 2)
    t_star = int(np.argmax(variances))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    fig.suptitle(f"Minh họa cách Otsu quét T = 0..255 và chọn đỉnh Phương sai giữa 2 lớp (T* = {t_star})", fontsize=12.5, fontweight="bold")
    axes[0].bar(range(256), hist, color="#64748b", width=1.0)
    axes[0].set_yscale("log")
    axes[0].axvline(t_star, color="red", lw=2, ls="--", label=f"Ngưỡng tối ưu T* = {t_star}")
    axes[0].set_title("Histogram Bản đồ Nhân tím (thang log)", fontweight="bold")
    axes[0].set_xlabel("Mức xám (0–255)"); axes[0].set_ylabel("Số lượng pixel (log)"); axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].plot(range(256), variances, color="#2563eb", lw=2.2, label="Phương sai giữa 2 lớp σ²_B(T)")
    axes[1].axvline(t_star, color="red", lw=2, ls="--", label=f"Đỉnh cực đại tại T* = {t_star}")
    axes[1].scatter([t_star], [variances[t_star]], color="red", s=60, zorder=5)
    axes[1].set_title("Hàm mục tiêu Otsu σ²_B(T) đạt cực đại tại T*", fontweight="bold")
    axes[1].set_xlabel("Ngưỡng thử T (0–255)"); axes[1].set_ylabel("σ²_B(T)"); axes[1].legend(); axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "demo_otsu_variance_curve.png", dpi=220)
    plt.close()

    # =========================================================================
    # 6. DEMO NGOẠI LỆ OTSU (if otsu_val < 30) TRÊN ẢNH NỀN TRỐNG KHÔNG CÓ BẠCH CẦU
    # =========================================================================
    np.random.seed(7)
    empty_purple_map = np.random.randint(0, 14, (240, 320), dtype=np.uint8)  # Nền trống, chỉ có nhiễu li ti 0..13
    t_bad, mask_bad = cv2.threshold(empty_purple_map, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, mask_fixed = cv2.threshold(empty_purple_map, 30, 255, cv2.THRESH_BINARY)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    fig.suptitle("Minh họa Ngoại lệ Otsu trên ảnh trống (Không có Bạch cầu) & Cách chặn if otsu_val < 30", fontsize=12.5, fontweight="bold")
    axes[0].imshow(empty_purple_map, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("1. Ảnh trống (chỉ có nhiễu 0–13)\nMắt nhìn tối om (không có tế bào)", fontweight="bold")
    axes[1].imshow(mask_bad, cmap="gray")
    axes[1].set_title(f"2. Otsu trần trụi (ép T* = {int(t_bad)})\n[LOI]: Chia đôi nền → 50% nhiễu trắng!", fontweight="bold", color="#b91c1c")
    axes[2].imshow(mask_fixed, cmap="gray")
    axes[2].set_title("3. Có chặn if otsu_val < 30 → dùng 30\n[AN TOAN]: Sạch nền, không báo ảo!", fontweight="bold", color="#15803d")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_dir / "demo_otsu_empty_exception.png", dpi=220)
    plt.close()

    print(f"Da tao xong 6 anh minh hoa hoc tap tai: {out_dir}")


if __name__ == "__main__":
    main()
