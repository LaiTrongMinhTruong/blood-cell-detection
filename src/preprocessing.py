"""
Mục 1.2: Module Tiền xử lý & Tăng cường ảnh Chuẩn Vật lý (Physics-DIP v2 & Data Augmentation)
Phụ trách: Lại Trọng Minh Trường (21110934)

Đồng bộ hoàn toàn với Pipeline Cross-Domain v2 chốt ứng dụng (`src/adaptive_preprocessing.py`):
  1. Auto Border Clean (2 ngưỡng trễ Hysteresis) — khử góc đen xoay, 0% chạm ảnh sạch.
  2. Beer–Lambert Plasma White Balance — ước lượng nguồn sáng đèn kính hiển vi từ top-20% nền huyết tương
     (S ≤ 35, V ≥ P80) để đồng bộ ánh sáng 3 bệnh viện mà bảo toàn tương phản bào tương Monocyte/Eosinophil.
  3. Gentle Unsharp Masking (σ = 1.0, α = 0.35) — làm nét vi hạt bào tương 2–3px mà không làm tối nền như CLAHE.
  4. Full-Frame Resize 224×224 (INTER_AREA khi thu nhỏ, INTER_CUBIC khi phóng to) + Chuẩn hóa ImageNet.
  5. Stain-Aware Data Augmentation đúng tham số huấn luyện v2 (Flip, Rotate ±20°, ColorJitter nhẹ, không đổi Hue mạnh).
  6. Giữ các kỹ thuật đối chứng (Gaussian, Median, Bilateral, Global HE, CLAHE, Reinhard v1) để chứng minh
     trực quan lý do lựa chọn Physics-DIP v2.
"""

from pathlib import Path
import sys
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.adaptive_preprocessing import (
    auto_clean_borders,
    extract_adaptive_cnn_roi,
    extract_basic_dip_roi,
    extract_physics_dip_cnn_img,
    gentle_unsharp_mask,
    plasma_white_balance,
    reinhard_color_normalize,
)


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def denoise_image(img_bgr: np.ndarray, method: str = "bilateral") -> np.ndarray:
    """Các bộ lọc khử nhiễu đối chứng: Gaussian Blur, Median Filter, Bilateral Filter."""
    if method == "gaussian":
        return cv2.GaussianBlur(img_bgr, (5, 5), 0)
    if method == "median":
        return cv2.medianBlur(img_bgr, 5)
    if method == "bilateral":
        return cv2.bilateralFilter(img_bgr, d=7, sigmaColor=50, sigmaSpace=50)
    return img_bgr.copy()


def apply_global_he_lab(img_bgr: np.ndarray) -> np.ndarray:
    """Cân bằng Histogram toàn cục trên kênh L* (đối chứng với CLAHE & Physics-DIP v2)."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_eq = cv2.equalizeHist(l_ch)
    return cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def apply_clahe_lab(img_bgr: np.ndarray, clip_limit: float = 2.0, tile_grid_size=(8, 8)) -> np.ndarray:
    """Cân bằng tương phản cục bộ (CLAHE) trên kênh L* (dùng trong v1 Basic DIP để đối chứng)."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge((l_enhanced, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def resize_and_normalize(img_bgr: np.ndarray, size=(224, 224)) -> np.ndarray:
    """Resize thích ứng (INTER_AREA khi thu nhỏ, INTER_CUBIC khi phóng to) và chuẩn hóa ImageNet."""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    interp = cv2.INTER_AREA if min(img_rgb.shape[:2]) > min(size) else cv2.INTER_CUBIC
    img_resized = cv2.resize(img_rgb, size, interpolation=interp)
    img_float = img_resized.astype(np.float32) / 255.0
    return (img_float - IMAGENET_MEAN) / IMAGENET_STD


def preprocess_image(
    img_bgr: np.ndarray,
    mode: str = "physics_dip",
    out_size: int = 224,
    wb_strength: float = 0.85,
    sharpen_amount: float = 0.35,
) -> np.ndarray:
    """
    Hàm tiền xử lý chính của dự án:
      - mode='physics_dip' (Mặc định — Bản chốt v2): Auto Border Clean -> Beer–Lambert Plasma WB
        -> Gentle Unsharp Masking -> Resize toàn khung 224×224.
      - mode='basic_dip' (Đối chứng v1): Bilateral -> CLAHE kênh L*.
    """
    if mode == "physics_dip":
        return extract_physics_dip_cnn_img(
            img_bgr, out_size=out_size, wb_strength=wb_strength, sharpen_amount=sharpen_amount
        )
    out = denoise_image(img_bgr, method="bilateral")
    return apply_clahe_lab(out, clip_limit=2.0, tile_grid_size=(8, 8))


def extract_plasma_bg_mask(img_bgr: np.ndarray, valid_mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Trích mặt nạ top-20% nền huyết tương (V >= P80 & S <= max(P35, 35)) và màu trung vị RGB."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    s_ch, v_ch = hsv[:, :, 1], hsv[:, :, 2]
    if valid_mask is not None and np.any(valid_mask > 0):
        v_th = np.percentile(v_ch[valid_mask > 0], 80)
        s_th = np.percentile(s_ch[valid_mask > 0], 35)
        bg_mask = (valid_mask > 0) & (v_ch >= v_th) & (s_ch <= max(float(s_th), 35.0))
        if np.count_nonzero(bg_mask) < 50:
            bg_mask = (valid_mask > 0) & (v_ch >= np.percentile(v_ch[valid_mask > 0], 85))
    else:
        v_th = np.percentile(v_ch, 80)
        s_th = np.percentile(s_ch, 35)
        bg_mask = (v_ch >= v_th) & (s_ch <= max(float(s_th), 35.0))
        if np.count_nonzero(bg_mask) < 50:
            bg_mask = v_ch >= np.percentile(v_ch, 85)
    med_bgr = np.median(img_bgr[bg_mask], axis=0).astype(np.float32)
    return bg_mask, med_bgr[::-1]


def simulate_stain_augmentations(img_bgr: np.ndarray) -> dict[str, np.ndarray]:
    """
    Minh họa đúng bộ Stain-Aware Augmentation dùng khi huấn luyện Bậc 3b v2 (`STAIN_TF`):
      - NÊN dùng: Lật ngang/dọc, Xoay ±20°, ColorJitter nhẹ (brightness/contrast/sat ±18%, hue ±0.04).
      - TRÁNH dùng: Đổi mạnh sắc độ Hue (±0.35) làm biến dạng màu hạt đỏ-cam Eosinophil!
    """
    h, w = img_bgr.shape[:2]
    center = (w // 2, h // 2)

    flip_hv = cv2.flip(img_bgr, -1)
    rot_20 = cv2.warpAffine(
        img_bgr, cv2.getRotationMatrix2D(center, angle=20, scale=1.0), (w, h), borderMode=cv2.BORDER_REFLECT_101
    )

    # Stain jitter nhẹ (tương đương ColorJitter(0.18, 0.18, 0.18, 0.04))
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv_mild = hsv.copy()
    hsv_mild[:, :, 0] = (hsv_mild[:, :, 0] + 6.0) % 180.0  # ~0.033 hue shift
    hsv_mild[:, :, 1] = np.clip(hsv_mild[:, :, 1] * 1.15, 0, 255)
    hsv_mild[:, :, 2] = np.clip(hsv_mild[:, :, 2] * 0.92, 0, 255)
    stain_mild = cv2.cvtColor(hsv_mild.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # Phản ví dụ: Hue shift quá mạnh làm sai màu thuốc nhuộm Giemsa
    hsv_bad = hsv.copy()
    hsv_bad[:, :, 0] = (hsv_bad[:, :, 0] + 62.0) % 180.0
    bad_hue = cv2.cvtColor(hsv_bad.astype(np.uint8), cv2.COLOR_HSV2BGR)

    return {
        "A. Lật H+V (Flip p=0.5)": flip_hv,
        "B. Xoay +20° (RandomRotation)": rot_20,
        "C. Stain Jitter nhẹ (hue≤0.04 ✓)": stain_mild,
        "D. Hue Shift quá mạnh (✕ SAI Y KHOA)": bad_hue,
    }


def _pick_sample(df: pd.DataFrame, source: str, label: str, idx: int = 0) -> np.ndarray:
    sub = df[(df["source"] == source) & (df["label"] == label)]
    path = sub.iloc[min(idx, len(sub) - 1)]["filepath"]
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Không đọc được ảnh mẫu: {path}")
    return img


def generate_preprocessing_report_figures():
    """Xuất trọn bộ 3 hình minh họa 300 DPI Mục 1.2 khớp hoàn toàn với Physics-DIP v2."""
    df_train = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "crossdomain_train.csv")
    df_test = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "crossdomain_test_matek.csv")
    df_all = pd.concat([df_train, df_test], ignore_index=True)

    fig_dir = PROJECT_ROOT / "outputs" / "figures" / "02_preprocessing"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # HÌNH 1: Từng bước Physics-DIP v2 trên cả 3 Bệnh viện (PBC, Raabin, Matek)
    # =========================================================================
    samples = [
        ("PBC (Train)", "MONOCYTE", _pick_sample(df_all, "PBC", "MONOCYTE", 0)),
        ("Raabin (Train)", "MONOCYTE", _pick_sample(df_all, "Raabin", "MONOCYTE", 0)),
        ("Matek (Unseen Test)", "MONOCYTE", _pick_sample(df_all, "Matek", "MONOCYTE", 0)),
    ]

    fig, axes = plt.subplots(3, 5, figsize=(16.5, 10.0))
    fig.suptitle(
        "Minh họa chi tiết 4 bước Pipeline Tiền xử lý Chuẩn Vật lý (Physics-DIP v2) trên 3 Bệnh viện Độc lập",
        fontsize=13.5,
        fontweight="bold",
    )
    col_titles = [
        "1. Ảnh gốc (Raw)",
        "2. Vùng nền huyết tương\n(Top 20% V, S ≤ 35)",
        "3. Beer–Lambert Plasma WB\n(strength = 0.85)",
        "4. Gentle Unsharp Mask\n(σ = 1.0, α = 0.35)",
        "5. Đầu ra Physics-DIP v2\n(Full-Frame 224×224)",
    ]
    for r, (src_lbl, cls_lbl, img_bgr) in enumerate(samples):
        h0, w0 = img_bgr.shape[:2]
        cleaned, bmask = auto_clean_borders(img_bgr)
        valid_mask = cv2.bitwise_not(bmask)
        bg_mask, rgb_raw = extract_plasma_bg_mask(cleaned, valid_mask)

        # Overlay màu xanh ngọc lên vùng nền huyết tương được chọn để ước lượng I_0
        overlay = cleaned.copy()
        overlay[bg_mask] = (0.45 * overlay[bg_mask] + 0.55 * np.array([210, 235, 60])).astype(np.uint8)

        wb = plasma_white_balance(cleaned, strength=0.85, valid_mask=valid_mask)
        _, rgb_wb = extract_plasma_bg_mask(wb, valid_mask)
        sharp = gentle_unsharp_mask(wb, sigma=1.0, amount=0.35)
        final_224 = extract_physics_dip_cnn_img(img_bgr, out_size=224, wb_strength=0.85, sharpen_amount=0.35)

        pics = [
            (img_bgr, f"Nền RGB: ({rgb_raw[0]:.0f},{rgb_raw[1]:.0f},{rgb_raw[2]:.0f})"),
            (overlay, f"Tỉ lệ nền mẫu: {bg_mask.mean()*100:.1f}%"),
            (wb, f"Nền RGB: ({rgb_wb[0]:.0f},{rgb_wb[1]:.0f},{rgb_wb[2]:.0f})"),
            (sharp, "Tăng nét vi hạt 2–3px"),
            (final_224, f"{w0}×{h0} → 224×224"),
        ]
        for c, (pic, sub_txt) in enumerate(pics):
            ax = axes[r, c]
            ax.imshow(cv2.cvtColor(pic, cv2.COLOR_BGR2RGB))
            if r == 0:
                ax.set_title(col_titles[c], fontsize=10.2, fontweight="bold")
            ax.set_xlabel(sub_txt, fontsize=8.8, color="#334155")
            if c == 0:
                ax.set_ylabel(f"{src_lbl}\n{cls_lbl} ({w0}×{h0})", fontsize=9.5, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

    plt.tight_layout()
    plt.savefig(fig_dir / "v2_step_by_step_3hospitals.png", dpi=300, bbox_inches="tight")
    plt.close()

    # =========================================================================
    # HÌNH 2: Đối chứng trực quan v1 (Global HE, Bilateral+CLAHE, Reinhard) vs v2
    # =========================================================================
    im_mono = _pick_sample(df_all, "Matek", "MONOCYTE", 1)
    im_eos = _pick_sample(df_all, "Matek", "EOSINOPHIL", 0)

    def make_variants(im):
        v_raw = cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA)
        v_he = cv2.resize(apply_global_he_lab(im), (224, 224), interpolation=cv2.INTER_AREA)
        v_v1_basic = extract_basic_dip_roi(im, crop_size=224, clip_limit=2.0)
        v_v1_reinh = extract_adaptive_cnn_roi(im, crop_size=224, light_clahe=True)
        v_v2_phys = extract_physics_dip_cnn_img(im, out_size=224, wb_strength=0.85, sharpen_amount=0.35)
        return [v_raw, v_he, v_v1_basic, v_v1_reinh, v_v2_phys]

    mono_vars = make_variants(im_mono)
    eos_vars = make_variants(im_eos)
    var_titles = [
        "1. Ảnh gốc Raw\n(Matek Unseen)",
        "2. Global HE (L*)\n(Nổ nhiễu, tối nền)",
        "3. v1 Basic DIP\n(Bilateral+CLAHE+ROI)\n[87.70% Acc]",
        "4. v1 Adaptive\n(Reinhard+CLAHE+ROI)\n[88.03% Acc]",
        "5. v2 Physics-DIP ★\n(Beer–Lambert WB+Unsharp)\n[93.11% Acc]",
    ]

    fig, axes = plt.subplots(3, 5, figsize=(16.8, 10.2))
    fig.suptitle(
        "Đối chứng Trực quan & Histogram Kênh L*: Vì sao loại bỏ v1 (CLAHE / Reinhard) để chốt Physics-DIP v2",
        fontsize=13.2,
        fontweight="bold",
    )
    for col in range(5):
        # Row 0: MONOCYTE
        axes[0, col].imshow(cv2.cvtColor(mono_vars[col], cv2.COLOR_BGR2RGB))
        axes[0, col].set_title(var_titles[col], fontsize=9.8, fontweight="bold", color="#0f766e" if col == 4 else "#1e293b")
        if col == 0:
            axes[0, col].set_ylabel("Matek MONOCYTE\n(Bào tương rộng nhạt)", fontsize=9.5, fontweight="bold")
        axes[0, col].set_xticks([])
        axes[0, col].set_yticks([])

        # Row 1: Histogram kênh L* của ảnh MONOCYTE
        l_ch = cv2.cvtColor(mono_vars[col], cv2.COLOR_BGR2LAB)[:, :, 0]
        hist_col = "#0d9488" if col == 4 else "#3b82f6"
        axes[1, col].hist(l_ch.ravel(), bins=48, range=(0, 255), color=hist_col, alpha=0.85)
        axes[1, col].axvline(float(l_ch.mean()), color="#dc2626", ls="--", lw=1.3, label=f"μ={l_ch.mean():.1f}")
        axes[1, col].set_xlim(0, 255)
        axes[1, col].legend(loc="upper left", fontsize=8.2)
        axes[1, col].grid(True, alpha=0.25)
        if col == 0:
            axes[1, col].set_ylabel("Histogram kênh L*\n(MONOCYTE)", fontsize=9.2, fontweight="bold")
        axes[1, col].set_xlabel("Độ sáng L* (0–255)", fontsize=8.5)

        # Row 2: EOSINOPHIL
        axes[2, col].imshow(cv2.cvtColor(eos_vars[col], cv2.COLOR_BGR2RGB))
        if col == 0:
            axes[2, col].set_ylabel("Matek EOSINOPHIL\n(Hạt đỏ-cam đặc trưng)", fontsize=9.5, fontweight="bold")
        axes[2, col].set_xticks([])
        axes[2, col].set_yticks([])

    plt.tight_layout()
    plt.savefig(fig_dir / "v2_preprocessing_comparison_v1_vs_v2.png", dpi=300, bbox_inches="tight")
    plt.close()

    # =========================================================================
    # HÌNH 3: Nội suy INTER_AREA vs INTER_NEAREST, Auto Border Clean & Stain-Aug
    # =========================================================================
    im_raabin = _pick_sample(df_all, "Raabin", "EOSINOPHIL", 0)
    phys_raabin = extract_physics_dip_cnn_img(im_raabin, out_size=224, wb_strength=0.85, sharpen_amount=0.35)

    # So sánh zoom vùng trung tâm khi thu nhỏ 575×575 -> 224×224
    r_nearest = cv2.resize(im_raabin, (224, 224), interpolation=cv2.INTER_NEAREST)
    r_area = cv2.resize(im_raabin, (224, 224), interpolation=cv2.INTER_AREA)
    zoom_near = r_nearest[62:162, 62:162]
    zoom_area = r_area[62:162, 62:162]

    # Minh họa Auto Border Clean trên ảnh có góc đen xoay (mô phỏng góc xoay 18°)
    h_r, w_r = im_raabin.shape[:2]
    rot_black = cv2.warpAffine(
        im_raabin, cv2.getRotationMatrix2D((w_r // 2, h_r // 2), 18, 1.0), (w_r, h_r), borderValue=(0, 0, 0)
    )
    rot_cleaned, _ = auto_clean_borders(rot_black)

    aug_samples = simulate_stain_augmentations(phys_raabin)

    fig, axes = plt.subplots(2, 4, figsize=(15.4, 8.8))
    fig.suptitle(
        "Minh họa Nội suy Thu nhỏ (INTER_AREA), Khử góc đen 2 ngưỡng trễ & Stain-Aware Augmentation (v2)",
        fontsize=13.2,
        fontweight="bold",
        y=0.97,
    )

    top_items = [
        (zoom_near, "1. INTER_NEAREST (Zoom 100×100)\nRăng cưa, vỡ vi hạt bào tương"),
        (zoom_area, "2. INTER_AREA (Zoom 100×100) ✓\nTrung bình vùng, chống aliasing"),
        (rot_black, "3. Ảnh có 4 góc đen xoay\n(V ≤ 55 + dải chuyển tiếp)"),
        (rot_cleaned, "4. Sau Auto Border Clean ✓\nLấp nền huyết tương P75"),
    ]
    for c, (im, title) in enumerate(top_items):
        axes[0, c].imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        axes[0, c].set_title(title, fontsize=9.5, fontweight="bold", pad=8)
        axes[0, c].axis("off")

    for c, (title, im) in enumerate(aug_samples.items()):
        axes[1, c].imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        axes[1, c].set_title(title, fontsize=9.5, fontweight="bold", pad=8, color="#b91c1c" if "SAI" in title else "#1e293b")
        axes[1, c].axis("off")

    fig.subplots_adjust(left=0.02, right=0.98, top=0.87, bottom=0.02, hspace=0.22, wspace=0.08)
    plt.savefig(fig_dir / "v2_interpolation_and_augmentation.png", dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Đã xuất trọn bộ 3 hình minh họa Mục 1.2 (Physics-DIP v2, 300 DPI) tại: {fig_dir}")


if __name__ == "__main__":
    generate_preprocessing_report_figures()
