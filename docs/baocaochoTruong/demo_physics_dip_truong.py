"""
Demo Tương tác Trực tiếp khi Bảo vệ Đồ án (Mục 1.2 & 2.2 — Lại Trọng Minh Trường)
So sánh trực quan theo thời gian thực giữa:
  - Ảnh gốc (Raw) từ 3 bệnh viện độc lập: PBC Barcelona, Raabin-WBC, Matek Munich AML-LMU
  - Vùng nền huyết tương Top-20% (ước lượng cường độ đèn I_0 theo định luật Beer–Lambert)
  - Beer–Lambert Plasma White Balance (tùy chỉnh thanh trượt `wb_strength`)
  - Physics-DIP v2 Chốt (WB + Gentle Unsharp Masking — tùy chỉnh `sharpen_amount`, `sigma`)
  - Đối chứng v1 (Bilateral + CLAHE 2.0 / Reinhard)
  - Biểu đồ Histogram kênh L* chồng lớp & chỉ số PSNR / SSIM / Nền huyết tương RGB cập nhật trực tiếp!

Cách chạy khi báo cáo với giảng viên:
  source .venv/bin/activate
  python docs/baocaochoTruong/demo_physics_dip_truong.py

Kiểm thử không cần màn hình (xuất ảnh kiểm tra):
  python docs/baocaochoTruong/demo_physics_dip_truong.py --headless-check
"""

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from src.adaptive_preprocessing import (
    auto_clean_borders,
    gentle_unsharp_mask,
    plasma_white_balance,
    reinhard_color_normalize,
)
from src.dl_models import load_reinhard_ref_stats
from src.preprocessing import apply_clahe_lab, denoise_image, extract_plasma_bg_mask


WBC_CLASSES = ["MONOCYTE", "EOSINOPHIL", "LYMPHOCYTE", "NEUTROPHIL"]
HOSPITALS = ["PBC", "Raabin", "Matek"]


def load_sample_catalog() -> dict[tuple[str, str], np.ndarray]:
    df_tr = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "crossdomain_train.csv")
    df_te = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "crossdomain_test_matek.csv")
    df_all = pd.concat([df_tr, df_te], ignore_index=True)
    catalog = {}
    for src in HOSPITALS:
        for cls in WBC_CLASSES:
            sub = df_all[(df_all["source"] == src) & (df_all["label"] == cls)]
            if len(sub) > 0:
                im = cv2.imread(sub.iloc[0]["filepath"])
                if im is not None:
                    catalog[(src, cls)] = im
    return catalog


def compute_views(img_bgr: np.ndarray, wb_strength: float, sharpen_amount: float, sigma: float, ref_stats: dict):
    ref_224 = cv2.resize(img_bgr, (224, 224), interpolation=cv2.INTER_AREA if min(img_bgr.shape[:2]) > 224 else cv2.INTER_CUBIC)
    cleaned, bmask = auto_clean_borders(img_bgr)
    valid = cv2.bitwise_not(bmask)
    bg_mask, rgb_raw = extract_plasma_bg_mask(cleaned, valid)

    bg_vis = cleaned.copy()
    bg_vis[bg_mask] = (0.45 * bg_vis[bg_mask] + 0.55 * np.array([210, 235, 60])).astype(np.uint8)
    bg_vis = cv2.resize(bg_vis, (224, 224), interpolation=cv2.INTER_AREA)

    wb = plasma_white_balance(cleaned, strength=wb_strength, valid_mask=valid)
    _, rgb_wb = extract_plasma_bg_mask(wb, valid)
    gain_rgb = np.clip(np.array([228.0, 232.0, 238.0]) / np.maximum(rgb_raw, 30.0), 0.75, 1.35)
    wb_224 = cv2.resize(wb, (224, 224), interpolation=cv2.INTER_AREA)

    phys = gentle_unsharp_mask(wb, sigma=sigma, amount=sharpen_amount) if sharpen_amount > 0 else wb.copy()
    phys_224 = cv2.resize(phys, (224, 224), interpolation=cv2.INTER_AREA)

    v1_clahe = cv2.resize(apply_clahe_lab(denoise_image(cleaned, "bilateral"), clip_limit=2.0), (224, 224), interpolation=cv2.INTER_AREA)
    v1_reinh = cv2.resize(apply_clahe_lab(reinhard_color_normalize(cleaned, ref_stats=ref_stats, strength=0.85), clip_limit=1.5), (224, 224), interpolation=cv2.INTER_AREA)

    psnr_v2 = peak_signal_noise_ratio(ref_224, phys_224, data_range=255)
    ssim_v2 = structural_similarity(ref_224, phys_224, channel_axis=2, data_range=255)
    psnr_v1 = peak_signal_noise_ratio(ref_224, v1_clahe, data_range=255)
    ssim_v1 = structural_similarity(ref_224, v1_clahe, channel_axis=2, data_range=255)

    return {
        "raw": ref_224,
        "bg_vis": bg_vis,
        "wb": wb_224,
        "phys": phys_224,
        "v1_clahe": v1_clahe,
        "v1_reinh": v1_reinh,
        "rgb_raw": rgb_raw,
        "rgb_wb": rgb_wb,
        "gain_rgb": gain_rgb,
        "psnr_v2": psnr_v2,
        "ssim_v2": ssim_v2,
        "psnr_v1": psnr_v1,
        "ssim_v1": ssim_v1,
    }


def main():
    parser = argparse.ArgumentParser(description="Demo tương tác Physics-DIP v2 vs v1 (Mục 1.2 — Trường).")
    parser.add_argument("--headless-check", action="store_true", help="Chạy kiểm thử không cần GUI và thoát.")
    parser.add_argument("--save-snapshot", type=str, default=None, help="Lưu ảnh chụp giao diện khi chạy headless.")
    args = parser.parse_args()

    if args.headless_check:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button, RadioButtons, Slider

    catalog = load_sample_catalog()
    ref_stats = load_reinhard_ref_stats()
    state = {"src": "Raabin", "cls": "MONOCYTE", "wb": 0.85, "amount": 0.35, "sigma": 1.0}

    fig = plt.figure(figsize=(15.5, 8.8))
    fig.canvas.manager.set_window_title("Demo Trực quan Physics-DIP v2 vs v1 — Lại Trọng Minh Trường")
    fig.suptitle(
        "DEMO TƯƠNG TÁC MỤC 1.2: BEER–LAMBERT PLASMA WHITE BALANCE + GENTLE UNSHARP (v2) vs CLAHE / REINHARD (v1)",
        fontsize=12.5,
        fontweight="bold",
        y=0.97,
    )

    # 6 ô hiển thị (2 hàng × 3 cột) bên phải, bảng điều khiển bên trái
    axes = [
        fig.add_axes([0.22, 0.54, 0.225, 0.34]),
        fig.add_axes([0.475, 0.54, 0.225, 0.34]),
        fig.add_axes([0.73, 0.54, 0.24, 0.34]),
        fig.add_axes([0.22, 0.12, 0.225, 0.33]),
        fig.add_axes([0.475, 0.12, 0.225, 0.33]),
        fig.add_axes([0.73, 0.12, 0.24, 0.33]),
    ]

    ax_radio_src = fig.add_axes([0.02, 0.70, 0.155, 0.17], facecolor="#f8fafc")
    ax_radio_cls = fig.add_axes([0.02, 0.45, 0.155, 0.21], facecolor="#f8fafc")
    ax_sl_wb = fig.add_axes([0.02, 0.34, 0.125, 0.032])
    ax_sl_amt = fig.add_axes([0.02, 0.25, 0.125, 0.032])
    ax_sl_sig = fig.add_axes([0.02, 0.16, 0.125, 0.032])
    ax_btn_reset = fig.add_axes([0.02, 0.08, 0.155, 0.045])

    ax_radio_src.set_title("Bệnh viện (Domain)", fontsize=9.5, fontweight="bold")
    ax_radio_cls.set_title("Dòng Bạch cầu", fontsize=9.5, fontweight="bold")
    ax_sl_wb.set_title("WB strength (s)", loc="left", fontsize=9.2, fontweight="bold", pad=4)
    ax_sl_amt.set_title("Unsharp amount (α)", loc="left", fontsize=9.2, fontweight="bold", pad=4)
    ax_sl_sig.set_title("Gaussian sigma (σ)", loc="left", fontsize=9.2, fontweight="bold", pad=4)

    radio_src = RadioButtons(ax_radio_src, HOSPITALS, active=HOSPITALS.index(state["src"]))
    radio_cls = RadioButtons(ax_radio_cls, WBC_CLASSES, active=WBC_CLASSES.index(state["cls"]))
    sl_wb = Slider(ax_sl_wb, "", 0.0, 1.0, valinit=state["wb"], valstep=0.05, valfmt="%.2f")
    sl_amt = Slider(ax_sl_amt, "", 0.0, 1.2, valinit=state["amount"], valstep=0.05, valfmt="%.2f")
    sl_sig = Slider(ax_sl_sig, "", 0.5, 2.5, valinit=state["sigma"], valstep=0.1, valfmt="%.1f")
    btn_reset = Button(ax_btn_reset, "Mặc định v2 (0.85 / 0.35 / 1.0)")

    def redraw(_=None):
        im = catalog[(state["src"], state["cls"])]
        v = compute_views(im, state["wb"], state["amount"], state["sigma"], ref_stats)

        for ax in axes:
            ax.clear()

        r0, g0, b0 = v["rgb_raw"]
        r1, g1, b1 = v["rgb_wb"]
        gr, gg, gb = v["gain_rgb"]

        axes[0].imshow(cv2.cvtColor(v["raw"], cv2.COLOR_BGR2RGB))
        axes[0].set_title(f"1. Ảnh gốc ({state['src']} — {state['cls']})\nNền RGB: ({r0:.0f}, {g0:.0f}, {b0:.0f})", fontsize=9.5, fontweight="bold")
        axes[0].axis("off")

        axes[1].imshow(cv2.cvtColor(v["bg_vis"], cv2.COLOR_BGR2RGB))
        axes[1].set_title(f"2. Mặt nạ nền huyết tương (I_0)\nGain Beer–Lambert: ({gr:.2f}, {gg:.2f}, {gb:.2f})", fontsize=9.5, fontweight="bold")
        axes[1].axis("off")

        axes[2].imshow(cv2.cvtColor(v["phys"], cv2.COLOR_BGR2RGB))
        axes[2].set_title(
            f"3. v2 Physics-DIP ★ (s={state['wb']:.2f}, α={state['amount']:.2f})\n"
            f"Nền: ({r1:.0f},{g1:.0f},{b1:.0f}) | PSNR={v['psnr_v2']:.1f}dB | SSIM={v['ssim_v2']:.3f}",
            fontsize=9.3, fontweight="bold", color="#0f766e",
        )
        axes[2].axis("off")

        axes[3].imshow(cv2.cvtColor(v["v1_clahe"], cv2.COLOR_BGR2RGB))
        axes[3].set_title(
            f"4. Đối chứng v1 Basic (Bilateral+CLAHE 2.0)\nPSNR={v['psnr_v1']:.1f}dB | SSIM={v['ssim_v1']:.3f}",
            fontsize=9.3, fontweight="bold", color="#b45309",
        )
        axes[3].axis("off")

        axes[4].imshow(cv2.cvtColor(v["v1_reinh"], cv2.COLOR_BGR2RGB))
        axes[4].set_title("5. Đối chứng v1 Adaptive (Reinhard+CLAHE)\n(Dễ làm lệch sáng bào tương Monocyte)", fontsize=9.3, fontweight="bold", color="#b45309")
        axes[4].axis("off")

        l_raw = cv2.cvtColor(v["raw"], cv2.COLOR_BGR2LAB)[:, :, 0].ravel()
        l_v1 = cv2.cvtColor(v["v1_clahe"], cv2.COLOR_BGR2LAB)[:, :, 0].ravel()
        l_v2 = cv2.cvtColor(v["phys"], cv2.COLOR_BGR2LAB)[:, :, 0].ravel()
        axes[5].hist(l_raw, bins=48, range=(0, 255), alpha=0.40, color="#64748b", label=f"Raw (μ={l_raw.mean():.1f})")
        axes[5].hist(l_v1, bins=48, range=(0, 255), alpha=0.45, color="#f59e0b", label=f"v1 CLAHE (μ={l_v1.mean():.1f})")
        axes[5].hist(l_v2, bins=48, range=(0, 255), alpha=0.55, color="#0d9488", label=f"v2 Physics-DIP (μ={l_v2.mean():.1f})")
        axes[5].set_title("6. So sánh Histogram kênh L* (Độ sáng)", fontsize=9.5, fontweight="bold")
        axes[5].set_xlabel("Kênh L* (0–255)", fontsize=8.5)
        axes[5].set_ylabel("Số pixel", fontsize=8.5)
        axes[5].legend(loc="upper left", fontsize=8.0)
        axes[5].grid(True, alpha=0.25)

        fig.canvas.draw_idle()

    def on_src(val):
        state["src"] = val
        redraw()

    def on_cls(val):
        state["cls"] = val
        redraw()

    def on_wb(val):
        state["wb"] = float(val)
        redraw()

    def on_amt(val):
        state["amount"] = float(val)
        redraw()

    def on_sig(val):
        state["sigma"] = float(val)
        redraw()

    def on_reset(_):
        sl_wb.reset()
        sl_amt.reset()
        sl_sig.reset()

    radio_src.on_clicked(on_src)
    radio_cls.on_clicked(on_cls)
    sl_wb.on_changed(on_wb)
    sl_amt.on_changed(on_amt)
    sl_sig.on_changed(on_sig)
    btn_reset.on_clicked(on_reset)

    redraw()
    if args.headless_check:
        if args.save_snapshot:
            fig.savefig(args.save_snapshot, dpi=150)
        print("Headless check OK: demo_physics_dip_truong.py dựng đủ 6 khung & thông số trực tiếp!")
        plt.close(fig)
        return
    plt.show()


if __name__ == "__main__":
    main()
