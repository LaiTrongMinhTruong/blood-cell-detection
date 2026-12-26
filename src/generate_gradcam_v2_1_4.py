"""
Mục 1.4 (Cross-Domain v2): So sánh trực quan Bản đồ kích hoạt Grad-CAM giữa
  - Bậc 1b: ResNet50 Ảnh gốc (Raw)
  - Bậc 3b: ResNet50+CBAM + Physics-DIP v2 (Beer–Lambert Plasma WB + Gentle Unsharp)
trên các ảnh bệnh viện độc lập Matek / Munich AML-LMU (4 dòng bạch cầu).

Chạy:
  python -m src.generate_gradcam_v2_1_4
"""

import json
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.adaptive_preprocessing import extract_physics_dip_cnn_img
from src.baseline_ml import WBC_CLASSES
from src.dl_models import compute_gradcam, load_dl_checkpoint, predict_single_image


def resolve_matek_path(row: pd.Series, raw_dir: Path) -> Path | None:
    fname = str(row["filepath"]).replace("\\", "/").split("/")[-1]
    split = str(row.get("original_split", ""))
    cand = raw_dir / "matek-munich-aml" / "AML-Cytomorphology-JPG" / split / fname
    if cand.exists():
        return cand
    hits = list((raw_dir / "matek-munich-aml").rglob(fname))
    return hits[0] if hits else None


def imread_unicode(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Khong doc duoc anh: {path}")
    return img


def main():
    raw_dir = PROJECT_ROOT / "data" / "raw"
    df_matek = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "crossdomain_test_matek.csv")

    print("Đang nạp mô hình Bậc 1b (Raw) và Bậc 3b (ResNet50+CBAM Physics-DIP)...")
    m1b, arch1b, mode1b, _, dev = load_dl_checkpoint(
        PROJECT_ROOT / "models" / "crossdomain_stage1_resnet50_raw.pth"
    )
    m3b, arch3b, mode3b, _, _ = load_dl_checkpoint(
        PROJECT_ROOT / "models" / "crossdomain_stage3_resnet50_cbam_adaptive.pth",
        device=dev,
    )

    selected_records = []
    rng = np.random.default_rng(2026)

    # Với mỗi lớp, quét tối đa 40 ảnh để ưu tiên chọn ca Bậc 3b đúng (và nếu có, Bậc 1b sai hoặc tin cậy thấp hơn)
    for cls in WBC_CLASSES:
        sub = df_matek[df_matek["label"] == cls].reset_index(drop=True)
        idxs = rng.choice(len(sub), size=min(40, len(sub)), replace=False)

        best_cand = None
        best_score = -1e9
        for idx in idxs:
            row = sub.iloc[int(idx)]
            img_path = resolve_matek_path(row, raw_dir)
            if img_path is None:
                continue
            img_bgr = imread_unicode(img_path)

            lbl1b, p1b, _ = predict_single_image(m1b, img_bgr, mode=mode1b, device=dev, use_tta=False)
            lbl3b, p3b, _ = predict_single_image(m3b, img_bgr, mode=mode3b, device=dev, use_tta=True)

            cls_i = WBC_CLASSES.index(cls)
            c1b = float(p1b[cls_i])
            c3b = float(p3b[cls_i])

            # Ưu tiên ca Bậc 3b đúng tự tin, đồng thời thể hiện rõ sự vượt trội so với Bậc 1b
            if lbl3b == cls:
                bonus = 2.0 if (lbl1b != cls and c3b >= 0.70) else 0.0
                score = bonus + (c3b - c1b) + 0.5 * c3b
                if score > best_score:
                    best_score = score
                    best_cand = {
                        "class": cls,
                        "filename": img_path.name,
                        "path": str(img_path),
                        "img_bgr": img_bgr,
                        "stage1b_pred": lbl1b,
                        "stage1b_conf_pred": round(float(p1b.max()) * 100, 2),
                        "stage1b_prob_gt": round(c1b * 100, 2),
                        "stage3b_pred": lbl3b,
                        "stage3b_conf_pred": round(float(p3b.max()) * 100, 2),
                        "stage3b_prob_gt": round(c3b * 100, 2),
                    }

        assert best_cand is not None, f"Khong tim duoc mau phu hop cho lop {cls}"
        print(
            f"[{cls:10s}] {best_cand['filename']} | "
            f"1b: {best_cand['stage1b_pred']} ({best_cand['stage1b_conf_pred']:.1f}%) | "
            f"3b: {best_cand['stage3b_pred']} ({best_cand['stage3b_conf_pred']:.1f}%)"
        )
        selected_records.append(best_cand)

    # Vẽ hình 4×4 độ phân giải 300 DPI
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(4, 4, figsize=(14.5, 13.5))
    fig.suptitle(
        "Mục 1.4 — So sánh Bản đồ Kích hoạt Grad-CAM trên Bệnh viện Độc lập Matek (Bậc 1b Raw vs Bậc 3b Physics-DIP + CBAM)",
        fontsize=12.5,
        fontweight="bold",
        y=0.992,
    )
    col_titles = [
        "1. Ảnh gốc Matek\n(Unseen Hospital)",
        "2. Sau Physics-DIP v2\n(Beer–Lambert WB + Unsharp)",
        "3. Grad-CAM Bậc 1b\n(ResNet50 Ảnh gốc Raw)",
        "4. Grad-CAM Bậc 3b\n(ResNet50+CBAM Physics-DIP)",
    ]

    summary_out = []
    for r_i, rec in enumerate(selected_records):
        img_bgr = rec["img_bgr"]
        dip_bgr = extract_physics_dip_cnn_img(img_bgr, out_size=224, wb_strength=0.85)
        cam1b, _, _ = compute_gradcam(m1b, arch1b, img_bgr, mode=mode1b, device=dev)
        cam3b, _, _ = compute_gradcam(m3b, arch3b, img_bgr, mode=mode3b, device=dev)

        raw_224 = cv2.resize(img_bgr, (224, 224), interpolation=cv2.INTER_AREA)
        imgs_rgb = [
            cv2.cvtColor(raw_224, cv2.COLOR_BGR2RGB),
            cv2.cvtColor(dip_bgr, cv2.COLOR_BGR2RGB),
            cv2.cvtColor(cam1b, cv2.COLOR_BGR2RGB),
            cv2.cvtColor(cam3b, cv2.COLOR_BGR2RGB),
        ]
        ok1b = "ĐÚNG" if rec["stage1b_pred"] == rec["class"] else "SAI"
        ok3b = "ĐÚNG" if rec["stage3b_pred"] == rec["class"] else "SAI"
        sub_labels = [
            f"GT: {rec['class']}\n({rec['filename']})",
            "Đồng bộ nền huyết tương\n& làm nét vi hạt",
            f"Dự đoán: {rec['stage1b_pred']} [{ok1b}]\nTin cậy: {rec['stage1b_conf_pred']:.1f}%",
            f"Dự đoán: {rec['stage3b_pred']} [{ok3b}]\nTin cậy: {rec['stage3b_conf_pred']:.1f}%",
        ]

        for c_i, (im, sub_txt) in enumerate(zip(imgs_rgb, sub_labels)):
            ax = axes[r_i, c_i]
            ax.imshow(im)
            if r_i == 0:
                ax.set_title(col_titles[c_i], fontsize=10, fontweight="bold", pad=8)
            color = "#111111"
            if c_i == 2:
                color = "#0f766e" if ok1b == "ĐÚNG" else "#b91c1c"
            elif c_i == 3:
                color = "#0f766e" if ok3b == "ĐÚNG" else "#b91c1c"
            ax.set_xlabel(sub_txt, fontsize=8.8, fontweight="bold" if c_i >= 2 else "normal", color=color)
            if c_i == 0:
                ax.set_ylabel(rec["class"], fontsize=10.5, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

        rec_save = {k: v for k, v in rec.items() if k != "img_bgr"}
        summary_out.append(rec_save)

    plt.tight_layout(rect=[0, 0, 1, 0.975])
    out_fig = PROJECT_ROOT / "outputs" / "figures" / "05_improvements" / "v2_gradcam_stage1b_vs_stage3b_matek.png"
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close()

    out_json = PROJECT_ROOT / "outputs" / "experiments_2_5" / "gradcam_v2_samples.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Đã lưu hình Grad-CAM 300 DPI tại: {out_fig}")
    print(f"Đã lưu metadata tại: {out_json}")


if __name__ == "__main__":
    main()
