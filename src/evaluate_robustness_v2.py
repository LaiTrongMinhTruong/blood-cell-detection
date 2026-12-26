"""
Mục 2.5 (Cross-Domain v2): Đánh giá Độ bền vững (Robustness Stress-Test) &
Thí nghiệm Loại bỏ Thành phần (Ablation Study) trên Bệnh viện Độc lập Matek / Munich AML-LMU.

Nội dung thực nghiệm thực tế:
  1. Stress-Test Độ bền vững (Robustness) trên 200 ảnh Matek phân tầng (50 ảnh/lớp × 4 lớp)
     qua 12 điều kiện thuộc 5 nhóm suy biến:
       - Ánh sáng & Tương phản (Thiếu sáng Gamma 1.8, Dư sáng +45, Tương phản thấp)
       - Nhiễu (Gaussian σ=25, Muối tiêu 3%)
       - Độ mờ (Gaussian Blur 7×7, Motion Blur 13px)
       - Góc chụp / Hình học (Xoay 35°, Xoay 90°)
       - Độ phân giải (Downscale 0.5×, 0.25×)
     Đối sánh trực tiếp cả 4 mô hình chốt v2: Bậc 1a (ML Raw), Bậc 1b (ResNet50 Raw),
     Bậc 2 (ResNet50 Physics-DIP), Bậc 3b (ResNet50+CBAM Physics-DIP + 3× TTA).
  2. Thí nghiệm Loại bỏ Thành phần (Ablation Study):
       - Phần A: Tổng hợp đối chứng huấn luyện trên toàn bộ 14,743 ảnh Matek (v1 vs v2 vs CBAM+StainAug+TTA).
       - Phần B: Loại bỏ từng thành phần tiền xử lý & TTA khi suy luận trên 400 ảnh Matek (100/lớp)
         ở cả 2 chế độ: Ảnh chuẩn (Clean) và Ảnh suy biến ánh sáng (Thiếu sáng Gamma 1.8).
  3. Xuất bảng CSV/JSON tại `outputs/experiments_2_5/` và 3 biểu đồ 300 DPI tại
     `outputs/figures/08_robustness_ablation_2_5/`.

Chạy:
  python -u -m src.evaluate_robustness_v2
"""

import json
import sys
import warnings
from pathlib import Path

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import accuracy_score, f1_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.adaptive_preprocessing import (
    auto_clean_borders,
    extract_adaptive_cnn_roi,
    extract_physics_dip_cnn_img,
    gentle_unsharp_mask,
    plasma_white_balance,
)
from src.baseline_ml import LABEL_TO_IDX, WBC_CLASSES, extract_raw_features
from src.dl_models import get_eval_transform, load_dl_checkpoint, load_reinhard_ref_stats
from src.evaluate_robustness import PERTURBATION_GROUPS, apply_perturbation

GROUP_MAPPING = {
    "clean": "0. Chuẩn (Clean)",
    "dark_gamma_1.8": "1. Ánh sáng & Tương phản",
    "bright_overexposed": "1. Ánh sáng & Tương phản",
    "low_contrast": "1. Ánh sáng & Tương phản",
    "gaussian_noise_s25": "2. Nhiễu ảnh (Noise)",
    "salt_pepper_p03": "2. Nhiễu ảnh (Noise)",
    "gaussian_blur_7": "3. Độ mờ (Blur)",
    "motion_blur_13": "3. Độ mờ (Blur)",
    "rotate_35": "4. Hình học / Xoay góc",
    "rotate_90": "4. Hình học / Xoay góc",
    "low_res_0.5x": "5. Giảm độ phân giải",
    "low_res_0.25x": "5. Giảm độ phân giải",
}


def resolve_matek_path(row: pd.Series, raw_dir: Path) -> Path | None:
    fname = str(row["filepath"]).replace("\\", "/").split("/")[-1]
    split = str(row.get("original_split", ""))
    cand = raw_dir / "matek-munich-aml" / "AML-Cytomorphology-JPG" / split / fname
    if cand.exists():
        return cand
    return None


def imread_unicode(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Khong doc duoc anh: {path}")
    return img


def sample_stratified_matek(df: pd.DataFrame, raw_dir: Path, per_class: int, seed: int = 42):
    rng = np.random.default_rng(seed)
    images, labels, fnames = [], [], []
    for cls in WBC_CLASSES:
        sub = df[df["label"] == cls].reset_index(drop=True)
        idxs = rng.choice(len(sub), size=min(per_class, len(sub)), replace=False)
        for idx in idxs:
            row = sub.iloc[int(idx)]
            p = resolve_matek_path(row, raw_dir)
            if p is None:
                continue
            images.append(imread_unicode(p))
            labels.append(LABEL_TO_IDX[cls])
            fnames.append(p.name)
    return images, np.array(labels, dtype=np.int64), fnames


def resize_224(img_bgr: np.ndarray) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    interp = cv2.INTER_AREA if min(h, w) > 224 else cv2.INTER_CUBIC
    return cv2.resize(img_bgr, (224, 224), interpolation=interp)


def preprocess_ablation_variant(img_bgr: np.ndarray, variant: str, ref_stats: dict) -> np.ndarray:
    if variant == "full_physics_dip":
        return extract_physics_dip_cnn_img(img_bgr, out_size=224, wb_strength=0.85, sharpen_amount=0.35)
    if variant == "no_unsharp":
        cleaned, bmask = auto_clean_borders(img_bgr)
        wb = plasma_white_balance(cleaned, strength=0.85, valid_mask=cv2.bitwise_not(bmask))
        return resize_224(wb)
    if variant == "no_wb":
        cleaned, _ = auto_clean_borders(img_bgr)
        sharp = gentle_unsharp_mask(cleaned, sigma=1.0, amount=0.35)
        return resize_224(sharp)
    if variant == "raw_only":
        return resize_224(img_bgr)
    if variant == "v1_reinhard_clahe":
        return extract_adaptive_cnn_roi(img_bgr, ref_stats=ref_stats, crop_size=224, color_strength=0.85)
    raise ValueError(f"Unknown variant: {variant}")


@torch.no_grad()
def predict_dl_batch(
    model: torch.nn.Module,
    proc_imgs_bgr: list[np.ndarray],
    device: torch.device,
    use_tta: bool = False,
    batch_size: int = 32,
) -> np.ndarray:
    tf = get_eval_transform()
    preds = []
    for i in range(0, len(proc_imgs_bgr), batch_size):
        chunk = proc_imgs_bgr[i : i + batch_size]
        batch = torch.stack([tf(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)) for im in chunk]).to(device)
        probs = torch.softmax(model(batch), dim=1)
        if use_tta:
            probs = (
                probs
                + torch.softmax(model(torch.flip(batch, dims=[3])), dim=1)
                + torch.softmax(model(torch.flip(batch, dims=[2])), dim=1)
            ) / 3.0
        preds.extend(probs.argmax(dim=1).cpu().numpy().tolist())
    return np.array(preds, dtype=np.int64)


def predict_ml_raw(clf, imgs_bgr: list[np.ndarray]) -> np.ndarray:
    estimator = clf["model"] if isinstance(clf, dict) else clf
    feats = np.stack([extract_raw_features(im) for im in imgs_bgr], axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(estimator.predict(feats), dtype=np.int64)


def generate_perturbation_gallery(sample_bgr: np.ndarray, sample_name: str, out_path: Path):
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(3, 4, figsize=(14, 10.2))
    fig.suptitle(
        f"Mục 2.5 — Minh họa 12 điều kiện Stress-Test suy biến trên ảnh Matek ({sample_name})",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    for idx, (cond_key, cond_lbl) in enumerate(PERTURBATION_GROUPS):
        r, c = divmod(idx, 4)
        pert = apply_perturbation(sample_bgr, cond_key, seed=42)
        disp = resize_224(pert)
        axes[r, c].imshow(cv2.cvtColor(disp, cv2.COLOR_BGR2RGB))
        axes[r, c].set_title(f"{idx + 1}. {cond_lbl}", fontsize=9.5, fontweight="bold")
        axes[r, c].set_xticks([])
        axes[r, c].set_yticks([])

    plt.tight_layout(rect=[0, 0, 1, 0.965])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_robustness_results(df_rob: pd.DataFrame, df_grp: pd.DataFrame, out_path: Path):
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    model_order = [
        "Bậc 1a — ML Raw",
        "Bậc 1b — ResNet50 Raw",
        "Bậc 2 — ResNet50 Physics-DIP",
        "Bậc 3b — ResNet50+CBAM + 3×TTA",
    ]
    cond_labels = [lbl for _, lbl in PERTURBATION_GROUPS]
    piv = df_rob.pivot(index="condition_label", columns="model", values="accuracy_pct")
    piv = piv.reindex(index=cond_labels, columns=model_order)

    sns.heatmap(
        piv,
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        vmin=20,
        vmax=100,
        linewidths=0.5,
        cbar_kws={"label": "Accuracy (%)"},
        ax=axes[0],
    )
    axes[0].set_title("A. Ma trận Độ bền vững Accuracy (%) trên 12 điều kiện suy biến", fontsize=11, fontweight="bold", pad=10)
    axes[0].set_xlabel("")
    axes[0].set_ylabel("")
    axes[0].tick_params(axis="x", rotation=18, labelsize=8.8)
    axes[0].tick_params(axis="y", labelsize=8.8)

    # Panel B: Grouped bar chart by 5 perturbation groups (excluding Clean to highlight stressed robustness)
    grp_order = [
        "0. Chuẩn (Clean)",
        "1. Ánh sáng & Tương phản",
        "2. Nhiễu ảnh (Noise)",
        "3. Độ mờ (Blur)",
        "4. Hình học / Xoay góc",
        "5. Giảm độ phân giải",
    ]
    piv_g = df_grp.pivot(index="group", columns="model", values="mean_f1_pct").reindex(index=grp_order, columns=model_order)
    x = np.arange(len(grp_order))
    width = 0.19
    colors = ["#94a3b8", "#3b82f6", "#f59e0b", "#0f766e"]
    for i, m in enumerate(model_order):
        bars = axes[1].bar(x + (i - 1.5) * width, piv_g[m].values, width, label=m, color=colors[i])
        if i == 3:
            for b in bars:
                h = b.get_height()
                axes[1].text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0f766e")

    axes[1].set_xticks(x)
    axes[1].set_xticklabels([g.split(". ", 1)[1] for g in grp_order], rotation=20, ha="right", fontsize=8.8)
    axes[1].set_ylim(0, 118)
    axes[1].set_ylabel("Macro-F1 trung bình (%)", fontsize=9.5, fontweight="bold")
    axes[1].set_title("B. Macro-F1 trung bình theo 5 nhóm suy biến (Unseen Matek)", fontsize=11, fontweight="bold", pad=10)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=7.8, loc="upper center", ncol=2, frameon=True)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_ablation_results(df_train_abl: pd.DataFrame, df_inf_abl: pd.DataFrame, out_path: Path):
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8))

    # Panel A: Training-level progression on full 14,743 Matek
    y_pos = np.arange(len(df_train_abl))
    h = 0.36
    b1 = axes[0].barh(y_pos - h / 2, df_train_abl["Accuracy_%"], height=h, label="Accuracy (%)", color="#1d4ed8")
    b2 = axes[0].barh(y_pos + h / 2, df_train_abl["Macro_F1_%"], height=h, label="Macro-F1 (%)", color="#0f766e")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(df_train_abl["Config_Short"], fontsize=8.8)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 112)
    axes[0].set_xlabel("Điểm đánh giá trên 14,743 ảnh Matek (%)", fontsize=9.5, fontweight="bold")
    axes[0].set_title("A. Ablation Kiến trúc & Tiền xử lý (Toàn tập 14,743 ảnh Matek)", fontsize=10.5, fontweight="bold")
    axes[0].grid(axis="x", linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8.5, loc="upper right", frameon=True)
    for bars in (b1, b2):
        for bar in bars:
            w = bar.get_width()
            axes[0].text(w + 0.8, bar.get_y() + bar.get_height() / 2, f"{w:.2f}%", va="center", fontsize=8)

    # Panel B: Inference component ablation on 200 Matek images (Clean vs Dark Gamma 1.8)
    x = np.arange(len(df_inf_abl))
    w = 0.38
    b_clean = axes[1].bar(x - w / 2, df_inf_abl["Clean_MacroF1_%"], width=w, label="Ảnh Matek chuẩn (Clean)", color="#0f766e")
    b_dark = axes[1].bar(x + w / 2, df_inf_abl["Dark_MacroF1_%"], width=w, label="Ảnh Matek thiếu sáng (Gamma 1.8)", color="#d97706")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df_inf_abl["Variant_Short"], rotation=18, ha="right", fontsize=8.5)
    axes[1].set_ylim(0, 110)
    axes[1].set_ylabel("Macro-F1 trên 200 ảnh Matek (%)", fontsize=9.5, fontweight="bold")
    axes[1].set_title("B. Ablation từng thành phần Physics-DIP & TTA khi suy luận", fontsize=10.5, fontweight="bold")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8.2, loc="lower left", frameon=True)
    for bars in (b_clean, b_dark):
        for bar in bars:
            val = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, val + 1.2, f"{val:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    raw_dir = PROJECT_ROOT / "data" / "raw"
    out_exp = PROJECT_ROOT / "outputs" / "experiments_2_5"
    out_fig = PROJECT_ROOT / "outputs" / "figures" / "08_robustness_ablation_2_5"
    out_exp.mkdir(parents=True, exist_ok=True)
    out_fig.mkdir(parents=True, exist_ok=True)

    df_matek = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "crossdomain_test_matek.csv")
    ref_stats = load_reinhard_ref_stats()

    print("=== [1/4] Nạp 4 mô hình chốt Cross-Domain v2 ===")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            import sklearn._loss._loss as _sk_loss
            sys.modules.setdefault("_loss", _sk_loss)
        except Exception:
            pass
        m1a = joblib.load(PROJECT_ROOT / "models" / "crossdomain_stage1_ml_raw.joblib")

    m1b, _, _, _, dev = load_dl_checkpoint(PROJECT_ROOT / "models" / "crossdomain_stage1_resnet50_raw.pth")
    m2, _, _, _, _ = load_dl_checkpoint(PROJECT_ROOT / "models" / "crossdomain_stage2_resnet50_basic_dip.pth", device=dev)
    m3b, _, _, _, _ = load_dl_checkpoint(PROJECT_ROOT / "models" / "crossdomain_stage3_resnet50_cbam_adaptive.pth", device=dev)
    print(f"Thiết bị suy luận: {dev}")

    print("\n=== [2/4] Stress-Test Độ bền vững (120 ảnh Matek phân tầng × 12 điều kiện) ===")
    imgs_200, y_200, fnames_200 = sample_stratified_matek(df_matek, raw_dir, per_class=30, seed=42)
    print(f"Đã nạp {len(imgs_200)} ảnh Matek cân bằng 4 lớp (30 ảnh/lớp).")

    # Xuất gallery 12 điều kiện suy biến trên mẫu EOSINOPHIL tiêu biểu
    generate_perturbation_gallery(imgs_200[0], fnames_200[0], out_fig / "exp_2_5_perturbation_gallery.png")

    rob_records = []
    for cond_key, cond_lbl in PERTURBATION_GROUPS:
        pert_imgs = [apply_perturbation(im, cond_key, seed=42 + i) for i, im in enumerate(imgs_200)]

        # 1a: ML Raw
        p1a = predict_ml_raw(m1a, pert_imgs)
        # 1b: ResNet50 Raw
        raw_224 = [resize_224(im) for im in pert_imgs]
        p1b = predict_dl_batch(m1b, raw_224, dev, use_tta=False)
        # 2 & 3b: Physics-DIP v2
        dip_224 = [extract_physics_dip_cnn_img(im, out_size=224, wb_strength=0.85, sharpen_amount=0.35) for im in pert_imgs]
        p2 = predict_dl_batch(m2, dip_224, dev, use_tta=False)
        p3b = predict_dl_batch(m3b, dip_224, dev, use_tta=True)

        for m_name, preds in [
            ("Bậc 1a — ML Raw", p1a),
            ("Bậc 1b — ResNet50 Raw", p1b),
            ("Bậc 2 — ResNet50 Physics-DIP", p2),
            ("Bậc 3b — ResNet50+CBAM + 3×TTA", p3b),
        ]:
            acc = accuracy_score(y_200, preds) * 100.0
            f1 = f1_score(y_200, preds, average="macro", zero_division=0) * 100.0
            rob_records.append(
                {
                    "condition": cond_key,
                    "condition_label": cond_lbl,
                    "group": GROUP_MAPPING[cond_key],
                    "model": m_name,
                    "accuracy_pct": round(acc, 2),
                    "macro_f1_pct": round(f1, 2),
                }
            )
        print(
            f"  [{cond_key:20s}] "
            f"1a={accuracy_score(y_200, p1a)*100:5.1f}% | "
            f"1b={accuracy_score(y_200, p1b)*100:5.1f}% | "
            f"2={accuracy_score(y_200, p2)*100:5.1f}% | "
            f"3b={accuracy_score(y_200, p3b)*100:5.1f}% (F1={f1_score(y_200, p3b, average='macro')*100:5.1f}%)"
        )

    df_rob = pd.DataFrame(rob_records)
    df_rob.to_csv(out_exp / "table_robustness_v2_12conditions.csv", index=False, encoding="utf-8-sig")

    df_grp = (
        df_rob.groupby(["group", "model"], as_index=False)
        .agg(mean_acc_pct=("accuracy_pct", "mean"), mean_f1_pct=("macro_f1_pct", "mean"))
        .round(2)
    )
    df_grp.to_csv(out_exp / "table_robustness_v2_by_group.csv", index=False, encoding="utf-8-sig")
    plot_robustness_results(df_rob, df_grp, out_fig / "exp_2_5_robustness_heatmap_and_bars.png")

    print("\n=== [3/4] Thí nghiệm Ablation Study (Đào sâu đóng góp từng thành phần v2) ===")
    # Phần A: Từ file metrics toàn tập 14,743 ảnh Matek (v1 & v2)
    v1_m = json.loads((PROJECT_ROOT / "outputs" / "colab_crossdomain_4stages_metrics_v1.json").read_text(encoding="utf-8"))
    v2_m = json.loads((PROJECT_ROOT / "outputs" / "colab_crossdomain_4stages_metrics.json").read_text(encoding="utf-8"))
    train_abl_rows = [
        ("Bậc 1a: ML Raw (346-feat)", v2_m["stage1_ml_raw"]),
        ("v1 Bậc 2: ResNet50 Basic DIP (CLAHE)", v1_m["stage2_resnet50_basic_dip"]),
        ("v1 Bậc 3b: CBAM + Reinhard+CLAHE + TTA", v1_m["stage3_resnet50_cbam_adaptive"]),
        ("v2 Bậc 2: ResNet50 + Physics-DIP (không CBAM/TTA)", v2_m["stage2_resnet50_physics_dip"]),
        ("v2 Bậc 1b: ResNet50 Raw (không DIP/CBAM)", v2_m["stage1_resnet50_raw"]),
        ("v2 Bậc 3b: Full (Physics-DIP + StainAug + CBAM + TTA)", v2_m["stage3_resnet50_cbam_physics"]),
    ]
    df_train_abl = pd.DataFrame(
        [
            {
                "Config_Short": lbl,
                "Accuracy_%": round(m["matek_test_accuracy"] * 100, 2),
                "Macro_F1_%": round(m["matek_f1_macro"] * 100, 2),
                "Macro_Recall_%": round(m["matek_recall_macro"] * 100, 2),
                "EOS_F1_%": round(m["per_class_f1"]["EOSINOPHIL"] * 100, 2),
                "MON_F1_%": round(m["per_class_f1"]["MONOCYTE"] * 100, 2),
            }
            for lbl, m in train_abl_rows
        ]
    )
    df_train_abl.to_csv(out_exp / "table_ablation_v2_training_14743.csv", index=False, encoding="utf-8-sig")

    # Phần B: Ablation khi suy luận trên 200 ảnh Matek (50/lớp) ở cả Clean & Dark Gamma 1.8
    imgs_400, y_400, _ = sample_stratified_matek(df_matek, raw_dir, per_class=50, seed=123)
    dark_400 = [apply_perturbation(im, "dark_gamma_1.8", seed=123 + i) for i, im in enumerate(imgs_400)]

    inf_variants = [
        ("Full Bậc 3b (Physics-DIP + 3×TTA)", "full_physics_dip", True),
        ("Bỏ 3× TTA (chỉ 1× suy luận)", "full_physics_dip", False),
        ("Bỏ Gentle Unsharp Masking", "no_unsharp", True),
        ("Bỏ Beer–Lambert Plasma WB", "no_wb", True),
        ("Bỏ toàn bộ Physics-DIP (Raw)", "raw_only", True),
        ("Thay bằng v1 Reinhard+CLAHE", "v1_reinhard_clahe", True),
    ]
    inf_rows = []
    for lbl, vkey, tta_flag in inf_variants:
        proc_clean = [preprocess_ablation_variant(im, vkey, ref_stats) for im in imgs_400]
        proc_dark = [preprocess_ablation_variant(im, vkey, ref_stats) for im in dark_400]
        pred_c = predict_dl_batch(m3b, proc_clean, dev, use_tta=tta_flag)
        pred_d = predict_dl_batch(m3b, proc_dark, dev, use_tta=tta_flag)

        c_acc = accuracy_score(y_400, pred_c) * 100.0
        c_f1 = f1_score(y_400, pred_c, average="macro", zero_division=0) * 100.0
        d_acc = accuracy_score(y_400, pred_d) * 100.0
        d_f1 = f1_score(y_400, pred_d, average="macro", zero_division=0) * 100.0
        inf_rows.append(
            {
                "Variant_Short": lbl,
                "Clean_Acc_%": round(c_acc, 2),
                "Clean_MacroF1_%": round(c_f1, 2),
                "Dark_Acc_%": round(d_acc, 2),
                "Dark_MacroF1_%": round(d_f1, 2),
            }
        )
        print(f"  [{lbl:38s}] Clean: Acc={c_acc:5.2f}% F1={c_f1:5.2f}% | Dark(γ=1.8): Acc={d_acc:5.2f}% F1={d_f1:5.2f}%")

    df_inf_abl = pd.DataFrame(inf_rows)
    df_inf_abl.to_csv(out_exp / "table_ablation_v2_inference_200.csv", index=False, encoding="utf-8-sig")
    plot_ablation_results(df_train_abl, df_inf_abl, out_fig / "exp_2_5_ablation_study_v2.png")

    print("\n=== [4/4] Tổng hợp JSON & Kết thúc Mục 2.5 ===")
    # Tính điểm trung bình trên 11 điều kiện suy biến (không tính clean) cho từng mô hình
    stressed = df_rob[df_rob["condition"] != "clean"]
    overall_stressed = (
        stressed.groupby("model", as_index=False)
        .agg(mean_stressed_acc=("accuracy_pct", "mean"), mean_stressed_f1=("macro_f1_pct", "mean"))
        .round(2)
        .to_dict(orient="records")
    )
    summary = {
        "robustness_sample_size": len(imgs_200),
        "ablation_inference_sample_size": len(imgs_400),
        "overall_stressed_11_conditions": overall_stressed,
        "by_group": df_grp.to_dict(orient="records"),
        "ablation_training_14743": df_train_abl.to_dict(orient="records"),
        "ablation_inference_400": df_inf_abl.to_dict(orient="records"),
    }
    (out_exp / "robustness_ablation_v2_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("Hoàn tất toàn bộ Mục 2.5! Đã lưu bảng tại:", out_exp)
    print("Đã lưu 3 biểu đồ 300 DPI tại:", out_fig)


if __name__ == "__main__":
    main()
