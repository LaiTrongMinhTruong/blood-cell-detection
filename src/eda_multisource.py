"""
Mục 2.1 (Cross-Domain Đa bệnh viện — Bản chốt v2):
Khảo sát dữ liệu (EDA), thống kê chi tiết độ phân giải/định dạng/mất cân bằng lớp & Chia tập Chéo miền 0% Data Leakage.
Phụ trách: Lại Trọng Minh Trường (21110934)

  - Đã loại bỏ hoàn toàn BCCD (chỉ ~348 tế bào gốc nhân bản xoay & có lỗi nhãn).
  - Tập Train + Validation (85% Train / 15% Val, phân tầng theo source + label, seed=42):
      1. PBC Barcelona (data/raw/pbc-barcelona): 9,080 ảnh gốc 4 lớp WBC (Tây Ban Nha, CellaVision DM96)
      2. Raabin-WBC (data/raw/raabin-wbc)      : 16,332 ảnh gốc 4 lớp WBC (Iran, Olympus/Zeiss)
  - Tập Test Ngoài miền Hoàn toàn Độc lập (Unseen External Hospital Test — 0% rò rỉ dữ liệu):
      3. Matek / Munich AML-LMU (data/raw/matek-munich-aml): 14,743 ảnh gốc 4 lớp WBC (Đức, Nature MI 2019)
         Ánh xạ chuẩn huyết học Matek et al. (2019):
           EOS -> EOSINOPHIL | LYT -> LYMPHOCYTE | MON -> MONOCYTE | NGS & NGB -> NEUTROPHIL
           (Loại bỏ các dòng tế bào non/ung thư blast MYO, PMO, MYB, MMZ, MOB, EBO, BAS, LYA, KSC, PMB.)
  - Xuất:
      - data/processed/crossdomain_train.csv
      - data/processed/crossdomain_val.csv
      - data/processed/crossdomain_test_matek.csv
      - data/processed/crossdomain_summary.csv
      - data/processed/crossdomain_detailed_stats.csv
      - data/processed/crossdomain_split_by_class.csv
      - outputs/figures/01_eda/crossdomain_distribution.png
      - outputs/figures/01_eda/crossdomain_domain_comparison.png
"""

from collections import Counter
from pathlib import Path
import argparse
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split


WBC_CLASSES = ["EOSINOPHIL", "LYMPHOCYTE", "MONOCYTE", "NEUTROPHIL"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

SOURCE_META = {
    "PBC": {
        "full_name": "PBC Barcelona (Acevedo et al., 2020)",
        "origin_device": "Tây Ban Nha — Máy quét tự động CellaVision DM96",
        "role": "Train + Val (85% / 15%)",
    },
    "Raabin": {
        "full_name": "Raabin-WBC (Kouzehkanan et al., 2022)",
        "origin_device": "Iran — Kính hiển vi Olympus CX18 & Zeiss",
        "role": "Train + Val (85% / 15%)",
    },
    "Matek": {
        "full_name": "Matek / Munich AML-LMU (Matek et al., 2019)",
        "origin_device": "Đức — Bệnh viện ĐH LMU Munich (M8 Digital Microscope)",
        "role": "Unseen External Test (100%)",
    },
}

CLASS_ALIASES = {
    "eosinophil": "EOSINOPHIL",
    "eosinophils": "EOSINOPHIL",
    "eos": "EOSINOPHIL",
    "lymphocyte": "LYMPHOCYTE",
    "lymphocytes": "LYMPHOCYTE",
    "lym": "LYMPHOCYTE",
    "lyt": "LYMPHOCYTE",
    "monocyte": "MONOCYTE",
    "monocytes": "MONOCYTE",
    "mono": "MONOCYTE",
    "mon": "MONOCYTE",
    "neutrophil": "NEUTROPHIL",
    "neutrophils": "NEUTROPHIL",
    "neu": "NEUTROPHIL",
    "ngs": "NEUTROPHIL",
    "ngb": "NEUTROPHIL",
}

EXCLUDE_DIR_KEYWORDS = {"mask", "masks", "ground", "gt", "annotation", "segment", "xml"}


def canonical_label(dirname: str) -> str | None:
    key = dirname.strip().lower().replace("-", "_").replace(" ", "_")
    return CLASS_ALIASES.get(key)


def is_excluded_path(path: Path, root: Path) -> bool:
    rel_parts = [p.lower() for p in path.relative_to(root).parts[:-1]]
    return any(any(kw in part for kw in EXCLUDE_DIR_KEYWORDS) for part in rel_parts)


def collect_generic_source(source_root: Path, source_name: str) -> list[dict]:
    """Quét đệ quy thư mục ảnh của PBC Barcelona, Raabin-WBC hoặc Matek AML-LMU và ánh xạ về 4 lớp WBC."""
    records = []
    if not source_root.exists():
        return records

    seen_files = set()
    for p in sorted(source_root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMG_EXTS:
            continue
        if is_excluded_path(p, source_root):
            continue
        lbl = canonical_label(p.parent.name)
        if lbl is None:
            continue
        resolved = str(p.resolve())
        if resolved in seen_files:
            continue
        seen_files.add(resolved)
        records.append({
            "filepath": resolved,
            "label": lbl,
            "source": source_name,
            "original_split": p.parent.name if source_name == "Matek" else p.parent.parent.name,
            "group_id": f"{source_name}_{lbl}_{p.stem}",
        })
    return records


def inspect_source_image_properties(df_src: pd.DataFrame, sample_size: int = 300) -> dict:
    """Thống kê định dạng file, độ phân giải thực tế (W×H) và trung bình màu nền huyết tương (RGB)."""
    exts = Counter(Path(p).suffix.lower() for p in df_src["filepath"])
    ext_str = ", ".join(f"{k} ({v:,})" for k, v in exts.most_common())

    sub = df_src.sample(n=min(sample_size, len(df_src)), random_state=42)
    widths, heights, channels = [], [], []
    plasma_rgbs = []
    for p in sub["filepath"]:
        im = cv2.imread(p)
        if im is None:
            continue
        h, w = im.shape[:2]
        c = im.shape[2] if im.ndim == 3 else 1
        widths.append(w)
        heights.append(h)
        channels.append(c)

        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        s_ch, v_ch = hsv[:, :, 1], hsv[:, :, 2]
        bg = (v_ch >= np.percentile(v_ch, 80)) & (s_ch <= max(float(np.percentile(s_ch, 35)), 35.0))
        if np.count_nonzero(bg) < 50:
            bg = v_ch >= np.percentile(v_ch, 85)
        med_bgr = np.median(im[bg], axis=0)
        plasma_rgbs.append(med_bgr[::-1])  # BGR -> RGB

    mean_plasma = np.mean(plasma_rgbs, axis=0) if plasma_rgbs else np.zeros(3)
    w_med, h_med = int(np.median(widths)), int(np.median(heights))
    w_min, w_max = int(np.min(widths)), int(np.max(widths))
    h_min, h_max = int(np.min(heights)), int(np.max(heights))
    dim_str = f"{w_med}×{h_med}" if (w_min == w_max and h_min == h_max) else f"{w_med}×{h_med} ({w_min}–{w_max} × {h_min}–{h_max})"

    return {
        "formats": ext_str,
        "resolution": dim_str,
        "channels": f"{int(np.median(channels))} (RGB/BGR uint8)",
        "plasma_rgb_mean": f"({mean_plasma[0]:.1f}, {mean_plasma[1]:.1f}, {mean_plasma[2]:.1f})",
    }


def run_crossdomain_eda(
    project_root: Path,
    raw_dir: Path | None = None,
    val_ratio: float = 0.15,
    max_per_source_class: int | None = None,
):
    raw_root = raw_dir if raw_dir else (project_root / "data" / "raw")
    processed_dir = project_root / "data" / "processed"
    fig_dir = project_root / "outputs" / "figures" / "01_eda"
    processed_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    train_val_records = []
    train_val_records.extend(collect_generic_source(raw_root / "pbc-barcelona", "PBC"))
    train_val_records.extend(collect_generic_source(raw_root / "raabin-wbc", "Raabin"))
    matek_records = collect_generic_source(raw_root / "matek-munich-aml", "Matek")

    if not train_val_records:
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu PBC/Raabin trong {raw_root}. Hãy chạy `python src/download_multisource.py` trước!"
        )
    if not matek_records:
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu Matek AML-LMU trong {raw_root / 'matek-munich-aml'}. Hãy chạy `python src/download_multisource.py --sources matek`!"
        )

    df_tv = pd.DataFrame(train_val_records)
    df_test = pd.DataFrame(matek_records)

    if max_per_source_class:
        df_tv = (
            df_tv.groupby(["source", "label"], group_keys=False)
            .apply(lambda g: g.sample(n=min(len(g), max_per_source_class), random_state=42))
            .reset_index(drop=True)
        )
        df_test = (
            df_test.groupby(["source", "label"], group_keys=False)
            .apply(lambda g: g.sample(n=min(len(g), max_per_source_class), random_state=42))
            .reset_index(drop=True)
        )

    # Phân tầng đồng thời theo (source + label) trên PBC + Raabin -> 85% Train / 15% Validation (giữ đúng seed=42)
    df_tv["strat_key"] = df_tv["source"] + "_" + df_tv["label"]
    df_train, df_val = train_test_split(
        df_tv, test_size=val_ratio, stratify=df_tv["strat_key"], random_state=42
    )

    cols = ["filepath", "label", "source", "original_split", "group_id"]
    df_train = df_train[cols].reset_index(drop=True)
    df_val = df_val[cols].reset_index(drop=True)
    df_test = df_test[cols].reset_index(drop=True)

    df_train.to_csv(processed_dir / "crossdomain_train.csv", index=False)
    df_val.to_csv(processed_dir / "crossdomain_val.csv", index=False)
    df_test.to_csv(processed_dir / "crossdomain_test_matek.csv", index=False)

    # 1. Bảng thống kê tổng hợp theo Nguồn × Lớp
    df_all = pd.concat(
        [
            df_train.assign(split="Train (PBC+Raabin)"),
            df_val.assign(split="Val (PBC+Raabin)"),
            df_test.assign(split="Unseen Test (Matek)"),
        ],
        ignore_index=True,
    )
    pivot = pd.crosstab(df_all["source"], df_all["label"]).reindex(
        index=["PBC", "Raabin", "Matek"], columns=WBC_CLASSES, fill_value=0
    )
    pivot["Role"] = ["Train + Val", "Train + Val", "Unseen External Test"]
    pivot["Total"] = pivot[WBC_CLASSES].sum(axis=1)
    pivot.loc["TOTAL"] = [*pivot[WBC_CLASSES].sum(axis=0).tolist(), "All 3 Hospitals", int(pivot["Total"].sum())]
    pivot.to_csv(processed_dir / "crossdomain_summary.csv")

    # 2. Bảng thống kê chi tiết từng nguồn (định dạng, độ phân giải, nền huyết tương RGB — phục vụ Mục 2.1 & 1.1)
    detail_rows = []
    for src in ["PBC", "Raabin", "Matek"]:
        sub_s = df_all[df_all["source"] == src]
        props = inspect_source_image_properties(sub_s, sample_size=300)
        detail_rows.append({
            "Source": src,
            "Full_Name": SOURCE_META[src]["full_name"],
            "Origin_Device": SOURCE_META[src]["origin_device"],
            "Role": SOURCE_META[src]["role"],
            "Total_Images": int(len(sub_s)),
            "Share_Pct": round(len(sub_s) / len(df_all) * 100.0, 2),
            "Resolution_WxH": props["resolution"],
            "File_Formats": props["formats"],
            "Channels": props["channels"],
            "Mean_Plasma_RGB": props["plasma_rgb_mean"],
            **{c: int((sub_s["label"] == c).sum()) for c in WBC_CLASSES},
        })
    df_detail = pd.DataFrame(detail_rows)
    df_detail.to_csv(processed_dir / "crossdomain_detailed_stats.csv", index=False)

    # 3. Bảng phân bố theo tập chia Train / Val / Unseen Test & Class Weights thực tế dùng trong v2
    tr_counts = df_train["label"].value_counts().reindex(WBC_CLASSES).values.astype(np.float64)
    va_counts = df_val["label"].value_counts().reindex(WBC_CLASSES).values.astype(np.float64)
    te_counts = df_test["label"].value_counts().reindex(WBC_CLASSES).values.astype(np.float64)
    class_weights = tr_counts.sum() / (len(WBC_CLASSES) * tr_counts)

    split_rows = []
    for i, c in enumerate(WBC_CLASSES):
        tot_c = int(tr_counts[i] + va_counts[i] + te_counts[i])
        split_rows.append({
            "Class": c,
            "Train_PBC_Raabin": int(tr_counts[i]),
            "Train_Pct": round(tr_counts[i] / tr_counts.sum() * 100.0, 2),
            "Val_PBC_Raabin": int(va_counts[i]),
            "Val_Pct": round(va_counts[i] / va_counts.sum() * 100.0, 2),
            "Unseen_Test_Matek": int(te_counts[i]),
            "Test_Pct": round(te_counts[i] / te_counts.sum() * 100.0, 2),
            "Total_All_3_Hospitals": tot_c,
            "Train_Class_Weight": round(float(class_weights[i]), 4),
        })
    split_rows.append({
        "Class": "TOTAL",
        "Train_PBC_Raabin": int(tr_counts.sum()),
        "Train_Pct": 100.0,
        "Val_PBC_Raabin": int(va_counts.sum()),
        "Val_Pct": 100.0,
        "Unseen_Test_Matek": int(te_counts.sum()),
        "Test_Pct": 100.0,
        "Total_All_3_Hospitals": int(tr_counts.sum() + va_counts.sum() + te_counts.sum()),
        "Train_Class_Weight": 1.0,
    })
    df_split_cls = pd.DataFrame(split_rows)
    df_split_cls.to_csv(processed_dir / "crossdomain_split_by_class.csv", index=False)

    print("\n=== THỐNG KÊ BỘ DỮ LIỆU CROSS-DOMAIN (PBC + RAABIN -> UNSEEN MATEK AML-LMU) ===")
    print(pivot)
    print("\n=== THỐNG KÊ CHI TIẾT TỪNG NGUỒN (MỤC 2.1) ===")
    print(df_detail[["Source", "Total_Images", "Resolution_WxH", "File_Formats", "Mean_Plasma_RGB"]].to_string(index=False))
    print("\n=== PHÂN BỐ TRAIN / VAL / UNSEEN TEST & CLASS WEIGHTS (v2) ===")
    print(df_split_cls.to_string(index=False))

    # Hình 1: Biểu đồ phân bố ảnh theo Nguồn và Vai trò (Train+Val vs Unseen Test)
    sns.set_theme(style="whitegrid")
    plot_df = pd.crosstab(df_all["label"], df_all["source"]).reindex(
        index=WBC_CLASSES, columns=["PBC", "Raabin", "Matek"], fill_value=0
    )
    ax = plot_df.plot(
        kind="bar",
        stacked=False,
        figsize=(10.8, 5.5),
        color=["#0ea5e9", "#10b981", "#f43f5e"],
        width=0.72,
    )
    plt.title(
        "Phân bố 4 dòng Bạch cầu theo 3 Bệnh viện Độc lập (Tổng: 40,155 ảnh gốc)\n"
        "Train/Val: PBC Barcelona + Raabin-WBC (25,412)  |  Unseen Test: Matek Munich AML-LMU (14,743)",
        fontsize=12.0,
        fontweight="bold",
    )
    plt.xlabel("Dòng Bạch cầu trưởng thành (WBC Classes)", fontsize=10.5)
    plt.ylabel("Số lượng ảnh gốc duy nhất", fontsize=10.5)
    plt.xticks(rotation=0)
    plt.legend(
        title="Nguồn dữ liệu & Vai trò",
        labels=[
            "PBC Barcelona — Tây Ban Nha (Train/Val: 9,080)",
            "Raabin-WBC — Iran (Train/Val: 16,332)",
            "Matek Munich AML-LMU — Đức (Unseen Test: 14,743)",
        ],
    )
    for c in ax.containers:
        ax.bar_label(c, fmt="%d", padding=2, fontsize=8.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fig_dir / "crossdomain_distribution.png", dpi=300)
    plt.close()

    # Hình 2: Minh họa Domain Shift giữa 3 bệnh viện (PBC, Raabin, Matek)
    sources = ["PBC", "Raabin", "Matek"]
    role_tag = {"PBC": "Train/Val", "Raabin": "Train/Val", "Matek": "Unseen Test"}
    fig, axes = plt.subplots(len(sources), 4, figsize=(12.6, 9.4))
    fig.suptitle(
        "Minh họa Hiện tượng Lệch miền (Domain Shift) giữa 3 Bệnh viện Độc lập\n"
        "PBC Barcelona (Tây Ban Nha) • Raabin-WBC (Iran) • Matek Munich AML-LMU (Đức)",
        fontsize=13,
        fontweight="bold",
    )
    for r, src in enumerate(sources):
        for c, cls in enumerate(WBC_CLASSES):
            sub = df_all[(df_all["source"] == src) & (df_all["label"] == cls)]
            ax = axes[r, c]
            if len(sub) > 0:
                img = cv2.imread(sub.iloc[0]["filepath"])
                if img is not None:
                    h, w = img.shape[:2]
                    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                    ax.set_title(f"{src} [{role_tag[src]}]\n{cls} ({w}×{h})", fontsize=9.2, fontweight="bold")
            ax.axis("off")
    plt.tight_layout()
    plt.savefig(fig_dir / "crossdomain_domain_comparison.png", dpi=300)
    plt.close()
    print(f"\nĐã lưu bảng chia tập & thống kê tại {processed_dir} và biểu đồ 300 DPI tại {fig_dir}")


def main():
    parser = argparse.ArgumentParser(description="Chạy EDA & chia tập Cross-Domain (PBC + Raabin -> Matek AML-LMU).")
    parser.add_argument("--raw-dir", type=str, default=None, help="Đường dẫn thư mục raw (tùy chọn).")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Tỉ lệ Validation trên PBC+Raabin (mặc định 0.15).")
    parser.add_argument(
        "--max-per-source-class",
        type=int,
        default=None,
        help="Giới hạn tối đa mẫu mỗi (nguồn, lớp) nếu muốn chạy thử nhanh.",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    run_crossdomain_eda(
        project_root,
        raw_dir=Path(args.raw_dir) if args.raw_dir else None,
        val_ratio=args.val_ratio,
        max_per_source_class=args.max_per_source_class,
    )


if __name__ == "__main__":
    main()
