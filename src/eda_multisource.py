"""
Mục 2.1 (Nâng cấp Cross-Domain Đa bệnh viện): Khảo sát dữ liệu (EDA) & Chia tập Chéo miền chuẩn khoa học.
  - Đã loại bỏ hoàn toàn BCCD (ít tế bào gốc & có lỗi nhãn).
  - Tập Train + Validation (85% Train / 15% Val, phân tầng theo source + label):
      1. PBC Barcelona (data/raw/pbc-barcelona): ~9,080 ảnh gốc 4 lớp WBC (360×363, Tây Ban Nha)
      2. Raabin-WBC (data/raw/raabin-wbc)      : ~16,332 ảnh gốc 4 lớp WBC (575×575, Iran)
  - Tập Test Ngoài miền Hoàn toàn Độc lập (Unseen Hospital Test — 0% rò rỉ dữ liệu):
      3. Matek / Munich AML-LMU (data/raw/matek-munich-aml): ~14,743 ảnh gốc 4 lớp WBC (400×400, Đức)
         Ánh xạ chuẩn huyết học Matek et al. (2019):
           EOS -> EOSINOPHIL | LYT -> LYMPHOCYTE | MON -> MONOCYTE | NGS & NGB -> NEUTROPHIL
           (Loại bỏ các dòng tế bào non/ung thư blast MYO, PMO, MYB, MMZ, MOB, EBO, BAS, LYA, KSC, PMB.)
  - Xuất:
      - data/processed/crossdomain_train.csv
      - data/processed/crossdomain_val.csv
      - data/processed/crossdomain_test_matek.csv
      - data/processed/crossdomain_summary.csv
      - outputs/figures/01_eda/crossdomain_distribution.png
      - outputs/figures/01_eda/crossdomain_domain_comparison.png
"""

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

# Ánh xạ chuẩn tên thư mục ở PBC, Raabin và Matek / Munich AML-LMU về đúng 4 lớp WBC trưởng thành
CLASS_ALIASES = {
    "eosinophil": "EOSINOPHIL",
    "eosinophils": "EOSINOPHIL",
    "eos": "EOSINOPHIL",
    "lymphocyte": "LYMPHOCYTE",
    "lymphocytes": "LYMPHOCYTE",
    "lym": "LYMPHOCYTE",
    "lyt": "LYMPHOCYTE",  # Matek: Typical Lymphocyte
    "monocyte": "MONOCYTE",
    "monocytes": "MONOCYTE",
    "mono": "MONOCYTE",
    "mon": "MONOCYTE",    # Matek: Monocyte
    "neutrophil": "NEUTROPHIL",
    "neutrophils": "NEUTROPHIL",
    "neu": "NEUTROPHIL",
    "ngs": "NEUTROPHIL",  # Matek: Segmented Neutrophil
    "ngb": "NEUTROPHIL",  # Matek: Band Neutrophil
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

    # Phân tầng đồng thời theo (source + label) trên PBC + Raabin -> 85% Train / 15% Validation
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

    # Bảng thống kê tổng hợp theo Nguồn × Lớp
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

    print("\n=== THỐNG KÊ BỘ DỮ LIỆU CROSS-DOMAIN (PBC + RAABIN -> UNSEEN MATEK AML-LMU) ===")
    print(pivot)
    print(
        f"\nPhân chia Chéo bệnh viện (0% rò rỉ miền):"
        f"\n  • Train (PBC + Raabin 85%): {len(df_train):,} ảnh"
        f"\n  • Val   (PBC + Raabin 15%): {len(df_val):,} ảnh"
        f"\n  • Test  (Matek LMU 100%)  : {len(df_test):,} ảnh"
    )

    # Hình 1: Biểu đồ phân bố ảnh theo Nguồn và Vai trò (Train+Val vs Unseen Test)
    sns.set_theme(style="whitegrid")
    plot_df = pd.crosstab(df_all["label"], df_all["source"]).reindex(
        index=WBC_CLASSES, columns=["PBC", "Raabin", "Matek"], fill_value=0
    )
    ax = plot_df.plot(
        kind="bar",
        stacked=False,
        figsize=(10.5, 5.4),
        color=["#0ea5e9", "#10b981", "#f43f5e"],
        width=0.72,
    )
    plt.title(
        "Phân bố 4 dòng Bạch cầu theo Bệnh viện: Train/Val (PBC + Raabin) vs Unseen Test (Matek Munich)",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.xlabel("Dòng Bạch cầu (WBC Classes)", fontsize=10.5)
    plt.ylabel("Số lượng ảnh gốc duy nhất", fontsize=10.5)
    plt.xticks(rotation=0)
    plt.legend(
        title="Nguồn dữ liệu",
        labels=[
            "PBC Barcelona (Train/Val)",
            "Raabin-WBC (Train/Val)",
            "Matek Munich AML-LMU (Unseen Test)",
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
    fig, axes = plt.subplots(len(sources), 4, figsize=(12.5, 9.2))
    fig.suptitle(
        "Minh họa Domain Shift giữa 3 bệnh viện độc lập: PBC (Tây Ban Nha) • Raabin (Iran) • Matek LMU (Đức)",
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
    print(f"Đã lưu bảng chia tập tại {processed_dir} và biểu đồ 300 DPI tại {fig_dir}")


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
