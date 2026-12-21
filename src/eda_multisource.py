"""
Mục 2.1 (Nâng cấp Đa nguồn – Multi-Source): Khảo sát dữ liệu (EDA), lọc trùng xoay & chia tập chuẩn.
  - Quét tự động 3 nguồn trong data/raw/:
      1. BCCD (blood-cells): CHỈ lấy đúng 1 bản đại diện cho mỗi id ảnh gốc (_<orig_id>_*.jpeg)
         -> 348 ảnh gốc duy nhất (277 từ TRAIN + 71 từ TEST_SIMPLE/TEST), tuyệt đối tránh rò rỉ dữ liệu xoay!
      2. PBC Barcelona (pbc-barcelona): ~9,080 ảnh gốc thật thuộc 4 lớp WBC.
      3. Raabin-WBC (raabin-wbc): ~14,213 ảnh gốc thật thuộc 4 lớp WBC (tự loại bỏ thư mục mask/ground_truth).
  - Chia tập chuẩn: 70% Train / 15% Validation / 15% Test, phân tầng đồng thời theo (source + label), random_state=42.
  - Xuất:
      - data/processed/multisource_train.csv
      - data/processed/multisource_val.csv
      - data/processed/multisource_test.csv
      - data/processed/multisource_summary.csv
      - outputs/figures/01_eda/multisource_distribution.png
      - outputs/figures/01_eda/multisource_domain_comparison.png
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

# Ánh xạ linh hoạt tên thư mục ở mọi bộ dataset về đúng 4 nhãn chuẩn
CLASS_ALIASES = {
    "eosinophil": "EOSINOPHIL",
    "eosinophils": "EOSINOPHIL",
    "eos": "EOSINOPHIL",
    "lymphocyte": "LYMPHOCYTE",
    "lymphocytes": "LYMPHOCYTE",
    "lym": "LYMPHOCYTE",
    "monocyte": "MONOCYTE",
    "monocytes": "MONOCYTE",
    "mono": "MONOCYTE",
    "neutrophil": "NEUTROPHIL",
    "neutrophils": "NEUTROPHIL",
    "neu": "NEUTROPHIL",
}

EXCLUDE_DIR_KEYWORDS = {"mask", "masks", "ground", "gt", "annotation", "segment", "xml"}


def canonical_label(dirname: str) -> str | None:
    key = dirname.strip().lower().replace("-", "_").replace(" ", "_")
    return CLASS_ALIASES.get(key)


def is_excluded_path(path: Path, root: Path) -> bool:
    rel_parts = [p.lower() for p in path.relative_to(root).parts[:-1]]
    return any(any(kw in part for kw in EXCLUDE_DIR_KEYWORDS) for part in rel_parts)


def collect_bccd_unique(bccd_root: Path) -> list[dict]:
    """
    Chỉ lấy đúng 1 ảnh đại diện cho mỗi tế bào gốc trong bộ Kaggle blood-cells
    (loại bỏ ~35 bản nhân bản xoay của cùng 1 tế bào để tránh Data Leakage).
    """
    records = []
    if not bccd_root.exists():
        return records

    # 1. Lấy 277 ảnh gốc duy nhất từ TRAIN (theo prefix _<orig_id>_*.jpeg)
    train_dir = bccd_root / "TRAIN"
    if train_dir.exists():
        for cls in WBC_CLASSES:
            cls_dir = train_dir / cls
            if not cls_dir.exists():
                continue
            seen_ids = set()
            for img_path in sorted(cls_dir.glob("*.*")):
                if img_path.suffix.lower() not in IMG_EXTS:
                    continue
                parts = img_path.name.split("_")
                orig_id = parts[1] if (img_path.name.startswith("_") and len(parts) >= 3) else img_path.stem
                if orig_id in seen_ids:
                    continue
                seen_ids.add(orig_id)
                records.append({
                    "filepath": str(img_path.resolve()),
                    "label": cls,
                    "source": "BCCD",
                    "original_split": "TRAIN_UNIQUE",
                    "group_id": f"BCCD_TRAIN_{cls}_{orig_id}",
                })

    # 2. Lấy 71 ảnh gốc chưa xoay từ TEST_SIMPLE (nếu thiếu thì lấy unique từ TEST)
    simple_dir = bccd_root / "TEST_SIMPLE"
    fallback_test_dir = bccd_root / "TEST"
    use_dir = simple_dir if simple_dir.exists() else fallback_test_dir
    if use_dir.exists():
        for cls in WBC_CLASSES:
            cls_dir = use_dir / cls
            if not cls_dir.exists():
                continue
            seen_ids = set()
            for img_path in sorted(cls_dir.glob("*.*")):
                if img_path.suffix.lower() not in IMG_EXTS:
                    continue
                parts = img_path.name.split("_")
                orig_id = parts[1] if (img_path.name.startswith("_") and len(parts) >= 3) else img_path.stem
                if orig_id in seen_ids:
                    continue
                seen_ids.add(orig_id)
                records.append({
                    "filepath": str(img_path.resolve()),
                    "label": cls,
                    "source": "BCCD",
                    "original_split": "TEST_SIMPLE" if use_dir == simple_dir else "TEST_UNIQUE",
                    "group_id": f"BCCD_TEST_{cls}_{orig_id}",
                })
    return records


def collect_generic_source(source_root: Path, source_name: str) -> list[dict]:
    """Quét đệ quy thư mục ảnh của PBC Barcelona hoặc Raabin-WBC và ánh xạ về đúng 4 lớp WBC."""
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
            "original_split": p.parent.parent.name,
            "group_id": f"{source_name}_{lbl}_{p.stem}",
        })
    return records


def run_multisource_eda(project_root: Path, raw_dir: Path | None = None, max_per_source_class: int | None = None):
    raw_root = raw_dir if raw_dir else (project_root / "data" / "raw")
    processed_dir = project_root / "data" / "processed"
    fig_dir = project_root / "outputs" / "figures" / "01_eda"
    processed_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    all_records = []
    all_records.extend(collect_bccd_unique(raw_root / "blood-cells"))
    all_records.extend(collect_generic_source(raw_root / "pbc-barcelona", "PBC"))
    all_records.extend(collect_generic_source(raw_root / "raabin-wbc", "Raabin"))

    if not all_records:
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu trong {raw_root}. Vui lòng chạy `python src/download_multisource.py` trước!"
        )

    df = pd.DataFrame(all_records)
    if max_per_source_class:
        df = (
            df.groupby(["source", "label"], group_keys=False)
            .apply(lambda g: g.sample(n=min(len(g), max_per_source_class), random_state=42))
            .reset_index(drop=True)
        )

    # Phân tầng đồng thời theo (source + label) -> đảm bảo mọi nguồn và mọi lớp đều có mặt đều ở Train/Val/Test
    df["strat_key"] = df["source"] + "_" + df["label"]
    df_train, df_temp = train_test_split(
        df, test_size=0.30, stratify=df["strat_key"], random_state=42
    )
    df_val, df_test = train_test_split(
        df_temp, test_size=0.50, stratify=df_temp["strat_key"], random_state=42
    )

    cols = ["filepath", "label", "source", "original_split", "group_id"]
    df_train = df_train[cols].reset_index(drop=True)
    df_val = df_val[cols].reset_index(drop=True)
    df_test = df_test[cols].reset_index(drop=True)

    df_train.to_csv(processed_dir / "multisource_train.csv", index=False)
    df_val.to_csv(processed_dir / "multisource_val.csv", index=False)
    df_test.to_csv(processed_dir / "multisource_test.csv", index=False)

    # Bảng thống kê theo Nguồn × Lớp
    pivot = pd.crosstab(df["source"], df["label"]).reindex(columns=WBC_CLASSES, fill_value=0)
    pivot["Total"] = pivot.sum(axis=1)
    pivot.loc["TOTAL"] = pivot.sum(axis=0)
    pivot.to_csv(processed_dir / "multisource_summary.csv")

    print("\n=== THỐNG KÊ BỘ DỮ LIỆU ĐA NGUỒN (MULTI-SOURCE WBC – 100% ẢNH GỐC THẬT) ===")
    print(pivot)
    print(f"\nPhân chia chuẩn (70% / 15% / 15%): Train={len(df_train):,} | Val={len(df_val):,} | Test={len(df_test):,}")

    # Hình 1: Biểu đồ phân bố ảnh theo Nguồn và Lớp
    sns.set_theme(style="whitegrid")
    plot_df = pd.crosstab(df["label"], df["source"]).reindex(index=WBC_CLASSES, fill_value=0)
    ax = plot_df.plot(kind="bar", stacked=True, figsize=(9.5, 5.2), colormap="Set2", width=0.62)
    plt.title("Phân bố ảnh gốc thật 4 dòng Bạch cầu theo Nguồn dữ liệu (Multi-Source)", fontsize=12.5, fontweight="bold")
    plt.xlabel("Dòng Bạch cầu (WBC Classes)", fontsize=10.5)
    plt.ylabel("Số lượng ảnh gốc duy nhất", fontsize=10.5)
    plt.xticks(rotation=0)
    for c in ax.containers:
        labels = [f"{int(v)}" if v > 80 else "" for v in c.datavalues]
        ax.bar_label(c, labels=labels, label_type="center", fontsize=8.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fig_dir / "multisource_distribution.png", dpi=300)
    plt.close()

    # Hình 2: Minh họa Domain Shift giữa các nguồn hiện có
    sources = sorted(df["source"].unique())
    fig, axes = plt.subplots(len(sources), 4, figsize=(12, 3.0 * len(sources)))
    if len(sources) == 1:
        axes = np.expand_dims(axes, axis=0)
    fig.suptitle("Minh họa sự khác biệt miền ảnh (Domain Shift) giữa các nguồn dữ liệu gốc", fontsize=13, fontweight="bold")
    for r, src in enumerate(sources):
        for c, cls in enumerate(WBC_CLASSES):
            sub = df[(df["source"] == src) & (df["label"] == cls)]
            ax = axes[r, c]
            if len(sub) > 0:
                img = cv2.imread(sub.iloc[0]["filepath"])
                if img is not None:
                    h, w = img.shape[:2]
                    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                    ax.set_title(f"{src} | {cls}\n({w}×{h})", fontsize=9.5, fontweight="bold")
            ax.axis("off")
    plt.tight_layout()
    plt.savefig(fig_dir / "multisource_domain_comparison.png", dpi=300)
    plt.close()
    print(f"Đã lưu bảng chia tập tại {processed_dir} và biểu đồ tại {fig_dir}")


def main():
    parser = argparse.ArgumentParser(description="Chạy EDA & chia tập chuẩn cho bộ dữ liệu WBC đa nguồn.")
    parser.add_argument("--raw-dir", type=str, default=None, help="Đường dẫn thư mục raw (tùy chọn).")
    parser.add_argument("--max-per-source-class", type=int, default=None, help="Giới hạn tối đa mẫu mỗi (nguồn, lớp) nếu muốn cân bằng cứng.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    run_multisource_eda(
        project_root,
        raw_dir=Path(args.raw_dir) if args.raw_dir else None,
        max_per_source_class=args.max_per_source_class,
    )


if __name__ == "__main__":
    main()
