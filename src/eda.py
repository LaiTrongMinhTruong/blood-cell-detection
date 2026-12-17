from pathlib import Path
import cv2
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split


WBC_CLASSES = ["EOSINOPHIL", "LYMPHOCYTE", "MONOCYTE", "NEUTROPHIL"]


def collect_wbc_images(root_dir: Path, split_name: str):
    records = []
    split_dir = root_dir / split_name
    if not split_dir.exists():
        return records
    for cls in WBC_CLASSES:
        cls_dir = split_dir / cls
        if not cls_dir.exists():
            continue
        for img_path in sorted(cls_dir.glob("*.*")):
            if img_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                records.append({
                    "filepath": str(img_path.resolve()),
                    "label": cls,
                    "original_split": split_name,
                })
    return records


def run_wbc_classification_eda(project_root: Path):
    raw_dir = project_root / "data" / "raw" / "blood-cells"
    processed_dir = project_root / "data" / "processed"
    fig_dir = project_root / "outputs" / "figures" / "01_eda"
    processed_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    train_records = collect_wbc_images(raw_dir, "TRAIN")
    test_records = collect_wbc_images(raw_dir, "TEST")

    df_train_full = pd.DataFrame(train_records)
    df_test = pd.DataFrame(test_records)

    df_train, df_val = train_test_split(
        df_train_full,
        test_size=0.15,
        stratify=df_train_full["label"],
        random_state=42,
    )
    df_train = df_train.reset_index(drop=True)
    df_val = df_val.reset_index(drop=True)
    df_test = df_test.reset_index(drop=True)

    df_train.to_csv(processed_dir / "train.csv", index=False)
    df_val.to_csv(processed_dir / "val.csv", index=False)
    df_test.to_csv(processed_dir / "test.csv", index=False)

    print("=== THONG KE PHAN LOAI 4 DONG BACH CAU (KAGGLE BLOOD CELLS) ===")
    summary = pd.DataFrame({
        "Train": df_train["label"].value_counts(),
        "Val": df_val["label"].value_counts(),
        "Test": df_test["label"].value_counts(),
    }).loc[WBC_CLASSES]
    summary["Total"] = summary.sum(axis=1)
    print(summary)
    summary.to_csv(processed_dir / "dataset_summary.csv")

    # Bieu do phan bo 4 lop Bach cau
    sns.set_theme(style="whitegrid")
    ax = summary[["Train", "Val", "Test"]].plot(
        kind="bar", figsize=(9, 5), color=["#2b5c8f", "#f2a900", "#d9534f"], width=0.68
    )
    plt.title("Phân bố số lượng ảnh 4 dòng Bạch cầu (Kaggle Blood Cells)", fontsize=13, fontweight="bold")
    plt.xlabel("Dòng Bạch cầu (WBC Classes)", fontsize=10.5)
    plt.ylabel("Số lượng ảnh", fontsize=11)
    plt.xticks(rotation=0)
    for container in ax.containers:
        ax.bar_label(container, fontsize=8.5, padding=2)
    plt.tight_layout()
    plt.savefig(fig_dir / "eda_class_distribution.png", dpi=300)
    plt.close()

    # Luoi anh mau 4 lop Bach cau (moi lop 4 anh)
    fig, axes = plt.subplots(4, 4, figsize=(11, 10))
    fig.suptitle("Ảnh mẫu 4 dòng Bạch cầu trong tập dữ liệu Kaggle Blood Cells", fontsize=13.5, fontweight="bold")
    for r, cls in enumerate(WBC_CLASSES):
        sub = df_train[df_train["label"] == cls].head(4)
        for c, (_, row) in enumerate(sub.iterrows()):
            img_rgb = cv2.cvtColor(cv2.imread(row["filepath"]), cv2.COLOR_BGR2RGB)
            axes[r, c].imshow(img_rgb)
            axes[r, c].axis("off")
            if c == 0:
                axes[r, c].set_title(cls, fontsize=10.5, fontweight="bold", loc="left")
    plt.tight_layout()
    plt.savefig(fig_dir / "eda_sample_grid.png", dpi=300)
    plt.close()
    print(f"Da luu bieu do EDA tai: {fig_dir}")


def main():
    project_root = Path(__file__).resolve().parent.parent
    run_wbc_classification_eda(project_root)


if __name__ == "__main__":
    main()
