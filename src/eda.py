from pathlib import Path
import shutil
import xml.etree.ElementTree as ET
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split


WBC_CLASSES = ["EOSINOPHIL", "LYMPHOCYTE", "MONOCYTE", "NEUTROPHIL"]
BCCD_CLASSES = ["RBC", "WBC", "Platelets"]
BCCD_CLASS_TO_ID = {name: idx for idx, name in enumerate(BCCD_CLASSES)}
BCCD_COLORS = {
    "RBC": (220, 70, 50),        # Do cam
    "WBC": (130, 50, 220),       # Tim
    "Platelets": (30, 180, 90),  # Xanh la
}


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
    fig_dir = project_root / "outputs" / "figures"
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

    print("=== [MODULE 1] THONG KE CLASSIFICATION (4 DONG BACH CAU) ===")
    summary = pd.DataFrame({
        "Train": df_train["label"].value_counts(),
        "Val": df_val["label"].value_counts(),
        "Test": df_test["label"].value_counts(),
    }).loc[WBC_CLASSES]
    summary["Total"] = summary.sum(axis=1)
    print(summary)
    summary.to_csv(processed_dir / "dataset_summary.csv")


def parse_voc_xml(xml_path: Path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    size = root.find("size")
    w = int(size.find("width").text)
    h = int(size.find("height").text)
    boxes = []
    for obj in root.findall("object"):
        name = obj.find("name").text.strip()
        if name not in BCCD_CLASS_TO_ID:
            continue
        bnd = obj.find("bndbox")
        xmin = max(0, min(w, int(float(bnd.find("xmin").text))))
        ymin = max(0, min(h, int(float(bnd.find("ymin").text))))
        xmax = max(0, min(w, int(float(bnd.find("xmax").text))))
        ymax = max(0, min(h, int(float(bnd.find("ymax").text))))
        if xmax > xmin and ymax > ymin:
            boxes.append((name, xmin, ymin, xmax, ymax))
    return w, h, boxes


def run_bccd_detection_eda(project_root: Path):
    bccd_dir = project_root / "data" / "raw" / "bccd-detection"
    img_dir = bccd_dir / "JPEGImages"
    ann_dir = bccd_dir / "Annotations"
    processed_dir = project_root / "data" / "processed"
    yolo_dir = processed_dir / "bccd_yolo"
    fig_dir = project_root / "outputs" / "figures"

    if not ann_dir.exists() or not img_dir.exists():
        raise FileNotFoundError(f"Khong tim thay BCCD detection tai {bccd_dir}. Chay download_data.py truoc!")

    samples = []
    box_counts_total = {c: 0 for c in BCCD_CLASSES}
    img_shapes = set()

    for xml_path in sorted(ann_dir.glob("*.xml")):
        stem = xml_path.stem
        img_path = img_dir / f"{stem}.jpg"
        if not img_path.exists():
            continue
        w, h, boxes = parse_voc_xml(xml_path)
        if not boxes:
            continue
        img_shapes.add((h, w, 3))
        per_cls = {c: 0 for c in BCCD_CLASSES}
        for name, *_ in boxes:
            per_cls[name] += 1
            box_counts_total[name] += 1
        samples.append({
            "stem": stem,
            "img_path": str(img_path.resolve()),
            "xml_path": str(xml_path.resolve()),
            "width": w,
            "height": h,
            "boxes": boxes,
            **per_cls,
        })

    # Chia 70% Train / 15% Val / 15% Test
    train_s, temp_s = train_test_split(samples, test_size=0.30, random_state=42)
    val_s, test_s = train_test_split(temp_s, test_size=0.50, random_state=42)
    splits = {"train": train_s, "val": val_s, "test": test_s}

    # Xuat thu muc chuan YOLO (de dong goi len Colab Pro train YOLOv8 cuc nhanh)
    if yolo_dir.exists():
        shutil.rmtree(yolo_dir)
    for split_name, split_items in splits.items():
        (yolo_dir / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (yolo_dir / "labels" / split_name).mkdir(parents=True, exist_ok=True)
        for item in split_items:
            shutil.copy2(item["img_path"], yolo_dir / "images" / split_name / f"{item['stem']}.jpg")
            w, h = item["width"], item["height"]
            yolo_lines = []
            for name, xmin, ymin, xmax, ymax in item["boxes"]:
                cls_id = BCCD_CLASS_TO_ID[name]
                xc = ((xmin + xmax) / 2.0) / w
                yc = ((ymin + ymax) / 2.0) / h
                bw = (xmax - xmin) / w
                bh = (ymax - ymin) / h
                yolo_lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            (yolo_dir / "labels" / split_name / f"{item['stem']}.txt").write_text("\n".join(yolo_lines))

    # Tao file data.yaml chuan Ultralytics YOLOv8
    yaml_content = (
        "path: /content/bccd_yolo\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n\n"
        "names:\n"
        "  0: RBC\n"
        "  1: WBC\n"
        "  2: Platelets\n"
    )
    (yolo_dir / "data.yaml").write_text(yaml_content)

    # Thong ke theo split
    split_stats = {}
    for split_name, split_items in splits.items():
        split_stats[split_name.capitalize()] = {
            c: sum(it[c] for it in split_items) for c in BCCD_CLASSES
        }
    df_bccd_summary = pd.DataFrame(split_stats).loc[BCCD_CLASSES]
    df_bccd_summary["Total"] = df_bccd_summary.sum(axis=1)
    df_bccd_summary.to_csv(processed_dir / "bccd_summary.csv")

    print("\n=== [MODULE 2] THONG KE DETECTION (BCCD: RBC / WBC / PLATELETS) ===")
    print(f"Tong so anh co nhan : {len(samples)} (Train: {len(train_s)}, Val: {len(val_s)}, Test: {len(test_s)})")
    print(f"Kich thuoc (H,W,C)  : {img_shapes}")
    print(f"Tong so Bounding Box: {sum(box_counts_total.values()):,}")
    print(df_bccd_summary)

    # --- HINH 3: Bieu do phan bo so luong Bounding Box (RBC / WBC / Platelets) ---
    sns.set_theme(style="whitegrid")
    ax = df_bccd_summary[["Train", "Val", "Test"]].plot(
        kind="bar", figsize=(8.5, 5), color=["#2b5c8f", "#f2a900", "#d9534f"], width=0.68
    )
    plt.title("Phân bố số lượng đối tượng (Bounding Box) trên bộ BCCD Detection", fontsize=13, fontweight="bold")
    plt.xlabel("Loại tế bào máu (RBC: Hồng cầu, WBC: Bạch cầu, Platelets: Tiểu cầu)", fontsize=10.5)
    plt.ylabel("Số lượng đối tượng (Boxes)", fontsize=11)
    plt.xticks(rotation=0)
    for container in ax.containers:
        ax.bar_label(container, fontsize=8.5, padding=2)
    plt.tight_layout()
    plt.savefig(fig_dir / "eda_bccd_box_distribution.png", dpi=300)
    plt.close()

    # --- HINH 4: 4 anh mau ve Bounding Box 3 mau (RBC, WBC, Platelets) ---
    # Chon 4 anh co du ca 3 loai RBC, WBC, Platelets de minh hoa dep nhat
    rich_samples = [s for s in train_s if s["RBC"] > 0 and s["WBC"] > 0 and s["Platelets"] > 0][:4]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    fig.suptitle("Minh họa nhãn Ground-Truth bộ BCCD (Đỏ cam: RBC | Tím: WBC | Xanh lá: Platelets)", fontsize=13.5, fontweight="bold")

    for ax, item in zip(axes.ravel(), rich_samples):
        img_rgb = cv2.cvtColor(cv2.imread(item["img_path"]), cv2.COLOR_BGR2RGB)
        for name, xmin, ymin, xmax, ymax in item["boxes"]:
            color = BCCD_COLORS[name]
            cv2.rectangle(img_rgb, (xmin, ymin), (xmax, ymax), color, 2)
            cv2.putText(
                img_rgb, name, (xmin, max(14, ymin - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA
            )
        ax.imshow(img_rgb)
        ax.set_title(
            f"{item['stem']}.jpg | RBC: {item['RBC']} | WBC: {item['WBC']} | Platelets: {item['Platelets']}",
            fontsize=10.5, fontweight="bold"
        )
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(fig_dir / "eda_bccd_samples.png", dpi=300)
    plt.close()
    print(f"Da xuat du lieu chuan YOLO tai: {yolo_dir}")
    print(f"Da luu bieu do BCCD tai: {fig_dir}")


def main():
    project_root = Path(__file__).resolve().parent.parent
    run_wbc_classification_eda(project_root)
    run_bccd_detection_eda(project_root)


if __name__ == "__main__":
    main()
