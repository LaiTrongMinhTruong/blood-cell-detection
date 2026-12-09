import os
import shutil
import subprocess
from pathlib import Path
import kagglehub


def link_dir(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if os.path.isjunction(dst) or dst.is_symlink():
        dst.unlink()
    elif dst.exists():
        shutil.rmtree(dst)
    try:
        os.symlink(src, dst, target_is_directory=True)
        print(f"Da lien ket: {dst} -> {src}")
    except OSError:
        if os.name == "nt":
            subprocess.run(["cmd", "/c", "mklink", "/J", str(dst), str(src)], check=True)
            print(f"Da tao junction: {dst} -> {src}")
        else:
            shutil.copytree(src, dst)
            print(f"Da sao chep: {src} -> {dst}")


def main():
    project_root = Path(__file__).resolve().parent.parent
    raw_root = project_root / "data" / "raw"

    print("Dang kiem tra/tai dataset 'paultimothymooney/blood-cells' via kagglehub...")
    cached_path = Path(kagglehub.dataset_download("paultimothymooney/blood-cells"))
    print(f"Cache path: {cached_path}")

    # 1. Module 1: Classification (4 dong Bach cau - dataset2-master)
    cls_src = cached_path / "dataset2-master" / "dataset2-master" / "images"
    cls_dst = raw_root / "blood-cells"
    if cls_src.exists():
        link_dir(cls_src, cls_dst)
        for split in ["TRAIN", "TEST", "TEST_SIMPLE"]:
            split_path = cls_dst / split
            if split_path.exists():
                classes = sorted([d.name for d in split_path.iterdir() if d.is_dir()])
                counts = {c: len(list((split_path / c).glob("*.*"))) for c in classes}
                print(f"  [Classification - {split}] -> {counts}")

    # 2. Module 2: Detection (RBC, WBC, Platelets - BCCD_Dataset chinh chu tu GitHub)
    bccd_git_src = raw_root / "BCCD_Dataset" / "BCCD"
    det_dst = raw_root / "bccd-detection"
    if bccd_git_src.exists():
        link_dir(bccd_git_src, det_dst)
        n_imgs = len(list((det_dst / "JPEGImages").glob("*.*")))
        n_xmls = len(list((det_dst / "Annotations").glob("*.xml")))
        print(f"  [Detection - BCCD Official] -> {n_imgs} anh JPEG, {n_xmls} file nhan XML")
    else:
        print("  [Luu y] Chua co BCCD_Dataset. Chay: git clone --depth 1 https://github.com/Shenggan/BCCD_Dataset.git data/raw/BCCD_Dataset")


if __name__ == "__main__":
    main()
