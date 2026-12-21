"""
Mục 2.1 (Nâng cấp Đa nguồn – Multi-Source): Tải & liên kết 3 nguồn dữ liệu Bạch cầu chuẩn quốc tế.
  1. BCCD / Kaggle Blood Cells : paultimothymooney/blood-cells (chỉ trích 348 ảnh tiêu bản gốc không trùng xoay)
  2. PBC Barcelona (DM96)      : unclesamulus/blood-cells-image-dataset (~9,080 ảnh gốc thật 4 lớp WBC)
  3. Raabin-WBC (2022)         : s-airlab/raabinwbc-microscopic-blood-cell-dataset (~14,213 ảnh gốc thật 4 lớp WBC)

LƯU Ý: Chạy script này khi có Wi-Fi hoặc chạy trực tiếp trên Google Colab (tốc độ cao, không tốn 4G).
Hỗ trợ tải từng nguồn riêng lẻ qua cờ CLI:
  python src/download_multisource.py --sources bccd pbc raabin
"""

import argparse
import os
import shutil
import subprocess
from pathlib import Path
import kagglehub


SOURCES_CONFIG = {
    "bccd": {
        "name": "BCCD / Kaggle Blood Cells",
        "slugs": ["paultimothymooney/blood-cells"],
        "dst_dirname": "blood-cells-full",
    },
    "pbc": {
        "name": "PBC Barcelona (Acevedo et al., CellaVision DM96)",
        "slugs": [
            "unclesamulus/blood-cells-image-dataset",
            "bzhbzh35/peripheral-blood-cell",
        ],
        "dst_dirname": "pbc-barcelona",
    },
    "raabin": {
        "name": "Raabin-WBC (Kouzehkanan et al., Scientific Reports 2022)",
        "slugs": [
            "s-airlab/raabinwbc-microscopic-blood-cell-dataset",
            "raabindata/raabin-wbc",
        ],
        "dst_dirname": "raabin-wbc",
    },
}


def link_dir(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if os.path.isjunction(dst) or dst.is_symlink():
        dst.unlink()
    elif dst.exists():
        shutil.rmtree(dst)
    try:
        os.symlink(src, dst, target_is_directory=True)
        print(f"  -> Đã liên kết: {dst} -> {src}")
    except OSError:
        if os.name == "nt":
            subprocess.run(["cmd", "/c", "mklink", "/J", str(dst), str(src)], check=True)
            print(f"  -> Đã tạo junction: {dst} -> {src}")
        else:
            shutil.copytree(src, dst)
            print(f"  -> Đã sao chép: {src} -> {dst}")


def download_source(source_key: str, raw_root: Path) -> Path | None:
    cfg = SOURCES_CONFIG[source_key]
    print(f"\n[{source_key.upper()}] Đang tải: {cfg['name']}...")
    last_err = None
    for slug in cfg["slugs"]:
        try:
            cached = Path(kagglehub.dataset_download(slug))
            print(f"  -> Tải thành công từ '{slug}' tại: {cached}")
            dst = raw_root / cfg["dst_dirname"]
            if source_key == "bccd":
                # Ưu tiên liên kết thẳng thư mục images nếu tồn tại
                sub = cached / "dataset2-master" / "dataset2-master" / "images"
                link_dir(sub if sub.exists() else cached, raw_root / "blood-cells")
            else:
                link_dir(cached, dst)
            return cached
        except Exception as exc:
            last_err = exc
            print(f"  [!] Không tải được từ '{slug}': {exc}")
    print(f"  [LỖI] Không thể tải nguồn '{source_key}'. Lỗi gần nhất: {last_err}")
    return None


def main():
    parser = argparse.ArgumentParser(description="Tải 3 nguồn dataset WBC chuẩn quốc tế qua kagglehub.")
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=["bccd", "pbc", "raabin"],
        default=["bccd", "pbc", "raabin"],
        help="Danh sách nguồn cần tải (mặc định: cả 3 nguồn).",
    )
    parser.add_argument(
        "--raw-dir",
        type=str,
        default=None,
        help="Thư mục lưu dữ liệu gốc (mặc định: <project_root>/data/raw).",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    raw_root = Path(args.raw_dir) if args.raw_dir else (project_root / "data" / "raw")
    raw_root.mkdir(parents=True, exist_ok=True)

    print(f"Thư mục lưu dữ liệu gốc: {raw_root}")
    for key in args.sources:
        download_source(key, raw_root)

    print("\nHoàn tất bước tải/liên kết dữ liệu đa nguồn! Bước tiếp theo: chạy `python src/eda_multisource.py`.")


if __name__ == "__main__":
    main()
