"""
Mục 2.1 (Nâng cấp Cross-Domain Đa bệnh viện): Tải & liên kết 3 bộ dữ liệu Bạch cầu chuẩn y khoa quốc tế.
  - Tập Train + Val (2 bệnh viện độc lập):
      1. PBC Barcelona (DM96, Tây Ban Nha) : unclesamulus/blood-cells-image-dataset (~9,080 ảnh 4 lớp WBC)
      2. Raabin-WBC (Iran, 2022)           : raabindata/raabin-wbc (~16,332 ảnh 4 lớp WBC)
  - Tập Test Độc lập ngoài miền (Unseen Hospital Test):
      3. Matek / Munich AML-LMU (Đức, 2019): umarsani1605/aml-cytomorphology-2 (~14,743 ảnh 4 lớp WBC: EOS, LYT, MON, NGS+NGB)

(Đã loại bỏ hoàn toàn bộ BCCD do số lượng tế bào gốc quá ít và có nhiễu đánh nhãn.)

Cách chạy:
  python src/download_multisource.py --sources pbc raabin matek
"""

import argparse
import os
import shutil
import subprocess
from pathlib import Path
import kagglehub


SOURCES_CONFIG = {
    "pbc": {
        "name": "PBC Barcelona (Acevedo et al., Hospital Clínic of Barcelona, CellaVision DM96)",
        "slugs": [
            "unclesamulus/blood-cells-image-dataset",
            "bzhbzh35/peripheral-blood-cell",
        ],
        "dst_dirname": "pbc-barcelona",
    },
    "raabin": {
        "name": "Raabin-WBC (Kouzehkanan et al., Scientific Reports 2022)",
        "slugs": [
            "raabindata/raabin-wbc",
            "s-airlab/raabinwbc-microscopic-blood-cell-dataset",
        ],
        "dst_dirname": "raabin-wbc",
    },
    "matek": {
        "name": "Matek / Munich AML-LMU (Matek et al., Nature Machine Intelligence 2019)",
        "slugs": [
            "umarsani1605/aml-cytomorphology-2",
            "debzillaa/wbc-dataset-aml-cytomorphology-jpg",
        ],
        "dst_dirname": "matek-munich-aml",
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
            link_dir(cached, dst)
            return cached
        except Exception as exc:
            last_err = exc
            print(f"  [!] Không tải được từ '{slug}': {exc}")
    print(f"  [LỖI] Không thể tải nguồn '{source_key}'. Lỗi gần nhất: {last_err}")
    return None


def main():
    parser = argparse.ArgumentParser(
        description="Tải 3 nguồn dataset WBC chuẩn quốc tế (PBC + Raabin cho Train/Val, Matek AML-LMU cho Test)."
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=["pbc", "raabin", "matek"],
        default=["pbc", "raabin", "matek"],
        help="Danh sách nguồn cần tải (mặc định: pbc raabin matek).",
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

    print("\nHoàn tất bước tải/liên kết dữ liệu! Bước tiếp theo: chạy `python src/eda_multisource.py`.")


if __name__ == "__main__":
    main()
