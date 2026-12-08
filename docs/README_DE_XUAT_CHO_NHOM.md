# Blood Cell Detection & Classification – Hệ thống Phát hiện và Phân loại Tế bào máu

*(Bản đề xuất nội dung `README.md` hoàn chỉnh chuẩn đồ án đại học để Trưởng nhóm cập nhật vào thư mục gốc khi tích hợp dự án)*

Đồ án cuối kỳ học phần **Xử lý ảnh số (Digital Image Processing)** — xây dựng hệ thống song hành 2 module kết hợp giữa **Xử lý ảnh số cổ điển (Classical DIP)**, **Học máy có tổ hợp (Soft-Voting Ensemble)** và **Học sâu (Deep Learning / Transfer Learning + YOLOv8)**:

1. **Module 1 – Phân loại 4 dòng Bạch cầu (`EOSINOPHIL`, `LYMPHOCYTE`, `MONOCYTE`, `NEUTROPHIL`):** trên bộ dữ liệu chính thức **Kaggle Blood Cells Dataset** (`paultimothymooney/blood-cells`, 12.444 ảnh chia chuẩn Train/Val/Test + 71 ảnh gốc `TEST_SIMPLE`).
2. **Module 2 – Phát hiện & Đếm 3 loại Tế bào máu (`RBC`, `WBC`, `Platelets`):** trên bộ dữ liệu chuẩn **BCCD Dataset** (364 ảnh kính hiển vi $640\times 480$, 4.886 bounding boxes).

---

## 1. Cấu trúc thư mục dự án

```text
blood-cell-detection/
├── data/
│   ├── raw/                       # [Git ignored] Dữ liệu gốc tải tự động qua scripts
│   └── processed/                 # File chia tập chuẩn train.csv, val.csv, test.csv & thống kê
├── docs/                          # Báo cáo học thuật từng mục, checklist phân công & hướng dẫn
├── models/                        # [Git ignored] Trọng số mô hình (.pkl, .pth, .pt)
├── notebooks/                     # Notebooks huấn luyện GPU trên Google Colab
│   ├── train_wbc_classifier_colab.ipynb     # MobileNetV2 & ResNet50 (Mục 1.3)
│   ├── train_bccd_yolov8_colab.ipynb        # YOLOv8s phát hiện RBC/WBC/Platelets (Mục 1.3)
│   └── train_wbc_improved_1_4_colab.ipynb   # ResNet50 + CBAM + Fixed-Scale ROI + Grad-CAM (Mục 1.4)
├── outputs/                       # Bảng số liệu CSV/JSON & Hình minh họa báo cáo 300 DPI
├── src/
│   ├── download_data.py           # [Mục 2.1] Tải dữ liệu Kaggle Blood Cells & BCCD
│   ├── eda.py                     # [Mục 2.1] Khảo sát dữ liệu, chia tập & xuất nhãn YOLO
│   ├── preprocessing.py           # [Mục 1.2] Khử nhiễu, CLAHE (CIE-Lab) & Data Augmentation
│   ├── image_pipeline.py          # [Mục 1.3] Phân đoạn Hybrid HSV+LAB, Otsu, Watershed & 346 đặc trưng
│   ├── improved_pipeline.py       # [Mục 1.4] Khử viền xoay, Song vùng Nhân-Bào tương, Fixed-Scale ROI & 418 đặc trưng
│   ├── evaluate_experiments.py    # [Mục 2.2] Thực nghiệm PSNR/SSIM, IoU/Dice, P/R/F1, Ablation & FPS
│   └── error_analysis.py          # [Mục 2.3] Ma trận nhầm lẫn, minh họa Đúng/Sai & chẩn đoán nguyên nhân lỗi
└── requirements.txt
```

---

## 2. Hướng dẫn cài đặt và chạy chương trình

```bash
# 1. Tạo môi trường ảo (khuyến nghị Python 3.10 - 3.12)
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

pip install -r requirements.txt

# 2. Tải dữ liệu chuẩn
git clone --depth 1 https://github.com/Shenggan/BCCD_Dataset.git data/raw/BCCD_Dataset
python src/download_data.py

# 3. Chạy các module xử lý ảnh và thực nghiệm
python src/preprocessing.py          # Mục 1.2
python src/image_pipeline.py         # Mục 1.3
python src/improved_pipeline.py      # Mục 1.4
python src/evaluate_experiments.py   # Mục 2.2
python src/error_analysis.py         # Mục 2.3
```
