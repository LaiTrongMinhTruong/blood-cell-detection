# CẤU TRÚC THƯ MỤC DỰ ÁN (PROJECT STRUCTURE)

Tài liệu này mô tả chi tiết vai trò của từng thư mục và tập tin trong đồ án cuối kỳ môn **Xử lý ảnh số**:  
**"Hệ thống Phân tích, Phân loại & Phát hiện Tế bào máu (Blood Cell Classification & Detection)"**.

---

## 1. Sơ đồ tổng quan cây thư mục

```text
project_cuoi_ky/
├── .venv/                         # Môi trường ảo Python 3.12 riêng cho dự án
├── requirements.txt               # Danh sách thư viện cần thiết (OpenCV, PyTorch, Streamlit...)
│
├── docs/                          # Toàn bộ tài liệu yêu cầu, kế hoạch & ảnh demo học tập
│   ├── CHECKLIST.md               # Bảng theo dõi tiến độ 7 giai đoạn bám sát barem 330 điểm
│   ├── PROJECT_STRUCTURE.md       # File này – giải thích cấu trúc thư mục & vai trò từng file
│   ├── YeuCau_DoAn_XuLyAnh.pdf    # File yêu cầu chính thức của môn học
│   ├── lua chon de tai va quy cach cham diem.odt  # Đề tài đăng ký & phiếu chấm 330 điểm
│   ├── MoTaTongQuatDeTai_Truong.txt               # Bản mô tả đề tài gửi cố vấn Y khoa
│   ├── demo_morphology_result.png # Ảnh demo trực quan Bài 0.3 (Opening vs Closing)
│   └── demo_watershed_result.png  # Ảnh demo trực quan Bài 0.4 (Otsu & Watershed)
│
├── data/                          # Toàn bộ dữ liệu ảnh (Raw & Processed)
│   ├── raw/                       # Dữ liệu gốc (chỉ đọc, không chỉnh sửa trực tiếp)
│   │   ├── blood-cells -> ...     # Symlink tới bộ Kaggle (12,444 ảnh 4 dòng Bạch cầu)
│   │   ├── BCCD_Dataset/          # Bản clone GitHub chính chủ BCCD (RBC, WBC, Platelets)
│   │   └── bccd-detection -> ...  # Symlink gọn tới BCCD_Dataset/BCCD
│   └── processed/                 # Dữ liệu đã làm sạch, chia tập & chuẩn hóa
│       ├── train.csv              # Danh sách 8,463 ảnh Train (Module 1 - Classification)
│       ├── val.csv                # Danh sách 1,494 ảnh Validation (Module 1)
│       ├── test.csv               # Danh sách 2,487 ảnh Test độc lập (Module 1)
│       ├── dataset_summary.csv    # Bảng thống kê số lượng ảnh 4 lớp bạch cầu
│       ├── bccd_summary.csv       # Bảng thống kê 4,886 bounding box (RBC/WBC/Platelets)
│       └── bccd_yolo/             # Dữ liệu chuẩn định dạng YOLOv8 (images/, labels/, data.yaml)
│
├── src/                           # Mã nguồn chính (Core Source Code)
│   ├── download_data.py           # Script tải & liên kết dataset Kaggle + BCCD GitHub
│   ├── eda.py                     # Script khảo sát dữ liệu, chia tập & vẽ biểu đồ 300 DPI
│   ├── image_pipeline.py          # [Giai đoạn 2] Pipeline Xử lý ảnh cổ điển & trích đặc trưng
│   ├── train_baseline.py          # [Giai đoạn 3] Huấn luyện mô hình Baseline (SVM / RF)
│   ├── gradcam.py                 # [Giai đoạn 3] Module vẽ bản đồ nhiệt giải thích AI (Grad-CAM)
│   └── evaluate.py                # [Giai đoạn 4] Đánh giá Test, Confusion Matrix & Ablation Study
│
├── notebooks/                     # Jupyter Notebooks chạy huấn luyện GPU trên Google Colab Pro
│   ├── train_wbc_classifier_colab.ipynb  # [Giai đoạn 3] Train MobileNetV2 / ResNet50 / EfficientNet
│   └── train_bccd_yolov8_colab.ipynb     # [Giai đoạn 3] Train YOLOv8 (RBC / WBC / Platelets)
│
├── models/                        # Lưu trữ trọng số mô hình đã huấn luyện (.pkl, .pth, .pt)
│   ├── baseline_svm.pkl           # Mô hình Baseline truyền thống (SVM / Random Forest)
│   ├── best_wbc_cnn.pth           # Trọng số CNN phân loại 4 dòng bạch cầu (tải từ Colab Pro)
│   └── best_bccd_yolov8.pt        # Trọng số YOLOv8 phát hiện RBC/WBC/Platelets (tải từ Colab Pro)
│
├── outputs/                       # Kết quả thực nghiệm & hình ảnh độ phân giải cao cho Báo cáo
│   └── figures/                   # Toàn bộ biểu đồ & ảnh minh họa 300 DPI chia theo từng Chương
│       ├── 01_eda/                # [Chương 3] Biểu đồ & ảnh mẫu Dataset (WBC + BCCD)
│       ├── 02_preprocessing/      # [Chương 4] So sánh bộ lọc & 6 bước Pipeline xử lý ảnh
│       ├── 03_classification/     # [Chương 5] Kết quả Module 1 (Baseline, ResNet50, Grad-CAM, Ablation)
│       └── 04_detection_yolo/     # [Chương 5] Kết quả Module 2 (YOLOv8 Loss, mAP, Confusion Matrix)
│
└── app/                           # Ứng dụng Web Demo trực quan (Streamlit)
    └── streamlit_app.py           # [Giai đoạn 5] Web App 2 chế độ: Phân loại WBC + Đếm RBC/WBC/Platelets
```

---

## 2. Nguyên tắc tổ chức & Quy ước làm việc
1. **Tách biệt Dữ liệu gốc (`data/raw/`) và Dữ liệu xử lý (`data/processed/`)**: Không bao giờ sửa hay xóa trực tiếp ảnh gốc để đảm bảo tính tái lập (*reproducibility*) của thí nghiệm.
2. **Tách biệt Huấn luyện (Colab Pro) và Suy luận/Demo (Local)**:
   * Các mô hình Deep Learning nặng được huấn luyện trên **Google Colab Pro** qua các notebook trong `notebooks/`.
   * File trọng số tốt nhất (`.pth`, `.pt`) được tải về thư mục `models/` để chạy đánh giá, Ablation Study và Web Demo Streamlit mượt mà trên máy local.
3. **Mọi hình ảnh phục vụ Báo cáo (≥ 40 trang)** đều được lưu tự động ở độ phân giải **300 DPI** trong `outputs/figures/` để đảm bảo in ấn sắc nét, có tiêu đề và chú thích khoa học rõ ràng.
