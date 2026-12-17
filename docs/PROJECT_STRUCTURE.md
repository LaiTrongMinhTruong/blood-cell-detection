# CẤU TRÚC THƯ MỤC DỰ ÁN NHÓM (PROJECT STRUCTURE)

Dự án đồ án cuối kỳ môn **Xử lý ảnh số**:  
**"Hệ thống Phân tích và Phân loại 4 dòng Tế bào Bạch cầu qua Ảnh kính hiển vi (WBC Classification)"**.

---

## 1. Sơ đồ cây thư mục chuẩn của nhóm

```text
project_cuoi_ky/
├── .gitignore                     # Loại trừ .venv, dữ liệu gốc & outputs/cache khi push Git
├── requirements.txt               # Thư viện chung của cả nhóm (OpenCV, PyTorch, Scikit-learn, Streamlit...)
│
├── docs/                          # Tài liệu yêu cầu, báo cáo & tiến độ nhóm
│   ├── BaoCao_DoAn_XuLyAnhSo.docx # Báo cáo đồ án chính thức chuẩn mẫu trường
│   ├── CHECKLIST.md               # Bảng phân công & theo dõi tiến độ từng thành viên (330 điểm)
│   ├── PROJECT_STRUCTURE.md       # File này – hướng dẫn cấu trúc thư mục cho các thành viên
│   ├── bao_cao_cho_truong.md      # Tài liệu ôn tập & giải thích chi tiết code (Mục 1.1–1.3, 2.1)
│   ├── bao_cao_muc_1_4.md         # Báo cáo chi tiết Cải tiến xử lý ảnh & 418 đặc trưng (Mục 1.4)
│   ├── bao_cao_muc_2_2.md         # Báo cáo Thực nghiệm & Đánh giá định lượng (Mục 2.2)
│   ├── bao_cao_muc_2_3.md         # Báo cáo Phân tích lỗi – Failure Analysis (Mục 2.3)
│   ├── NOTE_CHINH_SUA_MODEL_COLAB.md
│   └── YeuCau_DoAn_XuLyAnh.pdf
│
├── data/                          # Dữ liệu (Chạy src/download_data.py & src/eda.py để tái tạo data/raw)
│   ├── raw/                       # [Git ignored] Ảnh gốc tải từ Kaggle (paultimothymooney/blood-cells)
│   └── processed/                 # Bảng chia tập chuẩn & thống kê (Mục 2.1 – Trường phụ trách)
│       ├── train.csv              # 8,463 ảnh Train (4 dòng Bạch cầu)
│       ├── val.csv                # 1,494 ảnh Validation
│       ├── test.csv               # 2,487 ảnh Test độc lập
│       └── dataset_summary.csv    # Bảng thống kê phân bố 4 dòng Bạch cầu
│
├── src/                           # Mã nguồn lõi
│   ├── download_data.py           # [Mục 2.1 - Trường] Tải & liên kết bộ dữ liệu Kaggle Blood Cells
│   ├── eda.py                     # [Mục 2.1 - Trường] Thống kê EDA, chia tập & xuất biểu đồ phân bố
│   ├── draw_pipeline.py           # [Mục 1.1 - Trường] Vẽ sơ đồ Pipeline tổng thể 300 DPI
│   ├── preprocessing.py           # [Mục 1.2 - Trường] Khử nhiễu, CLAHE (LAB), Normalize & Augmentation
│   ├── image_pipeline.py          # [Mục 1.3 - Trường] Phân đoạn Hybrid HSV+LAB, Otsu/Morphology/Watershed & ROI
│   ├── improved_pipeline.py       # [Mục 1.4 - Đức] Khử góc đen, Dual-Zone Segmentation & 418 đặc trưng Huyết học
│   ├── evaluate_experiments.py    # [Mục 2.2 - Đức] Thực nghiệm định lượng (PSNR/SSIM, IoU/Dice, Acc/F1, FPS)
│   ├── error_analysis.py          # [Mục 2.3 - Đức] Phân tích trường hợp đúng/sai & Failure Analysis
│   ├── baseline_ml.py             # [Mục 2.4 - Luân] Mô hình Baseline cổ điển (SVM, Random Forest)
│   ├── dl_models.py               # [Mục 1.3/1.5] Nạp & suy luận MobileNetV2 / ResNet50 + Grad-CAM
│   ├── evaluate_robustness.py     # [Mục 2.5 - Luân] Đánh giá độ bền vững trên ảnh suy biến
│   └── generate_summary.py        # [Mục 2.4/2.5 - Luân] Tổng hợp bảng biểu & biểu đồ
│
├── notebooks/                     # Jupyter Notebooks huấn luyện GPU trên Google Colab
│   ├── train_wbc_classifier_colab.ipynb     # [Mục 1.3] Train MobileNetV2 & ResNet50 (4 dòng Bạch cầu)
│   └── train_wbc_improved_1_4_colab.ipynb   # [Mục 1.4] Train ResNet50 + CBAM Attention + Grad-CAM
│
├── models/                        # Trọng số các mô hình phân loại 4 dòng Bạch cầu (.pth)
│   ├── mobilenetv2_raw.pth
│   ├── mobilenetv2_fixed_roi.pth
│   ├── resnet50_raw.pth
│   └── resnet50_fixed_roi.pth
│
├── app/                           # [Mục 1.5 - Luân] Giao diện Demo trực quan (Streamlit)
│   └── streamlit_app.py
│
└── outputs/                       # Kết quả thực nghiệm & hình ảnh 300 DPI phục vụ Báo cáo
    ├── baseline_ml_metrics.json
    ├── colab_wbc_metrics.json
    ├── experiments_2_2/           # Bảng số liệu thực nghiệm Mục 2.2
    ├── experiments_2_3/           # Bảng phân tích lỗi Mục 2.3
    └── figures/
        ├── 01_eda/                # Biểu đồ & ảnh mẫu Dataset 4 dòng Bạch cầu
        ├── 02_preprocessing/      # Sơ đồ Pipeline, Tiền xử lý, Augmentation & 6 bước phân đoạn
        ├── 03_classification/     # Biểu đồ hội tụ, Confusion Matrix & Grad-CAM (CNN & Baseline)
        ├── 05_improvements/       # So sánh trực quan 5 bước Pipeline gốc vs Cải tiến 1.4
        ├── 06_evaluation_2_2/     # Biểu đồ đánh giá định lượng, ROC/PR & Feature Importance
        └── 07_error_analysis_2_3/ # Biểu đồ phân tích lỗi đúng/sai & nguyên nhân gốc rễ
```

---

## 2. Hướng dẫn nhanh cho thành viên mới pull repo về máy

```bash
# 1. Tạo môi trường ảo và cài thư viện chung
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 2. Tải lại bộ dữ liệu gốc & chạy EDA (Mục 2.1)
python src/download_data.py
python src/eda.py

# 3. Chạy kiểm thử module tiền xử lý (Mục 1.2) & ứng dụng Demo (Mục 1.5)
python src/preprocessing.py
streamlit run app/streamlit_app.py
```
