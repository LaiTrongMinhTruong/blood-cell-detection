# CẤU TRÚC THƯ MỤC DỰ ÁN NHÓM (PROJECT STRUCTURE)

Dự án đồ án cuối kỳ môn **Xử lý ảnh số**:  
**"Hệ thống Phân tích, Phân loại & Phát hiện Tế bào máu (Blood Cell Classification & Detection)"**.

---

## 1. Sơ đồ cây thư mục chuẩn của nhóm

```text
project_cuoi_ky/
├── .gitignore                     # Loại trừ .venv, dữ liệu gốc nặng & trọng số >100MB khi push Git
├── requirements.txt               # Thư viện chung của cả nhóm (OpenCV, PyTorch, Scikit-learn, Streamlit...)
│
├── docs/                          # Tài liệu yêu cầu, phân công & tiến độ nhóm
│   ├── CHECKLIST.md               # Bảng phân công & theo dõi tiến độ từng thành viên (330 điểm)
│   ├── PROJECT_STRUCTURE.md       # File này – hướng dẫn cấu trúc thư mục cho các thành viên
│   ├── YeuCau_DoAn_XuLyAnh.pdf    # Yêu cầu chính thức của môn học
│   ├── lua chon de tai va quy cach cham diem.odt  # Đề tài đăng ký & phiếu chấm 330 điểm
│   └── MoTaTongQuatDeTai_Truong.txt               # Bản mô tả đề tài tham khảo cố vấn Y khoa
│
├── data/                          # Dữ liệu (Chạy src/download_data.py & src/eda.py để tái tạo data/raw)
│   ├── raw/                       # [Git ignored] Ảnh gốc tải từ Kaggle & GitHub BCCD
│   └── processed/                 # Bảng chia tập chuẩn & thống kê (Mục 2.1 – Trường phụ trách)
│       ├── train.csv              # 8,463 ảnh Train (Module 1 - 4 dòng Bạch cầu)
│       ├── val.csv                # 1,494 ảnh Validation (Module 1)
│       ├── test.csv               # 2,487 ảnh Test độc lập (Module 1)
│       ├── dataset_summary.csv    # Bảng thống kê phân bố 4 dòng Bạch cầu
│       └── bccd_summary.csv       # Bảng thống kê 4,886 bounding box (RBC / WBC / Platelets)
│
├── src/                           # Mã nguồn lõi
│   ├── download_data.py           # [Mục 2.1 - Trường] Tải & liên kết bộ dữ liệu Kaggle + BCCD GitHub
│   ├── eda.py                     # [Mục 2.1 - Trường] Thống kê EDA, chia tập & xuất dữ liệu chuẩn YOLO
│   └── preprocessing.py           # [Mục 1.2 - Trường] Khử nhiễu, CLAHE (LAB), Normalize & Augmentation
│   # --> Các thành viên khác bổ sung module Phân đoạn, Baseline, Deep Learning, Evaluation vào đây!
│
├── notebooks/                     # Dành cho các thành viên đặt Jupyter Notebook huấn luyện trên Colab
├── models/                        # [Git ignored weights] Lưu file trọng số (.pkl, .pth, .pt) sau khi train
├── app/                           # Dành cho thành viên phụ trách Mục 1.5 xây dựng Web/Desktop Demo
│
└── outputs/                       # Hình ảnh & biểu đồ 300 DPI phục vụ Báo cáo (chia theo từng Chương)
    └── figures/
        ├── 01_eda/                # [Mục 2.1 - Trường] 4 biểu đồ & ảnh mẫu Dataset (Chương 3)
        └── 02_preprocessing/      # [Mục 1.2 - Trường] 3 bộ hình minh họa Tiền xử lý & Augmentation
```

---

## 2. Hướng dẫn nhanh cho thành viên mới pull repo về máy

```bash
# 1. Tạo môi trường ảo và cài thư viện chung
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 2. Tải lại bộ dữ liệu gốc & dữ liệu chuẩn YOLO (Mục 2.1)
git clone --depth 1 https://github.com/Shenggan/BCCD_Dataset.git data/raw/BCCD_Dataset
python src/download_data.py
python src/eda.py

# 3. Chạy kiểm thử module tiền xử lý (Mục 1.2)
python src/preprocessing.py
```
