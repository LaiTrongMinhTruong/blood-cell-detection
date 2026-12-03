# CHECKLIST TIẾN ĐỘ ĐỒ ÁN XỬ LÝ ẢNH SỐ (PHÂN CÔNG NHÓM)
**Đề tài**: Hệ thống Phân tích, Phân loại & Phát hiện Tế bào máu (Blood Cell Classification & Detection)  
**Cấu trúc hệ thống (Hướng 2 – Combo 2 trong 1)**:
- **Module 1 (Classification)**: Phân loại 4 dòng Bạch cầu (*Eosinophil, Lymphocyte, Monocyte, Neutrophil*).
- **Module 2 (Detection & Counting)**: Phát hiện & đếm 3 loại tế bào máu (*RBC, WBC, Platelets*).

---

## 👥 PHÂN CÔNG TRÁCH NHIỆM THEO BAREM 330 ĐIỂM
- **Lại Trọng Minh Trường (21110934)**: Phụ trách **`1.1`**, **`1.2`**, **`1.3`**, **`2.1`** (+ viết phần báo cáo tương ứng).
- **2 Thành viên còn lại**: Phụ trách **`1.4`**, **`1.5`**, **`2.2`**, **`2.3`**, **`2.4`**, **`2.5`** (+ viết phần báo cáo tương ứng).
- **Cả nhóm cùng tổng hợp**: Phần **`3` (Hoàn thiện Báo cáo khoa học chuẩn IEEE ≥ 40 trang)**.

---

## ✅ PHẦN ĐẢM NHẬN CỦA TRƯỜNG (`1.1`, `1.2`, `1.3`, `2.1`)

### 📌 Mục 1.1 – Phân tích bài toán, đặc điểm ảnh đầu vào & Sơ đồ Pipeline tổng thể (20đ)
- [x] Phân tích đặc điểm ảnh kính hiển vi nhuộm Giemsa/Wright (kích thước, kênh màu RGB/HSV/LAB, điều kiện chiếu sáng, hiện tượng viền đen xoay).
- [ ] Vẽ sơ đồ Pipeline tổng thể 2 Module (Đầu vào $\rightarrow$ Tiền xử lý $\rightarrow$ Phân đoạn/Trích đặc trưng $\rightarrow$ Phân loại/Phát hiện $\rightarrow$ Đầu ra) cho báo cáo.
- [ ] Hoàn thiện nội dung Báo cáo mục 1.1 (Chương 1 & đầu Chương 4).

### 📌 Mục 1.2 – Cài đặt Tiền xử lý & Tăng cường ảnh (`src/preprocessing.py`) (20đ)
- [x] Cài đặt & so sánh bộ lọc khử nhiễu (`Gaussian`, `Median`, `Bilateral Filter`).
- [x] Cài đặt & so sánh cân bằng tương phản (`Global HE` vs `CLAHE` trên kênh `L` của `CIE-Lab`) kèm biểu đồ Histogram trước/sau.
- [x] Cài đặt hàm chuẩn hóa (`Resize`, `Normalize`) & Biến đổi hình học / Data Augmentation chuẩn Y khoa (Xoay, Lật, Zoom, Sáng nhẹ – không đổi Hue).
- [x] Xuất đầy đủ 3 bộ hình minh họa trước/sau 300 DPI tại `outputs/figures/02_preprocessing/`.
- [ ] Hoàn thiện nội dung Báo cáo mục 1.2 (giải thích lý do chọn từng kỹ thuật & tham số).

### 📌 Mục 1.3 – Cài đặt kỹ thuật/mô hình Xử lý ảnh & Nhận dạng chính (30đ)
- [x] Phân đoạn nhân bạch cầu (`src/image_pipeline.py`): Hybrid HSV+LAB $\rightarrow$ Otsu $\rightarrow$ Morphology (Opening $\rightarrow$ Closing) $\rightarrow$ Watershed $\rightarrow$ Contours & trích đặc trưng (Shape, Color, GLCM, HOG).
- [x] Huấn luyện mô hình nhận dạng chính – Module 1 (`notebooks/train_wbc_classifier_colab.ipynb`): MobileNetV2 & ResNet50 phân loại 4 dòng Bạch cầu.
- [x] Huấn luyện mô hình phát hiện chính – Module 2 (`notebooks/train_bccd_yolov8_colab.ipynb`): YOLOv8s phát hiện & đếm RBC / WBC / Platelets (`mAP@0.5 = 94.46%`).
- [ ] Hoàn thiện nội dung Báo cáo mục 1.3 (nguyên lý, công thức, tham số quan trọng, pseudo-code).

### 📌 Mục 2.1 – Xây dựng & Khảo sát bộ dữ liệu (`src/download_data.py`, `src/eda.py`) (20đ)
- [x] Tải & liên kết 2 nguồn dữ liệu chuẩn cùng gốc BCCD: Kaggle `blood-cells` (12,444 ảnh 4 dòng Bạch cầu) & GitHub `BCCD_Dataset` (364 ảnh, 4,886 boxes RBC/WBC/Platelets).
- [x] Thống kê kích thước, định dạng, phân bố lớp và phân chia tập chuẩn `Train / Validation / Test` (`data/processed/*.csv` & `bccd_yolo/`).
- [x] Xuất 4 bộ biểu đồ & ảnh mẫu EDA 300 DPI tại `outputs/figures/01_eda/`.
- [ ] Hoàn thiện nội dung Báo cáo mục 2.1 (Chương 3: Mô tả bài toán & Bộ dữ liệu).

---

## 🤝 PHẦN DÀNH CHO 2 THÀNH VIÊN CÒN LẠI (PULL REPO VỀ TỰ TRIỂN KHAI)
- [ ] **1.4**: Đề xuất & triển khai cải tiến so với phương pháp gốc (ví dụ: Fixed-Scale ROI, Attention, Grad-CAM...).
- [ ] **1.5**: Xây dựng giao diện/chương trình Demo (`app/`) cho phép nạp ảnh & hiển thị ảnh trung gian từng bước.
- [ ] **2.2**: Thực nghiệm & thu thập chỉ số đánh giá (Accuracy, Precision/Recall/F1, mAP@0.5, IoU, FPS).
- [ ] **2.3**: Phân tích định lượng & định tính (Ma trận nhầm lẫn, minh họa đúng/sai, Failure Analysis).
- [ ] **2.4**: Xây dựng & so sánh với mô hình Baseline (phương pháp cổ điển / mô hình gốc chưa cải tiến).
- [ ] **2.5**: Đánh giá độ bền vững (ảnh mờ, nhiễu, thiếu sáng) & thí nghiệm Ablation Study.

---

## 📝 TỔNG HỢP BÁO CÁO KHOA HỌC CHUẨN IEEE (≥ 40 TRANG)
- [ ] Ghép nội dung 3 thành viên, chuẩn hóa hình thức, đánh số bảng biểu/hình ảnh, trích dẫn IEEE đầy đủ.
