# CHECKLIST TIẾN ĐỘ ĐỒ ÁN XỬ LÝ ẢNH SỐ (PHÂN CÔNG NHÓM)
**Đề tài**: Hệ thống Phân tích và Phân loại 4 dòng Tế bào Bạch cầu qua Ảnh kính hiển vi (WBC Classification)  
**Phạm vi hệ thống**: Phân loại chuyên sâu 4 dòng Bạch cầu (*Eosinophil, Lymphocyte, Monocyte, Neutrophil*) trên bộ dữ liệu Kaggle `blood-cells` (12,444 ảnh).

---

## 👥 PHÂN CÔNG TRÁCH NHIỆM THEO BAREM 330 ĐIỂM
- **Lại Trọng Minh Trường (21110934)**: Phụ trách **`1.1`**, **`1.2`**, **`1.3`**, **`2.1`** (+ viết phần báo cáo tương ứng).
- **Võ Lê Hoàng Đức (24133013)**: Phụ trách **`1.4`**, **`2.2`**, **`2.3`** (+ viết phần báo cáo tương ứng).
- **Duy Luân**: Phụ trách **`1.5`**, **`2.4`**, **`2.5`** (+ viết phần báo cáo tương ứng).
- **Cả nhóm cùng tổng hợp**: Phần **`3` (Hoàn thiện Báo cáo khoa học chuẩn mẫu trường)**.

---

## ✅ PHẦN ĐẢM NHẬN CỦA TRƯỜNG (`1.1`, `1.2`, `1.3`, `2.1`)

### 📌 Mục 1.1 – Phân tích bài toán, đặc điểm ảnh đầu vào & Sơ đồ Pipeline tổng thể (20đ)
- [x] Phân tích đặc điểm ảnh kính hiển vi nhuộm Giemsa/Wright (kích thước `320×240`, kênh màu RGB/HSV/LAB, điều kiện chiếu sáng, hiện tượng 4 góc đen xoay).
- [x] Vẽ sơ đồ Pipeline tổng thể 300 DPI (`src/draw_pipeline.py` $\rightarrow$ `outputs/figures/02_preprocessing/overall_pipeline_architecture.png`).
- [x] Hoàn thiện nội dung Báo cáo mục 1.1 (Chương 1 & đầu Chương 4).

### 📌 Mục 1.2 – Cài đặt Tiền xử lý & Tăng cường ảnh (`src/preprocessing.py`) (20đ)
- [x] Cài đặt & so sánh bộ lọc khử nhiễu (`Gaussian`, `Median`, `Bilateral Filter`).
- [x] Cài đặt & so sánh cân bằng tương phản (`Global HE` vs `CLAHE` trên kênh `L` của `CIE-Lab`) kèm biểu đồ Histogram trước/sau.
- [x] Cài đặt hàm chuẩn hóa (`Resize`, `Normalize`) & Biến đổi hình học / Data Augmentation chuẩn Y khoa (Xoay, Lật, Zoom, Sáng nhẹ – không đổi Hue).
- [x] Xuất đầy đủ bộ hình minh họa trước/sau 300 DPI tại `outputs/figures/02_preprocessing/`.
- [x] Hoàn thiện nội dung Báo cáo mục 1.2 (giải thích lý do chọn từng kỹ thuật & tham số).

### 📌 Mục 1.3 – Cài đặt kỹ thuật/mô hình Xử lý ảnh & Nhận dạng chính (30đ)
- [x] Phân đoạn nhân bạch cầu (`src/image_pipeline.py`): Hybrid HSV+LAB $\rightarrow$ Otsu $\rightarrow$ Morphology (Opening $\rightarrow$ Closing) $\rightarrow$ Watershed $\rightarrow$ Contours & trích đặc trưng (Shape, Color, GLCM, HOG).
- [x] Huấn luyện mô hình nhận dạng chính (`notebooks/train_wbc_classifier_colab.ipynb`): MobileNetV2 & ResNet50 phân loại 4 dòng Bạch cầu.
- [x] Hoàn thiện nội dung Báo cáo mục 1.3 (nguyên lý, công thức, tham số quan trọng, pseudo-code).

### 📌 Mục 2.1 – Xây dựng & Khảo sát bộ dữ liệu (`src/download_data.py`, `src/eda.py`) (20đ)
- [x] Tải & liên kết bộ dữ liệu Kaggle `paultimothymooney/blood-cells` (12,444 ảnh 4 dòng Bạch cầu).
- [x] Thống kê kích thước, định dạng, phân bố lớp và phân chia tập chuẩn `Train / Validation / Test` (`data/processed/*.csv`).
- [x] Xuất biểu đồ & ảnh mẫu EDA 300 DPI tại `outputs/figures/01_eda/`.
- [x] Hoàn thiện nội dung Báo cáo mục 2.1 (Chương 3: Mô tả bài toán & Bộ dữ liệu).

---

## 🤝 PHẦN CỦA ĐỨC (`1.4`, `2.2`, `2.3`) & LUÂN (`1.5`, `2.4`, `2.5`)
- [x] **1.4 (Đức)**: Cải tiến xử lý ảnh (Border-Artifact Clean, Dual-Zone Segmentation, Fixed-Scale ROI, 418 đặc trưng Huyết học + `HistGradientBoosting` đạt `93.81%` Test Acc).
- [x] **2.2 (Đức)**: Thực nghiệm & thu thập chỉ số đánh giá (PSNR/SSIM, IoU/Dice, Accuracy/Precision/Recall/F1, ROC-AUC, FPS).
- [x] **2.3 (Đức)**: Phân tích định lượng & định tính (Ma trận nhầm lẫn, minh họa đúng/sai, Failure Analysis).
- [x] **1.5 (Luân)**: Xây dựng giao diện Demo (`app/streamlit_app.py`) cho phép nạp ảnh & hiển thị ảnh trung gian từng bước.
- [x] **2.4 (Luân)**: Xây dựng & so sánh với mô hình Baseline (`src/baseline_ml.py`: SVM / Random Forest).
- [x] **2.5 (Luân)**: Đánh giá độ bền vững trên ảnh suy biến (`src/evaluate_robustness.py`).

---

## 📝 TỔNG HỢP BÁO CÁO KHOA HỌC
- [ ] Ghép phần báo cáo `1.5`, `2.4`, `2.5` của Luân vào `docs/BaoCao_DoAn_XuLyAnhSo.docx` và hoàn thiện trích dẫn, mục lục.
