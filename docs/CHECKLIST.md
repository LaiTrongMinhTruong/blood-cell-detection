# CHECKLIST TIẾN ĐỘ ĐỒ ÁN XỬ LÝ ẢNH SỐ
**Đề tài**: Hệ thống Phân tích, Phân loại & Phát hiện Tế bào máu (Blood Cell Classification & Detection)  
**Định hướng (Hướng 2 – Combo 2 trong 1)**:
- **Module 1 (Chính – Classification)**: Phân loại chuyên sâu 4 dòng Bạch cầu (*Eosinophil, Lymphocyte, Monocyte, Neutrophil*) bằng Xử lý ảnh truyền thống + Baseline (SVM) + Deep Learning cải tiến (ROI + ResNet50/EfficientNet + Grad-CAM).
- **Module 2 (Mở rộng – Detection & Counting)**: Phát hiện và đếm tự động 3 loại tế bào máu **Hồng cầu (RBC), Bạch cầu (WBC), Tiểu cầu (Platelets)** bằng YOLOv8 (huấn luyện trên Google Colab Pro).

**Sinh viên thực hiện**: Lại Trọng Minh Trường - 21110934  
**Mục tiêu**: Hoàn thành xuất sắc đồ án, đạt điểm tối đa thang điểm 330/330.

---

## 🎯 GIAI ĐOẠN 0: NẠP KIẾN THỨC NỀN TẢNG CẦN THIẾT
- [x] **0.1. Không gian màu (Color Spaces)**: Hiểu và ứng dụng RGB vs HSV vs LAB trong việc tách nhân tế bào máu.
- [x] **0.2. Nâng cao tương phản cục bộ**: Hiểu giải thuật Histogram Equalization và CLAHE (Contrast Limited Adaptive Histogram Equalization).
- [x] **0.3. Xử lý hình thái học (Morphology)**: Nắm vững Dilation, Erosion, Opening, Closing để dọn nhiễu và làm liền mạch đường viền tế bào.
- [x] **0.4. Phân vùng ảnh (Segmentation)**: Nắm vững kỹ thuật phân ngưỡng Otsu Thresholding và giải thuật Watershed tách tế bào chạm nhau.
- [x] **0.5. Đo đạc & Trích xuất đặc trưng**: Tìm Contour, tính chu vi/diện tích/độ tròn tế bào; hiểu trích xuất đặc trưng HOG & Texture (GLCM).
- [x] **0.6. Học sâu cho ảnh y tế**: Nắm vững Transfer Learning (MobileNetV2 / ResNet), Data Augmentation phù hợp với tế bào vi thể, kỹ thuật trực quan hóa mô hình (Grad-CAM).

---

## 📊 GIAI ĐOẠN 1: THU THẬP & KHÁO SÁT DỮ LIỆU (DATASET & EDA)
- [x] **1.1. Tải và tổ chức Dataset**: Tải bộ dữ liệu chuẩn Blood Cells Dataset (gồm `dataset2-master` 12,444 ảnh Classification & `dataset-master` BCCD Detection).
- [x] **1.2. Phân tích khám phá (EDA) – Module 1 (4 dòng Bạch cầu)**: Thống kê số lượng từng lớp (Eosinophil, Lymphocyte, Monocyte, Neutrophil), kích thước ảnh, cân bằng lớp.
- [x] **1.3. Phân chia dữ liệu – Module 1**: Chia tập Train / Validation / Test chuẩn khoa học và lưu danh sách CSV.
- [x] **1.4. Trực quan hóa mẫu ảnh – Module 1**: Vẽ biểu đồ phân bố và lưới ảnh mẫu 4 dòng bạch cầu 300 DPI.
- [x] **1.5. Khảo sát & Chuẩn hóa dữ liệu – Module 2 (BCCD Detection: RBC / WBC / Platelets)**:
  - [x] Thống kê số ảnh & số lượng bounding box của `RBC`, `WBC`, `Platelets` từ file XML.
  - [x] Chuyển đổi nhãn Pascal VOC (`.xml`) sang chuẩn YOLO (`.txt`), chia Train / Val / Test (70% - 15% - 15%) và xuất `data.yaml`.
  - [x] Vẽ biểu đồ phân bố đối tượng & ảnh mẫu có bounding box 3 màu đưa vào báo cáo.

---

## 🔬 GIAI ĐOẠN 2: XÂY DỰNG PIPELINE XỬ LÝ ẢNH TRUYỀN THỐNG (CLASSICAL CV)
- [ ] **2.1. Module Tiền xử lý (Preprocessing)**:
  - [ ] Chuyển đổi không gian màu phù hợp để cô lập nhân tế bào (nhuộm Giemsa tím/xanh).
  - [ ] Áp dụng bộ lọc khử nhiễu (Gaussian / Bilateral / Median filter) kèm so sánh chất lượng.
  - [ ] Áp dụng CLAHE trên kênh L (LAB) làm nổi bật cấu trúc hạt trong tế bào bạch cầu.
- [ ] **2.2. Module Phân vùng (Segmentation) & Tách biên**:
  - [ ] Phân ngưỡng Otsu trên kênh S (HSV) để tạo mặt nạ nhị phân nhân tế bào (miễn nhiễm viền đen góc ảnh).
  - [ ] Dùng phép biến đổi hình thái học (Morphological Opening $\rightarrow$ Closing) xóa nhiễu nền & vá lỗ nhân.
  - [ ] Áp dụng Watershed Algorithm để tách rời các cụm tế bào dính vào nhau.
- [ ] **2.3. Module Đếm tế bào & Trích xuất đặc trưng**:
  - [ ] Tìm contours, đếm số lượng tế bào và cắt vùng quan tâm (ROI Crop) đưa vào phân loại.
  - [ ] Trích xuất các đặc trưng hình thái (Diện tích, chu vi, độ tròn `Circularity`, độ đặc `Solidity`).
  - [ ] Trích xuất đặc trưng Màu sắc (HSV/LAB stats) + HOG + GLCM lưu thành feature vector phục vụ mô hình Baseline.

---

## 🤖 GIAI ĐOẠN 3: HUẤN LUYỆN & PHÁT TRIỂN MÔ HÌNH HỌC MÁY / HỌC SÂU (LOCAL + COLAB PRO)
- [ ] **3.1. Xây dựng mô hình Baseline (Classical Machine Learning – Local)**:
  - [ ] Huấn luyện Support Vector Machine (SVM) & Random Forest dựa trên đặc trưng trích xuất ở Giai đoạn 2.
  - [ ] Đánh giá độ chính xác, Confusion Matrix để làm mốc so sánh (Yêu cầu bắt buộc 2.4).
- [ ] **3.2. Huấn luyện Deep Learning – Module 1 (Classification trên Colab Pro)**:
  - [ ] Xây dựng notebook Colab với Data Augmentation chuẩn y khoa (xoay, lật, zoom; tránh đổi Hue mạnh).
  - [ ] Huấn luyện & so sánh 2 kiến trúc: **MobileNetV2** (nhẹ) và **ResNet50 / EfficientNet-B0** (chính xác cao).
  - [ ] Theo dõi biểu đồ Loss / Accuracy (Train vs Val) và lưu trọng số tốt nhất (`best_model.pth`).
- [ ] **3.3. Đề xuất cải tiến (Yêu cầu 1.4 – 20 điểm)**:
  - [ ] Đề xuất 1: Kết hợp tiền xử lý CLAHE + tách vùng quan tâm (ROI-crop nhân tế bào) trước khi đưa vào CNN.
  - [ ] Đề xuất 2: Tích hợp **Grad-CAM (Explainable AI)** để trực quan hóa vùng nhân/hạt bào tương mà AI dùng để ra quyết định.
- [ ] **3.4. Huấn luyện Deep Learning – Module 2 (Detection & Counting trên Colab Pro)**:
  - [ ] Huấn luyện **YOLOv8** trên bộ BCCD (`bccd_yolo`) phát hiện đồng thời 3 lớp: **RBC (Hồng cầu), WBC (Bạch cầu), Platelets (Tiểu cầu)**.
  - [ ] Đánh giá mAP@0.5, mAP@0.5:0.95, IoU và lưu trọng số (`best_yolo.pt`) về `models/`.

---

## 📈 GIAI ĐOẠN 4: THỰC NGHIỆM, ĐÁNH GIÁ & ABLATION STUDY
- [ ] **4.1. Đánh giá định lượng trên tập Test độc lập**:
  - [ ] Module 1 (Classification): Accuracy, Precision, Recall, Macro-F1 & Confusion Matrix 4 lớp bạch cầu.
  - [ ] Module 2 (Detection): mAP@0.5, Precision, Recall, IoU & sai số đếm tế bào RBC/WBC/Platelets.
- [ ] **4.2. Bảng so sánh đối sánh (Yêu cầu 2.4 & Yêu cầu 5)**:
  - [ ] So sánh giữa Baseline (SVM/RF) vs MobileNetV2 vs ResNet50/EfficientNet.
  - [ ] So sánh hiệu quả tiền xử lý: Ảnh gốc thô vs Ảnh qua CLAHE + ROI-crop.
- [ ] **4.3. Đánh giá độ bền vững (Robustness & Ablation Study – Yêu cầu 2.5)**:
  - [ ] Thử nghiệm mô hình trên ảnh bị làm mờ (Gaussian Blur), đổi độ sáng, thêm nhiễu hạt (Salt & Pepper).
  - [ ] Phân tích các trường hợp dự đoán sai (Failure Analysis) có đối chiếu với kiến thức Y khoa.

---

## 💻 GIAI ĐOẠN 5: XÂY DỰNG ỨNG DỤNG DEMO (STREAMLIT WEB APP)
- [ ] **5.1. Thiết kế giao diện 2 chế độ (Dual-Mode Web App)**:
  - [ ] Cho phép người dùng tải ảnh kính hiển vi từ máy hoặc chọn ảnh mẫu từ thư viện.
- [ ] **5.2. Chế độ 1 – Phân loại chuyên sâu Bạch cầu & Ảnh trung gian (Yêu cầu 1.5)**:
  - [ ] Hiển thị trọn bộ các bước trung gian: Ảnh gốc $\rightarrow$ Ảnh sau CLAHE $\rightarrow$ Mặt nạ Otsu/Morphology/Watershed $\rightarrow$ Vùng ROI $\rightarrow$ Bản đồ nhiệt Grad-CAM.
  - [ ] Hiển thị nhãn loại bạch cầu + thanh xác suất tin cậy (Confidence Bar).
- [ ] **5.3. Chế độ 2 – Phát hiện & Đếm toàn diện Hồng cầu / Bạch cầu / Tiểu cầu (YOLOv8)**:
  - [ ] Vẽ khung khoanh vùng 3 màu cho RBC, WBC, Platelets kèm điểm tin cậy.
  - [ ] Hiển thị bảng tổng hợp số lượng từng loại tế bào đếm được trên vi trường.

---

## 📝 GIAI ĐOẠN 6: VIẾT BÁO CÁO KHOA HỌC CHUẨN IEEE (≥ 40 TRANG)
- [ ] **Chương 1: Giới thiệu đề tài** (Bối cảnh xét nghiệm huyết học, công thức bạch cầu & đếm RBC/WBC/Platelets, mục tiêu đề tài).
- [ ] **Chương 2: Tổng quan lý thuyết xử lý ảnh số** (Không gian màu, CLAHE, Morphology, Otsu, Watershed, HOG/GLCM, CNN, Transfer Learning, Grad-CAM, YOLOv8).
- [ ] **Chương 3: Mô tả bài toán & Bộ dữ liệu** (Nguồn gốc Blood Cells & BCCD Dataset, thống kê lớp & bounding box, chia tập train/val/test, augmentation).
- [ ] **Chương 4: Phương pháp đề xuất & Kiến trúc hệ thống 2 Module** (Sơ đồ pipeline tổng thể, thuật toán tiền xử lý & phân đoạn, kiến trúc CNN cải tiến + Grad-CAM, kiến trúc YOLOv8, pseudo-code).
- [ ] **Chương 5: Thực nghiệm, Kết quả & So sánh** (Thiết lập phần cứng Colab Pro/Local, biểu đồ loss/acc/mAP, ma trận nhầm lẫn, bảng so sánh baseline vs deep learning, ablation study độ bền nhiễu).
- [ ] **Chương 6: Xây dựng và Thử nghiệm ứng dụng Demo** (Kiến trúc app Streamlit 2 chế độ, minh họa giao diện và từng ảnh trung gian).
- [ ] **Chương 7: Kết luận & Hướng phát triển** (Tổng kết ưu/nhược điểm, hướng mở rộng phát hiện tế bào bệnh lý như sốt rét/leukemia).
- [ ] **Chương 8: Tài liệu tham khảo** (Chuẩn trích dẫn IEEE, tối thiểu 12–15 bài báo/nguồn uy tín).
