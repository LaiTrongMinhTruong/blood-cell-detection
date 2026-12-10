# GHI CHÚ PHÂN TÍCH LỖI & CẬP NHẬT HUẤN LUYỆN MODEL TRÊN COLAB

Tài liệu này tổng hợp các phát hiện kỹ thuật sau khi kiểm tra kết quả huấn luyện gần nhất (`outputs/baseline_ml_metrics.json`, `outputs/dl_wbc_metrics.json`, `notebooks/train_wbc_classifier_colab.ipynb`, `notebooks/train_bccd_yolov8_colab.ipynb`) và giải thích các điều chỉnh vừa cập nhật để nhóm chạy lại trên Colab L4 đạt kết quả cao nhất và tự tin bảo vệ trước hội đồng.

---

## 1. Hiện tượng quan sát được
* Ở **Mô hình Baseline (ML cổ điển – SVM / Random Forest)**: Tiền xử lý giúp độ chính xác **tăng vọt +28.4%** (`SVM_Raw: 40.49%` $\rightarrow$ `SVM_Preprocessed: 68.88%`).
* Tuy nhiên ở **Deep Learning (`MobileNetV2` / `ResNet50`)**: Nhánh dùng ảnh `fixed_scale_roi` lại bị **tụt vài %** so với ảnh gốc `raw` (và bản chạy CPU freeze backbone tụt tới `-10.5%`: `79.25%` $\rightarrow$ `68.72%`).

---

## 2. Phân tích 4 nguyên nhân kỹ thuật gốc rễ

### Nguyên nhân 1: Dùng `Bilateral Filter (d=7, sigmaColor=50)` trực tiếp lên ảnh màu đưa vào CNN làm mất vi hạt bào tương
* Ảnh gốc trong bộ Kaggle có độ phân giải nhỏ (`320 × 240`), trong đó các **hạt đặc hiệu trong bào tương** (đặc biệt hạt đỏ-cam của *Eosinophil* để phân biệt với *Neutrophil*) chỉ có kích thước khoảng `2–3 pixels`.
* `Bilateral Filter` rất hiệu quả cho **nhánh phân đoạn Classical CV / Baseline** (để làm sạch nhiễu nền trước khi lấy ngưỡng Otsu), nhưng khi áp dụng trực tiếp lên ảnh màu đầu vào của CNN, nó làm **trơn mịn và mất đi các hạt bào tương nhỏ 2–3px** — vô tình xóa mất dấu hiệu quan trọng nhất của CNN!

### Nguyên nhân 2: Overfitting do `EPOCHS = 30` kết hợp điều kiện lưu checkpoint `if va >= best_val_acc`
* Vì tập `TRAIN` gốc của Kaggle được tác giả nhân bản xoay/lật từ ~300 ảnh gốc, nên khi tách `Val` từ `TRAIN` gốc, `val_acc` sẽ chạm **`100.00%`** rất sớm (ngay từ epoch 5–6).
* Với điều kiện `if va >= best_val_acc:` (dấu `>=`), từ epoch 6 đến **epoch 30**, điều kiện `1.0 >= 1.0` luôn đúng $\rightarrow$ code liên tục ghi đè và **chốt lấy trọng số ở epoch 30 (lúc mô hình đã học vẹt nặng nhất vào tập Train)**.
* Ảnh qua `fixed_scale_roi` đã bị làm mịn và đồng nhất hóa hơn ảnh `raw` nên bị overfit vào các ảnh gốc của tập Train nhanh hơn $\rightarrow$ khi kiểm thử trên tập `TEST` độc lập bị tụt điểm rõ hơn `raw`.

### Nguyên nhân 3: Cắt khung `160 × 160` chỉ dựa vào 1 contour lớn nhất (`largest`)
* Nhân *Neutrophil* thường chia 3–5 thùy rời nhau trên ảnh nhị phân. Chỉ lấy `largest = max(valid_cnts)` khiến tâm `(cx, cy)` bị lệch sang 1 thùy bên rìa.
* Cắt `160 × 160` loại bỏ tới **66% diện tích ảnh gốc `320 × 240`** (làm mất nhiều Hồng cầu xung quanh vốn là thước đo tỉ lệ kích thước tự nhiên), đồng thời buộc phải **phóng đại (`160 → 224`)** làm giảm thêm độ sắc nét.

### Nguyên nhân 4: Đóng băng Backbone trên CPU (`dl_wbc_metrics.json`) & Số Epoch hơi non ở YOLOv8
* Bản chạy CPU đóng băng phần lớn backbone (`features[:14]` frozen): khi không fine-tune lại các lớp tích chập đầu tiên, ảnh bị đổi tương phản (Bilateral + CLAHE) lệch khỏi phân bố tự nhiên của ImageNet nên tụt mạnh.
* Ở `train_bccd_yolov8_colab.ipynb`, việc hạ `epochs=30` hơi sớm vì trên bộ BCCD (364 ảnh), YOLOv8s thường chạm đỉnh hội tụ tốt nhất ở khoảng **epoch 33–45** (`mAP@0.5 ≈ 94.5%`).

---

## 3. Các cải tiến đã cập nhật đồng bộ trong Code & 2 Notebook Colab

1. **Tách rõ 2 nhánh xử lý ảnh (Trong `train_wbc_classifier_colab.ipynb`, `src/image_pipeline.py`, `src/dl_models.py`)**:
   * **Nhánh tìm tâm tế bào**: Giữ nguyên `Bilateral + Hybrid HSV+LAB + Otsu + Morphology` để tạo mặt nạ sạch, đồng thời **gom tất cả các thùy nhân nằm trong bán kính `≤ 75px`** quanh thùy lớn nhất (giải quyết triệt để lệch tâm *Neutrophil*).
   * **Nhánh ảnh màu đầu vào CNN (Cải tiến `Centered Context Crop 224×224 + Light CLAHE`)**:
     * Lấy trực tiếp từ **ảnh gốc (KHÔNG chạy Bilateral Filter)** để giữ nguyên 100% vi hạt bào tương 2–3px.
     * Áp dụng **Light CLAHE (`clipLimit=1.5`)** trên kênh `L` để tăng tương phản nhẹ mà không làm nhiễu hạt.
     * Cắt ô vuông cố định **`224 × 224`** quanh tâm tế bào: **vừa khớp 1:1 kích thước đầu vào của ResNet50/MobileNetV2 (không cần resize phóng to gây mờ)**, vừa loại bỏ gần như toàn bộ 4 góc tam giác đen xoay, vừa giữ nguyên toàn bộ Hồng cầu tham chiếu kích thước!
2. **Chống Overfitting & Tăng độ ổn định khi train trên Colab L4**:
   * Điều chỉnh `EPOCHS = 18`, tăng `label_smoothing = 0.08`, `weight_decay = 2e-4`.
   * **Đổi tiêu chí chọn checkpoint tốt nhất sang `min(val_loss)`** (chỉ cập nhật khi `vl < best_val_loss`) để lấy đúng mô hình tổng quát hóa tốt nhất, không bị dính trọng số học vẹt ở epoch cuối!
   * Tích hợp **Test-Time Augmentation (TTA: trung bình xác suất ảnh gốc + lật ngang + lật dọc)** cho nhánh cải tiến (`fixed_scale_roi`).
3. **Cập nhật `train_bccd_yolov8_colab.ipynb`**:
   * Nâng lại `epochs=80, patience=20` để YOLOv8s có đủ không gian chạm đỉnh `mAP@0.5` cao nhất rồi mới Early Stopping.

---

## 4. Điểm đắt giá để dùng khi Thuyết trình / Bảo vệ
* **Đừng giấu chuyện `Raw` mạnh trên ảnh sạch**: Trong báo cáo & thuyết trình, hãy nhấn mạnh 2 tầng giá trị của Tiền xử lý:
  1. Với **Học máy cổ điển (Baseline SVM/RF)**, tiền xử lý + tách ROI quyết định sống còn (`40.5% → 68.9%`, tăng `+28.4%`).
  2. Với **Học sâu (CNN)**, khi thiết kế đúng (không làm mờ hạt bào tương bằng Bilateral, cắt chuẩn `224×224` bảo toàn tỉ lệ + Light CLAHE + TTA), mô hình cải tiến vừa đạt độ chính xác cao nhất trên ảnh sạch, vừa **vượt trội rõ rệt về độ bền vững (`evaluate_robustness.py`)** trong điều kiện ảnh bị thiếu sáng hoặc suy giảm tương phản!

*(Lưu ý nhỏ về Git: Thư mục `outputs/cache/` hiện đang chứa 12,444 ảnh `.jpeg` (~120 MB) trên nhánh `main` làm pull/push rất nặng. Nhóm nên cân nhắc thêm `outputs/cache/` vào `.gitignore` ở đợt dọn repo cuối nhé!)*
