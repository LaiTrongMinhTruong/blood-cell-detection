# MỤC 2.2: THỰC NGHIỆM VÀ THU THẬP KẾT QUẢ BẰNG CÁC ĐỘ ĐO KHOA HỌC

*(Tài liệu báo cáo học thuật chuẩn đưa vào Word – Đồ án cuối kỳ môn Xử lý ảnh số: Nhận diện và Phát hiện Tế bào máu – Blood Cell Detection)*

---

## 2.2.1. Thiết lập môi trường thực nghiệm và dữ liệu kiểm thử

Toàn bộ các thực nghiệm định lượng trong Mục 2.2 được thực thi hoàn toàn trên dữ liệu thật, tái lập được thông qua mã nguồn `src/evaluate_experiments.py` với hạt giống ngẫu nhiên cố định (`random_state = 42`), tuân thủ đúng phân chia tập dữ liệu chuẩn của nhóm (`data/processed/{train,val,test}.csv`):

- **Phần cứng & Môi trường chạy cục bộ:** CPU Intel Core i5-1135G7 (4 nhân / 8 luồng @ 2.40 GHz), RAM 24 GB, không sử dụng GPU rời (nhằm đánh giá trung thực khả năng triển khai trên máy tính phòng xét nghiệm phổ thông); Python 3.11.13, OpenCV, scikit-image, scikit-learn.
- **Bộ dữ liệu Module 1 – Phân loại 4 dòng Bạch cầu (Kaggle `paultimothymooney/blood-cells`):** Tổng **12.444 ảnh** kích thước $320 \times 240$ (JPEG, RGB), phân bố cân bằng giữa 4 lớp (`EOSINOPHIL`, `LYMPHOCYTE`, `MONOCYTE`, `NEUTROPHIL`), chia thành **8.463 ảnh Train**, **1.494 ảnh Validation** (tách 15% phân tầng từ tập `TRAIN` gốc) và **2.487 ảnh Test độc lập** (tập `TEST` gốc của Kaggle: 623 Eosinophil, 620 Lymphocyte, 620 Monocyte, 624 Neutrophil).
- **Bộ dữ liệu Module 2 – Định vị & Phát hiện tế bào máu (`BCCD_Dataset`):** **364 ảnh** kính hiển vi $640 \times 480$ kèm nhãn Pascal VOC XML (tổng 4.886 bounding box: 4.153 RBC, 372 WBC, 361 Platelets), trong đó có **358 ảnh chứa hộp nhãn WBC** dùng để đánh giá trực tiếp độ chính xác phân đoạn/định vị nhân bạch cầu bằng IoU và Dice.

---

## 2.2.2. Hệ thống công thức độ đo khoa học sử dụng

1. **Đánh giá chất lượng tiền xử lý ảnh (PSNR, SSIM, Entropy, RMS Contrast):**
   $$\text{PSNR} = 10 \log_{10}\!\left(\frac{255^2}{\text{MSE}}\right)\;(\text{dB}), \qquad \text{SSIM}(x,y) = \frac{(2\mu_x\mu_y + C_1)(2\sigma_{xy} + C_2)}{(\mu_x^2 + \mu_y^2 + C_1)(\sigma_x^2 + \sigma_y^2 + C_2)}$$
   $$H = -\sum_{i=0}^{255} p_i \log_2(p_i)\;(\text{bits}), \qquad C_{\text{RMS}} = \sqrt{\frac{1}{N}\sum_{k=1}^{N}(I_k - \bar{I})^2}$$

2. **Đánh giá phân đoạn & định vị tế bào (IoU và Dice Coefficient):**
   $$\text{IoU}(B_p, B_g) = \frac{|B_p \cap B_g|}{|B_p \cup B_g|}, \qquad \text{Dice}(B_p, B_g) = \frac{2|B_p \cap B_g|}{|B_p| + |B_g|} = \frac{2\cdot\text{IoU}}{1 + \text{IoU}}$$

3. **Đánh giá phân loại đa lớp (Accuracy, Macro Precision, Macro Recall, Macro F1-Score, ROC-AUC, PR-AP):**
   $$\text{Accuracy} = \frac{\sum_{c=1}^{K} TP_c}{N}, \qquad P_c = \frac{TP_c}{TP_c + FP_c}, \qquad R_c = \frac{TP_c}{TP_c + FN_c}, \qquad F1_c = \frac{2 P_c R_c}{P_c + R_c}$$
   $$\text{Macro-F1} = \frac{1}{K}\sum_{c=1}^{K} F1_c \quad (K = 4)$$

4. **Đánh giá tốc độ xử lý thời gian thực (Latency & FPS):**
   $$\text{Latency}\;(\text{ms/ảnh}) = \frac{T_{\text{total}}}{M}\times 1000, \qquad \text{FPS} = \frac{M}{T_{\text{total}}}$$

---

## 2.2.3. Kết quả thực nghiệm định lượng

### Thực nghiệm A: Đánh giá chất lượng Tiền xử lý & Tăng cường ảnh (400 ảnh Test phân tầng)

Bảng 2.1 tổng hợp kết quả đo PSNR, SSIM, độ tăng Shannon Entropy ($\Delta H$) và độ tăng tương phản RMS ($\Delta C_{\text{RMS}}$) trên 400 ảnh tập Test (100 ảnh/lớp), trích từ `outputs/experiments_2_2/table_enhancement_psnr_ssim.csv`:

**Bảng 2.1.** *So sánh định lượng các kỹ thuật tiền xử lý ảnh kính hiển vi tế bào máu ($N = 400$ ảnh)*

| Kỹ thuật Tiền xử lý | PSNR (dB) (Mean $\pm$ Std) | SSIM (Mean $\pm$ Std) | $\Delta$ Entropy (bits) | $\Delta$ RMS Contrast |
| :--- | :---: | :---: | :---: | :---: |
| Gaussian Blur ($5\times 5$) | $30.597 \pm 0.414$ | $0.9678 \pm 0.0025$ | $+0.1005$ | $-1.185$ |
| Median Filter ($5\times 5$) | $38.846 \pm 1.062$ | $0.9735 \pm 0.0040$ | $-0.0515$ | $-0.108$ |
| **Bilateral Filter ($d=7, \sigma_c=\sigma_s=50$)** | **$41.608 \pm 0.659$** | **$0.9752 \pm 0.0029$** | $-0.0241$ | $-0.145$ |
| Gốc: Bilateral + CLAHE (`clipLimit=2.5`) | $20.425 \pm 1.012$ | $0.7948 \pm 0.0285$ | $+0.7441$ | $+3.015$ |
| **Cải tiến 1.4: BorderClean + Bilateral + CLAHE (`2.0`)** | $10.391 \pm 1.320^*$ | $0.7442 \pm 0.0367^*$ | $+0.7052$ | **$+17.491$** |

**Phân tích kết quả Thực nghiệm A:**
- Trong nhóm bộ lọc khử nhiễu, **Bilateral Filter** vượt trội hoàn toàn cả Gaussian ($+11.01\,\text{dB}$) lẫn Median ($+2.76\,\text{dB}$), đạt **PSNR = 41.608 dB** và **SSIM = 0.9752**, chứng minh khả năng lọc nhiễu nền nhưng bảo toàn tối đa biên sắc nét của màng nhân và hồng cầu.
- Khi kết hợp CLAHE, giá trị Entropy tăng mạnh ($+0.705$ đến $+0.744\,\text{bits}$), phản ánh lượng thông tin phân bố mức xám cục bộ phong phú hơn rõ rệt.
- *(Ghi chú chuyên môn cho giá trị đánh dấu $*$):* PSNR toàn ảnh của pipeline Cải tiến 1.4 giảm còn `10.391 dB` khi so trực tiếp với ảnh gốc **không phải do suy giảm chất lượng**, mà chính là hệ quả tất yếu của bước **BorderClean** khi chủ động thay thế các góc tam giác đen thuần ($0$) bằng màu nền huyết tương ($\approx 210$). Trên vùng tiêu bản hợp lệ ($\Omega_{\text{valid}}$), độ tương phản RMS tăng vọt **$+17.491$** giúp ranh giới nhân và các hạt bào tương nổi bật hẳn so với nền.

---

### Thực nghiệm B: Đánh giá Phân đoạn & Định vị Bạch cầu trên BCCD Ground-Truth (358 ảnh)

Bảng 2.2 đối chiếu trực tiếp chất lượng định vị tế bào bạch cầu giữa Pipeline gốc (`src/image_pipeline.py`) và Pipeline Cải tiến 1.4 (`src/improved_pipeline.py`) trên toàn bộ **358 ảnh BCCD có nhãn Ground-Truth WBC** (`outputs/experiments_2_2/table_segmentation_iou_dice.csv`):

**Bảng 2.2.** *Đánh giá định lượng chất lượng phân đoạn và định vị tế bào Bạch cầu trên tập BCCD ($N = 358$ ảnh)*

| Pipeline Phân đoạn | Số ảnh | Mean IoU | Mean Dice | Hit Rate ($\text{IoU} \ge 0.50$) | Sai số tâm (px) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Gốc (Hybrid HSV+LAB + Adaptive ROI) | 358 | 0.4091 | 0.5744 | 15.92% | 35.05 |
| **Cải tiến 1.4 (Dual-Zone + Lọc tiểu cầu)** | **358** | **0.8026** | **0.8872** | **99.72%** | **10.23** |
| **Mức cải thiện ($\Delta$)** | — | **+0.3935 (+96.2%)** | **+0.3128 (+54.5%)** | **+83.80%** | **-24.82 px (-70.8%)** |

**Phân tích kết quả Thực nghiệm B:**
- Pipeline gốc có Mean IoU thấp (`0.4091`) và HitRate@0.50 chỉ `15.92%` vì khung Adaptive ROI cộng thêm khoảng đệm rộng (`pad_ratio = 0.45`) làm khung cắt dư quá nhiều nền xung quanh, đồng thời dễ bị tiểu cầu lân cận kéo lệch tâm (sai số tâm trung bình tới `35.05 px`).
- Nhờ cơ chế **lọc tiểu cầu theo ngưỡng kép (khoảng cách $\le 55\,\text{px}$ và tỉ lệ diện tích $\ge 12\%$)** kết hợp hợp nhất chính xác **Song vùng Nhân + Vành Bào tương**, Pipeline Cải tiến 1.4 nâng **Mean IoU lên 0.8026**, **Mean Dice lên 0.8872**, đạt **HitRate@0.50 = 99.72% (357/358 ảnh)** và giảm hơn 3.4 lần sai số định tâm (xuống còn `10.23 px`).

---

### Thực nghiệm C: Đánh giá Phân loại 4 dòng Bạch cầu trên toàn bộ 12.444 ảnh (Test = 2.487 ảnh)

Bảng 2.3 trình bày kết quả thực nghiệm đầy đủ trên 6 cấu hình mô hình (trích từ `outputs/experiments_2_2/table_classification_comparison.csv`), đồng thời đặt cạnh kết quả các mô hình Học sâu đã huấn luyện trên Colab của nhóm (`outputs/colab_wbc_metrics.json`) để có bức tranh đối sánh toàn diện:

**Bảng 2.3.** *Đối sánh hiệu năng phân loại 4 dòng Bạch cầu trên tập Test độc lập ($N = 2.487$ ảnh)*

| Mô hình / Pipeline | Số đặc trưng | Val Acc (%) | Test Acc (%) | Precision Macro (%) | Recall Macro (%) | F1 Macro (%) | Thời gian Train (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Baseline_OrigDIP_RF` (Gốc 1.3) | 346 | 93.84 | 66.95 | 71.76 | 66.93 | 67.38 | 7.69 |
| `Baseline_OrigDIP_SVM` (Gốc 1.3) | 346 | 94.51 | 69.12 | 72.71 | 69.10 | 69.24 | 63.07 |
| `Improved_1.4_RF` (Cải tiến 1.4) | 410 | 99.46 | 85.20 | 87.56 | 85.20 | 85.52 | 6.86 |
| `Improved_1.4_SVM_RBF` (Cải tiến 1.4) | 410 | 98.73 | 85.00 | 86.91 | 85.00 | 85.18 | 49.74 |
| `Improved_1.4_HistGB` (Cải tiến 1.4) | 410 | **99.60** | 86.73 | 88.32 | 86.73 | 87.01 | 58.94 |
| **`Improved_1.4_SoftVoting_Ensemble`** | **410** | 99.46 | **86.85** | **88.93** | **86.85** | **87.09** | 109.55 |
| *Tham chiếu DL (Colab – Mục 1.3): `MobileNetV2_CLAHE_ROI`* | CNN | 100.00 | 87.98 | 90.28 | 87.97 | 88.27 | GPU |
| *Tham chiếu DL (Colab – Mục 1.3): `ResNet50_CLAHE_ROI`* | CNN | 100.00 | 88.46 | 90.73 | 88.46 | 88.70 | GPU |
| *Tham chiếu DL (Colab – Mục 1.3): `MobileNetV2_Raw`* | CNN | 100.00 | 88.50 | 91.11 | 88.50 | 88.79 | GPU |

**Bảng 2.4.** *Chỉ số đánh giá chi tiết theo từng dòng Bạch cầu của mô hình tốt nhất Mục 1.4 (`Improved_1.4_SoftVoting_Ensemble`)*

| Lớp Bạch cầu | Precision | Recall | F1-Score | ROC-AUC | PR-AP | Số mẫu Test |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EOSINOPHIL** | 0.8963 | 0.8604 | 0.8780 | 0.9727 | 0.9437 | 623 |
| **LYMPHOCYTE** | **0.9887** | **0.9839** | **0.9863** | **0.9999** | **0.9996** | 620 |
| **MONOCYTE** | 0.9784 | 0.7290 | 0.8355 | 0.9842 | 0.9637 | 620 |
| **NEUTROPHIL** | 0.6938 | 0.9006 | 0.7838 | 0.9604 | 0.9072 | 624 |
| **Trung bình (Macro Avg)** | **0.8893** | **0.8685** | **0.8709** | **0.9793** | **0.9536** | **2.487** |

**Tham chiếu Module 2 (Phát hiện & Đếm 3 loại tế bào RBC/WBC/Platelets – YOLOv8s trên Colab, `outputs/figures/04_detection_yolo/yolo_pr_curve.png`):**
- `AP@0.50 (RBC) = 0.894`, `AP@0.50 (WBC) = 0.997`, `AP@0.50 (Platelets) = 0.943`, **tổng hợp `mAP@0.50 = 0.945` (94.5%)**.

**Phân tích kết quả Thực nghiệm C:**
- Khi giữ nguyên cùng bộ phân loại Random Forest, việc thay bộ đặc trưng gốc (346 chiều) bằng bộ đặc trưng Cải tiến 1.4 (410 chiều) giúp **Test Accuracy nhảy vọt $+18.25\%$** (từ `66.95%` lên `85.20%`) và **F1-Macro tăng $+18.14\%$**. Tương tự, với SVM-RBF, Test Accuracy tăng $+15.88\%$ (từ `69.12%` lên `85.00%`). Điều này khẳng định mức tăng đột phá đến trực tiếp từ các cải tiến Xử lý ảnh số ở Mục 1.4 chứ không chỉ do thay đổi bộ phân loại.
- Mô hình tổ hợp **`Improved_1.4_SoftVoting_Ensemble`** đạt **Accuracy = 86.85%, Precision Macro = 88.93%, F1-Macro = 87.09%** và **Mean ROC-AUC = 0.9793** — thu hẹp khoảng cách chỉ còn $\approx 1.6\%$ so với mạng Học sâu `ResNet50` huấn luyện trên GPU (`88.46%`), trong khi hoàn toàn không cần GPU và có tính giải thích cao.
- Biểu đồ tỷ trọng đóng góp đặc trưng (`outputs/figures/06_evaluation_2_2/exp_2_2_feature_group_importance.png`) chỉ ra nhóm **Màu Nhân & Vành Bào tương (34 chiều)** chiếm tới **59.8%** tổng độ quan trọng, tiếp theo là **HOG trên Fixed-Scale ROI (16.2%)**, **Hình thái học & Hu Moments (15.6%)** và **Kết cấu GLCM + Uniform LBP (8.4%)**.

---

### Thực nghiệm D: Đánh giá Tốc độ Xử lý và Thông lượng thực tế (Latency & FPS trên CPU)

Bảng 2.5 báo cáo độ trễ xử lý trung bình trên từng ảnh đơn lẻ (single-image end-to-end latency, đo trên 150 ảnh Test liên tiếp trên CPU Intel i5-1135G7, trích từ `outputs/experiments_2_2/table_speed_fps.csv`):

**Bảng 2.5.** *Độ trễ xử lý và thông lượng FPS thực tế trên CPU (không dùng GPU)*

| Pipeline kiểm thử | Độ trễ (ms / ảnh) | Thông lượng (FPS) |
| :--- | :---: | :---: |
| Gốc End-to-End (`Baseline_OrigDIP_SVM`) | 9.34 ms | 107.02 FPS |
| Chỉ Tiền xử lý + Phân đoạn Song vùng Cải tiến 1.4 | 11.99 ms | 83.39 FPS |
| **Cải tiến 1.4 End-to-End (`SoftVoting_Ensemble`)** | **45.39 ms** | **22.03 FPS** |

Dù bổ sung bước khử viền xoay, phân đoạn Song vùng, tính 2 cấp Uniform LBP và suy luận tổ hợp 3 mô hình, hệ thống Cải tiến 1.4 vẫn đạt **22.03 FPS (45.39 ms/ảnh)** ngay trên CPU laptop thông thường — hoàn toàn đáp ứng yêu cầu tương tác thời gian thực cho ứng dụng web/desktop hỗ trợ soi tiêu bản huyết học.

---

## 2.2.4. Minh họa đồ thị thực nghiệm Mục 2.2

Các biểu đồ 300 DPI phục vụ trực tiếp cho phần này được lưu tại `outputs/figures/06_evaluation_2_2/`:
1. `exp_2_2_model_comparison.png`: Biểu đồ cột đối sánh Accuracy, Precision Macro và F1-Score Macro của 6 cấu hình mô hình trên tập Test 2.487 ảnh.
2. `exp_2_2_roc_pr_curves.png`: Đường cong ROC (kèm AUC) và Precision–Recall (kèm AP) cho cả 4 dòng bạch cầu của mô hình tốt nhất `Improved_1.4_SoftVoting_Ensemble`.
3. `exp_2_2_feature_group_importance.png`: Tỷ trọng đóng góp của 4 nhóm đặc trưng cải tiến Mục 1.4 (khẳng định vai trò vượt trội 59.8% của đặc trưng Song vùng Nhân–Bào tương).

---

## 2.2.5. Nhận xét và kết luận Mục 2.2

Qua 4 nhóm thực nghiệm toàn diện trên tổng cộng **12.444 ảnh bạch cầu** và **358 ảnh BCCD**, hệ thống các độ đo khoa học đã chứng minh nhất quán hiệu quả của giải pháp Cải tiến 1.4:
- **Ưu điểm:** Nâng Mean IoU định vị WBC lên **0.8026** (HitRate@0.50 = **99.72%**), nâng Accuracy phân loại thêm **+17.73%** (từ `69.12%` lên `86.85%`), đạt **ROC-AUC = 0.9999** ở lớp Lymphocyte và vận hành mượt ở **22.03 FPS** trên CPU.
- **Hạn chế còn tồn tại:** Khoảng cách giữa Validation Accuracy (`99.46%`) và Test Accuracy (`86.85%`) cho thấy sự chênh lệch phân bố miền (domain shift) đáng kể giữa tập `TRAIN` và tập `TEST` gốc của bộ dữ liệu Kaggle *Blood Cells*; riêng Recall của `MONOCYTE` (`72.90%`) và Precision của `NEUTROPHIL` (`69.38%`) vẫn là điểm nghẽn chính cần mổ xẻ sâu ở **Mục 2.3**.
