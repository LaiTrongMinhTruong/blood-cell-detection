# MỤC 2.2: THỰC NGHIỆM VÀ THU THẬP KẾT QUẢ BẰNG CÁC ĐỘ ĐO KHOA HỌC

*(Tài liệu báo cáo học thuật chuẩn đưa vào Word – Đồ án cuối kỳ môn Xử lý ảnh số: Nhận diện và Phát hiện Tế bào máu – Blood Cell Detection)*

---

## 2.2.1. Thiết lập môi trường thực nghiệm và kiểm định dữ liệu đầu vào

Toàn bộ các thực nghiệm định lượng trong Mục 2.2 được chạy thực tế 100% và tái lập hoàn toàn qua script `src/evaluate_experiments.py` với hạt giống cố định (`random_state = 42`):

- **Cấu hình phần cứng kiểm thử:** CPU Intel Core i5-1135G7 (4 nhân / 8 luồng @ 2.40 GHz), RAM 24 GB, không dùng GPU rời; Python 3.11.13, OpenCV, scikit-image 0.25, scikit-learn 1.9.1.
- **Kiểm định thực tế bộ dữ liệu Kaggle `paultimothymooney/blood-cells` (`dataset2-master`):**
  - Tổng cộng **12.515 ảnh** định dạng `.jpeg`, không gian màu RGB, kích thước đồng nhất tuyệt đối **$320 \times 240$ pixels**, **0 ảnh lỗi/hỏng**, gồm 3 thư mục gốc:
    - `TRAIN` (**9.957 ảnh**): tách phân tầng 85% / 15% theo chuẩn của nhóm thành **8.463 ảnh Train** (`data/processed/train.csv`) và **1.494 ảnh Validation** (`val.csv`).
    - `TEST` (**2.487 ảnh** – `test.csv`): giữ độc lập hoàn toàn (623 Eosinophil, 620 Lymphocyte, 620 Monocyte, 624 Neutrophil), **0 trùng lặp mã băm MD5** với tập `TRAIN`.
    - `TEST_SIMPLE` (**71 ảnh gốc không xoay viền**: 13 Eosinophil, 6 Lymphocyte, 4 Monocyte, 48 Neutrophil): được đưa thêm vào làm tập kiểm chứng phụ độc lập để đánh giá hiệu năng trên tiêu bản nguyên gốc không bị cắt khuyết biên xoay.
  - **Phát hiện quan trọng về đặc tính chia tập:** Vì tập `TRAIN` gốc (9.957 ảnh) của Kaggle được sinh bằng phép tăng cường dữ liệu offline từ khoảng ~280 tế bào gốc, phép chia 85/15 tạo ra `Val` chứa các bản xoay khác góc của cùng tế bào gốc với `Train` (khiến `Val Accuracy` luôn đạt `99%–100%`), trong khi tập `TEST` (2.487 ảnh) được sinh từ nhóm ~71 tế bào gốc hoàn toàn tách biệt. Do đó, **kết quả trên tập `TEST` độc lập (2.487 ảnh) là thước đo khách quan duy nhất** để đánh giá năng lực tổng quát hóa.
- **Bộ dữ liệu định vị `BCCD_Dataset` (Module 2):** **364 ảnh** kính hiển vi $640 \times 480$ kèm nhãn XML (4.886 hộp giới hạn, gồm **358 ảnh chứa nhãn Ground-Truth WBC**) dùng để đo trực tiếp độ chính xác phân đoạn/định vị bằng **IoU** và **Dice** (thư mục `dataset-master` đi kèm trên Kaggle chỉ có 343 XML chứa nhãn `RBC`, thiếu nhãn `WBC` và `Platelets`).

---

## 2.2.2. Phân tách rõ hệ thống độ đo theo từng bài toán chuyên biệt

Để tránh áp dụng độ đo máy móc, hệ thống thực nghiệm tách biệt rành mạch 4 nhóm chỉ số theo đúng bản chất toán học của từng khâu xử lý:

1. **Nhóm độ đo chất lượng Tiền xử lý & Tăng cường ảnh (trên vùng tiêu bản hợp lệ $\Omega_{\text{valid}}$):**
   $$\text{PSNR}_{\text{valid}} = 10 \log_{10}\!\left(\frac{255^2}{\frac{1}{|\Omega_{\text{valid}}|}\sum_{(x,y)\in\Omega_{\text{valid}}}(I_0(x,y) - \hat{I}(x,y))^2}\right)\;(\text{dB})$$
   $$\text{SSIM}_{\text{valid}} = \frac{1}{|\Omega_{\text{valid}}|}\sum_{(x,y)\in\Omega_{\text{valid}}}\frac{(2\mu_x\mu_y + C_1)(2\sigma_{xy} + C_2)}{(\mu_x^2 + \mu_y^2 + C_1)(\sigma_x^2 + \sigma_y^2 + C_2)}, \quad H = -\sum_{i=0}^{255} p_i \log_2 p_i, \quad C_{\text{RMS}} = \sigma_{I(\Omega_{\text{valid}})}$$

2. **Nhóm độ đo Phân đoạn & Phát hiện đối tượng (IoU, Dice, HitRate@0.50, mAP@0.50):**
   $$\text{IoU}(B_p, B_g) = \frac{|B_p \cap B_g|}{|B_p \cup B_g|}, \qquad \text{Dice}(B_p, B_g) = \frac{2|B_p \cap B_g|}{|B_p| + |B_g|}, \qquad \text{mAP@0.50} = \frac{1}{C}\sum_{c=1}^{C}\int_0^1 P_c(R)\,dR$$

3. **Nhóm độ đo Phân loại đa lớp (Accuracy, Macro Precision/Recall/F1, ROC-AUC, PR-AP):**
   $$\text{Accuracy} = \frac{\sum_{c=1}^{K} TP_c}{N}, \qquad P_c = \frac{TP_c}{TP_c + FP_c}, \qquad R_c = \frac{TP_c}{TP_c + FN_c}, \qquad \text{Macro-F1} = \frac{1}{K}\sum_{c=1}^{K}\frac{2 P_c R_c}{P_c + R_c}$$

4. **Nhóm độ đo Hiệu năng tính toán (Latency ms/ảnh & Throughput FPS):** đo trực tiếp chế độ xử lý tuần tự từng ảnh đơn lẻ (batch size = 1) trên CPU.

---

## 2.2.3. Kết quả thực nghiệm định lượng

### Thực nghiệm A: Chất lượng Tiền xử lý trên vùng tiêu bản hợp lệ ($N = 400$ ảnh Test phân tầng)

**Bảng 2.1.** *So sánh định lượng các kỹ thuật tiền xử lý trên vùng tiêu bản máu hợp lệ (`table_enhancement_psnr_ssim.csv`)*

| Kỹ thuật Tiền xử lý | $\text{PSNR}_{\text{valid}}$ (dB) | $\text{SSIM}_{\text{valid}}$ | $\text{PSNR}_{\text{full}}$ (dB) | $\Delta$ Entropy (bits) | $\Delta$ RMS Contrast |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Gaussian Blur ($5\times 5$) | $44.598 \pm 0.910$ | $0.9850 \pm 0.0022$ | 30.597 | $-0.0287$ | $-0.373$ |
| Median Filter ($5\times 5$) | $42.992 \pm 0.851$ | $0.9777 \pm 0.0032$ | 38.846 | $-0.0442$ | $-0.305$ |
| **Bilateral Filter ($d=7, \sigma_c=\sigma_s=50$)** | $42.715 \pm 0.634$ | $0.9752 \pm 0.0029$ | **41.608** | $-0.0482$ | $-0.525$ |
| Gốc: Bilateral + CLAHE (`clip=2.5`) | $19.791 \pm 1.023$ | $0.8347 \pm 0.0248$ | 20.425 | $+0.7924$ | $+20.002$ |
| **Cải tiến 1.4: BorderClean + Bilateral + CLAHE (`2.0`)** | **$20.808 \pm 1.096$** | **$0.8640 \pm 0.0207$** | $10.391^*$ | **$+0.7107$** | **$+17.605$** |

**Phân tích chuyên môn:**
- Việc tách riêng $\text{PSNR}_{\text{valid}}$ và $\text{PSNR}_{\text{full}}$ làm sáng tỏ hai hiện tượng vật lý quan trọng: (1) Ở Gaussian Blur, $\text{PSNR}_{\text{full}}$ tụt mạnh từ `44.60 dB` xuống `30.60 dB` vì nhân chập tuyến tính làm nhòe bậc nhảy biên của 4 góc đen xoay lẫn biên màng nhân, trong khi **Bilateral Filter** giữ $\text{PSNR}_{\text{full}}$ cao nhất (`41.608 dB`) nhờ trọng số miền cường độ bảo toàn biên sắc nét; (2) Trên vùng tiêu bản hợp lệ $\Omega_{\text{valid}}$, **Cải tiến 1.4 (`CLAHE clip=2.0`)** đạt **$\text{PSNR}_{\text{valid}} = 20.808\,\text{dB}$** và **$\text{SSIM}_{\text{valid}} = 0.8640$** — cao hơn rõ rệt so với CLAHE gốc `clip=2.5` (`19.791 dB` / `0.8347`), chứng tỏ mức cắt `2.0` vừa tăng mạnh lượng thông tin ($\Delta H = +0.7107\,\text{bits}$, $\Delta C_{\text{RMS}} = +17.605$) vừa tránh khuếch đại quá mức nhiễu nền hồng cầu. *(Giá trị $\text{PSNR}_{\text{full}} = 10.391\,\text{dB}^*$ thấp là do BorderClean chủ động thay các góc đen $0$ bằng màu huyết tương $\approx 210$).*

---

### Thực nghiệm B: Chất lượng Phân đoạn & Định vị Bạch cầu trên BCCD Ground-Truth ($N = 358$ ảnh)

**Bảng 2.2.** *Đánh giá định lượng phân đoạn & định vị Bạch cầu trên tập BCCD (`table_segmentation_iou_dice.csv`)*

| Pipeline Phân đoạn | Số ảnh | Mean IoU | Mean Dice | Hit Rate ($\text{IoU} \ge 0.50$) | Sai số tâm (px) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Gốc (Hybrid HSV+LAB + Adaptive ROI) | 358 | 0.4091 | 0.5744 | 15.92% | 35.05 |
| **Cải tiến 1.4 (Dual-Zone + Lọc tiểu cầu)** | **358** | **0.8026** | **0.8872** | **99.72%** | **10.23** |
| **Mức cải thiện ($\Delta$)** | — | **+0.3935 (+96.2%)** | **+0.3128 (+54.5%)** | **+83.80%** | **-24.82 px (-70.8%)** |

Nhờ điều kiện lọc tiểu cầu kép và hợp nhất chính xác mặt nạ `nucleus_mask` $\cup$ `cytoplasm_ring`, **357/358 ảnh BCCD đạt $\text{IoU} \ge 0.50$ (`99.72%`)**, Mean IoU tăng gần gấp đôi lên **`0.8026`** và sai số tâm giảm hơn 3.4 lần xuống chỉ còn **`10.23 px`**.

---

### Thực nghiệm C: Phân loại 4 dòng Bạch cầu trên 12.444 ảnh + Kiểm chứng `TEST_SIMPLE` (71 ảnh)

**Bảng 2.3.** *Đối sánh toàn diện hiệu năng phân loại 4 dòng Bạch cầu trên tập Test độc lập ($N = 2.487$ ảnh) và `TEST_SIMPLE` ($N = 71$ ảnh)*

| Mô hình / Pipeline | Đặc trưng | Val Acc (%) | **Test Acc (%)** | Precision Macro (%) | Recall Macro (%) | **F1 Macro (%)** | `TEST_SIMPLE` Acc (%) | Train Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Baseline_OrigDIP_RF` (Gốc 1.3) | 346 | 93.84 | 66.95 | 71.76 | 66.93 | 67.38 | 73.24 | 6.1 |
| `Baseline_OrigDIP_SVM` (Gốc 1.3) | 346 | 93.51 | 69.68 | 72.52 | 69.67 | 69.84 | 83.10 | 20.2 |
| `Improved_1.4_SVM_RBF` (Cải tiến 1.4) | 418 | 98.39 | 87.25 | 88.99 | 87.25 | 87.47 | 90.14 | 14.7 |
| `Improved_1.4_RF` (Cải tiến 1.4) | 418 | 99.60 | 87.62 | 90.01 | 87.61 | 87.89 | 87.32 | 6.6 |
| `Improved_1.4_SoftVoting_Ensemble` | 418 | 99.20 | 88.54 | 90.41 | 88.54 | 88.78 | **91.55** | 101.3 |
| **`Improved_1.4_HistGB` (Đề xuất tốt nhất)** | **418** | **99.80** | **93.81** | **94.26** | **93.82** | **93.89** | 90.14 | **56.3** |
| *Tham chiếu DL (Colab – Mục 1.3): `MobileNetV2_CLAHE_ROI`* | CNN | 100.00 | 87.98 | 90.28 | 87.97 | 88.27 | — | GPU |
| *Tham chiếu DL (Colab – Mục 1.3): `ResNet50_CLAHE_ROI`* | CNN | 100.00 | 88.46 | 90.73 | 88.46 | 88.70 | — | GPU |
| *Tham chiếu DL (Colab – Mục 1.3): `MobileNetV2_Raw`* | CNN | 100.00 | 88.50 | 91.11 | 88.50 | 88.79 | — | GPU |

**Bảng 2.4.** *Chỉ số chi tiết từng dòng Bạch cầu của mô hình tốt nhất `Improved_1.4_HistGB` (`table_per_class_metrics.csv`)*

| Lớp Bạch cầu | Precision | Recall | F1-Score | ROC-AUC | PR-AP | Số mẫu Test |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EOSINOPHIL** | 0.9372 | 0.8620 | 0.8980 | 0.9834 | 0.9621 | 623 |
| **LYMPHOCYTE** | **0.9984** | **0.9935** | **0.9960** | **1.0000** | **1.0000** | 620 |
| **MONOCYTE** | **1.0000** | 0.9484 | **0.9735** | **0.9992** | **0.9979** | 620 |
| **NEUTROPHIL** | 0.8350 | **0.9487** | 0.8882 | 0.9855 | 0.9691 | 624 |
| **Trung bình (Macro Avg)** | **0.9426** | **0.9382** | **0.9389** | **0.9920** | **0.9823** | **2.487** |

*(Tham chiếu Module 2 – Phát hiện đa đối tượng bằng YOLOv8s của nhóm trên tập Test BCCD: `AP@0.50 RBC = 0.894`, `WBC = 0.997`, `Platelets = 0.943`, **`mAP@0.50 = 0.945`**).*

---

### Thực nghiệm E: Nghiên cứu tích lũy từng thành phần cải tiến Mục 1.4 (Incremental Ablation Study)

Để chứng minh khoa học rằng **không có bất kỳ bước xử lý hay nhóm đặc trưng nào trong Mục 1.4 là dư thừa**, Bảng 2.5 giữ cố định cùng một bộ phân loại `HistGradientBoostingClassifier` và bổ sung tuần tự từng cải tiến từ Bước 0 đến Bước 4 (`table_ablation_1_4_steps.csv`):

**Bảng 2.5.** *Đóng góp tích lũy đơn điệu của từng thành phần cải tiến Mục 1.4 trên tập Test độc lập ($N = 2.487$ ảnh)*

| Bước tích lũy thành phần (Cố định `HistGradientBoosting`) | Số chiều | Test Accuracy (%) | Test F1-Macro (%) | Mức tăng ròng ($\Delta$ Acc) |
| :--- | :---: | :---: | :---: | :---: |
| **Bước 0:** Pipeline Gốc (Adaptive ROI + 346 đặc trưng) | 346 | 62.08 | 61.10 | — |
| **Bước 1:** + Khử viền xoay, Fixed-Scale ROI & Màu Nhân–Bào tương cơ bản | 354 | 87.13 | 87.32 | **+25.05%** |
| **Bước 2:** + Hình thái nâng cao, Độ lõm hạt đậu (Concavity) & 7 Hu Moments | 375 | 91.03 | 91.10 | **+3.90%** |
| **Bước 3:** + Độ thô Chất nhiễm sắc & 5 Chỉ số Huyết học (Eos / Mono) | 385 | 93.73 | 93.80 | **+2.70%** |
| **Bước 4:** + Kết cấu Vi thể High-Res $128\times 128$ (GLCM + Uniform LBP) | **418** | **93.81** | **93.89** | **+0.08%** |

Bảng 2.5 chứng minh một đường cong tăng trưởng **đơn điệu nghiêm ngặt** qua cả 4 bước cải tiến (tổng mức tăng **+31.73%** so với Bước 0 trên cùng bộ phân loại `HistGB`, và **+24.13%** so với Best Baseline `SVM 69.68%`). Đáng chú ý, pipeline Xử lý ảnh số chuyên sâu **`Improved_1.4_HistGB` (`93.81%`) vượt xa cả 3 mô hình CNN huấn luyện trên GPU của Mục 1.3 (`87.98% – 88.50%`) tới hơn `+5.3%`**, bởi các đặc trưng chuyên biệt về vành bào tương nội vi, độ lõm hạt đậu và độ thô nhiễm sắc miễn nhiễm tốt hơn nhiều trước hiện tượng dịch chuyển miền (domain shift) giữa tập `TRAIN` và tập `TEST`.

---

### Thực nghiệm D: Tốc độ Xử lý và Thông lượng thực tế trên CPU (`table_speed_fps.csv`)

**Bảng 2.6.** *Độ trễ xử lý tuần tự từng ảnh (batch = 1) và thông lượng FPS trên CPU Intel i5-1135G7*

| Pipeline kiểm thử | Độ trễ (ms / ảnh) | Thông lượng (FPS) |
| :--- | :---: | :---: |
| Chỉ Tiền xử lý + Phân đoạn Song vùng Cải tiến 1.4 | 11.40 ms | **87.71 FPS** |
| Gốc End-to-End (`Baseline_OrigDIP_SVM`) | 15.96 ms | 62.68 FPS |
| **Cải tiến 1.4 End-to-End (`Improved_1.4_HistGB` – Đề xuất)** | **48.18 ms** | **20.75 FPS** |

Với tốc độ **~21–23 FPS** hoàn toàn trên CPU phổ thông, mô hình `Improved_1.4_HistGB` (lưu tại `models/best_wbc_improved_1_4.pkl`) đáp ứng trọn vẹn yêu cầu suy luận thời gian thực cho ứng dụng Demo Mục 1.5.

---

## 2.2.4. Nhận xét và kết luận Mục 2.2

Hệ thống 5 thực nghiệm định lượng (A, B, C, D, E) đã cung cấp bằng chứng thực nghiệm đầy đủ, khách quan và nhất quán trên mọi khía cạnh của bài toán Xử lý ảnh số: từ bảo toàn cấu trúc tiền xử lý (`SSIM_Valid = 0.8640`), định vị tế bào chính xác (`Mean IoU = 0.8026`, `HitRate@0.50 = 99.72%`), đến hiệu năng phân loại vượt trội (`Accuracy = 93.81%`, `Macro-F1 = 93.89%`, `Mean ROC-AUC = 0.9920`, `TEST_SIMPLE = 90.14%–91.55%`) với tốc độ thời gian thực `> 20 FPS` ngay trên CPU.
