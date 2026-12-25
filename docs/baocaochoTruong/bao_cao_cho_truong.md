# TÀI LIỆU KỸ THUẬT & TRA CỨU CODE CHI TIẾT (PHẦN CỦA TRƯỜNG — CROSS-DOMAIN v2)

- **Sinh viên phụ trách**: **Lại Trọng Minh Trường** — MSSV: `21110934`
- **Các mục phụ trách chính thức (110/330 điểm)**: **`1.1` (20đ) • `1.2` (20đ) • `2.1` (20đ) • `2.2` (25đ) • `3.1` (25đ)**
- **Mô hình chốt ứng dụng mà toàn bộ phần việc xoay quanh**:
  **Bậc 3b ★ — `ResNet50+CBAM` (`Physics-DIP v2 + Stain-Aug + 3× Flip TTA`)** — đạt **`93.11% Acc / 90.09% Macro-F1 / 96.64% EOS F1`** trên **14,743 ảnh Unseen Matek / Munich AML-LMU**.

---

## 1. BẢNG ÁNH XẠ NHANH: MỤC BAREM ↔ FILE CODE ↔ BẢNG SỐ LIỆU ↔ HÌNH 300 DPI

| Mục | Điểm | Mã nguồn chính | Dữ liệu / Bảng kết quả | Hình 300 DPI phục vụ Báo cáo |
| :--- | :---: | :--- | :--- | :--- |
| **1.1** | 20đ | `src/draw_pipeline.py` | `data/processed/crossdomain_detailed_stats.csv` | `outputs/figures/02_preprocessing/overall_pipeline_architecture.png` |
| **1.2** | 20đ | `src/adaptive_preprocessing.py`<br>`src/preprocessing.py`<br>`docs/baocaochoTruong/demo_physics_dip_truong.py` | `outputs/experiments_2_2/table_enhancement_v2.csv`<br>`outputs/experiments_2_2/table_hospital_plasma_convergence.csv` | `outputs/figures/02_preprocessing/v2_step_by_step_3hospitals.png`<br>`outputs/figures/02_preprocessing/v2_preprocessing_comparison_v1_vs_v2.png`<br>`outputs/figures/02_preprocessing/v2_interpolation_and_augmentation.png` |
| **2.1** | 20đ | `src/download_multisource.py`<br>`src/eda_multisource.py` | `data/processed/crossdomain_train.csv` (21,600)<br>`data/processed/crossdomain_val.csv` (3,812)<br>`data/processed/crossdomain_test_matek.csv` (14,743)<br>`data/processed/crossdomain_summary.csv`<br>`data/processed/crossdomain_detailed_stats.csv`<br>`data/processed/crossdomain_split_by_class.csv` | `outputs/figures/01_eda/crossdomain_distribution.png`<br>`outputs/figures/01_eda/crossdomain_domain_comparison.png` |
| **2.2** | 25đ | `src/evaluate_experiments.py` | `outputs/colab_crossdomain_4stages_metrics.json`<br>`outputs/experiments_2_2/table_enhancement_v2.csv`<br>`outputs/experiments_2_2/table_classification_v2_4stages.csv`<br>`outputs/experiments_2_2/table_per_class_metrics_v2.csv`<br>`outputs/experiments_2_2/table_evolution_4phases.csv`<br>`outputs/experiments_2_2/table_roc_pr_v2.csv`<br>`outputs/experiments_2_2/table_speed_fps_v2.csv`<br>`outputs/experiments_2_2/metrics_summary.json` | `outputs/figures/06_evaluation_2_2/exp_2_2_preprocessing_metrics.png`<br>`outputs/figures/06_evaluation_2_2/exp_2_2_per_class_f1_comparison.png`<br>`outputs/figures/06_evaluation_2_2/exp_2_2_roc_pr_curves_v2.png`<br>`outputs/figures/06_evaluation_2_2/exp_2_2_latency_fps_v2.png`<br>`outputs/figures/03_classification/crossdomain_4stages_progression.png`<br>`outputs/figures/03_classification/crossdomain_4stages_confusion_matrices.png` |
| **3.1** | 25đ | `docs/BaoCao_DoAn_XuLyAnhSo.docx` | Đủ 8 chương chuẩn khoa học theo `YeuCau_DoAn_XuLyAnh.pdf` | Nhúng đầy đủ toàn bộ bảng & hình 300 DPI |

---

## 2. TRA CỨU CHI TIẾT CÁC HÀM & THAM SỐ CỐT LÕI TRONG CODE

### 2.1. Pipeline Tiền xử lý Chuẩn Vật lý `Physics-DIP v2` (`src/adaptive_preprocessing.py`)

1. **`auto_clean_borders(img_bgr, v_thresh=55, v_fringe=135)`**:
   - Đọc ảnh sang HSV; tạo lá chắn nhân tím `(95 <= H <= 168) & (S >= 85) & (V >= 40)`.
   - Tìm thành phần liên thông 8-lân cận tối (`V <= 55`) chạm mép ngoài 2 px có diện tích `>= 12 px`.
   - Nếu tồn tại hạt giống, giãn vòng đệm `19×19` để loang vào dải mờ `V <= 135` (không chạm nhân tím), đóng lỗ `MORPH_CLOSE (7×7)`, giãn nhẹ và lấp bằng màu nền huyết tương `np.percentile(img_bgr[valid], 75, axis=0)`.
   - **Hiệu năng đo thực tế (Exp D)**: `0.79 ms/ảnh` (`1,268.60 FPS`).

2. **`plasma_white_balance(img_bgr, ref_plasma_bgr=(238.0, 232.0, 228.0), strength=0.85, valid_mask=None)`**:
   - Trích mặt nạ nền huyết tương `bg_mask`: `(V >= P80) & (S <= max(P35, 35))` (fallback `V >= P85` nếu `< 50` pixel).
   - Ước lượng đèn kính hiển vi $I_0 = \max(\text{median}(I[\text{bg\_mask}]), 30.0)$.
   - Tính hệ số hiệu chỉnh theo từng kênh BGR: `gain = np.clip(ref / bg_bgr, 0.75, 1.35)`.
   - Pha trộn mượt: `out = 0.85 * clip(img * gain, 0, 255) + 0.15 * img`.
   - **Hiệu năng đo thực tế (Exp D)**: `7.77 ms/ảnh` (`128.66 FPS`).

3. **`gentle_unsharp_mask(img_bgr, sigma=1.0, amount=0.35)`**:
   - `blur = cv2.GaussianBlur(img_bgr, (0, 0), sigmaX=1.0)`
   - `sharp = cv2.addWeighted(img_bgr, 1.35, blur, -0.35, 0)`
   - **Hiệu năng đo thực tế (Exp D)**: `0.41 ms/ảnh` (`2,415.50 FPS`).

4. **`extract_physics_dip_cnn_img(img_bgr, out_size=224, wb_strength=0.85, sharpen_amount=0.35)`**:
   - Ghép 3 hàm trên + `cv2.resize` về `224×224` dùng `INTER_AREA` khi thu nhỏ và `INTER_CUBIC` khi phóng to.
   - **Hiệu năng tổng (Exp D)**: **`10.93 ms/ảnh` (`91.47 FPS`)**.

### 2.2. Thống kê Bộ dữ liệu 3 Bệnh viện (`src/eda_multisource.py`)

- **PBC Barcelona**: `9,080` ảnh `.jpg`, kích thước `360×363 (360–366 × 363–369)`, nền huyết tương RGB gốc `(253.8, 228.5, 204.6)`.
- **Raabin-WBC**: `16,332` ảnh `.jpg`, kích thước `575×575 (481–575 × 478–575)`, nền huyết tương RGB gốc `(215.4, 187.0, 177.0)`.
- **Matek / Munich AML-LMU**: `14,743` ảnh `.jpg`, kích thước `400×400`, nền huyết tương RGB gốc `(241.8, 237.9, 236.3)`.
- **Tổng**: **40,155 ảnh** — Train `21,600` (85% PBC+Raabin) / Val `3,812` (15% PBC+Raabin) / Unseen Test `14,743` (100% Matek).
- **Class Weights trong hàm loss v2**: `EOSINOPHIL = 1.5190`, `LYMPHOCYTE = 1.3171`, `MONOCYTE = 2.8678`, `NEUTROPHIL = 0.4477`.

### 2.3. Tóm tắt Kết quả Định lượng Thực nghiệm Mục 2.2 (`src/evaluate_experiments.py`)

- **Chất lượng Tiền xử lý trên 600 ảnh 3 bệnh viện (Exp A)**:
  - **Raw**: `Entropy = 6.151`, `RMS = 44.41`, $\Delta\text{RGB} = 57.85$, **$\Delta E^*_{ab} = 16.01$**.
  - **v1 Basic (`Bilateral + CLAHE 2.0`)**: `PSNR = 20.05 dB`, `SSIM = 0.8472`, `RMS = 56.98 (+12.58)`, $\Delta E^*_{ab} = 13.15$.
  - **v1 Adaptive (`Reinhard + Light CLAHE 1.5`)**: `PSNR = 19.67 dB`, `SSIM = 0.8826`, `RMS = 52.85 (+8.45)`, $\Delta E^*_{ab} = 3.80$.
  - **v2 Physics-DIP Chốt (`Beer–Lambert WB + Gentle Unsharp ★`)**: **`PSNR = 24.16 dB`**, **`SSIM = 0.9885`**, `Entropy = 6.225 (+0.0735)`, `RMS = 45.91 (+1.51)`, **$\Delta E^*_{ab} = 3.27$** (giảm **79.6%** độ lệch màu giữa 3 bệnh viện!).
- **Hội tụ nền huyết tương sau v2 Physics-DIP (CIE-Lab)**:
  - PBC: `L*=91.66, a*=+0.13, b*=+0.02` | Raabin: `L*=89.51, a*=+0.64, b*=+0.13` | Matek: `L*=91.94, a*=+0.01, b*=-3.32`.
- **Phân loại trên 14,743 ảnh Unseen Matek (Exp B)** & **ROC/PR trên 800 ảnh phân tầng (Exp C)**:
  - **Bậc 1a (ML Raw)**: `31.85% Acc` | `23.89% Macro-F1` | `Macro ROC-AUC = 0.6147` | `9.84 ms (101.6 FPS)`
  - **Bậc 1b (`ResNet50 Raw`)**: `91.34% Acc` | `87.25% Macro-F1` | `Macro ROC-AUC = 0.9632` | `63.39 ms (15.8 FPS)`
  - **Bậc 2 (`ResNet50 Physics-DIP`)**: `90.86% Acc` | `86.34% Macro-F1` | `Macro ROC-AUC = 0.9512` | `73.33 ms (13.6 FPS)`
  - **Bậc 3b ★ (`ResNet50+CBAM Physics-DIP + Stain-Aug + 3× TTA`)**: **`93.11% Acc`** | **`90.09% Macro-F1`** (`EOS 96.64%`, `LYM 91.23%`, `MON 74.95%`, `NEU 97.56%`) | **`Macro ROC-AUC = 0.9709`** (`EOS 0.9916`, `NEU 0.9950`) | Single-Pass `74.12 ms (13.5 FPS)` / 3× TTA `195.13 ms (5.1 FPS)`.

---

## 3. LỆNH CHẠY DEMO & KIỂM CHỨNG NHANH TRƯỚC KHI VÀO PHÒNG BẢO VỆ

```bash
source .venv/bin/activate

# 1. Demo trực quan so sánh Physics-DIP v2 vs v1 có thanh trượt tham số (dùng khi trả lời Mục 1.2)
python docs/baocaochoTruong/demo_physics_dip_truong.py

# 2. Mở App Web Streamlit của nhóm (dùng khi cần minh họa dự đoán 4 bậc + Grad-CAM)
streamlit run app/streamlit_app.py
```
