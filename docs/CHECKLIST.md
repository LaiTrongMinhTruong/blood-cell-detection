# CHECKLIST TIẾN ĐỘ ĐỒ ÁN XỬ LÝ ẢNH SỐ (PHÂN CÔNG CHỐT — CROSS-DOMAIN v2)

**Đề tài**: Hệ thống Phân tích và Phân loại 4 dòng Tế bào Bạch cầu Đa bệnh viện bằng Xử lý ảnh Chuẩn Vật lý (Physics-DIP) và ResNet50+CBAM  
**Dữ liệu chốt**: `PBC Barcelona` (9,080) + `Raabin-WBC` (16,332) → Unseen External Test `Matek / Munich AML-LMU` (14,743) = **40,155 ảnh gốc**.  
**Mô hình chốt ứng dụng**: **Bậc 3b — `ResNet50+CBAM` (Physics-DIP + Stain-Aug + 3× TTA)** đạt **93.11% Acc / 90.09% Macro-F1 / 96.64% EOS F1** trên 14,743 ảnh bệnh viện độc lập Matek.

---

## 👥 PHÂN CÔNG TRÁCH NHIỆM CHỐT THEO BAREM 330 ĐIỂM (Mỗi SV 110 điểm)

| Thành viên | Mục phụ trách (Chốt) | Tổng điểm |
| :--- | :--- | :---: |
| **Lại Trọng Minh Trường (21110934)** | **`1.1`** (20đ), **`1.2`** (20đ), **`2.1`** (20đ), **`2.2`** (25đ), **`3.1`** (25đ) | **110đ** |
| **Võ Lê Hoàng Đức (24133013)** | **`1.4`** (20đ), **`1.5`** (20đ), **`2.5`** (25đ), **`3.3`** (25đ), **`3.5`** (20đ) | **110đ** |
| **Duy Luân** | **`1.3`** (30đ), **`2.3`** (20đ), **`2.4`** (20đ), **`3.2`** (20đ), **`3.4`** (20đ) | **110đ** |

---

## ✅ PHẦN ĐẢM NHẬN CỦA TRƯỜNG (`1.1`, `1.2`, `2.1`, `2.2`, `3.1`)

### 📌 Mục 1.1 – Phân tích bài toán, đặc điểm ảnh đầu vào & Sơ đồ Pipeline tổng thể (20đ)
- [x] Phân tích đặc điểm ảnh kính hiển vi đa bệnh viện (`PBC 360×363`, `Raabin 575×575`, `Matek 400×400`), kênh màu RGB/HSV/CIE-Lab, hiện tượng lệch miền quang học (Domain Shift) & góc đen xoay.
- [x] Vẽ lại Sơ đồ Pipeline tổng thể Cross-Domain v2 300 DPI (`src/draw_pipeline.py` → `outputs/figures/02_preprocessing/overall_pipeline_architecture.png`).
- [x] Viết hoàn chỉnh nội dung Báo cáo mục 1.1 (Chương 1, 3.1, 4.1).

### 📌 Mục 1.2 – Cài đặt Tiền xử lý & Tăng cường ảnh Physics-DIP v2 (20đ)
- [x] Cài đặt chuẩn `Auto Border Clean (2 ngưỡng trễ)`, `Beer–Lambert Plasma White Balance`, `Gentle Unsharp Masking`, `Resize INTER_AREA/INTER_CUBIC 224×224`, `Stain-Aware Augmentation` (`src/adaptive_preprocessing.py`, `src/preprocessing.py`).
- [x] Xuất bộ hình minh họa 300 DPI trước/sau từng bước trên 3 bệnh viện + đối chứng trực quan v1 (`Global HE`, `Bilateral+CLAHE`, `Reinhard`) vs v2 (`Beer–Lambert WB + Unsharp`) kèm Histogram + nội suy & Augmentation.
- [x] Viết hoàn chỉnh nội dung Báo cáo mục 1.2 (nguyên lý, công thức, tham số, pseudo-code & lý do chọn/loại).

### 📌 Mục 2.1 – Xây dựng & Khảo sát bộ dữ liệu Cross-Domain 3 bệnh viện (20đ)
- [x] Tải & liên kết 3 bộ dữ liệu chuẩn quốc tế (`src/download_multisource.py`): PBC, Raabin, Matek (40,155 ảnh, loại bỏ BCCD khỏi tập train/test chốt).
- [x] Chia tập chéo bệnh viện 0% data leakage (`src/eda_multisource.py`): Train 21,600 (85%) / Val 3,812 (15%) / Unseen Matek Test 14,743.
- [x] Xuất thống kê chi tiết (`crossdomain_summary.csv`, `crossdomain_detailed_stats.csv`: định dạng file, độ phân giải, phân bố lớp, ánh xạ nhãn Matek, Class Weights) & biểu đồ 300 DPI tại `outputs/figures/01_eda/`.
- [x] Viết hoàn chỉnh nội dung Báo cáo mục 2.1 (Chương 3).

### 📌 Mục 2.2 – Thực nghiệm & Thu thập độ đo đánh giá v2 (`src/evaluate_experiments.py`) (25đ)
- [x] **Exp A**: Đánh giá chất lượng tiền xử lý ảnh trên 600 ảnh 3 bệnh viện (PSNR, SSIM, Shannon Entropy, RMS Contrast & Độ lệch màu nền huyết tương trước/sau WB).
- [x] **Exp B**: Tổng hợp đầy đủ độ đo phân loại (Accuracy, Precision, Recall, Macro-F1, Per-Class F1/Recall) cho 4 mô hình chốt v2 trên 14,743 ảnh Matek & bảng tiến trình 4 chặng (ML → BCCD CNN → v1 → v2).
- [x] **Exp C**: Suy luận thực tế thu xác suất, tính ROC-AUC & PR-AP (từng lớp & Macro) và xuất biểu đồ ROC/PR 300 DPI.
- [x] **Exp D**: Benchmark tốc độ xử lý thực tế (Latency ms/ảnh & FPS) cho từng bước Physics-DIP và từng mô hình chốt (có/không 3× TTA).
- [x] Xuất toàn bộ bảng CSV/JSON tại `outputs/experiments_2_2/` & 4 biểu đồ 300 DPI tại `outputs/figures/06_evaluation_2_2/`.

### 📌 Mục 3.1 – Khung & Nội dung Báo cáo đầy đủ theo quy định (`docs/BaoCao_DoAn_XuLyAnhSo.docx`) (25đ)
- [x] Xây dựng báo cáo chuẩn khoa học đủ **8 chương bắt buộc** theo `YeuCau_DoAn_XuLyAnh.pdf` (xóa bỏ hoàn toàn Module 2 YOLOv8s và các số liệu BCCD cũ).
- [x] Hoàn thiện đầy đủ các chương/mục của Trường (Chương 1, 2, 3, 4.1–4.2, 5.1–5.2, 7, khung Chương 8 IEEE) kèm khung tích hợp rõ ràng cho Đức và Luân ghép phần chuyên sâu.
- [x] Hoàn thiện tài liệu & kịch bản bảo vệ trực tiếp + demo tương tác cho Trường trong `docs/baocaochoTruong/`.

---

## 🤝 PHẦN PHỐI HỢP CỦA ĐỨC (`1.4, 1.5, 2.5, 3.3, 3.5`) & LUÂN (`1.3, 2.3, 2.4, 3.2, 3.4`)

- [x] **Đức**: Cập nhật báo cáo phần `1.4` (cải tiến v1 → v2: Physics-DIP + CBAM + Stain-Aug + TTA + so sánh Grad-CAM), `1.5` (kiểm thử, chụp 3 ảnh màn hình thực tế & mô tả luồng Demo Streamlit v2), `2.5` (đánh giá độ bền vững 12 điều kiện / 5 nhóm & Ablation Study 2 tầng trên bộ v2 Matek), `3.3` (rà soát đánh số/chú thích toàn báo cáo + bổ sung Danh mục Hình ảnh 21 hình & Danh mục Bảng 15 bảng), `3.5` (chuẩn hóa định dạng Times New Roman 13pt đen–trắng, lề A4, `tblHeader`/`cantSplit`) + kịch bản bảo vệ tại `docs/baocaochoDuc/`.
- [ ] **Luân**: Cập nhật báo cáo phần `1.3` (kiến trúc chính ResNet50+CBAM, tham số huấn luyện, Grad-CAM), `2.3` (phân tích định lượng/định tính & Failure Analysis trên Matek 14,743 ảnh), `2.4` (so sánh Baseline 1a/1b & công trình tham chiếu), `3.2` (làm rõ mạch khảo sát – xây dựng – đánh giá giải pháp), `3.4` (rà soát trích dẫn & tài liệu tham khảo chuẩn IEEE).
