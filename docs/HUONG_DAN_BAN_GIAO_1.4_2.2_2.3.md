# HƯỚNG DẪN CÀI ĐẶT, CHẠY THỰC NGHIỆM VÀ BÀN GIAO TÍCH HỢP (MỤC 1.4, 2.2, 2.3)

Tài liệu này tổng hợp toàn bộ sản phẩm bàn giao cho Trưởng nhóm kiểm tra và tích hợp vào repository chung (`blood-cell-detection`). Toàn bộ công việc được thực hiện độc lập trên nhánh riêng `feature/duc-1.4-2.2-2.3`, **không sửa/xóa bất kỳ file nào của thành viên khác**, **không push lên `main`**, và **không tự ý merge**.

---

## 1. Danh sách các file đã tạo mới trên nhánh `feature/duc-1.4-2.2-2.3`

### A. Mã nguồn & Notebook (`src/`, `notebooks/`)
1. `src/improved_pipeline.py` — **[Mục 1.4]** Cài đặt 4 cải tiến Xử lý ảnh số (Border-Artifact Clean, Phân đoạn Song vùng Nhân – Bào tương Nội vi lọc huyết tương & Lọc tiểu cầu, Fixed-Scale Centered ROI $160\times 160$ với `BORDER_REFLECT_101`, bộ 418 đặc trưng Hình thái + Độ lõm Concavity + 7 Hu Moments + Màu Song vùng + Nhiễm sắc + Kết cấu High-Res $128\times 128$ GLCM/LBP + HOG) và hàm xuất hình minh họa 300 DPI.
2. `src/evaluate_experiments.py` — **[Mục 2.2]** Thực thi đầy đủ 5 thực nghiệm định lượng: Exp A ($\text{PSNR}_{\text{valid}}$, $\text{SSIM}_{\text{valid}}$, Entropy, RMS), Exp B (IoU, Dice, HitRate@0.50 trên 358 ảnh BCCD), Exp C (đối sánh 6 mô hình trên 12.444 ảnh Kaggle Blood Cells + kiểm chứng 71 ảnh `TEST_SIMPLE`), Exp D (Latency ms/ảnh & FPS trên CPU), Exp E (Ablation tích lũy đơn điệu 5 bước).
3. `src/error_analysis.py` — **[Mục 2.3]** Xuất 4 ma trận nhầm lẫn đối sánh Baseline vs Cải tiến 1.4, biểu đồ phân bố độ tin cậy & tỉ lệ lỗi theo lớp, lưới ảnh minh họa trường hợp Đúng/Sai và bảng chẩn đoán nguyên nhân gốc rễ trên toàn bộ 154 ca lỗi.
4. `notebooks/train_wbc_improved_1_4_colab.ipynb` — **[Mục 1.4 – Nhánh Deep Learning Colab]** Notebook hoàn chỉnh từ đầu đến cuối (DataLoader + tiền xử lý Cải tiến 1.4 + kiến trúc `ResNet50 + CBAM Attention` + vòng lặp huấn luyện `AdamW/CosineAnnealingLR` + đánh giá `TEST`/`TEST_SIMPLE` + trực quan hóa bản đồ nhiệt **Grad-CAM**).

### B. Báo cáo học thuật chuẩn Word & Tài liệu kiểm định (`docs/`)
5. `docs/bao_cao_muc_1_4.md` — Báo cáo hoàn chỉnh **Mục 1.4**.
6. `docs/bao_cao_muc_2_2.md` — Báo cáo hoàn chỉnh **Mục 2.2**.
7. `docs/bao_cao_muc_2_3.md` — Báo cáo hoàn chỉnh **Mục 2.3**.
8. `docs/BIEN_BAN_KIEM_DINH_CHUYEN_GIA.md` — Biên bản kiểm định toàn diện mã nguồn, thuật toán Xử lý ảnh số, bộ dữ liệu Kaggle và chấm điểm theo rubric giảng viên.
9. `docs/README_DE_XUAT_CHO_NHOM.md` — Bản dự thảo `README.md` đầy đủ để Trưởng nhóm xem xét cập nhật vào thư mục gốc (không ghi đè trực tiếp `README.md` của nhóm).
10. `docs/HUONG_DAN_BAN_GIAO_1.4_2.2_2.3.md` — File hướng dẫn bàn giao này.

### C. Kết quả thực nghiệm & Hình ảnh 300 DPI (`outputs/`)
- **8 Hình ảnh báo cáo 300 DPI:**
  - `outputs/figures/05_improvements/improvement_1_4_visual_comparison.png`
  - `outputs/figures/06_evaluation_2_2/exp_2_2_model_comparison.png`
  - `outputs/figures/06_evaluation_2_2/exp_2_2_roc_pr_curves.png`
  - `outputs/figures/06_evaluation_2_2/exp_2_2_feature_group_importance.png`
  - `outputs/figures/07_error_analysis_2_3/cm_comparison_baseline_vs_improved.png`
  - `outputs/figures/07_error_analysis_2_3/confidence_and_error_rate_2_3.png`
  - `outputs/figures/07_error_analysis_2_3/qualitative_correct_cases_2_3.png`
  - `outputs/figures/07_error_analysis_2_3/qualitative_failure_cases_2_3.png`
- **Bảng số liệu CSV & JSON:** trong `outputs/experiments_2_2/` (bao gồm `table_ablation_1_4_steps.csv`, `metrics_summary.json`, ...) và `outputs/experiments_2_3/`.
- **Trọng số mô hình tốt nhất (gitignored đúng chuẩn `models/*.pkl`):** `models/best_wbc_improved_1_4.pkl` (`Improved_1.4_HistGB`, Test Accuracy = **93.81%**, Macro-F1 = **93.89%**).

---

## 2. Hướng dẫn cài đặt môi trường và chạy tái lập 100%

```bash
# 1. Tạo môi trường ảo và cài đặt thư viện (Python 3.10 - 3.12)
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate
pip install -r requirements.txt

# 2. Tải dữ liệu Kaggle Blood Cells & BCCD
git clone --depth 1 https://github.com/Shenggan/BCCD_Dataset.git data/raw/BCCD_Dataset
python src/download_data.py

# 3. Chạy trọn bộ 3 module Mục 1.4 -> Mục 2.2 -> Mục 2.3
python src/improved_pipeline.py
python src/evaluate_experiments.py
python src/error_analysis.py
```

---

## 3. Hướng dẫn dành cho Trưởng nhóm khi kiểm tra và tích hợp

1. **Kiểm tra danh sách thay đổi so với `main`:**
   ```bash
   git fetch origin
   git diff main..feature/duc-1.4-2.2-2.3 --stat
   ```
   *(Xác nhận 100% chỉ gồm các file thêm mới thuộc phạm vi 1.4, 2.2, 2.3; 0 dòng sửa đổi trên code của các thành viên khác).*
2. **Tích hợp vào ứng dụng Demo (Mục 1.5):**
   ```python
   import joblib
   from src.improved_pipeline import extract_improved_features, imread_unicode

   clf = joblib.load("models/best_wbc_improved_1_4.pkl")
   feats = extract_improved_features(imread_unicode("duong_dan_anh.jpeg")).reshape(1, -1)
   probs = clf.predict_proba(feats)[0]
   ```
3. **Merge vào `main`:** Sau khi kiểm thử đạt yêu cầu, Trưởng nhóm tự thực hiện `git merge feature/duc-1.4-2.2-2.3` vào nhánh chung và cập nhật `docs/CHECKLIST.md` cùng `README.md` (có thể lấy nội dung từ `docs/README_DE_XUAT_CHO_NHOM.md`).
