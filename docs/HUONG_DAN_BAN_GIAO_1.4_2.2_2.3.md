# HƯỚNG DẪN CÀI ĐẶT, CHẠY THỰC NGHIỆM VÀ BÀN GIAO TÍCH HỢP (MỤC 1.4, 2.2, 2.3)

Tài liệu này tổng hợp toàn bộ sản phẩm bàn giao cho trưởng nhóm kiểm tra và tích hợp vào repository chung (`blood-cell-detection`). Toàn bộ công việc được phát triển độc lập trên nhánh cục bộ `feature/duc-1.4-2.2-2.3`, **không sửa/xóa bất kỳ file nào của thành viên khác**, **không push lên `main`**, và **không tự ý merge**.

---

## 1. Danh sách các file đã tạo mới (Không chỉnh sửa file của nhóm)

### A. Mã nguồn & Notebook (`src/`, `notebooks/`)
1. `src/improved_pipeline.py` — **[Mục 1.4]** Cài đặt 4 cải tiến Xử lý ảnh số (Border-Artifact Clean, Phân đoạn Song vùng Nhân–Vành Bào tương & Lọc tiểu cầu, Fixed-Scale Centered ROI $160\times 160$ dùng Reflect Padding, bộ 410 đặc trưng Hình thái + Hu Moments + Màu Song vùng + GLCM + Uniform LBP + HOG) và hàm xuất hình minh họa 300 DPI.
2. `src/evaluate_experiments.py` — **[Mục 2.2]** Script thực nghiệm đầy đủ 4 nhóm kiểm thử định lượng: Exp A (PSNR/SSIM/Entropy/RMS), Exp B (IoU/Dice/HitRate trên 358 ảnh BCCD), Exp C (huấn luyện & đối sánh 6 mô hình trên 12.444 ảnh Kaggle Blood Cells, lưu trọng số tốt nhất & bảng dự đoán Test), Exp D (Latency ms/ảnh & FPS trên CPU).
3. `src/error_analysis.py` — **[Mục 2.3]** Script phân tích định lượng & định tính: xuất 4 ma trận nhầm lẫn đối sánh Baseline vs Cải tiến 1.4, biểu đồ phân bố độ tin cậy & tỉ lệ lỗi theo lớp, lưới ảnh minh họa trường hợp Đúng/Sai và bảng phân loại nguyên nhân gốc rễ lỗi.
4. `notebooks/train_wbc_improved_1_4_colab.ipynb` — **[Mục 1.4 – Nhánh Deep Learning Colab]** Notebook sẵn sàng chạy trên GPU Colab tích hợp tiền xử lý Cải tiến 1.4 vào kiến trúc `ResNet50 + CBAM Attention`.

### B. Báo cáo học thuật chuẩn đưa vào Word (`docs/`)
5. `docs/bao_cao_muc_1_4.md` — Nội dung báo cáo hoàn chỉnh cho **Mục 1.4** (công thức toán học, sơ đồ Mermaid, mã giả thuật toán, phân tích minh họa, trích dẫn IEEE).
6. `docs/bao_cao_muc_2_2.md` — Nội dung báo cáo hoàn chỉnh cho **Mục 2.2** (đầy đủ 5 bảng số liệu thật, công thức độ đo, phân tích kết quả & đối sánh với Deep Learning/YOLOv8 của nhóm).
7. `docs/bao_cao_muc_2_3.md` — Nội dung báo cáo hoàn chỉnh cho **Mục 2.3** (ma trận nhầm lẫn, top cặp lỗi, phân bố độ tin cậy, phân tích 327 ca lỗi theo 4 nhóm nguyên nhân gốc rễ & hướng khắc phục).
8. `docs/HUONG_DAN_BAN_GIAO_1.4_2.2_2.3.md` — File hướng dẫn này.

### C. Kết quả thực nghiệm & Hình ảnh 300 DPI (`outputs/`)
- **Hình ảnh báo cáo 300 DPI:**
  - `outputs/figures/05_improvements/improvement_1_4_visual_comparison.png` (Mục 1.4)
  - `outputs/figures/06_evaluation_2_2/exp_2_2_model_comparison.png` (Mục 2.2)
  - `outputs/figures/06_evaluation_2_2/exp_2_2_roc_pr_curves.png` (Mục 2.2)
  - `outputs/figures/06_evaluation_2_2/exp_2_2_feature_group_importance.png` (Mục 2.2)
  - `outputs/figures/07_error_analysis_2_3/cm_comparison_baseline_vs_improved.png` (Mục 2.3)
  - `outputs/figures/07_error_analysis_2_3/confidence_and_error_rate_2_3.png` (Mục 2.3)
  - `outputs/figures/07_error_analysis_2_3/qualitative_correct_cases_2_3.png` (Mục 2.3)
  - `outputs/figures/07_error_analysis_2_3/qualitative_failure_cases_2_3.png` (Mục 2.3)
- **Bảng số liệu CSV & JSON:**
  - `outputs/experiments_2_2/metrics_summary.json`
  - `outputs/experiments_2_2/table_enhancement_psnr_ssim.csv`
  - `outputs/experiments_2_2/table_segmentation_iou_dice.csv`
  - `outputs/experiments_2_2/table_classification_comparison.csv`
  - `outputs/experiments_2_2/table_per_class_metrics.csv`
  - `outputs/experiments_2_2/table_speed_fps.csv`
  - `outputs/experiments_2_3/error_analysis_summary.json`
  - `outputs/experiments_2_3/table_top_confused_pairs.csv`
  - `outputs/experiments_2_3/table_failure_root_causes.csv`
- **Trọng số mô hình đã huấn luyện (gitignored trong `models/`):**
  - `models/best_wbc_improved_1_4.joblib` (có thể nạp trực tiếp cho ứng dụng Demo Mục 1.5 bằng `joblib.load()`).

---

## 2. Hướng dẫn cài đặt môi trường và chạy tái lập 100%

### Bước 1: Tạo môi trường ảo và cài thư viện (Python 3.10–3.12 khuyến nghị)
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Bước 2: Tải 2 bộ dữ liệu chuẩn (Kaggle Blood Cells + BCCD)
```bash
git clone --depth 1 https://github.com/Shenggan/BCCD_Dataset.git data/raw/BCCD_Dataset
python src/download_data.py
```
*(Lưu ý trên Windows nếu không bật Developer Mode khiến `os.symlink` trong `download_data.py` báo lỗi quyền, chỉ cần dùng `mklink /J` để tạo junction tới thư mục cache của `kagglehub` và `data\raw\BCCD_Dataset\BCCD`.)*

### Bước 3: Chạy lần lượt 3 module Mục 1.4, 2.2, 2.3
```bash
# 1. Xuất hình so sánh trực quan Mục 1.4
python src/improved_pipeline.py

# 2. Chạy toàn bộ 4 thực nghiệm định lượng Mục 2.2 (12,444 ảnh WBC + 358 ảnh BCCD)
python src/evaluate_experiments.py

# 3. Chạy phân tích ma trận nhầm lẫn & nguyên nhân lỗi Mục 2.3
python src/error_analysis.py
```
*(Tổng thời gian chạy lần đầu trên CPU i5 khoảng ~6 phút; các lần chạy sau có cache đặc trưng chỉ mất ~2 phút.)*

---

## 3. Hướng dẫn cho Trưởng nhóm kiểm tra và tích hợp vào nhánh chung

1. **Kiểm tra cách ly nhánh:** Toàn bộ thay đổi hiện nằm gọn trên nhánh cục bộ `feature/duc-1.4-2.2-2.3`. Không có file nào của nhóm (`src/download_data.py`, `src/eda.py`, `src/preprocessing.py`, `src/image_pipeline.py`, `data/processed/*.csv`, `outputs/colab_wbc_metrics.json`, v.v.) bị chỉnh sửa hoặc xóa.
2. **Cách tiếp nhận & review:**
   - Khi trưởng nhóm đồng ý, thành viên có thể push **riêng nhánh** `feature/duc-1.4-2.2-2.3` lên remote (hoặc gửi gói zip các file mới liệt kê ở Mục 1).
   - Trưởng nhóm kiểm tra diff bằng lệnh:
     ```bash
     git fetch origin
     git diff main..origin/feature/duc-1.4-2.2-2.3 --stat
     ```
   - Chạy thử nghiệm 3 lệnh ở Bước 3 phía trên để kiểm chứng.
   - Sau khi duyệt đạt yêu cầu, **Trưởng nhóm tự thực hiện merge** vào `main` và cập nhật trạng thái tích `[x]` cho các mục `1.4`, `2.2`, `2.3` trong `docs/CHECKLIST.md`.
3. **Tích hợp sang ứng dụng Demo (Mục 1.5):** Thành viên làm Mục 1.5 chỉ cần `from src.improved_pipeline import preprocess_improved, segment_wbc_dual_zone, extract_improved_features` và nạp `models/best_wbc_improved_1_4.joblib` để hiển thị trực tiếp ảnh sạch viền, mặt nạ Song vùng Nhân–Bào tương và dự đoán thời gian thực (~22 FPS trên CPU).
