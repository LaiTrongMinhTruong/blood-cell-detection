# CẤU TRÚC THƯ MỤC DỰ ÁN NHÓM (PROJECT STRUCTURE — CROSS-DOMAIN v2)

Dự án đồ án cuối kỳ môn **Xử lý ảnh số (Digital Image Processing)**:  
**"Hệ thống Phân tích và Phân loại 4 dòng Tế bào Bạch cầu Đa bệnh viện bằng Xử lý ảnh Chuẩn Vật lý (Physics-DIP) và ResNet50+CBAM"**.

---

## 1. Lộ trình tiến hóa giải pháp (Khớp đúng luồng nghiên cứu chốt của nhóm)

1. **Chặng 1 — ML truyền thống trên BCCD (`SVM`, `Random Forest`)**: Raw `40.49%` → DIP `68.88%` (chưa đủ độ chính xác).
2. **Chặng 2 — Deep Learning trên BCCD (`MobileNetV2`, `ResNet50`)**: `~88.5%–89.9%` nhưng bộ Kaggle `blood-cells` chỉ nhân bản xoay từ ~348 tế bào gốc & có lỗi nhãn.
3. **Chặng 3 — Cross-Domain Đa bệnh viện v1**: Mở rộng `PBC Barcelona + Raabin-WBC` (25,412 ảnh Train/Val) và tách riêng `Matek / Munich AML-LMU` (14,743 ảnh Unseen Test). Thử nghiệm v1 (`Bilateral + CLAHE + Reinhard + ROI`) làm tụt điểm so với Raw (`88.03%` vs `92.76%`), đặc biệt làm suy giảm mạnh lớp `MONOCYTE`.
4. **Chặng 4 — Cross-Domain v2 (Bản chốt ứng dụng ★)**: Đổi sang **Physics-DIP v2** (`Auto Border Clean` → `Beer–Lambert Plasma White Balance` → `Gentle Unsharp Masking` → `Full-Frame Resize 224×224`) + `Stain-Aug` + `ResNet50+CBAM` + `3× TTA` → đạt **`93.11% Acc / 90.09% Macro-F1`** trên 14,743 ảnh bệnh viện ngoài miền Matek!

---

## 2. Sơ đồ cây thư mục chuẩn của nhóm

```text
project_cuoi_ky/
├── .gitignore
├── README.md
├── requirements.txt
│
├── docs/                                        # Tài liệu, báo cáo & phân công nhóm
│   ├── lua chon de tai va quy cach cham diem.odt# Phiếu chấm 330đ, phân công chốt & luồng nhóm
│   ├── YeuCau_DoAn_XuLyAnh.pdf                  # Quy định bắt buộc của môn học
│   ├── BaoCao_DoAn_XuLyAnhSo.docx               # [Mục 3.1] Báo cáo đồ án chính thức chuẩn 8 chương
│   ├── CHECKLIST.md                             # Theo dõi phân công & tiến độ 3 thành viên
│   ├── PROJECT_STRUCTURE.md                     # File này
│   ├── baocaochoTruong/                         # Tài liệu bảo vệ & demo trực quan của Trường
│   │   ├── 12_FinalProjectReport.docx           # Mẫu định dạng báo cáo tham khảo của trường
│   │   ├── kich_ban_bao_cao_truong.md           # Kịch bản báo cáo, công thức & vấn đáp (1.1, 1.2, 2.1, 2.2, 3.1)
│   │   ├── bao_cao_cho_truong.md                # Tài liệu kỹ thuật chi tiết & tham chiếu code của Trường
│   │   └── demo_physics_dip_truong.py           # Demo tương tác so sánh Physics-DIP v2 vs v1
│   ├── baocaochoDuc/                            # Tài liệu phần việc của Đức (1.4, 1.5, 2.5, 3.3, 3.5)
│   └── baocaochoLuan/                           # Tài liệu phần việc của Luân (1.3, 2.3, 2.4, 3.2, 3.4)
│
├── data/
│   ├── raw/                                     # [Git ignored] Dữ liệu gốc (pbc-barcelona, raabin-wbc, matek-munich-aml...)
│   └── processed/                               # Bảng chia tập & thống kê Cross-Domain (Mục 2.1 - Trường)
│       ├── crossdomain_train.csv                # 21,600 ảnh Train (85% PBC + Raabin, phân tầng source+label)
│       ├── crossdomain_val.csv                  # 3,812 ảnh Validation (15% PBC + Raabin)
│       ├── crossdomain_test_matek.csv           # 14,743 ảnh Unseen Test (100% Matek Munich AML-LMU)
│       ├── crossdomain_summary.csv              # Thống kê tổng hợp 3 bệnh viện × 4 lớp WBC
│       └── crossdomain_detailed_stats.csv       # Thống kê chi tiết độ phân giải, định dạng & tỉ lệ lớp
│
├── src/                                         # Mã nguồn lõi
│   ├── download_multisource.py                  # [Mục 2.1 - Trường] Tải & liên kết 3 bộ PBC, Raabin, Matek
│   ├── eda_multisource.py                       # [Mục 2.1 - Trường] EDA, chia tập chéo miền & xuất thống kê + biểu đồ
│   ├── draw_pipeline.py                         # [Mục 1.1 - Trường] Vẽ sơ đồ Pipeline tổng thể Physics-DIP v2 (300 DPI)
│   ├── adaptive_preprocessing.py                # [Mục 1.2 - Trường] Cài đặt lõi Physics-DIP v2 (Border Clean, Beer-Lambert WB, Unsharp) & đối chứng v1
│   ├── preprocessing.py                         # [Mục 1.2 - Trường] Module tiền xử lý, Augmentation & xuất bộ hình đối chứng v1 vs v2 (300 DPI)
│   ├── evaluate_experiments.py                  # [Mục 2.2 - Trường] Thực nghiệm định lượng v2 (PSNR/SSIM/WB-Shift, Per-Class F1, ROC/PR, Latency/FPS)
│   ├── dl_models.py                             # [Mục 1.3/1.4] Kiến trúc ResNet50, CBAM, Grad-CAM & suy luận checkpoint .pth
│   ├── baseline_ml.py                           # [Mục 2.4] Đặc trưng thô 346-d & Baseline ML (SVM/RF)
│   ├── image_pipeline.py                        # [Mục 1.3/Tham chiếu] Phân đoạn cổ điển & trích đặc trưng (phục vụ app demo & đối chứng)
│   ├── improved_pipeline.py                     # [Mục 1.4/Tham chiếu] Dual-Zone & metric chất lượng ảnh (phục vụ app demo)
│   ├── error_analysis.py                        # [Mục 2.3] Phân tích lỗi định lượng & định tính
│   ├── evaluate_robustness.py                   # [Mục 2.5] Đánh giá độ bền vững trên ảnh suy biến
│   └── generate_summary.py                      # Tổng hợp bảng đối sánh
│
├── notebooks/
│   ├── train_wbc_crossdomain_v2_colab.ipynb     # Notebook huấn luyện chốt 4 mô hình Cross-Domain v2 (Bản chính thức)
│   ├── train_wbc_crossdomain_v1_colab.ipynb     # Notebook thử nghiệm Cross-Domain v1 (Lưu lịch sử đối chứng)
│   └── train_wbc_classifier_colab.ipynb         # Notebook thử nghiệm BCCD ban đầu (Lưu lịch sử đối chứng)
│
├── models/                                      # Trọng số 4 mô hình chốt Cross-Domain v2
│   ├── crossdomain_stage1_ml_raw.joblib         # Bậc 1a: HistGB Raw 346-feat (31.85% Acc)
│   ├── crossdomain_stage1_resnet50_raw.pth      # Bậc 1b: ResNet50 Raw (91.34% Acc)
│   ├── crossdomain_stage2_resnet50_basic_dip.pth# Bậc 2 : ResNet50 Physics-DIP (90.86% Acc)
│   └── crossdomain_stage3_resnet50_cbam_adaptive.pth # Bậc 3b: ResNet50+CBAM Physics-DIP + TTA (93.11% Acc ★)
│
├── app/
│   └── streamlit_app.py                         # [Mục 1.5 - Đức] Giao diện Demo trực quan tích hợp 4 mô hình chốt v2
│
└── outputs/
    ├── colab_crossdomain_4stages_metrics.json   # Kết quả chốt chính thức v2 trên 14,743 ảnh Matek
    ├── colab_crossdomain_4stages_metrics_v1.json# Kết quả đối chứng v1 trên 14,743 ảnh Matek
    ├── baseline_ml_metrics.json                 # Kết quả lịch sử Chặng 1 (BCCD SVM/RF)
    ├── colab_wbc_metrics.json                   # Kết quả lịch sử Chặng 2 (BCCD MobileNetV2/ResNet50)
    ├── experiments_2_2/                         # [Mục 2.2 - Trường] Bảng CSV/JSON thực nghiệm định lượng v2
    ├── experiments_2_3/                         # [Mục 2.3 - Luân] Kết quả phân tích lỗi
    └── figures/
        ├── 01_eda/                              # [Mục 2.1] Biểu đồ phân bố & Domain Shift 3 bệnh viện
        ├── 02_preprocessing/                    # [Mục 1.1 & 1.2] Sơ đồ Pipeline v2 & đối chứng Physics-DIP v2 vs v1
        ├── 03_classification/                   # Biểu đồ tiến hóa, 4 bậc v2, v1 vs v2, Confusion Matrices
        ├── 06_evaluation_2_2/                   # [Mục 2.2] Biểu đồ PSNR/SSIM/WB-Shift, Per-Class F1, ROC/PR, Latency/FPS
        └── 07_error_analysis_2_3/               # [Mục 2.3] Biểu đồ phân tích lỗi
```

---

## 3. Lệnh chạy lại nhanh các module chính của Trường

```bash
source .venv/bin/activate

# 1. Mục 2.1 — Thống kê chi tiết & biểu đồ EDA 3 bệnh viện (giữ nguyên split seed=42)
python src/eda_multisource.py

# 2. Mục 1.1 — Xuất Sơ đồ Pipeline Tổng thể Cross-Domain v2 (300 DPI)
python src/draw_pipeline.py

# 3. Mục 1.2 — Xuất trọn bộ hình đối chứng Tiền xử lý Physics-DIP v2 vs v1 & Stain-Aug (300 DPI)
python src/preprocessing.py

# 4. Mục 2.2 — Chạy thực nghiệm định lượng v2 (PSNR/SSIM/WB-Shift, ROC/PR, Latency/FPS)
python src/evaluate_experiments.py

# 5. Demo bảo vệ trực quan (Trường) & App Demo nhóm (Đức)
python docs/baocaochoTruong/demo_physics_dip_truong.py
streamlit run app/streamlit_app.py
```
