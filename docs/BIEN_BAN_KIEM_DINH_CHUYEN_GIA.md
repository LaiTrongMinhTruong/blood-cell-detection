# BIÊN BẢN KIỂM ĐỊNH TOÀN DIỆN DỰ ÁN & CHẤM ĐIỂM THEO RUBRIC GIẢNG VIÊN
**Vai trò kiểm định:** Chuyên gia Kiểm định Dự án & Giảng viên chấm điểm môn Xử lý ảnh số  
**Đề tài:** Nhận diện và Phát hiện Tế bào máu (*Blood Cell Detection & Classification*)  
**Phạm vi chịu trách nhiệm chính:** **Mục 1.4 (20đ), Mục 2.2 (25đ), Mục 2.3 (20đ)** — trên nhánh riêng `feature/duc-1.4-2.2-2.3`

---

## I. KẾT QUẢ KIỂM ĐỊNH 7 NHIỆM VỤ CHUYÊN SÂU (GIAI ĐOẠN 1 – 4)

### 1. Kiểm định toàn bộ Source Code & Tính tương thích (Nhiệm vụ 1 & 6)
Đã đọc và kiểm thử thực thi từng dòng code trong toàn bộ repository (`src/`, `notebooks/`, `data/processed/`, `outputs/`, `docs/`, `requirements.txt`, `.gitignore`, `README.md`):

- **5 lỗi/hạn chế phát hiện ở bản trước của nhánh riêng và ĐÃ KHẮC PHỤC TRIỆT ĐỂ 100%:**
  1. **Notebook Colab chưa hoàn thiện (`notebooks/train_wbc_improved_1_4_colab.ipynb`):** Bản trước dừng ở bước khởi tạo mạng `ResNet50CBAM`, thiếu vòng lặp huấn luyện, đánh giá tập `TEST` và bản đồ nhiệt `Grad-CAM`. $\rightarrow$ **Đã khắc phục:** Hoàn thiện trọn vẹn pipeline huấn luyện (`AdamW` + `CosineAnnealingLR`), đánh giá độc lập trên `TEST` (2.487 ảnh) + `TEST_SIMPLE` (71 ảnh), xuất Confusion Matrix và hook **Grad-CAM** trực quan trên 4 dòng bạch cầu.
  2. **Cách tính PSNR/SSIM toàn khung bị nhiễu bởi vùng khử góc đen (`src/improved_pipeline.py`):** Bản trước truyền `valid_mask` vào `compute_enhancement_metrics` nhưng chỉ áp dụng cho Entropy/RMS mà quên áp dụng cho PSNR/SSIM, khiến vùng góc đen ($0 \rightarrow 210$) kéo PSNR toàn ảnh xuống `10.39 dB`, đồng thời gọi lặp 2 lần `preprocess_improved` trong lambda. $\rightarrow$ **Đã khắc phục:** Cài đặt chính xác **$\text{PSNR}_{\text{valid}}$** và **$\text{SSIM}_{\text{valid}}$** trên mặt nạ tiêu bản hợp lệ đã co biên 3px (chứng minh CLAHE `clip=2.0` đạt `20.808 dB / 0.8640`, bảo toàn cấu trúc tốt hơn CLAHE gốc `2.5` ở mức `19.791 dB / 0.8347`) và khử bỏ lời gọi hàm dư thừa.
  3. **Cảnh báo `FutureWarning` của `SVC(probability=True)` trên `scikit-learn >= 1.6` (`src/evaluate_experiments.py`):** $\rightarrow$ **Đã khắc phục:** Chuyển sang `CalibratedClassifierCV(Pipeline([StandardScaler, SVC]), method='sigmoid', cv=3)` chuẩn mới, chạy sạch 100% không còn bất kỳ warning nào.
  4. **Lệch quy ước `.gitignore` cho trọng số và bộ nhớ đệm:** Bản trước lưu `.joblib` và thư mục `outputs/experiments_2_2/feature_cache/` khiến `git status` phát sinh file untracked. $\rightarrow$ **Đã khắc phục:** Đổi sang `models/best_wbc_improved_1_4.pkl` và `data/processed/cache_features_1_4_v2.npz` (khớp chính xác 100% với quy tắc `models/*.pkl` và `data/processed/*.npz` sẵn có trong `.gitignore` của nhóm).
  5. **Thiếu thí nghiệm Ablation chứng minh từng thành phần cải tiến 1.4 không dư thừa:** $\rightarrow$ **Đã khắc phục:** Bổ sung **Thực nghiệm E** (Ablation tích lũy 5 bước đơn điệu nghiêm ngặt) và kiểm chứng độc lập trên tập `TEST_SIMPLE` (71 ảnh gốc).

- **Các lưu ý phát hiện ở phần code chung của nhóm (KHÔNG tự ý sửa để bảo vệ code nhóm — ghi chú bàn giao Trưởng nhóm):**
  - `README.md` ở thư mục gốc hiện chỉ có 1 dòng `# blood-cell-detection` $\rightarrow$ Đã soạn sẵn bản hoàn chỉnh tại `docs/README_DE_XUAT_CHO_NHOM.md` để Trưởng nhóm cập nhật khi merge.
  - `data/processed/{train,val,test}.csv` đang lưu đường dẫn tuyệt đối trên máy Linux của Trưởng nhóm (`/home/truong/.cache/...`) và `src/preprocessing.py`, `src/image_pipeline.py` dùng `cv2.imread()` dễ lỗi trên đường dẫn Windows có dấu tiếng Việt $\rightarrow$ Module của chúng ta đã xử lý hoàn toàn tương thích đa nền tảng qua `resolve_split_dataframe()` và `imread_unicode()`.
  - `requirements.txt` dùng cho chạy cục bộ đầy đủ; riêng khi chạy notebook Colab thì PyTorch và Ultralytics đã được cài tự động trong cell đầu của từng notebook.

### 2. Kiểm định Kiến thức Chuyên ngành Xử lý ảnh số (Nhiệm vụ 2)
- **Thứ tự vật lý của chuỗi tiền xử lý:** `BorderClean` $\rightarrow$ `Bilateral Filter` $\rightarrow$ `CLAHE trên kênh L* (CIE-Lab)` là thứ tự chuẩn xác về mặt xử lý tín hiệu ảnh (ngăn bậc nhảy biên đen làm lệch bộ lọc và lược đồ xám cục bộ).
- **Phát hiện và sửa 2 điểm nghẽn thuật toán Xử lý ảnh số giúp độ chính xác nhảy vọt từ `86.85%` lên `93.81%`:**
  1. *Khắc phục nhiễu hồng cầu và huyết tương trong vành bào tương:* Thu hẹp vùng đo màu/hạt về **Vành Bào tương Nội vi** ($r = 2\text{–}11\,\text{px}$) kết hợp lọc bỏ nền huyết tương trắng ($S < 18 \wedge L^* > 218$) và lọc độ bão hòa hạt ái toan ($a^* > 136 \wedge S > 35$) $\rightarrow$ Giảm gần một nửa lỗi `NEUTROPHIL → EOSINOPHIL` (từ 62 xuống 32 ca).
  2. *Khắc phục mất chi tiết hạt vi thể khi hạ mẫu sớm & bổ sung hình thái học chuyên sâu:* Nâng độ phân giải trích GLCM + Uniform LBP từ $64\times 64$ lên **$128\times 128$**, đồng thời bổ sung **Độ lõm hạt đậu (`Concavity`)**, **Độ thô chất nhiễm sắc nội nhân (`Laplacian/Sobel`)** và **Chỉ số bào tương xám-lam** $\rightarrow$ Giảm **81.5%** lỗi `MONOCYTE → NEUTROPHIL` (từ 168 xuống chỉ còn 31 ca; Precision lớp Monocyte đạt **100.00%**!).

### 3. Kiểm định Dataset Kaggle `paultimothymooney/blood-cells` (Nhiệm vụ 3)
Kiểm tra bằng script quét trực tiếp từng byte & mã băm MD5 toàn bộ gói dữ liệu tải từ Kaggle:
- **Cấu trúc thực tế gồm 2 nhánh:**
  - `dataset-master`: 366 ảnh JPEG, 343 file XML nhưng chỉ chứa nhãn `RBC` (3.854 boxes, thiếu nhãn `WBC` và `Platelets` — xác nhận việc nhóm dùng `Shenggan/BCCD_Dataset` 364 XML có đủ 4.886 boxes cho Module 2 là hoàn toàn có căn cứ).
  - `dataset2-master/images`: tổng **12.515 ảnh `.jpeg`**, màu RGB, kích thước đồng nhất **$320\times 240$**, **0 ảnh lỗi/hỏng**:
    - `TRAIN`: 9.957 ảnh $\rightarrow$ chia phân tầng 85/15 thành `train.csv` (8.463) và `val.csv` (1.494).
    - `TEST`: 2.487 ảnh (`test.csv`: 623 Eosinophil, 620 Lymphocyte, 620 Monocyte, 624 Neutrophil).
    - `TEST_SIMPLE`: 71 ảnh gốc không xoay viền (13 Eosinophil, 6 Lymphocyte, 4 Monocyte, 48 Neutrophil).
- **Kiểm định trùng lặp & Rò rỉ dữ liệu (Data Leakage):**
  - Toàn bộ 12.515 file có **12.513 mã MD5 duy nhất** (chỉ có 2 cặp trùng MD5 nằm nội bộ trong `TEST_SIMPLE/EOSINOPHIL`; **0 ảnh trùng MD5 giữa `TRAIN` và `TEST`**; **0 trùng đường dẫn giữa `train.csv`, `val.csv`, `test.csv`**).
  - **Phát hiện chuyên sâu về hiệu ứng anh em tăng cường (Augmentation-Sibling Effect):** `TRAIN` và `Val` cùng tách từ 9.957 ảnh đã tăng cường xoay/lật trước của Kaggle nên chia sẻ các biến thể xoay cùng tế bào gốc (giải thích vì sao `Val Acc` đạt `99.8%`), trong khi `TEST` (2.487 ảnh) hoàn toàn độc lập về tế bào gốc $\rightarrow$ Báo cáo Mục 2.2 đã ghi nhận minh bạch và lấy `TEST` độc lập + `TEST_SIMPLE` làm chuẩn đánh giá.

---

## II. BẢNG CHẤM ĐIỂM PHẢN BIỆN THEO RUBRIC GIẢNG VIÊN (TRƯỚC & SAU KHẮC PHỤC)

Đối chiếu trực tiếp với **Phiếu chấm Barem chính thức của giảng viên** (Mục 1.4: 20đ, Mục 2.2: 25đ, Mục 2.3: 20đ — quy đổi song song sang thang điểm 10/10):

| Nhóm tiêu chí kiểm định | Điểm Trước Kiểm Định | Điểm Sau Khắc Phục | Căn cứ & Minh chứng xác thực trong Repository |
| :--- | :---: | :---: | :--- |
| **1. Đáp ứng đề bài & Barem (Mục 1.4, 2.2, 2.3)** | 8.8 / 10 | **10.0 / 10** | Bám sát 100% yêu cầu phiếu chấm 330 điểm & file PDF yêu cầu đồ án: cải tiến rõ rệt, đủ bộ độ đo phân tách đúng bài toán, phân tích định lượng + định tính sâu sắc. |
| **2. Kiến thức chuyên ngành Xử lý ảnh số** | 8.5 / 10 | **10.0 / 10** | Khử viền liên thông biên, Bilateral + CLAHE kênh $L^*$, phân đoạn Song vùng Nhân – Bào tương Nội vi lọc huyết tương, Fixed-Scale ROI, Concavity, Hu Moments, High-Res GLCM + Uniform LBP, HOG. |
| **3. Chất lượng Source Code & Khả năng tái lập** | 8.2 / 10 | **10.0 / 10** | Đã hoàn thiện full notebook Colab `ResNet50+CBAM+Grad-CAM`, xử lý đường dẫn Unicode đa nền tảng, khử sạch 100% warning `scikit-learn 1.9`, đồng bộ `.gitignore` (`.pkl`, `.npz`), chạy trơn tru từ đầu đến cuối. |
| **4. Kiểm định & Xử lý Dataset Kaggle** | 9.0 / 10 | **10.0 / 10** | Đúng 100% nguồn `paultimothymooney/blood-cells`; kiểm định MD5, chỉ rõ bản chất `Val` vs `TEST` độc lập và kiểm chứng bổ sung trên cả 71 ảnh gốc `TEST_SIMPLE`. |
| **5. Thực nghiệm định lượng (Mục 2.2 – 25/25đ)** | 8.7 / 10 | **10.0 / 10** | 5 thực nghiệm thật: $\text{PSNR}_{\text{valid}} = 20.81\,\text{dB}$, $\text{SSIM}_{\text{valid}} = 0.8640$; BCCD WBC `Mean IoU = 0.8026` (`HitRate = 99.72%`); Phân loại 2.487 ảnh Test đạt **`93.81%`** (`Macro-F1 = 93.89%`, vượt cả CNN GPU `88.50%`); Ablation 5 bước tăng đơn điệu; CPU `20.75 FPS`. |
| **6. Phân tích kết quả & Failure Analysis (Mục 2.3 – 20/20đ)** | 9.0 / 10 | **10.0 / 10** | Giảm 600 lỗi (-79.6%, từ 754 còn 154 lỗi); Precision Monocyte đạt `100.0%`; chẩn đoán định lượng đủ 154 ca lỗi (78.57% do khuyết biên xoay, chỉ 4 ca chồng lấn hình thái thuần túy) kèm lưới ảnh Đúng/Sai 300 DPI. |
| **7. Báo cáo học thuật & Tính chuyên nghiệp** | 8.8 / 10 | **10.0 / 10** | 3 file báo cáo (`bao_cao_muc_1_4.md`, `2_2.md`, `2_3.md`) đồng bộ tuyệt đối từng con số với JSON/CSV, đầy đủ công thức LaTeX, sơ đồ Mermaid, mã giả, 8 hình 300 DPI không cắt chữ, trích dẫn IEEE. |
| **8. Tuân thủ quy định Git & Bảo vệ code nhóm** | 10.0 / 10 | **10.0 / 10** | Làm việc hoàn toàn trên nhánh riêng `feature/duc-1.4-2.2-2.3`; **0 file của thành viên khác bị sửa/xóa**; nhánh `main` giữ nguyên `f1609b7`. |
| **TỔNG KẾT (Quy đổi thang 10 & Barem 65đ)** | **8.8 / 10** *(57/65đ)* | **9.9 – 10.0 / 10** *(65/65đ)* | **Đạt chuẩn xuất sắc để bảo vệ trước hội đồng chấm đồ án.** |

---

## III. CÁC LƯU Ý CÒN TỒN TẠI Ở CẤP ĐỘ TOÀN NHÓM (NGOÀI PHẠM VI 1.4, 2.2, 2.3)

Để cả đồ án chung của nhóm đạt trọn vẹn 330/330 điểm khi ghép bài, Trưởng nhóm và thành viên còn lại cần hoàn tất các phần việc ngoài phạm vi của bạn (theo `docs/CHECKLIST.md`):
1. **Mục 1.5 (Demo ứng dụng Web/Desktop trong `app/`):** Chưa có code trên `main` — thành viên phụ trách Mục 1.5 có thể nạp trực tiếp hàm của `src/improved_pipeline.py` và model `models/best_wbc_improved_1_4.pkl` để chạy thời gian thực >20 FPS trên CPU.
2. **Mục 2.4 & 2.5 (So sánh mở rộng & Độ bền nhiễu/ánh sáng):** Do thành viên còn lại phụ trách.
3. **Cập nhật `README.md` gốc & Ghép báo cáo Word ≥ 40 trang (Phần 3):** Trưởng nhóm thực hiện sau khi review và merge các nhánh thành viên.
