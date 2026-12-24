# KỊCH BẢN TRÌNH BÀY & BẢO VỆ ĐỒ ÁN XỬ LÝ ẢNH SỐ
**Sinh viên thực hiện**: Lại Trọng Minh Trường (`21110934`)  
**Phần đảm nhận theo Barem 330 điểm**: **Mục `1.1` (20đ) • Mục `2.1` (20đ) • Mục `1.2` (20đ) • Mục `1.3` (30đ)** *(Tổng 90 điểm kỹ thuật — trong đó Mục 1.3 có trọng số cao nhất toàn phiếu!)*  
**Thời lượng thuyết trình dự kiến**: **7 – 9 phút** (kèm 2 phút demo tương tác trực tiếp các bước xử lý ảnh)

---

## 🎯 CHIẾN LƯỢC ĐI BÀI (LUỒNG TRÌNH BÀY LOGIC NHẤT)
Thay vì đọc rời rạc `1.1 → 1.2 → 1.3` rồi mới nhảy ngược sang `2.1`, anh nên đi theo **luồng tư duy kỹ sư Xử lý ảnh**:
> **Mục `1.1` (Bài toán & Đặc điểm ảnh + Sơ đồ Pipeline)** ➔ **Mục `2.1` (Bộ dữ liệu 3 Bệnh viện & Chia tập Cross-Domain)** ➔ **Mục `1.2` (Tiền xử lý & Chuẩn hóa miền — Trước/Sau)** ➔ **Mục `1.3` (Phân đoạn Nhân–Bào tương, Trích đặc trưng & Kiến trúc nhận dạng chính)** ➔ *Chuyển lời mượt sang Đức (`1.4, 2.2, 2.3`) và Luân (`1.5, 2.4, 2.5`).*

*(Khi nói tới mục nào, anh đọc rõ tên mục theo barem — ví dụ *"Thưa thầy, đây là nội dung Mục 2.1..."* — để giảng viên dễ tick điểm trực tiếp vào phiếu chấm!)*

---

## PHẦN 1 — MỤC 1.1: PHÂN TÍCH BÀI TOÁN, ĐẶC ĐIỂM ẢNH ĐẦU VÀO & PIPELINE TỔNG THỂ (20 điểm | ~1.5 phút)

### 1.1. Ý chính bắt buộc phải nói (đúng từng từ khóa barem)
- **Mục tiêu bài toán**: Phân loại tự động **4 dòng tế bào Bạch cầu trưởng thành** trên ảnh tiêu bản máu ngoại vi nhuộm **Giemsa / Wright**: `EOSINOPHIL` (ái toan), `LYMPHOCYTE` (lympho), `MONOCYTE` (mono), `NEUTROPHIL` (đa nhân trung tính).
- **4 đặc điểm cốt lõi của ảnh đầu vào** *(nhấn mạnh từng ý trong barem: nguồn ảnh, kích thước, kênh màu, điều kiện chụp)*:
  1. **Nguồn ảnh & Kích thước không đồng nhất**: Ảnh kính hiển vi số từ nhiều bệnh viện khác nhau có độ phân giải và độ phóng đại khác nhau (`PBC Barcelona: 360×363`, `Raabin-WBC: 575×575`, `Matek Munich AML-LMU: 400×400`, ảnh ngoài/chụp kính hiển vi có thể lên tới `674×606+`).
  2. **Kênh màu (`RGB` / `HSV` / `CIE-Lab`)**:
     - Trên `RGB`, cả độ sáng lẫn sắc độ bị trộn lẫn → rất nhạy cảm với đèn kính hiển vi.
     - Trên `HSV` & `CIE-Lab`, nhân bạch cầu luôn nổi bật ở **dải tím đậm (`Hue ∈ [95, 168]`, `Saturation` cao, kênh `b*` âm mạnh — xanh tím)**, tách biệt hẳn với hồng cầu màu hồng cam và nền huyết tương trắng sáng.
  3. **Điều kiện chụp & Nhiễu quang học (Domain Shift)**: Khác biệt độ sáng đèn, độ tương phản, nồng độ thuốc nhuộm (ngả vàng/xanh/nhạt màu), nhiễu cảm biến, tiểu cầu lân cận dễ nhầm với thùy nhân, và hiện tượng tối góc / viền đen tam giác ở ảnh xoay.
  4. **Yêu cầu sinh học khắt khe**: Phải giữ nguyên **tỉ lệ kích thước vật lý** giữa bạch cầu và hồng cầu (~7–8 µm) và **không được làm mờ các vi hạt bào tương 2–3 px** (đặc trưng quyết định Eosinophil / Neutrophil).
- **Sơ đồ Pipeline tổng thể**:
  > `Ảnh đầu vào (đa nguồn)` ➔ `Tiền xử lý & Chuẩn hóa miền (Scale 240px → Khử viền 2 ngưỡng trễ → Reinhard CIE-Lab → Khử nhiễu/CLAHE)` ➔ `Phân đoạn & Trích đặc trưng (Hybrid HSV+LAB → Otsu → Morphology/Watershed → Dual-Zone & ROI)` ➔ `Nhận dạng (Thang 4 bậc: Raw → Basic DIP → Adaptive CBAM → Hybrid CBAM + 418 đặc trưng Đức)` ➔ `Kết quả đầu ra (Nhãn + Xác suất 4 lớp + Grad-CAM)`.

### 1.2. Hình / Màn hình cần chiếu
- Hình: `outputs/figures/02_preprocessing/overall_pipeline_architecture.png`
- Hình: `outputs/figures/01_eda/crossdomain_domain_comparison.png` (cho thầy thấy ngay 3 bệnh viện khác màu & kích thước ra sao).

---

## PHẦN 2 — MỤC 2.1: XÂY DỰNG & KHẢO SÁT BỘ DỮ LIỆU (20 điểm | ~1.5 phút)

### 2.1. Ý chính bắt buộc phải nói
- **Lý do nâng cấp từ bộ Kaggle BCCD ban đầu sang 3 Bệnh viện chuẩn y khoa quốc tế**:
  - Bộ Kaggle `blood-cells` ban đầu tuy có 12,444 ảnh nhưng thực chất được nhân bản xoay ~35 lần từ chỉ **348 tế bào gốc** (dễ rò rỉ dữ liệu xoay và có nhiễu nhãn).
  - Nhóm đã nâng cấp lên **40,155 ảnh gốc thật (0% trùng lặp)** từ **3 bệnh viện / phòng lab độc lập tại 3 quốc gia**:
    1. **PBC Barcelona** (Tây Ban Nha — máy CellaVision DM96, `360×363`): **9,080 ảnh**.
    2. **Raabin-WBC** (Iran — kính hiển vi Olympus/Zeiss, `575×575`): **16,332 ảnh**.
    3. **Matek / Munich AML-LMU** (Bệnh viện ĐH LMU Munich, Đức — `400×400`, *Nature Machine Intelligence 2019*): **14,743 ảnh** (ánh xạ chuẩn huyết học: `EOS → EOSINOPHIL`, `LYT → LYMPHOCYTE`, `MON → MONOCYTE`, `NGS + NGB → NEUTROPHIL`; loại bỏ các tế bào non/blast ung thư).
- **Chiến lược phân chia Train / Validation / Test Chéo Bệnh viện (Cross-Domain — 0% Data Leakage)**:
  - **Train (85% của PBC + Raabin)**: **21,600 ảnh** (phân tầng đồng thời theo `source + label`).
  - **Validation (15% của PBC + Raabin)**: **3,812 ảnh**.
  - **Unseen External Test (100% Matek Munich AML-LMU)**: **14,743 ảnh** — mô hình **chưa từng nhìn thấy 1 ảnh nào** của Bệnh viện Munich khi huấn luyện!
  - **Thống kê phân bố lớp & xử lý mất cân bằng**: Nêu rõ sự chênh lệch tự nhiên (Neutrophil chiếm tỉ lệ cao nhất ~55%, Monocyte/Eosinophil ít hơn) → nhóm xử lý bằng **Class Weights nghịch đảo tần suất** trong hàm mất mát `CrossEntropyLoss` + đánh giá bằng **Macro-F1** thay vì chỉ nhìn Accuracy.

### 2.2. Hình / Màn hình cần chiếu
- Hình: `outputs/figures/01_eda/crossdomain_distribution.png`
- Bảng: `data/processed/crossdomain_summary.csv` (trên slide hoặc Tab 2 ứng dụng).

---

## PHẦN 3 — MỤC 1.2: CÀI ĐẶT TIỀN XỬ LÝ & TĂNG CƯỜNG ẢNH (20 điểm | ~2 phút)

### 3.1. Ý chính bắt buộc phải nói (có hình Trước/Sau + giải thích LÝ DO chọn từng kỹ thuật)
1. **Chuẩn hóa tỉ lệ không gian (`standardize_resolution`, cạnh ngắn `= 240 px`)**:
   - *Tại sao?* Dùng `INTER_AREA` khi thu nhỏ ảnh lớn (`575×575`, `400×400`, `674×606`) để tránh răng cưa (aliasing), `INTER_CUBIC` khi phóng to. Nhờ đó toàn bộ kernel hình thái học và ô cắt ROI có ý nghĩa vật lý đồng nhất trên mọi kích thước ảnh (chứng minh bằng lỗi "zoom cụt vào nhân" khi bỏ qua bước này trên ảnh `674×606`!).
2. **Tự động khử viền đen xoay (`auto_clean_borders` — 2 ngưỡng trễ Hysteresis)**:
   - *Tại sao?* Chỉ tác động lên vùng tối (`V_seed ≤ 55`, loang dải viền `V_fringe ≤ 135`) dính sát mép ngoài, lấp bằng màu huyết tương `Percentile_75`; có lá chắn bảo vệ nhân tím (`Hue ∈ [95, 168]`) và **bỏ qua 100% (0% chạm nhầm)** trên ảnh sạch PBC/Raabin.
3. **Chuẩn hóa màu thuốc nhuộm Reinhard (2001) trên không gian `CIE-Lab` (`strength = 0.85`)**:
   - *Tại sao?* Chuyển phân bố `(mean, std)` của kênh `L*, a*, b*` về bộ thống kê chuẩn tính từ 60 ảnh mẫu PBC Train (`reinhard_ref_stats_crossdomain.json`), chặn hệ số khuếch đại `scale_ratio ∈ [0.5, 2.0]` để không khuếch đại nhiễu. Đưa ảnh bệnh viện Munich/Iran/ảnh ngoài về cùng tông màu Giemsa chuẩn mà vẫn giữ độ tương phản hạt đỏ-cam của Eosinophil.
4. **Khử nhiễu & Cân bằng tương phản (`Bilateral Filter` vs `Gaussian`/`Median`, `CLAHE` trên kênh `L*` vs `Global HE`)**:
   - *Tại sao chọn `Bilateral (d=7, σ=50)` cho nhánh phân đoạn?* Khử nhiễu mịn nền nhưng **bảo toàn sắc nét biên thùy nhân** (khác `Gaussian` làm mờ biên).
   - *Tại sao chọn `CLAHE` trên riêng kênh `L*` (không chạy `Global HE` trên RGB)?* `Global HE` làm cháy sáng nền trắng và sai lệch sắc độ màu nhuộm; `CLAHE` giới hạn `clipLimit` trên kênh `L*` tăng tương phản cục bộ mà giữ nguyên màu gốc.
   - **Chi tiết ăn điểm chuyên sâu**: Trên nhánh ảnh màu đưa vào CNN, nhóm **KHÔNG dùng Bilateral** (chỉ `Light CLAHE 1.5`) để giữ nguyên các **vi hạt bào tương 2–3 px**!
5. **Biến đổi hình học & Data Augmentation chuẩn Y khoa**:
   - Xoay nhẹ (`±15°`), lật ngang/dọc (`p=0.5`), biến thiên độ sáng/tương phản nhẹ (`±10%`).
   - **Tuyệt đối không dùng Hue jitter mạnh** vì đổi sắc độ màu sẽ biến hạt đỏ-cam Eosinophil thành trung tính, phá hỏng ngữ nghĩa sinh học!

### 3.2. Hình / Demo trực tiếp cần chiếu
- Hình 300 DPI: `outputs/figures/02_preprocessing/crossdomain_adaptive_standardization.png` (so sánh 4 cột trên 3 bệnh viện PBC – Raabin – Matek).
- Hình đối chiếu bộ lọc & histogram (trong `docs/baocaochoTruong/`): `demo_bilateral_comparison.png`, `demo_lab_channels.png`, `demo_inter_area_vs_nearest.png`.
- **Demo trực tiếp 30 giây trên Streamlit (`http://localhost:8501`)**: Kéo thanh trượt `Reinhard` từ `0.0 → 0.85` và đổi `CLAHE clipLimit` để thầy thấy ảnh Mục 2 và chỉ số `Masked PSNR / SSIM / Entropy Gain` biến thiên thời gian thực!

---

## PHẦN 4 — MỤC 1.3: KỸ THUẬT PHÂN ĐOẠN & MÔ HÌNH NHẬN DẠNG CHÍNH (30 điểm — QUAN TRỌNG NHẤT! | ~2.5–3 phút)

### 4.1. Phân đoạn Nhân Bạch cầu (Nguyên lý & Tham số quan trọng)
Trình bày rõ chuỗi 5 bước trong `src/image_pipeline.py` & `src/adaptive_preprocessing.py`:
1. **Bản đồ nhân tím lai ghép (`Hybrid HSV + CIE-Lab`)**:
   - Công thức: `PurpleMap = (0.55 · S + 0.45 · BlueExcess) · I(95 ≤ H ≤ 168)` với `BlueExcess = clip(128 - b*, 0, 128) × 2`.
   - *Tại sao lai 2 không gian màu?* Kênh `S` (HSV) bắt tốt độ đậm màu, kênh `b*` (Lab) tách riêng sắc xanh-tím khỏi hồng cầu màu đỏ-cam (`b*` cao) → triệt tiêu hoàn toàn hồng cầu dính sát bạch cầu!
2. **Phân ngưỡng tự động Otsu có ngưỡng sàn (`T_min = 30`)**:
   - Tự tìm ngưỡng `T*` tối đa hóa phương sai giữa hai lớp (between-class variance); chặn sàn `30` để tránh ảnh trống không có bạch cầu bị đẩy nhiễu nền lên thành màu trắng (`demo_otsu_empty_exception.png`).
3. **Hình thái học (`Morphology: Opening 5×5 → Closing 7×7 / 11×11`)**:
   - `Opening` (Co → Giãn) xóa nhiễu đốm nhỏ & tiểu cầu rời; `Closing` (Giãn → Co) lấp lỗ thủng trong nhân.
4. **Tách thùy nhân bằng `Distance Transform + Watershed` & Lọc tiểu cầu**:
   - Tính bản đồ khoảng cách `L2` để tìm đỉnh tâm từng thùy nhân (`sure_fg ≥ 0.48 · max_dist`), đổ nước `Watershed` vẽ đường đê phân tách thùy dính (phân biệt Neutrophil 3–5 thùy vs Lymphocyte 1 nhân tròn).
   - Gom cụm thùy nhân trong bán kính `≤ 55 px` và diện tích `≥ 12%` thùy lớn nhất để loại tiểu cầu nhiễu.
5. **Cắt ROI Cố định Tỉ lệ (`Fixed-Scale Centered ROI 224×224` với `BORDER_REFLECT_101`)**:
   - *Tại sao không cắt sát bounding box nhân rồi resize?* Vì nếu cắt sát rồi kéo giãn, tế bào nhỏ (Lymphocyte) sẽ to bằng tế bào lớn (Monocyte), làm mất đặc trưng kích thước vật lý!

### 4.2. Mô hình Nhận dạng Chính & Thang đối sánh 4 Bậc (Deep Learning + Attention + Grad-CAM)
- **Kiến trúc chủ lực (`ResNet50 + CBAM Attention` & nâng cấp Bậc 4 `Hybrid ResNet50+CBAM + 418 đặc trưng Đức`)**:
  - Giải thích cơ chế **CBAM (Convolutional Block Attention Module)** gắn sau `layer4 (2048 kênh)`:
    - *Channel Attention (AvgPool + MaxPool → MLP)*: học xem "kênh đặc trưng nào quan trọng" (hạt đỏ, biên thùy nhân).
    - *Spatial Attention (Conv 7×7)*: học xem "vùng không gian nào quan trọng" → tập trung vào tế bào bạch cầu, phớt lờ hồng cầu xung quanh.
  - **Tham số huấn luyện quan trọng**: `AdamW (lr=2e-4, weight_decay=2e-4)`, `CosineAnnealingLR`, `Label Smoothing = 0.08` (chống overconfident khi sang bệnh viện lạ), `Class Weights`, chọn checkpoint theo `min(val_loss)` + **TTA (3× Flip)** khi suy luận.
  - **Giải thích mô hình bằng Grad-CAM** (hook trực tiếp vào tầng `model.cbam`): chứng minh mạng thực sự nhìn vào nhân đa thùy và hạt bào tương chứ không học vẹt nền ảnh!

### 4.3. Hình / Demo trực tiếp cần chiếu
- Hình: `demo_hsv_and_remove_rbc.png`, `demo_otsu_variance_curve.png` (trong `docs/baocaochoTruong/`).
- Demo trên Streamlit: Chọn 1 ảnh mẫu từ **Matek AML-LMU** → chỉ trực tiếp **Ô 6 (Bản đồ nhân tím)**, **Ô 7 (Mặt nạ Otsu)**, **Ô 8 (Phân đoạn Song vùng)**, **Ô 10 (Adaptive ROI 224×224)** và **Bản đồ nhiệt Grad-CAM** ở Mục 1!

---

## 🔥 BỘ CÂU HỎI VẤN ĐÁP HAY GẶP TỪ GIẢNG VIÊN & CÁCH TRẢ LỜI GỌN (1 CÂU CHỐT)

1. **Thầy hỏi**: *"Tại sao không chạy `CLAHE` trực tiếp trên 3 kênh R, G, B?"*
   - **Trả lời**: *"Dạ vì cân bằng từng kênh R, G, B độc lập sẽ phá vỡ tỉ lệ màu gốc (làm lệch Hue), khiến hạt đỏ-cam của Eosinophil bị sai màu; tách sang CIE-Lab và chỉ chạy CLAHE trên kênh độ sáng `L*` giúp tăng tương phản mà bảo toàn 100% sắc độ thuốc nhuộm `a*, b*` ạ."*
2. **Thầy hỏi**: *"Tại sao nhánh phân đoạn dùng `Bilateral Filter` nhưng nhánh ảnh màu vào CNN lại không dùng?"*
   - **Trả lời**: *"Dạ `Bilateral` làm mịn nền để Otsu và Watershed không bị nhiễu hạt, nhưng nếu đưa ảnh đã qua Bilateral vào CNN thì các vi hạt bào tương kích thước chỉ 2–3 pixel sẽ bị làm mịn mất; tách 2 nhánh giúp vừa tách mask sạch vừa giữ trọn vi hạt cho CNN ạ."*
3. **Thầy hỏi**: *"Tại sao dùng `Fixed-Scale Centered ROI` thay vì cắt sát contour rồi resize về 224×224?"*
   - **Trả lời**: *"Dạ vì kích thước tế bào so với hồng cầu xung quanh là tiêu chí chẩn đoán huyết học cốt lõi (Monocyte to gấp đôi Lymphocyte); cắt khung cố định tỉ lệ bảo toàn nguyên kích thước tương đối đó ạ."*
4. **Thầy hỏi**: *"Tại sao phải test chéo trên Matek Munich AML-LMU thay vì chỉ test trên cùng tập Train?"*
   - **Trả lời**: *"Dạ test trên cùng nguồn dễ bị 'đụng trần 99%' do mạng nhớ tông màu bệnh viện; kiểm thử chéo trên bệnh viện chưa từng thấy (Matek, Đức) giúp chứng minh thực chất vai trò của chuẩn hóa kích thước, Reinhard CIE-Lab và 418 đặc trưng bất biến miền ạ."*
5. **Thầy hỏi**: *"Vì sao lại bỏ BCCD?"*
   - **Trả lời**: *"Dạ bộ Kaggle BCCD tuy có 12,444 ảnh nhưng thực chất chỉ nhân bản xoay từ 348 tế bào gốc và có một số ảnh bị nhiễu nhãn; thay bằng Matek AML-LMU (14,743 ảnh gốc chuẩn *Nature Machine Intelligence*) giúp đánh giá khách quan và khoa học hơn rất nhiều ạ."*

---

## 🤝 CÂU CHUYỂN TIẾP MƯỢT SANG ĐỨC & LUÂN
> *"Trên đây là toàn bộ phần phân tích bài toán, dữ liệu 3 bệnh viện (`1.1`, `2.1`), tiền xử lý chuẩn hóa miền (`1.2`) và phân đoạn + mô hình nhận dạng chính (`1.3`) của em. Tiếp theo, bạn **Đức** sẽ trình bày phần cải tiến chuyên sâu Mục `1.4` (Phân đoạn Song vùng & 418 đặc trưng Huyết học tích hợp vào mô hình Hybrid Bậc 4) cùng các kết quả thực nghiệm định lượng và phân tích lỗi (`2.2`, `2.3`); sau đó bạn **Luân** sẽ trình bày phần đối sánh Baseline, độ bền vững Stress-Test (`2.4`, `2.5`) và demo ứng dụng tổng thể (`1.5`)."*
