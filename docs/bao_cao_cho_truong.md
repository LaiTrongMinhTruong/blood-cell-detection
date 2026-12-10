# CẨM NANG ÔN TẬP & BẢO VỆ ĐỒ ÁN CHUYÊN SÂU (DÀNH RIÊNG CHO TRƯỜNG)

- **Sinh viên phụ trách**: Lại Trọng Minh Trường – MSSV: `21110934`
- **Phạm vi đảm nhận theo Barem 330 điểm**: Mục **1.1 (20đ)**, **1.2 (20đ)**, **1.3 (30đ)**, **2.1 (20đ)** — tổng **90 điểm cốt lõi** + phần Báo cáo tương ứng.
- **Mục tiêu**: Nắm chắc bản chất thuật toán, từng hàm code, ý nghĩa tham số, các lưu ý quan trọng và ngoại lệ (edge cases) để tự tin trả lời mọi câu hỏi khi bảo vệ.

---

## PHẦN 1 (MỤC 1.1 – 20 ĐIỂM): PHÂN TÍCH BÀI TOÁN, ĐẶC ĐIỂM ẢNH ĐẦU VÀO & SƠ ĐỒ PIPELINE TỔNG THỂ

### 1.1. Phân tích bài toán & Đặc điểm ảnh đầu vào

Ảnh đầu vào là ảnh chụp phết máu ngoại vi dưới kính hiển vi quang học được nhuộm bằng thuốc nhuộm **Giemsa** hoặc **Wright**:

1. **Đặc điểm sinh học – màu sắc**:

   - **Huyết tương (Nền)**: Màu trắng đục hoặc xám/hồng rất nhạt.
   - **Hồng cầu (**`RBC`**)**: Chiếm tỉ lệ áp đảo (\~85% số đối tượng), hình đĩa lõm 2 mặt, không có nhân, màu hồng cam nhạt. Kích thước khá đồng đều (\~7–8 µm) nên thường được dùng làm "thước đo" kích thước tương đối cho bạch cầu.
   - **Tiểu cầu (**`Platelets`**)**: Kích thước rất nhỏ (\~2–3 µm), dễ bị nhầm với cặn thuốc nhuộm hoặc hạt nhiễu.
   - **Bạch cầu (**`WBC`**)**: Kích thước lớn, có **nhân tế bào** bắt thuốc nhuộm rất mạnh nên có màu **tím đậm hoặc xanh tím**. Chia 4 dòng chính trong bài toán Classification:
     - *Lymphocyte*: Nhân tròn đặc, chiếm gần hết tế bào, kích thước nhỏ.
     - *Monocyte*: Kích thước lớn nhất, nhân hình hạt đậu/bầu dục lớn, không chia thùy.
     - *Neutrophil*: Nhân chia 3–5 thùy nối nhau bằng sợi mảnh.
     - *Eosinophil*: Nhân thường chia 2 thùy, bào tương chứa dày đặc hạt thô màu đỏ-cam.

2. **Đặc điểm kỹ thuật ảnh đầu vào trong 2 bộ dữ liệu**:

   - **Module 1 (Classification – Kaggle** `blood-cells`**)**: `12,444` ảnh, kích thước đồng nhất `320 × 240` pixels, 3 kênh màu RGB (OpenCV đọc thành **BGR**), định dạng `.jpeg`.
   - **Module 2 (Detection – GitHub** `BCCD_Dataset`**)**: `364` ảnh, kích thước `640 × 480` pixels, 3 kênh màu RGB, định dạng `.jpg`, kèm nhãn tọa độ Pascal VOC (`.xml`).

3. **Các thách thức / điều kiện chụp gây khó khăn**:

   - **Chiếu sáng không đồng đều (Vignetting)**: Tâm kính hiển vi thường sáng hơn 4 góc, độ đậm thuốc nhuộm giữa các tiêu bản khác nhau $\rightarrow$ không thể phân ngưỡng cố định trên không gian RGB.
   - **4 góc tam giác đen xoay (Black Rotation Borders)**: Do tập ảnh Kaggle đã qua bước xoay nhẹ sẵn để tăng cường dữ liệu, 4 góc ảnh có mảng đen tuyền `(0, 0, 0)`. Nếu không xử lý sẽ kéo lệch biểu đồ Histogram và tạo viền giả khi phân đoạn.
   - **Tế bào dính/chồng lấp (Touching/Overlapping Cells)** & **Mất cân bằng lớp sinh lý** (`RBC` 85% vs `WBC` 7.6% vs `Platelets` 7.4%).

### 1.2. Sơ đồ Pipeline tổng thể hệ thống (2 Module – Dual-Mode)

Ảnh sơ đồ 300 DPI dùng để chèn trực tiếp vào Báo cáo Word/LaTeX nằm tại: `outputs/figures/02_preprocessing/overall_pipeline_architecture.png` (tạo từ `src/draw_pipeline.py`).

```mermaid
flowchart LR
    IN["1. Ảnh đầu vào<br/>Kính hiển vi (RGB)<br/>Mod1: 320x240 | Mod2: 640x480"]

    subgraph M1 ["MODULE 1: PHÂN LOẠI 4 DÒNG BẠCH CẦU (Classification)"]
        direction LR
        P1["2. Tiền xử lý (1.2)<br/>Bilateral Filter<br/>LAB -> CLAHE kênh L<br/>Data Augmentation"]
        S1["3. Phân đoạn & Đặc trưng (1.3)<br/>Hybrid HSV+LAB Purple Mask<br/>Otsu -> Open/Close -> Watershed<br/>Contours, ROI, Shape/GLCM/HOG"]
        C1["4. Nhận dạng (1.3)<br/>MobileNetV2 / ResNet50<br/>(Transfer Learning)"]
        O1["5. Đầu ra WBC<br/>Eosinophil / Lymphocyte<br/>Monocyte / Neutrophil<br/>+ Xác suất (%)"]
        P1 --> S1 --> C1 --> O1
    end

    subgraph M2 ["MODULE 2: PHÁT HIỆN & ĐẾM RBC / WBC / PLATELETS (Detection)"]
        direction LR
        P2["2. Chuẩn hóa (2.1)<br/>Pascal VOC (.xml) -> YOLO (.txt)<br/>Train/Val/Test (70/15/15)<br/>Letterbox 640x640"]
        A2["3. Tăng cường (1.2)<br/>Mosaic, Flip, Rotate ±15°<br/>Giữ màu (hsv_h=0.015)"]
        D2["4. Phát hiện (1.3)<br/>YOLOv8s (Pre-trained COCO)<br/>mAP@0.5 = 94.46%"]
        O2["5. Đầu ra Đếm<br/>Bounding Boxes +<br/>Đếm RBC, WBC, Platelets"]
        P2 --> A2 --> D2 --> O2
    end

    IN --> P1
    IN --> P2
```

---

## PHẦN 2 (MỤC 2.1 – 20 ĐIỂM): XÂY DỰNG & KHẢO SÁT BỘ DỮ LIỆU (`src/download_data.py`, `src/eda.py`)

### 2.1. Nguồn dữ liệu & Xác thực cấu trúc nhãn

Dự án sử dụng **2 nguồn dữ liệu có cùng nguồn gốc BCCD**:

1. **Nguồn 1 – Kaggle** `paultimothymooney/blood-cells` **(thư mục** `dataset2-master/`**)**:
   - Gồm `12,444` ảnh 4 dòng Bạch cầu. Nhãn được đặt trực tiếp theo tên thư mục (`EOSINOPHIL`, `LYMPHOCYTE`, `MONOCYTE`, `NEUTROPHIL`).
   - **Lưu ý phân biệt rõ 2 thư mục con trong gói Kaggle này**:
     - Trong `dataset2-master/` (Module 1 – phân loại 4 dòng bạch cầu): **KHÔNG có gán nhãn** `RBC`, chỉ có 4 thư mục bạch cầu.
     - Trong `dataset-master/Annotations/*.xml` (thư mục phụ đi kèm cùng gói Kaggle): Khi kiểm tra trực tiếp bằng lệnh `grep` trên file thật, thư mục này chỉ có đúng `3,854` **thẻ** `<name>RBC</name>`, còn `WBC = 0` và `Platelets = 0` (bị thiếu nhãn!).
2. **Nguồn 2 – GitHub** `Shenggan/BCCD_Dataset` **(chính chủ)**:
   - Vì thư mục phụ trên Kaggle bị thiếu nhãn `WBC` và `Platelets`, nhóm lấy bản gốc chính chủ từ GitHub gồm `364` **ảnh** có đầy đủ `4,886` **Bounding Boxes** cho cả 3 lớp: `RBC` (4,153), `WBC` (372), `Platelets` (361).

### 2.2. Lý do chọn tỉ lệ chia tập Train / Validation / Test

- **Module 1 (Classification –** `12,444` **ảnh)**:
  - Bộ gốc Kaggle đã cố định sẵn **20% (**`2,487` **ảnh)** làm tập `TEST` độc lập (tách từ tiêu bản bệnh nhân riêng biệt). Ta **giữ nguyên** tập `TEST` này để tránh Data Leakage và so sánh được với các nghiên cứu khác.
  - Từ tập `TRAIN` gốc (`9,957` ảnh), ta tách **85% Train (**`8,463` **ảnh)** và **15% Validation (**`1,494` **ảnh)** $\rightarrow$ tính trên toàn bộ bộ dữ liệu là `68% Train – 12% Val – 20% Test`.
  - *Cơ sở khoa học*: Với quy mô \~10,000 ảnh, tập Validation \~1,500 ảnh (\~375 ảnh/lớp) là đủ lớn để đường cong `Val Loss / Val Acc` ổn định (không bị dao động nhiễu), trong khi vẫn dành phần lớn dữ liệu (`85%`) cho mô hình học đặc trưng.
- **Module 2 (Detection –** `364` **ảnh /** `4,886` **boxes)**:
  - Chia tỉ lệ chuẩn `70% Train (254) – 15% Val (55) – 15% Test (55)`. Nhờ mỗi ảnh chứa \~13–15 tế bào, mỗi tập Val và Test vẫn có khoảng `750` khung tế bào (`~630 RBC, ~55 WBC, ~65 Platelets`), đảm bảo độ tin cậy khi tính `mAP@0.5`.

### 2.3. Chi tiết các hàm quan trọng trong `src/eda.py`

#### 1. `train_test_split(df, test_size=0.15, stratify=df["label"], random_state=42)`

- **Tác dụng**: Chia tập Train gốc thành Train và Validation.
- **Tham số quan trọng**:
  - `stratify=df["label"]`: Chia phân tầng — giữ nguyên tỉ lệ 4 lớp (\~25% mỗi lớp) ở cả Train và Val.
  - `random_state=42`: Cố định hạt giống ngẫu nhiên để tái lập thí nghiệm giống hệt nhau giữa máy Local và Google Colab.
- **Ngoại lệ cần tránh**: Không bao giờ gộp `TEST` gốc vào `TRAIN` rồi mới chia lại (gây rò rỉ dữ liệu – *Data Leakage*).

#### 2. `parse_voc_xml(xml_path)` & Chuyển đổi Pascal VOC sang YOLO

- **Tác dụng**: Đọc tọa độ pixel `(xmin, ymin, xmax, ymax)` từ file `.xml` và chuẩn hóa về định dạng YOLO `(class_id, x_center, y_center, box_width, box_height)` thuộc `[0, 1]`.
- **Công thức chuyển đổi**:

$$
x_c = \frac{x_{\min} + x_{\max}}{2 \cdot W}, \quad y_c = \frac{y_{\min} + y_{\max}}{2 \cdot H}, \quad b_w = \frac{x_{\max} - x_{\min}}{W}, \quad b_h = \frac{y_{\max} - y_{\min}}{H}
$$

- **Các ngoại lệ đã xử lý trong code**:
  1. Tọa độ vượt ngoài khung ảnh (vd `xmin < 0` hoặc `xmax > W`): dùng `max(0, min(w, ...))` để kẹp lại trong `[0, W]`.
  2. Box suy biến (`xmax <= xmin` hoặc `ymax <= ymin`): bỏ qua để tránh lỗi diện tích bằng 0.
  3. Ảnh thiếu file XML hoặc XML rỗng không có object: kiểm tra `if not img_path.exists()` và `if not boxes:` để tránh crash.

---

## PHẦN 3 (MỤC 1.2 – 20 ĐIỂM): TIỀN XỬ LÝ & TĂNG CƯỜNG ẢNH (`src/preprocessing.py`)

### 3.1. Nhóm hàm Khử nhiễu (`denoise_image`) & Hiểu sâu Bilateral Filter

1. `cv2.GaussianBlur(img, (5, 5), 0)`: Tích chập với nhân Gaussian 2D (`sigmaX=0` để OpenCV tự tính $\sigma$). Nhược điểm: làm mờ đồng đều cả đường biên nhân và hạt bào tương.
2. `cv2.medianBlur(img, 5)`: Thay pixel tâm bằng trung vị cửa sổ `5×5`. Khử nhiễu muối tiêu tốt nhưng dễ làm bệt hạt mịn.
3. `cv2.bilateralFilter(img, d=7, sigmaColor=50, sigmaSpace=50)` **(Được chọn!)**:
   - **Nguyên lý**: Bộ lọc phi tuyến bảo toàn biên (*Edge-Preserving*), tính trọng số kết hợp giữa khoảng cách vị trí (`sigmaSpace`) và độ chênh lệch màu sắc (`sigmaColor`):

$$
W(p, q) = \exp\left(-\frac{\|p - q\|^2}{2\sigma_S^2}\right) \times \exp\left(-\frac{\|I(p) - I(q)\|^2}{2\sigma_C^2}\right)
$$

- Nếu 2 pixel nằm sát nhau trên vùng nền phẳng (màu giống nhau): cả 2 thừa số đều lớn $\rightarrow$ làm mịn sạch nhiễu.
- Nếu 2 pixel nằm 2 bên đường biên nhân (tím đậm vs trắng $\rightarrow$ $|I(p)-I(q)|$ lớn): thừa số màu tụt về `0` $\rightarrow$ **không trộn màu qua biên**, giữ viền nhân sắc nét!
- **Tham số**: `d=7` (đường kính vùng lân cận), `sigmaColor=50` (độ rộng lọc theo màu), `sigmaSpace=50` (độ rộng lọc theo vị trí).
- **Ngoại lệ**: Chậm hơn Gaussian \~3–5 lần; nếu đặt `d` và `sigmaColor` quá lớn (vd `d=15, sigmaColor=120`) sẽ làm bệt mất hạt bào tương.
- **Tại sao không dùng lọc thông thấp/cao trên Miền tần số (FFT)?**
  1. *Về tốc độ*: Lọc tần số ($O(N \log N)$) chỉ nhanh hơn miền không gian ($O(N \cdot k^2)$) khi kích thước kernel rất lớn ($k \ge 31\times 31$). Trên ảnh nhỏ `320×240` với kernel `5×5`/`7×7`, lọc miền không gian nhanh hơn FFT 3–5 lần.
  2. *Về chất lượng*: Ảnh kính hiển vi tế bào máu không bị **nhiễu tuần hoàn (Periodic Noise)** cần Notch Filter; trong khi lọc thông thấp (LPF) trên miền tần số là lọc tuyến tính nên làm mờ đồng đều cả viền nhân và hạt bào tương (Ideal LPF còn gây gợn sóng *Ringing*), kém hơn hẳn `Bilateral Filter` bảo toàn biên và `CLAHE` trên kênh `L`.

![Minh họa Bilateral Filter vs Gaussian Blur](baocaochoTruong/demo_bilateral_comparison.png)Chạy chương trình tương tác có thanh trượt để tự chỉnh `d`, `sigmaColor`, `sigmaSpace`:

```bash
.venv/bin/python docs/baocaochoTruong/demo_bilateral_filter.py
```

### 3.2. Cân bằng tương phản cục bộ (`apply_clahe_lab`) & Tách 3 kênh L, a, b

![Tách riêng 3 kênh L, a, b trong không gian màu CIE-Lab](baocaochoTruong/demo_lab_channels.png)```python
lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
l_ch, a_ch, b_ch = cv2.split(lab)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
l_enhanced = clahe.apply(l_ch)
out = cv2.cvtColor(cv2.merge((l_enhanced, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
```

- **Tại sao chuyển sang** `CIE-Lab` **và CHỈ chạy CLAHE trên kênh** `L`**?**
  - Không gian `LAB` tách riêng **Độ sáng (**`L`**)** khỏi **Màu sắc (**`a`**,** `b`**)**, giúp tăng tương phản mà giữ nguyên 100% màu sắc thuốc nhuộm Giemsa.
- **Tại sao chọn** `CLAHE` **thay vì** `Global HE` **(**`cv2.equalizeHist`**)?**
  - Global HE kéo giãn toàn cục quá gắt làm tối đen nhân bạch cầu và nổ nhiễu nền. CLAHE chia ảnh thành lưới ô nhỏ (thích ứng cục bộ) và cắt trần cột histogram cao để khống chế nhiễu.
- **2 tham số quan trọng**:
  - `clipLimit=2.0`: Ngưỡng cắt trần độ tương phản (nếu đặt quá cao như `20.0` sẽ khuếch đại nhiễu vùng nền).
  - `tileGridSize=(8, 8)`: **Số lượng ô lưới** (8 cột × 8 hàng = 64 ô), không phải kích thước pixel của 1 ô.
- **Ngoại lệ khi vẽ Histogram**: Phải lọc `l_ch[l_ch > 10]` để loại bỏ cột `0` khổng lồ do 4 góc tam giác đen xoay gây ra.

### 3.3. Chuẩn hóa & Tăng cường dữ liệu (`resize_and_normalize`, `augment_blood_cell_samples`)

- `cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)`:
  - Khi thu nhỏ ảnh, `INTER_NEAREST` chỉ lấy 1 pixel gần nhất gây răng cưa bậc thang (*aliasing*), còn `INTER_AREA` tính trung bình diện tích toàn bộ nhóm pixel gốc nên viền tế bào tròn mượt và giữ chi tiết hạt tốt hơn hẳn.

![So sánh INTER_NEAREST bị răng cưa và INTER_AREA mượt mà](baocaochoTruong/demo_inter_area_vs_nearest.png)- **Chuẩn hóa ImageNet (**`(img/255.0 - mean) / std`**)**: Đưa pixel về đúng phân bố `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]` của mạng pre-trained ImageNet.
- `cv2.warpAffine(..., borderMode=cv2.BORDER_REFLECT_101)`: Lấp các góc trống sinh ra khi xoay ảnh bằng pixel phản chiếu tự nhiên thay vì để mảng đen tuyền.
- **Nguyên tắc Data Augmentation Y khoa**:
  - **NÊN dùng** phép biến đổi **góc nhìn** (Lật ngang/dọc, Xoay, Zoom nhẹ, Sáng nhẹ) vì tế bào có dạng gần hình cầu.
  - **TRÁNH dùng** biến đổi **tính chất màu** (`Hue Shift` mạnh) vì sẽ làm sai lệch màu thuốc nhuộm đặc trưng.

---

## PHẦN 4 (MỤC 1.3 – 30 ĐIỂM): KỸ THUẬT XỬ LÝ ẢNH & MÔ HÌNH NHẬN DẠNG CHÍNH

### 4A. Phân đoạn nhân bạch cầu & Trích xuất đặc trưng (`src/image_pipeline.py`)

#### 1. Bản đồ Nhân tím lai ghép (`Hybrid HSV + LAB Purple-Nucleus Mask`)

- **Vấn đề khi chỉ dùng kênh** `S` **(HSV)**: Một số hồng cầu màu đỏ-cam đậm cũng có `S` cao và mép 4 góc đen xoay tạo viền giả $\rightarrow$ lọt vào kết quả Otsu.
- **Giải pháp 3 lớp bảo vệ**:
  1. **Xóa 4 góc tam giác đen**: `valid_region = cv2.erode((v_ch > 35), kernel(11,11))` ăn lùi \~5px vào trong.
  2. **Loại bỏ Hồng cầu bằng kênh** `b` **(LAB) &** `H` **(HSV)**:
     - Kênh `b` trong `LAB` đi từ Xanh dương (`< 128`) đến Vàng (`> 128`). Hồng cầu nghiêng đỏ/vàng (`b > 128`) nên `blue_excess = np.clip(128.0 - b_ch, 0, 128) * 2.0` **triệt tiêu Hồng cầu về 0**.
     - Kênh `H` trong OpenCV chạy từ `0` đến `179` (bước nhảy $2^\circ$). Nhân tím/xanh nằm gọn trong dải `95 <= H <= 168`.
  3. **Tổng hợp**: `purple_map = (0.55 * S + 0.45 * blue_excess) * purple_hue_mask`, làm mượt nhẹ `GaussianBlur(5,5)` trước khi Otsu.

![Tách kênh HSV và cơ chế xóa Hồng cầu bằng Hybrid HSV + LAB](baocaochoTruong/demo_hsv_and_remove_rbc.png)#### 2. Phân ngưỡng tự động Otsu (`cv2.threshold(..., cv2.THRESH_BINARY + cv2.THRESH_OTSU)`)

- **Nguyên lý toán học**: Quét mọi ngưỡng $T \in [0, 255]$ và chọn $T^*$ làm cực đại **Phương sai giữa 2 lớp**:

$$
\sigma_B^2(T) = \omega_0(T)\,\omega_1(T)\,\big(\mu_0(T) - \mu_1(T)\big)^2
$$

![Đường cong phương sai Otsu tìm đỉnh T* tối ưu](baocaochoTruong/demo_otsu_variance_curve.png)Chạy chương trình tương tác quan sát Otsu trên 4 dòng bạch cầu thật (kéo thanh trượt `Manual T` so với `T*` của Otsu):

```bash
.venv/bin/python docs/baocaochoTruong/demo_otsu_interactive.py
```

- **Giải thích ngoại lệ** `if otsu_val < 30`:
  - Otsu **luôn bị ép chia ảnh thành 2 nhóm (đen và trắng)** kể cả khi ảnh trống trơn không có bạch cầu!
  - Nếu ảnh trống chỉ có nền nhiễu li ti mang giá trị `0..13`, Otsu sẽ chọn đại ngưỡng ở giữa (vd `T* = 6`), biến toàn bộ nhiễu `7..13` thành **màu trắng (255)** làm nửa bức ảnh nổ đầy đốm trắng báo ảo!
  - Câu lệnh bảo vệ `if otsu_val < 30: dùng ngưỡng 30` ép mọi nhiễu nền nhỏ (`< 30`) về `0` (đen sạch), triệt tiêu 100% báo động ảo.

![Minh họa Ngoại lệ Otsu trên ảnh nền trống](baocaochoTruong/demo_otsu_empty_exception.png)#### 3. Xử lý hình thái học (`Opening` $\rightarrow$ `Closing`)

- Dùng kernel hình Elip `cv2.getStructuringElement(cv2.MORPH_ELLIPSE, ...)` vì tế bào có hình tròn/bầu dục.
- **Thứ tự bắt buộc**:
  1. `MORPH_OPEN` **(Co $\rightarrow$ Giãn, kernel** `5×5`**)**: Xóa sạch bụi trắng ngoài nền mà vẫn bảo toàn kích thước nhân. *(Lỗ đen bên trong nhân không bị lấp vì bước Co nới rộng lỗ đen trước, bước Giãn mới thu về kích thước cũ).*
  2. `MORPH_CLOSE` **(Giãn $\rightarrow$ Co, kernel** `11×11`**,** `iterations=2`**)**: Vá kín các lỗ đen rỗ bên trong nhân. *(Phải chạy SAU Opening để tránh 2 hạt bụi gần nhau bị dính chùm lại).*
- **Ngoại lệ**: Kernel Opening quá to (lớn hơn tế bào nhỏ) sẽ xóa mất luôn tế bào thật.

#### 4. Giải thuật Watershed tách tế bào dính nhau (`distanceTransform` + `watershed`)

- **4 bước thực thi**:
  1. `dist = cv2.distanceTransform(mask_clean, cv2.DIST_L2, 5)`: Tính khoảng cách Euclid ra viền đen $\rightarrow$ tâm tế bào sáng nhất, chỗ thắt eo tối hơn.
  2. `sure_fg`: Lấy ngưỡng `0.45 * dist.max()` (hoặc `0.65` tùy mức dính) để cắt đứt eo thắt tạo các hạt giống tách rời. *(Kiểm tra* `if dist.max() > 0:` *tránh lỗi ảnh đen hoàn toàn).*
  3. `unknown = cv2.subtract(sure_bg, sure_fg)`: Vùng ranh giới chưa xác định.
  4. **Quy ước nhãn bắt buộc của** `cv2.watershed(img_bgr, markers)`:
     - `0`: Vùng `Unknown` (để Watershed tự bơm nước quyết định).
     - `1`: Nền (`Background`).
     - `2, 3, 4...`: Các hạt giống tế bào riêng lẻ.
     - `-1`: Đường ranh giới ("con đê") do Watershed tự vẽ ra.
- **Ngoại lệ**: Ngưỡng `sure_fg` quá thấp $\rightarrow$ không tách được tế bào dính (*under-segmentation*); quá cao $\rightarrow$ mất hạt giống của tế bào nhỏ.

Chạy chương trình tương tác chỉnh thanh trượt `Mode (Số 8 / Ảnh thật)`, `FG_Ratio %`, `Open_K`, `Close_K`:

```bash
.venv/bin/python docs/baocaochoTruong/demo_watershed_interactive.py
```

#### 5. Contours, Cắt ROI & 346 Đặc trưng cổ điển (`extract_roi_and_contours`, `extract_classical_features`)

- `cv2.findContours(mask_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)`: Chỉ lấy viền ngoài cùng và nén điểm thẳng hàng.
- **Lọc nhiễu & Ngoại lệ Neutrophil đa thùy**:
  - Loại bỏ contour rác có diện tích `< 180`.
  - Vì nhân *Neutrophil* chia 3–5 thùy dễ bị tách thành vài mảnh rời trên ảnh nhị phân, code tự động **gom tất cả các thùy trong bán kính** `<= 75 px` quanh thùy lớn nhất rồi mở rộng `pad_ratio = 0.45` để bao trọn cả bào tương.
  - **Fallback (**`else:`**)**: Nếu ảnh quá mờ không tìm thấy contour nào đạt chuẩn, cắt vùng vuông ở giữa ảnh để tránh crash.
- **346 Đặc trưng cổ điển dùng cho việc gì?**
  - **Đúng là dùng cho Mô hình Baseline (Học máy cổ điển: SVM / Random Forest – mục 2.4)**! Các mô hình ML cổ điển không nhận được ảnh 2D mà chỉ nhận **1 hàng số (vector đặc trưng)** cho mỗi ảnh:
    1. **5 con số Hình dáng (**`Shape`**)**: Diện tích, Chu vi, Độ tròn (`Circularity = 4π·Area / Perimeter²`), Độ đặc (`Solidity = Area / ConvexHullArea`), Số thùy nhân. *(Cộng* `+ 1e-6` *ở mẫu số tránh lỗi chia cho 0).*
    2. **12 con số Màu sắc (**`Color Stats`**)**: `Mean` và `Std` của 3 kênh HSV và 3 kênh LAB trên vùng tế bào `64×64` (bắt sắc đỏ-cam của hạt Eosinophil).
    3. **5 con số Vân bề mặt (**`GLCM Texture`**)**: `Contrast, Dissimilarity, Homogeneity, Energy, Correlation` (lượng tử hóa về 32 mức xám `roi_gray // 8` để tính nhanh) $\rightarrow$ phân biệt bào tương nhiều hạt thô vs trơn mịn.
    4. **324 con số Hướng đường biên (**`HOG`**)**: Chia ảnh `64×64` thành các ô `16×16`, đếm hướng cạnh (9 hướng) $\rightarrow$ mã hóa hình dáng tổng thể tế bào.
  - *Lưu ý*: Với **Deep Learning (ResNet50 / MobileNetV2)**, ta đưa thẳng **ảnh màu 2D** vào để mạng CNN tự học đặc trưng, không dùng 346 con số này.

---

### 4B. Mô hình Deep Learning chính (Colab Notebooks)

*Ghi chú đồng bộ nhóm: Các số liệu độ chính xác dưới đây là kết quả thực nghiệm tham khảo ban đầu từ 2 notebook. Khi thành viên phụ trách Mục 2.2 tổ chức train & đánh giá chính thức, nhóm sẽ cập nhật lại bảng số liệu cuối cùng cho thống nhất toàn báo cáo.*

#### 1. Module 1 – Phân loại 4 dòng Bạch cầu (`notebooks/train_wbc_classifier_colab.ipynb`)

- **Kiến trúc (Transfer Learning từ ImageNet)**:
  - **MobileNetV2**: Dùng *Depthwise Separable Convolution* $\rightarrow$ rất nhẹ (\~9 MB), chạy nhanh.
  - **ResNet50**: Dùng kết nối tắt (*Residual / Skip Connections*: $y = F(x) + x$) chống triệt tiêu đạo hàm (*Vanishing Gradient*) ở mạng sâu 50 lớp.
- **Lớp phân loại cuối**: Thay lớp `fc` (1000 lớp) bằng `nn.Sequential(nn.Dropout(0.35), nn.Linear(in_features, 4))`.
- **Siêu tham số & Kỹ thuật quan trọng**:
  - `CrossEntropyLoss(label_smoothing=0.05)`: Làm mềm nhãn giúp chống học vẹt trên ảnh y tế.
  - `AdamW(lr=2e-4, weight_decay=1e-4)`: Tối ưu hóa tách riêng chuẩn hóa trọng số $L_2$.
  - `CosineAnnealingLR(T_max=epochs)`: Giảm tốc độ học mượt theo đường cong Cosine.
  - `GradScaler + autocast`: Huấn luyện Mixed Precision FP16/FP32 giúp tăng tốc trên GPU.
- **Kết quả tham khảo ban đầu trên tập Test (**`2,487` **ảnh)**: `MobileNetV2 (Raw)` \~88.50%, `MobileNetV2 (CLAHE+ROI)` \~87.98%, `ResNet50 (CLAHE+ROI)` \~88.46% (riêng `Lymphocyte` đạt 100%).
- **Ngoại lệ khoa học & Phân tích chuyên sâu về Ảnh đầu vào cho CNN (Cực hay bị hỏi khi bảo vệ!)**:
  1. **Tại sao `Val Acc = 100%` còn `Test Acc ~ 88.5%`?** Vì tập `TRAIN` gốc Kaggle được xoay nhân bản từ \~300 ảnh gốc nên khi tách Val ngẫu nhiên, các góc xoay của cùng 1 tế bào rơi vào cả Train và Val; còn tập `TEST` là tiêu bản hoàn toàn độc lập.
  2. **Tại sao KHÔNG đưa ảnh nhị phân (trắng-đen) vào CNN để học?** Vì ảnh nhị phân chỉ giữ hình dáng ngoài của nhân, **xóa sạch 100% màu sắc hạt bào tương** (hạt đỏ-cam của *Eosinophil* biến mất khiến *Eosinophil* và *Neutrophil* trông giống hệt nhau) và mất vân chất nhiễm sắc $\rightarrow$ độ chính xác sẽ tụt thê thảm xuống ~65–72%. Ảnh nhị phân chỉ dùng làm mặt nạ (Mask) định vị và đo đặc trưng hình học cho Baseline.
  3. **Tại sao `Bilateral Filter` tốt cho Classical CV (tách nhân) nhưng KHÔNG nên chạy trực tiếp lên ảnh màu đưa vào CNN?** Vì ảnh Kaggle kích thước nhỏ (`320×240`), các hạt bào tương đặc hiệu chỉ cỡ `2–3 pixels`; chạy Bilateral lên ảnh đầu vào CNN sẽ làm trơn mịn mất các vi hạt này. Do đó ta tách 2 nhánh: dùng Bilateral để tìm tâm nhân chính xác, nhưng lấy ảnh màu đưa vào CNN trực tiếp từ ảnh gốc + **Light CLAHE (`clipLimit=1.5`)** cắt khung **`224×224`** khớp 1:1 đầu vào CNN.
  4. **Tại sao trên tập Test sạch, `Raw` và `Fixed-ROI` chênh nhau ~1% là hoàn toàn bình thường?** Vì tập `TEST` (2,487 ảnh) chỉ nhân bản xoay ~25 lần từ ~100 tế bào gốc $\rightarrow$ chênh `1%` (~25 ảnh) thực chất chỉ tương đương **đúng 1 tế bào gốc duy nhất**! Trên ảnh sạch, CNN sâu đã tự học được cách bỏ qua nền, còn sức mạnh thực sự của tiền xử lý CLAHE + ROI thể hiện rõ ở **bài test độ bền vững (ảnh thiếu sáng / tương phản kém)** và khi kết hợp thành **Dual-View Ensemble (`0.5·P_Raw + 0.5·P_FixedROI`)**.

#### 2. Module 2 – Phát hiện & Đếm `RBC / WBC / Platelets` (`notebooks/train_bccd_yolov8_colab.ipynb`)

- **Mô hình**: `YOLOv8s` (pre-trained COCO).
- **Tham số quan trọng**:
  - `imgsz=640, batch=16, epochs=100, patience=25` (Early Stopping tự dừng khi 25 epochs không cải thiện).
  - `fliplr=0.5, flipud=0.5, degrees=15.0` + **Mosaic Augmentation** (ghép 4 ảnh thành 1 $\rightarrow$ giải quyết bài toán chỉ có 364 ảnh gốc!).
  - `hsv_h=0.015`: Giữ nguyên sắc độ màu thuốc nhuộm.
- **3 hàm Loss của YOLOv8**: `box_loss` (tọa độ khung CIoU), `cls_loss` (phân loại lớp), `dfl_loss` (tinh chỉnh sát 4 cạnh khung).
- **Kết quả tham khảo ban đầu**: `mAP@0.5 = 94.46%`, `mAP@0.5:0.95 = 62.71%`, `Recall = 92.40%` (`WBC = 100%`, `RBC = 99%`, `Platelets = 98%`).
- **Cách đọc Confusion Matrix của YOLO**: Chuẩn hóa theo **CỘT (**`True`**)** và có thêm cột `background` (các khung `background -> RBC = 0.86` chủ yếu là hồng cầu ở sát mép ảnh bị người gán nhãn bỏ sót nhưng YOLO vẫn phát hiện được).

---

## PHẦN 5: BỘ 15 CÂU HỎI VẤN ĐÁP "HỎI XOÁY – ĐÁP XOAY" (ÔN TỦ TRƯỚC KHI BẢO VỆ)

 1. **Tại sao em lại chuyển từ RGB sang HSV và LAB mà không xử lý trực tiếp trên RGB?**$\rightarrow$ Vì trong RGB, màu sắc và độ sáng bị dính chặt vào nhau; khi đèn kính hiển vi sáng/tối không đều, cả 3 kênh R, G, B đều biến đổi mạnh. HSV và LAB tách riêng Độ sáng (`V` / `L`) khỏi Màu sắc (`H, S` / `a, b`), giúp ổn định tuyệt đối trước sự thay đổi ánh sáng.
 2. **Tại sao chỉ chạy CLAHE trên kênh** `L` **của không gian** `LAB`**?**$\rightarrow$ Để chỉ tăng tương phản độ sáng mà giữ nguyên 100% màu sắc thuốc nhuộm trên 2 kênh `a` và `b`.
 3. **Trong** `cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))`**, nếu tăng** `clipLimit` **lên 20 và** `tileGridSize` **lên** `(32,32)` **thì ảnh bị gì?**$\rightarrow$ `clipLimit=20` không cắt được cột histogram cao ở nền huyết tương đồng đều $\rightarrow$ khuếch đại hạt nhiễu nền; `tileGridSize=(32,32)` chia ảnh thành 1,024 ô lưới quá nhỏ $\rightarrow$ tăng tương phản quá cục bộ gây loang lổ.
 4. **Tại sao chọn Bilateral Filter thay vì Gaussian Blur hay Median Filter?**$\rightarrow$ Gaussian làm mờ biên nhân; Median dễ làm bệt hạt bào tương; Bilateral vừa lọc theo không gian vừa lọc theo độ chênh màu nên khử nhiễu nền mà vẫn giữ sắc nét biên nhân và hạt bào tương.
 5. **Trong OpenCV, tại sao kênh** `H` **(Hue) chỉ chạy từ** `0` **đến** `179` **thay vì** `0` **đến** `360`**?**$\rightarrow$ Vì kiểu `uint8` chỉ chứa tối đa 255. OpenCV chia đôi góc $360^\circ$ (bước nhảy $2^\circ$) để tiết kiệm một nửa bộ nhớ RAM mà mắt người vẫn không phân biệt được sai khác $1^\circ$ Hue.
 6. **Tại sao khi tách nhân bạch cầu em lại kết hợp cả** `HSV` **và kênh** `b` **của** `LAB`**?**$\rightarrow$ Nếu chỉ dùng kênh `S` (HSV), một số hồng cầu đỏ-cam đậm cũng có `S` cao nên bị lọt vào mask. Kênh `b` trong LAB biểu diễn trục Xanh dương (`<128`) $\leftrightarrow$ Vàng (`>128`), nên lấy `128 - b` sẽ triệt tiêu hoàn toàn hồng cầu và chỉ giữ lại nhân bạch cầu màu tím-xanh!
 7. **Em xử lý 4 góc tam giác đen xoay trong bộ Kaggle như thế nào?**$\rightarrow$ Tạo mặt nạ vùng hợp lệ `V > 35` kết hợp `cv2.erode` ăn lùi vào trong để xóa sạch cả góc đen lẫn viền giả dọc mép xoay.
 8. **Tại sao trong Hình thái học em chạy** `Opening` **trước rồi mới chạy** `Closing`**?**$\rightarrow$ Chạy `Opening` trước để dọn sạch các hạt bụi trắng ngoài nền; nếu chạy `Closing` trước, 2 hạt bụi nằm gần nhau sẽ bị bước Giãn làm dính chùm lại thành 1 mảng lớn không thể tách rời được nữa!
 9. **Trong Phép Mở (**`Opening = Co → Giãn`**), tại sao lỗ đen nhỏ bên trong nhân lại không bị bước Giãn lấp mất?**$\rightarrow$ Vì bước `Co` làm trước đã ăn mòn viền quanh lỗ đen khiến lỗ đen nở rộng ra (bán kính tăng thêm $R_k$); đến bước `Giãn` sau đó, tâm kernel ở giữa lỗ đen nằm lọt thỏm trong vùng đen không chạm tới pixel trắng nào nên lỗ đen chỉ thu về đúng kích thước ban đầu.
10. **Nhược điểm của phân ngưỡng Otsu là gì và em xử lý ngoại lệ ra sao?**$\rightarrow$ Otsu giả định ảnh có 2 đỉnh histogram (nền & đối tượng). Nếu ảnh trống trơn không có bạch cầu, Otsu vẫn bị ép chia đôi nền tạo ngưỡng rất nhỏ gây nhiễu trắng. Em xử lý bằng cách chặn ngưỡng tối thiểu (`if otsu_val < 30: dùng 30`).
11. **Vai trò của** `Distance Transform` **trong thuật toán Watershed là gì? Nếu chọn ngưỡng** `sure_fg` **quá thấp hoặc quá cao sẽ bị gì?**$\rightarrow$ `Distance Transform` tính khoảng cách tới viền đen, làm tâm 2 tế bào dính sáng rực còn chỗ thắt eo tối hơn $\rightarrow$ lấy ngưỡng để cắt đứt eo tạo 2 hạt giống tách rời. Ngưỡng quá thấp $\rightarrow$ không tách được (under-segmentation); quá cao $\rightarrow$ mất hạt giống của tế bào nhỏ.
12. **Vì sao trong** `extract_roi_and_contours` **em phải gom các contour trong bán kính** `75 px` **quanh contour lớn nhất?**$\rightarrow$ Vì nhân *Neutrophil* thường chia 3–5 thùy nối bằng sợi mảnh, trên ảnh nhị phân dễ bị tách thành 2–3 mảnh rời; gom lại giúp khung ROI bao trọn toàn bộ tế bào thay vì cắt mất một nửa nhân.
13. **Khi làm Data Augmentation cho tế bào máu, phép nào NÊN dùng và phép nào TRÁNH dùng?**$\rightarrow$ Nên dùng biến đổi góc nhìn (lật ngang/dọc, xoay, zoom nhẹ) vì tế bào có cấu trúc gần hình cầu; tránh đổi sắc độ `Hue` mạnh vì sẽ phá hỏng màu sắc thuốc nhuộm đặc trưng (vd hạt đỏ-cam của Eosinophil).
14. **Tại sao bộ BCCD chỉ có 364 ảnh nhưng YOLOv8s vẫn đạt** `mAP@0.5 = 94.46%`**?**$\rightarrow$ Vì Object Detection học theo số lượng đối tượng (`4,886` boxes trên 364 ảnh), kết hợp Transfer Learning từ COCO (330,000 ảnh) và Mosaic Augmentation ghép 4 ảnh mỗi epoch giúp mô hình học hàng chục nghìn biến thể vi trường.
15. **Trong Confusion Matrix của YOLOv8, tại sao hàng** `RBC` **có cả** `0.99` **và** `0.86`**?**$\rightarrow$ Vì YOLO chuẩn hóa theo Cột (`True`) và có thêm cột `background`. Ô `(True=RBC, Pred=RBC) = 0.99` là tỉ lệ tìm đúng hồng cầu (99%), còn ô `(True=background, Pred=RBC) = 0.86` nghĩa là trong các khung báo động giả (thường là hồng cầu ở sát mép ảnh bị người gán nhãn bỏ sót), 86% là khung RBC.
16. **Tại sao không chuyển ảnh tế bào máu thành ảnh nhị phân (trắng-đen) rồi đưa vào CNN học cho nhẹ và đỡ nhiễu nền?**$\rightarrow$ Vì ảnh nhị phân xóa sạch 100% thông tin màu sắc thuốc nhuộm và kết cấu hạt bào tương (đặc biệt hạt đỏ-cam của *Eosinophil* và vân chất nhiễm sắc trong nhân). Khi đó *Eosinophil* và *Neutrophil* (đều có nhân chia thùy) sẽ trông giống hệt nhau trên ảnh nhị phân, làm độ chính xác tụt nặng. Ảnh nhị phân chỉ dùng làm mặt nạ (Mask) để định vị tâm/cắt ROI và đo hình học cho mô hình Baseline.
17. **Tại sao trên ảnh Test sạch, ảnh `Raw` đôi khi vẫn ngang hoặc nhỉnh hơn ~1% so với ảnh `Fixed-ROI + CLAHE` khi train CNN?**$\rightarrow$ Có 2 lý do: (1) Tập `TEST` Kaggle (2,487 ảnh) được nhân bản xoay ~25 lần từ ~100 tế bào gốc, nên 1% chênh lệch thực chất chỉ tương đương 1 tế bào gốc duy nhất (không có ý nghĩa thống kê đáng kể); (2) Mạng CNN sâu đã tự học được khả năng lọc nền trên ảnh sạch, trong khi giá trị lớn nhất của tiền xử lý CLAHE + ROI nằm ở việc giúp mô hình Baseline tăng +28.4%, tăng độ bền vững khi ảnh bị thiếu sáng/tương phản kém, và có thể kết hợp với nhánh `Raw` thành **Dual-View Ensemble** để đạt độ chính xác cao nhất!
18. **Tại sao đã học lọc thông thấp/thông cao trên miền tần số (FFT) nhưng em lại chọn lọc trên miền không gian (`Bilateral`, `CLAHE`) cho đồ án?**$\rightarrow$ Vì 3 lý do: (1) Ảnh kích thước nhỏ (`320×240`) và kernel nhỏ (`5×5`/`7×7`) nên lọc miền không gian nhanh hơn FFT 3–5 lần (FFT chỉ lợi khi kernel $\ge 31\times 31$); (2) Ảnh tế bào máu không có nhiễu tuần hoàn cần Notch Filter; (3) Lọc thông thấp miền tần số là lọc tuyến tính làm mờ biên nhân (Ideal LPF còn gây gợn sóng *Ringing*), kém hơn Bilateral Filter bảo toàn biên và CLAHE trên kênh `L`.