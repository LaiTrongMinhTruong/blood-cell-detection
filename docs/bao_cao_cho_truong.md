# CẨM NANG ÔN TẬP & BẢO VỆ ĐỒ ÁN CHUYÊN SÂU (DÀNH RIÊNG CHO TRƯỜNG)

**Sinh viên phụ trách**: Lại Trọng Minh Trường – MSSV: `21110934`  
**Phạm vi đảm nhận theo Barem 330 điểm**: **Mục `1.1` (20đ), `1.2` (20đ), `1.3` (30đ), `2.1` (20đ)** — tổng **90 điểm cốt lõi** + phần Báo cáo tương ứng.  
**Mục tiêu tài liệu**: Giúp anh nắm chắc **100% bản chất thuật toán, từng hàm code, ý nghĩa từng tham số, các lưu ý sống còn và các trường hợp ngoại lệ (edge cases)** để tự tin trả lời mọi câu hỏi xoáy của giảng viên khi bảo vệ!

---

## PHẦN 1 (MỤC 1.1 – 20 ĐIỂM): PHÂN TÍCH BÀI TOÁN, ĐẶC ĐIỂM ẢNH ĐẦU VÀO & SƠ ĐỒ PIPELINE TỔNG THỂ

### 1.1. Phân tích bài toán & Đặc điểm ảnh đầu vào
Ảnh đầu vào là ảnh chụp phết máu ngoại vi dưới kính hiển vi quang học được nhuộm bằng thuốc nhuộm **Giemsa** hoặc **Wright**:
1. **Đặc điểm sinh học – màu sắc**:
   * **Huyết tương (Nền)**: Màu trắng đục hoặc xám/hồng rất nhạt.
   * **Hồng cầu (`RBC`)**: Chiếm tỉ lệ áp đảo (~85% số đối tượng), hình đĩa lõm 2 mặt, không có nhân, màu hồng cam nhạt. Kích thước khá đồng đều (~7–8 µm) nên thường được dùng làm "thước đo" kích thước tương đối cho bạch cầu.
   * **Tiểu cầu (`Platelets`)**: Kích thước rất nhỏ (~2–3 µm), dễ bị nhầm với cặn thuốc nhuộm hoặc hạt nhiễu.
   * **Bạch cầu (`WBC`)**: Kích thước lớn, có **nhân tế bào** bắt thuốc nhuộm rất mạnh nên có màu **tím đậm hoặc xanh tím**. Chia 4 dòng chính trong bài toán Classification:
     * *Lymphocyte*: Nhân tròn đặc, chiếm gần hết tế bào, kích thước nhỏ.
     * *Monocyte*: Kích thước lớn nhất, nhân hình hạt đậu/bầu dục lớn, không chia thùy.
     * *Neutrophil*: Nhân chia 3–5 thùy nối nhau bằng sợi mảnh.
     * *Eosinophil*: Nhân thường chia 2 thùy, bào tương chứa dày đặc hạt thô màu đỏ-cam.
2. **Đặc điểm kỹ thuật ảnh đầu vào trong 2 bộ dữ liệu**:
   * **Module 1 (Classification – Kaggle `blood-cells`)**: `12,444` ảnh, kích thước đồng nhất `320 × 240` pixels, 3 kênh màu RGB (OpenCV đọc thành **BGR**), định dạng `.jpeg`.
   * **Module 2 (Detection – GitHub `BCCD_Dataset`)**: `364` ảnh, kích thước `640 × 480` pixels, 3 kênh màu RGB, định dạng `.jpg`, kèm nhãn tọa độ Pascal VOC (`.xml`).
3. **Các thách thức / điều kiện chụp gây khó khăn**:
   * **Chiếu sáng không đồng đều (Vignetting)**: Tâm kính hiển vi thường sáng hơn 4 góc, độ đậm thuốc nhuộm giữa các tiêu bản khác nhau $\rightarrow$ không thể phân ngưỡng cố định trên không gian RGB.
   * **4 góc tam giác đen xoay (Black Rotation Borders)**: Do tập ảnh Kaggle đã qua bước xoay nhẹ sẵn để tăng cường dữ liệu, 4 góc ảnh có mảng đen tuyền `(0, 0, 0)`. Nếu không xử lý sẽ kéo lệch biểu đồ Histogram và tạo viền giả khi phân đoạn.
   * **Tế bào dính/chồng lấp (Touching/Overlapping Cells)** & **Mất cân bằng lớp sinh lý** (`RBC` 85% vs `WBC` 7.6% vs `Platelets` 7.4%).

### 1.2. Sơ đồ Pipeline tổng thể hệ thống (2 Module – Dual-Mode)

> **Ảnh sơ đồ 300 DPI chèn vào Báo cáo Word/LaTeX**:  
> `outputs/figures/02_preprocessing/overall_pipeline_architecture.png` *(tạo từ `src/draw_pipeline.py`)*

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

### 2.1. Nguồn dữ liệu & Cách tổ chức
* **Nguồn 1 – Kaggle `paultimothymooney/blood-cells` (`dataset2-master`)**: `12,444` ảnh 4 dòng Bạch cầu. Nhãn được đặt theo tên thư mục (`ImageFolder`).
  * Chia tập chuẩn khoa học: Giữ nguyên tập **`TEST` gốc (`2,487` ảnh)** làm tập kiểm thử độc lập; tách tập **`TRAIN` gốc (`9,957` ảnh)** thành **Train (`85%` = `8,463` ảnh)** và **Validation (`15%` = `1,494` ảnh)**.
* **Nguồn 2 – GitHub `Shenggan/BCCD_Dataset` (chính chủ)**: `364` ảnh gốc có đầy đủ **`4,886` Bounding Boxes** của 3 lớp (`RBC`: 4,153; `WBC`: 372; `Platelets`: 361).
  * *Lý do bổ sung nguồn GitHub*: Bản `dataset-master` đi kèm trong gói Kaggle bị thiếu mất nhãn `WBC` và `Platelets` (chỉ có mỗi `RBC`), trong khi bản GitHub chính chủ giữ nguyên vẹn cả 3 lớp.
  * Chia tập: **70% Train (`254` ảnh)** – **15% Val (`55` ảnh)** – **15% Test (`55` ảnh)**.

### 2.2. Chi tiết các hàm quan trọng trong `src/eda.py`

#### ① `train_test_split(df, test_size=0.15, stratify=df["label"], random_state=42)`
* **Tác dụng**: Chia tập dữ liệu thành Train và Validation.
* **Tham số quan trọng**:
  * `stratify=df["label"]`: **Chia phân tầng** — đảm bảo tỉ lệ 4 lớp bạch cầu ở tập Train và Val giống hệt nhau (~25% mỗi lớp), không bị trường hợp ngẫu nhiên lớp này nhiều lớp kia ít.
  * `random_state=42`: Cố định hạt giống ngẫu nhiên để **tái lập thí nghiệm (reproducibility)** — chạy trên máy Local hay Google Colab đều ra đúng cùng một tập Train/Val/Test!
* **Chú ý & Ngoại lệ**:
  * **Tuyệt đối không trộn `TEST` gốc vào `TRAIN` rồi mới chia**, vì sẽ gây **rò rỉ dữ liệu (Data Leakage)**!

#### ② `parse_voc_xml(xml_path)` & Chuyển đổi Pascal VOC $\rightarrow$ YOLO
* **Tác dụng**: Đọc tọa độ hộp chữ nhật `(xmin, ymin, xmax, ymax)` theo đơn vị pixel từ file `.xml` và chuẩn hóa về định dạng YOLO `(class_id, x_center, y_center, box_width, box_height)` nằm trong đoạn `[0, 1]`.
* **Công thức chuyển đổi (Rất hay bị hỏi!)**:
  $$x_c = \frac{x_{\min} + x_{\max}}{2 \cdot W}, \quad y_c = \frac{y_{\min} + y_{\max}}{2 \cdot H}, \quad b_w = \frac{x_{\max} - x_{\min}}{W}, \quad b_h = \frac{y_{\max} - y_{\min}}{H}$$
* **Ngoại lệ (Edge cases) đã xử lý trong code**:
  1. **Tọa độ vượt ra ngoài khung ảnh** (ví dụ `xmin = -2` hoặc `xmax = 645` khi ảnh chỉ rộng `640`): Ta dùng `max(0, min(w, ...))` để kẹp giá trị hợp lệ (clamping), tránh lỗi YOLO báo nhãn ngoài `[0, 1]`.
  2. **Box suy biến (`xmax <= xmin` hoặc `ymax <= ymin`)**: Dùng `if xmax > xmin and ymax > ymin:` để loại bỏ các nhãn rác có diện tích bằng 0.
  3. **Ảnh không có file XML hoặc XML không có object nào**: Dùng `if not img_path.exists(): continue` và `if not boxes: continue` để tránh crash khi train.

---

## PHẦN 3 (MỤC 1.2 – 20 ĐIỂM): TIỀN XỬ LÝ & TĂNG CƯỜNG ẢNH (`src/preprocessing.py`)

### 3.1. Nhóm hàm Khử nhiễu (`denoise_image`)
1. **`cv2.GaussianBlur(img, (5, 5), 0)`**:
   * *Nguyên lý*: Tích chập ảnh với nhân Gaussian 2D (trọng số lớn ở tâm, giảm dần ra rìa). Tham số `sigmaX=0` để OpenCV tự tính $\sigma$ theo kích thước kernel `(5, 5)`.
   * *Nhược điểm*: Làm mờ đồng đều mọi nơi, khiến **đường biên nhân bạch cầu và hạt bào tương cũng bị mờ theo**.
2. **`cv2.medianBlur(img, 5)`**:
   * *Nguyên lý*: Thay pixel tâm bằng **giá trị trung vị** trong cửa sổ `5×5`.
   * *Ưu/Nhược điểm*: Khử nhiễu muối tiêu (Salt & Pepper) cực tốt, nhưng trên ảnh kính hiển vi dễ làm mất chi tiết hạt mịn (tạo hiệu ứng bệt màu kiểu tranh sơn dầu).
3. **`cv2.bilateralFilter(img, d=7, sigmaColor=50, sigmaSpace=50)` (ĐƯỢC CHỌN!)**:
   * *Nguyên lý*: Bộ lọc **phi tuyến bảo toàn biên (Edge-Preserving)** — kết hợp 2 trọng số: khoảng cách không gian (`sigmaSpace`) VÀ độ chênh lệch màu sắc (`sigmaColor`). Nếu 2 pixel nằm sát nhau nhưng chênh lệch màu lớn (như ranh giới giữa nhân tím và nền trắng), trọng số sẽ gần bằng 0 $\rightarrow$ **khử nhiễu vùng phẳng nhưng giữ sắc nét tuyệt đối đường biên nhân!**
   * *Tham số cần nhớ*:
     * `d=7`: Đường kính vùng lân cận pixel.
     * `sigmaColor=50`: Độ rộng lọc theo không gian màu (càng lớn càng trộn màu mạnh).
     * `sigmaSpace=50`: Độ rộng lọc theo khoảng cách tọa độ.
   * *Chú ý / Ngoại lệ*: Tốc độ chạy chậm hơn Gaussian Blur (~3–5 lần); nếu tăng `d` lên quá lớn (vd `d=25`) sẽ làm chậm hệ thống realtime và bệt mất hạt bào tương.

### 3.2. Nhóm hàm Cân bằng tương phản (`apply_clahe_lab` vs `apply_global_he_lab`)
```python
lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
l_ch, a_ch, b_ch = cv2.split(lab)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
l_enhanced = clahe.apply(l_ch)
out = cv2.cvtColor(cv2.merge((l_enhanced, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
```
* **Tại sao phải chuyển sang `CIE-Lab` và CHỈ chạy trên kênh `L`?**
  * Nếu chạy trên từng kênh `R, G, B` riêng lẻ, tỉ lệ pha trộn màu bị phá vỡ $\rightarrow$ sai lệch màu thuốc nhuộm Giemsa. Không gian `LAB` tách riêng **Độ sáng (`L`)** khỏi **Màu sắc (`a`, `b`)**, nên chỉ tăng tương phản độ sáng mà giữ nguyên 100% bản chất màu tế bào!
* **Tại sao chọn `CLAHE` thay vì `cv2.equalizeHist` (Global HE)?**
  * Xem hình `preprocessing_clahe_histogram.png`: **Global HE** kéo giãn toàn cục quá gắt khiến nhân bạch cầu tối đen bệt lại và nền huyết tương nổ nhiễu. **CLAHE** chia ảnh thành lưới ô nhỏ (thích ứng cục bộ) và cắt trần cột histogram cao để chống khuếch đại nhiễu.
* **2 tham số sống còn của `cv2.createCLAHE`**:
  * `clipLimit=2.0`: Ngưỡng cắt trần histogram. **Ngoại lệ**: Nếu đặt quá cao (vd `20.0`), vùng nền đồng đều bị kéo giãn mạnh gây nổ hạt nhiễu lốm đốm.
  * `tileGridSize=(8, 8)`: **SỐ LƯỢNG Ô LƯỚI** (8 cột × 8 hàng = 64 ô), **KHÔNG PHẢI kích thước pixel của 1 ô!** (Nếu đặt `(32, 32)` thì chia thành 1,024 ô siêu nhỏ $\rightarrow$ ảnh bị loang lổ).
* **Ngoại lệ khi vẽ biểu đồ Histogram kênh L**:
  * Do ảnh có 4 góc tam giác đen (`L = 0`), khi vẽ Histogram ta phải lọc `l_valid = l_ch[l_ch > 10]` để tránh cột `0` cao chót vót che khuất phân bố thật của tiêu bản.

### 3.3. Chuẩn hóa & Tăng cường dữ liệu (`resize_and_normalize`, `augment_blood_cell_samples`)
* **`cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)`**:
  * Dùng `INTER_AREA` khi thu nhỏ ảnh (chống hiện tượng răng cưa *aliasing*).
* **Chuẩn hóa ImageNet (`(img/255.0 - mean) / std`)**:
  * Vì các mô hình Transfer Learning (`MobileNetV2`, `ResNet50`) được pre-trained trên ImageNet với `mean=[0.485, 0.456, 0.406]` và `std=[0.229, 0.224, 0.225]`, ta bắt buộc chuẩn hóa đúng phân bố này để các lớp tích chập đầu hoạt động chính xác.
* **`cv2.warpAffine(..., borderMode=cv2.BORDER_REFLECT_101)`**:
  * **Tại sao dùng `BORDER_REFLECT_101`?** Khi xoay ảnh, các góc trống mới sinh ra sẽ được lấp bằng pixel phản chiếu tự nhiên thay vì để mảng đen tuyền `0`!
* **Nguyên tắc vàng Data Augmentation Y khoa**:
  * **NÊN dùng** phép biến đổi **góc nhìn** (Lật ngang, Lật dọc, Xoay, Zoom nhẹ, Chỉnh sáng nhẹ) vì tế bào có dạng gần cầu, không có khái niệm "trên-dưới" dưới kính hiển vi.
  * **TRÁNH dùng** phép biến đổi **tính chất màu** (như `Hue Shift` mạnh), vì đổi màu hạt cam-đỏ của *Eosinophil* sẽ làm sai bản chất y khoa!

---

## PHẦN 4 (MỤC 1.3 – 30 ĐIỂM): KỸ THUẬT XỬ LÝ ẢNH & MÔ HÌNH NHẬN DẠNG CHÍNH

### 4A. Phân đoạn nhân bạch cầu & Trích xuất đặc trưng (`src/image_pipeline.py`)

#### ① Tạo bản đồ Nhân tím lai ghép (`Hybrid HSV + LAB Purple-Nucleus Mask`)
* **Tại sao không dùng chỉ riêng kênh `S` (HSV)?**
  * Khi thử nghiệm thực tế, một số ảnh *Eosinophil* có **Hồng cầu màu đỏ-cam đậm** mang giá trị `S` khá cao, và **mép ranh giới góc tam giác đen xoay** tạo viền giả $\rightarrow$ bị lọt vào kết quả Otsu!
* **Cách giải quyết 3 lớp bảo vệ trong `segment_wbc_nucleus`**:
  1. **Xóa 4 góc tam giác đen & mép xoay**: Tạo mask `valid_region = (v_ch > 35)` rồi gọi **`cv2.erode(..., kernel(11,11))`** để ăn lùi vào trong ~5px, triệt tiêu hoàn toàn viền giả quanh góc đen!
  2. **Loại bỏ Hồng cầu bằng kênh `b` (LAB) & `H` (HSV)**:
     * Trong `LAB`, trục `b` đi từ **Xanh dương (`< 128`)** đến **Vàng (`> 128`)**. Hồng cầu có sắc hồng-vàng (`b > 128`) nên `blue_excess = np.clip(128.0 - b_ch, 0, 128) * 2.0` sẽ **triệt tiêu Hồng cầu về 0**!
     * Trong `HSV`, `H` chạy từ `0` đến `179` (OpenCV chia đôi góc $360^\circ$ bước nhảy $2^\circ$ để vừa 1 byte `uint8`). Màu tím/xanh của nhân nằm gọn trong dải **`95 <= H <= 168`**.
  3. **Tổng hợp**: `purple_map = (0.55 * S + 0.45 * blue_excess) * purple_hue_mask`, rồi làm mượt nhẹ bằng `GaussianBlur(5,5)` trước khi Otsu.

#### ② Phân ngưỡng tự động Otsu (`cv2.threshold(..., cv2.THRESH_BINARY + cv2.THRESH_OTSU)`)
* **Nguyên lý toán học**: Tìm ngưỡng $T^* \in [0, 255]$ làm **cực đại Phương sai giữa hai lớp** (Nền $C_0$ và Đối tượng $C_1$):
  $$\sigma_B^2(T) = \omega_0(T)\,\omega_1(T)\,\big(\mu_0(T) - \mu_1(T)\big)^2$$
* **Tham số**: Truyền ngưỡng đầu vào bằng `0` vì cờ `THRESH_OTSU` sẽ tự tính và trả về ngưỡng tối ưu `otsu_val`.
* **Ngoại lệ cực quan trọng**: Nếu gặp ảnh **trống trơn (không có bạch cầu)** hoặc nhuộm quá nhạt, histogram chỉ có 1 đỉnh nền, Otsu vẫn bị "ép" chia đôi nền tạo ngưỡng rất thấp (vd `T* = 8`) gây đầy nhiễu trắng!
  * 👉 **Cách xử lý trong code**: `if otsu_val < 30: _, binary_otsu = cv2.threshold(purple_blur, 30, 255, cv2.THRESH_BINARY)`.

#### ③ Xử lý hình thái học (`Opening` $\rightarrow$ `Closing`)
* **Phần tử cấu trúc**: `cv2.getStructuringElement(cv2.MORPH_ELLIPSE, ...)` — chọn hình **Elip/Tròn** thay vì hình vuông vì tế bào máu có hình tròn/bầu dục.
* **Thứ tự bắt buộc**:
  1. **`MORPH_OPEN` (Co trước $\rightarrow$ Giãn sau, kernel `5×5`)**: Xóa sạch các đốm nhiễu trắng nhỏ ngoài nền (tiểu cầu/cặn thuốc nhuộm) mà bảo toàn kích thước nhân chính. *(Lưu ý: lỗ đen bên trong nhân không bị lấp ở bước này vì bước Co nới rộng lỗ đen trước rồi bước Giãn mới thu về lại kích thước cũ!).*
  2. **`MORPH_CLOSE` (Giãn trước $\rightarrow$ Co sau, kernel `11×11`, `iterations=2`)**: Vá kín các lỗ đen rỗ bên trong nhân do thuốc nhuộm không đều. *(Phải làm SAU Opening để tránh các hạt bụi nhỏ nằm gần nhau bị dính chùm lại thành cục lớn!).*
* **Ngoại lệ**: Nếu kernel của Opening quá to (lớn hơn kích thước nhân nhỏ) sẽ xóa mất luôn cả tế bào thật!

#### ④ Giải thuật Watershed tách tế bào dính nhau (`distanceTransform` + `watershed`)
* **4 bước thực thi & Quy ước nhãn của OpenCV**:
  1. `dist = cv2.distanceTransform(mask_clean, cv2.DIST_L2, 5)`: Tính khoảng cách Euclid từ mỗi pixel trắng tới viền đen gần nhất $\rightarrow$ tâm tế bào sáng nhất, chỗ thắt eo giữa 2 tế bào dính tối hơn.
  2. `sure_fg`: Lấy ngưỡng `0.45 * dist.max()` để cắt đứt chỗ thắt eo, thu được các **hạt giống (markers)** tách rời. *(Ngoại lệ: phải kiểm tra `if dist.max() > 0:` để tránh lỗi ảnh trắng/đen hoàn toàn!)*.
  3. `unknown = cv2.subtract(sure_bg, sure_fg)`: Vùng ranh giới chưa rõ thuộc tế bào nào hay nền.
  4. **Quy ước nhãn bắt buộc trước khi gọi `cv2.watershed(img_bgr, markers)`**:
     * `0`: Vùng `Unknown` (để Watershed tự bơm nước quyết định).
     * `1`: Vùng Nền (`Background`) — do ta cộng `+ 1` vào kết quả của `cv2.connectedComponents(sure_fg)`.
     * `2, 3, 4...`: Các hạt giống tế bào riêng lẻ.
     * **`-1`**: Đường ranh giới ("con đê" Watershed) mà OpenCV tự vẽ ra sau khi chạy xong!
* **Ngoại lệ cần nhớ khi vấn đáp**:
  * Ngưỡng `sure_fg` quá thấp $\rightarrow$ không cắt đứt được eo thắt (**under-segmentation**, đếm thiếu).
  * Ngưỡng `sure_fg` quá cao $\rightarrow$ tế bào nhỏ có bán kính bé hơn ngưỡng sẽ bị mất hạt giống (**mất đối tượng nhỏ**).

#### ⑤ Contours, Cắt ROI & Trích đặc trưng (`extract_roi_and_contours`, `extract_classical_features`)
* **`cv2.findContours(mask_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)`**:
  * `RETR_EXTERNAL`: Chỉ lấy đường viền ngoài cùng (bỏ qua lỗ lồng bên trong).
  * `CHAIN_APPROX_SIMPLE`: Nén các điểm thẳng hàng để tiết kiệm bộ nhớ.
* **Lọc nhiễu & Xử lý ngoại lệ Neutrophil đa thùy**:
  * Lọc bỏ contour rác có `cv2.contourArea(c) < 180`.
  * **Ngoại lệ Y khoa cực tinh tế**: Nhân *Neutrophil* có thể bị tách thành 2–3 thùy rời nhau trên ảnh nhị phân. Nếu chỉ lấy 1 contour lớn nhất thì sẽ cắt thiếu các thùy còn lại! Do đó code gom tất cả các thùy nằm trong bán kinh **`<= 75 px`** quanh thùy lớn nhất (`np.hypot(cx - cx2, cy - cy2) <= 75`), rồi mở rộng thêm `pad_ratio = 0.45` để bao trọn cả **bào tương** quanh nhân!
  * **Ngoại lệ fallback (`else:`)**: Nếu ảnh quá mờ không tìm thấy contour nào đạt diện tích $\ge 180$, hệ thống tự động cắt vùng vuông ở chính giữa ảnh để không bao giờ bị crash pipeline!
* **346 Đặc trưng cổ điển trích xuất**:
  * **Shape (5)**: `Area`, `Perimeter`, `Circularity = 4π·Area / Perimeter²` (tròn hoàn hảo = 1.0), `Solidity = Area / ConvexHullArea`, `Num_Lobes`. *(Lưu ý cộng `+ 1e-6` ở mẫu số để chống ngoại lệ chia cho 0 `ZeroDivisionError`!)*.
  * **Color Stats (12)**: Mean & Std của 3 kênh HSV + 3 kênh LAB trên ROI `64×64`.
  * **GLCM Texture (5)**: `Contrast, Dissimilarity, Homogeneity, Energy, Correlation` (lượng tử hóa về 32 mức xám `roi_gray // 8` để ma trận `32×32` tính nhanh và ít thưa hơn `256×256`).
  * **HOG (324)**: `orientations=9, pixels_per_cell=(16,16), cells_per_block=(2,2)` trên ảnh xám `64×64`.

---

### 4B. Mô hình Deep Learning chính (Colab Pro Notebooks)

#### ① Module 1 – Phân loại 4 dòng Bạch cầu (`notebooks/train_wbc_classifier_colab.ipynb`)
* **Kiến trúc sử dụng (Transfer Learning từ ImageNet)**:
  * **MobileNetV2**: Dùng khối tích chập tách biệt theo chiều sâu (*Depthwise Separable Convolution*) $\rightarrow$ siêu nhẹ (~9 MB), chạy inference cực nhanh.
  * **ResNet50**: Dùng kết nối tắt (*Residual / Skip Connections*: $y = F(x) + x$) giúp giải quyết vấn đề triệt tiêu đạo hàm (*Vanishing Gradient*) ở mạng sâu 50 lớp $\rightarrow$ học đặc trưng tinh vi hơn.
* **Thay đổi lớp phân loại cuối (Classifier Head)**:
  * Thay lớp `fc` (1000 lớp ImageNet) thành `nn.Sequential(nn.Dropout(0.35), nn.Linear(in_features, 4))` — thêm `Dropout` để chống học vẹt (Overfitting).
* **Các siêu tham số & kỹ thuật huấn luyện quan trọng**:
  * **Hàm mất mát**: `nn.CrossEntropyLoss(label_smoothing=0.05)` — *Label Smoothing* làm mềm nhãn `[0, 0, 1, 0]` thành `[0.0125, 0.0125, 0.9625, 0.0125]` giúp mô hình không quá tự tin mù quáng và chống overfitting trên ảnh y tế.
  * **Bộ tối ưu**: `AdamW(lr=2e-4, weight_decay=1e-4)` — tách riêng chuẩn hóa trọng số $L_2$ giúp hội tụ ổn định hơn Adam thường.
  * **Lịch học**: `CosineAnnealingLR(T_max=epochs)` — giảm tốc độ học mượt theo đường cong Cosine về cuối quá trình train để tìm điểm cực tiểu tốt nhất.
  * **Mixed Precision (`GradScaler` + `autocast`)**: Huấn luyện lai FP16/FP32 giúp tăng tốc gấp đôi và tiết kiệm VRAM trên GPU Colab.
* **Kết quả đạt được trên tập Test độc lập (`2,487` ảnh)**:
  * `MobileNetV2 (Raw)`: **88.50%** Acc | **88.79%** Macro-F1.
  * `MobileNetV2 (CLAHE+ROI)`: **87.98%** Acc | **88.27%** Macro-F1.
  * `ResNet50 (CLAHE+ROI)`: **88.46%** Acc | **88.70%** Macro-F1 (riêng **Lymphocyte đạt `620/620 = 100%`**!).
* **Ngoại lệ khoa học cực hay cần biết**: Tại sao `Val Acc = 100%` còn `Test Acc = 88.5%`? Vì tập `TRAIN` gốc Kaggle được tạo bằng cách xoay nhân bản từ ~300 ảnh gốc nên khi tách Val ngẫu nhiên, các góc xoay của cùng 1 tế bào rơi vào cả Train và Val; còn tập `TEST` là tiêu bản hoàn toàn độc lập!

#### ② Module 2 – Phát hiện & Đếm `RBC / WBC / Platelets` (`notebooks/train_bccd_yolov8_colab.ipynb`)
* **Mô hình**: **`YOLOv8s`** (Small – cân bằng tối ưu giữa tốc độ và độ chính xác trên tập dữ liệu 364 ảnh / 4,886 boxes), kế thừa trọng số pre-trained COCO.
* **Các tham số huấn luyện quan trọng**:
  * `imgsz=640, batch=16, epochs=100, patience=25` (**Early Stopping**: tự động dừng ở epoch 58 khi 25 epochs liên tiếp không cải thiện, giữ lại trọng số tốt nhất tại **epoch 33**!).
  * `fliplr=0.5, flipud=0.5, degrees=15.0` + **Mosaic Augmentation** (mặc định của YOLOv8 ghép 4 ảnh thành 1 $\rightarrow$ giải quyết bài toán số lượng ảnh gốc 364 ít!).
  * `hsv_h=0.015`: Giữ biến thiên sắc độ cực nhỏ để **bảo toàn màu thuốc nhuộm Giemsa**.
* **3 hàm Loss của YOLOv8**: `box_loss` (sai số tọa độ khung – CIoU), `cls_loss` (sai số phân loại lớp), `dfl_loss` (tinh chỉnh sát 4 cạnh khung).
* **Kết quả đạt được**: **`mAP@0.5 = 94.46%`**, **`mAP@0.5:0.95 = 62.71%`**, **`Recall = 92.40%`**, nhận diện chuẩn hóa: **`WBC = 100%`, `RBC = 99%`, `Platelets = 98%`**.
* **Chú ý khi đọc Confusion Matrix của YOLO**: Chuẩn hóa theo **CỘT (`True`)** và có thêm cột **`background`** (cột `background -> RBC = 0.86` là các hồng cầu nằm sát mép ảnh bị thiếu nhãn XML gốc nhưng YOLO vẫn phát hiện ra!).

---

## PHẦN 5: BỘ 15 CÂU HỎI VẤN ĐÁP "HỎI XOÁY – ĐÁP XOAY" (ÔN TỦ TRƯỚC KHI BẢO VỆ)

1. **Tại sao em lại chuyển từ RGB sang HSV và LAB mà không xử lý trực tiếp trên RGB?**  
   $\rightarrow$ Vì trong RGB, màu sắc và độ sáng bị dính chặt vào nhau; khi đèn kính hiển vi sáng/tối không đều, cả 3 kênh R, G, B đều biến đổi mạnh. HSV và LAB tách riêng Độ sáng (`V` / `L`) khỏi Màu sắc (`H, S` / `a, b`), giúp ổn định tuyệt đối trước sự thay đổi ánh sáng.
2. **Tại sao chỉ chạy CLAHE trên kênh `L` của không gian `LAB`?**  
   $\rightarrow$ Để chỉ tăng tương phản độ sáng mà giữ nguyên 100% màu sắc thuốc nhuộm trên 2 kênh `a` và `b`.
3. **Trong `cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))`, nếu tăng `clipLimit` lên 20 và `tileGridSize` lên `(32,32)` thì ảnh bị gì?**  
   $\rightarrow$ `clipLimit=20` không cắt được cột histogram cao ở nền huyết tương đồng đều $\rightarrow$ khuếch đại hạt nhiễu nền; `tileGridSize=(32,32)` chia ảnh thành 1,024 ô lưới quá nhỏ $\rightarrow$ tăng tương phản quá cục bộ gây loang lổ.
4. **Tại sao chọn Bilateral Filter thay vì Gaussian Blur hay Median Filter?**  
   $\rightarrow$ Gaussian làm mờ biên nhân; Median dễ làm bệt hạt bào tương; Bilateral vừa lọc theo không gian vừa lọc theo độ chênh màu nên khử nhiễu nền mà vẫn giữ sắc nét biên nhân và hạt bào tương.
5. **Trong OpenCV, tại sao kênh `H` (Hue) chỉ chạy từ `0` đến `179` thay vì `0` đến `360`?**  
   $\rightarrow$ Vì kiểu `uint8` chỉ chứa tối đa 255. OpenCV chia đôi góc $360^\circ$ (bước nhảy $2^\circ$) để tiết kiệm một nửa bộ nhớ RAM mà mắt người vẫn không phân biệt được sai khác $1^\circ$ Hue.
6. **Tại sao khi tách nhân bạch cầu em lại kết hợp cả `HSV` và kênh `b` của `LAB`?**  
   $\rightarrow$ Nếu chỉ dùng kênh `S` (HSV), một số hồng cầu đỏ-cam đậm cũng có `S` cao nên bị lọt vào mask. Kênh `b` trong LAB biểu diễn trục Xanh dương (`<128`) $\leftrightarrow$ Vàng (`>128`), nên lấy `128 - b` sẽ triệt tiêu hoàn toàn hồng cầu và chỉ giữ lại nhân bạch cầu màu tím-xanh!
7. **Em xử lý 4 góc tam giác đen xoay trong bộ Kaggle như thế nào?**  
   $\rightarrow$ Tạo mặt nạ vùng hợp lệ `V > 35` kết hợp `cv2.erode` ăn lùi vào trong để xóa sạch cả góc đen lẫn viền giả dọc mép xoay.
8. **Tại sao trong Hình thái học em chạy `Opening` trước rồi mới chạy `Closing`?**  
   $\rightarrow$ Chạy `Opening` trước để dọn sạch các hạt bụi trắng ngoài nền; nếu chạy `Closing` trước, 2 hạt bụi nằm gần nhau sẽ bị bước Giãn làm dính chùm lại thành 1 mảng lớn không thể tách rời được nữa!
9. **Trong Phép Mở (`Opening = Co → Giãn`), tại sao lỗ đen nhỏ bên trong nhân lại không bị bước Giãn lấp mất?**  
   $\rightarrow$ Vì bước `Co` làm trước đã ăn mòn viền quanh lỗ đen khiến lỗ đen nở rộng ra (bán kính tăng thêm $R_k$); đến bước `Giãn` sau đó, tâm kernel ở giữa lỗ đen nằm lọt thỏm trong vùng đen không chạm tới pixel trắng nào nên lỗ đen chỉ thu về đúng kích thước ban đầu.
10. **Nhược điểm của phân ngưỡng Otsu là gì và em xử lý ngoại lệ ra sao?**  
    $\rightarrow$ Otsu giả định ảnh có 2 đỉnh histogram (nền & đối tượng). Nếu ảnh trống trơn không có bạch cầu, Otsu vẫn bị ép chia đôi nền tạo ngưỡng rất nhỏ gây nhiễu trắng. Em xử lý bằng cách chặn ngưỡng tối thiểu (`if otsu_val < 30: dùng 30`).
11. **Vai trò của `Distance Transform` trong thuật toán Watershed là gì? Nếu chọn ngưỡng `sure_fg` quá thấp hoặc quá cao sẽ bị gì?**  
    $\rightarrow$ `Distance Transform` tính khoảng cách tới viền đen, làm tâm 2 tế bào dính sáng rực còn chỗ thắt eo tối hơn $\rightarrow$ lấy ngưỡng để cắt đứt eo tạo 2 hạt giống tách rời. Ngưỡng quá thấp $\rightarrow$ không tách được (under-segmentation); quá cao $\rightarrow$ mất hạt giống của tế bào nhỏ.
12. **Vì sao trong `extract_roi_and_contours` em phải gom các contour trong bán kinh `75 px` quanh contour lớn nhất?**  
    $\rightarrow$ Vì nhân *Neutrophil* thường chia 3–5 thùy nối bằng sợi mảnh, trên ảnh nhị phân dễ bị tách thành 2–3 mảnh rời; gom lại giúp khung ROI bao trọn toàn bộ tế bào thay vì cắt mất một nửa nhân.
13. **Khi làm Data Augmentation cho tế bào máu, phép nào NÊN dùng và phép nào TRÁNH dùng?**  
    $\rightarrow$ Nên dùng biến đổi góc nhìn (lật ngang/dọc, xoay, zoom nhẹ) vì tế bào có cấu trúc gần hình cầu; tránh đổi sắc độ `Hue` mạnh vì sẽ phá hỏng màu sắc thuốc nhuộm đặc trưng (vd hạt đỏ-cam của Eosinophil).
14. **Tại sao bộ BCCD chỉ có 364 ảnh nhưng YOLOv8s vẫn đạt `mAP@0.5 = 94.46%`?**  
    $\rightarrow$ Vì Object Detection học theo số lượng đối tượng (`4,886` boxes trên 364 ảnh), kết hợp Transfer Learning từ COCO (330,000 ảnh) và Mosaic Augmentation ghép 4 ảnh mỗi epoch giúp mô hình học hàng chục nghìn biến thể vi trường.
15. **Trong Confusion Matrix của YOLOv8, tại sao hàng `RBC` có cả `0.99` và `0.86`?**  
    $\rightarrow$ Vì YOLO chuẩn hóa theo Cột (`True`) và có thêm cột `background`. Ô `(True=RBC, Pred=RBC) = 0.99` là tỉ lệ tìm đúng hồng cầu (99%), còn ô `(True=background, Pred=RBC) = 0.86` nghĩa là trong các khung báo động giả (thường là hồng cầu ở sát mép ảnh bị người gán nhãn bỏ sót), 86% là khung RBC.
