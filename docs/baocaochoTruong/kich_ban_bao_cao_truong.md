# KỊCH BẢN BÁO CÁO & BẢO VỆ ĐỒ ÁN XỬ LÝ ẢNH SỐ (CHI TIẾT — CROSS-DOMAIN v2)

- **Sinh viên trình bày**: **Lại Trọng Minh Trường** — MSSV: `21110934`
- **Giảng viên chấm**: Thầy Phù Khắc Anh
- **Phạm vi đảm nhận chính thức (110 / 330 điểm)**:
  - **Mục `1.1` (20đ)**: Phân tích bài toán, đặc điểm ảnh đầu vào đa bệnh viện & sơ đồ Pipeline tổng thể.
  - **Mục `1.2` (20đ)**: Cài đặt Tiền xử lý & Tăng cường ảnh chuẩn vật lý `Physics-DIP v2`, minh họa trước/sau & giải thích lý do chọn/loại kỹ thuật.
  - **Mục `2.1` (20đ)**: Xây dựng & khảo sát bộ dữ liệu Cross-Domain 3 bệnh viện độc lập (`40,155` ảnh, `0%` data leakage).
  - **Mục `2.2` (25đ)**: Thực nghiệm định lượng & thu thập hệ thống độ đo (PSNR, SSIM, Entropy, $\Delta E^*_{ab}$, Accuracy/Precision/Recall/Macro-F1, ROC-AUC, PR-AP, Latency/FPS).
  - **Mục `3.1` (25đ)**: Xây dựng khung & nội dung chuẩn khoa học 8 chương của Báo cáo đồ án (`docs/BaoCao_DoAn_XuLyAnhSo.docx`).
- **Thời lượng trình bày dự kiến**: **8 – 10 phút** *(kèm **2 phút demo trực tiếp** bằng `demo_physics_dip_truong.py` và đối chiếu trên `streamlit_app.py`)*.

---

## 🎯 CHIẾN LƯỢC ĐI BÀI & CÁCH GHI ĐIỂM TỐI ĐA VỚI GIẢNG VIÊN

Đi theo **mạch tư duy nghiên cứu thực nghiệm** (vừa khớp đúng luồng chốt của nhóm, vừa đọc rõ số mục trên phiếu chấm để thầy tick điểm trực tiếp):

> **Mục `1.1`** *(Bài toán, Domain Shift 3 bệnh viện & Sơ đồ Pipeline v2)*
> ➔ **Mục `2.1`** *(Vì sao bỏ BCCD → nâng cấp 3 bệnh viện 40,155 ảnh, chia tập 0% rò rỉ & Class Weights)*
> ➔ **Mục `1.2`** *(Đào sâu thuật toán + công thức Physics-DIP v2 & **Demo kéo tham số trực tiếp so sánh v2 vs v1**)*
> ➔ **Mục `2.2`** *(4 thực nghiệm đo đạc định lượng chứng minh v2 thắng v1 cả về chất lượng ảnh lẫn phân loại & FPS)*
> ➔ **Mục `3.1`** *(Chốt cấu trúc 8 chương báo cáo khoa học & chuyển lời mượt sang Luân `1.3, 2.3, 2.4` và Đức `1.4, 1.5, 2.5`)*.

---

## PHẦN 1 — MỤC 1.1: PHÂN TÍCH BÀI TOÁN, ĐẶC ĐIỂM ẢNH ĐẦU VÀO & PIPELINE TỔNG THỂ (20đ | ~1.5 phút)

### 1.1. Lời dẫn mở bài (Nêu rõ bài toán & câu chuyện tiến hóa)
> *"Thưa thầy, em là Lại Trọng Minh Trường, phụ trách các mục 1.1, 1.2, 2.1, 2.2 và khung nội dung báo cáo 3.1. Trước tiên em xin trình bày **Mục 1.1**: phân tích bài toán, đặc điểm ảnh đầu vào và sơ đồ pipeline tổng thể đã chốt của nhóm."*

### 1.2. Bốn đặc điểm cốt lõi của ảnh đầu vào (Đủ 4 ý bắt buộc của barem)
1. **Bài toán & đặc điểm hình thái sinh học 4 dòng Bạch cầu trưởng thành** (nhuộm Giemsa/Wright):
   - **`EOSINOPHIL` (ái toan)**: Nhân thường chia 2 thùy dạng kính râm; bào tương chứa dày đặc **hạt thô kích thước 2–3 px màu đỏ-cam sáng**.
   - **`LYMPHOCYTE` (lympho)**: Kích thước nhỏ nhất; nhân tròn đậm đặc chiếm $>75\%$ diện tích tế bào; viền bào tương xanh nhạt rất mảnh.
   - **`MONOCYTE` (mono)**: **Kích thước lớn nhất** trong 4 dòng; nhân hình hạt đậu/móng ngựa lõm sâu; **bào tương rộng, sáng nhạt màu xám-lam mịn**.
   - **`NEUTROPHIL` (đa nhân trung tính)**: Nhân phân 3–5 thùy nối bằng sợi nhiễm sắc mảnh; bào tương sáng chứa hạt trung tính rất mịn.
2. **Nguồn ảnh & kích thước không đồng nhất**:
   - Đều là ảnh màu 3 kênh `.jpg` (`RGB/BGR uint8`), nhưng kích thước giữa 3 bệnh viện khác hẳn nhau: **PBC Barcelona `360×363`**, **Raabin-WBC `575×575`**, **Matek Munich `400×400`**.
3. **Kênh màu (`RGB` / `HSV` / `CIE-Lab`) & Hiện tượng lệch miền quang học (`Optical Domain Shift`)**:
   - Trên `RGB`, độ sáng và màu thuốc nhuộm bị trộn lẫn. Đo trực tiếp màu trung vị **nền huyết tương** của 3 bệnh viện (Bảng 3.1) cho thấy sự lệch đèn rất lớn:
     - **PBC (Tây Ban Nha)**: RGB `(253.8, 228.5, 204.6)` — nền **vàng-đào ấm** ($b^* = +14.65$).
     - **Raabin (Iran)**: RGB `(215.4, 187.0, 177.0)` — nền **tối, ngả hồng-nâu** ($L^* = 79.02, a^* = +9.10$).
     - **Matek (Đức — Unseen Test)**: RGB `(241.8, 237.9, 236.3)` — nền **trắng lạnh trung tính** ($L^* = 94.41, a^* = +1.07, b^* = +1.36$).
   - Khoảng cách màu trung bình liên bệnh viện trên ảnh gốc lên tới **$\Delta\text{RGB} = 57.85$** (**$\Delta E^*_{ab} = 16.01$**)!
4. **Ràng buộc sinh học của ảnh kính hiển vi**:
   - Vòng **hồng cầu xung quanh (~7–8 µm)** chính là "thước đo vật lý" giúp phân biệt Monocyte (to) với Lymphocyte (nhỏ) → **không được cắt sát bounding box nhân rồi kéo giãn**.
   - Vi hạt bào tương của Eosinophil chỉ rộng **2–3 pixel** → không được lọc mờ quá tay làm bệt hạt, và không được xoay Hue mạnh làm sai màu thuốc nhuộm.

### 1.3. Sơ đồ Pipeline tổng thể chốt (v2)
- **Chiếu hình**: `outputs/figures/02_preprocessing/overall_pipeline_architecture.png` (Hình 4.1) & `outputs/figures/01_eda/crossdomain_domain_comparison.png` (Hình 3.2).
- **Chốt 5 khối mạch lạc**:
  `1. Ảnh đa bệnh viện (40,155 ảnh)` → `2. Tiền xử lý chuẩn vật lý Physics-DIP v2 (Border Clean → Beer–Lambert Plasma WB → Gentle Unsharp → Full-Frame 224×224 + Stain-Aug)` → `3. ResNet50 + CBAM Attention + Class Weights + 3× Flip TTA` → `4. Đánh giá chéo miền Matek (93.11% Acc / 90.09% F1)` → `5. Demo Web Streamlit + Grad-CAM`.

---

## PHẦN 2 — MỤC 2.1: XÂY DỰNG & KHẢO SÁT BỘ DỮ LIỆU CROSS-DOMAIN (20đ | ~1.5 phút)

### 2.1. Câu chuyện vì sao loại bỏ BCCD để lên 3 Bệnh viện độc lập
> *"Tiếp theo em trình bày **Mục 2.1**: xây dựng và khảo sát bộ dữ liệu. Ban đầu nhóm thử nghiệm trên Kaggle BCCD (`12,444` ảnh `320×240`), nhưng phát hiện hai vấn đề nghiêm trọng: (1) bộ này thực chất chỉ nhân bản xoay ~35 lần từ vỏn vẹn **348 tế bào gốc** và có nhiều nhãn sai; (2) khi bổ sung PBC và Raabin rồi chia ngẫu nhiên cùng miền, Validation Accuracy dễ dàng chạm **99.48%** do ảnh quá tương đồng, không phản ánh năng lực thực tế. Do đó nhóm quyết định **loại hoàn toàn BCCD** và thiết lập giao thức **kiểm thử chéo bệnh viện (Cross-Domain External Validation)** với 0% rò rỉ dữ liệu."*

### 2.2. Số liệu chính xác cần nắm chắc (Bảng 3.1 & 3.2)
- **Tổng số ảnh gốc duy nhất**: **40,155 ảnh `.jpg`** từ 3 bệnh viện tại 3 quốc gia:
  1. **PBC Barcelona (Tây Ban Nha — CellaVision DM96)**: `9,080` ảnh (`22.6%`) — *Train + Val*.
  2. **Raabin-WBC (Iran — Olympus CX18 / Zeiss)**: `16,332` ảnh (`40.7%`) — *Train + Val*.
  3. **Matek / Munich AML-LMU (Đức — Nature MI 2019)**: `14,743` ảnh (`36.7%`) — **100% Unseen External Test**.
- **Ánh xạ chuẩn huyết học cho Matek** (`src/eda_multisource.py`):
  `EOS → EOSINOPHIL (424)` | `LYT → LYMPHOCYTE (3,937)` | `MON → MONOCYTE (1,789)` | `NGS + NGB (Segmented & Band Neutrophil) → NEUTROPHIL (8,593)`. Loại bỏ hoàn toàn tế bào non/ung thư blast (`MYO, PMO, MYB, MMZ, MOB, EBO, BAS, LYA, KSC, PMB`).
- **Tỉ lệ chia tập (`random_state = 42`, phân tầng đồng thời theo `source + label`)**:
  - **Train (85% PBC+Raabin)**: **21,600 ảnh** (`EOS 3,555` | `LYM 4,100` | `MON 1,883` | `NEU 12,062`).
  - **Validation (15% PBC+Raabin)**: **3,812 ảnh** (`EOS 628` | `LYM 723` | `MON 332` | `NEU 2,129`).
  - **Unseen External Test (100% Matek)**: **14,743 ảnh** (mô hình chưa từng nhìn thấy 1 ảnh nào của bệnh viện Đức khi train!).
- **Xử lý mất cân bằng lớp bằng Class Weights nghịch đảo tần suất**:
  - Do `NEUTROPHIL` chiếm `55.84%` tập Train (`58.29%` Matek) còn `MONOCYTE` chỉ chiếm `8.72%` tập Train (`EOSINOPHIL` chỉ `2.88%` Matek), nhóm tính trọng số lớp:
  $$w_c = \frac{N_{\text{train}}}{K \cdot N_c}$$
  - Giá trị thực tế đưa vào `CrossEntropyLoss`: **`MONOCYTE = 2.8678`**, **`EOSINOPHIL = 1.5190`**, **`LYMPHOCYTE = 1.3171`**, **`NEUTROPHIL = 0.4477`**.
- **Chiếu hình**: `outputs/figures/01_eda/crossdomain_distribution.png` (Hình 3.1).

---

## PHẦN 3 — MỤC 1.2: ĐÀO SÂU THUẬT TOÁN, CÔNG THỨC PHYSICS-DIP v2 & DEMO SO SÁNH (20đ | ~3.5 phút)

> *"Đây là phần trọng tâm về xử lý ảnh số của em — **Mục 1.2**. Ở bản thử nghiệm v1, khi nhóm áp dụng các kỹ thuật cổ điển quen thuộc là `Bilateral + CLAHE` và `Global Reinhard + cắt ROI`, kết quả trên bệnh viện Matek lại **tụt mạnh** từ `92.76%` xuống `87.70%–88.03%`, đặc biệt F1 lớp `MONOCYTE` rơi thảm từ `77.58%` xuống `60.85%`. Sau khi mổ xẻ bản chất vật lý của ảnh kính hiển vi, nhóm thiết kế lại hoàn toàn thành **Pipeline Physics-DIP v2** gồm 4 bước cốt lõi sau:"*

### 3.1. Bước 1 — Tự động khử viền đen xoay bằng 2 ngưỡng trễ (`auto_clean_borders`)
- **Nó làm gì?** Tự động phát hiện và lấp góc đen tam giác do xoay ảnh hoặc tối góc kính hiển vi (thường gặp trên ảnh thực địa/BCCD), nhưng **đảm bảo 0% tác động lên ảnh sạch** của PBC, Raabin, Matek.
- **Thuật toán & Công thức**:
  1. Chuyển BGR → HSV để tách độ sáng $V$ và sắc độ $H, S$.
  2. Tạo **lá chắn bảo vệ nhân tím** (tránh xóa nhầm nhân bạch cầu nằm sát mép ảnh):
     $$M_{\text{purple}}(x,y) = \mathbb{I}(95 \le H \le 168 \;\land\; S \ge 85 \;\land\; V \ge 40)$$
  3. **Ngưỡng hạt giống (Seed threshold)**: tìm các thành phần liên thông 8-lân cận tối ($V \le 55 \land \neg M_{\text{purple}}$) có tiếp xúc với viền ngoài 2 px và diện tích $\ge 12\text{ px}$.
  4. **Ngưỡng trễ loang viền (Hysteresis Fringe)**: chỉ khi có hạt giống thực sự mới giãn vùng đệm ellipse $19 \times 19$ và loang sang dải viền mờ ($V \le 135$, không phải nhân tím), đóng lỗ `MORPH_CLOSE (7×7)`, giãn nhẹ và **lấp bằng màu nền huyết tương phân vị 75 ($P_{75}$)** của vùng hợp lệ.
- **Lý do chọn**: Ngưỡng đơn thấp ($V \le 25$) để sót viền mờ xám; ngưỡng đơn cao ($V \le 135$) lại ăn nhầm vào nhân bạch cầu tối màu. Cơ chế **2 ngưỡng trễ + lá chắn tím** giải quyết triệt để cả hai lỗi này và chỉ mất **`0.79 ms/ảnh`**.

### 3.2. Bước 2 — Cân bằng trắng nền huyết tương theo Định luật Beer–Lambert (`plasma_white_balance`) ★ TRÁI TIM CỦA v2
- **Nền tảng vật lý quang học (Định luật Beer–Lambert)**:
  Trong kính hiển vi truyền qua, cường độ ánh sáng thu nhận tại tọa độ $(x,y)$ trên kênh màu $c \in \{R, G, B\}$ phụ thuộc vào cường độ đèn chiếu $I_0(c)$ và độ hấp thụ thuốc nhuộm (Optical Density) $A(x,y,c)$:
  $$I(x,y,c) = I_0(c) \cdot \exp\bigl(-A(x,y,c)\bigr)$$
  Tại **vùng nền huyết tương trống**, không có thuốc nhuộm hấp thụ ($A \approx 0$) nên $I(x,y,c) \approx I_0(c)$. Do đó, chỉ cần đo màu tại nền huyết tương là ta ước lượng trực tiếp được **màu đèn kính hiển vi $I_0$** của từng bệnh viện!
- **Cách trích lọc vùng nền huyết tương $M_{\text{bg}}$ (tuyệt đối KHÔNG chạm vào pixel tế bào)**:
  $$M_{\text{bg}} = M_{\text{valid}} \;\land\; \bigl(V \ge P_{80}(V)\bigr) \;\land\; \bigl(S \le \max(P_{35}(S), 35)\bigr)$$
  *(Dự phòng: nếu số pixel thỏa mãn $< 50$, lấy top 15% sáng nhất $V \ge P_{85}(V)$.)*
  Sau đó lấy **trung vị (median)** để chống nhiễu điểm ngoại lai:
  $$I_0(c) = \max\Bigl(\text{median}\bigl(I[M_{\text{bg}}, c]\bigr),\; 30.0\Bigr)$$
- **Công thức hiệu chỉnh ánh sáng (Von Kries / Beer–Lambert Scaling)**:
  Với nền huyết tương tham chiếu chuẩn $I_{\text{ref}} = (238, 232, 228)_{\text{BGR}}$ (tương đương RGB $(228, 232, 238)$), tính hệ số khuếch đại chặn an toàn và pha trộn với `strength = s = 0.85`:
  $$g(c) = \text{clip}\!\left(\frac{I_{\text{ref}}(c)}{I_0(c)},\; 0.75,\; 1.35\right)$$
  $$I_{\text{wb}}(x,y,c) = \text{clip}\Bigl( s \cdot \text{clip}\bigl(I(x,y,c)\cdot g(c),\, 0,\, 255\bigr) + (1 - s) \cdot I(x,y,c),\; 0,\; 255 \Bigr)$$
- **TẠI SAO CHỌN BEER–LAMBERT PLASMA WB & LOẠI BỎ GLOBAL REINHARD (v1)?** *(Câu ăn điểm tuyệt đối!)*
  - **Nhược điểm chí mạng của Global Reinhard (v1)**: Reinhard dùng trung bình $\mu_{\text{src}}$ và độ lệch chuẩn $\sigma_{\text{src}}$ của **toàn bộ khung ảnh** ($c_{\text{norm}} = \frac{c-\mu_{\text{src}}}{\sigma_{\text{src}}}\sigma_{\text{ref}}+\mu_{\text{ref}}$). Khi ảnh chứa một tế bào **Monocyte to chiếm diện tích lớn** (nhân lớn + bào tương rộng), chính tế bào đó kéo tụt $\mu_{\text{src}}$ xuống → Reinhard kéo sáng/đổi tông sai lệch bào tương, và còn kéo cả 3 bệnh viện sang tông vàng chói của PBC ($b^* \approx +14.7$, xem Bảng 5.2) → làm **F1 Monocyte tụt xuống 60.85%**!
  - **Ưu điểm của Beer–Lambert Plasma WB (v2)**: Chỉ đo $I_0$ trên **nền huyết tương trống**, độc lập 100% với kích thước tế bào bên trong; phép nhân tuyến tính theo từng kênh bảo toàn nguyên vẹn tỷ số hấp thụ quang học $A = -\ln(I/I_0)$, đưa cả 3 bệnh viện hội tụ về cùng nền trắng trung tính $a^* \approx 0, b^* \approx 0$ ($\Delta E^*_{ab}$ giảm **79.6%**: từ `16.01 → 3.27`) và giữ nguyên độ sáng sinh học bào tương Monocyte!

### 3.3. Bước 3 — Làm nét nhẹ vi hạt bào tương (`gentle_unsharp_mask`)
- **Công thức toán học**:
  $$I_{\text{sharp}} = \text{clip}\Bigl( (1 + \alpha)\,I_{\text{wb}} - \alpha\,(G_\sigma * I_{\text{wb}}),\; 0,\; 255 \Bigr)$$
  với **$\sigma = 1.0$, $\alpha = 0.35$** (thời gian chạy chỉ **`0.41 ms/ảnh`**).
- **Lý do chọn thay vì `Bilateral Filter` và `CLAHE` (v1)**:
  - `Bilateral Filter` làm mịn các cấu trúc nhỏ nên dễ xóa mất **vi hạt bào tương 2–3 px** (đặc trưng sinh học của Eosinophil).
  - `CLAHE` (cân bằng cục bộ 8×8) đẩy mạnh độ tương phản cục bộ trên vùng nền huyết tương phẳng, làm **tối nền** và **nổ nhiễu hạt** (`SSIM` rớt xuống `0.8472`, `RMS` tăng vọt `+12.58`, xem Hình 4.3).
  - Ngược lại, `Gentle Unsharp` chỉ tăng biên tần số cao tại chỗ có gradient mạnh (bờ nhân và hạt đỏ-cam), còn nền huyết tương phẳng có $(I - G_\sigma * I) \approx 0$ nên không bị tối hay nhiễu (`SSIM = 0.9885`), góp phần đẩy **Eosinophil F1 lên tới `96.64%`**!

### 3.4. Bước 4 — Resize giữ trọn ngữ cảnh toàn khung `224×224` & `Stain-Aware Augmentation`
- **Nội suy thích ứng**:
  - Thu nhỏ (`360×363`, `400×400`, `575×575 → 224×224`): dùng **`INTER_AREA`** (lấy trung bình theo diện tích vùng pixel nguồn) để chống răng cưa (*aliasing*) và không làm vỡ vi hạt, vượt trội `INTER_NEAREST` (xem Hình 4.4).
  - Phóng to (`< 224 px`): dùng **`INTER_CUBIC`** (nội suy bậc ba trên lưới $4 \times 4$).
- **Lý do giữ toàn khung `224×224` thay vì cắt ROI chặt (v1)**:
  1. Giữ nguyên **vòng hồng cầu xung quanh (~7–8 µm)** làm thước đo kích thước vật lý phân biệt Monocyte (to) vs Lymphocyte (nhỏ).
  2. Tránh lỗi cắt lệch tâm khi bước phân đoạn tự động gặp ảnh khó ở bệnh viện lạ.
- **Bộ `Stain-Aware Augmentation` (`STAIN_TF`)**:
  - `RandomHorizontalFlip(0.5)`, `RandomVerticalFlip(0.5)`, `RandomRotation(±20°)`: tế bào máu bất biến xoay/lật.
  - `ColorJitter(brightness=0.18, contrast=0.18, saturation=0.18, hue=0.04)`: mô phỏng sai lệch nồng độ thuốc nhuộm thực tế giữa các lab mà **khóa chặt `hue ≤ 0.04`** để không biến màu hạt đỏ-cam Eosinophil sang màu sai y khoa (đối chứng trực quan ở Hình 4.4D).

### 3.5. 🎬 KỊCH BẢN DEMO TRỰC TIẾP TRƯỚC GIẢNG VIÊN (~2 phút)
Mở terminal chạy lệnh chuẩn bị sẵn:
```bash
source .venv/bin/activate
python docs/baocaochoTruong/demo_physics_dip_truong.py
```
**Thao tác trình diễn 4 bước ngắn gọn, cực kỳ thuyết phục:**
1. **Bước 1 (Chứng minh Domain Shift & Beer–Lambert WB)**: Chọn `Raabin` + `MONOCYTE`. Chỉ vào **Ô 1** (nền tối hồng nâu RGB `231, 189, 173`) và **Ô 2** (mặt nạ màu xanh ngọc chỉ lấy đúng nền huyết tương trống, không dính tế bào). Kéo thanh trượt **`WB s`** từ **`0.00 → 0.85`** → thầy thấy ngay **Ô 3** chuyển nền về trắng trung tính `~(228, 224, 224)` trong khi nhân & bào tương vẫn cực tự nhiên!
2. **Bước 2 (Chứng minh v2 vượt v1 ngay trên cùng 1 màn hình)**: So trực tiếp **Ô 3 (`v2 Physics-DIP ★`)** với **Ô 4 (`v1 Basic Bilateral+CLAHE`)** và **Ô 5 (`v1 Adaptive Reinhard+CLAHE`)**: chỉ rõ `SSIM` của v2 đạt `~0.98–0.99` còn v1 CLAHE tụt xuống `~0.85`, và **Ô 6 (Histogram kênh L\*)** cho thấy CLAHE kéo tụt đỉnh sáng nền xuống làm tối ảnh, còn v2 giữ nguyên hình dạng phân bố sáng!
3. **Bước 3 (Chuyển bệnh viện & dòng tế bào)**: Bấm chọn `Matek` + `EOSINOPHIL`, kéo nhẹ thanh **`Unsharp α`** từ `0.0 → 0.35 → 1.0` để minh họa vì sao chọn **`α = 0.35`** (đủ sắc nét vi hạt đỏ-cam mà chưa bị gai nhiễu như `α = 1.0`).
4. **Bước 4 (Nếu thầy muốn xem dự đoán trên App nhóm)**: Chuyển sang tab Streamlit (`streamlit run app/streamlit_app.py`), chọn 1 ảnh Matek → cho thấy Bậc 3b ★ dự đoán chính xác kèm **Grad-CAM** khóa chặt vào đúng tế bào bạch cầu.

---

## PHẦN 4 — MỤC 2.2: THỰC NGHIỆM & THU THẬP HỆ THỐNG ĐỘ ĐO ĐỊNH LƯỢNG (25đ | ~2 phút)

> *"Tiếp theo em trình bày **Mục 2.2**: toàn bộ hệ thống thực nghiệm định lượng gồm 4 nhóm thí nghiệm (`Exp A–D`) được chạy tự động bằng `src/evaluate_experiments.py` trên dữ liệu và trọng số thật của bộ v2."*

### 4.1. Exp A — Định lượng Chất lượng Tiền xử lý trên 600 ảnh (200 PBC + 200 Raabin + 200 Matek)
- **Chiếu**: Bảng 5.1, Bảng 5.2 & Hình `outputs/figures/06_evaluation_2_2/exp_2_2_preprocessing_metrics.png`.
- **3 con số vàng phải đọc thuộc**:
  1. **Độ lệch màu liên bệnh viện $\Delta E^*_{ab}$**: Raw **`16.01`** → v1 Basic CLAHE `13.15` → v1 Reinhard `3.80` → **v2 Physics-DIP ★ giảm xuống chỉ còn `3.27`** (**giảm 79.6%** sự lệch miền ánh sáng!).
  2. **Độ bảo toàn cấu trúc `SSIM` & `PSNR`**: v1 CLAHE chỉ `0.8472` (`20.05 dB`), v1 Reinhard `0.8826` (`19.67 dB`), còn **v2 Physics-DIP ★ giữ vững `SSIM = 0.9885` và `PSNR = 24.16 dB`**!
  3. **Kiểm soát nhiễu nền (`Entropy` & `RMS Contrast`)**: v1 CLAHE đẩy `RMS` vọt `+12.58` (khuếch đại nhiễu nền), còn **v2 chỉ tăng nhẹ `+0.0735 bits Entropy` và `+1.51 RMS`** (tăng nét đúng vùng hạt).

### 4.2. Exp B — Hiệu năng Phân loại Chính thức 4 Mô hình Chốt trên 14,743 ảnh Unseen Matek
- **Chiếu**: Bảng 5.3 & Hình `crossdomain_4stages_progression.png`, `exp_2_2_per_class_f1_comparison.png`.
- **Bảng số liệu thuộc lòng**:

| Bậc | Mô hình chốt | Val Acc (PBC+Raabin) | Matek Test Acc | Macro-F1 | EOS F1 | MON F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **1a** | ML Raw (`HistGB`, 346-feat) | 86.73% | 31.85% | 23.89% | 1.66% | 18.93% |
| **1b** | `ResNet50` Ảnh gốc (Raw) | 99.48% | 91.34% | 87.25% | 89.85% | 73.86% |
| **2** | `ResNet50` Physics-DIP (Tham chiếu) | 99.48% | 90.86% | 86.34% | 90.70% | 69.46% |
| **3b ★** | **`ResNet50+CBAM` (Physics-DIP + Stain-Aug + 3× TTA)** | **99.45%** | **93.11%** | **90.09%** | **96.64%** | **74.95%** |

- **Điểm nhấn phân tích**:
  - ML cổ điển (Bậc 1a) sụp đổ từ `86.73% → 31.85%` khi sang bệnh viện Đức.
  - **Bậc 3b ★** vượt trội Bậc 1b Raw **`+1.77%` Accuracy**, **`+2.84%` Macro-F1**, đặc biệt **`EOSINOPHIL F1` nhảy vọt `+6.79%` (`89.85% → 96.64%`)**, và bảo toàn tốt `MONOCYTE` (`74.95%` so với cú sụt `60.85%` ở v1!).

### 4.3. Exp C — Đánh giá ROC-AUC & Precision–Recall AP (800 ảnh Matek phân tầng 200/lớp)
- **Chiếu**: Bảng 5.4 & Hình `outputs/figures/06_evaluation_2_2/exp_2_2_roc_pr_curves_v2.png`.
- **Con số chốt**: Trên tập cân bằng 4 lớp, **Bậc 3b ★** đạt **`Sample Acc = 92.12%`** (vượt Bậc 1b Raw `88.62%` tới **`+3.50%`**!) và **`Macro ROC-AUC = 0.9709`** cao nhất cả 4 mô hình (`EOS AUC = 0.9916`, `NEU AUC = 0.9950`, `LYM AUC = 0.9768`, `MON AUC = 0.9201`), `Macro PR-AP = 0.9320`.

### 4.4. Exp D — Benchmark Tốc độ Xử lý Thực tế (Latency ms/ảnh & FPS trên CPU)
- **Chiếu**: Bảng 5.5 & Hình `outputs/figures/06_evaluation_2_2/exp_2_2_latency_fps_v2.png`.
- **Con số chốt**:
  - **Toàn bộ chuỗi `Full Physics-DIP v2`**: chỉ tốn **`10.93 ms/ảnh` (`91.47 FPS`)** trên CPU (`Auto Border Clean 0.79 ms` + `Beer–Lambert WB 7.77 ms` + `Gentle Unsharp 0.41 ms`) — chi phí tiền xử lý cực nhẹ!
  - **Chi phí thêm của khối `CBAM`**: so sánh Bậc 2 (`73.33 ms`) với Bậc 3b Single-Pass (`74.12 ms` — `13.49 FPS`) chỉ cộng thêm đúng **`0.79 ms`**!
  - **Bậc 3b ★ đầy đủ `3× Flip TTA`**: **`195.13 ms/ảnh` (`5.12 FPS`)** trên CPU thuần (~0.2 giây/ảnh, hoàn toàn mượt cho ứng dụng hỗ trợ chẩn đoán lâm sàng!).

---

## PHẦN 5 — MỤC 3.1: BÁO CÁO CHUẨN KHOA HỌC 8 CHƯƠNG & CHUYỂN LỜI (25đ | ~30 giây)

> *"Cuối cùng ở **Mục 3.1**, em đã xây dựng hoàn chỉnh khung và nội dung khoa học của báo cáo `docs/BaoCao_DoAn_XuLyAnhSo.docx` bám đúng 8 chương bắt buộc của môn học, chuẩn canh lề/font/trích dẫn IEEE, đầy đủ công thức toán học, giả mã thuật toán, bảng số liệu thực nghiệm và bộ hình minh họa 300 DPI cho toàn bộ luồng Cross-Domain v2. Tiếp theo em xin mời bạn **Luân** trình bày chi tiết kiến trúc mô hình `ResNet50+CBAM`, phân tích lỗi và đối sánh baseline (`1.3, 2.3, 2.4`), và bạn **Đức** trình bày cải tiến, kiểm thử độ bền vững và demo ứng dụng (`1.4, 1.5, 2.5`)."*

---

## 🔥 NGÂN HÀNG 12 CÂU HỎI VẤN ĐÁP KHÓ TỪ GIẢNG VIÊN & CÁCH TRẢ LỜI GỌN SẮC

1. **Hỏi**: *"Tại sao bản v1 dùng `CLAHE` và `Reinhard` lại tụt điểm trên Matek, còn bản v2 dùng `Beer–Lambert Plasma WB` lại tăng điểm?"*
   - **Trả lời**: *"Dạ có 2 lý do định lượng rất rõ trong Exp A ạ: (1) `Reinhard` chuẩn hóa bằng trung bình toàn ảnh nên khi gặp tế bào `MONOCYTE` to chiếm khung hình, nó bị chính tế bào kéo lệch thống kê và đẩy nền sang tông vàng của PBC ($b^* \approx +14.7$), làm `MONOCYTE F1` rơi xuống `60.85%`; (2) `CLAHE` làm tối nền và đẩy nhiễu (`SSIM` tụt còn `0.8472`). Ngược lại, `Beer–Lambert WB` chỉ lấy mẫu top-20% nền huyết tương trống nên giảm $\Delta E^*_{ab}$ liên bệnh viện từ `16.01` xuống `3.27` mà vẫn giữ `SSIM = 0.9885` và bảo toàn sáng bào tương `MONOCYTE` (`74.95%` F1)."*

2. **Hỏi**: *"Tại sao Bậc 2 (`ResNet50 Physics-DIP`: `90.86%`) lại thấp hơn nhẹ Bậc 1b (`ResNet50 Raw`: `91.34%`), nhưng sang Bậc 3b (`ResNet50+CBAM Physics-DIP + Stain-Aug + TTA`) lại nhảy vọt lên `93.11%`?"*
   - **Trả lời**: *"Dạ khi chỉ chạy `Physics-DIP` cố định trên `ResNet50` thường với augmentation cơ bản (`BASIC_TF`), ánh sáng tập Train PBC+Raabin trở nên rất đồng đều khiến mạng CNN thường hơi quá khớp vào tông màu chuẩn đó (Val Acc tới `99.48%`) và hơi cứng nhắc với phần lệch màu còn sót lại (`ΔE*ab = 3.27`) ở bệnh viện Đức; đặc biệt Bậc 2 đã tăng `EOS F1` từ `89.85% → 90.70%`. Khi kết hợp thêm `Stain-Aug` (tạo biến thiên thuốc nhuộm nhẹ quanh nền chuẩn), `CBAM` (khóa chú ý vào tế bào, bỏ qua nền) và `3× TTA`, ba yếu tố cộng hưởng giúp `Accuracy` bật lên `93.11%`, `Macro-F1` tăng `+2.84%` lên `90.09%` và `EOS F1` đạt `96.64%` ạ."*

3. **Hỏi**: *"Tại sao chọn ngưỡng nền huyết tương là `V >= P80` và `S <= max(P35, 35)` mà không lấy pixel trắng nhất (`max(I)`)?"*
   - **Trả lời**: *"Dạ nếu lấy `max(I)` (white-patch) thì chỉ cần vài pixel nhiễu bão hòa `(255, 255, 255)` hoặc bóng sáng lóe sẽ làm ước lượng $I_0$ sai lệch hoàn toàn. Lấy giao của top 20% điểm sáng nhất (`V >= P80`) và ít bão hòa nhất (`S <= max(P35, 35)`) rồi tính **trung vị (median)** giúp loại bỏ hoàn toàn hồng cầu, bạch cầu và điểm lóe, đảm bảo đo đúng màu đèn nền huyết tương ạ."*

4. **Hỏi**: *"Hệ số chặn `gain ∈ [0.75, 1.35]` và hệ số pha trộn `strength = 0.85` trong `plasma_white_balance` có tác dụng gì?"*
   - **Trả lời**: *"Dạ nếu gặp ảnh quá tối hoặc quá chói mà không chặn `gain`, phép nhân có thể phóng đại nhiễu cảm biến lên gấp 2–3 lần hoặc cắt trắng (clipping) mất chi tiết; chặn trong `[0.75, 1.35]` giữ cân bằng an toàn. Còn `strength = 0.85` giữ lại 15% sắc thái gốc giúp ảnh chuyển đổi mượt và không làm gắt tương phản các hạt màu cam của Eosinophil ạ."*

5. **Hỏi**: *"Tại sao lại dùng `Gentle Unsharp Masking (σ = 1.0, α = 0.35)` mà không dùng bộ lọc `Laplacian` hay `High-pass FFT`?"*
   - **Trả lời**: *"Dạ đạo hàm bậc hai `Laplacian` rất nhạy với nhiễu hạt ở nền huyết tương, còn lọc tần số cao `FFT` có chi phí cao hơn trên ảnh nhỏ và dễ tạo hiệu ứng gợn sóng `ringing` quanh biên nhân. `Unsharp Masking` với `σ = 1.0, α = 0.35` chỉ nhấn nhẹ dải vi hạt 2–3 px, giữ `SSIM = 0.9885` và chạy cực nhanh chỉ `0.41 ms/ảnh` ạ."*

6. **Hỏi**: *"Tại sao trong v2 không dùng `Bilateral Filter` trước khi đưa vào CNN như v1?"*
   - **Trả lời**: *"Dạ `Bilateral Filter` tốt khi làm sạch nền cho bước phân đoạn Otsu/Watershed cổ điển, nhưng khi đưa vào CNN nó lại có nhược điểm làm mịn bệt các vi hạt bào tương 2–3 px (như bảng Exp A cho thấy `Entropy Gain` bị âm `-0.0535 bits`) và tốn nhiều thời gian hơn. Bỏ `Bilateral` và thay bằng `Gentle Unsharp` giữ trọn tín hiệu vi hạt giúp `EOSINOPHIL F1` đạt `96.64%` ạ."*

7. **Hỏi**: *"Tại sao giữ toàn khung `224×224` thay vì phân đoạn cắt sát khung nhân (ROI crop)?"*
   - **Trả lời**: *"Dạ có 2 lý do ạ: (1) Nếu cắt sát tế bào rồi phóng lên `224×224`, tế bào nhỏ như `Lymphocyte` sẽ to ngang `Monocyte`, làm mất tiêu chí kích thước tương đối so với vòng hồng cầu (~7–8 µm) xung quanh; (2) Khi sang bệnh viện lạ có màu thuốc nhuộm khác, cắt ROI phụ thuộc vào phân đoạn có thể cắt lệch tâm tế bào. Giữ toàn khung kết hợp `CBAM Spatial Attention` để mạng tự tập trung vào tế bào trung tâm vừa an toàn vừa bảo toàn tỉ lệ kích thước vật lý ạ."*

8. **Hỏi**: *"Tại sao không dùng `INTER_NEAREST` hay `INTER_LINEAR` khi resize ảnh Raabin `575×575` về `224×224`?"*
   - **Trả lời**: *"Dạ vì thu nhỏ hơn 2.5 lần mà dùng `INTER_NEAREST` sẽ bỏ qua hơn 80% pixel gốc gây răng cưa (`aliasing`) và vỡ vi hạt bào tương; `INTER_AREA` tính trung bình trọng số trên toàn bộ vùng pixel nguồn ánh xạ vào từng pixel đích nên chống aliasing tốt nhất khi thu nhỏ ạ."*

9. **Hỏi**: *"Trong `Stain-Aug`, tại sao lại giới hạn `hue = 0.04` mà không tăng lên `0.2–0.3` cho mô hình đa dạng hơn?"*
   - **Trả lời**: *"Dạ khác với ảnh tự nhiên (con mèo đổi màu vẫn là con mèo), trong huyết học màu sắc thuốc nhuộm Giemsa mang ngữ nghĩa sinh học trực tiếp: hạt bào tương màu đỏ-cam là đặc hiệu của `Eosinophil`, còn màu xám-lam là của `Monocyte`. Đổi `Hue` quá mạnh sẽ phá hủy nhãn sinh học (như Hình 4.4D minh họa), nên chỉ cho phép dao động rất nhỏ `±0.04` mô phỏng sai số pH thuốc nhuộm thực tế ạ."*

10. **Hỏi**: *"Tại sao tập Test Matek có `Accuracy = 93.11%` nhưng `Macro-F1 = 90.09%`, và tại sao em phải nhấn mạnh cả hai chỉ số?"*
    - **Trả lời**: *"Dạ vì tập Matek mất cân bằng rất mạnh theo tỉ lệ lâm sàng tự nhiên: `Neutrophil` chiếm tới `58.29%` (8,593 ảnh, F1 `97.56%`) trong khi `Monocyte` chỉ chiếm `12.13%` (F1 `74.95%`) và `Eosinophil` chỉ `2.88%` (424 ảnh). Nếu chỉ nhìn Accuracy thì lớp đa số sẽ che lấp lỗi ở lớp thiểu số; báo cáo đồng thời `Macro-F1 = 90.09%` và `Macro ROC-AUC = 0.9709` giúp đánh giá công bằng cả 4 dòng tế bào ạ."*

11. **Hỏi**: *"Chi phí tính toán của tiền xử lý `Physics-DIP v2` và `3× TTA` có làm chậm ứng dụng thực tế không?"*
    - **Trả lời**: *"Dạ theo Exp D trên CPU thuần không GPU: toàn bộ chuỗi `Physics-DIP v2` chỉ mất **`10.93 ms/ảnh`** (`91.47 FPS`), chiếm chưa tới 15% thời gian của `ResNet50+CBAM` Single-Pass (`74.12 ms`, `13.49 FPS`). Ngay cả khi bật đầy đủ `3× Flip TTA` độ chính xác cao nhất, thời gian xử lý cũng chỉ **`195.13 ms/ảnh`** (`5.12 FPS`, tức ~0.2 giây/ảnh), hoàn toàn đáp ứng mượt cho bác sĩ/kỹ thuật viên soi lam máu trên ứng dụng web ạ."*

12. **Hỏi**: *"Trong thực nghiệm Exp C, vì sao em chọn đánh giá ROC/PR trên 800 ảnh Matek phân tầng (200 ảnh/lớp) thay vì chạy lại toàn bộ 14,743 ảnh?"*
    - **Trả lời**: *"Dạ bảng độ đo chính thức Accuracy/Precision/Recall/Macro-F1 và ma trận nhầm lẫn (Exp B) đã chạy đủ 100% trên toàn bộ **14,743 ảnh Matek** trên GPU Colab (`colab_crossdomain_4stages_metrics.json`). Ở Exp C trên máy cục bộ CPU, lấy mẫu phân tầng cân bằng **200 ảnh/lớp (800 ảnh)** đã bao phủ gần **50% toàn bộ lớp Eosinophil của Matek (200/424)** nên ước lượng đường cong ROC/PR rất sát thực tế; đồng thời script `src/evaluate_experiments.py` đã thiết kế sẵn cờ `--full` để chạy toàn bộ 14,743 ảnh bất cứ lúc nào trên GPU ạ."*
