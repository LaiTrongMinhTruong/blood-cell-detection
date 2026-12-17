# MỤC 2.3: PHÂN TÍCH KẾT QUẢ ĐỊNH LƯỢNG VÀ ĐỊNH TÍNH (MA TRẬN NHẦM LẪN, MINH HỌA ĐÚNG/SAI VÀ PHÂN TÍCH NGUYÊN NHÂN THẤT BẠI)

*(Tài liệu báo cáo học thuật chuẩn đưa vào Word – Đồ án cuối kỳ môn Xử lý ảnh số: Nhận diện và Phát hiện Tế bào máu – Blood Cell Detection)*

---

## 2.3.1. Phân tích định lượng qua Ma trận nhầm lẫn (Confusion Matrix Analysis)

Dựa trên kết quả dự đoán thật trên toàn bộ **2.487 ảnh kiểm thử độc lập**, script `src/error_analysis.py` đã xuất bộ 4 ma trận nhầm lẫn đối chiếu trực tiếp giữa **Pipeline Gốc tốt nhất (`Baseline_OrigDIP_SVM`)** và **Pipeline Cải tiến 1.4 (`Improved_1.4_HistGB`)** tại `outputs/figures/07_error_analysis_2_3/cm_comparison_baseline_vs_improved.png`.

**Bảng 2.7.** *Ma trận nhầm lẫn dạng số lượng mẫu của Pipeline Cải tiến 1.4 (trong ngoặc là số mẫu của Pipeline Gốc)*

| Thực tế \ Dự đoán | EOSINOPHIL | LYMPHOCYTE | MONOCYTE | NEUTROPHIL | Tổng mẫu | Recall Gốc $\rightarrow$ Cải tiến |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EOSINOPHIL** | **537** *(406)* | 1 *(63)* | **0** *(52)* | 85 *(102)* | 623 | 65.2% $\rightarrow$ **86.2%** (+21.0%) |
| **LYMPHOCYTE** | 3 *(38)* | **616** *(476)* | **0** *(3)* | 1 *(103)* | 620 | 76.8% $\rightarrow$ **99.4%** (+22.6%) |
| **MONOCYTE** | 1 *(114)* | **0** *(5)* | **588** *(346)* | 31 *(155)* | 620 | 55.8% $\rightarrow$ **94.8%** (+39.0%) |
| **NEUTROPHIL** | 32 *(94)* | **0** *(17)* | **0** *(8)* | **592** *(505)* | 624 | 80.9% $\rightarrow$ **94.9%** (+14.0%) |

**Các phát hiện định lượng nổi bật từ Ma trận nhầm lẫn:**
1. **Xóa sổ 79.6% tổng số ca phân loại sai:** Tổng số lỗi trên tập Test giảm ngoạn mục từ **754 lỗi** (Pipeline Gốc) xuống chỉ còn **154 lỗi** (Cải tiến 1.4), tương đương **loại bỏ 600 ca dự đoán sai**.
2. **Độ chính xác dương tính (Precision) đạt `100.00%` ở lớp `MONOCYTE` và `99.84%` ở lớp `LYMPHOCYTE`:** Toàn bộ 588 mẫu được mô hình gán nhãn `MONOCYTE` đều đúng 100% (0 ca báo động giả từ 3 lớp kia tràn sang Monocyte!), đồng thời Recall của `MONOCYTE` tăng vọt **+39.0%** (từ `55.8%` lên **`94.8%`**). Trong khi ở cả mô hình `ResNet50_CLAHE_ROI` gốc trên GPU vẫn còn tới `153` ca `MONOCYTE → NEUTROPHIL`, Cải tiến 1.4 đã kéo con số này xuống chỉ còn **`31` ca** nhờ đặc trưng **Độ lõm hạt đậu (Concavity)**, **Độ thô chất nhiễm sắc nội nhân** và **Chỉ số bào tương xám-lam**.
3. **Cấu trúc sai số còn lại tập trung vào 3 cặp lớp hạt/đa thùy (chiếm 96.10% tổng số lỗi):**

**Bảng 2.8.** *Thống kê toàn bộ các cặp nhầm lẫn còn lại trên 2.487 ảnh Test (`table_top_confused_pairs.csv`)*

| Hạng | Nhãn Thực tế | Nhãn Dự đoán | Số ca lỗi | Tỉ trọng trên tổng lỗi (%) | Độ tin cậy TB khi sai |
| :---: | :--- | :--- | :---: | :---: | :---: |
| 1 | `EOSINOPHIL` | `NEUTROPHIL` | **85** | **55.19%** | 0.9099 |
| 2 | `NEUTROPHIL` | `EOSINOPHIL` | **32** | **20.78%** | 0.9104 |
| 3 | `MONOCYTE` | `NEUTROPHIL` | **31** | **20.13%** | 0.7618 |
| 4 | `LYMPHOCYTE` | `EOSINOPHIL` | 3 | 1.95% | 0.6096 |
| 5 | `EOSINOPHIL` | `LYMPHOCYTE` | 1 | 0.65% | 0.4877 |
| 6 | `MONOCYTE` | `EOSINOPHIL` | 1 | 0.65% | 0.4891 |
| 7 | `LYMPHOCYTE` | `NEUTROPHIL` | 1 | 0.65% | 0.5389 |

**Phân tích phân bố độ tin cậy (`confidence_and_error_rate_2_3.png`):**
- Trên **2.333 ca dự đoán Đúng**, độ tin cậy trung bình đạt **0.979** (rất sắc nét gần 1.0).
- Trên **154 ca dự đoán Sai**, độ tin cậy trung bình thấp hơn ở mức **0.866**; các lỗi lẻ tẻ giữa Lymphocyte/Monocyte đều có độ tin cậy rất thấp (`0.48–0.61`, sát ngưỡng lưỡng lự), trong khi hai cặp bạch cầu hạt (`EOSINOPHIL ↔ NEUTROPHIL`) có độ tin cậy cao hơn do hình thái nhân 2–3 thùy giống hệt nhau khi phần bào tương bị cắt khuyết ở mép ảnh.
- Tỉ lệ lỗi theo từng dòng bạch cầu giảm xuống mức rất thấp: **`LYMPHOCYTE` = 0.65%**, **`NEUTROPHIL` = 5.13%**, **`MONOCYTE` = 5.16%**, **`EOSINOPHIL` = 13.80%**.

---

## 2.3.2. Phân tích định tính các trường hợp dự đoán ĐÚNG tiêu biểu

Hình minh họa 300 DPI `outputs/figures/07_error_analysis_2_3/qualitative_correct_cases_2_3.png` trình bày 12 mẫu Test dự đoán đúng (3 mẫu/lớp) kèm mặt nạ Song vùng Nhân (xanh lá) và Vành Bào tương Nội vi lọc huyết tương (cam đỏ):
- **EOSINOPHIL:** Mặt nạ nhân tách gọn cấu trúc nhân 2 thùy hình kính mắt, còn vành bào tương nội vi ôm khít lớp hạt ái toan đỏ cam mà không tràn ra vùng huyết tương trắng xung quanh.
- **LYMPHOCYTE:** Mặt nạ bào tương nội vi bám chính xác vào phần viền bào tương mỏng hình liềm của tế bào lympho, kết hợp với tỉ lệ kích thước nhỏ được bảo toàn bởi Fixed-Scale ROI giúp đạt F1 gần tuyệt đối (`99.60%`).
- **MONOCYTE:** Mặt nạ nhân giữ nguyên vẹn hõm khuyết sâu hình hạt đậu/móng ngựa và diện tích lớn đặc trưng, giúp phân biệt sắc nét với Neutrophil.
- **NEUTROPHIL:** Nhân chia 3–4 thùy có độ tương phản chất nhiễm sắc cao, vành bào tương nội vi trung tính không bị hồng cầu ở xa làm nhiễu.

---

## 2.3.3. Phân tích định tính các trường hợp dự đoán SAI và Chẩn đoán nguyên nhân gốc rễ (Failure Analysis)

Toàn bộ **154 mẫu dự đoán sai** trên tập Test được `src/error_analysis.py` đo đạc và phân loại tự động vào 4 nhóm nguyên nhân gốc rễ định lượng (`table_failure_root_causes.csv`), đồng thời trực quan hóa trên lưới 10 mẫu thất bại tiêu biểu (`outputs/figures/07_error_analysis_2_3/qualitative_failure_cases_2_3.png`).

**Bảng 2.9.** *Phân loại định lượng nguyên nhân gốc rễ trên toàn bộ 154 ca dự đoán sai (Tập Test)*

| Nhóm Nguyên nhân gốc rễ (Failure Root Cause) | Số ca lỗi | Tỉ lệ (%) | Cơ chế gây lỗi dưới góc nhìn Xử lý ảnh số & Huyết học |
| :--- | :---: | :---: | :--- |
| **1. Tế bào sát mép ảnh / Viền xoay lớn** | **121** | **78.57%** | Trọng tâm tế bào nằm cách rìa khung ảnh $< 40\,\text{px}$ hoặc diện tích góc xoay đen $> 14\%$. Phần bào tương chứa hạt đặc hiệu hoặc một thùy nhân của tế bào đã bị **cắt mất khỏi khung hình** trong quá trình tạo ảnh xoay offline của bộ dữ liệu Kaggle `TEST`. Khi Eosinophil bị cắt mất phần bào tương chứa hạt đỏ cam ở mép ảnh, phần nhân 2–3 thùy còn lại không thể phân biệt được với Neutrophil. |
| **2. Biến thiên ánh sáng / Màu nhuộm bất thường** | **16** | **10.39%** | Ảnh quá tối/quá sáng ($V < 115$ hoặc $V > 225$) hoặc thuốc nhuộm Giemsa quá nhạt ($S < 28$), làm suy giảm độ phân tách kênh màu $a^*, b^*$ giữa hạt ái toan và bào tương trung tính. |
| **3. Lỗi phân đoạn / Nhân nhuộm quá nhạt** | **13** | **8.44%** | Diện tích mặt nạ nhân thu được $< 450\,\text{px}^2$ do tế bào bị cắt gần hết ở rìa khung hình hoặc tế bào bị dập vỡ khi kéo lam máu (smudge cell). |
| **4. Chồng lấn hình thái học tự nhiên (Huyết học)** | **4** | **2.60%** | Chỉ còn **4/2.487 mẫu (0.16% toàn tập Test)** là các ca tế bào nằm trọn giữa ảnh, phân đoạn sạch nhưng vẫn nhầm lẫn do hình thái chuyển tiếp tự nhiên (ví dụ hồng cầu dính chặt lên màng Neutrophil hoặc Monocyte dạng chuyển tiếp). |
| **Tổng cộng** | **154** | **100.00%** | — |

**Đối chiếu trực quan trên hình `qualitative_failure_cases_2_3.png`:**
- **Hàng 1, Cột 1–2 (`EOSINOPHIL → NEUTROPHIL`) và Hàng 3, Cột 1 (`EOSINOPHIL → LYMPHOCYTE`):** Ảnh thực tế cho thấy bạch cầu nằm sát rìa phải/góc trên khung ảnh, gần một nửa tế bào và phần lớn bào tương bị cắt cụt ngoài biên ảnh.
- **Hàng 2, Cột 1–2 (`MONOCYTE → NEUTROPHIL`):** Tế bào Monocyte bị cắt ngang ở mép dưới cùng khung ảnh khiến hõm hạt đậu bị khuyết, diện tích nhân còn lại thu nhỏ tương đương kích thước Neutrophil.
- **Hàng 1, Cột 3–4 (`NEUTROPHIL → EOSINOPHIL`):** Đám hồng cầu xếp chồng (rouleaux) ép sát trực tiếp vào màng nhân Neutrophil ở khoảng cách $< 10\,\text{px}$, lọt vào cả vành bào tương nội vi làm tăng chỉ số đỏ $a^*$.
- **Hàng 2, Cột 3–4 (`LYMPHOCYTE → EOSINOPHIL`, độ tin cậy thấp 58.1% – 66.8%):** Tế bào nằm sát mép trên của khung xoay và có đuôi bào tương kéo dài dính hồng cầu kế cận.

---

## 2.3.4. Hướng cải thiện từ Failure Analysis và Kết luận Mục 2.3

Kết quả chỉ còn **4 ca lỗi chồng lấn hình thái thuần túy** trên tổng số 2.487 ảnh (trong khi **121/154 ca lỗi = 78.57%** xuất phát từ việc tế bào bị cắt khuyết ở rìa ảnh xoay của Kaggle) dẫn tới hai giải pháp ứng dụng rất thực tiễn:
1. **Cơ chế Kiểm soát Chất lượng Khung chụp (Edge-Clipping Quality Gate):** Tự động gắn cờ cảnh báo *"Tế bào bị khuyết tại biên khung kính hiển vi – yêu cầu căn chỉnh lại vùng soi"* khi trọng tâm $(c_x, c_y)$ nằm cách mép ảnh $< 35\,\text{px}$ hoặc mặt nạ nhân chạm biên $\partial\Omega_{\text{valid}}$, giúp loại bỏ gần 80% nguy cơ kết luận sai trong thực hành lâm sàng.
2. **Chuẩn hóa màu thuốc nhuộm Giemsa (Macenko Stain Normalization) & Ngưỡng từ chối (`Confidence < 0.70`):** Đưa các ca màu nhuộm bất thường hoặc độ tin cậy thấp sang chế độ bác sĩ/kỹ thuật viên duyệt lại.

**Kết luận Mục 2.3:** Sự liên kết chặt chẽ từ thiết kế thuật toán (**Mục 1.4**) $\rightarrow$ đo lường định lượng đa chiều (**Mục 2.2**) $\rightarrow$ mổ xẻ ma trận nhầm lẫn và chẩn đoán nguyên nhân thất bại (**Mục 2.3**) đã tạo thành một chu trình nghiên cứu Xử lý ảnh số khép kín, tường minh và có độ tin cậy học thuật cao.
