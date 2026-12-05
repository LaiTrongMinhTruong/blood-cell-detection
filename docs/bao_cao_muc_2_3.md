# MỤC 2.3: PHÂN TÍCH KẾT QUẢ ĐỊNH LƯỢNG VÀ ĐỊNH TÍNH (MA TRẬN NHẦM LẪN, MINH HỌA ĐÚNG/SAI VÀ PHÂN TÍCH NGUYÊN NHÂN THẤT BẠI)

*(Tài liệu báo cáo học thuật chuẩn đưa vào Word – Đồ án cuối kỳ môn Xử lý ảnh số: Nhận diện và Phát hiện Tế bào máu – Blood Cell Detection)*

---

## 2.3.1. Phân tích định lượng qua Ma trận nhầm lẫn (Confusion Matrix Analysis)

Để đánh giá chi tiết bản chất sai số ở cấp độ từng lớp bạch cầu, mã nguồn `src/error_analysis.py` đã xuất bộ 4 ma trận nhầm lẫn đối sánh trực tiếp giữa **Pipeline Gốc tốt nhất (`Baseline_OrigDIP_SVM`)** và **Pipeline Cải tiến 1.4 (`Improved_1.4_SoftVoting_Ensemble`)** trên toàn bộ **2.487 ảnh kiểm thử độc lập** (`outputs/figures/07_error_analysis_2_3/cm_comparison_baseline_vs_improved.png`).

**Bảng 2.6.** *Ma trận nhầm lẫn dạng số lượng mẫu của Pipeline Cải tiến 1.4 (và so sánh trong ngoặc với Pipeline Gốc)*

| Thực tế \ Dự đoán | EOSINOPHIL | LYMPHOCYTE | MONOCYTE | NEUTROPHIL | Tổng mẫu | Recall Gốc $\rightarrow$ Cải tiến |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EOSINOPHIL** | **536** *(403)* | 7 *(50)* | **0** *(49)* | 80 *(121)* | 623 | 64.7% $\rightarrow$ **86.0%** (+21.3%) |
| **LYMPHOCYTE** | **0** *(46)* | **610** *(478)* | 10 *(4)* | **0** *(92)* | 620 | 77.1% $\rightarrow$ **98.4%** (+21.3%) |
| **MONOCYTE** | **0** *(122)* | **0** *(7)* | **452** *(323)* | 168 *(168)* | 620 | 52.1% $\rightarrow$ **72.9%** (+20.8%) |
| **NEUTROPHIL** | 62 *(95)* | **0** *(12)* | **0** *(2)* | **562** *(515)* | 624 | 82.5% $\rightarrow$ **90.1%** (+7.6%) |

**Những phát hiện định lượng nổi bật từ Ma trận nhầm lẫn:**
1. **Giảm 57.4% tổng số ca phân loại sai:** Tổng số lỗi trên tập Test giảm mạnh từ **768 lỗi** (Pipeline Gốc) xuống còn **327 lỗi** (Cải tiến 1.4), tức **xóa sổ 441 ca dự đoán sai**.
2. **Triệt tiêu hoàn toàn 6 cặp nhầm lẫn chéo phi lý về mặt huyết học:** Các cải tiến Fixed-Scale ROI và màu Song vùng Nhân–Bào tương đã đưa số lỗi về **0 tuyệt đối** ở các cặp:
   - `MONOCYTE → EOSINOPHIL`: giảm từ **122 $\rightarrow$ 0 ca**.
   - `LYMPHOCYTE → NEUTROPHIL`: giảm từ **92 $\rightarrow$ 0 ca**.
   - `EOSINOPHIL → MONOCYTE`: giảm từ **49 $\rightarrow$ 0 ca**.
   - `LYMPHOCYTE → EOSINOPHIL`: giảm từ **46 $\rightarrow$ 0 ca**.
   - `NEUTROPHIL → LYMPHOCYTE`: giảm từ **12 $\rightarrow$ 0 ca**.
   - `MONOCYTE → LYMPHOCYTE`: giảm từ **7 $\rightarrow$ 0 ca**.
3. **Tập trung sai số vào 3 cặp lớp khó cốt lõi (chiếm 94.80% tổng số lỗi):** Bảng 2.7 thống kê toàn bộ các cặp nhầm lẫn còn lại của mô hình Cải tiến 1.4 (`outputs/experiments_2_3/table_top_confused_pairs.csv`).

**Bảng 2.7.** *Thống kê các cặp lớp nhầm lẫn của Pipeline Cải tiến 1.4 trên tập Test (327 lỗi / 2.487 ảnh)*

| Hạng | Nhãn Thực tế | Nhãn Dự đoán | Số ca lỗi | Tỉ trọng trên tổng lỗi (%) | Độ tin cậy TB khi sai |
| :---: | :--- | :--- | :---: | :---: | :---: |
| 1 | `MONOCYTE` | `NEUTROPHIL` | **168** | **51.38%** | 0.8156 |
| 2 | `EOSINOPHIL` | `NEUTROPHIL` | **80** | **24.46%** | 0.7207 |
| 3 | `NEUTROPHIL` | `EOSINOPHIL` | **62** | **18.96%** | 0.7569 |
| 4 | `LYMPHOCYTE` | `MONOCYTE` | 10 | 3.06% | 0.5083 |
| 5 | `EOSINOPHIL` | `LYMPHOCYTE` | 7 | 2.14% | 0.5358 |

**Đánh giá phân bố độ tin cậy (Confidence Calibration):** Biểu đồ `outputs/figures/07_error_analysis_2_3/confidence_and_error_rate_2_3.png` cho thấy:
- Độ tin cậy trung bình trên 2.160 ca dự đoán **Đúng** đạt **0.929** (tập trung rất sắc ở dải $0.95\text{–}1.00$).
- Độ tin cậy trung bình trên 327 ca dự đoán **Sai** thấp hơn rõ rệt ở mức **0.766**. Tuy nhiên, vẫn tồn tại nhóm lỗi tự tin cao (`confidence > 0.90`) ở cặp `MONOCYTE → NEUTROPHIL` (TB = `0.8156`), tương đồng đáng kinh ngạc với chính mạng Học sâu `ResNet50_CLAHE_ROI` của nhóm (cũng nhầm tới **153 ca** `MONOCYTE → NEUTROPHIL` và **89 ca** `EOSINOPHIL → NEUTROPHIL` trong `outputs/figures/03_classification/resnet50_confusion_matrix.png`). Điều này chứng tỏ đây không chỉ là giới hạn của riêng một thuật toán mà là **đặc trưng cố hữu của phân bố dữ liệu và hình thái học**.

---

## 2.3.2. Phân tích định tính các trường hợp dự đoán ĐÚNG tiêu biểu

Hình minh họa 300 DPI `outputs/figures/07_error_analysis_2_3/qualitative_correct_cases_2_3.png` trình bày 12 mẫu Test dự đoán đúng (3 mẫu/lớp) kèm mặt nạ Song vùng Nhân (xanh lá) và Vành Bào tương (cam đỏ):
- **EOSINOPHIL (độ tin cậy 98.8% – 100.0%):** Mặt nạ nhân bao trọn cấu trúc nhân 2 thùy đặc trưng (hình kính mắt/tai nghe), trong khi vành bào tương ôm sát lớp hạt ái toan đỏ cam dày đặc quanh nhân.
- **LYMPHOCYTE (93.7% – 100.0%):** Nhân tròn đặc, độ tròn (Circularity) và độ đặc (Solidity) cao, kích thước nhỏ gọn so với hồng cầu xung quanh được bảo toàn nhờ Fixed-Scale ROI $160\times 160$, vành bào tương hẹp và mịn.
- **MONOCYTE (89.5% – 100.0%):** Nhân lớn có hình hạt đậu/móng ngựa đặc trưng (Solidity thấp hơn Lymphocyte nhưng diện tích nhân lớn gấp $\sim 2\times$), chất nhiễm sắc thưa sáng màu hơn.
- **NEUTROPHIL (98.6% – 100.0%):** Nhân phân nhiều thùy (3–5 thùy) nối với nhau bằng các cầu nối mảnh, bào tương nhạt trung tính không có hạt đỏ cam.

---

## 2.3.3. Phân tích định tính các trường hợp dự đoán SAI và Phân loại nguyên nhân gốc rễ (Failure Analysis)

Để tránh nhận xét cảm tính, mã nguồn `src/error_analysis.py` đã tự động kiểm tra toàn bộ **327 ảnh dự đoán sai** dựa trên 4 tiêu chí đo lường trực tiếp từ ảnh (vị trí trọng tâm so với mép ảnh & tỉ lệ viền xoay, độ sáng/bão hòa màu nhuộm, diện tích mặt nạ nhân, và nhóm chồng lấn hình thái học). Kết quả định lượng được tổng hợp tại Bảng 2.8 (`outputs/experiments_2_3/table_failure_root_causes.csv`) và minh họa trực quan bằng 10 mẫu thất bại tiêu biểu trong `outputs/figures/07_error_analysis_2_3/qualitative_failure_cases_2_3.png`.

**Bảng 2.8.** *Phân loại định lượng nguyên nhân gốc rễ trên toàn bộ 327 ca dự đoán sai (Tập Test)*

| Nhóm Nguyên nhân gốc rễ (Failure Root Cause) | Số ca lỗi | Tỉ lệ (%) | Giải thích cơ chế Xử lý ảnh số & Huyết học |
| :--- | :---: | :---: | :--- |
| **1. Tế bào sát mép ảnh / Viền xoay lớn** | **224** | **68.50%** | Bạch cầu nằm cách mép khung hình $< 40\,\text{px}$ hoặc ảnh có góc xoay mạnh ($> 14\%$ diện tích là góc đen). Một phần nhân hoặc vành bào tương bị cắt cụt ngoài khung hình $\rightarrow$ diện tích nhân đo được bị thu nhỏ giả tạo, làm mất cấu trúc hạt đậu của Monocyte hoặc cắt mất thùy nhân của Eosinophil. |
| **2. Biến thiên ánh sáng / Màu nhuộm bất thường** | **77** | **23.55%** | Tiêu bản chụp quá sáng/quá tối ($V < 115$ hoặc $V > 225$) hoặc độ bão hòa thuốc nhuộm thấp ($S < 28$). Khi thuốc nhuộm Giemsa bị nhạt, hạt ái toan đỏ cam của Eosinophil mất sắc đỏ (kênh $a^*$ tụt dưới ngưỡng 136), khiến Eosinophil trở nên giống hệt Neutrophil. |
| **3. Chồng lấn hình thái học tự nhiên (Huyết học)** | **14** | **4.28%** | Mặt nạ phân đoạn hoàn toàn chính xác nhưng bản thân tế bào nằm ở vùng chuyển tiếp hình thái (ví dụ: Monocyte có nhân gấp khúc sâu giống Neutrophil phân thùy, hoặc Neutrophil 2 thùy có hồng cầu áp sát viền bào tương tạo sắc đỏ giả giống hạt Eosinophil). |
| **4. Lỗi phân đoạn / Nhân nhuộm quá nhạt** | **12** | **3.67%** | Diện tích mặt nạ nhân sau Otsu $< 450\,\text{px}^2$ do tế bào bị dập vỡ (smudge cell) hoặc bị cắt gần hết ở mép ảnh, khiến bước phân đoạn chỉ lấy được một mảnh nhỏ của nhân. |
| **Tổng cộng** | **327** | **100.00%** | — |

**Đối chiếu trực quan trên lưới ảnh Failure Cases (`qualitative_failure_cases_2_3.png`):**
- **Hàng 1, Cột 3–4 (`EOSINOPHIL → NEUTROPHIL`, 99.4% & 99.1%) và Hàng 3, Cột 1 (`EOSINOPHIL → LYMPHOCYTE`, 67.9%):** Quan sát trực tiếp cho thấy tế bào Eosinophil bị **cắt mất một nửa ngay tại mép khung ảnh** do quá trình tạo dữ liệu xoay/cắt của tập Kaggle `TEST`. Dù thuật toán định vị đúng phần nhân còn lại, hình thái đã bị khuyết nặng.
- **Hàng 1, Cột 1–2 (`MONOCYTE → NEUTROPHIL`, 100.0% & 99.9%):** Hai mẫu Monocyte nằm sát mép trên vùng viền xoay (là ảnh tăng cường sinh từ cùng một tiêu bản gốc trong tập `TEST` của Kaggle!). Nhân tế bào có vết lõm sâu kết hợp với độ phân giải thấp khiến cả mô hình Cải tiến 1.4 lẫn ResNet50 đều gán nhãn thành Neutrophil. Đây cũng là lời giải thích khoa học cho hiện tượng **Domain Shift** giữa tập `TRAIN` (Val Acc `99.46%`) và tập `TEST` (`86.85%`): bộ Kaggle *Blood Cells* được sinh bằng kỹ thuật augmentation từ khoảng ~350 ảnh BCCD gốc, trong đó tập `TEST` chứa các chuỗi ảnh biến thể từ một số ít tế bào Monocyte/Eosinophil sát mép không xuất hiện trong tập `TRAIN`.
- **Hàng 2, Cột 1–2 (`NEUTROPHIL → EOSINOPHIL`, 98.9% & 98.5%):** Các tế bào hồng cầu màu đỏ cam nằm ép sát ngay viền ngoài của Neutrophil rơi vào trong vành `cytoplasm_ring` (bán kính 18 px), làm chỉ số `eos_red_ratio` tăng giả tạo.
- **Hàng 2, Cột 3–4 (`LYMPHOCYTE → MONOCYTE`, 58.5% & 52.8%):** Độ tin cậy chỉ xấp xỉ ngưỡng 50% (mô hình tự nhận biết sự lưỡng lự) trên các tế bào Lymphocyte kích thước hơi lớn (large lymphocyte) có màu nền tiêu bản hơi tối.

---

## 2.3.4. Đề xuất hướng khắc phục từ kết quả Failure Analysis và Kết luận Mục 2.3

Từ 4 nhóm nguyên nhân định lượng trên, có thể đề xuất trực tiếp các hướng cải tiến tiếp theo cho đồ án:
1. **Mặt nạ loại trừ hồng cầu trong Vành Bào tương (RBC-Excluded Cytoplasm Ring):** Trừ thêm vùng hồng cầu xung quanh ra khỏi $M_{\text{cyto}}$ để tránh hiện tượng hồng cầu áp sát làm tăng giả chỉ số hạt ái toan ở cặp `NEUTROPHIL → EOSINOPHIL`.
2. **Cảnh báo vùng biên (Boundary Quality Flag) & Ngưỡng từ chối (Confidence Rejection):** Trong ứng dụng thực tế tại phòng xét nghiệm, các tế bào bị cắt khuyết ở mép khung ảnh ($68.5\%$ tổng số lỗi) nên được gắn cờ cảnh báo *"Tế bào khuyết biên – cần dịch chuyển lam kính"* hoặc yêu cầu kỹ thuật viên kiểm chứng khi `confidence < 0.70`.
3. **Chuẩn hóa màu thuốc nhuộm (Stain Normalization – Macenko/Reinhard):** Giảm thiểu $23.55\%$ lỗi do biến thiên ánh sáng và nồng độ thuốc nhuộm giữa các lô tiêu bản khác nhau.

**Kết luận Mục 2.3:** Quá trình phân tích định lượng kết hợp định tính không chỉ xác nhận mức giảm **441 lỗi (-57.4%)** và xóa sổ 6 cặp nhầm lẫn phi lý nhờ Mục 1.4, mà còn chỉ ra chính xác hai nút thắt bản chất của dữ liệu Kaggle *Blood Cells* là **tế bào bị cắt khuyết ở mép xoay (68.50%)** và **biến thiên màu nhuộm Giemsa (23.55%)**, tạo cơ sở khoa học vững chắc cho phần thảo luận hạn chế và hướng phát triển của toàn đồ án.
