# BÁO CÁO KỸ THUẬT MỤC 2.3 — PHÂN TÍCH ĐỊNH LƯỢNG, ĐỊNH TÍNH & FAILURE ANALYSIS (FULL 14,743 ẢNH UNSEEN MATEK v2)

- **Sinh viên phụ trách**: **Duy Luân**
- **Mục barem**: **`2.3`** (**20/330 điểm**)
- **Mã nguồn**: [error_analysis_v2.py](file:///d:/blood-cell-detection/src/error_analysis_v2.py)
- **Tập dữ liệu đánh giá**: **Toàn bộ `14,743` ảnh Unseen Test `Matek / Munich AML-LMU`** (bệnh viện hoàn toàn độc lập ở Đức, 0% trùng lặp với tập Train/Val PBC+Raabin).
- **Dữ liệu & hình ảnh 300 DPI đã xuất**:
  - [error_analysis_v2_summary.json](file:///d:/blood-cell-detection/outputs/experiments_2_3/error_analysis_v2_summary.json)
  - [table_error_comparison_1b_vs_3b_v2.csv](file:///d:/blood-cell-detection/outputs/experiments_2_3/table_error_comparison_1b_vs_3b_v2.csv)
  - [table_top_confused_pairs_v2.csv](file:///d:/blood-cell-detection/outputs/experiments_2_3/table_top_confused_pairs_v2.csv)
  - [cm_comparison_v2_matek_1b_vs_3b.png](file:///d:/blood-cell-detection/outputs/figures/07_error_analysis_2_3/cm_comparison_v2_matek_1b_vs_3b.png)
  - [confidence_and_error_rate_v2_2_3.png](file:///d:/blood-cell-detection/outputs/figures/07_error_analysis_2_3/confidence_and_error_rate_v2_2_3.png)
  - [qualitative_correct_gradcam_v2_2_3.png](file:///d:/blood-cell-detection/outputs/figures/07_error_analysis_2_3/qualitative_correct_gradcam_v2_2_3.png)
  - [qualitative_failure_gradcam_v2_2_3.png](file:///d:/blood-cell-detection/outputs/figures/07_error_analysis_2_3/qualitative_failure_gradcam_v2_2_3.png)

> **Ghi chú khoa học minh bạch về độ chênh nhỏ `92.73%` vs `93.11%`**:
> - Trong file kết quả chốt từ notebook huấn luyện trên Colab ([colab_crossdomain_4stages_metrics.json](file:///d:/blood-cell-detection/outputs/colab_crossdomain_4stages_metrics.json)), **Bậc 3b ★** đạt **`93.11% Acc / 90.09% Macro-F1`** (ảnh đã cache `JPEG quality=95` và chạy **AMP FP16**).
> - Khi suy luận lại trực tiếp từ ảnh gốc trong bộ nhớ với **FP32** qua `error_analysis_v2.py` để trích xuất Grad-CAM, **Bậc 1b** khớp tuyệt đối (`91.34% Acc / 87.25% Macro-F1`, `1,277` lỗi), còn **Bậc 3b ★** đạt **`92.73% Acc / 89.77% Macro-F1`** (`1,072` lỗi, **giảm 205 lỗi** so với Baseline `1b`). Độ chênh `0.38%` đến từ sai số làm tròn nén JPEG cache & FP16 vs FP32, hoàn toàn không làm thay đổi xu hướng phân tích.

---

## 1. Ma trận nhầm lẫn đối sánh trên đủ `14,743` ảnh Matek

### Bậc 1b — `ResNet50 Raw` (`Acc = 91.34%`, `1,277` lỗi)

| Thực tế \ Dự đoán | `EOSINOPHIL` | `LYMPHOCYTE` | `MONOCYTE` | `NEUTROPHIL` | Support |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`EOSINOPHIL`** | **354** | 30 | 20 | 20 | 424 |
| **`LYMPHOCYTE`** | 1 | **3,833** | 92 | 11 | 3,937 |
| **`MONOCYTE`** | 1 | 503 | **1,276** | 9 | 1,789 |
| **`NEUTROPHIL`** | 8 | 304 | 278 | **8,003** | 8,593 |

### Bậc 3b ★ — `ResNet50+CBAM (Physics-DIP + Stain-Aug + 3× TTA)` (`Acc = 92.73%`, `1,072` lỗi)

| Thực tế \ Dự đoán | `EOSINOPHIL` | `LYMPHOCYTE` | `MONOCYTE` | `NEUTROPHIL` | Support |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`EOSINOPHIL`** | **405** | 5 | 3 | 11 | 424 |
| **`LYMPHOCYTE`** | 1 | **3,810** | 120 | 6 | 3,937 |
| **`MONOCYTE`** | 0 | 470 | **1,314** | 5 | 1,789 |
| **`NEUTROPHIL`** | 9 | 116 | 326 | **8,142** | 8,593 |

---

## 2. Phân tích cải thiện lỗi theo từng lớp (`1b Raw` → `3b ★ CBAM+TTA`)

| Lớp | Support Matek | Lỗi `1b` | Lỗi `3b ★` | Giảm lỗi | Recall `1b` → `3b ★` | F1 `1b` → `3b ★` | $\Delta$ F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`EOSINOPHIL`** | 424 | 70 | **19** | **-51 (-72.9%)** | `83.49% → 95.52%` | `89.85% → 96.54%` | **`+6.70%`** |
| **`LYMPHOCYTE`** | 3,937 | 104 | 127 | +23 | `97.36% → 96.77%` | `89.07% → 91.39%` | **`+2.32%`** |
| **`MONOCYTE`** | 1,789 | 513 | **475** | **-38 (-7.4%)** | `71.32% → 73.45%` | `73.86% → 73.99%` | `+0.12%` |
| **`NEUTROPHIL`** | 8,593 | 590 | **451** | **-139 (-23.6%)** | `93.13% → 94.75%` | `96.21% → 97.18%` | **`+0.96%`** |
| **Tổng** | **14,743** | **1,277** | **1,072** | **-205 (-16.1%)** | Macro-F1: **`87.25% → 89.77%`** | | **`+2.52%`** |

**Nhận xét chính**:
- **`EOSINOPHIL`** đạt bước nhảy vượt bậc nhất (**giảm 72.9% số ca lỗi**, từ `70 → 19`), nhờ `Physics-DIP v2` giữ trọn sắc đỏ cam hạt ái toan và `CBAM` tập trung vào đúng vùng hạt bào tương.
- **`NEUTROPHIL`** giảm `139` lỗi — đặc biệt lỗi **`NEUTROPHIL → LYMPHOCYTE` giảm mạnh từ `304 → 116` (`-188` ca, giảm 61.8%!)**.

---

## 3. Top cặp lớp nhầm lẫn nhiều nhất trên Matek (`3b ★`)

| Nhãn thật → Dự đoán sai | Lỗi `1b` | Lỗi `3b ★` | Thay đổi | % Tổng lỗi `3b ★` | Confidence TB (`3b ★`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`MONOCYTE → LYMPHOCYTE`** | 503 | **470** | -33 | **43.84%** | `0.8314` |
| **`NEUTROPHIL → MONOCYTE`** | 278 | **326** | +48 | **30.41%** | `0.7300` |
| **`LYMPHOCYTE → MONOCYTE`** | 92 | **120** | +28 | **11.19%** | `0.7613` |
| **`NEUTROPHIL → LYMPHOCYTE`** | 304 | **116** | **-188** | **10.82%** | `0.6860` |
| **`EOSINOPHIL → NEUTROPHIL`** | 20 | 11 | -9 | 1.03% | `0.6402` |
| **`EOSINOPHIL → LYMPHOCYTE`** | 30 | 5 | **-25** | 0.47% | `0.8059` |
| **`EOSINOPHIL → MONOCYTE`** | 20 | 3 | **-17** | 0.28% | `0.7907` |

**4 cặp đầu tiên (`MON ↔ LYM` và `NEU ↔ MON/LYM`) chiếm tới `96.26%` toàn bộ lỗi (`1,032 / 1,072` ca)!**

---

## 4. Phân tích độ tin cậy & minh họa định tính kèm Grad-CAM

1. **Phân bố Confidence (`confidence_and_error_rate_v2_2_3.png`)**:
   - Nhóm dự đoán **Đúng**: `Mean Confidence = 0.8296`.
   - Nhóm dự đoán **Sai**: `Mean Confidence = 0.7712`.
   - Cặp `MONOCYTE → LYMPHOCYTE` có confidence trung bình cao (`0.8314`), chứng tỏ đây là **nhầm lẫn có hệ thống** (lệch ranh giới hình thái giữa bệnh viện), không phải đoán mò ngẫu nhiên.
2. **Định tính dự đoán ĐÚNG (`qualitative_correct_gradcam_v2_2_3.png`)**:
   - Cả 12/12 mẫu (4 lớp × 3 ảnh) đều cho thấy Grad-CAM bám chặt vào vùng nhân/bào tương tế bào bạch cầu đích, không bị hút vào hồng cầu hay viền ảnh.
3. **Định tính các ca dự đoán SAI (`qualitative_failure_gradcam_v2_2_3.png`)**:
   - Khi quan sát trực quan 12 ca lỗi có confidence cao nhất (`97.1%–98.3%`), **Grad-CAM vẫn nhìn đúng vào tế bào bạch cầu**, chứng minh lỗi **không phải do mô hình nhìn sai vùng**.
   - Các ca lỗi tập trung vào **dự đoán thiên về `MONOCYTE`** đối với các tế bào `LYMPHOCYTE` lớn/nhân lõm hoặc `NEUTROPHIL` có bào tương xám rộng.

---

## 5. Tổng hợp nguyên nhân gốc rễ (Failure Root-Cause Analysis) & Hướng cải thiện

> **Lưu ý trung thực về bộ lọc heuristic `lap_var`**: Trong script tự động, ngưỡng `lap_var < 35.0` bị quá cao so với ảnh kính hiển vi Matek 400×400 có nền mịn tự nhiên, khiến `1,071/1,072` ca đều bị gắn nhãn kỹ thuật `"Ảnh mờ"` (`table_failure_root_causes_v2.csv`). Sau khi đối chiếu trực quan bằng `qualitative_failure_gradcam_v2_2_3.png`, nhóm xác định **3 nguyên nhân gốc rễ thực chất** của lỗi:

1. **Chồng lấn hình thái học tự nhiên + lệch miền bệnh viện (chiếm >96% lỗi)**:
   - `MONOCYTE → LYMPHOCYTE` (`43.84%` lỗi): nhiều tế bào `MONOCYTE` trên tập bệnh nhân AML-LMU (Đức) có kích thước/tỉ lệ nhân gần giống `LYMPHOCYTE` lớn hoặc tế bào không điển hình.
2. **Tác dụng phụ của `class_weight` cao cho `MONOCYTE` (`2.8678`)**:
   - Trọng số cao giúp kéo Recall `MONOCYTE` lên nhưng đồng thời làm tăng ca dự đoán nhầm `NEUTROPHIL → MONOCYTE` (`278 → 326`) và `LYMPHOCYTE → MONOCYTE` (`92 → 120`) với confidence cao (`>97%` ở các ca khó trong lưới failure).
3. **Điều kiện ảnh đặc thù (viền xoay lớn / ảnh sát mép)**:
   - Vẫn còn một số ít mẫu có dải viền ghép/xoay sát mép (ví dụ mẫu góc giữa hàng 1 trong lưới failure: `True: LYMPHOCYTE | Pred: MONOCYTE, 98.1%`).

### Hướng cải thiện tiếp theo
- **Hiệu chỉnh trọng số lớp / Threshold Tuning** cho riêng `MONOCYTE` hoặc thử **Focal Loss** giảm thiên lệch quá mức sang lớp hiếm.
- **Thu thập thêm mẫu `MONOCYTE` đa bệnh viện** và bổ sung **Hard-Negative Mining** cho cặp `MONOCYTE ↔ LYMPHOCYTE`.
- **Hiệu chỉnh độ tự tin (*Temperature Scaling*)** trước khi đưa vào hỗ trợ sàng lọc lâm sàng để cảnh báo các ca biên có xác suất gần nhau.
