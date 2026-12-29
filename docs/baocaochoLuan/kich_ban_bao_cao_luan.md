# KỊCH BẢN THUYẾT TRÌNH & PHẢN BIỆN PHẦN CỦA LUÂN (`1.3, 2.3, 2.4, 3.2, 3.4` — 110đ)

- **Thời lượng gợi ý trình bày**: ~3–4 phút gọn, bám thẳng vào số liệu thật & hình 300 DPI.

---

## 1. Kịch bản nói ngắn gọn theo mạch báo cáo

1. **Mục `3.2` — Mạch tiến hóa 4 chặng (30s)**:
   - *"Nhóm em không nhảy thẳng vào Deep Learning mà đi có kiểm chứng qua 4 chặng: bắt đầu từ SVM/RF truyền thống trên BCCD (tối đa 68.88%), chuyển sang CNN trên BCCD nhưng thấy dữ liệu quá nhỏ/lỗi nhãn, mở rộng sang Cross-Domain đa bệnh viện tách riêng Matek 14,743 ảnh ở v1 (nhưng tiền xử lý cũ làm tụt điểm xuống 88.03%), cuối cùng cải tiến thành Physics-DIP v2 + ResNet50+CBAM đạt 93.11% và chốt làm ứng dụng."*

2. **Mục `1.3` — Kiến trúc chính `ResNet50+CBAM` & Grad-CAM (60s)**:
   - Mở hình `outputs/figures/03_classification/gradcam_resnet50_cbam_v2_gallery.png`.
   - *"Mô hình chính nhận ảnh 224×224 sau Physics-DIP v2, đi qua backbone ResNet50 pretrained ImageNetV2 và gắn khối chú ý CBAM (reduction=16) sau layer4 gồm cả Channel Attention và Spatial Attention. Em huấn luyện 12 epochs bằng AdamW (lr=2e-4), CosineAnnealingLR, Loss có Class Weights và Label Smoothing 0.08, kèm Stain-Aug và 3× Flip TTA. Nhìn Grad-CAM có thể thấy mô hình khóa đúng vào hạt ái toan của Eosinophil, nhân tròn của Lymphocyte và nhân hình hạt đậu của Monocyte."*

3. **Mục `2.4` — So sánh Baseline & Công trình tham chiếu (45s)**:
   - *"Trên cùng 14,743 ảnh bệnh viện độc lập Matek, ML thủ công sụp đổ còn 31.85%, ResNet50 ảnh gốc đạt 91.34%, bản v1 tụt xuống 88.03%, còn bản chốt v2 của nhóm đạt 93.11% Acc / 90.09% Macro-F1 / 96.64% EOS F1 — vượt đều cả 4 lớp so với Baseline 1b. Khi đánh giá cùng miền PBC+Raabin nhóm đạt 99.45%, ngang bằng các bài báo gốc, nhưng điểm mạnh của đề tài là vẫn giữ trên 93% khi sang bệnh viện hoàn toàn mới."*

4. **Mục `2.3` — Phân tích lỗi định lượng & định tính (45s)**:
   - Mở `outputs/figures/07_error_analysis_2_3/cm_comparison_v2_matek_1b_vs_3b.png` và `qualitative_failure_gradcam_v2_2_3.png`.
   - *"Khi chạy phân tích lỗi toàn bộ 14,743 ảnh Matek, tổng lỗi giảm từ 1,277 xuống 1,072 (-205 lỗi). Eosinophil giảm 72.9% lỗi (70→19), Neutrophil giảm 139 lỗi. Hơn 96% số lỗi còn lại nằm ở chồng lấn hình thái giữa MONOCYTE, LYMPHOCYTE và NEUTROPHIL — lớn nhất là MONOCYTE→LYMPHOCYTE (470 ca, 43.84%). Grad-CAM trên các ca sai cho thấy mô hình vẫn nhìn đúng tế bào, lỗi chủ yếu do ranh giới hình thái sát nhau và class weight của Monocyte khá cao (2.8678)."*

---

## 2. Bộ câu hỏi phản biện dự phòng (kèm đáp án chuẩn)

1. **Hỏi: Vì sao Bậc 2 (chỉ Physics-DIP) lại có Acc `90.86%` thấp hơn nhẹ so với Bậc 1b Raw (`91.34%`)?**
   - *Đáp*: Riêng Physics-DIP giúp `EOS F1` tăng (`89.85% → 90.70%`), nhưng do chuẩn hóa nền chặt khi chưa có `Stain-Aug` và `CBAM` nên mất một phần biến thiên màu tự nhiên của `MONOCYTE` (`73.86% → 69.46%`). Khi kết hợp đồng bộ **Physics-DIP v2 + Stain-Aug + CBAM + 3× TTA** (Bậc 3b ★), toàn bộ 4/4 lớp đều tăng và vượt hẳn ảnh gốc (`93.11%`).

2. **Hỏi: Sao số ở file phân tích lỗi `error_analysis_v2_summary.json` là `92.73%`, còn bảng chốt là `93.11%`?**
   - *Đáp*: Vì notebook huấn luyện cache ảnh `JPEG quality=95` và chạy **AMP FP16**, còn script trích Grad-CAM đọc thẳng ảnh gốc và chạy **FP32**. Chênh lệch `0.38%` là sai số số học/nén ảnh rất nhỏ; Bậc 1b vẫn khớp tuyệt đối `91.34%`.

3. **Hỏi: Tại sao `MONOCYTE` có F1 thấp nhất (`74.95%`) và hay nhầm sang `LYMPHOCYTE`?**
   - *Đáp*: Do mất cân bằng dữ liệu (`MONOCYTE` ít hơn `NEUTROPHIL` ~4.8×), sự chồng lấn hình thái tự nhiên giữa `MONOCYTE` với `LYMPHOCYTE` lớn trên tập bệnh nhân AML-LMU (Đức), và khác biệt ánh xạ nhãn giữa các bệnh viện.

4. **Hỏi: Làm sao chứng minh mô hình không học vẹt viền đen hay màu nền?**
   - *Đáp*: Hai bằng chứng: (1) Đánh giá **Cross-Domain hoàn toàn khác bệnh viện** (0% rò rỉ dữ liệu); (2) **Grad-CAM** trên cả 4 lớp (`gradcam_resnet50_cbam_v2_gallery.png`) chứng minh vùng nóng tập trung đúng vào nhân và hạt bào tương của tế bào bạch cầu đích.

5. **Hỏi: Nhóm trích dẫn tài liệu theo chuẩn nào?**
   - *Đáp*: Chuẩn **IEEE**, đánh số `[1]`–`[15]` theo thứ tự xuất hiện đầu tiên trong báo cáo, bao phủ đầy đủ 3 bộ dữ liệu gốc (Acevedo, Kouzehkanan, Matek), mô hình (ResNet, CBAM, Grad-CAM), xử lý ảnh cổ điển và thư viện cài đặt.
