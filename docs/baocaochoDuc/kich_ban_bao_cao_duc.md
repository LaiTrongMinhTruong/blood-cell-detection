# KỊCH BẢN BÁO CÁO & BẢO VỆ ĐỒ ÁN XỬ LÝ ẢNH SỐ (CROSS-DOMAIN v2)

- **Sinh viên trình bày**: **Võ Lê Hoàng Đức** — MSSV: `24133013`
- **Giảng viên chấm**: Thầy **Phù Khắc Anh**
- **Phạm vi đảm nhận chính thức (110 / 330 điểm)**:
  - **Mục `1.4` (20đ)**: Đề xuất & triển khai cải tiến từ Cross-Domain v1 sang v2 (`Physics-DIP + Stain-Aug + CBAM + 3× TTA`) & so sánh trực quan Grad-CAM.
  - **Mục `1.5` (20đ)**: Xây dựng & trình diễn giao diện Web Demo Streamlit v2 (`app/streamlit_app.py`) — nạp ảnh/video/camera, hiển thị 10 bước trung gian & Grad-CAM.
  - **Mục `2.5` (25đ)**: Đánh giá độ bền vững (**Robustness Stress-Test** 12 điều kiện / 5 nhóm) & **Ablation Study** 2 tầng trên bệnh viện độc lập Matek (`src/evaluate_robustness_v2.py`).
  - **Mục `3.3` (25đ)**: Rà soát đánh số, chú thích, chất lượng 300 DPI & lập **Danh mục Hình ảnh (21 hình)** + **Danh mục Bảng (15 bảng)** toàn báo cáo.
  - **Mục `3.5` (20đ)**: Chuẩn hóa hình thức học thuật toàn file `docs/BaoCao_DoAn_XuLyAnhSo.docx` (Times New Roman 13pt, đen–trắng, giãn dòng 1.5, lề A4 `2.5/2.5/3.0/2.0 cm`, lặp tiêu đề bảng).

---

## 🎯 MẠCH TRÌNH BÀY KHI LÊN BẢO VỆ (~7–8 PHÚT)

> **Mục `1.4`** *(Vì sao v1 bị tụt điểm & cơ chế cộng hưởng v2 + chiếu hình Grad-CAM sửa sai `EOS_0068` và `MON_0453`)*
> ➔ **Mục `2.5`** *(Stress-Test 5 nhóm suy biến + Ablation 2 tầng chứng minh độ bền & nêu trung thực biên giới hạn vật lý)*
> ➔ **Mục `1.5`** *(Demo trực tiếp trên `http://127.0.0.1:8501`: chọn mẫu Matek, xem 10 ảnh trung gian, kéo thanh trượt Beer–Lambert WB & bật Stress-Test ngay trên Web)*
> ➔ **Mục `3.3` & `3.5`** *(Xác nhận đã rà soát chuẩn hóa toàn bộ 21 hình, 15 bảng và định dạng chuẩn học thuật của báo cáo Word)*.

---

## PHẦN 1 — MỤC 1.4: CẢI TIẾN TỪ v1 SANG v2 & GRAD-CAM (20đ | ~2 phút)

### 1.1. Lời giải thích dễ hiểu, đúng bản chất
* **Vì sao bản v1 (`Reinhard + CLAHE + Bilateral + ROI`) bị tụt điểm xuống `88.03%` (thấp hơn ảnh gốc `91.34%`)?**
  * Thứ nhất, **Reinhard tính trung bình/độ lệch chuẩn trên toàn khung ảnh**. Tế bào **MONOCYTE** rất to (chiếm >50% khung hình), nên khi Reinhard kéo sáng toàn ảnh về nền chuẩn thì bào tương xám-lam của Monocyte bị nén tối đi $\rightarrow$ F1 của `MONOCYTE` tụt thảm từ `73.86%` xuống `60.85%`.
  * Thứ hai, **Bilateral** làm trơn mất hạt ái toan `2–3 px` của **EOSINOPHIL**, còn cắt ROI hẹp làm mất vòng hồng cầu tham chiếu kích thước.
* **Cơ chế cộng hưởng 4 thành phần ở bản v2 (chốt **`93.11%` Acc / `90.09%` Macro-F1** trên 14,743 ảnh Matek):**
  1. **Beer–Lambert Plasma WB:** Chỉ đo ánh sáng đèn ở **top 20% điểm ảnh nền huyết tương sáng**, tuyệt đối không đụng thân tế bào $\rightarrow$ giảm lệch màu liên bệnh viện $\Delta E^*_{ab}$ từ `16.01` xuống `7.45` (`-53.5%`) mà vẫn giữ nguyên màu bào tương Monocyte (`MON F1` nhảy `+14.10%` lên **`74.95%`**).
  2. **Gentle Unsharp (`σ=1.0, α=0.35`) + Full-Frame `224×224`:** Làm nét vi hạt đỏ-cam `2–3 px` mà không làm tối nền, giữ trọn vòng hồng cầu tham chiếu (`EOS F1` đạt **`96.64%`**).
  3. **Stain-Aware Augmentation:** Biến thiên nhẹ sáng/tương phản/bão hòa nhưng **khóa Hue** để giữ đúng bản chất màu thuốc nhuộm Giemsa.
  4. **CBAM Attention + 3× Flip TTA:** Tập trung đúng vùng nhân & hạt bào tương, loại bỏ nhiễu nền và giảm phương sai hướng xoay.

### 1.2. Chiếu Hình 4.5 (`outputs/figures/05_improvements/v2_gradcam_stage1b_vs_stage3b_matek.png`)
* Chỉ trực tiếp 2 ca **Bậc 1b (Raw) đoán SAI $\rightarrow$ Bậc 3b (v2) sửa ĐÚNG**:
  * **`EOS_0068.jpg` (EOSINOPHIL):** Bậc 1b nhìn lệch vào 1 thùy nhân $\rightarrow$ đoán sai `LYMPHOCYTE (77.0%)`; Bậc 3b khóa chặt vùng nhiệt đỏ vào dải hạt ái toan $\rightarrow$ đoán đúng **`EOSINOPHIL (95.3%)`**.
  * **`MON_0453.jpg` (MONOCYTE):** Bậc 1b đoán sai `LYMPHOCYTE (91.1%)`; Bậc 3b khử ám màu đèn, nhìn đúng vết lõm nhân hạt đậu & bào tương $\rightarrow$ sửa đúng **`MONOCYTE (91.3%)`**.
* 2 ca nâng độ tin cậy: **`LYT_1929.jpg`** (`76.9%` $\rightarrow$ **`88.7%`**) và **`NGS_0461.jpg`** (`61.0%` $\rightarrow$ **`79.1%`**).

---

## PHẦN 2 — MỤC 2.5: ĐÁNH GIÁ ĐỘ BỀN VỮNG & ABLATION STUDY (25đ | ~2.5 phút)

### 2.1. Stress-Test Độ bền vững (120 ảnh Matek cân bằng × 12 điều kiện / 5 nhóm)
* **Chiếu Hình 5.9, Hình 5.10 & Bảng 5.7–5.8** (`src/evaluate_robustness_v2.py`):
  * Trung bình trên **11 điều kiện suy biến khắc nghiệt**, **Bậc 3b đạt `87.73%` Acc (`86.81%` F1)** — vượt **Bậc 1b Raw (`84.70%`)**, **Bậc 2 (`84.32%`)** và bỏ xa **Bậc 1a ML Raw (`31.21%`)**.
  * **3 nhóm Bậc 3b thắng áp đảo nhất:**
    * **Độ mờ (Blur):** `91.67%` F1 (`+9.54%` so với 1b); riêng **Mờ chuyển động 13px** vọt từ `78.3%` lên **`90.8%` (`+12.5%`)** nhờ Gentle Unsharp + CBAM.
    * **Giảm độ phân giải (`0.25×` = chỉ còn `100×100`):** giữ vững **`91.7%`** (`+9.2%` so với `82.5%` của 1b).
    * **Thiếu sáng (`Gamma 1.8`) & Tương phản thấp:** giữ vững **`93.3%`** và **`91.7%`** nhờ Beer–Lambert WB tự bù ánh sáng.
  * **2 điểm yếu vật lý nêu trung thực để ăn điểm tư duy phản biện:**
    * **Dư sáng cực đoan (`+45`):** pixel bị cắt ngọn bão hòa `255` phá vỡ tuyến tính Beer–Lambert $\rightarrow$ tụt còn `60.0%`.
    * **Nhiễu muối tiêu `3%`:** Unsharp là lọc thông cao nên khuếch đại nhẹ các chấm xung `0/255` (`79.2%` vs `81.7%` của 1b). $\Rightarrow$ *Hướng khắc phục tương lai: thêm chốt Adaptive Median Guard chỉ bật khi mật độ pixel `0/255` cao.*

### 2.2. Ablation Study 2 tầng (Bảng 5.9 & Hình 5.11)
* **Tầng A (14,743 ảnh Matek):** `v1 Reinhard+CLAHE` (`88.03% / 83.74% F1`) $\rightarrow$ `v2 Physics-DIP` (`90.86% / 86.34%`) $\rightarrow$ `Full Bậc 3b (+StainAug+CBAM+3×TTA)` (**`93.11% / 90.09% F1`**).
* **Tầng B (200 ảnh Matek — tắt từng bước lúc suy luận dưới Thiếu sáng `Gamma 1.8`):**
  * Full Bậc 3b đạt đỉnh **`91.00%` Acc / `90.94%` F1**.
  * Bỏ `3× TTA` tụt `-1.50%` (`89.44%`); bỏ `Beer–Lambert WB` hoặc `Unsharp` tụt `-1.00%`; thay bằng `v1 Reinhard+CLAHE` sụp đổ còn **`61.00%` Acc (`58.00%` F1)**!

---

## PHẦN 3 — MỤC 1.5: TRÌNH DIỄN DEMO STREAMLIT v2 (20đ | ~2 phút)

1. Khởi chạy:
   ```powershell
   cd "e:\đồ án xlas\blood-cell-detection"
   .\.venv\Scripts\streamlit.exe run app/streamlit_app.py
   ```
2. Mở **`http://127.0.0.1:8501`** và trình diễn nhanh **4 điểm ăn điểm tối đa**:
   * **4 nguồn đầu vào:** Ảnh tải từ máy | Chọn mẫu 3 bệnh viện (Unseen Matek 14,743 ảnh) | Camera (Chụp / Live) | Video.
   * Chọn **`🧪 Chọn ảnh mẫu Test`** $\rightarrow$ `Matek` $\rightarrow$ `EOSINOPHIL` (`EOS_0001.jpg`): chỉ ra dự đoán **`EOSINOPHIL (93.15%)`** khớp GT, biểu đồ xác suất 4 lớp và **Grad-CAM** sáng đúng vùng hạt bào tương.
   * Cuộn xuống Mục 2 chỉ **10 ảnh trung gian Physics-DIP v2** (nhấn mạnh ảnh #3 Beer–Lambert WB vs ảnh #10 đối chứng v1 bị tối nền) + bảng đối sánh 4 mô hình chốt (3 CNN đúng, Bậc 1a ML sai sang MONOCYTE).
   * Ở Sidebar chọn thử điều kiện **Giả lập Suy biến** (`Thiếu sáng Gamma 1.8` hoặc `Mờ chuyển động 13px`) để thầy thấy Bậc 3b vẫn giữ dự đoán đúng ngay thời gian thực!

---

## PHẦN 4 — MỤC 3.3 & 3.5: RÀ SOÁT BÁO CÁO WORD (45đ | ~30 giây)
* Toàn bộ báo cáo `docs/BaoCao_DoAn_XuLyAnhSo.docx` đã được rà soát chuẩn hóa đồng nhất:
  * **Mục 3.3:** Bổ sung đầy đủ **Danh mục Hình ảnh (21 hình 300 DPI, `Hình 3.1`–`Hình 6.3`)** và **Danh mục Bảng (15 bảng, `Bảng 0.1`–`Bảng 6.1`)** ngay sau Mục lục; 100% đánh số liên tục, có chú thích đầy đủ.
  * **Mục 3.5:** 100% phông chữ **Times New Roman 13pt**, văn bản đen–trắng học thuật, giãn dòng `1.5`, canh đều hai biên, khổ A4 lề `2.5 / 2.5 / 3.0 / 2.0 cm`, toàn bộ 17 bảng đã cài lặp dòng tiêu đề (`tblHeader`) và chống ngắt dòng (`cantSplit`).

---

## 💡 CÂU HỎI VẤN ĐÁP TỦ (THẦY PHÙ KHẮC ANH CÓ THỂ HỎI)

1. **Hỏi:** *Tại sao ở Bảng 5.7, Bậc 3b bị tụt xuống `60%` khi Dư sáng (`+45`) và `79.2%` khi Nhiễu muối tiêu (`3%`)?*
   * **Đáp:** Dạ vì hai lý do vật lý rất rõ: khi ảnh dư sáng cộng thêm `+45`, nhiều vùng sáng bị cắt ngọn bão hòa về `255` làm mất tính tuyến tính của định luật Beer–Lambert nên phép chia chuẩn hóa không phục hồi được thông tin đã cháy trắng. Còn với nhiễu muối tiêu `3%`, phép Unsharp Masking là bộ lọc tăng cường tần số cao nên sẽ khuếch đại nhẹ các chấm nhiễu `0/255`. Trong phiên bản mở rộng, chỉ cần thêm 1 bước kiểm tra mật độ pixel `0/255` để tự động kích hoạt lọc trung vị `3×3` khi có nhiễu xung là khắc phục được ngay ạ.
2. **Hỏi:** *Vì sao ở Mục 1.4, trên cùng bệnh viện Matek, bản v1 Reinhard+CLAHE lại thua cả ảnh gốc Raw?*
   * **Đáp:** Dạ vì Reinhard tính trung bình/độ lệch chuẩn trên toàn khung ảnh, trong khi tế bào Monocyte rất to chiếm quá nửa diện tích ảnh; việc ép toàn khung về thống kê nền sáng làm bào tương Monocyte bị tối sậm lại nên F1 Monocyte tụt từ `73.86%` xuống `60.85%`. Khi em/nhóm đổi sang Beer–Lambert chỉ đo nền huyết tương (top 20% pixel sáng ít bão hòa) và bỏ CLAHE/Bilateral, Monocyte F1 tăng ngay `+14.10%` lên `74.95%` và tổng thể đạt `93.11%` vượt hẳn ảnh gốc `91.34%` ạ.
3. **Hỏi:** *TTA (`3× Flip`) hoạt động thế nào và có làm chậm App nhiều không?*
   * **Đáp:** Dạ khi suy luận 1 ảnh, hệ thống đưa thêm 2 phiên bản lật ngang và lật dọc qua mạng ResNet50+CBAM rồi lấy trung bình xác suất 3 lần để chống lệch do hướng xoay nhân. Trong thí nghiệm Ablation trên ảnh thiếu sáng, TTA giúp tăng `+1.50%` Macro-F1; còn trên App Streamlit người dùng có thể bật/tắt công tắc `3× TTA` tùy nhu cầu tốc độ hay độ chính xác ạ.
