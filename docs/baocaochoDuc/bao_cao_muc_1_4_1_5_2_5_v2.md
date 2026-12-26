# TỔNG HỢP BÁO CÁO PHẦN PHỤ TRÁCH CỦA VÕ LÊ HOÀNG ĐỨC (MSSV: 24133013) — CROSS-DOMAIN v2

**Phân công chốt theo barem 330 điểm (110/330 điểm):**
- **Mục 1.4 (20đ):** Đề xuất & phân tích cải tiến Cross-Domain v1 → v2 (`Physics-DIP + Stain-Aug + CBAM + 3× TTA`) & đối chiếu Grad-CAM (`src/generate_gradcam_v2_1_4.py`).
- **Mục 1.5 (20đ):** Kiểm thử & trình diễn giao diện Web Demo Streamlit v2 (`app/streamlit_app.py`) kèm 3 ảnh chụp màn hình thực tế.
- **Mục 2.5 (25đ):** Đánh giá Độ bền vững (`Robustness Stress-Test` 12 điều kiện / 5 nhóm) & `Ablation Study` 2 tầng trên tập bệnh viện độc lập Matek (`src/evaluate_robustness_v2.py`).
- **Mục 3.3 (25đ):** Rà soát đồng bộ đánh số, chú thích, độ nét 300 DPI & bổ sung **Danh mục Hình ảnh (21 hình)** + **Danh mục Bảng (15 bảng)**.
- **Mục 3.5 (20đ):** Chuẩn hóa hình thức trình bày chuẩn học thuật toàn văn bản `docs/BaoCao_DoAn_XuLyAnhSo.docx` (Times New Roman 13pt, đen–trắng, giãn dòng 1.5, lề A4 `2.5/2.5/3.0/2.0 cm`, `tblHeader`, `cantSplit`).

---

## 1. Tóm tắt kết quả thực nghiệm Mục 1.4 (Grad-CAM trên Matek)
Script: [`src/generate_gradcam_v2_1_4.py`](../../src/generate_gradcam_v2_1_4.py)  
Hình 300 DPI: `outputs/figures/05_improvements/v2_gradcam_stage1b_vs_stage3b_matek.png`

| Dòng bạch cầu | Ảnh Matek | Bậc 1b (`ResNet50 Raw`) | Bậc 3b (`ResNet50+CBAM Physics-DIP`) | Ghi nhận cải thiện |
| :--- | :--- | :--- | :--- | :--- |
| `EOSINOPHIL` | `EOS_0068.jpg` | `LYMPHOCYTE` (77.0%) — **SAI** | `EOSINOPHIL` (**95.3%**) — **ĐÚNG** | Sửa sai, khóa vùng nhiệt vào dải hạt đỏ-cam |
| `LYMPHOCYTE` | `LYT_1929.jpg` | `LYMPHOCYTE` (76.9%) — Đúng | `LYMPHOCYTE` (**88.7%**) — **ĐÚNG** | Cô đặc vùng chú ý vào nhân, bỏ qua tế bào vỡ kế cận (+11.8%) |
| `MONOCYTE` | `MON_0453.jpg` | `LYMPHOCYTE` (91.1%) — **SAI** | `MONOCYTE` (**91.3%**) — **ĐÚNG** | Khử ám màu nền, bắt đúng nhân hạt đậu & bào tương xám-lam |
| `NEUTROPHIL` | `NGS_0461.jpg` | `NEUTROPHIL` (61.0%) — Đúng | `NEUTROPHIL` (**79.1%**) — **ĐÚNG** | Bắt chuẩn cầu nối đa thùy, tăng tin cậy (+18.1%) |

---

## 2. Tóm tắt kết quả thực nghiệm Mục 2.5 (Robustness & Ablation trên Matek)
Script: [`src/evaluate_robustness_v2.py`](../../src/evaluate_robustness_v2.py)  
Bảng số liệu: `outputs/experiments_2_5/`  
3 hình 300 DPI: `outputs/figures/08_robustness_ablation_2_5/`

* **Stress-Test 11 điều kiện suy biến (120 ảnh Matek cân bằng 4 lớp):**
  * **Bậc 3b (`ResNet50+CBAM + 3×TTA`):** Trung bình **`87.73%` Acc / `86.81%` Macro-F1** (vượt Bậc 1b Raw `84.70% / 84.19%`, Bậc 2 `84.32% / 83.79%`, Bậc 1a ML Raw `31.21% / 24.91%`).
  * Vượt trội mạnh nhất ở **Mờ chuyển động 13px** (`90.8%` vs `78.3%`, **`+12.5%`**), **Giảm độ phân giải 0.25×** (`91.7%` vs `82.5%`, **`+9.2%`**), **Mờ Gaussian 7×7** (`92.5%` vs `86.7%`, **`+5.8%`**), và **Thiếu sáng Gamma 1.8** (**`93.3%`**).
  * Hai biên giới hạn vật lý được ghi nhận trung thực: **Dư sáng cực đoan (+45)** (`60.0%` do cắt ngọn bão hòa `255`) và **Nhiễu muối tiêu 3%** (`79.2%` do Unsharp khuếch đại nhẹ xung `0/255`).
* **Ablation Study 2 tầng:**
  * *Tầng A (14,743 ảnh Matek):* `v1 Reinhard+CLAHE` (`88.03% / 83.74% F1`) $\rightarrow$ `v2 Physics-DIP` (`90.86% / 86.34% F1`) $\rightarrow$ `Full Bậc 3b (+StainAug + CBAM + 3×TTA)` (**`93.11% / 90.09% F1`**).
  * *Tầng B (200 ảnh Matek dưới Thiếu sáng Gamma 1.8):* Full Bậc 3b **`91.00%` Acc (`90.94%` F1)**; bỏ `3× TTA` giảm `-1.50%` F1; bỏ `Beer–Lambert WB` hoặc `Unsharp` giảm `-1.00%`; thay bằng `v1 Reinhard+CLAHE` sụp đổ còn **`61.00%` Acc (`58.00%` F1)**.

---

## 3. Tóm tắt Mục 1.5, 3.3 & 3.5
* **Mục 1.5 (Demo Streamlit v2):** Kiểm thử thực tế tại `http://127.0.0.1:8501` không lỗi exception, chụp đủ 3 ảnh màn hình chất lượng cao trong `outputs/figures/09_demo_1_5/` và tích hợp thành Chương 6 (`6.1–6.3`, `Bảng 6.1`, `Hình 6.1–6.3`) trong `docs/BaoCao_DoAn_XuLyAnhSo.docx`.
* **Mục 3.3 & 3.5:** Hoàn thiện đồng bộ toàn văn bản `docs/BaoCao_DoAn_XuLyAnhSo.docx` (21 hình, 15 bảng, Danh mục Hình ảnh & Danh mục Bảng tự động, chuẩn đen–trắng Times New Roman 13pt, lề A4 `2.5/2.5/3.0/2.0 cm`, lặp tiêu đề bảng và chống tách dòng).
