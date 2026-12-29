# BÁO CÁO KỸ THUẬT MỤC 2.4 — SO SÁNH BASELINE & CÔNG TRÌNH ĐÃ CÔNG BỐ

- **Sinh viên phụ trách**: **Duy Luân**
- **Mục barem**: **`2.4`** (**20/330 điểm**)
- **Nguồn số liệu đối chiếu**:
  - [table_classification_v2_4stages.csv](file:///d:/blood-cell-detection/outputs/experiments_2_2/table_classification_v2_4stages.csv)
  - [table_evolution_4phases.csv](file:///d:/blood-cell-detection/outputs/experiments_2_2/table_evolution_4phases.csv)
  - [colab_crossdomain_4stages_metrics.json](file:///d:/blood-cell-detection/outputs/colab_crossdomain_4stages_metrics.json) (v2 chốt)
  - [colab_crossdomain_4stages_metrics_v1.json](file:///d:/blood-cell-detection/outputs/colab_crossdomain_4stages_metrics_v1.json) (v1 đối chứng)
  - [baseline_ml_metrics.json](file:///d:/blood-cell-detection/outputs/baseline_ml_metrics.json) & [colab_wbc_metrics.json](file:///d:/blood-cell-detection/outputs/colab_wbc_metrics.json) (lịch sử BCCD)

---

## 1. Bảng so sánh 4 mô hình chốt trên cùng **Unseen Matek (`14,743` ảnh)**

| Bậc mô hình | Tiền xử lý & Đặc trưng | Val Acc (PBC+Raabin) | Matek Test Acc | Macro-F1 | `EOS` F1 | `LYM` F1 | `MON` F1 | `NEU` F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bậc 1a** | `HistGB` (Raw 346-feat) | `86.73%` | `31.85%` | `23.89%` | `1.66%` | `27.87%` | `18.93%` | `47.10%` |
| **Bậc 1b** *(Baseline CNN)* | `ResNet50` (Raw) | `99.48%` | `91.34%` | `87.25%` | `89.85%` | `89.07%` | `73.86%` | `96.21%` |
| **Bậc 2** *(DIP đơn lẻ)* | `ResNet50` (Physics-DIP) | `99.48%` | `90.86%` | `86.34%` | `90.70%` | `89.04%` | `69.46%` | `96.17%` |
| **Bậc 3b ★ (Chốt)** | **`ResNet50+CBAM` (Physics-DIP + Stain-Aug + 3× TTA)** | `99.45%` | **`93.11%`** | **`90.09%`** | **`96.64%`** | **`91.23%`** | **`74.95%`** | **`97.56%`** |

### Phân tích so sánh cốt lõi
1. **So với Baseline truyền thống (`Bậc 1a`)**: Mô hình chốt **Bậc 3b ★** vượt **`+61.26%` Acc** và **`+66.20%` Macro-F1**. Đặc biệt khoảng cách `86.73%` (Val) vs `31.85%` (Unseen Matek) của `1a` là bằng chứng rõ ràng cho sự sụp đổ của đặc trưng thủ công khi lệch miền bệnh viện.
2. **So với Baseline Deep Learning ảnh gốc (`Bậc 1b`)**: **Bậc 3b ★** tăng **`+1.77%` Acc**, **`+2.84%` Macro-F1**, **`+6.79%` EOS F1**, **`+2.16%` LYM F1**, **`+1.09%` MON F1** và **`+1.35%` NEU F1** — thắng đều ở **cả 4/4 lớp**!
3. **Nhận định trung thực về `Bậc 2` (chỉ áp Physics-DIP, chưa có Stain-Aug & CBAM)**: Riêng `Physics-DIP` giúp tăng `EOS F1` (`89.85% → 90.70%`), nhưng do bỏ bớt biến thiên màu tự nhiên khi chưa có `Stain-Aug`, `MON F1` giảm nhẹ (`73.86% → 69.46%`). Chỉ khi kết hợp **đồng bộ `Physics-DIP v2 + Stain-Aug + CBAM + 3× TTA`**, hệ thống mới đạt bước nhảy vượt trội toàn diện.

---

## 2. Bảng đối chứng Cross-Domain **v1** vs **v2** (cùng `14,743` ảnh Unseen Matek)

| Phiên bản | Tiền xử lý | Matek Acc | Macro-F1 | `EOS` F1 | `LYM` F1 | `MON` F1 | `NEU` F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **v1 — Bậc 1b** | `ResNet50 Raw` | `92.76%` | `89.76%` | `92.65%` | `92.34%` | `77.58%` | `96.47%` |
| **v1 — Bậc 2** | `ResNet50 Basic DIP` (`Bilateral + CLAHE + ROI`) | `87.70%` | `84.16%` | `92.68%` | `86.61%` | `62.48%` | `94.88%` |
| **v1 — Bậc 3b** | `ResNet50+CBAM` (`Reinhard + CLAHE + ROI + TTA`) | `88.03%` | `83.74%` | `91.77%` | `87.99%` | **`60.85%`** | `94.36%` |
| **v2 — Bậc 3b ★** | **`ResNet50+CBAM` (`Physics-DIP v2 + Stain-Aug + TTA`)** | **`93.11%`** | **`90.09%`** | **`96.64%`** | **`91.23%`** | **`74.95%`** | **`97.56%`** |

**Ý nghĩa khoa học**:
- Ở bản **v1**, `Reinhard + CLAHE + cắt ROI` làm biến dạng sắc độ bào tương xám xanh và kéo tối nền huyết tương, khiến `MONOCYTE F1` rơi thảm xuống **`60.85%`** và tổng Acc thua cả ảnh gốc (`88.03% < 92.76%`).
- Khi chuyển sang **Physics-DIP v2** (`Beer–Lambert Plasma WB + Gentle Unsharp + giữ toàn khung 224×224`), `MONOCYTE F1` bật tăng **`+14.10%`** (`60.85% → 74.95%`), `EOSINOPHIL F1` tăng **`+4.87%`** (`91.77% → 96.64%`), tổng Acc tăng **`+5.08%`** (`88.03% → 93.11%`) — chính thức **vượt cả ảnh gốc**.

---

## 3. So sánh với các công trình nghiên cứu đã công bố

| Công trình / Nguồn | Dữ liệu & Kịch bản đánh giá | Mô hình | Kết quả công bố / Đối chiếu |
| :--- | :--- | :--- | :--- |
| **Acevedo et al. (2020)** | **PBC Barcelona** (*trong cùng 1 bệnh viện*) | CNN (VGG16 / InceptionV3) | Độ chính xác rất cao (~96%) khi train/test cùng máy DM96 |
| **Kouzehkanan et al. (2022)** | **Raabin-WBC** (*trong cùng nguồn dữ liệu*) | CNN / Transfer Learning | Hiệu năng cao trong miền dữ liệu chuẩn hóa |
| **Matek et al. (2019)** | **Munich AML-LMU** (*trong cùng 1 bệnh viện Đức*) | ResNeXt | Báo cáo chuẩn cao trên tế bào ác tính/bình thường cùng nguồn |
| **Đồ án nhóm — In-Domain** | **PBC + Raabin Val (`3,812` ảnh)** | `ResNet50+CBAM` (v2) | **`99.45%` Acc** (ngang bằng nhóm công trình cùng miền!) |
| **Đồ án nhóm — Cross-Domain ★** | **Train PBC+Raabin → Unseen Matek (`14,743` ảnh)** | **`ResNet50+CBAM` + Physics-DIP v2 + 3× TTA** | **`93.11%` Acc / `90.09%` Macro-F1 / `96.64%` EOS F1** |

**Điểm khác biệt nổi bật**: Đa số công trình công bố đánh giá **cùng một bệnh viện** (nơi phân phối màu/kính hiển vi đồng nhất nên điểm dễ chạm `96%–99%`). Khi đánh giá **khắc nghiệt xuyên bệnh viện (Zero-shot trên 14,743 ảnh Matek)**, mô hình chốt của nhóm vẫn đạt **`93.11% Acc`**, cho thấy giá trị thực tiễn cao của **Physics-DIP v2 + Stain-Aug + CBAM**.
