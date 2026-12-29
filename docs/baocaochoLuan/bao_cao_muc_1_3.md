# BÁO CÁO KỸ THUẬT MỤC 1.3 — MÔ HÌNH CHÍNH `ResNet50+CBAM`, HUẤN LUYỆN & GRAD-CAM (CROSS-DOMAIN v2)

- **Sinh viên phụ trách**: **Duy Luân**
- **Mục barem**: **`1.3`** (**30/330 điểm**)
- **Mã nguồn liên quan**:
  - Kiến trúc `CBAM`, `ResNet50CBAM` & `compute_gradcam()`: [dl_models.py](file:///d:/blood-cell-detection/src/dl_models.py)
  - Huấn luyện chốt Cross-Domain v2: [train_wbc_crossdomain_v2_colab.ipynb](file:///d:/blood-cell-detection/notebooks/train_wbc_crossdomain_v2_colab.ipynb)
  - Sinh ảnh Grad-CAM trên Unseen Matek: [error_analysis_v2.py](file:///d:/blood-cell-detection/src/error_analysis_v2.py)
- **Trọng số mô hình chính**: `models/crossdomain_stage3_resnet50_cbam_adaptive.pth`
- **Hình minh họa chính**: `outputs/figures/03_classification/gradcam_resnet50_cbam_v2_gallery.png`

---

## 1. Lý do lựa chọn mô hình chính `ResNet50+CBAM`

1. **Vì sao chuyển từ ML truyền thống (`SVM`/`RF`/`HistGB`) sang Deep Learning?**
   - Ở Chặng 1 (BCCD), đặc trưng thủ công 346 chiều chỉ đạt `40.5%` (Raw) và chạm trần `68.88%` (DIP).
   - Ở Cross-Domain v2, **Bậc 1a (`HistGB Raw 346-feat`)** đạt `86.73%` trên Val trong miền nhưng **sụp đổ còn `31.85% Acc / 23.89% Macro-F1`** trên bệnh viện độc lập Matek do lệch miền màu sắc và ánh sáng.
2. **Vì sao chọn backbone `ResNet50` (pretrained `IMAGENET1K_V2`)?**
   - Kết nối tắt phần dư (*residual skip connections*) giải quyết hiện tượng tiêu biến đạo hàm, học ổn định cả đặc trưng mức thấp (hạt bào tương, biên tế bào) lẫn mức cao (hình thái nhân phân thùy, tỉ lệ nhân/bào tương).
   - Trọng số `IMAGENET1K_V2` giúp hội tụ nhanh chỉ trong **12 epochs** (`~12.27 phút` trên GPU T4) và tránh quá khớp trên ảnh y khoa.
3. **Vì sao tích hợp thêm khối chú ý `CBAM` (*Convolutional Block Attention Module*)?**
   - Trong ảnh kính hiển vi phết máu ngoại vi toàn khung `224×224`, nền huyết tương và hồng cầu xung quanh chiếm phần lớn diện tích.
   - `CBAM` tự động học hai bộ trọng số: **Channel Attention** (ưu tiên kênh đặc trưng phân biệt hạt eosin đỏ cam / nhân tím / bào tương xám xanh) và **Spatial Attention** (khóa vùng tế bào bạch cầu trung tâm, nén nhiễu nền).

---

## 2. Thiết kế kiến trúc & Input–Output

- **Đầu vào (`Input`)**: Tensor `(B, 3, 224, 224)` — ảnh RGB đã qua **Physics-DIP v2** (`Auto Border Clean → Beer–Lambert Plasma White Balance → Gentle Unsharp Masking`), chuẩn hóa theo ImageNet (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
- **Backbone (`self.stem`)**: `conv1 → bn1 → relu → maxpool → layer1 → layer2 → layer3 → layer4` → Feature map $F \in \mathbb{R}^{B \times 2048 \times 7 \times 7}$.
- **Khối chú ý `CBAM(channels=2048, reduction=16)`**:
  1. **Channel Attention** $M_c(F) \in \mathbb{R}^{B \times 2048 \times 1 \times 1}$:
     $$M_c(F) = \sigma\Big(\text{MLP}(\text{AvgPool}(F)) + \text{MLP}(\text{MaxPool}(F))\Big), \quad F' = M_c(F) \odot F$$
     Trong đó `MLP` dùng chung gồm `Linear(2048, 128, bias=False) → ReLU → Linear(128, 2048, bias=False)`.
  2. **Spatial Attention** $M_s(F') \in \mathbb{R}^{B \times 1 \times 7 \times 7}$:
     $$M_s(F') = \sigma\Big(\text{Conv}_{7\times 7}\big([\text{Mean}_c(F');\; \text{Max}_c(F')]\big)\Big), \quad F'' = M_s(F') \odot F'$$
     Sử dụng `Conv2d(2, 1, kernel_size=7, padding=3, bias=False)`.
- **Đầu ra (`Head` & `Output`)**: `AdaptiveAvgPool2d(1)` → flatten `2048-d` → `Linear(2048, 4)` → `Softmax` trả xác suất 4 lớp (`EOSINOPHIL`, `LYMPHOCYTE`, `MONOCYTE`, `NEUTROPHIL`) kèm bản đồ nhiệt **Grad-CAM**.

---

## 3. Siêu tham số & quy trình huấn luyện (`train_wbc_crossdomain_v2_colab.ipynb`)

| Thành phần | Giá trị chốt Cross-Domain v2 | Vai trò |
| :--- | :--- | :--- |
| **Chia tập** | Train `21,600` (85% PBC+Raabin) / Val `3,812` (15% PBC+Raabin) / Unseen Test `14,743` (100% Matek) | Đảm bảo 0% rò rỉ dữ liệu & đánh giá chéo bệnh viện khách quan |
| **Batch size / Epochs** | `64` / `12 epochs` (`seed = 42`) | Cân bằng tốc độ và độ ổn định trên GPU T4 |
| **Optimizer** | `AdamW(lr=2e-4, weight_decay=2e-4)` | Hội tụ mượt và chuẩn hóa trọng số tốt hơn Adam thuần |
| **LR Scheduler** | `CosineAnnealingLR(T_max=12)` | Hạ dần learning rate mịn về cuối quá trình huấn luyện |
| **Hàm mất mát (Loss)** | `CrossEntropyLoss(weight=CLASS_WEIGHTS, label_smoothing=0.08)` | Giảm thiên lệch lớp hiếm & tránh dự đoán quá tự tin (*overconfidence*) |
| **Trọng số lớp (`CLASS_WEIGHTS`)** | `EOS=1.5190`, `LYM=1.3171`, `MON=2.8678`, `NEU=0.4477` | Cân bằng ảnh hưởng giữa `NEUTROPHIL` (nhiều) và `EOS`/`MON` (ít) |
| **Tăng cường dữ liệu (`STAIN_TF`)** | `HFlip(0.5)`, `VFlip(0.5)`, `Rotate(±20°)`, `ColorJitter(0.18, 0.18, 0.18, 0.04)` | Mô phỏng biến thiên góc chụp và lệch thuốc nhuộm giữa bệnh viện |
| **Mixed Precision** | `torch.amp.autocast("cuda")` + `GradScaler` | Tăng tốc gấp ~2× và tiết kiệm VRAM GPU T4 |
| **Chọn checkpoint** | Lưu `state_dict` có `val_loss` thấp nhất trên PBC+Raabin | Không sử dụng tập Matek để chọn mô hình |
| **Suy luận (`3× Flip TTA`)** | Trung bình xác suất trên ảnh gốc, lật ngang (`flip(dim=3)`), lật dọc (`flip(dim=2)`) | Giảm phương sai dự đoán với chi phí thấp |
| **Thời gian huấn luyện (T4)** | `12.27 phút` | Khả thi tái lập trên Google Colab miễn phí |

---

## 4. Pseudo-code thuật toán `ResNet50+CBAM + 3× Flip TTA`

```text
ALGORITHM Train_and_Infer_ResNet50_CBAM_v2:
  INPUT:  Train set D_tr (21,600), Val set D_val (3,812), Unseen Test D_te (14,743)
  OUTPUT: Checkpoint best_w, xác suất dự đoán P_te trên 4 lớp WBC

  1. Tính trọng số lớp cân bằng nghịch đảo tần suất:
       w_c = N_tr / (4 * count(c))   cho mỗi lớp c ∈ {EOS, LYM, MON, NEU}
  2. Tiền xử lý toàn bộ ảnh bằng Physics-DIP v2 (Border Clean -> Plasma WB -> Unsharp -> 224×224)
  3. Khởi tạo M ← ResNet50(pretrained=IMAGENET1K_V2) + CBAM(2048, r=16) + Linear(2048, 4)
  4. Cấu hình AdamW(lr=2e-4, wd=2e-4), CosineAnnealingLR(T_max=12),
     Loss = CrossEntropyLoss(weight=w_c, label_smoothing=0.08)
  5. best_val_loss ← +∞
     FOR epoch = 1 TO 12:
       FOR batch (x, y) IN D_tr với STAIN_TF:
         logits ← M(x)                              // AMP FP16
         loss   ← Loss(logits, y)
         Cập nhật trọng số M qua GradScaler
       Cập nhật scheduler
       Tính val_loss trên D_val (EVAL_TF)
       IF val_loss < best_val_loss:
         best_val_loss ← val_loss; best_w ← copy(M.state_dict())
  6. Nạp best_w vào M và chuyển sang chế độ eval()
  7. FOR ảnh x IN D_te:
       p1 ← Softmax(M(x))
       p2 ← Softmax(M(FlipHorizontal(x)))
       p3 ← Softmax(M(FlipVertical(x)))
       P_te[x] ← (p1 + p2 + p3) / 3.0               // 3× Flip TTA
  8. RETURN best_w, P_te
```

---

## 5. Giải thích trực quan bằng **Grad-CAM** (`gradcam_resnet50_cbam_v2_gallery.png`)

**Grad-CAM** lấy đạo hàm riêng của điểm logit lớp dự đoán $y^c$ theo bản đồ đặc trưng tại tầng cuối **`model.cbam`**:
$$\alpha_k^c = \frac{1}{Z} \sum_{i,j} \frac{\partial y^c}{\partial A_{i,j}^k}, \qquad L_{\text{Grad-CAM}}^c = \text{ReLU}\!\left(\sum_k \alpha_k^c A^k\right)$$

Quan sát thực tế trên **4 lớp của tập Unseen Matek** ([gradcam_resnet50_cbam_v2_gallery.png](file:///d:/blood-cell-detection/outputs/figures/03_classification/gradcam_resnet50_cbam_v2_gallery.png)):
- **`EOSINOPHIL` (Pred: 95.0%)**: Vùng nóng (đỏ–vàng) tập trung đúng vào **đám hạt bào tương ái toan (màu đỏ cam đặc trưng)** chứ không nhìn vào hồng cầu xung quanh.
- **`LYMPHOCYTE` (Pred: 92.9%)**: Mô hình khóa gọn vào **nhân tròn đặc sắc màu tím đậm cùng viền bào tương mỏng**.
- **`MONOCYTE` (Pred: 97.1%)**: Vùng chú ý ôm sát **phần lõm nhân hình hạt đậu/móng ngựa và vùng bào tương rộng**.
- **`NEUTROPHIL` (Pred: 78.9%)**: Bản đồ nhiệt tập trung đúng vùng **nhân đa thùy và cầu nối trung tâm của tế bào**.

Điều này chứng minh `ResNet50+CBAM` học được **đặc trưng hình thái học huyết học thực sự**, hoàn toàn không dựa vào nhiễu nền hay viền đen.
