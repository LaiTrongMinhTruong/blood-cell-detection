# MỤC 1.4: ĐỀ XUẤT VÀ TRIỂN KHAI CẢI TIẾN SO VỚI PHƯƠNG PHÁP GỐC

*(Tài liệu báo cáo học thuật chuẩn đưa vào Word – Đồ án cuối kỳ môn Xử lý ảnh số: Nhận diện và Phát hiện Tế bào máu – Blood Cell Detection)*

---

## 1.4.1. Phân tích hạn chế của phương pháp gốc và mục tiêu cải tiến

Trong pipeline xử lý ảnh gốc của nhóm (`src/image_pipeline.py` và `notebooks/train_wbc_classifier_colab.ipynb`), hệ thống thực hiện chuỗi xử lý: lọc song phương (Bilateral Filter) $\rightarrow$ cân bằng tương phản cục bộ CLAHE trên kênh $L^*$ (`clipLimit = 2.5`) $\rightarrow$ bản đồ nhân tím lai ghép HSV+LAB $\rightarrow$ phân ngưỡng Otsu + hình thái học (Opening–Closing) + Watershed $\rightarrow$ cắt vùng quan tâm thích ứng (Adaptive Bounding-Box ROI, `pad_ratio = 0.45`) và trích xuất vector 346 đặc trưng cổ điển (5 đặc trưng hình dạng, 12 thống kê màu trên toàn ROI, 5 GLCM và 324 HOG) hoặc đưa vào mạng học sâu (MobileNetV2, ResNet50).

Qua khảo sát định tính trên hình ảnh trung gian (`outputs/figures/02_preprocessing/pipeline_steps_4_classes.png`) và ma trận nhầm lẫn của mô hình gốc (`outputs/figures/03_classification/resnet50_confusion_matrix.png`), có **4 hạn chế cốt lõi về mặt xử lý ảnh số** ảnh hưởng trực tiếp tới độ chính xác phân đoạn và phân loại:

1. **Nhiễu biên tam giác đen do xoay ảnh (Black Rotation Borders):** Bộ dữ liệu Kaggle *Blood Cells* (`paultimothymooney/blood-cells`, 12.444 ảnh) chứa nhiều ảnh đã qua phép xoay tạo ra 4 góc tam giác đen thuần ($R = G = B \approx 0$). Ở pipeline gốc, các vùng đen này vẫn đi vào bước CLAHE (làm méo lược đồ mức xám cục bộ ở các ô lưới biên) và lọt vào khung ROI, tạo ra biên giả có độ lớn gradient cực đại trong đặc trưng HOG và làm sai lệch giá trị trung bình/độ lệch chuẩn màu sắc.
2. **Méo tỉ lệ kích thước vật lý do cắt ROI thích ứng (Scale Distortion):** Ở hàm gốc `extract_roi_and_contours`, kích thước khung cắt tỉ lệ thuận với kích thước nhân: $S = \max(w_b, h_b)\cdot(1 + 2\rho)$, sau đó resize cưỡng bức về kích thước chuẩn ($64\times 64$ hoặc $224\times 224$). Hệ quả là một **Lymphocyte** vốn rất nhỏ ($\approx 7\text{–}10\,\mu\text{m}$, chỉ bằng $1.1\text{–}1.3\times$ đường kính hồng cầu) bị phóng đại lấp đầy khung hình giống hệt một **Monocyte** ($\approx 15\text{–}20\,\mu\text{m}$, gấp $2\text{–}2.5\times$ hồng cầu). Đây là nguyên nhân chính khiến cả `MobileNetV2_CLAHE_ROI` (87.98%) và `ResNet50_CLAHE_ROI` (88.46%) thấp hơn nhẹ so với `MobileNetV2_Raw` (88.50%), và riêng lớp `MONOCYTE` có tới 153/620 mẫu bị nhầm sang `NEUTROPHIL`.
3. **Bắt nhầm tiểu cầu lân cận khi gom cụm nhân:** Pipeline gốc gom mọi contour có diện tích $\ge 180\,\text{px}^2$ nằm trong bán kính $75\,\text{px}$ quanh nhân chính mà không kiểm tra tỉ lệ diện tích. Khi có tiểu cầu nhuộm tím nằm gần bạch cầu, khung ROI bị kéo lệch tâm và mở rộng bất thường.
4. **Trộn lẫn màu Nhân – Bào tương – Hồng cầu & Mất chi tiết hạt vi thể khi hạ mẫu sớm:** Ở pipeline gốc, 12 đặc trưng màu sắc được tính gộp trên toàn bộ vùng ROI (trộn lẫn nhân tím, bào tương, hồng cầu và nền huyết tương trắng), đồng thời đặc trưng kết cấu chỉ tính sau khi hạ mẫu xuống $64\times 64$ làm mờ mất các hạt đặc hiệu kích thước $1\text{–}2\,\text{px}$. Trong huyết học lâm sàng, tiêu chuẩn phân biệt **Eosinophil** với **Neutrophil** là các **hạt ái toan đỏ cam** nằm sát trong *vành bào tương nội vi*, còn tiêu chuẩn phân biệt **Monocyte** với **Neutrophil** là **vết lõm hình hạt đậu (concavity)** của nhân, **chất nhiễm sắc mịn thưa** và **bào tương màu xám-lam**.

**Mục tiêu cải tiến Mục 1.4:** Thiết kế và cài đặt pipeline xử lý ảnh số cải tiến (`src/improved_pipeline.py`) khắc phục triệt để cả 4 hạn chế trên theo đúng thứ tự vật lý của quá trình tạo ảnh, đồng thời triển khai song song nhánh tích hợp Học sâu (`notebooks/train_wbc_improved_1_4_colab.ipynb`: `ResNet50 + CBAM Attention + Fixed-Scale ROI + Grad-CAM`).

---

## 1.4.2. Cơ sở lý thuyết và 4 cải tiến đề xuất

### Cải tiến 1: Khử viền đen xoay bằng Liên thông biên kết hợp Điền nền huyết tương (Border-Artifact Clean)

Một điểm ảnh chỉ được xác định là viền đen xoay khi thỏa mãn đồng thời hai điều kiện: (a) độ sáng kênh $V$ trong không gian HSV thấp ($V(x,y) \le T_v$, chọn $T_v = 25$), và (b) thuộc một thành phần liên thông 8-lân cận $C_k$ có tiếp xúc trực tiếp với biên ngoài $\partial\Omega$ của ảnh $H \times W$:

$$M_{\text{border}}(x,y) = \begin{cases} 1, & \text{nếu } (x,y) \in C_k \text{ và } C_k \cap \partial\Omega \neq \emptyset \\ 0, & \text{ngược lại} \end{cases}$$

Điều kiện tiếp xúc biên $C_k \cap \partial\Omega \neq \emptyset$ đảm bảo **tuyệt đối không xóa nhầm** các nhân bạch cầu nhuộm đậm nằm bên trong tiêu bản. Mặt nạ được giãn nhẹ bằng phần tử cấu trúc hình elip $B_7$ kích thước $7\times 7$ ($M'_{\text{border}} = M_{\text{border}} \oplus B_7$) để bao trọn dải răng cưa xám-đen ở mép xoay, rồi thay thế bằng màu nền huyết tương ước lượng tại phân vị thứ 75 trên vùng tiêu bản hợp lệ $\Omega_{\text{valid}} = \Omega \setminus M'_{\text{border}}$:

$$\mathbf{c}_{\text{bg}} = \operatorname{Percentile}_{75}\big(\{\mathbf{I}(x,y) \mid (x,y) \in \Omega_{\text{valid}}\}\big)$$

Việc thực hiện **BorderClean trước khi lọc Bilateral ($d=7, \sigma_c=\sigma_s=50$) và CLAHE** là bắt buộc về thứ tự toán học: nếu lọc hoặc tính CLAHE trước, bậc nhảy biên $(0 \rightarrow 210)$ sẽ làm lệch hoàn toàn hàm phân bố tích lũy (CDF) của các ô lưới $8\times 8$ quanh rìa ảnh. Giá trị giới hạn cắt của CLAHE cũng được tinh chỉnh từ `2.5` xuống `2.0` để tăng độ bảo toàn cấu trúc (`SSIM_Valid` tăng từ `0.8347` lên `0.8640`).

### Cải tiến 2: Phân đoạn Song vùng Nhân – Bào tương Nội vi Lọc Huyết tương (Dual-Zone Segmentation)

Trên vùng hợp lệ $\Omega_{\text{valid}}$, bản đồ nhân tím lai ghép HSV–LAB triệt tiêu hồng cầu (vốn có $b^* > 128$):

$$P(x,y) = \operatorname{clip}\Big(\big(0.55\,S(x,y) + 0.45\cdot 2\max(0, 128 - b^*(x,y))\big)\cdot \mathbb{I}_{[95,168]}(H(x,y)),\, 0,\, 255\Big)$$

Sau khi phân ngưỡng tự động Otsu (sàn $T_{\min} = 30$) và lọc hình thái học **Opening** ($B_5$) $\rightarrow$ **Closing** ($B_{11}$, 2 vòng), thuật toán áp dụng **ngưỡng kép lọc tiểu cầu** dựa trên khoảng cách Euclid và tỉ lệ diện tích so với thùy nhân lớn nhất $C_{\max}$:

$$C_j \in \mathcal{C}_{\text{nucleus}} \iff \| \boldsymbol{\mu}(C_j) - \boldsymbol{\mu}(C_{\max}) \|_2 \le 55\,\text{px} \;\;\wedge\;\; \operatorname{Area}(C_j) \ge 0.12 \cdot \operatorname{Area}(C_{\max})$$

Từ mặt nạ nhân $M_{\text{nuc}}$, hệ thống tách hai mặt nạ bào tương chuyên biệt bằng phép hiệu giãn hình thái học kết hợp **lọc nền huyết tương trắng** ($\Omega_{\text{cell}} = \{(x,y) \mid S(x,y) \ge 18 \vee L^*(x,y) \le 218\}$):

$$M_{\text{cyto\_inner}} = \big((M_{\text{nuc}} \oplus B_{23}) \setminus (M_{\text{nuc}} \oplus B_5)\big) \cap \Omega_{\text{valid}} \cap \Omega_{\text{cell}}$$

$$M_{\text{cyto\_ring}} = \big((M_{\text{nuc}} \oplus B_{37}) \setminus (M_{\text{nuc}} \oplus B_5)\big) \cap \Omega_{\text{valid}}$$

Trong đó $M_{\text{cyto\_ring}}$ (bán kính $\approx 18\,\text{px}$) xác định toàn bộ ranh giới ngoài của tế bào phục vụ định vị hộp giới hạn WBC, còn **$M_{\text{cyto\_inner}}$ (bán kính nội vi $2\text{–}11\,\text{px}$, đã loại nền huyết tương trắng)** ôm sát lớp bào tương thực sự ngay quanh màng nhân (đặc biệt chính xác với vành bào tương hình liềm mỏng của Lymphocyte) và ngăn chặn hồng cầu ở xa tràn vào gây nhiễu sắc đỏ.

### Cải tiến 3: Cắt ROI Cố định Tỉ lệ (Fixed-Scale Centered ROI $160\times 160$) với Reflect Padding

Trọng tâm cụm nhân được xác định qua mô-men không gian bậc nhất của $M_{\text{nuc}}$: $(c_x, c_y) = (m_{10}/m_{00},\, m_{01}/m_{00})$. Hệ thống cắt một cửa sổ vuông **cố định kích thước vật lý $160\times 160\,\text{px}$** tâm $(c_x, c_y)$ với đệm biên phản xạ gương `BORDER_REFLECT_101` khi tế bào nằm gần mép ảnh. Giải pháp này bảo toàn 100% tỉ lệ kích thước thực của bạch cầu so với hồng cầu xung quanh.

### Cải tiến 4: Bộ đặc trưng Hình thái – Huyết học – Kết cấu Độ phân giải cao (418 chiều) & Tinh chỉnh mô hình

Vector đặc trưng được thiết kế gồm **418 chiều** chia thành 4 nhóm rõ ràng, không trùng lặp:

| Nhóm đặc trưng (Chỉ số mảng) | Số chiều | Chi tiết toán học & Ý nghĩa Xử lý ảnh / Huyết học |
| :--- | :---: | :--- |
| **1. Hình thái, Độ lõm & Bất biến Hu** `[0:21]` | 21 | 14 chỉ số hình học: `Total Area`, `Main Area`, `Perimeter`, `Circularity` ($4\pi A/P^2$), `Solidity` ($A/A_{\text{hull}}$), **Độ lõm hạt đậu `Concavity Area`** ($A_{\text{hull}} - A$) & **`Concavity Ratio`**, `Extent`, `Eccentricity`, `Aspect Ratio`, `Equiv Diameter`, `N/C Area Ratio` ($A_{\text{nuc}}/160^2$), `Contour Lobes`, `Watershed Lobes` + **7 Log-Hu Moments** ($\phi_1 \dots \phi_7$). |
| **2. Màu Song vùng, Nhiễm sắc & Huyết học** `[21:61]` | 40 | **Nhân (15):** Mean/Std LAB & HSV trên $M_{\text{nuc}}$ + 3 đặc trưng độ thô chất nhiễm sắc nội nhân ($\sigma_I, \sigma_{|\nabla^2 I|}, \mu_{\|\nabla I\|}$ — phân biệt nhân thô phân thùy của Neutrophil với nhân mịn của Monocyte). **Bào tương Nội vi (20):** Mean, Std, $P_{85}$ LAB & HSV + 2 đặc trưng độ hạt vi thể ($\sigma_{|\nabla^2 I|}, \mu_{\|\nabla I\|}$) trên $M_{\text{cyto\_inner}}$. **5 chỉ số huyết học:** Tỉ lệ hạt ái toan $R_{\text{eos}} = \operatorname{mean}(a^* > 136 \wedge S > 35)$, tỉ lệ bào tương xám-lam Monocyte $R_{\text{mono}} = \operatorname{mean}(b^* < 126 \wedge a^* < 134)$, và $(\Delta L^*, \Delta a^*, \Delta b^*)$. |
| **3. Kết cấu Vi thể High-Res $128\times 128$** `[61:94]` | 33 | Trích trên ROI độ phân giải cao **$128\times 128$** (tránh mất hạt vi thể do hạ mẫu sớm): **5 thuộc tính Haralick GLCM** ($d \in \{1,2\}$, 4 hướng) + **28 bin Uniform LBP** đa bán kính $(P=8, R=1)$ và $(P=16, R=2)$. |
| **4. Gradient Định hướng HOG** `[94:418]` | 324 | Trích trên Fixed-Scale ROI sạch viền $64\times 64$ (`orientations=9`, `cell=16x16`, `block=2x2`, chuẩn hóa `L2-Hys`). |

Trên không gian đặc trưng 418 chiều này, Mục 1.4 triển khai và đối sánh đồng bộ 4 cấu hình mô hình cải tiến: **Random Forest tinh chỉnh**, **Calibrated RBF-SVM (`C=10.0`)**, **Histogram-based Gradient Boosting (`HistGradientBoostingClassifier`, `max_iter=350, lr=0.06, max_leaf_nodes=45, l2=1.0`)** và **Soft-Voting Ensemble (`SVM + HistGB + MLP`)**, bên cạnh notebook Học sâu **`ResNet50 + CBAM Attention + Grad-CAM`** (`notebooks/train_wbc_improved_1_4_colab.ipynb`).

---

## 1.4.3. Sơ đồ thuật toán và Mã giả Pipeline Cải tiến

```mermaid
flowchart LR
    A["Ảnh đầu vào BGR\n(320×240, có viền đen xoay)"] --> B["Cải tiến 1:\nKhử viền xoay liên thông biên\n+ Điền nền Percentile-75"]
    B --> C["Bilateral Filter (d=7)\n+ CLAHE kênh L* (clip=2.0)"]
    C --> D["Cải tiến 2:\nHybrid HSV+LAB + Otsu\n+ Morphology + Lọc tiểu cầu"]
    D --> E1["Mặt nạ Nhân M_nuc\n+ Độ lõm & Nhiễm sắc"]
    D --> E2["Vành Bào tương Nội vi\nM_cyto_inner (Lọc huyết tương)"]
    E1 --> F["Cải tiến 3:\nFixed-Scale ROI 160×160\n(BORDER_REFLECT_101)"]
    E1 --> G["Cải tiến 4: Vector 418 chiều\n(Hình thái+Hu | Song vùng+Huyết học | High-Res GLCM+LBP | HOG)"]
    E2 --> G
    F --> G
    G --> H["HistGradientBoosting /\nSoft-Voting Ensemble"]
    H --> I["Nhãn 4 dòng Bạch cầu\n+ Xác suất tin cậy"]
```

**Mã giả thuật toán Pipeline Cải tiến 1.4 (`extract_improved_features`):**

```text
Thuật toán 1.4: Trích xuất đặc trưng Song vùng Nội vi & Cắt ROI Cố định Tỉ lệ
Đầu vào : Ảnh kính hiển vi I_bgr (H x W x 3)
Đầu ra  : Vector đặc trưng F có kích thước 418 chiều

1.  Tìm các thành phần liên thông tối (V <= 25) tiếp giáp biên ảnh -> giãn elip 7x7 -> M_border.
2.  Thay thế pixel thuộc M_border bằng Percentile_75(I_bgr[valid]) -> I_clean.
3.  I_denoise <- BilateralFilter(I_clean, d=7, sigmaColor=50, sigmaSpace=50).
4.  I_enh <- CLAHE_on_L_channel(I_denoise, clipLimit=2.0, tileGrid=(8,8)).
5.  Tính bản đồ nhân tím P = clip((0.55*S + 0.45*2*max(0, 128 - b*))*I(95<=H<=168)) trên vùng valid.
6.  Phân ngưỡng Otsu (sàn 30) -> Opening(5x5) -> Closing(11x11, iter=2) -> lọc contour >= 180 px².
7.  Chọn thùy lớn nhất C_max; gom C_j có dist <= 55 px VÀ Area >= 0.12*Area(C_max) -> M_nuc.
8.  Tạo Vành Bào tương Nội vi: M_cyto_inner <- ((M_nuc ⊕ B_23) \ (M_nuc ⊕ B_5)) ∩ valid ∩ (S>=18 ∨ L*<=218).
9.  Tính trọng tâm (cx, cy) của M_nuc; cắt cửa sổ cố định 160x160 với BORDER_REFLECT_101 -> ROI_160.
10. Trích 21 đặc trưng Hình thái, Độ lõm hạt đậu (Concavity) & 7 Log-Hu Moments từ M_nuc.
11. Trích 40 đặc trưng Màu, Độ thô Nhiễm sắc (Laplacian/Sobel) & Chỉ số Huyết học (Eos/Mono) trên M_nuc và M_cyto_inner.
12. Resize ROI_160 về 128x128 ảnh xám -> trích 5 GLCM + 28 Uniform LBP (R=1, R=2).
13. Resize tiếp về 64x64 ảnh xám -> trích 324 đặc trưng HOG (9 hướng, cell 16x16, block 2x2).
14. Ghép nối F = [Morph(21), DualColorHema(40), HighResTex(33), HOG(324)] -> Trả về F (418 chiều).
```

---

## 1.4.4. Minh họa trực quan kết quả cải tiến

Hình minh họa 300 DPI tại `outputs/figures/05_improvements/improvement_1_4_visual_comparison.png` đối chiếu trực tiếp 5 trạng thái xử lý trên cả 4 dòng bạch cầu thật:
- **Cột 1 $\rightarrow$ Cột 2:** Toàn bộ 4 góc tam giác đen xoay ở ảnh gốc được khử sạch và đồng nhất tự nhiên với màu nền tiêu bản.
- **Cột 3 (Song vùng Nhân – Bào tương Nội vi):** Nhân bạch cầu được tô xanh lá, vành bào tương nội vi lọc huyết tương được tô cam đỏ. Đặc biệt ở hàng **`LYMPHOCYTE`**, mặt nạ cam đỏ chỉ ôm đúng **dải bào tương mỏng hình liềm lệch một bên** đặc trưng của tế bào lympho mà không tràn ra nền trắng; ở hàng **`MONOCYTE`**, cụm tiểu cầu tím phía dưới bên trái bị loại bỏ hoàn toàn.
- **Cột 4 (ROI gốc) vs Cột 5 (ROI Cải tiến $160\times 160$):** Cột 5 bảo toàn hoàn hảo kích thước nhỏ gọn của `LYMPHOCYTE` và kích thước khổng lồ của `MONOCYTE` đặt cạnh các hồng cầu tham chiếu, đồng thời sạch bóng viền đen góc ảnh.

---

## 1.4.5. Nhận xét và kết luận Mục 1.4

Chuỗi 4 cải tiến ở Mục 1.4 được thiết kế chặt chẽ từ bản chất quang học của ảnh hiển vi nhuộm Giemsa và hình thái học huyết học. Kết quả thực nghiệm kiểm chứng ở **Mục 2.2** xác nhận mỗi bước cải tiến đều đóng góp mức tăng đơn điệu dương (Ablation Study: `62.08% → 87.13% → 91.03% → 93.73% → 93.81%`), nâng Mean IoU định vị WBC trên BCCD từ `0.4091` lên **`0.8026`** và đưa độ chính xác phân loại trên 2.487 ảnh Test độc lập đạt **`93.81%` (`Macro-F1 = 93.89%`)** — vượt qua cả các mô hình CNN gốc huấn luyện trên GPU (`88.46%–88.50%`).

### Tài liệu tham khảo (Chuẩn IEEE)
- [1] R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, 4th ed. New York, NY, USA: Pearson, 2018.
- [2] K. Zuiderveld, "Contrast Limited Adaptive Histogram Equalization," in *Graphics Gems IV*, P. S. Heckbert, Ed. San Diego, CA, USA: Academic Press, 1994, pp. 474–485.
- [3] C. Tomasi and R. Manduchi, "Bilateral filtering for gray and color images," in *Proc. 6th Int. Conf. Computer Vision (ICCV)*, Bombay, India, 1998, pp. 839–846.
- [4] M.-K. Hu, "Visual pattern recognition by moment invariants," *IRE Trans. Inf. Theory*, vol. 8, no. 2, pp. 179–187, Feb. 1962.
- [5] T. Ojala, M. Pietikäinen, and T. Mäenpää, "Multiresolution gray-scale and rotation invariant texture classification with local binary patterns," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 24, no. 7, pp. 971–987, Jul. 2002.
- [6] S. Woo, J. Park, J.-Y. Lee, and I. S. Kweon, "CBAM: Convolutional Block Attention Module," in *Proc. Eur. Conf. Computer Vision (ECCV)*, Munich, Germany, 2018, pp. 3–19.
