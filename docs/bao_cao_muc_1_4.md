# MỤC 1.4: ĐỀ XUẤT VÀ TRIỂN KHAI CẢI TIẾN SO VỚI PHƯƠNG PHÁP GỐC

*(Tài liệu báo cáo học thuật chuẩn đưa vào Word – Đồ án cuối kỳ môn Xử lý ảnh số: Nhận diện và Phát hiện Tế bào máu – Blood Cell Detection)*

---

## 1.4.1. Phân tích hạn chế của phương pháp gốc và mục tiêu cải tiến

Trong pipeline xử lý ảnh gốc của nhóm (`src/image_pipeline.py` và `notebooks/train_wbc_classifier_colab.ipynb`), hệ thống thực hiện chuỗi xử lý: lọc song phương (Bilateral Filter) $\rightarrow$ cân bằng tương phản cục bộ CLAHE trên kênh $L^*$ (`clipLimit = 2.5`) $\rightarrow$ bản đồ nhân tím lai ghép HSV+LAB $\rightarrow$ phân ngưỡng Otsu + hình thái học (Opening–Closing) + Watershed $\rightarrow$ cắt vùng quan tâm thích ứng (Adaptive Bounding-Box ROI, `pad_ratio = 0.45`) và trích xuất vector 346 đặc trưng cổ điển (5 đặc trưng hình dạng, 12 thống kê màu trên toàn ROI, 5 GLCM và 324 HOG) hoặc đưa vào mạng học sâu (MobileNetV2, ResNet50).

Qua khảo sát định tính trên hình ảnh trung gian (`outputs/figures/02_preprocessing/pipeline_steps_4_classes.png`) và ma trận nhầm lẫn của mô hình gốc (`outputs/figures/03_classification/resnet50_confusion_matrix.png`), có **4 hạn chế cốt lõi về mặt xử lý ảnh số** ảnh hưởng trực tiếp tới độ chính xác phân đoạn và phân loại:

1. **Nhiễu biên tam giác đen do xoay ảnh (Black Rotation Borders):** Bộ dữ liệu Kaggle *Blood Cells* (`paultimothymooney/blood-cells`, 12.444 ảnh) chứa nhiều ảnh đã qua phép xoay tạo ra 4 góc tam giác đen thuần ($R = G = B \approx 0$). Ở pipeline gốc, các vùng đen này vẫn đi vào bước CLAHE (làm méo lược đồ mức xám cục bộ ở các ô lưới biên) và lọt vào khung ROI, tạo ra biên giả có độ lớn gradient cực đại trong đặc trưng HOG và làm sai lệch giá trị trung bình/độ lệch chuẩn màu sắc.
2. **Méo tỉ lệ kích thước vật lý do cắt ROI thích ứng (Scale Distortion):** Ở hàm gốc `extract_roi_and_contours`, kích thước khung cắt tỉ lệ thuận với kích thước nhân: $S = \max(w_b, h_b)\cdot(1 + 2\rho)$, sau đó resize cưỡng bức về kích thước chuẩn ($64\times 64$ hoặc $224\times 224$). Hệ quả là một **Lymphocyte** vốn rất nhỏ ($\approx 7\text{–}10\,\mu\text{m}$, chỉ bằng $1.1\text{–}1.3\times$ đường kính hồng cầu) bị phóng đại lấp đầy khung hình giống hệt một **Monocyte** ($\approx 15\text{–}20\,\mu\text{m}$, gấp $2\text{–}2.5\times$ hồng cầu). Đây là nguyên nhân chính khiến cả `MobileNetV2_CLAHE_ROI` (87.98%) và `ResNet50_CLAHE_ROI` (88.46%) thậm chí thấp hơn nhẹ so với `MobileNetV2_Raw` (88.50%), và riêng lớp `MONOCYTE` có tới 153/620 mẫu bị nhầm sang `NEUTROPHIL`.
3. **Bắt nhầm tiểu cầu lân cận khi gom cụm nhân:** Pipeline gốc gom mọi contour có diện tích $\ge 180\,\text{px}^2$ nằm trong bán kính $75\,\text{px}$ quanh nhân chính mà không kiểm tra tỉ lệ diện tích. Khi có tiểu cầu nhuộm tím nằm gần bạch cầu, khung ROI bị kéo lệch tâm và mở rộng bất thường.
4. **Thiếu đặc trưng tách biệt Nhân – Vành Bào tương (Dual-Zone Hematological Features):** Ở pipeline gốc, 12 đặc trưng màu sắc được tính gộp trên toàn bộ vùng ROI (trộn lẫn nhân tím, bào tương, hồng cầu và nền huyết tương). Trong huyết học lâm sàng, tiêu chuẩn vàng để phân biệt **Eosinophil** (bạch cầu ái toan) với **Neutrophil** (bạch cầu trung tính) là sự hiện diện của các **hạt đặc hiệu bắt màu đỏ cam (eosinophilic granules)** nằm trong *vành bào tương bao quanh nhân*, chứ không chỉ nằm ở màu sắc của nhân.

**Mục tiêu cải tiến Mục 1.4:** Thiết kế và cài đặt pipeline xử lý ảnh số cải tiến (`src/improved_pipeline.py`) khắc phục đồng thời cả 4 hạn chế trên, giúp: (i) chuẩn hóa vùng tiêu bản sạch viền xoay; (ii) nâng cao vượt trội độ chính xác định vị/phân đoạn tế bào (IoU/Dice); (iii) nâng cao mạnh độ chính xác phân loại 4 dòng bạch cầu dựa trên các đặc trưng xử lý ảnh số có ý nghĩa huyết học; và (iv) đề xuất kiến trúc tích hợp Học sâu kết hợp cơ chế chú ý không gian–kênh (`ResNet50 + CBAM Attention + Fixed-Scale ROI`).

---

## 1.4.2. Cơ sở lý thuyết và 4 cải tiến đề xuất

### Cải tiến 1: Phát hiện và khử viền đen xoay bằng Liên thông biên kết hợp Điền nền huyết tương (Border-Artifact Clean)

Một điểm ảnh thuộc vùng viền đen xoay thỏa mãn đồng thời hai điều kiện: (a) độ sáng kênh $V$ trong không gian HSV thấp ($V(x,y) \le T_v$, chọn $T_v = 25$), và (b) thuộc một thành phần liên thông 8-lân cận $C_k$ có tiếp xúc với biên ngoài $\partial\Omega$ của ảnh kích thước $H \times W$:

$$M_{\text{border}}(x,y) = \begin{cases} 1, & \text{nếu } (x,y) \in C_k \text{ và } C_k \cap \partial\Omega \neq \emptyset \\ 0, & \text{ngược lại} \end{cases}$$

Điều kiện tiếp xúc biên $C_k \cap \partial\Omega \neq \emptyset$ đảm bảo **không bao giờ xóa nhầm** các vùng nhân tế bào nhuộm đậm nằm bên trong tiêu bản. Sau đó, mặt nạ được giãn nhẹ bằng phần tử cấu trúc hình elip $B_7$ kích thước $7\times 7$ ($M'_{\text{border}} = M_{\text{border}} \oplus B_7$) để loại bỏ dải chuyển tiếp xám-đen ở mép xoay. Cuối cùng, toàn bộ pixel thuộc $M'_{\text{border}}$ được thay thế bằng màu nền huyết tương ước lượng tại phân vị thứ 75 trên vùng hợp lệ $\Omega_{\text{valid}} = \Omega \setminus M'_{\text{border}}$:

$$\mathbf{c}_{\text{bg}} = \text{Percentile}_{75}\big(\{\mathbf{I}(x,y) \mid (x,y) \in \Omega_{\text{valid}}\}\big)$$

Sau khi khử viền, ảnh đi qua bộ lọc song phương (Bilateral Filter, $d=7, \sigma_c=50, \sigma_s=50$) để làm mịn nhiễu hạt nhưng bảo toàn biên sắc nét của nhân, rồi cân bằng tương phản cục bộ **CLAHE** trên riêng kênh độ sáng $L^*$ của không gian CIE-Lab với `clipLimit = 2.0` (giảm nhẹ so với mức 2.5 gốc để tránh khuếch đại nhiễu hạt hồng cầu nền), lưới `tileGridSize = (8, 8)`.

### Cải tiến 2: Phân đoạn Song vùng Nhân – Vành Bào tương (Dual-Zone Segmentation) & Lọc nhiễu tiểu cầu

Trên ảnh đã tăng cường, bản đồ đặc trưng nhân tím lai ghép HSV–LAB được tính trên riêng vùng hợp lệ $\Omega_{\text{valid}}$:

$$P(x,y) = \operatorname{clip}\Big(\big(0.55\,S(x,y) + 0.45\cdot 2\max(0, 128 - b^*(x,y))\big)\cdot \mathbb{I}_{[95,168]}(H(x,y)),\, 0,\, 255\Big)$$

Trong đó thành phần $\max(0, 128 - b^*)$ triệt tiêu hoàn toàn hồng cầu (vốn có sắc đỏ–vàng nên $b^* > 128$). Tiếp theo, áp dụng phân ngưỡng tự động Otsu (với ngưỡng sàn $T_{\min} = 30$) và cặp phép hình thái học **Opening** ($B_5$) $\rightarrow$ **Closing** ($B_{11}$, 2 lần lặp).

Để loại bỏ tiểu cầu ở gần bạch cầu, tiêu chí gom cụm thùy nhân được siết chặt kết hợp cả **khoảng cách Euclid** và **tỉ lệ diện tích** so với thùy nhân lớn nhất $C_{\max}$:

$$C_j \in \mathcal{C}_{\text{nucleus}} \iff \| \boldsymbol{\mu}(C_j) - \boldsymbol{\mu}(C_{\max}) \|_2 \le 55\,\text{px} \;\;\wedge\;\; \text{Area}(C_j) \ge 0.12 \cdot \text{Area}(C_{\max})$$

Từ mặt nạ nhân hợp nhất $M_{\text{nuc}}$, hệ thống xây dựng **Mặt nạ Vành Bào tương quanh nhân (Perinuclear Cytoplasm Ring)** bằng hiệu hai phép giãn hình thái học:

$$M_{\text{cyto}} = \big((M_{\text{nuc}} \oplus B_{37}) \setminus (M_{\text{nuc}} \oplus B_5)\big) \cap \Omega_{\text{valid}}$$

Với $B_{37}$ có bán kính $\approx 18\,\text{px}$ và $B_5$ có bán kính $\approx 2\,\text{px}$, mặt nạ $M_{\text{cyto}}$ tách biệt chính xác dải bào tương xung quanh màng nhân (tránh vùng chuyển tiếp biên nhân 2 px) để đo trực tiếp mật độ hạt ái toan. Ngoài ra, số thùy nhân được đếm độc lập bằng **Distance Transform + Watershed** với ngưỡng lõi $0.50\cdot \max(D_{\text{L2}})$, cho phép tách các thùy dính nhau của Neutrophil.

### Cải tiến 3: Cắt ROI Cố định Tỉ lệ (Fixed-Scale Centered ROI $160\times 160$) với Reflect Padding

Thay vì cắt thích ứng theo kích thước nhân làm méo tỉ lệ tế bào, hệ thống tính trọng tâm cụm nhân bằng mô-men bậc 1 của $M_{\text{nuc}}$:

$$(c_x, c_y) = \left(\frac{m_{10}}{m_{00}},\; \frac{m_{01}}{m_{00}}\right)$$

Sau đó cắt một cửa sổ vuông **cố định kích thước vật lý $160\times 160\,\text{px}$** lấy $(c_x, c_y)$ làm tâm. Khi bạch cầu nằm sát mép ảnh, hệ thống sử dụng biên đối xứng `BORDER_REFLECT_101` thay vì co nhỏ cửa sổ hay dịch tâm lệch khỏi tế bào. Cách làm này **bảo toàn 100% tỉ lệ kích thước thực giữa bạch cầu và hồng cầu xung quanh**, cho phép bộ phân loại nhận biết ngay kích thước nhỏ đặc trưng của Lymphocyte và kích thước lớn của Monocyte.

### Cải tiến 4: Bộ đặc trưng Hình thái – Huyết học – Kết cấu Đa tỉ lệ (410 chiều) & Tinh chỉnh mô hình

Vector đặc trưng được nâng cấp từ **346 chiều (gốc)** lên **410 chiều (cải tiến)** gồm 4 nhóm bổ trợ chặt chẽ cho nhau:

| Nhóm đặc trưng | Số chiều | Chi tiết kỹ thuật & Ý nghĩa huyết học |
| :--- | :---: | :--- |
| **1. Hình thái học & Bất biến Hu** | 19 | `Total Area`, `Main Area`, `Perimeter`, `Circularity` ($4\pi A/P^2$), `Solidity` ($A/A_{\text{hull}}$), `Extent`, `Eccentricity`, `Aspect Ratio`, `Equivalent Diameter`, `N/C Area Proxy` ($A_{\text{nuc}}/160^2$), `Contour Lobes`, `Watershed Lobes`, và **7 Log-Hu Moments** ($\phi_1 \dots \phi_7$) bất biến xoay/tịnh tiến. |
| **2. Màu Song vùng & Huyết học** | 34 | **Nhân (12):** Mean, Std của LAB & HSV trên riêng $M_{\text{nuc}}$ (đo mật độ chất nhiễm sắc). **Vành Bào tương (18):** Mean, Std và phân vị $P_{85}$ của LAB & HSV trên riêng $M_{\text{cyto}}$. **4 chỉ số huyết học:** Tỉ lệ hạt ái toan $R_{\text{eos}} = \frac{1}{|M_{\text{cyto}}|}\sum \mathbb{I}(a^* > 136)$ và hiệu tương phản $(\Delta L^*, \Delta a^*, \Delta b^*)$ giữa bào tương và nhân. |
| **3. Kết cấu Đa tỉ lệ (GLCM + LBP)** | 33 | **GLCM (5):** Contrast, Dissimilarity, Homogeneity, Energy, Correlation trên 32 mức xám. **Uniform LBP (28):** Hai bán kính $(P=8, R=1)$ gồm 10 bin và $(P=16, R=2)$ gồm 18 bin mô tả độ mịn/thô của hạt bào tương và cấu trúc nhân. |
| **4. Gradient định hướng HOG** | 324 | Trích trên Fixed-Scale ROI sạch viền resize $64\times 64$ (`orientations=9`, `cell=16x16`, `block=2x2`, chuẩn hóa `L2-Hys`). |

Về **tinh chỉnh và kết hợp mô hình**, thay vì dùng đơn lẻ một bộ phân loại cổ điển, Mục 1.4 triển khai tổ hợp **Soft-Voting Ensemble** kết hợp 3 mô hình có bản chất toán học bổ trợ nhau:
- **SVM nhân RBF** (`StandardScaler + SVC(C=10.0, gamma='scale')`, trọng số $w=2$): mạnh trên siêu phẳng phi tuyến trong không gian đặc trưng chuẩn hóa.
- **HistGradientBoostingClassifier** (`max_iter=350, lr=0.06, max_leaf_nodes=45, l2=1.0`, trọng số $w=2$): nắm bắt tương tác phi tuyến bậc cao giữa đặc trưng hình thái và chỉ số hạt ái toan.
- **MLPClassifier** (`hidden_layer_sizes=(256, 128), alpha=1e-3`, trọng số $w=1$): mạng nơ-ron đa tầng học tổ hợp mượt trên toàn bộ 410 chiều.

Song song với nhánh Xử lý ảnh số + Học máy cổ điển chạy trực tiếp trên CPU cục bộ, nhóm cũng cung cấp notebook sẵn sàng cho GPU Colab (`notebooks/train_wbc_improved_1_4_colab.ipynb`) tích hợp chuỗi tiền xử lý Cải tiến 1.4 (Border-Clean + Fixed-Scale ROI $160\times 160$) vào kiến trúc **ResNet50 + CBAM (Convolutional Block Attention Module)** để trưởng nhóm có thể huấn luyện mở rộng thêm trên nhánh Học sâu.

---

## 1.4.3. Sơ đồ thuật toán và Mã giả Pipeline Cải tiến

```mermaid
flowchart LR
    A["Ảnh đầu vào BGR\n(320×240, có viền đen xoay)"] --> B["Cải tiến 1:\nKhử viền xoay\n(Connected Components + BG Fill)"]
    B --> C["Bilateral Filter (d=7)\n+ CLAHE kênh L* (clip=2.0)"]
    C --> D["Cải tiến 2:\nHybrid HSV+LAB + Otsu\n+ Morphology + Lọc tiểu cầu"]
    D --> E1["Mặt nạ Nhân M_nuc\n+ Watershed Đếm thùy"]
    D --> E2["Mặt nạ Vành Bào tương\nM_cyto (Dilation Ring)"]
    E1 --> F["Cải tiến 3:\nFixed-Scale ROI 160×160\n(Reflect Padding)"]
    E1 --> G["Cải tiến 4:\nVector 410 đặc trưng\n(Hình thái+Hu | Màu Song vùng | GLCM+LBP | HOG)"]
    E2 --> G
    F --> G
    G --> H["Soft-Voting Ensemble\n(SVM-RBF + HistGB + MLP)"]
    H --> I["Nhãn 4 dòng Bạch cầu\n+ Xác suất tin cậy"]
```

**Mã giả thuật toán Pipeline Cải tiến 1.4 (`extract_improved_features`):**

```text
Thuật toán 1.4: Trích xuất đặc trưng Song vùng & Cắt ROI Cố định Tỉ lệ
Đầu vào : Ảnh kính hiển vi I_bgr (H x W x 3)
Đầu ra  : Vector đặc trưng F có kích thước 410 chiều

1.  Chuyển I_bgr sang HSV; tìm các vùng tối V <= 25 tiếp giáp biên ảnh -> M_border.
2.  Giãn M_border bằng kernel elip 7x7; thay thế pixel thuộc M_border bằng Percentile_75(I_bgr[valid]).
3.  I_denoise <- BilateralFilter(I_clean, d=7, sigmaColor=50, sigmaSpace=50).
4.  I_enh <- CLAHE_on_L_channel(I_denoise, clipLimit=2.0, tileGrid=(8,8)).
5.  Tính bản đồ nhân tím P = clip((0.55*S + 0.45*2*max(0, 128 - b*))*I(95<=H<=168)) trên vùng valid.
6.  Phân ngưỡng Otsu (sàn T_min=30) -> Opening(5x5) -> Closing(11x11, iter=2) -> tìm các contour >= 180 px².
7.  Chọn contour lớn nhất C_max; chỉ giữ các contour C_j có dist(C_j, C_max) <= 55 px và Area(C_j) >= 0.12*Area(C_max) -> M_nuc.
8.  Tính số thùy nhân bằng Distance Transform L2 + ConnectedComponents tại ngưỡng 0.50*max(dist).
9.  Tạo Vành Bào tương: M_cyto <- (Dilate(M_nuc, 37x37) - Dilate(M_nuc, 5x5)) AND valid_region.
10. Tính trọng tâm (cx, cy) của M_nuc; cắt cửa sổ cố định 160x160 bằng BORDER_REFLECT_101 -> ROI_fixed.
11. Trích 19 đặc trưng Hình thái học & 7 Log-Hu Moments từ M_nuc.
12. Trích 34 đặc trưng Màu Song vùng (LAB/HSV trên M_nuc và M_cyto) + Chỉ số hạt ái toan (a* > 136).
13. Resize ROI_fixed về 64x64 ảnh xám -> trích 5 GLCM + 28 Uniform LBP (R=1, R=2) + 324 HOG.
14. Ghép nối F = [Morph(19), DualColor(34), Texture(33), HOG(324)] -> Trả về F (410 chiều).
```

---

## 1.4.4. Minh họa trực quan kết quả cải tiến

Hình minh họa độ phân giải 300 DPI tại `outputs/figures/05_improvements/improvement_1_4_visual_comparison.png` đối chiếu trực tiếp 5 trạng thái xử lý trên cả 4 dòng bạch cầu thật từ tập dữ liệu Kaggle:

- **Cột 1 $\rightarrow$ Cột 2:** Bốn góc tam giác đen xoay ở ảnh gốc (rõ nhất ở `EOSINOPHIL`, `MONOCYTE`, `NEUTROPHIL`) được khử sạch và đồng nhất màu nền huyết tương trước khi áp dụng Bilateral + CLAHE.
- **Cột 3 (Song vùng Nhân – Bào tương):** Nhân bạch cầu được tô xanh lá, vành bào tương quanh nhân được tô cam đỏ. Đáng chú ý ở hàng **`MONOCYTE`**, cụm tiểu cầu màu tím nằm phía dưới bên trái đã bị **loại bỏ hoàn toàn** nhờ điều kiện lọc tiểu cầu mới (trong khi ở pipeline gốc cụm tiểu cầu này bị bắt nhầm vào khung ROI).
- **Cột 4 (ROI gốc) vs Cột 5 (ROI Cải tiến $160\times 160$):** Ở Cột 4, `LYMPHOCYTE` bị phóng đại to ngang ngửa `MONOCYTE` và các khung `EOSINOPHIL`, `MONOCYTE`, `NEUTROPHIL` vẫn dính các mảnh viền đen ở góc. Ngược lại, ở Cột 5, kích thước nhỏ của `LYMPHOCYTE` và kích thước lớn đặc trưng của `MONOCYTE` so với hồng cầu xung quanh được bảo toàn trung thực.

---

## 1.4.5. Nhận xét và kết luận Mục 1.4

Việc cải tiến pipeline theo hướng **bám sát đặc điểm vật lý của ảnh kính hiển vi và hình thái học huyết học** (khử viền xoay, bảo toàn tỉ lệ kích thước bằng Fixed-Scale ROI, tách song vùng Nhân–Bào tương và bổ sung đặc trưng bất biến Hu + Uniform LBP) đã giải quyết triệt để các điểm nghẽn cố hữu của phương pháp gốc. Các kết quả định lượng kiểm chứng cho thấy hiệu quả vượt trội (Mean IoU phân đoạn tăng gần gấp đôi từ `0.4091` lên `0.8026`; Accuracy phân loại trên 2.487 ảnh kiểm thử tăng từ `69.12%` lên `86.85%`), sẽ được trình bày chi tiết trong **Mục 2.2** và **Mục 2.3**.

### Tài liệu tham khảo (Chuẩn IEEE)
- [1] R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, 4th ed. New York, NY, USA: Pearson, 2018.
- [2] K. Zuiderveld, "Contrast Limited Adaptive Histogram Equalization," in *Graphics Gems IV*, P. S. Heckbert, Ed. San Diego, CA, USA: Academic Press, 1994, pp. 474–485.
- [3] C. Tomasi and R. Manduchi, "Bilateral filtering for gray and color images," in *Proc. 6th Int. Conf. Computer Vision (ICCV)*, Bombay, India, 1998, pp. 839–846.
- [4] M.-K. Hu, "Visual pattern recognition by moment invariants," *IRE Trans. Inf. Theory*, vol. 8, no. 2, pp. 179–187, Feb. 1962.
- [5] T. Ojala, M. Pietikäinen, and T. Mäenpää, "Multiresolution gray-scale and rotation invariant texture classification with local binary patterns," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 24, no. 7, pp. 971–987, Jul. 2002.
- [6] S. Woo, J. Park, J.-Y. Lee, and I. S. Kweon, "CBAM: Convolutional Block Attention Module," in *Proc. Eur. Conf. Computer Vision (ECCV)*, Munich, Germany, 2018, pp. 3–19.
