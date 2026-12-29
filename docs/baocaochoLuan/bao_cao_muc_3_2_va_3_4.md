# BÁO CÁO MỤC 3.2 (MẠCH NGHIÊN CỨU) & MỤC 3.4 (TRÍCH DẪN CHUẨN IEEE)

- **Sinh viên phụ trách**: **Duy Luân**
- **Mục barem**: **`3.2`** (**20đ**) & **`3.4`** (**20đ**)

---

## PHẦN A — MỤC `3.2`: Mạch Khảo sát → Xây dựng → Đánh giá giải pháp (4 chặng tiến hóa)

Dùng phần này làm **khung nối xuyên suốt** từ Chương 1 → Chương 3 → Chương 4 → Chương 5 → Chương 7 trong `docs/BaoCao_DoAn_XuLyAnhSo.docx`:

| Chặng | Vấn đề đặt ra | Giải pháp thực hiện | Kết quả chính | Quyết định chuyển chặng |
| :--- | :--- | :--- | :--- | :--- |
| **Chặng 1 — ML truyền thống (BCCD)** | Thử hướng cổ điển nhẹ, dễ giải thích | `SVM`, `RF` trên 346 đặc trưng màu/hình thái/kết cấu | Raw `40.5%` → DIP `68.88%` | DIP giúp tăng mạnh (+28.4%) nhưng trần ML cổ điển <70% → **chuyển sang Deep Learning** |
| **Chặng 2 — DL trên BCCD Kaggle** | Kiểm tra khả năng CNN trên ảnh máu | `MobileNetV2`, `ResNet50` trên `2,487` ảnh test BCCD | `88.5%–89.9%` Acc | Phát hiện BCCD chỉ xoay nhân bản từ ~348 tế bào gốc & có nhiễu nhãn → **cần bộ dữ liệu lớn đa bệnh viện** |
| **Chặng 3 — Cross-Domain v1** | Đánh giá khách quan không rò rỉ dữ liệu | Train/Val `PBC+Raabin` (`25,412`), tách **Unseen Matek** (`14,743`); thử `Bilateral+CLAHE+Reinhard+ROI` | v1 `88.03%` vs Raw `92.76%` (`MON F1 = 60.85%`) | Test độc lập rất khách quan nhưng tiền xử lý v1 làm hỏng sắc độ bào tương → **thiết kế lại Physics-DIP v2** |
| **Chặng 4 ★ — Cross-Domain v2 (Chốt)** | Khắc phục lệch quang học mà giữ nguyên đặc trưng sinh học | **Physics-DIP v2** (`Border Clean + Beer–Lambert WB + Gentle Unsharp + Full-Frame 224×224`) + `Stain-Aug` + `ResNet50+CBAM` + `3× TTA` | **`93.11%` Acc / `90.09%` Macro-F1 / `96.64%` EOS F1** (PSNR `24.16 dB`, SSIM `0.9885`, $\Delta E^*_{ab}$ giảm `79.6%`) | Vượt mọi mốc baseline và v1 → **chốt triển khai ứng dụng Demo Streamlit** |

*(Hình minh họa nối mạch sẵn có: `outputs/figures/03_classification/research_evolution_summary.png` và `outputs/figures/03_classification/crossdomain_v1_vs_v2_comparison.png`.)*

---

## PHẦN B — MỤC `3.4`: Danh mục Tài liệu Tham khảo chuẩn **IEEE** (đánh số theo thứ tự xuất hiện)

> **Quy tắc rà soát trước khi nộp báo cáo cuối**:
> 1. Mọi mục `[1]–[15]` bên dưới **phải có trích dẫn tương ứng trong thân bài**.
> 2. Không để sót tài liệu copy từ báo cáo cũ không còn dùng (ví dụ `YOLOv8`).
> 3. Giữ thống nhất định dạng IEEE: `A. B. Author, "Title," Journal/Conf., vol. X, no. Y, pp. Z–W, Year, doi: ...`

```text
[1] R. C. Gonzalez and R. E. Woods, Digital Image Processing, 4th ed. New York, NY, USA: Pearson, 2018.

[2] A. Acevedo, A. Merino, S. Alférez, Á. Molina, L. Boldú, and J. Rodellar, "A dataset of microscopic peripheral blood cell images for development of automatic recognition systems," Data in Brief, vol. 30, p. 105474, Jun. 2020, doi: 10.1016/j.dib.2020.105474.

[3] Z. M. Kouzehkanan, S. Saghari, S. Tavakoli, P. Rostami, M. Abaszadeh, F. Mirzadeh, E. S. Satlsar, M. Gheidishahran, F. Gorgi, S. Mohammadi, and R. Hosseini, "A large dataset of white blood cells containing cell locations and types, along with segmented nuclei and cytoplasm," Scientific Reports, vol. 12, no. 1, p. 1123, Jan. 2022, doi: 10.1038/s41598-021-04426-x.

[4] C. Matek, S. Schwarz, K. Spiekermann, and C. Marr, "Human-level recognition of blast cells in acute myeloid leukaemia with convolutional neural networks," Nature Machine Intelligence, vol. 1, no. 11, pp. 538–544, Nov. 2019, doi: 10.1038/s42256-019-0101-9.

[5] K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), Las Vegas, NV, USA, 2016, pp. 770–778, doi: 10.1109/CVPR.2016.90.

[6] S. Woo, J. Park, J.-Y. Lee, and I. S. Kweon, "CBAM: Convolutional block attention module," in Proc. Eur. Conf. Comput. Vis. (ECCV), Munich, Germany, 2018, pp. 3–19, doi: 10.1007/978-3-030-01234-2_1.

[7] R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, "Grad-CAM: Visual explanations from deep networks via gradient-based localization," in Proc. IEEE Int. Conf. Comput. Vis. (ICCV), Venice, Italy, 2017, pp. 618–626, doi: 10.1109/ICCV.2017.74.

[8] E. Reinhard, M. Adhikhmin, B. Gooch, and P. Shirley, "Color transfer between images," IEEE Comput. Graph. Appl., vol. 21, no. 5, pp. 34–41, Sep./Oct. 2001, doi: 10.1109/38.946629.

[9] K. Zuiderveld, "Contrast limited adaptive histogram equalization," in Graphics Gems IV, P. S. Heckbert, Ed. San Diego, CA, USA: Academic Press, 1994, pp. 474–485.

[10] C. Tomasi and R. Manduchi, "Bilateral filtering for gray and color images," in Proc. 6th Int. Conf. Comput. Vis. (ICCV), Bombay, India, 1998, pp. 839–846, doi: 10.1109/ICCV.1998.710815.

[11] J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, and L. Fei-Fei, "ImageNet: A large-scale hierarchical image database," in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), Miami, FL, USA, 2009, pp. 248–255, doi: 10.1109/CVPR.2009.5206848.

[12] I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in Proc. Int. Conf. Learn. Represent. (ICLR), New Orleans, LA, USA, 2019.

[13] A. Paszke et al., "PyTorch: An imperative style, high-performance deep learning library," in Adv. Neural Inf. Process. Syst. (NeurIPS), vol. 32, pp. 8024–8035, 2019.

[14] G. Bradski, "The OpenCV library," Dr. Dobb's J. Softw. Tools, vol. 25, no. 11, pp. 120–125, Nov. 2000.

[15] F. Pedregosa et al., "Scikit-learn: Machine learning in Python," J. Mach. Learn. Res., vol. 12, pp. 2825–2830, Oct. 2011.
```

### Bảng gợi ý vị trí trích dẫn trong thân bài
| Vị trí trong báo cáo | Trích dẫn cần chèn |
| :--- | :--- |
| Lý thuyết xử lý ảnh, Unsharp Masking, Histogram | `[1]`, `[9]`, `[10]` |
| So sánh tiền xử lý v1 (Reinhard, CLAHE, Bilateral) | `[8]`, `[9]`, `[10]` |
| Mô tả 3 bộ dữ liệu PBC, Raabin, Matek | `[2]`, `[3]`, `[4]` |
| Mô hình `ResNet50`, `CBAM`, `Grad-CAM` | `[5]`, `[6]`, `[7]` |
| Pretrained `ImageNet`, `AdamW`, phần mềm cài đặt | `[11]`, `[12]`, `[13]`, `[14]`, `[15]` |
