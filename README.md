# Phân loại 4 dòng Bạch cầu Đa bệnh viện (Cross-Domain WBC Classification — v2)

Đồ án cuối kỳ môn **Xử lý ảnh số (Digital Image Processing)** — Xây dựng hệ thống xử lý ảnh chuẩn vật lý quang học (**Physics-Based DIP v2**) kết hợp học sâu chú ý không gian–kênh (**ResNet50 + CBAM**) để phân loại **4 dòng tế bào bạch cầu trưởng thành** (`EOSINOPHIL`, `LYMPHOCYTE`, `MONOCYTE`, `NEUTROPHIL`) theo kịch bản **kiểm thử chéo bệnh viện độc lập (Cross-Domain External Validation)**.

## Điểm nhấn hệ thống (Bản chốt v2)

- **Dữ liệu chuẩn y khoa quốc tế (40,155 ảnh gốc từ 3 bệnh viện độc lập, 0% data leakage)**:
  - **Train / Validation (85% / 15%)**: `PBC Barcelona` (9,080 ảnh, Tây Ban Nha) + `Raabin-WBC` (16,332 ảnh, Iran) = **25,412 ảnh**.
  - **Unseen External Test (100% ngoài miền)**: `Matek / Munich AML-LMU` (14,743 ảnh, Đức).
- **Pipeline Tiền xử lý Chuẩn Vật lý (`Physics-DIP v2`)**:
  `Auto Border Clean (2 ngưỡng trễ)` → `Beer–Lambert Plasma White Balance (strength = 0.85)` → `Gentle Unsharp Masking (σ = 1.0, α = 0.35)` → `Resize toàn khung 224×224 (INTER_AREA / INTER_CUBIC)` + `Stain-Aware Augmentation`.
- **Kết quả chốt trên Bệnh viện Độc lập Matek / Munich AML-LMU (14,743 ảnh)**:
  - **Bậc 1a** — ML Ảnh gốc (`HistGradientBoosting`, 346-feat): `31.85% Acc` | `23.89% Macro-F1`
  - **Bậc 1b** — `ResNet50` Ảnh gốc (Raw): `91.34% Acc` | `87.25% Macro-F1`
  - **Bậc 2 (Tham chiếu)** — `ResNet50` Physics-DIP (WB + Unsharp): `90.86% Acc` | `86.34% Macro-F1`
  - **Bậc 3b (CHỐT ỨNG DỤNG ★)** — `ResNet50 + CBAM` (Physics-DIP + Stain-Aug + 3× TTA): **`93.11% Acc`** | **`90.09% Macro-F1`** | **`96.64% EOS F1`**

## Tài liệu & Hướng dẫn nhanh

- Cấu trúc dự án & quy ước đồng bộ nhóm: [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md)
- Phân công barem 330 điểm & tiến độ: [docs/CHECKLIST.md](docs/CHECKLIST.md)
- Chạy ứng dụng Demo Streamlit:
  ```bash
  source .venv/bin/activate
  streamlit run app/streamlit_app.py
  ```
