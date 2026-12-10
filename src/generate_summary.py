"""
Tổng hợp bảng đối sánh toàn diện giữa:
  - Baseline Học có giám sát (SVM / Random Forest trên Ảnh gốc vs Ảnh tiền xử lý)
  - 2 Mô hình Deep Learning (MobileNetV2 & ResNet50 trên Ảnh gốc vs Fixed-Scale ROI)
  - Kết quả tham chiếu từ Colab (nếu có)
Xuất outputs/benchmark_summary.csv và biểu đồ 300 DPI.
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    project_root = Path(__file__).resolve().parent.parent
    out_dir = project_root / "outputs"
    fig_dir = out_dir / "figures" / "03_classification"
    fig_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    sources = [
        ("baseline_ml_metrics.json", "Classical ML Baseline"),
        ("dl_wbc_metrics.json", "Deep Learning (Local)"),
        ("colab_wbc_metrics.json", "Deep Learning (Colab Ref)"),
    ]

    for fname, group in sources:
        fpath = out_dir / fname
        if not fpath.exists():
            continue
        data = json.loads(fpath.read_text(encoding="utf-8"))
        for model_name, m in data.items():
            rows.append({
                "Group": group,
                "Model": model_name,
                "Accuracy (%)": round(float(m.get("accuracy", 0.0)) * 100.0, 2),
                "Precision Macro (%)": round(float(m.get("precision_macro", 0.0)) * 100.0, 2),
                "Recall Macro (%)": round(float(m.get("recall_macro", 0.0)) * 100.0, 2),
                "Macro-F1 (%)": round(float(m.get("f1_macro", 0.0)) * 100.0, 2),
                "Latency (ms/img)": m.get("inference_ms_per_sample", None),
                "FPS": m.get("throughput_samples_per_sec", None),
            })

    if not rows:
        print("Chua co file metrics nao trong outputs/.")
        return

    df_sum = pd.DataFrame(rows)
    df_sum.to_csv(out_dir / "benchmark_summary.csv", index=False)
    print("\n=== BANG TONG HOP DOI SANH MO HINH ===")
    print(df_sum.to_string(index=False))

    # Vẽ biểu đồ tổng hợp (lọc các mô hình chính local nếu có, ngược lại dùng tất cả)
    df_plot = df_sum[df_sum["Group"] != "Deep Learning (Colab Ref)"]
    if df_plot.empty:
        df_plot = df_sum

    x = np.arange(len(df_plot))
    width = 0.36
    fig, ax = plt.subplots(figsize=(12, 5.6))
    b1 = ax.bar(x - width / 2, df_plot["Accuracy (%)"], width, label="Accuracy (%)", color="#2b5c8f")
    b2 = ax.bar(x + width / 2, df_plot["Macro-F1 (%)"], width, label="Macro-F1 (%)", color="#2e8b57")
    ax.set_xticks(x)
    ax.set_xticklabels(df_plot["Model"], rotation=18, ha="right", fontweight="bold")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Điểm đánh giá (%)")
    ax.set_title("Đối sánh Toàn diện: Classical Baseline ML vs Deep Learning (Raw & Cải tiến)", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    ax.bar_label(b1, fmt="%.1f%%", padding=3, fontsize=8.5)
    ax.bar_label(b2, fmt="%.1f%%", padding=3, fontsize=8.5)
    plt.tight_layout()
    plt.savefig(fig_dir / "overall_benchmark_comparison.png", dpi=300)
    plt.close()
    print(f"\nDa luu bang tong hop tai: {out_dir / 'benchmark_summary.csv'}")


if __name__ == "__main__":
    main()
