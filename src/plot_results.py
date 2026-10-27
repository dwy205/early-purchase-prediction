"""Vẽ biểu đồ kết quả mô hình từ results/metrics.json (không cần Spark)."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS_DIR

NAMES = {"lr": "Logistic Regression", "rf": "Random Forest", "gbt": "GBT"}


def main():
    d = json.load(open(os.path.join(RESULTS_DIR, "metrics.json")))
    m = d["metrics"]
    ks = sorted({r["k"] for r in m})
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for name in NAMES:
        rs = sorted([r for r in m if r["model"] == name], key=lambda r: r["k"])
        axes[0].plot([r["k"] for r in rs], [r["auc_roc"] for r in rs], "o-", label=NAMES[name])
        axes[1].plot([r["k"] for r in rs], [r["auc_pr"] for r in rs], "o-", label=NAMES[name])
        axes[2].plot([r["k"] for r in rs], [r["f1"] for r in rs], "o-", label=NAMES[name])
    base = sorted([r for r in m if r["model"] == "gbt"], key=lambda r: r["k"])
    axes[1].plot([r["k"] for r in base], [r["pos_rate"] for r in base], "--", color="gray", label="ngẫu nhiên (tỉ lệ mua)")
    for ax, t in zip(axes, ["AUC-ROC", "AUC-PR", "F1 (ngưỡng chọn trên validation)"]):
        ax.set_xlabel("k = số click đầu tiên mô hình được thấy")
        ax.set_title(t)
        ax.set_xticks(ks)
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "figures", "metrics_by_k.png"), dpi=130)
    plt.close()

    imp = d["gbt_feature_importance"]["k=3"]
    top = list(imp.items())[:15][::-1]
    plt.figure(figsize=(7, 5))
    plt.barh([t[0] for t in top], [t[1] for t in top], color="#4a7ab5")
    plt.title("Độ quan trọng đặc trưng của GBT (k = 3)")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "figures", "feature_importance_k3.png"), dpi=130)
    print("saved figures")


if __name__ == "__main__":
    main()
