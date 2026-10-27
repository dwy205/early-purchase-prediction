"""Bước 8 - Thực nghiệm khả năng mở rộng: thời gian chạy theo số core và kích thước dữ liệu.

Mỗi cấu hình chạy trong một tiến trình Spark riêng (local[n] hoặc SPARK_MASTER của cụm):
  đọc click đã làm giàu -> lấy mẫu theo phiên -> tính đặc trưng k=3 -> huấn luyện GBT 20 cây.
"""
import json
import os
import subprocess
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS_DIR, save_json

CORES = [int(x) for x in os.environ.get("SCALE_CORES", "1,2,4").split(",")]
FRACTIONS = [float(x) for x in os.environ.get("SCALE_FRACTIONS", "0.25,0.5,1.0").split(",")]

JOB = r'''
import json, sys, time
from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier
from pyspark.ml.feature import VectorAssembler
from pyspark.sql import functions as F
from common import LAKE_DIR, get_spark
from features import FEATURE_COLS, features_for_prefix
frac = float(sys.argv[1])
spark = get_spark("08-scale")
t0 = time.time()
c = spark.read.parquet(f"{LAKE_DIR}/clicks_enriched")
c = c.filter((F.abs(F.hash("session_id")) % 1000) < int(frac * 1000))  # lấy mẫu theo phiên
feats = features_for_prefix(c, 3).filter("split = 'train'").cache()
n = feats.count()
t1 = time.time()
Pipeline(stages=[VectorAssembler(inputCols=FEATURE_COLS, outputCol="raw"),
                 GBTClassifier(featuresCol="raw", maxIter=20, maxDepth=5, seed=1)]).fit(feats)
t2 = time.time()
print("RESULT " + json.dumps({"rows": n, "features_s": t1 - t0, "train_s": t2 - t1}))
'''


def main():
    src = os.path.dirname(os.path.abspath(__file__))
    rows = []
    for frac in FRACTIONS:
        for cores in CORES:
            env = dict(os.environ, SPARK_MASTER=os.environ.get("SCALE_MASTER", f"local[{cores}]"),
                       SHUFFLE_PARTITIONS=str(cores * 4), PYTHONPATH=src)
            start = time.time()
            res = subprocess.run([sys.executable, "-c", JOB, str(frac)], cwd=os.getcwd(), env=env,
                                 capture_output=True, text=True)
            line = [l for l in res.stdout.splitlines() if l.startswith("RESULT ")]
            if not line:
                print(res.stderr[-2000:])
                raise SystemExit(f"run failed: frac={frac} cores={cores}")
            r = json.loads(line[0][7:])
            r.update({"fraction": frac, "cores": cores, "total_s": round(time.time() - start, 1)})
            print(r)
            rows.append(r)
    save_json(rows, "scalability.json")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for frac in FRACTIONS:
        rs = [r for r in rows if r["fraction"] == frac]
        axes[0].plot([r["cores"] for r in rs], [r["features_s"] + r["train_s"] for r in rs], "o-", label=f"{int(frac*100)}% dữ liệu")
        base = rs[0]["features_s"] + rs[0]["train_s"]
        axes[1].plot([r["cores"] for r in rs], [base / (r["features_s"] + r["train_s"]) for r in rs], "o-", label=f"{int(frac*100)}% dữ liệu")
    axes[0].set_xlabel("Số core"); axes[0].set_ylabel("Thời gian (s)"); axes[0].set_title("Thời gian đặc trưng + huấn luyện")
    axes[1].plot(CORES, [c / CORES[0] for c in CORES], "--", color="gray", label="lý tưởng")
    axes[1].set_xlabel("Số core"); axes[1].set_ylabel("Speedup"); axes[1].set_title("Speedup so với 1 core")
    for ax in axes:
        ax.set_xticks(CORES); ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "figures", "scalability.png"), dpi=130)


if __name__ == "__main__":
    main()
