"""Đánh giá kết quả tầng streaming sau khi replay: chất lượng dự đoán và độ trễ.

Ghép dự đoán đã ghi (Parquet) với nhãn thật (phiên có trong file buys), tính AUC,
precision/recall của cảnh báo, và phân vị độ trễ từ lúc click thứ k vào Kafka đến lúc có dự đoán.
"""
import os
import sys

from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.sql import functions as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from common import DATA_DIR, LAKE_DIR, get_spark, save_json  # noqa: E402

STREAM_DIR = os.environ.get("STREAM_DIR", f"{DATA_DIR}/stream")


def main():
    spark = get_spark("stream-eval")
    pred = spark.read.parquet(f"{STREAM_DIR}/predictions").dropDuplicates(["session_id"])
    buyers = spark.read.parquet(f"{LAKE_DIR}/buys").select("session_id").distinct().withColumn("label", F.lit(1))
    df = pred.join(buyers, "session_id", "left").fillna(0, ["label"]).cache()

    c = df.select(
        F.count("*").alias("n"), F.avg("label").alias("pos_rate"),
        F.sum((F.col("alert") & (F.col("label") == 1)).cast("int")).alias("tp"),
        F.sum(F.col("alert").cast("int")).alias("alerts"),
        F.sum("label").alias("pos"),
    ).first()
    lat = df.approxQuantile("latency_ms", [0.5, 0.95, 0.99], 0.001)
    out = {
        "sessions_scored": c.n, "pos_rate": round(c.pos_rate, 4),
        "auc_roc": round(BinaryClassificationEvaluator(rawPredictionCol="p").evaluate(df), 4),
        "auc_pr": round(BinaryClassificationEvaluator(rawPredictionCol="p", metricName="areaUnderPR").evaluate(df), 4),
        "alerts": c.alerts,
        "alert_precision": round(c.tp / c.alerts, 4) if c.alerts else None,
        "alert_recall": round(c.tp / c.pos, 4) if c.pos else None,
        "latency_ms_p50_p95_p99": lat,
    }
    try:
        out["window_stats_rows"] = spark.read.parquet(f"{STREAM_DIR}/window_stats").count()
    except Exception:  # chưa có cửa sổ nào được đóng
        out["window_stats_rows"] = 0
    print(out)
    save_json(out, "stream_eval.json")
    spark.stop()


if __name__ == "__main__":
    main()
