"""Cấu hình dùng chung: SparkSession, đường dẫn dữ liệu, schema, các mốc thời gian.

Mọi đường dẫn đều đọc từ biến môi trường để cùng một code chạy được
trên máy cá nhân (file://) lẫn trên cụm Hadoop (hdfs://namenode:8020/...).
"""
import json
import os
import sys
import time
from contextlib import contextmanager

from pyspark.sql import SparkSession
from pyspark.sql import types as T

DATA_DIR = os.environ.get("DATA_DIR", "data")            # có thể là hdfs://namenode:8020/yoochoose
RAW_DIR = os.environ.get("RAW_DIR", f"{DATA_DIR}/raw")
LAKE_DIR = os.environ.get("LAKE_DIR", f"{DATA_DIR}/lake")  # Parquet sau khi ingest
RESULTS_DIR = os.environ.get("RESULTS_DIR", "results")     # luôn là thư mục local (biểu đồ, json)
MODELS_DIR = os.environ.get("MODELS_DIR", f"{DATA_DIR}/models")

# Các prefix k (số click đầu tiên mô hình được thấy) dùng trong thực nghiệm.
# "all" = toàn bộ click trước lượt mua (thí nghiệm so sánh với công trình dùng cả phiên).
PREFIXES = [k if k == "all" else int(k) for k in os.environ.get("PREFIXES", "1,2,3,5,10").split(",")]

# Chia dữ liệu theo thời gian (dữ liệu YooChoose: 01/04/2014 - 30/09/2014):
#   - history: tháng 4-6, chỉ dùng để tính thống kê item/category (tránh rò rỉ nhãn)
#   - train:   tháng 7-8
#   - test:    tháng 9
HISTORY_END = "2014-07-01"
TRAIN_END = "2014-09-01"

CLICK_SCHEMA = T.StructType([
    T.StructField("session_id", T.LongType()),
    T.StructField("ts", T.StringType()),
    T.StructField("item_id", T.LongType()),
    T.StructField("category", T.StringType()),
])

BUY_SCHEMA = T.StructType([
    T.StructField("session_id", T.LongType()),
    T.StructField("ts", T.StringType()),
    T.StructField("item_id", T.LongType()),
    T.StructField("price", T.LongType()),
    T.StructField("quantity", T.IntegerType()),
])


KAFKA_PACKAGE = "org.apache.spark:spark-sql-kafka-0-10_2.13:4.0.1"
KAFKA_BOOTSTRAP = os.environ.get("KAFKA_BOOTSTRAP", "localhost:9092")


def get_spark(app_name: str, extra: dict | None = None) -> SparkSession:
    """Tạo SparkSession. Khi chạy bằng spark-submit, master do spark-submit quyết định."""
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)  # worker dùng cùng môi trường Python với driver
    builder = (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", os.environ.get("SHUFFLE_PARTITIONS", "64"))
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.ui.showConsoleProgress", "false")
    )
    for key, value in (extra or {}).items():
        builder = builder.config(key, value)
    if "SPARK_MASTER" in os.environ:
        builder = builder.master(os.environ["SPARK_MASTER"])
    elif not os.environ.get("SPARK_ENV_LOADED"):  # biến này do spark-submit đặt; không có = chạy bằng python
        builder = builder.master("local[*]").config("spark.driver.memory", os.environ.get("DRIVER_MEMORY", "8g"))
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark


def save_json(obj, name: str):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)
    print(f"[saved] {path}")


@contextmanager
def timer(label: str, sink: dict | None = None):
    start = time.time()
    yield
    elapsed = time.time() - start
    print(f"[time] {label}: {elapsed:.1f}s")
    if sink is not None:
        sink[label] = round(elapsed, 2)
