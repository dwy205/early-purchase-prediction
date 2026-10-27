"""Bước 1 - Ingest: CSV thô (.dat) -> Parquet phân vùng theo tháng trên HDFS/local.

- Ép kiểu, parse timestamp ISO-8601.
- Chuẩn hoá cột category thành cat_type: special (S), missing (0), category (1-12), brand (số dài).
- Parquet nén cột giúp các bước sau đọc nhanh hơn nhiều so với CSV (ghi lại số liệu vào results/ingest.json).
"""
from pyspark.sql import functions as F

from common import BUY_SCHEMA, CLICK_SCHEMA, LAKE_DIR, RAW_DIR, get_spark, save_json, timer


def cat_type(col):
    return (
        F.when(col == "S", "special")
        .when(col == "0", "missing")
        .when(col.cast("int").between(1, 12), "category")
        .otherwise("brand")
    )


def main():
    spark = get_spark("01-ingest")
    stats = {}

    with timer("ingest_clicks", stats):
        clicks = (
            spark.read.csv(f"{RAW_DIR}/yoochoose-clicks.dat", schema=CLICK_SCHEMA)
            .withColumn("ts", F.to_timestamp("ts", "yyyy-MM-dd'T'HH:mm:ss.SSSX"))
            .withColumn("cat_type", cat_type(F.col("category")))
            .withColumn("month", F.date_format("ts", "yyyy-MM"))
        )
        clicks.write.mode("overwrite").partitionBy("month").parquet(f"{LAKE_DIR}/clicks")

    with timer("ingest_buys", stats):
        buys = (
            spark.read.csv(f"{RAW_DIR}/yoochoose-buys.dat", schema=BUY_SCHEMA)
            .withColumn("ts", F.to_timestamp("ts", "yyyy-MM-dd'T'HH:mm:ss.SSSX"))
            .withColumn("month", F.date_format("ts", "yyyy-MM"))
        )
        buys.write.mode("overwrite").partitionBy("month").parquet(f"{LAKE_DIR}/buys")

    clicks = spark.read.parquet(f"{LAKE_DIR}/clicks")
    buys = spark.read.parquet(f"{LAKE_DIR}/buys")
    stats["n_clicks"] = clicks.count()
    stats["n_buys"] = buys.count()
    stats["n_null_ts_clicks"] = clicks.filter(F.col("ts").isNull()).count()
    print(stats)
    save_json(stats, "ingest.json")
    spark.stop()


if __name__ == "__main__":
    main()
