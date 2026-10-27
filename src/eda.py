"""Bước 2 - Phân tích khám phá (EDA) bằng Spark SQL.

Mọi phép tổng hợp chạy phân tán trên Spark; chỉ kết quả đã tổng hợp (vài trăm dòng)
mới được đưa về driver để vẽ biểu đồ bằng matplotlib.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyspark.sql import functions as F

from common import LAKE_DIR, RESULTS_DIR, get_spark, save_json

FIG_DIR = os.path.join(RESULTS_DIR, "figures")


def savefig(name):
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()
    print(f"[saved] {path}")


def main():
    spark = get_spark("02-eda")
    clicks = spark.read.parquet(f"{LAKE_DIR}/clicks")
    buys = spark.read.parquet(f"{LAKE_DIR}/buys")
    clicks.createOrReplaceTempView("clicks")
    buys.createOrReplaceTempView("buys")

    spark.sql("""
        CREATE OR REPLACE TEMP VIEW sessions AS
        SELECT c.session_id,
               COUNT(*)                         AS n_clicks,
               COUNT(DISTINCT c.item_id)        AS n_items,
               MIN(c.ts)                        AS start_ts,
               (MAX(unix_millis(c.ts)) - MIN(unix_millis(c.ts))) / 1000.0 AS duration_s,
               MAX(CASE WHEN b.session_id IS NOT NULL THEN 1 ELSE 0 END) AS label
        FROM clicks c
        LEFT JOIN (SELECT DISTINCT session_id FROM buys) b ON c.session_id = b.session_id
        GROUP BY c.session_id
    """)
    spark.table("sessions").cache()

    overview = spark.sql("""
        SELECT COUNT(*) AS n_sessions, SUM(label) AS n_buy_sessions, AVG(label) AS buy_rate,
               AVG(n_clicks) AS avg_clicks, percentile_approx(n_clicks, 0.5) AS median_clicks,
               AVG(duration_s) AS avg_duration_s
        FROM sessions
    """).first().asDict()
    overview["n_items"] = clicks.select("item_id").distinct().count()
    overview["n_buy_sessions_without_clicks"] = (
        buys.select("session_id").distinct().join(spark.table("sessions"), "session_id", "left_anti").count()
    )
    print(overview)

    # Tỉ lệ mua theo độ dài phiên
    by_len = spark.sql("""
        SELECT LEAST(n_clicks, 30) AS len, COUNT(*) AS n, AVG(label) AS buy_rate
        FROM sessions GROUP BY 1 ORDER BY 1
    """).toPandas()
    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax1.bar(by_len["len"], by_len["n"] / 1e6, color="#9db4d3")
    ax1.set_xlabel("Số click trong phiên (30 = 30+)")
    ax1.set_ylabel("Số phiên (triệu)")
    ax2 = ax1.twinx()
    ax2.plot(by_len["len"], by_len["buy_rate"] * 100, color="#c0392b", marker="o", ms=3)
    ax2.set_ylabel("Tỉ lệ phiên có mua (%)")
    plt.title("Phiên càng dài, xác suất mua càng cao")
    savefig("session_length_vs_buy_rate.png")

    # Lưu lượng theo ngày
    daily = spark.sql("""
        SELECT to_date(ts) AS d, COUNT(*) AS n FROM clicks GROUP BY 1 ORDER BY 1
    """).toPandas()
    daily_buys = spark.sql("SELECT to_date(ts) AS d, COUNT(*) AS n FROM buys GROUP BY 1 ORDER BY 1").toPandas()
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.plot(daily["d"], daily["n"] / 1e3, label="click")
    ax.plot(daily_buys["d"], daily_buys["n"] / 1e3 * 10, label="mua (x10)")
    ax.set_ylabel("Nghìn sự kiện / ngày")
    ax.legend()
    plt.title("Lưu lượng click và mua theo ngày (04-09/2014)")
    savefig("daily_volume.png")

    # Theo giờ trong ngày
    hourly = spark.sql("""
        SELECT hour(start_ts) AS h, COUNT(*) AS n, AVG(label) AS buy_rate FROM sessions GROUP BY 1 ORDER BY 1
    """).toPandas()
    fig, ax1 = plt.subplots(figsize=(8, 3.5))
    ax1.bar(hourly["h"], hourly["n"] / 1e3, color="#9db4d3")
    ax1.set_xlabel("Giờ bắt đầu phiên (UTC)")
    ax1.set_ylabel("Nghìn phiên")
    ax2 = ax1.twinx()
    ax2.plot(hourly["h"], hourly["buy_rate"] * 100, color="#c0392b", marker="o", ms=3)
    ax2.set_ylabel("Tỉ lệ mua (%)")
    plt.title("Số phiên và tỉ lệ mua theo giờ")
    savefig("hourly.png")

    # Loại ngữ cảnh click
    cat = spark.sql("SELECT cat_type, COUNT(*) AS n FROM clicks GROUP BY 1 ORDER BY n DESC").toPandas()

    # Vị trí của lượt mua đầu tiên: bao nhiêu click xảy ra trước nó?
    first_buy = spark.sql("""
        WITH fb AS (SELECT session_id, MIN(ts) AS buy_ts FROM buys GROUP BY session_id)
        SELECT LEAST(SUM(CASE WHEN c.ts < fb.buy_ts THEN 1 ELSE 0 END), 30) AS clicks_before_buy, COUNT(DISTINCT fb.session_id) AS n
        FROM fb JOIN clicks c ON c.session_id = fb.session_id
        GROUP BY fb.session_id
    """).groupBy("clicks_before_buy").agg(F.count("*").alias("n_sessions")).orderBy("clicks_before_buy").toPandas()
    plt.figure(figsize=(8, 3.5))
    plt.bar(first_buy["clicks_before_buy"], first_buy["n_sessions"] / 1e3, color="#7a9a01")
    plt.xlabel("Số click trước lượt mua đầu tiên (30 = 30+)")
    plt.ylabel("Nghìn phiên có mua")
    plt.title("Phần lớn khách mua sau vài click: cần dự đoán thật sớm")
    savefig("clicks_before_first_buy.png")

    save_json({
        "overview": overview,
        "by_session_length": by_len.to_dict("records"),
        "hourly": hourly.to_dict("records"),
        "cat_type": cat.to_dict("records"),
        "clicks_before_first_buy": first_buy.to_dict("records"),
    }, "eda.json")
    spark.stop()


if __name__ == "__main__":
    main()
