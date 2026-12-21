"""Bước 3 - Feature engineering cho bài toán dự đoán sớm.

Ý tưởng chính (tránh rò rỉ nhãn):
  * Với phiên có mua, chỉ giữ các click xảy ra TRƯỚC lượt mua đầu tiên.
  * Với mỗi prefix k, mẫu = phiên có ít nhất k click (trước khi mua); đặc trưng
    chỉ tính từ k click đầu. Đây đúng là thông tin hệ thống có tại thời điểm click thứ k.
  * Thống kê item/category (độ phổ biến, tỉ lệ chuyển đổi) chỉ tính trên giai đoạn
    history (tháng 4-6) rồi broadcast-join vào train (7-8) và test (9).

Đầu ra: {LAKE_DIR}/features/k=<k>  (Parquet: session_id, split, label, các cột đặc trưng)
         {LAKE_DIR}/item_stats, {LAKE_DIR}/cat_stats  (dùng lại ở tầng streaming)
"""
from pyspark.sql import Window
from pyspark.sql import functions as F

from common import HISTORY_END, LAKE_DIR, PREFIXES, TRAIN_END, get_spark, save_json, timer

SMOOTHING = 20.0  # làm trơn Bayes cho tỉ lệ chuyển đổi của item hiếm
N_HISTORY_DAYS = 91  # 01/04 - 30/06

FEATURE_COLS = [
    "duration_s", "mean_gap_s", "max_gap_s", "std_gap_s", "last_gap_s",
    "n_items", "n_cats", "revisit_ratio", "max_item_repeat",
    "frac_special", "frac_missing", "frac_category", "frac_brand",
    "start_hour", "start_dow", "is_weekend",
    "item_pop_mean", "item_pop_max", "last_item_pop",
    "item_cvr_mean", "item_cvr_max", "last_item_cvr",
    "cat_cvr_mean", "item_price_mean", "frac_unseen_items",
    "item_sess_cvr_mean", "item_sess_cvr_max",
    "item_clicks_prevday_mean", "item_clicks_prevday_max", "item_buys_prevday_max", "item_trend_mean",
]


def build_stats(clicks, buys, prior):
    """Thống kê item và category trên giai đoạn history."""
    hist_clicks = clicks.filter(F.col("ts") < HISTORY_END)
    buy_sessions = buys.filter(F.col("ts") < HISTORY_END).select("session_id").distinct().withColumn("bought", F.lit(1))
    bought_items = (
        buys.filter(F.col("ts") < HISTORY_END)
        .groupBy("item_id").agg(F.avg("price").alias("item_price"), F.countDistinct("session_id").alias("item_buys"))
    )
    hc = hist_clicks.join(buy_sessions, "session_id", "left").fillna(0, ["bought"])

    item_stats = (
        hc.groupBy("item_id")
        .agg(F.count("*").alias("item_clicks"),
             F.countDistinct("session_id").alias("item_sessions"),
             F.countDistinct(F.when(F.col("bought") == 1, F.col("session_id"))).alias("item_buyer_sessions"))
        .join(bought_items, "item_id", "left")
        .fillna(0, ["item_buys", "item_price"])
        .withColumn("item_pop", F.log1p("item_clicks"))
        # tỉ lệ "phiên xem item này cũng mua chính item này", làm trơn về prior
        .withColumn("item_cvr", (F.col("item_buys") + SMOOTHING * prior) / (F.col("item_sessions") + SMOOTHING))
        # tỉ lệ "phiên xem item này có mua (bất kỳ thứ gì)"
        .withColumn("item_sess_cvr", (F.col("item_buyer_sessions") + SMOOTHING * prior) / (F.col("item_sessions") + SMOOTHING))
        .withColumn("item_daily_avg", F.col("item_clicks") / F.lit(N_HISTORY_DAYS))
        .select("item_id", "item_pop", "item_cvr", "item_sess_cvr", "item_price", "item_daily_avg")
    )
    cat_stats = (
        hc.select("session_id", "category", "bought").distinct()
        .groupBy("category")
        .agg(F.count("*").alias("n"), F.sum("bought").alias("b"))
        .withColumn("cat_cvr", (F.col("b") + SMOOTHING * prior) / (F.col("n") + SMOOTHING))
        .select("category", "cat_cvr")
    )
    return item_stats, cat_stats


def daily_item_stats(clicks, buys):
    """Số click / lượt mua của mỗi item trong từng ngày. Khi ghép vào click ngày D ta dùng số của
    ngày D-1, nên không nhìn trước tương lai. Ở tầng streaming, đại lượng này được ước lượng
    bằng Count-Min sketch trên cửa sổ trượt."""
    dc = clicks.groupBy("item_id", F.to_date("ts").alias("d")).agg(F.count("*").alias("prev_clicks"))
    db = buys.groupBy("item_id", F.to_date("ts").alias("d")).agg(F.count("*").alias("prev_buys"))
    return (dc.join(db, ["item_id", "d"], "full")
            .fillna(0, ["prev_clicks", "prev_buys"])
            .withColumn("d", F.date_add("d", 1)))


def enrich_clicks(clicks, buys, item_stats, cat_stats, prior):
    """Click (từ tháng 7) đã cắt sau lượt mua, đánh số thứ tự và gắn thống kê."""
    first_buy = buys.groupBy("session_id").agg(F.min("ts").alias("buy_ts"))
    w = Window.partitionBy("session_id").orderBy("ts", "item_id")
    starts = clicks.groupBy("session_id").agg(F.min("ts").alias("start_ts"))
    c = (
        clicks.join(starts.filter(F.col("start_ts") >= HISTORY_END), "session_id")
        .join(first_buy, "session_id", "left")
        .withColumn("label", F.col("buy_ts").isNotNull().cast("int"))
        .filter(F.col("buy_ts").isNull() | (F.col("ts") < F.col("buy_ts")))
        .withColumn("pos", F.row_number().over(w))
        .withColumn("t", F.unix_millis("ts") / 1000.0)
        .withColumn("gap", F.col("t") - F.lag("t").over(w))
        .join(F.broadcast(item_stats), "item_id", "left")
        .join(F.broadcast(cat_stats), "category", "left")
        .withColumn("d", F.to_date("ts"))
        .join(daily_item_stats(clicks, buys), ["item_id", "d"], "left")
        .withColumn("unseen", F.col("item_pop").isNull().cast("int"))
        .fillna({"item_pop": 0.0, "item_cvr": prior, "item_sess_cvr": prior, "item_price": 0.0,
                 "cat_cvr": prior, "item_daily_avg": 0.0, "prev_clicks": 0, "prev_buys": 0})
        .withColumn("trend", F.log1p("prev_clicks") - F.log1p("item_daily_avg"))
    )
    n_pre = c.groupBy("session_id").agg(F.max("pos").alias("n_prebuy"))
    return c.join(n_pre, "session_id")


def features_for_prefix(c, k):
    """k là số nguyên (k click đầu) hoặc "all" (toàn bộ click trước lượt mua đầu tiên,
    tức thông tin của cả phiên như các công trình offline; chỉ dùng để so sánh, không còn là dự đoán sớm)."""
    if k == "all":
        p = c
        is_last = F.col("pos") == F.col("n_prebuy")
    else:
        p = c.filter((F.col("n_prebuy") >= k) & (F.col("pos") <= k))
        is_last = F.col("pos") == k
    item_repeat = (
        p.groupBy("session_id", "item_id").count()
        .groupBy("session_id").agg(F.max("count").alias("max_item_repeat"))
    )
    agg = p.groupBy("session_id").agg(
        F.first("label").alias("label"),
        F.first("start_ts").alias("start_ts"),
        F.max("pos").alias("n_used"),  # = k với prefix k, = n_prebuy với "all"
        (F.max("t") - F.min("t")).alias("duration_s"),
        F.avg("gap").alias("mean_gap_s"),
        F.max("gap").alias("max_gap_s"),
        F.stddev_pop("gap").alias("std_gap_s"),
        F.max(F.when(is_last, F.col("gap"))).alias("last_gap_s"),
        F.countDistinct("item_id").alias("n_items"),
        F.countDistinct("category").alias("n_cats"),
        F.avg((F.col("cat_type") == "special").cast("double")).alias("frac_special"),
        F.avg((F.col("cat_type") == "missing").cast("double")).alias("frac_missing"),
        F.avg((F.col("cat_type") == "category").cast("double")).alias("frac_category"),
        F.avg((F.col("cat_type") == "brand").cast("double")).alias("frac_brand"),
        F.avg("item_pop").alias("item_pop_mean"),
        F.max("item_pop").alias("item_pop_max"),
        F.max(F.when(is_last, F.col("item_pop"))).alias("last_item_pop"),
        F.avg("item_cvr").alias("item_cvr_mean"),
        F.max("item_cvr").alias("item_cvr_max"),
        F.max(F.when(is_last, F.col("item_cvr"))).alias("last_item_cvr"),
        F.avg("cat_cvr").alias("cat_cvr_mean"),
        F.avg("item_price").alias("item_price_mean"),
        F.avg("unseen").alias("frac_unseen_items"),
        F.avg("item_sess_cvr").alias("item_sess_cvr_mean"),
        F.max("item_sess_cvr").alias("item_sess_cvr_max"),
        F.avg(F.log1p("prev_clicks")).alias("item_clicks_prevday_mean"),
        F.max(F.log1p("prev_clicks")).alias("item_clicks_prevday_max"),
        F.max(F.log1p("prev_buys")).alias("item_buys_prevday_max"),
        F.avg("trend").alias("item_trend_mean"),
    )
    return (
        agg.join(item_repeat, "session_id")
        .withColumn("revisit_ratio", 1 - F.col("n_items") / F.col("n_used"))
        .withColumn("start_hour", F.hour("start_ts"))
        .withColumn("start_dow", F.dayofweek("start_ts"))
        .withColumn("is_weekend", F.col("start_dow").isin(1, 7).cast("int"))
        .withColumn("split", F.when(F.col("start_ts") < TRAIN_END, "train").otherwise("test"))
        .fillna(0.0, ["mean_gap_s", "max_gap_s", "std_gap_s", "last_gap_s"])  # k = 1 không có khoảng cách
        .select("session_id", "split", "label", *FEATURE_COLS)
    )


def main():
    spark = get_spark("03-features")
    clicks = spark.read.parquet(f"{LAKE_DIR}/clicks")
    buys = spark.read.parquet(f"{LAKE_DIR}/buys")
    timings, summary = {}, {}

    hist_sessions = clicks.filter(F.col("ts") < HISTORY_END).select("session_id").distinct()
    hist_buy_sessions = buys.filter(F.col("ts") < HISTORY_END).select("session_id").distinct()
    prior = hist_buy_sessions.count() / hist_sessions.count()
    summary["history_buy_rate"] = prior

    with timer("item_cat_stats", timings):
        item_stats, cat_stats = build_stats(clicks, buys, prior)
        item_stats.write.mode("overwrite").parquet(f"{LAKE_DIR}/item_stats")
        cat_stats.write.mode("overwrite").parquet(f"{LAKE_DIR}/cat_stats")
        item_stats = spark.read.parquet(f"{LAKE_DIR}/item_stats")
        cat_stats = spark.read.parquet(f"{LAKE_DIR}/cat_stats")

    with timer("enrich_clicks", timings):
        enrich_clicks(clicks, buys, item_stats, cat_stats, prior) \
            .write.mode("overwrite").parquet(f"{LAKE_DIR}/clicks_enriched")
    c = spark.read.parquet(f"{LAKE_DIR}/clicks_enriched")

    for k in PREFIXES:
        with timer(f"features_k{k}", timings):
            features_for_prefix(c, k).write.mode("overwrite").parquet(f"{LAKE_DIR}/features/k={k}")
        f = spark.read.parquet(f"{LAKE_DIR}/features/k={k}")
        rows = f.groupBy("split").agg(F.count("*").alias("n"), F.avg("label").alias("pos_rate")).collect()
        summary[f"k={k}"] = {r["split"]: {"n": r["n"], "pos_rate": round(r["pos_rate"], 4)} for r in rows}
        print(k, summary[f"k={k}"])

    save_json({"summary": summary, "timings_s": timings, "features": FEATURE_COLS}, "features.json")
    spark.stop()


if __name__ == "__main__":
    main()
