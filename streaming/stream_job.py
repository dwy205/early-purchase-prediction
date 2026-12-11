"""Tầng tốc độ (speed layer) - Spark Structured Streaming đọc Kafka và dự đoán sớm theo thời gian thực.

Ba truy vấn chạy song song trên cùng luồng `events`:
  1. predictions : gom click theo session_id bằng applyInPandasWithState (state theo phiên,
                   timeout theo event-time + watermark). Khi phiên đạt k click mà chưa mua ->
                   tính đặc trưng (online_features) -> mô hình GBT của tầng batch -> ghi Kafka
                   topic `predictions` và Parquet.
  2. window_stats: tumbling window 10 phút theo event-time: số click, số lượt mua,
                   số phiên phân biệt (approx_count_distinct = HyperLogLog++).
  3. sketches    : foreachBatch dựng Count-Min sketch / HyperLogLog / Bloom filter cho từng
                   partition rồi gộp ở driver -> item đang "hot", số phiên, tỉ lệ item mới.

Chạy:  python streaming/stream_job.py --timeout 600
"""
import argparse
import json
import os
import sys
import time
from functools import reduce

import pandas as pd
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F
from pyspark.sql import types as T
from pyspark.sql.streaming.state import GroupStateTimeout

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
sys.path.insert(0, SRC)
from common import (DATA_DIR, KAFKA_BOOTSTRAP, KAFKA_PACKAGE, LAKE_DIR, MODELS_DIR,  # noqa: E402
                    RESULTS_DIR, TRAIN_END, get_spark)
from features import FEATURE_COLS, daily_item_stats  # noqa: E402
from online_features import CLICK_COLS, session_features_rows  # noqa: E402
from sketches import BloomFilter, CountMinSketch, HyperLogLog  # noqa: E402

STREAM_DIR = os.environ.get("STREAM_DIR", f"{DATA_DIR}/stream")
SESSION_GAP = "30 minutes"
SERVE_FROM = os.environ.get("SERVE_FROM", TRAIN_END)  # ngày đầu tiên tầng tốc độ phục vụ

EVENT_SCHEMA = T.StructType([
    T.StructField("type", T.StringType()), T.StructField("session_id", T.LongType()),
    T.StructField("item_id", T.LongType()), T.StructField("ts", T.StringType()),
    T.StructField("category", T.StringType()), T.StructField("cat_type", T.StringType()),
])
STATE_SCHEMA = T.StructType([
    T.StructField("clicks_json", T.StringType()),   # các click đã gắn thống kê, dạng JSON
    T.StructField("buy_t", T.DoubleType()),         # thời điểm mua đầu tiên (-1 nếu chưa)
    T.StructField("ingest_t", T.DoubleType()),      # (giữ cho tương thích schema state, không còn dùng để đo độ trễ)
    T.StructField("last_t", T.DoubleType()),        # event-time của sự kiện mới nhất (để tính timeout)
    T.StructField("done", T.BooleanType()),         # đã dự đoán (hoặc đã mua trước k click)
])
OUT_SCHEMA = T.StructType(
    [T.StructField("session_id", T.LongType()), T.StructField("kth_click_ts", T.TimestampType()),
     T.StructField("ingest_ts", T.TimestampType())]
    + [T.StructField(c, T.DoubleType()) for c in FEATURE_COLS]
)


def as_dict(progress):
    return json.loads(progress.json) if hasattr(progress, "json") else progress


def make_state_fn(k: int):
    """Hàm trạng thái cho mỗi session_id. State chỉ giữ list click thô (JSON) để rẻ khi cập nhật."""
    gap_ms = 30 * 60 * 1000

    def fn(key, pdfs, state):
        if state.hasTimedOut:                       # phiên im lặng quá 30 phút event-time -> giải phóng state
            state.remove()
            return
        if state.exists:
            clicks_json, buy_t, ingest_t, last_t, done = state.get
            clicks = json.loads(clicks_json)
        else:
            clicks, buy_t, ingest_t, last_t, done = [], -1.0, 0.0, 0.0, False
        for pdf in pdfs:                             # dùng numpy thay vì thao tác pandas cho rẻ
            t = pdf["t"].to_numpy()
            is_buy = pdf["type"].to_numpy() == "buy"
            last_t = max(last_t, float(t.max()))
            ingest_t = max(ingest_t, float(pdf["ingest_t"].to_numpy().max()))
            if is_buy.any():
                first = float(t[is_buy].min())
                buy_t = first if buy_t < 0 else min(buy_t, first)
            if not done and not is_buy.all():
                # mỗi click lưu thêm thời điểm Kafka nhận nó (phần tử cuối) để đo độ trễ từ đúng click thứ k
                cols = [pdf[c].tolist() for c in CLICK_COLS + ["ingest_t"]]
                clicks.extend(list(r) for r, b in zip(zip(*cols), is_buy) if not b)

        out = None
        if not done:
            pre = [c for c in clicks if buy_t < 0 or c[0] < buy_t]   # c[0] = t
            if len(pre) >= k:
                kth = sorted(pre, key=lambda c: (c[0], c[1]))[k - 1]   # cùng thứ tự với online_features
                out = {"session_id": key[0], "kth_click_ts": pd.to_datetime(kth[0], unit="s"),
                       # thời điểm Kafka nhận click thứ k (không phải sự kiện mới nhất của phiên)
                       "ingest_ts": pd.to_datetime(kth[-1], unit="s"), **session_features_rows(pre, k)}
                done = True
            elif buy_t >= 0:
                done = True                          # đã mua trước khi đủ k click: không dự đoán nữa
        if done:
            clicks = []                              # chỉ cần nhớ cờ done cho tới khi phiên hết hạn
        state.update((json.dumps(clicks), buy_t, ingest_t, last_t, done))
        state.setTimeoutTimestamp(max(int(last_t * 1000) + gap_ms, state.getCurrentWatermarkMs() + 1))
        if out:
            yield pd.DataFrame({name: [out[name]] for name in OUT_SCHEMA.fieldNames()})
    return fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeout", type=int, default=0, help="dừng sau N giây (0 = chạy mãi)")
    ap.add_argument("--trigger", default="5 seconds")
    args = ap.parse_args()

    os.environ.setdefault("PYTHONWARNINGS", "ignore::FutureWarning")  # cảnh báo pandas từ serializer của PySpark
    spark = get_spark("05-stream", {"spark.jars.packages": KAFKA_PACKAGE,
                                    "spark.sql.shuffle.partitions": os.environ.get("SHUFFLE_PARTITIONS", "8")})
    for f in ("common.py", "features.py", "online_features.py", "sketches.py"):
        spark.sparkContext.addPyFile(os.path.join(SRC, f))
    serving = json.load(open(os.path.join(RESULTS_DIR, "serving_model.json")))
    k, threshold = serving["k"], serving["threshold"]
    model = PipelineModel.load(f"{MODELS_DIR}/gbt_k{k}")

    # ---- Batch views (do tầng batch tính sẵn) dùng để stream-static join ----
    item_stats = spark.read.parquet(f"{LAKE_DIR}/item_stats").cache()
    cat_stats = spark.read.parquet(f"{LAKE_DIR}/cat_stats").cache()
    prior = float(json.load(open(os.path.join(RESULTS_DIR, "features.json")))["summary"]["history_buy_rate"])
    # Chỉ giữ các ngày sẽ phục vụ (thực tế tầng batch chỉ cần xuất bảng của hôm qua), đủ nhỏ để broadcast
    daily = (daily_item_stats(spark.read.parquet(f"{LAKE_DIR}/clicks"), spark.read.parquet(f"{LAKE_DIR}/buys"))
             .filter(F.col("d") >= F.lit(SERVE_FROM).cast("date")).cache())
    print(f"Batch views loaded: {item_stats.count():,} items, {cat_stats.count():,} categories, "
          f"{daily.count():,} item-day rows")

    raw = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP)
        .option("subscribe", "events").option("startingOffsets", "earliest")
        .load()
    )
    events = (
        raw.select(F.from_json(F.col("value").cast("string"), EVENT_SCHEMA).alias("e"),
                   F.col("timestamp").alias("kafka_ts"))
        .select("e.*", "kafka_ts")
        .withColumn("ts", F.to_timestamp("ts", "yyyy-MM-dd'T'HH:mm:ss.SSSX"))
        .withColumn("t", F.unix_millis("ts") / 1000.0)
        .withColumn("ingest_t", F.unix_millis("kafka_ts") / 1000.0)
    )

    enriched = (
        events.join(F.broadcast(item_stats), "item_id", "left")
        .join(F.broadcast(cat_stats), "category", "left")
        .withColumn("d", F.to_date("ts"))
        .join(F.broadcast(daily), ["item_id", "d"], "left")
        .withColumn("unseen", F.col("item_pop").isNull().cast("int"))
        .fillna({"item_pop": 0.0, "item_cvr": prior, "item_sess_cvr": prior, "item_price": 0.0,
                 "cat_cvr": prior, "item_daily_avg": 0.0, "prev_clicks": 0, "prev_buys": 0})
        .withColumn("trend", F.log1p("prev_clicks") - F.log1p("item_daily_avg"))
        .select("type", "session_id", "ts", "ingest_t", *CLICK_COLS)
    )

    # ---------------- 1. Dự đoán sớm theo phiên ----------------
    session_feats = (
        enriched.withWatermark("ts", SESSION_GAP)
        .groupBy("session_id")
        .applyInPandasWithState(make_state_fn(k), OUT_SCHEMA, STATE_SCHEMA, "append",
                                GroupStateTimeout.EventTimeTimeout)
    )
    scored = (
        model.transform(session_feats)
        .withColumn("p", vector_to_array("probability")[1])
        .withColumn("alert", F.col("p") >= F.lit(threshold))
        .select("session_id", "kth_click_ts", "ingest_ts", "p", "alert")
    )

    def write_predictions(batch, batch_id):
        # Ép tính xong micro-batch (hàm trạng thái + GBT) TRƯỚC khi lấy giờ hoàn tất. Không dùng
        # F.current_timestamp(): Spark chốt giá trị đó lúc lập kế hoạch truy vấn, tức trước khi xử lý,
        # nên độ trễ sẽ bị đo thiếu đúng bằng thời gian xử lý micro-batch.
        base = batch.cache()
        base.count()
        done_ms = int(time.time() * 1000)
        batch = base.withColumn("predicted_at", F.timestamp_millis(F.lit(done_ms))).withColumn(
            "latency_ms", (F.lit(done_ms) - F.unix_millis("ingest_ts")).cast("long"))
        batch.write.mode("append").parquet(f"{STREAM_DIR}/predictions")
        (batch.select(F.col("session_id").cast("string").alias("key"),
                      F.to_json(F.struct("session_id", "p", "alert", "kth_click_ts", "latency_ms")).alias("value"))
         .write.format("kafka").option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP)
         .option("topic", "predictions").save())
        n = batch.count()
        if n:
            alerts = batch.filter("alert").count()
            print(f"[predictions] batch {batch_id}: {n} sessions scored, {alerts} alerts")
        base.unpersist()

    q1 = (scored.writeStream.foreachBatch(write_predictions).trigger(processingTime=args.trigger)
          .option("checkpointLocation", f"{STREAM_DIR}/_chk/predictions").start())

    # ---------------- 2. Thống kê cửa sổ thời gian ----------------
    window_stats = (
        events.withWatermark("ts", "10 minutes")
        .groupBy(F.window("ts", "10 minutes"))
        .agg(F.sum((F.col("type") == "click").cast("int")).alias("clicks"),
             F.sum((F.col("type") == "buy").cast("int")).alias("buys"),
             F.approx_count_distinct("session_id").alias("sessions_hll"))
        .select(F.col("window.start").alias("window_start"), "clicks", "buys", "sessions_hll")
    )
    q2 = (window_stats.writeStream.outputMode("append").format("parquet").trigger(processingTime=args.trigger)
          .option("path", f"{STREAM_DIR}/window_stats")
          .option("checkpointLocation", f"{STREAM_DIR}/_chk/window_stats").start())

    # ---------------- 3. Sketch xác suất (mergeable) ----------------
    glob = {"cms": CountMinSketch.for_error(0.0005, 0.01), "hll": HyperLogLog(12),
            "bloom": BloomFilter.for_capacity(100_000, 0.01), "clicks": 0, "new_item_events": 0}

    def build_partial(rows):
        cms, hll, items = CountMinSketch(glob["cms"].w, glob["cms"].d), HyperLogLog(12), set()
        for r in rows:
            cms.add(r.item_id)
            hll.add(r.session_id)
            items.add(r.item_id)
        yield cms, hll, items

    def update_sketches(batch, batch_id):
        clicks = batch.filter("type = 'click'").select("session_id", "item_id")
        parts = clicks.rdd.mapPartitions(build_partial).collect()
        if not parts:
            return
        cms, hll, items = reduce(lambda a, b: (a[0].merge(b[0]), a[1].merge(b[1]), a[2] | b[2]), parts)
        new_items = [i for i in items if i not in glob["bloom"]]
        for i in new_items:
            glob["bloom"].add(i)
        glob["cms"].merge(cms)
        glob["hll"].merge(hll)
        glob["clicks"] += cms.total
        candidates = [r.item_id for r in clicks.groupBy("item_id").count().orderBy(F.desc("count")).limit(50).collect()]
        top = sorted(((i, glob["cms"].estimate(i)) for i in candidates), key=lambda x: -x[1])[:10]
        snap = {"batch_id": batch_id, "clicks_total": glob["clicks"], "distinct_sessions_hll": round(glob["hll"].count()),
                "new_items_this_batch": len(new_items), "top_items_cms": top,
                "sketch_memory_kb": round((glob["cms"].memory_bytes() + glob["hll"].memory_bytes()
                                           + glob["bloom"].memory_bytes()) / 1024, 1)}
        os.makedirs(RESULTS_DIR, exist_ok=True)
        with open(os.path.join(RESULTS_DIR, "stream_sketch_snapshot.json"), "w") as fh:
            json.dump(snap, fh, indent=2)
        print(f"[sketches] batch {batch_id}: clicks={glob['clicks']:,} sessions~{snap['distinct_sessions_hll']:,} "
              f"new_items={len(new_items)} top={top[:3]}")

    q3 = (events.writeStream.foreachBatch(update_sketches).trigger(processingTime=args.trigger)
          .option("checkpointLocation", f"{STREAM_DIR}/_chk/sketches").start())

    if args.timeout:
        spark.streams.awaitAnyTermination(args.timeout)
        progress = {name: [{"batch": p["batchId"], "input_rows": p["numInputRows"],
                            "duration_ms": p["durationMs"].get("triggerExecution"),
                            "state_rows": sum(o["numRowsTotal"] for o in p.get("stateOperators", []))}
                           for p in map(as_dict, q.recentProgress)]
                    for name, q in (("predictions", q1), ("window_stats", q2), ("sketches", q3))}
        with open(os.path.join(RESULTS_DIR, "stream_progress.json"), "w") as fh:
            json.dump(progress, fh, indent=1)
        for q in (q1, q2, q3):
            q.stop()
    else:
        spark.streams.awaitAnyTermination()
    spark.stop()


if __name__ == "__main__":
    main()
