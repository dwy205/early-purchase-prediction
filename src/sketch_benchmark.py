"""Bước 6 - Thực nghiệm Bloom filter / Count-Min sketch / HyperLogLog trên dữ liệu thật.

Mỗi partition Spark dựng sketch riêng (mapPartitions), driver gộp lại, sau đó so với
đáp án chính xác do Spark tính bằng groupBy/countDistinct. Kết quả: sai số theo bộ nhớ.
"""
import os
from functools import reduce

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyspark.sql import functions as F

from common import LAKE_DIR, RESULTS_DIR, TRAIN_END, get_spark, save_json, timer
from sketches import BloomFilter, CountMinSketch, HyperLogLog

CMS_EPS = [0.01, 0.002, 0.0005, 0.0001]
HLL_P = [6, 8, 10, 12, 14]
BLOOM_FP = [0.1, 0.01, 0.001]


def main():
    spark = get_spark("06-sketches")
    spark.sparkContext.addPyFile(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sketches.py"))
    clicks = spark.read.parquet(f"{LAKE_DIR}/clicks")
    sept = clicks.filter(F.col("ts") >= TRAIN_END).select("session_id", "item_id").cache()
    n_events = sept.count()
    out, timings = {"n_events": n_events}, {}

    # ---------- Count-Min sketch: tần suất click của item ----------
    def build_cms(rows):
        sk = [CountMinSketch.for_error(e, 0.01) for e in CMS_EPS]
        for r in rows:
            for s in sk:
                s.add(r.item_id)
        yield sk

    with timer("cms", timings):
        parts = sept.rdd.mapPartitions(build_cms).collect()
        merged = reduce(lambda a, b: [x.merge(y) for x, y in zip(a, b)], parts)
    exact = sept.groupBy("item_id").count().orderBy(F.desc("count")).toPandas()
    cms_rows = []
    for eps, sk in zip(CMS_EPS, merged):
        est = exact["item_id"].map(sk.estimate)
        err = est - exact["count"]
        top = exact.head(100)
        top_rel = ((top["item_id"].map(sk.estimate) - top["count"]) / top["count"]).mean()
        cms_rows.append({
            "eps": eps, "width": sk.w, "depth": sk.d, "memory_kb": sk.memory_bytes() / 1024,
            "mean_abs_err": float(err.mean()), "max_abs_err": int(err.max()),
            "bound_eps_N": eps * n_events, "top100_mean_rel_err": float(top_rel),
            "exact_items": len(exact),
        })
    out["count_min"] = cms_rows

    # ---------- HyperLogLog: số phiên phân biệt ----------
    def build_hll(rows):
        sk = [HyperLogLog(p) for p in HLL_P]
        for r in rows:
            for s in sk:
                s.add(r.session_id)
        yield sk

    with timer("hll", timings):
        parts = sept.rdd.mapPartitions(build_hll).collect()
        merged = reduce(lambda a, b: [x.merge(y) for x, y in zip(a, b)], parts)
    exact_sessions = sept.select("session_id").distinct().count()
    spark_hll = sept.agg(F.approx_count_distinct("session_id", rsd=0.01)).first()[0]
    out["hyperloglog"] = {
        "exact": exact_sessions,
        "spark_approx_count_distinct_rsd_0.01": spark_hll,
        "ours": [{"p": p, "registers": 1 << p, "memory_kb": s.memory_bytes() / 1024, "estimate": round(s.count()),
                  "rel_err": (s.count() - exact_sessions) / exact_sessions,
                  "theory_std_err": 1.04 / (1 << p) ** 0.5} for p, s in zip(HLL_P, merged)],
    }

    # ---------- Bloom filter: item tháng 9 đã từng xuất hiện trước đó chưa? ----------
    past_items = clicks.filter(F.col("ts") < TRAIN_END).select("item_id").distinct()
    n_past = past_items.count()

    def build_bloom(rows):
        sk = [BloomFilter.for_capacity(n_past, fp) for fp in BLOOM_FP]
        for r in rows:
            for s in sk:
                s.add(r.item_id)
        yield sk

    with timer("bloom", timings):
        parts = past_items.rdd.mapPartitions(build_bloom).collect()
        blooms = reduce(lambda a, b: [x.merge(y) for x, y in zip(a, b)], parts)
    sept_items = sept.select("item_id").distinct()
    truly_new = sept_items.join(past_items, "item_id", "left_anti").toPandas()["item_id"]
    bloom_rows = []
    for fp, b in zip(BLOOM_FP, blooms):
        false_pos = sum(1 for i in truly_new if i in b)
        bloom_rows.append({"target_fp": fp, "bits": b.m, "hashes": b.k, "memory_kb": b.memory_bytes() / 1024,
                           "n_new_items": len(truly_new), "observed_fp_rate": false_pos / max(1, len(truly_new)),
                           "exact_set_memory_kb_est": n_past * 8 / 1024})
    out["bloom"] = {"n_past_items": n_past, "rows": bloom_rows}
    out["timings_s"] = timings
    save_json(out, "sketches.json")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot([r["memory_kb"] for r in cms_rows], [r["mean_abs_err"] for r in cms_rows], "o-", label="CMS: sai số TB")
    axes[0].set_xscale("log"); axes[0].set_xlabel("Bộ nhớ (KB)"); axes[0].set_ylabel("Sai số tuyệt đối TB (click)")
    axes[0].set_title("Count-Min sketch: tần suất item")
    hll = out["hyperloglog"]["ours"]
    axes[1].plot([r["memory_kb"] for r in hll], [abs(r["rel_err"]) * 100 for r in hll], "o-", label="thực tế")
    axes[1].plot([r["memory_kb"] for r in hll], [r["theory_std_err"] * 100 for r in hll], "--", label="lý thuyết 1.04/√m")
    axes[1].set_xscale("log"); axes[1].set_xlabel("Bộ nhớ (KB)"); axes[1].set_ylabel("|Sai số tương đối| (%)")
    axes[1].set_title("HyperLogLog: số phiên phân biệt"); axes[1].legend()
    plt.tight_layout()
    os.makedirs(f"{RESULTS_DIR}/figures", exist_ok=True)
    plt.savefig(f"{RESULTS_DIR}/figures/sketches.png", dpi=130)
    spark.stop()


if __name__ == "__main__":
    main()
