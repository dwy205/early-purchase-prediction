"""Bước 7 - Giảm chiều (PCA, Chương 3) và gom cụm phiên (K-means, Chương 9) trên Spark MLlib.

Mục tiêu: tìm các nhóm hành vi duyệt web khác nhau và xem tỉ lệ mua của từng nhóm,
dùng làm phân tích bổ trợ cho mô hình dự đoán.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pyspark.ml import Pipeline
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import PCA, StandardScaler, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from common import LAKE_DIR, RESULTS_DIR, get_spark, save_json, timer
from features import FEATURE_COLS

K_PREFIX = int(os.environ.get("SEG_K", "3"))
TIME_COLS = ["duration_s", "mean_gap_s", "max_gap_s", "std_gap_s", "last_gap_s"]


def main():
    spark = get_spark("07-segmentation")
    df = spark.read.parquet(f"{LAKE_DIR}/features/k={K_PREFIX}").filter("split = 'train'")
    for c in TIME_COLS:  # thời gian phân bố đuôi dài -> log
        df = df.withColumn(c, F.log1p(F.col(c)))
    df = df.cache()
    out, timings = {"n_sessions": df.count()}, {}

    prep = Pipeline(stages=[
        VectorAssembler(inputCols=FEATURE_COLS, outputCol="raw", handleInvalid="skip"),
        StandardScaler(inputCol="raw", outputCol="scaled", withMean=True, withStd=True),
        PCA(k=len(FEATURE_COLS), inputCol="scaled", outputCol="pca_all"),
    ])
    with timer("pca", timings):
        prep_model = prep.fit(df)
    ev = prep_model.stages[-1].explainedVariance.toArray()
    cum = np.cumsum(ev)
    n_comp = int(np.searchsorted(cum, 0.90) + 1)
    out["pca"] = {"explained_variance": ev.round(4).tolist(), "n_components_90pct": n_comp}
    loadings = prep_model.stages[-1].pc.toArray()
    out["pca"]["top_loadings_pc1"] = sorted(zip(FEATURE_COLS, loadings[:, 0].round(3).tolist()), key=lambda x: -abs(x[1]))[:6]
    out["pca"]["top_loadings_pc2"] = sorted(zip(FEATURE_COLS, loadings[:, 1].round(3).tolist()), key=lambda x: -abs(x[1]))[:6]

    reduced = PCA(k=n_comp, inputCol="scaled", outputCol="pca").fit(prep_model.transform(df))
    data = reduced.transform(prep_model.transform(df)).select("session_id", "label", "pca", *FEATURE_COLS).cache()

    sample = data.sample(False, min(1.0, 200_000 / out["n_sessions"]), seed=1).cache()
    scores = []
    with timer("kmeans_sweep", timings):
        for k in range(2, 11):
            km = KMeans(k=k, featuresCol="pca", seed=1, maxIter=30).fit(sample)
            sil = ClusteringEvaluator(featuresCol="pca").evaluate(km.transform(sample))
            scores.append({"k": k, "silhouette": round(sil, 4), "wssse": km.summary.trainingCost})
            print(scores[-1])
    best_k = max(scores, key=lambda s: s["silhouette"])["k"]
    best_k = max(best_k, 4)  # silhouette thường chọn k = 2; giữ ít nhất 4 nhóm để phân tích hành vi có ý nghĩa
    out["kmeans_sweep"], out["kmeans_k"] = scores, best_k

    with timer("kmeans_full", timings):
        km = KMeans(k=best_k, featuresCol="pca", seed=1, maxIter=50).fit(data)
    clustered = km.transform(data)
    profile = (
        clustered.groupBy("prediction")
        .agg(F.count("*").alias("n"), F.avg("label").alias("buy_rate"),
             *[F.avg(c).alias(c) for c in ["duration_s", "n_items", "revisit_ratio", "frac_special",
                                             "item_cvr_mean", "item_clicks_prevday_max", "start_hour"]])
        .orderBy(F.desc("buy_rate")).toPandas()
    )
    profile["share"] = profile["n"] / profile["n"].sum()
    out["clusters"] = profile.round(4).to_dict("records")
    print(profile)

    pts = clustered.sample(False, 20_000 / out["n_sessions"], seed=2).select(
        vector_to_array("pca").alias("v"), "prediction").toPandas()
    xy = np.vstack(pts["v"].to_numpy())
    plt.figure(figsize=(7, 5))
    sc = plt.scatter(xy[:, 0], xy[:, 1], c=pts["prediction"], s=3, cmap="tab10", alpha=0.6)
    plt.xlabel("PC1"); plt.ylabel("PC2")
    plt.title(f"Phiên chiếu lên 2 thành phần chính, tô màu theo {best_k} cụm K-means")
    plt.legend(*sc.legend_elements(), title="Cụm", loc="best", fontsize=8)
    plt.tight_layout()
    os.makedirs(f"{RESULTS_DIR}/figures", exist_ok=True)
    plt.savefig(f"{RESULTS_DIR}/figures/pca_kmeans.png", dpi=130)
    plt.close()

    plt.figure(figsize=(6, 3.5))
    plt.bar(range(1, len(ev) + 1), ev, color="#9db4d3", label="từng thành phần")
    plt.plot(range(1, len(ev) + 1), cum, "o-", color="#c0392b", ms=3, label="tích luỹ")
    plt.axhline(0.9, ls="--", color="gray")
    plt.xlabel("Thành phần chính"); plt.ylabel("Phương sai giải thích"); plt.legend()
    plt.title(f"{n_comp} thành phần giữ 90% phương sai")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/figures/pca_variance.png", dpi=130)

    out["timings_s"] = timings
    save_json(out, "segmentation.json")
    spark.stop()


if __name__ == "__main__":
    main()
