"""Bước 4 - Huấn luyện và đánh giá LR / Random Forest / GBT bằng Spark MLlib cho từng prefix k.

- Train: phiên tháng 7-8, test: phiên tháng 9 (chia theo thời gian).
- Mất cân bằng lớp: undersample lớp âm trong tập huấn luyện về tỉ lệ NEG_RATIO : 1.
- Ngưỡng quyết định chọn trên tập validation (10% train, giữ phân phối gốc) để tối đa F1,
  rồi áp dụng nguyên ngưỡng đó lên test.
- Metric: AUC-ROC, AUC-PR, Precision/Recall/F1 tại ngưỡng, Precision@top5%.
"""
import os

from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier, LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from common import LAKE_DIR, MODELS_DIR, PREFIXES, get_spark, save_json, timer
from features import FEATURE_COLS

NEG_RATIO = float(os.environ.get("NEG_RATIO", "3"))
SEED = 42
MODELS = os.environ.get("MODELS", "lr,rf,gbt").split(",")
SAVE_MODEL_K = int(os.environ.get("SAVE_MODEL_K", "3"))  # mô hình GBT tại k này được lưu cho tầng streaming


def make_estimator(name):
    if name == "lr":
        return [StandardScaler(inputCol="raw", outputCol="features"),
                LogisticRegression(featuresCol="features", maxIter=50, regParam=0.001)]
    if name == "rf":
        return [RandomForestClassifier(featuresCol="raw", numTrees=100, maxDepth=10, subsamplingRate=0.7, seed=SEED)]
    if name == "gbt":
        return [GBTClassifier(featuresCol="raw", maxIter=80, maxDepth=6, stepSize=0.1, subsamplingRate=0.8, seed=SEED)]
    raise ValueError(name)


def undersample(df):
    pos = df.filter("label = 1")
    neg = df.filter("label = 0")
    n_pos, n_neg = pos.count(), neg.count()
    frac = min(1.0, NEG_RATIO * n_pos / n_neg)
    return pos.unionByName(neg.sample(False, frac, seed=SEED))


def best_f1_threshold(scored):
    """Quét ngưỡng trên validation (tính phân tán bằng groupBy theo bucket xác suất)."""
    buckets = (
        scored.withColumn("b", F.floor(F.col("p") * 100).cast("int"))
        .groupBy("b").agg(F.sum("label").alias("pos"), F.count("*").alias("n"))
        .toPandas().sort_values("b", ascending=False)
    )
    total_pos = buckets["pos"].sum()
    tp = buckets["pos"].cumsum()
    pred = buckets["n"].cumsum()
    precision = tp / pred
    recall = tp / total_pos
    f1 = 2 * precision * recall / (precision + recall)
    best = f1.idxmax()
    return buckets.loc[best, "b"] / 100.0


def evaluate(scored, threshold):
    roc = BinaryClassificationEvaluator(rawPredictionCol="p", metricName="areaUnderROC").evaluate(scored)
    pr = BinaryClassificationEvaluator(rawPredictionCol="p", metricName="areaUnderPR").evaluate(scored)
    c = scored.select(
        F.sum(((F.col("p") >= threshold) & (F.col("label") == 1)).cast("int")).alias("tp"),
        F.sum(((F.col("p") >= threshold) & (F.col("label") == 0)).cast("int")).alias("fp"),
        F.sum(((F.col("p") < threshold) & (F.col("label") == 1)).cast("int")).alias("fn"),
        F.avg("label").alias("pos_rate"),
    ).first()
    precision = c.tp / (c.tp + c.fp) if c.tp + c.fp else 0.0
    recall = c.tp / (c.tp + c.fn) if c.tp + c.fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    top5_cut = scored.approxQuantile("p", [0.95], 0.001)[0]
    p_at5 = scored.filter(F.col("p") >= top5_cut).agg(F.avg("label")).first()[0]
    return {
        "auc_roc": round(roc, 4), "auc_pr": round(pr, 4), "threshold": threshold,
        "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4),
        "precision_top5pct": round(p_at5, 4), "pos_rate": round(c.pos_rate, 4),
        "lift_top5pct": round(p_at5 / c.pos_rate, 2),
    }


def main():
    spark = get_spark("04-train")
    results, importances = [], {}

    for k in PREFIXES:
        df = spark.read.parquet(f"{LAKE_DIR}/features/k={k}")
        train_full = df.filter("split = 'train'")
        test = df.filter("split = 'test'").cache()
        fit_part, valid = train_full.randomSplit([0.9, 0.1], seed=SEED)
        fit_part = undersample(fit_part).cache()
        valid = valid.cache()
        print(f"\n=== k={k}: fit={fit_part.count()} valid={valid.count()} test={test.count()}")

        for name in MODELS:
            pipe = Pipeline(stages=[VectorAssembler(inputCols=FEATURE_COLS, outputCol="raw", handleInvalid="keep"),
                                    *make_estimator(name)])
            timings = {}
            with timer("fit", timings):
                model = pipe.fit(fit_part)

            def score(d):
                return model.transform(d).select("label", vector_to_array("probability")[1].alias("p"))

            threshold = best_f1_threshold(score(valid))
            with timer("eval", timings):
                m = evaluate(score(test), threshold)
            m.update({"k": k, "model": name, "fit_s": timings["fit"], "n_train": fit_part.count()})
            print(m)
            results.append(m)

            if name == "gbt":
                imp = model.stages[-1].featureImportances.toArray()
                importances[f"k={k}"] = dict(sorted(zip(FEATURE_COLS, map(float, imp)), key=lambda x: -x[1]))
                if k == SAVE_MODEL_K:
                    model.write().overwrite().save(f"{MODELS_DIR}/gbt_k{k}")
                    save_json({"k": k, "threshold": threshold, "features": FEATURE_COLS}, "serving_model.json")
        save_json({"metrics": results, "gbt_feature_importance": importances}, "metrics.json")
        fit_part.unpersist(), valid.unpersist(), test.unpersist()

    spark.stop()


if __name__ == "__main__":
    main()
