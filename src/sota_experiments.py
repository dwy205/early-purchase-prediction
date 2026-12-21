"""Thí nghiệm bổ sung để so sánh với các công trình gần đây trong cùng điều kiện đánh giá.

Các công trình offline như Wen và cộng sự (2023) dùng thông tin của cả phiên và đánh giá trên
tập test có số phiên mua / không mua xấp xỉ nhau (1:1). F1 phụ thuộc mạnh vào tỉ lệ lớp dương,
nên F1 của bài này (test theo phân phối thật, 8,66% phiên có mua ở k = 3) không so thẳng được.

  2b. Mô hình k = 3 (huấn luyện y hệt train.py), chấm thêm trên test cân bằng 1:1.
  2a. Đặc trưng tính trên TOÀN BỘ click trước lượt mua (PREFIXES=all ở features.py),
      huấn luyện cùng cách, chấm trên cả phân phối thật lẫn test cân bằng 1:1.

Test cân bằng: giữ mọi phiên mua của tháng 9, lấy ngẫu nhiên cùng số phiên không mua;
lặp lại với N_REPEATS hạt giống khác nhau và báo trung bình, độ lệch chuẩn.
Ngưỡng cho test cân bằng được chọn trên validation cũng cân bằng 1:1 (không nhìn test).
AUC-ROC không phụ thuộc tỉ lệ lớp nên gần như không đổi giữa hai cách chấm.
Lưu ý: trên tập 1:1, đoán "mua" cho mọi phiên đã có F1 = 2/3, nên báo thêm accuracy
(ngưỡng tối đa accuracy chọn trên validation cân bằng) để thấy phần hơn đoán mò.

Chạy: PREFIXES=3,all python src/sota_experiments.py   (sau khi features.py đã ghi features/k=all)
Kết quả: results/sota_comparison.json (không ghi đè metrics.json).
"""
import os
import statistics

from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from common import LAKE_DIR, PREFIXES, get_spark, save_json, timer
from features import FEATURE_COLS
from train import SEED, best_f1_threshold, evaluate, make_estimator, undersample

MODELS = os.environ.get("MODELS", "gbt,rf").split(",")
N_REPEATS = int(os.environ.get("N_REPEATS", "5"))


def balance(df, seed):
    """Giữ mọi phiên dương, lấy ngẫu nhiên số phiên âm bằng số phiên dương."""
    pos = df.filter("label = 1")
    neg = df.filter("label = 0")
    n_pos, n_neg = pos.count(), neg.count()
    # sample() theo tỉ lệ nên số âm chỉ xấp xỉ n_pos; lấy dư 2% rồi limit cho đúng 1:1
    neg = neg.sample(False, min(1.0, 1.02 * n_pos / n_neg), seed=seed).limit(n_pos)
    return pos.unionByName(neg)


def best_acc_threshold(scored):
    """Ngưỡng cho accuracy cao nhất (dùng trên validation cân bằng)."""
    b = (scored.withColumn("b", F.floor(F.col("p") * 100).cast("int"))
         .groupBy("b").agg(F.sum("label").alias("pos"), F.count("*").alias("n"))
         .toPandas().sort_values("b", ascending=False))
    tp = b["pos"].cumsum()
    fp = b["n"].cumsum() - tp
    tn = (b["n"].sum() - b["pos"].sum()) - fp
    acc = (tp + tn) / b["n"].sum()
    return float(b.loc[acc.idxmax(), "b"] / 100.0)


def accuracy_at(scored, thr):
    r = scored.select(F.avg(((F.col("p") >= thr).cast("int") == F.col("label")).cast("double")).alias("acc"),
                      F.sum(((F.col("p") >= thr) & (F.col("label") == 1)).cast("int")).alias("tp"),
                      F.sum((F.col("p") >= thr).cast("int")).alias("pp"),
                      F.sum("label").alias("pos")).first()
    prec = r.tp / r.pp if r.pp else 0.0
    rec = r.tp / r.pos if r.pos else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"accuracy": round(r.acc, 4), "f1": round(f1, 4), "precision": round(prec, 4), "recall": round(rec, 4)}


def mean_std(rows, key):
    vals = [r[key] for r in rows]
    return {"mean": round(statistics.mean(vals), 4),
            "std": round(statistics.pstdev(vals), 4) if len(vals) > 1 else 0.0}


def main():
    spark = get_spark("05-sota-experiments")
    out = []

    for k in PREFIXES:
        df = spark.read.parquet(f"{LAKE_DIR}/features/k={k}")
        train_full = df.filter("split = 'train'")
        test = df.filter("split = 'test'").cache()
        # chia train/validation và undersample y hệt train.py để mô hình k = 3 trùng với Bảng 7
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

            # 1) phân phối thật, ngưỡng chọn trên validation phân phối thật (như train.py)
            thr = float(best_f1_threshold(score(valid)))
            real = evaluate(score(test), thr)

            # 2) test cân bằng 1:1, ngưỡng chọn trên validation cân bằng 1:1; lặp N_REPEATS lần
            reps = []
            for i in range(N_REPEATS):
                s = SEED + i
                vb = score(balance(valid, s)).cache()
                tb = score(balance(test, s)).cache()
                thr_bal = float(best_f1_threshold(vb))
                m = evaluate(tb, thr_bal)
                # ngưỡng tối đa accuracy: F1 trên tập 1:1 có "sàn" 0,667 (đoán tất cả là mua),
                # nên báo thêm accuracy để thấy mô hình hơn đoán mò bao nhiêu
                thr_acc = best_acc_threshold(vb)
                m["at_best_accuracy_threshold"] = {"threshold": thr_acc, **accuracy_at(tb, thr_acc)}
                m["accuracy_at_f1_threshold"] = accuracy_at(tb, thr_bal)["accuracy"]
                m["seed"] = s
                vb.unpersist(), tb.unpersist()
                reps.append(m)
                print(f"  {name} k={k} balanced seed={s}: {m}")

            row = {
                "k": k, "model": name, "fit_s": timings["fit"], "n_train": fit_part.count(),
                "n_test_real": test.count(),
                "real_distribution": real,
                "balanced_1to1": {
                    **{key: mean_std(reps, key) for key in ("auc_roc", "auc_pr", "precision", "recall", "f1",
                                                             "threshold", "accuracy_at_f1_threshold")},
                    "best_accuracy": {key: mean_std([r["at_best_accuracy_threshold"] for r in reps], key)
                                      for key in ("threshold", "accuracy", "f1", "precision", "recall")},
                    "trivial_all_positive_f1": round(2 / 3, 4),
                },
                "balanced_runs": reps,
            }
            print(row["real_distribution"], row["balanced_1to1"]["f1"])
            out.append(row)
            save_json({"note": __doc__.strip().split("\n")[0], "n_repeats": N_REPEATS, "results": out},
                      "sota_comparison.json")
        fit_part.unpersist(), valid.unpersist(), test.unpersist()

    spark.stop()


if __name__ == "__main__":
    main()
