"""Kiểm tra đặc trưng online (pandas, dùng trong streaming) khớp với đặc trưng batch (Spark).

Chạy: python tests/test_feature_parity.py   (sau khi đã chạy src/features.py)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from common import LAKE_DIR, get_spark  # noqa: E402
from features import FEATURE_COLS  # noqa: E402
from online_features import CLICK_COLS, session_features  # noqa: E402

N_SESSIONS = 500


def main():
    spark = get_spark("test-parity")
    failures = 0
    for k in (1, 3, 5):
        feats = spark.read.parquet(f"{LAKE_DIR}/features/k={k}").filter("split = 'test'")
        sample = feats.sample(False, min(1.0, 3 * N_SESSIONS / feats.count()), seed=7).limit(N_SESSIONS)
        batch = sample.toPandas().set_index("session_id")
        clicks = (spark.read.parquet(f"{LAKE_DIR}/clicks_enriched")
                  .join(sample.select("session_id"), "session_id")
                  .select("session_id", *CLICK_COLS).toPandas())
        for sid, grp in clicks.groupby("session_id"):
            online = session_features(grp, k)
            for col in FEATURE_COLS:
                b = float(batch.at[sid, col])
                if not np.isclose(online[col], b, rtol=1e-6, atol=1e-6):
                    failures += 1
                    if failures <= 10:
                        print(f"MISMATCH k={k} session={sid} {col}: online={online[col]} batch={b}")
        print(f"k={k}: checked {len(batch)} sessions x {len(FEATURE_COLS)} features")
    spark.stop()
    assert failures == 0, f"{failures} mismatches"
    print("OK: online features == batch features")


if __name__ == "__main__":
    main()
