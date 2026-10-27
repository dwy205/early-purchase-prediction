"""Tính đặc trưng cho MỘT phiên - phiên bản online của features.features_for_prefix.

Tầng streaming gọi session_features_rows trong applyInPandasWithState khi phiên vừa đạt k click.
Hàm viết bằng Python/numpy thuần (không dựng DataFrame) vì được gọi hàng chục nghìn lần mỗi phút.
tests/test_feature_parity.py kiểm tra kết quả trùng với bản Spark batch, nên mô hình huấn luyện
offline dùng được nguyên vẹn khi chạy online.
"""
from collections import Counter
from datetime import datetime, timezone

import numpy as np

from features import FEATURE_COLS

# Các cột mà mỗi click đã được gắn sẵn (stream-static join với bảng thống kê của tầng batch)
CLICK_COLS = ["t", "item_id", "category", "cat_type", "item_pop", "item_cvr", "item_sess_cvr",
              "item_price", "cat_cvr", "unseen", "prev_clicks", "prev_buys", "trend"]
_I = {c: i for i, c in enumerate(CLICK_COLS)}


def session_features_rows(rows: list, k: int) -> dict:
    """rows: list các click (thứ tự cột như CLICK_COLS) TRƯỚC lượt mua, ít nhất k dòng."""
    c = sorted(rows, key=lambda r: (r[0], r[1]))[:k]
    col = lambda name: np.array([r[_I[name]] for r in c], dtype=float)  # noqa: E731
    t = col("t")
    gaps = np.diff(t)
    items = [r[1] for r in c]
    cats = [r[3] for r in c]
    n_items = len(set(items))
    start = datetime.fromtimestamp(t[0], tz=timezone.utc)
    dow = (start.weekday() + 1) % 7 + 1          # giống dayofweek của Spark: 1 = Chủ nhật ... 7 = Thứ bảy
    pop, cvr, scvr = col("item_pop"), col("item_cvr"), col("item_sess_cvr")
    prev_c, prev_b = np.log1p(col("prev_clicks")), np.log1p(col("prev_buys"))
    f = {
        "duration_s": t[-1] - t[0],
        "mean_gap_s": gaps.mean() if len(gaps) else 0.0,
        "max_gap_s": gaps.max() if len(gaps) else 0.0,
        "std_gap_s": gaps.std() if len(gaps) else 0.0,
        "last_gap_s": gaps[-1] if len(gaps) else 0.0,
        "n_items": n_items,
        "n_cats": len({r[2] for r in c}),
        "revisit_ratio": 1 - n_items / k,
        "max_item_repeat": max(Counter(items).values()),
        "frac_special": cats.count("special") / k,
        "frac_missing": cats.count("missing") / k,
        "frac_category": cats.count("category") / k,
        "frac_brand": cats.count("brand") / k,
        "start_hour": start.hour,
        "start_dow": dow,
        "is_weekend": int(dow in (1, 7)),
        "item_pop_mean": pop.mean(),
        "item_pop_max": pop.max(),
        "last_item_pop": pop[-1],
        "item_cvr_mean": cvr.mean(),
        "item_cvr_max": cvr.max(),
        "last_item_cvr": cvr[-1],
        "cat_cvr_mean": col("cat_cvr").mean(),
        "item_price_mean": col("item_price").mean(),
        "frac_unseen_items": col("unseen").mean(),
        "item_sess_cvr_mean": scvr.mean(),
        "item_sess_cvr_max": scvr.max(),
        "item_clicks_prevday_mean": prev_c.mean(),
        "item_clicks_prevday_max": prev_c.max(),
        "item_buys_prevday_max": prev_b.max(),
        "item_trend_mean": col("trend").mean(),
    }
    return {name: float(f[name]) for name in FEATURE_COLS}


def session_features(clicks, k: int) -> dict:
    """Như trên nhưng nhận pandas DataFrame có các cột CLICK_COLS (dùng trong test)."""
    return session_features_rows(clicks[CLICK_COLS].to_numpy(dtype=object).tolist(), k)


