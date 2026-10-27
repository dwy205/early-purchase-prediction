"""Phát lại (replay) sự kiện click/mua của YooChoose vào Kafka như một website thật.

- Đọc click + buy của các ngày được chọn thẳng từ file log thô (.dat), sắp theo thời gian.
- Gửi vào topic `events` dạng JSON; key = session_id nên mọi sự kiện của một phiên
  vào cùng một partition Kafka và giữ đúng thứ tự.
- --speedup: tua nhanh thời gian (600 = 1 ngày phát trong 144 giây); 0 = gửi nhanh nhất có thể.

Ví dụ:  python streaming/producer.py --start 2014-09-01 --days 1 --speedup 600
        python streaming/producer.py --start 2014-09-01T12:00 --hours 4 --speedup 60   # giờ cao điểm
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
from kafka import KafkaProducer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from common import KAFKA_BOOTSTRAP, RAW_DIR  # noqa: E402


def read_raw(path: str, names: list[str], prefixes: list[str]) -> pd.DataFrame:
    """Đọc file .dat theo luồng (từng khối), chỉ giữ các dòng thuộc những ngày cần phát lại."""
    opts = pacsv.ConvertOptions(column_types={"ts": pa.string(), "category": pa.string()})
    reader = pacsv.open_csv(path, read_options=pacsv.ReadOptions(column_names=names, block_size=64 << 20),
                            convert_options=opts)
    keep = []
    for batch in reader:
        day = pc.utf8_slice_codeunits(batch.column("ts"), 0, 10)
        mask = pc.is_in(day, value_set=pa.array(prefixes))
        if pc.any(mask).as_py():
            keep.append(batch.filter(mask))
    return pa.Table.from_batches(keep).to_pandas() if keep else pd.DataFrame(columns=names)


def load_events(start: str, days: int, hours: float = 0) -> pd.DataFrame:
    lo = pd.Timestamp(start, tz="UTC")
    hi = lo + (pd.Timedelta(hours=hours) if hours else pd.Timedelta(days=days))
    dates = sorted({d.strftime("%Y-%m-%d") for d in pd.date_range(lo.floor("D"), hi, freq="D") if d < hi})
    raw = RAW_DIR.removeprefix("file://")
    clicks = read_raw(f"{raw}/yoochoose-clicks.dat", ["session_id", "ts", "item_id", "category"], dates)
    cat = pd.to_numeric(clicks["category"], errors="coerce")
    clicks["cat_type"] = np.select(
        [clicks["category"] == "S", clicks["category"] == "0", cat.between(1, 12)],
        ["special", "missing", "category"], default="brand")
    clicks["type"] = "click"
    buys = read_raw(f"{raw}/yoochoose-buys.dat", ["session_id", "ts", "item_id", "price", "quantity"], dates)
    buys["type"] = "buy"
    ev = pd.concat([clicks, buys[["session_id", "ts", "item_id", "type"]]], ignore_index=True)
    ev["ts"] = pd.to_datetime(ev["ts"], utc=True)
    ev = ev[(ev["ts"] >= lo) & (ev["ts"] < hi)]
    return ev.sort_values("ts", kind="stable")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2014-09-01", help="ngày hoặc thời điểm bắt đầu, vd 2014-09-01T12:00")
    ap.add_argument("--days", type=int, default=1)
    ap.add_argument("--hours", type=float, default=0, help="chỉ phát N giờ kể từ --start (0 = theo --days)")
    ap.add_argument("--speedup", type=float, default=600.0)
    ap.add_argument("--topic", default="events")
    ap.add_argument("--limit", type=int, default=0, help="chỉ gửi N sự kiện đầu (0 = tất cả)")
    args = ap.parse_args()

    ev = load_events(args.start, args.days, args.hours)
    if args.limit:
        ev = ev.head(args.limit)
    print(f"Replaying {len(ev):,} events ({(ev['type'] == 'buy').sum():,} buys) to topic '{args.topic}'")

    producer = KafkaProducer(bootstrap_servers=KAFKA_BOOTSTRAP, linger_ms=20, batch_size=64 * 1024,
                             key_serializer=lambda k: str(k).encode(),
                             value_serializer=lambda v: json.dumps(v).encode())
    t0_event = ev["ts"].iloc[0]
    t0_wall = time.time()
    for i, row in enumerate(ev.itertuples(index=False)):
        if args.speedup > 0:
            due = t0_wall + (row.ts - t0_event).total_seconds() / args.speedup
            delay = due - time.time()
            if delay > 0:
                time.sleep(delay)
        msg = {"type": row.type, "session_id": int(row.session_id), "item_id": int(row.item_id),
               "ts": row.ts.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"}
        if row.type == "click":
            msg["category"], msg["cat_type"] = row.category, row.cat_type
        producer.send(args.topic, key=row.session_id, value=msg)
        if (i + 1) % 50_000 == 0:
            rate = (i + 1) / (time.time() - t0_wall)
            print(f"  sent {i + 1:,} events, {rate:,.0f} ev/s, event time {row.ts}")
    producer.flush()
    print(f"Done in {time.time() - t0_wall:.1f}s")


if __name__ == "__main__":
    main()
