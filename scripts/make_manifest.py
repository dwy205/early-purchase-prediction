"""Ghi results/run_manifest.json: những gì cần để người khác kiểm chứng lại kết quả.

  - dataset snapshot: SHA-256 + kích thước của file nén và từng file .dat, số dòng
  - schema version (schema_v1) của bảng clicks/buys trong data lake
  - phiên bản mã (git commit), môi trường (Python, Spark, pyarrow), seed
  - tóm tắt latency logs của tầng streaming (từ results/stream_*.json)

Chạy từ thư mục gốc repo, sau scripts/download_data.sh:
    python scripts/make_manifest.py
Không cần Spark; chỉ đọc file và results/*.json.
"""
import datetime as dt
import hashlib
import json
import os
import platform
import statistics
import subprocess
from importlib import metadata

RAW_DIR = os.environ.get("RAW_DIR_LOCAL", "data/raw")
RESULTS_DIR = os.environ.get("RESULTS_DIR", "results")
FILES = ["yoochoose-data.7z", "yoochoose-clicks.dat", "yoochoose-buys.dat"]
SEED = 42

# Schema của data lake sau ingest (src/ingest.py). Đổi cột/kiểu thì tăng version.
SCHEMA = {
    "version": "schema_v1",
    "clicks": {"columns": {"session_id": "long", "ts": "timestamp (UTC)", "item_id": "long",
                           "category": "string", "cat_type": "string {special, missing, category, brand}"},
               "partition_by": "month (yyyy-MM)"},
    "buys": {"columns": {"session_id": "long", "ts": "timestamp (UTC)", "item_id": "long",
                         "price": "long", "quantity": "int"},
             "partition_by": "month (yyyy-MM)"},
    "split": {"history": "< 2014-07-01", "train": "2014-07-01 .. 2014-08-31", "test": ">= 2014-09-01"},
}


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def count_lines(path, chunk=1 << 24):
    n = 0
    with open(path, "rb") as f:
        while block := f.read(chunk):
            n += block.count(b"\n")
    return n


def git(*args):
    try:
        return subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def version(pkg):
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def load(name):
    path = os.path.join(RESULTS_DIR, name)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(round(q * (len(values) - 1))))]


def latency_summary():
    """Gom latency logs: độ trễ theo phiên (stream_eval_*) và thời gian từng micro-batch (stream_progress_*)."""
    out = {}
    for run in ("peak_60x", "fullday_300x"):
        ev, pr = load(f"stream_eval_{run}.json"), load(f"stream_progress_{run}.json")
        if ev is None:
            continue
        entry = {"session_latency_ms_p50_p95_p99": ev.get("latency_ms_p50_p95_p99"),
                 "sessions_scored": ev.get("sessions_scored")}
        if pr:
            batches = [b for b in pr.get("predictions", []) if b.get("input_rows", 0) > 0]
            dur = [b["duration_ms"] for b in batches]
            rows = sum(b["input_rows"] for b in batches)
            entry["micro_batches"] = {
                "n_non_empty": len(batches), "input_rows": rows,
                "duration_ms_median_p95_max": [statistics.median(dur), pct(dur, 0.95), max(dur)] if dur else None,
            }
        out[run] = entry
    return out


def main():
    data = {}
    for name in FILES:
        path = os.path.join(RAW_DIR, name)
        if not os.path.exists(path):
            data[name] = "missing (chạy scripts/download_data.sh)"
            continue
        entry = {"sha256": sha256(path), "bytes": os.path.getsize(path)}
        if name.endswith(".dat"):
            entry["lines"] = count_lines(path)
        data[name] = entry

    manifest = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "dataset": {"source": "https://s3-eu-west-1.amazonaws.com/yc-rdata/yoochoose-data.7z",
                    "license": "CC BY-NC-ND 4.0", "files": data},
        "schema": SCHEMA,
        "code": {"git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain"))},
        "environment": {"python": platform.python_version(), "pyspark": version("pyspark"),
                        "pyarrow": version("pyarrow"), "pandas": version("pandas"),
                        "kafka": "apache/kafka:3.9.1 (KRaft, docker-compose.yml)",
                        "hadoop": "apache/hadoop:3.4.1 (docker-compose.yml)", "seed": SEED},
        "streaming_latency_logs": latency_summary(),
        "result_files": sorted(f for f in os.listdir(RESULTS_DIR) if f.endswith(".json")),
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "run_manifest.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"[saved] {path}")
    print(json.dumps(manifest["dataset"]["files"], indent=2))


if __name__ == "__main__":
    main()
