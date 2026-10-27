#!/usr/bin/env bash
# Tầng batch: chạy toàn bộ pipeline offline theo thứ tự. Dùng được cả local lẫn trong container client.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
$PY src/ingest.py            # 1. CSV -> Parquet (HDFS hoặc local)
$PY src/eda.py               # 2. Phân tích khám phá + biểu đồ
$PY src/features.py          # 3. Đặc trưng theo prefix k + bảng thống kê item (batch view)
$PY tests/test_feature_parity.py   # kiểm tra đặc trưng online == batch
$PY src/train.py             # 4. LR / RF / GBT cho từng k, lưu GBT k=3 cho streaming
$PY src/plot_results.py      #    biểu đồ kết quả mô hình
$PY src/sketch_benchmark.py  # 6. Bloom filter / Count-Min / HyperLogLog
$PY src/segmentation.py      # 7. PCA + K-means
$PY src/scalability.py       # 8. Thời gian chạy theo số core / kích thước dữ liệu
