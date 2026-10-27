#!/usr/bin/env bash
# Tầng tốc độ: chạy Spark Structured Streaming và phát lại dữ liệu vào Kafka (mặc định 4 giờ cao điểm).
# Cần Kafka đang chạy (docker compose hoặc streaming/kafka_local.sh) và đã chạy run_batch.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
START=${START:-2014-09-01T12:00}   # giờ cao điểm
HOURS=${HOURS:-4}
SPEEDUP=${SPEEDUP:-60}         # 60 = 4 giờ dữ liệu phát trong 4 phút
$PY streaming/stream_job.py --timeout "${STREAM_SECONDS:-360}" &
JOB=$!
sleep 60                        # chờ Spark khởi động và nạp batch view
$PY streaming/producer.py --start "$START" --hours "$HOURS" --speedup "$SPEEDUP"
wait $JOB
$PY streaming/evaluate_stream.py
