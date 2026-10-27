#!/usr/bin/env bash
# Khởi động Kafka 1 node (chế độ KRaft, không cần ZooKeeper) và tạo topic, dùng khi không có Docker.
# Dùng: KAFKA_HOME=/path/to/kafka_2.13-3.9.1 bash streaming/kafka_local.sh
set -euo pipefail
: "${KAFKA_HOME:?Đặt KAFKA_HOME tới thư mục Kafka đã giải nén}"
LOG_DIR=${KAFKA_LOG_DIR:-/tmp/kraft-logs}
CONF=/tmp/kraft-server.properties
sed "s#^log.dirs=.*#log.dirs=$LOG_DIR#" "$KAFKA_HOME/config/kraft/server.properties" > "$CONF"

if [ ! -f "$LOG_DIR/meta.properties" ]; then
  "$KAFKA_HOME/bin/kafka-storage.sh" format -t "$("$KAFKA_HOME/bin/kafka-storage.sh" random-uuid)" -c "$CONF"
fi
nohup "$KAFKA_HOME/bin/kafka-server-start.sh" "$CONF" > /tmp/kafka.log 2>&1 &
for _ in $(seq 1 30); do
  "$KAFKA_HOME/bin/kafka-topics.sh" --bootstrap-server localhost:9092 --list >/dev/null 2>&1 && break
  sleep 1
done
# 4 partition: key = session_id nên mỗi phiên luôn nằm trong một partition (giữ thứ tự)
for t in events predictions; do
  "$KAFKA_HOME/bin/kafka-topics.sh" --bootstrap-server localhost:9092 --create --if-not-exists \
    --topic "$t" --partitions 4 --replication-factor 1
done
echo "Kafka ready on localhost:9092"
