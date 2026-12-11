# Early Purchase Prediction trên Big Data

BTL môn **Dữ liệu lớn (CO3137)**: dự đoán **sớm** một phiên duyệt web có kết thúc bằng mua hàng hay không,
chỉ dựa vào **k click đầu tiên**, trên bộ dữ liệu clickstream YooChoose (RecSys Challenge 2015,
33 triệu click, 9,25 triệu phiên, 1,15 triệu lượt mua). Hệ thống được xây theo **kiến trúc Lambda**:
tầng batch dùng Spark trên HDFS để làm đặc trưng và huấn luyện mô hình, tầng tốc độ dùng Kafka +
Spark Structured Streaming để chấm điểm từng phiên đang diễn ra.

## Kiến trúc

```
                         ┌────────────────────── TẦNG BATCH (Spark trên HDFS) ───────────────────────┐
 yoochoose-*.dat ──────► │ ingest → Parquet ─► EDA ─► đặc trưng prefix k ─► LR / RF / GBT (MLlib)     │
 (log thô, 1,9 GB)       │                             │                         │                     │
                         │                  item_stats, cat_stats,          mô hình GBT k=3           │
                         │                  daily_item_stats (batch view)   + ngưỡng tối ưu F1        │
                         └─────────────────────────────┬─────────────────────────┬───────────────────┘
                                                       │ stream-static join      │ load
 producer.py ──► Kafka `events` ──► Spark Structured Streaming ───────────────────┴──► Kafka `predictions`
 (phát lại log    (key=session_id)   ├─ state theo phiên (applyInPandasWithState, watermark 30')   + Parquet
  theo thời gian)                    ├─ cửa sổ 10' : click, mua, số phiên (HyperLogLog++)
                                     └─ foreachBatch: Count-Min sketch, HyperLogLog, Bloom filter
                         └────────────────────────── TẦNG TỐC ĐỘ ───────────────────────────────────┘
```

## Liên hệ với đề cương môn học

| Chương | Nội dung trong đề cương | Thể hiện trong BTL |
| --- | --- | --- |
| 1, 13 | Big Data, kiến trúc Lambda/Kappa | Kiến trúc Lambda: batch view (HDFS) + speed layer (Kafka/Spark Streaming) |
| 3 | Giảm chiều (PCA) | `src/segmentation.py`: PCA trên 31 đặc trưng phiên |
| 5 | Dữ liệu dòng, publish/subscribe, cửa sổ | Kafka topic `events`/`predictions`, tumbling window 10 phút, watermark |
| 6 | Sampling, Bloom filter, Count-Min sketch, đếm phần tử phân biệt | `src/sketches.py` tự cài đặt, `src/sketch_benchmark.py` đo sai số theo bộ nhớ, dùng trực tiếp trong stream |
| 7 | Kafka, Spark Streaming | `streaming/producer.py`, `streaming/stream_job.py` |
| 8 | MapReduce, Hadoop/HDFS, Spark | Toàn bộ tầng batch chạy trên Spark, dữ liệu trên HDFS (docker-compose) |
| 9 | Gom cụm (K-means) | `src/segmentation.py`: K-means phân nhóm hành vi phiên |
| 12 | Trực quan hoá | `results/figures/*.png` |

## Cấu trúc thư mục

```
src/
  common.py              cấu hình chung (đường dẫn local/HDFS, SparkSession, mốc chia dữ liệu)
  ingest.py              1. CSV -> Parquet phân vùng theo tháng
  eda.py                 2. phân tích khám phá bằng Spark SQL + biểu đồ
  features.py            3. đặc trưng theo prefix k, thống kê item/category, cắt bỏ click sau lượt mua
  train.py               4. LR / Random Forest / GBT cho từng k, chọn ngưỡng F1, lưu mô hình phục vụ
  plot_results.py        biểu đồ AUC/F1 theo k và độ quan trọng đặc trưng
  online_features.py     đặc trưng của MỘT phiên bằng pandas (dùng trong streaming)
  sketches.py            Bloom filter, Count-Min sketch, HyperLogLog (mergeable)
  sketch_benchmark.py    6. thí nghiệm sai số sketch theo bộ nhớ
  segmentation.py        7. PCA + K-means
  scalability.py         8. thời gian chạy theo số core và kích thước dữ liệu
streaming/
  producer.py            phát lại log thô vào Kafka theo đúng nhịp thời gian (có tua nhanh)
  stream_job.py          Spark Structured Streaming: dự đoán theo phiên + cửa sổ + sketch
  evaluate_stream.py     AUC, precision/recall của cảnh báo, độ trễ đầu-cuối
  kafka_local.sh         chạy Kafka 1 node (KRaft) khi không dùng Docker
tests/test_feature_parity.py   đặc trưng online (pandas) phải trùng đặc trưng batch (Spark)
scripts/                 download_data.sh, run_batch.sh, run_stream_demo.sh
docker-compose.yml       HDFS (namenode + datanode), Spark (master + 2 worker), Kafka, client
results/                 số liệu (json) và biểu đồ của lần chạy gần nhất
```

## Cách chạy

### Cách 1: cụm Docker (HDFS + Spark standalone + Kafka)

```bash
bash scripts/download_data.sh                 # tải YooChoose vào data/raw (cần py7zr: pip install py7zr)
docker compose up -d --build                  # Spark UI: http://localhost:8080, HDFS UI: http://localhost:9870
docker compose exec client bash scripts/run_batch.sh        # tầng batch, dữ liệu ghi lên hdfs://namenode:8020/yoochoose
docker compose exec client bash scripts/run_stream_demo.sh  # tầng tốc độ: phát lại 1 ngày và chấm điểm
```

Máy nên có từ 12 GB RAM cho Docker. Có thể chỉnh số core/RAM của worker trong `docker-compose.yml`.
Nếu datanode tự tắt với lỗi `Incompatible clusterIDs` (thường gặp sau khi khởi động lại riêng namenode),
chạy `docker compose down` rồi `docker compose up -d` để tạo lại HDFS sạch, sau đó chạy lại `run_batch.sh`.

### Cách 2: một máy, không Docker

Cần Java 17+ và Python 3.10+.

```bash
pip install -r requirements.txt
bash scripts/download_data.sh
bash scripts/run_batch.sh                     # Spark local[*], dữ liệu ở data/lake
KAFKA_HOME=/đường/dẫn/kafka_2.13-3.9.1 bash streaming/kafka_local.sh
bash scripts/run_stream_demo.sh
```

## Thiết kế thực nghiệm

- **Chia theo thời gian** để tránh rò rỉ: tháng 4–6 chỉ dùng tính thống kê item/category (batch view),
  tháng 7–8 để huấn luyện, tháng 9 để kiểm thử.
- **Không nhìn trước tương lai**: với phiên có mua, chỉ giữ click trước lượt mua đầu tiên; mẫu ở prefix k là
  các phiên có ít nhất k click trước khi mua; đặc trưng "độ hot của item" dùng số liệu ngày hôm trước.
- **Mất cân bằng lớp** (5,5% phiên có mua): undersample lớp âm về 3:1 khi huấn luyện, chọn ngưỡng tối ưu F1
  trên tập validation giữ nguyên phân phối, báo cáo AUC-PR thay vì accuracy.

## Kết quả chính

Xem đầy đủ trong `results/` (json + biểu đồ). Kết quả trên tập test (tháng 9):

| k | Tỉ lệ mua | LR AUC-ROC | RF AUC-ROC | GBT AUC-ROC | GBT AUC-PR | GBT lift @top 5% |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 5,3% | 0,629 | 0,642 | **0,672** | 0,095 | 2,42 |
| 2 | 6,2% | 0,645 | 0,667 | **0,702** | 0,127 | 2,73 |
| 3 | 8,7% | 0,655 | 0,665 | **0,699** | 0,172 | 2,70 |
| 5 | 13,1% | 0,660 | 0,671 | **0,699** | 0,247 | 2,51 |
| 10 | 21,8% | 0,655 | 0,681 | **0,697** | 0,357 | 2,00 |

- **Streaming** (k = 3, phát lại 4 giờ cao điểm ngày 01/09 nhanh gấp 60 lần, ~290 sự kiện/s): AUC-ROC 0,66,
  độ trễ đầu-cuối từ click thứ 3 tới khi micro-batch xử lý xong p50 4,4 s, p95 6,7 s. Tua 300 lần (~1.180 sự kiện/s)
  thì thời gian xử lý vượt chu kỳ trigger, p50 tăng lên 10,9 s trên máy 4 vCPU.
- **Sketch** (5,28 triệu click tháng 9): Count-Min 212 KB sai 0,5% với 100 item hot nhất; HyperLogLog 4 KB sai
  dưới 1% khi đếm 1,54 triệu phiên; Bloom filter 59 KB đạt đúng tỉ lệ sai dương 1% như thiết kế.
- **PCA + K-means**: 13/31 thành phần giữ 90% phương sai; 4 cụm hành vi có tỉ lệ mua từ 5,9% tới 13,7%.
- **Mở rộng**: trên toàn bộ dữ liệu, 4 core nhanh gấp 1,96 lần 1 core.

Báo cáo chi tiết: [`report/BAO_CAO.md`](report/BAO_CAO.md).

## Dữ liệu

YooChoose dataset, RecSys Challenge 2015, giấy phép CC BY-NC-ND 4.0: chỉ dùng cho học tập và nghiên cứu,
không đưa dữ liệu vào repo.
