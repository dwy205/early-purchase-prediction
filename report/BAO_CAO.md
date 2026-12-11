# BÁO CÁO BÀI TẬP LỚN – DỮ LIỆU LỚN (CO3137)

## Đề tài: Dự đoán sớm hành vi mua hàng từ dữ liệu clickstream (Early Purchase Prediction)

Tài liệu tham khảo định hướng: Luận văn Cao học – Diệp Thế Toàn.

---

## 1. Giới thiệu

### 1.1. Bài toán

Trên một website thương mại điện tử, mỗi lượt truy cập của khách là một **phiên (session)** gồm chuỗi
click xem sản phẩm. Chỉ khoảng **5,5%** phiên kết thúc bằng mua hàng. Nếu biết **sớm**, khi khách mới
click vài lần, rằng phiên này có khả năng mua cao, hệ thống có thể cá nhân hoá gợi ý, mở chat tư vấn
hoặc đưa ưu đãi đúng lúc; ngược lại có thể tránh làm phiền khách không có ý định mua.

**Phát biểu:** cho k click đầu tiên của một phiên (k = 1, 2, 3, 5, 10), dự đoán xác suất phiên đó sẽ có
lượt mua. Điểm khác với bài toán purchase prediction thông thường: mô hình **không được thấy toàn bộ
phiên**, và dự đoán phải được đưa ra **theo thời gian thực** khi click thứ k vừa xảy ra.

### 1.2. Vì sao là bài toán Big Data

| Đặc trưng | Thể hiện trong bài toán |
| --- | --- |
| Volume | 33 triệu click, 1,15 triệu lượt mua, 9,25 triệu phiên, 1,9 GB log thô trong 6 tháng của một cửa hàng |
| Velocity | Trung bình ~180 nghìn click/ngày, cao điểm vài chục click/giây; dự đoán phải xong trong vài giây |
| Variety | Log click, log mua (giá, số lượng), ngữ cảnh click (danh mục, thương hiệu, khuyến mãi) |
| Veracity | Phiên ẩn danh, 49% click thiếu danh mục, phiên bị cắt ở nửa đêm, nhãn rất mất cân bằng |

### 1.3. Mục tiêu và đóng góp

1. Xây dựng pipeline batch trên **Spark + HDFS**: ingest, EDA, đặc trưng, huấn luyện và đánh giá
   Logistic Regression, Random Forest, Gradient-Boosted Trees bằng **Spark MLlib**.
2. Xây dựng tầng **streaming** với **Kafka + Spark Structured Streaming**: lưu trạng thái theo phiên,
   dự đoán ngay khi phiên đạt k click, đẩy kết quả ra Kafka. Kết hợp hai tầng thành **kiến trúc Lambda**.
3. Tự cài đặt và đánh giá các cấu trúc dữ liệu xác suất cho dữ liệu dòng: **Bloom filter,
   Count-Min sketch, HyperLogLog**.
4. Phân tích bổ trợ bằng **PCA** và **K-means**; đo **khả năng mở rộng** theo số core và kích thước dữ liệu.

---

## 2. Cơ sở lý thuyết (tóm tắt, xem slide môn học để viết chi tiết)

- **HDFS & MapReduce / Spark** (Chương 8): lưu trữ phân tán theo block, tính toán theo mô hình
  DAG trong bộ nhớ của Spark; Spark SQL, DataFrame, MLlib.
- **Dữ liệu dòng** (Chương 5, 7): mô hình publish/subscribe của Kafka (topic, partition, key, offset);
  Structured Streaming với micro-batch, event-time, watermark, cửa sổ tumbling, trạng thái theo khoá.
- **Cấu trúc dữ liệu xác suất** (Chương 6):
  - Bloom filter: m bit, k hàm băm, xác suất sai dương ≈ (1 − e^(−kn/m))^k, không có sai âm.
  - Count-Min sketch: ma trận d × w; với w = ⌈e/ε⌉, d = ⌈ln(1/δ)⌉, sai số ≤ εN với xác suất ≥ 1 − δ.
  - HyperLogLog: 2^p thanh ghi lưu vị trí bit 1 đầu tiên lớn nhất, sai số chuẩn ≈ 1,04/√(2^p).
- **Giảm chiều** (Chương 3): PCA; **gom cụm** (Chương 9): K-means, silhouette.
- **Kiến trúc dữ liệu lớn** (Chương 13): Lambda (batch layer + speed layer + serving layer), so với Kappa.
- **Mô hình phân lớp**: Logistic Regression, Random Forest, Gradient-Boosted Trees; metric cho dữ liệu
  mất cân bằng: AUC-ROC, AUC-PR, Precision, Recall, F1, lift.

---

## 3. Dữ liệu và phân tích khám phá

### 3.1. Bộ dữ liệu YooChoose (RecSys Challenge 2015)

| File | Số dòng | Trường |
| --- | --- | --- |
| yoochoose-clicks.dat (1,49 GB) | 33.003.944 | session_id, timestamp, item_id, category |
| yoochoose-buys.dat (56 MB) | 1.150.753 | session_id, timestamp, item_id, price, quantity |

Thời gian: 01/04/2014 – 30/09/2014. Category: `S` = khuyến mãi, `0` = thiếu, 1–12 = danh mục, số dài = thương hiệu.

### 3.2. Kết quả EDA (Spark SQL, `src/eda.py`)

- 9.249.729 phiên, 509.696 phiên có mua (**5,51%**), 52.739 item. Trung bình 3,57 click/phiên, trung vị 2.
- Ngữ cảnh click: 49,5% thiếu danh mục, 32,6% khuyến mãi, 17,6% danh mục, 0,2% thương hiệu.
- **Phiên càng dài càng dễ mua**: 1 click: 1,8%; 3 click: 4,6%; 5 click: 8,1%; 10 click: 16,7%
  (hình `session_length_vs_buy_rate.png`).
- **Theo giờ**: tỉ lệ mua thấp nhất lúc 0–2 giờ (≈2,3%), cao nhất 15–18 giờ (≈6,3%) (hình `hourly.png`).
- **Thời điểm mua**: 7,2% phiên có mua chỉ có 1 click trước khi mua, 42,9% mua trong ≤ 3 click,
  62,1% trong ≤ 5 click (hình `clicks_before_first_buy.png`). Vì vậy dự đoán càng sớm thì càng
  "bắt" được nhiều khách trước khi họ mua, nhưng thông tin càng ít: đây là đánh đổi cốt lõi của đề tài.

---

## 4. Kiến trúc hệ thống

```
                         ┌────────────────────── TẦNG BATCH (Spark trên HDFS) ───────────────────────┐
 yoochoose-*.dat ──────► │ ingest → Parquet ─► EDA ─► đặc trưng prefix k ─► LR / RF / GBT (MLlib)     │
                         │                  item_stats, cat_stats,          mô hình GBT k=3           │
                         │                  daily_item_stats (batch view)   + ngưỡng tối ưu F1        │
                         └─────────────────────────────┬─────────────────────────┬───────────────────┘
                                                       │ stream-static join      │ load
 producer.py ──► Kafka `events` ──► Spark Structured Streaming ───────────────────┴──► Kafka `predictions`
                                     ├─ state theo phiên (applyInPandasWithState, watermark 30')   + Parquet
                                     ├─ cửa sổ 10' : click, mua, số phiên (HyperLogLog++)
                                     └─ foreachBatch: Count-Min sketch, HyperLogLog, Bloom filter
```

Triển khai bằng `docker-compose.yml`: HDFS (1 namenode, 1 datanode), Spark standalone (1 master,
2 worker × 2 core), Kafka 3.9 (KRaft, 4 partition/topic), 1 container client chạy spark-submit/producer.

**Vì sao chọn Lambda:** đặc trưng mạnh nhất (tỉ lệ chuyển đổi của item, độ hot ngày hôm trước) cần
tổng hợp trên toàn bộ lịch sử, phù hợp tính lại định kỳ ở tầng batch; còn trạng thái của từng phiên
đang diễn ra cần cập nhật theo từng click ở tầng tốc độ. Kappa (chỉ streaming) sẽ phải tính lại thống
kê lịch sử bằng cách phát lại toàn bộ log, tốn kém hơn cho bài toán này.

---

## 5. Phương pháp

### 5.1. Chống rò rỉ thông tin (data leakage)

1. **Chia theo thời gian**: tháng 4–6 chỉ để tính thống kê item/category; tháng 7–8 để huấn luyện;
   tháng 9 để kiểm thử.
2. **Cắt sau lượt mua**: với phiên có mua, bỏ mọi click từ thời điểm mua đầu tiên. Mẫu ở prefix k là
   các phiên có ít nhất k click trước khi mua.
3. **Độ hot của item** lấy theo số liệu **ngày hôm trước** (D−1), không dùng số của chính ngày D.

| k | Phiên train | Phiên test | Tỉ lệ mua (test) |
| --- | --- | --- | --- |
| 1 | 3.257.044 | 1.539.404 | 5,27% |
| 2 | 2.659.551 | 1.193.399 | 6,16% |
| 3 | 1.466.265 | 677.976 | 8,66% |
| 5 | 615.278 | 301.049 | 13,13% |
| 10 | 143.113 | 75.668 | 21,84% |

### 5.2. Đặc trưng (31 đặc trưng, `src/features.py`)

| Nhóm | Đặc trưng |
| --- | --- |
| Thời gian trong phiên | thời lượng, khoảng cách giữa 2 click (TB, max, độ lệch chuẩn, khoảng cuối) |
| Hành vi duyệt | số item, số danh mục khác nhau, tỉ lệ xem lại, số lần xem nhiều nhất của 1 item |
| Ngữ cảnh click | tỉ lệ click khuyến mãi / thiếu danh mục / danh mục / thương hiệu |
| Thời điểm | giờ bắt đầu, thứ trong tuần, cuối tuần |
| Thống kê item (lịch sử) | độ phổ biến, tỉ lệ "xem rồi mua item này", tỉ lệ "xem item này rồi mua bất kỳ", giá TB, tỉ lệ item chưa từng thấy |
| Thống kê danh mục | tỉ lệ chuyển đổi của danh mục |
| Xu hướng item (D−1) | số click, số lượt mua của item hôm trước, độ lệch so với trung bình lịch sử |

Thêm nhóm "xu hướng item" nâng AUC-ROC của GBT ở k = 3 từ 0,677 lên 0,699 và AUC-PR từ 0,155 lên 0,172.

### 5.3. Huấn luyện (`src/train.py`)

- Mất cân bằng: undersample lớp âm còn 3 : 1 trong tập huấn luyện; 10% tập train giữ nguyên phân phối
  làm validation để chọn ngưỡng tối ưu F1, rồi áp nguyên ngưỡng đó lên test.
- Mô hình: Logistic Regression (chuẩn hoá đặc trưng), Random Forest (100 cây, sâu 10),
  GBT (80 vòng, sâu 6). Tất cả là Spark ML Pipeline.

### 5.4. Tầng streaming (`streaming/stream_job.py`)

- `producer.py` đọc log thô và phát lại theo đúng nhịp thời gian (có hệ số tua nhanh) vào topic
  `events`, **key = session_id** nên mọi sự kiện của một phiên vào cùng partition và giữ thứ tự.
- Spark đọc Kafka, **stream-static join** với batch view (thống kê item, danh mục, xu hướng D−1).
- `applyInPandasWithState` giữ trạng thái từng phiên; watermark 30 phút theo event-time, phiên im lặng
  quá 30 phút bị xoá state. Khi phiên đạt k = 3 click mà chưa mua, tính đặc trưng bằng
  `online_features.py` rồi cho qua mô hình GBT đã huấn luyện; nếu phiên mua trước khi đủ k click thì
  không dự đoán nữa.
- `tests/test_feature_parity.py` xác nhận đặc trưng online trùng khớp 100% với đặc trưng batch trên
  1.500 phiên × 31 đặc trưng, nên mô hình offline dùng được nguyên vẹn khi chạy online.
- Song song: thống kê cửa sổ 10 phút (click, mua, số phiên bằng `approx_count_distinct`) và một
  `foreachBatch` dựng sketch cho từng partition rồi gộp ở driver.

---

## 6. Kết quả thực nghiệm

Máy chạy: 4 vCPU, 15 GB RAM, Spark 4.0.1 local[*] (các con số thời gian bên dưới đo trên máy này).

### 6.1. Dự đoán (tập test tháng 9)

| k | Mô hình | AUC-ROC | AUC-PR | Baseline AUC-PR | F1 | Lift @top 5% |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | LR | 0,629 | 0,082 | 0,053 | 0,143 | 2,04 |
| 1 | RF | 0,642 | 0,086 | 0,053 | 0,146 | 2,10 |
| 1 | **GBT** | **0,672** | **0,095** | 0,053 | **0,155** | **2,42** |
| 2 | LR | 0,645 | 0,100 | 0,062 | 0,167 | 2,05 |
| 2 | RF | 0,667 | 0,114 | 0,062 | 0,181 | 2,56 |
| 2 | **GBT** | **0,702** | **0,127** | 0,062 | **0,198** | **2,73** |
| 3 | LR | 0,655 | 0,144 | 0,087 | 0,222 | 2,18 |
| 3 | RF | 0,665 | 0,154 | 0,087 | 0,225 | 2,44 |
| 3 | **GBT** | **0,699** | **0,172** | 0,087 | **0,245** | **2,70** |
| 5 | LR | 0,660 | 0,213 | 0,131 | 0,299 | 2,11 |
| 5 | RF | 0,671 | 0,225 | 0,131 | 0,302 | 2,28 |
| 5 | **GBT** | **0,699** | **0,247** | 0,131 | **0,320** | **2,51** |
| 10 | LR | 0,655 | 0,317 | 0,218 | 0,412 | 1,72 |
| 10 | RF | 0,681 | 0,344 | 0,218 | 0,428 | 1,95 |
| 10 | **GBT** | **0,697** | **0,357** | 0,218 | **0,443** | **2,00** |

Hình: `metrics_by_k.png`, `feature_importance_k3.png`.

**Nhận xét:**
- GBT tốt nhất ở mọi k. AUC-PR luôn cao hơn baseline ngẫu nhiên 1,6–2 lần; 5% phiên được chấm điểm cao
  nhất có tỉ lệ mua gấp 2–2,7 lần trung bình.
- AUC-ROC gần như bão hoà từ k = 2 (~0,70): thêm click không làm mô hình phân biệt tốt hơn nhiều,
  vì tập phiên ở k lớn đã là các phiên "đã tương tác nhiều". AUC-PR và F1 tăng theo k chủ yếu do tỉ lệ
  mua tăng.
- Chọn **k = 3 cho hệ thống online**: 71% phiên có mua có từ 3 click trở lên trước khi mua (EDA),
  nên tại click thứ 3 phần lớn khách mua vẫn chưa mua, và mô hình đã đạt mức AUC gần tối đa.
- Đặc trưng quan trọng nhất của GBT (k = 3): số lượt mua hôm trước của item, thứ trong tuần, số click
  hôm trước của item, thời lượng phiên, giờ bắt đầu, tỉ lệ chuyển đổi của item.
- So sánh: đội thắng RecSys Challenge 2015 dùng **toàn bộ** phiên và hàng trăm đặc trưng; bài này chỉ
  dùng 1–10 click đầu nên AUC thấp hơn là hợp lý. Đây là giới hạn được nêu ở mục 7.

### 6.2. Cấu trúc dữ liệu xác suất (`src/sketch_benchmark.py`, 5,28 triệu click tháng 9)

Mỗi partition Spark dựng sketch riêng (`mapPartitions`), driver gộp lại, so với đáp án chính xác.

**Count-Min sketch** (tần suất click của 31.924 item, depth = 5):

| ε | Width | Bộ nhớ | Sai số TB | Sai số max | Cận lý thuyết εN | Sai số tương đối top-100 item |
| --- | --- | --- | --- | --- | --- | --- |
| 0,01 | 272 | 10,6 KB | 8.599 | 52.183 | 52.785 | 61,6% |
| 0,002 | 1.360 | 53 KB | 782 | 10.806 | 10.557 | 5,8% |
| 0,0005 | 5.437 | 212 KB | 67 | 1.981 | 2.639 | 0,5% |
| 0,0001 | 27.183 | 1,04 MB | 0,9 | 172 | 528 | 0,01% |

Với 212 KB, sketch xếp hạng đúng các item hot (sai 0,5%); dùng ε này trong streaming.

**HyperLogLog** (số phiên phân biệt, đáp án 1.539.462):

| p | Thanh ghi | Bộ nhớ | Ước lượng | Sai số | Sai số chuẩn lý thuyết |
| --- | --- | --- | --- | --- | --- |
| 6 | 64 | 64 B | 1.526.112 | −0,9% | 13,0% |
| 8 | 256 | 256 B | 1.555.531 | +1,0% | 6,5% |
| 10 | 1.024 | 1 KB | 1.558.843 | +1,3% | 3,3% |
| 12 | 4.096 | 4 KB | 1.526.349 | −0,9% | 1,6% |
| 14 | 16.384 | 16 KB | 1.523.781 | −1,0% | 0,8% |

`approx_count_distinct` của Spark (HLL++, rsd = 0,01): 1.564.400 (+1,6%). Đếm chính xác cần lưu
1,5 triệu id (~12 MB); HLL dùng 4 KB với sai số dưới 1%.

**Bloom filter** (item tháng 9 đã từng xuất hiện trước đó chưa? 50.046 item lịch sử, 2.693 item mới):

| FP mục tiêu | Bit | Hàm băm | Bộ nhớ | FP thực tế |
| --- | --- | --- | --- | --- |
| 10% | 239.847 | 3 | 29 KB | 11,3% |
| 1% | 479.694 | 7 | 59 KB | 0,97% |
| 0,1% | 719.541 | 10 | 88 KB | 0,11% |

Tập chính xác cần ~391 KB; Bloom filter 1% chỉ cần 59 KB, tỉ lệ sai dương đo được khớp lý thuyết.

### 6.3. PCA và K-means (`src/segmentation.py`, 1,47 triệu phiên train, k = 3)

- 13/31 thành phần giữ 90% phương sai; PC1 (24%) là trục "độ hot / khuyến mãi của item đang xem",
  PC2 (14%) là trục "nhịp thời gian trong phiên" (hình `pca_variance.png`).
- Silhouette cao nhất ở 2 cụm (0,32) rồi giảm; chọn 4 cụm (0,22) để diễn giải hành vi (hình `pca_kmeans.png`):

| Cụm | Tỉ trọng | Tỉ lệ mua | Đặc điểm |
| --- | --- | --- | --- |
| 0 | 12,7% | **13,7%** | Item có tỉ lệ chuyển đổi cao nhất (7,1%), khuyến mãi vừa phải |
| 3 | 27,8% | 9,8% | Gần như toàn click khuyến mãi (97%), item rất hot hôm trước |
| 2 | 31,1% | 7,4% | Chủ yếu khuyến mãi (87%), ít xem lại |
| 1 | 28,4% | 5,9% | Ít khuyến mãi (16%), item ít hot, xem lại nhiều nhất |

Tỉ lệ mua giữa các cụm chênh nhau 2,3 lần, xác nhận các nhóm đặc trưng item và ngữ cảnh khuyến mãi
mang tín hiệu mua hàng.

### 6.4. Khả năng mở rộng (`src/scalability.py`)

Công việc: đọc click đã làm giàu → lấy mẫu theo phiên → tính đặc trưng k = 3 → huấn luyện GBT 20 cây.

| Dữ liệu | Số phiên train | 1 core | 2 core | 4 core | Speedup 4 core |
| --- | --- | --- | --- | --- | --- |
| 25% | 366.845 | 69 s | 52 s | 55 s | 1,26× |
| 50% | 734.141 | 106 s | 79 s | 72 s | 1,47× |
| 100% | 1.466.265 | 212 s | 131 s | 108 s | 1,96× |

- Với 100% dữ liệu, 2 core nhanh gấp 1,62 lần và 4 core nhanh gấp 1,96 lần 1 core; dữ liệu càng lớn
  thì lợi ích song song càng rõ, vì chi phí cố định (khởi động JVM, lập lịch task) bị chia nhỏ.
- Từ 2 lên 4 core lợi ích giảm: máy thử nghiệm có 4 vCPU (siêu phân luồng), phần huấn luyện GBT có các
  bước tuần tự giữa các vòng boosting, và shuffle tốn I/O. Thời gian tăng gần tuyến tính theo kích thước
  dữ liệu (25% → 100%: ×3,1 ở 1 core).

Hình: `scalability.png`.

### 6.5. Tầng streaming (`streaming/`, Kafka 4 partition, Spark local[*] 4 vCPU, trigger 5 giây)

Hai kịch bản phát lại dữ liệu ngày 01/09/2014 (chưa từng dùng để huấn luyện):

| Kịch bản | Tốc độ phát | Sự kiện | Phiên được chấm | AUC-ROC | AUC-PR | Precision cảnh báo | Recall cảnh báo | Độ trễ p50 / p95 / p99 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Giờ cao điểm 12h–16h, tua 60 lần | ~290 sự kiện/s | 68.854 | 8,688 | 0,660 | 0,170 | 0,191 | 0,274 | 4,4 / 6,7 / 7,1 s |
| Cả ngày, tua 300 lần | ~1.180 sự kiện/s | 340.218 | 43,003 | 0,685 | 0,173 | 0,197 | 0,262 | 10,9 / 19,4 / 22,2 s |

Độ trễ đầu-cuối = thời điểm micro-batch chứa dự đoán xử lý xong (hàm trạng thái + GBT) − thời điểm Kafka nhận click thứ 3,
gồm cả thời gian chờ trigger (0–5 s) lẫn thời gian xử lý. Thời gian xử lý micro-batch (trung vị / max): 2,3 / 4,0 s ở 60×, 5,7 / 12,3 s ở 300×.

- **Chất lượng online khớp offline**: AUC-ROC 0,66–0,68, AUC-PR ~0,17 tương đương kết quả batch ở k = 3
  (0,70 / 0,17). Kịch bản giờ cao điểm thấp hơn một chút vì các phiên bắt đầu trước 12h bị thiếu click đầu.
- Cảnh báo (p ≥ ngưỡng 0,35): cứ 5 cảnh báo có 1 phiên mua thật (gấp ~2 lần tỉ lệ nền 9,5%), bắt được 26–27% số phiên mua.
- **Độ trễ**: ở 290 sự kiện/s (gấp 60 lần lưu lượng thật của khung giờ cao điểm, ~4,8 sự kiện/s), micro-batch
  xử lý xong trong 2,3 s (trung vị), nhỏ hơn chu kỳ trigger 5 s nên hệ thống theo kịp; 95% dự đoán có trong 6,7 s.
  Ở 1.180 sự kiện/s thời gian xử lý (trung vị 5,7 s) vượt chu kỳ trigger, dữ liệu dồn sang micro-batch sau, độ trễ
  p50 tăng lên 10,9 s: truy vấn có trạng thái trên 4 vCPU dùng chung với Kafka và producer đã chạm ngưỡng
  thông lượng, khoảng 1.200–1.400 sự kiện/s.
- **Cách đo**: giờ hoàn tất lấy sau khi micro-batch đã tính xong (`cache()` + `count()`), không dùng
  `current_timestamp()` vì Spark chốt giá trị này lúc lập kế hoạch truy vấn, trước khi xử lý.
- Điểm nghẽn là hàm trạng thái viết bằng Python (chuyển Arrow ↔ pandas cho từng phiên). Đã tối ưu bằng cách
  lưu state dạng list và tính đặc trưng bằng numpy thuần (nhanh gấp ~3 lần bản pandas ban đầu). Hướng mở rộng:
  thêm worker (state được phân vùng theo session_id nên mở rộng ngang được), tăng partition Kafka, hoặc viết
  hàm trạng thái bằng Scala / `transformWithState`.
- Sketch trong stream: sau cả ngày (326.860 click), HyperLogLog ước lượng 94.908 phiên, Count-Min sketch chỉ ra
  10 item hot nhất, Bloom filter đếm item mới mỗi micro-batch; tổng bộ nhớ sketch 333 KB bất kể lưu lượng.


### 6.6. Chạy trên cụm Docker (HDFS + Spark standalone + Kafka)

Toàn bộ pipeline được chạy lại trên cụm `docker-compose.yml` (1 namenode, 1 datanode, Spark 1 master +
2 worker × 2 core, Kafka 1 broker), dữ liệu đọc/ghi trên `hdfs://namenode:8020/yoochoose`:

| Bước | Kết quả trên cụm |
| --- | --- |
| Ingest 33 triệu click lên HDFS | 50 s (Parquet 1,2 GB trên HDFS) |
| Đặc trưng k = 3 (gồm thống kê item, làm giàu click) | 226 s |
| Huấn luyện GBT k = 3 | 119 s, AUC-ROC 0,700, AUC-PR 0,173 (xấp xỉ kết quả chạy local) |
| Streaming 2 giờ cao điểm, tua 60 lần | 4.569 phiên được chấm, AUC-ROC 0,65, AUC-PR 0,15 |

Cả cụm chạy trên cùng một máy 4 vCPU nên mục đích là chứng minh hệ thống chạy phân tán đúng trên HDFS
và Spark cluster, không phải đo hiệu năng; độ trễ được báo cáo ở phần streaming chạy local.

---

## 7. Kết luận và hướng phát triển

**Đã làm được:** pipeline Big Data đầy đủ theo kiến trúc Lambda trên dữ liệu thật 33 triệu sự kiện;
mô hình GBT dự đoán sớm từ 3 click đầu với lift 2,7 lần ở top 5%; tầng streaming chấm điểm từng phiên
qua Kafka với đặc trưng online đã kiểm chứng trùng khớp batch; ba cấu trúc dữ liệu xác suất được tự cài
đặt và đo đạc đúng như lý thuyết.

**Hạn chế:**
- Chỉ dùng k click đầu nên AUC (~0,70) thấp hơn các lời giải dùng toàn bộ phiên.
- Phiên bị cắt ở ranh giới ngày khi phát lại; producer phát lại từ file thay vì website thật.
- Cụm Docker chỉ mô phỏng nhiều node trên một máy.

**Hướng phát triển:**
- Mô hình chuỗi (GRU/LSTM, Transformer) trên chuỗi item embedding; đặc trưng đồ thị item–item
  (PageRank, Chương 10) hoặc độ tương đồng MinHash/LSH giữa các phiên (Chương 2).
- Cập nhật batch view theo ngày (Airflow) và theo dõi drift của mô hình.
- So sánh với kiến trúc Kappa / Delta Lake.

## Tài liệu tham khảo

1. Diệp Thế Toàn, Luận văn Cao học (tài liệu định hướng đề tài).
2. D. Ben-Shimon, A. Tsikinovsky, M. Friedmann, B. Shapira, L. Rokach, J. Hoerle. RecSys Challenge 2015 and the YOOCHOOSE Dataset. RecSys 2015.
3. B. Requena, G. Cassani, J. Tagliabue, C. Greco, L. Lacasa. Shopper intent prediction from clickstream e-commerce data with minimal browsing information. Scientific Reports 10, 2020.
4. Esmeli, Bader-El-Den, Abdullahi. Towards early purchase intention prediction in online session based retailing systems. Electronic Markets, 2021.
5. J. Leskovec, A. Rajaraman, J. Ullman. Mining of Massive Datasets.
6. Tài liệu Apache Hadoop, Apache Spark, Apache Kafka.
