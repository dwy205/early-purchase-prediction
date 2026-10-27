#!/usr/bin/env bash
# Tải bộ dữ liệu YooChoose (RecSys Challenge 2015, ~287 MB nén, ~1,9 GB sau giải nén) vào data/raw.
# Giấy phép CC BY-NC-ND 4.0: chỉ dùng cho học tập/nghiên cứu, không phân phối lại.
set -euo pipefail
mkdir -p data/raw
cd data/raw
[ -f yoochoose-data.7z ] || curl -L -o yoochoose-data.7z https://s3-eu-west-1.amazonaws.com/yc-rdata/yoochoose-data.7z
python3 -c "import py7zr; py7zr.SevenZipFile('yoochoose-data.7z').extractall('.')"
wc -l yoochoose-clicks.dat yoochoose-buys.dat
