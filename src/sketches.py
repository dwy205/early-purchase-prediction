"""Cấu trúc dữ liệu xác suất cho dữ liệu dòng (Chương 6 - MMDS):
Bloom filter, Count-Min sketch, HyperLogLog.

Cả ba đều "mergeable": mỗi partition Spark dựng một sketch nhỏ, driver chỉ việc gộp
(OR bit / cộng ma trận / max thanh ghi), nên chi phí truyền qua mạng không phụ thuộc
vào số sự kiện. Đây là cách chúng được dùng trong streaming/stream_job.py.
"""
import hashlib
import math

import numpy as np

_MASK64 = (1 << 64) - 1


def _h128(x) -> tuple[int, int]:
    d = hashlib.blake2b(str(x).encode(), digest_size=16).digest()
    return int.from_bytes(d[:8], "little"), int.from_bytes(d[8:], "little")


class BloomFilter:
    """Kiểm tra "đã thấy phần tử này chưa" với bộ nhớ m bit, sai dương ~ (1 - e^{-kn/m})^k, không có sai âm."""

    def __init__(self, n_bits: int, n_hashes: int):
        self.m, self.k = n_bits, n_hashes
        self.bits = np.zeros(n_bits, dtype=bool)

    @classmethod
    def for_capacity(cls, n: int, fp_rate: float):
        m = int(math.ceil(-n * math.log(fp_rate) / math.log(2) ** 2))
        k = max(1, round(m / n * math.log(2)))
        return cls(m, k)

    def _idx(self, x):
        h1, h2 = _h128(x)  # double hashing: g_i(x) = h1 + i*h2
        return [((h1 + i * h2) & _MASK64) % self.m for i in range(self.k)]

    def add(self, x):
        self.bits[self._idx(x)] = True

    def __contains__(self, x):
        return bool(self.bits[self._idx(x)].all())

    def merge(self, other):
        self.bits |= other.bits
        return self

    def memory_bytes(self):
        return self.m // 8


class CountMinSketch:
    """Ước lượng tần suất: sai số <= eps * N với xác suất >= 1 - delta (width = e/eps, depth = ln(1/delta))."""

    def __init__(self, width: int, depth: int):
        self.w, self.d = width, depth
        self.table = np.zeros((depth, width), dtype=np.int64)
        self.total = 0

    @classmethod
    def for_error(cls, eps: float, delta: float):
        return cls(int(math.ceil(math.e / eps)), int(math.ceil(math.log(1 / delta))))

    def _idx(self, x):
        h1, h2 = _h128(x)
        return [((h1 + i * h2) & _MASK64) % self.w for i in range(self.d)]

    def add(self, x, count: int = 1):
        self.table[np.arange(self.d), self._idx(x)] += count
        self.total += count

    def estimate(self, x) -> int:
        return int(self.table[np.arange(self.d), self._idx(x)].min())

    def merge(self, other):
        self.table += other.table
        self.total += other.total
        return self

    def memory_bytes(self):
        return self.table.nbytes


class HyperLogLog:
    """Đếm số phần tử phân biệt với 2^p thanh ghi; sai số chuẩn ~ 1.04 / sqrt(2^p)."""

    def __init__(self, p: int = 12):
        self.p, self.m = p, 1 << p
        self.reg = np.zeros(self.m, dtype=np.uint8)
        self.alpha = 0.7213 / (1 + 1.079 / self.m)

    def add(self, x):
        h, _ = _h128(x)
        j = h >> (64 - self.p)                       # p bit đầu chọn thanh ghi
        w = (h << self.p) & _MASK64                  # phần còn lại
        rank = (64 - self.p) + 1 if w == 0 else (64 - w.bit_length()) + 1
        if rank > self.reg[j]:
            self.reg[j] = rank

    def count(self) -> float:
        est = self.alpha * self.m ** 2 / np.sum(2.0 ** -self.reg.astype(float))
        zeros = int((self.reg == 0).sum())
        if est <= 2.5 * self.m and zeros:            # hiệu chỉnh cho tập nhỏ (linear counting)
            est = self.m * math.log(self.m / zeros)
        return float(est)

    def merge(self, other):
        np.maximum(self.reg, other.reg, out=self.reg)
        return self

    def memory_bytes(self):
        return self.reg.nbytes
