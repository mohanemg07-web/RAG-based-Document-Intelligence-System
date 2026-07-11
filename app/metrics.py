"""Rolling request metrics computed from real timings (no fabricated numbers)."""
from __future__ import annotations

import threading
from collections import deque
from typing import Deque, Dict


class Metrics:
    def __init__(self, window: int = 1000):
        self._lat: Deque[float] = deque(maxlen=window)
        self._lock = threading.Lock()
        self.total_requests = 0

    def record(self, latency_ms: float) -> None:
        with self._lock:
            self._lat.append(latency_ms)
            self.total_requests += 1

    @staticmethod
    def _percentile(sorted_vals, pct: float) -> float:
        if not sorted_vals:
            return 0.0
        k = (len(sorted_vals) - 1) * pct
        lo = int(k)
        hi = min(lo + 1, len(sorted_vals) - 1)
        return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)

    def snapshot(self) -> Dict:
        with self._lock:
            vals = sorted(self._lat)
        n = len(vals)
        return {
            "total_requests": self.total_requests,
            "window_size": n,
            "mean_latency_ms": round(sum(vals) / n, 2) if n else 0.0,
            "p50_latency_ms": round(self._percentile(vals, 0.50), 2),
            "p95_latency_ms": round(self._percentile(vals, 0.95), 2),
            "p99_latency_ms": round(self._percentile(vals, 0.99), 2),
        }
