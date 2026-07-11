"""Query cache.

Render's free tier is a single 512 MB instance with no managed Redis, so the
default is an in-process LRU. The `CacheBackend` interface is Redis-compatible in
shape (get/set), so swapping in a Redis client on a paid tier is a drop-in change
without touching call sites — documented as a deliberate free-tier constraint.
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any, Optional


class CacheBackend:
    def get(self, key: str) -> Optional[Any]: ...
    def set(self, key: str, value: Any) -> None: ...


class LRUCache(CacheBackend):
    def __init__(self, max_size: int = 256):
        self.max_size = max_size
        self._store: "OrderedDict[str, Any]" = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
                self.hits += 1
                return self._store[key]
            self.misses += 1
            return None

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._store[key] = value
            self._store.move_to_end(key)
            while len(self._store) > self.max_size:
                self._store.popitem(last=False)

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return (self.hits / total) if total else 0.0

    def stats(self) -> dict:
        return {
            "size": len(self._store),
            "max_size": self.max_size,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hit_rate, 4),
        }
