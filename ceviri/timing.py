"""Hata ayıklama modu için adım sürelerini toplayan yardımcılar."""

from __future__ import annotations

import threading
import time
from collections import defaultdict


def now_ms() -> float:
    return time.perf_counter() * 1000.0


class Stats:
    """Adım adı -> süre (ms) ölçümlerini biriktirir, periyodik özet verir."""

    def __init__(self):
        self._lock = threading.Lock()
        self._values: dict[str, list[float]] = defaultdict(list)
        self._counters: dict[str, int] = defaultdict(int)

    def record(self, name: str, ms: float) -> None:
        with self._lock:
            self._values[name].append(ms)

    def count(self, name: str, n: int = 1) -> None:
        with self._lock:
            self._counters[name] += n

    def snapshot_and_reset(self) -> tuple[dict[str, tuple[float, float, int]], dict[str, int]]:
        """{ad: (ortalama, en_yüksek, adet)}, {sayaç: değer} döner ve sıfırlar."""
        with self._lock:
            values, counters = self._values, self._counters
            self._values, self._counters = defaultdict(list), defaultdict(int)
        summary = {k: (sum(v) / len(v), max(v), len(v)) for k, v in values.items() if v}
        return summary, dict(counters)


def format_summary(summary: dict[str, tuple[float, float, int]], counters: dict[str, int], seconds: float) -> str:
    parts = [f"{name}: ort {avg:.1f} ms / en çok {mx:.1f} ms (x{n})" for name, (avg, mx, n) in summary.items()]
    parts += [f"{name}: {v} ({v / seconds:.1f}/sn)" for name, v in counters.items()]
    return " | ".join(parts) if parts else "(ölçüm yok)"


class DebugReporter(threading.Thread):
    """Her `interval` saniyede bir Stats özetini konsola yazar."""

    def __init__(self, stats: Stats, interval: float = 2.0):
        super().__init__(name="debug-reporter", daemon=True)
        self.stats = stats
        self.interval = interval
        self._stop_event = threading.Event()

    def run(self) -> None:
        last = time.perf_counter()
        while not self._stop_event.wait(self.interval):
            t = time.perf_counter()
            summary, counters = self.stats.snapshot_and_reset()
            print(f"[DEBUG {self.interval:.0f} sn] " + format_summary(summary, counters, t - last), flush=True)
            last = t

    def stop(self) -> None:
        self._stop_event.set()
