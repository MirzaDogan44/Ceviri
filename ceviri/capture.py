"""Ekran yakalama (dxcam), değişiklik algılama ve yakalama iş parçacığı."""

from __future__ import annotations

import itertools
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional, Protocol

import cv2
import numpy as np

from .timing import Stats, now_ms

Region = tuple[int, int, int, int]


# --------------------------------------------------------------------------
# Kaynaklar
# --------------------------------------------------------------------------
class FrameSource(Protocol):
    width: int
    height: int

    def grab(self, region: Optional[Region] = None) -> Optional[np.ndarray]:
        """BGR kare döner; ekranda bir şey değişmediyse None dönebilir."""

    def close(self) -> None: ...


class DxcamSource:
    """Windows Desktop Duplication API'si üzerinden yakalama (dxcam)."""

    def __init__(self, monitor: int = 0):
        import dxcam  # Sadece Windows'ta kurulu olur

        self._cam = dxcam.create(output_idx=monitor, output_color="BGR")
        if self._cam is None:
            raise RuntimeError(f"dxcam {monitor} numaralı monitörü açamadı")
        self.width = self._cam.width
        self.height = self._cam.height

    def grab(self, region: Optional[Region] = None) -> Optional[np.ndarray]:
        return self._cam.grab(region=region)

    def close(self) -> None:
        release = getattr(self._cam, "release", None)
        if release:
            release()
        self._cam = None


def full_screenshot(source: FrameSource, timeout: float = 1.0) -> np.ndarray:
    """Tam ekran görüntüsü alır. dxcam ekran değişmediyse None verebildiği için tekrar dener."""
    deadline = time.perf_counter() + timeout
    while True:
        frame = source.grab()
        if frame is not None:
            return frame
        if time.perf_counter() > deadline:
            # Ekran hiç güncellenmediyse siyah görüntüyle devam et
            return np.zeros((source.height, source.width, 3), dtype=np.uint8)
        time.sleep(0.02)


# --------------------------------------------------------------------------
# Değişiklik algılama
# --------------------------------------------------------------------------
@dataclass
class DetectResult:
    changed: bool
    has_text: bool
    diff_ratio: float
    text_ratio: float


class ChangeDetector:
    """Altyazının değişip değişmediğine karar verir.

    Ham piksel farkına bakmak yerine "parlak piksel maskesi"ni karşılaştırır.
    Böylece altyazının arkasında oynayan oyun görüntüsü (çoğunlukla daha koyu)
    her karede OCR tetiklemez. Karşılaştırma, son *bildirilen* maskeyle yapılır;
    bu sayede yavaş beliren (fade-in) altyazılar da sonunda yakalanır.
    """

    def __init__(self, text_threshold: int = 180, change_ratio: float = 0.004,
                 min_text_ratio: float = 0.002, downscale: int = 2):
        self.text_threshold = text_threshold
        self.change_ratio = change_ratio
        self.min_text_ratio = min_text_ratio
        self.downscale = max(1, int(downscale))
        self.reset()

    def reset(self) -> None:
        self._ref_mask: Optional[np.ndarray] = None
        self._ref_has_text = False

    def process(self, gray: np.ndarray) -> DetectResult:
        small = gray[:: self.downscale, :: self.downscale]
        mask = small > self.text_threshold
        text_ratio = float(np.count_nonzero(mask)) / mask.size
        has_text = text_ratio >= self.min_text_ratio

        if self._ref_mask is None or self._ref_mask.shape != mask.shape:
            diff_ratio = 1.0
            changed = True
        else:
            diff_ratio = float(np.count_nonzero(mask ^ self._ref_mask)) / mask.size
            if has_text != self._ref_has_text:
                changed = True  # altyazı belirdi ya da kayboldu
            else:
                changed = has_text and diff_ratio > self.change_ratio

        if changed:
            self._ref_mask = mask
            self._ref_has_text = has_text
        return DetectResult(changed, has_text, diff_ratio, text_ratio)


# --------------------------------------------------------------------------
# Aşamalar arası "sadece en yenisi" kutusu
# --------------------------------------------------------------------------
class LatestBox:
    """Tek elemanlı posta kutusu: yeni eleman eskisinin üstüne yazar.

    Bir sonraki aşama yavaş kalırsa eski kareler beklemez, atlanır; böylece
    gecikme birikmez.
    """

    def __init__(self):
        self._cond = threading.Condition()
        self._item = None
        self._has = False
        self.dropped = 0

    def put(self, item) -> None:
        with self._cond:
            if self._has:
                self.dropped += 1
            self._item, self._has = item, True
            self._cond.notify()

    def get(self, timeout: Optional[float] = None):
        """Eleman gelene kadar bekler; zaman aşımında None döner."""
        with self._cond:
            if not self._has and not self._cond.wait_for(lambda: self._has, timeout):
                return None
            item, self._item, self._has = self._item, None, False
            return item


# --------------------------------------------------------------------------
# Yakalama iş parçacığı
# --------------------------------------------------------------------------
@dataclass
class FramePacket:
    seq: int
    gray: np.ndarray        # gri tonlu altyazı alanı
    has_text: bool
    t_capture: float        # yakalama anı (ms, perf_counter)
    diff_ratio: float


class CaptureWorker(threading.Thread):
    """Seçili alanı sabit hızda yakalar; değişen kareleri `on_change`'e verir."""

    def __init__(self, source: FrameSource, region: Region, fps: float,
                 detector: ChangeDetector, on_change: Callable[[FramePacket], None],
                 stats: Optional[Stats] = None):
        super().__init__(name="yakalama", daemon=True)
        self.source = source
        self.detector = detector
        self.on_change = on_change
        self.stats = stats or Stats()
        self.interval = 1.0 / max(1.0, float(fps))
        self._region = region
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._active = threading.Event()
        self._active.set()
        self._seq = itertools.count(1)
        self.error: Optional[BaseException] = None

    # --- dışarıdan kontrol ---
    def set_region(self, region: Region) -> None:
        with self._lock:
            self._region = region
            self.detector.reset()

    def pause(self) -> None:
        self._active.clear()

    def resume(self) -> None:
        with self._lock:
            self.detector.reset()
        self._active.set()

    @property
    def paused(self) -> bool:
        return not self._active.is_set()

    def stop(self) -> None:
        self._stop_event.set()
        self._active.set()

    # --- döngü ---
    def run(self) -> None:
        try:
            self._loop()
        except BaseException as e:  # hata ana iş parçacığında raporlanır
            self.error = e
            raise

    def _loop(self) -> None:
        next_tick = time.perf_counter()
        while not self._stop_event.is_set():
            if not self._active.is_set():
                self._active.wait()
                next_tick = time.perf_counter()
                continue

            with self._lock:
                region = self._region
                t0 = now_ms()
                frame = self.source.grab(region)
                t1 = now_ms()
                self.stats.record("yakalama", t1 - t0)
                self.stats.count("kare")

                if frame is None:
                    # dxcam: masaüstünde hiçbir şey değişmedi -> OCR gereksiz
                    self.stats.count("ekran_ayni")
                    packet = None
                else:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
                    res = self.detector.process(gray)
                    self.stats.record("fark", now_ms() - t1)
                    packet = None
                    if res.changed:
                        self.stats.count("degisti")
                        packet = FramePacket(next(self._seq), gray, res.has_text, t0, res.diff_ratio)

            if packet is not None:
                self.on_change(packet)

            # Sabit tempoda bekle (geride kaldıysak telafi etmeye çalışma)
            next_tick += self.interval
            delay = next_tick - time.perf_counter()
            if delay > 0:
                self._stop_event.wait(delay)
            else:
                next_tick = time.perf_counter()
