"""OCR: siyah-beyaz ön işleme, satırlara bölme, tanıma ve OCR iş parçacığı.

Altyazı alanı zaten belli olduğu için metin *algılama* modeli (CRAFT vb.)
çalıştırılmaz. Satırlar, siyah-beyaz görüntünün yatay izdüşümüyle (her satırdaki
yazı pikseli sayısı) birkaç mikrosaniyede bulunur; yalnızca *tanıma* modeli
ekran kartında çalışır.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from typing import Callable, Optional, Protocol

import cv2
import numpy as np

from .capture import FramePacket, LatestBox
from .timing import Stats, now_ms

Box = tuple[int, int, int, int]  # x0, y0, x1, y1


# --------------------------------------------------------------------------
# Ön işleme
# --------------------------------------------------------------------------
def binarize(gray: np.ndarray, threshold: int) -> np.ndarray:
    """Parlak pikseller (yazı) 255, geri kalan 0."""
    _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    return mask


def to_ocr_image(mask: np.ndarray) -> np.ndarray:
    """OCR girdisi: beyaz zemin üstünde siyah yazı."""
    return cv2.bitwise_not(mask)


def find_lines(mask: np.ndarray, min_height: int = 6, max_gap: int = 2, pad: int = 4,
               min_row_pixels: Optional[int] = None) -> list[Box]:
    """Yazı maskesinde metin satırlarını bulur (yukarıdan aşağıya)."""
    h, w = mask.shape
    if min_row_pixels is None:
        min_row_pixels = max(2, w // 500)
    rows = np.count_nonzero(mask, axis=1) >= min_row_pixels

    bands: list[list[int]] = []
    y = 0
    while y < h:
        if rows[y]:
            start = y
            while y < h and rows[y]:
                y += 1
            if bands and start - bands[-1][1] <= max_gap:
                bands[-1][1] = y  # küçük boşlukları birleştir (ör. i/j noktaları)
            else:
                bands.append([start, y])
        else:
            y += 1

    boxes: list[Box] = []
    for y0, y1 in bands:
        if y1 - y0 < min_height:
            continue  # gürültü
        cols = np.flatnonzero(np.count_nonzero(mask[y0:y1], axis=0))
        if cols.size == 0:
            continue
        x0, x1 = int(cols[0]), int(cols[-1]) + 1
        boxes.append((max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)))
    return boxes


_SPACES = re.compile(r"\s+")


def clean_text(lines: list[str]) -> str:
    """Satırları tek cümlede birleştirir ve sık OCR hatalarını düzeltir."""
    out = ""
    for line in lines:
        line = _SPACES.sub(" ", line.replace("|", "I")).strip()
        if not line:
            continue
        if out.endswith("-") and not out.endswith(" -") and line[:1].islower():
            out = out[:-1] + line  # satır sonunda bölünmüş kelime
        else:
            out = f"{out} {line}" if out else line
    if out.endswith(":"):
        out = out[:-1] + "."  # EasyOCR sondaki noktayı sık sık ":" okuyor
    return out


# --------------------------------------------------------------------------
# OCR motorları
# --------------------------------------------------------------------------
class OcrEngine(Protocol):
    name: str
    device: str

    def recognize(self, image: np.ndarray, boxes: list[Box]) -> list[tuple[str, float]]:
        """Her kutu için (metin, güven) döner, yukarıdan aşağıya sıralı."""


class EasyOcrEngine:
    """EasyOCR — sadece tanıma modeli (detector=False)."""

    name = "easyocr"

    def __init__(self, gpu: bool = True, model_dir: Optional[str] = None):
        import easyocr
        import torch

        self.reader = easyocr.Reader(["en"], gpu=gpu, detector=False, recognizer=True,
                                     verbose=False, model_storage_directory=model_dir)
        self.device = str(self.reader.device)
        if self.device.startswith("cuda"):
            self.device += f" ({torch.cuda.get_device_name(0)})"

    def recognize(self, image: np.ndarray, boxes: list[Box]) -> list[tuple[str, float]]:
        if not boxes:
            return []
        hl = [[x0, x1, y0, y1] for x0, y0, x1, y1 in boxes]
        res = self.reader.recognize(
            image, horizontal_list=hl, free_list=[], detail=1, paragraph=False,
            batch_size=len(hl),
            contrast_ths=0.0,  # düşük güvende kontrastı değiştirip 2. kez okumasın (gecikme)
        )
        res.sort(key=lambda r: min(p[1] for p in r[0]))
        return [(text, float(conf)) for _, text, conf in res]


def create_engine(name: str, gpu: bool = True, model_dir: Optional[str] = None) -> OcrEngine:
    if name == "easyocr":
        return EasyOcrEngine(gpu=gpu, model_dir=model_dir)
    raise ValueError(f"Bilinmeyen OCR motoru: {name!r} (desteklenen: easyocr)")


# --------------------------------------------------------------------------
# Tek görüntüyü baştan sona okuma
# --------------------------------------------------------------------------
@dataclass
class OcrOutput:
    text: str
    lines: list[tuple[str, float]] = field(default_factory=list)  # (metin, güven), filtre öncesi
    prep_ms: float = 0.0
    rec_ms: float = 0.0


def read_text(engine: OcrEngine, gray: np.ndarray, threshold: int, min_confidence: float) -> OcrOutput:
    t0 = now_ms()
    mask = binarize(gray, threshold)
    boxes = find_lines(mask)
    image = to_ocr_image(mask)
    t1 = now_ms()
    lines = engine.recognize(image, boxes)
    t2 = now_ms()
    text = clean_text([t for t, conf in lines if conf >= min_confidence])
    return OcrOutput(text, lines, t1 - t0, t2 - t1)


# --------------------------------------------------------------------------
# OCR iş parçacığı
# --------------------------------------------------------------------------
@dataclass
class OcrResult:
    seq: int
    text: str            # boş metin = ekranda altyazı yok
    t_capture: float     # karenin yakalandığı an (ms)
    t_done: float        # OCR'ın bittiği an (ms)


class OcrWorker(threading.Thread):
    """Yakalamadan gelen en yeni kareyi okur; metin değiştiyse `on_result` çağırır."""

    def __init__(self, engine: OcrEngine, inbox: LatestBox, on_result: Callable[[OcrResult], None],
                 threshold: int, min_confidence: float, stats: Optional[Stats] = None):
        super().__init__(name="ocr", daemon=True)
        self.engine = engine
        self.inbox = inbox
        self.on_result = on_result
        self.threshold = threshold
        self.min_confidence = min_confidence
        self.stats = stats or Stats()
        self._stop_event = threading.Event()
        self._last_text: Optional[str] = None
        self.error: Optional[BaseException] = None

    def forget_last(self) -> None:
        """Bir sonraki sonucu, öncekiyle aynı olsa bile ilet (ör. F8 ile tekrar açınca)."""
        self._last_text = None

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        try:
            while not self._stop_event.is_set():
                packet: Optional[FramePacket] = self.inbox.get(timeout=0.2)
                if packet is not None:
                    self._handle(packet)
        except BaseException as e:
            self.error = e
            raise

    def _handle(self, p: FramePacket) -> None:
        if p.has_text:
            out = read_text(self.engine, p.gray, self.threshold, self.min_confidence)
            self.stats.record("ön_işleme", out.prep_ms)
            self.stats.record("OCR", out.rec_ms)
            text = out.text
        else:
            text = ""
        if text == self._last_text:
            self.stats.count("ocr_ayni_metin")
            return
        self._last_text = text
        self.on_result(OcrResult(p.seq, text, p.t_capture, now_ms()))
