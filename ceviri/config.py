"""Ayar dosyası (config.json) okuma/yazma.

Dosya yoksa varsayılan ayarlarla oluşturulur. Kullanıcının dosyaya eklediği,
burada tanımlı olmayan anahtarlar silinmez.
"""

from __future__ import annotations

import copy
import json
import os
import threading
from typing import Any

# Program klasöründeki config.json
DEFAULT_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.json")

DEFAULTS: dict[str, Any] = {
    # Altyazı alanı: [sol, üst, sağ, alt], ekranın fiziksel pikselleri cinsinden.
    # null ise ilk açılışta fareyle seçtirilir.
    "region": None,
    # Hangi monitör yakalansın (0 = birincil).
    "monitor": 0,
    # Saniyede kaç kare yakalansın (10-15 önerilir).
    "capture_fps": 15,
    # Türkçe yazının punto boyutu.
    "font_size": 30,
    # true ise her adımın kaç ms sürdüğü konsola yazılır.
    "debug": False,
    # Bu değerden (0-255) parlak pikseller "yazı" kabul edilir.
    "text_threshold": 180,
    # Yazı maskesinin en az bu oranı değişirse kare "değişti" sayılır.
    "change_ratio": 0.004,
    # Maskede bu orandan az yazı pikseli varsa alan "boş" sayılır.
    "min_text_ratio": 0.002,
    # OCR motoru (şimdilik: "easyocr").
    "ocr_engine": "easyocr",
    # OCR ekran kartında çalışsın mı.
    "ocr_gpu": True,
    # Bu güvenin (0-1) altındaki OCR satırları yok sayılır.
    "min_confidence": 0.3,
}


class Config:
    """İş parçacıkları arasında paylaşılan, kaydedilebilir ayarlar."""

    def __init__(self, path: str = DEFAULT_PATH):
        self.path = path
        self._lock = threading.Lock()
        self._data: dict[str, Any] = copy.deepcopy(DEFAULTS)
        self.load()

    def load(self) -> None:
        if not os.path.exists(self.path):
            self.save()
            return
        with open(self.path, "r", encoding="utf-8") as f:
            try:
                user = json.load(f)
            except json.JSONDecodeError as e:
                raise ValueError(f"{self.path} okunamadı (JSON hatası): {e}") from e
        if not isinstance(user, dict):
            raise ValueError(f"{self.path} bir JSON nesnesi olmalı")
        with self._lock:
            self._data.update(user)
            self._data["region"] = normalize_region(self._data.get("region"))

    def save(self) -> None:
        with self._lock:
            text = json.dumps(self._data, indent=2, ensure_ascii=False)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        os.replace(tmp, self.path)

    def __getitem__(self, key: str) -> Any:
        with self._lock:
            return self._data[key]

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._data[key] = value


def normalize_region(region: Any) -> tuple[int, int, int, int] | None:
    """[sol, üst, sağ, alt] listesini doğrular; geçersizse None döner."""
    if region is None:
        return None
    try:
        left, top, right, bottom = (int(v) for v in region)
    except (TypeError, ValueError):
        return None
    left, right = sorted((left, right))
    top, bottom = sorted((top, bottom))
    if left < 0 or top < 0 or right - left < 8 or bottom - top < 8:
        return None
    return (left, top, right, bottom)


def clamp_region(region: tuple[int, int, int, int], width: int, height: int) -> tuple[int, int, int, int] | None:
    """Alanı ekran sınırlarına kırpar (çözünürlük değişmiş olabilir)."""
    left, top, right, bottom = region
    left, right = max(0, min(left, width)), max(0, min(right, width))
    top, bottom = max(0, min(top, height)), max(0, min(bottom, height))
    return normalize_region((left, top, right, bottom))
