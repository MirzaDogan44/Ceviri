"""1. aşama mantık testleri (Windows/dxcam gerektirmez)."""

import json
import threading
import time

import cv2
import numpy as np
import pytest

from ceviri.capture import CaptureWorker, ChangeDetector, LatestBox
from ceviri.config import Config, clamp_region, normalize_region

W, H = 800, 120


def frame(text: str | None, bg_seed: int = 0) -> np.ndarray:
    """Koyu, gürültülü (oynayan oyun gibi) arka plan üstüne beyaz, siyah kenarlı altyazı."""
    rng = np.random.default_rng(bg_seed)
    img = rng.integers(0, 120, (H, W, 3), dtype=np.uint8)
    if text:
        for color, thick in (((0, 0, 0), 6), ((255, 255, 255), 2)):
            cv2.putText(img, text, (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.4, color, thick, cv2.LINE_AA)
    return img


def gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


class TestChangeDetector:
    def test_sequence(self):
        d = ChangeDetector()
        r = d.process(gray(frame(None, 1)))
        assert r.changed and not r.has_text            # ilk kare her zaman bildirilir
        assert not d.process(gray(frame(None, 2))).changed   # arka plan oynadı, yazı yok -> değişmedi
        r = d.process(gray(frame("Where are you going?", 3)))
        assert r.changed and r.has_text                # altyazı belirdi
        r = d.process(gray(frame("Where are you going?", 4)))
        assert not r.changed                           # aynı altyazı, arka plan farklı
        r = d.process(gray(frame("We have to leave now.", 5)))
        assert r.changed and r.has_text                # yeni altyazı
        r = d.process(gray(frame(None, 6)))
        assert r.changed and not r.has_text            # altyazı kayboldu

    def test_slow_fade_in_is_eventually_detected(self):
        d = ChangeDetector()
        d.process(gray(frame("Hello there, friend.", 0)))
        full = gray(frame("Hello there, my old friend.", 0)).astype(np.float32)
        base = gray(frame("Hello there, friend.", 0)).astype(np.float32)
        fired = False
        for a in np.linspace(0, 1, 30):  # kare başına çok küçük değişim
            g = (base * (1 - a) + full * a).astype(np.uint8)
            fired |= d.process(g).changed
        assert fired

    def test_reset(self):
        d = ChangeDetector()
        g = gray(frame("Same", 0))
        d.process(g)
        assert not d.process(g).changed
        d.reset()
        assert d.process(g).changed


def test_latest_box_keeps_only_newest():
    box = LatestBox()
    for i in range(5):
        box.put(i)
    assert box.get(timeout=0.1) == 4
    assert box.dropped == 4
    assert box.get(timeout=0.05) is None


def test_latest_box_wakes_consumer():
    box = LatestBox()
    got = []
    t = threading.Thread(target=lambda: got.append(box.get(timeout=2)))
    t.start()
    time.sleep(0.05)
    box.put("x")
    t.join(1)
    assert got == ["x"]


class TestConfig:
    def test_creates_defaults_and_roundtrips(self, tmp_path):
        p = tmp_path / "config.json"
        c = Config(str(p))
        assert p.exists() and c["region"] is None and c["capture_fps"] == 15
        c.set("region", [10, 20, 500, 120])
        c.save()
        data = json.loads(p.read_text(encoding="utf-8"))
        data["benim_anahtarim"] = 1
        p.write_text(json.dumps(data), encoding="utf-8")
        c2 = Config(str(p))
        assert c2["region"] == (10, 20, 500, 120)
        c2.save()
        assert json.loads(p.read_text(encoding="utf-8"))["benim_anahtarim"] == 1

    def test_bad_json_message(self, tmp_path):
        p = tmp_path / "config.json"
        p.write_text("{bozuk", encoding="utf-8")
        with pytest.raises(ValueError, match="JSON"):
            Config(str(p))

    def test_region_helpers(self):
        assert normalize_region([500, 120, 10, 20]) == (10, 20, 500, 120)
        assert normalize_region([0, 0, 3, 3]) is None
        assert normalize_region("abc") is None
        assert clamp_region((100, 900, 2500, 1100), 1920, 1080) == (100, 900, 1920, 1080)


class FakeSource:
    """Zaman çizelgesine göre altyazı gösteren sahte ekran."""

    width, height = W, H

    def __init__(self, schedule):
        self.schedule = schedule  # [(başlangıç_sn, metin|None), ...]
        self.t0 = time.perf_counter()
        self.n = 0

    def grab(self, region=None):
        self.n += 1
        t = time.perf_counter() - self.t0
        text = None
        for start, txt in self.schedule:
            if t >= start:
                text = txt
        img = frame(text, self.n)
        if region:
            l, t_, r, b = region
            img = img[t_:b, l:r]
        return img

    def close(self):
        pass


def test_capture_worker_end_to_end():
    src = FakeSource([(0.0, None), (0.3, "First line of dialogue"), (0.7, "Second line"), (1.1, None)])
    events = []
    worker = CaptureWorker(src, (0, 0, W, H), fps=15, detector=ChangeDetector(),
                           on_change=lambda p: events.append((p.has_text, p.t_capture)))
    worker.start()
    time.sleep(1.5)
    worker.stop()
    worker.join(1)
    assert worker.error is None
    assert [e[0] for e in events] == [False, True, True, False]
    # ~15 kare/sn: 1.5 sn'de 20-25 kare
    assert 18 <= src.n <= 26, src.n


def test_capture_worker_pause_resume():
    src = FakeSource([(0.0, "Text")])
    events = []
    worker = CaptureWorker(src, (0, 0, W, H), fps=30, detector=ChangeDetector(),
                           on_change=lambda p: events.append(p.seq))
    worker.start()
    time.sleep(0.2)
    worker.pause()
    time.sleep(0.1)
    n = src.n
    time.sleep(0.3)
    assert src.n == n            # duraklatılınca yakalama durur
    worker.resume()
    time.sleep(0.2)
    worker.stop()
    worker.join(1)
    assert len(events) == 2      # devam edince aynı yazı yeniden bildirilir (overlay tekrar dolsun)
