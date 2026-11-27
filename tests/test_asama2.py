"""2. aşama mantık testleri: ön işleme, satır bulma, metin temizleme, OCR iş parçacığı."""

import time

import cv2
import numpy as np

from ceviri.capture import CaptureWorker, ChangeDetector, LatestBox
from ceviri.ocr import OcrWorker, binarize, clean_text, find_lines, read_text, to_ocr_image
from ceviri.sample import make_subtitle


def gray_of(lines, **kw):
    return cv2.cvtColor(make_subtitle(lines, **kw), cv2.COLOR_BGR2GRAY)


class TestFindLines:
    def test_one_and_two_lines(self):
        assert len(find_lines(binarize(gray_of(["Hello there."]), 180))) == 1
        boxes = find_lines(binarize(gray_of(["First line of text", "second line"], height=160), 180))
        assert len(boxes) == 2
        assert boxes[0][3] <= boxes[1][1] + 8          # yukarıdan aşağıya, üst üste binmiyor
        assert boxes[1][2] - boxes[1][0] < boxes[0][2] - boxes[0][0]  # kısa satır daha dar

    def test_yellow_text_found(self):
        g = gray_of(["Yellow subtitle"], color=(255, 230, 0))
        assert len(find_lines(binarize(g, 180))) == 1

    def test_empty_and_noise(self):
        g = gray_of([])
        assert find_lines(binarize(g, 180)) == []
        g[50:53, 100:400] = 255   # 3 piksel yüksekliğinde parlak çizgi -> gürültü
        assert find_lines(binarize(g, 180)) == []

    def test_ocr_image_is_black_on_white(self):
        img = to_ocr_image(binarize(gray_of(["Text"]), 180))
        assert np.median(img) == 255 and img.min() == 0


def test_clean_text():
    assert clean_text(["  Where are  you", "going?"]) == "Where are you going?"
    assert clean_text(["We have to get out-", "side now."]) == "We have to get outside now."
    assert clean_text(["- Hi.", "- Hello."]) == "- Hi. - Hello."
    assert clean_text(["|t's fine"]) == "It's fine"
    assert clean_text(["Listen to me:"]) == "Listen to me."
    assert clean_text(["", "  "]) == ""


class FakeEngine:
    name, device = "sahte", "cpu"

    def __init__(self, delay=0.0):
        self.delay = delay
        self.calls = 0

    def recognize(self, image, boxes):
        self.calls += 1
        time.sleep(self.delay)
        # Satır genişliğine göre "metin" üret: aynı görüntü -> aynı metin
        return [(f"line{x1 - x0}", 0.9) for x0, y0, x1, y1 in boxes]


def test_read_text_filters_low_confidence():
    class E(FakeEngine):
        def recognize(self, image, boxes):
            return [("good", 0.9), ("junk", 0.1)]
    out = read_text(E(), gray_of(["a", "b"], height=160), 180, 0.3)
    assert out.text == "good" and len(out.lines) == 2


def test_capture_to_ocr_pipeline():
    """Yakalama -> LatestBox -> OCR: metin değişince bir kez, kaybolunca boş metin."""
    frames = {"t": None}

    class Src:
        width, height = 1400, 150
        n = 0

        def grab(self, region=None):
            self.n += 1
            return make_subtitle([frames["t"]] if frames["t"] else [], seed=self.n)

        def close(self):
            pass

    box, results = LatestBox(), []
    engine = FakeEngine(delay=0.01)
    ocr = OcrWorker(engine, box, results.append, threshold=180, min_confidence=0.3)
    cap = CaptureWorker(Src(), (0, 0, 1400, 150), 30, ChangeDetector(), box.put)
    ocr.start()
    cap.start()
    for t in (None, "Where are you going?", "Where are you going?", "Run!", None):
        frames["t"] = t
        time.sleep(0.25)
    cap.stop()
    ocr.stop()
    cap.join(1)
    ocr.join(1)
    texts = [r.text for r in results]
    assert texts[0] == "" and texts[-1] == ""
    assert len(texts) == 4, texts           # "", metin1, metin2, ""
    assert all(r.t_done >= r.t_capture for r in results)
    assert engine.calls == 2                # aynı altyazı için OCR tekrar çalışmadı


def test_forget_last_resends_same_text():
    box, results = LatestBox(), []
    ocr = OcrWorker(FakeEngine(), box, results.append, 180, 0.3)
    from ceviri.capture import FramePacket
    p = FramePacket(1, gray_of(["Same"]), True, 0.0, 1.0)
    ocr._handle(p)
    ocr._handle(p)
    assert len(results) == 1
    ocr.forget_last()
    ocr._handle(p)
    assert len(results) == 2
