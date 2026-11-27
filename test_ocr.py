"""2. aşama testi: OCR (EasyOCR, ekran kartında).

Kullanım:
    python test_ocr.py                 # örnek altyazılarla doğruluk + hız ölçümü (oyun gerekmez)
    python test_ocr.py --resim a.png   # bir ekran görüntüsünü (altyazı alanı kırpılmış) oku
    python test_ocr.py --canli         # config.json'daki alandan canlı oku (30 sn)
"""

from __future__ import annotations

import argparse
import os
import statistics
import time

import cv2

from ceviri.config import Config
from ceviri.ocr import binarize, create_engine, find_lines, read_text, to_ocr_image
from ceviri.sample import make_subtitle
from ceviri.timing import now_ms

SAMPLES = [
    ["Where do you think you're going?"],
    ["We need to get out of here before", "the guards notice we're gone."],
    ["I told you, I don't trust him."],
    ["Captain, the bridge is clear. Move out."],
    ["It's been a long time, old friend."],
]


def check_gpu() -> None:
    import torch
    print(f"PyTorch {torch.__version__}, CUDA sürümü: {torch.version.cuda}")
    if torch.cuda.is_available():
        print(f"Ekran kartı: {torch.cuda.get_device_name(0)}  ✓")
    else:
        print("UYARI: PyTorch ekran kartını GÖRMÜYOR, OCR işlemcide (yavaş) çalışacak.\n"
              "       README'deki 'PyTorch (CUDA) kurulumu' adımına bak.")


def load_engine(cfg: Config):
    t = time.perf_counter()
    engine = create_engine(cfg["ocr_engine"], gpu=cfg["ocr_gpu"])
    print(f"OCR motoru: {engine.name} @ {engine.device}  (yükleme {time.perf_counter() - t:.1f} sn)")
    return engine


def bench_samples(cfg: Config, engine) -> None:
    thr, conf = cfg["text_threshold"], cfg["min_confidence"]
    print("\nÖrnek altyazılar (her biri 30 kez okunur):")
    all_ms, correct = [], 0
    for i, lines in enumerate(SAMPLES):
        gray = cv2.cvtColor(make_subtitle(lines, seed=i), cv2.COLOR_BGR2GRAY)
        for _ in range(3):  # ısınma (ilk çalıştırmalar yavaştır)
            read_text(engine, gray, thr, conf)
        times = []
        for _ in range(30):
            out = read_text(engine, gray, thr, conf)
            times.append(out.prep_ms + out.rec_ms)
        ok = out.text == " ".join(lines)
        correct += ok
        all_ms += times
        print(f"  {'✓' if ok else '✗'} {statistics.median(times):6.1f} ms  ({len(lines)} satır) -> {out.text!r}")
    print(f"\nDoğru: {correct}/{len(SAMPLES)}   OCR süresi: ortanca {statistics.median(all_ms):.1f} ms, "
          f"en kötü {max(all_ms):.1f} ms")


def read_image(cfg: Config, engine, path: str) -> None:
    img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"Resim açılamadı: {path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = binarize(gray, cfg["text_threshold"])
    os.makedirs("debug_kareler", exist_ok=True)
    cv2.imwrite("debug_kareler/ocr_girdi.png", to_ocr_image(mask))
    print(f"Bulunan satır sayısı: {len(find_lines(mask))}  (OCR girdisi: debug_kareler/ocr_girdi.png)")
    read_text(engine, gray, cfg["text_threshold"], cfg["min_confidence"])  # ısınma
    out = read_text(engine, gray, cfg["text_threshold"], cfg["min_confidence"])
    for text, c in out.lines:
        print(f"  güven {c:.2f}: {text!r}")
    print(f"Sonuç: {out.text!r}   (ön işleme {out.prep_ms:.1f} ms, OCR {out.rec_ms:.1f} ms)")


def live(cfg: Config, engine, seconds: float) -> None:
    from ceviri.capture import CaptureWorker, ChangeDetector, DxcamSource, LatestBox
    from ceviri.ocr import OcrWorker
    from ceviri.timing import DebugReporter, Stats
    from ceviri.winutil import enable_dpi_awareness

    enable_dpi_awareness()
    region = cfg["region"]
    if not region:
        raise SystemExit("Önce alan seç: python test_yakalama.py")
    stats = Stats()
    box = LatestBox()

    def on_result(r):
        latency = now_ms() - r.t_capture
        stats.record("yakalama→OCR", latency)
        print(f"  [{latency:5.0f} ms] {r.text!r}" if r.text else f"  [{latency:5.0f} ms] (altyazı yok)")

    source = DxcamSource(cfg["monitor"])
    ocr = OcrWorker(engine, box, on_result, cfg["text_threshold"], cfg["min_confidence"], stats)
    cap = CaptureWorker(source, region, cfg["capture_fps"],
                        ChangeDetector(cfg["text_threshold"], cfg["change_ratio"], cfg["min_text_ratio"]),
                        box.put, stats)
    reporter = DebugReporter(stats, 5.0)
    # Isınma: ilk GPU çağrısı yavaştır
    read_text(engine, cv2.cvtColor(make_subtitle(["warm up"]), cv2.COLOR_BGR2GRAY), 180, 0.3)
    print(f"\n{seconds:.0f} sn canlı okuma (alan {region}). Altyazılı bir sahne oynat...")
    ocr.start(); cap.start(); reporter.start()
    try:
        time.sleep(seconds)
    except KeyboardInterrupt:
        pass
    finally:
        cap.stop(); ocr.stop(); reporter.stop()
        cap.join(2); ocr.join(2)
        source.close()
    for w in (cap, ocr):
        if w.error:
            raise w.error


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--resim", help="okunacak resim dosyası")
    ap.add_argument("--canli", action="store_true", help="ekrandan canlı oku")
    ap.add_argument("--sure", type=float, default=30.0)
    args = ap.parse_args()

    cfg = Config()
    check_gpu()
    engine = load_engine(cfg)
    if args.resim:
        read_image(cfg, engine, args.resim)
    elif args.canli:
        live(cfg, engine, args.sure)
    else:
        bench_samples(cfg, engine)


if __name__ == "__main__":
    main()
