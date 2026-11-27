"""1. aşama testi: alan seçimi + dxcam ile yakalama + değişiklik algılama.

Kullanım:
    python test_yakalama.py            # alan kayıtlı değilse seçtirir, 20 sn yakalar
    python test_yakalama.py --sec      # alanı yeniden seçtirir
    python test_yakalama.py --sure 60  # 60 sn yakalar

Değişiklik algılanan kareler "debug_kareler/" klasörüne kaydedilir
(gri görüntü + "yazı maskesi"), böylece eşik ayarının doğru olup olmadığını
gözle kontrol edebilirsin.
"""

from __future__ import annotations

import argparse
import os
import time

import cv2
import numpy as np

from ceviri.capture import CaptureWorker, ChangeDetector, DxcamSource, FramePacket, full_screenshot
from ceviri.config import Config, clamp_region
from ceviri.region_selector import select_region
from ceviri.timing import DebugReporter, Stats
from ceviri.winutil import enable_dpi_awareness

OUT_DIR = "debug_kareler"
MAX_SAVED = 40


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sec", action="store_true", help="altyazı alanını yeniden seç")
    ap.add_argument("--sure", type=float, default=20.0, help="kaç saniye yakalansın")
    args = ap.parse_args()

    enable_dpi_awareness()
    cfg = Config()
    source = DxcamSource(cfg["monitor"])
    print(f"Monitör {cfg['monitor']}: {source.width}x{source.height}")

    region = cfg["region"]
    if region:
        region = clamp_region(region, source.width, source.height)
    if args.sec or not region:
        print("Alan seçimi açılıyor... (oyunu altyazının göründüğü bir anda duraklatman işini kolaylaştırır)")
        shot = full_screenshot(source)
        region = select_region(shot, initial=region)
        if not region:
            print("Seçim iptal edildi.")
            return
        cfg.set("region", list(region))
        cfg.save()
        print(f"Alan kaydedildi -> {cfg.path}")
    print(f"Altyazı alanı: {region}  ({region[2] - region[0]}x{region[3] - region[1]} piksel)")

    os.makedirs(OUT_DIR, exist_ok=True)
    saved = 0

    def on_change(p: FramePacket) -> None:
        nonlocal saved
        state = "YAZI VAR" if p.has_text else "BOŞ"
        print(f"  değişiklik #{p.seq}: {state}, fark oranı {p.diff_ratio:.3f}")
        if saved < MAX_SAVED:
            mask = np.where(p.gray > cfg["text_threshold"], 255, 0).astype(np.uint8)
            cv2.imwrite(os.path.join(OUT_DIR, f"{p.seq:04d}_gri.png"), p.gray)
            cv2.imwrite(os.path.join(OUT_DIR, f"{p.seq:04d}_maske.png"), mask)
            saved += 1

    stats = Stats()
    detector = ChangeDetector(cfg["text_threshold"], cfg["change_ratio"], cfg["min_text_ratio"])
    worker = CaptureWorker(source, region, cfg["capture_fps"], detector, on_change, stats)
    reporter = DebugReporter(stats, interval=2.0)

    print(f"{args.sure:.0f} sn boyunca {cfg['capture_fps']} kare/sn yakalanıyor. Oyunu oynat ya da altyazılı bir video aç.")
    worker.start()
    reporter.start()
    try:
        t_end = time.time() + args.sure
        while time.time() < t_end and worker.is_alive():
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        worker.stop()
        worker.join(timeout=2)
        reporter.stop()
        source.close()
    if worker.error:
        raise worker.error
    print(f"Bitti. {saved} değişen kare '{OUT_DIR}' klasörüne kaydedildi.")


if __name__ == "__main__":
    main()
