"""Test için sahte oyun altyazısı görüntüsü üretir (oyun açmadan OCR/çeviri denemek için)."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_FONTS = ["arialbd.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf",
          "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
          "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]


def _font(size: int):
    for name in _FONTS:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def make_subtitle(lines: list[str], width: int = 1400, height: int = 150, font_size: int = 40,
                  color=(255, 255, 255), seed: int = 0) -> np.ndarray:
    """Gürültülü/renkli koyu arka plan + siyah kenarlı altyazı. BGR döner."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]
    bg = np.dstack([
        (60 + 50 * np.sin(xx / 97 + seed)).astype(np.uint8),
        (50 + 40 * np.cos(yy / 23 + xx / 211)).astype(np.uint8),
        (40 + 30 * np.sin((xx + yy) / 51)).astype(np.uint8),
    ])
    bg = np.clip(bg.astype(np.int16) + rng.integers(-25, 25, bg.shape), 0, 255).astype(np.uint8)
    img = Image.fromarray(bg)
    draw = ImageDraw.Draw(img)
    font = _font(font_size)
    line_h = int(font_size * 1.25)
    y = (height - line_h * len(lines)) // 2
    for line in lines:
        w = draw.textlength(line, font=font)
        draw.text(((width - w) / 2, y), line, font=font, fill=color,
                  stroke_width=max(2, font_size // 14), stroke_fill=(0, 0, 0))
        y += line_h
    return np.asarray(img)[:, :, ::-1].copy()  # RGB -> BGR
