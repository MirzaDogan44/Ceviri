"""Fareyle altyazı alanı seçme penceresi (tkinter).

Ekranın donmuş bir görüntüsü karartılarak tam ekran gösterilir; kullanıcı
fareyle bir dikdörtgen çizer. Seçilen alan aydınlık görünür.

  Sol tık + sürükle : alan çiz (tekrar çizerek düzeltebilirsin)
  Enter / Boşluk / çift tık : onayla
  Esc / sağ tık     : vazgeç
"""

from __future__ import annotations

import tkinter as tk
from typing import Optional

import numpy as np
from PIL import Image, ImageEnhance, ImageTk

Region = tuple[int, int, int, int]

MIN_W, MIN_H = 30, 12
INFO = "Altyazı alanını fareyle çiz  •  Enter: onayla  •  Esc: vazgeç"


def draw_outlined_text(canvas: tk.Canvas, x: float, y: float, text: str, font, fill="white",
                       outline="black", width: int = 2, anchor="center", tags=()) -> list[int]:
    """Kenarlıklı yazı: önce 8 yöne kaydırılmış siyah kopyalar, sonra beyaz yazı."""
    ids = []
    for dx in range(-width, width + 1):
        for dy in range(-width, width + 1):
            if dx or dy:
                ids.append(canvas.create_text(x + dx, y + dy, text=text, font=font, fill=outline,
                                              anchor=anchor, tags=tags))
    ids.append(canvas.create_text(x, y, text=text, font=font, fill=fill, anchor=anchor, tags=tags))
    return ids


class RegionSelector:
    def __init__(self, screenshot_bgr: np.ndarray, initial: Optional[Region] = None,
                 master: Optional[tk.Misc] = None):
        self.result: Optional[Region] = None
        self._owns_root = master is None
        self.win = tk.Tk() if self._owns_root else tk.Toplevel(master)
        win = self.win
        win.title("Altyazı alanını seç")
        win.overrideredirect(True)
        win.attributes("-topmost", True)

        sw, sh = win.winfo_screenwidth(), win.winfo_screenheight()
        win.geometry(f"{sw}x{sh}+0+0")
        img_h, img_w = screenshot_bgr.shape[:2]
        # Görüntü pikseli / pencere pikseli (DPI farkı ya da farklı monitör için)
        self.sx, self.sy = img_w / sw, img_h / sh
        self.img_w, self.img_h = img_w, img_h

        pil = Image.fromarray(np.ascontiguousarray(screenshot_bgr[:, :, ::-1]))
        if pil.size != (sw, sh):
            pil = pil.resize((sw, sh), Image.BILINEAR)
        self._bright = pil
        self._dark_photo = ImageTk.PhotoImage(ImageEnhance.Brightness(pil).enhance(0.4), master=win)
        self._crop_photo = None

        c = self.canvas = tk.Canvas(win, width=sw, height=sh, highlightthickness=0, cursor="crosshair", bd=0)
        c.pack(fill="both", expand=True)
        c.create_image(0, 0, image=self._dark_photo, anchor="nw")
        self._crop_item = c.create_image(0, 0, anchor="nw")
        self._rect = c.create_rectangle(0, 0, 0, 0, outline="#ffd400", width=2, state="hidden")
        self._label = c.create_text(0, 0, text="", fill="#ffd400", anchor="sw", font=("Segoe UI", 11, "bold"))
        draw_outlined_text(c, sw / 2, 40, INFO, ("Segoe UI", 18, "bold"))

        self._start: Optional[tuple[int, int]] = None
        self._sel: Optional[tuple[int, int, int, int]] = None  # pencere koordinatı

        c.bind("<ButtonPress-1>", self._on_press)
        c.bind("<B1-Motion>", self._on_drag)
        c.bind("<ButtonRelease-1>", self._on_drag)
        c.bind("<Double-Button-1>", lambda e: self._confirm())
        c.bind("<Button-3>", lambda e: self._cancel())
        for key in ("<Return>", "<KP_Enter>", "<space>"):
            win.bind(key, lambda e: self._confirm())
        win.bind("<Escape>", lambda e: self._cancel())

        if initial:
            l, t, r, b = initial
            self._set_selection(l / self.sx, t / self.sy, r / self.sx, b / self.sy)

        win.after(50, self._grab_focus)

    # --- olaylar ---
    def _grab_focus(self) -> None:
        self.win.lift()
        self.win.focus_force()
        self.canvas.focus_set()

    def _on_press(self, e) -> None:
        self._start = (e.x, e.y)

    def _on_drag(self, e) -> None:
        if self._start is None:
            return
        x0, y0 = self._start
        self._set_selection(x0, y0, e.x, e.y)

    def _set_selection(self, x0, y0, x1, y1) -> None:
        l, r = sorted((int(x0), int(x1)))
        t, b = sorted((int(y0), int(y1)))
        self._sel = (l, t, r, b)
        c = self.canvas
        c.coords(self._rect, l, t, r, b)
        c.itemconfigure(self._rect, state="normal")
        if r - l >= 2 and b - t >= 2:
            self._crop_photo = ImageTk.PhotoImage(self._bright.crop((l, t, r, b)), master=self.win)
            c.itemconfigure(self._crop_item, image=self._crop_photo)
            c.coords(self._crop_item, l, t)
        real = self._to_image_coords()
        w, h = (real[2] - real[0], real[3] - real[1]) if real else (0, 0)
        c.itemconfigure(self._label, text=f"{w} x {h}")
        c.coords(self._label, l, max(14, t - 4))
        c.tag_raise(self._rect)
        c.tag_raise(self._label)

    def _to_image_coords(self) -> Optional[Region]:
        if not self._sel:
            return None
        l, t, r, b = self._sel
        clamp = lambda v, hi: max(0, min(int(round(v)), hi))
        return (clamp(l * self.sx, self.img_w), clamp(t * self.sy, self.img_h),
                clamp(r * self.sx, self.img_w), clamp(b * self.sy, self.img_h))

    def _confirm(self) -> None:
        region = self._to_image_coords()
        if region is None or region[2] - region[0] < MIN_W or region[3] - region[1] < MIN_H:
            self.win.bell()
            return
        self.result = region
        self._close()

    def _cancel(self) -> None:
        self.result = None
        self._close()

    def _close(self) -> None:
        if self._owns_root:
            self.win.quit()
        self.win.destroy()

    def run(self) -> Optional[Region]:
        if self._owns_root:
            self.win.mainloop()
        else:
            self.win.grab_set()
            self.win.wait_window()
        return self.result


def select_region(screenshot_bgr: np.ndarray, initial: Optional[Region] = None,
                  master: Optional[tk.Misc] = None) -> Optional[Region]:
    """Seçilen alanı ekran görüntüsünün piksel koordinatlarında (sol, üst, sağ, alt) döner.

    Vazgeçilirse None döner. `master` verilirse mevcut Tk uygulamasının içinde açılır.
    """
    return RegionSelector(screenshot_bgr, initial, master).run()
