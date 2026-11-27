"""Windows'a özgü küçük yardımcılar."""

from __future__ import annotations

import ctypes
import sys


def enable_dpi_awareness() -> None:
    """Pencere koordinatlarının fiziksel piksel olmasını sağlar.

    Windows'ta ölçekleme (%125, %150...) açıksa, bu çağrılmazsa tkinter
    "mantıksal" piksel verir ve seçilen alan dxcam'in gördüğü alanla
    uyuşmaz. Herhangi bir pencere açılmadan önce çağrılmalıdır.
    """
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PROCESS_PER_MONITOR_DPI_AWARE
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass
