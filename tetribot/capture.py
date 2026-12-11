"""Screen grabbing.

``mss`` is used when available (fast, multi monitor aware on Windows/macOS/X11);
otherwise we fall back to Pillow's ``ImageGrab``.  Both return Pillow images in
RGB mode, so the rest of the program never has to care which one ran.
"""

from __future__ import annotations

import time
from typing import Optional, Tuple

from PIL import Image

from .vision import Rect

try:  # pragma: no cover - depends on the machine
    import mss as _mss

    HAVE_MSS = True
except Exception:  # pragma: no cover
    _mss = None
    HAVE_MSS = False


class Capture:
    """Grabs rectangles of the screen."""

    def __init__(self) -> None:
        self._sct = None
        if HAVE_MSS:
            try:  # pragma: no cover - needs a display
                self._sct = _mss.mss()
            except Exception:
                self._sct = None

    # -- geometry ---------------------------------------------------------
    def virtual_screen(self) -> Rect:
        if self._sct is not None:
            mon = self._sct.monitors[0]
            return Rect(mon["left"], mon["top"], mon["width"], mon["height"])
        return Rect(0, 0, 1920, 1080)

    def monitors(self):
        if self._sct is not None:
            return list(self._sct.monitors[1:])
        return []

    # -- grabbing ---------------------------------------------------------
    def grab(self, rect: Rect) -> Optional[Image.Image]:
        rect = Rect(rect.x, rect.y, max(1, rect.w), max(1, rect.h))
        if self._sct is not None:
            try:
                shot = self._sct.grab(
                    {"left": rect.x, "top": rect.y, "width": rect.w, "height": rect.h}
                )
                return Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
            except Exception:
                pass
        try:
            return Image.grab(bbox=(rect.x, rect.y, rect.right, rect.bottom)).convert("RGB")
        except Exception:
            return None

    def grab_full(self) -> Optional[Image.Image]:
        """Screenshot of the whole virtual desktop."""
        return self.grab(self.virtual_screen())

    def close(self) -> None:
        if self._sct is not None:
            try:  # pragma: no cover
                self._sct.close()
            except Exception:
                pass
            self._sct = None


class DummyCapture(Capture):
    """Capture helper for headless tests: serves a fixed image for every grab."""

    def __init__(self, image: Image.Image) -> None:
        self.image = image
        self._sct = None

    def grab(self, rect: Rect) -> Optional[Image.Image]:  # type: ignore[override]
        return self.image.copy()

    def grab_full(self) -> Optional[Image.Image]:  # type: ignore[override]
        return self.image.copy()

    def virtual_screen(self) -> Rect:  # type: ignore[override]
        return Rect(0, 0, self.image.width, self.image.height)


def probe() -> Tuple[bool, str]:
    """Quick self check used by ``main.py --doctor``."""
    cap = Capture()
    started = time.time()
    img = cap.grab_full()
    took = time.time() - started
    if img is None:
        return False, "screen capture failed (permissions?)"
    backend = "mss" if HAVE_MSS and cap._sct is not None else "Pillow ImageGrab"
    return True, f"{backend}: grabbed {img.width}x{img.height} in {took*1000:.0f} ms"
