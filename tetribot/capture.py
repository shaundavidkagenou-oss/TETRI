"""Screen grabbing.

``mss`` is used when available (fast, multi monitor aware on Windows/macOS/X11);
otherwise we fall back to Pillow's ``ImageGrab``.  Both return Pillow images in
RGB mode, so the rest of the program never has to care which one ran.
"""

from __future__ import annotations

import time
from typing import Optional, Tuple

from PIL import Image, ImageGrab

from .vision import Rect

try:  # pragma: no cover - depends on the machine
    import mss as _mss

    HAVE_MSS = True
except Exception:  # pragma: no cover
    _mss = None
    HAVE_MSS = False


class Capture:
    """Grabs rectangles of the screen."""

    def __init__(self, prefer_pillow: bool = False) -> None:
        self._sct = None
        self.last_backend = "none"
        self.last_error = ""
        if HAVE_MSS and not prefer_pillow:
            try:  # pragma: no cover - needs a display
                self._sct = _mss.mss()
            except Exception as exc:
                self.last_error = str(exc)[:200]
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
                self.last_backend = "mss"
                return Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
            except Exception as exc:
                self.last_error = str(exc)[:200]
                # mss broke (e.g. the display changed): fall through to Pillow
                try:
                    self._sct.close()
                except Exception:
                    pass
                self._sct = None
        try:
            image = ImageGrab.grab(bbox=(rect.x, rect.y, rect.right, rect.bottom))
            self.last_backend = "pillow"
            return image.convert("RGB")
        except Exception as exc:
            self.last_error = str(exc)[:200]
            self.last_backend = "none"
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
        detail = f" ({cap.last_error})" if cap.last_error else ""
        return False, f"screen capture failed{detail}"
    return True, (
        f"{cap.last_backend}: grabbed {img.width}x{img.height} in {took*1000:.0f} ms"
        + (f"  ({cap.last_error})" if cap.last_error else "")
    )
