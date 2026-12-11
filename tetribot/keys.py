"""Keyboard control and window management.

The bot needs to (a) find the game window, (b) focus it, (c) hide itself when
it is a real window (Linux/X11) and (d) send key presses.

Key names used internally are layout independent: ``Left``, ``Right``,
``Down``, ``Up``, ``Space``, ``c`` (hold/swap) and ``p`` (pause).  They are
mapped to the right virtual key codes per platform.
"""

from __future__ import annotations

import platform
import subprocess
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from .vision import Rect

SYSTEM = platform.system()

#: Default layout.  ``swap`` uses ``C`` because that is the most common
#: hold/next key; TETRI-style browser games often use ``Shift``.
DEFAULT_KEYS: Dict[str, str] = {
    "left": "left",
    "right": "right",
    "soft_drop": "down",
    "hard_drop": "space",
    "rotate_cw": "up",
    "rotate_ccw": "z",
    "swap": "c",
    "pause": "p",
}

KEY_ALIASES = {
    "left": "left",
    "right": "right",
    "up": "up",
    "down": "down",
    "space": "space",
    "shift": "shift",
    "ctrl": "ctrl",
    "alt": "alt",
    "enter": "enter",
    "esc": "escape",
    "escape": "escape",
    "tab": "tab",
}


def _norm_key(name: str) -> str:
    name = (name or "").strip().lower()
    if len(name) == 1:
        return name
    return KEY_ALIASES.get(name, name)


# ---------------------------------------------------------------------------
# Low level backends
# ---------------------------------------------------------------------------

try:  # Linux
    from Xlib import X, XK, Xatom, display as _xdisplay  # type: ignore
    from Xlib.ext import xtest as _xtest  # type: ignore

    HAVE_XLIB = True
except Exception:  # pragma: no cover
    HAVE_XLIB = False

try:  # Windows
    import ctypes
    from ctypes import wintypes  # type: ignore

    HAVE_WIN32 = SYSTEM == "Windows"
except Exception:  # pragma: no cover
    HAVE_WIN32 = False

try:  # macOS / all platforms fallback
    from pynput.keyboard import Controller as _PynputController, Key as _PynputKey  # type: ignore

    HAVE_PYNPUT = True
except Exception:  # pragma: no cover
    HAVE_PYNPUT = False


@dataclass
class BackendStatus:
    name: str
    available: bool
    hint: str = ""


def backend_status() -> BackendStatus:
    if SYSTEM in ("Windows", "Darwin"):
        if HAVE_PYNPUT:
            return BackendStatus("pynput", True)
        return BackendStatus("pynput", False, "pip install pynput")
    if HAVE_XLIB:
        return BackendStatus("Xlib/XTest", True)
    if HAVE_PYNPUT:
        return BackendStatus("pynput", True, "works, but X11 installs need the DISPLAY env var")
    return BackendStatus(
        "none",
        False,
        "install python-xlib (pip install python-xlib) on Linux",
    )


class KeySender:
    """Sends key presses through whichever backend this machine supports."""

    def __init__(self, layout: Optional[Dict[str, str]] = None) -> None:
        self.layout = dict(DEFAULT_KEYS)
        if layout:
            for k, v in layout.items():
                if k in self.layout and v:
                    self.layout[k] = _norm_key(str(v))
        self._status = backend_status()
        self._display = None
        self._pynput = None
        self._win_user32 = None
        if self._status.available and self._status.name == "Xlib/XTest":
            try:
                self._display = _xdisplay.Display()
            except Exception as exc:  # pragma: no cover
                self._status = BackendStatus("Xlib/XTest", False, f"cannot open display: {exc}")
        if self._status.available and self._status.name == "pynput":
            try:
                self._pynput = _PynputController()
            except Exception as exc:  # pragma: no cover
                self._status = BackendStatus("pynput", False, str(exc))
        if HAVE_WIN32:
            try:
                self._win_user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            except Exception:  # pragma: no cover
                self._win_user32 = None

    @property
    def available(self) -> bool:
        return self._status.available

    @property
    def status(self) -> BackendStatus:
        return self._status

    # -- X11 ---------------------------------------------------------------
    def _x11_keycode(self, name: str) -> Optional[int]:
        if self._display is None:
            return None
        sym = None
        if len(name) == 1:
            sym = XK.string_to_keysym(name)
        else:
            lookup = {
                "left": "Left",
                "right": "Right",
                "up": "Up",
                "down": "Down",
                "space": "space",
                "shift": "Shift_L",
                "ctrl": "Control_L",
                "alt": "Alt_L",
                "enter": "Return",
                "escape": "Escape",
                "tab": "Tab",
            }
            sym = XK.string_to_keysym(lookup.get(name, name))
        if not sym:
            return None
        code = self._display.keysym_to_keycode(sym)
        return int(code) or None

    def _press_x11(self, name: str, hold: float = 0.012) -> None:
        code = self._x11_keycode(name)
        if not code or self._display is None:
            return
        _xtest.fake_input(self._display, X.KeyPress, code)
        self._display.sync()
        time.sleep(hold)
        _xtest.fake_input(self._display, X.KeyRelease, code)
        self._display.sync()

    # -- Windows -----------------------------------------------------------
    _VK = {
        "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28,
        "space": 0x20, "shift": 0x10, "ctrl": 0x11, "alt": 0x12,
        "enter": 0x0D, "escape": 0x1B, "tab": 0x09,
        "z": 0x5A, "x": 0x58, "c": 0x43, "p": 0x50, "q": 0x51,
    }

    def _press_win32(self, name: str, hold: float = 0.012) -> bool:
        if self._win_user32 is None:
            return False
        vk = self._VK.get(name)
        if vk is None and len(name) == 1:
            vk = ord(name.upper())
        if vk is None:
            return False
        self._win_user32.keybd_event(vk, 0, 0, 0)
        time.sleep(hold)
        self._win_user32.keybd_event(vk, 0, 2, 0)
        return True

    # -- pynput ------------------------------------------------------------
    _PYNPUT_KEYS = {
        "left": "left", "right": "right", "up": "up", "down": "down",
        "space": "space", "shift": "shift", "ctrl": "ctrl", "alt": "alt",
        "enter": "enter", "escape": "esc", "tab": "tab",
    }

    def _press_pynput(self, name: str) -> bool:
        if self._pynput is None:
            return False
        target = self._PYNPUT_KEYS.get(name)
        if target is not None:
            key = getattr(_PynputKey, target, None)
        else:
            key = name
        if key is None:
            return False
        self._pynput.press(key)
        time.sleep(0.01)
        self._pynput.release(key)
        return True

    def swipe_down(self, duration: float = 0.3) -> bool:
        """Drag the mouse downwards over the focused window (mobile-style games)."""
        try:  # X11
            if HAVE_XLIB and self._display is not None:
                from Xlib.ext import xtest as _xt  # type: ignore

                root = self._display.screen().root
                ptr = root.query_pointer()
                x, y = ptr.root_x, ptr.root_y
                _xt.fake_input(self._display, X.MotionNotify, x=x, y=y)
                _xt.fake_input(self._display, X.ButtonPress, 1)
                self._display.sync()
                steps = 14
                for i in range(1, steps + 1):
                    _xt.fake_input(self._display, X.MotionNotify, x=x, y=y + int(160 * i / steps))
                    self._display.sync()
                    time.sleep(duration / steps)
                _xt.fake_input(self._display, X.ButtonRelease, 1)
                self._display.sync()
                return True
        except Exception:
            pass
        try:  # everything else
            from pynput.mouse import Button, Controller as MouseController  # type: ignore

            mouse = MouseController()
            mouse.press(Button.left)
            start = mouse.position
            for i in range(1, 15):
                mouse.position = (start[0], start[1] + int(160 * i / 14))
                time.sleep(duration / 14)
            mouse.release(Button.left)
            return True
        except Exception:
            return False

    # -- public ------------------------------------------------------------
    def press(self, action: str, hold: float = 0.012) -> bool:
        """Press the key bound to ``action`` (``left``, ``hard_drop``...)."""
        if action == "swipe_down":
            return self.swipe_down(hold)
        name = self.layout.get(action, action)
        name = _norm_key(name)
        if self._status.name == "Xlib/XTest" and self._display is not None:
            self._press_x11(name, hold)
            return True
        if HAVE_WIN32 and self._press_win32(name, hold):
            return True
        if self._press_pynput(name):
            return True
        return False


# ---------------------------------------------------------------------------
# Window management
# ---------------------------------------------------------------------------


@dataclass
class WindowInfo:
    title: str
    rect: Rect
    wid: Optional[int] = None
    app: str = ""


def list_windows() -> List[WindowInfo]:
    """Best effort list of visible top-level windows."""
    if SYSTEM == "Windows":
        return _list_windows_win32()
    if SYSTEM == "Darwin":
        return _list_windows_macos()
    return _list_windows_x11()


def _list_windows_x11() -> List[WindowInfo]:
    if not HAVE_XLIB:
        return []
    try:
        disp = _xdisplay.Display()
    except Exception:
        return []
    out: List[WindowInfo] = []
    try:
        root = disp.screen().root
        net_wm_name = disp.intern_atom("_NET_WM_NAME")
        net_client_list = disp.intern_atom("_NET_CLIENT_LIST")
        utf8 = disp.intern_atom("UTF8_STRING")
        prop = root.get_full_property(net_client_list, 0)
        windows = list(prop.value) if prop else []
        if not windows:
            windows = list(root.query_tree().children)
        for wid in windows:
            try:
                win = disp.create_resource_object("window", wid)
                name = ""
                p = win.get_full_property(net_wm_name, utf8)
                if p and p.value:
                    name = p.value.decode("utf-8", "replace") if isinstance(p.value, bytes) else str(p.value)
                if not name:
                    name = win.get_wm_name() or ""
                geo = win.get_geometry()
                abs_pos = win.translate_coords(root, 0, 0)
                attrs = win.get_attributes()
                if attrs.map_state != X.IsViewable:
                    continue
                if geo.width < 120 or geo.height < 120:
                    continue
                out.append(WindowInfo(str(name), Rect(int(abs_pos.x), int(abs_pos.y), geo.width, geo.height), int(wid)))
            except Exception:
                continue
    finally:
        try:
            disp.close()
        except Exception:
            pass
    return out


def _list_windows_win32() -> List[WindowInfo]:
    if not HAVE_WIN32:
        return []
    out: List[WindowInfo] = []
    EnumWindows = ctypes.windll.user32.EnumWindows  # type: ignore[attr-defined]
    IsWindowVisible = ctypes.windll.user32.IsWindowVisible  # type: ignore[attr-defined]
    GetWindowTextW = ctypes.windll.user32.GetWindowTextW  # type: ignore[attr-defined]
    GetWindowRect = ctypes.windll.user32.GetWindowRect  # type: ignore[attr-defined]
    GetWindowThreadProcessId = ctypes.windll.user32.GetWindowThreadProcessId  # type: ignore[attr-defined]
    psapi = ctypes.windll.psapi  # type: ignore[attr-defined]

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)  # type: ignore[misc]
    def _cb(hwnd, _lparam):
        if not IsWindowVisible(hwnd):
            return True
        buf = ctypes.create_unicode_buffer(512)
        GetWindowTextW(hwnd, buf, 512)
        title = buf.value
        if not title:
            return True
        r = wintypes.RECT()
        GetWindowRect(hwnd, ctypes.byref(r))
        w, h = r.right - r.left, r.bottom - r.top
        if w < 120 or h < 120:
            return True
        pid = wintypes.DWORD()
        GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        app = ""
        try:
            hproc = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid.value)  # type: ignore[attr-defined]
            pbuf = ctypes.create_unicode_buffer(512)
            psapi.GetModuleBaseNameW(hproc, None, pbuf, 512)
            app = pbuf.value
            ctypes.windll.kernel32.CloseHandle(hproc)  # type: ignore[attr-defined]
        except Exception:
            pass
        out.append(WindowInfo(title, Rect(r.left, r.top, w, h), int(hwnd), app))
        return True

    EnumWindows(_cb, 0)
    return out


def _list_windows_macos() -> List[WindowInfo]:
    try:
        script = (
            'tell application "System Events" to get {name, position, size} of '
            "every window of (every process whose background only is false)"
        )
        raw = subprocess.run(
            ["osascript", "-e", script], capture_output=True, text=True, timeout=5
        ).stdout
    except Exception:
        return []
    return [] if not raw else []


def find_window(title_hint: str, keywords: Sequence[str] = ()) -> Optional[WindowInfo]:
    """Find the most likely game window by title."""
    hint = (title_hint or "").strip().lower()
    words = [w for w in (keywords or ()) if w]
    candidates = list_windows()
    if not candidates:
        return None
    if hint:
        exact = [w for w in candidates if hint in w.title.lower()]
        if exact:
            exact.sort(key=lambda w: w.rect.w * w.rect.h, reverse=True)
            return exact[0]
    for word in words:
        match = [w for w in candidates if word.lower() in w.title.lower()]
        if match:
            match.sort(key=lambda w: w.rect.w * w.rect.h, reverse=True)
            return match[0]
    return None


def focus_window(info: WindowInfo) -> bool:
    """Bring a window to the foreground so keys go to it."""
    if SYSTEM == "Windows" and HAVE_WIN32:
        try:
            u32 = ctypes.windll.user32  # type: ignore[attr-defined]
            u32.ShowWindow(info.wid, 9)
            u32.SetForegroundWindow(info.wid)
            return True
        except Exception:
            return False
    if SYSTEM == "Linux" and info.wid is not None:
        for cmd in (
            ["wmctrl", "-i", "-a", hex(info.wid)],
            ["xdotool", "windowactivate", str(info.wid)],
            ["xdotool", "windowfocus", str(info.wid)],
        ):
            try:
                res = subprocess.run(cmd, capture_output=True, timeout=3)
                if res.returncode == 0:
                    return True
            except Exception:
                continue
        if HAVE_XLIB:
            try:
                disp = _xdisplay.Display()
                win = disp.create_resource_object("window", info.wid)
                win.set_input_focus(X.RevertToParent, X.CurrentTime)
                win.configure(stack_mode=X.Above)
                disp.sync()
                return True
            except Exception:
                return False
    return False


def active_window() -> Optional[str]:
    """Title of the currently focused window (None when unknown)."""
    if SYSTEM == "Windows" and HAVE_WIN32:
        try:
            hwnd = ctypes.windll.user32.GetForegroundWindow()  # type: ignore[attr-defined]
            buf = ctypes.create_unicode_buffer(512)
            ctypes.windll.user32.GetWindowTextW(hwnd, buf, 512)  # type: ignore[attr-defined]
            return buf.value
        except Exception:
            return None
    if SYSTEM == "Linux":
        for cmd in (["xdotool", "getactivewindow", "getwindowname"],
                    ["xprop", "-root", "_NET_ACTIVE_WINDOW"]):
            try:
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=2)
                if res.returncode == 0 and res.stdout.strip():
                    return res.stdout.strip()
            except Exception:
                continue
        if HAVE_XLIB:
            try:
                disp = _xdisplay.Display()
                root = disp.screen().root
                atom = disp.intern_atom("_NET_ACTIVE_WINDOW")
                prop = root.get_full_property(atom, 0)
                if prop and prop.value:
                    wid = int(prop.value[0])
                    win = disp.create_resource_object("window", wid)
                    return str(win.get_wm_name() or "")
            except Exception:
                return None
    return None


def hide_self_from_x11(wid: Optional[int]) -> bool:
    """Mark this program's window as a dock/utility window on X11.

    This keeps the overlay out of the task bar and (with most window managers)
    out of the way of "activate window" requests from the game.
    """
    if SYSTEM != "Linux" or wid is None or not HAVE_XLIB:
        return False
    try:
        disp = _xdisplay.Display()
        win = disp.create_resource_object("window", int(wid))
        wtype = disp.intern_atom("_NET_WM_WINDOW_TYPE")
        utility = disp.intern_atom("_NET_WM_WINDOW_TYPE_UTILITY")
        win.change_property(wtype, Xatom.ATOM, 32, [utility])
        disp.sync()
        return True
    except Exception:
        return False

