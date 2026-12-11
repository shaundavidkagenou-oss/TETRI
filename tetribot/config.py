"""Settings that survive restarts (``~/.tetribot/config.json``)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from .keys import DEFAULT_KEYS
from . vision import Rect

APP_DIR = Path.home() / ".tetribot"
CONFIG_PATH = APP_DIR / "config.json"

DEFAULT_CONFIG: Dict[str, Any] = {
    "version": 1,
    "board_rect": None,               # [x, y, w, h] in screen pixels
    "rows": 20,
    "cols": 10,
    "background": None,               # list of [r, g, b]
    "tolerance": 42.0,
    "probe": 1.0,                     # shrink each cell before sampling (ghosts)
    "level": "mid",
    "keys": dict(DEFAULT_KEYS),
    "window_title": "",               # substring of the game window title
    "window_keywords": ["tetris", "tetri", "tetr.io", "jstris", "block"],
    "auto_focus": True,
    "raise_window": False,            # never steal focus unless asked
    "topmost": True,
    "overlay_alpha": 0.22,
    "overlay_geometry": "460x300+80+80",
    "overlay_scale": 1.35,            # board preview size multiplier
    "show_debug_grid": False,
    "capture_rate": 60,
    "prefer_mss": False,              # Wayland/locked-down compositors often need the Pillow path               # target reads per second
}


def ensure_dir() -> None:
    APP_DIR.mkdir(parents=True, exist_ok=True)


def load(path: Optional[Path] = None) -> Dict[str, Any]:
    path = path or CONFIG_PATH
    data = dict(DEFAULT_CONFIG)
    try:
        if path.exists():
            with open(path, "r", encoding="utf-8") as fh:
                stored = json.load(fh)
            if isinstance(stored, dict):
                for key, value in stored.items():
                    if key in DEFAULT_CONFIG:
                        data[key] = value
                    else:
                        data[key] = value
                if isinstance(stored.get("keys"), dict):
                    merged = dict(DEFAULT_KEYS)
                    merged.update({k: v for k, v in stored["keys"].items() if v})
                    data["keys"] = merged
    except Exception:
        pass
    return data


def save(data: Dict[str, Any], path: Optional[Path] = None) -> bool:
    path = path or CONFIG_PATH
    try:
        ensure_dir()
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, sort_keys=True)
        os.replace(tmp, path)
        return True
    except Exception:
        return False


def board_rect(data: Dict[str, Any]) -> Optional[Rect]:
    raw = data.get("board_rect")
    if not raw:
        return None
    try:
        rect = Rect.from_list(raw)
    except Exception:
        return None
    return rect if rect.is_valid() else None


def background(data: Dict[str, Any]) -> Optional[List[List[int]]]:
    raw = data.get("background")
    if not raw:
        return None
    try:
        return [[int(v) for v in color[:3]] for color in raw]
    except Exception:
        return None
