"""Pure geometry helpers for the overlay window (no Tk imports).

Keeping this separate means the resize/move maths can be unit tested without a
display, and the overlay class only has to deal with widgets.
"""

from __future__ import annotations

from typing import Optional, Tuple

from ..vision import Rect

#: Every resize handle: name -> (affects left edge, affects top edge)
EDGES = {
    "n": (False, True),
    "s": (False, False),
    "w": (True, False),
    "e": (False, False),
    "nw": (True, True),
    "ne": (False, True),
    "sw": (True, False),
    "se": (False, False),
}

CURSORS = {
    "n": "sb_v_double_arrow",
    "s": "sb_v_double_arrow",
    "w": "sb_h_double_arrow",
    "e": "sb_h_double_arrow",
    "nw": "top_left_corner",
    "ne": "top_right_corner",
    "sw": "bottom_left_corner",
    "se": "bottom_right_corner",
    "move": "fleur",
}

LEFT_EDGES = {"w", "nw", "sw"}
TOP_EDGES = {"n", "nw", "ne"}
RIGHT_EDGES = {"e", "ne", "se"}
BOTTOM_EDGES = {"s", "sw", "se"}


def hit_edge(x: int, y: int, w: int, h: int, grip: int = 7) -> str:
    """Which handle is under the pointer?  ``move`` for the interior."""
    left = x <= grip
    right = x >= w - grip
    top = y <= grip
    bottom = y >= h - grip
    if top and left:
        return "nw"
    if top and right:
        return "ne"
    if bottom and left:
        return "sw"
    if bottom and right:
        return "se"
    if top:
        return "n"
    if bottom:
        return "s"
    if left:
        return "w"
    if right:
        return "e"
    return "move"


def resize_rect(
    rect: Rect,
    mode: str,
    dx: int,
    dy: int,
    min_w: int = 380,
    min_h: int = 260,
) -> Rect:
    """Apply a drag of ``(dx, dy)`` to ``rect`` in the direction of ``mode``."""
    x, y, w, h = rect.x, rect.y, rect.w, rect.h
    if mode in LEFT_EDGES:
        w = max(min_w, rect.w - dx)
        x = rect.x + (rect.w - w)
    elif mode in RIGHT_EDGES:
        w = max(min_w, rect.w + dx)
    if mode in TOP_EDGES:
        h = max(min_h, rect.h - dy)
        y = rect.y + (rect.h - h)
    elif mode in BOTTOM_EDGES:
        h = max(min_h, rect.h + dy)
    if mode in ("n", "s"):
        x = rect.x
    if mode in ("w", "e"):
        y = rect.y
    if mode == "move":
        return Rect(rect.x + dx, rect.y + dy, rect.w, rect.h)
    if min_w > 0 and w == min_w:
        x = rect.x + rect.w - min_w  # keep the opposite edge anchored
    if min_h > 0 and h == min_h:
        y = rect.y + rect.h - min_h
    return Rect(int(x), int(y), int(w), int(h))


def board_rect_from_window(
    x: int,
    y: int,
    w: int,
    h: int,
    padding: Tuple[int, int] = (0, 0),
    scale: float = 1.0,
) -> Rect:
    """The screen rectangle the bot should look at for a window geometry.

    ``scale`` converts Tk logical pixels into screen pixels (HiDPI displays),
    and it is clamped so the selection can never extend past the window.
    """
    px, py = padding
    sx = w / scale if scale > 1.0 else w
    sy = h / scale if scale > 1.0 else h
    return Rect(int(x + px), int(y + py), max(20, int(round(sx))), max(20, int(round(sy))))


def clamp_rect(rect: Rect, bounds: Rect) -> Rect:
    """Keep ``rect`` inside ``bounds`` (used when restoring a saved overlay)."""
    w = min(rect.w, bounds.w)
    h = min(rect.h, bounds.h)
    x = min(max(rect.x, bounds.x), bounds.x + bounds.w - w)
    y = min(max(rect.y, bounds.y), bounds.y + bounds.h - h)
    return Rect(int(x), int(y), int(w), int(h))


def compact_bar_rect(
    board: Rect,
    screen: Rect,
    size: Tuple[int, int] = (340, 46),
    gap: int = 6,
    padding: int = 4,
) -> Rect:
    """A small bar that sits *outside* the playfield rectangle.

    The overlay must never cover the board it is playing: prefer above, then
    below, then to the right, and finally snap inside the screen.
    """
    w, h = size
    candidates = [
        Rect(board.x, board.y - h - gap, w, h),                       # above
        Rect(board.x, board.bottom + gap, w, h),                      # below
        Rect(board.right + gap, board.y, w, h),                       # right
        Rect(board.x - w - gap, board.y, w, h),                       # left
    ]
    for cand in candidates:
        if (
            cand.x >= screen.x
            and cand.y >= screen.y
            and cand.right <= screen.right
            and cand.bottom <= screen.bottom
        ):
            return cand
    return clamp_rect(candidates[0], screen.inset(padding, padding, padding, padding))


def geometry_string(rect: Rect) -> str:
    return f"{rect.w}x{rect.h}+{rect.x}+{rect.y}"


def parse_geometry(value: str) -> Optional[Rect]:
    """Parse ``WxH+X+Y`` (Tk's own geometry format)."""
    try:
        size, x, y = value.replace("-", "+-").split("+")
        w, h = size.lower().split("x")
        return Rect(int(x), int(y), int(w), int(h))
    except Exception:
        return None
