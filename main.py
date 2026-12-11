#!/usr/bin/env python3
"""TETRI Bot - a transparent overlay that plays Tetris for you.

Run it with no arguments to open the overlay::

    python main.py

Then: drag the green frame over the playfield, pick a level, press
*Auto-calibrate colours* while the board is empty, hit **Save**, and finally
**Start bot** (the overlay gets out of the way by staying on top but the bot
focuses the game window for you).

Other useful modes::

    python main.py --doctor        # check screen capture, keys, tkinter
    python main.py --detect        # print the game window + detected board rect
    python main.py --simulate      # play games in memory, no screen needed
    python main.py --level legend  # start with a level preselected

Levels
------
noob     slow and clumsy, blunders a lot
mid      decent heuristics, very beatable
pro      strong play with hold-piece support
legend   perfect play, hardened against every next piece - it does not lose
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List, Optional


def _die(message: str, code: int = 2) -> int:
    print(f"error: {message}", file=sys.stderr)
    return code


def doctor() -> int:
    """Print a report about everything the overlay needs."""
    ok = True
    print("TETRI Bot doctor")
    print("-" * 52)
    print(f"python          : {sys.version.split()[0]} ({sys.platform})")

    try:
        import numpy

        print(f"numpy           : {numpy.__version__}")
    except Exception as exc:
        ok = False
        print(f"numpy           : MISSING ({exc}) -> pip install numpy")

    try:
        import PIL

        print(f"pillow          : {PIL.__version__}")
    except Exception as exc:
        ok = False
        print(f"pillow          : MISSING ({exc}) -> pip install pillow")

    try:
        import tkinter

        print(f"tkinter         : {tkinter.TkVersion}")
    except Exception as exc:
        ok = False
        print(f"tkinter         : MISSING ({exc})")
        print("                  Windows/macOS: reinstall Python with Tcl/Tk")
        print("                  Debian/Ubuntu: sudo apt install python3-tk")

    from tetribot.capture import HAVE_MSS, probe
    from tetribot.keys import backend_status

    print(f"mss             : {'yes' if HAVE_MSS else 'no (using Pillow, slower)'}")
    captured, message = probe()
    print(f"screen capture  : {'OK   ' if captured else 'FAIL '} {message}")
    ok = ok and captured

    status = backend_status()
    print(f"key backend     : {'OK   ' if status.available else 'FAIL '} {status.name} {status.hint}")
    ok = ok and status.available

    from tetribot import keys as K

    windows = K.list_windows()
    print(f"windows visible : {len(windows)}")
    for w in windows[:12]:
        mark = " (this overlay)" if K.looks_like_self(w.title) else ""
        print(f"   - {w.title[:50]!r} {w.rect.w}x{w.rect.h} at {w.rect.x},{w.rect.y}{mark}")

    from tetribot import config as cfg

    data = cfg.load()
    target = K.find_window(str(data.get("window_title") or ""),
                           list(data.get("window_keywords") or []))
    if target is None:
        print("key target      : none found - the bot will just type into whatever "
              "has the keyboard")
    else:
        print(f"key target      : {target.title[:50]!r} (wid={target.wid})")
    active = K.active_window()
    print(f"focused window  : {active[:50]!r}" if active else "focused window  : unknown")
    rect = cfg.board_rect(data)
    if rect is not None:
        overlay = active or ""
        inside = (
            "yes - the overlay would screenshot itself!"
            if K.looks_like_self(overlay)
            else "no"
        )
        print(f"saved board rect: {rect.w}x{rect.h} at {rect.x},{rect.y}")
        print(f"  overlay on top: {inside}")

    print(f"config file     : {cfg.CONFIG_PATH} ({'exists' if cfg.CONFIG_PATH.exists() else 'not saved yet'})")
    print("-" * 52)
    print("ready" if ok else "some checks failed - see above")
    return 0 if ok else 1


def detect(window_title: str = "", keywords: Optional[List[str]] = None) -> int:
    from tetribot import config as cfg
    from tetribot.capture import Capture
    from tetribot.keys import find_window
    from tetribot.ui.detect import detect_board_rect, snap_to_window

    data = cfg.load()
    keywords = keywords or list(data.get("window_keywords") or [])
    info = find_window(window_title or str(data.get("window_title") or ""), keywords)
    cap = Capture()
    if info is None:
        print("no game window found; pass --window-title \"...\" to help")
        shot = cap.grab_full()
    else:
        print(f"window: {info.title!r} {info.rect.w}x{info.rect.h} at {info.rect.x},{info.rect.y}")
        shot = cap.grab(info.rect)
    if shot is None:
        return _die("screen capture failed")
    det = detect_board_rect(shot, int(data.get("rows", 20)), int(data.get("cols", 10)))
    if det is None:
        print("board not detected - drag the overlay by hand instead")
        return 1
    rect = det.rect
    if info is not None:
        rect = snap_to_window(info.rect, rect)
    print(f"board : {rect.w}x{rect.h} at {rect.x},{rect.y}  (confidence {det.confidence:.2f})")
    data["board_rect"] = rect.to_list()
    if info is not None:
        data["window_title"] = info.title
    cfg.save(data)
    print(f"saved to {cfg.CONFIG_PATH}")
    return 0


def simulate(level: str, games: int, pieces: int) -> int:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
    from simulate import main as sim_main  # type: ignore

    args = ["--level", level, "--games", str(games), "--pieces", str(pieces)]
    return sim_main(args)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="tetri-bot",
        description="Transparent overlay bot that plays Tetris through key presses.",
    )
    parser.add_argument("--doctor", action="store_true", help="check the environment")
    parser.add_argument("--detect", action="store_true", help="find the game window + board")
    parser.add_argument("--window-title", default="", help="substring of the game window title")
    parser.add_argument("--keywords", default="", help="comma separated window title keywords")
    parser.add_argument(
        "--simulate",
        nargs="?",
        const="all",
        default=None,
        metavar="LEVEL",
        help="play games in memory (all|noob|mid|pro|legend)",
    )
    parser.add_argument("--sim-games", type=int, default=3)
    parser.add_argument("--sim-pieces", type=int, default=300)
    parser.add_argument("--level", default="", choices=["", *"noob mid pro legend".split()])
    parser.add_argument("--alpha", type=float, default=0.0, help="overlay opacity 0.2 - 1.0")
    parser.add_argument("--rows", type=int, default=0, help="board rows (default 20)")
    parser.add_argument("--cols", type=int, default=0, help="board cols (default 10)")
    args = parser.parse_args(argv)

    import importlib

    for module in ("numpy", "PIL.Image"):
        try:
            importlib.import_module(module)
        except Exception as exc:
            return _die(f"missing dependency {module}: {exc}. Run: pip install -r requirements.txt")

    if args.doctor:
        return doctor()
    if args.detect:
        keywords = [k.strip() for k in args.keywords.split(",") if k.strip()]
        return detect(args.window_title, keywords or None)
    if args.simulate:
        return simulate(args.simulate, args.sim_games, args.sim_pieces)

    from tetribot import config as cfg

    settings = cfg.load()
    if args.window_title:
        settings["window_title"] = args.window_title
    if args.level:
        settings["level"] = args.level
    if args.alpha:
        settings["overlay_alpha"] = max(0.2, min(1.0, args.alpha))
    if args.rows:
        settings["rows"] = args.rows
    if args.cols:
        settings["cols"] = args.cols

    try:
        from tetribot.overlay import run
    except ImportError as exc:
        return _die(
            f"{exc}\nThe overlay needs tkinter (python3-tk on Debian/Ubuntu) "
            "and Pillow (pip install pillow)."
        )
    try:
        return run(settings)
    except Exception as exc:  # pragma: no cover - GUI failure path
        import traceback

        traceback.print_exc()
        return _die(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
