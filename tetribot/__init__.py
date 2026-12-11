"""TETRI Bot - an on-screen overlay bot that plays Tetris for you.

The package is split into small, individually testable pieces:

* :mod:`tetribot.engine`  - tetromino maths, board metrics and the four AI levels.
* :mod:`tetribot.vision`  - turns a screenshot into a board grid + active piece.
* :mod:`tetribot.capture` - fast screen grabbing (mss, with a Pillow fallback).
* :mod:`tetribot.keys`    - key presses / window focus helpers per platform.
* :mod:`tetribot.config`  - JSON settings handling.
* :mod:`tetribot.bot`     - the controller thread that ties vision + engine + keys.
* :mod:`tetribot.overlay` - the transparent, resizable Tk overlay window.
"""

__version__ = "1.0.0"
__all__ = ["engine", "vision", "capture", "keys", "config", "bot", "overlay"]
