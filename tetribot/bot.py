"""The controller thread: see the board, decide, press keys.

The :class:`TetrisBot` is deliberately UI agnostic - the overlay calls
:meth:`TetrisBot.start` / :meth:`TetrisBot.stop` and reads
:attr:`TetrisBot.stats` for the HUD.  All state lives behind a lock so the Tk
thread can poll it safely.
"""

from __future__ import annotations

import platform
import random
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from . import engine as E
from . import vision as V
from .capture import Capture
from .keys import KeySender, WindowInfo, active_window, find_window, focus_window
from .vision import Observation, Rect

SYSTEM = platform.system()


@dataclass
class BotStats:
    """Snapshot of what the bot is doing (read by the overlay)."""

    running: bool = False
    status: str = "idle"
    level: str = "mid"
    pieces: int = 0
    lines: int = 0
    fps: float = 0.0
    danger: float = 0.0
    last_piece: str = ""
    last_move: str = ""
    keys_sent: int = 0
    focus_ok: bool = False
    active_title: str = ""
    error: str = ""

    def as_dict(self) -> Dict[str, object]:
        return dict(self.__dict__)


class BotConfigView:
    """The handful of settings the bot actually needs."""

    def __init__(
        self,
        board_rect: Rect,
        level: str = "mid",
        keys: Optional[Dict[str, str]] = None,
        rows: int = 20,
        cols: int = 10,
        background: Optional[List[Tuple[int, int, int]]] = None,
        tolerance: float = 42.0,
        probe: float = 1.0,
        window_title: str = "",
        window_keywords: Optional[List[str]] = None,
        auto_focus: bool = True,
        capture_rate: int = 60,
    ) -> None:
        self.board_rect = board_rect
        self.level = level
        self.keys = dict(keys or {})
        self.rows = rows
        self.cols = cols
        self.background = background
        self.tolerance = tolerance
        self.probe = probe
        self.window_title = window_title
        self.window_keywords = list(window_keywords or [])
        self.auto_focus = auto_focus
        self.capture_rate = max(5, min(240, int(capture_rate)))


class TetrisBot:
    """Plays Tetris through the keyboard of the game window."""

    def __init__(
        self,
        config: BotConfigView,
        *,
        capture: Optional[Capture] = None,
        keys: Optional[KeySender] = None,
        log=print,
    ) -> None:
        self.config = config
        self.capture = capture or Capture()
        self.key_sender = keys or KeySender(config.keys)
        self.level = E.get_level(config.level)
        self.reader = V.BoardReader(
            V.ReaderSettings(
                rows=config.rows,
                cols=config.cols,
                background=config.background or [(0, 0, 0)],
                tolerance=config.tolerance,
                probe=config.probe,
            )
        )
        self.rng = random.Random()
        self.log = log

        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._stats = BotStats(level=config.level)
        self._game_window: Optional[WindowInfo] = None
        self._background: Optional[List[Tuple[int, int, int]]] = config.background
        self._hold_letter: Optional[str] = None
        self._last_played_signatures: List[Tuple[Cell, ...]] = []

    # -- public API --------------------------------------------------------
    @property
    def stats(self) -> BotStats:
        with self._lock:
            return BotStats(**self._stats.__dict__)

    @property
    def window(self) -> Optional[WindowInfo]:
        return self._game_window

    @property
    def background(self) -> Optional[List[Tuple[int, int, int]]]:
        return self._background

    def calibrate_background(self) -> Optional[List[Tuple[int, int, int]]]:
        """Sample an (ideally empty) board and remember its colours."""
        shot = self.capture.grab(self.config.board_rect)
        if shot is None:
            return None
        colors = V.estimate_background(shot, self.config.rows, self.config.cols)
        self._background = [tuple(int(v) for v in c) for c in colors]  # type: ignore[misc]
        self.reader.settings.background = list(self._background)
        return self._background

    def set_level(self, level: str) -> None:
        self.config.level = level
        self.level = E.get_level(level)
        self._set(level=self.level.key)

    def attach_window(self) -> Optional[WindowInfo]:
        info = find_window(self.config.window_title, self.config.window_keywords)
        self._game_window = info
        return info

    def start(self) -> bool:
        if self._thread and self._thread.is_alive():
            return True
        if not self.key_sender.available:
            self._set(
                error=f"key backend unavailable: {self.key_sender.status.hint}",
                status="error",
            )
            return False
        if not self._background:
            self.calibrate_background()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="tetribot-bot", daemon=True)
        self._thread.start()
        return True

    def stop(self, wait: float = 2.0) -> None:
        self._stop.set()
        thread = self._thread
        if thread and thread.is_alive():
            thread.join(timeout=wait)
        self._thread = None
        self._set(running=False, status="stopped", fps=0.0)

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    # -- helpers -----------------------------------------------------------
    def _set(self, **kwargs) -> None:
        with self._lock:
            for key, value in kwargs.items():
                setattr(self._stats, key, value)

    def _bump(self, **kwargs) -> None:
        with self._lock:
            for key, value in kwargs.items():
                setattr(self._stats, key, getattr(self._stats, key) + value)

    def _read(self) -> Optional[Observation]:
        shot = self.capture.grab(self.config.board_rect)
        if shot is None:
            self._set(error="screen capture failed", status="capture error")
            return None
        return self.reader.read(shot, self.config.board_rect)

    def _ensure_focus(self) -> bool:
        title = active_window() or ""
        self._set(active_title=title[:60])
        if self._game_window is not None and self._game_window.title[:20].lower() in title.lower():
            self._set(focus_ok=True)
            return True
        if self._game_window is None:
            self.attach_window()
        if self._game_window is None:
            self._set(focus_ok=False)
            return True  # keep going: fullscreen games are often not listable
        if self.config.auto_focus:
            ok = focus_window(self._game_window)
            self._set(focus_ok=ok)
            return ok
        self._set(focus_ok=False)
        return True

    def _press(self, action: str) -> bool:
        ok = self.key_sender.press(action)
        if ok:
            self._bump(keys_sent=1)
        return ok

    # -- main loop ---------------------------------------------------------
    def _run(self) -> None:
        self._set(running=True, status="playing", error="")
        delay = 1.0 / self.config.capture_rate
        frames = 0
        fps_t0 = time.time()
        piece_key: Optional[Tuple[Cell, ...]] = None
        idle_reads = 0

        while not self._stop.is_set():
            loop_start = time.time()
            self._ensure_focus()
            obs = self._read()
            if obs is not None:
                frames += 1
                now = time.time()
                if now - fps_t0 >= 0.5:
                    self._set(fps=frames / (now - fps_t0))
                    frames = 0
                    fps_t0 = now

                piece = obs.piece
                if piece is not None and piece.letter != "?":
                    self._set(danger=round(E.board_danger(obs.split.stack), 3), status="playing")
                    key = (piece.letter, piece.min_x, piece.top, piece.signature)
                    if key != piece_key:
                        piece_key = key
                        self._play_piece(obs, piece)
                    idle_reads = 0
                else:
                    idle_reads += 1
                    if idle_reads > 30:
                        piece_key = None  # board changed / next piece coming
                    self._set(status="waiting for a piece")
            if self._stop.wait(delay):
                break
            if time.time() - loop_start > delay * 6:
                time.sleep(0.01)
        self._set(running=False, status="stopped", fps=0.0)

    # -- one piece ---------------------------------------------------------
    def _play_piece(self, obs: Observation, piece: "V.PieceView") -> None:
        level = self.level
        stack = obs.split.stack
        letter = piece.letter
        hold_letter = self._hold_letter if self._hold_letter != letter else None

        turn = E.choose_turn(
            stack,
            letter,
            level,
            self.rng,
            current_signature=piece.signature,
            hold_letter=hold_letter,
            hold_available=level.use_hold,
        )
        if turn is None:
            self._set(status="no valid move (topped out?)")
            return

        # Thinking time (this is most of what makes a level feel human).
        if self._stop.wait(self.rng.uniform(*level.think)):
            return

        play_letter = letter
        cells = piece.cells
        target = turn.placement

        if turn.use_hold and hold_letter:
            self._press("swap")
            with self._lock:
                self._stats.last_move = f"hold -> {hold_letter}"
            time.sleep(max(0.03, self.rng.uniform(*level.key_delay)))
            new_piece = self._wait_for_piece(exclude_signature=piece.signature, timeout=0.8)
            if new_piece is None or new_piece.letter == "?":
                self._set(status="hold did not register")
                return
            play_letter = new_piece.letter
            cells = new_piece.cells
            play_obs = self._read()
            if play_obs is not None:
                stack = play_obs.split.stack
            # Re-plan: the held piece now has to go where the turn wanted it.
            turn2 = E.choose_turn(
                stack,
                play_letter,
                level,
                self.rng,
                current_signature=new_piece.signature,
                hold_available=False,
            )
            if turn2 is None:
                self._set(status="no move after hold")
                return
            target = turn2.placement
            turn = turn2
            self._hold_letter = letter

        plan = E.simulate_path(
            stack,
            cells,
            target.signature,
            target.min_x,
        )
        if plan is None:
            # Fall back to a simple rotate + slide, then hope the hard drop lands.
            plan = ["rotate_cw"] * turn.rotations
            dx = target.min_x - piece.min_x
            plan += ["right"] * max(0, dx) + ["left"] * max(0, -dx)
            self._set(status="no clean path, improvised")

        self._send_actions(plan, level)

        with self._lock:
            self._stats.pieces += 1
            self._stats.lines += turn.cleared
            self._stats.last_piece = play_letter
            self._stats.last_move = (
                f"{play_letter} x{target.min_x} r{turn.rotations} "
                f"{'+%d' % turn.cleared if turn.cleared else ''}"
            ).strip()
            self._stats.status = "playing"
        self._last_played_signatures.append(piece.signature)
        del self._last_played_signatures[:-6]

    def _send_actions(self, actions: List[str], level: E.Level) -> None:
        for action in actions:
            if self._stop.is_set():
                return
            self._press(action)
            time.sleep(self.rng.uniform(*level.key_delay))
        self._press("hard_drop")

    def _wait_for_piece(
        self, exclude_signature: Optional[Tuple[Cell, ...]] = None, timeout: float = 0.8
    ) -> Optional["V.PieceView"]:
        deadline = time.time() + timeout
        while time.time() < deadline and not self._stop.is_set():
            obs = self._read()
            if obs and obs.piece and obs.piece.signature != exclude_signature:
                return obs.piece
            time.sleep(0.02)
        return None

    # -- one shot helpers (doctor / tests) ---------------------------------
    def preview(self) -> Optional[Observation]:
        return self._read()

    def plan_once(self) -> Optional[E.Turn]:
        obs = self._read()
        if obs is None or obs.piece is None or obs.piece.letter == "?":
            return None
        return E.choose_turn(
            obs.split.stack,
            obs.piece.letter,
            self.level,
            self.rng,
            current_signature=obs.piece.signature,
            hold_available=self.level.use_hold,
        )


Cell = Tuple[int, int]


def describe_stats(stats: BotStats) -> str:
    return (
        f"status={stats.status} level={stats.level} pieces={stats.pieces} "
        f"lines={stats.lines} fps={stats.fps:.1f} keys={stats.keys_sent} "
        f"danger={stats.danger:.2f} focus={'yes' if stats.focus_ok else 'no'}"
    )
