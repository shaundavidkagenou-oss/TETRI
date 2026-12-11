"""A fake Tetris game used by the end-to-end tests.

It renders a playfield to a PIL image exactly like a real game would (flat
background, coloured blocks) and applies key presses with the same rules real
Tetris uses: sideways moves, clockwise rotation with kicks, soft drop and a hard
drop that locks the piece.  That lets the whole bot pipeline - screenshot ->
vision -> engine -> key presses - be tested without a display or a game.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

from tetribot import engine as E
from tetribot.vision import Rect


class FakeKeys:
    """Stands in for :class:`tetribot.keys.KeySender`."""

    def __init__(self, game: "FakeTetris") -> None:
        self.game = game
        self.pressed: List[str] = []
        self.available = True

    @property
    def status(self):
        class _S:
            name = "fake"
            available = True
            hint = ""

        return _S()

    def press(self, action: str, hold: float = 0.0) -> bool:
        self.pressed.append(action)
        self.game.press(action)
        return True


class FakeCapture:
    """Returns the fake game's current frame for any rectangle."""

    def __init__(self, game: "FakeTetris") -> None:
        self.game = game

    def grab(self, rect: Rect) -> Optional[Image.Image]:
        return self.game.render()

    def grab_full(self) -> Optional[Image.Image]:
        return self.game.render()

    def virtual_screen(self) -> Rect:
        return Rect(0, 0, self.game.width, self.game.height)


@dataclass
class FakeTetris:
    """A tiny but faithful Tetris engine with rendering."""

    rows: int = 20
    cols: int = 10
    cell: int = 16
    seed: int = 0
    rng: random.Random = field(init=False)
    board: np.ndarray = field(init=False)
    piece: str = ""
    cells: Tuple[Tuple[int, int], ...] = ()
    state: int = 0
    lines: int = 0
    pieces: int = 0
    game_over: bool = False
    bag: List[str] = field(default_factory=list)
    next_piece: str = ""

    def __post_init__(self) -> None:
        self.rng = random.Random(self.seed)
        self.board = E.empty_board(self.rows, self.cols)
        self.next_piece = self._take_from_bag()
        self._spawn()

    # -- piece management ---------------------------------------------------
    def _take_from_bag(self) -> str:
        if not self.bag:
            self.bag = list(E.PIECES)
            self.rng.shuffle(self.bag)
        return self.bag.pop()

    def _spawn(self) -> None:
        self.piece = self.next_piece
        self.next_piece = self._take_from_bag()
        shape = E.normalize(E.states(self.piece)[0])
        self.state = 0
        self.cells = tuple(sorted((x + 3, y) for x, y in shape))
        if not E._fits(self.board, self.cells):
            self.game_over = True

    def _extend(self) -> np.ndarray:
        """A copy of the board with a few empty rows above (spawn space)."""
        return np.vstack([np.zeros((6, self.cols), dtype=bool), self.board])

    def _fits(self, cells: Sequence[Tuple[int, int]]) -> bool:
        board = self._extend()
        return E._fits(board, [(x, y + 6) for x, y in cells])

    def _apply_gravity(self) -> bool:
        moved = tuple(sorted((x, y + 1) for x, y in self.cells))
        if self._fits(moved):
            self.cells = moved
            return True
        return False

    # -- input --------------------------------------------------------------
    def press(self, action: str) -> None:
        if self.game_over:
            return
        if action == "left":
            moved = tuple(sorted((x - 1, y) for x, y in self.cells))
            if self._fits(moved):
                self.cells = moved
        elif action == "right":
            moved = tuple(sorted((x + 1, y) for x, y in self.cells))
            if self._fits(moved):
                self.cells = moved
        elif action == "soft_drop":
            self._apply_gravity()
        elif action == "rotate_cw":
            self._rotate()
        elif action in ("hard_drop", "space"):
            while self._apply_gravity():
                pass
            self._lock()

    def _rotate(self) -> None:
        rotated = E.rotate_about(self.cells)
        if rotated is None:
            return
        for dx, dy in ((0, 0), (-1, 0), (1, 0), (-2, 0), (2, 0), (0, -1), (-1, -1), (1, -1)):
            cand = tuple(sorted((x + dx, y + dy) for x, y in rotated))
            if self._fits(cand):
                self.cells = cand
                return

    def tick(self) -> None:
        """Let gravity pull the piece one row (a real game's fall timer)."""
        if self.game_over:
            return
        if not self._apply_gravity():
            self._lock()

    def visible_cells(self) -> Tuple[Tuple[int, int], ...]:
        """The part of the active piece that is on screen right now."""
        return tuple(sorted((x, y) for x, y in self.cells if 0 <= y < self.rows))

    def _lock(self) -> None:
        board = self.board
        for x, y in self.cells:
            if 0 <= y < self.rows:
                board[y, x] = True
        cleared, self.board = E.clear_lines(board)
        self.lines += cleared
        self.pieces += 1
        self._spawn()

    # -- rendering ----------------------------------------------------------
    @property
    def width(self) -> int:
        return self.cols * self.cell

    @property
    def height(self) -> int:
        return self.rows * self.cell

    def render(self) -> Image.Image:
        img = Image.new("RGB", (self.width, self.height), (20, 22, 30))
        d = ImageDraw.Draw(img)
        # board border so the frame is visible
        d.rectangle([0, 0, self.width - 1, self.height - 1], outline=(70, 74, 90))
        for r in range(self.rows):
            for c in range(self.cols):
                if self.board[r, c]:
                    self._block(d, c, r, (200, 70, 70))
        if not self.game_over:
            for c, r in self.visible_cells():
                self._block(d, c, r, (90, 190, 240))
        return img

    def _block(self, d: ImageDraw.ImageDraw, c: int, r: int, color) -> None:
        x0, y0 = c * self.cell, r * self.cell
        # Blocks cover most of the cell and leave a thin grid line, like real
        # Tetris skins do.  The sprite has a highlight band to look pretty.
        d.rectangle(
            [x0 + 1, y0 + 1, x0 + self.cell - 2, y0 + self.cell - 2], fill=color
        )
        d.rectangle(
            [x0 + 2, y0 + 2, x0 + self.cell - 3, y0 + 2],
            fill=tuple(min(255, c + 45) for c in color),
        )


def play_with_keys(game: FakeTetris, level: str, max_pieces: int = 30) -> FakeTetris:
    """Drive a fake game the way :class:`tetribot.bot.TetrisBot` would."""
    keys = FakeKeys(game)
    from tetribot.capture import DummyCapture
    from tetribot.bot import BotConfigView, TetrisBot

    bot = TetrisBot(
        BotConfigView(
            board_rect=Rect(0, 0, game.width, game.height),
            level=level,
            background=[(20, 22, 30)],
        ),
        capture=DummyCapture(game.render()),
        keys=keys,  # type: ignore[arg-type]
    )
    from tetribot import vision as V

    reader = V.BoardReader(V.ReaderSettings(background=[(20, 22, 30)]))

    guard = 0
    while game.pieces < max_pieces and not game.game_over and guard < max_pieces * 20:
        guard += 1
        obs = reader.read(game.render())
        piece = obs.piece
        if piece is None or piece.letter == "?":
            game.tick()
            continue
        turn = E.choose_turn(
            obs.split.stack,
            piece.letter,
            E.get_level(level),
            random.Random(guard),
            current_signature=piece.signature,
        )
        if turn is None:
            break
        actions = E.simulate_path(obs.split.stack, piece.cells, turn.placement.signature,
                                  turn.placement.min_x)
        for action in actions or []:
            game.press(action)
        game.press("hard_drop")
        bot  # keep the reference alive for clarity
    return game
