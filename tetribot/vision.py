"""Read a Tetris playfield off the screen.

Everything here works on a plain ``PIL.Image`` of the playfield region, so it
can be unit tested with synthetic screenshots (see ``tests/test_vision.py``).

Pipeline
--------
1. :func:`sample_cells` - cut the image into ``rows x cols`` cells and average
   the colour of a small patch in the middle of every cell.
2. :func:`estimate_background` - guess the colour(s) of an empty cell (best done
   at calibration time, when the board is still empty).
3. :class:`BoardReader` - turns a screenshot into an :class:`Observation`
   (occupancy grid + per cell colours + the active piece).
4. :func:`split_piece` - separates the settled stack from the falling piece by
   looking for 4-cell groups that are not connected to the floor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from . import engine as E

RGB = Tuple[int, int, int]
Cell = Tuple[int, int]


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Rect:
    """An axis aligned rectangle in screen pixels."""

    x: int
    y: int
    w: int
    h: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "w", int(self.w))
        object.__setattr__(self, "h", int(self.h))
        object.__setattr__(self, "x", int(self.x))
        object.__setattr__(self, "y", int(self.y))

    @property
    def right(self) -> int:
        return self.x + self.w

    @property
    def bottom(self) -> int:
        return self.y + self.h

    def inset(self, left: int = 0, top: int = 0, right: int = 0, bottom: int = 0) -> "Rect":
        return Rect(self.x + left, self.y + top, self.w - left - right, self.h - top - bottom)

    def inset_ratio(self, left: float, top: float, right: float, bottom: float) -> "Rect":
        return self.inset(
            int(round(self.w * left)),
            int(round(self.h * top)),
            int(round(self.w * right)),
            int(round(self.h * bottom)),
        )

    def is_valid(self, min_size: int = 20) -> bool:
        return self.w >= min_size and self.h >= min_size

    def to_list(self) -> List[int]:
        return [self.x, self.y, self.w, self.h]

    @classmethod
    def from_list(cls, values: Sequence[float]) -> "Rect":
        x, y, w, h = (int(round(float(v))) for v in values[:4])
        return cls(x, y, w, h)

    def cells(self, rows: int, cols: int) -> List[Rect]:
        """Split into ``rows x cols`` sub rectangles (row major)."""
        out: List[Rect] = []
        cw = self.w / cols
        ch = self.h / rows
        for r in range(rows):
            for c in range(cols):
                out.append(
                    Rect(
                        self.x + int(round(c * cw)),
                        self.y + int(round(r * ch)),
                        max(1, int(round(cw))),
                        max(1, int(round(ch))),
                    )
                )
        return out


# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------


def _to_array(image) -> np.ndarray:
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    return arr


def color_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """Euclidean distance in RGB space."""
    return float(np.linalg.norm(np.asarray(a[:3], dtype=float) - np.asarray(b[:3], dtype=float)))


def sample_cells(
    image,
    rows: int,
    cols: int,
    patch: float = 0.34,
) -> np.ndarray:
    """Average colour of the middle ``patch`` of every cell.

    ``image`` is a PIL image (or anything numpy can convert) covering exactly
    the playfield.  Returns an ``(rows, cols, 3)`` float array.
    """
    arr = _to_array(image)
    height, width = arr.shape[:2]
    out = np.zeros((rows, cols, 3), dtype=np.float64)
    cell_w = width / cols
    cell_h = height / rows
    pw = max(1, int(round(cell_w * patch)))
    ph = max(1, int(round(cell_h * patch)))
    for r in range(rows):
        cy = int(round(r * cell_h + cell_h / 2))
        y0 = max(0, min(height - 1, cy - ph // 2))
        y1 = max(y0 + 1, min(height, y0 + ph))
        for c in range(cols):
            cx = int(round(c * cell_w + cell_w / 2))
            x0 = max(0, min(width - 1, cx - pw // 2))
            x1 = max(x0 + 1, min(width, x0 + pw))
            block = arr[y0:y1, x0:x1].reshape(-1, 3)
            out[r, c] = block.mean(axis=0)
    return out


def quantize(color: np.ndarray, step: int = 24) -> Tuple[int, int, int]:
    q = np.clip(color, 0, 255)
    return tuple(int(v // step * step) for v in q[:3])  # type: ignore[return-value]


def estimate_background(
    image,
    rows: int,
    cols: int,
    colors: int = 3,
    step: int = 24,
    merge: float = 48.0,
) -> List[RGB]:
    """Empty-cell colours - call this while the board is still mostly empty.

    The dominant colour is always used; a few more candidates are added only
    when they are *very* close to it (this catches checkerboard / gradient
    empty cells without ever mistaking a piece colour for the background).
    """
    cells = sample_cells(image, rows, cols)
    buckets: Dict[Tuple[int, int, int], List[np.ndarray]] = {}
    for r in range(rows):
        for c in range(cols):
            buckets.setdefault(quantize(cells[r, c], step), []).append(cells[r, c])
    ranked = sorted(buckets.values(), key=len, reverse=True)
    if not ranked:
        return [(0, 0, 0)]
    primary = np.mean(np.stack(ranked[0]), axis=0)
    out: List[RGB] = [tuple(int(round(v)) for v in primary[:3])]  # type: ignore[arg-type]
    for group in ranked[1 : max(1, colors)]:
        mean = np.mean(np.stack(group), axis=0)
        if color_distance(mean, primary) <= merge:
            out.append(tuple(int(round(v)) for v in mean[:3]))  # type: ignore[arg-type]
    return out


def occupancy_from_colors(
    cells: np.ndarray,
    background: Iterable[RGB],
    tolerance: float = 42.0,
) -> np.ndarray:
    """Boolean grid: True where a cell is *not* background coloured."""
    bg = np.asarray(list(background) or [(0, 0, 0)], dtype=np.float64)
    flat = cells.reshape(-1, 3)
    dist = np.linalg.norm(flat[:, None, :] - bg[None, :, :], axis=2).min(axis=1)
    return (dist > tolerance).reshape(cells.shape[:2])


# ---------------------------------------------------------------------------
# Piece / stack separation
# ---------------------------------------------------------------------------


def supported_mask(grid: np.ndarray) -> np.ndarray:
    """Cells with a filled, supported neighbour directly underneath them.

    In a real Tetris board gravity guarantees every settled cell is reachable
    from the floor this way, so ``grid & ~supported_mask(grid)`` is exactly the
    set of cells that cannot be part of the settled stack.
    """
    rows = grid.shape[0]
    sup = np.zeros_like(grid, dtype=bool)
    sup[rows - 1] = grid[rows - 1]
    for r in range(rows - 2, -1, -1):
        sup[r] = grid[r] & sup[r + 1]
    return sup


# Backwards compatible alias.
_connected_to_floor = supported_mask


def _component(start: Cell, cells: FrozenSet[Cell], same_color: Optional[np.ndarray] = None,
               color_tol: float = 36.0) -> FrozenSet[Cell]:
    """4-connected component of ``cells`` starting at ``start``."""
    seed_color = None
    if same_color is not None:
        seed_color = same_color[start[1], start[0]]
    seen = {start}
    todo = [start]
    while todo:
        x, y = todo.pop()
        for nb in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            if nb in cells and nb not in seen:
                if seed_color is not None:
                    col = same_color[nb[1], nb[0]]
                    if color_distance(col, seed_color) > color_tol:
                        continue
                seen.add(nb)
                todo.append(nb)
    return frozenset(seen)


def _overlapping_component(start: Cell, cells: FrozenSet[Cell]) -> FrozenSet[Cell]:
    """Cells of ``cells`` whose squares touch ``start`` (overlap or side by side).

    Pieces are drawn as blocks with a gap between them, so a falling tetromino
    is not 4-connected in the sampled grid even though it is one piece: two
    cells belong together when their 1.5x1.5 squares intersect.
    """
    seen = {start}
    todo = [start]
    while todo:
        x, y = todo.pop()
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                nb = (x + dx, y + dy)
                if nb in cells and nb not in seen:
                    seen.add(nb)
                    todo.append(nb)
    return frozenset(seen)


@dataclass
class PieceView:
    """The falling piece as seen on screen."""

    cells: FrozenSet[Cell]
    signature: Tuple[Cell, ...]
    letter: str = "?"
    min_x: int = 0
    max_x: int = 0
    top: int = 0
    bottom: int = 0

    @property
    def known_shape(self) -> bool:
        return self.signature in E.SIG_LOOKUP

    @property
    def center_x(self) -> float:
        return (self.min_x + self.max_x) / 2.0


def make_piece_view(cells: Iterable[Cell]) -> Optional[PieceView]:
    cells = frozenset(cells)
    if not cells:
        return None
    sig = E.shape_signature(cells)
    letter = E.SIG_LOOKUP.get(sig, ("?", 0))[0]
    return PieceView(
        cells=cells,
        signature=sig,
        letter=letter,
        min_x=min(x for x, _ in cells),
        max_x=max(x for x, _ in cells),
        top=min(y for _, y in cells),
        bottom=max(y for _, y in cells),
    )


#: ``(signature, width, height)`` of every distinct rotation state.
_SHAPES: List[Tuple[Tuple[Cell, ...], int, int]] = []
_seen_shapes = set()
for _letter in E.PIECES:
    for _st in range(4):
        _sig = E.state_signature(_letter, _st)
        if _sig in _seen_shapes:
            continue
        _seen_shapes.add(_sig)
        _SHAPES.append((_sig, max(x for x, _ in _sig) + 1, max(y for _, y in _sig) + 1))


@dataclass
class Split:
    """Result of separating a screenshot into stack + falling piece."""

    grid: np.ndarray
    stack: np.ndarray
    piece: Optional[PieceView]
    floating: FrozenSet[Cell] = frozenset()

    @property
    def stack_height(self) -> int:
        if not self.stack.any():
            return 0
        return int(E.column_heights(self.stack).max())


def _match_shape(grid: np.ndarray, sig: Sequence[Cell], x0: int, y0: int) -> bool:
    rows, cols = grid.shape
    for x, y in sig:
        gx, gy = x0 + x, y0 + y
        if gx < 0 or gx >= cols or gy < 0 or gy >= rows or not grid[gy, gx]:
            return False
    return True


def find_piece(grid: np.ndarray) -> Optional[FrozenSet[Cell]]:
    """Locate the falling tetromino, if one can be seen.

    Fast path: a 4 cell tetromino shaped group that has no support chain to
    the floor.  Slow path (piece already resting on the stack): search for the
    *highest* tetromino shaped group of filled cells whose removal leaves a
    fully supported board.
    """
    rows, cols = grid.shape
    if not grid.any():
        return None

    supported = supported_mask(grid)
    candidates: List[FrozenSet[Cell]] = []
    floating = {(int(x), int(y)) for y, x in zip(*np.nonzero(grid & ~supported))}
    if floating:
        frozen = frozenset(floating)
        groups: List[FrozenSet[Cell]] = []
        remaining = set(frozen)
        while remaining:
            start = min(remaining)
            comp = _overlapping_component(start, frozen)
            groups.append(comp)
            remaining -= comp
        candidates = [
            g for g in groups if len(g) == 4 and E.shape_signature(g) in E.SIG_LOOKUP
        ]
        if candidates:
            candidates.sort(key=lambda g: min(y for _, y in g))
            return candidates[0]

    # Slow path: the piece touches the stack (or we are looking at a locked piece).
    for y0 in range(rows):
        row_slice = grid[y0]
        if not row_slice.any():
            continue
        for sig, w, h in _SHAPES:
            if y0 + h > rows:
                continue
            for x0 in range(cols - w + 1):
                if not _match_shape(grid, sig, x0, y0):
                    continue
                cells = frozenset((x0 + x, y0 + y) for x, y in sig)
                rest = grid.copy()
                for x, y in cells:
                    rest[y, x] = False
                if not (rest & ~supported_mask(rest)).any():
                    return cells
    return None


def split_piece(
    grid: np.ndarray,
    colors: Optional[np.ndarray] = None,
    color_tol: float = 36.0,
) -> Split:
    """Split an occupancy grid into the settled stack and the active piece."""
    rows, cols = grid.shape
    piece = find_piece(grid)
    if piece is None:
        return Split(grid, grid.copy(), None, frozenset())
    stack = grid.copy()
    for x, y in piece:
        stack[y, x] = False
    supported = supported_mask(grid)
    floating = frozenset(
        (int(x), int(y)) for y, x in zip(*np.nonzero(grid & ~supported))
    )
    return Split(grid, stack, make_piece_view(piece), floating=floating)


# ---------------------------------------------------------------------------
# Reader
# ---------------------------------------------------------------------------


@dataclass
class Observation:
    """One parsed screenshot."""

    grid: np.ndarray                 # raw occupancy
    colors: np.ndarray               # (rows, cols, 3) sampled colours
    split: Split
    board_rect: Rect

    @property
    def stack(self) -> np.ndarray:
        return self.split.stack

    @property
    def piece(self) -> Optional[PieceView]:
        return self.split.piece

    @property
    def filled(self) -> np.ndarray:
        return self.grid

    def stack_with_piece_removed(self) -> np.ndarray:
        return self.split.stack


@dataclass
class ReaderSettings:
    rows: int = 20
    cols: int = 10
    background: List[RGB] = field(default_factory=lambda: [(0, 0, 0)])
    tolerance: float = 42.0
    patch: float = 0.34   # sample the middle third: highlight bands and grid lines are skipped
    probe: float = 1.0    # shrink every cell before sampling (ghost outlines)
    color_tol: float = 36.0
    min_filled: int = 4          # below this the board is probably empty/not found


class BoardReader:
    """Turns a screenshot into an :class:`Observation`."""

    def __init__(self, settings: Optional[ReaderSettings] = None) -> None:
        self.settings = settings or ReaderSettings()

    def read(self, image, board_rect: Optional[Rect] = None) -> Observation:
        s = self.settings
        patch = s.patch * s.probe
        colors = sample_cells(image, s.rows, s.cols, patch)
        grid = occupancy_from_colors(colors, s.background, s.tolerance)
        split = split_piece(grid, colors, s.color_tol)
        return Observation(
            grid=grid,
            colors=colors,
            split=split,
            board_rect=board_rect or Rect(0, 0, image.width, image.height),
        )

    def read_gray(self, image) -> np.ndarray:
        """Cheap occupancy read without colour filtering (used for auto-trim)."""
        cells = sample_cells(
            image, self.settings.rows, self.settings.cols,
            self.settings.patch * self.settings.probe,
        )
        bg = np.asarray(self.settings.background, dtype=float)
        dist = np.linalg.norm(cells.reshape(-1, 3)[:, None, :] - bg[None, :, :], axis=2).min(axis=1)
        return (dist > self.settings.tolerance).reshape(self.settings.rows, self.settings.cols)


# ---------------------------------------------------------------------------
# Auto helpers (calibration niceties)
# ---------------------------------------------------------------------------


def board_looks_valid(grid: np.ndarray, min_filled: int = 4) -> bool:
    """A very loose sanity check that we are looking at *something*."""
    filled = int(grid.sum())
    if filled < min_filled:
        return False
    heights = E.column_heights(grid)
    # A real board has at least a few occupied columns.
    return int((heights > 0).sum()) >= 2


def trim_uniform_margins(image, tolerance: int = 12) -> Tuple[int, int, int, int]:
    """Find the box of pixels that differ from the image's corner colour.

    Returns ``(left, top, right, bottom)`` offsets.  Useful to snap a rough
    selection to the visible playfield border.
    """
    arr = _to_array(image)
    corner = arr[0, 0].astype(int)
    diff = np.abs(arr.astype(int) - corner).sum(axis=2) > tolerance * 3
    if not diff.any():
        return (0, 0, 0, 0)
    ys, xs = np.nonzero(diff)
    h, w = arr.shape[:2]
    return (int(xs.min()), int(ys.min()), int(w - 1 - xs.max()), int(h - 1 - ys.max()))


def guess_background(image, rows: int = 20, cols: int = 10) -> List[RGB]:
    return estimate_background(image, rows, cols)


def dominant_cell_colors(image, rows: int = 20, cols: int = 10, n: int = 2) -> List[RGB]:
    return estimate_background(image, rows, cols, colors=n)


def describe_grid(grid: np.ndarray) -> str:
    """Pretty ASCII dump - handy when debugging a new game."""
    rows = []
    for r in range(grid.shape[0]):
        rows.append("".join("#" if grid[r, c] else "." for c in range(grid.shape[1])))
    return "\n".join(rows)
