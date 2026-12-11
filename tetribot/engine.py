"""Tetromino maths, board evaluation and the four bot difficulty levels.

The engine is deliberately free of any screen / keyboard / Tk dependency: it
only works with ``numpy`` boolean boards of shape ``(rows, cols)``.  That makes
it easy to unit test and to simulate thousands of games offline
(``python tools/simulate.py``).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

Cell = Tuple[int, int]  # (x, y), y pointing *down* (screen coordinates)

PIECES: Tuple[str, ...] = ("I", "J", "L", "O", "S", "Z", "T")

#: Base (spawn) shape of every tetromino inside its SRS bounding box.
#: ``{letter: (box_size, cells)}``
BASE_SHAPES: Dict[str, Tuple[int, Tuple[Cell, ...]]] = {
    "I": (4, ((0, 1), (1, 1), (2, 1), (3, 1))),
    "J": (3, ((0, 0), (0, 1), (1, 1), (2, 1))),
    "L": (3, ((2, 0), (0, 1), (1, 1), (2, 1))),
    "O": (2, ((0, 0), (1, 0), (0, 1), (1, 1))),
    "S": (3, ((1, 0), (2, 0), (0, 1), (1, 1))),
    "Z": (3, ((0, 0), (1, 0), (1, 1), (2, 1))),
    "T": (3, ((1, 0), (0, 1), (1, 1), (2, 1))),
}


# ---------------------------------------------------------------------------
# Shape primitives
# ---------------------------------------------------------------------------


def rotate_cw(cells: Iterable[Cell], box: int) -> Tuple[Cell, ...]:
    """Rotate a shape clockwise inside an ``box x box`` bounding box (SRS)."""
    return tuple(sorted((box - 1 - y, x) for x, y in cells))


@lru_cache(maxsize=None)
def states(letter: str) -> Tuple[Tuple[Cell, ...], ...]:
    """The four SRS rotation states of ``letter`` (0 = spawn state)."""
    box, cells = BASE_SHAPES[letter]
    out = [tuple(sorted(cells))]
    cur = out[0]
    for _ in range(3):
        cur = rotate_cw(cur, box)
        out.append(cur)
    return tuple(out)


def normalize(cells: Iterable[Cell]) -> Tuple[Cell, ...]:
    """Translate a set of cells so its bounding box starts at (0, 0)."""
    cells = tuple(cells)
    min_x = min(x for x, _ in cells)
    min_y = min(y for _, y in cells)
    return tuple(sorted((x - min_x, y - min_y) for x, y in cells))


def shape_signature(cells: Iterable[Cell]) -> Tuple[Cell, ...]:
    """Translation invariant shape fingerprint (used for piece recognition)."""
    return normalize(cells)


@lru_cache(maxsize=None)
def state_signature(letter: str, state: int) -> Tuple[Cell, ...]:
    return normalize(states(letter)[state % 4])


#: Every rotation state of every piece, as ``(letter, state, signature)``.
ALL_SIGNATURES: Tuple[Tuple[str, int, Tuple[Cell, ...]], ...] = tuple(
    (letter, st, state_signature(letter, st))
    for letter in PIECES
    for st in range(4)
)

#: signature -> (letter, state) for the first state that produces it.
SIG_LOOKUP: Dict[Tuple[Cell, ...], Tuple[str, int]] = {}
for _letter, _st, _sig in ALL_SIGNATURES:
    SIG_LOOKUP.setdefault(_sig, (_letter, _st))


def state_of(letter: str, signature: Sequence[Cell]) -> Optional[int]:
    """Which rotation state of ``letter`` has this shape (None if it doesn't)."""
    sig = normalize(signature)
    for st in range(4):
        if state_signature(letter, st) == sig:
            return st
    return None


def rotations_to(current_signature: Sequence[Cell], target_signature: Sequence[Cell]) -> Optional[int]:
    """Number of clockwise rotations (0..3) turning one shape into another."""
    cur = normalize(current_signature)
    tgt = normalize(target_signature)
    if cur == tgt:
        return 0
    letter = SIG_LOOKUP.get(cur, (None, None))[0]
    if letter is None:
        return None
    st = state_of(letter, cur)
    if st is None:
        return None
    for k in range(4):
        if state_signature(letter, (st + k) % 4) == tgt:
            return k
    return None


# ---------------------------------------------------------------------------
# Board helpers
# ---------------------------------------------------------------------------


def empty_board(rows: int = 20, cols: int = 10) -> np.ndarray:
    return np.zeros((int(rows), int(cols)), dtype=bool)


def column_heights(board: np.ndarray) -> np.ndarray:
    """Height (number of filled cells, bottom up) of every column."""
    rows = board.shape[0]
    any_filled = board.any(axis=0)
    empty_above = np.argmax(board, axis=0)  # rows of empty sky above the stack
    return np.where(any_filled, rows - empty_above, 0).astype(np.int32)


def paint(board: np.ndarray, cells: Iterable[Cell]) -> np.ndarray:
    new = board.copy()
    rows, cols = new.shape
    for x, y in cells:
        if 0 <= x < cols and 0 <= y < rows:
            new[y, x] = True
    return new


def drop_shape(heights: np.ndarray, cells: Sequence[Cell], rows: int) -> Optional[Tuple[Cell, ...]]:
    """Drop a shape (min_y == 0) down the column heights.

    Returns the resting cells or ``None`` when the shape cannot enter the board
    (spawn area blocked).  Only works for the convex-per-column tetromino
    shapes, which is all we ever use.
    """
    cols = len(heights)
    for x, y in cells:
        if x < 0 or x >= cols or y >= rows:
            return None
    shift = rows
    for x, y in cells:
        shift = min(shift, rows - int(heights[x]) - 1 - y)
    if shift < 0:
        return None
    return tuple(sorted((x, y + shift) for x, y in cells))


def clear_lines(board: np.ndarray) -> Tuple[int, np.ndarray]:
    """Return ``(lines_cleared, new_board)`` with full rows removed."""
    full = board.all(axis=1)
    n = int(full.sum())
    if n == 0:
        return 0, board
    rows, cols = board.shape
    new = board[~full]
    if len(new) < rows:
        new = np.vstack([np.zeros((rows - len(new), cols), dtype=bool), new])
    return n, new


# ---------------------------------------------------------------------------
# Board metrics (Pierre Dellacherie's feature set)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BoardMetrics:
    heights: Tuple[int, ...]
    max_height: int
    aggregate_height: int
    holes: int
    bumpiness: int
    row_transitions: int
    col_transitions: int
    well_sums: int


def board_metrics(board: np.ndarray) -> BoardMetrics:
    """Compute the usual Tetris board features with numpy."""
    rows, cols = board.shape
    heights = column_heights(board)
    filled_per_col = board.sum(axis=0)
    holes = int(np.sum(np.maximum(heights - filled_per_col, 0)))

    b = board.astype(np.int8)
    row_pad = np.pad(b, ((0, 0), (1, 1)), constant_values=1)
    row_trans = int(np.abs(np.diff(row_pad, axis=1)).sum())

    col_pad = np.pad(b, ((1, 1), (0, 0)), constant_values=0)
    col_pad[-1, :] = 1  # the floor counts as filled
    col_trans = int(np.abs(np.diff(col_pad, axis=0)).sum())

    left = np.pad(b, ((0, 0), (1, 0)), constant_values=1)[:, :-1]
    right = np.pad(b, ((0, 0), (0, 1)), constant_values=1)[:, 1:]
    well_mask = (b == 0) & (left == 1) & (right == 1)
    well_sums = 0
    if well_mask.any():
        for c in range(cols):
            depth = 0
            for r in range(rows):
                if well_mask[r, c]:
                    depth += 1
                    well_sums += depth
                else:
                    depth = 0

    max_h = int(heights.max()) if cols else 0
    bumpiness = int(np.abs(np.diff(heights)).sum()) if cols > 1 else 0
    return BoardMetrics(
        heights=tuple(int(h) for h in heights),
        max_height=max_h,
        aggregate_height=int(heights.sum()),
        holes=holes,
        bumpiness=bumpiness,
        row_transitions=row_trans,
        col_transitions=col_trans,
        well_sums=well_sums,
    )


# ---------------------------------------------------------------------------
# Placements
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Placement:
    """One way to put a piece down on a board."""

    letter: str
    state: int
    cells: Tuple[Cell, ...]

    @property
    def min_x(self) -> int:
        return min(x for x, _ in self.cells)

    @property
    def max_x(self) -> int:
        return max(x for x, _ in self.cells)

    @property
    def top(self) -> int:
        return min(y for _, y in self.cells)

    @property
    def bottom(self) -> int:
        return max(y for _, y in self.cells)

    @property
    def signature(self) -> Tuple[Cell, ...]:
        return shape_signature(self.cells)

    @property
    def height(self) -> int:
        return self.bottom - self.top + 1


def place_signature(
    board: np.ndarray,
    signature: Sequence[Cell],
    *,
    letter: str = "?",
    state: int = 0,
) -> List[Placement]:
    """Every distinct resting position of a shape on ``board``."""
    rows, cols = board.shape
    heights = column_heights(board)
    sig = normalize(signature)
    min_x = min(x for x, _ in sig)
    max_x = max(x for x, _ in sig)
    out: List[Placement] = []
    seen = set()
    for ox in range(-min_x, cols - max_x):
        cells = [(x + ox, y) for x, y in sig]
        dropped = drop_shape(heights, cells, rows)
        if dropped is None or dropped in seen:
            continue
        seen.add(dropped)
        out.append(Placement(letter, state, dropped))
    return out


def placements(board: np.ndarray, letter: str) -> List[Placement]:
    """Every distinct resting position of ``letter`` on ``board``."""
    out: List[Placement] = []
    seen = set()
    for st in range(4):
        for p in place_signature(board, state_signature(letter, st), letter=letter, state=st):
            if p.cells in seen:
                continue
            seen.add(p.cells)
            out.append(p)
    return out


def apply_placement(board: np.ndarray, placement: Placement) -> np.ndarray:
    return paint(board, placement.cells)


def landing_height(placement: Placement, rows: int) -> float:
    height_from_bottom = rows - 1 - placement.bottom
    return height_from_bottom + (placement.height - 1) / 2.0


# ---------------------------------------------------------------------------
# Difficulty levels
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Level:
    """Tuning knobs that define how a difficulty level plays."""

    key: str
    title: str
    blurb: str
    think: Tuple[float, float]        # (min, max) seconds spent "thinking"
    key_delay: Tuple[float, float]    # (min, max) seconds between key presses
    mistake_rate: float               # chance of NOT taking the best move
    mistake_pool: int                 # size of the "silly move" shortlist (0 = anything)
    metric: str                       # "simple" | "dellacherie"
    lookahead_candidates: int         # top moves that get the worst-case scan
    use_hold: bool
    hold_gain: float                  # score gain needed before a hold is worth it
    verify_moves: bool = True         # re-read the screen and fix horizontal drift


LEVELS: Dict[str, Level] = {
    "noob": Level(
        key="noob",
        title="Noob",
        blurb="Slow hands, weak judgement, tons of blunders. Funny to watch.",
        think=(0.30, 0.55),
        key_delay=(0.090, 0.140),
        mistake_rate=0.45,
        mistake_pool=0,
        metric="simple",
        lookahead_candidates=0,
        use_hold=False,
        hold_gain=1e9,
        verify_moves=False,
    ),
    "mid": Level(
        key="mid",
        title="Mid",
        blurb="Solid Dellacherie heuristics, takes its time. Very beatable.",
        think=(0.14, 0.24),
        key_delay=(0.055, 0.090),
        mistake_rate=0.16,
        mistake_pool=6,
        metric="dellacherie",
        lookahead_candidates=0,
        use_hold=False,
        hold_gain=1e9,
    ),
    "pro": Level(
        key="pro",
        title="Pro",
        blurb="Dellacherie scoring plus hold piece. Quick, accurate, hard to beat.",
        think=(0.05, 0.10),
        key_delay=(0.028, 0.048),
        mistake_rate=0.02,
        mistake_pool=2,
        metric="dellacherie",
        lookahead_candidates=0,
        use_hold=True,
        hold_gain=9.0,
    ),
    "legend": Level(
        key="legend",
        title="Legend",
        blurb="Perfect play: every move is hardened against all 7 next pieces, "
              "so it simply does not top out.",
        think=(0.006, 0.020),
        key_delay=(0.010, 0.020),
        mistake_rate=0.0,
        mistake_pool=1,
        metric="dellacherie",
        lookahead_candidates=5,
        use_hold=True,
        hold_gain=6.0,
        verify_moves=False,
    ),
}

LEVEL_ORDER: Tuple[str, ...] = ("noob", "mid", "pro", "legend")


def get_level(key: str) -> Level:
    key = (key or "mid").lower()
    return LEVELS.get(key, LEVELS["mid"])


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

#: Pierre Dellacherie's famous hand tuned weights.
DELLACHERIE_WEIGHTS = {
    "landing_height": -4.500158825082766,
    "eroded": 3.4181268101392694,
    "row_transitions": -3.2178882868487753,
    "col_transitions": -9.348695305445199,
    "holes": -7.899265427350426,
    "well_sums": -3.3855972247263626,
}


def score_metrics(m: BoardMetrics, cleared: int, eroded: int, land: float, level: Level) -> float:
    """Score a resulting board with the feature set of the level."""
    if level.metric == "simple":
        return (
            8.0 * cleared
            - 6.0 * m.holes
            - 1.2 * m.max_height
            - 0.6 * m.bumpiness
            - 0.25 * m.aggregate_height
        )
    w = DELLACHERIE_WEIGHTS
    return (
        w["landing_height"] * land
        + w["eroded"] * (cleared * eroded)
        + w["row_transitions"] * m.row_transitions
        + w["col_transitions"] * m.col_transitions
        + w["holes"] * m.holes
        + w["well_sums"] * m.well_sums
    )


def score_board(board: np.ndarray, cleared: int, eroded: int, land: float, level: Level) -> float:
    return score_metrics(board_metrics(board), cleared, eroded, land, level)


def _resolve(board: np.ndarray, cells: Sequence[Cell], level: Level) -> Tuple[float, int, np.ndarray]:
    """Place cells, clear lines and score the outcome (no metric reuse)."""
    rows = board.shape[0]
    placed = paint(board, cells)
    cleared, after = clear_lines(placed)
    if cleared:
        cleared_set = set(int(r) for r in np.nonzero(placed.all(axis=1))[0])
        eroded = sum(1 for _, y in cells if y in cleared_set)
    else:
        eroded = 0
    height = max(y for _, y in cells) - min(y for _, y in cells) + 1
    land = (rows - 1 - max(y for _, y in cells)) + (height - 1) / 2.0
    return score_board(after, cleared, eroded, land, level), cleared, after


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------


@dataclass
class Turn:
    """The plan for the current piece."""

    placement: Placement
    score: float
    cleared: int
    board_after: Optional[np.ndarray] = field(default=None, repr=False)
    rotations: int = 0          # clockwise presses needed from the current shape
    use_hold: bool = False      # press hold before playing this placement
    state_after_hold: Optional[int] = None


@dataclass
class _Ranked:
    score: float
    cleared: int
    cells: Tuple[Cell, ...]
    letter: str
    state: int
    after: np.ndarray

    def as_placement(self) -> Placement:
        return Placement(self.letter, self.state, self.cells)


def _rank_moves(
    stack: np.ndarray,
    letter: str,
    level: Level,
) -> List[_Ranked]:
    ranked: List[_Ranked] = []
    seen = set()
    for st in range(4):
        for p in place_signature(stack, state_signature(letter, st), letter=letter, state=st):
            if p.cells in seen:
                continue
            seen.add(p.cells)
            score, cleared, after = _resolve(stack, p.cells, level)
            ranked.append(_Ranked(score, cleared, p.cells, letter, st, after))
    ranked.sort(key=lambda r: r.score, reverse=True)
    return ranked


def _harden(stack: np.ndarray, r: _Ranked, level: Level) -> float:
    """Worst case score of ``r`` over every possible next piece (min over sigs)."""
    board = paint(stack, r.cells)
    cleared, after = clear_lines(board)
    if cleared == 0:
        base = r.score
    else:
        # Re-score once more so eroded / landing values stay consistent.
        base, _, after = _resolve(stack, r.cells, level)
    worst = None
    for _l, _st, sig in ALL_SIGNATURES:
        best_next = None
        for p in place_signature(after, sig, letter=_l, state=_st):
            s, _, _ = _resolve(after, p.cells, level)
            if best_next is None or s > best_next:
                best_next = s
        if best_next is None:
            best_next = -1e6  # that next piece would top out immediately
        if worst is None or best_next < worst:
            worst = best_next
    return base + 0.55 * (worst if worst is not None else 0.0)


def choose_turn(
    stack: np.ndarray,
    letter: str,
    level: Level,
    rng: Optional[random.Random] = None,
    *,
    current_signature: Optional[Sequence[Cell]] = None,
    hold_letter: Optional[str] = None,
    hold_available: bool = True,
) -> Optional[Turn]:
    """Pick the move to play for ``letter`` on ``stack``.

    ``stack`` must be the board *without* the active piece.  ``current_signature``
    is the piece's on-screen shape (used to compute how many rotations are
    needed); when omitted the spawn state is assumed.
    """
    rng = rng or random.Random()
    ranked = _rank_moves(stack, letter, level)
    if not ranked:
        return None

    if level.lookahead_candidates and len(ranked) > 1:
        head = ranked[: level.lookahead_candidates]
        tail = ranked[level.lookahead_candidates:]
        for r in head:
            r.score = _harden(stack, r, level)
        head.sort(key=lambda r: r.score, reverse=True)
        ranked = head + tail
        if rng.random() < 0.0:  # pragma: no cover - keeps linters happy
            pass

    chosen = ranked[0]
    if level.mistake_rate > 0 and rng.random() < level.mistake_rate:
        if level.mistake_pool <= 0:
            chosen = ranked[rng.randrange(len(ranked))]
        else:
            pool = ranked[1 : 1 + level.mistake_pool] or ranked[1:] or ranked
            chosen = pool[rng.randrange(len(pool))]

    hold_choice: Optional[_Ranked] = None
    if (
        level.use_hold
        and hold_available
        and hold_letter
        and hold_letter != letter
    ):
        swapped = _rank_moves(stack, hold_letter, level)
        if swapped and swapped[0].score > chosen.score + level.hold_gain:
            hold_choice = swapped[0]

    piece_letter = letter
    rotations_source = current_signature
    use_hold = False
    if hold_choice is not None:
        use_hold = True
        chosen = hold_choice
        piece_letter = hold_letter or letter
        rotations_source = state_signature(piece_letter, 0)  # held piece spawns in state 0

    if rotations_source is None:
        rotations_source = state_signature(piece_letter, 0)
    rot = rotations_to(rotations_source, shape_signature(chosen.cells))
    if rot is None:
        rot = 0

    return Turn(
        placement=Placement(chosen.letter, chosen.state, chosen.cells),
        score=chosen.score,
        cleared=chosen.cleared,
        board_after=chosen.after,
        rotations=rot,
        use_hold=use_hold,
    )


def board_danger(board: np.ndarray) -> float:
    """0.0 = empty board, 1.0 = at the top.  Handy for the UI."""
    rows = board.shape[0]
    m = board_metrics(board)
    return min(1.0, m.max_height / max(rows - 1, 1))


def stack_only(board: np.ndarray, active_cells: Iterable[Cell]) -> np.ndarray:
    """The board with the active (falling) piece's cells removed."""
    stack = board.copy()
    rows, cols = stack.shape
    for x, y in active_cells:
        if 0 <= x < cols and 0 <= y < rows:
            stack[y, x] = False
    return stack


# ---------------------------------------------------------------------------
# Keypress planning (used by the controller)
# ---------------------------------------------------------------------------


def rotate_about(cells: Sequence[Cell]) -> Optional[Tuple[Cell, ...]]:
    """Rotate a shape in place the way a player expects.

    The result has the same bounding box centre as the input, so a piece that
    is drawn mid-board rotates around its own middle and stays where it is.
    """
    sig = normalize(cells)
    letter = SIG_LOOKUP.get(sig, (None, 0))[0]
    if letter is None:
        return None
    cur = states(letter)
    state = next((i for i, st in enumerate(cur) if normalize(st) == sig), None)
    if state is None:
        return None
    inner = normalize(cur[(state + 1) % 4])
    cx = (min(x for x, _ in sig) + max(x for x, _ in sig)) / 2.0
    cy = (min(y for _, y in sig) + max(y for _, y in sig)) / 2.0
    ncx = (min(x for x, _ in inner) + max(x for x, _ in inner)) / 2.0
    ncy = (min(y for _, y in inner) + max(y for _, y in inner)) / 2.0
    min_x = min(x for x, _ in cells)
    min_y = min(y for _, y in cells)
    ox = int(round((min_x + cx) - ncx))
    oy = int(round((min_y + cy) - ncy))
    return tuple(sorted((x + ox, y + oy) for x, y in inner))


def _fits(board: np.ndarray, cells: Sequence[Cell]) -> bool:
    """The shape is inside the board and does not overlap the stack."""
    rows, cols = board.shape
    for x, y in cells:
        if x < 0 or x >= cols or y < 0 or y >= rows:
            return False
        if board[y, x]:
            return False
    return True


def simulate_path(
    board: np.ndarray,
    piece_cells: Sequence[Cell],
    target_signature: Sequence[Cell],
    target_min_x: int,
    *,
    max_rotations: int = 3,
    max_moves: int = 40,
    kick_order: Sequence[int] = (1, -1, 2, -2),
) -> Optional[List[str]]:
    """Simulate key presses until the piece is in the target slot.

    Returns a list of actions (``rotate_cw``, ``left``, ``right``,
    ``soft_drop``) or ``None`` when the piece cannot be placed.  The piece is
    moved the way a real player would: rotate in place (kicking sideways when
    needed, soft dropping into tight spots), then slide into the column.
    """
    sim = tuple(sorted((int(x), int(y)) for x, y in piece_cells))
    target = normalize(target_signature)
    actions: List[str] = []

    for _ in range(max_rotations * 2 + 2):
        if normalize(sim) == target:
            break
        rotated = rotate_about(sim)
        if rotated is None:
            return None
        if min(y for _, y in rotated) < 0:
            # Would rotate off the top of the playfield: the piece is still
            # high up, so simulate it having fallen a couple of rows first
            # (a player would just wait a moment, or soft drop).
            lowered = tuple(sorted((x, y + 2) for x, y in rotated))
            if min(y for _, y in lowered) >= 0:
                actions.extend(["soft_drop", "soft_drop"])
                sim = lowered
                rotated = lowered
        # Rotate in place; if that collides, nudge sideways first (real games
        # allow this) and only then fall back to lifting the piece.
        best = None
        if _fits(board, rotated):
            best = rotated
        else:
            for kick in kick_order:
                cand = tuple(sorted((x + kick, y) for x, y in rotated))
                if _fits(board, cand):
                    # Perform the nudge before the rotation so the piece clears.
                    actions.extend(["left"] * (-kick) + ["right"] * kick)
                    best = cand
                    break
            if best is None:
                for lift in (-1, -2):
                    for kick in (0, *kick_order):
                        cand = tuple(sorted((x + kick, y + lift) for x, y in rotated))
                        if _fits(board, cand):
                            best = cand
                            break
                    if best is not None:
                        break
        if best is None:
            return None
        actions.append("rotate_cw")
        sim = best
    if normalize(sim) != target:
        return None

    # Slide towards the target column as far as gravity allows, then drop into
    # place.  A piece that is blocked sideways keeps dropping until it can move.
    guard = 0
    while min(x for x, _ in sim) != target_min_x and guard < max_moves:
        guard += 1
        direction = 1 if min(x for x, _ in sim) < target_min_x else -1
        moved = tuple(sorted((x + direction, y) for x, y in sim))
        if _fits(board, moved):
            sim = moved
            actions.append("right" if direction > 0 else "left")
            continue
        dropped = tuple(sorted((x, y + 1) for x, y in sim))
        if not _fits(board, dropped):
            return None
        sim = dropped
        actions.append("soft_drop")

    # Settle onto the stack so the hard drop lands exactly where planned.
    while guard < max_moves:
        guard += 1
        dropped = tuple(sorted((x, y + 1) for x, y in sim))
        if not _fits(board, dropped):
            break
        sim = dropped
        actions.append("soft_drop")
    if guard >= max_moves:
        return None

    if min(x for x, _ in sim) != target_min_x:
        return None
    if normalize(sim) != target:
        return None
    return actions
