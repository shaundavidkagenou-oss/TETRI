"""Locate the playfield inside a screenshot of the game window.

This is a convenience for the "Auto-detect" button: the reliable path is still
dragging the overlay over the board by hand and confirming it in the preview.

Scoring a candidate rectangle:

* **flatness** - every cell of a playfield is a flat colour (piece block or
  empty background).  Text, panels and borders give noisy cells.
* **palette** - a playfield uses a handful of colours, so the cell averages
  collapse into a few buckets.
* **frame** - most games draw a border around the board, so the ring just
  outside the rectangle differs from its contents.
* **size** - bigger is better, all else being equal.

The search is coarse-to-fine: rectangles are scored over a grid of positions
and sizes, then refined around the winner.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from ..vision import Rect, supported_mask

#: Playfield aspect ratios (width / height) worth trying.
DEFAULT_ASPECTS: Tuple[float, ...] = (0.5, 0.48, 0.52, 0.45, 0.55, 0.4, 0.6, 2 / 3)


def _boundaries(start: int, size: int, n: int) -> np.ndarray:
    edges = np.rint(np.linspace(start, start + size, n + 1)).astype(np.int64)
    edges = np.clip(edges, 0, None)
    # reduceat needs strictly increasing indices for well defined behaviour.
    for i in range(1, len(edges)):
        if edges[i] <= edges[i - 1]:
            edges[i] = edges[i - 1] + 1
    return edges


def _cell_means(
    arr: np.ndarray,
    x0: int,
    y0: int,
    w: int,
    h: int,
    rows: int,
    cols: int,
    probe: float = 0.45,
):
    """Per cell colour mean and (max-min) spread, computed with reduceat."""
    xs = _boundaries(x0, w, cols)
    ys = _boundaries(y0, h, rows)
    xs = np.clip(xs, 0, arr.shape[1])
    ys = np.clip(ys, 0, arr.shape[0])
    band = arr[ys[0] : ys[-1], xs[0] : xs[-1]]
    if band.size == 0 or band.shape[0] < rows or band.shape[1] < cols:
        return None, None
    cell_h = band.shape[0] / rows
    cell_w = band.shape[1] / cols
    # Black bars of a letterboxed screen and thick grid lines both make a whole
    # cell look flat.  A slightly shrunken probe keeps the comparison honest.
    if probe < 1.0 and cell_h * probe >= 2 and cell_w * probe >= 2:
        hy = int(round(cell_h * (1 - probe) / 2))
        hx = int(round(cell_w * (1 - probe) / 2))
        if hy or hx:
            band = band[hy : band.shape[0] - hy, hx : band.shape[1] - hx]
            if band.size == 0 or band.shape[0] < rows or band.shape[1] < cols:
                return None, None
    xs_local = np.clip(xs - xs[0], 0, band.shape[1])
    ys_local = np.clip(ys - ys[0], 0, band.shape[0])
    for i in range(1, len(xs_local)):
        xs_local[i] = min(max(xs_local[i], xs_local[i - 1] + 1), band.shape[1] - 1)
    for i in range(1, len(ys_local)):
        ys_local[i] = min(max(ys_local[i], ys_local[i - 1] + 1), band.shape[0] - 1)
    if xs_local[-1] > band.shape[1] or ys_local[-1] > band.shape[0]:
        return None, None
    if xs_local[0] >= band.shape[1] or ys_local[0] >= band.shape[0]:
        return None, None
    # local index arrays are inclusive boundaries -> use starts of each cell
    starts_x = xs_local[:-1]
    starts_y = ys_local[:-1]
    mean_y = np.add.reduceat(band, starts_y, axis=0)
    sums = np.add.reduceat(mean_y, starts_x, axis=1)
    counts = np.diff(ys_local)[:, None] * np.diff(xs_local)[None, :]
    means = sums / np.maximum(counts, 1)[:, :, None]
    mx_y = np.maximum.reduceat(band, starts_y, axis=0)
    mx = np.maximum.reduceat(mx_y, starts_x, axis=1)
    mn_y = np.minimum.reduceat(band, starts_y, axis=0)
    mn = np.minimum.reduceat(mn_y, starts_x, axis=1)
    spread = (mx - mn).max(axis=2)
    return means, spread


def _quantize(colors: np.ndarray, step: float = 34.0) -> np.ndarray:
    q = np.floor(colors / step).astype(np.int64)
    return q[..., 0] * 10007 + q[..., 1] * 101 + q[..., 2]


def structure_alignment(
    gray: np.ndarray,
    x0: int,
    y0: int,
    w: int,
    h: int,
    rows: int,
    cols: int,
) -> float:
    """How much of a rectangle's *interior structure* lands on the cell grid.

    Playfields only change colour along their grid: block sides on the column
    boundaries, block tops on the row boundaries.  Decorated panels have
    structure too, but not on a 10x20 grid - which is what makes this the
    single most useful feature for telling the two apart.
    """
    patch = gray[max(0, y0) : y0 + h, max(0, x0) : x0 + w]
    if patch.ndim == 3:
        patch = patch.mean(axis=2)
    if patch.size == 0 or patch.shape[0] < 8 or patch.shape[1] < 8:
        return 0.0
    cell_w, cell_h = w / cols, h / rows
    if cell_w < 8 or cell_h < 8:
        return 0.0

    gx = np.abs(np.diff(patch, axis=1)).mean(axis=0)
    gy = np.abs(np.diff(patch, axis=0)).mean(axis=1)
    if gx.size < 4 or gy.size < 4:
        return 0.0

    def interior(profile: np.ndarray) -> np.ndarray:
        if profile.size > 3:
            return profile[1:-1]
        return profile

    gxi, gyi = interior(gx), interior(gy)
    ref_x, ref_y = float(gxi.mean()) + 1e-6, float(gyi.mean()) + 1e-6

    # A playfield's columns are square: block sides sit at multiples of the
    # *cell height* (which is uniform), not at w/10 which may include padding.
    cell = h / rows
    bx = [int(round(i * cell)) - 1 for i in range(1, cols)]
    by = [int(round(i * cell)) - 1 for i in range(1, rows)]

    def on_grid(profile: np.ndarray, positions, ref: float) -> Tuple[float, int]:
        hits = 0
        total = 0.0
        for p in positions:
            if not (0 <= p < profile.size):
                continue
            window = profile[max(0, p - 1) : p + 2]
            peak = float(window.max())
            if peak > 8.0:
                hits += 1
                total += peak
        if hits == 0:
            return 0.0, 0
        return (total / hits) / ref, hits

    ax, hits_x = on_grid(gx, bx, ref_x)
    ay, hits_y = on_grid(gy, by, ref_y)

    # Structure must exist in both directions and repeat along the grid.
    if hits_x < max(2, cols // 3) or hits_y < max(3, rows // 4):
        return 0.0
    score = (min(ax, 8.0) + min(ay, 8.0)) / 2.0
    # Reward *coverage*: on a real board nearly every grid line carries a block
    # edge, on a coincidental grid only a few do.
    coverage = 0.5 * (hits_x / cols + hits_y / rows)
    return score * (0.35 + 1.3 * coverage)


# Backwards compatible alias used by older call sites / tests.
_alignment = structure_alignment


def block_stats(means: np.ndarray, rows: int, cols: int) -> Tuple[float, float, float]:
    """Block/empty statistics for candidate cell colours.

    Returns ``(block_score, gravity_score, contrast_score)``:

    * ``block_score`` - the empty cells are the dominant flat colour and the
      filled cells are a clear minority;
    * ``gravity_score`` - filled cells do not float: in a settled playfield the
      stack is always supported from the bottom up (the falling piece is a
      small exception, so a few floating cells are tolerated);
    * ``contrast_score`` - blocks are visually distinct from the background.
    """
    cells = means.reshape(-1, 3)
    if cells.size == 0:
        return 0.0, 0.0, 0.0
    keys = _quantize(means).reshape(-1)
    uniq, counts = np.unique(keys, return_counts=True)
    bg_key = uniq[np.argmax(counts)]
    bg_mask = keys == bg_key
    bg_colour = cells[bg_mask].mean(axis=0) if bg_mask.any() else cells.mean(axis=0)

    dist = np.linalg.norm(cells - bg_colour, axis=1)
    filled = (dist > 40.0).reshape(rows, cols)
    block_frac = float(filled.mean())
    if block_frac < 0.01:
        block_score = 0.0
    elif block_frac <= 0.60:
        block_score = 1.0
    else:
        block_score = max(0.0, 1.0 - (block_frac - 0.60) * 2.0)
    if bg_mask.mean() < 0.45:
        block_score *= 0.3

    supported = supported_mask(filled)
    floating = int((filled & ~supported).sum())
    floating_frac = floating / max(1, int(filled.sum()))
    if floating_frac <= 0.02:
        gravity_score = 1.0
    elif floating_frac <= 0.30:
        gravity_score = 1.0 - (floating_frac - 0.02) / 0.28
    else:
        gravity_score = 0.0

    contrast = float(dist[dist > 40.0].mean()) if (dist > 40.0).any() else 0.0
    return block_score, gravity_score, min(1.0, contrast / 60.0)


def _score(
    arr: np.ndarray,
    x0: int,
    y0: int,
    w: int,
    h: int,
    rows: int,
    cols: int,
) -> float:
    H, W = arr.shape[:2]
    x0 = max(0, min(x0, W - 8))
    y0 = max(0, min(y0, H - 8))
    w = max(8, min(w, W - x0))
    h = max(8, min(h, H - y0))
    if w / cols < 4 or h / rows < 4:
        return -1e9
    # Use the 3x3 sub cell means (computed on the shrunk probe image) so that
    # grid lines only pollute a ninth of the cell instead of a quarter of it.
    means, std = _cell_means(arr, x0, y0, w, h, rows * 3, cols * 3, probe=0.80)
    if means is None:
        return -1e9
    means = means.reshape(rows, 3, cols, 3, 3).mean(axis=(1, 3))
    std = std.reshape(rows, 3, cols, 3).max(axis=(1, 3))

    # Cell size: a 20x10 playfield has square-ish cells; a tiny sliver or a
    # squashed rectangle cannot be a board.
    cw, chh = w / cols, h / rows
    if min(cw, chh) < 10.0:
        return -1e9
    squareness = min(cw, chh) / max(cw, chh)

    # Detail: a playfield is mostly flat *and* has some structure (block
    # outlines).  Too little detail means an empty panel, too much means the
    # rectangle is straddling unrelated UI.
    detail = float(std.mean())
    if detail < 8.0:
        dt_pen = max(0.0, detail / 8.0)
    elif detail > 60.0:
        dt_pen = max(0.0, 1.0 - (detail - 60.0) / 100.0)
    else:
        dt_pen = 1.0

    flat_frac = float((std < 12).mean())

    align = structure_alignment(arr, x0, y0, w, h, rows, cols)
    cells_flat = _cell_means(arr, x0, y0, w, h, rows, cols, probe=0.92)[0]
    block_score, gravity_score, contrast_score = block_stats(cells_flat, rows, cols)
    modal_frac = float(np.unique(_quantize(means), return_counts=True)[1].max() / means[..., 0].size)

    # Absolute size on screen: a real playfield is a substantial part of the
    # window, never a tiny sliver - but it is also not the whole window.
    area_frac = (w * h) / (W * H)
    if area_frac <= 0.45:
        size = min(1.0, area_frac / 0.20)
    else:
        size = max(0.0, 1.0 - (area_frac - 0.45) / 0.35)

    # Weak asymmetry prior: pieces are much more likely on the left/right than
    # dead centre (screens usually show one board, not two).
    cx = (x0 + w / 2) / W
    asymmetry = 1.0 - 0.12 * (1.0 - abs(cx - 0.5) * 2)

    return (
        1.4 * flat_frac
        + 0.5 * modal_frac
        + 2.4 * min(max(align - 1.0, 0.0) / 3.0, 1.0)
        + 1.5 * block_score
        + 1.5 * gravity_score
        + 0.6 * contrast_score
        + 1.2 * size
        + 1.0 * dt_pen
        + 0.9 * squareness
    ) * asymmetry




def _grid_score(
    arr,
    x: int,
    y: int,
    w: int,
    h: int,
    rows: int,
    cols: int,
    strict: bool,
) -> float:
    """``_score`` plus a bonus for edges landing exactly on cell borders.

    The coarse sweep (``strict=True``) insists on grid alignment, because it is
    the only cheap way to tell a playfield from any large rectangle.
    """
    if w < 30 or h < 30 or (w / cols) < 4 or (h / rows) < 4:
        return -1e9
    base = _score(arr, x, y, w, h, rows, cols)
    if base < -1e8:
        return base
    gray = arr.mean(axis=2)
    patch = gray[max(0, y) : y + h, max(0, x) : x + w]
    if patch.size == 0:
        return base
    gx = np.abs(np.diff(patch, axis=1)).mean(axis=0) if patch.shape[1] > 2 else np.zeros(1)
    gy = np.abs(np.diff(patch, axis=0)).mean(axis=1) if patch.shape[0] > 2 else np.zeros(1)
    col_on = col_total = row_on = row_total = 0.0
    for i in range(1, cols):
        p = int(round(i * w / cols))
        if 0 < p < gx.size:
            col_on += float(gx[max(0, p - 1) : p + 2].max())
            col_total += 1
        if 0 < p - 1 < gx.size:
            pass
    for i in range(1, rows):
        p = int(round(i * h / rows))
        if 0 < p < gy.size:
            row_on += float(gy[max(0, p - 1) : p + 2].max())
            row_total += 1
    line_x = col_on / max(1.0, col_total)
    line_y = row_on / max(1.0, row_total)
    mid_x = float(gx.mean()) if gx.size else 0.0
    mid_y = float(gy.mean()) if gy.size else 0.0
    # Grid lines are much stronger than the average column/row difference.
    sharp_x = (line_x + 4.0) / (mid_x + 4.0)
    sharp_y = (line_y + 4.0) / (mid_y + 4.0)
    sharp = (sharp_x + sharp_y) / 2.0
    bonus = 2.0 * min(max(sharp - 1.0, 0.0) / 2.0, 1.0)

    # A rectangle that is vertically offset from a real board still looks like
    # a grid, but its blocks appear to float or sink.  Only the true board has
    # gravity-consistent columns top-aligned with the row grid.
    offset_bonus = 0.0
    if w > 40 and h > 40 and (w / cols) >= 6 and (h / rows) >= 6:
        from ..vision import sample_cells as _sample

        patch = Image.fromarray(
            np.clip(arr[max(0, y) : y + h, max(0, x) : x + w], 0, 255).astype(np.uint8)
        )
        cells = _sample(patch, rows, cols, 0.34)
        _, g_here, _ = block_stats(cells, rows, cols)
        # Compare against the same window shifted by most of a cell: on the
        # real board the blocks sit on the row grid, on any other offset they
        # appear to float.
        best_other = 0.0
        cell_h = h / rows
        cell_w = w / cols
        for sdx, sdy in ((0, 0.7), (0, -0.7), (0.7, 0), (-0.7, 0)):
            sx = x + int(round(sdx * cell_w))
            sy = y + int(round(sdy * cell_h))
            patch2 = Image.fromarray(
                np.clip(arr[max(0, sy) : sy + h, max(0, sx) : sx + w], 0, 255).astype(np.uint8)
            )
            if patch2.size != patch.size:
                continue
            cells2 = _sample(patch2, rows, cols, 0.34)
            _, g2, _ = block_stats(cells2, rows, cols)
            best_other = max(best_other, g2)
        offset_bonus = 1.8 * max(0.0, g_here - 0.75 * best_other)
    bonus += offset_bonus
    if strict:
        return base * 0.6 + bonus * 1.4
    return base + bonus


@dataclass
class Detection:
    rect: Rect
    confidence: float






def _line_candidates(profile: np.ndarray, limit: int = 6, min_gap: int = 12) -> List[int]:
    """Strong straight-line positions from a difference profile."""
    if profile.size == 0:
        return []
    order = np.argsort(profile)[::-1]
    picked: List[int] = []
    for idx in order:
        i = int(idx)
        if profile[i] <= 0:
            break
        if all(abs(i - p) >= min_gap for p in picked):
            picked.append(i)
        if len(picked) >= limit:
            break
    return sorted(picked)


def detect_board_rect(
    image: Image.Image,
    rows: int = 20,
    cols: int = 10,
    aspects: Sequence[float] = DEFAULT_ASPECTS,
) -> Optional[Detection]:
    """Find the most likely playfield rectangle inside ``image``.

    Playfields are bounded by long straight edges, so the search starts from the
    strongest vertical / horizontal lines of the screenshot (plus the image
    border) and scores every rectangle those lines can form with
    :func:`_grid_score`.  A short refine pass then snaps the winner exactly onto
    the detected grid.
    """
    W, H = image.size
    if W < 60 or H < 60 or rows < 4 or cols < 2:
        return None
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    gray = arr.mean(axis=2)

    dx = np.abs(np.diff(gray, axis=1))
    dy = np.abs(np.diff(gray, axis=0))
    # Straight lines show up as columns / rows with consistently high contrast.
    col_profile = dx.mean(axis=0) + 12.0 * (dx > 18).mean(axis=0)
    row_profile = dy.mean(axis=1) + 12.0 * (dy > 18).mean(axis=1)

    xs = _line_candidates(col_profile, 6, max(8, W // 80))
    ys = _line_candidates(row_profile, 8, max(8, H // 80))
    xs = sorted({0, W - 1, *[x for x in xs if 0 < x < W - 1]})
    ys = sorted({0, H - 1, *[y for y in ys if 0 < y < H - 1]})

    best: Optional[Detection] = None

    def consider(x0: int, y0: int, w: int, h: int) -> None:
        nonlocal best
        if w < W * 0.06 or h < H * 0.08:
            return
        ratio = w / h
        if not any(abs(ratio - a) <= 0.05 for a in aspects):
            return
        score = _grid_score(arr, x0, y0, w, h, rows, cols, strict=False)
        if score < -1e8:
            return
        if best is None or score > best.confidence:
            best = Detection(Rect(int(x0), int(y0), int(w), int(h)), float(score))

    for i, x0 in enumerate(xs):
        for x1 in xs[i + 1 :]:
            w = x1 - x0
            if w < 40:
                continue
            for j, y0 in enumerate(ys):
                for y1 in ys[j + 1 :]:
                    h = y1 - y0
                    if h < H * 0.10:
                        continue
                    consider(x0, y0, w, h)

    if best is None:
        return None

    # Refine: search a small neighbourhood of the winner for the best score.
    seed = best
    aspect = seed.rect.w / max(1, seed.rect.h)
    for step in (0.02, 0.008):
        cur = best.rect
        for dw in (-step, 0.0, step):
            w = int(round(cur.w * (1 + dw)))
            h = int(round(w / aspect))
            if w < 40 or h < 40 or w > W or h > H:
                continue
            for dxr in (-step, 0.0, step):
                for dyr in (-step, 0.0, step):
                    x = int(round(cur.x + cur.w * dxr))
                    y = int(round(cur.y + cur.h * dyr))
                    consider(x, y, w, h)

    # Pull in any 1px slack so the selection sits exactly on the board border.
    rect = best.rect
    for _ in range(3):
        grown = None
        for dx0, dy0, dx1, dy1 in ((-1, 0, 0, 0), (0, -1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)):
            cand = Rect(rect.x + dx0, rect.y + dy0, rect.w + dx1 - dx0, rect.h + dy1 - dy0)
            if cand.x < 0 or cand.y < 0 or cand.right > W or cand.bottom > H:
                continue
            score = _grid_score(arr, cand.x, cand.y, cand.w, cand.h, rows, cols, strict=False)
            if score > best.confidence + 0.01:
                grown = Detection(cand, float(score))
                break
        if grown is None:
            break
        best = grown
        rect = best.rect

    return _finalise(best, W, H, aspects)


def _finalise(
    best: Optional[Detection],
    W: int,
    H: int,
    aspects: Sequence[float] = DEFAULT_ASPECTS,
) -> Optional["Detection"]:
    if best is None:
        return None
    rect = best.rect
    if rect.w < W * 0.06 or rect.h < H * 0.08:
        return None
    # Snap the height to the closest supported aspect ratio: games use a fixed
    # 10x20 (or 10x22) grid, so this removes a common source of drift.
    aspect = rect.w / max(1, rect.h)
    target = min(aspects, key=lambda a: abs(a - aspect))
    new_h = int(round(rect.w / target))
    if abs(new_h - rect.h) <= max(6, rect.h * 0.08):
        new_y = rect.y + (rect.h - new_h) // 2
        new_y = max(0, min(new_y, H - new_h))
        rect = Rect(rect.x, new_y, rect.w, new_h)
    return Detection(rect, best.confidence)


def snap_to_window(info_rect: Rect, board: Rect) -> Rect:
    """Translate a board rectangle relative to a window into screen pixels."""
    return Rect(board.x + info_rect.x, board.y + info_rect.y, board.w, board.h)
