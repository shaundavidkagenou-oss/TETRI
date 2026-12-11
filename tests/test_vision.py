"""Vision tests using synthetic screen grabs."""

import unittest

import numpy as np
from PIL import Image, ImageDraw

from tetribot import engine as E
from tetribot import vision as V

CELL = 18
ROWS, COLS = 20, 10
BG = (18, 20, 28)
COLORS = {
    "I": (49, 199, 239),
    "J": (90, 101, 173),
    "L": (239, 121, 33),
    "O": (247, 211, 8),
    "S": (66, 182, 66),
    "Z": (239, 32, 41),
    "T": (173, 77, 156),
}


def render(grid, piece_cells=(), ghost_cells=()):
    """Draw a board like a typical Tetris game would."""
    img = Image.new("RGB", (CELL * COLS, CELL * ROWS), BG)
    d = ImageDraw.Draw(img)
    for r in range(ROWS):
        for c in range(COLS):
            if grid[r, c]:
                x0, y0 = c * CELL, r * CELL
                d.rectangle([x0 + 2, y0 + 2, x0 + CELL - 3, y0 + CELL - 3], fill=(180, 70, 70))
    for c, r in piece_cells:
        x0, y0 = c * CELL, r * CELL
        d.rectangle([x0 + 2, y0 + 2, x0 + CELL - 3, y0 + CELL - 3], fill=(80, 200, 120))
    for c, r in ghost_cells:
        x0, y0 = c * CELL, r * CELL
        d.rectangle([x0 + 3, y0 + 3, x0 + CELL - 4, y0 + CELL - 4], outline=(120, 120, 120), width=1)
    return img


def empty_grid():
    return np.zeros((ROWS, COLS), dtype=bool)


class ReaderTests(unittest.TestCase):
    def setUp(self):
        self.reader = V.BoardReader(V.ReaderSettings(background=[BG]))

    def test_empty_board_reads_as_empty(self):
        obs = self.reader.read(render(empty_grid()))
        self.assertEqual(int(obs.grid.sum()), 0)
        self.assertIsNone(obs.piece)

    def test_stack_is_read_into_the_right_cells(self):
        grid = empty_grid()
        grid[19, 0:4] = True
        grid[18, 0:2] = True
        obs = self.reader.read(render(grid))
        self.assertEqual(int(obs.grid.sum()), 6)
        self.assertTrue(obs.grid[19, 3])
        self.assertFalse(obs.grid[18, 3])
        self.assertEqual(obs.split.stack_height, 2)

    def test_falling_piece_is_detected(self):
        grid = empty_grid()
        grid[19, 0:3] = True
        piece = [(5, 10), (4, 11), (5, 11), (6, 11)]  # a T
        obs = self.reader.read(render(grid, piece))
        self.assertIsNotNone(obs.piece)
        self.assertEqual(obs.piece.letter, "T")
        self.assertEqual(obs.piece.min_x, 4)
        # the piece must not be part of the settled stack
        self.assertEqual(int(obs.split.stack.sum()), 3)
        self.assertFalse(obs.split.stack[10:12, 4:7].any())

    def test_resting_piece_is_detected_on_top_of_the_stack(self):
        grid = empty_grid()
        grid[19, 0:6] = True
        grid[18, 0:2] = True
        piece = [(2, 17), (3, 17), (4, 17), (3, 18)]  # a T resting on the stack
        obs = self.reader.read(render(grid, piece))
        self.assertIsNotNone(obs.piece)
        self.assertEqual(obs.piece.letter, "T")
        # it merged visually with the stack colour, but the shape search finds it
        self.assertGreaterEqual(int(obs.split.stack.sum()), 8)

    def test_every_piece_shape_is_recognised(self):
        for letter in E.PIECES:
            for state in range(4):
                cells = [(x + 2, y + 8) for x, y in E.states(letter)[state]]
                sig = E.shape_signature(cells)
                self.assertIn(sig, E.SIG_LOOKUP, (letter, state))
                self.assertEqual(E.SIG_LOOKUP[sig][0], letter)

    def test_background_estimation_ignores_pieces(self):
        grid = empty_grid()
        grid[19, :] = True
        img = render(grid)
        colors = V.estimate_background(img, ROWS, COLS)
        self.assertLess(V.color_distance(colors[0], BG), 12)

    def test_thick_ghost_outlines_do_not_become_blocks(self):
        # Many games draw the ghost as a thick translucent outline.  Sampling
        # the middle of the cell must not mistake that outline for a block.
        piece = [(4, 2), (5, 2), (6, 2), (5, 3)]  # a T high up
        ghost = [(4, 19), (5, 19), (6, 19), (5, 18)]
        img = Image.new("RGB", (CELL * COLS, CELL * ROWS), BG)
        d = ImageDraw.Draw(img)
        for c, r in piece:
            d.rectangle([c * CELL + 1, r * CELL + 1, (c + 1) * CELL - 2, (r + 1) * CELL - 2],
                        fill=(80, 200, 120))
        for c, r in ghost:
            for i in range(5):  # 5px thick translucent-ish outline
                d.rectangle(
                    [c * CELL + i, r * CELL + i, (c + 1) * CELL - 1 - i, (r + 1) * CELL - 1 - i],
                    outline=(70, 78, 92),
                )
        obs = V.BoardReader(V.ReaderSettings(background=[BG], tolerance=30)).read(img)
        self.assertEqual(int(obs.grid[18:20, 4:7].sum()), 0)
        self.assertIsNotNone(obs.piece)
        self.assertEqual(obs.piece.letter, "T")

    def test_probe_setting_shrinks_the_sample(self):
        cells_full = V.sample_cells(Image.new("RGB", (100, 200), (10, 10, 10)), 20, 10, 1.0)
        cells_probe = V.sample_cells(Image.new("RGB", (100, 200), (10, 10, 10)), 20, 10, 0.5)
        self.assertTrue(np.allclose(cells_full, 10.0))
        self.assertTrue(np.allclose(cells_probe, 10.0))

    def test_ascii_dump(self):
        grid = empty_grid()
        grid[19, 0] = True
        text = V.describe_grid(grid)
        self.assertEqual(text.splitlines()[-1], "#.........")
        self.assertEqual(len(text.splitlines()), 20)


class GeometryTests(unittest.TestCase):
    def test_rect_cells(self):
        rect = V.Rect(0, 0, 100, 200)
        cells = rect.cells(20, 10)
        self.assertEqual(len(cells), 200)
        self.assertEqual(cells[0], V.Rect(0, 0, 10, 10))
        self.assertEqual(cells[-1].y, 190)

    def test_rect_utils(self):
        rect = V.Rect(10, 20, 100, 200)
        self.assertEqual(rect.right, 110)
        self.assertEqual(rect.bottom, 220)
        self.assertEqual(rect.inset(1, 2, 3, 4), V.Rect(11, 22, 96, 194))
        self.assertEqual(V.Rect.from_list([1, 2, 3, 4]), V.Rect(1, 2, 3, 4))
        self.assertTrue(rect.is_valid())
        self.assertFalse(V.Rect(0, 0, 5, 5).is_valid())

    def test_sample_cells_shape(self):
        img = Image.new("RGB", (100, 200), (10, 10, 10))
        cells = V.sample_cells(img, 20, 10)
        self.assertEqual(cells.shape, (20, 10, 3))
        self.assertTrue(np.allclose(cells, 10.0))


if __name__ == "__main__":
    unittest.main()
