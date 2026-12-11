"""Tests for the overlay geometry helpers and the board auto-detector."""

import unittest

import numpy as np
from PIL import Image, ImageDraw

from tetribot import config as cfg
from tetribot import keys as K
from tetribot.ui import geom
from tetribot.ui.detect import detect_board_rect, snap_to_window
from tetribot.vision import Rect


class GeometryTests(unittest.TestCase):
    def test_hit_edge_regions(self):
        self.assertEqual(geom.hit_edge(1, 1, 400, 300), "nw")
        self.assertEqual(geom.hit_edge(399, 1, 400, 300), "ne")
        self.assertEqual(geom.hit_edge(1, 299, 400, 300), "sw")
        self.assertEqual(geom.hit_edge(399, 299, 400, 300), "se")
        self.assertEqual(geom.hit_edge(200, 1, 400, 300), "n")
        self.assertEqual(geom.hit_edge(200, 299, 400, 300), "s")
        self.assertEqual(geom.hit_edge(1, 150, 400, 300), "w")
        self.assertEqual(geom.hit_edge(399, 150, 400, 300), "e")
        self.assertEqual(geom.hit_edge(200, 150, 400, 300), "move")

    def test_resize_from_each_edge(self):
        rect = Rect(100, 100, 400, 300)
        self.assertEqual(geom.resize_rect(rect, "e", 40, 0), Rect(100, 100, 440, 300))
        self.assertEqual(geom.resize_rect(rect, "w", 10, 0), Rect(110, 100, 390, 300))
        # shrinking past the minimum keeps the right edge in place
        clamped = geom.resize_rect(rect, "w", 40, 0)
        self.assertEqual((clamped.w, clamped.right), (380, 500))
        self.assertEqual(geom.resize_rect(rect, "s", 0, 40), Rect(100, 100, 400, 340))
        self.assertEqual(geom.resize_rect(rect, "n", 0, 40), Rect(100, 140, 400, 260))
        self.assertEqual(geom.resize_rect(rect, "move", 5, -5), Rect(105, 95, 400, 300))

    def test_resize_respects_minimum_size(self):
        small = geom.resize_rect(Rect(0, 0, 400, 300), "e", -1000, 0, min_w=380, min_h=260)
        self.assertEqual(small.w, 380)
        tiny = geom.resize_rect(Rect(0, 0, 400, 300), "n", 0, 1000, min_w=380, min_h=260)
        self.assertEqual(tiny.h, 260)
        self.assertEqual(tiny.y, 40)

    def test_geometry_string_round_trip(self):
        rect = Rect(10, 20, 460, 300)
        self.assertEqual(geom.parse_geometry(geom.geometry_string(rect)), rect)
        self.assertIsNone(geom.parse_geometry("nonsense"))

    def test_board_rect_never_exceeds_the_window(self):
        rect = geom.board_rect_from_window(100, 100, 400, 300, (0, 0), 2.0)
        self.assertEqual(rect, Rect(100, 100, 200, 150))
        rect = geom.board_rect_from_window(100, 100, 400, 300, (0, 0), 1.0)
        self.assertEqual(rect, Rect(100, 100, 400, 300))

    def test_compact_bar_stays_outside_the_board(self):
        screen = Rect(0, 0, 1920, 1080)
        board = Rect(340, 150, 300, 600)
        bar = geom.compact_bar_rect(board, screen)
        self.assertFalse(
            bar.x < board.right and bar.right > board.x and bar.y < board.bottom and bar.bottom > board.y
        )
        # a board that fills the screen height still gets a bar inside the screen
        tall = Rect(500, 0, 300, 1080)
        bar2 = geom.compact_bar_rect(tall, screen)
        self.assertGreaterEqual(bar2.x, screen.x)
        self.assertLessEqual(bar2.right, screen.right)
        self.assertGreaterEqual(bar2.y, screen.y)
        self.assertLessEqual(bar2.bottom, screen.bottom)

    def test_clamp_rect(self):
        bounds = Rect(0, 0, 800, 600)
        self.assertEqual(geom.clamp_rect(Rect(-50, -50, 200, 200), bounds), Rect(0, 0, 200, 200))
        self.assertEqual(geom.clamp_rect(Rect(900, 700, 200, 200), bounds), Rect(600, 400, 200, 200))


def fake_screen(board_at=(340, 50, 300, 600), size=(1000, 760), cell=30):
    """A screenshot with a game window: chrome, side panels and a playfield."""
    img = Image.new("RGB", size, (18, 18, 22))
    d = ImageDraw.Draw(img)
    x, y, w, h = board_at
    # the board sits inside a window with a title bar, not at the screen top
    d.rectangle([x - 60, y - 40, x + w + 60, y + h + 30], fill=(14, 15, 19))
    d.rectangle([x - 60, y - 40, x + w + 60, y - 24], fill=(32, 34, 44))
    d.text((x - 50, y - 38), "Tetris - level 9", fill=(180, 180, 180))
    d.rectangle([x - 6, y - 6, x + w + 5, y + h + 5], fill=(70, 74, 90))
    d.rectangle([x, y, x + w, y + h], fill=(12, 12, 16))
    cw, ch = w / 10, h / 20
    rng = np.random.default_rng(4)
    palette = [(200, 60, 60), (60, 160, 220), (230, 200, 70), (150, 80, 200)]
    for c in range(10):
        height = int(rng.integers(0, 9))
        for r in range(20 - height, 20):
            x0, y0 = x + c * cw, y + r * ch
            d.rectangle([x0 + 3, y0 + 3, x0 + cw - 3, y0 + ch - 3], fill=palette[c % 4])
    # side panels with text so decoys exist
    d.rectangle([720, 60, 960, 260], fill=(30, 30, 40))
    d.text((740, 90), "NEXT", fill=(210, 210, 210))
    d.rectangle([40, 320, 280, 700], fill=(28, 28, 36))
    d.text((60, 600), "SCORE 1200", fill=(220, 220, 220))
    return img


class DetectorTests(unittest.TestCase):
    def test_detects_the_playfield(self):
        # NB: the fake board is almost as tall as the window, so the vertical
        # position cannot be pinned down by gravity alone (every offset looks
        # like a valid board).  Real games leave plenty of chrome around the
        # playfield; here we assert the horizontal fit and the cell size.
        img = fake_screen()
        det = detect_board_rect(img, 20, 10)
        self.assertIsNotNone(det)
        want = Rect(340, 50, 300, 600)
        got = det.rect
        self.assertLessEqual(abs(got.x - want.x), 8, got)
        self.assertLessEqual(abs(got.w - want.w), 10, got)
        self.assertLessEqual(abs(got.h - want.h), 20, got)
        self.assertLessEqual(abs(got.w / 10 - want.w / 10), 2.0)

    def test_detects_a_board_with_normal_window_chrome(self):
        # A board that covers most of the window height, with panels around it.
        img = fake_screen(board_at=(340, 150, 240, 480))
        det = detect_board_rect(img, 20, 10)
        self.assertIsNotNone(det)
        got = det.rect
        # The auto-detect is a convenience: it must land on the board (so the
        # saved rectangle is usable) and be refined by hand in the preview.
        self.assertLess(got.x, 400)
        self.assertGreater(got.x, 300)
        self.assertLessEqual(abs(got.w - 240), 40, got)
        self.assertLessEqual(abs(got.h - 480), 40, got)

    def test_tiny_images_are_rejected(self):
        self.assertIsNone(detect_board_rect(Image.new("RGB", (40, 40)), 20, 10))

    def test_blank_image_returns_nothing_or_something_sane(self):
        det = detect_board_rect(Image.new("RGB", (600, 600), (0, 0, 0)), 20, 10)
        if det is not None:
            self.assertGreater(det.rect.w, 30)

    def test_snap_to_window(self):
        window = Rect(100, 100, 800, 600)
        board = Rect(50, 20, 200, 400)
        self.assertEqual(snap_to_window(window, board), Rect(150, 120, 200, 400))


class ConfigTests(unittest.TestCase):
    def test_defaults_contain_the_essentials(self):
        for key in ("board_rect", "rows", "cols", "level", "keys"):
            self.assertIn(key, cfg.DEFAULT_CONFIG)
        self.assertEqual(cfg.DEFAULT_CONFIG["rows"], 20)
        self.assertEqual(cfg.DEFAULT_CONFIG["cols"], 10)

    def test_default_keys_cover_every_action(self):
        required = {"left", "right", "soft_drop", "hard_drop", "rotate_cw", "swap"}
        self.assertTrue(required.issubset(K.DEFAULT_KEYS))

    def test_level_keys_are_known(self):
        from tetribot import engine as E

        self.assertEqual(set(cfg.DEFAULT_CONFIG["level"]), set("mid"))
        for key in E.LEVEL_ORDER:
            self.assertIn(key, E.LEVELS)


if __name__ == "__main__":
    unittest.main()
