"""Regression tests for the focus / lag fixes after the first real play-test.

The first build grabbed the keyboard focus on every frame *and* happily
targeted its own window, so the user was thrown out of their browser, the
desktop stuttered, and no key ever reached the game.  These tests pin down the
three rules that keep that from happening again:

1. our own overlay is never chosen as the game window;
2. the focus is only checked every ``FOCUS_CHECK_INTERVAL`` seconds, and never
   touched while the user is in another application;
3. no subprocesses are spawned per frame when the window tools are missing.
"""

import subprocess
import time
import unittest
from unittest import mock

from tetribot import bot as B
from tetribot import keys as K
from tetribot.vision import Rect

FAKE_WINDOWS = [
    K.WindowInfo(title="TETRI Bot", rect=Rect(80, 60, 800, 620), wid=11),
    K.WindowInfo(title="tetr.io — Mozilla Firefox", rect=Rect(0, 0, 1600, 900), wid=22),
    K.WindowInfo(title="Terminal", rect=Rect(0, 0, 900, 500), wid=33),
]


class FakeWindowTests(unittest.TestCase):
    def setUp(self):
        self._patch = mock.patch.object(K, "list_windows", return_value=list(FAKE_WINDOWS))
        self._patch.start()
        self.addCleanup(self._patch.stop)

    def test_own_overlay_is_never_the_game_window(self):
        # "tetri" is in DEFAULT keys' keywords *and* in our own title.
        info = K.find_window("", ["tetris", "tetri", "tetr.io"])
        self.assertIsNotNone(info)
        self.assertEqual(info.wid, 22)
        self.assertFalse(K.looks_like_self(info.title))

    def test_overlay_title_hint_is_ignored(self):
        # A saved config that pointed at our own window must not stick.
        info = K.find_window("TETRI Bot", ["tetris", "tetri", "tetr.io"])
        self.assertIsNotNone(info)
        self.assertNotEqual(info.wid, 11)

    def test_looks_like_self(self):
        self.assertTrue(K.looks_like_self("TETRI Bot"))
        self.assertTrue(K.looks_like_self("tetribot overlay"))
        self.assertFalse(K.looks_like_self("Tetris"))
        self.assertFalse(K.looks_like_self(""))

    def test_is_valid_target(self):
        self.assertFalse(K.is_valid_target(None))
        self.assertFalse(K.is_valid_target(FAKE_WINDOWS[0]))
        self.assertTrue(K.is_valid_target(FAKE_WINDOWS[1]))


class _FakeCapture:
    def grab(self, rect):
        return None

    def virtual_screen(self):
        return Rect(0, 0, 1920, 1080)


class _FakeKeys:
    available = True
    status = mock.MagicMock(available=True, hint="")

    def press(self, action, hold=0.01):
        return True


class LoopCostTests(unittest.TestCase):
    def make_bot(self):
        config = B.BotConfigView(board_rect=Rect(0, 0, 300, 600))
        return B.TetrisBot(config, capture=_FakeCapture(), keys=_FakeKeys(), log=lambda *_: None)

    def test_ensure_focus_is_throttled(self):
        bot = self.make_bot()
        with mock.patch.object(B, "active_window", return_value="Terminal") as active:
            for _ in range(100):
                bot._ensure_focus()
        self.assertLessEqual(active.call_count, 2)

    def test_ensure_focus_never_steals_focus_from_other_apps(self):
        bot = self.make_bot()
        bot.set_target(K.WindowInfo(title="tetr.io", rect=Rect(0, 0, 800, 600), wid=22))
        with mock.patch.object(B, "active_window", return_value="Terminal"), \
                mock.patch.object(B, "set_input_focus") as focus:
            self.assertTrue(bot._ensure_focus(force=True))
        focus.assert_not_called()

    def test_ensure_focus_reclaims_the_keyboard_from_our_own_window(self):
        bot = self.make_bot()
        bot.set_target(K.WindowInfo(title="tetr.io", rect=Rect(0, 0, 800, 600), wid=22))
        with mock.patch.object(B, "active_window", return_value="TETRI Bot"), \
                mock.patch.object(B, "set_input_focus", return_value=True) as focus:
            self.assertTrue(bot._ensure_focus(force=True))
        focus.assert_called_once()
        # ... without raising the game over the user's desktop
        self.assertFalse(focus.call_args.kwargs.get("raise_window", False))

    def test_no_window_means_no_focus_magic(self):
        bot = self.make_bot()
        with mock.patch.object(B, "active_window", return_value=None), \
                mock.patch.object(B, "set_input_focus") as focus:
            self.assertTrue(bot._ensure_focus(force=True))
        focus.assert_not_called()

    def test_set_target_rejects_the_overlay(self):
        bot = self.make_bot()
        self.assertIsNone(bot.set_target(K.WindowInfo(title="TETRI Bot", rect=Rect(0, 0, 1, 1))))
        self.assertIsNone(bot.window)

    def test_loop_spawns_no_subprocesses(self):
        bot = self.make_bot()
        calls = []

        def counting(*args, **kwargs):
            calls.append(args[0] if args else None)
            return subprocess.CompletedProcess(args[0] if args else [], 1, "", "")

        K._TOOL_CACHE.clear()
        with mock.patch("subprocess.run", counting), \
                mock.patch.object(B, "active_window", return_value="Terminal"):
            bot.start()
            time.sleep(1.0)
            bot.stop()
        # One-shot probes (has_tool) are allowed to run at most once each.
        self.assertLessEqual(len(calls), 3, calls)


if __name__ == "__main__":
    unittest.main()
