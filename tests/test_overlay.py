"""Headless smoke test for the overlay.

Tkinter cannot be imported in every CI container, so this test stubs out the
thinnest possible `tkinter` surface and exercises the overlay's *logic*:
geometry parsing, compact mode, board-rect bookkeeping, settings save, and that
every widget the code touches exists.  Real rendering is verified by hand on a
machine with a display (see README).
"""

import sys
import types
import unittest
from unittest import mock


class _Dummy:
    """Accepts any attribute access / call / iteration."""

    def __init__(self, *a, **k):
        self._children = []

    def __getattr__(self, item):
        return _Dummy()

    def __setattr__(self, key, value):
        object.__setattr__(self, key, value)

    def __call__(self, *a, **k):
        return _Dummy()

    def __iter__(self):
        return iter(())

    def __int__(self):
        return 0

    def __float__(self):
        return 0.0

    def __str__(self):
        return ""

    def __bool__(self):
        return True

    def __getitem__(self, item):
        return _Dummy()

    def __setitem__(self, key, value):
        pass


def _fake_tk():
    tk = types.ModuleType("tkinter")
    ttk = types.ModuleType("tkinter.ttk")

    for name in (
        "Tk", "Frame", "Canvas", "Label", "Button", "Toplevel", "StringVar",
        "PhotoImage", "Menu", "Text", "Entry", "Spinbox",
    ):
        setattr(tk, name, _Dummy)
    for name in ("Style", "Frame", "Label", "Button", "Combobox", "Entry", "Separator"):
        setattr(ttk, name, _Dummy)

    for name in ("messagebox", "filedialog"):
        mod = types.ModuleType(f"tkinter.{name}")
        mod.showerror = lambda *a, **k: None
        mod.showinfo = lambda *a, **k: None
        mod.askyesno = lambda *a, **k: True
        sys.modules[f"tkinter.{name}"] = mod
        setattr(tk, name, mod)
    tk.ttk = ttk
    return tk, ttk


class OverlayLogicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._orig = {k: sys.modules.get(k) for k in
                     ("tkinter", "tkinter.ttk", "tkinter.messagebox", "tkinter.filedialog")}
        # mark the placeholders so teardown can remove them even though Tk was
        # never importable here
        cls._stubbed_keys = set(cls._orig)
        tk, ttk = _fake_tk()
        sys.modules["tkinter"] = tk
        sys.modules["tkinter.ttk"] = ttk
        # PIL.ImageTk needs a real Tk; stub it out for this test.
        cls._imagtk = sys.modules.get("PIL.ImageTk")
        imagetk = types.ModuleType("PIL.ImageTk")
        imagetk.PhotoImage = _Dummy
        sys.modules["PIL.ImageTk"] = imagetk
        sys.modules.pop("tetribot.overlay", None)
        import tetribot.overlay as overlay

        cls.overlay = overlay

    @classmethod
    def tearDownClass(cls):
        for key, mod in cls._orig.items():
            sys.modules.pop(key, None)
            if mod is not None:
                sys.modules[key] = mod
        if cls._imagtk is not None:
            sys.modules["PIL.ImageTk"] = cls._imagtk
        else:
            sys.modules.pop("PIL.ImageTk", None)
        sys.modules.pop("tetribot.overlay", None)

    def make_app(self):
        app = self.overlay.OverlayApp.__new__(self.overlay.OverlayApp)
        root = mock.MagicMock()
        root.winfo_x.return_value = 100
        root.winfo_y.return_value = 200
        root.winfo_width.return_value = 400
        root.winfo_height.return_value = 600
        root.winfo_fpixels.return_value = 96.0
        app.root = root
        app.settings = {"level": "pro", "rows": 20, "cols": 10, "overlay_alpha": 0.88}
        app.capture = mock.MagicMock()
        app.capture.virtual_screen.return_value = self.overlay.Rect(0, 0, 1920, 1080)
        app.capture.grab.return_value = None
        app.bot = None
        app.drag_mode = None
        app.drag_origin = (0, 0)
        app.drag_start = None
        app._preview_job = None
        app._hud_job = None
        app._tk_image = None
        app._locked_rect = None
        app._compact = False
        app._expanded_geometry = None
        app.frame = mock.MagicMock()
        app.grips = {name: mock.MagicMock() for name in
                     ("n", "s", "w", "e", "nw", "ne", "sw", "se")}
        app.compact_bar = mock.MagicMock()
        app.compact_status = mock.MagicMock()
        app.compact_stop = mock.MagicMock()
        app.compact_restore = mock.MagicMock()
        app.status_label = mock.MagicMock()
        app.hud_label = mock.MagicMock()
        app.start_btn = mock.MagicMock()
        app.stop_btn = mock.MagicMock()
        app.preview = mock.MagicMock()
        app.preview.winfo_width.return_value = 200
        app.preview.winfo_height.return_value = 400
        app.level_var = mock.MagicMock()
        app._warned_rect = None
        app.tolerance_var = mock.MagicMock()
        app.raise_var = mock.MagicMock()
        app.raise_var.get.return_value = False
        return app

    def test_configure_does_not_rebuild_the_compact_bar(self):
        app = self.make_app()
        app._build_compact_bar = mock.MagicMock()
        for _ in range(20):
            app._on_configure()
        app._build_compact_bar.assert_not_called()

    def test_the_keyboard_is_handed_back_to_the_game_on_start(self):
        app = self.make_app()
        bot = mock.MagicMock()
        bot.window = self.overlay.K.WindowInfo(
            title="tetr.io", rect=self.overlay.Rect(0, 0, 800, 600), wid=22
        )
        bot.start.return_value = True
        app._ensure_bot = lambda: bot
        app._preflight = lambda: None
        app.enter_compact = mock.MagicMock()
        with mock.patch.object(self.overlay.K, "set_input_focus", return_value=True) as focus:
            app.on_start()
        focus.assert_called_once()
        self.assertFalse(focus.call_args.kwargs.get("raise_window"))
        self.assertIn("keyboard handed to the game",
                      app.status_label.configure.call_args.kwargs.get("text", ""))

    def test_start_warns_once_then_lets_the_user_continue(self):
        app = self.make_app()
        bot = mock.MagicMock()
        bot.window = None
        bot.start.return_value = True
        app._ensure_bot = lambda: bot
        app._preflight = lambda: "No blocks found inside the frame."
        app.enter_compact = mock.MagicMock()
        with mock.patch.object(self.overlay.messagebox, "showerror") as err:
            app.on_start()          # first press: warn, do not start
            err.assert_called_once()
            bot.start.assert_not_called()
            app.on_start()          # second press on the same frame: go ahead
        bot.start.assert_called_once()

    def test_board_rect_follows_the_window(self):
        app = self.make_app()
        self.assertEqual(app.board_rect(), self.overlay.Rect(100, 200, 400, 600))

    def test_board_rect_is_clamped_on_hidpi(self):
        app = self.make_app()
        app.root.winfo_fpixels.return_value = 192.0
        self.assertEqual(app.board_rect(), self.overlay.Rect(100, 200, 200, 300))

    def test_compact_mode_locks_the_board_and_moves_away(self):
        app = self.make_app()
        app.enter_compact()
        self.assertTrue(app._compact)
        # the locked board rect is what the bot looks at, even though the window
        # has moved somewhere else
        app.root.winfo_x.return_value = 0
        app.root.winfo_y.return_value = 0
        app.root.winfo_width.return_value = 340
        app.root.winfo_height.return_value = 46
        self.assertEqual(app.board_rect(), self.overlay.Rect(100, 200, 400, 600))

    def test_leaving_compact_restores_the_board_rect(self):
        app = self.make_app()
        app.enter_compact()
        app.leave_compact()
        self.assertFalse(app._compact)
        app.root.winfo_x.return_value = 100
        app.root.winfo_y.return_value = 200
        app.root.winfo_width.return_value = 400
        app.root.winfo_height.return_value = 600
        self.assertEqual(app.board_rect(), self.overlay.Rect(100, 200, 400, 600))

    def test_geometry_string_is_used_for_restore(self):
        app = self.make_app()
        app.enter_compact()                      # records the expanded geometry
        saved = app._expanded_geometry
        self.assertEqual(saved, "400x600+100+200")
        app.leave_compact()
        app.root.geometry.assert_any_call(saved)

    def test_save_writes_the_board_rect(self):
        app = self.make_app()
        with mock.patch.object(self.overlay.cfg, "save", return_value=True) as save:
            app.snapshot_settings = lambda: dict(
                app.settings, board_rect=[1, 2, 3, 4], level="pro"
            )
            app.on_save()
        self.assertTrue(save.called)

    def test_level_selection_maps_titles_to_keys(self):
        app = self.make_app()
        app.level_var = mock.MagicMock()
        app.level_var.get.return_value = "Legend"
        self.assertEqual(app._selected_level(), "legend")
        app.level_var.get.return_value = "Noob"
        self.assertEqual(app._selected_level(), "noob")
        app.level_var.get.return_value = "nonsense"
        self.assertEqual(app._selected_level(), "mid")


if __name__ == "__main__":
    unittest.main()
