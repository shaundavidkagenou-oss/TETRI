"""The transparent, resizable overlay window.

What it does
------------
* Floats on top of every other window, semi transparent, with a bright green
  frame and eight drag handles (four edges, four corners) so you can size it to
  exactly match the playfield.  Drag inside the window to move it; arrow keys
  nudge it, Shift+arrows resize it.
* Shows a *live preview* of what the bot sees: the captured board with a 20x10
  cell grid drawn over it, plus the detected falling piece outlined.  If the
  grid lines up with the blocks, the bot will work.
* **Save** writes the geometry (and colours) to ``~/.tetribot/config.json``.
* **Start bot** locks the selection in and starts playing immediately.
* **Detect game window** finds the Tetris window, focuses it, and tries to snap
  the overlay onto the board automatically.
* **Auto-calibrate colours** samples the empty board so blocks can be told
  apart from empty cells (do it while the board is empty).

The overlay is a thin shell around :mod:`tetribot.bot`.
"""

from __future__ import annotations

import platform
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Dict, Optional

from PIL import Image, ImageTk

from . import config as cfg
from . import engine as E
from . import keys as K
from . import vision as V
from .bot import BotConfigView, TetrisBot
from .capture import Capture
from .ui import geom
from .vision import Rect

SYSTEM = platform.system()

BG = "#0d1117"
PANEL = "#161b22"
PANEL_HI = "#21262d"
FG = "#e6edf3"
MUTED = "#8b949e"
ACCENT = "#3fb950"
ACCENT_DIM = "#238636"
WARN = "#d29922"
DANGER = "#f85149"
BORDER = "#3fb950"

GRIP = 7
MIN_W, MIN_H = 380, 260

LEVEL_COLORS = {
    "noob": "#7ee787",
    "mid": "#79c0ff",
    "pro": "#ffa657",
    "legend": "#ff7b72",
}


class OverlayApp:
    """The overlay GUI."""

    def __init__(self, root: tk.Tk, settings: Optional[Dict] = None) -> None:
        self.root = root
        self.settings = settings or cfg.load()
        self.capture = Capture(prefer_pillow=not bool(self.settings.get("prefer_mss", False)))
        self.bot: Optional[TetrisBot] = None

        self.drag_mode: Optional[str] = None
        self.drag_origin = (0, 0)
        self.drag_start: Optional[Rect] = None

        self._preview_job: Optional[str] = None
        self._hud_job: Optional[str] = None
        self._locked_rect: Optional[Rect] = None   # board rect while compacted
        self._compact = False
        self._expanded_geometry: Optional[str] = None
        self._tk_image: Optional[ImageTk.PhotoImage] = None
        self._last_preview_at = 0.0
        self._warned_rect: Optional[tuple] = None
        self.compact_bar: Optional[tk.Frame] = None

        self._style()
        self._build_window()
        self._build_widgets()
        self._bind_events()
        self._restore_geometry()
        self._on_level_changed()
        self._tick_preview()
        self._tick_hud()

    # ------------------------------------------------------------------
    # Chrome
    # ------------------------------------------------------------------
    def _style(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(".", background=BG, foreground=FG, font=("Segoe UI", 9))
        style.configure("TFrame", background=BG)
        style.configure("TLabel", background=BG, foreground=FG)
        style.configure("Muted.TLabel", background=BG, foreground=MUTED, font=("Segoe UI", 8))
        style.configure("Title.TLabel", background=BG, foreground=FG, font=("Segoe UI", 10, "bold"))
        style.configure(
            "TButton", background=PANEL_HI, foreground=FG, borderwidth=0, padding=(8, 4)
        )
        style.map("TButton", background=[("active", "#30363d"), ("pressed", "#21262d")])
        style.configure(
            "Accent.TButton", background=ACCENT_DIM, foreground="#ffffff",
            font=("Segoe UI", 9, "bold"),
        )
        style.map("Accent.TButton", background=[("active", ACCENT), ("pressed", ACCENT_DIM)])
        style.configure("Stop.TButton", background="#5a1e1b", foreground="#ffd8d6",
                        font=("Segoe UI", 9, "bold"))
        style.map("Stop.TButton", background=[("active", DANGER)])
        style.configure("TCombobox", fieldbackground=PANEL_HI, background=PANEL_HI,
                        foreground=FG, arrowcolor=FG, selectbackground=PANEL_HI,
                        selectforeground=FG)

    def _build_window(self) -> None:
        r = self.root
        r.title("TETRI Bot")
        r.configure(bg=BG)
        r.minsize(MIN_W, MIN_H)
        # Start on a sensible monitor and keep a usable size.
        r.geometry("460x300+80+80")
        r.resizable(True, True)
        r.attributes("-topmost", bool(self.settings.get("topmost", True)))
        try:
            r.attributes("-alpha", float(self.settings.get("overlay_alpha", 0.88)))
        except Exception:
            pass
        try:
            r.wm_attributes("-toolwindow", True)  # Windows: no taskbar entry
        except Exception:
            pass

    def _restore_geometry(self) -> None:
        value = str(self.settings.get("overlay_geometry") or "800x620+80+60")
        rect = geom.parse_geometry(value)
        if rect is None:
            rect = Rect(80, 60, 800, 620)
        self.root.geometry(geom.geometry_string(rect))
        self.root.update_idletasks()

    # ------------------------------------------------------------------
    # Widgets
    # ------------------------------------------------------------------
    def _build_widgets(self) -> None:
        # Green frame around everything (the "selection" indicator).
        self.frame = tk.Frame(self.root, bg=BORDER, bd=0, highlightthickness=0)
        self.frame.pack(fill="both", expand=True)

        inner = ttk.Frame(self.frame, style="TFrame")
        inner.pack(fill="both", expand=True, padx=2, pady=2)
        self.inner = inner

        header = ttk.Frame(inner, style="TFrame", cursor="fleur")
        header.pack(fill="x", padx=8, pady=(6, 2))
        ttk.Label(header, text="TETRI BOT", style="Title.TLabel").pack(side="left")
        self.geometry_label = ttk.Label(header, text="", style="Muted.TLabel")
        self.geometry_label.pack(side="right")
        header.bind("<ButtonPress-1>", self._start_drag)
        header.bind("<B1-Motion>", self._on_drag)
        header.bind("<ButtonRelease-1>", self._end_drag)

        body = ttk.Frame(inner, style="TFrame")
        body.pack(fill="both", expand=True, padx=8, pady=(0, 4))

        self.preview = tk.Canvas(
            body, bg=PANEL, highlightthickness=1, highlightbackground=ACCENT_DIM, bd=0,
            cursor="fleur",
        )
        self.preview.pack(side="left", fill="both", expand=True)
        self.preview.bind("<ButtonPress-1>", self._start_drag)
        self.preview.bind("<B1-Motion>", self._on_drag)
        self.preview.bind("<ButtonRelease-1>", self._end_drag)

        controls = ttk.Frame(body, style="TFrame", width=196)
        controls.pack(side="right", fill="y", padx=(8, 0))
        controls.pack_propagate(False)

        row = ttk.Frame(controls, style="TFrame")
        row.pack(fill="x", pady=(0, 2))
        ttk.Label(row, text="Bot level", style="TLabel").pack(side="left")
        self.level_var = tk.StringVar(value=self._level_title(str(self.settings.get("level", "mid"))))
        self.level_box = ttk.Combobox(
            row,
            textvariable=self.level_var,
            values=[E.LEVELS[k].title for k in E.LEVEL_ORDER],
            width=8,
            state="readonly",
        )
        self.level_box.pack(side="right")
        self.level_box.bind("<<ComboboxSelected>>", lambda _e: self._on_level_changed())

        self.level_blurb = ttk.Label(
            controls, text="", style="Muted.TLabel", wraplength=186, justify="left"
        )
        self.level_blurb.pack(fill="x", pady=(0, 6))

        self.tolerance_var = tk.DoubleVar(value=float(self.settings.get("tolerance", 42.0)))
        tol_row = ttk.Frame(controls, style="TFrame")
        tol_row.pack(fill="x", pady=(0, 4))
        ttk.Label(tol_row, text="Sensitivity", style="Muted.TLabel").pack(side="left")
        self.tolerance_label = ttk.Label(
            tol_row, text=f"{self.tolerance_var.get():.0f}", style="Muted.TLabel"
        )
        self.tolerance_label.pack(side="right")
        self.tolerance_scale = tk.Scale(
            controls,
            from_=16,
            to=90,
            orient="horizontal",
            variable=self.tolerance_var,
            showvalue=False,
            bg=BG,
            fg=MUTED,
            troughcolor=PANEL_HI,
            highlightthickness=0,
            bd=0,
            sliderlength=14,
            width=8,
            command=self._on_tolerance_changed,
        )
        self.tolerance_scale.pack(fill="x", pady=(0, 6))

        self.raise_var = tk.BooleanVar(value=bool(self.settings.get("raise_window", False)))
        self.raise_check = tk.Checkbutton(
            controls,
            text="Bring game window to front",
            variable=self.raise_var,
            command=self._on_raise_changed,
            bg=BG,
            fg=MUTED,
            activebackground=BG,
            activeforeground=FG,
            selectcolor=PANEL_HI,
            highlightthickness=0,
            bd=0,
            font=("Segoe UI", 8),
            anchor="w",
        )
        self.raise_check.pack(fill="x", pady=(0, 2))

        self.detect_btn = ttk.Button(
            controls, text="Detect game window", command=self.on_detect_game
        )
        self.detect_btn.pack(fill="x", pady=1)
        self.calib_btn = ttk.Button(
            controls, text="Auto-calibrate colours", command=self.on_calibrate
        )
        self.calib_btn.pack(fill="x", pady=1)

        self.window_label = ttk.Label(
            controls, text="window: -", style="Muted.TLabel", wraplength=186
        )
        self.window_label.pack(fill="x", pady=(4, 0))

        self.start_btn = ttk.Button(
            controls, text="Start bot", style="Accent.TButton", command=self.on_start
        )
        self.start_btn.pack(fill="x", pady=(8, 1))
        self.stop_btn = ttk.Button(
            controls, text="Stop", style="Stop.TButton", command=self.on_stop, state="disabled"
        )
        self.stop_btn.pack(fill="x", pady=1)

        save_row = ttk.Frame(controls, style="TFrame")
        save_row.pack(fill="x", pady=(8, 0))
        self.save_btn = ttk.Button(save_row, text="Save", command=self.on_save)
        self.save_btn.pack(side="left", fill="x", expand=True)
        self.save_close_btn = ttk.Button(
            save_row, text="Save & close", command=self.on_save_close
        )
        self.save_close_btn.pack(side="right", fill="x", expand=True, padx=(4, 0))

        status = ttk.Frame(inner, style="TFrame")
        status.pack(fill="x", padx=8, pady=(0, 6))
        self.status_label = ttk.Label(
            status, text="Drag the edges over your board, then Save", style="TLabel"
        )
        self.status_label.pack(side="left")
        self.hud_label = ttk.Label(status, text="", style="Muted.TLabel")
        self.hud_label.pack(side="right")

        # Resize handles, placed on top of the frame.
        self.grips: Dict[str, tk.Frame] = {}
        for name in geom.EDGES:
            cursor = geom.CURSORS[name]
            frame = tk.Frame(self.root, bg=BORDER, cursor=cursor, height=GRIP, width=GRIP)
            self.grips[name] = frame
            frame.bind("<ButtonPress-1>", lambda e, n=name: self._start_drag(e, n))
            frame.bind("<B1-Motion>", self._on_drag)
            frame.bind("<ButtonRelease-1>", self._end_drag)
        self._place_grips()
        self._build_compact_bar()

    def _place_grips(self) -> None:
        # Called on every <Configure> so the handles hug the window corners.
        for name, frame in self.grips.items():
            kw: Dict[str, object] = {}
            if "n" in name:
                kw.update(rely=0, y=0)
            if "s" in name:
                kw.update(rely=1, y=-GRIP)
            if "w" in name:
                kw.update(relx=0, x=0)
            if "e" in name:
                kw.update(relx=1, x=-GRIP)
            frame.place(relwidth=0, relheight=0, width=GRIP, height=GRIP, **kw)
            # stretch the edge handles to the full length of their edge
            if name in ("n", "s"):
                frame.place_configure(relwidth=1, width=-2 * GRIP, x=GRIP)
            elif name in ("w", "e"):
                frame.place_configure(relheight=1, height=-2 * GRIP, y=GRIP)

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------
    def _bind_events(self) -> None:
        r = self.root
        r.bind("<Configure>", self._on_configure)
        r.bind("<Escape>", lambda _e: self.on_stop())
        r.bind("<Control-s>", lambda _e: self.on_save())
        r.bind("<F1>", lambda _e: self.on_detect_game())
        r.bind("<F2>", lambda _e: self.on_start())
        r.bind("<F3>", lambda _e: self.on_stop())
        r.bind("<F4>", lambda _e: self.on_calibrate())
        for seq, dx, dy in (
            ("<Left>", -1, 0),
            ("<Right>", 1, 0),
            ("<Up>", 0, -1),
            ("<Down>", 0, 1),
        ):
            r.bind(seq, lambda e, dx=dx, dy=dy: self._nudge(dx, dy))
            r.bind(seq.replace("<", "<Shift-"), lambda e, dx=dx, dy=dy: self._resize(dx * 8, dy * 8))

    def _on_configure(self, _event=None) -> None:
        # NB: only *reposition* the grips.  This used to rebuild the compact
        # bar (a new Frame + 4 widgets) on every <Configure>, i.e. hundreds of
        # abandoned widgets per drag-resize, which made the desktop stutter.
        self._place_grips()
        try:
            self.geometry_label.configure(
                text=f"{self.root.winfo_width()}x{self.root.winfo_height()}"
                f" @ {self.root.winfo_x()},{self.root.winfo_y()}"
            )
        except Exception:
            pass

    def _start_drag(self, event, mode: Optional[str] = None) -> None:
        self.drag_mode = mode or geom.hit_edge(
            event.x, event.y, self.root.winfo_width(), self.root.winfo_height(), GRIP
        )
        self.drag_origin = (event.x_root, event.y_root)
        self.drag_start = self.selected_rect()
        try:
            self.root.configure(cursor=geom.CURSORS.get(self.drag_mode, "fleur"))
        except Exception:
            pass

    def _on_drag(self, event) -> None:
        if not self.drag_mode or self.drag_start is None:
            return
        dx = event.x_root - self.drag_origin[0]
        dy = event.y_root - self.drag_origin[1]
        new = geom.resize_rect(self.drag_start, self.drag_mode, dx, dy, MIN_W, MIN_H)
        self.root.geometry(geom.geometry_string(new))
        self._refresh_board_rect()

    def _end_drag(self, _event=None) -> None:
        self.drag_mode = None
        self.drag_start = None
        try:
            self.root.configure(cursor="")
        except Exception:
            pass
        self._refresh_board_rect()
        self._update_preview(force=True)

    def _nudge(self, dx: int, dy: int) -> None:
        self.root.geometry(f"+{self.root.winfo_x() + dx}+{self.root.winfo_y() + dy}")
        self._refresh_board_rect()

    def _resize(self, dw: int, dh: int) -> None:
        rect = self.selected_rect()
        self.root.geometry(
            geom.geometry_string(
                Rect(rect.x, rect.y, max(MIN_W, rect.w + dw), max(MIN_H, rect.h + dh))
            )
        )
        self._refresh_board_rect()

    # ------------------------------------------------------------------
    # Board geometry
    # ------------------------------------------------------------------
    def selected_rect(self) -> Rect:
        """The rectangle the user selected: the whole overlay window."""
        return Rect(
            self.root.winfo_x(),
            self.root.winfo_y(),
            max(MIN_W, self.root.winfo_width()),
            max(MIN_H, self.root.winfo_height()),
        )

    def display_scale(self) -> float:
        try:
            return max(1.0, float(self.root.winfo_fpixels("1i")) / 96.0)
        except Exception:
            return 1.0

    def board_rect(self) -> Rect:
        if self._locked_rect is not None:
            return self._locked_rect
        rect = self.selected_rect()
        return geom.board_rect_from_window(
            rect.x, rect.y, rect.w, rect.h, (0, 0), self.display_scale()
        )

    def _refresh_board_rect(self) -> None:
        if self.bot is not None:
            self.bot.config.board_rect = self.board_rect()

    # ------------------------------------------------------------------
    # Preview + HUD
    # ------------------------------------------------------------------
    def _tick_preview(self) -> None:
        # While playing, the compact bar shows status only: a second screen
        # grab of the same rectangle twice a second is pure waste and shows
        # up as desktop stutter.
        if not self._compact:
            self._update_preview()
        self._preview_job = self.root.after(500, self._tick_preview)

    def _tick_hud(self) -> None:
        self._update_hud()
        self._hud_job = self.root.after(200, self._tick_hud)

    def _update_hud(self) -> None:
        if self._compact:
            if self.bot is not None:
                s = self.bot.stats
                text = f"{s.pieces}p {s.lines}L" if s.running else "stopped"
                if s.error:
                    text = s.error[:28]
                self.compact_status.configure(
                    text=text, foreground=WARN if s.danger > 0.8 else ACCENT
                )
            return
        if self.bot is None:
            self.hud_label.configure(text="bot: idle", foreground=MUTED)
            return
        s = self.bot.stats
        if s.running:
            self.hud_label.configure(
                text=f"{s.pieces}p {s.lines}L {s.fps:.0f}fps {s.keys_sent}k",
                foreground=WARN if s.danger > 0.8 else ACCENT,
            )
            msg = f"{s.status}" + (f" · {s.last_move}" if s.last_move else "")
            if s.error:
                msg = s.error
            self.status_label.configure(text=msg, foreground=DANGER if s.error else FG)
            self.start_btn.configure(state="disabled")
            self.stop_btn.configure(state="normal")
        else:
            self.hud_label.configure(text="bot: stopped", foreground=MUTED)
            self.start_btn.configure(state="normal")
            self.stop_btn.configure(state="disabled")

    def _reader(self, background) -> V.BoardReader:
        return V.BoardReader(
            V.ReaderSettings(
                rows=int(self.settings.get("rows", 20)),
                cols=int(self.settings.get("cols", 10)),
                background=background,
                tolerance=float(self.settings.get("tolerance", 42.0)),
                probe=float(self.settings.get("probe", 1.0)),
            )
        )

    def _update_preview(self, force: bool = False) -> None:
        rect = self.board_rect()
        if rect.w < 40 or rect.h < 40:
            return
        shot = self.capture.grab(rect)
        if shot is None:
            self._draw_message("screen capture unavailable")
            return
        background = (self.bot.background if self.bot else None) or self.settings.get("background")
        if background:
            background = [tuple(int(v) for v in c) for c in background]  # type: ignore[misc]
        else:
            background = V.estimate_background(shot, int(self.settings.get("rows", 20)),
                                               int(self.settings.get("cols", 10)))
        obs = self._reader(background).read(shot, rect)
        self._draw_preview(shot, obs)

    def _draw_message(self, text: str) -> None:
        c = self.preview
        c.delete("all")
        c.create_text(
            max(20, c.winfo_width()) / 2,
            max(20, c.winfo_height()) / 2,
            text=text,
            fill=MUTED,
            font=("Segoe UI", 9),
        )

    def _draw_preview(self, shot: Image.Image, obs: V.Observation) -> None:
        c = self.preview
        cw, ch = max(40, c.winfo_width()), max(40, c.winfo_height())
        rows, cols = obs.grid.shape
        top = 18
        cell = max(2.0, min((cw - 8) / cols, (ch - top - 8) / rows))
        bw, bh = int(cell * cols), int(cell * rows)
        ox = (cw - bw) // 2
        oy = top + max(0, (ch - top - bh) // 2)

        c.delete("all")
        self._tk_image = None
        if shot.width > 4 and shot.height > 4:
            self._tk_image = ImageTk.PhotoImage(
                shot.convert("RGB").resize((bw, bh), Image.BILINEAR)
            )
            c.create_image(ox, oy, image=self._tk_image, anchor="nw")

        piece = obs.piece
        piece_cells = piece.cells if piece is not None else frozenset()
        for r in range(rows):
            for col in range(cols):
                x0 = ox + col * cell
                y0 = oy + r * cell
                filled = bool(obs.grid[r, col])
                if filled:
                    fill = "#d0d7de" if (col, r) in piece_cells else "#6e7681"
                    c.create_rectangle(x0, y0, x0 + cell, y0 + cell, fill=fill, outline="#010409")
                else:
                    c.create_rectangle(x0, y0, x0 + cell, y0 + cell, fill="", outline="#30363d")
        if piece is not None:
            for col, r in piece_cells:
                x0 = ox + col * cell
                y0 = oy + r * cell
                c.create_rectangle(
                    x0, y0, x0 + cell, y0 + cell,
                    outline=LEVEL_COLORS.get(self._selected_level(), ACCENT), width=2,
                )

        info = f"{cols}x{rows} · {int(obs.grid.sum())} cells"
        if piece is not None:
            info += f" · piece {piece.letter} x{piece.min_x}"
        c.create_text(6, 4, anchor="nw", text=info, fill=MUTED, font=("Consolas", 8))
        if int(obs.grid.sum()) == 0:
            c.create_text(
                cw / 2, ch - 10, text="empty board — line the frame up with the playfield",
                fill=WARN, font=("Segoe UI", 8),
            )

    # ------------------------------------------------------------------
    # Compact mode (the overlay must not cover the board while playing)
    # ------------------------------------------------------------------
    def _build_compact_bar(self) -> None:
        if getattr(self, "compact_bar", None) is not None:
            return
        bar = tk.Frame(self.root, bg=BG)
        self.compact_bar = bar
        self.compact_title = ttk.Label(bar, text="TETRI BOT", style="Title.TLabel")
        self.compact_title.pack(side="left", padx=(8, 6))
        self.compact_status = ttk.Label(bar, text="", style="TLabel")
        self.compact_status.pack(side="left")
        self.compact_stop = ttk.Button(bar, text="Stop", style="Stop.TButton", command=self.on_stop)
        self.compact_stop.pack(side="right", padx=(4, 8))
        self.compact_restore = ttk.Button(bar, text="Edit", command=self.leave_compact)
        self.compact_restore.pack(side="right")
        bar.bind("<ButtonPress-1>", self._start_drag)
        bar.bind("<B1-Motion>", self._on_drag)
        bar.bind("<ButtonRelease-1>", self._end_drag)

    def compact_placement(self, board: Rect) -> Rect:
        """A small bar just outside the board, so the bot can see its own game."""
        return geom.compact_bar_rect(board, self.capture.virtual_screen())

    def enter_compact(self) -> None:
        """Shrink to a tiny status bar placed away from the playfield."""
        if self._compact:
            return
        self._locked_rect = self.board_rect()
        self._expanded_geometry = geom.geometry_string(self.selected_rect())
        self._compact = True
        self.frame.pack_forget()
        for grip in self.grips.values():
            grip.place_forget()
        self.compact_bar.pack(fill="both", expand=True)
        self.root.geometry(geom.geometry_string(self.compact_placement(self._locked_rect)))
        self.root.minsize(240, 40)
        try:
            self.root.attributes("-alpha", min(1.0, float(self.settings.get("overlay_alpha", 0.88)) + 0.1))
        except Exception:
            pass
        self.root.attributes("-topmost", True)

    def leave_compact(self) -> None:
        if not self._compact:
            return
        self._compact = False
        self.compact_bar.pack_forget()
        self._locked_rect = None
        self.root.minsize(MIN_W, MIN_H)
        self.frame.pack(fill="both", expand=True)
        self._place_grips()
        if self._expanded_geometry:
            self.root.geometry(self._expanded_geometry)
        self._on_configure()

    # ------------------------------------------------------------------
    # Level
    # ------------------------------------------------------------------
    def _level_title(self, key: str) -> str:
        return E.LEVELS.get(key, E.LEVELS["mid"]).title

    def _selected_level(self) -> str:
        title = self.level_var.get()
        return next((k for k in E.LEVEL_ORDER if E.LEVELS[k].title == title), "mid")

    def _on_level_changed(self) -> None:
        key = self._selected_level()
        self.settings["level"] = key
        self.level_blurb.configure(text=E.LEVELS[key].blurb)
        self.level_box.configure(foreground=LEVEL_COLORS.get(key, FG))
        if self.bot is not None:
            self.bot.apply_settings(level=key)

    # ------------------------------------------------------------------
    # Bot lifecycle
    # ------------------------------------------------------------------
    def _ensure_bot(self) -> TetrisBot:
        if self.bot is None:
            background = self.settings.get("background")
            if background:
                background = [tuple(int(v) for v in c) for c in background]  # type: ignore[misc]
            self.bot = TetrisBot(
                BotConfigView(
                    board_rect=self.board_rect(),
                    level=self._selected_level(),
                    keys=self.settings.get("keys"),
                    rows=int(self.settings.get("rows", 20)),
                    cols=int(self.settings.get("cols", 10)),
                    background=background,
                    tolerance=float(self.settings.get("tolerance", 42.0)),
                    probe=float(self.settings.get("probe", 1.0)),
                    window_title=str(self.settings.get("window_title", "")),
                    window_keywords=list(self.settings.get("window_keywords") or []),
                    auto_focus=bool(self.settings.get("auto_focus", True)),
                    capture_rate=int(self.settings.get("capture_rate", 60)),
                    raise_window=bool(self.settings.get("raise_window", False)),
                ),
                capture=self.capture,
            )
        self.bot.config.board_rect = self.board_rect()
        return self.bot

    def _on_tolerance_changed(self, _value=None) -> None:
        value = float(self.tolerance_var.get())
        self.settings["tolerance"] = value
        try:
            self.tolerance_label.configure(text=f"{value:.0f}")
        except Exception:
            pass
        if self.bot is not None:
            self.bot.apply_settings(tolerance=value)

    def _on_raise_changed(self) -> None:
        value = bool(self.raise_var.get())
        self.settings["raise_window"] = value
        if self.bot is not None:
            self.bot.apply_settings(raise_window=value)

    def on_detect_game(self) -> None:
        self.status_label.configure(text="looking for the game window…", foreground=MUTED)
        self.root.update_idletasks()
        bot = self._ensure_bot()
        info = bot.attach_window()
        if info is None:
            self.window_label.configure(text="window: not found")
            self.status_label.configure(
                text="no game window found — align the frame by hand instead", foreground=WARN
            )
            return
        self.window_label.configure(text=f"window: {info.title[:34]}")
        self.settings["window_title"] = info.title
        # Deliberately *no* focus call here: detecting the window must not
        # throw the user out of whatever they are doing.  The keyboard is
        # handed over when the bot starts (and only if we own it).
        try:
            from .ui.detect import detect_board_rect, snap_to_window

            shot = self.capture.grab(info.rect)
            det = detect_board_rect(
                shot, int(self.settings.get("rows", 20)), int(self.settings.get("cols", 10))
            ) if shot is not None else None
        except Exception as exc:  # pragma: no cover - depends on the game
            self.status_label.configure(text=f"auto-detect failed: {exc}", foreground=WARN)
            det = None
        if det is not None:
            board = snap_to_window(info.rect, det.rect)
            self.root.geometry(geom.geometry_string(board))
            self._refresh_board_rect()
            self.status_label.configure(
                text=f"snapped to {board.w}x{board.h} — check the preview, then Save",
                foreground=ACCENT,
            )
            return
        self.status_label.configure(
            text=f"found {info.title[:30]} — drag the frame over the board", foreground=FG
        )

    def on_calibrate(self) -> None:
        bot = self._ensure_bot()
        if bot.running:
            bot.request_calibration()
            self.settings["background"] = None
            self.status_label.configure(
                text="re-calibrating colours (keep the board empty for a moment)",
                foreground=WARN,
            )
            return
        colors = bot.calibrate_background()
        if not colors:
            self.status_label.configure(text="calibration failed (no screen?)", foreground=DANGER)
            return
        self.settings["background"] = [list(c) for c in colors]
        self.status_label.configure(text=f"empty cell colour: {colors[0]}", foreground=ACCENT)
        self._update_preview(force=True)

    def _preflight(self) -> Optional[str]:
        """Check the bot can see and understand the board before playing.

        Returns an error message, or None when everything looks usable.
        """
        bot = self._ensure_bot()
        bot.config.board_rect = self.board_rect()
        shot = self.capture.grab(bot.config.board_rect)
        if shot is None:
            return (
                "Screen capture is not working.\n\n"
                "Linux: is this an X11/Xorg session? Wayland blocks screen grabs "
                "and key presses.\n"
                "Windows/macOS: allow screen recording for Python."
            )
        if not bot.background:
            bot.calibrate_background()
        obs = bot.preview()
        if obs is None:
            return "Could not read the board area at all."
        filled = int(obs.grid.sum())
        if filled == 0 and obs.piece is None:
            # Either the board really is empty, or the frame is not on the
            # board at all / the overlay is sitting on top of it (we would
            # then be screenshotting ourselves).  The bot would happily press
            # keys at a board it cannot see, so make it explicit.
            return (
                "No blocks found inside the frame.\n\n"
                "The most common causes:\n"
                "• the frame is not over the playfield (check the preview)\n"
                "• the overlay covers the board — start the bot from a bar "
                "next to the board, not on top of it\n"
                "• Sensitivity is too low, or the colours were calibrated "
                "while the board was not empty\n\n"
                "An empty, freshly started board is fine too — press Start "
                "again to ignore this warning."
            )
        return None

    def on_start(self) -> None:
        bot = self._ensure_bot()
        bot.config.board_rect = self.board_rect()
        bot.set_level(self._selected_level())
        problem = self._preflight()
        if problem:
            rect = bot.config.board_rect
            if self._warned_rect == tuple(rect.to_list()):
                # Second Start on the same frame: the user says "yes, the
                # board really is empty / I know what I am doing".
                self._warned_rect = None
            else:
                self._warned_rect = tuple(rect.to_list())
                messagebox.showerror("TETRI Bot", problem)
                self.status_label.configure(
                    text="start cancelled — press Start again to ignore the warning",
                    foreground=WARN,
                )
                return
        if not bot.background:
            bot.calibrate_background()
        if bot.window is None:
            bot.attach_window()
        # Never yank the user's focus unless they explicitly asked for it.
        if bot.window is not None and self.settings.get("raise_window", False):
            K.focus_window(bot.window, raise_window=True)
        if not bot.start():
            messagebox.showerror(
                "TETRI Bot",
                "Could not start the bot:\n\n"
                f"{bot.stats.error}\n\n"
                "Linux: pip install python-xlib\n"
                "Windows/macOS: pip install pynput",
            )
            return
        # The click that started us gave *our* window the keyboard: every key
        # would land on the overlay and the game would look frozen.  Hand it
        # back to the game (without raising it over the user's desktop).
        note = ""
        if bot.window is None:
            bot.set_target(K.active_window_info())
        if getattr(bot.config, "auto_focus", True) and bot.window is not None:
            if K.set_input_focus(bot.window, raise_window=bool(self.settings.get("raise_window", False))):
                note = " — keyboard handed to the game"
            else:
                note = " — click the game window once so it gets the keyboard"
        elif bot.window is None:
            note = " — click the game window once so it gets the keyboard"
        self.status_label.configure(
            text=f"{bot.level.title} bot running{note}", foreground=ACCENT
        )
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        # Get out of the way: otherwise the bot would screenshot the overlay.
        self.enter_compact()

    def on_stop(self) -> None:
        if self.bot is not None:
            self.bot.stop()
        if self._compact:
            self.leave_compact()
        self.status_label.configure(text="stopped", foreground=MUTED)
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")

    # ------------------------------------------------------------------
    # Save / quit
    # ------------------------------------------------------------------
    def snapshot_settings(self) -> Dict:
        rect = self.board_rect()
        self.settings.update(
            {
                "board_rect": rect.to_list(),
                "level": self._selected_level(),
                "overlay_geometry": geom.geometry_string(self.selected_rect()),
            }
        )
        if self.bot is not None and self.bot.background:
            self.settings["background"] = [list(c) for c in self.bot.background]
        return dict(self.settings)

    def on_save(self) -> None:
        data = self.snapshot_settings()
        if cfg.save(data):
            self.settings = data
            self.status_label.configure(
                text=f"saved · board {data['board_rect']} · level {data['level']}", foreground=ACCENT
            )
        else:
            self.status_label.configure(text="could not write the config file", foreground=DANGER)

    def on_save_close(self) -> None:
        self.on_save()
        self.on_stop()
        self.shutdown()

    def shutdown(self) -> None:
        for job in (self._preview_job, self._hud_job):
            if job:
                try:
                    self.root.after_cancel(job)
                except Exception:
                    pass
        if self.bot is not None:
            self.bot.stop()
        try:
            self.root.destroy()
        except Exception:
            pass


def run(settings: Optional[Dict] = None) -> int:
    """Open the overlay and block until it is closed."""
    root = tk.Tk()
    app = OverlayApp(root, settings)

    def on_close() -> None:
        # Closing the window keeps whatever the user aligned + chose.
        try:
            app.on_save()
        except Exception:
            pass
        app.shutdown()

    root.protocol("WM_DELETE_WINDOW", on_close)
    try:
        root.mainloop()
    except KeyboardInterrupt:
        app.shutdown()
    return 0
