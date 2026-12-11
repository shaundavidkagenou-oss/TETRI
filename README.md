# TETRI — transparent overlay bot that plays Tetris for you

A small, self-contained Python program. When you run it you get a **transparent,
resizable window** you drag on top of any desktop Tetris game. Press **Save**,
then **Start bot**, and it reads the playfield from the screen and plays the
game through key presses.

Four bot levels: **noob**, **mid**, **pro** and **legend**. The legend level
does not lose — it searches its moves against every possible next piece.

```
┌─ TETRI BOT ─────────────────────── 460x300 @ 80,80 ─┐   ← green frame,
│ ┌──────────── live preview ──────────┐ ┌─ controls ─┐ │     drag edges
│ │ ▓▓░░░░░░░░                         │ │ Bot level  │ │     to resize
│ │ ▓▓░░░░░░░░   grid = what the bot   │ │  [Mid  ▾]  │ │
│ │ ..........   is reading right now  │ │ Det...     │ │
│ └────────────────────────────────────┘ │ Start bot  │ │
│ Drag the edges over your board, then Save │ Save     │ │
└──────────────────────────────────────────────────────┘
```

---

## Quick start

```bash
# Linux / macOS
./setup.sh            # or: pip install -r requirements.txt

python main.py        # opens the overlay
```

Windows:

```bat
py -m pip install -r requirements.txt
py main.py
```

Then:

1. **Drag the green frame** so it covers the playfield (edges + corners resize,
   the inside moves it, arrow keys nudge, Shift+arrows resize).
2. While the board is still empty(ish) press **Auto-calibrate colours** — this
   teaches the bot what an empty cell looks like.
3. Choose a level in the dropdown.
4. **Save** (writes `~/.tetribot/config.json`, hotkey `Ctrl+S`).
5. **Start bot** — the overlay shrinks to a slim status bar placed *outside* the
   board and hands the keyboard back to the game window so the key presses
   land in the game. **Stop** with the bar's button or `Esc`.

If you do not want to align it by hand, press **Detect game window**: it finds
the Tetris window by title and snaps the frame onto the board it finds in the
screenshot. It never touches the focus, so you stay where you are.

> The overlay must not cover the playfield while the bot runs — it takes screen
> shots of that exact area. **Start bot** therefore moves it out of the way
> automatically; the preview is only for calibration.

---

## Requirements

| what | why |
| --- | --- |
| Python 3.9+ | runs everything |
| `numpy`, `Pillow` | board reading / drawing |
| `mss` (optional) | much faster screen capture |
| `python-xlib` (Linux) or `pynput` (Windows/macOS) | sending key presses |
| `tkinter` | the overlay window (came with your Python on Windows/macOS; `sudo apt install python3-tk` on Debian/Ubuntu) |
| X11 session on Linux | Wayland does not let programs send keys to other windows |

Check everything at once:

```bash
python main.py --doctor
```

It prints the capture backend, the key backend, the visible windows and where
the config lives — the fastest way to see why key presses or screenshots fail.

---

## Levels

| level | what it is | how it plays |
| --- | --- | --- |
| **Noob** | a beginner mashing keys | slow, crude scoring, blunders ~45 % of the time. Topped out after 20–40 pieces in simulation. |
| **Mid** | a decent player | Dellacherie evaluation, 16 % mistakes, thinks ~0.2 s. Lives for hundreds of pieces. |
| **Pro** | a strong player | Dellacherie + hold-piece logic, 2 % mistakes, fast. |
| **Legend** | perfect play | every candidate move is hardened against **all 7 possible next pieces** (worst-case search), plus hold logic. In offline simulation it plays 1200 pieces / 478 lines without ever topping out. |

Offline proof (no screen needed):

```bash
python main.py --simulate                 # all levels, quick
python tools/simulate.py --level legend --games 3 --pieces 1200
```

```
level    games survived  avg lines  avg pieces  time/game
noob         4        0        1.5        33.8      0.14s
mid          4        0        48.5       156.2      0.64s
pro          4        4      118.5       300.0      2.05s
legend       4        4      118.8       300.0     56.32s
legend       2        2      478.5      1200.0    215.65s   ← never tops out
```

---

## Keys it presses

Defaults (all configurable in `~/.tetribot/config.json` → `"keys"`):

| action | key |
| --- | --- |
| move | `←` `→` |
| rotate clockwise | `↑` |
| rotate counter-clockwise | `z` (unused by default) |
| soft drop | `↓` |
| hard drop | `Space` |
| hold / swap | `c` |
| pause | `p` |

Changing the layout is just editing names in the config, e.g.
`"hard_drop": "down"` or `"swap": "shift"`.

Focus matters: the bot calls the OS "focus this window" API before playing and
re-focuses whenever it notices the active window title is not the game's.

---

## How the bot sees the board

```
screenshot ─► 10x20 cell averages ─► background colour test ─► occupancy grid
                                                                    │
                        ┌───────────────────────────────────────────┤
                        ▼                                           ▼
             separate the falling piece                  board metrics + search
             (flood fill / shape search)                 (Dellacherie, hold, …)
                        │                                           │
                        └──────────────► rotation + move plan ◄─────┘
                                              │
                                        key presses
```

* **Reading** — every cell is the average colour of its middle third, so grid
  lines, sprite highlights and rounded corners do not matter. A cell is "filled"
  when its colour is far enough from the calibrated empty-cell colour.
* **Piece detection** — the falling tetromino is the set of filled cells that is
  not supported from the floor. If the piece is already touching the stack, a
  shape search finds the topmost tetromino whose removal leaves a fully
  supported board.
* **Planning** — the engine simulates the piece resting in every column and
  rotation, evaluates the resulting board (holes, transitions, wells, bumpiness,
  landing height, eroded cells) and then simulates the actual key path
  (`rotate`, nudge, `soft_drop`, slide) so rotations that need a kick work.

---

## Files

```
main.py                  entry point + --doctor / --detect / --simulate
setup.sh                 one shot installer
requirements.txt
tetribot/
  engine.py              tetromino maths, board metrics, AI levels, key planner
  vision.py              screenshot -> occupancy grid + falling piece
  capture.py             screen grabbing (mss, Pillow fallback)
  keys.py                key injection + window focus per platform
  config.py              ~/.tetribot/config.json handling
  bot.py                 the controller thread (see / decide / press)
  overlay.py             the transparent, resizable Tk window
  ui/detect.py           "Detect game window" board auto-detector
  ui/geom.py             resize / move / compact-bar geometry
tools/simulate.py        offline game simulator (proves the level ladder)
tests/                   48 tests, including an end-to-end fake game
```

---

## Troubleshooting

**"Could not start the bot"**
`python-xlib` (Linux) or `pynput` (Windows/macOS) is missing. `main.py --doctor`
says which one to install. On Linux, Wayland sessions cannot inject keys —
log into an X11/Xorg session.

**The bot presses keys but the game ignores them**
The game window does not own the keyboard. **Start bot** hands the keyboard to
the game window once (without raising it), but a browser can still keep the
keyboard in its own address bar or another tab: click once on the playfield,
then let the bot play. Also make sure the game is windowed rather than
fullscreen-exclusive and that nothing else is stealing keys. Check the
`focus:`/`window:` lines of `python main.py --doctor`.

**"Nothing moves" and the desktop is laggy**
That was a real bug in the first build and is fixed: the loop used to spawn
`xdotool`/`wmctrl` several times per frame and to re-activate the game window
on every frame (which is what pulled you out of your browser). The bot now
queries the window at most every 1.5 s, spawns nothing in the loop, and only
reclaims the keyboard when *its own overlay* is the focused window. If you are
still laggy, lower `"capture_rate"`.

**It reads the board wrong (wrong pieces, holes everywhere)**
1. Re-align the frame tightly around the playfield (no border, no next-piece
   panel). The preview shows the 10x20 grid exactly as the bot sees it.
2. Press **Auto-calibrate colours** with an empty board.
3. If your game shows a *ghost piece* that is drawn as a thick translucent
   outline, set `"probe": 0.5` in the config: cells are then sampled from their
   middle half only, which skips the outline.
4. If your game has a strongly patterned/checkerboard background, calibrate
   twice: `estimate_background` keeps up to three near-identical empty colours.

**"No blocks found inside the frame"**
You pressed Start while the frame is not over the playfield, or the overlay is
covering the board (so the bot screenshots itself), or the colours were
calibrated on a non-empty board. Fix the frame, or use the bar's placement, and
Start again; pressing Start a second time ignores the warning.

**Overlay cannot be seen / is a black rectangle**
The compositor does not support window transparency. Set a lower
`overlay_alpha` (e.g. `"overlay_alpha": 0.75`) or pass `--alpha 0.9`.

**The overlay bar overlaps the board on small screens**
The compact bar tries above → below → right → left of the selection. With a very
tall board it may sit over a corner; drag it elsewhere by its body.

**Frame rate** — `"capture_rate": 60` means it reads the screen up to 60×/s.
Lower it on slow machines; the bot adapts automatically.

---

## Notes and limits

* Works with games that use the classic keyboard layout above. Web games,
  desktop clones and emulated classics all work; games that use *mouse or touch
  only* cannot be played by key presses (a `swipe_down` helper exists for
  mobile-style web pages, see `tetribot/keys.py`).
* The bot does not read score/level from the game, it only needs the playfield.
* The legend level is strong but not magical: a *very* high gravity speed on the
  game's side (piece falling faster than the bot can press keys) can still
  beat it. On normal speeds it does not lose.
* Use it on games you are allowed to play this way; it is a single player toy.

---

## Tests

```bash
python -m unittest discover -s tests -v
```

70 tests: engine (shapes, metrics, line clears, placements, level ordering, key
paths), vision (synthetic screenshots, piece splitting, colour calibration),
the UI geometry/auto-detector, focus/lag regression tests (own window never
targeted, throttled focus checks, no subprocesses in the loop), and an
**end-to-end test** that runs a fake Tetris game, renders it to images, lets the
bot read them and presses the keys on the fake game — checking the piece lands
exactly where the bot planned.
