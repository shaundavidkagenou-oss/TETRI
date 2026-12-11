"""Play full games in-memory with each bot level - no screen required.

Usage::

    python tools/simulate.py                 # 40 games per level, 500 pieces each
    python tools/simulate.py --pieces 2000 --games 3 --level legend
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from typing import List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tetribot import engine as E


class SevenBag:
    """Standard 7-bag randomizer."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.bag: List[str] = []

    def next(self) -> str:
        if not self.bag:
            self.bag = list(E.PIECES)
            self.rng.shuffle(self.bag)
        return self.bag.pop()


def play_game(level_key: str, max_pieces: int, seed: int) -> Tuple[int, int, bool, float]:
    """Returns (lines, pieces_played, survived, seconds)."""
    level = E.get_level(level_key)
    rng = random.Random(seed)
    bag = SevenBag(rng)
    board = E.empty_board(20, 10)
    lines = 0
    started = time.time()
    current = bag.next()
    nxt = bag.next()
    for i in range(max_pieces):
        turn = E.choose_turn(
            board,
            current,
            level,
            rng,
            current_signature=E.state_signature(current, 0),
            hold_letter=nxt,
            hold_available=level.use_hold,
        )
        if turn is None:
            return lines, i, False, time.time() - started
        board = turn.board_after if turn.board_after is not None else board
        if board is None:
            return lines, i, False, time.time() - started
        if E.board_metrics(board).max_height >= 20:
            return lines, i, False, time.time() - started
        lines += turn.cleared
        current, nxt = nxt, bag.next()
    return lines, max_pieces, True, time.time() - started


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Offline simulation of the TETRI bot levels")
    ap.add_argument("--pieces", type=int, default=500)
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--level", default="all", help="noob|mid|pro|legend|all")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args(argv)

    keys = E.LEVEL_ORDER if args.level == "all" else (args.level,)
    print(f"{'level':8} {'games':>5} {'survived':>8} {'avg lines':>10} {'avg pieces':>11} {'time/game':>10}")
    for key in keys:
        if key not in E.LEVELS:
            print(f"unknown level: {key}", file=sys.stderr)
            return 2
        survived = 0
        total_lines = 0
        total_pieces = 0
        total_time = 0.0
        for g in range(args.games):
            lines, pieces, ok, secs = play_game(key, args.pieces, args.seed + g)
            survived += int(ok)
            total_lines += lines
            total_pieces += pieces
            total_time += secs
        print(
            f"{key:8} {args.games:5d} {survived:8d} "
            f"{total_lines / args.games:10.1f} {total_pieces / args.games:11.1f} "
            f"{total_time / args.games:9.2f}s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
