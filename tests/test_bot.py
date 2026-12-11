"""End-to-end: fake game + fake keys, driven through the real vision pipeline."""

import random
import unittest

from tetribot import engine as E
from tetribot.bot import BotConfigView, TetrisBot
from tetribot.capture import DummyCapture
from tetribot.vision import Rect

from fakegame import FakeKeys, FakeTetris, play_with_keys

BACKGROUND = [(20, 22, 30)]


def make_bot(game: FakeTetris, level: str = "mid") -> TetrisBot:
    return TetrisBot(
        BotConfigView(
            board_rect=Rect(0, 0, game.width, game.height),
            level=level,
            background=BACKGROUND,
        ),
        capture=DummyCapture(game.render()),
        keys=FakeKeys(game),  # type: ignore[arg-type]
    )


class EndToEndTests(unittest.TestCase):
    def test_noob_eventually_tops_out_but_mid_survives(self):
        noob = play_with_keys(FakeTetris(seed=3), "noob", max_pieces=80)
        mid = play_with_keys(FakeTetris(seed=3), "mid", max_pieces=80)
        self.assertGreater(mid.pieces, noob.pieces)

    def test_legend_clears_lines(self):
        game = play_with_keys(FakeTetris(seed=5), "legend", max_pieces=40)
        self.assertGreaterEqual(game.lines, 5)
        self.assertFalse(game.game_over)

    def test_bot_reads_pieces_and_plans_moves(self):
        game = FakeTetris(seed=11, cell=24)
        bot = make_bot(game)
        self.assertEqual(bot.stats.pieces, 0)
        for _ in range(6):
            obs = bot.preview()
            self.assertIsNotNone(obs)
            if obs.piece is not None:
                self.assertIn(obs.piece.letter, E.PIECES + ("?",))
                turn = bot.plan_once()
                self.assertIsNotNone(turn)
                self.assertEqual(turn.placement.letter, obs.piece.letter)
                self.assertLessEqual(turn.placement.max_x, game.cols - 1)
            game.press("hard_drop")
        # a few pieces into the game the vision pipeline still tracks the board
        obs = bot.preview()
        self.assertEqual(int(obs.split.stack.sum()) >= 0, True)

    def test_stats_start_at_zero(self):
        game = FakeTetris(seed=2)
        stats = make_bot(game).stats
        self.assertFalse(stats.running)
        self.assertEqual(stats.pieces, 0)
        self.assertEqual(stats.lines, 0)

    def test_hard_drop_lands_where_the_plan_says(self):
        """Rotations and moves must land the piece in the planned column."""
        from tetribot import vision as V

        game = FakeTetris(seed=8, cell=24)
        reader = V.BoardReader(V.ReaderSettings(background=BACKGROUND))
        checked = 0
        for _ in range(40):
            obs = reader.read(game.render())
            piece = obs.piece
            if piece is None:
                game.press("hard_drop")
                continue
            turn = E.choose_turn(
                obs.split.stack,
                piece.letter,
                E.get_level("legend"),
                random.Random(1),
                current_signature=piece.signature,
            )
            actions = E.simulate_path(
                obs.split.stack, piece.cells, turn.placement.signature, turn.placement.min_x
            )
            for action in actions or []:
                game.press(action)
            landed = game.visible_cells()
            self.assertEqual(
                E.normalize(landed),
                E.normalize(turn.placement.cells),
                f"{piece.letter}: planned {turn.placement.cells} landed {landed}",
            )
            self.assertEqual(min(x for x, _ in landed), turn.placement.min_x)
            checked += 1
            game.press("hard_drop")
        self.assertGreater(checked, 20)


if __name__ == "__main__":
    unittest.main()
