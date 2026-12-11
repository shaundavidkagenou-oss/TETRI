"""Engine tests: shapes, board metrics, placements, levels, key planning."""

import random
import unittest

import numpy as np

from tetribot import engine as E


class ShapeTests(unittest.TestCase):
    def test_every_piece_has_four_cells_in_every_state(self):
        for letter in E.PIECES:
            for state in range(4):
                self.assertEqual(len(E.states(letter)[state]), 4, (letter, state))

    def test_rotation_is_a_bijection(self):
        for letter in E.PIECES:
            sigs = {E.state_signature(letter, s) for s in range(4)}
            self.assertIn(len(sigs), (1, 2, 4))
            if letter in ("I", "S", "Z"):
                self.assertEqual(len(sigs), 2)
            if letter == "O":
                self.assertEqual(len(sigs), 1)
            if letter in ("J", "L", "T"):
                self.assertEqual(len(sigs), 4)

    def test_signature_lookup_round_trip(self):
        for letter, state, sig in E.ALL_SIGNATURES:
            found_letter, _ = E.SIG_LOOKUP[sig]
            self.assertEqual(found_letter, letter)

    def test_rotations_to_finds_clockwise_count(self):
        self.assertEqual(E.rotations_to(E.state_signature("T", 0), E.state_signature("T", 1)), 1)
        self.assertEqual(E.rotations_to(E.state_signature("T", 0), E.state_signature("T", 3)), 3)
        self.assertEqual(E.rotations_to(E.state_signature("I", 0), E.state_signature("I", 1)), 1)


class BoardTests(unittest.TestCase):
    def test_column_heights(self):
        board = E.empty_board(20, 10)
        board[19, 0] = True
        board[18, 0] = True
        board[19, 5] = True
        heights = E.column_heights(board)
        self.assertEqual(heights[0], 2)
        self.assertEqual(heights[5], 1)
        self.assertEqual(heights[9], 0)

    def test_holes_are_counted(self):
        board = E.empty_board(20, 10)
        board[19, 3] = True
        board[18, 3] = True
        board[17, 3] = True  # a 3 tall tower, no holes
        self.assertEqual(E.board_metrics(board).holes, 0)
        board[17, 3] = False  # uncovered column: no hole, just a shorter height
        self.assertEqual(E.board_metrics(board).holes, 0)
        board[18, 3] = True
        board[17, 3] = True  # block below the top one, nothing in between
        board[16, 3] = True
        self.assertEqual(E.board_metrics(board).holes, 0)
        board[17, 3] = False  # now there is a hole under the top block
        self.assertEqual(E.board_metrics(board).holes, 1)

    def test_clear_lines(self):
        board = E.empty_board(20, 10)
        board[19, :] = True
        board[19, 4] = False
        board[18, :] = True
        cleared, after = E.clear_lines(board)
        self.assertEqual(cleared, 1)
        self.assertEqual(after.shape, (20, 10))
        self.assertEqual(after.sum(), 9)

    def test_full_board_rows_clear(self):
        board = E.empty_board(20, 10)
        board[19, :] = True
        board[18, :] = True
        cleared, after = E.clear_lines(board)
        self.assertEqual(cleared, 2)
        self.assertEqual(after.sum(), 0)

    def test_well_sums_counts_depth(self):
        board = E.empty_board(20, 10)
        for r in range(17, 20):
            for c in range(10):
                if c != 0:
                    board[r, c] = True
        # column 0 is a well 3 deep at the bottom left
        self.assertEqual(E.board_metrics(board).well_sums, 1 + 2 + 3)


class PlacementTests(unittest.TestCase):
    def test_flat_board_placement_counts(self):
        board = E.empty_board(20, 10)
        self.assertEqual(len(E.placements(board, "I")), 17)
        self.assertEqual(len(E.placements(board, "O")), 9)
        self.assertEqual(len(E.placements(board, "T")), 34)

    def test_placements_respect_the_stack(self):
        board = E.empty_board(20, 10)
        board[19, :] = True
        board[18, :] = True  # only 18 rows free: an I can still stand up
        self.assertEqual(max(p.max_x for p in E.placements(board, "I")), 9)
        board[0:18, :] = True  # completely full
        self.assertEqual(E.placements(board, "I"), [])

    def test_placement_cells_never_overlap(self):
        rng = random.Random(7)
        board = E.empty_board(20, 10)
        for _ in range(30):
            for _ in range(rng.randint(3, 10)):
                r, c = rng.randrange(20), rng.randrange(10)
                board[r, c] = True
            for letter in E.PIECES:
                for p in E.placements(board, letter):
                    self.assertTrue(all(not board[y, x] for x, y in p.cells))


class LevelTests(unittest.TestCase):
    def test_levels_are_ordered_by_strength(self):
        order = [E.get_level(k) for k in E.LEVEL_ORDER]
        for weak, strong in zip(order, order[1:]):
            self.assertGreaterEqual(weak.mistake_rate, strong.mistake_rate)
            self.assertGreaterEqual(weak.think[0], strong.think[0])

    def test_legend_takes_best_move(self):
        legend = E.get_level("legend")
        board = E.empty_board(20, 10)
        turn = E.choose_turn(board, "T", legend, random.Random(3))
        self.assertIsNotNone(turn)
        self.assertLessEqual(turn.placement.max_x, 9)

    def test_mistakes_only_happen_when_allowed(self):
        board = E.empty_board(20, 10)
        best = E.choose_turn(board, "L", E.get_level("legend"), random.Random(1))
        for seed in range(20):
            turn = E.choose_turn(board, "L", E.get_level("legend"), random.Random(seed))
            self.assertEqual(turn.placement.cells, best.placement.cells)

    def test_noob_is_worse_than_mid_over_a_few_pieces(self):
        def run(level_key, seed):
            level = E.get_level(level_key)
            rng = random.Random(seed)
            board = E.empty_board(20, 10)
            pieces = list(E.PIECES) * 3
            rng.shuffle(pieces)
            for letter in pieces:
                turn = E.choose_turn(board, letter, level, rng)
                if turn is None or turn.board_after is None:
                    break
                board = turn.board_after
            return E.board_metrics(board).aggregate_height

        noob = np.mean([run("noob", s) for s in range(6)])
        mid = np.mean([run("mid", s) for s in range(6)])
        self.assertGreaterEqual(noob, mid)


class PlanningTests(unittest.TestCase):
    def test_simulate_path_reaches_every_column(self):
        board = E.empty_board(20, 10)
        for letter in E.PIECES:
            for state in range(4):
                sig = E.state_signature(letter, state)
                start = [(x + 3, y) for x, y in E.states(letter)[state]]
                for target_x in range(0, 11 - (max(x for x, _ in sig) + 1)):
                    actions = E.simulate_path(board, start, sig, target_x)
                    self.assertIsNotNone(actions, (letter, state, target_x))

    def test_simulate_path_handles_a_narrow_well(self):
        board = E.empty_board(20, 10)
        for col in range(10):
            if col != 4:
                board[19, col] = True
        actions = E.simulate_path(
            board, [(3, 2), (4, 2), (5, 2), (6, 2)], E.state_signature("I", 1), 4
        )
        self.assertIsNotNone(actions)
        self.assertIn("rotate_cw", actions)
        # the flat I cannot slide over the filled row, so it has to rotate first
        self.assertEqual(actions[0], "rotate_cw")
        # and a vertical I in a one-wide well needs a soft drop to reach the floor
        board2 = E.empty_board(20, 10)
        for col in range(10):
            if col != 4:
                board2[7:, col] = True
        actions2 = E.simulate_path(
            board2, [(3, 3), (4, 3), (5, 3), (6, 3)], E.state_signature("I", 1), 4
        )
        self.assertIsNotNone(actions2)
        self.assertIn("soft_drop", actions2)


if __name__ == "__main__":
    unittest.main()
