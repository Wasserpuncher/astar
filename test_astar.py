"""Hermetic tests for the astar module.

Everything is deterministic: every random grid is built from a fixed
seed, so a failing case can be reproduced exactly. The central claim --
"A* with an admissible heuristic is optimal" -- is checked by comparing
A*'s cost against Dijkstra (an independent optimal-cost oracle) over many
random grids, and by verifying the heuristic never overestimates the true
remaining distance.
"""

import math
import unittest

import astar as A


def _valid_path(grid, path, start, goal, diagonal):
    """Check a path is start->goal, in-bounds, obstacle-free, contiguous,
    and return its recomputed cost."""
    assert path[0] == start, "path must begin at start"
    assert path[-1] == goal, "path must end at goal"
    total = 0.0
    for a, b in zip(path, path[1:]):
        assert A.passable(grid, b), f"step into blocked/oob cell {b}"
        # b must be a legal neighbor of a with a known step cost.
        legal = dict(A.neighbors(grid, a, diagonal))
        assert b in legal, f"{b} is not a legal neighbor of {a}"
        total += legal[b]
    return total


class TestHeuristics(unittest.TestCase):
    def test_manhattan_zero_on_same_cell(self):
        self.assertEqual(A.manhattan((3, 3), (3, 3)), 0)

    def test_octile_matches_straight_line(self):
        # pure diagonal move of length 3 -> 3 * sqrt(2)
        self.assertAlmostEqual(A.octile((0, 0), (3, 3)), 3 * A.SQRT2)
        # pure straight move -> equals manhattan
        self.assertAlmostEqual(A.octile((0, 0), (0, 5)), 5.0)

    def test_octile_never_exceeds_manhattan(self):
        for a in [(0, 0), (2, 5)]:
            for b in [(4, 1), (7, 7), (0, 3)]:
                self.assertLessEqual(A.octile(a, b), A.manhattan(a, b) + 1e-12)


class TestEdgeCases(unittest.TestCase):
    def test_start_equals_goal(self):
        grid = [[0, 0], [0, 0]]
        self.assertEqual(A.astar(grid, (0, 0), (0, 0)), ([(0, 0)], 0.0))
        self.assertEqual(A.dijkstra(grid, (0, 0), (0, 0)), ([(0, 0)], 0.0))

    def test_walled_in_goal_no_path(self):
        # goal at (2,2) fully surrounded by obstacles.
        grid = [
            [0, 0, 0, 0],
            [0, 1, 1, 1],
            [0, 1, 0, 1],
            [0, 1, 1, 1],
        ]
        self.assertIsNone(A.astar(grid, (0, 0), (2, 2)))
        self.assertIsNone(A.dijkstra(grid, (0, 0), (2, 2)))

    def test_start_on_obstacle(self):
        grid = [[1, 0], [0, 0]]
        self.assertIsNone(A.astar(grid, (0, 0), (1, 1)))

    def test_goal_on_obstacle(self):
        grid = [[0, 0], [0, 1]]
        self.assertIsNone(A.astar(grid, (0, 0), (1, 1)))


class TestOpenGrid(unittest.TestCase):
    def test_no_obstacle_equals_manhattan_and_bfs(self):
        for rows, cols in [(1, 1), (5, 5), (7, 3), (10, 10)]:
            grid = [[0] * cols for _ in range(rows)]
            start, goal = (0, 0), (rows - 1, cols - 1)
            res = A.astar(grid, start, goal)
            self.assertIsNotNone(res)
            path, cost = res
            self.assertAlmostEqual(cost, A.manhattan(start, goal))
            bfs = A.bfs(grid, start, goal)
            self.assertIsNotNone(bfs)
            self.assertAlmostEqual(cost, bfs[1])

    def test_open_grid_diagonal_equals_octile(self):
        grid = [[0] * 8 for _ in range(8)]
        start, goal = (0, 0), (7, 7)
        res = A.astar(grid, start, goal, diagonal=True)
        self.assertIsNotNone(res)
        self.assertAlmostEqual(res[1], A.octile(start, goal))


class TestOptimalityVsDijkstra(unittest.TestCase):
    """The core guarantee: A* cost == Dijkstra cost, and reachability
    agrees, across many seeded random grids for both neighborhoods."""

    def _run(self, diagonal):
        seed_base = 4242 if diagonal else 1234
        checked = 0
        no_path = 0
        for seed in range(seed_base, seed_base + 120):
            rng = __import__("random").Random(seed)
            rows = rng.randint(4, 14)
            cols = rng.randint(4, 14)
            grid = A.random_grid(rows, cols, 0.30, seed=seed)
            start, goal = (0, 0), (rows - 1, cols - 1)
            # keep start/goal open so cases are meaningful.
            grid[0][0] = 0
            grid[rows - 1][cols - 1] = 0

            a_res = A.astar(grid, start, goal, diagonal=diagonal)
            d_res = A.dijkstra(grid, start, goal, diagonal=diagonal)

            # reachability must be consistent.
            self.assertEqual(
                a_res is None, d_res is None,
                f"reachability mismatch seed={seed} diag={diagonal}",
            )
            if a_res is None:
                no_path += 1
                continue

            a_path, a_cost = a_res
            _d_path, d_cost = d_res
            # optimal cost matches the oracle.
            self.assertTrue(
                math.isclose(a_cost, d_cost, abs_tol=1e-9),
                f"A* {a_cost} != Dijkstra {d_cost} seed={seed} diag={diagonal}",
            )
            # returned path is genuinely valid and its recomputed cost matches.
            recomputed = _valid_path(grid, a_path, start, goal, diagonal)
            self.assertTrue(math.isclose(recomputed, a_cost, abs_tol=1e-9))
            checked += 1
        # sanity: the corpus actually exercised both outcomes.
        self.assertGreater(checked, 0)
        self.assertGreater(no_path, 0, "no unreachable cases -- weaken obstacles?")

    def test_reopen_cell_after_a_better_path(self):
        grid = [[0] * 7, [0, 0, 0, 1, 1, 1, 1]]
        start, goal = (0, 0), (0, 6)

        def estimate(cell, target):
            return 5 if cell == (0, 1) else 0

        result = A.astar(grid, start, goal, heuristic=estimate)
        self.assertEqual(result[1], 6)
        self.assertEqual(result[1], A.dijkstra(grid, start, goal)[1])

    def test_optimal_4_connected(self):
        self._run(diagonal=False)

    def test_optimal_8_connected(self):
        self._run(diagonal=True)


class TestHeuristicAdmissibility(unittest.TestCase):
    """h(n) must never exceed the true remaining distance dist(n, goal)."""

    def _check(self, diagonal, heuristic, seeds):
        for seed in seeds:
            rng = __import__("random").Random(seed)
            rows = rng.randint(6, 14)
            cols = rng.randint(6, 14)
            grid = A.random_grid(rows, cols, 0.25, seed=seed)
            goal = (rows - 1, cols - 1)
            grid[goal[0]][goal[1]] = 0
            # exact remaining distance from every cell to goal:
            # distances FROM goal equal distances TO goal (grid is symmetric).
            true_dist = A.dijkstra_all(grid, goal, diagonal=diagonal)
            for cell, dist in true_dist.items():
                h = heuristic(cell, goal)
                self.assertLessEqual(
                    h, dist + 1e-9,
                    f"heuristic {h} overestimates dist {dist} at {cell} "
                    f"seed={seed} diag={diagonal}",
                )

    def test_manhattan_admissible_4(self):
        self._check(False, A.manhattan, range(2000, 2040))

    def test_octile_admissible_8(self):
        self._check(True, A.octile, range(3000, 3040))

    def test_chebyshev_admissible_8(self):
        # chebyshev <= octile <= true distance, so also admissible.
        self._check(True, A.chebyshev, range(3100, 3140))


class TestNoCornerCutting(unittest.TestCase):
    def test_diagonal_blocked_between_two_obstacles(self):
        # (0,1) and (1,0) blocked -> the diagonal (0,0)->(1,1) is illegal.
        grid = [[0, 1], [1, 0]]
        legal = dict(A.neighbors(grid, (0, 0), diagonal=True))
        self.assertNotIn((1, 1), legal)
        # and there is genuinely no path in this pocket.
        self.assertIsNone(A.astar(grid, (0, 0), (1, 1), diagonal=True))


if __name__ == "__main__":
    unittest.main()
