"""A* pathfinding on a 2D grid, pure standard library.

A grid is a rectangular matrix of cells. Each cell is either passable (0)
or an obstacle (1). Movement is 4-connected (orthogonal) or 8-connected
(orthogonal + diagonal). Orthogonal steps cost 1, diagonal steps cost
sqrt(2).

The module provides:
  - astar(grid, start, goal, ...) -> (path, cost) | None
  - dijkstra(grid, start, goal, ...) -> (path, cost) | None   (reference)
  - bfs(grid, start, goal)         -> (path, length) | None    (4-conn only)
  - render(grid, path=...)         -> str  (ASCII art)
  - heuristics: manhattan, octile, chebyshev, zero

Coordinates are (row, col) tuples. Nothing here depends on anything
outside the Python standard library.
"""

from __future__ import annotations

import argparse
import heapq
import math
import random
from typing import Callable, Iterable, Optional

SQRT2 = math.sqrt(2.0)

# A cell coordinate.
Cell = tuple[int, int]
# path + total cost, or None when no path exists.
Result = Optional[tuple[list[Cell], float]]
Heuristic = Callable[[Cell, Cell], float]


# --------------------------------------------------------------------------
# Grid helpers
# --------------------------------------------------------------------------
def in_bounds(grid: list[list[int]], cell: Cell) -> bool:
    """True if cell is inside the grid rectangle."""
    r, c = cell
    return 0 <= r < len(grid) and 0 <= c < len(grid[0])


def passable(grid: list[list[int]], cell: Cell) -> bool:
    """True if cell is inside the grid and not an obstacle."""
    return in_bounds(grid, cell) and grid[cell[0]][cell[1]] == 0


# 4-connected offsets, cost 1.
_ORTHO = [(-1, 0), (1, 0), (0, -1), (0, 1)]
# extra diagonals for 8-connected, cost sqrt(2).
_DIAG = [(-1, -1), (-1, 1), (1, -1), (1, 1)]


def neighbors(
    grid: list[list[int]], cell: Cell, diagonal: bool = False
) -> Iterable[tuple[Cell, float]]:
    """Yield (neighbor, step_cost) for every passable neighbor of cell.

    With diagonal=True the 8-connected neighborhood is used. A diagonal
    move is only allowed when it does not cut the corner between two
    obstacles, i.e. at least one of the two orthogonally adjacent cells
    shared with the diagonal must be passable. This keeps the move set
    physically meaningful and keeps the octile heuristic admissible.
    """
    r, c = cell
    for dr, dc in _ORTHO:
        nxt = (r + dr, c + dc)
        if passable(grid, nxt):
            yield nxt, 1.0
    if diagonal:
        for dr, dc in _DIAG:
            nxt = (r + dr, c + dc)
            if not passable(grid, nxt):
                continue
            # forbid corner cutting: both orthogonal cells must be open.
            if passable(grid, (r + dr, c)) and passable(grid, (r, c + dc)):
                yield nxt, SQRT2


# --------------------------------------------------------------------------
# Heuristics
# --------------------------------------------------------------------------
def zero(a: Cell, b: Cell) -> float:
    """Trivial admissible heuristic (turns A* into Dijkstra)."""
    return 0.0


def manhattan(a: Cell, b: Cell) -> float:
    """L1 distance. Admissible for 4-connected grids with unit cost."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def chebyshev(a: Cell, b: Cell) -> float:
    """L-infinity distance. Admissible for 8-connected grids where a
    diagonal would cost 1 -- with sqrt(2) diagonals it is still
    admissible but weaker than octile."""
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def octile(a: Cell, b: Cell) -> float:
    """Exact cost of an unobstructed 8-connected move (cost 1 / sqrt(2)).

    dx, dy are the axis distances; you take min(dx, dy) diagonal steps
    and |dx - dy| straight steps. This is the tightest admissible
    heuristic for the sqrt(2)-diagonal grid.
    """
    dx = abs(a[0] - b[0])
    dy = abs(a[1] - b[1])
    return (dx + dy) + (SQRT2 - 2.0) * min(dx, dy)


def default_heuristic(diagonal: bool) -> Heuristic:
    """Pick the standard admissible heuristic for the connectivity."""
    return octile if diagonal else manhattan


# --------------------------------------------------------------------------
# Path reconstruction
# --------------------------------------------------------------------------
def _reconstruct(came_from: dict[Cell, Cell], start: Cell, goal: Cell) -> list[Cell]:
    path = [goal]
    node = goal
    while node != start:
        node = came_from[node]
        path.append(node)
    path.reverse()
    return path


# --------------------------------------------------------------------------
# A*
# --------------------------------------------------------------------------
def astar(
    grid: list[list[int]],
    start: Cell,
    goal: Cell,
    heuristic: Optional[Heuristic] = None,
    diagonal: bool = False,
) -> Result:
    """A* search. Returns (path, cost) or None if no path exists.

    path includes both start and goal. cost is the sum of step costs.
    heuristic defaults to Manhattan (4-conn) or Octile (8-conn). With an
    admissible heuristic the returned cost is provably optimal.
    """
    if not passable(grid, start) or not passable(grid, goal):
        return None
    if heuristic is None:
        heuristic = default_heuristic(diagonal)
    if start == goal:
        return [start], 0.0

    # g_score[n] = best known cost from start to n.
    g_score: dict[Cell, float] = {start: 0.0}
    came_from: dict[Cell, Cell] = {}
    # heap entries: (f = g + h, tie_counter, cell). tie_counter keeps the
    # ordering deterministic and avoids comparing tuples.
    counter = 0
    open_heap: list[tuple[float, int, Cell]] = [(heuristic(start, goal), counter, start)]
    closed: set[Cell] = set()

    while open_heap:
        _f, _cnt, current = heapq.heappop(open_heap)
        if current in closed:
            continue
        if current == goal:
            return _reconstruct(came_from, start, goal), g_score[goal]
        closed.add(current)
        base = g_score[current]
        for nxt, step in neighbors(grid, current, diagonal):
            tentative = base + step
            if tentative < g_score.get(nxt, math.inf):
                # An admissible but inconsistent heuristic can close a cell too early.
                closed.discard(nxt)
                g_score[nxt] = tentative
                came_from[nxt] = current
                counter += 1
                heapq.heappush(open_heap, (tentative + heuristic(nxt, goal), counter, nxt))
    return None


# --------------------------------------------------------------------------
# Dijkstra (uniform-cost search) -- reference implementation
# --------------------------------------------------------------------------
def dijkstra(
    grid: list[list[int]],
    start: Cell,
    goal: Cell,
    diagonal: bool = False,
) -> Result:
    """Dijkstra / uniform-cost search. Returns (path, cost) or None.

    This is A* with the zero heuristic, written out separately so the
    tests have an independent optimal-cost oracle.
    """
    if not passable(grid, start) or not passable(grid, goal):
        return None
    if start == goal:
        return [start], 0.0

    dist: dict[Cell, float] = {start: 0.0}
    came_from: dict[Cell, Cell] = {}
    counter = 0
    heap: list[tuple[float, int, Cell]] = [(0.0, counter, start)]
    settled: set[Cell] = set()

    while heap:
        d, _cnt, current = heapq.heappop(heap)
        if current in settled:
            continue
        if current == goal:
            return _reconstruct(came_from, start, goal), dist[goal]
        settled.add(current)
        for nxt, step in neighbors(grid, current, diagonal):
            if nxt in settled:
                continue
            nd = d + step
            if nd < dist.get(nxt, math.inf):
                dist[nxt] = nd
                came_from[nxt] = current
                counter += 1
                heapq.heappush(heap, (nd, counter, nxt))
    return None


def dijkstra_all(
    grid: list[list[int]],
    start: Cell,
    diagonal: bool = False,
) -> dict[Cell, float]:
    """Shortest-path cost from start to every reachable cell.

    Used by the tests to check heuristic admissibility against exact
    remaining distances.
    """
    dist: dict[Cell, float] = {start: 0.0}
    counter = 0
    heap: list[tuple[float, int, Cell]] = [(0.0, counter, start)]
    settled: set[Cell] = set()
    while heap:
        d, _cnt, current = heapq.heappop(heap)
        if current in settled:
            continue
        settled.add(current)
        for nxt, step in neighbors(grid, current, diagonal):
            nd = d + step
            if nd < dist.get(nxt, math.inf):
                dist[nxt] = nd
                counter += 1
                heapq.heappush(heap, (nd, counter, nxt))
    return dist


# --------------------------------------------------------------------------
# BFS -- 4-connected unit-cost oracle
# --------------------------------------------------------------------------
def bfs(grid: list[list[int]], start: Cell, goal: Cell) -> Result:
    """Breadth-first search on the 4-connected grid. Returns (path, length).

    length is the number of steps (== cost, since every step costs 1).
    Only valid for 4-connectivity; provided as a second independent
    oracle for the no-obstacle case.
    """
    if not passable(grid, start) or not passable(grid, goal):
        return None
    if start == goal:
        return [start], 0.0
    from collections import deque

    came_from: dict[Cell, Cell] = {}
    seen = {start}
    queue: deque[tuple[Cell, int]] = deque([(start, 0)])
    while queue:
        current, depth = queue.popleft()
        if current == goal:
            return _reconstruct(came_from, start, goal), float(depth)
        for nxt, _step in neighbors(grid, current, diagonal=False):
            if nxt not in seen:
                seen.add(nxt)
                came_from[nxt] = current
                queue.append((nxt, depth + 1))
    return None


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------
def render(
    grid: list[list[int]],
    path: Optional[list[Cell]] = None,
    start: Optional[Cell] = None,
    goal: Optional[Cell] = None,
) -> str:
    """Return an ASCII picture of the grid.

    '#' obstacle, '.' free, 'o' path cell, 'S' start, 'G' goal.
    """
    path_set = set(path or [])
    rows = []
    for r, row in enumerate(grid):
        chars = []
        for c, val in enumerate(row):
            cell = (r, c)
            if cell == start:
                chars.append("S")
            elif cell == goal:
                chars.append("G")
            elif val == 1:
                chars.append("#")
            elif cell in path_set:
                chars.append("o")
            else:
                chars.append(".")
        rows.append("".join(chars))
    return "\n".join(rows)


# --------------------------------------------------------------------------
# Random grids + CLI
# --------------------------------------------------------------------------
def random_grid(
    rows: int, cols: int, obstacle_prob: float, seed: Optional[int] = None
) -> list[list[int]]:
    """Build a random grid; each cell is an obstacle with obstacle_prob."""
    rng = random.Random(seed)
    return [
        [1 if rng.random() < obstacle_prob else 0 for _ in range(cols)]
        for _ in range(rows)
    ]


def _free_corner(grid: list[list[int]], corner: str) -> Cell:
    """Return the given corner, clearing it if it happens to be blocked."""
    rows, cols = len(grid), len(grid[0])
    cell = {"tl": (0, 0), "br": (rows - 1, cols - 1)}[corner]
    grid[cell[0]][cell[1]] = 0
    return cell


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Solve a random or example grid with A* (Dijkstra cross-check)."
    )
    parser.add_argument("--rows", type=int, default=12)
    parser.add_argument("--cols", type=int, default=24)
    parser.add_argument("--obstacles", type=float, default=0.30,
                        help="obstacle probability (0..1)")
    parser.add_argument("--seed", type=int, default=None,
                        help="random seed (default: nondeterministic)")
    parser.add_argument("--diagonal", action="store_true",
                        help="use 8-connected movement (sqrt(2) diagonals)")
    args = parser.parse_args(argv)

    grid = random_grid(args.rows, args.cols, args.obstacles, args.seed)
    start = _free_corner(grid, "tl")
    goal = _free_corner(grid, "br")

    print(f"Grid {args.rows}x{args.cols}, obstacles={args.obstacles}, "
          f"seed={args.seed}, "
          f"{'8-connected' if args.diagonal else '4-connected'}")
    print(f"start={start} goal={goal}\n")

    result = astar(grid, start, goal, diagonal=args.diagonal)
    reference = dijkstra(grid, start, goal, diagonal=args.diagonal)

    if result is None:
        print(render(grid, start=start, goal=goal))
        print("\nNo path found (A*).")
        # Dijkstra must agree.
        print(f"Dijkstra agrees: {reference is None}")
        return 0

    path, cost = result
    print(render(grid, path=path, start=start, goal=goal))
    print(f"\nA* cost      = {cost:.4f}  ({len(path)} cells)")
    if reference is not None:
        ref_cost = reference[1]
        print(f"Dijkstra cost = {ref_cost:.4f}")
        print(f"Optimal (A* == Dijkstra): {math.isclose(cost, ref_cost, abs_tol=1e-9)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
