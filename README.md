# astar

A* pathfinding on a 2D grid. Pure Python standard library, no dependencies.

The point of this project is not just to *find* a path but to
**demonstrate that the path is optimal**. A* is provably optimal when its
heuristic is *admissible* (never overestimates the true remaining cost).
The test suite turns that theorem into an executable check: for many
seeded random grids, A*'s cost is compared against Dijkstra's cost (an
independent optimal-cost oracle) and must match to within `1e-9`.

## What it does

- Grid of passable cells (`0`) and obstacles (`1`).
- 4-connected (orthogonal) or 8-connected (orthogonal + diagonal)
  movement, configurable. Orthogonal step cost `1`, diagonal step cost
  `sqrt(2)`.
- Diagonal moves may not "cut corners" between two obstacles.
- `astar(grid, start, goal, heuristic=..., diagonal=...) -> (path, cost) | None`
  - Default heuristic: **Manhattan** (4-conn) or **Octile** (8-conn).
  - `chebyshev` and `zero` heuristics also provided.
- `dijkstra(grid, start, goal, diagonal=...) -> (path, cost) | None` —
  uniform-cost search, used as the optimality reference.
- `bfs(grid, start, goal) -> (path, length) | None` — second oracle for
  the 4-connected unit-cost case.
- `render(...)` — ASCII picture of grid + path.
- CLI that builds a random (or seeded) grid, solves it, prints the grid
  with the path, and cross-checks A* against Dijkstra.

## Usage

Library:

```python
from astar import astar, dijkstra, render

grid = [
    [0, 0, 0, 0],
    [0, 1, 1, 0],
    [0, 0, 0, 0],
]
path, cost = astar(grid, (0, 0), (2, 3))
print(render(grid, path=path, start=(0, 0), goal=(2, 3)))
print(cost)
```

CLI:

```bash
python3 astar.py --rows 12 --cols 24 --obstacles 0.3 --seed 7
python3 astar.py --diagonal --seed 7
```

`#` obstacle, `.` free, `o` path, `S` start, `G` goal.

## Tests

```bash
python3 -m unittest -v
```

The suite is hermetic and deterministic (fixed seeds throughout). It
checks:

- **Optimality == Dijkstra.** For ~120 seeded random grids per
  neighborhood (varied sizes, ~30% obstacles), `astar` cost equals
  `dijkstra` cost (`math.isclose`, `abs_tol=1e-9`). When no path exists,
  both return `None` — reachability is asserted to agree. The corpus is
  verified to contain both solvable and unsolvable cases.
- **Path validity.** Every returned path starts at `start`, ends at
  `goal`, stays in bounds, never enters an obstacle, moves only between
  legal neighbors, and its independently recomputed cost equals the
  returned cost.
- **Open 4-grid == Manhattan == BFS.** On obstacle-free grids the cost
  equals the Manhattan distance and the BFS step count.
- **Heuristic admissibility.** Using `dijkstra_all` to compute exact
  remaining distances from the goal to every reachable cell, the suite
  asserts `h(n) <= dist(n, goal)` for Manhattan (4-conn), Octile and
  Chebyshev (8-conn).
- **Edge cases.** `start == goal` gives cost `0`; a walled-in goal gives
  no path (both A* and Dijkstra); start/goal on an obstacle gives no
  path; a diagonal cannot squeeze between two obstacles.

## What it does NOT do

- **Grids only.** No general graph API — nodes are grid cells, edges are
  fixed neighbor relations. It is not a drop-in shortest-path library for
  arbitrary weighted graphs.
- **Fixed costs.** Orthogonal `1`, diagonal `sqrt(2)`. No per-cell
  terrain weights, no directional costs.
- **No path smoothing / no JPS.** The path is a sequence of grid cells.
  No any-angle smoothing, no Jump Point Search or other A* speedups.
- **ASCII only.** Rendering is text. No graphics, no image export, no
  interactive visualization.
- **No weighted/inadmissible heuristics.** Everything ships admissible so
  the optimality guarantee holds; there is no tunable weight to trade
  optimality for speed.

## License

MIT — see [LICENSE](LICENSE).
