"""Calls the C++ planner, and a plain Dijkstra to check it against."""
import heapq, math, pathlib, struct, subprocess
from dataclasses import dataclass

import numpy as np

BINARY = pathlib.Path(__file__).resolve().parent.parent / "build/gridnav"
STEPS = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]


@dataclass
class Query:
    """Points are (x, y) cells. See src/astar.hpp for scale and guide_weight."""
    grid: np.ndarray
    start: tuple
    goal: tuple
    inflation: float = 0.0
    scale: float = 1.0
    guide_weight: float = 0.0
    heat: np.ndarray | None = None


@dataclass
class Answer:
    found: bool
    expanded: int
    straight: int
    diagonal: int
    ns: int
    path: np.ndarray  # one (x, y) row for each cell

    @property
    def cost(self): return self.straight + self.diagonal * math.sqrt(2)


def encode(queries):
    out = [struct.pack("=i", len(queries))]
    for q in queries:
        h, w = q.grid.shape
        out.append(struct.pack("=7i3d", w, h, *map(int, (*q.start, *q.goal)), q.heat is not None, q.inflation, q.scale, q.guide_weight))
        out.append(q.grid.astype(np.uint8).tobytes())
        if q.heat is not None:
            assert q.heat.shape == q.grid.shape
            out.append(q.heat.astype(np.float32).tobytes())
    return b"".join(out)


def solve(queries, threads=1, binary=BINARY):
    """Return ([Answer], wall nanoseconds for the batch)."""
    r = subprocess.run([binary, str(threads)], input=encode(queries), capture_output=True)
    if r.returncode: raise RuntimeError(r.stderr.decode())
    (wall,), at, out = struct.unpack_from("=q", r.stdout), 8, []
    for q in queries:
        found, expanded, straight, diagonal, ns, n = struct.unpack_from("=6q", r.stdout, at)
        cells = np.frombuffer(r.stdout, np.int32, n, at + 48)
        at += 48 + 4 * n
        out.append(Answer(bool(found), expanded, straight, diagonal, ns, np.stack([cells % q.grid.shape[1], cells // q.grid.shape[1]], 1)))
    return out, wall


def inflate(grid, radius):
    """Block every cell whose centre is within `radius` cells of a blocked one."""
    r, (h, w) = int(radius), grid.shape
    out = np.zeros((h + 2 * r, w + 2 * r), bool)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= radius * radius: out[r + dy:r + dy + h, r + dx:r + dx + w] |= grid
    return out[r:r + h, r:r + w]


def can_step(blocked, x, y, dx, dy):
    """The step rule of the C++ planner."""
    h, w = blocked.shape
    if not (0 <= x + dx < w and 0 <= y + dy < h) or blocked[y + dy, x + dx]: return False
    return not (dx and dy) or not (blocked[y, x + dx] or blocked[y + dy, x])


def dijkstra(blocked, start, goal):
    """Cost of the shortest path, or None."""
    if blocked[start[1], start[0]] or blocked[goal[1], goal[0]]: return None
    best, queue = {start: 0.0}, [(0.0, start)]
    while queue:
        g, (x, y) = heapq.heappop(queue)
        if (x, y) == goal: return g
        if g > best[x, y]: continue
        for dx, dy in STEPS:
            if not can_step(blocked, x, y, dx, dy): continue
            n, c = (x + dx, y + dy), g + math.hypot(dx, dy)
            if c < best.get(n, math.inf):
                best[n] = c
                heapq.heappush(queue, (c, n))
    return None
