"""Floor plans made from a seed: rooms, doors and clutter, with a connectivity status that is known by construction."""
from dataclasses import dataclass

import numpy as np

from .planner import STEPS, can_step, inflate

SIZE = 64  # cells on a side
CELL = 0.15  # metres
RADIUS = 1.5  # cells of inflation, which leaves 0.225 m from a cell centre to the nearest obstacle edge
MIN_ROOM = 9  # cells


@dataclass
class Plan:
    grid: np.ndarray  # True is an obstacle; indexed [y, x]
    rooms: list  # (x0, y0, x1, y1), the upper ends excluded
    zone: list  # for each room, the group of rooms it can reach

    @property
    def connected(self): return max(self.zone) == 0


def regions(blocked):
    """Label the free cells that can reach each other by the planner's steps; 0 is blocked."""
    label, n = np.zeros(blocked.shape, int), 0
    for y, x in np.argwhere(~blocked):
        if label[y, x]: continue
        n += 1
        label[y, x], todo = n, [(x, y)]
        while todo:
            x0, y0 = todo.pop()
            for dx, dy in STEPS[:4]:  # a diagonal step is only allowed where two straight ones are
                if can_step(blocked, x0, y0, dx, dy) and not label[y0 + dy, x0 + dx]:
                    label[y0 + dy, x0 + dx] = n
                    todo.append((x0 + dx, y0 + dy))
    return label


def split(rng, x0, y0, x1, y1):
    """Cut a rectangle into rooms with a wall one cell thick between them."""
    w, h = x1 - x0, y1 - y0
    wide = w >= 2 * MIN_ROOM + 1
    tall = h >= 2 * MIN_ROOM + 1
    if not (wide or tall) or (max(w, h) < 28 and rng.random() < 0.3): return [(x0, y0, x1, y1)]
    if wide and (not tall or w > h or (w == h and rng.random() < 0.5)):
        c = int(rng.integers(x0 + MIN_ROOM, x1 - MIN_ROOM))
        return split(rng, x0, y0, c, y1) + split(rng, c + 1, y0, x1, y1)
    c = int(rng.integers(y0 + MIN_ROOM, y1 - MIN_ROOM))
    return split(rng, x0, y0, x1, c) + split(rng, x0, c + 1, x1, y1)


def shared_walls(rooms):
    """[(a, b, vertical, wall position, from, to)] for rooms with enough common wall for a door."""
    out = []
    for a, (ax0, ay0, ax1, ay1) in enumerate(rooms):
        for b, (bx0, by0, bx1, by1) in enumerate(rooms):
            if ax1 + 1 == bx0 and min(ay1, by1) - max(ay0, by0) >= 6: out.append((a, b, True, ax1, max(ay0, by0), min(ay1, by1)))
            if ay1 + 1 == by0 and min(ax1, bx1) - max(ax0, bx0) >= 6: out.append((a, b, False, ay1, max(ax0, bx0), min(ax1, bx1)))
    return out


def generate(seed, size=SIZE, connected=True, clutter=0.10):
    """A plan whose rooms are all joined, or with connected=False, one in two parts that no route joins."""
    rng = np.random.default_rng([seed, size, connected])
    grid = np.ones((size, size), bool)
    rooms = split(rng, 1, 1, size - 1, size - 1)
    for x0, y0, x1, y1 in rooms: grid[y0:y1, x0:x1] = False

    # Doors form a spanning tree of the rooms, plus a few more that make loops.
    walls = shared_walls(rooms)
    rng.shuffle(walls)
    zone, tree, spare = list(range(len(rooms))), [], []

    def join(doors):
        for d in doors:
            a, b = zone[int(d[0])], zone[int(d[1])]
            if a == b: spare.append(d)
            else:
                tree.append(d)
                for i, z in enumerate(zone):
                    if z == b: zone[i] = a

    join(walls)
    assert len(set(zone)) == 1, "rooms do not share enough wall"
    doors = tree + [d for d in spare if rng.random() < 0.35]
    if not connected:  # drop one door of the tree, and every other door between the two parts
        cut = int(rng.integers(len(tree)))
        kept = tree[:cut] + tree[cut + 1:]
        candidates, zone[:] = doors, range(len(rooms))
        tree, spare = [], []
        join(kept)
        doors = [d for d in candidates if zone[int(d[0])] == zone[int(d[1])]]
    names = {z: i for i, z in enumerate(dict.fromkeys(zone))}
    zone = [names[z] for z in zone]

    keep_clear = np.zeros_like(grid)
    for _, _, vertical, at, lo, hi in doors:
        width = int(rng.integers(4, min(7, hi - lo) + 1))
        p = int(rng.integers(lo, hi - width + 1))
        rows, cols = (slice(p, p + width), slice(at, at + 1)) if vertical else (slice(at, at + 1), slice(p, p + width))
        grid[rows, cols] = False
        around = (slice(max(p - 1, 0), p + width + 1), slice(at - 4, at + 5)) if vertical else (slice(at - 4, at + 5), slice(max(p - 1, 0), p + width + 1))
        keep_clear[around] = True

    # Clutter stays only if the space a robot can use in that room stays in one piece.
    for x0, y0, x1, y1 in rooms:
        room = grid[y0 - 1:y1 + 1, x0 - 1:x1 + 1]  # a view that includes the walls
        for _ in range(int(clutter * (x1 - x0) * (y1 - y0) / 6)):
            w, h = rng.integers(1, 5, 2)
            x, y = rng.integers(x0, x1 - w + 1), rng.integers(y0, y1 - h + 1)
            if keep_clear[y:y + h, x:x + w].any() or grid[y:y + h, x:x + w].any(): continue
            grid[y:y + h, x:x + w] = True
            if regions(inflate(room, RADIUS)).max() != 1: grid[y:y + h, x:x + w] = False
    return Plan(grid, rooms, zone)


def pick_queries(plan, rng, n, far=20):
    """n pairs of free cells at least `far` cells apart that a route joins. Returns [(start, goal)]."""
    label = regions(inflate(plan.grid, RADIUS))
    cells, out = np.argwhere(label > 0)[:, ::-1], []
    while len(out) < n:
        (sx, sy), (gx, gy) = cells[rng.integers(len(cells), size=2)].tolist()
        if label[sy, sx] == label[gy, gx] and np.hypot(sx - gx, sy - gy) >= far: out.append(((sx, sy), (gx, gy)))
    return out
