"""A two-wheeled robot with noisy odometry and a lidar, moving in a floor plan. Lengths are metres, angles radians."""
from dataclasses import dataclass

import numpy as np

from .floorplan import CELL, RADIUS, regions
from .planner import Query, inflate, solve

AXLE = 0.3
MAX_RANGE = 8.0
SPEED, TURN = 0.5, 1.5  # limits, m/s and rad/s
TICK, TICKS_PER_SCAN = 0.1, 3


@dataclass(frozen=True)
class Noise:
    wheel_scale: float = 0.0  # spread of each wheel's fixed scale error, drawn once a run
    wheel_random: float = 0.0  # spread of the error over one metre of wheel travel
    lidar: float = 0.0  # spread of a range, metres
    dropout: float = 0.0  # share of beams that return nothing


def wrap(a): return (a + np.pi) % (2 * np.pi) - np.pi


def move(pose, left, right):
    """The pose after the wheels roll these distances at a constant rate: an exact arc."""
    x, y, a = pose
    d, turn = (left + right) / 2, (right - left) / AXLE
    chord = d * np.sinc(turn / 2 / np.pi)  # sinc is sin(pi x) / (pi x)
    return np.array([x + chord * np.cos(a + turn / 2), y + chord * np.sin(a + turn / 2), wrap(a + turn)])


def raycast(grid, pose, angles, max_range=MAX_RANGE):
    """Distance along each beam to the first blocked cell, cell by cell; inf beyond max_range."""
    a = pose[2] + np.asarray(angles, float)
    dirs = np.stack([np.cos(a), np.sin(a)])
    at = np.asarray(pose[:2], float)[:, None]
    cell = np.repeat(np.floor(at / CELL).astype(int), len(a), 1)
    step = np.where(dirs > 0, 1, -1)
    edge = np.where(dirs > 0, (cell + 1) * CELL - at, at - cell * CELL)
    with np.errstate(divide="ignore", invalid="ignore"):
        per_cell = np.abs(CELL / dirs)
        nxt = np.where(dirs != 0, edge / np.abs(dirs), np.inf)
    out, live = np.full(len(a), np.inf), np.arange(len(a))
    size = np.array(grid.shape[::-1])
    while live.size:
        axis = np.argmin(nxt[:, live], 0)
        t = nxt[axis, live]
        cell[axis, live] += step[axis, live]
        nxt[axis, live] += per_cell[axis, live]
        x, y = cell[:, live]
        ok = (t <= max_range) & (x >= 0) & (y >= 0) & (x < size[0]) & (y < size[1])
        hit = ok.copy()
        hit[ok] = grid[y[ok], x[ok]]
        out[live[hit]] = t[hit]
        live = live[ok & ~hit]
    return out


def scan(grid, pose, angles, noise, rng):
    """A noisy scan. A beam that is lost or sees nothing is inf."""
    r = raycast(grid, pose, angles)
    r = np.maximum(r + rng.normal(0, noise.lidar, len(r)), 0.01)
    r[rng.random(len(r)) < noise.dropout] = np.inf
    return r


def tour(plan, rng, stops):
    """A route in metres through random cells, planned on the true map."""
    blocked = inflate(plan.grid, RADIUS)
    label = regions(blocked)
    cells = np.argwhere(label == np.bincount(label[label > 0]).argmax())[:, ::-1]
    points = [tuple(p) for p in cells[rng.integers(len(cells), size=stops + 1)].tolist()]
    answers, _ = solve([Query(plan.grid, a, b, RADIUS) for a, b in zip(points, points[1:])])
    return (np.concatenate([a.path for a in answers]) + 0.5) * CELL


@dataclass
class Drive:
    angles: np.ndarray
    true: np.ndarray  # one pose for each scan
    steps: list  # for each scan, the (left, right) wheel readings since the last one
    scans: np.ndarray


def drive(plan, seed, noise, stops=8, beams=120):
    """Steer along a tour. The steering sees the true pose, so estimates never change the drive."""
    rng = np.random.default_rng([seed, 1])
    route = tour(plan, rng, stops)
    angles = np.linspace(-np.pi, np.pi, beams, endpoint=False)
    scale = 1 + rng.normal(0, noise.wheel_scale, 2)
    pose = np.array([*route[0], rng.uniform(-np.pi, np.pi)])
    true, steps, scans = [pose], [[]], [scan(plan.grid, pose, angles, noise, rng)]
    at, tick, readings = 0, 0, []
    while at < len(route) - 1 or np.hypot(*(route[-1] - pose[:2])) > 0.05:
        while at < len(route) - 1 and np.hypot(*(route[at] - pose[:2])) < 0.15: at += 1
        dx, dy = route[at] - pose[:2]
        off = wrap(np.arctan2(dy, dx) - pose[2])
        turn = np.clip(3 * off, -TURN, TURN) * TICK
        ahead = min(SPEED * TICK, np.hypot(dx, dy)) * max(0.0, 1 - abs(off) / 0.5)  # turn on the spot when facing away
        wheels = np.array([ahead - turn * AXLE / 2, ahead + turn * AXLE / 2])
        pose = move(pose, *wheels)
        readings.append(wheels * scale + rng.normal(0, 1, 2) * noise.wheel_random * np.sqrt(np.abs(wheels)))
        tick += 1
        if tick % TICKS_PER_SCAN == 0:
            true.append(pose), steps.append(readings), scans.append(scan(plan.grid, pose, angles, noise, rng))
            readings = []
    return Drive(angles, np.array(true), steps, np.array(scans))
