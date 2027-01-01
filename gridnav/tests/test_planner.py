import math, subprocess

import numpy as np
import pytest

from gridnav.floorplan import RADIUS, generate, pick_queries, regions
from gridnav.planner import BINARY, Query, can_step, dijkstra, encode, inflate, solve

ROOT = BINARY.parent.parent
BINARIES = [p for p in (ROOT / d / "gridnav" for d in ("build", "build-tsan", "build-asan")) if p.exists()]
assert BINARIES, "build the C++ program first: cmake -B build && cmake --build build"
each_binary = pytest.mark.parametrize("binary", BINARIES, ids=lambda p: p.parent.name)


def random_queries(n, seed):
    """Random noise maps of many shapes, with free and blocked ends, near and far."""
    rng = np.random.default_rng(seed)
    for _ in range(n):
        h, w = rng.integers(1, 36, 2)
        grid = rng.random((h, w)) < rng.uniform(0, 0.45)
        start, goal = (tuple(rng.integers((w, h)).tolist()) for _ in range(2))
        yield Query(grid, start, goal, float(rng.choice([0, 0, 1, 1.5])))


def check_path(q, a):
    """The path joins start and goal by legal steps and has the length it claims."""
    blocked, path = inflate(q.grid, q.inflation), a.path.tolist()
    assert tuple(path[0]) == q.start and tuple(path[-1]) == q.goal
    assert all(can_step(blocked, x, y, u - x, v - y) and max(abs(u - x), abs(v - y)) == 1 for (x, y), (u, v) in zip(path, path[1:]))
    assert sum(math.dist(p, n) for p, n in zip(path, path[1:])) == pytest.approx(a.cost)


@each_binary
def test_cost_equals_dijkstra(binary):
    queries = list(random_queries(600, 1))
    for seed in range(20):
        plan = generate(seed, connected=seed % 2 == 0)
        queries += [Query(plan.grid, *pair, RADIUS) for pair in pick_queries(plan, np.random.default_rng(seed), 2)]
    answers, _ = solve(queries, 4, binary)
    for q, a in zip(queries, answers):
        want = dijkstra(inflate(q.grid, q.inflation), q.start, q.goal)
        assert a.found == (want is not None)
        if a.found:
            assert a.cost == pytest.approx(want, abs=1e-9)
            check_path(q, a)
    assert 100 < sum(a.found for a in answers) < len(answers) - 100


@each_binary
def test_threads_do_not_change_the_answers(binary):
    queries = list(random_queries(500, 2))  # many more than the queue holds
    one, _ = solve(queries, 1, binary)
    for threads in (2, 6):
        for a, b in zip(one, solve(queries, threads, binary)[0]):
            assert (a.found, a.expanded, a.straight, a.diagonal, a.path.tolist()) == (b.found, b.expanded, b.straight, b.diagonal, b.path.tolist())


@each_binary
@pytest.mark.parametrize("scale,weight", [(0, 0), (1, 0), (1.5, 0), (3, 0), (1, 1), (1, 4)])
def test_any_heat_keeps_the_length_bound(binary, scale, weight):
    """Random heat is the worst adviser; the path must still be legal and within the stated factor."""
    rng, queries = np.random.default_rng(3), list(random_queries(200, 3))
    best, _ = solve(queries, 2, binary)
    for q in queries: q.scale, q.guide_weight, q.heat = scale, weight, rng.random(q.grid.shape) if weight else None
    for q, a, b in zip(queries, solve(queries, 2, binary)[0], best):
        assert a.found == b.found
        if a.found:
            check_path(q, a)
            assert b.cost - 1e-9 <= a.cost <= max(1, scale + weight) * b.cost + 1e-9


@each_binary
def test_bad_input_is_refused(binary):
    good = encode([Query(np.zeros((4, 5), bool), (0, 0), (4, 3), heat=np.ones((4, 5)))])
    call = lambda data, *args: subprocess.run([binary, *args], input=data, capture_output=True).returncode
    assert call(good, "1") == 0 and call(encode([]), "1") == 0
    assert call(good[:-1], "1") == call(b"", "1") == call(good, "0") == call(good) == call(good, "65") == 2
    for q in (Query(np.zeros((4, 5), bool), (0, 0), (1, 1), inflation=-1.0), Query(np.zeros((4, 5), bool), (0, 0), (1, 1), scale=math.nan), Query(np.zeros((4, 5), bool), (0, 0), (1, 1), heat=np.full((4, 5), 1.5))):
        assert call(encode([q]), "1") == 2
    outside = solve([Query(np.zeros((4, 5), bool), (-1, 0), (1, 1)), Query(np.zeros((4, 5), bool), (0, 0), (5, 1))], 1, binary)[0]
    assert not any(a.found for a in outside)


def test_inflation_and_corners():
    grid = np.zeros((7, 7), bool)
    grid[3, 3] = True
    assert inflate(grid, 0).sum() == 1 and inflate(grid, 1).sum() == 5 and inflate(grid, 1.5).sum() == 9 and inflate(grid, 2).sum() == 13
    corner = np.array([[0, 1], [1, 0]], bool)
    beside = np.array([[0, 0], [1, 0]], bool)
    a, b = solve([Query(corner, (0, 0), (1, 1)), Query(beside, (0, 0), (1, 1))])[0]
    assert not a.found and b.cost == 2


@pytest.mark.parametrize("connected", [True, False])
def test_floor_plans_have_the_connectivity_they_claim(connected):
    for seed in range(60):
        plan = generate(seed, connected=connected)
        assert plan.connected == connected and np.array_equal(plan.grid, generate(seed, connected=connected).grid)
        label = regions(inflate(plan.grid, RADIUS))
        assert label.max() == (1 if connected else 2)
        for (x0, y0, x1, y1), zone in zip(plan.rooms, plan.zone):  # every room is usable and belongs to its own part
            found = set(np.unique(label[y0:y1, x0:x1])) - {0}
            assert len(found) == 1
            plan.zone[plan.rooms.index((x0, y0, x1, y1))] = (zone, found.pop())
        assert len(set(plan.zone)) == label.max()
