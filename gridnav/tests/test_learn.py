from multiprocessing.pool import ThreadPool

import numpy as np
import torch

from gridnav import learn
from gridnav.planner import can_step, inflate

torch.set_num_threads(2)


def test_turning_a_batch_moves_points_with_the_map():
    rng = np.random.default_rng(0)
    blocked, target = (torch.from_numpy(rng.random((6, 16, 16)).astype(np.float32)) for _ in range(2))
    s, g = (torch.from_numpy(rng.integers(0, 16, (6, 2))) for _ in range(2))
    n = torch.arange(6)
    for k in range(4):
        for flip in (False, True):
            b2, s2, g2, t2 = learn.turned((blocked, s, g, target), k, flip)
            assert torch.equal(b2[n, s2[:, 1], s2[:, 0]], blocked[n, s[:, 1], s[:, 0]])
            assert torch.equal(t2[n, g2[:, 1], g2[:, 0]], target[n, g[:, 1], g[:, 0]])


def test_following_the_exact_path_reaches_the_goal():
    """With heat that rises along the A* path and is zero elsewhere, both ways of following must arrive."""
    queries, answers = learn.dataset(range(10), 2, ThreadPool(1))
    for q, a in zip(queries, answers):
        heat = np.zeros(q.grid.shape, np.float32)
        heat[a.path[:, 1], a.path[:, 0]] = np.linspace(0.5, 1, len(a.path))
        for look in (False, True):
            outcome, path = learn.follow(heat, inflate(q.grid, q.inflation), q.start, q.goal, look)
            assert outcome == "reached" and learn.length(path) <= a.cost + 1e-9


def test_following_reports_collisions_and_dead_ends():
    blocked = np.zeros((5, 5), bool)
    blocked[:, 2] = True
    heat = np.tile(np.linspace(0, 1, 5), (5, 1))
    assert learn.follow(heat, blocked, (0, 2), (4, 2), look=False)[0] == "collision"
    outcome, path = learn.follow(heat, blocked, (0, 2), (4, 2), look=True)
    assert outcome == "stuck" and all(can_step(blocked, x, y, u - x, v - y) for (x, y), (u, v) in zip(path, path[1:]))


def test_training_lowers_the_loss_and_repeats():
    data = learn.tensors(*learn.dataset(range(8), 2, ThreadPool(1)))
    runs = [learn.train(data, data, 3, "cpu", batch=8, log=lambda _: None) for _ in range(2)]
    assert runs[0][1] == runs[1][1] and runs[0][1][-1][0] < runs[0][1][0][0]
    heat = learn.heatmap(runs[0][0], learn.dataset([9], 1, ThreadPool(1))[0][0])
    assert heat.shape == (64, 64) and 0 <= heat.min() and heat.max() <= 1
