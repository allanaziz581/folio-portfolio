import numpy as np
import pytest

from gridnav import mapping, robot
from gridnav.floorplan import CELL, generate
from gridnav.robot import Noise, drive, move, raycast, scan

ANGLES = np.linspace(-np.pi, np.pi, 360, endpoint=False)


def box(size):
    grid = np.ones((size, size), bool)
    grid[1:-1, 1:-1] = False
    return grid


def test_lidar_matches_the_distance_to_the_walls_of_a_room():
    rng = np.random.default_rng(0)
    for size in (10, 23, 40):
        lo, hi = CELL, (size - 1) * CELL
        for _ in range(20):
            pose = np.array([*rng.uniform(lo + 1e-3, hi - 1e-3, 2), rng.uniform(-np.pi, np.pi)])
            d = np.stack([np.cos(pose[2] + ANGLES), np.sin(pose[2] + ANGLES)])
            p = pose[:2, None]
            want = np.where(d > 0, (hi - p) / d, (lo - p) / d).min(0)
            assert np.allclose(raycast(box(size), pose, ANGLES, 100), want, atol=1e-9)


def test_lidar_sees_a_pillar_and_stops_at_its_range():
    grid = box(40)
    grid[20, 30] = True
    pose = np.array([10.5 * CELL, 20.5 * CELL, 0])
    assert raycast(grid, pose, [0, np.pi], 100) == pytest.approx([19.5 * CELL, 9.5 * CELL])
    assert np.isinf(raycast(grid, pose, [0], 19 * CELL)).all()


def test_lidar_noise_and_dropout_have_the_size_asked_for():
    pose, angles = np.array([3.0, 3.0, 0.3]), np.linspace(-np.pi, np.pi, 20_000, endpoint=False)
    r = scan(box(40), pose, angles, Noise(lidar=0.03, dropout=0.2), np.random.default_rng(1))
    lost = np.isinf(r)
    assert lost.mean() == pytest.approx(0.2, abs=0.015)
    assert (r - raycast(box(40), pose, angles))[~lost].std() == pytest.approx(0.03, rel=0.05)


def test_wheels_drive_straight_lines_circles_and_turns():
    assert move((1, 2, np.pi / 2), 0.5, 0.5) == pytest.approx([1, 2.5, np.pi / 2])
    assert move((1, 2, 0), -0.15 * np.pi / 2, 0.15 * np.pi / 2) == pytest.approx([1, 2, np.pi / 2])
    r = 0.7  # a quarter circle to the left about (0, r)
    quarter = move((0, 0, 0), (r - robot.AXLE / 2) * np.pi / 2, (r + robot.AXLE / 2) * np.pi / 2)
    assert quarter == pytest.approx([r, r, np.pi / 2])
    pose = np.zeros(3)
    for _ in range(10): pose = move(pose, 0.03, 0.05)
    assert pose == pytest.approx(move(np.zeros(3), 0.3, 0.5))


def test_drive_keeps_off_obstacles_and_perfect_wheels_give_the_true_path():
    plan = generate(1)
    d = drive(plan, 1, Noise(), stops=3)
    x, y = np.floor(d.true[:, :2].T / CELL).astype(int)
    assert len(d.true) > 50 and not plan.grid[y, x].any()
    _, poses = mapping.build(d, plan.grid.shape, "odometry")
    assert np.allclose(poses[:, :2], d.true[:, :2])
    again = drive(plan, 1, Noise(), stops=3)
    assert np.array_equal(d.true, again.true) and np.array_equal(d.scans, again.scans)


def test_map_from_true_poses_matches_the_room():
    plan = generate(2)
    d = drive(plan, 2, Noise(), stops=4)
    m, _ = mapping.build(d, plan.grid.shape, "true")
    assert mapping.iou(m, plan.grid, m.odds != 0) > 0.9  # beams that graze a corner mark a few free cells


def test_scan_matching_finds_a_known_offset():
    plan = generate(3)
    d = drive(plan, 3, Noise(), stops=4)
    m, _ = mapping.build(d, plan.grid.shape, "true")
    for k in (20, 60, 100):
        found = m.match(d.true[k] + [0.1, -0.08, 0.04], d.angles, d.scans[k])
        assert np.hypot(*(found - d.true[k])[:2]) < 0.03 and abs(robot.wrap(found[2] - d.true[k][2])) < 0.01


def test_reframe_keeps_every_pose_in_the_same_place_in_the_plan():
    plan = generate(4)
    rng = np.random.default_rng(4)
    poses = np.column_stack([rng.uniform(CELL, 63 * CELL, (500, 2)), np.zeros(500)])
    grid, moved = mapping.reframe(plan.grid, poses, np.pi / 2, (0, 0))
    a, b = (np.floor(p[:, :2].T / CELL).astype(int) for p in (poses, moved))
    assert np.array_equal(plan.grid[a[1], a[0]], grid[b[1], b[0]]) and np.allclose(moved[:, 2], np.pi / 2)
