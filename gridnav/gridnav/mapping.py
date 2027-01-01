"""An occupancy grid in log-odds, and a scan matcher that finds the pose against the map built so far.

There is no loop closure and no estimate of uncertainty, and a wrong pose is never repaired later."""
import numpy as np

from .floorplan import CELL
from .robot import move, wrap

HIT, MISS, LIMIT = 0.85, -0.4, 4.0
NUDGE = 0.5 * CELL  # a beam ends on the face of an obstacle; the field peaks at the middle of its cell, half a cell further


def ends(pose, angles, ranges):
    a = pose[2] + angles
    return pose[0] + ranges * np.cos(a), pose[1] + ranges * np.sin(a)


class Map:
    def __init__(self, shape): self.odds = np.zeros(shape)

    @property
    def occupied(self): return self.odds > 0

    def _mask(self, x, y):
        mask, (h, w) = np.zeros(self.odds.shape, bool), self.odds.shape
        i, j = np.floor(x / CELL).astype(int), np.floor(y / CELL).astype(int)
        ok = (i >= 0) & (j >= 0) & (i < w) & (j < h)
        mask[j[ok], i[ok]] = True
        return mask

    def add(self, pose, angles, ranges):
        """Cells with a beam end become more likely blocked, cells that a beam only crossed less so."""
        good = np.isfinite(ranges)
        angles, ranges = angles[good], ranges[good]
        if not len(ranges): return
        hit = self._mask(*ends(pose, angles, ranges + NUDGE))
        t = np.arange(0, ranges.max(), CELL / 3)[:, None]
        b, k = np.nonzero((t < ranges).T)
        crossed = self._mask(*ends(pose, angles[b], t[k, 0]))
        self.odds[hit] += HIT
        self.odds[crossed & ~hit] += MISS
        np.clip(self.odds, -LIMIT, LIMIT, out=self.odds)

    def match(self, guess, angles, ranges):
        """Search around the guess for the pose whose beam ends best fall on blocked cells."""
        good = np.isfinite(ranges)
        if good.sum() < 10: return guess
        angles, ranges = angles[good], ranges[good] + NUDGE
        field = np.pad(self.occupied.astype(float), 2)
        for axis in (0, 1): field = 0.25 * np.roll(field, 1, axis) + 0.5 * field + 0.25 * np.roll(field, -1, axis)
        h, w = field.shape
        best, n = np.array(guess, float), np.arange(-3, 4)
        for shift, turn in ((0.05, 0.02), (0.017, 0.007), (0.006, 0.0025)):
            dx, dy = (v.ravel() for v in np.meshgrid(n * shift, n * shift))
            top = (-np.inf, best)
            for da in n * turn:
                x, y = ends((*best[:2], best[2] + da), angles, ranges)
                u = np.clip((x + dx[:, None]) / CELL + 1.5, 0, w - 1.001)
                v = np.clip((y + dy[:, None]) / CELL + 1.5, 0, h - 1.001)
                i, j = u.astype(int), v.astype(int)
                u, v, at = u - i, v - j, j * w + i
                f = field.ravel()
                value = (1 - v) * ((1 - u) * f[at] + u * f[at + 1]) + v * ((1 - u) * f[at + w] + u * f[at + w + 1])
                score = value.mean(1) - 0.02 * (np.hypot(dx, dy) / CELL + abs(da))  # a slight pull towards the guess
                k = int(np.argmax(score))
                if score[k] > top[0]: top = (score[k], np.array([best[0] + dx[k], best[1] + dy[k], best[2] + da]))
            best = top[1]
        best[2] = wrap(best[2])
        return best


def reframe(grid, poses, turn, shift):
    """The same plan and poses in a frame turned by `turn` and moved by `shift` metres.

    A robot does not know how the walls lie, so its map cells should not line up with the cells of the plan."""
    c, s = np.cos(turn), np.sin(turn)
    size = grid.shape[0]
    side = int(np.ceil(size * (abs(c) + abs(s)))) + 4
    back, mid, new_mid = np.array([[c, s], [-s, c]]), size * CELL / 2, side * CELL / 2 + np.asarray(shift)
    centres = (np.stack(np.meshgrid(np.arange(side), np.arange(side)), -1) + 0.5) * CELL
    i, j = np.floor(((centres - new_mid) @ back.T + mid) / CELL).astype(int).transpose(2, 0, 1)
    ok = (i >= 0) & (j >= 0) & (i < size) & (j < size)
    out = np.zeros((side, side), bool)
    out[ok] = grid[j[ok], i[ok]]
    return out, np.column_stack([(poses[:, :2] - mid) @ back + new_mid, wrap(poses[:, 2] + turn)])


def build(drive, shape, poses="match"):
    """Map a drive with poses from "true", "odometry" or "match". The start pose is given. Returns (Map, poses)."""
    m, pose, out = Map(shape), drive.true[0], []
    for k, (true, steps, ranges) in enumerate(zip(drive.true, drive.steps, drive.scans)):
        for left, right in steps: pose = move(pose, left, right)
        if poses == "true": pose = true
        elif poses == "match" and k: pose = m.match(pose, drive.angles, ranges)
        m.add(pose, drive.angles, ranges)
        out.append(pose)
    return m, np.array(out)


def position_error(poses, true):
    """(root mean square, last) distance from the true position, in metres."""
    d = np.hypot(*(poses - true)[:, :2].T)
    return float(np.sqrt((d ** 2).mean())), float(d[-1])


def iou(m, truth, seen):
    """Overlap of mapped and true obstacles. `seen` marks the cells that exact beams from the true poses reached;
    obstacle cells outside it, such as the inside of a block, count neither way."""
    mapped, real = m.occupied & ~(truth & ~seen), truth & seen
    return float((mapped & real).sum() / (mapped | real).sum())
