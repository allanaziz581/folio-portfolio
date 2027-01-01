"""A small convolutional network that predicts where the A* path runs, and the two ways it is used."""
import numpy as np
import torch
from torch import nn

from .floorplan import RADIUS, generate, pick_queries
from .planner import STEPS, Query, can_step, inflate, solve


def block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(), nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU())


class PathNet(nn.Module):
    """A U-Net with three inputs: blocked cells, a bump at the start, a bump at the goal. Sides must divide by 8."""
    def __init__(self, widths=(16, 32, 64, 128)):
        super().__init__()
        self.down = nn.ModuleList(block(a, b) for a, b in zip((3, *widths), widths))
        self.up = nn.ModuleList(block(a + b, a) for a, b in zip(widths, widths[1:]))
        self.out = nn.Conv2d(widths[0], 1, 1)

    def forward(self, x):
        kept = []
        for i, layer in enumerate(self.down):
            x = layer(nn.functional.max_pool2d(x, 2) if i else x)
            kept.append(x)
        for i in reversed(range(len(self.up))):
            x = self.up[i](torch.cat([kept[i], nn.functional.interpolate(x, scale_factor=2, mode="nearest")], 1))
        return self.out(x)[:, 0]


def inputs(blocked, starts, goals):
    """Tensors on one device: blocked [n, h, w], starts and goals [n, 2] as (x, y)."""
    _, h, w = blocked.shape
    ys, xs = torch.meshgrid(torch.arange(h, device=blocked.device), torch.arange(w, device=blocked.device), indexing="ij")
    bump = lambda p: torch.exp(-((xs - p[:, 0, None, None]) ** 2 + (ys - p[:, 1, None, None]) ** 2) / 8.0)
    return torch.stack([blocked.float(), bump(starts), bump(goals)], 1)


def one_map(args):
    seed, per_map = args
    plan = generate(seed)
    return plan.grid, pick_queries(plan, np.random.default_rng([seed, 2]), per_map)


def dataset(seeds, per_map, pool, threads=1):
    """Queries on generated maps with their A* answers."""
    queries = [Query(g, s, t, RADIUS) for g, pairs in pool.map(one_map, [(s, per_map) for s in seeds], chunksize=8) for s, t in pairs]
    return queries, solve(queries, threads)[0]


def tensors(queries, answers):
    blocked = np.stack([inflate(q.grid, q.inflation) for q in queries])
    target = np.zeros(blocked.shape, np.float32)
    for t, a in zip(target, answers): t[a.path[:, 1], a.path[:, 0]] = 1
    return torch.from_numpy(blocked), torch.tensor([q.start for q in queries]), torch.tensor([q.goal for q in queries]), torch.from_numpy(target)


def loss_of(net, batch):
    b, s, g, target = batch
    weight = 1 + 4 * target  # path cells are rare
    return nn.functional.binary_cross_entropy_with_logits(net(inputs(b, s, g)), target, weight)


def turned(batch, k, flip):
    """The same maps turned by k quarter turns and perhaps mirrored, so that one map teaches eight."""
    b, s, g, t = batch
    n = b.shape[-1] - 1
    for _ in range(k):  # a quarter turn sends (x, y) to (y, n - x)
        b, t = torch.rot90(b, 1, (1, 2)), torch.rot90(t, 1, (1, 2))
        s, g = (torch.stack([p[:, 1], n - p[:, 0]], 1) for p in (s, g))
    if flip:
        b, t = b.flip(2), t.flip(2)
        s, g = (torch.stack([n - p[:, 0], p[:, 1]], 1) for p in (s, g))
    return b, s, g, t


def train(data, check, epochs, device, seed=0, batch=64, rate=3e-3, log=print):
    """Returns (network, [(training loss, validation loss)]). Keeps the epoch with the lowest validation loss."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = PathNet().to(device)
    data, check = [t.to(device) for t in data], [t.to(device) for t in check]
    steps = len(data[0]) // batch
    opt = torch.optim.AdamW(net.parameters(), lr=rate)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, rate, total_steps=epochs * steps)
    history, best = [], (float("inf"), None)
    for epoch in range(epochs):
        net.train()
        order, total = torch.from_numpy(rng.permutation(len(data[0]))).to(device), 0.0
        for i in range(steps):
            at = order[i * batch:(i + 1) * batch]
            loss = loss_of(net, turned([t[at] for t in data], int(rng.integers(4)), rng.random() < 0.5))
            opt.zero_grad()
            loss.backward()
            opt.step()
            plan.step()
            total += loss.detach()
        net.eval()
        with torch.no_grad(): val = float(np.mean([loss_of(net, [t[i:i + 256] for t in check]).item() for i in range(0, len(check[0]), 256)]))
        history.append((float(total) / steps, val))
        log(f"epoch {epoch + 1}/{epochs}: training loss {history[-1][0]:.4f}, validation loss {val:.4f}")
        if val < best[0]: best = (val, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
    net = net.cpu()
    net.load_state_dict(best[1])
    return net.eval(), history


@torch.no_grad()
def heatmap(net, query):
    """The prediction for one query, from 0 to 1, including the inflation it needs."""
    b = torch.from_numpy(inflate(query.grid, query.inflation))[None]
    return torch.sigmoid(net(inputs(b, torch.tensor([query.start]), torch.tensor([query.goal]))))[0].clamp(0, 1).numpy()


def follow(heat, blocked, start, goal, look=True):
    """Walk to the hottest neighbour not yet visited until the goal, a dead end or, without looking, a collision.
    With look=True only the steps A* may take are allowed. Without it the walk may also cut a corner, and a collision
    is a step into a blocked cell or off the map. Returns (outcome, path)."""
    h, w = heat.shape
    (x, y), path, seen = start, [start], {start}
    while (x, y) != goal:
        best = None
        for dx, dy in STEPS:
            n = (x + dx, y + dy)
            if not (0 <= n[0] < w and 0 <= n[1] < h) or n in seen or (look and not can_step(blocked, x, y, dx, dy)): continue
            value = np.inf if n == goal else heat[n[1], n[0]]
            if best is None or value > best[0]: best = (value, n)
        if best is None: return "stuck", path
        if blocked[best[1][1], best[1][0]]: return "collision", path + [best[1]]
        x, y = best[1]
        seen.add((x, y))
        path.append((x, y))
    return "reached", path


def length(path): return float(np.hypot(*np.diff(np.asarray(path, float), axis=0).T).sum())
