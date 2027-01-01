"""Train the network, compare the planners, measure mapping, and write RESULTS.md and the figures."""
import collections, dataclasses, multiprocessing, os, pathlib, platform, statistics as st, subprocess, sys, time

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams.update({"axes.titlesize": 10, "figure.constrained_layout.h_pad": 0.1})
import matplotlib.pyplot as plt
import numpy as np
import torch

from gridnav import floorplan, learn, mapping, planner, robot
from gridnav.floorplan import CELL, RADIUS
from gridnav.planner import Query, solve

ROOT = pathlib.Path(__file__).resolve().parent.parent
WORKERS = min(6, os.cpu_count())
TRAIN, VALID, TEST, CUT, DRIVES = range(0, 4000), range(1_000_000, 1_000_200), range(2_000_000, 2_000_300), range(3_000_000, 3_000_100), range(4_000_000, 4_000_012)
PER_MAP, EPOCHS = 6, 14
WEIGHTS = (0.25, 0.5, 1.0, 2.0, 4.0)
REPEATS = 7  # each latency is the median of this many runs
NOISE = {
    "low": robot.Noise(wheel_scale=0.005, wheel_random=0.01, lidar=0.01, dropout=0.02),
    "medium": robot.Noise(wheel_scale=0.02, wheel_random=0.03, lidar=0.03, dropout=0.2),
    "high": robot.Noise(wheel_scale=0.04, wheel_random=0.06, lidar=0.10, dropout=0.5),
}


def table(head, rows): return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def variant(queries, heats=None, **kw): return [dataclasses.replace(q, heat=None if heats is None else h, **kw) for q, h in zip(queries, heats or queries)]


def compare(answers, base):
    """Share of the A* expansions, and mean and largest length ratio."""
    ratio = [a.cost / b.cost for a, b in zip(answers, base)]
    return sum(a.expanded for a in answers) / sum(b.expanded for b in base), st.mean(ratio), max(ratio)


def split_query(seed):
    """A plan in two parts, with the start in one and the goal in the other."""
    plan = floorplan.generate(seed, connected=False)
    label, rng = floorplan.regions(planner.inflate(plan.grid, RADIUS)), np.random.default_rng([seed, 2])
    ends = [tuple(rng.choice(np.argwhere(label == k)[:, ::-1]).tolist()) for k in (1, 2)]
    return Query(plan.grid, *ends, RADIUS)


def drive_once(args):
    """One simulated drive, mapped three ways. Returns (noise name, aligned, rows, pictures)."""
    seed, name, aligned = args
    plan = floorplan.generate(seed)
    d = robot.drive(plan, seed, NOISE[name])
    rng = np.random.default_rng([seed, 3])
    truth, true = (plan.grid, d.true) if aligned else mapping.reframe(plan.grid, d.true, rng.uniform(0, np.pi / 2), rng.uniform(-CELL / 2, CELL / 2, 2))
    exact = mapping.Map(truth.shape)
    for here, there in zip(d.true, true): exact.add(there, d.angles, robot.raycast(plan.grid, here, d.angles))
    seen, d = exact.odds != 0, dataclasses.replace(d, true=true)
    rows, maps = {}, {}
    for way in ("true", "odometry", "match"):
        m, poses = mapping.build(d, truth.shape, way)
        rows[way] = (*mapping.position_error(poses, true), mapping.iou(m, truth, seen))
        maps[way] = (m.odds, poses)
    metres = float(np.hypot(*np.diff(true[:, :2], axis=0).T).sum())
    return name, aligned, rows, metres, len(true), (truth, true, maps) if (seed, name, aligned) == (DRIVES[0], "medium", False) else None


def mapping_section(pool, out):
    jobs = [(s, n, False) for n in NOISE for s in DRIVES] + [(s, "low", True) for s in DRIVES]
    runs = pool.map(drive_once, jobs, chunksize=1)
    picture = next(r[-1] for r in runs if r[-1])
    first = [r for r in runs if r[0] == "low" and not r[1]]
    out.append(f"\n## Mapping and localization\n\n{len(DRIVES)} plans, one drive of {min(r[3] for r in first):.0f} to {max(r[3] for r in first):.0f} m in each ({min(r[4] for r in first)} to {max(r[4] for r in first)} scans), at three noise levels. The start pose is given. The map frame is turned and moved by a random amount, so that map cells do not line up with the walls. Values are medians over the drives, with the worst drive in brackets. \"True poses\" shows the best overlap this map can reach.\n")
    out.append(table(["Noise", "Wheel scale error", "Wheel error over 1 m", "Lidar error", "Lost beams"], [[n, f"{x.wheel_scale:.1%}", f"{x.wheel_random * 100:.0f} cm", f"{x.lidar * 100:.0f} cm", f"{x.dropout:.0%}"] for n, x in NOISE.items()]) + "\n")
    label = {"true": "true poses", "odometry": "wheel odometry", "match": "scan matching"}

    def rows(name, aligned):
        for way in label:
            e, last, overlap = zip(*(r[2][way] for r in runs if r[:2] == (name, aligned)))
            yield [name, label[way], *(("0", "0") if way == "true" else (f"{st.median(v):.2f} m ({max(v):.2f})" for v in (e, last))), f"{st.median(overlap):.2f} ({min(overlap):.2f})"]
    head = ["Noise", "Poses from", "Position error, RMS", "Position error, end", "Map overlap (IoU)"]
    out.append(table(head, [r for n in NOISE for r in rows(n, False)]))
    lost = {n: sum(r[2]["match"][0] > 1 for r in runs if r[:2] == (n, False)) for n in NOISE}
    out.append("\nDrives where scan matching was off by more than 1 m RMS: " + ", ".join(f"{n} {k} of {len(DRIVES)}" for n, k in lost.items()) + ".")
    out.append("\nThe same drives at low noise with map cells that line up exactly with the walls, which a real robot would not have:\n\n" + table(head, rows("low", True)))

    truth, true, maps = picture
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2), layout="constrained")
    axes[0].imshow(truth, cmap="Greys", origin="lower")
    axes[0].plot(*true[:, :2].T / CELL - 0.5, color="tab:blue", lw=0.8)
    axes[0].set_title("True plan and path")
    for ax, way, title in zip(axes[1:], ("odometry", "match"), ("Map from wheel odometry", "Map from scan matching")):
        odds, poses = maps[way]
        ax.imshow(odds, cmap="Greys", vmin=-4, vmax=4, origin="lower")
        ax.plot(*poses[:, :2].T / CELL - 0.5, color="tab:orange", lw=0.8)
        ax.set(title=title, xlim=axes[0].get_xlim(), ylim=axes[0].get_ylim())
    for ax in axes: ax.set_xticks([]), ax.set_yticks([])
    fig.savefig(ROOT / "figures/mapping.png", dpi=90)


def planning_figure(tests, heats, base, walks):
    """The first test map on which following the heat alone fails, or the first map if it never does."""
    i = next((i for i, (outcome, _) in enumerate(walks) if outcome != "reached"), 0)
    q = tests[i]
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.3), layout="constrained")
    for ax, title in zip(axes, ("A* path", "Predicted heat", f"Following the heat: {walks[i][0]}")):
        ax.imshow(q.grid, cmap="Greys", origin="lower")
        ax.plot(*q.start, "o", color="tab:green", ms=5), ax.plot(*q.goal, "s", color="tab:red", ms=5)
        ax.set_title(title), ax.set_xticks([]), ax.set_yticks([])
    axes[0].plot(*base[i].path.T, color="tab:blue", lw=1.5)
    axes[1].imshow(np.ma.masked_less(heats[i], 0.05), cmap="viridis", vmin=0, vmax=1, origin="lower")
    axes[2].plot(*np.array(walks[i][1]).T, color="tab:orange", lw=1.5)
    fig.savefig(ROOT / "figures/planning.png", dpi=90)


def planning_section(pool, out):
    t = time.perf_counter()
    train, valid, tests = (learn.dataset(s, n, pool, WORKERS) for s, n in ((TRAIN, PER_MAP), (VALID, 2), (TEST, 1)))
    prints = [{q.grid.tobytes() for q in part[0]} for part in (train, valid, tests)]
    shared = len(prints[0] & prints[1]) + len(prints[0] & prints[2]) + len(prints[1] & prints[2])
    made = time.perf_counter() - t
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    t = time.perf_counter()
    net, history = learn.train(learn.tensors(*train), learn.tensors(*valid), EPOCHS, device, log=lambda s: print(s, flush=True))
    trained = time.perf_counter() - t
    size = sum(p.numel() for p in net.parameters())
    out.append(f"\n## Learned planning\n\nThe network has {size:,} parameters. It saw {len(train[0]):,} queries on {len(TRAIN):,} maps for {EPOCHS} epochs; making the data took {made:.0f} s and training {trained:.0f} s on the {device} device. Validation used {len(valid[0])} queries on {len(VALID)} maps and the test {len(tests[0])} queries on {len(TEST)} maps, one each. The seeds are disjoint, and {shared} maps appear in two sets. Loss fell from {history[0][0]:.3f} to {history[-1][0]:.3f} in training and from {history[0][1]:.3f} to {min(v for _, v in history):.3f} in validation.\n")

    # The weights are chosen on validation maps only.
    torch.set_num_threads(1)
    queries, base = valid
    heats = [learn.heatmap(net, q) for q in queries]
    rows, chosen = [], {}
    for way in ("weighted", "guided"):
        for w in WEIGHTS:
            share, mean, worst = compare(solve(variant(queries, scale=1 + w) if way == "weighted" else variant(queries, heats, guide_weight=w), WORKERS)[0], base)
            rows.append([f"{way} A*", w, f"{share:.0%}", f"{mean:.3f}", f"{worst:.3f}"])
            if mean <= 1.01 and share < chosen.get(way, (9, 0))[0]: chosen[way] = (share, w)
    pick = {way: w for way, (_, w) in chosen.items()}
    out.append("### Choosing the weights, on validation maps\n\nWeighted A* multiplies the distance estimate by 1 + w everywhere. Guided A* multiplies it by 1 + w (1 - heat), so cells the network likes look nearer. The rule, fixed in the script, is the fewest expansions with a mean length at most 1.01 times the best.\n\n" + table(["Planner", "w", "Expansions, share of A*", "Mean length ratio", "Worst length ratio"], rows))
    out.append("\nChosen: " + ", ".join(f"{way} w = {w}" for way, w in pick.items()) + ".\n")

    queries, base = tests
    heats, net_ms = [], []
    for q in queries:
        times = []
        for _ in range(REPEATS):
            t = time.perf_counter()
            h = learn.heatmap(net, q)
            times.append((time.perf_counter() - t) * 1e3)
        heats.append(h), net_ms.append(st.median(times))
    sets = {"A*": variant(queries), "Dijkstra": variant(queries, scale=0.0)}
    if "weighted" in pick: sets["weighted A*"] = variant(queries, scale=1 + pick["weighted"])
    if "guided" in pick: sets["guided A*"] = variant(queries, heats, guide_weight=pick["guided"])
    rows, answers, clock = [], {}, {}
    for name, qs in sets.items():
        runs = [solve(qs, 1)[0] for _ in range(REPEATS)]
        answers[name], clock[name] = runs[0], [st.median(a.ns for a in same) / 1e6 for same in zip(*runs)]
        share, mean, worst = compare(runs[0], base)
        total = [c + (n if name == "guided A*" else 0) for c, n in zip(clock[name], net_ms)]
        rows.append([name, f"{sum(a.found for a in runs[0])} of {len(qs)}", 0, f"{mean:.3f}", f"{worst:.3f}", f"{st.mean(a.expanded for a in runs[0]):.0f}", f"{st.median(clock[name]):.3f} ms", f"{st.median(total):.3f} ms"])
    blocked = [planner.inflate(q.grid, RADIUS) for q in queries]
    for look, name in ((False, "heat alone, blind"), (True, "heat alone, avoiding blocked cells")):
        walks, times = [], []
        for h, b, q in zip(heats, blocked, queries):
            t = time.perf_counter()
            walks.append(learn.follow(h, b, q.start, q.goal, look))
            times.append((time.perf_counter() - t) * 1e3)
        if not look:
            blind = walks
            cut = sum(k == "reached" and not all(planner.can_step(b, x, y, u - x, v - y) for (x, y), (u, v) in zip(p, p[1:])) for (k, p), b in zip(walks, blocked))
            arrived = sum(k == "reached" for k, _ in walks)
        ends = collections.Counter(k for k, _ in walks)
        ratio = [learn.length(p) / a.cost for (k, p), a in zip(walks, base) if k == "reached"] or [float("nan")]
        rows.append([name, f"{ends['reached']} of {len(queries)}", ends["collision"], f"{st.mean(ratio):.3f}", f"{max(ratio):.3f}", "none", f"{st.median(times):.3f} ms", f"{st.median(a + b for a, b in zip(times, net_ms)):.3f} ms"])
    out.append(f"### Unseen test maps\n\n{len(queries)} maps, one query each, start and goal at least 20 cells apart and joined by a route. Lengths are relative to the shortest path and cover only the queries that succeeded. Times are medians over the queries on one thread, without the obstacle inflation that the C++ search needs. \"With network\" adds one network run on the CPU, {st.median(net_ms):.2f} ms. A blind walk may cut a corner that A* must go around, and a collision is a step into a grown obstacle. Following the heat is plain Python, so its search time is not comparable with the C++ planners.\n")
    out.append(table(["Planner", "Reached the goal", "Collisions", "Mean length ratio", "Worst", "Mean expansions", "Search time", "With network"], rows))
    out.append(f"\nOf the {arrived} blind walks that arrived, {cut} cut at least one corner that A* may not cut.")
    if "guided" in pick:
        a, g = st.median(clock["A*"]), st.median(clock["guided A*"])
        out.append(f"\nGuided A* expanded {sum(x.expanded for x in answers['guided A*']) / sum(x.expanded for x in base):.0%} of the cells plain A* did. Its search saved {(a - g) * 1000:.0f} microseconds a query at the median, and the network cost {st.median(net_ms) * 1000:.0f}. Counting both, guided A* was {(g + st.median(net_ms)) / a:.0f} times as slow as plain A*.")

    apart = pool.map(split_query, CUT)
    found = sum(a.found for a in solve(apart, WORKERS)[0])
    ends = collections.Counter(learn.follow(learn.heatmap(net, q), planner.inflate(q.grid, RADIUS), q.start, q.goal, False)[0] for q in apart)
    out.append(f"\n### No route\n\nOn {len(apart)} plans cut in two, with the start and goal in different parts, A* found a route on {found}. Following the heat blindly ended in a collision on {ends['collision']}, got stuck on {ends['stuck']} and reached the goal on {ends['reached']}: the network has no way to say that there is no route.")

    batch = variant(train[0][:6000])
    rows, one = [], None
    for threads in (1, 2, 4, 6):
        ms = st.median(solve(batch, threads)[1] / 1e6 for _ in range(5))
        one = one or ms
        rows.append([threads, f"{ms:.0f} ms", f"{len(batch) / ms * 1000:,.0f}", f"{one / ms:.1f}"])
    out.append(f"\n## Worker pool\n\n{len(batch):,} A* queries in one batch, including inflation. Median of 5 runs.\n\n" + table(["Threads", "Time", "Queries a second", "Speed-up"], rows))
    planning_figure(queries, heats, base, blind)


def main():
    begin = time.perf_counter()
    (ROOT / "figures").mkdir(exist_ok=True)
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip() if sys.platform == "darwin" else platform.processor() or platform.machine()
    out = ["", f"\nMaps are {floorplan.SIZE} by {floorplan.SIZE} cells of {CELL * 100:.0f} cm. Obstacles are grown by {RADIUS} cells. All data is generated from seeds."]
    torch.set_num_threads(WORKERS)
    with multiprocessing.get_context("spawn").Pool(WORKERS, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        planning_section(pool, out)
        mapping_section(pool, out)
    load = os.getloadavg()[0]
    out[0] = f"# Measured results\n\n{chip}, {platform.system()} {platform.release()}, Python {platform.python_version()}, PyTorch {torch.__version__}, C++ built with CMake's Release type. Made by `uv run python bench/bench.py` in {time.perf_counter() - begin:.0f} s with at most {WORKERS} worker threads. The load average at the end was {load:.0f} on {os.cpu_count()} cores; times move with other work on the machine, counts do not."
    (ROOT / "RESULTS.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
