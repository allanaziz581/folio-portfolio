# gridnav

Compares classical and learned route planning for a small robot on generated floor plans.

A Python package makes floor plans from a seed, drives a simulated two-wheeled robot through them, and maps them with a lidar. A C++17 program plans routes with A*. A small PyTorch network learns to predict where the A* route runs, and is then tested alone and as a guide for A*.

![A* path, predicted heat, and a failed attempt to follow the heat alone](figures/planning.png)

## Run it

Needs a C++17 compiler and [uv](https://docs.astral.sh/uv/); CMake is installed with the Python tools.

```
uv sync
uv run cmake -B build -S . -G Ninja && uv run cmake --build build
uv run pytest
uv run python bench/bench.py    # trains, measures, writes RESULTS.md and figures/
```

The tests also run against sanitizer builds when these exist:

```
uv run cmake -B build-tsan -S . -G Ninja -DSANITIZE=thread && uv run cmake --build build-tsan
uv run cmake -B build-asan -S . -G Ninja -DSANITIZE=address,undefined && uv run cmake --build build-asan
```

## How it works

- **Floor plans with a known answer.** Doors follow a spanning tree of the rooms, so every room can be reached. Leaving out one door of the tree, and every other door between the two halves, gives a plan with no route. Clutter that would block a room is not placed.
- **A* checked against Dijkstra.** Costs must equal those of a separate Python Dijkstra on 640 queries. Path costs are kept as whole numbers of straight and diagonal steps, so equal costs compare equal.
- **A bounded worker pool.** A fixed number of threads takes queries from a queue of fixed length. Each job writes only to its own slot, so 1 thread and 6 threads give the same answers.
- **Guidance with a limit.** The heat only changes the distance estimate, and cells may be reopened. A wrong prediction can cost time, but the path stays legal and at most 1 + w times the shortest. A test checks this with random heat.
- **Mapping.** The robot builds an occupancy grid in log-odds and finds its pose by matching each scan to the map so far.

## Results

Measured on an Apple M5 Max; full tables are in [RESULTS.md](RESULTS.md).

- **Guided A* searched less but was slower.** On 300 unseen maps it expanded 19% of the cells that plain A* did, with paths 1.0% longer on average. But the network takes 2.75 ms and the whole A* search 0.048 ms, so at this map size plain A* is the better choice.
- **The network alone is not safe.** Following its heat without looking at the map reached the goal on 278 of 300 maps and hit a grown obstacle on 19. Of those 278 walks, 98 also cut a corner that A* may not cut. With blocked cells ruled out it reached 287. A* reached all 300.
- **Scan matching beat wheel odometry.** At medium noise the median position error was 0.07 m against 4.74 m. At high noise 1 of 12 drives was lost by more than 1 m.

![True plan, map from wheel odometry, map from scan matching](figures/mapping.png)

## Limits

- This is not full SLAM. The start pose is given, there is no loop closure and no estimate of uncertainty, and a wrong pose is never repaired later.
- The robot steers by its true pose, and the planners are tested on the true map, not on the one it built.
- All maps come from one generator. The network was not tested on other kinds of buildings or other map sizes.
- The wheels have no gyroscope to help them, which makes plain odometry look worse than on many real robots.
- Nothing has run on a real robot.
