# Measured results

Apple M5 Max, Darwin 25.6.0, Python 3.12.14, PyTorch 2.16.0, C++ built with CMake's Release type. Made by `uv run python bench/bench.py` in 210 s with at most 6 worker threads. The load average at the end was 14 on 18 cores; times move with other work on the machine, counts do not.

Maps are 64 by 64 cells of 15 cm. Obstacles are grown by 1.5 cells. All data is generated from seeds.

## Learned planning

The network has 488,001 parameters. It saw 24,000 queries on 4,000 maps for 14 epochs; making the data took 25 s and training 146 s on the mps device. Validation used 400 queries on 200 maps and the test 300 queries on 300 maps, one each. The seeds are disjoint, and 0 maps appear in two sets. Loss fell from 0.616 to 0.017 in training and from 0.455 to 0.020 in validation.

### Choosing the weights, on validation maps

Weighted A* multiplies the distance estimate by 1 + w everywhere. Guided A* multiplies it by 1 + w (1 - heat), so cells the network likes look nearer. The rule, fixed in the script, is the fewest expansions with a mean length at most 1.01 times the best.

| Planner | w | Expansions, share of A* | Mean length ratio | Worst length ratio |
|---|---|---|---|---|
| weighted A* | 0.25 | 81% | 1.007 | 1.098 |
| weighted A* | 0.5 | 77% | 1.018 | 1.119 |
| weighted A* | 1.0 | 67% | 1.032 | 1.402 |
| weighted A* | 2.0 | 67% | 1.050 | 1.642 |
| weighted A* | 4.0 | 75% | 1.069 | 1.813 |
| guided A* | 0.25 | 59% | 1.002 | 1.034 |
| guided A* | 0.5 | 42% | 1.005 | 1.119 |
| guided A* | 1.0 | 28% | 1.006 | 1.140 |
| guided A* | 2.0 | 22% | 1.008 | 1.107 |
| guided A* | 4.0 | 21% | 1.009 | 1.303 |

Chosen: weighted w = 0.25, guided w = 4.0.

### Unseen test maps

300 maps, one query each, start and goal at least 20 cells apart and joined by a route. Lengths are relative to the shortest path and cover only the queries that succeeded. Times are medians over the queries on one thread, without the obstacle inflation that the C++ search needs. "With network" adds one network run on the CPU, 2.75 ms. A blind walk may cut a corner that A* must go around, and a collision is a step into a grown obstacle. Following the heat is plain Python, so its search time is not comparable with the C++ planners.

| Planner | Reached the goal | Collisions | Mean length ratio | Worst | Mean expansions | Search time | With network |
|---|---|---|---|---|---|---|---|
| A* | 300 of 300 | 0 | 1.000 | 1.000 | 408 | 0.048 ms | 0.048 ms |
| Dijkstra | 300 of 300 | 0 | 1.000 | 1.000 | 1424 | 0.111 ms | 0.111 ms |
| weighted A* | 300 of 300 | 0 | 1.008 | 1.083 | 336 | 0.027 ms | 0.027 ms |
| guided A* | 300 of 300 | 0 | 1.010 | 1.135 | 78 | 0.009 ms | 2.760 ms |
| heat alone, blind | 278 of 300 | 19 | 1.029 | 1.708 | none | 0.063 ms | 2.817 ms |
| heat alone, avoiding blocked cells | 287 of 300 | 0 | 1.052 | 5.544 | none | 0.118 ms | 2.877 ms |

Of the 278 blind walks that arrived, 98 cut at least one corner that A* may not cut.

Guided A* expanded 19% of the cells plain A* did. Its search saved 39 microseconds a query at the median, and the network cost 2748. Counting both, guided A* was 58 times as slow as plain A*.

### No route

On 100 plans cut in two, with the start and goal in different parts, A* found a route on 0. Following the heat blindly ended in a collision on 91, got stuck on 9 and reached the goal on 0: the network has no way to say that there is no route.

## Worker pool

6,000 A* queries in one batch, including inflation. Median of 5 runs.

| Threads | Time | Queries a second | Speed-up |
|---|---|---|---|
| 1 | 446 ms | 13,464 | 1.0 |
| 2 | 225 ms | 26,611 | 2.0 |
| 4 | 125 ms | 48,136 | 3.6 |
| 6 | 80 ms | 75,457 | 5.6 |

## Mapping and localization

12 plans, one drive of 27 to 89 m in each (272 to 847 scans), at three noise levels. The start pose is given. The map frame is turned and moved by a random amount, so that map cells do not line up with the walls. Values are medians over the drives, with the worst drive in brackets. "True poses" shows the best overlap this map can reach.

| Noise | Wheel scale error | Wheel error over 1 m | Lidar error | Lost beams |
|---|---|---|---|---|
| low | 0.5% | 1 cm | 1 cm | 2% |
| medium | 2.0% | 3 cm | 3 cm | 20% |
| high | 4.0% | 6 cm | 10 cm | 50% |

| Noise | Poses from | Position error, RMS | Position error, end | Map overlap (IoU) |
|---|---|---|---|---|
| low | true poses | 0 | 0 | 0.74 (0.71) |
| low | wheel odometry | 1.36 m (3.99) | 2.79 m (7.53) | 0.09 (0.05) |
| low | scan matching | 0.08 m (0.21) | 0.05 m (0.40) | 0.53 (0.22) |
| medium | true poses | 0 | 0 | 0.66 (0.64) |
| medium | wheel odometry | 4.74 m (10.11) | 5.92 m (16.10) | 0.08 (0.06) |
| medium | scan matching | 0.07 m (0.17) | 0.06 m (0.30) | 0.51 (0.26) |
| high | true poses | 0 | 0 | 0.49 (0.46) |
| high | wheel odometry | 5.47 m (10.05) | 6.18 m (15.11) | 0.08 (0.05) |
| high | scan matching | 0.28 m (1.17) | 0.25 m (3.66) | 0.23 (0.10) |

Drives where scan matching was off by more than 1 m RMS: low 0 of 12, medium 0 of 12, high 1 of 12.

The same drives at low noise with map cells that line up exactly with the walls, which a real robot would not have:

| Noise | Poses from | Position error, RMS | Position error, end | Map overlap (IoU) |
|---|---|---|---|---|
| low | true poses | 0 | 0 | 0.92 (0.91) |
| low | wheel odometry | 1.36 m (3.99) | 2.79 m (7.53) | 0.11 (0.07) |
| low | scan matching | 0.01 m (0.01) | 0.01 m (0.01) | 0.92 (0.88) |
