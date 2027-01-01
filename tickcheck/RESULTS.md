# Measured results

Apple M5 Max, Darwin 25.6.0, Python 3.12.14, C++ built with -O3 by CMake's Release type. Made by `uv run python bench/bench.py`.

## Accuracy

Ten generated files of 50,000 rows, 2% of rows faulty, seeds 100 to 109. The faults are planted by rule, so this shows the rules work as written; it does not say how common such faults are in real data.

| Fault | Planted | Found | Missed | False alarms |
|---|---|---|---|---|
| bad_value | 1,539 | 1,539 | 0 | 0 |
| duplicate | 1,531 | 1,531 | 0 | 0 |
| gap | 2,965 | 2,965 | 0 | 0 |
| late | 1,463 | 1,463 | 0 | 0 |
| malformed | 1,523 | 1,523 | 0 | 0 |
| time_reversal | 1,531 | 1,531 | 0 | 0 |

## Speed and memory

| Rows | File | Median time | Rows a second | Peak memory |
|---|---|---|---|---|
| 100,000 | 4 MB | 14 ms | 7.4 million | 2.4 MB |
| 1,000,000 | 43 MB | 106 ms | 9.5 million | 2.4 MB |
| 5,000,000 | 220 MB | 513 ms | 9.7 million | 2.4 MB |

On the same million rows the plain Python version takes 1.65 s with the file already in memory, against 107 ms for the C++ program including reading the file: 15 times as long.

## What faulty rows would have done

100,000 rows with 1% faulty, 1,328 one-minute bars, computed before and after cleaning.

| | Before cleaning | After cleaning |
|---|---|---|
| Bars with a negative closing price | 0 | 0 |
| Largest 10-minute volatility of returns | 0.0031 | 0.0031 |
| Median 10-minute volatility of returns | 0.000719 | 0.000719 |

38% of bars had a different volume after cleaning.
