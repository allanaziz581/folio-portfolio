# tickcheck

Finds faults in tick data before anyone draws a conclusion from it.

A C++17 program reads a file of trades once and reports every row that is malformed, duplicated, late, out of time order, missing its predecessor, or has an impossible price or size. A small Python package brings two vendor formats to one schema, cleans the data, and builds one-minute features in both pandas and polars.

```
symbol,seq,ts_ns,price,size
AAPL,1,1767623400000000000,214.2500,100
AAPL,2,1767623400105000000,214.2600,50
AAPL,4,1767623400099000000,214.2400,75     <- gap (3 is missing) and time_reversal
AAPL,4,1767623400099000000,214.2400,75     <- duplicate
```

## Run it

Needs a C++17 compiler and [uv](https://docs.astral.sh/uv/); CMake is installed with the Python tools.

```
uv sync
uv run cmake -B build -S . && uv run cmake --build build
uv run python -m tickcheck.generate ticks.csv truth.csv --rows 1000000
./build/tickcheck ticks.csv --issues issues.csv
uv run pytest
```

## How it works

- **One pass, fixed memory.** Each line is a view into the read buffer, and the only state is the last sequence number and time for each symbol. Memory depends on the number of symbols, not rows.
- **No floating point for prices.** `214.25` becomes `2142500`. A price with more than four decimals is reported, not rounded.
- **Two versions that must agree.** The rules are written again in plain Python. Tests compare both on generated data, on randomly damaged lines, and at the edges of 64-bit integers.
- **Known faults.** The generator records where it planted each fault, so accuracy is counted, not assumed.
- **Nothing is dropped in silence.** The vendor step returns unreadable rows with a reason. A New York time inside the hour that happens twice each autumn is rejected, because it cannot be told apart.

The tests also run against a build with AddressSanitizer and UndefinedBehaviorSanitizer. That build caught a real fault during development: the difference of two extreme sequence numbers overflowed a 64-bit integer.

## Results

On an Apple M5 Max it checks about 9.5 million rows a second in 2.4 MB of memory, and finds every planted fault with no false alarms across ten generated files. In the generated data, 1% of faulty rows changed the volume of 38% of one-minute bars but left the median volatility the same. Full tables are in [RESULTS.md](RESULTS.md).

## On real data

[fixgap](fixgap) takes the same approach to 26 years of public exchange rates: two sources, one schema, pandas and polars held against each other, and a statistical test of why the sources disagree. The gap between the ECB's and the Fed's euro rate is 2.2 times as large on days of an ECB decision.

## Limits

- The tick data is generated. The accuracy figures show that the rules work as written, not how often such faults occur in real feeds.
- The two vendor formats are invented examples.
- A sequence number that arrives late is reported as a gap first and as late when it comes.
