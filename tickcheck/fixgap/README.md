# fixgap

Two central banks publish the euro's exchange rate every working day, and the numbers never quite match. This reconciles them and tests what makes them differ.

The European Central Bank takes its rates at about 14:10 Frankfurt time. The Federal Reserve takes its rates at noon in New York, usually 18:00 in Frankfurt. On days when the ECB announces a decision, the press conference falls in between.

## Run it

```
uv sync
uv run pytest
uv run python -m fixgap.run
```

The last line downloads the public files once into `data/`, notes each address, time and SHA-256, and writes [RESULTS.md](RESULTS.md) and `results.json`.

## How it works

- **One table from two formats.** The ECB gives one wide file with currencies per euro. The Fed gives one page per currency against the dollar, some as dollars per unit and some the other way round. Both become date, currency, rate per euro.
- **Done twice.** The cleaning is written in pandas and again in polars, and the two results are compared row by row.
- **Nothing is dropped in silence.** Every value that is not used comes back with a reason.
- **One main test.** EUR/USD from 2015 onward, decision Thursdays against all other Thursdays, by the mean size of the gap. The p-value comes from moving the decision labels within each year 20,000 times, and the interval from a bootstrap.
- **Checks that could have failed.** The day before, the day after, an earlier period, a gap scaled by recent volatility, and seven other currencies with Holm's correction.
- **The words.** Each ECB statement becomes a few plain features, compared with the size of that day's gap.

## Results

Data from January 2000 to 24 December 2026: 55,280 ECB values and 54,112 Fed values, with no row that differs between pandas and polars.

The gap is 2.2 times as large on decision days: 47.6 against 21.6 basis points (95% interval for the ratio 1.75 to 2.72, 93 decision days and 510 others). The day before shows no difference (0.98), and the day after none that is clear (1.12, p = 0.09). All seven other currencies show the same direction, from 1.3 to 2.2 times.

Whether rates were moved says nothing about the size of the gap (correlation 0.00). Statements with a larger share of tightening words came with smaller gaps (-0.32, p = 0.0018), which is one of four features tested without correction and deserves a second data set before anyone relies on it.

## Limits

- A larger gap on those days is what one would expect, because news arrives between the two times. This measures how much larger; it is not a trading signal.
- American figures released at 14:30 Frankfurt time also fall in between and are not separated out.
- Comparison days are other Thursdays, which carry weekly American jobless claims on both sides.
- The ECB moved its announcement from 13:45 to 14:15 in July 2022. The main test does not treat the two periods separately.
- The word features are counts from short lists, not a language model.

Rates: [ECB euro reference rates](https://www.ecb.europa.eu/stats/policy_and_exchange_rates/euro_reference_exchange_rates/html/index.en.html) and [Federal Reserve H.10](https://www.federalreserve.gov/releases/h10/hist/). Statements: [ECB monetary policy decisions](https://www.ecb.europa.eu/press/govcdec/mopo/html/index.en.html). The downloaded files are not part of this repository.
