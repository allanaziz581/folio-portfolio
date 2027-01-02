# Results

Written by `python -m fixgap.run`. Data up to 2026-12-24. A gap is the Fed's rate over the ECB's, in basis points (bp, 0.01%).

## Quality of the two sources

| Source | Values read | Used | missing |
|---|---:|---:|---:|
| ECB | 55,280 | 55,280 | 0 |
| Fed | 56,320 | 54,112 | 2,208 |

Rows that differ between the pandas and the polars version: **0**.

## How far the two sources are apart

| Currency per euro | Days in both | Only ECB | Only Fed | Mean gap | Median size | 99th percentile | Days over 100 bp |
|---|---:|---:|---:|---:|---:|---:|---:|
| AUD | 6,674 | 236 | 90 | +0.63 | 17.3 | 108.6 | 90 |
| CAD | 6,674 | 236 | 90 | +0.40 | 20.9 | 117.9 | 123 |
| CHF | 6,674 | 236 | 90 | -0.96 | 8.8 | 72.1 | 20 |
| GBP | 6,674 | 236 | 90 | +0.00 | 13.7 | 85.5 | 40 |
| JPY | 6,674 | 236 | 90 | +0.48 | 18.1 | 122.5 | 145 |
| NOK | 6,674 | 236 | 90 | +1.41 | 14.8 | 93.3 | 48 |
| SEK | 6,674 | 236 | 90 | -0.30 | 13.1 | 87.0 | 41 |
| USD | 6,674 | 236 | 90 | +1.22 | 17.9 | 114.0 | 122 |

## Is the gap larger on ECB decision days?

EUR/USD, 2015 onward unless the line says otherwise. Sizes in bp, except the last line.

| | Decision days | Other days | Mean size, decision days | Mean size, other days | Ratio (95% interval) | p |
|---|---:|---:|---:|---:|---|---:|
| Main test | 93 | 510 | 47.60 | 21.64 | 2.20 (1.75 to 2.72) | < 0.0001 |
| The day before (Wednesdays) | 92 | 518 | 19.90 | 20.30 | 0.98 (0.79 to 1.20) | 0.52 |
| The day after (Fridays) | 88 | 504 | 26.87 | 23.90 | 1.12 (0.90 to 1.39) | 0.09 |
| 2000 to 2014 | 192 | 562 | 44.77 | 26.20 | 1.71 (1.49 to 1.95) | < 0.0001 |
| Gap divided by recent volatility | 93 | 510 | 1.12 | 0.47 | 2.38 (1.91 to 2.94) | < 0.0001 |

The same test for the other currencies, with p corrected for seven tests (Holm):

| | Decision days | Other days | Mean size, decision days | Mean size, other days | Ratio (95% interval) | p |
|---|---:|---:|---:|---:|---|---:|
| JPY | 93 | 510 | 45.65 | 20.93 | 2.18 (1.77 to 2.64) | 0.0003 |
| GBP | 93 | 510 | 32.02 | 17.99 | 1.78 (1.40 to 2.22) | 0.0003 |
| CHF | 93 | 510 | 21.08 | 14.03 | 1.50 (1.19 to 1.85) | 0.0003 |
| CAD | 93 | 510 | 47.01 | 21.59 | 2.18 (1.66 to 2.78) | 0.0003 |
| SEK | 93 | 510 | 21.93 | 16.69 | 1.31 (1.06 to 1.61) | 0.0025 |
| NOK | 93 | 510 | 32.33 | 23.15 | 1.40 (1.09 to 1.76) | 0.0025 |
| AUD | 93 | 510 | 41.64 | 20.49 | 2.03 (1.53 to 2.62) | 0.0003 |

## Do the words of the statement say how large the gap will be?

96 statements, 25 of them with a change of rates. Rank correlation with the size of the EUR/USD gap that day.

| Feature | Correlation | p |
|---|---:|---:|
| Rates were moved | +0.00 | 0.99 |
| Length of the statement | -0.15 | 0.15 |
| Share of tightening words | -0.32 | 0.0018 |
| Share of easing words | -0.03 | 0.77 |
