"""Puts the two sources side by side. A gap is the Fed's rate over the ECB's, in basis points (0.01%)."""
import numpy as np
import pandas as pd
import polars as pl


def side_by_side_pandas(ecb, fed):
    both = ecb.rename(columns={"value": "ecb"}).merge(fed.rename(columns={"per_eur": "fed"}), on=["date", "currency"])
    both["gap_bp"] = np.log(both["fed"] / both["ecb"]) * 1e4
    both = both.sort_values(["currency", "date"]).reset_index(drop=True)
    by = both.groupby("currency")
    both["ret_bp"] = by["ecb"].transform(lambda s: np.log(s / s.shift()) * 1e4)
    both["vol20_bp"] = by["ret_bp"].transform(lambda s: s.shift().rolling(20).std())      # known before the day begins
    return both


def side_by_side_polars(ecb, fed):
    both = ecb.rename({"value": "ecb"}).join(fed.rename({"per_eur": "fed"}), on=["date", "currency"]).sort("currency", "date")
    both = both.with_columns(gap_bp=(pl.col("fed") / pl.col("ecb")).log() * 1e4,
                             ret_bp=(pl.col("ecb") / pl.col("ecb").shift().over("currency")).log() * 1e4)
    return both.with_columns(vol20_bp=pl.col("ret_bp").shift().rolling_std(20).over("currency"))


def summary(both, ecb, fed):
    """One line for each currency."""
    rows = []
    for currency, g in both.groupby("currency"):
        a, b = set(ecb.loc[ecb["currency"] == currency, "date"]), set(fed.loc[fed["currency"] == currency, "date"])
        size = g["gap_bp"].abs()
        rows.append(dict(currency=currency, days=len(g), only_ecb=len(a - b), only_fed=len(b - a), mean=g["gap_bp"].mean(),
                         median_abs=size.median(), p99_abs=size.quantile(.99), over_100bp=int((size > 100).sum())))
    return pd.DataFrame(rows)
