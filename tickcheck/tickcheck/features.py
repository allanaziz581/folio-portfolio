"""One-minute bars and three simple features, in pandas and in polars, plus what faulty rows do to them."""
import io

import pandas as pd
import polars as pl

from .reference import audit

WINDOW = 10


def clean(lines):
    """Keep the rows a researcher could use. A gap is not a bad row: what did arrive is fine."""
    drop = {n for n, _, kind, _ in audit(lines) if kind != "gap"}
    return [x for n, x in enumerate(lines, 1) if n not in drop]


def frame(lines):
    df = pd.read_csv(io.StringIO("\n".join(lines)), names=["symbol", "seq", "ts_ns", "price", "size"], on_bad_lines="skip", dtype=str)
    for c in ("seq", "ts_ns", "size"): df[c] = pd.to_numeric(df[c], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    return df.dropna().astype({"seq": "int64", "ts_ns": "int64", "size": "int64"})


def with_pandas(df):
    b = df.assign(ts=pd.to_datetime(df["ts_ns"], unit="ns", utc=True)).groupby(["symbol", pd.Grouper(key="ts", freq="1min")], sort=True).agg(close=("price", "last"), volume=("size", "sum")).reset_index()
    g = b.groupby("symbol", sort=False)
    b["ret"] = g["close"].pct_change()
    b["vol"] = b.groupby("symbol", sort=False)["ret"].transform(lambda x: x.rolling(WINDOW).std())
    b["relvol"] = b["volume"] / g["volume"].transform(lambda x: x.rolling(WINDOW).mean())
    return b


def with_polars(df):
    return (pl.from_pandas(df, include_index=False).with_columns(ts=pl.from_epoch("ts_ns", time_unit="ns").dt.replace_time_zone("UTC").dt.truncate("1m"))
            .group_by("symbol", "ts", maintain_order=True).agg(close=pl.col("price").last(), volume=pl.col("size").sum()).sort("symbol", "ts")
            .with_columns(ret=pl.col("close").pct_change().over("symbol")).with_columns(vol=pl.col("ret").rolling_std(WINDOW).over("symbol"), relvol=pl.col("volume") / pl.col("volume").rolling_mean(WINDOW).over("symbol")))
