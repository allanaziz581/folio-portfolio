"""Two invented vendors that describe the same trades differently, brought to one schema in pandas and again in polars.

Schema: symbol (AAPL, BRK.B), ts (UTC, nanoseconds), price (ten-thousandths of a dollar), size.
Rows that cannot be read are returned with a reason. They are never dropped in silence."""
import pandas as pd
import polars as pl

COLUMNS = ["symbol", "ts", "price", "size"]
REASONS = ["bad symbol", "bad time", "bad price", "bad size"]
TICKER = r"^[A-Z]{1,5}(?:\.[A-Z])?$"
# vendor A: New York wall time, prices such as "1,204.50".  vendor B: milliseconds since 1970 in UTC, tickers such as BRK/B, prices in cents.


def with_pandas(df, vendor):
    t = pd.DataFrame(index=df.index)
    t["symbol"] = df["ticker"].str.strip().str.upper().str.replace(r"[/ -]", ".", regex=True)
    if vendor == "a":
        local = pd.to_datetime(df["time"], format="%Y-%m-%d %H:%M:%S.%f", errors="coerce")
        # the hour that happens twice each autumn cannot be told apart, so it is rejected rather than guessed
        t["ts"] = local.dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
        t["price"] = pd.to_numeric(df["price"].str.replace(",", ""), errors="coerce").mul(10_000).round()
    else:
        t["ts"] = pd.to_datetime(pd.to_numeric(df["time"], errors="coerce"), unit="ms", utc=True)
        t["price"] = pd.to_numeric(df["price"], errors="coerce").mul(100).round()
    t["size"] = pd.to_numeric(df["size"], errors="coerce")
    bad = pd.DataFrame({"bad symbol": ~t["symbol"].str.match(TICKER, na=False), "bad time": t["ts"].isna(), "bad price": ~(t["price"] > 0), "bad size": ~(t["size"] > 0)})
    reason = bad.idxmax(axis=1).where(bad.any(axis=1))
    good = t[reason.isna()].astype({"price": "int64", "size": "int64"})
    good["ts"] = good["ts"].astype("datetime64[ns, UTC]")
    return good[COLUMNS].reset_index(drop=True), df[reason.notna()].assign(reason=reason[reason.notna()]).reset_index(drop=True)


def with_polars(df, vendor):
    symbol = pl.col("ticker").str.strip_chars().str.to_uppercase().str.replace_all(r"[/ -]", ".")
    if vendor == "a":
        ts = pl.col("time").str.to_datetime("%Y-%m-%d %H:%M:%S%.f", time_unit="ns", strict=False).dt.replace_time_zone("America/New_York", ambiguous="null", non_existent="null").dt.convert_time_zone("UTC")
        price = pl.col("price").str.replace_all(",", "").cast(pl.Float64, strict=False) * 10_000
    else:
        ts = pl.from_epoch(pl.col("time").cast(pl.Int64, strict=False), time_unit="ms").cast(pl.Datetime("ns")).dt.replace_time_zone("UTC")
        price = pl.col("price").cast(pl.Float64, strict=False) * 100
    t = df.with_columns(symbol=symbol, ts=ts, price_=price.round(), size_=pl.col("size").cast(pl.Float64, strict=False))
    bad = [~pl.col("symbol").str.contains(TICKER).fill_null(False), pl.col("ts").is_null(), ~(pl.col("price_") > 0).fill_null(False), ~(pl.col("size_") > 0).fill_null(False)]
    t = t.with_columns(reason=pl.coalesce([pl.when(b).then(pl.lit(r)) for b, r in zip(bad, REASONS)]))
    good = t.filter(pl.col("reason").is_null()).select("symbol", "ts", pl.col("price_").cast(pl.Int64).alias("price"), pl.col("size_").cast(pl.Int64).alias("size"))
    return good, t.filter(pl.col("reason").is_not_null()).select(*df.columns, "reason")
