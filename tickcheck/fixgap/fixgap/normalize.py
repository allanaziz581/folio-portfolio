"""Brings both sources to one table (date, currency, per_eur), in pandas and again in polars.

Nothing is dropped in silence: every value that is not used comes back with a reason."""
import io
import re

import numpy as np
import pandas as pd
import polars as pl

from .sources import SERIES

REASONS = ("bad_date", "missing", "not_a_number", "not_positive", "duplicate_date")
MISSING = ("", "N/A", "ND")
START = "2000-01-03"      # the first day of the Fed's pages


ECB_DATES, FED_DATES = "%Y-%m-%d", "%d-%b-%y"      # 2026-12-31 and 31-DEC-26


# ---- reading: everything stays text, so that nothing is guessed ----
def ecb_long(data):
    """The ECB's wide table as rows of text: date, currency, raw."""
    wide = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False, skipinitialspace=True)
    wide.columns = [c.strip() for c in wide.columns]
    rows = wide.melt(id_vars="Date", value_vars=list(SERIES), var_name="currency", value_name="raw")
    return rows.rename(columns={"Date": "date"})[["date", "currency", "raw"]]


def fed_long(files):
    """The Fed's pages, {currency: bytes}, as rows of text. `raw` is still in the Fed's own direction."""
    row = re.compile(r"<th[^>]*>\s*(\d[^<]*?)\s*</th>\s*<td[^>]*>([^<]*)</td>")
    return pd.DataFrame([(day, currency, raw) for currency, page in files.items() for day, raw in row.findall(page.decode())],
                        columns=["date", "currency", "raw"])


# ---- checking ----
def check_pandas(rows, dates=ECB_DATES, start=START):
    """(good, rejected). good: date, currency, value. rejected: date, currency, raw, reason."""
    f = rows.copy()
    f["raw"] = f["raw"].str.strip()
    day = pd.to_datetime(f["date"], format=dates, errors="coerce")
    f = f[day.isna() | (day >= start)]
    day = day.loc[f.index]
    value = pd.to_numeric(f["raw"], errors="coerce").astype(float)
    value = value.where(np.isfinite(value))
    missing = f["raw"].isin(MISSING)
    repeated = f.assign(day=day).duplicated(["day", "currency"], keep=False)
    f["reason"] = np.select([day.isna(), repeated, missing, value.isna(), value <= 0],
                            ["bad_date", "duplicate_date", "missing", "not_a_number", "not_positive"], default="")
    good = pd.DataFrame({"date": day, "currency": f["currency"], "value": value})[f["reason"] == ""]
    return (good.sort_values(["currency", "date"]).reset_index(drop=True),
            f[f["reason"] != ""].sort_index()[["date", "currency", "raw", "reason"]].reset_index(drop=True))


def check_polars(rows, dates=ECB_DATES, start=START):
    """The same rules, written a second time."""
    f = pl.from_pandas(rows).with_columns(pl.col("raw").str.strip_chars())
    f = f.with_columns(day=pl.col("date").str.to_date(dates, strict=False),
                       value=pl.col("raw").cast(pl.Float64, strict=False))
    f = f.filter(pl.col("day").is_null() | (pl.col("day") >= pl.lit(start).str.to_date()))
    f = f.with_columns(value=pl.when(pl.col("value").is_finite()).then(pl.col("value")),
                       repeated=pl.len().over("day", "currency") > 1)
    f = f.with_columns(reason=pl.when(pl.col("day").is_null()).then(pl.lit("bad_date"))
                       .when("repeated").then(pl.lit("duplicate_date"))
                       .when(pl.col("raw").is_in(list(MISSING))).then(pl.lit("missing"))
                       .when(pl.col("value").is_null()).then(pl.lit("not_a_number"))
                       .when(pl.col("value") <= 0).then(pl.lit("not_positive")).otherwise(pl.lit("")))
    good = f.filter(pl.col("reason") == "").select(date="day", currency="currency", value="value").sort("currency", "date")
    bad = f.filter(pl.col("reason") != "").select("date", "currency", "raw", "reason")
    return good, bad


# ---- one direction: units of the currency for one euro ----
def fed_per_eur_pandas(good):
    """The Fed has no euro rate except the dollar's, so the others go through the dollar. A day without it has no value."""
    wide = good.pivot(index="date", columns="currency", values="value")
    usd = wide["USD"]
    out = {c: usd if c == "USD" else usd * wide[c] if SERIES[c][1] == "unit_per_usd" else usd / wide[c]
           for c in wide.columns}
    long = pd.DataFrame(out).rename_axis(columns="currency").stack().dropna().rename("per_eur").reset_index()
    return long[["date", "currency", "per_eur"]].sort_values(["currency", "date"]).reset_index(drop=True)


def fed_per_eur_polars(good):
    usd = good.filter(pl.col("currency") == "USD").select("date", usd="value")
    units = [c for c, (_, way) in SERIES.items() if way == "unit_per_usd"]
    f = good.join(usd, on="date", how="inner")
    return f.select("date", "currency", per_eur=pl.when(pl.col("currency") == "USD").then("usd")
                    .when(pl.col("currency").is_in(units)).then(pl.col("usd") * pl.col("value"))
                    .otherwise(pl.col("usd") / pl.col("value"))).sort("currency", "date")
