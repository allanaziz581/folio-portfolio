"""Reads the fetched files, runs every check twice (pandas and polars), and writes RESULTS.md and results.json."""
import json
import pathlib
import sys

import numpy as np
import pandas as pd

from . import normalize as n, reconcile as r, study, text
from .sources import SERIES


def parity(a, b, columns):
    """Rows that differ between a pandas and a polars table: 0 means the two implementations agree."""
    b = b.to_pandas()
    if len(a) != len(b):
        return abs(len(a) - len(b))
    bad = np.zeros(len(a), bool)
    for c in columns:
        x, y = a[c], b[c]
        if c == "date" and x.dtype.kind == "M":
            y = pd.to_datetime(y)
        if x.dtype.kind == "f":
            bad |= ~np.isclose(x.to_numpy(float), y.to_numpy(float), rtol=1e-9, atol=1e-7, equal_nan=True)
        else:
            bad |= x.to_numpy() != y.to_numpy()
    return int(bad.sum())


def load(folder):
    folder = pathlib.Path(folder)
    sources = {"ECB": (n.ecb_long((folder / "ecb.csv").read_bytes()), n.ECB_DATES),
               "Fed": (n.fed_long({c: (folder / f"fed_{c}.htm").read_bytes() for c in SERIES}), n.FED_DATES)}
    good, quality, differ = {}, [], 0
    for name, (rows, dates) in sources.items():
        a, bad = n.check_pandas(rows, dates)
        b, bad2 = n.check_polars(rows, dates)
        differ += parity(a, b, ["date", "currency", "value"]) + parity(bad, bad2, ["date", "currency", "raw", "reason"])
        good[name] = (a, b)
        quality.append(dict(source=name, read=len(a) + len(bad), used=len(a)) | bad["reason"].value_counts().to_dict())
    ecb, ecb2 = good["ECB"]
    fed, fed2 = n.fed_per_eur_pandas(good["Fed"][0]), n.fed_per_eur_polars(good["Fed"][1])
    both, both2 = r.side_by_side_pandas(ecb, fed), r.side_by_side_polars(ecb2, fed2)
    differ += parity(fed, fed2, ["date", "currency", "per_eur"]) + parity(both, both2, ["date", "currency", "ecb", "fed", "gap_bp", "ret_bp", "vol20_bp"])
    days = [d for d, _ in json.loads((folder / "decisions.json").read_text())]
    words = {p.stem: p.read_text() for p in sorted((folder / "statements").glob("*.txt"))}
    return dict(quality=quality, differ=differ, both=both, summary=r.summary(both, ecb, fed), days=days, words=words)


def holm(ps):
    order, out, top = np.argsort(ps), np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        top = max(top, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = top
    return out


def analyse(d):
    both, days = d["both"], d["days"]
    scaled = both.assign(gap_bp=both["gap_bp"] / both["vol20_bp"]).dropna(subset=["gap_bp"])
    checks = {"Main test": study.compare(both, days),
              "The day before (Wednesdays)": study.compare(both, days, weekday=2, shift=-1),
              "The day after (Fridays)": study.compare(both, days, weekday=4, shift=1),
              "2000 to 2014": study.compare(both, days, first="2000-01-03", last="2014-12-31"),
              "Gap divided by recent volatility": study.compare(scaled, days)}
    others = [study.compare(both, days, currency=c) for c in SERIES if c != "USD"]
    for row, p in zip(others, holm([x["p"] for x in others])):
        row["holm"] = p
    usd = both[(both["currency"] == "USD") & both["date"].isin(pd.to_datetime(days))].set_index("date")["gap_bp"].abs()
    f = pd.DataFrame([dict(date=pd.Timestamp(k), **text.features(v)) for k, v in d["words"].items()]).set_index("date").join(usd, how="inner")
    words = {k: study.rank_test(f[k], f["gap_bp"]) for k in ("moved", "words", "tight", "loose")}
    return dict(checks=checks, others=others, words=words, statements=len(f), moved=int(f["moved"].sum()))


def report(d, a):
    both, s = d["both"], d["summary"]
    p = lambda v: "< 0.0001" if v < .0001 else f"{v:.4f}" if v < .01 else f"{v:.2f}"
    line = lambda name, c: (f"| {name} | {c['events']} | {c['others']} | {c['mean_event']:.2f} | {c['mean_other']:.2f} | "
                            f"{c['ratio']:.2f} ({c['low']:.2f} to {c['high']:.2f}) | {p(c['p'])} |")
    reasons = [x for x in n.REASONS if any(x in q for q in d["quality"])]
    out = ["# Results", "", f"Written by `python -m fixgap.run`. Data up to {both['date'].max():%Y-%m-%d}. A gap is the Fed's rate over the ECB's, in basis points (bp, 0.01%).", "",
           "## Quality of the two sources", "", "| Source | Values read | Used | " + " | ".join(x.replace("_", " ") for x in reasons) + " |", "|---|" + "---:|" * (2 + len(reasons))]
    out += [f"| {q['source']} | {q['read']:,} | {q['used']:,} | " + " | ".join(f"{q.get(x, 0):,}" for x in reasons) + " |" for q in d["quality"]]
    out += ["", f"Rows that differ between the pandas and the polars version: **{d['differ']}**.", "", "## How far the two sources are apart", "",
            "| Currency per euro | Days in both | Only ECB | Only Fed | Mean gap | Median size | 99th percentile | Days over 100 bp |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    out += [f"| {x.currency} | {x.days:,} | {x.only_ecb} | {x.only_fed} | {x.mean:+.2f} | {x.median_abs:.1f} | {x.p99_abs:.1f} | {x.over_100bp} |" for x in s.itertuples()]
    head = ["| | Decision days | Other days | Mean size, decision days | Mean size, other days | Ratio (95% interval) | p |", "|---|---:|---:|---:|---:|---|---:|"]
    out += ["", "## Is the gap larger on ECB decision days?", "", "EUR/USD, 2015 onward unless the line says otherwise. Sizes in bp, except the last line.", "", *head, *(line(k, v) for k, v in a["checks"].items()),
            "", "The same test for the other currencies, with p corrected for seven tests (Holm):", "", *head, *(line(c["currency"], c | {"p": c["holm"]}) for c in a["others"])]
    names = dict(moved="Rates were moved", words="Length of the statement", tight="Share of tightening words", loose="Share of easing words")
    out += ["", "## Do the words of the statement say how large the gap will be?", "", f"{a['statements']} statements, {a['moved']} of them with a change of rates. Rank correlation with the size of the EUR/USD gap that day.", "",
            "| Feature | Correlation | p |", "|---|---:|---:|", *(f"| {names[k]} | {c:+.2f} | {p(v)} |" for k, (c, v) in a["words"].items()), ""]
    return "\n".join(out)


def main(folder="data", out="."):
    d = load(folder)
    a = analyse(d)
    out = pathlib.Path(out)
    (out / "RESULTS.md").write_text(report(d, a))
    plain = lambda v: v.item() if hasattr(v, "item") else v
    (out / "results.json").write_text(json.dumps(dict(quality=d["quality"], differ=d["differ"], summary=d["summary"].to_dict("records"), **a), indent=1, default=plain) + "\n")
    return d, a


if __name__ == "__main__":
    main(*sys.argv[1:])
    print(pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else ".", "RESULTS.md").read_text())
