import csv, json, pathlib, random, subprocess

import numpy as np
import pandas as pd
import polars as pl
import pytest

from tickcheck import features, generate, normalize, reference

ROOT = pathlib.Path(__file__).resolve().parent.parent
BINARIES = [p for p in (ROOT / "build/tickcheck", ROOT / "build-asan/tickcheck") if p.exists()]
assert BINARIES, "build the C++ program first: cmake -B build && cmake --build build"
HEAD = "symbol,seq,ts_ns,price,size\n"


def run(binary, text, tmp):
    (tmp / "in.csv").write_text(HEAD + text)
    r = subprocess.run([binary, tmp / "in.csv", "--issues", tmp / "out.csv"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    with open(tmp / "out.csv") as f: rows = [(int(x["row"]), x["symbol"], x["kind"], int(x["detail"])) for x in csv.DictReader(f)]
    return json.loads(r.stdout), rows


@pytest.mark.parametrize("binary", BINARIES, ids=lambda p: p.parent.name)
@pytest.mark.parametrize("seed", range(20))
def test_both_programs_find_exactly_the_planted_faults(binary, seed, tmp_path):
    made = list(generate.ticks(5_000, seed, 0.05))
    lines = [x for x, _ in made]
    truth = [(n, k) for n, (_, kinds) in enumerate(made, 1) for k in kinds]
    summary, got = run(binary, "\n".join(lines) + "\n", tmp_path)
    assert got == reference.audit(lines)
    assert [(n, k) for n, _, k, _ in got] == truth and len({k for _, k in truth}) == 6
    assert summary["rows"] == len(lines)


@pytest.mark.parametrize("binary", BINARIES, ids=lambda p: p.parent.name)
def test_both_programs_agree_on_garbage(binary, tmp_path):
    """Random damage, including numbers too large for 64 bits."""
    rng = random.Random(7)
    lines = []
    for line, _ in generate.ticks(4_000, 3, 0.05):
        x = list(line)
        for _ in range(rng.choice([0, 0, 1, 3])): x[rng.randrange(len(x))] = rng.choice("0123456789.,-+ eA")
        lines.append("".join(x))
    lines += ["A,1,2,3,4", "A,99999999999999999999,2,3,4", "A,2,3,922337203685477.5807,4", "A,3,3,922337203685477.5808,4", "A,4,5,1.,4", "A,5,5,.5,4", "", "A,-9223372036854775808,1,1,1", "A,9223372036854775807,9223372036854775807,1,1", "A,9223372036854775807,0,1,1", "B,1,1,-922337203685477.5807,1", "B,2,2,1,-9223372036854775807"]
    assert run(binary, "\n".join(lines), tmp_path)[1] == reference.audit(lines)


@pytest.mark.parametrize("binary", BINARIES, ids=lambda p: p.parent.name)
def test_long_lines_windows_endings_and_empty_files(binary, tmp_path):
    assert run(binary, "A,1,1,1.5,1\r\n" + "X" * 3_000_000 + "\nA,2,2,1.5,1", tmp_path)[1] == [(2, "", "malformed", 0)]
    assert run(binary, "", tmp_path)[0]["rows"] == 0
    assert subprocess.run([binary, tmp_path / "missing.csv"], capture_output=True).returncode == 2


A = {"ticker": ["AAPL", " brk.b ", "MSFT", "KO", "KO", "???", "XOM", "JPM"], "time": ["2026-01-05 09:30:00.000", "2026-07-06 09:30:00.250", "2026-11-01 01:30:00.000", "2026-03-08 02:30:00.000", "soon", "2026-01-05 09:30:00.000", "2026-01-05 09:30:00.000", "2026-01-05 09:30:00.000"],
     "price": ["1,204.50", "498.1234", "400.00", "60.00", "60.00", "1.00", "n/a", "210.00"], "size": ["100", "5", "1", "1", "1", "1", "1", "0"]}
B = {"ticker": ["aapl", "BRK/B", "KO"], "time": ["1767623400000", "1783344600250", "x"], "price": ["120450", "49812.34", "6000"], "size": ["100", "5", "1"]}


@pytest.mark.parametrize("vendor,data,kept", [("a", A, 2), ("b", B, 2)])
def test_vendors_reach_one_schema_in_both_libraries(vendor, data, kept):
    p, p_bad = normalize.with_pandas(pd.DataFrame(data), vendor)
    q, q_bad = normalize.with_polars(pl.DataFrame(data), vendor)
    assert len(p) == kept and len(p) + len(p_bad) == len(data["ticker"])
    assert p["symbol"].tolist() == q["symbol"].to_list() == ["AAPL", "BRK.B"]
    assert p["ts"].astype("int64").tolist() == q["ts"].dt.timestamp("ns").to_list() == [1767623400000000000, 1783344600250000000]
    assert p["price"].tolist() == q["price"].to_list() == [12_045_000, 4_981_234]
    assert p_bad["reason"].tolist() == q_bad["reason"].to_list()


def test_the_hour_that_happens_twice_is_rejected_not_guessed():
    _, bad = normalize.with_pandas(pd.DataFrame(A), "a")
    assert dict(zip(bad["time"], bad["reason"]))["2026-11-01 01:30:00.000"] == "bad time"


def test_features_match_between_libraries():
    lines = features.clean([x for x, _ in generate.ticks(60_000, 1, 0.01)])
    p, q = features.with_pandas(features.frame(lines)), features.with_polars(features.frame(lines))
    assert len(p) == len(q) > 50 and p["symbol"].tolist() == q["symbol"].to_list()
    for c in ("close", "volume", "ret", "vol", "relvol"): np.testing.assert_allclose(p[c].to_numpy(float), q[c].cast(pl.Float64).fill_null(float("nan")).to_numpy(), rtol=1e-9, err_msg=c)


def test_cleaning_leaves_nothing_to_find_but_gaps():
    lines = features.clean([x for x, _ in generate.ticks(20_000, 2, 0.05)])
    assert {k for _, _, k, _ in reference.audit(lines)} <= {"gap"}
