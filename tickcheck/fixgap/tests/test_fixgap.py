import io

import numpy as np
import pandas as pd
import pytest

from fixgap import normalize as n, reconcile as r, sources, study, text
from fixgap.run import holm, parity


def both_ways(rows, dates=n.ECB_DATES):
    a, bad = n.check_pandas(rows, dates)
    b, bad2 = n.check_polars(rows, dates)
    assert parity(a, b, ["date", "currency", "value"]) == 0
    assert parity(bad, bad2, ["date", "currency", "raw", "reason"]) == 0
    return a, bad


def rows(*items):
    return pd.DataFrame(items, columns=["date", "currency", "raw"])


@pytest.mark.parametrize("raw, reason", [("1.25", None), (" 1.25 ", None), ("N/A", "missing"), ("", "missing"), ("ND", "missing"),
                                         ("abc", "not_a_number"), ("inf", "not_a_number"), ("nan", "not_a_number"), ("0", "not_positive"), ("-1.2", "not_positive")])
def test_every_unused_value_has_a_reason(raw, reason):
    good, bad = both_ways(rows(("2020-01-02", "USD", raw), ("2020-01-03", "USD", "1.1")))
    assert list(bad["reason"]) == ([reason] if reason else [])
    assert len(good) + len(bad) == 2


def test_dates():
    good, bad = both_ways(rows(("2020-02-30", "USD", "1.1"), ("2020-01-02", "USD", "1.1"), ("2020-01-02", "USD", "1.2"), ("1999-06-01", "USD", "1.1"), ("2020-01-02", "JPY", "120")))
    assert list(bad["reason"]) == ["bad_date", "duplicate_date", "duplicate_date"]      # neither of two values for one day is trusted
    assert list(good["currency"]) == ["JPY"]


def test_damaged_input_is_treated_alike_by_both_versions():
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2019-12-02", periods=250).strftime("%Y-%m-%d")
    table = rows(*[(d, c, f"{rng.uniform(.5, 2):.4f}") for d in days for c in ("USD", "GBP", "SEK")])
    junk = ["", "N/A", "ND", "x", "-3", "0", "1e3", "1,2", "inf", " 2.5", "٣", "1_000"]
    for seed in range(20):
        rng = np.random.default_rng(seed)
        t = table.copy()
        t.loc[rng.choice(len(t), 40, replace=False), "raw"] = rng.choice(junk, 40)
        t.loc[rng.choice(len(t), 10, replace=False), "date"] = rng.choice(["", "2020-13-01", "yesterday", "2020-01-02"], 10)
        good, bad = both_ways(t)
        assert len(good) + len(bad) == len(t)


def test_reading_both_formats():
    ecb = n.ecb_long(b"Date,USD,JPY,GBP,CHF,CAD,SEK,NOK,AUD,\n2020-01-03,1.1147,120.55,0.85115,1.0847,1.4485,10.4978,9.8408,1.6039,\n")
    assert len(ecb) == 8 and ecb.loc[ecb["currency"] == "JPY", "raw"].item() == "120.55"
    page = '<th scope=col>Date</th>\n<th scope=col>Rate</th>\n<th id="r1" headers="a1"> 3-JAN-20 </th>\n<td headers="a2 a1 r1">   1.1166   </td>\n<th id="r1">25-DEC-20 </th><td> ND </td>'
    fed = n.fed_long({"USD": page.encode()})
    good, bad = both_ways(fed, n.FED_DATES)
    assert good["date"].item() == pd.Timestamp("2020-01-03") and good["value"].item() == 1.1166
    assert list(bad["reason"]) == ["missing"]


def test_directions_and_cross_rates():
    fed = rows(*[("2020-01-02", c, v) for c, v in dict(USD="1.10", JPY="100", GBP="1.25").items()], ("2020-01-03", "JPY", "101"))
    good, good2 = n.check_pandas(fed)[0], n.check_polars(fed)[0]
    a, b = n.fed_per_eur_pandas(good), n.fed_per_eur_polars(good2)
    assert parity(a, b, ["date", "currency", "per_eur"]) == 0
    got = dict(zip(a["currency"], a["per_eur"]))
    assert got == pytest.approx(dict(USD=1.10, JPY=110.0, GBP=0.88))      # and no yen for the 3rd: there is no euro-dollar rate that day
    assert len(a) == 3


def panel(days=900, seed=0, jump=0.0, events=()):
    rng = np.random.default_rng(seed)
    date = pd.bdate_range("2015-01-01", periods=days)
    size = np.abs(rng.normal(0, 20, days)) * np.where(date.isin(pd.to_datetime(list(events))), 1 + jump, 1)
    return pd.DataFrame(dict(date=date, currency="USD", gap_bp=size * rng.choice([-1, 1], days)))


def test_gap_and_volatility_match_by_hand_and_use_no_future():
    day = pd.bdate_range("2020-01-01", periods=40)
    ecb = pd.DataFrame(dict(date=day, currency="USD", value=np.exp(np.cumsum(np.random.default_rng(3).normal(0, .01, 40)))))
    fed = ecb.rename(columns={"value": "per_eur"}).assign(per_eur=lambda f: f["per_eur"] * np.exp(.001))
    import polars as pl
    a = r.side_by_side_pandas(ecb, fed)
    b = r.side_by_side_polars(pl.from_pandas(ecb), pl.from_pandas(fed))
    assert parity(a, b.with_columns(pl.col("date")), ["currency", "ecb", "fed", "gap_bp", "ret_bp", "vol20_bp"]) == 0
    assert a["gap_bp"].to_numpy() == pytest.approx(np.full(40, 10.0))
    later = ecb.copy()
    later.loc[30:, "value"] *= 2
    c = r.side_by_side_pandas(later, fed)
    assert c["vol20_bp"][:31].equals(a["vol20_bp"][:31])


EVENTS = [str(d.date()) for d in pd.date_range("2015-01-22", periods=24, freq="42D")]      # Thursdays


def test_the_study_finds_an_effect_that_is_there():
    got = study.compare(panel(jump=1.5, events=EVENTS), EVENTS)
    assert got["events"] == 24 and got["p"] < .001 and got["low"] > 1


def test_the_study_finds_nothing_where_nothing_is():
    ps = [study.permutation(abs(f["gap_bp"]), f["date"].isin(pd.to_datetime(EVENTS)), f["date"].dt.year, draws=400)[1]
          for f in (panel(seed=s).loc[lambda x: x["date"].dt.day_of_week == 3] for s in range(200))]
    assert .01 <= np.mean(np.array(ps) < .05) <= .10      # about one in twenty, as it should be


def test_labels_stay_within_their_year():
    size, event, year = [1, 2, 100, 200], [0, 1, 0, 1], [1, 1, 2, 2]
    _, p = study.permutation(size, event, year, draws=4000)
    assert p == pytest.approx(.25, abs=.03)      # only 2 x 2 arrangements are possible


def test_shift_moves_to_the_next_day_of_the_rate():
    f = panel(events=EVENTS)
    f.loc[f["date"].isin(pd.to_datetime(EVENTS) + pd.Timedelta(days=1)), "gap_bp"] = 999
    assert study.compare(f, EVENTS, weekday=4, shift=1)["mean_event"] == 999
    assert study.compare(f, EVENTS)["mean_event"] < 100


def test_rank_and_holm():
    x = np.arange(40.)
    assert study.rank_test(x, x ** 3, draws=500)[0] == pytest.approx(1)
    assert list(holm([.01, .04, .03])) == pytest.approx([.03, .06, .06])


def test_decisions_are_found_in_any_capitals():
    page = ('<dt isoDate="2016-12-08"><div>8 December</div></dt><dd><div class="title"><a href="/a.html"  >Monetary Policy Decisions</a></div></dd>'
            '<dt isoDate="2016-12-08"><dd><div class="title"><a href="/b.html">Monetary policy statement</a></div></dd>'
            '<dt isoDate="2016-10-20"><dd><div class="title"><a href="/c.html">Monetary policy decisions</a></div></dd>')
    assert sources.decisions(page) == [("2016-12-08", "/a.html"), ("2016-10-20", "/c.html")]


@pytest.mark.parametrize("words, moved", [
    ("The Governing Council decided to raise the three key ECB interest rates by 50 basis points.", True),
    ("The Governing Council today decided to lower the deposit facility rate by 25 basis points.", True),
    ("The interest rate on the main refinancing operations of the Eurosystem will be decreased by 5 basis points to 0.00%.", True),
    ("The Governing Council today decided to keep the three key ECB interest rates unchanged.", False),
    ("The interest rates on the deposit facility will remain unchanged at 0.05%.", False)])
def test_did_rates_move(words, moved):
    assert text.features(words)["moved"] is moved


def test_statement_leaves_out_menus():
    page = "<nav>Menu</nav><main><p>We decided &amp; acted.</p><script>x</script> Related topics Key rates</main>"
    assert sources.statement(page) == "We decided & acted."
