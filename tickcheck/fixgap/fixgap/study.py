"""The question, fixed before the first look at the answer:

The ECB takes its rates at about 14:10 Frankfurt time and the Fed at noon in New York, usually 18:00 in Frankfurt.
The press conference after an ECB decision starts in between. Is the gap between the two rates larger on those days?

Main test: EUR/USD, 2015 onward (the schedule of eight meetings a year, each with a press conference), decision days
that fall on a Thursday against all other Thursdays. Measure: mean size of the gap. Everything else is a check on it."""
import numpy as np
import pandas as pd

SEED, DRAWS = 20270102, 20000


def permutation(size, event, block, draws=DRAWS, seed=SEED):
    """How often chance alone gives a difference as large (one-sided), moving the event labels only within a block (a year)."""
    size, event, block = np.asarray(size, float), np.asarray(event, bool), np.asarray(block)
    rng, groups = np.random.default_rng(seed), [np.flatnonzero(block == b) for b in np.unique(block)]
    n, k, total = len(size), event.sum(), size.sum()
    diff = lambda s: s / k - (total - s) / (n - k)
    seen = diff(size[event].sum())
    sums = np.zeros(draws)
    for g in groups:
        if m := int(event[g].sum()):
            sums += size[g][np.argsort(rng.random((draws, len(g))), axis=1)[:, :m]].sum(axis=1)
    return seen, (1 + int((diff(sums) >= seen - 1e-12).sum())) / (draws + 1)


def bootstrap(a, b, stat=lambda x, y: x.mean(axis=-1) / y.mean(axis=-1), draws=DRAWS, seed=SEED):
    """95% interval for a statistic of two independent samples."""
    rng, a, b = np.random.default_rng(seed), np.asarray(a, float), np.asarray(b, float)
    got = np.concatenate([stat(rng.choice(a, (1000, len(a))), rng.choice(b, (1000, len(b)))) for _ in range(draws // 1000)])
    return tuple(np.quantile(got, [.025, .975]))


def compare(both, days, currency="USD", first="2015-01-01", last="2100-01-01", weekday=3, shift=0, drop=()):
    """One comparison. `shift` moves the event by so many of the rate's own days; `drop` are days left out on both sides."""
    f = both[(both["currency"] == currency)].reset_index(drop=True)
    at = np.flatnonzero(f["date"].isin(pd.to_datetime(list(days)))) + shift
    f["event"] = False
    f.loc[at[(at >= 0) & (at < len(f))], "event"] = True
    f = f[(f["date"] >= first) & (f["date"] <= last) & ~f["date"].isin(pd.to_datetime(list(drop)))]
    if weekday is not None:
        f = f[f["date"].dt.day_of_week == weekday]
    size = f["gap_bp"].abs()
    on, off = size[f["event"]], size[~f["event"]]
    diff, p = permutation(size, f["event"], f["date"].dt.year)
    low, high = bootstrap(on, off)
    return dict(currency=currency, events=len(on), others=len(off), mean_event=on.mean(), mean_other=off.mean(),
                median_event=on.median(), median_other=off.median(), ratio=on.mean() / off.mean(), low=low, high=high, diff=diff, p=p)


def rank_test(x, y, draws=DRAWS, seed=SEED):
    """Spearman's correlation with a two-sided permutation p-value."""
    a, b = (pd.Series(v, dtype=float).rank().to_numpy() for v in (x, y))
    a, b = (a - a.mean()) / (a.std() or 1), (b - b.mean()) / (b.std() or 1)
    rng, seen = np.random.default_rng(seed), float((a * b).mean())
    got = np.array([(rng.permutation(a) * b).mean() for _ in range(draws)])
    return seen, (1 + int((np.abs(got) >= abs(seen) - 1e-12).sum())) / (draws + 1)
