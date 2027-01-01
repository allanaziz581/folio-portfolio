"""Make tick data with known faults, and write down exactly where each fault is."""
import argparse, csv, random

SYMBOLS = ["AAPL", "MSFT", "NVDA", "BRK.B", "JPM", "XOM", "KO", "CAT"]
START = 1_767_623_400_000_000_000  # 2026-01-05 09:30 in New York, in nanoseconds


def ticks(rows, seed=0, rate=0.01):
    """Yield (line, [fault kinds]). About `rate` of the rows carry a fault."""
    rng = random.Random(seed)
    seq = {s: 0 for s in SYMBOLS}
    ts = {s: START for s in SYMBOLS}
    price = {s: rng.randint(40, 400) * 10_000 for s in SYMBOLS}
    clean = {s: 0 for s in SYMBOLS}  # sound rows since the last fault, so that faults never overlap
    now, made = START, 0
    while made < rows:
        s = rng.choice(SYMBOLS)
        now += rng.randint(1_000, 200_000_000)
        seq[s] += 1
        price[s] = max(10_000, price[s] + rng.randint(-300, 300))
        t, p, size, kinds = now, price[s], rng.randint(1, 900), []
        fault = rng.choice(["gap", "duplicate", "late", "time_reversal", "bad_value", "malformed"]) if clean[s] > 3 and rng.random() < rate else None
        clean[s] = 0 if fault else clean[s] + 1
        if fault == "gap":
            seq[s] += rng.randint(1, 5)
            kinds = ["gap"]
        elif fault == "time_reversal":
            t, kinds = ts[s] - rng.randint(1, 5_000_000), ["time_reversal"]
        elif fault == "bad_value":
            kinds = ["bad_value"]
            if rng.random() < 0.5: p = -p
            else: size = 0
        line = f"{s},{seq[s]},{t},{'-' if p < 0 else ''}{abs(p) // 10_000}.{abs(p) % 10_000:04d},{size}"
        if fault == "malformed":
            bad = rng.choice([line.replace(".", "..", 1) if s != "BRK.B" else line + ",", line.rsplit(",", 1)[0], line + ",extra"])
            yield bad, ["malformed"]
            made += 1
            seq[s] -= 1  # a row nobody can read was never received
            continue
        if fault == "late":  # the next number arrives first
            seq[s] += 1
            yield f"{s},{seq[s]},{t},{p // 10_000}.{p % 10_000:04d},{size}", ["gap"]
            yield line, ["late"]
            made += 2
        else:
            yield line, kinds
            made += 1
            if fault == "duplicate":
                yield line, ["duplicate"]
                made += 1
        ts[s] = max(ts[s], t)


def write(path, truth, rows, seed=0, rate=0.01):
    with open(path, "w") as f, open(truth, "w", newline="") as g:
        f.write("symbol,seq,ts_ns,price,size\n")
        w = csv.writer(g)
        w.writerow(["row", "kind"])
        for n, (line, kinds) in enumerate(ticks(rows, seed, rate), 1):
            f.write(line + "\n")
            w.writerows((n, k) for k in kinds)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("out"); a.add_argument("truth"); a.add_argument("--rows", type=int, default=100_000)
    a.add_argument("--seed", type=int, default=0); a.add_argument("--rate", type=float, default=0.01)
    x = a.parse_args()
    write(x.out, x.truth, x.rows, x.seed, x.rate)
