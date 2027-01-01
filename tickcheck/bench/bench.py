"""Measure accuracy, speed, memory and what faulty rows do to a result. Writes RESULTS.md."""
import collections, csv, os, pathlib, platform, resource, statistics as st, subprocess, sys, tempfile, time

from tickcheck import features, generate, reference

ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN = ROOT / "build/tickcheck"


def timed(path, runs):
    """Seconds for each run, and the largest resident memory in MB."""
    secs, mem = [], 0
    for _ in range(runs):
        t = time.perf_counter()
        p = subprocess.Popen([BIN, path], stdout=subprocess.DEVNULL)
        _, status, use = os.wait4(p.pid, 0)
        secs.append(time.perf_counter() - t)
        assert status == 0
        mem = max(mem, use.ru_maxrss / (2**20 if sys.platform == "darwin" else 2**10))
    return secs, mem


def main():
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip() if sys.platform == "darwin" else platform.processor() or platform.machine()
    out = [f"# Measured results\n\n{chip}, {platform.system()} {platform.release()}, Python {platform.python_version()}, C++ built with -O3 by CMake's Release type. Made by `uv run python bench/bench.py`.\n"]
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        hit, missed, false = collections.Counter(), collections.Counter(), collections.Counter()
        for seed in range(100, 110):
            generate.write(d / "x.csv", d / "t.csv", 50_000, seed, 0.02)
            subprocess.run([BIN, d / "x.csv", "--issues", d / "o.csv"], check=True, stdout=subprocess.DEVNULL)
            t, o = ({(r["row"], r["kind"]) for r in csv.DictReader(open(d / f))} for f in ("t.csv", "o.csv"))
            for _, k in t & o: hit[k] += 1
            for _, k in t - o: missed[k] += 1
            for _, k in o - t: false[k] += 1
        out.append("## Accuracy\n\nTen generated files of 50,000 rows, 2% of rows faulty, seeds 100 to 109. The faults are planted by rule, so this shows the rules work as written; it does not say how common such faults are in real data.\n\n| Fault | Planted | Found | Missed | False alarms |\n|---|---|---|---|---|")
        out += [f"| {k} | {hit[k] + missed[k]:,} | {hit[k]:,} | {missed[k]} | {false[k]} |" for k in sorted(hit | missed | false)]
        out.append("\n## Speed and memory\n\n| Rows | File | Median time | Rows a second | Peak memory |\n|---|---|---|---|---|")
        for n, runs in ((100_000, 15), (1_000_000, 15), (5_000_000, 7)):
            p = d / f"{n}.csv"
            generate.write(p, d / "t.csv", n, 1, 0.01)
            s, m = timed(p, runs)
            out.append(f"| {n:,} | {p.stat().st_size / 1e6:.0f} MB | {st.median(s) * 1000:.0f} ms | {n / st.median(s) / 1e6:.1f} million | {m:.1f} MB |")
        lines = (d / "1000000.csv").read_text().splitlines()[1:]
        t = time.perf_counter(); reference.audit(lines); py = time.perf_counter() - t
        cc = st.median(timed(d / "1000000.csv", 15)[0])
        out.append(f"\nOn the same million rows the plain Python version takes {py:.2f} s with the file already in memory, against {cc * 1000:.0f} ms for the C++ program including reading the file: {py / cc:.0f} times as long.")
        lines = (d / "100000.csv").read_text().splitlines()[1:]
        raw, good = features.with_pandas(features.frame(lines)), features.with_pandas(features.frame(features.clean(lines)))
        j = raw.merge(good, on=["symbol", "ts"], suffixes=("_raw", "_clean"))
        out.append(f"\n## What faulty rows would have done\n\n100,000 rows with 1% faulty, {len(good):,} one-minute bars, computed before and after cleaning.\n\n| | Before cleaning | After cleaning |\n|---|---|---|")
        out.append(f"| Bars with a negative closing price | {(raw['close'] < 0).sum()} | {(good['close'] < 0).sum()} |")
        out.append(f"| Largest 10-minute volatility of returns | {raw['vol'].max():.4f} | {good['vol'].max():.4f} |")
        out.append(f"| Median 10-minute volatility of returns | {raw['vol'].median():.6f} | {good['vol'].median():.6f} |")
        out.append(f"\n{(j['volume_raw'] != j['volume_clean']).mean() * 100:.0f}% of bars had a different volume after cleaning.")
    (ROOT / "RESULTS.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


main()
