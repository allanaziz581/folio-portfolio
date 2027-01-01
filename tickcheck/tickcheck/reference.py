"""The same rules as the C++ program, written separately and plainly, to check one against the other."""
import re

NUMBER, PRICE = re.compile(r"-?\d+"), re.compile(r"(-?)(\d+)(?:\.(\d{1,4}))?")
LIMIT = 2**63


def parse(line):
    f = line.split(",")
    if len(f) != 5 or not f[0] or not all(NUMBER.fullmatch(f[i]) for i in (1, 2, 4)): return None
    m = PRICE.fullmatch(f[3])
    if not m: return None
    price = int(m[2] + (m[3] or "").ljust(4, "0")) * (-1 if m[1] else 1)
    row = f[0], int(f[1]), int(f[2]), price, int(f[4])
    return row if all(-LIMIT < v < LIMIT for v in row[3:]) and 0 <= row[1] < LIMIT and 0 <= row[2] < LIMIT else None


def audit(lines):
    """[(row, symbol, kind, detail)] for an iterable of lines without the header."""
    last, out = {}, []
    for n, line in enumerate(lines, 1):
        r = parse(line)
        if r is None:
            out.append((n, "", "malformed", 0))
            continue
        symbol, seq, ts, price, size = r
        if price <= 0 or size <= 0: out.append((n, symbol, "bad_value", 0))
        if symbol not in last:
            last[symbol] = (seq, ts)
            continue
        seen, clock = last[symbol]
        if seq == seen: out.append((n, symbol, "duplicate", seq)); continue
        if seq < seen: out.append((n, symbol, "late", seen - seq)); continue
        if seq > seen + 1: out.append((n, symbol, "gap", seq - seen - 1))
        if ts < clock: out.append((n, symbol, "time_reversal", clock - ts))
        last[symbol] = (seq, max(clock, ts))
    return out
