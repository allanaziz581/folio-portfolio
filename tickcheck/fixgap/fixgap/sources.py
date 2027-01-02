"""Gets the public files once, and writes down what was fetched, when, and its SHA-256."""
import concurrent.futures as cf
import datetime as dt
import hashlib
import html
import io
import json
import pathlib
import re
import ssl
import time
import urllib.error
import urllib.request
import zipfile

import certifi

ECB = "https://www.ecb.europa.eu"
RATES = ECB + "/stats/eurofxref/eurofxref-hist.zip"
LIST = ECB + "/press/govcdec/mopo/{year}/html/index_include.en.html"
FED = "https://www.federalreserve.gov/releases/h10/hist/dat00_{code}.htm"

# The Fed quotes some currencies as dollars per unit and the others as units per dollar.
SERIES = {
    "USD": ("eu", "usd_per_unit"),
    "JPY": ("ja", "unit_per_usd"),
    "GBP": ("uk", "usd_per_unit"),
    "CHF": ("sz", "unit_per_usd"),
    "CAD": ("ca", "unit_per_usd"),
    "SEK": ("sd", "unit_per_usd"),
    "NOK": ("no", "unit_per_usd"),
    "AUD": ("al", "usd_per_unit"),
}


def get(url, tries=4):
    request = urllib.request.Request(url, headers={"User-Agent": "fixgap/0.1"})
    for left in reversed(range(tries)):
        try:
            with urllib.request.urlopen(request, timeout=15, context=ssl.create_default_context(cafile=certifi.where())) as answer:
                return answer.read()
        except urllib.error.HTTPError:      # an answer, and not a yes: asking again changes nothing
            raise
        except OSError:
            if not left:
                raise
            time.sleep(2)


def decisions(page):
    """(date, address) of every entry titled "Monetary policy decisions" in one year's list, in any capitals."""
    entry = r'<dt isoDate="(\d{4}-\d\d-\d\d)">.*?<div class="title">\s*<a href="([^"]+)"[^>]*>\s*Monetary policy decisions\s*</a>'
    found = []
    for part in re.split(r"(?=<dt isoDate=)", page):
        if match := re.match(entry, part, re.S | re.I):
            found.append((match[1], match[2]))
    return found


def statement(page):
    """The words of one decision, without the site's menus."""
    body = re.search(r"<main.*?</main>", page, re.S)
    text = re.sub(r"<(script|style).*?</\1>", " ", body[0] if body else page, flags=re.S)
    text = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", text))).strip()
    return re.split(r"\bCONTACT\b|For media queries|\bRelated topics\b", text)[0].strip()


def fetch(folder, first_year=1999):
    folder = pathlib.Path(folder)
    (folder / "statements").mkdir(parents=True, exist_ok=True)
    log = {"fetched": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "files": {}}

    def keep(name, data, url):
        (folder / name).write_bytes(data)
        log["files"][name] = {"url": url, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}

    packed = get(RATES)
    keep("ecb.csv", zipfile.ZipFile(io.BytesIO(packed)).read("eurofxref-hist.csv"), RATES)
    for currency, (code, _) in SERIES.items():
        keep(f"fed_{currency}.htm", get(FED.format(code=code)), FED.format(code=code))

    days = []
    for year in range(first_year, dt.date.today().year + 1):
        try:
            days += decisions(get(LIST.format(year=year)).decode())
        except urllib.error.HTTPError as error:      # a new year has no list before its first decision
            if error.code != 404:
                raise
    days.sort()
    keep("decisions.json", json.dumps(days, indent=1).encode(), LIST)

    def read(item):
        day, address = item
        had = folder / "statements" / f"{day}.txt"      # a statement does not change once it is out
        return day, had.read_text() if had.exists() else statement(get(ECB + address).decode())

    with cf.ThreadPoolExecutor(4) as pool:
        for day, text in pool.map(read, [d for d in days if d[0] >= "2015"]):
            keep(f"statements/{day}.txt", text.encode(), LIST)
    (folder / "fetched.json").write_text(json.dumps(log, indent=1))
    return log


if __name__ == "__main__":
    import sys

    done = fetch(sys.argv[1] if len(sys.argv) > 1 else "data")
    print(f"{len(done['files'])} files, {sum(f['bytes'] for f in done['files'].values()) / 1e6:.1f} MB")
