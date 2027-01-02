"""Plain features from the words of an ECB decision."""
import re

MOVED = re.compile(r"decided to (raise|lower|increase|reduce|cut)\b[^.]{0,80}?(key ECB interest rates|interest rate|deposit facility)"
                   r"|interest rates?[^.]{0,160}?will be (increased|decreased|reduced|raised|lowered)", re.I)
TIGHT = r"\b(inflation|tight\w*|restrictive|raise\w*|increase\w*|hike\w*)\b"
LOOSE = r"\b(purchase\w*|accommodat\w*|support\w*|lower\w*|reinvest\w*|favourable)\b"


def features(text):
    words = len(re.findall(r"[A-Za-z]+", text))
    share = lambda pattern: 1000 * len(re.findall(pattern, text, re.I)) / max(words, 1)
    return dict(moved=bool(MOVED.search(text)), words=words, tight=share(TIGHT), loose=share(LOOSE))
