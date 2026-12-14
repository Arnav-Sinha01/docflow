"""Parse the dates receipts actually print. Day-first by default (India, Indonesia, Europe)."""

from __future__ import annotations

import re
from datetime import date

MONTHS = {
    m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)
}
MONTHS.update({"mei": 5, "agu": 8, "agt": 8, "okt": 10, "des": 12})  # Indonesian abbreviations


def _year(y: str) -> int:
    n = int(y)
    return n + 2000 if n < 100 else n


def parse_date(raw: str | None) -> date | None:
    if not raw:
        return None
    s = raw.strip().lower()
    try:
        if m := re.search(r"\b(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})\b", s):  # 2024-03-07
            return date(int(m[1]), int(m[2]), int(m[3]))
        if m := re.search(r"\b(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})\b", s):  # 07/03/2024, day first
            d, mo, y = int(m[1]), int(m[2]), _year(m[3])
            if mo > 12 and d <= 12:  # 03/27/2024 is unambiguously month-first
                d, mo = mo, d
            return date(y, mo, d)
        if m := re.search(r"\b(\d{1,2})[\s\-/.]*([a-z]{3})[a-z]*[\s\-/.,]*(\d{2,4})\b", s):  # 7 Mar 2024
            if m[2] in MONTHS:
                return date(_year(m[3]), MONTHS[m[2]], int(m[1]))
        if m := re.search(r"\b([a-z]{3})[a-z]*\s+(\d{1,2}),?\s+(\d{4})\b", s):  # March 7, 2024
            if m[1] in MONTHS:
                return date(int(m[3]), MONTHS[m[1]], int(m[2]))
    except ValueError:
        return None
    return None
