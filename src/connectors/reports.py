from __future__ import annotations

import re

# A report question virtually always names a date ("from august 5 to august 10"), and a
# bare day-of-month number can coincidentally token-match a zone/sector number in a
# completely unrelated place's name (e.g. "...to august 10" false-matching "Zone_10" or
# "...Sector_10..." — confirmed: "zone 8" alone correctly matches only Zone_08, but
# adding a date range pulled in every other zone whose name happened to contain "10").
# Stripped only for PLACE MATCHING — the SQL-writing LLM (see connectors.sql_agent)
# still sees the untouched original question and resolves the date itself.
_MONTH_DAY_RE = re.compile(
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"\s+\d{1,2}(?:st|nd|rd|th)?\b",
    re.IGNORECASE,
)


def strip_date_phrases(question: str) -> str:
    return _MONTH_DAY_RE.sub("", question)
