from __future__ import annotations

from src.connectors.reports import strip_date_phrases


def test_strip_date_phrases_removes_month_and_day_only() -> None:
    # Regression: "...to august 10" was false-matching "Zone_10"/"...Sector_10..." via
    # plain token overlap with the place-matcher, purely because both contain "10" —
    # unrelated to the actual place named in the question ("zone 8").
    q = "show me the pressure trend for zone 8 from august 5 to august 10"

    stripped = strip_date_phrases(q)

    assert "5" not in stripped.split() and "10" not in stripped.split()
    assert "zone 8" in stripped  # the actual place reference is untouched


def test_strip_date_phrases_leaves_non_date_text_alone() -> None:
    assert strip_date_phrases("what is the pressure at zone 8") == "what is the pressure at zone 8"
