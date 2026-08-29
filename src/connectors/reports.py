from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date

import psycopg2

from src.config import settings
from src.connectors.live_data import DevicePoint, PlaceDevices
from src.crypto import decrypt
from src.db import connect
from src.llm_client import LLMClient

# Shared by every ULB — unlike live-data's per-ULB Redis prefix, historical reports all
# live in one Postgres database regardless of place/device. Only CTC device ids are
# populated in it today; a Puri/BBSR device simply returns no rows, handled the same as
# any other "no report data for this device" case (see fetch_report_data).
REPORT_DB_NAME = "watco_stream_db"
# Confirmed live against the real DB (2026-08-29): the old per-metric tables
# (pressure_5min, flow_hourly, totalizer_daily, ...) are gone. The schema is now one
# table per device type per granularity (inlet_5min, inlet_hourly, outlet_5min,
# outlet_hourly), each row holding every sensor's JSONB {"HH:MM": value} bucket for one
# device_id/pid/metric_date — device type is which table a row lives in, not a `type`
# column, and there is no daily/monthly rollup at all anymore.
INLET_METRICS = ("pressure", "flow", "totalizer", "level")
OUTLET_METRICS = ("pressure", "flow", "totalizer", "chlorine", "m_flow", "m_totalizer")
REPORT_METRICS = tuple(dict.fromkeys(INLET_METRICS + OUTLET_METRICS))
REPORT_GRANULARITIES = ("5min", "hourly")


def _metrics_for(device_type: str) -> tuple[str, ...]:
    """Which sensor columns exist for this device type — level is inlet-only,
    chlorine/m_flow/m_totalizer are outlet-only. Used both to fan out "all" and to skip
    a specific metric that doesn't apply to a given point's device type."""
    return INLET_METRICS if device_type == "inlet" else OUTLET_METRICS


REPORT_WINDOW_SYSTEM_PROMPT = (
    "Given a question about a historical/aggregated sensor report and today's date, "
    "extract the time window it's asking about. Reply with exactly 4 lines, nothing "
    "else:\n"
    "Line 1: metric — one of pressure, flow, totalizer, level, chlorine, m_flow, "
    "m_totalizer, or all (if the question doesn't name one specifically). level only "
    "exists for an inlet; chlorine/m_flow/m_totalizer only for an outlet — 'all' means "
    "whichever of these the matched device actually has.\n"
    "Line 2: granularity — one of 5min, hourly. There is no daily or monthly rollup "
    "table anymore.\n"
    "  - 5min: the question is phrased in minutes (\"last 10 minutes\", \"last half hour\").\n"
    "  - hourly: everything else — a number of hours, a single day, a range of days, a "
    "week, or a month — read and summarized from the hourly buckets.\n"
    "Line 3: start_date — YYYY-MM-DD, the first calendar day the window covers "
    "(inclusive). For an hour/minute-scale window, this is still just the day it falls "
    "on — exact minute/hour filtering happens later from the fetched data, not here.\n"
    "Line 4: end_date — YYYY-MM-DD, the last calendar day the window covers (inclusive). "
    "Same as start_date for a single day or a sub-day window.\n"
    "Never explain, never add extra lines, never use any other date format."
)

# A report question virtually always names a date ("from august 5 to august 10"), and a
# bare day-of-month number can coincidentally token-match a zone/sector number in a
# completely unrelated place's name (e.g. "...to august 10" false-matching "Zone_10" or
# "...Sector_10..." — confirmed: "zone 8" alone correctly matches only Zone_08, but
# adding a date range pulled in every other zone whose name happened to contain "10").
# Stripped only for PLACE MATCHING — window resolution and the final narration still see
# the untouched original question.
_MONTH_DAY_RE = re.compile(
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"\s+\d{1,2}(?:st|nd|rd|th)?\b",
    re.IGNORECASE,
)


def strip_date_phrases(question: str) -> str:
    return _MONTH_DAY_RE.sub("", question)


@dataclass
class ReportWindow:
    metric: str  # one of REPORT_METRICS, or "all"
    granularity: str  # "5min" | "hourly"
    start_date: date
    end_date: date  # inclusive


class ReportWindowResolver:
    """One cheap bulk-LLM call that turns a report question's natural-language time
    reference ("yesterday", "last 10 minutes", "this month") into a concrete window —
    see ReportWindow. Deliberately does NOT try to compute exact minute/hour slicing
    itself (see REPORT_WINDOW_SYSTEM_PROMPT); it only picks which table(s) to open and
    which calendar days to fetch. The final answer LLM, given the full fetched buckets
    plus the original question, decides which subset actually answers it — same
    fetch-everything-relevant/let-the-LLM-narrow-it pattern as live_data.py."""

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def resolve(self, question: str, today: date) -> ReportWindow | None:
        prompt = f"Today's date is {today.isoformat()}.\n\nQuestion: {question}"
        try:
            reply = self.llm.complete(prompt, system=REPORT_WINDOW_SYSTEM_PROMPT).strip()
        except RuntimeError:
            return None
        lines = [line.strip() for line in reply.splitlines() if line.strip()]
        if len(lines) < 4:
            return None
        metric = lines[0].lower()
        granularity = lines[1].lower()
        if metric not in REPORT_METRICS and metric != "all":
            return None
        if granularity not in REPORT_GRANULARITIES:
            return None
        try:
            start = date.fromisoformat(lines[2])
            end = date.fromisoformat(lines[3])
        except ValueError:
            return None
        if end < start:
            start, end = end, start
        return ReportWindow(metric=metric, granularity=granularity, start_date=start, end_date=end)


def _space_postgres_connector(space_id: str) -> dict | None:
    """The first Postgres connector configured for this space, or None — same contract
    as live_data._space_redis_connector. Its stored `database` is whatever the space's
    core-data DB is (e.g. ctc_core_db); reports live in a different, fixed database on
    the same server, so REPORT_DB_NAME is used instead, not connector['database']."""
    with connect(settings.db_path) as conn:
        row = conn.execute(
            "SELECT host, port, username, encrypted_password, ssl "
            "FROM connectors WHERE space_id=? AND kind='postgres' ORDER BY created_at LIMIT 1",
            (space_id,),
        ).fetchone()
    return dict(row) if row else None


def _pg_connect(connector: dict):
    password = decrypt(connector["encrypted_password"], settings.connector_encryption_key)
    return psycopg2.connect(
        host=connector["host"], port=connector["port"], dbname=REPORT_DB_NAME,
        user=connector["username"], password=password,
        sslmode="require" if connector["ssl"] else "prefer", connect_timeout=5,
    )


@dataclass
class PointReport:
    point: DevicePoint
    metric: str
    # {date_str: {"HH:MM": value}}, one entry per day in range. Empty dict means no rows
    # at all for this point/metric (including a metric that doesn't apply to this
    # point's device type, e.g. "level" on an outlet).
    values: dict


def fetch_report_data(
    space_id: str, points: list[DevicePoint], window: ReportWindow
) -> list[PointReport] | None:
    """Fetches every requested metric for every point over the window. Returns None
    (never raises) when there's no Postgres connector configured for the space — the
    caller falls back to a normal answer, same contract as live_data.fetch_live_readings.
    A point/metric with zero matching rows still gets a PointReport with empty `values`
    (not omitted) so build_report_context can say so honestly rather than silently
    dropping it."""
    connector = _space_postgres_connector(space_id)
    if connector is None:
        return None

    reports: list[PointReport] = []
    conn = None
    try:
        conn = _pg_connect(connector)
        cur = conn.cursor()
        for point in points:
            metrics = _metrics_for(point.device_type) if window.metric == "all" else (window.metric,)
            for metric in metrics:
                reports.append(_fetch_one(cur, point, metric, window))
    except Exception:
        return None
    finally:
        if conn is not None:
            conn.close()
    return reports


def _fetch_one(cur, point: DevicePoint, metric: str, window: ReportWindow) -> PointReport:
    if metric not in _metrics_for(point.device_type):
        # e.g. "level" asked of an outlet, or "chlorine" asked of an inlet — no such
        # column on this device type's table, same as any other no-data case.
        return PointReport(point=point, metric=metric, values={})
    table = f"{point.device_type}_{window.granularity}"
    cur.execute(
        f"SELECT metric_date, {metric} FROM {table} "  # noqa: S608 (table/column from a closed whitelist — device_type/granularity/metric)
        "WHERE device_id=%s AND pid=%s AND metric_date BETWEEN %s AND %s "
        "ORDER BY metric_date",
        (point.device_id, point.pid, window.start_date, window.end_date),
    )
    values = {d.isoformat(): vj for d, vj in cur.fetchall()}
    return PointReport(point=point, metric=metric, values=values)


def build_report_context(
    places: list[PlaceDevices], window: ReportWindow, reports: list[PointReport]
) -> str:
    """The already-fetched, human-readable context handed to the generation LLM —
    mirrors live_data.build_live_data_context's shape/purpose exactly. `reports` is
    matched back to each place's points by (device_id, pid, device_type, metric).

    "No data" is decided from the FLATTENED values, not the raw `report.values` dict —
    a sensor that logged a day but zero actual readings for it comes back as
    {"2026-08-27": {}}, a non-empty outer dict wrapping an empty inner one, which reads
    as truthy even though there's nothing to show (confirmed live)."""
    by_point: dict[tuple[str, str, str, str], PointReport] = {
        (r.point.device_id, r.point.pid, r.point.device_type, r.metric): r for r in reports
    }
    window_label = (
        window.start_date.isoformat()
        if window.start_date == window.end_date
        else f"{window.start_date.isoformat()} to {window.end_date.isoformat()}"
    )
    sections = [f"Requested window: {window_label} ({window.granularity} granularity)."]
    for place in places:
        lines = [f"Place: {place.place_name}"]
        for p in place.points:
            label = f"{p.location} ({p.device_type})"
            metrics = _metrics_for(p.device_type) if window.metric == "all" else (window.metric,)
            for metric in metrics:
                report = by_point.get((p.device_id, p.pid, p.device_type, metric))
                flat = _point_values_flat(report) if report is not None else {}
                if not flat:
                    lines.append(f"- {label} {metric}: no report data available")
                    continue
                lines.append(f"- {label} {metric}: {json.dumps(report.values)}")
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def infer_chart_kind(question: str) -> str:
    q = question.lower()
    return "bar" if ("bar chart" in q or "bar graph" in q) else "trend"


def _point_values_flat(report: PointReport) -> dict[str, float]:
    """Flattens {day: {"HH:MM": value}} into one {label: value} dict — a label combines
    the day and the intraday bucket ("2026-08-05 14:00") since each is its own real data
    point. `val` is never anything but a dict now (only 5min/hourly granularities exist),
    but the isinstance guard costs nothing and keeps this safe if that ever changes."""
    flat: dict[str, float] = {}
    for key, val in report.values.items():
        if isinstance(val, dict):
            for sub_key, sub_val in val.items():
                flat[f"{key} {sub_key}"] = sub_val
        else:
            flat[key] = val
    return flat


def _report_entries(
    matches: list[PlaceDevices], reports: list[PointReport], window: ReportWindow
) -> tuple[list[tuple[str, dict[str, float]]], list[str]]:
    """One (label, flat_values) pair per matched point/metric that has real data, plus
    the labels of every matched point/metric that doesn't — label is prefixed with the
    place name whenever more than one place is matched, since two different places
    routinely share a sub-place name (both commonly have one called "ESR"), and without
    the prefix there'd be no way to tell which place a given row/series belongs to.

    "Has real data" is decided from the FLATTENED values, not `report.values` itself —
    see build_report_context's docstring for why a sensor with zero actual readings for
    a logged day isn't caught by a plain truthiness check on the raw dict. Confirmed
    live: an entry like that isn't just wrong on its own row — build_report_block
    intersects every entry's keys to find the chart's shared category axis, so one
    all-empty entry silently zeroed out the categories for every OTHER entry too,
    dropping the chart entirely even though the rest of the data was fine."""
    multi_place = len(matches) > 1
    by_point = {(r.point.device_id, r.point.pid, r.point.device_type, r.metric): r for r in reports}
    entries: list[tuple[str, dict[str, float]]] = []
    missing: list[str] = []
    for place in matches:
        for p in place.points:
            metrics = _metrics_for(p.device_type) if window.metric == "all" else (window.metric,)
            for metric in metrics:
                label = f"{place.place_name} — {p.location} ({p.device_type})" if multi_place else f"{p.location} ({p.device_type})"
                if len(metrics) > 1:
                    label = f"{label} [{metric}]"
                report = by_point.get((p.device_id, p.pid, p.device_type, metric))
                flat = _point_values_flat(report) if report is not None else {}
                if not flat:
                    missing.append(label)
                    continue
                entries.append((label, flat))
    return entries, missing


def build_report_block(
    matches: list[PlaceDevices], reports: list[PointReport], window: ReportWindow, chart_kind: str,
) -> tuple[str, dict | None, dict | None]:
    """Builds the answer text and ```table``` JSON directly from the already-fetched
    data instead of asking an LLM to format it — removes the two failure modes observed
    doing that: malformed JSON on a long multi-series array, and the model sometimes
    omitting the block entirely despite real data existing even after a retry (confirmed
    live, repeatedly — not a one-off).

    Also builds a ```chart``` alongside the table whenever the entries share an x-axis
    point to plot, instead of only one or the other depending on a guessed wants_chart —
    the frontend renders both together with a table/graph toggle (ChartTableToggle),
    so there's no question phrasing this needs to get right anymore. Returns (text,
    table, chart) — chart is None only when there's no shared axis to plot at all (e.g.
    reports for different points that share no common bucket) or when nothing has data,
    in which case text is the sole answer and table is also None."""
    multi_place = len(matches) > 1
    entries, missing = _report_entries(matches, reports, window)
    if not entries:
        return "No report data is available for any of the requested places and sub-places for this window.", None, None
    text = f"No report data available for: {', '.join(missing)}." if missing else ""

    all_keys = sorted({k for _label, values in entries for k in values})
    if len(all_keys) <= 1:
        key = all_keys[0] if all_keys else None
        columns = ["Place", "Sub-place", "Value"] if multi_place else ["Sub-place", "Value"]
        rows = []
        for label, values in entries:
            value = values.get(key) if key else None
            if value is None:
                continue
            if multi_place:
                place_part, sub_part = label.split(" — ", 1)
                rows.append([place_part, sub_part, round(value, 4)])
            else:
                rows.append([label, round(value, 4)])
        table = {"columns": columns, "rows": rows}
    else:
        columns = ["Sub-place", *all_keys]
        rows = [
            [label, *[round(values[k], 4) if k in values else "" for k in all_keys]]
            for label, values in entries
        ]
        table = {"columns": columns, "rows": rows}

    # Chart series must be equal-length and all-numeric (see ChartParser._validate) —
    # restrict categories to ones every included series actually has a value for, so
    # there's never a null/placeholder to invent.
    shared_keys: set[str] | None = None
    for _label, values in entries:
        shared_keys = set(values) if shared_keys is None else shared_keys & set(values)
    categories = sorted(shared_keys or set())
    chart = None
    if categories:
        series = [{"name": label, "values": [round(values[k], 4) for k in categories]} for label, values in entries]
        title_metric = window.metric if window.metric != "all" else "Report"
        title = f"{title_metric.capitalize()} — {', '.join(p.place_name for p in matches)}"
        chart = {"title": title, "kind": chart_kind, "categories": categories, "series": series}

    return text, table, chart
