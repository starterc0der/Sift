from __future__ import annotations

import json
import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal

import psycopg2
import sqlglot
from sqlglot import exp

from src.config import settings
from src.connectors.live_data import PlaceDevices
from src.crypto import decrypt
from src.db import connect
from src.llm_client import LLMClient

# Generic-schema report answering for a connector whose tables aren't known ahead of
# time — the only report path now (see Pipeline._try_report_answer); there's no more
# hardcoded per-org table/column list to fall back to. A space's connector needs a
# schema_doc set for this to do anything; one with none configured gets None back
# immediately and falls through to a normal chunk-grounded answer.
#
# Pipeline: run_sql_agent is the entry point. generate_sql (LLM) writes one SELECT;
# validate_sql (sqlglot, no LLM) checks it against the connector's REAL introspected
# schema before anything touches the DB; execute_sql runs it read-only, capped and
# timed-out; a failure at either step feeds the error back to generate_sql for one
# bounded retry (SQL_MAX_ATTEMPTS). Every attempt is recorded on SqlAgentTrace so a
# caller can show exactly what was generated, why it passed/failed, and what changed on
# retry — never raises; a total failure comes back as (None, None, trace-with-.error).

logger = logging.getLogger(__name__)

SQL_MAX_ATTEMPTS = 2
SQL_STATEMENT_TIMEOUT_MS = 10_000
SQL_ROW_LIMIT = 2000


@dataclass
class SqlAttemptTrace:
    attempt: int
    sql: str  # exactly what the LLM returned, before any LIMIT injection
    validation_ok: bool
    validation_reason: str  # empty on success; the reason string fed back into the next attempt otherwise
    execution_error: str | None = None  # set only when validation passed but the DB itself rejected it


@dataclass
class ChartDetectionTrace:
    method: str  # "simple" | "clever" | "none"
    axis_column: str | None = None
    series_columns: list[str] = field(default_factory=list)
    reasoning: str = ""  # the raw LLM reply — only ever set for method="clever"


@dataclass
class SqlAgentTrace:
    question: str
    schema_doc_chars: int
    attempts: list[SqlAttemptTrace] = field(default_factory=list)
    final_sql: str | None = None
    columns: list[str] = field(default_factory=list)
    row_count: int = 0
    table: dict | None = None  # exactly what was fetched from the DB — lets a caller verify the answer's data independent of the LLM
    chart_detection: ChartDetectionTrace | None = None
    error: str | None = None  # set only when every attempt failed (no table/chart at all)


# ---------------------------------------------------------------------------
# Connector plumbing — queries whatever database the connector itself names
# (connectors.database), since that's the whole point: a different org's connector can
# point anywhere, and this never assumes a fixed database name. Public (no leading
# underscore) because Pipeline._try_report_answer needs to look the connector up itself
# before deciding whether schema_doc is even set, not just call one all-in-one fetch
# function.
# ---------------------------------------------------------------------------


def space_postgres_connector(space_id: str) -> dict | None:
    with connect(settings.db_path) as conn:
        row = conn.execute(
            "SELECT id, host, port, database, username, encrypted_password, ssl, "
            "schema_doc, schema_introspected FROM connectors "
            "WHERE space_id=? AND kind='postgres' ORDER BY created_at LIMIT 1",
            (space_id,),
        ).fetchone()
    return dict(row) if row else None


def _pg_connect(connector: dict):
    password = decrypt(connector["encrypted_password"], settings.connector_encryption_key)
    return psycopg2.connect(
        host=connector["host"], port=connector["port"], dbname=connector["database"],
        user=connector["username"], password=password,
        sslmode="require" if connector["ssl"] else "prefer", connect_timeout=5,
    )


def introspect_schema(conn) -> dict[str, dict[str, str]]:
    """Live {table: {column: pg_type}} for every table this connector's role can see in
    the public schema — the ground truth validate_sql checks generated SQL against,
    independent of whatever the user's schema_doc claims (which can drift out of date)."""
    cur = conn.cursor()
    cur.execute(
        "SELECT table_name, column_name, data_type FROM information_schema.columns "
        "WHERE table_schema = 'public' ORDER BY table_name, ordinal_position"
    )
    schema: dict[str, dict[str, str]] = {}
    for table, column, dtype in cur.fetchall():
        schema.setdefault(table, {})[column] = dtype
    return schema


def refresh_schema_introspection(connector_id: str) -> dict[str, dict[str, str]] | None:
    """Re-reads the real schema and stores it on the connector row — call whenever a
    postgres connector is created/edited, and optionally on a TTL, so a table renamed or
    dropped on the org's side doesn't leave validate_sql checking against a stale schema.
    Returns None (never raises) on any connection failure, same contract as the rest of
    this module."""
    with connect(settings.db_path) as db:
        row = db.execute(
            "SELECT host, port, database, username, encrypted_password, ssl "
            "FROM connectors WHERE id=? AND kind='postgres'",
            (connector_id,),
        ).fetchone()
    if row is None:
        return None
    connector = dict(row)
    conn = None
    try:
        conn = _pg_connect(connector)
        schema = introspect_schema(conn)
    except Exception:
        return None
    finally:
        if conn is not None:
            conn.close()
    with connect(settings.db_path) as db:
        db.execute(
            "UPDATE connectors SET schema_introspected=? WHERE id=?",
            (json.dumps(schema), connector_id),
        )
    return schema


# ---------------------------------------------------------------------------
# Step 3 — SQL generation (the only LLM call that writes SQL)
# ---------------------------------------------------------------------------

SQL_GENERATION_SYSTEM_PROMPT = (
    "You write exactly one read-only PostgreSQL query to answer a question, given a "
    "description of the database's tables/columns below.\n"
    "\n"
    "Rules:\n"
    "1. Output ONLY the SQL statement — no prose, no markdown fences, no explanation.\n"
    "2. Exactly one SELECT statement (a UNION of SELECTs is fine). Never write INSERT, "
    "UPDATE, DELETE, DROP, ALTER, or anything else that changes data or schema — "
    "including inside a WITH clause.\n"
    "3. Use only tables and columns that are actually described below — never invent a "
    "name that isn't listed, even if it seems like it should exist.\n"
    "4. Literal values (dates, ids, names) are fine to write directly in the SQL.\n"
    "5. Include a LIMIT unless the question clearly wants a single aggregate value (a "
    "bare COUNT/SUM/AVG with no GROUP BY, for example).\n"
    "6. If matched place/device data is given below, it names the REAL device_id/pid "
    "for whatever place the question refers to — filter on those exact values instead "
    "of guessing an id from the place name yourself. When more than one device/pid is "
    "listed, also include the identifying column(s) in the SELECT list so each result "
    "row can be told apart — never return only the values with no way to tell which "
    "point they belong to.\n"
    "7. Never select a JSON/JSONB column raw as a result column unless the question "
    "genuinely wants the whole object — the schema description below says which columns "
    "are JSON/JSONB and how their keys are shaped; extract one key (col->>'key') or "
    "expand every key into its own row (jsonb_each_text(col)) so each result column is "
    "always a plain scalar the answer can actually display.\n"
    "8. If the question asks for a general/full data report, or names 'all sensors'/"
    "'every metric' rather than one specific metric, select EVERY metric column the "
    "matched table actually has (per the schema description) — never silently narrow it "
    "down to just some of them. A metric that turns out null/empty for this row is still "
    "worth including in the SELECT list; it just reads as no data, which is a real "
    "answer, not a reason to leave the column out of the query.\n"
    "9. If the schema description below documents a catalog/lookup table for resolving "
    "a device/sensor's real human-readable name (and how to join it), and this query's "
    "own WHERE clause could match more than one device/sensor for the place in "
    "question, you MUST include that join and select the real name column — this is "
    "not optional and not limited to questions that explicitly ask for it. A result "
    "identifying multiple devices only by their internal id/code, with no real name "
    "anywhere in it, is wrong, not just less readable.\n"
    "\n"
    "Database schema:\n{schema_doc}\n"
    "{place_section}"
)

_FENCE_RE = re.compile(r"^```(?:sql)?\s*\n?(.*?)\n?```$", re.DOTALL)


def _strip_fences(text: str) -> str:
    """The model sometimes wraps its answer in a ```sql fence despite rule 1 telling it
    not to — same tolerance pattern as live_data.TABLE_PATTERN accepting ```json."""
    m = _FENCE_RE.match(text.strip())
    return m.group(1).strip() if m else text.strip()


def generate_sql(
    llm: LLMClient, question: str, schema_doc: str, *, place_context: str = "", error_feedback: dict | None = None
) -> str:
    prompt = f"Question: {question}"
    if error_feedback:
        prompt += (
            f"\n\nYour previous attempt was:\n{error_feedback['sql']}\n\n"
            f"It failed: {error_feedback['reason']}\n\nWrite a corrected statement."
        )
    place_section = f"\n{place_context}\n" if place_context else ""
    system = SQL_GENERATION_SYSTEM_PROMPT.format(schema_doc=schema_doc, place_section=place_section)
    return _strip_fences(llm.complete(prompt, system=system))


# ---------------------------------------------------------------------------
# Step 4 — validation (deterministic, no LLM — a parser is the actual trust boundary,
# not a model checking its own output)
# ---------------------------------------------------------------------------

# Matched by node CLASS NAME rather than referencing sqlglot's exp.* attributes directly,
# so this stays correct even if a name doesn't exist in the installed sqlglot version
# (an AttributeError here would be an import-time crash, not a graceful rejection).
_FORBIDDEN_EXPR_NAMES = {
    "Insert", "Update", "Delete", "Drop", "Create", "Alter", "TruncateTable", "Truncate",
    "Grant", "Revoke", "Copy", "Command",
}


def _find_forbidden(stmt: exp.Expression) -> str | None:
    """Walks the WHOLE tree, not just the top-level statement type — catches a
    data-modifying CTE (WITH t AS (INSERT ... RETURNING ...) SELECT ...), whose
    top-level node is a harmless-looking Select even though it writes."""
    for node in stmt.find_all(exp.Expression):
        name = type(node).__name__
        if name in _FORBIDDEN_EXPR_NAMES:
            return name
    return None


def validate_sql(sql: str, schema: dict[str, dict[str, str]]) -> tuple[bool, str, str | None]:
    """Returns (ok, reason, safe_sql). reason is empty on success; on failure it's fed
    straight back into generate_sql as the thing to fix. safe_sql is the same statement
    with a LIMIT injected if the model didn't include one — never a rewrite of anything
    else. Deliberately conservative: reject anything this check can't positively confirm
    safe, rather than trying to allow everything read-only."""
    try:
        statements = [s for s in sqlglot.parse(sql, read="postgres") if s is not None]
    except Exception as exc:
        return False, f"SQL failed to parse: {exc}", None
    if len(statements) != 1:
        return False, f"Expected exactly one SQL statement, got {len(statements)}.", None
    stmt = statements[0]
    if not isinstance(stmt, (exp.Select, exp.Union)):
        return False, f"Only a single SELECT statement is allowed, got {type(stmt).__name__}.", None

    forbidden = _find_forbidden(stmt)
    if forbidden:
        return False, f"{forbidden} is not allowed — read-only queries only.", None

    cte_names = {c.alias_or_name.lower() for c in stmt.find_all(exp.CTE) if c.alias_or_name}
    known_tables = {t.lower() for t in schema}
    referenced_tables = {t.name.lower() for t in stmt.find_all(exp.Table) if t.name} - cte_names
    unknown_tables = referenced_tables - known_tables
    if unknown_tables:
        return False, (
            f"Unknown table(s): {', '.join(sorted(unknown_tables))}. "
            f"Known tables: {', '.join(sorted(known_tables))}."
        ), None

    # ponytail: a query-wide union of every referenced real table's columns, not
    # resolved per-table through joins/aliases (that needs sqlglot's optimizer.qualify
    # wired to the real schema — a bigger lift than v1 needs). Catches the actual common
    # failure (a hallucinated column name), not a real column used against the wrong
    # table in a join; tighten if that shows up as a real case.
    known_columns = {col.lower() for t in referenced_tables for col in schema.get(t, {})}
    # An explicit "AS x" in the SELECT list makes "x" a legitimate reference elsewhere in
    # the query (ORDER BY/HAVING/GROUP BY an output alias) even though it's not a real
    # table column — only actual exp.Alias nodes count here, NOT a bare unaliased column
    # (e.g. plain `SELECT made_up_col`), which must still be checked as a real column;
    # alias_or_name falls back to a bare column's own name, which would otherwise make
    # every unaliased SELECT column trivially validate against itself.
    #
    # Collected from EVERY nested SELECT (find_all(exp.Select)), not just the outermost
    # statement — confirmed live: a query wrapping the report in `FROM (SELECT ... AS
    # time_key ...) sub` to broadcast a value with a window function referenced
    # `sub.time_key` in the outer SELECT, and time_key (only ever defined inside the
    # subquery) was rejected as an unknown column since the old check only looked at
    # stmt.selects, the outer statement's own list. Same "query-wide union, not
    # per-scope resolution" simplification as known_columns above — a real column used
    # against the wrong table/scope still isn't caught, only a genuinely made-up name is.
    output_names = {
        e.alias_or_name.lower()
        for select in stmt.find_all(exp.Select)
        for e in (select.selects or [])
        if isinstance(e, exp.Alias) and e.alias_or_name
    }
    # A FROM-clause alias on a set-returning function (e.g. `jsonb_object_keys(pressure)
    # AS k`, `jsonb_each_text(pressure) AS b`) is a real, safe reference to that
    # function's own output — not a hallucinated schema column — but sqlglot represents
    # it as an exp.Table whose .name is empty and .alias is the bare name ("k"), and
    # referencing that alias directly (SELECT k FROM ... AS k) is completely valid
    # Postgres. Confirmed live: the schema doc's own worked example for this exact
    # pattern was rejected as "Unknown column(s): k" before this. key/value are
    # jsonb_each(_text)'s own fixed output column names (as in `b.key`/`b.value`),
    # always safe regardless of alias since they never come from the real schema.
    from_aliases = {t.alias.lower() for t in stmt.find_all(exp.Table) if t.alias}
    referenced_columns = {c.name.lower() for c in stmt.find_all(exp.Column) if c.name}
    unknown_columns = referenced_columns - known_columns - output_names - from_aliases - {"key", "value"}
    if unknown_columns:
        return False, f"Unknown column(s): {', '.join(sorted(unknown_columns))}.", None

    limited = stmt if stmt.args.get("limit") else stmt.limit(SQL_ROW_LIMIT)
    return True, "", limited.sql(dialect="postgres")


# ---------------------------------------------------------------------------
# Step 5 — execution (read-only connection, capped, timed out)
# ---------------------------------------------------------------------------


def _round_floats(value: object) -> object:
    """Recurses into a raw JSONB dict/list so its own numbers get the same 2-decimal
    treatment as every other numeric value — json.dumps alone wouldn't touch them,
    they're nested inside the object, not a top-level row value _serialize sees."""
    if isinstance(value, float):
        return round(value, 2)
    if isinstance(value, dict):
        return {k: _round_floats(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_round_floats(v) for v in value]
    return value


def _serialize(value: object) -> object:
    if isinstance(value, Decimal):
        value = float(value)
    if isinstance(value, float):
        return round(value, 2)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, (dict, list)):
        # A JSON/JSONB column selected raw (rule 7 in SQL_GENERATION_SYSTEM_PROMPT tells
        # the model not to, but that's a request, not a guarantee) comes back from
        # psycopg2 as a real dict/list — confirmed live: left as-is, the frontend table
        # renders it as the literal string "[object Object]" (JS's default toString on
        # a plain object), not an error, so this was silently shipping unreadable cells
        # instead of failing loudly. A compact JSON string is always at least readable.
        return json.dumps(_round_floats(value))
    return value


def execute_sql(conn, sql: str) -> tuple[list[str], list[list]]:
    cur = conn.cursor()
    cur.execute(f"SET statement_timeout = {SQL_STATEMENT_TIMEOUT_MS}")
    cur.execute("SET TRANSACTION READ ONLY")  # defense in depth even though the connector's own role should already be read-only
    cur.execute(sql)
    columns = [d[0] for d in cur.description] if cur.description else []
    rows = [list(r) for r in cur.fetchall()]
    return columns, rows


# ---------------------------------------------------------------------------
# Step 7 — chart detection: simple type-shape rule first, LLM fallback only when the
# simple rule can't confidently pick one axis column.
# ---------------------------------------------------------------------------


def _device_group_cols(columns: list[str]) -> list[str]:
    """Every identity column a result actually has, in a fixed order. pid alone isn't
    always enough to tell two devices apart — confirmed live, the SAME pid can be
    reused by an inlet AND an outlet sharing one device_id (a physical controller with
    several logical sub-devices) — so device_type joins the key whenever it's there."""
    return [c for c in ("device_id", "pid", "device_type") if c in columns]


def _device_labels(
    columns: list[str], groups: dict[tuple, list[list]], label_col: str | None
) -> dict[tuple, str]:
    """Human-readable name per device group — device_place/subplace when the query
    joined one in, else pid (folding in device_type too when present, since pid alone
    can collide across an inlet/outlet pair sharing a device_id). Two different devices
    can still share the same non-pid label (confirmed live, two pids both named
    "Mahtab_Nagar", and separately a whole PLACE name shared by an inlet/outlet pair
    with the SAME pid too) — that's a display convenience, not the grouping key, so a
    collision falls back to appending the full pid+device_type identity, not pid
    alone: confirmed live, pid alone can ALSO collide across the exact inlet/outlet
    pair the label collided on, so "(8E1)" appended to both leaves them still
    indistinguishable — only pid+device_type together is guaranteed to differ."""
    pid_i = columns.index("pid")
    type_i = columns.index("device_type") if "device_type" in columns else None

    def identity(row: list) -> str:
        return f"{row[pid_i]} ({row[type_i]})" if type_i is not None else str(row[pid_i])

    label_i = columns.index(label_col) if label_col else None
    raw = {
        name: str(grp[0][label_i]) if label_i is not None and grp[0][label_i] else identity(grp[0])
        for name, grp in groups.items()
    }
    counts = Counter(raw.values())
    return {
        name: (f"{raw[name]} ({identity(grp[0])})" if counts[raw[name]] > 1 and raw[name] != identity(grp[0]) else raw[name])
        for name, grp in groups.items()
    }


def _build_chart(
    columns: list[str], rows: list[list], axis_idx: int, series_idx: list[int], title: str
) -> dict | None:
    """Shared by both detection paths — a row missing (or non-numeric on) any series
    column is dropped rather than plotted as a gap, so there's never a null/placeholder
    to invent. None if fewer than 2 usable rows remain.

    Rows are sorted ascending by the axis value first — confirmed live: the LLM
    routinely writes `ORDER BY ... DESC LIMIT n` to get the most recent N rows, which is
    the right query but the wrong chart order (newest-first reads backwards as a trend).
    `(v is None, v)` keeps None values sortable (comparing None to a real date/str
    raises) by grouping them all last instead of ordering by None itself."""
    rows = sorted(rows, key=lambda r: (r[axis_idx] is None, r[axis_idx] if r[axis_idx] is not None else 0))
    # A series with no numeric value in ANY row (e.g. `level` on an outlet, or
    # `pressure` on a day it logged nothing) must be dropped before the per-row check
    # below, not just left out of a row here and there — confirmed live: chart
    # detection can still pick a column that's entirely null on sample rows alone, and
    # the per-row check requires every selected series to be numeric, so one dead
    # series silently wiped every single row and produced an empty chart even though
    # the other series had a full day of real data.
    series_idx = [i for i in series_idx if any(isinstance(r[i], (int, float, Decimal)) for r in rows)]
    if not series_idx:
        return None

    # A single metric column doesn't mean a single LINE — a result covering multiple
    # devices/pids (e.g. a zone with 5 device/pid pairs) has that many independent
    # readings sharing one time axis, not one blended reading. Confirmed live: without
    # this, all 5 devices' hourly flow values got concatenated into one zig-zagging
    # line instead of 5 separate ones. Group on every identity column the result
    # actually has — pid alone isn't always enough: confirmed live, the SAME pid can
    # be reused by an inlet AND an outlet device sharing one device_id (a physical
    # controller with several logical sub-devices), so pid-only grouping silently
    # merged two unrelated devices into one line whenever a query happened to select
    # device_type too. A combined multi-metric chart with multiple devices isn't
    # handled here — metric × device is a 2D breakdown a line chart can't show
    # cleanly — so grouping only kicks in for a single series.
    group_cols = _device_group_cols(columns)
    # Grouping keys on the actual identity columns above; the LABEL shown on each line
    # prefers a human-readable sub-place name when the query selected one (e.g. joined
    # in from a device catalog table) — "FC1"/"FC2" means nothing to a reader, the
    # real place name does.
    label_col = next((c for c in ("device_place", "subplace_name", "subplace", "place_name") if c in columns), None)
    if "pid" in group_cols and len(series_idx) == 1:
        group_idx, series_i = [columns.index(c) for c in group_cols], series_idx[0]
        groups: dict[tuple, list[list]] = {}
        for row in rows:
            groups.setdefault(tuple(row[i] for i in group_idx), []).append(row)
        # A device/pid that never tracked this particular metric at all (e.g. pressure
        # untracked on one specific device, same shape as the top-level dead-series
        # case just above) must be dropped here too — otherwise its always-empty axis
        # shrinks the intersection below to nothing and wipes every OTHER device's
        # line as well, not just its own.
        groups = {name: grp for name, grp in groups.items() if any(isinstance(r[series_i], (int, float, Decimal)) for r in grp)}
        if len(groups) > 1:
            # Only axis values every device actually has a numeric point for, so no
            # line ends up with an invented gap (same never-invent-a-placeholder rule
            # as the ungrouped path below).
            common_axis = None
            for grp in groups.values():
                axis_here = {r[axis_idx] for r in grp if isinstance(r[series_i], (int, float, Decimal))}
                common_axis = axis_here if common_axis is None else common_axis & axis_here
            axis_values = sorted(common_axis or (), key=lambda v: (v is None, v if v is not None else 0))
            if len(axis_values) < 2:
                return None
            categories = [str(_serialize(v)) for v in axis_values]
            labels = _device_labels(columns, groups, label_col)
            series = []
            for name, grp in groups.items():
                # Numeric rows only — a JOIN (e.g. to a device catalog table for a
                # nicer label) can produce more than one row per axis value per group,
                # and a plain {axis: value} comprehension would happily let a later
                # None-valued duplicate overwrite an earlier real one, crashing
                # round(float(...)) below even though axis_values only ever includes
                # axis points every group DOES have real data for.
                by_axis = {r[axis_idx]: r[series_i] for r in grp if isinstance(r[series_i], (int, float, Decimal))}
                series.append({
                    "name": labels[name],
                    "values": [round(float(by_axis[v]), 2) for v in axis_values],
                })
            return {"title": title, "kind": "trend", "categories": categories, "series": series}

    categories: list[str] = []
    series_values: dict[int, list[float]] = {i: [] for i in series_idx}
    seen_axis_values: set = set()
    for row in rows:
        if any(not isinstance(row[i], (int, float, Decimal)) for i in series_idx):
            continue
        # A JOIN (e.g. to a device catalog table for a nicer label) can produce more
        # than one row per axis value here too — confirmed live: a device_id matching
        # several catalog rows repeated every single hour 4x on one line instead of
        # once. Once a category's been recorded, a later duplicate row for the same
        # axis value is skipped rather than plotted again.
        if row[axis_idx] in seen_axis_values:
            continue
        seen_axis_values.add(row[axis_idx])
        categories.append(str(_serialize(row[axis_idx])))
        for i in series_idx:
            series_values[i].append(round(float(row[i]), 2))
    if len(categories) < 2:
        return None
    series = [{"name": columns[i], "values": series_values[i]} for i in series_idx]
    return {"title": title, "kind": "trend", "categories": categories, "series": series}


_PREFERRED_AXIS_NAMES = ("time_key", "hour", "timestamp", "date", "time")


def detect_chart_simple(
    columns: list[str], rows: list[list], title: str
) -> tuple[dict, ChartDetectionTrace] | None:
    """Chartable iff there's at least one numeric column (the series) and exactly one
    unambiguous date/timestamp/text axis candidate — a plain type check, no LLM. A text
    column that's neither the axis nor numeric (e.g. device_id/pid/device_type sitting
    alongside a real time axis, purely for row identity) is just ignored, not a reason
    to bail — confirmed live: requiring EVERY non-axis column to be a series used to
    reject this shape outright, forcing a fallback to the "clever" LLM call, which then
    unreliably declined to chart obviously chartable data.

    Multiple axis candidates (e.g. time_key alongside device_id/pid/device_type, all
    text) still doesn't guess blindly — but if exactly one candidate's name is an
    obvious time axis (_PREFERRED_AXIS_NAMES), that one wins instead of bailing to the
    same unreliable LLM judgment call. Still None or truly ambiguous, defers to
    detect_chart_llm as before."""
    if len(columns) < 2 or not rows:
        return None
    series_idx = [
        i for i in range(len(columns))
        if all(isinstance(r[i], (int, float, Decimal)) or r[i] is None for r in rows)
    ]
    if not series_idx:
        return None
    axis_candidates = [
        i for i in range(len(columns))
        if i not in series_idx and all(isinstance(r[i], (date, datetime, str)) or r[i] is None for r in rows)
    ]
    if len(axis_candidates) != 1:
        preferred = [i for i in axis_candidates if columns[i].lower() in _PREFERRED_AXIS_NAMES]
        if len(preferred) != 1:
            return None
        axis_candidates = preferred
    axis_idx = axis_candidates[0]
    chart = _build_chart(columns, rows, axis_idx, series_idx, title)
    if chart is None:
        return None
    # series_columns reflects what actually made it into the chart, not what was merely
    # candidate — _build_chart silently drops an all-null series (see its docstring).
    return chart, ChartDetectionTrace(
        method="simple", axis_column=columns[axis_idx], series_columns=[s["name"] for s in chart["series"]]
    )


CHART_DETECTION_SYSTEM_PROMPT = (
    "Given a query result's column names and a few sample rows, decide whether it can "
    "be shown as a chart (one shared category/axis column plus one or more numeric "
    "series columns), in addition to the table already being shown. Reply with exactly "
    "2 lines, nothing else:\n"
    "Line 1: either NONE (not chartable — e.g. no shared axis, or every column is its "
    "own one-off metric) or the exact name of the one column to use as the axis.\n"
    "Line 2: a comma-separated list of the other column names to plot as numeric "
    "series (skip any column that isn't actually numeric across every row), or blank "
    "if line 1 is NONE.\n"
    "Never explain, never add extra lines."
)


def detect_chart_llm(
    llm: LLMClient, columns: list[str], rows: list[list], title: str
) -> tuple[dict | None, ChartDetectionTrace]:
    """Fallback for a shape the simple type check couldn't confidently classify (e.g.
    two label-like columns where a human would obviously pick one, or a numeric column
    that's really an id, not a series). Same never-raise contract as the rest of this
    module — a failed/malformed reply just means no chart, not an error.

    Unlike a plain `| None` return, this ALWAYS reports a "clever" trace once the LLM
    call is actually made — including when it declines (says NONE) or the reply is
    malformed — carrying the verbatim reply in `reasoning`. Confirmed live: without
    this, "clever tried and declined" and "clever never got a chance to run at all"
    both collapsed into the identical method="none" trace, with no way to tell which
    happened. `method="none"` here is now reserved for the one case where the LLM was
    never even called (no rows to show it)."""
    if not rows:
        return None, ChartDetectionTrace(method="none")
    # Spread across the whole result, not just the first 5 — confirmed live: a query
    # that UNIONs two device types (e.g. inlet then outlet) has every one of its first
    # rows come from the SAME branch, and a column that's only ever real on the OTHER
    # branch (chlorine is hardcoded NULL on the inlet side) never appears in a
    # first-N sample at all — the LLM then reasonably concludes it isn't numeric and
    # drops a column that actually had hundreds of real values.
    step = max(1, len(rows) // 5)
    sample = rows[::step][:5]
    prompt = (
        "Columns: " + ", ".join(columns) + "\nSample rows:\n"
        + "\n".join(", ".join(str(_serialize(v)) for v in r) for r in sample)
    )
    try:
        reply = llm.complete(prompt, system=CHART_DETECTION_SYSTEM_PROMPT).strip()
    except RuntimeError as exc:
        return None, ChartDetectionTrace(method="clever", reasoning=f"LLM call failed: {exc}")
    lines = [line.strip() for line in reply.splitlines() if line.strip()]
    if not lines or lines[0].upper() == "NONE" or lines[0] not in columns:
        return None, ChartDetectionTrace(method="clever", reasoning=reply)
    axis_name = lines[0]
    series_names = [s.strip() for s in lines[1].split(",")] if len(lines) > 1 and lines[1].strip() else []
    series_names = [s for s in series_names if s in columns and s != axis_name]
    if not series_names:
        return None, ChartDetectionTrace(method="clever", axis_column=axis_name, reasoning=reply)
    axis_idx = columns.index(axis_name)
    series_idx = [columns.index(s) for s in series_names]
    chart = _build_chart(columns, rows, axis_idx, series_idx, title)
    # series_columns reflects what actually made it into the chart, not the LLM's raw
    # pick — _build_chart silently drops a series that's null in every row (its
    # docstring), which the LLM can still choose from a 5-row sample alone.
    actual_series = [s["name"] for s in chart["series"]] if chart else series_names
    return chart, ChartDetectionTrace(
        method="clever", axis_column=axis_name, series_columns=actual_series, reasoning=reply
    )


def _detect_chart(
    llm: LLMClient, columns: list[str], rows: list[list], title: str
) -> tuple[dict | None, ChartDetectionTrace]:
    simple = detect_chart_simple(columns, rows, title)
    if simple is not None:
        return simple
    return detect_chart_llm(llm, columns, rows, title)


_SEPARATE_CHART_PHRASES = (
    "separate chart", "separate charts", "separate graph", "separate graphs",
    "own chart", "own graph", "individual chart", "individual charts",
    "split chart", "split charts", "one chart each", "one chart per",
    "chart for each", "graph for each", "separately",
)


def _wants_separate_charts(question: str) -> bool:
    """Only true on an explicit ask (see _SEPARATE_CHART_PHRASES) — the default stays
    one shared-axis chart. Confirmed live: multiple sensors on very different scales
    (e.g. flow 0-140 vs level 0-9) squash flat on a shared axis, but that's a judgment
    call the question shouldn't have to make silently every time."""
    q = question.lower()
    return any(phrase in q for phrase in _SEPARATE_CHART_PHRASES)


def _split_chart_by_series(
    columns: list[str], rows: list[list], chart_trace: ChartDetectionTrace, title: str
) -> list[dict]:
    """One chart per series column instead of one shared-axis chart. Reuses _build_chart
    per series, which already drops any row missing that series' own value — so a series
    with no usable data at all (e.g. `level` on outlet rows) simply produces no chart
    here rather than an empty/misleading one; the caller drops it from the list."""
    axis_idx = columns.index(chart_trace.axis_column)
    charts = []
    for name in chart_trace.series_columns:
        # Just the sensor name, not the whole question repeated on every mini-chart —
        # confirmed live: f"{title} — {name}" reads as noise once title is a full
        # question, especially truncated mid-word at 80 chars.
        chart = _build_chart(columns, rows, axis_idx, [columns.index(name)], name)
        if chart is not None:
            charts.append(chart)
    return charts


def _spans_multiple_devices(columns: list[str], rows: list[list]) -> bool:
    """True iff the result actually has more than one distinct device/pid in it — see
    _device_group_cols. False (not just "no pid column") for a single-device result,
    so a plain one-device report keeps its normal one-line-per-metric chart."""
    group_cols = _device_group_cols(columns)
    if "pid" not in group_cols:
        return False
    idx = [columns.index(c) for c in group_cols]
    return len({tuple(r[i] for i in idx) for r in rows}) > 1


def _place_lookup(matches: list[PlaceDevices]) -> dict[tuple[str, str], str]:
    """(device_id, pid) -> the real place name it belongs to, straight from the
    ingested place/device doc (see Pipeline._match_places_in_chunks) — independent of
    whatever the SQL-writing LLM did or didn't join/select. This is what makes
    per-place charts reliable even when the LLM skips the device_place join: the
    grouping never depends on the query's own output columns at all."""
    return {
        (point.device_id, point.pid): place.place_name
        for place in matches
        for point in place.points
    }


def _split_chart_by_place_and_series(
    columns: list[str], rows: list[list], chart_trace: ChartDetectionTrace,
    place_lookup: dict[tuple[str, str], str], title: str,
) -> list[dict]:
    """One chart per (place, metric) — e.g. asking for flow+pressure at two named
    places gives 4 charts (2 places x 2 metrics), each with that place's own devices
    as auto-disambiguated lines (via _build_chart's existing single-series grouping).
    Rows the place doc doesn't recognize (shouldn't normally happen — the query's own
    WHERE was built from place_context, i.e. this same lookup) are skipped rather than
    dumped into an "unknown place" bucket."""
    if "device_id" not in columns or "pid" not in columns:
        return []
    device_i, pid_i = columns.index("device_id"), columns.index("pid")
    axis_idx = columns.index(chart_trace.axis_column)
    by_place: dict[str, list[list]] = {}
    for row in rows:
        place_name = place_lookup.get((row[device_i], row[pid_i]))
        if place_name is not None:
            by_place.setdefault(place_name, []).append(row)
    charts = []
    for place_name, place_rows in by_place.items():
        for metric_name in chart_trace.series_columns:
            chart = _build_chart(
                columns, place_rows, axis_idx, [columns.index(metric_name)], f"{place_name} — {metric_name}"
            )
            if chart is not None:
                charts.append(chart)
    return charts


def _spans_multiple_places(columns: list[str], rows: list[list], place_lookup: dict[tuple[str, str], str]) -> bool:
    """True iff the result's rows actually resolve to more than one distinct place via
    place_lookup — not just "more than one place was matched to the question" (a
    question can name two places but a narrower WHERE clause only actually returned
    one of them; false here correctly keeps the normal single-group chart in that
    case)."""
    if not place_lookup or "device_id" not in columns or "pid" not in columns:
        return False
    device_i, pid_i = columns.index("device_id"), columns.index("pid")
    resolved = {place_lookup[(r[device_i], r[pid_i])] for r in rows if (r[device_i], r[pid_i]) in place_lookup}
    return len(resolved) > 1


# ---------------------------------------------------------------------------
# Orchestration — generate, validate, execute, retry once on any failure.
# ---------------------------------------------------------------------------


def run_sql_agent(
    llm: LLMClient, connector: dict, question: str, *,
    place_context: str = "", matched_places: list[PlaceDevices] | None = None,
) -> tuple[dict | None, dict | list[dict] | None, SqlAgentTrace]:
    """Returns (table, chart, trace). table/chart are both None (with trace.error set)
    when every attempt failed — never raises, caller falls back to a normal answer.
    `chart` is normally one {title, kind, categories, series} dict, but is a *list* of
    them when the question explicitly asked for separate charts per sensor, the result
    spans multiple devices, or (see matched_places below) multiple named places — see
    _wants_separate_charts/_spans_multiple_devices/_spans_multiple_places. trace.table
    always carries the real DB rows either way, for a caller to verify the answer's
    data independent of the LLM.

    `place_context` is optional prose naming the real device_id/pid for whatever place
    the question matched against an ingested place/device doc (see
    Pipeline._build_place_context) — handed to the SQL-writing LLM alongside schema_doc
    so it can filter on a confirmed real id instead of guessing one from the place name
    itself. Empty is a normal, expected case (no place doc matched, or none exists for
    this space at all) — the LLM still writes correct SQL filtering directly on whatever
    name the question used; confirmed live against a real question naming a city with no
    place-doc match at all.

    `matched_places` is the same match, structured (not the prose) — used ONLY for
    grouping charts by place when a question names more than one, e.g. "flow and
    pressure of Zone_34 and Zone_41" becomes 4 charts (2 places x 2 metrics), each
    place's own devices auto-disambiguated as lines. Deliberately independent of
    whatever the generated SQL actually selected/joined — confirmed live, the LLM
    inconsistently remembers to join a human-readable device label, but place-doc
    matching already gives a fully reliable device_id/pid -> place_name mapping before
    any SQL is even written, so grouping never depends on the query's own output."""
    schema_doc = connector.get("schema_doc")
    trace = SqlAgentTrace(question=question, schema_doc_chars=len(schema_doc or ""))
    if not schema_doc:
        trace.error = "No schema_doc configured for this connector."
        return None, None, trace
    try:
        introspected = json.loads(connector.get("schema_introspected") or "{}")
    except ValueError:
        trace.error = "schema_introspected on this connector is not valid JSON — re-run refresh_schema_introspection."
        return None, None, trace
    if not introspected:
        trace.error = "No introspected schema for this connector — run refresh_schema_introspection first."
        return None, None, trace

    # Never the raw question — confirmed live, repeating it as the chart's own title
    # read as pure noise since the question is already shown right above it as the
    # chat bubble. Only actually rendered for the single-combined-chart case anyway;
    # a per-metric split chart always overrides this with its own short name instead
    # (see _split_chart_by_series).
    title = ""
    error_feedback: dict | None = None
    conn = None
    try:
        conn = _pg_connect(connector)
    except Exception as exc:
        trace.error = f"Could not connect: {exc}"
        return None, None, trace

    try:
        for attempt_num in range(1, SQL_MAX_ATTEMPTS + 1):
            try:
                sql = generate_sql(llm, question, schema_doc, place_context=place_context, error_feedback=error_feedback)
            except RuntimeError as exc:
                trace.error = f"SQL generation failed: {exc}"
                return None, None, trace

            ok, reason, safe_sql = validate_sql(sql, introspected)
            attempt_trace = SqlAttemptTrace(attempt=attempt_num, sql=sql, validation_ok=ok, validation_reason=reason)
            trace.attempts.append(attempt_trace)
            if not ok:
                # A validation rejection, unlike an LLMClient network-retry warning, was
                # invisible in the logs before this — visible only via the trace API —
                # so a run that "just" retried once for a bad column/table name looked
                # identical in the logs to one that hung on the network.
                logger.warning(
                    "  [tool] SQL agent attempt %d/%d rejected by validation: %s\n    sql: %s",
                    attempt_num, SQL_MAX_ATTEMPTS, reason, sql,
                )
                error_feedback = {"sql": sql, "reason": reason}
                continue

            try:
                columns, rows = execute_sql(conn, safe_sql)
                # alias_name is real and often useful for the LLM to filter/join on,
                # but redundant to actually show — it's usually the same zone name
                # repeated on every row, and now that device_place (see
                # _build_chart's grouping) gives a real per-device label, alias_name
                # in the output table just clutters it. Dropped from what the caller
                # sees, not from what the SQL was allowed to select.
                if "alias_name" in columns:
                    drop_i = columns.index("alias_name")
                    rows = [r[:drop_i] + r[drop_i + 1:] for r in rows]
                    columns = columns[:drop_i] + columns[drop_i + 1:]
            except Exception as exc:
                conn.rollback()  # a failed statement aborts the transaction — must clear it before the next attempt reuses this connection
                attempt_trace.execution_error = str(exc)
                logger.warning(
                    "  [tool] SQL agent attempt %d/%d failed to execute: %s\n    sql: %s",
                    attempt_num, SQL_MAX_ATTEMPTS, exc, safe_sql,
                )
                error_feedback = {"sql": safe_sql, "reason": str(exc)}
                continue

            trace.final_sql = safe_sql
            trace.columns = columns
            trace.row_count = len(rows)
            table = {"columns": columns, "rows": [[_serialize(v) for v in r] for r in rows]}
            trace.table = table
            chart, chart_trace = _detect_chart(llm, columns, rows, title)
            trace.chart_detection = chart_trace
            multi_series = len(chart_trace.series_columns) > 1
            place_lookup = _place_lookup(matched_places or [])
            if _spans_multiple_places(columns, rows, place_lookup):
                # Named places take priority over raw devices as the split dimension —
                # confirmed as the wanted default: "flow and pressure of Zone_34 and
                # Zone_41" reads as 4 charts (2 places x 2 metrics), not one giant
                # metric chart with every device from both places tangled into it.
                # Reliable regardless of what the SQL actually joined/selected, since
                # place_lookup comes from the place-doc match, not the query's own
                # output columns.
                chart = _split_chart_by_place_and_series(columns, rows, chart_trace, place_lookup, title) or chart
            elif multi_series and (
                _wants_separate_charts(question) or _spans_multiple_devices(columns, rows) or chart is None
            ):
                # Split by metric whenever there's more than one series AND any of:
                # explicitly asked; the result spans several devices (a combined
                # multi-metric chart would otherwise blend them into one wrong line per
                # metric — confirmed live, and worse, sometimes "succeeds" with wrong
                # blended values rather than cleanly failing); or the combined chart
                # came back None outright (a single-device case where the metrics are
                # still structurally exclusive — confirmed live with an inlet∪outlet
                # UNION). Each metric's own chart still separates multiple devices into
                # their own lines via _build_chart's single-series grouping above, so
                # this one split covers both "which metric" and "which device" —
                # confirmed as the wanted default over one chart per device instead,
                # since a place×metric comparison reads far better as "here's the flow
                # chart with every device's line on it" than N per-device panels.
                chart = _split_chart_by_series(columns, rows, chart_trace, title) or chart
            return table, chart, trace
    finally:
        conn.close()

    trace.error = "All attempts failed validation or execution."
    return None, None, trace
