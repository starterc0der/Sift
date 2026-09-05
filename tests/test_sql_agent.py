from __future__ import annotations

import json
from datetime import date
from unittest.mock import MagicMock, patch

import pytest
from cryptography.fernet import Fernet

from src.config import settings
from src.connectors.sql_agent import (
    ChartDetectionTrace,
    _build_chart,
    _serialize,
    detect_chart_llm,
    detect_chart_simple,
    generate_sql,
    refresh_schema_introspection,
    run_sql_agent,
    space_postgres_connector,
    validate_sql,
)
from src.connectors.live_data import DevicePoint, PlaceDevices
from src.crypto import encrypt
from src.db import connect, init_db, new_id, now

SCHEMA = {
    "outlet_hourly": {
        "device_id": "text", "pid": "text", "metric_date": "date", "pressure": "double precision",
        "flow": "double precision", "alias_name": "text",
    },
}


@pytest.fixture(autouse=True)
def _isolated_db_and_key(tmp_path, monkeypatch):
    db_path = str(tmp_path / "app.db")
    monkeypatch.setattr(settings, "db_path", db_path)
    monkeypatch.setattr(settings, "connector_encryption_key", Fernet.generate_key().decode())
    init_db(db_path)


def _connector(schema_doc: str | None = "outlet_hourly: hourly pressure readings.") -> dict:
    return {
        "host": "pg.example.internal", "port": 5432, "database": "org_core_db",
        "username": "reporter", "encrypted_password": encrypt("pw", settings.connector_encryption_key),
        "ssl": 0, "schema_doc": schema_doc, "schema_introspected": json.dumps(SCHEMA),
    }


class FakeLLM:
    """Returns queued responses in order — one per .complete() call — so a test can
    script exactly what the generator returns on attempt 1, attempt 2 (after a
    failure), and the chart-detection call, same shape as the retry loop actually
    drives it."""

    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.calls: list[tuple[str, str | None]] = []

    def complete(self, prompt: str, system: str | None = None) -> str:
        self.calls.append((prompt, system))
        if not self.responses:
            raise RuntimeError("FakeLLM ran out of scripted responses")
        return self.responses.pop(0)


def _make_space_with_postgres_connector(schema_doc: str | None = None, schema_introspected: str | None = None) -> tuple[str, str]:
    space_id, connector_id = new_id(), new_id()
    with connect(settings.db_path) as conn:
        conn.execute(
            "INSERT INTO spaces (id, name, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (space_id, "Demo", now(), now()),
        )
        conn.execute(
            "INSERT INTO connectors (id, space_id, kind, name, host, port, database, "
            "username, encrypted_password, db_index, tls, ssl, status, last_tested_at, "
            "created_at, schema_doc, schema_introspected) "
            "VALUES (?, ?, 'postgres', 'org db', 'pg.example.internal', 5432, 'org_core_db', "
            "'reporter', ?, NULL, 0, 0, 'connected', ?, ?, ?, ?)",
            (connector_id, space_id, encrypt("pw", settings.connector_encryption_key), now(), now(),
             schema_doc, schema_introspected),
        )
    return space_id, connector_id


def _cursor_returning(columns: list[str], rows: list[tuple]) -> MagicMock:
    cur = MagicMock()
    cur.description = [(c,) for c in columns]
    cur.fetchall.return_value = rows
    return cur


# --- _serialize ---------------------------------------------------------------------


def test_serialize_turns_a_raw_jsonb_dict_into_readable_json_text() -> None:
    # Confirmed live: a JSON/JSONB column selected raw (SQL_GENERATION_SYSTEM_PROMPT
    # rule 7 tells the model not to, but that's a request, not a guarantee) comes back
    # from psycopg2 as a real dict — left as-is, the frontend table rendered it as the
    # literal text "[object Object]" instead of erroring, so this must never pass a
    # dict/list through unconverted.
    assert _serialize({"00:00": 3.1, "01:00": 3.4}) == '{"00:00": 3.1, "01:00": 3.4}'
    assert _serialize([1, 2, 3]) == "[1, 2, 3]"


def test_serialize_rounds_floats_nested_inside_a_raw_jsonb_value_too() -> None:
    # Confirmed live: a full-precision JSONB blob (e.g. {"00:00": 101.93848484848486})
    # went out unrounded, because json.dumps alone doesn't round — only a top-level row
    # value ever reached the plain round(value, 2) branch above.
    assert _serialize({"00:00": 101.93848484848486}) == '{"00:00": 101.94}'


def test_serialize_leaves_plain_values_alone() -> None:
    assert _serialize("text") == "text"
    assert _serialize(3.2) == 3.2
    assert _serialize(None) is None


# --- validate_sql -----------------------------------------------------------------


def test_validate_sql_accepts_a_real_select_and_injects_a_limit() -> None:
    ok, reason, safe_sql = validate_sql("SELECT metric_date, pressure FROM outlet_hourly", SCHEMA)
    assert ok
    assert reason == ""
    assert "LIMIT 2000" in safe_sql


def test_validate_sql_keeps_an_existing_limit_instead_of_adding_a_second_one() -> None:
    ok, _reason, safe_sql = validate_sql("SELECT metric_date FROM outlet_hourly LIMIT 5", SCHEMA)
    assert ok
    assert safe_sql.count("LIMIT") == 1
    assert "LIMIT 5" in safe_sql


def test_validate_sql_rejects_a_hallucinated_column() -> None:
    ok, reason, safe_sql = validate_sql("SELECT made_up_col FROM outlet_hourly", SCHEMA)
    assert not ok
    assert "made_up_col" in reason
    assert safe_sql is None


def test_validate_sql_rejects_an_unknown_table() -> None:
    ok, reason, _ = validate_sql("SELECT pressure FROM nope", SCHEMA)
    assert not ok
    assert "nope" in reason


def test_validate_sql_rejects_anything_that_is_not_a_single_select() -> None:
    ok, reason, _ = validate_sql("INSERT INTO outlet_hourly (pressure) VALUES (1)", SCHEMA)
    assert not ok
    assert "Insert" in reason


def test_validate_sql_rejects_a_data_modifying_cte_disguised_as_a_select() -> None:
    # The top-level node here is a harmless-looking Select — only walking the whole tree
    # catches the INSERT hiding inside the WITH clause.
    sql = "WITH t AS (INSERT INTO outlet_hourly (pressure) VALUES (1) RETURNING pressure) SELECT * FROM t"
    ok, reason, _ = validate_sql(sql, SCHEMA)
    assert not ok
    assert "Insert" in reason


def test_validate_sql_rejects_more_than_one_statement() -> None:
    ok, reason, _ = validate_sql("SELECT 1; SELECT 2", SCHEMA)
    assert not ok
    assert "one SQL statement" in reason


def test_validate_sql_allows_a_group_by_alias_that_is_not_a_real_column() -> None:
    sql = "SELECT metric_date, COUNT(*) AS cnt FROM outlet_hourly GROUP BY metric_date ORDER BY cnt"
    ok, reason, _ = validate_sql(sql, SCHEMA)
    assert ok, reason


def test_validate_sql_allows_a_cte_referencing_only_real_tables() -> None:
    sql = "WITH recent AS (SELECT metric_date, pressure FROM outlet_hourly) SELECT * FROM recent"
    ok, reason, _ = validate_sql(sql, SCHEMA)
    assert ok, reason


def test_validate_sql_allows_referencing_an_alias_defined_inside_a_subquery() -> None:
    # Confirmed live: a query broadcasting chlorine via a window function wraps the
    # report in `FROM (SELECT ... AS time_key ...) sub` and references `sub.time_key`
    # in the outer SELECT — time_key is only ever defined inside the subquery, and the
    # old check (outermost statement's own SELECT list only) rejected it as unknown.
    sql = (
        "SELECT sub.device_id, sub.time_key, MAX(sub.pressure) OVER (PARTITION BY sub.device_id) AS pressure "
        "FROM (SELECT device_id, pid AS time_key, pressure FROM outlet_hourly) sub"
    )
    ok, reason, _ = validate_sql(sql, SCHEMA)
    assert ok, reason


def test_validate_sql_allows_a_from_clause_alias_on_a_set_returning_function() -> None:
    # Confirmed live: jsonb_object_keys(pressure) AS k parses as an exp.Table whose
    # .name is empty and .alias is "k" — a bare `k` reference elsewhere in the query
    # (perfectly valid Postgres) was being rejected as "Unknown column(s): k" before
    # this, on exactly the multi-metric pattern the schema doc itself recommends.
    sql = (
        "SELECT device_id, k AS time_key, (pressure->>k)::numeric AS pressure "
        "FROM outlet_hourly, jsonb_object_keys(pressure) AS k"
    )
    ok, reason, _ = validate_sql(sql, SCHEMA)
    assert ok, reason


def test_validate_sql_allows_jsonb_each_text_s_key_and_value() -> None:
    sql = (
        "SELECT b.key AS time_key, b.value::numeric AS pressure "
        "FROM outlet_hourly, jsonb_each_text(pressure) AS b"
    )
    ok, reason, _ = validate_sql(sql, SCHEMA)
    assert ok, reason


def test_validate_sql_still_rejects_a_real_hallucinated_column() -> None:
    # The from-clause-alias/key/value leniency above must not swallow an actual
    # hallucinated column name that happens to not be "k"/"key"/"value".
    ok, reason, _ = validate_sql("SELECT made_up_col FROM outlet_hourly", SCHEMA)
    assert not ok
    assert "made_up_col" in reason


def test_validate_sql_rejects_malformed_sql() -> None:
    ok, reason, _ = validate_sql("SELEC pressure FROM outlet_hourly", SCHEMA)
    assert not ok
    assert reason


# --- generate_sql -------------------------------------------------------------------


def test_generate_sql_strips_a_markdown_fence_the_model_added_anyway() -> None:
    llm = FakeLLM(["```sql\nSELECT pressure FROM outlet_hourly\n```"])
    sql = generate_sql(llm, "pressure readings", "outlet_hourly: ...")
    assert sql == "SELECT pressure FROM outlet_hourly"


def test_generate_sql_includes_the_previous_error_on_retry() -> None:
    llm = FakeLLM(["SELECT pressure FROM outlet_hourly"])
    generate_sql(
        llm, "pressure readings", "outlet_hourly: ...",
        error_feedback={"sql": "SELECT nope FROM outlet_hourly", "reason": "Unknown column(s): nope."},
    )
    prompt = llm.calls[0][0]
    assert "SELECT nope FROM outlet_hourly" in prompt
    assert "Unknown column(s): nope." in prompt


def test_generate_sql_includes_place_context_in_the_system_prompt_when_given() -> None:
    llm = FakeLLM(["SELECT pressure FROM outlet_hourly"])
    generate_sql(
        llm, "pressure at zone 8", "outlet_hourly: ...",
        place_context="Matched place(s): Zone_08 (device_id=AA-BB, pid=FC1)",
    )
    system = llm.calls[0][1]
    assert "Zone_08 (device_id=AA-BB, pid=FC1)" in system


def test_generate_sql_omits_place_section_entirely_when_no_place_matched() -> None:
    llm = FakeLLM(["SELECT pressure FROM outlet_hourly"])
    generate_sql(llm, "pressure readings", "outlet_hourly: ...")
    system = llm.calls[0][1]
    assert "Matched place" not in system


# --- chart detection ------------------------------------------------------------


def test_detect_chart_simple_finds_a_date_axis_and_numeric_series() -> None:
    columns = ["metric_date", "pressure"]
    rows = [[date(2026, 8, 5), 3.2], [date(2026, 8, 6), 3.5]]
    result = detect_chart_simple(columns, rows, "Pressure report")
    assert result is not None
    chart, trace = result
    assert chart["categories"] == ["2026-08-05", "2026-08-06"]
    assert chart["series"] == [{"name": "pressure", "values": [3.2, 3.5]}]
    assert trace == ChartDetectionTrace(method="simple", axis_column="metric_date", series_columns=["pressure"])


def test_detect_chart_simple_sorts_ascending_regardless_of_the_sql_s_own_row_order() -> None:
    # Confirmed live: the LLM routinely writes `ORDER BY ... DESC LIMIT n` to fetch the
    # most recent N rows — the right query, but newest-first reads backwards as a trend.
    # The table (built straight from execute_sql's row order, see run_sql_agent)
    # legitimately keeps the query's own order; only the chart is forced ascending.
    columns = ["metric_date", "pressure"]
    rows = [[date(2026, 8, 7), 3.9], [date(2026, 8, 6), 3.5], [date(2026, 8, 5), 3.2]]
    chart, _trace = detect_chart_simple(columns, rows, "title")
    assert chart["categories"] == ["2026-08-05", "2026-08-06", "2026-08-07"]
    assert chart["series"] == [{"name": "pressure", "values": [3.2, 3.5, 3.9]}]


def test_detect_chart_simple_declines_an_ambiguous_shape_with_two_label_columns() -> None:
    columns = ["zone_name", "device_id"]
    rows = [["Zone_1", "AA-BB"], ["Zone_2", "CC-DD"]]
    assert detect_chart_simple(columns, rows, "title") is None


def test_detect_chart_simple_ignores_identity_columns_that_are_neither_axis_nor_numeric() -> None:
    # Confirmed live: device_id/pid/device_type sitting alongside a real time_key axis
    # and one numeric metric used to disqualify the whole shape (every non-axis column
    # was required to be numeric), forcing a fallback to the "clever" LLM call, which
    # then unreliably declined to chart data that's trivially chartable.
    columns = ["time_key", "device_id", "pid", "device_type", "pressure"]
    rows = [
        ["00:00", "AA", "FC1", "outlet", 3.2], ["01:00", "AA", "FC1", "outlet", 3.5],
        ["00:00", "AA", "FC2", "outlet", 2.1], ["01:00", "AA", "FC2", "outlet", 2.4],
    ]
    result = detect_chart_simple(columns, rows, "title")
    assert result is not None
    chart, trace = result
    assert trace.axis_column == "time_key"
    # device_type is present, so the fallback label folds it in even without a
    # collision (see _device_labels) — "FC1 (outlet)", not bare "FC1".
    assert {s["name"] for s in chart["series"]} == {"FC1 (outlet)", "FC2 (outlet)"}


def test_detect_chart_simple_drops_rows_missing_a_series_value_instead_of_plotting_a_gap() -> None:
    columns = ["metric_date", "pressure"]
    rows = [[date(2026, 8, 5), 3.2], [date(2026, 8, 6), None], [date(2026, 8, 7), 3.9]]
    chart, _trace = detect_chart_simple(columns, rows, "title")
    assert chart["categories"] == ["2026-08-05", "2026-08-07"]


def test_detect_chart_llm_used_as_a_fallback_parses_the_two_line_reply() -> None:
    llm = FakeLLM(["zone_name\ncount"])
    columns = ["zone_name", "count"]
    rows = [["Zone_1", 3], ["Zone_2", 5]]
    chart, trace = detect_chart_llm(llm, columns, rows, "title")
    assert chart["series"] == [{"name": "count", "values": [3.0, 5.0]}]
    assert trace.method == "clever"
    assert trace.reasoning == "zone_name\ncount"


def test_detect_chart_llm_samples_across_the_whole_result_not_just_the_first_rows() -> None:
    # Confirmed live: a query that UNIONs two branches (e.g. inlet then outlet) has
    # every one of its first rows come from the SAME branch — a column that's only
    # ever real on the OTHER branch (chlorine hardcoded NULL on the inlet side) never
    # showed up in a first-5 sample, so the LLM wrongly dropped a column that had
    # hundreds of real values elsewhere in the result.
    llm = FakeLLM(["time_key\nchlorine"])
    columns = ["time_key", "chlorine"]
    # First 20 rows (an inlet-like branch) have chlorine null; only rows after that do.
    rows = [[f"{i:02d}:00", None] for i in range(20)] + [[f"{i:02d}:00", 1.0] for i in range(20, 40)]
    detect_chart_llm(llm, columns, rows, "title")
    prompt_sent = llm.calls[0][0]
    assert "1.0" in prompt_sent  # the sample reached past the all-null first stretch


def test_build_chart_drops_a_series_thats_null_in_every_row_instead_of_killing_the_whole_chart() -> None:
    # Confirmed live: `pressure` was None for every hour of a real day while flow/
    # totalizer/level all had real data — the old all-or-nothing per-row check dropped
    # EVERY row because of pressure alone, wiping the whole chart. pressure must be
    # dropped from the series instead, leaving the other two plotted normally.
    columns = ["time_key", "pressure", "flow", "level"]
    rows = [["00:00", None, 101.9, 1.9], ["01:00", None, 117.4, 1.67], ["02:00", None, 116.2, 1.78]]
    chart = _build_chart(columns, rows, 0, [1, 2, 3], "title")
    assert chart is not None
    assert {s["name"] for s in chart["series"]} == {"flow", "level"}
    assert chart["categories"] == ["00:00", "01:00", "02:00"]


def test_build_chart_gives_each_device_pid_its_own_line_for_a_single_metric() -> None:
    # Confirmed live: a zone with 5 device/pid pairs was plotting one blended,
    # zig-zagging line for "flow" instead of 5 separate device lines.
    columns = ["device_id", "pid", "time_key", "flow"]
    rows = [
        ["AA", "FC1", "00:00", 100.0], ["AA", "FC1", "01:00", 101.0],
        ["AA", "FC2", "00:00", 50.0], ["AA", "FC2", "01:00", 51.0],
    ]
    chart = _build_chart(columns, rows, 2, [3], "flow")
    assert chart is not None
    assert {s["name"] for s in chart["series"]} == {"FC1", "FC2"}
    fc1 = next(s for s in chart["series"] if s["name"] == "FC1")
    assert fc1["values"] == [100.0, 101.0]


def test_build_chart_labels_a_device_line_by_its_subplace_name_when_the_query_selected_one() -> None:
    # "FC1"/"FC2" means nothing to a reader — a query that joined in device_place
    # should label the line with that instead, while still grouping by the real pid.
    columns = ["device_id", "pid", "device_place", "time_key", "flow"]
    rows = [
        ["AA", "FC1", "Deer_Park", "00:00", 100.0], ["AA", "FC1", "Deer_Park", "01:00", 101.0],
        ["AA", "FC2", "Lake_View", "00:00", 50.0], ["AA", "FC2", "Lake_View", "01:00", 51.0],
    ]
    chart = _build_chart(columns, rows, 3, [4], "flow")
    assert chart is not None
    assert {s["name"] for s in chart["series"]} == {"Deer_Park", "Lake_View"}


def test_build_chart_grouping_survives_a_duplicate_row_from_a_join_with_a_null_value() -> None:
    # Confirmed live: a JOIN to a device catalog table (for a nicer label) produced a
    # second, duplicate row for the same device/hour with a null reading — a plain
    # {axis: value} dict would let that None duplicate overwrite the real value and
    # crash round(float(None)). The real value must win regardless of row order.
    columns = ["device_id", "pid", "time_key", "flow"]
    rows = [
        ["AA", "FC1", "00:00", 100.0], ["AA", "FC1", "00:00", None],  # duplicate from the join
        ["AA", "FC1", "01:00", 101.0],
        ["AA", "FC2", "00:00", 50.0], ["AA", "FC2", "01:00", 51.0],
    ]
    chart = _build_chart(columns, rows, 2, [3], "flow")
    assert chart is not None
    fc1 = next(s for s in chart["series"] if s["name"] == "FC1")
    assert fc1["values"] == [100.0, 101.0]


def test_build_chart_keeps_an_inlet_and_outlet_device_separate_even_when_they_share_a_pid() -> None:
    # Confirmed live: the SAME pid ("FC1") can be reused by an inlet device AND an
    # outlet device that share one device_id — pid-only grouping merged them into one
    # line. device_type (when present) must also be part of the grouping key.
    columns = ["device_id", "pid", "device_type", "time_key", "flow"]
    rows = [
        ["AA", "FC1", "inlet", "00:00", 100.0], ["AA", "FC1", "inlet", "01:00", 101.0],
        ["AA", "FC1", "outlet", "00:00", 50.0], ["AA", "FC1", "outlet", "01:00", 51.0],
    ]
    chart = _build_chart(columns, rows, 3, [4], "flow")
    assert chart is not None
    assert len(chart["series"]) == 2
    inlet_series = next(s for s in chart["series"] if s["values"] == [100.0, 101.0])
    outlet_series = next(s for s in chart["series"] if s["values"] == [50.0, 51.0])
    assert inlet_series["name"] != outlet_series["name"]


def test_build_chart_excludes_a_device_that_never_tracked_this_metric_from_the_grouping() -> None:
    # FC2 has zero flow data at all (a different device type, say) — it must be
    # dropped from the group set rather than shrinking every device's shared axis to
    # nothing (the same "one dead thing kills everything" trap as the series-level fix).
    columns = ["device_id", "pid", "time_key", "flow"]
    rows = [
        ["AA", "FC1", "00:00", 100.0], ["AA", "FC1", "01:00", 101.0],
        ["AA", "FC2", "00:00", None], ["AA", "FC2", "01:00", None],
    ]
    chart = _build_chart(columns, rows, 2, [3], "flow")
    assert chart is not None
    # Only one device actually has data — falls back to a single ungrouped line
    # (named after the metric, same as the no-multi-device case) rather than an empty
    # chart or a pointless one-line "group".
    assert {s["name"] for s in chart["series"]} == {"flow"}


def test_build_chart_returns_none_when_every_series_is_entirely_null() -> None:
    chart = _build_chart(["time_key", "pressure"], [["00:00", None], ["01:00", None]], 0, [1], "title")
    assert chart is None


def test_detect_chart_llm_reports_a_clever_decline_not_a_bare_none() -> None:
    # A decline (the LLM correctly says NONE) must be distinguishable in the trace from
    # "clever never even ran" — both used to collapse into the same method="none" with
    # nothing to show, confirmed live against a real report question.
    llm = FakeLLM(["NONE"])
    chart, trace = detect_chart_llm(llm, ["a", "b"], [["x", 1]], "title")
    assert chart is None
    assert trace.method == "clever"
    assert trace.reasoning == "NONE"


def test_detect_chart_llm_reports_when_the_llm_call_itself_fails() -> None:
    llm = FakeLLM([])  # raises RuntimeError on the first call — see FakeLLM
    chart, trace = detect_chart_llm(llm, ["a", "b"], [["x", 1]], "title")
    assert chart is None
    assert trace.method == "clever"
    assert "failed" in trace.reasoning


def test_detect_chart_llm_returns_a_none_method_trace_only_when_there_are_no_rows_to_show_it() -> None:
    chart, trace = detect_chart_llm(FakeLLM([]), ["a", "b"], [], "title")
    assert chart is None
    assert trace.method == "none"


# --- run_sql_agent (the full orchestration) -----------------------------------------


@patch("src.connectors.sql_agent.psycopg2.connect")
def test_run_sql_agent_happy_path_builds_table_and_chart(mock_connect: MagicMock) -> None:
    mock_conn = MagicMock()
    mock_cursor = _cursor_returning(
        ["metric_date", "pressure"], [(date(2026, 8, 5), 3.2), (date(2026, 8, 6), 3.5)]
    )
    mock_conn.cursor.return_value = mock_cursor
    mock_connect.return_value = mock_conn
    llm = FakeLLM(["SELECT metric_date, pressure FROM outlet_hourly"])

    table, chart, trace = run_sql_agent(llm, _connector(), "pressure trend last week")

    assert table == {"columns": ["metric_date", "pressure"], "rows": [["2026-08-05", 3.2], ["2026-08-06", 3.5]]}
    assert chart["series"] == [{"name": "pressure", "values": [3.2, 3.5]}]
    assert len(trace.attempts) == 1
    assert trace.attempts[0].validation_ok
    assert trace.error is None
    assert trace.chart_detection.method == "simple"


@patch("src.connectors.sql_agent.psycopg2.connect")
def test_run_sql_agent_keeps_one_combined_chart_by_default(mock_connect: MagicMock) -> None:
    # Multiple series, but the question never asked for separate charts — stays one dict.
    mock_conn = MagicMock()
    mock_conn.cursor.return_value = _cursor_returning(
        ["metric_date", "pressure", "flow"], [(date(2026, 8, 5), 3.2, 10.0), (date(2026, 8, 6), 3.5, 11.0)]
    )
    mock_connect.return_value = mock_conn
    llm = FakeLLM(["SELECT metric_date, pressure, flow FROM outlet_hourly"])

    _, chart, _ = run_sql_agent(llm, _connector(), "pressure and flow last week")

    assert isinstance(chart, dict)
    assert {s["name"] for s in chart["series"]} == {"pressure", "flow"}


@patch("src.connectors.sql_agent.psycopg2.connect")
def test_run_sql_agent_falls_back_to_separate_charts_when_the_combined_one_is_structurally_impossible(
    mock_connect: MagicMock,
) -> None:
    # No explicit "separate charts" ask here — but pressure and flow are never both
    # non-null on the same row (e.g. a UNION of two device types), so the combined
    # all-series-per-row build can never produce a single usable row. Confirmed live:
    # this must still fall back to one chart per series rather than showing nothing.
    mock_conn = MagicMock()
    mock_conn.cursor.return_value = _cursor_returning(
        ["metric_date", "device_id", "pid", "pressure", "flow"],
        [
            (date(2026, 8, 5), "AA", "in1", 3.2, None), (date(2026, 8, 6), "AA", "in1", 3.5, None),
            (date(2026, 8, 5), "BB", "out1", None, 10.0), (date(2026, 8, 6), "BB", "out1", None, 11.0),
        ],
    )
    mock_connect.return_value = mock_conn
    # Two device_id/pid-style text columns push detect_chart_simple's series check to
    # fail (a series column must be numeric-or-None, text isn't), so it falls through to
    # the "clever" LLM call — scripted here to pick both series anyway, same as the real
    # LLM did live even though the combined build then fails.
    llm = FakeLLM([
        "SELECT metric_date, device_id, pid, pressure, flow FROM outlet_hourly",
        "metric_date\npressure, flow",
    ])

    _, chart, _ = run_sql_agent(llm, _connector(), "pressure and flow last week")

    assert isinstance(chart, list)
    assert {c["series"][0]["name"] for c in chart} == {"pressure", "flow"}


@patch("src.connectors.sql_agent.psycopg2.connect")
def test_run_sql_agent_splits_a_combined_multi_metric_chart_by_metric_when_multiple_devices(
    mock_connect: MagicMock,
) -> None:
    # Confirmed live: a "yesterday report" for a zone with several devices (no explicit
    # "separate charts" ask) came back with ONE combined chart blending all devices'
    # pressure/flow into one wrong zig-zagging line per metric — only times and metric
    # names distinguished anything, no device identity at all. Must split — by metric
    # (not device, confirmed as the wanted default), each metric's chart still
    # separating devices into their own auto-disambiguated lines.
    mock_conn = MagicMock()
    mock_conn.cursor.return_value = _cursor_returning(
        ["device_id", "pid", "metric_date", "pressure", "flow"],
        [
            ("AA", "FC1", date(2026, 8, 5), 3.2, 100.0), ("AA", "FC1", date(2026, 8, 6), 3.5, 101.0),
            ("AA", "FC2", date(2026, 8, 5), 2.1, 50.0), ("AA", "FC2", date(2026, 8, 6), 2.4, 51.0),
        ],
    )
    mock_connect.return_value = mock_conn
    # Two text id columns (device_id, pid) alongside metric_date make the axis
    # ambiguous for detect_chart_simple, so it falls through to the "clever" LLM call —
    # scripted here to pick metric_date as the axis and both metrics as series.
    llm = FakeLLM([
        "SELECT device_id, pid, metric_date, pressure, flow FROM outlet_hourly",
        "metric_date\npressure, flow",
    ])

    _, chart, _ = run_sql_agent(llm, _connector(), "pressure and flow report for this zone yesterday")

    assert isinstance(chart, list)
    assert {c["title"] for c in chart} == {"pressure", "flow"}
    pressure_chart = next(c for c in chart if c["title"] == "pressure")
    assert {s["name"] for s in pressure_chart["series"]} == {"FC1", "FC2"}
    assert next(s for s in pressure_chart["series"] if s["name"] == "FC1")["values"] == [3.2, 3.5]


@patch("src.connectors.sql_agent.psycopg2.connect")
def test_run_sql_agent_splits_by_place_and_metric_when_multiple_places_matched(mock_connect: MagicMock) -> None:
    # "flow and pressure of PlaceA and PlaceB" -> 4 charts (2 places x 2 metrics),
    # reliable regardless of what the SQL joined/selected, since the place mapping
    # comes from the place-doc match, not the query's own output columns.
    mock_conn = MagicMock()
    mock_conn.cursor.return_value = _cursor_returning(
        ["device_id", "pid", "metric_date", "pressure", "flow"],
        [
            ("AA", "FC1", date(2026, 8, 5), 3.2, 100.0), ("AA", "FC1", date(2026, 8, 6), 3.5, 101.0),
            ("BB", "FC2", date(2026, 8, 5), 2.1, 50.0), ("BB", "FC2", date(2026, 8, 6), 2.4, 51.0),
        ],
    )
    mock_connect.return_value = mock_conn
    llm = FakeLLM([
        "SELECT device_id, pid, metric_date, pressure, flow FROM outlet_hourly",
        "metric_date\npressure, flow",
    ])
    matched_places = [
        PlaceDevices("PlaceA", "cuttack", [DevicePoint("outlet", "AA", "FC1", "somewhere")]),
        PlaceDevices("PlaceB", "cuttack", [DevicePoint("outlet", "BB", "FC2", "somewhere else")]),
    ]

    _, chart, _ = run_sql_agent(
        llm, _connector(), "pressure and flow of PlaceA and PlaceB yesterday", matched_places=matched_places,
    )

    assert isinstance(chart, list)
    assert {c["title"] for c in chart} == {"PlaceA — pressure", "PlaceA — flow", "PlaceB — pressure", "PlaceB — flow"}
    place_a_pressure = next(c for c in chart if c["title"] == "PlaceA — pressure")
    assert place_a_pressure["series"] == [{"name": "pressure", "values": [3.2, 3.5]}]


@patch("src.connectors.sql_agent.psycopg2.connect")
def test_run_sql_agent_keeps_the_normal_chart_when_matched_places_dont_actually_diverge_in_the_result(
    mock_connect: MagicMock,
) -> None:
    # Two places were matched to the question, but the WHERE clause the LLM actually
    # wrote only returned rows for one of them — must not force a place split (or drop
    # the other place's rows) just because matched_places has 2 entries.
    mock_conn = MagicMock()
    mock_conn.cursor.return_value = _cursor_returning(
        ["device_id", "pid", "metric_date", "pressure"],
        [("AA", "FC1", date(2026, 8, 5), 3.2), ("AA", "FC1", date(2026, 8, 6), 3.5)],
    )
    mock_connect.return_value = mock_conn
    llm = FakeLLM([
        "SELECT device_id, pid, metric_date, pressure FROM outlet_hourly",
        "metric_date\npressure",
    ])
    matched_places = [
        PlaceDevices("PlaceA", "cuttack", [DevicePoint("outlet", "AA", "FC1", "somewhere")]),
        PlaceDevices("PlaceB", "cuttack", [DevicePoint("outlet", "BB", "FC2", "somewhere else")]),
    ]

    table, chart, _ = run_sql_agent(
        llm, _connector(), "pressure of PlaceA yesterday", matched_places=matched_places,
    )

    assert table["rows"] == [["AA", "FC1", "2026-08-05", 3.2], ["AA", "FC1", "2026-08-06", 3.5]]
    assert isinstance(chart, dict)
    assert chart["series"] == [{"name": "pressure", "values": [3.2, 3.5]}]


@patch("src.connectors.sql_agent.psycopg2.connect")
def test_run_sql_agent_splits_into_separate_charts_when_explicitly_asked(mock_connect: MagicMock) -> None:
    mock_conn = MagicMock()
    mock_conn.cursor.return_value = _cursor_returning(
        ["metric_date", "pressure", "flow"], [(date(2026, 8, 5), 3.2, 10.0), (date(2026, 8, 6), 3.5, 11.0)]
    )
    mock_connect.return_value = mock_conn
    llm = FakeLLM(["SELECT metric_date, pressure, flow FROM outlet_hourly"])

    _, chart, _ = run_sql_agent(llm, _connector(), "pressure and flow last week, separate charts please")

    assert isinstance(chart, list)
    assert {c["series"][0]["name"] for c in chart} == {"pressure", "flow"}
    assert all(len(c["series"]) == 1 for c in chart)


@patch("src.connectors.sql_agent.psycopg2.connect")
def test_run_sql_agent_drops_alias_name_from_the_output_table(mock_connect: MagicMock) -> None:
    # alias_name is fine for the LLM to reference in the SQL (filtering/joining), but
    # it's redundant clutter in the actual answer now that device_place/pid identify
    # each row — must not reach the table the user sees.
    mock_conn = MagicMock()
    mock_conn.cursor.return_value = _cursor_returning(
        ["metric_date", "alias_name", "pressure"], [(date(2026, 8, 5), "ZONE_8", 3.2), (date(2026, 8, 6), "ZONE_8", 3.5)]
    )
    mock_connect.return_value = mock_conn
    llm = FakeLLM(["SELECT metric_date, alias_name, pressure FROM outlet_hourly"])

    table, _, _ = run_sql_agent(llm, _connector(), "pressure trend last week")

    assert table["columns"] == ["metric_date", "pressure"]
    assert table["rows"] == [["2026-08-05", 3.2], ["2026-08-06", 3.5]]


@patch("src.connectors.sql_agent.psycopg2.connect")
def test_run_sql_agent_forwards_place_context_to_generate_sql(mock_connect: MagicMock) -> None:
    mock_conn = MagicMock()
    mock_conn.cursor.return_value = _cursor_returning(["pressure"], [(3.2,)])
    mock_connect.return_value = mock_conn
    llm = FakeLLM(["SELECT pressure FROM outlet_hourly"])

    run_sql_agent(
        llm, _connector(), "pressure at zone 8",
        place_context="Matched place(s): Zone_08 (device_id=AA-BB, pid=FC1)",
    )

    assert "Zone_08 (device_id=AA-BB, pid=FC1)" in llm.calls[0][1]
    mock_conn.close.assert_called_once()


@patch("src.connectors.sql_agent.psycopg2.connect")
def test_run_sql_agent_makes_a_raw_jsonb_column_readable_in_the_table(mock_connect: MagicMock) -> None:
    # The model selected a JSONB column raw despite rule 7 — the table still has to be
    # readable rather than showing "[object Object]" once it reaches the frontend.
    mock_conn = MagicMock()
    mock_conn.cursor.return_value = _cursor_returning(
        ["metric_date", "pressure"], [(date(2026, 9, 3), {"00:00": 3.1, "01:00": 3.4})]
    )
    mock_connect.return_value = mock_conn
    llm = FakeLLM(["SELECT metric_date, pressure FROM outlet_hourly"])

    table, _chart, _trace = run_sql_agent(llm, _connector(), "pressure yesterday")

    assert table["rows"] == [["2026-09-03", '{"00:00": 3.1, "01:00": 3.4}']]


@patch("src.connectors.sql_agent.psycopg2.connect")
def test_run_sql_agent_retries_once_after_a_hallucinated_column_then_succeeds(mock_connect: MagicMock) -> None:
    mock_conn = MagicMock()
    mock_cursor = _cursor_returning(["pressure"], [(3.2,), (3.5,)])
    mock_conn.cursor.return_value = mock_cursor
    mock_connect.return_value = mock_conn
    llm = FakeLLM(["SELECT made_up_col FROM outlet_hourly", "SELECT pressure FROM outlet_hourly"])

    table, _chart, trace = run_sql_agent(llm, _connector(), "pressure readings")

    assert table is not None
    assert len(trace.attempts) == 2
    assert not trace.attempts[0].validation_ok
    assert "made_up_col" in trace.attempts[0].validation_reason
    assert trace.attempts[1].validation_ok
    # the second generate_sql call was told exactly why the first one failed
    retry_prompt = llm.calls[1][0]
    assert "made_up_col" in retry_prompt
    assert "made_up_col" in retry_prompt.split("failed:")[1] or "Unknown column" in retry_prompt


@patch("src.connectors.sql_agent.psycopg2.connect")
def test_run_sql_agent_gives_up_after_max_attempts_and_reports_no_data(mock_connect: MagicMock) -> None:
    mock_conn = MagicMock()
    mock_connect.return_value = mock_conn
    llm = FakeLLM(["SELECT made_up_col FROM outlet_hourly", "SELECT still_bad FROM outlet_hourly"])

    table, chart, trace = run_sql_agent(llm, _connector(), "pressure readings")

    assert table is None
    assert chart is None
    assert trace.error == "All attempts failed validation or execution."
    assert len(trace.attempts) == 2
    mock_conn.close.assert_called_once()


@patch("src.connectors.sql_agent.psycopg2.connect")
def test_run_sql_agent_retries_after_a_real_db_execution_error_and_rolls_back(mock_connect: MagicMock) -> None:
    mock_conn = MagicMock()
    bad_cursor = MagicMock()
    bad_cursor.execute.side_effect = [None, None, Exception("relation does not exist")]
    good_cursor = _cursor_returning(["pressure"], [(3.2,), (3.5,)])
    mock_conn.cursor.side_effect = [bad_cursor, good_cursor]
    mock_connect.return_value = mock_conn
    llm = FakeLLM(["SELECT pressure FROM outlet_hourly", "SELECT pressure FROM outlet_hourly"])

    table, _chart, trace = run_sql_agent(llm, _connector(), "pressure readings")

    assert table is not None
    assert trace.attempts[0].execution_error == "relation does not exist"
    mock_conn.rollback.assert_called_once()


def test_run_sql_agent_returns_none_without_a_schema_doc() -> None:
    llm = FakeLLM([])
    table, chart, trace = run_sql_agent(llm, _connector(schema_doc=None), "pressure readings")
    assert table is None and chart is None
    assert "schema_doc" in trace.error
    assert llm.calls == []  # never even asked the model to write SQL


def test_run_sql_agent_returns_none_without_introspected_schema() -> None:
    connector = _connector()
    connector["schema_introspected"] = "{}"
    llm = FakeLLM([])
    table, chart, trace = run_sql_agent(llm, connector, "pressure readings")
    assert table is None and chart is None
    assert "introspected schema" in trace.error


# --- connector row plumbing (the real SQLite round-trip, not a plain dict) ---------


def test_space_postgres_connector_reads_the_stored_schema_fields() -> None:
    space_id, _connector_id = _make_space_with_postgres_connector(
        schema_doc="outlet_hourly: hourly readings.", schema_introspected=json.dumps(SCHEMA)
    )
    row = space_postgres_connector(space_id)
    assert row["database"] == "org_core_db"
    assert row["schema_doc"] == "outlet_hourly: hourly readings."
    assert json.loads(row["schema_introspected"]) == SCHEMA


def test_space_postgres_connector_is_none_for_a_space_with_no_connector() -> None:
    assert space_postgres_connector(new_id()) is None


@patch("src.connectors.sql_agent.psycopg2.connect")
def test_refresh_schema_introspection_stores_the_live_schema_on_the_connector_row(mock_connect: MagicMock) -> None:
    _space_id, connector_id = _make_space_with_postgres_connector()
    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_cursor.fetchall.return_value = [
        ("outlet_hourly", "device_id", "text"), ("outlet_hourly", "pressure", "double precision"),
    ]
    mock_conn.cursor.return_value = mock_cursor
    mock_connect.return_value = mock_conn

    schema = refresh_schema_introspection(connector_id)

    assert schema == {"outlet_hourly": {"device_id": "text", "pressure": "double precision"}}
    with connect(settings.db_path) as conn:
        stored = conn.execute(
            "SELECT schema_introspected FROM connectors WHERE id=?", (connector_id,)
        ).fetchone()["schema_introspected"]
    assert json.loads(stored) == schema
    mock_conn.close.assert_called_once()


@patch("src.connectors.sql_agent.psycopg2.connect")
def test_refresh_schema_introspection_returns_none_on_connection_failure(mock_connect: MagicMock) -> None:
    _space_id, connector_id = _make_space_with_postgres_connector()
    mock_connect.side_effect = ConnectionError("boom")
    assert refresh_schema_introspection(connector_id) is None


def test_refresh_schema_introspection_returns_none_for_an_unknown_connector() -> None:
    assert refresh_schema_introspection(new_id()) is None
