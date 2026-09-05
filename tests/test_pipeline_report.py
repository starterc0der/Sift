from __future__ import annotations

from unittest.mock import patch

from src.config import Settings
from src.connectors.sql_agent import ChartDetectionTrace, SqlAgentTrace, SqlAttemptTrace
from src.index.schema import CodeChunk
from src.pipeline import Pipeline

PLACE_DOC = """\
## Zone_08_Krushak_Bazar
ULB: cuttack
Inlet: device_id=00-00-54-5F-05-FC, pid=FC1, location=ESR
Outlets (sub-places):
- device_id=00-00-54-5F-05-FC, pid=FC3, sub_place=Mahtab_Nagar
"""


def _pipeline_stub() -> Pipeline:
    pipeline = Pipeline.__new__(Pipeline)
    pipeline.settings = Settings()
    pipeline.llm = object()  # never actually called — run_sql_agent is mocked below
    return pipeline


def _chunk(code: str) -> CodeChunk:
    return CodeChunk(
        id="c1", space_id="demo", source_id="src1", file_path="ctc device data",
        language="text", symbol_name=None, start_line=1, end_line=1, code=code,
    )


def _agent_trace(**overrides) -> SqlAgentTrace:
    fields = dict(question="q", schema_doc_chars=1, final_sql="SELECT ... LIMIT 2000")
    fields.update(overrides)
    return SqlAgentTrace(**fields)


@patch("src.pipeline.run_sql_agent")
@patch("src.pipeline.space_postgres_connector")
def test_try_report_answer_returns_none_without_a_connector(mock_connector, mock_run) -> None:
    mock_connector.return_value = None
    pipeline = _pipeline_stub()

    assert pipeline._try_report_answer("pressure last week", "space1", []) is None
    mock_run.assert_not_called()


@patch("src.pipeline.run_sql_agent")
@patch("src.pipeline.space_postgres_connector")
def test_try_report_answer_returns_none_without_a_schema_doc(mock_connector, mock_run) -> None:
    mock_connector.return_value = {"schema_doc": None}
    pipeline = _pipeline_stub()

    assert pipeline._try_report_answer("pressure last week", "space1", []) is None
    mock_run.assert_not_called()


@patch("src.pipeline.run_sql_agent")
@patch("src.pipeline.space_postgres_connector")
def test_try_report_answer_sends_the_matched_place_s_real_device_ids_as_context(mock_connector, mock_run) -> None:
    # This is the whole point of _build_place_context: the SQL-writing LLM gets the
    # REAL device_id/pid for "zone 8" instead of having to guess one from the name.
    mock_connector.return_value = {"schema_doc": "outlet_hourly: hourly readings."}
    table = {"columns": ["metric_date", "pressure"], "rows": [["2026-08-05", 3.2]]}
    mock_run.return_value = (table, None, _agent_trace())
    pipeline = _pipeline_stub()

    pipeline._try_report_answer("pressure report for zone 8", "space1", [_chunk(PLACE_DOC)])

    place_context = mock_run.call_args.kwargs["place_context"]
    assert "Zone_08_Krushak_Bazar" in place_context
    assert "device_id=00-00-54-5F-05-FC" in place_context
    assert "pid=FC1" in place_context and "pid=FC3" in place_context
    assert "location=ESR" in place_context and "location=Mahtab_Nagar" in place_context


@patch("src.pipeline.run_sql_agent")
@patch("src.pipeline.space_postgres_connector")
def test_try_report_answer_still_tries_with_no_place_match_at_all(mock_connector, mock_run) -> None:
    # A place match is optional context, not a requirement — the LLM can still filter
    # by whatever name the question itself used (confirmed live, see sql_agent.py).
    mock_connector.return_value = {"schema_doc": "device_tab: device catalog."}
    table = {"columns": ["alias_name"], "rows": [["ZONE_11"], ["ZONE_29"]]}
    mock_run.return_value = (table, None, _agent_trace())
    pipeline = _pipeline_stub()

    result = pipeline._try_report_answer(
        "which outlets are registered in bhubaneswar", "space1", [_chunk(PLACE_DOC)]
    )

    assert result is not None
    assert mock_run.call_args.kwargs["place_context"] == ""
    tool_trace = result[3]
    assert tool_trace.matched_places == []


@patch("src.pipeline.run_sql_agent")
@patch("src.pipeline.space_postgres_connector")
def test_try_report_answer_builds_table_chart_and_trace_from_run_sql_agent(mock_connector, mock_run) -> None:
    mock_connector.return_value = {"schema_doc": "outlet_hourly: hourly readings."}
    table = {"columns": ["metric_date", "pressure"], "rows": [["2026-08-05", 3.2]]}
    chart = {"title": "t", "kind": "trend", "categories": ["2026-08-05"], "series": [{"name": "pressure", "values": [3.2]}]}
    agent_trace = _agent_trace(
        attempts=[SqlAttemptTrace(attempt=1, sql="SELECT metric_date, pressure FROM outlet_hourly", validation_ok=True, validation_reason="")],
        final_sql="SELECT metric_date, pressure FROM outlet_hourly LIMIT 2000",
        columns=["metric_date", "pressure"], row_count=1,
        chart_detection=ChartDetectionTrace(method="simple", axis_column="metric_date", series_columns=["pressure"]),
    )
    mock_run.return_value = (table, chart, agent_trace)
    pipeline = _pipeline_stub()

    result = pipeline._try_report_answer("pressure report for zone 8", "space1", [_chunk(PLACE_DOC)])

    assert result is not None
    text, out_table, out_chart, tool_trace = result
    assert text == ""  # rows present -> no "no data" text, the table/chart carry the answer
    assert out_table is table
    assert out_chart is chart
    assert tool_trace.matched_places == ["Zone_08_Krushak_Bazar"]
    assert tool_trace.final_sql == agent_trace.final_sql
    assert tool_trace.attempts == agent_trace.attempts
    assert tool_trace.chart_detection == agent_trace.chart_detection
    assert mock_run.call_args.args == (pipeline.llm, mock_connector.return_value, "pressure report for zone 8")


@patch("src.pipeline.run_sql_agent")
@patch("src.pipeline.space_postgres_connector")
def test_try_report_answer_says_so_when_the_query_ran_but_found_no_rows(mock_connector, mock_run) -> None:
    mock_connector.return_value = {"schema_doc": "outlet_hourly: hourly readings."}
    table = {"columns": ["metric_date", "pressure"], "rows": []}
    mock_run.return_value = (table, None, _agent_trace())
    pipeline = _pipeline_stub()

    text, _table, _chart, _tool_trace = pipeline._try_report_answer("pressure report for zone 8", "space1", [])

    assert text == "No report data found for this question."


@patch("src.pipeline.run_sql_agent")
@patch("src.pipeline.space_postgres_connector")
def test_try_report_answer_returns_none_when_every_attempt_failed(mock_connector, mock_run) -> None:
    mock_connector.return_value = {"schema_doc": "outlet_hourly: hourly readings."}
    mock_run.return_value = (None, None, _agent_trace(error="All attempts failed validation or execution."))
    pipeline = _pipeline_stub()

    assert pipeline._try_report_answer("pressure report for zone 8", "space1", []) is None
