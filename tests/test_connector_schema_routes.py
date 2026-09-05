from __future__ import annotations

import json
from unittest.mock import patch

import pytest
from cryptography.fernet import Fernet
from fastapi import HTTPException

from src.api.connector_routes import (
    CreateConnectorRequest,
    SchemaDocRequest,
    create_connector,
    get_schema_doc,
    set_schema_doc,
)
from src.config import settings
from src.db import connect, init_db, new_id, now

SCHEMA = {"outlet_hourly": {"device_id": "text", "pressure": "double precision"}}


@pytest.fixture(autouse=True)
def _isolated_db_and_key(tmp_path, monkeypatch):
    db_path = str(tmp_path / "app.db")
    monkeypatch.setattr(settings, "db_path", db_path)
    monkeypatch.setattr(settings, "connector_encryption_key", Fernet.generate_key().decode())
    init_db(db_path)


def _make_space() -> str:
    space_id = new_id()
    with connect(settings.db_path) as conn:
        conn.execute(
            "INSERT INTO spaces (id, name, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (space_id, "Demo", now(), now()),
        )
    return space_id


def _make_postgres_connector(space_id: str) -> str:
    request = CreateConnectorRequest(
        kind="postgres", host="h", port=5432, database="org_core_db", username="u", password="p", name="Org DB",
    )
    with patch("src.api.connector_routes.test_postgres", return_value=(True, "Connected.")):
        created = create_connector(space_id, request)
    return created["id"]


@patch("src.api.connector_routes.refresh_schema_introspection")
def test_set_schema_doc_stores_it_and_introspects(mock_refresh) -> None:
    mock_refresh.return_value = SCHEMA
    connector_id = _make_postgres_connector(_make_space())

    result = set_schema_doc(connector_id, SchemaDocRequest(schema_doc="outlet_hourly: hourly readings."))

    assert result == {"ok": True, "message": "Schema doc saved; introspected 1 table(s).", "tables": ["outlet_hourly"]}
    mock_refresh.assert_called_once_with(connector_id)


def _write_schema_introspected(connector_id: str) -> dict:
    """Stand-in for what the REAL refresh_schema_introspection does after a successful
    connect+introspect (see test_sql_agent.py for that part, mocked out here so this
    test can focus on the route's own read/write of schema_doc)."""
    with connect(settings.db_path) as conn:
        conn.execute(
            "UPDATE connectors SET schema_introspected=? WHERE id=?", (json.dumps(SCHEMA), connector_id)
        )
    return SCHEMA


@patch("src.api.connector_routes.refresh_schema_introspection")
def test_get_schema_doc_returns_what_was_saved(mock_refresh) -> None:
    connector_id = _make_postgres_connector(_make_space())
    mock_refresh.side_effect = lambda cid: _write_schema_introspected(cid)
    set_schema_doc(connector_id, SchemaDocRequest(schema_doc="outlet_hourly: hourly readings."))

    result = get_schema_doc(connector_id)

    assert result == {"schema_doc": "outlet_hourly: hourly readings.", "tables": ["outlet_hourly"]}


@patch("src.api.connector_routes.refresh_schema_introspection")
def test_set_schema_doc_reports_when_introspection_cannot_connect(mock_refresh) -> None:
    mock_refresh.return_value = None
    connector_id = _make_postgres_connector(_make_space())

    result = set_schema_doc(connector_id, SchemaDocRequest(schema_doc="outlet_hourly: hourly readings."))

    assert result["ok"] is False
    assert "couldn't connect" in result["message"]


def test_set_schema_doc_rejects_a_redis_connector() -> None:
    space_id = _make_space()
    request = CreateConnectorRequest(kind="redis", host="h", port=6379, password="p", name="Redis")
    with patch("src.api.connector_routes.test_redis", return_value=(True, "Connected.")):
        created = create_connector(space_id, request)

    with pytest.raises(HTTPException) as exc_info:
        set_schema_doc(created["id"], SchemaDocRequest(schema_doc="whatever"))

    assert "postgres connector" in exc_info.value.detail
