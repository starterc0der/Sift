from __future__ import annotations

import contextvars
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

from src.db import connect, init_db, new_id, now
from src.llm_client import LLMClient, record_llm_calls


def _ok(text: str) -> Mock:
    response = Mock(status_code=200, ok=True)
    response.json.return_value = {"choices": [{"message": {"content": text}}], "usage": {"total_tokens": 7}}
    return response


@patch("src.llm_client.requests.post")
def test_llm_calls_are_recorded_with_prompt_reply_and_caller(mock_post: Mock) -> None:
    mock_post.return_value = _ok("answer")
    client = LLMClient("http://x", "k", "m")
    calls = record_llm_calls()

    def rewrite() -> str:
        return client.complete("q", system="sys", history=[("user", "earlier")])

    rewrite()
    # A worker thread with a copied context (Pipeline's pattern) appends to the same list.
    with ThreadPoolExecutor(1) as pool:
        pool.submit(contextvars.copy_context().run, client.complete, "q2").result()

    assert len(calls) == 2
    first = calls[0]
    assert first["step"].endswith("rewrite") and first["reply"] == "answer"
    assert [m["role"] for m in first["messages"]] == ["system", "user", "user"]
    assert first["usage"] == {"total_tokens": 7} and first["error"] == "" and first["ms"] >= 0


@patch("src.llm_client.requests.post")
def test_failed_llm_call_is_recorded_with_its_error(mock_post: Mock) -> None:
    mock_post.return_value = Mock(status_code=400, ok=False, text="bad request")
    calls = record_llm_calls()
    try:
        LLMClient("http://x", "k", "m").complete("q")
    except RuntimeError:
        pass
    assert "400" in calls[0]["error"] and calls[0]["usage"] is None


def test_trace_sessions_lists_chats_with_question_count_and_users(tmp_path, monkeypatch) -> None:
    from src.api import user_routes

    db_path = str(tmp_path / "app.db")
    init_db(db_path)
    monkeypatch.setattr(user_routes.settings, "db_path", db_path)
    space_id, chat_id, user_id = new_id(), new_id(), new_id()
    with connect(db_path) as conn:
        conn.execute("INSERT INTO spaces (id, name, created_at, updated_at) VALUES (?, 'Demo', ?, ?)",
                     (space_id, now(), now()))
        conn.execute("INSERT INTO users (id, email, name, password_hash, role, token_version, created_at) "
                     "VALUES (?, 'a@b.c', 'Asha', 'x', 'user', 0, ?)", (user_id, now()))
        conn.execute("INSERT INTO chats (id, space_id, created_at, updated_at) VALUES (?, ?, ?, ?)",
                     (chat_id, space_id, now(), now()))
        for seq, role in enumerate(["user", "assistant", "user", "assistant"]):
            conn.execute("INSERT INTO messages (id, chat_id, seq, role, content, user_id, created_at) "
                         "VALUES (?, ?, ?, ?, 'x', ?, ?)", (new_id(), chat_id, seq, role, user_id, now()))
        conn.execute("INSERT INTO chats (id, space_id, created_at, updated_at) VALUES (?, ?, ?, ?)",
                     (new_id(), space_id, now(), now()))  # an empty chat still lists, with 0 questions

    sessions = user_routes.trace_sessions()["sessions"]
    by_id = {s["id"]: s for s in sessions}
    assert by_id[chat_id]["questions"] == 2 and by_id[chat_id]["users"] == "Asha"
    assert by_id[chat_id]["space_name"] == "Demo"
    assert sorted(s["questions"] for s in sessions) == [0, 2]
