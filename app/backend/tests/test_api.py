"""
Tests for all FastAPI API endpoints.

Uses httpx AsyncClient with ASGITransport — no real server needed.
Global db/vector_db singletons are monkeypatched with isolated test instances.
"""
import json
import uuid
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import httpx

from helpers import _make_project_meta, _fake_vector


# ── test client factory ───────────────────────────────────────────────────────

@pytest.fixture()
async def client(tmp_path, test_db, test_vector_db, monkeypatch):
    """AsyncClient wired to the FastAPI app with isolated storage."""
    # Patch the global singletons used by routes
    monkeypatch.setattr("storage.metadata_db.db",  test_db,        raising=False)
    monkeypatch.setattr("storage.vector_db.vector_db", test_vector_db, raising=False)

    # Patch them in every route module too
    for module in ["routes.chat", "routes.projects", "routes.index",
                   "routes.clone", "routes.system", "main"]:
        try:
            monkeypatch.setattr(f"{module}.db", test_db, raising=False)
        except AttributeError:
            pass

    from main import app
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://localhost",
        headers={"host": "localhost"},
    ) as ac:
        yield ac


# ═══════════════════════════════════════════════════════════════════════════════
# GET /api/health
# ═══════════════════════════════════════════════════════════════════════════════

async def test_health_returns_200(client):
    r = await client.get("/api/health")
    assert r.status_code == 200


async def test_health_response_shape(client):
    r = await client.get("/api/health")
    body = r.json()
    assert "status" in body
    assert "services" in body
    assert body["status"] in ("healthy", "unhealthy")


async def test_health_services_includes_dbs(client):
    r = await client.get("/api/health")
    services = r.json()["services"]
    assert "metadata_db" in services
    assert "vector_db" in services


# ═══════════════════════════════════════════════════════════════════════════════
# Host / Origin middleware security
# ═══════════════════════════════════════════════════════════════════════════════

async def test_invalid_host_header_blocked():
    from main import app
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://evil.com",
                                  headers={"host": "evil.com"}) as ac:
        r = await ac.get("/api/health")
    assert r.status_code == 403


async def test_invalid_origin_blocked():
    from main import app
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://localhost",
                                  headers={"host": "localhost",
                                           "origin": "http://malicious.com"}) as ac:
        r = await ac.get("/api/health")
    assert r.status_code == 403


async def test_no_origin_header_allowed(client):
    """Requests without Origin header (e.g. direct API calls) should pass."""
    r = await client.get("/api/health")
    assert r.status_code == 200


# ═══════════════════════════════════════════════════════════════════════════════
# GET /api/config  and  PUT /api/config
# ═══════════════════════════════════════════════════════════════════════════════

async def test_get_config_returns_200(client):
    r = await client.get("/api/config")
    assert r.status_code == 200


async def test_get_config_no_raw_secrets(client):
    """The GET config must not leak API keys."""
    r = await client.get("/api/config")
    body = r.json()
    assert "cloud_api_key" not in body
    assert "github_token" not in body
    # Boolean flags are OK
    assert "cloud_api_configured" in body
    assert "github_token_configured" in body


async def test_put_config_valid_field(client, tmp_path, monkeypatch):
    """Updating a safe field should return 200 and reflect the change."""
    # Patch update_env_file and reload_settings so we don't touch real .env
    monkeypatch.setattr("routes.system.update_env_file", lambda _: None)
    monkeypatch.setattr("routes.system.reload_settings",  lambda:  None)

    r = await client.put("/api/config", json={"max_search_results": 10})
    assert r.status_code == 200


async def test_put_config_invalid_value_rejected(client):
    """Pydantic validation: max_search_results > 50 must be rejected."""
    r = await client.put("/api/config", json={"max_search_results": 9999})
    assert r.status_code == 422


async def test_put_config_empty_body_is_noop(client, monkeypatch):
    monkeypatch.setattr("routes.system.update_env_file", lambda _: None)
    monkeypatch.setattr("routes.system.reload_settings",  lambda:  None)
    r = await client.put("/api/config", json={})
    assert r.status_code == 200


async def test_get_config_exposes_route_gemini_and_embeddings(client):
    """The settings page shows the real provider chain and read-only embedding info."""
    body = (await client.get("/api/config")).json()
    for key in ("llm_route", "gemini_model", "gemini_configured",
                "embedding_provider", "embedding_model", "embedding_dimensions"):
        assert key in body
    assert "google_api_key" not in body


def _capture_env_writes(monkeypatch) -> list[dict]:
    writes: list[dict] = []
    monkeypatch.setattr("routes.system.update_env_file", writes.append)
    monkeypatch.setattr("routes.system.reload_settings", lambda: None)
    return writes


async def test_put_config_normalises_llm_route(client, monkeypatch):
    writes = _capture_env_writes(monkeypatch)
    r = await client.put("/api/config", json={"llm_route": " Gemini , groq "})
    assert r.status_code == 200
    assert writes[-1]["LLM_ROUTE"] == "gemini,groq"


@pytest.mark.parametrize("route", ["", "openai", "groq,groq"])
async def test_put_config_rejects_bad_llm_route(client, route):
    r = await client.put("/api/config", json={"llm_route": route})
    assert r.status_code == 422


async def test_put_config_ignores_reindex_only_fields(client, monkeypatch):
    """Embedding dims/model and chunking aren't editable: they'd break the index."""
    writes = _capture_env_writes(monkeypatch)
    r = await client.put("/api/config", json={
        "embedding_dimensions": 1536,
        "ollama_embed_model": "other-model",
        "chunk_max_tokens": 300,
        "chunk_overlap_lines": 0,
    })
    assert r.status_code == 200
    assert writes == []  # nothing editable in the body → no .env write


async def test_put_config_groq_key_fills_default_endpoint(client, monkeypatch):
    writes = _capture_env_writes(monkeypatch)
    monkeypatch.setattr("routes.system.settings.CLOUD_API_BASE_URL", None)
    monkeypatch.setattr("routes.system.settings.CLOUD_API_PROVIDER", None)

    r = await client.put("/api/config", json={"cloud_api_key": "gsk_test"})

    assert r.status_code == 200
    assert writes[-1]["CLOUD_API_KEY"] == "gsk_test"
    assert writes[-1]["CLOUD_API_BASE_URL"] == "https://api.groq.com/openai/v1"
    assert writes[-1]["CLOUD_API_PROVIDER"] == "Groq"


async def test_put_config_groq_key_keeps_existing_endpoint(client, monkeypatch):
    writes = _capture_env_writes(monkeypatch)
    monkeypatch.setattr("routes.system.settings.CLOUD_API_BASE_URL", "https://proxy.example/v1")

    await client.put("/api/config", json={"cloud_api_key": "gsk_test"})

    assert "CLOUD_API_BASE_URL" not in writes[-1]


# ═══════════════════════════════════════════════════════════════════════════════
# GET /api/projects
# ═══════════════════════════════════════════════════════════════════════════════

async def test_get_projects_empty(client):
    r = await client.get("/api/projects")
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == 0
    assert body["projects"] == []


async def test_get_projects_lists_projects(client, test_db, tmp_path):
    pid = str(uuid.uuid4())
    meta = _make_project_meta(pid, tmp_path / "r")
    test_db.create_project(meta)

    r = await client.get("/api/projects")
    assert r.status_code == 200
    assert r.json()["total"] == 1


# ═══════════════════════════════════════════════════════════════════════════════
# GET /api/projects/:id
# ═══════════════════════════════════════════════════════════════════════════════

async def test_get_project_not_found(client):
    r = await client.get("/api/projects/nonexistent-id")
    assert r.status_code == 404


async def test_get_project_found(client, test_db, tmp_path):
    pid = str(uuid.uuid4())
    meta = _make_project_meta(pid, tmp_path / "r")
    test_db.create_project(meta)

    r = await client.get(f"/api/projects/{pid}")
    assert r.status_code == 200
    assert r.json()["id"] == pid


# ═══════════════════════════════════════════════════════════════════════════════
# DELETE /api/projects/:id
# ═══════════════════════════════════════════════════════════════════════════════

async def test_delete_project_not_found(client):
    r = await client.delete("/api/projects/nonexistent")
    assert r.status_code == 404


async def test_delete_project_ok(client, test_db, tmp_path, test_vector_db, monkeypatch):
    pid = str(uuid.uuid4())
    clone = tmp_path / "repo"
    clone.mkdir()
    meta = _make_project_meta(pid, clone)
    test_db.create_project(meta)

    monkeypatch.setattr("routes.projects.vector_db", test_vector_db)

    r = await client.delete(f"/api/projects/{pid}")
    assert r.status_code == 200
    assert r.json()["success"] is True


# ═══════════════════════════════════════════════════════════════════════════════
# GET /api/models
# ═══════════════════════════════════════════════════════════════════════════════

async def test_get_models_returns_list(client, monkeypatch):
    mock_llm = MagicMock()
    mock_llm.list_models = AsyncMock(return_value=[
        {"id": "ollama:qwen2.5-coder:7b", "name": "qwen2.5-coder:7b", "provider": "Ollama"}
    ])
    monkeypatch.setattr("routes.chat.llm_service", mock_llm)

    r = await client.get("/api/models")
    assert r.status_code == 200
    assert "models" in r.json()
    assert len(r.json()["models"]) == 1


# ═══════════════════════════════════════════════════════════════════════════════
# POST /api/chat
# ═══════════════════════════════════════════════════════════════════════════════

async def test_chat_project_not_found(client, monkeypatch):
    """Chatting with a non-existent project must return an SSE error event."""
    r = await client.post("/api/chat", json={
        "project_id": "does-not-exist",
        "message": "hello",
    })
    assert r.status_code == 200  # SSE always 200
    assert b"error" in r.content


async def test_chat_project_not_indexed(client, test_db, tmp_path, monkeypatch):
    """Chatting with a CLONED (not indexed) project must return an SSE error."""
    from models import ProjectStatus
    pid = str(uuid.uuid4())
    meta = _make_project_meta(pid, tmp_path / "r", status="cloned")
    test_db.create_project(meta)
    monkeypatch.setattr("routes.chat.db", test_db)

    r = await client.post("/api/chat", json={
        "project_id": pid,
        "message": "what does this do?",
    })
    assert r.status_code == 200
    assert b"error" in r.content


async def test_chat_streams_agent_events(client, test_db, tmp_path, monkeypatch):
    """The agent's graph events translate into the chat SSE schema.

    Tool results become one cumulative `sources` event emitted before the first
    token, so the frontend's searching state clears at the right time.
    """
    from langchain_core.messages import AIMessageChunk, ToolMessage

    from models import SearchResult
    from services.agent_graph import AgentRun

    pid = str(uuid.uuid4())
    meta = _make_project_meta(pid, tmp_path / "r", status="indexed")
    test_db.create_project(meta)

    monkeypatch.setattr("routes.chat.db", test_db)

    result = SearchResult(
        chunk_id="c1", text="def login(): ...", file_path="app/auth.py",
        language="python", line_start=1, line_end=5, chunk_type="function",
        relevance_score=0.9,
    )

    class FakeGraph:
        async def astream_events(self, inputs, config=None, version=None):
            # The graph's route node reports the intent and prompt size
            yield {
                "event": "on_chain_end",
                "name": "route",
                "data": {"output": {"intent": "code", "token_count": 99, "messages": []}},
            }
            yield {
                "event": "on_tool_end",
                "name": "search_codebase",
                "data": {"output": ToolMessage(
                    content="formatted", tool_call_id="t1", artifact=[result]
                )},
            }
            for tok in ["Hello", " world"]:
                yield {
                    "event": "on_chat_model_stream",
                    "data": {"chunk": AIMessageChunk(content=tok)},
                }

    async def _fake_build(**kwargs):
        return AgentRun(runnable=FakeGraph(), inputs={"messages": []})

    monkeypatch.setattr("routes.chat.build_agent_run", _fake_build)

    mock_llm = MagicMock()
    mock_llm.generate_title = AsyncMock(return_value="A title")
    monkeypatch.setattr("routes.chat.llm_service", mock_llm)

    r = await client.post("/api/chat", json={
        "project_id": pid,
        "message": "how does auth work?",
    })

    assert r.status_code == 200
    content = r.text
    # the router's decision goes out first, then sources before the first token
    assert content.index("event: intent") < content.index("event: sources")
    assert '"intent": "code"' in content
    assert content.index("event: sources") < content.index("event: token")
    assert "app/auth.py" in content
    assert '"token_count": 99' in content  # read from the route node's event
    assert "Hello" in content
    assert "done" in content


def _install_streaming_graph(monkeypatch, tokens, then_raise=None):
    """A fake agent that streams `tokens`, then optionally raises."""
    from langchain_core.messages import AIMessageChunk

    from services.agent_graph import AgentRun

    class FakeGraph:
        async def astream_events(self, inputs, config=None, version=None):
            for tok in tokens:
                yield {
                    "event": "on_chat_model_stream",
                    "data": {"chunk": AIMessageChunk(content=tok)},
                }
            if then_raise:
                raise then_raise

    async def _fake_build(**kwargs):
        return AgentRun(runnable=FakeGraph(), inputs={"messages": []})

    monkeypatch.setattr("routes.chat.build_agent_run", _fake_build)
    mock_llm = MagicMock()
    mock_llm.generate_title = AsyncMock(return_value="A title")
    monkeypatch.setattr("routes.chat.llm_service", mock_llm)


def _only_conversation(test_db, pid):
    convs = test_db.list_conversations(pid, 10)
    assert len(convs) == 1
    return test_db.get_conversation_messages(convs[0]["id"])


async def test_chat_error_mid_stream_saves_partial_reply(client, test_db, tmp_path, monkeypatch):
    """A provider failure after some tokens keeps them, marked as interrupted."""
    from routes.chat import _INTERRUPTED_NOTE

    pid = str(uuid.uuid4())
    test_db.create_project(_make_project_meta(pid, tmp_path / "r", status="indexed"))
    monkeypatch.setattr("routes.chat.db", test_db)
    _install_streaming_graph(monkeypatch, ["Partial", " answer"], RuntimeError("429 quota"))

    r = await client.post("/api/chat", json={"project_id": pid, "message": "how?"})

    assert "event: error" in r.text
    messages = _only_conversation(test_db, pid)
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[1]["content"] == f"Partial answer\n\n{_INTERRUPTED_NOTE}"


async def test_chat_client_disconnect_saves_partial_reply(test_db, tmp_path, monkeypatch):
    """Closing the stream mid-answer (the browser went away) still saves the reply.

    Starlette stops a disconnected stream by closing its generator, which
    raises GeneratorExit inside it: `except Exception` never sees that.
    """
    from models import ChatRequest
    from routes.chat import _INTERRUPTED_NOTE, chat

    pid = str(uuid.uuid4())
    test_db.create_project(_make_project_meta(pid, tmp_path / "r", status="indexed"))
    monkeypatch.setattr("routes.chat.db", test_db)
    _install_streaming_graph(monkeypatch, ["One", " two", " three"])

    response = await chat(ChatRequest(project_id=pid, message="how?"))
    stream = response.body_iterator
    received = []
    async for chunk in stream:
        received.append(chunk)
        if '" two"' in chunk:
            break
    await stream.aclose()

    messages = _only_conversation(test_db, pid)
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[1]["content"] == f"One two\n\n{_INTERRUPTED_NOTE}"


async def test_chat_complete_reply_has_no_interrupted_note(client, test_db, tmp_path, monkeypatch):
    from routes.chat import _INTERRUPTED_NOTE

    pid = str(uuid.uuid4())
    test_db.create_project(_make_project_meta(pid, tmp_path / "r", status="indexed"))
    monkeypatch.setattr("routes.chat.db", test_db)
    _install_streaming_graph(monkeypatch, ["Done", "."])

    r = await client.post("/api/chat", json={"project_id": pid, "message": "how?"})

    assert "event: done" in r.text
    messages = _only_conversation(test_db, pid)
    assert len(messages) == 2
    assert messages[1]["content"] == "Done."
    assert _INTERRUPTED_NOTE not in messages[1]["content"]


async def test_chat_invalid_empty_message(client):
    r = await client.post("/api/chat", json={
        "project_id": "x",
        "message": "",  # min_length=1
    })
    assert r.status_code == 422


async def test_chat_message_too_long(client):
    r = await client.post("/api/chat", json={
        "project_id": "x",
        "message": "a" * 1001,  # max_length=1000
    })
    assert r.status_code == 422


# ═══════════════════════════════════════════════════════════════════════════════
# GET /api/conversations/:project_id
# ═══════════════════════════════════════════════════════════════════════════════

async def test_list_conversations_no_project(client, monkeypatch):
    monkeypatch.setattr("routes.chat.db", MagicMock(
        get_project=MagicMock(return_value=None)
    ))
    r = await client.get("/api/conversations/missing-proj")
    assert r.status_code == 404


async def test_list_conversations_empty(client, test_db, tmp_path, monkeypatch):
    pid = str(uuid.uuid4())
    meta = _make_project_meta(pid, tmp_path / "r")
    test_db.create_project(meta)
    monkeypatch.setattr("routes.chat.db", test_db)

    r = await client.get(f"/api/conversations/{pid}")
    assert r.status_code == 200
    assert r.json()["conversations"] == []


# ═══════════════════════════════════════════════════════════════════════════════
# DELETE /api/conversations/:project_id/:conversation_id
# ═══════════════════════════════════════════════════════════════════════════════

async def test_delete_conversation_not_found(client, test_db, tmp_path, monkeypatch):
    pid = str(uuid.uuid4())
    meta = _make_project_meta(pid, tmp_path / "r")
    test_db.create_project(meta)
    monkeypatch.setattr("routes.chat.db", test_db)

    r = await client.delete(f"/api/conversations/{pid}/nonexistent-conv")
    assert r.status_code == 404


async def test_delete_conversation_ok(client, test_db, tmp_path, monkeypatch):
    pid = str(uuid.uuid4())
    meta = _make_project_meta(pid, tmp_path / "r")
    test_db.create_project(meta)

    conv_id = test_db.create_conversation(pid, title="Test conv")
    monkeypatch.setattr("routes.chat.db", test_db)

    r = await client.delete(f"/api/conversations/{pid}/{conv_id}")
    assert r.status_code == 200
    assert r.json()["success"] is True


def test_history_returns_newest_turns_in_order(test_db, tmp_path):
    """Past the limit, the agent must see the latest turns, not the first ones."""
    pid = str(uuid.uuid4())
    test_db.create_project(_make_project_meta(pid, tmp_path / "r", status="indexed"))
    cid = test_db.create_conversation(pid, title="t")
    for i in range(30):
        test_db.add_message(cid, "user" if i % 2 == 0 else "assistant", f"msg {i}")

    history = test_db.get_conversation_history(cid, limit=20)
    assert [t.content for t in history] == [f"msg {i}" for i in range(10, 30)]

    everything = test_db.get_conversation_messages(cid, limit=1000)
    assert len(everything) == 30 and everything[0]["content"] == "msg 0"


def test_history_order_is_stable_when_timestamps_tie(test_db, tmp_path):
    """Fast inserts share created_at (clock resolution); insertion order must win."""
    pid = str(uuid.uuid4())
    test_db.create_project(_make_project_meta(pid, tmp_path / "r", status="indexed"))
    cid = test_db.create_conversation(pid, title="t")
    for i in range(30):
        test_db.add_message(cid, "user", f"msg {i}")
    with test_db.get_connection() as conn:
        conn.execute("UPDATE messages SET created_at = '2026-01-01 00:00:00' WHERE conversation_id = ?", (cid,))

    history = test_db.get_conversation_history(cid, limit=20)
    assert [t.content for t in history] == [f"msg {i}" for i in range(10, 30)]
