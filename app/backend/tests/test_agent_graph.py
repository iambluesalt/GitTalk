"""
Tests for the LangGraph agent (agent_graph.py).

Two layers:
- `build_agent_run` setup logic (intent gate, history dedup, budgets) with the
  model/router/db mocked.
- The compiled agent<->tools graph itself, driven with a scripted fake model and
  real (in-memory) tools, to prove the multi-hop loop actually round-trips
  through ToolNode more than once before ending.
"""
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage
from langchain_core.tools import tool

from models import ConversationTurn


# ═══════════════════════════════════════════════════════════════════════════════
# build_agent_run — setup / gating
# ═══════════════════════════════════════════════════════════════════════════════

def _project(name="testrepo", repo_map=None):
    project = MagicMock()
    project.name = name
    project.repo_map = repo_map
    return project


def _patched_build(intent, tool_model, plain_model, history=None):
    """Patch build_agent_run's collaborators; get_chat_model hands back
    `tool_model` when tools are bound and `plain_model` otherwise."""
    from contextlib import ExitStack

    stack = ExitStack()
    mock_db = stack.enter_context(patch("services.agent_graph.db"))
    mock_router = stack.enter_context(patch("services.agent_graph.router_service"))
    mock_llm = stack.enter_context(patch("services.agent_graph.llm_service"))
    stack.enter_context(patch("services.agent_graph.make_tools", return_value=[]))
    mock_db.get_project.return_value = _project()
    mock_db.get_conversation_history.return_value = history or []
    mock_router.classify = AsyncMock(return_value=intent)
    mock_llm.get_chat_model.side_effect = (
        lambda _override=None, tools=None: tool_model if tools is not None else plain_model
    )
    return stack, mock_llm


async def _run(run):
    return await run.runnable.ainvoke(run.inputs, config=run.config)


async def test_general_intent_routes_to_chat_without_tools():
    """Small talk takes the graph's chat node: plain model, tool model never called."""
    from services.agent_graph import build_agent_run

    tool_model = ScriptedModel([])  # any call would raise IndexError
    plain = ScriptedModel([AIMessageChunk(content="Hi! Ask me about the code.")])
    stack, _ = _patched_build("general", tool_model, plain)
    with stack:
        run = await build_agent_run("proj-1", "hi there")
        result = await _run(run)

    assert result["intent"] == "general"
    assert tool_model.calls == 0 and plain.calls == 1
    assert result["messages"][-1].content == "Hi! Ask me about the code."
    assert result["token_count"] > 0


async def test_code_intent_enters_the_tool_loop_with_code_prompt():
    from config import settings
    from services.agent_graph import build_agent_run

    tool_model = ScriptedModel([AIMessageChunk(content="Auth lives in auth.py.")])
    plain = ScriptedModel([])
    stack, mock_llm = _patched_build("code", tool_model, plain)
    with stack:
        run = await build_agent_run("proj-1", "how does auth work?")
        result = await _run(run)

    assert result["intent"] == "code"
    assert tool_model.calls == 1 and plain.calls == 0
    system, *_, question, answer = result["messages"]
    assert isinstance(system, SystemMessage) and "search_codebase" in system.content
    assert question.content == "how does auth work?"
    assert answer.content == "Auth lives in auth.py."
    assert run.config["recursion_limit"] == settings.AGENT_MAX_TOOL_HOPS * 2 + 4
    # One tool-bound model for the loop, one plain model for chat / forced answer
    tool_kwargs = [c.kwargs.get("tools") for c in mock_llm.get_chat_model.call_args_list]
    assert tool_kwargs == [[], None]


async def test_missing_project_raises():
    from services.agent_graph import build_agent_run

    with patch("services.agent_graph.db") as mock_db:
        mock_db.get_project.return_value = None
        with pytest.raises(ValueError, match="Project not found"):
            await build_agent_run("missing-proj", "anything")


async def test_trailing_duplicate_user_turn_is_dropped():
    """The route persists the user's message before calling build_agent_run, so
    it comes back as the last history turn; the agent path must not ask the same
    question twice."""
    from services.agent_graph import build_agent_run

    history = [
        ConversationTurn(role="user", content="earlier question"),
        ConversationTurn(role="assistant", content="earlier answer"),
        ConversationTurn(role="user", content="how does auth work?"),
    ]
    tool_model = ScriptedModel([AIMessageChunk(content="answer")])
    stack, _ = _patched_build("code", tool_model, ScriptedModel([]))
    with stack:
        run = await build_agent_run(
            "proj-1", "how does auth work?", conversation_history=history,
        )
        result = await _run(run)

    contents = [m.content for m in result["messages"]]
    assert contents.count("how does auth work?") == 1
    assert "earlier answer" in contents


def test_history_window_keeps_newest_turns_and_starts_on_a_user_turn():
    from services.agent_graph import build_history_messages

    history = []
    for i in range(10):
        history.append(ConversationTurn(role="user", content=f"question {i} " + "x" * 200))
        history.append(ConversationTurn(role="assistant", content=f"answer {i} " + "y" * 200))

    window = build_history_messages(history, budget=300)

    assert window, "budget fits at least one exchange"
    assert isinstance(window[0], HumanMessage)
    assert window[-1].content.startswith("answer 9")
    assert len(window) < len(history)
    assert build_history_messages([], budget=300) == []


# ═══════════════════════════════════════════════════════════════════════════════
# build_graph — the agent<->tools loop, multi-hop
# ═══════════════════════════════════════════════════════════════════════════════

class ScriptedModel:
    """Fake chat model: yields one scripted AIMessageChunk response per call,
    in order — enough to drive the real StateGraph through multiple hops."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0

    async def astream(self, messages):
        response = self._responses[self.calls]
        self.calls += 1
        yield response


def _tool_call_chunk(name, args, call_id):
    return AIMessageChunk(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}],
    )


async def test_multi_hop_loop_runs_search_codebase_more_than_once():
    """A model that keeps asking to search must round-trip through ToolNode each
    time, and the final answer only appears once it stops calling tools."""
    from services.agent_graph import build_graph

    call_log = []

    @tool
    async def search_codebase(query: str) -> str:
        """Search the codebase."""
        call_log.append(("search_codebase", query))
        return f"results for {query}"

    @tool
    async def read_file(path: str) -> str:
        """Read a file."""
        call_log.append(("read_file", path))
        return f"contents of {path}"

    model = ScriptedModel([
        _tool_call_chunk("search_codebase", {"query": "auth flow"}, "1"),
        _tool_call_chunk("search_codebase", {"query": "login handler"}, "2"),
        _tool_call_chunk("read_file", {"path": "src/auth.py"}, "3"),
        AIMessageChunk(content="Auth works via a login handler in src/auth.py."),
    ])

    graph = build_graph(model, [search_codebase, read_file])
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="how does auth work?")]},
        config={"recursion_limit": 25},
    )

    search_calls = [c for c in call_log if c[0] == "search_codebase"]
    assert len(search_calls) >= 2
    assert ("read_file", "src/auth.py") in call_log

    final = result["messages"][-1]
    assert isinstance(final, AIMessage)
    assert "Auth works" in final.content
    # No leftover tool call on the answer that ended the loop.
    assert not final.tool_calls


async def test_graph_ends_immediately_when_no_tool_call_is_made():
    from services.agent_graph import build_graph

    @tool
    async def search_codebase(query: str) -> str:
        """Search the codebase."""
        return "unused"

    model = ScriptedModel([AIMessageChunk(content="No search needed, here's the answer.")])
    graph = build_graph(model, [search_codebase])

    result = await graph.ainvoke({"messages": [HumanMessage(content="hi")]})

    assert model.calls == 1
    assert result["messages"][-1].content == "No search needed, here's the answer."


async def test_hop_budget_forces_an_answer_instead_of_recursion_error():
    """A model that never stops searching must still produce an answer once the
    hop budget is spent, from the no-tools answer model, not a GraphRecursionError."""
    from services.agent_graph import build_graph

    calls = []

    @tool
    async def search_codebase(query: str) -> str:
        """Search the codebase."""
        calls.append(query)
        return f"results for {query}"

    endless = ScriptedModel([
        _tool_call_chunk("search_codebase", {"query": f"q{i}"}, str(i)) for i in range(50)
    ])
    answerer = ScriptedModel([AIMessageChunk(content="Best answer from what I found.")])

    graph = build_graph(endless, [search_codebase], answer_model=answerer, max_hops=3)
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="explain everything")]},
        config={"recursion_limit": 3 * 2 + 3},
    )

    assert calls == ["q0", "q1", "q2"]  # exactly the budget, every call answered
    assert answerer.calls == 1
    final = result["messages"][-1]
    assert final.content == "Best answer from what I found." and not final.tool_calls
