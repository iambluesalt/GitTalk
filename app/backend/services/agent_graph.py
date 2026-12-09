"""
LangGraph tool-calling agent.

Replaces the retrieve-once-then-answer pipeline in `rag_service.py`: instead of
injecting search results into the user message before the first model call, the
model asks for code itself via tools and can search/read repeatedly before
answering.

One graph per turn:

    START → route ─┬─ general ──────────────→ chat ──→ END
                   └─ code / follow_up → agent ⇄ tools
                                           │       └─ hop budget spent → answer → END
                                           └─ no tool call ──────────────→ END

`route` runs the heuristic intent classifier and builds the prompt for that
intent (system prompt, repo map and history budgets). `build_agent_run()` only
loads what the turn needs and compiles the graph; the route owns SSE
translation of its `astream_events`.
"""
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    trim_messages,
)
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.runnables import Runnable
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from config import settings
from logger import logger
from models import ConversationTurn
from services.agent_tools import make_tools
from services.llm_service import get_prompt_template, llm_service
from services.router_service import router_service
from storage.metadata_db import db


# Fixed overheads reserved outside the repo-map / history budgets.
_SYSTEM_FIXED_TOKENS = 500
_QUERY_FIXED_TOKENS = 200


def _truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Truncate text to fit within a token budget."""
    max_chars = max_tokens * 4
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n... (truncated)"


# ============================================================================
# Context assembly
# ============================================================================

def _budgets(intent: str) -> tuple[int, int]:
    """Return (repo_map_budget, history_budget) in tokens for an intent.

    Unlike the legacy pipeline there is no up-front chunk budget — retrieved code
    arrives as tool results mid-run. Whatever isn't spent here is what the tool
    results get to use, so both budgets stay deliberately modest for code
    queries.
    """
    remaining = settings.MAX_CONTEXT_TOKENS - _SYSTEM_FIXED_TOKENS - _QUERY_FIXED_TOKENS

    if intent == "general":
        # No tools will run; spend the context on conversation instead.
        return int(remaining * 0.15), int(remaining * 0.75)
    if intent == "follow_up":
        return int(remaining * 0.10), int(remaining * 0.40)
    # "code" — leave the majority of the window for tool results.
    return int(remaining * 0.18), int(remaining * 0.25)


def build_system_message(
    project_name: str,
    repo_map: str | None,
    repo_map_budget: int,
    intent: str,
) -> str:
    """Build the system prompt, adapting to query intent."""
    if intent == "general":
        parts = [get_prompt_template("general", project_name)]
    else:
        parts = [get_prompt_template("code_agent", project_name)]
        if intent == "follow_up":
            parts.append(
                "\nThe user is following up on a previous topic. Use the conversation "
                "history to resolve what they're referring to before searching."
            )

    if repo_map:
        parts.append("")
        parts.append("## Repository Structure")
        parts.append(_truncate_to_tokens(repo_map, repo_map_budget))

    return "\n".join(parts)


def build_history_messages(
    history: list[ConversationTurn],
    budget: int,
) -> list[BaseMessage]:
    """The newest history turns that fit the token budget, as chat messages.

    `start_on="human"` keeps the window from opening on an assistant turn,
    which some providers reject as the first non-system message.
    """
    messages = [
        AIMessage(content=t.content) if t.role == "assistant" else HumanMessage(content=t.content)
        for t in history
    ]
    return trim_messages(
        messages,
        max_tokens=budget,
        token_counter="approximate",
        strategy="last",
        start_on="human",
    )


# ============================================================================
# Graph
# ============================================================================

_ANSWER_NOW = (
    "You have used your tool budget for this question. Answer now using only "
    "what the tool results above show, citing file paths and line numbers. If "
    "something is still unclear, say what you would have checked next."
)


async def _stream_message(model: Runnable, messages: list[BaseMessage]) -> BaseMessage:
    """Stream a model call and sum the chunks back into one message.

    Streaming (rather than invoking) makes `astream_events` emit
    `on_chat_model_stream` for answer tokens; chunk addition merges partial
    tool-call arguments.
    """
    accumulated = None
    async for chunk in model.astream(messages):
        accumulated = chunk if accumulated is None else accumulated + chunk
    return accumulated if accumulated is not None else AIMessage(content="")


def _tool_hops(messages: list[BaseMessage]) -> int:
    """Model turns this run that asked for tools (history holds none)."""
    return sum(1 for m in messages if isinstance(m, AIMessage) and m.tool_calls)


class AgentState(MessagesState):
    """Graph state: the messages plus what the `route` node decided."""

    intent: str
    token_count: int


RouteFn = Callable[[AgentState], Awaitable[dict]]


async def _route_as_code(state: AgentState) -> dict:
    """Default route: the given messages are a code question, as-is."""
    return {"intent": "code"}


def _after_route(state: AgentState) -> str:
    return "chat" if state.get("intent") == "general" else "agent"


def build_graph(
    model_with_tools: Runnable,
    tools: list,
    answer_model: Runnable | None = None,
    max_hops: int | None = None,
    route: RouteFn | None = None,
) -> Any:
    """Compile one turn: route → (chat | agent ⇄ tools → answer).

    `route` sets the intent (and normally builds the prompt messages). Small
    talk goes to `chat`: `answer_model`, no tools. Everything else enters the
    tool loop. After `max_hops` rounds of tool calls the loop goes to `answer`,
    which runs `answer_model` so the turn ends with an answer built from what
    was gathered, rather than LangGraph's recursion-limit error.
    """
    max_hops = max_hops or settings.AGENT_MAX_TOOL_HOPS
    answer_model = answer_model or model_with_tools

    async def chat_node(state: AgentState) -> dict:
        return {"messages": [await _stream_message(answer_model, state["messages"])]}

    async def agent_node(state: AgentState) -> dict:
        return {"messages": [await _stream_message(model_with_tools, state["messages"])]}

    async def answer_node(state: AgentState) -> dict:
        # The nudge is passed to the model only, not stored in graph state
        message = await _stream_message(
            answer_model, [*state["messages"], HumanMessage(content=_ANSWER_NOW)]
        )
        # Keep text only: a stray tool call here would have no tool to run
        return {"messages": [AIMessage(content=message.content)]}

    def after_tools(state: AgentState) -> str:
        return "answer" if _tool_hops(state["messages"]) >= max_hops else "agent"

    graph = StateGraph(AgentState)
    graph.add_node("route", route or _route_as_code)
    graph.add_node("chat", chat_node)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(tools))
    graph.add_node("answer", answer_node)
    graph.add_edge(START, "route")
    graph.add_conditional_edges("route", _after_route, {"chat": "chat", "agent": "agent"})
    graph.add_edge("chat", END)
    # tools_condition routes to "tools" when the model asked for one, else END.
    graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    graph.add_conditional_edges("tools", after_tools, {"agent": "agent", "answer": "answer"})
    graph.add_edge("answer", END)
    return graph.compile()


# ============================================================================
# Per-request assembly
# ============================================================================

@dataclass
class AgentRun:
    """Everything the route needs to stream one turn.

    The intent and the prompt's token count are decided inside the graph, by
    its `route` node; the chat route reads them from that node's end event.
    """

    runnable: Runnable
    inputs: Any
    config: dict = field(default_factory=dict)


async def build_agent_run(
    project_id: str,
    query: str,
    conversation_id: str | None = None,
    conversation_history: list[ConversationTurn] | None = None,
    model_override: str | None = None,
) -> AgentRun:
    """Load what one turn needs and compile its graph.

    I/O (history, project, tools, model clients) happens here. Choosing the
    intent and building the prompt for it is the graph's `route` node.
    """
    if conversation_id and conversation_history is None:
        conversation_history = db.get_conversation_history(conversation_id)
    history = conversation_history or []

    # The route persists the user's message before calling us, so it comes back
    # as the last history turn. Legacy left the duplicate in place; a tool-calling
    # loop reads it as the question being asked twice, so drop it.
    if history and history[-1].role == "user" and history[-1].content == query:
        history = history[:-1]

    project = db.get_project(project_id)
    if not project:
        # The chat route validates the project first; this is a backstop
        raise ValueError(f"Project not found: {project_id}")

    recent_for_router = [{"role": t.role, "content": t.content} for t in history[-4:]]

    async def route(state: AgentState) -> dict:
        intent = await router_service.classify(query, recent_for_router)
        logger.info(f"Query intent: {intent} | query: {query[:80]}")

        repo_map_budget, history_budget = _budgets(intent)
        messages: list[BaseMessage] = [
            SystemMessage(
                content=build_system_message(
                    project.name, project.repo_map, repo_map_budget, intent
                )
            ),
            *build_history_messages(history, history_budget),
            HumanMessage(content=query),
        ]
        return {
            "intent": intent,
            "messages": messages,
            "token_count": count_tokens_approximately(messages),
        }

    tools = make_tools(project_id)
    graph = build_graph(
        llm_service.get_chat_model(model_override, tools=tools),
        tools,
        answer_model=llm_service.get_chat_model(model_override),
        route=route,
    )
    return AgentRun(
        runnable=graph,
        # The route node builds the prompt, so the turn starts empty
        inputs={"messages": []},
        # route + two steps (agent, tools) per hop + the answer node the hop
        # budget routes to, +2 spare. The budget ends the loop; this is a backstop.
        config={"recursion_limit": settings.AGENT_MAX_TOOL_HOPS * 2 + 4},
    )
