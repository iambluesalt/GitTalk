"""
Chat routes — POST /api/chat (SSE streaming), conversation management.
Orchestrates: agent run → LLM streaming → persistence.
"""
import json
import time
from typing import Any, AsyncGenerator

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse

from logger import logger
from models import (
    ChatRequest,
    ProjectStatus,
    SSEEvent,
)
from storage.metadata_db import db
from services.agent_graph import build_agent_run
from services.agent_tools import result_to_reference
from services.llm_service import llm_service, _chunk_text

router = APIRouter()

# (event_name, event_data) pairs — the caller formats them as SSE.
StreamEvents = AsyncGenerator[tuple[str, dict], None]


def _tool_artifact(output: Any) -> list:
    """Pull the raw SearchResult list out of a finished tool call."""
    artifact = getattr(output, "artifact", None)
    if artifact is None and isinstance(output, tuple) and len(output) == 2:
        artifact = output[1]
    return artifact or []


# Appended to a reply that was cut off (error or client disconnect), so the
# saved thread, and the history the agent reads next turn, shows it is partial.
_INTERRUPTED_NOTE = "_(Reply interrupted before it finished.)_"


# Tools the agent can call that should be surfaced to the client as live
# activity — keep in sync with services/agent_tools.py's @tool functions.
_VISIBLE_TOOLS = {"search_codebase", "read_file", "list_files"}


def _tool_label(tool_name: str, tool_input: dict) -> str:
    """Human-readable description of a tool call, for the activity feed."""
    if tool_name == "search_codebase":
        query = (tool_input.get("query") or "").strip()
        return f"Searching codebase for “{query}”" if query else "Searching codebase"
    if tool_name == "read_file":
        path = tool_input.get("path") or "?"
        start, end = tool_input.get("line_start"), tool_input.get("line_end")
        if start and end:
            return f"Reading {path}:{start}-{end}"
        return f"Reading {path}"
    if tool_name == "list_files":
        directory = tool_input.get("dir") or "/"
        return f"Listing {directory}"
    return tool_name


async def _run_agent(request: ChatRequest, conversation_id: str) -> StreamEvents:
    """The model searches and reads the repo on its own, possibly several times,
    before answering.

    Sources are emitted cumulatively — once before the first token (so the
    frontend's "searching" state clears exactly as it does today), and again
    whenever a later hop turns up code the client hasn't seen. Each event carries
    the full list, so the client just replaces what it holds.

    Text the model emits alongside a tool call is streamed rather than buffered:
    withholding it until the turn ends would stall the final answer too.
    """
    run = await build_agent_run(
        project_id=request.project_id,
        query=request.message,
        conversation_id=conversation_id,
        model_override=request.model,
    )

    seen_chunks: set[str] = set()
    sources: list[dict] = []
    search_calls = 0
    sources_pending = True
    tool_seq = 0
    # tool_start's run_id -> the seq we assigned it, so tool_end can report
    # completion of the same activity-feed entry instead of a new one.
    active_calls: dict[str, int] = {}
    # Set by the graph's `route` node, which classifies and builds the prompt
    intent = "unknown"
    token_count = 0

    def sources_event() -> tuple[str, dict]:
        return "sources", {
            "sources": list(sources),
            "search_results_count": len(sources),
            "token_count": token_count,
        }

    async for event in run.runnable.astream_events(
        run.inputs, config=run.config or {}, version="v2"
    ):
        kind = event["event"]
        name = event.get("name")

        if kind == "on_chain_end" and name == "route":
            output = event["data"].get("output") or {}
            intent = output.get("intent", intent)
            token_count = output.get("token_count", token_count)
            # Lets the client show what is happening right away: small talk
            # never searches, so it shouldn't say "searching".
            yield "intent", {"intent": intent}

        elif kind == "on_tool_start" and name in _VISIBLE_TOOLS:
            tool_seq += 1
            active_calls[event.get("run_id", "")] = tool_seq
            tool_input = event["data"].get("input") or {}
            yield "tool_call", {
                "seq": tool_seq,
                "tool": name,
                "label": _tool_label(name, tool_input),
                "status": "start",
            }

        elif kind == "on_tool_end" and name in _VISIBLE_TOOLS:
            if name == "search_codebase":
                search_calls += 1
                for result in _tool_artifact(event["data"].get("output")):
                    key = f"{result.file_path}:{result.line_start}-{result.line_end}"
                    if key in seen_chunks:
                        continue
                    seen_chunks.add(key)
                    sources.append(result_to_reference(result).model_dump())
                    sources_pending = True
            yield "tool_call", {
                "seq": active_calls.get(event.get("run_id", ""), 0),
                "tool": name,
                "status": "end",
            }

        elif kind == "on_chat_model_stream":
            token = _chunk_text(event["data"].get("chunk"))
            if not token:
                continue
            if sources_pending:
                sources_pending = False
                yield sources_event()
            yield "token", {"token": token}

    # No tokens ever streamed (or only tool calls) — the client still needs a
    # sources event to leave its searching state.
    if sources_pending:
        yield sources_event()

    logger.info(
        f"Agent run finished | intent={intent} "
        f"searches={search_calls} sources={len(sources)}"
    )


# ========================================================================
# GET /api/models — list available chat models
# ========================================================================

@router.get("/models")
async def list_models():
    """List available chat models from all configured providers."""
    models = await llm_service.list_models()
    return {"models": models}


# ========================================================================
# POST /api/chat — main chat endpoint (SSE streaming)
# ========================================================================

@router.post("/chat")
async def chat(request: ChatRequest):
    """
    Send a message and receive a streaming LLM response.

    SSE event types:
      - intent:    the router's decision ("code", "follow_up" or "general"),
                   sent as soon as the graph's route node finishes
      - tool_call: agent tool activity (search_codebase / read_file / list_files),
                   emitted live as each call starts and ends
      - sources:   code references used for context (sent before the first token)
      - token:     individual LLM response tokens
      - done:      final event with metadata (conversation_id, response_time_ms)
      - error:     error description
    """

    async def event_stream():
        start = time.perf_counter()

        try:
            # --- Validate project ---
            project = db.get_project(request.project_id)
            if not project:
                yield SSEEvent(
                    event="error",
                    data={"message": "Project not found"},
                ).format()
                return

            if project.status != ProjectStatus.INDEXED:
                yield SSEEvent(
                    event="error",
                    data={
                        "message": f"Project must be indexed before chatting (current status: {project.status.value})"
                    },
                ).format()
                return

            # --- Resolve or create conversation ---
            is_new_conversation = not request.conversation_id
            conversation_id = request.conversation_id
            if not conversation_id:
                conversation_id = db.create_conversation(
                    request.project_id,
                    title=request.message[:80],  # placeholder; replaced by LLM title below
                )

            # Verify conversation exists (if user-provided)
            elif not db.get_conversation(conversation_id):
                yield SSEEvent(
                    event="error",
                    data={"message": "Conversation not found"},
                ).format()
                return

            # --- Persist user message ---
            db.add_message(conversation_id, "user", request.message)

            # --- Stream the answer through the agent ---
            sources_data: list[dict] = []
            full_response: list[str] = []
            reply_saved = False

            def save_reply(note: str | None = None) -> float:
                """Persist the assistant turn once; returns elapsed ms."""
                nonlocal reply_saved
                elapsed = (time.perf_counter() - start) * 1000
                if reply_saved:
                    return elapsed
                reply_saved = True
                text = "".join(full_response)
                if note:
                    text = f"{text}\n\n{note}" if text else note
                db.add_message(
                    conversation_id,
                    "assistant",
                    text,
                    sources_json=json.dumps(sources_data) if sources_data else None,
                    response_time_ms=elapsed,
                )
                return elapsed

            try:
                async for event, data in _run_agent(request, conversation_id):
                    if event == "sources":
                        sources_data = data["sources"]
                    elif event == "token":
                        full_response.append(data["token"])
                    yield SSEEvent(event=event, data=data).format()
                elapsed_ms = save_reply()
            finally:
                # Reached without a saved reply when the agent raised, or when
                # the client went away mid-stream (Starlette cancels the
                # generator; CancelledError/GeneratorExit skip `except
                # Exception`). Keep what was streamed so the thread doesn't end
                # on an unanswered question. db is sync, so this needs no await.
                if not reply_saved:
                    save_reply(_INTERRUPTED_NOTE)
                    logger.warning(
                        f"Reply interrupted after {len(full_response)} tokens "
                        f"(conversation {conversation_id})"
                    )

            # --- Generate conversation title for new chats (fast model) ---
            conversation_title: str | None = None
            if is_new_conversation:
                conversation_title = await llm_service.generate_title(request.message)
                db.update_conversation_title(conversation_id, conversation_title)
                logger.debug(f"Generated title: {conversation_title!r}")

            # --- Done event ---
            done_data: dict = {
                "conversation_id": conversation_id,
                "response_time_ms": round(elapsed_ms, 1),
            }
            if conversation_title:
                done_data["conversation_title"] = conversation_title

            yield SSEEvent(event="done", data=done_data).format()

        except Exception as e:
            logger.error(f"Chat stream error: {e}", exc_info=True)
            yield SSEEvent(
                event="error",
                data={"message": str(e)},
            ).format()

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ========================================================================
# Conversation management endpoints
# ========================================================================

@router.get("/conversations/{project_id}")
async def list_conversations(
    project_id: str,
    limit: int = Query(50, ge=1, le=200),
):
    """List all conversations for a project."""
    project = db.get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    conversations = db.list_conversations(project_id, limit)
    return {"conversations": conversations, "total": len(conversations)}


@router.get("/conversations/{project_id}/{conversation_id}")
async def get_conversation(project_id: str, conversation_id: str):
    """Get a conversation with its messages."""
    conv = db.get_conversation(conversation_id)
    if not conv or conv["project_id"] != project_id:
        raise HTTPException(status_code=404, detail="Conversation not found")

    # The UI reloads the whole thread, not just the agent's recent window
    messages = db.get_conversation_messages(conversation_id, limit=1000)
    # Parse sources_json for each message
    for msg in messages:
        if msg.get("sources_json"):
            try:
                msg["sources"] = json.loads(msg["sources_json"])
            except (json.JSONDecodeError, TypeError):
                msg["sources"] = []
        else:
            msg["sources"] = []
        msg.pop("sources_json", None)

    return {
        "conversation": conv,
        "messages": messages,
    }


@router.delete("/conversations/{project_id}/{conversation_id}")
async def delete_conversation(project_id: str, conversation_id: str):
    """Delete a conversation and its messages."""
    conv = db.get_conversation(conversation_id)
    if not conv or conv["project_id"] != project_id:
        raise HTTPException(status_code=404, detail="Conversation not found")

    db.delete_conversation(conversation_id)
    return {"success": True, "message": "Conversation deleted"}
