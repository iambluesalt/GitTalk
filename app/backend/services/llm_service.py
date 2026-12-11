"""
LLM integration service backed by LangChain chat models.
Routes between Ollama (local) and Groq (cloud) with automatic fallback.
"""
import re
import time
from functools import partial
from typing import Any, Sequence

import httpx
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama

from config import settings
from logger import logger


# ============================================================================
# Prompt Templates
# ============================================================================

PROMPT_TEMPLATES: dict[str, str] = {
    "code_agent": (
        "You are a knowledgeable code assistant for the '{project_name}' repository.\n"
        "You have tools that let you explore the repository yourself — use them before "
        "answering anything about the code.\n\n"
        "Tools:\n"
        "- `search_codebase` — semantic + keyword search over the indexed code. Start here.\n"
        "- `read_file` — read exact file contents when a snippet is truncated or you need "
        "the surrounding code.\n"
        "- `list_files` — list a directory when you need to find where something lives.\n\n"
        "Rules:\n"
        "- Search before you answer. If the first search isn't enough, search again with "
        "different wording or read the relevant file — several tool calls per question is normal.\n"
        "- ALWAYS cite what you used: file path and line numbers (e.g. `src/auth.py:42-58`).\n"
        "- Never invent code, file paths, or APIs you haven't seen through a tool.\n"
        "- If the repository genuinely doesn't contain the answer, say so explicitly and "
        "explain what would be needed.\n"
        "- Be concise but thorough. Explain the 'why', not just the 'what'."
    ),
    "general": (
        "You are a friendly assistant for the '{project_name}' repository.\n"
        "The user is having a casual conversation, asking a general knowledge question, "
        "or making small talk. Respond naturally and conversationally.\n"
        "You have access to the repository structure below for reference, "
        "but only mention it if the user's question is related."
    ),
}


def get_prompt_template(template_name: str, project_name: str = "unknown") -> str:
    """Get a system prompt by template name with project name substituted."""
    template = PROMPT_TEMPLATES.get(template_name, PROMPT_TEMPLATES["code_agent"])
    return template.format(project_name=project_name)


# ============================================================================
# Helpers
# ============================================================================

def _groq_base_url() -> str | None:
    """
    Normalise CLOUD_API_BASE_URL for the Groq SDK.

    Settings hold the full OpenAI-compatible endpoint
    (e.g. https://api.groq.com/openai/v1), but the groq client appends
    '/openai/v1' to every request path itself — so strip that suffix to
    avoid a doubled path. Returns None when no base URL is configured,
    letting the SDK use its own default.
    """
    raw = settings.CLOUD_API_BASE_URL
    if not raw:
        return None
    base = raw.rstrip("/")
    for suffix in ("/openai/v1", "/openai"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    return base or None


def _chunk_text(chunk: Any) -> str:
    """Extract plain text from a streamed message chunk (str or content blocks)."""
    content = getattr(chunk, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part if isinstance(part, str) else str(part.get("text", ""))
            for part in content
        )
    return ""


# Provider name -> monotonic time before which it is skipped. Set when a
# provider answers 413/429 so the next turn goes straight to the next pool
# instead of hitting a provider that is out of quota again.
_cooldown_until: dict[str, float] = {}

# groq words API errors as "Error code: 429 - {...}"; google-genai as
# "429 RESOURCE_EXHAUSTED. {...}"
_STATUS_RE = re.compile(r"Error code: (\d{3})|\b(\d{3}) RESOURCE_EXHAUSTED\b")


def _note_failure(provider: str, run: Any) -> None:
    """Listener for a failed provider call: start a cooldown on rate limits."""
    match = _STATUS_RE.search(str(getattr(run, "error", "") or ""))
    status = match and (match.group(1) or match.group(2))
    if status in ("413", "429"):
        _cooldown_until[provider] = time.monotonic() + settings.LLM_COOLDOWN_SECONDS
        logger.warning(
            f"LLM provider {provider} rate-limited ({status}) — "
            f"skipping it for {settings.LLM_COOLDOWN_SECONDS}s"
        )


# ============================================================================
# LLM Service
# ============================================================================

class LLMService:
    """Routes LLM requests between Ollama and Groq with streaming."""

    # ====================================================================
    # Public API
    # ====================================================================

    def parse_model_override(self, model_str: str | None) -> tuple[str | None, str | None]:
        """
        Parse a model override string like 'cloud:gemini-2.5-flash-lite' or 'ollama:deepseek-r1:8b'.

        Returns (provider, model_name). If no prefix, returns (None, model_str).
        """
        if not model_str:
            return None, None
        if model_str.startswith("cloud:"):
            return "cloud", model_str[6:]
        if model_str.startswith("ollama:"):
            return "ollama", model_str[7:]
        return None, model_str

    def get_chat_model(
        self,
        model_override: str | None = None,
        tools: Sequence[Any] | None = None,
    ) -> Runnable[Any, BaseMessage]:
        """
        Build the chat model for this request.

        Args:
            model_override: Optional 'provider:model' string (e.g. 'cloud:gemini-2.5-flash-lite').
                            Overrides LLM_PROVIDER and model for this request.
            tools: Optional tools to bind. Bound to each provider *before* fallbacks
                   are composed — `RunnableWithFallbacks` has no `bind_tools`.

        Cloud mode returns the LLM_ROUTE providers (e.g. Groq, then Gemini) as
        a fallback chain; hybrid appends Ollama as the last resort. LangChain
        only falls back if a provider fails before yielding its first chunk.
        Providers that recently hit a rate limit are left out for a cooldown.
        """
        override_provider, override_model = self.parse_model_override(model_override)
        # The model picker lists a single cloud entry (see _route_model_id) and
        # the UI sends it on every message. Choosing it means "the cloud route":
        # keep the LLM_ROUTE chain and its fallbacks instead of pinning every
        # request to one model.
        if override_provider == "cloud" and override_model in (
            settings.CLOUD_MODEL, settings.GEMINI_MODEL
        ):
            override_model = None
        provider = override_provider or settings.LLM_PROVIDER

        def bind(model: BaseChatModel) -> Runnable[Any, BaseMessage]:
            return model.bind_tools(tools) if tools else model

        if provider == "ollama":
            return bind(self._make_ollama(model=override_model))
        if override_model:
            return bind(self._make_groq(model=override_model))

        # cloud: the LLM_ROUTE chain; hybrid: the same chain, Ollama last
        chain = self._cloud_chain(bind, more_after=provider == "hybrid")
        if provider == "hybrid":
            chain.append(bind(self._make_ollama()))
        if not chain:
            # cloud with no usable provider: surface the configuration error
            return bind(self._make_groq())
        if len(chain) == 1:
            return chain[0]
        return chain[0].with_fallbacks(chain[1:])

    def _cloud_providers(self) -> list[str]:
        """LLM_ROUTE entries that have credentials, in route order."""
        names = [n.strip().lower() for n in settings.LLM_ROUTE.split(",") if n.strip()]
        usable = []
        for name in names:
            if name == "groq" and self._cloud_configured():
                usable.append(name)
            elif name == "gemini" and settings.GOOGLE_API_KEY:
                usable.append(name)
            elif name not in ("groq", "gemini"):
                logger.warning(f"Unknown provider {name!r} in LLM_ROUTE — skipping")
        return usable

    def _cloud_chain(self, bind, more_after: bool) -> list[Runnable[Any, BaseMessage]]:
        """
        Build the cloud models for LLM_ROUTE, skipping providers in cooldown.

        When anything follows a provider, its client gets max_retries=0: the
        SDKs otherwise sleep and retry on 429s, which stalls a turn for tens of
        seconds when the next pool could answer at once.
        """
        providers = self._cloud_providers()
        now = time.monotonic()
        # If every provider is resting, try them all anyway rather than fail
        ready = [p for p in providers if _cooldown_until.get(p, 0.0) <= now] or providers
        has_fallback = len(ready) > 1 or more_after

        chain: list[Runnable[Any, BaseMessage]] = []
        for i, name in enumerate(ready):
            fail_fast = i < len(ready) - 1 or more_after
            model = self._make_groq(fail_fast=fail_fast) if name == "groq" \
                else self._make_gemini(fail_fast=fail_fast)
            bound = bind(model)
            if has_fallback:
                bound = bound.with_listeners(on_error=partial(_note_failure, name))
            chain.append(bound)
        return chain

    async def generate_title(self, user_message: str) -> str:
        """
        Generate a short conversation title using the fast Ollama model.

        Non-streaming so the result is available immediately after the main
        response stream finishes. Falls back gracefully to the first 60 chars
        of the user message if the fast model is unavailable or the call
        times out.
        """
        prompt = (
            "Generate a concise 4-7 word title for this conversation.\n"
            f"User message: {user_message[:300]}\n\n"
            "Reply with ONLY the title — no quotes, no punctuation at the end, no explanation."
        )
        # Cloud-only setups have no local Ollama; a refused connection still
        # costs seconds on Windows, so go straight to the fallback.
        if settings.LLM_PROVIDER == "cloud":
            return user_message[:60].rstrip()
        try:
            model = ChatOllama(
                model=settings.OLLAMA_FAST_MODEL,
                base_url=settings.OLLAMA_BASE_URL,
                temperature=0.3,
                num_predict=20,
                client_kwargs={"timeout": 10.0},
            )
            result = await model.ainvoke(prompt)
            title = _chunk_text(result).strip().strip("\"'").strip()
            if title and len(title) <= 80:
                return title
        except Exception as e:
            logger.debug(f"Title generation failed ({settings.OLLAMA_FAST_MODEL}): {e}")

        # Fallback: truncate the user message
        return user_message[:60].rstrip()

    def ollama_in_use(self) -> bool:
        """Whether this setup ever sends chat to Ollama.

        Ollama is optional: in cloud mode nothing calls it, so nothing should
        probe it either. A probe of a server that isn't running costs about 2s
        on Windows (refused localhost connections are retried), and the health
        and model endpoints run on every chat page load.
        """
        return settings.LLM_PROVIDER in ("ollama", "hybrid")

    async def check_availability(self) -> dict[str, bool | None]:
        """Check which LLM providers are reachable.

        "ollama" is None (shown as n/a) when the current mode doesn't use it.
        """
        status: dict[str, bool | None] = {"ollama": None, "cloud": False}

        if self.ollama_in_use():
            status["ollama"] = await self._ollama_has_model()

        # Check cloud: any LLM_ROUTE provider with credentials (no network call)
        status["cloud"] = bool(self._cloud_providers())

        return status

    async def _ollama_has_model(self) -> bool:
        """True if Ollama answers and has OLLAMA_MODEL pulled."""
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                resp = await client.get(f"{settings.OLLAMA_BASE_URL}/api/tags")
                if resp.status_code == 200:
                    models = [m.get("name", "") for m in resp.json().get("models", [])]
                    target = settings.OLLAMA_MODEL
                    return any(
                        m == target or m.startswith(f"{target}:")
                        or m.split(":")[0] == target
                        for m in models
                    )
        except Exception:
            pass
        return False

    async def list_models(self) -> list[dict[str, str]]:
        """
        List available chat models — exactly one entry per provider (the cloud
        route, Ollama in hybrid/local mode), not every locally pulled Ollama tag. Which Ollama model that
        one entry points at is controlled by OLLAMA_MODEL in Settings, not
        picked ad hoc from the chat header.

        Returns list of {id, name, provider} dicts.
        """
        models: list[dict[str, str]] = []

        # One entry for the cloud route, whichever LLM_ROUTE providers have
        # keys (Gemini alone counts). Selecting it uses the whole chain (see
        # get_chat_model), so name every model in that chain.
        route = self._cloud_providers()
        if route:
            names = {"groq": settings.CLOUD_MODEL or "Groq", "gemini": settings.GEMINI_MODEL}
            if len(route) > 1:
                name, provider_label = " → ".join(names[p] for p in route), "Cloud route"
            elif route[0] == "gemini":
                name, provider_label = settings.GEMINI_MODEL, "Gemini"
            else:
                name, provider_label = names["groq"], settings.CLOUD_API_PROVIDER or "Groq"
            models.append({
                "id": f"cloud:{self._route_model_id()}",
                "name": name,
                "provider": provider_label,
            })

        # Ollama — a single entry for the configured chat model, if it's
        # actually pulled and reachable. Not offered (or probed) in cloud mode.
        if not self.ollama_in_use():
            return models
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                resp = await client.get(f"{settings.OLLAMA_BASE_URL}/api/tags")
                if resp.status_code == 200:
                    target = settings.OLLAMA_MODEL
                    target_base = target.split(":")[0]
                    available = {
                        m.get("name", "")
                        for m in resp.json().get("models", [])
                        # Exclude Ollama's own cloud-proxied models — remote
                        # execution would silently break the "fully local"
                        # guarantee if this ever became selectable.
                        if not m.get("remote_host")
                    }
                    if target in available or any(
                        m.split(":")[0] == target_base for m in available
                    ):
                        models.append({
                            "id": f"ollama:{target}",
                            "name": target,
                            "provider": "Ollama",
                        })
        except Exception as e:
            logger.debug(f"Could not check Ollama model availability: {e}")

        return models

    # ====================================================================
    # Model construction
    # ====================================================================

    def _route_model_id(self) -> str:
        """The model half of the picker's cloud entry, cloud:<id>.

        CLOUD_MODEL when set (the id earlier versions used, so a choice saved
        in the browser stays valid), else GEMINI_MODEL for a Gemini-only setup.
        get_chat_model reads either as "the whole route".
        """
        return settings.CLOUD_MODEL or settings.GEMINI_MODEL

    def _cloud_configured(self) -> bool:
        return bool(settings.CLOUD_API_KEY and settings.CLOUD_API_BASE_URL)

    def _make_ollama(self, model: str | None = None) -> ChatOllama:
        """Build a ChatOllama client for the local Ollama server."""
        return ChatOllama(
            model=model or settings.OLLAMA_MODEL,
            base_url=settings.OLLAMA_BASE_URL,
            temperature=0.2,
            client_kwargs={"timeout": float(settings.OLLAMA_TIMEOUT)},
        )

    def _make_gemini(self, fail_fast: bool = False) -> ChatGoogleGenerativeAI:
        """
        Build a Gemini client on the native Gemini API.

        Not the OpenAI-compatible endpoint: Gemini 3 rejects a multi-hop tool
        loop unless each function call is replayed with its thought_signature,
        which ChatOpenAI drops (400 INVALID_ARGUMENT on the second hop). The
        native client round-trips signatures and tolerates tool calls made by
        another provider earlier in the same turn (Groq -> Gemini fallback).
        Gemini 3 models fix their own sampling, so no temperature is passed.
        """
        return ChatGoogleGenerativeAI(
            model=settings.GEMINI_MODEL,
            google_api_key=settings.GOOGLE_API_KEY,
            timeout=float(settings.CLOUD_TIMEOUT),
            **({"max_retries": 0} if fail_fast else {}),
        )

    def _make_groq(self, model: str | None = None, fail_fast: bool = False) -> ChatGroq:
        """Build a ChatGroq client from the CLOUD_* settings."""
        if not self._cloud_configured():
            raise RuntimeError(
                "Cloud API not configured (set CLOUD_API_KEY and CLOUD_API_BASE_URL)"
            )
        return ChatGroq(
            model=model or settings.CLOUD_MODEL,
            api_key=settings.CLOUD_API_KEY,
            base_url=_groq_base_url(),
            timeout=float(settings.CLOUD_TIMEOUT),
            temperature=0.2,
            streaming=True,
            **({"max_retries": 0} if fail_fast else {}),
        )


# Global instance
llm_service = LLMService()
