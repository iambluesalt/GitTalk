"""
Tests for the LLM service (llm_service.py).

The service is backed by LangChain chat models, so transport-level parsing
(NDJSON / SSE) is LangChain's concern and is not retested here. These cover
our own seams: model-override parsing, provider routing, Groq base-URL
normalisation, chunk-text extraction, hybrid fallback semantics, and the
httpx-based introspection helpers (mocked via respx).
"""
import pytest
import respx
import httpx

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.runnables import RunnableWithFallbacks
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama


@pytest.fixture()
def llm(monkeypatch):
    from services import llm_service
    # Independent of the developer's .env: Groq-only route, no Gemini key,
    # and no cooldowns leaking between tests.
    monkeypatch.setattr("services.llm_service.settings.LLM_ROUTE", "groq")
    monkeypatch.setattr("services.llm_service.settings.GOOGLE_API_KEY", None)
    monkeypatch.setattr(llm_service, "_cooldown_until", {})
    return llm_service.LLMService()


@pytest.fixture()
def cloud_settings(monkeypatch):
    """Patch fake cloud credentials into settings."""
    monkeypatch.setattr("services.llm_service.settings.CLOUD_API_KEY",      "fake-key")
    monkeypatch.setattr("services.llm_service.settings.CLOUD_API_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.setattr("services.llm_service.settings.CLOUD_MODEL",        "fake-model")


# ═══════════════════════════════════════════════════════════════════════════════
# parse_model_override
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("override, expected_provider, expected_model", [
    ("cloud:gemini-2.0-flash",       "cloud",  "gemini-2.0-flash"),
    ("cloud:gpt-4o-mini",            "cloud",  "gpt-4o-mini"),
    ("ollama:qwen2.5-coder:7b",      "ollama", "qwen2.5-coder:7b"),
    ("ollama:deepseek-r1:8b",        "ollama", "deepseek-r1:8b"),
    ("bare-model-name",              None,     "bare-model-name"),
    (None,                           None,     None),
    ("",                             None,     None),
])
def test_parse_model_override(llm, override, expected_provider, expected_model):
    provider, model = llm.parse_model_override(override or None)
    assert provider == expected_provider
    assert model   == expected_model


# ═══════════════════════════════════════════════════════════════════════════════
# Groq base-URL normalisation
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("configured, expected", [
    # The groq client appends /openai/v1 itself — the suffix must be stripped
    ("https://api.groq.com/openai/v1",  "https://api.groq.com"),
    ("https://api.groq.com/openai/v1/", "https://api.groq.com"),
    ("https://api.groq.com/openai",     "https://api.groq.com"),
    ("https://api.groq.com",            "https://api.groq.com"),
    ("https://proxy.internal/openai/v1", "https://proxy.internal"),
    (None,                              None),
    ("",                                None),
])
def test_groq_base_url_normalisation(monkeypatch, configured, expected):
    from services.llm_service import _groq_base_url
    monkeypatch.setattr("services.llm_service.settings.CLOUD_API_BASE_URL", configured)
    assert _groq_base_url() == expected


# ═══════════════════════════════════════════════════════════════════════════════
# Chunk text extraction
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("content, expected", [
    ("plain text",                                          "plain text"),
    ("",                                                    ""),
    ([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}], "ab"),
    (["raw", {"type": "text", "text": "!"}],                "raw!"),
    ([{"type": "image", "url": "x"}],                       ""),
])
def test_chunk_text_extraction(content, expected):
    from services.llm_service import _chunk_text
    assert _chunk_text(AIMessageChunk(content=content)) == expected


# ═══════════════════════════════════════════════════════════════════════════════
# get_chat_model — provider routing
# ═══════════════════════════════════════════════════════════════════════════════

def test_get_chat_model_ollama_provider(llm, monkeypatch):
    monkeypatch.setattr("services.llm_service.settings.LLM_PROVIDER", "ollama")
    model = llm.get_chat_model()
    assert isinstance(model, ChatOllama)


def test_get_chat_model_cloud_provider(llm, monkeypatch, cloud_settings):
    monkeypatch.setattr("services.llm_service.settings.LLM_PROVIDER", "cloud")
    model = llm.get_chat_model()
    assert isinstance(model, ChatGroq)
    assert model.model_name == "fake-model"


def test_get_chat_model_hybrid_attaches_fallback(llm, monkeypatch, cloud_settings):
    monkeypatch.setattr("services.llm_service.settings.LLM_PROVIDER", "hybrid")
    model = llm.get_chat_model()
    assert isinstance(model, RunnableWithFallbacks)
    # Groq carries a rate-limit listener because a fallback follows it
    assert isinstance(model.runnable.bound, ChatGroq)
    assert model.runnable.bound.max_retries == 0
    assert isinstance(model.fallbacks[0], ChatOllama)


def test_get_chat_model_hybrid_without_cloud_uses_ollama(llm, monkeypatch):
    """Hybrid with no cloud credentials must go straight to Ollama, not error."""
    monkeypatch.setattr("services.llm_service.settings.LLM_PROVIDER", "hybrid")
    monkeypatch.setattr("services.llm_service.settings.CLOUD_API_KEY", None)
    monkeypatch.setattr("services.llm_service.settings.CLOUD_API_BASE_URL", None)
    model = llm.get_chat_model()
    assert isinstance(model, ChatOllama)


@pytest.mark.parametrize("override, expected_cls, expected_model", [
    ("ollama:deepseek-r1:8b", ChatOllama, "deepseek-r1:8b"),
    ("cloud:llama-3.3-70b",   ChatGroq,   "llama-3.3-70b"),
])
def test_get_chat_model_override_wins(llm, monkeypatch, cloud_settings,
                                      override, expected_cls, expected_model):
    """A 'provider:model' override beats LLM_PROVIDER and the configured model."""
    monkeypatch.setattr("services.llm_service.settings.LLM_PROVIDER", "hybrid")
    model = llm.get_chat_model(override)
    assert isinstance(model, expected_cls)
    name = getattr(model, "model", None) or model.model_name
    assert name == expected_model


def test_make_groq_raises_when_not_configured(llm, monkeypatch):
    monkeypatch.setattr("services.llm_service.settings.CLOUD_API_KEY",     None)
    monkeypatch.setattr("services.llm_service.settings.CLOUD_API_BASE_URL", None)
    with pytest.raises(RuntimeError, match="not configured"):
        llm._make_groq()


# ═══════════════════════════════════════════════════════════════════════════════
# Hybrid fallback semantics
#
# We rely on RunnableWithFallbacks.astream pulling the *first* chunk inside its
# try block: a primary that fails before yielding anything falls back, one that
# fails mid-stream propagates. That matches the previous hand-rolled behaviour,
# so it is pinned here.
# ═══════════════════════════════════════════════════════════════════════════════


async def _stream_text(llm):
    """Stream the routed chat model's text the way the agent consumes it."""
    from services.llm_service import _chunk_text

    async for chunk in llm.get_chat_model().astream([{"role": "user", "content": "q"}]):
        if text := _chunk_text(chunk):
            yield text

async def test_hybrid_falls_back_when_cloud_fails_immediately(llm, monkeypatch):
    monkeypatch.setattr("services.llm_service.settings.LLM_PROVIDER", "hybrid")
    monkeypatch.setattr(
        llm, "_make_groq",
        lambda *_a, **_kw: FakeListChatModel(responses=["cloud"], error_on_chunk_number=0),
    )
    monkeypatch.setattr(
        llm, "_make_ollama", lambda *_a, **_kw: FakeListChatModel(responses=["local"])
    )
    monkeypatch.setattr(llm, "_cloud_configured", lambda: True)

    tokens = [t async for t in _stream_text(llm)]
    assert "".join(tokens) == "local"


async def test_hybrid_propagates_when_cloud_fails_mid_stream(llm, monkeypatch):
    """Once tokens have been emitted, a failure must surface — not silently restart."""
    monkeypatch.setattr("services.llm_service.settings.LLM_PROVIDER", "hybrid")
    monkeypatch.setattr(
        llm, "_make_groq",
        lambda *_a, **_kw: FakeListChatModel(responses=["cloud"], error_on_chunk_number=2),
    )
    monkeypatch.setattr(
        llm, "_make_ollama", lambda *_a, **_kw: FakeListChatModel(responses=["local"])
    )
    monkeypatch.setattr(llm, "_cloud_configured", lambda: True)

    tokens = []
    with pytest.raises(Exception):
        async for t in _stream_text(llm):
            tokens.append(t)

    assert "".join(tokens) == "cl"  # partial primary output, no fallback restart


# ═══════════════════════════════════════════════════════════════════════════════
# generate_title
# ═══════════════════════════════════════════════════════════════════════════════

async def test_generate_title_falls_back_to_truncated_message(llm, monkeypatch):
    """If the fast model is unreachable, fall back to the first 60 chars."""
    monkeypatch.setattr("services.llm_service.settings.LLM_PROVIDER", "hybrid")
    monkeypatch.setattr(
        "services.llm_service.settings.OLLAMA_BASE_URL", "http://127.0.0.1:1"
    )
    message = "How does the authentication middleware validate refresh tokens in this repo?"
    title = await llm.generate_title(message)
    assert title == message[:60].rstrip()


async def test_generate_title_cloud_mode_skips_ollama(llm, monkeypatch):
    """Cloud-only setups go straight to the fallback without touching Ollama."""
    monkeypatch.setattr("services.llm_service.settings.LLM_PROVIDER", "cloud")

    def _no_ollama(*args, **kwargs):
        raise AssertionError("ChatOllama must not be built in cloud mode")

    monkeypatch.setattr("services.llm_service.ChatOllama", _no_ollama)
    message = "How does the authentication middleware validate refresh tokens in this repo?"
    assert await llm.generate_title(message) == message[:60].rstrip()


# ═══════════════════════════════════════════════════════════════════════════════
# check_availability
# ═══════════════════════════════════════════════════════════════════════════════

@respx.mock
async def test_check_availability_reports_both(llm, monkeypatch, cloud_settings):
    monkeypatch.setattr("services.llm_service.settings.LLM_PROVIDER", "hybrid")
    monkeypatch.setattr("services.llm_service.settings.OLLAMA_BASE_URL", "http://localhost:11434")
    monkeypatch.setattr("services.llm_service.settings.OLLAMA_MODEL", "qwen2.5-coder")
    respx.get("http://localhost:11434/api/tags").mock(
        return_value=httpx.Response(200, json={"models": [{"name": "qwen2.5-coder:7b"}]})
    )

    status = await llm.check_availability()
    assert status == {"ollama": True, "cloud": True}


@respx.mock
async def test_check_availability_ollama_down(llm, monkeypatch):
    monkeypatch.setattr("services.llm_service.settings.LLM_PROVIDER", "hybrid")
    monkeypatch.setattr("services.llm_service.settings.OLLAMA_BASE_URL", "http://localhost:11434")
    monkeypatch.setattr("services.llm_service.settings.CLOUD_API_KEY", None)
    monkeypatch.setattr("services.llm_service.settings.GOOGLE_API_KEY", None)
    respx.get("http://localhost:11434/api/tags").mock(side_effect=httpx.ConnectError("down"))

    status = await llm.check_availability()
    assert status == {"ollama": False, "cloud": False}


async def test_check_availability_counts_gemini_as_cloud(llm, monkeypatch):
    """A Gemini-only route is a working cloud setup even with no Groq key."""
    monkeypatch.setattr("services.llm_service.settings.OLLAMA_BASE_URL", "http://127.0.0.1:9")
    monkeypatch.setattr("services.llm_service.settings.CLOUD_API_KEY", None)
    monkeypatch.setattr("services.llm_service.settings.GOOGLE_API_KEY", "g-key")
    monkeypatch.setattr("services.llm_service.settings.LLM_ROUTE", "gemini")

    status = await llm.check_availability()
    assert status["cloud"] is True


@respx.mock(assert_all_called=False)
async def test_check_availability_cloud_mode_never_probes_ollama(llm, monkeypatch, cloud_settings):
    """Ollama is optional: cloud mode reports it as n/a (None) without a request."""
    monkeypatch.setattr("services.llm_service.settings.LLM_PROVIDER", "cloud")
    monkeypatch.setattr("services.llm_service.settings.OLLAMA_BASE_URL", "http://localhost:11434")
    probe = respx.get("http://localhost:11434/api/tags").mock(
        return_value=httpx.Response(200, json={"models": []})
    )

    status = await llm.check_availability()
    assert status == {"ollama": None, "cloud": True}
    assert not probe.called


# ═══════════════════════════════════════════════════════════════════════════════
# list_models
# ═══════════════════════════════════════════════════════════════════════════════

@respx.mock
async def test_list_models_includes_ollama_models(llm, monkeypatch):
    monkeypatch.setattr("services.llm_service.settings.LLM_PROVIDER", "hybrid")
    monkeypatch.setattr("services.llm_service.settings.CLOUD_API_KEY", None)
    monkeypatch.setattr("services.llm_service.settings.OLLAMA_EMBED_MODEL", "nomic-embed-text")
    monkeypatch.setattr("services.llm_service.settings.OLLAMA_BASE_URL", "http://localhost:11434")
    # list_models only lists the configured chat model; pin it so .env can't leak in
    monkeypatch.setattr("services.llm_service.settings.OLLAMA_MODEL", "qwen2.5-coder:7b")

    payload = {"models": [{"name": "qwen2.5-coder:7b"}, {"name": "nomic-embed-text"}]}
    respx.get("http://localhost:11434/api/tags").mock(
        return_value=httpx.Response(200, json=payload)
    )

    models = await llm.list_models()
    ids = [m["id"] for m in models]
    assert "ollama:qwen2.5-coder:7b" in ids
    # Embed model must be excluded
    assert "ollama:nomic-embed-text" not in ids


@respx.mock
async def test_list_models_includes_cloud_model(llm, monkeypatch):
    monkeypatch.setattr("services.llm_service.settings.CLOUD_API_KEY",      "key")
    monkeypatch.setattr("services.llm_service.settings.CLOUD_API_BASE_URL", "http://x/v1")
    monkeypatch.setattr("services.llm_service.settings.CLOUD_MODEL",        "gemini-flash")
    monkeypatch.setattr("services.llm_service.settings.CLOUD_API_PROVIDER", "Gemini")

    respx.get("http://localhost:11434/api/tags").mock(
        return_value=httpx.Response(200, json={"models": []})
    )

    models = await llm.list_models()
    ids = [m["id"] for m in models]
    assert "cloud:gemini-flash" in ids


@respx.mock
async def test_list_models_ollama_down_returns_cloud_only(llm, monkeypatch):
    monkeypatch.setattr("services.llm_service.settings.CLOUD_API_KEY",      "key")
    monkeypatch.setattr("services.llm_service.settings.CLOUD_API_BASE_URL", "http://x/v1")
    monkeypatch.setattr("services.llm_service.settings.CLOUD_MODEL",        "gpt-4o-mini")
    monkeypatch.setattr("services.llm_service.settings.CLOUD_API_PROVIDER", "OpenAI")

    respx.get("http://localhost:11434/api/tags").mock(side_effect=httpx.ConnectError("down"))

    models = await llm.list_models()
    assert any(m["id"] == "cloud:gpt-4o-mini" for m in models)


@respx.mock(assert_all_called=False)
async def test_list_models_cloud_mode_skips_ollama(llm, monkeypatch, cloud_settings):
    """In cloud mode the picker offers the cloud route only, and Ollama isn't probed."""
    monkeypatch.setattr("services.llm_service.settings.LLM_PROVIDER", "cloud")
    monkeypatch.setattr("services.llm_service.settings.OLLAMA_BASE_URL", "http://localhost:11434")
    monkeypatch.setattr("services.llm_service.settings.OLLAMA_MODEL", "qwen2.5-coder:7b")
    probe = respx.get("http://localhost:11434/api/tags").mock(
        return_value=httpx.Response(200, json={"models": [{"name": "qwen2.5-coder:7b"}]})
    )

    models = await llm.list_models()
    assert [m["id"] for m in models] == ["cloud:fake-model"]
    assert not probe.called


# ═══════════════════════════════════════════════════════════════════════════════
# LLM_ROUTE — cloud provider chain, failover, rate-limit cooldown
# ═══════════════════════════════════════════════════════════════════════════════

from langchain_core.language_models.chat_models import BaseChatModel  # noqa: E402
from langchain_google_genai import ChatGoogleGenerativeAI  # noqa: E402


class _RateLimitedModel(BaseChatModel):
    """Fails like the Groq SDK does when the per-minute token budget is spent."""

    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "rate-limited-fake"

    def _generate(self, *args, **kwargs):
        self.calls += 1
        raise RuntimeError("Error code: 413 - {'error': {'code': 'rate_limit_exceeded'}}")

    def _stream(self, *args, **kwargs):
        self.calls += 1
        raise RuntimeError("Error code: 413 - {'error': {'code': 'rate_limit_exceeded'}}")
        yield  # pragma: no cover


@pytest.fixture()
def two_pool_route(monkeypatch, cloud_settings):
    monkeypatch.setattr("services.llm_service.settings.LLM_PROVIDER", "cloud")
    monkeypatch.setattr("services.llm_service.settings.LLM_ROUTE", "groq,gemini")
    monkeypatch.setattr("services.llm_service.settings.GOOGLE_API_KEY", "fake-google-key")


def test_route_builds_groq_then_gemini(llm, two_pool_route):
    model = llm.get_chat_model()
    assert isinstance(model, RunnableWithFallbacks)
    groq, gemini = model.runnable.bound, model.fallbacks[0].bound
    assert isinstance(groq, ChatGroq) and groq.max_retries == 0  # fail fast to the next pool
    assert isinstance(gemini, ChatGoogleGenerativeAI)
    assert gemini.model.endswith("gemini-3.5-flash-lite")  # last in chain: keeps its retries


def test_route_drops_provider_without_key(llm, two_pool_route, monkeypatch):
    monkeypatch.setattr("services.llm_service.settings.GOOGLE_API_KEY", None)
    assert isinstance(llm.get_chat_model(), ChatGroq)


async def test_rate_limit_fails_over_and_starts_cooldown(llm, two_pool_route, monkeypatch):
    from services import llm_service

    limited = _RateLimitedModel()
    monkeypatch.setattr(llm, "_make_groq", lambda **_kw: limited)
    monkeypatch.setattr(llm, "_make_gemini", lambda **_kw: FakeListChatModel(responses=["ok"]))

    chunks = [c async for c in llm.get_chat_model().astream("hi")]
    assert "".join(c.content for c in chunks) == "ok"  # Gemini answered
    assert limited.calls == 1
    assert "groq" in llm_service._cooldown_until

    # While Groq rests, the next turn goes straight to Gemini
    assert isinstance(llm.get_chat_model(), FakeListChatModel)


@pytest.mark.parametrize("error, status", [
    ("Error code: 429 - {'error': {'code': 'rate_limit_exceeded'}}", "429"),
    ("Error calling model 'gemini-3.5-flash-lite' (RESOURCE_EXHAUSTED): "
     "429 RESOURCE_EXHAUSTED. {'error': {'code': 429}}", "429"),
])
def test_cooldown_recognises_groq_and_gemini_rate_limits(monkeypatch, error, status):
    from types import SimpleNamespace
    from services import llm_service

    monkeypatch.setattr(llm_service, "_cooldown_until", {})
    llm_service._note_failure("p", SimpleNamespace(error=error))
    assert "p" in llm_service._cooldown_until


def test_cooldown_ignores_other_errors(monkeypatch):
    from types import SimpleNamespace
    from services import llm_service

    monkeypatch.setattr(llm_service, "_cooldown_until", {})
    llm_service._note_failure("p", SimpleNamespace(error="Error calling model 'x' (INVALID_ARGUMENT): 400"))
    assert llm_service._cooldown_until == {}


async def test_all_providers_resting_still_tries_them(llm, two_pool_route, monkeypatch):
    import time
    from services import llm_service

    far = time.monotonic() + 999
    monkeypatch.setattr(llm_service, "_cooldown_until", {"groq": far, "gemini": far})
    assert isinstance(llm.get_chat_model(), RunnableWithFallbacks)


def test_picker_default_cloud_entry_keeps_the_route(llm, two_pool_route):
    """The UI sends cloud:<CLOUD_MODEL> on every message; it must not bypass fallbacks."""
    from services.llm_service import settings

    model = llm.get_chat_model(f"cloud:{settings.CLOUD_MODEL}")
    assert isinstance(model, RunnableWithFallbacks)


def test_explicit_other_cloud_model_is_pinned(llm, two_pool_route):
    model = llm.get_chat_model("cloud:some-other-groq-model")
    assert isinstance(model, ChatGroq) and model.model_name == "some-other-groq-model"


@pytest.fixture()
def gemini_only(monkeypatch):
    """Only a Gemini key: no Groq credentials or model at all."""
    monkeypatch.setattr("services.llm_service.settings.LLM_PROVIDER", "cloud")
    monkeypatch.setattr("services.llm_service.settings.LLM_ROUTE", "gemini")
    monkeypatch.setattr("services.llm_service.settings.GOOGLE_API_KEY", "fake-google-key")
    monkeypatch.setattr("services.llm_service.settings.GEMINI_MODEL", "gemini-test")
    monkeypatch.setattr("services.llm_service.settings.CLOUD_API_KEY", None)
    monkeypatch.setattr("services.llm_service.settings.CLOUD_MODEL", None)


async def test_list_models_gemini_only_offers_the_route(llm, gemini_only):
    """A Gemini-only setup still gets a picker entry (it used to need a Groq key)."""
    assert await llm.list_models() == [
        {"id": "cloud:gemini-test", "name": "gemini-test", "provider": "Gemini"}
    ]


def test_gemini_only_picker_entry_uses_gemini(llm, gemini_only):
    """Sending that entry back must build Gemini, not a Groq client named after it."""
    model = llm.get_chat_model("cloud:gemini-test")
    assert isinstance(model, ChatGoogleGenerativeAI)


async def test_list_models_names_every_provider_in_the_route(llm, two_pool_route):
    models = await llm.list_models()
    assert models[0]["id"] == "cloud:fake-model"  # unchanged id, so saved choices survive
    assert models[0]["name"] == "fake-model → gemini-3.5-flash-lite"
    assert models[0]["provider"] == "Cloud route"
