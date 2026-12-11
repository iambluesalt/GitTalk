"""
Tests for the embedding service (embedding_service.py).

Two transports: LangChain's OllamaEmbeddings and in-process fastembed. What is
tested here is the behaviour we layer on top of them: per-model task prefixes,
context truncation, normalisation, request batching, and graceful degradation
when a batch fails. Both transports are stubbed, so no Ollama server or model
download is needed.
"""
import numpy as np
import pytest
from langchain_ollama import OllamaEmbeddings

from services.embedding_service import (
    MAX_EMBED_CHARS,
    EmbeddingService,
    FastEmbedEmbeddings,
    PrefixedOllamaEmbeddings,
    resolve_task_prefixes,
)


@pytest.fixture()
def calls(monkeypatch):
    """Record the texts handed to the underlying client; return dummy vectors."""
    recorded: list[list[str]] = []

    async def _fake(self, texts):
        recorded.append(list(texts))
        return [[0.1, 0.2, 0.3] for _ in texts]

    monkeypatch.setattr(OllamaEmbeddings, "aembed_documents", _fake)
    return recorded


@pytest.fixture()
def embedder():
    """Client configured the way EmbeddingService configures it for nomic."""
    document_prefix, query_prefix = resolve_task_prefixes("nomic-embed-text")
    return PrefixedOllamaEmbeddings(
        model="nomic-embed-text",
        base_url="http://test",
        document_prefix=document_prefix,
        query_prefix=query_prefix,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Task prefix resolution
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("model, expected", [
    ("nomic-embed-text",       ("search_document: ", "search_query: ")),
    ("nomic-embed-text:v1.5",  ("search_document: ", "search_query: ")),
    ("NOMIC-EMBED-TEXT",       ("search_document: ", "search_query: ")),
    ("nomic-ai/nomic-embed-text-v1.5", ("search_document: ", "search_query: ")),
    # Models with no registered prefixes must be left untouched — prefixing a
    # model that doesn't expect one silently corrupts its vectors.
    ("mxbai-embed-large",      ("", "")),
    ("all-minilm",             ("", "")),
    ("",                       ("", "")),
])
def test_resolve_task_prefixes(model, expected):
    assert resolve_task_prefixes(model) == expected


async def test_unprefixed_model_sends_text_verbatim(calls):
    svc = EmbeddingService(model="mxbai-embed-large", provider="ollama")
    await svc.embed_texts(["def foo(): pass"])
    await svc.embed_single("how does auth work")

    assert calls == [["def foo(): pass"], ["how does auth work"]]


# ═══════════════════════════════════════════════════════════════════════════════
# nomic task prefixes
# ═══════════════════════════════════════════════════════════════════════════════

async def test_documents_get_search_document_prefix(embedder, calls):
    await embedder.aembed_documents(["def foo(): pass", "class Bar: ..."])
    assert calls[0] == [
        "search_document: def foo(): pass",
        "search_document: class Bar: ...",
    ]


async def test_query_gets_search_query_prefix(embedder, calls):
    """Queries use the asymmetric query prefix — and must not be double-prefixed."""
    await embedder.aembed_query("how does auth work")
    assert calls[0] == ["search_query: how does auth work"]


async def test_query_returns_single_vector(embedder, calls):
    vector = await embedder.aembed_query("q")
    assert vector == [0.1, 0.2, 0.3]


# ═══════════════════════════════════════════════════════════════════════════════
# Truncation
# ═══════════════════════════════════════════════════════════════════════════════

async def test_long_document_truncated_to_context_limit(embedder, calls):
    await embedder.aembed_documents(["a" * (MAX_EMBED_CHARS * 2)])
    sent = calls[0][0]
    assert sent.startswith("search_document: ")
    assert len(sent) == len("search_document: ") + MAX_EMBED_CHARS


async def test_short_document_not_truncated(embedder, calls):
    await embedder.aembed_documents(["short"])
    assert calls[0] == ["search_document: short"]


# ═══════════════════════════════════════════════════════════════════════════════
# Batching
# ═══════════════════════════════════════════════════════════════════════════════

async def test_empty_input_makes_no_request(calls):
    svc = EmbeddingService(batch_size=4, provider="ollama")
    assert await svc.embed_texts([]) == []
    assert calls == []


async def test_texts_split_into_batches(calls):
    """LangChain sends whole lists in one request, so batching stays our job."""
    svc = EmbeddingService(batch_size=2, provider="ollama")
    results = await svc.embed_texts([f"t{i}" for i in range(5)])

    assert len(results) == 5
    assert [len(batch) for batch in calls] == [2, 2, 1]


# ═══════════════════════════════════════════════════════════════════════════════
# Failure handling
# ═══════════════════════════════════════════════════════════════════════════════

async def test_failed_batch_retries_individually(monkeypatch):
    """A batch that blows up is retried one text at a time before giving up."""
    attempts: list[int] = []

    async def _fake(self, texts):
        attempts.append(len(texts))
        if len(texts) > 1:
            raise RuntimeError("context length exceeded")
        return [[1.0, 2.0]]

    monkeypatch.setattr(OllamaEmbeddings, "aembed_documents", _fake)

    svc = EmbeddingService(batch_size=3, provider="ollama")
    results = await svc.embed_texts(["a", "b", "c"])

    assert attempts == [3, 1, 1, 1]  # failed batch, then one-by-one
    assert results == [[1.0, 2.0]] * 3


async def test_single_failure_falls_back_to_zero_vector(monkeypatch):
    from config import settings

    async def _always_fails(self, texts):
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(OllamaEmbeddings, "aembed_documents", _always_fails)

    svc = EmbeddingService(batch_size=2, provider="ollama")
    results = await svc.embed_texts(["a", "b"])

    assert results == [[0.0] * settings.EMBEDDING_DIMENSIONS] * 2


async def test_embed_single_delegates_to_query_path(calls):
    svc = EmbeddingService(provider="ollama")
    vector = await svc.embed_single("find the router")

    assert calls[0] == ["search_query: find the router"]
    assert vector == [0.1, 0.2, 0.3]


# ═══════════════════════════════════════════════════════════════════════════════
# fastembed backend
# ═══════════════════════════════════════════════════════════════════════════════

class _FakeTextEmbedding:
    """Stands in for fastembed.TextEmbedding: vector = [len(text), 0, 0]."""

    def __init__(self):
        self.seen: list[str] = []

    def embed(self, texts, batch_size=None):
        self.seen.extend(texts)
        for t in texts:
            yield np.array([float(len(t)), 0.0, 0.0])


@pytest.fixture()
def fake_fastembed(monkeypatch):
    fake = _FakeTextEmbedding()
    monkeypatch.setattr(FastEmbedEmbeddings, "_get_model", lambda self: fake)
    return fake


async def test_fastembed_is_default_provider():
    svc = EmbeddingService()
    assert svc.provider == "fastembed"
    assert isinstance(svc.embeddings, FastEmbedEmbeddings)


async def test_fastembed_applies_nomic_prefixes(fake_fastembed):
    svc = EmbeddingService(model="nomic-ai/nomic-embed-text-v1.5", provider="fastembed")
    await svc.embed_texts(["def foo(): pass"])
    await svc.embed_single("find the router")

    assert fake_fastembed.seen == [
        "search_document: def foo(): pass",
        "search_query: find the router",
    ]


async def test_fastembed_truncates_long_documents(fake_fastembed):
    svc = EmbeddingService(model="nomic-ai/nomic-embed-text-v1.5", provider="fastembed")
    await svc.embed_texts(["a" * (MAX_EMBED_CHARS * 2)])
    assert len(fake_fastembed.seen[0]) == len("search_document: ") + MAX_EMBED_CHARS


async def test_fastembed_returns_unit_vectors_in_input_order(fake_fastembed):
    """Texts are length-sorted for inference; output must follow input order."""
    svc = EmbeddingService(model="plain-model", provider="fastembed")
    results = await svc.embed_texts(["ccc", "a", "bb"])

    assert results == [[1.0, 0.0, 0.0]] * 3  # all L2-normalised
    assert fake_fastembed.seen == ["a", "bb", "ccc"]


async def test_fastembed_is_available_when_model_loads(fake_fastembed):
    assert await EmbeddingService(provider="fastembed").is_available() is True


async def test_fastembed_unavailable_when_model_fails(monkeypatch):
    def _boom(self):
        raise RuntimeError("no network")

    monkeypatch.setattr(FastEmbedEmbeddings, "_get_model", _boom)
    assert await EmbeddingService(provider="fastembed").is_available() is False
