"""
Tests for the hybrid search service (search_service.py).

The hybrid path runs against a real LanceDB table in a temp dir (LanceDB's
native hybrid query + RRF reranker can't be meaningfully mocked). Embeddings
are fake deterministic vectors — no embedding model needed.
"""
import math
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from helpers import _fake_vector


PROJECT = "proj-1"

# The fake embedding service embeds every query as _fake_vector(0).
QUERY_VECTOR = _fake_vector(0)


# ── helpers ───────────────────────────────────────────────────────────────────

def _far_vector(seed: int) -> list[float]:
    """A vector well away from QUERY_VECTOR (and from every _fake_vector)."""
    return [math.cos(seed * 1.7 + i * 0.29) * 3.0 for i in range(len(QUERY_VECTOR))]


def _chunk(chunk_id, text, vector, function_name="", file_path="src/foo.py",
           line_start=1, line_end=10):
    return {
        "id": chunk_id,
        "text": text,
        "vector": vector,
        "file_path": file_path,
        "language": "python",
        "function_name": function_name,
        "class_name": "",
        "line_start": line_start,
        "line_end": line_end,
        "chunk_type": "function",
    }


def _store(vdb, chunks, fts=True):
    """Write chunks into the project's table, optionally building the FTS index."""
    assert vdb.add_embeddings(
        PROJECT,
        embeddings=[c["vector"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=chunks,
        ids=[c["id"] for c in chunks],
    )
    if fts:
        assert vdb.create_fts_index(PROJECT)


def _filler(n, start=0):
    """Chunks with neutral text, increasingly far from the query vector."""
    return [
        _chunk(f"fill{i}", f"def helper_{i}(): return {i}", _fake_vector(i + 1),
               function_name=f"helper_{i}", line_start=100 + i * 10,
               line_end=105 + i * 10)
        for i in range(start, start + n)
    ]


@pytest.fixture()
def search_svc():
    from services.search_service import SearchService
    return SearchService()


@pytest.fixture()
def patched(test_vector_db, fake_embedding_service):
    """Point search_service at the temp VectorDB and the fake embedder."""
    with patch("services.search_service.vector_db", test_vector_db), \
         patch("services.search_service.embedding_service", fake_embedding_service):
        yield test_vector_db


# ═══════════════════════════════════════════════════════════════════════════════
# Native hybrid search (real LanceDB)
# ═══════════════════════════════════════════════════════════════════════════════

async def test_hybrid_search_returns_results(search_svc, patched):
    _store(patched, [
        _chunk("auth", "def authenticate(user): check password", QUERY_VECTOR,
               function_name="authenticate"),
        *_filler(5),
    ])

    results = await search_svc.hybrid_search(PROJECT, "authenticate user")

    assert results
    assert results[0].function_name == "authenticate"


async def test_hybrid_search_result_fields(search_svc, patched):
    """Each SearchResult must carry the stored metadata unchanged."""
    _store(patched, [
        _chunk("jwt", "def decode_jwt(token): verify signature", QUERY_VECTOR,
               function_name="decode_jwt", file_path="auth/jwt.py",
               line_start=5, line_end=20),
        *_filler(3),
    ])

    r = (await search_svc.hybrid_search(PROJECT, "decode jwt token"))[0]

    assert r.chunk_id == "jwt"
    assert r.file_path == "auth/jwt.py"
    assert r.line_start == 5
    assert r.line_end == 20
    assert r.language == "python"
    assert r.chunk_type == "function"
    assert "verify signature" in r.text
    assert r.relevance_score == 1.0  # ranked first by both searches


async def test_top_in_both_lists_ranks_first(search_svc, patched):
    """A chunk ranked #1 by BOTH vector and FTS must come out on top."""
    _store(patched, [
        *_filler(6),
        _chunk("top", "def rotate_keys(): fallback signers", QUERY_VECTOR,
               function_name="rotate_keys"),
    ])

    results = await search_svc.hybrid_search(PROJECT, "rotate keys fallback signers")

    assert results[0].chunk_id == "top"


async def test_fts_only_match_is_included(search_svc, patched):
    """RRF returns the union: a keyword hit outside the vector top-k still makes it."""
    _store(patched, [
        _chunk("vec", "def nearest(): pass", QUERY_VECTOR),
        _chunk("kw", "def zebra_unicorn_parser(): pass", _far_vector(1)),
        *_filler(10),
    ])
    # Sanity: "kw" is far outside the 4 nearest vectors.
    nearest = patched.get_or_create_table(PROJECT).search(QUERY_VECTOR).limit(4).to_list()
    assert "kw" not in [row["id"] for row in nearest]

    with patch("services.search_service.settings") as mock_settings:
        mock_settings.RETRIEVAL_CANDIDATES = 4
        mock_settings.MIN_RELEVANCE_SCORE = 0.0
        results = await search_svc.hybrid_search(PROJECT, "zebra_unicorn_parser", n_results=4)

    ids = [r.chunk_id for r in results]
    assert "vec" in ids and "kw" in ids


async def test_hybrid_scores_are_min_max_normalised(search_svc, patched):
    """Raw RRF scores (~0.016-0.033) are rescaled: best = 1.0, worst = 0.0."""
    _store(patched, [
        _chunk(f"c{i}", f"def search_handler_{i}(): search query", _fake_vector(i))
        for i in range(10)
    ])

    results = await search_svc.hybrid_search(PROJECT, "search query", n_results=10)

    scores = [r.relevance_score for r in results]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] == 1.0
    assert scores[-1] == 0.0
    assert all(0.0 <= s <= 1.0 for s in scores)


async def test_hybrid_search_respects_n_results(search_svc, patched):
    _store(patched, [
        _chunk(f"c{i}", f"def code_{i}(): code", _fake_vector(i)) for i in range(20)
    ])

    results = await search_svc.hybrid_search(PROJECT, "code", n_results=5)

    assert len(results) == 5


async def test_no_fts_match_scores_by_distance(search_svc, patched):
    """FTS matching nothing → vector order, scored 1 / (1 + distance)."""
    _store(patched, [
        _chunk("exact", "def alpha(): pass", QUERY_VECTOR),
        *_filler(4),
    ])

    results = await search_svc.hybrid_search(PROJECT, "qqxzv nonexistentterm")

    assert results[0].chunk_id == "exact"
    assert results[0].relevance_score == pytest.approx(1.0)  # distance 0
    assert all(0.0 < r.relevance_score <= 1.0 for r in results)
    scores = [r.relevance_score for r in results]
    assert scores == sorted(scores, reverse=True)


async def test_min_relevance_filter(search_svc, patched):
    """When MIN_RELEVANCE_SCORE > 0, the lowest-ranked results are dropped."""
    _store(patched, [
        _chunk(f"c{i}", f"def query_{i}(): query" if i < 3 else f"def other_{i}(): pass",
               _fake_vector(i))
        for i in range(10)
    ])

    with patch("services.search_service.settings") as mock_settings:
        mock_settings.MAX_SEARCH_RESULTS = 10
        mock_settings.RETRIEVAL_CANDIDATES = 30
        mock_settings.MIN_RELEVANCE_SCORE = 0.5
        results = await search_svc.hybrid_search(PROJECT, "query")

    assert results
    assert len(results) < 10
    assert all(r.relevance_score >= 0.5 for r in results)


# ═══════════════════════════════════════════════════════════════════════════════
# FTS failure → vector-only fallback
# ═══════════════════════════════════════════════════════════════════════════════

async def test_missing_fts_index_falls_back_to_vector(search_svc, patched):
    """A table without an FTS index can't run hybrid; vector results still come back."""
    _store(patched, [_chunk("v1", "def only_vector(): pass", QUERY_VECTOR),
                     *_filler(3)], fts=False)

    results = await search_svc.hybrid_search(PROJECT, "only vector")

    assert results[0].chunk_id == "v1"
    assert results[0].relevance_score == pytest.approx(1.0)


async def test_hybrid_error_falls_back_to_vector(search_svc, fake_embedding_service):
    row = {"id": "v1", "text": "code", "file_path": "a.py", "language": "python",
           "function_name": "fallback_fn", "class_name": "", "line_start": 1,
           "line_end": 2, "chunk_type": "function", "_distance": 0.25}
    table = MagicMock()

    def search(query=None, **kwargs):
        if kwargs.get("query_type") == "hybrid":
            raise RuntimeError("FTS error")
        q = MagicMock()
        q.limit.return_value.to_list.return_value = [row]
        return q

    table.search.side_effect = search

    with patch("services.search_service.vector_db") as mock_vdb, \
         patch("services.search_service.embedding_service", fake_embedding_service):
        mock_vdb.table_exists.return_value = True
        mock_vdb.get_or_create_table.return_value = table
        results = await search_svc.hybrid_search(PROJECT, "something")

    assert [r.function_name for r in results] == ["fallback_fn"]
    assert results[0].relevance_score == pytest.approx(1 / 1.25)


# ═══════════════════════════════════════════════════════════════════════════════
# No table / embedding failure
# ═══════════════════════════════════════════════════════════════════════════════

async def test_no_table_returns_empty(search_svc, fake_embedding_service):
    with patch("services.search_service.vector_db") as mock_vdb, \
         patch("services.search_service.embedding_service", fake_embedding_service):
        mock_vdb.table_exists.return_value = False
        results = await search_svc.hybrid_search("nonexistent-proj", "any query")

    assert results == []


async def test_embed_failure_returns_empty(search_svc):
    bad_embed = MagicMock()
    bad_embed.embed_single = AsyncMock(return_value=[])

    with patch("services.search_service.vector_db") as mock_vdb, \
         patch("services.search_service.embedding_service", bad_embed):
        mock_vdb.table_exists.return_value = True
        results = await search_svc.hybrid_search(PROJECT, "query")

    assert results == []
