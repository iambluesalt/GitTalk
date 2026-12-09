"""
Hybrid search service combining vector similarity and BM25 full-text search.

Uses LanceDB's native hybrid query: one vector search and one FTS search run in
parallel and are fused with LanceDB's built-in Reciprocal Rank Fusion reranker.
"""
from lancedb.rerankers import RRFReranker

from config import settings
from logger import logger
from models import SearchResult
from storage.vector_db import vector_db
from services.embedding_service import embedding_service


# score = sum(1 / (K + rank)) over the vector and FTS rankings. return_score="all"
# keeps each row's FTS `_score`, which is how we tell that FTS matched nothing.
_RRF_RERANKER = RRFReranker(K=60, return_score="all")


class SearchService:
    """Hybrid vector + FTS search with RRF re-ranking."""

    async def hybrid_search(
        self,
        project_id: str,
        query: str,
        n_results: int | None = None,
    ) -> list[SearchResult]:
        """
        Search for code chunks relevant to a query using hybrid search.

        Tries hybrid (vector + FTS) first, falls back to vector-only if FTS fails.
        """
        n_results = n_results or settings.MAX_SEARCH_RESULTS
        # Fetch more candidates than needed so RRF has material to work with
        limit = max(n_results * 4, settings.RETRIEVAL_CANDIDATES)

        if not vector_db.table_exists(project_id):
            logger.warning(f"No vector table for project {project_id}")
            return []

        query_vector = await embedding_service.embed_single(query)
        if not query_vector:
            logger.error("Failed to embed query")
            return []

        try:
            results = self._do_hybrid_search(
                project_id, query, query_vector, limit
            )
        except Exception as e:
            logger.warning(f"Hybrid search failed, falling back to vector-only: {e}")
            results = self._do_vector_only_search(project_id, query_vector, limit)

        # Filter out low-relevance results
        threshold = settings.MIN_RELEVANCE_SCORE
        if threshold > 0:
            results = [r for r in results if r.relevance_score >= threshold]

        return results[:n_results]

    def _do_hybrid_search(
        self,
        project_id: str,
        query: str,
        query_vector: list[float],
        limit: int,
    ) -> list[SearchResult]:
        """Native LanceDB hybrid query: vector + FTS, fused with RRF.

        Raises if the table has no FTS index; the caller falls back to vector-only.
        """
        table = vector_db.get_or_create_table(project_id)
        rows = (
            table.search(query_type="hybrid")
            .vector(query_vector)
            .text(query)
            .rerank(_RRF_RERANKER)
            .limit(limit)
            .to_list()
        )

        if not any(row.get("_score") is not None for row in rows):
            # FTS matched nothing, so the fused order is just the vector order:
            # score by distance, exactly as a vector-only search would.
            logger.debug("FTS returned no results, using vector results only")
            return self._rows_to_results(rows, score_field="_distance", invert=True)

        # Raw RRF scores sit in a narrow band (~0.016-0.033 with K=60); min-max
        # normalise them to 0-1 so MIN_RELEVANCE_SCORE keeps its meaning.
        return self._rows_to_results(rows, score_field="_relevance_score", normalize=True)

    def _do_vector_only_search(
        self,
        project_id: str,
        query_vector: list[float],
        limit: int,
    ) -> list[SearchResult]:
        """Fallback: vector-only search via direct LanceDB table API."""
        table = vector_db.get_or_create_table(project_id)
        rows = table.search(query_vector).limit(limit).to_list()
        return self._rows_to_results(rows, score_field="_distance", invert=True)

    def _rows_to_results(
        self,
        rows: list[dict],
        score_field: str = "_distance",
        invert: bool = False,
        normalize: bool = False,
    ) -> list[SearchResult]:
        """Convert raw LanceDB rows to a SearchResult list.

        invert: map a distance (lower = better) to 1 / (1 + distance).
        normalize: min-max scale the scores to 0-1 (best = 1, worst = 0).
        """
        raw = [row.get(score_field) or 0.0 for row in rows]
        if invert:
            scores = [1.0 / (1.0 + s) for s in raw]
        elif normalize and raw:
            low, high = min(raw), max(raw)
            span = (high - low) or 1.0
            scores = [round((s - low) / span, 3) for s in raw]
        else:
            scores = raw

        return [
            SearchResult(
                chunk_id=row.get("id", ""),
                text=row.get("text", ""),
                file_path=row.get("file_path", ""),
                language=row.get("language", ""),
                function_name=row.get("function_name", ""),
                class_name=row.get("class_name", ""),
                line_start=row.get("line_start", 0),
                line_end=row.get("line_end", 0),
                chunk_type=row.get("chunk_type", ""),
                relevance_score=score,
            )
            for row, score in zip(rows, scores)
        ]


# Global instance
search_service = SearchService()
