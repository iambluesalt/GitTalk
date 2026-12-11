"""
Hybrid search service combining vector similarity and BM25 full-text search.

Uses LanceDB's native hybrid query: one vector search and one FTS search run in
parallel and are fused by rank with LanceDB's built-in MRRReranker.
"""
from lancedb.rerankers import MRRReranker

from config import settings
from logger import logger
from models import SearchResult
from storage.vector_db import vector_db
from services.embedding_service import embedding_service


# score = 0.5 / vector_rank + 0.5 / fts_rank: reciprocal-rank fusion without
# RRF's K=60 smoothing, so a first place in either ranking counts for more.
# Chosen with the eval harness (evals/, README "Evaluation"): on the agent's own
# search queries it matched or beat RRF(K=60) on both test repos. Equal weights
# on purpose: the agent's queries are mostly identifiers, where keyword search
# finds the code, so weighting toward vectors (which wins on plain-English
# questions) cost micrograd 20 points of Hit@1.
# return_score="all" keeps each row's FTS `_score`, which is how we tell that
# FTS matched nothing.
_FUSION = MRRReranker(weight_vector=0.5, weight_fts=0.5, return_score="all")


class SearchService:
    """Hybrid vector + FTS search with reciprocal-rank fusion."""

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
        # Fetch more candidates than needed so the fusion has material to work with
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
        """Native LanceDB hybrid query: vector + FTS, fused by reciprocal rank.

        Raises if the table has no FTS index; the caller falls back to vector-only.
        """
        table = vector_db.get_or_create_table(project_id)
        rows = (
            table.search(query_type="hybrid")
            .vector(query_vector)
            .text(query)
            .rerank(_FUSION)
            .limit(limit)
            .to_list()
        )

        if not any(row.get("_score") is not None for row in rows):
            # FTS matched nothing, so the fused order is just the vector order:
            # score by distance, exactly as a vector-only search would.
            logger.debug("FTS returned no results, using vector results only")
            return self._rows_to_results(rows, score_field="_distance", invert=True)

        # Min-max normalise the fused scores to 0-1 so MIN_RELEVANCE_SCORE
        # means "relative position in this result set" whatever the fusion.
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
