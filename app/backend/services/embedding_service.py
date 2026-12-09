"""
Embedding service for code chunks and search queries.

Two interchangeable backends, selected by settings.EMBEDDING_PROVIDER:
  - fastembed (default): ONNX Runtime on CPU, in-process, no server needed
  - ollama: LangChain's OllamaEmbeddings against a local Ollama server
"""
import asyncio
import threading

import httpx
import numpy as np
from langchain_ollama import OllamaEmbeddings

from config import settings
from logger import logger


# Safety cap on a single embedding input. nomic-embed-text tops out at 8192
# tokens; this leaves room for prefix overhead and is a harmless ceiling for
# models with a larger context.
MAX_EMBED_CHARS = 24000  # ~6000 tokens at 4 chars/token, safe margin

# Embedding models needing asymmetric task prefixes, keyed by model-name prefix.
# Applying these to a model that doesn't expect them corrupts the vectors, so
# the mapping is opt-in per family rather than unconditional.
TASK_PREFIXES: dict[str, tuple[str, str]] = {
    # family: (document_prefix, query_prefix)
    "nomic-embed": ("search_document: ", "search_query: "),
}

# Texts per ONNX forward pass. Attention memory grows with batch * seq_len^2
# and chunks run to ~1500 tokens, so this stays small to bound peak RAM.
FASTEMBED_INFERENCE_BATCH = 4


def resolve_task_prefixes(model: str) -> tuple[str, str]:
    """Return the (document, query) prefixes an embedding model expects."""
    # Hugging Face ids carry an org prefix ("nomic-ai/nomic-embed-text-v1.5")
    name = model.strip().lower().rsplit("/", 1)[-1]
    for family, prefixes in TASK_PREFIXES.items():
        if name.startswith(family):
            return prefixes
    return "", ""


def _truncate(text: str) -> str:
    """Truncate text to fit within the embedding model context window."""
    if len(text) <= MAX_EMBED_CHARS:
        return text
    return text[:MAX_EMBED_CHARS]


class PrefixedOllamaEmbeddings(OllamaEmbeddings):
    """
    OllamaEmbeddings with per-task prefixes and context truncation.

    Models like nomic-embed-text distinguish indexed documents from queries via
    a task prefix; LangChain's client injects neither prefixes nor truncation.
    Both prefixes default to empty, so a model that doesn't want them is left
    untouched.
    """

    document_prefix: str = ""
    query_prefix: str = ""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return super().embed_documents(
            [f"{self.document_prefix}{_truncate(t)}" for t in texts]
        )

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return await super().aembed_documents(
            [f"{self.document_prefix}{_truncate(t)}" for t in texts]
        )

    def embed_query(self, text: str) -> list[float]:
        # Bypass our own embed_documents so the query prefix isn't overwritten
        results = super().embed_documents([f"{self.query_prefix}{_truncate(text)}"])
        return results[0] if results else []

    async def aembed_query(self, text: str) -> list[float]:
        results = await super().aembed_documents(
            [f"{self.query_prefix}{_truncate(text)}"]
        )
        return results[0] if results else []


class FastEmbedEmbeddings:
    """
    In-process CPU embeddings via fastembed (ONNX Runtime).

    Exposes the async slice of the LangChain Embeddings interface that
    EmbeddingService uses, with the same prefixes and truncation as
    PrefixedOllamaEmbeddings. The model loads on first use and is cached for
    the process; encoding runs in a worker thread so the event loop stays free.
    """

    def __init__(
        self,
        model: str,
        cache_dir: str | None = None,
        threads: int | None = None,
        document_prefix: str = "",
        query_prefix: str = "",
    ):
        self.model = model
        self.cache_dir = cache_dir
        self.threads = threads
        self.document_prefix = document_prefix
        self.query_prefix = query_prefix
        self._model = None
        self._lock = threading.Lock()

    def _get_model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from fastembed import TextEmbedding

                    logger.info(f"Loading fastembed model '{self.model}'")
                    self._model = TextEmbedding(
                        self.model, cache_dir=self.cache_dir, threads=self.threads
                    )
        return self._model

    def _encode(self, texts: list[str]) -> list[list[float]]:
        model = self._get_model()
        # Sort by length so each inference batch pads to similar sizes
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        vectors = list(
            model.embed([texts[i] for i in order], batch_size=FASTEMBED_INFERENCE_BATCH)
        )
        out: list[list[float]] = [[] for _ in texts]
        for pos, i in enumerate(order):
            v = np.asarray(vectors[pos], dtype=np.float32)
            # fastembed returns raw pooled vectors; Ollama L2-normalises, and
            # LanceDB's default L2 metric only ranks like cosine on unit vectors
            norm = float(np.linalg.norm(v))
            out[i] = (v / norm if norm else v).tolist()
        return out

    async def load(self) -> None:
        await asyncio.to_thread(self._get_model)

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(
            self._encode, [f"{self.document_prefix}{_truncate(t)}" for t in texts]
        )

    async def aembed_query(self, text: str) -> list[float]:
        results = await asyncio.to_thread(
            self._encode, [f"{self.query_prefix}{_truncate(text)}"]
        )
        return results[0] if results else []


class EmbeddingService:
    """Generates embeddings via fastembed or Ollama, batching and degrading gracefully."""

    MAX_EMBED_CHARS = MAX_EMBED_CHARS

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        batch_size: int | None = None,
        provider: str | None = None,
    ):
        self.provider = provider or settings.EMBEDDING_PROVIDER
        self.base_url = (base_url or settings.OLLAMA_BASE_URL).rstrip("/")
        default_model = (
            settings.FASTEMBED_MODEL if self.provider == "fastembed"
            else settings.OLLAMA_EMBED_MODEL
        )
        self.model = model or default_model
        self.batch_size = batch_size or settings.EMBEDDING_BATCH_SIZE
        self.timeout = settings.OLLAMA_TIMEOUT

        document_prefix, query_prefix = resolve_task_prefixes(self.model)
        if not document_prefix:
            logger.debug(f"No task prefixes registered for embed model '{self.model}'")
        if self.provider == "fastembed":
            self.embeddings = FastEmbedEmbeddings(
                model=self.model,
                cache_dir=str(settings.FASTEMBED_CACHE_DIR),
                threads=settings.FASTEMBED_THREADS,
                document_prefix=document_prefix,
                query_prefix=query_prefix,
            )
        else:
            self.embeddings = PrefixedOllamaEmbeddings(
                model=self.model,
                base_url=self.base_url,
                client_kwargs={"timeout": float(self.timeout)},
                document_prefix=document_prefix,
                query_prefix=query_prefix,
            )

    def describe(self) -> str:
        """Human-readable backend identity for logs and error messages."""
        if self.provider == "fastembed":
            return f"fastembed model '{self.model}'"
        return f"Ollama model '{self.model}' at {self.base_url}"

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """
        Generate embeddings for a list of document texts, batching as needed.

        Ollama receives the whole list in one /api/embed request, so batching
        stays here to keep individual requests bounded.

        Args:
            texts: List of text strings to embed

        Returns:
            List of embedding vectors (one per text)
        """
        if not texts:
            return []

        all_embeddings: list[list[float]] = []

        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            try:
                batch_embeddings = await self.embeddings.aembed_documents(batch)
                all_embeddings.extend(batch_embeddings)
            except Exception as e:
                # If batch fails (e.g. context length), fall back to one-by-one
                logger.warning(f"Batch embed failed ({len(batch)} texts), retrying individually: {e}")
                for text in batch:
                    try:
                        single = await self.embeddings.aembed_documents([text])
                        all_embeddings.extend(single)
                    except Exception as e2:
                        logger.warning(f"Single embed failed, using zero vector: {e2}")
                        all_embeddings.append([0.0] * settings.EMBEDDING_DIMENSIONS)

        return all_embeddings

    async def embed_single(self, text: str) -> list[float]:
        """Generate embedding for a single query text."""
        return await self.embeddings.aembed_query(text)

    async def is_available(self) -> bool:
        """Check the embedding backend can produce vectors."""
        if self.provider == "fastembed":
            try:
                # Loads (on first run, downloads) the model; cached afterwards
                await self.embeddings.load()
                return True
            except Exception as e:
                logger.warning(f"fastembed model '{self.model}' unavailable: {e}")
                return False
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                # Check Ollama is running
                response = await client.get(f"{self.base_url}/api/tags")
                if response.status_code != 200:
                    return False

                # Check the embedding model is available
                data = response.json()
                models = [m.get("name", "") for m in data.get("models", [])]
                # Match model name with or without :latest tag
                target = self.model
                target_with_tag = f"{target}:latest"
                return any(
                    m == target or m == target_with_tag or m.split(":")[0] == target
                    for m in models
                )
        except Exception:
            return False


# Global instance
embedding_service = EmbeddingService()
