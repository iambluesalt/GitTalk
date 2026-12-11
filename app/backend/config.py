"""
Configuration management for GitTalk backend.
Uses Pydantic settings for environment variable management.
"""
from pydantic_settings import BaseSettings
from pathlib import Path
from typing import Literal


_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_ENV_FILE = _PROJECT_ROOT / ".env"


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Application
    APP_NAME: str = "GitTalk"
    DEBUG: bool = False
    LOG_LEVEL: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # Directories
    PROJECT_ROOT: Path = _PROJECT_ROOT
    GITTALK_REPOS_DIR: Path = _PROJECT_ROOT / "cloned_repos"
    DATA_DIR: Path = _PROJECT_ROOT / "data"
    VECTOR_DB_PATH: Path = _PROJECT_ROOT / "data" / "lancedb"
    METADATA_DB_PATH: Path = _PROJECT_ROOT / "data" / "metadata.db"

    # GitHub
    GITHUB_TOKEN: str | None = None

    # Clone settings
    MAX_REPO_SIZE_MB: int = 500
    CLONE_TIMEOUT_SECONDS: int = 600

    # LLM Configuration
    LLM_PROVIDER: Literal["ollama", "cloud", "hybrid"] = "hybrid"

    # Ollama (Primary)
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "qwen2.5-coder:7b"
    OLLAMA_FAST_MODEL: str = "llama3.2:1b"  # Lightweight model for quick tasks (title gen, etc.)
    OLLAMA_TIMEOUT: int = 120

    # Cloud API (Primary in hybrid mode)
    CLOUD_API_PROVIDER: str | None = None
    CLOUD_API_KEY: str | None = None
    CLOUD_API_BASE_URL: str | None = None
    CLOUD_MODEL: str | None = None
    CLOUD_TIMEOUT: int = 120

    # Gemini (Google AI Studio) via langchain-google-genai's native client — a
    # second cloud quota pool, used only when listed in LLM_ROUTE.
    GOOGLE_API_KEY: str | None = None
    GEMINI_MODEL: str = "gemini-3.5-flash-lite"

    # Ordered cloud provider chain ("groq", "gemini"); the first is the default,
    # the rest are tried in order when the one before it fails. Providers
    # without credentials are dropped. Used by LLM_PROVIDER=cloud and hybrid
    # (hybrid appends Ollama as the last resort).
    LLM_ROUTE: str = "groq"
    # Seconds a provider is skipped after a 413/429 rate-limit error
    LLM_COOLDOWN_SECONDS: int = 60

    # Embeddings
    # fastembed runs in-process on CPU (ONNX); ollama needs a running server.
    EMBEDDING_PROVIDER: Literal["fastembed", "ollama"] = "fastembed"
    FASTEMBED_MODEL: str = "nomic-ai/nomic-embed-text-v1.5"
    FASTEMBED_CACHE_DIR: Path = _PROJECT_ROOT / "data" / "models"
    # ONNX Runtime threads for fastembed; None uses every core. Lower it to
    # keep indexing from pinning the whole CPU (slower, cooler).
    FASTEMBED_THREADS: int | None = None
    OLLAMA_EMBED_MODEL: str = "nomic-embed-text"
    EMBEDDING_BATCH_SIZE: int = 64
    EMBEDDING_DIMENSIONS: int = 768  # nomic-embed-text dimensions

    # RAG Configuration
    MAX_CONTEXT_TOKENS: int = 32768
    MAX_SEARCH_RESULTS: int = 8
    CHUNK_MAX_TOKENS: int = 1000
    RETRIEVAL_CANDIDATES: int = 30
    # NOTE: fused search scores are min-max normalised, so 0.15 filters ~bottom 15% by
    # relative rank — not absolute relevance. Keep at 0 to use n_results as the
    # only hard cutoff, or raise to 0.05–0.10 to drop the weakest tail.
    MIN_RELEVANCE_SCORE: float = 0.0
    CHUNK_OVERLAP_LINES: int = 3

    # Agent
    # Max model↔tool round trips before the graph is forced to stop.
    AGENT_MAX_TOOL_HOPS: int = 6
    # Send the model older search results as headers only (state keeps them in
    # full); see compact_tool_results in services/agent_graph.py. Off until A/B'd.
    AGENT_COMPACT_TOOL_RESULTS: bool = False

    # Performance
    INDEXING_WORKERS: int = 4  # NOTE: indexing pipeline is currently sequential; reserved for future parallelism

    # API
    API_PREFIX: str = "/api"
    CORS_ORIGINS: list[str] = ["http://localhost:5173", "http://localhost:3000"]

    class Config:
        env_file = str(_ENV_FILE)
        env_file_encoding = "utf-8"
        case_sensitive = True
        extra = "ignore"


# Global settings instance
settings = Settings()

# Ensure directories exist
settings.GITTALK_REPOS_DIR.mkdir(parents=True, exist_ok=True)
settings.DATA_DIR.mkdir(parents=True, exist_ok=True)


def update_env_file(updates: dict[str, str | None]):
    """
    Update .env file with new values, preserving structure and comments.
    - str value  → set the key (uncomments if commented)
    - None       → comment out the key
    """
    env_path = _ENV_FILE

    lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
    remaining = dict(updates)
    new_lines: list[str] = []

    for line in lines:
        stripped = line.strip()
        # Normalise: strip leading '#' and whitespace to get the bare KEY=...
        check_line = stripped.lstrip("#").strip()
        matched_key: str | None = None
        for key in remaining:
            if check_line.startswith(f"{key}=") or check_line == key:
                matched_key = key
                break

        if matched_key is not None:
            value = remaining.pop(matched_key)
            if value is None:
                new_lines.append(f"# {matched_key}=")
            else:
                new_lines.append(f"{matched_key}={value}")
        else:
            new_lines.append(line)

    # Append keys that weren't already in the file
    if remaining:
        new_lines.append("")
        for key, value in remaining.items():
            if value is not None:
                new_lines.append(f"{key}={value}")
            else:
                new_lines.append(f"# {key}=")

    env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def reload_settings():
    """Reload settings from .env, updating the global instance in-place."""
    fresh = Settings()
    for field_name in Settings.model_fields:
        setattr(settings, field_name, getattr(fresh, field_name))
    settings.GITTALK_REPOS_DIR.mkdir(parents=True, exist_ok=True)
    settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
