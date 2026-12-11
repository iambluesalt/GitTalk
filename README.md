# GitTalk — Chat with any GitHub codebase

[![CI](https://github.com/iambluesalt/GitTalk/actions/workflows/ci.yml/badge.svg)](https://github.com/iambluesalt/GitTalk/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> Clone a repo, index it locally, and ask questions about the code in plain English.  
> Indexing and search run on your machine. Only your question and the code the agent retrieves are sent to the LLM, and with a local Ollama model nothing leaves your machine at all.

**Pipeline:** GitHub URL → preflight check → shallow clone → AST parsing → hybrid vector + FTS indexing → LangGraph tool-calling agent

---

## Features

- **No GPU, no Ollama needed** — embeddings run in-process on CPU via [fastembed](https://github.com/qdrant/fastembed) (ONNX Runtime), and chat uses cloud models. [Ollama](https://ollama.com) is optional
- **Cloud provider chain with failover** — `LLM_ROUTE` lists providers in order ([Gemini](https://ai.google.dev) and [Groq](https://groq.com)), e.g. `gemini,groq`. If one fails or hits a rate limit, the next takes over, and a rate-limited provider is skipped for a cooldown period
- **Agentic chat** — a [LangGraph](https://www.langchain.com/langgraph) tool-calling agent searches and reads the repo itself, hop by hop, instead of answering from one batch of pre-fetched chunks. Answers cite `file:line`
- **Hybrid search** — vector similarity (LanceDB) plus BM25 full-text search, fused by rank with LanceDB's `MRRReranker` (chosen with the eval harness), exposed to the agent as a `search_codebase` tool
- **Measured, not eyeballed** — an [evaluation harness](#evaluation) with 40 hand-labelled questions scores retrieval and the full agent, and drove the search and citation fixes
- **AST-aware chunking** — Tree-sitter parses Python, JavaScript, TypeScript, Go, Java, Rust, C, and C++ into semantic chunks (functions, classes, blocks)
- **Intent-aware routing** — a heuristic router sends small talk straight to the model, with no tools and no embedding calls
- **Streaming everywhere** — clone, indexing and chat all use Server-Sent Events (SSE) for real-time progress
- **Live status and tool feed** — while it works, chat shows what the assistant is doing (thinking, choosing where to look, searching, reading files, writing) with elapsed time
- **Interrupted replies are kept** — if the model fails or you close the tab mid-answer, the partial reply is saved and marked as interrupted, so the thread never ends on an unanswered question
- **Privacy option** — set `LLM_PROVIDER=ollama` (and optionally `EMBEDDING_PROVIDER=ollama`) to keep everything on your hardware

---

## Stack

| Layer | Technology |
|---|---|
| Frontend | React 19 · React Router v7 · Vite · Tailwind CSS v4 |
| Backend | FastAPI · Uvicorn · Pydantic v2 |
| Agent | LangGraph (`StateGraph`) · LangChain Core |
| Metadata | SQLite (via `metadata_db.py`) |
| Vectors | LanceDB + PyArrow |
| Parsing | Tree-sitter (8 language grammars) |
| Embeddings | `nomic-ai/nomic-embed-text-v1.5` (768-dim, 8192-token context) via `fastembed` (ONNX, CPU) — default; or `nomic-embed-text` via `langchain-ollama` |
| LLM (cloud) | Gemini (e.g. `gemini-3.5-flash-lite`) via `langchain-google-genai`'s native client · Groq (e.g. `openai/gpt-oss-120b`) via `langchain-groq` |
| LLM (local, optional) | Any Ollama model (default: `qwen2.5-coder:7b`) via `langchain-ollama` |
| LLM (fast tasks, optional) | `llama3.2:1b` via Ollama, for conversation titles in Hybrid/Local mode. In Cloud mode the title is the first 60 characters of the question |

---

## Prerequisites

- **Node.js** ≥ 18
- **Python** ≥ 3.11
- **An LLM API key** — a [Gemini](https://aistudio.google.com/apikey) key, a [Groq](https://console.groq.com/keys) key, or both (both have free tiers)
- **Ollama** (optional) — [ollama.com](https://ollama.com), only for local chat models or `EMBEDDING_PROVIDER=ollama`
- A GitHub personal access token is optional but recommended for private repos and to avoid rate limits

---

## Quick Start

### 1. Install frontend dependencies

```bash
npm install
```

### 2. Set up the Python backend

```bash
# From the project root
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

pip install -r app/requirements.txt
```

### 3. (Optional) Pull Ollama models

Skip this for the default cloud setup. The embedding model (~0.5 GB) downloads to `data/models/` on first use.

```bash
ollama serve                          # keep this running in a terminal

ollama pull qwen2.5-coder:7b          # main chat model
ollama pull nomic-embed-text          # embeddings
ollama pull llama3.2:1b               # fast model (title generation)
```

### 4. Configure

Create a `.env` at the project root, or set the keys and provider order on the **Settings** page in the UI. The minimum is `LLM_PROVIDER=cloud`, an `LLM_ROUTE` and a key for each provider in it. Embeddings need no configuration.

```env
# ── LLM ──────────────────────────────────────────────────────────────
LLM_PROVIDER=cloud               # cloud | hybrid (cloud, then Ollama) | ollama (code default: hybrid)
LLM_ROUTE=gemini,groq            # cloud providers in order; the rest are fallbacks

# Gemini
GOOGLE_API_KEY=your-gemini-key-here
GEMINI_MODEL=gemini-3.5-flash-lite

# Groq (the Settings page fills in the base URL when you save a key)
CLOUD_API_PROVIDER=Groq
CLOUD_API_KEY=your-groq-key-here
CLOUD_API_BASE_URL=https://api.groq.com/openai/v1
CLOUD_MODEL=openai/gpt-oss-120b

# ── Embeddings (defaults shown) ──────────────────────────────────────
EMBEDDING_PROVIDER=fastembed     # fastembed (in-process CPU) | ollama
FASTEMBED_MODEL=nomic-ai/nomic-embed-text-v1.5

# ── Ollama (only for LLM_PROVIDER=hybrid/ollama or EMBEDDING_PROVIDER=ollama) ──
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5-coder:7b
OLLAMA_FAST_MODEL=llama3.2:1b    # conversation titles
OLLAMA_EMBED_MODEL=nomic-embed-text

# ── GitHub ────────────────────────────────────────────────────────────
GITHUB_TOKEN=ghp_...             # optional; avoids rate limits

# ── Limits ───────────────────────────────────────────────────────────
MAX_REPO_SIZE_MB=500
MAX_CONTEXT_TOKENS=32768
MAX_SEARCH_RESULTS=8
CHUNK_MAX_TOKENS=1000
AGENT_MAX_TOOL_HOPS=6            # max model<->tool round trips per turn
```

### 5. Run

Open two terminals from the project root:

**Terminal 1 — Backend**
```bash
cd app/backend
python main.py
# → http://localhost:8000
```

**Terminal 2 — Frontend**
```bash
npm run dev
# → http://localhost:5173
```

**Or, in VS Code:** run the **`Run All (Backend + Frontend)`** task (`Ctrl+Shift+P` → `Tasks: Run Task` → `Run All (Backend + Frontend)`, or `Ctrl+Shift+B`) to start both servers at once in separate terminal panels. Individual `Backend: Run` / `Frontend: Run` tasks are also available if you only need one. Defined in `.vscode/tasks.json`; the backend task assumes the venv lives at `app/venv` (per the setup steps above).

Open [http://localhost:5173](http://localhost:5173) and paste any public GitHub URL to get started.

---

## How It Works

```
                          User question
                               │
  ═════════════════════════════╪══════ one LangGraph StateGraph per turn ══
                               │
                      ┌────────▼────────┐
                      │      route      │  heuristic intent classifier (no
                      │                 │  LLM call) + prompt: system prompt,
                      │                 │  repo map, history, budgeted by intent
                      └───┬─────────┬───┘
               general    │         │    code / follow_up
            ┌─────────────▼──┐  ┌───▼─────────────┐   tool calls   ┌──────────────────┐
            │      chat      │  │      agent      │ ─────────────▶ │      tools       │
            │  model only,   │  │  chat model with│                │  search_codebase │
            │  no tools      │  │  tools bound    │ ◀───────────── │  read_file       │
            └───────┬────────┘  └───┬─────────────┘  tool results  │  list_files      │
                    │               │                              └────────┬─────────┘
                    │               │ answers without a tool call           │ AGENT_MAX_TOOL_HOPS
                    │               │                                       │ reached
                    │               │                              ┌────────▼─────────┐
                    │               │                              │      answer      │
                    │               │                              │  forced final    │
                    │               │                              │  answer, no tools│
                    │               │                              └────────┬─────────┘
  ══════════════════╪═══════════════╪═══════════════════════════════════════╪══════════
                    └───────────────┴───────────────┬───────────────────────┘
                                                    │
                                   tokens, tool activity and cited sources
                                   streamed over SSE to the browser; the reply
                                   is saved (partial replies marked interrupted)

  Every model call goes through the LLM_ROUTE chain, e.g. Gemini → Groq: a provider
  that fails before streaming hands the call to the next, and one that hits a rate
  limit is skipped for LLM_COOLDOWN_SECONDS.
```

The graph lives in `services/agent_graph.py`. `route` classifies the question and builds the prompt. Small talk goes to `chat`, which answers with no tools. Everything else enters the `agent` ⇄ `tools` loop (`ToolNode`), which runs until the model answers without asking for a tool. After `AGENT_MAX_TOOL_HOPS` rounds of tool calls, `answer` makes the model answer from what it has gathered, instead of ending on LangGraph's recursion-limit error. For a new conversation, the title is set just before the final `done` event.

### Intent classification tiers

The router classifies every query in pure Python — no LLM, no network call:

1. **Length guard** (≤ 3 words, no code keywords) → `general` or `follow_up` if a conversational pattern matches, otherwise `code`, so "explain auth flow" still searches
2. **General patterns** (greetings, thanks, acknowledgements) → `general`, which skips the tools
3. **Code keyword fast-path** (function, class, error, api, …) → `code`
4. **Follow-up patterns** (explain that, tell me more, …) → `follow_up`
5. **Default** → `code` (safe; always lets the agent search)

This keeps conversational messages out of the tool loop, so they cost one model call and no searches.

---

## Project Structure

```
.
├── app/
│   ├── backend/
│   │   ├── config.py              # Pydantic settings — all env vars documented here
│   │   ├── main.py                # FastAPI app entry point
│   │   ├── models.py              # Pydantic request / response models
│   │   ├── logger.py              # Structured logger
│   │   ├── routes/
│   │   │   ├── clone.py           # POST /api/clone  (SSE)
│   │   │   ├── index.py           # POST /api/index  (SSE)
│   │   │   ├── chat.py            # POST /api/chat   (SSE) + conversation CRUD
│   │   │   ├── projects.py        # Project CRUD + index stats + file list
│   │   │   └── system.py          # /api/health, /api/config, /api/models, /api/preflight
│   │   ├── services/
│   │   │   ├── clone_service.py   # git clone + Windows-safe cleanup
│   │   │   ├── analyzer_service.py# Repo language/stats analysis
│   │   │   ├── treesitter_service.py  # AST parsing (8 grammars)
│   │   │   ├── chunker_service.py # Semantic chunking with overlap
│   │   │   ├── embedding_service.py   # fastembed (ONNX/CPU) or Ollama embeddings, task-prefixed + batched
│   │   │   ├── indexing_service.py    # Full indexing pipeline
│   │   │   ├── repomap_service.py # Repo structure map for LLM context
│   │   │   ├── search_service.py  # Hybrid vector + FTS, rank-fused (used by search_codebase tool)
│   │   │   ├── agent_tools.py     # search_codebase / read_file / list_files tools
│   │   │   ├── agent_graph.py     # LangGraph StateGraph — the agent<->tools loop
│   │   │   ├── router_service.py  # Intent classification (heuristic)
│   │   │   └── llm_service.py     # LangChain chat models (Gemini, Groq, Ollama), LLM_ROUTE failover + title gen
│   │   ├── storage/
│   │   │   ├── metadata_db.py     # SQLite: projects, conversations, messages
│   │   │   └── vector_db.py       # LanceDB: chunk vectors + FTS index
│   │   ├── evals/
│   │   │   ├── run_eval.py        # Eval harness CLI: retrieval / replay / agent levels
│   │   │   ├── metrics.py         # Span overlap, Hit@k/MRR, citation parsing + grounding
│   │   │   ├── dataset.py         # Gold-label loader (ast-resolved symbols)
│   │   │   ├── datasets/          # Gold questions per repo (itsdangerous, micrograd)
│   │   │   └── results/           # <repo>_<level>_latest.{txt,json}
│   │   ├── utils/
│   │   │   ├── exclusions.py      # File exclusion rules + .gitignore parsing
│   │   │   └── validators.py      # Input validation helpers
│   │   └── tests/
│   │       ├── benchmark_router.py    # 3-way router benchmark (regex vs heuristic vs LLM)
│   │       ├── test_agent_tools.py
│   │       ├── test_agent_graph.py
│   │       ├── test_search.py
│   │       ├── test_router.py
│   │       ├── test_api.py
│   │       └── ...
│   ├── requirements.txt           # Python runtime dependencies
│   ├── components/                # Shared React components (ChatMessage, ErrorCard, …)
│   ├── lib/
│   │   ├── api.ts                 # Typed API client + SSE parser
│   │   ├── types.ts               # Shared TypeScript types
│   │   └── utils.ts
│   └── routes/                    # Page components (file-based routing)
│       ├── home.tsx
│       ├── projects.tsx
│       ├── project-detail.tsx
│       ├── clone.tsx
│       ├── chat.tsx
│       ├── settings.tsx
│       └── guide.tsx
├── data/
│   ├── metadata.db                # SQLite database (auto-created)
│   └── lancedb/                   # Vector store (auto-created)
├── cloned_repos/                  # Cloned repositories (auto-created)
├── requirements-dev.txt           # Dev / test dependencies
└── package.json
```

---

## API Reference

### Projects

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/projects` | List all projects with index stats |
| `GET` | `/api/projects/:id` | Get project metadata |
| `DELETE` | `/api/projects/:id` | Delete a project and all its data |
| `DELETE` | `/api/projects` | Delete all projects |
| `GET` | `/api/projects/:id/index-stats` | Indexed file / chunk / function counts |
| `GET` | `/api/projects/:id/files` | List all indexed files |

### Clone & Index

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/preflight?url=...` | Fetch repo metadata before cloning (size, language, stars) |
| `POST` | `/api/clone` | Clone a GitHub repo — streams SSE progress events |
| `POST` | `/api/index` | Index a cloned project — streams SSE progress events |

### Chat

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/chat` | Send a message — streams `intent → tool_call… → sources → token… → done` SSE events |
| `GET` | `/api/conversations/:project_id` | List conversations for a project |
| `GET` | `/api/conversations/:project_id/:id` | Get a conversation with all messages |
| `DELETE` | `/api/conversations/:project_id/:id` | Delete a conversation |

### System

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/health` | Service health — databases, embedding backend, cloud API status; Ollama is `null` (n/a) unless the provider mode uses it |
| `GET` | `/api/models` | Chat models for the header picker: the cloud route, plus the Ollama model in Hybrid/Local mode |
| `GET` | `/api/config` | Read current configuration |
| `PUT` | `/api/config` | Update configuration (persists to `.env`) |

#### Chat SSE event types

```
event: intent    data: { intent: "code" | "follow_up" | "general" }
event: tool_call data: { seq, tool, label?, status: "start" | "end" }
event: sources   data: { sources: [...], search_results_count, token_count }
event: token     data: { token: "..." }
event: done      data: { conversation_id, response_time_ms, conversation_title? }
event: error     data: { message: "..." }
```

`intent` is sent as soon as the graph's `route` node finishes, so the client can show the right status right away (small talk never searches, so it shouldn't say "searching").

If the model fails or the client disconnects mid-answer, whatever was streamed is saved as the assistant's reply, ending with an "interrupted" note.

`tool_call` fires live as the agent's tools (`search_codebase`, `read_file`, `list_files`) start and finish, so the client can render a per-call activity trail instead of a single static "searching" indicator. `seq` identifies the call; `label` (a human-readable description, e.g. `Searching codebase for "..."`) is only sent on `start` — the client keeps it and just updates `status` when the matching `end` arrives.

`sources` is emitted cumulatively: once before the first token (empty if the agent hasn't searched yet), and again whenever a later tool hop turns up code the client hasn't seen. Each event carries the full deduplicated list, so the client just replaces what it's holding.

---

## Running Tests

CI (`.github/workflows/ci.yml`) runs the backend unit tests and the frontend typecheck on every push to `main` and every pull request. It uses no API keys, so it never spends LLM quota.

```bash
cd app/backend

# Unit + integration tests
pip install -r ../../requirements-dev.txt
pytest tests/ -v

# Router benchmark (compares regex vs heuristic vs llama3.2:1b)
python tests/benchmark_router.py
# Results saved to tests/results/router_benchmark_latest.{txt,json}

# Latency benchmark (needs the backend running and a cloned project)
python tests/benchmark_latency.py --project-id <id>
# Results saved to tests/results/latency_benchmark_latest.{txt,json}

# Eval harness (needs the eval repos cloned and indexed; see "Evaluation")
python -m evals.run_eval                          # retrieval: local, free
python -m evals.run_eval --mode agent             # full agent: uses LLM quota (~2 calls/question)
python -m evals.run_eval --mode replay            # retrievers on the agent's own queries
# Results saved to evals/results/<repo>_<level>_latest.{txt,json}
```

---

## Configuration Reference

All settings live in `config.py` and can be overridden via `.env` at the project root.

| Variable | Default | Description |
|---|---|---|
| `EMBEDDING_PROVIDER` | `fastembed` | `fastembed` (in-process ONNX on CPU) · `ollama` |
| `FASTEMBED_MODEL` | `nomic-ai/nomic-embed-text-v1.5` | fastembed model (768-dim; keep `EMBEDDING_DIMENSIONS` in sync) |
| `FASTEMBED_CACHE_DIR` | `data/models` | Where fastembed stores downloaded model files |
| `EMBEDDING_DIMENSIONS` | `768` | Vector size; must match the embedding model |
| `LLM_PROVIDER` | `hybrid` | `ollama` · `cloud` · `hybrid` (cloud-first, Ollama fallback). Use `cloud` when Ollama isn't installed |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama API base URL |
| `OLLAMA_MODEL` | `qwen2.5-coder:7b` | Main chat model |
| `OLLAMA_FAST_MODEL` | `llama3.2:1b` | Lightweight model for quick tasks (title generation) |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Embedding model when `EMBEDDING_PROVIDER=ollama` |
| `OLLAMA_TIMEOUT` | `120` | Ollama request timeout (seconds) |
| `CLOUD_API_PROVIDER` | — | Display label for the cloud provider (e.g. `Groq`) |
| `CLOUD_API_KEY` | — | Groq API key |
| `CLOUD_API_BASE_URL` | — | Groq's OpenAI-compatible base URL |
| `CLOUD_MODEL` | — | Groq model name |
| `LLM_ROUTE` | `groq` | Ordered cloud provider chain (`groq`, `gemini`). The first is the default, the rest are fallbacks. Providers without keys are skipped |
| `LLM_COOLDOWN_SECONDS` | `60` | How long a provider is skipped after a 413/429 rate limit |
| `GOOGLE_API_KEY` | — | Gemini (AI Studio) key, used only if `gemini` is in `LLM_ROUTE` |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model, called through `langchain-google-genai`'s native client, which round-trips the `thought_signature` Gemini 3 needs for multi-hop tool calls |
| `GITHUB_TOKEN` | — | Personal access token (avoids rate limits) |
| `MAX_REPO_SIZE_MB` | `500` | Reject repos larger than this before cloning |
| `MAX_CONTEXT_TOKENS` | `32768` | Total token budget per LLM request |
| `MAX_SEARCH_RESULTS` | `8` | Max code chunks returned by hybrid search |
| `RETRIEVAL_CANDIDATES` | `30` | Candidates fetched from each of vector and FTS search before fusion |
| `CHUNK_MAX_TOKENS` | `1000` | Max tokens per code chunk |
| `CHUNK_OVERLAP_LINES` | `3` | Line overlap between adjacent chunks |
| `EMBEDDING_BATCH_SIZE` | `64` | Chunks per embedding call (fastembed further splits into ONNX batches of 4) |
| `MIN_RELEVANCE_SCORE` | `0.0` | Drop chunks below this fused score (min-max normalised) (0 = keep all) |
| `AGENT_MAX_TOOL_HOPS` | `6` | Max model↔tool round trips before the agent is forced to answer |
| `AGENT_COMPACT_TOOL_RESULTS` | `false` | Send the model search results older than the last 2 tool rounds as headers only, to cut prompt size per hop (graph state keeps them in full) |

---

## Performance

Measured with `tests/benchmark_latency.py` (raw output in `app/backend/tests/results/latency_benchmark_latest.{txt,json}`).

**Setup:** `pallets/itsdangerous` (46 files indexed, 69 chunks on full index) · i7-12700F (20 logical cores), 15.9 GB RAM, Windows 11, Python 3.12 · embeddings `nomic-ai/nomic-embed-text-v1.5` via fastembed, CPU only, capped at **4 ONNX threads**, process at below-normal priority · LLM Groq `openai/gpt-oss-120b`, free tier.

| Indexing (wall clock via `/api/index`) | Time | vs full |
|---|---|---|
| Full index (46 files, 69 chunks) | 149.82 s | — |
| Re-index after modifying 5 files (9 chunks) | 14.30 s | 90.5% faster |
| Re-index with zero changes | 2.21 s | 98.5% faster |

| In-process latency (n=20, warm-up excluded) | p50 | p95 | max |
|---|---|---|---|
| Query embedding | 20.8 ms | 23.6 ms | 26.0 ms |
| `hybrid_search` (embed + vector + BM25 + RRF) | 37.0 ms | 49.5 ms | 205.0 ms |

From the latest run (2026-10-04 15:57). The previous run measured 19.5 / 21.6 / 22.5 ms for embedding and 36.1 / 41.4 / 58.4 ms for search. The first call loads the model and took 7–10 s; it's excluded from the table.

**Chat:** not reported as a latency figure, because free-tier quotas dominate it.

- **Groq only:** 4 of 10 agent turns failed with `413 rate_limit_exceeded`, because a single turn asks for 8.3k–10.9k tokens against an 8,000 tokens/minute cap. 1 more failed with a malformed tool call. The 5 that succeeded took 38.9–107.7 s to first token, mostly waiting on rate limits.
- **`LLM_ROUTE=groq,gemini`:** failover worked, with Groq returning 413 and Gemini taking over in about 2.5–5 s. Every turn still failed. `gemini-3.5-flash-lite` rejects multi-hop tool calls without a `thought_signature` (not carried by the OpenAI-compatible client), and its free tier allows only 15 requests/minute.

**Since fixed (2026-12-10):** Gemini now goes through `langchain-google-genai` instead of the OpenAI-compatible endpoint, and the agent forces a final answer when it runs out of tool hops instead of failing with a recursion error. With `LLM_ROUTE=gemini,groq`, a spot check of 4 code questions (one a follow-up) answered all 4, in 8–32 s per turn.

On Groq alone, a paid tier is still needed: one agent request can exceed the free tier's 8,000 tokens/minute by itself.

Full-index time is bound by CPU embedding throughput. With every core in use, a spot check on this machine embedded about 2–3 chunks/s of roughly 600 tokens each.

---

## Evaluation

`app/backend/evals/` scores GitTalk against hand-labelled answers, so a change to chunking, search or the agent is measured instead of eyeballed.

**Gold set.** 40 questions: 22 on `pallets/itsdangerous`, 18 on `karpathy/micrograd`. Each question is labelled with the code that answers it. Labels are symbol paths such as `Signer.derive_key`, resolved to line ranges with Python's `ast` at load time, so they survive upstream line shifts (`@overload` stubs are skipped). A question is tagged by type (lookup / explain / cross-file) and by whether it names the identifier, so results can be sliced.

**Levels.** A hit means the same file with overlapping lines.

| Level | Runs | Cost | Metrics |
|---|---|---|---|
| `retrieval` | each question, as written, through search | local | Hit@1/3/5, MRR, File-Hit@5 for hybrid, vector-only and FTS-only |
| `replay` | the search queries the agent itself issued in the last agent run, through each retriever | local | the same, plus "a search for this question found gold" |
| `agent` | the full LangGraph agent on `gemini-3.5-flash-lite`, held under the free tier's 15 req/min with LangChain's `InMemoryRateLimiter` | ~2 LLM calls per question | answer cites gold · tools surfaced gold · citations valid (the file and lines exist) · citations grounded (a tool showed every cited non-blank line) · hops, latency, tokens |

Each run writes `evals/results/<repo>_<level>_latest.{txt,json}` and prints deltas against the previous full run.

### What it found (2026-12-10)

**1. Hybrid search looked worse than vector-only, but only on the wrong queries.** Scored on the questions as users write them, vector-only beat hybrid (itsdangerous Hit@1 68% vs 41%). The agent never searches with the user's words, though. It writes identifier-style queries (`derive_key`, `__add__`, `class Neuron`), and replaying those tells the opposite story:

| Questions where a search found gold (top 5) | hybrid | vector-only | FTS-only |
|---|---|---|---|
| itsdangerous (22) | **100%** | 95.5% | 90.9% |
| micrograd (18) | **100%** | 61.1% | **100%** |

Hybrid stays. Re-weighting the fusion toward vectors, which wins on plain-English questions, cost about 20 points of micrograd Hit@1 on the agent's queries.

**2. Fusion: RRF(K=60) → equal-weight `MRRReranker`.** Both ship with LanceDB. MRR drops RRF's K=60 smoothing, so a first place in either ranking counts for more. Hit@5, the depth the agent sees, rose or held on all four query sets (+4.5, 0, +5.3, 0 points). MRR rose on three. Hit@3 fell on two. That's a modest gain on a small sample; one question is 4.5 points on itsdangerous.

**3. A bug that switched off line numbers.** Search results are numbered so the model can cite lines without counting them. When results from one file sat within 3 lines of each other, `dedup_overlapping` merged them and dropped the lines in between. The merged text then no longer matched its span, and numbering was skipped. That hit 18% of result blocks on itsdangerous and 23% on micrograd. On micrograd, where classes are one blank line apart, citations drifted 5 lines (`nn.py:16-17` for code on lines 21–22). Chunks now merge only when they overlap or touch, and overlapping continuations drop their breadcrumb line instead of duplicating a line. 0% of blocks are unnumbered now.

**Agent results, before → after fixes 2 and 3:**

| | itsdangerous | micrograd |
|---|---|---|
| Answer cites gold | 22/22 → 22/22 | 15/17 → 17/18 |
| Tools surfaced gold | 100% → 100% | 100% → 100% |
| Citations grounded | 99.2% → 100% | 100% → 100% |
| Mean tool hops | 1.9 → 2.0 | 1.4 → 1.3 |

The micrograd miss left after the fixes is a correct answer that cited `Neuron.__init__` by name instead of by line. The before-fixes micrograd run also lost one question to a transient Gemini 503; the harness now retries 429s and 503s. The "after" grounding figures use the current metric, which ignores blank lines between adjacent chunks. Under the old metric, one citation in each repo was flagged just for spanning such a gap.

**A/B: compacting older tool results (`AGENT_COMPACT_TOOL_RESULTS`, off by default).** Each hop re-sends every earlier tool result. With the flag on, the model sees search results older than the last 2 tool rounds as their `path:lines` headers only. It only acts from a turn's third tool round on, so the effect shows on multi-hop questions. These are the 5 itsdangerous questions that took 3+ hops in both runs (`--tag compact` against `_latest`):

| | flag off | flag on |
|---|---|---|
| Tokens per model call (mean across the 5) | — | −23% (−5% to −32%) |
| Total tokens, all 5 | 176k | 153k (−13%), despite 24 hops vs 20 |
| Answers citing gold | 5/5 | 4/5 |

The miss, `salt-none`, is a 6-hop cross-file question. With the flag on, the agent spent its last hops re-reading code whose search results had been elided, hit the hop budget and answered with what it "would have checked next". That's a plausible cost of compaction, but it's one question. The flag stays off until repeated runs of the multi-hop questions show it doesn't lose answers. micrograd never went past 2 hops, so compaction never ran there. Its +1 question in that run is run-to-run noise: a useful reminder of how far a single run moves.

**Caveats.** 40 questions is a small set, and agent runs aren't deterministic: rerunning can move a repo by a question. "Cites gold" checks that an answer points at the right code, not that what it says is right. In the flag-off run, `salt-none` cited the gold lines yet concluded the wrong salt; an LLM-as-judge correctness score would be the next metric to add. All gold points at `.py` code, so retrieving docs or READMEs is never rewarded. The weight choice in fix 2 was made on this same set (only weights tried, no other tuning).

---

## Notes

- **Windows support** — the project is developed and tested on Windows. `safe_rmtree()` handles read-only files in cloned repos. Backend output encoding is UTF-8.
- **First index** — large repositories (>100 MB) can take several minutes to index. Progress is streamed to the UI in real time.
- **Re-indexing is incremental** — every file is SHA-256 hashed; re-indexing only re-chunks and re-embeds new or changed files and drops chunks for deleted ones (`force_reindex` rebuilds everything). Picking up upstream commits still means re-cloning — there's no `git pull` step yet.
- **Ollama is optional** — in Cloud mode nothing calls or probes it. Conversation titles use `llama3.2:1b` only in Hybrid/Local mode; otherwise they're the first 60 characters of the question.
- **Two cloud providers are supported** — Gemini through `langchain-google-genai` and Groq through `langchain-groq`. Neither is a generic OpenAI-compatible client. Groq's endpoint happens to be OpenAI-compatible, so `CLOUD_API_BASE_URL` takes a full endpoint URL.
- **Free tiers limit chat throughput** — a code question takes 2–7 model calls, so asking quickly can hit Gemini's per-minute request limit. Groq's free tier (8,000 tokens/minute) is usually too small to take over a multi-hop question, because each hop re-sends the earlier tool results.

---

## License

[MIT](LICENSE)
