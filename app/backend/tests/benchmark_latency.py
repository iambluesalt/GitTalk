"""
Latency Benchmark: indexing, hybrid search, query embedding, and agent chat.

Measures, against one already-cloned project:
  - Full index (force_reindex) vs incremental re-index after modifying
    MODIFY_FILES files vs re-index with zero changes, plus % speedup
  - Query-embedding latency alone (EmbeddingService.embed_single)
  - hybrid_search latency (embedding + LanceDB vector + FTS + RRF)
  - Chat via the configured LLM: time-to-first-token and total response time

Indexing and chat go through the running backend's HTTP API (the real path);
embedding and search run in-process against the same LanceDB data. The first
call of each in-process measurement is a warm-up and is excluded.

Percentiles use linear interpolation (numpy default); with ~10-20 samples p95
sits close to the max, so read it as "near-worst case", not a tail estimate.

Saves results to:
  tests/results/latency_benchmark_latest.txt   (plain text, no ANSI)
  tests/results/latency_benchmark_latest.json  (structured data for analysis)

Run from the backend directory with the backend running on API_URL:
    python tests/benchmark_latency.py --project-id <id>
"""

import argparse
import asyncio
import ctypes
import json
import os
import platform
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx
import numpy as np

# Force UTF-8 so box-drawing characters render on Windows terminals
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

API_URL       = "http://127.0.0.1:8000"
RESULTS_DIR   = Path(__file__).parent / "results"
MODIFY_FILES  = 5
CHAT_TIMEOUT  = 180.0
INDEX_TIMEOUT = 3600.0

# Fixed code questions per benchmark repo (keyed by project name), specific
# enough that the top hits are checkable by hand. The first CHAT_COUNT of each
# set double as chat questions.
CHAT_COUNT = 10
QUESTION_SETS: dict[str, list[str]] = {}

QUESTION_SETS["itsdangerous"] = [
    "How does the Signer class sign a value?",
    "How is a signature verified and what happens when it doesn't match?",
    "Where is the HMAC algorithm implemented?",
    "How does key derivation work in the signer?",
    "What does TimestampSigner add on top of Signer?",
    "How are expired signatures detected?",
    "How does the Serializer turn objects into signed strings?",
    "How does URLSafeSerializer encode its payload?",
    "Where is base64 encoding and decoding done?",
    "How is the payload compressed in URL-safe serializers?",
    "What exceptions can be raised when loading bad data?",
    "How does BadTimeSignature differ from SignatureExpired?",
    "How are multiple secret keys supported for key rotation?",
    "What is the default digest method?",
    "How does the separator character get validated?",
    "How does loads_unsafe work?",
    "Where are timestamps converted to and from integers?",
    "How does the serializer choose its JSON module?",
    "How is the salt used when deriving keys?",
    "What does the NoneAlgorithm do?",
]

QUESTION_SETS["rich"] = [
    "How does the Console class render output to the terminal?",
    "Where is markup like [bold red] parsed?",
    "How are tables laid out and column widths calculated?",
    "How does the progress bar track and render tasks?",
    "Where is syntax highlighting implemented?",
    "How does rich detect terminal color support?",
    "How are tracebacks pretty-printed?",
    "What does the Live display do and how does it refresh?",
    "How is text wrapped to fit the console width?",
    "Where are box styles for panels and tables defined?",
    "How does the logging handler format log records?",
    "How does pretty printing of Python objects work?",
    "How are Segment objects used in rendering?",
    "How does Style combine and parse styles?",
    "How is Markdown rendered to the console?",
    "Where is the color palette and ANSI color conversion?",
    "How does the Tree renderable draw guide lines?",
    "How does console export to HTML or SVG work?",
    "How are emoji codes replaced in text?",
    "How does measure / Measurement compute renderable widths?",
]


# ============================================================================
# Helpers
# ============================================================================

def pct(samples: list[float]) -> dict:
    """p50/p95/max/mean in milliseconds."""
    a = np.asarray(samples, dtype=float)
    return {
        "n": int(a.size),
        "p50_ms": round(float(np.percentile(a, 50)), 1),
        "p95_ms": round(float(np.percentile(a, 95)), 1),
        "max_ms": round(float(a.max()), 1),
        "mean_ms": round(float(a.mean()), 1),
    }


def system_info() -> dict:
    cpu = platform.processor()
    if sys.platform == "win32":
        try:
            cpu = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_Processor).Name"],
                capture_output=True, text=True, timeout=20,
            ).stdout.strip() or cpu
        except Exception:
            pass

    ram_gb = None
    if sys.platform == "win32":
        class _MemStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        stat = _MemStatus()
        stat.dwLength = ctypes.sizeof(stat)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        ram_gb = round(stat.ullTotalPhys / 1024**3, 1)

    return {
        "cpu": cpu,
        "logical_cores": os.cpu_count(),
        "ram_gb": ram_gb,
        "os": platform.platform(),
        "python": platform.python_version(),
    }


def dir_size_mb(path: Path) -> float:
    total = sum(
        f.stat().st_size for f in path.rglob("*")
        if f.is_file() and ".git" not in f.relative_to(path).parts
    )
    return round(total / 1024**2, 2)


def github_size_mb(github_url: str) -> float | None:
    m = re.search(r"github\.com/([^/]+)/([^/]+?)(?:\.git)?/?$", github_url)
    if not m:
        return None
    try:
        r = httpx.get(f"https://api.github.com/repos/{m[1]}/{m[2]}", timeout=15)
        return round(r.json()["size"] / 1024, 1)
    except Exception:
        return None


def parse_sse(lines):
    """Yield (event, data) pairs from an SSE line iterator."""
    event = None
    for line in lines:
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:") and event:
            yield event, json.loads(line[5:].strip())
            event = None


# ============================================================================
# Indexing
# ============================================================================

def run_index(client: httpx.Client, project_id: str, force: bool) -> dict:
    t0 = time.perf_counter()
    complete = None
    with client.stream(
        "POST", f"{API_URL}/api/index",
        json={"project_id": project_id, "force_reindex": force},
        timeout=INDEX_TIMEOUT,
    ) as resp:
        resp.raise_for_status()
        for event, data in parse_sse(resp.iter_lines()):
            if event == "error":
                raise RuntimeError(f"Indexing failed: {data}")
            if event == "indexing_complete":
                complete = data
    wall = time.perf_counter() - t0
    if complete is None:
        raise RuntimeError("Indexing stream ended without indexing_complete")
    return {
        "wall_s": round(wall, 2),
        "files_indexed": complete.get("files_indexed"),
        "chunks_created": complete.get("chunks_created"),
    }


def pick_files_to_modify(clone_path: Path, n: int) -> list[Path]:
    """Deterministically pick n mid-sized Python source files."""
    candidates = sorted(
        p for p in clone_path.rglob("*.py")
        if ".git" not in p.parts and "test" not in p.name
        and 2_000 < p.stat().st_size < 20_000
    )
    step = max(1, len(candidates) // n)
    return candidates[::step][:n]


def bench_indexing(client: httpx.Client, project_id: str, clone_path: Path) -> dict:
    print("  full index (force_reindex=true) ...", flush=True)
    full = run_index(client, project_id, force=True)
    print(f"    {full}")

    targets = pick_files_to_modify(clone_path, MODIFY_FILES)
    originals = {p: p.read_bytes() for p in targets}
    try:
        for p in targets:
            p.write_bytes(originals[p] + b"\n# benchmark_latency: modified\n")
        print(f"  incremental re-index after modifying {len(targets)} files ...", flush=True)
        incremental = run_index(client, project_id, force=False)
        print(f"    {incremental}")

        print("  re-index with zero changes ...", flush=True)
        no_change = run_index(client, project_id, force=False)
        print(f"    {no_change}")
    finally:
        for p, data in originals.items():
            p.write_bytes(data)

    # Bring the index back in line with the restored files (not timed)
    run_index(client, project_id, force=False)

    def speedup(t: float) -> float:
        return round((1 - t / full["wall_s"]) * 100, 1)

    return {
        "full": full,
        "incremental": {**incremental, "files_modified": [str(p.relative_to(clone_path)) for p in targets]},
        "no_change": no_change,
        "incremental_speedup_pct": speedup(incremental["wall_s"]),
        "no_change_speedup_pct": speedup(no_change["wall_s"]),
    }


# ============================================================================
# Embedding + search (in-process)
# ============================================================================

async def bench_search(project_id: str, questions: list[str]) -> dict:
    from services.embedding_service import embedding_service
    from services.search_service import search_service

    # Warm-up: model load + first inference, excluded from stats
    t0 = time.perf_counter()
    await embedding_service.embed_single("warm-up")
    warmup_embed_ms = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    await search_service.hybrid_search(project_id, "warm-up query")
    warmup_search_ms = (time.perf_counter() - t0) * 1000

    embed_ms, search_ms, hits = [], [], []
    for q in questions:
        t0 = time.perf_counter()
        await embedding_service.embed_single(q)
        embed_ms.append((time.perf_counter() - t0) * 1000)

    for q in questions:
        t0 = time.perf_counter()
        results = await search_service.hybrid_search(project_id, q)
        search_ms.append((time.perf_counter() - t0) * 1000)
        hits.append({"q": q, "top": results[0].file_path if results else None, "n": len(results)})

    return {
        "embedding": {**pct(embed_ms), "warmup_ms": round(warmup_embed_ms, 1),
                      "provider": embedding_service.provider, "model": embedding_service.model},
        "hybrid_search": {**pct(search_ms), "warmup_ms": round(warmup_search_ms, 1)},
        "top_hits": hits,
    }


# ============================================================================
# Chat (HTTP, streaming)
# ============================================================================

def bench_chat(client: httpx.Client, project_id: str, questions: list[str]) -> dict:
    ttft_ms, total_ms, runs = [], [], []
    for q in questions:
        t0 = time.perf_counter()
        first = None
        tokens = 0
        tool_calls = 0
        error = None
        try:
            with client.stream(
                "POST", f"{API_URL}/api/chat",
                json={"project_id": project_id, "message": q},
                timeout=CHAT_TIMEOUT,
            ) as resp:
                resp.raise_for_status()
                for event, data in parse_sse(resp.iter_lines()):
                    if event == "token":
                        tokens += 1
                        if first is None:
                            first = time.perf_counter()
                    elif event == "tool_call" and data.get("status") == "start":
                        tool_calls += 1
                    elif event == "error":
                        error = data.get("message")
                    elif event == "done":
                        break
        except Exception as e:
            error = str(e)
        total = (time.perf_counter() - t0) * 1000
        run = {"q": q, "total_ms": round(total, 1), "tokens": tokens,
               "tool_calls": tool_calls, "error": error}
        if first is not None and error is None:
            run["ttft_ms"] = round((first - t0) * 1000, 1)
            ttft_ms.append(run["ttft_ms"])
            total_ms.append(total)
        runs.append(run)
        print(f"    {run.get('ttft_ms', '-'):>8} ms TTFT  {total:8.0f} ms total  "
              f"tools={tool_calls}  {'ERR ' + error if error else ''}", flush=True)

    return {
        "ttft": pct(ttft_ms) if ttft_ms else None,
        "total": pct(total_ms) if total_ms else None,
        "succeeded": len(ttft_ms),
        "attempted": len(questions),
        "runs": runs,
    }


# ============================================================================
# Report
# ============================================================================

def render(r: dict) -> str:
    L = []
    w = L.append
    rep, sysi, idx = r["repo"], r["system"], r.get("indexing")
    w("═" * 72)
    w(f" GitTalk latency benchmark   {r['timestamp']}")
    w("═" * 72)
    w(f" Repo     {rep['name']}  ({rep['github_url']})")
    w(f"          GitHub size {rep['github_size_mb']} MB · checkout (no .git) {rep['checkout_size_mb']} MB")
    w(f"          files indexed {rep['files_indexed']} · chunks {rep['chunks']}")
    w(f" System   {sysi['cpu']} · {sysi['logical_cores']} logical cores · {sysi['ram_gb']} GB RAM")
    w(f"          {sysi['os']} · Python {sysi['python']}")
    w(f" Stack    embeddings {r['config']['embedding']} (ONNX threads: {r['config']['fastembed_threads'] or 'all'}) · LLM {r['config']['llm']}")
    w("─" * 72)
    if idx:
        carried = f"  [measured {idx['carried_over_from']}]" if idx.get("carried_over_from") else ""
        w(f" Indexing (wall clock, via /api/index){carried}")
        w(f"   full index           {idx['full']['wall_s']:>8.2f} s   "
          f"{idx['full']['files_indexed']} files, {idx['full']['chunks_created']} chunks")
        w(f"   {MODIFY_FILES} files modified      {idx['incremental']['wall_s']:>8.2f} s   "
          f"{idx['incremental']['files_indexed']} files, {idx['incremental']['chunks_created']} chunks"
          f"   ({idx['incremental_speedup_pct']}% faster)")
        w(f"   zero changes         {idx['no_change']['wall_s']:>8.2f} s   "
          f"({idx['no_change_speedup_pct']}% faster)")
        w("─" * 72)
    s = r["search"]
    w(f" In-process latency (ms, n={s['hybrid_search']['n']}, warm-up excluded)      p50       p95       max")
    for label, d in (("query embedding", s["embedding"]), ("hybrid_search", s["hybrid_search"])):
        w(f"   {label:<20}{'':>26}{d['p50_ms']:>10}{d['p95_ms']:>10}{d['max_ms']:>10}")
    w(f"   (warm-up: embed {s['embedding']['warmup_ms']} ms, search {s['hybrid_search']['warmup_ms']} ms)")
    w("─" * 72)
    c = r["chat"]
    w(f" Chat via /api/chat (ms, {c['succeeded']}/{c['attempted']} succeeded)             p50       p95       max")
    if c["ttft"]:
        for label, d in (("time to first token", c["ttft"]), ("total response", c["total"])):
            w(f"   {label:<20}{'':>26}{d['p50_ms']:>10}{d['p95_ms']:>10}{d['max_ms']:>10}")
    w("   (TTFT includes the agent's tool hops: search/read before the answer streams)")
    w("═" * 72)
    return "\n".join(L)


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-id", required=True)
    ap.add_argument(
        "--skip-index", action="store_true",
        help="skip the indexing benchmark and carry over the indexing block "
             "from the previous latency_benchmark_latest.json (if any)",
    )
    args = ap.parse_args()

    from config import settings
    from storage.metadata_db import db
    from storage.vector_db import vector_db

    project = db.get_project(args.project_id)
    if project is None:
        sys.exit(f"Unknown project {args.project_id}")
    clone_path = Path(project.clone_path)
    questions = QUESTION_SETS.get(project.name)
    if questions is None:
        sys.exit(f"No question set for '{project.name}'; add one to QUESTION_SETS")

    with httpx.Client() as client:
        client.get(f"{API_URL}/api/health", timeout=120).raise_for_status()

        indexing = None
        previous = RESULTS_DIR / "latency_benchmark_latest.json"
        if args.skip_index and previous.exists():
            prev = json.loads(previous.read_text(encoding="utf-8"))
            if prev.get("indexing") and prev["repo"]["name"] == project.name:
                indexing = {**prev["indexing"], "carried_over_from": prev["timestamp"]}
        if not args.skip_index:
            print("Indexing benchmark")
            indexing = bench_indexing(client, args.project_id, clone_path)

        print("Search / embedding benchmark")
        search = await bench_search(args.project_id, questions)

        print("Chat benchmark")
        chat = bench_chat(client, args.project_id, questions[:CHAT_COUNT])

    files_indexed = len(db.get_file_hashes(args.project_id))
    chunks = vector_db.get_table_count(args.project_id)

    llm = f"{settings.LLM_PROVIDER}"
    if settings.LLM_PROVIDER in ("cloud", "hybrid"):
        models = {"groq": f"Groq {settings.CLOUD_MODEL}", "gemini": f"Gemini {settings.GEMINI_MODEL}"}
        route = [p.strip() for p in settings.LLM_ROUTE.split(",") if p.strip()]
        llm += " (" + " → ".join(models.get(p, p) for p in route) + ")"
    emb = search["embedding"]

    result = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "repo": {
            "name": project.name,
            "github_url": str(project.github_url),
            "github_size_mb": github_size_mb(str(project.github_url)),
            "checkout_size_mb": dir_size_mb(clone_path),
            "files_indexed": files_indexed,
            "chunks": chunks,
        },
        "system": system_info(),
        "config": {"embedding": f"{emb['provider']} {emb['model']}", "fastembed_threads": settings.FASTEMBED_THREADS, "llm": llm},
        "indexing": indexing,
        "search": search,
        "chat": chat,
    }

    text = render(result)
    print()
    print(text)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "latency_benchmark_latest.txt").write_text(text + "\n", encoding="utf-8")
    (RESULTS_DIR / "latency_benchmark_latest.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(f"\nSaved to {RESULTS_DIR}")


if __name__ == "__main__":
    asyncio.run(main())
