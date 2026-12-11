"""
GitTalk eval harness: retrieval quality and agent citation accuracy against
hand-labelled gold answers (evals/datasets/*.yaml).

Two levels, scored separately:

  retrieval  Runs each question through search and checks whether the gold
             code is in the top k. Local and free (fastembed + LanceDB), so
             it can run on every change. By default it also scores
             vector-only and keyword-only search, so the hybrid's gain is
             measured rather than assumed.
             Metrics: Hit@1/3/k, MRR, File-Hit@k.

  replay     Re-runs the search queries the agent itself issued in the
             saved agent run through each retriever. The agent rewrites
             questions into identifier-style queries, so this is the
             retrieval number that matches production; on user questions
             alone, vector-only looks best, while on the agent's queries
             keyword search is what finds the code.

  agent      Runs the real LangGraph agent (route -> agent <-> tools) and
             reads the file:line citations out of its answer. Uses LLM quota.
             Metrics: answers citing gold, gold found by tools, citation
             validity (file and lines exist), citation grounding (every cited
             line was shown to the model by a tool this turn), hops, latency.

A hit means the same file with overlapping lines. Each run is written to
evals/results/<project>_<level>_latest.{json,txt} and compared with the
previous full run, so a regression shows up as a negative delta. Runs cut
short with --limit/--ids save as _partial; --tag saves an A/B variant
under its own name, still compared with _latest. Settings come from .env,
and environment variables override them, e.g. for an A/B:
    AGENT_COMPACT_TOOL_RESULTS=true python -m evals.run_eval --mode agent --tag compact

Run from app/backend:
    python -m evals.run_eval                              # retrieval, every dataset
    python -m evals.run_eval --project itsdangerous --mode agent
    python -m evals.run_eval --mode both --limit 5        # quick smoke run
    python -m evals.run_eval --mode replay                # retrievers on the agent's queries
    python -m evals.run_eval --mode agent --ids signer-sign,default-digest
"""
import argparse
import asyncio
import json
import logging
import re
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from langchain_core.messages import AIMessage, ToolMessage  # noqa: E402
from langchain_core.rate_limiters import InMemoryRateLimiter  # noqa: E402

from config import settings  # noqa: E402
from evals.dataset import DATASETS_DIR, Dataset, Question, load_dataset, repo_head  # noqa: E402
from evals.metrics import (  # noqa: E402
    Span,
    check_citations,
    first_file_hit_rank,
    first_hit_rank,
    hits_any,
    mean,
    parse_citations,
    retrieval_scores,
    seen_spans,
)
from storage.metadata_db import db  # noqa: E402

RESULTS_DIR = Path(__file__).parent / "results"
RETRIEVERS = ("hybrid", "vector", "fts")


# ============================================================================
# Repository access
# ============================================================================

class Repo:
    """The on-disk clone: every file and its lines."""

    def __init__(self, root: Path):
        self.root = root
        self._lines: dict[str, list[str]] = {}

    def lines(self) -> dict[str, list[str]]:
        """Lines per repository file, split the way read_file splits (on "\\n")."""
        if not self._lines:
            for p in self.root.rglob("*"):
                rel = p.relative_to(self.root)
                if not p.is_file() or ".git" in rel.parts:
                    continue
                try:
                    text = p.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                self._lines[rel.as_posix()] = text.split("\n")
        return self._lines


def find_project(name: str):
    matches = [p for p in db.list_projects(limit=1000) if p.name == name]
    if not matches:
        raise SystemExit(f"No GitTalk project named {name!r}. Clone and index it first.")
    project = matches[0]
    if project.status != "indexed":
        raise SystemExit(f"Project {name!r} is {project.status!r}, not indexed.")
    return project


# ============================================================================
# Retrieval level
# ============================================================================

def _rows_to_spans(rows: list[dict]) -> list[Span]:
    return [Span(r["file_path"], r["line_start"], r["line_end"]) for r in rows]


async def retrieve(project_id: str, question: str, k: int, retriever: str) -> list[Span]:
    """Top-k spans for a question from one retriever.

    `hybrid` is the production path (SearchService, what the agent's
    search_codebase tool calls). `vector` and `fts` query the same LanceDB
    table with one half of the hybrid each, for the ablation.
    """
    from services.embedding_service import embedding_service
    from services.search_service import search_service
    from storage.vector_db import vector_db

    if retriever == "hybrid":
        results = await search_service.hybrid_search(project_id, question, n_results=k)
        return [Span(r.file_path, r.line_start, r.line_end) for r in results]

    table = vector_db.get_or_create_table(project_id)
    if retriever == "vector":
        vector = await embedding_service.embed_single(question)
        return _rows_to_spans(table.search(vector).limit(k).to_list())
    if retriever == "fts":
        return _rows_to_spans(table.search(question, query_type="fts").limit(k).to_list())
    raise ValueError(f"unknown retriever {retriever!r}")


def agent_queries(project: str, questions: list[Question]) -> tuple[list[tuple[str, Question, str]], str]:
    """The search_codebase queries the agent issued in the saved agent run.

    The agent never searches with the user's words; it writes its own,
    mostly identifier-style queries (`derive_key`, `class Neuron`). Scoring
    retrievers on those is the retrieval number that matches production.
    """
    saved = _previous(RESULTS_DIR / f"{project}_agent_latest.json")
    if saved is None:
        raise SystemExit(f"--mode replay needs a saved agent run: run --mode agent for {project} first.")
    calls = {r["id"]: r.get("tool_calls", []) for r in saved["questions"]}
    items = []
    for q in questions:
        searches = [c["args"].get("query", "") for c in calls.get(q.id, []) if c["name"] == "search_codebase"]
        items.extend((f"{q.id}#{i}", q, query) for i, query in enumerate(searches, 1))
    return items, saved.get("run_at", "?")


async def eval_retrieval(
    items: list[tuple[str, Question, str]], project_id: str, k: int, retrievers: list[str]
) -> dict:
    """Score each (row id, question, query text) item: one per question, or
    one per replayed agent query, scored against that question's gold."""
    ks = sorted({1, 3, k})
    rows = []
    for row_id, q, query in items:
        row: dict[str, Any] = {"id": row_id, "type": q.type, "named": q.named, "query": query,
                               "gold": [str(g) for g in q.gold]}
        for name in retrievers:
            try:
                spans = await retrieve(project_id, query, k, name)
            except Exception as e:  # noqa: BLE001 — record and keep scoring the rest
                row[name] = {"error": f"{type(e).__name__}: {e}"}
                continue
            rank = first_hit_rank(spans, q.gold)
            row[name] = {
                "rank": rank,
                "file_rank": first_file_hit_rank(spans, q.gold),
                "results": [str(s) for s in spans],
                **retrieval_scores(rank, ks),
            }
        rows.append(row)

    summary = {name: _retrieval_summary(rows, name, ks, k) for name in retrievers}
    return {"ks": ks, "k": k, "summary": summary, "questions": rows}


def _retrieval_summary(rows: list[dict], name: str, ks: list[int], k: int) -> dict:
    def score(subset: list[dict]) -> dict:
        scored = [r[name] for r in subset if "error" not in r[name]]
        out = {f"hit@{n}": mean(s[f"hit@{n}"] for s in scored) for n in ks}
        out["mrr"] = mean(s["rr"] for s in scored)
        out[f"file_hit@{k}"] = mean(float(s["file_rank"] is not None) for s in scored)
        out["n"] = len(scored)
        return out

    summary = {"all": score(rows), "errors": sum(1 for r in rows if "error" in r[name])}
    for label, pick in _slices():
        subset = [r for r in rows if pick(r)]
        if subset:
            summary[label] = score(subset)

    # Replayed queries: did any of the agent's searches for a question find gold?
    by_question: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if "#" in r["id"] and "error" not in r[name]:
            by_question[r["id"].split("#")[0]].append(r[name])
    if by_question:
        summary["any_query_hit"] = {
            "hit": mean(float(any(s["rank"] for s in group)) for group in by_question.values()),
            "n": len(by_question),
        }
    return summary


def _slices():
    return [
        ("type=lookup", lambda r: r["type"] == "lookup"),
        ("type=explain", lambda r: r["type"] == "explain"),
        ("type=cross-file", lambda r: r["type"] == "cross-file"),
        ("named", lambda r: r["named"]),
        ("descriptive", lambda r: not r["named"]),
    ]


# ============================================================================
# Agent level
# ============================================================================

def _text(content: Any) -> str:
    """Message content as plain text (Gemini returns a list of content blocks)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part if isinstance(part, str) else str(part.get("text", ""))
            for part in content
            if isinstance(part, (str, dict))
        )
    return ""


# Rate limits and "model overloaded": worth a wait and another try
_TRANSIENT = re.compile(r"\b(429|503)\b|RESOURCE_EXHAUSTED|UNAVAILABLE|rate.?limit", re.IGNORECASE)


def pin_provider(provider: str, rpm: float) -> str:
    """Send every call to one provider, paced to its requests-per-minute quota.

    Without pinning, a 429 would silently fail over to the next LLM_ROUTE
    provider mid-run and the scores would mix two models. Pacing uses
    LangChain's InMemoryRateLimiter on the chat model, so the agent waits
    for a slot instead of tripping the quota.
    """
    from services.llm_service import llm_service

    settings.LLM_ROUTE = provider
    limiter = InMemoryRateLimiter(requests_per_second=rpm / 60, check_every_n_seconds=0.2, max_bucket_size=1)

    for factory in ("_make_gemini", "_make_groq"):
        original = getattr(llm_service, factory)

        def paced(*args, _original=original, **kwargs):
            model = _original(*args, **kwargs)
            model.rate_limiter = limiter
            return model

        setattr(llm_service, factory, paced)

    return settings.GEMINI_MODEL if provider == "gemini" else (settings.CLOUD_MODEL or "")


async def run_agent_once(project_id: str, question: str) -> dict:
    from services.agent_graph import build_agent_run

    run = await build_agent_run(project_id, question, conversation_history=[])
    start = time.perf_counter()
    state = await run.runnable.ainvoke(run.inputs, config=run.config)
    latency = time.perf_counter() - start

    messages = state["messages"]
    ai = [m for m in messages if isinstance(m, AIMessage)]
    tool_calls = [{"name": tc["name"], "args": tc["args"]} for m in ai for tc in m.tool_calls]
    seen: list[Span] = []
    for m in messages:
        if isinstance(m, ToolMessage):
            seen.extend(seen_spans(m.name or "", _text(m.content)))
    usage = [m.usage_metadata for m in ai if m.usage_metadata]
    return {
        "intent": state.get("intent"),
        "answer": _text(ai[-1].content) if ai else "",
        "tool_calls": tool_calls,
        "hops": sum(1 for m in ai if m.tool_calls),
        "seen": seen,
        "latency_s": round(latency, 2),
        # The forced-answer node drops usage metadata, so this can undercount
        # runs that hit the hop budget.
        "input_tokens": sum(u.get("input_tokens", 0) for u in usage) if usage else None,
        "output_tokens": sum(u.get("output_tokens", 0) for u in usage) if usage else None,
    }


async def eval_agent(
    dataset: Dataset, questions: list[Question], project_id: str, repo: Repo, retries: int
) -> dict:
    rows = []
    for i, q in enumerate(questions, 1):
        print(f"  [{i}/{len(questions)}] {q.id} ...", end="", flush=True)
        row: dict[str, Any] = {"id": q.id, "type": q.type, "named": q.named,
                               "question": q.question, "gold": [str(g) for g in q.gold]}
        for attempt in range(retries + 1):
            try:
                result = await run_agent_once(project_id, q.question)
                break
            except Exception as e:  # noqa: BLE001
                if attempt < retries and _TRANSIENT.search(str(e)):
                    print(" transient error, waiting 60s", end="", flush=True)
                    await asyncio.sleep(60)
                    continue
                row["error"] = f"{type(e).__name__}: {str(e)[:300]}"
                result = None
                break

        if result is None:
            print(f" ERROR {row['error'][:80]}")
            rows.append(row)
            continue

        checks = check_citations(
            parse_citations(result["answer"]), repo.lines(), result["seen"], q.gold
        )
        row.update({
            "intent": result["intent"],
            "cited_gold": any(c.on_gold for c in checks),
            "found_gold": any(hits_any(s, q.gold) for s in result["seen"]),
            "n_citations": len(checks),
            "n_valid": sum(c.valid for c in checks),
            "n_grounded": sum(c.grounded for c in checks),
            "citations": [
                {"cited": c.raw, "resolved": str(c.span) if c.span else None,
                 "valid": c.valid, "grounded": c.grounded, "on_gold": c.on_gold}
                for c in checks
            ],
            "hops": result["hops"],
            "seen": [[s.file, s.start, s.end] for s in result["seen"]],
            "tool_calls": result["tool_calls"],
            "latency_s": result["latency_s"],
            "input_tokens": result["input_tokens"],
            "output_tokens": result["output_tokens"],
            "answer": result["answer"],
        })
        mark = "✓" if row["cited_gold"] else ("found, not cited" if row["found_gold"] else "✗")
        print(f" {mark}  {row['n_citations']} cites, {row['hops']} hops, {row['latency_s']}s")
        rows.append(row)

    return {"summary": _agent_summary(rows), "questions": rows}


def _agent_summary(rows: list[dict]) -> dict:
    def score(subset: list[dict]) -> dict:
        done = [r for r in subset if "error" not in r]
        cites = sum(r["n_citations"] for r in done)
        latencies = [r["latency_s"] for r in done]
        tokens = [r["input_tokens"] + r["output_tokens"] for r in done if r["input_tokens"] is not None]
        return {
            "n": len(done),
            "cited_gold": mean(float(r["cited_gold"]) for r in done),
            "found_gold": mean(float(r["found_gold"]) for r in done),
            "citation_valid": sum(r["n_valid"] for r in done) / cites if cites else None,
            "citation_grounded": sum(r["n_grounded"] for r in done) / cites if cites else None,
            "no_citations": sum(1 for r in done if r["n_citations"] == 0),
            "not_routed_to_code": sum(1 for r in done if r["intent"] != "code"),
            "hops_mean": mean(r["hops"] for r in done),
            "latency_p50_s": statistics.median(latencies) if latencies else None,
            "latency_max_s": max(latencies) if latencies else None,
            "tokens_mean": mean(tokens),
        }

    summary = {"all": score(rows), "errors": sum(1 for r in rows if "error" in r)}
    for label, pick in _slices():
        subset = [r for r in rows if pick(r)]
        if subset:
            summary[label] = score(subset)
    return summary


# ============================================================================
# Reporting
# ============================================================================

def _pct(value: float | None) -> str:
    return "  —  " if value is None else f"{value * 100:5.1f}%"


def _delta(now: float | None, before: float | None, pct: bool = True) -> str:
    if now is None or before is None:
        return ""
    diff = now - before
    if abs(diff) < 1e-9:
        return "  (=)"
    return f"  ({diff * 100:+.1f} pts)" if pct else f"  ({diff:+.2f})"


def _previous(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _baseline(project: str, level: str, meta: dict) -> dict | None:
    """The saved full run to show deltas against, if it scored the same questions."""
    previous = _previous(RESULTS_DIR / f"{project}_{level}_latest.json")
    if not previous or previous.get("partial") or meta["partial"]:
        return None
    if previous.get("n_questions") != meta["n_questions"]:
        return None
    # Replays compare only when they replayed the same agent run's queries
    if previous.get("replayed_run") != meta.get("replayed_run"):
        return None
    return previous


def run_config() -> dict:
    """The settings that change what the eval measures, recorded with each run."""
    from services.search_service import _FUSION

    params = {k: v for k, v in vars(_FUSION).items() if not k.startswith("_")}
    return {
        "fusion": f"{type(_FUSION).__name__}{params}",
        "MAX_SEARCH_RESULTS": settings.MAX_SEARCH_RESULTS,
        "RETRIEVAL_CANDIDATES": settings.RETRIEVAL_CANDIDATES,
        "AGENT_MAX_TOOL_HOPS": settings.AGENT_MAX_TOOL_HOPS,
        "AGENT_COMPACT_TOOL_RESULTS": getattr(settings, "AGENT_COMPACT_TOOL_RESULTS", None),
    }


def retrieval_report(result: dict, previous: dict | None, title: str) -> list[str]:
    ks, k = result["ks"], result["k"]
    prev_summary = (previous or {}).get("summary", {})
    lines = [title, f"  hit = gold lines in the top {k} results", ""]
    head = f"  {'retriever':<10}{'slice':<18}" + "".join(f"{f'Hit@{n}':>20}" for n in ks) \
        + f"{'MRR':>18}{f'File@{k}':>10}{'n':>5}"
    lines.append(head)
    for name, summary in result["summary"].items():
        for label in ["all", *[s for s, _ in _slices()]]:
            if label not in summary:
                continue
            s = summary[label]
            before = prev_summary.get(name, {}).get(label, {}) if label == "all" else {}
            cells = "".join(
                f"{_pct(s[f'hit@{n}']) + _delta(s[f'hit@{n}'], before.get(f'hit@{n}')):>20}" for n in ks
            )
            mrr = "  —  " if s["mrr"] is None else f"{s['mrr']:.3f}"
            cells += f"{mrr + _delta(s['mrr'], before.get('mrr'), pct=False):>18}"
            cells += f"{_pct(s[f'file_hit@{k}']):>10}{s['n']:>5}"
            lines.append(f"  {name if label == 'all' else '':<10}{label:<18}{cells}")
        if "any_query_hit" in summary:
            a = summary["any_query_hit"]
            before = prev_summary.get(name, {}).get("any_query_hit", {}).get("hit")
            lines.append(f"  {'':<10}{'per question':<18}{_pct(a['hit'])}{_delta(a['hit'], before)}"
                         f"  of {a['n']} questions had a search that hit gold in the top {k}")
        if summary["errors"]:
            lines.append(f"  {'':<10}errors: {summary['errors']}")
        lines.append("")

    misses = [r for r in result["questions"] if r.get("hybrid", {}).get("rank") is None
              and "error" not in r.get("hybrid", {"error": 1})]
    if misses:
        lines.append(f"  Hybrid misses (gold not in top {k}):")
        for r in misses:
            lines.append(f"    {r['id']:<28} {r['query'][:70]!r}")
            lines.append(f"    {'':<28} gold {', '.join(r['gold'])}")
            lines.append(f"    {'':<28} got  {', '.join(r['hybrid']['results'][:3])}")
    return lines


def agent_report(result: dict, previous: dict | None, model: str) -> list[str]:
    s = result["summary"]["all"]
    before = (previous or {}).get("summary", {}).get("all", {})
    if previous and previous.get("model") != model:
        before = {}  # a different model; the deltas would mean nothing
    lines = [f"AGENT  (model: {model})", ""]
    lines.append(f"  answered                  {s['n']}   errors: {result['summary']['errors']}")
    for key, label in [
        ("cited_gold", "answer cites gold"),
        ("found_gold", "tools surfaced gold"),
        ("citation_valid", "citations valid"),
        ("citation_grounded", "citations grounded"),
    ]:
        lines.append(f"  {label:<26}{_pct(s[key])}{_delta(s[key], before.get(key))}")
    lines.append(f"  answers with no citation  {s['no_citations']}")
    lines.append(f"  not routed to code        {s['not_routed_to_code']}")
    if s["hops_mean"] is not None:
        lines.append(f"  tool hops (mean)          {s['hops_mean']:.1f}")
        lines.append(f"  latency p50 / max         {s['latency_p50_s']:.1f}s / {s['latency_max_s']:.1f}s")
    if s["tokens_mean"] is not None:
        lines.append(f"  tokens per answer (mean)  {s['tokens_mean']:,.0f}")
    lines.append("")

    lines.append(f"  {'slice':<18}{'cites gold':>12}{'found':>10}{'grounded':>11}{'n':>5}")
    for label, _ in _slices():
        if label in result["summary"]:
            t = result["summary"][label]
            lines.append(
                f"  {label:<18}{_pct(t['cited_gold']):>12}{_pct(t['found_gold']):>10}"
                f"{_pct(t['citation_grounded']):>11}{t['n']:>5}"
            )
    lines.append("")

    failures = [r for r in result["questions"] if "error" in r or not r["cited_gold"]]
    if failures:
        lines.append("  Not citing gold:")
        for r in failures:
            if "error" in r:
                lines.append(f"    {r['id']:<28} ERROR {r['error'][:100]}")
                continue
            why = "found but not cited" if r["found_gold"] else "never found"
            cited = ", ".join(c["cited"] for c in r["citations"][:4]) or "(no citations)"
            lines.append(f"    {r['id']:<28} {why}; gold {', '.join(r['gold'])}")
            lines.append(f"    {'':<28} cited {cited}")
    ungrounded = [
        (r["id"], c) for r in result["questions"] if "error" not in r
        for c in r["citations"] if not c["grounded"]
    ]
    if ungrounded:
        lines.append("")
        lines.append("  Ungrounded citations (lines the tools never showed, or that don't exist):")
        for qid, c in ungrounded[:20]:
            reason = "invalid" if not c["valid"] else "not shown"
            lines.append(f"    {qid:<28} {c['cited']:<40} {reason}")
    return lines


def write_results(project: str, level: str, tag: str, payload: dict, report: list[str]) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    base = RESULTS_DIR / f"{project}_{level}_{tag}"
    base.with_suffix(".json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    base.with_suffix(".txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    return base


# ============================================================================
# Main
# ============================================================================

async def evaluate(dataset_path: Path, args: argparse.Namespace, model: str | None) -> None:
    name = dataset_path.stem
    project = find_project(name)
    root = Path(project.clone_path)
    dataset = load_dataset(dataset_path, root)
    repo = Repo(root)

    questions = dataset.questions
    if args.ids:
        wanted = set(args.ids.split(","))
        questions = [q for q in questions if q.id in wanted]
    if args.limit:
        questions = questions[: args.limit]

    head = repo_head(root)
    stale = dataset.commit and head and head != dataset.commit
    header = [
        f"GitTalk eval — {dataset.repo} ({len(questions)} of {len(dataset.questions)} questions)",
        f"run {datetime.now():%Y-%m-%d %H:%M}  |  clone {head[:10] if head else '?'}"
        + (f"  |  WARNING: labels written for {dataset.commit[:10]}" if stale else ""),
        "",
    ]
    print("\n".join(header))
    meta = {
        "dataset": dataset.path.name,
        "repo": dataset.repo,
        "clone_commit": head,
        "dataset_commit": dataset.commit,
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "n_questions": len(questions),
        "partial": bool(args.ids or args.limit),
        "config": run_config(),
    }
    # A partial run never replaces the saved full run it is compared against
    tag = args.tag or ("partial" if meta["partial"] else "latest")

    retrievers = list(RETRIEVERS) if args.retriever == "all" else [args.retriever]
    if args.mode in ("retrieval", "both"):
        previous = _baseline(name, "retrieval", meta)
        items = [(q.id, q, q.question) for q in questions]
        result = await eval_retrieval(items, project.id, args.k, retrievers)
        report = header + retrieval_report(result, previous, "RETRIEVAL  (user questions as search queries)")
        print("\n".join(report[len(header):]))
        out = write_results(name, "retrieval", tag, {**meta, "tag": tag, **result}, report)
        print(f"\n  saved {out}.txt / .json\n")

    if args.mode == "replay":
        items, replayed_run = agent_queries(name, questions)
        meta = {**meta, "replayed_run": replayed_run}
        previous = _baseline(name, "replay", meta)
        result = await eval_retrieval(items, project.id, args.k, retrievers)
        report = header + retrieval_report(
            result, previous, f"REPLAY  ({len(items)} search queries the agent issued in its run of {replayed_run})"
        )
        print("\n".join(report[len(header):]))
        out = write_results(name, "replay", tag, {**meta, "tag": tag, **result}, report)
        print(f"\n  saved {out}.txt / .json\n")

    if args.mode in ("agent", "both"):
        previous = _baseline(name, "agent", meta)
        result = await eval_agent(dataset, questions, project.id, repo, args.retries)
        report = header + agent_report(result, previous, model or "?")
        print("\n" + "\n".join(report[len(header):]))
        out = write_results(
            name, "agent", tag, {**meta, "tag": tag, "model": model, "rpm": args.rpm, **result}, report
        )
        print(f"\n  saved {out}.txt / .json\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", default="all",
                        help="dataset name in evals/datasets (= GitTalk project name), or 'all'")
    parser.add_argument("--mode", choices=("retrieval", "agent", "both", "replay"), default="retrieval",
                        help="replay: score retrievers on the agent's own queries from the saved agent run")
    parser.add_argument("--retriever", choices=(*RETRIEVERS, "all"), default="all",
                        help="retrieval level: score one retriever, or all three for the ablation")
    parser.add_argument("--k", type=int, default=settings.MAX_SEARCH_RESULTS,
                        help="results per search (default: MAX_SEARCH_RESULTS, what the agent sees)")
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument("--ids", help="comma-separated question ids to run")
    parser.add_argument("--provider", default=None,
                        help="agent level: the one LLM_ROUTE provider to use (default: the first in LLM_ROUTE)")
    parser.add_argument("--rpm", type=float, default=12,
                        help="agent level: max LLM requests per minute (Gemini free tier allows 15)")
    parser.add_argument("--retries", type=int, default=2, help="agent level: retries per question after a 429/503")
    parser.add_argument("--tag", help="save as <project>_<level>_<tag> instead of _latest, e.g. for an A/B "
                                      "variant; its deltas are still against the saved _latest run")
    parser.add_argument("--verbose", action="store_true", help="keep the backend's INFO logging")
    args = parser.parse_args()

    if not args.verbose:
        logging.getLogger("gittalk").setLevel(logging.WARNING)

    if args.project == "all":
        paths = sorted(DATASETS_DIR.glob("*.yaml"))
    else:
        paths = [DATASETS_DIR / f"{args.project}.yaml"]
    missing = [p for p in paths if not p.is_file()]
    if not paths or missing:
        raise SystemExit(f"No dataset at {missing[0] if missing else DATASETS_DIR / '*.yaml'}")

    model = None
    if args.mode in ("agent", "both"):
        provider = args.provider or settings.LLM_ROUTE.split(",")[0].strip()
        model = f"{provider}:{pin_provider(provider, args.rpm)}"

    for path in paths:
        asyncio.run(evaluate(path, args, model))


if __name__ == "__main__":
    main()
