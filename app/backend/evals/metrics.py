"""
Scoring for the eval harness. Pure functions: no I/O, no services.

Everything is expressed as file spans (path + inclusive 1-indexed line range).
A retrieved chunk, a citation in an answer, and a gold label all reduce to a
Span, and "correct" always means the same thing: same file, overlapping lines.
"""
import re
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class Span:
    """A line range in one repository file, 1-indexed and inclusive."""

    file: str
    start: int
    end: int

    def overlaps(self, other: "Span") -> bool:
        return self.file == other.file and self.start <= other.end and other.start <= self.end

    def __str__(self) -> str:
        return f"{self.file}:{self.start}-{self.end}"


def hits_any(span: Span, gold: Iterable[Span]) -> bool:
    return any(span.overlaps(g) for g in gold)


# ============================================================================
# Retrieval
# ============================================================================

def first_hit_rank(results: list[Span], gold: list[Span]) -> int | None:
    """1-based rank of the first result overlapping any gold span, or None."""
    for rank, result in enumerate(results, 1):
        if hits_any(result, gold):
            return rank
    return None


def first_file_hit_rank(results: list[Span], gold: list[Span]) -> int | None:
    """Like first_hit_rank, but a result only has to be in a gold file."""
    gold_files = {g.file for g in gold}
    for rank, result in enumerate(results, 1):
        if result.file in gold_files:
            return rank
    return None


def retrieval_scores(rank: int | None, ks: Iterable[int]) -> dict[str, float]:
    """Hit@k for each k plus the reciprocal rank, for one question."""
    scores = {f"hit@{k}": float(rank is not None and rank <= k) for k in ks}
    scores["rr"] = 1.0 / rank if rank else 0.0
    return scores


# ============================================================================
# Citations in answer text
# ============================================================================

@dataclass(frozen=True)
class Citation:
    """A file:line reference as the model wrote it, before path resolution."""

    path: str
    start: int
    end: int


# A path is anything ending in a file extension that starts with a letter, so
# `localhost:8000` and `127.0.0.1:8000` don't parse as citations.
_PATH = r"(?P<path>[\w.\-/\\]*\w\.[A-Za-z]\w*)"
_DASH = r"\s*(?:-|–|—|to)\s*"
_RANGE = r"L?(?P<start>\d+)(?:" + _DASH + r"L?(?P<end>\d+))?"
# The extra ranges of a list like `src/a.py:12, 40-45`.
_MORE = re.compile(r"\s*,\s*L?(\d+)(?:" + _DASH + r"L?(\d+))?(?![\w.])")
_CITATION_PATTERNS = [
    # src/a.py:12  src/a.py:12-34  src/a.py:L12-L34  src/a.py#L12-L34  src/a.py:12, 40-45
    re.compile(_PATH + r"(?::|#)" + _RANGE),
    # `src/a.py` (lines 12-34)   src/a.py, line 12   src/a.py at lines 12–34
    re.compile(
        _PATH + r"[`*'\"]*\s*(?:,|\()?\s*(?:at\s+)?lines?\s+(?P<start>\d+)"
        r"(?:" + _DASH + r"(?P<end>\d+))?",
        re.IGNORECASE,
    ),
    # lines 12-34 of src/a.py   line 12 in `src/a.py`
    re.compile(
        r"\blines?\s+(?P<start>\d+)(?:" + _DASH + r"(?P<end>\d+))?\s+(?:of|in)\s+[`*'\"]*" + _PATH,
        re.IGNORECASE,
    ),
]


def parse_citations(text: str) -> list[Citation]:
    """Every distinct file:line reference in an answer, in order of appearance."""
    text = text or ""
    found: list[tuple[int, Citation]] = []
    for i, pattern in enumerate(_CITATION_PATTERNS):
        for m in pattern.finditer(text):
            path, start = m.group("path"), int(m.group("start"))
            found.append((m.start(), Citation(path, start, int(m.group("end") or start))))
            if i == 0:
                pos = m.end()
                while more := _MORE.match(text, pos):
                    extra = int(more.group(1))
                    found.append((more.start(), Citation(path, extra, int(more.group(2) or extra))))
                    pos = more.end()

    found.sort(key=lambda pair: pair[0])
    seen: set[Citation] = set()
    citations: list[Citation] = []
    for _, citation in found:
        if citation not in seen:
            seen.add(citation)
            citations.append(citation)
    return citations


def resolve_path(cited: str, repo_files: set[str]) -> str | None:
    """Map a cited path onto a repository file, or None if it names no file.

    Models often cite a bare basename (`signer.py`) or drop a leading `src/`.
    A suffix match is accepted only when exactly one file fits; an ambiguous
    name like `__init__.py` resolves to nothing.
    """
    path = cited.replace("\\", "/").strip("`*'\" ")
    while path.startswith(("./", "/")):
        path = path[2:] if path.startswith("./") else path[1:]
    if path in repo_files:
        return path
    matches = [
        f for f in repo_files
        if f.endswith("/" + path) or path.endswith("/" + f)
    ]
    return matches[0] if len(matches) == 1 else None


# ============================================================================
# What the agent was shown
# ============================================================================

# search_codebase result header: "### [2] src/a.py:40-71 — Signer.sign"
_SEARCH_HEADER = re.compile(r"^### \[\d+\] (?P<path>.+?):(?P<start>\d+)-(?P<end>\d+)", re.MULTILINE)
# read_file header, the first line of its output: "src/a.py (lines 1-120 of 266)"
_READ_HEADER = re.compile(r"^(?P<path>\S.*?) \(lines (?P<start>\d+)-(?P<end>\d+) of \d+\)$", re.MULTILINE)


def seen_spans(tool_name: str, content: str) -> list[Span]:
    """The file ranges a tool result put in front of the model.

    Read from the result headers, which state the range each block covers.
    A block cut short by a per-call size cap still counts in full, so this
    slightly overstates what was seen on very long results.
    """
    pattern = {"search_codebase": _SEARCH_HEADER, "read_file": _READ_HEADER}.get(tool_name)
    if pattern is None or not isinstance(content, str):
        return []
    return [
        Span(m.group("path").replace("\\", "/").lstrip("/"), int(m.group("start")), int(m.group("end")))
        for m in pattern.finditer(content)
    ]


def is_covered(span: Span, seen: list[Span], blank: set[int] = frozenset()) -> bool:
    """True if every line of `span` lies inside the union of `seen` ranges.

    Lines in `blank` (the file's empty lines) need not have been seen: a
    citation spanning two adjacent definitions crosses the blank line between
    their chunks, which no tool result shows.
    """
    ranges = sorted((s.start, s.end) for s in seen if s.file == span.file)
    need = span.start
    for start, end in ranges:
        while need < start and need in blank:
            need += 1
        if start > need:
            break
        need = max(need, end + 1)
    while need <= span.end and need in blank:
        need += 1
    return need > span.end


# ============================================================================
# Per-question citation scoring
# ============================================================================

@dataclass
class CitationCheck:
    """One parsed citation, resolved and judged."""

    raw: str
    span: Span | None   # None when the path resolves to no repository file
    valid: bool         # path resolves and the lines exist in the file
    grounded: bool      # valid, and every cited line was shown by a tool this run
    on_gold: bool       # valid, and overlaps a gold span


def check_citations(
    citations: list[Citation],
    file_lines: dict[str, list[str]],
    seen: list[Span],
    gold: list[Span],
) -> list[CitationCheck]:
    """Resolve and judge each citation against the repository's files.

    `file_lines` maps every repository file to its lines (split on "\n", as
    read_file splits them).
    """
    checks = []
    for c in citations:
        raw = f"{c.path}:{c.start}-{c.end}"
        path = resolve_path(c.path, set(file_lines))
        if path is None:
            checks.append(CitationCheck(raw, None, False, False, False))
            continue
        span = Span(path, c.start, c.end)
        lines = file_lines[path]
        valid = 1 <= c.start <= c.end <= len(lines)
        blank = {n for n in range(c.start, c.end + 1) if valid and not lines[n - 1].strip()}
        checks.append(CitationCheck(
            raw,
            span,
            valid,
            grounded=valid and is_covered(span, seen, blank),
            on_gold=valid and hits_any(span, gold),
        ))
    return checks


def mean(values: Iterable[float]) -> float | None:
    values = list(values)
    return sum(values) / len(values) if values else None
