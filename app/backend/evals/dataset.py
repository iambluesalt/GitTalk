"""
Gold-label datasets for the eval harness.

A dataset is a YAML file in evals/datasets/ (one per indexed repository):

    repo: pallets/itsdangerous
    project_name: itsdangerous        # the project's name in GitTalk
    commit: 672971d...                # the clone HEAD the labels were written against
    questions:
      - id: signer-sign
        question: How does the Signer class sign a value?
        type: explain                 # lookup | explain | cross-file
        named: true                   # the question names the identifier it is about
        gold:                         # acceptable answer locations; hitting any one counts
          - file: src/itsdangerous/signer.py
            symbol: Signer.sign       # resolved with Python's ast to its line range
          - file: src/itsdangerous/signer.py
            lines: [120, 134]         # explicit range, when no single def/class fits

Gold given as `symbol` is resolved against the clone at load time, so labels
survive upstream line shifts; a symbol that no longer resolves fails loudly.
"""
import ast
import subprocess
from dataclasses import dataclass
from pathlib import Path

import yaml

from evals.metrics import Span

DATASETS_DIR = Path(__file__).parent / "datasets"
QUESTION_TYPES = ("lookup", "explain", "cross-file")


class DatasetError(ValueError):
    """The dataset file is malformed or no longer matches the repository."""


@dataclass
class Question:
    id: str
    question: str
    type: str
    named: bool
    gold: list[Span]


@dataclass
class Dataset:
    repo: str
    project_name: str
    commit: str | None
    questions: list[Question]
    path: Path


def _is_overload_stub(node: ast.AST) -> bool:
    """A `@overload` / `@t.overload` / `@typing.overload` signature stub."""
    for d in getattr(node, "decorator_list", []):
        name = d.attr if isinstance(d, ast.Attribute) else getattr(d, "id", None)
        if name == "overload":
            return True
    return False


def resolve_symbol(source: str, dotted: str) -> tuple[int, int]:
    """Line range of a dotted def/class path (`Class.method`, `func`) in source.

    `@overload` stubs are skipped, so `Serializer.__init__` means the real
    implementation; any other duplicate name is an error rather than a guess.
    The range starts at the first decorator, matching what the chunker and a
    reader would call "the definition".
    """
    body: list[ast.stmt] = ast.parse(source).body
    node: ast.AST | None = None
    for name in dotted.split("."):
        matches = [
            n for n in body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and n.name == name
            and not _is_overload_stub(n)
        ]
        if not matches:
            raise DatasetError(f"symbol {dotted!r}: no def or class named {name!r}")
        if len(matches) > 1:
            lines = ", ".join(str(n.lineno) for n in matches)
            raise DatasetError(f"symbol {dotted!r}: {name!r} is defined more than once (lines {lines})")
        node = matches[0]
        body = node.body
    start = min([node.lineno, *(d.lineno for d in node.decorator_list)])
    return start, node.end_lineno


def _gold_span(item: dict, repo_root: Path, where: str) -> Span:
    file = item.get("file")
    if not file:
        raise DatasetError(f"{where}: gold item has no 'file'")
    has_symbol, has_lines = "symbol" in item, "lines" in item
    if has_symbol == has_lines:
        raise DatasetError(f"{where}: gold item for {file} needs exactly one of 'symbol' or 'lines'")

    path = repo_root / file
    if not path.is_file():
        raise DatasetError(f"{where}: {file} does not exist in {repo_root}")
    source = path.read_text(encoding="utf-8", errors="replace")
    total = len(source.split("\n"))

    if has_symbol:
        try:
            start, end = resolve_symbol(source, item["symbol"])
        except SyntaxError as e:
            raise DatasetError(f"{where}: cannot parse {file}: {e}") from e
        except DatasetError as e:
            raise DatasetError(f"{where}: {file}: {e}") from e
    else:
        lines = item["lines"]
        if not (isinstance(lines, list) and len(lines) == 2 and all(isinstance(n, int) for n in lines)):
            raise DatasetError(f"{where}: 'lines' must be [start, end], got {lines!r}")
        start, end = lines
        if not 1 <= start <= end <= total:
            raise DatasetError(f"{where}: lines {start}-{end} out of range for {file} ({total} lines)")

    return Span(file, start, end)


def load_dataset(path: Path, repo_root: Path) -> Dataset:
    """Parse and validate a dataset, resolving every gold item to a Span."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("questions"), list):
        raise DatasetError(f"{path.name}: expected a mapping with a 'questions' list")
    for key in ("repo", "project_name"):
        if not raw.get(key):
            raise DatasetError(f"{path.name}: missing '{key}'")

    questions: list[Question] = []
    ids: set[str] = set()
    for i, q in enumerate(raw["questions"], 1):
        qid = q.get("id") or f"#{i}"
        where = f"{path.name} [{qid}]"
        if qid in ids:
            raise DatasetError(f"{where}: duplicate id")
        ids.add(qid)
        if not q.get("question"):
            raise DatasetError(f"{where}: missing 'question'")
        if q.get("type") not in QUESTION_TYPES:
            raise DatasetError(f"{where}: type must be one of {QUESTION_TYPES}, got {q.get('type')!r}")
        if not isinstance(q.get("named"), bool):
            raise DatasetError(f"{where}: 'named' must be true or false")
        if not q.get("gold"):
            raise DatasetError(f"{where}: no gold locations")

        questions.append(Question(
            id=qid,
            question=q["question"].strip(),
            type=q["type"],
            named=q["named"],
            gold=[_gold_span(item, repo_root, where) for item in q["gold"]],
        ))

    return Dataset(
        repo=raw["repo"],
        project_name=raw["project_name"],
        commit=raw.get("commit"),
        questions=questions,
        path=path,
    )


def repo_head(repo_root: Path) -> str | None:
    """The clone's HEAD commit, or None if it isn't a readable git checkout."""
    try:
        out = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None
