"""Unit tests for the eval harness: span scoring, citation parsing, dataset loading."""
import textwrap

import pytest

from evals.dataset import DatasetError, load_dataset, resolve_symbol
from evals.metrics import (
    Citation,
    Span,
    check_citations,
    first_file_hit_rank,
    first_hit_rank,
    is_covered,
    parse_citations,
    resolve_path,
    retrieval_scores,
    seen_spans,
)

GOLD = [Span("src/a.py", 40, 60)]


class TestRetrievalScoring:
    def test_overlap_needs_same_file_and_shared_line(self):
        assert Span("src/a.py", 60, 70).overlaps(GOLD[0])
        assert not Span("src/a.py", 61, 70).overlaps(GOLD[0])
        assert not Span("src/b.py", 40, 60).overlaps(GOLD[0])

    def test_first_hit_rank(self):
        results = [Span("src/b.py", 1, 9), Span("src/a.py", 1, 10), Span("src/a.py", 50, 55)]
        assert first_hit_rank(results, GOLD) == 3
        assert first_file_hit_rank(results, GOLD) == 2
        assert first_hit_rank(results[:2], GOLD) is None

    def test_scores(self):
        assert retrieval_scores(3, [1, 3, 5]) == {"hit@1": 0.0, "hit@3": 1.0, "hit@5": 1.0, "rr": 1 / 3}
        assert retrieval_scores(None, [1, 5]) == {"hit@1": 0.0, "hit@5": 0.0, "rr": 0.0}


class TestParseCitations:
    @pytest.mark.parametrize("text, expected", [
        ("see `src/a.py:42-58`", Citation("src/a.py", 42, 58)),
        ("see src/a.py:42", Citation("src/a.py", 42, 42)),
        ("see src/a.py:L42-L58", Citation("src/a.py", 42, 58)),
        ("see src/a.py#L42-L58", Citation("src/a.py", 42, 58)),
        ("see signer.py:42–58", Citation("signer.py", 42, 58)),
        ("in `src/a.py` (lines 42-58)", Citation("src/a.py", 42, 58)),
        ("src/a.py, line 7", Citation("src/a.py", 7, 7)),
        ("lines 42 to 58 of `src/a.py`", Citation("src/a.py", 42, 58)),
        ("[signer.py:42-58](signer.py)", Citation("signer.py", 42, 58)),
    ])
    def test_formats(self, text, expected):
        assert parse_citations(text) == [expected]

    def test_comma_list_of_ranges(self):
        assert parse_citations("(`signer.py:54, 120-122`)") == [
            Citation("signer.py", 54, 54), Citation("signer.py", 120, 122),
        ]
        # a following citation of another file is not swallowed as a range
        assert parse_citations("a.py:3, b.py:4") == [Citation("a.py", 3, 3), Citation("b.py", 4, 4)]
        # nor is a number that starts a decimal or a word
        assert parse_citations("a.py:3, 2.5x faster") == [Citation("a.py", 3, 3)]

    def test_ignores_hosts_and_dotted_names(self):
        text = "Runs on localhost:8000 and 127.0.0.1:5173; calls hmac.compare_digest."
        assert parse_citations(text) == []

    def test_dedupes_in_order(self):
        text = "a.py:1-2, then b.py:5, then a.py:1-2 again"
        assert parse_citations(text) == [Citation("a.py", 1, 2), Citation("b.py", 5, 5)]


class TestResolvePath:
    FILES = {"src/pkg/signer.py", "src/pkg/__init__.py", "tests/__init__.py"}

    def test_exact_and_suffix(self):
        assert resolve_path("src/pkg/signer.py", self.FILES) == "src/pkg/signer.py"
        assert resolve_path("signer.py", self.FILES) == "src/pkg/signer.py"
        assert resolve_path("./pkg/signer.py", self.FILES) == "src/pkg/signer.py"
        assert resolve_path("src\\pkg\\signer.py", self.FILES) == "src/pkg/signer.py"

    def test_ambiguous_or_missing(self):
        assert resolve_path("__init__.py", self.FILES) is None
        assert resolve_path("auth.py", self.FILES) is None


class TestGrounding:
    def test_seen_spans_from_tool_headers(self):
        search = "### [1] src/a.py:40-71 — Signer.sign\n```python\n...\n```\n\n### [2] b.py:1-9\n"
        assert seen_spans("search_codebase", search) == [Span("src/a.py", 40, 71), Span("b.py", 1, 9)]
        read = "src/a.py (lines 1-120 of 266)\n1\timport x"
        assert seen_spans("read_file", read) == [Span("src/a.py", 1, 120)]
        assert seen_spans("list_files", "src/\na.py") == []

    def test_coverage_needs_every_line(self):
        seen = [Span("a.py", 10, 20), Span("a.py", 21, 30), Span("a.py", 40, 50)]
        assert is_covered(Span("a.py", 12, 28), seen)       # spans two adjacent blocks
        assert not is_covered(Span("a.py", 25, 45), seen)   # crosses the 31-39 gap
        assert not is_covered(Span("b.py", 12, 14), seen)

    def test_coverage_skips_blank_separator_lines(self):
        """Two definitions shown as separate chunks, cited as one range."""
        seen = [Span("a.py", 36, 57), Span("a.py", 60, 63)]
        assert is_covered(Span("a.py", 36, 63), seen, blank={58, 59})
        assert not is_covered(Span("a.py", 36, 63), seen, blank={58})
        assert is_covered(Span("a.py", 58, 63), seen, blank={58, 59})   # starts on a blank line
        assert is_covered(Span("a.py", 60, 65), seen, blank={64, 65})   # ends on blank lines

    def test_check_citations(self):
        file_lines = {"src/a.py": ["x"] * 100, "src/b.py": ["x"] * 10}
        seen = [Span("src/a.py", 30, 70)]
        checks = check_citations(
            [Citation("a.py", 45, 50),      # valid, grounded, on gold
             Citation("a.py", 65, 80),      # valid, partly unseen, overlaps gold
             Citation("b.py", 5, 20),       # past the end of the file
             Citation("c.py", 1, 2)],       # no such file
            file_lines, seen, GOLD,
        )
        assert [(c.valid, c.grounded, c.on_gold) for c in checks] == [
            (True, True, True), (True, False, False), (False, False, False), (False, False, False),
        ]
        assert checks[3].span is None


SOURCE = textwrap.dedent('''\
    import typing as t

    class Serializer:
        @t.overload
        def __init__(self, x: int) -> None: ...
        @t.overload
        def __init__(self, x: str) -> None: ...
        def __init__(self, x):
            self.x = x

        @staticmethod
        def dumps(obj):
            return str(obj)

    def helper():
        pass

    def helper():
        pass
''')


class TestResolveSymbol:
    def test_skips_overload_stubs(self):
        assert resolve_symbol(SOURCE, "Serializer.__init__") == (8, 9)

    def test_range_starts_at_decorator(self):
        assert resolve_symbol(SOURCE, "Serializer.dumps") == (11, 13)
        assert resolve_symbol(SOURCE, "Serializer") == (3, 13)

    def test_missing_and_duplicate(self):
        with pytest.raises(DatasetError, match="no def or class"):
            resolve_symbol(SOURCE, "Serializer.loads")
        with pytest.raises(DatasetError, match="more than once"):
            resolve_symbol(SOURCE, "helper")


class TestLoadDataset:
    def _write(self, tmp_path, questions: str):
        (tmp_path / "repo").mkdir()
        (tmp_path / "repo" / "mod.py").write_text(SOURCE, encoding="utf-8")
        path = tmp_path / "ds.yaml"
        path.write_text(
            "repo: me/repo\nproject_name: repo\ncommit: abc\nquestions:\n" + textwrap.indent(questions, "  "),
            encoding="utf-8",
        )
        return path, tmp_path / "repo"

    def test_resolves_symbol_and_lines(self, tmp_path):
        path, root = self._write(tmp_path, textwrap.dedent('''\
            - id: q1
              question: How does dumps work?
              type: explain
              named: true
              gold:
                - {file: mod.py, symbol: Serializer.dumps}
                - {file: mod.py, lines: [15, 16]}
        '''))
        ds = load_dataset(path, root)
        assert ds.project_name == "repo"
        assert ds.questions[0].gold == [Span("mod.py", 11, 13), Span("mod.py", 15, 16)]

    @pytest.mark.parametrize("gold, error", [
        ("{file: mod.py}", "exactly one of"),
        ("{file: mod.py, symbol: helper2, lines: [1, 2]}", "exactly one of"),
        ("{file: nope.py, lines: [1, 2]}", "does not exist"),
        ("{file: mod.py, lines: [5, 999]}", "out of range"),
        ("{file: mod.py, symbol: Missing}", "no def or class"),
    ])
    def test_rejects_bad_gold(self, tmp_path, gold, error):
        path, root = self._write(tmp_path, textwrap.dedent(f'''\
            - id: q1
              question: Q?
              type: lookup
              named: false
              gold:
                - {gold}
        '''))
        with pytest.raises(DatasetError, match=error):
            load_dataset(path, root)

    def test_rejects_bad_type_and_duplicate_ids(self, tmp_path):
        q = "- {id: q1, question: 'Q?', type: %s, named: true, gold: [{file: mod.py, lines: [1, 1]}]}\n"
        path, root = self._write(tmp_path, q % "trivia")
        with pytest.raises(DatasetError, match="type must be"):
            load_dataset(path, root)
        path.write_text(path.read_text().replace("trivia", "lookup") + "  " + q % "lookup", encoding="utf-8")
        with pytest.raises(DatasetError, match="duplicate id"):
            load_dataset(path, root)


@pytest.mark.parametrize("name", ["itsdangerous", "micrograd"])
def test_shipped_datasets_are_well_formed(name):
    """The real datasets parse and their gold points at .py files.

    Symbol resolution needs the clone on disk, so that part only runs when the
    repository has been cloned locally.
    """
    import yaml
    from evals.dataset import DATASETS_DIR

    raw = yaml.safe_load((DATASETS_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
    assert raw["project_name"] == name
    ids = [q["id"] for q in raw["questions"]]
    assert len(ids) == len(set(ids)) >= 15
    assert all(g["file"].endswith(".py") for q in raw["questions"] for g in q["gold"])
