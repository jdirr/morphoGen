"""The pages of the documentation: no line of their text that MyST reads as a comment; the
number of models they give (and the README and the draft of the paper), that of the page of
models, which has a row for every model of the registry; no work listed twice in the
references of the theory notes; the descriptions of the attributes left whole in the API
reference."""

import re
import runpy
import unicodedata
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import pytest

from morphogen.models import list_models

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
#: The comments written on purpose: the markers of the tables that scripts write again
MARKERS = re.compile(r"^% [a-z ]+: (begin|end)$")
#: A count of models in a text ("139 models"), its number and its word maybe on two lines
COUNT = re.compile(r"\b(\d+)\s+models\b")
#: The header of the tables of models of docs/models.md
MODEL_TABLE = "| Model | Description |"
#: The year of an entry of the references, after its authors: "(1999)", "(2024a)"
YEAR = re.compile(r"\((\d{4}[a-z]?)\)")
#: The kinds of objects whose documentation napoleon reads as ``type: description``
ATTRIBUTES = ("attribute", "data", "property")
#: First lines with a colon that start with no type: some with a word alone, which a type can be
SENTENCES = (
    "The paths computed: by the number of their start and their angle from its direction",
    "Subgrains: the method that gives their exact cells",
    "``L_A``: the length of the boundary per unit area",
    "None: no limit",
    "The sides of the box, in a ratio of 2:1",
)
#: First lines that start with a type, and this type
TYPED = {
    "float: the largest load": "float",
    "dict[str, float]: the largest load of each test": "dict[str, float]",
    "numpy.ndarray | None: the loads (None: not computed)": "numpy.ndarray | None",
}


def test_no_line_of_text_starts_with_a_per_cent_sign():
    """MyST reads a line that starts with ``%`` as a comment and leaves it out of the page:
    a number cut from its per cent sign at the end of the line above takes the whole next
    line with it."""
    lost = []
    for page in sorted(DOCS.rglob("*.md")):
        in_code = False
        for number, line in enumerate(page.read_text(encoding="utf-8").splitlines(), 1):
            text = line.strip()
            if text.startswith(("```", "~~~")):
                in_code = not in_code
            elif not in_code and text.startswith("%") and not MARKERS.match(text):
                lost.append(f"{page.relative_to(DOCS)}:{number}: {text[:60]}")
    assert not lost, lost


def _model_rows() -> list[list[str]]:
    """The rows of the tables of models of docs/models.md: the names in backticks of the
    first cell of each, one model or a few that share the row (``voronoi``, ``laguerre``)."""
    rows, in_table = [], False
    for line in (DOCS / "models.md").read_text(encoding="utf-8").splitlines():
        if line.startswith(MODEL_TABLE):
            in_table = True
        elif not line.startswith("|"):
            in_table = False
        elif in_table and not line.startswith("|---"):
            rows.append(re.findall(r"`([\w-]+)`", line.split("|")[1]))
    return rows


def test_every_model_of_the_registry_has_a_row_of_the_page_of_models():
    rows = _model_rows()
    named = Counter(name for row in rows for name in row)
    registry = set(list_models())
    assert all(rows), "rows of the tables of models with no model's name"
    assert not registry - set(named), (
        f"models without a row of docs/models.md: {sorted(registry - set(named))}"
    )
    assert not set(named) - registry, (
        f"rows of docs/models.md for no model of the registry: {sorted(set(named) - registry)}"
    )
    assert not [n for n, k in named.items() if k > 1], "models with two rows of docs/models.md"


def test_the_counts_of_models_are_those_of_the_page_of_models():
    """Every "N models" of the pages of the documentation, of the README and of the draft of
    the paper (not in the source archive) is the number of rows of the page of models: one
    less than the registry while ``voronoi`` and ``laguerre`` share a row. A count of some of
    the models is written so that it does not read "N models"."""
    expected = len(_model_rows())
    pages = [ROOT / "README.md", ROOT / "paper" / "paper.md", *sorted(DOCS.rglob("*.md"))]
    wrong = []
    for page in pages:
        if not page.is_file():
            continue
        text = page.read_text(encoding="utf-8")
        for match in COUNT.finditer(text):
            if int(match.group(1)) != expected:
                line = text.count("\n", 0, match.start()) + 1
                wrong.append(f"{page.relative_to(ROOT)}:{line}: {' '.join(match.group(0).split())}")
    assert not wrong, f"docs/models.md describes {expected} models: {wrong}"


def _references(page: Path) -> list[tuple[int, str]]:
    """The entries of the list "## References" of a page, each with the number of its first
    line and its text on one line."""
    lines = page.read_text(encoding="utf-8").splitlines()
    start = lines.index("## References")
    entries, entry = [], None
    for number, line in enumerate(lines[start + 1 :], start + 2):
        if line.startswith("#"):
            break
        if line.startswith("* "):
            entry = [number, line[2:].strip()]
            entries.append(entry)
        elif entry is not None and line.startswith("  "):
            entry[1] += " " + line.strip()
        else:
            entry = None
    return [(number, text) for number, text in entries]


def _letters(text: str) -> str:
    """The letters and digits of a text, in lower case and without their accents."""
    return "".join(c for c in unicodedata.normalize("NFKD", text.casefold()) if c.isalnum())


def _work(entry: str) -> tuple[str, ...]:
    """What tells a work of the references from another: its year and the letters and digits
    of its authors and of its title, the text up to the journal in italics (or the title of a
    book, in italics). Two copies of a work share it when their punctuation, their journal or
    their publisher are written otherwise. An entry with no year is told by all its letters
    and digits."""
    year = YEAR.search(entry)
    if year is None:
        return (_letters(entry),)
    rest = entry[year.end() :].lstrip(". ")
    title = rest.split("*")[1] if rest.startswith("*") else rest.split("*")[0]
    return _letters(entry[: year.start()]), year.group(1), _letters(title)


def test_no_work_is_listed_twice_in_the_references_of_the_theory_notes():
    """Each section of the theory notes adds its references to the list that ends them, so a
    work that two sections cite can be listed twice, the second time perhaps with other
    punctuation or its journal written in full. Two works of the same authors and year whose
    titles are the same up to the first italics are told apart by a letter after the year
    (2024a, 2024b)."""
    entries = _references(DOCS / "theory.md")
    assert entries, "no references found at the end of docs/theory.md"
    works = defaultdict(list)
    for number, entry in entries:
        works[_work(entry)].append(f"docs/theory.md:{number}: {entry[:70]}")
    twice = [copies for copies in works.values() if len(copies) > 1]
    assert not twice, f"works listed twice in the references of the theory notes: {twice}"


@cache
def _docstring_handler():
    """The function that docs/conf.py connects to the event of autodoc for each docstring. It
    has to run before that of napoleon, connected with the default priority."""
    connected, default = [], 500

    def connect(event, handler, priority=default):
        if event == "autodoc-process-docstring":
            connected.append((priority, handler))

    runpy.run_path(str(DOCS / "conf.py"))["setup"](SimpleNamespace(connect=connect))
    [(priority, handler)] = connected
    assert priority < default
    return handler


def _handled(kind: str, *lines: str) -> list[str]:
    """The lines of the documentation of an object, as docs/conf.py hands them to napoleon."""
    handed = list(lines)
    _docstring_handler()(None, kind, "module.name", None, None, handed)
    return handed


def test_the_site_puts_an_empty_comment_before_a_sentence_with_a_colon():
    for kind in ATTRIBUTES:
        for first in SENTENCES:
            assert _handled(kind, first, "on two lines") == ["..", "", first, "on two lines"]
        for first in (*TYPED, "The paths computed"):
            assert _handled(kind, first, "on two lines: yes") == [first, "on two lines: yes"]
        assert _handled(kind) == []
    assert _handled("function", SENTENCES[0]) == [SENTENCES[0]]


def test_napoleon_cuts_the_description_of_an_attribute_after_a_type_alone():
    """The text of an attribute as it goes into its page, through napoleon: whole, but for the
    type that it starts with. An empty line before the text would not do: napoleon skips it."""
    napoleon = pytest.importorskip("sphinx.ext.napoleon")
    config = napoleon.Config(napoleon_google_docstring=False)

    def page(kind, *lines):
        lines = _handled(kind, *lines)
        return napoleon.NumpyDocstring(lines, config, what=kind, name="module.name").lines()

    for kind in ATTRIBUTES:
        for first in SENTENCES:
            assert page(kind, first, "on two lines") == ["..", "", first, "on two lines"]
        for first, name in TYPED.items():
            rest = first.removeprefix(f"{name}: ")
            assert page(kind, first, "on two lines") == [rest, "on two lines", "", f":type: {name}"]
