"""The pages of the documentation: no line of their text that MyST reads as a comment or as
the start of a list; the page of models, which has a row for every model of the registry
under the heading of its family; the tables of the commands and of the packages, which name
them all; the number of models that the pages give (and the README and the draft of the paper),
rounded below that of the registry; no work listed twice in the references of the theory
notes."""

import re
import runpy
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from morphogen import architecture
from morphogen.cli import COMMANDS
from morphogen.models import get_model, list_models
from morphogen.models.base import FAMILIES

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
#: The comments written on purpose: the markers of the tables that scripts write again
MARKERS = re.compile(r"^% [a-z ]+: (begin|end)$")
#: A count of models in a text ("130 models"), its number and its word maybe on two lines
COUNT = re.compile(r"\b(\d+)\s+models\b")
#: The header of the tables of models of docs/models.md
MODEL_TABLE = "| Model | Description |"
#: The start of an item of a list, and that of an item that can cut a paragraph: a sign, or
#: a number if it is 1
ITEM = re.compile(r"\s*(?:[-+*]|\d+[.)])\s")
SIGN = re.compile(r"\s*(?:[-+]|1[.)])\s+\S")
#: The year of an entry of the references, after its authors: "(1999)", "(2024a)"
YEAR = re.compile(r"\((\d{4}[a-z]?)\)")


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


def _cut(text: str) -> list[int]:
    """The lines of a page (from 1) that start with the sign of an item in the middle of a
    sentence, out of the blocks of code and of the displayed formulas."""
    found, code, formula, before, indented = [], False, False, "", False
    for number, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        indented = line.startswith("    ") and (indented or not before)
        if stripped.startswith(("```", "~~~")):
            code = not code
        elif not code and not indented:
            starts = not before and stripped.startswith("$$")
            sentence = before and not re.search(r"[.:;!?][*)`]*$|\|$", before)
            if not formula and sentence and SIGN.match(line) and not ITEM.match(before):
                found.append(number)
            if starts or formula:
                formula = not (stripped.endswith("$$") and (formula or len(stripped) > 3))
        before = "" if code else stripped
    return found


def test_no_sentence_is_cut_into_a_list():
    """A line of a sentence or of a formula that happens to start with ``+ ``, ``- `` or
    ``1) `` starts a list: the sign goes to the end of the line before."""
    assert _cut("a sum of `a\n+ b`\n\n$$a\n+ b$$\n\n* an item\n- another\n\nThree:\n- one") == [2]
    lost = [
        f"{page.relative_to(DOCS)}:{number}"
        for page in sorted(DOCS.rglob("*.md"))
        for number in _cut(page.read_text(encoding="utf-8"))
    ]
    assert not lost, f"these lines start a list: their sign goes to the line before: {lost}"


def _model_rows() -> list[tuple[str, list[str]]]:
    """The rows of the tables of models of docs/models.md: the heading above each and the
    names in backticks of its first cell, one model or a few that share the row
    (``voronoi``, ``laguerre``)."""
    rows, heading, in_table = [], "", False
    for line in (DOCS / "models.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("### "):
            heading = line[4:]
        if line.startswith(MODEL_TABLE):
            in_table = True
        elif not line.startswith("|"):
            in_table = False
        elif in_table and not line.startswith("|---"):
            rows.append((heading, re.findall(r"`([\w-]+)`", line.split("|")[1])))
    return rows


def test_a_package_documents_what_its_private_modules_hold():
    """The page of a package in the API reference has the fields and the methods of its classes
    and its constants, which no page of a public module holds."""
    pytest.importorskip("sphinx")
    page = runpy.run_path(str(DOCS / "conf.py"))["_package_page"]("morphogen.config", [])
    assert ".. autoclass:: morphogen.config.OutputSpec\n   :members:\n" in page
    assert re.search(
        r"\.\. py:data:: DEFAULT_HAUSDORFF\n   :module: .*\n   :value: .*\n\n   \w", page
    )


def test_every_model_of_the_registry_has_a_row_under_its_family():
    """The headings of the page are the families of the classes, in their order; the shapes
    of Microgen have a heading of their own after them."""
    headings = {name: heading for heading, names in _model_rows() for name in names}
    assert headings.pop("microgen") == "Shapes of Microgen"
    assert list(dict.fromkeys(headings.values())) == list(FAMILIES)
    families = {name: get_model(name).family for name in list_models()}
    wrong = {n: (families[n], h) for n, h in headings.items() if families.get(n, h) != h}
    assert not wrong, f"the family of the class, the heading of the row: {wrong}"


def test_every_model_of_the_registry_has_a_row_of_the_page_of_models():
    rows = [names for _, names in _model_rows()]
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


def test_every_command_has_a_row_of_the_table_of_the_commands():
    text = (DOCS / "configuration.md").read_text(encoding="utf-8")
    named = set(re.findall(r"(?m)^\| `morphogen ([\w-]+)", text))
    missing, others = sorted(set(COMMANDS) - named), sorted(named - set(COMMANDS))
    assert not missing, f"commands without a row of docs/configuration.md: {missing}"
    assert not others, f"rows of docs/configuration.md for no command: {others}"


def test_every_package_has_a_row_of_the_page_of_the_api():
    text = (DOCS / "api.md").read_text(encoding="utf-8")
    named = set(re.findall(r"\[`morphogen\.(\w+)`\]\(api/morphogen\.\1\.rst\)", text))
    out = {"cli", "gui", "kernels"}  # (as the page says)
    packages = {name for name in architecture.packages() if not name.startswith("_")} - out
    missing, others = sorted(packages - named), sorted(named - packages)
    assert not missing, f"packages without a row of docs/api.md: {missing}"
    assert not others, f"rows of docs/api.md for no package: {others}"


def test_the_counts_of_models_are_rounded_below_the_registry():
    """Every "N models" of the pages of the documentation, of the README and of the draft of
    the paper (not in the source archive) is a round number, "more than 130 models", below
    that of the registry by less than 20: the exact number would change with each model, and
    two branches that add one each would agree on a wrong one. A count of some of the models
    is written so that it does not read "N models"."""
    count = len(list_models())
    pages = [ROOT / "README.md", ROOT / "paper" / "paper.md", *sorted(DOCS.rglob("*.md"))]
    wrong = []
    for page in pages:
        if not page.is_file():
            continue
        text = page.read_text(encoding="utf-8")
        for match in COUNT.finditer(text):
            if not 0 <= count - int(match.group(1)) < 20 or int(match.group(1)) % 10:
                line = text.count("\n", 0, match.start()) + 1
                wrong.append(f"{page.relative_to(ROOT)}:{line}: {' '.join(match.group(0).split())}")
    assert not wrong, f"morphoGen has {count} models, more than {(count - 1) // 10 * 10}: {wrong}"


def _references(page: Path) -> list[tuple[int, str]]:
    """The entries of the list of a page, each with the number of its first line and its text on
    one line."""
    entries, entry = [], None
    for number, line in enumerate(page.read_text(encoding="utf-8").splitlines(), 1):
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
    """Each theory note adds its references to the list that all share, so a work that two notes
    cite can be listed twice, the second time perhaps with other punctuation or its journal
    written in full. Two works of the same authors and year whose titles are the same up to the
    first italics are told apart by a letter after the year (2024a, 2024b)."""
    page = DOCS / "theory" / "references.md"
    entries = _references(page)
    assert entries, f"no references found in {page.relative_to(ROOT)}"
    works = defaultdict(list)
    for number, entry in entries:
        works[_work(entry)].append(f"{page.relative_to(ROOT)}:{number}: {entry[:70]}")
    twice = [copies for copies in works.values() if len(copies) > 1]
    assert not twice, f"works listed twice in the references of the theory notes: {twice}"
