"""The pages of the documentation: no line of their text that MyST reads as a comment; the
number of models they give (and the README and the draft of the paper), that of the page of
models, which has a row for every model of the registry."""

import re
from collections import Counter
from pathlib import Path

from morphogen.models import list_models

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
#: The comments written on purpose: the markers of the tables that scripts write again
MARKERS = re.compile(r"^% [a-z ]+: (begin|end)$")
#: A count of models in a text ("139 models"), its number and its word maybe on two lines
COUNT = re.compile(r"\b(\d+)\s+models\b")
#: The header of the tables of models of docs/models.md
MODEL_TABLE = "| Model | Description |"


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
