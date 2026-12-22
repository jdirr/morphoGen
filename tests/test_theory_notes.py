"""The theory notes, a page each in docs/theory/<theme>/ (CONTRIBUTING.md, *Branches side by
side*): the first ones keep their number, no other takes one, and every number that the code
and the pages cite is that of a note."""

import re
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
#: The last number given to a note: the notes written since have a name only
LAST = 337
#: The numbers that follow a mention of the notes: "theory.md §46 and §47", "[theory
#: notes](theory.md) §9, §13"
CITED = re.compile(
    r"\btheory(?:\.md|\s+notes?\b)[`\])(,]*(?:theory\.md\))?[`),\s]*"
    r"((?:§\d+(?!\.?\d)(?:,|\s|and\b|to\b|–|#)*)+)"
)


@pytest.fixture(scope="module")
def notes() -> dict[Path, str]:
    """The title of each note, by its path."""
    paths = [p for p in sorted(DOCS.glob("theory/*/*.md")) if p.name != "index.md"]
    return {p: p.read_text(encoding="utf-8").split("\n", 1)[0] for p in paths}


def numbered(notes: dict[Path, str]) -> dict[Path, int]:
    return {p: int(p.name.split("-")[0]) for p in notes if p.name[0].isdigit()}


def test_the_page_of_the_notes_is_a_list_of_themes():
    page = (DOCS / "theory.md").read_text(encoding="utf-8")
    assert not re.search(r"(?m)^## ", page), (
        "docs/theory.md lists the notes: write a new one in docs/theory/<theme>/<a few "
        "words>.md, without a number (CONTRIBUTING.md)"
    )
    themes = [p.parent for p in sorted(DOCS.glob("theory/*/index.md"))]
    assert themes and {p for p in DOCS.glob("theory/*") if p.is_dir()} == set(themes)
    for theme in themes:
        assert f"theory/{theme.name}/index\n" in page
        text = (theme / "index.md").read_text(encoding="utf-8")
        assert re.fullmatch(r"# .+\n\n```\{toctree\}\n:maxdepth: 1\n:glob:\n\n\*\n```\n", text)


def test_the_numbers_of_the_notes_are_those_of_their_titles_and_no_other_is_given(notes):
    numbers = numbered(notes)
    assert [n for n, k in Counter(numbers.values()).items() if k > 1] == []
    for path, title in notes.items():
        assert title.startswith("# "), path
        if path in numbers:
            assert re.match(rf"# {numbers[path]}\. ", title) and path.name[3] == "-", path
        else:
            assert not re.match(r"# \d+\. ", title), path
            assert re.fullmatch(r"[a-z]+[a-z0-9]*(-[a-z0-9]+)*\.md", path.name), path
    late = [p.name for p, n in numbers.items() if n > LAST]
    assert not late, f"a new note takes no number, only a name (CONTRIBUTING.md): {late}"


def test_the_notes_cited_exist(notes):
    known = set(numbered(notes).values())
    sources = [
        *(ROOT / "src").rglob("*.py"),
        *(ROOT / "tests").glob("*.py"),
        *(ROOT / "changes").glob("*.md"),
        *(p for p in DOCS.rglob("*.md")),
    ]
    missing = []
    for path in sources:
        text = path.read_text(encoding="utf-8")
        for run in CITED.finditer(text):
            missing += [
                f"{path.relative_to(ROOT)}: §{n}"
                for n in re.findall(r"§(\d+)", run.group(1))
                if int(n) not in known
            ]
        missing += [
            f"{path.relative_to(ROOT)}: {name}"
            for name in re.findall(r"\bdocs/(theory/[\w-]+/[\w-]+\.md)", text)
            if not (DOCS / name).is_file()
        ]
    assert not missing, f"cited, but no such note: {missing}"


def test_the_links_of_the_notes_have_a_target():
    lost = [
        f"{path.relative_to(DOCS)}: {target}"
        for path in sorted(DOCS.glob("theory/**/*.md"))
        for target in re.findall(r"\]\((\.\.?/[^)#\s]+)", path.read_text(encoding="utf-8"))
        if not (path.parent / target).exists()
    ]
    assert not lost, lost
