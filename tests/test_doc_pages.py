"""The pages of the documentation: no line of their text that MyST reads as a comment."""

import re
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"
#: The comments written on purpose: the markers of the tables that scripts write again
MARKERS = re.compile(r"^% [a-z ]+: (begin|end)$")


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
