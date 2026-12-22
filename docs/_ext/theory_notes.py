"""The numbers that cite the theory notes (``docs/theory/<theme>/NNN-<name>.md``) made links:
``§46`` opens note 46, in every page and in the docstrings.

A page may have numbered sections of its own (``## 3. ...``): there, the numbers up to its
last section are its own, unless they follow a mention of the notes (``[theory
notes](theory.md), §3 and §5``; ``theory.md §3``). Left alone everywhere: the sections of a
cited work, which the year of the work comes before (``Jeulin 2021, §6``) or which have several
numbers (``§6.8.1``), those of another page (``[laminates](laminates.md), §4``) and the text of
a link. A number without a note is a warning, which the build of the
continuous integration takes for an error.
"""

import re
from pathlib import Path

from docutils import nodes
from sphinx.transforms.post_transforms import SphinxPostTransform
from sphinx.util import logging

logger = logging.getLogger(__name__)

#: ``§46``, neither ``§6.8`` nor the first digits of a longer number
NUMBER = re.compile(r"§\s?(\d+)(?!\d|\.\d)")
#: Numbers one after the other, from the start of a text: ``, §46 and §47``, ``(§229 to §231``
RUN = re.compile(rf"[\s,(]*{NUMBER.pattern}(?:(?:,|\s|and\b|or\b|to\b|–|-)*{NUMBER.pattern})*")
#: The notes named in a text
MENTION = re.compile(r"\btheory(?:\.md|\s+notes?)?", re.IGNORECASE)
#: What comes before the section of a cited work, or of the specification
CITATION = re.compile(r"(?:\b\d{4}[a-z]?|\bspecification)\)?[\s,(:]*$")


def notes_of(srcdir) -> dict[int, str]:
    """The document of each note, by its number (the first digits of its file name)."""
    found: dict[int, str] = {}
    for path in sorted(Path(srcdir, "theory").glob("*/[0-9]*.md")):
        number = int(path.name.split("-")[0])
        document = path.relative_to(srcdir).with_suffix("").as_posix()
        if number in found:
            logger.warning("two theory notes %d: %s and %s", number, found[number], document)
        found[number] = document
    return found


def cited(text: str, own: int = 0, after: str = "") -> list[tuple[int, int, int]]:
    """The notes that ``text`` cites: the start, the end and the number of each. ``own`` is the
    last numbered section of the page; ``after`` tells what the text follows: ``"theory"`` (a
    link to the notes), ``"page"`` (a link to another page) or nothing."""
    mentioned = [m.end() for m in MENTION.finditer(text)] + ([0] if after == "theory" else [])
    explicit = [run.span() for start in mentioned if (run := RUN.match(text, start))]
    other = RUN.match(text).end() if after == "page" and RUN.match(text) else 0
    found = []
    for match in NUMBER.finditer(text):
        number, start = int(match.group(1)), match.start()
        if any(first <= start < last for first, last in explicit) or (
            number > own and start >= other and not CITATION.search(text[:start])
        ):
            found.append((start, match.end(), number))
    return found


class LinkedNumbers(SphinxPostTransform):
    """The numbers of the notes in the text of a page, made links."""

    default_priority = 700  # once the references of the page are resolved

    def run(self, **kwargs) -> None:
        own = 0
        if not self.env.docname.startswith("theory/"):  # there, only the title has a number
            titles = [title.astext() for title in self.document.findall(nodes.title)]
            own = max((int(t.split(".")[0]) for t in titles if re.match(r"\d+\.\s", t)), default=0)
        for block in list(self.document.findall(nodes.TextElement)):
            if any(isinstance(child, nodes.Text) and "§" in child for child in block.children):
                if not within(block, (nodes.title, nodes.literal_block, nodes.reference)):
                    self.link(block, own)

    def link(self, block, own: int) -> None:
        children, after = [], ""
        for child in joined(block.children):
            if not isinstance(child, nodes.Text):
                children.append(child)
                after = self.kind(child)
                continue
            text, end = str(child), 0
            for start, stop, number in cited(text, own, after):
                target = self.env.theory_notes.get(number)
                if target is None:
                    logger.warning("no theory note %d", number, location=block, type="theory")
                    continue
                children += [nodes.Text(text[end:start]), self.reference(text[start:stop], target)]
                end = stop
            children.append(nodes.Text(text[end:]))
            after = ""
        block.children = []
        block.extend(child for child in children if not isinstance(child, nodes.Text) or child)

    def kind(self, node) -> str:
        """What a text follows: a mention of the notes, a link to another page, neither."""
        if isinstance(node, (nodes.reference, nodes.literal)) and MENTION.search(node.astext()):
            return "theory"
        note = isinstance(node, nodes.reference) and re.search(
            r"(^|/)\d{3}-", node.get("refuri", "")
        )
        return "page" if isinstance(node, nodes.reference) and not note else ""

    def reference(self, text: str, target: str) -> nodes.reference:
        uri = self.app.builder.get_relative_uri(self.env.docname, target)
        title = self.env.titles[target].astext()
        return nodes.reference("", text, internal=True, refuri=uri, reftitle=title)


def within(node, kinds) -> bool:
    """Whether a node or one that holds it is of some ``kinds``."""
    while node is not None and not isinstance(node, kinds):
        node = node.parent
    return node is not None


def joined(children) -> list:
    """The nodes of a block, its consecutive texts in one (MyST cuts them at each line)."""
    out: list = []
    for child in children:
        if out and isinstance(child, nodes.Text) and isinstance(out[-1], nodes.Text):
            out[-1] = nodes.Text(str(out[-1]) + str(child))
        else:
            out.append(child)
    return out


def find_notes(app) -> None:
    app.env.theory_notes = notes_of(app.srcdir)


def setup(app):
    app.connect("builder-inited", find_notes)
    app.add_post_transform(LinkedNumbers)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
