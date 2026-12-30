"""The pages of the documentation: no line of their text that MyST reads as a comment; the
number of models they give (and the README and the draft of the paper), that of the page of
models, which has a row for every model of the registry; no work listed twice in the
references of the theory notes; the descriptions of the attributes left whole in the API
reference, and the objects that they name linked; the full names of the references in the
docstrings, those of objects that exist."""

import inspect
import pkgutil
import re
import runpy
import subprocess
import sys
import unicodedata
from collections import Counter, defaultdict
from functools import cache
from importlib import import_module
from operator import itemgetter
from pathlib import Path
from types import SimpleNamespace

import pytest

from morphogen._public import public_modules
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
#: The kinds of objects of the API reference
KINDS = ("module", "class", "exception", "function", "method", *ATTRIBUTES)
#: A reference to a Python object, and its text
REFERENCE = re.compile(r":(?:py:)?(?:attr|class|const|data|exc|func|meth|mod|obj|type):`([^`]+)`")
#: A reference to a constant, and its name
CONSTANT = re.compile(r":data:`(?:[^`<]*<)?~?([\w.]+)>?`")
#: The description of a constant, the comment above it, and its name (those of a few on a line)
DESCRIBED = re.compile(r"^((?:#:.*\n)+)(\w+(?:, \w+)*)(?:: .+)? = ", re.MULTILINE)
#: Texts whose references have a name that the end of a line cuts, and with this name in one piece
CUT = {
    "the :class:`~morphogen.mesh.\ntetra.TetMesh` cut": (
        "the :class:`~morphogen.mesh.tetra.TetMesh` cut"
    ),
    "* its :py:mod:`morphogen.\n  mesh.\n  tetra` and more\n  text": (
        "* its :py:mod:`morphogen.mesh.tetra` and more\n  text"
    ),
    ":func:`to\nmesh <morphogen.mesh\n.tetra.conforming_mesh>`": (
        ":func:`to\nmesh <morphogen.mesh.tetra.conforming_mesh>`"
    ),
    "a mesh (:func:`\n    conforming_mesh`)": "a mesh (:func:`conforming_mesh`)",
}
#: Texts to leave as they are: titles on two lines, literals, a role that names no object
WHOLE = (
    ":meth:`TetMesh.cut\n<morphogen.mesh.tetra.TetMesh.cut>`",
    ":class:`the cells.\nTheir mesh <morphogen.mesh.tetra.TetMesh>`",
    "written ``:class:`~morphogen.mesh.\ntetra.TetMesh```",
    "``:mod:``, :mod:`morphogen.mesh`. ``a.\nb``",
    ":math:`a.\nb`",
)
#: A package that exports a class and a function, whose summaries name objects by their short
#: names in the module ``crack``. Other objects have the same names: this module in the package,
#: a function ``grown`` there, a function ``width`` in the module, a field ``crack`` in the class
CRACKS = {
    "__init__.py": '''"""Cracks."""

from cracks.crack import Crack, crack

__all__ = ["Crack", "crack", "grown"]


def grown():
    """Not the method."""
''',
    "crack.py": '''"""One crack."""

import cracks

KINDS = ("sharp", "blunt")  #: The kinds of cracks


class Front:
    """The end of a crack."""

    @property
    def width(self):
        """Its width."""


class Crack(Front):
    """What :func:`crack` gives, one of the :data:`KINDS`: its :attr:`length`, its :attr:`width`,
    its :attr:`path`, and longer by :meth:`grown`, not ``:meth:`grown```."""

    length: float  #: Its length
    crack: int

    def __init__(self):
        self.path = []  #: Its points

    def grown(self):
        """The crack, longer."""


def crack():
    """A :class:`.Crack` of :mod:`cracks`, to grow by :meth:`Crack.grown` or
    :meth:`~Crack.grown`, or a :class:`ValueError`."""


def width():
    """Not the property."""
''',
}
#: What the references of these summaries display, in their order, and the objects that they name
NAMED = [
    ("crack()", "cracks.crack.crack"),
    ("KINDS", "cracks.crack.KINDS"),
    ("length", "cracks.crack.Crack.length"),
    ("width", "cracks.crack.Front.width"),
    # Python 3.12 does not tell the attributes that the methods of a class set
    ("path", "cracks.crack.Crack.path" if sys.version_info >= (3, 13) else ""),
    ("grown()", "cracks.crack.Crack.grown"),
    ("Crack", "cracks.crack.Crack"),
    ("cracks", "cracks"),
    ("Crack.grown()", "cracks.crack.Crack.grown"),
    ("grown()", "cracks.crack.Crack.grown"),
    ("ValueError", ""),
]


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
def _conf() -> dict:
    """What docs/conf.py defines."""
    return runpy.run_path(str(DOCS / "conf.py"))


@cache
def _handlers(event: str) -> list:
    """The functions that docs/conf.py connects to an event of Sphinx, each after its priority
    (500 by default), in the order in which they run."""
    connected = []

    def connect(name, handler, priority=500):
        if name == event:
            connected.append((priority, handler))

    _conf()["setup"](SimpleNamespace(connect=connect))
    return sorted(connected, key=itemgetter(0))


def _handled(kind: str, *lines: str) -> list[str]:
    """The lines of the documentation of an object, as docs/conf.py hands them to napoleon,
    whose function has the default priority."""
    handed = list(lines)
    for priority, handler in _handlers("autodoc-process-docstring"):
        assert priority < 500
        handler(None, kind, "module.name", None, None, handed)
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


def test_the_site_joins_the_names_that_the_end_of_a_line_cuts():
    """In the documentation of every kind of object, and in its summary in the page of a
    package that exports it, on one line."""
    for text, joined in {**CUT, **{whole: whole for whole in WHOLE}}.items():
        for kind in KINDS:
            handed = "\n".join(_handled(kind, *text.split("\n")))
            assert handed.removeprefix("..\n\n") == joined, kind
        documented = type("Documented", (), {"__doc__": f"{text}\n\nThe rest."})
        assert _conf()["_summary"](documented) == " ".join(joined.split())


@cache
def _package_references() -> list[tuple[str, str]]:
    """The references to Python objects in the docstrings of the package, as the site reads them:
    each after its file, and the name that it gives."""
    references = []
    for path in sorted((ROOT / "src" / "morphogen").rglob("*.py")):
        # the comments that document an attribute go on, on the next line, after "#:"
        text = re.sub(r"\n *#: ?", "\n", path.read_text(encoding="utf-8"))
        for reference in REFERENCE.finditer(_conf()["join_references"](text)):
            name = reference.group(1).rpartition("<")[2].rstrip(">").lstrip("~")
            references.append((f"{path.relative_to(ROOT)}: {reference.group()}", name))
    return references


def test_no_name_of_a_reference_of_the_package_is_left_cut():
    """Sphinx tells nothing of a name cut by the end of a line: it makes a space of it, finds no
    such object and prints it without a link."""
    cut = [reference for reference, name in _package_references() if re.search(r"\s", name)]
    assert not cut, cut


def _names_an_object(name: str) -> bool:
    """Whether a full name is that of an object, or of an attribute that the instances of a class
    have and the class itself has not: a field without a default, or ``self.name`` in its
    methods."""
    try:
        pkgutil.resolve_name(name)
    except ValueError:  # not written as a name
        return False
    except AttributeError as missing:
        owner, attribute = missing.obj, missing.name
        if not inspect.isclass(owner):
            return False
        if attribute in getattr(owner, "__dataclass_fields__", ()):
            return True
        classes = (c for c in owner.__mro__ if c.__module__.startswith("morphogen."))
        return any(re.search(rf"\bself\.{attribute}\b", inspect.getsource(c)) for c in classes)
    return True


def test_a_name_of_nothing_is_told_from_that_of_an_attribute_of_instances():
    materials = "morphogen.homogenization.materials"
    for name in (
        materials,
        f"{materials}.Material.young",
        "morphogen.homogenization.Material",  # through a package that exports it
        "morphogen.homogenization.harmonic.HarmonicResponse.tensors",  # a field without a default
        "morphogen.iga.geometry.Multipatch.lattice",  # set by __init__
    ):
        assert _names_an_object(name), name
    for name in ("Nothing", "nothing.Material", "Material.nothing", " Material"):
        assert not _names_an_object(f"{materials}.{name}"), name


def test_every_full_name_of_a_reference_of_the_package_is_that_of_an_object():
    """Sphinx tells nothing either of a name of nothing, and prints it without a link."""
    lost = [
        reference
        for reference, name in _package_references()
        if name.startswith("morphogen.") and not _names_an_object(name)
    ]
    assert not lost, f"references to nothing: {lost}"


def test_the_site_links_a_name_to_the_module_that_defines_its_object():
    """A docstring names an object through a package that exports it, or by the short name that
    its module imports or its class inherits; the site documents it where it is defined."""
    material = "morphogen.homogenization.materials.Material"
    count = "morphogen.models.base.Model.expected_count"

    def resolve_xref(env, page, builder, role, target, node, content):
        return target if target in (material, count) else None

    env = SimpleNamespace(get_domain=lambda name: SimpleNamespace(resolve_xref=resolve_xref))
    [(_, handler)] = _handlers("missing-reference")

    def link(name, module=None, owner=None, domain="py"):
        node = {"refdomain": domain, "reftype": "obj", "reftarget": name, "refdoc": "api/page"}
        node |= {"py:module": module, "py:class": owner}
        return handler(SimpleNamespace(builder=None), env, node, None)

    assert link("morphogen.homogenization.Material") == material
    assert link("Material", "morphogen.homogenization") == material
    assert link("Material", "morphogen.homogenization.fe", "FEElasticProblem") == material
    assert link("expected_count", "morphogen.models.deadleaves", "DeadLeavesModel") == count
    # an object that the site does not document, a material, a module, no such object, no name
    for name in ("CrystalPlasticity", "VOID", "np", "Nothing", "a material"):
        assert link(name, "morphogen.homogenization.materials") is None
    assert link("Material") is None
    assert link("morphogen.homogenization.Material", domain="std") is None


def test_sphinx_links_a_name_cut_or_exported_by_a_package(tmp_path):
    pytest.importorskip("sphinx")
    (tmp_path / "conf.py").write_text(
        "import runpy, sys\n"
        f"sys.path.insert(0, {str(tmp_path)!r})\n"
        f"conf = runpy.run_path({str(DOCS / 'conf.py')!r})\n"
        "extensions = ['sphinx.ext.autodoc', 'sphinx.ext.napoleon']\n"
        "def setup(app):\n"
        "    app.connect('autodoc-process-docstring', conf['join_cut_references'], priority=300)\n"
        "    app.connect('missing-reference', conf['link_where_defined'])\n"
    )
    (tmp_path / "documented.py").write_text(
        '"""A :class:`~morphogen.homogenization.\nmaterials.Material`, that its package exports:\n'
        ':class:`morphogen.homogenization.Material`."""\n'
    )
    (tmp_path / "index.rst").write_text(
        ".. automodule:: documented\n\n.. autoclass:: morphogen.homogenization.materials.Material\n"
    )
    build = [sys.executable, "-m", "sphinx", "-q", "-W", "-b", "html", str(tmp_path)]
    subprocess.run([*build, str(tmp_path / "site")], check=True)
    page = (tmp_path / "site" / "index.html").read_text(encoding="utf-8")
    link = 'class="reference internal" href="#morphogen.homogenization.materials.Material"'
    assert page.count(link) == 2


@pytest.fixture(scope="module")
def cracks(tmp_path_factory):
    """The folder of the package ``CRACKS``, on the path of Python."""
    folder = tmp_path_factory.mktemp("path")
    (folder / "cracks").mkdir()
    for name, text in CRACKS.items():
        (folder / "cracks" / name).write_text(text)
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(folder)
        yield folder


def test_the_page_of_a_package_gives_the_full_names_of_its_summaries(cracks):
    """A short name holds in the class or in the module of its docstring, not in the package."""
    page = _conf()["_package_page"]("cracks", [])
    assert re.findall(r" :\w+:`([^`<]+?)(?: <([^`]+)>)?`", page) == NAMED
    assert " ``:meth:`grown```" in page


def test_sphinx_links_the_short_names_of_the_summaries(cracks, tmp_path):
    pytest.importorskip("sphinx")
    page = _conf()["_package_page"]("cracks", []) + _conf()["_module_page"]("cracks.crack")
    (tmp_path / "index.rst").write_text(page, encoding="utf-8")
    (tmp_path / "conf.py").write_text(
        f"import sys\nsys.path.insert(0, {str(cracks)!r})\nextensions = ['sphinx.ext.autodoc']\n"
    )
    build = [sys.executable, "-m", "sphinx", "-q", "-W", "-b", "html", str(tmp_path)]
    subprocess.run([*build, str(tmp_path / "site")], check=True)
    page = (tmp_path / "site" / "index.html").read_text(encoding="utf-8")
    summaries = page.split('<ul class="simple">')[1].split("</ul>")[0]
    link = r'(?:title="([^"]+)">)?<code class="xref py py-(?!obj)[^>]*><span class="pre">([^<]+)<'
    assert [(text, name) for name, text in re.findall(link, summaries)] == NAMED


@cache
def _sources() -> dict[str, str]:
    """The source of each module of the public interface: those that have a page."""
    names = [name for name, _ in public_modules()]
    return {name: Path(import_module(name).__file__).read_text(encoding="utf-8") for name in names}


@cache
def _described(module: str) -> dict[str, str]:
    """The descriptions of the public constants of a module, by their names: its page shows none
    without a description."""
    return {
        name: comment
        for comment, names in DESCRIBED.findall(_sources()[module])
        for name in names.split(", ")
        if not name.startswith("_")
    }


def test_a_constant_that_a_docstring_names_is_described_in_the_module_that_it_gives():
    """The site shows a constant only in the module that describes it, and a value does not tell
    this module, as a function or a class does. Sphinx tells nothing of the name of a constant
    that it does not find there, and prints it without a link."""
    lost = []
    for module, source in _sources().items():
        text = _conf()["join_references"](re.sub(r"\n *#: ?", "\n", source))
        for target in CONSTANT.findall(text):
            scope, _, name = target.rpartition(".")
            scope = scope or module
            if scope not in _sources() or name.startswith("_") or name in _described(scope):
                continue
            if hasattr(import_module(scope), name):  # a name of nothing is another fault
                lost.append(f"{module}: {target}")
    assert not lost, f"constants without a comment #: above them in that module: {lost}"


def test_the_site_does_not_print_the_folder_of_the_package():
    """Sphinx prints the value of a constant beside its name, unless its description has the field
    ``:meta hide-value:``: that of a path to the files of the package would give a folder of the
    machine that builds the site."""
    folder = Path(import_module("morphogen").__file__).parent.as_posix()
    hidden = {
        f"{module}.{name}": ":meta hide-value:" in description
        for module in _sources()
        for name, description in _described(module).items()
        if folder in repr(getattr(import_module(module), name))
    }
    assert hidden and all(hidden.values()), hidden
