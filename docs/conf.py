"""Configuration of the documentation site (Sphinx): the Markdown pages of docs/ (MyST),
the change log, and the API reference written from the docstrings.

    python -m pip install ".[docs]"
    python -m sphinx -b html docs site          # the site in site/, from site/index.html

The pages of the API reference (docs/api/) are written at each build, one per module of
the public interface (``morphogen._public``, docs/stability.md): a package lists its
public names, linked to the module that defines them, and its modules; a module
documents what it defines, so that each object is documented once.
"""

import importlib
import inspect
import pkgutil
import re
import runpy
from pathlib import Path

import morphogen
from morphogen._platform import full_speed
from morphogen._public import is_public_module, public_modules

full_speed()  # Windows: the build kept off the efficiency cores (EcoQoS)

project = "morphoGen"
author = "Justin Dirrenberger"
copyright = "2026, Justin Dirrenberger"
release = morphogen.__version__
version = ".".join(release.split(".")[:2])

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
]
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
exclude_patterns = ["_build", "site"]
suppress_warnings = ["myst.header"]  # the headings of an included file may start below 1

myst_enable_extensions = ["dollarmath", "colon_fence", "deflist"]
myst_dmath_allow_digits = False  # "$5 and $6" is not math
myst_heading_anchors = 4  # links to the sections of a page (theory.md#references)

autodoc_member_order = "bysource"
autodoc_typehints = "signature"
napoleon_google_docstring = False

html_theme = "furo"
html_title = f"morphoGen {release}"
html_show_sourcelink = False
html_logo = "_static/logo.svg"  # a periodic cell of grains; the icon of the tabs too
html_favicon = "_static/logo.svg"
html_theme_options = {
    "navigation_with_keys": True,  # the arrows of the keyboard turn the pages
    # the blue of the phase 1 of the figures (viz.PALETTE), lighter on the dark theme
    "light_css_variables": {"color-brand-primary": "#1f4e79", "color-brand-content": "#1f4e79"},
    "dark_css_variables": {"color-brand-primary": "#8fbde6", "color-brand-content": "#8fbde6"},
}
# the styles and the script of the site: the cards of the gallery; the landing page, the
# figures of the tutorials, the copy button of the code blocks and the filter of the
# gallery (the images, in _static/gallery and _static/tutorial, are those of their pages:
# copied once, with the pages)
html_static_path = [
    "_static/gallery.css",
    "_static/site.css",
    "_static/site.js",
    "_static/architecture_map.svg",
]
html_css_files = ["gallery.css", "site.css"]
html_js_files = ["site.js"]


# a literal, within a paragraph, to leave as it is; or a reference to a Python object: its
# role and its text
REFERENCE = re.compile(
    r"``(?:(?!\n\n).)+?``(?!`)"
    r"|:(?:py:)?(attr|class|const|data|exc|func|meth|mod|obj|type):`([^`]+)`",
    re.DOTALL,
)


def join_references(text: str) -> str:
    """The text with the name of each of its references in one piece. Of a name that goes on
    from one line to the next, Sphinx makes a name with a space: it finds no such object and
    prints the name without a link, with no warning. The title of a reference, its words
    before ``<name>``, stays as it is."""

    def join(match):
        found = match.group()
        if found.startswith("``"):
            return found
        title, bracket, name = found.rpartition("<")
        return title + bracket + re.sub(r"\s*\n\s*", "", name)

    return REFERENCE.sub(join, text)


def _summary(obj) -> str:
    """The first paragraph of a docstring, on one line (without the "::" of a literal
    block that follows it)."""
    doc = join_references(inspect.getdoc(obj) or "")
    summary = " ".join(doc.split("\n\n")[0].split())
    return summary[:-1] if summary.endswith("::") else summary


def _full_name(scope, name: str) -> str | None:
    """The full name of what a short name (``solve``, ``Material.from_config``) names in a
    module or in a class, None if it names nothing there. A function or a class that the
    module imports tells where it comes from (``link_where_defined``). A property or a field
    that a class inherits does not: the name of a member starts with the class that defines
    it."""
    *path, last = name.split(".")
    for part in path:
        scope = getattr(scope, part, None)
    if inspect.ismodule(scope) and hasattr(scope, last):
        found = getattr(scope, last)
        return found.__name__ if inspect.ismodule(found) else f"{scope.__name__}.{last}"
    for cls in getattr(scope, "__mro__", ()):
        if (
            last in vars(cls)
            or last in inspect.get_annotations(cls)  # a field without a default
            or last in getattr(cls, "__static_attributes__", ())  # set by a method (Python 3.13)
        ):
            return f"{cls.__module__}.{cls.__qualname__}.{last}"
    return None


def full_names(text: str, obj) -> str:
    """The summary of an object with the short names of its references in full, for the page
    of a package. A short name holds in the class that the summary describes, else in its
    module. On the page of the package, Sphinx looks it up in the package: it finds nothing,
    with no warning, or another object of that name. The name of a function, a class or a
    constant is looked up in the module first: the class may have a member of that name. The
    text that the page displays, and the names found in neither, stay as they are."""
    module = inspect.getmodule(obj)

    def in_full(match):
        role, content = match.groups()
        if role is None:  # a literal
            return match.group()
        title, _, name = content.removesuffix(">").rpartition("<")
        name = name.lstrip("~.").removesuffix("()")
        first, second = (obj, module) if role in ("attr", "meth") else (module, obj)
        full = _full_name(first, name) or _full_name(second, name)
        if full is None or name.startswith("morphogen."):
            return match.group()
        if not title:  # what Sphinx displays of a name alone
            title = name.rpartition(".")[2] if content.startswith("~") else name
            if role in ("func", "meth") or content.endswith("()"):
                title += "()"
        return f":{role}:`{title.rstrip()} <{full}>`"

    return REFERENCE.sub(in_full, text)


def _title(name: str) -> str:
    return f"{name}\n{'=' * len(name)}\n"


def _package_page(name: str, children: list[str]) -> str:
    package = importlib.import_module(name)
    lines = [_title(name), f".. automodule:: {name}\n"]
    links, here = [], []
    for attr in getattr(package, "__all__", []):
        obj = getattr(package, attr)
        if not (inspect.isclass(obj) or inspect.isfunction(obj)):
            continue  # the modules (below) and the data
        home = obj.__module__
        if home != name and is_public_module(home):
            summary = full_names(_summary(obj), obj)
            target = f"{home}.{obj.__qualname__}"
            links.append(f"* :py:obj:`{attr} <{target}>`" + (f" — {summary}" if summary else ""))
        else:  # defined here, or in a module left out: documented on this page
            kind = "class" if inspect.isclass(obj) else "function"
            here.append(f".. auto{kind}:: {name}.{attr}\n")
    if links or here:
        lines.append("Public names\n------------\n")
        lines.extend([*links, ""] if links else [])
        lines.extend(here)
    if children:
        lines.append("Modules\n-------\n")
        lines.append(".. toctree::\n   :maxdepth: 1\n")
        lines.extend(f"   {child}" for child in children)
        lines.append("")
    return "\n".join(lines) + "\n"


def _module_page(name: str) -> str:
    return (
        _title(name)
        + f"\n.. automodule:: {name}\n   :members:\n   :ignore-module-all:\n"
        + "   :show-inheritance:\n"
    )


def write_api_pages(app) -> None:
    """The pages of docs/api/, rewritten only where they change (Sphinx rebuilds what
    changed)."""
    folder = Path(app.srcdir) / "api"
    folder.mkdir(exist_ok=True)
    modules = public_modules()
    pages = {}
    for name, is_package in modules:
        if is_package:
            depth = name.count(".") + 1
            children = [m for m, _ in modules if m.startswith(name + ".") and m.count(".") == depth]
            pages[name] = _package_page(name, children)
        else:
            pages[name] = _module_page(name)
    for path in folder.glob("*.rst"):
        if path.stem not in pages:
            path.unlink()
    for name, text in pages.items():
        path = folder / f"{name}.rst"
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            path.write_text(text, encoding="utf-8", newline="\n")


def keep_undocumented(app, what, name, obj, skip, options):
    """The public functions, classes, methods and properties without a docstring shown
    with their signature, rather than left out (autodoc's default); what a module imports
    stays out."""
    if skip and not name.startswith("_"):
        target = obj.__func__ if isinstance(obj, (classmethod, staticmethod)) else obj
        if inspect.isfunction(target) or inspect.isclass(target) or isinstance(obj, property):
            return False
    return None


def join_cut_references(app, what, name, obj, options, lines):
    """The references of a docstring in one piece (``join_references``), for every kind of
    object."""
    if lines:
        lines[:] = join_references("\n".join(lines)).split("\n")


# a type and its colon at the start of a text: "float: ", "dict[str, float]: ",
# "numpy.ndarray | None: "; a word alone is a type if it is a builtin one
BUILTIN = "bool|int|float|complex|str|bytes|tuple|list|dict|set|frozenset"
TYPE_FIRST = re.compile(rf"({BUILTIN}|[a-z]\w*(\.\w+)+)(\[[^:]*\]| \| [\w.]+)*: ")


def keep_first_line(app, what, name, obj, options, lines):
    """The documentation of a constant, an attribute or a property left whole when its first
    line has a colon ("The paths computed: by the number of their start"), unless the line
    starts with a type ("float: the largest load"). napoleon reads any such line as "type:
    description", and prints what comes before the colon as the type. An empty comment put
    before the text, which the pages do not show, keeps it whole (an empty line would not:
    napoleon skips those)."""
    if what in ("attribute", "data", "property"):
        first = next(filter(None, lines), "")
        if ":" in first and not TYPE_FIRST.match(first):
            lines[:0] = ["..", ""]


def link_where_defined(app, env, node, contnode):
    """The link of a reference that names an object otherwise than the site does. The site
    documents an object in the module that defines it; a docstring may name it through a
    package that exports it (``morphogen.homogenization.Material``), or by the short name
    that its own module imports or its class inherits. The object itself tells the module that
    defines it and its name there."""
    if node.get("refdomain") != "py":
        return None
    target, module, owner = node["reftarget"], node.get("py:module"), node.get("py:class")
    for name in (target, f"{module}.{owner}.{target}", f"{module}.{target}"):
        if not name.startswith("morphogen."):
            continue  # the site documents no other package
        try:
            obj = pkgutil.resolve_name(name)
            home = f"{obj.__module__}.{obj.__qualname__}"
        except (AttributeError, ImportError, ValueError):
            continue  # no such object, or one that does not tell (a value, a module)
        link = env.get_domain("py").resolve_xref(
            env, node["refdoc"], app.builder, node["reftype"], home, node, contnode
        )
        if link is not None:
            return link
    return None


def show_unreleased(app, docname, source):
    """The changes since the last version (changes/, tools/changelog.py) in the page of the
    change log, in place of its comment."""
    if docname == "changelog":
        tool = runpy.run_path(str(Path(app.srcdir).parent / "tools" / "changelog.py"))
        new = tool["unreleased"](docs="")
        head, rest = source[0].split("<!--", 1)
        text = f"## Unreleased\n\n{new}" if new else ""
        source[0] = head + text + rest.split("-->", 1)[1]


def setup(app):
    app.connect("builder-inited", write_api_pages)
    app.connect("source-read", show_unreleased)
    app.connect("autodoc-skip-member", keep_undocumented)
    # before the handler of napoleon, which has the default priority, 500
    app.connect("autodoc-process-docstring", join_cut_references, priority=300)
    app.connect("autodoc-process-docstring", keep_first_line, priority=400)
    app.connect("missing-reference", link_where_defined)
