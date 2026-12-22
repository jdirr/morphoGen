"""The map of morphoGen (morphogen.architecture): every package in one layer, every module
of a themed package in one theme, every command in one stage, and the pages, the command
line and ``import morphogen`` that follow it."""

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

import morphogen as mg
from morphogen import _public, architecture
from morphogen.cli import build_parser, main

DOCS = Path(__file__).resolve().parents[1] / "docs"


def test_every_package_in_one_layer():
    placed = [p for layer in architecture.LAYERS for p in layer.packages]
    assert len(placed) == len(set(placed))
    assert set(placed) == set(architecture.packages())
    assert architecture.layer_of("morphogen.behaviours.calibration").key == "materials"
    with pytest.raises(KeyError):
        architecture.layer_of("nope")


@pytest.mark.parametrize("package", sorted(architecture.THEMES))
def test_every_module_in_one_theme(package):
    themed = [m for names in architecture.THEMES[package].values() for m in names]
    assert len(themed) == len(set(themed))
    assert set(themed) == set(architecture.modules(package))


def test_every_command_in_one_stage():
    import argparse

    parser = build_parser()
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    staged = [c for stage in architecture.STAGES for c in stage.commands]
    assert len(staged) == len(set(staged))
    assert set(staged) == set(sub.choices)
    assert architecture.stage_of("behaviour").key == "behaviours"


def test_the_parser_of_one_command_is_that_of_all():
    """``morphogen`` reads the options of the command that it runs, not those of the others:
    they are the same as in the parser of all the commands."""
    import argparse

    def commands(parser):
        return next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))

    whole = commands(build_parser())
    for name in whole.choices:
        alone = commands(build_parser(name))
        assert list(alone.choices) == list(whole.choices)
        assert alone.choices[name].format_help() == whole.choices[name].format_help()


def test_help_and_map(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    out = capsys.readouterr().out
    for stage in architecture.STAGES:
        assert stage.title + ":" in out
    assert "Other commands" not in out
    assert main(["map"]) == 0
    assert "Materials and behaviours" in capsys.readouterr().out
    assert main(["map", "homogenization", "--markdown"]) == 0
    assert "## Loading paths" in capsys.readouterr().out
    assert main(["map", "--stages"]) == 0
    assert main(["map", "domain"]) == 2  # a module, not a package


def test_every_help_string_formats():
    """Every help of every command formats with its ``%(default)s``: a lone per cent sign
    (``5 % of``) is a bad format, which Python 3.14 refuses when it builds the parser and
    the others when they print the help of that command."""
    import argparse

    def parsers(parser):
        yield parser
        for action in parser._actions:
            if isinstance(action, argparse._SubParsersAction):
                for sub in action.choices.values():
                    yield from parsers(sub)

    bad = []
    for parser in parsers(build_parser()):
        formatter = parser._get_formatter()
        for action in parser._actions:
            if action.help and action.help is not argparse.SUPPRESS:
                try:
                    formatter._expand_help(action)
                except (ValueError, TypeError, KeyError) as error:
                    bad.append(f"{parser.prog} {'/'.join(action.option_strings)}: {error}")
    assert not bad, bad


def test_the_interface_follows_the_stages():
    """The sections of the menus of the interface are those of the stages of a study, in
    their order, with the titles of the page; each tab of tools sits in one of them."""
    import re
    from importlib import resources

    from morphogen.gui import tools

    assert tuple(architecture.INTERFACE) == tools.SECTIONS
    served = [s.gui for s in architecture.STAGES if s.gui]
    assert served == list(architecture.INTERFACE)
    page = (resources.files("morphogen") / "gui" / "index.html").read_text(encoding="utf-8")
    block = re.search(r"^const SECTIONS = \[(.*?)^\];", page, re.M | re.S).group(1)
    shown = dict(re.findall(r'name: "(\w+)", title: "([^"]+)"', block))
    assert shown == architecture.INTERFACE
    sections = {t["name"]: t["section"] for t in tools.catalog()["tabs"]}
    assert sections["materials"] == sections["behaviours"] == sections["learning"] == "behaviours"


def test_import_reaches_every_package():
    internal = {"cli", "gui", "kernels"}
    for name in set(architecture.packages()) - internal:
        assert getattr(mg, name).__name__ == f"morphogen.{name}"
    assert set(architecture.packages()) | set(mg.__all__) <= set(dir(mg))
    for name in ("nope", "_nope"):
        with pytest.raises(AttributeError, match=name):
            getattr(mg, name)


def loaded(code: str, *watched: str) -> set[str]:
    """Those of the modules ``watched`` that a new Python has loaded after ``code``."""
    code += "\nimport json, sys; print(json.dumps(sorted(set(sys.modules) & set(sys.argv[1:]))))"
    run = subprocess.run([sys.executable, "-c", code, *watched], capture_output=True, text=True,
                         check=True)  # fmt: skip
    return set(json.loads(run.stdout.splitlines()[-1]))


def test_only_what_is_used_is_loaded():
    """``import morphogen`` loads no package of the library, and a command those that it
    uses: the help and the short commands answer at once, without the solvers."""
    heavy = ("scipy", "numba", "morphogen.models", "morphogen.homogenization")
    assert loaded("import morphogen", "numpy", *heavy) == set()
    help_ = "from morphogen.cli import build_parser; build_parser(COMMAND).format_help()"
    assert loaded(help_.replace("COMMAND", "''"), *heavy) == set()
    assert "morphogen.homogenization" not in loaded(help_.replace("COMMAND", "'run'"), *heavy)
    assert loaded(help_.replace("COMMAND", "'homogenize'"), *heavy) == set()
    # what every run and each of its processes load
    assert loaded("import morphogen.config", "scipy.stats", "scipy.signal") == set()
    # the names of the root and its packages, whichever comes first
    assert "morphogen.domain" in loaded("import morphogen as mg; mg.Domain", "morphogen.domain")
    assert "morphogen.models" in loaded("from morphogen import Domain, models", *heavy)
    # a module that its package does not import
    code = "import morphogen as mg; mg.analysis.printability.printability; mg.automata.reaction"
    assert loaded(code, "morphogen.automata.reaction") == {"morphogen.automata.reaction"}


def test_every_module_is_reached_from_its_package():
    """``mg.homogenization.fenicsx`` after ``import morphogen as mg``: a package imports all its
    public modules itself, or gives the others by ``morphogen._lazy.attributes``."""
    public = _public.public_modules()
    for package in (name for name, is_package in public if is_package):
        module = sys.modules[package]
        if hasattr(module, "__getattr__"):
            continue
        imports = [n for n in ast.parse(Path(module.__file__).read_text(encoding="utf-8")).body
                   if isinstance(n, ast.ImportFrom)]  # fmt: skip
        imported = {n.module for n in imports}
        imported |= {f"{n.module}.{a.name}" for n in imports for a in n.names}
        left = {name for name, _ in public if name.rpartition(".")[0] == package} - imported
        assert not left, f"end {package} with: __getattr__, __dir__ = _lazy.attributes(__name__)"


THREADS = """
import threading
import morphogen as mg

uses = [lambda: mg.mesh.VoxelMesh, lambda: mg.homogenization.Material,
        lambda: mg.models.list_models(), lambda: mg.analysis.printability.printability]
start, failed = threading.Barrier(len(uses)), []

def use(call):
    start.wait()
    try:
        call()
    except BaseException as exc:
        failed.append(repr(exc))

threads = [threading.Thread(target=use, args=(call,)) for call in uses]
[t.start() for t in threads], [t.join() for t in threads]
assert not failed, failed
"""


def test_threads_that_load_the_library():
    """Threads that each use a package for the first time do not stop each other, and the
    interface answers its first request, each in a thread, once every package is loaded."""
    assert "morphogen.fracture" in loaded(THREADS, "morphogen.fracture")  # (all of them)
    code = """
import threading
threading.Thread(target=threading.Event().wait, daemon=True).start()
from morphogen.homogenization import Material
"""
    assert loaded(code, "morphogen.fracture") == set()  # (an import loads what it names)
    packages = {f"morphogen.{name}" for name in architecture.packages()} - {"morphogen.templates"}
    packages = {name for name in packages if (Path(mg.__file__).parent / name[10:]).is_dir()}
    code = """
import tempfile, urllib.request
from morphogen.gui.desktop import start_server
with tempfile.TemporaryDirectory() as folder:
    server, url = start_server(folder)
    urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url + "favicon.ico").read()
    server.shutdown(), server.server_close()
"""
    assert loaded(code, *packages) == packages


@pytest.mark.skipif(not DOCS.is_dir(), reason="the documentation is in the repository")
def test_the_page_follows_the_map():
    page = (DOCS / "architecture.md").read_text(encoding="utf-8")
    behind = "docs/architecture.md is behind the map: run python tools/refresh.py"
    assert architecture.layers_table() in page, behind
    assert architecture.stages_overview(markdown=True) in page, behind
    tree = page.split("```text\nsrc/morphogen/\n", 1)[1].split("```", 1)[0]
    listed = {line.split()[0].rstrip("/").removesuffix(".py") for line in tree.splitlines()}
    assert set(architecture.packages()) <= listed, "packages without a line in the tree of §2"


def test_the_imports_follow_the_layers():
    """At the top of a module, a package imports only those of its layer and of the layers
    below, but for the exceptions of the map, each with its reason; the packages of
    different layers import each other in no cycle (those of one layer may). Those that
    functions import from the layers above are listed, with what they are for."""
    graph = architecture.imports()
    breaks = architecture.layer_breaks(graph)
    assert set(breaks) == set(architecture.EXCEPTIONS), (
        "imports at the top of a module that go up the layers: defer them into the "
        "functions that use them, move the package to its layer, or list them in "
        "architecture.EXCEPTIONS with their reason\n"
        + "".join(f"  {a} -> {b}: {', '.join(mods)}\n" for (a, b), mods in sorted(breaks.items()))
    )
    inside = architecture.layer_breaks(architecture.imports(deferred=True))
    listed = {*architecture.EXCEPTIONS, *architecture.DEFERRED}
    assert set(inside) == listed, (
        "imports inside functions that go up the layers: move what they call to the layer that "
        "needs it, or list them in architecture.DEFERRED with what they are for\n"
        + "".join(f"  {a} -> {b}: {', '.join(inside.get((a, b), ('no longer there',)))}\n"
                  for a, b in sorted(set(inside) ^ listed))
    )  # fmt: skip
    for why in (*architecture.EXCEPTIONS.values(), *architecture.DEFERRED.values()):
        assert len(why) > 20
    for cycle in architecture.import_cycles(graph):
        assert len({architecture.layer_of(p).key for p in cycle}) == 1, cycle
    # the reading: relative imports and the deferred ones
    assert "orientations" in graph["homogenization"] and "orientations" in graph["texture"]
    assert "homogenization" not in graph["texture"]
    deferred = architecture.imports(deferred=True)
    assert "mesh" in deferred["models"] and "mesh" not in graph["models"]
    assert all(set(graph[p]) <= set(deferred[p]) for p in graph)
    assert architecture.import_cycles({"a": {"b": ()}, "b": {"c": ()}, "c": {"a": ()},
                                       "d": {"a": ()}}) == [("a", "b", "c")]  # fmt: skip


@pytest.mark.skipif(not DOCS.is_dir(), reason="the documentation is in the repository")
def test_the_drawing_of_the_map_follows_it():
    """The drawing of the page of the architecture is that of the map as it is: a package
    or an import added, moved or removed draws it again."""
    svg = architecture.map_svg()
    assert svg == architecture.map_svg()  # the same sources, the same drawing
    kept = (DOCS / "_static" / "architecture_map.svg").read_text(encoding="utf-8")
    assert kept == svg, "the drawing is behind the map: run python tools/refresh.py"
    graph = architecture.imports()
    assert svg.count('<path class="edge') == sum(len(t) for t in graph.values())
    assert svg.count('class="edge exception"') == len(architecture.EXCEPTIONS)
    for name in architecture.packages():
        assert f'data-name="{name}"' in svg
    page = (DOCS / "architecture.md").read_text(encoding="utf-8")
    assert architecture.exceptions_table() in page and "_static/architecture_map.svg" in page
