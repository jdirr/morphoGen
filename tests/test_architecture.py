"""The map of morphoGen (morphogen.architecture): every package in one layer, every module
of a themed package in one theme, every command in one stage, and the pages, the command
line and ``import morphogen`` that follow it."""

import ast
import json
import os
import re
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

import morphogen as mg
from morphogen import _lazy, _public, architecture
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


@pytest.mark.parametrize(
    "program, command",
    [
        ("/usr/bin/morphogen", True),
        ("/env/Scripts/morphogen.exe", True),
        ("/env/bin/morphogen-desktop", True),
        ("/Applications/morphoGen.app/Contents/MacOS/morphoGen", True),
        ("/env/lib/python3.14/site-packages/morphogen/__main__.py", True),
        ("/env/lib/python3.14/site-packages/pytest/__main__.py", False),
        ("morphogen_study.py", False),
        ("", False),
        (None, False),
    ],
)
def test_the_commands_are_told_by_their_program(program, command, monkeypatch):
    monkeypatch.setattr(sys, "argv", [] if program is None else [program, "morphogen"])
    assert _lazy.in_a_command() is command


def loaded(code: str, *watched: str) -> set[str]:
    """Those of the modules ``watched`` that a new Python has loaded after ``code``."""
    code += "\nimport json, sys; print(json.dumps(sorted(set(sys.modules) & set(sys.argv[1:]))))"
    run = subprocess.run([sys.executable, "-c", code, *watched], capture_output=True, text=True,
                         check=True)  # fmt: skip
    return set(json.loads(run.stdout.splitlines()[-1]))


def test_a_command_loads_what_it_uses():
    """The help and the short commands answer at once, without the solvers."""
    command = "import sys; sys.argv[0] = 'morphogen'; "
    heavy = ("scipy", "numba", "morphogen.models", "morphogen.homogenization")
    assert loaded(command + "import morphogen", "numpy", *heavy) == set()
    help_ = command + "from morphogen.cli import build_parser; build_parser(COMMAND).format_help()"
    assert loaded(help_.replace("COMMAND", "''"), *heavy) == set()
    assert "morphogen.homogenization" not in loaded(help_.replace("COMMAND", "'run'"), *heavy)
    assert loaded(help_.replace("COMMAND", "'homogenize'"), *heavy) == set()
    # what every run and each of its processes load
    assert loaded(command + "import morphogen.config", "scipy.stats", "scipy.signal") == set()
    # the names of the root and its packages, whichever comes first
    code = command + "import morphogen as mg; mg.Domain"
    assert loaded(code, "morphogen.domain", *heavy) == {"morphogen.domain"}
    assert "morphogen.models" in loaded(command + "from morphogen import Domain, models", *heavy)
    # a module that its package does not import
    code = command + "import morphogen as mg; mg.automata.reaction"
    assert loaded(code, "morphogen.automata.reaction") == {"morphogen.automata.reaction"}


def test_the_processes_of_a_run_load_what_they_use(tmp_path):
    """``python -m morphogen run -j 2`` and its two processes: neither the
    validations nor the learned behaviours."""
    (tmp_path / "study.yaml").write_text(
        "model: {type: boolean_spheres, radius: 1.0, volume_fraction: 0.2}\n"
        "domain: {size: 4.0}\nvoxels: {shape: 8}\nrealizations: 2\nseed: 1\n"
    )
    run = subprocess.run([sys.executable, "-m", "morphogen", "run", "study.yaml", "-j", "2"],
                         env={**os.environ, "PYTHONPROFILEIMPORTTIME": "1"}, cwd=tmp_path,
                         capture_output=True, text=True, check=True)  # fmt: skip
    imported = [line.rpartition("|")[2].strip() for line in run.stderr.splitlines()]
    assert imported.count("morphogen.models") == 3
    assert not {"morphogen.learning", "morphogen.validation"} & set(imported)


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
from concurrent.futures import ThreadPoolExecutor
from morphogen.laminates import Laminate, Ply

carbon = Ply("UD", "ud", 0.125e-3, 140e9, 10e9, 5e9, 0.3, 5e9, 3e9, 1600.0)
plate = Laminate([(carbon, angle) for angle in (0, 45, -45, 90)], symmetric=True)
with ThreadPoolExecutor(2) as pool:
    first = pool.submit(plate.stiffness)
    second = pool.submit(plate.buckling, (0.5, 0.3), "SSSS", (-1e5, 0, 0))
    first.result(), second.result()
"""


def test_a_program_loads_the_library():
    """Every package, whatever a program imports first: the functions of the library import
    what they need when they are called, and two threads that load parts of a package there
    can stop each other. The interface, a command, loads them before its first answer."""
    packages = {f"morphogen.{name}" for name in architecture.packages()} - {"morphogen.templates"}
    packages = {name for name in packages if (Path(mg.__file__).parent / name[10:]).is_dir()}
    public = packages - {f"morphogen.{name}" for name in ("cli", "gui", "kernels")}
    assert loaded(THREADS, *public) == public
    code = """
import sys, tempfile, urllib.request
sys.argv[0] = "morphogen"
from morphogen.gui.desktop import start_server
with tempfile.TemporaryDirectory() as folder:
    server, url = start_server(folder)
    urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url + "favicon.ico").read()
    server.shutdown(), server.server_close()
"""
    assert loaded(code, *packages) == packages


def test_the_library_names_its_modules():
    """``morphogen/__init__.py`` imports the public modules of the root by their names, which
    editors and type checkers read there."""
    tree = ast.parse(Path(mg.__file__).read_text(encoding="utf-8"))
    imports = next(node for node in tree.body if isinstance(node, ast.If)).body
    named = [a.name for node in imports if node.module == "morphogen" for a in node.names]
    root = [name.split(".")[1] for name, _ in _public.public_modules() if name.count(".") == 1]
    assert named == root


@pytest.mark.skipif(not DOCS.is_dir(), reason="the documentation is in the repository")
def test_the_page_follows_the_map():
    page = (DOCS / "architecture.md").read_text(encoding="utf-8")
    behind = "docs/architecture.md is behind the map: run python tools/refresh.py"
    assert architecture.layers_table() in page, behind
    assert architecture.stages_overview(markdown=True) in page, behind
    tree = page.split("```text\nsrc/morphogen/\n", 1)[1].split("```", 1)[0]
    listed = {line.split()[0].rstrip("/").removesuffix(".py") for line in tree.splitlines()}
    assert set(architecture.packages()) <= listed, "packages without a line in the tree of §2"


@pytest.mark.skipif(not DOCS.is_dir(), reason="the documentation is in the repository")
def test_the_conflicts_of_a_merge_go_with_what_is_written_again(tmp_path, capsys):
    """``tools/refresh.py`` after a merge: the conflicts in the lines that it writes go with
    them; a file with one in the text around is left as it is, and named."""
    refresh = runpy.run_path(str(DOCS.parent / "tools" / "refresh.py"))
    main, files = refresh["main"], refresh["FILES"]

    def conflict(line: str) -> str:
        return f"<<<<<<< HEAD\n{line}||||||| base\n=======\n{line}{line}>>>>>>> other\n"

    for name, start in (
        ("docs/architecture.md", "| Generation |"),
        ("docs/architecture.md", "* **Simulate**"),
        ("packaging/conda-forge/recipe.yaml", "        - morphogen.shells"),
    ):
        text = (DOCS.parent / name).read_text(encoding="utf-8")
        line = next(line for line in text.splitlines(True) if line.startswith(start))
        assert files[name](text.replace(line, conflict(line), 1)) == text

    path = tmp_path / "page.md"
    main.__globals__.update(ROOT=tmp_path, FILES={"page.md": lambda text: text + "written\n"})
    path.write_text(conflict("by hand\n"), encoding="utf-8")
    assert main([]) == main(["--check"]) == 1 and "by hand first" in capsys.readouterr().out
    assert path.read_text(encoding="utf-8") == conflict("by hand\n")
    path.write_text("by hand\n", encoding="utf-8")
    assert main(["--check"]) == 1 and main([]) == 0
    assert path.read_text(encoding="utf-8") == "by hand\nwritten\n"


@pytest.mark.skipif(not DOCS.is_dir(), reason="the documentation is in the repository")
def test_the_conflicts_of_the_code_come_first(tmp_path):
    """``tools/refresh.py`` reads the code: it names the files that a merge has left with a
    conflict, where it stopped by a ``SyntaxError``."""
    tool = tmp_path / "tools" / "refresh.py"
    code = ("docs/gallery/make_gallery.py", "src/morphogen/architecture.py")
    for path in (tool, *(tmp_path / name for name in code)):
        path.parent.mkdir(parents=True)
    tool.write_text((DOCS.parent / "tools" / "refresh.py").read_text("utf-8"), encoding="utf-8")
    for name in code:
        text = "<<<<<<< HEAD\nA = 1\n=======\nA = 2\n>>>>>>> other\n"
        (tmp_path / name).write_text(text, encoding="utf-8")
    run = subprocess.run([sys.executable, str(tool)], capture_output=True, text=True, check=False)
    told = [f"{name}: a conflict of a merge, to settle by hand first" for name in code]
    assert run.stdout.splitlines() == told and run.returncode == 1 and not run.stderr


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


def test_yaml_in_one_place():
    """YAML is read and written by ``_utils.read_yaml`` and ``write_yaml``, for which ``70e9`` is
    a number: PyYAML alone takes it for a text. (The large files of OpenSG have the compiled
    loader.)"""
    root, call = Path(mg.__file__).parent, re.compile(r"\byaml\.(?:safe_)?(?:load|dump)\(")
    found = {p.relative_to(root).as_posix() for p in root.rglob("*.py")
             if call.search(p.read_text(encoding="utf-8"))}  # fmt: skip
    assert found == {"_utils.py", "io/opensg.py"}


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
