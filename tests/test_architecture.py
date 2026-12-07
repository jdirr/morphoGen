"""The map of morphoGen (morphogen.architecture): every package in one layer, every module
of a themed package in one theme, every command in one stage, and the pages, the command
line and ``import morphogen`` that follow it."""

from pathlib import Path

import pytest

import morphogen as mg
from morphogen import architecture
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
    assert set(mg._LAZY) <= set(architecture.packages()) and "behaviours" in dir(mg)
    with pytest.raises(AttributeError):
        mg.nope


@pytest.mark.skipif(not DOCS.is_dir(), reason="the documentation is in the repository")
def test_the_page_follows_the_map():
    page = (DOCS / "architecture.md").read_text(encoding="utf-8")
    assert architecture.layers_table() in page
    assert architecture.stages_overview(markdown=True) in page
