"""What morphoGen finds on the machine (morphogen.doctor, ``morphogen doctor``): each program
found as its module finds it, the environment variables that name nothing, the versions that
the programs print, the packages located and loaded, the report and the command."""

import importlib.util
import json
import sys
from importlib.machinery import ModuleSpec
from pathlib import Path

import numpy as np
import pytest

from morphogen import doctor
from morphogen.cli import main

ROOT = Path(__file__).resolve().parents[1]
#: A command that prints the version of a program as CalculiX does
PRINTS = ("-c", "print('This is Version 2.22')")


def test_every_item_named_once_and_found_somehow():
    keys = [it.key for it in doctor.ITEMS]
    assert len(keys) == len(set(keys))
    for it in doctor.ITEMS:
        assert it.kind in doctor.KINDS and it.purpose and it.install
        assert doctor.item(it.key) is it and doctor.item(it.name) is it
        assert it.kind == "package" or it.key in doctor._PROGRAMS
    assert set(doctor._PROGRAMS) == {it.key for it in doctor.ITEMS if it.kind == "program"}


def test_items_by_any_of_their_names():
    assert doctor.item("ccx").key == "calculix"
    assert doctor.item("Code_Aster").key == doctor.item("run_aster").key == "code-aster"
    assert doctor.item("SKIMAGE").key == "scikit-image"
    assert doctor.item("cupy").key == "gpu"
    with pytest.raises(KeyError, match="did you mean calculix"):
        doctor.item("calculx")


@pytest.mark.skipif(not (ROOT / "pyproject.toml").is_file(), reason="in the repository")
def test_every_extra_has_its_item():
    import tomllib

    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extras = set(project["project"]["optional-dependencies"]) - {"all", "test", "docs", "dev"}
    installs = " ".join(it.install for it in doctor.ITEMS)
    assert {e for e in extras if f"morphogen[{e}]" not in installs} == set()


def test_a_program_named_by_its_variable(monkeypatch):
    monkeypatch.setenv("MORPHOGEN_CCX", sys.executable)
    monkeypatch.setitem(doctor._VERSIONS, "calculix", (PRINTS, doctor._VERSIONS["calculix"][1]))
    found = doctor.find("calculix")
    assert found.found and Path(found.where) == Path(sys.executable)
    assert found.version == "2.22" and found.detail == ""
    assert doctor.find("calculix", run=False).version == ""


def test_a_variable_that_names_nothing(monkeypatch, tmp_path):
    missing = str(tmp_path / "nope")
    monkeypatch.setenv("MORPHOGEN_CCX", missing)
    found = doctor.find("calculix")
    assert not found.found
    assert found.detail == f"MORPHOGEN_CCX names {missing}, which is not a program"
    monkeypatch.setenv("MORPHOGEN_MMG3D", missing)
    found = doctor.find("mmg")
    assert not found.found and missing in found.detail
    # ffmpeg_path passes over a wrong MORPHOGEN_FFMPEG: reported whatever is found instead
    monkeypatch.setenv("MORPHOGEN_FFMPEG", missing)
    assert "MORPHOGEN_FFMPEG names" in doctor.find("ffmpeg", run=False).detail
    # and find_openradioss a folder without an installation
    monkeypatch.setenv("OPENRADIOSS_PATH", str(tmp_path))
    assert f"OPENRADIOSS_PATH names {tmp_path}" in doctor.find("openradioss").detail


def test_openfoam_by_its_environment(monkeypatch, tmp_path):
    bashrc = tmp_path / "bashrc"
    bashrc.write_text("export WM_PROJECT=OpenFOAM\nexport WM_PROJECT_VERSION=v2412\n")
    monkeypatch.setenv("MORPHOGEN_OPENFOAM", str(bashrc))
    found = doctor.find("openfoam")
    assert found.found and found.where == str(bashrc) and found.version == "v2412"
    monkeypatch.setenv("MORPHOGEN_OPENFOAM", str(tmp_path / "nope"))
    found = doctor.find("openfoam")
    assert not found.found and "which is not a file" in found.detail


def test_versions_printed_by_programs(monkeypatch):
    assert doctor._version(sys.executable, PRINTS, r"Version\s+([0-9.]+)") == "2.22"
    assert doctor._version(sys.executable, ("-c", "pass"), r"Version\s+([0-9.]+)") == ""
    assert doctor._version("no-such-program-of-morphogen", (), r"(.*)") == ""
    monkeypatch.setattr(doctor, "TIMEOUT", 0.5)
    sleeps = ("-c", "import time; time.sleep(10); print('Version 1.0')")
    assert doctor._version(sys.executable, sleeps, r"Version\s+([0-9.]+)") == ""


def test_packages_located_and_loaded(monkeypatch):
    numpy = doctor.Item("numpy", "NumPy", "package", "numpy", "arrays", "pip install numpy")
    found = doctor.find(numpy)
    assert found.found and found.version == np.__version__
    assert Path(found.where) == Path(np.__file__).parent
    none = doctor.Item("nope", "Nope", "package", "morphogen_has_no_such_module", "", "")
    assert not doctor.find(none).found
    # gmsh installed whose library does not load (the GLU library missing on Linux)
    real = importlib.util.find_spec

    def find_spec(name, *args):
        if name == "gmsh":
            return ModuleSpec("gmsh", None, origin="/site/gmsh.py")
        return real(name, *args)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    monkeypatch.setattr(doctor, "_gmsh", lambda: "gmsh does not load: libGLU.so.1")
    found = doctor.find("gmsh")
    assert not found.found and found.detail == "gmsh does not load: libGLU.so.1"
    assert doctor.find("gmsh", run=False).found  # not imported: only located


def test_a_failing_check_is_a_finding(monkeypatch):
    def broken(run):
        raise RuntimeError("broken installation")

    monkeypatch.setitem(doctor._PROGRAMS, "blender", broken)
    found = doctor.find("blender")
    assert not found.found and found.detail == "the check failed: broken installation"


def test_the_report():
    calculix, gmsh = doctor.item("calculix"), doctor.item("gmsh")
    findings = [
        doctor.Finding(calculix, True, "/opt/calculix/bin/ccx", "2.22"),
        doctor.Finding(gmsh, False, detail="gmsh does not load: libGLU.so.1"),
    ]
    text = doctor.report(findings, versions={"morphogen": "1.3.0", "platform": "Linux"}, width=80)
    lines = text.splitlines()
    assert lines[:2] == ["morphogen 1.3.0", "on Linux"]
    assert "Programs:" in lines and "Python packages:" in lines
    assert any(line.startswith("  found    CalculiX 2.22 (ccx): runs") for line in lines)
    assert "           /opt/calculix/bin/ccx" in lines
    assert any(line.startswith("  missing  gmsh: CAD files") for line in lines)
    assert "           gmsh does not load: libGLU.so.1" in lines
    assert "apt install libglu1-mesa" in text  # how to install what is missing
    assert "\n\n1 of 2 found. morphoGen needs none of them" in text
    assert text.isascii() and max(len(line) for line in lines) <= 80


def test_every_item_used_here_checked():
    findings = doctor.check(run=False)
    assert [f.item for f in findings] == [it for it in doctor.ITEMS if it.used_here()]
    assert all(isinstance(f.as_dict()["found"], bool) for f in findings)


def test_the_command(monkeypatch, capsys):
    assert main(["doctor", "--quick"]) == 0
    out = capsys.readouterr().out
    assert "Programs:" in out and "Python packages:" in out and " found." in out
    monkeypatch.setitem(doctor._PROGRAMS, "calculix", lambda run: (False, "", "", ""))
    assert main(["doctor", "ccx"]) == 1  # a program named and missing
    assert "missing  CalculiX" in capsys.readouterr().out
    monkeypatch.setitem(doctor._PROGRAMS, "calculix", lambda run: (True, "/bin/ccx", "2.22", ""))
    assert main(["doctor", "calculix", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["versions"]["morphogen"] and out["items"][0]["found"]
    assert out["items"][0]["version"] == "2.22" and out["items"][0]["key"] == "calculix"
    assert main(["doctor", "calculx"]) == 2
    assert "did you mean calculix" in capsys.readouterr().err
