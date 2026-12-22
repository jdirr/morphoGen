"""The sections of homogenized plates for the codes of structures (``morphogen.io.shells``):
the stiffness of a periodic plate as Abaqus' ``*SHELL GENERAL SECTION`` given by its 21
terms (the upper triangle by columns, eight per line) and its transverse shear as
``*TRANSVERSE SHEAR STIFFNESS`` (K11, K22, K12), read back to round-off; the section of
each realization of a run (``outputs.shell_section``)."""

from __future__ import annotations

import csv

import numpy as np
import pytest

from helpers import box_mesh
from morphogen.config import ConfigError, load_config
from morphogen.homogenization import Material
from morphogen.homogenization.plates import plate_stiffness
from morphogen.io import abaqus_section, read_abaqus_section, write_abaqus_section


def _numbered() -> dict:
    """A symmetric stiffness whose terms tell their place, D_ij = 10 i + j (i <= j)."""
    tensor = np.zeros((6, 6))
    for i in range(6):
        for j in range(i, 6):
            tensor[i, j] = tensor[j, i] = 10 * (i + 1) + (j + 1)
    return {"tensor": tensor, "thickness": 1.5}


def test_the_order_of_the_terms_of_a_general_section():
    """D11, D12, D22, D13, D23, D33, D14, D24 on the first line, D34 ... D16 on the second,
    D26 ... D66 on the third (Abaqus' order: the upper triangle by columns); no transverse
    shear without that of the plate; the name of the element set checked."""
    text = abaqus_section(_numbered(), elset="PANEL", comment="a test\nof two lines")
    lines = [line for line in text.splitlines() if not line.startswith("**")]
    assert lines[0] == "*SHELL GENERAL SECTION, ELSET=PANEL"
    assert lines[1] == "11, 12, 22, 13, 23, 33, 14, 24"
    assert lines[2] == "34, 44, 15, 25, 35, 45, 55, 16"
    assert lines[3] == "26, 36, 46, 56, 66" and len(lines) == 4
    assert text.startswith("** a test\n** of two lines\n")
    assert "TRANSVERSE" not in text
    for bad in ("", "TWO WORDS", "A,B"):
        with pytest.raises(ValueError, match="elset"):
            abaqus_section(_numbered(), elset=bad)
    with pytest.raises(ValueError, match="6 x 6"):
        abaqus_section({"tensor": np.eye(3)})


def test_the_section_of_a_bimetal_read_back(tmp_path):
    """A bimetal of moduli 10 and 30 homogenized with its transverse shear: its stiffness
    (B nonzero) and its shear stiffness written and read back to the 13 digits of the file;
    a section of a material in the same file is left to Abaqus."""
    mesh = box_mesh((2, 2, 8), upper=(1.0, 1.0, 0.8), order=2,
                    phase=lambda c: (c[:, 2] > 0.4).astype(int))  # fmt: skip
    mats = {0: Material(young=10.0, poisson=0.3), 1: Material(young=30.0, poisson=0.3)}
    plate = plate_stiffness(mesh, mats, shear=True)
    path = write_abaqus_section(tmp_path / "deep" / "section.inp", plate, elset="SKIN")
    text = path.read_text()
    assert "*TRANSVERSE SHEAR STIFFNESS" in text
    with path.open("a") as stream:  # another section, of a material: not one of these
        stream.write("*SHELL GENERAL SECTION, ELSET=OTHER, MATERIAL=STEEL\n1.0, 5\n")
    back = read_abaqus_section(path)
    assert list(back) == ["SKIN"]
    scale = np.abs(plate["tensor"]).max()
    assert back["SKIN"]["tensor"] == pytest.approx(plate["tensor"], abs=1e-12 * scale)
    assert np.abs(back["SKIN"]["tensor"][:3, 3:]).max() > 0.1  # (B: the bimetal bends)
    shear = plate["shear_stiffness"]
    assert back["SKIN"]["shear_stiffness"] == pytest.approx(shear, rel=1e-12)
    lean = {k: v for k, v in plate.items() if k != "shear_stiffness"}
    write_abaqus_section(tmp_path / "lean.inp", lean)
    assert "shear_stiffness" not in read_abaqus_section(tmp_path / "lean.inp")["PLATE"]


def _has_mmg() -> bool:
    from morphogen.mesh.conforming import has_mmg

    return has_mmg()


@pytest.mark.skipif(not _has_mmg(), reason="MMG (pymmg) is not installed")
def test_the_section_of_each_realization_of_a_run(tmp_path):
    """``outputs.shell_section``: the plate of each realization of a run written for Abaqus
    (``<name>_<index>_section.inp``) with its shear, as its row has it; refused without the
    stiffness of a plate."""
    from morphogen.pipeline import run

    data = {"model": {"type": "random_laminate", "thickness": 0.3, "spacing": 0.5, "axis": 2},
            "domain": {"size": [1.0, 1.0, 1.6], "periodic": True}, "seed": 3,
            "mesh": {"size": 0.4},
            "homogenization": {"method": "fe", "boundary_conditions": ["periodic"],
                               "properties": ["plate_shear"],
                               "materials": {0: {"young": 10.0, "poisson": 0.3},
                                             1: {"young": 40.0, "poisson": 0.2}}},
            "outputs": {"directory": str(tmp_path / "out"), "name": "laminate",
                        "shell_section": True}}  # fmt: skip
    outdir = run(load_config(data, base_dir=tmp_path))
    written = sorted(outdir.glob("*_section.inp"))
    assert [w.name for w in written] == ["laminate_0000_section.inp"]
    section = read_abaqus_section(written[0])["PLATE"]
    with open(outdir / "results.csv", encoding="utf-8", newline="") as stream:
        row = {k: float(v) for k, v in next(csv.DictReader(stream)).items() if v}
    assert section["shear_stiffness"][0, 0] == pytest.approx(row["plate_shear.periodic.F11"])
    data["homogenization"]["properties"] = ["plate_conductance"]
    data["homogenization"]["materials"] = {0: {"conductivity": 1.0}, 1: {"conductivity": 2.0}}
    with pytest.raises(ConfigError, match="shell_section"):
        load_config(data, base_dir=tmp_path)
