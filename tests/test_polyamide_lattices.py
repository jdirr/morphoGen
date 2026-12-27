"""The published tests of sintered polyamide 12 (morphogen.validation.polyamide_lattices): the
measures of a curve, the reading of the files of the record, the table shipped against the
paper, the cell as designed, and the surface settings of its struts."""

from __future__ import annotations

import io
import math
import urllib.error
import zipfile

import numpy as np
import pytest

from morphogen.lattices import SINTERED_PA12, effective_diameters
from morphogen.validation import polyamide_lattices as pl


def test_measures_of_a_curve():
    """A foot, a straight part of known slope and a plateau: its slope and its peak."""
    strain = np.linspace(0.0, 0.1, 1001)
    stress = np.minimum(np.maximum(strain - 0.005, 0.0) * 800.0, 40.0) + 1e-6 * strain
    modulus, strength, at = pl.measure(strain, stress)
    assert modulus == pytest.approx(800.0, rel=1e-6)
    assert strength == pytest.approx(40.0, rel=1e-6) and at == pytest.approx(0.1)
    assert pl.steepest(strain, stress) == pytest.approx(800.0, rel=1e-6)


def test_read_the_files_of_a_record():
    """An archive in the layout of the record: a strut and a cell, the rows of macOS and the
    pictures left aside, the sizes read beside their names or in them."""
    strut = "Diameter (mm):\t1.0\t\t\t\nHeight (mm):\t5\n\nTime\tExtension\tLoad\n(s)\t(mm)\t(N)\n"
    area = 0.25 * math.pi
    strut += "".join(f"{i}\t{0.005 * i}\t{700.0 * 0.001 * i * area}\n" for i in range(60))
    cell = "Thickness (mm):\t8.0\nWidth (mm): \t8.0\nHeight (mm): 9.0\n\nTime\tExtension\tLoad\n"
    cell += "".join(f"{i}\t{0.007 * i}\t{30.0 * 0.001 * i * 64.0}\n" for i in range(60))
    out = io.BytesIO()
    root = "2024_ADDMA_SampleDim_PA12"
    with zipfile.ZipFile(out, "w") as z:
        z.writestr(
            f"{root}/x/Strut_tensile_tests_INSTRON/1p0mm_diameter/1p67E-1_s-1/10V-3_T.csv", strut
        )
        z.writestr(f"{root}/Fig5a/1p0mm/C3_1N_PA12.csv", cell)
        z.writestr(f"{root}/Fig5a/1p0mm/._C3_1N_PA12.csv", b"\x00\x05")
        z.writestr(f"{root}/Fig5b/Lattice.png", b"")
    one, two = sorted(pl.read_tests(out.getvalue()), key=lambda t: t.kind, reverse=True)
    assert (one.kind, one.diameter, one.direction, one.rate) == ("strut", 1.0, "V", 0.167)
    assert one.modulus == pytest.approx(700.0) and one.strength == pytest.approx(41.3)
    assert (two.kind, two.name, two.rate) == ("cell", "C3_1N", pl.RATE)
    assert two.modulus == pytest.approx(30.0) and two.strength == pytest.approx(1.77)


def test_shipped_measures_against_the_paper():
    """230 struts, 17 cells and 9 lattices; the moduli of the cells within 13 % of those of
    the paper, their strengths within 9 %, the lattices about its 36 MPa."""
    tests = pl.pa12_tests()
    count = {kind: len(pl.pa12_tests(kind)) for kind in ("strut", "cell", "lattice")}
    assert count == {"strut": 230, "cell": 17, "lattice": 9} and len(tests) == 256
    for d, row in pl.CELLS.items():
        mine = [t for t in pl.pa12_tests("cell") if t.diameter == d]
        assert np.mean([t.modulus for t in mine]) == pytest.approx(row["modulus"], rel=0.13), d
        assert np.mean([t.strength for t in mine]) == pytest.approx(row["strength"], rel=0.09), d
    lattices = [t.modulus for t in pl.pa12_tests("lattice")]
    assert np.mean(lattices) == pytest.approx(pl.LATTICES[0.5]["modulus"], rel=0.12)
    assert {t.direction for t in pl.pa12_tests("strut")} == {"H", "T", "V"}


@pytest.mark.slow
def test_the_cell_as_designed():
    """The FFT solver on the cell with its plates, 8 voxels across a strut: the modulus of the
    paper's own FFT computation on 256³ voxels, 85.15 MPa, within 2 %."""
    from morphogen.homogenization import VOID, Material, homogenize

    image = pl.cell_image(8)
    assert image.data.shape == (68, 68, 72)
    result = homogenize(
        image, {0: VOID, 1: Material(**pl.BULK)}, properties=["stiffness"], tol=1e-4
    )
    modulus = result["stiffness.periodic"]["E3"] * (68 / 64) ** 2 * 7 / 9
    assert modulus == pytest.approx(pl.CELLS[1.0]["design"], rel=0.02)


def test_sintered_struts_have_the_diameters_of_their_tomographies():
    """The settings ``SINTERED_PA12``: the nine diameters of table 4 to 0.05 mm, the flat struts
    the thickest."""
    gaps = []
    for d, measured in pl.STRUT_DIAMETERS.items():
        size = 0.75 if d == 0.7 else d
        rows = effective_diameters(size, [0.0, 45.0, 90.0], SINTERED_PA12, seeds=(0,), length=0.8,
                                   voxel_size=0.05, bending=False, tol=1e-2)  # fmt: skip
        got = {k: r["volume"] for k, r in zip("HTV", rows, strict=True)}
        assert got["H"] > got["T"] > got["V"]
        gaps += [got[k] - measured[k] for k in "HTV"]
    assert np.sqrt(np.mean(np.square(gaps))) < 0.05


def test_record_of_zenodo(tmp_path):
    """The archive fetched, and the table shipped made again from it."""
    try:
        path = pl.fetch(tmp_path)
    except urllib.error.HTTPError as error:
        if error.code in (404, 410):
            raise
        pytest.skip(f"Zenodo cannot be reached: {error}")
    except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
        pytest.skip(f"Zenodo cannot be reached: {error}")
    text = pl.prepare_tests(path)
    from importlib import resources

    shipped = resources.files("morphogen.validation") / "data" / "pa12_lattice_tests.csv"
    assert text == shipped.read_text(encoding="utf-8")
    assert pl.fetch(tmp_path) == path  # kept
