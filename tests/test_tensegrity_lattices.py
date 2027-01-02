"""The compressions of printed lattices of tensegrity-inspired cells
(morphogen.validation.tensegrity_lattices): the shipped curves against the values of their
paper, the lattices rebuilt, their cells as solids, and their frames (theory.md §500 to §502,
docs/case_tensegrity_lattices.md)."""

from __future__ import annotations

import json
import zipfile

import numpy as np
import pytest

from morphogen.lattices import affine_stiffness, joined
from morphogen.lattices.zones import zones_of
from morphogen.validation import tensegrity_lattices as tl


@pytest.mark.parametrize("name", tl.SPECIMENS)
def test_the_curves_against_the_paper(name):
    """The means of the shipped curves: the peaks and their places to 4 % of those read on the
    mean curves of the paper, the stiffness, defined otherwise there, to 11 %."""
    m, paper = tl.measured(name), tl.SPECIMENS[name]
    assert m["tests"] == (4 if name == "regular" else 5)
    assert m["peak"][0] == pytest.approx(paper["peak"], rel=0.02)
    assert m["at"][0] == pytest.approx(paper["at"], rel=0.04)
    assert m["stiffness"][0] == pytest.approx(paper["stiffness"], rel=0.11)
    assert m["toe"][0] < 0.7 and m["work"][0] < m["peak"][0] * m["at"][0]
    for c in tl.compressions(name):
        assert np.all(np.diff(c.displacement) >= 0) and c.load[0] < 0.02 * c.peak


def test_the_curves_read_again(tmp_path):
    """A record of the same form, in an archive and in a folder: a curve of known slope, seating
    and peak is measured right, whole and thinned, and the shipped file is written and read."""
    u = np.linspace(0.0, 3.0, 400)
    f = np.where(u < 2.4, np.maximum(u - 0.2, 0.0) * 500.0, 200.0)
    rows = ["Time [s];Load [N];Displacement [mm]"]
    rows += [f"{t};{b:.5f};{a:.5f}" for t, (a, b) in enumerate(zip(u, f, strict=True))]
    text = "\ufeff" + "\r\n".join(rows) + "\r\n"
    for name in ("M_oct1_1_uni", "M_oct2_1_uni_F"):
        (tmp_path / f"{name}_RawData_2.csv").write_text(text, encoding="utf-8", newline="")
    with zipfile.ZipFile(tmp_path / "record.zip", "w") as z:
        z.writestr("data/M_oct1_1_uni_RawData_1.csv", text.encode())
    folder, archive = tl.read_tests(tmp_path), tl.read_tests(tmp_path / "record.zip")
    assert [(c.specimen, c.test) for c in folder] == [("regular", 2), ("rotated", 2)]
    assert [(c.specimen, c.test) for c in archive] == [("regular", 1)]
    whole, thin = archive[0], tl.read_tests(tmp_path, thinned=0.002)[0]
    assert len(thin.load) < 10 < len(whole.load)
    for c in (whole, thin):
        assert c.stiffness == pytest.approx(500.0, rel=1e-3)
        assert c.toe == pytest.approx(0.2, abs=2e-3)
        assert c.peak == pytest.approx(500.0 * (c.at - 0.2), rel=1e-4)
        assert c.work == pytest.approx(0.5 * 500.0 * (c.at - 0.2) ** 2, rel=3e-3)
    gap = np.interp(whole.displacement, thin.displacement, thin.load) - whole.load
    assert np.abs(gap).max() <= 0.002 * whole.peak * (1 + 1e-9)
    written = tl.prepare_tests(tmp_path, tmp_path / "out.csv").read_text(encoding="utf-8")
    assert written.startswith("# Compressions") and "\nrotated,2,0,0\n" in written
    with pytest.raises(ValueError, match="none of the curves"):
        (tmp_path / "empty").mkdir()
        tl.read_tests(tmp_path / "empty")


def test_the_lattices():
    """One connected part each; the sizes of the specimens; the members of the thicker cells;
    the layer that is turned."""
    sizes = {
        "regular": (60.0, 60.0, 60.0),
        "rotated": (74.8, 64.8, 60.0),
        "concentric": (74.8, 64.8, 60.0),
    }
    for name in tl.SPECIMENS:
        s = tl.lattice(name)
        assert joined(s)["parts"] == 1
        if name in sizes:
            assert np.allclose(np.ptp(s.nodes, axis=0), sizes[name], atol=0.05)
    zones = zones_of(tl.lattice("concentric"))
    assert np.bincount(zones).tolist() == [4, 28, 184]
    layer = tl.lattice("soft_layer")
    assert np.ptp(layer.nodes[:, 2]) == pytest.approx(50.0 + 20.0 / np.sqrt(5.0))
    assert np.bincount(zones_of(layer)).tolist() == [72, 36, 108]
    for name, kinds in ((n, a["cells"]) for n, a in tl.SPECIMENS.items()):
        assert set(kinds) <= set(tl.CELLS), name


def test_the_cells_as_solids():
    """The shipped stiffness of the solids: below the affine estimate for thin members, a
    density below that of the struts counted whole, and the regular cell computed again on a
    coarse grid."""
    for name in tl.CELLS:
        c, density = tl.solid(name)
        assert np.allclose(c, c.T) and np.linalg.eigvalsh(c).min() > 0
        cell = tl.cell(name)
        whole = cell.volume_first_order() / float(np.prod(cell.upper - cell.lower))
        assert 0.75 * whole < density < whole
        if "thick" not in name:
            upper = affine_stiffness(cell, tl.RESIN)
            assert 1 / np.linalg.inv(upper)[2, 2] > 1 / np.linalg.inv(c)[2, 2]
    c, density = tl.solid("rotated", young=1.0)
    assert -np.linalg.inv(c)[0, 2] / np.linalg.inv(c)[2, 2] < -0.2  # it shrinks across


def test_the_solids_computed_again(tmp_path, monkeypatch):
    shipped = tl.solid("regular", young=1.0)
    monkeypatch.setattr(tl, "CELLS", ("regular",))
    path = tl.prepare_solids(tmp_path / "cells.json", shape=32, tol=1e-3)
    again = json.loads(path.read_text(encoding="utf-8"))["cells"]["regular"]
    assert again["voxels"] == 32
    assert again["density"] == pytest.approx(shipped[1], rel=1e-3)
    young = [1 / np.linalg.inv(c)[2, 2] for c in (np.array(again["stiffness"]), shipped[0])]
    assert young[0] == pytest.approx(young[1], rel=0.1)


def test_the_lattices_pressed():
    """Plain beams: the soft layer costs the stiffness what the paper's simulation finds, the
    thicker cells gain less; the work of the load is the energy of the struts, and the square
    presses twelve nodes."""
    k = {}
    for name, about in tl.SPECIMENS.items():
        k[name], result = tl.pressed(tl.lattice(name), about["central"], joints="none")
        assert result.energy == pytest.approx(0.5 * k[name], rel=1e-6)
        pushed = np.isclose(result.displacements[:, 2], -1.0, atol=1e-12)
        if about["central"]:
            assert pushed.sum() == 12
    assert k["soft_layer"] / k["regular"] == pytest.approx(2900.0 / 3610.0, abs=0.02)
    assert 1.8 < k["concentric"] / k["rotated"] < 2.25
    assert k["regular"] == pytest.approx(0.0421 * 2000.0 * 60.0, rel=0.02)


def test_refusals():
    with pytest.raises(ValueError, match="specimen: one of"):
        tl.lattice("octet")
    with pytest.raises(ValueError, match="specimen: one of"):
        tl.compressions("octet")
    for function in (tl.cell, tl.solid):
        with pytest.raises(ValueError, match="cell: one of"):
            function("octet")
