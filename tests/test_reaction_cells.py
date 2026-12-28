"""The cells grown by reaction and diffusion (``validation.reaction_cells``) on cells made here: the
database (309 MB) is compared in ``examples/reaction_cells.py``."""

import hashlib
import zipfile

import numpy as np
import pytest

from morphogen.validation import reaction_cells as rc


def _database(path, rows=3):
    h5py = pytest.importorskip("h5py")
    rng = np.random.default_rng(0)
    data = {"parameters": rng.random((rows, 4)), "effective_properties": rng.random((rows, 7)),
            "matrices": rng.integers(0, 2, (rows, 8, 8), dtype=np.uint8)}  # fmt: skip
    with h5py.File(path, "w") as file:
        for name, table in data.items():
            file[name] = table
    return data


def test_the_database_read_out_of_its_archive(tmp_path, monkeypatch):
    data = _database(tmp_path / "source.h5")
    content = (tmp_path / "source.h5").read_bytes()
    folder = tmp_path / "data"
    folder.mkdir()
    archive = folder / rc.RECORD["cells"][0].split("/")[-1]
    with zipfile.ZipFile(archive, "w") as out:
        out.writestr(rc.DATABASE[0], content)
    record = (rc.RECORD["cells"][0], archive.stat().st_size,
              hashlib.sha256(archive.read_bytes()).hexdigest())  # fmt: skip
    monkeypatch.setattr(rc, "RECORD", {"cells": record})
    monkeypatch.setattr(rc, "DATABASE", (rc.DATABASE[0], "0" * 64))
    with pytest.raises(OSError, match="SHA-256"):
        rc.fetch(folder)
    assert sorted(p.name for p in folder.iterdir()) == [archive.name]
    monkeypatch.setattr(rc, "DATABASE", (rc.DATABASE[0], hashlib.sha256(content).hexdigest()))
    path = rc.fetch(folder)
    archive.unlink()
    assert rc.fetch(folder) == path  # kept: the archive is not asked for again
    found = rc.read(path)
    assert set(found) == {"parameters", "properties"}
    np.testing.assert_array_equal(found["properties"], data["effective_properties"])
    some = rc.read(path, [2, 0])
    np.testing.assert_array_equal(some["cells"], data["matrices"][[2, 0]])
    np.testing.assert_array_equal(some["parameters"], data["parameters"][[2, 0]])


def test_the_two_scales_of_the_shear_moduli():
    """An isotropic solid of Young's modulus e over the material's and the Poisson's ratio of the
    material: its shear modulus published over that of the material taken with 0.33, or over its
    Young's modulus, comes back as e."""
    e = np.array([1.0, 0.4, 0.4, 0.1])
    properties = np.zeros((4, 7))
    properties[:, 0] = properties[:, 1] = properties[:, 3] = e
    properties[:, 4:] = rc.POISSON
    properties[:, 2] = e / (2 * (1 + rc.POISSON))  # over the Young's modulus
    properties[[1, 3], 2] *= 2 * (1 + rc.SHEAR_POISSON)  # over the shear modulus with 0.33
    assert rc.by_young(properties).tolist() == [True, False, True, False]
    np.testing.assert_allclose(rc.shear(properties), e)


def test_the_stiffness_of_a_laminate():
    """Layers along x, half material and half void: the exact stiffness along them, half that of the
    material, with its Poisson's ratio, and none across them. All material: the material itself."""
    full = rc.stiffness(np.ones((4, 4), dtype=np.uint8), 1)
    assert full["Ex"] == pytest.approx(1.0) and full["Ey"] == pytest.approx(1.0)
    assert full["Gxy"] == pytest.approx(1.0) and full["nu_xy"] == pytest.approx(rc.POISSON)
    layers = np.zeros((8, 8), dtype=np.uint8)
    layers[:4] = 1  # rows: the material runs along the columns, x
    assert rc.spans(layers) == (True, False)
    assert rc.spans(layers.T) == (False, True)
    assert rc.spans(np.eye(8, dtype=np.uint8)) == (False, False)  # joined by their corners alone
    # a wall along each axis: at least the walls along x, at most the bound of Voigt
    walls = np.zeros((16, 16), dtype=np.uint8)
    walls[:4] = walls[:, :2] = 1
    found = rc.stiffness(walls, 2)
    assert 4 / 16 < found["Ex"] < walls.mean() and 2 / 16 < found["Ey"] < found["Ex"]
    # the ratios are those of a symmetric law
    assert found["nu_xy"] / found["Ex"] == pytest.approx(found["nu_yx"] / found["Ey"], rel=1e-3)
    turned = rc.stiffness(walls.T, 2)
    assert turned["Ey"] == pytest.approx(found["Ex"], rel=1e-3)
    assert turned["Gxy"] == pytest.approx(found["Gxy"], rel=1e-3)


def test_the_moduli_as_published():
    """The cell 94546 of the database, material but for a diamond of 13 x 13 pixels: its published
    moduli (CC BY 4.0) come back. The authors' elements keep a uniform strain, and their Young's
    moduli, without shear, are above those of a cell free to shear when stretching shears it."""
    full = rc.as_published(np.ones((4, 4), dtype=np.uint8))
    assert [full[k] for k in ("Ex", "Ey", "Gxy")] == pytest.approx([1.0] * 3)
    assert full["nu_xy"] == pytest.approx(rc.POISSON) and full["nu_yx"] == full["nu_xy"]
    cell = np.ones((200, 200), dtype=np.uint8)
    for row, half in zip(range(88, 101), (0, 1, 1, 2, 3, 5, 6, 5, 3, 2, 1, 1, 0), strict=True):
        cell[row, 70 - half : 71 + half] = 0
    found = rc.as_published(cell)
    assert found["Ex"] == pytest.approx(0.9913970703, rel=1e-7)
    assert found["Ey"] == pytest.approx(0.9913970703, rel=1e-7)
    assert found["Gxy"] == pytest.approx(0.9940489673, rel=1e-7)
    # a band along the diagonal: stretched, it shears
    i, j = np.indices((12, 12))
    band = ((i - j) % 12 < 5).astype(np.uint8)
    band[:2] = band[:, :2] = 1
    held = rc.as_published(band)
    free = 1 / np.linalg.inv(rc._law(band, 2, 1e-5, 20000, authors=True)).diagonal()
    assert held["Ex"] > 1.1 * free[1] and held["Ey"] > 1.1 * free[0]
    assert held["Gxy"] == pytest.approx(2 * (1 + rc.POISSON) * free[2])  # free to stretch
    assert held["nu_xy"] / held["Ex"] == pytest.approx(held["nu_yx"] / held["Ey"], rel=1e-3)


def test_the_stiffness_extrapolated():
    """A square hole: the stiffness falls with the size of the elements, each division by two by a
    smaller share that comes down to ``2^CORNER``, the order of its corners; the extrapolation of
    two meshes takes four fifths of the error of the finer one away."""
    cell = np.ones((8, 8), dtype=np.uint8)
    cell[2:6, 2:6] = 0
    levels = np.array([rc.stiffness(cell, r)["Ex"] for r in (1, 2, 4, 8, 16)])
    steps = -np.diff(levels)
    assert (steps > 0).all()
    ratios = steps[:-1] / steps[1:]
    assert 2**rc.CORNER < ratios[2] < ratios[1] < ratios[0] < 2.4
    limit = levels[4] - steps[3] / (2**rc.CORNER - 1)
    assert abs(rc.converged(cell, 2)["Ex"] - limit) < 0.2 * abs(levels[2] - limit)


def test_a_cell_grown_from_its_parameters():
    """The same seed grows the same cell; the stripes of a set of the database, of its density
    (0.531 to 0.535 over the repeats) and its wavelength (5.97 to 6.01 pixels)."""
    parameters = (0.179639, 0.062425, 0.058535, 0.062655)
    cell = rc.grow(parameters, 3, steps=6000, side=64)
    np.testing.assert_array_equal(cell, rc.grow(parameters, 3, steps=6000, side=64))
    assert cell.shape == (64, 64) and set(np.unique(cell)) == {0, 1}
    assert cell.mean() == pytest.approx(0.532, abs=0.03)
    assert rc.wavelength(cell) == pytest.approx(6.0, rel=0.05)
    assert np.isnan(rc.wavelength(np.ones((8, 8))))
    x = np.arange(60)
    stripes = np.broadcast_to(np.sin(2 * np.pi * x / 12), (60, 60))
    assert rc.wavelength(stripes) == pytest.approx(12.0)


def test_the_cells_that_share_their_parameters():
    a, b = (0.1, 0.2, 0.3, 0.4), (0.1, 0.2, 0.3, 0.5)
    groups = rc.repeated(np.array([a, b, a, a, b]), least=3)
    assert [g.tolist() for g in groups] == [[0, 2, 3]]
