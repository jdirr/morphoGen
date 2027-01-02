"""The buckling of periodic solid cells: a slab against its closed form, the microbuckling of a
laminate against Rosen's formula, two cells against the waves of one, a gyroid of thin walls."""

import numpy as np
import pytest

from helpers import box_mesh
from morphogen.homogenization import VOID, Material, cell_buckling
from morphogen.homogenization.cell_buckling import zone_corners
from morphogen.homogenization.plate_buckling import laminate_buckling
from morphogen.image import VoxelImage
from morphogen.mesh import sheet_mesh

SOLID = Material(young=1.0, poisson=0.3)


def test_a_slab_in_its_cell():
    """A slab of a tenth of its cell, free on both sides, compressed along x: waves along x at
    the load of the plate by semi-analytical elements (Kirchhoff's ``D k^2`` less the shear and
    the rotations); the strain of the first mode; no buckling in tension, nor any stress across
    the slab."""
    phases = np.zeros((12, 2, 10), dtype=int)
    phases[:, :, 4] = 1
    image = VoxelImage(phases.astype(np.uint8), spacing=(1 / 12, 1 / 12, 0.1), periodic=True)
    k = np.pi / image.size[0]
    found = cell_buckling(image, {0: VOID, 1: SOLID}, {"11": -1.0}, [[k, 0.0, 0.0]], modes=1)
    plate = laminate_buckling([(0.1, SOLID)], [-1.0, 0.0, 0.0], [[k, 0.0]], modes=1)[0, 0]
    assert found.factor == pytest.approx(plate, rel=0.01)
    # ten slabs of a tenth carry the load: the strains are those of the solid under ten times it
    np.testing.assert_allclose(found.strains[:2], [-10.0, 3.0], rtol=1e-6)
    assert found.strain[0] == pytest.approx(-10.0 * found.factor)
    pulled = cell_buckling(image, {0: VOID, 1: SOLID}, {"11": 1.0}, [[k, 0.0, 0.0]], modes=1)
    assert pulled.factor > 20 * found.factor
    with pytest.raises(ValueError, match="does not carry"):
        cell_buckling(image, {0: VOID, 1: SOLID}, {"33": -1.0}, [[k, 0.0, 0.0]])


def test_microbuckling_of_a_laminate():
    """Stiff layers in a matrix a thousand times softer, compressed along them: the long waves
    come at the shear modulus of the laminate (Rosen 1965), to the order of it over the moduli of
    the layers."""
    mesh = box_mesh((2, 2, 4), upper=(1.0, 1.0, 1.0), phase=lambda x: (x[:, 2] > 0.5) + 1)
    soft = Material(young=1e-3, poisson=0.3)
    shear = 1 / (0.5 / (1e-3 / 2.6) + 0.5 / (1.0 / 2.6))
    k = [[0.005, 0.0, 0.0], [0.0, 0.005, 0.0]]  # (long: the layers hardly bend)
    found = cell_buckling(mesh, {1: soft, 2: SOLID}, {"11": -1.0}, k, modes=1)
    assert found.factors[0, 0] == pytest.approx(shear, rel=2e-3)
    np.testing.assert_allclose(found.wave, k[0])


def test_two_cells_hold_the_waves_of_one():
    """The modes repeated in every cell of two cells are those of one at the centre and at the
    face of its zone."""

    def holes(x):
        return (np.linalg.norm(np.mod(x[:, :2], 1.0) - 0.5, axis=1) < 0.36).astype(int)

    materials = {0: SOLID, 1: VOID}
    one = box_mesh((8, 8, 2), upper=(1.0, 1.0, 1.0), phase=holes)
    two = box_mesh((16, 8, 2), upper=(2.0, 1.0, 1.0), phase=holes)
    single = cell_buckling(one, materials, {"22": -1.0}, [[0, 0, 0], [np.pi, 0, 0]], modes=2)
    double = cell_buckling(two, materials, {"22": -1.0}, [[0, 0, 0]], modes=3)
    expected = np.sort(single.factors.ravel())[:3]
    np.testing.assert_allclose(double.factors[0], expected, rtol=1e-3)
    np.testing.assert_allclose(double.strains, single.strains, rtol=1e-3, atol=1e-9)


def test_a_gyroid_of_thin_walls():
    """Walls of 6 % of the cell buckle at 14 % of strain: glassy polymers yield before."""
    mesh = sheet_mesh("gyroid", 0.06, cells=8)
    corners = zone_corners(mesh.size)
    assert corners.shape == (8, 3) and not corners[0].any()
    found = cell_buckling(mesh, {1: Material(young=1.0, poisson=0.36)}, {"33": -1.0},
                          corners[[0, 4]], modes=1)  # fmt: skip
    assert found.factor == pytest.approx(0.00836, rel=0.07)
    assert -found.strain[2] == pytest.approx(0.134, rel=0.07)


def test_waves_by_rows_or_by_names():
    """A full solid shears at its modulus whatever the wave; a path by its corners."""
    mesh = box_mesh((2, 2, 2), upper=(1.0, 1.0, 1.0))
    path = cell_buckling(mesh, {0: SOLID}, {"11": -1.0}, ("G", "X"), points=3, modes=1)
    assert len(path.factors) == len(path.distance) >= 3 and len(path.labels) == 2
    rows = cell_buckling(mesh, {0: SOLID}, {"11": -1.0}, path.wavevectors[1:].tolist(), modes=1)
    np.testing.assert_allclose(rows.factors, path.factors[1:])
    np.testing.assert_allclose(rows.factors, 1 / 2.6, rtol=1e-6)


def test_errors():
    mesh = box_mesh((2, 2, 2))
    with pytest.raises(TypeError, match="periodic cell"):
        cell_buckling(np.zeros((2, 2, 2)), {0: SOLID}, {"11": -1.0})
    with pytest.raises(ValueError, match="components among"):
        cell_buckling(mesh, {0: SOLID}, {"zz": -1.0})
    with pytest.raises(ValueError, match="six components"):
        cell_buckling(mesh, {0: SOLID}, np.zeros(6))
    with pytest.raises(ValueError, match="order"):
        cell_buckling(mesh, {0: SOLID}, {"11": -1.0}, order=3)
    with pytest.raises(ValueError, match="three components"):
        cell_buckling(mesh, {0: SOLID}, {"11": -1.0}, [[1.0, 0.0]])
