"""Finite specimens of plane cells (morphogen.homogenization.plane_specimens): uniform fields in
small and large displacements against their closed forms, the work of the grips against the
energy, and the periodic cell against the solver of morphogen.homogenization.plane."""

import math

import numpy as np
import pytest

from morphogen.homogenization import Material
from morphogen.homogenization.core import Loading
from morphogen.homogenization.plane import PlaneElasticProblem
from morphogen.homogenization.plane_specimens import (
    PlaneCell,
    PlaneSpecimen,
    element_stiffness,
    integration_points,
    plane_stiffness,
)
from morphogen.mesh.triangles import TriMesh, rectangle_mesh, section_mesh
from morphogen.models.auxetics import AuxeticLattice, reentrant_honeycomb
from morphogen.models.ribs import lattice_ribs, rib_piece

NYLON = Material(young=2.0, poisson=0.35)


def strip(order=2, shape=(3, 6)):
    """A strip of 3 by 10."""
    return rectangle_mesh((0.0, 0.0), (3.0, 10.0), shape, periodic=False, order=order)


def lattice(thickness=0.2, radius=0.05, **options):
    return AuxeticLattice(rib_length=1.0, angle=-30.0, length_ratio=2.0, thickness=thickness,
                          corner_radius=radius, **options)  # fmt: skip


def piece(size=0.12):
    """A cell of the lattice between two stems."""
    model = lattice()
    centre = np.array([0.75, 0.25]) * model.period
    half = np.array([0.5 * model.period[0], 1.5])
    ribs = {"lower": centre - half, "upper": centre + half}
    solid = rib_piece(lattice_ribs(model, **ribs), 0.2, corner_radius=0.05, **ribs)
    return section_mesh(solid, size=size, phases="solid", order=2), centre


# -- stiffness ------------------------------------------------------------------------------


def test_the_stiffness_of_the_plane():
    e, nu = 2.0, 0.35
    stress = e / (1.0 - nu**2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, 0.5 * (1 - nu)]])
    assert np.allclose(plane_stiffness(NYLON), stress)
    strain = np.linalg.inv(plane_stiffness(NYLON, "strain"))
    assert strain[0, 0] == pytest.approx((1.0 - nu**2) / e)
    mesh = strip()
    assert np.allclose(element_stiffness(mesh, {0: NYLON}), stress)
    points, weights = integration_points(mesh)
    assert weights.sum() == pytest.approx(30.0)
    assert np.einsum("mq,mqi->i", weights, points) == pytest.approx([45.0, 150.0])
    with pytest.raises(ValueError, match="plane"):
        plane_stiffness(NYLON, "bending")
    with pytest.raises(ValueError, match="no material"):
        element_stiffness(mesh, {1: NYLON})


# -- uniform fields -------------------------------------------------------------------------


@pytest.mark.parametrize("order", [1, 2])
def test_a_uniform_tension(order):
    """Sliding grips: the force ``E A strain``, the Poisson's ratio of the material between any
    marks, in the direction of either axis."""
    for pull, length, width in ((1, 10.0, 3.0), (0, 3.0, 10.0)):
        specimen = PlaneSpecimen(strip(order), NYLON, pull=pull, thickness=0.5)
        assert specimen.length == pytest.approx(length)
        response = specimen.elongate([0.01, 0.02], grips="sliding")
        assert np.allclose(response.forces, 2.0 * 0.5 * width * np.array([0.01, 0.02]) / length)
        assert np.allclose(response.stiffness, 2.0 * 0.5 * width / length)
        marks = np.array([[0.4, 5.0], [2.7, 5.0]]), np.array([[1.0, 2.0], [1.0, 7.0]])
        across, along = marks[:: 1 if pull == 1 else -1]
        assert np.allclose(response.poisson(across, along), 0.35)
        assert np.allclose(response.largest_strain(), np.array([0.01, 0.02]) / length)
        stress = response.stress()
        assert np.allclose(stress[..., pull], 2.0 * 0.02 / length)
        assert np.abs(stress[..., 2]).max() < 1e-12


def test_a_uniform_tension_in_large_displacements():
    """The law of Saint Venant and Kirchhoff: with a stretch ``l`` and ``e = (l^2 - 1) / 2``, the
    force ``l E e A`` and the stretch across ``sqrt(1 - 2 nu e)``."""
    pulled = np.array([0.5, 2.0, 5.0, -1.0])
    specimen = PlaneSpecimen(strip(), NYLON, thickness=0.5)
    response = specimen.elongate(pulled, large=True, grips="sliding")
    stretch = 1.0 + pulled / 10.0
    e = 0.5 * (stretch**2 - 1.0)
    assert np.allclose(response.forces, stretch * 2.0 * e * 3.0 * 0.5, rtol=1e-7)
    across = response.extension([[0.4, 5.0], [2.7, 5.0]])
    assert np.allclose(across, np.sqrt(1.0 - 2.0 * 0.35 * e) - 1.0, atol=1e-9)
    assert np.allclose(response.strain(1)[..., 1], e[1])


def test_the_work_of_the_grips():
    """In large displacements, the force is the derivative of the energy of the cell."""
    mesh, _ = piece()
    specimen = PlaneSpecimen(mesh, NYLON)
    response = specimen.elongate([0.39, 0.4, 0.41], large=True)
    energy = [0.5 * mesh.thickness * np.einsum("mq,mqa,mqa->", specimen.weights,
                                               response.strain(i), response.stress(i))
              for i in range(3)]  # fmt: skip
    assert (energy[2] - energy[0]) / 0.02 == pytest.approx(response.forces[1], rel=1e-3)
    # the path does not matter, and small displacements are its beginning
    direct = specimen.elongate(0.4, large=True)
    assert direct.forces[0] == pytest.approx(response.forces[1], rel=1e-6)
    small, begun = specimen.elongate(1e-5), specimen.elongate(1e-5, large=True)
    assert begun.forces[0] == pytest.approx(small.forces[0], rel=1e-4)


def test_grips_and_points():
    """Clamped grips stiffen a short strip; what cannot be computed is refused."""
    mesh = strip()
    held, free = (PlaneSpecimen(mesh, NYLON).elongate(1.0, grips=g).stiffness[0]
                  for g in ("clamped", "sliding"))  # fmt: skip
    assert free < held < 1.05 * free
    specimen = PlaneSpecimen(mesh, NYLON)
    with pytest.raises(ValueError, match="grips"):
        specimen.elongate(1.0, grips="glued")
    with pytest.raises(ValueError, match="other than 0"):
        specimen.elongate([0.0, 1.0])
    with pytest.raises(ValueError, match="out of the solid"):
        specimen.elongate(1.0).displacement([[30.0, 5.0]])
    with pytest.raises(ValueError, match="stiffness"):
        PlaneSpecimen(mesh, np.eye(6))
    with pytest.raises(ValueError, match="marks"):
        specimen.elongate(1.0).extension([1.0, 2.0])
    other = TriMesh(np.vstack([mesh.nodes, mesh.nodes + np.array([4.0, 0.0])]),
                    np.vstack([mesh.elements, mesh.elements + mesh.n_nodes]),
                    np.zeros(2 * mesh.n_elements, dtype=int), (0.0, 0.0), (7.0, 20.0),
                    periodic=False)  # fmt: skip
    with pytest.raises(ValueError, match="grips"):
        PlaneSpecimen(other, NYLON)


# -- periodic cells -------------------------------------------------------------------------


def test_the_periodic_cell_against_the_other_solver():
    """The moduli in plane stress are those that PlaneElasticProblem finds in plane strain with
    the material that has the same stiffness in the plane."""
    nu = 0.35
    model = lattice(radius=0.1)
    mesh = section_mesh(model.generate(model.cell_domain(1), seed=0), size=0.1, phases="solid",
                        order=2)  # fmt: skip
    same = Material(young=2.0 * (1.0 + 2.0 * nu) / (1.0 + nu) ** 2, poisson=nu / (1.0 + nu))
    problem = PlaneElasticProblem(mesh, {1: same}, "periodic", plane="strain")
    expected = np.zeros((3, 3))
    for k, j in enumerate((0, 1, 5)):
        s = problem.solve(Loading.strain(np.eye(6)[j])).stress
        expected[:, k] = s[0, 0], s[1, 1], s[0, 1]
    cell = PlaneCell(mesh, NYLON)
    assert np.allclose(cell.stiffness_tensor, expected, atol=1e-6 * expected.max())
    assert cell.fraction == pytest.approx(mesh.areas().sum() / np.prod(mesh.size))


def test_marks_a_period_apart():
    """Between marks a period apart, the ratio is the homogenized one; between the marks of a
    cell it is another, smaller by the ratio of the lengths."""
    model = lattice()
    mesh = section_mesh(model.generate(model.cell_domain(1), seed=0), size=0.1, phases="solid",
                        order=2)  # fmt: skip
    cell = PlaneCell(mesh, NYLON)
    moduli = cell.moduli()
    centre = np.array([0.75, 0.25]) * model.period
    side = centre - [0.5 * model.period[0], 0.0]  # on a side wall
    across = side + np.array([[0.0, 0.0], [model.period[0], 0.0]])
    along = side + np.array([[0.0, 0.0], [0.0, model.period[1]]])
    assert cell.poisson(across, along) == pytest.approx(moduli["nu21"], rel=1e-9)
    assert cell.poisson(along, across, pull=0) == pytest.approx(moduli["nu12"], rel=1e-9)
    assert moduli["nu12"] / moduli["E1"] == pytest.approx(moduli["nu21"] / moduli["E2"])
    apexes = centre + np.array([[0.0, -0.5], [0.0, 0.5]])  # 1 apart, of a period of 3
    corners = centre + np.array([[[-0.866, s], [0.866, s]] for s in (-1.0, 1.0)])
    assert 0.25 < cell.poisson(corners, apexes) / moduli["nu21"] < 0.6


def test_slender_walls_bend_as_beams():
    """Thin walls: the moduli of the bending and stretching of Masters and Evans, the gap
    falling with the thickness."""
    gaps = []
    for t in (0.1, 0.05):
        model = lattice(t, 0.0)
        mesh = section_mesh(model.generate(model.cell_domain(1), seed=0), size=t / 1.5,
                            phases="solid", order=2)  # fmt: skip
        moduli = PlaneCell(mesh, Material(young=1.0, poisson=0.0)).moduli()
        beams = reentrant_honeycomb(-30.0, 2.0, t)
        gaps.append([abs(math.log(moduli[k] / beams[k])) for k in ("E2", "nu21")])
    assert np.all(np.array(gaps[1]) < 0.65 * np.array(gaps[0]))
    assert gaps[1][1] < 0.05


def test_the_central_cell_of_a_specimen():
    """A stiffness by integration point gives the response of the material it comes from."""
    mesh, centre = piece()
    _, weights = integration_points(mesh)
    field = np.broadcast_to(plane_stiffness(NYLON), (*weights.shape, 3, 3))
    one, other = (PlaneSpecimen(mesh, c).elongate(0.1) for c in (NYLON, field))
    assert one.forces[0] == pytest.approx(other.forces[0], rel=1e-12)
    corners = centre + np.array([[-0.866, 0.9], [0.866, 0.9]])
    apexes = centre + np.array([[0.0, -0.5], [0.0, 0.5]])
    assert one.poisson(corners, apexes)[0] < -0.1
