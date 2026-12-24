"""The periodic element: the mesh of one cell of a periodic microstructure, of any shape,
with the macroscopic gradients (strains, electric and magnetic fields, gradients of
temperature) or their duals as the degrees of freedom of the element.

The references are the periodic finite element solvers of boxes (the same meshes, their
faces tied), the exact laws of laminates (elastic and coupled), the invariances of a cell
(a grain moved by a period, another basis of its lattice), uniform fields, and the
solvers of loading paths (a material point, a laminate, the nonlinear finite element
solver).
"""

import dataclasses

import numpy as np
import pytest

from helpers import backus, box_mesh, laminate_path
from morphogen.homogenization import Material
from morphogen.homogenization.behaviours import Plasticity
from morphogen.homogenization.core import Loading
from morphogen.homogenization.coupled import COUPLINGS, coupled_law, laminate
from morphogen.homogenization.elements import tensor_to_voigt
from morphogen.homogenization.fe import FEElasticProblem, FEThermalProblem
from morphogen.homogenization.periodic_element import (
    PeriodicElement,
    layout_of,
    periodic_element,
)
from morphogen.homogenization.plane import PlaneElasticProblem, PlaneThermalProblem
from morphogen.mesh.conforming import has_mmg
from morphogen.mesh.periodic import mesh_links, random_germs, whole_cell_mesh
from morphogen.mesh.tetra import TetMesh
from morphogen.mesh.triangles import TriMesh, background_triangulation, rectangle_mesh

TWO = {
    0: Material(young=200e3, poisson=0.3, conductivity=50.0, expansion=1e-5),
    1: Material(young=20e3, poisson=0.2, conductivity=1.0, expansion=3e-5),
}

# Barium titanate and cobalt ferrite, poled along x3 (Li & Dunn 1998; SI units)
BATIO3 = dataclasses.replace(
    Material.hexagonal(166e9, 77e9, 78e9, 162e9, 43e9),
    permittivity=(11.2e-9, 11.2e-9, 12.6e-9),
    permeability=(5e-6, 5e-6, 10e-6),
    coupling={"piezoelectric": {"e31": -4.4, "e33": 18.6, "e15": 11.6},
              "pyroelectric": [0, 0, -3e-4]},
    expansion=6e-6,
)  # fmt: skip
COFE2O4 = dataclasses.replace(
    Material.hexagonal(286e9, 173e9, 170.5e9, 269.5e9, 45.3e9),
    permittivity=(0.08e-9, 0.08e-9, 0.093e-9),
    permeability=(590e-6, 590e-6, 157e-6),
    coupling={"piezomagnetic": {"q31": 580.3, "q33": 699.7, "q15": 550.0}},
    expansion=10e-6,
)


def sphere(c):
    return (np.linalg.norm(c - 0.5, axis=1) < 0.3).astype(int)


def square(n=(12, 12), phase=None, order=1, size=(1.0, 1.0)) -> TriMesh:
    """A structured periodic mesh of a rectangle (its opposite sides match)."""
    nodes, tri, _, _ = background_triangulation(n, (0.0, 0.0), size)
    centres = nodes[tri].mean(axis=1)
    ph = np.zeros(len(tri), dtype=np.int64) if phase is None else phase(centres)
    mesh = TriMesh(nodes, tri, ph, (0.0, 0.0), size, periodic=True)
    return mesh.quadratic() if order == 2 else mesh


def relative(a, b):
    """The largest difference of two laws, each entry relative to the geometric mean of
    the diagonal entries of its row and column (laws of entries of all sizes)."""
    d = np.sqrt(np.abs(np.diag(b)))
    return float(np.max(np.abs(a - b) / np.outer(d, d)))


def fe_stiffness(problem):
    cols = []
    for i in range(6):
        e = np.zeros(6)
        e[i] = 1.0
        cols.append(tensor_to_voigt(problem.solve(Loading.strain(e)).stress, strain=False))
    return np.array(cols).T


def fe_conductivity(problem, n=3):
    cols = []
    for i in range(n):
        g = np.zeros(3)
        g[i] = 1.0
        cols.append(-np.asarray(problem.solve(Loading.gradient(g)).stress)[:n])
    return np.array(cols).T


def moved(mesh, mask, shift):
    """The mesh with its elements of ``mask`` moved by ``shift`` (a period): their nodes
    shared with the others duplicated, and the nodes that come to coincide merged."""
    from scipy.spatial import cKDTree

    elements = mesh.elements.copy()
    nodes = mesh.nodes.copy()
    moving = np.unique(elements[mask])
    shared = np.intersect1d(moving, np.unique(elements[~mask]))
    nodes = np.vstack([nodes, nodes[shared]])
    remap = np.arange(len(nodes))
    remap[shared] = np.arange(len(nodes) - len(shared), len(nodes))
    elements[mask] = remap[elements[mask]]
    nodes[np.unique(elements[mask])] += shift
    target = np.arange(len(nodes))
    for a, b in cKDTree(nodes).query_pairs(1e-9, output_type="ndarray"):
        target[max(a, b)] = min(a, b)
    for _ in range(4):
        target = target[target]
    used, inverse = np.unique(target[elements], return_inverse=True)
    return nodes[used], inverse.reshape(elements.shape)


# -- the effective laws against the periodic solvers of boxes ------------------------------


@pytest.mark.parametrize("order", [1, 2])
def test_the_effective_laws_of_a_box_are_those_of_the_periodic_solver(order):
    mesh = box_mesh((4, 4, 4), upper=(1.0, 1.0, 1.0), phase=sphere, order=order)
    el = PeriodicElement(mesh, TWO)
    law = el.effective()
    reference = fe_stiffness(FEElasticProblem(mesh, TWO, "periodic"))
    assert relative(law.matrix, reference) < 1e-7
    assert np.allclose(law.matrix, law.matrix.T, rtol=0, atol=1e-9 * law.matrix.max())
    assert law.names == ("E11", "E22", "E33", "E23", "E31", "E12")
    assert law.duals == ("S11", "S22", "S33", "S23", "S31", "S12")
    thermal = PeriodicElement(mesh, TWO, "thermal").effective()
    k_ref = fe_conductivity(FEThermalProblem(mesh, TWO, "periodic"))
    assert relative(thermal.matrix, k_ref) < 1e-7
    assert thermal.names == ("G1", "G2", "G3") and thermal.duals == ("Q1", "Q2", "Q3")


def test_whole_grains_have_the_law_of_the_periodic_solver():
    """The whole grains of a periodic copper polycrystal (a raspberry), 10-node
    tetrahedra: the same law as the periodic finite element solver of whole cells,
    factorized or by the two-level multigrid (the linear elements of the corners)."""
    import morphogen as mg
    from morphogen.mesh.conforming import conforming_mesh

    micro = mg.models.Voronoi(n_cells=8, crystal_orientations=True).generate(
        mg.Domain.cube(1.0, periodic=True), seed=3
    )
    mesh = conforming_mesh(micro, size=0.25, cells="whole", order=2)
    copper = {1: Material.cubic(168.4, 121.4, 75.4, conductivity=400.0)}
    reference = fe_stiffness(FEElasticProblem(mesh, copper, "periodic", solver="direct"))
    for solver in ("direct", "amg"):
        law = PeriodicElement(mesh, copper, solver=solver).effective()
        assert relative(law.matrix, reference) < 1e-7
        assert law.info["solver"] == {"direct": "direct", "amg": "amg-2level"}[solver]
    # (the bulk modulus of a cubic polycrystal: (C11 + 2 C12) / 3, exactly)
    assert law.matrix[:3, :3].sum() / 9 == pytest.approx((168.4 + 2 * 121.4) / 3, rel=1e-9)
    thermal = PeriodicElement(mesh, copper, "thermal").effective()
    assert np.allclose(thermal.matrix, 400.0 * np.eye(3), rtol=1e-12)


def test_strains_or_stresses_prescribed_on_the_macroscopic_components():
    mesh = box_mesh((4, 4, 4), upper=(1.0, 1.0, 1.0), phase=sphere)
    el = PeriodicElement(mesh, TWO)
    law = el.effective()
    compliance = np.linalg.inv(law.matrix)
    # a uniaxial stress: the other stresses vanish (unspecified components: zero flux)
    sol = el.solve("S11=100")
    assert sol["E11"] == pytest.approx(100 * compliance[0, 0], rel=1e-10)
    assert sol["E22"] == pytest.approx(100 * compliance[1, 0], rel=1e-10)
    assert abs(sol["S22"]) < 1e-9 and abs(sol["S12"]) < 1e-9
    # the bordered system (the macroscopic unknowns with the fluctuations) gives the same
    bordered = el.solve("S11=100", bordered=True)
    assert np.allclose(bordered.gradient, sol.gradient, rtol=0, atol=1e-12)
    assert np.allclose(bordered.flux, sol.flux, rtol=0, atol=1e-8)
    # a strain, the other components free of stress; the same as a Loading
    mixed = el.solve("E11=0.001")
    assert mixed["S11"] == pytest.approx(1e-3 / compliance[0, 0], rel=1e-10)
    loading = Loading.mixed(strain={"11": 0.001},
                            stress={"22": 0, "33": 0, "23": 0, "31": 0, "12": 0})  # fmt: skip
    assert np.allclose(el.solve(loading).gradient, mixed.gradient, rtol=0, atol=1e-15)
    assert np.allclose(el.solve({"E11": 0.001}).gradient, mixed.gradient, atol=1e-15)
    # a free change of temperature strains the cell by its effective expansion, without
    # stresses; blocked, it gives the effective thermal stresses
    alpha = law.tensors()["thermal_expansion"]
    free = el.solve("dT=100")
    assert free["E11"] == pytest.approx(100 * alpha[0], rel=1e-9)
    assert np.abs(free.flux).max() < 1e-8
    assert el.solve("dT=100", bordered=True)["E11"] == pytest.approx(free["E11"], rel=1e-9)
    blocked = el.solve("E11=0 E22=0 E33=0 E23=0 E31=0 E12=0 dT=100")
    assert blocked["S11"] == pytest.approx(-100 * law.eigen[0], rel=1e-10)
    # the fields: the nodal displacements are the macroscopic part and the fluctuation
    sol = el.solve("S11=100 dT=10", fields=True)
    fields = sol.fields
    assert fields["nodal"].shape == (mesh.n_nodes, 3)
    assert fields["gradient"].shape == (mesh.n_elements, 6)
    volumes = np.abs(mesh.volumes())
    mean = volumes @ fields["flux"] / volumes.sum()
    assert np.allclose(mean, sol.flux, rtol=0, atol=1e-8)
    assert set(sol.components()) >= {"E11", "S11"} and sol.temperature == 10.0
    assert sol.to_dict()["physics"] == "elastic"


def test_a_homogeneous_cell_is_exact():
    mesh = box_mesh((3, 3, 3), upper=(1.0, 1.0, 1.0), phase=sphere, perturb=0.25)
    same = {0: TWO[0], 1: TWO[0]}
    el = PeriodicElement(mesh, same)
    law = el.effective()
    e, nu = 200e3, 0.3
    lam, mu = e * nu / (1 + nu) / (1 - 2 * nu), e / 2 / (1 + nu)
    exact = lam * np.outer([1, 1, 1, 0, 0, 0], [1, 1, 1, 0, 0, 0]) + mu * np.diag(
        [2, 2, 2, 1, 1, 1]
    )
    assert np.allclose(law.matrix, exact, rtol=0, atol=1e-9 * exact.max())
    assert np.allclose(law.tensors()["thermal_expansion"], [1e-5] * 3 + [0] * 3, atol=1e-18)
    sol = el.solve("S11=100 dT=10", fields=True)
    assert np.abs(sol.fields["fluctuation"]).max() < 1e-12


@pytest.mark.parametrize("dim", [2, 3])
def test_a_cell_of_layers_that_void_separates(dim):
    """The regularized matrix holds the layers together by a stiffness that is no material's: their
    law has no strain along the stresses that they do not bear, whose loading is refused; a stress
    along them strains them as their solid, whatever nothing holds left at zero."""
    solid = {0: Material(void=True), 1: TWO[0]}
    if dim == 3:
        mesh = box_mesh((4, 8, 4), upper=(1.0, 1.0, 1.0),
                        phase=lambda c: np.abs(c[:, 1] - 0.5) < 0.25)  # fmt: skip
    else:
        mesh = rectangle_mesh(shape=(12, 12))
        mesh.phase[:] = np.abs(mesh.nodes[mesh.elements].mean(axis=1)[:, 1] - 0.5) < 0.25
    el = PeriodicElement(mesh, solid, plane="generalized" if dim == 2 else None)
    law = el.effective()
    tensors, held = law.tensors(), [0, 2, 4]  # (11, 33, 31: the plane of the layers)
    free = [1, 3, 5]
    e, nu = 200e3, 0.3
    compliance = np.array([[1.0, -nu, 0.0], [-nu, 1.0, 0.0], [0.0, 0.0, 2 + 2 * nu]]) / (0.5 * e)
    assert np.allclose(tensors["compliance"][np.ix_(held, held)], compliance, rtol=1e-8, atol=1e-13)
    assert np.isnan(tensors["compliance"][free]).all()
    assert np.allclose(tensors["thermal_expansion"][held], [1e-5, 1e-5, 0.0], atol=1e-13)
    assert np.isnan(tensors["thermal_expansion"][free]).all()
    along = el.solve("S11=100 dT=10")
    assert along["E11"] == pytest.approx(100 * compliance[0, 0] + 1e-4, rel=1e-8)
    assert along["E33"] == pytest.approx(100 * compliance[1, 0] + 1e-4, rel=1e-8)
    assert abs(along["E22"]) < 1e-9 and abs(along["E12"]) < 1e-9
    for name in ("S22=1", "S11=100 S12=1"):
        with pytest.raises(ValueError, match="cannot be carried"):
            el.solve(name)
    # the conduction of the same cell
    el = PeriodicElement(mesh, solid, physics="thermal", plane="strain" if dim == 2 else None)
    assert el.solve("Q1=-25")["G1"] == pytest.approx(1.0, rel=1e-8)
    with pytest.raises(ValueError, match="cannot be carried"):
        el.solve("Q2=-25")


def test_a_cell_of_piezoelectric_rods_that_void_separates():
    """Under a stress along them, the rods give the strain and the field of their ceramic; a stress
    or a charge across them is refused, and their law has no value there."""
    ceramic = dataclasses.replace(
        Material.hexagonal(166e9, 77e9, 78e9, 162e9, 43e9),
        permittivity=(11.2e-9, 11.2e-9, 12.6e-9), expansion=1e-5,
        coupling={"piezoelectric": {"e31": -4.4, "e33": 18.6, "e15": 11.6}})  # fmt: skip
    mesh = box_mesh((4, 4, 2), upper=(1.0, 1.0, 1.0),
                    phase=lambda c: np.abs(c[:, :2] - 0.5).max(axis=1) < 0.25)  # fmt: skip
    cells = [PeriodicElement(mesh, {0: void, 1: ceramic}, physics="piezoelectric")
             for void in (Material(void=True), ceramic)]  # fmt: skip
    rods, solid = (cell.solve("S33=1e6") for cell in cells)
    for name in ("E11", "E22", "E33", "G3"):
        wanted = 0.0 if name in ("E11", "E22") else 4.0 * solid[name]
        assert rods[name] == pytest.approx(wanted, rel=1e-8, abs=1e-12), name
    for load in ("S11=1e6", "S12=1e6", "D1=1e-3", "S33=1e6 D2=1e-3"):
        with pytest.raises(ValueError, match="cannot be carried"):
            cells[0].solve(load)
    law, own = (cell.effective().tensors() for cell in cells)
    for name in ("d33", "k33"):
        assert law[name] == pytest.approx(own[name], rel=1e-8), name
    assert law["compliance"][2, 2] == pytest.approx(4.0 * own["compliance"][2, 2], rel=1e-8)
    assert np.isnan(law["compliance"][0]).all() and np.isnan([law["d31"], law["d15"]]).all()


@pytest.mark.parametrize("order", [1, 2])
def test_the_plane_hypotheses(order):
    """Generalized plane strain and plane strain against the periodic solver of the
    plane; plane stress exact on a homogeneous cell; heat in the plane."""
    mesh = square((8, 8), phase=sphere, order=order)
    for plane in ("generalized", "strain"):
        reference = fe_stiffness(PlaneElasticProblem(mesh, TWO, "periodic", plane=plane))
        law = PeriodicElement(mesh, TWO, plane=plane).effective()
        if plane == "strain":
            reference = reference[np.ix_([0, 1, 5], [0, 1, 5])]
            assert law.names == ("E11", "E22", "E12")
        assert relative(law.matrix, reference) < 1e-7
    el = PeriodicElement(mesh, {0: TWO[0], 1: TWO[0]}, plane="stress")
    e, nu = 200e3, 0.3
    q = e / (1 - nu**2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    assert np.allclose(el.effective().matrix, q, rtol=0, atol=1e-9 * q.max())
    sol = el.solve("S11=100")
    assert sol["E11"] == pytest.approx(100 / e, rel=1e-10)
    assert sol["E22"] == pytest.approx(-nu * 100 / e, rel=1e-10)
    k_ref = fe_conductivity(PlaneThermalProblem(mesh, TWO, "periodic"))
    k = PeriodicElement(mesh, TWO, "thermal", plane="generalized").effective().matrix
    assert relative(k, k_ref) < 1e-7
    k2 = PeriodicElement(mesh, TWO, "thermal").effective().matrix
    assert relative(k2, k_ref[:2, :2]) < 1e-7


# -- cells of any shape ----------------------------------------------------------------------


@pytest.mark.parametrize("lattice", ["hexagonal", "oblique"])
def test_whole_cells_of_any_lattice(lattice):
    """The whole cells of a power diagram of an oblique or hexagonal lattice: a patch
    test (one material: its law exactly) and a two-phase cell whose laws are positive
    definite, the plane stress one the softest."""
    periods = {"hexagonal": [[1.0, 0.0], [0.5, np.sqrt(3) / 2]],
               "oblique": [[1.0, 0.1], [0.35, 0.8]]}[lattice]  # fmt: skip
    germs = random_germs(16, periods, seed=1)
    mesh = whole_cell_mesh(germs, periods, size=0.06, order=2, phases=np.arange(16) % 2)
    e, nu = 70e3, 0.33
    one = {0: Material(young=e, poisson=nu), 1: Material(young=e, poisson=nu)}
    el = PeriodicElement(mesh, one, plane="strain")
    assert el.unlinked == 0 and el.links.classes() > 0
    lam, mu = e * nu / (1 + nu) / (1 - 2 * nu), e / 2 / (1 + nu)
    exact = np.array([[lam + 2 * mu, lam, 0], [lam, lam + 2 * mu, 0], [0, 0, mu]])
    assert np.allclose(el.effective().matrix, exact, rtol=0, atol=1e-8 * exact.max())
    two = {0: Material(young=e, poisson=nu), 1: Material(young=400e3, poisson=0.2)}
    laws = {p: PeriodicElement(mesh, two, plane=p).effective().matrix
            for p in ("strain", "stress", "generalized")}  # fmt: skip
    for law in laws.values():
        assert np.linalg.eigvalsh(law[:3, :3] if law.shape[0] == 3 else law).min() > 0
    assert laws["stress"][0, 0] < laws["strain"][0, 0]
    assert laws["generalized"][np.ix_([0, 1, 5], [0, 1, 5])] == pytest.approx(laws["strain"])


@pytest.mark.parametrize("plane", ["strain", "stress", "generalized"])
def test_a_grain_moved_by_a_period_leaves_the_law_unchanged(plane):
    periods = np.array([[1.0, 0.1], [0.35, 0.8]])
    germs = random_germs(12, periods, seed=4)
    mesh = whole_cell_mesh(germs, periods, size=0.07, order=2, phases=np.arange(12) % 2)
    two = {0: Material(young=70e3, poisson=0.33), 1: Material(young=400e3, poisson=0.2)}
    c0 = PeriodicElement(mesh, two, plane=plane).effective().matrix
    nodes, elements = moved(mesh, mesh.cell == 3, periods[0] - periods[1])
    other = TriMesh(nodes, elements, mesh.phase, mesh.lower, mesh.upper,
                    metadata={"periods": periods.tolist()}, cell=mesh.cell)  # fmt: skip
    c1 = PeriodicElement(other, two, plane=plane).effective().matrix
    assert np.allclose(c1, c0, rtol=0, atol=1e-9 * np.abs(c0).max())


def test_a_box_cut_into_another_cell_and_another_basis_of_its_lattice():
    mesh = box_mesh((4, 4, 4), upper=(1.0, 1.0, 1.0), phase=sphere, order=2)
    c0 = PeriodicElement(mesh, TWO).effective().matrix
    centres = mesh.nodes[mesh.elements[:, :4]].mean(axis=1)
    slab = (centres[:, 0] < 0.35) & (centres[:, 1] > 0.5)
    nodes, elements = moved(mesh, slab, np.array([1.0, -1.0, 0.0]))
    other = TetMesh(nodes, elements, mesh.phase, mesh.lower, mesh.upper, periodic=False)
    el = PeriodicElement(other, TWO, periods=np.eye(3))
    assert np.allclose(el.effective().matrix, c0, rtol=0, atol=1e-9 * c0.max())
    sheared = PeriodicElement(mesh, TWO, periods=[[1, 0, 0], [1, 1, 0], [0, 0, 1]])
    assert np.allclose(sheared.effective().matrix, c0, rtol=0, atol=1e-9 * c0.max())


def test_meshes_that_do_not_match_are_refused():
    mesh = box_mesh((3, 3, 3), upper=(1.0, 1.0, 1.0))
    with pytest.raises(ValueError, match="periods: 3 vectors"):
        PeriodicElement(mesh, TWO, periods=[[1.0, 0, 0], [0, 1.0, 0]])
    with pytest.raises(ValueError, match="covers"):
        PeriodicElement(mesh, TWO, periods=np.eye(3) * 0.5)
    with pytest.raises(ValueError, match="no material"):
        PeriodicElement(box_mesh((2, 2, 2), phase=lambda c: np.full(len(c), 7)), TWO)
    shifted = dataclasses.replace(mesh, nodes=mesh.nodes.copy())
    shifted.nodes[np.isclose(shifted.nodes[:, 0], 1.0), 1] *= 0.99  # a face that moved
    with pytest.raises(ValueError, match="no translate"):
        PeriodicElement(shifted, TWO)
    porous = {0: Material(void=True), 1: TWO[1]}
    shifted.phase[:] = np.abs(shifted.nodes[shifted.elements] - 0.5).mean(axis=1).max(axis=1) > 0.3
    with pytest.raises(ValueError, match="no translate"):  # around a pore that no face cuts
        PeriodicElement(shifted, porous)
    bar = rectangle_mesh(shape=(3, 3))  # a bar thicker on a side than on the other
    bar.phase[:] = np.abs(bar.nodes[bar.elements].mean(axis=1)[:, 1] - 0.5) < 1 / 6
    end = np.isclose(bar.nodes[:, 0], 1.0) & np.isclose(np.abs(bar.nodes[:, 1] - 0.5), 1 / 6)
    bar.nodes[end, 1] = 0.5 + 1.1 * (bar.nodes[end, 1] - 0.5)
    with pytest.raises(ValueError, match="no translate"):
        PeriodicElement(bar, porous)
    el = PeriodicElement(mesh, TWO)
    with pytest.raises(ValueError, match="NAME=VALUE"):
        el.solve("E11")
    with pytest.raises(ValueError):
        el.solve("X11=1")
    with pytest.raises(ValueError, match="plane"):
        PeriodicElement(square((3, 3)), TWO, plane="membrane")


def test_pores_and_pieces_that_touch_no_other_cell():
    """A cell with pores (a void phase) keeps its law positive definite; an inclusion
    that touches no face of the cell carries nothing in a transport problem."""
    mesh = box_mesh((4, 4, 4), upper=(1.0, 1.0, 1.0), phase=sphere)
    porous = {0: TWO[0], 1: Material(void=True)}
    law = PeriodicElement(mesh, porous).effective()
    assert np.linalg.eigvalsh(law.matrix).min() > 0
    assert law.matrix[0, 0] < TWO[0].young / (1 - 0.3**2)
    holes = {0: Material(void=True), 1: TWO[1]}  # the sphere alone: no link with the others
    with pytest.raises(ValueError, match="linked"):
        PeriodicElement(mesh, holes, "thermal")


# -- multiphysics couplings ----------------------------------------------------------------


@pytest.mark.parametrize("coupling", sorted(COUPLINGS))
def test_layers_have_the_exact_law_of_a_coupled_laminate(coupling):
    if coupling == "thermoelectric":
        mats = {0: Material(electrical_conductivity=2e4, conductivity=1.5,
                            coupling={"seebeck": -1.8e-4}),
                1: Material(electrical_conductivity=(9e4, 9e4, 3e4), conductivity=4.0,
                            coupling={"seebeck": (2.1e-4, 2.1e-4, 1.2e-4)})}  # fmt: skip
    else:
        mats = {0: COFE2O4, 1: BATIO3}
    mesh = box_mesh((2, 2, 8), upper=(1.0, 0.7, 0.5),
                    phase=lambda c: (c[:, 2] < 0.5 * 3 / 8).astype(int))  # fmt: skip
    el = PeriodicElement(mesh, mats, coupling, temperature=350.0)
    law = el.effective()
    laws = [coupled_law(mats[p], coupling, temperature=350.0) for p in (0, 1)]
    exact, eigen = laminate([m for m, _ in laws], [5 / 8, 3 / 8], COUPLINGS[coupling],
                            eigen=[e for _, e in laws])  # fmt: skip
    assert relative(law.matrix, exact) < 1e-9
    assert np.allclose(law.eigen, eigen, rtol=0, atol=1e-9 * np.abs(eigen).max())


def test_a_magnetoelectroelastic_stack_under_a_mixed_loading():
    """An electric field across a stack free of stresses and of magnetic induction: the
    strains and the induction that the product property of the stack gives, the same
    by the condensed law and by the bordered system."""
    mesh = box_mesh((2, 2, 8), upper=(1.0, 0.7, 0.5),
                    phase=lambda c: (c[:, 2] < 0.5 * 3 / 8).astype(int))  # fmt: skip
    el = PeriodicElement(mesh, {0: COFE2O4, 1: BATIO3}, "magnetoelectroelastic")
    law = el.effective()
    assert law.names[6:] == ("G1", "G2", "G3", "H1", "H2", "H3")
    assert law.duals[6:] == ("D1", "D2", "D3", "B1", "B2", "B3")
    sol = el.solve("G3=-1e5")
    assert sol["G3"] == -1e5
    assert abs(sol["S33"]) < 1e-6 and abs(sol["B3"]) < 1e-14
    m = law.matrix
    u = [i for i in range(len(m)) if law.names[i] != "G3"]
    j = law.names.index("G3")
    unknowns = np.linalg.solve(m[np.ix_(u, u)], -m[u, j] * -1e5)
    assert np.allclose(sol.gradient[u], unknowns, rtol=1e-9, atol=1e-20)
    bordered = el.solve("G3=-1e5", bordered=True)
    for group in (slice(0, 6), slice(6, 9), slice(9, 12)):  # (each field to its own size)
        scale = np.abs(sol.gradient[group]).max()
        assert np.abs(bordered.gradient[group] - sol.gradient[group]).max() <= 1e-8 * scale
        scale = (np.abs(m[group]) @ np.abs(sol.gradient)).max()
        assert np.abs(bordered.flux[group] - sol.flux[group]).max() <= 1e-8 * scale


@pytest.mark.parametrize("plane", ["generalized", "strain", "stress"])
def test_coupled_layers_in_the_plane(plane):
    """Layers normal to x2 of a magnetoelectroelastic stack in the plane: generalized
    plane strain is the stack in space; plane strain and plane stress the laminates of
    the laws restricted (condensed) to the plane."""
    mats = {0: COFE2O4, 1: BATIO3}
    coupling = "magnetoelectroelastic"
    f = [5 / 8, 3 / 8]
    tri = square((4, 16), size=(1.0, 0.8),
                 phase=lambda c: (c[:, 1] < 0.8 * 3 / 8).astype(int))  # fmt: skip
    law = PeriodicElement(tri, mats, coupling, plane=plane).effective().matrix
    lay = layout_of(coupling, 2, plane)
    full = [coupled_law(mats[p], coupling)[0] for p in (0, 1)]
    a = list(lay.active)
    if plane == "generalized":
        tet = box_mesh((2, 8, 2), upper=(1.0, 0.8, 0.5),
                       phase=lambda c: (c[:, 1] < 0.8 * 3 / 8).astype(int))  # fmt: skip
        reference = PeriodicElement(tet, mats, coupling).effective().matrix
    else:
        if plane == "stress":
            c = list(lay.condensed)
            restricted = [m[np.ix_(a, a)] - m[np.ix_(a, c)] @ np.linalg.inv(m[np.ix_(c, c)])
                          @ m[np.ix_(c, a)] for m in full]  # fmt: skip
        else:
            restricted = [m[np.ix_(a, a)] for m in full]
        # the components normal to the layers: the strains 22, 23, 12 and the gradients 2
        normal = [a.index(i) for i in (1, 3, 5, 7, 10) if i in a]
        reference = laminate_normal(restricted, f, normal)
    assert relative(law, reference) < 1e-9


def laminate_normal(laws, fractions, normal):
    """The exact law of a laminate whose components ``normal`` are continuous across the
    layers (the others are those of the laminate)."""
    nz = laws[0].shape[0]
    n = list(normal)
    p = [i for i in range(nz) if i not in n]
    inv = [np.linalg.inv(m[np.ix_(n, n)]) for m in laws]
    lnn = np.linalg.inv(sum(f * i for f, i in zip(fractions, inv, strict=True)))
    a = sum(f * i @ m[np.ix_(n, p)] for f, i, m in zip(fractions, inv, laws, strict=True))
    lpp = sum(f * (m[np.ix_(p, p)] - m[np.ix_(p, n)] @ i @ m[np.ix_(n, p)])
              for f, i, m in zip(fractions, inv, laws, strict=True))  # fmt: skip
    out = np.zeros((nz, nz))
    out[np.ix_(n, n)] = lnn
    out[np.ix_(n, p)] = lnn @ a
    out[np.ix_(p, n)] = (lnn @ a).T
    out[np.ix_(p, p)] = lpp + a.T @ lnn @ a
    return out


def test_the_elastic_laminate_is_backus():
    mesh = box_mesh((2, 2, 8), upper=(1.0, 1.0, 1.0),
                    phase=lambda c: (c[:, 2] < 0.375).astype(int))  # fmt: skip
    law = periodic_element(mesh, TWO).effective()
    c = [TWO[p].matrix("elastic") for p in (0, 1)]
    assert relative(law.matrix, backus(c, [0.625, 0.375])) < 1e-10


@pytest.mark.skipif(not has_mmg(), reason="MMG (pymmg) is not installed")
def test_a_laminate_of_whole_cells_of_a_hexagonal_lattice_is_exact():
    """Two germs on the axis of a lattice of hexagonal prisms, their Laguerre cells
    layers across it (hexagonal prisms, of heights 0.6 and 0.4 by their weights): the
    periodic element of the mesh of the whole cells gives the exact laws of the laminate,
    with the oblique periods of the mesher."""
    h = 0.6
    a = np.array([[0.0, 0.0, 1.0], [h, 0.0, 0.0], [h / 2, h * np.sqrt(3) / 2, 0.0]])
    mesh = whole_cell_mesh([[0.0, 0.0, 0.0], [0.0, 0.0, 0.5]], a, size=0.15,
                           weights=[0.05, 0.0], phases=[0, 1])  # fmt: skip
    law = periodic_element(mesh, TWO).effective()
    c = [TWO[p].matrix("elastic") for p in (0, 1)]
    assert relative(law.matrix, backus(c, [0.6, 0.4])) < 1e-10
    thermal = PeriodicElement(mesh, TWO, "thermal").effective().matrix
    series = 1.0 / (0.6 / 50.0 + 0.4 / 1.0)
    assert np.allclose(thermal, np.diag([30.4, 30.4, series]), rtol=1e-10, atol=1e-10)


# -- loading paths ------------------------------------------------------------------------------


def bricks_steel():
    from morphogen.behaviours import (
        ArmstrongFrederick,
        Behaviour,
        Isotropic,
        Mechanism,
        Norton,
        Voce,
    )

    law = Behaviour.chain(Isotropic(200e3, 0.3), [
        Mechanism(250, flow=Norton(100, 8), isotropic=[Voce(100, 10)],
                  kinematic=[ArmstrongFrederick(50e3, 400)])])  # fmt: skip
    return Material(bricks=law, expansion=1.2e-5)


def test_a_path_of_a_plastic_laminate_is_exact():
    """A laminate of an elasto-viscoplastic and an elastic layer along a cyclic path with
    a shear stress and a change of temperature: the exact laminate response."""
    soft = Material(young=70e3, poisson=0.33, plasticity=Plasticity(
        100.0, isotropic=[(80.0, 20.0)], kinematic=[(2e4, 200.0)], viscosity=50.0,
        exponent=5.0))  # fmt: skip
    hard = Material(young=200e3, poisson=0.3, expansion=12e-6)
    path = {"times": [0, 1, 2, 3], "increments": [6, 6, 6],
            "strain": {"11": [0.006, -0.004, 0.003]}, "stress": {"12": [20, -20, 0]},
            "temperature": [30, 30, 0]}  # fmt: skip
    strain, stress = laminate_path([soft, hard], [0.5, 0.5], path)
    mesh = box_mesh((2, 2, 4), upper=(1.0, 1.0, 1.0),
                    phase=lambda c: (c[:, 2] > 0.5).astype(int))  # fmt: skip
    res = PeriodicElement(mesh, {0: soft, 1: hard}).path(path, fields=[3.0])
    assert np.allclose(res.stress, stress, rtol=0, atol=1e-6 * np.abs(stress).max())
    assert np.allclose(res.strain, strain, rtol=0, atol=1e-8)
    assert res.info["solver"] == "periodic element" and res.info["cuts"] == 0
    fields = res.fields[3.0]
    soft_p = fields["plastic"][mesh.phase == 0]
    assert np.ptp(soft_p) < 1e-9 * soft_p.max()
    assert np.all(fields["plastic"][mesh.phase == 1] == 0)
    assert res.phases[0]["plastic"][-1] == pytest.approx(soft_p.mean(), rel=1e-9)


def test_paths_in_the_plane_and_of_bricks_follow_the_material_point():
    from morphogen.homogenization.nonlinear import simulate_point
    from morphogen.homogenization.paths import LoadingPath

    steel = bricks_steel()
    path = LoadingPath.parse("t=0,10,20 n=10 E11=0,0.01,-0.002")
    point = simulate_point(steel, path)
    scale = np.abs(point.stress[:, 0]).max()
    for mesh, plane in ((box_mesh((2, 2, 2)), None), (square((3, 3)), "stress"),
                        (square((3, 3), order=2), "generalized")):  # fmt: skip
        res = PeriodicElement(mesh, {0: steel}, plane=plane).path(path)
        assert np.allclose(res.stress[:, 0], point.stress[:, 0], rtol=0, atol=1e-5 * scale)
        if plane != "stress":  # (the point is uniaxial: its other stresses vanish)
            assert np.allclose(res.strain, point.strain, rtol=0, atol=1e-8)
            assert np.allclose(res.plastic, point.plastic, rtol=0, atol=1e-8)
        else:
            assert np.allclose(res.strain[:, 2], point.strain[:, 2], rtol=0, atol=1e-8)
    with pytest.raises(ValueError, match="33, 23, 31"):
        PeriodicElement(square((3, 3)), {0: steel}).path("t=0,1 n=1 E11=0,0.01 S33=0,10")
    with pytest.raises(ValueError, match="elastic"):
        PeriodicElement(box_mesh((2, 2, 2)), TWO, "thermal").path("t=0,1 n=1 E11=0,0.01")


def test_a_path_of_a_heterogeneous_cell_is_that_of_the_nonlinear_solver():
    from morphogen.homogenization.nonlinear import NonlinearFEProblem
    from morphogen.homogenization.paths import LoadingPath

    mats = {0: bricks_steel(), 1: Material(young=70e3, poisson=0.33, expansion=2.3e-5)}
    path = LoadingPath.parse("t=0,10,20 n=10 E11=0,0.01,-0.002")
    mesh = box_mesh((3, 3, 3), upper=(1.0, 1.0, 1.0), phase=sphere, order=2)
    res = PeriodicElement(mesh, mats).path(path)
    ref = NonlinearFEProblem(mesh, mats, "periodic", newton_tol=1e-9).run(path)
    assert np.allclose(res.stress, ref.stress, rtol=0, atol=1e-5 * np.abs(ref.stress).max())
    assert np.allclose(res.strain, ref.strain, rtol=0, atol=1e-5 * np.abs(ref.strain).max())
    assert res.plastic[-1] == pytest.approx(ref.plastic[-1], rel=1e-5)
    # the inexact Newton iterations of the multigrid: the path of the factorized tangents
    amg = PeriodicElement(mesh, mats, solver="amg").path(path)
    assert np.allclose(amg.stress, res.stress, rtol=0, atol=1e-6 * np.abs(res.stress).max())
    assert np.allclose(amg.strain, res.strain, rtol=0, atol=1e-6 * np.abs(res.strain).max())
    assert amg.info["cuts"] == 0 and amg.info["newton"] <= 1.5 * res.info["newton"]


def test_the_command_line(tmp_path, capsys):
    """``morphogen periodic``: a periodic mesh with its materials, loadings and a path;
    a tessellation of coplanar germs meshed by its whole cells, in plane stress."""
    import json

    import morphogen as mg
    from morphogen import cli
    from morphogen.models.seeded import SeededLaguerre

    mesh = box_mesh((3, 3, 3), upper=(1.0, 1.0, 1.0), phase=sphere)
    path = tmp_path / "cell.vtu"
    mg.io.save_mesh(mesh, path)
    args = ["periodic", str(path), "--periodic", "--material",
            "0=young:200e3,poisson:0.3,expansion:1e-5", "1=young:20e3,poisson:0.2,expansion:3e-5",
            "--loading", "tension: S11=100 dT=10", "--path", "pull: t=0,1 n=2 E11=0,0.001",
            "--curves", str(tmp_path), "--links", str(tmp_path / "links.csv"),
            "--equations", str(tmp_path / "eq.inp"), "--json"]  # fmt: skip
    assert cli.main(args) == 0
    out = json.loads(capsys.readouterr().out)
    law = PeriodicElement(mesh, TWO).effective()
    assert np.allclose(out["law"]["matrix"], law.matrix, rtol=1e-9, atol=1e-9 * law.matrix.max())
    tension = out["loadings"]["tension"]
    assert tension["S11"] == pytest.approx(100, rel=1e-12) and abs(tension["S22"]) < 1e-9
    assert tension["E11"] == pytest.approx(PeriodicElement(mesh, TWO).solve("S11=100 dT=10")["E11"])
    assert out["paths"]["pull"]["steps"] == 2 and (tmp_path / "cell_pull.csv").exists()
    assert out["links"] == 37 and (tmp_path / "links.csv").exists()
    assert (tmp_path / "eq.inp").read_text().count("*EQUATION") == 3 * 37
    micro = SeededLaguerre(dimension=2, aspect_ratio=1.5).generate(
        mg.Domain(size=(2.0, 2.0, 0.1), periodic=True), seed=2
    )
    geometry = tmp_path / "grains.json"
    mg.io.save_microstructure(micro, geometry)
    args = ["periodic", str(geometry), "--material", "1=young:70e3,poisson:0.3", "--size", "0.3",
            "--plane", "stress", "--loading", "S11=100"]  # fmt: skip
    assert cli.main(args) == 0
    text = capsys.readouterr().out
    assert "plane stress" in text and "periods: (2, 0) (0, 2)" in text
    assert "E11=0.00142857" in text  # (one material: 100 / E)
    # a mesh read from a file, the periods of its oblique lattice given: its equations
    oblique = [[1.0, 0.1], [0.35, 0.8]]
    cells = whole_cell_mesh(random_germs(9, oblique, seed=7), oblique, size=0.1)
    mg.io.save_mesh(cells, tmp_path / "cells.vtu")
    args = ["periodic", str(tmp_path / "cells.vtu"), "--periods", "1,0.1;0.35,0.8",
            "--material", "1=young:70e3,poisson:0.3",
            "--equations", str(tmp_path / "ob.inp")]  # fmt: skip
    assert cli.main(args) == 0
    text = (tmp_path / "ob.inp").read_text(encoding="ascii")
    assert text.count("*EQUATION") == 2 * len(mesh_links(cells)) and "NSET=REF_2" in text


@pytest.mark.skipif(not has_mmg(), reason="MMG (pymmg) is not installed")
def test_the_command_line_meshes_whole_cells_of_a_lattice_of_space(tmp_path, capsys):
    """``morphogen periodic`` on a periodic tessellation with three periods: the whole
    cells of its germs repeated by that lattice, the periods of the element; one material
    gives its own law."""
    import json

    import morphogen as mg
    from morphogen import cli

    micro = mg.models.Voronoi(n_cells=5).generate(mg.Domain.cube(1.0, periodic=True), seed=1)
    geometry = tmp_path / "grains.json"
    mg.io.save_microstructure(micro, geometry)
    periods = "1,0,0;0.5,0.8660254037844386,0;0.2,0.1,0.9"
    args = ["periodic", str(geometry), "--periods", periods, "--size", "0.25", "--order", "1",
            "--material", "1=young:70e3,poisson:0.3", "--loading", "S11=100",
            "--save-mesh", str(tmp_path / "cells.vtu"), "--json"]  # fmt: skip
    assert cli.main(args) == 0
    out = json.loads(capsys.readouterr().out)
    lattice = [[float(v) for v in row.split(",")] for row in periods.split(";")]
    assert np.allclose(out["periods"], lattice)
    assert out["volume"] == pytest.approx(0.9 * np.sqrt(3) / 2)
    assert out["loadings"]["loading1"]["E11"] == pytest.approx(100 / 70e3, rel=1e-9)
    assert out["links"] > 0 and (tmp_path / "cells.vtu").exists()
