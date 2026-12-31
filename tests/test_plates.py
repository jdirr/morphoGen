"""Periodic plates (``morphogen.homogenization.plates``): the stiffness of Kirchhoff and Love
from the cell of a plate through its thickness, periodic in its plane, its faces free. On
10-node tetrahedra whose faces follow the layers, plates of homogeneous layers have the
stiffness of the classical theory of laminates to round-off — a homogeneous plate, bimetals
(and the curvature of Timoshenko's bimetallic strip), an unsymmetric laminate of turned
orthotropic plies —; the reference plane moves the stiffness as the theorem of parallel axes
has it; a plate of one material with holes expands freely without curving; the cells
stacked over meshes of the plane, the property of ``homogenize``, the configurations, and a
sandwich panel with a honeycomb core."""

from __future__ import annotations

import csv
import itertools

import numpy as np
import pytest

from helpers import box_mesh
from morphogen.config import ConfigError, load_config
from morphogen.homogenization import Material, homogenize
from morphogen.homogenization.fe import periodic_map
from morphogen.homogenization.plates import (
    GENERALIZED,
    PlateProblem,
    bowing_entries,
    plate_bowing,
    plate_cell,
    plate_conductance,
    plate_displacements,
    plate_entries,
    plate_inertance,
    plate_permeance,
    plate_stiffness,
    transmission_parameters,
)
from morphogen.mesh.tetra import TetMesh
from morphogen.mesh.triangles import TriMesh, rectangle_mesh


def _q(young: float, poisson: float) -> np.ndarray:
    """The reduced stiffness of an isotropic layer in plane stress (11, 22, 12)."""
    return (
        young
        / (1 - poisson**2)
        * np.array([[1, poisson, 0], [poisson, 1, 0], [0, 0, (1 - poisson) / 2]])
    )


def _laminate(layers):
    """The classical theory of laminates: ``layers`` of ``(z0, z1, Q, alpha)`` (alpha the
    membrane strains of a unit change of temperature, engineering shear) about the reference
    plane; returns the 6 x 6 stiffness and the thermal resultants of the plate held flat."""
    a, b, d = (np.zeros((3, 3)) for _ in range(3))
    nt, mt = np.zeros(3), np.zeros(3)
    for z0, z1, q, alpha in layers:
        a += q * (z1 - z0)
        b += q * (z1**2 - z0**2) / 2
        d += q * (z1**3 - z0**3) / 3
        nt -= q @ alpha * (z1 - z0)
        mt -= q @ alpha * (z1**2 - z0**2) / 2
    return np.block([[a, b], [b, d]]), np.concatenate([nt, mt])


def _flat_layers(n, h, phase, shake=0.2, seed=3) -> TetMesh:
    """A mesh of the box 1 x 1 x h whose interior nodes are moved in the plane only (the
    planes of the nodes, the interfaces of the layers, stay plane): ten-node tetrahedra."""
    base = box_mesh(n, upper=(1.0, 1.0, h), phase=phase)
    nodes = base.nodes.copy()
    inner = np.all((nodes[:, :2] > 1e-9) & (nodes[:, :2] < 1 - 1e-9), axis=1)
    rng = np.random.default_rng(seed)
    nodes[inner, :2] += shake / n[0] * rng.uniform(-1, 1, (int(inner.sum()), 2))
    return TetMesh(nodes, base.elements, base.phase, base.lower, base.upper, periodic=True)


def test_the_displacements_of_the_generalized_strains():
    """The six displacements: strains E + (z - zr) K in the plane, nothing across it."""
    nodes = np.random.default_rng(0).uniform(0, 1, (5, 3))
    u = plate_displacements(nodes, (0, 0, 0), (1, 1, 1))
    assert u.shape == (6, 5, 3) and GENERALIZED[3] == "K11"
    x, y, z = nodes[:, 0] - 0.5, nodes[:, 1] - 0.5, nodes[:, 2] - 0.5
    assert u[3, :, 0] == pytest.approx(z * x) and u[3, :, 2] == pytest.approx(-0.5 * x * x)
    assert u[5, :, 2] == pytest.approx(-0.5 * x * y)  # (2 K12 = 1)


@pytest.mark.parametrize("order", [1, 2])
def test_a_homogeneous_plate(order):
    """A homogeneous plate of thickness h, its nodes moved at random: A = h Q to round-off
    on both elements (the membrane strains are uniform), B = 0, and D = h^3 Q / 12 to
    round-off on 10-node tetrahedra (the fluctuation, the contraction across the plate, is
    quadratic in z); its membrane and bending moduli are those of its material. The linear
    tetrahedra take the strains of the plate at their points of integration exactly and its
    contraction across piecewise linearly: G12 in bending exact (a twist contracts nothing),
    E1 0.44 % stiff on four layers (as the square of their thickness)."""
    h = 0.8
    mesh = box_mesh((4, 4, 4), upper=(1.0, 1.3, h), order=order, perturb=0.2)
    out = plate_stiffness(mesh, {0: Material(young=10.0, poisson=0.3)})
    q = _q(10.0, 0.3)
    assert out["A"] == pytest.approx(h * q, abs=1e-12 * h * q.max())
    assert np.abs(out["B"]).max() < 1e-12 * h**2 * q.max()
    assert out["thickness"] == pytest.approx(h) and out["reference"] == pytest.approx(h / 2)
    assert out["membrane"]["E1"] == pytest.approx(10.0, rel=1e-12)
    assert out["membrane"]["nu12"] == pytest.approx(0.3, rel=1e-12)
    if order == 2:
        assert out["D"] == pytest.approx(h**3 / 12 * q, abs=1e-12 * h**3 * q.max())
        assert out["bending"]["E1"] == pytest.approx(10.0, rel=1e-12)
        assert out["bending"]["G12"] == pytest.approx(10.0 / 2.6, rel=1e-12)
    else:
        assert 1.004 < out["bending"]["E1"] / 10.0 < 1.005
        assert out["bending"]["G12"] == pytest.approx(10.0 / 2.6, rel=1e-12)
    assert "thermal_resultants" not in out


def test_a_coarse_plate_of_linear_tetrahedra():
    """The strains of Kirchhoff and Love taken at the points of integration: a homogeneous
    plate of a material that couples its strains in the plane to no stress across it (an
    orthotropic one of C13 = C23 = 0, whose fluctuations are zero) has A = h Q, B = 0 and
    D = h^3 Q / 12 to round-off on 2 x 2 x 2 boxes of 4-node tetrahedra moved at random,
    and its local stresses are those of the theory; the displacements of the curvatures
    interpolated at the nodes (quadratic, which 4-node tetrahedra do not hold) leave D two to
    four times too stiff on this mesh."""
    h = 0.6
    c = np.zeros((6, 6))
    c[:2, :2] = [[12.0, 3.0], [3.0, 8.0]]
    c[2, 2], c[3, 3], c[4, 4], c[5, 5] = 9.0, 3.0, 3.5, 2.5
    q = np.array([[12.0, 3.0, 0.0], [3.0, 8.0, 0.0], [0.0, 0.0, 2.5]])
    mesh = box_mesh((2, 2, 2), upper=(1.0, 1.3, h), perturb=0.3, seed=5)
    materials = {0: Material(stiffness=c.tolist())}
    problem = PlateProblem(mesh, materials)
    out = plate_stiffness(mesh, materials, problem=problem)
    tol = 1e-12 * q.max()
    assert out["A"] == pytest.approx(h * q, abs=tol * h)
    assert np.abs(out["B"]).max() < tol * h**2
    assert out["D"] == pytest.approx(h**3 / 12 * q, abs=tol * h**3)
    assert np.abs(problem.fluctuations()).max() < 1e-12
    lifts = plate_displacements(mesh.nodes, mesh.lower, mesh.upper).reshape(6, -1).T
    assert np.array_equal(problem.unit_displacements(), lifts + problem.fluctuations())
    fields = problem.fields(resultants=(0.0, 0.0, 0.0, 0.0, 1.0, 0.0))  # M22 = 1
    zc = mesh.nodes[mesh.elements].mean(axis=1)[:, 2] - h / 2
    curvatures = np.linalg.solve(h**3 / 12 * q, [0.0, 1.0, 0.0])
    expected = zc[:, None] * (q @ curvatures)[None, :]
    assert np.allclose(fields["stress"][:, [0, 1, 5]], expected, atol=1e-12 / h**2)
    assert np.abs(fields["stress"][:, 2:5]).max() < 1e-12 / h**2
    k = problem._stiffness()
    u = np.column_stack([lifts[:, j] + problem._solve(("plate",), -(k @ lifts[:, j]))[0]
                         for j in range(6)])  # fmt: skip
    interpolated = u.T @ (k @ u) / problem.area
    ratios = np.diag(interpolated[3:, 3:]) / np.diag(out["D"])
    assert 1.5 < ratios.min() and ratios.max() < 5.0


def test_ten_node_tetrahedra_hold_the_displacements_of_the_plate():
    """On straight 10-node tetrahedra, which hold the displacements of the generalized
    strains (quadratic), their strains taken at the points of integration change nothing:
    the stiffness and the thermal resultants of a cell of two phases are those of the
    displacements interpolated at the nodes (their fluctuations solved for their nodal
    forces) to round-off."""
    mats = {0: Material(young=10.0, poisson=0.3, expansion=1e-5),
            1: Material(young=2.0, poisson=0.4, expansion=4e-5)}  # fmt: skip

    def phase(centres):
        return (np.hypot(centres[:, 0] - 0.5, centres[:, 2] - 0.3) < 0.25).astype(int)

    mesh = box_mesh((3, 3, 4), upper=(1.0, 1.0, 0.6), phase=phase, order=2, perturb=0.2)
    problem = PlateProblem(mesh, mats, reference=0.2, solver="direct")
    out = plate_stiffness(mesh, mats, problem=problem)
    k = problem._stiffness()
    lifts = problem._lifts()
    u = np.column_stack([lifts[:, j] + problem._solve(("plate",), -(k @ lifts[:, j]))[0]
                         for j in range(6)])  # fmt: skip
    abd = u.T @ (k @ u) / problem.area
    assert out["tensor"] == pytest.approx(abd, abs=1e-12 * np.abs(abd).max())
    thermal = -(u.T @ problem._thermal_forces()[0]) / problem.area
    assert out["thermal_resultants"] == pytest.approx(thermal, abs=1e-12 * np.abs(thermal).max())


@pytest.mark.parametrize("order", [1, 2])
def test_a_plate_extruded_from_its_section(order):
    """The cell of a plate the same along x, extruded from a mesh of its section in the
    plane y-z (as the 2-D structure genomes of OpenSG): with the nodes of each line along x
    tied (``prismatic=0``) its fluctuations are those of the 3- or 6-node triangles, the
    same on each line, its stiffness, transverse shear and thermal resultants the same
    whatever the width of the layer and the number of its layers; untied, 10-node
    tetrahedra have more freedom across the layer, and their stiffness depends on its width
    (that of 4-node ones does not: their mesh is the same from one layer to the next)."""
    plane = rectangle_mesh((0.0, 0.0), (1.0, 0.5), (6, 3), order=order)
    centre = plane.nodes[plane.elements[:, :3]].mean(axis=1)
    phase = np.where(np.hypot(centre[:, 0] - 0.5, centre[:, 1] - 0.25) < 0.17, 1, 0)
    section = TriMesh(plane.nodes, plane.elements, phase, plane.lower, plane.upper)
    mats = {0: Material(young=70.0, poisson=0.3, expansion=2.3e-5),
            1: Material(young=3.5, poisson=0.35, expansion=6e-5)}  # fmt: skip

    def solve(width, layers, prismatic):
        mesh = section.linear().extruded(thickness=width, z0=0.0, layers=layers)
        mesh = mesh.quadratic() if order == 2 else mesh
        cell = TetMesh(mesh.nodes[:, [2, 0, 1]], mesh.elements, mesh.phase,
                       mesh.lower[[2, 0, 1]], mesh.upper[[2, 0, 1]], periodic=True)  # fmt: skip
        problem = PlateProblem(cell, mats, prismatic=prismatic, solver="direct")
        return problem, plate_stiffness(cell, mats, shear=True, problem=problem)

    keys = ("tensor", "shear_stiffness", "thermal_resultants")
    thin = solve(0.05, 1, 0)[1]
    for width, layers in ((0.4, 1), (0.4, 3)):
        problem, out = solve(width, layers, 0)
        for key in keys:
            assert out[key] == pytest.approx(thin[key], abs=1e-12 * np.abs(thin[key]).max())
        w = problem.fluctuations().reshape(-1, 3, 6)
        lines = np.unique(np.round(problem.mesh.nodes[:, 1:] * 1e9), axis=0, return_inverse=True)
        first = np.zeros(len(lines[0]), dtype=int)
        first[lines[1].ravel()] = np.arange(problem.mesh.n_nodes)
        assert np.abs(w - w[first[lines[1].ravel()]]).max() < 1e-12 * np.abs(w).max()
    untied = solve(0.4, 1, None)[1]["tensor"]
    gap = np.abs(untied - thin["tensor"]).max() / np.abs(thin["tensor"]).max()
    assert gap < 1e-12 if order == 1 else gap > 1e-4
    for wrong in (2, True):
        with pytest.raises(ValueError, match="prismatic"):
            PlateProblem(problem.mesh, mats, prismatic=wrong)


@pytest.mark.parametrize("nu", [(0.3, 0.3), (0.2, 0.4)])
def test_bimetals(nu):
    """Two layers of 0.4 of moduli 10 and 30, expanding by 1e-5 and 3e-5 per kelvin, on a
    mesh moved in its plane: their stiffness and thermal resultants those of the theory of
    laminates to round-off, B nonzero; with equal Poisson's ratios the free plate curves as
    Timoshenko's bimetallic strip, 6 (a2 - a1)(1 + m)^2 / (h (3 (1 + m)^2 + (1 + m n)
    (m^2 + 1 / (m n)))), m the ratio of the thicknesses and n that of the moduli."""
    h, (nu1, nu2) = 0.8, nu
    mats = {0: Material(young=10.0, poisson=nu1, expansion=1e-5),
            1: Material(young=30.0, poisson=nu2, expansion=3e-5)}  # fmt: skip
    mesh = _flat_layers((3, 3, 8), h, lambda c: (c[:, 2] > 0.4).astype(int)).quadratic()
    out = plate_stiffness(mesh, mats)
    abd, thermal = _laminate([(-0.4, 0.0, _q(10.0, nu1), np.array([1e-5, 1e-5, 0])),
                              (0.0, 0.4, _q(30.0, nu2), np.array([3e-5, 3e-5, 0]))])  # fmt: skip
    assert out["tensor"] == pytest.approx(abd, abs=1e-12 * np.abs(abd).max())
    assert np.abs(out["B"]).max() > 0.1 * np.abs(out["D"]).max()
    assert out["thermal_resultants"] == pytest.approx(thermal, abs=1e-12 * np.abs(thermal).max())
    free = -np.linalg.solve(abd, thermal)
    assert out["thermal_curvatures"] == pytest.approx(free[3:], rel=1e-10)
    if nu1 == nu2:
        m, n = 1.0, 10.0 / 30.0
        shape = 3 * (1 + m) ** 2 + (1 + m * n) * (m**2 + 1 / (m * n))
        bimetal = 6 * 2e-5 * (1 + m) ** 2 / (h * shape)
        assert out["thermal_curvatures"][:2] == pytest.approx([bimetal, bimetal], rel=1e-10)
        assert out["thermal_curvatures"][2] == pytest.approx(0.0, abs=1e-12 * bimetal)


def _ply() -> Material:
    """A unidirectional ply of carbon and epoxy, its fibres along its first axis (GPa)."""
    e1, e2, g12, nu12, nu23 = 181.0, 10.3, 7.17, 0.28, 0.4
    s = np.zeros((6, 6))
    s[0, 0], s[1, 1], s[2, 2] = 1 / e1, 1 / e2, 1 / e2
    s[0, 1] = s[1, 0] = s[0, 2] = s[2, 0] = -nu12 / e1
    s[1, 2] = s[2, 1] = -nu23 / e2
    s[3, 3], s[4, 4], s[5, 5] = 2 * (1 + nu23) / e2, 1 / g12, 1 / g12
    return Material.anisotropic(np.linalg.inv(s), expansion=(-0.5e-6, 30e-6, 30e-6))


def test_an_unsymmetric_laminate_of_turned_plies():
    """The laminate [0/45/-30/90] of plies of carbon and epoxy turned about z (the grains
    of the mesh, their orientations): its stiffness, B full (stretching, bending and
    twisting coupled), and its thermal resultants those of the theory of laminates to
    round-off, the reduced stiffness of each ply C_pp - C_pn C_nn^-1 C_np (p: 11, 22, 12;
    n: 33, 23, 31) of its stiffness turned; the free plate twists."""
    h, angles = 0.8, (0.0, 45.0, -30.0, 90.0)
    bounds = np.linspace(0.0, h, len(angles) + 1)
    ply = _ply()
    flat = _flat_layers((3, 3, 8), h, None, seed=5)
    centres = flat.nodes[flat.elements].mean(axis=1)
    which = np.clip(np.searchsorted(bounds, centres[:, 2]) - 1, 0, len(angles) - 1)
    euler = np.array([[a, 0.0, 0.0] for a in angles])
    mesh = TetMesh(flat.nodes, flat.elements, flat.phase, flat.lower, flat.upper, periodic=True,
                   cell=which, orientations=euler).quadratic()  # fmt: skip
    out = plate_stiffness(mesh, {0: ply})
    p, n = [0, 1, 5], [2, 3, 4]
    layers = []
    for k in range(len(angles)):
        c = ply.matrix("elastic", euler[k : k + 1])[0]
        q = c[np.ix_(p, p)] - c[np.ix_(p, n)] @ np.linalg.solve(c[np.ix_(n, n)], c[np.ix_(n, p)])
        a = ply.expansion_tensor(euler[k : k + 1]).reshape(3, 3)
        layers.append((bounds[k] - h / 2, bounds[k + 1] - h / 2, q,
                       np.array([a[0, 0], a[1, 1], 2 * a[0, 1]])))  # fmt: skip
    abd, thermal = _laminate(layers)
    assert out["tensor"] == pytest.approx(abd, abs=1e-12 * np.abs(abd).max())
    assert np.abs(out["B"][:, 2]).max() > 1e-3 * np.abs(abd).max()  # (twisting coupled)
    assert out["thermal_resultants"] == pytest.approx(thermal, abs=1e-12 * np.abs(thermal).max())
    assert np.abs(out["thermal_curvatures"][2]) > 0.1 * np.abs(out["thermal_curvatures"][:2]).max()


def test_laminates_stacked_over_a_rectangle():
    """The laminate [0/45/-30/90] stacked over the rectangle of the plane (``rectangle_mesh``)
    with the angles of its plies (``orientations``): the stiffness of the theory of laminates
    to round-off. A symmetric cross-ply [0/90]s of tows of carbon fibres in epoxy (the
    composite cylinders, their fibres along their third axis: Bunge's angles (90 + angle, 90,
    0)): B nothing, balanced (A11 = A22, D11 > D22: the outer plies along x), the layers
    without an orientation turned by none."""
    from morphogen.homogenization.unidirectional import composite_cylinders
    from morphogen.mesh.triangles import rectangle_mesh

    h, angles = 0.8, (0.0, 45.0, -30.0, 90.0)
    heights = np.linspace(0.0, h, len(angles) + 1)
    plane = rectangle_mesh(upper=(1.0, 1.0), shape=(3, 3), order=2)
    cell = plate_cell(plane, heights, orientations=angles)
    ply = _ply()
    out = plate_stiffness(cell, {0: ply})
    p, n = [0, 1, 5], [2, 3, 4]
    layers = []
    for k, a in enumerate(angles):
        c = ply.matrix("elastic", np.array([[a, 0.0, 0.0]]))[0]
        q = c[np.ix_(p, p)] - c[np.ix_(p, n)] @ np.linalg.solve(c[np.ix_(n, n)], c[np.ix_(n, p)])
        layers.append((heights[k] - h / 2, heights[k + 1] - h / 2, q, np.zeros(3)))
    abd, _ = _laminate(layers)
    assert out["tensor"] == pytest.approx(abd, abs=1e-12 * np.abs(abd).max())
    tow = composite_cylinders(Material(young=230.0, poisson=0.2),
                              Material(young=3.5, poisson=0.35), 0.6).material()  # fmt: skip
    cross = plate_cell(
        plane,
        [0.0, 0.2, 0.6, 0.8],
        phases=[1, 1, 1],
        orientations=[(90.0, 90.0, 0.0), (180.0, 90.0, 0.0), (90.0, 90.0, 0.0)],
    )
    plate = plate_stiffness(cross, {1: tow})
    scale = np.abs(plate["tensor"]).max()
    assert np.abs(plate["B"]).max() < 1e-12 * scale
    assert plate["A"][1, 1] == pytest.approx(plate["A"][0, 0], rel=1e-12)
    assert plate["D"][0, 0] > 2.0 * plate["D"][1, 1]
    with pytest.raises(ValueError, match="one per layer"):
        plate_cell(plane, heights, orientations=[0.0])


def test_the_reference_plane():
    """The bottom face as the reference plane of the bimetal, s = -h/2 from the middle:
    A' = A, B' = B - s A, D' = D - 2 s B + s^2 A (the theorem of parallel axes), and the
    same free plate."""
    mats = {0: Material(young=10.0, poisson=0.25, expansion=1e-5),
            1: Material(young=30.0, poisson=0.35, expansion=2e-5)}  # fmt: skip
    mesh = box_mesh((3, 3, 6), upper=(1.0, 1.0, 0.6), order=2,
                    phase=lambda c: (c[:, 2] > 0.2).astype(int))  # fmt: skip
    middle = plate_stiffness(mesh, mats)
    bottom = plate_stiffness(mesh, mats, reference=0.0)
    a, b, d, s = middle["A"], middle["B"], middle["D"], -0.3
    scale = np.abs(middle["tensor"]).max()
    assert bottom["A"] == pytest.approx(a, abs=1e-12 * scale)
    assert bottom["B"] == pytest.approx(b - s * a, abs=1e-12 * scale)
    assert bottom["D"] == pytest.approx(d - 2 * s * b + s**2 * a, abs=1e-12 * scale)
    shifted = middle["thermal_strains"] + s * middle["thermal_curvatures"]  # (E' = E + s K)
    assert bottom["thermal_strains"] == pytest.approx(shifted, rel=1e-9)


def test_the_hygromorph_multilayers_are_laminates():
    """The hygromorph multilayers of ``coupling.plates`` (the classical theory of laminates
    in closed form) under a uniform concentration: a layer of 0.3 that swells by 0.02 along
    x and 0.005 along y under one of 0.5 that does not, its stiffness, the strains of its
    bottom face and its curvatures those of the elements of its cell, the swelling as an
    expansion, to round-off."""
    from morphogen.coupling.plates import Layer, Multilayer

    multi = Multilayer([Layer(thickness=0.3, young=10.0, poisson=0.3, beta_x=0.02, beta_y=0.005),
                        Layer(thickness=0.5, young=30.0, poisson=0.35)])  # fmt: skip
    strains, curvatures = multi.deformation(np.ones(len(multi.z)), full=True)
    mats = {0: Material(young=10.0, poisson=0.3, expansion=(0.02, 0.005, 0.0)),
            1: Material(young=30.0, poisson=0.35, expansion=0.0)}  # fmt: skip
    mesh = box_mesh((3, 3, 8), upper=(1.0, 1.0, 0.8), order=2,
                    phase=lambda c: (c[:, 2] > 0.3).astype(int))  # fmt: skip
    out = plate_stiffness(mesh, mats, reference=0.0)  # (the bottom face, as the multilayers)
    a, b, d = multi.stiffness()
    abd = np.block([[a, b], [b, d]])
    assert out["tensor"] == pytest.approx(abd, abs=1e-12 * np.abs(abd).max())
    assert out["thermal_strains"] == pytest.approx(strains, abs=1e-12)
    assert out["thermal_curvatures"] == pytest.approx(curvatures, abs=1e-12)


def _bending_gradient(layers) -> np.ndarray:
    """The compliance of the bending gradient of a laminate by its closed form (Lebee and Sab
    2011, part I eq. 42): ``layers`` of ``(z0, z1, Q, S)`` about the middle, ``Q`` the reduced
    stiffness (11, 22, 12) and ``S`` the compliance of the transverse shears ``(2 e13,
    2 e23)`` of each layer. The gradient along ``c`` of the unit moment ``ab`` loads each
    layer with the column ``c`` of the plane stresses of that moment; the shear stresses
    balance it across the thickness from the free lower face, and the compliance is their
    energy, ``int s.S.s dz``."""
    a, b, d = (np.zeros((3, 3)) for _ in range(3))
    for z0, z1, q, _ in layers:
        a += q * (z1 - z0)
        b += q * (z1**2 - z0**2) / 2
        d += q * (z1**3 - z0**3) / 3
    c = np.linalg.inv(np.block([[a, b], [b, d]]))
    x, w = np.polynomial.legendre.leggauss(5)
    f, shear = np.zeros((6, 6)), np.zeros((2, 6))  # (s13, s23 of the six gradients)
    for z0, z1, q, s in layers:
        # the loads f0 + z f1 of the plane stresses (q c[:3, 3:] + z q c[3:, 3:]) of the moments
        f0, f1 = (np.block([[m[0], m[2]], [m[2], m[1]]]) for m in (q @ c[:3, 3:], q @ c[3:, 3:]))
        for z, wz in zip(0.5 * (z0 + z1 + (z1 - z0) * x), 0.5 * (z1 - z0) * w, strict=True):
            local = shear - f0 * (z - z0) - f1 * (z * z - z0 * z0) / 2
            f += wz * local.T @ s @ local
        shear = shear - f0 * (z1 - z0) - f1 * (z1**2 - z0**2) / 2
    assert np.abs(shear).max() < 1e-9 * np.abs(f0).max()  # (the upper face free: N = 0)
    return f


#: the gradients of the shear forces of Reissner and Mindlin, R = 2/3 i.Q (6 x 2)
_REISSNER = np.array([[2, 0], [0, 0], [0, 1], [0, 0], [0, 2], [1, 0]]) / 3.0


def test_the_transverse_shear_of_a_homogeneous_plate():
    """Reissner: the shear stresses of a homogeneous plate are parabolic across it and its
    shear stiffness is 5/6 G h. On 10-node tetrahedra, the nodes moved at random, 8 layers
    of elements across the plate give it within 1e-4 (the error falls as the fourth power of
    their size); the compliance of its bending gradient is that of the shear forces alone,
    6 / (5 G h) (Q1^2 + Q2^2), ``Q1 = R111 + R122`` and ``Q2 = R121 + R222`` (no warping),
    whatever its reference plane."""
    h, g = 0.8, 10.0 / 2.6
    mesh = box_mesh((3, 3, 8), upper=(1.0, 1.3, h), order=2, perturb=0.2)
    material = {0: Material(young=10.0, poisson=0.3)}
    out = plate_stiffness(mesh, material, shear=True)
    assert out["shear_stiffness"] == pytest.approx(5 / 6 * g * h * np.eye(2), abs=1e-4 * g * h)
    assert out["shear_moduli"]["G13"] == pytest.approx(g, rel=1e-4)
    forces = np.array([[1, 0, 0, 0, 0, 1], [0, 0, 1, 0, 1, 0]])
    reissner = 6 / (5 * g * h) * forces.T @ forces
    assert out["bending_gradient"] == pytest.approx(reissner, abs=1e-4 * reissner.max())
    assert out["warping"] < 1e-12
    moved = plate_stiffness(mesh, material, shear=True, reference=0.1)
    scale = np.abs(out["bending_gradient"]).max()
    assert moved["bending_gradient"] == pytest.approx(out["bending_gradient"], abs=1e-10 * scale)
    assert "bending_gradient" not in plate_stiffness(mesh, material)  # (on demand)


@pytest.mark.parametrize("nu", [(0.3, 0.3), (0.2, 0.4)])
def test_the_transverse_shear_of_bimetals(nu):
    """Two layers of 0.4 of moduli 10 and 30, their faces followed by 8 layers of elements
    each: the compliance of their bending gradient that of the closed form of laminates
    within 1e-5, and their shear stiffness its part of the shear forces. Of equal Poisson's
    ratios, the plate is one of Reissner and Mindlin (no warping, Lebee and Sab part II);
    of different ones, the warping weighs 2 % of the compliance."""
    h, (nu1, nu2) = 0.8, nu
    mats = {0: Material(young=10.0, poisson=nu1), 1: Material(young=30.0, poisson=nu2)}
    mesh = _flat_layers((3, 3, 16), h, lambda c: (c[:, 2] > 0.4).astype(int)).quadratic()
    out = plate_stiffness(mesh, mats, shear=True)
    shear = [2 * (1 + nu1) / 10.0 * np.eye(2), 2 * (1 + nu2) / 30.0 * np.eye(2)]
    f = _bending_gradient([(-0.4, 0.0, _q(10.0, nu1), shear[0]),
                           (0.0, 0.4, _q(30.0, nu2), shear[1])])  # fmt: skip
    assert out["bending_gradient"] == pytest.approx(f, abs=1e-5 * np.abs(f).max())
    stiffness = np.linalg.inv(_REISSNER.T @ f @ _REISSNER)
    assert out["shear_stiffness"] == pytest.approx(stiffness, abs=1e-5 * stiffness.max())
    if nu1 == nu2:
        assert out["warping"] < 1e-9
    else:
        assert out["warping"] == pytest.approx(0.019364, rel=1e-3)


def test_the_transverse_shear_of_an_unsymmetric_laminate_of_turned_plies():
    """The laminate [0/45/-30/90] of plies of carbon and epoxy turned about z: the compliance
    of its bending gradient, all its 21 terms coupled, that of the closed form of laminates,
    within 1e-4 on 4 layers of elements per ply, its error falling as the fourth power of
    their size; its shear stiffness anisotropic (F12 nonzero) and its warping a tenth of
    its compliance."""
    h, angles = 0.8, (0.0, 45.0, -30.0, 90.0)
    bounds = np.linspace(0.0, h, len(angles) + 1)
    ply, euler = _ply(), np.array([[a, 0.0, 0.0] for a in angles])
    p, n = [0, 1, 5], [2, 3, 4]
    layers = []
    for k in range(len(angles)):
        c = ply.matrix("elastic", euler[k : k + 1])[0]
        q = c[np.ix_(p, p)] - c[np.ix_(p, n)] @ np.linalg.solve(c[np.ix_(n, n)], c[np.ix_(n, p)])
        shear = np.linalg.inv(c)[np.ix_([4, 3], [4, 3])]  # (2 e13, 2 e23)
        layers.append((bounds[k] - h / 2, bounds[k + 1] - h / 2, q, shear))
    f = _bending_gradient(layers)
    errors = []
    for divisions in (8, 16):
        flat = _flat_layers((3, 3, divisions), h, None, seed=5)
        centres = flat.nodes[flat.elements].mean(axis=1)
        which = np.clip(np.searchsorted(bounds, centres[:, 2]) - 1, 0, len(angles) - 1)
        mesh = TetMesh(flat.nodes, flat.elements, flat.phase, flat.lower, flat.upper,
                       periodic=True, cell=which, orientations=euler).quadratic()  # fmt: skip
        out = plate_stiffness(mesh, {0: ply}, shear=True)
        errors.append(np.abs(out["bending_gradient"] - f).max() / np.abs(f).max())
    assert errors[1] < 1e-4 and 10 < errors[0] / errors[1] < 25
    stiffness = np.linalg.inv(_REISSNER.T @ f @ _REISSNER)
    assert out["shear_stiffness"] == pytest.approx(stiffness, rel=1e-4)
    assert abs(stiffness[0, 1]) > 0.02 * stiffness[0, 0]
    assert out["warping"] == pytest.approx(0.0992, abs=1e-3)


def _bowing(layers):
    """The bowing of a laminate by its closed form: ``layers`` of ``(z0, z1, Q, alpha, k)``
    about the middle (isotropic expansions and conductivities); the temperature of the
    conduction in series across them, the faces at -1/2 and +1/2, linear in each layer (its
    drop as its resistance ``(z1 - z0) / k``), loads the layers as a change of temperature:
    the resultants of the plate held flat and the strains and curvatures of the free plate."""
    abd, _ = _laminate([(z0, z1, q, np.zeros(3)) for z0, z1, q, _, _ in layers])
    flux = 1.0 / sum((z1 - z0) / k for z0, z1, _, _, k in layers)
    x, w = np.polynomial.legendre.leggauss(3)
    resultants, t0 = np.zeros(6), -0.5
    for z0, z1, q, alpha, k in layers:
        for z, wz in zip(0.5 * (z0 + z1 + (z1 - z0) * x), 0.5 * (z1 - z0) * w, strict=True):
            stress = q @ np.array([alpha, alpha, 0.0]) * (t0 + flux * (z - z0) / k)
            resultants -= wz * np.concatenate([stress, z * stress])
        t0 += flux * (z1 - z0) / k
    return resultants, -np.linalg.solve(abd, resultants)


def test_the_bowing_of_a_homogeneous_plate():
    """A unit difference of temperature between the faces of a homogeneous plate, their mean
    unchanged, its nodes moved at random: its temperature linear across it, the free plate
    curves by alpha / h without stretching, to round-off, whatever its conductivity (its
    conductance across k / h); a plate of one swelling material between a humid face and a
    dry one (``physics="diffusion"``) by its swelling over h. Transport phenomena that bow
    nothing refused."""
    h = 0.8
    mesh = box_mesh((3, 3, 4), upper=(1.0, 1.3, h), order=2, perturb=0.2)
    hot = {0: Material(young=10.0, poisson=0.3, expansion=1e-5, conductivity=2.0)}
    out = plate_bowing(mesh, hot)
    assert out["curvatures"] == pytest.approx([1e-5 / h, 1e-5 / h, 0.0], abs=1e-12 * 1e-5)
    assert np.abs(out["strains"]).max() < 1e-12 * 1e-5
    assert out["conductance"] == pytest.approx(2.0 / h, rel=1e-12)
    wet = {0: Material(young=10.0, poisson=0.3, swelling=0.02, diffusivity=3.0)}
    out = plate_bowing(mesh, wet, physics="diffusion")
    assert out["curvatures"] == pytest.approx([0.02 / h, 0.02 / h, 0.0], abs=1e-12 * 0.02)
    assert bowing_entries(out)["kappa1"] == pytest.approx(0.02 / h, rel=1e-12)
    with pytest.raises(ValueError, match="physics"):
        plate_bowing(mesh, hot, physics="electrical")


@pytest.mark.parametrize("reference", [None, 0.3])
def test_the_bowing_of_bimetals(reference):
    """Layers of 0.4 of moduli 10 and 30, Poisson's ratios 0.25 and 0.35, expanding by 1e-5
    and 3e-5 per kelvin, of conductivities 1 and 4, the upper face a kelvin warmer than the
    lower one: the temperature in series across them, linear in each, and the resultants
    and the bowing of the theory of laminates for it, to round-off; the curvatures the same
    about any reference plane, the strains those of the plane; the conductance across that
    of the layers in series."""
    h = 0.8
    mesh = _flat_layers((3, 3, 8), h, lambda c: (c[:, 2] > 0.4).astype(int)).quadratic()
    mats = {0: Material(young=10.0, poisson=0.25, expansion=1e-5, conductivity=1.0),
            1: Material(young=30.0, poisson=0.35, expansion=3e-5, conductivity=4.0)}  # fmt: skip
    out = plate_bowing(mesh, mats, reference=reference)
    resultants, free = _bowing([(-0.4, 0.0, _q(10.0, 0.25), 1e-5, 1.0),
                                (0.0, 0.4, _q(30.0, 0.35), 3e-5, 4.0)])  # fmt: skip
    assert out["curvatures"] == pytest.approx(free[3:], abs=1e-12 * np.abs(free[3:]).max())
    shift = 0.0 if reference is None else reference - h / 2  # (the strains of the plane)
    strains = free[:3] + shift * free[3:]
    assert out["strains"] == pytest.approx(strains, abs=1e-12 * np.abs(free[3:]).max())
    if reference is None:
        assert out["resultants"] == pytest.approx(resultants, abs=1e-12 * np.abs(resultants).max())
    assert out["conductance"] == pytest.approx(1.0 / (0.4 / 1.0 + 0.4 / 4.0), rel=1e-12)
    problem = PlateProblem(mesh, mats, reference=reference)  # the solutions shared
    plate_stiffness(mesh, mats, problem=problem)
    shared = plate_bowing(mesh, mats, problem=problem)
    assert len(problem.infos) == 6  # (the six of the stiffness only)
    assert shared["curvatures"] == pytest.approx(out["curvatures"], rel=1e-12)


@pytest.mark.slow
def test_the_bowing_of_a_sandwich_panel():
    """The sandwich of the template (skins of 0.05 over a hexagonal honeycomb 1 high, walls
    of 0.1, 1 apart), all aluminium, its cells empty, a kelvin between its faces: its core
    holds the difference (its walls conduct through a fifth of its area: the conductance
    across 5 % below the skins and the walls in series, the spreading of the heat between
    them aside), its skins nearly at the temperatures of the faces; it bows as sandwich
    panels do, by alpha dT / d, dT the difference of the mean temperatures of its skins and
    d the distance between them (Allen), within 1e-3, isotropic, without stretching."""
    from morphogen.domain import Domain
    from morphogen.mesh.triangles import plane_mesh
    from morphogen.models.honeycomb import Honeycomb

    core = Honeycomb(cell_size=1.0, wall_thickness=0.1, arrangement="hexagonal")
    box = Domain(size=(2.0, 2 * np.sqrt(3), 1.0), periodic=True)
    section = plane_mesh(core.generate(box, seed=1), size=0.2, order=2)
    panel = plate_cell(section, [0.0, 0.05, 0.55, 1.05, 1.1], phases=[1, None, None, 1])
    aluminium = Material(young=70.0, poisson=0.33, expansion=2.3e-5, conductivity=1.0)
    out = plate_bowing(panel, {0: Material(void=True), 1: aluminium})
    walls = 1 - 0.9**2  # (the fraction of the walls of regular hexagons)
    series = 2 * 0.05 + 1.0 / walls  # (the resistance of the skins and the walls)
    assert 0.94 < out["conductance"] * series < 0.97
    skins = 1.0 - 0.05 / series  # the difference of the mean temperatures of the skins
    assert out["curvatures"][0] == pytest.approx(2.3e-5 * skins / 1.05, rel=1e-3)
    assert out["curvatures"][1] == pytest.approx(out["curvatures"][0], rel=1e-4)
    assert np.abs(out["strains"]).max() < 1e-4 * out["curvatures"][0]


def test_the_mass_of_plates():
    """The mass of a plate per unit area and its moments about its reference plane from the
    densities of its materials, to round-off: a homogeneous plate 0.8 thick, its nodes moved
    at random, rho h, its first moment about a plane 0.1 above its lower face and its
    rotary inertia rho h^3 / 12 about its middle; a bimetal the sum over its layers; none
    without densities; the arguments of the transmission of the panel in SI units (mm,
    GPa and g/cm^3: D in N m), the membrane stiffness and the coupling of the unsymmetric
    bimetal with them."""
    h = 0.8
    mesh = box_mesh((3, 3, 4), upper=(1.0, 1.3, h), order=2, perturb=0.2)
    out = plate_stiffness(mesh, {0: Material(young=10.0, poisson=0.3, density=2.5)},
                          reference=0.1)  # fmt: skip
    first = 2.5 * (h**2 / 2 - 0.1 * h)
    assert out["mass_moments"][:2] == pytest.approx([2.5 * h, first], rel=1e-12)
    assert out["rotary_inertia"] == pytest.approx(2.5 * h**3 / 12, rel=1e-12)
    assert "mass" not in plate_stiffness(mesh, {0: Material(young=10.0, poisson=0.3)})
    mesh = _flat_layers((3, 3, 8), h, lambda c: (c[:, 2] > 0.4).astype(int)).quadratic()
    mats = {0: Material(young=10.0, poisson=0.3, density=1.0),
            1: Material(young=30.0, poisson=0.3, density=3.0)}  # fmt: skip
    out = plate_stiffness(mesh, mats, shear=True)
    assert out["mass"] == pytest.approx(0.4 * 1.0 + 0.4 * 3.0, rel=1e-12)
    assert out["rotary_inertia"] == pytest.approx((1.0 + 3.0) * 0.4**3 / 3, rel=1e-12)
    si = transmission_parameters(out, unit=1e-3, stress_unit=1e9, density_unit=1e3)
    assert si["mass"] == pytest.approx(1.6, rel=1e-12)  # (kg/m^2)
    assert si["bending"] == pytest.approx(out["D"], rel=1e-12)  # (GPa mm^3 = N m)
    assert si["shear"] == pytest.approx(out["shear_stiffness"] * 1e6, rel=1e-12)
    assert si["coupling"] == pytest.approx(out["B"] * 1e3, rel=1e-12)
    light = {0: Material(young=1.0, poisson=0.3), 1: Material(young=3.0, poisson=0.3)}
    with pytest.raises(ValueError, match="densities"):
        transmission_parameters(plate_stiffness(mesh, light))


def _has_mmg() -> bool:
    from morphogen.mesh.conforming import has_mmg

    return has_mmg()


needs_mmg = pytest.mark.skipif(not _has_mmg(), reason="MMG (pymmg) is not installed")


def _random_laminate():
    """Layers of 0.3 (phase 1) and 0.5 (phase 0) along z in a periodic box 1.6 high, their
    stack shifted at random: an unsymmetric laminate."""
    from morphogen.domain import Domain
    from morphogen.models.base import model_from_config

    model = model_from_config({"type": "random_laminate", "thickness": 0.3, "spacing": 0.5,
                               "axis": 2})  # fmt: skip
    return model.generate(Domain(size=(1.0, 1.0, 1.6), periodic=True), seed=3)


_LAYERS = {0: Material(young=10.0, poisson=0.3, expansion=1e-5),
           1: Material(young=40.0, poisson=0.2, expansion=4e-5)}  # fmt: skip


@needs_mmg
def test_a_laminate_meshed_in_space():
    """A random laminate meshed in space by the conforming mesher (its interfaces, planes,
    exact in the level set): the stiffness and the thermal resultants of the theory of
    laminates of its layers about the middle of the box, B nonzero, the free plate
    curving."""
    from morphogen.mesh.conforming import conforming_mesh

    micro = _random_laminate()
    out = plate_stiffness(conforming_mesh(micro, size=0.25, order=2, phases="all"), _LAYERS)
    edges = sorted({0.0, 1.6, *micro.starts.tolist(), *micro.ends.tolist()})
    layers = []
    for a, b in itertools.pairwise(edges):
        inside = any(s <= 0.5 * (a + b) < e for s, e in zip(micro.starts, micro.ends, strict=True))
        young, poisson, alpha = (40.0, 0.2, 4e-5) if inside else (10.0, 0.3, 1e-5)
        layers.append((a - 0.8, b - 0.8, _q(young, poisson), np.array([alpha, alpha, 0.0])))
    abd, thermal = _laminate(layers)
    assert out["tensor"] == pytest.approx(abd, abs=1e-12 * np.abs(abd).max())
    assert out["thermal_resultants"] == pytest.approx(thermal, abs=1e-9 * np.abs(thermal).max())
    assert np.abs(out["B"]).max() > 0.01 * np.abs(out["A"]).max()


@needs_mmg
def test_a_run_of_a_laminate_meshed_in_space(tmp_path):
    """The same laminate run as configured, meshed in space (tetrahedra: ``mesh.plane`` left
    to its default): its row has its stiffness isotropic in its plane, as its layers are
    (A66 = (A11 - A12) / 2, nothing couples the shear, B and D alike), and the free plate
    curving alike along x and y; its transverse shear (``plate_shear``, the same solutions)
    isotropic too, its layers of different Poisson's ratios warping it a little; its bowing
    under a difference of temperature between its faces (``plate_bowing``) isotropic, its
    conductance across that of its layers in series; the sound it lets through as a panel
    (``plate_sound``: its mass in kg/m^2 from densities in g/cm^3, the mass law, its Rw),
    refused without the densities."""
    from morphogen.pipeline import run

    data = {"model": {"type": "random_laminate", "thickness": 0.3, "spacing": 0.5, "axis": 2},
            "domain": {"size": [1.0, 1.0, 1.6], "periodic": True}, "seed": 3,
            "mesh": {"size": 0.25},
            "homogenization": {"method": "fe", "boundary_conditions": ["periodic"],
                               "properties": ["plate_stiffness", "plate_shear",
                                              "plate_conductance", "plate_bowing",
                                              "plate_sound"],
                               "sound": {"length_unit": "mm", "modulus_unit": "GPa",
                                         "density_unit": 1000.0, "loss": [0.01, 0.1]},
                               "materials": {0: {"young": 10.0, "poisson": 0.3, "expansion": 1e-5,
                                                 "conductivity": 1.0, "density": 1.0},
                                             1: {"young": 40.0, "poisson": 0.2,
                                                 "expansion": 4e-5, "conductivity": 5.0,
                                                 "density": 3.0}}},
            "outputs": {"directory": str(tmp_path / "out"), "name": "laminate"}}  # fmt: skip
    run(load_config(data, base_dir=tmp_path))
    with open(tmp_path / "out" / "results.csv", newline="") as stream:
        row = {k: float(v) for k, v in next(csv.DictReader(stream)).items() if v}
    v = {k.removeprefix("plate_stiffness.periodic."): x for k, x in row.items()
         if k.startswith("plate_stiffness.periodic.")}  # fmt: skip
    for m in "ABD":
        scale = abs(v[f"{m}11"])
        assert v[f"{m}22"] == pytest.approx(v[f"{m}11"], rel=1e-9)
        assert v[f"{m}66"] == pytest.approx((v[f"{m}11"] - v[f"{m}12"]) / 2, rel=1e-9)
        assert abs(v[f"{m}16"]) < 1e-9 * scale
    assert v["kappa2"] == pytest.approx(v["kappa1"], rel=1e-9) and abs(v["kappa1"]) > 1e-7
    assert v["thickness"] == pytest.approx(1.6)
    c = {k.removeprefix("plate_conductance.periodic."): x for k, x in row.items()
         if k.startswith("plate_conductance.periodic.")}  # fmt: skip
    assert c["K11"] == pytest.approx(0.6 * 5.0 + 1.0 * 1.0, rel=1e-9)  # (two layers of 0.3)
    assert c["R"] == pytest.approx(0.6 / 5.0 + 1.0 / 1.0, rel=1e-9)
    assert abs(c["K12"]) < 1e-9 * c["K11"]
    s = {k.removeprefix("plate_shear.periodic."): x for k, x in row.items()
         if k.startswith("plate_shear.periodic.")}  # fmt: skip
    assert s["F22"] == pytest.approx(s["F11"], rel=1e-3) and abs(s["F12"]) < 1e-3 * s["F11"]
    assert 0.0 < s["warping"] < 0.1 and s["G13"] == pytest.approx(s["F11"] / (5 / 6 * 1.6))
    assert "plate_stiffness.periodic.warping" not in row
    b = {k.removeprefix("plate_bowing.periodic."): x for k, x in row.items()
         if k.startswith("plate_bowing.periodic.")}  # fmt: skip
    assert b["kappa2"] == pytest.approx(b["kappa1"], rel=1e-9) and abs(b["kappa6"]) < 1e-12
    assert b["G"] == pytest.approx(1.0 / c["R"], rel=1e-9) and b["kappa1"] != 0.0
    a = {k.removeprefix("plate_sound.periodic."): x for k, x in row.items()
         if k.startswith("plate_sound.periodic.")}  # fmt: skip
    assert a["mass"] == pytest.approx(3.0 * 0.6 + 1.0 * 1.0, rel=1e-9)  # (kg/m^2: g/cm^3 mm)
    assert a["critical2"] == pytest.approx(a["critical1"], rel=1e-6) and 10.0 < a["Rw"] < 60.0
    assert a["TL100"] < a["TL400"]  # (the mass law)
    del data["homogenization"]["sound"]
    data["homogenization"]["materials"][1].pop("density")
    with pytest.raises(ConfigError, match="density"):
        load_config(data, base_dir=tmp_path)


def test_the_sound_of_a_slab_in_the_unit_of_its_domain(tmp_path):
    """A slab 4 mm thick of 2700 kg/m^3 weighs 10.8 kg/m^2 and lets through the same sound
    whether its domain is in mm, in um or in m; a ``length_unit`` given wins, and a domain
    whose unit is no length is in mm."""
    from morphogen.pipeline import read_rows, run

    solid = {"young": 70.0, "poisson": 0.3, "density": 2700.0}

    def config(unit, edge, **sound):
        return load_config({
            "model": {"type": "long_fibers", "radius": 0.1 * edge, "volume_fraction": 0.05},
            "domain": {"size": edge, "unit": unit}, "seed": 1,
            "mesh": {"size": 0.5 * edge, "order": 1, "plate": [{"thickness": edge}]},
            "homogenization": {"method": "fe", "properties": ["plate_sound"], "sound": sound,
                               "materials": {0: solid, 1: solid}},
            "outputs": {"directory": str(tmp_path / unit)}})  # fmt: skip

    losses = []
    for unit, edge in (("mm", 4.0), ("um", 4000.0), ("m", 0.004)):
        row = read_rows(run(config(unit, edge)) / "results.csv")[0]
        assert row["plate_sound.periodic.mass"] == pytest.approx(2700.0 * 0.004, rel=1e-9), unit
        losses.append([row[f"plate_sound.periodic.{k}"] for k in ("Rw", "TL100", "TL3150")])
        assert losses[-1] == pytest.approx(losses[0], rel=1e-3), unit  # (other triangles)
    for unit, given, metres in (("cm", {}, 1e-2), ("px", {}, 1e-3), ("", {}, 1e-3),
                                ("um", {"length_unit": "mm"}, 1e-3)):  # fmt: skip
        assert config(unit, 4.0, **given).homogenization.sound["unit"] == metres, unit


def test_a_run_of_a_sieve(tmp_path):
    """A plate 0.05 thick with a random round hole through it (the section of a long fibre
    of 0.15, 7 %) run as configured (``mesh.plate``): its row has the permeance of
    ``plate_permeance`` and the inertance of ``plate_inertance`` on the cell of the same
    plane, its resistance the reciprocal, its open area the fraction of the hole, and an RVE
    study may name their entries."""
    import morphogen as mg
    from morphogen.pipeline import run
    from morphogen.seeding import derive_seed

    model = {"type": "long_fibers", "radius": 0.15, "volume_fraction": 0.07, "min_gap": 0.1}
    data = {"model": model, "domain": {"size": [1.0, 1.0, 1.0], "periodic": True}, "seed": 2,
            "mesh": {"size": 0.3, "order": 2, "plate": [{"thickness": 0.05}]},
            "homogenization": {"method": "fe", "boundary_conditions": ["periodic"],
                               "materials": {0: {"young": 1.0, "poisson": 0.3}, 1: "void"},
                               "properties": ["plate_permeance", "plate_inertance"],
                               "tolerance": 1e-6},
            "outputs": {"directory": str(tmp_path / "out"), "name": "sieve"}}  # fmt: skip
    run(load_config(data, base_dir=tmp_path))
    with open(tmp_path / "out" / "results.csv", newline="") as stream:
        row = {k: float(v) for k, v in next(csv.DictReader(stream)).items() if v}
    v = {k.removeprefix("plate_permeance.periodic."): x for k, x in row.items()
         if k.startswith("plate_permeance.periodic.")}  # fmt: skip
    config = load_config(data, base_dir=tmp_path)  # its realization, meshed as the run does
    micro = config.model.generate(config.domain, derive_seed(config.seed, 0))
    plane = mg.mesh.plane_mesh(micro, **config.mesh.plane_kwargs(set()))
    direct = plate_permeance(plate_cell(plane, [0.0, 0.05]), HOLES)
    assert v["permeance"] == pytest.approx(direct["permeance"], rel=1e-6)
    assert v["resistance"] == pytest.approx(1.0 / v["permeance"], rel=1e-9)
    assert v["open_area"] == pytest.approx(plane.phase_fractions()[1], rel=1e-9)
    assert v["thickness"] == pytest.approx(0.05, rel=1e-12)
    w = {k.removeprefix("plate_inertance.periodic."): x for k, x in row.items()
         if k.startswith("plate_inertance.periodic.")}  # fmt: skip
    ideal = plate_inertance(plate_cell(plane, [0.0, 0.05]), HOLES, tol=1e-6)
    assert w["length"] == pytest.approx(ideal["length"], rel=1e-6)
    assert w["tortuosity"] > 1.0 and w["end_correction"] > 0.0
    study = {**data, "domain": {"periodic": True},
             "rve": {"sizes": [1], "realizations": [2],
                     "properties": ["plate_permeance.permeance"]}}  # fmt: skip
    assert load_config(study, base_dir=tmp_path).rve.properties == ["plate_permeance.permeance"]


def _stripes(axis: int) -> TriMesh:
    """A square of the plane cut by stripes 0.25 wide, every other one of phase 1, running
    across ``axis`` (axis 0: stripes along y)."""
    from morphogen.mesh.triangles import rectangle_mesh

    base = rectangle_mesh(shape=(8, 8))
    centres = base.nodes[base.elements].mean(axis=1)
    phase = ((centres[:, axis] % 0.5) < 0.25).astype(int)
    return TriMesh(base.nodes, base.elements, phase, base.lower, base.upper,
                   periodic=True).quadratic()  # fmt: skip


def test_patterned_hygromorph_bilayers():
    """Printed hygromorphs: a passive layer of 0.1 under a layer of stripes 0.25 wide, one of
    two swelling by 0.01 per unit content and five times softer (a hydrogel in a stiff
    polymer): the plate curves 3.4 times more across the stripes, along which they act in
    series, than along them, where the stiff stripes hold the soft ones; the pattern turned
    by 90 degrees swaps the curvatures. Of one stiffness, the stripes curve it as their mean
    swelling, alike in all directions (Levin). The unit solutions shared with the thermal
    resultants, given when a material expands; none of swelling when none swells."""
    soft = {0: Material(young=1.0, poisson=0.3), 1: Material(young=0.2, poisson=0.3, swelling=0.01)}
    bends = []
    for axis in (0, 1):
        cell = plate_cell(_stripes(axis), [0.0, 0.1, 0.2], phases=[0, None])
        out = plate_stiffness(cell, soft)
        assert "thermal_curvatures" not in out
        bends.append(out["swelling_curvatures"])
    across, along = bends[0][0], bends[0][1]
    assert across > 3.0 * along > 0.0
    assert bends[1][1] == pytest.approx(across, rel=2e-3)
    assert bends[1][0] == pytest.approx(along, rel=1e-6)
    alike = {0: soft[0], 1: Material(young=1.0, poisson=0.3, swelling=0.01)}
    cell = plate_cell(_stripes(0), [0.0, 0.1, 0.2], phases=[0, None])
    striped = plate_stiffness(cell, alike)["swelling_curvatures"]
    whole = plate_cell(_stripes(0), [0.0, 0.1, 0.2], phases=[0, 1])
    uniform = plate_stiffness(whole, alike)["swelling_curvatures"]
    assert striped[:2] == pytest.approx(0.5 * uniform[:2], rel=1e-9)
    both = {
        0: Material(young=1.0, poisson=0.3, expansion=1e-5),
        1: Material(young=0.2, poisson=0.3, expansion=1e-5, swelling=0.01),
    }
    out = plate_stiffness(cell, both)
    assert out["thermal_curvatures"] == pytest.approx([0.0, 0.0, 0.0], abs=1e-12)  # (alike)
    assert out["swelling_curvatures"] == pytest.approx(bends[0], rel=1e-9)
    entries = plate_entries(out)
    assert entries["swelling_kappa1"] == pytest.approx(bends[0][0], rel=1e-9)
    assert "swelling_resultants" not in plate_stiffness(cell, {0: soft[0], 1: both[0]})


@pytest.mark.slow
def test_the_template_of_a_printed_hygromorph(tmp_path):
    """The template ``hygromorph_bilayer`` run as written, its outputs aside: a passive layer
    of PLA under a layer of stripes along y, every other one of a softer polymer that swells.
    Per unit content of moisture the free plate curls across its stripes (kappa1), 3.7 times
    more than along them, without twisting; it stretches more across them too (the soft
    stripes in series)."""
    from importlib import resources

    import yaml

    from morphogen.pipeline import run

    text = (resources.files("morphogen") / "templates" / "hygromorph_bilayer.yaml").read_text()
    data = yaml.safe_load(text)
    data["outputs"] = {"directory": str(tmp_path / "out"), "name": "hygromorph"}
    run(load_config(data, base_dir=tmp_path))
    with open(tmp_path / "out" / "results.csv", newline="") as stream:
        row = {k: float(v) for k, v in next(csv.DictReader(stream)).items() if v}
    v = {k.removeprefix("plate_stiffness.periodic."): x for k, x in row.items()
         if k.startswith("plate_stiffness.periodic.")}  # fmt: skip
    across, along = v["swelling_kappa1"], v["swelling_kappa2"]
    assert 3.4 < across / along < 4.0 and along > 0.0
    assert abs(v["swelling_kappa6"]) < 1e-4 * across
    assert v["swelling_beta1"] > 3.0 * v["swelling_beta2"] > 0.0
    assert v["thickness"] == pytest.approx(0.4) and "alpha1" not in v


@pytest.mark.slow
def test_the_template_of_a_micro_perforated_panel(tmp_path):
    """The template ``perforated_panel`` run as written, its outputs aside: holes of 0.4 mm
    through a steel sheet 0.4 mm thick, 1 % open. Its membrane stiffness that of the sheet
    softened by its holes by a few percent; the permeance of its holes within 3 % of
    Sampson's hole and its tube in series, their inertance with ends of 0.6 to 0.8 radius
    each; their parameters, read from its row, make the panel over 50 mm of air absorb
    most at its resonance, near the frequency of Maa's model (within 10 %)."""
    from importlib import resources

    import yaml

    from morphogen.homogenization.acoustics import maa_panel, perforated_panel
    from morphogen.homogenization.plates import panel_parameters
    from morphogen.pipeline import run

    text = (resources.files("morphogen") / "templates" / "perforated_panel.yaml").read_text()
    data = yaml.safe_load(text)
    data["outputs"] = {"directory": str(tmp_path / "out"), "name": "panel"}
    run(load_config(data, base_dir=tmp_path))
    with open(tmp_path / "out" / "results.csv", newline="") as stream:
        row = {k: float(v) for k, v in next(csv.DictReader(stream)).items() if v}

    def part(prop):
        return {k.removeprefix(f"{prop}.periodic."): x for k, x in row.items()
                if k.startswith(f"{prop}.periodic.")}  # fmt: skip

    stiffness, flow, ideal = (part(p) for p in ("plate_stiffness", "plate_permeance",
                                                "plate_inertance"))  # fmt: skip
    sheet = 200.0 * 0.4 / (1 - 0.3**2)
    assert 0.94 < stiffness["A11"] / sheet < 0.995
    r, t, area = 0.2, 0.4, 3.5449**2
    assert flow["permeance"] == pytest.approx(_dagan(r, t) / area, rel=0.03)
    assert 0.6 < ideal["end_correction"] / r < 0.8
    assert flow["open_area"] == pytest.approx(0.01, rel=1e-3)
    hz = np.arange(300.0, 1500.0, 5.0)
    panel = perforated_panel(hz, cavity=0.05, **panel_parameters(flow, ideal, unit=1e-3))
    maa = maa_panel(hz, thickness=0.4e-3, diameter=0.4e-3, porosity=0.01, cavity=0.05)
    assert 0.85 < panel["absorption"].max() < 0.99
    assert hz[np.argmax(panel["absorption"])] == pytest.approx(hz[np.argmax(maa["absorption"])],
                                                               rel=0.1)  # fmt: skip


def test_a_thin_plate_with_holes_is_in_plane_stress():
    """A plate 0.05 thick with round holes through it (the sections of long fibres, 21 %,
    in a periodic square of 2): its membrane stiffness A / h that of plane stress in its
    plane within 3e-5, by the solver of the plane on the same triangles — plane stress of
    (E, nu) being plane strain of (E (1 + 2 nu) / (1 + nu)^2, nu / (1 + nu)), the same law
    of the plane. Its bending stiffness is not that of its membrane scaled by h^2 / 12: the
    free edges of the holes bend otherwise (1.19 times stiffer here)."""
    import morphogen as mg
    from morphogen.models.base import model_from_config

    model = model_from_config({"type": "long_fibers", "radius": 0.3, "volume_fraction": 0.2,
                               "min_gap": 0.1})  # fmt: skip
    micro = model.generate(mg.Domain(size=(2.0, 2.0, 2.0), periodic=True), seed=2)
    plane = mg.mesh.plane_mesh(micro, size=0.08, order=2)
    e, nu, h = 1.0, 0.3, 0.05
    strain = Material(young=e * (1 + 2 * nu) / (1 + nu) ** 2, poisson=nu / (1 + nu))
    out = homogenize(plane, {0: strain, 1: Material(void=True)}, properties=["stiffness"],
                     plane="strain")  # fmt: skip
    p = [0, 1, 5]
    stress = out["stiffness.periodic"]["tensor"][np.ix_(p, p)]
    plate = plate_stiffness(plate_cell(plane, [0.0, h]),
                            {0: Material(young=e, poisson=nu), 1: Material(void=True)})  # fmt: skip
    assert plate["A"] / h == pytest.approx(stress, abs=3e-5 * np.abs(stress).max())
    assert 1.1 < plate["D"][0, 0] * 12 / h**2 / plate["A"][0, 0] < 1.3


@pytest.mark.slow
def test_the_bending_of_a_plate_with_holes_is_the_stretching_of_its_dual():
    """The duality of the plane: moments in equilibrium are turned compatible strains and
    curvatures turned stresses in equilibrium, so that a thin plate with holes bends as the
    plane stretches with rigid inclusions in their place, of the modulus 1 / D_p and
    Poisson's ratio -nu (the plate law M = D_p ((1 - nu) K + nu tr K I) turned):
    D = Q^-1 S' Q', S' the compliance of the dual plane by the solver of the plane, the holes
    of 0.3 in a periodic square of 2 (21 %). The plate approaches it at the first order of
    its thickness, the boundary layers of the free edges of the holes: within 7.3e-3 and
    3.6e-3 at h = 0.05 and 0.025."""
    import morphogen as mg
    from morphogen.models.base import model_from_config

    model = model_from_config({"type": "long_fibers", "radius": 0.3, "volume_fraction": 0.2,
                               "min_gap": 0.1})  # fmt: skip
    micro = model.generate(mg.Domain(size=(2.0, 2.0, 2.0), periodic=True), seed=2)
    plane = mg.mesh.plane_mesh(micro, size=0.04, order=2)
    e, nu = 1.0, 0.3
    turned = Material(young=(1 - 2 * nu) / (1 - nu) ** 2, poisson=-nu / (1 - nu))  # (-nu)
    out = homogenize(plane, {0: turned, 1: Material(young=1e6, poisson=0.3)},
                     properties=["stiffness"], plane="strain")  # fmt: skip
    p = [0, 1, 5]
    compliance = np.linalg.inv(out["stiffness.periodic"]["tensor"][np.ix_(p, p)])
    q = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -0.5]])  # (Q^-1 and Q')
    gaps, holes = [], {0: Material(young=e, poisson=nu), 1: Material(void=True)}
    for h in (0.05, 0.025):
        dual = q @ (e * h**3 / (12 * (1 - nu**2)) * compliance) @ q
        plate = plate_stiffness(plate_cell(plane, [0.0, h]), holes)
        gaps.append(np.abs(plate["D"] - dual).max() / np.abs(dual).max())
    assert gaps[0] < 1e-2 and gaps[1] < 5e-3 and 0.4 < gaps[1] / gaps[0] < 0.6


@pytest.mark.parametrize("order", [1, 2])
def test_the_conductance_of_layers_and_stripes(order):
    """The conductance of plates of layers, exact on both elements: along z (layers of 0.2
    and 0.4, conductivities 1 and 5), the sheet conductance sum k_i h_i and the resistance
    sum h_i / k_i; across the plane (stripes along y through a plate of 0.3), the series of
    the stripes along x, their parallel along y and across."""
    from morphogen.homogenization.plates import CONDUCTANCE_ENTRIES, conductance_entries

    mats = {0: Material(young=1.0, poisson=0.3, conductivity=1.0),
            1: Material(young=1.0, poisson=0.3, conductivity=5.0)}  # fmt: skip
    mesh = box_mesh((3, 3, 6), upper=(1.0, 1.0, 0.6), order=order,
                    phase=lambda c: (c[:, 2] > 0.2).astype(int))  # fmt: skip
    out = plate_conductance(mesh, mats)
    assert out["sheet"] == pytest.approx(np.eye(2) * (0.2 + 5.0 * 0.4), abs=1e-12)
    assert out["resistance"] == pytest.approx(0.2 / 1.0 + 0.4 / 5.0, rel=1e-12)
    assert out["conductivity_across"] == pytest.approx(0.6 / 0.28, rel=1e-12)
    assert tuple(conductance_entries(out)) == CONDUCTANCE_ENTRIES
    striped = plate_cell(_stripes(0) if order == 2 else _stripes(0).linear(), [0.0, 0.3])
    out = plate_conductance(striped, mats)
    assert out["sheet"][0, 0] == pytest.approx(0.3 / (0.5 / 1.0 + 0.5 / 5.0), rel=1e-12)
    assert out["sheet"][1, 1] == pytest.approx(0.3 * 3.0, rel=1e-12)
    assert out["across"] == pytest.approx(3.0 / 0.3, rel=1e-12)


def test_thermal_vias():
    """Copper rods through an insulating board (the sections of long fibres, 21 %, of 400
    against 0.3): across, the parallel of their fractions to round-off (the rods invariant
    across the plate, its faces isothermal); along it, the conductivity of the section by the
    solver of the plane within 1e-4 (the prisms over its curved triangles cut into
    tetrahedra); ``plate_conductance`` in ``homogenize``."""
    import morphogen as mg
    from morphogen.models.base import model_from_config

    model = model_from_config({"type": "long_fibers", "radius": 0.3, "volume_fraction": 0.2,
                               "min_gap": 0.1})  # fmt: skip
    micro = model.generate(mg.Domain(size=(2.0, 2.0, 2.0), periodic=True), seed=2)
    plane = mg.mesh.plane_mesh(micro, size=0.1, order=2)
    f = plane.phase_fractions()
    vias = {0: Material(young=1.0, poisson=0.3, conductivity=0.3),
            1: Material(young=1.0, poisson=0.3, conductivity=400.0)}  # fmt: skip
    cell = plate_cell(plane, [0.0, 0.2])
    out = homogenize(cell, vias, properties=["plate_conductance"])["plate_conductance.periodic"]
    assert out["conductivity_across"] == pytest.approx(f[0] * 0.3 + f[1] * 400.0, rel=1e-10)
    section = homogenize(plane, vias, properties=["conductivity_tensor"])
    k = section["conductivity_tensor.periodic"]["tensor"][:2, :2]
    assert out["in_plane"] == pytest.approx(k, rel=1e-4)


def _sieve(size: float) -> TriMesh:
    """The plane of a sieve: a round hole of radius 0.15 (phase 1) in a periodic unit
    square (7 % open), its circle meshed exactly."""
    import morphogen as mg
    from morphogen.mesh.triangles import disc_mesh
    from morphogen.models.union import PrimitiveUnion
    from morphogen.primitives import Segments

    box = mg.Domain(size=(1.0, 1.0, 1.0), periodic=True)
    rod = PrimitiveUnion(box, segments=Segments(np.array([[0.5, 0.5, -0.2]]),
                                                np.array([[0.5, 0.5, 1.2]]),
                                                np.array([0.15])))  # fmt: skip
    return disc_mesh(rod, size=size, order=2)


def _sieve_banded(size: float, band: float) -> TriMesh:
    """The plane of the sieve of :func:`_sieve`, the edge of its hole refined by bands
    ``band`` wide on both sides of it (circles of the same phases)."""
    import morphogen as mg
    from morphogen.mesh.triangles import disc_mesh
    from morphogen.models.union import PrimitiveUnion
    from morphogen.primitives import Segments

    box = mg.Domain(size=(1.0, 1.0, 1.0), periodic=True)
    rod = PrimitiveUnion(box, segments=Segments(np.array([[0.5, 0.5, -0.2]]),
                                                np.array([[0.5, 0.5, 1.2]]),
                                                np.array([0.15])))  # fmt: skip
    discs = (np.array([[0.5, 0.5]]), np.array([[0.15 - band, 0.15, 0.15 + band]]), [1, 1, 0, 0])
    return disc_mesh(rod, discs=discs, size=size, order=2)


def _dagan(r: float, t: float) -> float:
    """The flux of a hole of radius r through a plate t thick for a unit drop of pressure
    (viscosity 1): Sampson's hole and the Poiseuille flow of its tube in series."""
    return 1.0 / (3.0 / r**3 + 8.0 * t / (np.pi * r**4))


HOLES = {0: Material(young=1.0, poisson=0.3), 1: Material(void=True)}


def test_the_permeance_of_a_sieve():
    """A round hole of 0.15 through a plate 0.02 thick, in a periodic square of 1: the
    permeance, the flux through a unit area for a unit drop of pressure across the plate,
    that of Sampson's hole and of its short tube in series (Dagan, Weinbaum and Pfeffer)
    within 2 % (0.9 % above it; the exact flow through one hole, by an axisymmetric
    computation, is 0.5 % above it, the holes of the array drawing a little more), on the
    stack of the plate between layers of fluid half the cell thick, its layers of elements
    graded toward the faces of the plate from the size at the edge of the hole; the plane
    recovered from the cell of the plate, its layers merged."""
    plane = _sieve(0.15)
    cell = plate_cell(plane, [0.0, 0.01, 0.02])
    out = plate_permeance(cell, HOLES)
    assert out["permeance"] == pytest.approx(_dagan(0.15, 0.02), rel=0.02)
    assert out["resistance"] == pytest.approx(1.0 / out["permeance"], rel=1e-12)
    assert out["open_area"] == pytest.approx(np.pi * 0.15**2, rel=1e-4)
    assert out["thickness"] == pytest.approx(0.02, rel=1e-12)
    assert out["fluid"] == 0.5 and out["period"] == pytest.approx(1.02, rel=1e-12)
    assert out["permeance"] == pytest.approx(out["k33"] / out["period"], rel=1e-12)
    assert out["layers"]["plate"] == 2 and out["layers"]["fluid"] >= 4
    with pytest.raises(ValueError, match="no holes"):
        plate_permeance(cell, {0: HOLES[0], 1: HOLES[0]})
    with pytest.raises(TypeError, match="plate_cell"):
        plate_permeance(box_mesh((2, 2, 2), upper=(1.0, 1.0, 0.1)), HOLES)
    with pytest.raises(ValueError, match=r"layer 1 of the solid phases \[0\] stops"):
        plate_permeance(plate_cell(plane, [0.0, 0.02, 0.03], [None, 0]), HOLES)
    with pytest.raises(ValueError, match="ratio"):
        plate_permeance(cell, HOLES, ratio=0.5)


def _grating(fraction: float, first: float, ratio: float = 1.3) -> TriMesh:
    """A grating of slits (phase 1) of the open ``fraction`` of a period of 1 along x,
    a strip 0.1 wide along y, its triangles graded toward the edges of the slit from
    ``first``."""

    def ladder(length):
        out = []
        while sum(out) < length - 1e-12:
            out.append(first * ratio ** len(out))
        return np.asarray(out) * length / sum(out)

    a, b = 0.5 - fraction / 2, 0.5 + fraction / 2
    wall, half = ladder(a)[::-1], ladder(fraction / 2)
    xs = np.concatenate([[0.0], np.cumsum(np.concatenate([wall, half, half[::-1], wall[::-1]]))])
    xs[-1] = 1.0
    ys = np.linspace(0.0, 0.1, 3)
    nodes = np.array([(x, y) for x in xs for y in ys])
    idx = np.arange(len(nodes)).reshape(len(xs), len(ys))
    tri = np.array([t for i in range(len(xs) - 1) for j in range(len(ys) - 1)
                    for t in ((idx[i, j], idx[i + 1, j], idx[i + 1, j + 1]),
                              (idx[i, j], idx[i + 1, j + 1], idx[i, j + 1]))])  # fmt: skip
    middle = nodes[tri].mean(axis=1)[:, 0]
    phase = ((middle > a) & (middle < b)).astype(int)
    return TriMesh(nodes, tri, phase, np.zeros(2), np.array([1.0, 0.1]),
                   periodic=True).quadratic()  # fmt: skip


def test_the_inertance_of_a_grating_of_slits():
    """The potential flow through a grating of slits a quarter of the period wide in a thin
    plate, its walls insulating: the length of the column of fluid at the mean velocity of
    the same kinetic energy that of the conformal map, ``(2 L / pi) ln(1 / sin(pi phi /
    2))`` (the excess of the potential across a grating of strips), within 5e-4 —
    extrapolated from plates 0.01, 0.005 and 0.0025 thick as ``l0 + t / phi + a t ln t + b
    t`` (the corners of the edges of the slits); its tortuosity and end corrections."""
    plane = _grating(0.25, 0.0025)
    thick = np.array([0.01, 0.005, 0.0025])
    lengths = []
    for t in thick:
        out = plate_inertance(plate_cell(plane, [0.0, t]), HOLES, fluid=1.0, step=t / 4)
        lengths.append(out["length"])
        assert out["tortuosity"] == pytest.approx(0.25 * out["length"] / t, rel=1e-12)
        assert out["end_correction"] == pytest.approx((0.25 * out["length"] - t) / 2, rel=1e-12)
        assert out["conductivity"] == pytest.approx(1.0 / out["length"], rel=1e-12)
    basis = np.column_stack([np.ones(3), thick * np.log(thick), thick])
    l0 = np.linalg.solve(basis, np.asarray(lengths) - thick / 0.25)[0]
    assert l0 == pytest.approx(2 / np.pi * np.log(1 / np.sin(np.pi * 0.125)), rel=5e-4)
    with pytest.raises(ValueError, match="no holes"):
        plate_inertance(plate_cell(plane, [0.0, 0.01]), {0: HOLES[0], 1: HOLES[0]})


@pytest.mark.slow
def test_the_inertance_of_round_holes():
    """Round holes of 0.15 in a square array of 1, their edges refined by bands of 0.01:
    through a thin plate (extrapolated from 0.02 to 0.0025 thick), the length of their
    potential flow that of Rayleigh's conductivity 2 r of a hole less the interaction of the
    array, ``L^2 / (2 r) + S L / pi`` (``S = 4 zeta(1/2) beta(1/2) = -3.9003``, the sum of
    ``1 / r`` over the square lattice: 37 % below Rayleigh's alone), within 1 % (0.6 %
    above, the next order of ``r / L``); through a plate 1 thick, the end correction of
    each end of a long hole that of a flanged pipe, 0.8216 r (Norris and Sheng), less the
    lattice, ``S phi L / (2 pi)``, within 1 % (0.6 %)."""
    plane = _sieve_banded(0.1, 0.01)
    thick = np.array([0.01, 0.005, 0.0025])
    lengths = [plate_inertance(plate_cell(plane, [0.0, t]), HOLES)["length"] for t in thick]
    phi = np.pi * 0.15**2
    basis = np.column_stack([np.ones(3), thick * np.log(thick), thick])
    l0 = np.linalg.solve(basis, np.asarray(lengths) - thick / phi)[0]
    lattice = 4 * -1.4603545088095868 * 0.6676914571896092
    assert l0 == pytest.approx(1 / (2 * 0.15) + lattice / np.pi, rel=0.01)
    long = plate_inertance(plate_cell(plane, [0.0, 1.0]), HOLES)
    flanged = 0.8216 * 0.15 + lattice * phi / (2 * np.pi)
    assert long["end_correction"] == pytest.approx(flanged, rel=0.01)


def test_layers_that_map_the_phases_of_the_plane():
    """The phases of a layer of a cell mapped from those of the plane: the identity map is
    the plane, a map of every phase to one is that phase, the phases of the triangles given
    as an array likewise (the stiffness of a sieve to round-off each time); the holes
    filled with the solid in a layer stop the flow; a map recorded with the cell."""
    plane = _sieve(0.15)
    stiff = {0: HOLES[0], 1: HOLES[1]}
    base = plate_stiffness(plate_cell(plane, [0.0, 0.1, 0.2]), stiff)["D"]
    same = plate_stiffness(plate_cell(plane, [0.0, 0.1, 0.2], [None, {1: 1}]), stiff)["D"]
    assert same == pytest.approx(base, rel=1e-12)
    one = plate_stiffness(plate_cell(plane, [0.0, 0.1, 0.2], [None, 0]), stiff)["D"]
    mapped = plate_stiffness(plate_cell(plane, [0.0, 0.1, 0.2], [None, {1: 0}]), stiff)["D"]
    solid = np.zeros(plane.n_elements, dtype=int)  # the phases of the triangles, all 0
    given = plate_stiffness(plate_cell(plane, [0.0, 0.1, 0.2], [None, solid]), stiff)["D"]
    assert mapped == pytest.approx(one, rel=1e-12) and given == pytest.approx(one, rel=1e-12)
    cell = plate_cell(plane, [0.0, 0.1, 0.2], [None, {1: 0}])
    assert cell.metadata["plate_cell"]["phases"] == [None, {"map": [[1, 0]]}]
    with pytest.raises(ValueError, match="layer 1 of the solid phases"):
        plate_permeance(cell, HOLES)
    with pytest.raises(ValueError, match="one per triangle"):
        plate_cell(plane, [0.0, 0.1], [np.zeros(3, dtype=int)])


@pytest.mark.slow
def test_staggered_screens():
    """Two screens whose holes are staggered (the hole of one at the corner of the cell of
    the other: the phases of the triangles of each layer given), 0.02 thick: a gap of 1
    apart, wider than the holes are apart, they are in series, each of its own resistance,
    as aligned ones (within 1 %: the disturbances of the holes decay across the gap as
    exp(-2 pi g), out of phase for staggered holes, +3 % against -4 % for aligned ones half
    as far); 0.02 apart, the fluid must run along the gap from the holes of one to those of
    the other: 240 times the resistance of one screen, 200 times that of aligned ones."""
    import morphogen as mg
    from morphogen.mesh.triangles import disc_mesh
    from morphogen.models.union import PrimitiveUnion
    from morphogen.primitives import Segments

    box = mg.Domain(size=(1.0, 1.0, 1.0), periodic=True)
    ends = np.array([[0.5, 0.5], [0.0, 0.0]])
    rods = PrimitiveUnion(box, segments=Segments(np.column_stack([ends, np.full(2, -0.2)]),
                                                 np.column_stack([ends, np.full(2, 1.2)]),
                                                 np.full(2, 0.15)))  # fmt: skip
    plane = disc_mesh(rods, size=0.1, order=2)  # two holes: the middle, the corner
    middle = np.hypot(*(plane.nodes[plane.elements[:, :3]].mean(axis=1) - 0.5).T) < 0.25
    first = np.where(middle, plane.phase, 0)  # the hole of the middle alone
    second = np.where(middle, 0, plane.phase)  # that of the corner alone
    holes = {0: HOLES[0], 1: HOLES[1]}
    one = plate_permeance(plate_cell(plane, [0.0, 0.02], [first]), holes)["resistance"]
    resistance = {}
    for gap in (1.0, 0.02):
        heights = [0.0, 0.02, 0.02 + gap, 0.04 + gap]
        for name, other in (("staggered", second), ("aligned", first)):
            out = plate_permeance(plate_cell(plane, heights, [first, 1, other]), holes)
            resistance[name, gap] = out["resistance"] / one
    assert resistance["staggered", 1.0] == pytest.approx(2.0, rel=0.01)
    assert resistance["aligned", 1.0] == pytest.approx(2.0, rel=0.01)
    assert resistance["staggered", 0.02] > 100.0 * resistance["aligned", 0.02]
    assert 1.0 < resistance["aligned", 0.02] < 1.5  # (the holes facing each other)


def test_the_flow_along_a_core_between_its_skins():
    """The flow along the plane through the core of a sandwich, between its skins: the
    cell of the plate is a periodic mesh of its box, whose permeability gives it; an empty
    core 0.2 high between skins of 0.05 is the channel of Poiseuille, ``k11 = h^3 / (12
    H)`` per unit volume of the cell, to round-off, and nothing crosses the skins."""
    from morphogen.homogenization.mesh_flow import mesh_permeability
    from morphogen.mesh.triangles import rectangle_mesh

    plane = rectangle_mesh(shape=(4, 4), phase=1, order=2)  # the fluid of the core
    cell = plate_cell(plane, [0.0, 0.05, 0.15, 0.25, 0.3], [0, None, None, 0])
    flow = mesh_permeability(cell, HOLES)
    assert flow["k11"] == pytest.approx(0.2**3 / (12 * 0.3), rel=1e-10)
    assert flow["k22"] == pytest.approx(flow["k11"], rel=1e-10) and abs(flow["k33"]) < 1e-15


def test_the_plane_under_the_cell_of_a_plate():
    """The plane recovered from the cell of a plate stacked over it: its nodes, triangles,
    phases and curved edges those of the plane, under a skin of one phase too."""
    from morphogen.homogenization.plates import plate_plane

    plane = _sieve(0.15)
    for heights, phases in (([0.0, 0.1, 0.3], None), ([0.0, 0.05, 0.2], [0, None])):
        back = plate_plane(plate_cell(plane, heights, phases))
        assert back.order == 2 and back.curved
        assert back.n_elements == plane.n_elements
        assert back.phase_fractions() == pytest.approx(plane.phase_fractions(), rel=1e-12)
        mine, theirs = (np.lexsort(np.round(m.nodes, 12).T) for m in (back, plane))
        assert back.nodes[mine] == pytest.approx(plane.nodes[theirs], abs=1e-12)
    with pytest.raises(ValueError, match="plate_cell"):
        plate_plane(box_mesh((2, 2, 2)))


@pytest.mark.slow
def test_the_permeance_of_perforated_plates():
    """The hole a tube of 2/3, 2 and 6.7 radii (plates 0.1, 0.3 and 1 thick): the
    permeance within 3.5 % of Sampson and Poiseuille in series (2.9, 2.1 and 1.0 % above
    them; the exact flow through one hole 0.9, 0.6 and 0.2 % above them — the singular
    flow at the edges of the hole, on these triangles), decreasing with the thickness toward
    that of the tube; a fluid twice as viscous passes half as much. Two screens 0.02 thick
    a gap of 1 apart, wider than the holes are apart: in series, each its own resistance,
    within 1e-5; their holes facing each other with no gap: one plate 0.04 thick."""
    plane = _sieve(0.1)
    values = []
    for t in (0.1, 0.3, 1.0):
        out = plate_permeance(plate_cell(plane, [0.0, t]), HOLES)
        assert out["permeance"] == pytest.approx(_dagan(0.15, t), rel=0.035)
        values.append(out["permeance"])
    assert values[0] > values[1] > values[2]
    thick = plate_permeance(plate_cell(plane, [0.0, 0.3]), HOLES, viscosity=2.0)
    assert thick["permeance"] == pytest.approx(values[1] / 2.0, rel=1e-4)  # (MINRES to 1e-6)
    assert thick["resistance"] == pytest.approx(1.0 / values[1], rel=1e-4)
    one = plate_permeance(plate_cell(plane, [0.0, 0.02]), HOLES)["resistance"]
    two = plate_permeance(plate_cell(plane, [0.0, 0.02, 1.02, 1.04], [None, 1, None]), HOLES)
    assert two["resistance"] == pytest.approx(2.0 * one, rel=1e-4)
    assert two["thickness"] == pytest.approx(1.04, rel=1e-12)
    joined = plate_permeance(plate_cell(plane, [0.0, 0.02, 0.04]), HOLES)["resistance"]
    alone = plate_permeance(plate_cell(plane, [0.0, 0.04]), HOLES)["resistance"]
    assert joined == pytest.approx(alone, rel=1e-12)


def test_one_material_with_holes_expands_freely():
    """A plate of one material with holes (a box of tetrahedra less the elements of a
    column), its faces along z free: under a change of temperature it stretches by its
    expansion and does not curve, its stresses zero, whatever its stiffness."""
    hole = lambda c: (np.hypot(c[:, 0] - 0.5, c[:, 1] - 0.5) < 0.3).astype(int)  # noqa: E731
    mesh = box_mesh((6, 6, 3), upper=(1.0, 1.0, 0.4), order=2, phase=hole)
    out = plate_stiffness(mesh, {0: Material(young=5.0, poisson=0.3, expansion=2e-5),
                                 1: Material(void=True)})  # fmt: skip
    assert out["thermal_strains"] == pytest.approx([2e-5, 2e-5, 0.0], abs=1e-12)
    assert out["thermal_curvatures"] == pytest.approx([0.0, 0.0, 0.0], abs=1e-12)
    assert out["A"][0, 0] < 0.4 * _q(5.0, 0.3)[0, 0]  # (the holes soften it)


def test_the_faces_along_z_are_free():
    """The map of fluctuations periodic along x and y only: no node of the top face is tied
    to the bottom one (those of its edges at x = 1 or y = 1 to their images across x and y
    only), as they are under periodic conditions along the three axes; the axes are
    checked."""
    mesh = box_mesh((3, 3, 2), upper=(1.0, 1.0, 0.5))
    top = mesh.face_nodes(2, 1)
    for axes, tied in (((0, 1), False), ((0, 1, 2), True)):
        t, masters, counts = periodic_map(mesh, axes=axes)
        heights = mesh.nodes[masters[t[top].tocoo().col], 2]
        assert bool(np.any(heights < 0.25)) == tied and counts["free"] == 0
    with pytest.raises(ValueError, match="axes among"):
        periodic_map(mesh, axes=(0, 3))


def _plane() -> TriMesh:
    """A square honeycomb meshed exactly in its plane (cells of 1, walls of 0.2: phase 1,
    the lumens phase 0) in a periodic box of two cells by two."""
    from morphogen.domain import Domain
    from morphogen.mesh.triangles import plane_mesh
    from morphogen.models.base import model_from_config

    model = model_from_config({"type": "honeycomb", "cell_size": 1.0, "wall_thickness": 0.2,
                               "arrangement": "square"})  # fmt: skip
    return plane_mesh(model.generate(Domain(size=(2.0, 2.0, 1.0), periodic=True), seed=1),
                      size=0.25, order=2)  # fmt: skip


def test_cells_stacked_over_the_plane():
    """The cell of a plate over a mesh of its plane: its layers between the levels, those of
    one phase whole, the others with the phases of the plane; ten-node tetrahedra, their
    volumes those of the layers; the phases checked."""
    plane = _plane()
    fraction = plane.phase_fractions()[1]
    cell = plate_cell(plane, [0.0, 0.1, 0.5, 0.6], phases=[0, None, 0])
    assert cell.order == 2 and cell.periodic and cell.lower[2] == 0.0 and cell.upper[2] == 0.6
    assert cell.phase_fractions()[1] == pytest.approx(fraction * 0.4 / 0.6, rel=1e-9)
    assert cell.metadata["plate_cell"]["phases"] == [0, None, 0]
    assert np.abs(cell.volumes()).sum() == pytest.approx(4.0 * 0.6, rel=1e-12)
    with pytest.raises(ValueError, match="one per layer"):
        plate_cell(plane, [0.0, 0.1, 0.2], phases=[0])
    with pytest.raises(ValueError, match="increasing"):
        plate_cell(plane, [0.0, 0.0, 0.2])


def test_the_property_of_homogenize():
    """``plate_stiffness`` among the properties of ``homogenize``: the result of
    ``plate_stiffness``, under periodic conditions; the meshes of the plane and the other
    conditions refused; the entries named as those of laminates."""
    mesh = box_mesh((3, 3, 3), upper=(1.0, 1.0, 0.3), order=2,
                    phase=lambda c: (c[:, 2] > 0.1).astype(int))  # fmt: skip
    mats = {0: Material(young=10.0, poisson=0.3), 1: Material(young=20.0, poisson=0.3)}
    out = homogenize(mesh, mats, properties=["plate_stiffness", "stiffness"])
    assert out["plate_stiffness.periodic"]["tensor"] == pytest.approx(
        plate_stiffness(mesh, mats)["tensor"], rel=1e-9)  # fmt: skip
    assert "stiffness.periodic" in out
    entries = plate_entries(out["plate_stiffness.periodic"])
    assert entries["A11"] == pytest.approx(out["plate_stiffness.periodic"]["A"][0, 0])
    assert entries["B61"] == pytest.approx(out["plate_stiffness.periodic"]["B"][2, 0])
    assert {"A16", "D66", "membrane_E1", "bending_nu12", "thickness"} <= set(entries)
    with pytest.raises(ValueError, match="periodic conditions"):
        homogenize(mesh, mats, bcs=["kubc"], properties=["plate_stiffness"])
    with pytest.raises(ValueError, match="not by the finite elements of the plane"):
        homogenize(_plane(), {0: mats[0], 1: mats[1]}, properties=["plate_stiffness"])


def _template() -> dict:
    """The template ``sandwich_plate``: a sandwich panel over a honeycomb core."""
    from importlib import resources

    import yaml

    text = (resources.files("morphogen") / "templates" / "sandwich_plate.yaml").read_text()
    return yaml.safe_load(text)


def test_the_configurations_of_plates(tmp_path):
    """``mesh.plate``: the layers of the cell over the mesh of the plane, their levels from
    the lower face of the box, a layer that maps the phases of the plane (``map``);
    ``plate_stiffness`` by the finite elements of the tetrahedra of a cell, under periodic
    conditions."""
    cfg = load_config(_template(), base_dir=tmp_path)
    heights, phases = cfg.mesh.plate_layers(0.0)
    assert heights == pytest.approx([0.0, 0.05, 0.55, 1.05, 1.1]) and phases == [1, None, None, 1]
    assert cfg.mesh.order == 2 and cfg.homogenization.method == "fe"

    def refused(change, match):
        bad = _template()
        change(bad)
        with pytest.raises(ConfigError, match=match):
            load_config(bad, base_dir=tmp_path)

    refused(lambda d: d["mesh"].update(plane=False), "mesh.plate")
    refused(lambda d: d["mesh"].update(plate=[{"thickness": -1.0}]), "thickness")
    refused(lambda d: d["mesh"].update(plate=[{"thickness": 1.0, "phase": "skin"}]), "phase")
    refused(lambda d: d["mesh"].update(plate=[{"thickness": 1.0, "layers": 2}]), "layers")
    filled = _template()  # the cells of the core filled with its walls' phase, below
    filled["mesh"]["plate"].insert(1, {"thickness": 0.1, "map": {0: 1}})
    heights, phases = load_config(filled, base_dir=tmp_path).mesh.plate_layers(0.0)
    assert phases == [1, {0: 1}, None, None, 1] and heights[2] == pytest.approx(0.15)
    refused(lambda d: d["mesh"]["plate"][1].update(map={0: 1}, phase=1), "not both")
    refused(lambda d: d["mesh"]["plate"][1].update(map={0: -1}), "map")
    refused(lambda d: d["mesh"].pop("plate") and d["mesh"].update(plane=True), "tetrahedra")
    refused(lambda d: d["homogenization"].update(boundary_conditions=["kubc"]), "periodic")
    refused(lambda d: d["homogenization"].update(method="fft"), "finite elements")

    def permeance(d, *changes):
        d["homogenization"]["properties"] = ["plate_permeance"]
        for change in changes:
            change(d)

    refused(lambda d: permeance(d), "solid phase 1 stops the flow")  # (the skins)
    refused(lambda d: permeance(d, lambda e: e["mesh"].pop("plate"),
                                lambda e: e["mesh"].update(plane=False)), "mesh.plate")  # fmt: skip
    refused(lambda d: permeance(d, lambda e: e["homogenization"]["materials"].update(
        {0: {"young": 1.0, "poisson": 0.3}})), "void phases")  # fmt: skip


def test_an_rve_study_of_plates(tmp_path):
    """An ensemble study of a plate 0.1 thick with random round holes (the sections of long
    fibres), its windows of 2 and 3 across: the entries of its stiffness among the RVE
    properties (A11, its bending modulus), their statistics by the areas of the windows (the
    plate's thickness fixed: dimension 2, the edges their roots); an unknown entry and other
    conditions than the periodic ones refused."""
    import json

    from morphogen import pipeline

    data = {"model": {"type": "long_fibers", "radius": 0.3, "volume_fraction": 0.2,
                      "min_gap": 0.1},
            "domain": {"periodic": True}, "seed": 3,
            "mesh": {"size": 0.2, "plate": [{"thickness": 0.1}]},
            "homogenization": {"method": "fe", "boundary_conditions": ["periodic"],
                               "materials": {0: {"young": 1.0, "poisson": 0.3}, 1: "void"},
                               "properties": ["plate_stiffness"]},
            "rve": {"sizes": [2, 3], "realizations": [2, 2], "bootstrap": 0,
                    "properties": ["plate_stiffness.A11", "plate_stiffness.bending_E1"]},
            "outputs": {"directory": str(tmp_path / "out"), "name": "holes"}}  # fmt: skip
    config = load_config(data, base_dir=tmp_path)
    assert config.rve.properties == ["plate_stiffness.A11", "plate_stiffness.bending_E1"]
    outdir = pipeline.run(config)
    report = json.loads((outdir / "rve_report.json").read_text(encoding="utf-8"))
    study = report["properties"]["plate_stiffness.A11.periodic"]
    assert [v["volume"] for v in study["statistics"]] == [4.0, 9.0]
    assert [v["edge"] for v in study["statistics"]] == pytest.approx([2.0, 3.0])
    assert study["dimension"] == 2 and [v["n"] for v in study["statistics"]] == [2, 2]
    assert 0.0 < study["mean"] < 0.1 * 1.0 / (1 - 0.3**2)  # (below the plate without holes)
    for bad, match in (("plate_stiffness.Z11", "unknown result"),
                       ("plate_stiffness.A11.kubc", "periodic conditions")):  # fmt: skip
        data["rve"]["properties"] = [bad]
        with pytest.raises(ConfigError, match=match):
            load_config(data, base_dir=tmp_path)


@pytest.mark.slow
def test_an_rve_study_of_a_random_sieve(tmp_path):
    """An ensemble study of the permeance of a plate 0.1 thick with random round holes of
    0.2 (the sections of long fibres, 15 %, many across the periodic sides of the windows),
    its windows of 2 and 3 across: the statistics of ``plate_permeance.permeance`` by the
    areas of the windows (dimension 2), its mean above the sum of the holes alone, Sampson's
    and Poiseuille's in series (the holes of the array draw more), within a factor 1.5."""
    import json

    from morphogen import pipeline

    data = {"model": {"type": "long_fibers", "radius": 0.2, "volume_fraction": 0.15,
                      "min_gap": 0.1},
            "domain": {"periodic": True}, "seed": 5,
            "mesh": {"size": 0.25, "order": 2, "plate": [{"thickness": 0.1}]},
            "homogenization": {"method": "fe", "boundary_conditions": ["periodic"],
                               "materials": {0: {"young": 1.0, "poisson": 0.3}, 1: "void"},
                               "properties": ["plate_permeance"], "tolerance": 1e-6},
            "rve": {"sizes": [2, 3], "realizations": [2, 2], "bootstrap": 0,
                    "properties": ["plate_permeance.permeance"]},
            "outputs": {"directory": str(tmp_path / "out"), "name": "sieve"}}  # fmt: skip
    outdir = pipeline.run(load_config(data, base_dir=tmp_path))
    report = json.loads((outdir / "rve_report.json").read_text(encoding="utf-8"))
    study = report["properties"]["plate_permeance.permeance.periodic"]
    assert [v["volume"] for v in study["statistics"]] == [4.0, 9.0]
    assert study["dimension"] == 2 and [v["n"] for v in study["statistics"]] == [2, 2]
    alone = 0.15 / (np.pi * 0.2**2) * _dagan(0.2, 0.1)  # the holes per unit area, each alone
    assert alone < study["mean"] < 1.5 * alone


@pytest.mark.slow
def test_a_sandwich_panel_with_a_honeycomb_core(tmp_path):
    """The template ``sandwich_plate`` run as written, its outputs aside: skins of aluminium
    0.05 thick over a hexagonal honeycomb core 1 high (walls of 0.1 in cells of 1).
    Isotropic in its plane as its core's hexagonal symmetry has it (A66 = (A11 - A12) / 2,
    D66 likewise, within 1e-3); its stiffness above that of its skins alone, which the walls
    of the core stretch with (membrane, 1.6 times; bending, 1.2 times); B nothing but the
    asymmetry of the cuts of the prisms; one material with empty cells: it expands freely by
    the expansion of aluminium, without curving. Its transverse shear (``plate_shear``)
    isotropic too, 11 % below the core sheared alone between rigid skins (Allen's G d^2 / c,
    the walls of the regular hexagons shearing as Kelsey's t / s G), barely warped."""
    from morphogen.pipeline import run

    data = _template()
    data["outputs"] = {"directory": str(tmp_path / "out"), "name": "sandwich"}
    run(load_config(data, base_dir=tmp_path))
    with open(tmp_path / "out" / "results.csv", newline="") as stream:
        row = {k: float(v) for k, v in next(csv.DictReader(stream)).items() if v}
    v = {k.removeprefix("plate_stiffness.periodic."): x for k, x in row.items()
         if k.startswith("plate_stiffness.periodic.")}  # fmt: skip
    q = _q(70.0, 0.33)
    skins_a, skins_d = 0.1 * q[0, 0], q[0, 0] * (0.05 * 1.05**2 / 2 + 2 * 0.05**3 / 12)
    assert v["A22"] == pytest.approx(v["A11"], rel=1e-3)
    assert v["A66"] == pytest.approx((v["A11"] - v["A12"]) / 2, rel=1e-3)
    assert v["D66"] == pytest.approx((v["D11"] - v["D12"]) / 2, rel=1e-3)
    assert 1.4 < v["A11"] / skins_a < 1.8 and 1.1 < v["D11"] / skins_d < 1.4
    assert max(abs(v[f"B{i}{j}"]) for i in "126" for j in "126") < 1e-3 * v["A11"]
    assert v["alpha1"] == pytest.approx(2.3e-5, rel=1e-6) and abs(v["kappa1"]) < 1e-9
    s = {k.removeprefix("plate_shear.periodic."): x for k, x in row.items()
         if k.startswith("plate_shear.periodic.")}  # fmt: skip
    allen = 0.1 * 70.0 / 2.66 * 1.05**2 / 1.0
    assert s["F22"] == pytest.approx(s["F11"], rel=1e-3) and abs(s["F12"]) < 1e-3 * s["F11"]
    assert 0.85 < s["F11"] / allen < 0.93 and s["warping"] < 0.01
