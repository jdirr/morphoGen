"""Walls and struts in one model (morphogen.lattices.walls) and their flat shell elements
(morphogen.shells.elements): theory notes, §461."""

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from morphogen.laminates.clt import Laminate, Layer
from morphogen.laminates.plies import Ply
from morphogen.lattices import (
    StrutFrame,
    Wall,
    WallStrutModel,
    column_conditions,
    displacement,
    fixed,
    force,
    gravity,
    linear_buckling,
    prism_tube,
    skins,
    square_tube,
    strut_filler,
    with_plates,
)
from morphogen.models.auxetics import AuxeticLattice, arrowhead_parameters
from morphogen.shells.elements import FlatShells, PlateSection, plate_section

E, NU = 70000.0, 0.3


def aluminium(thickness, density=2.7e-9):
    return PlateSection.homogeneous(E, NU, thickness, density)


def face(**planes):
    return {"plane": planes}


def squeezed(length, width):
    """A plate simply supported on its four edges (the rotations along them free, those across
    held: hard supports), shortened by 1e-3 along x, its sides free to slide."""
    out = [fixed(face(x="min"), "xz"), displacement(face(x="max"), {"x": -1e-3, "z": 0.0}),
           fixed(face(y="min"), "z"), fixed(face(y="max"), "z"),
           fixed({"point": [0, 0, 0]}, "y")]  # fmt: skip
    for side in ("min", "max"):
        out += [fixed(face(x=side), "rx"), fixed(face(y=side), "ry")]
    return out


def test_shell_elements_pass_the_patch_test():
    # uniform membrane strains and curvatures, on distorted elements of a laminate coupled in
    # every way, turned in space: the displacements of its edges give them inside exactly
    flat = np.array([[0, 0], [2, 0], [2, 1.5], [0, 1.5], [0.5, 0.4], [1.4, 0.5], [1.6, 1.1],
                     [0.4, 1.0]])  # fmt: skip
    quads = np.array([[0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7], [4, 5, 6, 7]])
    a = np.random.default_rng(0).normal(size=(6, 6))
    abd = a @ a.T + np.eye(6)
    turn = Rotation.from_rotvec([0.3, -0.7, 1.1]).as_matrix()
    shells = FlatShells(np.column_stack([flat, np.zeros(8)]) @ turn.T, quads, abd,
                        30.0 * np.eye(2), turn[:, 0])  # fmt: skip
    assert shells.areas.sum() == pytest.approx(3.0)
    k = np.zeros((48, 48))
    for dofs, ke in zip(shells.dofs, shells.ke, strict=True):
        k[np.ix_(dofs, dofs)] += ke
    values = np.linalg.eigvalsh(k)
    assert np.abs(values[:6]).max() < 1e-12 * values[-1] < values[6]  # the rigid motions alone
    e = np.array([0.1, -0.2, 0.15, 0.3, 0.2, -0.4])
    x, y = flat.T
    u = np.column_stack([e[0] * x + e[2] * y / 2, e[1] * y + e[2] * x / 2,
                         -(e[3] * x * x + e[4] * y * y + e[5] * x * y) / 2])  # fmt: skip
    slope_x, slope_y = -(e[3] * x + e[5] * y / 2), -(e[4] * y + e[5] * x / 2)
    rotations = np.column_stack([slope_y, -slope_x, 0 * x])
    exact = np.hstack([u @ turn.T, rotations @ turn.T]).ravel()
    got = exact.copy()
    got[24:] = np.linalg.solve(k[24:, 24:], -k[24:, :24] @ exact[:24])
    np.testing.assert_allclose(got, exact, atol=1e-11)
    np.testing.assert_allclose(shells.strains(got), np.broadcast_to(e, (5, 4, 6)), atol=1e-11)
    np.testing.assert_allclose(shells.resultants(got)[2, 1], abd @ e, rtol=1e-10)
    np.testing.assert_allclose(shells.shear_forces(got), 0.0, atol=1e-10)


def test_plates_buckle_as_in_closed_form_and_as_the_panels():
    a, h = 100.0, 1.0
    bending = E * h**3 / 12.0 / (1 - NU**2)
    model = WallStrutModel([Wall([0, 0, 0], [a, 0, 0], [0, a, 0], aluminium(h), (16, 16))])
    result = model.buckling(squeezed(a, a), 2)
    assert result.state.stiffness == pytest.approx(E * h, rel=1e-9)
    assert result.loads[0] / a == pytest.approx(4 * math.pi**2 * bending / a**2, rel=0.007)
    # unsymmetric and angle plies: the panels of morphogen.homogenization.panels (Ritz)
    ply = Ply("carbon", "ud", 0.25, 140000.0, 9000.0, 5000.0, 0.3, 5000.0, 3500.0, 1.6e-9)
    for angles, tol in (((0, 90, 90, 0), 0.01), ((45, -45, -45, 45), 0.015)):
        laminate = Laminate([Layer(ply, angle) for angle in angles])
        panel = laminate.buckling((120.0, 80.0), "SSSS", (-1.0, 0.0, 0.0), order=12)
        wall = Wall([0, 0, 0], [120, 0, 0], [0, 80, 0], laminate, (24, 16))
        got = WallStrutModel([wall]).buckling(squeezed(120.0, 80.0), 1)
        assert got.loads[0] / 80.0 == pytest.approx(panel.values[0], rel=tol)


def test_square_tubes_buckle_as_columns_and_in_their_walls():
    # slender, thick: Euler's column clamped at both ends, its shear included
    b, h, length = 40.0, 3.0, 1200.0
    model = WallStrutModel(square_tube(b, length, aluminium(h), 10.0))
    assert model.masses["side 1"] == pytest.approx(2.7e-9 * b * h * length)
    result = model.buckling(model.compression(), 1)
    area, inertia = 4 * b * h, 2 / 3 * b**3 * h
    euler = 4 * math.pi**2 * E * inertia / length**2
    shear = E / 2 / (1 + NU) * 0.44 * area
    assert result.state.stiffness == pytest.approx(E * area / length, rel=0.002)
    assert result.loads[0] == pytest.approx(euler / (1 + euler / shear), rel=0.005)
    # thin: each wall as a plate simply supported along its edges
    b, h, length = 40.0, 0.8, 240.0
    model = WallStrutModel(square_tube(b, length, aluminium(h), 5.0))
    result = model.buckling(model.compression(ends="hinged"), 1)
    wall = 4 * math.pi**2 * E * h**3 / 12 / (1 - NU**2) / b**2
    assert result.loads[0] / (4 * b) == pytest.approx(wall, rel=0.015)
    assert sum(result.energy.values())[0] == pytest.approx(1.0)
    # the torsion of a closed section (Bredt)
    top = np.flatnonzero(model.nodes[:, 2] > length - 1e-9)
    arm = model.nodes[top] - [b / 2, b / 2, length]
    twist = [displacement({"nodes": [int(n)]}, {"x": -1e-3 * r[1], "y": 1e-3 * r[0]})
             for n, r in zip(top, arm, strict=True)]  # fmt: skip
    f = model.static([fixed(face(z="min")), *twist]).reactions[top]
    torque = np.sum(arm[:, 0] * f[:, 1] - arm[:, 1] * f[:, 0] + f[:, 5])
    assert torque * length / 1e-3 == pytest.approx(E / 2 / (1 + NU) * b**3 * h, rel=0.01)


# a strut (a square of 4 mm, 12 mm long, E 2000, ν 0.35) that stands on the middle of a plate of
# 40 x 40 mm clamped along its edges: the displacements of its free end under 1 N along the strut
# and across it, by solid bricks of 0.5 mm with incompatible modes
SOLID = {(2.0, 2000.0): (0.005635, 0.030984), (1.0, 41200.0): (0.002441, 0.019340)}


@pytest.mark.parametrize("plate", SOLID)
def test_struts_bear_on_walls_as_solids_do(plate):
    h, young = plate
    section = PlateSection.homogeneous(young, 0.35, h)
    radius = 4.0 / math.sqrt(math.pi)
    # the strut on a node, in the middle of an element, and on finer elements: no drift
    for n, tol in ((20, 0.055), (21, 0.055), (40, 0.065)):
        wall = Wall([-20, -20, 0], [40, 0, 0], [0, 40, 0], section, (n, n))
        strut = StrutFrame([[0, 0, h / 2], [0, 0, h / 2 + 12]], [[0, 1]], [radius], 2000.0, 0.35,
                           0.0)  # fmt: skip
        model = WallStrutModel([wall], strut, joints="none")
        assert model.tied == {0: 0}
        edge = np.flatnonzero(np.abs(model.nodes[: model.n_wall_nodes, :2]).max(axis=1) > 20 - 1e-9)
        top = model.n_wall_nodes + 1
        for axis, solid in ((2, SOLID[plate][0]), (0, SOLID[plate][1])):
            push = np.eye(3)[axis]
            state = model.static([fixed({"nodes": edge.tolist()}), force({"nodes": [top]}, push)])
            assert state.displacements[top, axis] == pytest.approx(solid, rel=tol)
            np.testing.assert_allclose(state.reactions[:, :3].sum(axis=0), -push, atol=1e-8)


def test_a_strut_holds_a_plate_at_its_middle():
    # a pin stiff along itself and weak in bending: the plate buckles in two half waves, the pin
    # on its nodal line,
    # k = (2 + 1/2)^2 = 6.25 in place of 4
    a, h = 100.0, 1.0
    wall = Wall([0, 0, 0], [a, 0, 0], [0, a, 0], aluminium(h), (20, 20))
    pin = StrutFrame([[50, 50, 0.5], [50, 50, 60.5]], [[0, 1]], [0.5], 1e5, 0.3, 0.0)
    model = WallStrutModel([wall], pin, joints="none")
    held = fixed({"nodes": [model.n_wall_nodes + 1]})
    result = model.buckling([*squeezed(a, a), held], 1)
    k = result.loads[0] / a / (math.pi**2 * E * h**3 / 12 / (1 - NU**2) / a**2)
    assert k == pytest.approx(6.25, rel=0.02)
    free = WallStrutModel([wall], pin, joints="none", tie=False)
    with pytest.raises(ValueError, match="free to move"):
        free.static(squeezed(a, a))


def cubic_column(n=2, cells=6, size=10.0, radius=0.6):
    grid = np.arange((n + 1) ** 2 * (cells + 1)).reshape(n + 1, n + 1, cells + 1)
    nodes = size * np.stack(np.unravel_index(grid.ravel(), grid.shape), axis=1)
    struts = [np.stack([np.take(grid, range(grid.shape[c] - 1), c).ravel(),
                        np.take(grid, range(1, grid.shape[c]), c).ravel()], axis=1)
              for c in range(3)]  # fmt: skip
    return StrutFrame(nodes, np.vstack(struts), radius, 2000.0, 0.35, 1.2e-9)


def test_a_lattice_between_stiff_skins_buckles_as_between_rigid_plates():
    frame = cubic_column()
    walls = skins(frame, PlateSection.homogeneous(5e6, 0.3, 4.0, 1e-9), 5.0)
    assert [w.corner[2] + 2 * w.normal[2] for w in walls] == [-4 + 0.0, 64.0]  # outward
    model = WallStrutModel(walls, frame)
    assert len(model.tied) == 18
    n = len(model.nodes[: model.n_wall_nodes]) // 2
    low, high = np.arange(n), np.arange(n, 2 * n)
    result = model.buckling([fixed({"nodes": low.tolist()}),
                             displacement({"nodes": high.tolist()},
                                          {"x": 0, "y": 0, "z": -1.0, "rx": 0, "ry": 0, "rz": 0})],
                            2)  # fmt: skip
    plates = with_plates(frame, "z")
    rigid = linear_buckling(plates, column_conditions(plates, ends="clamped"), modes=2)
    np.testing.assert_allclose(result.loads, rigid.factors[:2], rtol=0.01)
    assert result.drives["struts"][0] == pytest.approx(1.0, abs=0.01)
    assert result.energy["struts"][0] > 0.98


def test_a_tube_filled_with_arrowheads():
    # the filler of Lv et al. (2027): 2 x 2 x 6 cells in a square tube
    width, height, h = 70.0, 200.0, 0.83
    half, inner, period = 9.0, 10.34, 31.03
    lattice = AuxeticLattice(cell="double_arrowhead_3d", thickness=2 * 3.5 / math.sqrt(math.pi),
                             tip_flat=9.0, foot_flat=8.0,
                             **arrowhead_parameters(half, inner, period))  # fmt: skip
    bottom, top = 1.75, 1.75 + 6 * period + inner
    graph = lattice.generate(lattice.cell_domain(1), seed=0).cell_graph
    tip = graph.nodes[2]  # where the four arrows of the cell meet
    options = {"young": 2000.0, "poisson": 0.35, "density": 1.2e-9,
               "origin": np.array([17.5, 17.5, bottom]) - tip}  # fmt: skip

    def whole(ends):  # without the arrows whose tips alone are in the tube
        return ~np.isclose(ends[:, :, 2].max(axis=1), bottom + inner)

    box = [0, 0, bottom], [width, width, top]
    fill = strut_filler(lattice, *box, cut="xy", keep=whole, **options)
    lengths = np.linalg.norm(np.diff(fill.nodes[fill.struts], axis=1)[:, 0], axis=1)
    found = dict(zip(*np.unique(lengths.round(2), return_counts=True), strict=True))
    slopes = [round(math.hypot(half, z), 2) for z in (inner, inner + period)]
    assert found == {4.0: 48, 4.5: 112, 8.0: 24, slopes[0]: 96, slopes[1]: 96}
    assert strut_filler(lattice, *box, keep=whole, **options).n_struts > fill.n_struts
    c = 0.5 * h
    corners = [[-c, -c], [width + c, -c], [width + c, width + c], [-c, width + c]]
    ply = Ply("carbon", "fabric", h / 6, 41200.0, 41200.0, 9000.0, 0.07, 3000.0, 3000.0, 1.53e-9)
    walls = prism_tube(corners, height, Laminate([Layer(ply, 0.0)] * 6), 7.0)
    hollow, filled = WallStrutModel(walls), WallStrutModel(walls, fill)
    assert len(filled.tied) == 48 and set(filled.tied.values()) == {0, 1, 2, 3}
    empty = hollow.buckling(hollow.compression(), 1)
    full = filled.buckling(filled.compression(within=2.0), 2)
    area = 4 * (width + h) * h
    assert empty.loads[0] / area == pytest.approx(16.9, rel=0.03)  # 14.4, simply supported
    assert 2.0 < full.loads[0] / empty.loads[0] < 3.0
    state = full.state
    assert state.load == pytest.approx(2 * sum(state.energy.values()) / state.shift)
    shares = state.shares()
    assert sum(shares.values()) == pytest.approx(1.0)
    assert 0.01 < shares["struts"] < 0.04
    assert state.stiffness > empty.state.stiffness
    row = full.rows()[0]
    assert row["load"] == full.loads[0]
    assert sum(v for k, v in row.items() if k.startswith("driven")) == pytest.approx(1.0)
    centres, resultants = state.wall_resultants("side 1")
    middle = np.abs(centres[:, 2] - 100.0) < 50.0
    assert resultants[middle, 0].mean() == pytest.approx(-state.load / (4 * width), rel=0.05)
    # the strength of a wall: the laminate under the resultants of its most loaded element
    strong = Ply("carbon", "fabric", h / 6, 41200.0, 41200.0, 9000.0, 0.07, 3000.0, 3000.0, 1.53e-9,
                 Xt=600.0, Xc=400.0, Yt=600.0, Yc=400.0, S=90.0)  # fmt: skip
    worst = resultants[np.argmin(resultants[:, 0])]
    failure = Laminate([Layer(strong, 0.0)] * 6).first_ply_failure(worst[:3], worst[3:])
    assert failure.load_factor * -worst[0] / h == pytest.approx(400.0, rel=0.1)


def test_weights_sections_and_refusals():
    section = aluminium(1.0)
    wall = Wall([0, 0, 0], [20, 0, 0], [0, 10, 0], section, (4, 2), "floor")
    beam = StrutFrame([[10, 5, 0.5], [10, 5, 10.5]], [[0, 1]], [1.0], E, NU, 2.7e-9)
    model = WallStrutModel([wall], beam)
    state = model.static([fixed(face(x="min")), gravity([0, 0, -9810.0])])
    weight = 9810.0 * sum(model.masses.values())
    assert model.masses["struts"] == pytest.approx(2.7e-9 * math.pi * 10.0)
    assert state.reactions[:, 2].sum() == pytest.approx(weight)
    assert state.stiffness is None and state.load == pytest.approx(weight)
    assert plate_section(section) is section
    with pytest.raises(ValueError, match="transverse shear"):
        plate_section({"tensor": np.eye(6), "shear_stiffness": None, "thickness": 1.0})
    with pytest.raises(ValueError, match="symmetric positive"):
        PlateSection(-np.eye(6), np.eye(2), 1.0)
    with pytest.raises(ValueError, match="same divisions"):
        WallStrutModel([wall, Wall([0, 0, 0], [20, 0, 0], [0, 0, 5], section, (3, 2), "side")])
    with pytest.raises(ValueError, match="distinct names"):
        WallStrutModel([wall, wall])
    with pytest.raises(ValueError, match="not parallel"):
        Wall([0, 0, 0], [1, 0, 0], [2, 0, 0], section, (1, 1))
    with pytest.raises(ValueError, match="counterclockwise"):
        prism_tube([[0, 0], [0, 1], [1, 0]], 5.0, section, 1.0)
    with pytest.raises(ValueError, match="follows it"):
        model.static([fixed({"nodes": [model.n_wall_nodes]})])
    with pytest.raises(KeyError, match="floor"):
        model.elements_of("roof")
    with pytest.raises(ValueError, match="not in a plane"):
        FlatShells([[0, 0, 0], [1, 0, 0], [1, 1, 0.2], [0, 1, 0]], [[0, 1, 2, 3]], np.eye(6),
                   np.eye(2), [1, 0, 0])  # fmt: skip
