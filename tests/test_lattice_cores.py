"""Cores of thin walls as shells: stiffness, buckling, the path beyond it, the plies."""

import math

import numpy as np
import pytest

from morphogen.laminates import Laminate, Ply
from morphogen.laminates.holes import HoledPlate
from morphogen.lattices.cores import (
    WallCell,
    folded_core,
    honeycomb_core,
    plate_cell,
    prismatic_core,
)
from morphogen.lattices.walls import Wall
from morphogen.models import Honeycomb
from morphogen.models.plate_lattice import family_planes, membrane_stiffness
from morphogen.shells.elements import FlatShells, PlateSection, glued, plate_section

E, NU = 70e3, 0.3
G = E / 2 / (1 + NU)
PLY = Ply("carbon", "ud", 0.03, E1=65.4e3, E2=6.5e3, G12=3.1e3, nu12=0.3, G13=3.1e3, G23=2.5e3,
          density=1.55e-9, Xt=1527.5, Xc=1100.8, Yt=33.8, Yc=110.7, S=40.3,
          criterion="hashin")  # fmt: skip
WALL = Laminate([(PLY, 45), (PLY, 0), (PLY, -45)])


def metal(t):
    return PlateSection.homogeneous(E, NU, t, 2.7e-9)


# -- the element beyond small strains ----------------------------------------------------------


@pytest.mark.parametrize("bent", [False, True])
def test_large_state_derives_from_its_energy(bent):
    """The forces are the gradient of the energy and the tangent that of the forces, for a
    coupled laminate on distorted elements turned in space, with and without a first deflection."""
    rng = np.random.default_rng(0)
    n = 3
    x, y = np.meshgrid(np.arange(n + 1.0), np.arange(n + 1.0), indexing="ij")
    x, y = x + 0.2 * rng.random(x.shape), y + 0.2 * rng.random(x.shape)
    turn = np.linalg.qr(rng.standard_normal((3, 3)))[0]
    turn *= np.sign(np.linalg.det(turn))
    nodes = np.column_stack([x.ravel(), y.ravel(), 0 * x.ravel()]) @ turn.T
    i = (np.arange(n)[:, None] * (n + 1) + np.arange(n)).ravel()
    quads = np.column_stack([i, i + n + 1, i + n + 2, i + 1])
    s = plate_section(WALL)
    shells = FlatShells(nodes, quads, s.abd, s.shear, turn[:, 0])
    u, du = (0.05 * rng.standard_normal((len(nodes), 6)) for _ in range(2))
    first = 0.03 * rng.standard_normal((len(nodes), 6)) if bent else None
    d = du[quads].reshape(-1, 24)
    h = 1e-4
    at = shells.large(u, first)
    up, down = shells.large(u + h * du, first), shells.large(u - h * du, first)
    work = np.einsum("md,md->m", at.forces, d)
    np.testing.assert_allclose((up.energy - down.energy) / (2 * h), work, rtol=1e-5)
    change = np.einsum("mde,me->md", at.tangent, d)
    np.testing.assert_allclose((up.forces - down.forces) / (2 * h), change,
                               atol=1e-6 * np.abs(change).max())  # fmt: skip
    small = shells.large(1e-8 * u)
    linear = np.einsum("mde,me->md", shells.ke, 1e-8 * u[quads].reshape(-1, 24))
    np.testing.assert_allclose(small.forces, linear, atol=1e-6 * np.abs(linear).max())
    rigid = np.zeros_like(u)  # a turn of any angle stretches nothing
    rigid[:, :3] = nodes @ (turn.T - np.eye(3))
    assert np.abs(shells.large(rigid).strains[..., :3]).max() < 1e-12


def test_glued_sheets():
    """Two laminates glued: the laminate of all their plies; two plates of one solid: a plate of
    both thicknesses, but for its transverse shear."""
    lower, upper = Laminate([(PLY, 45), (PLY, 0)]), Laminate([(PLY, 90), (PLY, -30), (PLY, 10)])
    both = glued(lower, upper)
    whole = Laminate([*lower.layers, *upper.layers])
    np.testing.assert_allclose(both.abd, whole.abd, rtol=1e-10, atol=1e-9 * whole.abd.max())
    assert both.thickness == pytest.approx(whole.thickness)
    assert both.laminate.code() == whole.code()
    np.testing.assert_allclose(glued(metal(0.1), metal(0.2)).abd, metal(0.3).abd, atol=1e-9 * E)


# -- walls with holes --------------------------------------------------------------------------


def test_wall_with_holes():
    """The rings around the holes keep the edges of the grid; the area tends to that without the
    discs; a uniform strain is exact."""
    plain = Wall([0, 0, 0], [20, 0, 0], [3, 10, 0], metal(0.1), (16, 8))
    wall = Wall([0, 0, 0], [20, 0, 0], [3, 10, 0], metal(0.1), (16, 8), "w",
                ((0.25, 0.5, 3.0), (0.75, 0.5, 2.0)))  # fmt: skip
    nodes, quads = wall.mesh()
    shells = FlatShells(nodes, quads, wall.section.abd, wall.section.shear, wall.side_1)
    assert shells.areas.sum() == pytest.approx(wall.area, rel=5e-3)
    assert wall.area == pytest.approx(200 - math.pi * (9 + 4) / 4)
    s, t, _ = wall.coordinates(nodes)
    edge = (s < 1e-9) | (s > 1 - 1e-9) | (t < 1e-9) | (t > 1 - 1e-9)
    s0, t0, _ = plain.coordinates(plain.mesh()[0])
    assert edge.sum() == ((s0 < 1e-9) | (s0 > 1 - 1e-9) | (t0 < 1e-9) | (t0 > 1 - 1e-9)).sum()
    u = np.zeros((len(nodes), 6))
    u[:, 0], u[:, 1], u[:, 5] = 2e-3 * nodes[:, 0], 1e-3 * nodes[:, 0], 0.5e-3
    strains = shells.strains(u)
    np.testing.assert_allclose(strains[..., 0], 2e-3, rtol=1e-9)
    np.testing.assert_allclose(strains[..., 2], 1e-3, rtol=1e-9)


@pytest.mark.parametrize(
    ("holes", "match"),
    [
        (((0.1, 0.5, 3.0),), "no edge"),
        (((0.4, 0.5, 2.0), (0.5, 0.5, 2.0)), "too near"),
        (((0.5, 0.5, -1.0),), "positive"),
    ],
)
def test_wall_refuses_holes(holes, match):
    with pytest.raises(ValueError, match=match):
        Wall([0, 0, 0], [10, 0, 0], [0, 10, 0], metal(0.1), (10, 10), "w", holes)


def test_stress_beside_a_hole():
    """A wall pulled with a small hole: the resultants of the elements beside it are those of the
    closed form of a wide laminate."""
    lam = Laminate([(PLY, 0), (PLY, 45), (PLY, -45), (PLY, 90)], symmetric=True)
    # one wall that repeats in its plane, its hole an eighth of the period
    cell = WallCell([Wall([0, 0, 0], [16, 0, 0], [0, 16, 0], lam, (32, 32), "w",
                          ((0.5, 0.5, 2.0),))], [[16, 0, 0], [0, 16, 0], [0, 0, 1.0]])  # fmt: skip
    state = cell.state({"11": 1e-3}, free=("22", "12"))
    x = cell.shells.centres[:, :2] - 8.0
    r = np.hypot(*x.T)
    near = (r < 1.6) & (np.abs(x[:, 0]) < 0.35 * r)
    closed = HoledPlate(lam, 2.0).resultants(x[near], (state.stress[0], 0, 0))[:, 0]
    mine = state.resultants[near, :, 0].mean(axis=1)
    assert near.sum() > 10 and closed.max() > 2.2 * state.stress[0]
    np.testing.assert_allclose(mine, closed, rtol=0.05)


# -- stiffness ---------------------------------------------------------------------------------


def test_honeycomb_moduli():
    """The axial modulus of the walls by their fraction, and the transverse shear moduli of
    Kelsey, Gellatly and Clark: between their bounds along the ribbons, equal to them across."""
    l, t = 10.0, 0.05
    core = honeycomb_core(l * math.sqrt(3), 20.0, metal(t), 2.0)
    m = core.moduli()
    assert core.volume_fraction == pytest.approx(8 / 3 / math.sqrt(3) * t / l)
    assert core.density == pytest.approx(2.7e-9 * core.volume_fraction)
    assert m["E3"] == pytest.approx(core.volume_fraction * E, rel=1e-6)
    assert m["C33"] > m["E3"]  # the faces hold the lateral strains
    assert m["G31"] == pytest.approx(t / l * G / math.sqrt(3), rel=0.01)
    lower, upper = 1.5 / math.sqrt(3) * t / l * G, 5 / 3 / math.sqrt(3) * t / l * G
    assert lower < m["G23"] < upper
    # the same solid as the model of the microstructures, but for the corners
    model = Honeycomb(cell_size=l * math.sqrt(3), wall_thickness=t, ribbon_walls=2.0)
    assert model.theory()["volume_fraction"] == pytest.approx(core.volume_fraction, rel=0.01)


def test_corrugated_core():
    """Straight facets in plane strain along the ridges: the moduli of their membranes, exact."""
    angle, h = math.radians(50), 20.0
    core = folded_core(h / math.tan(angle), 10.0, h, metal(0.01), 4.0)
    c, rho = core.stiffness, core.volume_fraction
    s2, c2 = math.sin(angle) ** 2, math.cos(angle) ** 2
    assert c[2, 2] == pytest.approx(rho * E / (1 - NU**2) * s2 * s2, rel=1e-4)
    assert c[4, 4] == pytest.approx(rho * E / (1 - NU**2) * s2 * c2, rel=1e-4)
    assert c[3, 3] == pytest.approx(rho * G * s2, rel=1e-3)
    zigzag = folded_core(h / math.tan(angle), 20.0, h, metal(0.01), 8.0, shift=8.0, hole=6.0)
    assert len(zigzag.walls) == 4 and np.linalg.eigvalsh(zigzag.stiffness).min() > 0


@pytest.mark.parametrize("cell", ["cubic", "fcc"])
def test_plate_lattices(cell):
    """Thin plates carry the strain as membranes: the closed form of their planes."""
    lattice = plate_cell(10.0, metal(0.01), 1.25, cell=cell)
    normals, spacing = family_planes(cell)
    share = np.full(len(normals), 1 / len(normals))
    exact = membrane_stiffness(normals, share, E, NU) * lattice.volume_fraction
    assert lattice.volume_fraction == pytest.approx(len(normals) * 0.01 / (10.0 * spacing))
    np.testing.assert_allclose(lattice.stiffness, exact, atol=3e-3 * exact.max())


def test_meshes_that_do_not_meet():
    """Walls that touch across a period without the same nodes are refused."""
    s = metal(0.1)
    walls = [Wall([0, 0, 0], [0, 0, 8], [4, 0, 0], s, (4, 4)),
             Wall([2, 0, 0], [0, 0, 8], [0, 4, 0], s, (3, 4))]  # fmt: skip
    with pytest.raises(ValueError, match="share"):
        WallCell(walls, [[4, 0], [0, 4]])


# -- buckling and beyond -----------------------------------------------------------------------


def square_tubes(n, a=10.0, t=0.1):
    """Endless square tubes, whose walls buckle in square waves between straight edges that stay
    in line."""
    s = metal(t)
    walls = [Wall([0, 0, 0], [0, 0, 2 * a], [a, 0, 0], s, (2 * n, n), "along x"),
             Wall([0, 0, 0], [0, 0, 2 * a], [0, a, 0], s, (2 * n, n), "along y")]  # fmt: skip
    return WallCell(walls, [[a, 0, 0], [0, a, 0], [0, 0, 2 * a]])


def test_square_tubes_buckle_as_supported_plates():
    """k = 4, the neighbours bending to opposite sides: the wave (1/2, 1/2); the same with the
    four cells of the wave, and with a wave of any phase between."""
    a, t = 10.0, 0.1
    critical = math.pi**2 * t**2 / a**2 / 3 / (1 - NU**2)
    cell = square_tubes(6)
    b = cell.buckling({"33": -1.0}, 1, free=("11", "22"))
    assert b.factors[0] == pytest.approx(critical, rel=0.045)
    assert b.waves[0].tolist() == [0.5, 0.5, 0.0]
    assert b.stresses[0, 2] == pytest.approx(-b.factors[0] * 2 * t / a * E, rel=1e-6)
    fine = square_tubes(12).buckling({"33": -1.0}, 1, free=("11", "22"), waves=[(0.5, 0.5, 0)])
    assert fine.factors[0] == pytest.approx(critical, rel=0.012)
    four = cell.repeated(2, 2, 1).buckling({"33": -1.0}, 1, free=("11", "22"), waves=[(0, 0, 0)])
    assert four.factors[0] == pytest.approx(b.factors[0], rel=1e-6)
    phase = cell.buckling({"33": -1.0}, 2, free=("11", "22"), waves=[(0.5, 0.25, 0)])
    assert phase.factors[0] > b.factors[0] and np.iscomplexobj(phase.modes)


@pytest.mark.parametrize("imperfection", [1e-4, 0.0])
def test_half_the_stiffness_past_buckling(imperfection):
    """A square wave between straight edges keeps half its stiffness past buckling (von Kármán,
    Marguerre), from a small deflection or from none: the path leaves the flat state by itself."""
    cell = square_tubes(4).repeated(2, 2, 1)
    critical = float(
        cell.buckling({"33": -1.0}, 1, free=("11", "22"), waves=[(0, 0, 0)]).factors[0]
    )
    path = cell.path({"33": -1.6 * critical}, np.array([0.5, 0.95, 1.2, 1.4, 1.6]) / 1.6,
                     free=("11", "22"), imperfection=imperfection)  # fmt: skip
    load = -path.stresses[:, 2] / (0.02 * E * critical)
    assert load[:2] == pytest.approx([0.5, 0.95], rel=2e-3)
    slopes = np.diff(load)[-2:] / 0.2
    assert slopes == pytest.approx([0.5, 0.5], rel=0.02)
    assert path.deflection[0] < 1e-3 < 0.05 < path.deflection[-1]
    assert (path.jumps.sum() > 0) == (imperfection == 0.0)
    # the energy is the work of the stress
    work = np.trapezoid(np.append(0, -path.stresses[:, 2]), np.append(0, -path.strains[:, 2]))
    assert path.energy[-1] == pytest.approx(work, rel=0.01)


def test_first_ply_of_straight_walls():
    """Thick walls pressed along them: the first ply of the laminate, in the linear state and
    along the path; the fibres apart."""
    lam = Laminate([(PLY.with_thickness(1.0), a) for a in (45, 0, -45)], symmetric=True)
    walls = [Wall([0, 0, 0], [0, 0, 10], [0, 10, 0], lam, (2, 2), "sheet")]
    cell = WallCell(walls, [[10, 0, 0], [0, 10, 0], [0, 0, 10]])
    state = cell.state({"33": -1e-3}, free=("22", "23"))
    alone = lam.first_ply_failure((-1.0, 0, 0))
    first = state.first_failure()
    assert first.stress[2] * 10 == pytest.approx(-alone.load_factor, rel=1e-6)
    assert first.mode == alone.mode
    fibre = state.first_failure("fibre", criterion="max_stress")
    strain = PLY.Xc / (PLY.E1 * (1 - PLY.nu12 * 0))  # about: the ply along the load
    assert fibre.mode == "fibre compression" and -fibre.strain[2] == pytest.approx(strain, rel=0.03)
    path = cell.path({"33": 1.5 * first.strain[2]}, 6, free=("22", "23"), imperfection=0.0)
    again = path.first_failure()
    assert again.stress[2] == pytest.approx(first.stress[2], rel=0.02) and again.mode == first.mode
    assert path.first_failure("fibre").factor == math.inf
    assert len(path.rows()) == 6


def test_path_of_a_perforated_honeycomb():
    """A core of thin laminate walls with holes, pressed to five times its buckling strain: it
    carries on beyond buckling, and the matrix cracks before the fibres break. Away from the
    holes, both come later."""
    core = honeycomb_core(10 * math.sqrt(3), 20.0, WALL, 2.0, hole=2.5)
    plain = honeycomb_core(10 * math.sqrt(3), 20.0, WALL, 2.0)
    assert 0.94 < core.moduli()["C33"] / plain.moduli()["C33"] < 0.98
    critical = core.buckling({"33": -1.0}, 1)
    path = core.path({"33": -0.005}, 8)
    load = -path.stresses[:, 2]
    assert np.all(np.diff(load) > 0) and load[-1] > 5 * -critical.stresses[0, 2]
    assert load[-1] < 0.6 * core.moduli()["C33"] * 0.005  # far below the straight walls
    matrix, fibre = path.first_failure("matrix"), path.first_failure("fibre")
    assert matrix.factor < fibre.factor < math.inf and matrix.wall.startswith("inclined")
    assert path.first_failure("fibre", away=1.0).factor >= fibre.factor


def test_distances_from_the_edges_of_walls():
    """``away`` counts from the sides of a skew wall and from its holes."""
    walls = [Wall([0, 0, 0], [12, 0, 0], [5, 12, 0], WALL, (24, 24), "skew", ((0.5, 0.5, 2.0),))]
    cell = WallCell(walls, [[12, 0, 0], [5, 12, 0], [0, 0, 1]])
    x, y, _ = (cell.shells.centres - walls[0].points(0.5, 0.5)).T
    far = np.minimum(6 - np.abs(y), (6 - np.abs(x - 5 / 12 * y)) * 12 / 13)
    exact = np.minimum(far, np.hypot(x, y) - 1.0)
    for away in (0.5, 1.5):
        np.testing.assert_array_equal(cell._clear(away), exact >= away * (1 - 1e-9))
    assert cell._clear(0.0).all() and not cell._clear(6.0).any()


@pytest.mark.slow
def test_a_break_at_a_distance_does_not_depend_on_the_mesh():
    """The sharpest point of the joints breaks sooner on a finer mesh; a millimetre away from
    them and from the holes, the fibres break at the same stress."""
    thick = Laminate([(PLY.with_thickness(0.06), a) for a in (45, 0, -45)])
    breaks = []
    for size in (1.25, 0.85):
        core = honeycomb_core(10 * math.sqrt(3), 20.0, thick, size, hole=4.0)
        path = core.path({"33": -0.006}, 8)
        breaks.append([-path.first_failure("fibre", away=a).stress[2] for a in (0.0, 1.0)])
    (sharp, far), (sharper, farther) = breaks
    assert sharper < 0.95 * sharp < 0.95 * far
    assert farther == pytest.approx(far, rel=0.03)


def test_prismatic_core_of_any_graph():
    """Triangular tubes from their plane graph; the sizes that cannot be are refused."""
    a = 8.0
    p = [[0, 0], [a, 0], [0.5 * a, 0.5 * math.sqrt(3) * a]]
    segments = [[p[0], p[1]], [p[0], p[2]], [p[1], p[2]]]
    core = prismatic_core(segments, [p[1], p[2]], 10.0, metal(0.02), 2.0, holes=[0.0, 2.0, 0.0])
    plain = prismatic_core(segments, [p[1], p[2]], 10.0, metal(0.02), 2.0)
    m = plain.moduli()
    assert m["E3"] == pytest.approx(plain.volume_fraction * E, rel=1e-6)
    assert m["G23"] == pytest.approx(m["G31"], rel=1e-3)
    assert core.moduli()["G23"] < m["G23"]
    with pytest.raises(ValueError, match="section"):
        prismatic_core(segments, [p[1], p[2]], 10.0, [metal(0.02)], 2.0)
