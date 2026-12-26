"""Limit analysis of periodic cells: the static and kinematic bounds of their domains of
strength by second-order cone programs (morphogen.homogenization.limit_analysis, theory.md
§338 and §339), against the criteria of homogeneous cells, the exact strengths of
laminates and of layered plates, and the bracket that closes on porous cells."""

from __future__ import annotations

import math
import warnings
from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

pytest.importorskip("clarabel")

from morphogen.homogenization import limit_analysis as la

S3 = math.sqrt(3.0)


def _cell(image, **kw):
    return la.LimitCell.from_image(np.asarray(image), **kw)


@pytest.mark.parametrize("split", ["crossed", "diagonal"])
def test_a_homogeneous_cell_in_plane_strain_and_plane_stress(split):
    """Both bounds of a homogeneous cell are its criterion: von Mises's in plane strain
    (``s33`` free: 2/sqrt 3 in tension, 1/sqrt 3 in shear and in pure shear) and in plane
    stress (1 in tension and in equibiaxial tension, 1/sqrt 3 in shear)."""
    cell = _cell(np.zeros((4, 4), dtype=int), split=split)
    strain = la.LimitAnalysis(cell, {0: la.VonMises(1.0)}, kind="strain")
    stress = la.LimitAnalysis(cell, {0: 1.0}, kind="stress")
    cases = [
        (strain, {"11": 1.0}, 2 / S3),
        (strain, {"12": 1.0}, 1 / S3),
        (strain, {"11": 1.0, "22": -1.0}, 1 / S3),
        (stress, {"11": 1.0}, 1.0),
        (stress, {"11": 1.0, "22": 1.0}, 1.0),
        (stress, {"12": 1.0}, 1 / S3),
    ]
    for analysis, direction, exact in cases:
        load = analysis.strength(direction)
        assert load.lower == pytest.approx(exact, rel=1e-7)
        assert load.upper == pytest.approx(exact, rel=1e-7)
        assert load.lower <= load.upper * (1 + 1e-7)


@pytest.mark.parametrize("split", ["crossed", "diagonal"])
def test_a_cell_one_pixel_long(split):
    """Where the cell is one pixel long, two vertices of a face are images of each other: the
    faces and the edges close the torus all the same (none free, Euler's number zero), and
    layers bear the mean of their strengths along them, the weakest in shear."""
    dense = la.LimitAnalysis(_cell([[0]], split=split), {0: 1.0}).strength({"11": 1.0})
    assert [dense.lower, dense.upper] == pytest.approx([2 / S3, 2 / S3], rel=1e-7)
    layers = np.array([[0, 1, 1, 2]])
    for image, along in ((layers, "11"), (layers.T, "22")):
        cell = _cell(image, split=split)
        analysis = la.LimitAnalysis(cell, {0: 1.0, 1: 2.0, 2: 0.5}, kind="stress")
        faces = analysis.topology
        assert len(faces.free) == 0
        assert len(cell.points) - faces.n_edges + cell.n_elements == 0
        for direction, exact in (({along: 1.0}, 1.375), ({"12": 1.0}, 0.5 / S3)):
            load = analysis.strength(direction)
            assert [load.lower, load.upper] == pytest.approx([exact, exact], rel=1e-6)


def test_the_directions_without_limit():
    """A dense cell of von Mises's phase carries any mean pressure: both bounds are
    infinite (the static program unbounded, no isochoric mechanism of mean expansion)."""
    cell = _cell(np.zeros((4, 4), dtype=int))
    load = la.LimitAnalysis(cell, {0: 1.0}).strength({"11": 1.0, "22": 1.0})
    assert load.lower == math.inf and load.upper == math.inf
    cell3 = _cell(np.zeros((2, 2, 2), dtype=int))
    load = la.LimitAnalysis(cell3, {0: 1.0}).strength({"11": 1.0, "22": 1.0, "33": 1.0})
    assert load.lower == math.inf and load.upper == math.inf


def test_a_homogeneous_cell_in_space_von_mises_and_drucker_prager():
    """In 3D: von Mises's tension and shear; Drucker and Prager's ``sqrt(J2) + alpha I1 <=
    k``: k / (3 alpha) in isotropic tension, k / (1/sqrt 3 + alpha) in tension, k / (1/sqrt 3
    - alpha) in compression, k in shear; and plane strain, its isotropic tension the same."""
    cell = _cell(np.zeros((2, 2, 2), dtype=int))
    mises = la.LimitAnalysis(cell, {0: la.VonMises(2.0)})
    for direction, exact in (({"11": 1.0}, 2.0), ({"12": 1.0}, 2 / S3), ({"23": 1.0}, 2 / S3)):
        load = mises.strength(direction)
        assert load.lower == pytest.approx(exact, rel=1e-7)
        assert load.upper == pytest.approx(exact, rel=1e-7)
    k, alpha = 1.0, 0.2
    dp = la.LimitAnalysis(cell, {0: la.DruckerPrager(k, alpha)})
    cases = [
        ({"11": 1.0, "22": 1.0, "33": 1.0}, k / (3 * alpha)),
        ({"11": 1.0}, k / (1 / S3 + alpha)),
        ({"11": -1.0}, k / (1 / S3 - alpha)),
        ({"12": 1.0}, k),
    ]
    for direction, exact in cases:
        load = dp.strength(direction)
        assert load.lower == pytest.approx(exact, rel=1e-7)
        assert load.upper == pytest.approx(exact, rel=1e-7)
    plane = la.LimitAnalysis(_cell(np.zeros((4, 4), dtype=int)), {0: la.DruckerPrager(k, alpha)})
    load = plane.strength({"11": 1.0, "22": 1.0})
    assert load.lower == pytest.approx(k / (3 * alpha), rel=1e-7)
    assert load.upper == pytest.approx(k / (3 * alpha), rel=1e-7)
    # alpha = 0 is von Mises's criterion of strength sqrt(3) k
    assert la.LimitAnalysis(cell, {0: la.DruckerPrager(1.0, 0.0)}).criteria[0] == la.VonMises(S3)


def test_the_exact_strength_of_a_laminate():
    """Two layers normal to y (fractions c1, c2, strengths s1, s2), their interfaces on the
    edges of the mesh: the stress uniform in each layer is admissible and so is the velocity
    linear in each, so that both bounds are exact. Plane strain: along the layers and across
    them 2/sqrt 3 (c1 s1 + c2 s2) (the tractions continuous, the stresses along the layers
    balanced), in shear the weaker layer, min(s1, s2)/sqrt 3; plane stress: c1 s1 + c2 s2
    along the layers."""
    image = np.zeros((4, 8), dtype=int)
    image[:, 6:] = 1  # a quarter of the strong layer
    c1, c2, s1, s2 = 0.75, 0.25, 1.0, 3.0
    strain = la.LimitAnalysis(_cell(image), {0: s1, 1: s2}, kind="strain")
    for direction, exact in (({"11": 1.0}, 2 / S3 * (c1 * s1 + c2 * s2)),
                             ({"22": 1.0}, 2 / S3 * (c1 * s1 + c2 * s2)),
                             ({"12": 1.0}, min(s1, s2) / S3)):  # fmt: skip
        load = strain.strength(direction)
        assert load.lower == pytest.approx(exact, rel=1e-6)
        assert load.upper == pytest.approx(exact, rel=1e-6)
    stress = la.LimitAnalysis(_cell(image), {0: s1, 1: s2}, kind="stress")
    load = stress.strength({"11": 1.0})
    assert load.lower == pytest.approx(c1 * s1 + c2 * s2, rel=1e-6)
    assert load.upper == pytest.approx(c1 * s1 + c2 * s2, rel=1e-6)


def test_the_bounds_of_a_porous_cell_close_as_the_mesh_is_refined():
    """A square pore half the period wide, plane strain: on nested meshes (each pixel of the
    coarse image cut into four, the crossed triangles of the coarse mesh unions of those of
    the fine one) the static bound rises and the kinematic one falls; in tension the static
    bound is the net section of the ligaments (1/2 of 2/sqrt 3) and the kinematic one
    within 1 % of it on 16 pixels across."""
    loads = {}
    for n in (8, 16):
        image = np.zeros((n, n), dtype=int)
        image[n // 4 : 3 * n // 4, n // 4 : 3 * n // 4] = 1
        analysis = la.LimitAnalysis(_cell(image), {0: 1.0, 1: None})
        loads[n] = {name: analysis.strength({name: 1.0}) for name in ("11", "12")}
    for name in ("11", "12"):
        coarse, fine = loads[8][name], loads[16][name]
        assert coarse.lower <= fine.lower * (1 + 1e-6)
        assert fine.lower <= fine.upper
        assert fine.upper <= coarse.upper * (1 + 1e-6)
        assert fine.gap < coarse.gap
    net = 0.5 * 2 / S3
    lower, upper = analysis.support([1.0, 0.0, 0.0])  # the most s11 over the domain
    assert loads[16]["11"].lower * (1 - 1e-5) <= lower <= upper <= loads[16]["11"].upper * 1.01
    assert loads[16]["11"].lower == pytest.approx(net, rel=1e-5)
    assert loads[16]["11"].upper == pytest.approx(net, rel=1e-2)
    assert 0.21 < loads[16]["12"].lower < loads[16]["12"].upper < 0.23


def _layered_factor(levels, strengths, n: float, m: float, reference: float) -> float:
    """The exact load factor of a layered plate (``levels``, ``strengths``) under the force
    ``n`` along x and the moment ``m`` about x (about ``reference``), the others zero: the
    least, over the plastic neutral axes ``z_c``, of the power of the uniaxial flow
    ``|z - z_c|`` over that of the loads, the membrane flow included (as
    tests/test_plate_collapse.py)."""

    def power(zc):
        out = 0.0
        for a, b, s in zip(levels[:-1], levels[1:], strengths, strict=True):
            if zc <= a:
                out += s * ((b - zc) ** 2 - (a - zc) ** 2) / 2
            elif zc >= b:
                out += s * ((zc - a) ** 2 - (zc - b) ** 2) / 2
            else:
                out += s * ((zc - a) ** 2 + (b - zc) ** 2) / 2
        return out

    def ratio(zc):
        loads = abs(n * (reference - zc) + m)
        return power(zc) / loads if loads > 0 else np.inf

    h = levels[-1] - levels[0]
    grid = np.linspace(levels[0] - 20 * h, levels[-1] + 20 * h, 20001)
    values = np.array([ratio(z) for z in grid])
    k = int(np.argmin(values))
    best = minimize_scalar(ratio, bounds=(grid[max(k - 1, 0)], grid[min(k + 1, grid.size - 1)]),
                           method="bounded", options={"xatol": 1e-13})  # fmt: skip
    membrane = sum(s * (b - a) for a, b, s in zip(levels[:-1], levels[1:], strengths, strict=True))
    return min(best.fun, values[k], membrane / abs(n) if n else np.inf)


def test_the_resultants_of_homogeneous_and_sandwich_plates():
    """The cell of the whole thickness of a plate, periodic in its plane and free on its
    faces: a homogeneous plate carries s h and s h/sqrt 3 in its plane and s h²/4 and
    s h²/(4 sqrt 3) in bending (Ilyushin), a sandwich its skins and core fully plastic,
    both bounds exact (the neutral planes on faces of the mesh)."""
    h, s = 0.4, 2.0
    cell = _cell(np.zeros((2, 2, 4), dtype=int), size=(0.3, 0.3, h), periodic=(True, True, False))
    plate = la.LimitAnalysis(cell, {0: s})
    assert plate.kind == "plate" and plate.zr == pytest.approx(h / 2)
    exact = {"N11": s * h, "N22": s * h, "N12": s * h / S3, "M11": s * h * h / 4,
             "M12": s * h * h / (4 * S3)}  # fmt: skip
    for name, value in exact.items():
        load = plate.strength({name: 1.0})
        assert load.lower == pytest.approx(value, rel=1e-6)
        assert load.upper == pytest.approx(value, rel=1e-6)
    t, c, core = 0.05, 0.3, 0.1
    image = np.zeros((1, 1, 8), dtype=int)
    image[:, :, 1:7] = 1
    cell = _cell(image, size=(0.3, 0.3, c + 2 * t), periodic=(True, True, False))
    sandwich = la.LimitAnalysis(cell, {0: s, 1: core})
    moment = s * t * (c + t) + core * c * c / 4
    for name, value in {"N11": 2 * s * t + core * c, "M11": moment, "M12": moment / S3}.items():
        load = sandwich.strength({name: 1.0})
        assert load.lower == pytest.approx(value, rel=1e-6)
        assert load.upper == pytest.approx(value, rel=1e-6)


def test_an_unsymmetric_laminate_brackets_its_exact_strength():
    """A bilayer, its strong layer below (as tests/test_plate_collapse.py): under a force
    along x alone, its moment about the middle zero, the neutral plane falls inside the
    strong layer, between the faces of the elements: the bounds bracket the exact 0.4392 and
    close on it (8 then 16 layers of voxels); under a moment alone the neutral plane is the
    interface: exact."""
    t1, t2, s1, s2 = 0.1, 0.3, 3.0, 1.0
    levels, strengths, middle = [0.0, t1, t1 + t2], [s1, s2], 0.5 * (t1 + t2)
    exact_n = _layered_factor(levels, strengths, 1.0, 0.0, middle)
    exact_m = _layered_factor(levels, strengths, 0.0, 1.0, middle)
    assert exact_n == pytest.approx(0.4392, abs=1e-4)
    gaps = []
    for nz in (8, 16):
        image = np.zeros((1, 1, nz), dtype=int)
        image[:, :, nz // 4 :] = 1
        cell = _cell(image, size=(0.3, 0.3, t1 + t2), periodic=(True, True, False))
        plate = la.LimitAnalysis(cell, {0: s1, 1: s2})
        load = plate.strength({"N11": 1.0})
        assert load.lower <= exact_n * (1 + 1e-7) and exact_n <= load.upper * (1 + 1e-7)
        gaps.append(load.gap)
        moment = plate.strength({"M11": 1.0})
        assert moment.lower == pytest.approx(exact_m, rel=1e-6)
        assert moment.upper == pytest.approx(exact_m, rel=1e-6)
    assert gaps[1] < gaps[0] / 4 and gaps[1] < 2e-3


def test_the_domain_and_the_support_function():
    """The rays of the plane of two components and the support function: a homogeneous cell
    in plane stress, its domain the ellipse of von Mises's criterion in the plane of s11 and
    s22, its dissipation ``2/sqrt 3 s sqrt(d11² + d22² + d11 d22 + d12²)`` (``d12`` the
    tensor shear); a free component (s22 free in tension: plane strain's 2/sqrt 3)."""
    cell = _cell(np.zeros((2, 2), dtype=int))
    analysis = la.LimitAnalysis(cell, {0: 1.0}, kind="stress")
    domain = analysis.domain(("11", "22"), points=8)
    for bound in (domain.lower, domain.upper):
        s1, s2 = bound[:, 0], bound[:, 1]
        assert np.allclose(s1**2 - s1 * s2 + s2**2, 1.0, rtol=1e-6)
    rate = np.array([1.0, 0.3, 0.4])  # engineering shear 2 d12
    exact = 2 / S3 * math.sqrt(1.0 + 0.09 + 0.3 + 0.04)
    lower, upper = analysis.support(rate)
    assert lower == pytest.approx(exact, rel=1e-6) and upper == pytest.approx(exact, rel=1e-6)
    free = analysis.strength({"11": 1.0}, free=("22",))
    assert free.lower == pytest.approx(2 / S3, rel=1e-6)
    assert free.upper == pytest.approx(2 / S3, rel=1e-6)
    assert free.stress[1] == pytest.approx(free.stress[0] / 2, rel=1e-4)


def test_islands_and_errors():
    """A solid island in a pore carries no mean stress: it is left out, with a warning, and
    the strength of the strip that holds the cell is unchanged; the inputs refused."""
    image = np.ones((8, 8), dtype=int)
    image[:2, :] = 0  # a strip along y (the first index of an image is along x)
    island = image.copy()
    island[4:6, 4:6] = 0
    plain = la.LimitAnalysis(_cell(image), {0: 1.0, 1: None}).strength({"22": 1.0})
    with pytest.warns(UserWarning, match="parts of the solid"):
        analysis = la.LimitAnalysis(_cell(island), {0: 1.0, 1: None})
    assert analysis.islands == 1
    load = analysis.strength({"22": 1.0})
    assert load.lower == pytest.approx(plain.lower, rel=1e-6)
    assert load.upper == pytest.approx(plain.upper, rel=1e-6)
    assert plain.lower == pytest.approx(0.25 * 2 / S3, rel=1e-6)
    cell = _cell(np.zeros((2, 2), dtype=int))
    with pytest.raises(ValueError, match="kind"):
        la.LimitAnalysis(cell, {0: 1.0}, kind="3d")
    with pytest.raises(ValueError, match="no criterion"):
        la.LimitAnalysis(cell, {1: 1.0})
    with pytest.raises(ValueError, match="plane stress"):
        la.LimitAnalysis(cell, {0: la.DruckerPrager(1.0, 0.1)}, kind="stress").strength({"11": 1.0})
    analysis = la.LimitAnalysis(cell, {0: 1.0})
    with pytest.raises(ValueError, match="components"):
        analysis.strength({"33": 1.0})
    with pytest.raises(ValueError, match="not zero"):
        analysis.strength({"11": 0.0})
    with pytest.raises(ValueError, match="free"):
        analysis.strength({"11": 1.0}, free=("11",))
    with pytest.raises(ValueError, match="pore"):
        la.LimitAnalysis(cell, {0: None})
    alone = _cell(np.pad(np.zeros((2, 2), dtype=int), 1, constant_values=1))
    with pytest.raises(ValueError, match="percolate"), pytest.warns(UserWarning):
        la.LimitAnalysis(alone, {0: 1.0, 1: None})
    with pytest.raises(ValueError, match="positive"):
        la.VonMises(0.0)


def test_cells_from_meshes():
    """A mesh of tetrahedra whose interior nodes are moved at random (its faces plane and
    matching): a homogeneous cell keeps its criterion on both bounds, through the classes
    of the nodes of opposite faces; the cell of a plate from a mesh of 10-node tetrahedra
    (their corners) its resultants."""
    from helpers import box_mesh

    mesh = box_mesh((3, 3, 3), upper=(1.0, 1.2, 0.9), perturb=0.2, seed=4)
    cell = la.LimitCell.from_mesh(mesh)
    assert cell.n_elements == len(mesh.elements) and len(cell.points) == 27
    analysis = la.LimitAnalysis(cell, {0: 2.0})
    for direction, exact in (({"22": 1.0}, 2.0), ({"31": 1.0}, 2 / S3)):
        load = analysis.strength(direction)
        assert load.lower == pytest.approx(exact, rel=1e-6)
        assert load.upper == pytest.approx(exact, rel=1e-6)
    h = 0.4
    plate = box_mesh((2, 2, 4), upper=(0.3, 0.3, h), order=2, periodic=False)
    cell = la.LimitCell.from_mesh(plate, periodic=(True, True, False))
    analysis = la.LimitAnalysis(cell, {0: 2.0})
    for name, exact in (("N11", 2.0 * h), ("M11", 2.0 * h * h / 4)):
        load = analysis.strength({name: 1.0})
        assert load.lower == pytest.approx(exact, rel=1e-6)
        assert load.upper == pytest.approx(exact, rel=1e-6)


def test_plane_frames_against_their_closed_forms():
    """Frames of walls (rectangular sections, the domain (N/Np)² + |M|/Mp <= 1 exact):
    the regular honeycomb of thin walls at Gibson & Ashby's (2/3) (t/l)² s in either
    direction, just below it (its inclined walls also stretch), and at half its relative
    density in isotropic tension; the square lattice at half its relative density along
    its walls; the triangular and Kagome lattices at a third of theirs, pin-jointed, and
    a little above with their rigid joints."""
    from morphogen.homogenization.frames import Frame

    t = 0.01
    honeycomb = Frame.lattice_of("honeycomb", cells=(1, 1), elements=1, thickness=t)
    analysis = la.FrameLimitAnalysis(honeycomb, 1.0)
    ashby = 2.0 / 3.0 * t * t
    for name in ("11", "22"):
        load = analysis.strength({name: 1.0})
        assert load.lower == load.upper
        assert ashby * (1 - 2e-4) < load.lower < ashby
    rho = _density(honeycomb)
    load = analysis.strength({"11": 1.0, "22": 1.0})
    assert load.lower == pytest.approx(rho / 2, rel=1e-6)
    square = Frame.lattice_of("square", cells=(1, 1), elements=1, thickness=t)
    load = la.FrameLimitAnalysis(square, 1.0).strength({"11": 1.0})
    assert load.lower == pytest.approx(_density(square) / 2, rel=1e-6)
    for kind in ("triangular", "kagome"):
        frame = Frame.lattice_of(kind, cells=(1, 1), elements=1, thickness=t)
        load = la.FrameLimitAnalysis(frame, 1.0).strength({"11": 1.0})
        third = _density(frame) / 3
        assert third * (1 - 1e-6) < load.lower < 1.01 * third


def _density(frame) -> float:
    lengths = np.linalg.norm(frame.vectors(), axis=1)
    return float(np.sum(frame.area * lengths) / abs(np.linalg.det(frame.lattice)))


def test_space_frames_against_their_closed_forms():
    """Frames of circular struts in space, their domain of N and |M| bracketed by polygons
    and the torque joined to it: the cubic lattice at a third of its relative density along
    its struts and at 2 Mp / l³ in shear (its struts bent between hinges at their ends); the
    octet truss at a third of its relative density along a cube axis (Deshpande, Fleck &
    Ashby 2001); the Kelvin cell, bending and twisting its struts in tension, bracketed
    within 1 %; the polygons of the disk inside and outside its exact boundary."""
    from morphogen.homogenization.frames import SpaceFrame

    r = 0.02
    cubic = SpaceFrame.lattice_of("cubic", radius=r, elements=1)
    analysis = la.FrameLimitAnalysis(cubic, 1.0)
    load = analysis.strength({"11": 1.0})
    assert load.lower == pytest.approx(cubic.relative_density() / 3, rel=1e-6)
    assert load.upper == pytest.approx(cubic.relative_density() / 3, rel=1e-6)
    load = analysis.strength({"12": 1.0})
    assert load.lower == pytest.approx(2 * 4 / 3 * r**3, rel=1e-5)
    assert load.upper == pytest.approx(2 * 4 / 3 * r**3, rel=1e-5)
    octet = SpaceFrame.lattice_of("octet", radius=r, elements=1)
    load = la.FrameLimitAnalysis(octet, 1.0).strength({"11": 1.0})
    assert load.lower == pytest.approx(octet.relative_density() / 3, rel=1e-6)
    assert load.upper == pytest.approx(octet.relative_density() / 3, rel=1e-6)
    kelvin = SpaceFrame.lattice_of("kelvin", radius=r, elements=1)
    load = la.FrameLimitAnalysis(kelvin, 1.0).strength({"11": 1.0})
    assert load.lower <= load.upper and load.gap < 1e-2
    inner, outer = la.disk_interaction(24)
    c = np.linspace(-1, 1, 101)
    n = (2 * (np.arccos(c) - c * np.sqrt(1 - c * c)) - np.pi) / np.pi
    m = (1 - c * c) ** 1.5
    for a, b, cc in outer:  # every point of the boundary inside the outer polygon
        assert np.all(a * n + b * m <= cc + 1e-12)
    assert all(cc > 0 for _, _, cc in inner)  # the centre inside the inner polygon


# the lengths (millimetres) and the stresses (MPa) of the parts below times these: the same
# parts in other units, and parts a thousand times smaller or a million times larger in m-N-Pa
UNITS = {
    "mm-N-MPa": (1.0, 1.0),
    "um-uN-MPa": (1e3, 1.0),
    "m-N-Pa": (1e-3, 1e6),
    "m-N-Pa-micrometres": (1e-6, 1e6),
    "m-N-Pa-kilometres": (1e3, 1e6),
}


@pytest.mark.parametrize("units", UNITS)
def test_the_limits_of_cells_in_any_unit(units):
    """The bounds do not depend on the units of the lengths, of the strengths and of the
    direction (1, the strength, 1e-6): homogeneous cells (von Mises's criterion in plane
    strain, plane stress and space, Drucker and Prager's), a laminate, a square pore whose
    static bound is the net section of its ligaments, and a mean pressure without limit."""
    length, stress = UNITS[units]
    s, alpha = 250.0 * stress, 0.2
    box = (3.0 * length, 2.0 * length)
    dense = _cell(np.zeros((2, 2), dtype=int), size=box)
    cube = _cell(np.zeros((1, 1, 2), dtype=int), size=2.0 * length)
    layers = np.zeros((2, 4), dtype=int)
    layers[:, 3] = 1
    pore = np.zeros((8, 8), dtype=int)
    pore[2:6, 2:6] = 1
    strain = la.LimitAnalysis(dense, {0: s})
    porous = la.LimitAnalysis(_cell(pore, size=2.0 * length), {0: s, 1: None})
    cases = [
        (strain, {"11": 1.0}, 2 / S3 * s, 1e-6),
        (la.LimitAnalysis(dense, {0: s}, kind="stress"), {"11": 1.0, "22": 1.0}, s, 1e-6),
        (la.LimitAnalysis(cube, {0: s}), {"23": 1.0}, s / S3, 1e-6),
        (la.LimitAnalysis(cube, {0: la.DruckerPrager(s, alpha)}), {"11": -1.0},
         s / (1 / S3 - alpha), 1e-6),
        (la.LimitAnalysis(_cell(layers, size=box), {0: s, 1: 3.0 * s}), {"22": 1.0},
         2 / S3 * (0.75 * s + 0.25 * 3.0 * s), 1e-6),
        (porous, {"11": 1.0}, 0.5 * 2 / S3 * s, 0.03),
    ]  # fmt: skip
    for analysis, direction, exact, width in cases:
        for size in (1.0, s, 1e-6):
            load = analysis.strength({name: size * v for name, v in direction.items()})
            assert load.lower * size == pytest.approx(exact, rel=1e-5)
            assert exact * (1 - 1e-6) < load.upper * size < exact * (1 + width)
            assert all(report["converged"] for report in load.info.values())
    load = strain.strength({"11": s, "22": s})
    assert load.lower == math.inf and load.upper == math.inf


@pytest.mark.parametrize("units", UNITS)
def test_the_limits_of_plates_in_any_unit(units):
    """The resultants of a homogeneous plate, forces and moments per unit length of different
    dimensions: s h, s h/sqrt 3 and s h²/4 alone, ``n² + m = 1`` together (``n = N/(s h)``, ``m =
    4 M/(s h²)``), the neutral plane on a face of the mesh; the dissipation of a stretching
    ``E`` with a curvature ``K``, 2/sqrt 3 s (K h²/4 + E²/K); the domain in the plane of a force
    and a moment, its rays spread over it whatever the unit."""
    length, stress = UNITS[units]
    s, h = 250.0 * stress, 0.5 * length
    cell = _cell(np.zeros((1, 1, 4), dtype=int), size=(0.4 * length, 0.4 * length, h),
                 periodic=(True, True, False))  # fmt: skip
    plate = la.LimitAnalysis(cell, {0: s})
    cases = [({"N11": 1.0}, s * h), ({"N12": 1.0}, s * h / S3), ({"M11": 1.0}, s * h * h / 4),
             ({"N11": s * h / 2, "M11": 3 / 4 * s * h * h / 4}, 1.0)]  # fmt: skip
    for direction, exact in cases:
        for size in (1.0, s, 1e-6):
            load = plate.strength({name: size * v for name, v in direction.items()})
            assert load.lower * size == pytest.approx(exact, rel=1e-6)
            assert load.upper * size == pytest.approx(exact, rel=1e-6)
            assert load.direction @ load.rate == pytest.approx(1.0, rel=1e-9)
    curvature = 0.3 / length
    stretch = curvature * h / 4
    exact = 2 / S3 * s * (curvature * h * h / 4 + stretch**2 / curvature)
    for value in plate.support({"N11": stretch, "M11": curvature}):
        assert value == pytest.approx(exact, rel=1e-6)
    domain = plate.domain(("N11", "M11"), points=6)
    for bound, outside in ((domain.lower, -1.0), (domain.upper, 1.0)):
        n, m = bound[:, 0] / (s * h), bound[:, 1] / (s * h * h / 4)
        assert np.all(outside * (n * n + np.abs(m) - 1.0) > -1e-6)
        assert np.allclose(n * n + np.abs(m), 1.0, atol=0.1)
        assert np.all(np.abs(n) > 0.1)


@pytest.mark.parametrize("units", UNITS)
def test_the_limits_of_frames_in_any_unit(units):
    """Frames of slender struts (a thousandth of their length), whose areas and plastic moments
    scale otherwise than their lengths: a square lattice of walls carries s t/l along its walls
    and 2 Mp/l² in shear (``Mp = s t²/4``), a cubic lattice of rods s pi r²/l² and 2 Mp/l³ (``Mp =
    4 s r³/3``), its struts at their plastic forces and moments."""
    from morphogen.homogenization.frames import Frame, SpaceFrame

    length, stress = UNITS[units]
    s, period, t, r = 250.0 * stress, 2.0 * length, 0.002 * length, 0.002 * length
    walls = Frame.lattice_of("square", cells=(1, 1), elements=1, length=period, thickness=t)
    rods = SpaceFrame.lattice_of("cubic", size=period, radius=r / period, elements=1)
    plane, space = la.FrameLimitAnalysis(walls, s), la.FrameLimitAnalysis(rods, s)
    axial, moment = s * np.pi * r**2, 4 / 3 * s * r**3
    cases = [(plane, "11", s * t / period), (plane, "12", s * t**2 / (2 * period**2)),
             (space, "11", axial / period**2), (space, "12", 2 * moment / period**3)]  # fmt: skip
    for analysis, name, exact in cases:
        for size in (1.0, s, 1e-6):
            load = analysis.strength({name: size})
            assert load.lower * size == pytest.approx(exact, rel=1e-6)
            assert load.upper * size == pytest.approx(exact, rel=1e-6)
            assert load.stress[analysis.names.index(name)] == pytest.approx(exact, rel=1e-6)
    forces = space.strength({"11": s}).fields["forces"]  # (N, V1, V2, then the moments)
    assert np.abs(forces[:, 0]).max() == pytest.approx(axial, rel=1e-6)
    forces = space.strength({"12": s}).fields["forces"]
    assert np.abs(forces[:, 3:]).max() == pytest.approx(moment, rel=1e-6)


def test_the_solver_receives_the_same_program_in_any_unit(monkeypatch):
    """The programs of a cell of two criteria and a pore, of a plate and of frames: the same
    numbers to the round-off in every system of units and along directions of any size."""
    from morphogen.homogenization.frames import Frame, SpaceFrame

    programs = []

    def record(self, q, a, b, *args):
        programs.append((q, a, b))
        return np.zeros(len(q)), "not solved", math.nan, math.nan, {}

    for analysis in (la.LimitAnalysis, la.FrameLimitAnalysis):
        monkeypatch.setattr(analysis, "_solve", record)
    image, wall = np.zeros((4, 4), dtype=int), np.zeros((2, 2, 4), dtype=int)
    image[1:3, 1:3], image[0, 0], wall[0, 0, 1:3] = 1, 2, 1

    def write(length, s, size):  # along directions of this size
        programs.clear()
        cell, h = _cell(image, size=(3.0 * length, 2.0 * length)), 0.5 * length
        plane = la.LimitAnalysis(cell, {0: s, 1: None, 2: la.DruckerPrager(0.4 * s, 0.1)})
        plane.strength({"11": size, "12": 0.3 * size}, free=("22",))
        cell = _cell(wall, size=(h, 2.0 * h, h), periodic=(True, True, False))
        plate = la.LimitAnalysis(cell, {0: s, 1: 0.4 * s}, zr=0.2 * h)
        plate.strength({"N11": size, "M12": 0.1 * h * size})
        plate.support({"N11": size, "M11": 2.0 * size / h})
        walls = Frame.lattice_of("honeycomb", cells=(1, 1), elements=1, length=length,
                                 thickness=0.05 * length)  # fmt: skip
        rods = SpaceFrame.lattice_of("kelvin", size=length, radius=0.03, elements=1)
        for frame in (walls, rods):
            la.FrameLimitAnalysis(frame, s).strength({"11": size, "12": 0.2 * size})
        return list(programs)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # nothing is solved
        reference = write(1.0, 250.0, 1.0)
        for length, stress in UNITS.values():
            for size in (1.0, 250.0 * stress, 1e-6):
                written = write(length, 250.0 * stress, size)
                for (q, a, b), (q0, a0, b0) in zip(written, reference, strict=True):
                    assert np.abs(q - q0).max() < 1e-13 and np.abs(b - b0).max() < 1e-13
                    assert abs(a - a0).max() < 1e-13 * abs(a0).max()


@pytest.mark.parametrize("units", UNITS)
def test_the_fields_come_back_in_the_units_given(units):
    """A laminate in shear, its weak layers alone flowing: the shear stress ``s/sqrt 3``, the
    rate ``1/S12`` of a power of 1, and the velocity across the strong layers, which do not
    shear, the rate times their height. In plane stress, the dissipation of rates of any
    size, and a component left free, whose stress is found and whose rate is zero."""
    length, stress = UNITS[units]
    s, height = 250.0 * stress, 2.0 * length
    layers = np.zeros((2, 4), dtype=int)
    layers[:, 3] = 1
    laminate = la.LimitAnalysis(_cell(layers, size=(length, height)), {0: s, 1: 3.0 * s})
    shear = 0.8 * s
    load = laminate.strength({"12": shear})
    assert load.lower == pytest.approx(s / S3 / shear, rel=1e-6)
    assert load.stress[2] == pytest.approx(s / S3, rel=1e-6)
    assert load.rate[2] == pytest.approx(1.0 / shear, rel=1e-6)
    assert np.ptp(load.fields["kinematic"]) == pytest.approx(0.25 * height / shear, rel=1e-4)
    stresses = load.fields["static"].reshape(-1, 4)  # s11, s22, s12, s33 at each vertex
    assert np.abs(stresses[:, 2]).max() == pytest.approx(s / S3, rel=1e-4)
    dense = la.LimitAnalysis(_cell(np.zeros((2, 2), dtype=int), size=length), {0: s}, kind="stress")
    for size in (1.0, 1e-8, 1e5):
        exact = 2 / S3 * s * size * math.sqrt(1.0 + 0.09 + 0.3 + 0.04)
        for value in dense.support(np.array([1.0, 0.3, 0.4]) * size):
            assert value == pytest.approx(exact, rel=1e-6)
    load = dense.strength({"11": s}, free=("22",))
    assert load.lower == pytest.approx(2 / S3, rel=1e-6)
    assert load.stress[1] == pytest.approx(s / S3, rel=1e-4)
    assert abs(load.rate[1]) < 1e-9 * abs(load.rate[0])


def _told(call):
    """The result of ``call()`` and the texts of its warnings."""
    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("always")
        result = call()
    return result, [str(w.message) for w in told]


def test_a_program_stopped_short_of_its_optimum():
    """The solver stopped early: its field, made admissible, gives a bound still, on its side
    of the exact limit and within the gap reported, with a warning if it is far from the
    best; the outer program of a frame gives none."""
    from morphogen.homogenization.frames import SpaceFrame

    cell, exact = _cell(np.zeros((2, 2), dtype=int)), 2 / S3
    short = "short of its optimum: its bound holds"
    for iterations in (2, 3, 200):
        analysis = la.LimitAnalysis(cell, {0: 1.0}, max_iter=iterations)
        load, told = _told(lambda analysis=analysis: analysis.strength({"11": 1.0}))
        assert load.lower <= exact * (1 + 1e-6) and load.upper >= exact * (1 - 1e-6)
        for bound, report in ((load.lower, "static"), (load.upper, "kinematic")):
            gap = load.info[report]["gap"]
            assert abs(bound - exact) <= gap * max(bound, exact) + 1e-6
            assert load.info[report]["converged"] == (gap <= 1e-2)
            warned = any(report in text and short in text for text in told)
            assert warned == (gap > 1e-2 and load.gap > 1e-2)
    assert load.lower == pytest.approx(exact, rel=1e-6)
    assert load.upper == pytest.approx(exact, rel=1e-6)
    rods = SpaceFrame.lattice_of("cubic", radius=0.02, elements=1)
    analysis = la.FrameLimitAnalysis(rods, 1.0, max_iter=1)
    load, told = _told(lambda: analysis.strength({"12": 1.0}))
    assert load.lower <= 2 * 4 / 3 * 0.02**3 and math.isnan(load.upper)
    assert short in told[0] and "no bound from above" in told[1]


def test_a_field_off_its_equations_is_made_admissible():
    """Stresses and velocities off their equations and beyond their criteria by up to a tenth
    (the solver stops at its tolerance, sometimes far short of it): the bounds of the fields
    made admissible hold, each within what was added; the exact limit of the exact fields."""
    rng = np.random.default_rng(3)
    analysis = la.LimitAnalysis(_cell(np.zeros((3, 3), dtype=int)), {0: 1.0})
    exact, solve = 2 / S3, la.LimitAnalysis._solve
    for size in (0.0, 1e-7, 1e-4, 0.1):

        def disturbed(self, q, a, b, n_zero, n_lin, dims, finish, *others, size=size):
            def finish_disturbed(x, program):
                return finish(x + size * rng.normal(size=len(x)), program)

            return solve(self, q, a, b, n_zero, n_lin, dims, finish_disturbed, *others)

        analysis._solve = disturbed.__get__(analysis)
        load, _ = _told(lambda: analysis.strength({"11": 1.0, "12": 0.2}))
        assert load.info["static"]["feasible"] and load.info["kinematic"]["feasible"]
        limit = exact / math.sqrt(1 + 4 * 0.2**2)
        assert limit * (1 - 20 * size - 1e-6) < load.lower < limit * (1 + 1e-7)
        assert limit * (1 - 1e-7) < load.upper < limit * (1 + 40 * size + 1e-6)


def test_two_composites_on_which_the_solver_stalls():
    """Ordinary cells in plane stress whose static program ends with a field about 1e-6 off its
    equations: the field is made admissible, its bound the one of a finer tolerance (1.175175
    and 2.111085, the bracket of the first; that of the second)."""
    first = ["11111110", "01000001", "10000111", "01000010", "01100110", "10110110", "10011111",
             "00101100"]  # fmt: skip
    analysis = la.LimitAnalysis(_cell([list(map(int, row)) for row in first]), {0: 1.0, 1: 10.0},
                                kind="stress")  # fmt: skip
    for size in (-0.5, -1.0, -2.5):
        load, told = _told(lambda size=size: analysis.strength({"11": size}))
        assert load.lower * -size == pytest.approx(1.175175, rel=1e-6)
        assert load.upper * -size == pytest.approx(2.111085, rel=1e-6)
        assert not told


def test_directions_near_a_mean_pressure():
    """The limit of a dense cell in plane strain grows without bound as the direction nears a
    mean pressure: the static field, whose mean stress is then up to 1e6 times its strength,
    satisfies its equations all the same, and its bound stays below the exact limit."""
    analysis = la.LimitAnalysis(_cell(np.zeros((5, 5), dtype=int)), {0: 1.0})
    for shift in (1e-2, 1e-4, 1e-6, 1e-7):
        exact = 2 / S3 / (2 * shift)
        load, _ = _told(lambda shift=shift: analysis.strength([1 + shift, 1 - shift, 0.0]))
        assert exact * (1 - 1e-3) < load.lower < exact * (1 + 1e-7)
        assert load.info["static"]["residuals"]["equalities"] < 1e-6


def _thin_walls(t: float, across: int = 4, along: int = 24):
    """The mesh (triangles) of a square lattice of walls of thickness ``t``, ``across``
    elements through them, ``along`` them finer near the joints."""
    from types import SimpleNamespace

    u = 0.5 - 0.5 * np.cos(np.pi * np.arange(1, along + 1) / along)
    x = np.r_[np.linspace(0, t, across + 1), t + (1 - t) * u]
    m = len(x) - 1
    index = np.arange((m + 1) ** 2).reshape(m + 1, m + 1)
    points = np.stack(np.meshgrid(x, x, indexing="ij"), -1).reshape(-1, 2)
    i, j = np.indices((m, m)).reshape(2, -1)
    i, j = i[(i < across) | (j < across)], j[(i < across) | (j < across)]
    corners = [index[i, j], index[i + 1, j], index[i + 1, j + 1], index[i, j + 1]]
    centre = len(points) + np.arange(len(i))
    points = np.concatenate([points, (points[corners[0]] + points[corners[2]]) / 2])
    triangles = [np.column_stack([corners[k], corners[(k + 1) % 4], centre]) for k in range(4)]
    used, triangles = np.unique(np.concatenate(triangles), return_inverse=True)
    triangles = triangles.reshape(-1, 3)
    return SimpleNamespace(nodes=points[used], elements=triangles, lower=np.zeros(2),
                           upper=np.ones(2), phase=np.zeros(len(triangles), int))  # fmt: skip


@pytest.mark.parametrize(("t", "along"), [(0.0025, 24), (0.0025, 12)])
def test_the_shear_of_thin_walls(t, along):
    """A square lattice of walls of a thickness of 0.0025: a limit in shear of 3.6e-6 of their
    strength (2/sqrt 3 t²/2 for thin walls), far below the tolerances of the solver in the
    units of the strength, found in units of its size; both bounds near their best (they were
    0.24 and 5.6 times the exact value in place of 0.69 and 1.005)."""
    exact = 2 / S3 * t**2 / 2
    analysis = la.LimitAnalysis(la.LimitCell.from_mesh(_thin_walls(t, along=along)), {0: 1.0})
    load, told = _told(lambda: analysis.strength({"12": 1.0}))
    assert 0.65 * exact < load.lower < exact * (1 + t)
    assert exact * (1 - t) < load.upper < 1.02 * exact
    assert not told


def test_struts_cut_into_many_elements():
    """The limit of a frame does not depend on the elements of its struts (without loads along
    them): a cubic lattice in shear, ``2 Mp/l³``, and a Kelvin lattice along a direction of
    every component, whose bound from above came out as zero at five elements per strut."""
    from morphogen.homogenization.frames import SpaceFrame

    r = 0.03
    for elements in (1, 10, 100):
        frame = SpaceFrame.lattice_of("cubic", radius=r, elements=elements)
        load = la.FrameLimitAnalysis(frame, 1.0).strength({"12": 1.0})
        assert [load.lower, load.upper] == pytest.approx([2 * 4 / 3 * r**3] * 2, rel=1e-6)
    found = []
    for elements in (1, 4, 5):
        frame = SpaceFrame.lattice_of("kelvin", radius=r, elements=elements)
        load = la.FrameLimitAnalysis(frame, 1.0).strength([-0.4, 0.3, 0.0, -0.2, -0.7, -0.3])
        found.append([load.lower, load.upper])
    assert np.allclose(found[1:], found[0], rtol=1e-4)
    assert found[0][0] < found[0][1] < 1.01 * found[0][0]


def test_directions_that_nothing_resists():
    """A cell of layers separated by a pore, a chain of struts: no strength across them, a
    limit of zero on both bounds, without a warning; the bounds are never below zero."""
    from morphogen.homogenization.frames import SpaceFrame

    layers = np.zeros((4, 4), dtype=int)
    layers[:, 2:] = 1
    for scale in (1.0, 1e8):
        for criterion in (scale, la.DruckerPrager(scale, 0.2)):
            analysis = la.LimitAnalysis(_cell(layers), {0: criterion, 1: None})
            load, told = _told(lambda analysis=analysis: analysis.strength({"22": 1.0}))
            assert 0 <= load.lower < 1e-9 * scale and 0 <= load.upper < 1e-9 * scale
            assert not told
    cubic = SpaceFrame.lattice_of("cubic", radius=0.03, elements=1)
    along = np.abs(cubic.vectors()[:, 0]) > 1e-9  # its struts along x alone: a chain
    names = ("beams", "shifts", "axial", "bending", "torsion", "polar", "area")
    chain = replace(cubic, **{name: getattr(cubic, name)[along] for name in names})
    analysis = la.FrameLimitAnalysis(chain, 1.0)
    assert analysis.strength({"11": 1.0}).lower == pytest.approx(math.pi * 0.03**2, rel=1e-6)
    load, told = _told(lambda: analysis.strength({"22": 1.0}))
    assert 0 <= load.lower < 1e-9 and 0 <= load.upper < 1e-9 and not told


def test_plates_hundreds_of_times_wider_than_thick():
    """The shear stresses across a plate of period ``L`` are of the order of ``h / L`` times the
    others, its velocities of the order of ``L`` times its rates: the programs are written on these
    scales. A plate with holes whose elements carry nothing along a direction has no lower bound
    above zero; a sound one 1300 times wider than thick has the bounds of the same plate ten times
    narrower, without a warning, and its lower one still holds ten times wider."""

    def analysis(image, size, strengths):
        cell = la.LimitCell.from_image(np.array(image), size=size, periodic=(True, True, False))
        return la.LimitAnalysis(cell, strengths)

    s = {"N11": -0.6, "N12": -0.9, "M22": 0.8, "M12": -0.2}
    holes = analysis([[[0, 1], [0, 1]], [[1, 0], [0, 0]]], (650.0, 840.0, 1.0), {0: 1.0, 1: None})
    load, told = _told(lambda: holes.strength(s))
    assert 0 <= load.lower < 1e-6 and load.upper > 0.1
    assert load.info["static"]["converged"] or any("static" in text for text in told)

    image = [[[0, 1], [0, 0], [0, 1]], [[1, 0], [1, 0], [0, 0]], [[0, 0], [0, 0], [0, 0]]]
    s = {"N11": -0.7, "N12": -0.2, "M11": -0.1, "M22": -0.7, "M12": -0.6}

    def limits(f, bounds="both"):  # of the sound plate, f times wider
        plate = analysis(image, (92 * f, 130 * f, 1.0), {0: 1.0, 1: 0.24})
        return _told(lambda: plate.strength(s, bounds=bounds))

    (narrow, _), (wide, told), (wider, more) = limits(1), limits(10), limits(100, "static")
    assert not told and not more
    assert [wide.lower, wider.lower] == pytest.approx([narrow.lower] * 2, rel=1e-3)
    assert wide.upper == pytest.approx(narrow.upper, rel=1e-3)
    assert narrow.lower < narrow.upper


def test_the_dissipation_without_bound_and_its_arguments():
    """A rate of constant volume of Drucker and Prager's criterion, whose flow dilates: an
    infinite dissipation, its static bound infinite or, where the solver stops at a large
    number, told; its arguments refused by name as those of ``strength``."""
    cube = _cell(np.zeros((2, 2, 2), dtype=int))
    analysis = la.LimitAnalysis(cube, {0: la.DruckerPrager(1.0, 0.2)})
    for rate in ([1, -1, 0, 0, 0, 0], [2, -1, -1, 0, 0, 0], [0, 0, 0, 0, 0, 1]):
        (lower, upper), told = _told(lambda rate=rate: analysis.support(rate))
        assert upper == math.inf and lower > 1e3
        assert lower == math.inf or "short of its optimum" in told[0]
    for call, what in ((analysis.support, "rate"), (analysis.strength, "direction")):
        with pytest.raises(ValueError, match="'both', 'static' or 'kinematic', got 'upper'"):
            call({"11": 1.0}, bounds="upper")
        for wrong in (math.nan, math.inf):
            with pytest.raises(ValueError, match=f"{what}: finite numbers"):
                call({"11": 1.0, "12": wrong})
        with pytest.raises(ValueError, match=f"{what}: components among"):
            call({"11": 1.0, "xy": 1.0})
    for wrong in (math.nan, math.inf, -1.0):
        with pytest.raises(ValueError, match="finite positive strength"):
            la.VonMises(wrong)
        with pytest.raises(ValueError, match="both finite"):
            la.DruckerPrager(1.0, wrong)


@pytest.mark.slow
def test_a_porous_cell_against_the_paths_of_its_plastic_flow():
    """A cubic pore of an eighth of a cell of voxels: the macroscopic flow stress of the
    elastic and perfectly plastic matrix along a path of the FFT solver of voxels (its
    trilinear elements, B-bar: another discretization) lies between the two bounds, in
    tension (its other stresses zero) and under a mean strain."""
    from morphogen.homogenization.behaviours import Plasticity
    from morphogen.homogenization.fft_nonlinear import NonlinearFFTProblem
    from morphogen.homogenization.materials import Material
    from morphogen.image import VoxelImage

    image = np.zeros((6, 6, 6), dtype=np.uint8)
    image[:3, :3, :3] = 1
    analysis = la.LimitAnalysis(_cell(image.astype(int)), {0: 1.0, 1: None})
    tension = analysis.strength({"11": 1.0})
    mean = analysis.strength({"11": 1.0, "22": 1.0, "33": 1.0})
    steel = Material(young=200.0, poisson=0.3, plasticity=Plasticity(yield_stress=1.0))
    problem = NonlinearFFTProblem(VoxelImage(image), {0: steel, 1: Material(void=True)})
    path = {"times": [0, 1], "increments": 12, "strain": {"11": 0.03},
            "stress": {"22": 0, "33": 0, "23": 0, "31": 0, "12": 0}}  # fmt: skip
    flow = problem.run(path).stress[-1][0]
    assert tension.lower < flow < tension.upper
    path = {"times": [0, 1], "increments": 12, "strain": {"11": 0.03, "22": 0.03, "33": 0.03},
            "stress": {"23": 0, "31": 0, "12": 0}}  # fmt: skip
    flow = problem.run(path).stress[-1][:3].mean()
    assert mean.lower < flow < mean.upper
