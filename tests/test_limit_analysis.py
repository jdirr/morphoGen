"""Limit analysis of periodic cells: the static and kinematic bounds of their domains of
strength by second-order cone programs (morphogen.homogenization.limit_analysis, theory.md
§338 and §339), against the criteria of homogeneous cells, the exact strengths of
laminates and of layered plates, and the bracket that closes on porous cells."""

from __future__ import annotations

import math
import warnings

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
    assert loads[16]["11"].lower * (1 - 1e-6) <= lower <= upper <= loads[16]["11"].upper * 1.01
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


#: the length and the strength of the same cells in millimetres or micrometres and MPa, and
#: in metres and Pa when they are a millimetre or a micrometre wide
UNITS = [(1.0, 250.0), (1e3, 250.0), (1e-3, 250e6), (1e-6, 250e6)]


@pytest.mark.parametrize(("length", "s"), UNITS)
def test_dense_cells_and_plates_in_any_unit(length, s):
    """Along directions of 1, of the size of the strength and of 1e-6: a dense cell in plane
    strain, a plate under a force, a shear and a moment. The fields too: the strain rate of a
    unit power and the velocity across a bent plate, whose thickness thins by z K11 / 2, a
    range of h² K11 / 16. And the dissipation of rates of 1 and of 1e-8."""
    h = 0.4 * length
    dense = la.LimitAnalysis(_cell(np.zeros((2, 2), dtype=int), size=length), {0: s})
    slab = _cell(np.zeros((1, 1, 4), dtype=int), size=h, periodic=(True, True, False))
    plate = la.LimitAnalysis(slab, {0: s})
    cases = [(dense, "11", 2 / S3 * s), (plate, "N11", s * h), (plate, "N12", s * h / S3),
             (plate, "M11", s * h * h / 4)]  # fmt: skip
    for analysis, name, exact in cases:
        k = analysis.names.index(name)
        for size in (1.0, s, 1e-6):
            load = analysis.strength({name: size})
            assert load.direction[k] == size
            found = [load.lower * size, load.upper * size, load.stress[k]]
            assert found == pytest.approx([exact] * 3, rel=1e-6)
            assert load.rate[k] * size == pytest.approx(1.0, rel=1e-6)
        if name == "M11":
            across = np.r_[0.0, load.fields["kinematic"][2::3]]  # 0: the node held fixed
            assert np.ptp(across) * size == pytest.approx(h * h / 16, rel=1e-4)
    for rate in (1.0, 1e-8):
        exact = 2 / S3 * s * rate
        assert dense.support([rate, -rate, 0.0]) == pytest.approx([exact] * 2, rel=1e-6)
        assert plate.support({"M11": rate}) == pytest.approx([exact * h * h / 4] * 2, rel=1e-6)


@pytest.mark.parametrize(("length", "s"), UNITS)
def test_frames_in_any_unit(length, s):
    """A cubic lattice of rods in shear and a honeycomb of walls, their struts cut into one to
    four elements: hinges at their ends, of 4/3 r³ s and of t² s / 4, thus 8/3 (r/l)³ s and
    2/3 (t/l)² s; the moments and the forces given back are those of the hinges."""
    from morphogen.homogenization.frames import Frame, SpaceFrame

    r, t = 0.03 * length, 1e-3 * length
    rod, wall = 4 / 3 * r**3 * s, t * t / 4 * s
    for n in (1, 2, 4):
        cubic = SpaceFrame.lattice_of("cubic", size=length, radius=0.03, elements=n)
        walls = Frame.lattice_of("honeycomb", (1, 1), length=length, elements=n, thickness=t)
        for size in (1.0, s, 1e-6):
            load = la.FrameLimitAnalysis(cubic, s).strength({"12": size})
            found = np.array([load.lower * size, load.upper * size, load.stress[5]])
            assert found == pytest.approx([2 * rod / length**3] * 3, rel=1e-6)
            forces = np.abs(load.fields["forces"])
            assert forces[:, 3:].max() == pytest.approx(rod, rel=1e-5)
            assert forces[:, :3].max() == pytest.approx(2 * rod / length, rel=1e-5)
            load = la.FrameLimitAnalysis(walls, s).strength({"22": size})
            assert load.lower * size == pytest.approx(8 / 3 * wall / length**2, rel=1e-6)
            assert np.abs(load.fields["forces"][:, 1:]).max() == pytest.approx(wall, rel=1e-5)


def test_the_fields_of_porous_cells_in_any_unit():
    """A square pore and a cubic one, in materials of von Mises and of Drucker and Prager: the
    bounds, the strain rates and the velocities are those of a cell of period 1 and of
    strength 1 along a direction of 1, converted; the static bound of the first is the net
    section of its ligaments."""
    square, cube = np.zeros((4, 4), dtype=int), np.zeros((2, 2, 2), dtype=int)
    square[1:3, 1:3] = cube[0, 0, 0] = 1

    def loads(length, s, size):
        for image, law in ((square, s), (square, la.DruckerPrager(s, 0.1)), (cube, s)):
            analysis = la.LimitAnalysis(_cell(image, size=length), {0: law, 1: None})
            yield analysis.strength({"11": size})

    units = list(loads(1.0, 1.0, 1.0))
    assert units[0].lower == pytest.approx(1 / S3, rel=1e-6)
    for (length, s), size in zip(UNITS, (1e-6, 1.0, 250e6, 250e6), strict=True):
        for load, unit in zip(loads(length, s, size), units, strict=True):
            found = np.array([load.lower, load.upper]) * size / s
            assert found == pytest.approx([unit.lower, unit.upper], rel=1e-6)
            assert np.allclose(load.rate * size, unit.rate, atol=1e-4)
            velocity = load.fields["kinematic"] * size / length
            assert np.allclose(velocity, unit.fields["kinematic"], atol=1e-4)


def test_limits_far_below_the_largest_strength():
    """Stresses are relative to the largest strength, and the tolerances of the solver are
    absolute: thin rods in shear, 8/3 (r/l)³ s, also when those along the third axis, which
    bear nothing, are a million times as strong; a weak layer between strong ones, sheared.
    Where it is too weak for the solver, the static bound stays below its strength."""
    from morphogen.homogenization.frames import SpaceFrame

    for radius, third in ((1e-3, 1.0), (1e-4, 1.0), (0.03, 1e6)):
        frame = SpaceFrame.lattice_of("cubic", radius=radius, elements=1)
        strength = np.where(np.abs(frame.vectors()[:, 2]) > 0.5, third, 1.0)
        load = la.FrameLimitAnalysis(frame, strength).strength({"12": 1.0})
        assert [load.lower, load.upper] == pytest.approx([8 / 3 * radius**3] * 2, rel=1e-5)
    cell, found = _cell(np.arange(8).reshape(2, 2, 2) % 2), []
    for weak in (1e-5, 1e-7):
        analysis = la.LimitAnalysis(cell, {0: weak, 1: 1.0})
        with pytest.warns(RuntimeWarning, match="times apart"):
            load = analysis.strength({"31": 1.0}, bounds="static")
        found.append(load.lower / (weak / S3))
    assert found[0] == pytest.approx(1.0, rel=1e-4)
    assert found[1] < 1.0 + 1e-4


@pytest.mark.parametrize(("n", "wide", "weak"), [(8, 2, 1e-3), (16, 4, 1e-4), (16, 12, 1e-3)])
def test_a_matrix_much_weaker_than_its_inclusions(n, wide, weak):
    """Strong squares in a weak matrix, in tension and under a stretch 1 along x and -1 along y
    (the mean pressure is free): squares ten times as strong are already rigid, and both bounds
    over the strength of the matrix are those found there. Squares a quarter of the period wide
    leave straight bands of matrix at 45 degrees: 2/sqrt 3, that of the matrix alone."""
    image = np.zeros((n, n), dtype=int)
    image[2 : 2 + wide, 2 : 2 + wide] = 1
    ten = la.LimitAnalysis(_cell(image), {0: 0.1, 1: 1.0}).strength({"11": 1.0})
    exact = [10 * weak * ten.lower, 10 * weak * ten.upper]
    if n == 4 * wide:
        assert exact == pytest.approx([2 / S3 * weak] * 2, rel=1e-4)
    analysis = la.LimitAnalysis(_cell(image), {0: weak, 1: 1.0})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load = analysis.strength({"11": 1.0})
        assert [load.lower, load.upper] == pytest.approx(exact, rel=1e-2)
        assert analysis.support([1.0, -1.0, 0.0]) == pytest.approx(exact, rel=1e-2)


@pytest.mark.parametrize(("n", "weak"), [(8, 1e-5), (4, 1e-6)])
def test_layers_of_strengths_too_far_apart(n, weak):
    """Weak and strong layers sheared along them: the exact limit is that of the weak ones,
    1/sqrt 3, each bound with the report and the fields of the program that gives it. A warning
    of each call, the only one, says that the bounds may be far from the limit."""
    image = np.zeros((n, n), dtype=int)
    image[:, n // 2 :] = 1
    analysis = la.LimitAnalysis(_cell(image), {0: weak, 1: 1.0})
    with pytest.warns(RuntimeWarning, match="times apart") as told:
        load = analysis.strength({"12": 1.0})
        found = [load.lower, load.upper, *analysis.support({"12": 1.0})]
    assert len(told) == 2
    assert found == pytest.approx([weak / S3] * 4, rel=1e-2)
    assert load.info["static"]["feasible"] and load.info["kinematic"]["feasible"]
    assert load.rate[2] == pytest.approx(1.0) and len(load.fields["kinematic"])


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
