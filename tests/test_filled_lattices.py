"""Plane lattices of walls filled with a soft solid (:mod:`morphogen.lattices.filled`,
docs/theory.md §496): the solid and the walls alone, their tangents, a wall in a solid in closed
form, paths."""

import numpy as np
import pytest

from morphogen._sparse import SymmetricFactors
from morphogen.lattices import (
    Fill,
    FilledLattice,
    NonlinearFrame,
    StayedLattice,
    StrutFrame,
    linear_buckling,
    platens,
    press,
)
from morphogen.lattices.filled import LAYERS, PLANES

E, NU = 3000.0, 0.35


def _column(height=20.0, thickness=0.8, depth=8.0, **kwargs):
    return StrutFrame([[0, 0, 0], [0, height, 0]], [[0, 1]], None, E, NU, 1.0,
                      flats=(thickness, depth), **kwargs)  # fmt: skip


def test_the_solid_at_small_strains():
    h = np.array([[[1e-6, 3e-7], [-2e-7, -5e-7]]])
    strain = 0.5 * (h[0] + h[0].T)
    for plane in PLANES:
        fill = Fill(2.0, 0.3, plane=plane)
        _, stress, tangent = fill.response(np.eye(2) + h)
        nu = 0.3 if plane == "stress" else 0.3 / 0.7
        young = 2.0 if plane == "stress" else 2.0 / (1.0 - 0.09)
        modulus = young / (1.0 - nu**2)
        expected = modulus * ((1.0 - nu) * strain + nu * np.trace(strain) * np.eye(2))
        assert stress[0] == pytest.approx(expected, rel=1e-5)
        assert np.einsum("iJkL,kL->iJ", tangent[0], h[0]) == pytest.approx(expected, rel=1e-5)


def test_the_solid_pulled_in_one_direction():
    """Free across the plane and in it: the two lateral stretches are the same, and the force is
    that of the compressible neo-Hookean bar."""
    fill = Fill(1.0, 0.3)
    lam, mu = fill.lame
    for stretch in (0.6, 1.7):
        side = 1.0
        for _ in range(60):  # μ (s² - 1) + λ ln(a s²) = 0, by Newton's method on s
            value = mu * (side**2 - 1.0) + lam * np.log(stretch * side**2)
            side -= value / (2.0 * mu * side + 2.0 * lam / side)
        f = np.diag([stretch, side])[None]
        _, stress, _ = fill.response(f)
        assert abs(stress[0, 1, 1]) < 1e-12
        assert stress[0, 0, 0] == pytest.approx(mu * (stretch - side**2 / stretch))
    assert fill.response(np.diag([1.0, -0.1])[None]) is None


@pytest.mark.parametrize("plane", PLANES)
@pytest.mark.parametrize("yielding", [False, True])
def test_forces_and_tangents_are_those_of_the_energy(plane, yielding):
    lattice = FilledLattice(StayedLattice(2, 1).frame(E), Fill(0.5, 0.3, plane=plane), size=5.0)
    rng = np.random.default_rng(0)
    u, way = 1e-2 * rng.normal(size=lattice.n_dofs), rng.normal(size=lattice.n_dofs)
    plastic = 1e-3 * rng.normal(size=(len(lattice.L0), LAYERS))
    law = (40.0, 300.0, plastic, np.abs(plastic)) if yielding else None
    step = 1e-7
    _, walls, fill, k = lattice.evaluate(u, law)
    ahead, back = (lattice.evaluate(u + s * step * way, law) for s in (1, -1))
    assert (ahead[0] - back[0]) / 2 / step == pytest.approx((walls + fill) @ way, rel=1e-5)
    change = (ahead[1] + ahead[2] - back[1] - back[2]) / 2 / step
    assert np.linalg.norm(change - k @ way) < 1e-3 * np.linalg.norm(change)
    assert abs(k - k.T).max() < 1e-12 * abs(k).max()


def test_the_triangles_follow_the_walls():
    frame = StayedLattice(3, 2).frame(E)
    lattice = FilledLattice(frame, Fill(0.5), outline="box")
    x, t = lattice.X, lattice.triangles
    a, b = x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]
    area = 0.5 * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    assert area.min() > 0.05 * lattice.size**2
    assert area.sum() == pytest.approx(60.0 * 40.0)
    # each pair of beams is the side of a triangle on each side of the wall (one on the outline)
    sides = np.sort(np.stack([t[:, [0, 1, 3]], t[:, [1, 2, 4]], t[:, [2, 0, 5]]]).reshape(-1, 3))
    sides = {tuple(s) for s in sides.tolist()}
    for chain in lattice.chains:
        for k in range(0, len(chain) - 1, 2):
            assert tuple(sorted(chain[k : k + 3].tolist())) in sides
    walls, fill = FilledLattice(frame, Fill(0.5, density=0.1), outline="box").masses()
    assert walls == pytest.approx(frame.volume())
    assert fill == pytest.approx(0.1 * (60.0 * 40.0 * 8.0 - frame.volume()))
    # the convex hull cuts the corners, a polygon goes around
    hull = FilledLattice(frame, Fill(0.5))
    wide = [[-5.0, 0.0], [65.0, 0.0], [70.0, 20.0], [65.0, 40.0], [-5.0, 40.0]]
    wide = FilledLattice(frame, Fill(0.5), outline=wide)
    for mesh, expected in ((hull, 60.0 * 40.0 - 4 * 50.0), (wide, 60 * 40 + 200.0 + 300.0)):
        p = mesh.X[mesh.triangles[:, :3]]
        a, b = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
        assert 0.5 * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() == pytest.approx(expected)


@pytest.mark.parametrize("plane", PLANES)
def test_a_wall_in_a_solid_buckles_in_short_waves(plane):
    """A long stiff wall bonded on both sides to a deep soft solid: ``P(q) = E I q² + c / q``, ``c =
    8 μ (1 - ν) / (3 - 4 ν)`` per depth in plane strain, least at a wavelength of its own."""
    young, nu, t, w = 1.0, 0.2, 0.8, 8.0
    mu = young / 2.0 / (1.0 + nu)
    even = nu if plane == "strain" else nu / (1.0 + nu)
    c = 8.0 * mu * (1.0 - even) / (3.0 - 4.0 * even) * w
    bending = E * w * t**3 / 12.0
    q = (c / 2.0 / bending) ** (1.0 / 3.0)
    half = np.pi / q
    height, side = 7.0 * half, 2.5 * half
    around = [[-side, 0.0], [side, 0.0], [side, height], [-side, height]]
    lattice = FilledLattice(_column(height), Fill(young, nu, plane=plane), outline=around,
                            size=0.35 * half, shear="none")  # fmt: skip
    found = lattice.buckling(1)
    wall = found.loads[0] * (1.0 - found.fill_share)
    assert wall == pytest.approx(bending * q**2 + c / q, rel=5e-3)
    # seven half waves along the wall
    along = np.argsort(lattice.X[lattice.chains[0], 1])
    bow = found.modes[0][lattice.chains[0][along], 0]
    assert np.count_nonzero(np.diff(np.sign(bow[1:-1]))) == 6


def test_a_fill_stiff_in_shear_holds_columns_that_sway_together():
    """Columns without stays bow together: each cell of fill adds its shear modulus times its
    section (the sides of the lattice, which hold less, leave in the difference of two widths)."""
    loads = [FilledLattice(StayedLattice(n, 3, stay_depth=0.0).frame(E), fill, outline="box",
                           size=4.0).buckling(1).loads[0]
             for fill in (Fill(0.5, 0.2), None) for n in (3, 6)]  # fmt: skip
    held, bare = (loads[1] - loads[0]) / 3.0, (loads[3] - loads[2]) / 3.0
    assert held - bare == pytest.approx(0.5 / 2.4 * 20.0 * 8.0, rel=0.05)


def _in_space(frame, shift, shortening, **kwargs):
    """The same lattice pressed as a frame of space (docs/theory.md §350)."""
    model = NonlinearFrame(frame, 6, joints="none")
    model.imperfect([shift], float(np.abs(shift).max()))
    held, driven = model.components(platens(frame))
    return model.path(held, driven, shortening, tol=1e-6, **kwargs)


def test_without_a_fill_it_is_the_frame():
    frame = StayedLattice(2, 2).frame(E)
    lattice = FilledLattice(frame)
    found = press(frame, 0.6, steps=12)
    other = _in_space(frame, lattice.wavy(), 0.6, steps=12)
    at = np.array([0.1, 0.3, 0.6])
    assert found.force_at(at) == pytest.approx(np.interp(at, other.lam, other.force), rel=5e-3)
    assert found.peak == pytest.approx(other.force.max(), rel=5e-3)
    assert found.fill_force.max() == 0.0 and found.fill_share == 0.0
    linear = linear_buckling(frame, platens(frame), modes=1, joints="none", elements=6)
    load = -linear.reaction(frame.metadata["top"])[1] * linear.critical
    assert lattice.buckling(1).loads[0] == pytest.approx(load, rel=1e-4)


def test_the_path_stays_stable_through_a_sharp_peak():
    """Thin stays give way suddenly: every state is an equilibrium without a negative pivot, and the
    peak does not depend on the steps."""
    frame = StayedLattice(5, 3, stay_depth=0.8).frame(E)
    peaks = []
    for steps in (40, 100):
        path = press(frame, 0.5, steps=steps, grow=1.0)
        peaks.append(path.peak)
        lattice = path.lattice
        held = lattice._platens("pinned", "bonded")[0]
        for u in path.displacements[1::5]:
            _, walls, fill, k = lattice.evaluate(u)
            assert np.abs((walls + fill)[~held]).max() < 1e-4 * np.abs(walls).max()
            assert SymmetricFactors(k[~held][:, ~held]).negative == 0
    assert peaks[0] == pytest.approx(peaks[1], rel=0.02)


def test_a_filled_lattice_bears_more():
    frame = StayedLattice(2, 2, stay_depth=0.0).frame(E)
    bare = FilledLattice(frame).press(0.5, steps=10)
    lattice = FilledLattice(frame, Fill(0.5, 0.2), outline="box")
    filled = lattice.press(0.5, steps=10)
    assert filled.peak > 1.5 * bare.peak
    assert 0.0 < filled.fill_share < 0.1  # it holds the walls and bears little itself
    # the two parts make the force
    state = filled.displacements[-1]
    _, walls, fill, _ = filled.lattice.evaluate(state, tangent=False)
    _, drive = filled.lattice._platens("pinned", "bonded")
    assert filled.lattice._mean(walls + fill) == pytest.approx((walls + fill) @ drive, rel=1e-4)
    # the force is the slope of the energy along the path
    k = 6
    energies = [filled.lattice.evaluate(filled.displacements[j], tangent=False)[0]
                for j in (k - 1, k, k + 1)]  # fmt: skip
    s = filled.shortening[k - 1 : k + 2]
    slope = np.polyval(np.polyder(np.polyfit(s - s[1], energies, 2)), 0.0)
    assert slope == pytest.approx(filled.force[k], rel=0.02)
    # a fill that does not touch the platens holds the ends less
    loads = [lattice.buckling(1, fill_ends=ends).loads[0] for ends in ("none", "sliding", "bonded")]
    assert loads[0] < loads[1] <= loads[2] * (1 + 1e-9)
    assert filled.moved().shape == lattice.X.shape


def test_walls_that_yield():
    """A stocky wall yields at its strength and hardens; the moment of a section goes from its
    first yield to one and a half times as much."""
    lattice = FilledLattice(_column(1.0))  # (a longer one buckles as it yields)
    strength = 50.0
    still = np.zeros(lattice.X[: lattice.n_wall].shape)
    path = lattice.press(0.05, strength=strength, hardening=200.0, imperfection=still, steps=20,
                         ends="clamped")  # fmt: skip
    strain = path.shortening[-1]
    slope = E * 200.0 / (E + 200.0)
    expected = (strength + slope * (strain - strength / E)) * 0.8 * 8.0
    assert path.force[-1] == pytest.approx(expected, rel=1e-3)
    assert path.plastic[-1] == pytest.approx(strain - expected / 6.4 / E, rel=1e-3)
    none = np.zeros((len(lattice.L0), LAYERS))
    bent = np.full(len(lattice.L0), 50.0 * 2.0 * strength / E / 0.8)
    *_, moment, _ = lattice._section(0.0 * bent, bent, (strength, 0.0, none, none), False)
    assert moment == pytest.approx(strength * 8.0 * 0.8**2 / 4.0, rel=0.01)
    # unloaded, what was stretched beyond its yield keeps its strain
    plastic, total = lattice._flow(path.displacements[-1], strength, 0.0, none, none)
    assert plastic == pytest.approx(-(strain - strength / E), rel=1e-3)
    assert total == pytest.approx(-plastic)


def test_walls_that_break():
    frame = StayedLattice(1, 1).frame(E)
    kwargs = {"steps": 60, "rupture": 0.015}
    path = FilledLattice(frame).press(0.8, **kwargs)
    assert path.fractures and path.force[-1] < 0.5 * path.peak
    first = path.fractures[0][0]
    other = _in_space(frame, FilledLattice(frame).wavy(), 0.8, **kwargs)
    assert first == pytest.approx(other.info["fractures"][0]["lam"], rel=0.1)
    filled = FilledLattice(frame, Fill(0.5, 0.2), outline="box").press(0.8, **kwargs)
    assert filled.peak > path.peak and filled.force[-1] > path.force[-1]
    assert filled.first_peak <= filled.peak


@pytest.mark.parametrize(
    "kwargs, match",
    [({"young": 0.0}, "positive Young"), ({"poisson": 0.5}, "Poisson"), ({"plane": "x"}, "plane"),
     ({"density": -1.0}, "density")],
)  # fmt: skip
def test_what_a_fill_refuses(kwargs, match):
    with pytest.raises(ValueError, match=match):
        Fill(**{"young": 1.0, **kwargs})


def test_what_a_filled_lattice_refuses():
    frame, fill = StayedLattice(1, 1).frame(E), Fill(0.5)
    round_ = StrutFrame([[0, 0, 0], [0, 9, 0]], [[0, 1]], 0.5, E, NU, 1.0)
    bad = [
        ((round_, fill), {}, "flat struts"),
        ((_column(across=(1.0, 0.0, 0.0)), fill), {}, "along z"),
        ((frame, fill), {"outline": "round"}, "outline"),
        ((frame, fill), {"outline": [[0, 0], [5, 0], [0, 5]]}, "holds all"),
        ((frame, fill), {"size": -1.0}, "size"),
    ]
    for args, kwargs, match in bad:
        with pytest.raises(ValueError, match=match):
            FilledLattice(*args, **kwargs)
    cross = StrutFrame([[0, 0, 0], [9, 9, 0], [0, 9, 0], [9, 0, 0]], [[0, 1], [2, 3]], None, E, NU,
                       1.0, flats=(0.8, 8.0))  # fmt: skip
    with pytest.raises(ValueError, match="cross or overlap"):
        FilledLattice(cross, fill)
    lattice = FilledLattice(frame, fill)
    for kwargs, match in (({"ends": "glued"}, "ends"), ({"fill_ends": "glued"}, "fill_ends"),
                          ({"strength": 0.0}, "strength"), ({"rupture": 0.0}, "rupture"),
                          ({"imperfection": np.zeros((3, 2))}, "translations")):  # fmt: skip
        with pytest.raises(ValueError, match=match):
            lattice.press(0.1, **kwargs)
    with pytest.raises(ValueError, match="positive shortening"):
        lattice.press(0.0)


def test_a_path_says_where_it_ends():
    """The force beyond the end of a path is not a number, and a path stopped short says so."""
    frame = StayedLattice(1, 1).frame(E)
    whole = press(frame, 0.1, steps=4)
    assert whole.info["complete"] and not whole.info["collapsed"]
    assert whole.force_at(0.1) == pytest.approx(whole.force[-1])
    assert np.isnan(whole.force_at(0.11))
    short = press(frame, 0.1, steps=4, stop=lambda at, force: at > 0.04)
    assert not short.info["complete"] and short.shortening[-1] < 0.1
