"""Layouts of trusses by linear programming on ground structures (morphogen.lattices.layout):
the ground structures against a count by brute force and the counts of He, Gilbert & Song
(2019); exact least volumes (the two-bar cantilever of equal and unequal strengths, in
the plane and in space; the three-bar truss under two load cases); the exact volume of the
cantilever of He et al. by the closed form of Lewiński, Zhou & Rozvany (1994), against the
table of Graczykowski & Lewiński (2010); the cantilever of He et al. against their volumes
and that exact one; the half strips of unequal strengths against the tables of Graczykowski
& Lewiński; the member adding against the program on the whole ground structure; periodic
cells against Michell's bound for a uniform stress; the same layouts in other systems of
units; nodes that nearly coincide, and programs that the solver does not solve; the
conversions to lattice structures and periodic frames."""

import math

import numpy as np
import pytest
from scipy.optimize import brentq, linprog

from morphogen.lattices import (
    analyze,
    cell_layout,
    fixed,
    force,
    ground_structure,
    ground_structure_of,
    least_density,
    pinned,
    truss_layout,
)
from morphogen.lattices.layout import GroundStructure, virtual_strains

#: The exact least volume of the cantilever of He et al. (2019), in P L / σ0: a rectangle of
#: length 2L and height L, its side x = 0 pinned, the load at the middle of the opposite
#: side; that of Michell's cantilever in a half strip of depth L loaded on its axis at 2L,
#: as Graczykowski & Lewiński (2010, Table 2: σ_T = σ_C, x_p = 2a, y_p = 0) tabulate it and
#: He et al. quote it (their Table 2); 7.0247078278 by the closed form of Lewiński, Zhou &
#: Rozvany (1994), see test_the_exact_cantilever_by_the_closed_form
CANTILEVER = 7.024707829

#: The volumes V/V0 of Graczykowski & Lewiński (2010, Table 2) on the axis of the half strip
#: (σ_T = σ_C, y_p = 0) at the spans x_p/a, V0 = P a/σ_T: the cantilever with a horizontal
#: axis of symmetry of Lewiński, Zhou & Rozvany (1994)
AXIS = {
    1.0: 2.427657745,
    1.25: 3.397942742,
    1.5: 4.498115388,
    1.75: 5.707748253,
    2.0: 7.024707829,
    2.25: 8.475913799,
    2.5: 10.05771892,
    2.75: 11.76573462,
    3.0: 13.59718555,
    3.25: 15.55137495,
}


def _wall(n):
    """The two-bar cantilever, L = 2: the nodes of [0, L] x [−L, L] on n x 2n divisions, the
    wall x = 0 pinned, the load P = 1 at (L, 0) downward."""
    g = ground_structure((2.0, 4.0), (n, 2 * n), origin=(0.0, -2.0))
    return g, [pinned({"plane": {"x": "min"}})], [force({"point": [2, 0, 0]}, [0, -1.0, 0])]


def _half_strip(kappa, point, divisions, length=None):
    """V/V0 of the cantilever of a half strip of depth a = 1 (Graczykowski & Lewiński 2010):
    the nodes of [0, length] x [−1/2, 1/2] (by default length = x_p) on length · divisions x
    divisions, the support x = 0 pinned (their R at y = 1/2, N at −1/2), the load P = 1
    downward at the node `point`, σ_T = κ and σ_C = 1, so that V0 = P a/σ_T = 1/κ."""
    length = point[0] if length is None else length
    g = ground_structure((length, 1.0), (round(length * divisions), divisions), origin=(0, -0.5))
    assert np.min(np.linalg.norm(g.nodes - np.asarray(point), axis=1)) < 1e-12
    layout = truss_layout(
        g,
        [pinned({"plane": {"x": "min"}})],
        [force({"point": [*point, 0.0]}, [0, -1.0, 0])],
        tension=float(kappa),
        compression=1.0,
    )
    assert layout.converged
    return layout.volume * kappa


# -- Michell's cantilever in closed form (Lewiński, Zhou & Rozvany 1994) ------------------------


def _lommel_g(n, a, b):
    """G_n(a, b) = (a/b)^(n/2) I_n(2√(ab)) = a^n Σ_k (ab)^k / (k! (k + n)!), n ≥ 0 (Lewiński
    et al. 1994, eqs 1 and 3)."""
    if a == 0.0:
        return 1.0 if n == 0 else 0.0
    term = a**n / math.factorial(n)
    total, k = term, 0
    while abs(term) > 1e-17 * abs(total):
        k += 1
        term *= a * b / (k * (k + n))
        total += term
    return total


def _lommel_f(n, a, b):
    """F_n(a, b) = Σ_m (−1)^m G_{2m+n}(a, b) (their eq. 2)."""
    total, m = 0.0, 0
    while True:
        term = _lommel_g(2 * m + n, a, b)
        total += (-1) ** m * term
        if m > 1 and term < 1e-17:
            return total
        m += 1


def _michell_axis(alpha):
    """The span s = L/h and the volume V σ0/(P h) of the symmetric cantilever of depth h whose
    load lies at the point α = β of its axis (Lewiński et al. 1994; a rectangle, θ = π/4):
    the abscissa x/r of their net (eqs 84 and 138, φ = 0 on the axis), s = x/r + 1/2 with
    h = r√2, and the virtual deflection w/h of the load (eqs 157, 161 and 162); the terms
    at (α − θ, α + θ) are those of the region DHJG, beyond D (α > θ)."""
    t = math.pi / 4
    g, f = _lommel_g, _lommel_f
    x = f(1, alpha, alpha) + f(2, alpha, alpha)
    w = (1 + 2 * alpha) * g(0, alpha, alpha) + 2 * alpha * g(1, alpha, alpha)
    if alpha > t:
        p, q = alpha - t, alpha + t
        x -= f(1, p, q) + 2 * f(2, p, q) + f(3, p, q)
        w -= 2 * (alpha - t) * g(0, p, q) + 4 * (alpha + 1) * g(1, p, q)
        w -= 2 * (alpha + t) * g(2, p, q) - 4 * f(1, p, q)
    return x + 0.5, w


def _michell(span):
    """V σ0/(P h) of the symmetric cantilever of span s h: the two bars at ±45° up to the
    point A, s = 1/2 (their eq. 160), the net beyond it, up to J (s = 3.35889)."""
    if span <= 0.5:
        return 2.0 * span
    alpha = brentq(lambda a: _michell_axis(a)[0] - span, 0.0, math.pi / 2, xtol=1e-15)
    return _michell_axis(alpha)[1]


# -- the ground structures ----------------------------------------------------------------------


def test_the_ground_structure_of_a_grid_against_a_brute_force_count():
    g = ground_structure((3.0, 2.0), (3, 2))
    assert g.n_nodes == 12 and g.dimension == 2 and not g.periodic
    # every pair of nodes whose segment holds no third node, counted pair by pair
    p = g.nodes
    expected = set()
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            between = [
                k
                for k in range(len(p))
                if k not in (i, j)
                and abs(np.linalg.det(np.array([p[j] - p[i], p[k] - p[i]]))) < 1e-12
                and 0 < np.dot(p[k] - p[i], p[j] - p[i]) < np.dot(p[j] - p[i], p[j] - p[i])
            ]
            if not between:
                expected.add((i, j))
    assert {tuple(sorted(b)) for b in g.bars} == expected
    assert len(g.bars) == len(expected)
    # the same bars from the nodes alone
    h = ground_structure_of(g.nodes)
    assert {tuple(sorted(b)) for b in h.bars} == expected
    # the counts of He, Gilbert & Song (2019, Table 1)
    he = ground_structure((20.0, 10.0), (20, 10))
    assert (he.n_nodes, he.n_bars) == (231, 16290)


def test_the_levels_and_the_periodic_ground_structures():
    nx, ny = 4, 3
    g = ground_structure((4.0, 3.0), (nx, ny), level=1)
    # the sides of the squares and both their diagonals
    assert g.n_bars == nx * (ny + 1) + (nx + 1) * ny + 2 * nx * ny
    assert np.allclose(np.sort(np.unique(np.round(g.lengths(), 12))), [1.0, math.sqrt(2.0)])
    # one node in a periodic square: the bars to its images along x, y and the diagonals
    c = ground_structure(1.0, (1, 1), periodic=True)
    assert c.n_bars == 4 and np.all(c.bars == 0)
    assert {tuple(s) for s in c.shifts} == {(1, 0), (0, 1), (1, 1), (1, -1)}
    # in a cube: 3 edges, 6 face diagonals, 4 body diagonals; level 2: the 49 primitive
    # offsets of at most 2 steps
    assert ground_structure(1.0, (1, 1, 1), periodic=True).n_bars == 13
    assert ground_structure(1.0, (1, 1, 1), periodic=True, level=2).n_bars == 49
    # a periodic grid: each bar once, against the nodes given with the reach of level 1
    p = ground_structure((1.0, 1.0), (4, 4), periodic=True, level=1)
    q = ground_structure_of(p.nodes, radius=math.sqrt(2.0) / 4 * 1.001, periods=(1.0, 1.0))

    def keys(s):
        return {
            (min(a, b), max(a, b), *(np.array(v) * (1 if a <= b else -1)))
            for (a, b), v in zip(s.bars, s.shifts, strict=True)
        }

    assert p.n_bars == q.n_bars == 4 * 16 and keys(p) == keys(q)
    assert np.allclose(np.sort(p.lengths()), np.sort(q.lengths()))


# -- exact layouts of parts ---------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2, 4])
def test_the_two_bar_cantilever_is_exact(n):
    """A load P at a distance L from a pinned wall: the bars at ±45° to it carry it with
    the volume 2PL/σ0, and none is lighter: the uniform virtual strain of principal values
    ±1/σ0 along the bars, turned so that it vanishes on the wall, is admissible for every
    bar (Michell 1904)."""
    g, supports, loads = _wall(n)
    for adding in (True, False):
        layout = truss_layout(g, supports, loads, tension=2.0, adding=adding)
        assert layout.volume == pytest.approx(2 * 1.0 * 2.0 / 2.0, rel=1e-12)
        members = layout.members()
        assert np.allclose(np.abs(layout.forces[0, members]), 1 / math.sqrt(2.0), rtol=1e-10)
        directions = g.directions()[members]
        assert np.allclose(np.abs(directions), 1 / math.sqrt(2.0))
        # the duals: the work of the load is the volume, the members at their limits
        assert layout.dual() == pytest.approx(layout.volume, rel=1e-8)
        strains = layout.virtual_strains(members)[0]
        assert np.allclose(strains * np.sign(layout.forces[0, members]), 1 / 2.0, rtol=1e-6)
        assert layout.violation() <= 1 + 1e-6
        assert layout.bound() == pytest.approx(layout.volume, rel=1e-6)
    # started from the sides of the squares alone, a mechanism: the first bars enlarged
    started = truss_layout(g, supports, loads, tension=2.0, start=2.0 / n)
    assert started.volume == pytest.approx(2.0, rel=1e-12) and started.converged
    # two pinned supports alone, at (0, ±L): the field vanishes there too
    two = [pinned({"point": [0, 2, 0]}), pinned({"point": [0, -2, 0]})]
    assert truss_layout(g, two, loads, tension=2.0).volume == pytest.approx(2.0, rel=1e-12)


def test_the_two_bar_cantilever_of_unequal_strengths():
    """With strengths σ_T and σ_C the bars of the cantilever lean at tan α = √(σ_T/σ_C)
    from the normal to the wall and V = 2PL/√(σ_T σ_C): the virtual strain e1⊗e1/σ_T −
    e2⊗e2/σ_C, turned by 1/√(σ_T σ_C), vanishes on the wall. σ_T = 4, σ_C = 1, L = 2: the
    tie to (0, 4), the strut to (0, −1), V = 2P."""
    for divisions in ((2, 5), (4, 10)):
        g = ground_structure((2.0, 5.0), divisions, origin=(0.0, -1.0))
        layout = truss_layout(
            g,
            [pinned({"plane": {"x": "min"}})],
            [force({"point": [2, 0, 0]}, [0, -1.0, 0])],
            tension=4.0,
            compression=1.0,
        )
        assert layout.volume == pytest.approx(2.0, rel=1e-10)
        members = layout.members()
        q = layout.forces[0, members]
        t = g.directions()[members]
        # tension P sin α along (−1, 2)/√5, compression P cos α along (−2, −1)/√5
        assert np.allclose(np.abs(q[q > 0]), 2 / math.sqrt(5.0))
        assert np.allclose(np.abs(q[q < 0]), 1 / math.sqrt(5.0))
        assert np.allclose(np.abs(t[q > 0, 1] / t[q > 0, 0]), 2.0)
        assert np.allclose(np.abs(t[q < 0, 1] / t[q < 0, 0]), 0.5)
        # the areas at both limits
        a = layout.areas[members]
        assert np.allclose(a[q > 0], q[q > 0] / 4.0) and np.allclose(a[q < 0], -q[q < 0])


def test_the_two_bar_cantilever_in_space():
    """The same field, constant along z, is admissible in space: a grid of three dimensions
    with its wall pinned gives 2PL/σ0 too."""
    g = ground_structure((2.0, 4.0, 4.0), (2, 4, 4), origin=(0.0, -2.0, -2.0))
    supports = [pinned({"plane": {"x": "min"}})]
    layout = truss_layout(g, supports, [force({"point": [2, 0, 0]}, [0, -1.0, 0])])
    assert layout.volume == pytest.approx(4.0, rel=1e-12)
    # the load along z, given as nodal forces
    f = np.zeros((g.n_nodes, 3))
    f[np.argmin(np.linalg.norm(g.nodes - [2.0, 0.0, 0.0], axis=1)), 2] = -1.0
    assert truss_layout(g, supports, f).volume == pytest.approx(4.0, rel=1e-12)
    # a domain too thin along z for the bars at 45°: heavier
    thin = ground_structure((2.0, 4.0, 2.0), (2, 4, 2), origin=(0.0, -2.0, -1.0))
    f = np.zeros((thin.n_nodes, 3))
    f[np.argmin(np.linalg.norm(thin.nodes - [2.0, 0.0, 0.0], axis=1)), 2] = -1.0
    assert truss_layout(thin, supports, f).volume > 4.0 + 1e-6


def test_three_bar_truss_under_two_load_cases():
    """A node below three supports (at (−1, 1), (0, 1), (1, 1)) loaded by P at 45° to
    either side in turn: the program gives the areas P/2σ0 to the inclined bars and
    P/√2σ0 to the vertical one, V = 3P/√2σ0 (by hand, with its dual: the virtual
    displacements (1, −1/2)/σ0 and their mirror); one case alone takes √2 P/σ0."""
    nodes = np.array([[0.0, 0.0], [-1.0, 1.0], [0.0, 1.0], [1.0, 1.0]])
    g = ground_structure_of(nodes)
    p = 3.0
    f1, f2 = np.zeros((4, 2)), np.zeros((4, 2))
    f1[0] = p * np.array([1.0, -1.0]) / math.sqrt(2.0)
    f2[0] = p * np.array([-1.0, -1.0]) / math.sqrt(2.0)
    supports = np.array([False, True, True, True])
    for adding in (True, False):
        layout = truss_layout(g, supports, np.array([f1, f2]), adding=adding)
        assert layout.volume == pytest.approx(3 * p / math.sqrt(2.0), rel=1e-12)
        bar = {tuple(b): k for k, b in enumerate(g.bars)}
        a, d, b = bar[(0, 1)], bar[(0, 2)], bar[(0, 3)]
        assert layout.areas[[a, d, b]] == pytest.approx([p / 2, p / math.sqrt(2.0), p / 2])
        assert layout.forces[0, [a, d, b]] == pytest.approx([p / 2, p / math.sqrt(2.0), -p / 2])
        assert layout.forces[1, [a, d, b]] == pytest.approx([-p / 2, p / math.sqrt(2.0), p / 2])
        assert layout.dual() == pytest.approx(layout.volume, rel=1e-8)
    # the hand dual is admissible: Σ_c |ε^c| ≤ 1 on every bar, and does the work V
    u = np.zeros((2, 4, 2))
    u[0, 0], u[1, 0] = (1.0, -0.5), (-1.0, -0.5)
    e = virtual_strains(g, u)
    assert np.max(np.sum(np.abs(e), axis=0)) == pytest.approx(1.0)
    assert np.sum(np.array([f1, f2]) * u) == pytest.approx(3 * p / math.sqrt(2.0))
    assert truss_layout(g, supports, f1).volume == pytest.approx(math.sqrt(2.0) * p)


def test_the_cantilever_of_he_gilbert_and_song():
    """The cantilever of He et al. (2019; L = 10 divisions high, 20 long): their program
    and ours are the same, so the volume is theirs to the digits they print, 7.0747 PL/σ0,
    0.71 % above the exact least volume."""
    g = ground_structure((20.0, 10.0), (20, 10))
    supports = [pinned({"plane": {"x": "min"}})]
    loads = [force({"point": [20, 5, 0]}, [0, -1.0, 0])]
    layout = truss_layout(g, supports, loads)
    volume = layout.volume / 10.0
    assert round(volume, 4) == 7.0747
    assert round(100 * (volume / CANTILEVER - 1), 2) == 0.71
    assert layout.converged and layout.violation() <= 1 + 1e-6
    assert layout.summary()["programmed"] < g.n_bars / 5


@pytest.mark.parametrize(
    ("divisions", "bars", "volume", "excess"),
    [
        (20, 225848, 7.0454, 0.30),
        pytest.param(30, 1086938, 7.0376, 0.18, marks=pytest.mark.slow),
    ],
)
def test_the_cantilever_of_he_gilbert_and_song_refined(divisions, bars, volume, excess):
    """Refined to 40 x 20 and 60 x 30 divisions (225,848 and 1,086,938 bars), the volume
    falls toward the exact one from above as in He et al. (2019, Table 2): 7.0454 and
    7.0376 PL/σ0, 0.30 and 0.18 % above it."""
    height = divisions
    g = ground_structure((2.0 * height, height), (2 * height, height))
    assert g.n_bars == bars
    supports = [pinned({"plane": {"x": "min"}})]
    layout = truss_layout(g, supports, [force({"point": [2 * height, height / 2, 0]}, [0, -1, 0])])
    v = layout.volume / height
    assert round(v, 4) == volume
    assert round(100 * (v / CANTILEVER - 1), 2) == excess
    assert CANTILEVER < v < 7.0747


def test_the_exact_cantilever_by_the_closed_form():
    """The exact volume of the cantilever of He et al. from the closed form of Lewiński, Zhou
    & Rozvany (1994) for the cantilever with a horizontal axis of symmetry (its depth h the
    support, equal strengths): 7.0247078278 P h/σ0 at the span 2h, the 7.024707829 of
    Graczykowski & Lewiński (2010, Table 2) within a unit of its last digit, and their whole
    axis (spans a to 3.25a) within 2e-9; the points A, D and J of Lewiński et al.'s Fig. 6
    and their 13.5972 at the span 3 (α = β = 1.39272760, their Section 9.2)."""
    assert _michell(2.0) == pytest.approx(7.0247078278, abs=1e-10)
    assert _michell(2.0) == pytest.approx(CANTILEVER, abs=1.5e-9)
    for span, volume in AXIS.items():
        assert _michell(span) == pytest.approx(volume, rel=2e-9)
    # A: the two bars (s = 1/2, V = P h/σ0), continued by the net
    assert _michell_axis(0.0) == pytest.approx((0.5, 1.0))
    assert _michell(0.5 + 1e-9) == pytest.approx(1.0, abs=1e-7)
    # D (α = θ) and J (α = 2θ, the end of the region DHJG) where Fig. 6 marks them
    d, j = _michell_axis(math.pi / 4), _michell_axis(math.pi / 2)
    assert (round(d[0], 5), round(j[0], 5)) == (1.82196, 3.35889)
    assert j[1] == pytest.approx(16.44137, abs=1e-5)
    span, volume = _michell_axis(1.39272760)
    assert span == pytest.approx(3.0, abs=1e-8) and round(volume, 4) == 13.5972


@pytest.mark.parametrize(
    ("kappa", "exact", "volume", "excess"),
    [
        (2, 10.49966444, 10.5712, 0.68),
        (3, 13.93605154, 14.0375, 0.73),
        (5, 20.76569836, 20.9318, 0.80),
        (7, 27.5736446, 27.7945, 0.80),
        (9, 34.37285187, 34.6451, 0.79),
    ],
)
def test_the_half_strips_of_unequal_strengths(kappa, exact, volume, excess):
    """The cantilever of He et al. (20 x 10 divisions) of strengths σ_T = κ σ_C, against the
    exact volumes of Graczykowski & Lewiński (2010, Tables 3 to 7: the half strip of depth a
    under P downward at x_p = 2a on its axis, V0 = P a/σ_T): above them, by 0.68 to 0.80 %
    where equal strengths give 0.71 %."""
    v = _half_strip(kappa, (2.0, 0.0), 10)
    assert v > exact
    assert v == pytest.approx(volume, abs=1e-4)
    assert round(100 * (v / exact - 1), 2) == excess


@pytest.mark.parametrize(
    ("kappa", "divisions", "exact", "volume", "excess"),
    [
        pytest.param(2, 20, 10.49966444, 10.5317, 0.31, marks=pytest.mark.slow),
        pytest.param(3, 20, 13.93605154, 13.9814, 0.33, marks=pytest.mark.slow),
        pytest.param(5, 20, 20.76569836, 20.8301, 0.31, marks=pytest.mark.slow),
        pytest.param(7, 20, 27.5736446, 27.6625, 0.32, marks=pytest.mark.slow),
        pytest.param(9, 20, 34.37285187, 34.4854, 0.33, marks=pytest.mark.slow),
        pytest.param(2, 30, 10.49966444, 10.5192, 0.19, marks=pytest.mark.slow),
        pytest.param(3, 30, 13.93605154, 13.9630, 0.19, marks=pytest.mark.slow),
        pytest.param(5, 30, 20.76569836, 20.8063, 0.20, marks=pytest.mark.slow),
        pytest.param(7, 30, 27.5736446, 27.6273, 0.19, marks=pytest.mark.slow),
        pytest.param(9, 30, 34.37285187, 34.4423, 0.20, marks=pytest.mark.slow),
    ],
)
def test_the_half_strips_of_unequal_strengths_refined(kappa, divisions, exact, volume, excess):
    """Refined to 40 x 20 and 60 x 30 divisions, the volumes fall toward those of
    Graczykowski & Lewiński (2010) from above, 0.31 to 0.33 % and 0.19 to 0.20 % above them
    as 0.30 and 0.18 % for equal strengths."""
    v = _half_strip(kappa, (2.0, 0.0), divisions)
    assert v > exact
    assert v == pytest.approx(volume, abs=1e-4)
    assert round(100 * (v / exact - 1), 2) == excess


@pytest.mark.parametrize(
    ("point", "divisions", "exact", "volumes"),
    [
        ((0.5, 0.0), (12, 24), 1.889624179, (1.8933, 1.8928)),  # RBA, the fan of R
        ((0.5, -0.5), (12, 24), 1.913222955, (1.9359, 1.9202)),  # NAC, the fan of N
        ((1.0, 0.0), (10, 20), 4.774132805, (4.8063, 4.7866)),  # ABDC
        ((1.5, 0.5), (12,), 9.908893565, (9.9656,)),  # BDH
        ((2.0, -0.25), (12,), 13.83152805, (13.9155,)),  # CDG
        ((2.0, 0.25), (12,), 14.28482994, (14.3758,)),  # DHJG
        pytest.param((1.5, 0.5), (12, 24), 9.908893565, (9.9656, 9.9384), marks=pytest.mark.slow),
        pytest.param(
            (2.0, -0.25), (12, 24), 13.83152805, (13.9155, 13.8677), marks=pytest.mark.slow
        ),
        pytest.param(
            (2.0, 0.25), (12, 24), 14.28482994, (14.3758, 14.3210), marks=pytest.mark.slow
        ),
    ],
)
def test_the_subdomains_of_the_half_strip(point, divisions, exact, volumes):
    """σ_T = 3 σ_C (Graczykowski & Lewiński 2010, Table 4): a load in each subdomain of
    their net, the nodes of the rectangle [0, x_p] x [−a/2, a/2] on 12 or 10 divisions of
    the depth: above the exact volume, and lower, still above it, on a grid that holds the
    nodes of the coarser (24 or 20 divisions)."""
    found = [_half_strip(3, point, n) for n in divisions]
    assert found == pytest.approx(volumes, abs=1e-4)
    assert all(v > exact for v in found)
    assert found == sorted(found, reverse=True)


# -- the member adding --------------------------------------------------------------------------


def test_the_member_adding_gives_the_volume_of_the_whole_ground_structure():
    rng = np.random.default_rng(3)
    # random nodes, one load case and several, unequal strengths
    nodes = np.vstack([rng.random((50, 2)) * [2.0, 1.0], [[0, 0], [0, 1], [2, 0.5]]])
    g = ground_structure_of(nodes)
    supports = np.zeros(len(nodes), dtype=bool)
    supports[-3:-1] = True
    f = np.zeros((2, len(nodes), 2))
    f[0, -1] = (0.0, -1.0)
    f[1, -1] = (0.7, 0.4)
    for loads in (f[0], f):
        whole = truss_layout(g, supports, loads, adding=False, tension=1.0, compression=0.6)
        added = truss_layout(g, supports, loads, tolerance=1e-9, tension=1.0, compression=0.6)
        assert added.volume == pytest.approx(whole.volume, rel=1e-8)
        assert added.summary()["programmed"] < g.n_bars
    # a grid of two load cases: the corner pulled down, the other up (He et al. 2019, Fig. 9)
    g = ground_structure((10.0, 5.0), (10, 5))
    supports = [pinned({"plane": {"x": "min"}})]
    cases = [
        [force({"point": [10, 0, 0]}, [0, -1.0, 0])],
        [force({"point": [10, 5, 0]}, [0, 1.0, 0])],
    ]
    whole = truss_layout(g, supports, cases, adding=False)
    assert whole.n_cases == 2
    for start in (None, 2.5):
        added = truss_layout(g, supports, cases, tolerance=1e-9, start=start)
        assert added.volume == pytest.approx(whole.volume, rel=1e-8)
        assert added.violation() <= 1 + 1e-8
    # the forces of each case in equilibrium with its loads, node by node
    for c in range(2):
        residual = added.loads[c].copy()
        q = added.forces[c, :, None] * g.directions()
        np.add.at(residual, g.bars[:, 0], q)
        np.add.at(residual, g.bars[:, 1], -q)
        assert np.abs(residual[~added.fixed]).max() < 1e-9
        a = added.areas
        assert np.all(added.forces[c] <= a + 1e-9) and np.all(added.forces[c] >= -a - 1e-9)
    # a cell of random nodes
    cell = ground_structure_of(rng.random((14, 2)), radius=0.6, periods=(1.0, 1.0))
    stress = [1.0, -0.3, 0.2]
    whole = cell_layout(cell, stress, adding=False)
    added = cell_layout(cell, stress, tolerance=1e-9)
    assert added.volume == pytest.approx(whole.volume, rel=1e-8)
    assert added.volume >= least_density(stress) * (1 - 1e-12)
    # its forces in equilibrium at every node and averaging the stress, by the periodic
    # compatibility of morphogen.design.frames (the virtual work of the bars)
    from morphogen.design.frames import Framework

    frame = Framework(
        cell.positions(),
        cell.bars,
        np.column_stack([cell.shifts, np.zeros(cell.n_bars, dtype=np.int64)]),
        [1.0, 1.0, 1.0],
    )
    a, b = frame.compatibility()
    q = added.forces[0]
    assert np.abs(a.T @ q).max() < 1e-9
    mean = np.mean(np.linalg.norm(frame.vectors(), axis=1))
    sigma = (b.T @ q) * mean  # Σ q n_a v_b over the cell of area 1
    assert sigma[[0, 1]] == pytest.approx([1.0, -0.3], abs=1e-9)
    assert sigma[5] / 2 == pytest.approx(0.2, abs=1e-9)


# -- periodic cells -----------------------------------------------------------------------------


def test_cells_reach_the_michell_bound_with_bars_along_the_principal_directions():
    """The least relative density of a truss under a uniform stress is Σ_k max(σ_k/σ_T,
    −σ_k/σ_C): reached when the ground structure holds bars along the principal directions,
    in the plane and in space."""
    square = ground_structure(1.0, (1, 1), periodic=True, level=2)
    # principal directions (2, 1)/√5 and (−1, 2)/√5, offsets of the level 2
    n1, n2 = np.array([2.0, 1.0]) / math.sqrt(5.0), np.array([-1.0, 2.0]) / math.sqrt(5.0)
    stress = 3.0 * np.outer(n1, n1) - 1.0 * np.outer(n2, n2)
    for tension, compression in ((1.0, 1.0), (2.0, 0.5)):
        layout = cell_layout(square, stress, tension=tension, compression=compression)
        bound = least_density(stress, tension, compression)
        assert bound == pytest.approx(3.0 / tension + 1.0 / compression)
        assert layout.density == pytest.approx(bound, rel=1e-9)
        assert layout.dual() == pytest.approx(bound, rel=1e-8)
        # the members along the principal directions alone
        c = np.abs(square.directions()[layout.members()] @ n1)
        assert np.all(np.isclose(c, 0.0, atol=1e-9) | np.isclose(c, 1.0))
    # in space: principal directions (1, 2, 2)/3, (2, 1, −2)/3, (2, −2, 1)/3
    q = np.array([[1.0, 2.0, 2.0], [2.0, 1.0, -2.0], [2.0, -2.0, 1.0]]) / 3.0
    stress = q.T @ np.diag([1.0, -2.0, 0.5]) @ q
    cube = ground_structure(1.0, (1, 1, 1), periodic=True, level=2)
    layout = cell_layout(cube, stress)
    assert layout.density == pytest.approx(3.5, rel=1e-9)
    assert least_density(stress) == pytest.approx(3.5)
    assert least_density([2.0, -1.0, 0.0]) == least_density(np.diag([2.0, -1.0])) == 3.0
    # pure shear in space (Voigt 23, 31, 12): principal directions along face diagonals
    shear = cell_layout(ground_structure(1.0, (1, 1, 1), periodic=True), [0, 0, 0, 0, 0, 1.0])
    assert shear.density == pytest.approx(2.0, rel=1e-9)


def test_cells_whose_bars_miss_the_principal_directions():
    """σ11 = 1, σ12 = 1/2 has principal directions at 22.5° and −67.5°: bars along x, y
    and the diagonals give, by hand, densities s_x = 1 − m, s_y = −m, s_± = m ± 1/2 of total
    2 for every m in [0, 1/2], above Michell's √2; a finer ground structure closes in."""
    stress = [1.0, 0.0, 0.5]
    coarse = cell_layout(ground_structure(1.0, (1, 1), periodic=True), stress)
    assert least_density(stress) == pytest.approx(math.sqrt(2.0))
    assert coarse.density == pytest.approx(2.0, rel=1e-9)
    fine = cell_layout(ground_structure(1.0, (1, 1), periodic=True, level=3), stress)
    assert math.sqrt(2.0) < fine.density < 0.8 * coarse.density


def test_cells_under_several_stresses():
    """A uniaxial stress along x, then along y: ρ = 2σ/σ0, the virtual strains e1⊗e1/σ0 and
    e2⊗e2/σ0 admissible together (Σ_c |t·E^c t| = 1 for every direction)."""
    cell = ground_structure(1.0, (2, 2), periodic=True)
    layout = cell_layout(cell, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    assert layout.n_cases == 2
    assert layout.density == pytest.approx(2.0, rel=1e-9)
    assert layout.dual() == pytest.approx(2.0, rel=1e-8)
    e = np.zeros((2, 2, 2))
    e[0, 0, 0] = e[1, 1, 1] = 1.0
    strain = virtual_strains(cell, np.zeros((2, cell.n_nodes, 2)), e)
    assert np.max(np.sum(np.abs(strain), axis=0)) == pytest.approx(1.0)
    # each stress alone: σ/σ0
    assert cell_layout(cell, [1.0, 0.0, 0.0]).density == pytest.approx(1.0, rel=1e-9)


# -- units --------------------------------------------------------------------------------------

#: Systems of units: their length in metres and their force in newtons
UNITS = {"mm, N, MPa": (1e-3, 1.0), "um, uN, MPa": (1e-6, 1e-6), "m, N, Pa": (1.0, 1.0)}


@pytest.mark.parametrize("units", list(UNITS))
@pytest.mark.parametrize(
    "size, load, strength", [(50e-6, 1e-3, 100e6), (10e-3, 100.0, 40e6), (1.0, 50e3, 250e6)]
)
def test_parts_in_any_unit(size, load, strength, units):
    """Parts of 50 µm, 10 mm and 1 m (given in metres, newtons and pascals) in three systems
    of units: the two bars of the cantilever, V = 2PL/σ0, and a cantilever 1.5 L x L on 6 x 4
    divisions, V = 4.65 PL/σ0, proven by its duals: their bound is the volume. A second load
    case, a hundredth of the first and reversed, is carried by the same bars."""
    length, force = UNITS[units]
    size, load, strength = size / length, load / force, strength * length**2 / force
    two = ground_structure((size, 2 * size), (2, 4), origin=(0.0, -size))
    six = ground_structure((1.5 * size, size), (6, 4))
    for g, tip, volume in ((two, (size, 0.0), 2.0), (six, (1.5 * size, 0.5 * size), 4.65)):
        f = np.zeros((2, g.n_nodes, 2))
        f[0, np.argmin(np.linalg.norm(g.nodes - tip, axis=1)), 1] = -load
        f[1] = -0.01 * f[0]
        for cases in (f[:1], f):
            layout = truss_layout(g, g.nodes[:, 0] == 0.0, cases, tension=strength)
            unit = load * size / strength
            assert layout.volume / unit == pytest.approx(volume, rel=1e-9)
            assert layout.bound() / unit == pytest.approx(volume, rel=1e-5)
            limit = layout.areas * strength / load  # every bar at its strength
            assert np.allclose(np.abs(layout.forces).max(axis=0) / load, limit, atol=1e-6)


@pytest.mark.parametrize("strength", [1.0, 1e7, 1e9])
def test_cells_in_any_unit(strength):
    """The least density of a cell, Σ_k |σ_k|/σ0, whatever its period and the unit of its
    strength, in the plane and in space, and with a node 1e-5 of the period away from
    another; its duals give it too, and its forces carry the stress, (1/Y) Σ q L t⊗t."""
    for d, n, stress in ((2, 4, [1.0, -0.4, 0.0]), (3, 2, [1.0, -0.4, 0.3, 0.0, 0.0, 0.0])):
        least = least_density(stress)
        for period in (1.0, 1e-3, 1e3):
            grid = ground_structure(period, (n,) * d, periodic=True)
            close = np.vstack([grid.nodes, grid.nodes[-1] + 1e-5 * period / math.sqrt(d)])
            near = ground_structure_of(close, radius=1.01 * period, periods=(period,) * d)
            for cell in (grid, near):
                layout = cell_layout(cell, stress, tension=strength)
                assert layout.density * strength == pytest.approx(least, rel=1e-9)
                assert layout.bound() * strength == pytest.approx(least, rel=1e-5)
                t = cell.directions()
                carried = np.einsum("b,bi,bj->ij", layout.forces[0] * cell.lengths(), t, t)
                assert np.allclose(carried / cell.volume, np.diag(stress[:d]), atol=1e-6)


@pytest.mark.parametrize("strength, ratio", [(1.0, 1e-4), (250.0, 1e-6), (250e6, 1e-2)])
def test_strengths_far_apart_under_two_stresses(strength, ratio):
    """A cell under (3, −1) and (1, 2) with struts far weaker than ties: its bars along x are
    sized by 3/σT, those along y by 1/σC, the least density of the first stress alone, below
    which no cell carries both."""
    cell = ground_structure(1.0, (4, 4), periodic=True)
    stresses = [[3.0, -1.0, 0.0], [1.0, 2.0, 0.0]]
    layout = cell_layout(cell, stresses, tension=strength, compression=ratio * strength)
    assert layout.density * strength == pytest.approx(3.0 + 1.0 / ratio, rel=1e-9)
    assert layout.bound() == pytest.approx(layout.density, rel=1e-5, abs=0.0)


def test_struts_a_million_times_stronger_than_ties():
    """A part 4 x 2 pulled at its two free corners in turn. HiGHS's interior point takes its
    program for one without a solution; the simplex solves it, and the duals prove the volume."""
    g = ground_structure((4.0, 2.0), (4, 2))
    f = np.zeros((2, g.n_nodes, 2))
    for case, (y, load) in enumerate([(0.0, -1.0), (2.0, 1.0)]):
        f[case, np.argmin(np.linalg.norm(g.nodes - [4.0, y], axis=1)), 1] = load
    layout = truss_layout(g, g.nodes[:, 0] == 0.0, f, tension=1.0, compression=1e6)
    assert layout.volume == pytest.approx(16.000002, rel=1e-9)
    assert layout.bound() == pytest.approx(layout.volume, rel=1e-5)


@pytest.mark.parametrize("ratio, simplex", [(1.0, False), (1e-4, True)])
def test_first_bars_that_carry_nothing(ratio, simplex, monkeypatch):
    """A cell of 1 x 10 with two nodes 1e-5 apart: its shortest bars carry no stress, more are
    taken until the layout is found, proven by its duals. The simplex, much slower to refuse,
    is asked for strengths far apart alone; it leaves one of these programs open."""
    asked = []

    def spied(**problem):
        res = linprog(**problem)
        if problem["method"] == "highs-ds":
            asked.append(res.status)
        return res

    monkeypatch.setattr("morphogen.lattices.layout.linprog", spied)
    rng = np.random.default_rng(5)
    nodes = rng.random((12, 2)) * [0.99, 9.9]
    nodes = np.vstack([nodes, nodes[-1] + 1e-5 * np.array([0.6, 0.8])])
    cell = ground_structure_of(nodes, radius=3.3, periods=(1.0, 10.0))
    stresses = [[1.0, 0.5, 0.2], [0.3, -1.0, 0.1]]
    layout = cell_layout(cell, stresses, compression=ratio)
    assert layout.bound() == pytest.approx(layout.density, rel=1e-5)
    assert bool(asked) is simplex


@pytest.mark.parametrize("method", ["highs-ipm", "highs-ds"])
def test_loads_far_apart(method):
    """A cantilever of 1 m (mm, N, MPa) under 1 MN at its tip and, in a second case or in the
    same one, 0.01 N at another node: the bars carry both."""
    g = ground_structure((1000.0, 500.0), (4, 2))
    tip, other = (np.argmin(np.linalg.norm(g.nodes - x, axis=1)) for x in [(1000, 250), (500, 500)])
    f = np.zeros((2, g.n_nodes, 2))
    f[0, tip, 1], f[1, other, 0] = -1e6, 0.01
    for loads in (f, f.sum(axis=0)):
        layout = truss_layout(g, g.nodes[:, 0] == 0.0, loads, tension=250.0, method=method)
        pull = layout.forces[-1][:, None] * g.directions()
        carried = pull[g.bars[:, 1] == other].sum(axis=0) - pull[g.bars[:, 0] == other].sum(axis=0)
        assert carried == pytest.approx([0.01, 0.0], abs=1e-4)


# -- what the solver cannot tell ----------------------------------------------------------------


@pytest.mark.parametrize("unit", [1e-6, 1.0, 1e3])
def test_nodes_that_nearly_coincide(unit):
    """The two-bar cantilever, V = 2PL/σ0 = 4, its loaded node given twice. Nodes closer than
    1e-9 of the longest bar are on one line from afar: each would lose bars to the other, and
    the layout would weigh up to 6. They are refused, and 1e-6 apart they weigh 4."""
    g, supports, _ = _wall(1)
    tip = np.flatnonzero(np.all(g.nodes == [2.0, 0.0], axis=1))
    for distance in (1e-16, 1e-12, 1e-10, 1e-6):
        nodes = np.vstack([g.nodes, g.nodes[tip] + [0.0, distance]])
        if distance < 1e-6:
            with pytest.raises(ValueError, match="nodes that coincide"):
                ground_structure_of(unit * nodes)
            continue
        load = np.zeros_like(nodes)
        load[-1, 1] = -1.0
        layout = truss_layout(ground_structure_of(unit * nodes), supports, load)
        assert layout.volume / unit == pytest.approx(4.0, rel=1e-5)
    # the node of a cell on its face x = 0 given on the face x = 1 as well
    cell = np.array([[0.0, 0.5], [0.5, 0.5], [np.nextafter(1.0, 0.0), 0.5]])
    with pytest.raises(ValueError, match="nodes that coincide"):
        ground_structure_of(unit * cell, radius=0.8 * unit, periods=(unit, unit))


@pytest.mark.parametrize("status", [2, 4])
def test_programs_that_the_solver_does_not_solve(status, monkeypatch):
    """HiGHS gives up some programs that have a solution (status 4) and calls others
    infeasible (2): one or the other takes the place of some of its answers here. More bars
    are tried after either. With all of them, that no forces carry the loads is said only
    where it is true: a part free to turn, or whose bars are in line but for round-off."""
    g, supports, loads = _wall(2)

    def unsolved(when):
        """The answers replaced: those of ``when(bars, programs before)``."""
        bars = []

        def solver(**problem):
            res = linprog(**problem)
            if when(len(problem["c"]) // 2, len(bars)):  # one case: q+ and q- of each bar
                res.status = status
            bars.append(len(problem["c"]) // 2)
            return res

        monkeypatch.setattr("morphogen.lattices.layout.linprog", solver)

    unsolved(lambda bars, before: bars < g.n_bars)
    assert truss_layout(g, supports, loads).volume == pytest.approx(4.0, rel=1e-12)
    unsolved(lambda bars, before: before > 0)  # after a first layout
    with pytest.raises(RuntimeError, match="the linear program failed"):
        truss_layout(g, supports, loads)
    unsolved(lambda bars, before: True)
    with pytest.raises(RuntimeError, match="the linear program failed"):
        truss_layout(g, supports, loads)
    with pytest.raises(ValueError, match="no forces of the bars"):
        truss_layout(g, [pinned({"point": [0, 0, 0]})], loads)
    line = GroundStructure([[0.0, 0.0], [1.0, 1e-12], [2.0, 0.0]], [[0, 1], [1, 2]])
    with pytest.raises(ValueError, match="no forces of the bars"):
        truss_layout(line, np.array([True, False, True]), np.array([[0, 0], [0, -1.0], [0, 0]]))


@pytest.mark.parametrize("digits", [4, 6])
def test_loads_that_nearly_balance(digits):
    """A free beam loaded at a third of its span, its reactions 2/3 and 1/3 written with a few
    digits: their moment is not zero, and no forces of the bars carry them. HiGHS finds it on
    the first bars, or only once bars are added."""
    g = ground_structure((3.0, 1.0), (24, 8), level=3)
    at = [int(np.argmin(np.abs(g.nodes - p).sum(axis=1))) for p in ([0, 0], [3, 0], [1, 1])]
    loads = np.zeros((g.n_nodes, 2))
    loads[at, 1] = round(2.0 / 3.0, digits), round(1.0 / 3.0, digits), -1.0
    assert abs(3.0 * loads[at[1], 1] - 1.0) < 1.1 * 10.0**-digits
    with pytest.raises(ValueError, match="no forces of the bars"):
        truss_layout(g, None, loads)


# -- conversions --------------------------------------------------------------------------------


def test_a_layout_as_a_lattice_structure_and_its_frame_of_beams(tmp_path):
    """The two-bar cantilever as struts of radius √(a/π), analysed as a frame of slender
    beams: their axial forces are those of the program within their bending, ~(r/L)²."""
    from morphogen.lattices import LatticeStructure

    g, supports, _ = _wall(2)
    load = 1e-3
    layout = truss_layout(g, supports, [force({"point": [2, 0, 0]}, [0, -load, 0])])
    s = layout.structure()
    members = layout.members()
    assert s.n_struts == len(members) == 4
    assert np.allclose(np.pi * s.radii**2, layout.areas[members])
    assert s.volume_first_order() == pytest.approx(layout.volume, rel=1e-12)
    result = analyze(
        s,
        [fixed({"plane": {"x": "min"}}), force({"point": [2, 0, 0]}, [0, -load, 0])],
        {"young": 1e3, "poisson": 0.3},
        joints="none",
    )
    r_over_l = float(s.radii.max() / s.lengths().min())
    assert np.allclose(result.axial_force, layout.forces[0, members], rtol=r_over_l**2)
    path = s.save(tmp_path / "layout.json")
    assert np.allclose(LatticeStructure.load(path).radii, s.radii)
    image = s.realization().voxelize((48, 48, 6))
    assert 0 < image.data.mean() < 0.1


def test_a_cell_as_a_periodic_frame():
    from morphogen.homogenization.frames import Frame, SpaceFrame
    from morphogen.homogenization.networks import frame_stiffness

    cell = ground_structure((1.0, 1.0), (2, 2), periodic=True)
    layout = cell_layout(cell, [1.0, -0.5, 0.0])
    framework = layout.framework()
    stiffness = frame_stiffness(Frame.from_framework(framework, layout.radii()))
    assert stiffness.density == pytest.approx(layout.density, rel=1e-12)
    # bars along x and y of densities 1 and 1/2: C11 = E ρ_x, C22 = E ρ_y
    assert stiffness.stiffness[0, 0] == pytest.approx(1.0, rel=1e-9)
    assert stiffness.stiffness[1, 1] == pytest.approx(0.5, rel=1e-9)
    cube = cell_layout(ground_structure(1.0, (1, 1, 1), periodic=True), np.diag([1.0, 2, 3]))
    frame = SpaceFrame.from_framework(cube.framework(), cube.radii())
    assert frame_stiffness(frame).density == pytest.approx(6.0, rel=1e-12)


def test_the_figure_of_a_layout():
    pytest.importorskip("matplotlib")
    g, supports, loads = _wall(2)
    ax = truss_layout(g, supports, loads).plot()
    assert len(ax.collections) == 1
    cube = cell_layout(ground_structure(1.0, (1, 1, 1), periodic=True), np.diag([1.0, -1, 2]))
    assert cube.plot(case=None) is not None


# -- errors -------------------------------------------------------------------------------------


def test_errors():
    g, supports, loads = _wall(1)
    cell = ground_structure(1.0, (1, 1), periodic=True)
    with pytest.raises(ValueError, match="two or three divisions"):
        ground_structure(1.0, (2,))
    with pytest.raises(ValueError, match="level"):
        ground_structure(1.0, (2, 2), level=0)
    with pytest.raises(ValueError, match="positive size"):
        ground_structure(-1.0, (2, 2))
    with pytest.raises(ValueError, match="coincide"):
        ground_structure_of([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0]])
    with pytest.raises(ValueError, match="radius for the bars of a cell"):
        ground_structure_of([[0.1, 0.1], [0.5, 0.5]], periods=(1.0, 1.0))
    with pytest.raises(ValueError, match="inside it"):
        ground_structure_of([[0.1, 0.1], [1.5, 0.5]], radius=0.5, periods=(1.0, 1.0))
    with pytest.raises(ValueError, match="shifts"):
        GroundStructure([[0.0, 0.0], [1.0, 0.0]], [[0, 1]], [[1, 0]])
    with pytest.raises(ValueError, match="zero length"):
        GroundStructure([[0.3, 0.0], [0.1 + 0.2, 0.0], [1.0, 0.0]], [[0, 1], [0, 2]])
    with pytest.raises(ValueError, match="cell_layout"):
        truss_layout(cell, None, np.ones((1, 2)))
    with pytest.raises(ValueError, match="periodic=True"):
        cell_layout(g, [1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="fixed or pinned"):
        truss_layout(g, loads, loads)
    with pytest.raises(ValueError, match="conditions force"):
        truss_layout(g, supports, supports)
    with pytest.raises(ValueError, match="selects no node"):
        truss_layout(g, supports, [force({"box": [[5, 5, 5], [6, 6, 6]]}, [0, -1, 0])])
    with pytest.raises(ValueError, match="without any force"):
        truss_layout(g, supports, np.zeros((g.n_nodes, 2)))
    with pytest.raises(ValueError, match="in the plane"):
        truss_layout(g, supports, [force({"point": [1, 0, 0]}, [0, 0, 1.0])])
    with pytest.raises(ValueError, match="no forces of the bars"):
        truss_layout(g, None, loads)  # nothing holds it
    tip = np.all(g.nodes == [2.0, 0.0], axis=1)
    with pytest.raises(ValueError, match="no forces of the bars"):  # no bar at the loaded node
        truss_layout(g.subset(~tip[g.bars].any(axis=1)), supports, tip[:, None] * [0.0, -1.0])
    with pytest.raises(ValueError, match="no forces of the bars"):
        cell_layout(cell.subset(np.all(cell.shifts[:, :1] == 0, axis=1)), [1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="tension"):
        truss_layout(g, supports, loads, tension=-1.0)
    with pytest.raises(ValueError, match="method"):
        truss_layout(g, supports, loads, method="simplex")
    with pytest.raises(ValueError, match="fraction"):
        truss_layout(g, supports, loads, fraction=0.0)
    with pytest.raises(ValueError, match="symmetric"):
        cell_layout(cell, [[1.0, 0.5], [0.0, 1.0]])
    with pytest.raises(ValueError, match="Voigt"):
        cell_layout(cell, [1.0, 0.0])
    with pytest.raises(ValueError, match="zero stress"):
        cell_layout(cell, [0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="a part"):
        cell_layout(cell, [1.0, 0.0, 0.0]).structure()
    with pytest.raises(ValueError, match="a cell"):
        truss_layout(g, supports, loads).framework()
    with pytest.raises(ValueError, match="volume"):
        truss_layout(g, supports, loads).density
    big = ground_structure((8.0, 4.0), (8, 4))
    with pytest.warns(RuntimeWarning, match="stopped"):
        truss_layout(big, supports, [force({"point": [8, 2, 0]}, [0, -1, 0])], iterations=1)
