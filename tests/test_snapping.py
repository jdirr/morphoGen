"""Soft sheets that snap (:mod:`morphogen.snapping`): the forces and the tangents against the
energy, the elimination of the nodes inside the triangles against the whole matrix, a block
in uniaxial compression on its closed forms, facing edges that press on their closed form
and a hole that closes, rigid rods; the reading of a path whose loops are known; the
confined biholar sheet against an independent finite element code (CalculiX 2.21), its snaps
against its path, its two protocols, its limits between regimes and its design; and the
command."""

import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.interpolate import CubicHermiteSpline

from morphogen.kirigami.mesh import mesh_sheet
from morphogen.snapping import (
    Biholar,
    ConfinedBiholar,
    Control,
    Loading,
    Rod,
    Rubber,
    SheetPath,
    SnapError,
    SoftSheet,
    Touch,
    compare_orders,
    design_loop,
    read_path,
    transitions,
)


def _block(width, height, hole, h=0.8, far=1.5, **options):
    """A block with an elliptic hole of half-axes ``hole`` at its centre."""
    a, b = hole
    n = max(24, int(2.0 * math.pi * max(a, b) / h))
    t = 2.0 * math.pi * np.arange(n) / n
    pattern = "X({})".format(";".join(f"{a * math.cos(s):.10f},{b * math.sin(s):.10f}" for s in t))
    return SoftSheet(mesh_sheet(pattern, width, height, h_cut=h, h_far=far), **options)


def _plain(width, height, cuts):
    """The nodes and the triangles of a block without holes, ``cuts`` squares a side."""
    n = cuts + 1
    x, y = np.meshgrid(np.linspace(0, width, n), np.linspace(0, height, n), indexing="ij")
    a = (np.arange(cuts)[:, None] * n + np.arange(cuts)).ravel()
    tris = np.concatenate(
        [np.column_stack([a, a + n, a + n + 1]), np.column_stack([a, a + n + 1, a + 1])]
    )
    return np.column_stack([x.ravel(), y.ravel()]), tris


def _pressed(sheet, slide=False):
    """The block between two plates, glued or sliding on them."""
    bottom, top = sheet.bottom(), sheet.top()
    corner = bottom[[np.argmin(sheet.coords[bottom, 0])]]
    fixed = [sheet.n + bottom, corner] if slide else [bottom, sheet.n + bottom, top]
    return Loading(
        sheet, {"press": Control.along(sheet, top, (0, -1))}, fixed=np.concatenate(fixed)
    )


@pytest.mark.parametrize("plane", ["stress", "strain", "generalized"])
def test_forces_and_tangents(plane):
    """The forces are the derivatives of the energy, the tangent that of the forces, with the
    edges of a hole that touch and a rod; the nodes inside the triangles eliminated or not,
    the same solution and the same number of negative eigenvalues."""
    from morphogen._sparse import SymmetricFactors

    rod = Rod((-0.55, 1.8), 1.2, glued=0.3)
    sheet = _block(8.0, 6.0, (2.6, 0.2), rubber=Rubber(0.3, plane=plane, thickness=2.0),
                   touch=Touch(skin=0.15, apart=1.0), rods=[rod])  # fmt: skip
    rng = np.random.default_rng(4)
    u = np.zeros(sheet.n_dofs)
    n = sheet.n
    u[n : 2 * n] = -0.40 * sheet.coords[:, 1]
    u[:n] = 0.45 * sheet.coords[:, 0]
    u += 1e-3 * rng.normal(size=len(u))
    if plane == "generalized":
        u[-1] = 0.03
    assert sheet.contact_force(u) > 0.0
    way = rng.normal(size=len(u))
    if plane == "generalized":
        way[-1] = 0.1
    step = 1e-5
    forces = sheet.forces(u)[1]
    up, down = sheet.forces(u + step * way), sheet.forces(u - step * way)
    assert forces @ way == pytest.approx((up[0] - down[0]) / (2 * step), rel=1e-5)
    assert forces[:n].sum() + forces[2 * n] == pytest.approx(0.0, abs=1e-10)  # nothing holds it
    loading = _pressed(sheet, slide=True)
    stage = loading._stage("press", (), {})
    z = stage.begin(loading.start())
    z[:-1] = u[stage.loose]
    z[-1] = 0.40 * 6.0
    _, _, tangent = stage.evaluate(z)
    way = rng.normal(size=len(z))
    rate = stage.evaluate(z + step * way, False)[1] - stage.evaluate(z - step * way, False)[1]
    whole = tangent.stiffness.matrix
    assert np.linalg.norm(whole @ way - rate / (2 * step)) < 1e-5 * np.linalg.norm(whole @ way)
    assert abs(whole - whole.T).max() < 1e-10 * abs(whole).max()
    assert (sheet.blocks is not None) == (plane != "stress")
    for shift in (0.0, 0.05):
        stiffness = tangent.stiffness.shifted(shift)
        reference = SymmetricFactors(stiffness.matrix)
        x = stiffness.solve(way)
        assert np.linalg.norm(stiffness.matrix @ x - way) < 1e-6 * np.linalg.norm(way)
        assert stiffness.negative == reference.negative


def test_inertia():
    """The signs of the pivots count the negative eigenvalues of a sparse matrix."""
    import scipy.sparse as sp

    from morphogen._sparse import SymmetricFactors

    rng = np.random.default_rng(0)
    a = sp.random(80, 80, 0.05, random_state=1)
    a = (a + a.T + sp.diags(rng.normal(size=80))).tocsc()
    values = np.linalg.eigvalsh(a.toarray())
    factors = SymmetricFactors(a)
    assert factors.negative == (values < 0).sum()
    b = rng.normal(size=80)
    assert a @ factors.solve(b) == pytest.approx(b, abs=1e-8)


@pytest.mark.parametrize(
    "plane, poisson, exponent, tol",
    [
        ("stress", None, 2.0, 1e-8),
        ("generalized", 0.49999, 2.0, 1e-4),
        ("strain", 0.49999, 3.0, 1e-4),
    ],
)
def test_block_in_compression(plane, poisson, exponent, tol):
    """Between sliding plates, an incompressible neo-Hookean block presses back with ``mu (λ -
    λ^-2)`` when it is free across its thickness, ``mu (λ - λ^-3)`` when it is held."""
    rubber = Rubber(0.3, poisson, plane, thickness=3.0)
    sheet = SoftSheet(_plain(4.0, 5.0, 3), rubber)
    path = _pressed(sheet, slide=True).drive(_pressed(sheet, slide=True).start(), "press", 1.5,
                                             steps=15)  # fmt: skip
    lam = 1.0 - path.q / 5.0
    exact = -rubber.shear * (lam - lam**-exponent) * 4.0 * 3.0
    assert path.force == pytest.approx(exact, rel=max(tol, 1e-7), abs=1e-9)
    assert path.held.max() == 0 and path.loaded.max() == 0
    n = exponent - 1.0  # the energy: the integral of the force
    stored = rubber.shear * (0.5 * (lam**2 - 1.0) + (lam**-n - 1.0) / n) * 60.0
    assert path.energy == pytest.approx(stored, rel=max(tol, 1e-7), abs=1e-9)
    with pytest.raises(ValueError):
        Rubber(plane="stress", poisson=0.3)


def _clip(cuts):
    """A clip: two flat arms 10 mm long face to face, 1 mm apart, their inner edges cut in
    ``cuts`` segments."""
    x = np.linspace(0.0, 10.0, cuts + 1)
    lower, upper = 1.0, 2.0
    ring = [(0.0, 0.0), (12.0, 0.0), (12.0, 3.0), (0.0, 3.0), (0.0, upper)]
    ring += [(a, upper) for a in x[1:]] + [(a, lower) for a in x[::-1]]
    return np.array(ring)


def test_facing_edges_press_as_whole_ones():
    """Two flat arms closed by ``d`` press on each other with the energy of the penalty over
    their length, however their edges are cut: the corners between the segments counted
    once; crossed arms are told."""
    from morphogen.snapping import kernels

    skin, stiff, gap = 0.2, 3.0, 0.08
    found = []
    for cuts in (5, 13, 40):
        ring = _clip(cuts)
        order = np.arange(len(ring))
        arc = np.concatenate([[0.0], np.cumsum(np.hypot(*(np.roll(ring, -1, 0) - ring).T))])
        start = np.array([0, len(ring)])
        x, y = ring.T.copy()
        top = (y > 1.5) & (y < 2.5)
        y = np.where(top, 1.0 + gap, y)
        args = (x, y, order, start, arc)
        pairs = kernels.facing_pairs(*args, skin, 0.8, np.zeros(1))
        f = np.zeros(2 * len(x))
        energy = kernels.touching_forces(*args, pairs, skin, 0.5 * skin, stiff, False, f,
                                         np.zeros((len(pairs), 4), np.int64),
                                         np.zeros((1, 8, 8)))  # fmt: skip
        found.append((energy, f[len(x) :][top].sum()))
        assert kernels.crossings(*args[:4], arc, 0.8) == 0
        crossed = np.where(top & (x > 3.0) & (x < 7.0), 0.7, y)
        assert kernels.crossings(x, crossed, order, start, arc, 0.8) == 2
    c, smooth = skin - gap, 0.5 * skin
    press = stiff * (0.5 * c * c - 0.5 * smooth * c + smooth**2 / 6.0)
    push = stiff * (c - 0.5 * smooth)
    for energy, force in found:  # (the last 0.8 mm at the bottom of the slit do not see)
        assert energy == pytest.approx(press * 10.0, rel=0.09)
        assert -force == pytest.approx(push * 10.0, rel=0.09)
    # cut finer, the energy changes by the length that does not see alone
    assert found[1][0] == pytest.approx(found[2][0], rel=0.04)


def test_hole_closes_on_itself():
    """A block with an elliptic hole pressed until this closes: its edges carry a load, that
    grows, and do not cross; without contact they do."""
    rubber = Rubber(0.22, plane="stress")
    sheet = _block(12.0, 12.0, (4.0, 2.0), h=0.6, rubber=rubber)
    loading = _pressed(sheet)
    path = loading.drive(loading.start(), "press", 4.0, steps=16, jump=True)
    carried = [sheet.contact_force(s.u) for s in path.states]
    assert carried[0] == 0.0 and carried[-1] > 0.3 * path.force[-1]
    assert all(sheet.crossings(s.u) == 0 for s in path.states)
    slope = np.diff(path.force) / np.diff(path.q)
    assert slope[-1] > 1.5 * slope[0]  # stiffer closed than open
    loose = _pressed(_block(12.0, 12.0, (4.0, 2.0), h=0.6, rubber=rubber, touch=None))
    through = loose.drive(loose.start(), "press", 3.0, steps=6, jump=True).last
    assert loose.sheet.crossings(through.u) > 0 == loose.sheet.contact_force(through.u)
    assert through.forces["press"] < 0.8 * np.interp(3.0, path.q, path.force)
    with pytest.raises(ValueError, match="apart"):
        _block(12.0, 12.0, (4.0, 0.02), h=0.6, rubber=rubber)


def test_rod_presses_on_an_edge(tmp_path):
    """A rigid rod pushed into the side of a block: the force on it balances those of the
    sheet, the edge stays out of its core, and the file of the sheet is read again."""
    rod = Rod((-0.6, 3.0), 1.2)
    sheet = SoftSheet(_plain(6.0, 6.0, 24), Rubber(0.22, plane="stress"), rods=[rod])
    x, y = sheet.rod_dofs(0)
    right = sheet.nodes(lambda px, py: px > 6.0 - 1e-9)
    loading = Loading(sheet, {"rod": Control(np.array([x]), np.array([1.0]))},
                      fixed=np.concatenate([right, sheet.n + right, [y]]))  # fmt: skip
    path = loading.drive(loading.start(), "rod", 0.8, steps=8)
    assert path.force[-1] > 0.05 and np.all(np.diff(path.force) > 0.0)
    _, forces, _ = sheet.forces(path.last.u)
    assert forces[right].sum() == pytest.approx(-path.force[-1], rel=1e-6)
    away = np.hypot(*(sheet.positions(path.last.u) - (0.8 - 0.6, 3.0)).T)
    assert away[sheet.rings[0]].min() > 0.6 - rod.skin
    written = sheet.write(tmp_path / "sheet.vtu", path.last.u)
    assert written.exists() and b"smallest_stretch" in written.read_bytes()


# -- the reading of a path ---------------------------------------------------------------------


def _toy(k, n=60):
    """A spring ``k`` in series with a cell of force ``x³ - 3 x² + 2.2 x``: its path, exact."""
    x = np.linspace(0.0, 2.4, n)
    force = x**3 - 3 * x**2 + 2.2 * x
    slope = 3 * x**2 - 6 * x + 2.2
    q = x + force / k
    energy = x**4 / 4 - x**3 + 1.1 * x**2 + force**2 / (2 * k)

    def speed(v):
        return math.hypot(1.0, 1.0 + (3 * v * v - 6 * v + 2.2) / k)

    arc = np.array([quad(speed, 0.0, v)[0] for v in x])
    rate = np.hypot(1.0, 1.0 + slope / k)
    held, loaded = (slope / k + 1 < 0).astype(int), (slope < 0).astype(int)
    return SheetPath("q", q, force, energy, k * slope / (k + slope), arc, (1 + slope / k) / rate,
                     slope / rate, held, loaded, [None] * n)  # fmt: skip


def test_reading_of_a_known_path():
    """The folds, the snaps and the loop of a cell with a double well behind a spring, soft
    (it snaps back) or stiff (it only falls): the area between the two ways, from the closed
    forms."""
    k = 0.5
    r = read_path(_toy(k))
    assert r.regime == "snap-back" and r.closed and len(r.up) == len(r.down) == 1
    turn = 1.0 - math.sqrt(1.0 / 3.0 * (3.0 - 2.2 - k))  # 3 x² - 6 x + 2.2 = -k
    fold = turn + (turn**3 - 3 * turn**2 + 2.2 * turn) / k
    assert r.folds[0][0] == pytest.approx(fold, abs=1e-6)
    # the other root of q(x) = q(turn): the sum of the three roots of the cubic is 3
    after = 3.0 - 2.0 * turn

    def energy(x):
        f = x**3 - 3 * x**2 + 2.2 * x
        return x**4 / 4 - x**3 + 1.1 * x**2 + f * f / (2 * k)

    assert r.up[0].released == pytest.approx(energy(turn) - energy(after), rel=1e-5)
    assert r.loop == pytest.approx(2.0 * r.up[0].released, rel=1e-5)  # symmetric about x = 1
    assert r.rest == pytest.approx([0.0, 1.0 + math.sqrt(0.8)], abs=1e-3) or len(r.rest) == 2
    stiff = read_path(_toy(2.0))
    assert stiff.regime == "snap-through" and stiff.loop == 0 and len(stiff.extrema) == 2
    dead = read_path(_toy(2.0), machine="force")
    assert len(dead.up) == 1 and dead.up[0].q_after > dead.up[0].q
    assert dead.up[0].released == pytest.approx(0.48, rel=1e-5)
    assert read_path(_toy(-10.0 + 1e3)).other == []
    with pytest.raises(ValueError):
        read_path(_toy(2.0), machine="nothing")


def test_reading_of_a_narrow_loop():
    """A path that barely turns back, with no state between its two folds: its loop is closed,
    of one snap each way, and releases the area between its two ways, far below the error of
    interpolated energies."""
    k = 0.7995  # the path turns back below 0.8
    r = read_path(_toy(k))
    m = math.sqrt((0.8 / k - 1.0) * k / 3.0)  # the folds are at x = 1 ± m, where they land 1 ∓ 2 m
    released = -quad(lambda y: (y**3 - 0.8 * y) * (1.0 + (3 * y * y - 0.8) / k), -m, 2 * m)[0]
    assert r.regime == "snap-back" and r.closed
    assert (len(r.up), len(r.down)) == (1, 1) and len(r.branches) == 2
    assert r.loop == pytest.approx(2.0 * released, rel=0.05) and r.loop < 1e-5


# -- the confined biholar sheet ------------------------------------------------------------------


@pytest.fixture(scope="module")
def thin():
    """A thin confined sheet, coarse: seconds a path."""
    return ConfinedBiholar(rubber=Rubber(0.22, plane="stress"), h=1.5, across=1.0)


def test_geometry():
    b = Biholar.of(0.15, 0.2, below=9.2, above=15.0)
    assert (b.large, b.small) == pytest.approx((9.5, 7.5))
    assert (b.t, b.chi, b.ligament) == pytest.approx((0.15, 0.2, 1.5))
    assert (b.width, b.height, b.span) == pytest.approx((60.0, 64.2, 50.5))
    assert b.clamped_rows() == [1, 3] and b.diameter(2, 3) == b.large
    assert b.with_ligament(0.05).ligament == pytest.approx(1.55)
    sheet = SoftSheet(b.mesh(), circles=b.circles())
    solid = b.width * b.height - sum(
        math.pi * d * d / (8.0 if j in (0, b.columns + 1) else 4.0) for _, j, _, _, d in b.holes()
    )
    assert sheet.area == pytest.approx(solid, rel=1e-5)  # its edges are curved
    assert len(sheet.rings) == 26
    for bad in ({"large": 13.0}, {"small": 9.8}, {"rows": 4}, {"below": 2.0}):
        with pytest.raises(ValueError):
            Biholar(**bad)


def test_against_calculix():
    """The force on the upper plate, in plane strain, against CalculiX 2.21 (elements CPE6,
    the same mesh and the same law) along the squeeze and the press."""
    sheet = ConfinedBiholar(Biholar(below=9.2, above=15.0), Rubber(0.22, plane="strain"),
                            h=1.0, across=1.0, split=False)  # fmt: skip
    if len(sheet.sheet.triangles) != 3842:
        pytest.skip("another version of the mesher: not the mesh of the reference")
    state = sheet.squeezed(0.14)
    assert sheet.stress(state.forces["press"]) == pytest.approx(-3.4499e-5, abs=2e-8)
    for strain, stress in ((0.0035, 1.0893e-4), (0.0087031, 1.3534e-4), (0.0131921, -1.2584e-5),
                           (0.0304025, 6.7781e-5), (0.04, 1.9414e-4)):  # fmt: skip
        state = sheet.loading.drive(state, "press", strain * sheet.travel, steps=2).last
        assert sheet.stress(state.forces["press"]) == pytest.approx(stress, abs=2e-7)


def test_snaps_follow_the_path(thin):
    """The path through the folds and a machine that steps its displacement: this one snaps
    where the path turns back and releases the energies that the path says; the work of the
    force along the path is the change of its energy, whatever the length of its steps."""
    res = thin.compress(0.15)
    r, p = res.reading, res.path
    assert res.regime == "iii" and r.closed and len(r.folds) == 2 and not r.other
    assert res.loop > 0.0 and res.fall > 0.0
    force = CubicHermiteSpline(p.arc, p.force, p.dforce)
    rate = CubicHermiteSpline(p.arc, p.q, p.dq).derivative()
    work = [quad(lambda s: force(s) * rate(s), a, b)[0]
            for a, b in zip(p.arc[:-1], p.arc[1:], strict=True)]  # fmt: skip
    assert np.diff(p.energy) == pytest.approx(work, abs=1.1e-4 * np.ptp(p.energy))
    fine = thin.compress(0.15, longest=0.003).reading
    assert [q for q, _ in fine.folds] == pytest.approx([q for q, _ in r.folds], abs=2e-3)
    assert fine.loop == pytest.approx(r.loop, rel=5e-3)
    before = max(k for k in range(len(p)) if p.q[k] < r.up[0].q and p.arc[k] < r.up[0].arc)
    way = thin.loading.drive(p.states[before], "press", r.up[0].q + 0.01, steps=3, jump=True)
    assert len(way.jumps) == 1
    assert way.jumps[0][1] == pytest.approx(r.up[0].released, rel=0.03)
    back = thin.loading.drive(way.last, "press", r.down[0].q - 0.01, steps=5, jump=True)
    assert len(back.jumps) == 1
    assert back.jumps[0][1] == pytest.approx(r.down[0].released, rel=0.03)
    with pytest.raises(SnapError, match="fold"):
        thin.loading.drive(p.states[before], "press", r.up[0].q + 0.01, steps=3)
    # an unstable state left to itself falls on a stable one at the same displacement
    middle = next(k for k in range(len(p)) if p.held[k] == 1)
    rest = thin.loading.relax(p.states[middle])
    assert rest.energy < p.states[middle].energy
    assert rest.values["press"] == pytest.approx(p.q[middle])


def test_polarization_and_protocols(thin):
    """Squeezed, the large hole flattens along y; pressed, along x. At a strong squeeze the
    two orders of loading end in two states, and the release of the press follows a branch
    that the other order does not reach."""
    squeezed = thin.squeezed(0.19)
    assert thin.polarization(thin.loading.start()) == pytest.approx(0.0, abs=1e-3)
    assert thin.polarization(squeezed) < -0.3
    kept = thin.compress(0.19, 0.03)
    assert kept.regime == "iv" and kept.polarization[-1] < kept.polarization[0]
    orders = compare_orders(
        thin.loading, {"squeeze": thin.push(0.19), "press": 0.03 * thin.travel}, steps=8
    )
    assert not orders.one and orders.distance > 1.0
    assert thin.polarization(orders.second) > 0.2 > 0.0 > thin.polarization(orders.first)
    released = thin.decompress(0.19, 0.045, 0.01)
    assert released.polarization[0] > 0.2
    loose = compare_orders(
        thin.loading, {"squeeze": thin.push(0.05), "press": 0.01 * thin.travel}, steps=4
    )
    assert loose.one


@pytest.mark.slow
def test_limits_between_the_regimes(thin):
    """The limits between the regimes of the thin sheet, against its responses on their two
    sides; the fall of the stress grows from the first as the power 3/2 of the squeeze."""
    limits = transitions(thin, 0.10, 0.16, tol=1e-3)
    assert 0.10 < limits.falls < limits.turns < 0.16
    assert thin.compress(limits.falls - 0.003).regime == "i"
    assert thin.compress(0.5 * (limits.falls + limits.turns)).regime == "ii"
    assert thin.compress(limits.turns + 0.003).regime == "iii"
    near, far = (thin.compress(limits.falls + d).fall for d in (0.004, 0.008))
    assert far / near == pytest.approx(2.0**1.5, rel=0.25)
    with pytest.raises(ValueError, match="monotonic"):
        transitions(thin, 0.15, 0.16)


@pytest.mark.slow
def test_design_for_a_loop():
    """The holes and the squeeze chosen for an energy per cycle give it; the best candidate is
    the one whose loop changes least with its ligaments."""
    rubber = Rubber(0.22, plane="stress")
    options = {"h": 1.5, "across": 1.0}
    candidates = [Biholar.of(0.15, 0.2), Biholar.of(0.15, 0.3)]
    design = design_loop(0.05, candidates, rubber, bracket=(0.08, 0.18), to=0.07, tol=0.05,
                         **options)  # fmt: skip
    assert design.loop == pytest.approx(0.05, rel=0.05)
    assert design.biholar in candidates and len(design.tried) == 2
    assert design.error == min(e for _, _, e in design.tried)
    again = ConfinedBiholar(design.biholar, rubber, **options).compress(design.squeeze, 0.07)
    assert again.reading.loop == pytest.approx(design.loop, rel=0.02)


@pytest.mark.slow
def test_a_part_that_snaps_is_not_the_pattern():
    """Squeezed too strongly for the press to turn its pattern, a sheet of thin ligaments may
    snap in a part of itself: its path turns back and has a small loop, which the design does
    not take for that of the pattern (it would search on the wrong side)."""
    from morphogen.snapping.biholar import _loop

    sheet = ConfinedBiholar(Biholar.of(0.1, 0.2), Rubber(0.22, plane="stress"), h=1.5, across=1.0)
    turned, kept = sheet.compress(0.115, 0.08), sheet.compress(0.13, 0.08)
    assert turned.polarization[0] < 0.0 < turned.polarization[-1]
    assert kept.polarization.max() < 0.0 and kept.regime == "iii"
    assert 0.0 < kept.reading.loop < 0.05 * turned.reading.loop
    assert _loop(sheet, 0.115, 0.08) == pytest.approx(turned.reading.loop)
    assert _loop(sheet, 0.13, 0.08) == math.inf


@pytest.mark.slow
def test_rods_and_free_plates():
    """Rods that slide instead of arcs, the plates free during the squeeze: they come
    closer (the pattern is auxetic), the press then starts from no force."""
    sheet = ConfinedBiholar(Biholar(10.1), Rubber(0.219, plane="stress"), hold="rods",
                            plates="free", h=1.5, across=1.0)  # fmt: skip
    state = sheet.squeezed(0.158)
    assert state.values["press"] > 0.1
    assert state.forces["press"] == pytest.approx(0.0, abs=1e-6)
    assert state.energy == pytest.approx(0.60, rel=0.05)
    res = sheet.compress(0.158)
    assert res.strain[0] == pytest.approx(0.0, abs=1e-9) and res.regime in ("ii", "iii")


def test_command(tmp_path, capsys):
    import csv
    import json

    from morphogen.cli import main

    out = tmp_path / "curves.csv"
    assert main(["biholar", "--plane", "stress", "--size", "1.5", "--squeeze", "0.1", "--strain",
                 "0.02", "-o", str(out), "--json"]) == 0  # fmt: skip
    summary = json.loads(capsys.readouterr().out)
    assert summary[0]["regime"] == "i" and summary[0]["loop_mJ"] == 0
    with open(out, newline="") as f:
        rows = list(csv.DictReader(f))
    assert float(rows[-1]["strain"]) == pytest.approx(0.02)
