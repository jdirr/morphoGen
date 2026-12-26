"""Cracked plies: the compliance of the cracks against exact solutions and independent finite
elements, the cracked laminate against its limits, the growth laws against their closed
forms, and the tests of NASA and of TU Delft."""

import math

import numpy as np
import pytest

from morphogen.laminates import Laminate, Ply
from morphogen.laminates.cracking import (
    CrackedLaminate,
    CrackGrowth,
    blocks,
    fit_growth,
    opening_compliance,
)

CARBON = {"E1": 142.0e3, "E2": 9.1e3, "G12": 5.2e3, "G23": 3.5e3, "nu12": 0.27}


def ply(thickness=0.125, name="ply", alpha1=0.0, alpha2=0.0, **constants):
    given = {**CARBON, **constants}
    return Ply.orthotropic(name, thickness=thickness, density=1.6e-9, alpha1=alpha1,
                           alpha2=alpha2, **given)  # fmt: skip


def cross_ply(p, zeros, nineties):
    return Laminate([(p, 0.0)] * zeros + [(p, 90.0)] * nineties, symmetric=True)


@pytest.fixture(scope="module")
def thick():
    return cross_ply(ply(), 2, 4)


@pytest.fixture(scope="module")
def growth(thick):
    return CrackGrowth(thick)


def test_blocks():
    p = ply(0.5)
    outer, middle = blocks(cross_ply(p, 1, 2))
    assert (outer.angle, outer.bottom, outer.top, outer.total) == (0.0, 1.0, 1.5, 1.0)
    assert not outer.central
    assert (middle.bottom, middle.top, middle.total) == (0.0, 1.0, 2.0)
    assert middle.central
    # an odd number of plies: the middle one lies across the mid-plane
    odd = blocks(Laminate([(p, 90.0), (p, 0.0), (p, 90.0)]))
    assert [(b.angle, b.bottom, b.top) for b in odd] == [(90.0, 0.25, 0.75), (0.0, 0.0, 0.25)]
    with pytest.raises(ValueError, match="symmetric"):
        blocks(Laminate([(p, 0.0), (p, 90.0)]))


def exact_shear_modulus(half_spacing, crack, height):
    """The shear modulus of a homogeneous plate of half-thickness ``height`` with through-width
    cracks of half-height ``crack`` about its mid-plane, ``2 half_spacing`` apart, sheared along
    them, over that of the plate: the antiplane displacement is harmonic in the rectangle
    between two cracks, whose conductance is that of two segments of the real axis under
    ``sn²``, a ratio of complete elliptic integrals."""
    from scipy.optimize import brentq
    from scipy.special import ellipj, ellipk

    q = half_spacing / height  # K(1 - m) / K(m)
    m = brentq(lambda m: ellipk(1.0 - m) / ellipk(m) - q, 1e-12, 1.0 - 1e-12, xtol=1e-15)
    sn = ellipj(crack / height * ellipk(m), m)[0]
    p1, p2, p3, p4 = 0.0, 1.0, 1.0 / m, 1.0 / (m * sn**2)
    ratio = (p3 - p2) * (p4 - p1) / ((p3 - p1) * (p4 - p2))
    return ellipk(1.0 - ratio) / ellipk(ratio) * half_spacing / height


@pytest.mark.parametrize(("zeros", "nineties"), [(1, 1), (3, 1), (1, 3)])
@pytest.mark.parametrize("density", [0.1, 0.3, 0.6])
def test_shear_of_a_homogeneous_plate(zeros, nineties, density):
    # G12 = G23: the plate sheared along its cracks is homogeneous whatever its angles
    lam = cross_ply(ply(1.0, G12=5.0e3, G23=5.0e3), zeros, nineties)
    cracked = CrackedLaminate(lam, {-1: density})
    exact = exact_shear_modulus(0.5 / density, nineties, zeros + nineties)
    assert cracked.membrane()["Gxy"] / 5.0e3 == pytest.approx(exact, rel=1e-4)


def test_opening_of_an_isolated_crack():
    # an isotropic plate in plane strain: the energy of the stress intensity of a central crack
    # in a strip (Tada; within 0.1 %), integrated over the length of the crack
    e, nu, a, height = 1.0e4, 0.3, 1.0, 4.0
    p = ply(1.0, E1=e, E2=e, G12=e / (2 + 2 * nu), G23=e / (2 + 2 * nu), nu12=nu)
    c = opening_compliance(cross_ply(p, 3, 1), -1, 1.0 / 4000.0)
    x, w = np.polynomial.legendre.leggauss(20)
    s = 0.5 * a * (x + 1.0)
    r = s / height
    shape = (1 - 0.025 * r**2 + 0.06 * r**4) / np.sqrt(np.cos(np.pi * r / 2.0))
    volume = 4.0 * (1 - nu**2) / e * 0.5 * a * float(w @ (np.pi * s * shape**2))
    assert c[0, 0] == pytest.approx(volume / (2.0 * a), rel=1e-3)


def direct_stiffness(lam, density, elements=(48, 40)):
    """The membrane stiffness of ``lam``, its middle block cracked, by scikit-fem: biquadratic
    elements on half the space between two cracks and half the thickness, each unit strain of
    the laminate imposed, the crack free: no reciprocal theorem, no perturbation."""
    import skfem

    from morphogen.laminates.delamination import ply_stiffness

    stack = blocks(lam)
    angle = stack[-1].angle
    half, _height = 0.5 / density, lam.thickness / 2.0
    nx, nz = elements
    x = half * (1.0 - np.linspace(1.0, 0.0, nx + 1) ** 3)  # graded toward the crack
    zs = [np.zeros(1)]
    count = nz // (2 * len(stack))
    for b in stack[::-1]:  # upwards, graded toward the interfaces
        s = np.linspace(0.0, 1.0, count + 1)
        both = np.concatenate([0.5 * s**3, 1.0 - 0.5 * s[-2::-1] ** 3])
        zs.append(b.bottom + (b.top - b.bottom) * both[1:])
    z = np.concatenate(zs)
    mesh = skfem.MeshQuad.init_tensor(x, z)
    basis = skfem.Basis(mesh, skfem.ElementVector(skfem.ElementQuad2(), 3), intorder=4)
    middle = mesh.p[1, mesh.t].mean(axis=0)
    c = np.empty((6, 6, mesh.nelements, 1))
    for b in stack:
        c[:, :, (middle > b.bottom) & (middle < b.top)] = (
            ply_stiffness(b.ply, b.angle - angle + 90.0)[:, :, None, None])  # fmt: skip

    def strain(u):  # 11, 22, 33, 23, 13, 12 of a displacement (3 components) of (x, z)
        g = u.grad
        zero = np.zeros_like(g[0, 0])
        return np.stack([g[0, 0], zero, g[2, 1], g[1, 1], g[0, 1] + g[2, 0], g[1, 0]])

    @skfem.BilinearForm
    def stiffness(u, v, w):
        return np.einsum("i...,ij...,j...->...", strain(v), c, strain(u))

    k = stiffness.assemble(basis)

    @skfem.LinearForm
    def along(v, w):  # the forces of a unit strain along y
        return np.einsum("i...,i...->...", strain(v), c[:, 1])

    f = along.assemble(basis)
    unit = float((c[1, 1] * basis.dx).sum())  # the energy of that strain, the rest held
    where = basis.doflocs
    names = np.empty(basis.N, dtype=int)
    for axis in range(3):
        for dofs in (basis.nodal_dofs, basis.facet_dofs, basis.interior_dofs):
            names[dofs[axis::3]] = axis
    start = np.isclose(where[0], 0.0)
    held = np.isclose(where[0], half) & (where[1] >= stack[-1].top - 1e-9)
    floor = np.isclose(where[1], 0.0)
    fixed = np.flatnonzero((names < 2) & (start | held) | ((names == 2) & floor))
    fields = np.zeros((basis.N, 3))
    fields[np.flatnonzero((names == 0) & held), 0] = half  # the strain across the cracks
    fields[np.flatnonzero((names == 1) & held), 2] = half  # the shear
    out = np.empty((3, 3))
    solved = []
    for case in range(3):
        load = -f if case == 1 else np.zeros(basis.N)
        solved.append(skfem.solve(*skfem.condense(k, load, x=fields[:, case], D=fixed)))
    for i in range(3):
        for j in range(3):
            e = solved[i] @ (k @ solved[j])
            e += (i == 1) * (f @ solved[j]) + (j == 1) * (f @ solved[i]) + (i == j == 1) * unit
            out[i, j] = e / half * 2.0  # both halves of the thickness
    return out  # across, along the cracks and the shear


def test_against_independent_finite_elements():
    # neighbours at 45 degrees couple the opening and the sliding of the cracks
    p = ply(0.25)
    lam = Laminate([(p, 45.0), (p, 0.0), (p, 90.0)], symmetric=True)
    cracked = CrackedLaminate(lam, {-1: 1.0})
    direct = direct_stiffness(lam, 1.0)
    scale = np.sqrt(np.outer(np.diag(direct), np.diag(direct)))
    assert np.abs((cracked.A - direct) / scale).max() < 1e-4
    # the cracks took a hundred times that
    assert np.abs((lam.A - direct) / scale).max() > 4e-2


def test_axes():
    # the same laminate turned: its compliance turns with it, whichever the cracked block
    from morphogen.laminates.plies import _rotation

    p = ply(0.25)
    angles = (45.0, 0.0, 90.0)
    for block in (-1, 0, 1):
        a = CrackedLaminate(Laminate([(p, t) for t in angles], symmetric=True),
                            {block: 1.0}).a  # fmt: skip
        turned = CrackedLaminate(Laminate([(p, t + 30.0) for t in angles], symmetric=True),
                                 {block: 1.0}).a  # fmt: skip
        stress, strain = _rotation(30.0)
        np.testing.assert_allclose(strain @ turned @ np.linalg.inv(stress), a, rtol=1e-8,
                                   atol=1e-9 * np.abs(a).max())  # fmt: skip


def test_limits(thick):
    sound = thick.membrane()
    assert CrackedLaminate(thick, {-1: 0.0}).membrane() == pytest.approx(sound)
    # cracks closer and closer leave the stress along the fibres alone, as an open interface
    p = ply()
    bare = np.zeros((3, 3))
    for angle, share in ((0.0, 4), (90.0, 8)):
        q = p.Q() if angle == 0.0 else np.diag([0.0, p.E1, 0.0])
        bare += share * p.thickness * q
    for cracks, open_share in ((400.0, 0.0), (0.02, 0.98)):
        a = CrackedLaminate(thick, {-1: cracks}, {-1: open_share}).membrane()
        limit = 1.0 / (np.linalg.inv(bare)[0, 0] * thick.thickness)
        assert a["Ex"] == pytest.approx(limit, rel=3e-3)
    # the loss grows with the cracks and with the delaminations
    ex = [CrackedLaminate(thick, {-1: rho}, {-1: d}).membrane()["Ex"] / sound["Ex"]
          for rho, d in ((0.1, 0.0), (0.4, 0.0), (0.4, 0.2), (0.4, 0.6))]  # fmt: skip
    assert np.all(np.diff(ex) < 0.0) and ex[0] < 1.0


def in_series(first, second, share):
    """The compliance 11 of two laminates of membrane stiffnesses ``first`` and ``second`` one
    after the other along x, the second over a ``share`` of it: the same resultant Nx, the same
    strain along y."""
    parts = ((first, 1.0 - share), (second, share))
    flex = sum(s / a[0, 0] for a, s in parts)
    lever = sum(s * a[0, 1] / a[0, 0] for a, s in parts)
    held = sum(s * (a[1, 1] - a[0, 1] ** 2 / a[0, 0]) for a, s in parts)
    return np.linalg.inv([[1.0, lever], [lever, held * flex + lever**2]])[0, 0] * flex


def test_a_long_delamination_grows_steadily(thick):
    # its tips far from the cracks and from one another, each further length of delamination
    # turns the sound laminate into one whose block bears nothing across its fibres
    p = ply()
    block = 8 * p.thickness
    bare = thick.A - block * p.Qbar(90.0) + block * np.diag([0.0, p.E1, 0.0])
    low, high = (CrackedLaminate(thick, {-1: 0.01}, {-1: d}).a[0, 0] for d in (0.2, 0.3))
    steady = in_series(thick.A, bare, 0.3) - in_series(thick.A, bare, 0.2)
    assert high - low == pytest.approx(steady, rel=2e-3)


def test_thermal_strains_by_reciprocity():
    # a block that the cracks unload completely expands the rest alone
    p = ply(alpha1=-0.3e-6, alpha2=30.0e-6)
    lam = cross_ply(p, 2, 4)
    sound = CrackedLaminate(lam, {})
    np.testing.assert_allclose(sound.thermal_strains, lam.stiffness()["thermal_strains"],
                               atol=1e-15)  # fmt: skip
    dense = CrackedLaminate(lam, {-1: 400.0})
    q0, t = p.Q(), p.thickness
    bare = 4 * t * q0 + 8 * t * np.diag([0.0, p.E1, 0.0])
    load = 4 * t * q0 @ [p.alpha1, p.alpha2, 0.0] + 8 * t * np.array([0.0, p.E1 * p.alpha1, 0.0])
    free = np.linalg.solve(bare, load)
    np.testing.assert_allclose(dense.thermal_strains[:2], free[:2], rtol=2e-2)


def test_release_rate(thick):
    # the energy between two densities is that of the compliances, whatever the block
    n = np.array([760.0, 0.0, 0.0])
    one, two = CrackedLaminate(thick, {-1: 0.4}), CrackedLaminate(thick, {-1: 0.8})
    area = 0.4 * one.blocks[-1].total  # of new crack per unit area of the laminate
    assert one.release_rate(-1, n) == pytest.approx(0.5 * n @ (two.a - one.a) @ n / area)
    # Eq. 5 of Chiachio et al. (2014), in their half-thicknesses
    ex, ex2 = one.membrane()["Ex"], two.membrane()["Ex"]
    h, t90 = thick.thickness / 2.0, one.blocks[-1].total / 2.0
    stress = n[0] / thick.thickness
    theirs = stress**2 * h / (2.0 * 0.4 * t90) * (1.0 / ex2 - 1.0 / ex)
    assert one.release_rate(-1, n) == pytest.approx(theirs)
    # cracks far apart release the most, and a load that closes them nothing
    far = CrackedLaminate(thick, {}).release_rate(-1, n)
    assert far > one.release_rate(-1, n)
    assert one.release_rate(-1, -n) < 1e-12 * far


def test_growth_interpolates_the_cells(thick, growth):
    n = np.array([760.0, 0.0, 0.0])
    for rho in (0.013, 0.27, 1.9):
        cell = CrackedLaminate(thick, {-1: rho})
        np.testing.assert_allclose(growth.compliance(rho), cell.a, rtol=3e-5, atol=1e-13)
        assert growth.release_rate(rho, n) == pytest.approx(cell.release_rate(-1, n), rel=1e-3)
    assert growth.modulus(0.0) == pytest.approx(1.0)


def test_growth_with_delaminations(thick):
    # the share open a number or a function of the density, on coarser elements
    n = np.array([760.0, 0.0, 0.0])
    coarse = {"degree": 4, "finest": 1e-2}
    for share in (0.3, lambda rho: 0.9 * rho / (1.0 + rho)):  # 0.3 at 0.5
        curve = CrackGrowth(thick, delamination=share, **coarse)
        cell = CrackedLaminate(thick, {-1: 0.5}, {-1: 0.3}, **coarse)
        assert curve.modulus(0.5) * thick.membrane()["Ex"] == pytest.approx(
            cell.membrane()["Ex"], rel=5e-5)  # fmt: skip
        assert curve.release_rate(0.5, n) == pytest.approx(cell.release_rate(-1, n), rel=2e-3)


def test_growth_under_load(growth):
    n = np.array([1.0, 0.0, 0.0])
    toughness = 0.3
    first = math.sqrt(toughness / float(growth.release_rate(0.0, n)))
    assert growth.under_load(0.999 * first * n, toughness) == 0.0
    densities = [growth.under_load(f * first * n, toughness) for f in (1.05, 1.3, 1.6)]
    assert np.all(np.diff(densities) > 0.0)
    for f, rho in zip((1.05, 1.3, 1.6), densities, strict=True):
        assert growth.release_rate(rho, f * first * n) == pytest.approx(toughness, rel=1e-9)


def test_growth_under_cycles(growth):
    n = np.array([760.0, 0.0, 0.0])
    law = {"ratio": 0.1, "coefficient": 1e-4, "exponent": 2.0}
    # far apart, the cracks do not see each other: a constant rate
    swing = float(growth.release_rate(0.0, n)) * (1.0 - 0.1**2)
    assert growth.under_cycles(20.0, n, **law) == pytest.approx(20.0 * 1e-4 * swing**2, rel=1e-6)
    # against the equation marched in time
    from scipy.integrate import solve_ivp

    def rate(_, rho):
        return 1e-4 * (growth.release_rate(rho, n) - growth.release_rate(rho, 0.1 * n)) ** 2

    at = np.array([1e3, 1e4, 1e5])
    marched = solve_ivp(rate, (0.0, 1e5), [0.05], t_eval=at, rtol=1e-9, atol=1e-12).y[0]
    rho = growth.under_cycles(at, n, initial=0.05, **law)
    np.testing.assert_allclose(rho, marched, rtol=1e-5)
    np.testing.assert_allclose(growth.cycles(rho, n, initial=0.05, **law), at, rtol=1e-9)
    # the cycles scale with the load by twice the exponent
    ratio = growth.cycles(0.3, n, **law) / growth.cycles(0.3, 1.1 * n, **law)
    assert ratio == pytest.approx(1.1**4)


def test_fit_growth(growth):
    law = {"coefficient": 3e-4, "exponent": 4.0}
    tests = []
    for load in (680.0, 800.0):
        n = np.array([load, 0.0, 0.0])
        cycles = np.linspace(0.0, 4e4, 15)[1:]
        tests.append({"growth": growth, "N": n, "ratio": 0.1, "cycles": cycles,
                      "density": growth.under_cycles(cycles, n, 0.1, **law)})  # fmt: skip
    fit = fit_growth(tests)
    assert fit.exponent == pytest.approx(4.0, abs=1e-3)
    assert fit.coefficient == pytest.approx(3e-4, rel=1e-3)
    assert fit.rms < 1e-5
    held = fit_growth(tests, exponent=3.0)
    assert held.exponent == 3.0 and held.rms > fit.rms
    with pytest.raises(ValueError, match="one test"):
        fit_growth([])


def test_refused(thick, growth):
    p = ply()
    with pytest.raises(ValueError, match="whole laminate"):
        opening_compliance(Laminate([(p, 90.0)] * 4), -1, 1.0)
    with pytest.raises(ValueError, match="positive"):
        opening_compliance(thick, -1, 0.0)
    with pytest.raises(ValueError, match="less than 1"):
        opening_compliance(thick, -1, 1.0, 1.0)
    with pytest.raises(ValueError, match="block 2"):
        CrackedLaminate(thick, {2: 0.1})
    with pytest.raises(ValueError, match="start from cracks"):
        CrackedLaminate(thick, {}, {-1: 0.1})
    with pytest.raises(ValueError, match="densest"):
        growth.modulus(100.0)
    with pytest.raises(ValueError, match="ratio"):
        growth.under_cycles(10.0, [1.0, 0.0, 0.0], 1.0, 1.0, 1.0)
