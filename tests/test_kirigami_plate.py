"""The plate engine of kirigami (morphogen.kirigami.plate): the closed forms of strips and
plates (Euler's columns and their elastica, the simply supported plate under equal
biaxial compression, the uniform stretch of the membrane), the forces and tangents as
the derivatives of the energies, and (slow) the single cut of the KiriSMILES paper
(Hanakata 2026, arXiv:2612.00034, Sec. V A and Table IX)."""

import math

import numpy as np
import pytest
from scipy.optimize import brentq

from morphogen.kirigami.mesh import mesh_sheet
from morphogen.kirigami.notation import Pattern
from morphogen.kirigami.plate import LAWS, PET, Material, Membrane, Plate, simulate

H = PET.thickness


def _strip(length=100.0, width=4.0, h_far=1.0):
    return mesh_sheet(Pattern(length, width), h_far=h_far)


def test_material():
    assert PET.stretching == pytest.approx(3500.0 * 0.127)
    assert PET.bending == pytest.approx(3500.0 * 0.127**3 / (12.0 * (1.0 - 0.38**2)))
    for bad in ({"young": -1.0}, {"thickness": 0.0}, {"poisson": 0.5}):
        with pytest.raises(ValueError, match="material"):
            Material(**bad)
    with pytest.raises(ValueError, match="law"):
        Material(law="mooney")
    with pytest.raises(ValueError, match="mode"):
        Plate(_strip(), mode="shear")
    with pytest.raises(ValueError, match="mode"):
        Membrane(_strip(), mode="shear")


@pytest.mark.parametrize(
    ("mode", "factor", "c"), [("roller", 1.0, 1.0 / 3.0), ("clamped", 4.0, 4.0 / 3.0)]
)
def test_euler_column(mode, factor, c):
    """A strip of 100 x 4 mm pushed along its length bends as a beam (its sides free):
    Euler's threshold ``Delta_c = factor pi^2 h^2 / 12 L``, the ends pinned (1) or clamped
    (4), and the elastica, ``delta_0^2 = c h^2 (Delta/Delta_c - 1)``, c = 1/3 or 4/3."""
    p = Plate(_strip(), PET, mode, compress=True)
    s = p.summary()
    assert s["stiffness"] == pytest.approx(PET.stretching * 4.0 / 100.0, rel=2e-3)
    assert s["threshold"] == pytest.approx(factor * math.pi**2 * H**2 / 1200.0, rel=1e-2)
    assert s["force"] == pytest.approx(s["stiffness"] * s["threshold"])
    assert s["c"] == pytest.approx(c, rel=1e-2)
    # past the threshold, the path follows the expansion of Koiter
    dc = s["threshold"]
    path = p.run(1.1 * dc, steps=4, keep=False)
    assert path.delta[-1] == pytest.approx(1.1 * dc)
    assert path.deflection[-1] == pytest.approx(p.koiter().amplitude(1.1 * dc), rel=3e-2)
    assert path.force[-1] == pytest.approx(s["force"], rel=2e-2)  # a flat plateau


def test_stretched_strip():
    """An uncut sheet pulled between rollers: the stiffness ``E h W / L`` exactly, and no
    buckling of a stretched plate held at its ends (only the transverse compression
    near clamped ends would buckle a sheet)."""
    p = Plate(_strip(50.0, 20.0, 5.0), PET, "roller")
    assert p.in_plane().stiffness == pytest.approx(PET.stretching * 20.0 / 50.0, rel=1e-9)
    forces = p.in_plane().forces
    assert np.allclose(forces[..., 0], PET.stretching / 50.0, rtol=1e-9)
    assert np.allclose(forces[..., 1:], 0.0, atol=1e-9 * PET.stretching / 50.0)


def test_simply_supported_plate_under_equal_biaxial_compression():
    """A square plate of 40 mm, its edges held flat but free to rotate, pushed in along
    both directions: ``eps_c = pi^2 D (1 - nu) (1/a^2 + 1/b^2) / E h``, the second mode
    the double (1, 2), (2, 1) at 5/2 of the first."""
    a = 40.0
    p = Plate(mesh_sheet(Pattern(a, a), h_far=2.0), PET, "biaxial", compress=True)
    b = p.buckling(2)
    eps = 2.0 * math.pi**2 * PET.bending * (1.0 - PET.poisson) / (a * a * PET.stretching)
    assert b.threshold == pytest.approx(eps * a, rel=5e-3)
    assert b.thresholds[1] / b.thresholds[0] == pytest.approx(2.5, rel=5e-3)
    assert np.abs(b.modes[: p.space.n, 0]).max() == pytest.approx(1.0)


def _small_sheet():
    return mesh_sheet("V6@0,0", 20.0, 10.0, h_cut=1.0, h_far=3.0)


def test_plate_forces_and_tangent_are_derivatives():
    """The internal forces are the gradient of the energy, the tangent the gradient of the
    forces, at a state of the deflected sheet with an imperfection."""
    p = Plate(_small_sheet(), PET, "clamped")
    rng = np.random.default_rng(1)
    x = 1e-2 * rng.standard_normal(p.space.n_dofs)
    w0 = 1e-3 * rng.standard_normal(p.space.size)
    v = rng.standard_normal(p.space.n_dofs)
    r, k = p.residual(x, w0)
    eps = 1e-6
    de = (p.energy(x + eps * v, w0) - p.energy(x - eps * v, w0)) / (2.0 * eps)
    assert r @ v == pytest.approx(de, rel=1e-6)
    dr = (p.residual(x + eps * v, w0, False)[0] - p.residual(x - eps * v, w0, False)[0]) / (2 * eps)
    assert np.abs(k @ v - dr).max() <= 1e-6 * np.abs(dr).max()


@pytest.mark.parametrize("law", LAWS)
def test_membrane_forces_and_tangent_are_derivatives(law):
    """The same for the membrane, at a state of large strains (no triangle inverted:
    the neo-Hookean law refuses those)."""
    m = Membrane(_small_sheet(), Material(law=law), "biaxial")
    rng = np.random.default_rng(2)
    n = 2 * m.space.size
    x = 0.02 * rng.standard_normal(n)
    v = rng.standard_normal(n)
    r, k = m.residual(x)
    eps = 1e-6
    de = (m.energy(x + eps * v) - m.energy(x - eps * v)) / (2.0 * eps)
    assert r @ v == pytest.approx(de, rel=1e-6)
    dr = (m.residual(x + eps * v, False)[0] - m.residual(x - eps * v, False)[0]) / (2 * eps)
    assert np.abs(k @ v - dr).max() <= 1e-6 * np.abs(dr).max()
    inverted = 0.5 * rng.standard_normal(n)
    if law == "neo-hookean":
        assert m.energy(inverted) == math.inf and m.residual(inverted) == (None, None)


@pytest.mark.parametrize("law", LAWS)
def test_membrane_uniaxial_stretch(law):
    """An uncut sheet stretched by 30 % between rollers: a uniform stretch, which the
    quadratic elements hold exactly, and the force of the plane-stress law, ``W P11``:
    ``P11 = E h lambda (lambda^2 - 1) / 2`` (St Venant-Kirchhoff) or ``h lambda [mu (1 -
    1/lambda^2) + lambda' ln J / lambda^2]`` with the transverse stretch ``s`` the root of
    ``mu (s^2 - 1) + lambda' ln(lambda s) = 0`` (neo-Hookean)."""
    length, width, lam = 50.0, 20.0, 1.3
    material = Material(law=law)
    m = Membrane(mesh_sheet(Pattern(length, width), h_far=5.0), material, "roller")
    path = m.run((lam - 1.0) * length, steps=3)
    e, nu, h = material.young, material.poisson, material.thickness
    if law == "svk":
        p11 = e * h * lam * (lam**2 - 1.0) / 2.0
    else:
        mu, lp = e / (2.0 * (1.0 + nu)), e * nu / (1.0 - nu**2)
        s = brentq(lambda s: mu * (s * s - 1.0) + lp * math.log(lam * s), 0.1, 1.0, xtol=1e-14)
        p11 = h * lam * (mu * (1.0 - 1.0 / lam**2) + lp * math.log(lam * s) / lam**2)
    assert path.force[-1] == pytest.approx(width * p11, rel=1e-8)
    assert path.force[1] / path.delta[1] > path.force[0] or path.force[0] == 0.0


def test_simulate():
    """A cut of 6 mm across a sheet of 20 x 10 mm buckles at 45 um: pulled to 0.2 mm, a
    first step at half the threshold, then three steps from 1.05 times it."""
    run = simulate("V6@0,0", 20.0, 10.0, delta=0.2, steps=3, h_cut=1.0, h_far=3.0)
    assert set(run.linear) == {"stiffness", "threshold", "force", "second", "c"}
    rows = run.table()
    dc = run.linear["threshold"]
    assert dc == pytest.approx(0.045, rel=0.05)
    deltas = [r["delta"] for r in rows]
    assert len(deltas) == 5 and deltas[-1] == pytest.approx(0.2)
    assert deltas[:3] == pytest.approx([0.0, 0.5 * dc, 1.05 * dc])
    assert rows[1]["deflection"] == pytest.approx(2e-3 * H)  # the imperfection, doubled
    assert rows[-1]["deflection"] > 4.0 * H
    assert np.all(np.diff([r["force"] for r in rows]) > 0.0)
    flat = simulate("V6@0,0", 20.0, 10.0, delta=1.0, steps=2, in_plane=True, mesh=run.mesh)
    assert flat.linear == {} and len(flat.table()) == 3
    assert flat.table()[-1]["deflection"] == 0.0
    assert simulate("V6@0,0", 20.0, 10.0, mesh=run.mesh).table() == []


def test_rotating_squares_open_in_plane():
    """The rotating squares of the template (panels of 8 mm, hinges of 2 mm) in a rubber
    sheet of 2 mm (2 MPa, 0.49), stretched equally along both axes, held flat: the initial
    stiffness of the paper (Sec. VII), 0.34 N/mm (0.340 on a mesh of 0.25 mm at the cuts,
    0.343 on this one)."""
    from morphogen.kirigami import corpus

    mesh = mesh_sheet(corpus.get("orthogonal slits").pattern(), h_cut=0.5, h_far=2.0)
    p = Plate(mesh, Material(2.0, 0.49, 2.0), "biaxial")
    assert p.in_plane().stiffness == pytest.approx(0.34, rel=0.015)


# -- the single cut of the paper ----------------------------------------------------------


@pytest.fixture(scope="module")
def single_cut():
    """A cut of b = 80 mm across a PET sheet of 182 x 100 mm (h = 0.127 mm), its ends
    clamped: the benchmark of Sec. V A of the paper."""
    return Plate(mesh_sheet("V80@0,0", 182.0, 100.0, h_cut=0.8, h_far=6.0), PET, "clamped")


@pytest.mark.slow
def test_single_cut_linear(single_cut):
    """The linear analyses against the converged values of the paper: the stiffness
    ``k/k0 = 0.51`` (``k0 = E h W / L``), ``Delta_c = 2.908 um``, ``F_c = 0.3624 N``, the
    second threshold at 1.60 times the first, ``c`` between 7.2 and 8.1 and ``beta_1 =
    0.70`` (the Morley element converges from below: within 2 % on this mesh)."""
    s = single_cut.summary()
    assert s["stiffness"] / (PET.stretching * 100.0 / 182.0) == pytest.approx(0.51, abs=0.01)
    assert s["threshold"] == pytest.approx(2.908e-3, rel=2e-2)
    assert s["force"] == pytest.approx(0.3624, rel=2e-2)
    assert s["second"] == pytest.approx(1.60, abs=0.03)
    assert 7.2 <= s["c"] <= 8.2
    assert single_cut.koiter().beta1(80.0, 100.0) == pytest.approx(0.70, abs=0.02)


@pytest.mark.slow
def test_single_cut_post_buckling(single_cut):
    """The largest deflection of the post-buckled sheet against the plate model of the
    paper (Table IX, FvK): 0.674, 1.595 and 2.476 mm at Delta = 0.0117, 0.0447 and
    0.1 mm (``delta_0^2`` interpolated in ``Delta`` between the steps)."""
    path = single_cut.run(0.1, steps=20, keep=False)
    assert path.delta[-1] == pytest.approx(0.1)
    for delta, expected in ((0.0117, 0.674), (0.0447, 1.595), (0.1, 2.476)):
        found = math.sqrt(np.interp(delta, path.delta, path.deflection**2))
        assert found == pytest.approx(expected, rel=2e-2), delta
    assert np.all(np.diff(path.force) > 0.0)  # the cut sheet stiffens as it opens
