"""Layered shells in three dimensions of variable kinematics (morphogen.shells.solid): the
assembly by sum factorization against the energy (its forces the derivative of the energy,
its tangent that of the forces), against exact solutions: a patch in uniform tension,
Pagano's exact solution of a thick cross-ply laminate (state space, computed here),
Euler's column, the elastica of a cantilever in finite rotations (shooting, computed
here) and the frequency of a cantilever; Scordelis and Lo's roof (a cylinder, analytic and
as a rational Bézier patch); and the cases of Oliveri and Weaver (2027)."""

import numpy as np
import pytest
from scipy.integrate import quad, solve_bvp
from scipy.linalg import expm

from morphogen.shells import cases
from morphogen.shells.materials import Layer, Orthotropic
from morphogen.shells.paths import parametric
from morphogen.shells.solid import Shell, orders
from morphogen.shells.surfaces import Annulus, Cylinder, Mapped, Nurbs, Plane, bezier


def _pagano(layers, a, b, q0=1.0):
    """Pagano's exact solution of a simply supported cross-ply laminate under the
    pressure ``q0 sin(πx/a) sin(πy/b)`` on its top face: the state ``(U, V, W, τxz, τyz,
    σz)`` of each layer through its thickness, ``s' = A s`` (a matrix exponential), its
    bottom free and its top loaded. Returns the stresses and displacements at ``z``."""
    p, q = np.pi / a, np.pi / b
    blocks = []
    for c, t in layers:
        c11, c12, c13, c22, c23, c33 = c[0, 0], c[0, 1], c[0, 2], c[1, 1], c[1, 2], c[2, 2]
        c44, c55, c66 = c[3, 3], c[4, 4], c[5, 5]
        m = np.zeros((6, 6))
        m[0] = [0, 0, -p, 1 / c55, 0, 0]
        m[1] = [0, 0, -q, 0, 1 / c44, 0]
        m[2] = [c13 * p / c33, c23 * q / c33, 0, 0, 0, 1 / c33]
        m[3] = [c11 * p * p + c66 * q * q - (c13 * p) ** 2 / c33,
                c12 * p * q + c66 * p * q - c13 * p * c23 * q / c33,
                0, 0, 0, -c13 * p / c33]  # fmt: skip
        m[4] = [c66 * p * q + c12 * p * q - c23 * q * c13 * p / c33,
                c66 * p * p + c22 * q * q - (c23 * q) ** 2 / c33,
                0, 0, 0, -c23 * q / c33]  # fmt: skip
        m[5] = [0, 0, 0, p, q, 0]
        blocks.append((m, t, c))
    transfer = np.eye(6)
    for m, t, _ in blocks:
        transfer = expm(m * t) @ transfer
    start = np.zeros(6)
    start[:3] = np.linalg.solve(transfer[3:, :3], [0.0, 0.0, -q0])
    h = sum(t for _, t, _ in blocks)

    def at(z):
        state, base, c = start.copy(), -0.5 * h, blocks[-1][2]
        for m, t, layer in blocks:  # (the stiffness of the layer of z kept)
            c = layer
            if z <= base + t + 1e-12:
                state = expm(m * (z - base)) @ state
                break
            state = expm(m * t) @ state
            base += t
        u, v, w, txz, tyz, sz = state
        wz = (sz + c[0, 2] * p * u + c[1, 2] * q * v) / c[2, 2]
        return {"w": w, "sx": -c[0, 0] * p * u - c[0, 1] * q * v + c[0, 2] * wz,
                "txz": txz, "tyz": tyz}  # fmt: skip

    return at


def _elastica(k: float) -> tuple[float, float]:
    """The tip of the elastica of a cantilever of unit length under a dead end force
    across it, ``P L² / EI = k``: the shortening and the deflection (shooting)."""

    def f(s, y):
        return np.vstack([y[1], -k * np.cos(y[0])])

    s = np.linspace(0.0, 1.0, 201)
    sol = solve_bvp(f, lambda ya, yb: np.array([ya[0], yb[1]]), s, np.vstack([0.3 * s, 0 * s]),
                    tol=1e-10, max_nodes=100000)  # fmt: skip
    dz = quad(lambda t: np.sin(sol.sol(t)[0]), 0.0, 1.0, epsabs=1e-13)[0]
    dx = 1.0 - quad(lambda t: np.cos(sol.sol(t)[0]), 0.0, 1.0, epsabs=1e-13)[0]
    return dx, dz


def test_the_forces_and_tangent_are_those_of_the_energy():
    """On a plane and on a cylinder, two layers turned at 30 and -20 degrees, orders
    different for each component: the internal forces are the derivative of the energy
    of Green and Lagrange, the tangent that of the forces (central differences)."""
    material = Orthotropic(25.0, 1.0, 1.2, 0.5, 0.4, 0.2, 0.25, 0.2, 0.3)
    for surface in (Plane((1.0, 0.5)), Cylinder(2.0, 1.0, 0.6)):
        shell = Shell(surface, [Layer(material, 0.05, 30.0), Layer(material, 0.05, -20.0)],
                      [[3, 2, 2], [2, 3, 1], [3, 3, 2]])  # fmt: skip
        rng = np.random.default_rng(1)
        x = 0.05 * rng.normal(size=shell.dofs)
        d = rng.normal(size=shell.dofs)
        force, tangent = shell._internal(x)
        eps = 1e-6
        plus, _ = shell._internal(x + eps * d, tangent=False)
        minus, _ = shell._internal(x - eps * d, tangent=False)
        assert tangent @ d == pytest.approx((plus - minus) / (2 * eps), rel=1e-7, abs=1e-9)

        def energy(y, shell=shell):
            atoms = shell._evaluate(shell.volume, y)
            _, _, strain = shell._strain_parts(atoms, True)
            stress = np.einsum("pqtij,pqtj->pqti", shell._geo["stiffness"], strain)
            return 0.5 * np.sum(np.einsum("pqti,pqti->pqt", strain, stress) * shell._weights())

        assert force @ d == pytest.approx((energy(x + eps * d) - energy(x - eps * d)) / (2 * eps),
                                          rel=1e-7)  # fmt: skip


def test_a_patch_in_uniform_tension():
    """A block pulled by a uniform traction, its rigid motions held at points: the strain
    and the contraction of Poisson exact, to the penalty of the supports (1e-6)."""
    shell = Shell(Plane((1.0, 1.0)), [Layer(Orthotropic.isotropic(1.0, 0.3), 0.1)], orders(2, 3))
    shell.support("xi1-", "x").support((-1, -1, 0), "yz").support((-1, 1, 0), "z")
    shell.support((1, -1, 0), "z")
    shell.load("xi1+", (1.0, 0.0, 0.0))
    state = shell.static()
    u = state.displacement([[1.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    assert u[:, 0] == pytest.approx(1.0, rel=1e-5)
    assert u[1, 1] == pytest.approx(-0.3, rel=1e-5)
    assert u[1, 2] == pytest.approx(-0.3 * 0.05, rel=1e-5)
    assert state.stress([[0.3, 0.2, 0.5]])[0] == pytest.approx([1, 0, 0, 0, 0, 0], abs=1e-8)
    # the components along the axes, and a layer turned by 90 degrees: its stress along its
    # fibres is σ22 of the structure, across them σ11
    material = Orthotropic(3.0, 1.0, 1.0, 0.4, 0.4, 0.3, 0.2, 0.2, 0.3)
    turned = Shell(Plane((1.0, 1.0)), [Layer(material, 0.1, 90.0)], orders(2, 3),
                   components="cartesian")  # fmt: skip
    turned.support("xi1-", "x").support((-1, -1, 0), "yz").support((-1, 1, 0), "z")
    turned.support((1, -1, 0), "z")
    turned.load("xi1+", (1.0, 0.0, 0.0))
    local = turned.static().stress([[0.3, 0.2, 0.5]], axes="material")[0]
    assert local == pytest.approx([0, 1, 0, 0, 0, 0], abs=1e-6)


def test_pagano_exact_solution_of_a_thick_laminate():
    """A square cross-ply [0/90/0] (E_L/E_T = 25, G_LT/E_T = 0.5, G_TT/E_T = 0.2, ν = 0.25),
    a/h = 4, simply supported, under a sinusoidal pressure: Pagano's solution (0.801 and
    -0.755 for the stresses σx at the faces, 0.256 and 0.217 for the shear at the middle,
    2.006 for the deflection). The kinematics of the layers (cubic in each, continuous at
    the interfaces) give them within 0.5%, those of one expansion through the stack (order
    7) within a few per cent: the zigzag of the displacement escapes them."""
    material = Orthotropic(25.0, 1.0, 1.0, 0.5, 0.5, 0.2, 0.25, 0.25, 0.25)
    c0 = material.stiffness()
    c90 = c0[[1, 0, 2, 4, 3, 5]][:, [1, 0, 2, 4, 3, 5]]
    a, h, s = 4.0, 1.0, 4.0
    exact = _pagano([(c0, h / 3), (c90, h / 3), (c0, h / 3)], a, a)
    assert -exact(h / 2)["sx"] / s**2 == pytest.approx(0.801, abs=5e-4)
    assert exact(-h / 2)["sx"] / s**2 == pytest.approx(0.755, abs=5e-4)
    assert -exact(0.0)["txz"] / s == pytest.approx(0.256, abs=5e-4)
    assert -100 * exact(0.0)["w"] / s**4 == pytest.approx(2.006, abs=1e-3)
    stack = [Layer(material, h / 3, 0.0), Layer(material, h / 3, 90.0), Layer(material, h / 3, 0.0)]
    errors = {}
    for through, k in (("layers", 3), ("single", 7)):
        shell = Shell(Plane((a, a)), stack, orders(k, 10), through=through)
        shell.support("xi1-", "yz").support("xi1+", "yz").support("xi2-", "xz").support(
            "xi2+", "xz"
        )
        shell.load("top", lambda x, y, z: np.stack([0 * x, 0 * x, -np.sin(np.pi * x / a)
                                                    * np.sin(np.pi * y / a)], -1))  # fmt: skip
        state = shell.static()
        sigma = state.stress([[0, 0, 1], [0, 0, -1], [-1, 0, 0]], kind="pk2")
        w = state.displacement([[0, 0, 0]])[0, 2]
        values = np.array([sigma[0, 0], sigma[1, 0], sigma[2, 4], w])
        expected = np.array(
            [exact(h / 2)["sx"], exact(-h / 2)["sx"], exact(0.0)["txz"], exact(0.0)["w"]]
        )
        errors[through] = np.abs(values / expected - 1.0)
    assert errors["layers"].max() < 5e-3
    assert 5e-3 < errors["single"].max() < 0.06


def test_euler_column_and_frequency_of_a_cantilever():
    """A cantilever strip (ν = 0): its buckling under an end compression ``π² EI / (4 L²)``
    and ``9 π² EI / (4 L²)``, its first frequency ``1.8751² sqrt(EI / (ρ A L⁴))``."""
    length, width, h = 1.0, 0.05, 0.01
    material = Orthotropic.isotropic(1.0, 0.0, density=1.0)
    inertia = width * h**3 / 12
    for kinematics in ("fsdt", 2):
        shell = Shell(Plane((length, width)), [Layer(material, h)], orders(kinematics, (12, 2)))
        shell.support("xi1-", "xyz")
        shell.load("xi1+", (-1.0 / (width * h), 0.0, 0.0))
        factors = shell.buckling(modes=2).factors
        euler = np.pi**2 * inertia / (4 * length**2)
        assert factors == pytest.approx([euler, 9 * euler], rel=1e-3)
        omega = shell.frequencies(modes=1).factors[0]
        assert omega == pytest.approx(1.875104**2 * np.sqrt(inertia / (width * h)), rel=2e-3)


def test_the_elastica_of_a_cantilever():
    """A cantilever strip (ν = 0) under a dead force at its end, ``P L² / EI`` up to 3 (its
    tip turned by 56 degrees): the path of the arc-length method follows the elastica (by
    shooting) within 1e-3 with the normal displacement varying through the thickness; with
    the normal displacement uniform (first order), the normals cannot turn rigidly and the
    strip is stiffer, the more as it turns (Oliveri and Weaver)."""
    length, width, h = 1.0, 0.05, 0.01
    material = Orthotropic.isotropic(1.0, 0.0)
    inertia = width * h**3 / 12
    force = 3.0 * inertia / length**2
    tips = {}
    for kinematics in (2, "fsdt"):
        shell = Shell(Plane((length, width)), [Layer(material, h)], orders(kinematics, (12, 2)))
        shell.support("xi1-", "xyz")
        shell.load("xi1+", (0.0, 0.0, force / (width * h)))
        path = shell.path(
            until=1.0, increment=0.1, probes={"x": (1, 0, 0, "x"), "z": (1, 0, 0, "z")}
        )
        assert path.reason == "factor"
        tips[kinematics] = (path.probes["x"], path.probes["z"], path.factors)
    dx, dz, factors = tips[2]
    for k in (len(factors) // 2, -1):
        sx, sz = _elastica(3.0 * factors[k])
        assert -dx[k] == pytest.approx(sx, rel=1e-3)
        assert dz[k] == pytest.approx(sz, rel=1e-3)
    assert tips["fsdt"][1][-1] < 0.99 * dz[-1]


def test_scordelis_lo_roof():
    """Scordelis and Lo's roof (radius 25, length 50, opening 80 degrees, thickness 0.25,
    E = 4.32e8, ν = 0, its weight 90 per unit area, rigid diaphragms at its curved ends):
    the deflection at the middle of its free edge, 0.3024 (MacNeal and Harder 1985), within
    1%; the same roof as a rational Bézier patch (an arc exact through its weights)."""
    radius, length, h, angle = 25.0, 50.0, 0.25, np.radians(80.0)
    material = Orthotropic.isotropic(4.32e8, 0.0)
    half = 0.5 * angle
    points = np.array([[[x, -radius * np.sin(half), radius * np.cos(half)],
                        [x, 0.0, radius / np.cos(half)],
                        [x, radius * np.sin(half), radius * np.cos(half)]]
                       for x in (-0.5 * length, 0.5 * length)])  # fmt: skip
    weights = np.array([[1.0, np.cos(half), 1.0]] * 2)
    patch = Nurbs(points, weights)
    assert np.linalg.norm(patch.points([0.3, -0.7], [0.4, 0.9])[:, 1:], axis=1) == pytest.approx(
        radius
    )
    for surface in (Cylinder(radius, length, angle), patch):
        shell = Shell(surface, [Layer(material, h)], orders("fsdt", 12))
        shell.support("xi1-", "yz").support("xi1+", "yz").support((0, 0, 0), "x")
        shell.load("volume", (0.0, 0.0, -90.0 / h))
        w = shell.static().displacement([[0.0, 1.0, 0.0]])[0, 2]
        assert -w == pytest.approx(0.3024, rel=1e-2)


def test_surfaces():
    """The derivatives of the surfaces against central differences of their points; an
    annulus is flat, a plane maps its points back to its parameters."""
    rng = np.random.default_rng(2)
    a, b = rng.uniform(-0.9, 0.9, 5), rng.uniform(-0.9, 0.9, 5)
    blade = bezier(cases.BLADE)
    mapped = Mapped(lambda s, t: np.stack([s, t, s * t**2], -1))
    for surface in (Cylinder(2.0, 3.0, 1.0), Annulus(1.0, 2.0, 1.5, 0.3), blade, mapped,
                    Plane((2.0, 3.0), (1.0, 1.0, 0.0))):  # fmt: skip
        r, r1, _r2, r11, r12, r22 = surface.evaluate(a, b)
        h = 1e-5
        assert r1 == pytest.approx((surface.points(a + h, b) - surface.points(a - h, b)) / (2 * h),
                                   abs=1e-6 * max(1.0, np.abs(r).max()))  # fmt: skip
        d1 = surface.evaluate(a, b + h)[1] - surface.evaluate(a, b - h)[1]
        assert r12 == pytest.approx(d1 / (2 * h), abs=1e-4 * max(1.0, np.abs(r).max()))
        d2 = surface.evaluate(a, b + h)[2] - surface.evaluate(a, b - h)[2]
        assert r22 == pytest.approx(d2 / (2 * h), abs=1e-4 * max(1.0, np.abs(r).max()))
        assert np.all(np.isfinite(r11))
    assert np.abs(Annulus(1.0, 2.0).points(a, b)[:, 2]).max() == 0.0
    assert Plane((2.0, 4.0), (1.0, 1.0, 0.0)).parameters(2.0, 3.0) == pytest.approx((0.0, 0.0))


def test_the_tow_sheared_panels_of_the_paper():
    """Panels A and B of tow-sheared plies (Table 3 of the paper): the plate of the first
    order, its plies thickened where sheared and its bottom flat, buckles where the
    differential quadrature of Groh and Weaver does (each loaded edge displaced by 0.238
    mm against 0.239 for panel A, L/t = 100; 2 % above for panel B), and the shell in three
    dimensions as the plate (within 3%)."""
    panel, loads = cases.rts_panel("A", 100, order=14)
    plate = panel.buckling(loads, modes=1).factors[0]
    assert plate == pytest.approx(cases.TABLE3["A", 100]["dqm"], rel=1e-2)
    panel, loads = cases.rts_panel("B", 100, order=14)
    assert panel.buckling(loads, modes=1).factors[0] == pytest.approx(
        cases.TABLE3["B", 100]["dqm"], rel=2.5e-2)  # fmt: skip
    shell = cases.rts_shell("A", 100, "fsdt", 12)
    assert shell.volume.shape[0] == 2 * 15  # (the kink of the plies at the middle)
    assert shell.buckling(modes=1).factors[0] == pytest.approx(plate, rel=3e-2)


def test_the_cases_of_the_paper_build():
    """The slit ring, the hinged roof and the fan blade build and solve (a few steps): the
    ring lifts its pulled side, the roof yields under its point force, the blade bends
    under its pressure toward the deflections of Table 6 in their ratio."""
    ring, probes = cases.slit_annular_plate([[3, 8, 1]] * 3)
    path = ring.path(until=2.0, increment=1.0, probes=probes, steps=6)
    assert path.probes["A"][-1] > path.probes["B"][-1] > 0.0
    roof, probes = cases.hinged_roof(orders("fsdt", 6))
    linear = roof.static()
    assert linear.displacement([probes["centre"][:3]])[0, 2] < 0.0
    blade, probes = cases.fan_blade(orders("fsdt", 5))
    state = blade.static()
    a = state.displacement([probes["A"][:3]])[0, 2]
    b = state.displacement([probes["B"][:3]])[0, 2]
    assert a < b < 0.0
    assert cases.tip_thickness() == pytest.approx(23.0)


def test_shell_rejects():
    material = Orthotropic.isotropic(1.0, 0.3)
    with pytest.raises(ValueError, match="kinematics"):
        orders("sixth", 4)
    with pytest.raises(ValueError, match="reference surface"):
        Shell("plane", [Layer(material, 0.1)], orders(1, 3))
    with pytest.raises(ValueError, match="offset"):
        Shell(Plane((1, 1)), [Layer(material, 0.1)], orders(1, 3), offset="side")
    varying = parametric(lambda a, b: 0.1 + 0.05 * a)
    with pytest.raises(ValueError, match="proportions"):
        Shell(Plane((1, 1)), [Layer(material, varying), Layer(material, 0.1)], orders(1, 3),
              through="layers")  # fmt: skip
    shell = Shell(Plane((1, 1)), [Layer(material, 0.1)], orders(1, 3))
    with pytest.raises(ValueError, match="no support"):
        shell.static()
    shell.support("xi1-", "xyz")
    with pytest.raises(ValueError, match="no load"):
        shell.static()
    with pytest.raises(ValueError, match="components"):
        shell.support("xi1+", "uvw")
    with pytest.raises(ValueError, match="folds"):
        Shell(Cylinder(0.05, 1.0, 1.0), [Layer(material, 0.2)], orders(1, 3))


def test_the_page_of_panels_and_shells(tmp_path, monkeypatch):
    """docs/shells.md: its snippets run and print what the page says: the graded sandwich
    carries more at its denser edges and buckles a little before the uniform one, panel A
    buckles at 0.238 mm, the square plate kept straight follows Marguerre past its
    buckling, Scordelis and Lo's roof deflects by 0.301, the strip by 0.6033."""
    import re
    from pathlib import Path

    page = Path(__file__).resolve().parents[1] / "docs" / "shells.md"
    monkeypatch.chdir(tmp_path)
    namespace: dict = {"__name__": "page"}
    for block in re.findall(r"```python\n(.*?)```", page.read_text(encoding="utf-8"), re.S):
        exec(compile(block, str(page), "exec"), namespace)
    graded = namespace["Panel"](namespace["graded"], (400.0, 250.0), "SSSS", "DFDF", order=10)
    uniform = namespace["Panel"](namespace["uniform"], (400.0, 250.0), "SSSS", "DFDF", order=10)
    first = graded.buckling(shortening=(1.0, 0.0))
    assert first.factors[0] < uniform.buckling(shortening=(1.0, 0.0)).factors[0]
    n = first.prebuckling.resultants([200.0, 200.0], [10.0, 125.0])["N"][:, 0]
    assert n[0] < n[1] < 0.0
    assert namespace["panel"].buckling(shortening=(2.0, 0.0), modes=1).factors[0] == pytest.approx(
        0.238, abs=5e-4)  # fmt: skip
    path = namespace["path"]
    assert path.force[-1, 0] / path.force[1, 0] * path.factors[1] / namespace["critical"] == (
        pytest.approx(1.25, rel=3e-3))  # fmt: skip
    assert namespace["end"].probes["tip"][-1] == pytest.approx(_elastica(3.0)[1], rel=1e-3)


def test_the_snap_back_of_the_hinged_roof():
    """The hinged roof of the paper (first order, 6 polynomials): the arc length with its
    steps capped goes through its limit point, back along its snap-back (the centre
    rising again while the load falls), through its least load, negative, and up its
    stiffening branch to 3.5 kN."""
    roof, probes = cases.hinged_roof(orders("fsdt", 6))
    path = roof.path(until=3.5, increment=0.02, probes=probes, steps=300, max_length=1.5,
                     growth=1.5)  # fmt: skip
    assert path.reason == "factor"
    w = -path.probes["centre"]
    peak = int(np.argmax(np.diff(path.factors) < 0))
    assert path.factors[peak] > 0.4
    assert path.factors.min() < -0.2
    assert np.any(np.diff(w[peak:]) < -0.5)  # (the snap-back)
    assert w[-1] > 35.0 and path.factors[-1] == pytest.approx(3.5)
