"""Panels of plates whose stiffness and thickness vary over them (morphogen.shells): the
fields of their plates (graded architectures, laminates by the classical theory, tows
steered and sheared), their pre-buckling state and buckling, their vibrations, and their
paths of large deflection by the arc-length method; against the panels of uniform plates
(morphogen.homogenization.panels), closed forms (the uniform compression of an end
shortening, the lamination of a cross-ply, the post-buckling of a square plate kept
straight by Marguerre's solution) and an independent sine series of a plate graded across
its load."""

import numpy as np
import pytest

from helpers import box_mesh
from morphogen.homogenization.materials import Material
from morphogen.homogenization.panels import (
    panel_buckling,
    panel_deflection,
    panel_frequencies,
    panel_orders,
)
from morphogen.homogenization.plates import plate_stiffness
from morphogen.shells.fields import FunctionPlate, GradedPlate, LaminatePlate, UniformPlate
from morphogen.shells.materials import Anisotropic, Layer, Orthotropic, material
from morphogen.shells.panel import Loads, Panel
from morphogen.shells.paths import fitted_angle, linear_angle, parametric, sheared_thickness

STEEL = Material(young=1.0, poisson=0.3, density=1.0, expansion=1e-3)


def _plate(h: float) -> dict:
    mesh = box_mesh((2, 2, 4), upper=(0.1, 0.1, h), order=2)
    return plate_stiffness(mesh, {0: STEEL}, shear=True)


def _isotropic(young, poisson, h, *, density=0.0):
    """The stiffness of a homogeneous plate of Kirchhoff and Love at the points."""

    def function(x, y):
        e = np.broadcast_to(np.asarray(young(x, y) if callable(young) else young, dtype=float),
                            np.shape(x))  # fmt: skip
        a = np.array([[1.0, poisson, 0.0], [poisson, 1.0, 0.0], [0.0, 0.0, 0.5 * (1 - poisson)]])
        out = np.zeros((e.size, 6, 6))
        out[:, :3, :3] = (e.reshape(-1) * h / (1 - poisson**2))[:, None, None] * a
        out[:, 3:, 3:] = out[:, :3, :3] * h**2 / 12.0
        entries = {"tensor": out}
        if density:
            entries["mass_moments"] = np.tile([density * h, 0.0, density * h**3 / 12], (e.size, 1))
        return entries

    return FunctionPlate(function, keys=("mass_moments",) if density else ())


def test_a_uniform_panel_is_that_of_its_plate():
    """The homogenized plate of one cell everywhere: the panel under uniform resultants
    along its free edges buckles, deflects and vibrates as the panels of uniform plates
    (Kirchhoff and Love, and Reissner and Mindlin), to round-off; held in its plane and
    heated, its critical change of temperature is theirs."""
    plate = _plate(0.01)
    d = 0.01**3 / (12 * (1 - 0.3**2))
    for edges in ("SSSS", "CCCC", "CSFS"):
        for shear in (False, True):
            ref = panel_buckling(plate, (1.0, 1.5), edges, [-1.0, 0.0, 0.0], shear=shear).values
            new = Panel(plate, (1.0, 1.5), edges, shear=shear).buckling(resultants=(-1, 0, 0))
            assert new.factors[:3] == pytest.approx(ref[:3], rel=1e-9)
    for edges in ("SSSS", "CCCC"):
        ref = panel_deflection(plate, (1.0, 1.0), edges, 1.0, shear=False)
        state = Panel(plate, (1.0, 1.0), edges, shear=False).static(pressure=1.0)
        assert state.centre == pytest.approx(ref.centre, rel=1e-10)
        assert state.centre * d == pytest.approx({"SSSS": 0.00406235, "CCCC": 0.00126532}[edges],
                                                 rel=1e-4)  # fmt: skip
    ref = panel_frequencies(plate, (1.0, 1.0), "CCCC", modes=3, shear=False).values
    new = Panel(plate, (1.0, 1.0), "CCCC", shear=False).frequencies(modes=3).factors
    assert new == pytest.approx(ref, rel=1e-9)
    ref = panel_buckling(plate, (1.0, 1.0), "SSSS", temperature=1.0, held="plane", shear=False)
    new = Panel(plate, (1.0, 1.0), "SSSS", "HHHH", shear=False).buckling(temperature=1.0)
    assert new.factors[0] == pytest.approx(ref.values[0], rel=1e-9)
    assert new.factors[0] == pytest.approx(np.pi**2 * 0.01**2 / (6 * 1.3 * 1e-3), rel=1e-8)


def test_the_shortening_of_a_panel():
    """Its loaded edges displaced, the others free: the membrane force is the uniform
    ``N11 = -E h Δ / a`` of the state before buckling, and the critical shortening that of
    the uniform compression, ``k π² D / (E h b²) a`` for a simply supported plate, ``k =
    min (m b / a + a / (m b))²``; kept straight, the unloaded edges change neither. Under
    half its buckling shortening, the square of its first frequency is halved."""
    e, nu, h = 1.0, 0.3, 0.01
    d = e * h**3 / (12 * (1 - nu**2))
    plate = _isotropic(e, nu, h, density=1.0)
    k = min((m * 1.2 + 1 / (m * 1.2)) ** 2 for m in (1, 2, 3))
    for inplane in ("DFDF", "DSDS"):
        panel = Panel(plate, (1.0, 1.2), "SSSS", inplane, shear=False)
        buckling = panel.buckling(shortening=(1.0, 0.0))
        assert buckling.factors[0] == pytest.approx(k * np.pi**2 * d / (e * h * 1.2**2), rel=1e-8)
        n = buckling.prebuckling.resultants([0.1, 0.5, 0.9], [0.2, 0.6, 1.1])["N"]
        assert n[:, 0] == pytest.approx(-e * h * 1.0, rel=1e-9)
        assert np.abs(n[:, 1:]).max() < 1e-9 * e * h
    # the unloaded edges held across: the biaxial compression N22 = ν N11 of the plate
    # that cannot widen, N11 = -E h Δ / (a (1 - ν²))
    held = Panel(plate, (1.0, 1.2), "SSSS", "DNDN", shear=False).buckling(shortening=(1.0, 0.0))
    n = held.prebuckling.resultants([0.3, 0.6], [0.4, 0.9])["N"]
    assert n[:, 0] == pytest.approx(-e * h / (1 - nu**2), rel=1e-9)
    assert n[:, 1] == pytest.approx(nu * n[:, 0], rel=1e-9)
    waves = [(m, j) for m in (1, 2, 3) for j in (1, 2)]
    exact = min(np.pi**2 * d * (m**2 + j**2 / 1.44) ** 2 * (1 - nu**2)
                / (e * h * (m**2 + nu * j**2 / 1.44)) for m, j in waves)  # fmt: skip
    assert held.factors[0] == pytest.approx(exact, rel=1e-8)
    panel = Panel(plate, (1.0, 1.0), "SSSS", "DSDS", shear=False)
    earlier = panel.static(shortening=(1.0, 0.0))
    panel.static(shortening=(3.0, 0.0))  # (a state keeps the loads of its analysis)
    assert earlier.fields([0.0], [0.5])["u1"][0] == pytest.approx(0.5, rel=1e-12)
    critical = panel.buckling(shortening=(1.0, 0.0)).factors[0]
    first = panel.frequencies(modes=1).factors[0]
    loaded = panel.frequencies(shortening=(0.5 * critical, 0.0), modes=1).factors[0]
    assert (loaded / first) ** 2 == pytest.approx(0.5, rel=1e-8)


def test_long_and_wide_panels():
    """A long panel (a/b = 8) and a wide one (b/a = 8), simply supported, shortened along
    their length, their other edges free: by default as many polynomials along their
    length as the half-waves of their modes need (18 there), their critical shortening that
    of the uniform compression within 1e-4, where ten polynomials along each edge are 3 %
    too high; the plate of one cell everywhere, the panels of homogenization.panels of the
    same orders to round-off."""
    e, nu, h = 1.0, 0.3, 0.01
    d = e * h**3 / (12 * (1 - nu**2))
    plate = _isotropic(e, nu, h)
    k = min((m / 8 + 8 / m) ** 2 for m in range(1, 20))
    exact = k * np.pi**2 * d / (e * h) * 8
    for size, inplane, shortening in (((8.0, 1.0), "DFDF", (1.0, 0.0)),
                                      ((1.0, 8.0), "FDFD", (0.0, 1.0))):  # fmt: skip
        panel = Panel(plate, size, "SSSS", inplane, shear=False)
        assert panel.orders == ((18, 10) if size[0] > size[1] else (10, 18))
        found = panel.buckling(shortening=shortening, modes=1).factors[0]
        assert found == pytest.approx(exact, rel=1e-4)
        ten = Panel(plate, size, "SSSS", inplane, shear=False, order=10)
        assert ten.buckling(shortening=shortening, modes=1).factors[0] / exact - 1 > 0.03
    cell = _plate(0.01)
    for shear in (False, True):
        panel = Panel(cell, (8.0, 1.0), "SSSS", shear=shear)
        assert panel.orders == panel_orders(cell, (8.0, 1.0), shear=shear)
        ref = panel_buckling(cell, (8.0, 1.0), "SSSS", [-1.0, 0.0, 0.0], modes=2, shear=shear)
        found = panel.buckling(resultants=(-1, 0, 0), modes=2).factors
        assert found == pytest.approx(ref.values, rel=1e-10)


def test_the_orders_follow_the_load():
    """A long panel (a/b = 4) of the plate of one cell, of Kirchhoff and Love, under a
    compression with a tension across it twice as large (resultants on its edges): its
    buckling solved on a panel of as many polynomials as the load needs (those of the
    panels of homogenization.panels, whose factor it gives to round-off; 20 along it, where
    the plate alone takes 10), kept for that load; the panel's own orders, and its static
    state, unchanged."""
    cell = _plate(0.01)
    panel = Panel(cell, (4.0, 1.0), "SSSS", shear=False)
    found = panel.buckling(resultants=(-1.0, 2.0, 0.0), modes=1)
    grown = found.prebuckling.panel
    assert panel.orders == (10, 10)
    assert grown.orders == (20, 10)
    ref = panel_buckling(cell, (4.0, 1.0), "SSSS", [-1.0, 2.0, 0.0], modes=1, shear=False)
    assert found.factors[0] == pytest.approx(ref.values[0], rel=1e-10)
    ten = panel_buckling(cell, (4.0, 1.0), "SSSS", [-1.0, 2.0, 0.0], modes=1, shear=False,
                         order=10)  # fmt: skip
    assert ten.values[0] / found.factors[0] - 1 > 0.01
    assert panel.buckling(resultants=(-1.0, 2.0, 0.0), modes=1).prebuckling.panel is grown
    assert panel.static(resultants=(-1.0, 2.0, 0.0)).panel is panel


def test_the_orders_follow_the_modes_asked():
    """The four lowest load factors of a long panel (a/b = 4) of the plate of one cell, of
    Kirchhoff and Love, under a compression along it: solved on a panel of as many
    polynomials as those modes need (those of homogenization.panels, whose factors it gives
    to round-off), where one mode asked keeps the panel; a path from the first of those
    modes, its coefficients those of that panel, follows it on that panel."""
    cell = _plate(0.01)
    panel = Panel(cell, (4.0, 1.0), "SSSS", shear=False)
    one = panel.buckling(resultants=(-1.0, 0.0, 0.0), modes=1)
    assert one.panel is panel
    found = panel.buckling(resultants=(-1.0, 0.0, 0.0), modes=4)
    assert found.panel.orders[0] > panel.orders[0]
    ref = panel_buckling(cell, (4.0, 1.0), "SSSS", [-1.0, 0.0, 0.0], modes=4, shear=False)
    assert ref.orders == found.panel.orders
    assert found.factors == pytest.approx(ref.values, rel=1e-10)
    path = panel.path(resultants=(-1.0, 0.0, 0.0), until=0.2, increment=0.1, steps=3,
                      imperfection=1e-3 * found.modes[:, 0])  # fmt: skip
    assert path.states[-1].panel is found.panel


def _sine_series(young, h, a, b, waves, terms=40):
    """The critical shortening of a plate simply supported, its Young's modulus a function
    of ``y`` (ν = 0) and its unloaded edges free: the deflection ``sin(mπx/a) f(y)``, ``f``
    a sine series, and the energies integrated along ``y`` alone."""
    gauss, weight = np.polynomial.legendre.leggauss(400)
    y, w = 0.5 * b * (gauss + 1), 0.5 * b * weight
    j = np.arange(1, terms + 1)
    f = np.sin(np.outer(j, y) * np.pi / b)
    df = np.cos(np.outer(j, y) * np.pi / b) * (j[:, None] * np.pi / b)
    d2f = -f * (j[:, None] * np.pi / b) ** 2
    e = young(0.0, y)
    best = np.inf
    for m in range(1, waves + 1):
        k = m * np.pi / a
        stiffness = ((f * w * e) @ f.T * k**4 + (d2f * w * e) @ d2f.T
                     + 2 * k**2 * (df * w * e) @ df.T) * h**3 / 12  # fmt: skip
        geometric = (f * w * e) @ f.T * h * k**2 / a
        best = min(
            best, float(np.min(np.linalg.eigvals(np.linalg.solve(geometric, stiffness)).real))
        )
    return best


def test_a_panel_graded_across_its_load():
    """A plate whose Young's modulus varies across its load, ``E(y) = 1 + 0.6 sin(πy/b)``
    (ν = 0), shortened along ``x``: its membrane force is ``-E(y) h Δ / a`` everywhere, not
    uniform, and its critical shortening that of the sine series of its deflection along
    ``y`` (an independent solution of the separated problem), to 1e-6."""
    h, a, b = 0.01, 1.4, 1.0

    def young(x, y):
        return 1.0 + 0.6 * np.sin(np.pi * np.asarray(y) / b) + 0 * np.asarray(x)

    panel = Panel(_isotropic(young, 0.0, h), (a, b), "SSSS", "DFDF", shear=False, order=14)
    buckling = panel.buckling(shortening=(1.0, 0.0))
    x = np.array([0.2, 0.7, 1.1, 0.4])
    y = np.array([0.1, 0.5, 0.8, 0.95])
    n = buckling.prebuckling.resultants(x, y)["N"]
    assert n[:, 0] == pytest.approx(-young(x, y) * h / a, rel=1e-8)
    assert buckling.factors[0] == pytest.approx(_sine_series(young, h, a, b, waves=3), rel=1e-6)


def test_laminates_by_the_classical_theory():
    """A cross-ply [0/90]s: its A and D those of the reduced stiffnesses of its plies, no
    coupling; described about its bottom face, ``B = A h / 2`` and the first moment of its
    mass ``ρ h² / 2``; an isotropic layer held flat and heated, ``N = -E α h / (1 - ν)``.
    Tows sheared along a steered path thicken as ``t0 / cos θ``: the field knows its kink.
    The materials of a ply from its engineering constants, a 6 x 6 stiffness, a morphoGen
    material or anything with the attributes of a ply."""
    ply = Orthotropic.transversely_isotropic(150e9, 8.8e9, 4.8e9, 0.35, G23=4.0e9, density=1500.0,
                                             expansion=(-1e-6, 3e-5))  # fmt: skip
    t = 0.25e-3
    q = ply.reduced()
    q90 = q[[1, 0, 2]][:, [1, 0, 2]]
    stack = [Layer(ply, t, 0.0), Layer(ply, t, 90.0), Layer(ply, t, 90.0), Layer(ply, t, 0.0)]
    middle = LaminatePlate(stack).at([0.3], [0.2])
    abd = middle["tensor"][0]
    top = np.abs(abd).max()
    assert abd[:3, :3] == pytest.approx(2 * t * (q + q90), rel=1e-12, abs=1e-12 * top)
    assert np.abs(abd[:3, 3:]).max() < 1e-9 * np.abs(abd).max()
    d = 2 * q * ((2 * t) ** 3 - t**3) / 3 + 2 * q90 * t**3 / 3
    assert abd[3:, 3:] == pytest.approx(d, rel=1e-12, abs=1e-12 * np.abs(d).max())
    shear = 5 / 6 * 2 * t * (4.8e9 + 4.0e9)  # (G13 of the 0° plies, G23 of the 90°, and back)
    assert middle["shear_stiffness"][0] == pytest.approx(np.diag([shear, shear]), rel=1e-12,
                                                         abs=1e-12 * shear)  # fmt: skip
    bottom = LaminatePlate(stack, reference="bottom").at([0.3], [0.2])
    assert bottom["tensor"][0, :3, 3:] == pytest.approx(abd[:3, :3] * 2 * t, rel=1e-12,
                                                        abs=1e-12 * top * t)  # fmt: skip
    assert bottom["mass_moments"][0] == pytest.approx(
        [1500 * 4 * t, 1500 * 8 * t**2, 1500 * 64 * t**3 / 3]
    )
    iso = Orthotropic.isotropic(1.0, 0.3, expansion=1e-3)
    heated = LaminatePlate([Layer(iso, 0.01)]).at([0.0], [0.0])["thermal_resultants"][0]
    assert heated[:2] == pytest.approx(-1e-3 * 0.01 / 0.7, rel=1e-12)
    path = linear_angle(45.0, 0.0, length=1.0, origin=(0.5, 0.0))
    sheared = LaminatePlate([Layer(ply, sheared_thickness(t, path), path)])
    assert sheared.breaks == {"x": (0.5,)}
    assert sheared.at([0.5, 0.0, 0.25], [0.3] * 3)["thickness"] == pytest.approx(
        [t * np.sqrt(2), t, t / np.cos(np.radians(22.5))], rel=1e-12)  # fmt: skip
    assert material(ply) is ply
    assert material(STEEL).young_reference() == pytest.approx(1.0)
    assert material(np.diag([2.0] * 6)).reduced() == pytest.approx(np.diag([2.0] * 3))

    class Ply:  # (the attributes of a ply)
        E1, E2, G12, nu12, G13, G23, density = 150e9, 8.8e9, 4.8e9, 0.35, 4.8e9, 4.0e9, 1500.0

    assert material(Ply()).reduced() == pytest.approx(q, rel=1e-12)
    assert Anisotropic(ply.stiffness()).reduced() == pytest.approx(q, rel=1e-10)
    fitted = fitted_angle([(-1, -1), (1, -1), (-1, 1), (1, 1)], [0.0, 10.0, 20.0, 30.0], degree=1)
    assert fitted(None, None, xi=(np.array([0.0]), np.array([0.0]))) == pytest.approx([15.0])
    assert parametric(lambda a, b: a + b)(None, None, xi=(1.0, 2.0)) == pytest.approx(3.0)


def test_graded_plates():
    """A graded architecture from the plates of its cell at a few values of a parameter:
    those plates where the parameter takes their values, monotone in between, linear or
    cubic; the range of the plates computed is not left."""
    plates = [_isotropic(e, 0.3, 0.01).at([0.0], [0.0]) for e in (1.0, 2.0, 4.0)]
    plates = [{k: v[0] for k, v in p.items()} for p in plates]
    for kind in ("pchip", "linear"):
        graded = GradedPlate([0.0, 0.5, 1.0], plates, lambda x, y: x, kind=kind)
        values = graded.at([0.0, 0.5, 1.0, 0.75], [0.0] * 4)["tensor"][:, 0, 0]
        assert values[:3] == pytest.approx([p["tensor"][0, 0] for p in plates], rel=1e-12)
        assert values[1] < values[3] < values[2]
    with pytest.raises(ValueError, match="leaves"):
        GradedPlate([0.0, 1.0], plates[:2], 2.0).at([0.0], [0.0])
    uniform = UniformPlate(plates[0])
    assert uniform.at([0.0, 1.0], [0.0, 0.0])["tensor"].shape == (2, 6, 6)


def test_the_post_buckling_of_a_square_plate():
    """A square plate simply supported, shortened, all its edges kept straight (Marguerre
    1937): past its buckling, its force ``P / P_cr = (1 + Δ / Δ_cr) / 2`` (half the
    stiffness) and the deflection at its centre ``sqrt(8 (σ - σ_cr) / E) a / π`` of the
    one-term solution, exact at the bifurcation; the arc-length method follows the path
    through it from a small imperfection (the first mode, 0.001 h)."""
    e, nu, h = 1.0, 0.3, 0.01
    panel = Panel(_isotropic(e, nu, h), (1.0, 1.0), "SSSS", "DSDS", shear=False, order=8)
    critical = panel.buckling(shortening=(1.0, 0.0)).factors[0]
    path = panel.path(shortening=(1.0, 0.0), until=1.5 * critical, increment=0.2 * critical,
                      imperfection=1e-3 * h)  # fmt: skip
    assert path.reason == "factor"
    assert path.factors[-1] == pytest.approx(1.5 * critical, rel=1e-12)
    ratio = path.shortening[:, 0] / critical
    force = path.force[:, 0] / (e * h * critical)
    before = ratio < 0.8
    assert force[before] == pytest.approx(ratio[before], rel=1e-3)
    after = ratio > 1.15
    assert after.sum() >= 2
    assert force[after] == pytest.approx(0.5 * (1 + ratio[after]), rel=3e-3)
    sigma = force[after] * e * critical
    expected = np.sqrt(8 * (sigma - e * critical) / e) / np.pi
    assert np.abs(path.centre[after]) == pytest.approx(expected, rel=1.5e-2)


def test_a_tow_steered_panel_under_pressure():
    """A tow-steered panel, its plies [0 ± ⟨45|0⟩]s sheared and thickened at its middle and
    flat on its bottom face: its stiffness varies and couples membrane and bending, so a
    pressure bends and stretches it at once; its linear deflection grows with the
    pressure, and its path of large deflection stiffens (the membrane) past the linear
    one."""
    ply = Orthotropic.transversely_isotropic(150e9, 8.8e9, 4.8e9, 0.35, G23=4.0e9)
    t0 = 2.5e-3
    plus = linear_angle(45.0, 0.0, length=1.0, origin=(0.5, 0.5))
    minus = linear_angle(45.0, 0.0, length=1.0, origin=(0.5, 0.5), sign=-1)
    thick = sheared_thickness(t0, plus)
    stack = [Layer(ply, thick, plus), Layer(ply, thick, minus), Layer(ply, thick, minus),
             Layer(ply, thick, plus)]  # fmt: skip
    plate = LaminatePlate(stack, reference="bottom")
    panel = Panel(plate, (1.0, 1.0), "CCCC", "HHHH", order=8)
    assert panel.weights.size == 2 * 14 * 14  # (the intervals along x split at the kink)
    linear = panel.static(pressure=1e4)
    assert linear.centre > 0.0
    assert np.abs(linear.resultants([0.5], [0.5])["N"]).max() > 0.0
    path = panel.path(pressure=1e5, until=1.0, increment=0.1)
    assert path.reason == "factor"
    assert path.centre[-1] < 10 * linear.centre
    assert np.all(np.diff(path.centre) > 0.0)


def test_panel_rejects():
    plate = _isotropic(1.0, 0.3, 0.01)
    with pytest.raises(ValueError, match="inplane"):
        Panel(plate, (1, 1), "SSSS", "DXDF")
    with pytest.raises(ValueError, match="slide"):
        Panel(plate, (1, 1), "SSSS", "SHSH")
    with pytest.raises(ValueError, match="displaced edges"):
        Panel(plate, (1, 1), "SSSS", "FFFF").static(shortening=(1.0, 0.0))
    with pytest.raises(ValueError, match="hold it"):
        Panel(plate, (1, 1), "FFFF", "HHHH").static(pressure=1.0)
    with pytest.raises(ValueError, match="no mode"):
        Panel(plate, (1, 1), "SSSS", "DFDF").buckling(shortening=(-1.0, 0.0))
    with pytest.raises(ValueError, match="expands"):
        Panel(plate, (1, 1), "SSSS", "HHHH").buckling(temperature=1.0)
    with pytest.raises(ValueError, match="not both"):
        Panel(plate, (1, 1)).static(Loads(pressure=1.0), pressure=2.0)
    with pytest.raises(ValueError, match="positive"):
        Layer(Orthotropic.isotropic(1.0, 0.3), -1.0)
    with pytest.raises(ValueError, match="definite"):
        Anisotropic(-np.eye(6))
