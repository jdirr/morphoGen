"""Rectangular panels of homogenized plates: their buckling, vibrations and deflection by
the method of Ritz, against the classical solutions of Kirchhoff and Love's plates (Navier's
and Levy's, the tables of Timoshenko and Gere, of Timoshenko and Woinowsky-Krieger and of
Leissa), the waves and the global buckling of the homogenized plate of Reissner and
Mindlin (simply supported, its modes those of the waves at (mπ/a, nπ/b)), a sandwich, a
heated panel, and the reference plane of an unsymmetric description; their collapse by
Johansen's yield lines against the closed forms of their mechanisms."""

import numpy as np
import pytest
from scipy.linalg import eigh

from helpers import box_mesh
from morphogen.homogenization.materials import Material
from morphogen.homogenization.panels import (
    panel_buckling,
    panel_collapse,
    panel_deflection,
    panel_frequencies,
    panel_orders,
)
from morphogen.homogenization.plate_buckling import homogenized_buckling
from morphogen.homogenization.plates import plate_stiffness, plate_waves
from morphogen.laminates.clt import Laminate
from morphogen.laminates.optimize import whitney_buckling
from morphogen.laminates.plies import Ply

STEEL = Material(young=1.0, poisson=0.3, density=1.0, expansion=1e-3)


def _plate(h: float) -> dict:
    """The homogenized plate of a homogeneous cell of the thickness h."""
    mesh = box_mesh((2, 2, 4), upper=(0.1, 0.1, h), order=2)
    return plate_stiffness(mesh, {0: STEEL}, shear=True)


def test_the_panels_of_a_thin_plate():
    """A thin square (h/a = 0.01), Kirchhoff and Love: its buckling under a compression N11
    (k = N a² / π² D: 4 simply supported, 10.07 clamped) and under a shear (9.34 and 14.64;
    Timoshenko and Gere's 14.71 an upper bound of few terms); its frequencies (simply
    supported those of the waves of its plate, its rotary inertia with them; clamped and
    cantilevered λ² = ω a² sqrt(m / D) = 35.985 and 3.471, Leissa's 3.4917 an upper bound);
    its deflection under a uniform pressure (0.00406 and 0.00126532 q a⁴ / D); under half
    its buckling load, the ω² of its first mode halved."""
    h = 0.01
    plate = _plate(h)
    d = h**3 / (12 * (1 - 0.3**2))
    unit = np.pi**2 * d

    def k(edges, forces):
        return panel_buckling(plate, (1.0, 1.0), edges, forces, shear=False).values[0] / unit

    assert k("SSSS", [-1.0, 0.0, 0.0]) == pytest.approx(4.0, rel=1e-8)
    assert k("CCCC", [-1.0, 0.0, 0.0]) == pytest.approx(10.07, rel=1e-3)
    assert k("SSSS", [0.0, 0.0, -1.0]) == pytest.approx(9.34, rel=2e-3)
    assert k("CCCC", [0.0, 0.0, -1.0]) == pytest.approx(14.64, rel=1e-3)
    assert k("SSSS", [-1.0, -1.0, 0.0]) == pytest.approx(2.0, rel=1e-8)
    assert k("CCCC", [-1.0, -1.0, 0.0]) == pytest.approx(5.31, rel=2e-3)

    def lam(edges, modes=1):
        omega = panel_frequencies(plate, (1.0, 1.0), edges, modes=modes, shear=False).values
        return omega * np.sqrt(h / d)

    waves = plate_waves(plate, [[np.pi, np.pi]], shear=False)[0, 0]
    assert lam("SSSS")[0] == pytest.approx(waves * np.sqrt(h / d), rel=1e-8)
    assert lam("CCCC")[0] == pytest.approx(35.985, rel=2e-4)
    assert lam("CFFF", 2) == pytest.approx([3.471, 8.507], rel=1e-3)
    for edges, alpha in (("SSSS", 0.00406235), ("CCCC", 0.00126532)):
        deflection = panel_deflection(plate, (1.0, 1.0), edges, 1.0, shear=False)
        assert deflection.max * d == pytest.approx(alpha, rel=1e-4)
        assert deflection.centre == pytest.approx(deflection.max, rel=1e-6)
    critical = panel_buckling(plate, (1.0, 1.0), "SSSS", [-1.0, 0, 0], shear=False).values[0]
    first = panel_frequencies(plate, (1.0, 1.0), "SSSS", modes=1, shear=False).values[0]
    loaded = panel_frequencies(plate, (1.0, 1.0), "SSSS", modes=1, shear=False,
                               resultants=[-0.5 * critical, 0, 0]).values[0]  # fmt: skip
    assert (loaded / first) ** 2 == pytest.approx(0.5, rel=1e-8)


def test_the_panels_of_a_thick_plate():
    """A thick rectangle (1 x 1.5, h = 0.1) of Reissner and Mindlin, simply supported: its
    load factors and its frequencies those of the global buckling and of the flexural
    waves of its homogenized plate at (mπ/a, nπ/b), Navier's solution, within 1e-5."""
    plate = _plate(0.1)
    a, b = 1.0, 1.5
    pairs = [(m, n) for m in range(1, 4) for n in range(1, 4)]
    ks = [[m * np.pi / a, n * np.pi / b] for m, n in pairs]
    navier = np.sort(homogenized_buckling(plate, [-1.0, 0, 0], ks))[:3]
    panel = panel_buckling(plate, (a, b), "SSSS", [-1.0, 0, 0], modes=3, order=12)
    assert panel.values == pytest.approx(navier, rel=1e-5)
    flexural = np.sort([plate_waves(plate, [k])[0, 0] for k in ks])[:4]
    omega = panel_frequencies(plate, (a, b), "SSSS", modes=4, order=12).values
    assert omega == pytest.approx(flexural, rel=1e-5)
    shape = panel.shapes[0]  # (one half wave each way, the largest one at the middle)
    assert shape.shape == (41, 41) and np.abs(shape).max() == pytest.approx(1.0)
    assert np.unravel_index(np.argmax(np.abs(shape)), shape.shape) == (20, 20)


def test_the_thermal_buckling_of_panels():
    """A thin square held in its plane by its edges and heated: simply supported, its
    critical change of temperature Kirchhoff's π² h² / (6 (1 + ν) α a²) to round-off;
    clamped, that of its equibiaxial compression (5.31 π² D / a², Timoshenko and Gere); its
    swelling as its expansion; a panel with a free edge cannot be held."""
    h = 0.01
    plate = _plate(h)
    simple = panel_buckling(plate, (1.0, 1.0), "SSSS", temperature=1.0, held="plane",
                            shear=False).values[0]  # fmt: skip
    assert simple == pytest.approx(np.pi**2 * h**2 / (6 * 1.3 * 1e-3), rel=1e-10)
    clamped = panel_buckling(plate, (1.0, 1.0), "CCCC", temperature=1.0, held="plane",
                             shear=False).values[0]  # fmt: skip
    pressed = panel_buckling(plate, (1.0, 1.0), "CCCC", [-1.0, -1.0, 0.0], shear=False)
    assert clamped * 1e-3 * h / 0.7 == pytest.approx(pressed.values[0], rel=1e-9)
    wet = Material(young=1.0, poisson=0.3, density=1.0, swelling=1e-3)
    swollen = plate_stiffness(box_mesh((2, 2, 4), upper=(0.1, 0.1, h), order=2), {0: wet})
    assert panel_buckling(swollen, (1.0, 1.0), "SSSS", content=1.0, held="plane",
                          shear=False).values[0] == pytest.approx(simple, rel=1e-9)  # fmt: skip
    with pytest.raises(ValueError, match="all its edges"):
        panel_buckling(plate, (1.0, 1.0), "SSSF", temperature=1.0, held="plane")


def test_the_panels_of_a_sandwich():
    """A sandwich (faces 250 times stiffer than its core): long, simply supported, its
    buckling the lowest of its homogenized plate at (mπ/a, nπ/a) — two half waves along the
    compression, its shear in series with its bending softening the shorter waves more
    (Kirchhoff's plate 1.6 times as strong at 20 times its thickness); short, simply
    supported or clamped, its load tends to the shear stiffness F of its core from above
    (shear crimping, whatever its supports)."""
    face = Material(young=50.0, poisson=0.3, density=1.0)
    core = Material(young=0.2, poisson=0.25, density=0.1)
    tf, c = 0.05, 0.8
    mesh = box_mesh((2, 2, 18), upper=(0.2, 0.2, 2 * tf + c), order=2,
                    phase=lambda x: ((x[:, 2] < tf) | (x[:, 2] > tf + c)).astype(int))  # fmt: skip
    sandwich = plate_stiffness(mesh, {0: core, 1: face}, shear=True)
    side = 20.0
    long = panel_buckling(sandwich, (side, side), "SSSS", [-1.0, 0, 0]).values[0]
    ks = [[m * np.pi / side, n * np.pi / side] for m in range(1, 4) for n in range(1, 4)]
    navier = homogenized_buckling(sandwich, [-1.0, 0, 0], ks)
    assert long == pytest.approx(navier.min(), rel=1e-6) and int(np.argmin(navier)) == 3
    kirchhoff = panel_buckling(sandwich, (side, side), "SSSS", [-1.0, 0, 0], shear=False)
    assert kirchhoff.values[0] > 1.6 * long
    f = sandwich["shear_stiffness"][0, 0]
    for edges in ("SSSS", "CCCC"):
        short = panel_buckling(sandwich, (2.0, 2.0), edges, [-1.0, 0, 0], order=12).values[0]
        assert f < short < 1.005 * f


def test_the_reference_plane_of_a_panel():
    """The same plate described about its lower face (its coupling B and the first moment
    of its mass not zero, the displacements of its plane among the fields of its panels):
    its panels those described about its middle — simply supported to 1e-6; with free edges
    within 2e-4 (the polynomials of its displacements in its plane one degree short of the
    rotations that they carry, converging with the order) —, its rigid motions in its plane
    left out orthogonally to its mass."""
    mesh = box_mesh((2, 2, 4), upper=(0.1, 0.1, 0.05), order=2)
    middle = plate_stiffness(mesh, {0: STEEL}, shear=True)
    lower = plate_stiffness(mesh, {0: STEEL}, shear=True, reference=0.0)
    assert np.abs(lower["B"]).max() > 1e-4 and lower["mass_moments"][1] > 0.0
    for shear in (False, True):
        for edges, tol in (("SSSS", 1e-6), ("CSCF", 2e-4), ("CFFF", 2e-4)):
            mid = panel_frequencies(middle, (1.0, 0.8), edges, modes=4, shear=shear).values
            low = panel_frequencies(lower, (1.0, 0.8), edges, modes=4, shear=shear).values
            assert low == pytest.approx(mid, rel=tol)
        for edges in ("SSSS", "CSCS"):
            forces = [-1.0, -0.5, 0.2]
            assert panel_buckling(lower, (1.0, 0.8), edges, forces, shear=shear).values[:2] == (
                pytest.approx(panel_buckling(middle, (1.0, 0.8), edges, forces,
                                             shear=shear).values[:2], rel=1e-4))  # fmt: skip
            assert panel_deflection(lower, (1.0, 0.8), edges, shear=shear).centre == (
                pytest.approx(panel_deflection(middle, (1.0, 0.8), edges, shear=shear).centre,
                              rel=1e-4))  # fmt: skip


def test_panel_rejects():
    plate = _plate(0.01)
    with pytest.raises(ValueError, match="four letters"):
        panel_buckling(plate, (1.0, 1.0), "SSXS", [-1.0, 0, 0])
    with pytest.raises(ValueError, match="size"):
        panel_buckling(plate, (1.0, -1.0), "SSSS", [-1.0, 0, 0])
    with pytest.raises(ValueError, match="supports"):
        panel_buckling(plate, (1.0, 1.0), "SFFF", [-1.0, 0, 0])
    with pytest.raises(ValueError, match="supports"):
        panel_deflection(plate, (1.0, 1.0), "FFFF")
    with pytest.raises(ValueError, match="nothing compresses"):
        panel_buckling(plate, (1.0, 1.0), "SSSS", [1.0, 0, 0])
    with pytest.raises(ValueError, match="membrane forces"):
        panel_buckling(plate, (1.0, 1.0), "SSSS")
    light = plate_stiffness(box_mesh((2, 2, 2), upper=(0.1, 0.1, 0.01), order=2),
                            {0: Material(young=1.0, poisson=0.3)})  # fmt: skip
    with pytest.raises(ValueError, match="mass"):
        panel_frequencies(light, (1.0, 1.0), "SSSS")
    free = panel_frequencies(plate, (1.0, 1.0), "FFFF", modes=4, shear=False).values
    assert free[:3] == pytest.approx(0.0, abs=1e-4 * free[3])  # (its three rigid motions)
    for order in (1, (12, 1), (10.5, 10), (10, 10, 10)):
        with pytest.raises(ValueError, match="two polynomials"):
            panel_buckling(plate, (1.0, 1.0), "SSSS", [-1.0, 0, 0], order=order)


# -- long and wide panels: the polynomials along their edges --------------------------------

#: The graphite-epoxy of Haftka & Walsh (1991), in their units (psi, in; the density a
#: plausible one, lb s²/in⁴), its plies 0.005 in thick
GRAPHITE = Ply.orthotropic("graphite-epoxy", E1=18.5e6, E2=1.89e6, G12=0.93e6, nu12=0.3,
                           thickness=0.005, density=1.5e-4)  # fmt: skip
#: Stacks of 16 plies rich in 0°, 90° and ±45° plies (their lower halves; D22/D11 = 0.24,
#: 4.2 and 0.97, and the D16, D26 of the third)
STACKS = {"0": (0, 0, 0, 90, 0, 0, 0, 90), "90": (90, 90, 90, 0, 90, 90, 90, 0),
          "45": (45, -45, 45, -45, 45, -45, 0, 90)}  # fmt: skip


def _laminate(name: str) -> Laminate:
    return Laminate([(GRAPHITE, a) for a in STACKS[name]], symmetric=True)


def _special(stiffness: dict) -> dict:
    """The plate without its D16 and D26 (specially orthotropic: the plate of Whitney's
    closed form, which leaves them out)."""
    out = {**stiffness, "tensor": stiffness["tensor"].copy()}
    for i, j in ((3, 5), (4, 5)):
        out["tensor"][i, j] = out["tensor"][j, i] = 0.0
    return out


def test_the_orders_of_panels():
    """The polynomials along the edges: an order given along both or each; by default ten
    on a square panel, and along a long or wide one 2 m + 2 for the deflection alone, 2 m +
    4 with the rotations of the shear or the displacements of the plane, m the half-waves
    of its modes, (a/b)(D22/D11)^(1/4) between simply supported edges, 1.53 times as many
    between clamped ones; at most 60, with a warning."""
    plate = _laminate("90").stiffness()
    ratio = (plate["D"][1, 1] / plate["D"][0, 0]) ** 0.25
    for name in STACKS:
        for edges in ("SSSS", "CCCC", "SCSC", "CSCF"):
            for shear in (True, False):
                assert panel_orders(_laminate(name).stiffness(), (5.0, 5.0), edges,
                                    shear=shear) == (10, 10)  # fmt: skip
    m = 8 * ratio
    assert panel_orders(plate, (40.0, 5.0), shear=False) == (int(np.ceil(2 * m + 2)), 10)
    assert panel_orders(plate, (40.0, 5.0)) == (int(np.ceil(2 * m + 4)), 10)
    assert panel_orders(plate, (40.0, 5.0), "SCSC") == (int(np.ceil(2 * 1.53 * m + 4)), 10)
    assert panel_orders(plate, (40.0, 5.0), "CSCS") == panel_orders(plate, (40.0, 5.0))
    assert panel_orders(plate, (5.0, 40.0)) == (10, int(np.ceil(2 * 8 / ratio + 4)))
    assert panel_orders(plate, (40.0, 5.0), order=12) == (12, 12)
    assert panel_orders(plate, (40.0, 5.0), order=(30, 8)) == (30, 8)
    coupled = Laminate([(GRAPHITE, a) for a in (0.0, 90.0) * 4]).stiffness()
    assert panel_orders(coupled, (40.0, 5.0), shear=False) == panel_orders(coupled, (40.0, 5.0))
    with pytest.warns(RuntimeWarning, match="60 taken"):
        assert panel_orders(plate, (200.0, 5.0)) == (60, 10)
    t = np.zeros((6, 6))
    t[:3, :3], t[3:, 3:] = np.eye(3), np.diag([1.0, 256.0, 1.0])  # (four half-waves)
    assert panel_orders({"tensor": t}, (1.0, 1.0)) == (10, 10)
    t[4, 4] = 300.0
    assert panel_orders({"tensor": t}, (1.0, 1.0)) == (11, 10)


def test_long_and_wide_panels_against_whitney():
    """Long and wide panels (a/b = 4, 5, 8 and 10, b/a = 4 and 8; their short edge 5 in) of
    the stacks rich in 0°, 90° and ±45° plies (without their D16 and D26), simply supported,
    of Kirchhoff and Love, under Nx, Ny and both: their least load factors, of the default
    orders, those of Whitney's closed form over every mode, exact for them, within 1e-4 (in
    up to 14 half-waves; 2e-5 at most). Ten polynomials along each edge overrated the 90°
    stack by 13.6 % at a/b = 8, where it buckles in 11 half-waves."""
    for name in STACKS:
        laminate = _laminate(name)
        plate = _special(laminate.stiffness())
        for size in ((20.0, 5.0), (25.0, 5.0), (40.0, 5.0), (50.0, 5.0), (5.0, 20.0),
                     (5.0, 40.0)):  # fmt: skip
            for forces in ((-1.0, 0.0), (0.0, -1.0), (-1.0, -1.0)):
                exact = whitney_buckling(laminate, *size, forces)
                found = panel_buckling(plate, size, "SSSS", (*forces, 0.0), modes=1,
                                       shear=False).values[0]  # fmt: skip
                assert found == pytest.approx(exact, rel=1e-4), (name, size, forces)
    laminate = _laminate("90")
    ten = panel_buckling(_special(laminate.stiffness()), (40.0, 5.0), "SSSS", (-1.0, 0.0, 0.0),
                         modes=1, order=10, shear=False).values[0]  # fmt: skip
    assert ten / whitney_buckling(laminate, 40.0, 5.0, (-1.0, 0.0)) - 1 > 0.13


#: Panels of the stacks of 5 x 5 in of the former order, 10 along each edge (morphoGen 1.5.0):
#: their load factors and their deflections (to round-off), their frequencies (those of the
#: transverse shear within 1e-8: the rotary inertia of its rotations, small, leaves the mass
#: ill-conditioned, its round-off amplified)
SQUARES = {
    ("90", "SSSS", "buckling", (-1.0, 0.0, 0.0)): [414.2509219356881, 426.487352984906],
    ("45", "CCCC", "buckling", (0.0, 0.0, -1.0)): [2298.6836989978324, 2599.741976304319],
    ("unsymmetric", "SSSS", "buckling", (-1.0, -0.5, 0.0)): [34.72692188958826, 88.03237926854793],
    ("45", "SCSC", "frequencies", None): [6295.645378839372, 11967.454782638206,
                                          14341.520840252026],
    ("0", "CSCF", "deflection", None): [0.0024196908401804516],
}  # fmt: skip


def test_square_panels_keep_their_basis():
    """Square panels and near-square ones keep their ten polynomials along each edge where
    those converge the modes asked: the default is the order 10, its results those of
    morphoGen 1.5.0 (the load factors to 1e-10, their eigenproblem condensed onto the
    deflection). Where they do not (the three lowest frequencies of the ±45° stack,
    partly clamped, the second 5e-5 off), the order 10 still gives those of 1.5.0, and the
    default, of more polynomials, a converged Ritz within 1e-4."""
    for (name, edges, kind, forces), values in SQUARES.items():
        if name == "unsymmetric":
            plate = Laminate([(GRAPHITE, a) for a in (0.0, 90.0) * 4]).stiffness()
        else:
            plate = _laminate(name).stiffness()
        if kind == "buckling":
            found = panel_buckling(plate, (5.0, 5.0), edges, forces, modes=2).values
            ten = panel_buckling(plate, (5.0, 5.0), edges, forces, modes=2, order=10).values
            tol = 1e-10  # (condensed onto the deflection: the round-off of its Schur complement)
        elif kind == "frequencies":
            found = panel_frequencies(plate, (5.0, 5.0), edges, modes=3).values
            ten = panel_frequencies(plate, (5.0, 5.0), edges, modes=3, order=10).values
            exact = panel_frequencies(plate, (5.0, 5.0), edges, modes=3, order=20).values
            assert ten == pytest.approx(values, rel=1e-8)
            assert found == pytest.approx(exact, rel=1e-4)
            assert np.abs(ten / exact - 1).max() > 4e-5
            continue
        else:
            found = [panel_deflection(plate, (5.0, 5.0), edges).centre]
            ten = [panel_deflection(plate, (5.0, 5.0), edges, order=10).centre]
            tol = 1e-12
        assert np.array_equal(found, ten)
        assert found == pytest.approx(values, rel=tol)
    plate = _laminate("90").stiffness()
    assert panel_orders(plate, (6.0, 5.0)) == (10, 10)  # (a/b = 1.2)
    found = panel_buckling(plate, (6.0, 5.0), "SSSS", (-1.0, 0.0, 0.0), modes=2).values
    assert found == pytest.approx([364.9124288619512, 529.0514603865208], rel=1e-10)


def test_clamped_and_coupled_long_panels():
    """Long panels clamped (on all their edges, or along their length alone), of the 90°
    stack and of the ±45° stack with its D16 and D26, and an unsymmetric cross-ply (its
    coupling, the displacements of its plane among its fields), with the transverse shear
    or without: their least load factors of the default orders those of a Ritz converged
    along x (64 polynomials, or 40 with the shear or the coupling, 12 across) within 1e-4.
    Ten polynomials along each edge overrated the clamped 90° stack by 17 % at a/b = 4."""
    coupled = Laminate([(GRAPHITE, a) for a in (0.0, 90.0) * 4]).stiffness()
    cases = [("90", (20.0, 5.0), "CCCC", False), ("90", (20.0, 5.0), "SCSC", False),
             ("45", (30.0, 5.0), "CCCC", False), ("45", (40.0, 5.0), "SSSS", False),
             ("90", (20.0, 5.0), "CCCC", True), (None, (30.0, 5.0), "SSSS", False)]  # fmt: skip
    for name, size, edges, shear in cases:
        plate = coupled if name is None else _laminate(name).stiffness()
        reference = 40 if shear or name is None else 64
        exact = panel_buckling(plate, size, edges, (-1.0, 0.0, 0.0), modes=1, shear=shear,
                               order=(reference, 12)).values[0]  # fmt: skip
        found = panel_buckling(plate, size, edges, (-1.0, 0.0, 0.0), modes=1,
                               shear=shear).values[0]  # fmt: skip
        assert found == pytest.approx(exact, rel=1e-4), (name, size, edges, shear)
        if name == "90" and shear:
            ten = panel_buckling(plate, size, edges, (-1.0, 0.0, 0.0), modes=1,
                                 order=10).values[0]  # fmt: skip
            assert ten / exact - 1 > 0.17


def test_long_panels_deflect_and_vibrate():
    """A long panel (a/b = 8) of the 90° stack without its D16 and D26, simply supported, of
    Kirchhoff and Love: its deflection at the centre under a uniform pressure Navier's
    (the double sine series), its six lowest frequencies his ω_mn, within 1e-4 (ten
    polynomials along each edge: 1.9 % short, and 1.1e-3 off)."""
    laminate = _laminate("90")
    plate = _special(laminate.stiffness())
    a, b = 40.0, 5.0
    d11, d22 = laminate.D[0, 0], laminate.D[1, 1]
    d3 = laminate.D[0, 1] + 2 * laminate.D[2, 2]
    m, n = np.meshgrid(np.arange(1, 400, 2), np.arange(1, 400, 2))
    alpha, beta = m * np.pi / a, n * np.pi / b
    bending = d11 * alpha**4 + 2 * d3 * alpha**2 * beta**2 + d22 * beta**4
    terms = 16 / (np.pi**2 * m * n) * np.sin(alpha * a / 2) * np.sin(beta * b / 2) / bending
    navier = terms.sum()
    found = panel_deflection(plate, (a, b), "SSSS", 1.0, shear=False).centre
    assert found == pytest.approx(navier, rel=1e-4)
    ten = panel_deflection(plate, (a, b), "SSSS", 1.0, order=10, shear=False).centre
    assert 1 - ten / navier > 0.018
    m, n = np.meshgrid(np.arange(1, 40), np.arange(1, 6))
    alpha, beta = m * np.pi / a, n * np.pi / b
    mass = plate["mass_moments"][0]
    omega = np.sort(np.sqrt((d11 * alpha**4 + 2 * d3 * alpha**2 * beta**2 + d22 * beta**4)
                            / mass).ravel())[:6]  # fmt: skip
    plate["mass_moments"] = np.array([mass, 0.0, 0.0])  # (no rotary inertia: Navier's)
    found = panel_frequencies(plate, (a, b), "SSSS", modes=6, shear=False).values
    assert found == pytest.approx(omega, rel=1e-4)
    ten = panel_frequencies(plate, (a, b), "SSSS", modes=6, order=10, shear=False).values
    assert np.max(np.abs(ten / omega - 1)) > 1e-3


def test_the_orders_follow_the_modes_asked():
    """Where more than one mode is asked, the default orders follow their half-waves too,
    checked as under a load with a tension: the four lowest load factors of a square panel
    of the 90°-rich stack and of a long one of the 0°-rich stack under Nx, and the six
    lowest frequencies of a long panel of the ±45° stack, all within 1e-4 of a converged
    Ritz, where the orders of one mode asked (those of the plate's rule) left the higher
    ones more than 1e-3 off."""
    for name, size, kind in (("90", (5.0, 5.0), "buckling"), ("0", (20.0, 5.0), "buckling"),
                             ("45", (20.0, 5.0), "frequencies")):  # fmt: skip
        plate = _laminate(name).stiffness()
        if kind == "buckling":
            forces = (-1.0, 0.0, 0.0)
            one = panel_buckling(plate, size, "SSSS", forces, modes=1)
            found = panel_buckling(plate, size, "SSSS", forces, modes=4)
            larger = (found.orders[0] + 10, found.orders[1] + 8)
            exact = panel_buckling(plate, size, "SSSS", forces, modes=4, order=larger).values
            rule = panel_buckling(plate, size, "SSSS", forces, modes=4, order=one.orders).values
        else:
            one = panel_frequencies(plate, size, "SSSS", modes=1)
            found = panel_frequencies(plate, size, "SSSS", modes=6)
            larger = (found.orders[0] + 10, found.orders[1] + 8)
            exact = panel_frequencies(plate, size, "SSSS", modes=6, order=larger).values
            rule = panel_frequencies(plate, size, "SSSS", modes=6, order=one.orders).values
        assert one.orders == panel_orders(plate, size)
        assert found.orders[0] > one.orders[0]
        assert found.values == pytest.approx(exact, rel=1e-4), (name, size, kind)
        assert np.abs(rule / exact - 1).max() > 1e-3


def test_the_buckling_condensed_onto_the_deflection():
    """The eigenproblem of the buckling condensed onto the deflection (the Schur complement
    of the rotations of the shear and of the displacements of the plane) gives the load
    factors of the whole problem to round-off, its geometric stiffness holding the
    deflection alone: a thin cross-ply with its transverse shear, the ±45° stack under a
    shear, and an unsymmetric cross-ply free in its plane (its rigid motions there left
    out) under two compressions and under a shear."""
    from morphogen.homogenization.panels import _loading, _Panel

    thin = Laminate([(GRAPHITE, a) for a in (0.0, 90.0)], symmetric=True).stiffness()
    coupled = Laminate([(GRAPHITE, a) for a in (0.0, 90.0) * 4]).stiffness()
    cases = [(thin, (20.0, 5.0), "CCCC", (-1.0, 0.0, 0.0), None),
             (_laminate("45").stiffness(), (10.0, 5.0), "SCSC", (0.0, 0.0, -1.0), None),
             (coupled, (10.0, 5.0), "SSSS", (-1.0, -0.5, 0.0), None),
             (coupled, (10.0, 5.0), "CCCC", (0.0, 0.0, -1.0), None)]  # fmt: skip
    for plate, size, edges, forces, held in cases:
        found = panel_buckling(plate, size, edges, forces, modes=4, held=held)
        load, holds = _loading(plate, forces, None, None, held)
        panel = _Panel(plate, size, edges, order=found.orders, shear=True, held=holds)
        g = panel.geometric(load)
        w = panel._slice("w")
        assert np.abs(g).sum() == pytest.approx(np.abs(g[w, w]).sum(), rel=1e-15)
        z = panel.free()
        k = panel.stiffness() if z is None else z.T @ panel.stiffness() @ z
        g = g if z is None else z.T @ g @ z
        mu = eigh(-g, 0.5 * (k + k.T), eigvals_only=True)
        whole = 1.0 / np.sort(mu[mu > 1e-10 * np.abs(mu).max()])[::-1][:4]
        assert found.values == pytest.approx(whole, rel=1e-10)


def test_the_orders_of_plates_soft_in_shear():
    """A sandwich, its faces 250 times stiffer than its core, on squares of 2 and 10 times
    its thickness, simply supported and clamped, near the shear crimping of its core: one
    load factor asked, the rule of the bending alone (ten polynomials along each edge) left
    it 1.5e-3 to 3.8e-3 above; its transverse shear soft at the scale of the panel, its
    orders are checked, a converged Ritz within 1e-4."""
    from morphogen.homogenization.panels import _soft

    face = Material(young=50.0, poisson=0.3, density=1.0)
    core = Material(young=0.2, poisson=0.25, density=0.1)
    mesh = box_mesh((2, 2, 18), upper=(0.2, 0.2, 0.9), order=2,
                    phase=lambda x: ((x[:, 2] < 0.05) | (x[:, 2] > 0.85)).astype(int))  # fmt: skip
    sandwich = plate_stiffness(mesh, {0: core, 1: face}, shear=True)
    for side, edges in ((2.0, "SSSS"), (10.0, "CCCC")):
        assert _soft(sandwich["tensor"], sandwich["shear_stiffness"], side, side, edges)
        found = panel_buckling(sandwich, (side, side), edges, [-1.0, 0.0, 0.0], modes=1)
        larger = (found.orders[0] + 12, found.orders[1] + 12)
        exact = panel_buckling(sandwich, (side, side), edges, [-1.0, 0.0, 0.0], modes=1,
                               order=larger).values[0]  # fmt: skip
        assert found.values[0] == pytest.approx(exact, rel=1e-4)
        orders = panel_orders(sandwich, (side, side), edges)
        rule = panel_buckling(sandwich, (side, side), edges, [-1.0, 0.0, 0.0], modes=1,
                              order=orders).values[0]  # fmt: skip
        assert rule / exact - 1 > 1e-3
    laminate = _laminate("90").stiffness()  # (a laminate: stiff in shear, the rule unchecked)
    assert not _soft(laminate["tensor"], laminate["shear_stiffness"], 20.0, 5.0, "SSSS")


# -- the load: compressions with a tension across them, shears ------------------------------


def test_the_orders_follow_the_load():
    """Under a compression along x with a tension across it, ``t`` times as large, the
    polynomials along x of a plate of Kirchhoff and Love follow the half-waves of its mode:
    2 m + 2, m those of the least of Whitney's factors over the half-waves along x (one
    across), ``(a/b) sqrt(r)``, ``D11 r² - 2 D11 t r - (2 D3 t + D22) = 0``; a compression
    alone, two, or tensions alone leave those of the plate alone."""
    plate = _special(_laminate("0").stiffness())
    d = plate["D"]
    d11, d22, d3 = d[0, 0], d[1, 1], d[0, 1] + 2 * d[2, 2]
    for t in (0.5, 2.0, 4.0):
        r = (d11 * t + np.sqrt(d11**2 * t**2 + d11 * (2 * d3 * t + d22))) / d11
        m = 4.0 * np.sqrt(r)
        assert panel_orders(plate, (20.0, 5.0), shear=False,
                            resultants=(-1.0, t, 0.0)) == (int(np.ceil(2 * m + 2)), 10)  # fmt: skip
    alone = panel_orders(plate, (20.0, 5.0), shear=False)
    for forces in ((-1.0, 0.0, 0.0), (-1.0, -1.0, 0.0), (1.0, 1.0, 0.0)):
        assert panel_orders(plate, (20.0, 5.0), shear=False, resultants=forces) == alone


def test_loads_with_a_tension_against_whitney():
    """Long, square and wide panels of the stacks rich in 0°, 90° and ±45° plies (without
    their D16 and D26), simply supported, of Kirchhoff and Love, under a compression with a
    tension across it: their least load factors of the default orders Whitney's within
    1e-4 (3e-5 at most), where the orders of the plate alone overrated the 0° stack by 14 %
    under Ny = -2 Nx at a/b = 4."""
    for name in STACKS:
        laminate = _laminate(name)
        plate = _special(laminate.stiffness())
        for size, forces in (((20.0, 5.0), (-1.0, 0.5, 0.0)), ((20.0, 5.0), (-1.0, 2.0, 0.0)),
                             ((5.0, 5.0), (-1.0, 2.0, 0.0)),
                             ((5.0, 15.0), (1.0, -1.0, 0.0))):  # fmt: skip
            exact = whitney_buckling(laminate, *size, forces[:2])
            found = panel_buckling(plate, size, "SSSS", forces, modes=1, shear=False).values[0]
            assert found == pytest.approx(exact, rel=1e-4), (name, size, forces)
    laminate = _laminate("0")
    plate = _special(laminate.stiffness())
    orders = panel_orders(plate, (20.0, 5.0), shear=False)
    alone = panel_buckling(plate, (20.0, 5.0), "SSSS", (-1.0, 2.0, 0.0), modes=1, shear=False,
                           order=orders).values[0]  # fmt: skip
    assert alone / whitney_buckling(laminate, 20.0, 5.0, (-1.0, 2.0)) - 1 > 0.13


def test_loads_with_a_tension_converge():
    """Where the load has a tension, the default orders grow along each edge until more
    polynomials change the critical factor by less than 5e-5: shears with a tension across
    them on simply supported and partly clamped panels, a compression with a tension across
    it on a clamped one (the tension leaves layers at the clamped edges across), of
    Kirchhoff and Love and with the transverse shear, D16 and D26: a converged Ritz within
    1e-4, where the orders of the plate alone and of its half-waves under the load were
    11 % above on the first; and the frequencies of a panel prestressed near its buckling
    by such a load (36 % above)."""
    cases = [("0", (20.0, 5.0), "SSSS", (0.0, 1.0, -1.0), False, (30, 20)),
             ("45", (10.0, 5.0), "SCSC", (0.0, 1.0, -1.0), False, (30, 20)),
             ("0", (10.0, 5.0), "CCCC", (-1.0, 2.0, 0.0), False, (30, 20)),
             ("45", (10.0, 5.0), "SSSS", (0.0, 1.0, -1.0), True, (26, 18))]  # fmt: skip
    for name, size, edges, forces, shear, reference in cases:
        plate = _laminate(name).stiffness()
        exact = panel_buckling(plate, size, edges, forces, modes=1, shear=shear,
                               order=reference).values[0]  # fmt: skip
        found = panel_buckling(plate, size, edges, forces, modes=1, shear=shear).values[0]
        assert found == pytest.approx(exact, rel=1e-4), (name, size, edges, forces, shear)
        if name == "0" and edges == "SSSS":
            orders = panel_orders(plate, size, edges, shear=shear, resultants=forces)
            estimate = panel_buckling(plate, size, edges, forces, modes=1, shear=shear,
                                      order=orders).values[0]  # fmt: skip
            assert estimate / exact - 1 > 0.1
    plate = _laminate("0").stiffness()
    unit = (-1.0, 2.0, 0.0)
    critical = panel_buckling(plate, (20.0, 5.0), "SSSS", unit, modes=1, shear=False,
                              order=(40, 16)).values[0]  # fmt: skip
    forces = tuple(0.9 * critical * v for v in unit)
    exact = panel_frequencies(plate, (20.0, 5.0), "SSSS", modes=1, shear=False,
                              resultants=forces, order=(40, 16)).values[0]  # fmt: skip
    found = panel_frequencies(plate, (20.0, 5.0), "SSSS", modes=1, shear=False,
                              resultants=forces).values[0]  # fmt: skip
    assert found == pytest.approx(exact, rel=1e-4)
    orders = panel_orders(plate, (20.0, 5.0), shear=False)
    alone = panel_frequencies(plate, (20.0, 5.0), "SSSS", modes=1, shear=False,
                              resultants=forces, order=orders).values[0]  # fmt: skip
    assert alone / exact - 1 > 0.3


def _simply_supported(a: float, b: float, m: float = 1.0) -> float:
    """Johansen's collapse pressure of a simply supported rectangle, isotropic: 24 m /
    (a² (sqrt(3 + (a/b)²) - a/b)²), ``a`` its shorter edge."""
    short, ratio = min(a, b), min(a, b) / max(a, b)
    return 24.0 * m / (short**2 * (np.sqrt(3.0 + ratio**2) - ratio) ** 2)


#: Johansen's roof alone, without the fans at the corners
ROOF = {"corners": "roof"}


def test_the_collapse_of_panels_by_yield_lines():
    """Johansen's roof of yield lines of isotropic panels (without fans at the corners),
    the rotations of their segments about their edges optimized: a simply supported
    rectangle at 24 m / (a² (sqrt(3 + (a/b)²) -
    a/b)²) (a its shorter edge: 24 m / a² for a square, its four segments the faces of a
    pyramid); its clamped edges hinged with the moment i m, that of the rectangle of
    Johansen's reduced edges 2 a / (sqrt(1 + i1) + sqrt(1 + i3)) (48 m / a² clamped all
    round); a square free on one edge at 4 (7 + sqrt 13) m / (3 a²) (the half of the
    rectangle 1 x 2 cut along its plane of symmetry), on two adjacent edges at 4 (1 +
    sqrt 10) m / (3 a²) (the line from their corner off its diagonal); a cantilever at 2 m'
    / a², strips at 8 m / a² and 8 (m + m') / a²: all to 1e-9."""
    for size in ((1.0, 1.0), (1.0, 2.0), (2.0, 1.0), (1.0, 5.0), (3.0, 1.3)):
        found = panel_collapse(2.5, size, "SSSS", **ROOF)
        assert found.pressure == pytest.approx(_simply_supported(*size, 2.5), rel=1e-9)
    square = panel_collapse(1.0, (1.0, 1.0), "SSSS", grid=5, **ROOF)
    assert square.rotations == pytest.approx([2.0, 2.0, 2.0, 2.0], rel=1e-6)
    assert square.field.max() == pytest.approx(1.0) and square.field[2, 2] == pytest.approx(1.0)
    assert np.all(square.signs == 1) and len(square.lines) == 4  # (the two diagonals, halved)
    assert sum(np.linalg.norm(q - p) for p, q in square.lines) == pytest.approx(2 * np.sqrt(2))
    for edges in ("CCCC", "CSCS", "SCSC", "CSSS", "CCSS"):
        hinges = [1.0 if e == "C" else 0.0 for e in edges] * np.array([1.0, 1.0, 1.0, 1.0])
        for a, b in ((1.0, 1.0), (1.0, 2.0), (2.5, 1.0)):
            reduced = (2 * a / (np.sqrt(1 + hinges[0]) + np.sqrt(1 + hinges[2])),
                       2 * b / (np.sqrt(1 + hinges[1]) + np.sqrt(1 + hinges[3])))  # fmt: skip
            found = panel_collapse(1.0, (a, b), edges, **ROOF)
            assert found.pressure == pytest.approx(_simply_supported(*reduced), rel=1e-9)
            assert np.sum(found.signs == -1) == edges.count("C")
    assert panel_collapse(1.0, (1.0, 1.0), "CCCC", **ROOF).pressure == pytest.approx(48.0)
    half = panel_collapse(1.0, (1.0, 1.0), "SSSF", **ROOF)
    assert half.pressure == pytest.approx(4 * (7 + np.sqrt(13)) / 3, rel=1e-9)
    assert half.pressure == pytest.approx(_simply_supported(1.0, 2.0), rel=1e-9)
    assert np.isnan(half.rotations[3])
    corner = panel_collapse(1.0, (1.0, 1.0), "SSFF", **ROOF)
    assert corner.pressure == pytest.approx(4 * (1 + np.sqrt(10)) / 3, rel=1e-9)
    assert panel_collapse(1.0, (2.0, 1.0), "CFFF", hogging=0.5).pressure == pytest.approx(
        2 * 0.5 / 4, rel=1e-9)  # fmt: skip
    assert panel_collapse(1.0, (2.0, 1.0), "SFSF").pressure == pytest.approx(2.0, rel=1e-9)
    assert panel_collapse(1.0, (2.0, 1.0), "CFCF", hogging=0.5).pressure == pytest.approx(
        3.0, rel=1e-9)  # fmt: skip
    assert panel_collapse(1.0, (2.0, 1.0), "CFCF", hogging=0.0).pressure == pytest.approx(
        2.0, rel=1e-9)  # (clamped without a hogging moment: simply supported)  # fmt: skip


def test_the_collapse_of_orthotropic_panels():
    """An orthotropic plate, its yield lines those of Johansen's m cos² θ + μ m sin² θ (θ
    the angle of their normal to x), collapses as the isotropic plate m on its affine
    panel, its edges along y over sqrt μ (the theorem of affinity: Johansen's roofs, the
    affine image of a circular fan an elliptical one), to 1e-9 whatever its
    supports; a plate stronger along y than along x spans along y: its ridge along x at
    mid-span, the trapezoids along its edges y = 0 and y = b rotating by 2 / b, the
    triangles along x = 0 and x = a faster."""
    for mu in (0.3, 4.0):

        def moment(theta, mu=mu):
            return np.cos(theta) ** 2 + mu * np.sin(theta) ** 2

        for edges in ("SSSS", "CSCS", "SCCF", "SSSF"):
            for a, b in ((1.0, 1.0), (1.0, 2.0)):
                orthotropic = panel_collapse(moment, (a, b), edges, **ROOF).pressure
                affine = panel_collapse(1.0, (a, b / np.sqrt(mu)), edges, **ROOF).pressure
                assert orthotropic == pytest.approx(affine, rel=1e-9)
    strong = panel_collapse(lambda t: np.cos(t) ** 2 + 4.0 * np.sin(t) ** 2, (1.0, 1.0),
                            **ROOF)  # fmt: skip
    left, bottom, right, top = strong.rotations
    assert left == pytest.approx(right) and bottom == pytest.approx(top) and left > bottom
    assert bottom == pytest.approx(2.0, rel=1e-6)
    ridge = [q[0] - p[0] for p, q in strong.lines
             if abs(p[1] - 0.5) < 1e-6 and abs(q[1] - 0.5) < 1e-6]  # fmt: skip
    assert len(ridge) == 1 and abs(ridge[0]) > 0.3  # (a line along y = b / 2)


#: The clamped square with circular fans at its corners, isotropic (the optimum of this family:
#: the fans centred on its diagonals at 0.40379 of its edge, of the radius 0.44882)
FANNED = 43.318994533888


def test_the_fans_at_the_corners_of_panels():
    """Circular fans of yield lines at the corners between supported edges, their apices on
    the lines of the roof from the corners and the corners within their arcs not moving: a
    clamped square at 43.31899 m / a² rather than 48 m / a² (Fox's exact solution, 42.851 m
    / a², below), its fans centred on its diagonals, its hinges along its edges between the
    ends of their arcs; simply supported without a moment in hogging (its corners held
    down), at half that, below the straight corner levers of Jones and Wood (22.00 m / a²);
    with it, at 24 m / a² still, without fans (exact for Johansen's square criterion: the
    moments m (1 - X²), m (1 - Y²), -m X Y balance it within the criterion, X and Y the
    coordinates over a / 2 from the centre). The power of the lines in hogging is that of
    those in sagging for
    isotropic and orthotropic plates (the flux of the slope across the boundary of the
    moving part): a clamped panel collapses at twice the pressure of the simply supported
    one without a moment in hogging, whatever its shape and the axes of its orthotropy, to
    1e-9; fans only at the corners of two supported edges."""
    clamped = panel_collapse(1.0, (1.0, 1.0), "CCCC", grid=21)
    assert clamped.pressure == pytest.approx(FANNED, rel=1e-9)
    assert 42.851 < clamped.pressure < 0.91 * 48.0
    assert clamped.fans.shape == (4, 5) and np.ptp(clamped.fans[:, 2]) < 1e-6
    apices = clamped.fans[:, :2]
    assert np.minimum(np.abs(apices[:, 0] - apices[:, 1]),
                      np.abs(apices[:, 0] + apices[:, 1] - 1.0)).max() < 1e-6  # fmt: skip
    assert apices[0] == pytest.approx([0.40379, 0.40379], abs=1e-5)
    assert clamped.fans[0, 2] == pytest.approx(0.44882, abs=1e-5)
    assert clamped.field[[0, 0, -1, -1], [0, -1, 0, -1]] == pytest.approx(0.0, abs=1e-12)
    assert clamped.field.max() == pytest.approx(1.0)
    ends = [(px + r * np.cos(t), py + r * np.sin(t)) for px, py, r, *span in clamped.fans
            for t in span]  # (the ends of the arcs, on the edges)  # fmt: skip
    hinges = [(p, q) for (p, q), s in zip(clamped.lines, clamped.signs, strict=True)
              if s == -1 and (np.isclose(p, 0.0) | np.isclose(p, 1.0)).any()
              and np.isclose(p, q).any()]  # (the hinges along the edges)  # fmt: skip
    assert len(hinges) == 4
    for p, q in hinges:
        assert min(np.hypot(*(np.array(e) - p)) for e in ends) < 1e-9
        assert min(np.hypot(*(np.array(e) - q)) for e in ends) < 1e-9
    supported = panel_collapse(1.0, (1.0, 1.0), "SSSS", hogging=0.0)
    assert supported.pressure == pytest.approx(FANNED / 2, rel=1e-9) and supported.pressure < 22.0
    held = panel_collapse(1.0, (1.0, 1.0), "SSSS")
    assert held.pressure == pytest.approx(24.0, rel=1e-12) and held.fans.shape == (0, 5)

    def orthotropic(theta):
        return np.cos(theta) ** 2 + 0.3 * np.sin(theta) ** 2

    def skew(theta):
        return np.cos(theta - np.pi / 6) ** 2 + 0.3 * np.sin(theta - np.pi / 6) ** 2

    for moment, size in ((1.0, (2.0, 1.0)), (orthotropic, (1.0, 1.0)), (skew, (1.0, 2.0))):
        twice = 2 * panel_collapse(moment, size, "SSSS", hogging=0.0).pressure
        assert panel_collapse(moment, size, "CCCC").pressure == pytest.approx(twice, rel=1e-9)
        assert twice < 2 * panel_collapse(moment, size, "SSSS", hogging=0.0, **ROOF).pressure
    assert len(panel_collapse(1.0, (1.5, 1.0), "SSSF", hogging=0.0).fans) == 2
    assert len(panel_collapse(1.0, (1.0, 1.0), "CFFF").fans) == 0
    assert len(panel_collapse(1.0, (1.0, 1.0), "SFSF").fans) == 0


def test_panel_collapse_rejects():
    with pytest.raises(ValueError, match="positive"):
        panel_collapse(0.0, (1.0, 1.0))
    with pytest.raises(ValueError, match="positive"):
        panel_collapse(lambda t: np.cos(t), (1.0, 1.0))
    with pytest.raises(ValueError, match="hogging"):
        panel_collapse(1.0, (1.0, 1.0), "CCCC", hogging=-1.0)
    with pytest.raises(ValueError, match="supports"):
        panel_collapse(1.0, (1.0, 1.0), "SFFF")
    with pytest.raises(ValueError, match="size"):
        panel_collapse(1.0, (1.0, 0.0))
    with pytest.raises(ValueError, match="four letters"):
        panel_collapse(1.0, (1.0, 1.0), "SSS")
    with pytest.raises(ValueError, match="corners"):
        panel_collapse(1.0, (1.0, 1.0), corners="levers")


def test_a_run_of_a_panel(tmp_path):
    """A sandwich of aluminium faces over a foam core stacked by ``mesh.plate``, run as
    configured with the property ``plate_panel`` (a square of 200 clamped on all its edges,
    two modes): its row has the load factors, the angular frequencies (the densities given)
    and the deflection per unit pressure of the panel of the plate whose stiffness and
    shear the same row records, to 1e-6; the options checked (supports, held edges,
    modes)."""
    import csv

    from morphogen.config import ConfigError, load_config
    from morphogen.pipeline import run

    core = [1.0, 2.0, 3.0, 4.0, 4.0, 3.0, 2.0, 1.0]
    layers = [{"thickness": 0.5, "phase": 1}, *({"thickness": t, "phase": 0} for t in core),
              {"thickness": 0.5, "phase": 1}]  # fmt: skip
    data = {"model": {"type": "random_laminate", "thickness": 0.3, "spacing": 0.5, "axis": 2},
            "domain": {"size": [5.0, 5.0, 1.0], "periodic": True}, "seed": 3,
            "mesh": {"size": 2.5, "order": 2, "plate": layers},
            "homogenization": {"method": "fe", "boundary_conditions": ["periodic"],
                               "properties": ["plate_stiffness", "plate_shear", "plate_panel"],
                               "panel": {"size": [200.0, 200.0], "edges": "CCCC", "modes": 2},
                               "materials": {0: {"young": 0.08, "poisson": 0.3, "density": 0.04},
                                             1: {"young": 70.0, "poisson": 0.33,
                                                 "density": 2.7}}},
            "outputs": {"directory": str(tmp_path / "out"), "name": "panel"}}  # fmt: skip
    run(load_config(data, base_dir=tmp_path))
    with open(tmp_path / "out" / "results.csv", newline="") as stream:
        row = {k: float(v) for k, v in next(csv.DictReader(stream)).items() if v}
    panel = {k.removeprefix("plate_panel.periodic."): v for k, v in row.items()
             if k.startswith("plate_panel.periodic.")}  # fmt: skip
    assert set(panel) == {"buckling", "buckling2", "omega1", "omega2", "deflection"}
    names = ("1", "2", "6")
    abd = np.zeros((6, 6))
    for block, (r, c) in (("A", (0, 0)), ("B", (0, 3)), ("D", (3, 3))):
        for i in range(3):
            for j in range(3):
                key = f"plate_stiffness.periodic.{block}{names[min(i, j)]}{names[max(i, j)]}"
                if block == "B":
                    key = f"plate_stiffness.periodic.B{names[i]}{names[j]}"
                abd[r + i, c + j] = row[key]
    abd[3:, :3] = abd[:3, 3:].T
    f = [
        [row["plate_shear.periodic.F11"], row["plate_shear.periodic.F12"]],
        [row["plate_shear.periodic.F12"], row["plate_shear.periodic.F22"]],
    ]
    stiffness = {"tensor": abd, "shear_stiffness": np.array(f)}
    buckling = panel_buckling(stiffness, (200.0, 200.0), "CCCC", [-1.0, 0, 0], modes=2)
    assert [panel["buckling"], panel["buckling2"]] == pytest.approx(buckling.values, rel=1e-6)
    deflection = panel_deflection(stiffness, (200.0, 200.0), "CCCC", 1.0)
    assert panel["deflection"] == pytest.approx(deflection.max, rel=1e-6)
    assert 0.0 < panel["omega1"] < panel["omega2"]
    options = data["homogenization"]["panel"]
    for change, match in (({"edges": "SFFF"}, "supports"), ({"held": "plane"}, "with a change"),
                          ({"modes": 20}, "modes"), ({"size": [1.0]}, "size")):  # fmt: skip
        with pytest.raises(ConfigError, match=match):
            load_config({**data, "homogenization": {**data["homogenization"],
                                                    "panel": {**options, **change}}},
                        base_dir=tmp_path)  # fmt: skip
