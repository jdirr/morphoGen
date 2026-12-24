"""Laminates: plies of every kind, the classical lamination theory with its transverse shear,
the failure criteria and the failure of plies one by one, panels, the genetic algorithm of
stacking against the enumeration of every stack, the integer program of stacking against
the enumeration and beyond it, filament-wound vessels and their isotensoid domes, and the
model ``composite_laminate``."""

import itertools
import math

import numpy as np
import pytest
from scipy.special import beta

import morphogen as mg
from morphogen.laminates import Laminate, Ply, catalog, failure_index, strength_ratio
from morphogen.laminates.failure import strength_ratios
from morphogen.laminates.optimize import (
    LaminateDesign,
    LoadCase,
    Option,
    Rules,
    enumerate_designs,
    milp_laminate,
    optimize_laminate,
    whitney_buckling,
)
from morphogen.laminates.plies import CATALOG_NAMES
from morphogen.laminates.vessels import (
    NETTING_ANGLE,
    IsotensoidVessel,
    geodesic_isotensoid,
    netting_cylinder,
)
from morphogen.models import CompositeLaminate

GLASS = catalog("e_glass_my750")
CARBON = catalog("t700s_epoxy")


def isotropic(young=70e9, poisson=0.3, thickness=1e-3, **kw):
    return Ply.isotropic("plate", young=young, poisson=poisson, thickness=thickness,
                         density=2700.0, **kw)  # fmt: skip


def test_the_stiffness_of_a_ply_and_its_turns():
    """``Q`` of plane stress, its turns (a quarter turn exchanges 1 and 2, a half turn
    nothing), the invariants of Tsai & Pagano (``U1`` the mean of ``Qbar_11`` over the
    angles), the expansions turned as strains, the transverse shear turned as a vector."""
    q = GLASS.Q()
    d = 1 - GLASS.nu12**2 * GLASS.E2 / GLASS.E1
    assert q[0, 0] == pytest.approx(GLASS.E1 / d) and q[2, 2] == GLASS.G12
    assert np.allclose(GLASS.Qbar(0.0), q)
    q90 = GLASS.Qbar(90.0)
    assert q90[0, 0] == pytest.approx(q[1, 1]) and q90[1, 1] == pytest.approx(q[0, 0])
    assert np.allclose(GLASS.Qbar(180.0), q, atol=1e-9 * q.max())
    angles = np.linspace(0.0, 180.0, 721)[:-1]
    u = GLASS.invariants()
    assert np.mean([GLASS.Qbar(a)[0, 0] for a in angles]) == pytest.approx(u["U1"])
    assert np.mean([GLASS.Qbar(a)[0, 1] for a in angles]) == pytest.approx(u["U4"])
    assert np.mean([GLASS.Qbar(a)[2, 2] for a in angles]) == pytest.approx(u["U5"])
    assert GLASS.alpha_bar(90.0)[:2] == pytest.approx([GLASS.alpha2, GLASS.alpha1])
    assert GLASS.alpha_bar(45.0)[2] == pytest.approx(GLASS.alpha1 - GLASS.alpha2)
    assert np.allclose(GLASS.Qs(90.0), np.diag([GLASS.G23, GLASS.G13]))


def test_homogeneous_plate():
    """A homogeneous plate in four plies: ``A = E h / (1 - nu^2)``, ``D = E h^3 / 12 (1 -
    nu^2)``, no coupling, the shear stiffness of the equilibrium of cylindrical bending
    ``5/6 G h`` exactly, the membrane and bending moduli those of the material."""
    e, nu, h = 70e9, 0.3, 4e-3
    lam = Laminate([isotropic(e, nu, h / 4)] * 4)
    assert lam.A[0, 0] == pytest.approx(e * h / (1 - nu**2))
    assert lam.D[0, 0] == pytest.approx(e * h**3 / (12 * (1 - nu**2)))
    assert np.abs(lam.B).max() < 1e-9 * lam.A[0, 0] * h and lam.symmetric and lam.balanced
    g = e / (2 * (1 + nu))
    assert np.allclose(lam.shear_stiffness, 5.0 / 6.0 * g * h * np.eye(2), rtol=1e-12)
    for moduli in (lam.membrane(), lam.bending()):
        assert moduli["Ex"] == pytest.approx(e) and moduli["nuxy"] == pytest.approx(nu)
    assert lam.mass == pytest.approx(2700.0 * h)


def test_quasi_isotropic_and_coupled_laminates():
    """``[0/45/-45/90]s``: ``A = h [[U1, U4, 0], [U4, U1, 0], [0, 0, U5]]`` (Tsai & Pagano);
    the two-ply ``[0/90]``: ``B11 = -B22 = (Q22 - Q11) h^2 / 8``, unsymmetric; the angle-ply
    ``[30/-30]``: balanced, ``B16`` its coupling."""
    quasi = Laminate([(GLASS, a) for a in (0, 45, -45, 90)], symmetric=True)
    u = GLASS.invariants()
    h = quasi.thickness
    expected = h * np.array([[u["U1"], u["U4"], 0], [u["U4"], u["U1"], 0], [0, 0, u["U5"]]])
    assert np.allclose(quasi.A, expected, rtol=1e-12, atol=1e-6 * u["U1"] * h)
    m = quasi.membrane()
    assert m["Ex"] == pytest.approx(m["Ey"]) and m["Gxy"] == pytest.approx(
        m["Ex"] / (2 * (1 + m["nuxy"])))  # fmt: skip
    cross = Laminate([(GLASS, 0), (GLASS, 90)])
    h = cross.thickness
    q = GLASS.Q()
    assert cross.B[0, 0] == pytest.approx((q[1, 1] - q[0, 0]) * h**2 / 8)
    assert cross.B[1, 1] == pytest.approx(-cross.B[0, 0]) and not cross.symmetric
    angle = Laminate([(GLASS, 30), (GLASS, -30)])
    assert (
        angle.balanced and abs(angle.B[0, 2]) > 0 and abs(angle.B[0, 0]) < 1e-6 * abs(angle.B[0, 2])
    )
    assert quasi.code() == "[0/45/-45/90/90/-45/45/0]"


def test_shear_stiffness_of_a_sandwich():
    """Thin stiff faces on a soft core: the transverse shear stiffness tends to that of
    sandwich theory, ``G_c d^2 / c`` (``d`` the distance between the middles of the faces,
    ``c`` the core); that of a cross-ply below ``G h``, apart along x and y."""
    face = isotropic(70e9, 0.3, 0.5e-3)
    core = Ply.isotropic("core", young=60e6, poisson=0.3, thickness=20e-3, density=100.0,
                         kind="foam")  # fmt: skip
    lam = Laminate([face, core, face])
    gc = core.G12
    d, c = 20.5e-3, 20e-3
    assert lam.shear_stiffness[0, 0] == pytest.approx(gc * d**2 / c, rel=2e-3)
    cross = Laminate([(GLASS, 0), (GLASS, 90)], symmetric=True)
    f = cross.shear_stiffness
    h = cross.thickness
    high = max(GLASS.G13, GLASS.G23) * h  # the shear strains uniform (Voigt)
    assert f[0, 0] < high and f[1, 1] < high and f[0, 1] == pytest.approx(0, abs=1e-9 * f[0, 0])
    # under a shear force along y the stiff 90° plies lie in the middle: the shear stresses
    # peak there, below 5/6 G h (Whitney 1973's factors of cross-plies)
    assert f[1, 1] < 5 / 6 * GLASS.G23 * h < f[0, 0]


def test_thermal_resultants_and_residual_stresses():
    """A free symmetric laminate heated by ``dT``: its strains ``-A^-1 N^T``, no curvature,
    the stresses of its plies self-balanced; a single ply expands freely, without stress."""
    single = Laminate([GLASS])
    r = single.response(temperature=100.0)
    assert r.strains == pytest.approx([100 * GLASS.alpha1, 100 * GLASS.alpha2, 0.0])
    assert np.abs(r.stress).max() < 1e-6
    cross = Laminate([(GLASS, 0), (GLASS, 90)], symmetric=True)
    r = cross.response(temperature=-100.0)
    assert np.abs(r.curvatures).max() < 1e-12
    h = np.diff(cross.z)
    resultant = np.sum(r.stress[:, 1, :] * h[:, None], axis=0)
    assert np.abs(resultant).max() < 1e-6 * np.abs(r.stress).max() * cross.thickness
    assert r.ply_stress[1, 1, 1] > 0  # the 90° plies cooled: tension across their fibres
    held = cross.response(N=(1e5, 0, 0), held=True)
    assert np.allclose(held.curvatures, 0.0)


def test_the_stiffness_heated_as_that_of_a_homogenized_plate():
    """The stiffness of a laminate has the form of plate_stiffness's, its thermal
    resultants those of the plate held flat (compressive when heated) and its free strains
    those of its response heated; a panel held in its plane buckles when heated, not when
    cooled."""
    from helpers import box_mesh
    from morphogen.homogenization import Material
    from morphogen.homogenization.plates import plate_stiffness

    metal = Ply(name="metal", kind="metal", thickness=0.5, E1=70e3, E2=70e3, G12=70e3 / 2.6,
                nu12=0.3, G13=70e3 / 2.6, G23=70e3 / 2.6, density=2.7e-9, alpha1=2e-5,
                alpha2=2e-5)  # fmt: skip
    plate = Laminate([(metal, 0.0), (metal, 0.0)])
    out = plate.stiffness()
    cell = plate_stiffness(box_mesh((2, 2, 2), upper=(1.0, 1.0, 1.0), order=2),
                           {0: Material(young=70e3, poisson=0.3, expansion=2e-5)})  # fmt: skip
    assert out["thermal_resultants"] == pytest.approx(cell["thermal_resultants"], rel=1e-9,
                                                      abs=1e-12)  # fmt: skip
    assert out["thermal_resultants"][0] < 0
    assert out["thermal_strains"] == pytest.approx(cell["thermal_strains"], rel=1e-9, abs=1e-15)
    assert out["thermal_strains"] == pytest.approx(plate.response(temperature=1.0).strains)
    cross = Laminate([(GLASS, 0), (GLASS, 90), (GLASS, 0)])
    assert cross.stiffness()["thermal_strains"] == pytest.approx(
        cross.response(temperature=1.0).strains, rel=1e-12)  # fmt: skip
    heated = plate.buckling((100.0, 100.0), "SSSS", temperature=1.0, held="plane")
    assert heated.values[0] > 0
    with pytest.raises(ValueError, match="nothing compresses"):
        plate.buckling((100.0, 100.0), "SSSS", temperature=-1.0, held="plane")


def test_failure_criteria():
    """Each criterion fails a ply under each of its uniaxial strengths (index 1), its mode
    named; Tsai-Wu's interaction, Hashin's modes, von Mises' yield in shear at ``Y /
    sqrt(3)``, Mohr-Coulomb in tension only without a compressive strength, the crushing
    of a foam under a hydrostatic stress below its uniaxial one."""
    p = GLASS
    for criterion in ("max_stress", "tsai_hill", "tsai_wu", "hashin"):
        for stress, mode in (((p.Xt, 0, 0), "fibre tension"), ((-p.Xc, 0, 0), "fibre compression"),
                             ((0, p.Yt, 0), "matrix tension"), ((0, 0, p.S), None)):  # fmt: skip
            value, got = failure_index(p, stress, criterion)
            assert value == pytest.approx(1.0), (criterion, stress)
            if mode is not None:
                assert got == mode
        assert (
            failure_index(p, (0, -p.Yc, 0), criterion)[0] == pytest.approx(1.0)
            or criterion == "hashin"
        )
    # Hashin's matrix compression with St = Yc / 2: (sigma_2 / Yc)^2 + (tau / S)^2
    value, mode = failure_index(p, (0, -0.6 * p.Yc, 0.8 * p.S), "hashin")
    assert value == pytest.approx(1.0) and mode == "matrix compression"
    metal = catalog("aluminium_7075")
    assert failure_index(metal, (0, 0, metal.Xt / math.sqrt(3)))[0] == pytest.approx(1.0)
    ceramic = catalog("alumina")
    assert failure_index(ceramic, (-10 * ceramic.Xt, 0, 0))[0] == 0.0
    assert failure_index(ceramic, (ceramic.Xt, 0, 0))[0] == pytest.approx(1.0)
    foam = catalog("epoxy_foam")
    assert failure_index(foam, (-foam.Xc, 0, 0))[0] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="criterion"):
        failure_index(p, (1, 0, 0), "nonsense")


@pytest.mark.parametrize("criterion", ["max_stress", "tsai_hill", "tsai_wu", "hashin",
                                       "von_mises"])  # fmt: skip
def test_strength_ratios(criterion):
    """The strength ratio puts the stress on the criterion, residual stresses added; the
    ratios of many stresses at once equal those of each."""
    rng = np.random.default_rng(3)
    stresses = rng.normal(size=(20, 3)) * np.array([400e6, 30e6, 30e6])
    residual = rng.normal(size=(20, 3)) * np.array([5e6, 5e6, 2e6])
    ply = GLASS if criterion != "von_mises" else catalog("aluminium_7075")
    many, _ = strength_ratios(ply, stresses, residual, criterion)
    for k in range(20):
        r, _ = strength_ratio(ply, stresses[k], residual[k], criterion)
        assert many[k] == pytest.approx(r, rel=1e-8)
        value, _ = failure_index(ply, residual[k] + r * stresses[k], criterion)
        assert value == pytest.approx(1.0, abs=1e-6)
    alone, _ = strength_ratios(ply, stresses, None, criterion)
    assert np.all(alone > 0)


def test_first_and_last_ply_failure_of_a_cross_ply():
    """``[0/90]s`` of E-glass/MY750 pulled along x: its 90° plies crack first, at the strain
    at which their transverse stress reaches ``Yt`` (max stress, exactly); it breaks when
    its 0° plies, carrying the load alone, reach ``Xt``: ``Nx / h = Xt / 2``."""
    lam = Laminate([(GLASS, 0), (GLASS, 90)], symmetric=True)
    h = lam.thickness
    strain = np.linalg.solve(lam.A, [1.0, 0.0, 0.0])
    sigma2 = (GLASS.Qbar(90.0) @ strain)[0]
    first = lam.first_ply_failure(N=(1.0, 0, 0), criterion="max_stress")
    assert first.load_factor == pytest.approx(GLASS.Yt / sigma2)
    assert first.mode == "matrix tension" and lam.layers[first.layer].angle == 90.0
    last = lam.last_ply_failure(N=(1.0, 0, 0))
    assert last.load_factor / h == pytest.approx(GLASS.Xt / 2, rel=1e-4)
    assert last.events[0][2] == "matrix tension" and "fibre tension" in [e[2] for e in last.events]
    assert last.first.load_factor < last.load_factor


def test_plies_of_every_kind():
    """The catalog; a fabric of the 0/90 mosaic, its strength along the warp the crimp
    times that of the symmetric cross-ply; a mat isotropic in its plane; a 3D weave stiffer
    through its thickness; Gibson & Ashby's foams; plies from the library and from their
    mappings."""
    plies = catalog()
    assert set(plies) == set(CATALOG_NAMES)
    assert {p.kind for p in plies.values()} == {"ud", "fabric", "nonwoven", "woven_3d",
                                                "metal", "ceramic", "foam"}  # fmt: skip
    fabric = Ply.fabric(GLASS, crimp=0.9, thickness=0.25e-3)
    cross = Laminate([(GLASS, 0), (GLASS, 90)], symmetric=True)
    assert fabric.E1 == pytest.approx(0.9 * cross.membrane()["Ex"])
    assert fabric.Xt == pytest.approx(0.9 * GLASS.Xt / 2, rel=1e-4)
    mat = plies["e_glass_mat"]
    lam = Laminate([mat])
    assert lam.A[0, 0] == pytest.approx(lam.A[1, 1]) and lam.A[2, 2] == pytest.approx(
        (lam.A[0, 0] - lam.A[0, 1]) / 2)  # fmt: skip
    weave = plies["carbon_3d_weave"]
    assert weave.extra["E3"] > 1.5 * CARBON.E2 and weave.Xt == pytest.approx(0.45 * CARBON.Xt)
    foam = Ply.foam("epoxy", 0.1, 0.01)
    solid = mg.library.entry("epoxy")
    assert foam.E1 == pytest.approx(solid.elasticity[1][0] * 0.01)
    assert foam.Xc == pytest.approx(0.3 * 80e6 * 0.1**1.5) and foam.nu12 == pytest.approx(1 / 3)
    assert foam.density == pytest.approx(120.0)
    closed = Ply.foam("epoxy", 0.1, 0.01, open_cells=False, edge_fraction=0.5)
    assert closed.E1 == pytest.approx(solid.elasticity[1][0] * (0.05**2 + 0.05))
    metal = Ply.from_library("titanium_ti6al4v", 1e-3)
    assert metal.kind == "metal" and metal.Xt == 880e6 and metal.criterion == "von_mises"
    assert Ply.from_config(GLASS.to_config()) == GLASS
    assert Ply.from_config({"catalog": "t700s_epoxy", "thickness": 0.3e-3}).thickness == 0.3e-3
    with pytest.raises(ValueError, match="ply: one of"):
        catalog("unobtainium")
    ud = Ply.from_constituents("carbon_t700s", "epoxy_3501_6", 0.6, 0.15e-3)
    assert ud.E1 == pytest.approx(0.6 * 230e9 + 0.4 * 4.2e9, rel=0.01)
    assert ud.density == pytest.approx(0.6 * 1800 + 0.4 * 1270)


def test_panels_of_laminates():
    """The buckling of simply supported plates: the closed form of Whitney for a square
    isotropic plate (``4 pi^2 D / b^2``), and the panel of Ritz of a thin cross-ply
    against the closed form (its terms D16 and D26 nil)."""
    plate = Laminate([isotropic(70e9, 0.3, 1e-3)])
    d = plate.D[0, 0]
    assert whitney_buckling(plate, 0.2, 0.2, (-1.0, 0.0)) == pytest.approx(
        4 * math.pi**2 * d / 0.2**2
    )
    cross = Laminate([(CARBON, 0), (CARBON, 90), (CARBON, 90), (CARBON, 0)])
    closed = whitney_buckling(cross, 0.3, 0.2, (-1.0, 0.0))
    ritz = cross.buckling((0.3, 0.2), "SSSS", (-1.0, 0.0, 0.0), modes=1).values[0]
    assert ritz == pytest.approx(closed, rel=0.01)
    f = cross.frequencies((0.3, 0.2), modes=2).values
    assert f[0] > 0 and f[1] > f[0]


def test_the_genetic_algorithm_finds_the_best_stack():
    """The stack of six slots of 0°, 90° or ±45° plies that best resists buckling under
    biaxial compression, 24 plies balanced and symmetric: the genetic algorithm finds the
    optimum of the enumeration of every stack in fewer evaluations; the lightest stack
    that holds a load, of two plies, too."""
    options = [Option(CARBON, angles=(0.0, 90.0, (45.0, -45.0)))]
    rules = Rules(symmetric=True, max_contiguous=4, min_plies=24, max_plies=24)
    case = [LoadCase(N=(-175e3, -21.875e3, 0.0))]
    every = enumerate_designs(LaminateDesign(options, 6, case, objective="buckling",
                                             panel=(0.508, 0.127), rules=rules))  # fmt: skip
    design = LaminateDesign(options, 6, case, objective="buckling", panel=(0.508, 0.127),
                            rules=rules)  # fmt: skip
    found = optimize_laminate(design, population=30, generations=100, stall=30, seed=1)
    assert found.best.feasible and found.best.objective == pytest.approx(every.best.objective)
    assert found.evaluations < every.evaluations
    assert found.best.details["contiguous"] <= 4
    # the lightest of glass and carbon to carry a tension at first ply failure
    options = [Option(GLASS, angles=(0.0, 90.0)), Option(CARBON, angles=(0.0, 90.0))]
    loads = [LoadCase(N=(150e3, 40e3, 0.0), factor=1.5)]
    small = LaminateDesign(options, 4, loads, objective="mass", rules=Rules(max_contiguous=None))
    best = enumerate_designs(small).best
    found = optimize_laminate(LaminateDesign(options, 4, loads, objective="mass",
                                             rules=Rules(max_contiguous=None)), seed=2)  # fmt: skip
    assert best.feasible and found.best.objective == pytest.approx(best.objective)
    assert best.details["strength"] >= 1.0


def test_the_genes_from_the_outer_face():
    """A symmetric stack is mirrored about its innermost gene: the first gene lies on both
    faces, an inner option at the core, as the rules of the outer angles and positions read
    the genes."""
    foam = catalog("epoxy_foam")
    design = LaminateDesign([Option(CARBON, angles=(0.0, 90.0)),
                             Option(foam, angles=(0.0,), position="inner")], 3,
                            rules=Rules(max_contiguous=None, outer_angles=(0.0,)))  # fmt: skip
    e = design.evaluate((0, 1, 2))
    assert e.feasible
    layers = e.laminate.layers
    assert [x.angle for x in layers] == [0.0, 90.0, 0.0, 0.0, 90.0, 0.0]
    assert [x.ply.name for x in layers[2:4]] == [foam.name] * 2
    assert layers[0].ply.name == layers[-1].ply.name == CARBON.name


def _every(design):
    """Every laminate of a design once, evaluated, as :func:`enumerate_designs` runs them."""
    out, seen = [], set()
    for count in range(1, design.slots + 1):
        for genes in itertools.product(range(len(design.alleles)), repeat=count):
            full = tuple(genes) + (-1,) * (design.slots - count)
            key = tuple(design.plies(full))
            if key not in seen:
                seen.add(key)
                out.append(design.evaluate(full))
    return out


def _runs(laminate) -> int:
    """The longest run of plies of the same ply and angle through a laminate."""
    worst, run, prev = 0, 0, None
    for layer in laminate.layers:
        key = (layer.ply.name, layer.angle)
        run = run + 1 if key == prev else 1
        prev, worst = key, max(worst, run)
    return worst


def test_the_integer_program_proves_the_buckling_stack():
    """The stack of six slots of 0°, 90° or ±45° plies that best resists buckling, 24 plies
    balanced and symmetric (§230): the integer program proves all ±45° the best, at 3.14
    times the load, in one program and one evaluation, its bound the optimum; the
    enumeration of every stack finds the same."""
    options = [Option(CARBON, angles=(0.0, 90.0, (45.0, -45.0)))]
    rules = Rules(symmetric=True, balanced=True, max_contiguous=4, min_plies=24, max_plies=24)
    case = [LoadCase(N=(-175e3, -21.875e3, 0.0))]

    def design():
        return LaminateDesign(options, 6, case, objective="buckling", panel=(0.508, 0.127),
                              rules=rules)  # fmt: skip

    found = milp_laminate(design())
    every = enumerate_designs(design())
    report = found.solver
    assert report.status == "optimal" and report.proven
    assert found.best.genes == every.best.genes == (2,) * 6
    assert found.best.objective == pytest.approx(every.best.objective, rel=1e-12)
    assert round(-found.best.objective, 2) == 3.14
    assert report.bound == pytest.approx(found.best.objective, rel=1e-9) and report.gap <= 1e-9
    assert (report.solves, report.cuts, found.evaluations) == (1, 0, 1)
    assert every.evaluations == 1092
    # the objective of the program is that of the evaluation
    assert report.log[0]["objective"] == pytest.approx(found.best.objective, rel=1e-9)


def _small_designs():
    """Designs small enough to enumerate: 0°, 90° and ±45° plies, of carbon or of carbon and
    glass, symmetric or not, with the rules of contiguity, shares, balance, positions and
    outer angles or without them."""
    pairs = Option(CARBON, angles=(0.0, 90.0, (45.0, -45.0)))
    singles = Option(CARBON, angles=(0.0, 45.0, -45.0, 90.0))
    panel = (0.3, 0.2)
    biaxial = [LoadCase(N=(-50e3, -20e3, 0.0))]
    light = [LoadCase(N=(-30e3, -10e3, 0.0))]
    fixed = {"min_plies": 16, "max_plies": 16}
    return {
        "buckling": lambda: LaminateDesign(
            [pairs], 5, biaxial, objective="buckling", panel=panel,
            rules=Rules(max_contiguous=None, **fixed)),
        "buckling, contiguity and shares": lambda: LaminateDesign(
            [pairs], 5, biaxial, objective="buckling", panel=panel,
            rules=Rules(max_contiguous=2, min_share={0.0: 0.125, 90.0: 0.125}, **fixed)),
        "mass under buckling": lambda: LaminateDesign(
            [pairs], 5, light, objective="mass", panel=panel, buckling_factor=1.0,
            rules=Rules(max_contiguous=None)),
        "mass under buckling, contiguity and shares": lambda: LaminateDesign(
            [pairs], 5, [LoadCase(N=(-15e3, -5e3, 0.0))], objective="mass", panel=panel,
            buckling_factor=1.0, rules=Rules(max_contiguous=2, min_share={0.0: 0.2, 90.0: 0.2})),
        "unsymmetric and balanced": lambda: LaminateDesign(
            [singles], 5, [LoadCase(N=(-20e3, -5e3, 0.0))], objective="buckling", panel=panel,
            rules=Rules(symmetric=False, balanced=True, max_contiguous=2)),
        "two thicknesses": lambda: LaminateDesign(
            [Option(CARBON, angles=(0.0, (45.0, -45.0))), Option(GLASS, angles=(90.0, 0.0))],
            5, biaxial, objective="buckling", panel=panel,
            rules=Rules(max_contiguous=3, max_plies=14)),
        "positions and outer angles": lambda: LaminateDesign(
            [Option(CARBON, angles=((45.0, -45.0), 0.0), position="outer"),
             Option(GLASS, angles=(0.0, 90.0), position="inner")],
            5, light, objective="thickness", panel=panel, buckling_factor=1.0,
            stiffness={"D66": 0.5}, rules=Rules(max_contiguous=3, outer_angles=(45.0,))),
    }  # fmt: skip


@pytest.mark.parametrize("name", list(_small_designs()))
def test_the_integer_program_against_every_stack(name):
    """On designs small enough to enumerate every stack, for the largest buckling load and for
    the least mass or thickness under a buckling load: the integer program finds the optimum
    of the enumeration, proven, and its stack where no other comes within 1e-6 of it (of two
    thicknesses: the plies in a common divisor of them, 0.025 mm)."""
    make = _small_designs()[name]
    found = milp_laminate(make())
    ranked = sorted((e for e in _every(make()) if e.feasible), key=lambda e: e.objective)
    best = ranked[0].objective
    assert found.solver.status == "optimal" and found.best.feasible
    assert found.best.objective == pytest.approx(best, rel=1e-9)
    assert found.solver.gap <= 1e-6
    if ranked[1].objective - best > 1e-6 * abs(best):  # the stack is unique
        design = make()
        assert design.plies(found.best.genes) == design.plies(ranked[0].genes)


def test_the_integer_program_cuts_off_the_stacks_that_fail():
    """The lightest stack of glass and carbon at 0° and 90° that carries a tension: the
    strength is not linear in the plies, so each optimum of the program is evaluated and cut
    off while it fails. At the first ply failure of a symmetric stack the failure does not
    depend on the order of its plies, and every stack of the same plies goes with it; at the
    last failure each stack goes alone. Both find the optimum of the enumeration; a loop cut
    short says so, its bound below the optimum."""
    options = [Option(GLASS, angles=(0.0, 90.0)), Option(CARBON, angles=(0.0, 90.0))]

    def design(slots=5, failure="first"):
        loads = [LoadCase(N=(300e3, 100e3, 0.0), factor=1.5, failure=failure)]
        return LaminateDesign(options, slots, loads, objective="mass",
                              rules=Rules(max_contiguous=2))  # fmt: skip

    for slots, failure, cut in ((5, "first", "plies"), (3, "last", "stack")):
        found = milp_laminate(design(slots, failure))
        best = min(e.objective for e in _every(design(slots, failure)) if e.feasible)
        assert found.solver.status == "optimal"
        assert found.best.objective == pytest.approx(best, rel=1e-12)
        assert found.best.details["strength"] >= 1.0
        cuts = [x.get("cut") for x in found.solver.log]
        assert found.solver.solves > 1 and set(cuts[:-1]) == {cut} and cuts[-1] is None
        assert found.evaluations == found.solver.solves == found.solver.cuts + 1
    short = milp_laminate(design(), cuts=2)
    assert short.solver.status == "cut limit" and not short.solver.proven
    assert short.solver.bound < found.best.objective


def test_the_integer_program_of_an_objective_not_linear():
    """An objective that is not linear in the plies, the strength or a function: every stack
    that meets the rules in turn (every set of plies at once where the order of the plies
    does not count, the strength of a symmetric stack), the best of the enumeration found."""
    pairs = Option(CARBON, angles=(0.0, 90.0, (45.0, -45.0)))
    designs = [
        lambda: LaminateDesign([pairs], 4, [LoadCase(N=(100e3, 20e3, 30e3), factor=1.5)],
                               objective="strength", rules=Rules(max_contiguous=3, max_plies=12)),
        lambda: LaminateDesign([pairs], 3, [], objective=lambda lam: -lam.membrane()["Gxy"]
                               / lam.mass, rules=Rules(max_contiguous=2)),
    ]  # fmt: skip
    for make in designs:
        found = milp_laminate(make())
        feasible = [e for e in _every(make()) if e.feasible]
        assert found.solver.status == "optimal"
        assert found.best.objective == pytest.approx(min(e.objective for e in feasible), rel=1e-12)
    assert found.solver.solves == len(feasible) + 1  # each stack, and the program left empty


def _large_designs():
    """64 plies of stacks of two (0₂, ±45°, 90₂: 3^16 stacks), and 32 plies of four angles
    (4^16), balanced, symmetric, no more than four plies of one angle in a row, a tenth of
    them at 0° and 90° (and ±45°), ±45° outside."""
    stacks = Option(CARBON, angles=((0.0, 0.0), (45.0, -45.0), (90.0, 90.0)))
    singles = Option(CARBON, angles=(0.0, 45.0, -45.0, 90.0))
    loads = [LoadCase(N=(-1000e3, -250e3, 0.0))]
    return {
        "64 plies of stacks of two": lambda: LaminateDesign(
            [stacks], 16, loads, objective="buckling", panel=(0.508, 0.127),
            rules=Rules(balanced=True, max_contiguous=4, min_share={0.0: 0.1, 90.0: 0.1},
                        outer_angles=(45.0,), min_plies=64, max_plies=64)),
        "32 plies of four angles": lambda: LaminateDesign(
            [singles], 16, loads, objective="buckling", panel=(0.508, 0.254),
            rules=Rules(balanced=True, max_contiguous=4,
                        min_share={0.0: 0.1, 90.0: 0.1, 45.0: 0.1, -45.0: 0.1},
                        outer_angles=(45.0, -45.0), min_plies=32, max_plies=32)),
    }  # fmt: skip


@pytest.mark.parametrize("name", list(_large_designs()))
def test_the_integer_program_beyond_enumeration(name):
    """Designs too large to enumerate: the integer program proves a stack that buckles no
    sooner than the best of the genetic algorithm, whose rules hold, counted on the laminate
    itself, and that no swap of two of its genes nor other allele of one gene betters."""
    make = _large_designs()[name]
    found = milp_laminate(make())
    ga = optimize_laminate(make(), population=30, generations=150, stall=40, seed=0)
    assert found.solver.status == "optimal" and found.best.feasible and ga.best.feasible
    assert found.best.objective <= ga.best.objective
    design = make()
    lam = found.best.laminate
    angles = [x.angle for x in lam.layers]
    assert len(lam) == design.rules.min_plies and lam.symmetric and lam.balanced
    assert _runs(lam) <= 4 and angles[0] == angles[-1] and abs(angles[0]) == 45.0
    for a, share in design.rules.min_share.items():
        assert angles.count(a) >= share * len(angles)
    genes = found.best.genes
    neighbours = []
    for i, j in itertools.combinations(range(design.slots), 2):
        swapped = list(genes)
        swapped[i], swapped[j] = genes[j], genes[i]
        neighbours.append(swapped)
    for i in range(design.slots):
        for a in range(len(design.alleles)):
            neighbours.append([*genes[:i], a, *genes[i + 1 :]])
    for other in neighbours:
        e = design.evaluate(other)
        assert not (e.feasible and e.objective < found.best.objective * (1 + 1e-12))


def test_the_integer_program_refuses():
    """What the program refuses: plies of no common thickness where the bending stiffness
    counts (none needed for their mass), a buckling objective without compression, an unknown
    stiffness, a cost without costs; a design without a stack: proven infeasible, as the
    enumeration finds it."""
    pairs = Option(CARBON, angles=(0.0, 90.0, (45.0, -45.0)))
    odd = Option(GLASS.with_thickness(math.pi * 0.1e-3), angles=(0.0,))
    squeeze = [LoadCase(N=(-1e3, 0.0, 0.0))]
    with pytest.raises(ValueError, match="multiples"):
        milp_laminate(LaminateDesign([pairs, odd], 3, squeeze, objective="buckling",
                                     panel=(0.3, 0.2)))  # fmt: skip
    assert milp_laminate(LaminateDesign([pairs, odd], 3)).solver.status == "optimal"
    with pytest.raises(ValueError, match="compresses"):
        milp_laminate(LaminateDesign([pairs], 3, [LoadCase(N=(1e3, 0.0, 0.0))],
                                     objective="buckling", panel=(0.3, 0.2)))  # fmt: skip
    with pytest.raises(ValueError, match="stiffness"):
        milp_laminate(LaminateDesign([pairs], 3, stiffness={"Q11": 1.0}))
    with pytest.raises(ValueError, match="cost"):
        milp_laminate(LaminateDesign([pairs], 3, objective="cost"))
    found = milp_laminate(LaminateDesign([pairs], 3, rules=Rules(min_plies=20)))
    assert found.solver.status == "infeasible" and found.solver.proven
    assert not found.best.feasible and found.evaluations == 0
    every = enumerate_designs(LaminateDesign([pairs], 3, rules=Rules(min_plies=20)))
    assert not every.best.feasible


def test_netting_of_a_cylinder():
    """The helical and hoop thicknesses of netting carry ``pR/2`` and ``pR`` at the strength
    of their fibres; at 54.74° no hoop layer is needed."""
    out = netting_cylinder(10e6, 0.2, 20.0, 2000e6)
    a = math.radians(20.0)
    assert out["helical"] * 2000e6 * math.cos(a) ** 2 == pytest.approx(10e6 * 0.2 / 2)
    assert (out["helical"] * math.sin(a) ** 2 + out["hoop"]) * 2000e6 == pytest.approx(10e6 * 0.2)
    assert netting_cylinder(10e6, 0.2, NETTING_ANGLE, 2000e6)["hoop"] == pytest.approx(
        0.0, abs=1e-15
    )


def test_geodesic_isotensoid_dome():
    """Without an opening, the height of the dome is ``R B(3/4, 1/2) / 4 = 0.599 R``; with
    one, Clairaut's relation, a meridian flat at the opening and vertical at the cylinder,
    Laplace's equilibrium of the netting resultants along the whole meridian, its
    curvatures ``R2 / R1 = (2 r^2 - r0^2) / (r^2 - r0^2)`` (convex), and the volume and the
    area of the dome against the integrals of its meridian."""
    assert geodesic_isotensoid(1.0, 0.0).height == pytest.approx(beta(0.75, 0.5) / 4.0)
    r_cyl, r0 = 0.2, 0.05
    dome = geodesic_isotensoid(r_cyl, r0, points=4001)
    r, z, psi = dome.r, dome.z, dome.psi
    assert np.sin(np.radians(dome.alpha)) * r == pytest.approx(np.full_like(r, r0))
    assert psi[0] == pytest.approx(0.0) and psi[-1] == pytest.approx(math.pi / 2)
    assert z[-1] == 0.0 and z[0] == pytest.approx(dome.height)
    # Laplace: N_phi / R1 + N_theta / R2 = p, the curvatures from the meridian computed
    inner = slice(200, -200)
    k1 = np.cos(psi) * np.gradient(psi, r)
    k2 = np.sin(psi) / r
    r, k1, k2, psi, alpha = r[inner], k1[inner], k2[inner], psi[inner], dome.alpha[inner]
    n_phi = (r**2 - r0**2) / (2 * r * np.sin(psi))
    n_theta = n_phi * np.tan(np.radians(alpha)) ** 2
    assert np.abs(n_phi * k1 + n_theta * k2 - 1.0).max() < 2e-3
    assert k1 / k2 == pytest.approx((2 * r**2 - r0**2) / (r**2 - r0**2), rel=2e-3)
    r, z = dome.r, dome.z
    volume = np.pi * np.trapezoid(r**2, z) * -1
    assert dome.volume() == pytest.approx(volume, rel=1e-3)
    ds = np.hypot(np.diff(r), np.diff(z))
    area = np.sum(np.pi * (r[1:] + r[:-1]) * ds)
    assert dome.area() == pytest.approx(area, rel=1e-3)
    assert np.all(dome.thickness[1:] > 0.0) and dome.thickness[-1] == pytest.approx(1.0)


def test_isotensoid_vessel():
    """A hydrogen tank of 700 bar wound with T700S/epoxy, bursting at 2.25 times it: its
    geodesic angle, its netting plies, its cylinder bursting by the failure of its plies
    at the pressure of netting (the plies rounded up) after its matrix cracks, its volume
    and its composite; wound with glass, heavier."""
    tank = IsotensoidVessel(0.2, 0.9, 0.04, 2.25 * 70e6, CARBON)
    assert tank.helical_angle == pytest.approx(math.degrees(math.asin(0.2)))
    assert tank.helical_plies % 2 == 0
    assert tank.helical_plies * CARBON.thickness >= tank.netting["helical"]
    burst = tank.burst()
    assert 1.0 <= burst["last_ratio"] < 1.02
    assert burst["first"] < burst["last"]
    assert tank.volume() == pytest.approx(math.pi * 0.2**2 * 0.9 + 2 * tank.dome.volume())
    mass = tank.composite_mass()
    assert mass["total"] == pytest.approx(mass["cylinder"] + mass["domes"])
    glass = IsotensoidVessel(0.2, 0.9, 0.04, 2.25 * 70e6, GLASS)
    assert glass.composite_mass()["total"] > 2 * mass["total"]
    assert glass.burst()["last_ratio"] == pytest.approx(1.0, abs=0.02)


def test_the_model():
    """The model: the plies as slabs of their phases, symmetric, its theory that of the
    laminate and the share of its phases, the voxels finding it, its round trip, the
    errors."""
    model = CompositeLaminate(plies=[{"ply": "t700s_epoxy", "angle": 0, "count": 4},
                                     {"ply": "t700s_epoxy", "angle": 90, "count": 4},
                                     {"ply": {"catalog": "epoxy_foam", "thickness": 2e-3}}],
                              symmetric=True)  # fmt: skip
    assert model.active_phases() == {0: "outside", 1: "T700S/epoxy", 2: "epoxy foam 0.1"}
    lam = model.laminate
    assert len(lam) == 18 and lam.symmetric
    theory = model.theory()
    assert theory["thickness"] == pytest.approx(6.4) and theory["fraction_1"] == pytest.approx(
        2.4 / 6.4
    )
    assert theory["Ex"] == pytest.approx(lam.membrane()["Ex"])
    assert theory["areal_mass"] == pytest.approx(lam.mass)
    domain = mg.Domain((1.0, 1.0, 6.4), periodic=False)
    s = model.generate(domain, seed=0)
    img = s.voxelize(shape=(4, 4, 640))
    assert (img.data == 1).mean() == pytest.approx(2.4 / 6.4, abs=2e-3)
    assert model.expected_count(domain) == 18
    back = mg.models.Microstructure.from_dict(s.to_dict())
    assert back.model == model
    assert np.array_equal(back.voxelize(shape=(4, 4, 64)).data, s.voxelize(shape=(4, 4, 64)).data)
    with pytest.raises(ValueError, match="plies"):
        CompositeLaminate(plies=[])
    with pytest.raises(ValueError, match="count"):
        CompositeLaminate(plies=[{"ply": "t700s_epoxy", "count": 0}])
    with pytest.raises(ValueError, match="ply: one of"):
        CompositeLaminate(plies=[{"ply": "unobtainium"}])


def test_the_world_wide_failure_exercise():
    """The laminae of the exercise in the catalog (Soden et al. 1998, Table 1), its six
    laminates (their thicknesses: 1, 2, 1.1, 1, 1.04 and 1 mm; balanced and symmetric; the
    quasi-isotropic one isotropic in its plane) and its fourteen cases; the envelopes of a
    lamina by the maximum stress, its strengths along the axes of each plane; the errors."""
    from morphogen.laminates import wwfe

    table = {"e_glass_my750": (45.6, 16.2, 5.83, 1280, 800, 40, 145, 73),
             "e_glass_ly556": (53.48, 17.7, 5.83, 1140, 570, 35, 114, 72),
             "as4_3501_6": (126, 11, 6.6, 1950, 1480, 48, 200, 79),
             "t300_914c": (138, 11, 5.5, 1500, 900, 27, 200, 80)}  # fmt: skip
    for name, values in table.items():
        ply = catalog(name)
        got = (ply.E1 / 1e9, ply.E2 / 1e9, ply.G12 / 1e9, ply.Xt / 1e6, ply.Xc / 1e6,
               ply.Yt / 1e6, ply.Yc / 1e6, ply.S / 1e6)  # fmt: skip
        assert got == pytest.approx(values), name
    thick = {"ud_e_glass_ly556": 1.0, "90_30": 2.0, "quasi_isotropic": 1.1, "55": 1.0,
             "cross_ply": 1.04, "45": 1.0}  # fmt: skip
    for name in wwfe.LAMINATES:
        lam = wwfe.laminate(name)
        assert lam.symmetric and lam.balanced, name
        if name in thick:
            h = sum(layer.ply.thickness for layer in lam.layers)
            assert h * 1e3 == pytest.approx(thick[name]), name
    a = wwfe.laminate("quasi_isotropic").A
    assert a[0, 0] == pytest.approx(a[1, 1]) and a[2, 2] == pytest.approx((a[0, 0] - a[0, 1]) / 2)
    angles = [layer.angle for layer in wwfe.laminate("90_30").layers]
    assert angles == [90.0, 30.0, -30.0, -30.0, 30.0, 90.0]
    assert sorted(wwfe.CASES) == list(range(1, 15)) and wwfe.laminate(9).name == "55"
    env = wwfe.envelope("ud_e_glass_my750", "sy-sx", 4, criterion="max_stress") / 1e6
    assert env == pytest.approx(np.array([[0, 1280], [40, 0], [0, -800], [-145, 0]]), abs=1e-6)
    env = wwfe.envelope("ud_t300_914c", "sx-txy", 4, criterion="max_stress") / 1e6
    assert env == pytest.approx(np.array([[0, 80], [1500, 0], [0, -80], [-900, 0]]), abs=1e-6)
    env = wwfe.envelope("ud_e_glass_ly556", "sy-txy", 4, criterion="max_stress") / 1e6
    assert env == pytest.approx(np.array([[0, 72], [35, 0], [0, -72], [-114, 0]]), abs=1e-6)
    assert (wwfe.cooling(6), wwfe.cooling("55")) == (-157.0, -100.0)
    plain = wwfe.envelope("ud_e_glass_my750", "sy-sx", 4, criterion="max_stress")
    cooled = wwfe.envelope("ud_e_glass_my750", "sy-sx", 4, criterion="max_stress",
                           temperature=wwfe.cooling(3))  # fmt: skip
    assert np.allclose(cooled, plain)  # a lamina alone: free to shrink, no stresses
    cross = wwfe.laminate("cross_ply")  # its 90° plies cooled in tension across their fibres
    hot = wwfe.failure_stress(cross, (1.0, 0.0, 0.0), criterion="max_stress")
    cold = wwfe.failure_stress(cross, (1.0, 0.0, 0.0), criterion="max_stress",
                               temperature=wwfe.cooling(12))  # fmt: skip
    assert 0.5 * hot < cold < hot
    scores = wwfe.scores("max_stress")  # the 55 ranking cases of Hinton et al. (2002)
    assert len(scores) == 55 and sum(s["stage"] == "initial" for s in scores) == 9
    uniaxial = [s for s in scores if s["case"] == 3 and np.count_nonzero(s["measured"]) == 1]
    assert len(uniaxial) == 4 and all(s["ratio"] == pytest.approx(1.0) for s in uniaxial)
    tubes = wwfe.laminate("55")  # the netting ratio: the fibres alone carry it
    netting = (1.0, 2.0, 0.0)
    assert wwfe.failure_stress(tubes, netting, stage="last") > 2.0 * wwfe.failure_stress(
        tubes, netting
    )
    hoop = (0.0, 1.0, 0.0)
    assert wwfe.failure_stress(tubes, hoop, stage="last") == pytest.approx(
        wwfe.failure_stress(tubes, hoop)
    )
    with pytest.raises(ValueError, match="laminate"):
        wwfe.laminate("unobtainium")
    with pytest.raises(ValueError, match="laminate"):
        wwfe.cooling("unobtainium")
    with pytest.raises(ValueError, match="plane"):
        wwfe.envelope("45", "sx-sz")
    with pytest.raises(ValueError, match="stage"):
        wwfe.failure_stress(wwfe.laminate("45"), (1.0, 0.0, 0.0), stage="middle")


def test_the_tests_of_the_world_wide_failure_exercise():
    """Every test of the envelopes that Soden, Hinton & Kaddour (2002) tabulate: their
    number by case and stage, each in the plane of its case, the rows that the paper
    mislabels read as its text and figures have them, and the ranking strengths of Hinton
    et al. (2002) against them; the leakage of a tube predicted by its first ply failure."""
    from collections import Counter

    from morphogen.laminates import wwfe

    tests = wwfe.EXPERIMENTS
    assert Counter((case, stage) for case, stage, *_ in tests) == {
        (1, "final"): 16, (2, "final"): 34, (3, "final"): 21, (4, "final"): 47,
        (5, "final"): 44, (6, "final"): 43, (6, "initial"): 7, (9, "final"): 60,
        (9, "leakage"): 22}  # fmt: skip
    rows = {source: stress for _, _, stress, source in tests}
    assert len(rows) == len(tests) == 294
    for case, _, stress, source in tests:
        off = set(range(3)) - set(wwfe.PLANES[wwfe.CASES[case][1]])
        assert all(stress[k] == 0.0 for k in off) and any(stress), source
    assert rows["2:1.10"] == (983.4, 0.0, 122.3)  # printed negative: a tension (Fig. 2)
    assert rows["3:12"] == (1249.0, -4.0, 0.0)  # its hoop stress: along the fibres
    assert rows["9:2.1"] == (428.7, 857.4, 0.0)  # its symbols swapped: axial, then hoop
    assert rows["6c:1"] == (-347.0, -680.0, 0.0)

    def nearest(case, stress):
        return min(np.linalg.norm(np.subtract(s, stress)) for c, _, s, _ in tests if c == case)

    ranking = [(case, s) for case, _, s in wwfe.TESTS if case in (3, 4) and s != (0.0, 282.0, 0.0)]
    assert len(ranking) == 12 and all(nearest(case, s) < 1.1 for case, s in ranking)
    given = [(1, (0.0, 35.0, 0.0)), (1, (0.0, -114.0, 0.0)), (1, (0.0, 0.0, 72.0)),
             (2, (-900.0, 0.0, 0.0))]  # the strengths given to the participants  # fmt: skip
    assert all(nearest(case, s) >= 5.0 for case, s in given)
    assert np.mean([rows[f"9:1.{k}"][0] for k in range(1, 5)]) == pytest.approx(-349.0, abs=0.1)
    assert (rows["9:2.1"][1], rows["9:2.2"][1]) == (857.4, 847.1)  # case 8 broke there
    lamina = [t for t in tests if t[3] in ("3:1", "3:2", "3:3", "3:21")]
    scores = wwfe.scores("max_stress", tests=lamina)
    assert [s["ratio"] for s in scores] == pytest.approx([1.0] * 4)
    leak = next(t for t in tests if t[3] == "6a:12")
    (score,) = wwfe.scores("tsai_wu", tests=[leak])
    size = np.linalg.norm(leak[2])
    first = wwfe.failure_stress(wwfe.laminate(9), np.asarray(leak[2]) / size * 1e6,
                                criterion="tsai_wu")  # fmt: skip
    assert score["stage"] == "leakage" and score["ratio"] == pytest.approx(first / size)
    with pytest.raises(ValueError, match="stage"):
        wwfe.scores(tests=[(3, "middle", (1.0, 0.0, 0.0))])


def test_the_page_runs(tmp_path, monkeypatch):
    """The Python snippets of the page (docs/laminates.md) run as they are written, and the
    figures that it quotes are those of the vessel."""
    import re
    from pathlib import Path

    page = Path(__file__).resolve().parents[1] / "docs" / "laminates.md"
    if not page.is_file():
        pytest.skip("the documentation is not here")
    text = page.read_text(encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    ns: dict = {"__name__": "laminates_page"}
    blocks = re.findall(r"^```python\n(.*?)^```$", text, flags=re.M | re.S)
    blocks[2] = blocks[2].replace("generations=200", "generations=5")  # (its outcome aside)
    for block in blocks:
        exec(compile(block, str(page), "exec"), ns)
    tank = ns["tank"]
    assert round(tank.helical_angle, 2) == 11.54 and (tank.helical_plies, tank.hoop_plies) == (
        46,
        84,
    )
    assert (
        round(tank.netting["helical"] * 1e3, 2) == 6.70
        and round(tank.netting["hoop"] * 1e3, 2) == 12.59
    )
    assert round(tank.volume() * 1e3, 1) == 134.7 and round(tank.dome.height * 1e3) == 116
    burst = tank.burst()
    assert round(burst["first"] / 1e6, 1) == 66.8 and round(burst["last"] / 1e6, 1) == 157.6
