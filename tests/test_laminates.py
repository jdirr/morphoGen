"""Laminates: plies of every kind, the classical lamination theory with its transverse shear,
the failure criteria and the failure of plies one by one, panels, the genetic algorithm of
stacking against the enumeration of every stack, the integer program of stacking against
the enumeration, in any units, beyond it and against the optima of Haftka & Walsh and of
Nagendra, Haftka & Gürdal, filament-wound vessels and their isotensoid domes, and the model
``composite_laminate``."""

import dataclasses
import itertools
import math
import warnings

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


def _in_units(design, length, stress):
    """A design given in metres and pascals, in units of ``length`` metres and ``stress``
    pascals."""

    def ply(p):
        names = ("E1", "E2", "G12", "G13", "G23", "Xt", "Xc", "Yt", "Yc", "S")
        values = {k: getattr(p, k) / stress for k in names if getattr(p, k) is not None}
        return dataclasses.replace(p, thickness=p.thickness / length,
                                   density=p.density * length**3, **values)  # fmt: skip

    n, d = stress * length, stress * length**3  # the units of the resultants and of D
    return LaminateDesign(
        [dataclasses.replace(o, ply=ply(o.ply)) for o in design.options], design.slots,
        [dataclasses.replace(case, N=tuple(x / n for x in case.N)) for case in design.loads],
        objective=design.objective, panel=tuple(x / length for x in design.panel),
        buckling_factor=design.buckling_factor, rules=design.rules,
        stiffness={k: x / d for k, x in design.stiffness.items()})  # fmt: skip


@pytest.mark.parametrize("name", ["buckling, contiguity and shares", "unsymmetric and balanced",
                                  "mass under buckling, contiguity and shares",
                                  "positions and outer angles"])  # fmt: skip
def test_the_integer_program_in_any_unit(name):
    """Written in metres and pascals, millimetres and MPa, micrometres and MPa, metres and GPa
    or inches and psi, a design has the same best stack: the integer program proves the
    optimum of the enumeration (made in metres and pascals), its bound the objective, and
    cuts no stack off, every constraint of these designs being among its rows."""
    make = _small_designs()[name]
    best = enumerate_designs(make()).best.objective
    for length, stress in ((1, 1), (1e-3, 1e6), (1e-6, 1e6), (1, 1e9), (0.0254, 6894.757293168)):
        found = milp_laminate(_in_units(make(), length, stress))
        unit = {"buckling": 1.0, "mass": length**2, "thickness": 1 / length}[make().objective]
        assert found.solver.status == "optimal" and found.best.feasible
        assert found.best.objective / unit == pytest.approx(best, rel=1e-9)
        assert found.solver.bound / unit == pytest.approx(best, rel=1e-6)
        assert found.solver.cuts == 0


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


@pytest.mark.parametrize(("key", "low", "angles", "objective", "load"), [
    ("A16", -1e6, (0.0, -45.0), "strength", (1e3, 2e3, -2e3)),
    ("D16", -0.05, (0.0, -45.0), "buckling", (-1e3, 0.0, 0.0)),
    ("D16", 0.0, (0.0, -45.0), "buckling", (-1e3, 0.0, 0.0)),
    ("nuxy", -0.05, (-10.0, -70.0), "strength", (1e3, 1e3, -1e3)),
])  # fmt: skip
def test_a_smallest_stiffness_of_zero_or_less(key, low, angles, objective, load):
    """Plies whose coupling or Poisson's ratio may be negative: a stack meets a smallest one of
    zero or less exactly when its own is not below it, and every search finds the best of those
    that do, which is not the best of all. Each stack is checked here."""

    def design(**limit):
        return LaminateDesign([Option(CARBON, angles=angles)], 4, [LoadCase(N=load)],
                              objective=objective, panel=(0.3, 0.1),
                              rules=Rules(max_contiguous=None), **limit)  # fmt: skip

    def held(e):
        lam = e.laminate
        own = {"A16": lam.A[0, 2], "D16": lam.D[0, 2], "nuxy": lam.membrane()["nuxy"]}
        return own[key] >= low

    free = _every(design())
    best = min(e.objective for e in free if held(e))
    assert all(e.feasible for e in free) and not held(min(free, key=lambda e: e.objective))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        every = _every(design(stiffness={key: low}))
        assert [e.feasible for e in every] == [held(e) for e in every]
        for search in (enumerate_designs, optimize_laminate, milp_laminate):
            found = search(design(stiffness={key: low})).best
            assert held(found) and found.objective == pytest.approx(best, rel=1e-9)


def test_a_limit_that_is_not_a_number():
    """A smallest stiffness or buckling factor that is not a number is refused."""
    option = Option(CARBON, angles=(0.0,))
    with pytest.raises(ValueError, match="stiffness: the limit of 'A11' is not a number"):
        LaminateDesign([option], 2, stiffness={"A66": 1.0, "A11": math.nan})
    with pytest.raises(ValueError, match="buckling_factor: not a number"):
        LaminateDesign([option], 2, panel=(0.3, 0.1), buckling_factor=math.nan)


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


# -- the published optima: Haftka & Walsh (1991), Nagendra, Haftka & Gürdal (1992) ----------

#: The graphite-epoxy of both papers, in their units: psi and in, the resultants in lb/in (the
#: load factor has none); they give no density, which no objective here needs
GRAPHITE = Ply.orthotropic("graphite-epoxy", E1=18.5e6, E2=1.89e6, G12=0.93e6, nu12=0.3,
                           thickness=0.005, density=0.0)  # fmt: skip


def _stack(text):
    """The angles of a published half stack from its outer face: ``45/-45_2/90`` (a subscript
    repeats a ply; ``±45_k``: ``k`` pairs of a 45° and a -45° ply)."""
    out = []
    for token in text.split("/"):
        angle, _, count = token.partition("_")
        k = int(count or 1)
        out += [45.0, -45.0] * k if angle == "±45" else [float(angle)] * k
    return out


def _genes(design, text):
    """The genes of a published half stack in a design."""
    angles, genes = _stack(text), []
    while angles:
        for g, (_, allele) in enumerate(design.alleles):
            allele = allele if isinstance(allele, tuple) else (allele,)
            if tuple(angles[: len(allele)]) == allele:
                genes.append(g)
                angles = angles[len(allele) :]
                break
        else:
            raise ValueError(f"no allele lays {angles[:2]}")
    return tuple(genes) + (-1,) * (design.slots - len(genes))


def _haftka_walsh(ny, nx=1.0, objective="buckling", plies=16, stiffness=None, **rules):
    """The plate of Haftka & Walsh (1991): 20 x 10 in, single plies of 0°, ±45° and 90°,
    symmetric and balanced; 16 plies for the largest buckling load, at most 16 for the
    fewest plies that do not buckle."""
    rules = {"balanced": True, "max_contiguous": None, "max_plies": 16} | rules
    if objective == "buckling":
        rules["min_plies"] = rules["max_plies"] = plies
    return LaminateDesign([Option(GRAPHITE, angles=(0.0, 45.0, -45.0, 90.0))], 8,
                          [LoadCase(N=(-nx, -ny, 0.0))], objective=objective,
                          panel=(20.0, 10.0),
                          buckling_factor=None if objective == "buckling" else 1.0,
                          stiffness=stiffness, rules=Rules(**rules))  # fmt: skip


#: Haftka & Walsh (1991), Fig. 2: Nx = 1 lb/in, Ny (lb/in) -> the stack, its load factor
HAFTKA_WALSH_FIGURE_2 = {
    0.125: ("45/-45_2/45/-45/45_2/-45", 154.06),
    0.15: ("45/-45_2/45/-45/90/45/90", 148.46),
    0.2: ("45/-45_2/90/45_2/90/-45", 137.10),
    0.24: ("45/-45/90/-45/45/-45/90/45", 129.28),
    0.25: ("45/-45_2/90_2/45/90_2", 127.49),
    0.5: ("45/90/-45/90_3/-45/45", 94.29),
    1.0: ("90/45/90_4/-45/90", 61.99),
    1.5: ("90_3/45/90_2/-45/90", 46.18),
    2.0: ("90_5/45/-45/90", 36.84),
    2.1: ("90_5/45/90/-45", 35.40),
    2.4: ("90_6/-45/45", 31.64),
    2.45: ("90_8", 31.06),
}


def test_the_integer_program_against_haftka_and_walsh_largest_loads():
    """Haftka & Walsh (1991), Fig. 2: the 16-ply stacks of largest buckling load from Ny/Nx =
    0.125 to 2.45. The program proves load factors within a unit of the last digit printed
    (0.01), and each stack printed is one of the optima (its own load factor that of the
    program); the angles of the two alike but for the signs of the ±45° plies, which
    Whitney's load factor does not see, save at Ny/Nx = 0.24, 0.5 and 2.45, where two
    patterns of angles share the optimum."""
    for ny, (stack, printed) in HAFTKA_WALSH_FIGURE_2.items():
        found = milp_laminate(_haftka_walsh(ny))
        assert found.solver.status == "optimal" and found.best.feasible
        lam = -found.best.objective
        assert abs(lam - printed) <= 0.01, (ny, lam, printed)
        design = _haftka_walsh(ny)
        published = design.evaluate(_genes(design, stack))
        assert published.feasible and -published.objective == pytest.approx(lam, rel=1e-9)
        if ny not in (0.24, 0.5, 2.45):
            assert [abs(x.angle) for x in found.best.laminate.layers] == [
                abs(x.angle) for x in published.laminate.layers
            ]


def test_the_integer_program_against_haftka_and_walsh_rules_and_stiffness():
    """Haftka & Walsh (1991), Figs. 3 and 4, at Ny/Nx = 2: no more than four plies of one
    angle in a row, a stiffness A11 of at least half that of 16 plies at 0°, and both; the
    stacks printed found (the signs of the ±45° plies aside), their load factors within 0.01
    of those printed. Without the balance, three ±45° and five 90° plies a half, the load
    factor gains less than 0.01 % (their p. 4)."""
    a11 = 0.5 * 16 * GRAPHITE.thickness * GRAPHITE.Q()[0, 0]
    cases = [
        ({}, "90_5/45/-45/90", 36.84),
        ({"max_contiguous": 4}, "90_4/45/90_2/-45", 36.59),
        ({"stiffness": {"A11": a11}}, "90_4/0_4", 33.77),
        ({"stiffness": {"A11": a11}, "max_contiguous": 4}, "90_3/0_2/90/0_2", 31.36),
    ]
    for rules, stack, printed in cases:
        found = milp_laminate(_haftka_walsh(2.0, **rules))
        assert found.solver.status == "optimal" and found.best.feasible
        assert abs(-found.best.objective - printed) <= 0.01
        angles = [abs(x.angle) for x in found.best.laminate.layers[:8]]
        assert angles == [abs(a) for a in _stack(stack)]
    balanced = -milp_laminate(_haftka_walsh(2.0)).best.objective
    free = milp_laminate(_haftka_walsh(2.0, balanced=False))
    angles = [abs(x.angle) for x in free.best.laminate.layers[:8]]
    assert (angles.count(45.0), angles.count(90.0)) == (3, 5)
    assert 0.0 < -free.best.objective / balanced - 1.0 < 1e-4


#: Haftka & Walsh (1991), Fig. 5: Nx = 30 lb/in, Ny (lb/in) -> the stack, its load factor
HAFTKA_WALSH_FIGURE_5 = {
    0.0: ("45/-45_2/45/0", 1.41),
    7.5: ("-45/45/90_3", 1.03),
    15.0: ("-45/90_2/45/90/0", 1.32),
    22.5: ("90/-45/90/45/90_2", 1.05),
    30.0: ("90_2/45/90/-45_2/45", 1.39),
    45.0: ("90_3/45/90/-45/90", 1.02),
    60.0: ("90_5/45/-45/90", 1.22),
    75.0: ("90_8", 1.02),
}


def test_the_integer_program_against_haftka_and_walsh_fewest_plies():
    """Haftka & Walsh (1991), Fig. 5: the fewest plies that do not buckle under Nx = 30 lb/in
    and Ny from 0 to 75 lb/in and, among them, the stack of largest load factor (the paper
    takes 0.001 times the load factor off the number of plies; here a second program, the
    largest load factor at that number of plies). The numbers of plies are those printed,
    the stacks printed among the optima, their load factors within 0.01 of those printed but
    at Ny = 45 lb/in: the stack printed bears 1.033, not 1.02 (1.021 is the load factor of
    90₃/±45/90₂, another stack of 14 plies)."""
    for ny, (stack, printed) in HAFTKA_WALSH_FIGURE_5.items():
        thin = milp_laminate(_haftka_walsh(ny, 30.0, "thickness"))
        assert thin.solver.status == "optimal" and thin.best.feasible
        plies = len(thin.best.laminate)
        assert plies == 2 * len(_stack(stack))
        found = milp_laminate(_haftka_walsh(ny, 30.0, plies=plies))
        assert found.solver.status == "optimal"
        lam = -found.best.objective
        design = _haftka_walsh(ny, 30.0, plies=plies)
        assert -design.evaluate(_genes(design, stack)).objective == pytest.approx(lam, rel=1e-9)
        if ny == 45.0:
            assert round(lam, 3) == 1.033
            other = design.evaluate(_genes(design, "90_3/45/-45/90_2"))
            assert round(-other.objective, 3) == 1.021
        else:
            assert abs(lam - printed) <= 0.01, (ny, lam, printed)


#: The strain limits of Nagendra et al. (1992) along the fibres, across them and in shear,
#: over the safety factor 1.5 (which their strains of Table 1 imply: 0.00533 = 0.008 / 1.5)
STRAIN_LIMITS = np.array([0.008, 0.029, 0.015]) / 1.5


def _nagendra(ny, contiguity=False, counts=None):
    """The plate of Nagendra, Haftka & Gürdal (1992): 20 x 5 in, 48 plies in stacks of two
    (0₂, ±45°, 90₂), Nx = 1 lb/in; ``counts``: the numbers of 0₂, ±45° and 90₂ stacks a half
    (their shares fixed)."""
    share = None
    if counts is not None:
        plies = {0.0: 2 * counts[0], 45.0: counts[1], -45.0: counts[1], 90.0: 2 * counts[2]}
        share = {a: (n - 0.5) / 24 for a, n in plies.items() if n}
    return LaminateDesign([Option(GRAPHITE, angles=((0.0, 0.0), (45.0, -45.0), (90.0, 90.0)))],
                          12, [LoadCase(N=(-1.0, -ny, 0.0))], objective="buckling",
                          panel=(20.0, 5.0),
                          rules=Rules(balanced=True, max_contiguous=4 if contiguity else None,
                                      min_share=share, min_plies=48, max_plies=48))  # fmt: skip


def _every_stack_of_two(ny):
    """Every stack of Nagendra et al. (1992), 3^12, by their formulas implemented here on
    their own (their Eqs. 1-8): Whitney's buckling load over m, n <= 12, the load factor at
    which the strains of the plies present reach the limits, and whether no more than four
    plies of one angle lie in a row (their Eqs. 16-17)."""
    codes = np.indices((3,) * 12, dtype=np.int8).reshape(12, -1)  # 0₂, ±45°, 90₂ outwards
    u, t = GRAPHITE.invariants(), GRAPHITE.thickness
    k = np.arange(1, 25)
    cubes = (k**3 - (k - 1) ** 3).reshape(12, 2).sum(1)
    cos2, cos4 = np.array([1.0, 0.0, -1.0]), np.array([1.0, -1.0, 1.0])
    v0 = 2 * t**3 / 3 * cubes.sum()
    v1 = 2 * t**3 / 3 * sum(c * cos2[row] for c, row in zip(cubes, codes, strict=True))
    v3 = 2 * t**3 / 3 * sum(c * cos4[row] for c, row in zip(cubes, codes, strict=True))
    d11 = u["U1"] * v0 + u["U2"] * v1 + u["U3"] * v3
    d22 = u["U1"] * v0 - u["U2"] * v1 + u["U3"] * v3
    h = u["U4"] * v0 - u["U3"] * v3 + 2 * (u["U5"] * v0 - u["U3"] * v3)  # D12 + 2 D66
    buckling = np.full(codes.shape[1], np.inf)
    for m, n in itertools.product(range(1, 13), repeat=2):
        x, y = (m / 20.0) ** 2, (n / 5.0) ** 2
        buckling = np.minimum(buckling, math.pi**2 * (d11 * x * x + 2 * h * x * y + d22 * y * y)
                              / (x + ny * y))  # fmt: skip
    w0 = 4 * t * 12
    w1, w3 = (4 * t * sum(c[row] for row in codes) for c in (cos2, cos4))
    a11 = u["U1"] * w0 + u["U2"] * w1 + u["U3"] * w3
    a22 = u["U1"] * w0 - u["U2"] * w1 + u["U3"] * w3
    a12 = u["U4"] * w0 - u["U3"] * w3
    det = a11 * a22 - a12**2
    ex, ey = (a22 - a12 * ny) / det, (a11 * ny - a12) / det  # their Eq. 5, compression > 0
    e1, e2, g12 = STRAIN_LIMITS
    present = [(codes == kind).any(0) for kind in range(3)]
    with np.errstate(divide="ignore"):
        caps = [np.minimum(e1 / abs(ex), e2 / abs(ey)),  # 0° plies (their Eq. 6)
                np.minimum(2 * min(e1, e2) / abs(ex + ey), g12 / abs(ey - ex)),  # ±45°
                np.minimum(e1 / abs(ey), e2 / abs(ex))]  # 90° plies  # fmt: skip
    strain = np.min([np.where(p, c, np.inf) for p, c in zip(present, caps, strict=True)], axis=0)
    runs = np.zeros(codes.shape[1], dtype=bool)
    for kind in (0, 2):
        s = codes == kind
        runs |= (s[:-2] & s[1:-1] & s[2:]).any(0) | (s[0] & s[1])
    return buckling, strain, ~runs


def _strain_factor(laminate, ny):
    """The load factor at which the strains of the plies, in their axes, reach the limits."""
    strains = np.abs(laminate.response(N=(-1.0, -ny, 0.0)).ply_strain).reshape(-1, 3)
    with np.errstate(divide="ignore"):
        return float(np.min(STRAIN_LIMITS / strains))


def _failure_load(ny, contiguity):
    """The largest failure load (by buckling or by the strain limits) of Nagendra et al.:
    the strains of a symmetric stack under resultants depend only on its numbers of plies,
    so each composition's strain factor is computed once, and the program proves the
    largest buckling load of its stacks; the compositions in the order of their strain
    factors, until none can do better. The load factor, the stack, the programs solved."""
    ranked = []
    for zeros in range(13):
        for pairs in range(13 - zeros):
            counts = (zeros, pairs, 12 - zeros - pairs)
            genes = (0,) * zeros + (1,) * pairs + (2,) * counts[2]
            lam = _nagendra(ny).evaluate(genes).laminate
            ranked.append((_strain_factor(lam, ny), counts))
    best, stack, programs = -math.inf, None, 0
    for strain, counts in sorted(ranked, reverse=True):
        if strain <= best:
            break
        found = milp_laminate(_nagendra(ny, contiguity, counts))
        programs += 1
        if found.best.feasible and min(-found.best.objective, strain) > best:
            best, stack = min(-found.best.objective, strain), found.best
    return best, stack, programs


#: Nagendra et al. (1992), Table 1 and Fig. 2: Ny (lb/in), the stack printed, its load factor
#: (of the failure under the strain limits, S), the constraints and how it was found
NAGENDRA = [
    (0.125, "±45_12", 16120.46, "B: branch and bound"),
    (0.125, "±45_6/0_12", 14977.92, "BS: linearized"),
    (0.125, "±45_3/0_2/±45/0_4/±45/0_4/±45/0_2", 13511.33, "BSC: linearized"),
    (0.125, "90_2/±45_2/0_2/±45/0_2/±45/0_2/±45/0_2/±45/0_2", 13514.13, "BSC: genetic"),
    (0.25, "±45_4/90_2/±45/90_2/±45_5", 13441.85, "B: branch and bound"),
    (0.25, "±45_2/90_2/±45_4/0_10", 12859.37, "BS: linearized"),
    (0.25, "±45_2/90_2/±45_3/0_4/±45/0_2/±45/0_2", 12622.44, "BSC: linearized"),
    (0.25, "90_2/±45_5/0_2/±45/0_4/±45/0_2", 12674.84, "BSC: genetic"),
    (0.5, "90_2/±45_3/90_2/±45/90_4/±45/90_2/±45/90_2", 9999.13, "BC: branch and bound"),
    (0.5, "90_2/±45_4/90_12/±45", 9999.34, "B: branch and bound"),
    (0.5, "±45_2/90_6/±45_2/90_2/±45/90_2/±45/90_2", 9999.13, "B: Fig. 2b"),
    (0.5, "90_2/±45_2/90_2/±45/90_2/±45_6", 9998.18, "BSC: linearized and genetic"),
]


def test_the_stacks_of_nagendra_haftka_and_gurdal():
    """The stacks that Nagendra et al. (1992) print: their load factors, of the buckling or,
    under the strain limits (S), of the failure (the buckling, or the strains where these
    come first), within 1e-5 of those printed (with seven digits: the last ones are not
    reproduced, as by the constants or the precision of the solver of the paper). The stacks
    for the buckling alone exceed the strain limits, by 7.7 % in shear with the contiguity at
    Ny/Nx = 0.5 (the paper's 7 %)."""
    for ny, stack, printed, how in NAGENDRA:
        design = _nagendra(ny)
        e = design.evaluate(_genes(design, stack))
        assert e.feasible and len(e.laminate) == 48
        strain = _strain_factor(e.laminate, ny)
        strained = "S" in how.split(":")[0]
        lam = min(-e.objective, strain) if strained else -e.objective
        assert lam == pytest.approx(printed, rel=1e-5), (stack, lam, printed)
        assert strained or strain < lam
        if how == "BC: branch and bound":
            assert lam / strain == pytest.approx(1.077, abs=5e-4)


#: The optima against Nagendra et al. (1992), Table 1: Ny (lb/in) and the constraints (B
#: buckling, C contiguity, S strains) -> "=" the stack printed, "~" another stack of its load
#: factor, ">" a better stack; the stack printed (the best one) and its load factor
NAGENDRA_OPTIMA = {
    (0.125, "B"): ("=", "±45_12", 16120.46),
    (0.125, "BC"): ("=", "±45_12", 16120.46),  # the contiguity changes nothing (their p. 2136)
    (0.125, "BS"): ("=", "±45_6/0_12", 14977.92),
    (0.125, "BSC"): (">", "90_2/±45_2/0_2/±45/0_2/±45/0_2/±45/0_2/±45/0_2", 13514.13),
    (0.25, "B"): (">", "±45_4/90_2/±45/90_2/±45_5", 13441.85),
    (0.25, "BC"): ("=", "±45_4/90_2/±45/90_2/±45_5", 13441.85),
    (0.25, "BS"): ("=", "±45_2/90_2/±45_4/0_10", 12859.37),
    (0.25, "BSC"): (">", "90_2/±45_5/0_2/±45/0_4/±45/0_2", 12674.84),
    (0.5, "B"): ("~", "90_2/±45_4/90_12/±45", 9999.34),
    (0.5, "BC"): ("=", "90_2/±45_3/90_2/±45/90_4/±45/90_2/±45/90_2", 9999.13),
    (0.5, "BS"): ("=", "90_2/±45_2/90_2/±45/90_2/±45_6", 9998.18),
    (0.5, "BSC"): ("=", "90_2/±45_2/90_2/±45/90_2/±45_6", 9998.18),
}


@pytest.mark.parametrize("ny", [0.125, 0.25, 0.5])
def test_the_integer_program_against_nagendra_haftka_and_gurdal(ny):
    """Nagendra et al. (1992), Table 1: the largest buckling load of 48 plies in stacks of two
    on 20 x 5 in, with no more than four plies of one angle in a row and without, and the
    largest failure load under the strain limits too (the strains of each composition once,
    the buckling of its stacks proven by the program); every optimum that of the enumeration
    of the 3^12 stacks. The stacks printed are found, or another of their load factor, but
    at Ny = 0.25 lb/in, where the stack printed for the buckling alone is the optimum with
    the contiguity, 0.017 % below that without it; and with the strains and the contiguity,
    where the optima pass the stacks printed, of the linearized programs and of the genetic
    algorithm, at Ny = 0.125 and 0.25 lb/in."""
    buckling, strain, few = _every_stack_of_two(ny)
    for kind in ("B", "BC", "BS", "BSC"):
        allowed = few if "C" in kind else np.ones_like(few)
        if "S" in kind:
            lam, stack, _ = _failure_load(ny, "C" in kind)
            enumerated = np.where(allowed, np.minimum(buckling, strain), 0.0).max()
        else:
            found = milp_laminate(_nagendra(ny, "C" in kind))
            assert found.solver.status == "optimal"
            lam, stack = -found.best.objective, found.best
            enumerated = np.where(allowed, buckling, 0.0).max()
        assert lam == pytest.approx(enumerated, rel=1e-9), kind
        how, text, printed = NAGENDRA_OPTIMA[(ny, kind)]
        if how == ">":
            assert lam > printed * (1 + 1e-4), kind
            continue
        assert lam == pytest.approx(printed, rel=1e-5), kind
        design = _nagendra(ny)
        published = design.evaluate(_genes(design, text))
        if how == "=":
            assert design.plies(stack.genes) == design.plies(published.genes), kind
        else:
            assert -published.objective == pytest.approx(lam, rel=1e-9), kind


# -- long and wide panels: Whitney's load factor over every mode ------------------------------


def _every_mode(laminate, a, b, N, most=100):
    """Whitney's load factor over the modes ``m, n <= most``, written here on its own, and
    the critical mode."""
    d = laminate.D
    x = (np.arange(1, most + 1)[:, None] * math.pi / a) ** 2
    y = (np.arange(1, most + 1)[None, :] * math.pi / b) ** 2
    load = -(N[0] * x + N[1] * y)
    k = d[0, 0] * x * x + 2 * (d[0, 1] + 2 * d[2, 2]) * x * y + d[1, 1] * y * y
    lam = np.where(load > 0, k / np.where(load > 0, load, 1.0), np.inf)
    m, n = np.unravel_index(np.argmin(lam), lam.shape)
    return float(lam[m, n]), (int(m) + 1, int(n) + 1)


#: Graphite-epoxy stacks for the panels (half stacks from the outer face)
PANEL_STACKS = {"0°": "0_3/±45/0_3", "90°": "90_3/±45/90_3", "±45°": "±45_3/0/90",
                "quasi-isotropic": "0/±45/90/0/±45/90"}  # fmt: skip


def test_whitney_buckling_over_every_mode():
    """Whitney's load factor (``whitney_buckling``) is the least over every mode: on panels
    of ``a/b`` = 1, 2, 5, 6, 8 and 10 and ``b/a`` = 5 and 10, under ``Nx`` alone, ``Ny``
    alone, biaxial compression and compression with a transverse tension, of stacks rich in
    0°, 90° and ±45° plies and quasi-isotropic, that of every mode up to 100 half-waves each
    way within 1e-12 (the critical modes up to 21 half-waves); ``modes=8`` the least of the
    modes ``m, n <= 8``, as before. Those overrate an all-90° stack under ``Nx`` by 1.4 %,
    11 % and 51 % at ``a/b`` = 5, 6 and 8, where it buckles in 9, 11 and 14 half-waves,
    about ``(a/b) (D22/D11)^(1/4)``."""
    compressions = [(-1.0, 0.0), (0.0, -1.0), (-1.0, -0.5)]  # and with a transverse tension
    loads = [*compressions, (-1.0, 0.25), (-1.0, 1.0), (0.25, -1.0), (1.0, -1.0)]
    panels = [(r * 5.0, 5.0) for r in (1, 2, 5, 6, 8, 10)] + [(5.0, 25.0), (5.0, 50.0)]
    most = 0
    for text in PANEL_STACKS.values():
        angles = _stack(text)
        lam = Laminate([(GRAPHITE, x) for x in angles + angles[::-1]])
        for (a, b), load in itertools.product(panels, loads):
            exact, mode = _every_mode(lam, a, b, load)
            assert whitney_buckling(lam, a, b, load) == pytest.approx(exact, rel=1e-12)
            most = max(most, *mode)
            capped = whitney_buckling(lam, a, b, load, modes=8)
            assert capped == pytest.approx(_every_mode(lam, a, b, load, 8)[0], rel=1e-12)
        assert whitney_buckling(lam, 40.0, 5.0, (1.0, 0.5)) == math.inf
    assert most == 21
    plies = Laminate([(GRAPHITE, 90.0)] * 16)
    ratio = (plies.D[1, 1] / plies.D[0, 0]) ** 0.25
    for r, over, waves in ((5, 0.0139, 9), (6, 0.1145, 11), (8, 0.5142, 14)):
        exact = whitney_buckling(plies, r * 5.0, 5.0, (-1.0, 0.0))
        capped = whitney_buckling(plies, r * 5.0, 5.0, (-1.0, 0.0), modes=8)
        assert capped / exact - 1 == pytest.approx(over, abs=1e-4)
        assert _every_mode(plies, r * 5.0, 5.0, (-1.0, 0.0))[1] == (waves, 1)
        assert abs(waves - r * ratio) < 1


def _every_cross_ply(count):
    """Every symmetric stack of ``count`` plies a half of 0° and 90° graphite-epoxy on its own:
    the angles from the mid-plane outwards (rows) and ``D11``, ``D22``, ``D12 + 2 D66``."""
    nu21 = GRAPHITE.nu12 * GRAPHITE.E2 / GRAPHITE.E1
    q11, q22 = GRAPHITE.E1 / (1 - GRAPHITE.nu12 * nu21), GRAPHITE.E2 / (1 - GRAPHITE.nu12 * nu21)
    q3 = GRAPHITE.nu12 * q22 + 2 * GRAPHITE.G12
    codes = np.indices((2,) * count).reshape(count, -1)  # 0: 0°, 1: 90°
    k = np.arange(1, count + 1)[:, None]
    w = 2 * GRAPHITE.thickness**3 / 3 * (k**3 - (k - 1) ** 3)
    d11 = (w * np.where(codes == 0, q11, q22)).sum(0)
    d22 = (w * np.where(codes == 0, q22, q11)).sum(0)
    return np.where(codes == 0, 0.0, 90.0), d11, d22, np.full(d11.shape, q3 * w.sum())


def _cross_ply_buckling(stiffness, a, b, N, most=100):
    """The least load factor of every stack over the modes ``m, n <= most``."""
    d11, d22, d3 = stiffness
    best = np.full(d11.shape, np.inf)
    for m, n in itertools.product(range(1, most + 1), repeat=2):
        x, y = (m * math.pi / a) ** 2, (n * math.pi / b) ** 2
        load = -(N[0] * x + N[1] * y)
        if load > 0:
            best = np.minimum(best, (d11 * x * x + 2 * d3 * x * y + d22 * y * y) / load)
    return best


def _long_panel(objective="buckling", N=(-1.0, 0.0), panel=(42.5, 5.0)):
    """Eight slots of 0° or 90° graphite-epoxy plies, symmetric: 16 plies for the largest
    buckling load, any number for the fewest under a load factor of 1."""
    rules = Rules(max_contiguous=None, **({"min_plies": 16, "max_plies": 16}
                                          if objective == "buckling" else {}))  # fmt: skip
    return LaminateDesign([Option(GRAPHITE, angles=(0.0, 90.0))], 8,
                          [LoadCase(N=(*N, 0.0))], objective=objective, panel=panel,
                          buckling_factor=None if objective == "buckling" else 1.0,
                          rules=rules)  # fmt: skip


def test_the_stacks_of_a_long_panel():
    """The 16-ply stacks of 0° and 90° plies of largest buckling load on a long panel, 42.5 x
    5 in under ``Nx`` alone: the evaluation of the design, that of the genetic algorithm,
    gives each of its 256 stacks the load factor of every mode up to 100 half-waves each way,
    written here on its own (within 1e-12), and the algorithm finds the optimum. The first
    optimum of the integer program, all 90° (465.5 by the modes ``m, n <= 8``), buckles at
    283.0 in 15 half-waves: the program adds that mode and the next ones it lacks and proves
    the optimum of the enumeration, 431.0, its stack. With a transverse tension, and on 40 x
    5 in (``a/b`` = 8), where the mode ``(8, 1)`` has ``α = β`` and reads ``D11 + 2 (D12 + 2
    D66) + D22`` alone, the same for every stack, and 57 stacks share the optimum, the
    program proves the load factor of the enumeration."""
    angles, *stiffness = _every_cross_ply(8)
    exact = _cross_ply_buckling(stiffness, 42.5, 5.0, (-1.0, 0.0))
    design = _long_panel()
    genes = [tuple(int(g) for g in row) for row in (angles[::-1] == 90.0).T]
    loads = [-design.evaluate(g).objective for g in genes]
    assert np.allclose(loads, exact, rtol=1e-12, atol=0.0)
    best = genes[int(np.argmax(exact))]
    assert np.sort(exact)[-2] < exact.max() * (1 - 1e-4)  # one optimum
    assert round(exact.max(), 1) == 431.0
    found = optimize_laminate(_long_panel(), population=30, generations=100, stall=30, seed=1)
    assert found.best.genes == best
    proven = milp_laminate(_long_panel())
    report = proven.solver
    assert report.status == "optimal" and proven.best.feasible and proven.best.genes == best
    assert -proven.best.objective == pytest.approx(exact.max(), rel=1e-9)
    first = report.log[0]
    assert first["genes"] == (1,) * 8 and first["modes"] == [(0, 15, 1)]
    assert (round(-first["objective"], 1), round(-first["evaluated"], 1)) == (465.5, 283.0)
    assert report.modes == report.solves - 1 >= 1 and report.cuts == 0
    for n_, panel in (((-1.0, 0.05), (42.5, 5.0)), ((-1.0, 0.0), (40.0, 5.0)),
                      ((-1.0, 0.05), (40.0, 5.0))):  # fmt: skip
        exact = _cross_ply_buckling(stiffness, *panel, n_)
        proven = milp_laminate(_long_panel(N=n_, panel=panel))
        assert proven.solver.status == "optimal" and proven.solver.modes >= 1
        assert -proven.best.objective == pytest.approx(exact.max(), rel=1e-9)
        if n_ == (-1.0, 0.0):
            assert np.count_nonzero(exact > exact.max() * (1 - 1e-9)) == 57


def test_the_ritz_buckling_of_a_long_panel():
    """``buckling="ritz"`` on the long panel (42.5 x 5 in) of the all-90° stack: the
    evaluation of the design takes the panel of Ritz of the laminate, its polynomials along
    the panel as many as its 15 half-waves need; its load factor 0.5 % below Whitney's with
    the transverse shear, and Whitney's within 1e-4 without it (the stack has no D16, D26),
    where ten polynomials along each edge overrated it by 40 %."""
    design = LaminateDesign([Option(GRAPHITE, angles=(90.0,))], 8,
                            [LoadCase(N=(-1.0, 0.0, 0.0))], objective="buckling",
                            panel=(42.5, 5.0), buckling="ritz",
                            rules=Rules(max_contiguous=None))  # fmt: skip
    found = design.evaluate((0,) * 8)
    laminate, ritz = found.laminate, -found.objective
    whitney = whitney_buckling(laminate, 42.5, 5.0, (-1.0, 0.0))
    panel = laminate.buckling((42.5, 5.0), "SSSS", (-1.0, 0.0, 0.0), modes=1)
    assert ritz == pytest.approx(panel.values[0], rel=1e-12)
    assert 0.004 < 1.0 - ritz / whitney < 0.006
    plate = laminate.buckling((42.5, 5.0), "SSSS", (-1.0, 0.0, 0.0), modes=1, shear=False)
    assert plate.values[0] == pytest.approx(whitney, rel=1e-4)
    ten = laminate.buckling((42.5, 5.0), "SSSS", (-1.0, 0.0, 0.0), modes=1, order=10)
    assert ten.values[0] / whitney - 1.0 > 0.39


def test_the_fewest_plies_of_a_long_panel():
    """The fewest plies of 0° and 90° that do not buckle on a panel of 40 x 5 in (``a/b`` =
    8) under ``Nx`` = -150 lb/in, alone, with a transverse tension and with a compression:
    the first optimum of the integer program, a stack that the modes ``m, n <= 8`` let pass,
    buckles below the load (its critical mode not among them); the program adds that mode
    and proves the fewest plies of the enumeration of every stack, written here on its own,
    with a stack that does not buckle."""
    for ny in (0.0, 5.0, -20.0):
        n_ = (-150.0, ny)
        for count in range(1, 9):
            angles, *stiffness = _every_cross_ply(count)
            exact = _cross_ply_buckling(stiffness, 40.0, 5.0, n_)
            if exact.max() >= 1.0:
                break
        found = milp_laminate(_long_panel("thickness", n_, (40.0, 5.0)))
        report = found.solver
        assert report.status == "optimal" and found.best.feasible
        assert len(found.best.laminate) == 2 * count
        assert found.best.details["buckling"] >= 1.0
        half = [x.angle for x in found.best.laminate.layers[count:]]  # from the mid-plane
        assert exact[np.all(angles.T == half, axis=1)][0] >= 1.0
        assert report.log[0]["violation"] > 0.0 and report.log[0]["modes"]
        assert report.modes >= 1 and report.cuts == 0


def test_the_integer_program_under_a_strong_transverse_tension():
    """A square panel of 5 in under ``Nx`` = -1 lb/in and ``Ny`` = 200 lb/in: no mode of
    eight half-waves or fewer each way loads it (none of fewer than 15 along ``x``). The
    program starts from the critical mode of an isotropic plate and proves the largest
    buckling load of the 16-ply stacks of 0° and 90° plies, that of their enumeration."""
    n_, panel = (-1.0, 200.0), (5.0, 5.0)
    exact = _cross_ply_buckling(_every_cross_ply(8)[1:], *panel, n_)
    lam = Laminate([(GRAPHITE, 0.0)] * 16)
    assert whitney_buckling(lam, *panel, n_, modes=8) == math.inf
    assert _every_mode(lam, *panel, n_)[1][0] > 14
    proven = milp_laminate(_long_panel(N=n_, panel=panel))
    assert proven.solver.status == "optimal" and proven.best.feasible
    assert -proven.best.objective == pytest.approx(exact.max(), rel=1e-9)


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


def test_the_laminate_in_the_unit_of_its_domain():
    """The plies of a configuration, 8 of 0.15 mm on 5 mm of foam, are 6200 um, 6.2 mm, 0.62
    cm or 0.0062 m thick in the box, in another model too; a ``length_unit`` given wins, and
    a domain whose unit is no length is in mm."""
    from morphogen.config import load_config

    plies = [{"ply": {"catalog": "t700s_epoxy", "thickness": 0.15e-3}, "count": 8},
             {"ply": {"catalog": "epoxy_foam", "thickness": 5e-3}}]  # fmt: skip

    def thickness(unit, held=False, **given):
        model = {"type": "composite_laminate", "plies": plies, **given}
        if held:
            model = {"type": "combination", "models": [model, model]}
        cfg = load_config({"model": model, "domain": {"size": 1.0, "unit": unit}})
        return (cfg.model.models[0] if held else cfg.model).thickness

    stack = 8 * 0.15e-3 + 5e-3  # metres
    for unit, metres in (("um", 1e-6), ("mm", 1e-3), ("cm", 1e-2), ("m", 1.0), ("px", 1e-3),
                         ("", 1e-3)):  # fmt: skip
        assert thickness(unit) == pytest.approx(stack / metres), unit
        assert thickness(unit, held=True) == pytest.approx(stack / metres), unit
    assert thickness("um", length_unit=1e-3) == pytest.approx(stack / 1e-3)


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
    assert round(ns["stiffness_left"], 3) == 0.938  # of the cracked laminate
    burst = tank.burst()
    assert round(burst["first"] / 1e6, 1) == 66.8 and round(burst["last"] / 1e6, 1) == 157.6
