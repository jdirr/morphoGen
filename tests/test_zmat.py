"""Material files of Z-mat (Z-set): reading the bricks of gen_evp behaviours, their
translation to morphoGen's kernels or to MFront's brick StandardElastoViscoPlasticity
(Hill's criterion in TFEL's convention), a static recovery of the backstresses on the
bricks of morphogen.behaviours (against the native kernels, and the recovery itself),
bricks refused rather than translated without some of their coefficients, configurations
and the command line, the coverage of Z-mat's library; with MGIS and MFront, the
translations compiled, the native kernels against MFront for the same file, and Hill's
yield stresses in tension and in each shear."""

import json
import shutil

import numpy as np
import pytest
import yaml

from morphogen import cli
from morphogen.behaviours import (
    ArmstrongFrederick,
    Behaviour,
    Experiment,
    Hill,
    Isotropic,
    Linear,
    Mechanism,
    Norton,
    Plastic,
    Prager,
)
from morphogen.config import load_config
from morphogen.homogenization import LoadingPath, simulate_point, zmat
from morphogen.homogenization import mfront as mf
from morphogen.homogenization.materials import Material

CHABOCHE = """
% the first example of gen_evp in the manual of Z-mat
***behavior gen_evp
 **elasticity isotropic
      young 200000.
      poisson 0.30
 **potential gen_evp ev
   *criterion mises
   *flow norton
           n 7.0
           K 400.
   *kinematic nonlinear
         C 15000.0
         D 300.0
   *kinematic nonlinear
         C 6000.0
         D 100.0
   *isotropic constant
           R0 130.0
***return
"""

PLASTIC = """
***material
   *integration theta_method_a 1.0 1.e-10 1500
***behavior gen_evp
**elasticity isotropic
   young 2.1e5
   poisson 0.3
 **thermal_strain isotropic
   alpha 1.2e-5
 **potential gen_evp ep
   *flow plasticity
   *criterion mises
   *isotropic nonlinear
      R0 200.
      Q 2000.0
      b 0.26
   *kinematic nonlinear X
      C 25500.0
      D 81.
***return
"""

HILL = """
***behavior gen_evp
 **elasticity isotropic
   young 70000. poisson 0.33
 **potential gen_evp ep
   *flow plasticity
   *criterion hill
    hill1 {h1} hill2 {h2} hill3 {h3} hill4 {h4} hill5 {h5} hill6 {h6}
   *isotropic linear
    R0 100. H 10.
***return
"""

TWO = """
***behavior gen_evp
 **elasticity isotropic
     young 200000.
     poisson 0.3
 **potential gen_evp ev
   *criterion mises
   *flow hyperbolic
     K 22.3
     m 1.44
     eps0 .202e-8
   *kinematic nonlinear X1
     C 2000.0
     D 50.0
   *isotropic constant
     R0 20.0
 **potential gen_evp ep
   *kinematic nonlinear_evrad X2
     C 25000.0
     D 10.0
     eta 0.4
   *isotropic nonlinear_sum
     R0 850.0
     Q1 30. b1 2000.
     Q2 -10. b2 20.
***return
"""

ANISO = {"h1": 1, "h2": 2, "h3": 3, "h4": 1.2, "h5": 1.7, "h6": 0.8}

GURSON = """
***material
   *integration theta_method_a 1.0 1.e-10 1500
   *initialize_variable
      f 0.01
***behavior porous_plastic lagrange_rotate_no_J
 **elasticity isotropic
      young 210000. poisson 0.3
 **porous_potential
    *porous_criterion gurson
           fs f
           0. 0.
           0.05 0.05
           0.6667 0.25
           q1 1.5
           q2 1.
    *shear_anisotropy mises
    *isotropic_hardening nonlinear
           R0 300.
           Q 200.
           b 10.
    *flow norton K 10. n 5.
    *strain_nucleation gaussian
           en 0.3 fn 0.04 sn 0.1
 **save_D
***return
"""

COMPACTION = """
***behavior porous_plastic
 **elasticity isotropic
    young 100000. poisson 0.3
 **porous_potential
   *porous_criterion elliptic
    F f
    0. 0.
    0.6 0.5
    C f
    1. 0.
    4. 0.5
   *flow plasticity
   *isotropic_hardening constant
    R0 100.
***return
"""

RECOVERY = """
***behavior gen_evp
 **elasticity isotropic
   young 200000.
   poisson 0.3
 **potential gen_evp ev
  *criterion mises
  *flow norton
    n 8.
    K 100.
  *isotropic constant
    R0 250.
  *kinematic nonlinear
    C 50000.
    D 400.
    M 1000.
    m 3.
***return
"""


def test_reading_and_translating_behaviours(tmp_path):
    native = zmat.describe(CHABOCHE)
    assert native["translation"] == "native"
    plasticity = native["material"]["plasticity"]
    assert plasticity == {
        "yield": 130.0,
        "kinematic": [{"C": 15000.0, "D": 300.0}, {"C": 6000.0, "D": 100.0}],
        "norton": {"K": 400.0, "n": 7.0},
    }
    material = zmat.zmat_material(PLASTIC)
    assert material.young == 210000.0 and material.expansion == pytest.approx(1.2e-5)
    assert material.plasticity.isotropic == ((2000.0, 0.26),)
    assert material.plasticity.kinematic == ((25500.0, 81.0),) and not material.plasticity.viscous
    cubic = zmat.zmat_material(
        "***behavior linear_elastic\n**elasticity cubic\n y1111 162321.0\n y1122 78075.0\n"
        " y1212 110615.0\n***return\n"
    )
    np.testing.assert_allclose(
        np.asarray(cubic.stiffness)[[0, 0, 3], [0, 1, 3]], [162321.0, 78075.0, 110615.0]
    )
    # Hill's criterion: native, its coefficients by component (Z-set's order: 11, 22, 33,
    # 12, 23, 31); for MFront, an orthotropic behaviour with TFEL's coefficients
    hill = zmat.describe(HILL.format(**ANISO))
    assert hill["translation"] == "native" and hill["kind"] == "plastic"
    aniso = zmat.zmat_material(HILL.format(**ANISO)).plasticity
    assert aniso.hill == (1.0, 2.0, 3.0, 1.2, 1.7, 0.8)
    assert aniso.to_config()["hill"] == {"11": 1.0, "22": 2.0, "33": 3.0, "12": 1.2, "23": 1.7,
                                         "31": 0.8}  # fmt: skip
    source = zmat.zmat_mfront_source(zmat.read_zmat(HILL.format(**ANISO))[0])
    assert "@OrthotropicBehaviour;" in source and '"Hill" {F : ' in source
    # MFront: several potentials, user-defined flows
    two = zmat.describe(TWO)["source"]
    assert two.count("inelastic_flow") == 2 and '"UserDefinedViscoplasticity"' in two
    assert 'vp : "zA * sinh((f / zK) ** zN) ** zM"' in two and "zA : 2.02e-09" in two
    assert '"Burlet-Cailletaud" {C : 25000.0, D : 10.0, eta : 0.4}' in two
    assert "Rinf : -10.0" in two  # softening: MFront, not the native kernels
    forced = zmat.zmat_material(CHABOCHE, native=False, directory=tmp_path, name="cha-boche")
    assert forced.plasticity is None and forced.mfront.behaviour == "ZmatChaboche"
    assert forced.mfront.plastic_strain == "EquivalentViscoplasticStrain"
    assert forced.mfront.source.endswith("ZmatChaboche.mfront")
    several = zmat.zmat_material(TWO, directory=tmp_path)
    assert several.mfront.plastic_strain == "EquivalentViscoplasticStrain0"
    errors = [
        ("***behavior umat\n***return\n", "behaviour 'umat'"),
        (CHABOCHE.replace("***return", "**interaction ev::X ev::X 1.\n***return"), "interaction"),
        (CHABOCHE.replace("R0 130.0", "R0 temperature"), "not a number"),
        (
            CHABOCHE.replace("*criterion mises", "*criterion tresca").replace(
                "*flow norton", "*flow hyperbolic"
            ),
            "criterion 'tresca'",
        ),
        ("***behavior linear_elastic\n**elasticity orthotropic\n c44 1.\n***return\n", "y1111"),
        ("% nothing\n", "behavior in the file"),
    ]
    for text, match in errors:
        with pytest.raises(ValueError, match=match):
            zmat.zmat_material(text, directory=tmp_path)


def test_porous_plastic_files(tmp_path, capsys):
    """porous_plastic: GTN with a table of the effective porosity (Tvergaard and Needleman's
    coalescence), the coefficients of a flow on its line, Chu and Needleman's nucleation and
    the initial porosity of *initialize_variable; the elliptic criterion of compaction with
    C and F tables of the porosity; Rousselier; the kinematic terms of gen_evp (linear and
    nonlinear, named) of GTN; what is not translated, and the command line."""
    from morphogen.homogenization.nonlinear import simulate_point

    out = zmat.describe(GURSON)
    assert out["translation"] == "native" and out["kind"] == "porous"
    pp = out["material"]["porous_plasticity"]
    assert pp["criterion"] == "gurson" and pp["porosity"] == 0.01 and pp["q3"] == 2.25
    assert pp["effective"] == [[0.0, 0.0], [0.05, 0.05], [0.25, 0.6667]]
    assert pp["norton"] == {"K": 10.0, "n": 5.0} and pp["isotropic"] == [{"Q": 200.0, "b": 10.0}]
    assert pp["nucleation"] == {"type": "gaussian", "yield": 0.0, "fN": 0.04, "eN": 0.3,
                                "sN": 0.1}  # fmt: skip
    assert any("lagrange_rotate_no_j" in note for note in out["notes"])
    material = zmat.zmat_material(GURSON)
    assert material.porous and material.plasticity is None and material.young == 210000.0
    path = {"times": [0, 1], "increments": 10, "strain": {"11": 0.05, "22": 0.02, "33": 0.02}}
    res = simulate_point(material, path, kinematics="finite")
    assert res.porosity[0] == 0.01 and res.porosity[-1] > 0.012
    foam = zmat.zmat_material(COMPACTION, porosity=0.4).porous_plasticity
    assert foam.criterion == "elliptic" and foam.porosity == 0.4
    assert foam.C == ((0.0, 1.0), (0.5, 4.0)) and foam.F == ((0.0, 0.0), (0.5, 0.6))
    assert "initial porosity 0" in zmat.describe(COMPACTION)["notes"][0]
    table = "F f\n    0. 0.\n    0.6 0.5\n    C f\n    1. 0.\n    4. 0.5"
    assert table in COMPACTION
    rousselier = COMPACTION.replace("elliptic", "modified_rousselier").replace(
        table, "sigma1 200. D 2. q2 1.5"
    )
    r = zmat.zmat_material(rousselier).porous_plasticity
    assert (r.criterion, r.sigma1, r.D, r.q2) == ("rousselier", 200.0, 2.0, 1.5)
    # the kinematic hardening of the matrix: the bricks of gen_evp
    kinematic = "*flow norton K 10. n 5.\n    *kinematic nonlinear X1\n           C 30000.\n"
    kinematic += "           D 200.\n    *kinematic linear X2\n           C 5000."
    hardened = GURSON.replace("*flow norton K 10. n 5.", kinematic)
    assert kinematic in hardened
    kin = zmat.zmat_material(hardened).porous_plasticity
    assert kin.kinematic == ((30000.0, 200.0), (5000.0, 0.0)) and kin.criterion == "gurson"
    assert zmat.describe(hardened)["material"]["porous_plasticity"]["kinematic"] == [
        {"C": 30000.0, "D": 200.0}, {"C": 5000.0, "D": 0.0}]  # fmt: skip
    foam = COMPACTION.replace("*flow plasticity", "*flow plasticity\n *kinematic linear\n  C 1.")
    assert zmat.zmat_material(foam).porous_plasticity.kinematic == ((1.0, 0.0),)
    errors = [
        (GURSON.replace("R0 300.", "R0 T\n 300. 20.\n 250. 400."), "depending on variables"),
        (COMPACTION.replace("elliptic", "cam_clay"), "cam_clay"),
        (COMPACTION.replace("***return", "**adiabatic_heating .9\n***return"), "adiabatic"),
        (rousselier.replace("*flow plasticity", "*flow plasticity\n *kinematic linear\n  C 1."),
         "criteria gurson and elliptic"),
        (COMPACTION.replace("*flow plasticity", "*flow plasticity\n *kinematic ziegler\n  C 1."),
         "kinematic hardening 'ziegler'"),
        (COMPACTION.replace("*flow plasticity", "*flow plasticity\n *kinematic linear\n  D 1."),
         "unknown coefficients"),
        (GURSON.replace("*shear_anisotropy mises", "*shear_anisotropy hill"), "mises only"),
        (GURSON.replace("gaussian", "crack_like gaussian"), "crack_like"),
    ]  # fmt: skip
    for text, match in errors:
        with pytest.raises(ValueError, match=match):
            zmat.zmat_material(text)
    with pytest.raises(ValueError, match="kernels only"):
        zmat.zmat_material(COMPACTION, native=False)
    (tmp_path / "gtn.mat").write_text(GURSON, encoding="utf-8")
    assert cli.main(["zmat", str(tmp_path / "gtn.mat")]) == 0
    text = capsys.readouterr().out
    assert "(finite elements, FFT, GPU)" in text and "porous_plasticity" in text and "note:" in text


def test_static_recovery_on_the_bricks(tmp_path, capsys):
    """A static recovery (M, m) of *kinematic nonlinear, which neither morphoGen's
    plasticity kernels nor MFront's brick have, goes to the bricks of morphogen.behaviours:
    Armstrong-Frederick with M and m as they are, in a configuration, the command line and
    the description of the file; MFront asked for, or the recovery with bricks that they
    do not have, is refused."""
    b = zmat.read_zmat(RECOVERY)[0]
    assert b.potentials[0].kinematic == [
        ("nonlinear", {"C": 50000.0, "D": 400.0, "M": 1000.0, "m": 3.0})
    ]
    assert zmat._native(b) == (None, "kinematic hardening nonlinear with static recovery (M, m)")
    law = Behaviour.chain(
        Isotropic(200e3, 0.3),
        [
            Mechanism(
                250.0,
                flow=Norton(100.0, 8.0),
                kinematic=[ArmstrongFrederick(5e4, 400.0, 1000.0, 3.0)],
            )
        ],
    )
    material = zmat.zmat_material(RECOVERY, directory=tmp_path)
    assert material.bricks == law and (material.young, material.poisson) == (200e3, 0.3)
    assert material.plasticity is None and material.mfront is None
    described = zmat.describe(RECOVERY)
    assert described["translation"] == "bricks" and "static recovery" in described["reason"]
    assert Material.from_config(described["material"]) == material
    (tmp_path / "recovery.mat").write_text(RECOVERY, encoding="utf-8")
    assert Material.from_config({"zmat": str(tmp_path / "recovery.mat")}) == material
    assert cli.main(["zmat", str(tmp_path / "recovery.mat")]) == 0
    out = capsys.readouterr().out
    assert out.startswith("the bricks of morphogen.behaviours") and "armstrong_frederick" in out
    assert cli.main(["zmat", str(tmp_path / "recovery.mat"), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["translation"] == "bricks"
    # the thermal strain and Hill's criterion; one mechanism per potential
    second = """ **potential gen_evp ep
  *flow plasticity
  *criterion hill
    hill1 1. hill2 1.3 hill3 0.8 hill4 1.4 hill5 1. hill6 0.9
  *isotropic linear
    R0 400. H 1000.
  *kinematic linear
    C 5000.
***return"""
    two = RECOVERY.replace("   poisson 0.3\n", "   poisson 0.3\n **thermal_strain isotropic\n"
                           "   alpha 1.2e-5\n").replace("***return", second)  # fmt: skip
    hill = Hill(1.0, 1.3, 0.8, 1.4, 1.0, 0.9)
    expected = Behaviour.chain(
        law.chains[0].elasticity,
        [law.mechanisms[0], Mechanism(400.0, hill, Plastic(), [Linear(1000.0)], [Prager(5000.0)])],
        expansion=1.2e-5,
    )
    assert zmat.zmat_material(two).bricks == expected
    assert zmat.zmat_material(two).expansion == 1.2e-5
    assert not list(tmp_path.glob("*/*.mfront"))  # no MFront source: its brick has no recovery
    # refused: MFront asked for, bricks that the bricks of morphoGen's kernels do not have,
    # one of M and m, values that the bricks refuse
    hyperbolic = "  *flow hyperbolic\n    K 22.3\n    m 1.44\n    eps0 2e-9\n"
    evrad = "    m 3.\n  *kinematic nonlinear_evrad\n    C 1. D 1. eta 0.5\n"
    refused = [
        (RECOVERY, False, r"not translated for MFront \(native: false\): the bricks"),
        (RECOVERY.replace("  *flow norton\n    n 8.\n    K 100.\n", hyperbolic), True,
         r"bricks of morphogen.behaviours only, which do not take this behaviour \(flow "
         r"hyperbolic\); MFront's brick has none"),
        (RECOVERY.replace("    m 3.\n", evrad), True,
         r"do not take this behaviour \(kinematic hardening nonlinear_evrad\)"),
        (RECOVERY.replace("    M 1000.\n", ""), True, r"a static recovery needs both M and m"),
        (RECOVERY.replace("    m 3.\n", ""), True, r"a static recovery needs both M and m"),
        (RECOVERY.replace("M 1000.", "M 0."), True, r"the static recovery needs M > 0"),
        (RECOVERY.replace("m 3.", "m 0.5"), True, r"\*kinematic nonlinear: armstrong_frederick: "
         r"C >= 0, D >= 0, M >= 0 and m >= 1"),
    ]  # fmt: skip
    for text, native, match in refused:
        with pytest.raises(ValueError, match=match):
            zmat.zmat_material(text, native=native, directory=tmp_path)
    for text in (RECOVERY, RECOVERY.replace("    m 3.\n", evrad)):
        with pytest.raises(ValueError, match=r"not translated for MFront nor in porous_plastic"):
            zmat.zmat_mfront_source(zmat.read_zmat(text)[0])
    assert not list(tmp_path.glob("*/*.mfront"))


def test_bricks_follow_the_native_kernels_and_recover():
    """The bricks of a gen_evp behaviour (without a static recovery: their translation
    alone) follow morphoGen's kernels on the same file: Chaboche's viscoplasticity with two
    backstresses, plasticity with a thermal strain, Hill's criterion; a recovery too slow
    to matter follows the file without it, and the recovery itself is that of Chaboche's
    backstrain, M and m unchanged (each step of implicit Euler at rest)."""
    hill = HILL.format(**ANISO)
    paths = ["t=0,10,30,50 n=20,40,40 E11=0,0.02,-0.02,0.02 S22=0",
             "t=0,1,2 n=20,20 E11=0,0.01,0.012 E12=0,0.004,0.01 dT=0,0,200"]  # fmt: skip
    for text in (CHABOCHE, PLASTIC, hill):
        native = zmat.zmat_material(text)
        law, why = zmat._bricks(zmat.read_zmat(text)[0])
        bricks = Material(bricks=law)
        assert native.plasticity is not None and why == ""
        assert bricks.expansion == native.expansion
        for path in map(LoadingPath.parse, paths):
            a, b = simulate_point(native, path), simulate_point(bricks, path)
            assert np.abs(a.stress - b.stress).max() < 1e-8 * np.abs(a.stress).max()
            assert np.abs(a.plastic - b.plastic).max() < 1e-10
    plain = RECOVERY.replace("    M 1000.\n", "").replace("    m 3.\n", "")
    slow = RECOVERY.replace("M 1000.", "M 1e12").replace("m 3.", "m 2.")
    path = LoadingPath.parse(paths[0])
    a = simulate_point(zmat.zmat_material(plain), path)
    b = simulate_point(zmat.zmat_material(slow), path)
    assert np.abs(a.stress - b.stress).max() < 1e-8 * np.abs(a.stress).max()
    # in a hold of the strain, the backstress recovers: the stress relaxes further
    hold = LoadingPath.parse("t=0,1,1001 n=20,200 E11=0,0.01,0.01 S22=0 S33=0")
    a = simulate_point(zmat.zmat_material(plain), hold)
    b = simulate_point(zmat.zmat_material(RECOVERY), hold)
    assert b.stress[-1, 0] < 0.8 * a.stress[-1, 0]
    # at rest, each step of implicit Euler on J = J(X) = 3/2 X11: J' + dt C (J' / M)^m = J
    c, steps = 40e3, 2000
    for big_m, m in ((4e6, 1.0), (4500.0, 3.0)):
        text = PLASTIC.replace("C 25500.0\n      D 81.", f"C {c}\n D 300. M {big_m} m {m}")
        law = zmat.zmat_material(text.replace("Q 2000.0", "Q 0.")).bricks
        assert law.mechanisms[0].kinematic == (ArmstrongFrederick(c, 300.0, big_m, m),)
        test = Experiment((0, 1, 2, 102), (0, 300, 0, 0), "stress", substeps=steps)
        _, stresses, states, status = test.simulate(law)
        x = states[0, :, law.compile().slots["b1.m1.X1"][0]]
        assert status[0] == 0 and abs(stresses[0, 3, 0]) < 1e-6
        assert 60 < 1.5 * x[2] < 200  # below R0 = 200: no flow at rest
        j, dt = 1.5 * x[2], 100.0 / steps
        for _ in range(steps):
            new = j
            for _ in range(30):  # Newton on J' + dt C (J' / M)^m - J
                new -= (new + dt * c * (new / big_m) ** m - j) / (
                    1.0 + dt * c * m * new ** (m - 1) / big_m**m
                )
            j = new
        assert j < 0.8 * 1.5 * x[2]  # a recovery, not a rounding
        assert 1.5 * x[3] == pytest.approx(j, rel=1e-6)  # Newton's tolerance, 2000 steps


def test_unused_coefficients_refused(tmp_path):
    """A brick is translated whole or refused: a static recovery where the bricks of
    morphogen.behaviours do not integrate it (porous_plastic, the other kinematic
    hardenings), or any other coefficient that the type of a brick does not have, is not
    dropped, on morphoGen's kernels or through MFront."""
    hardened = "*flow norton K 10. n 5.\n *kinematic nonlinear\n  C 30000. D 200. M 1000. m 3."
    unused = [
        # the static recovery through MFront (several potentials) and in porous_plastic
        (TWO.replace("eta 0.4", "eta 0.4 M 1000. m 3."), r"nonlinear_evrad: the static recovery"),
        (PLASTIC.replace("nonlinear X", "linear X").replace("D 81.", "M 1000. m 3."),
         r"\*kinematic linear: the static recovery \(M, m\) is not translated"),
        (GURSON.replace("*flow norton K 10. n 5.", hardened),
         r"\*kinematic nonlinear: the static recovery \(M, m\) is not translated for MFront "
         r"nor in porous_plastic"),
        # coefficients that the type of a brick does not have
        (CHABOCHE.replace("*criterion mises", "*criterion mises\n hill1 2."),
         r"\*criterion mises: unknown coefficients \['hill1'\]"),
        (HILL.format(**ANISO).replace("hill6 0.8", "hill6 0.8 F 0.5"),
         r"\*criterion hill: unknown coefficients \['F'\]"),
        (CHABOCHE.replace("K 400.", "K 400.\n eps0 1e-3"),
         r"norton: unknown coefficients \['eps0'\]"),
        (PLASTIC.replace("*flow plasticity", "*flow plasticity\n K 100."),
         r"\*flow plasticity: unknown coefficients \['K'\]"),
        (CHABOCHE.replace("R0 130.0", "R0 130.0 H 1000."),
         r"constant: unknown coefficients \['H'\]"),
        (PLASTIC.replace("b 0.26", "b 0.26\n H 1000."), r"nonlinear: unknown coefficients \['H'\]"),
        (TWO.replace("b2 20.", "b2 20. b3 5."), r"nonlinear_sum: unknown coefficients \['b3'\]"),
        (PLASTIC.replace("nonlinear X", "linear X"), r"linear: unknown coefficients \['D'\]"),
        (GURSON.replace("n 5.", "n 5. eps0 1e-3"), r"norton: unknown coefficients \['eps0'\]"),
        (GURSON.replace("b 10.", "b 10.\n H 5."), r"nonlinear: unknown coefficients \['H'\]"),
        (GURSON.replace("*shear_anisotropy mises", "*shear_anisotropy mises\n hill1 2."),
         r"\*shear_anisotropy mises: unknown coefficients \['hill1'\]"),
        # on the bricks, with a static recovery
        (RECOVERY.replace("R0 250.", "R0 250. H 10."), r"constant: unknown coefficients \['H'\]"),
        (RECOVERY.replace("m 3.", "m 3. eta 0.5"), r"nonlinear: unknown coefficients \['eta'\]"),
    ]  # fmt: skip
    for text, match in unused:
        for native in (True, False) if "gen_evp" in text else (True,):  # and through MFront
            with pytest.raises(ValueError, match=match):
                zmat.zmat_material(text, native=native, directory=tmp_path)
    assert not list(tmp_path.iterdir())  # no MFront source written without them


def test_hill_coefficients_in_tfel_convention():
    """The quadratic form of Z-mat's Hill criterion (3/2 s : M : s, components 11, 22, 33,
    12, 23, 31) equals TFEL's F (s11 - s22)^2 + G (s22 - s33)^2 + H (s33 - s11)^2 + 2 L
    s12^2 + 2 M s13^2 + 2 N s23^2 with the translated coefficients, on random stresses."""
    one = zmat._hill({f"hill{i}": 1.0 for i in range(1, 7)})
    assert one == pytest.approx({"F": 0.5, "G": 0.5, "H": 0.5, "L": 1.5, "M": 1.5, "N": 1.5})
    h = [ANISO[f"h{i}"] for i in range(1, 7)]
    c = zmat._hill({f"hill{i}": v for i, v in enumerate(h, start=1)})
    rng = np.random.default_rng(3)
    for _ in range(20):
        s11, s22, s33, s12, s13, s23 = rng.normal(size=6)
        mean = (s11 + s22 + s33) / 3
        d = np.array([s11, s22, s33]) - mean
        zset = 1.5 * (
            h[0] * d[0] ** 2
            + h[1] * d[1] ** 2
            + h[2] * d[2] ** 2
            + 2 * h[3] * s12**2
            + 2 * h[4] * s23**2
            + 2 * h[5] * s13**2
        )
        tfel = (
            c["F"] * (s11 - s22) ** 2
            + c["G"] * (s22 - s33) ** 2
            + c["H"] * (s33 - s11) ** 2
            + 2 * c["L"] * s12**2
            + 2 * c["M"] * s13**2
            + 2 * c["N"] * s23**2
        )
        assert tfel == pytest.approx(zset, rel=1e-12)


def test_configurations_and_command_line(tmp_path, capsys):
    (tmp_path / "alloy.mat").write_text(CHABOCHE, encoding="utf-8")
    (tmp_path / "hill.mat").write_text(HILL.format(**ANISO), encoding="utf-8")
    (tmp_path / "two.mat").write_text(TWO, encoding="utf-8")
    cfg = load_config(
        {
            "model": {"type": "boolean_spheres", "radius": 0.2, "volume_fraction": 0.2},
            "domain": {"size": 1.0},
            "voxels": {"shape": 8},
            "homogenization": {
                "materials": {
                    0: {"zmat": "alloy.mat", "density": 2.7},
                    1: {"young": 4e5, "poisson": 0.2},
                },
                "method": "fft",
                "properties": ["bulk_modulus"],
            },
        },
        base_dir=tmp_path,
    )
    alloy = cfg.homogenization.materials[0]
    assert alloy.plasticity.viscosity == 400.0 and alloy.density == 2.7
    with pytest.raises(Exception, match="zmat"):
        load_config(
            {
                "model": {"type": "boolean_spheres", "radius": 0.2, "volume_fraction": 0.2},
                "domain": {"size": 1.0},
                "voxels": {"shape": 8},
                "homogenization": {
                    "materials": {
                        0: {"zmat": "alloy.mat", "young": 1.0},
                        1: {"young": 4e5, "poisson": 0.2},
                    }
                },
            },
            base_dir=tmp_path,
        )
    assert cli.main(["zmat", str(tmp_path / "alloy.mat")]) == 0
    out = capsys.readouterr().out
    assert "morphoGen's kernels" in out and yaml.safe_load(out.split("\n", 1)[1])["young"] == 2e5
    assert (
        cli.main(["zmat", str(tmp_path / "two.mat"), "-o", str(tmp_path / "laws"), "--json"]) == 0
    )
    done = json.loads(capsys.readouterr().out)
    assert done["translation"] == "mfront" and (tmp_path / "laws" / "ZmatTwo.mfront").exists()
    assert cli.main(["zmat", str(tmp_path / "hill.mat"), "--json"]) == 0
    done = json.loads(capsys.readouterr().out)
    assert done["translation"] == "native" and done["material"]["plasticity"]["hill"]["33"] == 3
    assert cli.main(["zmat", "--coverage"]) == 0
    table = capsys.readouterr().out
    assert table.startswith("| category | Z-mat |") and "gen_evp" in table and "hill" in table


def test_materials_written(tmp_path):
    """The materials of morphoGen written as material files of Z-mat and read back as the
    same: each isotropic hardening brick, the kinematic terms (linear and nonlinear,
    named when several), Norton's flow, the thermal strain, cubic and anisotropic
    elasticities (distinct shear moduli: the components named, whatever their order); porous
    plasticity (Gurson with the table of its coalescence and a nucleation, the modified
    Rousselier criterion, the elliptic one with tables, the initial porosity, the kinematic
    terms of GTN and of the elliptic criterion); the materials a file of Z-mat does not hold
    refused."""
    plastic = {"young": 1.0, "poisson": 0.3}
    cases = [
        {"young": 200000.0, "poisson": 0.3},
        {**plastic, "expansion": 1.2e-5, "plasticity": {"yield": 130.0}},
        {**plastic, "plasticity": {"yield": 0.0019999999999924245, "hardening": 0.05}},
        {**plastic, "plasticity": {"yield": 0.002, "isotropic": [{"Q": 0.001, "b": 100.0}]}},
        {**plastic, "plasticity": {"yield": 0.002, "hardening": 0.01,
                                   "isotropic": [{"Q": 0.001, "b": 100.0}]}},
        {**plastic, "plasticity": {"yield": 0.002, "isotropic": [{"Q": 0.001, "b": 100.0},
                                                                 {"Q": 0.002, "b": 10.0}],
                                   "kinematic": [{"C": 0.2, "D": 200.0}, {"C": 0.05, "D": 0.0}],
                                   "norton": {"K": 0.01, "n": 5.0}}},
        {**plastic, "plasticity": {"yield": 0.002, "hardening": 0.01,
                                   "hill": {"11": 1.3, "22": 0.8, "12": 0.7, "31": 1.2}}},
        {"cubic": [168.4, 121.4, 75.4]},
    ]  # fmt: skip
    for config in cases:
        text = zmat.write_zmat(config)
        assert zmat.zmat_material(text).to_config() == Material.from_config(config).to_config()
    text = zmat.write_zmat(cases[5], tmp_path / "chaboche.mat", title="identified\non two runs")
    assert text.splitlines()[:2] == ["% identified", "% on two runs"]
    assert (tmp_path / "chaboche.mat").read_text(encoding="utf-8") == text
    assert "*kinematic nonlinear X1" in text and "*kinematic linear X2" in text
    rounded = zmat.write_zmat(cases[2], digits=3)
    assert "R0 0.002\n" in rounded and "H 0.05\n" in rounded
    with pytest.raises(ValueError, match="digits"):
        zmat.write_zmat(cases[2], digits=0)
    # a general stiffness: its shear moduli distinct, back in their places
    c = np.diag([10.0, 11.0, 12.0, 5.0, 6.0, 7.0])
    c[0, 1] = c[1, 0] = 2.0
    c[1, 2] = c[2, 1] = 4.0
    c[3, 4] = c[4, 3] = 0.5  # a coupling of the shears 23 and 31
    text = zmat.write_zmat({"stiffness": c.tolist()})
    assert "y2323 5.0" in text and "y3131 6.0" in text and "y1212 7.0" in text
    assert "y2331 0.5" in text
    assert np.array_equal(np.array(zmat.zmat_material(text).stiffness), c)
    hexagonal = Material.from_config({"hexagonal": [162.4, 92.0, 69.0, 180.7, 46.7]})
    back = zmat.zmat_material(zmat.write_zmat(hexagonal))
    assert np.array_equal(np.array(back.stiffness), np.array(hexagonal.stiffness))
    # porous plasticity, read back with its initial porosity
    matrix = {
        "yield": 300.0,
        "isotropic": [{"Q": 200.0, "b": 10.0}],
        "norton": {"K": 10.0, "n": 5.0},
    }
    nucleation = {"type": "gaussian", "fN": 0.04, "eN": 0.3, "sN": 0.1, "yield": 0.01}
    porous = [
        {"criterion": "gurson", "porosity": 0.01, "q1": 1.5, "q2": 1.0, "fc": 0.05, "fF": 0.25,
         "nucleation": nucleation, **matrix},
        {"criterion": "rousselier", "porosity": 0.002, "sigma1": 500.0, "D": 2.0, "q2": 1.2,
         "yield": 300.0, "hardening": 50.0},
        {"criterion": "gurson", "porosity": 0.02, "q1": 1.5, "q2": 1.0,
         "kinematic": [{"C": 30000.0, "D": 200.0}, {"C": 5000.0, "D": 0.0}], **matrix},
        {"criterion": "elliptic", "porosity": 0.4, "C": [[0.0, 1.0], [0.5, 4.0]],
         "F": [[0.0, 0.0], [0.6, 0.5]], "yield": 100.0, "kinematic": [{"C": 2000.0, "D": 50.0}]},
    ]  # fmt: skip
    for pp in porous:
        config = {"young": 210000.0, "poisson": 0.3, "porous_plasticity": pp}
        text = zmat.write_zmat(config)
        back = zmat.zmat_material(text).to_config()
        assert back == Material.from_config(config).to_config(), pp["criterion"]
    assert "*porous_criterion elliptic" in text and "      f 0.4\n" in text
    assert "*kinematic nonlinear\n      C 2000.0\n      D 50.0\n" in text
    hardened = zmat.write_zmat({"young": 210000.0, "poisson": 0.3, "porous_plasticity": porous[2]})
    assert "*kinematic nonlinear X1" in hardened and "*kinematic linear X2" in hardened
    gurson = zmat.write_zmat({"young": 210000.0, "poisson": 0.3, "porous_plasticity": porous[0]})
    assert "      fs f\n" in gurson and "      fn 0.04\n" in gurson
    assert zmat.read_zmat(gurson)[0].kind == "porous_plastic"
    terms = [{"Q": 0.001, "b": 100.0}, {"Q": 0.002, "b": 10.0}]
    linear_and_terms = {**plastic, "plasticity": {"yield": 0.002, "hardening": 0.01,
                                                  "isotropic": terms}}  # fmt: skip
    for config, message in (
        ("void", "a void"),
        (linear_and_terms, "no isotropic brick"),
        ({**plastic, "expansion": [1e-5, 2e-5, 3e-5]}, "isotropic thermal expansion"),
        (
            {**plastic, "porous_plasticity": {"criterion": "gurson", "yield": 1.0, "q3": 2.0}},
            "q3 is q1²",
        ),
        (
            {
                **plastic,
                "expansion": 1e-5,
                "porous_plasticity": {"criterion": "gurson", "yield": 1.0},
            },
            "thermal strain",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            zmat.write_zmat(config)


def test_coverage_table():
    statuses = {row[2] for row in zmat.COVERAGE}
    assert statuses <= {"native", "mfront", "elsewhere", "user", "no"}
    categories = {row[0] for row in zmat.COVERAGE}
    assert {"model", "criterion", "flow", "isotropic", "kinematic", "elasticity"} <= categories
    assert zmat.coverage_markdown().count("\n") == len(zmat.COVERAGE) + 2


needs_mfront = pytest.mark.skipif(
    not (mf.available() and shutil.which("mfront")), reason="MGIS and MFront (conda-forge)"
)


@needs_mfront
def test_translations_against_mfront(tmp_path):
    """The native kernels and MFront's brick agree on the same files; Hill's criterion
    yields at R0 / sqrt(3/2 (4 h1 + h2 + h3) / 9) in tension along x (and alike along y),
    and at R0 / sqrt(3 h) in each shear: the order of the shear components checked."""
    from morphogen.homogenization.nonlinear import simulate_point

    path = {"times": [0, 1, 2], "increments": [25, 25], "strain": {"11": [0, 0.01, -0.004]}}
    for k, text in enumerate((CHABOCHE, PLASTIC, HILL.format(**ANISO))):
        native = zmat.zmat_material(text)
        other = zmat.zmat_material(text, native=False, directory=tmp_path, name=f"Cmp{k}")
        a, b = simulate_point(native, path), simulate_point(other, path)
        gap = np.abs(a.stress[:, 0] - b.stress[:, 0]).max() / np.abs(a.stress[:, 0]).max()
        assert gap < 1e-8 and b.plastic[-1] == pytest.approx(a.plastic[-1], rel=1e-8)
    aniso = zmat.zmat_material(HILL.format(**ANISO), native=False, directory=tmp_path,
                               name="Hill")  # fmt: skip
    h = ANISO
    expected = {
        "11": 100.0 / np.sqrt(1.5 * (4 * h["h1"] + h["h2"] + h["h3"]) / 9),
        "22": 100.0 / np.sqrt(1.5 * (h["h1"] + 4 * h["h2"] + h["h3"]) / 9),
        "12": 100.0 / np.sqrt(3 * h["h4"]),
        "23": 100.0 / np.sqrt(3 * h["h5"]),
        "31": 100.0 / np.sqrt(3 * h["h6"]),
    }
    column = {"11": 0, "22": 1, "23": 3, "31": 4, "12": 5}
    for axis, value in expected.items():
        r = simulate_point(
            aniso, {"times": [0, 1], "increments": [200], "strain": {axis: [0, 0.008]}}
        )
        first = int(np.argmax(r.plastic > 1e-12))
        assert r.stress[first, column[axis]] == pytest.approx(value, rel=1e-4), axis  # H p
    for k, text in enumerate((TWO,)):  # several potentials and user-defined flows run
        r = simulate_point(
            zmat.zmat_material(text, directory=tmp_path, name=f"Two{k}"),
            {"times": [0, 1], "increments": [20], "strain": {"11": [0, 0.01]}},
        )
        assert r.plastic[-1] > 0 and r.stress[-1, 0] > 200.0
