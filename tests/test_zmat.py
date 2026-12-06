"""Material files of Z-mat (Z-set): reading the bricks of gen_evp behaviours, their
translation to morphoGen's kernels or to MFront's brick StandardElastoViscoPlasticity
(Hill's criterion in TFEL's convention), configurations and the command line, the coverage
of Z-mat's library; with MGIS and MFront, the translations compiled, the native kernels
against MFront for the same file, and Hill's yield stresses in tension and in each shear."""

import json
import shutil

import numpy as np
import pytest
import yaml

from morphogen import cli
from morphogen.config import load_config
from morphogen.homogenization import mfront as mf
from morphogen.homogenization import zmat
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
    two = zmat.describe(TWO, native=False)["source"]
    assert two.count("inelastic_flow") == 2 and '"UserDefinedViscoplasticity"' in two
    assert 'vp : "zA * sinh((f / zK) ** zN) ** zM"' in two and "zA : 2.02e-09" in two
    assert '"Burlet-Cailletaud" {C : 25000.0, D : 10.0, eta : 0.4}' in two
    assert "Rinf : -10.0" in two  # softening: MFront, not the native kernels
    forced = zmat.zmat_material(CHABOCHE, native=False, directory=tmp_path, name="cha-boche")
    assert forced.plasticity is None and forced.mfront.behaviour == "ZmatChaboche"
    assert forced.mfront.plastic_strain == "EquivalentViscoplasticStrain"
    assert forced.mfront.source.endswith("ZmatChaboche.mfront")
    several = zmat.zmat_material(TWO, native=False, directory=tmp_path)
    assert several.mfront.plastic_strain == "EquivalentViscoplasticStrain0"
    # natively, the bricks of morphogen.behaviours: one mechanism per potential
    bricks = zmat.zmat_material(TWO, directory=tmp_path).bricks
    assert len(bricks.mechanisms) == 2 and bricks.mechanisms[1].kinematic[0].eta == 0.4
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
        ("***behavior linear_elastic\n**elasticity orthotropic\n c47 1.\n***return\n", "y1111"),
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
    assert cli.main(["zmat", str(tmp_path / "two.mat"), "--json"]) == 0
    done = json.loads(capsys.readouterr().out)
    assert done["translation"] == "bricks" and len(done["material"]["bricks"]["mechanisms"]) == 2
    laws = str(tmp_path / "laws")
    assert cli.main(["zmat", str(tmp_path / "two.mat"), "-o", laws, "--mfront", "--json"]) == 0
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


MANUAL = """
***behavior gen_evp
 **elasticity young 260000. poisson 0.3
 **potential gen_evp ev
   *flow norton
     n 7.0
     K 400.
   *criterion hill
     hilla 1.      hilld 1.
     hillb 2.      hille 1.
     hillc 3.      hillf 1.
   *kinematic nonlinear x1
     C 30000.0     m 1.0
     D 500.0       M 20000.0
   *kinematic armstrong_frederick x2
     C 3000.0 D 50.
   *isotropic constant R0 130.0
***return
"""

SUMS = """
***behavior gen_evp
 **elasticity isotropic
   G 80000. K 160000.
 **potential gen_evp ev
   *criterion mises
   *flow flow_sum
     norton
       K 140.0
       n 5.0
     norton K 400. n 2.
   *isotropic by_point
     sigeq epcum
     130.0 0.0000
     140.0 0.0001
     150.0 0.0004
     180.0 0.0028
   *store_all
***return
"""

FLOWS = """
***behavior gen_evp
 **elasticity isotropic young 200000. poisson 0.3
 **thermal_strain isotropic alpha 1.2e-5 ref_temperature 20.
 **potential gen_evp ev
   *criterion mises
   *flow sellars_tegart
     de0 1e-3 sigma0 120.0 m 1.44
   *isotropic linear_pp
     R0 100. H 5000. Ru 150.
   *kinematic nonlinear_phi C 20000. D 200. phim 0.5 omega 20.
 **potential gen_evp ev2
   *flow norton_hardening K0 100. K 50. b 10. n 4.
   *isotropic nonlinear_v2 R0 50 Q 20 b 5
***return
"""


def _cone(option: str) -> str:
    return f"""
***behavior gen_evp
 **elasticity isotropic young 2.25e4 poisson 0.125
 **potential gen_evp ep
   *criterion linear_drucker_prager
     friction_angle 20.0
     dilatation_angle 10.0
     K 1.
     {option}
   *flow plasticity
   *isotropic constant R0 30.
***return
"""


def test_the_syntaxes_of_the_manual():
    """The forms of the Z-set Materials manual (9.1): coefficients on the line of their
    brick, two pairs per line, an elasticity on one line or by its moduli G and K, Hill's
    hilla ... hillf, named kinematic variables, the static recovery M, m of *kinematic
    nonlinear (not native: the bricks), the aliases of the bricks, flow_sum of Norton flows,
    by_point, linear_pp, sellars_tegart, norton_hardening, nonlinear_phi, the options of a
    potential and the reference temperature of a constant expansion."""
    from morphogen.behaviours import bricks as bk

    (b,) = zmat.read_zmat(MANUAL)
    assert b.elasticity == ("isotropic", {"young": 260000.0, "poisson": 0.3})
    assert zmat._native(b) == (None, "a static recovery of a backstress")
    law = zmat.zmat_material(MANUAL).bricks
    (m,) = law.mechanisms
    assert m.yield_stress == 130.0 and m.flow == bk.Norton(400.0, 7.0)
    assert m.criterion == bk.Hill(1.0, 2.0, 3.0, 1.0, 1.0, 1.0)
    assert m.kinematic == (bk.ArmstrongFrederick(30000.0, 500.0, M=20000.0, m=1.0),
                           bk.ArmstrongFrederick(3000.0, 50.0))  # fmt: skip
    (m,) = zmat.zmat_material(SUMS).bricks.mechanisms
    assert m.flow == bk.DoubleNorton(140.0, 5.0, 400.0, 2.0) and m.yield_stress == 130.0
    assert m.isotropic == (bk.Table([(0, 0), (1e-4, 10), (4e-4, 20), (2.8e-3, 50)]),)
    young, nu = zmat.zmat_bricks(zmat.read_zmat(SUMS)[0])[0].elastic_constants()
    assert young == pytest.approx(9 * 160e3 * 80e3 / (3 * 160e3 + 80e3), rel=1e-12)
    assert nu == pytest.approx((3 * 160e3 - 2 * 80e3) / (2 * (3 * 160e3 + 80e3)), rel=1e-12)
    law = zmat.zmat_material(FLOWS).bricks
    first, second = law.mechanisms
    assert law.expansion == 1.2e-5
    assert first.flow == bk.Garofalo(120.0, n=1.44, rate=1e-3)  # de0 sinh(f / sigma0)^m
    assert first.isotropic == (bk.Table([(0.0, 0.0), (0.01, 50.0)]),)
    assert first.kinematic == (bk.NonlinearPhi(20000.0, 200.0, 0.5, 20.0),)
    assert second.flow == bk.ModifiedVisco(100.0, 50.0, 10.0, 4.0)
    assert second.yield_stress == 50.0 and second.isotropic == (bk.Voce(20.0, 5.0),)
    for text, match in (
        (MANUAL.replace("C 3000.0 D 50.", "C 3000.0 D 50. X 1."), r"unknown coefficients \['X'\]"),
        (MANUAL.replace("K 400.", "K 400.\n     m 2."), r"unknown coefficients \['m'\]"),
        (SUMS.replace("sigeq epcum", "sigeq time"), "sigeq epcum"),
        (FLOWS.replace("Ru 150.", "Ru 50."), "Ru above R0"),
    ):
        with pytest.raises(ValueError, match=match):
            zmat.zmat_material(text)


@pytest.mark.parametrize("option, sign, onset", [
    ("use_sigma_t", 1.0, 30.0),
    ("use_sigma_c", -1.0, 30.0),
    ("", -1.0, 30.0),  # the manual names no default: the compression here
    ("use_cohesion", 1.0, 3**0.5 * 30.0 / (1.0 + np.tan(np.radians(20.0)) / 3.0)),
])  # fmt: skip
def test_drucker_prager_of_the_manual(option, sign, onset):
    """linear_drucker_prager with K = 1, its radius R0 = 30 the yield stress in tension
    (use_sigma_t), in compression (use_sigma_c) or the cohesion (d = sqrt(3) tau): a
    prescribed stress 1 % below the onset of the flow the manual's formulas give stays
    elastic, 1 % above it passes the limit load (no solution, perfect plasticity); written
    back with use_sigma_c, the same bricks."""
    from morphogen.behaviours import Experiment

    law = zmat.zmat_material(_cone(option)).bricks
    for factor, elastic in ((0.99, True), (1.01, False)):
        e = Experiment((0, 1), (0, sign * factor * onset), "stress", substeps=50)
        strains, _, _, status = e.simulate(law)
        assert (status[0] == 0) == elastic
        if elastic:
            assert strains[0, -1, 0] == pytest.approx(sign * factor * onset / 2.25e4, rel=1e-9)
    text = zmat.write_zmat(Material(bricks=law))
    back = zmat.zmat_material(text).bricks
    assert back.parameters() == pytest.approx(law.parameters(), rel=1e-12)
    assert "use_sigma_c" in text and "K 1.0" in text


def test_elasticities_of_the_manual():
    """Z-set's components c11 ... c66 in its order (11, 22, 33, 12, 23, 31: c44 is y1212),
    transverse isotropy by its matrix (axis 3) or its engineering constants (axis 1, the
    old glt = 2 Glt)."""
    values = {"11": 200.0, "22": 210.0, "33": 220.0, "12": 70.0, "13": 60.0, "23": 65.0,
              "1212": 40.0, "2323": 45.0, "3131": 50.0}  # fmt: skip
    by_y = ["y1111 200.", "y2222 210.", "y3333 220.", "y1122 70.", "y1133 60.", "y2233 65.",
            "y1212 40.", "y2323 45.", "y3131 50."]  # fmt: skip
    by_c = ["c11 200.", "c22 210.", "c33 220.", "c12 70.", "c13 60.", "c23 65.", "c44 40.",
            "c55 45.", "c66 50."]  # fmt: skip
    assert len(values) == len(by_y)
    stiffness = []
    for rows in (by_y, by_c):
        text = "***behavior linear_elastic\n**elasticity orthotropic\n" + "\n".join(rows)
        stiffness.append(np.array(zmat.zmat_material(text + "\n***return\n").stiffness))
    assert np.array_equal(*stiffness)
    assert stiffness[0][5, 5] == 40.0 and stiffness[0][3, 3] == 45.0  # 12 and 23 (Voigt)
    matrix = "c11 200. c12 70. c13 60. c33 220. c55 45."
    text = f"***behavior linear_elastic\n**elasticity transverse\n {matrix}\n***return\n"
    c = np.array(zmat.zmat_material(text).stiffness)
    assert c[1, 1] == 200.0 and c[0, 2] == c[1, 2] == 60.0 and c[2, 2] == 220.0
    assert c[3, 3] == c[4, 4] == 45.0 and c[5, 5] == 65.0
    old = "El 115000. Et 8500. glt 9000. nult 0.32 nutt 0.40"
    new = old.replace("glt 9000.", "Glt 4500.")
    for engineering in (old, new):
        text = f"***behavior linear_elastic\n**elasticity transverse\n {engineering}\n***return\n"
        stiffness = np.array(zmat.zmat_material(text).stiffness)
        assert stiffness[5, 5] == pytest.approx(4500.0, rel=1e-12)


def test_bricks_written_to_the_manual():
    """Behaviours of bricks written as gen_evp and read back the same: a static recovery
    (M, m of *kinematic nonlinear, D 0 for Prager's), nonlinear_phi, nonlinear_evrad, a
    table as by_point, modified_visco; the potentials ep (plastic) and ev (viscous)."""
    from morphogen.behaviours import bricks as bk

    laws = [
        bk.Behaviour.chain(bk.Isotropic(200e3, 0.3), [bk.Mechanism(
            150, flow=bk.Norton(100, 6), isotropic=[bk.Voce(50, 10)],
            kinematic=[bk.ArmstrongFrederick(40e3, 300, M=2e6, m=2.0), bk.Prager(5e3, M=1e6),
                       bk.NonlinearPhi(2e4, 200, 0.5, 20)])]),
        bk.Behaviour.chain(bk.Isotropic(200e3, 0.3), [bk.Mechanism(
            150, isotropic=[bk.Table([(0, 0), (0.01, 40), (0.05, 60)])])]),
        bk.Behaviour.chain(bk.Isotropic(200e3, 0.3), [
            bk.Mechanism(0, flow=bk.ModifiedVisco(100, 50, 10, 4, 0.2), isotropic=[bk.Linear(10)]),
            bk.Mechanism(80, kinematic=[bk.BurletCailletaud(3e4, 300, 0.4)])]),
    ]  # fmt: skip
    texts = []
    for law in laws:
        texts.append(zmat.write_zmat(Material(bricks=law)))
        back = zmat.zmat_material(texts[-1]).bricks
        assert back.parameters() == law.parameters()
    assert "**potential gen_evp ev\n" in texts[0] and "      M 2000000.0\n" in texts[0]
    assert "*kinematic nonlinear X2\n      C 5000.0\n      D 0.0\n      M 1000000.0" in texts[0]
    assert "*isotropic by_point\n      sigeq epcum\n      150.0 0.0\n" in texts[1]
    assert "gen_evp ev1" in texts[2] and "gen_evp ep2" in texts[2]
    for law, match in (
        (bk.Behaviour.chain(bk.Isotropic(1.0, 0.3), [bk.Mechanism(1.0, kinematic=[
            bk.OhnoWang(1.0, 1.0, 2.0)])]), "nonlinear_phi"),
        (bk.Behaviour.chain(bk.Isotropic(1.0, 0.3), [bk.Mechanism(1.0, kinematic=[
            bk.BurletCailletaud(1.0, 1.0, 0.5, M=1.0)])]), "nonlinear_evrad"),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=match):
            zmat.write_zmat(Material(bricks=law))


VISCOELASTIC = """
***behavior linear_viscoelastic
 **K0 4000.
 **K_inf 1500.
 **G0
   1600.
 **G_inf 100.
 **shear
   tau 2. omega 0.6
 **shear
   tau 50.
   omega 0.4
 **volumic
   tau 10.
   omega 1.
***return
"""


def _differential(modulus, terms, times, strain):
    """The stress of the differential form of linear_viscoelastic (the manual, 10.5:
    ``modulus * eps + sum_i M_i (eps - alpha_i)``, ``dalpha_i/dt = (eps - alpha_i) /
    tau_i``) integrated by implicit Euler."""
    alphas = np.zeros(len(terms))
    out = []
    for k, eps in enumerate(strain):
        if k:
            dt = (times[k] - times[k - 1]) / np.array([tau for _, tau in terms])
            alphas = (alphas + dt * eps) / (1 + dt)
        out.append(
            modulus * eps + sum(m * (eps - a) for (m, _), a in zip(terms, alphas, strict=True))
        )
    return np.array(out)


def test_linear_viscoelastic():
    """linear_viscoelastic is read as its Prony series (the terms (G0 - G_inf) omega_i),
    the bricks of its generalized Maxwell model follow the differential form of the manual
    in shear and in bulk, and a network of springs and dashpots is written back to it."""
    from morphogen.behaviours import Behaviour, creep, relaxation
    from morphogen.homogenization.nonlinear import simulate_point

    (b,) = zmat.read_zmat(VISCOELASTIC)
    assert b.kind == "linear_viscoelastic" and b.viscoelastic["G0"] == 1600.0
    series = zmat.zmat_prony(b)
    assert series.shear_inf == 100.0 and series.bulk_inf == 1500.0
    assert series.shear == ((900.0, 2.0), (600.0, 50.0)) and series.bulk == ((2500.0, 10.0),)
    m = zmat.zmat_material(VISCOELASTIC)
    g0, k0 = 1600.0, 4000.0
    assert m.young == pytest.approx(9 * k0 * g0 / (3 * k0 + g0), rel=1e-12)
    assert m.poisson == pytest.approx((3 * k0 - 2 * g0) / (6 * k0 + 2 * g0), rel=1e-12)
    described = zmat.describe(VISCOELASTIC)
    assert (described["translation"], described["kind"]) == ("bricks", "viscoelastic")
    n, end, rate = 200, 100.0, 1e-4
    times = np.linspace(0.0, end, n + 1)
    shear = simulate_point(m, {"times": [0, end], "increments": [n],
                               "strain": {"12": [0, rate * end]}})  # fmt: skip
    expected = _differential(series.shear_inf, series.shear, times, rate * times)
    assert np.abs(shear.stress[:, 5] - expected).max() < 1e-12 * np.abs(expected).max()
    swelling = {axis: [0, rate * end] for axis in ("11", "22", "33")}
    bulk = simulate_point(m, {"times": [0, end], "increments": [n], "strain": swelling})
    expected = _differential(series.bulk_inf, series.bulk, times, 3 * rate * times)
    assert np.abs(bulk.stress[:, 0] - expected).max() < 1e-12 * np.abs(expected).max()
    # the resin of the tutorial (Burgers' network) to Z-set and back: the same responses
    resin = Behaviour.from_formula(
        "spring(3.2e3) - dashpot(2e7) - (spring(1.2e3) | dashpot(1.5e5))"
    )
    text = zmat.write_zmat(Material(bricks=resin), title="a resin")
    assert "***behavior linear_viscoelastic" in text and "**G_inf 0.0" in text
    (written,) = zmat.read_zmat(text)
    assert sum(omega for _, omega in written.viscoelastic["shear"]) == pytest.approx(1.0)
    back = zmat.zmat_material(text).bricks
    for test in (relaxation(0.01, 2e3, points=30), creep(30.0, 2e3, points=30)):
        a, c = test.run(resin).response, test.run(back).response
        assert np.abs(a - c).max() < 1e-8 * np.abs(a).max(), test.kind
    assert zmat.read_zmat(zmat.write_zmat(m))[0].viscoelastic["volumic"] == [(10.0, 1.0)]
    for text, match in (
        (VISCOELASTIC.replace(" **G_inf 100.", " **elasticity isotropic"), "keywords"),
        (VISCOELASTIC.replace(" **G_inf 100.", ""), "missing"),
        (VISCOELASTIC.replace("**G_inf 100.", "**G_inf 2000."), "G0 >= G_inf"),
        (VISCOELASTIC.replace("omega 0.4", "omega 0.4 beta 1"), "unknown"),
    ):
        with pytest.raises(ValueError, match=match):
            zmat.zmat_material(text)
    for formula, match in (
        ("spring(1e3) | dashpot(1e3)", "relaxation function"),
        ("spring(1e3) - (spring(1e3) | dashpot(1e3)) - slider(10)", "Kelvin unit"),
    ):
        with pytest.raises(ValueError, match=match):
            zmat.write_zmat(Material(bricks=Behaviour.from_formula(formula)))


def test_projects_of_z_set(tmp_path):
    """The tests of a material point as Z-set's simulations (the shears of the tensor), and
    an identification for Z-set's optimizer: the template of the material file with the
    variables of the free parameters, the starting file that reads back as the behaviour,
    the measures and the comparisons; the parameters that are not one coefficient of the
    file refused."""
    from morphogen.behaviours import (
        ArmstrongFrederick,
        Behaviour,
        DruckerPrager,
        Experiment,
        Isotropic,
        Mechanism,
        Norton,
        Voce,
        creep,
        cyclic,
        shear,
        tension,
    )

    law = Behaviour.chain(Isotropic(200e3, 0.3), [Mechanism(
        250.0, flow=Norton(100.0, 8.0), isotropic=[Voce(100.0, 10.0)],
        kinematic=[ArmstrongFrederick(2e4, 200.0)])], name="chaboche")  # fmt: skip
    tests = [t.with_measured(t.run(law).response) for t in (
        tension(0.02, 1e-3, points=11), cyclic(0.005, 1e-3, cycles=1), shear(0.02, 1e-3, points=11),
        creep(300.0, 100.0, points=11))]  # fmt: skip
    text = zmat.zset_simulation(tests, "law.mat", names=["t", "c", "s", "k"])
    assert text.count(" ***test ") == 4 and text.count("*file law.mat") == 4
    assert "time sig11 sig22 sig33 eto12 sig23 sig31" in text  # the shear test
    assert "     20.0 0.0 0.0 0.0 0.01 0.0 0.0" in text  # gamma 0.02: eto12 0.01
    assert "time sig11 sig22 sig33 sig12 sig23 sig31" in text  # the creep test
    free = ["R0", "Q1", "b1", "C1", "D1", "K", "n"]
    out = zmat.zset_identification(law, tests, tmp_path, free=free, method="evolution")
    template = out["template"].read_text()
    assert all(f"?{name}" in template for name in free) and "young 200000.0" in template
    (written,) = zmat.read_zmat(out["material"])
    assert zmat.zmat_bricks(written)[0].parameters() == law.parameters()
    optimize = out["optimization"].read_text()
    assert "****optimize evolution" in optimize and "max_nb_analyse 100" in optimize
    assert "   R0 250.0 min 0.25 max 250000" in optimize
    assert optimize.count("g_file_file") == 4 and "creep_at_300.test 1 2" in optimize
    back = Experiment.from_csv(out["references"][2], component="12")  # the shear, measured
    seen = np.asarray(tests[2].measured)[1:]  # (the natural state, not measured, left out)
    assert np.allclose(back.measured[1:], seen) and back.values[-1] == pytest.approx(0.02)
    cone = Behaviour.chain(Isotropic(200e3, 0.3), [Mechanism(
        100.0, criterion=DruckerPrager(0.2), flow=Norton(100.0, 8.0))])  # fmt: skip
    data = [t.with_measured(t.run(cone).response) for t in (tension(0.01, 1e-3, points=5),)]
    zmat.zset_identification(cone, data, tmp_path / "cone", free=["E"])  # E is a coefficient
    for law_, free_ in (
        (cone, ["R0"]),  # the radius scaled by the cone
        (cone, ["alpha"]),
        (Behaviour.from_formula("spring(3e3) - (spring(1e3) | dashpot(1e5))"), ["Ek1"]),
    ):  # the last: the Prony series of linear_viscoelastic
        with pytest.raises(ValueError, match="not one coefficient"):
            zmat.zset_identification(law_, data, tmp_path / "no", free=free_)
    zero = law.with_parameters({"R0": 0.0})
    with pytest.raises(ValueError, match="zero"):
        zmat.zset_identification(zero, tests, tmp_path / "no", free=["R0"], bounds={"R0": (0, 1)})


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
