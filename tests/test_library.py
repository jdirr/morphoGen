"""The library of materials (morphogen.library): its units, its entries and their values
checked against each other and against theory (the single crystals against the
polycrystals of the same metals, the fibres against their engineering constants, the
crystals of lower symmetry against their symmetry, bone and wood against the constants
measured, the fluids against the gases of the acoustics), the materials it gives the computations in
Python, in configurations, on the command line and in the interface, and the libraries of
the users (docs/library.md, theory.md §126)."""

import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

import morphogen as mg
from morphogen import cli
from morphogen import library as lib
from morphogen._utils import read_yaml
from morphogen.cli.catalog import read_templates
from morphogen.cli.samples import parse_material
from morphogen.config import ConfigError, load_config
from morphogen.homogenization import Material, homogenize, materials_from_config
from morphogen.homogenization.materials import young_poisson
from morphogen.library import Library, Units, quantity
from morphogen.library.units import IACS, VACUUM_PERMITTIVITY

LIBRARY = lib.default_library()


# -- units ----------------------------------------------------------------------------------


def test_quantities_written_with_their_units():
    """The values of the files: numbers in SI units, or numbers and their unit, read in
    decimal arithmetic (220 ppm/K is exactly the float 2.2e-4)."""
    assert quantity(2.7e3, "density") == 2700.0
    assert quantity("68.9 GPa", "stress") == 68.9e9
    assert quantity("2.70 g/cm^3", "density") == quantity("2.70 g/cm³", "density") == 2700.0
    assert quantity("167 W/(m K)", "conductivity") == quantity("167 W/(m·K)", "conductivity")
    assert quantity("220 ppm/K", "expansion") == 2.2e-4
    assert quantity("12 -0.7 ppm/K", "expansion") == (1.2e-5, -7e-7)
    assert quantity(["1 GPa", 2e9], "stress") == (1e9, 2e9)
    assert quantity("582 °C", "temperature") == pytest.approx(855.15, abs=1e-12)
    assert quantity("43 %IACS", "electrical_conductivity") == pytest.approx(0.43 * IACS)
    assert quantity("29 MPa m^1/2", "toughness") == quantity("29 MPa√m", "toughness") == 29e6
    assert quantity("12 %", "ratio") == 0.12
    # the permittivity kept relative: a number alone, or the absolute value with its unit
    assert quantity(80.1, "permittivity") == 80.1
    assert quantity("3.7e-11 F/m", "permittivity") == pytest.approx(3.7e-11 / VACUUM_PERMITTIVITY)
    for bad, kind in (("68.9 GPA", "stress"), ("GPa", "stress"), ("1 kg", "density"),
                      (True, "stress"), ("nan Pa", "stress")):  # fmt: skip
        with pytest.raises(ValueError):
            quantity(bad, kind)


def test_units_of_a_study():
    """The units in which the library gives its values: SI by default, the stresses alone
    (the moduli in GPa, the rest in SI units), units of several kinds, a mapping; the kinds
    that are products of others follow them; their round trip through a configuration."""
    si = Units.parse(None)
    assert si.si and si == Units.parse("SI") and si.factor("stress") == 1.0
    assert si.name("permittivity") == "relative" and si.convert(4.0, "permittivity") == 4.0
    gpa = Units.parse("GPa")
    assert gpa.factor("stress") == 1e9 and gpa.factor("density") == 1.0
    assert gpa.name("toughness") == "GPa m^1/2" and gpa.factor("fracture_energy") == 1e9
    mm = Units.parse("MPa mm")
    assert mm == Units.parse({"length": "mm", "stress": "MPa"}) == Units.parse("mm MPa")
    assert mm.factor("fracture_energy") == pytest.approx(1e3)  # MPa mm = N/mm = kJ/m^2
    assert mm.factor("toughness") == pytest.approx(1e6 * math.sqrt(1e-3))
    assert mm.factor("diffusivity") == pytest.approx(1e-6) and mm.name("viscosity") == "MPa s"
    absolute = Units.parse({"permittivity": "F/m"})
    assert absolute.convert(10.0, "permittivity") == pytest.approx(10 * VACUUM_PERMITTIVITY)
    own = Units.parse({"conductivity": 1e-3, "density": "g/cm^3"})
    assert own.convert(167.0, "conductivity") == pytest.approx(167e3)
    assert own.convert(2700.0, "density") == pytest.approx(2.7)
    for units in (si, gpa, mm, absolute, own, Units.parse("GPa g/cm^3")):
        assert Units.parse(units.to_config()) == units
    assert gpa.to_config() == "GPa" and mm.to_config() == "MPa mm"
    for bad in ("GPA", "MPa GPa", {"stress": "GW"}, {"colour": "red"}, {"temperature": "°C"},
                {"stress": -1.0}, 3):  # fmt: skip
        with pytest.raises(ValueError):
            Units.parse(bad)


# -- the entries ----------------------------------------------------------------------------


def test_every_entry_gives_its_material():
    """Every material of the library gives a Material, in SI units and in GPa (the same
    values divided by 10^9 for the stresses, the others the same); its sources are known
    references; its names are found in any case and spelling."""
    assert len(LIBRARY) >= 75
    assert {"metal", "crystal", "ceramic", "glass", "polymer", "elastomer", "fibre",
            "fluid", "rock", "biological", "wood"} <= set(LIBRARY.categories)  # fmt: skip
    for e in LIBRARY:
        si, gpa = e.material(), e.material("GPa")
        assert e.sources and all(s in LIBRARY.sources for s in e.sources)
        assert e.title and e.category and e.note, e.name
        if e.elastic:
            assert np.allclose(gpa.matrix("elastic"), si.matrix("elastic") / 1e9, rtol=1e-12)
            assert np.linalg.eigvalsh(si.matrix("elastic")).min() > 0.0
        for key in ("density", "conductivity", "expansion", "permittivity"):
            assert getattr(gpa, key) == getattr(si, key), (e.name, key)
        for b in e.behaviours:
            assert e.material("MPa", behaviour=b).nonlinear
        assert LIBRARY[e.name.upper().replace("_", " ")] is e
        for a in e.aliases:
            assert LIBRARY[a] is e
    assert LIBRARY["Aluminum 6061-T6"].name == "aluminium_6061_t6"
    with pytest.raises(ValueError, match="did you mean aluminium_6061_t6"):
        LIBRARY["alu6061"]
    with pytest.raises(ValueError, match="unknown material"):
        LIBRARY["unobtainium"]
    assert lib.names("fluid") == ["air", "water"]
    assert [e.name for e in lib.search("stainless")] == ["stainless_304", "stainless_316l"]
    assert all(e.has("tensile_strength") for e in lib.search(category="fibre"))


def test_the_crystals_average_to_the_polycrystals():
    """The Hill average of each single crystal over uniform orientations gives the
    isotropic moduli of the polycrystal of the same metal, measured on its own, within 2 %
    (Young's modulus) and 0.01 (Poisson's ratio); nickel's polycrystal is some 10 % softer
    than its crystal, magnetized to saturation when measured (the Delta E effect)."""
    pairs = {"aluminium": "aluminium_crystal", "copper": "copper_crystal",
             "iron": "iron_crystal", "tungsten": "tungsten_crystal",
             "silver": "silver_crystal", "gold": "gold_crystal",
             "magnesium": "magnesium_crystal", "niobium": "niobium_crystal"}  # fmt: skip
    for poly, crystal in pairs.items():
        young, poisson = young_poisson(*LIBRARY[crystal].moduli("hill"))
        assert LIBRARY[poly].value("young") == pytest.approx(young, rel=0.02), poly
        assert LIBRARY[poly].value("poisson") == pytest.approx(poisson, abs=0.01), poly
        # and between the bounds of Voigt and Reuss
        lower, upper = (young_poisson(*LIBRARY[crystal].moduli(a))[0] for a in ("reuss", "voigt"))
        assert lower <= young <= upper
    young = young_poisson(*LIBRARY["nickel_crystal"].moduli("hill"))[0]
    assert 0.08 < 1.0 - LIBRARY["nickel"].value("young") / young < 0.13
    # tungsten is isotropic within 2 % (Zener's ratio 2 C44 / (C11 - C12)), copper not
    c11, c12, c44 = LIBRARY["tungsten_crystal"].elasticity[1]
    assert 2 * c44 / (c11 - c12) == pytest.approx(1.0, abs=0.02)
    c11, c12, c44 = LIBRARY["copper_crystal"].elasticity[1]
    assert 2 * c44 / (c11 - c12) == pytest.approx(3.21, abs=0.01)


def test_the_fibres_keep_their_engineering_constants():
    """The stiffness of a fibre transversely isotropic about its axis 3 gives back the
    engineering constants of its file to round-off; its Young's modulus is the axial one,
    its expansions (transverse, axial) its tensor's principal values."""
    for name in ("carbon_t300", "carbon_as4"):
        e = LIBRARY[name]
        c = e.elasticity[1]
        m = e.material("GPa")
        s = np.linalg.inv(m.matrix("elastic"))
        assert 1 / s[2, 2] == pytest.approx(c["axial_young"] / 1e9, rel=1e-12)
        assert 1 / s[0, 0] == pytest.approx(c["transverse_young"] / 1e9, rel=1e-12)
        assert -s[0, 2] / s[2, 2] == pytest.approx(c["axial_poisson"], rel=1e-12)
        assert 1 / s[3, 3] == pytest.approx(c["axial_shear"] / 1e9, rel=1e-12)
        assert 1 / s[5, 5] == pytest.approx(7.0, rel=1e-12)  # the transverse shear, GPa
        assert e.value("young", "GPa") == c["axial_young"] / 1e9 and m.symmetry == "hexagonal"
        assert np.allclose(np.diag(m.expansion_tensor()), [*e.values["expansion"][:1] * 2,
                                                            e.values["expansion"][1]])  # fmt: skip


def test_minerals_bone_and_wood_in_their_axes():
    """The crystals of lower symmetry and the orthotropic materials: the trigonal stiffness
    of quartz kept by a third of a turn about its axis c and a half turn about its diad,
    not by a sixth; the orthorhombic one of aragonite kept by the half turns about its three
    axes, not by a quarter; the stiffness of the technical constants of cortical bone
    within 0.6 % of the one Ashman et al. measured; the engineering constants of wood given
    back to round-off, its minor Poisson's ratios those of the symmetry; the errors."""

    def turned(material, euler):
        return np.asarray(material.matrix("elastic", euler=euler))

    quartz = LIBRARY["quartz_crystal"].material("GPa")
    c = turned(quartz, None)
    assert LIBRARY["quartz"].symmetry == "trigonal" and c[0, 3] == -17.91 == -c[1, 3] == c[4, 5]
    assert c[5, 5] == pytest.approx((86.74 - 6.99) / 2, rel=1e-12)
    assert np.allclose(turned(quartz, [120, 0, 0]), c, atol=1e-10)
    assert np.allclose(turned(quartz, [0, 180, 0]), c, atol=1e-10)
    assert np.abs(turned(quartz, [60, 0, 0]) - c).max() > 30.0  # 2 |C14|: not hexagonal
    aragonite = LIBRARY["aragonite"].material("GPa")
    c = turned(aragonite, None)
    for euler in ([180, 0, 0], [0, 180, 0], [90, 180, 90]):
        assert np.allclose(turned(aragonite, euler), c, atol=1e-10)
    assert np.abs(turned(aragonite, [90, 0, 0]) - c).max() > 50.0
    assert (c[0, 0], c[1, 1], c[2, 2], c[1, 2], c[4, 4]) == (171.1, 110.1, 98.4, 41.9, 24.2)
    # the Hill average of each crystal between the bounds, its bulk modulus exact for cubic
    for name in ("quartz", "calcite", "aragonite", "olivine", "sapphire", "periclase", "halite"):
        (kv, gv), (kh, gh), (kr, gr) = (LIBRARY[name].moduli(a) for a in ("voigt", "hill", "reuss"))
        assert kr <= kh <= kv and gr <= gh <= gv, name
    c11, c12, _ = LIBRARY["halite"].elasticity[1]
    assert LIBRARY["halite"].moduli()[0] == pytest.approx((c11 + 2 * c12) / 3, rel=1e-12)
    # cortical bone: Ashman's measured stiffness from its technical constants
    measured = {(0, 0): 18.0, (1, 1): 20.2, (2, 2): 27.6, (3, 3): 6.23, (4, 4): 5.61,
                (5, 5): 4.52, (0, 1): 9.98, (0, 2): 10.1, (1, 2): 10.7}  # fmt: skip
    bone = np.asarray(LIBRARY["cortical_bone"].material("GPa").matrix("elastic"))
    for (i, j), value in measured.items():
        assert bone[i, j] == pytest.approx(value, rel=0.006), (i, j)
    assert LIBRARY["cortical_bone"].symmetry == "orthotropic"
    assert bone[0, 3] == bone[2, 5] == 0.0
    # wood: its constants given back, the minor Poisson's ratios of the symmetry
    for name, minor in (("sitka_spruce", 0.040), ("douglas_fir", 0.036)):
        entry = LIBRARY[name]
        constants = entry.elasticity[1]
        s = np.linalg.inv(entry.material("GPa").matrix("elastic"))
        young = [constants[f"young_{i}"] / 1e9 for i in (1, 2, 3)]
        assert np.allclose(1.0 / np.diag(s)[:3], young, rtol=1e-12)
        shear = [constants[f"shear_{p}"] / 1e9 for p in ("23", "13", "12")]
        assert np.allclose(1.0 / np.diag(s)[3:], shear, rtol=1e-12)
        assert -s[2, 0] / s[2, 2] == pytest.approx(constants["poisson_31"], rel=1e-12)  # nu_LR
        assert -s[2, 1] / s[2, 2] == pytest.approx(constants["poisson_32"], rel=1e-12)  # nu_LT
        assert -s[0, 1] / s[0, 0] == pytest.approx(constants["poisson_12"], rel=1e-12)  # nu_RT
        nu_rl = -s[0, 2] / s[0, 0]
        assert nu_rl == pytest.approx(constants["poisson_31"] * young[0] / young[2], rel=1e-12)
        assert 0.4 < nu_rl / minor < 0.8  # the measured nu_RL is larger, as usual in wood
    rows = {r["property"]: r for r in LIBRARY["sitka_spruce"].rows("GPa")}
    assert rows["young_3"]["value"] == 11.9 and rows["poisson_31"]["unit"] == ""
    assert {r["property"]: r["unit"] for r in LIBRARY["carbon_t300"].rows()}["axial_young"] == "Pa"
    assert "Hill" in rows["young"]["description"]
    rows = {r["property"]: r for r in LIBRARY["calcite"].rows("GPa")}
    assert rows["C14"]["value"] == -20.0 and rows["C33"]["unit"] == "GPa"
    # the errors of the new forms
    base = {"title": "x", "category": "crystal", "sources": ["typical"]}
    orthotropic = {"young_1": 1.0, "young_2": 2.0, "young_3": 3.0, "shear_23": 1.0,
                   "shear_13": 1.0, "shear_12": 1.0, "poisson_12": 0.2, "poisson_13": 0.2,
                   "poisson_23": 0.2}  # fmt: skip
    entry = lib.Entry.from_mapping("x", {**base, "orthotropic": orthotropic})
    assert entry.symmetry == "orthotropic" and entry.isotropic is False
    for bad in ({k: v for k, v in orthotropic.items() if k != "poisson_23"},
                {**orthotropic, "poisson_32": 0.1}, {**orthotropic, "poisson_12": 2.0},
                {**orthotropic, "young_4": 1.0}):  # fmt: skip
        with pytest.raises(ValueError, match="orthotropic"):
            lib.Entry.from_mapping("x", {**base, "orthotropic": bad})
    with pytest.raises(ValueError, match="trigonal: 6 constants"):
        lib.Entry.from_mapping("x", {**base, "trigonal": "86.7 7.0 11.9 107.2 57.9 GPa"})
    with pytest.raises(ValueError, match="trigonal: the constants of a stable crystal"):
        lib.Entry.from_mapping("x", {**base, "trigonal": "86.7 7.0 11.9 -60 107.2 57.9 GPa"})
    with pytest.raises(ValueError, match="two values"):
        lib.Entry.from_mapping("x", {**base, "orthorhombic": [3, 1, 1, 3, 1, 3, 1, 1, 1],
                                     "conductivity": [1.0, 2.0]})  # fmt: skip
    trigonal = {**base, "trigonal": [3, 1, 1, 0.5, 3, 1], "expansion": [1e-6, 2e-6]}
    assert lib.Entry.from_mapping("x", trigonal).symmetry == "trigonal"


def test_derived_values():
    """The values an entry derives: the fracture energy of the toughness in plane strain,
    the volumetric heat capacity and the thermal diffusivity; the isotropic moduli."""
    alumina = LIBRARY["alumina"]
    k, e, nu = 3.5e6, 416e9, 0.231
    assert alumina.value("fracture_energy") == pytest.approx(k**2 * (1 - nu**2) / e)
    assert alumina.value("fracture_energy", "MPa mm") == pytest.approx(
        k**2 * (1 - nu**2) / e / 1e3)  # fmt: skip
    copper = LIBRARY["copper"]
    assert copper.value("heat_capacity") == pytest.approx(8960 * 385)
    assert copper.value("thermal_diffusivity") == pytest.approx(401 / (8960 * 385))
    assert copper.value("thermal_diffusivity", "MPa mm") == pytest.approx(116.2, abs=0.1)
    bulk, shear = LIBRARY["epoxy"].value("bulk", "GPa"), LIBRARY["epoxy"].value("shear", "GPa")
    assert young_poisson(bulk, shear) == pytest.approx((3.35, 0.35))
    assert LIBRARY["aluminium_6061_t6"].value("yield_strength", "MPa") == 276.0
    assert LIBRARY["aluminium_6061_t6"].value("melting_point") == pytest.approx(855.15)
    with pytest.raises(ValueError, match="no toughness"):
        LIBRARY["epoxy"].value("toughness")
    with pytest.raises(ValueError, match="unknown property"):
        LIBRARY["epoxy"].value("colour")
    rows = {r["property"]: r for r in LIBRARY["copper_crystal"].rows("GPa")}
    assert rows["C44"]["value"] == pytest.approx(75.4) and "Hill" in rows["young"]["description"]


def test_the_fluids():
    """Air gives the acoustics its Fluid, morphoGen's AIR, whose speed of sound and Prandtl
    number agree with the entry's; water's speed of sound and density give its bulk
    modulus, its Prandtl number its viscosity, specific heat and conductivity; the fluids'
    materials hold their transport coefficients only."""
    from morphogen.homogenization.acoustics import AIR

    air, water = LIBRARY["air"], LIBRARY["water"]
    assert air.fluid() == AIR
    assert air.value("sound_speed") == pytest.approx(AIR.sound_speed, rel=1e-3)
    prandtl = air.value("viscosity") * air.value("specific_heat") / air.value("conductivity")
    assert prandtl == pytest.approx(air.value("prandtl"), rel=0.01)
    assert water.value("density") * water.value("sound_speed") ** 2 == pytest.approx(
        2.19e9, rel=0.01
    )
    prandtl = water.value("viscosity") * water.value("specific_heat") / water.value("conductivity")
    assert prandtl == pytest.approx(7.0, rel=0.01)
    m = water.material()
    assert not m.elastic and m.conductivity == 0.5984 and m.permittivity == 80.1
    with pytest.raises(ValueError, match="not a gas"):
        water.fluid()


# -- the materials of the computations -------------------------------------------------------


def test_materials_of_the_configurations():
    """A phase names a material of the library, with values of its own, a behaviour, a
    crystal as its Hill average; the units of the values of the library; the phases that mix
    them with values written by hand need their units."""
    glass = {"library": "e_glass", "young": 72.0}
    m = materials_from_config({"units": "GPa", 0: "epoxy", 1: glass, 2: "void"})
    assert m[0] == lib.material("epoxy", "GPa") and m[0].density == 1200.0
    assert m[1].young == 72.0 and m[1].poisson == 0.2 and m[2].void
    si = materials_from_config({0: "epoxy", 1: "e_glass"})
    assert si[1].young == 74e9
    assert materials_from_config({0: "epoxy"}, units="MPa")[0].young == pytest.approx(3350.0)
    with pytest.raises(ValueError, match="give their units"):
        materials_from_config({0: "epoxy", 1: {"young": 70.0, "poisson": 0.2}})
    with pytest.raises(ValueError, match="give their units"):
        materials_from_config({0: {"library": "epoxy", "young": 3.0}})
    # dimensionless values of their own need no units
    assert materials_from_config({0: {"library": "epoxy", "poisson": 0.38}})[0].poisson == 0.38
    with pytest.raises(ValueError, match="given twice"):
        materials_from_config({"units": "GPa", 0: "epoxy"}, units="GPa")
    with pytest.raises(ValueError, match=r"materials\[0\]: unknown material 'epxoy'"):
        materials_from_config({0: "epxoy"})
    with pytest.raises(ValueError, match=r"materials\.units"):
        materials_from_config({"units": "GPA", 0: "epoxy"})
    # a crystal: its constants, its Hill average, or isotropic constants of its own
    copper = materials_from_config({"units": "GPa", 0: "copper_crystal"})[0]
    assert copper.symmetry == "cubic" and copper.stiffness[3][3] == pytest.approx(75.4)
    hill = materials_from_config({"units": "GPa", 0: {"library": "copper_crystal",
                                                      "isotropic": True}})[0]  # fmt: skip
    assert hill.isotropic and hill.young == pytest.approx(127.35, abs=0.01)
    own = {"library": "copper_crystal", "young": 128.0, "poisson": 0.34}
    own = materials_from_config({"units": "GPa", 0: own})[0]
    assert own.isotropic and own.young == 128.0 and own.density == 8960.0
    with pytest.raises(ValueError, match="young and poisson both"):
        materials_from_config({"units": "GPa", 0: {"library": "copper_crystal", "young": 128}})
    # a behaviour of the library, its stresses in the units
    rubber = {"library": "natural_rubber", "behaviour": "hyperelasticity"}
    rubber = materials_from_config({"units": "MPa", 0: rubber})[0]
    assert rubber.hyperelasticity.model == "ogden" and rubber.hyperelasticity.bulk == 2000.0
    assert rubber.shear == pytest.approx(0.4143195, rel=1e-9)
    with pytest.raises(ValueError, match="no behaviour 'plasticity'"):
        materials_from_config({0: {"library": "natural_rubber", "behaviour": "plasticity"}})


def test_a_law_put_off_by_false():
    """``false`` in place of a law of a material leaves it out: its own, or that which an entry
    of the library brings (a rubber then homogenized as a linear solid, its units unasked)."""
    steel = {"young": 210e9, "poisson": 0.3}
    laws = ("plasticity", "crystal_plasticity", "porous_plasticity", "viscoelasticity",
            "hyperelasticity", "damage", "ferromagnet", "coupling")  # fmt: skip
    assert Material.from_config({**steel, **dict.fromkeys(laws, False)}) == Material(**steel)
    rubber = {"library": "natural_rubber", "behaviour": "hyperelasticity"}
    assert materials_from_config({0: rubber})[0].hyperelasticity is not None
    linear = {"library": "natural_rubber", "hyperelasticity": False}
    assert materials_from_config({0: linear, 1: "epoxy"})[0].hyperelasticity is None
    with pytest.raises(ValueError, match="young"):  # (a number is no law)
        Material.from_config({**steel, "young": False})


def test_the_tows_of_fibres_of_the_library():
    """The unidirectional composite of a fibre and a matrix of the library (the tows of
    woven textiles): its axial modulus by the rule of mixtures (Hill's universal relations
    with a transversely isotropic fibre add a term of 10^-3), its transverse modulus above
    the series of its phases and below the measure of the lamina of Soden et al.
    (AS4/3501-6 at 60 %: E2 11 GPa)."""
    tow = materials_from_config({"units": "GPa", 0: {"unidirectional": {
        "fibre": "carbon_as4", "matrix": "epoxy_3501_6", "fibre_fraction": 0.6}}})[0]  # fmt: skip
    s = np.linalg.inv(tow.matrix("elastic"))
    e1, e2 = 1 / s[2, 2], 1 / s[0, 0]
    assert e1 == pytest.approx(0.6 * 225 + 0.4 * 4.2, rel=2e-3)
    assert 1 / (0.6 / 15 + 0.4 / 4.2) < e2 < 11.0


def test_homogenized_with_the_library():
    """A Boolean model of glass spheres in epoxy, homogenized with the materials of the
    library: the moduli and the conductivity between the bounds of Hashin and Shtrikman,
    the effective density the mean of the phases'."""
    from morphogen.analysis.basic import phase_fractions
    from morphogen.homogenization import bounds

    model = mg.models.BooleanSpheres(radius=1.0, volume_fraction=0.3)
    image = model.generate(mg.Domain.cube(6.0, periodic=True), seed=2).voxelize(shape=20)
    materials = {0: lib.material("epoxy", "GPa"), 1: lib.material("e_glass", "GPa")}
    out = homogenize(image, materials, properties=["bulk_modulus", "shear_modulus",
                                                   "conductivity"])  # fmt: skip
    fractions = phase_fractions(image)
    limits = bounds(fractions, materials)
    for prop in ("bulk_modulus", "shear_modulus", "conductivity"):
        value = out[f"{prop}.periodic"].value
        assert limits[prop]["hs_lower"] <= value <= limits[prop]["hs_upper"], prop


def test_a_run_records_its_materials_of_the_library(tmp_path):
    """A configuration whose phases name materials of the library: its materials, the
    defaults of the sound of panels from their units, and the record of the materials of
    the library in the manifest of the run (their names, units and values)."""
    from morphogen import pipeline

    cfg = {
        "model": {"type": "boolean_spheres", "radius": 1.0, "volume_fraction": 0.2},
        "domain": {"size": 4.0, "periodic": True},
        "seed": 1,
        "voxels": {"shape": 12},
        "homogenization": {"method": "fft", "properties": ["bulk_modulus"],
                           "materials": {"units": "GPa", 0: "pmma", 1: "soda_lime_glass"}},
        "outputs": {"directory": str(tmp_path / "out"), "name": "glass"},
    }  # fmt: skip
    run = load_config(cfg)
    assert run.homogenization.materials[1] == lib.material("soda_lime_glass", "GPa")
    assert run.homogenization.library["1"]["name"] == "soda_lime_glass"
    assert run.homogenization.library["0"]["units"] == "GPa"
    out = pipeline.run(run)
    manifest = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert manifest["library"]["0"]["material"]["young"] == 3.0
    bad = {**cfg, "homogenization": {**cfg["homogenization"], "materials": {
        0: "pmma", 1: {"young": 70.0, "poisson": 0.2}}}}  # fmt: skip
    with pytest.raises(ConfigError, match="give their units"):
        load_config(bad)
    # the tows of fibres and matrices of the library are recorded too
    tow = {"fibre": "carbon_as4", "matrix": {"library": "epoxy_3501_6"}, "fibre_fraction": 0.6}
    record = lib.materials_record({"units": "GPa", 0: {"unidirectional": tow}, 1: "void"})
    assert record["0"]["name"] == {"fibre": "carbon_as4", "matrix": "epoxy_3501_6"}
    assert "hexagonal" in record["0"]["material"] and list(record) == ["0"]
    # the sound of panels takes the units of the materials of the library
    from morphogen.config._plates import _sound

    materials = materials_from_config({"units": "MPa", 0: "aluminium_6061_t6"})
    sound = _sound(None, ["plate_sound"], materials, "MPa")
    assert sound["stress_unit"] == 1e6 and sound["density_unit"] == 1.0


# -- the users' libraries --------------------------------------------------------------------


def _user_file(path, entries: dict, sources=None):
    path.write_text(yaml.safe_dump({"materials": entries, "sources": sources or {
        "mine": "My measures, 2026."}}, allow_unicode=True), encoding="utf-8")  # fmt: skip
    return path


def test_users_libraries(tmp_path, monkeypatch):
    """The files of materials of a user: their entries added to the library, those of the
    same names replacing morphoGen's; by Library.load, extended, the libraries of a
    configuration and the environment variable MORPHOGEN_LIBRARY; a plasticity of a user's
    entry converted to the units; the errors of the files."""
    resin = {"title": "my resin", "category": "polymer", "sources": ["mine"],
             "young": "2.9 GPa", "poisson": 0.36, "density": "1.15 g/cm^3",
             "plasticity": {"yield": "60 MPa",
                            "isotropic": [{"Q": "20 MPa", "b": 50}]}}  # fmt: skip
    epoxy = {"title": "my epoxy", "category": "polymer", "sources": ["mine"],
             "young": "3.1 GPa", "poisson": 0.36}  # fmt: skip
    path = _user_file(tmp_path / "mine.yaml", {"my_resin": resin, "epoxy": epoxy})
    own = Library.load(path)
    assert own.names() == ["epoxy", "my_resin"] and len(own) == 2
    extended = LIBRARY.extended(path)
    assert extended["epoxy"].title == "my epoxy" and extended["e_glass"] is LIBRARY["e_glass"]
    assert LIBRARY["epoxy"].title != "my epoxy"
    m = extended.material("my_resin", "MPa", behaviour="plasticity")
    assert m.plasticity.yield_stress == 60.0 and m.plasticity.isotropic == ((20.0, 50.0),)
    assert m.density == 1150.0 and m.young == 2900.0
    # the libraries of a configuration, and the environment variable
    spec = {"units": "GPa", "libraries": [str(path)], 0: "my_resin", 1: "e_glass"}
    assert materials_from_config(spec)[0].young == 2.9
    monkeypatch.setenv(lib.ENVIRONMENT, str(tmp_path))
    assert lib.default_library()["epoxy"].title == "my epoxy"
    assert lib.material("my_resin", "GPa").young == 2.9
    monkeypatch.delenv(lib.ENVIRONMENT)
    assert "my_resin" not in lib.default_library()
    # a name that looks like a number, in the file and where a material is asked for
    path.write_text(path.read_text(encoding="utf-8").replace("my_resin", "7162e57"))
    for asked in ("7162e57", "{library: 7162e57}", "{library: 7162e57, poisson: 0.36}"):
        found = read_yaml(f"{{units: GPa, libraries: [{path}], 0: {asked}, 1: e_glass}}")
        assert materials_from_config(found)[0] == Library.load(path).material("7162e57", "GPa")
    # the errors of the files
    bad = dict(resin, colour="red", densty=1.0)
    with pytest.raises(ValueError, match=r"unknown keys colour, densty \(density\?\)"):
        Library.load(_user_file(tmp_path / "bad.yaml", {"bad": bad}))
    with pytest.raises(ValueError, match="cites nowhere"):
        Library.load(_user_file(tmp_path / "bad.yaml", {"x": {**epoxy, "sources": ["nowhere"]}}))
    with pytest.raises(ValueError, match="lower case"):
        Library.load(_user_file(tmp_path / "bad.yaml", {"My Resin": resin}))
    with pytest.raises(ValueError, match="young: positive"):
        Library.load(_user_file(tmp_path / "bad.yaml", {"x": {**epoxy, "young": -1.0}}))
    with pytest.raises(ValueError, match="principal values for an anisotropic"):
        Library.load(_user_file(tmp_path / "bad.yaml", {"x": {**epoxy, "conductivity":
                                                              [1.0, 2.0, 3.0]}}))  # fmt: skip
    with pytest.raises(ValueError, match="the elastic constants"):
        Library.load(_user_file(tmp_path / "bad.yaml", {"x": {**epoxy, "cubic": [1, 2, 3]}}))
    with pytest.raises(ValueError, match="no file"):
        Library.load(tmp_path / "none.yaml")
    with pytest.raises(ValueError, match="viscosity is not given"):
        Library.load(_user_file(tmp_path / "bad.yaml", {"x": {**epoxy, "plasticity": {
            "yield": 1.0, "norton": {"K": 2.0, "n": 3.0}}}}))  # fmt: skip


# -- the command line and the interface ------------------------------------------------------


def test_command_line(tmp_path, capsys):
    """morphogen materials: the table of the library, the values and sources of materials,
    a block of materials for a configuration, JSON, an Ashby chart; the phases of
    morphogen homogenize named by their materials of the library, with --units."""
    assert cli.main(["materials", "--category", "fibre", "--units", "GPa"]) == 0
    out = capsys.readouterr().out
    assert "carbon_t300" in out and "young (GPa)" in out and "230" in out
    assert cli.main(["materials", "alumina", "--units", "GPa"]) == 0
    out = capsys.readouterr().out
    assert "Munro" in out and "fracture_energy" in out and "416" in out
    assert cli.main(["materials", "epoxy", "e_glass", "--config", "--units", "GPa",
                     "--phases", "1", "2"]) == 0  # fmt: skip
    block = yaml.safe_load(capsys.readouterr().out)["materials"]
    assert block["units"] == "GPa" and block[2]["young"] == 74.0
    assert materials_from_config(block)[1] == lib.material("epoxy", "GPa")
    assert cli.main(["materials", "pmma", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["material"]["young"] == 3e9
    assert cli.main(["materials", "--chart", str(tmp_path / "chart.png")]) == 0
    assert (tmp_path / "chart.png").stat().st_size > 1000
    capsys.readouterr()
    assert cli.main(["materials", "unobtainium"]) == 2
    assert "unknown material" in capsys.readouterr().err
    # --material PHASE=NAME
    assert parse_material("0=epoxy") == ("0", "epoxy")
    assert parse_material("1=epoxy,young:3.2") == ("1", {"library": "epoxy", "young": 3.2})
    assert parse_material("2=void") == ("2", "void")
    image = mg.models.BooleanSpheres(radius=1.0, volume_fraction=0.3).generate(
        mg.Domain.cube(6.0, periodic=True), seed=1).voxelize(shape=12)  # fmt: skip
    mg.io.save_image(image, tmp_path / "spheres.vti")
    args = ["homogenize", str(tmp_path / "spheres.vti"), "--material", "0=epoxy", "1=e_glass",
            "--property", "bulk_modulus", "--json"]  # fmt: skip
    assert cli.main([*args, "--units", "GPa"]) == 0
    out = capsys.readouterr().out
    results = json.loads(out[out.index("{") :])["results"]
    value = next(r["value"] for r in results if r["property"] == "bulk_modulus")
    assert 3.72 < value < 41.1  # between the bulk moduli of the epoxy and of the glass, GPa
    assert cli.main([*args[:4], "1=young:70,poisson:0.2", *args[5:]]) == 2
    assert "give their units" in capsys.readouterr().err


def test_interface(tmp_path):
    """The tab Materials of the interface (the library, a material of it) and the editors
    of the materials of the phases, which give a phase a material of the library by its
    name (its moduli in GPa); the linear tensors of a morphology whose phases take theirs,
    their expansions and conductivities from the library."""
    from morphogen.gui import tools
    from morphogen.gui.api import _materials
    from test_gui_tools import _run, _workspace

    catalog = tools.catalog()
    offered = {m["name"]: m for m in catalog["library"]}
    assert "epoxy" in offered and "copper_crystal" not in offered and "air" not in offered
    assert offered["e_glass"]["young"] == 74.0
    spec = _materials({"materials": {"0": {"library": "epoxy"}, "1": "void"}})
    assert spec[0]["young"] == 3.35 and spec[0]["density"] == 1200.0 and spec[1] == "void"
    with pytest.raises(ValueError, match="isotropic materials"):
        _materials({"materials": {"0": {"library": "copper_crystal"}}})
    # a field whose moduli are in MPa (explicit dynamics): the library's in MPa
    from morphogen.gui.tools import Field
    from morphogen.gui.tools.dynamics import _materials as explicit

    field = Field("materials", "materials", unit="MPa")
    spec = field.parse({"0": "void", "1": {"library": "aluminium_6061_t6"}}, None)
    assert spec[1]["young"] == pytest.approx(68900.0) and spec[1]["density"] == 2700.0
    explicit_spec = explicit({"materials": spec, "density": 7850.0}, {})
    assert explicit_spec[1]["young"] == pytest.approx(68900.0)
    assert explicit_spec[1]["density"] == pytest.approx(2.7e-9)  # its own, in Mg/mm^3
    session, key = _workspace(tmp_path)
    result = _run(session, "material_library", {"category": "metal", "units": "MPa"})
    assert result["values"]["materials"] == len(LIBRARY.names("metal"))
    assert result["figures"] and result["tables"][0]["count"] == result["values"]["materials"]
    result = _run(session, "library_material", {"material": "carbon_t300", "units": "GPa"})
    assert {t["title"].split(" ")[1] for t in result["tables"]} >= {"values", "sources"}
    assert "hexagonal" in result["text"] and any(f["name"] == "material.yaml"
                                                 for f in result["files"])  # fmt: skip
    tensors = ["stiffness", "thermal_expansion", "conductivity_tensor"]
    phases = {"0": {"library": "epoxy"}, "1": {"library": "e_glass"}}
    params = {"source": key, "tensors": tensors, "method": "fft", "voxels": 12}
    result = _run(session, "tensors", {**params, "materials": phases})
    names = {t["title"] for t in result["tables"]}
    assert any("expansion" in n for n in names) and any("conductivity" in n for n in names)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js runs the functions of the page")
def test_editors_of_the_page():
    """The editors of the materials of the phases of the page (their functions, run by
    Node): the materials of the library offered by category, and the material of a phase,
    a void, a material of the library by its name, or Young's modulus and Poisson's
    ratio."""
    from morphogen.gui import tools
    from test_viz_gui import _page_functions

    script = _page_functions("esc", "libraryOptions", "materialOf")
    script += """
const {library} = JSON.parse(require("fs").readFileSync(0, "utf8"));
var CATALOG = {library};
const row = (lib, voids, e, nu) => ({querySelector: (s) => ({"[data-lib]": {value: lib},
  "[data-void]": {checked: voids}, "[data-e]": {value: e}, "[data-nu]": {value: nu}})[s]});
process.stdout.write(JSON.stringify({
  options: libraryOptions(),
  materials: [materialOf(row("epoxy", false, "3.35", "0.35")),
              materialOf(row("", false, "70", "0.2")), materialOf(row("epoxy", true, "1", "0.3"))],
}));
"""
    run = subprocess.run([shutil.which("node"), "-e", script],
                         input=json.dumps({"library": tools.catalog()["library"]}),
                         capture_output=True, text=True, encoding="utf-8")  # fmt: skip
    assert run.returncode == 0, run.stderr
    out = json.loads(run.stdout)
    assert out["materials"] == [{"library": "epoxy"}, {"young": 70, "poisson": 0.2}, "void"]
    assert '<optgroup label="polymer">' in out["options"]
    assert '<option value="epoxy">epoxy (LY556/HT907/DY063)</option>' in out["options"]
    assert out["options"].startswith('<option value="">own values</option>')


def test_the_page_of_the_library(tmp_path, monkeypatch):
    """The page of the library (docs/library.md) names every material of the library in its
    table, by category, and its Python snippets run as they are written."""
    page = Path(__file__).resolve().parents[1] / "docs" / "library.md"
    if not page.is_file():
        pytest.skip("the documentation is not here")
    text = page.read_text(encoding="utf-8")
    table = text[text.index("## What it holds") : text.index("The metals are")]
    rows = [line for line in table.splitlines() if line.startswith("| ") and "`" in line]
    assert len(rows) == len(LIBRARY.categories)
    for row in rows:
        category, count, names = (cell.strip() for cell in row.strip("|").split("|"))
        assert int(count) == len(LIBRARY.names(category))
        assert [n.strip(" `") for n in names.split(",")] == LIBRARY.names(category)
    monkeypatch.chdir(tmp_path)
    ns: dict = {"__name__": "library_page"}
    for block in re.findall(r"^```python\n(.*?)^```$", text, flags=re.M | re.S):
        exec(compile(block, str(page), "exec"), ns)
    assert 5.5 < ns["out"]["bulk_modulus.periodic"].value < 8.0
    assert 0.3 < ns["out"]["conductivity.periodic"].value < 0.45


def test_explicit_dynamics_and_woven_tows_from_the_library():
    """The materials of the library in an explicit dynamic simulation, in its consistent
    system (Mg mm s by default: MPa and Mg/mm^3; kg mm ms: GPa and kg/mm^3), with values
    of their own in it; the tows of a woven textile from a fibre and a matrix of the
    library."""
    from morphogen.dynamics.model import ExplicitMaterial, explicit_materials

    aluminium = ExplicitMaterial.from_config("aluminium_6061_t6")
    assert aluminium.young == pytest.approx(68900.0) and aluminium.density == pytest.approx(2.7e-9)
    steel = {"library": "steel_s235", "plasticity": {"yield": 235.0}}
    spec = explicit_materials({"0": "void", "1": steel})
    assert spec[0] is None and spec[1].young == pytest.approx(210e3)
    assert spec[1].plasticity.yield_stress == 235.0
    fast = explicit_materials({1: "steel_s235"}, units="kg mm ms")[1]
    assert fast.young == pytest.approx(210.0) and fast.density == pytest.approx(7.85e-6)
    model = mg.model_from_config(yaml.safe_load(read_templates()["woven_textile"])["model"])
    tow = model.tow_material("carbon_as4", "epoxy_3501_6", units="GPa")
    s = np.linalg.inv(tow.matrix("elastic"))
    assert 1 / s[2, 2] == pytest.approx(0.7 * 225 + 0.3 * 4.2, rel=2e-3)
