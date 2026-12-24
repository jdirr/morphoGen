"""The conduction of heat in parts and their thermal stresses (morphogen.structures.thermal,
the temperature of morphogen.structures.problem): the effective conductivity, thermal
expansion and heat capacity of a periodic cell; steady conduction exact for a temperature
linear along a bar (held, or exchanged with a fluid in series); transient conduction whose
discrete balance closes at every step; the conditions of configurations; the thermal
strains of a part (a free part under a linear temperature without stress, a held bar at
-EαΔT); the fields for ParaView and the inputs of Abaqus and CalculiX; the configurations
that conduct heat."""

import json
import math
import re

import numpy as np
import pytest

gmsh = pytest.importorskip("gmsh")

from morphogen.homogenization.materials import Material  # noqa: E402
from morphogen.io.cad import mesh_cad, shape_step  # noqa: E402
from morphogen.structures import (  # noqa: E402
    EffectiveMaterial,
    StructuralProblem,
    ThermalCondition,
    ThermalProblem,
    analyze,
    conduct,
    convection,
    effective_material,
    fixed,
    heat_flux,
    heat_source,
    temperature,
)
from morphogen.structures.exports import write_abaqus, write_code_aster  # noqa: E402
from morphogen.structures.problem import mass_matrix, nodal_field  # noqa: E402
from morphogen.structures.run import load_structure_config, run_structure  # noqa: E402
from morphogen.structures.thermal import schedule, value_at  # noqa: E402

STEEL = {"young": 200e3, "poisson": 0.3, "expansion": 1.2e-5, "conductivity": 35.0,
         "capacity": 7200.0 * 440.5}  # fmt: skip


@pytest.fixture(scope="module")
def bar(tmp_path_factory):
    """A bar 0.1 x 0.01 x 0.01 (metres) of 10-node tetrahedra."""
    folder = tmp_path_factory.mktemp("bar")
    step = shape_step(folder / "bar.step", {"box": {"size": [0.1, 0.01, 0.01]}}, unit="meter")
    return mesh_cad(step, size=0.005, order=2)


@pytest.fixture(scope="module")
def block(tmp_path_factory):
    """A block 2 x 1 x 1.5 (metres) of 10-node tetrahedra."""
    folder = tmp_path_factory.mktemp("block")
    step = shape_step(folder / "block.step", {"box": {"size": [2.0, 1.0, 1.5]}}, unit="meter")
    return mesh_cad(step, size=0.4, order=2)


def steel(**changes):
    values = {**STEEL, **changes}
    return EffectiveMaterial.isotropic(values.pop("young"), values.pop("poisson"), **values)


def test_the_thermal_properties_of_a_cell():
    units = {"stress": "MPa", "length": "mm", "density": "t/mm^3",
             "specific_heat": "mJ/(Mg K)"}  # fmt: skip
    gyroid = effective_material({"type": "tpms", "surface": "gyroid", "variant": "sheet",
                                 "cell_size": 5.0}, "stainless_316l", units=units,
                                volume_fraction=0.3, voxels=16, thermal=True)  # fmt: skip
    phi = gyroid.relative_density
    # a cell of one solid and a void expands as its solid does, without stress
    alpha = Material.from_config("stainless_316l").expansion
    assert np.allclose(gyroid.expansion, alpha * np.eye(3), rtol=1e-5, atol=1e-12)
    assert np.abs(gyroid.cell.thermal).max() < 1e-4 * 200e3 * alpha
    free = gyroid.local(np.tile(gyroid.thermal_strain, (2, 1)) * [[50.0], [-30.0]],
                        [50.0, -30.0])  # fmt: skip
    assert free["peak"].max() < 1e-3
    # the conductivity of the cubic cell isotropic, below the bound of Voigt φ k
    k = gyroid.conductivity
    solid = 16.3  # W/(m K): mW/(mm K)
    assert np.allclose(k, k[0, 0] * np.eye(3), rtol=1e-4, atol=1e-9)
    assert 0.3 * phi * solid < k[0, 0] < phi * solid
    # the heat capacity, exact: the volume fraction of that of the solid (8000 kg/m³, 500
    # J/(kg K): 4 mJ/(mm³ K))
    assert gyroid.capacity == pytest.approx(phi * 4.0, rel=1e-3)
    summary = gyroid.summary()
    assert {"expansion", "conductivity", "capacity"} <= set(summary)
    # given, the capacity replaces that of the library; a mapping of the phases
    given = effective_material({"type": "tpms", "surface": "gyroid", "variant": "sheet",
                                "cell_size": 5.0}, "stainless_316l", units=units,
                               volume_fraction=0.3, voxels=12, thermal=True, capacity=5.0,
                               fields=False)  # fmt: skip
    assert given.capacity == pytest.approx(given.relative_density * 5.0)
    for phase, wrong in ((0, "the heat capacity of the phases [1]"),
                         (1.5, "capacity: phases are integers, got 1.5")):  # fmt: skip
        with pytest.raises(ValueError, match=re.escape(wrong)):
            effective_material({"type": "tpms", "surface": "gyroid", "cell_size": 5.0},
                               materials={0: "void", 1: "stainless_316l"}, voxels=8,
                               volume_fraction=0.3, thermal=True, capacity={phase: 1.0},
                               fields=False)  # fmt: skip
    # the phases as a file or a program writes them
    given = effective_material({"type": "tpms", "surface": "gyroid", "cell_size": 5.0},
                               materials={"0.0": "void", "0x1": "stainless_316l"}, voxels=8,
                               volume_fraction=0.3, thermal=True, capacity={"1.0": 5.0},
                               fields=False)  # fmt: skip
    assert given.capacity == pytest.approx(given.relative_density * 5.0)


def test_given_thermal_properties_and_their_axes():
    m = steel()
    assert np.allclose(m.thermal_strain, [1.2e-5] * 3 + [0.0] * 3)
    assert np.allclose(m.part_conductivity, 35.0 * np.eye(3)) and m.capacity == STEEL["capacity"]
    # principal values along the axes of the cell, turned in the part (cell = g @ part)
    c = m.stiffness
    turned = EffectiveMaterial(c, expansion=[1e-5, 2e-5, 3e-5], conductivity=[1.0, 2.0, 3.0],
                               rotation={"axis": [0, 0, 1], "angle": 90})  # fmt: skip
    assert np.allclose(np.diag(turned.part_expansion), [2e-5, 1e-5, 3e-5])
    assert np.allclose(np.diag(turned.part_conductivity), [2.0, 1.0, 3.0])
    tilted = turned.turned({"axis": [0, 0, 1], "angle": 45})
    assert tilted.thermal_strain[5] == pytest.approx(-1e-5, rel=1e-9)  # 2 α12, engineering
    for bad in (
        {"expansion": [[1, 2, 0], [0, 1, 0], [0, 0, 1]]},
        {"conductivity": -1.0},
        {"conductivity": [1.0, 1.0]},
        {"capacity": 0.0},
        {"capacity": math.nan},
    ):
        with pytest.raises(ValueError):
            EffectiveMaterial(c, **bad)
    # a material of morphoGen gives its expansion and conductivity, a capacity given
    material = Material(young=200e3, poisson=0.3, conductivity=20.0, expansion=1e-5)
    effective = EffectiveMaterial.from_material(material, capacity=3.5)
    assert np.allclose(effective.part_expansion, 1e-5 * np.eye(3))
    assert np.allclose(effective.part_conductivity, 20.0 * np.eye(3)) and effective.capacity == 3.5
    plain = EffectiveMaterial.from_material(Material(young=1.0, poisson=0.2))
    assert plain.expansion is None and plain.conductivity is None
    assert np.allclose(plain.thermal_strain, 0.0)


def test_steady_conduction_in_a_bar(bar):
    m = steel()
    result = conduct(bar, m, [temperature({"plane": {"x": "min"}}, 100.0, name="hot"),
                              temperature({"plane": {"x": "max"}}, 0.0, name="cold")])  # fmt: skip
    x = bar.mesh.nodes[:, 0]
    # linear along the bar: exact
    assert np.abs(result.final - 100.0 * (1.0 - x / 0.1)).max() < 1e-9
    flow = 35.0 * 1e-4 * 100.0 / 0.1  # k A ΔT / L
    assert result.flows["hot"][0] == pytest.approx(flow, rel=1e-9)
    assert result.flows["cold"][0] == pytest.approx(-flow, rel=1e-9)
    assert abs(result.balance()[0]) < 1e-9 * flow and result.stored[0] == 0.0
    assert result.at([[0.05, 0.005, 0.005], [0.08, 0.002, 0.007]], time=0.0) == \
        pytest.approx([50.0, 20.0], abs=1e-9)  # fmt: skip
    fields = result.gradients()
    assert np.allclose(fields["gradient"], [-1000.0, 0.0, 0.0], atol=1e-6)
    assert np.allclose(fields["flux"], [35e3, 0.0, 0.0], atol=1e-4)
    # an exchange in series with the conduction: q = ΔT / (L/k + 1/h)
    exchanged = conduct(bar, m, [temperature({"plane": {"x": "min"}}, 100.0, name="hot"),
                                 convection({"plane": {"x": "max"}}, 750.0, 10.0,
                                            name="air")])  # fmt: skip
    q = 90.0 / (0.1 / 35.0 + 1.0 / 750.0)
    assert exchanged.flows["air"][0] == pytest.approx(-q * 1e-4, rel=1e-9)
    assert exchanged.at([[0.1, 0.005, 0.005]], time=0.0)[0] == pytest.approx(10.0 + q / 750.0)
    # a flux in and an exchange out; a source; a total power spread over the faces
    heated = conduct(
        bar,
        m,
        [
            heat_flux({"plane": {"x": "min"}}, 2e4, name="in"),
            heat_source(1e5, name="volume"),
            heat_flux({"plane": {"y": "max"}}, 0.5, total=True, name="lamp"),
            convection({"plane": {"x": "max"}}, 500.0, 0.0, name="air"),
        ],
    )
    flows = {k: v[0] for k, v in heated.flows.items()}
    assert flows["in"] == pytest.approx(2.0) and flows["lamp"] == pytest.approx(0.5)
    assert flows["volume"] == pytest.approx(1e5 * 1e-5)
    assert flows["air"] == pytest.approx(-3.5, rel=1e-9)
    assert abs(heated.balance()[0]) < 1e-9
    # nothing holds the temperature: no steady state
    with pytest.raises(ValueError, match="fix no temperature"):
        conduct(bar, m, [heat_flux({"plane": {"x": "min"}}, 1.0)])
    with pytest.raises(ValueError, match="conductivity"):
        conduct(bar, EffectiveMaterial.isotropic(1.0, 0.3),
                [temperature({"plane": {"x": "min"}}, 1.0)])  # fmt: skip


def test_transient_conduction_and_its_balance(bar):
    m = steel()
    conditions = [temperature({"plane": {"x": "min"}}, [[0.0, 20.0], [10.0, 120.0]],
                              name="ramp"),
                  convection({"plane": {"x": "max"}}, 200.0, lambda t: 20.0 + t, name="air"),
                  heat_source(5e4, name="volume")]  # fmt: skip
    for theta in (0.5, 1.0):
        result = conduct(bar, m, conditions, duration=40.0, steps=40, theta=theta,
                         initial=20.0, save=10)  # fmt: skip
        assert result.times.tolist() == [0.0, 10.0, 20.0, 30.0, 40.0]
        assert np.isnan(result.flows["ramp"][0])
        # the heat entering over each step, as the θ-method weighs it, is the heat stored
        stored = result.stored[1:]
        assert np.abs(result.balance()[1:]).max() < 1e-9 * np.abs(stored).max()
        assert np.all(stored > 0)  # the bar warms
        assert result.temperature[0] == pytest.approx(np.full(bar.mesh.n_nodes, 20.0))
        held = np.isclose(bar.mesh.nodes[:, 0], 0.0)
        assert result.temperature[2][held] == pytest.approx(120.0)
        assert result.temperature_at(5.0) == pytest.approx(
            0.5 * (result.temperature[0] + result.temperature[1])
        )
    # a long transient reaches the steady state
    fixed_ends = [temperature({"plane": {"x": "min"}}, 100.0),
                  temperature({"plane": {"x": "max"}}, 0.0)]  # fmt: skip
    late = conduct(bar, m, fixed_ends, duration=4000.0, steps=40, initial=0.0, save=40)
    steady = conduct(bar, m, fixed_ends)
    assert np.abs(late.final - steady.final).max() < 1e-6
    # the capacity matrix holds the heat capacity of the part
    c = ThermalProblem(bar, m, fixed_ends).capacity()
    assert c.sum() == pytest.approx(STEEL["capacity"] * 1e-5, rel=1e-12)
    assert np.allclose((c - c.T).data, 0.0)
    assert mass_matrix(bar.mesh, 2.0).sum() == pytest.approx(2e-5, rel=1e-12)
    with pytest.raises(ValueError, match="theta"):
        conduct(bar, m, fixed_ends, duration=1.0, steps=2, theta=0.2)
    with pytest.raises(ValueError, match="capacity"):
        conduct(bar, steel(capacity=None), fixed_ends, duration=1.0, steps=2)


def test_thermal_conditions_of_configurations():
    spec = {"type": "convection", "plane": {"z": "max"}, "value": [[0, 10], [5, 20]],
            "ambient": 25.0, "name": "air"}  # fmt: skip
    c = ThermalCondition.from_config(spec)
    assert c.at(2.5) == pytest.approx(15.0) and c.at(-1.0) == 10.0 and c.at(9.0) == 20.0
    assert c.ambient_at(3.0) == 25.0 and not c.steady
    again = ThermalCondition.from_config(json.loads(json.dumps(c.to_dict())))
    assert again == c
    source = ThermalCondition.from_config({"type": "source", "value": 3.0, "names": ["core"]})
    assert source.where.names == ("core",) and source.steady and source.label == "source_1"
    assert value_at(schedule(lambda t: 2 * t), 3.0) == 6.0
    assert ThermalCondition("flux", math.sin, temperature({"plane": {"x": 0}}, 0).where) \
        .to_dict()["value"] == "sin"  # fmt: skip
    for bad, match in (({"type": "radiation", "plane": {"x": 0}, "value": 1}, "one of"),
                       ({"type": "flux", "value": 1.0}, "acts on"),
                       ({"type": "flux", "point": [0, 0, 0], "value": 1.0}, "on faces"),
                       ({"type": "source", "plane": {"x": 0}, "value": 1.0}, "solids"),
                       ({"type": "temperature", "plane": {"x": 0}}, "a value"),
                       ({"type": "temperature", "plane": {"x": 0}, "value": [[1, 0], [0, 1]]},
                        "increasing"),
                       ({"type": "convection", "plane": {"x": 0}, "value": -1.0},
                        "non-negative"),
                       ({"type": "flux", "plane": {"x": 0}, "value": 1, "colour": 2},
                        "unknown")):  # fmt: skip
        with pytest.raises(ValueError, match=match):
            ThermalCondition.from_config(bad)


def test_the_thermal_strains_of_a_part(block):
    m = EffectiveMaterial.isotropic(200e3, 0.3, expansion=1e-5)
    supports = [fixed({"point": [0, 0, 0]}, "xyz", name="o"),
                fixed({"point": [2, 0, 0]}, "yz", name="a"),
                fixed({"point": [0, 1, 0]}, "z", name="b")]  # fmt: skip
    # a free part under a temperature linear in the positions: no stress, no reaction
    free = analyze(
        block,
        m,
        supports,
        local=False,
        reference=20.0,
        temperature=lambda x: 20.0 + 30.0 * x[:, 0] - 12.0 * x[:, 1] + 7.0 * x[:, 2],
    )
    scale = 200e3 * 1e-5 * 60.0
    assert np.abs(free.stress).max() < 1e-8 * scale
    assert np.abs(free.nodal_stresses()).max() < 1e-8 * scale
    assert all(np.abs(r).max() < 1e-8 * scale for r in free.reactions.values())
    assert free.compliance == 0.0 and free.strain_energy < 1e-12
    assert free.info["temperature"] == {"reference": 20.0, "min": pytest.approx(8.0),
                                        "max": pytest.approx(90.5)}  # fmt: skip
    # a quadratic one strains it
    curved = analyze(block, m, supports, local=False, temperature=lambda x: 30.0 * x[:, 0] ** 2)
    assert np.abs(curved.stress).max() > 0.05 * 200e3 * 1e-5 * 120.0
    # held along x at both ends, free across: σxx = -E α ΔT everywhere
    held = analyze(block, m, [fixed({"plane": {"x": "min"}}, "x", name="left"),
                              fixed({"plane": {"x": "max"}}, "x", name="right"),
                              fixed({"point": [0, 0, 0]}, "yz", name="o"),
                              fixed({"point": [0, 1, 0]}, "z", name="b")],
                   temperature=70.0, reference=20.0, local=False)  # fmt: skip
    assert np.allclose(held.stress[:, 0], -100.0, rtol=1e-7)
    assert np.abs(held.stress[:, 1:]).max() < 1e-6
    assert np.allclose(held.nodal_stresses()[:, 0], -100.0, rtol=1e-7)
    assert held.reactions["left"] == pytest.approx([150.0, 0.0, 0.0], abs=1e-6)
    assert held.strain_energy == pytest.approx(0.5 * 100.0**2 / 200e3 * 3.0, rel=1e-9)
    # the temperature of a conduction, or one per node
    nodes = block.mesh.nodes
    heat = conduct(block, EffectiveMaterial.isotropic(200e3, 0.3, expansion=1e-5,
                                                      conductivity=10.0),
                   [temperature({"plane": {"x": "min"}}, 10.0),
                    temperature({"plane": {"x": "max"}}, 70.0)])  # fmt: skip
    from_heat = StructuralProblem(block, m, supports, temperature=heat)
    assert from_heat.temperature == pytest.approx(10.0 + 30.0 * nodes[:, 0])
    assert nodal_field(block, np.arange(len(nodes))).shape == (len(nodes),)
    with pytest.raises(ValueError, match="each of"):
        StructuralProblem(block, m, supports, temperature=np.zeros(3))
    with pytest.raises(ValueError, match="expansion"):
        StructuralProblem(block, EffectiveMaterial.isotropic(1.0, 0.3), supports, temperature=1.0)
    with pytest.raises(ValueError, match="full"):
        StructuralProblem(block, m, supports, temperature=1.0, integration="bbar")


def test_thermal_fields_and_the_inputs_of_other_codes(block, tmp_path):
    m = EffectiveMaterial.isotropic(200e3, 0.3, expansion=1e-5, conductivity=10.0,
                                    capacity=4.0)  # fmt: skip
    ends = [temperature({"plane": {"x": "min"}}, 20.0), convection({"plane": {"x": "max"}},
                                                                    5.0, 120.0)]  # fmt: skip
    heat = conduct(block, m, ends, duration=10.0, steps=4, initial=20.0, save=2)
    collection = heat.write_series(tmp_path / "series", "heat")
    text = collection.read_text()
    assert text.count("<DataSet") == 3 and 'timestep="10"' in text
    assert (tmp_path / "series" / "heat_0002.vtu").is_file()
    vtu = heat.write_vtu(tmp_path / "heat.vtu")
    assert b"temperature" in vtu.read_bytes() and b"heat_flux" in vtu.read_bytes()
    summary = heat.summary()
    assert summary["max_temperature"] >= summary["min_temperature"] >= 20.0 - 1e-9
    result = analyze(block, m, [fixed({"plane": {"x": "min"}})], temperature=heat,
                     reference=20.0, local=False)  # fmt: skip
    assert b"temperature" in result.write_vtu(tmp_path / "part.vtu").read_bytes()
    inp = write_abaqus(tmp_path / "part.inp", result).read_text()
    assert "*EXPANSION, ZERO=20\n1e-05\n" in inp
    assert "*INITIAL CONDITIONS, TYPE=TEMPERATURE\nALL_NODES, 20\n" in inp
    lines = inp.split("*TEMPERATURE\n")[1].split("*")[0].strip().splitlines()
    assert len(lines) == block.mesh.n_nodes
    node, value = lines[7].split(", ")
    assert float(value) == pytest.approx(heat.final[int(node) - 1], rel=1e-12)
    # an anisotropic expansion, in the axes of the part
    turned = EffectiveMaterial(m.stiffness, expansion=[1e-5, 2e-5, 3e-5],
                               rotation={"axis": [0, 0, 1], "angle": 30})  # fmt: skip
    aniso = StructuralProblem(block, turned, [fixed({"plane": {"x": "min"}})], temperature=30.0)
    assert "*EXPANSION, TYPE=ANISO, ZERO=0" in write_abaqus(tmp_path / "a.inp", aniso).read_text()
    with pytest.raises(ValueError, match="temperature"):
        write_code_aster(tmp_path / "aster", aniso)


def test_a_configuration_that_conducts_heat(tmp_path):
    cfg = {
        "structure": {
            "part": {"box": {"size": [40, 10, 10]}},
            "mesh": {"size": 5.0, "order": 2},
            "material": {"young": 200e3, "poisson": 0.3, "expansion": 1.2e-5,
                         "conductivity": 16.0, "capacity": 4.0},
            "thermal": {"conditions": [
                {"type": "temperature", "plane": {"x": "min"}, "value": [[0, 20], [60, 220]]},
                {"type": "convection", "plane": {"x": "max"}, "value": 0.025, "ambient": 20}],
                "transient": {"duration": 120, "steps": 24, "initial": 20, "save": 6}},
            "conditions": [{"type": "fixed", "plane": {"x": "min"}}],
            "local": False,
        },
        "outputs": {"directory": str(tmp_path / "out"), "solvers": ["calculix"]},
    }  # fmt: skip
    summary, out = run_structure(load_structure_config(cfg))
    thermal = summary["thermal"]["results"]
    assert thermal["times"] == [0.0, 30.0, 60.0, 90.0, 120.0]
    assert thermal["max_temperature"] == pytest.approx(220.0)
    flows = sum(thermal["flows"].values())
    assert flows == pytest.approx(thermal["stored"], rel=1e-9)
    assert (out / "structure_thermal" / "structure_thermal.pvd").is_file()
    assert summary["results"]["max_von_mises"] > 100.0
    assert "*TEMPERATURE" in (out / "structure_calculix.inp").read_text()
    # heat only, steady; the reference of a steady state needed when it strains the part
    del cfg["structure"]["conditions"]
    cfg["structure"]["thermal"] = {
        "conditions": [
            {"type": "temperature", "plane": {"x": "min"}, "value": 100},
            {"type": "convection", "plane": {"x": "max"}, "value": 0.025, "ambient": 20},
        ]
    }
    only, out = run_structure(load_structure_config(cfg))
    assert "results" not in only and (out / "structure_thermal.vtu").is_file()
    assert sum(only["thermal"]["results"]["flows"].values()) == pytest.approx(0.0, abs=1e-9)
    cfg["structure"]["conditions"] = [{"type": "fixed", "plane": {"x": "min"}}]
    with pytest.raises(ValueError, match="reference"):
        load_structure_config(cfg)
    cfg["structure"]["thermal"]["stresses"] = False
    assert load_structure_config(cfg).thermal["stresses"] is False
    cfg["structure"]["thermal"]["transient"] = {"duration": 10}
    with pytest.raises(ValueError, match="steps"):
        load_structure_config(cfg)
