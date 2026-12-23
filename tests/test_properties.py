"""The table of the properties of homogenize(): what each entry says against what
homogenize() takes, refuses and gives, on the smallest samples of each kind."""

import inspect
import re
from dataclasses import fields, replace

import numpy as np
import pytest

import morphogen as mg
from helpers import box_mesh
from morphogen.cli import homogenize as command
from morphogen.config import ConfigError, HomogenizationSpec, load_config
from morphogen.homogenization import Apparent, Material, Plasticity, homogenize
from morphogen.homogenization._properties import _FIXED, PERIODIC, TABLE, Run, in_turn
from morphogen.homogenization.apparent import PLATES, TENSORS
from morphogen.homogenization.core import BOUNDARY_CONDITIONS
from morphogen.homogenization.magnetics import MU0
from morphogen.homogenization.materials import PHYSICS as LINEAR
from morphogen.homogenization.plates import plate_cell
from morphogen.homogenization.xfem import LevelSetSample
from morphogen.mesh.conforming import ImplicitBody
from morphogen.mesh.tetra import TetMesh
from morphogen.mesh.triangles import TriMesh, background_triangulation
from morphogen.rve.study import TENSOR_PROPERTIES

KINDS = (mg.VoxelImage, TetMesh, TriMesh, LevelSetSample)

# ------------------------------------------------------------------------------ materials

VISCOUS = {"shear": [[0.5, 1.0], [0.3, 10.0]], "bulk": [[0.2, 2.0]]}
YIELD = Plasticity(yield_stress=0.2)


def material(young=3.0, **more):
    """A material with the coefficient of every property of a linear problem."""
    return Material(young=young, poisson=0.3, conductivity=young, electrical_conductivity=young,
                    permittivity=3.0, permeability=1.0 + young, diffusivity=0.7, density=1.2,
                    expansion=1e-3 * young, swelling=0.02, refractive_index=1.5,
                    **more)  # fmt: skip


SOLIDS = {0: material(viscoelasticity=VISCOUS), 1: material(30.0)}
POROUS = {0: Material(void=True), 1: material(30.0, plasticity=YIELD)}
STACK = {0: material(plasticity=YIELD), 1: material(30.0, plasticity=YIELD)}


def ceramic(law: str, **coefficients):
    """A transversely isotropic phase of a strong coupling, that expands."""
    hexagonal = Material.hexagonal(166e9, 77e9, 78e9, 162e9, 43e9)
    return Material(stiffness=hexagonal.stiffness, permittivity=(11.2e-9, 11.2e-9, 12.6e-9),
                    permeability=(5e-6, 5e-6, 10e-6), expansion=1e-5,
                    coupling={law: coefficients})  # fmt: skip


CERAMICS = {0: ceramic("piezoelectric", e31=-4.4, e33=18.6, e15=11.6),
            1: ceramic("piezomagnetic", q31=580.3, q33=699.7, q15=550.0)}  # fmt: skip
SEEBECK = {k: Material(electrical_conductivity=5e4, conductivity=1.0 + k,
                       coupling={"seebeck": 2e-4 * (1 - 2 * k)}) for k in (0, 1)}  # fmt: skip
MAGNETS = {0: Material(young=1e6, poisson=0.45, hyperelasticity={"model": "neo_hookean"},
                       permeability=MU0),
           1: Material(young=2e8, poisson=0.3,
                       magnetization={"susceptibility": 20.0, "saturation": 1.6e6})}  # fmt: skip
COBALT = {0: material(), 1: Material(ferromagnet={"saturation": 1.4e6, "exchange": 3.0e-11,
                                                  "anisotropy": 4.5e5})}  # fmt: skip
LOOP = {"amplitude": 6e5, "steps": 4, "direction": [0.5, 0.0, 0.8], "length_unit": 1e-9,
        "tolerance": 1e-6}  # fmt: skip

#: The options of the properties that cannot do without, and those of a smaller problem
OPTIONS = {
    "dynamic_stiffness": {"frequencies": [0.1, 5.0]},
    "complex_conductivity": {"frequencies": [0.1, 5.0]},
    "wave_attenuation": {"frequencies": [0.1, 5.0]},
    "refractive_index": {"wavelengths": [400.0, 600.0]},
    "magnetization_curve": {"applied_fields": [1e3, 1e5]},
    "magnetostriction": {"applied_fields": [[2e5, 0, 0]]},
    "field_stiffening": {"applied_fields": [[2e5, 0, 0]]},
    "hysteresis": {"micromagnetics": LOOP},
    "reversal_curves": {"micromagnetics": LOOP},
    "plate_panel": {"panel": {"size": [3.0, 2.0]}},
    "plate_collapse": {"collapse": {"resultants": ["N11", "M11"]}},
    "plate_buckling": {"buckling": {"points": 2}},
}  # fmt: skip

# -------------------------------------------------------------------------------- samples


def image():
    """Rods of the phase 1 along x, in a cell of the phase 0."""
    labels = np.zeros((4, 4, 4), np.uint8)
    labels[:, :2, :2] = 1
    return mg.VoxelImage(labels, 0.25, periodic=True)


def plane(inside):
    """The triangles of a cell of the plane, of the phase 0 ``inside``."""
    nodes, triangles, _, _ = background_triangulation((4, 4), (0.0, 0.0), (1.0, 1.0))
    phase = np.where(inside(nodes[triangles].mean(axis=1)), 0, 1)
    return TriMesh(nodes, triangles, phase, (0.0, 0.0), (1.0, 1.0), periodic=True).quadratic()


def inclusion():
    """The tetrahedra of a cube of the phase 0 in a cell of the phase 1."""
    return box_mesh((3, 3, 3), upper=(1.0, 1.0, 1.0),
                    phase=lambda c: np.any(abs(c - 0.5) > 1 / 6, axis=1).astype(int))  # fmt: skip


def level_set():
    """Oblique layers cut by the level set of a grid of tetrahedra."""

    def oblique(points):
        return (np.abs((points[:, 0] + points[:, 1]) % 1.0 - 0.5) - 0.25) / np.sqrt(2.0)

    return LevelSetSample.of(ImplicitBody(mg.Domain.cube(1.0, periodic=True), oblique), (5, 5, 2))


def tetrahedra(name: str):
    """The mesh of a cell in space, of a duct or of a plate, as a property needs."""
    if TABLE[name].physics == "flow":
        return plane(lambda c: np.abs(c[:, 1] - 0.5) < 0.25).layer()
    if name in ("plate_permeance", "plate_inertance"):
        return plate_cell(plane(lambda c: np.all(np.abs(c - 0.5) < 0.26, axis=1)), [0.0, 0.1])
    if name in PLATES:
        return box_mesh((1, 1, 2), upper=(0.3, 0.3, 0.1), order=2,
                        phase=lambda c: (c[:, 2] > 0.05).astype(int))  # fmt: skip
    if name == "poroelastic":
        return inclusion()
    return box_mesh((2, 2, 2), upper=(1.0, 1.0, 1.0), phase=lambda c: (c[:, 2] > 0.5).astype(int))


def sample_of(name: str, kind: type):
    if kind is TetMesh:
        return tetrahedra(name)
    if kind is TriMesh:
        return plane(lambda c: np.abs(c[:, 1] - 0.5) < 0.25)
    if kind is LevelSetSample:
        return level_set()
    if TABLE[name].physics == "micromagnetic":
        return mg.VoxelImage(np.ones((2, 2, 2), np.uint8), 2.0, periodic=True)
    return image()


def materials_of(name: str) -> dict:
    physics = TABLE[name].physics
    if name == "thermoelectric":
        return SEEBECK
    if name in ("poroelastic", "plate_permeance", "plate_inertance") or physics == "flow":
        return POROUS
    return {"coupled": CERAMICS, "magnetic_curve": MAGNETS, "micromagnetic": COBALT,
            "plate": STACK}.get(physics, SOLIDS)  # fmt: skip


# ---------------------------------------------------------------------------------- tests

TAKEN = [(name, kind) for name, entry in TABLE.items() for kind in entry.samples]
#: Options that change the names of the entries
VARIANTS = [
    ("poroelastic", TetMesh, {"fluid_bulk_modulus": 2.0}),
    ("complex_conductivity", TetMesh, {"frequencies": [1.0]}),
    ("plate_strength", TetMesh, {"strength": {"criterion": "rankine",
                                              "strengths": {0: 0.2, 1: 0.3}}}),
    ("plate_buckling", TetMesh, {"buckling": {"points": 2, "path": ["G", "X"]}}),
    ("plate_panel", TetMesh, {"panel": {"size": [3.0, 2.0], "modes": 2}}),
    pytest.param("plate_collapse", TetMesh, {"collapse": {"resultants": ["M11"],
                                                          "panel": {"size": [3.0, 2.0]}}},
                 marks=pytest.mark.slow),
]  # fmt: skip
REFUSED = [(name, kind) for name, entry in TABLE.items() for kind in KINDS
           if kind not in entry.samples]  # fmt: skip

#: The numbers of the results that have no name for the statistics of the studies: those of
#: the computation, the components of a stiffness and of its compliance with the constants
#: of an engineer (of the poroelastic law and the couplings), and some of a property
COMPUTATION = {"residual", "error", "time_s", "seconds", "step", "reference"}
COMPONENTS = re.compile(r"[CS][1-6][1-6]|E[123]|G(12|23|31)|nu\d\d")
BESIDE = {
    "wave_attenuation": {"density"},
    "plate_stiffness": {"area", "mass", "rotary_inertia"},
    "plate_shear": {"area", "mass", "rotary_inertia"},
    "plate_sound": {"inertia"},
    "plate_conductance": {"across", "area", "conductivity_across", "resistance"},
    "plate_bowing": {"conductance"},
    "plate_permeance": {"fluid", "k33", "perimeter", "period"},
    "plate_inertance": {"fluid", "k33", "perimeter", "period"},
}


def label(value):
    if isinstance(value, dict):
        return "options" if value else "bare"
    return value.__name__ if isinstance(value, type) else None


def names_of(name: str, materials: dict, **options) -> tuple[str, ...]:
    """The names of the entries of a property in a configuration."""
    given = HomogenizationSpec(materials, properties=[name], **options)
    return TABLE[name].entry_names(given)


@pytest.mark.parametrize(
    ("name", "kind", "options"),
    [*((name, kind, OPTIONS.get(name, {})) for name, kind in TAKEN), *VARIANTS],
    ids=label,
)
def test_a_result_has_the_entries_that_the_table_names(name, kind, options):
    entry, materials = TABLE[name], materials_of(name)
    out = homogenize(sample_of(name, kind), materials, properties=[name], **options)
    assert list(out) == [f"{name}.periodic"]
    result = out[f"{name}.periodic"]
    assert isinstance(result, Apparent) == entry.scalar
    if entry.scalar:
        assert entry.names is None
        return
    entries = set(entry.entries(result))
    if entry.names is None:  # a tensor, whose statistics are those of its components
        assert name in TENSOR_PROPERTIES and {"C11", "C12", "C33"} <= entries
        return
    names = names_of(name, materials, **options)
    assert len(names) == len(set(names)) and set(names) <= entries
    others = entries - set(names) - COMPUTATION - BESIDE.get(name, set())
    if TABLE[name].components is not None and name not in PLATES:
        others = {n for n in others if not COMPONENTS.fullmatch(n)}
    assert others == set()


@pytest.mark.parametrize("name", ["piezoelectric", "piezomagnetic", "magnetoelectroelastic"])
def test_a_coupling_names_a_thermal_flux_where_a_phase_has_one(name):
    """A study that asks for the expansion of phases without any is refused before its first
    realization."""
    assert {"A11", "beta1"} <= set(names_of(name, CERAMICS))
    still = {phase: replace(m, expansion=None) for phase, m in CERAMICS.items()}
    names = names_of(name, still)
    assert len(names) == len(set(names)) and not {"A11", "beta1", "p1"} & set(names)
    result = homogenize(image(), still, properties=[name])[f"{name}.periodic"]
    assert set(names) <= set(TABLE[name].entries(result))


@pytest.mark.parametrize(("name", "kind"), REFUSED, ids=label)
def test_the_other_samples_are_refused(name, kind):
    with pytest.raises(ValueError, match=name):
        homogenize(sample_of(name, kind), materials_of(name), properties=[name],
                   **OPTIONS.get(name, {}))  # fmt: skip


CELLS = [name for name, kind in TAKEN if kind is TetMesh and TABLE[name].conditions == PERIODIC]


@pytest.mark.parametrize("name", CELLS)
def test_a_property_of_a_periodic_cell_needs_periodic_conditions(name):
    """It is refused under the others alone (the harmonic properties and the magnetization
    curves gave an empty result without a word), and computed once beside them."""
    with pytest.raises(ValueError, match=f"{name}: .*periodic"):
        homogenize(tetrahedra(name), materials_of(name), properties=[name],
                   bcs=["kubc"], **OPTIONS.get(name, {}))  # fmt: skip
    with pytest.raises(ConfigError, match="under periodic conditions"):
        load_config(configuration(name, TetMesh, ["kubc"]))
    assert load_config(configuration(name, TetMesh, ["kubc", "periodic"]))


@pytest.mark.parametrize("name", TENSORS)
def test_mixed_conditions_alone_give_no_tensor(name):
    """Uniform stresses and displacements at once give the isotropic moduli, no tensor: asked
    for alone, it is refused before the computation (the result was empty)."""
    assert "mixed" not in TABLE[name].conditions
    message = f"{name}: .*under (kubc, subc, periodic or antipodal|periodic or kubc) conditions"
    with pytest.raises(ValueError, match=message):
        homogenize(inclusion(), materials_of(name), properties=[name], bcs=["mixed"])
    with pytest.raises(ConfigError, match=message):
        load_config(configuration(name, TetMesh, ["mixed"]))
    assert load_config(configuration(name, TetMesh, ["mixed", "kubc"]))


@pytest.mark.parametrize("conditions", ["kubc", "subc", "mixed", "antipodal"])
@pytest.mark.parametrize("kind", [mg.VoxelImage, LevelSetSample], ids=label)
def test_voxels_and_level_sets_are_periodic(kind, conditions):
    """The other conditions are those of finite elements: this is told, not that a property
    needs other conditions, whether they are asked for alone or beside the periodic ones."""
    for asked in ([conditions], ["periodic", conditions]):
        with pytest.raises(ConfigError, match=f"{conditions}.* need"):
            load_config(configuration("stiffness", kind, asked))


def configuration(name: str, kind: type, conditions=("periodic",)) -> dict:
    """A configuration that asks for a property of samples of this kind."""
    plate = {"order": 2, "plate": [{"thickness": 0.1}]} if name in PLATES else {}
    return {
        "model": {"type": "random_laminate", "thickness": 0.3, "spacing": 0.5, "axis": 2},
        "domain": {"size": [1.0, 1.0, 1.0], "periodic": True}, "seed": 3, "voxels": {"shape": 8},
        "mesh": {"size": 0.4, "plane": True} if kind is TriMesh else {"size": 0.4, **plate},
        "homogenization": {
            "method": {mg.VoxelImage: "fft", LevelSetSample: "xfem"}.get(kind, "fe"),
            "properties": [name], "boundary_conditions": list(conditions),
            "materials": {k: m.to_config() for k, m in materials_of(name).items()},
            **OPTIONS.get(name, {})},
        "outputs": {"directory": "out"},
    }  # fmt: skip


@pytest.mark.parametrize("kind", KINDS, ids=label)
def test_a_configuration_asks_what_its_samples_give(kind):
    """What homogenize() refuses of a sample is refused before the sample is made."""
    for name, entry in TABLE.items():
        data = configuration(name, kind)
        if kind in entry.samples:
            assert load_config(data).homogenization.properties == [name]
        else:
            with pytest.raises(ConfigError, match=name):
                load_config(data)


def test_the_conditions_are_those_of_the_table(caplog):
    linear = [name for name, entry in TABLE.items()
              if entry.physics in LINEAR and name != "poroelastic"]  # fmt: skip
    given = ((linear, SOLIDS, BOUNDARY_CONDITIONS),
             (["poroelastic"], POROUS, ("kubc", "subc", "mixed", "periodic")))  # fmt: skip
    with caplog.at_level("INFO", "morphogen"):
        for properties, materials, conditions in given:
            caplog.clear()
            out = homogenize(inclusion(), materials, properties=properties, bcs=conditions)
            pairs = [(p, bc) for p in properties for bc in conditions]
            assert set(out) == {f"{p}.{bc}" for p, bc in pairs if bc in TABLE[p].conditions}
            skipped = {text for text in caplog.messages if "skipped" in text}
            assert skipped == {f"{p} skipped for {bc} boundary conditions" for p, bc in pairs
                               if bc not in TABLE[p].conditions}  # fmt: skip


def test_the_options_are_those_of_homogenize_and_of_the_configurations():
    own = {option for entry in TABLE.values() for option in entry.options}
    runs = {f.name for f in fields(Run)}
    arguments = set(inspect.signature(homogenize).parameters)
    assert own <= runs and own <= arguments
    assert own <= {f.name for f in fields(HomogenizationSpec)}
    # what a run takes besides is an argument of homogenize() too, but its own fields
    assert runs - arguments == {"bc", "_problems"}
    assert set(HomogenizationSpec(SOLIDS).options()) <= arguments
    for name in ("dynamic_stiffness", "refractive_index", "magnetization_curve"):
        with pytest.raises(ValueError, match=f"{name}: give the {TABLE[name].required}"):
            homogenize(image() if name != "magnetization_curve" else tetrahedra(name),
                       materials_of(name), properties=[name])  # fmt: skip


def test_the_results_come_in_the_order_of_the_table():
    """The physics in turn, in each the order asked for, but for the properties of the
    finite elements of a whole cell, whose results have an order of their own."""
    whole = ("magnetic_curve", "micromagnetic", "plate")
    assert set(_FIXED) == {name for name, entry in TABLE.items() if entry.physics in whole}
    asked = ["conductivity", "stiffness", "plate_shear", "bulk_modulus", "plate_panel", "stiffness"]
    assert [entry.name for entry in in_turn(asked)] == [
        "stiffness", "bulk_modulus", "conductivity", "plate_panel", "plate_shear"]  # fmt: skip
    assert set(TENSORS) == {name for name, entry in TABLE.items()
                            if entry.physics in LINEAR and not entry.scalar}  # fmt: skip


def test_the_command_offers_the_properties_of_the_table():
    """All but the plates, the magnetization curves and the magnetic domains, whose options
    the command does not take."""
    physics = {name: entry.physics for name, entry in TABLE.items()}
    kept = {n for n, p in physics.items() if p not in ("plate", "magnetic_curve", "micromagnetic")}
    assert len(command.PROPERTIES) == len(kept) and set(command.PROPERTIES) == kept
