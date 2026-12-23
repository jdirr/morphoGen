"""The properties that :func:`~morphogen.homogenization.apparent.homogenize` gives: what the
library knows of each, written once (:data:`TABLE`), and the run from which each is computed
(:class:`Run`).

A new property is an entry of the table and the function that computes it from a run. The
entry says the physics of its problem, the samples and the boundary conditions that it takes,
the options of ``homogenize`` that are its own and the names of its scalar results, which
the configurations and the pipeline read there too.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import KW_ONLY, dataclass, field
from functools import cached_property, partial

import numpy as np

# (the module that walks the table, whose functions are looked up when they are called)
from morphogen._utils import as_integer
from morphogen.homogenization import apparent
from morphogen.homogenization.acoustics import PARAMETERS, acoustic_parameters
from morphogen.homogenization.attenuation import wave_attenuation
from morphogen.homogenization.core import BOUNDARY_CONDITIONS, VOIGT_NAMES
from morphogen.homogenization.coupled import COUPLINGS, coupled_entries, coupled_tensors
from morphogen.homogenization.coupled import entry_names as coupled_entry_names
from morphogen.homogenization.elements import VOIGT
from morphogen.homogenization.fe import integration_of
from morphogen.homogenization.flow import ENTRIES as FLOW_ENTRIES
from morphogen.homogenization.flow import permeability_tensor
from morphogen.homogenization.harmonic import (
    complex_conductivity,
    dynamic_stiffness,
    effective_index,
)
from morphogen.homogenization.harmonic import entry_names as harmonic_entry_names
from morphogen.homogenization.magnetics import entry_names as magnetization_entry_names
from morphogen.homogenization.magnetics import magnetization_curve
from morphogen.homogenization.magnetoelastic import entry_names as magnetoelastic_entry_names
from morphogen.homogenization.magnetoelastic import (
    field_axis,
    field_stiffening,
    magnetostriction,
)
from morphogen.homogenization.materials import TRANSPORT, Material
from morphogen.homogenization.mesh_flow import mesh_permeability
from morphogen.homogenization.micromagnetics import (
    REVERSAL_ENTRIES,
    micromagnetic_options,
    run_hysteresis,
    run_reversal_curves,
)
from morphogen.homogenization.micromagnetics import entry_names as loop_entry_names
from morphogen.homogenization.panels import (
    panel_collapse,
    panel_entries,
    panel_entry_names,
    panel_result,
)
from morphogen.homogenization.plane_flow import plane_permeability
from morphogen.homogenization.plate_buckling import (
    PLATE_PATH,
    buckling_entries,
    buckling_entry_names,
    plate_buckling,
)
from morphogen.homogenization.plate_collapse import (
    COLLAPSE_RESULTANTS,
    collapse_entries,
    collapse_entry_names,
    plate_collapse,
)
from morphogen.homogenization.plate_strength import (
    plate_strength,
    strength_entries,
    strength_entry_names,
)
from morphogen.homogenization.plates import (
    BOWING_ENTRIES,
    CONDUCTANCE_ENTRIES,
    INERTANCE_ENTRIES,
    PERMEANCE_ENTRIES,
    SHEAR_ENTRIES,
    SHEAR_KEYS,
    SOUND_ENTRIES,
    PlateProblem,
    bowing_entries,
    conductance_entries,
    inertance_entries,
    panel_sound,
    permeance_entries,
    plate_bowing,
    plate_conductance,
    plate_entries,
    plate_entry_names,
    plate_inertance,
    plate_permeance,
    plate_stiffness,
    shear_entries,
    sound_entries,
)
from morphogen.homogenization.poroelastic import (
    POROELASTIC_ENTRIES,
    UNDRAINED_ENTRIES,
    poroelastic_tensors,
    swelling_tensor,
)
from morphogen.homogenization.postprocess import (
    anisotropy,
    compliance_or_nan,
    engineering_constants,
    matrix_entries,
)
from morphogen.homogenization.xfem import LevelSetSample
from morphogen.image import VoxelImage
from morphogen.mesh.tetra import TetMesh
from morphogen.mesh.triangles import TriMesh
from morphogen.stopping import checkpoint

log = logging.getLogger("morphogen")

#: The conditions of a periodic cell
PERIODIC = ("periodic",)
#: Those of a tensor: every macroscopic loading is given by the condition
UNIFORM = tuple(bc for bc in BOUNDARY_CONDITIONS if bc != "mixed")


@dataclass(frozen=True, eq=False)
class Run:
    """A sample under one boundary condition, with the options of
    :func:`~morphogen.homogenization.apparent.homogenize` (of the same names), and the
    problems that its properties share, each built once."""

    sample: object
    materials: dict[int, Material]
    #: the names of the properties asked for
    properties: tuple[str, ...]
    _: KW_ONLY
    bc: str = "periodic"
    solver: str
    tol: float
    maxiter: int | None
    fields: bool
    grains: object
    orientations: object
    device: str
    integration: str | None
    plane: str | None
    # the options of some properties only (Property.options)
    fluid_bulk_modulus: float | None
    mean_temperature: float
    frequencies: object
    wavelengths: object
    applied_fields: object
    specimen: str
    micromagnetics: dict | None
    sound: dict | None
    strength: dict | None
    collapse: dict | None
    buckling: dict | None
    panel: dict | None
    _problems: dict = field(default_factory=dict, init=False, repr=False)

    def linear_options(self, physics: str) -> dict:
        """The options of :func:`~morphogen.homogenization.apparent.make_problem` for the
        problems of ``physics``."""
        out = {"solver": self.solver, "tol": self.tol, "maxiter": self.maxiter}
        if self.grains is not None or self.orientations is not None:
            out.update(self.crystals)
        if isinstance(self.sample, VoxelImage):
            out["device"] = self.device
        elif physics == "elastic" and isinstance(self.sample, TetMesh):
            out["integration"] = self.integration
        elif physics == "elastic" and isinstance(self.sample, TriMesh):
            out["plane"] = self.plane
        return out

    def problem(self, physics: str):
        """The problem of ``physics``, elastic or of a transport phenomenon
        (:func:`~morphogen.homogenization.apparent.make_problem`)."""
        if physics not in self._problems:
            options = self.linear_options(physics)
            self._problems[physics] = apparent.make_problem(self.sample, self.materials, physics,
                                                            self.bc, **options)  # fmt: skip
        return self._problems[physics]

    @cached_property
    def without_material(self) -> bool:
        """Whether void alone fills the sample (a realization without inclusions in a void matrix,
        among those of a study)."""
        phases = getattr(
            self.sample, "data" if isinstance(self.sample, VoxelImage) else "phase", ()
        )
        present = np.unique(phases)
        return bool(len(present)) and all(
            int(p) in self.materials and self.materials[int(p)].void for p in present
        )

    @property
    def crystals(self) -> dict:
        """The grains of a voxel image and their orientations, options of its solvers."""
        return {"grains": self.grains, "orientations": self.orientations}

    @property
    def flow_solver(self) -> str:
        """The solver of the finite elements of a flow (a saddle point)."""
        return self.solver if self.solver in ("direct", "minres") else "auto"

    @property
    def flow_tol(self) -> float:
        """The change of the mean velocity at which the lattice Boltzmann method stops."""
        return min(max(self.tol, 1e-6), 1e-3)

    @cached_property
    def acoustics(self) -> dict:
        """The acoustic parameters of the pores of an image, whose flows give their
        permeability too."""
        return acoustic_parameters(self.sample, self.materials, tol=self.flow_tol)

    @cached_property
    def plate(self) -> PlateProblem:
        """The cell of the plate, whose solutions serve its stiffness, its shear, its bowing,
        its elastic limits and its collapse."""
        return PlateProblem(self.sample, self.materials, solver=self.solver, tol=self.tol,
                            maxiter=self.maxiter,
                            integration=self.integration or "full")  # fmt: skip

    @cached_property
    def plate_law(self) -> dict:
        """The stiffness of the plate, with its transverse shear if a property needs it."""
        shear = not {"plate_shear", "plate_sound", "plate_panel"}.isdisjoint(self.properties)
        return plate_stiffness(self.sample, self.materials, shear=shear, problem=self.plate)


@dataclass(frozen=True)
class Property:
    """What the library knows of a property of
    :func:`~morphogen.homogenization.apparent.homogenize`."""

    name: str
    #: the physics of its problem
    physics: str
    #: the kinds of samples that it takes
    samples: tuple[type, ...]
    #: its result for a run
    compute: Callable[[Run], object]
    _: KW_ONLY
    #: the boundary conditions that it takes
    conditions: tuple[str, ...] = PERIODIC
    #: one value (an Apparent), rather than tensors and scalar entries (a mapping)
    scalar: bool = False
    #: solved with the problem of its physics (Run.problem), built before anything is solved
    shared: bool = False
    #: the options of homogenize that are its own, each a field of Run
    options: tuple[str, ...] = ()
    #: the first of these options, in words, for a property that cannot do without it
    required: str | None = None
    #: what is said of a sample of another kind (None: what computes the property says it)
    refusal: str | None = None
    #: what it asks besides of a sample and of the conditions asked for
    check: Callable[[Property, object, list[str]], None] | None = None
    #: the names of its scalar entries for the statistics of the studies: a function where they
    #: depend on the materials or on the options (:meth:`entry_names`); None: a scalar, or a
    #: tensor of :data:`~morphogen.rve.study.TENSOR_PROPERTIES`
    names: tuple[str, ...] | Callable[[object], tuple[str, ...]] | None = None
    #: the components of the tensors of a result, by name
    components: Callable[[dict], dict[str, float]] | None = None

    def entry_names(self, given) -> tuple[str, ...]:
        """The names of its scalar entries with the ``materials`` and the options that are
        attributes of ``given``: a :class:`Run`, or the section of a configuration."""
        return self.names(given) if callable(self.names) else self.names or ()

    def entries(self, result: dict) -> dict[str, float]:
        """The scalar entries of a result by name: its components and its numbers, which are all
        that a sample without the property has (NaN: :func:`compute`)."""
        numbers = {k: v for k, v in result.items() if isinstance(v, float)}
        if self.components is None or len(numbers) == len(result):
            return numbers
        return {**self.components(result), **numbers}

    def refuse(self, sample) -> None:
        """Raise for a sample that the property does not take."""
        if self.refusal is not None and not isinstance(sample, self.samples):
            raise ValueError(f"{self.name}: {self.refusal}")

    def require(self, run: Run, conditions: Iterable[str]) -> None:
        """Raise without the option that the property cannot do without, or when none of the
        conditions gives it."""
        if self.required is not None and getattr(run, self.options[0]) is None:
            raise ValueError(f"{self.name}: give the {self.required}")
        if not self.given(conditions):
            raise ValueError(f"{self.name}: under {self.conditions_in_words}")

    def given(self, conditions: Iterable[str]) -> bool:
        """Whether one of the boundary conditions, at least, gives the property."""
        return not set(self.conditions).isdisjoint(conditions)

    @property
    def conditions_in_words(self) -> str:
        """The boundary conditions that give the property."""
        if self.conditions == PERIODIC:
            return "periodic conditions (a periodic cell)"
        return f"{', '.join(self.conditions[:-1])} or {self.conditions[-1]} conditions"


def compute(run: Run, asked: Iterable[Property]) -> dict:
    """The results ``<property>.<bc>`` of the properties ``asked`` that take the boundary
    condition of the run. What a property does not have for a sample without material is NaN, so
    that one realization without inclusions does not stop a study."""
    out = {}
    for entry in asked:
        checkpoint()  # each property a stop of morphogen.stopping
        if run.bc in entry.conditions:
            try:
                result = entry.compute(run)
            except (ValueError, np.linalg.LinAlgError) as exc:
                if not run.without_material:
                    raise
                log.warning("%s of a sample without material: %s", entry.name, exc)
                result = dict.fromkeys(entry.entry_names(run), float("nan"))
            out[f"{entry.name}.{run.bc}"] = result
        elif entry.conditions != PERIODIC:  # (a periodic cell: once, whatever the others)
            log.info("%s skipped for %s boundary conditions", entry.name, run.bc)
    return out


# -- the elastic problems and the transports of a scalar potential ------------------------


def _bulk_modulus(run: Run):
    return apparent.apparent_bulk_modulus(run.problem("elastic"), fields=run.fields)


def _shear_modulus(run: Run):
    return apparent.apparent_shear_modulus(run.problem("elastic"), fields=run.fields)


def _stiffness(run: Run) -> dict:
    """The stiffness and what is read in it. One without an inverse (the layers of a solid
    separated by void; a sample without material, a dilute realization among those of a study)
    has a compliance of NaN, and moduli of zero for the stresses that it does not bear."""
    problem = run.problem("elastic")
    tensor, _ = apparent.stiffness_tensor(problem)
    k, mu = apparent.isotropic_projection(tensor)
    least = {"round_off": problem.errors()}
    return {"tensor": tensor, "compliance": compliance_or_nan(tensor, **least),
            "bulk_modulus": k, "shear_modulus": mu,
            "isotropy_errors": apparent.isotropy_errors(tensor),
            **engineering_constants(tensor, **least), **anisotropy(tensor, **least)}  # fmt: skip


def _matrices(result: dict) -> dict[str, float]:
    """The components C.. of a tensor, and S.. of its compliance."""
    inverse = matrix_entries(result["compliance"], "S") if "compliance" in result else {}
    return {**matrix_entries(result["tensor"], "C"), **inverse}


def _unit_strain_names(prefix: str) -> tuple[str, ...]:
    return (*(f"{prefix}{name}" for name in VOIGT_NAMES), "mean")


def _unit_strains(tensor, prefix: str) -> dict:
    """The strains of a free sample for a unit change of temperature or of content."""
    entries = {f"{prefix}{name}": float(tensor[a, b])
               for (a, b), name in zip(VOIGT, VOIGT_NAMES, strict=True)}  # fmt: skip
    return {"tensor": tensor, **entries, "mean": float(np.trace(tensor) / 3.0)}


def _thermal_expansion(run: Run) -> dict:
    return _unit_strains(apparent.thermal_expansion(run.problem("elastic"))[0], "A")


def _swelling(run: Run) -> dict:
    options = run.linear_options("elastic")
    return _unit_strains(swelling_tensor(run.sample, run.materials, run.bc, **options)[0], "B")


def _poroelastic(run: Run) -> dict:
    return poroelastic_tensors(run.sample, run.materials, run.bc,
                               fluid_bulk=run.fluid_bulk_modulus,
                               **run.linear_options("elastic"))  # fmt: skip


def _poroelastic_names(given) -> tuple[str, ...]:
    undrained = UNDRAINED_ENTRIES if given.fluid_bulk_modulus is not None else ()
    return (*POROELASTIC_ENTRIES, *undrained)


def _conductivity(physics: str, run: Run):
    return apparent.apparent_conductivity(run.problem(physics), fields=run.fields)


def _conductivity_tensor(physics: str, run: Run) -> dict:
    tensor, _ = apparent.conductivity_tensor(run.problem(physics))
    return {"tensor": tensor, "mean": float(np.trace(tensor) / 3.0)}


def _linear(name: str, physics: str, compute, *, scalar: bool = False, names=None,
            components=None) -> Property:  # fmt: skip
    return Property(name, physics, (VoxelImage, TetMesh, TriMesh, LevelSetSample), compute,
                    conditions=BOUNDARY_CONDITIONS if scalar else UNIFORM, scalar=scalar,
                    shared=True, names=names, components=components)  # fmt: skip


# -- the strong couplings -----------------------------------------------------------------


def _coupled(name: str, run: Run) -> dict:
    return coupled_tensors(run.sample, run.materials, name, temperature=run.mean_temperature,
                           tol=run.tol, maxiter=run.maxiter, **run.crystals)  # fmt: skip


def _coupled_names(name: str, given) -> tuple[str, ...]:
    """(with those of the thermal flux where a phase expands or is pyroelectric)"""
    phases = [m for m in given.materials.values() if m.elastic]
    flux = any(np.any(m.expansion_tensor()) for m in phases)
    if name != "piezomagnetic":
        flux = flux or any(m.coupling is not None and np.any(m.coupling.matrix("pyroelectric"))
                           for m in given.materials.values())  # fmt: skip
    return coupled_entry_names(name, thermal=flux)


def _coupled_components(result: dict) -> dict[str, float]:
    inverse = matrix_entries(result["compliance"], "S") if "compliance" in result else {}
    return {**coupled_entries(result), **inverse}


# -- the harmonic regimes -----------------------------------------------------------------


def _response(run: Run, solve, values, *, elastic: bool = False, **options) -> dict:
    """The response of the sample at the frequencies or wavelengths ``values``: a voxel image
    by the FFT solver, or the mesh of a periodic cell by its finite elements."""
    if isinstance(run.sample, TetMesh):
        options["solver"] = run.solver
        if elastic:
            options["integration"] = run.integration or "full"
    return solve(run.sample, run.materials, values, tol=run.tol, maxiter=run.maxiter,
                 **options).to_dict()  # fmt: skip


def _dynamic_stiffness(run: Run) -> dict:
    return _response(run, dynamic_stiffness, run.frequencies, elastic=True, **run.crystals)


def _complex_conductivity(run: Run) -> dict:
    return _response(run, complex_conductivity, run.frequencies, **run.crystals)


def _refractive_index(run: Run) -> dict:
    return _response(run, effective_index, run.wavelengths)


def _wave_attenuation(run: Run) -> dict:
    return _response(run, wave_attenuation, run.frequencies, elastic=True, **run.crystals)


def _harmonic(name: str, compute, option: str = "frequencies",
              required: str = "angular frequencies") -> Property:  # fmt: skip
    def names(given) -> tuple[str, ...]:
        return harmonic_entry_names(name, np.size(getattr(given, option)))

    return Property(name, "harmonic", (VoxelImage, TetMesh), compute, options=(option,),
                    required=required, names=names,
                    refusal="the harmonic problems are solved on voxel images (the FFT solver) "
                            "and on tetrahedral meshes (finite elements), under periodic "
                            "conditions")  # fmt: skip


# -- the nonlinear magnetostatics and the magnetic domains --------------------------------


def _magnetization_curve(run: Run) -> dict:
    return magnetization_curve(run.sample, run.materials, run.applied_fields,
                               tol=min(run.tol, 1e-8), solver=run.solver).to_dict()  # fmt: skip


def _magnetostriction(run: Run) -> dict:
    axis, values = field_axis(run.applied_fields)
    return magnetostriction(run.sample, run.materials, values, specimen=run.specimen, axis=axis,
                            tol=min(run.tol, 1e-9)).to_dict()  # fmt: skip


def _field_stiffening(run: Run) -> dict:
    axis, values = field_axis(run.applied_fields)
    return field_stiffening(run.sample, run.materials, values, axis=axis,
                            tol=min(run.tol, 1e-9)).to_dict()  # fmt: skip


def _magnetic(name: str, compute, entry_names, *options: str) -> Property:
    def names(given) -> tuple[str, ...]:
        return entry_names(len(given.applied_fields or ()))

    return Property(name, "magnetic_curve", (TetMesh,), compute,
                    options=("applied_fields", *options), required="applied_fields", names=names,
                    refusal="the tetrahedral mesh of the whole cell (finite elements)")  # fmt: skip


def _hysteresis(run: Run) -> dict:
    return run_hysteresis(run.sample, run.materials, run.micromagnetics,
                          **run.crystals).to_dict()  # fmt: skip


def _loop_names(given) -> tuple[str, ...]:
    magnets = [m.ferromagnet for m in given.materials.values()
               if not m.void and m.ferromagnet is not None]  # fmt: skip
    return loop_entry_names(len(micromagnetic_options(given.micromagnetics)["fields"]),
                            any(magnet.magnetostrictive for magnet in magnets))  # fmt: skip


def _reversal_curves(run: Run) -> dict:
    return run_reversal_curves(run.sample, run.materials, run.micromagnetics,
                               **run.crystals).to_dict()  # fmt: skip


# -- the flow of a fluid through the pores ------------------------------------------------


def _check_flow(entry: Property, sample, conditions: list[str]) -> None:
    if isinstance(sample, TriMesh | TetMesh) and "periodic" not in conditions:
        mesh = "a mesh of the plane" if isinstance(sample, TriMesh) else "a mesh"
        raise ValueError(f"{entry.name}: the flow through the pores of {mesh}, under periodic "
                         "conditions")  # fmt: skip


def _hydraulic_permeability(run: Run) -> dict:
    """By the finite elements of Taylor and Hood in the pores of a mesh, or the lattice
    Boltzmann method in those of an image; infinite in a sample without any solid."""
    if run.without_material:
        log.warning("hydraulic_permeability: no solid holds the fluid of this sample back")
        tensor = np.diag(np.full(3, np.inf))
        entries = {
            f"k{n}": float(tensor[a, b]) for (a, b), n in zip(VOIGT, VOIGT_NAMES, strict=True)
        }
        return {"tensor": tensor, "mean": float("inf"), "porosity": 1.0, **entries}
    if isinstance(run.sample, TriMesh):
        return plane_permeability(run.sample, run.materials, fields=run.fields)
    if isinstance(run.sample, TetMesh):
        return mesh_permeability(run.sample, run.materials, solver=run.flow_solver,
                                 tol=min(run.tol, 1e-8), fields=run.fields)  # fmt: skip
    if "acoustic" not in run.properties:
        return permeability_tensor(run.sample, run.materials, tol=run.flow_tol)
    res = run.acoustics
    return {"tensor": res["permeability_tensor"], "mean": res["permeability"],
            **{k: res[k] for k in (*FLOW_ENTRIES[1:], "steps", "error")}}  # fmt: skip


def _acoustic(run: Run) -> dict:
    return run.acoustics


# -- the plates ---------------------------------------------------------------------------


def _check_plate(entry: Property, sample, conditions: list[str]) -> None:
    entry.refuse(sample)
    if "periodic" not in conditions:
        raise ValueError(f"{entry.name}: the cell of a plate is periodic in its plane "
                         "(periodic conditions)")  # fmt: skip


def _check_holes(entry: Property, sample, conditions: list[str]) -> None:
    _check_plate(entry, sample, conditions)
    if "plate_cell" not in sample.metadata:
        raise ValueError(f"{entry.name}: the cell of a plate stacked over a mesh of its plane "
                         "(plate_cell), whose holes go through it")  # fmt: skip


def _plate_stiffness(run: Run) -> dict:
    return {k: v for k, v in run.plate_law.items() if k not in SHEAR_KEYS}


def _plate_names(given) -> tuple[str, ...]:
    materials = given.materials.values()
    return plate_entry_names(any(m.expansion is not None for m in materials),
                             any(m.swelling is not None for m in materials))  # fmt: skip


def _plate_shear(run: Run) -> dict:
    return run.plate_law


def _plate_sound(run: Run) -> dict:
    return panel_sound(run.plate_law, **(run.sound or {}))


def _plate_panel(run: Run) -> dict:
    if "size" not in (run.panel or {}):
        raise ValueError("plate_panel: the size of the panel (panel={'size': [a, b]})")
    return panel_result(run.plate_law, **run.panel)


def _panel_names(given) -> tuple[str, ...]:
    dense = all(m.void or m.density is not None for m in given.materials.values())
    return panel_entry_names((given.panel or {}).get("modes", 3), frequencies=dense)


def _plate_strength(run: Run) -> dict:
    options = run.strength or {}
    limits = plate_strength(run.sample, run.materials, problem=run.plate,
                            criterion=options.get("criterion", "von_mises"),
                            strengths=options.get("strengths"))  # fmt: skip
    values = limits.limits()
    first = {name: limits.critical({name.lstrip("-"): -1.0 if name[0] == "-" else 1.0})["phase"]
             for name in values}  # fmt: skip
    return {"limits": values, "first": first, "criterion": limits.criterion}


def _strength_names(given) -> tuple[str, ...]:
    return strength_entry_names((given.strength or {}).get("criterion", "von_mises"))


def _plate_collapse(run: Run) -> dict:
    options = run.collapse or {}
    panel = options.get("panel")
    res = plate_collapse(run.sample, run.materials, strengths=options.get("strengths"),
                         resultants=tuple(options.get("resultants") or COLLAPSE_RESULTANTS),
                         lines=options.get("lines") or (8 if panel else None),
                         # (the same elements: those of the collapse have 10 nodes)
                         problem=run.plate if run.sample.order == 2 else None)  # fmt: skip
    out = {"limits": res.limits, "reserve": res.reserve, "elastic": res.elastic,
           "settled": res.settled}  # fmt: skip
    if res.yield_lines is not None:
        keys = ("angles", "moments", "elastic", "hinges", "settled")
        out["yield_lines"] = {key: getattr(res.yield_lines, key).tolist() for key in keys}
    if panel:
        edges = panel.get("edges", "SSSS")
        mechanism = panel_collapse(res.yield_lines, panel["size"], edges)
        out["panel"] = {"size": [float(v) for v in panel["size"]], "edges": edges,
                        "pressure": mechanism.pressure,
                        "rotations": mechanism.rotations.tolist()}  # fmt: skip
    return out


def _collapse_names(given) -> tuple[str, ...]:
    options = given.collapse or {}
    panel = bool(options.get("panel"))  # (that needs the lines)
    return collapse_entry_names(options.get("resultants") or COLLAPSE_RESULTANTS,
                                lines=panel or bool(options.get("lines")),
                                panel=panel)  # fmt: skip


def _plate_buckling(run: Run) -> dict:
    if integration_of(run.integration) != "full":
        log.warning("plate_buckling: no integration %r of its elements, integrated in full",
                    run.integration)  # fmt: skip
    options = run.buckling or {}
    changes = {key: options.get(key) for key in ("temperature", "content", "held")}
    unloaded = [0.0, 0.0, 0.0] if changes["temperature"] or changes["content"] else None
    bands = plate_buckling(run.sample, run.materials,
                           options.get("forces", unloaded or [-1.0, 0.0, 0.0]),
                           tuple(options.get("path", PLATE_PATH)),
                           modes=as_integer(options.get("modes", 2), "buckling.modes"),
                           points=as_integer(options.get("points", 4), "buckling.points"),
                           **changes)  # fmt: skip
    minima = bands.minima()
    return {"corners": bands.corners(), "local": minima[0][0] if minima else float("nan"),
            "factors": bands.factors, "wavevectors": bands.wavevectors}  # fmt: skip


def _buckling_names(given) -> tuple[str, ...]:
    return buckling_entry_names((given.buckling or {}).get("path", PLATE_PATH))


def _plate_conductance(run: Run) -> dict:
    return plate_conductance(run.sample, run.materials, solver=run.solver, tol=run.tol,
                             maxiter=run.maxiter)  # fmt: skip


def _plate_bowing(run: Run) -> dict:
    return plate_bowing(run.sample, run.materials, solver=run.solver, tol=run.tol,
                        maxiter=run.maxiter, problem=run.plate)  # fmt: skip


def _plate_permeance(run: Run) -> dict:
    return plate_permeance(run.sample, run.materials, solver=run.flow_solver, tol=run.tol)


def _plate_inertance(run: Run) -> dict:
    return plate_inertance(run.sample, run.materials, solver=run.solver, tol=run.tol)


def _plate(name: str, compute, *options: str, names, components, check=_check_plate) -> Property:
    return Property(name, "plate", (TetMesh,), compute, options=options, check=check,
                    names=names, components=components,
                    refusal="the cell of a plate is a tetrahedral mesh of its box (TetMesh), "
                            "its faces along z free")  # fmt: skip


# -- the table ----------------------------------------------------------------------------

#: The properties by name
TABLE: dict[str, Property] = {entry.name: entry for entry in (
    _linear("bulk_modulus", "elastic", _bulk_modulus, scalar=True),
    _linear("shear_modulus", "elastic", _shear_modulus, scalar=True),
    _linear("stiffness", "elastic", _stiffness, components=_matrices),
    _linear("thermal_expansion", "elastic", _thermal_expansion, names=_unit_strain_names("A")),
    Property("swelling", "elastic", (VoxelImage, TetMesh, LevelSetSample), _swelling,
             conditions=UNIFORM, names=_unit_strain_names("B")),
    Property("poroelastic", "elastic", (VoxelImage, TetMesh, LevelSetSample), _poroelastic,
             conditions=("periodic", "kubc"),
             options=("fluid_bulk_modulus",), names=_poroelastic_names, components=_matrices),
    *(entry for physics, name in TRANSPORT.items() for entry in (
        _linear(name, physics, partial(_conductivity, physics), scalar=True),
        _linear(f"{name}_tensor", physics, partial(_conductivity_tensor, physics),
                components=_matrices))),
    *(Property(name, "coupled", (VoxelImage,), partial(_coupled, name),
               options=("mean_temperature",) if name == "thermoelectric" else (),
               names=partial(_coupled_names, name), components=_coupled_components,
               refusal="the coupled problems are solved on voxel images (the FFT solver, "
                       "periodic conditions), not on meshes") for name in COUPLINGS),
    _harmonic("dynamic_stiffness", _dynamic_stiffness),
    _harmonic("complex_conductivity", _complex_conductivity),
    _harmonic("refractive_index", _refractive_index, "wavelengths", "wavelengths"),
    _harmonic("wave_attenuation", _wave_attenuation),
    _magnetic("magnetostriction", _magnetostriction,
              partial(magnetoelastic_entry_names, "magnetostriction"), "specimen"),
    _magnetic("field_stiffening", _field_stiffening,
              partial(magnetoelastic_entry_names, "field_stiffening")),
    _magnetic("magnetization_curve", _magnetization_curve, magnetization_entry_names),
    Property("hysteresis", "micromagnetic", (VoxelImage,), _hysteresis,
             options=("micromagnetics",), names=_loop_names),
    Property("reversal_curves", "micromagnetic", (VoxelImage,), _reversal_curves,
             options=("micromagnetics",), names=REVERSAL_ENTRIES),
    Property("hydraulic_permeability", "flow", (VoxelImage, TetMesh, TriMesh),
             _hydraulic_permeability, check=_check_flow, names=FLOW_ENTRIES,
             refusal="the flow through the pores is solved on voxel images (the lattice "
                     "Boltzmann method, periodic conditions), not on meshes"),
    Property("acoustic", "flow", (VoxelImage,), _acoustic, names=PARAMETERS,
             refusal="the parameters of the equivalent fluid are those of voxel images (the "
                     "lattice Boltzmann method)"),
    _plate("plate_panel", _plate_panel, "panel", names=_panel_names, components=panel_entries),
    _plate("plate_shear", _plate_shear, names=SHEAR_ENTRIES, components=shear_entries),
    _plate("plate_sound", _plate_sound, "sound", names=SOUND_ENTRIES, components=sound_entries),
    _plate("plate_stiffness", _plate_stiffness, names=_plate_names, components=plate_entries),
    _plate("plate_strength", _plate_strength, "strength", names=_strength_names,
           components=strength_entries),
    _plate("plate_collapse", _plate_collapse, "collapse", names=_collapse_names,
           components=collapse_entries),
    _plate("plate_buckling", _plate_buckling, "buckling", names=_buckling_names,
           components=buckling_entries),
    _plate("plate_conductance", _plate_conductance, names=CONDUCTANCE_ENTRIES,
           components=conductance_entries),
    _plate("plate_bowing", _plate_bowing, names=BOWING_ENTRIES, components=bowing_entries),
    _plate("plate_permeance", _plate_permeance, names=PERMEANCE_ENTRIES,
           components=permeance_entries, check=_check_holes),
    _plate("plate_inertance", _plate_inertance, names=INERTANCE_ENTRIES,
           components=inertance_entries, check=_check_holes),
)}  # fmt: skip

#: The physics whose results come in the order of the table, whatever that asked for
WHOLE_CELL = ("magnetic_curve", "micromagnetic", "plate")


def in_turn(names: Iterable[str]) -> list[Property]:
    """The properties ``names`` in the order in which they are computed, that of their
    results: the physics in the order of the table, and those of a physics in the order
    asked for, or in that of the table for :data:`WHOLE_CELL`."""
    order = list(TABLE)
    physics = list(dict.fromkeys(entry.physics for entry in TABLE.values()))

    def turn(entry: Property) -> tuple[int, int]:
        fixed = order.index(entry.name) if entry.physics in WHOLE_CELL else 0
        return physics.index(entry.physics), fixed

    return sorted((TABLE[name] for name in dict.fromkeys(names)), key=turn)
