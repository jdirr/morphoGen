"""The section ``homogenization``: the properties, the materials, the solvers, and what
each of them allows."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from morphogen._utils import as_numbers
from morphogen.config._checks import (
    ConfigError,
    _check_keys,
    _float,
    _floats,
    _given,
    _integer,
    _items,
    _list_of,
    _natural,
    _numbers,
    _positive_int,
    _switch,
    _unit_given,
    _values,
)
from morphogen.config._inelastic import (
    _beremin,
    _contact,
    _fatigue,
    _interfaces,
    _microdamage,
    _ntfa,
    _paths,
)
from morphogen.config._meshes import _plane_hypothesis, default_mesh
from morphogen.config._plates import _buckling, _collapse, _panel, _sound, _strength
from morphogen.config._specs import (
    HOMOGENIZATION_METHODS,
    NONLINEAR_OPTIONS,
    HomogenizationSpec,
    MeshSpec,
    VoxelSpec,
)
from morphogen.domain import Domain
from morphogen.gpu import DEVICES
from morphogen.homogenization._properties import TABLE
from morphogen.homogenization.apparent import (
    MAGNETIC,
    PHYSICS,
)
from morphogen.homogenization.core import Loading, boundary_condition
from morphogen.homogenization.materials import files_from, materials_from_config
from morphogen.homogenization.plane import PLANE_CONDITIONS
from morphogen.homogenization.solvers import SOLVERS
from morphogen.homogenization.xfem import LevelSetSample
from morphogen.image import VoxelImage
from morphogen.library import materials_record
from morphogen.mesh.tetra import TetMesh
from morphogen.mesh.triangles import TriMesh
from morphogen.rve.study import TENSOR_PROPERTIES


def _integration(name: str, section) -> str:
    """The integration of a section: 'full' or 'bbar' ('reduced': the same)."""
    from morphogen.homogenization.fe import integration_of

    try:
        return integration_of(section["integration"])
    except ValueError:
        raise ConfigError(
            f"{name}: 'full' (every point of the elements) or 'bbar' (also 'reduced': the "
            "volume change of each element as its mean, B-bar and F-bar; for nearly "
            "incompressible phases and plastic flow)"
        ) from None


def _homogenization(data, base: Path | None = None, domain_unit: str = "") -> HomogenizationSpec:
    allowed = {
        "materials",
        "method",
        "boundary_conditions",
        "properties",
        "solver",
        "tolerance",
        "max_iterations",
        "fields",
        "loadings",
        "paths",
        "nonlinear",
        "device",
        "ntfa",
        "mean_temperature",
        "frequencies",
        "applied_fields",
        "specimen",
        "wavelengths",
        "fracture",
        "fluid_bulk_modulus",
        "integration",
        "fatigue",
        "beremin",
        "plane",
        "misaligned",
        "sound",
        "strength",
        "collapse",
        "buckling",
        "panel",
        "levels",
        "micromagnetics",
    }
    _check_keys("homogenization", data, allowed, {"materials"})
    method = data.get("method", "auto")
    if method not in HOMOGENIZATION_METHODS:
        raise ConfigError(
            "homogenization.method: 'fe' (finite elements on conforming meshes), 'fft' "
            "(voxel images, periodic), 'xfem' (extended finite elements on the grid of the "
            "voxels section, cut by the level set; periodic), 'levels' (a hierarchy, level "
            "by level from the smallest) or 'auto'"
        )
    try:
        raw = data["materials"] if base is None else files_from(data["materials"], base)
        materials = materials_from_config(raw)
        record = materials_record(raw)
    except ValueError as exc:
        raise ConfigError(f"homogenization.{exc}") from None
    units = raw.get("units") if isinstance(raw, dict) else None
    bcs = []
    for b in _items("homogenization.boundary_conditions",
                    data.get("boundary_conditions", "periodic")):  # fmt: skip
        try:
            name = boundary_condition(b)
        except ValueError as exc:
            raise ConfigError(f"homogenization.boundary_conditions: {exc}") from None
        if name not in bcs:
            bcs.append(name)
    if not bcs:
        raise ConfigError("homogenization.boundary_conditions: give at least one")
    paths = _paths(data.get("paths"))
    props = _list_of(
        "homogenization.properties",
        data.get("properties", [] if paths else ["bulk_modulus", "shear_modulus"]),
        tuple(PHYSICS),
    )
    if not props and not paths:
        raise ConfigError("homogenization.properties: give at least one (or loading paths)")
    solver = data.get("solver", "auto")
    if solver not in SOLVERS:
        raise ConfigError(f"homogenization.solver: one of {list(SOLVERS)}")
    tol = _float("homogenization.tolerance", data.get("tolerance", 1e-8))
    if not 0.0 < tol < 1.0:
        raise ConfigError("homogenization.tolerance: a number in (0, 1)")
    maxiter = data.get("max_iterations")
    if maxiter is not None:
        maxiter = _positive_int("homogenization.max_iterations", maxiter)
    if "subc" in bcs and any(m.void for m in materials.values()):
        raise ConfigError(
            "homogenization: static uniform (subc) conditions cannot be applied to porous "
            "media (Dirrenberger et al. 2014); use 'mixed'"
        )
    if "wave_attenuation" in props and any(
        not m.void and m.density is None for m in materials.values()
    ):
        raise ConfigError(
            "homogenization.properties: 'wave_attenuation' needs the density of each solid material"
        )
    loadings_raw = data.get("loadings") or {}
    if not isinstance(loadings_raw, dict):
        raise ConfigError("homogenization.loadings: a mapping name -> loading")
    loadings = {}
    for name, spec in loadings_raw.items():
        name = str(name)
        if name in PHYSICS or "." in name:
            raise ConfigError(f"homogenization.loadings: {name!r} is not a valid name")
        try:
            loadings[name] = Loading.from_spec(spec)
        except ValueError as exc:
            raise ConfigError(f"homogenization.loadings.{name}: {exc}") from None
    twice = sorted(set(loadings) & set(paths))
    if twice:
        raise ConfigError(f"homogenization: {twice} name both a loading and a path")
    nonlinear = data.get("nonlinear") or {}
    if not isinstance(nonlinear, dict):
        raise ConfigError("homogenization.nonlinear: a mapping of options")
    _check_keys("homogenization.nonlinear", nonlinear, set(NONLINEAR_OPTIONS), set())
    nl = {}
    if "tolerance" in nonlinear:
        nl["tolerance"] = _float("homogenization.nonlinear.tolerance", nonlinear["tolerance"])
        if not 0.0 < nl["tolerance"] < 1.0:
            raise ConfigError("homogenization.nonlinear.tolerance: a number in (0, 1)")
    for key in ("max_iterations", "max_cuts"):
        if key in nonlinear:
            nl[key] = _positive_int(f"homogenization.nonlinear.{key}", nonlinear[key])
    if "kinematics" in nonlinear:
        nl["kinematics"] = str(nonlinear["kinematics"])
        if nl["kinematics"] not in ("small", "finite"):
            raise ConfigError("homogenization.nonlinear.kinematics: 'small' or 'finite' strains")
    if nonlinear.get("integration") is not None:
        nl["integration"] = _integration("homogenization.nonlinear.integration", nonlinear)
    if "tangent" in nonlinear:
        nl["tangent"] = str(nonlinear["tangent"])
        if nl["tangent"] not in ("auto", "symmetric", "full"):
            raise ConfigError(
                "homogenization.nonlinear.tangent: 'auto', 'symmetric' (symmetrized, "
                "conjugate gradients) or 'full' (GMRES)"
            )
    if "scheme" in nonlinear:
        nl["scheme"] = str(nonlinear["scheme"])
        if nl["scheme"] not in ("newton", "fixed_point"):
            raise ConfigError(
                "homogenization.nonlinear.scheme: 'newton' or 'fixed_point' (the fixed point "
                "of a reference medium, accelerated)"
            )
    if "acceleration" in nonlinear:
        # (the depth of Anderson's acceleration of the fixed point)
        nl["acceleration"] = _natural("homogenization.nonlinear.acceleration",
                                      nonlinear["acceleration"])  # fmt: skip
    if _given(nonlinear.get("microdamage")):
        nl["microdamage"] = _microdamage(
            "homogenization.nonlinear.microdamage", nonlinear["microdamage"]
        )
    if nonlinear.get("contact") not in (None, False):
        nl["contact"] = _contact("homogenization.nonlinear.contact", nonlinear["contact"])
        if not paths:
            raise ConfigError(
                "homogenization.nonlinear.contact: the walls of the pores touch along the "
                "loading paths (homogenization.paths)"
            )
        # walls that close move far: finite strains, unless the configuration says otherwise
        nl.setdefault("kinematics", "finite")
    if nonlinear.get("interfaces") not in (None, False):
        name = "homogenization.nonlinear.interfaces"
        nl["interfaces"] = _interfaces(name, nonlinear["interfaces"])
        if not paths:
            raise ConfigError(
                f"{name}: the interfaces debond along the loading paths (homogenization.paths)"
            )
        if "contact" in nl:
            raise ConfigError(
                f"{name}: the interfaces of the phases, or the contact of the walls of the "
                "pores (homogenization.nonlinear.contact), not both"
            )
    if paths and not ({"periodic", "kubc", "antipodal"} & set(bcs)):
        raise ConfigError(
            "homogenization.paths: loading paths are solved under periodic, antipodal or kubc "
            "conditions"
        )
    device = str(data.get("device", "cpu"))
    if device not in DEVICES:
        raise ConfigError(f"homogenization.device: one of {list(DEVICES)} (the FFT solver)")
    ntfa = _ntfa(data.get("ntfa"), paths, base)
    mean_temperature = _float("homogenization.mean_temperature",
                              data.get("mean_temperature", 300.0))  # fmt: skip
    if not mean_temperature > 0.0:
        raise ConfigError("homogenization.mean_temperature: an absolute temperature (K)")
    spectra = {}
    for key in ("frequencies", "wavelengths"):
        values = data.get(key)
        asked = [p for p, entry in TABLE.items() if p in props and key in entry.options]
        if values is not None:
            values = [values] if np.isscalar(values) else values
            values = _floats(f"homogenization.{key}", values)
            if not values or min(values) <= 0.0:
                raise ConfigError(f"homogenization.{key}: positive values")
        elif asked:
            raise ConfigError(f"homogenization.{key}: those of the properties {asked}")
        spectra[key] = values
    spectra["applied_fields"] = _applied_fields(data.get("applied_fields"), props)
    spectra["specimen"] = _specimen(data.get("specimen"), props)
    fracture = data.get("fracture") if _given(data.get("fracture")) else None
    if fracture is not None:
        from morphogen.fracture.phasefield import (
            PhaseField,
            PhaseFieldProblem,
            staggered_options,
        )

        if not isinstance(fracture, dict):
            raise ConfigError("homogenization.fracture: a mapping (toughness, length, ...)")
        solver_keys = {"staggered_tol", "max_staggered", "tol", "acceleration"}
        options = {k: v for k, v in fracture.items() if k in solver_keys}
        options = _numbers("homogenization.fracture", options, PhaseFieldProblem)
        fracture = {k: v for k, v in fracture.items() if k not in solver_keys}
        if not 0.0 < options.get("tol", 1e-7) < 1.0:
            raise ConfigError("homogenization.fracture.tol: a number in (0, 1)")
        try:
            PhaseField.from_config(fracture)
            staggered_options(**{k: v for k, v in options.items() if k != "tol"})
        except (ValueError, TypeError) as exc:
            raise ConfigError(f"homogenization.fracture: {exc}") from None
        fracture |= options
        if not paths:
            raise ConfigError(
                "homogenization.fracture: the loading paths along which the samples break "
                "(homogenization.paths)"
            )
    fluid = data.get("fluid_bulk_modulus")
    if fluid is not None:
        fluid = _float("homogenization.fluid_bulk_modulus", fluid)
        if not fluid > 0.0:
            raise ConfigError("homogenization.fluid_bulk_modulus: a positive bulk modulus")
        if "poroelastic" not in props:
            raise ConfigError(
                "homogenization.fluid_bulk_modulus: that of the property 'poroelastic'"
            )
    if "poroelastic" in props:
        if not any(m.void for m in materials.values()):
            raise ConfigError(
                "homogenization.properties: 'poroelastic' needs pores (a material 'void')"
            )
    flows = [p for p in props if PHYSICS[p] == "flow"]
    if flows and not any(m.void for m in materials.values()):
        raise ConfigError(
            f"homogenization.properties: {flows} need pores (a material 'void'): the fluid "
            "flows through them"
        )
    if "swelling" in props and not any(m.swelling is not None for m in materials.values()):
        raise ConfigError(
            "homogenization.properties: 'swelling' needs the swelling of a material "
            "(materials: {phase: {swelling: ...}})"
        )
    return HomogenizationSpec(
        materials=materials,
        method=method,
        boundary_conditions=bcs,
        properties=props,
        solver=solver,
        tolerance=tol,
        max_iterations=maxiter,
        fields=_switch("homogenization.fields", data),
        loadings=loadings,
        paths=paths,
        nonlinear=nl,
        device=device,
        ntfa=ntfa,
        mean_temperature=mean_temperature,
        fracture=fracture,
        fluid_bulk_modulus=fluid,
        integration=_integration("homogenization.integration", data)
        if data.get("integration") is not None
        else None,
        fatigue=_fatigue(data.get("fatigue"), paths, materials),
        beremin=_beremin(data.get("beremin"), paths),
        plane=_plane_hypothesis(data.get("plane")),
        misaligned=_misaligned(_switch("homogenization.misaligned", data), props),
        sound=_sound(data.get("sound"), props, materials, units, domain_unit),
        strength=_strength(data.get("strength"), props, materials),
        collapse=_collapse(data.get("collapse"), props, materials),
        buckling=_buckling(data.get("buckling"), props, materials),
        panel=_panel(data.get("panel"), props, materials),
        levels=_levels(data.get("levels"), method),
        micromagnetics=_micromagnetics(data.get("micromagnetics"), props, materials, domain_unit),
        library=record,
        **spectra,
    )


def _micromagnetics(value, properties, materials, domain_unit: str = "") -> dict | None:
    """``homogenization.micromagnetics``: the options of the property 'hysteresis' (its
    applied ``fields`` or the ``amplitude`` and ``steps`` of its loop, its ``direction``,
    the ``coupling`` of the grains, the ``demagnetizing`` tensor of the specimen, the
    ``length_unit`` of the image, by default that of the domain...:
    :func:`~morphogen.homogenization.micromagnetics.micromagnetic_options`), and the
    ferromagnetic phases it needs."""
    from morphogen.homogenization.micromagnetics import micromagnetic_options

    wanted = [p for p in ("hysteresis", "reversal_curves") if p in properties]
    if not wanted:
        if _given(value):
            raise ConfigError("homogenization.micromagnetics: the options of the properties "
                              "'hysteresis' and 'reversal_curves'")  # fmt: skip
        return None
    if not any(not m.void and m.ferromagnet is not None for m in materials.values()):
        raise ConfigError(f"homogenization.properties: '{wanted[0]}' needs a ferromagnetic "
                          "phase (materials: {phase: {ferromagnet: {saturation, exchange, "
                          "anisotropy}}})")  # fmt: skip
    if not isinstance(value, dict):
        raise ConfigError("homogenization.micromagnetics: the options of the loop of the "
                          f"property '{wanted[0]}' (at least its 'amplitude' or its "
                          "'fields', A/m)")  # fmt: skip
    if "reversal_curves" in wanted and ("fields" in value or "amplitude" not in value):
        raise ConfigError("homogenization.micromagnetics: the property 'reversal_curves' "
                          "takes the 'amplitude' and the 'steps' of a regular grid, not "
                          "'fields'")  # fmt: skip
    value = dict(value)
    unit = _unit_given(value, "homogenization.micromagnetics.length_unit", domain_unit, None)
    if unit is not None:
        value["length_unit"] = unit
    try:
        micromagnetic_options(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"homogenization.{exc}") from None
    return value


def _levels(value, method: str) -> dict:
    """The options of the homogenization of a hierarchy level by level
    (``homogenization.levels``): ``shape``, the voxels along the cell of each level (one
    value, or one per level from the first; 32 by default), ``depth``, the deepest
    level homogenized (all by default), and for a hierarchy of lattices of struts
    ``buckling``, the stress at which each level buckles under a compression along z
    (:func:`~morphogen.homogenization.hierarchy_buckling.level_buckling`, the struts of
    the last level of the material of phase 1), with the ``yield_stress`` of that
    material."""
    if not _given(value):
        return {}
    if method not in ("levels", "auto"):
        raise ConfigError("homogenization.levels: the options of the method 'levels'")
    if not isinstance(value, dict):
        raise ConfigError("homogenization.levels: a mapping (shape, depth, buckling, "
                          "yield_stress)")  # fmt: skip
    _check_keys("homogenization.levels", value,
                {"shape", "depth", "buckling", "yield_stress"}, set())  # fmt: skip
    value, out = _values(value), {}
    if "shape" in value:
        several = isinstance(value["shape"], (list, tuple))
        shapes = [_integer("homogenization.levels.shape", n)
                  for n in (value["shape"] if several else [value["shape"]])]  # fmt: skip
        if not shapes or min(shapes) < 4:
            raise ConfigError("homogenization.levels.shape: 4 voxels or more along a cell "
                              "(one value, or one per level)")  # fmt: skip
        out["shape"] = shapes if several else shapes[0]
    if "depth" in value:
        out["depth"] = _natural("homogenization.levels.depth", value["depth"])
    if "buckling" in value:
        out["buckling"] = _switch("homogenization.levels.buckling", value)
    if "yield_stress" in value:
        stress = _float("homogenization.levels.yield_stress", value["yield_stress"])
        if not (np.isfinite(stress) and stress > 0.0) or not out.get("buckling"):
            raise ConfigError("homogenization.levels.yield_stress: a positive stress, with "
                              "buckling: true")  # fmt: skip
        out["yield_stress"] = stress
    return out


def _applied_fields(value, properties) -> list | None:
    """``homogenization.applied_fields``: the applied mean magnetic fields of the
    properties :data:`~morphogen.homogenization.apparent.MAGNETIC`, magnitudes along x or
    vectors (each not zero; all along one axis for the magnetostriction and the
    stiffening in a field)."""
    asked = [p for p in MAGNETIC if p in properties]
    if not asked:
        if value is not None:
            raise ConfigError(f"homogenization.applied_fields: those of the properties "
                              f"{list(MAGNETIC)}")  # fmt: skip
        return None
    if value is None:
        raise ConfigError(f"homogenization.applied_fields: those of the properties {asked} "
                          "(magnitudes along x, or vectors)")  # fmt: skip
    try:
        fields = as_numbers(value, "homogenization.applied_fields")
    except ValueError:
        fields = np.full(1, np.nan)
    if fields.ndim == 0:
        fields = fields[None]
    if fields.ndim == 1:
        fields = np.outer(fields, [1.0, 0.0, 0.0])
    shaped = fields.ndim == 2 and fields.shape[1] == 3 and len(fields)
    if not shaped or not np.all(np.isfinite(fields)) or np.any(np.linalg.norm(fields, axis=1) == 0):
        raise ConfigError("homogenization.applied_fields: magnitudes along x or vectors of three "
                          "components, finite and not zero")  # fmt: skip
    if any(p in properties for p in ("magnetostriction", "field_stiffening")):
        from morphogen.homogenization.magnetoelastic import field_axis

        try:
            field_axis(fields)
        except ValueError as exc:
            raise ConfigError(f"homogenization.applied_fields: {exc}") from None
    return fields.tolist()


def _specimen(value, properties) -> str:
    """``homogenization.specimen``: that of the property 'magnetostriction', ``rod`` (along
    the field) or ``film`` (across it)."""
    from morphogen.homogenization.magnetoelastic import SPECIMENS

    if value is None:
        return "rod"
    if "magnetostriction" not in properties:
        raise ConfigError("homogenization.specimen: that of the property 'magnetostriction'")
    if value not in SPECIMENS:
        raise ConfigError(f"homogenization.specimen: one of {list(SPECIMENS)}, got {value!r}")
    return str(value)


def _misaligned(value: bool, properties) -> bool:
    """Whether the stiffness and the transport tensors of the ply of misaligned fibres are
    computed from those of its section (``homogenization.misaligned``), turned along the
    segments of its fibres."""
    if value and not set(TENSOR_PROPERTIES) & set(properties):
        raise ConfigError(
            "homogenization.misaligned: from the stiffness or the transport tensors of the "
            "section (properties: [stiffness, conductivity_tensor, ...])"
        )
    if value and "thermal_expansion" in properties and "stiffness" not in properties:
        raise ConfigError(
            "homogenization.misaligned: the thermal expansion of the ply from the stiffness "
            "of its section too (properties: [stiffness, thermal_expansion, ...])"
        )
    return value


def voxels_only(
    homog: HomogenizationSpec, rve=None, voxels: VoxelSpec | None = None, *, plane: bool = False
) -> list[str]:
    """What only the solvers of voxel images do among the options of a homogenization (and
    of the RVE study and voxels of its configuration): the reasons for which ``method:
    auto`` takes the FFT solver on voxels, the last resort, rather than finite elements
    on conforming meshes (``plane``: those of the plane, which give the permeability of
    their pores too)."""
    reasons = []
    if homog.device == "gpu":
        reasons.append("the GPU (device: gpu) runs the FFT solver")
    if plane:  # (the harmonic problems, the swelling...: voxels, or cells in space)
        voxel = [p for p in homog.properties if VoxelImage in TABLE[p].samples
                 and TriMesh not in TABLE[p].samples]  # fmt: skip
    else:
        families = ("coupled", "flow", "micromagnetic")
        voxel = [p for p in homog.properties if PHYSICS[p] in families]
    if voxel:
        reasons.append(f"the properties {voxel} are solved on voxel images")
    if homog.fracture is not None:
        reasons.append("the phase-field fracture runs on voxel images")
    if homog.ntfa:
        reasons.append("the reduced models (ntfa) are those of voxel images")
    if rve is not None and rve.method == "windows":
        reasons.append("the window method solves its realization by FFT")
    if voxels is not None and voxels.section is not None:
        reasons.append("a planar study is a layer of voxels (voxels.section)")
    return reasons


def _check_levels(homog: HomogenizationSpec, model, domain: Domain) -> None:
    """The method of a hierarchy (``auto``: level by level) and what the method 'levels'
    computes: the tensors of :data:`~morphogen.homogenization.hierarchy.LEVEL_TENSORS`
    under periodic conditions, from the levels of a model ``hierarchy`` in a periodic
    domain."""
    from morphogen.homogenization.hierarchy import LEVEL_TENSORS

    hierarchy = getattr(model, "name", None) == "hierarchy"
    if homog.method == "auto" and hierarchy:
        homog.method = "levels"
    if homog.method != "levels":
        return
    if not hierarchy:
        raise ConfigError("homogenization.method 'levels': the levels of a model 'hierarchy'")
    others = [p for p in homog.properties if p not in LEVEL_TENSORS]
    if others or not homog.properties:
        raise ConfigError(
            f"homogenization.method 'levels': the tensors {list(LEVEL_TENSORS)} of each "
            f"level (not {others})"
        )
    if homog.boundary_conditions != ["periodic"]:
        raise ConfigError("homogenization.method 'levels': periodic conditions")
    if homog.loadings or homog.paths:
        raise ConfigError("homogenization.method 'levels': the linear tensors of the levels, "
                          "without loadings or paths")  # fmt: skip
    if not domain.periodic:
        raise ConfigError("homogenization.method 'levels': a periodic domain (its first "
                          "level a periodic cell)")  # fmt: skip


def _check_samples(homog: HomogenizationSpec, plane: bool) -> None:
    """Refuse the properties that the samples of the method do not give, and the boundary
    conditions that the meshes of the plane do not take (``plane``: the meshes are those)."""
    kind, named = {
        "fft": (VoxelImage, "voxel images (method: fft)"),
        "xfem": (LevelSetSample, "level sets (method: xfem)"),
    }.get(homog.method, (TetMesh, "the meshes of cells in space (method: fe)"))
    if plane and kind is TetMesh:
        kind, named = TriMesh, "the meshes of the plane (mesh.plane: true)"
    other = [p for p in homog.properties if kind not in TABLE[p].samples]
    if other:
        raise ConfigError(f"homogenization.properties: {other}: not computed on {named}")
    if kind is TriMesh:
        other = [bc for bc in homog.boundary_conditions if bc not in PLANE_CONDITIONS]
        if not (homog.properties or homog.loadings):  # (the loading paths skip these)
            other = [bc for bc in other if bc != "antipodal"]
        if other:
            raise ConfigError(
                f"mesh.plane: the meshes of the plane do not take the {', '.join(other)} "
                f"conditions, but {', '.join(PLANE_CONDITIONS)} (mesh.plane: false for tetrahedra)"
            )


def _check_method(
    homog: HomogenizationSpec,
    mesh: MeshSpec | None,
    *,
    rve=None,
    voxels: VoxelSpec | None = None,
    domain: Domain | None = None,
    plane: bool = False,
) -> MeshSpec | None:
    """Resolve ``method: auto``: finite elements on conforming meshes (exact where the
    model knows its geometry), with the mesh of :func:`default_mesh` when the
    configuration describes none; the FFT solver on voxels only for what only it does
    (:func:`voxels_only`) or without a conforming mesher (MMG). Check that the boundary
    conditions suit the method; return the mesh (``plane``: the meshes are those of the
    plane)."""
    from morphogen.homogenization.apparent import PLANE_FLOW

    if homog.method == "auto":
        reasons = voxels_only(homog, rve, voxels, plane=plane)
        if not reasons:
            from morphogen.mesh.conforming import has_mmg

            if not has_mmg():
                import warnings

                warnings.warn(
                    "homogenization: no conforming mesher here (MMG: pip install pymmg); the "
                    "FFT solver on voxels instead of finite elements",
                    stacklevel=3,
                )
                reasons.append("no conforming mesher (MMG)")
        homog.method = "fft" if reasons else "fe"
        if homog.method == "fe" and mesh is None and domain is not None:
            mesh = default_mesh(domain, voxels)
    if homog.method == "fe" and mesh is None:
        raise ConfigError(
            "homogenization.method 'fe': describe the conforming meshes in a 'mesh' section "
            "(at least the element size)"
        )
    if homog.method == "fe" and homog.device == "gpu":
        raise ConfigError(
            "homogenization.device 'gpu': the GPU runs the FFT solver (method: fft); finite "
            "elements run on the CPU"
        )
    coupled = [p for p in homog.properties if PHYSICS[p] == "coupled"]
    if homog.method != "fft" and coupled:
        raise ConfigError(
            f"homogenization.properties: the coupled problems {coupled} are solved on voxel "
            "images (method: fft, periodic conditions)"
        )
    domains = [p for p in homog.properties if PHYSICS[p] == "micromagnetic"]
    if homog.method != "fft" and domains:
        raise ConfigError(
            f"homogenization.properties: {domains} is computed on voxel images (method: fft, "
            "periodic conditions): the magnetic domains of micromagnetics"
        )
    curves = [p for p in homog.properties if PHYSICS[p] == "magnetic_curve"]
    if homog.method == "fft" and curves:
        raise ConfigError(
            f"homogenization.properties: {curves} is solved by the finite elements of the mesh "
            "of the whole cell (method: fe or auto, a 'mesh' section)"
        )
    harmonic = [p for p in homog.properties if PHYSICS[p] == "harmonic"]
    if homog.method == "fe" and harmonic and plane:
        raise ConfigError(
            f"homogenization.properties: the harmonic problems {harmonic} are solved on voxel "
            "images and on the tetrahedral meshes of cells in space, not on the meshes of the "
            "plane (mesh.plane: false, or method: fft)"
        )
    flows = [p for p in homog.properties if PHYSICS[p] == "flow"
             and not (homog.method == "fe" and p in PLANE_FLOW)]  # fmt: skip
    if homog.method != "fft" and flows:
        raise ConfigError(
            f"homogenization.properties: the flows through the pores {flows} are solved on "
            "voxel images (method: fft, periodic conditions), the permeability on the "
            "conforming meshes too (method: fe)"
        )
    for prop in (p for p in homog.properties if PHYSICS[p] == "plate"):
        if homog.method != "fe":
            raise ConfigError(
                f"homogenization.properties: '{prop}' is solved by the finite elements of the "
                "cell of the plate (method: fe, a 'mesh' section)"
            )
        if plane:
            raise ConfigError(
                f"homogenization.properties: '{prop}' needs the tetrahedra of the cell of the "
                "plate through its thickness: its layers over the mesh of the plane "
                "(mesh.plate) or a mesh of the box in space (mesh.plane: false)"
            )
        if prop == "plate_bowing":
            solid = [m for m in homog.materials.values() if not m.void]
            conduct = all(m.conductivity is not None or m.conductivities is not None
                          for m in solid)  # fmt: skip
            if not conduct or not any(m.expansion is not None for m in solid):
                raise ConfigError(
                    "homogenization.properties: 'plate_bowing': the temperature across the "
                    "plate (the conductivity of each solid phase) expands its phases (the "
                    "expansion of some)"
                )
        if prop in ("plate_permeance", "plate_inertance"):
            if mesh is None or mesh.plate is None:
                raise ConfigError(
                    f"homogenization.properties: '{prop}' is the flow through the holes of "
                    "the cell of a plate stacked over the mesh of its plane (mesh.plate)"
                )
            if not any(m.void for m in homog.materials.values()):
                raise ConfigError(
                    f"homogenization.properties: '{prop}': the holes of the plate are its "
                    "void phases (homogenization.materials: void: true)"
                )
            _, phases = mesh.plate_layers(0.0)
            for k, phase in enumerate(phases):
                if phase is None or isinstance(phase, dict):
                    continue  # (the phases of the plane: their holes known with the mesh)
                material = homog.materials.get(phase)
                if material is not None and not material.void:
                    raise ConfigError(
                        f"mesh.plate: the layer {k} of the solid phase {phase} stops the flow "
                        f"of '{prop}' (its layers: of the plane, or of a void phase)"
                    )
    _check_samples(homog, plane)
    if homog.fracture is not None and homog.method != "fft":
        raise ConfigError(
            "homogenization.fracture: the phase-field method runs on voxel images (method: "
            "fft, periodic conditions)"
        )
    if homog.nonlinear.get("contact") is not None:
        name = "homogenization.nonlinear.contact"
        if homog.method != "fe":
            raise ConfigError(
                f"{name}: the walls of the pores are the free faces of a conforming mesh "
                "(method: fe, with a 'mesh' section)"
            )
        if not homog.porous:
            raise ConfigError(
                f"{name}: the walls of the pores of a porous medium (a void material)"
            )
        if mesh.phases == "all":
            raise ConfigError(
                f"{name}: the mesh of the solid alone (mesh.phases: auto, solid or matrix)"
            )
        if homog.solver not in ("auto", "direct"):
            raise ConfigError(f"{name}: the tangent of the contacts is factorized (solver: direct)")
    if homog.fatigue is not None and homog.method == "xfem":
        raise ConfigError(
            "homogenization.fatigue: the fields of the phases of a mesh or of an image "
            "(method: fe or fft)"
        )
    if homog.beremin is not None and homog.method == "xfem":
        raise ConfigError(
            "homogenization.beremin: the fields of the phases of a mesh or of an image "
            "(method: fe or fft)"
        )
    if homog.nonlinear.get("interfaces") is not None:
        name = "homogenization.nonlinear.interfaces"
        if homog.method != "fe":
            raise ConfigError(
                f"{name}: the interfaces of the phases are the faces of a conforming mesh "
                "(method: fe, with a 'mesh' section)"
            )
        if homog.solver not in ("auto", "direct"):
            raise ConfigError(
                f"{name}: the tangent of the interfaces is factorized (solver: direct)"
            )
    if homog.method in ("fft", "xfem"):
        other = [b for b in homog.boundary_conditions if b != "periodic"]
        if other:
            solver = "FFT solver" if homog.method == "fft" else "XFEM solver of level sets"
            raise ConfigError(
                f"homogenization: {other} conditions need finite elements on conforming "
                f"meshes (method: fe, with a 'mesh' section); the {solver} is periodic"
            )
    if homog.method == "xfem":
        if homog.device == "gpu":
            raise ConfigError("homogenization.device 'gpu': the GPU runs the FFT solver")
        if "integration" in homog.nonlinear or homog.integration is not None:
            raise ConfigError(
                "homogenization.integration: an option of the finite elements of a mesh "
                "(method: fe) and of the voxels of the loading paths (method: fft)"
            )
        if homog.ntfa:
            raise ConfigError("homogenization.ntfa: a reduced model of voxel images (method: fft)")
    for entry in (TABLE[p] for p in homog.properties):  # (among the conditions of the samples)
        if not entry.given(homog.boundary_conditions):
            raise ConfigError(f"homogenization.properties: {entry.name}: computed under "
                              f"{entry.conditions_in_words} (boundary_conditions)")  # fmt: skip
    return mesh
