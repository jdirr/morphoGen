"""A configuration read, checked and made into its :class:`~morphogen.config.RunConfig`."""

from __future__ import annotations

import logging

from morphogen.analysis.measures import MEASURES
from morphogen.config._checks import (
    ConfigError,
    _check_keys,
    _list_of,
    _mapping,
    _positive_int,
    _unit_given,
)
from morphogen.config._exports import _outputs
from morphogen.config._files import _model_paths, _read_source
from morphogen.config._meshes import _check_plane, _mesh, _meshes_of_the_plane, _voxels
from morphogen.config._processes import _coextrusion, _diffusion, _printability, _strand_mechanics
from morphogen.config._properties import _check_levels, _check_method, _homogenization
from morphogen.config._specs import OutputSpec, RunConfig
from morphogen.config._studies import _rve
from morphogen.config._views import _visualization
from morphogen.domain import Domain
from morphogen.models.base import get_model, model_from_config
from morphogen.units import SYMBOLS, known_unit, length_unit

log = logging.getLogger("morphogen")


def _model_units(model, domain_unit: str):
    """The model of a configuration with the ``length_unit`` that it leaves out (the metres
    per unit of its box): that of the domain, else a millimetre; the models that it holds
    likewise."""
    if isinstance(model, (list, tuple)):
        return [_model_units(item, domain_unit) for item in model]
    if not isinstance(model, dict):
        return model
    out = {key: _model_units(value, domain_unit) for key, value in model.items()}
    try:
        parameters = get_model(str(model.get("type"))).__dataclass_fields__
    except ValueError:
        return out
    if "length_unit" in parameters and out.get("length_unit") is None:
        out["length_unit"] = length_unit(_unit_given(out, "model.length_unit", domain_unit, "mm"))
    return out


def _one_unit(outputs: OutputSpec, printability: dict | None, domain: Domain) -> None:
    """A warning when the files of the parts of a run are in several units: those of the
    options ``outputs.surface.unit`` and ``printability.unit`` for the surfaces and the part
    made printable, that of the domain (else mm) for the struts and the toolpath. The limits of
    a process need a unit that is known."""
    own = domain.unit or "mm"
    if printability is not None and printability.get("process") is not None:
        unit = printability.get("unit") or own
        if known_unit(unit) is None:
            raise ConfigError(f"printability.unit: one of {', '.join(SYMBOLS)}, for the limits of "
                              f"a process, got {unit!r} (default: domain.unit)")  # fmt: skip
    files = {}
    if set(outputs.surface) - {"stl"}:
        files["outputs.surface"] = outputs.surface_unit
    if outputs.beams:
        files["outputs.beams"] = own
    if outputs.toolpath is not None:
        files["outputs.toolpath"] = own
    if printability is not None and printability.get("fixes"):
        files["printability.fixes"] = printability.get("unit") or own
    if len({known_unit(unit) for unit in files.values()}) > 1:
        log.warning("the files of this run are in several units (%s): domain.unit gives one to all",
                    ", ".join(f"{name} in {unit}" for name, unit in files.items()))  # fmt: skip


def _model_phases(model) -> dict[int, str]:
    """The phases of the realizations of a model (those of an orientation map: its file)."""
    try:
        return model.active_phases()
    except (ValueError, OSError) as exc:
        raise ConfigError(f"model {model.name}: {exc}") from None


def load_config(source, *, base_dir=None) -> RunConfig:
    """Validate a configuration given as a file path or a mapping."""
    data, base = _read_source(source, base_dir, "model")
    allowed = {
        "model",
        "domain",
        "seed",
        "realizations",
        "voxels",
        "outputs",
        "analysis",
        "rve",
        "homogenization",
        "diffusion",
        "mesh",
        "visualization",
        "threads",
        "version",
        "printability",
        "strand_mechanics",
        "coextrusion",
    }
    _check_keys("configuration", data, allowed, {"model"})
    dom = data.get("domain")
    domain_unit = dom.get("unit", "") if isinstance(dom, dict) else ""
    try:
        model = model_from_config(_model_units(_model_paths(data["model"], base), domain_unit))
    except ValueError as exc:
        text = str(exc)
        raise ConfigError(text if text.startswith("model") else f"model: {text}") from None
    homog = None
    if data.get("homogenization") is not None:
        homog = _homogenization(data["homogenization"], base, domain_unit)
    rve = _rve(data["rve"], homog) if data.get("rve") is not None else None
    for count in ("n_cells", "number"):
        if rve is not None and getattr(model, count, None) is not None:
            raise ConfigError(
                f"model.{count}: RVE studies compare samples of different sizes and need "
                "a density (intensity or volume_fraction); a fixed count would change "
                "the microstructure with the sample size"
            )
    dom = _mapping("domain", data.get("domain"))
    _check_keys("domain", dom, {"size", "origin", "periodic", "unit"})
    if rve is not None:
        if "size" in dom:
            raise ConfigError("domain.size: not used by RVE studies (see rve.sizes / rve.size)")
        dom["size"] = rve.sizes[0] if rve.method == "ensemble" else rve.size
    elif "size" not in dom:
        raise ConfigError("domain: 'size' is required")
    try:
        domain = Domain.from_dict(dom)
    except ValueError as exc:
        raise ConfigError(str(exc)) from None
    if rve is not None and rve.shifts > 1 and not domain.periodic:
        raise ConfigError(
            "rve.shifts: the shifted tilings wrap around the realization, a periodic one "
            "(domain.periodic: true)"
        )
    seed = data.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or seed < 0):
        raise ConfigError(f"seed: expected a non-negative integer, got {seed!r}")
    voxels = _voxels(data["voxels"]) if data.get("voxels") is not None else None
    diffusion = _diffusion(data["diffusion"]) if data.get("diffusion") is not None else None
    if diffusion is not None:
        if voxels is None:
            raise ConfigError("diffusion: give the voxel grid (voxels section)")
        missing = sorted(set(_model_phases(model)) - set(diffusion.diffusivity))
        if missing:
            raise ConfigError(f"diffusion.phases: no properties for phase(s) {missing}")
    mesh = _mesh(data["mesh"]) if data.get("mesh") is not None else None
    printability = _printability(data.get("printability"))
    if printability is not None and printability.get("process") is None and voxels is None:
        raise ConfigError("printability: give the voxel grid (voxels section), or a process")
    strand = _strand_mechanics(data.get("strand_mechanics"), model)
    coextrusion = _coextrusion(data.get("coextrusion"), model, domain)
    outputs = _outputs(data.get("outputs") or {}, base, domain_unit)
    _one_unit(outputs, printability, domain)
    from morphogen.morphology.measures import EXACT_MEASURES

    analysis = _list_of("analysis", data.get("analysis"), {**MEASURES, **EXACT_MEASURES})
    if homog is not None:
        _check_levels(homog, model, domain)
        mesh = _check_method(homog, mesh, rve=rve, voxels=voxels, domain=domain,
                             plane=_meshes_of_the_plane(mesh, model))  # fmt: skip
    if mesh is not None and mesh.order is None:
        # quadratic elements for the finite element analyses: linear tetrahedra are stiff,
        # and lock under isochoric plastic flow; a mesh that is only written stays linear
        analysed = homog is not None and homog.method == "fe"
        mesh.order = 2 if analysed else 1
        if mesh.curved and mesh.order == 1:
            raise ConfigError("mesh.curved: the edges of 10-node elements (mesh.order: 2)")
    if homog is not None:
        if homog.method == "xfem":
            if not model.has_level_set:
                raise ConfigError(
                    f"homogenization.method 'xfem': one level set does not describe the model "
                    f"{model.name} (tessellations, more phases than two: method fe or fft)"
                )
            if not domain.periodic:
                raise ConfigError(
                    "homogenization.method 'xfem': a periodic domain (domain.periodic: true)"
                )
        if rve is not None and rve.method == "windows" and homog.method != "fft":
            raise ConfigError(
                "rve: the window method solves its realization by the FFT solver "
                "(homogenization.method: fft, periodic conditions)"
            )
        phases = _model_phases(model)
        missing = sorted(set(phases) - set(homog.materials))
        if missing:
            raise ConfigError(
                f"homogenization.materials: no material for phase(s) {missing} of model "
                f"{model.name} ({', '.join(f'{p}: {phases[p]}' for p in missing)})"
            )
    viz = None
    if data.get("visualization") is not None:
        viz = _visualization(data["visualization"], homog)
        if viz.shows("mesh") and mesh is None:
            raise ConfigError("visualization: the views of the mesh need the 'mesh' section")
        if viz.shows("image", "labels") and voxels is None:
            raise ConfigError("visualization: the views of the image need the 'voxels' section")
        if rve is not None and rve.method == "windows":
            raise ConfigError("visualization: the realizations of batches and ensemble studies")
    if outputs.conforming_mesh and mesh is None:
        raise ConfigError("outputs.conforming_mesh: give the 'mesh' section (element size...)")
    plates = {"plate_stiffness", "plate_shear"} & set(homog.properties if homog else ())
    if outputs.shell_section and not plates:
        raise ConfigError(
            "outputs.shell_section: the section of a homogenized plate "
            "(homogenization.properties: plate_stiffness or plate_shear)"
        )
    if (
        homog is not None
        and homog.plane is not None
        and (homog.method != "fe" or mesh is None or not _meshes_of_the_plane(mesh, model))
    ):
        raise ConfigError(
            "homogenization.plane: the elastic problems of the meshes of the plane (method: fe, "
            "a 'mesh' section, mesh.plane true, or auto for the seeds of the plane)"
        )
    if (
        homog is not None
        and homog.misaligned
        and (homog.method != "fe" or mesh is None or not _meshes_of_the_plane(mesh, model))
    ):
        raise ConfigError(
            "homogenization.misaligned: the stiffness of the sections of the plane (method: "
            "fe, a 'mesh' section, mesh.plane: true), the fibres along z"
        )
    if mesh is not None and mesh.plane and mesh.plate is None:
        _check_plane(mesh, homog, outputs, viz)
    if mesh is not None and viz is not None and _meshes_of_the_plane(mesh, model):
        for view in viz.figures:  # the triangles drawn by matplotlib, not VTK
            if view.group in ("mesh", "result", "path"):
                view.vtk = False
    if outputs.neper and not model.meshed_by_grains:
        raise ConfigError("outputs.neper: Voronoi and Laguerre tessellations only")
    if outputs.damask and not (model.oriented or any(
            getattr(m, "crystal_orientations", False)
            for m in (model, getattr(model, "grains", None)))):  # fmt: skip
        raise ConfigError(
            "outputs.damask: a model whose grains have orientations (the tessellations with "
            "crystal_orientations: true, the EBSD maps, the transformed grains of steels...)"
        )
    if outputs.damask and getattr(model, "grain_boundary_phase", None) is not None:
        raise ConfigError("outputs.damask: grains only, no phase between them")
    if outputs.amitex is not None:
        if homog is None:
            raise ConfigError("outputs.amitex: give the materials (homogenization section)")
        if homog.nonlinear.get("kinematics", "small") == "finite" and not homog.paths:
            raise ConfigError(
                "outputs.amitex in finite strains: the runs of AMITEX are the loading paths "
                "(homogenization.paths)"
            )
    if outputs.code_aster is not None:
        if mesh is None:
            raise ConfigError("outputs.code_aster: give the 'mesh' section (element size...)")
        if homog is None:
            raise ConfigError("outputs.code_aster: give the materials (homogenization section)")
    if outputs.openfoam is not None:
        if outputs.openfoam.get("sample") == "mesh" and mesh is None:
            raise ConfigError("outputs.openfoam.sample mesh: give the 'mesh' section")
        if outputs.openfoam.get("sample") != "mesh" and voxels is None:
            raise ConfigError("outputs.openfoam: give the 'voxels' section (or sample: mesh)")
    if outputs.periodic_equations and not domain.periodic:
        raise ConfigError("outputs.periodic_equations: a periodic domain")
    if outputs.periodic_equations and not (outputs.conforming_mesh or outputs.mesh):
        raise ConfigError(
            "outputs.periodic_equations: the equations refer to the nodes of a mesh written "
            "by outputs.conforming_mesh or outputs.mesh"
        )
    if mesh is not None and mesh.grains and not model.meshed_by_grains:
        what = (
            "are mapped by an anisotropy (voxelize them)"
            if hasattr(model, "boundary_thickness")
            and not getattr(getattr(model, "anisotropy", None), "is_identity", True)
            else "have a grain-boundary phase"
            if hasattr(model, "boundary_thickness")
            else ("are not tessellations")
        )
        raise ConfigError(f"mesh.grains: the realizations of model {model.name} {what}")
    measures = set(analysis) - set(EXACT_MEASURES)  # those on the implicit geometry: no voxels
    if rve is not None:
        measures |= {p for p in rve.properties if p in MEASURES}
    # without voxels, the volume fraction is measured on the conforming mesh
    from_mesh = {"volume_fraction"} if mesh is not None else set()
    needs_voxels = (
        outputs.needs_voxels
        or bool(measures - from_mesh)
        or (homog is not None and homog.method in ("fft", "xfem"))
        or (rve is not None and rve.method == "windows")
    )
    if voxels is not None and voxels.section is not None:
        if homog is not None and homog.method == "xfem":
            raise ConfigError(
                "voxels.section: the extended finite elements cut the grid of the volume "
                "(method: fft for a planar section)"
            )
        if rve is not None and rve.method == "windows":
            raise ConfigError("voxels.section: the window method takes its windows in the volume")
    if needs_voxels and voxels is None:
        raise ConfigError(
            "voxels: required to write images or voxel meshes, for morphological "
            "measurements and window studies, by the FFT solver and (the grid) by the "
            "extended finite elements"
        )
    if rve is not None and voxels is not None and voxels.voxel_size is None:
        raise ConfigError("voxels: RVE studies need 'voxel_size' (same resolution at all sizes)")
    threads = data.get("threads")
    if threads is not None:
        threads = _positive_int("threads", threads)
    cfg = RunConfig(
        model=model,
        domain=domain,
        seed=seed,
        realizations=_positive_int("realizations", data.get("realizations", 1)),
        voxels=voxels,
        mesh=mesh,
        outputs=outputs,
        analysis=analysis,
        rve=rve,
        homogenization=homog,
        diffusion=diffusion,
        visualization=viz,
        threads=threads,
        source=data,
        printability=printability,
        strand_mechanics=strand,
        coextrusion=coextrusion,
    )
    cfg.base = base
    return cfg
