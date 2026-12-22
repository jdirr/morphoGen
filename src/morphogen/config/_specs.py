"""What a configuration holds: a class per section, the formats and the options."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from morphogen.domain import Domain
from morphogen.homogenization._properties import TABLE
from morphogen.homogenization.apparent import (
    PROPERTIES,
)
from morphogen.homogenization.materials import Material
from morphogen.models.base import Model
from morphogen.rve.study import TENSOR_PROPERTIES

SURFACE_FORMATS = ("stl", "3mf", "step", "3dm")

MESH_FORMATS = ("inp", "msh", "vtu", "xdmf", "med", "mesh", "mail", "k", "ans")

HOMOGENIZATION_METHODS = ("auto", "fe", "fft", "xfem", "levels")

#: Formats of the tables of a run besides .csv (outputs.tables), of the figures and the
#: videos of the visualization section (the 3D views of VTK are bitmaps)
TABLE_FORMATS = ("csv", "txt", "xlsx")

FIGURE_FORMATS = ("png", "tif", "jpg", "svg", "pdf", "eps", "tex")

BITMAP_FORMATS = ("png", "tif", "jpg")

VIDEO_FORMATS = ("mp4", "gif", "frames")


@dataclass
class VoxelSpec:
    shape: int | tuple[int, int, int] | None = None
    voxel_size: float | None = None
    supersampling: int = 1
    #: the axis (0, 1, 2) normal to which the image of a run is one layer of voxels
    #: through the middle of the realization (``section: x``, ``y`` or ``z``): a planar
    #: study of a three-dimensional model
    section: int | None = None

    def kwargs(self) -> dict:
        return {"shape": self.shape, "voxel_size": self.voxel_size}

    def image(self, micro, supersampling: int = 1):
        """The voxel image of a realization: its volume, or the layer of its section."""
        extra = {"supersampling": supersampling} if supersampling > 1 else {}
        return self.layer(micro.voxelize(**self.kwargs(), **extra))

    def layer(self, image):
        """The layer of the section of an image of the volume (the image itself without
        a section)."""
        return image if self.section is None else image.layer(self.section)


@dataclass
class MeshSpec:
    """Conforming tetrahedral meshes of the realizations (see
    :func:`morphogen.mesh.conforming.conforming_mesh`). ``order``: None in a
    configuration that does not give it, then 2 (10-node tetrahedra) when the mesh is
    analysed by finite elements and 1 (4-node) when it is only written
    (:func:`load_config`). ``plane``: triangular meshes of the plane instead
    (:func:`morphogen.mesh.triangles.plane_mesh`: the exact columnar grains of a
    tessellation whose germs lie in one plane, the section of any other structure at the
    height ``z``, by default the middle of the box); None (``auto``): for those
    tessellations. ``plate``: the cell of a plate stacked over the mesh of the plane
    (:func:`morphogen.homogenization.plates.plate_cell`), its layers from the lower face of
    the box, each ``(thickness, divisions, phase)``: its thickness, the layers of elements
    across it and its phase, or None for the phases of the plane (the skins of a sandwich
    over its core: the plane meshed with all its phases)."""

    size: float
    min_size: float | None = None
    hausdorff: float | None = None
    gradation: float = 2.0
    background: float | None = None
    order: int | None = None
    curved: bool | None = None
    sharp_edges: bool | None = None
    phases: str = "auto"
    grains: bool | None = None
    min_feature: float | None = None
    cells: str = "whole"
    method: str = "auto"
    plane: bool | None = None
    z: float | None = None
    plate: tuple | None = None

    def plate_layers(self, z0: float = 0.0) -> tuple[list[float], list]:
        """The levels of the layers of elements of the cell of a plate from ``z0`` and the
        phase of each (None: those of the plane; a map of the phases of the plane)."""
        heights, phases = [float(z0)], []
        for thickness, divisions, phase in self.plate or ():
            start = heights[-1]
            heights.extend(start + thickness * (k + 1) / divisions for k in range(divisions))
            phases.extend([phase] * divisions)
        return heights, phases

    def on_plane(self, micro) -> bool:
        """Whether the mesh of a realization is a mesh of the plane: asked (``plane``), or
        by default the columnar grains of a tessellation whose germs lie in one plane and
        the maps of grains (the orientation maps of EBSD)."""
        if self.plane is not None:
            return bool(self.plane)
        from morphogen.mesh.triangles import lattice_map, planar_tessellation

        return planar_tessellation(micro) or lattice_map(micro)

    def plane_kwargs(self, porous=False, micro=None) -> dict:
        """Arguments of :func:`morphogen.mesh.triangles.plane_mesh` (``phases`` as for
        :meth:`kwargs`)."""
        full = self.kwargs(porous, micro)
        out = {k: full[k] for k in ("size", "min_size", "hausdorff", "gradation", "background",
                                    "order", "phases")}  # fmt: skip
        if self.z is not None:
            out["z"] = self.z
        if self.min_feature is not None:
            out["min_feature"] = self.min_feature
        if self.curved is not None:
            out["curved"] = self.curved
        return out

    def kwargs(self, porous=False, micro=None) -> dict:
        """Arguments of ``conforming_mesh``; ``phases='auto'`` leaves the voids out of the
        mesh (``porous``: the void phases, or True for a void phase 0;
        :func:`morphogen.mesh._phases.phases_to_mesh`), of the phases of the realization
        ``micro``, or of the phases 0 and 1 without it. A realization that is nothing but
        void is meshed: its properties are zero."""
        phases = self.phases
        if phases == "auto":
            from morphogen.mesh._phases import phases_to_mesh
            from morphogen.models.implicit import implicit_phases_of

            voids = {0} if porous is True else set(porous or ())
            present = {0, 1} if micro is None else set(implicit_phases_of(micro))
            phases = "all" if present <= voids else phases_to_mesh(present, voids)
        out = {
            "size": self.size,
            "min_size": self.min_size,
            "hausdorff": self.hausdorff,
            "gradation": self.gradation,
            "background": self.background,
            "order": 1 if self.order is None else self.order,
            "phases": phases,
            "cells": self.cells,
            "method": self.method,
        }
        if self.curved is not None:
            out["curved"] = self.curved
        if self.sharp_edges is not None:
            out["sharp_edges"] = self.sharp_edges
        if self.grains is not None:
            out["grains"] = self.grains
        if self.min_feature is not None:
            out["min_feature"] = self.min_feature
        return out


@dataclass
class OutputSpec:
    directory: Path = Path("morphogen_output")
    name: str = "sample"
    geometry: list[str] = field(default_factory=list)
    image: list[str] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)
    level_set: list[str] = field(default_factory=list)
    mesh: list[str] = field(default_factory=list)
    mesh_phases: list[int] | None = None
    conforming_mesh: list[str] = field(default_factory=list)
    periodic_pairs: bool = False
    periodic_equations: bool = False
    surface: list[str] = field(default_factory=list)
    #: the phases whose bodies the surfaces are ("all", or a list), or None (the phase 1
    #: of two phases, each phase but the last of more)
    surface_phases: list[int] | str | None = None
    #: the unit of the coordinates of 3MF and STEP files
    surface_unit: str = "millimeter"
    damask: bool = False
    neper: bool = False
    database: Path | None = None
    #: AMITEX_FFTP runs of the image (the options of morphogen.io.write_amitex), or None
    amitex: dict | None = None
    #: the study of Code_Aster of the conforming mesh (the options of
    #: morphogen.io.write_code_aster), or None
    code_aster: dict | None = None
    #: the case of OpenFOAM of the image or of the conforming mesh (the options of
    #: morphogen.io.write_openfoam, and ``sample``: "voxels" or "mesh"), or None
    openfoam: dict | None = None
    #: the tables of the run (results, homogenization, curves of the loading paths) in
    #: these formats too, besides .csv
    tables: list[str] = field(default_factory=list)
    #: the section of the homogenized plate of each realization for Abaqus (its stiffness,
    #: with plate_shear its transverse shear: morphogen.io.write_abaqus_section)
    shell_section: bool = False
    #: the struts of each realization as a 3MF beam lattice (unions of spherocylinders:
    #: morphogen.io.printing.write_part)
    beams: bool = False
    #: the toolpath of each realization as 3MF (the options of
    #: morphogen.printing.toolpaths.toolpath: process, layer, hatch, angle...; the process
    #: and the solid of the section printability by default), or None
    toolpath: dict | None = None

    @property
    def needs_voxels(self) -> bool:
        return bool(
            self.image
            or self.labels
            or self.mesh
            or self.surface
            or self.level_set
            or self.damask
            or self.amitex is not None
            or (self.openfoam is not None and self.openfoam.get("sample") != "mesh")
        )


#: Options of outputs.amitex (those of morphogen.io.write_amitex)
AMITEX_OPTIONS = ("fields", "tolerance", "elastic_only", "processes", "library")

#: Options of outputs.code_aster (those of morphogen.io.write_code_aster)
CODE_ASTER_OPTIONS = (
    "physics",
    "conditions",
    "mesh_format",
    "fields",
    "memory",
    "time_limit",
    "threads",
)

#: Options of outputs.openfoam (those of morphogen.io.write_openfoam, and the sample)
OPENFOAM_OPTIONS = (
    "sample",
    "kind",
    "phases",
    "axis",
    "lateral",
    "viscosity",
    "pressure_drop",
    "diffusivity",
    "difference",
    "iterations",
    "tolerance",
    "connected",
    "dual",
    "velocity",
    "convection",
)

#: Options of the nonlinear solver in configurations, and their names in the code
NONLINEAR_OPTIONS = {
    "tolerance": "newton_tol",
    "max_iterations": "max_newton",
    "max_cuts": "max_cuts",
    "kinematics": "kinematics",
    "integration": "integration",
    "tangent": "tangent",
    "scheme": "scheme",
    "acceleration": "acceleration",
    "contact": "contact",
    "interfaces": "interfaces",
    "microdamage": "microdamage",
}


@dataclass
class HomogenizationSpec:
    """Apparent properties computed on every realization: finite elements on its
    conforming mesh (``method: fe``) or FFT on its voxel image (``method: fft``); and
    loading paths followed in time with the nonlinear behaviours of the materials, by
    either method."""

    materials: dict[int, Material]
    method: str = "auto"
    boundary_conditions: list[str] = field(default_factory=lambda: ["periodic"])
    properties: list[str] = field(default_factory=lambda: ["bulk_modulus", "shear_modulus"])
    solver: str = "auto"
    tolerance: float = 1e-8
    max_iterations: int | None = None
    fields: bool = False
    loadings: dict = field(default_factory=dict)
    paths: dict = field(default_factory=dict)
    nonlinear: dict = field(default_factory=dict)
    device: str = "cpu"
    ntfa: dict = field(default_factory=dict)
    #: the mean absolute temperature of the thermoelectric coupling (K)
    mean_temperature: float = 300.0
    #: the angular frequencies of the harmonic properties, the wavelengths of the
    #: refractive index
    frequencies: list[float] | None = None
    wavelengths: list[float] | None = None
    #: the applied mean magnetic fields of the magnetization curve (magnitudes along x, or
    #: vectors), and of the magnetostriction and the stiffening in a field (along one axis)
    applied_fields: list | None = None
    #: the specimen of the magnetostriction: a long rod along the field, or a thin film
    #: across it
    specimen: str = "rod"
    #: the brittle fracture of the loading paths by the phase-field method (the
    #: parameters of morphogen.fracture.phasefield.PhaseField, and of its solver)
    fracture: dict | None = None
    #: the bulk modulus of the fluid of the pores, for the undrained response of the
    #: property 'poroelastic'
    fluid_bulk_modulus: float | None = None
    #: 'full', or 'bbar': the volume change of each element as its mean (10-node
    #: tetrahedra: the elastic problems and the loading paths; voxels: the loading paths)
    integration: str | None = None
    #: the fatigue of the points along a cycle of a loading path: its ``path``, the
    #: times of its ``cycle`` (None: the whole path), the ``criteria`` of the phases
    #: (mappings for morphogen.homogenization.fatigue.criterion_from_config) and whether
    #: one of them is in finite ``life`` (S–N curves in place of its limits)
    fatigue: dict | None = None
    #: the criterion of cleavage of Beremin along a loading path: its ``path`` and its
    #: ``criterion`` (a mapping for morphogen.homogenization.beremin.Beremin)
    beremin: dict | None = None
    #: the elastic problems of the meshes of the plane: 'generalized' (generalized plane
    #: strain, the default) or 'strain' (plane strain); morphogen.homogenization.plane
    plane: str | None = None
    #: the stiffness, the transport tensors and the thermal expansion of a ply of misaligned
    #: fibres from those of its section (the meshes of the plane of the unions of segments):
    #: turned along the segments of its fibres, the bounds of Voigt and Reuss and the
    #: average of layers of Backus (morphogen.homogenization.unidirectional:
    #: misaligned_stiffness, misaligned_conductivity, misaligned_expansion)
    misaligned: bool = False
    #: the plate as a panel between two rooms (the property 'plate_sound'): the options of
    #: morphogen.homogenization.plates.panel_sound (its units, its loss, the limit of its
    #: diffuse field in radians)
    sound: dict | None = None
    #: the elastic limits of the plate (the property 'plate_strength'): its criterion and
    #: the strengths of its phases (morphogen.homogenization.plate_strength.plate_strength)
    strength: dict | None = None
    #: the collapse of the plate (the property 'plate_collapse'): the strengths of its
    #: phases, perfectly plastic (morphogen.homogenization.plate_collapse.plate_collapse)
    collapse: dict | None = None
    #: the local buckling of the plate (the property 'plate_buckling'): its membrane forces,
    #: its changes of temperature and of content, its holds, and the path, points and modes
    #: of morphogen.homogenization.plate_buckling
    buckling: dict | None = None
    #: a panel of the plate (the property 'plate_panel'): its size and edges, the loading of
    #: its buckling and its modes (morphogen.homogenization.panels.panel_result)
    panel: dict | None = None
    #: the homogenization of a hierarchy level by level (method 'levels',
    #: morphogen.homogenization.hierarchy.homogenize_levels): the voxels along the cell of
    #: each level ('shape': one value, or one per level from the first) and the deepest
    #: level homogenized ('depth')
    levels: dict = field(default_factory=dict)
    #: the hysteresis loop of the magnetic domains (the property 'hysteresis'): the options
    #: of morphogen.homogenization.micromagnetics.micromagnetic_options (its fields, the
    #: exchange between grains, the shape of the specimen, the metres of a unit of length)
    micromagnetics: dict | None = None
    #: the materials of the library of materials of the phases (morphogen.library), for
    #: the record of the run: for each phase that takes one, its name, the units of its
    #: values and the material it gave
    library: dict = field(default_factory=dict)

    @property
    def porous(self) -> bool:
        return any(m.void for m in self.materials.values())

    @property
    def void_phases(self) -> set[int]:
        """The phases whose material is a void."""
        return {int(p) for p, m in self.materials.items() if m.void}

    def series(self) -> list[str]:
        """Names ``<property>.<bc>`` of the scalar apparent properties computed."""
        return [
            f"{p}.{bc}"
            for p in self.properties
            if p in PROPERTIES
            for bc in self.boundary_conditions
        ]

    def tensors(self) -> list[str]:
        """Names ``stiffness.<bc>`` of the stiffnesses computed (not under mixed
        conditions), whose mean and compliance per volume RVE studies give, then those
        ``conductivity_tensor.<bc>`` of the conductivities (their mean and resistivity) and
        of the tensors of the other transport phenomena (``permittivity_tensor.<bc>``...)."""
        return [
            f"{p}.{bc}"
            for p in TENSOR_PROPERTIES
            if p in self.properties
            for bc in self.boundary_conditions
            if bc in TABLE[p].conditions
        ]

    def options(self) -> dict:
        """The arguments of :func:`~morphogen.homogenization.apparent.homogenize`."""
        own = {name for entry in TABLE.values() for name in entry.options}
        return {
            "bcs": self.boundary_conditions,
            "properties": self.properties,
            "solver": self.solver,
            "tol": self.tolerance,
            "maxiter": self.max_iterations,
            "loadings": self.loadings,
            "paths": self.paths,
            "nonlinear": {NONLINEAR_OPTIONS[k]: v for k, v in self.nonlinear.items()},
            "device": self.device,
            "ntfa": self.ntfa or None,
            "fracture": self.fracture,
            "integration": self.integration,
            # the options of some properties only
            **{name: getattr(self, name) for name in sorted(own)},
        }


@dataclass
class RVESpec:
    method: str = "ensemble"
    sizes: list[float] = field(default_factory=list)
    realizations: list[int] = field(default_factory=list)
    size: float | None = None
    window_sizes: list[float] = field(default_factory=list)
    properties: list[str] = field(default_factory=lambda: ["volume_fraction"])
    relative_errors: list[float] = field(default_factory=lambda: [0.01, 0.05])
    n_realizations: list[int] = field(default_factory=lambda: [1, 10])
    gamma: float | None = None
    min_volume: float | None = None
    max_volume: float | None = None
    bootstrap: int = 1000
    weights: str = "none"
    #: the window method: the tilings per axis, shifted around the periodic realization
    shifts: int = 1


@dataclass
class DiffusionSpec:
    """Transient diffusion in the voxel image of each realization
    (:func:`morphogen.coupling.diffusion.transient_diffusion`): ``diffusivity``,
    ``solubility`` and ``consumption`` of each phase, the ``exposed`` faces held at the
    ``activity`` (a number, or a piecewise linear history ``(times, values)``), the
    ``initial`` activity, the output ``times``, the implicit Euler ``steps`` of each
    interval; ``fields``: the concentration fields at the times."""

    diffusivity: dict[int, float]
    solubility: dict[int, float]
    consumption: dict[int, float]
    exposed: tuple[str, ...] = ("x-", "x+")
    activity: float | tuple = 1.0
    initial: float = 0.0
    times: tuple[float, ...] = ()
    steps: int = 40
    fields: bool = False

    def boundary(self):
        if isinstance(self.activity, tuple):
            t, v = self.activity
            return lambda time: float(np.interp(time, t, v))
        return float(self.activity)


@dataclass
class ViewSpec:
    """A figure or a video of each realization (the ``visualization`` section): ``of``
    what (``image``, ``labels``, ``mesh``, or a result ``<name>.<bc>`` of the
    homogenization, ``group`` "result" or "path"), its ``kind``, the field colouring it
    (``color``) and the options of the views (see :mod:`morphogen.viz.workflow`)."""

    of: str
    group: str
    kind: str
    formats: list[str]
    color: str | None = None
    axis: int = 2
    phase: int = 1
    magnification: float | None = None
    wave: str = "ramp"
    section: tuple[int, float] | None = None
    part: str = "total"
    frames: int | None = None
    mode: str = "once"
    repeat: int = 1
    fps: float | None = None
    cmap: str | None = None
    clim: tuple[float, float] | None = None
    name: str | None = None
    #: rendered by VTK (3D views)
    vtk: bool = False

    @property
    def label(self) -> str:
        """The name of its files, after the stem of the realization."""
        if self.name:
            return self.name
        if self.group in ("image", "labels"):
            return f"{self.of}_{self.kind}"
        if self.group == "mesh":
            return "mesh_sweep" if self.kind == "sweep" else "mesh"
        base = self.of.replace(".", "_")
        return f"{base}_curves" if self.kind == "curves" else f"{base}_{self.color}"


@dataclass
class VisualizationSpec:
    """Figures and videos of the first ``realizations`` of a run, in the colormap
    ``cmap``, videos at ``fps`` frames per second, 3D views of ``size`` pixels seen from
    the ``elevation`` and ``azimuth`` of their camera (degrees), figures at ``dpi`` (see
    :mod:`morphogen.viz.workflow`)."""

    figures: list[ViewSpec] = field(default_factory=list)
    videos: list[ViewSpec] = field(default_factory=list)
    realizations: int = 1
    cmap: str = "viridis"
    fps: float = 24.0
    size: tuple[int, int] = (640, 480)
    dpi: int = 200
    elevation: float = 25.0
    azimuth: float = 30.0

    @property
    def views(self) -> list[ViewSpec]:
        return [*self.figures, *self.videos]

    def shows(self, *groups: str) -> bool:
        return any(v.group in groups for v in self.views)

    def fields(self) -> bool | str:
        """What the homogenization keeps for the views: the fields of the loading paths
        at each of their steps (``"steps"``), the fields (``True``), or nothing."""
        if any(v.group == "path" for v in self.videos):
            return "steps"
        return any(v.group in ("result", "path") and v.kind == "field" for v in self.views)


@dataclass
class RunConfig:
    model: Model
    domain: Domain
    seed: int | None = None
    realizations: int = 1
    voxels: VoxelSpec | None = None
    mesh: MeshSpec | None = None
    outputs: OutputSpec = field(default_factory=OutputSpec)
    analysis: list[str] = field(default_factory=list)
    rve: RVESpec | None = None
    homogenization: HomogenizationSpec | None = None
    diffusion: DiffusionSpec | None = None
    visualization: VisualizationSpec | None = None
    threads: int | None = None
    source: dict = field(default_factory=dict)
    #: the checks of printability of each realization (the options of
    #: morphogen.analysis.printability.printability), or None
    printability: dict | None = None
    #: the mechanics of the cell of a strand (the options of
    #: morphogen.homogenization.strands.strand_mechanics, its materials by phase), or None
    strand_mechanics: dict | None = None
    #: the multiscale homogenization of a wire of accumulative drawing and bundling (the
    #: options of the section ``coextrusion``, its materials by phase), or None
    coextrusion: dict | None = None
    #: the folder that the paths of ``source`` are relative to, that of the file
    base: Path | None = field(default=None, init=False, repr=False, compare=False)


#: The scalar results of the fatigue of a cycle (quantities of its loading path)
FATIGUE_QUANTITIES = ("fatigue_utilization", "fatigue_safety", "fatigue_beyond")

#: The element size of the conforming meshes that ``method: auto`` describes when a
#: configuration gives none: the shortest edge of the domain over this number
DEFAULT_ELEMENTS_PER_EDGE = 10

#: Their Hausdorff distance and smallest element, as fractions of that size: the curved
#: interfaces followed within an eighth of an element, no element below a third of one
#: (a mesh some times lighter than the defaults of ``conforming_mesh``, for a first run)
DEFAULT_HAUSDORFF, DEFAULT_MIN_SIZE = 1.0 / 8.0, 1.0 / 3.0

#: The options of the section printability besides the limits of a process.
PRINTABILITY_OPTIONS = ("build", "min_wall", "min_hole", "overhang_angle", "tolerance",
                        "process", "checks", "measures", "solid", "unit", "voxel_size",
                        "max_voxels", "fixes", "strict")  # fmt: skip

#: the keys of the section ``coextrusion``
COEXTRUSION_KEYS = ("materials", "textures", "grain_aspect", "conduction", "strength", "widths",
                    "length_unit", "transverse_shear")  # fmt: skip
