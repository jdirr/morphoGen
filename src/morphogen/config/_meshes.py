"""The sections ``voxels`` and ``mesh``, and the meshes of the plane."""

from __future__ import annotations

import numpy as np

from morphogen._utils import as_triplet
from morphogen.config._checks import (
    ConfigError,
    _check_keys,
    _phase_number,
    _positive_float,
    _positive_int,
)
from morphogen.config._specs import (
    DEFAULT_ELEMENTS_PER_EDGE,
    DEFAULT_HAUSDORFF,
    DEFAULT_MIN_SIZE,
    MeshSpec,
    VoxelSpec,
)
from morphogen.domain import Domain


def _voxels(data) -> VoxelSpec:
    _check_keys("voxels", data, {"shape", "voxel_size", "supersampling", "section"})
    if ("shape" in data) == ("voxel_size" in data):
        raise ConfigError("voxels: give exactly one of 'shape' and 'voxel_size'")
    shape, size = data.get("shape"), data.get("voxel_size")
    try:
        if "voxel_size" in data:
            as_triplet(size, "voxels.voxel_size", positive=True)
        elif isinstance(shape, (list, tuple, np.ndarray)):
            shape = as_triplet(shape, "voxels.shape", positive=True, integer=True)
        else:
            shape = _positive_int("voxels.shape", shape)
    except ValueError as exc:
        raise ConfigError(str(exc)) from None
    ss = data.get("supersampling", 1)
    if isinstance(ss, bool) or not isinstance(ss, int) or not 1 <= ss <= 6:
        raise ConfigError("voxels.supersampling: an integer between 1 and 6")
    section = data.get("section")
    if section is not None:
        if section not in ("x", "y", "z"):
            raise ConfigError(
                "voxels.section: 'x', 'y' or 'z', the normal of the layer of voxels through "
                "the middle of the realization that the run studies (a planar section)"
            )
        section = "xyz".index(section)
    return VoxelSpec(shape=shape, voxel_size=size, supersampling=ss, section=section)


def _mesh(data) -> MeshSpec:
    allowed = {
        "size",
        "min_size",
        "hausdorff",
        "gradation",
        "background",
        "order",
        "curved",
        "sharp_edges",
        "phases",
        "grains",
        "min_feature",
        "cells",
        "method",
        "plane",
        "z",
        "plate",
    }
    _check_keys("mesh", data, allowed, {"size"})
    sharp_edges = data.get("sharp_edges")
    if sharp_edges is not None and not isinstance(sharp_edges, bool):
        raise ConfigError(
            "mesh.sharp_edges: true (the mesh follows the sharp edges of the phases: the "
            "default of the structures that give their smooth pieces) or false (rounded)"
        )
    grains = data.get("grains")
    if grains is not None and not isinstance(grains, bool):
        raise ConfigError("mesh.grains: true (one subdomain per grain of a tessellation) or false")
    min_feature = data.get("min_feature")
    if min_feature is not None:
        try:
            min_feature = float(min_feature)
        except (TypeError, ValueError):
            min_feature = -1.0
        if not 0.0 <= min_feature < float("inf"):
            raise ConfigError("mesh.min_feature: a non-negative length (0 keeps the exact cells)")
    order = data.get("order")
    if order is not None and (order not in (1, 2) or isinstance(order, bool)):
        raise ConfigError(
            "mesh.order: 1 (4-node tetrahedra) or 2 (10-node tetrahedra; the default of "
            "the meshes analysed by finite elements)"
        )
    curved = data.get("curved")
    if curved is not None and not isinstance(curved, bool):
        raise ConfigError(
            "mesh.curved: true (10-node elements whose edges follow the interfaces, the "
            "default) or false (straight edges)"
        )
    if curved and order == 1:
        raise ConfigError("mesh.curved: the edges of 10-node elements (mesh.order: 2)")
    phases = data.get("phases", "auto")
    if phases not in ("auto", "all", "solid", "matrix"):
        raise ConfigError(
            "mesh.phases: 'auto' (all but the voids), 'all', 'solid' (phase 1 alone) or "
            "'matrix' (phase 0 alone)"
        )
    cells = data.get("cells", "whole")
    if cells not in ("whole", "box"):
        raise ConfigError(
            "mesh.cells: 'whole' (whole periodic grains) or 'box' (grains cut by the box)"
        )
    method = data.get("method", "auto")
    if method not in ("auto", "exact", "grid"):
        raise ConfigError(
            "mesh.method: 'auto' (the exact geometry when the model has one, the grid "
            "otherwise), 'exact' (the exact geometry, without a grid) or 'grid' (the level "
            "set on a background grid)"
        )
    gradation = _positive_float("mesh.gradation", data.get("gradation", 2.0))
    if gradation < 1.0:
        raise ConfigError("mesh.gradation: a number >= 1 (size ratio of neighbouring elements)")
    plane = data.get("plane", "auto")
    if plane == "auto":
        plane = None
    elif not isinstance(plane, bool):
        raise ConfigError(
            "mesh.plane: true (triangles of the plane: the columnar grains of a tessellation "
            "of coplanar germs, the section of any structure at mesh.z), false (tetrahedra) "
            "or auto (the triangles of those tessellations)"
        )
    z = data.get("z")
    if z is not None:
        if plane is False:
            raise ConfigError("mesh.z: the height of the sections of the plane (mesh.plane)")
        try:
            z = float(z)
        except (TypeError, ValueError):
            raise ConfigError("mesh.z: the height of the plane of the sections") from None
    plate = data.get("plate")
    if plate is not None:
        if plane is False:
            raise ConfigError("mesh.plate: the cell of a plate stacked over the mesh of its plane "
                              "(mesh.plane: true or auto)")  # fmt: skip
        plate = _plate_layers(plate)
    return MeshSpec(
        size=_positive_float("mesh.size", data["size"]),
        min_size=_positive_float("mesh.min_size", data.get("min_size"), optional=True),
        hausdorff=_positive_float("mesh.hausdorff", data.get("hausdorff"), optional=True),
        gradation=gradation,
        background=_positive_float("mesh.background", data.get("background"), optional=True),
        order=None if order is None else int(order),
        curved=curved,
        sharp_edges=sharp_edges,
        phases=phases,
        grains=grains,
        min_feature=min_feature,
        cells=cells,
        method=method,
        plane=plane,
        z=z,
        plate=plate,
    )


def _plate_layers(value) -> tuple:
    """The layers of ``mesh.plate``: ``(thickness, divisions, phase)`` each, the phase None
    (those of the plane), a phase, or a map of the phases of the plane (``map``)."""
    if not isinstance(value, (list, tuple)) or not value:
        raise ConfigError("mesh.plate: a list of layers {thickness, divisions, phase}, from the "
                          "lower face of the plate")  # fmt: skip
    layers = []
    for k, layer in enumerate(value):
        where = f"mesh.plate[{k}]"
        if not isinstance(layer, dict):
            raise ConfigError(f"{where}: a mapping {{thickness, divisions, phase}}")
        _check_keys(where, layer, {"thickness", "divisions", "phase", "map"}, {"thickness"})
        thickness = _positive_float(f"{where}.thickness", layer["thickness"])
        divisions = _positive_int(f"{where}.divisions", layer.get("divisions", 1))
        phase = layer.get("phase")
        if phase is not None and not _phase_number(phase):
            raise ConfigError(f"{where}.phase: a phase (a non-negative integer), or none for "
                              "those of the plane")  # fmt: skip
        mapping = layer.get("map")
        if mapping is not None:
            if phase is not None:
                raise ConfigError(f"{where}: a phase or a map of the phases of the plane, not "
                                  "both")  # fmt: skip
            if not isinstance(mapping, dict) or not mapping or not all(
                    _phase_number(a) and _phase_number(b) for a, b in mapping.items()):  # fmt: skip
                raise ConfigError(f"{where}.map: the phases of the plane mapped to others in "
                                  "this layer ({plane phase: phase}, non-negative "
                                  "integers)")  # fmt: skip
            phase = {int(a): int(b) for a, b in mapping.items()}
        layers.append((thickness, divisions, phase))
    return tuple(layers)


def _meshes_of_the_plane(mesh: MeshSpec | None, model) -> bool:
    """Whether the meshes of a run are those of the plane: asked, or by default for the
    models whose realizations are columnar grains (the seeds of the plane, the orientation
    maps); not the cells of plates stacked over them (``mesh.plate``: tetrahedra)."""
    if mesh is not None and mesh.plate is not None:
        return False
    if mesh is not None and mesh.plane is not None:
        return bool(mesh.plane)
    from morphogen.models.ebsd import EBSD
    from morphogen.models.seeded import SeededLaguerre

    return isinstance(model, EBSD) or (isinstance(model, SeededLaguerre) and model.dimension == 2)


def _check_plane(mesh: MeshSpec, homog, outputs, viz) -> None:
    """What the meshes of the plane do not do (``mesh.plane: true``): the tetrahedra of the
    files of Code_Aster and of OpenFOAM; the loading paths without periodic conditions; the
    reduced models, contacts and interfaces; the videos of the mesh and of its fields."""
    other = [f for f in outputs.conforming_mesh if f in ("mail", "med")]
    reasons = []
    if other:
        reasons.append(f"outputs.conforming_mesh {other} (Code_Aster's tetrahedra)")
    if outputs.code_aster is not None:
        reasons.append("outputs.code_aster")
    if outputs.openfoam is not None and outputs.openfoam.get("sample") == "mesh":
        reasons.append("outputs.openfoam of the mesh")
    if homog is not None and homog.paths and "periodic" not in homog.boundary_conditions:
        reasons.append("loading paths without periodic conditions (on the layer in space)")
    if homog is not None and homog.ntfa:
        reasons.append("the reduced models")
    if homog is not None and {"contact", "interfaces"} & set(homog.nonlinear):
        reasons.append("the contacts and the interfaces")
    if homog is not None and "mixed" in homog.boundary_conditions:
        reasons.append("the mixed conditions")
    if viz is not None and viz.videos and any(v.of != "image" and v.of != "labels"
                                              for v in viz.videos):  # fmt: skip
        reasons.append("the videos of the mesh and of its fields")
    if reasons:
        raise ConfigError(
            "mesh.plane: the meshes of the plane do not take "
            + "; ".join(reasons)
            + " (mesh.plane: false for tetrahedra)"
        )


def _plane_hypothesis(value) -> str | None:
    from morphogen.homogenization.plane import PLANES

    if value is None or value in PLANES:
        return value
    raise ConfigError(
        "homogenization.plane: 'generalized' (generalized plane strain: the anti-plane "
        "fluctuation free, the default) or 'strain' (plane strain), for the meshes of the "
        "plane"
    )


def default_mesh(domain: Domain, voxels: VoxelSpec | None = None) -> MeshSpec:
    """The conforming mesh that ``method: auto`` describes for a configuration without a
    ``mesh`` section: elements of the shortest edge of the domain over
    :data:`DEFAULT_ELEMENTS_PER_EDGE`, a Hausdorff distance and a smallest element of
    :data:`DEFAULT_HAUSDORFF` and :data:`DEFAULT_MIN_SIZE` of that size, the level set
    sampled at the voxels of a ``voxels`` section (the grid route), if any."""
    size = float(np.min(domain.lengths)) / DEFAULT_ELEMENTS_PER_EDGE
    background = None
    if voxels is not None:  # the resolution the configuration asks for its images
        if voxels.voxel_size is not None:
            background = float(voxels.voxel_size)
        elif voxels.shape is not None:
            background = float(np.max(domain.lengths)) / float(np.max(voxels.shape))
    return MeshSpec(size=size, hausdorff=DEFAULT_HAUSDORFF * size,
                    min_size=DEFAULT_MIN_SIZE * size, background=background)  # fmt: skip
