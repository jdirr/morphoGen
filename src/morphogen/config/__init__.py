"""Configuration files (YAML, JSON or TOML) describing generation runs and RVE studies.

A configuration has the sections ``model``, ``domain``, ``voxels`` (voxel images),
``mesh`` (conforming tetrahedral meshes), ``outputs``, ``analysis``, ``homogenization``
(apparent properties: finite elements on the meshes, or FFT on the voxel images),
``visualization`` (figures and videos of the images, meshes and fields of the first
realizations) and, for RVE studies, ``rve`` (see docs/configuration.md and the templates).
Each section is read and checked by a module of this package.
"""

from morphogen.config._checks import LENGTH_UNITS, STRESS_UNITS, ConfigError
from morphogen.config._files import FILE_KINDS, SUFFIXES, file_kind, read_config_file
from morphogen.config._load import load_config
from morphogen.config._meshes import default_mesh
from morphogen.config._properties import voxels_only
from morphogen.config._specs import (
    AMITEX_OPTIONS,
    BITMAP_FORMATS,
    CODE_ASTER_OPTIONS,
    COEXTRUSION_KEYS,
    DEFAULT_ELEMENTS_PER_EDGE,
    DEFAULT_HAUSDORFF,
    DEFAULT_MIN_SIZE,
    FATIGUE_QUANTITIES,
    FIGURE_FORMATS,
    HOMOGENIZATION_METHODS,
    MESH_FORMATS,
    NONLINEAR_OPTIONS,
    OPENFOAM_OPTIONS,
    PRINTABILITY_OPTIONS,
    SURFACE_FORMATS,
    TABLE_FORMATS,
    VIDEO_FORMATS,
    DiffusionSpec,
    HomogenizationSpec,
    MeshSpec,
    OutputSpec,
    RunConfig,
    RVESpec,
    ViewSpec,
    VisualizationSpec,
    VoxelSpec,
)
from morphogen.config._studies import path_quantities, property_entries

__all__ = [
    "AMITEX_OPTIONS",
    "BITMAP_FORMATS",
    "CODE_ASTER_OPTIONS",
    "COEXTRUSION_KEYS",
    "DEFAULT_ELEMENTS_PER_EDGE",
    "DEFAULT_HAUSDORFF",
    "DEFAULT_MIN_SIZE",
    "FATIGUE_QUANTITIES",
    "FIGURE_FORMATS",
    "FILE_KINDS",
    "HOMOGENIZATION_METHODS",
    "LENGTH_UNITS",
    "MESH_FORMATS",
    "NONLINEAR_OPTIONS",
    "OPENFOAM_OPTIONS",
    "PRINTABILITY_OPTIONS",
    "STRESS_UNITS",
    "SUFFIXES",
    "SURFACE_FORMATS",
    "TABLE_FORMATS",
    "VIDEO_FORMATS",
    "ConfigError",
    "DiffusionSpec",
    "HomogenizationSpec",
    "MeshSpec",
    "OutputSpec",
    "RVESpec",
    "RunConfig",
    "ViewSpec",
    "VisualizationSpec",
    "VoxelSpec",
    "default_mesh",
    "file_kind",
    "load_config",
    "path_quantities",
    "property_entries",
    "read_config_file",
    "voxels_only",
]
