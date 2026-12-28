"""Reading and writing images, meshes and geometries (format chosen by file extension).

=============  ======================================================================
Images         ``.vti`` (VTK XML), ``.vtk`` (legacy VTK), ``.mhd`` (MetaImage),
               ``.xdmf`` (XDMF with raw binary data), ``.npz`` (NumPy, round-trips
               metadata), ``.npy``, ``.tif`` (tifffile)
Meshes         ``.inp`` (Abaqus/CalculiX), ``.msh`` (Gmsh 2.2), ``.vtu``, ``.stl``,
               ``.mesh`` (Medit, tetrahedra and triangles of the plane), ``.xdmf``
               (tetrahedra with their cell and facet tags for FEniCSx), ``.mail``
               (Code_Aster, tetrahedra with their groups), other extensions through
               meshio; the triangles of the plane as plane elements (CPE3, CPE6,
               CPS3, CPS6 in Abaqus); surfaces of triangles with values at their
               points, ``.vtp`` (VTK XML PolyData) and ``.ply`` (binary, coloured),
               as the surfaces of the properties in every direction
               (:mod:`morphogen.homogenization.directional`)
Geometries     ``.json`` (full description), ``.csv`` (tables), ``.geo`` (Gmsh script)
Toolpaths      ``.gcode`` (:mod:`morphogen.io.gcode`) and the commands of a laser point by
               point, ``.csv`` or ``.h5`` (:mod:`morphogen.io.xypt`)
Solvers        periodic equations (Abaqus/CalculiX), DAMASK grids and materials, Neper
               seeds (:mod:`morphogen.io.solvers`); the runs of AMITEX_FFTP and their
               results (:mod:`morphogen.io.amitex`); MFront sources of the nonlinear
               materials (:mod:`morphogen.io.mfront`); the inputs of OpenRadioss, the
               explicit solver, and its listings and time histories
               (:mod:`morphogen.io.radioss`, run by :mod:`morphogen.dynamics`); the
               studies of Code_Aster of the apparent properties of a conforming mesh
               (``.mail``, MED, the command and export files) and their tables
               (:mod:`morphogen.io.code_aster`); the meshes and cases of OpenFOAM
               (``constant/polyMesh`` of voxels or tetrahedra, the flow through the
               pores and the diffusion through a phase) and their results, and
               Forchheimer's law of the pores from periodic flows at finite Reynolds
               numbers (:mod:`morphogen.io.openfoam`); the structure genomes of OpenSG
               (the laws of solids, plates and beams by the Mechanics of Structure
               Genome) written from the meshes and read back, their runs and results
               (:mod:`morphogen.io.opensg`); the runs of CalculiX, its results
               files (``.frd``) and tables (``.dat``), turned into the files of ParaView
               (``.vtu`` and ``.pvd``) with the script that shows them
               (:mod:`morphogen.io.calculix`)
Orientations   ``.ang`` (EDAX/TSL) and ``.ctf`` (Oxford Instruments/HKL) orientation
               maps of EBSD, and their grains (:mod:`morphogen.io.ebsd`); the
               orientation volumes of serial sectioning in the files of DREAM.3D
               (``.dream3d``), and their grains (:mod:`morphogen.io.dream3d`); the grain
               structures computed by ExaCA, ``.vtk`` and ``.vti`` with the table of their
               orientations (:mod:`morphogen.io.exaca`), and the melting histories of the
               layers that ExaCA starts from, ``.csv`` and ``.catemp``
               (:mod:`morphogen.io.melting`); measured pole figures (``.epf``)
               and lists of weighted orientations (``.wts``, ``.tex``) of popLA
               (:mod:`morphogen.io.popla`)
Sections       the stiffness of a homogenized periodic plate as the section of its shells
               (Abaqus' ``*SHELL GENERAL SECTION`` and ``*TRANSVERSE SHEAR STIFFNESS``;
               :mod:`morphogen.io.shells`)
Toolpaths      G-code, written and read back, its continuous spirals cut into turns
               (:mod:`morphogen.io.gcode`); the AutomationML files of the planners of
               metal deposition, read (:mod:`morphogen.io.automationml`); 3MF
               (:mod:`morphogen.io.printing`)
Particles      one phase without its matrix, for the discrete element method: a closed
               surface per particle (``.stl``, ``.obj``, ``.vtu``), tables, LAMMPS /
               LIGGGHTS data files and YADE columns of the spheres
               (:mod:`morphogen.io.dem`)
=============  ======================================================================

Images larger than memory are written slab by slab by :func:`voxelize_to_file`.
"""

from __future__ import annotations

from pathlib import Path

from morphogen.image import VoxelImage
from morphogen.io.amitex import (
    amitex_stiffness,
    read_amitex,
    read_amitex_materials,
    read_amitex_run,
    read_amitex_zones,
    write_amitex,
    write_amitex_field,
    write_amitex_loading,
)
from morphogen.io.automationml import read_automationml
from morphogen.io.calculix import (
    ccx_executable,
    frd_to_vtu,
    read_dat,
    read_frd,
    run_calculix,
    run_paraview,
    write_paraview_script,
)
from morphogen.io.code_aster import (
    aster_executable,
    read_aster_mesh,
    read_code_aster,
    run_code_aster,
    write_aster_mesh,
    write_code_aster,
)
from morphogen.io.dem import particles, write_particles
from morphogen.io.ebsd import EBSDMap, read_ebsd, write_ebsd
from morphogen.io.exaca import GrainVolume, read_exaca
from morphogen.io.export import export
from morphogen.io.gcode import read_gcode, write_gcode
from morphogen.io.geometry import read_json, write_csv, write_geo, write_json
from morphogen.io.melting import MeltingHistory, read_melting_history
from morphogen.io.meshes import (
    read_msh,
    read_ply,
    read_stl,
    read_tet_mesh,
    read_tri_mesh,
    write_inp,
    write_inp_tet,
    write_inp_tri,
    write_medit_tet,
    write_medit_tri,
    write_meshio,
    write_msh,
    write_msh_tet,
    write_msh_tri,
    write_periodic_pairs,
    write_ply,
    write_stl,
    write_vtu_mesh,
    write_vtu_tet,
    write_vtu_tri,
)
from morphogen.io.metaimage import read_mhd, write_mhd
from morphogen.io.mfront import mfront_source, write_mfront
from morphogen.io.native import read_npy, read_npz, write_npy, write_npz
from morphogen.io.openfoam import (
    fit_forchheimer,
    forchheimer,
    openfoam_found,
    polymesh,
    read_openfoam,
    read_polymesh,
    run_openfoam,
    write_openfoam,
    write_polymesh,
)
from morphogen.io.opensg import (
    StructureGenome,
    opensg_executable,
    read_opensg,
    read_opensg_output,
    run_opensg,
    write_opensg,
)
from morphogen.io.printing import check_3mf, read_3mf, write_3mf
from morphogen.io.radioss import read_radioss_listing, read_radioss_th, write_radioss
from morphogen.io.shells import abaqus_section, read_abaqus_section, write_abaqus_section
from morphogen.io.solvers import (
    write_damask,
    write_fenicsx,
    write_neper,
    write_periodic_equations,
)
from morphogen.io.tables import read_table, write_table, write_tables
from morphogen.io.tiff import read_tiff, write_tiff
from morphogen.io.vtk import (
    read_pvd,
    read_vti,
    read_vtk,
    read_vtk_grid,
    read_vtp,
    read_vtu,
    write_pvd,
    write_vti,
    write_vtk,
    write_vtp,
    write_vtu,
)
from morphogen.io.xdmf import read_xdmf, voxelize_to_file, write_xdmf
from morphogen.io.xypt import read_xypt, write_xypt, xypt_toolpath
from morphogen.mesh.surface import SurfaceMesh
from morphogen.mesh.tetra import TetMesh
from morphogen.mesh.triangles import TriMesh
from morphogen.mesh.voxel import VoxelMesh
from morphogen.models.base import Microstructure

IMAGE_FORMATS = ("vti", "vtk", "mhd", "xdmf", "npz", "npy", "tif")
MESH_FORMATS = ("inp", "msh", "vtu")
GEOMETRY_FORMATS = ("json", "csv", "geo")


def _ext(path) -> str:
    ext = Path(path).suffix.lower().lstrip(".")
    return "tif" if ext == "tiff" else ext


def save_image(images, path, **options) -> Path:
    """Write an image, or several images on the same grid (formats .vti and .vtk)."""
    ext = _ext(path)
    many = not isinstance(images, VoxelImage)
    if ext == "vti":
        return write_vti(path, images, **options)
    if ext == "vtk":
        return write_vtk(path, images, **options)
    if ext == "xdmf":
        return write_xdmf(path, images)
    if many:
        if len(images) != 1:
            raise ValueError(f".{ext} files hold a single array; use .vti or .vtk")
        images = images[0]
    writers = {"mhd": write_mhd, "npz": write_npz, "npy": write_npy, "tif": write_tiff}
    if ext not in writers:
        raise ValueError(f"unknown image format .{ext}; use one of {IMAGE_FORMATS}")
    return writers[ext](path, images, **options)


def load_image(path, name: str | None = None) -> VoxelImage:
    """Read an image (the array called ``name``, or the first one)."""
    ext = _ext(path)
    if ext in ("vti", "vtk"):
        images = read_vti(path) if ext == "vti" else read_vtk(path)
        if name is None:
            return images[0]
        for img in images:
            if img.name == name:
                return img
        raise ValueError(f"{path}: no array named {name!r}")
    if ext == "xdmf":
        return read_xdmf(path, name)
    readers = {"mhd": read_mhd, "npz": read_npz, "npy": read_npy, "tif": read_tiff}
    if ext not in readers:
        raise ValueError(f"unknown image format .{ext}; use one of {IMAGE_FORMATS}")
    return readers[ext](path)


def save_mesh(mesh, path, **options) -> Path:
    """A mesh written to a file whose extension gives the format: a surface mesh as .stl,
    .3mf or .step (:mod:`morphogen.io.printing`), a tetrahedral mesh as .inp, .msh, .vtu,
    .mesh, .xdmf (FEniCSx) or .mail (Code_Aster), a triangular mesh of the plane as .inp,
    .msh, .vtu or .mesh, a voxel mesh as .inp, .msh or .vtu, voxel and tetrahedral meshes
    as .k (LS-DYNA) and .ans (ANSYS APDL, :mod:`morphogen.io.structural`), and any of them
    in the other formats of meshio."""
    ext = _ext(path)
    if isinstance(mesh, SurfaceMesh):
        if ext == "stl":
            return write_stl(path, mesh, **options)
        if ext in ("3mf", "step", "stp"):
            from morphogen.io.printing import write_3mf, write_step

            return (write_3mf if ext == "3mf" else write_step)(path, mesh, **options)
        return write_meshio(path, mesh)
    if isinstance(mesh, TriMesh):
        writers = {"inp": write_inp_tri, "msh": write_msh_tri, "vtu": write_vtu_tri,
                   "mesh": write_medit_tri}  # fmt: skip
        if ext in writers:
            return writers[ext](path, mesh, **options)
        return write_meshio(path, mesh)
    if ext in ("k", "ans") and isinstance(mesh, (TetMesh, VoxelMesh)):
        from morphogen.io.structural import write_ansys, write_lsdyna

        return (write_lsdyna if ext == "k" else write_ansys)(path, mesh, **options)
    if isinstance(mesh, TetMesh):
        writers = {
            "inp": write_inp_tet,
            "msh": write_msh_tet,
            "vtu": write_vtu_tet,
            "mesh": write_medit_tet,
            "xdmf": write_fenicsx,
            "mail": write_aster_mesh,
        }
        if ext in writers:
            return writers[ext](path, mesh, **options)
        return write_meshio(path, mesh)
    if not isinstance(mesh, VoxelMesh):
        raise TypeError("save_mesh expects a VoxelMesh, a TetMesh, a TriMesh or a SurfaceMesh")
    writers = {"inp": write_inp, "msh": write_msh, "vtu": write_vtu_mesh}
    if ext in writers:
        return writers[ext](path, mesh, **options)
    return write_meshio(path, mesh)


def save_microstructure(micro: Microstructure, path, **options):
    """Write the explicit geometry of a realization (.json, .csv tables or .geo script)."""
    ext = _ext(path)
    if ext == "json":
        return write_json(path, micro)
    if ext == "csv":
        return write_csv(path, micro)
    if ext == "geo":
        return write_geo(path, micro, **options)
    raise ValueError(f"unknown geometry format .{ext}; use one of {GEOMETRY_FORMATS}")


def load_microstructure(path) -> Microstructure:
    """A microstructure read back from the .json file that :func:`save_microstructure` wrote."""
    if _ext(path) != "json":
        raise ValueError("microstructures are read back from .json files")
    return read_json(path)


__all__ = [
    "GEOMETRY_FORMATS",
    "IMAGE_FORMATS",
    "MESH_FORMATS",
    "EBSDMap",
    "GrainVolume",
    "MeltingHistory",
    "StructureGenome",
    "abaqus_section",
    "amitex_stiffness",
    "aster_executable",
    "ccx_executable",
    "check_3mf",
    "export",
    "fit_forchheimer",
    "forchheimer",
    "frd_to_vtu",
    "load_image",
    "load_microstructure",
    "mfront_source",
    "openfoam_found",
    "opensg_executable",
    "particles",
    "polymesh",
    "read_3mf",
    "read_abaqus_section",
    "read_amitex",
    "read_amitex_materials",
    "read_amitex_run",
    "read_amitex_zones",
    "read_aster_mesh",
    "read_automationml",
    "read_code_aster",
    "read_dat",
    "read_ebsd",
    "read_exaca",
    "read_frd",
    "read_gcode",
    "read_json",
    "read_melting_history",
    "read_mhd",
    "read_msh",
    "read_npy",
    "read_npz",
    "read_openfoam",
    "read_opensg",
    "read_opensg_output",
    "read_ply",
    "read_polymesh",
    "read_pvd",
    "read_radioss_listing",
    "read_radioss_th",
    "read_stl",
    "read_table",
    "read_tet_mesh",
    "read_tiff",
    "read_tri_mesh",
    "read_vti",
    "read_vtk",
    "read_vtk_grid",
    "read_vtp",
    "read_vtu",
    "read_xdmf",
    "read_xypt",
    "run_calculix",
    "run_code_aster",
    "run_openfoam",
    "run_opensg",
    "run_paraview",
    "save_image",
    "save_mesh",
    "save_microstructure",
    "voxelize_to_file",
    "write_3mf",
    "write_abaqus_section",
    "write_amitex",
    "write_amitex_field",
    "write_amitex_loading",
    "write_aster_mesh",
    "write_code_aster",
    "write_csv",
    "write_damask",
    "write_ebsd",
    "write_fenicsx",
    "write_gcode",
    "write_geo",
    "write_inp",
    "write_inp_tet",
    "write_inp_tri",
    "write_json",
    "write_medit_tet",
    "write_medit_tri",
    "write_mfront",
    "write_mhd",
    "write_msh",
    "write_msh_tet",
    "write_msh_tri",
    "write_neper",
    "write_npy",
    "write_npz",
    "write_openfoam",
    "write_opensg",
    "write_paraview_script",
    "write_particles",
    "write_periodic_equations",
    "write_periodic_pairs",
    "write_ply",
    "write_polymesh",
    "write_pvd",
    "write_radioss",
    "write_stl",
    "write_table",
    "write_tables",
    "write_tiff",
    "write_vti",
    "write_vtk",
    "write_vtp",
    "write_vtu",
    "write_vtu_tet",
    "write_vtu_tri",
    "write_xdmf",
    "write_xypt",
    "xypt_toolpath",
]
