"""Execution of configurations: batches of realizations and RVE studies.

Outputs of a run (in ``outputs.directory``):

* ``<name>_<index>.<ext>`` files of each realization (geometry, images, voxel meshes...;
  conforming tetrahedral meshes are ``<name>_<index>_tet.<ext>``, and local fields
  ``<name>_<index>_<property>_<bc>.vtu`` or ``.vti``);
* ``results.csv`` (``results_task<i>of<n>.csv`` for split runs): one row per realization
  with its seed, measurements and apparent properties (columns ``<property>.<bc>``; of a
  stiffness, the upper triangles of the stiffness ``stiffness.<bc>.C11`` ... ``C66`` and
  of its compliance ``stiffness.<bc>.S11`` ... ``S66``, in the notation that ``run.json``
  states, beside its engineering constants), the solid fraction, and the relative,
  normalized (per unit of solid fraction) and specific values of the moduli and
  conductivities (:mod:`morphogen.homogenization.postprocess`);
* ``homogenization.csv`` (``homogenization_task<i>of<n>.csv``): one row per realization,
  apparent property (or named loading or path) and boundary condition, with the
  macroscopic response, the energy estimate, the isotropy criterion and the solver data;
* ``<name>_<index>_<path>_<bc>.csv``: the macroscopic curves of each loading path (time,
  strain, stress, temperature, mean cumulated plastic strain, and the mean stress and
  plastic strain of each phase), and with ``fields`` the element fields at the end of
  each of its segments (``..._<k>.vtu``);
* with ``outputs.tables``, these tables also as ``.txt`` (tab-separated) or ``.xlsx``;
* with a ``visualization`` section, the figures and videos of the first realizations
  (``<name>_<index>_<view>.<format>``, see :mod:`morphogen.viz.workflow`): sections and
  orthoslices of the image, views of the mesh, fields on the deformed mesh, curves;
* with ``outputs.code_aster``, the study of Code_Aster of the conforming mesh of each
  realization (``<name>_<index>_aster/``: its mesh, command and export files,
  :mod:`morphogen.io.code_aster`); with ``outputs.openfoam``, the case of OpenFOAM of its
  image or of its conforming mesh (``<name>_<index>_openfoam/``, :mod:`morphogen.io.openfoam`);
* ``run.json``: configuration, theoretical values, versions and timing (and the notation
  of the stiffness and compliance, ``stiffness_notation``, when they are computed);
* with ``outputs.database``, the run is added to that database of the configurations
  tested (:mod:`morphogen.results`);
* for RVE studies, ``rve_report.json`` / ``.md`` / ``.tex`` and figures (when matplotlib
  is installed): statistics, scaling-law fits and RVE sizes (see :mod:`morphogen.rve`);
  with the stiffness, per boundary condition and size the mean stiffness ``Cbar``, its
  compliance ``S = Cbar^-1`` and the standard deviation of each component, with the RVE
  size of each component (``rve_stiffness.csv``, ``rve_stiffness_<bc>.png``; the
  conductivity tensor likewise, ``rve_conductivity_tensor.csv``);
* for window studies, ``results.csv`` has one row per window size (``window_edge``,
  ``volume``, the number ``n`` of windows): the statistics of the volume fraction
  (``mean``, ``variance``, ``relative_error``) and, of each tensor of the windows
  (:mod:`morphogen.rve.windows`: the homogenization computing ``stiffness`` or
  ``conductivity_tensor`` by FFT), the components of their mean ``<tensor>.periodic.C11``
  ..., of its inverse ``S11`` ... and their standard deviations ``C11_std`` ...; ``run.json``
  holds the apparent tensors of the whole realization (``apparent``). With ``rve.shifts``
  (> 1), the tilings shifted around the periodic realization (:mod:`morphogen.rve.scaling`)
  add the column ``tilings`` after ``n``, then the windows of one tiling: the means over all
  the windows, the variances pooled within the tilings, from the same solutions.
"""

from __future__ import annotations

import csv
import json
import logging
import platform
import sys
import time
from pathlib import Path

import numpy as np

from morphogen import io, parallel, rve, settings
from morphogen._utils import to_jsonable
from morphogen._version import __version__
from morphogen.analysis.basic import phase_fractions
from morphogen.analysis.measures import measure
from morphogen.config import (
    HomogenizationSpec,
    RunConfig,
    RVESpec,
    _meshes_of_the_plane,
    _unit_in_3mf,
    path_quantities,
    property_entries,
)
from morphogen.domain import Domain
from morphogen.homogenization import Apparent, PathResult, Response, bounds, homogenize
from morphogen.homogenization.apparent import (
    COUPLED,
    CRACK,
    MICROMAGNETIC,
    PHYSICS,
    PLATES,
)
from morphogen.homogenization.beremin import path_beremin
from morphogen.homogenization.core import VOIGT_NAMES
from morphogen.homogenization.coupled import coupled_entries
from morphogen.homogenization.elements import VOIGT
from morphogen.homogenization.fatigue import path_fatigue
from morphogen.homogenization.materials import any_oriented
from morphogen.homogenization.postprocess import (
    NOTATION,
    engineering_constants,
    matrix_entries,
    normalized_values,
)
from morphogen.homogenization.unidirectional import (
    fibre_directions,
    misaligned_conductivity,
    misaligned_expansion,
    misaligned_stiffness,
)
from morphogen.homogenization.xfem import LevelSetSample
from morphogen.image import VoxelImage
from morphogen.io.tables import write_table
from morphogen.mesh.conforming import conforming_mesh
from morphogen.mesh.surface import phase_surfaces, surface_mesh
from morphogen.mesh.tetra import TetMesh
from morphogen.mesh.triangles import TriMesh, plane_mesh
from morphogen.mesh.voxel import voxel_mesh
from morphogen.models.base import Microstructure, Model
from morphogen.models.implicit import implicit_functions
from morphogen.rve import report as rve_report
from morphogen.rve.study import TENSOR_PROPERTIES
from morphogen.seeding import derive_seed
from morphogen.stopping import checkpoint
from morphogen.viz.workflow import element_arrays

log = logging.getLogger("morphogen")


def versions() -> dict:
    """The versions of morphoGen, Python, NumPy, SciPy, Numba (and pymmg) and the platform, recorded
    with the results."""
    import numba
    import scipy

    out = {
        "morphogen": __version__,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "numba": numba.__version__,
        "platform": platform.platform(),
    }
    try:
        from importlib.metadata import version

        out["pymmg"] = version("pymmg")
    except Exception:
        pass
    return out


def write_rows(path: Path, rows: list[dict]) -> Path:
    """Rows (mappings) written as a CSV file, the union of their keys as columns in their order of
    appearance."""
    keys: list[str] = []
    for row in rows:
        keys.extend(k for k in row if k not in keys)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in keys})
    return path


def read_rows(path) -> list[dict]:
    """The rows of a CSV file as mappings, its numbers as floats."""

    def parse(v):
        try:
            return float(v)
        except ValueError:
            return v

    with open(Path(path), encoding="utf-8", newline="") as f:
        return [{k: parse(v) for k, v in row.items()} for row in csv.DictReader(f)]


def _task_name(stem: str, task_id: int, n_tasks: int) -> str:
    return f"{stem}.csv" if n_tasks == 1 else f"{stem}_task{task_id}of{n_tasks}.csv"


def _results_name(task_id: int, n_tasks: int) -> str:
    return _task_name("results", task_id, n_tasks)


_COMPONENTS = ("11", "22", "33", "23", "31", "12")


def _field_arrays(result: Apparent) -> dict[str, np.ndarray]:
    """Derived local fields of a solution (element values, last axis: components)."""
    return element_arrays(result.solution.fields, result.solution.physics)


def _point_orientations(sample, grains) -> np.ndarray | None:
    """The Bunge angles of the crystal of each point of the fields of a sample (the
    voxels of an image with its ``grains``: labels and orientations; the elements of a
    mesh of grains), or None without crystals."""
    if grains is not None:
        labels = np.asarray(getattr(grains[0], "data", grains[0]))
        return np.asarray(grains[1], dtype=float)[labels]
    cell = getattr(sample, "cell", None)
    orientations = getattr(sample, "orientations", None)
    if cell is not None and orientations is not None:
        return np.asarray(orientations, dtype=float)[np.asarray(cell)]
    return None


def write_path_fields(target: Path, support, arrays: dict) -> Path:
    """Fields of a loading path at one time (:attr:`PathResult.fields`) on their support:
    ``.vtu`` of a mesh (in space or of the plane), the displacement of the nodes as point
    data, the other fields as cell data; ``.vti`` of an image, one array per component
    (``stress_11`` ..., ``displacement_1`` ..., the displacement at the centres of the
    voxels). The suffix of ``target`` is replaced by that of the format; returns the path of
    the file written."""
    values = {n: np.asarray(v, dtype=np.float32) for n, v in arrays.items()}
    if isinstance(support, TetMesh):
        cell = {n: v for n, v in values.items() if n != "displacement"}
        nodal = {n: v for n, v in values.items() if n == "displacement"}
        return io.write_vtu_tet(Path(target).with_suffix(".vtu"), support, cell, nodal)
    if isinstance(support, TriMesh):
        return io.write_vtu_tri(Path(target).with_suffix(".vtu"), support, values, {})
    images = []
    for name, v in values.items():
        if v.ndim == 3:
            images.append(support.with_data(v, name=name))
            continue
        labels = _COMPONENTS if v.shape[-1] == 6 else [str(c + 1) for c in range(v.shape[-1])]
        for c, label in enumerate(labels):
            component = np.ascontiguousarray(v[..., c])
            images.append(support.with_data(component, name=f"{name}_{label}"))
    return io.write_vti(Path(target).with_suffix(".vti"), images)


def read_path_texture(path) -> tuple[np.ndarray, np.ndarray]:
    """The lattices of the crystals in a file of the fields of a loading path
    (:func:`write_path_fields`: a ``.vti`` of the voxels of an image, a ``.vtu`` of the
    elements of a mesh): their orientations (Bunge angles in degrees, m x 3) and their
    volumes (m; those of the elements, or one per voxel). The fields have these
    orientations for crystals in finite strains, or whose twins turn their lattices."""
    path = Path(path)
    if path.suffix.lower() == ".vti":
        from morphogen.io.vtk import vti_names

        names = [f"orientation_{c}" for c in "123"]
        missing = [n for n in names if n not in vti_names(path)]
        if missing:
            raise ValueError(f"{path}: no orientation of the lattices among its fields")
        arrays = {image.name: image.data for image in io.read_vti(path, names=names)}
        euler = np.stack([np.asarray(arrays[n], dtype=float).ravel() for n in names], axis=1)
        weights = np.ones(len(euler))
    elif path.suffix.lower() == ".vtu":
        from morphogen.mesh.tetra import element_volumes

        grid = io.read_vtu(path)
        if "orientation" not in grid["cell_data"]:
            raise ValueError(f"{path}: no orientation of the lattices among its fields")
        euler = np.asarray(grid["cell_data"]["orientation"], dtype=float).reshape(-1, 3)
        weights = np.abs(element_volumes(grid["points"], grid["cells"][:, :4]))
    else:
        raise ValueError(f"{path}: the fields of a path are a .vti or a .vtu file")
    crystals = ~np.isnan(euler).any(axis=1)
    if not crystals.any():
        raise ValueError(f"{path}: no crystal has an orientation")
    return euler[crystals], weights[crystals]


def _file(path_stem: Path, suffix: str) -> Path:
    """The path of a file by its stem and its suffix (``Path.with_suffix`` would drop what follows
    a dot of the stem, that of a sample 1.6 wide or of a name)."""
    return path_stem.with_name(path_stem.name + suffix)


def _write_fields(result: Apparent, path_stem: Path) -> Path:
    """Local fields of a solution: ``.vtu`` on its mesh, ``.vti`` on its image."""
    support = result.solution.support
    arrays = _field_arrays(result)
    if isinstance(support, (TetMesh, TriMesh)):
        fields = result.solution.fields
        nodal = {}
        if "displacement" in fields:
            u = np.asarray(fields["displacement"], dtype=float)
            if u.shape[1] == 2:  # plane strain: the vectors of ParaView have three components
                u = np.column_stack([u, np.zeros(len(u))])
            nodal["displacement"] = u
        if "temperature" in fields:
            nodal["temperature"] = fields["temperature"]
        cell = {k: np.asarray(v, dtype=np.float32) for k, v in arrays.items()}
        write = io.write_vtu_tri if isinstance(support, TriMesh) else io.write_vtu_tet
        return write(_file(path_stem, ".vtu"), support, cell, nodal)
    images = [support.with_data(np.asarray(v, dtype=np.float32), name=k) for k, v in arrays.items()]
    return io.write_vti(_file(path_stem, ".vti"), images)


def _write_flow(pores: TriMesh | TetMesh, velocity: np.ndarray, path_stem: Path) -> Path:
    """The velocities of the three flows (under the unit forces along x, y and z) at the
    nodes of the triangles or the tetrahedra of the pores: ``.vtu``."""
    nodal = {f"velocity_{axis}": velocity[k] for k, axis in enumerate("xyz")}
    write = io.write_vtu_tri if isinstance(pores, TriMesh) else io.write_vtu_tet
    return write(_file(path_stem, ".vtu"), pores, {}, nodal)


def _write_loop(res: dict, image, path_stem: Path, tables=(), fields: bool = False) -> None:
    """A hysteresis loop: its rows (``.csv`` and the other formats of the tables) and, with
    the ``fields``, the magnetization of the voxels at each step kept (``.vti``: its
    components ``m_x``, ``m_y``, ``m_z`` over the saturation, zero where it is not
    magnetic)."""
    rows = res.pop("rows", [])
    states, kept = res.pop("states", []), res.pop("kept", [])
    distribution = res.pop("distribution", None)
    write_rows(_file(path_stem, ".csv"), rows)
    for fmt in tables:
        write_table(_file(path_stem, f".{fmt}"), rows)
    log.info("the hysteresis loop: %s (coercive field %.5g A/m, remanence %.4g)",
             _file(path_stem, ".csv").name, res["coercivity"], res["remanence"])  # fmt: skip
    if distribution is not None:  # (first-order reversal curves: their FORC distribution)
        target = Path(f"{path_stem}_distribution.csv")
        write_rows(target, distribution)
        log.info("the FORC distribution: %s (its peak at Hc %.5g A/m, Hu %.5g A/m)",
                 target.name, res["coercivity_peak"], res["interaction_peak"])  # fmt: skip
    if not fields or not isinstance(image, VoxelImage):
        return
    for step, m in zip(kept, states, strict=True):
        arrays = [image.with_data(np.asarray(m[..., k], dtype=np.float32), name=f"m_{a}")
                  for k, a in enumerate("xyz")]  # fmt: skip
        target = Path(f"{path_stem}_{step + 1}.vti")
        io.write_vti(target, [image.with_data(image.data, name="phase"), *arrays])
    if states:
        log.info("the domains of %d steps of the loop: %s_<step>.vti", len(states),
                 path_stem.name)  # fmt: skip


def _write_cracks(res: dict, image, path_stem: Path, tables=(), fields: bool = False) -> None:
    """The effective crack energies along each normal: their rows (``.csv`` and the other
    formats of the tables) and, with the ``fields``, their cracks (``.vti``: the phases and
    ``crack_<normal>``, the norm of the field of each crack, 0 away from it)."""
    cracks = res.pop("cracks")
    rows = []
    for name, crack in cracks.items():
        row = crack.to_dict()
        normal, phases = row.pop("normal"), row.pop("phases")
        row = {"name": name, **dict(zip(("nx", "ny", "nz"), normal, strict=True)), **row}
        for phase in dict.fromkeys(p for c in cracks.values() for p in map(str, c.phases)):
            share = phases.get(phase, {"area": 0.0, "energy": 0.0})
            row.update({f"{k}_{phase}": v for k, v in share.items()})
        rows.append(row)
        log.info("the effective crack energy along %s: %.6g (%.6g to %.6g; mean toughness "
                 "%.6g)", name, crack.energy, crack.lower, crack.upper, crack.mean)  # fmt: skip
    write_rows(_file(path_stem, ".csv"), rows)
    for fmt in tables:
        write_table(_file(path_stem, f".{fmt}"), rows)
    if fields and isinstance(image, VoxelImage):
        kept = [c.crack.with_data(c.crack.data, name=f"crack_{name}")
                for name, c in cracks.items() if c.crack is not None]  # fmt: skip
        target = _file(path_stem, ".vti")
        io.write_vti(target, [image.with_data(image.data, name="phase"), *kept])
        log.info("the cracks: %s", target.name)


def _write_fronts(res: dict, path_stem: Path, tables=()) -> None:
    """The toughness of each plane for the cracks held in it, by rows (``.csv`` and the other
    formats of the tables), and that of the specimens cut in the planes (``_specimens.csv``)."""
    rows = []
    for name, front in res.pop("planes").items():
        for i, plane in enumerate(front.planes):
            row = {"name": name, "normal": front.normal, "growth": front.growth}
            row.update(plane=int(plane), toughness=float(front.toughness[i]),
                       mean=float(front.mean[i]))  # fmt: skip
            if front.measured.shape[1]:
                row["measured"] = float(front.measured[i, 0])
            if front.steady is not None:  # (the fronts that leave bridges behind)
                row.update(steady=bool(front.steady[i]), zone=float(front.zone[i]))
            rows.append(row)
        log.info("the toughness of the planes normal to %s for the cracks that grow along %s: %.6g "
                 "(%.6g to %.6g; mean toughness %.6g)", front.normal, front.growth, front.average,
                 front.least, front.toughness.max(), front.mean.mean())  # fmt: skip
    write_rows(_file(path_stem, ".csv"), rows)
    for fmt in tables:
        write_table(_file(path_stem, f".{fmt}"), rows)
    sizes = res.pop("specimens")
    specimens = [{"name": name, **row} for name, size in sizes.items() for row in size.rows()]
    if specimens:
        write_rows(Path(f"{path_stem}_specimens.csv"), specimens)
    for name, size in sizes.items():
        log.info("%s: the toughness of a wide specimen %.6g (+- %.2g); one within the error is "
                 "%.4g wide", name, size.limit, size.limit_error, res[f"width_{name}"])  # fmt: skip


def _write_onsets(res: dict, path_stem: Path, tables=()) -> None:
    """The first cracks of a cell, by rows (``.csv`` and the other formats of the tables): one
    for each macroscopic stress and each size of the cell."""
    rows = []
    for name, cracks in res.pop("cracks").items():
        rows += [{"stress": name, **crack.to_dict()} for crack in cracks]
        for crack in cracks:
            found = crack.onset
            if crack.path is not None:
                x, y = crack.path.start
                text = f"load {found.load:.5g}, length {found.length:.4g}, from ({x:.4g}, {y:.4g})"
                text += "" if found.resolved else " (not resolved: beyond the path)"
            else:  # (an infinite load, or a load of zero)
                text = "none" if found.load > 0 else "load 0, the pores cut the cell in two"
            log.info("the first crack under the stress %s, the cell of size %g: %s", name,
                     crack.size, text)  # fmt: skip
    write_rows(_file(path_stem, ".csv"), rows)
    for fmt in tables:
        write_table(_file(path_stem, f".{fmt}"), rows)


def _mesh_fractions(mesh: TetMesh | TriMesh, materials) -> dict[int, float]:
    """Volume fractions of the phases of a mesh; a phase left out of the mesh (the pores
    of porous media) takes the rest of the box."""
    fractions = mesh.phase_fractions()
    absent = [p for p in materials if p not in fractions]
    if len(absent) == 1:
        fractions[absent[0]] = max(0.0, 1.0 - sum(fractions.values()))
    return dict(sorted(fractions.items()))


def _homogenize(
    sample,
    spec: HomogenizationSpec,
    stem: str,
    outdir: Path,
    grains=None,
    quantities=(),
    *,
    keep=False,
    tables=(),
    entries=(),
    gaps: dict | None = None,
):
    """Apparent properties of one sample (mesh or image; ``grains``: labels and
    orientations of the grains of an image): wide values, long rows and the results.
    ``quantities`` (:class:`~morphogen.homogenization.paths.PathQuantity`) of the loading
    paths add long rows (``property``, ``bc``, ``value``) for the statistics of RVE
    studies, as do the ``entries`` ``(property, entry)`` of the strong couplings and of the
    harmonic properties (rows ``<property>.<entry>``). ``keep``: the fields kept for the
    figures and videos (true, or ``"steps"`` for the loading paths); ``tables``: formats of
    the curves of the paths besides .csv. ``gaps``: the image with its thin gaps, which takes
    the place of the sample in the computation (:func:`_thin_gaps`)."""
    extra = {} if grains is None else {"grains": grains[0], "orientations": grains[1]}
    if isinstance(sample, TriMesh):  # the elastic problems of the plane
        extra["plane"] = spec.plane
    # the fatigue of a cycle and the criterion of Beremin read the stresses of each step
    judged = spec.fatigue or spec.beremin
    fields = "steps" if keep == "steps" or judged else bool(spec.fields or keep)
    values: dict = {}
    rows: list[dict] = []
    if spec.method == "levels":  # a hierarchy (the sample its realization), level by level
        law = _levels(sample, spec)
        results = dict(law.effective.results)
        values.update({f"levels.{k}": v for k, v in law.entries().items()
                       if k.startswith(("level_", "branch_"))})  # fmt: skip
        if spec.levels.get("buckling"):
            values.update(_level_buckling(sample, spec))
    else:
        solved = {"sample": sample, "materials": spec.materials, **extra} if gaps is None else gaps
        results = homogenize(**solved, **spec.options(), fields=fields)
    for key, res in results.items():
        if isinstance(res, PathResult):
            if spec.fatigue and res.name == spec.fatigue["path"] and res.fields:
                cycle = path_fatigue(res, spec.fatigue["criteria"], cycle=spec.fatigue["cycle"],
                                     distance=spec.fatigue.get("distance"))  # fmt: skip
                res.scalars.update({f"fatigue_{n}": v for n, v in cycle.components().items()})
                # with the fields of the end of the path, for its figures
                res.fields[max(res.fields)].update(cycle.fields())
                target = outdir / f"{stem}_{key.replace('.', '_')}_fatigue.vtu"
                written = write_path_fields(target, res.support, cycle.fields())
                log.info(
                    "fatigue of %s: largest utilization %.4g, factor of safety %.4g, %.3g %% "
                    "of the points beyond their limit%s; fields: %s",
                    key, cycle.largest, cycle.safety, 100 * cycle.fraction(),
                    "" if cycle.life is None else f", shortest life {cycle.shortest:.4g} cycles",
                    written.name,
                )  # fmt: skip
            if spec.beremin and res.name == spec.beremin["path"] and res.fields:
                found = path_beremin(res, spec.beremin["criterion"],
                                     orientations=_point_orientations(sample, grains))  # fmt: skip
                res.series.update(found.series(res.times) or {})
                res.fields[max(res.fields)].update(found.fields())
                target = outdir / f"{stem}_{key.replace('.', '_')}_beremin.vtu"
                written = write_path_fields(target, res.support, found.fields())
                log.info(
                    "cleavage of %s (Beremin): largest Weibull stress %.5g, probability of "
                    "failure %.4g; field: %s",
                    key, found.largest, float(found.probability[-1]), written.name,
                )  # fmt: skip
            values.update({f"{key}.{n}": v for n, v in res.components().items()})
            rows.append(res.row())
            for q in quantities:
                if q.path == res.name and q.bc in (None, res.bc):
                    rows.append({"property": q.name, "bc": res.bc, "value": q.of(res)})
            write_rows(outdir / f"{stem}_{key.replace('.', '_')}.csv", res.rows())
            for fmt in tables:
                write_table(outdir / f"{stem}_{key.replace('.', '_')}.{fmt}", res.rows())
            ends = res.path.times[1:]  # the fields of the files: at the ends of the segments
            kept = [(t, a) for t, a in sorted(res.fields.items()) if np.isclose(t, ends).any()]
            for k, (t, arrays) in enumerate(kept if spec.fields else []):
                target = outdir / f"{stem}_{key.replace('.', '_')}_{k + 1}.vtu"
                written = write_path_fields(target, res.support, arrays)
                log.info("fields of %s at time %g: %s", key, t, written.name)
            continue
        if isinstance(res, (Apparent, Response)):
            if isinstance(res, Apparent):
                values[key] = res.value
            else:
                values.update({f"{key}.{n}": v for n, v in res.components().items()})
            rows.append(res.row())
            if spec.fields and res.solution.fields is not None:
                _write_fields(res, outdir / f"{stem}_{key.replace('.', '_')}")
        else:
            pores, velocity = res.pop("pores", None), res.pop("velocity", None)
            if spec.fields and pores is not None and velocity is not None:
                written = _write_flow(pores, velocity, outdir / f"{stem}_{key.replace('.', '_')}")
                log.info("the velocities of the flows of %s: %s", key, written.name)
            named = {}
            prop, _, bc = key.partition(".")
            worst = res.pop("field", None) if prop == "worst_stress" else None
            if spec.fields and worst is not None:
                target = outdir / f"{stem}_{key.replace('.', '_')}.vtu"
                written = write_path_fields(target, worst.support, worst.fields())
                log.info("the worst stresses of %s and their loadings: %s", key, written.name)
            if prop in MICROMAGNETIC:  # the loop, and its domains with the fields
                _write_loop(res, sample, outdir / f"{stem}_{key.replace('.', '_')}",
                            tables, spec.fields)  # fmt: skip
            if prop == "crack_front":  # the toughness of its planes
                _write_fronts(res, outdir / f"{stem}_{key.replace('.', '_')}", tables)
            elif prop == "crack_onset":  # the first cracks of its cell
                _write_onsets(res, outdir / f"{stem}_{key.replace('.', '_')}", tables)
            elif prop in CRACK:  # the energies of its normals, and their cracks with the fields
                _write_cracks(res, sample, outdir / f"{stem}_{key.replace('.', '_')}",
                              tables, spec.fields)  # fmt: skip
            if prop in COUPLED:  # the tensors of a coupled law, by name
                named = coupled_entries(res)
            elif PHYSICS[prop] in ("harmonic", "flow", "magnetic_curve", "micromagnetic", "crack"):
                named = {}  # (their entries, by name)
            elif prop in PLATES:  # A11.., B.., D.. and the moduli, as laminates name them
                from morphogen.homogenization.panels import panel_entries
                from morphogen.homogenization.plate_buckling import buckling_entries
                from morphogen.homogenization.plate_collapse import collapse_entries
                from morphogen.homogenization.plate_strength import strength_entries
                from morphogen.homogenization.plates import (
                    bowing_entries,
                    conductance_entries,
                    inertance_entries,
                    permeance_entries,
                    plate_entries,
                    shear_entries,
                    sound_entries,
                )

                entries_of = {"plate_stiffness": plate_entries,
                              "plate_shear": shear_entries,
                              "plate_sound": sound_entries,
                              "plate_strength": strength_entries,
                              "plate_collapse": collapse_entries,
                              "plate_buckling": buckling_entries,
                              "plate_panel": panel_entries,
                              "plate_conductance": conductance_entries,
                              "plate_bowing": bowing_entries,
                              "plate_permeance": permeance_entries,
                              "plate_inertance": inertance_entries}[prop]  # fmt: skip
                named = entries_of(res)
            elif prop == "worst_stress":  # and the components of the loading of its peak
                named = {f"loading_{n}": float(res["loading"][a, b])
                         for (a, b), n in zip(VOIGT, VOIGT_NAMES, strict=True)}  # fmt: skip
                named["phase"] = float(res["phase"])
            elif prop not in ("thermal_expansion", "swelling"):  # theirs are named A.., B..
                named = matrix_entries(res["tensor"], "C")
            if "compliance" in res and prop not in PLATES:  # of the stiffness: S = C^-1
                named.update(matrix_entries(res["compliance"], "S"))
            named.update({n: v for n, v in res.items() if isinstance(v, float)})
            values.update({f"{key}.{k}": v for k, v in named.items()})
            for name, entry in entries:  # the scalar results of the statistics of RVE studies
                if name == prop and entry in named:
                    rows.append({"property": f"{prop}.{entry}", "bc": bc, "value": named[entry]})
    if spec.method == "levels":  # those of the cell of the first level
        fractions = dict(law.effective.fractions)
    elif isinstance(sample, (TetMesh, TriMesh)):
        fractions = _mesh_fractions(sample, spec.materials)
    elif isinstance(sample, LevelSetSample):
        fractions = sample.phase_fractions()
    else:
        fractions = phase_fractions(sample)
    for phase, fraction in fractions.items():
        values.setdefault(f"fraction_{phase}", fraction)
    present = {p: f for p, f in fractions.items() if p in spec.materials}
    if spec.materials:
        values.update(normalized_values(values, present, spec.materials))
    return values, rows, results


def _conforming_mesh(micro: Microstructure, cfg: RunConfig) -> tuple[TetMesh | TriMesh, dict]:
    """The conforming mesh of a realization: tetrahedra, or triangles of the plane
    (``mesh.plane``, by default for the columnar grains of tessellations of coplanar
    germs), and its summary."""
    homog = cfg.homogenization
    porous = homog.void_phases if homog is not None else set()
    if homog is not None and "hydraulic_permeability" in homog.properties:
        porous = set()  # the flow through the pores: meshed with the solid
    started = time.perf_counter()
    if cfg.mesh.plate is not None:  # the cell of a plate: its layers over all the phases
        from morphogen.homogenization.plates import plate_cell

        heights, phases = cfg.mesh.plate_layers(float(micro.domain.lower[2]))
        mesh = plate_cell(plane_mesh(micro, **cfg.mesh.plane_kwargs(set())), heights, phases)
    elif cfg.mesh.on_plane(micro):
        mesh = plane_mesh(micro, **cfg.mesh.plane_kwargs(porous))
    else:
        mesh = conforming_mesh(micro, **cfg.mesh.kwargs(porous))
    q = mesh.quality()
    info = {
        "mesh_nodes": mesh.n_nodes,
        "mesh_elements": mesh.n_elements,
        "mesh_order": mesh.order,
        "mesh_quality_min": float(q.min()) if q.size else float("nan"),
        # the whole of the meshing (the meshes of the plane time none of their steps)
        "mesh_time_s": round(time.perf_counter() - started, 3),
    }
    return mesh, info


def _process(
    micro: Microstructure,
    cfg: RunConfig,
    stem: str,
    outdir: Path,
    measures,
    index: int = 0,
    *,
    homogenize: bool = True,
) -> tuple[dict, list[dict]]:
    """Write the files of one realization (the ``index``-th of the run: the first ones
    have figures and videos); return its measurements and the rows of its apparent
    properties (none without ``homogenize``: a window study solves its realization
    itself)."""
    out = cfg.outputs
    for fmt in out.geometry:
        io.save_microstructure(micro, outdir / f"{stem}.{fmt}")
    homog = cfg.homogenization
    fe = homog is not None and homog.method == "fe"
    xfem = homog is not None and homog.method == "xfem"
    levels = homog is not None and homog.method == "levels"  # a hierarchy, level by level
    viz = cfg.visualization
    viz = viz if viz is not None and index < viz.realizations else None
    values: dict = {}
    mesh = None
    fibres = None
    if homog is not None and homog.misaligned and homogenize:
        try:  # (before the mesh: a structure without fibres fails at once)
            fibres = fibre_directions(micro)
        except ValueError as error:
            raise ValueError(f"{stem}: homogenization.misaligned: {error}") from None
    shown = viz is not None and viz.shows("mesh")
    foam = out.openfoam is not None and out.openfoam.get("sample") == "mesh"
    if cfg.mesh is not None and (
        fe
        or out.conforming_mesh
        or "volume_fraction" in measures
        or shown
        or out.code_aster is not None
        or foam
    ):
        mesh, info = _conforming_mesh(micro, cfg)
        checkpoint()  # a stop after the mesh (morphogen.stopping)
        values.update(info)
        plane = isinstance(mesh, TriMesh)
        if plane and (out.code_aster is not None or foam):
            raise ValueError(
                f"{stem}: a mesh of the plane (the columnar grains of coplanar germs); the "
                "files of Code_Aster and of OpenFOAM take tetrahedra (mesh.plane: false)"
            )
        kind = "tri" if plane else "tet"
        for fmt in out.conforming_mesh:
            # Abaqus inputs with the materials of the phases (MFront laws for the nonlinear,
            # and for all in finite strains; the elastic ones of the plane elements)
            extra = {}
            if fmt == "inp" and homog is not None:
                extra = {"materials": homog.materials}
                if not plane:
                    extra["kinematics"] = _kinematics(homog)
            elif fmt in ("k", "ans") and homog is not None:
                extra = {"materials": homog.materials}
            target = outdir / f"{stem}_{kind}.{fmt}"
            try:
                io.save_mesh(mesh, target, **extra)
            except ValueError as error:
                if not (plane and extra):
                    raise
                log.warning("%s: the plane elements without materials (%s)", target.name, error)
                io.save_mesh(mesh, target)
        if out.periodic_pairs and mesh.periodic:
            io.write_periodic_pairs(outdir / f"{stem}_{kind}_periodic.csv", mesh)
        if out.periodic_equations and mesh.periodic:
            io.write_periodic_equations(outdir / f"{stem}_{kind}_equations.inp", mesh)
        if out.code_aster is not None:  # the study of the apparent properties of the mesh
            io.write_code_aster(outdir / f"{stem}_aster", mesh, homog.materials, name=stem,
                                **out.code_aster)  # fmt: skip
        if foam:
            options = {k: v for k, v in out.openfoam.items() if k != "sample"}
            io.write_openfoam(outdir / f"{stem}_openfoam", mesh, **options)
    if out.neper:
        io.write_neper(outdir / stem, micro)
    exact = [m for m in measures if m in _exact_names()]
    if exact:  # on the implicit geometry of the realization itself, without voxels
        from morphogen.morphology.measures import measure_exact

        values.update(measure_exact(micro, exact, seed=index))
    morph = [m for m in measures if m in _measure_names()]
    use_image = cfg.voxels is not None and (
        out.needs_voxels
        or bool(morph)
        or (homog is not None and not fe and not xfem and not levels and homogenize)
        or cfg.diffusion is not None
        or (viz is not None and viz.shows("image", "labels"))
    )
    image = labels = None
    if use_image:
        shown = viz is not None and viz.shows("labels")
        image = _voxel_outputs(micro, cfg, stem, outdir, measures, labels=shown)
        labels = image[1]
        image = image[0]
        if morph:
            values.update(measure(image, morph, labels=labels))
    elif "volume_fraction" in measures and mesh is not None:
        values["volume_fraction"] = _mesh_fractions(
            mesh, homog.materials if homog is not None else {0: None, 1: None}
        ).get(1, 0.0)
    if cfg.diffusion is not None:
        values.update(_diffuse(image, cfg.diffusion, stem, outdir))
    fixed = None
    if cfg.printability is not None:
        printed, fixed = _printability(micro, cfg, stem, outdir)
        values.update(printed)
    if cfg.outputs.beams or cfg.outputs.toolpath is not None:
        values.update(_printing_files(micro, cfg, stem, outdir, fixed))
    if cfg.strand_mechanics is not None:
        values.update(_strand_mechanics(micro, cfg, stem, outdir))
    if cfg.coextrusion is not None:
        values.update(_coextrusion(micro, cfg, stem, outdir))
    fe_rows: list[dict] = []
    results = None
    if homog is not None and homogenize:
        sample = micro if levels else mesh if fe else image
        if xfem:  # the level set on the grid of the voxels section, cut by the interfaces
            grid = cfg.voxels
            sample = LevelSetSample.of(micro, grid.shape, spacing=grid.voxel_size)
        grains = None
        if not fe and not xfem and not levels and _oriented(micro, homog):
            # crystals turned by the orientations of the grains of the image
            if labels is None:
                labels = micro.labels(grid=image.grid())
            grains = (labels, getattr(micro, "orientations", None))
        gaps = _thin_gaps(micro, image, homog) if sample is image else None
        quantities = path_quantities(cfg.rve.properties, homog) if cfg.rve is not None else []
        entries = property_entries(cfg.rve.properties, homog) if cfg.rve is not None else []
        keep = viz.fields() if viz is not None else False
        fe_values, fe_rows, results = _homogenize(
            sample,
            homog,
            stem,
            outdir,
            grains,
            quantities,
            keep=keep,
            tables=out.tables,
            entries=entries,
            gaps=gaps,
        )
        values.update(fe_values)
        if fibres is not None:
            values.update(_misaligned(results, *fibres, stem))
        if out.shell_section:
            _write_section(results, outdir, stem)
    if viz is not None:
        from morphogen.viz.workflow import visualize

        visualize(viz, stem, outdir, image=image, labels=labels, mesh=mesh, results=results)
    return values, fe_rows


def _levels(micro: Microstructure, spec: HomogenizationSpec):
    """The effective law of a hierarchy, homogenized level by level from the smallest
    (method 'levels': :func:`~morphogen.homogenization.hierarchy.homogenize_levels`)."""
    from morphogen.homogenization.hierarchy import homogenize_levels

    law = homogenize_levels(micro, spec.materials, properties=spec.properties,
                            shape=spec.levels.get("shape", 32), depth=spec.levels.get("depth"),
                            solver=spec.solver, tol=spec.tolerance,
                            maxiter=spec.max_iterations, device=spec.device)  # fmt: skip
    for level in law.levels:
        log.info("level %d of the hierarchy: %s voxels, fractions %s", level.level,
                 "x".join(map(str, level.shape)),
                 {p: round(f, 4) for p, f in level.fractions.items()})  # fmt: skip
    return law


def _level_buckling(micro: Microstructure, spec: HomogenizationSpec) -> dict:
    """The stress at which each level of a hierarchy of lattices of struts buckles under a
    compression along z, the struts of its last level of the material of phase 1
    (``homogenization.levels.buckling``): the results ``levels.buckling...``."""
    from morphogen.homogenization.hierarchy_buckling import level_buckling

    solid = spec.materials.get(1)
    if solid is None or solid.void or solid.young is None or solid.poisson is None:
        raise ValueError("homogenization.levels.buckling: the struts of phase 1, of an "
                         "isotropic material (young, poisson)")  # fmt: skip
    found = level_buckling(micro, float(solid.young), float(solid.poisson),
                           yield_stress=spec.levels.get("yield_stress"))  # fmt: skip
    log.info("the hierarchy fails under %.5g (compression along z): %s", found.factor,
             found.governs)  # fmt: skip
    return {f"levels.buckling.{k}": v for k, v in found.entries().items()}


def _write_section(results: dict, outdir: Path, stem: str) -> None:
    """The section of the homogenized plate of a realization for Abaqus
    (``outputs.shell_section``, ``<stem>_section.inp``): its stiffness, and its transverse
    shear with ``plate_shear``."""
    res = results.get("plate_shear.periodic") or results.get("plate_stiffness.periodic")
    if not res or "tensor" not in res:
        return
    written = io.write_abaqus_section(outdir / f"{stem}_section.inp", res, elset="PLATE",
                                      comment=f"the plate of {stem}")  # fmt: skip
    log.info("the section of the plate for Abaqus: %s", written.name)


def _misaligned(results: dict, directions, volumes, stem: str) -> dict:
    """The stiffness and the transport tensors of a ply of misaligned fibres from those of
    its section (``homogenization.misaligned``): the averages of
    :func:`~morphogen.homogenization.unidirectional.misaligned_stiffness` and
    :func:`~morphogen.homogenization.unidirectional.misaligned_conductivity` (``voigt``,
    ``reuss``, ``layers``) of the tensors of the section turned along the segments of its
    fibres with their volumes, ``<property>_<average>.<bc>.<entry>``: the entries ``C11``
    ... ``C66`` of the stiffness and its engineering constants, the entries ``C11`` ...
    ``C33`` of the transport tensors and their means; and the thermal expansion of
    :func:`~morphogen.homogenization.unidirectional.misaligned_expansion` (under a uniform
    strain, a uniform stress, and of the layers) with the stiffness of the section under the
    same condition, its entries ``A11`` ... ``A12`` and their mean."""
    values = {}
    for key, res in results.items():
        prop, _, bc = key.partition(".")
        if prop == "thermal_expansion" and f"stiffness.{bc}" in results:
            stiffness = results[f"stiffness.{bc}"]["tensor"]
            averages = misaligned_expansion(stiffness, res["tensor"], directions, volumes)
            for average, tensor in averages.items():
                named = {f"A{n}": float(tensor[a, b])
                         for (a, b), n in zip(VOIGT, VOIGT_NAMES, strict=True)}  # fmt: skip
                named["mean"] = float(np.trace(tensor) / 3.0)
                values.update({f"{prop}_{average}.{bc}.{k}": v for k, v in named.items()})
            log.info(
                "%s: the axial thermal expansion of the misaligned ply (%s): %.5g of the "
                "layers, %.5g under a uniform stress, %.5g under a uniform strain; its "
                "section, of straight fibres, %.5g",
                stem, bc, averages["layers"][2, 2], averages["reuss"][2, 2],
                averages["voigt"][2, 2], res["tensor"][2, 2],
            )  # fmt: skip
            continue
        if prop not in TENSOR_PROPERTIES or not isinstance(res, dict):
            continue
        if prop == "stiffness":
            averages = misaligned_stiffness(res["tensor"], directions, volumes)
            axial = {k: engineering_constants(c)["E3"] for k, c in averages.items()}
            section, name = res["E3"], "modulus"
        else:
            averages = misaligned_conductivity(res["tensor"], directions, volumes)
            axial = {k: float(c[2, 2]) for k, c in averages.items()}
            section, name = float(res["tensor"][2, 2]), prop.removesuffix("_tensor")
        for average, tensor in averages.items():
            named = matrix_entries(tensor, "C")
            if prop == "stiffness":
                named.update(engineering_constants(tensor))
            else:
                named["mean"] = float(np.trace(tensor) / 3.0)
            values.update({f"{prop}_{average}.{bc}.{k}": v for k, v in named.items()})
        log.info(
            "%s: the axial %s of the misaligned ply (%s) between %.5g (Reuss) and %.5g "
            "(Voigt), %.5g of layers; its section, of straight fibres, %.5g",
            stem, name, bc, axial["reuss"], axial["voigt"], axial["layers"], section,
        )  # fmt: skip
    return values


def _oriented(micro: Microstructure, homog: HomogenizationSpec) -> bool:
    """Whether the materials include crystals, or phases of anisotropic toughness, and the
    microstructure orients its grains (their labels are enough for the toughness of the grain
    boundaries)."""
    crystals, turned = any_oriented(homog.materials), getattr(micro, "orientations", None)
    cracks = [c for c in (homog.crack_energy, homog.crack_front) if c is not None]
    if cracks and not crystals and micro.has_labels:
        from morphogen.fracture.crack_energy import needs_grains

        return any(needs_grains(options) for options in cracks)
    return crystals and turned is not None


def _thin_gaps(micro: Microstructure, image, homog: HomogenizationSpec) -> dict | None:
    """The sample of an image of beads whose thin gaps are kept
    (:func:`morphogen.homogenization.gaps.gap_sample`), for the linear elasticity and
    conduction of isotropic beads in a void; None for the other models, and with a warning
    where the image closes gaps and the problem is another one."""
    from morphogen.homogenization.gaps import gap_sample, isotropic

    if not hasattr(micro, "thin_gaps"):
        return None
    grid = image.grid()
    width = micro.thin_gaps(grid=grid)[0]
    if not width.any():
        return None
    linear = {"stiffness", "bulk_modulus", "shear_modulus", "conductivity", "conductivity_tensor"}
    beads = [homog.materials.get(int(p)) for p in micro.implicit_phases() if p]
    void = homog.materials.get(0)
    if (np.issubdtype(np.asarray(image.data).dtype, np.integer) and not homog.paths
            and set(homog.properties) <= linear and void is not None and void.void
            and all(m is not None and not m.void and isotropic(m) for m in beads)):  # fmt: skip
        return gap_sample(micro, homog.materials, grid=grid)
    log.warning("the image closes the gaps thinner than its voxels beside the contacts of the "
                "beads (%.2g %% of its voxels): the properties across the beads come out too "
                "large", 100.0 * float(np.mean(width > 0)))  # fmt: skip
    return None


def _kinematics(homog: HomogenizationSpec) -> str:
    """The kinematics of the loading paths of a run (and of its exports)."""
    return homog.nonlinear.get("kinematics", "small")


def _diffuse(image, spec, stem: str, outdir: Path) -> dict:
    """Transient diffusion in the image: the uptake curve (``<stem>_diffusion.csv``: the
    mean concentration, its ratio to saturation and the mean of each phase), the fields
    at the times (``<stem>_diffusion_<k>.vti``); returns the relative uptakes."""
    from morphogen.coupling.diffusion import transient_diffusion

    res = transient_diffusion(
        image,
        spec.diffusivity,
        spec.times,
        solubility=spec.solubility,
        exposed=spec.exposed,
        boundary=spec.boundary(),
        initial=spec.initial,
        consumption=spec.consumption,
        steps=spec.steps,
    )
    labels = np.asarray(image.data)
    rows = []
    for k, t in enumerate(res.times):
        row = {
            "time": float(t),
            "uptake": float(res.uptake[k]),
            "relative_uptake": float(res.relative_uptake[k]),
        }
        for p in np.unique(labels):
            row[f"c_{int(p)}"] = float(res.fields[k][labels == p].mean())
        rows.append(row)
        if spec.fields:
            target = outdir / f"{stem}_diffusion_{k + 1}.vti"
            io.write_vti(
                target, image.with_data(res.fields[k].astype(np.float32), name="concentration")
            )
    write_rows(outdir / f"{stem}_diffusion.csv", rows)
    return {
        f"diffusion.relative_uptake_{k + 1}": float(v) for k, v in enumerate(res.relative_uptake)
    }


def _voxel_outputs(
    micro: Microstructure, cfg: RunConfig, stem: str, outdir: Path, measures, labels=False
):
    """Voxel image of a realization and the files derived from it; returns the image
    and the cell labels (tessellations, grain structures) when needed (``labels``: for
    the figures and videos). With ``voxels.section``, the image, the labels and the
    level sets are those of one layer of voxels of the volume (the surfaces stay those
    of the volume)."""
    out = cfg.outputs
    vox = cfg.voxels
    volume = micro.voxelize(**vox.kwargs())
    grid = volume.grid()  # of the volume: the fields of a section are its layers
    image = vox.layer(volume)
    wanted = labels or out.labels or out.mesh or out.damask or "cells" in measures
    labels = None
    if micro.has_labels and wanted:
        labels = vox.layer(micro.labels(grid=grid))
    if out.damask:
        homog = cfg.homogenization
        io.write_damask(
            outdir / f"{stem}_damask",
            labels,
            micro.orientations,
            micro.cell_phases,
            materials=homog.materials if homog is not None else None,
        )
    if out.amitex is not None:
        homog = cfg.homogenization
        grains = {}
        if _oriented(micro, homog):
            if labels is None:
                labels = vox.layer(micro.labels(grid=grid))
            grains = {"grains": labels.data, "orientations": micro.orientations}
        # the nonlinear materials go to AMITEX as MFront laws, along the paths only (all of
        # them in finite strains, whose runs are the paths)
        finite = _kinematics(homog) == "finite"
        nonlinear = not out.amitex.get("elastic_only") and any(
            m.nonlinear for m in homog.materials.values()
        )
        stiffness = not (nonlinear or finite) and (
            "stiffness" in homog.properties or not (homog.loadings or homog.paths)
        )
        io.write_amitex(outdir / f"{stem}_amitex", image, homog.materials,
                        loadings={} if finite else homog.loadings, paths=homog.paths,
                        stiffness=stiffness, name=stem, kinematics=_kinematics(homog), **grains,
                        **out.amitex)  # fmt: skip
    if out.openfoam is not None and out.openfoam.get("sample") != "mesh":
        options = {k: v for k, v in out.openfoam.items() if k != "sample"}
        io.write_openfoam(outdir / f"{stem}_openfoam", image, **options)
    exported = (
        vox.layer(micro.voxelize(grid=grid, supersampling=vox.supersampling))
        if (out.image and vox.supersampling > 1)
        else image
    )
    for fmt in out.image:
        io.save_image(exported, outdir / f"{stem}.{fmt}")
    for fmt in out.labels:
        if labels is None:
            raise ValueError(
                "outputs.labels: only tessellations and grain structures have cell labels"
            )
        io.save_image(labels, outdir / f"{stem}_labels.{fmt}")
    several = micro.implicit_phases() != [0, 1]  # one implicit function per phase
    if out.level_set:
        for suffix, field in implicit_functions(micro, grid=grid):
            for fmt in out.level_set:
                io.save_image(vox.layer(field), outdir / f"{stem}_levelset{suffix}.{fmt}")
    if out.mesh:
        mesh = voxel_mesh(image, phases=out.mesh_phases, labels=labels)
        homog = cfg.homogenization
        extra = {}
        if homog is not None:  # Abaqus inputs with the materials (and grains) of the run
            extra.update(materials=homog.materials, kinematics=_kinematics(homog))
            if labels is not None and _oriented(micro, homog):
                extra["orientations"] = micro.orientations
        for fmt in out.mesh:
            options = extra if fmt == "inp" else {}
            if fmt in ("k", "ans") and "materials" in extra:
                options = {"materials": extra["materials"]}
            io.save_mesh(mesh, outdir / f"{stem}.{fmt}", **options)
        if out.periodic_pairs:
            io.write_periodic_pairs(outdir / f"{stem}_periodic.csv", mesh)
        if out.periodic_equations and image.periodic and out.mesh_phases is None:
            io.write_periodic_equations(outdir / f"{stem}_equations.inp", mesh)
    if out.surface:
        _surface_outputs(micro, out, grid, stem, outdir, several, vox)
    return image, labels


def _printability(micro, cfg: RunConfig, stem: str, outdir: Path):
    """The checks of printability of a realization (the section ``printability``): the
    report ``<stem>_printability.json`` and the values of its row. Without a process, its
    measures on the voxels of the run; with a ``process``, the findings of its checks
    (``printability.process.<check>`` and ``..._passed``), the run stopped when ``strict``
    and the part is not printable, and with ``fixes`` the part made printable, written as
    ``<stem>_printable.3mf`` with its report ``<stem>_printability_fixed.json``. Returns the
    values and the voxels of the part made printable (None without fixes)."""
    from morphogen.analysis.printability import make_printable, printability

    options = dict(cfg.printability)
    process = options.pop("process", None)
    limits = options.pop("limits", {})
    fixes = options.pop("fixes", None) or ()
    strict = bool(options.pop("strict", False))
    if process is None:
        report = printability(micro, **{**cfg.voxels.kwargs(), **options})
    else:
        options.setdefault("unit", micro.domain.unit or "mm")
        report = printability(micro, process, **options, **limits)
    report.write(outdir / f"{stem}_printability.json")
    keys = ("overhang_fraction", "wall_min", "wall_median", "thin_fraction", "hole_min",
            "narrow_fraction", "islands", "island_fraction", "trapped_voids",
            "trapped_fraction")  # fmt: skip
    out = {f"printability.{k}": getattr(report, k) for k in keys if getattr(report, k) is not None}
    out["printability.printable"] = float(report.printable)
    out["printability.needs_supports"] = float(report.needs_supports)
    if report.best_build is not None:
        out["printability.best_overhang_fraction"] = report.orientations[report.best_build]
    for f in report.findings:
        out[f"printability.process.{f.check}_passed"] = float(f.passed)
        if f.value is not None:
            out[f"printability.process.{f.check}"] = f.value
    if strict and not report.printable:
        failed = [f.check for f in report.findings if f.severity == "error" and not f.passed]
        raise ValueError(f"{stem}: not printable by {report.process.name} ({', '.join(failed)})")
    fixed = None
    if fixes and report.process is not None:
        from morphogen.io.printing import write_part

        keep = {k: options[k] for k in ("voxel_size", "solid", "max_voxels") if k in options}
        fixed = make_printable(micro, report.process, fixes=fixes, build=report.build,
                               unit=report.unit, **keep)  # fmt: skip
        again = printability(fixed, report.process, unit=report.unit, build=report.build)
        again.write(outdir / f"{stem}_printability_fixed.json")
        write_part(fixed, outdir / f"{stem}_printable.3mf",
                   unit=_unit_in_3mf(report.unit) or "millimeter")  # fmt: skip
        out["printability.fixed_printable"] = float(again.printable)
    return out, fixed


def _printing_files(micro, cfg: RunConfig, stem: str, outdir: Path, fixed=None) -> dict:
    """The printing files of a realization: its struts as a 3MF beam lattice
    (``outputs.beams``: ``<stem>_beams.3mf``) and its toolpath (``outputs.toolpath``:
    ``<stem>_toolpath.3mf``, of the part made printable when there is one, by the process of
    the section ``printability`` unless another is named)."""
    out = cfg.outputs
    values: dict = {}
    unit = micro.domain.unit or "mm"
    if out.beams:
        from morphogen.io.printing import write_part

        write_part(micro, outdir / f"{stem}_beams.3mf", beams=True,
                   unit=_unit_in_3mf(unit) or "millimeter")  # fmt: skip
    if out.toolpath is not None:
        from morphogen.printing.toolpaths import toolpath

        options = dict(out.toolpath)
        name = (options.pop("process", None) or (cfg.printability or {}).get("process")
                or "pbf_lb_m")  # fmt: skip
        path = toolpath(fixed if fixed is not None else micro, name, unit=unit, **options)
        path.write(outdir / f"{stem}_toolpath.3mf")
        values["printability.toolpath_layers"] = len(path.layers)
    return values


def _strand_mechanics(micro, cfg: RunConfig, stem: str, outdir: Path) -> dict:
    """The mechanics of the cell of a strand (``strand_mechanics``,
    :func:`~morphogen.homogenization.strands.strand_mechanics`): its wires of the materials
    of their phases, the shortest periodic cell of the layers of the realization; the
    report ``<stem>_strand.json`` (the tangent stiffness, the thin-rod theory, Papailiou's
    bounds), the curve of its bending ``<stem>_strand_bending.csv`` and the values
    ``strand.<name>`` of its row."""
    from morphogen.beams.elements import Material as WireMaterial
    from morphogen.homogenization.strands import RESULTANTS, STRAINS, strand_mechanics

    options = dict(cfg.strand_mechanics)
    table = options.pop("materials")
    geometry = micro.geometry
    phases = micro.wire_phases()
    mats = [WireMaterial(**(table["all"] if "all" in table else table[p])) for p in phases]
    res = strand_mechanics(geometry, mats, **options,
                           progress=lambda f, text: log.info("strand: %s", text))  # fmt: skip
    report = {
        "entries": res.entries(),
        "tangent": {
            "rows": list(RESULTANTS),
            "columns": list(STRAINS),
            "values": res.tangent.tolist(),
        },
        "thin_rods": {
            "rows": ["force", "torque"],
            "columns": ["axial", "twist"],
            "values": res.thin_rods.tolist(),
        },
        "bending_bounds": list(res.bounds),
        "geometry": res.cell.geometry.summary(),
    }
    (outdir / f"{stem}_strand.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if res.curve:
        write_rows(outdir / f"{stem}_strand_bending.csv", res.curve)
        for fmt in cfg.outputs.tables:
            write_table(outdir / f"{stem}_strand_bending.{fmt}", res.curve)
    log.info("strand: tension %.5g, torsion %.5g, bending %.5g (thin rods %.5g, %.5g)",
             res.tangent[0, 0], res.tangent[3, 3], res.tangent[1, 1], res.thin_rods[0, 0],
             res.thin_rods[1, 1])  # fmt: skip
    return {f"strand.{k}": v for k, v in res.entries().items()}


def _finite(value):
    """A number for JSON: None for an infinite one (a phase that stays elastic)."""
    return None if value is None or not np.isfinite(value) else float(value)


def _coextrusion(micro, cfg: RunConfig, stem: str, outdir: Path) -> dict:
    """The multiscale homogenization of a wire of accumulative drawing and bundling
    (``coextrusion``, :mod:`morphogen.homogenization.coextrusion`): the polycrystals of its
    phases (H0: their textures, their grains), the zones H1 ... Hn of its stages and the
    wire S (Gu's constants, the electrical conductivities across and along the wire with
    the size effects of the widths of the phases), and the flow of the wire in tension
    with its proof stress (iso-strain, the yield stresses of the phases); the report
    ``<stem>_coextrusion.json`` and the values ``coextrusion.<name>`` of the wire S."""
    import dataclasses

    from morphogen.homogenization.coextrusion import (
        axial_flow,
        gu_constants,
        hierarchical_wire,
        orowan_strength,
        polycrystal_material,
        proof_stress,
        size_conductivity,
    )
    from morphogen.homogenization.unidirectional import hill_moduli

    options = cfg.coextrusion
    model, sizes, n = micro.model, micro.sizes, micro.stages
    core = float(model.core)
    stacking = {1: sizes.tube if core > 0.0 else sizes.filament}
    stacking.update({2 + k: w for k, w in enumerate(sizes.channels)})
    if core > 0.0:
        stacking[n + 3] = sizes.core
    widths = {**stacking, **options["widths"]}
    f = np.asarray(model.fractions, dtype=float)
    f = f / f.sum()
    fractions = {1: f[0] * (1.0 - core), **{2 + k: f[1 + k] for k in range(n + 1)}}
    if core > 0.0:
        fractions[n + 3] = f[0] * core
    phases = sorted(stacking)
    names = model.active_phases()
    h0, rows = {}, {}
    for p in phases:
        material = options["materials"][p]
        bare = dataclasses.replace(material, conductivity=None, conductivities=None,
                                   electrical_conductivity=None, expansion=None)  # fmt: skip
        poly = polycrystal_material(bare, options["textures"].get(p),
                                    aspect=options["grain_aspect"])  # fmt: skip
        rule = options["conduction"].get(p)
        own = material.electrical_conductivity
        bulk = sigma = None
        if rule is not None:
            bulk = rule["bulk"]
            sigma = size_conductivity(bulk, widths[p], rule["free_path"])
        elif own is not None and np.allclose(own, np.ravel(own)[0]):
            bulk = sigma = float(np.ravel(own)[0])
        h0[p] = dataclasses.replace(poly, conductivity=sigma)
        rows[p] = {"name": names[p], "fraction": float(fractions[p]), "width": float(widths[p]),
                   "width_of_the_stacking": float(stacking[p]),
                   **gu_constants(hill_moduli(poly)),
                   "electrical_conductivity_bulk": bulk, "electrical_conductivity": sigma,
                   "free_path": rule["free_path"] if rule is not None else None}  # fmt: skip
    wire = hierarchical_wire(h0[1], [h0[2 + k] for k in range(n + 1)], model.fractions,
                             core=h0.get(n + 3), core_share=core,
                             transverse_shear=options["transverse_shear"])  # fmt: skip
    scales = wire.constants()
    report = {"units": {**options["units"], "length_metres": options["length_unit"]},
              "geometry": sizes.to_dict(), "phases": {str(p): rows[p] for p in phases},
              "scales": scales}  # fmt: skip
    values = {f"coextrusion.{k}": v for k, v in scales["S"].items()}
    if options["strength"] is not None:
        strengths = {}
        for p in phases:
            rule = options["strength"][p]
            strengths[p] = (orowan_strength(widths[p], **rule) if isinstance(rule, dict)
                            else float(rule))  # fmt: skip
            rows[p]["strength"] = _finite(strengths[p])
        moduli = [rows[p]["E1"] for p in phases]
        limits = [strengths[p] for p in phases]
        shares = [fractions[p] for p in phases]
        proof = proof_stress(moduli, limits, shares)
        strains = np.linspace(0.0, 0.02, 41)
        report["proof_stress"] = _finite(proof)
        flow = axial_flow(moduli, limits, shares, strains)
        report["flow"] = {"strain": strains.tolist(), "stress": flow.tolist()}
        values["coextrusion.proof_stress"] = proof
    (outdir / f"{stem}_coextrusion.json").write_text(json.dumps(report, indent=2),
                                                      encoding="utf-8")  # fmt: skip
    s = scales["S"]
    log.info("coextrusion: %d filaments, E1 %.5g, conductivity along %s, proof stress %s",
             micro.n_filaments, s["E1"], s.get("conductivity_axial", "-"),
             values.get("coextrusion.proof_stress", "-"))  # fmt: skip
    return values


def _surface_outputs(micro, out, grid, stem: str, outdir: Path, several: bool, vox) -> None:
    """The closed surfaces of a realization: by default, that of the phase 1 of two phases,
    or of each phase but the last; with ``outputs.surface.phases``, the bodies of the
    phases asked for (``all``: every phase), which tile the box
    (:func:`morphogen.mesh.surface.phase_surfaces`). STL: a file per surface; 3MF and
    STEP: one file of all the bodies, each phase a body of its own material; 3DM (Rhino):
    one file of the bodies on their layers and the axes of the members of the structure
    (:func:`morphogen.io.rhino.member_axes`)."""
    from morphogen.io.printing import write_3mf, write_step

    phases = out.surface_phases
    if phases is not None:
        chosen = micro.implicit_phases() if phases == "all" else [int(k) for k in phases]
        bodies = phase_surfaces(micro, chosen, grid)
        names = {k: micro.model.active_phases().get(k, f"phase {k}") if micro.model else
                 f"phase {k}" for k in chosen}  # fmt: skip
    elif several:  # the surface of each phase but the last (that of the others together)
        chosen = micro.implicit_phases()[:-1]
        bodies = {k: surface_mesh(micro.phase_level_set(k, grid=grid)) for k in chosen}
        names = {k: f"phase {k}" for k in chosen}
    else:
        try:
            field = micro.level_set(grid=grid)
        except NotImplementedError:
            field = micro.voxelize(grid=grid, supersampling=max(2, vox.supersampling))
        bodies, names = {1: surface_mesh(field)}, {1: "solid"}
    single = phases is None and not several
    for fmt in out.surface:
        if fmt == "3mf":
            write_3mf(outdir / f"{stem}.3mf", [(names[k], b) for k, b in bodies.items()],
                      unit=out.surface_unit)  # fmt: skip
        elif fmt == "step":
            write_step(outdir / f"{stem}.step", [(names[k], b) for k, b in bodies.items()],
                       unit=out.surface_unit)  # fmt: skip
        elif fmt == "3dm":  # Rhino: the bodies on their layers, the axes of the members
            from morphogen.io.rhino import member_axes, write_3dm

            write_3dm(
                outdir / f"{stem}.3dm",
                [(names[k], b) for k, b in bodies.items()],
                axes=member_axes(micro),
                unit=out.surface_unit,
                metadata={"model": micro.model.to_config()} if micro.model else None,
            )
        elif single:
            io.save_mesh(bodies[1], outdir / f"{stem}.{fmt}")
        else:
            for k, body in bodies.items():
                io.save_mesh(body, outdir / f"{stem}_phase{k}.{fmt}")


def _measure_names():
    from morphogen.analysis.measures import MEASURES

    return MEASURES


def _exact_names():
    from morphogen.morphology.measures import EXACT_MEASURES

    return EXACT_MEASURES


def _manifest(cfg: RunConfig, outdir: Path, extra: dict) -> Path:
    try:
        theory = cfg.model.theory(cfg.domain)
    except (ValueError, NotImplementedError):
        theory = {}
    data = {
        "versions": versions(),
        "config": cfg.source,
        "seed": cfg.seed,
        "model": cfg.model.to_config(),
        "theory": theory,
        **extra,
    }
    homog = cfg.homogenization
    if homog is not None and "stiffness" in homog.properties:  # of its columns C.., S..
        data["stiffness_notation"] = NOTATION
    if homog is not None and homog.library:  # the materials of the library and their values
        data["library"] = homog.library
    if cfg.outputs.database is not None:
        data["database"] = str(Path(cfg.outputs.database).resolve())
    path = outdir / "run.json"
    if "task" in extra and extra["task"]["n"] > 1:
        path = outdir / f"run_task{extra['task']['id']}of{extra['task']['n']}.json"
    path.write_text(json.dumps(to_jsonable(data), indent=2) + "\n", encoding="utf-8")
    return path


def _check_task(task_id: int, n_tasks: int) -> None:
    if n_tasks < 1 or not 0 <= task_id < n_tasks:
        raise ValueError(f"task id {task_id} must lie in [0, {n_tasks})")


def run(
    cfg: RunConfig,
    *,
    task_id: int = 0,
    n_tasks: int = 1,
    jobs: int = 1,
    resume: bool = False,
) -> Path:
    """Execute a configuration; returns the output directory.

    ``n_tasks`` > 1 runs the share ``task_id`` of the realizations (a task of a job
    array; :func:`morphogen.parallel.merge` gathers the tasks); ``jobs`` processes run
    them on this machine; ``resume`` skips the realizations already done (see
    :mod:`morphogen.parallel`). Scripts calling it with ``jobs`` > 1 must guard their main
    code with ``if __name__ == "__main__":`` (processes are started with ``spawn``).
    """
    _check_task(task_id, n_tasks)
    if jobs < 1:
        raise ValueError("jobs: a positive number of processes")
    if cfg.visualization is not None:
        from morphogen.viz.workflow import check

        check(cfg.visualization)  # before any realization
    if cfg.threads is not None:
        settings.set_num_threads(cfg.threads)
    if cfg.seed is None:
        if n_tasks > 1:
            raise ValueError(
                "a run split in tasks needs a seed shared by the tasks: set 'seed' in the "
                "configuration or give --seed"
            )
        cfg.seed = int(np.random.SeedSequence().entropy)
        log.info("seed of the run: %d", cfg.seed)
    outdir = cfg.outputs.directory
    outdir.mkdir(parents=True, exist_ok=True)
    if cfg.rve is not None and cfg.rve.method == "windows":
        run_windows(cfg, outdir)
    else:
        run_items(cfg, outdir, task_id, n_tasks, jobs=jobs, resume=resume)
    if cfg.outputs.database is not None and n_tasks == 1:
        from morphogen.results import record_run

        record_run(outdir, cfg.outputs.database)
    return outdir


def _write_results(outdir, rows, fe_rows, task_id, n_tasks, tables=()) -> None:
    write_rows(outdir / _results_name(task_id, n_tasks), rows)
    if fe_rows:
        write_rows(outdir / _task_name("homogenization", task_id, n_tasks), fe_rows)
    for fmt in tables:  # the same tables as .txt or .xlsx
        for stem, table in (("results", rows), ("homogenization", fe_rows)):
            if table:
                name = Path(_task_name(stem, task_id, n_tasks)).with_suffix(f".{fmt}")
                write_table(outdir / name, table)


def run_items(
    cfg: RunConfig, outdir: Path, task_id: int, n_tasks: int, *, jobs: int = 1, resume=False
) -> None:
    """Realizations of a batch or of an ensemble RVE study (the share of one task)."""
    t0 = time.time()
    todo = parallel.task_items(parallel.items(cfg), task_id, n_tasks)
    records = parallel.execute(cfg, todo, outdir, jobs=jobs, resume=resume)
    rows, fe_rows = parallel.rows_of(records)
    _write_results(outdir, rows, fe_rows, task_id, n_tasks, cfg.outputs.tables)
    task = {"id": task_id, "n": n_tasks, "jobs": jobs}
    _manifest(cfg, outdir, {"task": task, "elapsed_s": time.time() - t0})
    if cfg.rve is not None and n_tasks == 1:
        write_report(rows, outdir, cfg.rve, cfg, fe_rows=fe_rows)


def run_batch(cfg: RunConfig, outdir: Path, task_id: int, n_tasks: int) -> None:
    """The items of a batch configuration that fall to a task (``task_id`` among ``n_tasks``)
    generated and processed, their outputs and records in ``outdir``."""
    run_items(cfg, outdir, task_id, n_tasks)


def run_ensemble(cfg: RunConfig, outdir: Path, task_id: int, n_tasks: int) -> None:
    """The realizations of an RVE study by the ensemble method that fall to a task (``task_id``
    among ``n_tasks``) generated and processed, their outputs and records in ``outdir``."""
    run_items(cfg, outdir, task_id, n_tasks)


def run_windows(cfg: RunConfig, outdir: Path) -> None:
    """An RVE study by the window method: one realization of the size of the study, measured in
    windows of the sizes given, its statistics, results and report in ``outdir``: of the
    volume fraction, and of the tensors of the windows when the homogenization computes
    them (:func:`morphogen.rve.window_tensors`: the realization solved once per unit load
    by the FFT solver, each window its mean mutual energies); with ``rve.shifts``, over the
    tilings shifted around the periodic realization, from the same solutions."""
    spec = cfg.rve
    t0 = time.time()
    size = spec.size
    domain = Domain(
        size=(size, size, size),
        origin=cfg.domain.origin,
        periodic=cfg.domain.periodic,
        unit=cfg.domain.unit,
    )
    micro = cfg.model.generate(domain, derive_seed(cfg.seed, 0))
    _process(micro, cfg, f"{cfg.outputs.name}_L{size:g}", outdir, [], homogenize=False)
    image = micro.voxelize(**cfg.voxels.kwargs())
    # the mean side of a voxel, without the thickness of a single layer of them
    sides = [s for s, n in zip(image.spacing, image.shape, strict=True) if n > 1]
    h = float(np.mean(sides or image.spacing))
    edges = sorted({max(1, round(w / h)) for w in spec.window_sizes})
    options = study_options(spec)
    options.bootstrap = 0
    stats = rve.window_statistics(image, edges, phase=1, shifts=spec.shifts)
    rows = [{"window_edge": e * h, **row} for e, row in zip(edges, stats.rows(), strict=True)]
    analyses = []
    if "volume_fraction" in spec.properties:
        theory = _theory(cfg, domain)
        analyses.append(rve.analyze_statistics(stats, "volume_fraction", options, theory=theory))
    else:  # the windows alone (and their tilings)
        keep = ("window_edge", "volume", "n", "tilings")
        rows = [{k: row[k] for k in keep if k in row} for row in rows]
    tensors, apparent = [], {}
    for name in [p for p in spec.properties if rve.is_tensor(p)]:
        prop = name.partition(".")[0]
        windows = _window_tensors(micro, image, cfg.homogenization, edges, prop, spec.shifts)
        t = windows.statistics(options)
        tensors.append(t)
        apparent[t.key] = windows.apparent
        for row, entries in zip(rows, t.volume_rows(), strict=True):
            row.update({f"{t.key}.{k}": v for k, v in entries.items() if k[0] in "CS"})
    write_rows(outdir / "results.csv", rows)
    extra = {"task": {"id": 0, "n": 1}, "elapsed_s": time.time() - t0}
    if apparent:  # of the whole realization, from its mean stresses (fluxes)
        extra["apparent"] = apparent
    _manifest(cfg, outdir, extra)
    report = rve.StudyReport(analyses, {}, options, method="windows", tensors=tensors)
    rve_report.write(report, outdir)


def _window_tensors(micro, image, homog: HomogenizationSpec, edges, prop: str, shifts=1):
    """The tensors ``prop`` of the windows of a realization (its voxel ``image``; crystals
    turned by the orientations of its grains), by the FFT solver of the homogenization, over
    ``shifts`` tilings per axis."""
    grains = {}
    if _oriented(micro, homog):
        grains = {"grains": micro.labels(grid=image.grid()), "orientations": micro.orientations}
    loads = 3 if prop != "stiffness" or image.shape[2] == 1 else 6
    log.info("window tensors %s: %d unit loads on %s voxels", prop, loads, image.shape)
    return rve.window_tensors(image, homog.materials, edges, property=prop,
                              tol=homog.tolerance, maxiter=homog.max_iterations,
                              device=homog.device, shifts=shifts, **grains)  # fmt: skip


def _theory(cfg: RunConfig, domain: Domain) -> dict:
    try:
        return cfg.model.theory(domain)
    except (ValueError, NotImplementedError):
        return {}


def study_options(spec: RVESpec) -> rve.StudyOptions:
    """The options of an RVE study (:class:`morphogen.rve.StudyOptions`) from the section ``rve`` of
    a configuration."""
    return rve.StudyOptions(
        gamma=spec.gamma,
        min_volume=spec.min_volume,
        max_volume=spec.max_volume,
        relative_errors=tuple(spec.relative_errors),
        n_realizations=tuple(spec.n_realizations),
        bootstrap=spec.bootstrap,
        weights=spec.weights,
    )


def _counter(model: Model | None, dimension: int = 3):
    """Mean number of objects of the model in a cube of the given volume, or in that whose faces
    have the given area (``dimension`` 2): the box in which the sample of a plate is drawn."""
    if model is None:
        return None
    try:
        if model.expected_count(Domain.cube(1.0)) is None:
            return None
    except (ValueError, NotImplementedError):
        return None

    def count(volume: float) -> float:
        try:
            return float(model.expected_count(Domain.cube(volume ** (1.0 / dimension))))
        except ValueError:  # a box that the model refuses, larger than its map: no count
            return np.nan

    return count


def _bounds(rows: list[dict], homog: HomogenizationSpec | None) -> dict:
    """Bounds from the mean phase fractions of the largest volume."""
    if homog is None or not rows:
        return {}
    volumes = np.array([float(r.get("volume", np.nan)) for r in rows])
    largest = [r for r, v in zip(rows, volumes, strict=True) if v == np.nanmax(volumes)]
    fractions = {}
    for key in dict.fromkeys(k for r in largest for k in r if k.startswith("fraction_")):
        # a phase absent from a realization: a zero fraction there
        values = [r.get(key) for r in largest]
        values = [0.0 if v is None or v == "" else float(v) for v in values]
        fractions[int(key.split("_")[1])] = float(np.nanmean(values))
    try:
        return bounds(fractions, homog.materials) if fractions else {}
    except (ValueError, KeyError):
        return {}


def build_report(
    rows: list[dict],
    spec: RVESpec,
    properties=None,
    theory=None,
    *,
    fe_rows: list[dict] | None = None,
    count=None,
    bound_values: dict | None = None,
    group_by: str | None = None,
    plate: bool = False,
) -> rve.StudyReport:
    """RVE report of results tables (wide ``rows``; long ``fe_rows`` from homogenization),
    with the mean stiffness and compliance per volume of each boundary condition whose
    stiffness the rows hold (:func:`morphogen.rve.tensors_from_rows`; the conductivity
    tensor likewise): all of them when ``properties`` is None, else those it names
    (``stiffness``, ``stiffness.<bc>``, ``conductivity_tensor``...). ``plate``: the
    windows are those of plates of a fixed thickness (``mesh.plate``), their volumes the
    areas of their squares (the statistics in dimension 2)."""
    if not rows and not fe_rows:
        raise ValueError("no results to analyse")
    if any("window_edge" in row and "n" in row for row in rows):
        raise ValueError(
            "the results of a study by windows are the statistics of its windows: their law is in "
            "its rve_report.md (for another rve.gamma or other errors, run it again); a fit takes "
            "the results of a study by realizations, one per row"
        )
    wanted = list(properties) if properties is not None else None
    options = study_options(spec)
    asked = None if wanted is None else [p for p in wanted if rve.is_tensor(p)]
    tensors = []
    if rows and asked != []:
        tensors = rve.tensors_from_rows(rows, properties=asked, options=options)
        if asked and not tensors:
            what = " or ".join(sorted({p.partition(".")[0] for p in asked}))
            raise ValueError(
                f"no {what} in the results for {asked}: the columns <tensor>.<bc>.C11 ... "
                "(C66 of a stiffness, C33 of a conductivity) of a homogenization computing it"
            )
    if wanted is not None:
        wanted = [p for p in wanted if not rve.is_tensor(p)]
    series: list[rve.Series] = []
    fe_names = set()
    if fe_rows:
        fe_series = rve.series_from_rows(fe_rows)
        fe_names = {s.key for s in fe_series}
        series += [
            s for s in fe_series if wanted is None or s.key in wanted or s.property in wanted
        ]
    if rows:
        morph = None
        if wanted is not None:
            morph = [
                p
                for p in wanted
                if p not in fe_names and not any(n.startswith(p + ".") for n in fe_names)
            ]
        if morph is None or morph:
            try:
                wide = rve.series_from_rows(rows, properties=morph, group_by=group_by)
            except ValueError:
                if morph:
                    raise
                wide = []
            series += [s for s in wide if s.key not in fe_names]
    if not series and not tensors:
        what = f"for the properties {wanted}"
        if wanted is None:
            what = (
                "among the columns (volumes, sizes, seeds, times, counts, mesh data, phase "
                "fractions and entries of tensors are left out, unless they are named)"
            )
        raise ValueError(f"no series to analyse {what}")
    if plate:  # the windows of plates of a fixed thickness: areas
        for one in series:
            one.dimension = 2
    return rve.analyze_study(
        series, options, count=count, bounds=bound_values, theory=theory, tensors=tensors
    )


def _check_exponent(cfg: RunConfig, report: rve.StudyReport) -> None:
    """Warn of an exponent above 2/3 (1 on areas) imposed on samples of the plane, the sections
    of the voxels and the meshes of the plane: their volumes are the cubes of their sizes."""
    gamma, homog, voxels = report.options.gamma, cfg.homogenization, cfg.voxels
    if gamma is None or gamma <= 0.67 or report.dimension == 2:  # (plates: areas)
        return
    section = voxels is not None and voxels.section is not None
    meshes = _meshes_of_the_plane(cfg.mesh, cfg.model)
    measured = meshes if voxels is None else section
    solved = homog is not None and {"fe": meshes, "fft": section}.get(homog.method, False)
    keys = [one.key for one in [*report.analyses, *report.tensors]]
    plane = [k for k in keys if (measured if k in _measure_names() else solved)]
    if plane:
        log.warning("rve.gamma: %g is imposed on the cubes of the sizes; for the plane samples of "
                    "%s, an exponent of %g on their areas is written %.4f",
                    gamma, ", ".join(plane), gamma, 2.0 * gamma / 3.0)  # fmt: skip


def write_report(
    rows, outdir: Path, spec, cfg: RunConfig | None = None, properties=None, *, fe_rows=None
) -> rve.StudyReport:
    """Write rve_report.json/.md/.tex (and plots) of a study."""
    theory = _theory(cfg, cfg.domain) if cfg is not None else None
    if properties is None and cfg is not None and cfg.rve is not None:
        properties = cfg.rve.properties
    plate = cfg is not None and cfg.mesh is not None and cfg.mesh.plate is not None
    report = build_report(
        rows,
        spec,
        properties,
        theory,
        fe_rows=fe_rows,
        count=_counter(cfg.model, 2 if plate else 3) if cfg is not None else None,
        bound_values=_bounds(rows, cfg.homogenization if cfg is not None else None),
        plate=plate,
    )
    if cfg is not None:
        _check_exponent(cfg, report)
    rve_report.write(report, outdir)
    return report


def report_markdown(report: rve.StudyReport) -> str:
    """The Markdown report of an RVE study (:func:`morphogen.rve.report.markdown`)."""
    return rve_report.markdown(report)


def collect_results(paths, stem: str = "results") -> list[dict]:
    """Rows of one or several results files (a directory: its ``<stem>.csv``, or all its
    ``<stem>*.csv`` files of split runs that were not merged)."""
    files: list[Path] = []
    for p in [paths] if isinstance(paths, (str, Path)) else paths:
        p = Path(p)
        if p.is_dir():
            merged = p / f"{stem}.csv"
            files.extend([merged] if merged.exists() else sorted(p.glob(f"{stem}*.csv")))
        else:
            files.append(p)
    if not files:
        raise ValueError(f"no {stem} files found in {paths}")
    rows = []
    for f in files:
        rows.extend(read_rows(f))
    return rows


def collect_homogenization(paths) -> list[dict]:
    """Rows of the homogenization files of result directories (empty if none)."""
    dirs = [Path(p) for p in ([paths] if isinstance(paths, (str, Path)) else paths)]
    dirs = [d for d in dirs if d.is_dir()]
    if not any(next(d.glob("homogenization*.csv"), None) for d in dirs):
        return []
    try:
        return collect_results(dirs, stem="homogenization")
    except ValueError:
        return []
