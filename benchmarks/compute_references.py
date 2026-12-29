"""The references of the benchmarks of morphoGen, and the results files of its methods and
of other codes, from series of solutions of decreasing size.

    python benchmarks/compute_references.py run        # the series of morphoGen
    python benchmarks/compute_references.py aster      # Code_Aster on the meshes
    python benchmarks/compute_references.py openfoam   # OpenFOAM on voxels (flow)
    python benchmarks/compute_references.py literature # arrays and packings of the literature
    python benchmarks/compute_references.py write      # references, results files, report
    python benchmarks/compute_references.py page       # the tables of docs/benchmarks.md

``run`` solves each case at the resolutions of :data:`SERIES` (``--only flow/random``...,
``--methods fe``...), each solution in a process of its own, and appends it to
``benchmarks/convergence.jsonl`` (a line of JSON per solution: benchmark, case, method,
resolution, unknowns, time, values); a solution already there is not solved again.
``aster`` runs the studies of Code_Aster of finite element meshes of the series (the
finest but for :data:`ASTER_SIZES`; the program that ``MORPHOGEN_RUN_ASTER`` names, or
``run_aster``), ``openfoam`` the periodic flows of
OpenFOAM on voxels (the environment that ``MORPHOGEN_OPENFOAM`` names), both appended to
the same file. ``literature`` solves the cubic arrays of :data:`LITERATURE` by the
elements and the packings of the hard-sphere fluid of :data:`PACKINGS` by the lattice
Boltzmann method, appended alike. ``write`` extrapolates each series to an infinitely
fine discretization and writes:

* ``src/morphogen/benchmarks/references.yaml``: the extrapolations of the finite elements,
  their uncertainty the size of the extrapolation (the distance from the finest mesh),
  at least a millionth of the value;
* ``benchmarks/results/<benchmark>/<code>.yaml``: the results files of morphoGen's finite
  elements (the finest meshes), FFT and lattice Boltzmann (extrapolated to the first order
  from the two finest images where the three finest values are monotone, otherwise the
  finest image), Code_Aster and OpenFOAM;
* ``benchmarks/convergence.md``: the series, their extrapolations and the checks of the
  references against the other methods and codes.

``page`` writes the tables of ``docs/benchmarks.md`` from the references and from the results
files, those of the benchmark ``descriptors`` included (after ``morphogen benchmark solve
descriptors -o benchmarks/results/descriptors``, or a results file received).

The finite elements converge as a power of the size ``h`` of the elements, estimated from
the three finest meshes (between 1 and 4; 2 when the differences change sign); the
voxels at the first order in the size of a voxel.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LOG = HERE / "convergence.jsonl"
REFERENCES = ROOT / "src" / "morphogen" / "benchmarks" / "references.yaml"

#: The resolutions of each case and method: the sizes of the elements, the voxels along an
#: edge of the cell
SERIES = {
    ("spheres", "simple_cubic"): {"fe": [0.1, 0.07, 0.05], "fft": [32, 64, 128]},
    ("spheres", "random"): {"fe": [0.12, 0.09, 0.07], "fft": [32, 64, 128]},
    ("lattices", "octet"): {"fe": [0.07, 0.05, 0.035], "fft": [64, 96, 128]},
    ("lattices", "gyroid"): {"fe": [0.04, 0.028, 0.02], "fft": [64, 96, 128]},
    ("flow", "simple_cubic"): {"fe": [0.1, 0.07, 0.05], "lbm": [48, 64, 96]},
    # the face-centred array: the gaps of 0.087 between its spheres; its coarse meshes
    # (0.1, 0.07) are not yet in the range of convergence, the three finest are
    ("flow", "face_centred"): {"fe": [0.1, 0.07, 0.05, 0.04, 0.035], "lbm": [48, 64, 96]},
    # the random packing: its three coarsest meshes gave orders of convergence above 4,
    # out of its range; the three finest are in it
    ("flow", "random"): {"fe": [0.14, 0.11, 0.09, 0.07], "lbm": [64, 96, 128, 192]},
}
#: The voxels of the flows of OpenFOAM
OPENFOAM_VOXELS = (48, 64, 96)
#: The meshes of Code_Aster other than the finest of their series: that of the gyroid
#: (1.59 million equations) asks MUMPS for 35 GB in core, 12 GB out of core
ASTER_SIZES = {("lattices", "gyroid"): 0.028}
#: The drag ``K`` of the cubic arrays of spheres in the literature, by the array and the
#: fraction of the spheres. Zick and Homsy (1982), their Table 2: the simple cubic arrays
#: at 0.125 and 0.216, the face-centred at 0.216 (7.758, within 0.001 by their Table 1),
#: 0.343, 0.45 and 0.5236 (three digits), on either side of the benchmark's 0.5. Sangani
#: and Acrivos (1982) as Table 1 of Bogner, Mohanty and Rüde (arXiv:1401.2025) gives it,
#: the simple cubic arrays at the diameters 0.6 to 0.9 of the edge of the cell: their
#: lattice Boltzmann drags ``C*`` on cells of 32 and 64 nodes, with their deviations
#: ``(C* - C) / C`` from it, whence ``C``, the mean of the two (each to the precision of
#: the three digits of ``C*``).
LITERATURE = {
    "simple_cubic": {
        "Zick and Homsy (1982)": {0.125: 4.292, 0.216: 7.442},
        "Sangani and Acrivos (1982)": {
            math.pi * chi**3 / 6: sum(c / (1 + e) for c, e in pairs) / 2
            for chi, pairs in (
                (0.6, ((4.00, 0.0057), (4.00, 0.0073))),
                (0.7, ((6.15, 0.0249), (6.08, 0.0127))),
                (0.8, ((10.29, 0.0243), (10.25, 0.0195))),
                (0.9, ((20.06, 0.0469), (19.52, 0.0186))),
            )
        },
    },
    "face_centred": {
        "Zick and Homsy (1982)": {0.216: 7.758, 0.343: 16.6, 0.45: 33.5, 0.5236: 57.4},
    },
}
#: The meshes of the arrays of the literature: those of the benchmark's arrays, finer
#: where the spheres are less than 0.15 apart (the three finest of the face-centred
#: array of the benchmark, whose spheres are 0.087 apart)
LITERATURE_SIZES = {
    "simple_cubic": {"close": [0.07, 0.05, 0.035], "other": [0.1, 0.07, 0.05]},
    "face_centred": {"close": [0.05, 0.04, 0.035], "other": [0.1, 0.07, 0.05]},
}
#: Van der Hoef, Beetstra and Kuipers (2005), their Table 1 at the fraction 0.3: the drag
#: ``F`` of packings of 54 spheres of the hard-sphere fluid (Monte Carlo) by the lattice
#: Boltzmann method, the mean of 10 to 30 flows, with its error. Their ``F`` leaves out
#: the share of the mean pressure gradient: ``F = (1 - c) K``.
HOEF = {"fraction": 0.3, "F": 7.22, "error": 0.06}
#: The packings of the hard-sphere fluid in the box and with the spheres of the
#: benchmark's random packing, by their gap in radii and their voxels: the seeds of the
#: Lubachevsky-Stillinger algorithm. Without a gap, as those of van der Hoef et al.; with
#: the benchmark's quarter of the radius; two of them on finer voxels.
PACKINGS = {(0.0, 64): range(8), (0.25, 64): range(8), (0.0, 96): range(2)}
#: The arrays of the literature: the centres of their spheres in the unit cell, and the
#: distance between the centres of nearest neighbours
ARRAYS = {
    "simple_cubic": (((0.5, 0.5, 0.5),), 1.0),
    "face_centred": (((0.0, 0.0, 0.0), (0.5, 0.5, 0.0), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5)),
                     math.sqrt(0.5)),
}  # fmt: skip


def records() -> list[dict]:
    if not LOG.is_file():
        return []
    return [json.loads(line) for line in LOG.read_text().splitlines() if line.strip()]


def append(record: dict) -> None:
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def done(name, case, method, resolution) -> bool:
    return any(r["benchmark"] == name and r["case"] == case and r["method"] == method
               and r["resolution"] == resolution for r in records())  # fmt: skip


def one(name: str, case: str, method: str, resolution: str) -> None:
    """Solve one case at one resolution and print the solution as JSON (in a process of
    its own: its memory is given back, a failure stops it alone)."""
    from morphogen.benchmarks import solve

    value = float(resolution) if method == "fe" else int(resolution)
    res = solve(name, case, method=method, resolution=value)
    print(json.dumps({"benchmark": name, "case": case, **res}))


def run(only, methods) -> None:
    for (name, case), series in SERIES.items():
        if only and f"{name}/{case}" not in only and name not in only:
            continue
        for method, resolutions in series.items():
            if methods and method not in methods:
                continue
            for resolution in resolutions:
                if done(name, case, method, resolution):
                    continue
                t0 = time.time()
                proc = subprocess.run(
                    [sys.executable, __file__, "one", name, case, method, str(resolution)],
                    capture_output=True, text=True, cwd=ROOT,
                )  # fmt: skip
                if proc.returncode != 0:
                    print(f"{name}/{case} {method} {resolution}: failed\n{proc.stderr[-2000:]}",
                          flush=True)  # fmt: skip
                    continue
                record = json.loads(proc.stdout.strip().splitlines()[-1])
                record["date"] = time.strftime("%Y-%m-%d")
                append(record)
                print(f"{name}/{case} {method} {resolution}: {record['unknowns']} "
                      f"({time.time() - t0:.0f} s)", flush=True)  # fmt: skip


def series_mesh(name: str, case: str, size: float | None = None):
    """A mesh of the series of a case: of the size ``size``, by default the finest."""
    from morphogen.benchmarks import microstructure
    from morphogen.benchmarks.solve import hausdorff_of
    from morphogen.mesh import conforming_mesh

    size = SERIES[(name, case)]["fe"][-1] if size is None else size
    phases = "solid" if name == "lattices" else "all"
    mesh = conforming_mesh(microstructure(name, case), size=size, order=2, phases=phases,
                           sharp_edges=False, hausdorff=hausdorff_of(name, case, size))  # fmt: skip
    return size, mesh


def aster() -> None:
    """The stiffness (and conductivity) of meshes of the spheres and lattices by Code_Aster,
    the finest of their series but for :data:`ASTER_SIZES`: its quantities appended to the
    log (``method`` ``"code_aster"``)."""
    from morphogen.benchmarks import benchmark
    from morphogen.benchmarks.solve import _materials, stiffness_quantities
    from morphogen.io import run_code_aster, write_code_aster

    for name, case in SERIES:
        finest = SERIES[(name, case)]["fe"][-1]
        size = ASTER_SIZES.get((name, case), finest)
        if name == "flow" or done(name, case, "code_aster", size):
            continue
        t0 = time.time()
        size, mesh = series_mesh(name, case, size)
        solid = {p: m for p, m in _materials(name).items() if not m.void}
        physics = ("elastic", "thermal") if name == "spheres" else ("elastic",)
        folder = HERE / "work" / f"aster_{name}_{case}"
        write_code_aster(folder, mesh, solid, physics=physics, name=case, memory=12000.0,
                         time_limit=14400.0, threads=2)  # fmt: skip
        result = run_code_aster(folder, case)
        names = [q.name for q in benchmark(name).case(case).quantities]
        values = stiffness_quantities(result.stiffness, names)
        if result.conductivity is not None:
            k = np.asarray(result.conductivity, dtype=float)
            values.update({f"K{i + 1}{i + 1}": float(k[i, i]) for i in range(3)})
            values["conductivity"] = float(np.trace(k) / 3.0)
        if name == "lattices":
            values["relative_density"] = float(np.abs(mesh.volumes()).sum())
        values = {n: values[n] for n in names if n in values}
        append({"benchmark": name, "case": case, "method": "code_aster", "resolution": size,
                "discretization": f"{'the finest' if size == finest else 'a'} mesh of "
                                  f"morphoGen's series, size {size}: {mesh.n_elements} 10-node "
                                  "tetrahedra",
                "unknowns": int(mesh.n_elements), "time_s": round(time.time() - t0, 1),
                "values": values, "date": time.strftime("%Y-%m-%d")})  # fmt: skip
        print(f"{name}/{case} code_aster: {values}", flush=True)


def openfoam() -> None:
    """The periodic flows of OpenFOAM (simpleFoam, a cell per voxel of the pores, driven by
    meanVelocityForce at a Reynolds number of about 1e-4) along x, and along y and z for
    the random packing, appended to the log (``method`` ``"openfoam"``). Run with v1912 of
    Ubuntu 24.04 (``MORPHOGEN_OPENFOAM=/usr/share/openfoam/etc/bashrc``): the build v2412 of
    conda-forge solves wrongly the flows along x between walls normal to z
    (docs/benchmarks.md)."""
    from morphogen.benchmarks import microstructure
    from morphogen.benchmarks.definitions import FLOW_FRACTIONS, SPHERES_FRACTION, sphere_radius
    from morphogen.io import run_openfoam, write_openfoam

    for name, case in SERIES:
        if name != "flow":
            continue
        count = {"simple_cubic": 1, "face_centred": 4, "random": 50}[case]
        c = SPHERES_FRACTION if case == "random" else FLOW_FRACTIONS[case]
        a = sphere_radius(c, count)
        axes = (0, 1, 2) if case == "random" else (0,)
        for n in OPENFOAM_VOXELS:
            if done(name, case, "openfoam", n):
                continue
            t0 = time.time()
            image = microstructure(name, case).voxelize(shape=n)
            k = []
            for axis in axes:
                folder = HERE / "work" / f"openfoam_{case}_{n}_{'xyz'[axis]}"
                write_openfoam(folder, image, kind="flow", phases=(0,), axis=axis,
                               velocity=1e-4, viscosity=1.0, iterations=20000,
                               tolerance=1e-9)  # fmt: skip
                result = run_openfoam(folder)
                k.append(float(result.properties["permeability"]) / a**2)
            values = {"permeability": float(np.mean(k))}
            if case == "random":
                values.update({f"K{i + 1}{i + 1}": k[i] for i in range(3)})
            values["drag"] = 2.0 / (9.0 * c * values["permeability"])
            append({"benchmark": name, "case": case, "method": "openfoam", "resolution": n,
                    "discretization": f"{n}^3 voxels, a hexahedral cell per voxel of the pores",
                    "unknowns": int(np.sum(np.asarray(image.data) == 0)),
                    "time_s": round(time.time() - t0, 1), "values": values,
                    "date": time.strftime("%Y-%m-%d")})  # fmt: skip
            print(f"{name}/{case} openfoam {n}: {values}", flush=True)


def array_drag(fraction: float, size: float, array: str = "simple_cubic") -> dict:
    """The permeability and the drag of a cubic array of spheres (:data:`ARRAYS`) of the
    fraction ``fraction`` by morphoGen's elements on a mesh of the size ``size``, built and
    solved as those of the benchmark's arrays."""
    import morphogen as mg
    from morphogen.benchmarks.definitions import sphere_radius
    from morphogen.benchmarks.solve import _materials, hausdorff_of
    from morphogen.homogenization.mesh_flow import mesh_permeability
    from morphogen.mesh import conforming_mesh
    from morphogen.models.union import PrimitiveUnion
    from morphogen.primitives import Spheres

    centres = np.array(ARRAYS[array][0], dtype=float)
    a = sphere_radius(fraction, len(centres))
    micro = PrimitiveUnion(mg.Domain.cube(1.0, periodic=True),
                           spheres=Spheres(centres, np.full(len(centres), a)))  # fmt: skip
    t0 = time.time()
    mesh = conforming_mesh(micro, size=size, order=2, phases="all", sharp_edges=False,
                           hausdorff=hausdorff_of("flow", array, size))  # fmt: skip
    res = mesh_permeability(mesh, _materials("flow"), axes=(0,))
    k = float(np.asarray(res["tensor"], dtype=float)[0, 0]) / a**2
    return {"unknowns": int(mesh.n_elements), "time_s": round(time.time() - t0, 1),
            "values": {"permeability": k, "drag": 2.0 / (9.0 * fraction * k)}}  # fmt: skip


def literature() -> None:
    """The arrays of :data:`LITERATURE` by morphoGen's elements, on the meshes of
    :data:`LITERATURE_SIZES`, appended to the log (case ``"<array>_literature"``, with
    their ``fraction``)."""
    from morphogen.benchmarks.definitions import sphere_radius

    for array, sources in LITERATURE.items():
        centres, spacing = ARRAYS[array]
        for source, drags in sources.items():
            for fraction in drags:
                gap = spacing - 2.0 * sphere_radius(fraction, len(centres))
                for size in LITERATURE_SIZES[array]["close" if gap < 0.15 else "other"]:
                    if any(r["case"] == f"{array}_literature" and r["resolution"] == size
                           and abs(r["fraction"] - fraction) < 1e-12
                           for r in records()):  # fmt: skip
                        continue
                    res = array_drag(fraction, size, array)
                    append({"benchmark": "flow", "case": f"{array}_literature", "method": "fe",
                            "fraction": fraction, "source": source, "resolution": size,
                            "discretization": f"periodic conforming mesh of 10-node "
                                              f"tetrahedra, size {size}: {res['unknowns']} "
                                              f"elements",
                            **res, "date": time.strftime("%Y-%m-%d")})  # fmt: skip
                    print(f"{array} {source} {fraction:.4f} {size}: "
                          f"{res['values']['drag']:.6g}", flush=True)  # fmt: skip


def literature_report(recs, array: str = "simple_cubic") -> list[str]:
    """The lines of the report on the arrays of the literature of the kind ``array``."""
    rows = [r for r in recs if r["case"] == f"{array}_literature"]
    if not rows:
        return []
    kind = {"simple_cubic": "simple cubic", "face_centred": "face-centred cubic"}[array]
    out = [f"## flow / {kind} arrays of the literature", "",
           f"morphoGen's elements on {kind} arrays of spheres at the fractions of the "
           "literature, on meshes as those of the references and extrapolated alike, against "
           "the drag `K` of the sources (`LITERATURE` of `compute_references.py`).", "",
           "| fraction | source | K of the source | fe h: K | fe extrapolated | order | "
           "deviation |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for source, drags in LITERATURE[array].items():
        for fraction, drag in sorted(drags.items()):
            fe = sorted((r for r in rows if abs(r["fraction"] - fraction) < 1e-12),
                        key=lambda r: -r["resolution"])  # fmt: skip
            if len(fe) < 3:
                continue
            h = [r["resolution"] for r in fe]
            f = [r["values"]["drag"] for r in fe]
            f0, u, p = extrapolate(h, f)
            series_text = ", ".join(f"{a}: {b:.6g}" for a, b in zip(h, f, strict=True))
            deviation = f"{100 * (f0 - drag) / drag:+.3f}".replace("-0.000", "+0.000")
            out.append(f"| {fraction:.4f} | {source} | {drag:.5g} | {series_text} | "
                       f"{f0:.6g} ± {u:.1g} | {p:.2f} | {deviation} % |")  # fmt: skip
    return [*out, ""]


def hoef_fit(c: float) -> float:
    """The drag ``F`` of random packings of spheres by van der Hoef et al.'s fit (31)."""
    return 10.0 * c / (1.0 - c) ** 2 + (1.0 - c) ** 2 * (1.0 + 1.5 * math.sqrt(c))


def packing_drag(gap: float, seed: int, voxels: int) -> dict:
    """The drag of a packing of the hard-sphere fluid in the box and with the spheres of
    the benchmark's random packing, its spheres at least ``gap`` radii apart, grown by the
    Lubachevsky-Stillinger algorithm, by the lattice Boltzmann method on ``voxels``^3
    voxels along the three axes, as the benchmark's packing."""
    import morphogen as mg
    from morphogen.benchmarks.definitions import SPHERES_FRACTION, sphere_radius
    from morphogen.benchmarks.solve import _materials
    from morphogen.homogenization.flow import permeability_tensor

    c = SPHERES_FRACTION
    a = sphere_radius(c, 50)
    t0 = time.time()
    model = mg.models.HardcoreSpheres(radius=a, volume_fraction=c,
                                      method="lubachevsky_stillinger", min_gap=gap * a)  # fmt: skip
    micro = model.generate(mg.Domain.cube(1.0, periodic=True), seed=seed)
    centres = np.asarray(micro.spheres.centers, dtype=float)
    d = centres[None, :, :] - centres[:, None, :]
    d -= np.round(d)
    distance = np.linalg.norm(d, axis=2)[np.triu_indices(len(centres), 1)]
    image = micro.voxelize(shape=voxels)
    res = permeability_tensor(image, _materials("flow"), axes=(0, 1, 2), tol=1e-7)
    k = np.asarray(res["tensor"], dtype=float)
    values = {f"K{i + 1}{i + 1}": float(k[i, i]) / a**2 for i in range(3)}
    values["permeability"] = float(np.mean(list(values.values())))
    values["drag"] = 2.0 / (9.0 * c * values["permeability"])
    return {"spheres": len(centres), "closest_gap": float(distance.min() / a - 2.0),
            "close_pairs": int(np.sum(distance < 2.25 * a)),
            "unknowns": int(np.sum(np.asarray(image.data) == 0)),
            "time_s": round(time.time() - t0, 1), "values": values}  # fmt: skip


def packings() -> None:
    """The packings of :data:`PACKINGS` by the lattice Boltzmann method, appended to the log
    (case ``"random_hard_spheres"``, with their ``gap`` in radii and their ``seed``)."""
    for (gap, voxels), seeds in PACKINGS.items():
        for seed in seeds:
            if any(r["case"] == "random_hard_spheres" and r["gap"] == gap
                   and r["seed"] == seed and r["resolution"] == voxels
                   for r in records()):  # fmt: skip
                continue
            res = packing_drag(gap, seed, voxels)
            append({"benchmark": "flow", "case": "random_hard_spheres", "method": "lbm",
                    "gap": gap, "seed": seed, "resolution": voxels,
                    "discretization": f"{voxels}^3 voxels, a packing of the hard-sphere "
                                      "fluid grown by the Lubachevsky-Stillinger algorithm",
                    **res, "date": time.strftime("%Y-%m-%d")})  # fmt: skip
            print(f"hard spheres, gap {gap:g}, seed {seed}, {voxels}^3: "
                  f"{res['values']['drag']:.6g}", flush=True)  # fmt: skip


def packings_report(recs, reference: float) -> list[str]:
    """The lines of the report on the packings of the hard-sphere fluid against van der
    Hoef et al., ``reference`` the drag of the benchmark's random packing."""
    rows = [r for r in recs if r["case"] == "random_hard_spheres"]
    lbm = {r["resolution"]: r["values"]["drag"] for r in recs
           if r["case"] == "random" and r["method"] == "lbm"}  # fmt: skip
    if not rows:
        return []
    c = HOEF["fraction"]
    k_hoef, u_hoef = HOEF["F"] / (1.0 - c), HOEF["error"] / (1.0 - c)
    out = ["## flow / random packings of the literature", "",
           "Packings of the hard-sphere fluid in the box and with the spheres of the "
           "benchmark's random packing (50 spheres, 30 %), grown by the "
           "Lubachevsky-Stillinger algorithm without a gap, as those of van der Hoef, "
           "Beetstra and Kuipers (2005), and with the benchmark's gap of a quarter of the "
           "radius, solved by the lattice Boltzmann method along the three axes as the "
           "benchmark's packing (`PACKINGS` of `compute_references.py`). Their drag `K` is "
           "scaled to the reference by its ratio to the benchmark's packing on the same "
           f"voxels, and set against van der Hoef et al.'s Table 1 at {c:g}: "
           f"`F = (1 - c) K` = {HOEF['F']} ± {HOEF['error']} (`K` = {k_hoef:.3f} ± "
           f"{u_hoef:.2f}), packings of 54 spheres of the hard-sphere fluid.", "",
           "| gap (radii) | voxels | packings | pairs closer than a quarter of the radius | "
           "K | ratio to the benchmark's packing | the same packings on the coarsest voxels "
           "| K scaled to the reference | F = (1 - c) K | from van der Hoef et al. |",
           "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    coarsest = min(v for _, v in PACKINGS)
    for (gap, voxels), seeds in PACKINGS.items():
        group = [r for r in rows if r["gap"] == gap and r["resolution"] == voxels]
        if len(group) < 2 or voxels not in lbm or coarsest not in lbm:
            continue
        k = np.array([r["values"]["drag"] for r in group])
        se = float(np.std(k, ddof=1) / math.sqrt(len(k)))
        ratio = float(np.mean(k)) / lbm[voxels]
        scaled = ratio * reference
        cells = [f"{scaled:.4f} ± {reference * se / lbm[voxels]:.2g}",
                 f"{(1.0 - c) * scaled:.4f}",
                 f"{100 * (scaled - k_hoef) / k_hoef:+.2f} %"]  # fmt: skip
        same = "-"
        if voxels != coarsest:  # a check of the resolution: the same packings on both
            twins = [r["values"]["drag"] for r in rows if r["gap"] == gap
                     and r["resolution"] == coarsest and r["seed"] in set(seeds)]  # fmt: skip
            same = f"{np.mean(twins) / lbm[coarsest]:.4f}"
            cells = ["-", "-", "-"]
        close = np.mean([r["close_pairs"] for r in group])
        out.append(f"| {gap:g} | {voxels}^3 | {len(k)} | {close:.0f} | {np.mean(k):.4f} ± "
                   f"{se:.2g} | {ratio:.4f} | {same} | " + " | ".join(cells) + " |")  # fmt: skip
    out += ["", f"The benchmark's packing (no pair closer than a quarter of the radius): `K` "
                f"{reference:.4f} (the reference), `F = (1 - c) K` = {(1.0 - c) * reference:.4f}, "
                f"{100 * (reference - k_hoef) / k_hoef:+.2f} % from van der Hoef et al.; their "
                f"fit (31) gives `F` = {hoef_fit(c):.4f} at {c:g}.", ""]  # fmt: skip
    return out


# -- the extrapolations ----------------------------------------------------------------


def order_of(h, f) -> float | None:
    """The order ``p`` of ``f(h) = f0 + C h^p`` through three points (h decreasing), or
    None when the differences change sign or ``p`` leaves [1, 4]."""
    (h1, h2, h3), (f1, f2, f3) = h[-3:], f[-3:]
    d1, d2 = f1 - f2, f2 - f3
    if d1 == 0 or d2 == 0 or (d1 > 0) != (d2 > 0):
        return None
    ratio = d1 / d2

    def gap(p):
        return (h1**p - h2**p) / (h2**p - h3**p) - ratio

    lo, hi = 0.5, 6.0
    if gap(lo) * gap(hi) > 0:
        return None
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if gap(lo) * gap(mid) <= 0:
            hi = mid
        else:
            lo = mid
    p = 0.5 * (lo + hi)
    return p if 1.0 <= p <= 4.0 else None


def extrapolate(h, f, order: float | None = None) -> tuple[float, float, float]:
    """``(f0, uncertainty, p)``: the limit of the two finest values for the order ``p``
    (``order``, or estimated by :func:`order_of`, 2 by default); the uncertainty is
    ``|f0 - f_finest|``, at least a millionth of ``f0``."""
    h, f = list(map(float, h)), list(map(float, f))
    p = order if order is not None else (order_of(h, f) if len(h) >= 3 else None) or 2.0
    h2, h3, f2, f3 = h[-2], h[-1], f[-2], f[-1]
    f0 = f3 + (f3 - f2) * h3**p / (h2**p - h3**p)
    return f0, max(abs(f0 - f3), 1e-6 * abs(f0)), p


def voxel_limit(h, f) -> tuple[float, bool]:
    """The limit of a series of images and whether it is extrapolated: the first-order
    extrapolation of the two finest when the three finest values are monotone (or only
    two are given), otherwise the value of the finest image (the fraction of thin struts
    and sheets on voxels oscillates with the resolution, and so do their properties)."""
    h, f = list(map(float, h)), list(map(float, f))
    if len(f) < 3 or (f[-1] - f[-2]) * (f[-2] - f[-3]) > 0:
        return extrapolate(h[-2:], f[-2:], order=1.0)[0], True
    return f[-1], False


def series(recs, name, case, method) -> list[dict]:
    rows = [r for r in recs if r["benchmark"] == name and r["case"] == case
            and r["method"] == method]  # fmt: skip
    if method in ("fe", "code_aster"):
        return sorted(rows, key=lambda r: -float(r["resolution"]))
    return sorted(rows, key=lambda r: int(r["resolution"]))


def sizes(rows) -> list[float]:
    return [float(r["resolution"]) if isinstance(r["resolution"], float) or r["resolution"] < 1
            else 1.0 / int(r["resolution"]) for r in rows]  # fmt: skip


def rayleigh(fraction: float, inclusion: float, matrix: float) -> float:
    """Rayleigh's (1892) conductivity of a simple cubic array of spheres, with its term of
    the octupoles: ``1 + 3 f / (1 / b - f - 1.305 b3 f^(10/3))``, ``b = (s - m) / (s +
    2 m)``, ``b3 = (s - m) / (s + 4 m / 3)``."""
    b = (inclusion - matrix) / (inclusion + 2 * matrix)
    b3 = (inclusion - matrix) / (inclusion + 4 * matrix / 3)
    return matrix * (1 + 3 * fraction / (1 / b - fraction - 1.305 * b3 * fraction ** (10 / 3)))


def derive(name: str, case: str, quantity: str, refs: dict) -> float | None:
    """The reference of a quantity that is a function of others, from their references
    (written before it): the drag ``2 / (9 c k)`` of the permeability ``k`` (``c`` the
    fraction of the spheres), Zener's ratio ``2 C44 / (C11 - C12)``; or None. Its
    extrapolation, a nonlinear function of theirs, would differ from it by a little."""
    from morphogen.benchmarks.definitions import FLOW_FRACTIONS, SPHERES_FRACTION

    if name == "flow" and quantity == "drag" and "permeability" in refs:
        c = SPHERES_FRACTION if case == "random" else FLOW_FRACTIONS[case]
        return 2.0 / (9.0 * c * refs["permeability"]["value"])
    if quantity == "zener_ratio" and all(n in refs for n in ("C11", "C12", "C44")):
        c11, c12, c44 = (refs[n]["value"] for n in ("C11", "C12", "C44"))
        return 2.0 * c44 / (c11 - c12)
    return None


def write() -> None:
    import morphogen
    from morphogen.benchmarks import benchmarks, write_results
    from morphogen.benchmarks.definitions import INCLUSION, MATRIX, SPHERES_FRACTION
    from morphogen.benchmarks.solve import METHOD_TITLES

    recs = records()
    refs: dict = {"version": 1, "sources": {}}
    report = ["# The convergence of the references of the benchmarks", "",
              "Written by `benchmarks/compute_references.py write` from `convergence.jsonl`.",
              ""]  # fmt: skip
    other: dict = {}
    limits: dict = {}  # (benchmark, method) -> case -> quantity -> extrapolated or not
    for bench in benchmarks().values():
        refs[bench.name] = {}
        refs["sources"][bench.name] = (
            "morphoGen's finite elements on periodic conforming meshes of 10-node tetrahedra "
            "(Taylor-Hood for the flow), extrapolated from their three finest meshes; see "
            "benchmarks/convergence.md"
        )
        for case in bench.cases:
            fe = series(recs, bench.name, case.name, "fe")
            if len(fe) < 2:
                continue
            report += [f"## {bench.name} / {case.name}", ""]
            refs[bench.name][case.name] = {}
            voxel_method = "fft" if bench.name != "flow" else "lbm"
            vox = series(recs, bench.name, case.name, voxel_method)
            columns = [f"fe h={r['resolution']}" for r in fe] + ["fe extrapolated", "order"]
            columns += [f"{voxel_method} {r['resolution']}" for r in vox]
            if len(vox) >= 2:
                columns += [f"{voxel_method} limit", "deviation"]
            report += ["| quantity | " + " | ".join(columns) + " |",
                       "|---|" + "---|" * len(columns)]  # fmt: skip
            for q in case.quantities:
                values = [r["values"].get(q.name) for r in fe]
                if any(v is None for v in values):
                    continue
                f0, u, p = extrapolate(sizes(fe), values)
                derived = derive(bench.name, case.name, q.name, refs[bench.name][case.name])
                if derived is not None:  # from the references it is a function of
                    u = max(u, abs(derived - f0))
                    f0 = derived
                refs[bench.name][case.name][q.name] = {
                    "value": float(f"{f0:.7g}"),
                    "uncertainty": float(f"{u:.2g}"),
                }
                mark = " (derived)" if derived is not None else ""
                cells = [f"{v:.6g}" for v in values] + [f"{f0:.6g} ± {u:.1g}{mark}", f"{p:.2f}"]
                vvalues = [r["values"].get(q.name) for r in vox]
                cells += ["-" if v is None else f"{v:.6g}" for v in vvalues]
                if len(vox) >= 2:
                    if all(v is not None for v in vvalues[-3:]):
                        g0, extrapolated = voxel_limit(sizes(vox)[-3:], vvalues[-3:])
                        cells += [f"{g0:.6g}" + ("" if extrapolated else " (finest)"),
                                  f"{100 * (g0 - f0) / abs(f0):+.2f} %"]  # fmt: skip
                        key = (bench.name, voxel_method)
                        other.setdefault(key, {}).setdefault(case.name, {})[q.name] = g0
                        limits.setdefault(key, {}).setdefault(case.name, {})[q.name] = extrapolated
                    else:
                        cells += ["-", "-"]
                report.append(f"| `{q.name}` | " + " | ".join(cells) + " |")
            report.append("")
            if bench.name == "spheres" and case.name == "simple_cubic":
                k = rayleigh(SPHERES_FRACTION, INCLUSION["conductivity"], MATRIX["conductivity"])
                ref = refs["spheres"]["simple_cubic"]["conductivity"]["value"]
                report += [f"Rayleigh's formula: conductivity {k:.6g} W/(m K), "
                           f"{100 * (k - ref) / ref:+.3f} % from the reference.", ""]  # fmt: skip
            for code in ("code_aster", "openfoam"):
                rows = series(recs, bench.name, case.name, code)
                if not rows:
                    continue
                text = rows[-1]["discretization"]
                if code == "openfoam" and len(rows) >= 2:
                    # the limit of the images as for the voxels of morphoGen (voxel_limit)
                    vals, flags = {}, {}
                    for q in case.quantities:
                        if q.name in rows[-1]["values"]:
                            vals[q.name], flags[q.name] = voxel_limit(
                                sizes(rows)[-3:], [r["values"][q.name] for r in rows[-3:]]
                            )
                    limits.setdefault((bench.name, code), {})[case.name] = flags
                    text = (f"{rows[0]['resolution']}^3 to {rows[-1]['resolution']}^3 voxels, a "
                            "cell per voxel of the pores, their limit as for the voxels of "
                            "morphoGen")  # fmt: skip
                else:
                    vals = dict(rows[-1]["values"])
                other.setdefault((bench.name, code), {})[case.name] = vals
                line = ", ".join(
                    f"{n} {100 * (v - refs[bench.name][case.name][n]['value']) / abs(refs[bench.name][case.name][n]['value']):+.3f} %"  # noqa: E501
                    for n, v in vals.items() if n in refs[bench.name][case.name])  # fmt: skip
                report += [f"{code} ({text}): {line}.", ""]
                if code == "code_aster":
                    # the two implementations of the same elements on the same mesh
                    same = [r for r in fe if r["resolution"] == rows[-1]["resolution"]]
                    if same:
                        mine = same[0]["values"]
                        dev = {
                            n: (v - mine[n]) / abs(mine[n])
                            for n, v in rows[-1]["values"].items()
                            if n in mine
                        }
                        worst = max(dev, key=lambda n: abs(dev[n]))
                        report += [
                            "code_aster against morphoGen's elements on the same mesh: within "
                            f"{abs(dev[worst]):.1e} relative ({worst}).",
                            "",
                        ]
                if code == "openfoam":
                    # the two discretizations of the same images: finite volumes and LBM
                    same = []
                    for r in rows:
                        lbm = [x for x in vox if x["resolution"] == r["resolution"]]
                        if lbm and "permeability" in r["values"]:
                            a, b = r["values"]["permeability"], lbm[0]["values"]["permeability"]
                            same.append(f"{100 * (a - b) / abs(b):+.2f} % ({r['resolution']}^3)")
                    if same:
                        report += ["openfoam against the lbm on the same images, permeability: "
                                   + ", ".join(same) + ".", ""]  # fmt: skip
            if bench.name == "flow" and case.name in LITERATURE:
                report += literature_report(recs, case.name)
            if bench.name == "flow" and case.name == "random":
                report += packings_report(recs, refs["flow"]["random"]["drag"]["value"])
        # the results files
        for method in ("fe", "fft", "lbm", "code_aster", "openfoam"):
            doc = {"benchmark": bench.name, "version": 1, "code": "morphoGen",
                   "code_version": morphogen.__version__, "contributor": "the authors of morphoGen",
                   "date": time.strftime("%Y-%m-%d"), "method": METHOD_TITLES.get(method, ""),
                   "notes": "", "cases": {}}  # fmt: skip
            for case in bench.cases:
                rows = series(recs, bench.name, case.name, method)
                if not rows:
                    continue
                if method == "fe":
                    last = rows[-1]
                    values = dict(last["values"])
                    text = last["discretization"]
                    doc["notes"] = "the values of the finest meshes, not extrapolated"
                elif method in ("fft", "lbm", "openfoam"):
                    if len(rows) < 2:
                        continue
                    values = other.get((bench.name, method), {}).get(case.name, {})
                    flags = limits.get((bench.name, method), {}).get(case.name, {})
                    n1, n2 = rows[-2]["resolution"], rows[-1]["resolution"]
                    if all(flags.get(n, True) for n in values):
                        text = (f"{n1}^3 and {n2}^3 voxels, extrapolated to the first order in "
                                "the size of a voxel")  # fmt: skip
                    elif not any(flags.get(n, True) for n in values):
                        text = (f"{n2}^3 voxels, the finest image (its values not monotone in "
                                "the resolution)")  # fmt: skip
                    else:
                        finest = ", ".join(n for n in values if not flags.get(n, True))
                        text = (f"{n1}^3 and {n2}^3 voxels, extrapolated to the first order in "
                                f"the size of a voxel; {finest}: the finest image")  # fmt: skip
                    doc["notes"] = (
                        "the values extrapolated from the two finest images, f = f(n2) + "
                        "(f(n2) - f(n1)) n1 / (n2 - n1), where the three finest values are "
                        "monotone in the resolution, otherwise those of the finest image"
                    )
                else:
                    values = dict(rows[-1]["values"])
                    text = rows[-1]["discretization"]
                    doc["notes"] = "Code_Aster's periodic conditions on morphoGen's finest meshes"
                    if (bench.name, "gyroid") in ASTER_SIZES:
                        doc["notes"] += (
                            ", but the gyroid's second (0.028: its finest asks MUMPS for 12 GB "
                            "out of core)"
                        )
                doc["cases"][case.name] = {"discretization": text,
                                           "time_s": rows[-1].get("time_s"),
                                           "values": values}  # fmt: skip
            if not doc["cases"]:
                continue
            if method == "code_aster":
                doc.update(code="Code_Aster", code_version="18.1",
                           method="finite elements, 10-node tetrahedra (MECA_STATIQUE, "
                                  "THER_LINEAIRE), periodic conditions LIAISON_GROUP, studies "
                                  "written and run by morphoGen")  # fmt: skip
            if method == "openfoam":
                doc.update(code="OpenFOAM", code_version="v1912 (Ubuntu 24.04)",
                           method="finite volumes (simpleFoam), a hexahedral cell per voxel "
                                  "of the pores, periodic, driven by meanVelocityForce; cases "
                                  "written and run by morphoGen")  # fmt: skip
                doc["notes"] += (
                    "; OpenFOAM v1912 of Ubuntu 24.04, whose function objects cannot be read "
                    "(OpenFOAM's issue 2481), the flow rate the mean velocity of the cells that "
                    "meanVelocityForce prints; the build v2412 of conda-forge solves wrongly the "
                    "flows along x between walls normal to z (docs/benchmarks.md)"
                )
            label = {"fe": "morphogen_fe", "fft": "morphogen_fft", "lbm": "morphogen_lbm",
                     "code_aster": "code_aster", "openfoam": "openfoam"}[method]  # fmt: skip
            write_results(HERE / "results" / bench.name / f"{label}.yaml", doc)
    lines = [
        "# The reference values of the benchmarks of morphoGen (definitions version 1): for each",
        "# case and quantity, the value and its uncertainty (an estimate of the error of the",
        "# value, in the unit of the quantity). benchmarks/compute_references.py writes this file",
        '# from converged solutions; "sources" says how each benchmark was referenced.',
    ]
    import yaml

    REFERENCES.write_text("\n".join(lines) + "\n" + yaml.safe_dump(refs, sort_keys=False),
                          encoding="utf-8")  # fmt: skip
    (HERE / "convergence.md").write_text("\n".join(report), encoding="utf-8")
    from morphogen.benchmarks.results import _references

    _references.cache_clear()
    write_page()
    print(f"written: {REFERENCES}, {HERE / 'convergence.md'}, {HERE / 'results'}")


PAGE = ROOT / "docs" / "benchmarks.md"


def page_tables() -> dict[str, str]:
    """The tables of the page of the benchmarks: the references (``"references"``), the
    results files received (``"results"``) and the scores of the descriptors
    (``"descriptors"``), in Markdown."""
    from morphogen.benchmarks import (
        benchmarks,
        check,
        descriptors,
        read_results,
        references,
        summary,
    )

    refs = references()
    out = []
    for bench in benchmarks().values():
        out += [f"**{bench.name}**", "", "| case | quantity | unit | reference | uncertainty | "
                "tolerance |", "|---|---|---|---|---|---|"]  # fmt: skip
        for case in bench.cases:
            for q in case.quantities:
                ref = (refs.get(bench.name, {}).get(case.name) or {}).get(q.name)
                if ref is None:
                    continue
                out.append(f"| `{case.name}` | `{q.name}` | {q.unit} | {ref['value']:.6g} | "
                           f"{ref['uncertainty']:.1g} | {100 * q.tolerance:g} % |")  # fmt: skip
        out.append("")
    rows = ["| benchmark | file | code | method | pass | fail | missing |",
            "|---|---|---|---|---|---|---|"]  # fmt: skip
    for path in sorted((HERE / "results").glob("*/*.yaml")):
        if path.parent.name == "descriptors":
            continue
        doc = read_results(path)
        counts = summary(check(path))
        method = str(doc.get("method") or "").split(":")[0]
        rows.append(f"| {doc['benchmark']} | `{path.parent.name}/{path.name}` | "
                    f"{doc.get('code', '')} | {method} | {counts.get('pass', 0)} | "
                    f"{counts.get('fail', 0)} | {counts.get('missing', 0)} |")  # fmt: skip
    scores = ["| descriptor | numbers | volumes | noisy | sections | $k$, volumes | $k$, noisy "
              "| ms |", "|---|---|---:|---:|---:|---:|---:|---:|"]  # fmt: skip
    meanings = ["| descriptor | code | what it is |", "|---|---|---|"]
    for row in descriptors.ranking(sorted((HERE / "results" / "descriptors").glob("*.yaml"))):
        name, _, what = row["descriptor"].partition(": ")
        values = [row[k] for k in (*descriptors.CASES, "volumes, conductivity",
                                   "noisy, conductivity")]  # fmt: skip
        cells = ["" if v is None else f"{v:.1f}" for v in values]
        spent = row["ms, volume"]  # with two digits
        cells.append("" if spent is None else f"{float(f'{spent:.2g}'):g}")
        label = f"`{name}`" if row["code"] == "morphoGen" else f"`{name}` ({row['code']})"
        scores.append(f"| {label} | {row['numbers']} | {' | '.join(cells)} |")
        meanings.append(f"| `{name}` | {row['code']} | {what} |")
    return {
        "references": "\n".join(out).rstrip() + "\n",
        "results": "\n".join(rows) + "\n",
        "descriptors": "\n".join([*scores, "", *meanings]) + "\n",
    }


def update_page(text: str, tables: dict[str, str]) -> str:
    """The page with its tables between the lines ``% <name>: begin`` and ``% <name>: end``."""
    for name, table in tables.items():
        begin, end = f"% {name}: begin\n", f"% {name}: end"
        i, j = text.index(begin) + len(begin), text.index(end)
        text = text[:i] + table + text[j:]
    return text


def write_page() -> None:
    """The tables of the page (:func:`page_tables`), written in it."""
    PAGE.write_text(update_page(PAGE.read_text(encoding="utf-8"), page_tables()), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("run")
    p.add_argument("--only", nargs="+", default=[], help="benchmarks or benchmark/case")
    p.add_argument("--methods", nargs="+", default=[], help="fe, fft, lbm")
    sub.add_parser("aster")
    sub.add_parser("openfoam")
    sub.add_parser("literature")
    sub.add_parser("write")
    sub.add_parser("page")
    p = sub.add_parser("one")
    for arg in ("name", "case", "method", "resolution"):
        p.add_argument(arg)
    args = parser.parse_args()
    if args.action == "one":
        one(args.name, args.case, args.method, args.resolution)
    elif args.action == "run":
        run(args.only, args.methods)
    elif args.action == "aster":
        aster()
    elif args.action == "openfoam":
        openfoam()
    elif args.action == "literature":
        literature()
        packings()
    elif args.action == "write":
        write()
    else:
        write_page()
    return 0


if __name__ == "__main__":
    os.environ.setdefault("PYTHONHASHSEED", "0")
    raise SystemExit(main())
