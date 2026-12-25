"""Designs of units against designs of voxels: what keeping the units costs.

The three ground sets of the theory notes (§323), in periodic boxes of side 1: a Cox model of
397 particles, a network of 85 curved fibres, a Voronoi mosaic of 100 grains (35 % of them
in phase 1 at random: both designs start from it, as a solid of grains alone would give the
design of voxels a uniform start, which no gradient breaks). For each, four designs of the
same volume fraction on the same grid (the bound of every design, that of the units kept in
place by the first comparison):

1. the conductor along x insulated across: a target along x and maxima across (constraints,
   ``max_conductivity``), the design of units, and the design of voxels started from the
   densities of the ground set, with a filter of the radius of the units (features of their
   size), a projection up to 32 and no symmetry;
2. the largest conductivity along x at that volume: both designs again, against the bound of
   Wiener (the volume fraction times the conductivity of the units: rods along x); for the
   units, the better of two starts, the ground set and the design insulated across (the
   choice among whole units has local optima: one start can end below the other).

Besides the units kept or removed in place, by the method of moving asymptotes on presences
relaxed between 0 and 1 (``units``) and by TOBS on presences 0 or 1 at every iteration
(``binary``: integer linear programs, theory notes §342), the units that move (``motion``:
particles and fibres translated whole, grains by their germs, within a quarter of the box;
``moving``),
for the particles moving
with hard cores (``apart``: the centres of two particles 0.9 of the sum of their radii apart
at least), for the fibres moving and turning about their centres (``turning``), and for the
grains moving within a factor of 4 of their volumes (``bounded``), their Laguerre weights
varying too (``weighted``). All
the designs are evaluated alike from their geometry, on a grid twice as fine (the cube of
the coverage of each voxel, the matrix at 1e-3 of the units).
The results go to ``unit_designs_out/``: ``results.json`` (merged with that of an earlier
run: ``--kinds`` adds kinds of designs to it), the designs (``designs/*.json``) and
``sections.png``, the means along z and along x of the designs of the largest k_x.

    python examples/unit_designs.py                 # four hours or so on four cores
    python examples/unit_designs.py --quick         # coarser grids and fewer iterations
    python examples/unit_designs.py --cases particles --kinds moving apart
    python examples/unit_designs.py --cases grains --kinds moving bounded
    python examples/unit_designs.py --problems target   # the conductors insulated across
    python examples/unit_designs.py --kinds binary      # TOBS: presences 0 or 1
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np

import morphogen as mg
from morphogen import io
from morphogen._platform import full_speed
from morphogen.optimization import (
    CellOptimization,
    PeriodicCell,
    UnitOptimization,
    initial_density,
)

EPS = 1e-3  # the matrix (or the void) at this fraction of the conductivity of the units
#: The ground sets, their grids, the conductors insulated across (k_x, at most k_y and k_z)
#: and the volume of every design (that of the units kept in place by the first comparison,
#: whose targets were three conductivities)
CASES = {
    "particles": {
        "model": {
            "type": "cox_spheres",
            "aggregates": {"type": "boolean_spheres", "radius": 0.2, "volume_fraction": 0.5},
            "radius": 0.07,
            "local_fraction": 0.6,
        },
        "seed": 11,
        "grid": 48,
        "radius": 0.07,
        "target": [0.06, 0.005, 0.005],  # k_x, and at most k_y and k_z
        "volume": 0.26984385280282197,
    },
    "fibres": {
        "model": {
            "type": "curved_fibers",
            "radius": 0.045,
            "length": 0.6,
            "persistence": 1.0,
            "segments": 4,
            "volume_fraction": 0.3,
        },
        "seed": 1,
        "grid": 48,
        "radius": 0.045,
        "target": [0.054, 0.006, 0.006],
        "volume": 0.20205610512024813,
    },
    "grains": {
        "model": {"type": "voronoi", "n_cells": 100},
        "seed": 3,
        "grid": 40,
        "radius": 0.5 * 0.01 ** (1 / 3),  # half the edge of the cube of the mean grain
        "target": [0.2, 0.01, 0.01],
        "volume": 0.28696875,
        "mosaic": 0.35,  # the fraction of the grains in phase 1 at the start, at random
    },
}
MAX_X = [1.0, None, None]  # a conductivity along x out of reach: the largest one
#: The problems: the conductor insulated across (``target``), the largest k_x (``max_x``)
PROBLEMS = ("target", "max_x")
#: The kinds of designs: units kept or removed in place (MMA, presences relaxed; TOBS,
#: presences 0 or 1), moving, moving apart (particles), moving and turning (fibres), moving
#: within bounds of their sizes (grains), moving and weighing within those bounds (grains:
#: their Laguerre weights vary too), voxels
KINDS = ("units", "binary", "moving", "apart", "turning", "bounded", "weighted", "voxels")
HARD_CORE = 0.9
SIZE_LIMIT = 4.0  # the grains moving within a factor of 4 of their volumes: bimodal at most


def evaluate(micro, shape, factor: int = 2, keep: Path | None = None) -> dict:
    """The conductivities of a design from its geometry on a grid ``factor`` times finer:
    the cube of the coverage of each voxel (2³ samples), the matrix at ``EPS``; its mean
    along z kept in ``keep``.npy."""
    fine = tuple(factor * n for n in shape)
    cover = np.asarray(micro.voxelize(shape=fine, supersampling=2).data, dtype=float)
    if keep is not None:
        np.save(f"{keep}.npy", cover.mean(axis=2).astype(np.float32))
    cell = PeriodicCell(fine, (1.0 / fine[0],) * 3, physics="thermal", tol=1e-6)
    tensor, _ = cell.solve(EPS + (1.0 - EPS) * cover**3)
    k = [float(tensor[i, i]) for i in range(3)]
    return {"k": k, "volume": float(cover.mean()), "anisotropy": max(k) / min(k)}


def design(kind: str, case: dict, micro, objective_target, volume, iterations: int,
           initial=None):  # fmt: skip
    """A design of a kind (:data:`KINDS`) for a target (``MAX_X``: the largest k_x; three
    conductivities: k_x, at most k_y and k_z), from the ground set or from the presences
    ``initial`` (units in place)."""
    n = case["grid"]
    shape = (n, n, n)
    settings = {
        "objective": "target_conductivity",
        "target": [objective_target[0], None, None],
        "iterations": iterations,
        "projection": 32.0,
        "stiffness_floor": EPS,
    }
    if objective_target[1] is not None:  # insulated across: maxima, not targets
        settings["max_conductivity"] = [None, *objective_target[1:]]
    with warnings.catch_warnings():  # the largest k_x is out of reach by construction
        warnings.simplefilter("ignore", UserWarning)
        if kind == "voxels":
            opt = CellOptimization(
                shape,
                volume,
                voxel_size=1.0 / n,
                method="mma",
                symmetry="none",
                filter_radius=max(1.5, case["radius"] * n),
                initial=initial_density(micro, shape),
                **settings,
            )
        else:
            start = "start" if initial is None else initial
            motion = {
                "binary": {"method": "tobs"},  # no projection: the presences themselves
                "moving": {"motion": True},
                "apart": {"motion": True, "hard_core": HARD_CORE},
                "turning": {"motion": True, "turn": True},
                "bounded": {"motion": True, "size_limit": SIZE_LIMIT},
                "weighted": {"motion": True, "weights": True, "size_limit": SIZE_LIMIT},
            }
            opt = UnitOptimization(
                micro, shape, volume, initial=start, **motion.get(kind, {}), **settings
            )
        started = time.perf_counter()
        result = opt.run(np.random.default_rng(0))
    return result, time.perf_counter() - started


def ground_set(case: dict):
    micro = mg.model_from_config(case["model"]).generate(
        mg.Domain(size=1.0, periodic=True), case["seed"]
    )
    if case.get("mosaic"):  # grains of two phases at random: a start that is not uniform
        from morphogen.models.tessellation import Tessellation

        rng = np.random.default_rng(case["seed"])
        phases = rng.random(micro.n_cells) < case["mosaic"]
        micro = Tessellation(micro.domain, micro.germs, cell_phases=phases)
    return micro


def run(names, kinds, quick: bool, out: Path, problems=PROBLEMS) -> dict:
    """The designs of the cases ``names`` of the ``kinds`` asked, for the ``problems``
    asked, added to the results of an earlier run in ``out`` (written after each design)."""
    path = out / "results.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    (out / "designs").mkdir(exist_ok=True)
    for name in names:
        case = dict(CASES[name])
        iterations = 300
        if quick:
            case["grid"] = case["grid"] // 2
            iterations = 60
        n = case["grid"]
        micro = ground_set(case)
        print(f"{name}: grid {n}³, the units' radius {case['radius'] * n:.1f} voxels", flush=True)
        row = results.setdefault(name, {})
        if row.get("grid") not in (None, n):
            raise SystemExit(f"{name}: the results of {out} are on another grid")
        row["grid"] = n
        if "start" not in row or not (out / f"designs/{name}_start.npy").exists():
            row["start"] = evaluate(micro, (n, n, n), keep=out / f"designs/{name}_start")
        row["volume"] = volume = case["volume"]  # the material of every design
        row["wiener"] = volume + (1.0 - volume) * EPS  # the largest k_x
        units = None
        if "units" in kinds:  # the insulated conductor of units: also a start of the largest k_x
            units, seconds = design("units", case, micro, case["target"], volume, iterations)
            if "target" in problems:
                row.setdefault("target", {})["units"] = _summary(
                    units, seconds, n, out, f"{name}_target_units"
                )
        for problem, target in (("target", case["target"]), ("max_x", MAX_X)):
            if problem not in problems:
                continue
            for kind in kinds:
                if kind == "apart" and name != "particles":
                    continue  # hard cores: spheres
                if kind == "turning" and name != "fibres":
                    continue  # lone spheres turn into themselves, germs are points
                if kind in ("bounded", "weighted") and name != "grains":
                    continue  # particles and fibres keep their sizes, and have no weights
                if problem == "target" and kind == "units":
                    got = row["target"]["units"]
                elif problem == "max_x" and kind == "units":
                    tries = []  # from the ground set, then from the design insulated across
                    starts = [None] if units is None else [None, units.kept.astype(float)]
                    for initial in starts:
                        result, seconds = design(kind, case, micro, target, volume,
                                                 iterations, initial)  # fmt: skip
                        k_x = evaluate(result.to_microstructure(), (n, n, n))["k"][0]
                        tries.append((k_x, result, seconds, initial is None))
                    k_x, result, seconds, ground = max(tries, key=lambda t: t[0])
                    got = _summary(result, seconds, n, out, f"{name}_{problem}_{kind}")
                    got["from"] = "ground set" if ground else "insulated design"
                    got["tries"] = [t[0] for t in tries]
                else:
                    result, seconds = design(kind, case, micro, target, volume, iterations)
                    got = _summary(result, seconds, n, out, f"{name}_{problem}_{kind}")
                row.setdefault(problem, {})[kind] = got
                print(
                    f"  {problem:6s} {kind:6s}: k {np.round(got['k'], 4)}, volume "
                    f"{got['volume']:.3f}, anisotropy {got['anisotropy']:.1f}, "
                    f"{got['iterations']} iterations, {got['seconds']:.0f} s",
                    flush=True,
                )
                path.write_text(json.dumps(results, indent=2) + "\n")
    path.write_text(json.dumps(results, indent=2) + "\n")
    return results


def _summary(result, seconds: float, n: int, out: Path, name: str) -> dict:
    """The evaluation of a design (its geometry and its middle section kept in ``out``)."""
    micro = result.to_microstructure()
    io.save_microstructure(micro, out / "designs" / f"{name}.json")
    got = evaluate(micro, (n, n, n), keep=out / "designs" / name)
    got.update(iterations=int(result.iterations), seconds=round(seconds, 1))
    if hasattr(result, "kept"):
        got["kept"] = [int(result.kept.sum()), len(result.kept)]
    if getattr(result, "shifts", None) is not None:
        moved = np.linalg.norm(result.shifts[result.kept], axis=1)
        got["moved"] = float(moved.max(initial=0.0)) * n  # voxels
    return got


def sections(results: dict, out: Path) -> None:
    """The ground sets and their designs of the largest k_x, from their geometry: their
    means along z (x to the right, y up) and along x (y to the right, z up), two rows per
    ground set, a column per kind of design."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    titles = {"units": "units in place", "binary": "in place, binary (TOBS)",
              "moving": "units moving", "apart": "moving apart",
              "turning": "moving, turning", "bounded": "moving, sizes bounded",
              "weighted": "moving, weighing", "voxels": "voxels"}  # fmt: skip
    kinds = [k for k in KINDS if any(k in row.get("max_x", {}) for row in results.values())]
    columns = ["start", *kinds]
    size = (2.6 * len(columns), 2.9 * 2 * len(results))
    fig, axes = plt.subplots(2 * len(results), len(columns), figsize=size, squeeze=False)
    for r, (name, row) in enumerate(results.items()):
        n = 2 * row["grid"]
        for c, kind in enumerate(columns):
            top, bottom = axes[2 * r, c], axes[2 * r + 1, c]
            for ax in (top, bottom):
                ax.set_xticks([])
                ax.set_yticks([])
            if kind == "start":
                micro, item = ground_set(CASES[name]), row["start"]
            else:
                path = out / "designs" / f"{name}_max_x_{kind}.json"
                item = row.get("max_x", {}).get(kind)
                if item is None or not path.exists():
                    top.set_axis_off()
                    bottom.set_axis_off()
                    continue
                micro = io.load_microstructure(path)
            cover = np.asarray(micro.voxelize(shape=n, supersampling=2).data, dtype=float)
            top.imshow(cover.mean(axis=2).T, origin="lower", cmap="Greys", vmin=0, vmax=0.8)
            bottom.imshow(cover.mean(axis=0).T, origin="lower", cmap="Greys", vmin=0, vmax=0.8)
            title = "the ground set" if kind == "start" else titles[kind]
            top.set_title(f"{title}\n$k_x$ = {item['k'][0]:.3f}", fontsize=9)
            if c == 0:
                top.set_ylabel(f"{name}: along z\n(x right, y up)", fontsize=9)
                bottom.set_ylabel("along x\n(y right, z up)", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(out / "sections.png", dpi=110)
    plt.close(fig)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="coarser grids, fewer iterations")
    parser.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    parser.add_argument("--kinds", nargs="+", choices=KINDS, default=list(KINDS))
    parser.add_argument("--problems", nargs="+", choices=PROBLEMS, default=list(PROBLEMS))
    parser.add_argument("--out", type=Path, default=Path("unit_designs_out"))
    args = parser.parse_args(argv)
    full_speed()
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    results = run(args.cases, args.kinds, args.quick, args.out, args.problems)
    sections(results, args.out)
    print("\nthe largest k_x at equal volume over Wiener's bound:")
    for name, row in results.items():
        best = row.get("max_x", {})
        print(f"  {name:9s} " + ", ".join(
            f"{kind} {best[kind]['k'][0] / row['wiener']:.2f}" for kind in KINDS if kind in best
        ))  # fmt: skip
    print(f"results in {args.out} ({time.perf_counter() - started:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
