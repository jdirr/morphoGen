"""Designs of the intensity of a Boolean model: a random model designed, not a realization.

The Boolean model of spheres of radius 0.07 of the theory notes (§324), of a coverage of
0.59 (its full intensity), in the periodic cell of side 1 on 32³ voxels: its spheres kept
with the probability of a retention field of 7 nodes along each axis, designed for a mean
volume of 0.27 (``morphogen.optimization.IntensityOptimization``):

1. the largest conductivity along x, the design trained on 1, 2, 4, 8 and 16 realizations
   of the model (``--realizations``), then checked on 16 realizations that it never saw,
   against the uniform thinning of the same volume (a Boolean model of 0.27, below its
   threshold of percolation) and the laminate of the model at its full intensity and of the
   matrix (the most that a field slow against the spheres gives along x: the volume over the
   coverage of the model, times its conductivity);
2. the conductor of 0.06 along x insulated across (at most 0.005 along y and z, every
   realization that trains the design bounded), trained on 8 realizations
   (``--insulated``);
3. the largest conductivity along x of a denser model, of a coverage of 0.8 at full
   intensity (``--fraction 0.8``);
4. the same designs made for the worse half of the realizations that train them, rather
   than for their mean (``--cvar 0.5``: the conditional value at risk of their objectives),
   compared with those of the mean on the realizations that they never saw (the spread of
   k_x, the mean of its worse half, the realizations insulated);
5. the same designs trained on realizations drawn afresh, a new batch every iteration
   (``--refresh 1``), rather than on the same ones throughout.

The realizations are evaluated as the designs of units: the spheres kept whole, the voxels
conducting as the cube of their coverage, the matrix at 1e-3. The results go to
``intensity_designs_out/``: ``results.json`` (merged with that of an earlier run) and
``sections.png``: the field designed, a realization that it never saw and one of the
uniform thinning (their means along x: y to the right, z up), and the conductivities along x
of the realizations that trained the design and of those that it never saw.

    python examples/intensity_designs.py                       # about an hour on four cores
    python examples/intensity_designs.py --realizations 8      # one design and its checks
    python examples/intensity_designs.py --realizations 8 --fraction 0.8 --insulated
    python examples/intensity_designs.py --realizations 8 --insulated --cvar 0.5
    python examples/intensity_designs.py --realizations 8 16 --insulated --fresh 64
    python examples/intensity_designs.py --realizations 8 16 --insulated --fresh 64 --cvar 0.5
    python examples/intensity_designs.py --realizations 8 --insulated --fresh 64 --refresh 1
    python examples/intensity_designs.py --realizations 8 --insulated --fresh 64 --refresh 1 \
        --cvar 0.5
    python examples/intensity_designs.py --quick               # a coarser grid, fewer of all
"""

from __future__ import annotations

import argparse
import json
import re
import time
import warnings
from pathlib import Path

import numpy as np

import morphogen as mg
from morphogen.optimization import IntensityDesign, IntensityOptimization, UnitSet
from morphogen.optimization.cell import PeriodicCell

#: The model thinned: Boolean spheres of a coverage of 0.6 (0.59 on the grid)
MODEL = {"type": "boolean_spheres", "radius": 0.07, "volume_fraction": 0.6}
SEED = 4  # that of the designs: their realizations, and those that check them
VOLUME = 0.27  # the mean volume of the realizations of the model designed
CONTROLS = 7  # nodes of the field along each axis: one every two radii
EPS = 1e-3  # the matrix at this fraction of the conductivity of the spheres
INSULATED = (0.06, 0.005)  # k_x, and at most k_y and k_z


def design(realizations: int, grid: int, iterations: int, fresh: int, target=None,
           model=None, cvar=None, refresh=0) -> dict:  # fmt: skip
    """A design of intensity of ``model`` (default :data:`MODEL`; the largest k_x, or
    ``target``: k_x and the most across; for the mean of the objectives of its realizations,
    or the mean of the worst ``cvar`` of them; a new batch of them every ``refresh``
    iterations, 0 for the same ones throughout), the realizations that trained it (its last
    batch) and ``fresh`` others; and the uniform thinning of the same volume, on ``fresh``
    realizations too."""
    if target is None:
        settings = {"target": [1.0, None, None]}
    else:
        settings = {"target": [target[0], None, None],
                    "max_conductivity": [None, target[1], target[1]]}  # fmt: skip
    if cvar is not None:
        settings.update(risk="cvar", alpha=cvar)
    if refresh:
        settings["refresh"] = refresh
    t0 = time.perf_counter()
    opt = IntensityOptimization(model or MODEL, (grid,) * 3, VOLUME, realizations=realizations,
                                seed=SEED, controls=CONTROLS, objective="target_conductivity",
                                iterations=iterations, **settings)  # fmt: skip
    found = opt.run(np.random.default_rng(0))
    seconds = time.perf_counter() - t0
    checked = found.validate(fresh)
    level = float(opt.initial_values(None)[0])  # the uniform retention of the volume
    uniform = IntensityDesign(**{**found.__dict__, "retention": np.full((1, 1, 1), level)})
    flat = uniform.validate(fresh)

    def diagonals(tensors):
        return np.asarray(tensors)[:, [0, 1, 2], [0, 1, 2]].tolist()

    return {
        "realizations": realizations,
        "iterations": found.iterations,
        "converged": found.converged,
        "seconds": round(seconds, 1),
        "retention": found.retention.tolist(),
        "training": {"k": diagonals(found.training["tensors"]),
                     "volumes": found.training["volumes"]},
        "fresh": {"k": diagonals(checked["tensors"]), "volumes": checked["volumes"].tolist()},
        "uniform": {"level": level, "k": diagonals(flat["tensors"]),
                    "volumes": flat["volumes"].tolist()},
    }  # fmt: skip


def laminate(grid: int, samples: int = 4, model=None) -> dict:
    """The coverage and conductivity of the model (default :data:`MODEL`) at its full
    intensity, and the most that a laminate of it and of the matrix conducts along x at the
    mean volume."""
    cell = PeriodicCell((grid,) * 3, (1.0 / grid,) * 3, physics="thermal", tol=1e-6)
    model = mg.model_from_config(model or MODEL)
    ks, covers = [], []
    for seed in range(samples):
        units = UnitSet(model.generate(mg.Domain.cube(1.0), seed))
        rho = units.coverage((grid,) * 3).union(np.ones(units.n))[0].reshape((grid,) * 3)
        tensor, _ = cell.solve(EPS + (1.0 - EPS) * rho**3)
        ks.append(float(np.mean(np.diag(tensor))))
        covers.append(float(rho.mean()))
    k0, phi0 = float(np.mean(ks)), float(np.mean(covers))
    return {"coverage": phi0, "k": k0, "bound": VOLUME / phi0 * k0}


def _by_realizations(results: dict) -> list[str]:
    """The keys of the designs of the largest k_x for the mean, by realizations."""
    keys = [k for k in results if re.fullmatch(r"max_x_\d+", k)]
    return sorted(keys, key=lambda k: int(k[6:]))


def table(results: dict) -> None:
    """The conductivities along x of the designs of the largest k_x, by realizations."""
    wiener = VOLUME + (1.0 - VOLUME) * EPS
    print(f"{'N':>3s} {'trained':>8s} {'fresh':>16s} {'of Wiener':>9s} {'uniform':>8s}")
    for key in _by_realizations(results):
        row = results[key]
        trained = np.mean([k[0] for k in row["training"]["k"]])
        fresh = np.array([k[0] for k in row["fresh"]["k"]])
        uniform = np.mean([k[0] for k in row["uniform"]["k"]])
        print(f"{row['realizations']:3d} {trained:8.4f} {fresh.mean():8.4f} ± "
              f"{fresh.std(ddof=1):.4f} {fresh.mean() / wiener:9.3f} {uniform:8.4f}")  # fmt: skip
    if "laminate" in results:
        bound = results["laminate"]["bound"]
        print(f"laminate of the model at full intensity: {bound:.4f} ({bound / wiener:.3f})")


def risks(results: dict) -> None:
    """The designs for the mean and for the worst of the realizations that train them, on
    the realizations that they never saw: k_x (mean, spread, mean of the worse half, the
    lowest), the most across and the realizations insulated."""
    print(f"{'design':>24s} {'k_x':>16s} {'worse half':>10s} {'lowest':>7s} "
          f"{'across':>7s} {'insulated':>9s}")  # fmt: skip
    for key in sorted(results):
        if not (key.startswith(("max_x_", "insulated", "dense_")) and "k" in results[key]["fresh"]):
            continue
        k = np.asarray(results[key]["fresh"]["k"])
        x = np.sort(k[:, 0])
        across = np.maximum(k[:, 1], k[:, 2])
        insulated = int(np.sum(across <= INSULATED[1] * (1 + 1e-9)))
        told = f"{insulated:5d}/{len(x)}" if key.startswith("insulated") else f"{'-':>8s}"
        print(f"{key:>24s} {x.mean():8.4f} ± {x.std(ddof=1):.4f} {x[: len(x) // 2].mean():10.4f}"
              f" {x[0]:7.4f} {across.max():7.4f} {told}")  # fmt: skip


def sections(results: dict, out: Path, grid: int) -> None:
    """The field of the design of the largest k_x trained on the most realizations, a
    realization of it that it never saw and one of the uniform thinning (means along x),
    and the conductivities along x by the number of realizations."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from morphogen.domain import Grid
    from morphogen.models.thinned import ThinnedModel
    from morphogen.optimization.intensity import CHECKING
    from morphogen.seeding import derive_seed

    keys = _by_realizations(results)
    if not keys:
        return
    row = results[keys[-1]]
    retention = np.asarray(row["retention"])
    box = mg.Domain.cube(1.0)
    base = mg.model_from_config(MODEL)
    designed = ThinnedModel(model=base, retention=retention.tolist())
    uniform = ThinnedModel(model=base, retention=row["uniform"]["level"])
    field = designed.retention_at(Grid.for_domain(box, shape=grid).center_points())
    seed = derive_seed(SEED, CHECKING, 0)  # the first realization that it never saw
    covers = [np.asarray(m.generate(box, seed).voxelize(shape=2 * grid, supersampling=2).data,
                         dtype=float) for m in (designed, uniform)]  # fmt: skip
    fig, axes = plt.subplots(1, 4, figsize=(13.0, 3.4))
    images = [(field.reshape((grid,) * 3).mean(axis=0), "the retention field designed", 1.0),
              (covers[0].mean(axis=0), "a realization it never saw", 0.8),
              (covers[1].mean(axis=0), "the uniform thinning, same volume", 0.8)]  # fmt: skip
    for ax, (image, title, top) in zip(axes[:3], images, strict=True):
        ax.imshow(image.T, origin="lower", cmap="Greys", vmin=0.0, vmax=top)
        ax.set_title(title, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0].set_ylabel("means along x\n(y right, z up)", fontsize=9)
    n = [results[k]["realizations"] for k in keys]
    trained = [np.mean([k[0] for k in results[k]["training"]["k"]]) for k in keys]
    fresh = [np.array([k[0] for k in results[k]["fresh"]["k"]]) for k in keys]
    ax = axes[3]
    ax.plot(n, trained, "o-", color="0.6", label="those that trained it")
    ax.errorbar(n, [f.mean() for f in fresh], yerr=[f.std(ddof=1) for f in fresh], fmt="o-",
                color="0.1", capsize=3, label="16 it never saw")  # fmt: skip
    ax.axhline(np.mean([k[0] for k in row["uniform"]["k"]]), ls=":", color="0.4",
               label="uniform thinning")  # fmt: skip
    if "laminate" in results:
        ax.axhline(results["laminate"]["bound"], ls="--", color="0.4", label="laminate bound")
    ax.set_xscale("log", base=2)
    ax.set_xticks(n, [str(v) for v in n])
    ax.set_xlabel("realizations that train the design", fontsize=9)
    ax.set_ylabel("$k_x$ of the realizations", fontsize=9)
    ax.legend(fontsize=7, loc="lower right", bbox_to_anchor=(1.0, 0.1))
    fig.tight_layout()
    fig.savefig(out / "sections.png", dpi=130)
    plt.close(fig)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="a coarser grid, fewer of all")
    parser.add_argument("--realizations", nargs="+", type=int, default=[1, 2, 4, 8, 16])
    parser.add_argument("--insulated", action="store_true", help="the conductor insulated")
    parser.add_argument("--fraction", type=float, default=None,
                        help="the coverage of the model at full intensity (0.6)")  # fmt: skip
    parser.add_argument("--cvar", type=float, default=None,
                        help="for the mean of this share of the worst realizations")  # fmt: skip
    parser.add_argument("--refresh", type=int, default=0,
                        help="a new batch of realizations every this many iterations")  # fmt: skip
    parser.add_argument("--fresh", type=int, default=None,
                        help="realizations never seen that check each design (16)")  # fmt: skip
    parser.add_argument("--out", type=Path, default=Path("intensity_designs_out"))
    args = parser.parse_args(argv)
    grid, iterations, fresh = (20, 60, 4) if args.quick else (32, 300, 16)
    fresh = fresh if args.fresh is None else args.fresh  # the same seeds, the first ones
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "results.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    warnings.simplefilter("ignore", UserWarning)  # spheres of 2.2 voxels told; 1.4 if quick
    risk = "" if args.cvar is None else f"_cvar{args.cvar}"  # designs for the worst
    risk += f"_fresh{args.refresh}" if args.refresh else ""  # on realizations drawn afresh
    if args.fraction is not None and args.fraction != MODEL["volume_fraction"]:
        dense = {**MODEL, "volume_fraction": args.fraction}  # a model of its own
        results[f"laminate_{args.fraction}"] = laminate(grid, model=dense)
        for n in args.realizations:
            results[f"dense_{args.fraction}_{n}{risk}"] = design(
                n, grid, iterations, fresh, model=dense, cvar=args.cvar, refresh=args.refresh
            )
            path.write_text(json.dumps(results, indent=1))
        return 0
    results["laminate"] = laminate(grid)
    for n in args.realizations:
        results[f"max_x_{n}{risk}"] = design(n, grid, iterations, fresh, cvar=args.cvar,
                                             refresh=args.refresh)  # fmt: skip
        path.write_text(json.dumps(results, indent=1))
        table(results)
    if args.insulated:
        results[f"insulated{risk}"] = design(8, grid, iterations, fresh, INSULATED,
                                             cvar=args.cvar, refresh=args.refresh)  # fmt: skip
        path.write_text(json.dumps(results, indent=1))
    risks(results)
    sections(results, args.out, grid)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
