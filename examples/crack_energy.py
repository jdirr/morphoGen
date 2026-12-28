"""The effective crack energy of microstructures against published values.

The least energy of a crack through a periodic cell (`morphogen.fracture.crack_energy`),
relative to the matrix, or to the weak plane of the grains, for cells of the kinds that three
papers computed by other solvers:

* `ball`: one ball in a cubic cell (Schneider 2020), whose best crack is flat, hence exact;
* `fibres`: sections of continuous fibres ten times tougher than their matrix, at 50 %
  (Schneider 2020), in seven directions;
* `pores`: two hundred equal spherical pores packed by mechanical contraction (Ernesti &
  Schneider 2021), one cell in one direction; the least gap between them, a tenth of their
  diameter and half of that at 50 %, is measured on Fig. 11 of the paper, which does not give it;
* `plane`, `space`: polycrystals whose grains have a weak plane, ten times weaker than the two
  others (Ernesti & Schneider 2022, values read on their Figs. 4a and 7a), in the plane and
  in space.

The cells of the papers are not published: these are other draws, from the generators of
morphoGen. Each value is printed with its scatter (standard deviation), between the directions
and the draws, and the published one beside it.

    python examples/crack_energy.py                  # all of them: a few minutes
    python examples/crack_energy.py ball plane       # those named
"""

import math
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

import morphogen as mg
from morphogen.fracture import CrackEnergyProblem
from morphogen.models import get_model
from morphogen.orientations import random_orientations

CUBE = mg.Domain((1.0, 1.0, 1.0), periodic=True)
SLICE = mg.Domain((1.0, 1.0, 0.02), periodic=True)
#: The axes of a grain: the crack along its weak plane costs 1, across it 10
WEAK_PLANE = [1.0, 10.0, 10.0]


def show(what: str, energies, published: str, started: float) -> None:
    energies = np.asarray(energies)
    scatter = f" ± {energies.std(ddof=1):.3f}" if energies.size > 1 else ""
    print(f"{what:52s} {energies.mean():.4f}{scatter:9s} published {published:16s} "
          f"{time.perf_counter() - started:5.0f} s", flush=True)  # fmt: skip


def ball(n: int = 32, fraction: float = 0.1289) -> None:
    x = (np.arange(n) + 0.5) / n - 0.5
    radius = (0.75 * fraction / math.pi) ** (1 / 3)
    data = x[:, None, None] ** 2 + x[None, :, None] ** 2 + x[None, None] ** 2 < radius**2
    for contrast, published in ((0.01, 0.6946), (0.1, 0.7225), (10.0, 1.0), (100.0, 1.0)):
        started = time.perf_counter()
        crack = CrackEnergyProblem(data.astype(int), {0: 1.0, 1: contrast}).solve("x")
        exact = min(1.0, 1.0 - (1.0 - contrast) * math.pi * radius**2)
        show(f"a ball {contrast:g} times as tough, {n}^3 (exact {exact:.4f})", [crack.energy],
             f"{published:.4f}", started)  # fmt: skip


def fibres(count: int = 100, n: int = 256) -> None:
    started = time.perf_counter()
    radius = math.sqrt(0.5 / count / math.pi)
    model = get_model("long_fibers")(radius=radius, volume_fraction=0.5, misalignment=0.0,
                                     min_gap=0.2 * radius)  # fmt: skip
    image = model.generate(SLICE, seed=1).voxelize((n, n, 1))
    problem = CrackEnergyProblem(image, {0: 1.0, 1: 10.0})
    cracks = problem.rose(range(0, 91, 15), tol=2e-3)
    show(f"{count} fibres, {n}^2", [c.energy for c in cracks], "1.034 ± 0.009", started)


def contracted(fraction: float, gap: float = 0.1, count: int = 200, seed: int = 0) -> tuple:
    """The centres and the radius of ``count`` equal spheres packed in the unit cell by
    mechanical contraction (Williams & Philipse 2003), ``gap`` diameters apart at least. Points
    at random, in a cell so large that the spheres fill a thousandth of it, are brought together
    by small steps; after each step the spheres that overlap are pushed apart until they touch.
    The packing keeps the crowds and the voids of the points."""
    rng = np.random.default_rng(seed)
    centres, radius = rng.random((count, 3)), (0.75 * fraction / count / math.pi) ** (1 / 3)
    last = fraction * (1 + gap) ** 3  # (of the spheres with half the gap around them)
    dense = 1e-3
    while True:
        distance = 2 * (0.75 * dense / count / math.pi) ** (1 / 3)
        while True:
            tree = cKDTree(centres, boxsize=1.0)
            i, j = tree.query_pairs(distance * (1 - 1e-7), output_type="ndarray").T
            if i.size == 0:
                break
            apart = centres[i] - centres[j]
            apart -= np.round(apart)
            length = np.maximum(np.linalg.norm(apart, axis=1), 1e-12)[:, None]
            push = 0.5 * (distance - length) / length * apart
            np.add.at(centres, i, push)
            np.add.at(centres, j, -push)
            centres %= 1.0
            centres[centres >= 1.0] = 0.0  # (round-off)
        if dense >= last:
            return centres, radius
        dense = min(last, dense * (1.02 if dense < 0.5 else 1.005))


def spheres(centres, radius: float, n: int) -> np.ndarray:
    """The voxels of the periodic unit cell whose centres are in the spheres."""
    grid = np.stack(np.meshgrid(*3 * [(np.arange(n) + 0.5) / n], indexing="ij"), axis=-1)
    nearest, _ = cKDTree(centres, boxsize=1.0).query(grid.reshape(-1, 3), workers=-1)
    return (nearest.reshape(n, n, n) < radius).astype(int)


def pores(n: int = 128) -> None:
    cases = ((0.05, 0.1, 0.871), (0.25, 0.1, 0.535), (0.4, 0.1, 0.412), (0.5, 0.05, 0.305))
    for fraction, gap, published in cases:
        started = time.perf_counter()
        problem = CrackEnergyProblem(spheres(*contracted(fraction, gap), n), {0: 1.0, 1: 0.0})
        energies = [problem.solve(axis, tol=2e-3).energy for axis in "xyz"]
        show(f"200 pores, {fraction:.0%}, {gap:g} diameters apart, {n}^3", energies,
             f"{published}", started)  # fmt: skip


def polycrystal(domain, shape, count: int, seed: int) -> CrackEnergyProblem:
    """A Voronoi polycrystal of random crystals; in the plane, turned about its normal."""
    grains = get_model("voronoi")(n_cells=count, crystal_orientations=True)
    labels = grains.generate(domain, seed=seed).labels(shape).data
    rng = np.random.default_rng(seed)
    euler = random_orientations(rng, count)
    if shape[2] == 1:
        euler = np.stack([rng.uniform(0, 360, count), np.zeros(count), np.zeros(count)], axis=1)
    return CrackEnergyProblem(np.zeros(shape, dtype=int), WEAK_PLANE, grains=labels,
                              orientations=euler)  # fmt: skip


def plane(count: int = 256, n: int = 128, draws: int = 4) -> None:
    started = time.perf_counter()
    energies = []
    for seed in range(1, draws + 1):
        problem = polycrystal(SLICE, (n, n, 1), count, seed)
        energies += [crack.energy for crack in problem.rose((0, 90), tol=5e-3)]
    show(f"{count} grains of the plane, {n}^2, {draws} draws", energies, "1.47 ± 0.11", started)


def space(count: int = 216, n: int = 64) -> None:
    started = time.perf_counter()
    problem = polycrystal(CUBE, (n, n, n), count, 1)
    show(f"{count} grains, {n}^3", [problem.solve(axis, tol=3e-3).energy for axis in "xyz"],
         "5.17", started)  # fmt: skip


if __name__ == "__main__":
    cases = {f.__name__: f for f in (ball, fibres, pores, plane, space)}
    for name in sys.argv[1:] or cases:
        cases[name]()
