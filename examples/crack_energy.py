"""The effective crack energy of microstructures against published values.

The least energy of a crack through a periodic cell (`morphogen.fracture.crack_energy`),
relative to the matrix, or to the weak plane of the grains, for cells of the kinds that three
papers computed by other solvers:

* `ball`: one ball in a cubic cell (Schneider 2020), whose best crack is flat, hence exact;
* `fibres`: sections of continuous fibres ten times tougher than their matrix, at 50 %
  (Schneider 2020), in seven directions;
* `pores`: two hundred equal spherical pores (Ernesti & Schneider 2021);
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


def pores(n: int = 64, draws: int = 3) -> None:
    for fraction, published in ((0.05, 0.871), (0.25, 0.535)):
        started = time.perf_counter()
        radius = (0.75 * fraction / 200 / math.pi) ** (1 / 3)
        model = get_model("hardcore_spheres")(radius=radius, volume_fraction=fraction)
        energies = []
        for seed in range(1, draws + 1):
            image = model.generate(CUBE, seed=seed).voxelize((n, n, n))
            problem = CrackEnergyProblem(image, {0: 1.0, 1: 0.0})
            energies += [problem.solve(axis, tol=2e-3).energy for axis in "xyz"]
        show(f"200 pores, {fraction:.0%}, {n}^3, {draws} draws", energies, f"{published}", started)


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
