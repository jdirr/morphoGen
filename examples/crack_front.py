"""The toughness of patterned and random planes for a crack that stays in them.

A crack held in a plane (a glued joint, two printed layers, a cleavage plane) has a front that the
tough places of the plane hold back (`morphogen.fracture.front`, theory notes §436 and §437):

* `patterns`: the toughness of seven patterns that all have 30 % of tough material, over their
  mean toughness, for a tough material 1.25 to 3 times as tough: from nothing to 87 % more than
  the mean, by the pattern alone;
* `disorder`: planes of discs thrown at random, squares of 2 to 64 diameters, against the closed
  form of a wide front (Démery, Lecomte & Rosso 2014);
* `cell`: a cell of tough balls: the least energy of a crack free to leave its plane
  (`morphogen.fracture.crack_energy`), and the toughness of its planes;
* `specimens`: how wide a specimen must be to measure the toughness of a random plane, by its
  stiffness;
* `time`: the same growth under loads that rise more and more slowly, from smooth to jerky (Barés,
  Barbier & Bonamy 2013).

    python examples/crack_front.py                     # all of them: about a minute
    python examples/crack_front.py patterns time       # those named
"""

import sys
import time

import numpy as np

import morphogen as mg
from morphogen.fracture import (
    CrackEnergyProblem,
    CrackFrontProblem,
    front_toughness,
    toughness_size,
    wide_front_toughness,
)
from morphogen.models import get_model

CONTRASTS = (1.25, 1.5, 2.0, 3.0)
#: The pixels by side of the period of a pattern, those by diameter of the random discs
PERIOD, DIAMETER = 96, 8
#: The share of tough material
TOUGH = 0.3


def tiles(n: int = PERIOD) -> dict:
    """The patterns, on one period: x (the first axis) along the growth, z along the front."""
    x, z = (np.arange(n) + 0.5) / n, (np.arange(n) + 0.5)[None] / n
    x = x[:, None] * np.ones((1, n))
    across, side = np.abs(z - 0.5), np.sqrt(2 * TOUGH)  # (of a triangle as high as wide)
    ramp = np.clip((x - 0.5) / side + 0.5, 0, 1) * ((x > 0.5 - side / 2) & (x < 0.5 + side / 2))
    one, two = np.sqrt(TOUGH / np.pi), np.sqrt(TOUGH / 2 / np.pi)
    rows = [(x - u) ** 2 + (z - v) ** 2 < two**2 for u, v in ((0.25, 0.25), (0.75, 0.75))]
    return {
        "bands along the path": np.broadcast_to(across < TOUGH / 2, (n, n)),
        "discs, staggered": rows[0] | rows[1],
        "discs in rows": (x - 0.5) ** 2 + (z - 0.5) ** 2 < one**2,
        "triangles, the point first": across < side / 2 * ramp,
        "triangles, the base first": (across < side / 2 * ramp)[::-1],
        "chevrons at 45 degrees": (x + across) % 1 < TOUGH,
        "bands across the path": x < TOUGH,
    }


def discs(width: int, seed: int) -> np.ndarray:
    """A periodic square of ``width`` diameters where the discs of a Boolean model are tough (the
    section of one of short parallel cylinders)."""
    model = get_model("boolean_cylinders")(
        radius=0.5, length=0.5, volume_fraction=TOUGH,
        orientation={"type": "aligned", "direction": [0, 0, 1]},
    )  # fmt: skip
    micro = model.generate(mg.Domain((width, width, 2.0), periodic=True), seed=seed)
    return micro.voxelize((width * DIAMETER, width * DIAMETER, 1)).data[:, :, 0] > 0


def patterns() -> None:
    print(f"toughness / mean toughness, {TOUGH:.0%} of tough material" + " " * 6
          + "".join(f"{c:8g}" for c in CONTRASTS) + "   times as tough")  # fmt: skip
    for name, tough in tiles().items():
        found = []
        for contrast in CONTRASTS:
            problem = CrackFrontProblem(np.where(tough, contrast, 1.0))
            found.append(problem.peak(step=1 / 128) / problem.mean)
        print(f"  {name:48s}" + "".join(f"{v:8.3f}" for v in found))


def disorder(contrast: float = 2.0) -> None:
    print(f"discs at random, {contrast:g} times as tough: toughness / mean toughness")
    for width, draws in ((2, 32), (4, 32), (8, 24), (16, 12), (32, 6), (64, 3)):
        found = []
        for seed in range(draws):
            tough = discs(width, seed)
            if tough.any() and not tough.all():
                problem = CrackFrontProblem(np.where(tough, contrast, 1.0))
                found.append(problem.peak(step=1 / 16) / problem.mean)
        print(f"  squares of {width:3d} diameters: {np.mean(found):.3f} "
              f"± {np.std(found, ddof=1):.3f}")  # fmt: skip
    law = wide_front_toughness(problem.mean, problem.variation) / problem.mean
    print(f"  a wide front, weak contrast: {law:.3f}")


def cell(contrast: float = 2.0) -> None:
    model = get_model("hardcore_spheres")(radius=0.5, volume_fraction=TOUGH)
    image = model.generate(mg.Domain((6, 6, 6), periodic=True), seed=1).voxelize((64, 64, 64))
    toughness = {0: 1.0, 1: contrast}
    least = [CrackEnergyProblem(image, toughness).solve(axis, tol=5e-3).energy for axis in "xyz"]
    planes = front_toughness(image, toughness, planes=8)
    held = [front.average for front in planes.values()]
    print(f"balls {contrast:g} times as tough, {TOUGH:.0%}, over the toughness of the matrix")
    print(f"  the least energy of a crack: {min(least):.3f} to {max(least):.3f}")
    print(f"  the mean toughness of the planes: {np.mean([f.mean for f in planes.values()]):.3f}")
    print(f"  a front held in a plane: {min(held):.3f} to {max(held):.3f}")


def specimens(contrast: float = 2.0) -> None:
    planes = [CrackFrontProblem(np.where(discs(32, seed), contrast, 1.0)) for seed in range(6)]
    study = toughness_size(planes, stiffness=(0.0, 0.3, 1.0, 3.0), step=1 / 16)
    print(f"specimens cut in planes of discs {contrast:g} times as tough, over the mean toughness")
    print("  width (diameters)" + "".join(f"   stiffness {s:<3g}" for s in study.stiffness))
    for i, width in enumerate(study.width):
        print(f"  {width / DIAMETER:17g}" + "".join(
            f"  {study.toughness[i, j] / study.mean:.3f} ± {study.scatter[i, j] / study.mean:.3f}"
            for j in range(len(study.stiffness))))  # fmt: skip
    limit, error = study.limit / study.mean, study.limit_error / study.mean
    print(f"  a wide specimen: {limit:.3f} ± {error:.3f}; no size effect at the stiffness "
          f"{study.unbiased():.2f}")  # fmt: skip
    for s in study.stiffness:
        print(f"  within 5 % from {study.size(0.05, s) / DIAMETER:.3g} diameters for one specimen "
              f"of stiffness {s:g}")  # fmt: skip


def growth() -> None:
    noise = 1 + 0.25 * np.random.default_rng(1).standard_normal((64, 64))
    problem, stiffness = CrackFrontProblem(np.maximum(noise, 0.05)), 2.6e-3
    print("a noise of toughness, 25 %: the share of the time during which the front creeps (slower "
          "than a tenth of its mean speed)")  # fmt: skip
    for rate in (1e-3, 1e-4, 1e-5):
        motion = problem.drive(rate, stiffness, advance=50)
        print(f"  load rate {rate:g}: {motion.quiet():.2f}; the highest load {motion.highest:.3f}")
    highest = problem.solve().growth(stiffness).driving.max()
    print(f"  no rate at all: the highest load {highest:.3f}")


if __name__ == "__main__":
    cases = {"patterns": patterns, "disorder": disorder, "cell": cell, "specimens": specimens,
             "time": growth}  # fmt: skip
    for name in sys.argv[1:] or cases:
        started = time.perf_counter()
        cases[name]()
        print(f"  ({time.perf_counter() - started:.0f} s)\n", flush=True)
