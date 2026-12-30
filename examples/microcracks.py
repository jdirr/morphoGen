"""How microcracks make a fast crack faster: the fractographs of Guerra et al. (2012).

A fast crack in PMMA goes ahead by microcracks: each opens when a front, that of the main crack or
of another microcrack, comes within its own distance of it, and grows as a disc at one low speed
until it meets the others. Guerra, Scheibert, Bonamy & Dalmas (PNAS 109, 390-394) read these events
on the conic marks that they leave, and found that the crack, step by step, goes up to twice as fast
as any of the microcracks. The rule is the option `trigger` of the model `geodesic_voronoi`
(`morphogen.models.triggered`, theory notes §438).

* `speed`: the speed of the crack over that of the microcracks, for the density and the mean
  distance of activation of eight fractographs, against the values that they rebuilt (read on
  their figure to about 0.02): every microcrack at the mean distance, or each at its own, drawn
  from their law;
* `marks`: one of these fractographs drawn again, written as an image (out/microcracks/marks.png:
  the zones of the microcracks in shades, the successive fronts in lines), and the shares of the
  two kinds of boundaries: parabolas against the main front, hyperbolas between microcracks.

    python examples/microcracks.py            # both: some twenty seconds
"""

import math
import sys
import time
from pathlib import Path

import numpy as np

import morphogen as mg
from morphogen.domain import Grid
from morphogen.models.triggered import FrontGerms, front_speed

#: Microcracks per mm2 and the speed of the crack over theirs (Guerra et al. 2012)
MEASURED = ((8.0, 1.02), (11.8, 1.03), (24.3, 1.15), (27.5, 1.17), (36.1, 1.40), (45.0, 1.67),
            (52.5, 1.77), (64.6, 1.97))  # fmt: skip
#: The least distance of activation (mm)
LEAST = 4e-3


def distance(density: float) -> float:
    """The mean distance of activation (mm) at a density of microcracks (per mm2): their law."""
    return min(4.5 + density, 50.0) * 1e-3


def draw(density: float, count: int, rng, spread: bool) -> tuple:
    """Germs in a periodic square and their distances of activation: the mean one, or (``spread``)
    each its own, whose probability falls as a straight line from the least to the largest."""
    side, mean = math.sqrt(count / density), distance(density)
    largest = LEAST + 3 * (mean - LEAST)
    reach = largest - (largest - LEAST) * np.sqrt(rng.random(count))
    return rng.random((count, 2)) * side, reach if spread else np.full(count, mean), side


def speed(count: int = 1500, draws: int = 6) -> None:
    print("the speed of a crack over that of its microcracks")
    print("  per mm2   distance (um)   measured   all at the mean   each its own   the closed form")
    for density, measured in MEASURED:
        found = []
        for spread in (False, True):
            runs = []
            for seed in range(draws):
                germs, reach, side = draw(density, count, np.random.default_rng(seed), spread)
                runs.append(FrontGerms.steady(germs, reach, (side, side)).speed)
            found.append(np.mean(runs))
        reach = distance(density)
        print(f"  {density:7g}  {1e3 * reach:13.1f}  {measured:9.2f}  {found[0]:16.2f}  "
              f"{found[1]:13.2f}  {front_speed(density, reach):16.2f}", flush=True)  # fmt: skip


def marks(density: float = 45.0, n: int = 800, margin: float = 0.25) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng, low = np.random.default_rng(3), np.array([0.0, -margin])  # (mm; the germs around too)
    size = np.array([1.0 + margin, 1.0 + 2 * margin])
    germs = low + rng.random((rng.poisson(density * size.prod()), 2)) * size
    fronts = FrontGerms.from_plane(germs, distance(density))
    zones, times = (a[:, :, 0] for a in fronts.zones(Grid(mg.Domain((1, 1, 1 / n)), (n, n, 1))))
    print(f"a fractograph of 1 mm2, {density:g} microcracks per mm2: {len(np.unique(zones)) - 1} "
          f"marks, the crack {1 / times[-1].mean():.2f} times as fast as they are")  # fmt: skip
    pairs = [np.sort([a.ravel(), b.ravel()], axis=0)
             for a, b in ((zones[1:], zones[:-1]), (zones[:, 1:], zones[:, :-1]))]  # fmt: skip
    pairs = np.concatenate(pairs, axis=1)
    pairs = pairs[:, pairs[0] != pairs[1]]
    plane = np.mean(pairs[0] == -1)  # (the zone of the main front)
    print(f"  boundaries: {plane:.0%} against the main front (parabolas), {1 - plane:.0%} between "
          "microcracks (hyperbolas)")  # fmt: skip
    shades = np.append(rng.uniform(0.55, 0.9, len(germs)), 1.0)[zones]
    figure, axes = plt.subplots(figsize=(6, 6))
    axes.imshow(shades.T, origin="lower", extent=(0, 1, 0, 1), cmap="gray", vmin=0, vmax=1)
    ticks = (np.arange(n) + 0.5) / n
    axes.contour(ticks, ticks, times.T, levels=np.arange(0.02, 1, 0.02), colors="tab:red",
                 linewidths=0.6)  # fmt: skip
    seen = np.all((germs > 0) & (germs < 1), axis=1)
    axes.plot(*germs[seen].T, ".", color="black", markersize=3)
    axes.set(xlabel="mm (the crack comes from the left)", ylabel="mm")
    out = Path("out/microcracks")
    out.mkdir(parents=True, exist_ok=True)
    figure.savefig(out / "marks.png", dpi=150, bbox_inches="tight")
    print(f"  {out / 'marks.png'}")


if __name__ == "__main__":
    cases = {f.__name__: f for f in (speed, marks)}
    for name in sys.argv[1:] or cases:
        started = time.perf_counter()
        cases[name]()
        print(f"  ({time.perf_counter() - started:.0f} s)\n", flush=True)
