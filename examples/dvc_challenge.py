"""The volumes of the DVC Challenge 2.0 (Tong et al. 2026) against morphogen.imaging: the
lengths of their autocorrelation, the representative volume of their texture and their
noise floor computed again on the paper's own data, fetched from the NIST Public Data
Repository (docs/imaging.md, theory notes §246).

1. The synthetic wood of Chen et al. (four volumes, 9 to 35 MB): the lengths at 1/e and 0.10
   on a central region of the edge of the paper's representative volume, against its
   Table 5; the noise floor of its procedure (5 % of the 8-bit scale added to the
   reference, its subsets and steps), measured by subsets and in closed form (the noise
   clipped at 0 and 255), against its Table 5 in its axes; the model ``wood_cells`` built
   from the cells and the lumen fraction of the spruce and the birch, its lengths against
   theirs.
2. The synthetic beads of Patel (110 MB): their lengths and noise floor, and their
   sinusoidal field measured by DVC and fitted by the paper's Eq. 12 (the bundle holds no
   ground truth).

    python examples/dvc_challenge.py --data nist_dvc           # downloads ~190 MB
    python examples/dvc_challenge.py --data nist_dvc --quick   # fewer subsets
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from scipy import optimize

import morphogen as mg
from morphogen.imaging import correlation, optics, registration
from morphogen.imaging.autocorrelation import autocorrelation
from morphogen.imaging.render import Imaging, render
from morphogen.validation import dvc_challenge as dc

WOOD = ("Chen_Balsa", "Chen_Birch_S1", "Chen_Birch_S2", "Chen_Spruce")
#: The cells of the wood read from the period of the autocorrelation across the grain
#: (voxels) and the fraction of the lumens, and the arrangement of ``wood_cells``
CELLS = {"Chen_Spruce": ("rectangular", 70, 0.70), "Chen_Birch_S1": ("hexagonal", 39, 0.32)}


def central(data, edge: int):
    c = np.asarray(data.shape) // 2
    lo = np.maximum(c - edge // 2, 0)
    return data[lo[0] : lo[0] + edge, lo[1] : lo[1] + edge, lo[2] : lo[2] + edge]


def noise_floor(image, subset: int, step: int, samples: int, seeds: int = 2):
    """The noise floor of the paper's procedure, measured on ``samples`` subsets and in
    closed form."""
    ref8 = optics.add_noise(image, 0.0, bits=8)
    pts = registration.grid_points(ref8.shape, subset, step)
    if len(pts) > samples:
        pts = pts[np.random.default_rng(0).choice(len(pts), samples, replace=False)]
    measured = []
    for seed in range(seeds):
        second = optics.add_noise(ref8, 0.05, seed=seed).data
        out = registration.register(ref8.data, second, pts, subset=subset)
        kept = out.converged  # subsets without texture are left out, as in the closed form
        measured.append(registration.displacement_errors(out.displacement[kept]).noise_floor)
    closed = registration.noise_floor(
        ref8.data, 0.05 * 255, pts, subset=subset, noisy_images=1, clip=(0, 255)
    )
    return np.mean(measured, axis=0), closed


def wood(folder: str, samples: int) -> None:
    paths = dc.fetch(WOOD, folder)
    print("wood (Table 5; noise floors in the paper's axes, its x our y)")
    print(f"  {'volume':14} {'L 1/e':>11} {'L 0.10':>11} | noise floor: measured, closed, paper")
    for name in WOOD:
        image = next(iter(dc.volumes(paths[name]).values()))
        row = dc.TABLE[name]
        t0 = time.perf_counter()
        lengths = autocorrelation(central(image.data, row["rve"][0])).lengths()
        measured, closed = noise_floor(image, row["subset"], row["step"], samples)
        ours = lambda v: " ".join(f"{x:.4f}" for x in dc.paper_axes(v))  # noqa: E731
        paper = " ".join(f"{x:.4f}" for x in row["noise_floor"])  # already in its axes
        print(
            f"  {name:14} {lengths['feature']:5.1f} ({row['feature']:4.1f}) "
            f"{lengths['mesoscale']:5.1f} ({row['mesoscale']:4.1f}) | {ours(measured)}, "
            f"{ours(closed)}, {paper} ({time.perf_counter() - t0:.0f} s)"
        )
        if name in CELLS:
            arrangement, period, lumen = CELLS[name]
            h = image.spacing[0]
            size = period * h
            wall = size * (1.0 - np.sqrt(lumen))  # the double wall of square cells
            model = mg.get_model("wood_cells")(
                arrangement=arrangement, cell_size=size, s2_thickness=(wall - 0.26) / 2 - 0.28
            )
            n = 160
            micro = model.generate(mg.Domain.cube(n * h, periodic=True), seed=1)
            levels = {0: 0.0, 1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0, 5: 0.0}
            grey = render(micro, imaging=Imaging(levels=levels, supersampling=2), shape=n)
            ours = autocorrelation(grey.data).lengths()
            theirs = autocorrelation(central(image.data, n)).lengths()
            print(
                f"    wood_cells of cells {size:.1f} µm, lumens {lumen:.2f}: "
                f"{ours['feature']:.1f} and {ours['mesoscale']:.1f} voxels against "
                f"{theirs['feature']:.1f} and {theirs['mesoscale']:.1f}"
            )


def beads(folder: str, samples: int, quick: bool) -> None:
    path = dc.fetch("Patel_Beads", folder)["Patel_Beads"]
    images = dc.volumes(path)
    ref, moved = images["I_0"], images["I_1"]
    row = dc.TABLE["Patel_Beads"]
    lengths = autocorrelation(central(ref.data, 128)).lengths()
    measured, closed = noise_floor(ref, row["subset"], row["step"], samples)
    print(
        f"beads (Patel): L 1/e {lengths['feature']:.2f} ({row['feature']}), L 0.10 "
        f"{lengths['mesoscale']:.2f} ({row['mesoscale']}); noise floor {measured.round(4)} "
        f"measured, {closed.round(4)} closed, {row['noise_floor']} in the paper"
    )
    step = 40 if quick else 20
    t0 = time.perf_counter()
    field = correlation.correlate(ref, moved, subset=41, step=step)
    ux = field.grid()[..., 0].mean(axis=(0, 2))
    y = np.unique(field.points[:, 1]) + 0.5
    length = float(ref.shape[1])

    def averaged(p):  # Eq. 12 averaged over the subsets
        a0, a1, l0, l1 = p
        s = y[:, None] + np.linspace(-20, 20, 81)[None]
        t = s / length
        return ((a0 + (a1 - a0) * t) * np.sin(2 * np.pi * s / (l0 + (l1 - l0) * t))).mean(axis=1)

    best = min(
        (
            optimize.least_squares(
                lambda p: averaged(p) - ux,
                [0.1, 0.05, l0, l1],
                bounds=([0, 0, 20, 2], [2, 2, 600, 300]),
            )
            for l0 in (100, 150, 200, 250)
            for l1 in (5, 10, 20, 40)
        ),
        key=lambda r: r.cost,
    )
    print(
        f"  its field ({len(field.points)} subsets of 41, {time.perf_counter() - t0:.0f} s): "
        f"u_x along y, A from {best.x[0]:.3f} to {best.x[1]:.3f} voxel, λ from "
        f"{best.x[2]:.0f} to {best.x[3]:.0f} voxels (residual "
        f"{np.sqrt(np.mean(best.fun**2)):.4f} of {np.sqrt(np.mean(ux**2)):.4f})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="nist_dvc", help="folder of the archives")
    parser.add_argument("--quick", action="store_true", help="fewer subsets")
    args = parser.parse_args()
    samples = 16 if args.quick else 64
    wood(args.data, samples)
    beads(args.data, samples, args.quick)


if __name__ == "__main__":
    main()
