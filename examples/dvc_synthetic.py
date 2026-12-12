"""Synthetic volumes for digital volume correlation with morphogen.imaging, after the DVC
Challenge 2.0 of Tong et al. (2026) (docs/imaging.md, theory notes §242 to §244).

1. Fluorescent beads like the paper's synthetic sets (Section 3.2.1): Poisson-disc beads
   imaged through a Gaussian point spread function, their autocorrelation lengths and the
   representative volume of their texture against the paper's (Table 9 and Table S1), the
   subset of its fit (Fig. 24a), and the noise floor of the paper's procedure (k = 5 % of
   the full scale added to the 8-bit reference, subsets of 31 voxels) measured by the
   correlation of subsets and in closed form.
2. The translation case of the paper (0 to 1 voxel by 0.1), written as its datasets (TIFF
   stacks if tifffile is installed, else NumPy files; the ground truth; the metadata) and
   measured back: the bias and the noise floor of each step.
3. A ground truth that follows a microstructure: stiff spheres in a soft matrix stretched
   by 2 %, their periodic elastic field (the FFT solver), imaged and measured.

    python examples/dvc_synthetic.py --out dvc_beads           # a few minutes
    python examples/dvc_synthetic.py --out dvc_beads --quick   # smaller, under a minute
"""

from __future__ import annotations

import argparse
import importlib.util
import time

import numpy as np

import morphogen as mg
from morphogen.homogenization import Material
from morphogen.imaging import deformations as dfm
from morphogen.imaging import dvc, optics, registration
from morphogen.imaging.autocorrelation import autocorrelation, subset_size, texture_rve
from morphogen.imaging.render import Beads, Imaging, bead_centres, render

#: The synthetic beads of the paper (Table 9 and Table S1, Yang Beads S1 to S3)
PAPER = {"feature": 2.4, "mesoscale": 3.9, "rve": (12, 18), "noise_floor": 0.002}


def beads(size: int) -> tuple[Beads, Imaging]:
    domain = mg.Domain.cube(float(size), periodic=True)  # lengths in voxels
    centres = bead_centres(domain, density=0.01, min_distance=3.0, seed=1)
    imaging = Imaging(psf=optics.PointSpread(1.6), acquisition=optics.Acquisition(bits=8))
    return Beads(centres, domain, brightness=0.8), imaging


def texture_and_noise(size: int) -> None:
    structure, imaging = beads(size)
    reference = imaging.acquisition.record(render(structure, imaging=imaging, shape=size).data)
    lengths = autocorrelation(reference).lengths()
    rve = texture_rve(reference, start=6, step=6)
    print(f"beads: {structure.count} of them, 0.01 per voxel^3, σ = 1.6 voxel")
    print(
        f"  1/e length {lengths['feature']:.2f} voxels (paper {PAPER['feature']}), "
        f"0.10 length {lengths['mesoscale']:.2f} (paper {PAPER['mesoscale']})"
    )
    print(
        f"  representative region of the texture: {rve.rve['feature']} voxels at 1/e, "
        f"{rve.rve['mesoscale']} at 0.10 (paper {PAPER['rve'][0]} to {PAPER['rve'][1]})"
    )
    print(f"  subset of the fit of the paper: {subset_size(lengths['feature'])} voxels")
    pts = registration.grid_points(reference.shape, 31, 16)
    measured = []
    for seed in range(3):
        second = optics.add_noise(reference, 0.05, seed=seed).data
        out = registration.register(reference, second, pts, subset=31)
        measured.append(registration.displacement_errors(out.displacement).noise_floor)
    closed = registration.noise_floor(reference, 0.05 * 255, pts, subset=31, noisy_images=1)
    print(
        f"  noise floor, subsets of 31, k = 5 %: measured {np.mean(measured):.4f} voxel, "
        f"closed form {np.mean(closed):.4f} (paper {PAPER['noise_floor']})"
    )


def translations(size: int, out: str) -> None:
    structure, imaging = beads(size)
    grid = mg.Domain.cube(float(size)).grid(size)
    cases = dvc.challenge_deformations("translation", grid)
    t0 = time.perf_counter()
    series = dvc.synthetic_series(structure, cases, imaging=imaging, grid=grid, seed=2)
    formats = ("tiff",) if importlib.util.find_spec("tifffile") else ("npy",)
    folder = series.write(out, formats=formats, truth_step=8)
    print(
        f"translations: {len(cases)} volumes of {size}^3 written to {folder} "
        f"({', '.join(formats)}) in {time.perf_counter() - t0:.0f} s"
    )
    pts = registration.grid_points(series.grid.shape, 31, 16)
    print(f"  {'shift':>6} {'bias x':>8} {'noise x':>8} {'u_rms':>8}")
    for i, case in enumerate(cases):
        found = registration.register(series.reference, series.deformed[i], pts, subset=31)
        err = registration.displacement_errors(found.displacement, series.truth(i, pts))
        print(
            f"  {case.translation[0]:6.1f} {err.bias[0]:8.4f} {err.noise_floor[0]:8.4f} "
            f"{err.rms:8.4f}"
        )


def elastic(size: int) -> None:
    model = mg.models.HardcoreSpheres(radius=2.0, volume_fraction=0.3)
    micro = model.generate(mg.Domain.cube(24.0, periodic=True), seed=3)
    mats = {0: Material(young=1.0, poisson=0.45), 1: Material(young=20.0, poisson=0.3)}
    field = dfm.elastic_field(micro.voxelize(24), mats, np.diag([0.02, -0.005, -0.005]))
    imaging = Imaging(levels={0: 0.25, 1: 0.75}, psf=optics.PointSpread(0.4))
    series = dvc.synthetic_series(micro, [field], imaging=imaging, shape=size, seed=1)
    pts = registration.grid_points(series.grid.shape, 15, 6)
    found = registration.register(series.reference, series.deformed[0], pts, subset=15, search=2)
    truth = series.truth(0, pts)
    err = registration.displacement_errors(found.displacement, truth)
    print(
        f"elastic field of a packing stretched by 2 %: |u| up to {np.abs(truth).max():.2f} "
        f"voxel, measured with u_rms = {err.rms:.4f} voxel (affine subsets of 15 voxels in a "
        "field that varies within them)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="dvc_beads", help="folder of the translation series")
    parser.add_argument("--quick", action="store_true", help="smaller volumes")
    args = parser.parse_args()
    size = 64 if args.quick else 112
    texture_and_noise(size)
    translations(size, args.out)
    elastic(32 if args.quick else 48)


if __name__ == "__main__":
    main()
