"""Virtual X-ray tomography of a microstructure with morphogen.imaging.tomography and
TomoJAX (docs/imaging.md, theory notes §301).

1. A packing of hard spheres, its phases given the attenuations of a light matrix and stiff
   inclusions, scanned in parallel beam, in laminography (axis tilted by 30 degrees) and in
   a cone beam (12 degrees) with the same views and photons, reconstructed by filtered
   backprojection (FDK in the cone beam): the error of each against the truth, and the
   slices across and along the axis, where laminography blurs and the cone beam leaves
   its artefacts far from the central plane.
2. The same packing seen through fewer and fewer views: filtered backprojection against
   FISTA with total variation, on the same data.

Needs TomoJAX (pip install "morphogen[tomo]"), on Linux or macOS (on Windows, in WSL).

    python examples/virtual_tomography.py --out tomography.png   # about a minute on a GPU
    python examples/virtual_tomography.py --quick                # smaller, no figure
"""

from __future__ import annotations

import argparse
import importlib.util
import time

import morphogen as mg
from morphogen.imaging import tomography

MU = {0: 0.02, 1: 0.12}  # per unit length: a light matrix, denser spheres


def packing(size: float):
    model = mg.models.HardcoreSpheres(radius=2.0, volume_fraction=0.3)
    return model.generate(mg.Domain.cube(size, periodic=False), seed=3)


def geometries(micro, n: int, views: int) -> dict:
    out = {}
    for geometry in tomography.GEOMETRIES:
        tom = tomography.Tomograph(attenuation=MU, geometry=geometry, views=views, photons=2e4,
                                   cone_angle=12.0)  # fmt: skip
        t = time.time()
        out[geometry] = tomography.scan(micro, tom, shape=n, seed=1)
        print(f"{geometry:>13}: {views} views, relative error {out[geometry].error():.3f} "
              f"({time.time() - t:.1f} s)")  # fmt: skip
    return out


def few_views(micro, n: int) -> None:
    for views in (180, 60, 20):
        tom = tomography.Tomograph(attenuation=MU, views=views, photons=2e4)
        run = tomography.scan(micro, tom, shape=n, seed=2)
        fista = run.reconstruct("fista", iterations=100)
        print(f"{views:>4} views: FBP {run.error():.3f}, FISTA-TV {fista.error():.3f}")


def figure(scans: dict, path: str) -> None:
    import matplotlib.pyplot as plt

    first = next(iter(scans.values()))
    truth = first.truth.data
    k = truth.shape[2] // 4  # a plane a quarter of the way up, far from the central one
    j = truth.shape[1] // 2
    columns = [("truth", truth)] + [(g, s.reconstruction.data) for g, s in scans.items()]
    lo, hi = MU[0] - 0.03, MU[1] + 0.03
    fig, axes = plt.subplots(2, len(columns), figsize=(2.6 * len(columns), 5.4))
    for c, (name, vol) in enumerate(columns):
        axes[0, c].imshow(vol[:, :, k].T, origin="lower", cmap="gray", vmin=lo, vmax=hi)
        axes[1, c].imshow(vol[:, j, :].T, origin="lower", cmap="gray", vmin=lo, vmax=hi)
        axes[0, c].set_title(name if c == 0 else f"{name}\nerror {scans[name].error():.3f}")
        for ax in axes[:, c]:
            ax.set_xticks([])
            ax.set_yticks([])
    axes[0, 0].set_ylabel(f"xy, z = {k}")
    axes[1, 0].set_ylabel("xz, along the axis")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"figure: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="virtual_tomography.png", help="the figure")
    parser.add_argument("--quick", action="store_true", help="smaller volumes, no figure")
    args = parser.parse_args()
    n, size = (32, 16.0) if args.quick else (96, 32.0)
    micro = packing(size)
    scans = geometries(micro, n, views=120 if args.quick else 360)
    few_views(micro, n)
    if not args.quick and importlib.util.find_spec("matplotlib"):
        figure(scans, args.out)


if __name__ == "__main__":
    main()
