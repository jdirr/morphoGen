"""The domain of strength of a porous metal by limit analysis, against Gurson's criterion.

A periodic cubic cell of voxels holds a spherical pore of a tenth of its volume, in a von
Mises matrix of yield stress 1. Along rays of axisymmetric macroscopic stress
``(1, a, a)`` (from uniaxial tension to a mean stress) the static and kinematic bounds of
:mod:`morphogen.homogenization.limit_analysis` bracket the limit of the voxel cell; Gurson's
criterion (``q1 = q2 = 1``, the hollow sphere), with the porosity of the voxels, is drawn
beside it, and with Tvergaard's ``q1 = 1.5`` (theory notes §49 and §338).

Run: ``python examples/limit_analysis_porous.py [--voxels 8] [--porosity 0.1]`` (about
ten minutes at 8 voxels across on one core).
"""

from __future__ import annotations

import argparse
import math

import numpy as np
from scipy.optimize import brentq

from morphogen.homogenization import limit_analysis as la


def sphere_image(n: int, porosity: float) -> np.ndarray:
    """A pore (phase 1) of about ``porosity`` of the cell, centred, on ``n`` voxels across."""
    radius = (3.0 * porosity / (4.0 * math.pi)) ** (1.0 / 3.0)
    x = (np.arange(n) + 0.5) / n - 0.5
    r = np.sqrt(x[:, None, None] ** 2 + x[None, :, None] ** 2 + x[None, None, :] ** 2)
    return (r < radius).astype(int)


def gurson(a: float, f: float, q1: float = 1.0, q2: float = 1.0) -> float:
    """The factor of the ray ``(1, a, a)`` on Gurson's criterion (Tvergaard's ``q1``, ``q2``):
    ``S_eq² + 2 q1 f cosh(3 q2 S_m / 2) - 1 - (q1 f)² = 0``."""
    eq, mean = abs(1.0 - a), (1.0 + 2.0 * a) / 3.0

    def residual(lam):
        return (lam * eq) ** 2 + 2 * q1 * f * math.cosh(1.5 * q2 * lam * mean) - 1 - (q1 * f) ** 2

    return brentq(residual, 0.0, 50.0)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--voxels", type=int, default=8)
    parser.add_argument("--porosity", type=float, default=0.1)
    args = parser.parse_args(argv)
    image = sphere_image(args.voxels, args.porosity)
    f = float(image.mean())
    analysis = la.LimitAnalysis(la.LimitCell.from_image(image), {0: 1.0, 1: None})
    print(f"a spherical pore on {args.voxels}^3 voxels, porosity {f:.4f}")
    print(f"{'ray':>9} {'T':>6} {'static':>8} {'kinematic':>10} {'Gurson':>8} {'q1 1.5':>8}")
    for a in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0):
        load = analysis.strength({"11": 1.0, "22": a, "33": a})
        eq, mean = abs(1.0 - a), (1.0 + 2.0 * a) / 3.0
        triaxiality = mean / eq if eq else math.inf
        print(f"(1,{a:.2f},{a:.2f}) {triaxiality:6.2f} {load.lower:8.4f} {load.upper:10.4f} "
              f"{gurson(a, f):8.4f} {gurson(a, f, q1=1.5):8.4f}")  # fmt: skip


if __name__ == "__main__":
    main()
