"""Struts on aperiodic tilings: windows of the quasi-periodic and substitution tilings against
the closed forms of the infinite tilings, and the frames of the periodic approximants.

1. Windows of Penrose rhombi, Ammann-Beenker tiles, pinwheel triangles, hats and spectres
   in the plane: their tiles and struts per unit area against those of the infinite
   tilings (``model.theory()``), averaged over realizations (their windows are placed
   uniformly in the tilings: the realizations are stationary).
2. The cubic approximants of the icosahedral tiling (golden rhombohedra), 1/1 and 2/1: the
   stiffness of their frames of beams, cubic, and how far it is from isotropy (Zener's
   ratio), and the rectangular Penrose approximants of orders 2 to 5 (C22 / C11, which
   tends to 1: fivefold symmetry is isotropic in the plane).
3. The images of a window of hats and of two periods of the approximant 1/1, written as VTK
   images in ``out/aperiodic_tilings``.

    python examples/aperiodic_tilings.py            # about a minute
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import morphogen as mg
from morphogen.models import AperiodicTiling

OUT = Path("out/aperiodic_tilings")


def windows(realizations: int = 6, size: float = 16.0) -> None:
    print("tiles and struts per unit area of windows, against the infinite tilings")
    for name in ("penrose", "ammann_beenker", "pinwheel", "hat", "spectre"):
        model = AperiodicTiling(tiling=name, edge=1.0, radius=0.05)
        theory = model.theory()
        tiles, lengths = [], []
        for seed in range(realizations):
            domain = mg.Domain(size=(size, size, 0.4), periodic=False)
            summary = model.generate(domain, seed=seed).metadata["summary"]
            tiles.append(summary["tiles"] / size**2)
            lengths.append(summary["strut_length_per_area"])
        print(f"  {name:15s} tiles {np.mean(tiles):.4f} ({theory['tile_density']:.4f})  "
              f"struts {np.mean(lengths):.4f} ({theory['strut_length_per_area']:.4f})")  # fmt: skip


def frames() -> None:
    print("frames of beams of the approximants (struts of radius 0.03 edge, E = 1)")
    for order in (1, 2):
        model = AperiodicTiling(tiling="icosahedral", edge=1.0, radius=0.03, approximant=order,
                                frame_stiffness=True)  # fmt: skip
        domain = mg.Domain(size=tuple(2 * model.period()), periodic=True)
        s = model.generate(domain, seed=1).metadata["summary"]
        zener = 2 * s["frame_C44"] / (s["frame_C11"] - s["frame_C12"])
        print(f"  icosahedral {order}/1: {s['tiles']} rhombohedra, C11 {s['frame_C11']:.3e}, "
              f"C12 {s['frame_C12']:.3e}, C44 {s['frame_C44']:.3e}, Zener {zener:.3f}")  # fmt: skip
    for order in (2, 3, 4, 5):
        model = AperiodicTiling(tiling="penrose", edge=1.0, radius=0.03, approximant=order,
                                frame_stiffness=True)  # fmt: skip
        period = model.period()
        domain = mg.Domain(size=(period[0], period[1], 0.2), periodic=True)
        s = model.generate(domain, seed=1).metadata["summary"]
        print(f"  Penrose order {order}: {s['tiles']} rhombi, "
              f"C22 / C11 = {s['frame_C22'] / s['frame_C11']:.3f}")  # fmt: skip


def images() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    hats = AperiodicTiling(tiling="hat", edge=0.5, radius=0.04)
    window = hats.generate(mg.Domain(size=(12.0, 12.0, 0.025), periodic=False), seed=1)
    mg.io.save_image(window.voxelize(shape=(480, 480, 1)), OUT / "hats.vti")
    cell = AperiodicTiling(tiling="icosahedral", edge=1.0, volume_fraction=0.1, approximant=1)
    micro = cell.generate(mg.Domain(size=tuple(2 * cell.period()), periodic=True), seed=1)
    mg.io.save_image(micro.voxelize(voxel_size=0.03), OUT / "icosahedral_1_1.vti")
    print(f"images written to {OUT}")


if __name__ == "__main__":
    windows()
    frames()
    images()
