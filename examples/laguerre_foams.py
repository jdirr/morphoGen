"""Dense packings of spheres by the force-biased algorithm and the Laguerre models of the
cells of foams, checked against Bezrukov, Bargieł & Stoyan (2002) and Redenbach (2009).

1. The packings of the force-biased algorithm from a nominal fraction of 1 (theory notes
   §239): their volume fractions against Fig. 3 of Bezrukov et al. (curves 1 to 4: the
   contraction rate τ and the scale ρ of the forces), for equal spheres and lognormal
   diameters, and the mean numbers of contacts (gaps below 1 % of the mean diameter).
2. The Laguerre tessellations of such packings of 10 000 spheres in a periodic box, their
   volumes lognormal or gamma, at 30 and 60 % and coefficients of variation 0.2 and 2.0
   (§240): the statistics of their cells (``Tessellation.cell_statistics``) against
   Tables 1–2 and the polynomials of Tables 6–7 of Redenbach.
3. Redenbach's fits of his models to an aluminium and a polymer foam (Sec. 5), from the
   polynomials of the paper (:func:`morphogen.validation.redenbach.fit_foam`).

Run with ``python examples/laguerre_foams.py`` (some twenty minutes on one core; ``--quick``:
1000 spheres and cells, a minute or two). Writes ``laguerre_foams.json``.
"""

from __future__ import annotations

import json
import math
import sys
import time

import numpy as np

import morphogen as mg
from morphogen.distributions import Gamma, LogNormal, RadiusOfVolume
from morphogen.models.hardcore import contact_numbers, force_biased_packing
from morphogen.validation import redenbach as rd

QUICK = "--quick" in sys.argv
SPHERES = 1000 if QUICK else 2000
CELLS = 1000 if QUICK else 10_000

#: Fig. 3 of Bezrukov et al. (2002): the volume fraction of curves 1 to 4 (τ, ρ) at the
#: geometric standard deviations 1.0 and 1.4 of the diameters (read from the figure,
#: ±0.003)
FIGURE_3 = {
    (102_000, 0.6): {1.0: 0.649, 1.4: 0.674},
    (6400, 0.3): {1.0: 0.636, 1.4: 0.660},
    (3200, 0.6): {1.0: 0.636, 1.4: 0.660},
    (3200, 0.3): {1.0: 0.631, 1.4: 0.651},
}


def packings() -> list[dict]:
    """The volume fractions of the force-biased packings of Fig. 3, and their contacts."""
    rows = []
    for sigma_g in (1.0, 1.4):
        rng = np.random.default_rng(5)
        diameters = 0.3 * np.exp(math.log(sigma_g) * rng.standard_normal(SPHERES))
        radii = 0.5 * diameters
        side = (4.0 / 3.0 * math.pi * np.sum(radii**3) / 0.5) ** (1.0 / 3.0)
        for (tau, rho), paper in FIGURE_3.items():
            if QUICK and tau > 10_000:
                continue
            start = time.time()
            pk = force_biased_packing(radii, np.full(3, side), np.random.default_rng(7),
                                      nominal=1.0, scaling=rho, contraction=tau)  # fmt: skip
            contacts = contact_numbers(pk.positions, pk.radii, np.full(3, side),
                                       0.02 * float(pk.radii.mean()))  # fmt: skip
            rows.append({
                "sigma_g": sigma_g, "tau": tau, "rho": rho, "fraction": pk.fraction,
                "paper": paper[sigma_g], "steps": pk.steps,
                "contacts": float(contacts.mean()), "seconds": time.time() - start,
            })  # fmt: skip
            print(f"  σ_g {sigma_g}  τ {tau:>6}  ρ {rho}: {pk.fraction:.4f} "
                  f"(paper {paper[sigma_g]:.3f}), {pk.steps} steps, "
                  f"{contacts.mean():.2f} contacts", flush=True)  # fmt: skip
    return rows


def tessellations() -> list[dict]:
    """Laguerre cells of force-biased packings against Tables 1-2 and the polynomials."""
    rows = []
    cube = mg.Domain.cube(1.0, periodic=True)
    for law in rd.LAWS:
        for fraction in (0.3, 0.6):
            for c in (0.2, 2.0):
                volume = LogNormal(1.0, c) if law == "lognormal" else Gamma(1.0, c)
                model = mg.models.Laguerre(
                    n_cells=CELLS,
                    germs="packing",
                    packing_method="force_biased",
                    packing_fraction=fraction,
                    radius=RadiusOfVolume(volume),
                )
                start = time.time()
                stats = model.generate(cube, seed=1).cell_statistics()
                ours = rd.compare(stats, law, fraction, c)
                faces, edges = rd.FACES[(law, fraction, c)], rd.FACE_EDGES[(law, fraction, c)]
                e = stats["face_edges"]
                row = {"law": law, "fraction": fraction, "c": c, "cells": CELLS,
                       "faces": [ours["mean_faces"][0], ours["std_faces"][0]],
                       "faces_paper": list(faces[:2]),
                       "face_edges": [float(e.mean()), float(e.std())],
                       "face_edges_paper": list(edges[:2]),
                       "polynomials": {k: list(v) for k, v in ours.items()},
                       "seconds": time.time() - start}  # fmt: skip
                rows.append(row)
                print(f"  {law:9s} {fraction:.0%} c {c}: F_C {ours['mean_faces'][0]:.3f} ± "
                      f"{ours['std_faces'][0]:.3f} (Table 1: {faces[0]} ± {faces[1]}), "
                      f"E_F {e.mean():.3f} ± {e.std():.3f} ({edges[0]} ± {edges[1]}), "
                      f"CV_v {ours['cv_volume'][0]:.3f} ({ours['cv_volume'][1]:.3f}), "
                      f"s {ours['mean_area'][0]:.3f} ({ours['mean_area'][1]:.3f}), "
                      f"d {ours['mean_width'][0]:.3f} ({ours['mean_width'][1]:.3f})",
                      flush=True)  # fmt: skip
    return rows


def fits() -> list[dict]:
    """Redenbach's fits of the two foams, from the polynomials of the paper."""
    rows = []
    for (foam, law, which), (fraction, c) in rd.FITS.items():
        f, cf, d, _ = rd.fit_foam(rd.FOAMS[foam], law, means_only=which == "means")
        rows.append({"foam": foam, "law": law, "moments": which, "fraction": f, "c": cf,
                     "distance": d, "paper": [fraction, c]})  # fmt: skip
        print(f"  {foam:9s} {law:9s} {which:5s}: V_V {f:.0%}, c {cf:.3f} (paper {fraction:.0%}, "
              f"{c}), d_e {d:.3f}")  # fmt: skip
    return rows


def main() -> None:
    print("1. Force-biased packings against Bezrukov et al. (2002), Fig. 3:")
    first = packings()
    print("2. Laguerre cells of force-biased packings against Redenbach (2009):")
    second = tessellations()
    print("3. Redenbach's fits of the foams from the polynomials:")
    third = fits()
    with open("laguerre_foams.json", "w", encoding="utf-8") as fh:
        json.dump({"packings": first, "tessellations": second, "fits": third}, fh, indent=1)


if __name__ == "__main__":
    main()
