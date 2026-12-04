"""Food microstructures of particles: the espresso puck and the endosperm of wheat.

1. The espresso puck (Cameron et al. 2020; Mo et al. 2023): ground coffee of the modes of
   espresso grinds, tamped to the solid fraction of Kawakita's law, its fines graded towards
   the outlet and its grains swollen by water; its fractions against the closed forms.
2. The percolation of water through a smaller bed: connected pores, the permeability of the
   lattice Boltzmann method against Kozeny and Carman, the localization of the flow, Darcy's
   flow rate under 9 bar through a bed of 8.4 mm, against the measured permeabilities of
   coffee beds (1e-14 to 1e-13 m^2, Corrochano et al. 2015).
3. The extraction of the solubles of the fines and of the coarse grains of that bed by the
   water that flows through it, with the constants fitted by Cameron et al. (2020).
4. The starchy endosperm of wheat: vitreous and mealy, its fractions against the closed forms
   (92 % of the granules B-type by number), its stiffness by FFT (moduli of the phases that are
   assumptions) falling with its porosity, a proxy of the hardness of the grain.

    python examples/food_particles.py            # about ten minutes
"""

from __future__ import annotations

import math
import time

import numpy as np

import morphogen as mg
from morphogen._platform import full_speed
from morphogen.homogenization import Material, homogenize
from morphogen.homogenization.packed_beds import bed_flow, darcy_permeability, extraction


def espresso_puck() -> None:
    print("1. The espresso puck (micrometres)")
    puck = mg.models.CoffeeBed(migration=2.0, swelling=0.08)
    started = time.perf_counter()
    bed = puck.generate(mg.Domain.cube(2200.0, periodic=True), seed=1)
    out, th = bed.summary(), puck.theory()
    print(f"   {out['n_coarse']} coarse grains, {out['n_fines']} fines "
          f"({time.perf_counter() - started:.0f} s)")  # fmt: skip
    print(f"   dry solid fraction {out['dry_fraction']:.3f} "
          f"(Kawakita: {th['solid_fraction']:.3f})")  # fmt: skip
    print(f"   fines in the lower half {out['fines_lower_half']:.3f} (closed form "
          f"{th['fines_lower_half']:.3f}, {out['fines_off_profile']} off profile)")  # fmt: skip
    print("   fines along z, from the outlet:", np.round(bed.fines_profile(6), 2))
    print(f"   porosity of the swollen bed {bed.porosity(voxel_size=8.0):.3f}, "
          f"bound {1 - th['swollen_fraction']:.3f}")  # fmt: skip


def percolation():
    print("2. The percolation of water through a smaller bed (spheres, fines of 70 um)")
    small = mg.models.CoffeeBed(
        coarse_diameter={"type": "normal", "mean": 300.0, "std": 60.0, "low": 150.0, "high": 420.0},
        fines_diameter={"type": "normal", "mean": 70.0, "std": 15.0, "low": 40.0, "high": 100.0},
        grain_shape="sphere",
        migration=2.0,
    )
    bed = small.generate(mg.Domain.cube(1000.0, periodic=True), seed=1)
    image = bed.voxelize(voxel_size=10.0)
    started = time.perf_counter()
    flow = bed_flow(image, pores=0, axis=2)
    print(f"   porosity {flow['porosity']:.3f}, connected pores "
          f"{flow['connected_pores']:.3f}, tortuosity {flow['tortuosity']:.2f} "
          f"({time.perf_counter() - started:.0f} s)")  # fmt: skip
    print(f"   permeability {flow['permeability_m2']:.3g} m^2, Kozeny-Carman "
          f"{flow['kozeny_carman'] * 1e-12:.3g} m^2 (ratio "
          f"{flow['permeability_over_kozeny_carman']:.2f}); measured beds 1e-14 to "
          "1e-13 m^2")  # fmt: skip
    print(f"   channelling index {flow['channelling_index']:.3f} (plug flow 0.1), half the flux "
          f"in {flow['half_flux_volume']:.3f} of the pores, Gini {flow['gini']:.3f}, "
          f"participation {flow['participation']:.3f}")  # fmt: skip
    print(f"   Darcy under 9 bar through 8.4 mm: {flow['flow_rate_ml_s']:.3g} mL/s, 40 mL in "
          f"{flow['time']:.3g} s")  # fmt: skip
    shot = darcy_permeability(40e-6 / 30.0)
    print(f"   an espresso of 40 mL in 30 s asks for k = {shot:.2g} m^2")
    return bed


def brew(bed) -> None:
    print("3. The extraction of that bed (Cameron et al. 2020)")
    d = bed.equivalent_diameters()
    fines = bed.fines
    radii = [0.5e-6 * float(np.mean(d[fines])), 0.5e-6 * float(np.mean(d[~fines]))]
    fractions = [float(bed.grain_volumes[fines].sum()), float(bed.grain_volumes[~fines].sum())]
    fractions = [f / bed.domain.volume for f in fractions]
    run = extraction(radii, fractions, darcy_velocity=40e-6 / 30.0 / (math.pi * 0.029**2),
                     time=30.0)  # fmt: skip
    for t in (5.0, 10.0, 20.0, 30.0):
        k = int(np.argmin(np.abs(run.times - t)))
        print(f"   t = {t:4.0f} s: outlet {run.outlet[k]:6.1f} kg/m^3, "
              f"extraction yield {100 * run.yield_[k]:5.1f} %")  # fmt: skip
    print(f"   solubles left: fines {run.left[0, -1]:.0f}, coarse {run.left[1, -1]:.0f} kg/m^3 "
          f"(mass balance {run.balance:.1e})")  # fmt: skip


def endosperm() -> None:
    print("4. The endosperm of wheat (micrometres, cells of 50 um)")
    th = mg.models.WheatEndosperm().theory()
    print(f"   B-type granules by number {th['b_number_share']:.3f} (more than 0.9, "
          "McNelly et al. 2024)")  # fmt: skip
    materials = {  # GPa: assumptions
        0: Material(void=True),
        1: Material(young=7.0, poisson=0.3),
        2: Material(young=3.0, poisson=0.35),
        3: Material(young=3.0, poisson=0.35),
    }
    for porosity in (0.0, 0.05, 0.1):
        model = mg.models.WheatEndosperm(cell_size=50.0, porosity=porosity)
        started = time.perf_counter()
        s = model.generate(mg.Domain.cube(120.0, periodic=True), seed=1)
        f = s.phase_fractions(100_000)
        image = s.voxelize(voxel_size=1.0)
        res = homogenize(image, materials, properties=["bulk_modulus", "shear_modulus"])
        k, mu = res["bulk_modulus.periodic"].value, res["shear_modulus.periodic"].value
        young = 9 * k * mu / (3 * k + mu)
        print(f"   porosity {porosity:.2f}: starch {f['starch']:.3f}, protein {f['protein']:.3f}, "
              f"walls {f['walls']:.3f}, pores {f['pores']:.3f}; E = {young:.2f} GPa "
              f"({time.perf_counter() - started:.0f} s)")  # fmt: skip
    print("   a hard wheat endosperm in compression: 4.9 GPa (Delwiche et al. 2012)")


if __name__ == "__main__":
    full_speed()
    espresso_puck()
    bed = percolation()
    brew(bed)
    endosperm()
