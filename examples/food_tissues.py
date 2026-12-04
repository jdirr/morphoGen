"""Food microstructures: chocolate, the snap of a chocolate bar, the flesh of apple and pear,
the coconut shell.

1. Chocolate (Bikos et al. 2021): the volume fractions of the dark, milk and white recipes, and
   a micro-aerated milk chocolate whose particles take exactly their fractions.
2. The chocolate bar: its section broken in three-point bending along its middle groove by the
   phase-field cohesive zone model, for three depths and three angles of the grooves and with
   bubbles, against the net section at the strength and the groove taken as a crack.
3. Apple and pear (Verboven et al. 2008): the porosity of their cortex, the connectivity of the
   air and the diffusivity of oxygen through it by the FFT solver; the stiffness of a turgid
   tissue (closed form).
4. The coconut shell (Gludovatz et al. 2017): the fractions of its lumens and bundles, and its
   stiffness by the FFT solver against the moduli measured in tension.

    python examples/food_tissues.py            # about twenty minutes (the snaps)
"""

from __future__ import annotations

import numpy as np

import morphogen as mg
from morphogen._platform import full_speed
from morphogen.analysis.connectivity import connected_components
from morphogen.homogenization import Material, homogenize
from morphogen.models.chocolate import (
    CHOCOLATE,
    RECIPES,
    Chocolate,
    ChocolateBar,
    recipe_fractions,
)
from morphogen.models.coconut import CoconutEndocarp
from morphogen.models.fruit import FruitTissue, turgid_tissue_moduli

PHASES = ("fat", "sugar", "cocoa", "milk", "air")


def chocolate() -> None:
    print("1. Chocolate")
    for name, masses in RECIPES.items():
        f = recipe_fractions(masses)
        print(f"   {name:5s} " + ", ".join(f"{PHASES[k]} {v:.3f}" for k, v in f.items() if v))
    model = Chocolate(recipe="milk", air_fraction=0.1)  # micrometres
    micro = model.generate(mg.Domain.cube(150.0, periodic=True), seed=1)
    f = micro.phase_fractions()
    print("   micro-aerated milk chocolate: " + ", ".join(f"{PHASES[k]} {v:.3f}"
                                                        for k, v in f.items()))  # fmt: skip
    sizes = micro.particle_sizes()
    print(f"   {micro.summary()['n_particles']} particles, sugar crystals of "
          f"{sizes[1].mean():.1f} um on average")  # fmt: skip


def snap() -> None:
    print("2. The snap of a chocolate bar (three-point bending, span 60 mm, N per mm of width)")
    domain = mg.Domain(size=(84.0, 44.0, 12.0), periodic=False)  # millimetres
    cases = [(2.0, 90.0), (3.0, 90.0), (4.0, 90.0), (3.0, 60.0), (3.0, 120.0)]
    for depth, angle in cases:
        bar = ChocolateBar(pieces=(4, 2), piece_size=20.0, thickness=8.0, groove_depth=depth,
                           groove_angle=angle, groove_radius=0.25)  # fmt: skip
        res = bar.generate(domain).snap(pixel=0.25, steps=40)
        info, crack = res.info, res.crack_statistics()
        print(f"   groove {depth:.0f} mm, {angle:.0f} deg: {res.peak:.3f} (net section "
              f"{info['net_section_force']:.3f}, as a crack {info['crack_force']:.3f}); crack "
              f"{crack['deviation']:.2f} mm from the groove")  # fmt: skip
    aerated = ChocolateBar(pieces=(4, 2), piece_size=20.0, thickness=8.0, groove_depth=3.0,
                           groove_radius=0.25,
                           filling={"type": "hardcore_spheres", "radius": 0.5,
                                    "volume_fraction": 0.15})  # fmt: skip
    res = aerated.generate(domain, seed=1).snap({0: None, 1: CHOCOLATE, 2: None}, pixel=0.25,
                                                steps=40)  # fmt: skip
    crack = res.crack_statistics()
    print(f"   with 15 % of bubbles of 1 mm: {res.peak:.3f}, tortuosity "
          f"{crack['tortuosity']:.2f}")  # fmt: skip


def fruits() -> None:
    print("3. Apple and pear cortex")
    apple = FruitTissue(cell_size={"type": "lognormal", "mean": 150.0, "std": 40.0},
                        wall_thickness=2.0, porosity=0.23, cavity_share=0.5,
                        elongation=1.6)  # fmt: skip
    pear = FruitTissue(cell_size={"type": "lognormal", "mean": 70.0, "std": 15.0},
                       wall_thickness=1.5, porosity=0.051, sclereid_fraction=0.08,
                       cluster_size=150.0, sclereid_size=25.0, sclereid_wall=8.0)  # fmt: skip
    # oxygen: 2.0e-5 m2/s in air, 2.0e-9 m2/s in water (the walls and the cells)
    air, water = 2.0e-5, 2.0e-9
    # voxels of 10 um for apple, of 2 um for the thin channels of pear
    for name, model, size, shape in (("apple", apple, 800.0, 80), ("pear", pear, 300.0, 150)):
        micro = model.generate(mg.Domain.cube(size, periodic=True), seed=1)
        image = micro.voxelize(shape=shape)
        comp = connected_components(image, phase=0)
        largest = comp.sizes.max() / comp.sizes.sum() if comp.n_components else 0.0
        materials = {k: Material(diffusivity=air if k == 0 else water) for k in range(5)}
        res = homogenize(image, materials, properties=["diffusivity_tensor"], tol=1e-6)
        d = np.diag(np.asarray(res["diffusivity_tensor.periodic"]["tensor"]))
        phi = float(np.mean(image.data == 0))
        print(f"   {name}: porosity {micro.porosity():.3f}, {largest:.2f} of the air in its "
              f"largest cluster; D/D_air = {d[0] / air:.4f} {d[1] / air:.4f} {d[2] / air:.4f} "
              f"(phi / 3 = {phi / 3:.4f})")  # fmt: skip
    m = turgid_tissue_moduli(300.0, 0.3, 0.02, turgor=0.3, liquid_fraction=0.75)
    print(f"   turgid tissue (walls 300 MPa at 2 %, turgor 0.3 MPa): E = {m['young']:.2f} MPa "
          f"({m['shear_walls']:.3f} + {m['shear_turgor']:.3f} MPa in shear)")  # fmt: skip


def coconut() -> None:
    print("4. The coconut shell (young: 0.56 GPa along the meridians, 0.71 GPa across)")
    cells = CoconutEndocarp(cell_size={"type": "lognormal", "mean": 22.0, "std": 5.0},
                            elongation=2.2, wall_thickness=14.0, pit_diameter=1.0)  # fmt: skip
    micro = cells.generate(mg.Domain.cube(120.0, periodic=True), seed=1)
    image = micro.voxelize(shape=60)
    materials = {0: Material(void=True), 1: Material(young=1.0, poisson=0.3)}
    st = homogenize(image, materials, properties=["stiffness"], tol=1e-5)["stiffness.periodic"]
    print(f"   lumens {np.mean(image.data == 0):.3f}; E / E_wall = {st['E1']:.3f} across, "
          f"{st['E3']:.3f} along the meridians; the walls of {0.56 / st['E3']:.2f} to "
          f"{0.71 / st['E1']:.2f} GPa give the moduli measured")  # fmt: skip


if __name__ == "__main__":
    full_speed()
    chocolate()
    fruits()
    coconut()
    snap()
