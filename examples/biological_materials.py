"""Biological materials: each model against the closed forms and the measurements of the
articles it follows.

1. Bone tissue grown into the pores of a scaffold (Rumpler et al. 2008; Bidan et al. 2012,
   2013): convex pores of any shape fill at the rate 2 pi lambda, a cross faster at first.
2. The prismatic layer of the shell of Pinna nobilis (Bayerlein et al. 2014): the mean
   area of the prisms grows linearly with the height, as in normal grain growth.
3. Wood cells (Fratzl and Weinkamer 2007; Eder et al. 2013): the axial modulus falls
   with the microfibril angle of the S2 layer; the FFT solver against the laminate theory
   of the walls.
4. Tesserae (Jayasankar et al. 2017): the joint fraction of hexagonal tiles and the rule
   of mixtures, against the FFT solver, which sees the shear of the oblique joints.
5. A suture of the turtle shell (Krauss et al. 2009): the deflection at which its teeth
   lock, and its stiffness across the seam between the two closed forms of thin seams.
6. Small-angle scattering (Fratzl 1994): the T parameter of randomly coloured cells does
   not depend on their volume fraction.
7. Trabecular bone remodelled at its surface (Hartmann et al. 2011): prisms along the load
   reach the same volume fraction from any start, that of the closed form with the surfaces
   measured; bone renewed at random has exponential ages.
8. Staggered tablets (Abid et al. 2018): the modulus of the shear-lag network of 60 x 60
   tablets falls with the disorder of their positions, from 4 kappa (1 - kappa) for the
   regular arrangements and 2/3 for sheet nacre.
9. Crossed lamellae (Li et al. 2017): the 0/90/0 macrolayers of the conch, laths of
   aragonite; the FFT solver meets the laminate of laminates as the lamellae thin.
10. Tubules (Wang et al. 2016; Zlotnikov et al. 2017): the short filaments of wet horn
    (1.9 GPa in the article); dentin along its tubules by the rule of mixtures, across
    them by the nested composite cylinders, against the FFT solver.
11. Quills, keels and gradients: the local buckling of the cortex of the African porcupine
    quill and the gain of its foam (Wang et al. 2016; Karam and Gibson), the anisotropy of
    the wet keel cells of the ice plant and the cyclic hexagon of the T tile (Harrington et
    al. 2011; Guiducci et al. 2015), the flexural rigidity of the palm stem graded as the
    square of its radius (Liu et al. 2017).

    python examples/biological_materials.py            # about two minutes
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

import morphogen as mg
from morphogen.analysis import scattering
from morphogen.homogenization import Material, homogenize
from morphogen.models import (
    BoneRemodelling,
    CrossedLamellar,
    StaggeredComposite,
    TissueGrowth,
    Tubules,
)
from morphogen.models.tesserae import rule_of_mixtures
from morphogen.models.tubules import short_fibre_modulus
from morphogen.models.wood import cell_wall_materials

#: Aragonite (GPa, Liu et al. 2005): its axes a, b, c
ARAGONITE = [
    [171.1, 60.3, 27.8, 0, 0, 0], [60.3, 110.1, 41.9, 0, 0, 0], [27.8, 41.9, 98.4, 0, 0, 0],
    [0, 0, 0, 39.3, 0, 0], [0, 0, 0, 0, 24.2, 0], [0, 0, 0, 0, 0, 40.2],
]  # fmt: skip


def tissue() -> None:
    rate = 0.003  # lambda, mm^2/day
    print(f"tissue in channels, lambda = {rate} mm^2/day: area rate over 2 pi lambda")
    for pore in ("square", "triangle", "hexagon", "cross"):
        model = TissueGrowth(pore=pore, pore_size=1.0, spacing=1.6, rate=rate, time=10.0,
                             cell_size=1 / 48)  # fmt: skip
        micro = model.generate(mg.Domain(size=(1.6, 1.6, 1 / 48), unit="mm"))
        kinetics = micro.attributes["kinetics"]
        t, area = np.asarray(kinetics["time"]), np.asarray(kinetics["pore_tissue"])
        early = np.polyfit(t[t <= 2.0], area[t <= 2.0], 1)[0] / (2 * math.pi * rate)
        late = np.polyfit(t[t >= 6.0], area[t >= 6.0], 1)[0] / (2 * math.pi * rate)
        print(f"  {pore:8s} days 0-2: {early:.3f}   days 6-10: {late:.3f}")
    circle = TissueGrowth(pore="circle", pore_size=1.0, spacing=1.6, rate=rate, time=1.0)
    print(f"  a circle of 1 mm closes in {circle.theory()['closure_time']:.1f} days "
          "(R0^2 / 2 lambda)")  # fmt: skip


def prisms() -> None:
    layer = mg.models.PrismaticLayer(radius=1.0, coarsening=0.5, wall_thickness=0.1)
    domain = mg.Domain(size=(16.0, 16.0, 8.0), periodic=True)
    micro = layer.generate(domain, seed=1)
    stats = micro.statistics
    z, area = np.asarray(stats["height"]), np.asarray(stats["mean_area"])
    slope = np.polyfit(z, area, 1)[0]
    print(f"prismatic layer: {len(micro.orientations)} prisms, mean area {area[0]:.2f} at "
          f"the base, {area[-1]:.2f} at the top; growth {slope:.3f} per unit height "
          f"(asked {layer.coarsening})")  # fmt: skip


def wood() -> None:
    model = mg.models.WoodCells(cell_size=[15.0, 30.0], file_shift=0.5, middle_lamella=0.5,
                                s1_thickness=0.25, s2_thickness=2.75, s3_thickness=0.25,
                                mfa=10.0)  # fmt: skip
    materials = cell_wall_materials()
    print("wood cells: axial modulus (GPa) against the microfibril angle of the S2")
    for mfa in (5, 20, 35, 50):
        modulus = dataclasses.replace(model, mfa=mfa).axial_modulus(materials)
        print(f"  {mfa:2d} degrees: {modulus:.1f}")
    micro = model.generate(mg.Domain(size=(30.0, 60.0, 0.5)), seed=1)
    image = micro.voxelize(voxel_size=0.25)
    labels = micro.labels(grid=image.grid())
    res = homogenize(image, materials, properties=["stiffness"], grains=labels,
                     orientations=micro.orientations)  # fmt: skip
    print(f"  at 10 degrees, FFT {res['stiffness.periodic']['E3']:.2f} GPa against the "
          f"laminate theory {micro.axial_modulus(materials):.2f} GPa")  # fmt: skip


def tesserae() -> None:
    model = mg.models.Tesserae(tiling="hexagonal", tile_size=400.0, joint_width=20.0)
    theory = model.theory()
    rule = rule_of_mixtures("hexagonal", theory["tile_side"], 10.0, 35.0, 1.5, 0.05)
    micro = model.generate(mg.Domain(size=(744.4831, 859.6559, 5.0)), seed=1)
    img, labels = micro.voxelize(voxel_size=5.0), micro.labels(voxel_size=5.0)
    joints = Material.hexagonal(0.05, 0.0, 0.0, 1.5, 0.025)  # fibres across the joints
    res = homogenize(img, {0: joints, 1: Material(young=35.0, poisson=0.3)},
                     properties=["stiffness"], grains=labels,
                     orientations=micro.orientations)  # fmt: skip
    print(f"tesserae: joints {theory['joint_fraction']:.3f} of the area; in-plane modulus "
          f"{res['stiffness.periodic']['E1']:.1f} GPa by FFT against {rule:.1f} GPa by the "
          "rule of mixtures")  # fmt: skip


def suture() -> None:
    model = mg.models.Suture(wavelength=230.0, amplitude=700.0, seam_thickness=17.25,
                             spacing=2000.0)  # fmt: skip
    micro = model.generate(mg.Domain(size=(460.0, 2000.0, 4.0)), seed=1)
    bone, seam = Material(young=20.0, poisson=0.3), Material(young=0.5, poisson=0.3)
    forms = micro.interface_compliance(bone, seam)
    res = homogenize(micro.voxelize(voxel_size=4.0), {0: bone, 1: seam},
                     properties=["stiffness"])  # fmt: skip
    print(
        f"suture: the teeth lock at {model.locking_deflection(span=10_000.0):.1f} um over "
        f"10 mm; across the seam {res['stiffness.periodic']['E2']:.2f} GPa by FFT, between "
        f"{1 / forms['uniform_stress'][1, 1]:.2f} and {1 / forms['uniform_jump'][1, 1]:.2f}"
    )


def saxs() -> None:
    print("coloured Voronoi cells: T against 2 / S_cells")
    for phi in (0.3, 0.5):
        model = mg.models.Voronoi(intensity=0.5, phase_fractions=(1.0 - phi, phi))
        domain = mg.Domain.cube(12.0, periodic=True)
        walls = model.theory(domain)["boundary_surface_density"]
        s = scattering(model.generate(domain, seed=1).voxelize(shape=120))
        print(f"  phi {s.volume_fraction:.2f}: T {s.T:.3f} against {2 / walls:.3f}")


def remodelling() -> None:
    print("bone remodelling, prisms along the load: the steady BV/TV against A_ss = "
          "(beta / p_res) (S_dep / S_res) K")  # fmt: skip
    starts = {"thin column": {"initial": "column", "column_diameter": 12.0},
              "thick column": {"initial": "column", "column_diameter": 40.0},
              "dense block": {}}  # fmt: skip
    for name, options in starts.items():
        model = BoneRemodelling(dimension=2, axis=2, stress=-3.0, resorption=0.1, slope=1e-4,
                                steps=400, mineralization=False, **options)  # fmt: skip
        history = model.generate(mg.Domain(size=(48.0, 48.0, 1.0)), seed=2).attributes["history"]
        phi = np.mean(history["bone_fraction"][200:])
        ratio = np.mean(history["interfaces"][200:]) / np.mean(history["resorption_sites"][200:])
        x = ratio * model.theory()["strain_constant"] / model.equilibrium_stimulus()
        closed = (x - model.marrow) / (1.0 - model.marrow)
        start = history["bone_fraction"][0]
        print(f"  {name:12s} from {start:.2f}: {phi:.3f} against {closed:.3f}")
    control = BoneRemodelling(rule="random", resorption=0.02, steps=800, dimension=2)
    micro = control.generate(mg.Domain(size=(128.0, 128.0, 1.0)), seed=1)
    ages = micro.age[micro.phases == 1] / control.turnover
    older = " ".join(f"{np.mean(ages > k):.3f}" for k in (1, 2, 3))
    print(f"  bone renewed at random: mean age {ages.mean():.3f} turnovers, older than 1, 2 and 3 "
          f"turnovers {older} (exp(-k): 0.368 0.135 0.050)")  # fmt: skip


def staggered() -> None:
    print("staggered tablets of aspect ratio 10, 60 x 60 in a box: E / E0 of the shear-lag "
          "network at a disorder of 0, 0.05 and 0.125 (20 realizations)")  # fmt: skip
    article = {"running_bond": "1.00 0.99 0.88", "columnar": "0.75 0.74 0.68",
               "sheet": "0.67 0.67 0.66"}  # fmt: skip
    for arrangement, overlap in (("running_bond", None), ("columnar", 0.25), ("sheet", None)):
        regular = StaggeredComposite(arrangement=arrangement, overlap=overlap,
                                     tablet_length=10.0, tablet_thickness=1.0,
                                     interface_thickness=0.1, end_gap=0.0)  # fmt: skip
        domain = mg.Domain(size=(60 * regular.pitch, 60 * regular.row_period, 1.0))
        ratios = []
        for disorder in (0.0, 0.05, 0.125):
            model = dataclasses.replace(regular, disorder=disorder)
            ratios.append(np.mean([model.generate(domain, seed=s).shear_lag().ratio
                                   for s in range(20)]))  # fmt: skip
        values = " ".join(f"{r:.3f}" for r in ratios)
        closed = regular.theory()["modulus_ratio"]
        print(f"  {arrangement:12s} {values} (closed form {closed:.3f}; Abid et al., "
              f"Fig. 13a: {article[arrangement]})")  # fmt: skip


def crossed() -> None:
    print(
        "crossed lamellae 0/90/0, laths of aragonite (c along them): E1 by FFT against "
        "the laminate of laminates, lamellae as thick as the macrolayers, half, a quarter"
    )
    aragonite = Material.anisotropic(ARAGONITE)
    for ratio in (1.0, 0.5, 0.25):
        mean = 0.5 * ratio  # macrolayers 0.5 thick
        model = CrossedLamellar(lamella_thickness={"type": "lognormal", "mean": mean,
                                                   "std": 0.3 * mean})  # fmt: skip
        micro = model.generate(mg.Domain(size=(2.0, 2.0, 1.5)), seed=1)
        image = micro.voxelize(voxel_size=1.5 / 48)
        res = homogenize(image, {1: aragonite, 2: aragonite}, properties=["stiffness"],
                         grains=micro.labels(grid=image.grid()),
                         orientations=micro.orientations)  # fmt: skip
        fft = res["stiffness.periodic"]["E1"]
        laminate = 1.0 / np.linalg.inv(micro.laminate_stiffness(aragonite)["shell"])[0, 0]
        print(f"  t / h = {ratio:.2f}: FFT {fft:.2f} GPa, laminate of laminates "
              f"{laminate:.2f} GPa")  # fmt: skip


def tubules() -> None:
    wet = short_fibre_modulus(6.1, 0.3, 0.5, 0.53, 3.65, 20.0)
    print(f"short filaments of wet horn (Kitchener and Vincent): {wet:.3f} GPa (1.9 in the "
          "article, 1.8 measured)")  # fmt: skip
    materials = {0: Material(young=20.0, poisson=0.3), 1: Material(young=45.0, poisson=0.3),
                 2: Material(void=True)}  # fmt: skip
    print("dentin, tubules 2.5 um across with 1 um lumens: FFT against the closed forms (GPa)")
    for fraction in (0.1, 0.2, 0.3):
        model = Tubules(tubule_size=2.5, tubule_fraction=fraction, lumen_ratio=0.4, sectors=1)
        micro = model.generate(mg.Domain(size=(25.0, 25.0, 0.5)), seed=1)
        image = micro.voxelize(voxel_size=0.1)
        res = homogenize(image, materials, properties=["stiffness"])["stiffness.periodic"]
        across = 1.0 / np.linalg.inv(micro.cylinder_stiffness(materials))[0, 0]
        print(f"  {fraction:.1f}: along {res['E3']:.2f} (mixture "
              f"{micro.axial_modulus(materials):.2f}), across {res['E1']:.2f} (cylinders "
              f"{across:.2f})")  # fmt: skip


def quills_keels_gradients() -> None:
    from morphogen.models.foam_core import foam_filled_buckling, local_buckling_stress
    from morphogen.models.graded import flexural_rigidity_ratio, power_law_rigidity_ratio
    from morphogen.models.swelling import KEEL_CELLS, cell_for_anisotropy, cyclic_polygon

    anisotropy = {"dry": 5500.0, "wet": 30.0}  # Harrington et al. 2011, Eq. 1

    # a / t = 18.76: the ratio for which Eq. 9 of Wang et al. gives their 83.9 MPa
    empty = local_buckling_stress(2600.0, 18.76)  # MPa: E = 2.6 GPa
    filled = foam_filled_buckling(2600.0, 18.76, 27.4)["stress"]  # its foam of 27.4 MPa
    print(f"African quill: its foam raises the local buckling of its cortex from {empty:.1f} "
          f"to {filled:.1f} MPa, {filled / empty:.2f} times (1.40 measured, whole quill over "
          "cortex)")  # fmt: skip
    for state in ("dry", "wet"):  # the article does not give the geometry of its Eq. 1
        cell = KEEL_CELLS[state]
        r, angle = cell_for_anisotropy(anisotropy[state], cell["Y"] / cell["X"])
        print(f"{state} keel cells of Table 1 with the anisotropy {anisotropy[state]:g} of "
              f"Eq. 1: h/l = {r:.2f} at {angle:.1f} degrees")  # fmt: skip
    _, area = cyclic_polygon([1, 1, 3, 1, 1, 3])
    print(f"T tile inflated with walls of fixed lengths: {area / 4 - 1:.1%} more area")
    rings = []
    for n in (4, 8, 16):
        edges = np.linspace(0.0, 1.0, n + 1)
        middles = 0.5 * (edges[1:] + edges[:-1])
        rings.append(flexural_rigidity_ratio(middles**2, 2.5, edges=edges))
    print(f"palm stem, density as r^2: EI / EI_uniform = {power_law_rigidity_ratio(2.5):.3f} "
          f"(about 2.5 in the article); rings of 4, 8, 16: "
          + ", ".join(f"{g:.3f}" for g in rings))  # fmt: skip


if __name__ == "__main__":
    tissue()
    prisms()
    wood()
    tesserae()
    suture()
    saxs()
    remodelling()
    staggered()
    crossed()
    tubules()
    quills_keels_gradients()
