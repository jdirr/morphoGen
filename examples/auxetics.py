"""Auxetic structures: the Poisson's ratio along the parameter of their mechanism.

For each family, the closed form of its mechanism (lines) against the periodic frame of
beams of its cell at low density (markers), and at finite density the finite elements of
the plane of the cell (open markers: six-node triangles, plane strain of a solid of
Poisson's ratio 0, so that the frame and the plane share their modulus):

1. re-entrant honeycombs (h / l = 2) along the angle of their ribs: Gibson and Ashby's
   flexure (the kinematic ratio of the hinged ribs), Masters and Evans's flexure and
   stretching at t / l = 0.05, the frame, the finite elements at t / l = 0.1; and the
   re-entrant lattice of space (its nu_31, the frame of struts of diameter 0.02 l);
2. double arrowheads (l2 / l1 = 0.75) along the angle of their outer chevron:
   -cot(theta1) cot(theta2), and their frames in the plane and in space;
3. chiral lattices along the radius of their nodes over the ligament (t / L = 0.02): the
   rigid-node model (-1 for the hexachiral and anti-tetrachiral lattices, 0 for the
   tetrachiral one under a free stress), and the frames of the five lattices;
4. rotating units along their opening: squares and triangles (-1), rectangles (aspect
   0.6) and rhombi (60 degrees), the kinematics of rigid units and the frames of hinges of
   width 0.01 a;
5. stars joined at their re-entrant vertices and the missing rib lattice along their
   angle: the frames of thin ribs (the breathing of the stars, a mechanism of ratio -1,
   is not their softest mode);
6. sheets perforated by alternating ellipses (porosity 0.15) along their aspect ratio,
   and by orthogonal slits along their ligament: the finite elements, and the rotating
   squares of their limit of thin ligaments (-1).

The slotted cube of space (ligament 0.1, slots 0.06 wide) is homogenized by FFT on 64^3
voxels and its ratio printed.

Usage: python examples/auxetics.py [output directory]   (about two minutes)
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from morphogen._platform import full_speed
from morphogen.homogenization import VOID, FFTElasticProblem, Material
from morphogen.homogenization.apparent import stiffness_tensor
from morphogen.homogenization.networks import frame_stiffness
from morphogen.homogenization.plane import PlaneElasticProblem
from morphogen.mesh.conforming import has_mmg
from morphogen.mesh.triangles import section_mesh
from morphogen.models.auxetics import (
    AuxeticLattice,
    PerforatedAuxetic,
    RotatingUnits,
    double_arrowhead,
    reentrant_honeycomb,
    rotating_units,
)

full_speed()
out = Path(sys.argv[1] if len(sys.argv) > 1 else "out/auxetics")
out.mkdir(parents=True, exist_ok=True)
MESH = has_mmg()


def frame_compliance(model):
    micro = model.generate(model.cell_domain(1), seed=0)
    return np.linalg.inv(frame_stiffness(micro.frame()).stiffness)


def fe_compliance(model, size):
    """The plane-strain compliance (11, 22, 12) of the cell meshed in its plane."""
    micro = model.generate(model.cell_domain(1), seed=0)
    mesh = section_mesh(micro, size=size, phases="solid", order=2)
    problem = PlaneElasticProblem(mesh, {1: Material(young=1.0, poisson=0.0)}, "periodic",
                                  plane="strain")  # fmt: skip
    c, _ = stiffness_tensor(problem)
    return np.linalg.inv(c[np.ix_([0, 1, 5], [0, 1, 5])])


def nu(s, i, j):
    return -s[i, j] / s[i, i]


fig, axes = plt.subplots(2, 3, figsize=(15.0, 9.0))
lines = []

# 1. re-entrant honeycombs
ax = axes[0, 0]
angles = np.linspace(-40.0, 40.0, 161)
angles = angles[np.abs(angles) > 1.0]
ax.plot(angles, [reentrant_honeycomb(a, 2.0, 0.05, stretching=False)["nu21"] for a in angles],
        "k-", label="flexure (kinematic)")  # fmt: skip
ax.plot(angles, [reentrant_honeycomb(a, 2.0, 0.05)["nu21"] for a in angles], "C0--",
        label="flexure and stretching, t/l = 0.05")  # fmt: skip
marks = [-35.0, -25.0, -15.0, -5.0, 10.0, 25.0, 35.0]
frames = [nu(frame_compliance(AuxeticLattice(cell="re_entrant", angle=a, thickness=0.05)), 1, 0)
          for a in marks]  # fmt: skip
ax.plot(marks, frames, "C0o", label="frame, t/l = 0.05")
space = [nu(frame_compliance(AuxeticLattice(cell="re_entrant_3d", angle=a, thickness=0.02)), 2,
            0) for a in marks]  # fmt: skip
ax.plot(marks, space, "C2s", label="lattice of space (nu31), frame")
if MESH:
    fe = [nu(fe_compliance(AuxeticLattice(cell="re_entrant", angle=a, thickness=0.1), 0.03), 1,
             0) for a in (-30.0, -15.0, 20.0)]  # fmt: skip
    ax.plot([-30.0, -15.0, 20.0], fe, "C3D", mfc="none", label="finite elements, t/l = 0.1")
    lines.append(f"re-entrant, t/l = 0.1, finite elements nu21: {np.round(fe, 3).tolist()}")
lines.append(f"re-entrant frames nu21 (t/l = 0.05): {np.round(frames, 4).tolist()}")
ax.set(xlabel="angle of the inclined ribs (degrees)", ylabel="nu21", ylim=(-3.0, 3.0),
       title="re-entrant honeycomb, h/l = 2")  # fmt: skip
ax.axhline(0.0, color="0.7", lw=0.5)
ax.legend(fontsize=7)

# 2. double arrowheads
ax = axes[0, 1]
angles = np.linspace(42.0, 80.0, 100)
ax.plot(angles, [double_arrowhead(a)["nu12_kinematic"] for a in angles], "k-",
        label="-cot(theta1) cot(theta2)")  # fmt: skip
marks = [45.0, 55.0, 65.0, 75.0]
plane = [nu(frame_compliance(AuxeticLattice(cell="double_arrowhead", angle=a, thickness=0.01)), 0,
            1) for a in marks]  # fmt: skip
space = [nu(frame_compliance(AuxeticLattice(cell="double_arrowhead_3d", angle=a,
                                            thickness=0.01)), 0, 2) for a in marks]  # fmt: skip
ax.plot(marks, plane, "C0o", label="frame of the plane, t/l1 = 0.01")
ax.plot(marks, space, "C2s", label="frame of space (nu13)")
lines.append(f"double arrowhead nu12 frames: {np.round(plane, 4).tolist()}")
ax.set(xlabel="angle of the outer chevron (degrees)", ylabel="nu12",
       title="double arrowhead, l2/l1 = 0.75", ylim=(-3.0, 0.2))  # fmt: skip
ax.legend(fontsize=7)

# 3. chiral lattices
ax = axes[0, 2]
radii = np.array([0.1, 0.15, 0.2, 0.25, 0.3, 0.35])
for k, cell in enumerate(("hexachiral", "tetrachiral", "anti_tetrachiral", "trichiral",
                          "anti_trichiral")):  # fmt: skip
    values = [nu(frame_compliance(AuxeticLattice(cell=cell, node_radius=r, thickness=0.02)), 0,
                 1) for r in radii]  # fmt: skip
    ax.plot(radii, values, f"C{k}o-", label=cell.replace("_", "-"))
    lines.append(f"{cell} nu12 frames (r/L = {radii.tolist()}): {np.round(values, 3).tolist()}")
ax.axhline(-1.0, color="k", lw=1.0, label="rigid nodes: -1 (hexa-, anti-tetrachiral)")
ax.axhline(0.0, color="k", lw=1.0, ls=":", label="rigid nodes: 0 (tetrachiral, free shear)")
ax.set(xlabel="node radius / ligament", ylabel="nu12", title="chiral lattices, t/L = 0.02")
ax.legend(fontsize=7)

# 4. rotating units
ax = axes[1, 0]
openings = np.linspace(2.0, 88.0, 120)
units = (("squares", {}), ("triangles", {}), ("rectangles", {"aspect": 0.6}),
         ("rhombi", {"rhombus_angle": 60.0}))  # fmt: skip
for k, (unit, extra) in enumerate(units):
    keys = {"aspect": extra.get("aspect", 1.0), "rhombus_angle": extra.get("rhombus_angle", 60.0)}
    curve = np.array([rotating_units(unit, o, **keys)["nu12_kinematic"] for o in openings])
    curve[np.abs(curve) > 10.0] = np.nan  # the pole where the cell stops widening
    ax.plot(openings, curve, f"C{k}-", label=f"{unit}, rigid units")
    marks = [15.0, 35.0, 55.0, 75.0]
    values = [nu(frame_compliance(RotatingUnits(unit=unit, opening=o, hinge_width=0.01, **extra)),
                 0, 1) for o in marks]  # fmt: skip
    ax.plot(marks, values, f"C{k}o")
    lines.append(f"rotating {unit} nu12 frames (openings {marks}): {np.round(values, 3)}")
ax.set(xlabel="opening angle (degrees)", ylabel="nu12", ylim=(-8.0, 3.0),
       title="rotating units (frames: hinges 0.01 a)")  # fmt: skip
ax.legend(fontsize=7)

# 5. stars and missing ribs
ax = axes[1, 1]
for k, (cell, top) in enumerate((("star_4", 44.0), ("star_6", 58.0), ("star_3", 28.0),
                                 ("missing_rib", 44.0))):  # fmt: skip
    marks = np.linspace(3.0 if cell != "missing_rib" else 2.0, top, 8)
    values = [nu(frame_compliance(AuxeticLattice(cell=cell, angle=a, thickness=0.005)), 0, 1)
              for a in marks]  # fmt: skip
    ax.plot(marks, values, f"C{k}o-", label=cell.replace("_", " "))
    lines.append(f"{cell} nu12 frames (angles {np.round(marks, 1).tolist()}): "
                 f"{np.round(values, 3).tolist()}")  # fmt: skip
ax.axhline(-1.0, color="k", lw=1.0, label="breathing of the stars (kinematic)")
ax.set(xlabel="angle of the points of the stars, turn of the crosses (degrees)",
       ylabel="nu12", title="stars and missing rib, t/l = 0.005")  # fmt: skip
ax.legend(fontsize=7)

# 6. perforated sheets
ax = axes[1, 2]
if MESH:
    aspects = [1.0, 2.0, 3.0, 4.0, 6.0]
    values = [nu(fe_compliance(PerforatedAuxetic(pattern="ellipses", porosity=0.15, aspect=r),
                               0.04), 0, 1) for r in aspects]  # fmt: skip
    ax.plot(aspects, values, "C0D-", mfc="none", label="ellipses, porosity 0.15")
    lines.append(f"ellipses nu12 finite elements (aspects {aspects}): {np.round(values, 3)}")
    ligaments = [0.16, 0.08, 0.04]
    slits = [nu(fe_compliance(PerforatedAuxetic(pattern="slits", ligament=w, slit_width=0.02),
                              0.02), 0, 1) for w in ligaments]  # fmt: skip
    ax.plot([1.0 / w for w in ligaments], slits, "C1D-", mfc="none",
            label="slits 0.02 wide, against a / ligament")  # fmt: skip
    lines.append(f"slits nu12 finite elements (ligaments {ligaments}): {np.round(slits, 3)}")
ax.axhline(-1.0, color="k", lw=1.0, label="rotating squares (thin ligaments)")
ax.set(xlabel="aspect ratio of the ellipses, cell size / ligament", ylabel="nu12",
       title="perforated sheets (finite elements)")  # fmt: skip
ax.legend(fontsize=7)

fig.tight_layout()
fig.savefig(out / "auxetics_poisson.png", dpi=130)

# the slotted cube of space, by FFT
cube = PerforatedAuxetic(pattern="slots", ligament=0.1, slit_width=0.06)
image = cube.generate(cube.cell_domain(1), seed=0).voxelize(shape=(64, 64, 64))
c, _ = stiffness_tensor(FFTElasticProblem(image, {0: VOID, 1: Material(young=1.0,
                                                                       poisson=0.3)},
                                          tol=1e-6))  # fmt: skip
s = np.linalg.inv(c)
lines.append(
    f"slotted cube (FFT 64^3): solid {image.data.mean():.4f}, nu12 = "
    f"{nu(s, 0, 1):.4f}, nu13 = {nu(s, 0, 2):.4f}, E1 = {1.0 / s[0, 0]:.3e} E_s"
)
(out / "auxetics_poisson.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
print(f"figure: {out / 'auxetics_poisson.png'}")
