"""From a perforated sheet to the sound it absorbs.

A micro-perforated panel — holes of 0.4 mm through a steel sheet 0.4 mm thick, 1 % open —
is solved as a periodic plate: the creeping flow through its holes gives its resistance
(Sampson's ends included), their potential flow the mass of the air they carry, and both
make it a layer of an equivalent fluid (Atalla & Sgard). Over a cavity of air on a rigid
wall it absorbs at the resonance of its mass with the stiffness of the cavity: the depth of
the cavity tunes the band (0.93 to 0.95 from 500 Hz to 1.2 kHz for 100 to 25 mm; the
narrow peaks above are the resonances of the cavity's half waves). About ten seconds; the
figure is written to perforated_panel.png.

Change ``HOLE``, ``THICKNESS`` and ``OPEN`` to design another panel: the holes of a
micro-perforated panel are about as wide as the sheet is thick, and the viscous layers in
them as thick as their radius in the band where it absorbs.
"""

import numpy as np

import morphogen as mg
from morphogen.homogenization import Material
from morphogen.homogenization.acoustics import AIR, maa_panel, perforated_panel
from morphogen.homogenization.plates import (
    panel_parameters,
    plate_cell,
    plate_inertance,
    plate_permeance,
)
from morphogen.models.long_fibers import LongFibers

MM = 1e-3  # the model is in millimetres
HOLE, THICKNESS, OPEN = 0.2, 0.4, 0.01  # the radius of the holes, the sheet, the open area

# 1. The sheet: one hole in each periodic cell of a square array (its section a disc)
side = float(np.sqrt(np.pi * HOLE**2 / OPEN))
array = LongFibers(radius=HOLE, volume_fraction=OPEN, arrangement="square", min_gap=0.1)
holes = array.generate(mg.Domain(size=(side, side, THICKNESS), periodic=True), seed=1)
plane = mg.mesh.plane_mesh(holes, size=1.0, order=2)  # the circles exact, finer about them
cell = plate_cell(plane, [0.0, THICKNESS])
steel = {0: Material(young=200.0, poisson=0.3), 1: Material(void=True)}

# 2. The flows through its holes: the creeping one and the potential one
flow, ideal = plate_permeance(cell, steel), plate_inertance(cell, steel)
print(f"open area              {flow['open_area']:.4f}")
print(f"resistance at rest     {AIR.viscosity * flow['resistance'] / MM / AIR.impedance:.3f} ρc")
print(f"tortuosity             {ideal['tortuosity']:.3f}")
print(f"ends of the holes      {ideal['end_correction'] / HOLE:.2f} radius each")

# 3. Over cavities of air: the absorption at normal incidence and in a diffuse field
parameters = panel_parameters(flow, ideal, unit=MM)
frequencies = np.geomspace(100.0, 3000.0, 400)
depths = (0.025, 0.05, 0.1)
curves = {d: perforated_panel(frequencies, cavity=d, **parameters)["absorption"] for d in depths}
for depth, alpha in curves.items():
    below = frequencies < AIR.sound_speed / (4 * depth)  # the resonance of the mass: kD < π/2
    peak = int(np.argmax(np.where(below, alpha, 0.0)))
    diffuse = perforated_panel(frequencies, cavity=depth, incidence="diffuse", **parameters)
    maa = maa_panel(frequencies, thickness=THICKNESS * MM, diameter=2 * HOLE * MM, porosity=OPEN,
                    cavity=depth)["absorption"]  # fmt: skip
    maa_peak = int(np.argmax(np.where(below, maa, 0.0)))
    print(f"{1e3 * depth:3.0f} mm: {alpha[peak]:.2f} at {frequencies[peak]:4.0f} Hz "
          f"(diffuse field {diffuse['absorption'][below].max():.2f}; Maa's model "
          f"{maa[maa_peak]:.2f} at {frequencies[maa_peak]:4.0f} Hz)")  # fmt: skip

try:
    from matplotlib.figure import Figure
except ImportError:  # the extra `plot`
    Figure = None
if Figure is not None:
    fig = Figure(figsize=(5.6, 3.8), layout="constrained")
    ax = fig.subplots()
    for (depth, alpha), colour in zip(curves.items(), ("#257de0", "#f47230", "#00b894"),
                                      strict=True):  # fmt: skip
        ax.semilogx(frequencies, alpha, color=colour, lw=1.8, label=f"{1e3 * depth:.0f} mm")
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("absorption coefficient")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, which="both", lw=0.4, alpha=0.5)
    ax.legend(title="cavity", frameon=False)
    fig.savefig("perforated_panel.png", dpi=150)
    print("figure: perforated_panel.png")
