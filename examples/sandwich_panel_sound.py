"""From a honeycomb core to the sound a sandwich panel lets through.

Skins of aluminium 0.05 mm thick over a hexagonal honeycomb of aluminium (walls of 0.1 mm in
cells of 1 mm) are solved as a periodic plate: its stiffness of Kirchhoff and Love, its
transverse shear by the gradient of the bending moment (Lebée and Sab) and, with the
density of aluminium, its mass and its rotary inertia. Between two rooms the panel follows
the mass law until its waves of bending catch up with the sound and let it through: the
thicker the core, the stiffer the panel for little more mass and the lower its critical
frequency (10.2, 6.2 and 3.8 kHz for cores of 1, 2 and 4 mm, 0.78 to 2.3 kg/m²), which
comes down to the bands of the weighted sound reduction index Rw of ISO 717-1 (11, 14 and
19 dB, the mass rising). A core of aluminium is stiff in shear, its shear waves faster than
sound: the panels rigid in shear (dotted) coincide a little lower, within 1.5 dB at the
steep sides of their dips; a softer core (paper, foam) would turn the waves of bending into
slower shear waves. About three minutes; the figure is written to sandwich_panel_sound.png.

Change ``CORES``, ``SKIN`` and ``WALL`` to design another panel.
"""

import numpy as np

import morphogen as mg
from morphogen.homogenization import Material
from morphogen.homogenization.acoustics import (
    THIRD_OCTAVES,
    band_loss,
    panel_transmission,
    weighted_reduction,
)
from morphogen.homogenization.plates import plate_cell, plate_stiffness, transmission_parameters
from morphogen.models.honeycomb import Honeycomb

SKIN, WALL, CELL = 0.05, 0.1, 1.0  # mm: the skins, the walls of the core, its cells
CORES = (1.0, 2.0, 4.0)  # mm: the heights of the cores compared
ALUMINIUM = Material(young=70.0, poisson=0.33, density=2700.0)  # GPa, kg/m^3

# 1. The section of the core: its exact walls and empty cells, two periods by two
core = Honeycomb(cell_size=CELL, wall_thickness=WALL, arrangement="hexagonal")
box = mg.Domain(size=(2 * CELL, 2 * np.sqrt(3) * CELL, 1.0), periodic=True)
section = mg.mesh.plane_mesh(core.generate(box, seed=1), size=0.2, order=2)

# 2. The panels: their stiffness, their shear and their mass, in SI units
field = {"loss": 0.01, "incidence": "diffuse", "limit": np.radians(78.0)}
frequencies = np.geomspace(100.0, 20000.0, 300)
curves = {}
for height in CORES:
    heights = [0.0, SKIN, SKIN + height / 2, SKIN + height, 2 * SKIN + height]
    panel = plate_cell(section, heights, phases=[1, None, None, 1])
    plate = plate_stiffness(panel, {0: Material(void=True), 1: ALUMINIUM}, shear=True)
    si = transmission_parameters(plate, unit=1e-3, stress_unit=1e9)
    sound = panel_transmission(frequencies, **si, **field)
    rw = weighted_reduction(band_loss(lambda f, si=si: panel_transmission(f, **si, **field)
                                      ["transmission"]))[0]  # fmt: skip
    rigid = {k: v for k, v in si.items() if k != "shear"}  # (the panel of Kirchhoff)
    stiff = panel_transmission(frequencies, **rigid, **field)
    curves[height] = (sound["loss"], stiff["loss"])
    print(
        f"core {height:.0f} mm: {si['mass']:.3f} kg/m², D = {si['bending'][0, 0]:7.2f} N m, "
        f"F = {si['shear'][0, 0] / 1e6:5.2f} MN/m, critical {sound['critical'][0]:6.0f} Hz, "
        f"Rw = {rw:.0f} dB"
    )

# 3. The figure: the transmission loss of the panels in a diffuse field
try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    raise SystemExit(0) from None
fig, ax = plt.subplots(figsize=(6.4, 4.0), layout="constrained")
colors = ("#257de0", "#f47230", "#1baf7a")
for (height, (shear, rigid)), color in zip(curves.items(), colors, strict=True):
    ax.plot(frequencies, shear, color=color, lw=1.8, label=f"core {height:.0f} mm")
    ax.plot(frequencies, rigid, color=color, lw=1.0, ls=":")
ax.axvspan(THIRD_OCTAVES[0] / 2 ** (1 / 6), THIRD_OCTAVES[-1] * 2 ** (1 / 6), color="#f2f2f2",
           zorder=0, label="the bands of Rw")  # fmt: skip
ax.set_xscale("log")
ax.set(xlabel="frequency (Hz)", ylabel="transmission loss (dB)",
       title="diffuse field to 78°; dotted: rigid in shear")  # fmt: skip
ax.grid(color="#e6e6e6", lw=0.6)
ax.legend(loc="upper left", frameon=False)
fig.savefig("sandwich_panel_sound.png", dpi=150)
print("the figure: sandwich_panel_sound.png")
