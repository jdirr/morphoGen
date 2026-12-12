"""A hydrogen tank of 700 bar: a composite isotensoid vessel wound on its liner.

The tank is a cylinder of radius 0.2 m and length 0.9 m between two geodesic isotensoid
domes with polar openings of 0.04 m, wound with T700S/epoxy (the data sheet of the fibre,
60 % of fibres; :mod:`morphogen.laminates`). It must burst at no less than 2.25 times its
working pressure of 70 MPa, the usual ratio of carbon tanks. The script:

1. draws the domes: their meridian, the angle of the fibres (Clairaut: from 11.5° on the
   cylinder to 90° at the opening) and the thickness of the helical layers, the fibres
   conserved (theory notes, §231);
2. sizes the wall by netting (the fibres alone carry the pressure): helical and hoop
   layers, their plies, the mass of the composite, the volume and the hydrogen stored at
   70 MPa and 15 °C (40.172 kg/m^3, NIST Chemistry WebBook);
3. checks the wall by the failure of its plies (the classical lamination theory, Tsai-Wu,
   each ply discounted as it fails): its matrix cracks below the working pressure, it
   bursts where netting says;
4. lets the genetic algorithm choose the plies of the wall among carbon and glass, helical
   and hoop, layers of four plies: it finds the netting design, all carbon (§230);
5. compares a tank wound with glass.

Usage: python examples/isotensoid_tank.py [output directory]
       (about half a minute; the figure isotensoid_tank.png and the results as JSON)
"""

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from morphogen.laminates import catalog
from morphogen.laminates.optimize import (
    LaminateDesign,
    LoadCase,
    Option,
    Rules,
    optimize_laminate,
)
from morphogen.laminates.vessels import IsotensoidVessel

out = Path(sys.argv[1] if len(sys.argv) > 1 else "out/isotensoid_tank")
out.mkdir(parents=True, exist_ok=True)
start = time.time()

WORKING, RATIO = 70e6, 2.25  # Pa
BURST = RATIO * WORKING
RADIUS, LENGTH, OPENING = 0.2, 0.9, 0.04  # m
HYDROGEN = 40.172  # kg/m^3 at 70 MPa and 288.15 K (NIST Chemistry WebBook)
carbon, glass = catalog("t700s_epoxy"), catalog("e_glass_my750")
results = {"working_pressure_MPa": WORKING / 1e6, "burst_pressure_MPa": BURST / 1e6}

# 1. the domes, 2. netting
tank = IsotensoidVessel(RADIUS, LENGTH, OPENING, BURST, carbon)
dome = tank.dome
mass = tank.composite_mass()
volume = tank.volume()
stored = HYDROGEN * volume
results["netting"] = {
    "helical_angle_deg": tank.helical_angle,
    "helical_mm": tank.netting["helical"] * 1e3,
    "hoop_mm": tank.netting["hoop"] * 1e3,
    "helical_plies": tank.helical_plies,
    "hoop_plies": tank.hoop_plies,
    "dome_height_mm": dome.height * 1e3,
    "volume_L": volume * 1e3,
    "composite_kg": mass,
    "hydrogen_kg": stored,
    "hydrogen_share": stored / (stored + mass["total"]),
}
helical_mm, hoop_mm = tank.netting["helical"] * 1e3, tank.netting["hoop"] * 1e3
print(f"helical angle {tank.helical_angle:.2f}°; netting: helical {helical_mm:.2f} mm "
      f"({tank.helical_plies} plies), hoop {hoop_mm:.2f} mm ({tank.hoop_plies} plies)")  # fmt: skip
print(f"domes {dome.height * 1e3:.1f} mm high; volume {volume * 1e3:.1f} L; composite "
      f"{mass['total']:.1f} kg; hydrogen {stored:.2f} kg "
      f"({100 * stored / (stored + mass['total']):.1f} % of the mass)")  # fmt: skip

# 3. the failure of the plies of the wall
burst = tank.burst()
results["plies"] = {k: v / 1e6 if "ratio" not in k else v for k, v in burst.items()}
print(f"matrix cracking at {burst['first'] / 1e6:.1f} MPa "
      f"({burst['first'] / WORKING:.2f} of the working pressure); burst at "
      f"{burst['last'] / 1e6:.1f} MPa ({burst['last_ratio']:.3f} of the design)")  # fmt: skip

# 4. the plies chosen by the genetic algorithm
layer = 4 * carbon.thickness  # winding layers of four plies
a = tank.helical_angle
options = [Option(carbon.with_thickness(layer), angles=((a, -a), 90.0)),
           Option(glass.with_thickness(layer), angles=((a, -a), 90.0))]  # fmt: skip
case = LoadCase(N=tank.loads(1.0), factor=BURST, failure="last", held=True, name="burst")
design = LaminateDesign(options, 40, [case], objective="mass",
                        rules=Rules(symmetric=False, max_contiguous=None))  # fmt: skip
found = optimize_laminate(design, population=40, generations=400, stall=80, seed=0)
best = found.best
kinds = Counter((x.ply.name, "hoop" if abs(x.angle) == 90 else "helical")
                for x in best.laminate.layers)  # fmt: skip
results["optimized"] = {
    "feasible": best.feasible,
    "areal_mass": best.objective,
    "thickness_mm": best.laminate.thickness * 1e3,
    "burst_ratio": best.details["strength"],
    "layers": {f"{k[0]} {k[1]}": v for k, v in kinds.items()},
    "evaluations": found.evaluations,
    "netting_areal_mass": tank.laminate().mass,
}
print(f"genetic algorithm ({found.evaluations} stacks): {dict(kinds)}, "
      f"{best.laminate.thickness * 1e3:.1f} mm, {best.objective:.2f} kg/m^2 against "
      f"{tank.laminate().mass:.2f} by netting")  # fmt: skip

# 5. glass
glassy = IsotensoidVessel(RADIUS, LENGTH, OPENING, BURST, glass)
results["glass"] = {"composite_kg": glassy.composite_mass()["total"],
                    "burst_ratio": glassy.burst()["last_ratio"]}  # fmt: skip
print(f"wound with E-glass/MY750: {glassy.composite_mass()['total']:.1f} kg of composite")

# the figure
try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    z_cyl = np.array([0.0, LENGTH / 2])
    ax.plot(dome.z + LENGTH / 2, dome.r, color="#1f4e79", lw=2, label="dome (isotensoid)")
    ax.plot(z_cyl, [RADIUS, RADIUS], color="#1f4e79", lw=2, ls="--", label="cylinder")
    ax.set_aspect("equal")
    ax.set_xlabel("z (m)")
    ax.set_ylabel("r (m)")
    ax.set_title("Half meridian of the tank")
    ax.legend(loc="lower left", frameon=False)
    ax = axes[1]
    ax.plot(dome.r * 1e3, dome.alpha, color="#1f4e79", lw=2, label="fibre angle (°)")
    ax.set_xlabel("r (mm)")
    ax.set_ylabel("angle of the fibres to the meridian (°)")
    twin = ax.twinx()
    keep = dome.thickness < 6
    twin.plot(dome.r[keep] * 1e3, dome.thickness[keep], color="#c55a11", lw=2,
              label="helical thickness / cylinder")  # fmt: skip
    twin.set_ylabel("helical thickness over that of the cylinder")
    ax.set_title("Along the dome")
    fig.tight_layout()
    fig.savefig(out / "isotensoid_tank.png", dpi=150)
except ImportError:  # pragma: no cover
    pass

results["seconds"] = time.time() - start
(out / "isotensoid_tank.json").write_text(json.dumps(results, indent=2, default=float))
print(f"written {out}/isotensoid_tank.json ({results['seconds']:.0f} s)")
