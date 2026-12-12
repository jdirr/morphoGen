"""The cases of Oliveri and Weaver (2027) with morphogen.shells, against the values of the
paper (docs/shells.md, theory notes §236).

1. The panels of tow-sheared plies (Table 3): the critical displacement of each loaded edge
   of panels A and B, L/t = 100 and 50, by the plate of the first order and by the shell
   in three dimensions of the first and third orders.
2. Panel B, L/t = 50, past its buckling (Table 4): its deflection at the centre over its
   nominal thickness under 11.13 mm of shortening of each edge.
3. The slit ring (figure 4): the lift of the pulled side up to λ = 60.
4. The hinged roof (figure 5): the path of its centre through its snap-through and
   snap-back.
5. The fan blade (Table 6): the deflections of its tip at λ = 1 for three kinematics.

    python examples/shells_paper.py            # all (several minutes)
    python examples/shells_paper.py --quick    # coarser, a minute or two
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from morphogen.shells import cases
from morphogen.shells.solid import orders


def panels(order: int, inplane: int) -> None:
    print("Table 3: the critical displacement of each loaded edge (mm)")
    header = ("panel", "plate", "3D 1st", "3D 3rd")
    print(" ".join(f"{h:>8}" for h in header), f"| {'DQM':>6} {'Ritz':>18} {'3D FE':>6}")
    for key in (("A", 100), ("A", 50), ("B", 100), ("B", 50)):
        panel, loads = cases.rts_panel(*key, order=order)
        plate = panel.buckling(loads, modes=1).factors[0]
        first = cases.rts_shell(*key, "fsdt", inplane).buckling(modes=1).factors[0]
        third = cases.rts_shell(*key, "tsdt", inplane).buckling(modes=1).factors[0]
        ref = cases.TABLE3[key]
        ritz = " ".join(f"{v:.3f}" for v in ref["ritz"])
        print(f"{key[0] + str(key[1]):>8} {plate:8.3f} {first:8.3f} {third:8.3f} | "
              f"{ref['dqm']:6.3f} {ritz:>18} {ref['fem']:6.3f}")  # fmt: skip


def postbuckling(order: int) -> None:
    panel, loads = cases.rts_panel("B", 50, order=order)
    path = panel.path(loads, until=11.13, increment=0.5)
    print(f"Table 4: panel B, L/t = 50, under 11.13 mm each edge: centre / t = "
          f"{path.centre[-1] / 20.0:.3f} (the plate of von Karman), paper "
          f"{cases.TABLE4['ritz'][0]:.3f} (first order), "
          f"{cases.TABLE4['fem']:.3f} (3D FE)")  # fmt: skip


def ring(along: int) -> None:
    shell, probes = cases.slit_annular_plate([[5, along, 1]] * 3)
    start = time.perf_counter()
    path = shell.path(until=60.0, increment=1.0, probes=probes, steps=400)
    print(f"Slit ring: {len(path.factors) - 1} steps to λ = {path.factors[-1]:.1f} "
          f"({time.perf_counter() - start:.0f} s)")  # fmt: skip
    for k in np.linspace(0, len(path.factors) - 1, 7).astype(int):
        print(f"  λ = {path.factors[k]:6.2f}: outer {path.probes['A'][k] / 1e3:7.3f} m, "
              f"inner {path.probes['B'][k] / 1e3:7.3f} m")  # fmt: skip


def roof(inplane: int) -> None:
    shell, probes = cases.hinged_roof(orders("tsdt", inplane))
    start = time.perf_counter()
    # (steps capped: longer ones jump from the snap-back to the branch of the loading)
    path = shell.path(until=3.5, increment=0.02, probes=probes, steps=300, max_length=1.5,
                      growth=1.5)  # fmt: skip
    w = -path.probes["centre"]
    snap = int(np.argmax(np.diff(path.factors) < 0)) + 1  # (the first point past the limit)
    print(f"Hinged roof: {len(path.factors) - 1} steps ({time.perf_counter() - start:.0f} s); "
          f"largest load before the snap {path.factors[:snap].max():.3f} kN, least after it "
          f"{path.factors.min():.3f} kN, at the end {path.factors[-1]:.2f} kN under "
          f"{w[-1]:.1f} mm")  # fmt: skip


def blade(inplane: int) -> None:
    thickness = cases.tip_thickness()
    print("Table 6: the tip of the fan blade at λ = 1, deflections over 23 mm (A, B)")
    for name, kinematics in (("first", "fsdt"), ("third", "tsdt"), ("3D, cubic", 3)):
        shell, probes = cases.fan_blade(orders(kinematics, inplane))
        path = shell.path(until=1.0, increment=0.1, probes=probes)
        a, b = path.probes["A"][-1] / thickness, path.probes["B"][-1] / thickness
        print(f"  {name:>10}: {a:7.2f} {b:7.2f}")
    print(f"  paper (3D FE): {cases.TABLE6['A']['fem']:7.2f} {cases.TABLE6['B']['fem']:7.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="coarser orders")
    quick = parser.parse_args().quick
    panels(10 if quick else 16, 8 if quick else 14)
    postbuckling(10 if quick else 14)
    ring(12 if quick else 20)
    roof(6 if quick else 10)
    blade(6 if quick else 10)


if __name__ == "__main__":
    main()
