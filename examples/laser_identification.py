"""Which laser pattern lets one tension test tell the laws of both of its phases?

A sheet of steel with hardened tracks holds two materials that no coupon isolates: the tracks
are a millimetre wide. The virtual fields method finds both laws from the displacements that a
camera measures over the sheet and the force, if the test strains both phases in ways that
differ. This example asks it of the pattern before any sheet is treated: it pulls each pattern
by finite elements with two known laws, reads the displacements on the grid of a camera, and
looks for the laws again from a wrong start.

The sheet: 30 x 5 x 1 mm, the grips on its ends, pulled to 6 %; tracks 1.2 mm wide. The laws
(Voce): 300 + 350 (1 - exp(-10 p)) MPa for the base metal, 1000 + 300 (1 - exp(-30 p)) for the
tracks. The camera: a point every 0.125 mm, a noise of 0.2 µm. The errors are those of the flow
curves over the plastic strains that each phase reached.

    python examples/laser_identification.py                       # two minutes a pattern
    python examples/laser_identification.py corrugated straight   # some of them
    python examples/laser_identification.py --element 0.25        # coarser elements
"""

import argparse
import time

import numpy as np

from morphogen.behaviours import identify_fields
from morphogen.laser import (
    Beam,
    FlowLaw,
    PlasticSheet,
    Specimen,
    law_error,
    make_pattern,
    pattern_test,
    track_labels,
)

BASE = PlasticSheet(FlowLaw("voce", 300.0, 350.0, 10.0))
TRACK = PlasticSheet(FlowLaw("voce", 1000.0, 300.0, 30.0))
START = (
    PlasticSheet(FlowLaw("voce", 400.0, 250.0, 15.0)),
    PlasticSheet(FlowLaw("voce", 700.0, 250.0, 15.0)),
)
WIDTH = 1.2  # mm, of a track
PATTERNS = {
    "straight": ("straight", {"count": 1}),
    "corrugated": ("corrugated", {"count": 1, "amplitude": 1.2, "period": 10.0}),
    "corrugated, short": ("corrugated", {"count": 1, "amplitude": 1.2, "period": 5.0}),
    "oblique": ("straight", {"angle": 60.0, "spacing": 3.6, "count": None}),
    "crossed": ("crossed", {"angle": 60.0, "spacing": 5.2}),
    "across": ("straight", {"angle": 90.0, "spacing": 4.0, "count": None}),
}
# the window of the strains (mm), the degree of its polynomial, inside the phases, noise (mm)
READINGS = {
    "windows inside the phases": (0.7, 2, True, 0.0),
    "the same with noise": (0.7, 2, True, 2e-4),
    "windows across the borders": (0.7, 1, False, 0.0),
}


def study(name: str, element: float) -> None:
    kind, options = PATTERNS[name]
    sheet = Specimen(kind="strip", length=30.0, width=5.0, thickness=1.0, element=element)
    beam = Beam(power=1000.0, speed=20.0, radius=0.5 * WIDTH)
    labels = track_labels(make_pattern(kind, sheet.band(), beam=beam, **options), WIDTH)
    clock = time.perf_counter()
    test = pattern_test(sheet, (BASE, TRACK), labels, max_strain=0.06)
    share = float(np.mean(labels(sheet.mesh().gauss()[0].reshape(-1, 2))))
    print(
        f"\n{name}: tracks over {share:.0%} of the sheet, plastic strains up to "
        f"{test.strains[0]:.3f} (base) and {test.strains[1]:.3f} (tracks)"
    )
    for reading, (window, order, inside, noise) in READINGS.items():
        measured = test.measured(0.125, window, order=order, inside=inside, noise=noise)
        fit = identify_fields(START, measured)
        errors = [
            f"{law_error(law, truth, max(strain, 0.002)):.1%}"
            if np.isfinite(fit.errors[3 * k])
            else "unknown"
            for k, (law, truth, strain) in enumerate(
                zip(fit.laws, (BASE, TRACK), test.strains, strict=True)
            )
        ]
        print(
            f"  {reading:27s} base {errors[0]:>7s}   tracks {errors[1]:>7s}   "
            f"condition number {fit.condition:8.0f}   force within {fit.force_error():.2%}"
            + ("" if fit.converged else "   (not converged)")
        )
    print(f"  {time.perf_counter() - clock:.0f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("patterns", nargs="*", help=f"among {', '.join(PATTERNS)}")
    parser.add_argument("--element", type=float, default=0.125, help="elements (mm)")
    given = parser.parse_args()
    for chosen in given.patterns or PATTERNS:
        study(chosen, given.element)
