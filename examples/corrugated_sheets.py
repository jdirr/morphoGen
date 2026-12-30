"""The corrugated laser tracks of a thesis against its force curves and its strain maps.

Six steel sheets with one track of martensite, straight or a sine (Wang 2022, chapter 5), pulled by
finite elements with the laws of the thesis: they carry more in the tests than computed. Four
explanations are then tried on the force of each sample, and on the strain maps of three: a track as
wide as the whole zone that the laser changed, a stronger track, a stronger steel beside it, and
both metals stronger alike.

    python examples/corrugated_sheets.py                     # three minutes
    python examples/corrugated_sheets.py 1 4                 # these samples
"""

import argparse

import numpy as np

from morphogen.laser import FlowLaw
from morphogen.validation import corrugated_sheets as sheets

STRAINS = np.array([0.02, 0.03, 0.045, 0.06, 0.075])
#: The distance of the track from the middle of the sheet (mm), found on the maps
OFFSETS = {2: 0.62, 4: 0.44, 5: 0.03}


def stronger_steel(factor: float) -> FlowLaw:
    law = sheets.laws()[0]
    return FlowLaw(law.kind, factor * law.sigma0, factor * law.a, law.b)


CASES = {
    "the laws and the track of the thesis": {},
    "a track of 1.35 mm": {"width": 1.35},  # with its transition zones: Fig. 5-1 of the thesis
    "a track 1.4 times stronger": {"strength": 1.4},
    "a steel 1.3 times stronger": {"matrix": stronger_steel(1.3)},
    "both 1.19 times stronger": {"matrix": stronger_steel(1.19), "strength": 1.19},
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("samples", type=int, nargs="*", default=list(sheets.SAMPLES))
    for sample in parser.parse_args().samples:
        strain, stress = sheets.force_curve(sample)
        measured = np.interp(STRAINS, strain, stress, right=np.nan)
        print(f"\nsample {sample}: measured / computed stress at the strains {STRAINS}")
        offsets = (OFFSETS.get(sample, 0.0),)
        tests = {
            name: sheets.pulled(sample, offsets=offsets, max_strain=0.115, **options)
            for name, options in CASES.items()
        }
        for name, test in tests.items():
            ratio = " ".join(f"{v:5.2f}" for v in measured / test.stress(STRAINS))
            print(f"  {name:38s}{ratio}")
        if sample not in sheets.MAPS:
            continue
        seen = sheets.strain_maps(sample)
        print(f"  its maps, at the mean strains {seen.averages}:")
        for name, test in tests.items():
            for printed in (False, True):
                fits = [test.fit(seen, k, printed=printed) for k in range(len(seen.averages))]
                print(
                    f"  {name:38s}{'colours' if printed else 'speckle'}: off by "
                    f"{' '.join(f'{100 * v.error:4.2f}' for v in fits)} %, contrast "
                    f"{' '.join(f'{v.contrast:4.2f}' for v in fits)}"
                )


if __name__ == "__main__":
    main()
