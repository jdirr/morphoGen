"""morphoGen against OpenSG's test suite, and against OpenSG itself.

OpenSG (github.com/wenbinyugroup/OpenSG, Apache-2.0) computes the laws of beams, plates and
solids from structure genomes by the Mechanics of Structure Genome. Its repository keeps, in
tests/solid, 36 structure genomes of solid elements with the reference values its tests
compare with (morphogen.validation.opensg_cases):

(a) the 34 cases (not the two largest SGs) fetched from GitHub at the pinned commit, each
    file checked against its SHA-256 sum, and solved by morphoGen: the laminates by the
    classical theory of laminates, the plates of 2-D and 3-D SGs by morphoGen's plate
    cells, the beams by its sections and periodic cells of beams, the solids by its
    periodic finite elements (of tetrahedra, of the plane, of voxels for the regular
    grids). The script prints, case by case, morphoGen's route, the entries compared and
    OpenSG's scaled difference, and why the ten cases that differ differ (another
    discretization);
(b) with OpenSG installed (opensg on the PATH, or MORPHOGEN_OPENSG naming it), a cell of a
    plate (two plies over a core with an insert, 10-node tetrahedra) and a section of a
    fibre composite (6-node triangles, as a solid and as a beam) written by
    morphogen.io.opensg, run by OpenSG and by morphoGen: the same discrete problems, the
    same laws to the digits OpenSG prints, Timoshenko's beam included, but the transverse
    shear of the plate, another theory.

Usage: python examples/opensg_cases.py [output directory]
(a minute: the cases fetched once, 2.2 MB without the large ones; OpenSG, pip install opensg
with Python 3.11 or newer, in an environment of its own)
"""

import json
import sys
from pathlib import Path

from morphogen._platform import full_speed
from morphogen.io.opensg import opensg_executable
from morphogen.validation.opensg_cases import compare_cases, cross_check, table

full_speed()
out = Path(sys.argv[1] if len(sys.argv) > 1 else "out/opensg_cases")
out.mkdir(parents=True, exist_ok=True)

results = compare_cases(out / "cases")
print(table(results))
agree = sum(r.agrees for r in results)
print(f"\n{agree} of {len(results)} cases within OpenSG's tolerance (1e-6, scaled)")

summary = {
    "cases": {r.name: {"route": r.route, "entries": r.entries, "scaled": r.scaled,
                       "relative": r.relative, "note": r.note} for r in results},
}  # fmt: skip
if opensg_executable() is None:
    print("\nOpenSG not found (opensg on the PATH or MORPHOGEN_OPENSG): no cross-check")
else:
    check = cross_check(out / "cross_check")
    print(f"\ncross-check against OpenSG {check.version}:")
    for name, (scaled, relative) in check.rows.items():
        print(f"  {name:22s} scaled {scaled:.1e}, relative {relative:.1e}")
    summary["cross_check"] = {"version": check.version, "rows": check.rows,
                              "seconds": check.seconds}  # fmt: skip
(out / "summary.json").write_text(json.dumps(summary, indent=2))
print(f"\nsummary: {out / 'summary.json'}")
