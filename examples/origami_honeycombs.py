"""Stacked Miura honeycombs, their sides free or held: the map of their stiffness over the two
angles of their folds, and small arrays crushed between rough plates.

    python origami_honeycombs.py map               # the map of the moduli: half an hour
    python origami_honeycombs.py crush C y         # geometry C held along y: about an hour
    python origami_honeycombs.py crush A free smooth 1    # smooth plates, one cell: minutes

``map`` writes origami_map.csv, ``crush`` origami_crushing_<geometry>_<sides>_<plates>.csv and a
picture of the array as it is crushed. The case study docs/case_origami_honeycombs.md reads the
same tables, computed once, from the package (``morphogen.validation.origami_honeycombs``).
"""

import csv
import sys

import numpy as np

from morphogen.lattices.crushing import folded_array
from morphogen.validation import origami_honeycombs as oh

#: the axes of the map (degrees): the dihedral angle of the folds, the angle of the facets
FOLDS = (50, 70, 90, 110, 130, 150)
FACETS = (30, 40, 50, 60, 70, 78)


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as file:
        table = csv.DictWriter(file, rows[0].keys(), lineterminator="\n")
        table.writeheader()
        table.writerows([{k: f"{v:.5g}" if isinstance(v, float) else v for k, v in r.items()}
                         for r in rows])  # fmt: skip
    print("written:", path)


def draw(array, curve, path):
    """The array at rest and at the strains kept, its walls shaded by their direction."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    faces = np.vstack([array.shells.elements[:, :4], array.shells.elements[:, 4:]])
    states = {0.0: array.shells.nodes, **curve.positions}
    figure = plt.figure(figsize=(3.2 * len(states), 3.4))
    for k, (strain, x) in enumerate(states.items()):
        ax = figure.add_subplot(1, len(states), k + 1, projection="3d")
        ax.add_collection3d(
            Poly3DCollection(x[faces], facecolors="#6fa8e8", edgecolors="none", shade=True)
        )
        low, high = array.shells.nodes.min(axis=0), array.shells.nodes.max(axis=0)
        ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), zlim=(low[2], high[2]),
               box_aspect=high - low, title=f"{100 * strain:.0f} %")  # fmt: skip
        ax.view_init(elev=22, azim=-62)
        ax.axis("off")
    figure.savefig(path, dpi=110, bbox_inches="tight")
    print("written:", path)


def crush(geometry="C", sides="y", plates="rough", cells=2, strain=0.3, viscosity=1e-3):
    held = "" if sides == "free" else sides
    array = folded_array(oh.honeycomb(geometry), cells, held=held, plates=plates)
    print(f"modulus at small strains {1e3 * array.modulus():.3f}e-3 E")
    step = 0.02 if geometry == "A" else 0.01

    def progress(closure, stress, seconds):
        print(f"{closure:.4f} {1e3 * stress:.4f}e-3 E {seconds:.0f} s")

    keep = (0.05, 0.1, 0.2, 0.3)
    curve = array.crush(strain, step=step, viscosity=viscosity, keep=keep, progress=progress)
    print("first peak (strain, stress / E):", curve.peak())
    rows = [{"geometry": geometry, "held": sides, "plates": plates, **row} for row in curve.rows()]
    write(f"origami_crushing_{geometry}_{sides}_{plates}.csv", rows)
    draw(array, curve, f"origami_crushing_{geometry}_{sides}_{plates}.png")


if __name__ == "__main__":
    words = sys.argv[1:] or ["crush"]
    if words[0] == "map":
        write("origami_map.csv", oh.stiffening_map(FOLDS, FACETS, progress=print))
    else:
        geometry, sides, plates, cells = (*words[1:], *("C", "y", "rough", "2")[len(words) - 1 :])
        crush(geometry, sides, plates, int(cells))
