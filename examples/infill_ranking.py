"""Do the infill patterns of printed bars rank by their stiffness? The table of Aktepe & Ergün.

Aktepe and Ergün (2026) printed and pulled bars of several polymers on two printers: a table
of 500 settings, each the mean of three bars, with 14 infill patterns, three layer heights,
three densities and three speeds. This example takes the 213 settings of PLA+ of the closed
printer and asks what the table says of the patterns, once the layer height with the density
and the speed are accounted for (least squares on the logarithms, one constant per pair of
layer height and density). Their numbers tell two series:

* the settings 1 to 81, every combination of three patterns (grid, triangles, zigzag) with the
  heights, the densities and the speeds;
* the settings 309 to 467, eleven other patterns, not in every combination.

At the same settings the first series is 4 % less stiff and 15 % less strong than the
second, with no pattern common to both: patterns are compared within a series only. The
stiffness of the patterns themselves, from the beads (`morphogen.models.PrintedBeads`), at a
density of 20 %, comes beside.

The table is the file 3d_printing_parametres_dataset.xlsx of doi:10.17632/zd6td6svd6.2
(CC BY 4.0), which its site gives to browsers only: download it by hand.

    python examples/infill_ranking.py 3d_printing_parametres_dataset.xlsx    # a minute
"""

import hashlib
import sys
from pathlib import Path

import numpy as np
from scipy import stats

import morphogen as mg
from morphogen.homogenization.apparent import homogenize
from morphogen.homogenization.materials import VOID, Material
from morphogen.homogenization.postprocess import directional_modulus
from morphogen.validation.alsi_foam import read_xlsx

SHA256 = "fc85cbbe019090c55740d86e8bb451159443fa68100cd0a7c99dbdd75330a591"


def bars(path) -> dict[str, np.ndarray]:
    """The columns of the settings of PLA+ of the closed printer."""
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError(f"{path}: not the table of doi:10.17632/zd6td6svd6.2")
    rows = [r for r in next(iter(read_xlsx(path).values()))[1:]
            if str(r[1]).strip() == "closed" and str(r[2]).strip() == "PLA+"]  # fmt: skip
    columns = {"number": 0, "layer": 3, "density": 4, "speed": 6, "strength": 10, "modulus": 12}
    out = {name: np.array([float(r[k]) for r in rows]) for name, k in columns.items()}
    out["pattern"] = np.array([str(r[5]).strip().lower() for r in rows])
    return out


def levels(values) -> np.ndarray:
    """The columns of a factor, their effects summing to zero."""
    names = sorted(set(values))
    columns = np.array([[float(v == n) for n in names[:-1]] for v in values])
    return columns - (np.asarray(values) == names[-1])[:, None]


def effects(table, chosen, quantity: str) -> dict:
    """The effect of each pattern on the logarithm of a quantity against their mean, its
    standard error, and the F test of the patterns together."""
    y = np.log(table[quantity][chosen])
    settings = [f"{a}/{b}" for a, b in zip(table["layer"][chosen], table["density"][chosen],
                                           strict=True)]  # fmt: skip
    base = np.hstack([np.ones((len(y), 1)), levels(settings), levels(table["speed"][chosen])])
    patterns = levels(table["pattern"][chosen])
    full = np.hstack([base, patterns])
    rest = [y - x @ np.linalg.lstsq(x, y, rcond=None)[0] for x in (base, full)]
    free, m = len(y) - np.linalg.matrix_rank(full), patterns.shape[1]
    variance = rest[1] @ rest[1] / free
    f = (rest[0] @ rest[0] - rest[1] @ rest[1]) / m / variance
    inverse = np.linalg.inv(full.T @ full)[-m:, -m:] * variance
    last = -np.ones((1, m))  # the effect of the last pattern: minus the sum of the others
    turn = np.vstack([np.eye(m), last])
    value = turn @ np.linalg.lstsq(full, y, rcond=None)[0][-m:]
    error = np.sqrt(np.diag(turn @ inverse @ turn.T))
    names = sorted(set(table["pattern"][chosen]))
    order = np.argsort(-value)
    return {"effects": [(names[i], value[i], error[i]) for i in order], "f": f,
            "p": stats.f.sf(f, m, free), "scatter": np.sqrt(variance)}  # fmt: skip


def stiffness(pattern: str, density: float = 0.2, voxel: float = 0.1) -> float:
    """The Young's modulus of an infill alone over that of its beads, the mean over the
    directions of the plane of the layers."""
    options = {"angles": (45, -45)} if pattern == "lines" else {}
    model = mg.models.PrintedBeads(width=0.4, height=0.2, pattern=pattern, infill=density,
                                   **options)  # fmt: skip
    image = model.generate(model.cell()).voxelize(voxel_size=voxel)
    solved = homogenize(image, {0: VOID, 1: Material(young=1.0, poisson=0.35)},
                        properties=("stiffness",), tol=3e-3)  # fmt: skip
    tensor = solved["stiffness.periodic"]["tensor"]
    angles = np.linspace(0.0, np.pi, 90, endpoint=False)
    return float(np.mean(directional_modulus(tensor, angles, plane_strain=False)))


def main(path) -> None:
    table = bars(path)
    first = np.isin(table["pattern"], ("grid", "triangles", "zigzag"))
    print(f"{len(first)} settings of PLA+; mean modulus (MPa) by layer height and density:")
    for layer in (0.1, 0.2, 0.3):
        cells = [table["modulus"][(table["layer"] == layer) & (table["density"] == d)].mean()
                 for d in (20, 50, 80)]  # fmt: skip
        print(f"  {layer} mm: " + ", ".join(f"{v:.0f}" for v in cells))
    for quantity in ("modulus", "strength"):
        for name, chosen in (("settings 1 to 81", first), ("settings 309 to 467", ~first)):
            found = effects(table, chosen, quantity)
            print(f"{quantity}, {name} (n = {chosen.sum()}): F = {found['f']:.1f}, "
                  f"p = {found['p']:.1g}, scatter {found['scatter']:.1%}")  # fmt: skip
            for pattern, value, error in found["effects"]:
                print(f"  {pattern:18s} {value:+6.1%} ± {error:.1%}")
    print("the infill alone at 20 % (E over that of the beads, mean in the plane):")
    for pattern in ("lines", "grid", "triangles", "trihexagon", "cubic"):
        print(f"  {pattern:18s} {stiffness(pattern):.3f}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
