"""The random packing of the benchmarks of morphoGen (``spheres`` and ``flow``), as it was
generated: 50 equal spheres filling 30 % of a periodic unit cube, at least a quarter of
their radius apart.

The centres are drawn by random sequential addition (each new centre uniform in the cube,
kept if it is at least 2.1 radii from the others, numpy's ``default_rng(2026)``), then
pushed apart until every pair is at least 2.25 radii apart: at each sweep, every pair
closer than that is moved apart along the line of its centres, each sphere by half of the
missing distance. The packing is frozen in ``src/morphogen/benchmarks/random_spheres.csv``:
this script writes it again and says whether the file is that packing (``--check``: the
same centres within :data:`TOLERANCE`, the processors rounding the sweeps differently in
their last digits, the arm64 of macOS for one)::

    python benchmarks/generate_packing.py           # writes the CSV file
    python benchmarks/generate_packing.py --check   # compares it with the file
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

COUNT, FRACTION, SEED = 50, 0.3, 2026
FIRST_GAP, GAP = 0.1, 0.25  # in radii: of the addition, of the final packing
#: The largest difference of a coordinate between the packing and the file (a change of
#: the packing moves its centres by far more, the rounding of a processor by 1e-16)
TOLERANCE = 1e-10
TARGET = (
    Path(__file__).resolve().parents[1] / "src" / "morphogen" / "benchmarks" / "random_spheres.csv"
)
HEADER = (
    "# The centres of the 50 spheres of the random packing of the benchmarks of morphoGen\n"
    "# (spheres and flow): a periodic unit cube, spheres of radius (0.9 / (200 pi))^(1/3),\n"
    "# 30 % of the volume, at least a quarter of their radius apart (random sequential\n"
    "# addition, numpy's default_rng(2026), then pushed apart: benchmarks/generate_packing.py)\n"
)


def radius() -> float:
    return (3.0 * FRACTION / (4.0 * math.pi * COUNT)) ** (1.0 / 3.0)


def separations(centres: np.ndarray) -> np.ndarray:
    """The periodic vectors between the centres (``[i, j] = c_j - c_i``, the nearest image)."""
    d = centres[None, :, :] - centres[:, None, :]
    return d - np.round(d)


def packing() -> np.ndarray:
    a = radius()
    rng = np.random.default_rng(SEED)
    centres: list[np.ndarray] = []
    while len(centres) < COUNT:
        p = rng.random(3)
        if all(np.linalg.norm((p - q) - np.round(p - q)) >= (2.0 + FIRST_GAP) * a for q in centres):
            centres.append(p)
    c = np.array(centres)
    target = (2.0 + GAP) * a
    aim = target * (1.0 + 1e-6)  # beyond the target, that round-off does not stall the pushes
    for _ in range(10000):
        d = separations(c)
        r = np.linalg.norm(d, axis=2) + np.eye(COUNT) * 10.0
        close = r < target
        if not close.any():
            break
        push = np.where(r < aim, (aim - r) / 2.0, 0.0)
        c -= np.einsum("ij,ijk->ik", push / r, d)  # each centre away from its close neighbours
        c %= 1.0
    else:  # pragma: no cover - it converges in a few hundred sweeps
        raise RuntimeError("the spheres could not be pushed apart")
    return c


def text(centres: np.ndarray) -> str:
    rows = "".join(f"{x:.17g}, {y:.17g}, {z:.17g}\n" for x, y, z in centres)
    return HEADER + rows


def matches(centres: np.ndarray, written: str) -> bool:
    """Whether ``written`` (the text of the file) is the packing ``centres``: the same
    header, and each centre within :data:`TOLERANCE` of its own (the nearest image)."""
    lines = written.splitlines(keepends=True)
    header = "".join(line for line in lines if line.startswith("#"))
    rows = [line.split(",") for line in lines if line.strip() and not line.startswith("#")]
    frozen = np.array(rows, dtype=float)
    if header != HEADER or frozen.shape != centres.shape:
        return False
    d = frozen - centres
    return bool(np.abs(d - np.round(d)).max() <= TOLERANCE)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="compare with the file")
    args = parser.parse_args()
    c = packing()
    r = np.linalg.norm(separations(c), axis=2) + np.eye(COUNT) * 10.0
    a = radius()
    print(f"{COUNT} spheres of radius {a:.6f}, fraction {COUNT * 4 / 3 * math.pi * a**3:.6f}, "
          f"smallest gap {(r.min() - 2 * a) / a:.4f} radii")  # fmt: skip
    if args.check:
        same = matches(c, TARGET.read_text(encoding="utf-8"))
        print("the file is the packing" if same else "the file differs from the packing")
        return 0 if same else 1
    TARGET.write_text(text(c), encoding="utf-8")
    print(f"written: {TARGET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
