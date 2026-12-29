"""The table of the images of the benchmark ``descriptors``, as it was made: for each image,
the first draw of its seed that has the surface of the benchmark
(``morphogen.benchmarks.structures.search``), the sum of its voxels, its parameter and, for a
volume, its effective conductivity.

The conductivity is that of the periodic volume, the solid a hundred times more conductive
than the pores (1 and 0.01), the mean of the three axes, by the FFT solver of morphoGen on the
voxels themselves (relative residual 1e-3, which leaves an error of about 1e-5).

The table is frozen in ``src/morphogen/benchmarks/descriptors.csv``. This script writes it
again, or checks it (``--check``: every image drawn again has its sum, its volume fraction and
its surface; and the conductivity of a few volumes)::

    python benchmarks/generate_descriptors.py                 # half an hour on four cores
    python benchmarks/generate_descriptors.py --check         # a few minutes
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from morphogen import VoxelImage
from morphogen.benchmarks import structures

CONTRAST = 100.0
TARGET = (
    Path(__file__).resolve().parents[1] / "src" / "morphogen" / "benchmarks" / "descriptors.csv"
)
COLUMNS = ("case", "structure", "index", "attempt", "sum", "parameter", "conductivity")
HEADER = """\
# The images of the benchmark `descriptors` of morphoGen (morphogen.benchmarks.structures), in
# their order: the draw of each, the sum of its voxels, its parameter (0 to 1) and the
# effective conductivity of the volume (solid 1, pores 0.01, mean of the three axes).
# Written by benchmarks/generate_descriptors.py.
"""


def conductivity(voxels: np.ndarray) -> float:
    """The effective conductivity of a periodic volume, the mean of its three axes."""
    from morphogen.homogenization import Material, make_problem
    from morphogen.homogenization.apparent import apparent_conductivity

    materials = {0: Material(conductivity=1.0 / CONTRAST), 1: Material(conductivity=1.0)}
    image = VoxelImage(voxels.astype(np.uint8), periodic=True)
    problem = make_problem(image, materials, "thermal", tol=1e-3, maxiter=2000)
    return float(np.mean([apparent_conductivity(problem, axis).value for axis in range(3)]))


def _search(job: tuple[str, str, int]) -> dict:
    case, structure, index = job
    found = structures.search(case, structure, index)
    return {
        "case": case,
        "structure": structure,
        "index": index,
        "attempt": found["attempt"],
        "sum": structures.checksum(found["voxels"]),
        "parameter": f"{found['parameter']:.4f}",
        "conductivity": "",
    }


def _conductivity(row: dict) -> str:
    voxels, _ = structures.draw(
        row["case"], row["structure"], int(row["index"]), int(row["attempt"])
    )  # fmt: skip
    return f"{conductivity(voxels):.5g}"


def _check(row: dict) -> str | None:
    name = f"{row['case']}, {row['structure']} {row['index']}"
    voxels, q = structures.draw(
        row["case"], row["structure"], int(row["index"]), int(row["attempt"])
    )  # fmt: skip
    if voxels is None or structures.checksum(voxels) != row["sum"]:
        return f"{name}: another image"
    if abs(voxels.mean() - 0.5) > structures.FRACTION_TOLERANCE * 1.001:
        return f"{name}: volume fraction {voxels.mean():.5f}"
    ratio = structures.surface(voxels) / structures.SURFACE[row["case"]]
    if abs(ratio - 1.0) > structures.TOLERANCE:
        return f"{name}: surface {ratio:.4f} times that of the benchmark"
    if f"{q:.4f}" != row["parameter"]:
        return f"{name}: parameter {q:.4f}"
    return None


def read() -> list[dict]:
    lines = [ln for ln in TARGET.read_text(encoding="utf-8").splitlines() if ln[:1] != "#"]
    return list(csv.DictReader(lines))


def write(rows: list[dict]) -> None:
    out = io.StringIO()
    writer = csv.DictWriter(out, COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    TARGET.write_text(HEADER + out.getvalue(), encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="check the table, do not write it")
    parser.add_argument("--sample", type=int, default=12, metavar="N",
                        help="volumes whose conductivity --check computes again")  # fmt: skip
    parser.add_argument("--processes", type=int, default=os.cpu_count())
    args = parser.parse_args(argv)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ.setdefault(name, "1")  # one image per process
    start = time.perf_counter()

    def say(text: str) -> None:
        print(f"[{time.perf_counter() - start:6.0f} s] {text}", flush=True)

    with get_context("spawn").Pool(args.processes) as pool:
        if args.check:
            rows = read()
            faults = [f for f in pool.imap_unordered(_check, rows, chunksize=4) if f]
            volumes = [row for row in rows if row["conductivity"]][: args.sample]
            again = pool.map(_conductivity, volumes, chunksize=1)
            for row, value in zip(volumes, again, strict=True):
                if abs(float(value) / float(row["conductivity"]) - 1.0) > 1e-3:
                    name = f"{row['structure']} {row['index']}"
                    faults.append(f"{name}: conductivity {value}, not {row['conductivity']}")
            for fault in faults:
                print(fault, file=sys.stderr)
            say(f"{len(rows)} images, {len(volumes)} conductivities: {len(faults)} faults")
            return 1 if faults else 0
        jobs = [
            (case, structure, index)
            for case in ("volumes", "sections")
            for index in range(structures.COUNT)
            for structure in structures.STRUCTURES
        ]
        rows = []
        for row in pool.imap(_search, jobs, chunksize=1):
            rows.append(row)
            if len(rows) % 200 == 0:
                say(f"{len(rows)} images drawn")
        write(rows)
        volumes = [row for row in rows if row["case"] == "volumes"]
        for k, value in enumerate(pool.imap(_conductivity, volumes, chunksize=1)):
            volumes[k]["conductivity"] = value
            if k % 50 == 49:
                say(f"{k + 1} conductivities")
        write(rows)
    say(f"written in {TARGET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
