"""Does the T-shaped specimen of a polyurethane adhesive hold the law of Mooney and Rivlin?

Nowak et al. (2026) pulled a T of adhesive under a camera and found, by the virtual fields
method, ``c10 = -5.02`` and ``c01 = 9.10`` MPa. The same fields give other values here, down to
their signs, according to the virtual displacements chosen. The specimen, the noise, or the
law? A twin of the test answers: finite elements on the points of the measurement, the measured
displacements imposed at the three held ends, a law that is known, and a sheet thicker at the
bottom than at the top. Its displacements with noise are read as those of the test.

* From a sheet of Mooney and Rivlin's law, its parameters come back, if the taper of the thickness
  is looked for with them: the test holds this law.
* From a sheet of Yeoh's law with the softening of the adhesive, a fit of Mooney and Rivlin's
  gives a negative ``c10`` and a large ``c01``, as the authors found: there it is the law that is
  not the right one, and the balance left says so.

    python examples/polyurethane_twin.py adhesive            # a minute; downloads 125 MB
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from morphogen.behaviours import FieldTest, HyperelasticSheet, identify_fields
from morphogen.validation import (
    T_SPECIMEN,
    fetch_polyurethane_fields,
    polyurethane_field_test,
)

PIXEL, THICKNESS = T_SPECIMEN["pixel"], T_SPECIMEN["thickness"]  # mm
EVERY = 2  # an element over two spacings of the points
TAPER = (-0.05, -0.26)  # the changes of the thickness from the middle to the edge
NOISE = 0.03  # pixel
STEPS = range(4, 64, 6)  # the images
TRUTHS = {
    "Mooney-Rivlin": HyperelasticSheet({"c10": 2.0, "c01": 1.0}),
    "Yeoh": HyperelasticSheet({"c10": 2.52, "c20": -2.9, "c30": 2.3}),
}
STARTS = {
    "Mooney-Rivlin": HyperelasticSheet({"c10": 1.0, "c01": 1.0}),
    "Yeoh": HyperelasticSheet({"c10": 2.0, "c20": 0.01, "c30": 0.01}),
}


class Twin:
    """The T as square elements of four nodes on the points of the measurement, plane stress."""

    def __init__(self, directory):
        up = np.array([1.0, -1.0])
        with h5py.File(Path(directory) / "TPS_2.hdf5", "r") as file:
            nodes = file["region/nodes"][:, :2]
            moves = [file[f"output/u/{k:05d}"][:, :2] * up * PIXEL for k in STEPS]
        cell = np.rint((nodes - nodes.min(axis=0)) / T_SPECIMEN["spacing"]).astype(int)
        kept = np.flatnonzero((cell % EVERY == 0).all(axis=1))
        cell = cell[kept] // EVERY
        table = np.full(cell.max(axis=0) + 2, -1)
        table[tuple(cell.T)] = np.arange(len(cell))
        # the rows of an image count downwards: the corners turn counter-clockwise
        corners = (table[:-1, :-1], table[:-1, 1:], table[1:, 1:], table[1:, :-1])
        quads = np.stack(corners, axis=-1).reshape(-1, 4)
        quads = quads[(quads >= 0).all(axis=1)]
        used = np.unique(quads)
        self.quads = np.searchsorted(used, quads)
        self.points = nodes[kept][used] * up * PIXEL
        self.moves = np.array([m[kept][used] for m in moves])
        self.size = T_SPECIMEN["spacing"] * EVERY * PIXEL
        low, high = self.points.min(axis=0), self.points.max(axis=0)
        x, y = self.points.T
        near = 0.6 * self.size
        self.top = y > high[1] - near
        held = self.top | (y < low[1] + near) | (x < low[0] + near)
        self.free = np.flatnonzero(~np.repeat(held, 2))
        self.fixed = np.flatnonzero(np.repeat(held, 2))
        place = (self.points[self.quads].mean(axis=1) - (low + high) / 2) / ((high - low) / 2)
        weight = 1.0 + place @ np.array(TAPER)
        volume = 0.25 * self.size**2 * THICKNESS * weight / weight.mean()
        g, slopes = 1.0 / np.sqrt(3.0), []
        a, b = np.array([-1, -1, 1, 1]), np.array([1, -1, -1, 1])
        for r in (-g, g):
            for s in (-g, g):
                slopes.append(np.stack([a * (1 + b * s), b * (1 + a * r)]) / (2 * self.size))
        self.volume = np.tile(volume, 4)
        dofs = np.stack([2 * self.quads, 2 * self.quads + 1], axis=-1)  # element, node, i
        rows, cols, vals = [], [], []
        count = len(self.quads)
        for q, slope in enumerate(slopes):
            at = q * count + np.arange(count)
            for n in range(4):
                for i in range(2):
                    for j in range(2):
                        rows.append(4 * at + 2 * i + j)
                        cols.append(dofs[:, n, i])
                        vals.append(np.full(count, slope[j, n]))
        self.B = sparse.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(16 * count, 2 * len(self.points)),
        )

    def forces(self, law, u):
        """The nodal forces and their stiffness."""
        F = np.eye(2) + (self.B @ u).reshape(-1, 2, 2)
        stress = lambda F: law.piola(F[None], derivatives=False)[0][0].reshape(-1, 4)  # noqa: E731
        P = stress(F)
        D = np.empty((len(F), 4, 4))
        for m in range(4):
            step = np.zeros((2, 2))
            step.flat[m] = 1e-6
            D[:, :, m] = (stress(F + step) - P) / 1e-6 * self.volume[:, None]
        at = np.arange(4 * len(F)).reshape(-1, 4)
        inner = sparse.csr_matrix(
            (D.ravel(), (np.repeat(at, 4, axis=1).ravel(), np.tile(at, (1, 4)).ravel()))
        )
        return self.B.T @ (P * self.volume[:, None]).ravel(), (self.B.T @ inner @ self.B).tocsr()

    def pull(self, law):
        """The displacements at each image and the force at the top."""
        u, before = np.zeros(2 * len(self.points)), np.zeros(2 * len(self.points))
        moves, pulls = [], []
        for target in self.moves:
            target = target.ravel()
            step = np.zeros_like(u)
            step[self.fixed] = (target - before)[self.fixed]
            for _ in range(25):
                f, K = self.forces(law, u)
                rest = f[self.free] + (K @ step)[self.free]
                if np.abs(rest).max() < 1e-7 * np.abs(f).max():
                    break
                solve = splu(K[self.free][:, self.free].tocsc()).solve
                step[self.free] = -solve(rest)
                u, step = u + step, np.zeros_like(u)
            else:
                raise RuntimeError("no equilibrium")
            before = target
            moves.append(u.reshape(-1, 2).copy())
            pulls.append(f.reshape(-1, 2)[self.top, 1].sum())
        return np.array(moves), np.array(pulls)


def report(name, test):
    """The two laws fitted to a test, the sheet taken as even, then with its taper."""
    for law, start in STARTS.items():
        for taper in (False, True):
            fit = identify_fields(start, test, fields="mesh", taper=taper)
            values = ", ".join(f"{k} {v:.2f}" for k, v in fit.by_name.items())
            print(f"{name:20s} {law:14s} {values:58s} force {100 * fit.force_error():4.1f} %, "
                  f"balance left {100 * fit.balance_error():4.1f} %", flush=True)  # fmt: skip


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("directory", help="the folder of the files of the record")
    args = parser.parse_args()
    fetch_polyurethane_fields(args.directory)
    twin = Twin(args.directory)
    print(f"{len(twin.points)} nodes; taper {TAPER}, noise {NOISE} pixel; "
          + "; ".join(f"{k}: {v.coefficients}" for k, v in TRUTHS.items()))  # fmt: skip
    rng = np.random.default_rng(1)
    for name, law in TRUTHS.items():
        moves, pulls = twin.pull(law)
        moves += rng.normal(0.0, NOISE * PIXEL, moves.shape)
        test = FieldTest.from_displacements(
            twin.points, moves, pulls, twin.size**2, THICKNESS, window=60 * PIXEL, axis=1,
            held=(True, False),
        )  # fmt: skip
        report(f"twin, {name}", test)
    report("the specimen", polyurethane_field_test(args.directory, every=6))


if __name__ == "__main__":
    main()
