"""The sparse factorizations shared by the package."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def spd_lu(matrix):
    """The sparse LU factors (SuperLU) of a symmetric, or Hermitian, positive definite
    matrix: the minimum degree ordering of ``A + Aᵀ`` and the pivots on the diagonal, those
    of its Cholesky factorization, stable without pivoting; partial pivoting again should a
    pivot vanish (a ``RuntimeError`` if the matrix is singular all the same).

    SuperLU's default partial pivoting takes a pivot off the diagonal wherever an entry of
    its column outweighs it, and gives up the symmetric ordering. On frames of beams the
    couplings of the translations and rotations of the nodes outweigh the rotations once the
    unit of length is small against the struts (cells of 10 mm in metres: five times the
    fill and twenty times the time), and the Hermitian stiffness of a plate cell under a
    Bloch wave took 1.5 times the fill."""
    a = sp.csc_matrix(matrix)
    try:
        return spla.splu(
            a, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True}
        )
    except RuntimeError:
        return spla.splu(a, permc_spec="COLAMD")


class SymmetricFactors:
    """The sparse LU factors (SuperLU) of a symmetric matrix that need not be definite, such
    as the tangent stiffness of a structure past an instability: the pivots taken on the
    diagonal as they come (``A = L D Lᵀ``), so that their signs count the negative
    eigenvalues (Sylvester's law of inertia), with one step of refinement of the solutions,
    and partial pivoting should these remain inaccurate. A ``RuntimeError`` if the matrix
    is singular."""

    def __init__(self, matrix):
        self.matrix = sp.csc_matrix(matrix)
        try:
            self._lu = spla.splu(
                self.matrix,
                permc_spec="MMD_AT_PLUS_A",
                diag_pivot_thresh=0.0,
                options={"SymmetricMode": True},
            )
        except RuntimeError:
            self._pivot()

    def _pivot(self) -> None:
        self._lu = spla.splu(self.matrix, permc_spec="COLAMD")

    def _refined(self, b):
        x = self._lu.solve(b)
        r = b - self.matrix @ x
        x = x + self._lu.solve(r)
        return x, float(np.linalg.norm(b - self.matrix @ x))

    def solve(self, b):
        """The solution of ``A x = b``."""
        b = np.asarray(b, dtype=float)
        x, left = self._refined(b)
        if not left <= 1e-6 * float(np.linalg.norm(b)):  # (NaN included)
            self._pivot()
            x, left = self._refined(b)
        return x

    @property
    def negative(self) -> int:
        """The number of negative eigenvalues of the matrix."""
        lu = self._lu
        if not np.array_equal(lu.perm_r, lu.perm_c):  # pivots off the diagonal: no inertia
            size = float(np.abs(self.matrix.diagonal()).max())
            shifted = self.matrix + sp.identity(self.matrix.shape[0], format="csc") * (1e-13 * size)
            lu = spla.splu(
                shifted,
                permc_spec="MMD_AT_PLUS_A",
                diag_pivot_thresh=0.0,
                options={"SymmetricMode": True},
            )
        return int(np.count_nonzero(lu.U.diagonal() < 0.0))
