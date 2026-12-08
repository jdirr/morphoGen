"""The sparse factorizations shared by the package."""

from __future__ import annotations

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
