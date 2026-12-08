"""Sparse factorizations shared by the package: the LU factors of a symmetric, or Hermitian,
positive definite matrix, their pivots on its diagonal."""

from __future__ import annotations

import scipy.sparse as sp
import scipy.sparse.linalg as spla


def definite_lu(matrix) -> spla.SuperLU:
    """The sparse LU factors (SuperLU) of a symmetric, or Hermitian, positive definite
    matrix: the minimum degree ordering of ``A + Aᵀ`` and its pivots on the diagonal, those
    of its Cholesky factorization, stable without pivoting, which keep that ordering
    (SuperLU's partial pivoting takes the largest entry of each column instead, as the
    couplings with the translations in the columns of the rotations of a frame, and fills
    the factors in: 125 times the entries on struts of eight segments). A pivot of zero is
    replaced by the largest entry below it; should a whole column vanish (``RuntimeError``:
    the matrix exactly singular in that order), the factors of partial pivoting in the
    column ordering COLAMD, whose own ``RuntimeError`` is raised."""
    a = sp.csc_matrix(matrix)
    try:
        return spla.splu(
            a, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True}
        )
    except RuntimeError:
        return spla.splu(a, permc_spec="COLAMD")
