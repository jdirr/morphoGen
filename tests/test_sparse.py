"""The sparse factors of symmetric, or Hermitian, positive definite matrices
(morphogen._sparse): their pivots on the diagonal, where partial pivoting fills the factors
of a frame in (struts curved, or short in the unit of length); partial pivoting again when
a column vanishes, and singular matrices still refused, with the message of the frames."""

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from morphogen._sparse import spd_lu
from morphogen.lattices import BeamModel, lattice_structure
from morphogen.lattices.analysis import _factorize

STEEL = {"young": 200.0, "poisson": 0.3, "density": 8.0e-6}


def _curved_column():
    """The stiffness of a column of two cells of curved struts (eight segments each), its
    base clamped: the rotations of the nodes along the struts, whose couplings with the
    translations outweigh their diagonal."""
    s = lattice_structure((1, 1, 2), 1.0, ({"cell": "octet", "curvature": 0.1},), 0.04)
    model = BeamModel.from_structure(s, STEEL)
    k = model.stiffness()
    used = np.zeros(model.n_nodes, dtype=bool)
    used[model.struts.ravel()] = True
    held = np.isclose(s.nodes[:, 2], s.nodes[:, 2].min())
    free = np.flatnonzero(np.repeat(used & ~held, 6))
    return k[free][:, free].tocsc()


def test_the_pivots_of_a_frame_stay_on_the_diagonal():
    k = _curved_column()
    lu = spd_lu(k)
    assert np.array_equal(lu.perm_r, lu.perm_c)
    partial = spla.splu(k, permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True})
    assert not np.array_equal(partial.perm_r, partial.perm_c)
    assert lu.nnz < 0.2 * partial.nnz  # (eight times fewer entries here)
    b = np.random.default_rng(0).standard_normal(k.shape[0])
    x = lu.solve(b)
    assert np.linalg.norm(k @ x - b) < 1e-12 * np.linalg.norm(b)
    np.testing.assert_allclose(x, partial.solve(b), rtol=0, atol=1e-10 * np.abs(x).max())


def test_the_factors_of_a_frame_keep_its_diagonal_at_any_unit_of_length():
    """The sparse LU factors of a stiffness keep their pivots on its diagonal, so their fill
    does not depend on the unit of length: SuperLU's partial pivoting took the couplings of
    the translations and rotations of the nodes as pivots once the struts were short in that
    unit (cells of 10 mm in metres: five times the fill, twenty times the time)."""
    fills = []
    for size in (1.0, 0.01):
        s = lattice_structure((3, 3, 4), size, ("octet",), 0.04 * size)
        k = BeamModel.from_structure(s, STEEL).stiffness()
        free = np.arange(6, k.shape[0])  # the first node clamped
        kff = k[free][:, free].tocsr()
        lu = spd_lu(kff)
        b = np.random.default_rng(0).standard_normal(kff.shape[0])
        x = lu.solve(b)
        scale = abs(kff).sum(axis=1).max() * np.abs(x).max() + np.abs(b).max()
        assert np.abs(kff @ x - b).max() < 1e-13 * scale
        fills.append(lu.nnz)
    assert fills[0] == fills[1]


def test_hermitian_matrices():
    n = 60
    off = np.full(n - 1, 1.0 + 0.5j)
    a = sp.diags([off.conj(), np.full(n, 4.0), off], [-1, 0, 1], format="csc")
    lu = spd_lu(a)
    assert np.array_equal(lu.perm_r, lu.perm_c)
    f = np.exp(1j * np.arange(n))
    np.testing.assert_allclose(a @ lu.solve(f), f, rtol=0, atol=1e-13)


def test_partial_pivoting_when_a_column_vanishes(monkeypatch):
    calls = []
    splu = spla.splu

    def factors(a, **options):
        calls.append(options.get("permc_spec"))
        if options.get("diag_pivot_thresh") == 0.0:
            raise RuntimeError("Factor is exactly singular")
        return splu(a, **options)

    monkeypatch.setattr(spla, "splu", factors)
    a = sp.csc_matrix(np.array([[2.0, 1.0], [1.0, 3.0]]))
    np.testing.assert_allclose(a @ spd_lu(a).solve(np.array([1.0, 2.0])), [1.0, 2.0])
    assert calls == ["MMD_AT_PLUS_A", "COLAMD"]


def test_singular_matrices_are_refused():
    singular = sp.csc_matrix(np.ones((2, 2)))
    with pytest.raises(RuntimeError, match="singular"):
        spd_lu(singular)
    with pytest.raises(ValueError, match="a mechanism under these conditions: hold more"):
        _factorize(singular, "direct", 1e-10)
