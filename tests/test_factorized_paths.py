"""The nonlinear paths of a voxel image with the factorized preconditioner: the solutions of the
Fourier one, in far fewer iterations on a slender phase in much void."""

import numpy as np
import pytest

from morphogen.homogenization import Material
from morphogen.homogenization.behaviours import Plasticity
from morphogen.homogenization.fft_nonlinear import NonlinearFFTProblem
from morphogen.homogenization.paths import LoadingPath
from morphogen.image import VoxelImage

STEEL = Material(200e3, 0.3, plasticity=Plasticity(250.0, hardening=2000.0))
PATH = LoadingPath((0.0, 0.5, 1.0), ((0,) * 6, (0, 0, 0.002, 0, 0, 0), (0, 0, 0.006, 0, 0, 0)),
                   (False, False, True, False, False, False), increments=(2,))  # fmt: skip


def _frame(n=12, thick=2):
    axis = np.arange(n) < thick
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    solid = (x & y) | (y & z) | (x & z)  # the edges of a cube
    return VoxelImage(solid.astype(np.uint8), spacing=(1.0 / n,) * 3, periodic=True)


@pytest.mark.parametrize("kinematics", ["small", "finite"])
def test_the_same_solution_in_fewer_iterations(kinematics):
    got = {}
    for name in ("fourier", "factorized"):
        problem = NonlinearFFTProblem(_frame(), {0: Material(void=True), 1: STEEL}, tol=1e-8,
                                      kinematics=kinematics, preconditioner=name)  # fmt: skip
        got[name] = problem.run(PATH)
    a, b = got["fourier"], got["factorized"]
    np.testing.assert_allclose(b.stress, a.stress, atol=2e-5 * abs(a.stress).max())
    np.testing.assert_allclose(b.plastic, a.plastic, rtol=1e-4, atol=1e-9)
    assert a.plastic[-1] > 1e-4
    assert b.info["linear_iterations"] < a.info["linear_iterations"]


def test_an_elastic_path_takes_a_direct_solve():
    """Without plastic flow the factorized matrix is that of the equilibrium: two or three
    iterations a solve, where the reference medium takes tens of them."""
    found = {}
    for name in ("fourier", "factorized"):
        problem = NonlinearFFTProblem(_frame(), {0: Material(void=True), 1: STEEL}, tol=1e-8,
                                      integration="full", preconditioner=name)  # fmt: skip
        path = LoadingPath((0.0, 1.0), ((0,) * 6, (0, 0, 1e-5, 0, 0, 0)),
                           (False, False, True, False, False, False), increments=(1,))  # fmt: skip
        result = problem.run(path)
        found[name] = result.stress[-1, 2], result.info["linear_iterations"]
    assert found["factorized"][0] == pytest.approx(found["fourier"][0], rel=1e-6)
    assert found["factorized"][1] <= 10 < found["fourier"][1] / 5


def test_a_part_that_floats():
    data = _frame().data.copy()
    data[6:8, 6:8, 6:8] = 1  # held by nothing
    materials = {0: Material(void=True), 1: STEEL}
    runs = [NonlinearFFTProblem(_frame().with_data(d), materials, preconditioner="factorized",
                                tol=1e-8).run(PATH) for d in (data, _frame().data)]  # fmt: skip
    np.testing.assert_allclose(runs[0].stress, runs[1].stress, atol=1e-4)


def test_what_it_refuses():
    materials = {0: Material(void=True), 1: STEEL}
    with pytest.raises(ValueError, match="preconditioner"):
        NonlinearFFTProblem(_frame(), materials, preconditioner="multigrid")
    with pytest.raises(ValueError, match="Newton"):
        NonlinearFFTProblem(_frame(), materials, preconditioner="factorized", scheme="fixed_point")
