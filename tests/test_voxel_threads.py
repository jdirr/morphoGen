"""The threads of the solvers on voxels: their parallel kernels run on the calling thread alone
while other processes keep the cores busy (:func:`morphogen.homogenization.amg.
_alone_when_crowded`), and give the same results to the bit for any number of threads."""

import math
import pickle

import numba
import numpy as np
import pytest
import scipy.sparse as sp
from numba.core.registry import CPUDispatcher

import morphogen as mg
from morphogen._jit import njit, prange
from morphogen.fracture import PhaseField, PhaseFieldProblem, phasefield
from morphogen.homogenization import Material, amg, coupled, fft, flow, kernels, solvers
from morphogen.homogenization.behaviours import Plasticity
from morphogen.homogenization.core import Loading
from morphogen.homogenization.fft_nonlinear import NonlinearFFTProblem
from morphogen.optimization import cell

#: The modules of the solvers on voxels that define parallel kernels
MODULES = (kernels, fft, coupled, flow, solvers, phasefield, cell)

#: What the last probe of the cores found (:data:`~morphogen.homogenization.amg._probe`), held
#: for the whole test: cores free, or crowded with a second of wait at each parallel region
FREE, CROWDED = [math.inf, False, 0.0], [math.inf, True, 1.0]


def guarded() -> dict:
    """The kernels that have the rule, by their name."""
    return {
        f"{module.__name__}.{name}": kernel
        for module in MODULES
        for name, kernel in vars(module).items()
        if isinstance(kernel, amg._Alone) and kernel.__module__ == module.__name__
    }


# -- the rule -------------------------------------------------------------------------------------


def test_every_parallel_kernel_of_the_voxels_has_the_rule():
    """A parallel kernel of these modules without it would make a loop of small calls ten to a
    hundred times slower beside other processes."""
    for module in MODULES:
        for name, kernel in vars(module).items():
            if (
                isinstance(kernel, CPUDispatcher)
                and kernel.__module__ == module.__name__
                and kernel.targetoptions.get("parallel")
            ):
                assert isinstance(kernel, amg._Alone), f"{module.__name__}.{name}"


@amg._alone_when_crowded
@njit(parallel=True)
def _seen(values, fails):
    """The number of threads of the parallel loop, at each value; raises if ``fails``."""
    out = np.zeros(values.size)
    for i in prange(values.size):
        out[i] = numba.get_num_threads()
    if fails:
        raise ValueError("asked to fail")
    return out


@njit
def _from_a_kernel(values):
    return _seen(values, False)


def test_short_calls_on_the_calling_thread_while_the_cores_are_crowded(
    several_threads, monkeypatch
):
    """One thread for a call whose work is shorter than the wait of a parallel region while the
    cores are crowded, all of them otherwise; the threads are given back after the call, also
    when the kernel raises; the calls of other compiled kernels are left as they are."""
    values = np.zeros(1000)

    def threads(probe) -> int:
        monkeypatch.setattr(amg, "_probe", list(probe))
        seen = np.unique(_seen(values, False))
        assert numba.get_num_threads() == several_threads and seen.size == 1
        return int(seen[0])

    assert threads(FREE) == several_threads
    assert threads(CROWDED) == 1
    with pytest.raises(ValueError, match="asked to fail"):
        _seen(values, True)
    assert numba.get_num_threads() == several_threads
    assert np.all(_from_a_kernel(values) == several_threads)
    # a call of more work than the wait keeps its threads: a millisecond per value, measured
    monkeypatch.setattr(_seen, "_seconds", 1e6, raising=False)
    monkeypatch.setattr(_seen, "_values", 1e9, raising=False)
    assert threads([math.inf, True, 0.9]) == several_threads
    assert threads([math.inf, True, 1.1]) == 1


def test_the_work_of_a_kernel_is_measured_on_its_calls(several_threads, monkeypatch):
    """The calls on the calling thread, but the first of each signature (the compilation), give
    the time per value that says whether the next ones are short."""

    @amg._alone_when_crowded
    @njit(parallel=True)
    def heavy(x, turns):
        out = np.empty(x.size)
        for i in prange(x.size):
            s = x[i]
            for k in range(turns):
                s = math.sin(s + k)
            out[i] = s
        return out

    monkeypatch.setattr(amg, "_probe", list(CROWDED))
    x = np.ones(200_000)
    first = heavy(x, 1)
    if several_threads > 1:
        assert (heavy._seconds, heavy._values) == (amg._Alone._seconds, amg._Alone._values)
    assert heavy(x, 60).size == first.size
    if several_threads > 1:  # (12 million sines: a tenth of a second)
        assert heavy._values == amg._Alone._values + x.size
        assert heavy._seconds > 0.01


def test_the_rule_leaves_the_kernel_what_it_is():
    """The kernel keeps its Python function, its name, its cache on disk and its pickle."""
    for name, kernel in guarded().items():
        assert name.endswith(kernel.__name__) and kernel.py_func.__name__ == kernel.__name__
        assert type(kernel._cache).__name__ == "_KernelCache"
        assert pickle.loads(pickle.dumps(kernel)) is kernel

    def plain(x):
        return x

    assert amg._alone_when_crowded(plain) is plain  # (NUMBA_DISABLE_JIT: no kernel)


# -- the same results for any number of threads ---------------------------------------------------
# (loose tolerances: a busy machine makes each parallel loop wait)

RNG = np.random.default_rng(7)
IMAGE = mg.VoxelImage((RNG.random((9, 7, 5)) < 0.4).astype(np.uint8), 0.25, periodic=True)
MATERIALS = {
    0: Material(young=70.0, poisson=0.33, conductivity=1.0, expansion=2e-5),
    1: Material(young=400.0, poisson=0.2, conductivity=30.0, expansion=5e-6),
}


def _strain(value: float) -> dict:
    """A path of one step to a strain whose components all have this value."""
    names = ("11", "22", "33", "23", "31", "12")
    return {"times": [0, 1], "strain": {name: [0, value] for name in names}}


def _linear():
    """Conduction and thermoelasticity, their fields."""
    heat = fft.FFTThermalProblem(IMAGE, MATERIALS, tol=1e-3)
    heat.solve(Loading("gradient", (1, 2, 3)), fields=True)
    solid = fft.FFTElasticProblem(IMAGE, MATERIALS, tol=1e-3)
    load = Loading.strain((1e-3, 0, 2e-3, 0, 1e-3, 0), temperature=20.0)
    solid.solve(load, fields=True)


def _path():
    """An elastoplastic step in finite strains, with its fields."""
    law = Plasticity(yield_stress=0.2, hardening=10.0)
    materials = {**MATERIALS, 0: Material(young=70.0, poisson=0.33, plasticity=law)}
    problem = NonlinearFFTProblem(IMAGE, materials, kinematics="finite", tol=1e-2, newton_tol=1e-2)
    problem.run(_strain(0.004), fields=[1.0])


def _gmres():
    """A system that is not symmetric, long enough for the sums by blocks, with restarts."""
    n = 2 * solvers._PARALLEL
    diagonals = [RNG.uniform(1.5, 4.0, n), RNG.normal(size=n - 1), RNG.normal(size=n - 40) / 2]
    a = sp.diags(diagonals, [0, 1, -40], format="csr")
    solvers.gmres(lambda v: a @ v, np.copy, RNG.normal(size=n), 1e-8, 20, restart=8, deflate=3)


def _coupled():
    """A piezoelectric composite and its fields."""
    polymer = Material(young=4.0, poisson=0.35, permittivity=4.0)
    charges = {"piezoelectric": {"e31": -4.4, "e33": 18.6, "e15": 11.6}}
    ceramic = Material(young=60.0, poisson=0.3, permittivity=11.0, coupling=charges)
    problem = coupled.coupled_problem(IMAGE, {0: polymer, 1: ceramic}, "piezoelectric", tol=1e-2)
    problem.solve(np.eye(9)[2], fields=True)


def _flow():
    """The flow through the pores, far from its steady state."""
    flow.stokes_flow(IMAGE, [1, 2, 0], pores=0, max_steps=50, fields=True)


def _phase_field():
    """Damage in the matrix of a composite."""
    law = PhaseField({0: 0.01}, 0.5, split="spectral")
    PhaseFieldProblem(IMAGE, MATERIALS, law, tol=1e-2, max_staggered=3).run(_strain(0.05))


def _cell():
    """The first column of the stiffness of a cell of densities, and its energies."""
    problem = cell.PeriodicCell(IMAGE.shape, material=MATERIALS[0], cases=[0], tol=1e-3)
    problem.solve(0.05 + RNG.random(IMAGE.shape))


CASES = (_linear, _path, _gmres, _coupled, _flow, _phase_field, _cell)


def test_the_same_results_for_any_number_of_threads(several_threads, monkeypatch):
    """Each call that the solvers make of the kernels that have the rule, with one thread and
    with four (or as many as Numba has): what it returns and what it writes in its arguments
    are the same to the bit. A kernel that has the rule without a case here fails this test."""
    called = set()
    call = amg._Alone.__call__

    def values(result) -> list:
        return [np.asarray(a) for a in (result if isinstance(result, tuple) else (result,))]

    def twice(kernel, *args):
        called.add(kernel)
        copies = [a.copy(order="K") if isinstance(a, np.ndarray) else a for a in args]
        numba.set_num_threads(1)
        alone = [*copies, *values(call(kernel, *copies))]
        numba.set_num_threads(min(4, numba.config.NUMBA_NUM_THREADS))
        result = call(kernel, *args)
        for a, b in zip(alone, [*args, *values(result)], strict=True):
            if isinstance(a, np.ndarray) and a.dtype != object:  # (object: it returns nothing)
                assert a.shape == b.shape and a.tobytes() == b.tobytes(), kernel.__name__
        return result

    monkeypatch.setattr(amg._Alone, "__call__", twice)
    monkeypatch.setattr(amg, "_probe", list(FREE))  # (the threads asked for, on a busy machine too)
    for case in CASES:
        case()
    missing = [name for name, kernel in guarded().items() if kernel not in called]
    assert not missing, f"kernels without a case: {missing}"
