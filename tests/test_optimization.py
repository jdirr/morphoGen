"""Topology optimization of periodic cells (inverse homogenization with the FFT solver)."""

import itertools
import json
import warnings

import numpy as np
import pytest
import yaml
from scipy.optimize import minimize

import morphogen as mg
from helpers import backus
from morphogen import cli
from morphogen.config import ConfigError
from morphogen.homogenization import Material
from morphogen.homogenization.elements import isotropic_stiffness
from morphogen.homogenization.materials import lame
from morphogen.optimization import (
    MMA,
    CellDesign,
    CellOptimization,
    DensityFilter,
    PeriodicCell,
    Symmetry,
    conductivity_bounds,
    count_hinges,
    initial_density,
    load_optimization_config,
    run_optimization,
    tensor_properties,
)
from morphogen.optimization.filters import heaviside, heaviside_derivative
from morphogen.optimization.tobs import binary_step, relaxed_changes, settled

STEEL = Material(young=1.0, poisson=0.3, conductivity=1.0)


def _hs_bulk_2d(f, material=STEEL):
    """Hashin-Shtrikman upper bound of the plane-strain bulk modulus, solid and voids."""
    lam, mu = material.lame
    k = lam + mu
    return k * mu * f / ((1 - f) * k + mu)


# -- graded cells --------------------------------------------------------------------------


def test_cell_of_a_laminate():
    n = 8
    s = np.ones((3, 2, n))
    s[:, :, n // 2 :] = 0.1
    cell = PeriodicCell(s.shape, material=STEEL, tol=1e-12)
    c, _ = cell.solve(s)
    lam, mu = lame(1.0, 0.3)
    d = isotropic_stiffness(lam, mu)
    np.testing.assert_allclose(c, backus([d, 0.1 * d], [0.5, 0.5]), atol=1e-10)
    th = PeriodicCell(s.shape, physics="thermal", material=STEEL, tol=1e-12)
    k, _ = th.solve(s)
    np.testing.assert_allclose(np.diag(k), [0.55, 0.55, 1.0 / (0.5 / 1.0 + 0.5 / 0.1)])


@pytest.mark.parametrize("physics", ["elastic", "thermal"])
def test_sensitivities_match_finite_differences(physics):
    rng = np.random.default_rng(0)
    shape = (5, 4, 3)
    s = 0.05 + rng.random(shape).ravel()
    cell = PeriodicCell(shape, physics=physics, material=STEEL, tol=1e-13)
    c, energies = cell.solve(s)
    pairs = [(0, 0), (0, 1), (3, 3), (2, 5)] if physics == "elastic" else [(0, 0), (1, 2)]
    for i, j in pairs:
        d = cell.derivative(energies, i, j)
        for e in (0, 17, 41):
            step = np.zeros_like(s)
            step[e] = 1e-6
            hi, _ = PeriodicCell(shape, physics=physics, material=STEEL, tol=1e-13).solve(s + step)
            lo, _ = PeriodicCell(shape, physics=physics, material=STEEL, tol=1e-13).solve(s - step)
            assert d[e] == pytest.approx((hi[i, j] - lo[i, j]) / 2e-6, rel=1e-6, abs=1e-12)
    # the tensor is the scale-weighted mean of the energies
    assert c[0, 0] == pytest.approx(s @ cell.derivative(energies, 0, 0))


def test_cell_options():
    cell = PeriodicCell((4, 4, 1), material=STEEL, cases=[0, 1])
    c, _ = cell.solve(np.ones(16))
    assert np.isnan(c[5, 5]) and c[0, 0] == pytest.approx(STEEL.lame[0] + 2 * STEEL.lame[1])
    with pytest.raises(ValueError, match="scale"):
        cell.solve(np.ones(3))
    with pytest.raises(ValueError, match="conductivity"):
        PeriodicCell((2, 2, 2), physics="thermal", material=Material(young=1.0, poisson=0.3))


# -- filters, projection, symmetry ---------------------------------------------------------


def test_filters_and_symmetry():
    rng = np.random.default_rng(1)
    for shape in ((12, 10, 8), (16, 16, 1)):
        f = DensityFilter(shape, 2.5)
        a, b = rng.random(shape), rng.random(shape)
        assert f(a).mean() == pytest.approx(a.mean())
        assert np.sum(f(a) * b) == pytest.approx(np.sum(a * f.transpose(b)))
        assert np.ptp(f(a)) < np.ptp(a)
    assert np.array_equal(
        DensityFilter((4, 4, 4), 0.5)(np.eye(4)[:, :, None] * np.ones(4)),
        np.eye(4)[:, :, None] * np.ones(4),
    )
    x = np.linspace(0, 1, 11)
    assert heaviside(0.0, 8.0) == pytest.approx(0.0) and heaviside(1.0, 8.0) == pytest.approx(1.0)
    fd = (heaviside(x + 1e-7, 8.0) - heaviside(x - 1e-7, 8.0)) / 2e-7
    np.testing.assert_allclose(heaviside_derivative(x, 8.0), fd, rtol=1e-6)
    for kind, shape in (("orthotropic", (6, 5, 4)), ("cubic", (6, 6, 6)), ("cubic", (8, 8, 1))):
        sym = Symmetry(shape, kind)
        a, b = rng.random(shape), rng.random(shape)
        pa = sym(a)
        np.testing.assert_allclose(sym(pa), pa)  # idempotent
        assert np.sum(pa * b) == pytest.approx(np.sum(a * sym(b)))  # self-adjoint
        np.testing.assert_allclose(pa, np.flip(pa, axis=0))
        if kind == "cubic":
            np.testing.assert_allclose(pa, np.swapaxes(pa, 0, 1))
    with pytest.raises(ValueError, match="cubic"):
        Symmetry((6, 4, 4), "cubic")


def test_mma_on_svanberg_toy_problem():
    centres = np.array([[5.0, 2.0, 1.0], [3.0, 4.0, 3.0]])

    def constraints(x):
        return ((x - centres) ** 2).sum(axis=1) - 9.0, 2.0 * (x - centres)

    x = np.array([4.0, 3.0, 2.0])
    opt = MMA(3, 2, 0.0, 5.0)
    for it in range(40):
        g, dg = constraints(x)
        x = opt.update(x, x @ x, 2 * x, g, dg)
        if it == 5:
            opt.reset()  # fresh asymptotes, as after a continuation step
    ref = minimize(
        lambda y: y @ y,
        [4, 3, 2],
        jac=lambda y: 2 * y,
        method="SLSQP",
        bounds=[(0, 5)] * 3,
        constraints=[
            {
                "type": "ineq",
                "fun": lambda y: -constraints(y)[0],
                "jac": lambda y: -constraints(y)[1],
            }
        ],
    )
    np.testing.assert_allclose(x, ref.x, atol=1e-5)
    np.testing.assert_allclose(x, [2.0175, 1.7800, 1.2375], atol=1e-4)  # Svanberg 2007
    x = np.array([4.0, 3.0, 2.0])
    part = MMA(3, 2, 0.0, 5.0)
    for it in range(40):
        g, dg = constraints(x)
        before = x
        x = part.update(x, x @ x, 2 * x, g, dg)
        if it == 5:
            part.reset(fresh=[True, False, False])  # the first variable afresh, the others not
        if it == 6:  # its asymptotes start again at half its range, the others' go on
            assert part.low[0] == pytest.approx(before[0] - 2.5)
            assert part.low[1] != pytest.approx(before[1] - 2.5)
    np.testing.assert_allclose(x, ref.x, atol=1e-5)
    with pytest.raises(ValueError, match="constraints"):
        MMA(2, 2, 0.0, 1.0)


# -- optimizations -------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["mma", "beso"])
def test_bulk_modulus_designs_reach_hashin_shtrikman(method):
    opt = CellOptimization(
        (32, 32, 1),
        0.5,
        method=method,
        filter_radius=1.5,
        projection=32.0 if method == "mma" else 0.0,
        iterations=300,
    )
    design = opt.run(np.random.default_rng(0))
    assert design.converged
    f = design.binary_fraction
    assert abs(f - 0.5) < 0.02 and abs(design.volume_fraction - 0.5) < 0.005
    kappa = design.properties()["bulk_modulus"]
    assert 0.9 * _hs_bulk_2d(f) < kappa <= _hs_bulk_2d(f)
    # black and white, without hinges: the moduli hold on a finer grid
    assert design.hinges == 0
    assert 0.85 * _hs_bulk_2d(f) < design.refined_properties(2)["bulk_modulus"] < 1.02 * kappa
    hist = design.history
    if method == "mma":  # BESO removes material as it goes
        assert hist["objective"][-1] < hist["objective"][0]
    # square symmetry of the design
    np.testing.assert_allclose(design.density, np.swapaxes(design.density, 0, 1), atol=1e-9)


def test_conductivity_by_hybrid_cellular_automaton_and_oc():
    hs = 0.4 / (2 - 0.4)  # 2D Hashin-Shtrikman upper bound, conductor and insulator
    for method in ("hca", "oc"):
        opt = CellOptimization(
            (32, 32, 1),
            0.4,
            objective="conductivity",
            method=method,
            iterations=100,
            filter_radius=1.5,
        )
        design = opt.run(np.random.default_rng(0))
        k = design.properties()["conductivity"]
        assert 0.92 * hs < k <= hs * (1 + 1e-6)
        assert abs(design.volume_fraction - 0.4) < 0.01


def test_auxetic_design():
    opt = CellOptimization(
        (32, 32, 1),
        0.35,
        objective="poisson_ratio",
        filter_radius=1.5,
        projection=8.0,
        iterations=150,
    )
    design = opt.run(np.random.default_rng(0))
    props = design.properties()
    assert props["poisson_12"] < -0.3
    assert design.binary_tensor[0, 0] > 0.5 * opt.min_stiffness
    with pytest.raises(ValueError, match="mma"):
        CellOptimization((8, 8, 1), 0.3, objective="poisson_ratio", method="oc")


@pytest.mark.parametrize("method, name, wrong", [
    ("mma", "voxel_size", (0.0, -1.0, np.nan, np.inf)), ("mma", "move", (0.0, -0.2, np.nan)),
    ("mma", "filter_radius", (-1.0, np.nan, np.inf)), ("oc", "tolerance", (0.2, np.nan, np.inf)),
    ("mma", "penalty", (0.5, np.nan, np.inf)), ("mma", "projection", (-1.0, np.nan)),
    ("tobs", "iterations", (-1, 2.5)), ("beso", "solver_tol", (0.0, 1.0, np.nan)),
    ("beso", "evolution_rate", (0.0, 1.5, np.nan)), ("tobs", "flip_limit", (0.0, 1.5, np.nan)),
    ("tobs", "relaxation", (0.0, 1.5, np.nan)), ("tobs", "window", (0, 2.5)),
    ("tobs", "tolerance", (np.nan,)),
])  # fmt: skip
def test_numbers_that_mean_nothing(method, name, wrong):
    """Refused by their name when the design is set, not used: voxels of a negative size gave a
    wrong design without a word, a tolerance of the move or more the start for a design."""
    for value in wrong:
        with pytest.raises(ValueError, match=f"^{name}: "):
            CellOptimization((8, 8, 1), 0.5, method=method, **{name: value})
    for shape in ((8.5, 8, 1), (8, 8), 8, (0, 8, 1)):
        with pytest.raises(ValueError, match=r"^shape: "):
            CellOptimization(shape, 0.5, method=method)


@pytest.mark.parametrize("method", ["mma", "oc", "hca", "beso", "tobs"])
def test_without_iterations_the_start_is_evaluated(method):
    """Its tensor, its objective and its black-and-white cell, for a comparison with the design;
    the numbers of the options of the other methods are not looked at."""
    others = {"move": 0.0} if method in ("beso", "tobs") else {"evolution_rate": 0.0}
    d = CellOptimization((12, 12, 1), 0.4, method=method, iterations=0, **others).run()
    assert (d.iterations, d.converged) == (0, False) and d.history["objective"] == []
    assert d.objective == pytest.approx(-np.mean(d.tensor[:2, :2])) and d.objective < 0
    assert 0.0 < -d.objective < 0.4 and np.all(np.linalg.eigvalsh(d.binary_tensor) > 0)


def test_a_move_below_the_tolerance():
    """The iterations end on changes below the move: a move of 0.01 gave the start for a design,
    converged in one iteration."""
    start, short, whole = (
        CellOptimization((16, 16, 1), 0.4, filter_radius=1.5, **options).run()
        for options in ({"iterations": 0}, {"move": 0.01, "iterations": 60}, {})
    )
    assert short.iterations == 60 and not short.converged and whole.converged
    assert whole.objective < 0.9 * start.objective and short.objective < 0.8 * start.objective


def test_a_design_that_misses_what_was_asked_says_so():
    """A stiffness out of reach, and the last path cut along an axis whose conductivity is
    aimed at."""
    stiff = {"objective": "poisson_ratio", "min_stiffness": 0.9}
    with pytest.warns(UserWarning, match=r"misses min_stiffness \(0.9\) by \d\d %"):
        d = CellOptimization((12, 12, 1), 0.4, iterations=20, **stiff).run()
    assert 0.5 < d.history["constraint"][-1] < 1.0
    target = {"objective": "target_conductivity", "target": [0.3, 0.1]}
    cell = {"symmetry": "orthotropic", "filter_radius": 2.0, "iterations": 60}
    with pytest.warns(UserWarning, match="no path along x nor y"):
        d = CellOptimization((16, 16, 1), 0.4, method="tobs", **target, **cell).run()
    assert np.diag(d.binary_tensor)[:2] == pytest.approx([0.0, 0.0], abs=1e-9)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        d = CellOptimization((16, 16, 1), 0.4, **target, **cell).run()
    assert d.objective < 0.05 and np.diag(d.binary_tensor)[:2].min() > 0.05


def test_target_tensor():
    target = np.full((6, 6), np.nan)
    target[np.ix_([0, 1], [0, 1])] = [[0.30, 0.05], [0.05, 0.30]]  # an anisotropic goal
    opt = CellOptimization(
        (24, 24, 1),
        0.5,
        objective="target",
        target=target,
        symmetry="orthotropic",
        filter_radius=1.5,
        iterations=60,
    )
    design = opt.run(np.random.default_rng(0))
    assert design.history["objective"][-1] < 0.2 * design.history["objective"][0]
    assert opt.cases == [0, 1]
    with pytest.raises(ValueError, match="target"):
        CellOptimization((8, 8, 1), 0.3, objective="target")


def test_target_of_a_shear_stiffness():
    """A target may be any entry of the tensor: here the stiffness in shear alone."""
    target = np.full((6, 6), np.nan)
    target[5, 5] = 0.08
    opt = CellOptimization((12, 12, 1), 0.4, objective="target", target=target,
                           symmetry="orthotropic", filter_radius=1.5, iterations=40)  # fmt: skip
    design = opt.run(np.random.default_rng(0))
    assert opt.cases == [5] and np.isclose(design.tensor[5, 5], 0.08, rtol=0.25)
    assert design.history["objective"][-1] < 0.1 * design.history["objective"][0]


def test_a_target_is_a_symmetric_tensor():
    """An entry beside the diagonal counts whichever side it is given on, and on both; what is
    no stiffness, and what the symmetry of the design makes zero, is told."""

    def cell(target, symmetry="none", objective="target", **options):
        return CellOptimization((8, 8, 1), 0.4, objective=objective, target=target,
                                symmetry=symmetry, **options)  # fmt: skip

    scales = np.random.default_rng(0).uniform(0.2, 1.0, (8, 8, 1))
    found = []
    for sides in ([(0, 1)], [(1, 0)], [(0, 1), (1, 0)]):
        target = np.full((6, 6), np.nan)
        for side in sides:
            target[side] = 0.05
        opt = cell(target)
        assert opt.cases == [0, 1]
        solver = PeriodicCell(opt.shape, (opt.voxel_size,) * 3, cases=opt.cases, tol=1e-10,
                              material=opt.material)  # fmt: skip

        def misfit(s, opt=opt, solver=solver):
            tensor, energies = solver.solve(s)
            return opt.objective_value(tensor, solver, energies, 1)[:2]

        value, slope = misfit(scales)
        found.append((value, *slope))
        ahead, behind = scales.copy(), scales.copy()
        ahead[3, 4, 0] += 1e-6
        behind[3, 4, 0] -= 1e-6
        change = (misfit(ahead)[0] - misfit(behind)[0]) / 2e-6
        assert slope.reshape(opt.shape)[3, 4, 0] == pytest.approx(change, rel=1e-5)
    np.testing.assert_allclose(found[1:], [found[0]] * 2, rtol=1e-9)
    target = np.full((6, 6), np.nan)
    with pytest.raises(ValueError, match="one entry at least"):
        cell(target)
    target[0, 1], target[1, 0] = 0.05, 0.08
    with pytest.raises(ValueError, match="symmetric"):
        cell(target)
    target[1, 0] = 0.05
    target[0, 5] = 0.02  # (between a stretch and a shear: zero with mirror planes)
    with pytest.warns(UserWarning, match="orthotropic symmetry make C16 zero"):
        cell(target, "orthotropic")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cell(target)
    # each entry given on a side of its own, among others: the tensor given whole
    entries = {(0, 0): 0.3, (0, 1): 0.05, (1, 1): 0.3, (1, 5): 0.01, (5, 5): 0.1}
    whole, scattered = np.full((6, 6), np.nan), np.full((6, 6), np.nan)
    for k, ((i, j), value) in enumerate(entries.items()):
        whole[i, j] = whole[j, i] = value
        scattered[(j, i) if k % 2 else (i, j)] = value
    listed = [[None if np.isnan(v) else float(v) for v in row] for row in scattered]
    for given in (whole, scattered, listed, scattered.ravel()):
        np.testing.assert_array_equal(cell(given).target, whole)
    # the stiffness of another cell: its round-off is no entry that is aimed at
    computed = np.where(np.isfinite(whole), whole, 3e-17)
    computed[1, 5] = computed[5, 1] = -2e-17
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cell(computed, "orthotropic")
    # one voxel thick, a cell is its own mirror: no shear across it with the rest
    whole[0, 4] = 0.02
    with pytest.warns(UserWarning, match="a planar cell has C15 zero whatever the design"):
        cell(whole)
    with pytest.warns(UserWarning) as told:
        cell(whole, "orthotropic")
    assert ["planar" in str(w.message) for w in told] == [True, False]
    assert "make C26 zero" in str(told[1].message)
    every, free = np.full((6, 6), 0.02), np.random.default_rng(0).uniform(0.1, 1.0, 36)
    for shape, zero in (((1, 6, 6), "C15, C16, C25, C26, C35, C36, C45, C46"),
                        ((6, 1, 6), "C14, C16, C24, C26, C34, C36, C45, C56"),
                        ((6, 6, 1), "C14, C15, C24, C25, C34, C35, C46, C56")):  # fmt: skip
        with pytest.warns(UserWarning, match=f"a planar cell has {zero} zero"):
            CellOptimization(shape, 0.4, objective="target", target=every, symmetry="none")
        tensor, _ = PeriodicCell(shape, (1.0,) * 3, tol=1e-9).solve(free.reshape(shape))
        found = [f"C{i + 1}{j + 1}" for i in range(6) for j in range(i, 6)
                 if abs(tensor[i, j]) < 1e-7 * tensor[0, 0]]  # fmt: skip
        assert ", ".join(found) == zero
    for wrong, message in (([0.3, 0.05], "a stiffness of 6 x 6 entries"),
                           (np.ones((3, 3)), "a stiffness of 6 x 6 entries"),
                           ("stiff", "target: expected numbers, got 'stiff'"),
                           ([[0.3, "x"]], "target: expected numbers")):  # fmt: skip
        with pytest.raises(ValueError, match=message):
            cell(wrong)
    with pytest.raises(ValueError, match="one conductivity at least"):
        cell([None, None], objective="target_conductivity")
    assert cell([None, None], objective="target_conductivity", max_conductivity=[None, 0.05])
    for given in ([[0.3, 0.05], [None, 0.3]], [[0.3, None], [0.05, 0.3]]):  # (on one side too)
        target = cell(given, objective="target_conductivity").target
        np.testing.assert_array_equal(target[:2, :2], [[0.3, 0.05], [0.05, 0.3]])
    # the round-off of the conductivity of another cell is not aimed at; an entry is
    near = np.array([[0.2, 1e-17], [1e-17, 0.2 + 1e-10]])
    for symmetry in ("none", "orthotropic", "cubic"):
        assert cell(near, objective="target_conductivity", symmetry=symmetry).reachable
    with pytest.raises(ValueError, match="need the symmetry 'none'"):
        cell(near + 1e-3, objective="target_conductivity", symmetry="orthotropic")


def test_conductivity_bounds():
    """The bounds of two-phase conductors (Lurie & Cherkaev 1984, Murat & Tartar 1985):
    the simple laminate lies on both, isotropic composites on the bound of Hashin and
    Shtrikman of their side, in the plane and in space."""
    f, low, high = 0.4, 1e-3, 1.0
    mean, harmonic = f * high + (1 - f) * low, 1.0 / (f / high + (1 - f) / low)
    for d in (2, 3):
        laminate = [mean] * (d - 1) + [harmonic]
        np.testing.assert_allclose(conductivity_bounds(laminate, f, low, high), 0.0, atol=1e-9)
        upper = high + (1 - f) / (1 / (low - high) + f / (d * high))  # Hashin-Shtrikman
        lower = low + f / (1 / (high - low) + (1 - f) / (d * low))
        assert conductivity_bounds([upper] * d, f, low, high)[1] == pytest.approx(0, abs=1e-9)
        assert conductivity_bounds([lower] * d, f, low, high)[0] == pytest.approx(0, abs=1e-9)
        assert max(conductivity_bounds([0.5 * (upper + lower)] * d, f, low, high)) < 0
    assert conductivity_bounds([0.39, 0.3], f, low, high)[1] > 0  # beyond the laminates
    assert conductivity_bounds([0.5, 0.1], f, low, high) == (np.inf, np.inf)  # above lambda+
    with pytest.raises(ValueError, match="principal"):
        conductivity_bounds([0.1], f, low, high)


def test_relative_target_errors():
    """With relative errors every entry of a target counts as much as any other: the misfit
    is the mean of the squares of the errors over the targets, its derivatives those of
    finite differences; the absolute misfit weighs a target of 0.01 next to 0.2 little."""
    rng = np.random.default_rng(0)
    target = [[0.2, 0.02, None], [0.02, 0.05, None], [None, None, 0.01]]
    opt = CellOptimization((8, 8, 8), 0.3, objective="target_conductivity", target=target,
                           symmetry="none", target_error="relative")  # fmt: skip
    absolute = CellOptimization((8, 8, 8), 0.3, objective="target_conductivity",
                                target=target, symmetry="none")  # fmt: skip
    assert opt.settings()["target_error"] == "relative"
    assert absolute.settings()["target_error"] == "absolute"
    cell = PeriodicCell(opt.shape, (opt.voxel_size,) * 3, physics="thermal",
                        material=opt.material, cases=opt.cases, tol=1e-10)  # fmt: skip
    s = 1e-3 + rng.random(opt.shape)
    tensor, energies = cell.solve(s)
    value, grad, _ = opt.objective_value(tensor, cell, energies, 1)
    t = opt.target
    entries = [(i, j) for i in range(3) for j in range(3) if np.isfinite(t[i, j])]
    expected = np.mean([((tensor[i, j] - t[i, j]) ** 2 / (t[i, i] * t[j, j])) for i, j in entries])
    assert value == pytest.approx(expected, rel=1e-12)
    for k in rng.choice(s.size, 3, replace=False):
        up, down = s.ravel().copy(), s.ravel().copy()
        up[k] += 1e-6
        down[k] -= 1e-6
        t_up, e_up = cell.solve(up.reshape(s.shape))
        t_down, e_down = cell.solve(down.reshape(s.shape))
        f_up = opt.objective_value(t_up, cell, e_up, 1)[0]
        f_down = opt.objective_value(t_down, cell, e_down, 1)[0]
        assert grad.ravel()[k] == pytest.approx((f_up - f_down) / 2e-6, rel=1e-5)
    w_abs, w_rel = absolute._target_weights(), opt._target_weights()
    assert w_abs[2, 2] == pytest.approx(w_abs[0, 0])  # the same weight whatever the target
    assert w_rel[2, 2] / w_rel[0, 0] == pytest.approx(400.0)  # (0.2 / 0.01)^2
    with pytest.raises(ValueError, match="target_error"):
        CellOptimization((8, 8, 8), 0.3, objective="target_conductivity", target=[0.2] * 3,
                         symmetry="none", target_error="squared")  # fmt: skip


def test_maximum_conductivities():
    """Conductivities bounded from above along some axes, constraints beside a target along
    another: the design reaches its target along x and stays below the maximum across."""
    opt = CellOptimization((32, 32, 1), 0.4, objective="target_conductivity",
                           target=[0.3, None], max_conductivity=[None, 0.05],
                           symmetry="orthotropic", filter_radius=2.0, projection=32.0,
                           iterations=200)  # fmt: skip
    assert opt.cases == [0, 1] and opt.extra_constraints() == 1
    design = opt.run(np.random.default_rng(0))
    p = design.properties()
    assert p["conductivity_x"] == pytest.approx(0.3, rel=0.06)
    assert p["conductivity_y"] <= 0.05 * 1.05
    assert design.settings["max_conductivity"] == [None, 0.05]
    for maxima, match in (([0.1], "2 conductivities"), ([None, -0.1], "positive"),
                          ([None, None], "one at least")):  # fmt: skip
        with pytest.raises(ValueError, match=match):
            CellOptimization((8, 8, 1), 0.4, objective="target_conductivity", target=[0.3, None],
                             symmetry="orthotropic", max_conductivity=maxima)  # fmt: skip
    with pytest.raises(ValueError, match="for the target_conductivity objective"):
        CellOptimization((8, 8, 1), 0.4, objective="conductivity", max_conductivity=[None, 0.1])


def test_relative_errors_of_soft_targets():
    """A soft entry of a stiffness counts as much as the stiff ones, below the stiffness that the
    void of the optimization has too (1e-3): the shear of thin walls, the stiffness across them.
    Round-off is no scale: a target of zero, or of 1e-17, has that of the others."""
    target = np.full((6, 6), np.nan)
    target[0, 0], target[1, 1], target[5, 5] = 0.1, 8e-4, 9e-4
    opt = CellOptimization((8, 8, 1), 0.2, objective="target", target=target,
                           symmetry="orthotropic", target_error="relative")  # fmt: skip
    weights = opt._target_weights()
    for i in (0, 1, 5):
        assert weights[i, i] == pytest.approx(1.0 / (3 * target[i, i] ** 2))
    for objective, block in (("target", 6), ("target_conductivity", 2)):
        for soft in (0.0, 1e-17):
            target = np.full((block, block), np.nan)
            target[0, 0], target[1, 1] = 0.1, soft
            opt = CellOptimization((8, 8, 1), 0.2, objective=objective, target=target,
                                   symmetry="orthotropic", target_error="relative")  # fmt: skip
            assert opt._target_weights()[1, 1] == pytest.approx(1.0 / (2 * 0.1**2))


def test_target_conductivity():
    """Anisotropic conductors: the thresholded designs reach the conductivities asked along
    the axes, also on a grid twice as fine; the targets that a symmetry forbids, that no
    cell reaches or that exceed the solid's are refused or told."""
    for target in ([0.30, 0.08], [0.25, 0.12]):
        opt = CellOptimization(
            (32, 32, 1),
            0.4,
            objective="target_conductivity",
            target=target,
            symmetry="orthotropic",
            filter_radius=2.0,
            projection=32.0,
            iterations=200,
        )
        assert opt.reachable and opt.physics == "thermal" and opt.cases == [0, 1]
        design = opt.run(np.random.default_rng(0))
        props, fine = design.properties(), design.refined_properties(2)
        for p in (props, fine):
            # a design thresholded on 32 x 32 pixels: rounding (another platform, another
            # BLAS) moves it by a few pixels, and its conductivities with them, the smaller
            # the more (the volume fraction changed by 1e-12 moves k_x by up to 2.5 % and k_y
            # by up to 12 %: the misfit is absolute, the smaller target weighs less in it)
            assert p["conductivity_x"] == pytest.approx(target[0], rel=0.06)
            assert p["conductivity_y"] == pytest.approx(target[1], rel=0.15)
        assert design.hinges == 0 and design.converged
        settings = design.settings
        assert settings["objective"] == "target_conductivity"
        assert settings["target"][0][0] == target[0] and settings["target"][0][1] is None
    with pytest.raises(ValueError, match="symmetry 'orthotropic' or 'none'"):
        CellOptimization((8, 8, 1), 0.4, objective="target_conductivity", target=[0.3, 0.1])
    with pytest.raises(ValueError, match="symmetry 'none'"):
        CellOptimization(
            (8, 8, 1),
            0.4,
            objective="target_conductivity",
            target=[[0.3, 0.05], [0.05, 0.1]],
            symmetry="orthotropic",
        )
    with pytest.raises(ValueError, match="no cell of it conducts more"):
        CellOptimization(
            (8, 8, 1), 0.4, objective="target_conductivity", target=[1.2, 0.1], symmetry="none"
        )
    with pytest.raises(ValueError, match="2 conductivities"):
        CellOptimization(
            (8, 8, 1), 0.4, objective="target_conductivity", target=[0.3, 0.1, 0.1], symmetry="none"
        )
    with pytest.raises(ValueError, match="mma"):
        CellOptimization(
            (8, 8, 1), 0.4, objective="target_conductivity", target=[0.3, 0.1], method="oc"
        )
    with pytest.warns(UserWarning, match="no cell of the solid and the void"):
        far = CellOptimization(
            (8, 8, 1), 0.4, objective="target_conductivity", target=[0.39, 0.3], symmetry="none"
        )
    assert far.reachable is False
    free = CellOptimization(  # a free conductivity along y: nothing to check
        (8, 8, 1), 0.4, objective="target_conductivity", target=[0.3, None], symmetry="none"
    )
    assert free.reachable is None and np.isnan(free.target[1, 1])
    assert free.cases == [0]  # the gradient of the conductivity along x alone
    space = CellOptimization(
        (8, 8, 8), 0.3, objective="target_conductivity", target=[0.2, 0.1, 0.05], symmetry="none"
    )
    assert space.cases == [0, 1, 2] and space.reachable
    coupled = CellOptimization(  # an off-diagonal entry needs the cases of its row and column
        (8, 8, 8), 0.3, objective="target_conductivity", symmetry="none",
        target=[[np.nan, 0.01, np.nan], [0.01, np.nan, np.nan], [np.nan, np.nan, np.nan]],
    )  # fmt: skip
    assert coupled.cases == [0, 1]
    design = CellOptimization(
        (8, 8, 8), 0.3, objective="target_conductivity", target=[0.25, None, None],
        symmetry="none", iterations=3,
    ).run(np.random.default_rng(0))  # fmt: skip
    assert np.isfinite(design.tensor[0, 0]) and np.isnan(design.tensor[1, 1])
    assert np.all(np.isfinite(np.diag(design.binary_tensor)))  # the design: every case


@pytest.mark.filterwarnings("error::UserWarning")
@pytest.mark.parametrize("target_error", ["absolute", "relative"])
def test_the_target_of_layers(target_error):
    """Layers of the solid and the void conduct nothing across them: a target of zero there, or of
    the round-off of their computed conductivity, is within reach (it was refused, or told to be
    out of reach, by the little that the void of the optimization conducts)."""
    options = {"objective": "target_conductivity", "symmetry": "none", "target_error": target_error}
    for across in (0.0, -1e-17, 8.6e-16):
        layers = CellOptimization((16, 16, 1), 0.5, target=[[0.5, 0.0], [0.0, across]], **options)
        assert layers.reachable
        assert np.all(np.isfinite(layers._target_weights()))
    with pytest.warns(UserWarning, match="no cell of the solid and the void"):  # (not positive)
        beyond = CellOptimization((16, 16, 1), 0.5, target=[[0.1, 0.3], [0.3, 0.1]], **options)
    assert not beyond.reachable
    with pytest.raises(ValueError, match=r"in \[0, 1\], the conductivity of"):
        CellOptimization((16, 16, 1), 0.5, target=[0.5, -0.1], **options)
    with pytest.warns(UserWarning, match="no cell of the solid and the void"):
        CellOptimization((16, 16, 1), 0.5, target=[0.51, 0.0], **options)  # more than the layers


def test_a_design_of_layers():
    opt = CellOptimization((24, 24, 1), 0.5, objective="target_conductivity", target=[0.5, 0.0],
                           symmetry="orthotropic", iterations=80, target_error="relative",
                           filter_radius=2.0, projection=32.0)  # fmt: skip
    props = opt.run(np.random.default_rng(0)).properties()
    assert props["conductivity_x"] == pytest.approx(0.5, abs=0.02)
    assert props["conductivity_y"] < 1e-3


def test_target_conductivity_from_a_cox_model():
    """From the clusters of a Cox nanocomposite (the section of its particles), without
    symmetry: the clusters gathered into paths along x, at the conductivities asked."""
    model = mg.model_from_config(
        {
            "type": "cox_spheres",
            "aggregates": {"type": "boolean_spheres", "radius": 0.1, "volume_fraction": 0.5},
            "radius": 0.025,
            "local_fraction": 0.55,
        }
    )
    start = initial_density(model.generate(mg.Domain(size=1.0, periodic=True), 11), (48, 48, 1))
    opt = CellOptimization(
        (48, 48, 1),
        float(start.mean()),
        objective="target_conductivity",
        target=[0.16, 0.06],
        initial=start,
        symmetry="none",
        filter_radius=2.0,
        projection=32.0,
        iterations=300,
    )
    design = opt.run(np.random.default_rng(0))
    for p in (design.properties(), design.refined_properties(2)):
        np.testing.assert_allclose([p["conductivity_x"], p["conductivity_y"]], [0.16, 0.06],
                                   rtol=0.06)  # fmt: skip
        assert p["anisotropy"] == pytest.approx(p["conductivity_x"] / p["conductivity_y"])


def _fixed_design(density):
    """A black-and-white design given voxel by voxel."""
    c, _ = PeriodicCell(density.shape, material=STEEL, tol=1e-10).solve(density)
    return CellDesign(
        density=density,
        design=density,
        tensor=c,
        binary_tensor=c,
        objective=0.0,
        volume_fraction=float(density.mean()),
        binary_fraction=float(density.mean()),
        iterations=0,
        converged=True,
        settings={"material": STEEL.to_config(), "voxel_size": 1.0},
    )


def test_optimization_from_a_microstructure():
    """An optimization starts from the densities of a microstructure: the fraction of its
    solid phase in each voxel (its middle section for a planar cell), which the symmetry
    then averages; densities of another shape or out of [0, 1] are refused."""
    micro = mg.model_from_config(
        {"type": "tpms", "surface": "gyroid", "cell_size": 1.0, "volume_fraction": 0.3}
    ).generate(mg.Domain(size=1.0, periodic=True), 0)
    cube = initial_density(micro, (16, 16, 16))
    assert cube.shape == (16, 16, 16) and cube.mean() == pytest.approx(0.3, abs=0.02)
    np.testing.assert_allclose(initial_density(micro, (16, 16, 16), phase=0), 1.0 - cube)
    plane = initial_density(micro, (20, 20, 1))
    assert plane.shape == (20, 20, 1) and 0.0 <= plane.min() and plane.max() <= 1.0
    assert np.any((plane > 0.0) & (plane < 1.0))  # partial volumes along the interfaces
    run = CellOptimization((20, 20, 1), 0.3, initial=plane, symmetry="none", iterations=1)
    assert np.array_equal(run.initial_design(np.random.default_rng(0)), plane)
    assert run.settings()["initial"] == "given"
    design = CellOptimization(
        (20, 20, 1), 0.3, initial=plane, method="oc", iterations=8, symmetry="none"
    ).run(np.random.default_rng(0))
    assert design.volume_fraction == pytest.approx(0.3, abs=0.01)
    with pytest.raises(ValueError, match="shape of the cell"):
        CellOptimization((20, 20, 1), 0.3, initial=np.ones((8, 8, 1)))
    with pytest.raises(ValueError, match=r"in \[0, 1\]"):
        CellOptimization((20, 20, 1), 0.3, initial=2.0 * plane)
    solid = plane > 0.5  # (what is solid, in an array or in lists)
    for given in (solid, solid.tolist()):
        run = CellOptimization((20, 20, 1), 0.3, initial=given, symmetry="none")
        np.testing.assert_array_equal(run.initial_design(None), solid)
    with pytest.raises(ValueError, match="initial: expected numbers"):
        CellOptimization((2, 1, 1), 0.3, initial=[[[True]], [[None]]])


def test_optimization_from_a_phase_of_several():
    """The densities of a phase of a structure of three are the fractions of this phase, not
    what the phase 1 leaves; the three sum to one."""
    micro = mg.model_from_config(
        {"type": "gaussian_excursion", "correlation_length": 0.2, "phase_fractions": [0.3, 0.2]}
    ).generate(mg.Domain(size=1.0, periodic=True), 1)
    parts = [initial_density(micro, (12, 12, 12), phase=k) for k in range(3)]
    np.testing.assert_allclose(sum(parts), 1.0, atol=1e-6)
    voxels = np.asarray(micro.voxelize(shape=48).data)
    assert [p.mean() for p in parts] == pytest.approx([(voxels == k).mean() for k in range(3)])
    fine = initial_density(micro, (12, 12, 1), phase=2, supersampling=8)  # (as fine as asked)
    assert 0.0 <= fine.min() < 0.5 < fine.max() <= 1.0


def test_hinges_and_refined_evaluation():
    """Voxels touching only at a corner are stiff hinges for trilinear elements: they are
    counted, and the moduli of a hinged design drop on a finer grid."""
    diagonal = np.zeros((4, 4, 1))
    diagonal[0, 0] = diagonal[1, 1] = 1
    assert count_hinges(diagonal) == 1
    diagonal[1, 0] = 1
    assert count_hinges(diagonal) == 0
    vertex = np.zeros((4, 4, 4))
    vertex[0, 0, 0] = vertex[1, 1, 1] = 1
    assert count_hinges(vertex) == 1
    edge = np.zeros((4, 4, 4))
    edge[0, 0, 0] = edge[1, 1, 0] = 1
    assert count_hinges(edge) == 2  # the edge lies in two blocks
    assert count_hinges(np.ones((3, 3, 3))) == 0
    # a square hole: the same geometry on a finer grid, slightly softer
    hole = np.ones((8, 8, 1))
    hole[2:6, 2:6] = 0.0
    square = _fixed_design(hole)
    k = square.properties()["bulk_modulus"]
    assert square.hinges == 0
    assert square.refined_properties(1, tol=1e-10)["bulk_modulus"] == pytest.approx(k)
    assert 0.95 * k < square.refined_properties(2, tol=1e-10)["bulk_modulus"] < k
    # a checkerboard of 2 x 2 squares touching at their corners
    checker = np.kron(np.indices((4, 4)).sum(axis=0) % 2, np.ones((2, 2)))[:, :, None]
    hinged = _fixed_design(checker.astype(float))
    assert hinged.hinges == 16
    assert hinged.refined_properties(2)["bulk_modulus"] < 0.8 * hinged.properties()["bulk_modulus"]


def test_the_results_are_written_before_the_images(tmp_path, monkeypatch, capsys):
    """A format that cannot be written is refused before the first iteration, and a design
    whose image cannot be written keeps its results: an optimization was lost at its last
    step (``image: [raw]``: accepted, then refused by the writer before the results)."""
    from morphogen.optimization import run

    config = {
        "optimization": {"objective": "bulk_modulus", "volume_fraction": 0.4,
                         "grid": [6, 6, 1], "method": "oc", "iterations": 2},
        "outputs": {"directory": str(tmp_path / "opt"), "image": ["raw"], "check_refinement": 0},
    }  # fmt: skip
    path = tmp_path / "opt.yaml"
    path.write_text(yaml.safe_dump(config))
    assert cli.main(["optimize", str(path)]) == 2
    assert "outputs.image" in capsys.readouterr().err and not (tmp_path / "opt").exists()

    def full(*args, **kwargs):
        raise OSError("No space left on device")

    monkeypatch.setattr(run.io, "save_image", full)
    path.write_text(yaml.safe_dump({**config, "outputs": {**config["outputs"], "image": "vti"}}))
    assert cli.main(["optimize", str(path)]) == 2
    assert "No space left" in capsys.readouterr().err
    files = {p.name for p in (tmp_path / "opt").iterdir()}
    assert files == {"history.csv", "optimization.json"}


def test_design_outputs_and_command_line(tmp_path, capsys):
    config = {
        "optimization": {
            "objective": "bulk_modulus",
            "volume_fraction": 0.4,
            "grid": [20, 20, 1],
            "cell_size": 2.0,
            "method": "beso",
            "iterations": 60,
        },
        "seed": 3,
        "outputs": {
            "directory": str(tmp_path / "opt"),
            "name": "cell",
            "image": ["vti"],
            "density": ["npz"],
            "geometry": ["json"],
        },
    }
    path = tmp_path / "opt.yaml"
    path.write_text(yaml.safe_dump(config))
    assert cli.main(["optimize", str(path)]) == 0
    text = capsys.readouterr().out
    assert "bulk_modulus" in text and "thresholded design: stiffness C (Voigt" in text
    out = tmp_path / "opt"
    data = json.loads((out / "optimization.json").read_text(encoding="utf-8"))
    assert data["settings"]["method"] == "beso" and data["iterations"] > 1
    assert data["properties"]["bulk_modulus"] > 0
    c, s = np.array(data["binary_tensor"]), np.array(data["binary_compliance"])
    assert np.allclose(s @ c, np.eye(6), atol=1e-6) and "engineering shears" in data["notation"]
    assert data["compliance"] is None  # the densities of a planar cell: its in-plane entries
    assert data["hinges"] >= 0 and data["check"]["refinement"] == 2
    fine = data["check"]["properties"]["bulk_modulus"]
    assert fine == pytest.approx(data["properties"]["bulk_modulus"], rel=0.25)
    micro = mg.io.load_microstructure(out / "cell.json")
    assert micro.shape == (20, 20, 1) and micro.domain.lengths[0] == pytest.approx(2.0)
    image = mg.io.load_image(out / "cell.vti")
    assert np.array_equal(image.data, micro.phases)
    assert np.array_equal(micro.level_set().data < 0, micro.phases == 1)
    density = mg.io.load_image(out / "cell_density.npz")
    assert density.data.dtype == np.float32
    assert (out / "history.csv").exists()
    bad = dict(config, optimization={**config["optimization"], "objective": "toughness"})
    with pytest.raises(ConfigError, match="objective"):
        load_optimization_config(bad)
    with pytest.raises(ConfigError, match="grid"):
        load_optimization_config({"optimization": {"volume_fraction": 0.3, "grid": [4, 4]}})
    empty = {"volume_fraction": 0.3, "grid": [4, 4, 1], "material": "void"}
    with pytest.raises(ConfigError, match=r"material: a design is made of a solid, not of a void"):
        load_optimization_config({"optimization": empty})
    with pytest.raises(ConfigError, match="check_refinement"):
        load_optimization_config(dict(config, outputs={"check_refinement": 1.5}))
    unchecked = load_optimization_config(dict(config, outputs={"check_refinement": 0}))
    assert unchecked.check_refinement == 0
    assert cli.main(["run", str(path)]) == 2
    assert "morphogen optimize" in capsys.readouterr().err


def test_tensor_properties():
    lam, mu = 0.3, 0.35
    c = isotropic_stiffness(lam, mu)
    p = tensor_properties(c)
    assert p["poisson_12"] == pytest.approx(lam / (2 * (lam + mu)))
    assert p["young_1"] == pytest.approx(mu * (3 * lam + 2 * mu) / (lam + mu))
    assert p["bulk_modulus"] == pytest.approx(lam + 2 * mu / 3)
    planar = tensor_properties(c, planar=True)
    assert planar["poisson_12"] == pytest.approx(lam / (lam + 2 * mu))  # plane strain
    assert tensor_properties(np.eye(3) * 2.0)["conductivity"] == 2.0
    k = tensor_properties(np.diag([0.3, 0.1, 0.5]), planar=True)  # in the plane
    assert k == pytest.approx(
        {"conductivity": 0.2, "conductivity_x": 0.3, "conductivity_y": 0.1, "anisotropy": 3.0}
    )
    assert tensor_properties(np.diag([0.3, 0.0, 0.5]))["anisotropy"] == np.inf


# -- binary designs (TOBS) -----------------------------------------------------------------


def _enumerated_step(x, c, a, d, flips, w):
    """The best step of the integer program of TOBS by enumerating every set of flips: the
    least sum of the violations of the constraints (each over its largest coefficient), then
    the least objective (over its largest coefficient), as ``binary_step`` defines them."""
    c = c / np.abs(c).max()
    scales = np.abs(a).max(axis=1)
    found = []
    for bits in itertools.product((0.0, 1.0), repeat=len(x)):
        dx = np.asarray(bits) * (1.0 - 2.0 * x)  # a flip of each variable chosen, or not
        if np.sum(w * np.abs(dx)) <= flips + 1e-12:
            violation = float(np.sum(np.maximum(a @ dx - d, 0.0) / scales))
            found.append((violation, float(c @ dx)))
    least = min(v for v, _ in found)
    return least, min(f for v, f in found if v <= least + 1e-9)


def test_integer_step_against_enumeration():
    """The integer linear program of an iteration of TOBS, solved by HiGHS, gives what
    enumerating all the flips of small random instances gives: the best objective within
    the constraints and the flip limit, or, where no step meets the constraints, their least
    violation and the best objective with it; the variables stay 0 or 1."""
    rng = np.random.default_rng(0)
    infeasible = 0
    for trial in range(120):
        n, m = int(rng.integers(3, 10)), int(rng.integers(1, 3))
        x = (rng.random(n) < 0.5).astype(float)
        c, a = rng.normal(size=n), rng.normal(size=(m, n))
        d = rng.normal(scale=0.5, size=m)
        w = rng.integers(1, 5, n).astype(float) if trial % 2 else np.ones(n)
        flips = float(rng.integers(0, int(w.sum()) + 1))
        dx, met = binary_step(x, c, a, d, flips, weights=w)
        assert set(np.unique(x + dx)) <= {0.0, 1.0}
        assert np.sum(w * np.abs(dx)) <= flips + 1e-9
        least, best = _enumerated_step(x, c, a, d, flips, w)
        violation = float(np.sum(np.maximum(a @ dx - d, 0.0) / np.abs(a).max(axis=1)))
        assert met == (least <= 1e-9)
        infeasible += not met
        assert violation <= least + 1e-7
        assert (c / np.abs(c).max()) @ dx <= best + 1e-7
    assert infeasible >= 5  # the elastic steps tried too
    with pytest.raises(ValueError, match="binary"):
        binary_step([0.5, 1.0], [1.0, -1.0])
    with pytest.raises(ValueError, match="one allowed change"):
        binary_step([0.0, 1.0], [1.0, -1.0], [[1.0, 1.0]], [0.1, 0.2])


def test_relaxation_and_settling():
    """The relaxation of Sivapuram and Picelli (2018, eq. 4): a constraint far above its bound
    comes down by epsilon times its value, the bound reached when nearer; below its bound,
    epsilon times the larger of its value and the bound (0.002 at 0, which eq. 4 would
    freeze); the rule of Huang and Xie (2007): the sums of the last two windows of
    objectives within the tolerance."""
    changes = relaxed_changes([1.0, 0.5, 0.31, 0.0, 0.29], [0.5, 0.5, 0.3, 0.1, 0.3], 0.02)
    np.testing.assert_allclose(changes, [-0.02, 0.0, -0.0062, 0.002, 0.006])
    assert relaxed_changes(0.299, 0.3, 0.02)[0] == pytest.approx(0.001)  # the bound itself
    with pytest.raises(ValueError, match="relaxation"):
        relaxed_changes(1.0, 0.5, 0.0)
    assert settled([5.0] * 10) and not settled([5.0] * 9)
    assert not settled([1.0, 2, 3, 4, 5, 6, 7, 8, 9, 10], 5, 0.01)
    assert settled([10.0, 10, 10, 10, 10, 10, 10, 10, 10, 10.004], 5, 1e-4)
    assert not settled([10.0, 10, 10, 10, 10, 10, 10, 10, 10, 10.006], 5, 1e-4)


def test_orbits_of_the_symmetry():
    """The orbits of the group of a symmetry: the average over the group is the mean of a
    field over the orbit of each voxel; on a square grid of even side, orbits of 4 voxels
    (the diagonals) and 8."""
    rng = np.random.default_rng(2)
    for kind, shape in (("cubic", (8, 8, 1)), ("orthotropic", (6, 5, 4)), ("cubic", (4, 4, 4))):
        sym = Symmetry(shape, kind)
        orbit = sym.orbits()
        a = rng.random(shape)
        means = np.bincount(orbit, a.ravel()) / np.bincount(orbit)
        np.testing.assert_allclose(sym(a).ravel(), means[orbit])
    sizes = np.bincount(Symmetry((32, 32, 1), "cubic").orbits())
    assert set(sizes) == {4, 8} and np.count_nonzero(sizes == 4) == 16  # 64 on the diagonals
    np.testing.assert_array_equal(Symmetry((3, 3, 1), "none").orbits(), np.arange(9))


def test_binary_designs_reach_the_bounds():
    """TOBS on a cell of 32 x 32 voxels: solid or void at every iteration, the volume coming
    down by 2 % of itself an iteration to exactly half of the cell (512 voxels), the flips
    within their limit; the bulk modulus within 2 % of BESO's and the conductivity within 3
    % of that of MMA, relative to the bounds of Hashin and Shtrikman, which they stay below,
    without hinges."""
    seen = []

    def record(iteration, density, objective):
        seen.append(density.copy())

    opt = CellOptimization((32, 32, 1), 0.5, method="tobs", iterations=200)
    design = opt.run(np.random.default_rng(0), callback=record)
    assert design.converged and design.iterations == len(seen)
    for x in seen:  # binary and of square symmetry at every iteration
        assert set(np.unique(x)) <= {0.0, 1.0}
        np.testing.assert_array_equal(x, np.swapaxes(x, 0, 1))
    assert design.density.sum() == 512 and design.binary_fraction == 0.5
    hist = design.history
    volume = np.array(hist["volume"])
    far = volume[:-1] > 0.5 / (1 - 0.02)  # still far from the volume fraction
    assert far.sum() > 5 and np.all(volume[1:][far] <= 0.98 * volume[:-1][far] + 1e-12)
    flips = np.add(hist["added"], hist["removed"])
    assert flips.max() <= 0.02 * 1024 and hist["change"][0] == flips[0] / 1024
    hs = _hs_bulk_2d(0.5)
    tobs = design.properties()["bulk_modulus"] / hs
    beso = CellOptimization((32, 32, 1), 0.5, method="beso", iterations=300)
    reference = beso.run(np.random.default_rng(0))
    other = reference.properties()["bulk_modulus"] / _hs_bulk_2d(reference.binary_fraction)
    assert 0.95 < tobs <= 1.0 and tobs > other - 0.02 and design.hinges == 0
    assert design.settings["method"] == "tobs" and design.settings["flip_limit"] == 0.02
    assert design.settings["tolerance"] == 1e-3 and opt.window == 5
    # the conductivity at 40 % (408 voxels: 409.6 is not a sum of orbits of 4 and 8)
    k = CellOptimization((32, 32, 1), 0.4, objective="conductivity", method="tobs").run(
        np.random.default_rng(0)
    )
    mma = CellOptimization((32, 32, 1), 0.4, objective="conductivity", projection=32.0,
                           iterations=300).run(np.random.default_rng(0))  # fmt: skip
    assert k.density.sum() == 408

    def bound(f):  # Hashin and Shtrikman, conductor and insulator, in the plane
        return f / (2.0 - f)

    ratio = k.properties()["conductivity"] / bound(k.binary_fraction)
    assert 0.95 < ratio <= 1.0
    assert ratio > mma.properties()["conductivity"] / bound(mma.binary_fraction) - 0.03


def test_binary_design_with_constraints():
    """TOBS with a constraint beside the volume: a conductor along x at 0.3 kept below 0.05
    across, the best design that meets the constraints returned."""
    opt = CellOptimization((32, 32, 1), 0.4, objective="target_conductivity", target=[0.3, None],
                           max_conductivity=[None, 0.05], symmetry="orthotropic",
                           filter_radius=2.0, method="tobs", iterations=120)  # fmt: skip
    design = opt.run(np.random.default_rng(0))
    p = design.properties()
    assert p["conductivity_x"] == pytest.approx(0.3, rel=0.05)
    assert p["conductivity_y"] <= 0.05 * (1 + 1e-3) and design.binary_fraction <= 0.4
    assert len(design.history["constraint"]) == design.iterations
    for key, value, match in (("flip_limit", 0.0, "flip_limit"), ("relaxation", 1.5, "relaxation"),
                              ("window", 0, "window")):  # fmt: skip
        with pytest.raises(ValueError, match=match):
            CellOptimization((8, 8, 1), 0.4, method="tobs", **{key: value})
    assert CellOptimization((8, 8, 1), 0.4, method="beso").tolerance == 0.01


def test_binary_design_from_a_configuration(tmp_path):
    """``method: tobs`` in a configuration file, with its settings; those settings refused
    for the other methods."""
    config = {
        "optimization": {"objective": "conductivity", "volume_fraction": 0.4, "grid": [16, 16, 1],
                         "method": "tobs", "flip_limit": 0.05, "relaxation": 0.05, "window": 4,
                         "iterations": 60},
        "seed": 1,
        "outputs": {"directory": str(tmp_path / "out"), "check_refinement": 0},
    }  # fmt: skip
    cfg = load_optimization_config(config)
    assert cfg.optimization.method == "tobs" and cfg.optimization.window == 4
    design, out = run_optimization(cfg)
    data = json.loads((out / "optimization.json").read_text(encoding="utf-8"))
    assert data["settings"]["flip_limit"] == 0.05 and data["settings"]["relaxation"] == 0.05
    assert data["binary_fraction"] == data["volume_fraction"] <= 0.4
    rows = (out / "history.csv").read_text(encoding="utf-8").splitlines()
    assert "added" in rows[0] and "removed" in rows[0] and len(rows) == design.iterations + 1
    beso = dict(config["optimization"], method="beso")
    with pytest.raises(ConfigError, match="flip_limit: for the method tobs"):
        load_optimization_config(dict(config, optimization=beso))


# -- binary designs against Sivapuram, Picelli & Xie (2018) ---------------------------------

#: Their solid: E = 1 and nu = 0.3 in plane stress, the in-plane block of a prismatic cell
#: of E (1 + 2 nu) / (1 + nu)^2 and nu / (1 + nu), conducting 1
PLANE_STRESS = Material(young=1.6 / 1.69, poisson=0.3 / 1.3, conductivity=1.0)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("objective", "fraction", "hole", "radius", "step", "theirs"),
    [
        ("bulk_modulus", 0.5, 2, 5.0, 0.02, 0.1794),
        ("shear_modulus", 0.45, 2, 5.0, 0.02, 0.1249),
        ("conductivity", 0.5, 8, 12.0, 0.04, 0.3322),
        ("conductivity", 0.5, 8, 12.0, 0.02, 0.3327),
    ],
)
def test_binary_cells_of_sivapuram_picelli_xie(objective, fraction, hole, radius, step, theirs):
    """The cells of section 6.1 of Sivapuram, Picelli & Xie (2018) by TOBS, posed as theirs:
    100² voxels from the solid with a hole of 2² or 8² voxels at its centre (their Fig. 2),
    their filter radius, beta = epsilon, no symmetry. Their bulk modulus at 50 % (0.1794,
    96.9 % of the bound of Hashin and Shtrikman), D33 at 45 % (0.1249) and conductivities at
    50 % (0.3322 and 0.3327, of a bound of 1/3) within 1.5 %, below the bounds; the volume
    exactly at its bound, reached when the relaxation, epsilon of the current volume an
    iteration, brings it there (after 35, 40, 17 and 34 iterations; theirs after 34, 39, 17
    and 34)."""
    n = 100
    start = np.ones((n, n, 1))
    a = (n - hole) // 2
    start[a : a + hole, a : a + hole] = 0.0
    opt = CellOptimization((n, n, 1), fraction, objective=objective, material=PLANE_STRESS,
                           method="tobs", filter_radius=radius, flip_limit=step, relaxation=step,
                           symmetry="none", initial=start)  # fmt: skip
    design = opt.run(np.random.default_rng(0))
    assert design.converged and design.binary_fraction == fraction
    voxels, reached = n * n - hole * hole, 1  # the voxels of the start, and its iteration
    while voxels > fraction * n * n:
        near = voxels - fraction * n * n <= step * voxels
        voxels = fraction * n * n if near else voxels - np.ceil(step * voxels - 1e-9)
        reached += 1
    volume = np.array(design.history["volume"])
    assert abs(int(np.argmax(volume <= fraction)) + 1 - reached) <= 1
    value = design.properties()[objective]
    assert value == pytest.approx(theirs, rel=0.015)
    k, mu = 1.0 / 1.4, 1.0 / 2.6  # the moduli of their solid in plane stress
    if objective == "bulk_modulus":
        assert value < fraction * k * mu / ((1 - fraction) * k + mu)
    elif objective == "conductivity":
        assert value < fraction / (2 - fraction)
