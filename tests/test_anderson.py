"""Anderson's acceleration of fixed points (morphogen.homogenization.anderson): linear maps
whose fixed point is known, the secant of depth one, the safeguards (the reach, the
rejection of a candidate whose merit grows and its fallback, the wait for a contracting
stage, the projection), and the alternate minimizations of the phase field that it
accelerates, against the plain ones."""

import numpy as np
import pytest

import morphogen as mg
from morphogen.fracture import PhaseField, PhaseFieldProblem
from morphogen.fracture.bending import BendingSpecimen
from morphogen.homogenization import Material
from morphogen.homogenization.anderson import Anderson


def _iterate(acc, apply, x0, tol=1e-10, most=20000):
    x = np.array(x0, dtype=float)
    for k in range(most):
        r = apply(x) - x
        if np.linalg.norm(r) < tol:
            return x, k
        x = acc.step(x, r)
    return x, most


def test_a_slow_linear_contraction():
    """A symmetric map whose rates spread over [0, 0.995]: the plain iteration takes
    thousands of evaluations, Anderson's a fraction growing smaller with its depth, to the
    same fixed point."""
    rng = np.random.default_rng(0)
    n = 120
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    a = (q * np.linspace(0.0, 0.995, n)) @ q.T
    b = rng.normal(size=n)
    exact = np.linalg.solve(np.eye(n) - a, b)
    counts = {}
    for depth in (0, 1, 5, 10):
        x, counts[depth] = _iterate(Anderson(depth), lambda v: a @ v + b, np.zeros(n))
        assert np.abs(x - exact).max() < 1e-6
    assert counts[0] > 2000
    assert counts[10] < counts[5] < counts[1] < counts[0] / 2
    assert counts[5] < counts[0] / 5


def test_depth_one_is_the_secant_of_the_last_two_updates():
    """A map of one rate: two plain updates, then the extrapolation lands on the fixed
    point (the secant of the last two plain updates)."""
    fixed = np.array([0.3, 1.0, -2.5])
    acc = Anderson(1, ridge=1e-15)
    x = np.zeros(3)
    out = []
    for _ in range(3):
        x = acc.step(x, fixed + 0.8 * (x - fixed) - x)
        out.append(x)
    assert np.allclose(out[0], 0.2 * fixed, atol=1e-15)
    assert np.abs(out[1] - fixed).max() < 1e-12
    counts = acc.counts()
    assert counts["evaluations"] == 3 and counts["extrapolations"] >= 1
    assert counts["rejections"] == 0


def test_the_relaxation_and_the_weighted_norm():
    """The plain update is ``x + omega r``; the weights of the norm scale the components
    (the volumes of the elements of a field) without changing the fixed point."""
    acc = Anderson(0, relaxation=0.5)
    assert np.allclose(acc.step(np.ones(2), np.array([2.0, -4.0])), [2.0, -1.0])
    w = np.array([1.0, 100.0, 0.01])
    acc = Anderson(3, weight=w)
    assert acc.norm(np.array([1.0, 1.0, 1.0])) == pytest.approx(np.sqrt(w.sum()))
    fixed = np.array([1.0, -2.0, 3.0])
    x, _ = _iterate(acc, lambda v: fixed + np.array([0.9, 0.5, 0.95]) * (v - fixed), np.zeros(3))
    assert np.allclose(x, fixed, atol=1e-8)


def test_a_candidate_whose_merit_grows_is_rejected():
    """A candidate whose residual has grown beyond ``growth`` times that of its iterate
    is rejected: the next iterate is the plain update of that iterate, the history
    cleared and the rejection counted."""
    acc = Anderson(2)
    acc.step(np.zeros(2), np.array([1.0, 0.0]))
    candidate = acc.step(np.array([1.0, 0.0]), np.array([0.5, 0.0]))
    assert acc.pending
    fallback = acc.step(candidate, np.array([10.0, 10.0]))  # its residual grew
    assert np.allclose(fallback, [1.5, 0.0]) and not acc.pending
    assert acc.rejections == 1
    # the plain update next: no candidate from a history of one iterate
    assert np.allclose(acc.step(fallback, np.array([0.1, 0.0])), [1.6, 0.0])
    # a residual that is not finite rejects the candidate; one of a plain iterate raises
    acc = Anderson(1)
    acc.step(np.zeros(1), np.ones(1))
    candidate = acc.step(np.ones(1), 0.5 * np.ones(1))
    assert np.allclose(acc.step(candidate, np.array([np.nan])), [1.5])
    with pytest.raises(FloatingPointError):
        acc.step(np.ones(1), np.array([np.inf]))


def test_the_reach_and_the_projection():
    """An extrapolation beyond ``reach`` plain steps is not proposed (the history
    cleared to the last update); a candidate is brought back to the admissible set."""
    acc = Anderson(1, reach=1.0)
    acc.step(np.zeros(1), np.array([1.0]))
    # residuals that barely change: the secant extrapolates far
    assert np.allclose(acc.step(np.array([1.0]), np.array([0.999])), [1.999])
    assert acc.resets == 1 and not acc.pending
    acc = Anderson(1, project=lambda x: np.clip(x, 0.0, 1.0))
    acc.step(np.zeros(1), np.array([0.5]))
    assert acc.step(np.array([0.5]), np.array([0.45]))[0] == 1.0


def test_the_wait_for_a_contracting_stage():
    """With ``wait``, the extrapolations start after that many decreases of the merit in
    a row, and a merit that grows clears the history."""
    acc = Anderson(3, wait=2)
    x = np.zeros(1)
    plain = []
    for r in (1.0, 0.8, 0.9, 0.7):  # grows at the third
        y = acc.step(x, np.array([r]))
        plain.append(np.allclose(y, x + r))
        x = y
    assert all(plain) and acc.extrapolations == 0
    acc.step(x, np.array([0.5]))
    assert acc.extrapolations == 1


def test_propose_records_without_checks():
    acc = Anderson(1)
    g, c = acc.propose(np.zeros(2), np.ones(2))
    assert np.allclose(g, 1.0) and c is None
    g, c = acc.propose(g, 0.5 * np.ones(2))
    assert np.allclose(g, 1.5) and np.allclose(c, 2.0)  # the fixed point of the secant
    assert not acc.pending


def test_options_are_checked():
    for bad in ({"depth": -1}, {"depth": 1.5}, {"relaxation": 0.0}, {"ridge": 0.0},
                {"growth": 0.5}, {"wait": -2}):  # fmt: skip
        with pytest.raises(ValueError):
            Anderson(**{"depth": 1, **bad})


def test_the_phase_field_accelerated_breaks_as_the_plain_one():
    """A cell with a stiff inclusion pulled until it breaks around it: the alternate
    minimization accelerated finds the same strength and fracture energy in fewer
    alternations (the extrapolations wait for a decrease of the change of the damage, so
    that a crack that runs at a fixed load is followed by the plain alternations)."""
    n = 16
    data = np.zeros((n, n, 1), dtype=np.uint8)
    data[n // 3 : 2 * n // 3, n // 3 : 2 * n // 3] = 1
    image = mg.VoxelImage(data, 1.0 / n, periodic=True)
    pf = PhaseField({0: 0.01}, 2.0 / n, split="spectral", model="AT2")
    mats = {0: Material(young=100.0, poisson=0.25), 1: Material(young=500.0, poisson=0.25)}
    path = {"times": [0, 1.0], "increments": 16, "strain": {"11": [0, 0.03]}}
    runs = {}
    for depth in (0, 5):
        problem = PhaseFieldProblem(image, mats, pf, staggered_tol=1e-4, max_staggered=600,
                                    acceleration=depth)  # fmt: skip
        runs[depth] = problem.run(path)
    plain, fast = runs[0], runs[5]
    assert fast.info["acceleration"] == 5 and fast.info["anderson_extrapolations"] > 0
    assert "anderson_extrapolations" not in plain.info
    assert fast.iterations.sum() < plain.iterations.sum()
    assert fast.strength() == pytest.approx(plain.strength(), rel=1e-3)
    assert fast.fracture_energy[-1] == pytest.approx(plain.fracture_energy[-1], rel=2e-2)
    with pytest.raises(ValueError, match="acceleration"):
        PhaseFieldProblem(image, mats, pf, acceleration=-1)


def test_the_bending_section_accelerated():
    """A notched beam in bending: the alternations accelerated reach its peak within the
    tolerance of the plain ones, in fewer of them."""
    phases = np.ones((44, 10), dtype=int)
    phases[21:23, :5] = 0
    mats = {0: None, 1: {"young": 1000.0, "poisson": 0.2, "strength": 1.0, "toughness": 0.05}}
    runs = {}
    for depth in (0, 5):
        spec = BendingSpecimen(phases, 1.0, mats, length=2.0, span=40.0, plane="stress")
        runs[depth] = spec.run(1.0, 60, stop=0.03, acceleration=depth)
    assert runs[5].iterations.sum() < 0.8 * runs[0].iterations.sum()
    assert runs[5].peak == pytest.approx(runs[0].peak, rel=3e-3)
