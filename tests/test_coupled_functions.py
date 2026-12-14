"""Coupled sequential alternate random functions (Jeulin 2021, §13.2.2): the laws (13.9) of
the two functions after a finite coverage against realizations, and Proposition 13.2 (their
supremum a Boolean random function), which does not hold: a counterexample of three germs
and the law of the supremum against the law the proposition gives."""

import numpy as np
import pytest

import morphogen as mg
from morphogen.models.coupled_functions import CoupledAlternateFunction, CoupledAlternateStructure

U = {"type": "uniform", "low": 0.6, "high": 1.4}


def components(model, n=6, size=10.0, m=20000):
    out = []
    for seed in range(n):
        s = model.generate(mg.Domain.cube(size, periodic=True), seed=seed)
        out.append(s.components_at(np.random.default_rng(seed).uniform(0, size, (m, 3))))
    return np.concatenate(out, axis=1)


def test_laws_of_the_two_functions():
    """``P(Z^a ≥ z)`` (13.9) from ``-∞`` and ``P(Z^b ≥ z)`` from ``+∞`` after a coverage 3."""
    model = CoupledAlternateFunction(radius=U, deposit_fraction=0.6, coverage=3.0,
                                     volume_fraction=0.4)  # fmt: skip
    z = components(model)
    for level in (0.3, 0.5, 0.7):
        for k, name in enumerate("ab"):
            sim = float(np.mean(z[k] >= level))
            assert abs(sim - float(model.exceedance(level, name))) < 0.03, (level, name, sim)
    assert abs(model.theory()["volume_fraction"] - 0.4) < 1e-9


def test_proposition_13_2_does_not_hold():
    """A deposit of value 0.9, a pit of value 0.3, then a deposit of value 0.6 at a point:
    ``Z^a = Z^b = 0.6``, below the supremum 0.9 of the three; and the law of ``Z^a ∨ Z^b``
    is far from that of the Boolean random function of Proposition 13.2."""
    domain = mg.Domain.cube(10.0, periodic=False)
    s = CoupledAlternateStructure(domain, [[5.0, 5.0, 5.0]] * 3, [1.0] * 3, [0.9, 0.7, 0.6],
                                  [True, False, True], primary="power", exponent=1.0, top=1.0,
                                  start=[-1.0, 2.0], output="max", thresholds=[0.5])  # fmt: skip
    za, zb = s.components_at([[5.0, 5.0, 5.0]])[:, 0]
    assert np.isclose(za, 0.6) and np.isclose(zb, 0.6) and s.values_at([[5.0, 5.0, 5.0]])[0] < 0.9
    model = CoupledAlternateFunction(radius=U, coverage=3.0, output="max", thresholds=(0.5,))
    z = components(model, n=3).max(axis=0)
    claimed = float(model.claimed_supremum_law(0.5))
    assert np.mean(z < 0.5) - claimed > 0.1  # 0.39 against 0.22


def test_structure_and_errors():
    model = CoupledAlternateFunction(radius=U, coverage=2.0, output="b", volume_fraction=0.5)
    s = model.generate(mg.Domain.cube(6.0, periodic=True), seed=3)
    grid = s.grid((10, 10, 10))
    c = [grid.centers(a) for a in range(3)]
    pts = np.stack(np.meshgrid(*c, indexing="ij"), -1).reshape(-1, 3)
    assert np.allclose(s.field(grid=grid).data.ravel(), s.values_at(pts), atol=1e-6)
    back = CoupledAlternateStructure._from_geometry(s.domain, s._geometry())
    assert np.array_equal(back.phases_at(pts), s.phases_at(pts))
    shifted = s.values_at(pts + np.array([6.0, -6.0, 0.0]))
    assert np.allclose(shifted, s.values_at(pts))
    with pytest.raises(ValueError):
        CoupledAlternateFunction(radius=U, output="max", volume_fraction=0.3)
    with pytest.raises(ValueError):
        CoupledAlternateFunction(radius=U, initial="same", thresholds=(0.5,))
