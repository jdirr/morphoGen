"""The optimization of the radii of lattice structures (morphogen.lattices.optimization):
the parameterizations, the sensitivities of the objectives and of the density against
finite differences, and the optimization of a beam in three-point bending."""

import numpy as np
import pytest

from morphogen.lattices import fixed, force, lattice_structure, pinned
from morphogen.lattices.optimization import (
    RadiusOptimization,
    bernstein,
    optimize_radii,
    parameterization,
)

MATERIAL = {"young": 110e3, "poisson": 0.3}


def _bending(n=(8, 2, 3)):
    s = lattice_structure(n, 1.0, ("bcc", "cubic"), (0.08, 0.06))
    nx, ny, nz = n
    conditions = [
        pinned({"box": [[0, 0, 0], [0, ny, 0]]}),
        pinned({"box": [[nx, 0, 0], [nx, ny, 0]]}),
        force({"box": [[nx / 2, 0, nz], [nx / 2, ny, nz]]}, [0, 0, -10.0]),
    ]
    return s, conditions


def test_the_parameterizations():
    s, _ = _bending()
    s = s.remove_cells({"i": [0, 0], "j": [0, 0], "k": [2, 2]})
    present = np.asarray(s.present).ravel()
    for kind, size in (("global", 1), ("family", 2), ("cell", 2 * present.sum())):
        p = parameterization(s, kind)
        assert p.size == size == len(p.labels)
        r = p.radii(np.full(p.size, 0.1))
        assert np.allclose(r[present], 0.1)
        # the radii of the cells removed stay as they are
        assert np.allclose(r[~present], s.cell_radii[~present])
    p = parameterization(s, "family", families=["cubic"])
    assert p.size == 1 and np.allclose(p.radii([0.05])[present, 0], 0.08)
    g = parameterization(s, "graded", axes="xz", degree=2)
    assert g.size == 2 * 9
    # Bernstein polynomials: a partition of unity, the radii between the control radii
    assert np.allclose(bernstein(np.linspace(0, 1, 7), 3).sum(axis=1), 1.0)
    x = np.random.default_rng(0).uniform(0.03, 0.12, g.size)
    r = g.radii(x)[present]
    assert r.min() >= 0.03 - 1e-12 and r.max() <= 0.12 + 1e-12
    assert np.allclose(g.radii(g.fit(g.radii(x))), g.radii(x))


@pytest.mark.parametrize(
    ("kind", "objective"),
    [
        ("cell", "compliance"),
        ("graded", "compliance"),
        ("cell", "displacement"),
        ("family", "mechanism"),
    ],
)
def test_the_sensitivities_of_the_objectives(kind, objective):
    s, conditions = _bending((4, 2, 2))
    options = {}
    if objective != "compliance":
        options["where"] = {"box": [[2, 0, 2], [2, 2, 2]]}
    if objective == "mechanism":
        options.update(output={"plane": {"x": "max"}}, output_component="x")
    p = RadiusOptimization(
        s, conditions, MATERIAL, parameterization=kind, objective=objective, **options
    )
    # radii apart: no two neighbours set the length of a joint at once
    x = np.random.default_rng(2).uniform(0.05, 0.1, p.parameters.size)
    picks = np.random.default_rng(3).choice(p.parameters.size, min(5, p.parameters.size), False)
    check = p.check_gradient(x, picks)
    assert np.allclose(check[:, 0], check[:, 1], rtol=1e-5, atol=1e-7 * np.abs(check).max())
    # the density and its derivatives
    _, d_rho = p.relative_density(x)
    for i in picks[:2]:
        h = 1e-7
        up, down = x.copy(), x.copy()
        up[i] += h
        down[i] -= h
        fd = (p.relative_density(up)[0] - p.relative_density(down)[0]) / (2 * h)
        assert d_rho[i] == pytest.approx(fd, rel=1e-6)


def test_the_decomposition_gives_the_same_sensitivities():
    s, conditions = _bending((4, 2, 2))
    frame = RadiusOptimization(s, conditions, MATERIAL, parameterization="cell")
    cells = RadiusOptimization(
        s, conditions, MATERIAL, parameterization="cell", solver="decomposition"
    )
    x = np.random.default_rng(4).uniform(0.05, 0.1, frame.parameters.size)
    a, b = frame.evaluate(x), cells.evaluate(x)
    assert b.objective == pytest.approx(a.objective, rel=1e-8)
    assert np.allclose(b.gradient, a.gradient, rtol=1e-6, atol=1e-9 * np.abs(a.gradient).max())
    with pytest.raises(ValueError, match="compliance only"):
        RadiusOptimization(
            s, conditions, MATERIAL, objective="displacement", solver="decomposition"
        )


def test_three_point_bending():
    s, conditions = _bending()
    by_family = {}
    for method in ("mma", "slsqp"):
        r = optimize_radii(
            s,
            conditions,
            MATERIAL,
            parameterization="family",
            bounds=(0.02, 0.2),
            method=method,
            maxiter=40,
        )
        assert r.converged
        assert r.objective < r.initial_objective
        assert r.density <= RadiusOptimization(s, conditions, MATERIAL).limit * (1 + 1e-3)
        by_family[method] = r.objective
    assert by_family["mma"] == pytest.approx(by_family["slsqp"], rel=1e-3)
    # the cells, freer, do better
    cell = optimize_radii(
        s, conditions, MATERIAL, parameterization="cell", bounds=(0.02, 0.2), maxiter=60
    )
    assert cell.objective < 0.8 * by_family["mma"]
    assert cell.structure.cell_radii.min() >= 0.02 - 1e-12
    assert cell.summary()["improvement"] > 0.3
    # a single radius: SLSQP
    single = optimize_radii(s, conditions, MATERIAL, parameterization="global", density=0.25)
    assert single.method == "slsqp"
    assert single.density == pytest.approx(0.25, rel=1e-4)
    with pytest.raises(ValueError, match="objective"):
        RadiusOptimization(s, conditions, MATERIAL, objective="weight")
    with pytest.raises(ValueError, match="where"):
        RadiusOptimization(s, conditions, MATERIAL, objective="displacement")
    with pytest.raises(ValueError, match="bounds"):
        RadiusOptimization(s, [fixed({"plane": {"x": "min"}})], MATERIAL, bounds=(0.2, 0.1))
