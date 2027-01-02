"""The sizing of struts (morphogen.lattices.sizing): the three-bar truss whose fully stressed
design is not its lightest, the trusses of least volume for a displacement in closed form,
Euler's columns, the derivatives of every limit by finite differences, and the designs that
survive the loss of any joint or strut, checked apart."""

import itertools
import math
import warnings

import numpy as np
import pytest

from morphogen.lattices import (
    Limits,
    LoadedFrame,
    damage_check,
    fixed,
    force,
    joint_hits,
    lattice_structure,
    size_struts,
    strut_hits,
)
from morphogen.lattices import sizing as module
from morphogen.lattices.buckling import StrutFrame
from morphogen.lattices.sizing import StrutSizing


def _radii(*areas):
    return np.sqrt(np.array(areas) / np.pi)


def _plane(n, held):
    """The joints of a plane structure (x, z): ``held`` clamped, the others kept in it."""
    out = np.zeros((n, 6), dtype=bool)
    out[:, [1, 3, 5]] = True
    out[held] = True
    return out


def _three_bars(stress=2000.0, load=2.0, length=100.0):
    """Three bars from a wall to a joint, loaded at 45° on either side."""
    nodes = [[-length, 0, length], [0, 0, length], [length, 0, length], [0, 0, 0]]
    frame = StrutFrame(nodes, [[0, 3], [1, 3], [2, 3]], _radii(1e-3)[0], 1e7, 0.3, 1.0)
    f = np.zeros((2, 4, 3))
    f[0, 3] = [load / math.sqrt(2), 0, -load / math.sqrt(2)]
    f[1, 3] = f[0, 3] * [-1, 1, 1]
    return LoadedFrame(frame, _plane(4, [0, 1, 2]), f)


def test_the_three_bar_truss():
    """Its least volume, 263.896 (P l / σ = 100), has the middle bar below its limit; the
    stress ratio takes this bar away, at 282.84. The joints are rigid here, the bars so
    slender that it changes a thousandth."""
    frame = _three_bars()
    options = {"limits": Limits(stress=2000.0), "bounds": _radii(1e-9, 1e-2)}
    best = size_struts(frame, tolerance=1e-5, iterations=200, **options)
    scale = 1000.0  # (the strength of 2 of the textbooks)
    assert best.volume * scale == pytest.approx(263.896, rel=3e-3) and best.converged
    areas = np.pi * best.radii**2 * scale
    np.testing.assert_allclose(areas, [0.7887, 0.4082, 0.7887], rtol=2e-2)
    stress = best.frame.whole.stress.max(axis=0)
    assert stress.max() <= 2000.0 and stress[1] < 1900.0
    full = size_struts(frame, method="ratio", iterations=3000, tolerance=1e-5, **options)
    assert full.volume * scale == pytest.approx(282.84, rel=2e-2)
    assert full.frame.whole.stress.max() == pytest.approx(2000.0, rel=1e-5)


def test_the_lightest_truss_for_a_displacement():
    """A determinate truss of least volume for the displacement ``δ`` of its load: areas as
    ``√(N n)``, here as the forces, and the volume ``(Σ |N| L)² / (P E δ)``."""
    nodes = [[0, 0, 0], [0, 0, 100.0], [150.0, 0, 0]]
    frame = StrutFrame(nodes, [[0, 2], [1, 2]], _radii(1e-2)[0], 1e6, 0.3, 1.0)
    f = np.zeros((3, 3))
    f[2, 2] = -1.0
    limits = Limits(displacement=0.05, component="z", where={"nodes": [2]})
    result = size_struts(
        LoadedFrame(frame, _plane(3, [0, 1]), f), limits=limits, bounds=_radii(1e-5, 1.0),
        tolerance=1e-6, iterations=100,
    )  # fmt: skip
    lengths = np.array([150.0, math.hypot(150, 100)])
    forces = np.array([-1.5, lengths[1] / 100.0])
    want = np.sum(np.abs(forces) * lengths) ** 2 / (1e6 * 0.05)
    assert result.volume == pytest.approx(want, rel=2e-3)
    areas = np.pi * result.radii**2
    assert areas[0] / areas[1] == pytest.approx(abs(forces[0] / forces[1]), rel=2e-2)
    u = result.frame.whole.motion[0, 2, 2]
    assert abs(u) == pytest.approx(0.05, rel=1e-5)


@pytest.mark.parametrize("ends", [None, 1.0, 2.0])
def test_columns(ends):
    """A cantilever column: by the buckling of the frame (Euler's load of twice its length), or
    by the load of the strut with the same effective length."""
    length, load, young = 100.0, 1.0, 1e6
    frame = StrutFrame([[0, 0, 0], [0, 0, length]], [[0, 1]], 1.0, young, 0.3, 1.0)
    f = np.array([[0, 0, 0], [0, 0, -load]])
    frame = LoadedFrame(frame, np.array([True, False]), f, shear=None)
    limits = Limits(factor=1.5)
    result = size_struts(frame, limits=limits, bounds=(0.1, 10.0), ends=ends, tolerance=1e-5)
    inertia = 1.5 * load * (2 * length) ** 2 / (np.pi**2 * young)
    assert result.volume == pytest.approx(length * math.sqrt(4 * np.pi * inertia), rel=1e-4)
    assert result.frame.critical_factor()[0] == pytest.approx(1.5, rel=2e-4)


def _tower(seed=0):
    rng = np.random.default_rng(seed)
    grid = np.array(list(itertools.product(range(2), range(2), range(3))), dtype=float)
    nodes = grid + 0.1 * rng.uniform(-1, 1, grid.shape)
    nodes[grid[:, 2] == 0, 2] = 0.0
    d = np.linalg.norm(grid[:, None] - grid[None], axis=2)
    i, j = np.nonzero(np.triu((d > 0) & (d < 1.5)))
    keep = grid[i, 2] + grid[j, 2] > 0
    frame = StrutFrame(nodes, np.c_[i, j][keep], 0.06, 1000.0, 0.3, 1.0)
    f = 1e-3 * rng.normal(size=(3, 12, 6))
    f[:, :, 2] -= 2e-3
    return LoadedFrame(frame, grid[:, 2] == 0, f)


@pytest.mark.parametrize("component", [None, "x"])
@pytest.mark.parametrize("grouped", [False, True])
def test_derivatives(component, grouped, monkeypatch):
    """Every limit (stress at both ends of a strut, strut and frame buckling, displacement), in
    the whole frame and in damaged ones, along random directions."""
    for name, value in (("REACH", 1e3), ("SPARSE", 0.0), ("BAND", 50.0), ("MODES", 1000)):
        monkeypatch.setattr(module, name, value)
    frame = _tower()
    limits = Limits(stress=5.0, factor=1.0, displacement=0.05, component=component)
    groups = np.arange(frame.frame.n_struts) % 5 if grouped else None
    sizing = StrutSizing(frame, limits, (0.01, 0.2), groups=groups)
    rng = np.random.default_rng(0)
    x = 2 * np.log(0.06) + 0.2 * rng.normal(size=sizing.n_groups)
    hits = [joint_hits(frame)[1], strut_hits(frame)[7]]
    design, states = sizing.evaluate(x, hits)
    values, rows = sizing._rows(design, states, 0.1)

    def flat(design, states):
        parts = [getattr(s, k).ravel() for k in ("buckling", "motion") for s in states]
        for s in states:
            n, t, *ends = design.assembly.end_forces(design.terms, s.response.motion)
            kept = 1.0 if s.state is None else s.state.kept
            both = np.array([design.stress(n, t, m) * kept for m in ends])
            assert np.allclose(np.log(np.maximum(both.max(axis=0) / 5.0, 1e-300)), s.stress)
            parts.append(np.log(np.maximum(both / 5.0, 1e-300)).ravel())
        return np.concatenate([*parts, [math.log(1.0 / m[1]) for s in states for m in s.modes]])

    every = flat(design, states)
    modes = sum(len(s.modes) for s in states)
    place = np.array([np.argmin(abs(every - v)) for v in values])
    assert np.allclose(every[place], values, rtol=0, atol=1e-10)
    assert len(set(place)) == len(place) > 100
    larger = np.concatenate([s.stress.ravel() for s in states])
    assert sum(np.abs(larger - v).min() > 1e-6 for v in values[: len(larger)]) > 5
    assert modes == np.sum(place >= len(every) - modes) >= 6
    for _ in range(3):
        q, h = rng.normal(size=sizing.n_groups), 1e-5
        up, down = (flat(*sizing.evaluate(x + s * h * q, hits)) for s in (1, -1))
        slope = ((up - down) / (2 * h))[place]
        np.testing.assert_allclose(rows @ q, slope, rtol=1e-5, atol=2e-5 * abs(slope).max())


def test_the_modes_that_a_program_gets(monkeypatch):
    """Every case that buckles the frame too early, and the nearest of the others."""
    frame = _tower()
    few = StrutSizing(frame, Limits(factor=1.0), (0.01, 0.2), ends=None)
    x = np.full(few.n_groups, 2 * np.log(0.06))
    monkeypatch.setattr(module, "MODES", 1000)
    values = sorted(v for _, v, _ in few.evaluate(x, band=1e6)[1][0].modes)
    assert len(values) == len(frame.whole.force) == 3
    monkeypatch.setattr(module, "MODES", 1)
    for k in range(3):
        few.limits = Limits(factor=(1 + 1e-3) * values[k])
        found = sorted(v for _, v, _ in few.evaluate(x, band=1e6)[1][0].modes)
        assert found == pytest.approx(values[: k + 2], rel=1e-5)


def test_programming_is_no_heavier_than_the_stress_ratio():
    frame = _tower()
    limits = Limits(stress=5.0, factor=1.5, displacement=0.01)
    options = {"limits": limits, "bounds": (0.01, 0.2)}
    best = size_struts(frame, **options)
    ratio = size_struts(frame, method="ratio", **options)
    for result in (best, ratio):
        whole = result.frame.whole
        assert whole.stress.max() <= 5.0 * (1 + 1e-9)
        assert np.linalg.norm(whole.motion[:, :, :3], axis=2).max() <= 0.01 * (1 + 1e-9)
        assert result.frame.critical_factor()[0] >= 1.5 * (1 - 1e-4)
        assert result.utilisation == pytest.approx(1.0, abs=2e-3) and result.converged
    assert best.volume < 0.97 * ratio.volume
    again = size_struts(frame, start=ratio.radii, **options)
    assert again.volume == pytest.approx(best.volume, rel=2e-2)


@pytest.mark.parametrize("hits", ["joints", "struts"])
def test_designs_that_survive_any_loss(hits):
    frame = _tower(2)
    limits = Limits(stress=5.0, factor=1.5)
    options = {"limits": limits, "bounds": (0.01, 0.2), "ratio": 4.0}
    whole = size_struts(frame, **options)
    safe = size_struts(frame, hits=hits, **options)
    assert safe.converged and safe.report.fails.sum() == 0
    assert safe.volume > 1.02 * whole.volume and 0 < len(safe.working) <= safe.report.n_hits
    fresh = LoadedFrame(safe.structure(), frame.held, frame.loads)
    check = damage_check(fresh, limits=limits, hits=hits, factors=True)
    assert not check.fails.any()
    assert check.stress.max() <= 5.0 * (1 + 1e-9) and check.factor.min() >= 1.5 * (1 - 1e-4)
    assert damage_check(whole.frame, limits=limits, hits=hits).fails.any()
    # the areas within a ratio of 4 at each joint, for both
    for result in (whole, safe):
        a = np.log(result.radii**2)
        for joint in range(frame.n_joints):
            here = a[(frame.frame.struts == joint).any(axis=1)]
            if len(here):
                assert np.ptp(here) <= math.log(4.0) + 1e-6


def test_a_lattice_sized_in_groups():
    lattice = lattice_structure((3, 1, 1), 10.0, ("cubic", "bcc"), 0.6)
    tip = {"plane": {"x": "max"}}
    cases = [[force(tip, [0, 0, -90.0])], [force(tip, [0, 40.0, 0])]]
    heard = []
    result = size_struts(
        lattice, fixed({"plane": {"x": "min"}}), cases, {"young": 70e3, "poisson": 0.33},
        limits={"stress": 200.0, "factor": 1.5}, bounds=(0.1, 2.0), groups=lattice.family,
        progress=heard.append,
    )  # fmt: skip
    for family in range(2):
        assert np.ptp(result.radii[lattice.family == family]) < 1e-12
    sized = result.structure()
    np.testing.assert_allclose(sized.radii, result.radii)
    assert type(sized) is type(lattice) and len(heard) == len(result.history)
    s = result.summary()
    assert s["struts"] == lattice.n_struts and s["volume"] == result.volume and "hits" not in s
    assert s["mass"] == pytest.approx(result.mass)
    plotted = pytest.importorskip("matplotlib") and result.plot()
    plotted.figure.canvas.draw()


def test_limits_out_of_reach_and_wrong_arguments():
    frame = _tower()
    with pytest.warns(RuntimeWarning, match="largest radius"):
        result = size_struts(frame, limits={"stress": 5.0}, bounds=(0.001, 0.003))
    assert not result.converged and result.utilisation > 1
    good = {"limits": {"stress": 5.0}, "bounds": (0.01, 0.1)}
    for change, message in (
        ({"limits": {}}, "at least one"),
        ({"bounds": (0.1, 0.01)}, "bounds"),
        ({"ratio": 0.5}, "ratio"),
        ({"groups": [1, 2]}, "groups"),
        ({"method": "magic"}, "method"),
        ({"hits": "cells"}, "hits"),
    ):
        with pytest.raises(ValueError, match=message):
            size_struts(frame, **{**good, **change})
    with pytest.raises(ValueError, match="supports"):
        size_struts(frame.frame, **good)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        size_struts(frame, **good)
