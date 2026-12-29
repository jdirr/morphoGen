"""The drop-tower tests of a printed lattice (morphogen.validation.drop_tower): its data (the
speeds inferred again, the relaxation of the solid in plane strain, the ribs of the drawings),
the stiffness of the frame, the slowest impact at a coarse step, and the three impacts
against the tests: the peaks, their growth with the speed, when the ribs would touch."""

from __future__ import annotations

import numpy as np
import pytest

from morphogen.design import is_valid_quadrant
from morphogen.validation import drop_tower as dt


def test_data():
    for momentum, test in dt.TESTS.items():
        assert dt.inferred_speed(momentum) == pytest.approx(test["speed"], rel=2e-3)
        assert dt.inferred_speed(momentum, computed=False) == pytest.approx(test["speed"], rel=0.03)
        # the least impulse: a striker that stays (N I* = 1)
        assert test["impulse"] > 1 / dt.LAYERS
    assert sum(e for e, _ in dt.RELAXATION) == pytest.approx(1544.1)
    assert len(set(dt.BEST_CELLS)) == 10 and all(map(is_valid_quadrant, dt.BEST_CELLS))
    with pytest.raises(ValueError, match="momentum"):
        dt.inferred_speed(12.0)


def test_solid():
    """The plane-strain modulus at once and relaxed, by its closed form ``4 μ (3 K + μ) / (3 K
    + 4 μ)``; between them, that of the shear modulus relaxed until then."""
    form = lambda mu: 4 * mu * (3000 + mu) / (3000 + 4 * mu)  # noqa: E731
    law = dt.solid()
    sudden = 0.2 * (1544.1 + 1.2) / 1.2
    assert law.instantaneous == pytest.approx(form(sudden), rel=1e-3)
    assert law.relaxed == pytest.approx(form(0.2), rel=1e-2)
    stiff = dt.solid("measured").instantaneous
    assert stiff == pytest.approx(form(1545.3 / 3), rel=1e-3) and stiff / law.instantaneous > 1.6
    with pytest.raises(ValueError, match="reading"):
        dt.solid("neither")


def test_lattice():
    nodes, struts = dt.lattice()
    rib = dt.LATTICE["rib"]
    assert np.ptp(nodes, axis=0) == pytest.approx([17 * rib, 5.5 * 3**0.5 * rib, 0.0])
    lengths = np.linalg.norm(nodes[struts[:, 0]] - nodes[struts[:, 1]], axis=1) / rib
    assert set(np.round(lengths, 9)) == {1.0, 2.0}
    assert len({tuple(sorted(s)) for s in struts.tolist()}) == len(struts)
    # inclined ribs turn the cells inwards: a negative Poisson's ratio
    frame = dt.specimen(elements=1)
    fixed, driven = dt.conditions(frame)
    path = frame.path(fixed, driven, 0.01, steps=1)
    middle = np.abs(frame.X[:, 1] - 0.5 * np.ptp(frame.X[:, 1])) < rib
    sides = [middle & (frame.X[:, 0] < rib), middle & (frame.X[:, 0] > 16 * rib)]
    left, right = (path.translations[-1][side, 0].mean() for side in sides)
    assert left > 0 > right


def test_slowest_impact():
    """With beams alone (no joints) and coarse steps."""
    frame = dt.specimen(elements=1, joints=0.0)
    drop = dt.impact(10.5, frame=frame, steps=10, duration=4e-3)
    assert drop.info["stiffness"] == pytest.approx(164, rel=0.02)
    assert drop.peak_force == pytest.approx(12.5, rel=0.03) and drop.info["touch"] is None
    # in small strains nearly: the estimate by the stiffness, a little above
    quick = dt.estimate(10.5, drop.info["stiffness"])
    assert 1.0 < quick.peak_force / drop.peak_force < 1.2
    (row,) = dt.compare({10.5: drop})
    assert row["measured"] == 11.76 and row["morphogen"] == drop.peak_force
    assert row["paper / measured"] == pytest.approx(1.022, abs=1e-3)
    gaps = dt.clearance(frame, drop.response.translations)
    assert gaps[0] > gaps[-1] > 0.0


@pytest.mark.slow
def test_three_impacts():
    """Nothing fitted: peaks above the tests by 15 to 26 %, growing with the speed as theirs."""
    frame = dt.specimen()
    durations = {10.5: 3.5e-3, 34.0: 3.5e-3, 103.0: 5.2e-3}
    drops = {m: dt.impact(m, frame=frame, duration=t) for m, t in durations.items()}
    rows = dt.compare(drops)
    ratios = np.array([row["morphogen / measured"] for row in rows])
    assert ratios == pytest.approx([1.26, 1.26, 1.15], abs=0.02)
    peaks = np.array([row["morphogen"] for row in rows])
    tests = np.array([row["measured"] for row in rows])
    assert peaks / peaks[0] == pytest.approx(tests / tests[0], rel=0.1)
    # the ribs buckle: the stiffness alone would let the force grow with the speed
    quick = np.array([dt.estimate(m, drops[m].info["stiffness"]).peak_force for m in durations])
    assert quick[2] / quick[0] > 1.5 * tests[2] / tests[0]
    assert drops[10.5].info["touch"] is None and drops[34.0].info["touch"] is None
    assert drops[103.0].info["touch"] > 2 * drops[103.0].peak_time
