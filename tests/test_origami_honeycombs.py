"""The honeycombs of Schiavone and McShane (2027) (morphogen.validation.origami_honeycombs,
docs/case_origami_honeycombs.md): their geometries, the order and the ratios of their moduli with
the sides free or held, the stored map and curves against a few recomputed points."""

import numpy as np
import pytest

from morphogen.validation import origami_honeycombs as oh


def test_geometries():
    """The density of the article, about a tenth, and the directions of the folding."""
    for name in oh.GEOMETRIES:
        theory = oh.honeycomb(name).theory()
        assert 0.06 < theory["volume_fraction"] < 0.16, name
        assert theory["nu31_kinematic"] < 0.0 < theory["nu32_kinematic"]
    assert oh.honeycomb((60.0, 49.1)) == oh.honeycomb("A")


def test_moduli_of_a_coarse_cell():
    """Held sides stiffen in the order of the article, for geometry C, whose walls stretch:
    the ratios of the moduli are those of its Table 2 within 15 %, on a coarse mesh."""
    found = oh.moduli("C", (4, 4), through=1)
    published = dict(zip(oh.HELD, oh.PUBLISHED["C"], strict=True))
    assert found["free"] < found["x"] < found["y"] <= found["xy"]
    for side in ("x", "y", "xy"):
        ratio = found[side] / found["free"]
        assert ratio == pytest.approx(published[side] / published["free"], rel=0.15), side
    assert found["nu_zx"] < 0.0 < found["nu_zy"]


def test_stored_map_and_curves():
    stored = oh.computed_map()
    assert stored["free"].shape == (len(stored["facet_angle"]), len(stored["fold_angle"]))
    for name in oh.HELD:
        assert np.all(np.isfinite(stored[name])) and np.all(stored[name] > 0.0)
    for low, high in (("free", "x"), ("free", "y"), ("x", "xy"), ("y", "xy")):
        assert np.all(stored[low] <= stored[high] * (1 + 1e-9))
    curves = oh.computed_curves()
    wanted = {("A", "free", "smooth"), ("A", "free", "rough"), ("A", "y", "rough")}
    assert wanted | {("C", "free", "rough"), ("C", "y", "rough")} <= set(curves)
    for curve in curves.values():
        assert curve["strain"][0] == curve["stress"][0] == 0.0
        assert np.all(np.diff(curve["strain"]) > 0.0) and np.all(curve["stress"][1:] > 0.0)


@pytest.mark.slow
def test_a_point_of_the_map():
    stored = oh.computed_map()
    row, column = 2, 3
    at = (stored["fold_angle"][column], stored["facet_angle"][row])
    again = oh.stiffening_map([at[0]], [at[1]])[0]
    for name in oh.HELD:
        assert again[name] == pytest.approx(stored[name][row, column], rel=1e-4)
