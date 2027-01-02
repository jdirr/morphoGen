"""The joints of a lattice fitted on its solid cell (:mod:`morphogen.lattices.jointfit`,
docs/theory.md §502)."""

import numpy as np
import pytest

from morphogen.homogenization.elastic_modes import elastic_modes
from morphogen.lattices import (
    analyze,
    effective_stiffness,
    fit_joints,
    fit_kinds,
    fixed,
    force,
    solid_stiffness,
    zoned_lattice,
)
from morphogen.lattices.zones import cell_kind

MATERIAL = {"young": 1.0, "poisson": 0.3}


def _cell(orientation="regular"):
    spec = {"module": "expanded_octahedron", "radius": [0.075, 0.0425]}
    return cell_kind({**spec, "orientation": orientation}).cell()


@pytest.mark.parametrize("on", ["modes", "E1", ("E1", "G23")])
def test_a_factor_is_found_again(on):
    """Given the stiffness of a frame with joints of a known factor as its solid, the fit
    gives this factor back."""
    s = _cell()
    target = effective_stiffness(s, MATERIAL, factor=1.37).stiffness
    f = fit_joints(s, MATERIAL, on=on, solid=target)
    assert f.factor == pytest.approx(1.37, rel=1e-4) and f.within
    assert f.errors()["beams"] < 1e-4 < f.errors()["usual"]
    assert f.options["factor"] == f.factor


def test_solids_outside_the_frames():
    """A solid softer than plain beams, or stiffer than rigid ends, takes the nearest."""
    s = _cell()
    plain = effective_stiffness(s, MATERIAL, joints="none").stiffness
    rigid = effective_stiffness(s, MATERIAL, joints="rigid").stiffness
    soft, stiff = (fit_joints(s, MATERIAL, solid=c) for c in (0.9 * plain, 1.1 * rigid))
    assert not soft.within and not stiff.within
    assert np.allclose(soft.beams, plain, rtol=1e-4, atol=1e-6 * plain.max())
    assert np.allclose(stiff.beams, rigid, rtol=2e-2, atol=1e-3 * rigid.max())


def test_the_solid_of_the_octahedron():
    """On this cell, whose struts meet few others, the usual joints are too stiff and plain
    beams too soft in shear: the fit on the modes is right on their mean, that on E1 on E1."""
    s = _cell()
    solid = solid_stiffness(s, MATERIAL, shape=40, tol=1e-4, corrected=True)
    assert solid[1] == pytest.approx(0.1613, abs=1.5e-3)  # the density of a fine image
    f = fit_joints(s, MATERIAL, solid=solid)
    assert f.within and 1.1 < f.factor < 1.4
    modes = elastic_modes(f.solid)
    assert np.log(modes.ratios(f.beams)).mean() == pytest.approx(0.0, abs=1e-4)
    assert np.log(modes.ratios(f.plain)).mean() < -0.05
    assert np.log(modes.ratios(f.usual)).mean() > 0.05
    along = fit_joints(s, MATERIAL, solid=solid, on="E1")
    rows = {row["model"]: row for row in along.table()}
    assert rows["beams"]["E1"] == pytest.approx(rows["solid"]["E1"], rel=1e-4)
    assert along.factor < f.factor  # its stretches need less than its shears
    assert along.summary()["on"] == ["E1"]
    loads = [fixed({"plane": {"z": "min"}}), force({"plane": {"z": "max"}}, [0, 0, -1.0])]
    fitted, usual = (analyze(s, loads, MATERIAL, **o) for o in (f.options, {}))
    assert fitted.compliance > usual.compliance


def test_the_kinds_of_a_structure():
    """Each kind of cells of a zoned lattice gets its own factor, in the size that it has."""
    thin = cell_kind({"module": "expanded_octahedron", "radius": [0.075, 0.0425]})
    s = zoned_lattice((2, 1, 1), 10.0, [thin.scaled(10.0), thin.scaled(18.0)], {"axis": "x"})
    fits = fit_kinds(s, MATERIAL, shape=24, tol=1e-3)
    assert len(fits) == 2 and fits[1].density > 2 * fits[0].density
    assert fits[0].factor != fits[1].factor


def test_refusals():
    with pytest.raises(ValueError, match="on: modes"):
        fit_joints(_cell(), MATERIAL, on="nu12", solid=np.eye(6))
