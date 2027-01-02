"""Stayed lattices (:mod:`morphogen.lattices.stayed`, docs/theory.md §495): their geometry, the
loads of their two modes against closed forms, and their path between two platens."""

import numpy as np
import pytest
import scipy.optimize as opt

from morphogen.lattices import FilledLattice, StayedLattice, linear_buckling, platens, press
from morphogen.lattices.buckling import BucklingModel, _eigen
from morphogen.lattices.nonlinear import NonlinearFrame
from morphogen.lattices.stayed import KINDS

E = 3500.0


def _cell(**kwargs):
    """The single cell of Ou et al. (2024): 50 mm, walls of 1.2 x 8 mm, stays of 0.4 mm."""
    return StayedLattice(**{"columns": 1, "rows": 1, "width": 50.0, "height": 50.0,
                            "thickness": 1.2, "stay_depth": 0.8, **kwargs})  # fmt: skip


def test_the_struts_of_a_stayed_lattice():
    lattice = StayedLattice(5, 3)
    frame = lattice.frame(E, 0.35, 1.24e-3)
    kinds = frame.metadata["kinds"]
    assert np.bincount(kinds).tolist() == [2 * 15, 2 * 15, 4 * 15]
    assert KINDS == ("column", "arm", "stay")
    assert np.ptp(frame.nodes, axis=0) == pytest.approx([100.0, 60.0, 0.0])
    assert frame.flats[kinds == 0] == pytest.approx(np.tile([0.8, 8.0], (30, 1)))
    assert frame.flats[kinds == 2] == pytest.approx(np.tile([0.4, 4.0], (60, 1)))
    assert frame.lengths()[kinds == 2] == pytest.approx(np.hypot(10.0, 10.0))
    # the columns go from a platen to the other, the cross-arms of a row in one line
    used = np.bincount(frame.struts[kinds < 2].ravel(), minlength=frame.n_nodes)
    ends = np.r_[frame.metadata["bottom"], frame.metadata["top"]]
    assert used[ends].tolist() == [1] * 10 and (used == 4).sum() == 15
    # the volume: the crossings once, by the struts less one square of walls per cell
    square = 15 * 0.8**2 * 8.0
    assert lattice.volume() == pytest.approx(frame.volume() - square)
    rounded = StayedLattice(5, 3, fillet=1.11)
    assert rounded.volume() - lattice.volume() == pytest.approx(15 * 8.0 * (4 - np.pi) * 1.11**2)
    bare = StayedLattice(5, 3, stay_depth=0.0).frame(E)
    assert set(bare.metadata["kinds"]) == {0, 1} and bare.n_nodes == frame.n_nodes


@pytest.mark.parametrize(
    "kwargs, match",
    [({"columns": 0}, "one column"), ({"width": 0.0}, "width"), ({"stay_depth": 9.0}, "depth"),
     ({"arm": -1.0}, "cross-arms"), ({"fillet": -1.0}, "fillet")],
)  # fmt: skip
def test_what_a_stayed_lattice_refuses(kwargs, match):
    with pytest.raises(ValueError, match=match):
        StayedLattice(**kwargs)


def test_a_column_without_stays_buckles_in_a_c():
    """Cross-arms tied to nothing hold nothing: Euler's load, pinned or clamped."""
    frame = _cell(stay_depth=0.0).frame(E)
    euler = np.pi**2 * E * 8.0 * 1.2**3 / 12.0 / 50.0**2
    for ends, factor in (("pinned", 1.0), ("clamped", 4.0)):
        found = linear_buckling(frame, platens(frame, ends=ends), modes=1, shear="none",
                                joints="none")  # fmt: skip
        pressed = found.reaction(frame.metadata["top"])
        assert abs(pressed[0]) < 1e-9 * abs(pressed[1])
        assert -pressed[1] * found.critical == pytest.approx(factor * euler, rel=1e-3)
    with pytest.raises(ValueError, match="pinned, clamped"):
        platens(frame, ends="free")


def test_stays_that_do_not_stretch_give_the_double_s():
    """Stays that do not stretch hold the tips of the cross-arm: the column buckles in two half
    waves, its middle turning against the two halves of the cross-arm, pinned at their tips:
    ``2 (2 E I / l) f(ψ) + 12 E I / l = 0``, ``f = ψ² sin ψ / (sin ψ - ψ cos ψ)``, ``ψ = (l / 2)
    √(P / E I)`` (l = b, the same walls). The axial force of the stays is left out."""
    frame = _cell(stay=1e-3).frame(E)
    kinds = frame.metadata["kinds"]
    frame.young[kinds == 2] = 1e7  # stiff along, no bending stiffness
    model = BucklingModel(frame, 8, shear="none", joints="none")
    conditions = platens(frame)
    _, forces, free, _ = model.static(conditions)
    alone = np.where(kinds[model.mesh.strut] == 0, -1.0, 0.0)
    ke = model.assemble(model.ke)[free][:, free].tocsc()
    kg = model.assemble(model.geometric(alone))[free][:, free].tocsc()
    factors, _ = _eigen(ke, kg, 3)

    def balance(psi):
        return psi**2 * np.sin(psi) + 3.0 * (np.sin(psi) - psi * np.cos(psi))

    psi = opt.brentq(balance, np.pi, 4.4)
    bending = E * 8.0 * 1.2**3 / 12.0
    assert np.min(np.abs(factors / (4.0 * psi**2 * bending / 50.0**2) - 1.0)) < 2e-3
    assert factors[0] > 3.9 * np.pi**2 * bending / 50.0**2  # no C mode below it
    assert forces[kinds[model.mesh.strut] == 2].max() < 0.0  # the stays are pressed too


def test_the_printed_shapes():
    lattice = StayedLattice(3, 2)
    model = NonlinearFrame(lattice.frame(E), 8, joints="none")
    x = model.X
    column = (x[:, 0] == 10.0) & (x[:, 1] <= 20.0)
    arm = (x[:, 1] == 10.0) & (x[:, 0] <= 20.0)
    c = lattice.shape(x, c=0.2, cells=[(0, 0)])
    assert c[column, 0] == pytest.approx(0.2 * np.sin(np.pi * x[column, 1] / 20.0))
    assert np.abs(c[:, 1:]).max() == 0.0 and np.abs(c[x[:, 0] > 20.0]).max() == 0.0
    s = lattice.shape(x, s=0.4)
    assert np.abs(s).max() == pytest.approx(0.4, rel=1e-3)
    # the two lines turn together at their crossing
    step = 1e-4
    around = np.array([[10.0, 10.0 + step, 0.0], [10.0 + step, 10.0, 0.0]])
    turned = lattice.shape(around, s=0.4)
    assert turned[1, 1] == pytest.approx(-turned[0, 0]) and turned[1, 1] > 0.0
    # the ends, hence the stays, do not move
    stays = np.unique(model.elements[model.mesh.strut >= 24])
    assert arm.any() and np.abs(s[stays]).max() < 1e-12
    with pytest.raises(ValueError, match="no cell"):
        lattice.shape(x, c=0.1, cells=[(3, 0)])


def test_a_stayed_cell_bears_more_than_its_column():
    """Between its platens in large rotations: the bare column levels off at Euler's load, the
    stayed one goes above the load of the double S of a column alone (four times Euler's)."""
    euler = np.pi**2 * E * 8.0 * 1.2**3 / 12.0 / 50.0**2
    bare = press(_cell(stay_depth=0.0).frame(E), 0.4, steps=10)
    assert bare.force[-1] == pytest.approx(euler, rel=0.02)
    start = press(_cell(stay_depth=0.0).frame(E), 1e-3, steps=1)
    assert start.stiffness == pytest.approx(E * 1.2 * 8.0 / 50.0, rel=0.02)
    stayed = press(_cell().frame(E), 0.3, steps=10)
    assert 4.0 * euler < stayed.peak < 6.5 * euler
    assert stayed.at_peak < 0.3
    # a cell printed with the shape of its modes never snaps: softer, its load still rising
    cell = _cell()
    shaped = press(cell.frame(E), 0.3, steps=10, imperfection=lambda x: cell.shape(x, 0.2, 0.4))
    assert shaped.stiffness < 0.8 * stayed.stiffness
    assert shaped.peak < stayed.peak and shaped.at_peak == pytest.approx(0.3)


def test_the_imperfections_of_a_path():
    frame = StayedLattice(2, 1).frame(E)
    lattice = FilledLattice(frame, elements=4)
    shift = lattice.wavy(1e-3)
    assert np.abs(shift[:, 2]).max() == 0.0
    assert np.array_equal(shift, lattice.wavy(1e-3))
    low = np.abs(shift[lattice.chains[0]]).max()  # a strut of a half cell, and the whole
    assert 0.0 < low <= 1e-3 * (10.0 + 20.0)
    short = press(frame, 0.01, elements=4, steps=1, imperfection=shift)
    assert short.lattice.X == pytest.approx(lattice.X + shift[:, :2])
    with pytest.raises(ValueError, match="translations"):
        press(frame, 0.01, elements=4, imperfection=shift[:-1])
