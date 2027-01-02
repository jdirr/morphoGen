"""The crushing of layers in series and the grading for limits of stress (theory notes,
§459), against closed forms and against stacks crushed by finite elements."""

import numpy as np
import pytest

from morphogen.homogenization import CrushLayer, graded_design, stack_curve


def foam(level, locking, height=1.0, density=None, elastic=0.02, points=400):
    """A curve of closed form: linear up to ``level``, then ``level / (1 - x)`` with ``x``
    the compression beyond the elastic one over ``locking``."""
    e = np.linspace(0.0, 0.9 * locking, points)
    s = np.where(e < elastic, level * e / elastic, level / (1.0 - (e - elastic) / locking))
    return CrushLayer(height, e, s, density, name=f"{level:g}")


def serrated(peak=2.0, trough=0.8):
    """A row of cells: a peak at 0.05, a plateau from 0.1 to 0.6, a densification."""
    e = np.array([0.0, 0.05, 0.1, 0.6, 0.7, 0.8])
    return CrushLayer(5.0, e, np.array([0.0, peak, trough, trough, 4.0, 12.0]), 0.1, name="row")


def lattices():
    """Lattices of five relative densities: their plateaus and their compressions."""
    levels = {0.05: 0.3, 0.1: 0.9, 0.15: 1.7, 0.2: 2.6, 0.3: 5.0}
    return [foam(s, 0.9 - 0.4 * r, 1.0, r) for r, s in levels.items()]


def test_layers_whose_stress_rises():
    """Without a fall of the stress, the compression of the stack at a stress is the mean of
    those of the layers at that stress, weighted by their heights."""
    a, b = foam(1.0, 0.8, 10.0, 0.1), foam(3.0, 0.7, 20.0, 0.2)
    found = stack_curve([a, b])
    for stress in (0.5, 2.0, 5.0, 7.9):
        by_hand = sum(x.height * np.interp(stress, x.stress, x.strain) for x in (a, b)) / 30.0
        assert np.interp(stress, found.stress, found.strain) == pytest.approx(by_hand, rel=1e-9)
    swapped = stack_curve([b, a])  # the order does not matter
    assert swapped.strain == pytest.approx(found.strain) and swapped.order() == [1, 0]
    assert found.order() == [0, 1] and found.height == 30.0 and found.mass == pytest.approx(5.0)
    assert found.ended[0] == pytest.approx(a.stress[-1])
    assert found.stress[-1] == pytest.approx(b.stress[-1])
    halted = stack_curve([a, b], beyond="stop")
    assert halted.stress[-1] == pytest.approx(a.stress[-1]) and halted.ended[1] is None
    assert found.absorption().density == pytest.approx(5.0 / 30.0)
    assert len(found.rows()) == len(found.path_strain)
    assert found.rows()[-1]["compression of 1"] == pytest.approx(a.strain[-1])


def test_rows_of_one_kind_fall_one_after_the_other():
    """Four rows with a peak: four peaks of the same height, the energy of each row."""
    row = serrated()
    found = stack_curve([row] * 4)
    assert found.order() == [0, 1, 2, 3]
    s = found.path_stress
    peaks = np.flatnonzero((s[1:-1] >= s[:-2]) & (s[1:-1] > s[2:])) + 1
    assert s[peaks] == pytest.approx([2.0] * 4)
    # along the path of equilibrium, the work is that of the rows; the test that drives the
    # displacement gives more, what the snaps dissipate
    own = np.trapezoid(row.stress, row.strain)
    assert np.trapezoid(s, found.path_strain) == pytest.approx(own, rel=1e-12)
    driven = np.trapezoid(found.stress, found.strain)
    assert driven > own and np.all(np.diff(found.strain) >= 0)
    assert found.strain[-1] == pytest.approx(row.strain[-1])
    # while the first row falls to its plateau, the others unload along their elastic slope
    k = int(np.argmax(found.layer_strain[:, 0] >= 0.1))
    assert found.path_stress[k] == pytest.approx(0.8)
    assert found.layer_strain[k, 1:] == pytest.approx([0.05 * 0.8 / 2.0] * 3)


def test_the_weakest_layer_crushes_first():
    weak, strong = serrated(2.0, 0.8), serrated(3.0, 1.5)
    found = stack_curve([strong, weak, strong])
    assert found.order()[0] == 1
    # the strong rows yield once the weak one has been densified up to their peak
    first = int(np.argmax(found.layer_strain[:, 0] > 0.0501))
    assert found.path_stress[first - 1] == pytest.approx(3.0)
    at = np.interp(3.0, weak.stress[3:5], weak.strain[3:5])
    assert found.layer_strain[first - 1, 1] == pytest.approx(at)


def test_a_layer_of_another_wall():
    """A wall twice as heavy, with an exponent: its stresses, its energy, its density."""
    row = serrated()
    thick = row.scaled(2.0, 1.31, name="thick")
    assert thick.stress == pytest.approx(row.stress * 2.0**1.31)
    assert thick.density == 0.2 and thick.stiffness == pytest.approx(row.stiffness * 2.0**1.31)
    assert thick.energy_until(1e9) == pytest.approx(row.energy_until(1e9) * 2.0**1.31)
    assert row.energy_until(2.0) == pytest.approx(0.5 * 0.05 * 2.0)  # up to the peak
    after = 0.5 * 0.05 * 2.0 + 0.5 * 0.05 * 2.8 + 0.5 * 0.8  # then the plateau
    rise = 0.1 * 1.7 / 3.2
    assert row.energy_until(2.5) == pytest.approx(after + 0.5 * (0.8 + 2.5) * rise)
    assert row.energy_until(0.0) == 0.0


def test_the_zones_of_published_tubes():
    """Tubes whose wall thickens from one end to the other (Lv et al. 2027, Table 5), each
    zone crushed with the force of the uniform tube of its thickness: within 5 % of the tube of
    uniform wall of the same mass, where their simulations absorb a fifth more."""
    lattice = 1.69  # the energy of the filler alone (kJ)
    uniform = {6: 6.56, 8: 8.79}
    exponent = np.log((uniform[8] - lattice) / (uniform[6] - lattice)) / np.log(8 / 6)
    assert exponent == pytest.approx(1.31, abs=0.01)
    e = np.array([0.0, 1e-3, 0.9])  # a steady force up to the stroke of 180 mm on 200
    one = CrushLayer(200.0 / 5, e, np.array([0.0, 1.0, 1.0]), 1.0)
    for plies, simulated in (((2, 4, 6, 8, 10), 7.95), ((4, 6, 8, 10, 12), 10.80)):
        mean = np.mean(plies)
        found = stack_curve([one.scaled(p / mean, exponent) for p in plies]).absorption()
        flat = stack_curve([one] * 5).absorption()
        zoned = (uniform[mean] - lattice) * found.absorbed / flat.absorbed + lattice
        assert 0.97 < found.absorbed / flat.absorbed < 1.08
        assert zoned < 1.05 * uniform[mean] < simulated


def test_one_limit_wants_one_layer():
    """Under one limit of stress the best stack is the best uniform layer: no grading."""
    family = lattices()
    for minimize in ("mass", "height"):
        for limit in (0.8, 2.0, 4.0):
            found = graded_design(family, [(10.0, limit)], minimize=minimize)
            assert len(found.layers) == 1 and found.saving == pytest.approx(0.0, abs=1e-9)
            per = [x.energy_until(limit) / (x.density if minimize == "mass" else 1.0)
                   for x in family]  # fmt: skip
            assert found.layers[0].name == family[int(np.argmax(per))].name
            assert found.absorbed[0] == pytest.approx(10.0)


def test_several_limits_want_a_grading():
    """A light shock under a low stress, a heavy one under a higher one."""
    family = lattices()
    wanted = [(2.0, 0.6), (10.0, 2.0), (30.0, 6.0)]
    found = graded_design(family, wanted)
    assert 1 < len(found.layers) <= 3 and found.saving > 0.1
    assert [x.name for x in found.layers] == sorted((x.name for x in found.layers), key=float)
    # each energy is absorbed before its limit, read on the curve of the stack itself
    u, s = found.curve.path_strain * found.height, found.curve.path_stress
    for (energy, limit), absorbed in zip(wanted, found.absorbed, strict=True):
        k = int(np.argmax(s >= limit))  # the last step, cut at the limit itself
        end = np.interp(limit, s[k - 1 : k + 1], u[k - 1 : k + 1])
        work = np.trapezoid(np.append(s[:k], limit), np.append(u[:k], end))
        assert work == pytest.approx(absorbed, rel=1e-3) and absorbed >= energy * (1 - 1e-6)
    # no mixture drawn at random that meets the limits is lighter
    rng = np.random.default_rng(0)
    per = np.array([[x.energy_until(limit) for _, limit in wanted] for x in family])
    shares = rng.dirichlet(np.full(5, 0.5), 20000)
    scale = np.max(np.array([w for w, _ in wanted]) / (shares @ per), axis=1)
    mass = scale * (shares @ np.array([x.density for x in family]))
    assert found.mass <= mass.min() * (1 + 1e-9) and mass.min() < 1.1 * found.mass
    # whole rows of cells, and a height that leaves no room
    rows = graded_design(family, wanted, row=5.0)
    assert all(x.height % 5.0 == pytest.approx(0.0) for x in rows.layers)
    assert rows.mass >= found.mass and [r["layer"] for r in rows.rows()]
    short = graded_design(family, wanted, minimize="height")
    assert short.height <= found.height
    with pytest.raises(ValueError, match="no stack of these candidates"):
        graded_design(family, wanted, height=0.5 * short.height)


def test_what_is_refused():
    row = serrated()
    with pytest.raises(ValueError, match="positive height"):
        row.of_height(0.0)
    with pytest.raises(ValueError, match="positive stress"):
        CrushLayer(1.0, [0.0, 0.1, 0.2], [0.0, 1.0, -0.1])
    with pytest.raises(ValueError, match="one of rigid, stop"):
        stack_curve([row], beyond="further")
    with pytest.raises(ValueError, match="at least one layer"):
        stack_curve([])
    with pytest.raises(ValueError, match="density of every candidate"):
        graded_design([CrushLayer(1.0, row.strain, row.stress)], [(1.0, 1.0)])
    with pytest.raises(ValueError, match="mass or height"):
        graded_design([row], [(1.0, 1.0)], minimize="cost")
    with pytest.raises(ValueError, match="a positive energy and a positive stress"):
        graded_design([row], [(1.0, 0.0)])


def bowed_rows(radii, strain, steps):
    """The crush of rows of two inclined struts between stiff floors, in large rotations:
    strains over a height of 1 per row, forces."""
    from morphogen.lattices.buckling import StrutFrame
    from morphogen.lattices.nonlinear import NonlinearFrame

    nodes, struts, sizes, tops = [], [], [], []
    for k, r in enumerate(radii):
        nodes += [(-5.0, 0, k), (5.0, 0, k), (0, 0, k + 1.0)]
        struts += [(3 * k, 3 * k + 2), (3 * k + 1, 3 * k + 2)]
        sizes += [r, r]
        if k:  # the floor that the top of the row below pushes
            struts += [(3 * k - 1, 3 * k), (3 * k - 1, 3 * k + 1)]
            sizes += [2.0, 2.0]
        tops.append(3 * k + 2)
    frame = NonlinearFrame(
        StrutFrame(np.array(nodes, dtype=float), struts, sizes, 1000.0, 0.3, 1.0),
        elements=6, joints="none",
    )  # fmt: skip
    fixed = {frame.dof(n, c): 0.0 for n in range(frame.n_nodes) for c in (1, 3, 5)}
    fixed |= {frame.dof(n, c): 0.0 for n in (0, 1) for c in (0, 2, 4)}
    fixed |= {frame.dof(n, c): 0.0 for n in tops for c in (0, 4)}
    path = frame.path(
        fixed, {frame.dof(tops[-1], 2): -1.0}, strain * len(radii), steps=steps, grow=1.0
    )
    assert path.lam[-1] == pytest.approx(strain * len(radii))
    return path.lam / len(radii), np.abs(path.force)


def test_rows_of_struts_that_snap():
    """Three rows that snap through one after the other, against the same rows in one frame
    followed in large rotations: the energy, the peaks and the falls."""
    radii = (0.2, 0.3, 0.25)
    layers = [CrushLayer(1.0, *bowed_rows([r], 2.5, 250), density=r**2) for r in radii]
    curve = stack_curve(layers)
    strain, force = bowed_rows(radii, 1.35, 200)
    grid = np.linspace(0.0, 1.35, 2000)
    whole, series = (np.interp(grid, *c) for c in ((strain, force), (curve.strain, curve.stress)))
    assert np.trapezoid(series, grid) == pytest.approx(np.trapezoid(whole, grid), rel=0.01)
    for low, high in ((0.0, 0.5), (0.5, 0.9), (0.9, 1.35)):  # one peak each
        part = (grid >= low) & (grid < high)
        assert series[part].max() == pytest.approx(whole[part].max(), rel=0.015)
    assert np.abs(series - whole).mean() < 0.03 * whole.max()
    assert curve.order() == [0, 2, 1]
