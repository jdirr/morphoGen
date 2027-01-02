"""The strains of a specimen layer by layer (§521): affine layers, rigid turns, a folding column, a
tube of cells in closed form, pictures, and the definitions of Song et al. (2027) written out."""

import math

import numpy as np
import pytest

from morphogen.homogenization import (
    AxialBending,
    LayerStrains,
    folding_path,
    held_offset,
    layer_strains,
)


def ring_nodes(levels, n=24, radius=2.0):
    """The nodes of a tube of axis z at the given ``levels``."""
    a = 2.0 * np.pi * np.arange(n) / n
    ring = np.stack([radius * np.cos(a) + 1.0, radius * np.sin(a) - 3.0], axis=1)
    return np.concatenate([np.column_stack([ring, np.full(n, z)]) for z in levels])


def rotation(angle, axis=1):
    c, s = math.cos(angle), math.sin(angle)
    i, j = (axis + 1) % 3, (axis + 2) % 3
    out = np.eye(3)
    out[i, i] = out[j, j] = c
    out[j, i], out[i, j] = s, -s
    return out


@pytest.mark.parametrize("axis", [0, 1, 2, -1])
def test_layers_of_known_strains(axis):
    """Layers that shorten and widen each by its own amount, then the whole turned and moved."""
    short = np.array([0.1, 0.3, 0.0, 0.2])
    levels = np.linspace(0.0, 8.0, 81)
    x = ring_nodes(levels)
    u = np.zeros((1, *x.shape))
    edges = np.linspace(0.0, 8.0, 5)
    u[0, :, 2] = -np.interp(x[:, 2], edges, np.r_[0.0, np.cumsum(2.0 * short)])
    u[0, :, 0] = 0.05 * (x[:, 0] - 1.0)
    u[0, :, 1] = -0.02 * (x[:, 1] + 3.0)
    order = {0: [2, 0, 1], 1: [1, 2, 0]}.get(axis, [0, 1, 2])
    found = layer_strains(x[:, order], u[:, :, order], layers=4, axis=axis, band=0.05)
    assert found.axial[0] == pytest.approx(-short, abs=1e-12) and found.n == 4
    assert found.transverse[0] == pytest.approx(0.015, abs=1e-12)
    assert found.principal[0] == pytest.approx(np.tile([0.05, -0.02], (4, 1)), abs=1e-12)
    assert found.shortening[0] == pytest.approx(2.0 * short.sum())
    assert found.participation()[0] == pytest.approx(short.sum() ** 2 / (4.0 * (short**2).sum()))
    assert found.turn[0] == pytest.approx(0.0, abs=1e-7) and found.offset[0] < 1e-12
    assert found.ratios()[0] == pytest.approx([0.15, 0.05, np.nan, 0.075], nan_ok=True)
    assert found.mean_ratio()[0] == pytest.approx(0.275 / 3.0)  # a layer that has not moved: none
    # a rigid motion adds its angle and no strain
    q = rotation(0.4)[order][:, order]
    moved = (x + u[0])[:, order] @ q.T + [1.0, 2.0, 3.0] - x[:, order]
    turned = layer_strains(x[:, order], moved, layers=4, axis=axis, band=0.05)
    assert turned.axial[0] == pytest.approx(found.axial[0], abs=1e-12)
    assert turned.principal[0] == pytest.approx(found.principal[0], abs=1e-12)
    assert turned.turn[0] == pytest.approx(0.4) and turned.tilt[0] == pytest.approx(0.4)
    assert turned.offset[0] < 1e-12


def test_layers_in_the_plane():
    """A strip, and layers of given faces that leave its ends out; layers that slide turn without
    tilting."""
    x = np.array([[a, b] for b in np.linspace(0.0, 5.0, 21) for a in (0.0, 1.0, 2.0)])
    u = np.column_stack([-0.1 * x[:, 0] + 0.3 * x[:, 1], -0.2 * x[:, 1]])
    found = layer_strains(x, u, layers=[0.5, 1.5, 4.5])
    slide = math.hypot(0.3, 0.8)
    assert found.axial[0] == pytest.approx(slide - 1.0) and found.principal.shape == (1, 2, 1)
    assert found.transverse[0] == pytest.approx(-0.1) and found.shortening[0] == pytest.approx(0.8)
    assert found.turn[0] == pytest.approx(math.atan(0.3 / 0.8))
    assert found.tilt[0] == pytest.approx(0.0, abs=1e-12)
    share = 4.0 * slide * (1.0 - 0.8 / slide) / 0.8
    assert found.folded_share()[0] == pytest.approx(share)
    # the other axis of the plane, and its tilt
    bent = layer_strains(x, np.column_stack([0.0 * x[:, 0], 0.5 * x[:, 0]]), layers=2, axis=0)
    assert bent.turn[0] == pytest.approx(math.atan(0.5))
    assert bent.tilt[0] == pytest.approx(0.0, abs=1e-12)


def test_a_column_that_folds():
    """Two rigid arms between clamped ends: the whole shortening comes from their turn, and the
    offset is the one of the mechanism."""
    height, radius = 40.0, 2.0
    section = AxialBending.of_tube(radius + 0.01, radius - 0.01, 1.0)
    path = folding_path(section, height, points=50)
    x = ring_nodes(np.linspace(0.0, height, 161), radius=radius)
    centre, steps = np.array([1.0, -3.0, 0.0]), []
    for angle in path.angles[[5, 15, 30]]:
        q, low = rotation(angle), x[:, 2] <= 0.5 * height
        joint = q @ [0.0, 0.0, 0.5 * height]
        up = (x - centre) @ q.T
        # the upper arm turns back about the joint in the middle
        down = (x - centre - [0.0, 0.0, 0.5 * height]) @ rotation(-angle).T + joint
        steps.append(np.where(low[:, None], up, down) + centre - x)
    found = layer_strains(x, steps, layers=8, band=0.02)
    angles = path.angles[[5, 15, 30]]
    assert found.shortening == pytest.approx(height * (1.0 - np.cos(angles)), rel=1e-6)
    assert found.axial == pytest.approx(0.0, abs=1e-9)
    assert found.turn == pytest.approx(np.tile(angles[:, None], 8))
    assert found.folded_share() == pytest.approx(1.0)
    assert found.offset == pytest.approx(path.offsets[[5, 15, 30]])
    half = 0.5 * section.squash
    assert np.array_equal(
        found.offset > held_offset(section, half), path.forces[[5, 15, 30]] < half
    )


def test_a_tube_of_re_entrant_cells():
    """Rigid ribs hinged to one another: a cell of ribs ``h`` and ``l`` at ``θ`` is ``2 l cos θ``
    wide and ``2 (h - l sin θ)`` high, whatever the place of its nodes."""
    h, rib, start, around, high = 2.0, 1.0, math.radians(30.0), 12, 6

    def nodes(angle):
        wide, tall = 2.0 * rib * math.cos(angle), 2.0 * (h - rib * math.sin(angle))
        flat = []
        for j in range(high + 1):
            for i in range(around):
                base = [i * wide, j * tall]
                flat += [base, [base[0], base[1] + h]]
                up = [base[0] + 0.5 * wide, base[1] + h - rib * math.sin(angle)]
                flat += [up, [up[0], up[1] + h]]
        flat = np.array(flat)
        r, turn = around * wide / (2.0 * math.pi), 2.0 * math.pi * flat[:, 0] / (around * wide)
        return np.column_stack([r * np.cos(turn), r * np.sin(turn), flat[:, 1]]), wide, tall

    x, wide, tall = nodes(start)
    angles = np.radians([35.0, 45.0, 55.0])
    steps = [nodes(a) for a in angles]
    found = layer_strains(x, [s[0] - x for s in steps], layers=tall * np.arange(1, high))
    strain = np.array([s[2] / tall - 1.0 for s in steps])
    narrower = np.array([s[1] / wide - 1.0 for s in steps])
    assert found.axial == pytest.approx(np.tile(strain[:, None], high - 2), abs=2e-3)
    assert found.transverse == pytest.approx(np.tile(narrower[:, None], high - 2), abs=1e-12)
    law = -narrower / strain
    assert found.mean_ratio() == pytest.approx(law, rel=0.02) and np.all(law < 0.0)
    assert found.participation() == pytest.approx(1.0, abs=1e-3)


def test_the_plateau_and_its_dispersion():
    """The means of Song et al. (2027) over a plateau, by sums over many states."""
    rng = np.random.default_rng(3)
    m, h0, w0 = 400, np.array([10.0, 12.0, 8.0]), np.array([30.0, 31.0, 29.0])
    t = np.linspace(0.0, 1.0, m)[:, None]
    heights = h0 * (1.0 - 0.5 * t ** rng.uniform(0.8, 1.2, 3))
    widths = w0 * (1.0 - 0.1 * t ** rng.uniform(0.8, 1.2, 3))
    layers = LayerStrains.of_sizes(widths, heights)
    d = layers.shortening
    assert d[-1] == pytest.approx(15.0) and layers.turn is None
    nu = ((widths - w0) / w0) / ((h0 - heights) / h0 + 1e-300)
    assert layers.ratios()[50:] == pytest.approx(nu[50:])
    low, high = d[100], d[300]
    found = layers.plateau(low, high)
    inside, step = slice(100, 301), np.diff(d[100:301])
    mean = nu.mean(axis=1)
    spread = np.sqrt(((nu - mean[:, None]) ** 2).mean(axis=1))
    for name, y in (("mean ratio", mean[inside]), ("dispersion", spread[inside])):
        by_hand = (0.5 * (y[1:] + y[:-1]) * step).sum() / (high - low)
        assert found[name] == pytest.approx(by_hand, rel=1e-9)
    assert -0.25 < found["mean ratio"] < -0.15 and "offset" not in found
    assert layers.plateau()["start"] == d[np.isfinite(layers.mean_ratio())][0]
    # a layer of constant volume: the logarithmic ratio is one half at any shortening
    solid = LayerStrains.of_sizes(w0 / np.sqrt(heights / h0), heights)
    assert solid.ratios(logarithmic=True)[50:] == pytest.approx(0.5)
    assert np.all(solid.ratios()[-1] > 0.8)  # √2 - 1 over one half
    rows = layers.rows()
    assert len(rows) == 3 * m and rows[-1]["layer"] == 3 and "turn" not in rows[0]


def test_deleted_elements_and_errors():
    """Nodes without weight are left out, a layer without nodes has no strain."""
    x = ring_nodes(np.linspace(0.0, 4.0, 41))
    u = np.stack([-0.1 * k * (x - [1.0, -3.0, 0.0]) * [0.0, 0.0, 1.0] for k in (1, 2)])
    u[1, :24] = 50.0  # the lowest ring has flown away
    w = np.ones(u.shape[:2])
    w[1, :24] = 0.0
    found = layer_strains(x, u, layers=2, weights=w)
    assert found.axial == pytest.approx(np.array([[-0.1] * 2, [-0.2] * 2]))
    w[1, x[:, 2] < 2.6] = 0.0  # the lower layer is gone
    gone = layer_strains(x, u, layers=2, weights=w)
    assert np.isnan(gone.axial[1]).all() and gone.transverse[0] == pytest.approx(0.0, abs=1e-12)
    rows = found.rows()
    assert len(rows) == 4 and rows[0]["turn"] == pytest.approx(0.0, abs=1e-7)
    for bad, message in (
        (lambda: layer_strains(x, u[:, :5]), "a displacement for each node"),
        (lambda: layer_strains(x, u, axis=3), "axis"),
        (lambda: layer_strains(x, u, band=0.7), "band"),
        (lambda: layer_strains(x, u, layers=0), "positive number"),
        (lambda: layer_strains(x, u, layers=[0.0, 0.0, 1.0]), "increasing"),
        (lambda: layer_strains(x, u, weights=-w), "weights"),
        (lambda: layer_strains(x, u, layers=[0.0, 1.05, 4.0], band=0.01), "a larger band"),
        (lambda: found.ratios(least=0.0), "least"),
        (lambda: found.plateau(0.0, 0.5), "between 0.4"),
        (lambda: LayerStrains.of_sizes([[1.0, 1.0]], [[1.0, 1.0]]), "two states"),
        (lambda: LayerStrains.of_sizes([[1.0], [1.0]], [[1.0], [0.0]]), "positive widths"),
        (lambda: LayerStrains.of_sizes([[1.0], [1.0]], [[1.0], [0.5]], shortening=[0]), "each"),
        (lambda: LayerStrains.of_sizes([[1.0], [1.0]], [[1.0], [0.5]]).folded_share(), "turns"),
    ):
        with pytest.raises(ValueError, match=message):
            bad()
