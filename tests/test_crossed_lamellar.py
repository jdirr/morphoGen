"""Crossed-lamellar structures (:mod:`morphogen.models.crossed_lamellar`)."""

import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.homogenization import Material, homogenize
from morphogen.models.crossed_lamellar import (
    MINUS,
    ORGANIC,
    PLUS,
    CrossedLamellar,
    laminate_stiffness,
    lath_frame,
)
from morphogen.orientations import matrix_to_euler

#: Aragonite (GPa, Liu et al. 2005): an orthorhombic crystal
ARAGONITE = np.array([
    [171.1, 60.3, 27.8, 0.0, 0.0, 0.0],
    [60.3, 110.1, 41.9, 0.0, 0.0, 0.0],
    [27.8, 41.9, 98.4, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 39.3, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 24.2, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 40.2],
])  # fmt: skip
LOGNORMAL = {"type": "lognormal", "mean": 1.0, "std": 0.4}


def model(**kw):
    params = {"lamella_thickness": LOGNORMAL, "lath_thickness": {"type": "uniform", "low": 0.3,
              "high": 0.9}, "interface_thickness": 0.1, "lath_interface": 0.05}  # fmt: skip
    params.update(kw)
    return CrossedLamellar(**params)


def turned(material, layer, sign):
    frame = lath_frame(layer.direction, layer.dip, sign)
    return np.asarray(material.matrix("elastic", matrix_to_euler(frame[None])[0]))


def test_the_hierarchy_of_a_conch():
    """Three macrolayers 0/90/0 of equal thickness, an even number of lamellae in each
    (periodic), the signs of the laths alternating, their frames turned by the dip."""
    micro = model().generate(mg.Domain((8.0, 6.0, 6.0)), seed=4)
    assert [x.direction for x in micro.layers] == [0, 90, 0]
    assert np.allclose([x.z1 - x.z0 for x in micro.layers], 2.0)
    for layer in micro.layers:
        assert layer.n_lamellae % 2 == 0
        assert math.isclose(layer.cuts[-1] - layer.cuts[0], layer.period)
    z = np.array([0.0, 0.0, 1.0])
    a = micro.lath_directions
    assert np.allclose(np.abs(a @ z), math.sin(math.radians(45.0)))
    assert np.allclose(np.sign(a @ z), micro.label_signs)
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0)
    # one family per sign in each layer: the laths cross at right angles
    for k in range(3):
        plus = a[(micro.label_layers == k) & (micro.label_signs > 0)][0]
        minus = a[(micro.label_layers == k) & (micro.label_signs < 0)][0]
        assert math.isclose(abs(plus @ minus), 0.0, abs_tol=1e-12)
    # the lamellae alternate along x in the middle layer, along y in the others
    p = np.column_stack([np.full(400, 4.0), np.linspace(0.0, 6.0, 400), np.full(400, 1.0)])
    assert len(np.unique(micro.labels_at(p))) > 2
    p[:, 1] = 3.0
    p[:, 0] = np.linspace(0.0, 8.0, 400)
    p[:, 2] = 3.0
    assert len(np.unique(micro._locate(p)["lamella"])) > 2
    assert micro.statistics()["crossing_angle"] == 90.0
    assert model(dip=60.0).crossing_angle == 60.0


@pytest.mark.parametrize("periodic", [True, False])
@pytest.mark.parametrize("irregularity", [0.0, 0.4])
def test_the_fractions_are_exact(periodic, irregularity):
    m = model(irregularity=irregularity, layers=(0, 90, 90), layer_fractions=(1.0, 2.0, 1.5))
    domain = mg.Domain((8.0, 6.0, 5.0), periodic=periodic)
    micro = m.generate(domain, seed=11)
    exact = micro.phase_fractions()
    assert set(exact) == {ORGANIC, PLUS, MINUS} and math.isclose(sum(exact.values()), 1.0)
    rng = np.random.default_rng(0)
    n = 600_000
    phases = micro.phases_at(domain.lower + rng.random((n, 3)) * domain.lengths)
    for k, f in exact.items():
        assert abs(np.mean(phases == k) - f) < 4.5 * math.sqrt(f * (1 - f) / n)
    theory = m.theory()
    assert abs(exact[ORGANIC] - theory["organic_fraction"]) < 0.03


def test_voxels_labels_and_functions_agree_with_the_points():
    micro = model(irregularity=0.3).generate(mg.Domain((6.0, 6.0, 4.0)), seed=2)
    image = micro.voxelize(shape=(30, 30, 20))
    points = image.grid().center_points()
    assert np.array_equal(micro.phases_at(points).reshape(image.shape), image.data)
    labels = micro.labels(grid=image.grid()).data
    assert np.array_equal(micro.labels_at(points).reshape(image.shape), labels)
    loc = micro._locate(points)
    assert set(np.unique(labels)) <= set(range(micro.n_labels))
    # each label has one sign: the phase of its mineral
    signs = micro.label_signs[labels]
    assert np.all((image.data == ORGANIC) | ((image.data == PLUS) == (signs > 0)))
    functions = micro.phase_level_sets_at(points)
    phases = micro._phase_of(loc)
    for k, f in functions.items():
        tie = np.abs(f) < 1e-9
        assert np.all(((f < 0) == (phases == k)) | tie)


def test_periodic_boxes_have_no_seams():
    """The points on either side of each face of a periodic box are in the same lath (on
    the faces normal to the axis, a single macrolayer only)."""
    eps = 1e-9
    rng = np.random.default_rng(3)
    for layers in ((0, 90, 0), (90,), (0,)):
        for irregularity in (0.0, 0.4):
            domain = mg.Domain((8.0, 6.0, 5.0))
            micro = model(layers=layers, irregularity=irregularity).generate(domain, seed=1)
            for axis in range(3):
                p = domain.lower + rng.random((5000, 3)) * domain.lengths
                a, b = p.copy(), p.copy()
                a[:, axis] = domain.upper[axis] - eps
                b[:, axis] = domain.lower[axis] + eps
                same = micro.labels_at(a) == micro.labels_at(b)
                if axis == 2 and len(layers) > 1:
                    assert not same.any()  # the lower and the upper layers
                else:
                    assert same.all()


def test_a_single_periodic_layer_takes_a_commensurate_dip():
    m = model(layers=(0,), dip=45.0, lath_thickness=0.5, lath_interface=0.0)
    micro = m.generate(mg.Domain((8.0, 6.0, 8.0)), seed=0)  # H = L_e tan(45): kept
    assert micro.layers[0].dip == pytest.approx(45.0)
    # tan(dip) = p H / (q L_e): (8, 5) gives 45 degrees but a period of a single lath; of
    # the periods of four laths at least, (2, 1) is the closest
    micro = m.generate(mg.Domain((8.0, 6.0, 5.0)), seed=0)
    layer = micro.layers[0]
    assert layer.dip == pytest.approx(math.degrees(math.atan2(2 * 5.0, 8.0)))
    assert layer.lath_period == pytest.approx(math.sin(math.radians(layer.dip)) * 8.0 / 2)
    assert math.cos(math.radians(layer.dip)) * 5.0 / layer.lath_period == pytest.approx(1.0)


def test_irregular_lamellae_keep_their_thickness():
    m = model(irregularity=0.6, lath_thickness=None, lath_interface=0.0, layers=(0,))
    micro = m.generate(mg.Domain((4.0, 12.0, 6.0)), seed=5)
    layer = micro.layers[0]
    z = np.linspace(0.0, 6.0, 2001)[:-1]
    n = layer.n_lamellae
    width = np.empty((n, len(z)))
    for j in range(n):
        lo = layer.cuts[j] + layer.shift(np.full(len(z), j), z)
        hi = layer.cuts[j + 1] + layer.shift(np.full(len(z), j + 1), z)
        width[j] = hi - lo
    t = np.diff(layer.cuts)
    assert np.all(width >= (1 - 0.6) * t[:, None] - 1e-12)
    assert np.allclose(width.mean(axis=1), t, atol=1e-9)  # the mean over the height
    assert np.max(np.abs(width - t[:, None])) > 0.1


def test_thicknesses_follow_their_distributions():
    m = CrossedLamellar(
        lamella_thickness=LOGNORMAL,
        layers=(0,),
        dip=30.0,
        lath_thickness={"type": "lognormal", "mean": 0.4, "std": 0.2},
    )
    micro = m.generate(mg.Domain((10.0, 400.0, 4.0), periodic=False), seed=8)
    stats = micro.statistics()["layers"][0]
    assert stats["thickness_mean"] == pytest.approx(1.0, rel=0.06)
    assert stats["thickness_cv"] == pytest.approx(0.4, rel=0.15)
    assert stats["lath_thickness_mean"] == pytest.approx(0.4, rel=0.03)
    assert stats["lath_thickness_cv"] == pytest.approx(0.5, rel=0.1)
    assert stats["plus_fraction"] == pytest.approx(0.5, abs=0.05)
    assert micro.statistics()["crossing_angle"] == 60.0


def test_the_laminate_of_one_layer_is_that_of_the_fft():
    """Organic matter between the lamellae, no laths: the voxels of a macrolayer are an exact
    laminate, whose stiffness the FFT solver gives to its tolerance."""
    aragonite, organic = Material.anisotropic(ARAGONITE), Material(young=4.0, poisson=0.4)
    m = CrossedLamellar(lamella_thickness={"type": "lognormal", "mean": 1.0, "std": 0.3},
                        interface_thickness=0.125, layers=(0,))  # fmt: skip
    micro = m.generate(mg.Domain((1.0, 8.0, 1.0)), seed=5)
    image = micro.voxelize(voxel_size=0.0625)
    res = homogenize(
        image,
        {0: organic, 1: aragonite, 2: aragonite},
        properties=["stiffness"],
        grains=micro.labels(grid=image.grid()),
        orientations=micro.orientations,
    )
    fft = np.asarray(res["stiffness.periodic"]["tensor"])
    layer = micro.layers[0]
    f = [float(np.mean(image.data == k)) for k in (PLUS, MINUS, ORGANIC)]
    parts = [turned(aragonite, layer, 1), turned(aragonite, layer, -1),
             np.asarray(organic.matrix("elastic"))]  # fmt: skip
    voxels = laminate_stiffness(parts, f, lath_frame(0, 45.0, 1)[0])
    assert np.abs(fft - voxels).max() < 1e-8 * np.abs(voxels).max()
    exact = micro.laminate_stiffness(aragonite, organic)["shell"]
    assert np.abs(fft - exact).max() < 5e-3 * np.abs(exact).max()


def test_the_laminate_of_laminates_holds_when_the_lamellae_are_thin():
    """0/90/0: the FFT solver against the laminate of the macrolayers, each the laminate of
    its lamellae (with the fractions of the voxels): closer for thinner lamellae."""
    aragonite = Material.anisotropic(ARAGONITE)
    gaps = []
    for mean in (0.5, 0.125):
        m = CrossedLamellar(lamella_thickness={"type": "lognormal", "mean": mean,
                                               "std": 0.3 * mean})  # fmt: skip
        micro = m.generate(mg.Domain((2.0, 2.0, 1.5)), seed=1)
        image = micro.voxelize(voxel_size=1.5 / 48)
        res = homogenize(
            image,
            {1: aragonite, 2: aragonite},
            properties=["stiffness"],
            grains=micro.labels(grid=image.grid()),
            orientations=micro.orientations,
        )
        fft = np.asarray(res["stiffness.periodic"]["tensor"])
        layers = []
        for k, layer in enumerate(micro.layers):
            block = image.data[:, :, 16 * k : 16 * (k + 1)]
            f = [float(np.mean(block == PLUS)), float(np.mean(block == MINUS))]
            parts = [turned(aragonite, layer, 1), turned(aragonite, layer, -1)]
            layers.append(laminate_stiffness(parts, f, lath_frame(layer.direction, 45.0, 1)[0]))
        shell = laminate_stiffness(layers, [1, 1, 1], [0.0, 0.0, 1.0])
        gaps.append(np.abs(fft - shell).max() / np.abs(shell).max())
    assert gaps[0] < 0.02 and gaps[1] < 0.5 * gaps[0]


def test_laminate_stiffness_of_isotropic_layers():
    soft, stiff = Material(young=1.0, poisson=0.3), Material(young=10.0, poisson=0.2)
    c = [np.asarray(m.matrix("elastic")) for m in (soft, stiff)]
    out = laminate_stiffness(c, [0.4, 0.6], [0.0, 0.0, 1.0])
    # across the layers, the harmonic means (uniaxial strain, shears); along them, the mean
    assert out[2, 2] == pytest.approx(1.0 / (0.4 / c[0][2, 2] + 0.6 / c[1][2, 2]))
    assert out[3, 3] == pytest.approx(1.0 / (0.4 / c[0][3, 3] + 0.6 / c[1][3, 3]))
    assert out[4, 4] == pytest.approx(out[3, 3])
    assert out[5, 5] == pytest.approx(0.4 * c[0][5, 5] + 0.6 * c[1][5, 5])
    # the same layers stacked along x: the stiffness turned
    along_x = laminate_stiffness(c, [0.4, 0.6], [1.0, 0.0, 0.0])
    assert along_x[0, 0] == pytest.approx(out[2, 2]) and along_x[4, 4] == pytest.approx(out[3, 3])
    assert np.allclose(laminate_stiffness([c[0], c[0]], [0.3, 0.7], [1.0, 1.0, 0.0]), c[0])


def test_the_expected_laminate_and_the_theory():
    """Lamellae of one thickness that fill the box: the realization has the expected
    fractions (but the laths, of 0.4962 to fill their period), and so its laminate."""
    m = model(lamella_thickness=1.0, lath_thickness=0.5)
    t = m.theory()
    assert t["organic_fraction"] == pytest.approx(0.1 + 0.9 * 0.1)
    assert t["volume_fraction"] == pytest.approx(0.5 * (1 - t["organic_fraction"]))
    assert t["crossing_angle"] == 90.0 and t["lamella_density"] == pytest.approx(1.0)
    aragonite, organic = Material.anisotropic(ARAGONITE), Material(young=4.0, poisson=0.4)
    expected = m.laminate_stiffness(aragonite, organic)
    micro = m.generate(mg.Domain((40.0, 40.0, 6.0)), seed=3)
    assert micro.phase_fractions()[ORGANIC] == pytest.approx(t["organic_fraction"], rel=0.005)
    realized = micro.laminate_stiffness(aragonite, organic)
    gap = np.abs(expected["shell"] - realized["shell"]).max() / np.abs(expected["shell"]).max()
    assert gap < 0.005
    assert set(realized["lamellae"]) == {(k, s) for k in range(3) for s in (1, -1)}
    with pytest.raises(ValueError, match="organic"):
        micro.laminate_stiffness(aragonite)


def test_invalid_parameters():
    with pytest.raises(ValueError, match="0 or 90"):
        model(layers=(0, 45))
    with pytest.raises(ValueError, match="dip"):
        model(dip=90.0)
    with pytest.raises(ValueError, match="lath_thickness"):
        model(lath_thickness=None, lath_interface=0.1)
    with pytest.raises(ValueError, match="irregularity"):
        model(irregularity=1.0)
    with pytest.raises(ValueError, match="layer_fractions"):
        model(layer_fractions=(1.0, 2.0))
    with pytest.raises(ValueError, match="lamella_thickness"):
        model(lamella_thickness=0.1, interface_thickness=0.2)
    with pytest.raises(ValueError, match="too small"):  # two lamellae of 0.9 at least
        model(lamella_thickness=3.0, interface_thickness=0.9).generate(
            mg.Domain((1.6, 1.6, 2.0)), seed=0
        )
    assert model(layers=(180, 270)).layers == (0.0, 90.0)
