"""The grain strains of Ti-7Al (``validation.grain_strains``), on a record made here with the
layout of the file of Turner et al. (2016): the measured one (316 MB) is compared in
``examples/ti7al_grains.py``."""

import math

import numpy as np
import pytest

from morphogen.orientations import euler_to_matrix
from morphogen.validation import grain_strains as gs

CONSTANTS = (162.4, 92.0, 69.0, 180.7, 46.7)


def _quaternion(axis, angle):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    return np.r_[math.cos(angle / 2), math.sin(angle / 2) * axis]


def _data(orientations, centroids, stress=(0.0, 200.0, 400.0, 500.0)):
    n = len(orientations)
    points = np.asarray(centroids, float)
    return gs.GrainStrains(
        orientations=np.asarray(orientations, float), centroids=points,
        strains={k: np.zeros((n, 6)) for k in gs.LOADS},
        stresses={k: np.zeros((n, 6)) for k in gs.LOADS}, confidence=np.ones(n),
        macro_stress=np.array(stress), macro_strain=np.array(stress) / 1e5, constants=CONSTANTS,
        points=points, point_grains=np.arange(n), shift=np.zeros(3),
    )  # fmt: skip


def test_the_record_read(tmp_path):
    h5py = pytest.importorskip("h5py")
    axis, angle = (1.0, 2.0, 3.0), 0.7
    q = np.array([[1.0, 0, 0, 0], _quaternion(axis, angle)])
    centroids = np.array([[0.2, 0.2, 0.2], [0.8, 0.2, 0.2]])
    shift = np.array([-0.03, -0.01, 0.02])
    around = np.random.default_rng(0).normal(scale=0.01, size=(500, 3))
    around -= around.mean(0)
    strain = np.array([[1.0, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1]]) * 1e-4
    path = tmp_path / "Ti7AL.h5"
    with h5py.File(path, "w") as f:
        f["Farfield/Grain ID"] = np.array([[3], [7]])
        f["Farfield/Confidence Index"] = np.array([[0.9], [0.4]])
        f["Farfield/Elastic Constants"] = 1e3 * np.array(CONSTANTS)[:, None]
        for k in range(4):
            f[f"Farfield/Load {k}/Centroid"] = centroids
            f[f"Farfield/Load {k}/Quaternions"] = q
            f[f"Farfield/Load {k}/Grain Mean Strain"] = (k + 1) * strain
            f[f"Farfield/Load {k}/Grain Mean Stress"] = np.zeros((2, 6))
        f["Nearfield/Location"] = np.concatenate([c + shift + around for c in centroids])
        f["Nearfield/Grain ID"] = np.repeat([[3], [7]], 500, axis=0)
        f["Sample/Macro Stress"] = np.array([[23.0], [180.0], [340.0], [496.0]])
        f["Sample/Macro Strain"] = np.array([[0.0], [0.00157], [0.00317], [0.0050]])
    data = gs.read(path)
    assert data.count == 2 and data.mapped.all() and set(data.strains) == set(gs.LOADS)
    assert data.constants == pytest.approx(CONSTANTS)
    np.testing.assert_allclose(data.shift, shift, atol=1e-6)
    np.testing.assert_allclose(data.points[:500].mean(0), centroids[0], atol=1e-6)
    np.testing.assert_allclose(data.strains[0][0], [1e-4, 2e-4, 3e-4, 8e-4, 1e-3, 1.2e-3])
    np.testing.assert_allclose(gs.measured(data, 3), 3 * strain[:, 1])
    # the quaternion turns the axes of the crystal to the sample: Rodrigues' formula
    n = np.array(axis) / np.linalg.norm(axis)
    cross = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    turn = np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * cross @ cross
    np.testing.assert_allclose(euler_to_matrix(data.orientations[1])[0], turn.T, atol=1e-7)
    low, high = gs.plastic_strain(data)
    assert low == pytest.approx(0.0050 - 473 * 0.00157 / 157)
    assert high == pytest.approx(0.0050 - 473 * 0.00317 / 317)


def _grid(n=4, apart=0.1):
    g = apart * (np.arange(n) + 0.5)
    return np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)


def test_the_cell_of_the_specimen():
    centroids = _grid(3)
    data = _data(np.zeros((27, 3)), centroids)
    image, labels = gs.cell(data, 0.02, near=False, sides=2)
    box = centroids.max(0) - centroids.min(0)
    n = np.round(box / 0.02).astype(int)
    assert image.data.shape == (n[0] + 4, n[1], n[2] + 4)
    metal = image.data == 0
    assert metal.sum() == n.prod() and not metal[:2].any() and not metal[:, :, -2:].any()
    # each voxel to its nearest centroid
    inner = labels[2:-2, :, 2:-2]
    assert inner[0, 0, 0] == 0 and inner[-1, -1, -1] == 26 and len(np.unique(inner)) == 27


def test_grains_of_one_orientation_strain_as_the_crystal():
    """Every grain with one orientation: the specimen is a single crystal, whose strain under
    an axial stress is a column of its compliance, whatever the shape of the grains."""
    euler = (30.0, 50.0, 10.0)
    centroids = _grid(3)
    data = _data(np.tile(euler, (27, 1)), centroids)
    alone = gs.uniform_stress(data)
    found = gs.elastic(data, 0.025, tol=1e-9)
    assert found["voxels"].min() > 0
    np.testing.assert_allclose(found["strain"], alone, atol=1e-3 * abs(alone).max())
    # Young's modulus at an angle t to the axis c of a hexagonal crystal (Nye 1957)
    c11, c12, c13, c33, c44 = CONSTANTS
    s11, s12, s13 = np.linalg.inv([[c11, c12, c13], [c12, c11, c13], [c13, c13, c33]])[0]
    s33 = (c11 + c12) / ((c11 + c12) * c33 - 2 * c13**2)
    cos2 = euler_to_matrix(euler)[0][2, 1] ** 2
    sin2 = 1 - cos2
    inverse = s11 * sin2**2 + s33 * cos2**2 + (2 * s13 + 1 / c44) * sin2 * cos2
    assert found["modulus"] == pytest.approx(1 / inverse, rel=1e-3)
    assert s12 < 0


def test_a_stiffer_grain_strains_less():
    """Grains of two orientations, the axis c along the load or across it: the specimen lies
    between the bounds of Voigt and Reuss, and the grains between uniform strain and stress."""
    centroids = _grid(4)
    rng = np.random.default_rng(1)
    along = rng.random(64) < 0.5
    euler = np.where(along[:, None], (0.0, 90.0, 0.0), (0.0, 0.0, 0.0))
    data = _data(euler, centroids)
    found = gs.elastic(data, 0.025)
    axial, alone = found["strain"][:, 1], gs.uniform_stress(data)[:, 1]
    assert alone[along].max() < alone[~along].min()
    assert axial[along].mean() < axial[~along].mean()
    apart = axial[~along].mean() - axial[along].mean()
    assert 0 < apart < alone[~along].mean() - alone[along].mean()


def test_the_strengths_of_the_slip():
    """Pagan et al. (2017), Tables 2 and 3, at their reference rate and at that of a test."""
    g = gs.slip_strengths(1e6)
    assert g["basal"] == pytest.approx(328 + 11 * math.sqrt(90))
    assert g["prismatic"] == pytest.approx(342 + 11 * math.sqrt(35))
    # the normal of {10-11}: tan of its angle to the axis c is 2 (c/a) / sqrt 3
    tan2 = 4 * gs.RATIO**2 / 3
    mean = (35 * tan2 + 90) / (1 + tan2)
    assert g["pyramidal_a"] == pytest.approx(417 + 11 * math.sqrt(mean))
    assert g["pyramidal_ca"] == pytest.approx(349 + 20 + 11 * math.sqrt(mean))
    slow = gs.slip_strengths(1e-6)
    assert slow["basal"] / g["basal"] == pytest.approx(10 ** (-12 / 50))
    # the initial strengths that they measured: 253 (basal) and 248 MPa (prismatic)
    assert slow["basal"] == pytest.approx(253, rel=0.06)
    assert slow["prismatic"] == pytest.approx(248, rel=0.06)


@pytest.mark.parametrize("target", [200.0, 480.0])
def test_the_slip_of_a_single_crystal(target):
    """One orientation: the stress is uniform and known at every time, so that the plastic
    strain is the sum over the steps of the rates of slip at their ends."""
    from morphogen.homogenization.crystal import slip_systems

    euler = (20.0, 40.0, 5.0)
    data = _data(np.tile(euler, (8, 1)), _grid(2, 0.2), stress=(0.0, 100.0, 200.0, target))
    rate, increments = 1e-6, 5
    got = gs.plastic(data, 3, 0.05, rate=rate, increments=increments)
    np.testing.assert_allclose(got["strain"][0], gs.uniform_stress(data)[0] * target, rtol=2e-3,
                               atol=1e-7)  # fmt: skip
    assert got["stresses"][-1] == pytest.approx(target, rel=1e-3)
    top = target / 0.9
    assert got["stresses"].max() == pytest.approx(top, rel=1e-3)
    pull = euler_to_matrix(euler)[0][:, 1]  # the axis of the load in the crystal
    ends = np.r_[np.linspace(0, 0.8 * top, 3)[1:], np.linspace(0.8 * top, top, increments + 1)[1:],
                 np.linspace(top, target, 3)[1:]]  # fmt: skip
    steps = np.abs(np.diff(np.r_[0.0, ends])) / 1e5 / rate
    expected = 0.0
    for family, strength in gs.slip_strengths(rate).items():
        normals, directions = slip_systems(family, gs.RATIO)
        schmid = (normals @ pull) * (directions @ pull)
        for m in schmid:
            slip = np.sum(steps * rate * (ends * abs(m) / strength) ** 50)
            expected += abs(m) * slip
    assert got["plastic"] == pytest.approx(expected, rel=0.03, abs=1e-9)
    assert (expected > 1e-6) == (target > 300)


def test_the_comparison():
    rng = np.random.default_rng(3)
    truth = rng.normal(4e-3, 1e-4, 300)
    found = truth + rng.normal(0, 1e-4, 300)
    got = gs.compare(truth, found, against=rng.normal(size=300))
    assert got["grains"] == 300 and got["correlation"] == pytest.approx(math.sqrt(0.5), abs=0.08)
    assert got["slope"] == pytest.approx(1.0, abs=0.15) and got["rms"] == pytest.approx(
        1e-4, rel=0.1
    )
    assert got["gain"][0] > 0.3
    truth[0] = np.nan
    assert gs.compare(truth, found, np.arange(300) < 100)["grains"] == 99


def test_a_wrong_file_is_refused(tmp_path, monkeypatch):
    import io
    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: io.BytesIO(b"no record"))
    with pytest.raises(OSError):
        gs.fetch(tmp_path)
    assert not (tmp_path / "Ti7AL.h5").exists()
