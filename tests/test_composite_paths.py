"""The loading paths of the composite of Wu et al. (2020) (morphogen.validation.
composite_paths): the archive fetched and checked (here from a fake server), its paths read
into the data of the learned laws, brought to one length and split, the paper's measure
against values worked out by hand, and its network rebuilt from the raw arrays of its file.
The archive of the tests is made here, of the members and columns of the record; none of
the record's data is in it."""

from __future__ import annotations

import hashlib
import io
import zipfile

import numpy as np
import pytest

from morphogen.learning import Recurrent, errors, train
from morphogen.validation import composite_paths as cp

HEADER = "GL_XX;GL_XY;GL_XZ;GL_YY;GL_YZ;GL_ZZ;S_XX;S_XY;S_XZ;S_YY;S_YZ;S_ZZ"
#: A plane isotropic elasticity (MPa) standing for the composite
LAMBDA, MU = 3000.0, 1500.0


def _table(points: int, seed: int) -> np.ndarray:
    """A walk of the strain in the plane and its elastic stresses, in the record's columns."""
    rng = np.random.default_rng(seed)
    steps = np.vstack([np.zeros(3), rng.normal(0.0, 0.003, (points - 1, 3))])
    xx, xy, yy = np.cumsum(steps, axis=0).T
    trace, zero = LAMBDA * (xx + yy), np.zeros(points)
    return np.stack([xx, xy, zero, yy, zero, zero, trace + 2 * MU * xx, 2 * MU * xy, zero,
                     trace + 2 * MU * yy, zero, trace], axis=1)  # fmt: skip


def _network_file() -> tuple[bytes, list[np.ndarray]]:
    """A file laid out as the record's ``model.pt`` (its raw arrays, in single precision, and
    a ``data.pkl`` that no pickle would load) and its arrays."""
    rng = np.random.default_rng(3)
    shapes = [(300,), (300,), (300, 60), (300, 100), (60, 3), (60,), (100, 100), (100,),
              (100, 100), (100,), (4, 100), (4,)]  # fmt: skip
    arrays = [rng.normal(0.0, 0.1, s).astype("<f4") for s in shapes]
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("model/data.pkl", b"not a pickle: nothing may read it")
        for k, a in enumerate(arrays):
            z.writestr(f"model/data/{k}", a.tobytes())
    return out.getvalue(), arrays


LENGTHS = {
    "random": {1: 7, 2: 12, 10: 30, 11: 9, 100: 14},
    "cyclic": {3: 8},
    "test random": {3: 25},
    "test cyclic": {1: 11},
    "test monotonic": {1: 6},
}


@pytest.fixture(scope="module")
def archive(tmp_path_factory):
    path = tmp_path_factory.mktemp("composite") / cp.ARCHIVE
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, sizes in LENGTHS.items():
            for number, points in sorted(sizes.items(), key=lambda t: str(t[0])):  # as stored
                rows = "\n".join(";".join(map(repr, map(float, r))) for r in _table(points, number))
                z.writestr(f"{cp._ROOT}{cp.SETS[name]}data_path{number}.csv", f"{HEADER}\n{rows}\n")
        z.writestr(cp._ROOT + cp._NETWORK, _network_file()[0])
        z.writestr(cp._ROOT + "ReadMe.txt", "not a path")
    return path


def test_paths_read_in_the_components_of_the_learned_laws(archive):
    paths = cp.read_paths(archive)
    assert list(paths.ids) == [1, 2, 10, 11, 100]  # by number, not as the archive stores them
    assert list(paths.lengths) == [7, 12, 30, 9, 14]
    table = _table(12, 2)
    strain, stress = paths.strain[1], paths.stress[1]
    np.testing.assert_allclose(strain[:, [0, 1, 5]], table[:, [0, 3, 1]] * [1, 1, 2], atol=1e-15)
    np.testing.assert_allclose(stress[:, [0, 1, 2, 5]], table[:, [6, 9, 11, 7]], atol=1e-12)
    assert not strain[:, 2:5].any() and not stress[:, 3:5].any()
    # the stresses are those of the elasticity in Voigt components, engineering shears
    np.testing.assert_allclose(stress[:, 5], MU * strain[:, 5], atol=1e-10)
    np.testing.assert_allclose(stress[:, 2], LAMBDA * (strain[:, 0] + strain[:, 1]), atol=1e-10)
    assert list(cp.read_paths(archive, number=2).ids) == [1, 2]
    assert [len(cp.read_paths(archive, name)) for name in cp.SETS] == [5, 1, 1, 1, 1]
    part = paths.subset([3, 0])
    assert list(part.ids) == [11, 1] and part.strain[0] is paths.strain[3]
    with pytest.raises(ValueError, match="set: one of"):
        cp.read_paths(archive, "tension")


def test_paths_of_one_length(archive):
    """The longer paths cut, the shorter ones padded: at their end by their last point, or as
    the paper pads them, by their natural state before and their last point after."""
    paths = cp.read_paths(archive)
    data = paths.dataset(10)
    assert data.strain.shape == (5, 10, 6) and data.measure == "green-lagrange"
    np.testing.assert_array_equal(data.strain[0, :7], paths.strain[0])
    np.testing.assert_array_equal(data.stress[0, 7:], np.repeat(paths.stress[0][-1:], 3, axis=0))
    np.testing.assert_array_equal(data.stress[2], paths.stress[2][:10])
    mask = paths.mask(10)
    assert list(mask.sum(axis=1)) == [6, 9, 9, 8, 9] and not mask[:, 0].any()
    assert paths.dataset().n_points == 30  # the longest

    centre = paths.dataset(10, padding="centre")
    # 7 points among 10: one natural state more, then 2 missing points shared 1 and 1
    np.testing.assert_array_equal(centre.strain[0, :3], np.zeros((3, 6)))
    np.testing.assert_array_equal(centre.strain[0, 2:9], paths.strain[0])
    np.testing.assert_array_equal(centre.strain[0, 9], paths.strain[0][-1])
    np.testing.assert_array_equal(centre.strain[2, 1:], paths.strain[2][:9])
    np.testing.assert_array_equal(np.nonzero(paths.mask(10, padding="centre")[0])[0],
                                  np.arange(3, 9))  # fmt: skip
    # the points of the mask are the same ones, whatever the padding
    whole = paths.dataset(40, padding="centre").stress[paths.mask(40, padding="centre")]
    np.testing.assert_array_equal(whole, paths.dataset(40).stress[paths.mask(40)])
    with pytest.raises(ValueError, match="padding"):
        paths.dataset(10, padding="start")
    with pytest.raises(ValueError, match="points"):
        paths.dataset(2)


def test_split():
    sets = cp.split(9957, validation=100, calibration=200, seed=4)
    assert len(sets["training"]) == round(0.3 * 9957) == 2987
    assert (len(sets["validation"]), len(sets["calibration"])) == (100, 200)
    together = np.concatenate(list(sets.values()))
    np.testing.assert_array_equal(np.sort(together), np.arange(9957))  # disjoint, all of them
    small = cp.split(9957, training=300, validation=100, calibration=200, seed=4)
    assert set(small["training"]) < set(sets["training"])  # nested, for a learning curve
    for name in ("validation", "calibration"):
        np.testing.assert_array_equal(small[name], sets[name])
    assert set(sets["test"]) < set(small["test"])
    for wrong in ({"training": 0}, {"training": 9957}, {"validation": -1}, {"training": 0.99}):
        with pytest.raises(ValueError):
            cp.split(9957, **wrong)


def test_measure_of_the_paper():
    """The mean square of the gaps over the half ranges, by hand: a gap of one half range in
    one stress out of four is an error of 1/4; the stresses 23 and 31, which the network
    does not give, do not count."""
    half = (cp.STRESS_BOUNDS[1] - cp.STRESS_BOUNDS[0]) / 2
    np.testing.assert_allclose(half, [683.996, 698.153, 415.870, 146.273], atol=1e-3)
    stress = np.zeros((2, 3, 6))
    predicted = stress.copy()
    predicted[0, 1, 5] = half[3]
    assert cp.mean_squared_error(predicted, stress) == pytest.approx(1 / 4 / 6)
    predicted[1, 2, :3] = 0.01 * half[:3]
    assert cp.mean_squared_error(predicted, stress) == pytest.approx((1 + 3e-4) / 4 / 6)
    mask = np.zeros((2, 3), dtype=bool)
    mask[1, 1:] = True
    assert cp.mean_squared_error(predicted, stress, mask) == pytest.approx(3e-4 / 4 / 2)
    predicted[..., 3:5] = 7.0
    assert cp.mean_squared_error(predicted, stress, mask) == pytest.approx(3e-4 / 4 / 2)


def test_relative_errors_are_those_of_the_learned_laws(archive):
    """Without padding, the errors by path are those of ``morphogen.learning.errors``; the
    padding, left out, does not change them."""
    paths = cp.read_paths(archive).subset([2])
    model = Recurrent(hidden=3)
    model.setup(paths.dataset())
    for points in (30, 45):
        data = paths.dataset(points)
        got = cp.relative_errors(model.predict(data.strain), data.stress, paths.mask(points))
        assert got[0] == pytest.approx(errors(model, paths.dataset())["mean"], rel=1e-12)


def test_network_of_the_paper(archive):
    """The network from its raw arrays, in the order of the components of the file (11, 12,
    22; 11, 12, 22, 33), against its equations written point by point; the pickle of the
    file is not read."""
    net = cp.published_network(archive)
    assert net.hidden == 100 and net.n_parameters == 69444
    bh, bi, wi, wh, w0, b0, w1, b1, w2, b2, w3, b3 = (a.astype(float) for a in _network_file()[1])
    paths = cp.read_paths(archive, "test cyclic")
    strain = paths.dataset().strain
    tensor = strain[0][:, [0, 5, 1]] * [1, 0.5, 1]  # 11, 12, 22: the file's tensor components
    low = np.array([-0.0984498925579178, -0.07426774449034497, -0.09852533512406443])
    high = np.array([0.108808804206888, 0.0734263692135345, 0.10909585530603916])
    least = np.array([-873.7377770332198, -151.17216402012832, -893.8522554929774, -460.411])
    most = np.array([494.2546854021562, 141.37446251413945, 502.4529620193684, 371.3288])

    def leaky(v):
        return np.where(v > 0, v, 0.1 * v)

    def sigmoid(v):
        return 1 / (1 + np.exp(-v))

    h, wanted = -np.ones(100), []
    for e in tensor:
        u = leaky(w0 @ ((2 * e - high - low) / (high - low)) + b0)
        a, b = wi @ u + bi, wh @ h + bh
        reset, update = sigmoid(a[:100] + b[:100]), sigmoid(a[100:200] + b[100:200])
        h = update * h + (1 - update) * np.tanh(a[200:] + reset * b[200:])
        y = w3 @ leaky(w2 @ leaky(w1 @ h + b1) + b2) + b3
        wanted.append((most + least) / 2 + (most - least) / 2 * y)
    got = net.predict(strain)
    np.testing.assert_allclose(got[0][:, [0, 5, 1, 2]], wanted, rtol=1e-9)
    assert not got[..., 3:5].any()
    np.testing.assert_array_equal(net.predict(strain[0]), got[0])  # one path


def test_a_law_learns_the_paths(archive):
    """The paths feed the training of the learned laws: a recurrent network of a few epochs
    on elastic walks beats the network of zero stress."""
    paths = cp.read_paths(archive)
    data = paths.dataset(12)
    model = Recurrent(hidden=4)
    train(model, data, epochs=5, batch=2)
    predicted = model.predict(data.strain)
    assert cp.relative_errors(predicted, data.stress, paths.mask(12)).max() < 0.05
    assert cp.mean_squared_error(predicted, data.stress) < 1e-2 * cp.mean_squared_error(
        np.zeros_like(data.stress), data.stress
    )


def test_fetch(tmp_path, monkeypatch, archive):
    """The archive downloaded once and refused when its sum is wrong; the small one read out
    of it by ranges, its list of members checked."""
    content, asked = archive.read_bytes(), []

    def urlopen(request, timeout=None):
        asked.append(request)
        return io.BytesIO(content)

    monkeypatch.setattr(cp.urllib.request, "urlopen", urlopen)
    with pytest.raises(OSError, match="MD5"):
        cp.fetch_composite_paths(tmp_path)
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(cp, "MD5", hashlib.md5(content, usedforsecurity=False).hexdigest())
    path = cp.fetch_composite_paths(tmp_path)
    assert path.read_bytes() == content and len(asked) == 2
    assert cp.fetch_composite_paths(tmp_path) == path and len(asked) == 2  # kept

    from morphogen.validation import alsi_foam

    monkeypatch.setattr(alsi_foam, "RemoteFile", lambda *a, **k: io.BytesIO(content))
    with pytest.raises(OSError, match="members"):
        cp.fetch_composite_paths(tmp_path, paths=2)
    with zipfile.ZipFile(archive) as z:
        monkeypatch.setattr(cp, "MEMBERS_SHA256", cp._listing(z))
    small = cp.fetch_composite_paths(tmp_path, paths=2)
    paths = cp.read_paths(small)
    assert list(paths.ids) == [1, 10]  # the first that the archive stores
    assert len(cp.read_paths(small, "test random")) == 1
    assert cp.published_network(small).n_parameters == 69444
    np.testing.assert_array_equal(paths.stress[1], cp.read_paths(archive).stress[2])
    with pytest.raises(ValueError, match="paths"):
        cp.fetch_composite_paths(tmp_path, paths=0)
