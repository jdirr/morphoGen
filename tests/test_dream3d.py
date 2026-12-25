"""The orientation volumes of DREAM.3D files, and their grains in three dimensions."""

import numpy as np
import pytest

from morphogen.io import dream3d
from morphogen.io.dream3d import OrientationVolume, read_dream3d
from morphogen.io.ebsd import EBSDMap, Phase, mean_intercepts


def blocks(shape=(6, 8, 10)):
    """Four crystals: two layers along z, each cut in two, along x below and along y above."""
    nx, ny, nz = shape
    x, y, z = np.indices(shape)
    labels = np.where(z < nz // 2, (x >= nx // 2).astype(int), 2 + (y >= ny // 2))
    angles = np.array([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [0.0, 30.0, 0.0], [10.0, 45.0, 5.0]])
    return labels.astype(np.int32), angles


def write(path, *, features=True, mask="SampleVoxels", container="Volume"):
    """A file with the layout of DREAM.3D 6: arrays with z first, angles in radians."""
    h5py = pytest.importorskip("h5py")
    labels, angles = blocks()
    outside = np.zeros(labels.shape, dtype=bool)
    outside[0, 0, :] = True
    cells = labels.transpose(2, 1, 0)[..., None]
    with h5py.File(path, "w") as file:
        group = file.create_group(f"DataContainers/{container}")
        geometry = group.create_group("_SIMPL_GEOMETRY")
        geometry["DIMENSIONS"] = np.array(labels.shape, dtype=np.int64)
        geometry["SPACING"] = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        geometry["ORIGIN"] = np.array([10.0, 20.0, -30.0], dtype=np.float32)
        data = group.create_group("CellData")
        data["EulerAngles"] = np.radians(angles[cells[..., 0]]).astype(np.float32)
        data["Phases"] = np.where(cells == 3, 2, 1).astype(np.int32)
        data[mask] = (~outside.transpose(2, 1, 0)[..., None]).astype(np.uint8)
        if features:
            data["FeatureIds"] = cells + 1
        ensemble = group.create_group("CellEnsembleData")
        ensemble["CrystalStructures"] = np.array([[999], [1], [0]], dtype=np.uint32)
        ensemble["LatticeConstants"] = np.array(
            [[0] * 6, [3.6, 3.6, 3.6, 90, 90, 90], [2.9, 2.9, 4.7, 90, 90, 120]], dtype=np.float32
        )
        ensemble["MaterialName"] = [b"Invalid Phase", b"Nickel", b"Titanium"]
        # a container without angles beside it
        file.create_group("DataContainers/Surface/_SIMPL_GEOMETRY")
    return labels, angles, outside


def test_a_file_is_read_in_the_axes_of_the_volume(tmp_path):
    path = tmp_path / "a.dream3d"
    labels, angles, outside = write(path)
    volume = read_dream3d(path)
    assert volume.shape == (6, 8, 10) and volume.spacing == (1.0, 2.0, 3.0)
    assert volume.origin == (10.0, 20.0, -30.0)
    assert np.array_equal(volume.indexed, ~outside)
    assert np.array_equal(volume.labels, labels)
    inside = volume.indexed
    assert np.allclose(volume.euler[inside], angles[labels[inside]], atol=1e-4)
    assert np.array_equal(volume.phase[inside], np.where(labels[inside] == 3, 2, 1))
    assert [p.name for p in volume.phases] == ["Nickel", "Titanium"]
    assert [p.lattice for p in volume.phases] == ["cubic", "hexagonal"]
    assert volume.phases[1].cell == pytest.approx((2.9, 2.9, 4.7, 90, 90, 120))


def test_a_box_and_a_step_are_those_of_the_whole_volume(tmp_path):
    path = tmp_path / "a.dream3d"
    write(path, mask="Mask")
    whole = read_dream3d(path)
    part = read_dream3d(path, box=((1, 6), None, (2, 9)), step=(2, 1, 3))
    same = whole.box(slice(1, 6, 2), slice(None), slice(2, 9, 3))
    assert part.shape == (3, 8, 3) == same.shape
    assert part.spacing == (2.0, 2.0, 9.0) == same.spacing
    assert part.origin == (11.0, 20.0, -24.0) == same.origin
    for name in ("euler", "phase", "labels"):
        assert np.array_equal(getattr(part, name), getattr(same, name))
    with pytest.raises(ValueError, match="out of the 10 voxels"):
        read_dream3d(path, box=(None, None, (4, 11)))
    with pytest.raises(ValueError, match="step"):
        read_dream3d(path, step=0)
    with pytest.raises(ValueError, match="box"):
        whole.box(slice(3, 3))


def test_a_file_without_grains_or_with_two_volumes(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "a.dream3d"
    write(path, features=False)
    assert read_dream3d(path).labels is None
    with h5py.File(path, "a") as file:
        file.copy("DataContainers/Volume", "DataContainers/Second")
    with pytest.raises(ValueError, match="2 found"):
        read_dream3d(path)
    assert read_dream3d(path, container="Second").shape == (6, 8, 10)
    with h5py.File(tmp_path / "b.h5", "w") as file:
        file["other"] = 1
    with pytest.raises(ValueError, match="not a file of DREAM"):
        read_dream3d(tmp_path / "b.h5")


def test_the_grains_of_a_volume():
    labels, angles = blocks()
    phase = np.where(labels == 3, 2, 1)
    phase[0, 0, 0] = 0
    volume = OrientationVolume(angles[labels], phase, (1.0, 2.0, 3.0), [Phase(), Phase()])
    grains = volume.grains(5.0)
    assert grains.count == 4 and grains.labels[0, 0, 0] == -1
    # each found grain is one of the blocks
    pairs = np.unique(np.stack([grains.labels.ravel(), labels.ravel()]), axis=1)
    pairs = pairs[:, pairs[0] >= 0]
    assert pairs.shape == (2, 4)
    assert np.allclose(grains.orientations[pairs[0]], angles[pairs[1]], atol=1e-4)
    assert sorted(grains.size) == [119, 120, 120, 120]
    assert np.array_equal(grains.phase[pairs[0]], np.where(pairs[1] == 3, 2, 1))
    assert grains.volumes.sum() == pytest.approx(479 * 6.0)
    assert np.pi / 6 * grains.diameters**3 == pytest.approx(grains.volumes)
    assert set(grains.table()) >= {"grain", "volume", "diameter"}
    # the missing voxel takes the grain of its nearest neighbour; small grains are dropped
    assert volume.grains(5.0, fill=True).labels[0, 0, 0] >= 0
    assert volume.grains(5.0, min_size=120).count == 3
    # grains joined under an angle larger than their disorientation (20 degrees about z)
    assert volume.grains(25.0).count == 3


def test_the_grains_of_one_plane_are_those_of_its_map():
    rng = np.random.default_rng(1)
    seeds, angles = rng.random((30, 2)) * [40, 30], rng.random((30, 3)) * [360, 90, 90]
    y, x = np.indices((30, 40))
    labels = ((x[..., None] - seeds[:, 0]) ** 2 + (y[..., None] - seeds[:, 1]) ** 2).argmin(-1)
    euler = angles[labels] + rng.normal(0, 0.3, (30, 40, 3))
    flat = EBSDMap(euler, np.ones(labels.shape, int)).grains(5.0)
    grains = OrientationVolume(euler.swapaxes(0, 1)[:, :, None], np.ones((40, 30, 1))).grains(5.0)
    # the same sets of points, numbered in another order
    pairs = np.unique(np.stack([grains.labels[:, :, 0].T.ravel(), flat.labels.ravel()]), axis=1)
    assert pairs.shape[1] == grains.count == flat.count > 20
    assert np.allclose(grains.orientations[pairs[0]], flat.orientations[pairs[1]], atol=0.05)
    assert np.array_equal(grains.size[pairs[0]], flat.size[pairs[1]])


def test_the_intercepts_of_blocks():
    labels, _ = blocks((6, 8, 10))
    # along x: 5 steps a line, one boundary in the lines of the lower half; along y the upper
    # half; along z, 9 steps a line that crosses the middle plane
    assert mean_intercepts(labels, (1.0, 2.0, 3.0)) == pytest.approx((10.0, 28.0, 27.0))
    assert mean_intercepts(np.zeros((3, 3, 3), int), (1, 1, 1)) == (np.inf,) * 3
    lines = np.array([[0, -1, 1, 1, 2]])  # the hole is no boundary
    assert mean_intercepts(lines, (1.0, 1.0))[1] == pytest.approx(2.0)


def test_the_polycrystal_of_a_volume():
    labels, angles = blocks()
    volume = OrientationVolume(angles[labels], np.ones(labels.shape), (1.0, 2.0, 3.0))
    grains = volume.grains(5.0)
    structure = grains.microstructure()
    assert structure.shape == labels.shape
    assert tuple(structure.domain.size) == (6.0, 16.0, 30.0)
    assert np.array_equal(structure.cell_labels, grains.labels)


def test_the_arrays_of_a_volume_are_checked():
    ones = np.ones((2, 3, 4), int)
    with pytest.raises(ValueError, match="euler"):
        OrientationVolume(np.zeros((2, 3, 5, 3)), ones)
    with pytest.raises(ValueError, match="spacing"):
        OrientationVolume(np.zeros((2, 3, 4, 3)), ones, (1.0, 0.0, 1.0))
    with pytest.raises(ValueError, match="phase"):
        OrientationVolume(np.zeros((2, 3, 4, 3)), 2 * ones)
    with pytest.raises(ValueError, match="labels"):
        OrientationVolume(np.zeros((2, 3, 4, 3)), ones, labels=ones[:1])
    assert set(dream3d.CRYSTAL_STRUCTURES) == set(range(11))
