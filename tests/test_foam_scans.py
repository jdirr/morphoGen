"""The foam compressed under the scanner (``validation.foam_scans``) on a small lattice made here:
the scans (0.9 GB) are compared in ``examples/foam_scans.py``."""

import io
import math
import tarfile

import numpy as np
import pytest

from morphogen.analysis.strut_network import StrutNetwork
from morphogen.validation import foam_scans as fs


def _archive(path, data):
    tifffile = pytest.importorskip("tifffile")
    with tarfile.open(path, "w:gz") as out:
        for k in np.random.default_rng(0).permutation(len(data)):  # in no order
            content = io.BytesIO()
            tifffile.imwrite(content, data[k])
            member = tarfile.TarInfo(f"scan/slice_{k:04d}.tif")
            member.size = len(content.getvalue())
            content.seek(0)
            out.addfile(member, content)
    return path


def _columns(n=3, pitch=4.0, height=20.0, radius=0.2, levels=5, bow=0.0):
    """A network of ``n`` x ``n`` columns along the height, joined at each level by struts, the
    paths of all bent by ``bow``."""
    at, nodes = {}, []
    for k, z in enumerate(np.linspace(0, height, levels)):
        for i in range(n):
            for j in range(n):
                at[k, i, j] = len(nodes)
                nodes.append((z, pitch * i, pitch * j))
    nodes = np.array(nodes)
    pairs = [(at[k, i, j], at[k + 1, i, j])
             for k in range(levels - 1) for i in range(n) for j in range(n)]  # fmt: skip
    for k in range(1, levels - 1):
        pairs += [(at[k, i, j], at[k, i + 1, j]) for i in range(n - 1) for j in range(n)]
        pairs += [(at[k, i, j], at[k, i, j + 1]) for i in range(n) for j in range(n - 1)]
    pairs = np.array(pairs)
    paths = [np.linspace(nodes[a], nodes[b], 9) for a, b in pairs]
    for path in paths:
        path[:, 1] += bow * np.sin(np.linspace(0, math.pi, 9))
    lengths = np.linalg.norm(nodes[pairs[:, 1]] - nodes[pairs[:, 0]], axis=1)
    # seven points of the paths hold the volume, but for half a step at each end
    volumes = [np.r_[0, np.full(7, math.pi * radius**2 * v * 7 / 8 / 7), 0] for v in lengths]
    ends = np.zeros(len(nodes))
    np.add.at(ends, pairs.ravel(), np.repeat(math.pi * radius**2 * lengths / 16, 2))
    return StrutNetwork(nodes, pairs, np.full(len(pairs), radius), lengths, paths, volumes, ends)


def test_the_scans_and_the_curve_read(tmp_path):
    rng = np.random.default_rng(3)
    data = rng.integers(0, 2, (5, 6, 7), dtype=np.uint8) * 255
    scan = fs.read_scan(_archive(tmp_path / "scan.tar.gz", data))
    np.testing.assert_array_equal(scan, data > 0)
    whole = rng.integers(0, 60000, (fs.OFFSET[0] + 4, 118, 119), dtype=np.uint16)
    gray = fs.read_gray(_archive(tmp_path / "gray.tar.gz", whole), shape=(3, 6, 7))
    np.testing.assert_array_equal(gray, whole[70:73, 110:116, 110:117])
    with tarfile.open(tmp_path / "empty.tar.gz", "w:gz"):
        pass
    with pytest.raises(ValueError, match="no TIFF"):
        fs.read_scan(tmp_path / "empty.tar.gz")

    lines = ["Time\tDisplacement\tForce", "0\t0\t0", "60\t0.5\t4.0", "120\t1.0\t6.0", "180\t0.4\t2"]
    (tmp_path / "curve.tab").write_text("\n".join(lines))
    curve = fs.load_curve(tmp_path / "curve.tab")
    assert curve["strain"].tolist() == [0.0, 0.01, 0.02]  # the way back is left out
    assert curve["stress"][1] == pytest.approx(4e3 / (math.pi * 26**2))


def test_the_solid_in_the_gray_levels():
    """A blur and a noise move no solid: the sum of the shares is that of the sharp image."""
    from scipy.ndimage import gaussian_filter

    sharp = np.zeros((20, 60, 60))
    sharp[:, 25:29, 30:33] = 1.0
    gray = fs.AIR + (fs.SOLID - fs.AIR) * gaussian_filter(sharp, 1.0, mode="nearest")
    gray += np.random.default_rng(0).normal(0, 300, gray.shape)
    content = fs.solid_content(gray)
    assert content.sum() == pytest.approx(sharp.sum(), rel=0.05)
    inside = np.hypot(*(np.indices((60, 60)) - 29.5)) <= 0.465 * 60
    np.testing.assert_allclose(fs.solid_profile(sharp), 12 / inside.sum())
    assert fs.solid_profile(sharp, radius=2.0).max() <= 1.0


def test_the_frame_between_the_platens():
    net = _columns()
    frame = fs.core_frame(net, pieces=2)
    ends = frame.metadata
    assert len(ends["bottom"]) == len(ends["top"]) == 9
    assert ends["height"] == pytest.approx(20.0 - 2 * fs.VOXEL)
    assert ends["radius"] == pytest.approx(math.hypot(4, 4))
    assert frame.nodes[ends["top"], 2].min() == pytest.approx(20.0)
    np.testing.assert_allclose(frame.radii, 0.2, rtol=1e-6)
    # a cylinder around the central column: that column alone, without the loose struts
    core = fs.core_frame(net, pieces=1, radius=3.0)
    assert np.ptp(core.nodes[:, 0]) == 0 and core.n_struts == 12  # 4 struts, 2 ends in each
    assert fs.core_frame(net, thinnest=0.5).radii.min() == 0.5
    with pytest.raises(ValueError, match="no strut"):
        fs.core_frame(net, radius=0.5, height=(40.0, 50.0))


def test_the_sections_of_the_ligaments_of_another_foam():
    """The shape of Gong et al. (2005) keeps the volume of each strut, times the crossing: thin at
    the middle, thick at the nodes. Their model gives the moduli of their Table 6 (%)."""
    net = _columns(n=1, levels=3)
    plain = fs.core_frame(net, pieces=9)
    shaped = fs.core_frame(net, pieces=9, crossing=1.5)
    volume = [(f.radii**2 * f.lengths()).sum() for f in (plain, shaped)]
    assert volume[1] == pytest.approx(1.5 * volume[0], rel=1e-6)
    assert shaped.radii.max() / shaped.radii.min() > 1.9
    height = shaped.nodes[shaped.struts, 2].mean(axis=1)
    thin = height[np.argsort(shaped.radii)[:2]]  # the middles of the two struts of the column
    np.testing.assert_allclose(np.sort(thin), [5.0, 15.0], atol=0.2)
    assert fs.flare(0.0) == 1.0 and fs.flare(0.5) == pytest.approx(6.625)
    assert fs.THREE_POINTED == pytest.approx(1.68, abs=0.005)
    for elongation, density, published in ((1.281, 0.0236, 0.151), (1.256, 0.0244, 0.156),
                                           (1.233, 0.0282, 0.203)):  # fmt: skip
        found = 100 * fs.kelvin_modulus(density, elongation)
        assert found == pytest.approx(published, rel=0.022)
    # without the crossing the beams would hold their volume: 12 ligaments in 8 sqrt(2) lengths^3
    square = (0.0207 / 0.1803) ** (2 / 1.7392)
    beams = 12 / (8 * math.sqrt(2)) * (math.sqrt(3) - math.pi / 2) * square * (86 / 80 + 13 / 12)
    assert beams / 0.0207 == pytest.approx(fs.CROSSING, abs=0.005)
    with pytest.raises(ValueError, match="elongation"):
        fs.kelvin_modulus(0.02, 1.4)
    with pytest.raises(ValueError, match="density"):
        fs.kelvin_modulus(2.07)


def test_the_stiffness_of_a_column_and_its_buckling():
    """A column hardly bent: ``E A / L``; then its load saturates near that of Euler, the ends
    clamped. Of several columns apart, one alone is kept."""
    assert fs.core_frame(_columns(n=2, levels=2)).metadata["bottom"].size == 1
    net = _columns(n=1, levels=2, radius=0.4, bow=0.02)
    frame = fs.core_frame(net, pieces=6, young=1000.0, poisson=0.3)
    area = math.pi * 0.4**2
    first = fs.compress(frame, 1e-4, steps=1, area=area)
    assert first["stress"][-1] / 1e-4 == pytest.approx(1000.0, rel=0.02)
    euler = 4 * math.pi**2 * 1000.0 * (math.pi * 0.4**4 / 4) / 20.0**2 / (math.pi * 0.4**2)
    far = fs.compress(frame, 0.02, steps=10, area=area)
    assert far["stress"][-1] == pytest.approx(euler, rel=0.05)
    assert far["strain"][-1] == pytest.approx(0.02)


def test_the_profile_of_the_struts():
    """The struts spread along the height as they are; a layer brought down to half its height is
    twice as dense."""
    net = _columns(n=3, levels=5)
    frame = fs.core_frame(net, pieces=2)
    still = np.zeros((frame.n_nodes, 3))
    profile = fs.strut_profile(frame, still, bins=4)
    volume = (math.pi * frame.radii**2 * frame.lengths()).sum()
    whole = math.pi * frame.metadata["radius"] ** 2 * 20.0
    assert profile.mean() == pytest.approx(volume / whole, rel=1e-6)
    moved = still.copy()
    z = frame.nodes[:, 2]
    moved[:, 2] = -np.clip(z - 15.0, 0, None) / 2  # the last quarter at half its height
    crushed = fs.strut_profile(frame, moved, bins=7)
    assert crushed[6] > 1.8 * crushed[3]
