"""The published volumes of PRISMS-Fatigue: their readers against files written here, in their
format, and the same small volume cycled by morphoGen."""

import numpy as np
import pytest

from morphogen.homogenization.fatigue_indicators import GrainIndicators, SlipState
from morphogen.orientations import euler_to_matrix
from morphogen.validation import materials_commons
from morphogen.validation import prisms_fatigue as published

PARAMETERS = """# Listing of Parameters
set Domain size X                                = 0.0725
set Vertices Periodic BCs row 1 = 1,1,1, 1,1,1, 1,0,1, 1,1,0
set Vertices Periodic BCs row 2 = 0,0,0, 0.0005075,0,0, 0,0,0, 0,0,0
set Tabular Periodic Time Table                         = 0,0.7,2.1,3.5
set User Material Constants 1  = 1.0e-3, 0.0133333333333333333 , 1.0e-6 , 1.0e-6 ,  100 , 100,  \
2.0e6, 1.35e5, 2.0e4, 1421.0 , 70.0, 70.0
set Elastic Stiffness row 1                      = 107.30e3, 60.90e3, 60.90e3, 0, 0, 0
set Elastic Stiffness row 4                      = 0, 0, 0, 28.30e3, 0, 0
set Initial Slip Resistance                      = 35.0, 35.0, 35.0
"""


def table(labels, slips, normal, header=False) -> str:
    """A table of the dataset, its elements in an order that is not that of the image."""
    rows = ["grain_ID,x,y,z,slip"] if header else []
    for place in np.random.default_rng(1).permutation(labels.size):
        i, j, k = np.unravel_index(place, labels.shape)
        centre = [(v + 0.5) * published.VOXEL for v in (i, j, k)]
        numbers = [labels[i, j, k], *centre, *slips[place], *normal[place]]
        rows.append(",".join(f"{v:.12g}" for v in numbers))
    return "\n".join(rows) + "\n"


def rodrigues(rotation) -> np.ndarray:
    """The Rodrigues vector of a rotation: its axis times the tangent of half its angle."""
    skew = rotation - rotation.T
    return np.array([skew[2, 1], skew[0, 2], skew[1, 0]]) / (1.0 + np.trace(rotation))


@pytest.fixture
def volume(tmp_path):
    """The files of a volume of 4³ voxels and two grains, and what they hold."""
    rng = np.random.default_rng(2)
    labels = np.ones((4, 4, 4), dtype=int)
    labels[2:] = 2
    slips, normal = rng.normal(size=(2, 2, 64, 12)) * np.array([1e-3, 200.0])[:, None, None, None]
    turns = euler_to_matrix(np.array([[10.0, 40.0, 60.0], [250.0, 70.0, 15.0]])).reshape(-1, 3, 3)
    folder = tmp_path / "random"
    folder.mkdir()
    for name, s, n, header in (
        ("MaxTen", slips[0], normal[0], False), ("MaxComp", slips[1], normal[1], True)
    ):  # fmt: skip
        (folder / f"{name}_3.csv").write_text(table(labels, s, n, header))
    rows = [" ".join(f"{v:.12g}" for v in (i + 1, *rodrigues(turns[i].T))) for i in (1, 0)]
    (folder / "orientations_3.txt").write_text("\n".join(["-1 0 0 0", *rows]) + "\n")
    return tmp_path, labels, slips, normal, turns


def test_a_published_volume(volume):
    directory, labels, slips, normal, turns = volume
    found = published.read("random", 3, directory)  # its files are there: nothing is fetched
    assert np.array_equal(found.grains, labels)
    assert np.allclose(found.rotations, [np.eye(3), *turns], atol=1e-10)
    for state, s, n in zip((found.peak, found.valley), slips, normal, strict=True):
        assert np.allclose(state.slips, s, rtol=1e-10)
        assert np.allclose(state.normal_stress, n, rtol=1e-10)
    assert (found.peak.time, found.valley.time) == pytest.approx((7.7, 9.1))
    voxel = found.indicators()
    by_hand = np.abs(slips[0] - slips[1]) / 2 * (1 + 10 * np.maximum(normal[0], 0) / 517)
    assert np.allclose(voxel, by_hand)
    grains = found.sub_bands()
    assert list(grains.grains) == [1, 2] and np.all(grains.voxels <= 8)
    assert np.all(grains.values <= [voxel[labels.ravel() == g].max() for g in (1, 2)])


def test_the_files_are_fetched_by_name(volume, monkeypatch):
    directory, *_ = volume
    asked = []
    names = [f"{n}_0.{e}" for n, e in (("MaxTen", "csv"), ("MaxComp", "csv"), ("El_pos", "p"))]
    names += ["orientations_0.txt"] * 2  # some files are listed twice

    def folder(dataset, path):
        asked.append((dataset, path))
        return [materials_commons.PublishedFile(dataset, f"{path}/{n}", 1, 1, "0") for n in names]

    monkeypatch.setattr(materials_commons, "folder", folder)
    monkeypatch.setattr(
        materials_commons, "fetch", lambda dataset, file, target: asked.append(file.name)
    )
    assert published.fetch("random", 3, directory) == directory / "random" and not asked
    assert published.fetch("cubic", 0, directory) == directory / "cubic"
    assert asked == [(161, "/Texture_Effect_Al7075T6/cubic_equiaxed_periodic"), "MaxTen_0.csv",
                     "MaxComp_0.csv", "orientations_0.txt"]  # fmt: skip
    with pytest.raises(ValueError, match="one of"):
        published.fetch("goss", 0, directory)
    with pytest.raises(ValueError, match="volumes 0 to 29"):
        published.fetch("random", 30, directory)


def test_what_the_readers_refuse(volume):
    directory, *_ = volume
    path = directory / "random" / "MaxTen_3.csv"
    rows = path.read_text().splitlines()
    with pytest.raises(ValueError, match="one element"):
        published.read_table("\n".join(rows[1:]))
    with pytest.raises(ValueError, match="grid"):
        published.read_table("\n".join([rows[0].replace(",0.", ",0.0005", 1), *rows[1:]]))
    path.write_text("\n".join(["2" + r[1:] for r in rows]))
    with pytest.raises(ValueError, match="disagree"):
        published.read("random", 3, directory)


def test_the_law_and_the_path():
    found = published.read_parameters(PARAMETERS)
    for name, value in published.ALUMINIUM.items():
        assert np.allclose(found[name], value), name
    assert found["amplitude"] == pytest.approx(published.AMPLITUDE)
    path = published.strain_path(1, 10)
    assert np.allclose(path["times"], found["times"]) and path["increments"] == [5, 10, 10]
    assert path["strain"]["11"] == [0.0, -0.007, 0.007, -0.007]
    crystal = published.aluminium().crystal_plasticity
    tau0, _, _, c, d, k, n = crystal.params_array()[0]
    assert (tau0, c, d) == (100.0, 1.35e5, 0.0)
    other = published.aluminium(recovery=True).crystal_plasticity.params_array()[0]
    assert other[3] / other[4] == pytest.approx(95.0, rel=1e-3) and other[6] == n
    # the viscous stress of a slip rate is that of the published flow
    assert k * 0.02 ** (1 / n) == pytest.approx(35.0 * (0.02 / 1e-3) ** (1 / 75))
    with pytest.raises(ValueError, match="one cycle"):
        published.strain_path(0)


def test_a_cycle_by_morphogen(volume):
    """A volume of two grains cycled: the loop, the slips in the order and the senses of the
    tables, the comparison of its grains with themselves."""
    directory, labels, *_ = volume
    start = published.read("random", 3, directory)
    cycled = published.simulate(start, cycles=1, steps=10)
    peak, valley = cycled.volume.peak, cycled.volume.valley
    assert (peak.time, valley.time) == pytest.approx((2.1, 3.5))
    assert cycled.strain[-1] == pytest.approx(-0.007) and cycled.strain.size == cycled.stress.size
    assert 300.0 < published.axial_stress(peak) < 700.0
    # the peak ends the 15th step
    assert published.axial_stress(peak) == pytest.approx(cycled.stress[15], rel=1e-3)
    # the slips in the order and the senses of the tables make an axial plastic strain
    turns = start.rotations[labels.ravel()]
    m, n = (np.einsum("sj,vjk->vsk", a, turns) for a in (published.DIRECTIONS, published.NORMALS))
    plastic = np.einsum("vs,vs,vs->v", peak.slips, m[:, :, 0], n[:, :, 0]).mean()
    young = 1.0 / (cycled.strain[1] / cycled.stress[1])
    assert plastic == pytest.approx(0.007 - cycled.stress[15] / young, rel=0.05)
    grains = cycled.volume.sub_bands()
    same = published.compare_grains(grains, grains, 1)
    assert same["ratio"] == same["highest"] == 1.0 and same["shared"] == same["rank"] == 1


def test_grains_compared():
    def grains(values):
        n = len(values)
        rest = [np.zeros(n, dtype=int)] * 3
        return GrainIndicators(np.arange(1, n + 1), np.array(values), *rest)

    found = published.compare_grains(grains([1.0, 2.0, 4.0, 3.0]), grains([1.0, 2.0, 5.0, 6.0]), 2)
    assert found["rank_correlation"] == pytest.approx(0.8)
    assert (found["ratio"], found["highest"]) == pytest.approx((1.125, 1.5))
    assert (found["shared"], found["rank"]) == (2, 2)
    other = GrainIndicators(np.arange(2), *[np.ones(2)] * 4)
    with pytest.raises(ValueError, match="same grains"):
        published.compare_grains(grains([1.0, 2.0]), other)
    state = SlipState(0.0, np.zeros((1, 12)), np.repeat([[30.0, 10.0, 10.0, 10.0]], 3, axis=1))
    assert published.axial_stress(state) == pytest.approx(45.0)
